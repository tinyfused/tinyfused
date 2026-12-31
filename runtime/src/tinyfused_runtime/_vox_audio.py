# SPDX-License-Identifier: MIT
"""Leave VoxCPM2 generation and the AudioVAE module graph with the SDK."""

from __future__ import annotations

import sys
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from types import FunctionType
from typing import Any

from . import _native_hooks
from ._native_hooks import FRAMEWORK_PINS, VOX_AUDIO_MODULE
from ._torch_state import runs_now, stores_values

_SOURCE = "4a8c6f30ad3aa1e18c405cc103de617c125b21894d84d98a377930ca0ca7c429"
LAYERS = frozenset({"Snake1d", "CausalConv1d", "CausalTransposeConv1d"})
_LATENT = "not one offline FP32 latent of 1 to 256 frames at 48 kHz"
_ACTIVE: ContextVar[frozenset[int]] = ContextVar("vox_decoder", default=frozenset())


@dataclass(frozen=True)
class Backend:
    """Device operations behind the shared SDK adapter.

    Each operation takes a verified SDK layer and its input and returns the
    layer's complete output. ``refusal`` says at install time why this GPU
    keeps the SDK's decoder, or returns None.
    ``served`` runs before every decode, loads the kernels if needed, and names
    the SDK layer classes whose arithmetic they match under the current settings,
    or returns the reason why the SDK must keep the decode.
    """

    device: str
    refusal: Callable[[], str | None]
    served: Callable[[], frozenset[str] | str]
    snake: Callable[[Any, Any], Any]
    depth: Callable[[Any, Any], Any]
    transpose: Callable[[Any, Any], Any]


def _fp32(t: Any, device: str) -> bool:
    torch = sys.modules["torch"]
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and str(t.device) == device
        and t.layout == torch.strided
        and t.dtype == torch.float32
        and stores_values(t)
    )


def _parameter(t: Any, x: Any, shape: tuple[int, ...]) -> bool:
    return _fp32(t, str(x.device)) and t.shape == shape and t.is_contiguous()


def _context_refusal(torch: Any, device: str, vae: Any) -> str | None:
    if torch.compiler.is_compiling() or not runs_now():
        return "the call is being traced, transformed or compiled"
    if vae.training:
        return "the model is in training mode"
    if not torch.is_inference_mode_enabled():
        return "the call is outside torch.inference_mode"
    if torch.is_autocast_enabled(device.split(":")[0]):
        return "autocast is on"
    return None


def _refusal(
    device: str, vae: Any, args: tuple[Any, ...], kw: dict[str, Any]
) -> str | None:
    torch = sys.modules["torch"]
    if reason := _context_refusal(torch, device, vae):
        return reason
    if kw or len(args) != 1 or vae.out_sample_rate != 48000:
        return _LATENT
    return None if _latent(args[0], device) else _LATENT


def _latent(z: Any, device: str) -> bool:
    return (
        _fp32(z, device)
        and z.ndim == 3
        and z.shape[:2] == (1, 64)
        and 1 <= z.shape[2] <= 256
    )


def _custom_forward(layer: Any) -> bool:
    # The SDK restores a bound class method as an instance attribute on
    # streaming exit. Only that exact owner and function count as restored.
    if "forward" not in vars(layer):
        return False
    fn = vars(layer)["forward"]
    owned: Any = type(layer)
    return not (
        getattr(fn, "__self__", None) is layer
        and getattr(fn, "__func__", None) is owned.forward
    )


def _plan(
    backend: Backend, vae: Any, args: tuple[Any, ...], kw: dict[str, Any]
) -> frozenset[int] | str:
    """Return the ids of the layers to accelerate, or why the SDK keeps the decode."""
    if reason := _refusal(backend.device, vae, args, kw):
        return reason
    layers = tuple(vae.decoder.modules())
    # StreamingVAEDecoder installs stateful instance forwards.
    if any(map(_custom_forward, layers)):
        return "streaming or replaced decoder layers"
    served = backend.served()
    if isinstance(served, str):
        return served
    return frozenset(id(m) for m in layers if type(m).__name__ in served)


def _offline(hooks: Any, backend: Backend, original: Any) -> Any:
    record = hooks.new_record("voxcpm2", variant="offline_decode")

    @wraps(original)
    def decode(self: Any, *args: Any, **kw: Any) -> Any:
        plan = _plan(backend, self, args, kw)
        if isinstance(plan, str):
            return hooks.delegate(record, original, plan, self, *args, **kw)
        token = _ACTIVE.set(plan)
        try:
            # not a gate: the SDK graph runs the accelerated layers below.
            return original(self, *args, **kw)
        finally:
            _ACTIVE.reset(token)

    return decode


def _unpadded(layer: Any) -> bool:
    return bool(
        layer.padding == (0,)
        and layer.output_padding == (0,)
        and layer.padding_mode == "zeros"
    )


def _depth(layer: Any, x: Any) -> bool:
    c, d = x.size(1), layer.dilation[0]
    return (
        _unpadded(layer)
        and layer.groups == c
        and layer.stride == (1,)
        and d in (1, 3, 9)
        and layer._CausalConv1d__padding == 3 * d
        and layer._CausalConv1d__output_padding == 0
        and _parameter(layer.weight, x, (c, 1, 7))
        and _parameter(layer.bias, x, (c,))
    )


def _transpose(layer: Any, x: Any) -> bool:
    c, s = x.size(1), layer.stride[0]
    return (
        _unpadded(layer)
        and s in (2, 5, 6, 8)
        and layer.groups == 1
        and layer.dilation == (1,)
        and layer._CausalTransposeConv1d__padding == (s + 1) // 2
        and layer._CausalTransposeConv1d__output_padding == s % 2
        and _parameter(layer.weight, x, (c, c // 2, 2 * s))
        and _parameter(layer.bias, x, (c // 2,))
    )


def _snake(layer: Any, x: Any) -> bool:
    return _parameter(layer.alpha, x, (1, x.size(1), 1))


def _eligible(layer: Any, x: Any, device: str) -> bool:
    return (
        id(layer) in _ACTIVE.get()
        and not layer.training
        and _fp32(x, device)
        and x.ndim == 3
        and x.size(0) == 1
        and x.size(1) in (32, 64, 128, 256, 512, 1024, 2048)
        and 0 < x.size(2) <= 491520
        and x.numel() <= 16777216
    )


def _leaf(hooks: Any, device: str, check: Any, op: Any, original: Any) -> Any:
    record = hooks.new_record("voxcpm2", variant=op.__name__)

    @wraps(original)
    def forward(self: Any, *args: Any, **kw: Any) -> Any:
        if kw or len(args) != 1 or not _eligible(self, args[0], device):
            # not a gate: outside an offline decode, which reports its own refusal.
            return original(self, *args, **kw)
        x = args[0]
        if not check(self, x):
            # not a gate: a layer of the same decode without a kernel, such as 1x1.
            return original(self, x)
        return hooks.run_accelerated(record, "VoxCPM2 AudioVAE", op, self, x)

    return forward


def _supported(hooks: Any, module: Any) -> bool:
    _, versions = FRAMEWORK_PINS["voxcpm2"]
    torch = sys.modules.get("torch")
    # Linux wheels append the CUDA build, as in 2.8.0+cu128.
    if torch is None or torch.__version__.partition("+")[0] not in versions:
        return False
    path = getattr(module, "__file__", None)
    return bool(path and hooks.content_digest(Path(path)) == _SOURCE)


def _can_retain(hooks: Any, targets: tuple[Any, ...]) -> bool:
    # Earlier runtime wheels can know the engine but use attribute patches.
    retained = getattr(_native_hooks, "TORCH_METHODS", ())
    return callable(getattr(hooks.InPlacePatch, "owns", None)) and all(
        (VOX_AUDIO_MODULE, cls, name) in retained for cls, name, _ in targets
    )


def install(hooks: Any, patches: Any, backend: Backend) -> bool:
    module = sys.modules.get(VOX_AUDIO_MODULE)
    if not _supported(hooks, module):
        return False
    if reason := backend.refusal():
        hooks.warn_load_fallback("voxcpm2", reason)
        return False
    leaf = partial(partial, _leaf, hooks, backend.device)
    targets = (
        ("AudioVAE", "decode", partial(_offline, hooks, backend)),
        ("Snake1d", "forward", leaf(_snake, backend.snake)),
        ("CausalConv1d", "forward", leaf(_depth, backend.depth)),
        ("CausalTransposeConv1d", "forward", leaf(_transpose, backend.transpose)),
    )

    if not _can_retain(hooks, targets):
        return False

    def live(cls: str, name: str) -> Any:
        owner = vars(module).get(cls)
        return vars(owner).get(name) if isinstance(owner, type) else None

    for cls, name, _ in targets:
        fn = live(cls, name)
        if patches.owns_function(VOX_AUDIO_MODULE, name, fn, cls=cls):
            continue
        if not _original(module, fn, cls, name):
            return False
    if not patches.install(*((VOX_AUDIO_MODULE, *t) for t in targets), required=True):
        return False
    return all(
        patches.owns_function(VOX_AUDIO_MODULE, name, live(cls, name), cls=cls)
        for cls, name, _ in targets
    )


def _original(module: Any, fn: Any, cls: str, name: str) -> bool:
    return (
        type(fn) is FunctionType
        and fn.__globals__ is vars(module)
        and fn.__code__.co_filename == module.__file__
        and getattr(fn.__code__, "co_qualname", fn.__qualname__) == f"{cls}.{name}"
    )
