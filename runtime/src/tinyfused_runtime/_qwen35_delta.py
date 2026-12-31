# SPDX-License-Identifier: MIT
"""Route Transformers' single-token FP32 gated delta update to one backend kernel."""

from __future__ import annotations

import sys
from functools import partial, wraps
from inspect import getclosurevars
from pathlib import Path
from types import FunctionType
from typing import Any

from ._native_hooks import FRAMEWORK_PINS, QWEN35_MODULE
from ._torch_state import runs_now, stores_values, supports_device

_FUNCTION = "torch_recurrent_gated_delta_rule"
_SOURCES = {
    QWEN35_MODULE: "c4d847b7e809ed2a49611e5afcea8bd0db39de597b67b57ce9753fb65f550de2",
    "transformers.integrations.hub_kernels": "9668b07e742b823a388e5edf6fe6235c5fea2aaf8f6a83029169d6a5c19d9b4b",
}
_FLAGS = {
    "output_final_state": True,
    "use_qk_l2norm_in_kernel": True,
    "cu_seqlens": None,
    "use_cache": True,
}
_KEYS = _FLAGS.keys() | {"g", "beta", "initial_state"}


def _buffer(torch: Any, target: str, x: Any, shape: tuple[int, ...]) -> bool:
    return (
        type(x) is torch.Tensor
        and x.layout == torch.strided
        and x.dtype == torch.float32
        and supports_device(x.device, target)
        and x.shape == shape
        and x.is_contiguous()
        and stores_values(x)
    )


def _signature(args: tuple[Any, ...], kw: dict[str, Any]) -> bool:
    return (
        len(args) == 3
        and kw.keys() == _KEYS
        and all(kw[key] is value for key, value in _FLAGS.items())
    )


def _context(torch: Any, target: str) -> str:
    """Why the surroundings of the call need the original, or an empty string."""
    if torch.compiler.is_compiling() or not runs_now():
        return "the call is being traced, transformed or compiled"
    if torch.is_grad_enabled():
        return "gradients are enabled"
    if torch.is_autocast_enabled(target):
        return "autocast is enabled"
    return ""


def _refusal(target: str, args: tuple[Any, ...], kw: dict[str, Any]) -> str:
    """Return the first reason to call the original, or an empty string."""
    if not _signature(args, kw):
        return "call is not one cached decoding step"
    torch = sys.modules["torch"]
    if reason := _context(torch, target):
        return reason
    vectors, heads = (1, 1, 16, 128), (1, 1, 16)
    shapes = (vectors, vectors, vectors, heads, heads, (1, 16, 128, 128))
    values = (*args, *_state(kw))
    if not all(map(partial(_buffer, torch, target), values, shapes)):
        return "inputs are not plain FP32 buffers of one single-token step"
    return ""


def _state(kw: dict[str, Any]) -> tuple[Any, Any, Any]:
    return kw["g"], kw["beta"], kw["initial_state"]


def wrap(hooks: Any, kernel: Any, original: Any) -> Any:
    record = hooks.new_record("qwen35_vlm", variant="recurrent_fp32")

    @wraps(original)
    def recurrent(*args: Any, **kw: Any) -> Any:
        reason = _refusal(kernel.TARGET, args, kw) or kernel.unready()
        if reason:
            return hooks.delegate(record, original, reason, *args, **kw)
        return hooks.run_accelerated(
            record, "Qwen3.5 gated delta", kernel.update, *args, *_state(kw)
        )

    return recurrent


def _source(hooks: Any, fn: Any, module_name: str) -> bool:
    module = sys.modules.get(module_name)
    path = getattr(module, "__file__", None)
    return bool(
        path
        and type(fn) is FunctionType
        and fn.__globals__ is vars(module)
        and fn.__code__.co_filename == path
        and hooks.content_digest(Path(path)) == _SOURCES[module_name]
    )


def _tested_torch() -> bool:
    # CUDA builds append their toolkit to the version, as in 2.8.0+cu128.
    version = getattr(sys.modules.get("torch"), "__version__", "")
    return version.split("+")[0] in FRAMEWORK_PINS["qwen35_vlm"][1]


def qualified(hooks: Any, kernel: Any, original: Any) -> bool:
    """Only specialize the stock PyTorch implementation on a tested stack."""
    if not _tested_torch() or not _source(
        hooks, original, "transformers.integrations.hub_kernels"
    ):
        return False
    ref: Any = getattr(original, "__wrapped__", None)
    return (
        _source(hooks, ref, QWEN35_MODULE)
        and ref.__code__.co_name == _FUNCTION
        and getclosurevars(original).nonlocals.get("implementation") is ref
        and bool(kernel.supported())
    )


def install(hooks: Any, patches: Any, kernel: Any) -> bool:
    """Patch the recurrence with ``kernel``.

    The kernel module names its torch device type in ``TARGET``, checks the
    machine in ``supported`` and computes in ``update``. ``unready`` compiles on
    the first eligible call and returns why the kernel cannot run, or "".
    """
    module = sys.modules.get(QWEN35_MODULE)
    if module is None:
        return False
    fn = vars(module).get(_FUNCTION)
    if not patches.owns_function(QWEN35_MODULE, _FUNCTION, fn) and not qualified(
        hooks, kernel, fn
    ):
        return False
    route = partial(wrap, hooks, kernel)
    if not patches.install((QWEN35_MODULE, "", _FUNCTION, route)):
        return False
    # A module reload can replace an export while the old alias stays patched.
    return bool(
        patches.owns_function(QWEN35_MODULE, _FUNCTION, vars(module).get(_FUNCTION))
    )
