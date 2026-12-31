# SPDX-License-Identifier: MIT
"""Super-resolution routing and the checks of a live network, shared by the GPU suites."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

import hashlib
from typing import Any

from ._model_watch import ModelWatch
from ._torch_state import checksums


@dataclass(frozen=True)
class Checkpoint:
    tensors: int
    layout: str
    weights: str


ANIME = "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"
PLUS = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
_CHECKPOINTS = {
    ANIME: Checkpoint(
        192,
        "578e721fce5c33e4d8c07cda9fb3c646e15a25cb6a89ed1abf090fe7c0219e67",
        "48b1b2141800a09365bfc451dd140eb53dc7c7e78e2853fd9fd185c922f70a82",
    ),
    PLUS: Checkpoint(
        702,
        "f66860a10ba8a93503a482e46f30c35ee5755bd02ac53ada5407dad6eee2c990",
        "6767ff1593f7d171dcbcafe21d512a4f3156a4b2c8b7d2b7b31254e483889142",
    ),
}


def _standard(layer: Any) -> bool:
    return not (
        layer.training
        or layer._forward_hooks
        or layer._forward_pre_hooks
        or getattr(layer, "_compiled_call_impl", None)
        or {"forward", "_conv_forward", "_call_impl"} & vars(layer).keys()
    )


def _layout(model: Any, expected: str) -> bool:
    signature = []
    for name, layer in model.named_modules():
        if not _standard(layer):
            return False
        cls = type(layer)
        signature.append((name, cls.__module__, cls.__qualname__, layer.extra_repr()))
    return hashlib.sha256(repr(signature).encode()).hexdigest() == expected


def _values(torch: Any, model: Any, device: Any, dtype: Any, count: int) -> Any:
    parts = []
    for value in model.parameters():
        if (
            type(value) is not torch.nn.Parameter
            or value.dtype != dtype
            or value.device != device
        ):
            return None
        parts.append(value.detach().flatten())
    return torch.cat(parts) if len(parts) == count else None


def _standard_call(torch: Any, image: Any, backend: str) -> bool:
    hooks = torch.nn.modules.module
    return (
        type(image) is torch.Tensor
        and image.dtype in (torch.float32, torch.float16)
        and image.device.type in ("cpu", "mps" if backend == "metal" else "cuda")
        and not hooks._global_forward_hooks
        and not hooks._global_forward_pre_hooks
    )


class LiveRRDB:
    """Compare live parameters on the caller's device, including storage aliases."""

    reason = "unsupported RRDBNet model or device"

    def __init__(
        self, torch: Any, model: Any, checkpoint: Checkpoint, backend: str
    ) -> None:
        self.backend = backend
        self.checkpoint = checkpoint
        device = next(model.parameters()).device
        self.reference = _values(
            torch, model, device, torch.float32, checkpoint.tensors
        )
        if (
            self.reference is None
            or hashlib.sha256(self.reference.cpu().numpy()).hexdigest()
            != checkpoint.weights
        ):
            raise ValueError("Unexpected Spandrel RRDBNet weights")

    def matches(self, torch: Any, model: Any, image: Any) -> bool:
        if not (
            _standard_call(torch, image, self.backend)
            and getattr(model, "scale", None) == 4
            and getattr(model, "shuffle_factor", None) is None
            and _layout(model, self.checkpoint.layout)
        ):
            return False
        live = _values(torch, model, image.device, image.dtype, self.checkpoint.tensors)
        return live is not None and torch.equal(
            live, self.reference.to(image.device, image.dtype)
        )


# In every call SPAN fuses the branches of its convolutions again and keeps the result
# here. So these follow from the other weights and are no change of their own.
_FUSED_LAYER = "eval_conv"
_FUSED_FIELDS = ("weight_concat", "bias_concat")


def _settings(torch: Any, network: Any) -> list[Any]:
    """List every layer with its class, its forward and its plain attributes.

    Hooks and training mode are left to ``_standard``, and values to ``_tensors``.
    """
    return [
        (
            name,
            type(layer),
            type(layer).forward,
            {
                key: type(value) if isinstance(value, torch.Tensor) else value
                for key, value in vars(layer).items()
                if not isinstance(value, dict)
                and key not in ("training", *_FUSED_FIELDS)
            },
        )
        for name, layer in network.named_modules()
    ]


def _tensors(torch: Any, network: Any) -> list[Any]:
    """List what decides the output. SPAN keeps its mean in a plain attribute."""
    return [
        value
        for name, layer in network.named_modules()
        if name.rpartition(".")[2] != _FUSED_LAYER
        for fields in (layer._parameters, layer._buffers, vars(layer))
        for key, value in fields.items()
        if isinstance(value, torch.Tensor) and key not in _FUSED_FIELDS
    ]


class LiveNetwork:
    """Tell whether a network still has the layers and weights its pack was made from.

    An unchanged network costs a look at its attributes and at the addresses and
    version counters of its tensors. Settings and values are compared only after one
    of them changed. SPAN writes to itself in every original call, which alone is no
    reason to refuse it. A network cast to half precision passes too, because its
    images are cast with it. A write that PyTorch does not count, as in
    ``weight.data.add_(1)``, stays unnoticed until then.
    """

    reason = "layers or weights changed after loading"

    def __init__(self, torch: Any, network: Any, backend: str) -> None:
        self._torch = torch
        self._backend = backend
        self._layers = _settings(torch, network)
        self._sums = {
            dtype: self._read(network, dtype)
            for dtype in (torch.float32, torch.float16)
        }
        self._watch = ModelWatch(self._same_layers, self._same_weights, copies=True)

    def _read(self, network: Any, dtype: Any) -> list[int]:
        # SPAN moves its mean to the device and type of an image only in a call.
        device = next(network.parameters()).device
        tensors = _tensors(self._torch, network)
        return checksums(self._torch, (x.to(device, dtype) for x in tensors))

    def _same_layers(self, network: Any) -> bool:
        return (
            all(map(_standard, network.modules()))
            and _settings(self._torch, network) == self._layers
        )

    def _same_weights(self, network: Any) -> bool:
        dtype = next(network.parameters()).dtype
        if dtype not in self._sums:
            return False
        try:
            return self._read(network, dtype) == self._sums[dtype]
        except RuntimeError:  # A tensor has no values, for example on "meta".
            return False

    def matches(self, torch: Any, network: Any, image: Any) -> bool:
        if not _standard_call(torch, image, self._backend):
            return False
        entry = self._watch.known(network)
        if entry is None:
            entry = self._watch.learn(network)
            entry.plan = True  # The engine made its copies before, from these values.
        return entry.accepted


def plain_rrdb(torch: Any, network: Any) -> bool:
    """Tell whether this is the RRDBNet of BasicSR with the layers that the kernel computes.

    ``RealESRGANer`` gets its network from the caller, and the packer reads nothing but
    weights. It would not notice another activation, padding or ``forward``. A copy of
    the class in another module is refused too, because its code may differ.
    """
    basicsr = "basicsr.archs.rrdbnet_arch"
    shape = "kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)"

    def known(layer: Any) -> bool:
        if type(layer) is torch.nn.Conv2d:
            return bool(layer.extra_repr().split(", ", 2)[2] == shape)
        return type(layer) is torch.nn.LeakyReLU and layer.negative_slope == 0.2

    def container(layer: Any) -> bool:
        cls = type(layer)
        return cls is torch.nn.Sequential or cls.__module__ == basicsr

    cls = type(network)
    return (cls.__module__, cls.__qualname__) == (basicsr, "RRDBNet") and all(
        container(x) if x._modules else known(x) for x in network.modules()
    )


def use_sr80(torch: Any, image: Any) -> bool:
    """Only the anime checkpoint can use this measured Metal tile."""
    return bool(
        image.device.type == "mps"
        and image.dtype == torch.float32
        and image.shape == (1, 3, 256, 256)
    )


def _predict(
    native: Any, data: Any, digest: str, torch: Any, image: Any
) -> tuple[Any, str]:
    if digest == ANIME and use_sr80(torch, image):
        result, kernel = native._anime(data)
        return result, kernel
    return native.upscale(data, raw_output=True), "super_res"


@dataclass(frozen=True)
class SpandrelHook:
    """Let Spandrel own padding, cropping, clamping and descriptor creation."""

    hooks: Any
    patches: Any
    open_model: Callable[[Path, str, int, str], Any]
    supported: Callable[[Any, Any, Any], bool]

    def wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        hook = self

        @wraps(original)
        def load(self: Any, path: Any, *args: Any, **kwargs: Any) -> Any:
            descriptor = original(self, path, *args, **kwargs)
            architecture = str(
                getattr(getattr(descriptor, "architecture", None), "id", "")
            ).lower()
            if architecture not in {"span", "rrdbnet", "esrgan"}:
                return descriptor

            def setup(record: dict[str, Any]) -> Any:
                if args or kwargs or not isinstance(path, (str, Path)):
                    raise ValueError("unsupported Spandrel loader options")
                arch = "span" if architecture == "span" else "rrdbnet"
                return hook._attach(descriptor, Path(path), arch, record)

            hook.patches.load(descriptor, setup, str(path))
            return descriptor

        return load

    def _attach(
        self, descriptor: Any, path: Path, arch: str, record: dict[str, Any]
    ) -> Any:
        digest = self.hooks.content_digest(path) if arch == "rrdbnet" else ""
        checkpoint = _CHECKPOINTS.get(digest)
        loaded = self.hooks.torch_module(), descriptor.model
        live = (
            LiveRRDB(*loaded, checkpoint, self.hooks._BACKEND)
            if checkpoint
            else LiveNetwork(*loaded, self.hooks._BACKEND)
        )
        call = descriptor._call_fn
        native = self.open_model(path, arch, descriptor.scale, digest)

        def upscale(model: Any, image: Any) -> Any:
            import numpy as np

            torch = self.hooks.torch_module()

            def original(reason: str) -> Any:
                return self.hooks.delegate(record, call, reason, model, image)

            if not self.supported(torch, model, image):
                return original("image tensor or model")
            if not live.matches(torch, model, image):
                return original(live.reason)
            data = np.asarray(self.hooks.as_array(image.float()))[0].transpose(1, 2, 0)
            if not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
                return original("pixel values outside [0, 1]")

            def infer() -> Any:
                result, kernel = _predict(native, data, digest, torch, image)
                record["last_kernel"] = kernel
                return torch.as_tensor(
                    np.ascontiguousarray(result.transpose(2, 0, 1)[None]),
                    dtype=image.dtype,
                    device=image.device,
                )

            return self.hooks.run_accelerated(record, "super_res upscale", infer)

        return native, {"_call_fn": upscale}
