# SPDX-License-Identifier: MIT
"""Replace the compiled MLX VAE decode of the ACE-Step 1.5 SDK.

The SDK keeps its diffusion, its overlapping windows and its waveform scaling.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from collections.abc import Callable
from functools import cache, wraps
from typing import Any

from tinyfused_runtime._block import _dispatch_config
from tinyfused_runtime._native_hooks import ACE15_MODULE

from .. import _dropin
from . import _ace_kernels
from ._mlx_state import pin_weights, same_tree
from ._mps_chip import refusal
from ._sdk_source import defined_in, methods_defined_in, pinned

_logger = logging.getLogger(__name__)

# The packed weights are watched through MLX's buffer layout, which other
# releases change.
TESTED_MLX = "0.30.6"
_MODEL = "acestep.models.mlx.vae_model"
SOURCES = {
    ACE15_MODULE: "732ae73b34832edb610f37aba8a7db9bda0b7f332c1c4c11ee16bd923589a456",
    _MODEL: "6e9142be51fb66b38b2e101a205a6ce707f1d00de9f161fb540fd259d6e073f4",
}
# Names, types, shapes and bytes of the PyTorch decoder as the SDK loads it on MPS.
DECODER = "c5b9b9325c5f97b64a16a1acecf6689b93dcb695379caf97e07f317ab789eed0"
_FUNCTIONS = (
    "MLXSnake1d.__init__",
    "MLXSnake1d.__call__",
    "MLXOobleckResidualUnit.__init__",
    "MLXOobleckResidualUnit.__call__",
    "MLXOobleckDecoderBlock.__init__",
    "MLXOobleckDecoderBlock.__call__",
    "MLXOobleckDecoder.__init__",
    "MLXOobleckDecoder.__call__",
    "MLXAutoEncoderOobleck.__init__",
    "MLXAutoEncoderOobleck.decode",
)


def _shapes() -> dict[str, tuple[int, ...]]:
    """Parameters of the published decoder: strides 10, 6, 4, 4 and 2."""
    shapes: dict[str, tuple[int, ...]] = {}

    def snake(name: str, channels: int) -> None:
        shapes[f"{name}.alpha"] = shapes[f"{name}.beta"] = (channels,)

    def conv(name: str, channels: int, taps: int, inputs: int) -> None:
        shapes[f"{name}.weight"] = (channels, taps, inputs)
        shapes[f"{name}.bias"] = (channels,)

    conv("conv1", 2048, 7, 64)
    widths = (2048, 1024, 512, 256, 128, 128)
    for i, stride in enumerate((10, 6, 4, 4, 2)):
        inputs, channels = widths[i], widths[i + 1]
        snake(f"block.{i}.snake1", inputs)
        conv(f"block.{i}.conv_t1", channels, 2 * stride, inputs)
        for unit in (f"block.{i}.res_unit{n}" for n in (1, 2, 3)):
            snake(f"{unit}.snake1", channels)
            conv(f"{unit}.conv1", channels, 7, channels)
            snake(f"{unit}.snake2", channels)
            conv(f"{unit}.conv2", channels, 1, channels)
    snake("snake1", 128)
    shapes["conv2.weight"] = (2, 7, 128)
    return shapes


def _report(reason: str, *, expected: bool = False) -> None:
    """Log why the SDK keeps its decoder.

    The SDK switches off every Python warning when it is imported, so a warning
    would be lost. ``expected`` marks a machine or an MLX release that was never
    tested. That is worth a warning only if the user asked for this engine.
    """
    if _dispatch_config().quiet:
        return
    quietly = expected and not _dropin._INTENTS.get("acestep").named
    _logger.log(
        logging.INFO if quietly else logging.WARNING,
        "The ACE-Step 1.5 VAE decoder stays with the SDK: %s",
        reason,
    )


@cache
def _report_chip(reason: str) -> None:
    _report(reason, expected=True)


def _supported_weights(decoder: Any) -> bool:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    weights = dict(tree_flatten(decoder.parameters()))
    return {name: w.shape for name, w in weights.items()} == _shapes() and all(
        w.dtype == mx.float32 for w in weights.values()
    )


def _supported_latents(latents: Any) -> bool:
    import mlx.core as mx

    return (
        type(latents) is mx.array
        and latents.dtype == mx.float32
        and latents.ndim == 3
        and latents.shape[0] == 1
        and 1 <= latents.shape[1] <= 512
        and latents.shape[2] == 64
        and mx.default_device() == mx.Device(mx.gpu)
    )


def _layers(decoder: Any) -> list[Any]:
    """Class, code and settings of every layer, which are no parameters in MLX."""
    training = ("_no_grad", "_training")
    return [
        (
            type(layer),
            type(layer).__call__,
            {k: v for k, v in vars(layer).items() if k not in training},
        )
        for _, layer in decoder.named_modules()
    ]


def _decode(host: Any, record: dict[str, Any]) -> Callable[..., Any]:
    """Build the replacement of the decode function the SDK has just compiled."""
    original, decoder = host._mlx_compiled_decode, host.mlx_vae.decoder
    before = decoder.parameters()
    unchanged = pin_weights(before)
    layers = _layers(decoder)

    def rejected(latents: Any) -> str | None:
        if not _supported_latents(latents):
            return "expected a window of 1 to 512 FP32 latents on the GPU"
        if not (
            same_tree(before, decoder.parameters())
            and unchanged()
            and _layers(decoder) == layers
        ):
            return "the decoder changed after it was loaded"
        return None

    @wraps(original)
    def decode(latents: Any) -> Any:
        if reason := rejected(latents):
            if reason not in record.get("fallback_reasons", {}):
                _report(reason)
            _dropin.note_delegation(record, reason, warn=False)
            return original(latents)  # not a gate: reported above
        return _dropin.run_accelerated(
            record, "ACE-Step 1.5 VAE", _ace_kernels.decode, decoder, latents
        )

    return decode


def _untested_mlx() -> str | None:
    import mlx.core as mx

    if mx.__version__ == TESTED_MLX:
        return None
    return f"MLX {mx.__version__} was not tested, only {TESTED_MLX}"


def _tested_checkpoint(vae: Any) -> bool:
    """Whether the PyTorch VAE holds the published decoder in the tested precision."""
    digest = hashlib.sha256()
    for name, value in sorted(vae.decoder.state_dict().items()):
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}".encode())
        digest.update(value.detach().cpu().contiguous().numpy())
    return digest.hexdigest() == DECODER


def _unsupported(host: Any, initialize: Any) -> str | None:
    """Say why the decoder the SDK has just loaded cannot use the kernels."""
    sdk = sys.modules[_MODEL]
    name = "MlxVaeInitMixin._init_mlx_vae"
    if not pinned(SOURCES):
        return "the SDK source is not the tested one"
    if not defined_in(sys.modules[ACE15_MODULE], initialize, name):
        return f"{name} was replaced"
    if not methods_defined_in(sdk, _FUNCTIONS):
        return "the SDK's VAE layers were replaced"
    if type(host.mlx_vae) is not sdk.MLXAutoEncoderOobleck:
        return "unsupported VAE class"
    if not _supported_weights(host.mlx_vae.decoder):
        return "the VAE weights are not the FP32 weights of the published decoder"
    if not _tested_checkpoint(host.vae):
        return "the VAE is not the tested checkpoint in FP16"
    return None


def targets(patches: Any) -> tuple[Any, ...]:
    """The method to patch on a chip since the M1, and nothing on any other."""
    reason = refusal("acestep", "ACE-Step 1.5 decoder")
    if reason is None:
        return ((ACE15_MODULE, "MlxVaeInitMixin", "_init_mlx_vae", wrap(patches)),)
    if _dropin.available_tested_upstream(ACE15_MODULE, ("acestep",)):
        _report_chip(reason)
    return ()


def _attach(host: Any, initialize: Any, record: dict[str, Any]) -> tuple[None, Any]:
    """Give the new decode function, or leave a record that says why there is none."""
    untested = _untested_mlx()
    try:
        reason = untested or _unsupported(host, initialize)
        if reason is None:
            return None, {"_mlx_compiled_decode": _decode(host, record)}
    except Exception as error:  # noqa: BLE001 - the reason is reported below
        reason = f"{type(error).__name__}: {error}"
    record.update(active=False, last_fallback_reason=reason)
    _report(reason, expected=untested is not None)
    return None, {}


def wrap(patches: Any) -> Callable[..., Any]:
    """Build the replacement of ``MlxVaeInitMixin._init_mlx_vae``."""

    def factory(original: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(original)
        def initialize(self: Any) -> Any:
            # A second initialization brings another model and decode function.
            patches.detach(self)
            loaded = original(self)
            if loaded:
                patches.load(self, lambda record: _attach(self, original, record))
            return loaded

        return initialize

    return factory
