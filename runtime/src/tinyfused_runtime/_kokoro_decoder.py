# SPDX-License-Identifier: MIT
"""KModel computes everything up to its excitation. Route the rest of its decoder.

The audio follows the last bits of two things. The phase is a running sum of the pitch, so
0.002 Hz can move a long text beyond the limits of the comparison. The angle of a negative
real number is pi or -pi by the sign of a zero, and devices disagree about that sign. So the
original's own modules compute the pitch, the excitation and its transform.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, Protocol

from ._harmonics import harmonics
from ._kitten import DecoderState, no_global_hooks, other_policy, settle_weights
from ._kokoro import KokoroHook
from ._torch_state import runs_now

_TEXT = 512
_STYLE = 128
_SAMPLES = 600  # per frame
# The engine runs on the Mac's GPU. KPipeline puts its model on the CPU by default there.
_DEVICES = ("cpu", "mps")


class Renderer(Protocol):
    """The native handle for the decoder without its excitation."""

    max_frames: int

    @property
    def device_name(self) -> str: ...
    def decode(
        self, text: Any, pitch: Any, energy: Any, style: Any, spectrum: Any, /
    ) -> Any: ...


def _host_copies(torch: Any, tensors: list[Any]) -> list[Any]:
    """Copy tensors to flat host arrays in one transfer, so the GPU is awaited once."""
    import numpy as np  # type: ignore[import-not-found]

    host = torch.cat([tensor.reshape(-1) for tensor in tensors]).cpu().numpy()
    ends = np.cumsum([tensor.numel() for tensor in tensors])
    return list(np.split(host, ends[:-1]))


def checked_audio(audio: Any, frames: int) -> Any:
    """Refuse a result that is not the whole waveform. The caller must not get it."""
    shape, dtype = getattr(audio, "shape", None), getattr(audio, "dtype", None)
    if shape != (_SAMPLES * frames,) or dtype != "float32":
        raise ValueError(
            f"Kokoro requires {_SAMPLES * frames} float32 samples, not {dtype} {shape}"
        )
    import numpy as np

    if not np.isfinite(audio).all():
        raise ValueError("Kokoro requires finite samples")
    return audio


def _decode(
    torch: Any, native: Renderer, decoder: Any, text: Any, *features: Any
) -> Any:
    """Stand in for the original's ``Decoder.forward``."""
    spectrum = harmonics(torch, decoder.generator, features[0])
    rows = _host_copies(torch, [text.transpose(1, 2), *features, spectrum])
    audio = checked_audio(native.decode(*rows), text.shape[-1])
    return torch.from_numpy(audio).reshape(1, 1, -1).to(text.device)


def _expected_inputs(torch: Any, inputs: tuple[Any, ...], max_frames: int) -> bool:
    text = inputs[0]
    frames = text.shape[-1]
    shapes = [(1, _TEXT, frames), (1, 2 * frames), (1, 2 * frames), (1, _STYLE)]
    return (
        1 < frames <= max_frames  # the original refuses one frame
        and [tuple(x.shape) for x in inputs] == shapes
        and all(x.dtype == torch.float32 and x.device == text.device for x in inputs)
    )


class _Guard:
    """Say why a call must stay with the original, if it must."""

    def __init__(self, torch: Any, decoder: Any, max_frames: int) -> None:
        self.torch = torch
        self.decoder = decoder
        self.max_frames = max_frames
        self.state = DecoderState(torch, decoder)
        # disable_complex=True gives the original another transform than the engine.
        complex_transform = sys.modules[type(decoder).__module__].TorchSTFT
        self.complex = type(decoder.generator.stft) is complex_transform

    def _same_decoder(self, device: Any) -> bool:
        self.state.to(device)
        # A forward hook of the decoder itself runs around the route. With a pre-hook the
        # setup differs from the saved one, so the original runs.
        inner = list(self.decoder.modules())[1:]
        return (
            self.complex
            and no_global_hooks(self.torch)
            and self.state.matches(self.torch, self.decoder, inner)
        )

    def reason(self, inputs: tuple[Any, ...]) -> str | None:
        device = inputs[0].device
        if device.type not in _DEVICES:
            return f"expected a model on MPS or the CPU, not {device.type}"
        if self.torch.is_grad_enabled() or not runs_now():
            return "expected a plain call without gradients"
        if policy := other_policy(self.torch, device, device.type):
            return policy
        if not _expected_inputs(self.torch, inputs, self.max_frames):
            return f"expected one FP32 text of 2 to {self.max_frames} frames"
        if not self._same_decoder(device):
            return "changed Kokoro decoder"
        return None


class DecoderHook(KokoroHook):
    """Leave KModel's own methods in place and route only the call of its decoder."""

    def _targets(self, model: Any) -> list[tuple[Any, str, Callable[..., Any]]]:
        return [(model.decoder, "forward", self._decoder)]

    def _decoder(
        self, model: Any, original: Any, native: Renderer, status: dict[str, Any]
    ) -> Any:
        backend, decoder = self.backend, model.decoder
        torch = backend.torch_module()
        guard = _Guard(torch, decoder, native.max_frames)

        def forward(asr: Any, F0_curve: Any, N: Any, s: Any) -> Any:
            inputs = (asr, F0_curve, N, s)
            if reason := guard.reason(inputs):
                backend.note_delegation(status, reason, engine="kokoro")
                return original(*inputs)
            settle_weights(decoder)
            return backend.run_accelerated(
                status,
                "kokoro decoder",
                lambda: _decode(torch, native, decoder, *inputs),
            )

        return forward
