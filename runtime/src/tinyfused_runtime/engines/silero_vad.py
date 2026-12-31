# SPDX-License-Identifier: MIT
"""Shared stateful Silero VAD v5 engine logic."""

from __future__ import annotations

import ctypes as C
import operator
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _silero_clip

from ._ctypes_wrapper import (
    CTypesABI,
    make_bundled_loader,
    make_raise_native,
    native_call,
)

_ABI = CTypesABI(
    "tf_silero_vad",
    {
        "create": (("s", "s", "i"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "reset": (("v",), "i"),
        "step": (("v", "v", "z", "i", "i", "v"), "i"),
        "process_batch": (("v", "v", "z", "i", "i", "v"), "i"),
    },
)


load_silero_lib = make_bundled_loader(_ABI, has_env=False)


_raise_native = make_raise_native("tf_silero_vad_last_error", "Silero VAD failed")


def _chunk_size(self: Any, sampling_rate: int) -> int:
    rate = operator.index(sampling_rate)
    if rate not in self.sample_rates:
        raise ValueError(f"Silero VAD weights do not support {rate} Hz")
    return rate * 32 // 1000


def _pcm(samples: Any) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("Expected one-dimensional mono PCM")
    if audio.size > np.iinfo(np.uint32).max:
        raise ValueError("Silero VAD waveform is too long")
    return np.require(audio, requirements=("C", "A"))


@native_call
def reset(self: Any) -> None:
    """Clear audio context and both recurrent states for the next chunk."""
    if self._lib.tf_silero_vad_reset(self._handle):
        self._raise_native()


@native_call
def step(self: Any, samples: Any, sampling_rate: int = 16000) -> float:
    """Return the speech probability for one 32 ms chunk."""
    chunk = self._chunk_size(sampling_rate)
    audio = self._pcm(samples)
    if audio.size != chunk:
        raise ValueError(f"Silero VAD step requires exactly {chunk} samples")
    out = C.c_float()
    flag = int(getattr(self, "use_cuda_graph", 0))
    if self._lib.tf_silero_vad_step(
        self._handle, audio.ctypes.data, audio.size, sampling_rate, flag, C.byref(out)
    ):
        self._raise_native()
    return out.value


@native_call
def process_batch_cuda(self: Any, samples: Any, sampling_rate: int = 16000) -> np.ndarray:
    """Return all chunk probabilities, zero-padding a partial final chunk."""
    chunk = self._chunk_size(sampling_rate)
    audio = self._pcm(samples)
    out = np.empty((audio.size + chunk - 1) // chunk, dtype=np.float32)
    if self._lib.tf_silero_vad_process_batch(
        self._handle,
        audio.ctypes.data,
        audio.size,
        sampling_rate,
        int(self.use_cuda_graph),
        out.ctypes.data,
    ):
        self._raise_native()
    return out


@native_call
def process_batch_metal(
    self: Any,
    samples: Any,
    sampling_rate: int = 16000,
    *,
    interactive: bool | None = None,
) -> np.ndarray:
    """Return all chunk probabilities, zero-padding a partial final chunk."""
    chunk = self._chunk_size(sampling_rate)
    audio = self._pcm(samples)
    out = np.empty((audio.size + chunk - 1) // chunk, dtype=np.float32)
    mode = self.interactive if interactive is None else interactive
    if self._lib.tf_silero_vad_process_batch(
        self._handle,
        audio.ctypes.data,
        audio.size,
        sampling_rate,
        int(mode),
        out.ctypes.data,
    ):
        self._raise_native()
    return out


@native_call
def predict_clip(
    self: Any, samples: Any, sampling_rate: int
) -> tuple[np.ndarray, np.ndarray]:
    """Start a new v5 clip and return scores and the final LSTM state."""
    audio = self._pcm(samples)
    size = self._chunk_size(sampling_rate)
    flag = int(getattr(self, "use_cuda_graph", 0))
    return _silero_clip.predict(
        self._lib, self._handle, audio, sampling_rate, size, flag
    )


COMMON_METHODS: dict[str, Any] = {
    "_raise_native": _raise_native,
    "_chunk_size": _chunk_size,
    "_pcm": staticmethod(_pcm),
    "reset": reset,
    "step": step,
    "predict_clip": predict_clip,
}
CUDA_METHODS: dict[str, Any] = {**COMMON_METHODS, "process_batch": process_batch_cuda}
METAL_METHODS: dict[str, Any] = {**COMMON_METHODS, "process_batch": process_batch_metal}


def make_silero_vad_from_pretrained(pack_fn: Any, default_cache_dir_fn: Any) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any], checkpoint: Any, *, tfw_path: str | Path | None = None, **kwargs: Any
    ) -> Any:
        """Pack a local v5 checkpoint and open the resulting weights."""
        packed = pack_fn(
            checkpoint, tfw_path or default_cache_dir_fn("silero_vad") / "silero_vad.tfw"
        )
        return cls(packed, **kwargs)

    return from_pretrained
