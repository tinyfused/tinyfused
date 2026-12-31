# SPDX-License-Identifier: MIT
"""Bare CUDA ZONOS3 Mini with preset voices and external speaker embeddings."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.zonos3 import (
    load_zonos3_lib,
    AUDIO_PAD,
    AUDIO_VOCAB,
    CODEBOOK_SIZE,
    CODEBOOKS,
    EOA,
    FRAME_RATE,
    MAX_CONTEXT,
    MAX_FRAMES,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    TEXT_PAD,
    ZONOS3_DECODER_METHODS,
    Sampling,
    Synthesis,
    address as _address,
    bind_zonos3_lib,
    checked_array as _array,
    checked_frames as _frames,
    delay_codes as _delay,
    make_zonos3_methods,
    pad_rows as _pad_rows,
    sample_token as _sample,
)

from tinyfused_cuda import load_library, shader_path
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.zonos3 import (
    DEFAULT_VOICE,
    FORMAT,
    MODEL_ID,
    pack_zonos3_weights,
)
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .._suite import cdll

_LIB_FILE = "libtf_zonos3_cuda.so"
_SHADER = "tf_zonos3_cuda.cuh"
_SHLIB_ENV = "TINYFUSED_CUDA_LIB_DIR"


def _library(path: Path | None) -> ctypes.CDLL:
    return load_zonos3_lib(
        path,
        cuda=True,
        lib_file=_LIB_FILE,
        env_var=_SHLIB_ENV,
        pkg_file=__file__,
        loader=cdll,
        load_library=load_library,
    )


@attach_methods(
    {
        **ZONOS3_DECODER_METHODS,
        **make_zonos3_methods(
            has_gpu_generate=True,
            model_id=MODEL_ID,
            default_voice=DEFAULT_VOICE,
            pack_weights_fn=pack_zonos3_weights,
            default_cache_dir_fn=default_cache_dir,
        ),
    },
    destroy_fn="tf_zonos3_destroy",
)
class BareCudaZonos3(NativeCalls):
    """One cached backbone state and a 44.1 kHz decoder on the local GPU."""

    sample_rate = SAMPLE_RATE
    frame_rate = FRAME_RATE
    samples_per_frame = SAMPLES_PER_FRAME

    def __init__(
        self,
        weights: str | Path,
        *,
        lib_path: Path | None = None,
        shader: Path | None = None,
        device: int = 0,
    ) -> None:
        self._handle: int | None = None
        self._weights = Path(weights)
        manifest = validate_tfw(self._weights)
        if manifest.get("format") != FORMAT:
            raise ValueError("Expected ZONOS3 weights")
        self._tensors: dict[str, Any] = manifest["tensors"]
        self._config: dict[str, Any] = manifest["config"]
        self._lib = _library(lib_path)
        self._tokenizer: Any = None
        source = shader if shader is not None else shader_path(_SHADER, "zonos3")
        self._handle = self._lib.tf_zonos3_create(
            os.fsencode(self._weights), os.fsencode(source), device
        )
        if not self._handle:
            raise RuntimeError(self._error())


__all__ = [
    "AUDIO_PAD",
    "AUDIO_VOCAB",
    "BareCudaZonos3",
    "CODEBOOKS",
    "CODEBOOK_SIZE",
    "EOA",
    "FRAME_RATE",
    "MAX_CONTEXT",
    "MAX_FRAMES",
    "SAMPLES_PER_FRAME",
    "SAMPLE_RATE",
    "Sampling",
    "Synthesis",
    "TEXT_PAD",
]
