# SPDX-License-Identifier: MIT
"""Bare Metal ZONOS3 Mini with preset voices and external speaker embeddings."""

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

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.packers.zonos3 import (
    DEFAULT_VOICE,
    FORMAT,
    MODEL_ID,
    pack_zonos3_weights,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_LIB_FILE = "libtf_zonos3.dylib"
_SHADER = "tf_zonos3.metal"
_SHLIB_ENV = "TINYFUSED_METAL_LIB_DIR"


def _library(path: Path | None) -> ctypes.CDLL:
    return load_zonos3_lib(
        path,
        cuda=False,
        lib_file=_LIB_FILE,
        env_var=_SHLIB_ENV,
        pkg_file=__file__,
        loader=ctypes.CDLL,
        load_library=load_library,
    )


@attach_methods(
    ZONOS3_DECODER_METHODS,
    destroy_fn="tf_zonos3_destroy",
    context_manager=False,
)
class Zonos3Decoder(NativeCalls):
    """The codec decoder alone, with the FP32 activations of the original."""

    # Only the engine of the whole model has a device to choose.
    _device: int | None = None

    def __init__(
        self,
        weights: str | Path,
        *,
        lib_path: Path | None = None,
        shader: Path | None = None,
    ) -> None:
        self._handle: int | None = None
        self._weights = Path(weights)
        manifest = validate_tfw(self._weights)
        if manifest.get("format") != FORMAT:
            raise ValueError("Expected ZONOS3 weights")
        self._tensors: dict[str, Any] = manifest["tensors"]
        self._config: dict[str, Any] = manifest.get("config", {})
        self._lib = _library(lib_path)
        source = shader if shader is not None else shader_path(_SHADER, "zonos3")
        paths = os.fsencode(self._weights), os.fsencode(source)
        self._handle = (
            self._lib.tf_zonos3_decoder_create(*paths)
            if self._device is None
            else self._lib.tf_zonos3_create(*paths, self._device)
        )
        if not self._handle:
            raise RuntimeError(self._error())

    @native_call
    def decode_kernels(self) -> int:
        """Metal kernels encoded by the last completed decode."""
        return int(self._lib.tf_zonos3_decode_kernels(self._handle))


@attach_methods(
    make_zonos3_methods(
        has_gpu_generate=False,
        model_id=MODEL_ID,
        default_voice=DEFAULT_VOICE,
        pack_weights_fn=pack_zonos3_weights,
        default_cache_dir_fn=default_cache_dir,
    ),
    destroy_fn=None,
    finalizer=False,
)
class BareMetalZonos3(Zonos3Decoder):
    """One cached backbone state and a 44.1 kHz decoder on the local GPU."""

    sample_rate = SAMPLE_RATE
    frame_rate = FRAME_RATE
    samples_per_frame = SAMPLES_PER_FRAME

    _tokenizer: Any = None

    def __init__(
        self,
        weights: str | Path,
        *,
        lib_path: Path | None = None,
        shader: Path | None = None,
        device: int = 0,
    ) -> None:
        self._device = device
        super().__init__(weights, lib_path=lib_path, shader=shader)


_PATCHES = _dropin.ModelPatches("zonos3")


def install() -> bool:
    """Decode whole utterances of the MLX package natively."""
    from . import _zonos_decoder

    return _zonos_decoder.install(_PATCHES, Zonos3Decoder)


def uninstall() -> None:
    """Restore the MLX decoder and release the native engines."""
    _PATCHES.uninstall()


__all__ = [
    "AUDIO_PAD",
    "AUDIO_VOCAB",
    "BareMetalZonos3",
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
    "Zonos3Decoder",
    "install",
    "uninstall",
]
