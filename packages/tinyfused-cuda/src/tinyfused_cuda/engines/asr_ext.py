# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA Extended ASR engine (HF Whisper, FastConformer CTC, Voxtral)."""

from __future__ import annotations

import ctypes
import pathlib

from tinyfused_runtime import _asr_ext
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.asr_ext import (
    bind_asr_ext_lib,
    check_asr_ext_create,
    init_asr_ext_meta,
    make_asr_ext_methods,
)

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._dropin import ModelPatches
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "asr_ext", lambda lib: bind_asr_ext_lib(lib, cuda=True), lib_path
    )


@attach_methods(
    make_asr_ext_methods("tinyfused_cuda.packers.asr_ext", cuda=True),
    destroy_fn="tf_asr_ext_destroy",
    context_manager=False,
)
class BareCudaAsrExt(NativeCalls):
    """Unified Bare-CUDA HF Whisper / FastConformer-CTC / Voxtral engine."""

    # `whisper_generate_device` writes texts with timestamps, too.
    whisper_times = True

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_asr_ext_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_asr_ext_create(
            self._lib, self._lib.tf_asr_ext_create(None, str(path).encode())
        )


_patches = ModelPatches("asr_ext")


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Install drop-in CUDA hooks for Hugging Face Whisper ASR models."""
    return _asr_ext.install(_dropin, _patches, BareCudaAsrExt, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore patched Hugging Face Whisper loaders and close native handles."""
    _patches.uninstall()
