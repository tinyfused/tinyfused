# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal Extended ASR engine (Parakeet CTC, Cohere 2.0, Voxtral)."""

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

from tinyfused_metal import _dropin, load_library
from tinyfused_metal._dropin import ModelPatches
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "asr_ext", lambda lib: bind_asr_ext_lib(lib, cuda=False), lib_path
    )


@attach_methods(
    make_asr_ext_methods("tinyfused_metal.packers.asr_ext", cuda=False),
    destroy_fn="tf_asr_ext_destroy",
    context_manager=False,
)
class BareMetalAsrExt(NativeCalls):
    """Unified Bare-Metal FastConformer-CTC / Cohere-2.0 / Voxtral / HF Whisper engine."""

    has_tensor_api = True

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
    """Accelerate HF Whisper models on Metal via Bare-Metal asr_ext."""
    return _asr_ext.install(_dropin, _patches, BareMetalAsrExt, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore original HF Whisper loaders."""
    _patches.uninstall()
