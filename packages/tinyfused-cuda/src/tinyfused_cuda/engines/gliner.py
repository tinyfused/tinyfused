# SPDX-License-Identifier: Apache-2.0
"""Packed-token GLiNER span scoring through the native CUDA backend."""

from __future__ import annotations

import ctypes as C
import hashlib
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines import gliner as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from tinyfused_cuda._native import NativeCalls, native_close
from tinyfused_cuda.packers.gliner import (
    MODEL_ID,
    PACK_VERSION,
    PACKER_FORMAT,
    pack_gliner_weights,
)
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _dropin
from .._suite import load_library

_LIB_NAME = "libtf_gliner_cuda.so"
_LIB_DIR_ENV = "TINYFUSED_CUDA_LIB_DIR"


def _load(lib_path: str | Path | None) -> C.CDLL:
    if lib_path is None:
        root = os.environ.get(_LIB_DIR_ENV)
        override = Path(root) / _LIB_NAME if root else None
        lib = (
            load_library("gliner", lib_path=override)
            if override and override.is_file()
            else load_library("gliner")
        )
    else:
        lib = load_library("gliner", lib_path=Path(lib_path))
    return _shared.bind_gliner_lib(lib)


@attach_methods(_shared.METHODS)
class BareCudaGLiNER(NativeCalls):
    """Own a GPU GLiNER model and score spans over pretokenized input."""

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device_id: int = 0,
        interactive: bool = False,
    ) -> None:
        self._handle: int | None = None
        self.tfw_path = Path(tfw_path)
        self._meta = validate_tfw(self.tfw_path)
        if self._meta.get("format") != PACKER_FORMAT:
            raise ValueError("Expected a GLiNER weight file")
        self.interactive = interactive
        self._device_id = device_id
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_gliner_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            device_id,
        )
        if not self._handle:
            self._raise_native()
        self.max_width = self._meta["max_width"]
        self.bi_encoder = bool(self._meta["bi_encoder"])

    from_pretrained = _shared.make_gliner_from_pretrained(
        pack_gliner_weights, default_cache_dir, MODEL_ID
    )

    @native_close
    def close(self) -> None:
        if self._handle:
            # The destructor binds the engine's CUDA device. A caller may
            # have selected another one since loading the model.
            cuda = getattr(sys.modules.get("torch"), "cuda", None)
            guard = (
                cuda.device(self._device_id)
                if cuda is not None and cuda.is_initialized()
                else nullcontext()
            )
            with guard:
                self._lib.tf_gliner_destroy(self._handle)
                self._handle = None


_patches = _dropin.ModelPatches("gliner")


def install() -> bool:
    """Attach the GLiNER SDK entity prediction route."""
    from tinyfused_runtime import _gliner

    return _gliner.install(
        _dropin, _patches, BareCudaGLiNER, pack_gliner_weights, version=PACK_VERSION
    )


def uninstall() -> None:
    """Restore the upstream GLiNER loader and live predictors."""
    _patches.uninstall()
