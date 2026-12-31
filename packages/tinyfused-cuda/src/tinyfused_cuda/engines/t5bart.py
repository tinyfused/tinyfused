# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper and drop-in hook for Bare-CUDA T5 / mT5 / UMT5 / BART / mBART."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.t5bart import (
    T5BART_TARGET_CLASSES as _TARGET_CLASSES,
    bind_t5bart_lib,
    check_t5bart_create,
    init_t5bart_meta,
    install_t5bart,
    load_t5bart_dropin,
    make_t5bart_methods,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, cached_pack, snapshot_path

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "t5bart", lambda lib: bind_t5bart_lib(lib, cuda=True), lib_path
    )


@attach_methods(
    make_t5bart_methods(
        cuda=True,
        packer_module="tinyfused_cuda.packers.t5bart",
        default_cache_dir_fn=default_cache_dir,
    ),
    destroy_fn="tf_t5bart_destroy",
    context_manager=False,
)
class BareCudaT5Bart(NativeCalls):
    """Unified Bare-CUDA T5 / mT5 / UMT5 / BART / mBART engine."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_t5bart_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_t5bart_create(
            self._lib, self._lib.tf_t5bart_create(None, str(path).encode())
        )
        beams = getattr(self._lib, "tf_t5bart_max_beams", None)
        self.max_beams = int(beams(self._handle)) if beams else 0


_patches = ModelPatches("t5bart")


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> BareCudaT5Bart:
    return load_t5bart_dropin(
        BareCudaT5Bart,
        "tinyfused_cuda.packers.t5bart",
        cached_pack,
        snapshot_path,
        ref,
        model,
        options,
        allow_fp32=True,
    )


def install() -> bool:
    """Accelerate Hugging Face T5 / Flan-T5 / mT5 / UMT5 / BART / mBART models."""
    return install_t5bart(
        _patches,
        _dropin,
        lambda ref, model, options: _load_dropin(ref, model, options),
        _TARGET_CLASSES,
        fp32=True,
    )


def uninstall() -> None:
    """Restore upstream T5 / BART loaders and models."""
    _patches.uninstall()
