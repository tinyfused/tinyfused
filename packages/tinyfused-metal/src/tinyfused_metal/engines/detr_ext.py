# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal DETR Family Engine (RT-DETR v2, Table Transformer, Grounding DINO)."""

from __future__ import annotations

import ctypes
import pathlib

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.detr_ext import (
    DETR_EXT_METHODS,
    bind_detr_ext_lib,
    check_detr_ext_create,
    init_detr_ext_meta,
)

from tinyfused_metal import load_library
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "detr_ext", lambda lib: bind_detr_ext_lib(lib, cuda=False), lib_path
    )


@attach_methods(DETR_EXT_METHODS, destroy_fn="tf_detr_ext_destroy", context_manager=False)
class BareMetalDetrExt(NativeCalls):
    """Unified Bare-Metal RT-DETR v2 / Table Transformer / Grounding DINO decoder engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_detr_ext_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_detr_ext_create(
            self._lib, self._lib.tf_detr_ext_create(None, str(path).encode())
        )
