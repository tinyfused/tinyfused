# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA SAM 2.1 (Hiera + Memory Attention) & SAM 3."""

from __future__ import annotations

import ctypes
import pathlib

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.sam23 import (
    SAM23_METHODS,
    bind_sam23_lib,
    check_sam23_create,
    init_sam23_meta,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(load_library, _BOUND_LIBS, "sam23", bind_sam23_lib, lib_path)


@attach_methods(SAM23_METHODS, destroy_fn="tf_sam23_destroy", context_manager=False)
class BareCudaSam23(NativeCalls):
    """Unified Bare-CUDA SAM 2.1 (Hiera + Memory Attention) & SAM 3 engine."""

    _validate_shapes = True

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_sam23_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_sam23_create(
            self._lib, self._lib.tf_sam23_create(None, str(path).encode())
        )
