# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal 3D Generation Engine (TRELLIS / TRELLIS.2 / SF3D)."""

from __future__ import annotations

import ctypes
import pathlib

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.trellis3d import (
    bind_trellis3d_lib,
    check_trellis3d_create,
    init_trellis3d_meta,
    trellis3d_forward_metal,
)

from tinyfused_metal import load_library
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "trellis3d", lambda lib: bind_trellis3d_lib(lib, cuda=False), lib_path
    )


@attach_methods(
    {"forward": trellis3d_forward_metal},
    destroy_fn="tf_trellis3d_destroy",
    context_manager=False,
)
class BareMetalTrellis3d(NativeCalls):
    """Unified Bare-Metal TRELLIS / TRELLIS.2 Sparse Structure Flow Transformer & SF3D engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_trellis3d_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_trellis3d_create(
            self._lib, self._lib.tf_trellis3d_create(None, str(path).encode())
        )
