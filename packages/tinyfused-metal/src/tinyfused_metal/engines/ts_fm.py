# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal Time-Series Foundation Engine."""

from __future__ import annotations

import ctypes
import pathlib

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.ts_fm import (
    TS_FM_METHODS,
    bind_ts_fm_lib,
    check_ts_fm_create,
    init_ts_fm_meta,
)

from tinyfused_metal import load_library
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "ts_fm", lambda lib: bind_ts_fm_lib(lib, cuda=False), lib_path
    )


@attach_methods(TS_FM_METHODS, destroy_fn="tf_ts_fm_destroy", context_manager=False)
class BareMetalTsFm(NativeCalls):
    """Unified Bare-Metal TimesFM 2.5 / Kronos / TTM / PatchTST-FM engine."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_ts_fm_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_ts_fm_create(
            self._lib, self._lib.tf_ts_fm_create(None, str(path).encode())
        )
