# SPDX-License-Identifier: MIT
"""Bare-CUDA inference for the TabICL v1 classifier."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime._tabicl import (
    NO_MEMORY,
    TOO_LARGE,
    ClassifierHook,
    _ensemble_members as _ensemble_members,
    checkpoint_file,
)
from tinyfused_runtime.engines import tabicl as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from .. import _dropin
from .._dropin import cached_pack
from .._native import NativeCalls
from .._suite import cdll
from ..packers.tabicl import _validate_tabicl_manifest
from ..tfw import validate_tfw

_LIB_NAME = "libtf_tabicl_cuda.so"


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_tabicl_lib(
        lib_path,
        lib_name=_LIB_NAME,
        env_var="TINYFUSED_CUDA_LIB_DIR",
        pkg_file=__file__,
        loader=cdll,
    )


@attach_methods(_shared.METHODS, destroy_fn="tf_tabicl_destroy")
class BareCudaTabICL(NativeCalls):
    """Run a TabICL classifier on one table. Training rows come first."""

    _handle: int | None = None

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device_id: int = 0,
        interactive: bool = False,
    ) -> None:
        meta = validate_tfw(tfw_path)
        self.config = _validate_tabicl_manifest(Path(tfw_path), meta)
        self.max_classes = self.config["max_classes"]
        self.interactive = interactive
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_tabicl_create(
            os.fsencode(tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            device_id,
        )
        if not self._handle:
            self._raise_native()


def _load_dropin(model: Any) -> BareCudaTabICL:
    from ..packers.tabicl import PACK_VERSION, pack_tabicl_weights

    return BareCudaTabICL(
        cached_pack(
            "tabicl",
            checkpoint_file(model),
            lambda src, out: pack_tabicl_weights(
                src, out, config={"normalize_input": 0, "projection_bits": 32}
            ),
            variant="fp32-queries-v1",
            version=PACK_VERSION,
        )
    )


_hook = ClassifierHook(_dropin, lambda model: _load_dropin(model), "cuda")


def install() -> bool:
    """Accelerate fitted numeric TabICL classification."""
    return _hook.install()


def uninstall() -> None:
    """Restore upstream TabICL class predictions."""
    _hook.uninstall()
