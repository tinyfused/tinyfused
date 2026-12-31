# SPDX-License-Identifier: MIT
"""Bare-CUDA multi-view camera, depth and point-map inference."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines import vggt as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.vggt import OUTPUTS, _identity

from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.vggt import (
    MODEL_ID,
    PACKER_FORMAT,
    VERSION,
    pack_vggt_weights,
)
from tinyfused_cuda.tfw import tfw_sidecar_path, validate_tfw

from .. import _dropin
from .._suite import cdll


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_vggt_lib(
        lib_path,
        lib_name="libtf_vggt_cuda.so",
        env_var="TINYFUSED_CUDA_LIB_DIR",
        pkg_file=__file__,
        loader=cdll,
    )


@attach_methods(_shared.METHODS, destroy_fn="tf_vggt_destroy")
class BareCudaVGGT(NativeCalls):
    """Own a VGGT GPU engine and its reconstruction workspace."""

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
        self.tfw_path = Path(tfw_path).resolve()
        sidecar = tfw_sidecar_path(self.tfw_path)
        identity = (_identity(self.tfw_path), _identity(sidecar))
        meta = validate_tfw(self.tfw_path)
        self.patch_size = _shared.parse_vggt_patch_size(
            meta, packer_format=PACKER_FORMAT, expected_version=VERSION
        )
        self.interactive = bool(interactive)
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_vggt_create(
            os.fsencode(self.tfw_path),
            os.fsencode(Path(shader_path).resolve())
            if shader_path is not None
            else None,
            device_id,
        )
        if not self._handle:
            self._raise_native()
        _shared.verify_vggt_identity(self, identity, sidecar)

    from_pretrained = _shared.make_vggt_from_pretrained(pack_vggt_weights, MODEL_ID)


VGGT = BareCudaVGGT
_patches = _dropin.ModelPatches("vggt", runs_engine=False)


def install() -> bool:
    """Enable the FP32 rotation kernel inside the official VGGT model."""
    from tinyfused_runtime import _vggt

    from . import _vggt_rope

    return _vggt.install(_dropin, _patches, _vggt_rope)


def uninstall() -> None:
    """Restore the loader and each model's original forward methods."""
    _patches.uninstall()
