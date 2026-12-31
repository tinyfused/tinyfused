# SPDX-License-Identifier: Apache-2.0
"""Bare-Metal RF-DETR inference for a single RGB image."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime._native_hooks import UPSTREAMS
from tinyfused_runtime.engines import rf_detr as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from tinyfused_metal import _dropin
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.rf_detr import (
    PACKER_FORMAT,
    VARIANTS,
    pack_rf_detr_weights,
)
from tinyfused_metal.tfw import tfw_sidecar_path, validate_tfw


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_rf_detr_lib(
        lib_path,
        lib_name="libtf_rf_detr_metal.dylib",
        env_var="TINYFUSED_METAL_LIB_DIR",
        pkg_file=__file__,
        loader=C.CDLL,
    )


@attach_methods(_shared.METHODS, destroy_fn="tf_rf_detr_destroy")
class RFDETR(NativeCalls):
    """Run RF-DETR and return raw class logits and normalized cxcywh boxes."""

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device: int = 0,
        interactive: bool = False,
    ) -> None:
        self._handle = None
        self.tfw_path = Path(tfw_path).resolve()
        sidecar = tfw_sidecar_path(self.tfw_path)
        try:
            identity = (self.tfw_path.stat(), sidecar.stat())
        except FileNotFoundError:
            validate_tfw(self.tfw_path)
            raise
        manifest = validate_tfw(self.tfw_path)
        self._output_dims = _shared.parse_rf_detr_dims(
            manifest, packer_format=PACKER_FORMAT, variants=VARIANTS
        )
        self.interactive = bool(interactive)
        self._lib = _load(lib_path)
        shader = (
            os.fsencode(Path(shader_path).resolve())
            if shader_path is not None
            else None
        )
        self._handle = self._lib.tf_rf_detr_create(
            os.fsencode(self.tfw_path), shader, device
        )
        if not self._handle:
            self._raise_native()
        _shared.verify_rf_detr_identity(self, identity, sidecar)

    from_pretrained = _shared.make_rf_detr_from_pretrained(pack_rf_detr_weights)


_patches = _dropin.ModelPatches("rf_detr")


def install() -> bool:
    """Attach only to runtimes that register the Transformers Nano loader."""
    if UPSTREAMS.get("rf_detr") != ("transformers",):
        return False
    from . import _rf_residual

    return _rf_residual.install(_dropin, _patches)


def uninstall() -> None:
    """Restore the SDK loader and the original vision encoders."""
    _patches.uninstall()
