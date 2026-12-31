# SPDX-License-Identifier: MIT
"""Bare-CUDA RGB super-resolution for SPAN and RRDBNet."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime._spandrel import LiveNetwork, SpandrelHook
from tinyfused_runtime.engines import super_res as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from .. import _dropin
from .._dropin import ModelPatches, cached_pack
from .._native import NativeCalls
from .._suite import cdll
from ..packers.super_res import PACK_VERSION, PACKER_FORMAT, pack_super_res_weights
from ..tfw import validate_tfw


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_super_res_lib(
        lib_path,
        lib_name="libtf_super_res_cuda.so",
        env_var="TINYFUSED_CUDA_LIB_DIR",
        pkg_file=__file__,
        loader=cdll,
        bind_plan=False,
    )


@attach_methods(_shared.CUDA_METHODS, destroy_fn="tf_super_res_destroy")
class BareCudaSuperRes(NativeCalls):
    """Run a packed SPAN or RRDBNet model on contiguous RGB images."""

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
        meta = validate_tfw(self.tfw_path)
        self.arch, self.scale = _shared.parse_super_res_meta(meta, PACKER_FORMAT)
        self.interactive = interactive
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_super_res_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            device_id,
        )
        if not self._handle:
            self._raise_native()

    from_pretrained = _shared.make_super_res_from_pretrained(pack_super_res_weights)


_patches = ModelPatches("super_res")


def _load_realesrgan(model: Any) -> BareCudaSuperRes:
    return _shared.load_realesrgan(
        model,
        dropin=_dropin,
        pack_fn=pack_super_res_weights,
        engine_cls=BareCudaSuperRes,
    )


def _attach_realesrgan(model: Any) -> tuple[BareCudaSuperRes, LiveNetwork]:
    return _shared.attach_realesrgan(model, dropin=_dropin, loader=_load_realesrgan)


def _supported_image(torch: Any, model: Any, image: Any) -> bool:
    return _shared.supported_image(_dropin, torch, model, image)


_process = _shared.make_process(
    _dropin, _patches, _attach_realesrgan, _supported_image
)


def _open_spandrel(path: Path, arch: str, scale: int, digest: str) -> BareCudaSuperRes:
    packed = cached_pack(
        "super_res",
        path,
        lambda src, out: pack_super_res_weights(src, out, arch=arch, scale=scale),
        digest,
        version=PACK_VERSION,
    )
    return BareCudaSuperRes(packed)


_spandrel = SpandrelHook(_dropin, _patches, _open_spandrel, _supported_image)


def install() -> bool:
    """Accelerate Real-ESRGAN and compatible Spandrel image descriptors."""
    return _patches.install(
        ("realesrgan", "RealESRGANer", "process", _process),
        ("spandrel", "ModelLoader", "load_from_file", _spandrel.wrap),
    )


def uninstall() -> None:
    """Restore the upstream super-resolution interfaces."""
    _patches.uninstall()
