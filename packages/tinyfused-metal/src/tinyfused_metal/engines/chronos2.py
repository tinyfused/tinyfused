# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for tinyfused bare-Metal Chronos-2 Engine."""

from __future__ import annotations

import ctypes
from pathlib import Path

from tinyfused_runtime import _chronos2
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.chronos2 import (
    bind_chronos2_lib,
    finish_chronos2_init,
    init_chronos2_meta,
    make_chronos2_methods,
)

from tinyfused_metal import load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

from .. import _dropin


def _load_lib(lib_path: Path | None = None) -> ctypes.CDLL:
    return bind_chronos2_lib(load_library("chronos2", lib_path=lib_path), cuda=False)


@attach_methods(
    make_chronos2_methods(
        cuda=False,
        packer_module="tinyfused_metal.packers.chronos2",
        default_cache_dir_fn=default_cache_dir,
        default_layers_per_commit=-1,
    ),
    destroy_fn="tf_chronos2_destroy",
    context_manager=False,
)
class BareMetalChronos2(NativeCalls):
    """Zero-PyTorch bare-Metal Apple Silicon Chronos-2 Forecasting Engine."""

    pass_positions = 100  # what a pass costs besides its rows, in positions of one row

    def __init__(
        self,
        tfw_path: str | Path,
        layers_per_commit: int = -1,
        lib_path: str | Path | None = None,
    ) -> None:
        self.layers_per_commit = int(layers_per_commit)
        self._lib = _load_lib(Path(lib_path) if lib_path else None)
        path = init_chronos2_meta(self, tfw_path)
        common_msl = str(shader_path("tf_metal_common.metal", "chronos2")).encode()
        c2_msl = str(shader_path("tf_chronos2.metal", "chronos2")).encode()
        validate_tfw(path)
        self._handle = self._lib.tf_chronos2_create(common_msl, c2_msl, str(path).encode())
        finish_chronos2_init(self)


_patches = _dropin.ModelPatches("chronos2")


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Accelerate the Chronos-2 model step with the original SDK pipeline."""
    return _chronos2.install(
        _patches, _dropin, BareMetalChronos2.from_pretrained, "mps", cache_dir
    )


def uninstall() -> None:
    """Restore the Chronos-2 loader and pipelines."""
    _patches.uninstall()
