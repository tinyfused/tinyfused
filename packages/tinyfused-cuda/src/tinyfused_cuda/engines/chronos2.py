# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for tinyfused Bare-CUDA Chronos-2 Engine."""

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

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _dropin


def _load_lib(lib_path: Path | str | None = None) -> ctypes.CDLL:
    return bind_chronos2_lib(
        load_library("chronos2", Path(lib_path) if lib_path is not None else None),
        cuda=True,
    )


@attach_methods(
    make_chronos2_methods(
        cuda=True,
        packer_module="tinyfused_cuda.packers.chronos2",
        default_cache_dir_fn=default_cache_dir,
    ),
    destroy_fn="tf_chronos2_destroy",
    context_manager=False,
)
class BareCudaChronos2(NativeCalls):
    """Zero-PyTorch Bare-CUDA (NVRTC + cuBLASLt + CUDA Graphs) Chronos-2 Engine."""

    pass_positions = 500  # what a pass costs besides its rows, in positions of one row
    table_positions = 50  # and what a table inside of a pass costs
    most_tables = 16

    def __init__(
        self,
        tfw_path: str | Path,
        use_cuda_graph: bool = True,
        lib_path: str | Path | None = None,
    ) -> None:
        self.use_cuda_graph = bool(use_cuda_graph)
        self._lib = _load_lib(lib_path)
        path = init_chronos2_meta(self, tfw_path)
        validate_tfw(path)
        self._handle = self._lib.tf_chronos2_create(None, None, str(path).encode())
        finish_chronos2_init(self, cuda=True)


__all__ = ["BareCudaChronos2"]

_patches = _dropin.ModelPatches("chronos2")


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Accelerate the Chronos-2 model step with the original SDK pipeline."""
    return _chronos2.install(
        _patches, _dropin, BareCudaChronos2.from_pretrained, "cuda", cache_dir
    )


def uninstall() -> None:
    """Restore the Chronos-2 loader and pipelines."""
    _patches.uninstall()
