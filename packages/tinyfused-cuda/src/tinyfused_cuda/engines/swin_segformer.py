# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA Swin Transformer & SegFormer Engine."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines import swin_segformer as _shared
from tinyfused_runtime.engines._ctypes_wrapper import load_bound_lib

from tinyfused_cuda import load_library
from tinyfused_cuda._dropin import ModelPatches
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.tfw import validate_tfw

_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library,
        _BOUND_LIBS,
        "swin_segformer",
        lambda lib: _shared.bind_swin_segformer_lib(lib, cuda=True),
        lib_path,
    )


class BareCudaSwinSegFormer(NativeCalls):
    """Unified Bare-CUDA Swin Transformer & SegFormer engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        self._lib = _load_lib(lib_path)
        _shared.init_swin_segformer_state(self, tfw_path, cuda=True)
        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_swin_segformer_create(None, str(self.tfw_path).encode())
        _shared.check_swin_segformer_handle(self)

    @classmethod
    def from_model(
        cls,
        model: Any,
        cache_dir: str | pathlib.Path | None = None,
        *,
        lib_path: str | pathlib.Path | None = None,
    ) -> BareCudaSwinSegFormer:
        """Pack a live HF Swin or SegFormer model and open a BareCudaSwinSegFormer handle."""
        from tinyfused_cuda.packers.swin_segformer import PACK_VERSION, pack_hf_swin_segformer

        return _shared.swin_segformer_from_model(
            cls,
            model,
            pack_version=PACK_VERSION,
            pack_fn=pack_hf_swin_segformer,
            cache_dir=cache_dir,
            lib_path=lib_path,
        )

    @native_close
    def close(self) -> None:
        _shared.close_swin_segformer_engine(self)

    def __del__(self) -> None:
        self.close()

    def _swin_out_shape(self, H: int, W: int) -> tuple[int, int]:
        return _shared.swin_out_shape(self, H, W)

    @native_call
    def classify_swin(self, img_nhwc: np.ndarray) -> np.ndarray:
        return _shared.classify_swin_nhwc(self, img_nhwc)

    @native_call
    def forward_swin_device(self, pixel_values: Any) -> Any:
        """Zero-copy GPU-to-GPU NCHW Swin forward on a CUDA FP16/FP32 tensor."""
        return _shared.forward_swin_cuda(self, pixel_values)

    @native_call
    def segment_segformer(self, img_nhwc: np.ndarray) -> np.ndarray:
        return _shared.segment_segformer_nhwc(self, img_nhwc, slice_output=False)

    @native_call
    def forward_segformer_device(self, pixel_values: Any) -> Any:
        """Zero-copy GPU-to-GPU NCHW SegFormer forward on a CUDA FP16/FP32 tensor."""
        return _shared.forward_segformer_cuda(self, pixel_values)


_SWIN_SEG_PATCHES = ModelPatches("swin_segformer")


def install(cache_dir: str | pathlib.Path | None = None) -> bool:
    """Install drop-in CUDA hooks for HF Swin and SegFormer models."""
    from tinyfused_runtime import _swin_segformer

    from tinyfused_cuda import _dropin, _photo

    return _swin_segformer.install(
        _dropin,
        _SWIN_SEG_PATCHES,
        BareCudaSwinSegFormer,
        cache_dir=cache_dir,
        attached=_photo.attach_other("swin_segformer"),
        more=_photo.targets("ViT", "Segformer"),
    )


def uninstall() -> None:
    """Restore original HF Swin and SegFormer loaders and close native handles."""
    from tinyfused_cuda import _photo

    _SWIN_SEG_PATCHES.uninstall()
    _photo.detach("swin_segformer")
