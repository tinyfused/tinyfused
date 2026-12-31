# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA General NHWC CNN Graph Engine."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines import cnn as _shared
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
        "cnn",
        lambda lib: _shared.bind_cnn_lib(lib, cuda=True),
        lib_path,
    )


class BareCudaCnn(NativeCalls):
    """Unified Bare-CUDA NHWC CNN Graph Engine (ResNet, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO, PP-OCR)."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        _shared.init_cnn_state(self, tfw_path, cuda=True)
        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_cnn_create(None, str(self.tfw_path).encode())
        _shared.check_cnn_handle(self)

    @classmethod
    def from_model(
        cls,
        model: Any,
        cache_dir: str | pathlib.Path | None = None,
        *,
        lib_path: str | pathlib.Path | None = None,
    ) -> BareCudaCnn:
        """Pack a live Hugging Face ResNet/ConvNeXt model and open a BareCudaCnn handle."""
        from tinyfused_cuda.packers.cnn import PACK_VERSION, pack_hf_cnn

        return _shared.cnn_from_model(
            cls,
            model,
            pack_version=PACK_VERSION,
            pack_fn=pack_hf_cnn,
            cache_dir=cache_dir,
            lib_path=lib_path,
            include_timm_arch=True,
        )

    @native_close
    def close(self) -> None:
        _shared.close_cnn_engine(self)

    def __del__(self) -> None:
        self.close()

    def _infer_out_hwc(self, H: int, W: int) -> tuple[int, int, int]:
        return _shared.infer_cnn_out_hwc(self, H, W)

    @native_call
    def forward_nhwc(
        self, x_nhwc: np.ndarray, out_hw: tuple[int, int] | None = None
    ) -> np.ndarray:
        """Run the CNN graph on NHWC FP32 `[B, H, W, C]` -> `[B, out_dim]` or `[B, Ho, Wo, Co]`."""
        return _shared.cnn_forward_nhwc(self, x_nhwc, out_hw)

    @native_call
    def forward_nhwc_ptr(
        self,
        in_ptr: int,
        in_bytes: int,
        B: int,
        H: int,
        W: int,
        out_ptr: int,
        out_bytes: int,
        stream_handle: int = 0,
    ) -> tuple[int, int, int]:
        """Zero-copy GPU-to-GPU forward on device pointers (NHWC FP32)."""
        return _shared.cnn_forward_nhwc_ptr(
            self, in_ptr, in_bytes, B, H, W, out_ptr, out_bytes, stream_handle
        )

    @native_call
    def forward_nchw_device(self, pixel_values: Any) -> Any:
        """Zero-copy GPU-to-GPU NCHW forward on a CUDA FP16/FP32 tensor."""
        return _shared.cnn_forward_nchw_cuda(self, pixel_values)


_CNN_PATCHES = ModelPatches("cnn")


def install(cache_dir: str | pathlib.Path | None = None) -> bool:
    """Install drop-in CUDA hooks for HF ResNet and ConvNeXt models."""
    from tinyfused_runtime import _cnn

    from tinyfused_cuda import _dropin, _photo

    return _cnn.install(
        _dropin,
        _CNN_PATCHES,
        BareCudaCnn,
        cache_dir=cache_dir,
        attached=_photo.attach_other("cnn"),
        more=_photo.targets("ConvNext", "TimmWrapper"),
    )


def uninstall() -> None:
    """Restore original HF ResNet and ConvNeXt loaders and close native handles."""
    from tinyfused_cuda import _photo

    _CNN_PATCHES.uninstall()
    _photo.detach("cnn")
