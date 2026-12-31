# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in hook for Bare-Metal General NHWC CNN Graph Engine."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines import cnn as _shared
from tinyfused_runtime.engines._ctypes_wrapper import load_bound_lib

from tinyfused_metal import load_library
from tinyfused_metal._dropin import ModelPatches
from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal.tfw import validate_tfw

_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library,
        _BOUND_LIBS,
        "cnn",
        lambda lib: _shared.bind_cnn_lib(lib, cuda=False),
        lib_path,
    )


class BareMetalCnn(NativeCalls):
    """Unified Bare-Metal NHWC CNN Graph Engine (ResNet, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO, PP-OCR)."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        _shared.init_cnn_state(self, tfw_path, cuda=False)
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
    ) -> BareMetalCnn:
        """Pack a live Hugging Face ResNet/ConvNeXt model and open a BareMetalCnn handle."""
        from tinyfused_metal.packers.cnn import PACK_VERSION, pack_hf_cnn

        return _shared.cnn_from_model(
            cls,
            model,
            pack_version=PACK_VERSION,
            pack_fn=pack_hf_cnn,
            cache_dir=cache_dir,
            lib_path=lib_path,
            include_timm_arch=False,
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
    def forward_nchw_device(self, pixel_values: Any) -> Any:
        """Run NCHW FP16/FP32 forward on an Apple Silicon MPS tensor via Bare-Metal CNN."""
        return _shared.cnn_forward_nchw_metal(self, pixel_values)


_CNN_PATCHES = ModelPatches("cnn")


def install(cache_dir: str | pathlib.Path | None = None) -> bool:
    """Install drop-in Metal hooks for HF ResNet and ConvNeXt models and timm EfficientNet models."""
    from tinyfused_runtime import _cnn

    from tinyfused_metal import _dropin, _photo

    return _cnn.install(
        _dropin,
        _CNN_PATCHES,
        BareMetalCnn,
        cache_dir=cache_dir,
        device_type="mps",
        attached=_photo.attach_to("cnn", _load_lib),
        more=_photo.targets("ImageClassificationPipeline", "ImageFeatureExtractionPipeline"),
    )


def uninstall() -> None:
    """Restore the original loaders and close native handles."""
    from tinyfused_metal import _photo

    _CNN_PATCHES.uninstall()
    _photo.detach("cnn")
