# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in hook for Bare-Metal Swin Transformer & SegFormer Engine."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines import swin_segformer as _shared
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
        "swin_segformer",
        lambda lib: _shared.bind_swin_segformer_lib(lib, cuda=False),
        lib_path,
    )


class BareMetalSwinSegFormer(NativeCalls):
    """Unified Bare-Metal Swin Transformer & SegFormer engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        self._lib = _load_lib(lib_path)
        _shared.init_swin_segformer_state(self, tfw_path, cuda=False)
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
    ) -> BareMetalSwinSegFormer:
        """Pack a live HF Swin or SegFormer model and open a BareMetalSwinSegFormer handle."""
        from tinyfused_metal.packers.swin_segformer import PACK_VERSION, pack_hf_swin_segformer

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
    def segment_segformer(self, img_nhwc: np.ndarray) -> np.ndarray:
        return _shared.segment_segformer_nhwc(self, img_nhwc, slice_output=True)

    @native_call
    def forward_swin_device(self, pixel_values: Any) -> Any:
        """Run NCHW FP16/FP32 Swin forward on an Apple Silicon MPS tensor."""
        return _shared.forward_swin_metal(self, pixel_values)

    @native_call
    def has_room(self, pixel_values: Any) -> bool:
        """Whether the GPU has the memory for this batch, which the engine then holds for it."""
        if self.mode == 0:
            return True
        batch, _, height, width = pixel_values.shape
        half = pixel_values.element_size() == 2
        return bool(self._lib.tf_segformer_has_room(self._handle, half, batch, height, width))

    @native_call
    def forward_segformer_device(self, pixel_values: Any) -> Any:
        """Run NCHW FP16/FP32 SegFormer forward on an Apple Silicon MPS tensor."""
        return _shared.forward_segformer_metal(self, pixel_values)


_SWIN_SEG_PATCHES = ModelPatches("swin_segformer")


def install(cache_dir: str | pathlib.Path | None = None) -> bool:
    """Install drop-in Metal hooks for HF Swin and SegFormer models."""
    from tinyfused_runtime import _swin_segformer

    from tinyfused_metal import _dropin, _photo

    return _swin_segformer.install(
        _dropin,
        _SWIN_SEG_PATCHES,
        BareMetalSwinSegFormer,
        cache_dir=cache_dir,
        device_type="mps",
        attached=_photo.attach_to("swin_segformer", _load_lib),
        more=_photo.targets(
            "ImageClassificationPipeline",
            "ImageFeatureExtractionPipeline",
            "ImageSegmentationPipeline",
        ),
    )


def uninstall() -> None:
    """Restore original HF Swin and SegFormer loaders and close native handles."""
    from tinyfused_metal import _photo

    _SWIN_SEG_PATCHES.uninstall()
    _photo.detach("swin_segformer")
