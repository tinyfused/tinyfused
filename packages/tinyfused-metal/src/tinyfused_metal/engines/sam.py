# SPDX-License-Identifier: MIT
"""Standalone SAM ViT-B model and predictor for Metal."""

from __future__ import annotations

import ctypes
import os
import pathlib
from typing import Any

from tinyfused_runtime import _sam
from tinyfused_runtime.engines import sam as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.sam import (
    ResizeTransform as _BareMetalResizeTransform,
    _DummyImageEncoder,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.sam import pack_sam_weights
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_KIT_DIR = pathlib.Path(__file__).resolve().parent
_LIB: ctypes.CDLL | None = None

PROFILE_TO_LPC = {
    "throughput": 0,
    "balanced": 1,
    "interactive": -2,
    "interactive_ultra": -3,
}


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    _LIB = _shared.bind_sam_lib(load_library("sam"), is_cuda=False)
    return _LIB


def resolve_tfw_path(
    checkpoint: str | os.PathLike[str], cache_dir: pathlib.Path | None = None
) -> pathlib.Path:
    """Resolve or automatically pack a `.pth` (or pass through an existing `.tfw`) with zero torch import."""
    return _shared.resolve_sam_tfw_path(
        checkpoint,
        cache_dir,
        default_cache_dir=default_cache_dir,
        pack_fn=pack_sam_weights,
    )


@attach_methods(_shared.MODEL_METHODS, destroy_fn="tf_sam_destroy", context_manager=False)
class BareMetalSam(NativeCalls):
    """Bare-Metal Metal/MPS SAM ViT-B model container (zero PyTorch memory!)."""

    mask_threshold: float = 0.0
    image_format: str = "RGB"

    def __init__(
        self,
        checkpoint: str | os.PathLike[str],
        *,
        profile: str = "interactive",
        lpc: int | None = None,
        cache_dir: pathlib.Path | None = None,
        lazy_torch: bool = True,
    ) -> None:
        self._lib = _load_lib()
        self.checkpoint = str(checkpoint)
        self.tfw_path = resolve_tfw_path(checkpoint, cache_dir=cache_dir)
        self.profile = profile
        self.lpc = PROFILE_TO_LPC[profile] if lpc is None else int(lpc)
        self.lazy_torch = lazy_torch
        self.image_encoder = _DummyImageEncoder()
        self._device_str = "metal"

        msl_path = shader_path("tf_sam.metal", "sam")
        validate_tfw(self.tfw_path)
        handle = self._lib.tf_sam_create(
            str(msl_path).encode(), str(self.tfw_path).encode()
        )
        if not handle:
            raise RuntimeError(
                f"tf_sam_create failed: {self._lib.tf_sam_last_error().decode()}"
            )
        self._handle = handle
        self._image_owner: Any = None
        self.tinyfused: dict[str, Any] = {
            "backend": "tinyfused-bare-metal-sam-vit_b",
            "profile": self.profile,
            "lpc": self.lpc,
            "tfw_path": str(self.tfw_path),
            "lazy_torch": self.lazy_torch,
            "calls": {"set_image": 0, "predict": 0},
            "last_set_image_ms": 0.0,
            "last_predict_ms": 0.0,
        }


@attach_methods(_shared.PREDICTOR_METHODS, context_manager=False, finalizer=False)
class BareMetalSamPredictor(NativeCalls):
    """Zero-PyTorch bare-Metal drop-in for `segment_anything.SamPredictor`."""

    def _native_owner(self) -> Any:
        return self.model


def load_vit_b(
    checkpoint: str | os.PathLike[str],
    *,
    profile: str = "interactive",
    lpc: int | None = None,
    cache_dir: pathlib.Path | None = None,
    lazy_torch: bool = True,
) -> BareMetalSam:
    """Zero-PyTorch loader for SAM ViT-B."""
    return BareMetalSam(
        checkpoint=checkpoint,
        profile=profile,
        lpc=lpc,
        cache_dir=cache_dir,
        lazy_torch=lazy_torch,
    )


_PATCHES = _dropin.ModelPatches("sam")


def _predictor(path: pathlib.Path, device: Any) -> BareMetalSamPredictor:
    return BareMetalSamPredictor(BareMetalSam(path))


def install() -> bool:
    """Preserve SamPredictor and attach a private ViT-B engine for eligible models."""
    from tinyfused_metal.packers.sam import pack_state

    return _sam.install(_PATCHES, _dropin, "mps", pack_state, _predictor)


def uninstall() -> None:
    """Restore the predictor constructor and all live predictors."""
    _PATCHES.uninstall()
