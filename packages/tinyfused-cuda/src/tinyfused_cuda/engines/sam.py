# SPDX-License-Identifier: MIT
"""Standalone SAM ViT-B model and predictor for CUDA."""

from __future__ import annotations

import ctypes
import os
import pathlib
from typing import Any

from tinyfused_runtime import _sam
from tinyfused_runtime.engines import sam as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.sam import (
    ResizeTransform as _BareCudaResizeTransform,
    _DummyImageEncoder,
)

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    lib = load_library("sam", pathlib.Path(lib_path) if lib_path is not None else None)
    if lib not in _BOUND_LIBS:
        _shared.bind_sam_lib(lib, is_cuda=True)
        _BOUND_LIBS.add(lib)
    return lib


def resolve_tfw_path(
    checkpoint: str | os.PathLike[str], cache_dir: pathlib.Path | None = None
) -> pathlib.Path:
    """Resolve or automatically pack a `.pth` (or pass through an existing `.tfw`) with zero torch import."""
    from tinyfused_cuda.packers.sam import pack_sam_weights

    return _shared.resolve_sam_tfw_path(
        checkpoint,
        cache_dir,
        default_cache_dir=default_cache_dir,
        pack_fn=pack_sam_weights,
    )


@attach_methods(_shared.MODEL_METHODS, destroy_fn="tf_sam_destroy", context_manager=False)
class BareCudaSam(NativeCalls):
    """Bare-CUDA SAM ViT-B model container (zero PyTorch memory)."""

    mask_threshold: float = 0.0
    image_format: str = "RGB"

    def __init__(
        self,
        checkpoint: str | os.PathLike[str],
        *,
        device_id: int = 0,
        cache_dir: pathlib.Path | None = None,
        lazy_torch: bool = True,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        self.checkpoint = str(checkpoint)
        self.tfw_path = resolve_tfw_path(checkpoint, cache_dir=cache_dir)
        self.device_id = int(device_id)
        self.lazy_torch = lazy_torch
        self.image_encoder = _DummyImageEncoder()
        self._device_str = f"cuda:{self.device_id}"

        validate_tfw(self.tfw_path)
        handle = self._lib.tf_sam_create(
            None,
            None,
            str(self.tfw_path).encode(),
            self.device_id,
        )
        if not handle:
            raise RuntimeError(
                f"tf_sam_create failed: {self._lib.tf_sam_last_error().decode()}"
            )
        self._handle = handle
        self._image_owner: Any = None
        self.device_info = self._lib.tf_sam_device_info(handle).decode(errors="replace")
        self.tinyfused: dict[str, Any] = {
            "backend": "tinyfused-bare-cuda-sam-vit_b",
            "device_info": self.device_info,
            "tfw_path": str(self.tfw_path),
            "lazy_torch": self.lazy_torch,
            "calls": {"set_image": 0, "predict": 0},
            "last_set_image_ms": 0.0,
            "last_enc_gpu_ms": 0.0,
            "last_predict_ms": 0.0,
        }

    @property
    @native_call
    def has_cuda_graph(self) -> bool:
        return bool(self._handle and self._lib.tf_sam_has_cuda_graph(self._handle))


@attach_methods(_shared.PREDICTOR_METHODS, context_manager=False, finalizer=False)
class BareCudaSamPredictor(NativeCalls):
    """Zero-PyTorch Bare-CUDA drop-in for `segment_anything.SamPredictor`."""

    def _native_owner(self) -> Any:
        return self.model


def load_vit_b(
    checkpoint: str | os.PathLike[str],
    *,
    device_id: int = 0,
    cache_dir: pathlib.Path | None = None,
    lazy_torch: bool = True,
    lib_path: str | pathlib.Path | None = None,
) -> BareCudaSam:
    """Zero-PyTorch loader for Bare-CUDA SAM ViT-B."""
    return BareCudaSam(
        checkpoint=checkpoint,
        device_id=device_id,
        cache_dir=cache_dir,
        lazy_torch=lazy_torch,
        lib_path=lib_path,
    )


_PATCHES = _dropin.ModelPatches("sam")


def _predictor(path: pathlib.Path, device: Any) -> BareCudaSamPredictor:
    return BareCudaSamPredictor(BareCudaSam(path, device_id=device.index))


def install() -> bool:
    """Preserve SamPredictor and attach a private ViT-B engine for eligible models."""
    from tinyfused_cuda.packers.sam import pack_state

    return _sam.install(_PATCHES, _dropin, "cuda", pack_state, _predictor)


def uninstall() -> None:
    """Restore the predictor constructor and all live predictors."""
    _PATCHES.uninstall()
