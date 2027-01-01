# SPDX-License-Identifier: MIT
"""Drop-in & standalone Bare-CUDA engine for rembg (`birefnet-general`, MIT)."""

from __future__ import annotations

import ctypes
import os
import pathlib
import threading
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _birefnet
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.birefnet import (
    SUPPORTED_SESSIONS,
    BiRefNetRembgHook,
    bind_birefnet_lib,
    composite_rgba,
    ensure_birefnet_tfw,
    mask_u8_to_pil,
    pil_to_rgb_u8_1024,
    resolve_cache_dir,
    safe_del_close,
)

from tinyfused_cuda import _dropin, library_path, load_library
from tinyfused_cuda._dropin import (
    InPlacePatch,
    engine_uninstall,
    legacy_install,
    run_accelerated,
)
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

__version__ = "0.2.0-barecuda"
__all__ = [
    "SUPPORTED_SESSIONS",
    "StandaloneBiRefNet",
    "active_backend",
    "disable",
    "enable",
]

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()
_lib_lock = threading.Lock()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    with _lib_lock:
        lib = load_library(
            "birefnet", pathlib.Path(lib_path) if lib_path is not None else None
        )
        if lib not in _BOUND_LIBS:
            bind_birefnet_lib(lib, cuda=True)
            _BOUND_LIBS.add(lib)
        return lib


def _resolve_cache_dir(cache_dir: Optional[str] = None) -> pathlib.Path:
    return resolve_cache_dir(cache_dir, _hook.settings, default_cache_dir)


def _find_default_onnx() -> Optional[str]:
    for p in (
        # upstream cache: rembg's model directory, only read
        pathlib.Path.home()
        / ".rembg"
        / "models"
        / "birefnet-general"
        / "birefnet-general.onnx",
        pathlib.Path.home()
        / ".u2net"
        / "models"
        / "birefnet-general"
        / "birefnet-general.onnx",
        pathlib.Path.home() / ".u2net" / "birefnet-general.onnx",
    ):
        if p.exists():
            return str(p)
    return None


def _ensure_tfw(
    onnx_path: Optional[str], cache_dir: Optional[str] = None
) -> pathlib.Path:
    return ensure_birefnet_tfw(
        onnx_path,
        "fp16",
        cache_dir,
        _hook.settings,
        default_cache_dir,
        "tinyfused_cuda.packers.birefnet",
    )


@attach_methods(
    {"__del__": safe_del_close},
    destroy_fn="tf_bf_destroy",
    lib_attr="lib",
    context_manager=False,
    finalizer=False,
)
class StandaloneBiRefNet(NativeCalls):
    """Zero-rembg, zero-ONNX-Runtime, zero-PyTorch, zero-TensorRT Bare-CUDA BiRefNet-general engine."""

    def __init__(
        self,
        tfw_path: Optional[str | pathlib.Path] = None,
        onnx_path: Optional[str | pathlib.Path] = None,
        device_id: int = 0,
        cache_dir: Optional[str] = None,
        lib_path: Optional[str | pathlib.Path] = None,
    ) -> None:
        self.lib = _load_lib(lib_path)
        self.device_id = int(device_id)
        if tfw_path is None:
            if onnx_path is None:
                onnx_path = _find_default_onnx()
            tfw_path = _ensure_tfw(str(onnx_path) if onnx_path else None, cache_dir)
        self.tfw_path = pathlib.Path(tfw_path)

        validate_tfw(self.tfw_path)
        h = self.lib.tf_bf_create(
            None, None, str(self.tfw_path).encode(), self.device_id
        )
        if not h:
            err = self.lib.tf_bf_last_error().decode(errors="replace")
            raise RuntimeError(f"tf_bf_create failed: {err}")
        self._handle = h
        self.device_info = self.lib.tf_bf_device_info(h).decode(errors="replace")
        self._mask1024 = np.empty((1024, 1024), dtype=np.uint8)
        self._logits = np.empty((1024, 1024), dtype=np.float32)
        self.last_total_ms = 0.0
        self.last_gpu_ms = 0.0

    @property
    @native_call
    def has_cuda_graph(self) -> bool:
        return bool(self.lib.tf_bf_has_cuda_graph(self._handle))

    @native_call
    def forward_nchw(self, x_nchw: np.ndarray) -> np.ndarray:
        arr = _birefnet.native_input(x_nchw)
        ms = ctypes.c_double(0.0)
        rc = self.lib.tf_bf_forward_nchw(
            self._handle, arr.ctypes.data, self._logits.ctypes.data, ctypes.byref(ms)
        )
        if rc != 0:
            raise RuntimeError(
                f"tf_bf_forward_nchw failed: {self.lib.tf_bf_last_error().decode()}"
            )
        self.last_total_ms = ms.value
        self.last_gpu_ms = self.lib.tf_bf_last_gpu_ms(self._handle)
        return self._logits.copy().reshape(1, 1, 1024, 1024)

    @native_call
    def run_u8_to_mask_u8(self, rgb_u8_1024: np.ndarray) -> np.ndarray:
        u8 = np.ascontiguousarray(rgb_u8_1024, dtype=np.uint8)
        if u8.shape != (1024, 1024, 3):
            raise ValueError(
                f"Expected (1024, 1024, 3) uint8 RGB image, got {u8.shape}"
            )
        ms = ctypes.c_double(0.0)
        rc = self.lib.tf_bf_run_u8_to_mask_u8(
            self._handle, u8.ctypes.data, self._mask1024.ctypes.data, ctypes.byref(ms)
        )
        if rc != 0:
            raise RuntimeError(
                f"tf_bf_run_u8_to_mask_u8 failed: {self.lib.tf_bf_last_error().decode()}"
            )
        self.last_total_ms = ms.value
        self.last_gpu_ms = self.lib.tf_bf_last_gpu_ms(self._handle)
        return self._mask1024.copy()

    def predict_mask(self, img: Any) -> Any:
        return mask_u8_to_pil(self.run_u8_to_mask_u8(pil_to_rgb_u8_1024(img)), img.size)

    def remove(self, img: Any) -> Any:
        return composite_rgba(img, self.predict_mask(img))


# ------------------------------------------------------------------ rembg drop-in
class _BareCudaInnerSession(_birefnet.InnerSession):
    backend = _dropin
    provider = "tinyfused-bare-cuda"


def _platform_reason() -> Optional[str]:
    try:
        library_path("birefnet")
    except FileNotFoundError as exc:
        return str(exc)
    return None


def _make_predict(original: Any) -> Any:
    def predict(self: Any, img: Any, *args: Any, **kwargs: Any) -> Any:
        inner = getattr(self, "inner_session", None)
        if isinstance(inner, _BareCudaInnerSession):
            if not inner.active():
                # not a gate: disabled
                return original(inner.stock(), img, *args, **kwargs)
            return _dropin.or_original(
                inner.record,
                lambda: [run_accelerated(inner.record, "rembg birefnet predict", inner.engine.predict_mask, img)],
                lambda: original(inner.stock(), img, *args, **kwargs),
            )
        # not a gate: not a tinyfused session
        return original(self, img, *args, **kwargs)

    return predict


_hook = BiRefNetRembgHook(
    dropin=_dropin,
    inner_cls=_BareCudaInnerSession,
    label="bare-cuda",
    format_backend=lambda engine: f"bare-cuda fp16 ({engine.device_info})",
    engine_factory=lambda **kw: StandaloneBiRefNet(**kw),
    platform_reason=_platform_reason,
    make_predict=_make_predict,
)


@legacy_install("birefnet")
def enable(device_id: int = 0, cache_dir: Optional[str] = None) -> bool:
    """Patch rembg's BiRefNetSessionGeneral to run on the Bare-CUDA engine. Idempotent."""
    settings = dict(
        device_id=int(device_id),
        cache_dir=None if cache_dir is None else os.fspath(cache_dir),
    )
    return _hook.enable(settings)


@engine_uninstall("birefnet")
def disable() -> None:
    """Restore original rembg BiRefNetSessionGeneral."""
    _hook.disable()


def active_backend(session: Any) -> str:
    return _hook.active_backend(session)
