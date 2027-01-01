# SPDX-License-Identifier: MIT
"""Drop-in & standalone bare-Metal Apple Silicon engine for rembg (`birefnet-general`, MIT)."""

from __future__ import annotations

import ctypes
import logging
import os
import pathlib
import platform
import sys
import threading
from typing import TYPE_CHECKING, Any, Optional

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

from tinyfused_metal import _dropin, library_path, load_library, shader_path
from tinyfused_metal._dropin import (
    InPlacePatch,
    engine_uninstall,
    legacy_install,
    run_accelerated,
)
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

if TYPE_CHECKING:
    from PIL import Image  # type: ignore[import-not-found]

__version__ = "0.2.0-baremetal"
__all__ = [
    "enable",
    "disable",
    "active_backend",
    "StandaloneBiRefNet",
    "SUPPORTED_SESSIONS",
]

log = logging.getLogger("tinyfused.rembg.baremetal")

_lib: Optional[ctypes.CDLL] = None
_lib_lock = threading.Lock()


def _load_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        _lib = bind_birefnet_lib(load_library("birefnet"), cuda=False)
        return _lib


def _profile_to_lpc(profile: str, lpc_override: Optional[int] = None) -> int:
    if lpc_override is not None:
        return int(lpc_override)
    if profile == "throughput":
        return 0
    if profile == "interactive":
        return 2
    if profile == "ultra_interactive":
        return 3
    raise ValueError(
        f"Unsupported profile={profile!r}; expected 'throughput', 'interactive', or 'ultra_interactive'"
    )


def _resolve_cache_dir(cache_dir: Optional[str] = None) -> pathlib.Path:
    return resolve_cache_dir(cache_dir, _hook.settings, default_cache_dir)


def _ensure_tfw(
    onnx_path: Optional[str], precision: str, cache_dir: Optional[str] = None
) -> pathlib.Path:
    return ensure_birefnet_tfw(
        onnx_path,
        precision,
        cache_dir,
        _hook.settings,
        default_cache_dir,
        "tinyfused_metal.packers.birefnet",
    )


@attach_methods(
    {"__del__": safe_del_close},
    destroy_fn="tf_bf_destroy",
    lib_attr="lib",
    context_manager=False,
    finalizer=False,
)
class StandaloneBiRefNet(NativeCalls):
    """Zero-rembg, zero-ONNX-Runtime, zero-PyTorch, zero-MLX BiRefNet-general engine."""

    def __init__(
        self,
        tfw_path: Optional[str | pathlib.Path] = None,
        onnx_path: Optional[str | pathlib.Path] = None,
        precision: str = "fp16",
        profile: str = "interactive",
        lpc: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.lib = _load_lib()
        if precision == "auto":
            precision = "fp16"
        if precision == "bf16" and not self.lib.tf_bf_has_bf16():
            log.info("GPU lacks Apple9 BF16; automatically falling back to fp16")
            precision = "fp16"
        self.precision = precision
        self.profile = profile
        self.lpc = _profile_to_lpc(profile, lpc)

        if tfw_path is None:
            if onnx_path is None:
                default_onnx = (
                    pathlib.Path.home()
                    / ".u2net"
                    / "models"
                    / "birefnet-general"
                    / "birefnet-general.onnx"
                )
                onnx_path = str(default_onnx) if default_onnx.exists() else None
            tfw_path = _ensure_tfw(
                str(onnx_path) if onnx_path else None, precision, cache_dir
            )
        self.tfw_path = pathlib.Path(tfw_path)

        validate_tfw(self.tfw_path)
        h = self.lib.tf_bf_create(
            str(shader_path("tf_birefnet.metal", "birefnet")).encode(),
            str(self.tfw_path).encode(),
        )
        if not h:
            err = self.lib.tf_bf_last_error().decode(errors="replace")
            raise RuntimeError(f"tf_bf_create failed: {err}")
        self._handle = h
        self.device_info = self.lib.tf_bf_device_info(h).decode(errors="replace")
        self._mask1024 = np.empty((1024, 1024), dtype=np.uint8)
        self._logits = np.empty((1024, 1024), dtype=np.float32)
        self.last_gpu_ms = 0.0

    @native_call
    def forward_nchw(self, x_nchw: np.ndarray, lpc: Optional[int] = None) -> np.ndarray:
        """Run [1, 3, 1024, 1024] float32 NCHW -> [1, 1, 1024, 1024] float32 logits."""
        arr = _birefnet.native_input(x_nchw)
        use_lpc = self.lpc if lpc is None else int(lpc)
        rc = self.lib.tf_bf_forward_nchw(
            self._handle,
            arr.ctypes.data,
            self._logits.ctypes.data,
            use_lpc,
            None,
            None,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"tf_bf_forward_nchw failed: {self._why()}")
        return self._logits.copy().reshape(1, 1, 1024, 1024)

    def _why(self) -> str:
        return str(self.lib.tf_bf_last_error().decode(errors="replace"))

    @native_call
    def predict_mask(self, img: Image.Image, lpc: Optional[int] = None) -> Image.Image:
        """Exact rembg BiRefNetSessionGeneral contract: PIL RGB -> L mask at img.size."""
        u8 = pil_to_rgb_u8_1024(img)
        use_lpc = self.lpc if lpc is None else int(lpc)
        ms = ctypes.c_double(0.0)
        rc = self.lib.tf_bf_run_u8_to_mask_u8(
            self._handle,
            u8.ctypes.data,
            self._mask1024.ctypes.data,
            use_lpc,
            ctypes.byref(ms),
        )
        if rc != 0:
            raise RuntimeError(f"tf_bf_run_u8_to_mask_u8 failed: {self._why()}")
        self.last_gpu_ms = ms.value
        return mask_u8_to_pil(self._mask1024.copy(), img.size)

    def remove(self, img: Image.Image, lpc: Optional[int] = None) -> Image.Image:
        """Return RGBA cutout (equivalent to rembg.remove(img) default cutout)."""
        return composite_rgba(img, self.predict_mask(img, lpc=lpc))


# ------------------------------------------------------------------ rembg drop-in
class _BareMetalInnerSession(_birefnet.InnerSession):
    backend = _dropin
    provider = "tinyfused-bare-metal"


def _platform_reason() -> Optional[str]:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return "not macOS on Apple Silicon"
    try:
        library_path("birefnet")
    except FileNotFoundError as exc:
        return str(exc)
    return None


def _make_predict(original: Any) -> Any:
    def predict(self: Any, img: Any, *args: Any, **kwargs: Any) -> Any:
        inner = getattr(self, "inner_session", None)
        if isinstance(inner, _BareMetalInnerSession):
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
    inner_cls=_BareMetalInnerSession,
    label="bare-metal",
    format_backend=lambda engine: (
        f"bare-metal {engine.precision} ({engine.profile}, lpc={engine.lpc})"
    ),
    engine_factory=lambda **kw: StandaloneBiRefNet(**kw),
    platform_reason=_platform_reason,
    make_predict=_make_predict,
)


@legacy_install("birefnet")
def enable(
    precision: str = "fp16",
    profile: str = "interactive",
    lpc: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> bool:
    """Patch rembg's BiRefNetSessionGeneral to run on the bare-Metal engine. Idempotent."""
    settings = dict(
        precision=str(precision),
        profile=str(profile),
        lpc=None if lpc is None else int(lpc),
        cache_dir=None if cache_dir is None else os.fspath(cache_dir),
    )
    return _hook.enable(settings)


@engine_uninstall("birefnet")
def disable() -> None:
    """Restore original rembg BiRefNetSessionGeneral."""
    _hook.disable()


def active_backend(session: Any) -> str:
    return _hook.active_backend(session)
