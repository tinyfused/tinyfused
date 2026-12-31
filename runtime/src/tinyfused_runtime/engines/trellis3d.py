# SPDX-License-Identifier: MIT
"""Shared 3D Generation Engine (TRELLIS / TRELLIS.2 / SF3D) ctypes and forward helpers."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    CTypesABI,
    check_native_handle,
    load_tfw_meta,
    native_call,
)

_VP, _CP, _CI, _U64 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_ulonglong
_F32P, _F64P = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "forward_f32": ([_VP, _F32P, _F32P, _F32P, _F32P, _CI, _CI, _CI, _F32P, _F64P], _CI),
}

_CUDA_COND_SIGNATURES = {
    "condition_create_f32": ([_VP, _F32P, _CI, _CI, ctypes.POINTER(_U64)], _CI),
    "condition_release": ([_VP, _U64], _CI),
    "forward_condition_f32": ([_VP, _F32P, _F32P, _F32P, _U64, _CI, _CI, _F32P, _F64P], _CI),
}


_CUDA_COND_ABI = CTypesABI("tf_trellis3d", _CUDA_COND_SIGNATURES)
_METAL_ABI = CTypesABI("tf_trellis3d", _COMMON_SIGNATURES)
CUDA_COND_SYMBOLS = tuple(f"tf_trellis3d_{name}" for name in _CUDA_COND_SIGNATURES)


def bind_trellis3d_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_trellis3d_*`` ctypes signatures on ``lib``."""
    _METAL_ABI.bind(lib)
    if cuda and any(hasattr(lib, sym) for sym in CUDA_COND_SYMBOLS):
        _CUDA_COND_ABI.bind(lib)
    return lib


def init_trellis3d_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return load_tfw_meta(engine, tfw_path, int_fields={"out_dim": ("out_dim", None)})


def check_trellis3d_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(
        handle, lib, "tf_trellis3d_last_error", "tf_trellis3d_create"
    )


def _as_opt_f32(arr: np.ndarray | None) -> tuple[np.ndarray | None, Any]:
    if arr is None:
        return None, None
    c = np.ascontiguousarray(arr, dtype=np.float32)
    return c, c.ctypes.data_as(_F32P)


def _forward_core(
    engine: Any,
    x_in: np.ndarray,
    temb_silu: np.ndarray,
    coords: np.ndarray | None,
    ctx_img: np.ndarray | None,
    condition: Any | None,
    err_prefix: str,
) -> np.ndarray:
    if condition is not None:
        if ctx_img is not None:
            raise ValueError("pass ctx_img or condition, not both")
        if condition._engine is not engine:
            raise ValueError("the condition is closed or belongs to another engine")
    x = np.ascontiguousarray(x_in, dtype=np.float32)
    te = np.ascontiguousarray(temb_silu, dtype=np.float32)
    B, S, _ = x.shape
    _co, c_ptr = _as_opt_f32(coords)
    ci, ctx_ptr = _as_opt_f32(ctx_img)
    out = np.empty((B, S, engine.out_dim), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    x_ptr, te_ptr, out_ptr = (
        x.ctypes.data_as(_F32P),
        te.ctypes.data_as(_F32P),
        out.ctypes.data_as(_F32P),
    )
    if condition is not None:
        rc = engine._lib.tf_trellis3d_forward_condition_f32(
            engine._handle, x_ptr, c_ptr, te_ptr, condition._id, B, S, out_ptr, ctypes.byref(ms)
        )
    else:
        rc = engine._lib.tf_trellis3d_forward_f32(
            engine._handle, x_ptr, c_ptr, te_ptr, ctx_ptr, B, S, 0 if ci is None else ci.shape[1], out_ptr, ctypes.byref(ms)
        )
    if rc != 0:
        raise RuntimeError(f"{err_prefix}: {engine._lib.tf_trellis3d_last_error()}")
    engine.last_ms = float(ms.value)
    return out


@native_call
def trellis3d_forward_cuda(
    self: Any,
    x_in: np.ndarray,
    temb_silu: np.ndarray,
    coords: np.ndarray | None = None,
    ctx_img: np.ndarray | None = None,
    condition: Any | None = None,
) -> np.ndarray:
    """One denoising step. Pass the image condition as an array, or once encoded as ``condition``."""
    return _forward_core(
        self, x_in, temb_silu, coords, ctx_img, condition, "trellis3d forward failed"
    )


@native_call
def trellis3d_forward_metal(
    self: Any,
    x_in: np.ndarray,
    temb_silu: np.ndarray,
    coords: np.ndarray | None = None,
    ctx_img: np.ndarray | None = None,
) -> np.ndarray:
    return _forward_core(
        self, x_in, temb_silu, coords, ctx_img, None, "tf_trellis3d_forward_f32 failed"
    )
