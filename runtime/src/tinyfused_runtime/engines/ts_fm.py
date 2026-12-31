# SPDX-License-Identifier: MIT
"""Shared Time-Series Foundation Engine (TimesFM / Kronos / TTM-R2 / PatchTST) helpers."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    bind_signatures,
    check_native_handle,
    load_tfw_meta,
    native_call,
)

_VP, _CP, _CI = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
_F32P, _I32P, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "forward_f32": ([_VP, _F32P, _CI, _CI, _F32P, _F64P], _CI),
    "forward_tokens_i32": ([_VP, _I32P, _CI, _CI, _F32P, _F64P], _CI),
}

_CUDA_SIGNATURES = {
    "ttm_r2_forward_device": (
        [_VP, _VP, _VP, _CI, _CI, _CI, _CI, _VP, _VP, _VP, _VP, _VP, _CI, _VP, _F64P],
        _CI,
    ),
    "ttm_threads": ([_VP, _CI], _CI),
    "ttm_turns": ([_VP, _CI, ctypes.POINTER(_CI), ctypes.POINTER(_CI)], None),
}


def bind_ts_fm_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_ts_fm_*`` ctypes signatures on ``lib``."""
    sigs = {**_COMMON_SIGNATURES, **_CUDA_SIGNATURES} if cuda else _COMMON_SIGNATURES
    return bind_signatures(lib, "tf_ts_fm", sigs)


def init_ts_fm_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return load_tfw_meta(
        engine,
        tfw_path,
        int_fields={"mode": ("mode", None), "out_dim": ("out_dim", None)},
    )


def check_ts_fm_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(handle, lib, "tf_ts_fm_last_error", "tf_ts_fm_create")


@native_call
def ts_fm_forward_patches(self: Any, x: np.ndarray) -> np.ndarray:
    """Run TimesFM (`[B, S, out_dim]`), TTM (`[B, out_dim]`), or PatchTST (`[B, out_dim]`)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    B, S, _ = arr.shape
    out_shape = (B, S, self.out_dim) if self.mode == 0 else (B, self.out_dim)
    out = np.empty(out_shape, dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_ts_fm_forward_f32(
        self._handle,
        arr.ctypes.data_as(_F32P),
        B,
        S,
        out.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = self._lib.tf_ts_fm_last_error()
        raise RuntimeError(f"tf_ts_fm_forward_f32 failed: {err.decode() if err else rc}")
    self.last_ms = float(ms.value)
    return out


@native_call
def ts_fm_forward_tokens(self: Any, input_ids: np.ndarray) -> np.ndarray:
    """Run Kronos BSQ token forecasting (`[B, S]` int32 -> `[B, S, out_dim]` FP32)."""
    arr = np.ascontiguousarray(input_ids, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    B, S = arr.shape
    out = np.empty((B, S, self.out_dim), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_ts_fm_forward_tokens_i32(
        self._handle,
        arr.ctypes.data_as(_I32P),
        B,
        S,
        out.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = self._lib.tf_ts_fm_last_error()
        raise RuntimeError(
            f"tf_ts_fm_forward_tokens_i32 failed: {err.decode() if err else rc}"
        )
    self.last_ms = float(ms.value)
    return out


TS_FM_METHODS = {
    "forward_patches": ts_fm_forward_patches,
    "forward_tokens": ts_fm_forward_tokens,
}
