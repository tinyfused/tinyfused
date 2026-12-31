# SPDX-License-Identifier: MIT
"""Shared Stable Diffusion UNet (SD1.5/SDXL/ControlNet) & VAE ctypes and forward helpers."""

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

_VP, _CP, _CI, _SZ = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t
_F32P, _F64P, _SZP = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_size_t),
)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "forward": ([_VP, _F32P, _F32P, _F32P, _F32P, _F32P, _CI, _CI, _CI, _CI, _F32P, _F64P], _CI),
    "vae_decode": ([_VP, _F32P, _CI, _CI, _CI, _F32P, _F64P], _CI),
}

_CUDA_OPTIONAL = {
    "forward_device": (
        [_VP, _SZ, _CI, _SZ, _SZ, _SZ, _SZP, _CI, _SZ, _CI, _CI, _CI, _CI, _SZ, _SZ, _F64P],
        _CI,
    ),
    "vae_decode_device": ([_VP, _SZ, _CI, _CI, _CI, _CI, _SZ, _SZ, _F64P], _CI),
    "get_vram_bytes": ([_VP], ctypes.c_uint64),
    "weight": ([_VP, ctypes.c_uint64, _CI, ctypes.POINTER(ctypes.c_int64)], _VP),
}


_CUDA_ABI = CTypesABI("tf_unet_sd", _COMMON_SIGNATURES, _CUDA_OPTIONAL)
_METAL_ABI = CTypesABI("tf_unet_sd", _COMMON_SIGNATURES)


def bind_unet_sd_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_unet_sd_*`` ctypes signatures on ``lib``."""
    return (_CUDA_ABI if cuda else _METAL_ABI).bind(lib)


def init_unet_sd_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return load_tfw_meta(
        engine,
        tfw_path,
        int_fields={
            "mode": ("mode", 0),
            "in_c": ("in_c", 0),
            "out_c": ("out_c", None),
            "ctx_dim": ("ctx_dim", 0),
            "add_emb_in_dim": ("add_emb_in_dim", 0),
        },
    )


def check_unet_sd_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(
        handle, lib, "tf_unet_sd_last_error", "tf_unet_sd_create"
    )


@native_call
def unet_sd_forward_unet(
    self: Any,
    sample_nhwc: np.ndarray,
    timesteps: np.ndarray,
    encoder_hidden_states: np.ndarray,
    add_emb: np.ndarray | None = None,
    ctrl_mid: np.ndarray | None = None,
) -> np.ndarray:
    x = np.ascontiguousarray(sample_nhwc, dtype=np.float32)
    ts = np.ascontiguousarray(timesteps, dtype=np.float32)
    ctx = np.ascontiguousarray(encoder_hidden_states, dtype=np.float32)
    B, H, W, _ = x.shape
    S_ctx = ctx.shape[1]
    out = np.empty((B, H, W, self.out_c), dtype=np.float32)
    ae = None if add_emb is None else np.ascontiguousarray(add_emb, dtype=np.float32)
    cm = None if ctrl_mid is None else np.ascontiguousarray(ctrl_mid, dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_unet_sd_forward(
        self._handle,
        x.ctypes.data_as(_F32P),
        ts.ctypes.data_as(_F32P),
        ctx.ctypes.data_as(_F32P),
        None if ae is None else ae.ctypes.data_as(_F32P),
        None if cm is None else cm.ctypes.data_as(_F32P),
        B,
        H,
        W,
        S_ctx,
        out.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = self._lib.tf_unet_sd_last_error()
        raise RuntimeError(f"tf_unet_sd_forward failed: {err.decode() if err else rc}")
    self.last_ms = float(ms.value)
    return out


@native_call
def unet_sd_decode_vae(self: Any, latents_nhwc: np.ndarray) -> np.ndarray:
    z = np.ascontiguousarray(latents_nhwc, dtype=np.float32)
    B, H, W, _ = z.shape
    ups = sum(int(s.get("has_up", 0)) for s in self.config["stages"])
    scale = 1 << ups
    out = np.empty((B, H * scale, W * scale, self.out_c), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_unet_sd_vae_decode(
        self._handle,
        z.ctypes.data_as(_F32P),
        B,
        H,
        W,
        out.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = self._lib.tf_unet_sd_last_error()
        raise RuntimeError(
            f"tf_unet_sd_vae_decode failed: {err.decode() if err else rc}"
        )
    self.last_ms = float(ms.value)
    return out


UNET_SD_METHODS = {
    "forward_unet": unet_sd_forward_unet,
    "decode_vae": unet_sd_decode_vae,
}
