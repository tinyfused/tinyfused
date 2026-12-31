# SPDX-License-Identifier: MIT
"""Shared Neural Vocoders (Vocos + BigVGAN) ctypes bindings and decode helpers."""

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
_F32P, _CIP, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "forward_f32": ([_VP, _F32P, _CI, _CI, _F32P, _CIP, _F64P], _CI),
}

_CUDA_SIGNATURES = {
    "forward_device": ([_VP, _VP, _CI, _CI, _CI, _CI, _VP, _CI, _CIP, _VP, _F64P], _CI),
}


def bind_vocoder_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_vocoder_*`` ctypes signatures on ``lib``."""
    sigs = {**_COMMON_SIGNATURES, **_CUDA_SIGNATURES} if cuda else _COMMON_SIGNATURES
    return bind_signatures(lib, "tf_vocoder", sigs)


def init_vocoder_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return load_tfw_meta(
        engine,
        tfw_path,
        int_fields={
            "mode": ("mode", None),
            "in_c": ("in_c", 0),
            "hop": ("hop", 256),
            "pad_mode": ("pad_mode", 0),
        },
    )


def check_vocoder_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(
        handle, lib, "tf_vocoder_last_error", "tf_vocoder_create"
    )


def vocoder_out_len_for(self: Any, t_len: int) -> int:
    if self.mode == 0:
        return t_len * self.hop if self.pad_mode == 1 else (t_len - 1) * self.hop
    up = 1
    for r in self.config["up_rates"]:
        up *= int(r)
    return t_len * up


@native_call
def vocoder_decode(self: Any, mel_ntc: np.ndarray) -> np.ndarray:
    """Synthesize waveform `[B, T_wav]` FP32 from mel/features `[B, T, C]` FP32."""
    arr = np.ascontiguousarray(mel_ntc, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    B, T, _ = arr.shape
    wav = np.empty((B, self.out_len_for(T)), dtype=np.float32)
    out_len = ctypes.c_int(0)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_vocoder_forward_f32(
        self._handle,
        arr.ctypes.data_as(_F32P),
        B,
        T,
        wav.ctypes.data_as(_F32P),
        ctypes.byref(out_len),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = self._lib.tf_vocoder_last_error()
        raise RuntimeError(
            f"tf_vocoder_forward_f32 failed: {err.decode() if err else rc}"
        )
    self.last_ms = float(ms.value)
    return wav[:, : out_len.value]


VOCODER_METHODS = {
    "out_len_for": vocoder_out_len_for,
    "decode": vocoder_decode,
}
