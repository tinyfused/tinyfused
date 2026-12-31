# SPDX-License-Identifier: MIT
"""Shared DETR Family Engine (RT-DETR v2, Table Transformer, Grounding DINO) helpers."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    CTypesABI,
    check_native_handle,
    decode_last_error,
    load_tfw_meta,
    native_call,
)

_VP, _CP, _CI = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
_F32P, _I32P, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
)


class DetrTensor(ctypes.Structure):
    _fields_ = [("ptr", ctypes.c_ulonglong), ("is_f16", ctypes.c_int)]


class DetrTensors(ctypes.Structure):
    _fields_ = [
        (name, DetrTensor) for name in ("queries", "memory", "ref_pts", "text", "cls", "box")
    ]


_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "forward_f32": (
        [_VP, _F32P, _F32P, _F32P, _F32P, _CI, _CI, _CI, _CI, _I32P, _F32P, _F32P, _F64P],
        _CI,
    ),
}


_CUDA_ABI = CTypesABI(
    "tf_detr_ext",
    _COMMON_SIGNATURES,
    {
        "forward_ptr": (
            (_VP, ctypes.POINTER(DetrTensors), _CI, _CI, _CI, _CI, _I32P, ctypes.c_ulonglong),
            _CI,
        )
    },
)
_METAL_ABI = CTypesABI("tf_detr_ext", _COMMON_SIGNATURES)


def bind_detr_ext_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_detr_ext_*`` ctypes signatures on ``lib``."""
    return (_CUDA_ABI if cuda else _METAL_ABI).bind(lib)


def init_detr_ext_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return load_tfw_meta(
        engine, tfw_path, int_fields={"num_classes": ("num_classes", None)}
    )


def check_detr_ext_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(
        handle, lib, "tf_detr_ext_last_error", "tf_detr_ext_create"
    )


def _check_deform_inputs(
    B: int,
    Q: int,
    levels: int,
    ref_pts: Any,
    level_shapes: list[tuple[int, int]] | None,
) -> np.ndarray:
    hw = np.zeros((8,), dtype=np.int32)
    if ref_pts is None or tuple(ref_pts.shape) != (B, Q, levels, 2):
        got = None if ref_pts is None else tuple(ref_pts.shape)
        raise ValueError(f"ref_pts must be [{B}, {Q}, {levels}, 2], got {got}")
    if level_shapes is None or len(level_shapes) != levels:
        raise ValueError(f"level_shapes must have {levels} entries, got {level_shapes}")
    hw[: 2 * levels] = np.asarray(level_shapes, dtype=np.int32).reshape(-1)
    return hw


def _check_3d_dim(arr: Any, batch: int, d: int, name: str) -> None:
    if arr.ndim != 3 or arr.shape[0] != batch or arr.shape[2] != d:
        raise ValueError(f"{name} must be [{batch}, tokens, {d}], got {tuple(arr.shape)}")


def detr_ext_check_shapes(
    self: Any,
    q: Any,
    m: Any,
    ref_pts: Any,
    text: Any,
    level_shapes: list[tuple[int, int]] | None,
) -> tuple[int, int, int, int, np.ndarray]:
    """The sizes the engine is told, after a check that every array has them."""
    d = int(self.config["d_model"])
    levels = int(self.config.get("num_levels", 0))
    if q.ndim != 3 or q.shape[2] != d:
        raise ValueError(f"queries must be [B, Q, {d}], got {tuple(q.shape)}")
    B, Q = int(q.shape[0]), int(q.shape[1])
    _check_3d_dim(m, B, d, "memory")
    if text is not None:
        _check_3d_dim(text, B, d, "text_feat")
    hw = (
        _check_deform_inputs(B, Q, levels, ref_pts, level_shapes)
        if int(self.config.get("use_deform", 0))
        else np.zeros((8,), dtype=np.int32)
    )
    return B, Q, int(m.shape[1]), 0 if text is None else int(text.shape[1]), hw


@native_call
def detr_ext_decode(
    self: Any,
    queries: np.ndarray,
    memory: np.ndarray,
    ref_pts: np.ndarray | None = None,
    text_feat: np.ndarray | None = None,
    level_shapes: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    q = np.ascontiguousarray(queries, dtype=np.float32)
    m = np.ascontiguousarray(memory, dtype=np.float32)
    rp = None if ref_pts is None else np.ascontiguousarray(ref_pts, dtype=np.float32)
    tx = None if text_feat is None else np.ascontiguousarray(text_feat, dtype=np.float32)
    B, Q, S_mem, S_txt, hw_arr = self._check_shapes(q, m, rp, tx, level_shapes)
    cls_out = np.empty((B, Q, self.num_classes), dtype=np.float32)
    box_out = np.empty((B, Q, 4), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_detr_ext_forward_f32(
        self._handle,
        q.ctypes.data_as(_F32P),
        m.ctypes.data_as(_F32P),
        None if rp is None else rp.ctypes.data_as(_F32P),
        None if tx is None else tx.ctypes.data_as(_F32P),
        B,
        Q,
        S_mem,
        S_txt,
        hw_arr.ctypes.data_as(_I32P),
        cls_out.ctypes.data_as(_F32P),
        box_out.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = decode_last_error(self._lib, "tf_detr_ext_last_error", str(rc))
        raise RuntimeError(f"tf_detr_ext_forward_f32 failed: {err}")
    self.last_ms = float(ms.value)
    return cls_out, box_out


DETR_EXT_METHODS = {
    "_check_shapes": detr_ext_check_shapes,
    "decode": detr_ext_decode,
}
