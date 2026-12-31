# SPDX-License-Identifier: MIT
"""Shared SAM 2.1 / SAM 3 ctypes bindings and forward logic for CUDA and Metal."""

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

_ABI = CTypesABI(
    "tf_sam23",
    {
        "create": (("s", "s"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "forward_f32": (("v", "f*", "f*", "i", "i", "i", "i", "f*", "i*", "i*", "d*"), "i"),
    },
)


def bind_sam23_lib(lib: Any) -> Any:
    """Bind ``tf_sam23_*`` ctypes signatures on ``lib``."""
    return _ABI.bind(lib)


def init_sam23_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Populate common SAM23 path and config metadata on ``engine``."""
    return load_tfw_meta(engine, tfw_path, int_fields={"fpn_dim": ("fpn_dim", None)})


def check_sam23_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(handle, lib, "tf_sam23_last_error", "tf_sam23_create")


def _prepare_memory_bank(
    memory_bank: np.ndarray | None, batch: int, mem_dim: int, validate: bool
) -> tuple[np.ndarray | None, Any, int]:
    if memory_bank is None:
        return None, None, 0
    m = np.ascontiguousarray(memory_bank, dtype=np.float32)
    if validate and (m.ndim != 3 or m.shape[0] != batch or m.shape[2] != mem_dim):
        raise ValueError(f"memory_bank must be [{batch}, tokens, {mem_dim}], got {m.shape}")
    return m, m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), m.shape[1]


@native_call
def sam23_encode_and_attend(
    self: Any, img_nhwc: np.ndarray, memory_bank: np.ndarray | None = None
) -> np.ndarray:
    arr = np.ascontiguousarray(img_nhwc, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, :, :, :]
    validate = getattr(self, "_validate_shapes", False)
    if validate and (arr.ndim != 4 or arr.shape[3] != int(self.config["in_c"])):
        raise ValueError(
            f"img_nhwc must be [B, H, W, {self.config['in_c']}], got {arr.shape}"
        )
    B, H, W, _ = arr.shape
    q_pools = sum(int(b.get("q_pool", 0)) for b in self.config["blocks"])
    oh_est = ((H + 6 - 7) // 4 + 1) >> q_pools
    ow_est = ((W + 6 - 7) // 4 + 1) >> q_pools
    out = np.empty((B, oh_est, ow_est, self.fpn_dim), dtype=np.float32)
    _mem_keep, mem_ptr, M_mem = _prepare_memory_bank(
        memory_bank, B, int(self.config["mem_dim"]), validate
    )
    oh, ow, ms = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_double(0.0)
    rc = self._lib.tf_sam23_forward_f32(
        self._handle,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        mem_ptr,
        B,
        H,
        W,
        M_mem,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(oh),
        ctypes.byref(ow),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = decode_last_error(self._lib, "tf_sam23_last_error", str(rc))
        raise RuntimeError(f"tf_sam23_forward_f32 failed: {err}")
    self.last_ms = float(ms.value)
    return out


SAM23_METHODS = {
    "encode_and_attend": sam23_encode_and_attend,
}
