# SPDX-License-Identifier: MIT
"""Synchronous Buffalo L on Metal with raw SDK embeddings."""

from __future__ import annotations

import ctypes as C
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from tinyfused_runtime._apple_chip import capable_chip

from .._native import NativeCalls, native_call, native_close
from .._suite import load_library
from ..packers._arcface import pack as pack_verified_arcface


class BuffaloL(NativeCalls):
    """Own a single reusable 112px RGB plan, including its scratch buffers."""

    def __init__(self, read_checkpoint: Callable[[], bytes]) -> None:
        self._lib = lib = load_library("insightface")
        lib.tf_metal_core_device_name.restype = C.c_char_p
        found = lib.tf_metal_core_device_name().decode()
        if not capable_chip("insightface", found, "Apple M3 Pro", "Apple M1"):
            raise ValueError(f"ArcFace needs an Apple M1 or later, this is {found}")
        weights = pack_verified_arcface(read_checkpoint())
        lib.tf_if_arc_create.argtypes = [C.c_void_p, C.c_size_t]
        lib.tf_if_arc_create.restype = C.c_void_p
        lib.tf_if_arc_run.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        lib.tf_if_arc_run.restype = C.c_int
        lib.tf_if_arc_destroy.argtypes = [C.c_void_p]
        lib.tf_if_arc_destroy.restype = None
        lib.tf_if_last_error.argtypes = []
        lib.tf_if_last_error.restype = C.c_char_p
        self._handle = lib.tf_if_arc_create(
            C.byref(C.c_char.from_buffer(weights)), len(weights)
        )
        if not self._handle:
            raise RuntimeError(lib.tf_if_last_error().decode())

    @native_call
    def run(self, blob: Any) -> list[Any]:
        if blob.shape != (1, 3, 112, 112) or blob.dtype != np.float32:
            raise ValueError("Expected one 112x112 FP32 crop")
        rgb = np.ascontiguousarray(blob[0].transpose(1, 2, 0))
        result = np.empty((1, 512), dtype=np.float32)
        if self._lib.tf_if_arc_run(self._handle, rgb.ctypes.data, result.ctypes.data):
            raise RuntimeError(self._lib.tf_if_last_error().decode())
        return [result]

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_if_arc_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
