# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA 3D Generation Engine (TRELLIS / TRELLIS.2 / SF3D)."""

from __future__ import annotations

import ctypes
import pathlib

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.trellis3d import (
    CUDA_COND_SYMBOLS,
    bind_trellis3d_lib,
    check_trellis3d_create,
    init_trellis3d_meta,
    trellis3d_forward_cuda,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "trellis3d", lambda lib: bind_trellis3d_lib(lib, cuda=True), lib_path
    )


class Trellis3dCondition:
    """An image condition that an engine keeps on the GPU, as keys and values of every layer."""

    def __init__(
        self, engine: BareCudaTrellis3d, native_id: int, batch: int, tokens: int
    ) -> None:
        self._engine: BareCudaTrellis3d | None = engine
        self._id = native_id
        self.batch = batch
        self.tokens = tokens

    def close(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            engine._release_condition(self._id)

    def __enter__(self) -> Trellis3dCondition:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_engine", None) is not None:
            self.close()


@attach_methods(
    {"forward": trellis3d_forward_cuda},
    destroy_fn="tf_trellis3d_destroy",
    context_manager=False,
)
class BareCudaTrellis3d(NativeCalls):
    """Unified Bare-CUDA TRELLIS / TRELLIS.2 Sparse Structure Flow Transformer & SF3D engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_trellis3d_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_trellis3d_create(
            self._lib, self._lib.tf_trellis3d_create(None, str(path).encode())
        )

    @native_call
    def encode_condition(self, ctx_img: np.ndarray) -> Trellis3dCondition:
        """Project an image condition ``[B, tokens, ctx_dim]`` once, for every denoising step that uses it."""
        for sym in CUDA_COND_SYMBOLS:
            getattr(self._lib, sym)
        ci = np.ascontiguousarray(ctx_img, dtype=np.float32)
        if ci.ndim != 3 or ci.shape[2] != int(self.config["ctx_dim"]):
            raise ValueError(
                f"ctx_img must be [B, tokens, {self.config['ctx_dim']}], got {ci.shape}"
            )
        native_id = ctypes.c_ulonglong(0)
        rc = self._lib.tf_trellis3d_condition_create_f32(
            self._handle,
            ci.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ci.shape[0],
            ci.shape[1],
            ctypes.byref(native_id),
        )
        if rc != 0:
            raise RuntimeError(
                f"tf_trellis3d_condition_create_f32 failed: {self._lib.tf_trellis3d_last_error()}"
            )
        return Trellis3dCondition(self, int(native_id.value), ci.shape[0], ci.shape[1])

    @native_close
    def _release_condition(self, native_id: int) -> None:
        if getattr(self, "_handle", None):  # a closed engine has freed it already
            self._lib.tf_trellis3d_condition_release(self._handle, native_id)
