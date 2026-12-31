# SPDX-License-Identifier: MIT
"""Shared Extended Audio Engine (ECAPA-TDNN, AST, MusicGen) helpers for CUDA and Metal."""

from __future__ import annotations

import ctypes
import importlib
import json
import pathlib
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    bind_signatures,
    check_native_handle,
    load_tfw_meta,
    native_call,
)

_COMMON_SIGNATURES = {
    "create": ([ctypes.c_char_p, ctypes.c_char_p], ctypes.c_void_p),
    "destroy": ([ctypes.c_void_p], None),
    "last_error": ([], ctypes.c_char_p),
    "ecapa": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int,
    ),
    "ast": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int,
    ),
    "musicgen": (
        [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int,
    ),
}

_CUDA_SIGNATURES = {
    "ast_device": (
        [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int,
    ),
    "ast_set_bank": (
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
        ],
        ctypes.c_int,
    ),
    "ast_extract": (
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ],
        ctypes.c_int,
    ),
}

_METAL_SIGNATURES = {
    "ast_ex": (
        [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
        ],
        ctypes.c_int,
    ),
}


def bind_audio_ext_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_audio_ext_*`` ctypes signatures on ``lib``."""
    extra = _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    return bind_signatures(lib, "tf_audio_ext", {**_COMMON_SIGNATURES, **extra})


def init_audio_ext_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Populate common AudioExt metadata and AST patch config on ``engine``."""
    path = load_tfw_meta(
        engine,
        tfw_path,
        int_fields={
            "_ast_d": ("d_model", 0),
            "_ast_nc": ("num_classes", 0),
            "_ast_ph": ("patch_h", 16),
            "_ast_pw": ("patch_w", 16),
            "_ast_sh": ("stride_h", 10),
            "_ast_sw": ("stride_w", 10),
        },
    )
    engine._ms = ctypes.c_double(0.0)
    engine._ms_ref = ctypes.byref(engine._ms)
    return path


def check_audio_ext_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(
        handle, lib, "tf_audio_ext_last_error", "tf_audio_ext_create"
    )


def ast_seq_len(engine: Any, h: int, w: int) -> int:
    return ((h - engine._ast_ph) // engine._ast_sh + 1) * (
        (w - engine._ast_pw) // engine._ast_sw + 1
    ) + 2


def _run_audio_ext_f32(
    engine: Any,
    fn_name: str,
    arr_in: np.ndarray,
    dims: tuple[int, ...],
    out_dim: int,
) -> np.ndarray:
    arr = np.ascontiguousarray(arr_in, dtype=np.float32)
    out = np.empty((dims[0], out_dim), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    f32_p = ctypes.POINTER(ctypes.c_float)
    rc = getattr(engine._lib, fn_name)(
        engine._handle,
        arr.ctypes.data_as(f32_p),
        *dims,
        out.ctypes.data_as(f32_p),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed: {engine._lib.tf_audio_ext_last_error()}")
    engine.last_ms = float(ms.value)
    return out


@native_call
def audio_ext_encode_ecapa(self: Any, mel_ntc: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(mel_ntc, dtype=np.float32)
    n_mels = int(self.config.get("n_mels", 80))
    if arr.ndim != 3 or int(arr.shape[2]) != n_mels:
        raise ValueError(f"mel_ntc must have shape [B, T, {n_mels}], got {arr.shape}")
    return _run_audio_ext_f32(
        self,
        "tf_audio_ext_ecapa",
        arr,
        (int(arr.shape[0]), int(arr.shape[1])),
        int(self.config["emb_dim"]),
    )


@native_call
def audio_ext_classify_ast(self: Any, spec_bhw: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(spec_bhw, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"spec_bhw must be 3D [B, H, W], got {arr.shape}")
    return _run_audio_ext_f32(
        self,
        "tf_audio_ext_ast",
        arr,
        (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        int(self.config["num_classes"]),
    )


@native_call
def audio_ext_generate_musicgen(
    self: Any, init_codes: np.ndarray, text_ctx: np.ndarray, max_steps: int = 32
) -> np.ndarray:
    ic = np.ascontiguousarray(init_codes, dtype=np.int32)
    ctx = np.ascontiguousarray(text_ctx, dtype=np.float32)
    B, K = ic.shape
    S_ctx = ctx.shape[1]
    out = np.empty((B, max_steps, K), dtype=np.int32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_audio_ext_musicgen(
        self._handle,
        ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B,
        S_ctx,
        max_steps,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_audio_ext_musicgen failed: {self._lib.tf_audio_ext_last_error()}"
        )
    self.last_ms = float(ms.value)
    return out


def make_audio_ext_methods(
    packer_module: str,
    default_cache_dir_fn: Callable[[str], pathlib.Path],
) -> dict[str, Any]:
    @classmethod
    def from_pretrained_ast(
        cls: type[Any],
        model_id_or_dir: str | pathlib.Path,
        cache_dir: str | pathlib.Path | None = None,
        lib_path: str | pathlib.Path | None = None,
    ) -> Any:
        pack_hf_ast_weights = importlib.import_module(
            packer_module
        ).pack_hf_ast_weights
        slug = str(model_id_or_dir).strip("/").replace("/", "__")
        cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn("audio_ext")
        tfw_path = pack_hf_ast_weights(model_id_or_dir, cdir / f"{slug}.tfw")
        return cls(tfw_path, lib_path=lib_path)

    return {
        "from_pretrained_ast": from_pretrained_ast,
        "encode_ecapa": audio_ext_encode_ecapa,
        "classify_ast": audio_ext_classify_ast,
        "generate_musicgen": audio_ext_generate_musicgen,
    }
