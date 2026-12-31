# SPDX-License-Identifier: MIT
"""Shared Wav2Vec2 / HuBERT / WavLM ctypes bindings and metadata helpers."""

from __future__ import annotations

import ctypes
import importlib
import json
import pathlib
from collections.abc import Callable
from typing import Any

from ._ctypes_wrapper import bind_signatures, decode_last_error

_VP, _CP, _CI, _SZ, _CF, _I64 = (
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.c_int64,
)
_F32P, _I32P, _CIP, _F64P, _SZP = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_size_t),
)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "output_length": ([_VP, _CI], _CI),
    "forward_f32": ([_VP, _F32P, _CI, _CI, _CI, _CI, _F32P, _CIP, _F64P], _CI),
}

_CUDA_SIGNATURES = {
    "forward_f32_ex": ([_VP, _F32P, _I32P, _CI, _CI, _CI, _CI, _F32P, _F32P, _CIP, _F64P], _CI),
    "forward_device": ([_VP, _SZ, _CI, _CI, _CI, _CI, _SZ, _SZ, _CIP, _F64P], _CI),
    "forward_device_ex": ([_VP, _SZ, _I32P, _CI, _CI, _CI, _CI, _SZ, _SZ, _SZ, _CIP, _F64P], _CI),
    "forward_device_io": ([_VP, _SZ, _I32P, _CI, _CI, _CI, _CI, _CI, _CI, _SZ, _SZ, _SZ, _CIP, _F64P], _CI),
    "start": ([_VP, _SZ, _CI, _CI, _SZ], _CI),
    "start_waves": ([_VP, _SZP, _CI, _CI, _F32P, _F32P, _SZ], _CI),
    "scale": ([_SZ, _I64, _CF, _CF, _SZ], None),
    "normalise": ([_SZ, _I64, _SZ, _SZ], _CI),
    "sum_pieces": ([_I64], None),
}

_METAL_SIGNATURES = {
    "features_f16": ([_VP, _VP, _SZ], _CI),
    "forward_buffers": ([_VP, _VP, _SZ, _VP, _VP, _SZ, _VP, _SZ, _CI, _CI, _CI, _CI, _F64P], _CI),
}


def bind_wav2vec2_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_wav2vec2_*`` ctypes signatures on ``lib``."""
    extra = _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    bind_signatures(lib, "tf_wav2vec2", {**_COMMON_SIGNATURES, **extra})
    if not cuda:
        return lib
    io = lib.tf_wav2vec2_forward_device_io.argtypes
    lib.tf_wav2vec2_forward_device_full.argtypes = [*io[:2], _SZ, *io[2:9], _CI, *io[9:]]
    lib.tf_wav2vec2_forward_device_full.restype = _CI
    if hasattr(lib, "tf_wav2vec2_start_waves_ex"):
        lib.tf_wav2vec2_start_waves_ex.argtypes = [_VP, _SZP, _CI, _CI, _CI, _F32P, _F32P, _SZ]
        lib.tf_wav2vec2_start_waves_ex.restype = _CI
    return lib


def init_wav2vec2_meta(
    engine: Any, tfw_path: str | pathlib.Path, use_cuda_graph: bool
) -> pathlib.Path:
    path = pathlib.Path(tfw_path)
    engine.tfw_path = path
    engine.use_cuda_graph = bool(use_cuda_graph)
    engine._meta = json.loads(pathlib.Path(f"{path}.json").read_text(encoding="utf-8"))
    engine.config = engine._meta["config"]
    engine.hidden_dim = int(engine.config["hidden_dim"])
    engine.conv_dim_last = int(engine.config["conv_dim"][-1])
    engine._conv_dim = engine.conv_dim_last
    engine._conv_kernel = [int(k) for k in engine.config["conv_kernel"]]
    engine._conv_stride = [int(s) for s in engine.config["conv_stride"]]
    engine.has_lm_head = bool(engine.config.get("has_lm_head", 0))
    engine.vocab_size = int(engine.config.get("vocab_size", 0))
    engine.last_ms = 0.0
    return path


def check_wav2vec2_create(lib: Any, handle: Any) -> Any:
    if not handle:
        err = decode_last_error(lib, "tf_wav2vec2_last_error", "unknown")
        raise RuntimeError(f"tf_wav2vec2_create failed: {err}")
    return handle


def make_wav2vec2_from_pretrained(
    packer_module: str,
    default_cache_dir_fn: Callable[[str], pathlib.Path],
) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | pathlib.Path,
        cache_dir: str | pathlib.Path | None = None,
        use_cuda_graph: bool = True,
        lib_path: str | pathlib.Path | None = None,
    ) -> Any:
        pack_fn = importlib.import_module(packer_module).pack_wav2vec2_weights
        slug = str(model_id_or_dir).strip("/").replace("/", "__")
        cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn("wav2vec2")
        tfw_path = pack_fn(model_id_or_dir, cdir / f"{slug}.tfw")
        return cls(tfw_path, use_cuda_graph=use_cuda_graph, lib_path=lib_path)

    return from_pretrained


def prepare_wav2vec2_forward(
    eng: Any, input_values: Any, return_hidden: bool
) -> tuple[Any, int, int, int, Any]:
    """Validate and allocate buffers for host FP32 Wav2Vec2 forward."""
    import numpy as np  # type: ignore[import-not-found]

    arr = np.ascontiguousarray(input_values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    B, L_in = arr.shape
    T = int(eng._lib.tf_wav2vec2_output_length(eng._handle, L_in))
    if T <= 0:
        raise ValueError(f"Audio length {L_in} too short")
    out_dim = (
        eng.vocab_size if (eng.has_lm_head and not return_hidden) else eng.hidden_dim
    )
    return arr, B, L_in, T, np.empty((B, T, out_dim), dtype=np.float32)


def check_wav2vec2_rc(lib: Any, rc: int, fn_name: str) -> None:
    """Raise ``RuntimeError`` with native error message when ``rc != 0``."""
    if rc != 0:
        err = decode_last_error(lib, "tf_wav2vec2_last_error", f"{fn_name} failed")
        raise RuntimeError(err)

