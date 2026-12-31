# SPDX-License-Identifier: MIT
"""Shared Chronos-2 ctypes bindings, info extraction, and forecast logic for CUDA and Metal."""

from __future__ import annotations

import ctypes
import importlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

_VP, _CP, _CI = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
_F32P, _I32P, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_double),
)
_CIP = ctypes.POINTER(ctypes.c_int)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "get_info": ([_VP, *([_CIP] * 8)], _CI),
    "forward_f32": ([_VP, _F32P, _CI, _CI, _I32P, _F32P, _CI, _CI, _CI, _F32P, _F64P], _CI),
}

_CUDA_OPT_SIGNATURES = (
    ("tf_chronos2_forward_device", [_VP, _VP, _CI, _CI, _I32P, _VP, _CI, _CI, _CI, _VP, _VP, _F64P]),
    (
        "tf_chronos2_forward_tables",
        [_VP, _VP, _CI, _CI, _I32P, _VP, _CI, _CI, _VP, _VP, _F64P, _CI, _I32P, _I32P],
    ),
)


def bind_chronos2_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_chronos2_*`` ctypes signatures on ``lib``."""
    sigs = dict(_COMMON_SIGNATURES)
    if cuda:
        sigs["get_vram_bytes"] = ([_VP], ctypes.c_uint64)
    bind_signatures(lib, "tf_chronos2", sigs)
    if not cuda:
        return lib
    start = getattr(lib, "tf_chronos2_start_f32", None)
    if start is not None:
        start.argtypes = lib.tf_chronos2_forward_f32.argtypes[:-2]
        start.restype = _CI
        lib.tf_chronos2_finish_f32.argtypes = [_VP, _F32P, _F64P]
        lib.tf_chronos2_finish_f32.restype = _CI
    for name, argtypes in _CUDA_OPT_SIGNATURES:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = _CI
    return lib


def init_chronos2_meta(engine: Any, tfw_path: str | Path) -> Path:
    path = Path(tfw_path)
    engine.tfw_path = path
    engine._meta = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
    engine.config = engine._meta["config"]
    engine.model_id = engine._meta["model_id"]
    engine.quantiles = [float(q) for q in engine.config["quantiles"]]
    return path


def finish_chronos2_init(engine: Any, *, cuda: bool = False) -> None:
    if not engine._handle:
        err = decode_last_error(engine._lib, "tf_chronos2_last_error", "unknown")
        raise RuntimeError(f"tf_chronos2_create failed: {err}")
    vals = [ctypes.c_int() for _ in range(8)]
    engine._lib.tf_chronos2_get_info(engine._handle, *(ctypes.byref(v) for v in vals))
    (
        engine.d_model,
        engine.num_layers,
        engine.num_heads,
        engine.head_dim,
        engine.patch_size,
        engine.num_quantiles,
        engine.context_length,
        engine.max_output_patches,
    ) = (v.value for v in vals)
    engine.last_ms = 0.0
    if cuda:
        engine._ms = ctypes.c_double(0.0)
        engine._ms_ref = ctypes.byref(engine._ms)
        engine._fn_fwd_dev = getattr(engine._lib, "tf_chronos2_forward_device", None)
        engine._fn_tables = getattr(engine._lib, "tf_chronos2_forward_tables", None)
        engine._fn_start = getattr(engine._lib, "tf_chronos2_start_f32", None)


def _group_ptr(
    group_ids: np.ndarray | None, batch: int
) -> tuple[np.ndarray | None, Any]:
    if group_ids is None:
        return None, None
    grp_arr = np.ascontiguousarray(group_ids, dtype=np.int32)
    if grp_arr.shape != (batch,):
        raise ValueError("check failed: grp_arr.shape == (B,)")
    return grp_arr, grp_arr.ctypes.data_as(_I32P)


def _forward_raw_core(
    engine: Any,
    context: np.ndarray,
    prediction_length: int,
    group_ids: np.ndarray | None,
    future_covariates: np.ndarray | None,
    mode_flag: int,
) -> np.ndarray:
    arr = np.ascontiguousarray(context, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected [N, L_ctx], got {arr.shape}")
    bsz, l_ctx = arr.shape
    horizon = int(prediction_length)
    _grp_arr, grp_ptr = _group_ptr(group_ids, bsz)

    _fut_arr, fut_ptr, l_fut = None, None, 0
    if future_covariates is not None:
        _fut_arr = np.ascontiguousarray(future_covariates, dtype=np.float32)
        if not (_fut_arr.ndim == 2 and _fut_arr.shape[0] == bsz):
            raise ValueError("check failed: fut_arr.ndim == 2 and fut_arr.shape[0] == B")
        l_fut = _fut_arr.shape[1]
        fut_ptr = _fut_arr.ctypes.data_as(_F32P)

    out = np.empty((bsz, engine.num_quantiles, horizon), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = engine._lib.tf_chronos2_forward_f32(
        engine._handle,
        arr.ctypes.data_as(_F32P),
        bsz,
        l_ctx,
        grp_ptr,
        fut_ptr,
        l_fut,
        horizon,
        mode_flag,
        out.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = decode_last_error(engine._lib, "tf_chronos2_last_error", "unknown")
        raise RuntimeError(f"tf_chronos2_forward_f32 failed: {err}")
    engine.last_ms = ms.value
    return out


def _prepare_predict_inputs(
    inputs: np.ndarray | Sequence[np.ndarray],
    cross_learning: bool,
    future_covariates: np.ndarray | None,
) -> tuple[int, int, np.ndarray, np.ndarray | None, np.ndarray | None]:
    arr = np.asarray(inputs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, None, :]
    elif arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 1D/2D/3D array, got {arr.shape}")
    bsz, n_var, length = arr.shape
    flat_ctx = np.ascontiguousarray(arr.reshape(bsz * n_var, length), dtype=np.float32)
    if cross_learning:
        grp: np.ndarray | None = np.zeros((bsz * n_var,), dtype=np.int32)
    elif n_var > 1:
        grp = np.repeat(np.arange(bsz, dtype=np.int32), n_var)
    else:
        grp = None
    fut_flat = None
    if future_covariates is not None:
        farr = np.asarray(future_covariates, dtype=np.float32)
        if farr.ndim == 2:
            farr = farr[:, None, :]
        fut_flat = np.ascontiguousarray(
            farr.reshape(bsz * n_var, farr.shape[-1]), dtype=np.float32
        )
    return bsz, n_var, flat_ctx, grp, fut_flat


@native_call
def _cuda_vram_mb(self: Any) -> float:
    if not getattr(self, "_handle", None):
        return 0.0
    return float(self._lib.tf_chronos2_get_vram_bytes(self._handle)) / (1024.0 * 1024.0)


@native_call
def _cuda_forward_device(
    self: Any,
    *,
    context_ptr: int,
    b_sz: int,
    l_ctx: int,
    prediction_length: int,
    out_ptr: int,
    group_ids: np.ndarray | None = None,
    future_ptr: int = 0,
    l_fut: int = 0,
    stream_ptr: int = 0,
    use_cuda_graph: bool | None = None,
    tables: list[tuple[int, int]] | None = None,
) -> None:
    """Forecast a table on the card."""
    fn = self._fn_fwd_dev if tables is None else self._fn_tables
    if fn is None:
        raise RuntimeError("tf_chronos2_forward_device unavailable")
    g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else -1
    _grp_arr, grp_ptr = _group_ptr(group_ids, b_sz)
    what = (
        self._handle,
        context_ptr,
        b_sz,
        l_ctx,
        grp_ptr,
        future_ptr,
        l_fut,
        int(prediction_length),
    )
    where = (out_ptr, stream_ptr, self._ms_ref)
    if tables is None:
        rc = fn(*what, g_flag, *where)
    else:
        sizes = [(ctypes.c_int32 * len(tables))(*col) for col in zip(*tables, strict=True)]
        rc = fn(*what, *where, len(tables), *sizes)
    if rc != 0:
        err = decode_last_error(self._lib, "tf_chronos2_last_error", "unknown")
        raise RuntimeError(f"tf_chronos2_forward_device failed: {err}")
    self.last_ms = float(self._ms.value)


@native_call
def _cuda_forward_host(
    self: Any,
    *,
    context_ptr: int,
    b_sz: int,
    l_ctx: int,
    prediction_length: int,
    group_ids: np.ndarray | None,
    meanwhile: Callable[[], int],
) -> None:
    """Forecast ``[b_sz, l_ctx]`` values in host memory into ``[b_sz, quantiles, prediction_length]``."""
    start = self._fn_start
    if start is None:
        raise RuntimeError("tf_chronos2_start_f32 unavailable")
    groups = None if group_ids is None else group_ids.ctypes.data_as(_I32P)
    rc = start(
        self._handle,
        ctypes.cast(context_ptr, _F32P),
        b_sz,
        l_ctx,
        groups,
        None,
        0,
        prediction_length,
        1 if self.use_cuda_graph else -1,
    )
    out_ptr = 0
    if rc == 0:
        try:
            out_ptr = meanwhile()
        finally:
            out = ctypes.cast(out_ptr, _F32P) if out_ptr else None
            rc = self._lib.tf_chronos2_finish_f32(self._handle, out, self._ms_ref)
    if rc != 0:
        err = decode_last_error(self._lib, "tf_chronos2_last_error", "unknown")
        raise RuntimeError(f"Chronos-2 forecast failed: {err}")
    self.last_ms = float(self._ms.value)


def _pack_chronos2(
    packer_module: str,
    default_cache_dir_fn: Callable[[str], Path],
    model_id_or_dir: str | Path,
    cache_dir: str | Path | None,
) -> Path:
    pack_fn = importlib.import_module(packer_module).pack_chronos2_weights
    slug = str(model_id_or_dir).strip("/").replace("/", "__")
    cdir = Path(cache_dir) if cache_dir else default_cache_dir_fn("chronos2")
    return Path(pack_fn(model_id_or_dir, cdir / f"{slug}.tfw"))


def _make_cuda_chronos2_methods(
    packer_module: str, default_cache_dir_fn: Callable[[str], Path]
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | Path = "amazon/chronos-2",
        cache_dir: str | Path | None = None,
        use_cuda_graph: bool = True,
        lib_path: str | Path | None = None,
    ) -> Any:
        tfw = _pack_chronos2(packer_module, default_cache_dir_fn, model_id_or_dir, cache_dir)
        return cls(tfw, use_cuda_graph=use_cuda_graph, lib_path=lib_path)

    @native_call
    def forward_raw(
        self: Any,
        context: np.ndarray,
        prediction_length: int = 64,
        group_ids: np.ndarray | None = None,
        future_covariates: np.ndarray | None = None,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray:
        g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else -1
        return _forward_raw_core(self, context, prediction_length, group_ids, future_covariates, g_flag)

    def predict(
        self: Any,
        inputs: np.ndarray | Sequence[np.ndarray],
        prediction_length: int = 64,
        cross_learning: bool = False,
        future_covariates: np.ndarray | None = None,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray:
        bsz, n_var, flat_ctx, grp, fut_flat = _prepare_predict_inputs(inputs, cross_learning, future_covariates)
        out = self.forward_raw(
            flat_ctx,
            prediction_length=prediction_length,
            group_ids=grp,
            future_covariates=fut_flat,
            use_cuda_graph=use_cuda_graph,
        )
        return out.reshape(bsz, n_var, self.num_quantiles, int(prediction_length))

    return {
        "from_pretrained": from_pretrained,
        "forward_raw": forward_raw,
        "predict": predict,
        "vram_mb": _cuda_vram_mb,
        "has_device_forward": property(lambda self: self._fn_fwd_dev is not None),
        "has_tables": property(lambda self: self._fn_tables is not None),
        "forward_device": _cuda_forward_device,
        "has_host_forward": property(lambda self: self._fn_start is not None),
        "forward_host": _cuda_forward_host,
    }


def _make_metal_chronos2_methods(
    packer_module: str,
    default_cache_dir_fn: Callable[[str], Path],
    default_layers_per_commit: int,
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | Path = "amazon/chronos-2",
        cache_dir: str | Path | None = None,
        layers_per_commit: int = default_layers_per_commit,
    ) -> Any:
        tfw = _pack_chronos2(packer_module, default_cache_dir_fn, model_id_or_dir, cache_dir)
        return cls(tfw, layers_per_commit=layers_per_commit)

    @native_call
    def forward_raw(
        self: Any,
        context: np.ndarray,
        prediction_length: int = 64,
        group_ids: np.ndarray | None = None,
        future_covariates: np.ndarray | None = None,
        layers_per_commit: int | None = None,
    ) -> np.ndarray:
        lpc = self.layers_per_commit if layers_per_commit is None else int(layers_per_commit)
        return _forward_raw_core(self, context, prediction_length, group_ids, future_covariates, lpc)

    def predict(
        self: Any,
        inputs: np.ndarray | Sequence[np.ndarray],
        prediction_length: int = 64,
        cross_learning: bool = False,
        future_covariates: np.ndarray | None = None,
        layers_per_commit: int | None = None,
    ) -> np.ndarray:
        bsz, n_var, flat_ctx, grp, fut_flat = _prepare_predict_inputs(inputs, cross_learning, future_covariates)
        out = self.forward_raw(
            flat_ctx,
            prediction_length=prediction_length,
            group_ids=grp,
            future_covariates=fut_flat,
            layers_per_commit=layers_per_commit,
        )
        return out.reshape(bsz, n_var, self.num_quantiles, int(prediction_length))

    return {
        "from_pretrained": from_pretrained,
        "forward_raw": forward_raw,
        "predict": predict,
    }


def make_chronos2_methods(
    *,
    cuda: bool,
    packer_module: str,
    default_cache_dir_fn: Callable[[str], Path],
    default_layers_per_commit: int = -1,
) -> dict[str, Any]:
    if cuda:
        return _make_cuda_chronos2_methods(packer_module, default_cache_dir_fn)
    return _make_metal_chronos2_methods(
        packer_module, default_cache_dir_fn, default_layers_per_commit
    )
