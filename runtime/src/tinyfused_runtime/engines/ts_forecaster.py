# SPDX-License-Identifier: MIT
"""Shared time-series forecaster (Chronos-Bolt & PatchTST) engine helpers."""

from __future__ import annotations

import ctypes
import importlib
import json
import os
import pathlib
from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import partial, wraps
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]
from tinyfused_runtime import _patchtst
from tinyfused_runtime._series_lengths import by_length
from tinyfused_runtime._vision import PackedModel

from ._ctypes_wrapper import CTypesABI, decode_last_error, native_call

BOLT_ARGUMENTS = ("inputs", "prediction_length", "limit_prediction_length")
_FAMILY_NAMES: dict[int, str] = {0: "chronos_bolt", 1: "patchtst"}
_F32P = ctypes.POINTER(ctypes.c_float)
_U8P = ctypes.POINTER(ctypes.c_uint8)


class TsForecasterInfo(ctypes.Structure):
    """Exact mirror of ``struct TsForecasterInfo`` in ``tf_ts_forecaster_engine.mm``."""

    _fields_ = [
        (name, ctypes.c_int32)
        for name in (
            "model_family",
            "d_model",
            "d_kv",
            "d_ff",
            "num_heads",
            "num_layers",
            "num_decoder_layers",
            "context_length",
            "prediction_length",
            "num_quantiles",
            "num_input_channels",
            "patch_length",
            "patch_stride",
            "use_reg_or_cls",
        )
    ]


TSF_CUDA_ABI = CTypesABI(
    "tf_tsf",
    {
        "last_error": ([], "s"),
        "create": (["s", "s", "i"], "v"),
        "destroy": (["v"], None),
        "get_info": (["v", *(["i*"] * 11)], "i"),
        "get_vram_bytes": (["v"], "u64"),
        "chronos_bolt_forward_f32": (["v", "f*", "i", "i", "i", "i", "f*", "d*"], "i"),
        "patchtst_forward_f32": (["v", "f*", "u8*", "i", "i", "i", "i", "f*", "d*"], "i"),
    },
    optional={
        "patchtst_forward_device": (
            ["v", "v", "v", "i", "i", "i", "i", "v", "v", "v", "v", "d*"],
            "i",
        ),
    },
)

_TSF_CUDA_PATCHTST_FAST_ABI = CTypesABI(
    "tf_tsf",
    {
        "patchtst_accepts": (["v", "v", "i", "v"], "i"),
        "patchtst_start": (["v", "v", "i", "v", "v", "v", "v"], "i"),
    },
)


def bind_tsf_cuda_lib(lib: Any) -> Any:
    """Bind CUDA ``tf_tsf_*`` signatures, requiring ``accepts`` and ``start`` atomically."""
    TSF_CUDA_ABI.bind(lib)
    if hasattr(lib, "tf_tsf_patchtst_accepts") or hasattr(lib, "tf_tsf_patchtst_start"):
        _TSF_CUDA_PATCHTST_FAST_ABI.bind(lib)
    return lib


def bind_tsf_metal_lib(
    lib: Any, info_struct: type[ctypes.Structure] = TsForecasterInfo
) -> Any:
    """Bind Metal ``tf_tsf_*`` ctypes signatures on ``lib``."""
    return CTypesABI(
        "tf_tsf",
        {
            "last_error": ([], "s"),
            "create": (["s", "s"], "v"),
            "destroy": (["v"], None),
            "get_info": (["v", ctypes.POINTER(info_struct)], "i"),
            "chronos_bolt_forward_f32": (
                ["v", "f*", "f*", "i", "i", "i", "i", "f*", "d*"],
                "i",
            ),
            "patchtst_forward_f32": (
                ["v", "f*", "f*", "i", "i", "i", "i", "f*", "d*"],
                "i",
            ),
        },
        optional={
            "patchtst_forward_f32_stats": (
                ["v", "f*", "f*", "i", "i", "i", "i", "f*", "f*", "f*", "d*"],
                "i",
            ),
        },
    ).bind(lib)


def _repo_root_candidates(origin_file: str) -> list[pathlib.Path]:
    for parent in pathlib.Path(origin_file).resolve().parents:
        if (parent / "native" / "cuda").is_dir():
            return [parent]
    return []


def resolve_cuda_library_path(
    lib_path: str | pathlib.Path | None,
    *,
    origin_file: str,
    lib_name: str = "libtf_ts_forecaster_cuda.so",
) -> pathlib.Path:
    """Locate ``libtf_ts_forecaster_cuda.so`` from explicit path, env, wheel, or repo."""
    if lib_path is not None:
        cand = pathlib.Path(lib_path)
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Explicit CUDA library not found: {cand}")
    candidates: list[pathlib.Path] = []
    if env_dir := os.environ.get("TINYFUSED_CUDA_LIB_DIR"):
        candidates.append(pathlib.Path(env_dir) / lib_name)
    candidates.append(pathlib.Path(origin_file).resolve().parent.parent / "_libs" / lib_name)
    candidates.extend(
        root / "native" / "cuda" / "engines" / "ts_forecaster" / lib_name
        for root in _repo_root_candidates(origin_file)
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    try:
        from tinyfused_cuda import library_path

        resolved = pathlib.Path(library_path("ts_forecaster"))
        if resolved.is_file():
            return resolved
    except (ImportError, FileNotFoundError, OSError):
        pass
    raise FileNotFoundError(
        f"Could not locate {lib_name}; compile native/cuda/engines/ts_forecaster "
        "or set TINYFUSED_CUDA_LIB_DIR"
    )


def resolve_cuda_shader_path(
    shader_path: str | pathlib.Path | None,
    *,
    origin_file: str,
    shader_name: str = "tf_ts_forecaster_cuda.cuh",
) -> pathlib.Path | None:
    """Locate ``tf_ts_forecaster_cuda.cuh`` if available on disk."""
    if shader_path is not None:
        cand = pathlib.Path(shader_path)
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Explicit CUDA shader not found: {cand}")
    candidates: list[pathlib.Path] = []
    if env_dir := os.environ.get("TF_CUDA_SHADER_DIR"):
        base = pathlib.Path(env_dir)
        candidates.extend((base / "ts_forecaster" / shader_name, base / shader_name))
    pkg_dir = pathlib.Path(origin_file).resolve().parent.parent
    candidates.extend(
        (
            pkg_dir / "_shaders" / shader_name,
            pkg_dir / "_shaders" / "ts_forecaster" / shader_name,
            pkg_dir / "_libs" / "shaders" / shader_name,
        )
    )
    candidates.extend(
        root / "native" / "cuda" / "engines" / "ts_forecaster" / shader_name
        for root in _repo_root_candidates(origin_file)
    )
    return next((c for c in candidates if c.is_file()), None)


def tsf_last_error(lib: Any, default: str = "unknown") -> str:
    return decode_last_error(lib, "tf_tsf_last_error", default)


def init_tsf_cuda_info(engine: Any) -> None:
    if not engine._handle:
        raise RuntimeError(f"tf_tsf_create failed: {tsf_last_error(engine._lib)}")
    fields = [ctypes.c_int() for _ in range(11)]
    if engine._lib.tf_tsf_get_info(engine._handle, *(ctypes.byref(f) for f in fields)) != 0:
        engine.close()
        raise RuntimeError("tf_tsf_get_info failed")
    vals = [f.value for f in fields]
    engine.model_family = _FAMILY_NAMES.get(vals[0], f"unknown({vals[0]})")
    (
        engine.d_model,
        engine.num_layers,
        engine.num_decoder_layers,
        engine.num_heads,
        engine.head_dim,
        engine.context_length,
        engine.prediction_length,
        engine.num_quantiles,
        engine.num_input_channels,
        engine.patch_size,
    ) = vals[1:]
    engine.last_ms = 0.0
    engine._ms = ctypes.c_double(0.0)
    engine._ms_ref = ctypes.byref(engine._ms)
    engine._fn_pt_dev = getattr(engine._lib, "tf_tsf_patchtst_forward_device", None)
    accepts = getattr(engine._lib, "tf_tsf_patchtst_accepts", None)
    start = getattr(engine._lib, "tf_tsf_patchtst_start", None)
    engine._fn_pt_accepts = accepts if (accepts is not None and start is not None) else None


def init_tsf_metal_info(engine: Any, sidecar_path: pathlib.Path) -> None:
    engine._meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    engine.config = dict(engine._meta.get("config", {}))
    engine.model_id = str(engine._meta.get("model_id", engine.tfw_path.stem))


def finish_tsf_metal_info(engine: Any) -> None:
    if not engine._handle:
        raise RuntimeError(
            f"tf_tsf_create failed: {tsf_last_error(engine._lib, 'unknown native error')}"
        )
    engine._handle = int(engine._handle)
    info = TsForecasterInfo()
    if engine._lib.tf_tsf_get_info(engine._handle, ctypes.byref(info)) != 0:
        engine.close()
        raise RuntimeError(
            f"tf_tsf_get_info failed: {tsf_last_error(engine._lib, 'unknown native error')}"
        )
    engine.model_family = "chronos_bolt" if int(info.model_family) == 0 else "patchtst"
    for field_name, _ in TsForecasterInfo._fields_[1:-1]:
        setattr(engine, field_name, int(getattr(info, field_name)))
    engine.use_reg_or_cls = bool(info.use_reg_or_cls)
    raw_q = engine.config.get("quantiles", [])
    engine.quantiles = [float(q) for q in raw_q] if engine.model_family == "chronos_bolt" else []
    engine.last_ms = 0.0


def pack_ts_forecaster_tfw(
    packer_fn: Callable[..., pathlib.Path],
    model_id_or_dir: str | pathlib.Path,
    *,
    default_cache_fn: Callable[[str], pathlib.Path],
    cache_dir: str | pathlib.Path | None = None,
    force_pack: bool = False,
    patchtst_fp32: bool = False,
    extra_kwargs: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Resolve cache path and pack a Chronos-Bolt or PatchTST checkpoint."""
    slug = str(model_id_or_dir).strip("/").replace("/", "__")
    cdir = pathlib.Path(cache_dir) if cache_dir is not None else default_cache_fn("ts_forecaster")
    if patchtst_fp32:
        slug += ".patchtst-f32"
    return packer_fn(
        model_id_or_dir,
        cdir / f"{slug}.tfw",
        force=force_pack,
        patchtst_fp32=patchtst_fp32,
        **(extra_kwargs or {}),
    )


def validate_patchtst_past(
    past_values: Any, context_length: int, num_input_channels: int
) -> tuple[NDArray[np.float32], int, int, int]:
    """Validate and normalize 2D ``[L, C]`` or 3D ``[B, L, C]`` PatchTST inputs."""
    arr = np.ascontiguousarray(past_values, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D [L, C] or 3D [B, L, C] past_values, got shape {arr.shape}")
    bsz, seq_len, channels = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    if seq_len != context_length or channels != num_input_channels:
        raise ValueError(
            f"Expected shape [B, {context_length}, {num_input_channels}], got {arr.shape}"
        )
    return arr, bsz, seq_len, channels


def _prep_patchtst_mask(
    mask: Any | None, expected_shape: tuple[int, ...], *, as_u8: bool, err_prefix: str
) -> tuple[Any | None, Any]:
    if mask is None:
        return None, None
    m = np.asarray(mask) if as_u8 else np.ascontiguousarray(mask, dtype=np.float32)
    if m.ndim == 2:
        m = m[None, :, :]
    if m.shape != expected_shape:
        raise ValueError(f"{err_prefix} shape {m.shape} does not match {expected_shape}")
    if as_u8:
        arr = np.ascontiguousarray(m != 0, dtype=np.uint8)
        return arr, arr.ctypes.data_as(_U8P)
    return m, m.ctypes.data_as(_F32P)


# ---------------------------------------------------------------------------
# CUDA engine methods
# ---------------------------------------------------------------------------


@native_call
def _cuda_vram_mb(self: Any) -> float:
    return float(self._lib.tf_tsf_get_vram_bytes(self._handle)) / (1024.0 * 1024.0)


@native_call
def _cuda_forward_patchtst_device(
    self: Any,
    *,
    past_ptr: int,
    b_sz: int,
    l_ctx: int,
    channels: int,
    out_pred_ptr: int,
    mask_ptr: int = 0,
    out_loc_ptr: int = 0,
    out_scale_ptr: int = 0,
    stream_ptr: int = 0,
    use_cuda_graph: bool | None = None,
) -> None:
    fn = self._fn_pt_dev
    if fn is None:
        raise RuntimeError("tf_tsf_patchtst_forward_device unavailable")
    if self.model_family != "patchtst":
        raise ValueError(f"Engine loaded {self.model_family!r}, cannot call forward_patchtst_device")
    g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph) else -1
    rc = fn(
        self._handle, past_ptr, mask_ptr, b_sz, l_ctx, channels, g_flag,
        out_pred_ptr, out_loc_ptr, out_scale_ptr, stream_ptr, self._ms_ref,
    )
    if rc != 0:
        raise RuntimeError(f"tf_tsf_patchtst_forward_device failed: {self._error()}")
    self.last_ms = float(self._ms.value)


@native_call
def _cuda_accepts_patchtst(self: Any, past_ptr: int, b_sz: int, stream_ptr: int) -> bool:
    fn = self._fn_pt_accepts
    if fn is None or self.model_family != "patchtst":
        return False
    rc = int(fn(self._handle, past_ptr, b_sz, stream_ptr))
    if rc < 0:
        raise RuntimeError(f"tf_tsf_patchtst_accepts failed: {self._error()}")
    return rc == 1


@native_call
def _cuda_start_patchtst(
    self: Any,
    past_ptr: int,
    b_sz: int,
    out_pred_ptr: int,
    out_loc_ptr: int,
    out_scale_ptr: int,
    stream_ptr: int,
) -> None:
    rc = self._lib.tf_tsf_patchtst_start(
        self._handle, past_ptr, b_sz, out_pred_ptr, out_loc_ptr, out_scale_ptr, stream_ptr
    )
    if rc != 0:
        raise RuntimeError(f"tf_tsf_patchtst_start failed: {self._error()}")


@native_call
def _cuda_forecast_chronos_bolt(
    self: Any,
    context: NDArray[np.floating[Any]],
    *,
    prediction_length: int | None = None,
    use_cuda_graph: bool | None = None,
) -> NDArray[np.float32]:
    if self.model_family != "chronos_bolt":
        raise ValueError(f"Engine loaded {self.model_family!r}, cannot call forecast_chronos_bolt")
    arr = np.ascontiguousarray(context, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D [L] or 2D [B, L] context, got {arr.shape}")
    bsz, seq_len = int(arr.shape[0]), int(arr.shape[1])
    horizon = self.prediction_length if prediction_length is None else int(prediction_length)
    if horizon <= 0 or horizon > self.prediction_length:
        raise ValueError(f"prediction_length must be in [1, {self.prediction_length}], got {horizon}")
    g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)) else -1
    out = np.empty((bsz, self.num_quantiles, horizon), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_tsf_chronos_bolt_forward_f32(
        self._handle, arr.ctypes.data_as(_F32P), bsz, seq_len, horizon, g_flag,
        out.ctypes.data_as(_F32P), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"tf_tsf_chronos_bolt_forward_f32 failed: {self._error()}")
    self.last_ms = float(ms.value)
    return out


@native_call
def _cuda_forecast_patchtst(
    self: Any,
    past_values: NDArray[np.floating[Any]],
    *,
    observed_mask: NDArray[Any] | None = None,
    use_cuda_graph: bool | None = None,
) -> NDArray[np.float32]:
    if self.model_family != "patchtst":
        raise ValueError(f"Engine loaded {self.model_family!r}, cannot call forecast_patchtst")
    arr, bsz, seq_len, channels = validate_patchtst_past(
        past_values, self.context_length, self.num_input_channels
    )
    _m_arr, mask_ptr = _prep_patchtst_mask(
        observed_mask, arr.shape, as_u8=True, err_prefix="observed_mask"
    )
    g_flag = 1 if (self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)) else -1
    out = np.empty((bsz, self.prediction_length, channels), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_tsf_patchtst_forward_f32(
        self._handle, arr.ctypes.data_as(_F32P), mask_ptr, bsz, seq_len, channels, g_flag,
        out.ctypes.data_as(_F32P), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"tf_tsf_patchtst_forward_f32 failed: {self._error()}")
    self.last_ms = float(ms.value)
    return out


def _cuda_predict(
    self: Any,
    inputs: NDArray[np.floating[Any]],
    *,
    prediction_length: int | None = None,
    observed_mask: NDArray[Any] | None = None,
    use_cuda_graph: bool | None = None,
) -> NDArray[np.float32]:
    if self.model_family == "chronos_bolt":
        return self.forecast_chronos_bolt(
            inputs, prediction_length=prediction_length, use_cuda_graph=use_cuda_graph
        )
    return self.forecast_patchtst(
        inputs, observed_mask=observed_mask, use_cuda_graph=use_cuda_graph
    )


def make_tsf_cuda_methods(
    packer_module: str, default_cache_dir_fn: Callable[[str], pathlib.Path]
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | pathlib.Path = "amazon/chronos-bolt-small",
        *,
        cache_dir: str | pathlib.Path | None = None,
        force_pack: bool = False,
        patchtst_fp32: bool = False,
        use_cuda_graph: bool = True,
        device_id: int = 0,
        lib_path: str | pathlib.Path | None = None,
        shader_path: str | pathlib.Path | None = None,
    ) -> Any:
        pack_fn = importlib.import_module(packer_module).pack_ts_forecaster_weights
        tfw = pack_ts_forecaster_tfw(
            pack_fn, model_id_or_dir, default_cache_fn=default_cache_dir_fn,
            cache_dir=cache_dir, force_pack=force_pack, patchtst_fp32=patchtst_fp32,
        )
        return cls(
            tfw, use_cuda_graph=use_cuda_graph, device_id=device_id,
            lib_path=lib_path, shader_path=shader_path,
        )

    return {
        "from_pretrained": from_pretrained,
        "vram_mb": _cuda_vram_mb,
        "has_patchtst_device_forward": property(lambda self: self._fn_pt_dev is not None),
        "forward_patchtst_device": _cuda_forward_patchtst_device,
        "accepts_patchtst": _cuda_accepts_patchtst,
        "start_patchtst": _cuda_start_patchtst,
        "forecast_chronos_bolt": _cuda_forecast_chronos_bolt,
        "_error": lambda self: tsf_last_error(self._lib),
        "forecast_patchtst": _cuda_forecast_patchtst,
        "predict": _cuda_predict,
    }


# ---------------------------------------------------------------------------
# Metal engine methods
# ---------------------------------------------------------------------------


@native_call
def _metal_chronos_bolt_step(
    self: Any, context: np.ndarray, mask: np.ndarray | None, h_out: int, lpc: int
) -> np.ndarray:
    arr = np.ascontiguousarray(context, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D context [B, L_ctx], got shape {arr.shape}")
    bsz, l_ctx = int(arr.shape[0]), int(arr.shape[1])
    _m_arr, mask_ptr = None, None
    if mask is not None:
        _m_arr = np.ascontiguousarray(mask, dtype=np.float32)
        if _m_arr.shape != arr.shape:
            raise ValueError(f"mask shape {_m_arr.shape} must match context shape {arr.shape}")
        mask_ptr = _m_arr.ctypes.data_as(_F32P)
    out = np.empty((bsz, self.num_quantiles, h_out), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_tsf_chronos_bolt_forward_f32(
        self._handle, arr.ctypes.data_as(_F32P), mask_ptr, bsz, l_ctx,
        int(h_out), int(lpc), out.ctypes.data_as(_F32P), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_tsf_chronos_bolt_forward_f32 failed: {tsf_last_error(self._lib, 'unknown native error')}"
        )
    self.last_ms = float(ms.value)
    return out


def _metal_rollout_bolt(
    self: Any, arr: np.ndarray, mask_arr: np.ndarray | None, h_req: int, lpc: int
) -> np.ndarray:
    ctx = arr[..., -self.context_length :]
    msk = mask_arr[..., -self.context_length :] if mask_arr is not None else None
    cur_pred = self._chronos_bolt_step(ctx, msk, self.prediction_length, lpc)
    total_ms = self.last_ms
    preds = [cur_pred]
    remaining = h_req - self.prediction_length
    bsz, n_q = int(ctx.shape[0]), self.num_quantiles
    ctx_exp = np.repeat(ctx[:, None, :], n_q, axis=1)
    q_levels = np.asarray(self.quantiles, dtype=np.float64)
    while remaining > 0:
        ctx_exp = np.concatenate([ctx_exp, cur_pred], axis=-1)[..., -self.context_length :]
        step = self._chronos_bolt_step(
            ctx_exp.reshape(bsz * n_q, ctx_exp.shape[-1]), None, self.prediction_length, lpc
        )
        total_ms += self.last_ms
        cur_pred = (
            np.quantile(step.reshape(bsz, n_q * n_q, self.prediction_length), q_levels, axis=1)
            .transpose(1, 0, 2)
            .astype(np.float32)
        )
        preds.append(cur_pred)
        remaining -= self.prediction_length
    self.last_ms = total_ms
    return np.ascontiguousarray(np.concatenate(preds, axis=-1)[..., :h_req], dtype=np.float32)


def _normalize_bolt_2d(
    context: Any, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray | None]:
    arr = np.asarray(context, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D [L] or 2D [B, L] context, got shape {arr.shape}")
    if mask is None:
        return arr, None
    mask_arr = np.asarray(mask, dtype=np.float32)
    return arr, mask_arr[None, :] if mask_arr.ndim == 1 else mask_arr


def _metal_forecast_chronos_bolt(
    self: Any,
    context: np.ndarray | Sequence[np.ndarray],
    prediction_length: int | None = None,
    mask: np.ndarray | None = None,
    layers_per_commit: int | None = None,
) -> np.ndarray:
    if self.model_family != "chronos_bolt":
        raise RuntimeError(
            f"forecast_chronos_bolt requires model_family='chronos_bolt', loaded {self.model_family!r}"
        )
    arr, mask_arr = _normalize_bolt_2d(context, mask)
    h_req = self.prediction_length if prediction_length is None else int(prediction_length)
    if h_req <= 0:
        raise ValueError(f"prediction_length must be positive, got {h_req}")
    lpc = self.layers_per_commit if layers_per_commit is None else int(layers_per_commit)
    if h_req <= self.prediction_length:
        return self._chronos_bolt_step(arr, mask_arr, h_req, lpc)
    return _metal_rollout_bolt(self, arr, mask_arr, h_req, lpc)


def _metal_predict_quantiles(
    self: Any,
    context: np.ndarray | Sequence[np.ndarray],
    prediction_length: int | None = None,
    quantile_levels: Sequence[float] | None = None,
    mask: np.ndarray | None = None,
    layers_per_commit: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    raw = self.forecast_chronos_bolt(
        context, prediction_length=prediction_length, mask=mask, layers_per_commit=layers_per_commit
    )
    preds_bhq = np.swapaxes(raw, 1, 2)
    levels = list(self.quantiles) if quantile_levels is None else [float(q) for q in quantile_levels]
    if all(q in self.quantiles for q in levels):
        idxs = [self.quantiles.index(q) for q in levels]
        q_out = np.ascontiguousarray(preds_bhq[..., idxs], dtype=np.float32)
    else:
        aug = np.concatenate([preds_bhq[..., :1], preds_bhq, preds_bhq[..., -1:]], axis=-1)
        q_out = (
            np.quantile(aug, np.asarray(levels, dtype=np.float64), axis=-1)
            .transpose(1, 2, 0)
            .astype(np.float32)
        )
    med_idx = self.quantiles.index(0.5) if 0.5 in self.quantiles else (len(self.quantiles) // 2)
    return q_out, np.ascontiguousarray(preds_bhq[..., med_idx], dtype=np.float32)


@native_call
def _metal_forecast_patchtst(
    self: Any,
    past_values: np.ndarray,
    past_observed_mask: np.ndarray | None = None,
    layers_per_commit: int | None = None,
) -> np.ndarray:
    if self.model_family != "patchtst":
        raise RuntimeError(
            f"forecast_patchtst requires model_family='patchtst', loaded {self.model_family!r}"
        )
    arr, bsz, seq_len, num_ch = validate_patchtst_past(
        past_values, self.context_length, self.num_input_channels
    )
    _m_arr, mask_ptr = _prep_patchtst_mask(
        past_observed_mask, arr.shape, as_u8=False, err_prefix="past_observed_mask"
    )
    lpc = self.layers_per_commit if layers_per_commit is None else int(layers_per_commit)
    out = np.empty((bsz, self.prediction_length, num_ch), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_tsf_patchtst_forward_f32(
        self._handle, arr.ctypes.data_as(_F32P), mask_ptr, bsz, seq_len, num_ch, lpc,
        out.ctypes.data_as(_F32P), ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_tsf_patchtst_forward_f32 failed: {tsf_last_error(self._lib, 'unknown native error')}"
        )
    self.last_ms = float(ms.value)
    return out


@native_call
def _metal_predict_patchtst_with_stats(
    self: Any,
    past_values: np.ndarray,
    past_observed_mask: np.ndarray | None = None,
    layers_per_commit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if self.model_family != "patchtst":
        raise RuntimeError(
            f"predict_patchtst_with_stats requires patchtst, got {self.model_family!r}"
        )
    arr = np.ascontiguousarray(past_values, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    bsz, seq_len, num_ch = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
    _m_arr, mask_ptr = None, None
    if past_observed_mask is not None:
        _m_arr = np.ascontiguousarray(past_observed_mask, dtype=np.float32)
        if _m_arr.ndim == 2:
            _m_arr = _m_arr[None, :, :]
        mask_ptr = _m_arr.ctypes.data_as(_F32P)
    lpc = self.layers_per_commit if layers_per_commit is None else int(layers_per_commit)
    out = np.empty((bsz, self.prediction_length, num_ch), dtype=np.float32)
    loc = np.empty((bsz, 1, num_ch), dtype=np.float32)
    scale = np.empty((bsz, 1, num_ch), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_tsf_patchtst_forward_f32_stats(
        self._handle, arr.ctypes.data_as(_F32P), mask_ptr, bsz, seq_len, num_ch, lpc,
        out.ctypes.data_as(_F32P), loc.ctypes.data_as(_F32P), scale.ctypes.data_as(_F32P),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_tsf_patchtst_forward_f32_stats failed: {tsf_last_error(self._lib, 'unknown native error')}"
        )
    self.last_ms = float(ms.value)
    return out, loc, scale


def _metal_predict(
    self: Any,
    inputs: np.ndarray | Sequence[np.ndarray],
    *,
    prediction_length: int | None = None,
    mask: np.ndarray | None = None,
    layers_per_commit: int | None = None,
) -> np.ndarray:
    if self.model_family == "chronos_bolt":
        return self.forecast_chronos_bolt(
            inputs, prediction_length=prediction_length, mask=mask, layers_per_commit=layers_per_commit
        )
    if prediction_length is not None and int(prediction_length) != self.prediction_length:
        raise ValueError(
            f"PatchTST prediction_length is fixed at {self.prediction_length}, got {prediction_length}"
        )
    return self.forecast_patchtst(
        np.asarray(inputs, dtype=np.float32), past_observed_mask=mask, layers_per_commit=layers_per_commit
    )


def make_tsf_metal_methods(
    packer_module: str, default_cache_dir_fn: Callable[[str], pathlib.Path]
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | pathlib.Path,
        *,
        model_family: str | None = None,
        cache_dir: str | pathlib.Path | None = None,
        layers_per_commit: int = 0,
        lib_path: str | pathlib.Path | None = None,
        force_pack: bool = False,
        patchtst_fp32: bool = False,
    ) -> Any:
        pack_fn = importlib.import_module(packer_module).pack_ts_forecaster_weights
        tfw = pack_ts_forecaster_tfw(
            pack_fn, model_id_or_dir, default_cache_fn=default_cache_dir_fn,
            cache_dir=cache_dir, force_pack=force_pack, patchtst_fp32=patchtst_fp32,
            extra_kwargs={"model_family": model_family},
        )
        return cls(tfw, layers_per_commit=layers_per_commit, lib_path=lib_path)

    return {
        "from_pretrained": from_pretrained,
        "_chronos_bolt_step": _metal_chronos_bolt_step,
        "forecast_chronos_bolt": _metal_forecast_chronos_bolt,
        "predict_quantiles": _metal_predict_quantiles,
        "forecast_patchtst": _metal_forecast_patchtst,
        "has_patchtst_stats": property(
            lambda self: getattr(self._lib, "tf_tsf_patchtst_forward_f32_stats", None) is not None
        ),
        "predict_patchtst_with_stats": _metal_predict_patchtst_with_stats,
        "predict": _metal_predict,
    }


# ---------------------------------------------------------------------------
# Drop-in helpers (Chronos-Bolt & PatchTST)
# ---------------------------------------------------------------------------


def bolt_request(
    args: tuple[Any, ...], kwargs: dict[str, Any], maximum: int
) -> tuple[Any, int | None] | None:
    if (
        len(args) > len(BOLT_ARGUMENTS)
        or kwargs.keys() - set(BOLT_ARGUMENTS)
        or any(name in kwargs for name in BOLT_ARGUMENTS[: len(args)])
    ):
        return None
    options = dict(zip(BOLT_ARGUMENTS, args))
    options.update(kwargs)
    length = options.get("prediction_length")
    if length is not None and (type(length) is not int or not 1 <= length <= maximum):
        return None
    return options.get("inputs"), length


def bolt_rows(
    series: list[Any], limit: int, as_array_fn: Callable[[Any], Any]
) -> list[np.ndarray] | None:
    """Return series of different lengths; the model sees the last ``limit`` values of each."""
    if any(item.device != series[0].device for item in series):
        return None
    rows = [np.asarray(as_array_fn(item[-limit:])) for item in series]
    if any(row.dtype.kind not in "iuf" for row in rows) or not any(row.size for row in rows):
        return None
    return rows


def bolt_padded(
    series: list[Any], limit: int, as_array_fn: Callable[[Any], Any]
) -> NDArray[np.float32] | None:
    """Stack series of different lengths as upstream does, shorter ones behind NaN."""
    if any(item.device != series[0].device for item in series):
        return None
    rows = [np.asarray(as_array_fn(item[-limit:])) for item in series]
    if any(row.dtype.kind not in "iuf" for row in rows):
        return None
    width = max(row.size for row in rows)
    values = np.full((len(rows), width), np.nan, dtype=np.float32)
    for value, row in zip(values, rows, strict=True):
        value[width - row.size :] = row
    return values


def _is_1d_tensor_list(torch: Any, inputs: Any) -> bool:
    return (
        isinstance(inputs, list)
        and bool(inputs)
        and all(isinstance(item, torch.Tensor) and item.ndim == 1 for item in inputs)
    )


def _extract_bolt_list(
    torch: Any,
    inputs: list[Any],
    as_array_fn: Callable[[Any], Any],
    context_length: int | None,
    ragged_rows: bool,
) -> Any:
    if context_length is None:
        return np.asarray([as_array_fn(item) for item in inputs])
    if any(item.shape != inputs[0].shape for item in inputs):
        fn = bolt_rows if ragged_rows else bolt_padded
        return fn(inputs, context_length, as_array_fn)
    return (
        np.asarray([as_array_fn(item) for item in inputs])
        if ragged_rows
        else np.asarray(as_array_fn(torch.stack(inputs)))
    )


def _extract_bolt_array(
    torch: Any,
    inputs: Any,
    as_array_fn: Callable[[Any], Any],
    context_length: int | None,
    *,
    ragged_rows: bool = False,
) -> Any:
    if isinstance(inputs, torch.Tensor):
        return np.asarray(as_array_fn(inputs))
    if not _is_1d_tensor_list(torch, inputs):
        return None
    return _extract_bolt_list(torch, inputs, as_array_fn, context_length, ragged_rows)


def bolt_values(
    torch: Any,
    inputs: Any,
    as_array_fn: Callable[[Any], Any],
    context_length: int | None = None,
    *,
    ragged_rows: bool = False,
) -> Any:
    try:
        values = _extract_bolt_array(
            torch, inputs, as_array_fn, context_length, ragged_rows=ragged_rows
        )
    except (TypeError, ValueError, RuntimeError):
        return None
    if ragged_rows and isinstance(values, list):
        return values
    if (
        values is None
        or values.ndim not in (1, 2)
        or not values.size
        or values.dtype.kind not in "iuf"
    ):
        return None
    return values


def bolt_forecast(
    native: Any, values: Any, prediction_length: int | None
) -> np.ndarray:
    forecast = partial(native.forecast_chronos_bolt, prediction_length=prediction_length)
    if isinstance(values, np.ndarray):
        return forecast(values)
    # Beside its patches a row has the register and the one query of the decoder.
    return by_length(values, native.patch_length, 2, native.pass_positions, forecast)


def bolt_settings(network: Any) -> list[Any]:
    """Return the settings that the original reads in a call, outside its layers."""
    names = ("chronos_config", "decoder_start_token_id", "reg_token_id")
    config = [getattr(network.config, name, None) for name in names]
    return [vars(network.chronos_config), *config]


def _bolt_refusal(packed: Any, model: Any, settings: list[Any]) -> str:
    if not packed.unchanged(model):
        return "layers or weights changed after loading"
    if bolt_settings(model.model) != settings:
        return "settings changed after loading"
    return ""


def make_bolt_predict(
    dropin: Any,
    model: Any,
    native: Any,
    record: dict[str, Any],
    *,
    pad_ragged: bool = False,
    ragged_rows: bool = False,
    packed_model_cls: Any = None,
) -> Any:
    original = model.predict
    torch = dropin.torch_module()
    packed_cls = PackedModel if packed_model_cls is None else packed_model_cls
    packed = packed_cls(torch, torch.nn.ModuleDict({"model": model.model}))
    settings = deepcopy(bolt_settings(model.model))
    ctx_limit = native.context_length if (pad_ragged or ragged_rows) else None

    @wraps(original)
    def predict(*args: Any, **kwargs: Any) -> Any:
        request = bolt_request(args, kwargs, native.prediction_length)
        if request is None:
            return dropin.delegate(record, original, "predict options", *args, **kwargs)
        inputs, prediction_length = request
        values = bolt_values(
            torch, inputs, dropin.as_array, ctx_limit, ragged_rows=ragged_rows
        )
        if values is None:
            return dropin.delegate(
                record, original, "context type, shape or length", *args, **kwargs
            )
        reason = _bolt_refusal(packed, model, settings)
        if reason:
            return dropin.delegate(record, original, reason, *args, **kwargs)
        fn = bolt_forecast if ragged_rows else native.forecast_chronos_bolt
        call_args = (native, values, prediction_length) if ragged_rows else (values,)
        call_kw = {} if ragged_rows else {"prediction_length": prediction_length}
        forecast = dropin.run_accelerated(record, "ts_forecaster predict", fn, *call_args, **call_kw)
        return torch.from_numpy(forecast)

    return predict


def make_forecaster_setup(
    dropin: Any,
    native_cls: Any,
    family: str,
    cache_dir: str | pathlib.Path | None,
    *,
    mask_arg: str,
    pad_ragged: bool = False,
    ragged_rows: bool = False,
    require_cap: Callable[[str], None] | None = None,
    load_options_fn: Callable[..., Any] | None = None,
    packed_model_fn: Callable[[], Any] | None = None,
) -> Any:
    def setup(
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        if require_cap is not None:
            require_cap(family)
        (load_options_fn or dropin.load_options)(args, options, *dropin.HF_LOAD_OPTIONS)
        if family == "patchtst":
            return _patchtst.attach(
                dropin, model, ref, options, record, native_cls.from_pretrained, cache_dir, mask_arg
            )
        native = native_cls.from_pretrained(
            dropin.pretrained_reference(ref, model, options), cache_dir=cache_dir
        )
        if native.model_family != family:
            raise ValueError(f"expected a {family} checkpoint")
        return native, {
            "predict": make_bolt_predict(
                dropin, model, native, record,
                pad_ragged=pad_ragged,
                ragged_rows=ragged_rows,
                packed_model_cls=packed_model_fn() if packed_model_fn else None,
            )
        }

    return setup


def install_ts_forecaster(
    patches: Any,
    setup_factory: Callable[[str, str | pathlib.Path | None], Any],
    *,
    cache_dir: str | pathlib.Path | None = None,
) -> bool:
    return bool(
        patches.install(
            (
                "chronos",
                "ChronosBoltPipeline",
                "from_pretrained",
                patches.loader(setup_factory("chronos_bolt", cache_dir)),
            ),
            (
                "transformers",
                "PatchTSTForPrediction",
                "from_pretrained",
                patches.loader(setup_factory("patchtst", cache_dir)),
            ),
            cache_dir=cache_dir,
        )
    )
