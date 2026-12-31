# SPDX-License-Identifier: MIT
"""Shared ctypes bindings, shape inference, and runners for Bare-CUDA & Bare-Metal CNN."""

from __future__ import annotations

import ctypes
import hashlib
import json
import pathlib
import tempfile
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import CTypesABI, decode_last_error

_CNN_COMMON_ABI = CTypesABI(
    "tf_cnn",
    {
        "create": (["s", "s"], "v"),
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "forward_f32": (["v", "f*", "i", "i", "i", "f*", "i*", "i*", "i*", "d*"], "i"),
    },
)

_CNN_CUDA_OPT_ABI = CTypesABI(
    "tf_cnn",
    required={},
    optional={
        "forward_f32_ptr": (
            ["v", "u64", "z", "i", "i", "i", "u64", "z", "u64", "i*", "i*", "i*", "d*"],
            "i",
        ),
        "forward_nchw_ptr": (
            ["v", "u64", "z", "i", "i", "i", "i", "u64", "z", "i", "u64", "i*", "i*", "i*", "d*"],
            "i",
        ),
    },
)

_CNN_METAL_OPT_ABI = CTypesABI(
    "tf_cnn",
    required={},
    optional={
        "forward_nchw": (["v", "v", "i", "i", "i", "i", "v", "i", "i*", "i*", "i*", "d*"], "i"),
    },
)


def bind_cnn_lib(lib: ctypes.CDLL, *, cuda: bool) -> ctypes.CDLL:
    """Bind ctypes signatures for ``libtf_cnn_{cuda,metal}``."""
    _CNN_COMMON_ABI.bind(lib)
    (_CNN_CUDA_OPT_ABI if cuda else _CNN_METAL_OPT_ABI).bind(lib)
    return lib


def init_cnn_state(eng: Any, tfw_path: str | pathlib.Path, *, cuda: bool) -> None:
    """Initialize common metadata and ctypes scratch buffers on a CNN engine."""
    eng.tfw_path = pathlib.Path(tfw_path)
    eng._meta = json.loads(pathlib.Path(f"{eng.tfw_path}.json").read_text(encoding="utf-8"))
    eng.config = eng._meta["config"]
    eng.out_dim = int(eng.config["out_dim"])
    eng.out_is_spatial = bool(eng.config.get("out_is_spatial", 0))
    eng._tempdir = None
    eng._out_hwc_cache = {}
    eng._oh = ctypes.c_int(0)
    eng._ow = ctypes.c_int(0)
    eng._oc = ctypes.c_int(0)
    eng._ms = ctypes.c_double(0.0)
    eng._oh_ref = ctypes.byref(eng._oh)
    eng._ow_ref = ctypes.byref(eng._ow)
    eng._oc_ref = ctypes.byref(eng._oc)
    eng._ms_ref = ctypes.byref(eng._ms)
    sym = "tf_cnn_forward_nchw_ptr" if cuda else "tf_cnn_forward_nchw"
    eng._fn_nchw = getattr(eng._lib, sym, None)
    eng._torch = None
    if cuda:
        eng._raw_stream = None
    eng._in_c = int(eng.config.get("in_c", 3))
    eng.last_ms = 0.0


def check_cnn_handle(eng: Any) -> None:
    if not eng._handle:
        err = decode_last_error(eng._lib, "tf_cnn_last_error", "unknown")
        raise RuntimeError(f"tf_cnn_create failed: {err}")


def close_cnn_engine(eng: Any) -> None:
    if getattr(eng, "_handle", None):
        eng._lib.tf_cnn_destroy(eng._handle)
        eng._handle = None
    td = getattr(eng, "_tempdir", None)
    if td is not None:
        eng._tempdir = None
        td.cleanup()


def cnn_from_model(
    cls: type[Any],
    model: Any,
    *,
    pack_version: str,
    pack_fn: Callable[[Any, pathlib.Path], Any],
    cache_dir: str | pathlib.Path | None = None,
    lib_path: str | pathlib.Path | None = None,
    include_timm_arch: bool = False,
) -> Any:
    """Pack a live HF/timm CNN model and instantiate ``cls``."""
    tempdir: tempfile.TemporaryDirectory[str] | None = None
    if cache_dir is not None:
        cdir = pathlib.Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cfg_obj = getattr(model, "config", None)
        if cfg_obj is not None:
            mtype = getattr(cfg_obj, "model_type", "")
        elif include_timm_arch:
            mtype = getattr(model, "default_cfg", {}).get("architecture", "")
        else:
            mtype = ""
        key_src = f"{pack_version}:{type(model).__name__}:{id(model)}:{mtype}"
        tfw_path = cdir / f"cnn_{hashlib.sha256(key_src.encode()).hexdigest()[:16]}.tfw"
    else:
        tempdir = tempfile.TemporaryDirectory(prefix="tf-cnn-")
        tfw_path = pathlib.Path(tempdir.name) / "model.tfw"
    try:
        pack_fn(model, tfw_path)
        eng = cls(tfw_path, lib_path=lib_path)
        eng._tempdir = tempdir
        return eng
    except Exception:
        if tempdir is not None:
            tempdir.cleanup()
        raise


def _conv_out_hwc(op: dict[str, Any], h0: int, w0: int, c0: int) -> tuple[int, int, int]:
    sh, sw = int(op.get("sh", 1)), int(op.get("sw", 1))
    if int(op.get("same_pad", 0)):
        return ((h0 + sh - 1) // sh, (w0 + sw - 1) // sw, int(op.get("c_out", c0)))
    eh = (int(op.get("kh", 1)) - 1) * int(op.get("dh", 1)) + 1
    ew = (int(op.get("kw", 1)) - 1) * int(op.get("dw", 1)) + 1
    ho = (h0 + 2 * int(op.get("ph", 0)) - eh) // sh + 1
    wo = (w0 + 2 * int(op.get("pw", 0)) - ew) // sw + 1
    return (ho, wo, int(op.get("c_out", c0)))


def _dw_pool_out_hwc(
    op: dict[str, Any], t: int, h0: int, w0: int, c0: int
) -> tuple[int, int, int]:
    sh, sw = int(op.get("sh", 1)), int(op.get("sw", 1))
    if t == 1 and int(op.get("same_pad", 0)):
        return ((h0 + sh - 1) // sh, (w0 + sw - 1) // sw, c0)
    ho = (h0 + 2 * int(op.get("ph", 0)) - int(op.get("kh", 1))) // sh + 1
    wo = (w0 + 2 * int(op.get("pw", 0)) - int(op.get("kw", 1))) // sw + 1
    return (ho, wo, c0)


def _step_op_hwc(
    op: dict[str, Any], shapes: list[tuple[int, int, int]]
) -> tuple[int, int, int]:
    h0, w0, c0 = shapes[int(op.get("in0", 0))]
    t = int(op.get("type", 0))
    if t == 0:
        return _conv_out_hwc(op, h0, w0, c0)
    if t in (1, 2):
        return _dw_pool_out_hwc(op, t, h0, w0, c0)
    if t == 3:
        return (1, 1, c0)
    if t == 7:
        return (h0 * int(op.get("sh", 2)), w0 * int(op.get("sw", 2)), c0)
    if t == 8:
        return (h0, w0, c0 + shapes[int(op.get("in1", 0))][2])
    if t == 9:
        return (1, 1, int(op.get("c_out", c0)))
    if t == 11:
        return (h0, w0, int(op.get("c_out", c0)))
    return (h0, w0, c0)


def infer_cnn_out_hwc(eng: Any, H: int, W: int) -> tuple[int, int, int]:
    """Compute exact output ``(Ho, Wo, Co)`` from the packed CNN op graph."""
    cache: dict[tuple[int, int], tuple[int, int, int]] | None = getattr(
        eng, "_out_hwc_cache", None
    )
    if cache is not None and (cached := cache.get((H, W))) is not None:
        return cached
    num_slots = int(eng.config.get("num_slots", 1))
    shapes: list[tuple[int, int, int]] = [(0, 0, 0)] * max(num_slots, 1)
    shapes[0] = (H, W, int(eng.config.get("in_c", 3)))
    for op in eng.config.get("ops", []):
        shapes[int(op.get("out", 0))] = _step_op_hwc(op, shapes)
    out_hwc = shapes[int(eng.config.get("out_slot", 0))]
    if cache is not None:
        if len(cache) >= 64:
            cache.clear()
        cache[(H, W)] = out_hwc
    return out_hwc


def cnn_forward_nhwc(
    eng: Any, x_nhwc: np.ndarray, out_hw: tuple[int, int] | None = None
) -> np.ndarray:
    """Run NHWC FP32 forward through ``tf_cnn_forward_f32``."""
    arr = np.ascontiguousarray(x_nhwc, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None, :, :, :]
    B, H, W, _ = arr.shape
    inf_h, inf_w, inf_c = eng._infer_out_hwc(H, W)
    if eng.out_is_spatial:
        oh_est = max(inf_h, out_hw[0]) if out_hw is not None else inf_h
        ow_est = max(inf_w, out_hw[1]) if out_hw is not None else inf_w
        oc_est = max(inf_c, eng.out_dim)
    else:
        oh_est, ow_est, oc_est = 1, 1, max(inf_c, eng.out_dim)
    out = np.empty((B, oh_est * ow_est * oc_est), dtype=np.float32)
    oh, ow, oc = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    ms = ctypes.c_double(0.0)
    rc = eng._lib.tf_cnn_forward_f32(
        eng._handle,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B,
        H,
        W,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(oh),
        ctypes.byref(ow),
        ctypes.byref(oc),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = decode_last_error(eng._lib, "tf_cnn_last_error", str(rc))
        raise RuntimeError(f"tf_cnn_forward_f32 failed: {err}")
    eng.last_ms = float(ms.value)
    if eng.out_is_spatial:
        return out.reshape(B, oh.value, ow.value, oc.value)
    return out.reshape(B, oc.value)


def cnn_forward_nhwc_ptr(
    eng: Any,
    in_ptr: int,
    in_bytes: int,
    B: int,
    H: int,
    W: int,
    out_ptr: int,
    out_bytes: int,
    stream_handle: int = 0,
) -> tuple[int, int, int]:
    """Zero-copy GPU-to-GPU forward on CUDA device pointers (NHWC FP32)."""
    oh, ow, oc = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    ms = ctypes.c_double(0.0)
    rc = eng._lib.tf_cnn_forward_f32_ptr(
        eng._handle,
        ctypes.c_uint64(in_ptr),
        ctypes.c_size_t(in_bytes),
        B,
        H,
        W,
        ctypes.c_uint64(out_ptr),
        ctypes.c_size_t(out_bytes),
        ctypes.c_uint64(stream_handle),
        ctypes.byref(oh),
        ctypes.byref(ow),
        ctypes.byref(oc),
        ctypes.byref(ms),
    )
    if rc != 0:
        err = decode_last_error(eng._lib, "tf_cnn_last_error", str(rc))
        raise RuntimeError(f"tf_cnn_forward_f32_ptr failed: {err}")
    eng.last_ms = float(ms.value)
    return (oh.value, ow.value, oc.value)


def _load_cnn_torch(eng: Any, *, require_cuda: bool) -> Any:
    torch = eng._torch
    if torch is None:
        import torch as _torch  # type: ignore[import-not-found]

        torch = _torch
        eng._torch = torch
        if require_cuda:
            eng._raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    return torch


def _validate_cnn_tensor(torch: Any, pixel_values: Any, *, require_cuda: bool) -> Any:
    if require_cuda:
        if not isinstance(pixel_values, torch.Tensor) or not pixel_values.is_cuda:
            raise ValueError("forward_nchw_device requires a CUDA torch.Tensor")
    elif not isinstance(pixel_values, torch.Tensor):
        raise TypeError("forward_nchw_device requires a torch.Tensor")
    if pixel_values.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {tuple(pixel_values.shape)}")
    dtype = pixel_values.dtype
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Unsupported input dtype {dtype}")
    return dtype


def _prep_cnn_nchw(
    eng: Any, pixel_values: Any, *, require_cuda: bool
) -> tuple[Any, Any, int, int, int, int, tuple[int, ...]]:
    torch = _load_cnn_torch(eng, require_cuda=require_cuda)
    dtype = _validate_cnn_tensor(torch, pixel_values, require_cuda=require_cuda)
    B, C, H, W = pixel_values.shape
    if C != eng._in_c:
        raise ValueError(f"Expected {eng._in_c} channels, got {C}")
    inf_h, inf_w, inf_c = eng._infer_out_hwc(H, W)
    if min(inf_h, inf_w, inf_c) <= 0:
        raise ValueError(f"Invalid inferred output shape ({inf_h}, {inf_w}, {inf_c}) for {(H, W)}")
    out_shape = (
        (B, inf_c, inf_h, inf_w) if eng.out_is_spatial else (B, max(inf_c, eng.out_dim))
    )
    return torch, dtype, (1 if dtype is torch.float16 else 0), B, H, W, out_shape


def cnn_forward_nchw_cuda(eng: Any, pixel_values: Any) -> Any:
    """Zero-copy GPU-to-GPU NCHW forward on a CUDA FP16/FP32 tensor."""
    torch, dtype, is_f16, B, H, W, out_shape = _prep_cnn_nchw(
        eng, pixel_values, require_cuda=True
    )
    x = pixel_values if pixel_values.is_contiguous() else pixel_values.contiguous()
    elem_sz = 2 if is_f16 else 4
    out = torch.empty(out_shape, dtype=dtype, device=x.device)
    raw_stream = eng._raw_stream
    stream_handle = (
        int(raw_stream(x.device.index or 0))
        if raw_stream is not None
        else int(torch.cuda.current_stream(x.device).cuda_stream)
    )
    rc = eng._fn_nchw(
        eng._handle,
        x.data_ptr(),
        x.numel() * elem_sz,
        is_f16,
        B,
        H,
        W,
        out.data_ptr(),
        out.numel() * elem_sz,
        is_f16,
        stream_handle,
        eng._oh_ref,
        eng._ow_ref,
        eng._oc_ref,
        eng._ms_ref,
    )
    if rc != 0:
        err = decode_last_error(eng._lib, "tf_cnn_last_error", str(rc))
        raise RuntimeError(f"tf_cnn_forward_nchw_ptr failed: {err}")
    eng.last_ms = float(eng._ms.value)
    return out


def cnn_forward_nchw_metal(eng: Any, pixel_values: Any) -> Any:
    """Run NCHW FP16/FP32 forward on an Apple Silicon MPS tensor via Bare-Metal CNN."""
    torch, dtype, is_f16, B, H, W, out_shape = _prep_cnn_nchw(
        eng, pixel_values, require_cuda=False
    )
    x_cpu = pixel_values.detach().to(device="cpu").contiguous().numpy()
    out_np = np.empty(out_shape, dtype=(np.float16 if is_f16 else np.float32))
    rc = eng._fn_nchw(
        eng._handle,
        ctypes.c_void_p(x_cpu.ctypes.data),
        is_f16,
        B,
        H,
        W,
        ctypes.c_void_p(out_np.ctypes.data),
        is_f16,
        eng._oh_ref,
        eng._ow_ref,
        eng._oc_ref,
        eng._ms_ref,
    )
    if rc != 0:
        err = decode_last_error(eng._lib, "tf_cnn_last_error", str(rc))
        raise RuntimeError(f"tf_cnn_forward_nchw failed: {err}")
    eng.last_ms = float(eng._ms.value)
    return torch.as_tensor(out_np, dtype=dtype, device=pixel_values.device)
