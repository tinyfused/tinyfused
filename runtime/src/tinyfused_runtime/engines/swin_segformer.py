# SPDX-License-Identifier: MIT
"""Shared ctypes bindings, shape inference, and runners for Swin Transformer & SegFormer."""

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

_COMMON_ABI = CTypesABI(
    "tf",
    {
        "swin_segformer_create": (["s", "s"], "v"),
        "swin_segformer_destroy": (["v"], None),
        "swin_segformer_last_error": ([], "s"),
        "swin_forward_f32": (["v", "f*", "i", "i", "i", "f*", "d*"], "i"),
        "segformer_forward_f32": (["v", "f*", "i", "i", "i", "f*", "i*", "i*", "d*"], "i"),
    },
)

_CUDA_OPT_ABI = CTypesABI(
    "tf",
    required={},
    optional={
        "swin_forward_nchw_ptr": (
            ["v", "u64", "z", "i", "i", "i", "i", "u64", "z", "i", "u64", "i*", "i*", "d*"],
            "i",
        ),
        "segformer_forward_nchw_ptr": (
            ["v", "u64", "z", "i", "i", "i", "i", "u64", "z", "i", "u64", "i*", "i*", "d*"],
            "i",
        ),
    },
)

_METAL_EXTRA_ABI = CTypesABI(
    "tf",
    {
        "segformer_has_room": (["v", "i", "i", "i", "i"], "i"),
        "segment_classes": (["v", "i64", "i64", "i64", "i64", "i64", "v", "v"], "i"),
        "segment_masks": (["v", "v", "v", "i64", "i64"], None),
    },
)

_METAL_OPT_ABI = CTypesABI(
    "tf",
    required={},
    optional={
        "swin_forward_nchw": (["v", "v", "i", "i", "i", "i", "v", "i", "i*", "i*", "d*"], "i"),
        "segformer_forward_nchw": (
            ["v", "v", "i", "i", "i", "i", "v", "i", "i*", "i*", "d*"],
            "i",
        ),
    },
)


def bind_swin_segformer_lib(lib: ctypes.CDLL, *, cuda: bool) -> ctypes.CDLL:
    """Bind ctypes signatures for ``libtf_swin_segformer_{cuda,metal}``."""
    _COMMON_ABI.bind(lib)
    if cuda:
        _CUDA_OPT_ABI.bind(lib)
    else:
        _METAL_EXTRA_ABI.bind(lib)
        _METAL_OPT_ABI.bind(lib)
    return lib


def init_swin_segformer_state(eng: Any, tfw_path: str | pathlib.Path, *, cuda: bool) -> None:
    """Initialize common metadata and ctypes scratch buffers on a Swin/SegFormer engine."""
    eng.tfw_path = pathlib.Path(tfw_path)
    eng._meta = json.loads(pathlib.Path(f"{eng.tfw_path}.json").read_text(encoding="utf-8"))
    eng.config = eng._meta["config"]
    eng.mode = int(eng.config.get("mode", 0))
    eng.num_classes = int(eng.config["num_classes"])
    eng.is_classifier = bool(eng.config.get("is_classifier", 1))
    eng._tempdir = None
    eng._swin_shape_cache = {}
    eng._ot = ctypes.c_int(0)
    eng._od = ctypes.c_int(0)
    eng._ms = ctypes.c_double(0.0)
    eng._ot_ref = ctypes.byref(eng._ot)
    eng._od_ref = ctypes.byref(eng._od)
    eng._ms_ref = ctypes.byref(eng._ms)
    suffix = "_ptr" if cuda else ""
    eng._fn_swin_nchw = getattr(eng._lib, f"tf_swin_forward_nchw{suffix}", None)
    eng._fn_seg_nchw = getattr(eng._lib, f"tf_segformer_forward_nchw{suffix}", None)
    eng._torch = None
    if cuda:
        eng._raw_stream = None
    eng.last_ms = 0.0


def check_swin_segformer_handle(eng: Any) -> None:
    if not eng._handle:
        err = decode_last_error(eng._lib, "tf_swin_segformer_last_error", "unknown")
        raise RuntimeError(f"tf_swin_segformer_create failed: {err}")


def close_swin_segformer_engine(eng: Any) -> None:
    if getattr(eng, "_handle", None):
        eng._lib.tf_swin_segformer_destroy(eng._handle)
        eng._handle = None
    td = getattr(eng, "_tempdir", None)
    if td is not None:
        eng._tempdir = None
        td.cleanup()


def swin_segformer_from_model(
    cls: type[Any],
    model: Any,
    *,
    pack_version: Any,
    pack_fn: Callable[[Any, pathlib.Path], Any],
    cache_dir: str | pathlib.Path | None = None,
    lib_path: str | pathlib.Path | None = None,
) -> Any:
    """Pack a live HF Swin or SegFormer model and instantiate ``cls``."""
    tempdir: tempfile.TemporaryDirectory[str] | None = None
    if cache_dir is not None:
        cdir = pathlib.Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        key_src = (
            f"v{pack_version}:{type(model).__name__}:{id(model)}:"
            f"{getattr(model.config, 'model_type', '')}"
        )
        tfw_path = cdir / f"swin_seg_{hashlib.sha256(key_src.encode()).hexdigest()[:16]}.tfw"
    else:
        tempdir = tempfile.TemporaryDirectory(prefix="tf-swin-seg-")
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


def swin_out_shape(eng: Any, H: int, W: int) -> tuple[int, int]:
    """Compute Swin output ``(tokens, dim)`` with bounded cache."""
    cache: dict[tuple[int, int], tuple[int, int]] | None = getattr(
        eng, "_swin_shape_cache", None
    )
    if cache is not None and (cached := cache.get((H, W))) is not None:
        return cached
    ps = int(eng.config.get("patch_size", 4))
    sh, sw = H // ps, W // ps
    dim = int(eng.config["stages"][0]["dim"])
    for st in eng.config["stages"]:
        dim = int(st["dim"])
        if int(st.get("has_merge", 0)):
            sh = (sh + 1) >> 1
            sw = (sw + 1) >> 1
    res = (1, eng.num_classes) if eng.is_classifier else (sh * sw, dim)
    if cache is not None:
        if len(cache) >= 64:
            cache.clear()
        cache[(H, W)] = res
    return res


def _segformer_hw4(eng: Any, H: int, W: int) -> tuple[int, int]:
    s0 = eng.config["stages"][0]
    h4 = (H + 2 * int(s0["pp"]) - int(s0["pk"])) // int(s0["ps"]) + 1
    w4 = (W + 2 * int(s0["pp"]) - int(s0["pk"])) // int(s0["ps"]) + 1
    return h4, w4


def classify_swin_nhwc(eng: Any, img_nhwc: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(img_nhwc, dtype=np.float32)
    B, H, W, _ = arr.shape
    out = np.empty((B, eng.num_classes), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = eng._lib.tf_swin_forward_f32(
        eng._handle,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B,
        H,
        W,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"tf_swin_forward_f32 failed: {eng._lib.tf_swin_segformer_last_error()}")
    eng.last_ms = float(ms.value)
    return out


def segment_segformer_nhwc(
    eng: Any, img_nhwc: np.ndarray, *, slice_output: bool = False
) -> np.ndarray:
    arr = np.ascontiguousarray(img_nhwc, dtype=np.float32)
    B, H, W, _ = arr.shape
    h4, w4 = _segformer_hw4(eng, H, W)
    out = np.empty((B, h4, w4, eng.num_classes), dtype=np.float32)
    oh, ow = ctypes.c_int(0), ctypes.c_int(0)
    ms = ctypes.c_double(0.0)
    rc = eng._lib.tf_segformer_forward_f32(
        eng._handle,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B,
        H,
        W,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.byref(oh),
        ctypes.byref(ow),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(
            f"tf_segformer_forward_f32 failed: {eng._lib.tf_swin_segformer_last_error()}"
        )
    eng.last_ms = float(ms.value)
    return out[:, : oh.value, : ow.value, :] if slice_output else out


def _prep_cuda_nchw(eng: Any, pixel_values: Any, label: str) -> tuple[Any, Any, int, int, int, int]:
    torch = eng._torch
    if torch is None:
        import torch as _torch  # type: ignore[import-not-found]

        torch = _torch
        eng._torch = torch
        eng._raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if not isinstance(pixel_values, torch.Tensor) or not pixel_values.is_cuda:
        raise ValueError(f"forward_{label.lower()}_device requires a CUDA torch.Tensor")
    x = pixel_values if pixel_values.is_contiguous() else pixel_values.contiguous()
    dtype = x.dtype
    if x.ndim != 4 or dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Unsupported {label} input shape={tuple(x.shape)} dtype={dtype}")
    B, _C, H, W = x.shape
    return torch, x, (1 if dtype is torch.float16 else 0), B, H, W


def _run_cuda_nchw(
    eng: Any, fn: Any, fn_name: str, torch: Any, x: Any, is_f16: int, B: int, H: int, W: int, out_shape: tuple[int, ...]
) -> Any:
    elem_sz = 2 if is_f16 else 4
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    raw_stream = eng._raw_stream
    stream_handle = (
        int(raw_stream(x.device.index or 0))
        if raw_stream is not None
        else int(torch.cuda.current_stream(x.device).cuda_stream)
    )
    rc = fn(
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
        eng._ot_ref,
        eng._od_ref,
        eng._ms_ref,
    )
    if rc != 0:
        err = decode_last_error(eng._lib, "tf_swin_segformer_last_error", str(rc))
        raise RuntimeError(f"{fn_name} failed: {err}")
    eng.last_ms = float(eng._ms.value)
    return out


def forward_swin_cuda(eng: Any, pixel_values: Any) -> Any:
    torch, x, is_f16, B, H, W = _prep_cuda_nchw(eng, pixel_values, "Swin")
    out_tok, out_dim = eng._swin_out_shape(H, W)
    out_shape = (B, out_dim) if eng.is_classifier else (B, out_tok, out_dim)
    return _run_cuda_nchw(
        eng, eng._fn_swin_nchw, "tf_swin_forward_nchw_ptr", torch, x, is_f16, B, H, W, out_shape
    )


def forward_segformer_cuda(eng: Any, pixel_values: Any) -> Any:
    torch, x, is_f16, B, H, W = _prep_cuda_nchw(eng, pixel_values, "SegFormer")
    h4, w4 = _segformer_hw4(eng, H, W)
    return _run_cuda_nchw(
        eng,
        eng._fn_seg_nchw,
        "tf_segformer_forward_nchw_ptr",
        torch,
        x,
        is_f16,
        B,
        H,
        W,
        (B, eng.num_classes, h4, w4),
    )


def _prep_metal_nchw(eng: Any, pixel_values: Any) -> tuple[Any, int, Any, int, int, int]:
    torch = eng._torch
    if torch is None:
        import torch as _torch  # type: ignore[import-not-found]

        torch = _torch
        eng._torch = torch
    if not isinstance(pixel_values, torch.Tensor):
        raise TypeError("device forward requires a torch.Tensor")
    if pixel_values.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {tuple(pixel_values.shape)}")
    dtype = pixel_values.dtype
    if dtype is torch.float16:
        is_f16, np_dt = 1, np.float16
    elif dtype is torch.float32:
        is_f16, np_dt = 0, np.float32
    else:
        raise ValueError(f"Unsupported input dtype {dtype}")
    B, C, H, W = pixel_values.shape
    if C != int(eng.config.get("in_c", 3)):
        raise ValueError(f"Expected {eng.config.get('in_c', 3)} channels, got {C}")
    return torch, is_f16, np_dt, B, H, W


def _run_metal_nchw(
    eng: Any,
    fn: Any,
    fn_name: str,
    pixel_values: Any,
    out_shape: tuple[int, ...],
    torch: Any,
    is_f16: int,
    np_dt: Any,
    B: int,
    H: int,
    W: int,
) -> Any:
    x_cpu = pixel_values.detach().to(device="cpu").contiguous().numpy()
    out_np = np.empty(out_shape, dtype=np_dt)
    rc = fn(
        eng._handle,
        ctypes.c_void_p(x_cpu.ctypes.data),
        is_f16,
        B,
        H,
        W,
        ctypes.c_void_p(out_np.ctypes.data),
        is_f16,
        eng._ot_ref,
        eng._od_ref,
        eng._ms_ref,
    )
    if rc != 0:
        err = decode_last_error(eng._lib, "tf_swin_segformer_last_error", str(rc))
        raise RuntimeError(f"{fn_name} failed: {err}")
    eng.last_ms = float(eng._ms.value)
    return torch.as_tensor(out_np, dtype=pixel_values.dtype, device=pixel_values.device)


def forward_swin_metal(eng: Any, pixel_values: Any) -> Any:
    torch, is_f16, np_dt, B, H, W = _prep_metal_nchw(eng, pixel_values)
    out_tokens, out_dim = eng._swin_out_shape(H, W)
    out_shape = (B, out_dim) if eng.is_classifier else (B, out_tokens, out_dim)
    return _run_metal_nchw(
        eng,
        eng._fn_swin_nchw,
        "tf_swin_forward_nchw",
        pixel_values,
        out_shape,
        torch,
        is_f16,
        np_dt,
        B,
        H,
        W,
    )


def forward_segformer_metal(eng: Any, pixel_values: Any) -> Any:
    torch, is_f16, np_dt, B, H, W = _prep_metal_nchw(eng, pixel_values)
    h4, w4 = _segformer_hw4(eng, H, W)
    return _run_metal_nchw(
        eng,
        eng._fn_seg_nchw,
        "tf_segformer_forward_nchw",
        pixel_values,
        (B, eng.num_classes, h4, w4),
        torch,
        is_f16,
        np_dt,
        B,
        H,
        W,
    )
