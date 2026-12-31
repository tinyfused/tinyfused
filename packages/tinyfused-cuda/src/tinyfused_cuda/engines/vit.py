# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for tinyfused Bare-CUDA ViT Engine.

Supports CLIP, SigLIP (with MAP head), DINOv2 (with LayerScale + bicubic pos_embed),
Depth-Anything-V2 (NHWC DPT neck + depth head), ViT, DINOv3, ViTPose, and open_clip.
"""

from __future__ import annotations

import ctypes
import pathlib
import struct
import sys
import threading
import weakref
from collections.abc import Mapping
from contextlib import nullcontext
from functools import cache, partial, wraps
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _photo_plan
from tinyfused_runtime._torch_state import refused_context, runs_now
from tinyfused_runtime._vision import PackedModel, vision_mismatch
from tinyfused_runtime.engines import vit as _shared
from tinyfused_runtime.engines.vit import (
    HEAD_CLIP_PROJ,
    HEAD_DINOV2,
    HEAD_DPT_DEPTH,
    HEAD_SIGLIP_MAP,
    HEAD_TEXT_POOL,
    HEAD_VIT_CLS,
    HEAD_VITPOSE,
    TEXT_ALLOWED_OPTIONS as _TEXT_ALLOWED_OPTIONS,
    TEXT_MODEL_TYPES as _TEXT_MODEL_TYPES,
    VISION_ALLOWED_OPTIONS as _VISION_ALLOWED_OPTIONS,
    ViTEngineMixin,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _photo
from .._dropin import (
    HF_LOAD_OPTIONS,
    ModelPatches,
    accelerator_failed,
    as_array,
    config_flag,
    count_accelerated,
    delegate,
    inference_context,
    inference_dtype,
    load_options,
    model_device,
    model_dtype,
    pretrained_reference,
    require_cuda_vit_heads,
    return_model_output,
    run_accelerated,
    torch_module,
)
from .._suite import require_capability
from .text_enc import _mask_codes, _raw_cuda_stream

_SELF = sys.modules[__name__]
_BOUND_LIBS: set[ctypes.CDLL] = set()
# TfViTRun in tf_vit_engine.cpp and the bits of its flags.
_RUN = struct.Struct("=13Q8i")
_PIXELS_F16, _OUT_F16, _IDS_I64, _SCALE_F16, _NORMALIZE, _GRAPH = (1 << i for i in range(6))
_AHEAD_NUMEL = 1 << 20


def _bind_optional_cuda_symbols(lib: ctypes.CDLL) -> None:
    vp, ci, sz, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double)
    i32p, fp = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
    optional_sigs: tuple[tuple[str, list[Any], Any], ...] = (
        ("tf_vit_forward_device", [vp, sz, *[ci] * 5, sz, sz, sz, cd], ci),
        ("tf_vit_forward_device_ex", [vp, sz, *[ci] * 7, sz, sz, sz, cd], ci),
        ("tf_vit_forward_tokens_i32", [vp, i32p, i32p, *[ci] * 4, fp, fp, cd], ci),
        ("tf_vit_forward_tokens_device", [vp, sz, sz, *[ci] * 4, sz, sz, sz, cd], ci),
        ("tf_vit_forward_tokens_device_ex", [vp, sz, sz, *[ci] * 5, sz, sz, sz, cd], ci),
        ("tf_vit_run", [vp, vp, vp], ci),
        ("tf_vit_photos", [vp, vp, ci], ci),
    )
    for name, argtypes, restype in optional_sigs:
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype
    if getattr(lib, "tf_photos_run", None) is not None:
        lib.tf_photo_create.argtypes = []
        lib.tf_photo_create.restype = vp
        lib.tf_photos_run.argtypes = [vp, vp, ci]
        lib.tf_photos_run.restype = ci
        lib.tf_photo_classes.argtypes = [vp, vp]
        lib.tf_photo_classes.restype = ci
        lib.tf_photo_masks.argtypes = [vp, vp, ci]
        lib.tf_photo_masks.restype = ci
        lib.tf_photo_destroy.argtypes = [vp]
        lib.tf_photo_destroy.restype = None


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    lib = load_library("vit", pathlib.Path(lib_path) if lib_path is not None else None)
    if lib not in _BOUND_LIBS:
        _shared.bind_common_vit_lib(lib)
        lib.tf_vit_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.tf_vit_create.restype = ctypes.c_void_p
        lib.tf_vit_get_vram_mb.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        lib.tf_vit_get_vram_mb.restype = ctypes.c_int
        _bind_optional_cuda_symbols(lib)
        _BOUND_LIBS.add(lib)
    return lib


@cache
def halves_to_lists() -> _photo_plan.HalvesToLists:
    return _photo_plan.HalvesToLists(_load_lib(), "tf_photo_list", "tf_photo_write_lists")


def halves_to_list(values: np.ndarray) -> Any:
    """``values.tolist()`` of a contiguous FP16 array with at least one dimension."""
    return halves_to_lists()(values)


class Photos(NativeCalls):
    """Resizes and normalizes images for a model whose own engine cannot do that."""

    _clip: Any = None
    has_photo = True

    def __init__(self) -> None:
        self._handle: Any = None
        self._lib = _load_lib()
        if getattr(self._lib, "tf_photos_run", None) is None:
            raise RuntimeError("this build of the vit engine has no tf_photos_run")
        self._handle = self._lib.tf_photo_create()
        if not self._handle:
            err = self._lib.tf_vit_last_error()
            raise RuntimeError(f"tf_photo_create failed: {err.decode() if err else 'unknown'}")

    def _check_photo_rc(self, rc: int, name: str) -> None:
        if rc:
            err = self._lib.tf_vit_last_error()
            raise ValueError(f"{name} failed: {err.decode() if err else 'unknown'}")

    @native_call
    def photo(self, calls: bytes) -> bool:
        """Like ``BareCudaViT.photo``."""
        rc = self._lib.tf_photos_run(self._handle, calls, _photo_plan.count(calls))
        if rc < 0:
            self._check_photo_rc(rc, "tf_photos_run")
        return bool(rc == 0)

    @native_call
    def classes(self, call: bytes) -> None:
        """The class of every pixel from the scores of a segmentation model."""
        self._check_photo_rc(self._lib.tf_photo_classes(self._handle, call), "tf_photo_classes")

    @native_call
    def masks(self, calls: bytes, count: int) -> None:
        """Masks of 0 and 255 from the class of every pixel, in host memory."""
        self._check_photo_rc(self._lib.tf_photo_masks(self._handle, calls, count), "tf_photo_masks")

    @native_close
    def close(self) -> None:
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self._lib.tf_photo_destroy(handle)

    def __del__(self) -> None:
        self.close()


def _alloc_device_outputs(
    torch: Any,
    device: Any,
    stream: Any | None,
    primary_shape: tuple[int, ...],
    tokens_shape: tuple[int, ...] | None,
    dtype: Any,
    *,
    check_stream_device: bool,
) -> tuple[Any, Any, Any | None]:
    if stream is None:
        cur_stream, ctx = torch.cuda.current_stream(device), nullcontext()
    else:
        if check_stream_device and stream.device != device:
            raise ValueError("stream must belong to the input tensor's device")
        cur_stream, ctx = stream, torch.cuda.stream(stream)
    with ctx:
        primary = torch.empty(primary_shape, device=device, dtype=dtype)
        tokens = (
            torch.empty(tokens_shape, device=device, dtype=dtype)
            if tokens_shape is not None
            else None
        )
    return cur_stream, primary, tokens


def _coerce_device_pool_indices(
    torch: Any, x: Any, pool_indices: Any | None, has_ex: bool
) -> Any | None:
    if pool_indices is None:
        return None
    B = x.shape[0]
    if (
        has_ex
        and isinstance(pool_indices, torch.Tensor)
        and pool_indices.device == x.device
        and pool_indices.dtype in (torch.int32, torch.int64)
    ):
        return pool_indices.contiguous().view(B)
    return pool_indices.to(device=x.device, dtype=torch.int32).contiguous().view(B)


def _prepare_device_tokens(
    torch: Any, input_ids: Any, pool_indices: Any | None, has_ex: bool
) -> tuple[Any, Any | None]:
    x = input_ids
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dtype in (torch.int32, torch.int64)
        and x.ndim == 2
    ):
        raise ValueError("input_ids must be a CUDA int32/int64 [B, S] tensor")
    if not has_ex and x.dtype == torch.int64:
        x = x.to(dtype=torch.int32)
    x = x.contiguous()
    return x, _coerce_device_pool_indices(torch, x, pool_indices, has_ex)


def _call_device_vision(
    handle: Any, forward: Any, forward_ex: Any, x: Any, B: int, H: int, W: int,
    *, l2_normalize: bool, cg: bool, in_f16: bool, out_f16: bool,
    primary: Any, tokens: Any | None, stream_handle: int, ms: ctypes.c_double,
) -> int:
    tok_ptr = tokens.data_ptr() if tokens is not None else 0
    if forward_ex is not None and (in_f16 or out_f16 or forward is None):
        return int(forward_ex(
            handle, x.data_ptr(), B, H, W, int(l2_normalize), int(cg),
            int(in_f16), int(out_f16), primary.data_ptr(), tok_ptr,
            stream_handle, ctypes.byref(ms),
        ))
    if forward is None:
        raise RuntimeError("tf_vit_encode_image_cuda is unavailable in loaded library")
    return int(forward(
        handle, x.data_ptr(), B, H, W, int(l2_normalize), int(cg),
        primary.data_ptr(), tok_ptr, stream_handle, ctypes.byref(ms),
    ))


def _call_device_tokens(
    handle: Any, forward: Any, forward_ex: Any, x: Any, pidx: Any | None,
    B: int, S: int, *, l2_normalize: bool, cg: bool, flags: int,
    primary: Any, tokens: Any | None, stream_handle: int, ms: ctypes.c_double,
) -> int:
    pidx_ptr = pidx.data_ptr() if pidx is not None else 0
    tok_ptr = tokens.data_ptr() if tokens is not None else 0
    if forward_ex is not None and (flags != 0 or forward is None):
        return int(forward_ex(
            handle, x.data_ptr(), pidx_ptr, B, S, int(l2_normalize), int(cg),
            flags, primary.data_ptr(), tok_ptr, stream_handle, ctypes.byref(ms),
        ))
    if forward is None:
        raise RuntimeError("tf_vit_encode_image_cuda is unavailable in loaded library")
    return int(forward(
        handle, x.data_ptr(), pidx_ptr, B, S, int(l2_normalize), int(cg),
        primary.data_ptr(), tok_ptr, stream_handle, ctypes.byref(ms),
    ))


class BareCudaViT(ViTEngineMixin, NativeCalls):
    """Unified zero-PyTorch Bare-CUDA Vision Transformer Engine (NVRTC + cuBLASLt + CUDA Graphs)."""

    input_dtype: Any = None
    _run_fn: Any = None
    _clip: _Clip | None = None
    _companion: BareCudaViT | None = None

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        use_cuda_graph: bool = True,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.use_cuda_graph = bool(use_cuda_graph)
        self._meta = _shared.read_vit_meta(self.tfw_path)
        self.config = self._meta["config"]
        for key in ("hidden_dim", "mlp_dim"):
            if int(self.config.get(key, 0)) % 4:
                raise ValueError(f"ViT {key}={self.config[key]} is not a multiple of 4")
        self._lib = _load_lib(lib_path)
        self.arch = self._meta["arch"]
        self.model_id = self._meta["model_id"]

        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_vit_create(None, str(self.tfw_path).encode())
        self._populate_vit_info()
        self._run_fn = getattr(self._lib, "tf_vit_run", None)

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | pathlib.Path,
        cache_dir: str | pathlib.Path | None = None,
        use_cuda_graph: bool = True,
        lib_path: str | pathlib.Path | None = None,
        tower: str = "vision",
    ) -> BareCudaViT:
        from tinyfused_cuda.packers.vit import pack_vit_weights

        out_path = _shared.build_tfw_cache_path(
            model_id_or_dir, cache_dir, default_cache_dir, tower=tower
        )
        tfw_path = pack_vit_weights(model_id_or_dir, out_path, tower=tower)
        return cls(tfw_path, use_cuda_graph=use_cuda_graph, lib_path=lib_path)

    @native_call
    def vram_used_mb(self) -> float:
        v = ctypes.c_double(0.0)
        self._lib.tf_vit_get_vram_mb(self._handle, ctypes.byref(v))
        return float(v.value)

    @native_close
    def close(self) -> None:
        self._clip = None
        self._close_vit_handles()

    def __del__(self) -> None:
        self.close()

    def _cg_flag(self, use_cuda_graph: bool | None) -> bool:
        return self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)

    @native_call
    def forward_pixel_values(
        self,
        pixel_values: np.ndarray,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run on exact HF NCHW float32 `pixel_values` of shape [B, 3, H, W]."""
        return self._forward_pixel_values_host(
            pixel_values,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=int(self._cg_flag(use_cuda_graph)),
        )

    @property
    def has_device_forward(self) -> bool:
        return getattr(self._lib, "tf_vit_forward_device", None) is not None

    @property
    def has_device_forward_ex(self) -> bool:
        return getattr(self._lib, "tf_vit_forward_device_ex", None) is not None

    @property
    def supports_f16_pixel_input(self) -> bool:
        return self.has_device_forward_ex and not self.is_text

    @property
    def has_tokens_device_forward(self) -> bool:
        return getattr(self._lib, "tf_vit_forward_tokens_device", None) is not None

    @property
    def primary_dim(self) -> int:
        return self.proj_dim

    def _validate_device_pixels(self, torch: Any, x: Any) -> bool:
        if not isinstance(x, torch.Tensor) or not x.is_cuda or not x.is_contiguous():
            raise ValueError("pixel_values must be a contiguous CUDA float32 [B, 3, H, W] tensor")
        in_f16 = x.dtype == torch.float16 and self.supports_f16_pixel_input
        if not (in_f16 or x.dtype == torch.float32) or x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("pixel_values must be a contiguous CUDA float32 [B, 3, H, W] tensor")
        return bool(in_f16)

    @native_call
    def forward_device(
        self,
        pixel_values: Any,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        use_cuda_graph: bool | None = None,
        stream: Any | None = None,
        out_dtype: Any | None = None,
    ) -> Any:
        """Run on a contiguous CUDA float32/float16 [B, 3, H, W] tensor on ``stream``."""
        torch = torch_module()
        forward_ex = getattr(self._lib, "tf_vit_forward_device_ex", None)
        forward = getattr(self._lib, "tf_vit_forward_device", None)
        if forward is None and forward_ex is None:
            raise RuntimeError("The vit library does not support device forward")
        in_f16 = self._validate_device_pixels(torch, pixel_values)
        B, _, H, W = pixel_values.shape
        cg = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
        out_f16 = bool(forward_ex is not None and out_dtype == torch.float16)
        tokens_shape = (
            (B, self._tokens(H, W), self.hidden_dim)
            if return_tokens and self.head_type != HEAD_DPT_DEPTH
            else None
        )
        cur_stream, primary, tokens = _alloc_device_outputs(
            torch, pixel_values.device, stream, self._primary_shape(B, H, W),
            tokens_shape, torch.float16 if out_f16 else torch.float32,
            check_stream_device=True,
        )
        ms = ctypes.c_double(0.0)
        rc = _call_device_vision(
            self._handle, forward, forward_ex, pixel_values, B, H, W,
            l2_normalize=l2_normalize, cg=cg, in_f16=in_f16, out_f16=out_f16,
            primary=primary, tokens=tokens, stream_handle=cur_stream.cuda_stream, ms=ms,
        )
        self._check_vit_rc(rc, "tf_vit_forward_device", ms)
        return (primary, tokens) if return_tokens else primary

    @native_call
    def forward_input_ids(
        self,
        input_ids: np.ndarray,
        pool_indices: np.ndarray | None = None,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run a CLIP/SigLIP text tower on int32 token IDs of shape [B, S]."""
        return self._forward_input_ids_host(
            input_ids,
            pool_indices,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=int(self._cg_flag(use_cuda_graph)),
        )

    @staticmethod
    def _token_device_flags(torch: Any, x: Any, pidx: Any | None, out_f16: bool) -> int:
        return (
            int(out_f16)
            | (2 if x.dtype == torch.int64 else 0)
            | (4 if pidx is not None and pidx.dtype == torch.int64 else 0)
        )

    @native_call
    def forward_tokens_device(
        self,
        input_ids: Any,
        pool_indices: Any | None = None,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        use_cuda_graph: bool | None = None,
        stream: Any | None = None,
        out_dtype: Any | None = None,
    ) -> Any:
        """Run a CLIP/SigLIP text tower directly on CUDA int32/int64 [B, S] tensors."""
        torch = torch_module()
        forward_ex = getattr(self._lib, "tf_vit_forward_tokens_device_ex", None)
        forward = getattr(self._lib, "tf_vit_forward_tokens_device", None)
        if forward is None and forward_ex is None:
            raise RuntimeError("The vit library does not support device token forward")
        x, pidx = _prepare_device_tokens(torch, input_ids, pool_indices, forward_ex is not None)
        B, S = x.shape
        out_f16 = bool(forward_ex is not None and out_dtype == torch.float16)
        flags = self._token_device_flags(torch, x, pidx, out_f16)
        cur_stream, primary, tokens = _alloc_device_outputs(
            torch, x.device, stream, (B, self.proj_dim),
            (B, S, self.hidden_dim) if return_tokens else None,
            torch.float16 if out_f16 else torch.float32,
            check_stream_device=False,
        )
        ms = ctypes.c_double(0.0)
        rc = _call_device_tokens(
            self._handle, forward, forward_ex, x, pidx, B, S,
            l2_normalize=l2_normalize, cg=self._cg_flag(use_cuda_graph), flags=flags,
            primary=primary, tokens=tokens, stream_handle=cur_stream.cuda_stream, ms=ms,
        )
        self._check_vit_rc(rc, "tf_vit_forward_tokens_device", ms)
        return (primary, tokens) if return_tokens else primary

    @property
    def has_photo(self) -> bool:
        return getattr(self._lib, "tf_vit_photos", None) is not None

    @native_call
    def photo(self, calls: bytes) -> bool:
        rc = self._lib.tf_vit_photos(self._handle, calls, _photo_plan.count(calls))
        if rc < 0:
            err = self._lib.tf_vit_last_error()
            raise ValueError(f"tf_vit_photos failed: {err.decode() if err else 'unknown'}")
        return bool(rc == 0)

    @native_call
    def _run(self, vision: BareCudaViT | None, text: BareCudaViT | None, *fields: int) -> bool:
        call = _RUN.pack(*fields, 0)
        handles = [None if tower is None else tower._handle for tower in (vision, text)]
        if any(tower is not None and not handle for tower, handle in zip((vision, text), handles, strict=True)):
            raise RuntimeError("BareCudaViT is closed")
        rc = self._run_fn(*handles, call)
        if rc < 0:
            err = self._lib.tf_vit_last_error()
            raise RuntimeError(f"tf_vit_run failed: {err.decode() if err else 'unknown'}")
        return bool(rc == 0)

    @native_call
    def forward_rgb_u8(
        self,
        rgb_u8: np.ndarray,
        target_size: tuple[int, int] | None = None,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run directly on raw uint8 RGB [B, H_in, W_in, 3] with fused GPU resize+normalize+patch."""
        return self._forward_rgb_u8_host(
            rgb_u8,
            target_size,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=int(self._cg_flag(use_cuda_graph)),
        )


__all__ = [
    "HEAD_CLIP_PROJ",
    "HEAD_DINOV2",
    "HEAD_DPT_DEPTH",
    "HEAD_SIGLIP_MAP",
    "HEAD_TEXT_POOL",
    "HEAD_VITPOSE",
    "HEAD_VIT_CLS",
    "BareCudaViT",
    "ViTEngine",
]

ViTEngine = BareCudaViT
_patches = ModelPatches("vit")
_modeling_outputs = _shared.modeling_outputs
_clip_mod = _shared.clip_mod
_vision_shape = _shared.vision_shape
_fixed_image_size = _shared.fixed_image_size
_as_output = _shared.as_output


def _vision_options(config: Any, options: Mapping[str, Any]) -> bool:
    return _shared.vision_options(config_flag, config, options)


def _text_options(config: Any, options: Mapping[str, Any]) -> bool:
    return _shared.text_options(config_flag, config, options)


def _call_vision_native(
    native: Any, pixels: Any, dtype: Any, *, return_tokens: bool = False
) -> Any:
    kw: dict[str, Any] = {"return_tokens": True} if return_tokens else {}
    if isinstance(pixels, np.ndarray):
        return native.forward_pixel_values(pixels, **kw)
    if getattr(native, "has_device_forward_ex", False) is True:
        kw["out_dtype"] = dtype
    return native.forward_device(pixels, **kw)


class _Ahead:
    """Starts a CUDA vision pass before the pipeline calls the model."""

    def __init__(self, refused: Any, packed: PackedModel, run: Any, record: dict[str, Any]) -> None:
        self.refused, self.packed, self.run, self.record = refused, packed, run, record
        self.open = False
        self.known: set[Any] = set()

    def allowed(self, model: Any, pixels: Any) -> bool:
        torch = torch_module()
        if (
            type(pixels) is not torch.Tensor
            or not inference_context(torch, model, pixels)
            or not self.packed.unchanged(model)
        ):
            return False
        form = pixels.shape, pixels.dtype, pixels.device
        if form not in self.known:
            if self.refused(model, pixels) is not None:
                return False
            if len(self.known) >= 64:
                self.known.clear()
            self.known.add(form)
        return True

    def start(self, model: Any, pixels: Any) -> None:
        if self.open or not self.allowed(model, pixels):
            return
        self.open = True
        try:
            result = self.run(pixels)
        except Exception as exc:
            accelerator_failed(self.record, exc, "vit forward")
        pixels._tinyfused_ahead = (self, torch_module().cuda.current_stream(pixels.device), result)

    def take(self, pixels: Any) -> Any:
        self.open = False
        kept = getattr(pixels, "__dict__", {}).pop("_tinyfused_ahead", None)
        if kept is None or kept[0] is not self or kept[1] != torch_module().cuda.current_stream(pixels.device):
            return None
        return kept[2]


def _vision_output(
    native: Any,
    pixels: Any,
    pixel_values: Any,
    dtype: Any,
    kind: str,
    feature_output: bool,
    return_dict: bool,
    model: Any = None,
    ready: Any = None,
) -> Any:
    return _shared.format_vision_output(
        torch_module(),
        _modeling_outputs(),
        lambda rt: _call_vision_native(native, pixels, dtype, return_tokens=rt),
        getattr(pixel_values, "device", None),
        dtype,
        kind,
        feature_output,
        return_dict,
        model,
        ready,
    )


def _has_neg_or_conj(tensor: Any) -> bool:
    return bool(
        (getattr(tensor, "is_neg", None) and tensor.is_neg())
        or (getattr(tensor, "is_conj", None) and tensor.is_conj())
    )


def _valid_clip_scale(torch: Any, scale: Any, device: Any) -> bool:
    param_cls = getattr(getattr(torch, "nn", None), "Parameter", None)
    return (
        type(scale) in (torch.Tensor, param_cls)
        and scale.layout is torch.strided
        and scale.device == device
        and scale.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and scale.numel() == 1
        and scale.is_contiguous()
        and not _has_neg_or_conj(scale)
    )


def _prep_clip_pixels(torch: Any, pixels: Any, have: Any, exact: bool) -> tuple[Any, int]:
    if pixels.dtype is not have and not exact:
        pixels = pixels.to(have)
    if pixels.dtype is torch.bfloat16:
        pixels = pixels.float()
    pixels = pixels.contiguous()
    return pixels, _PIXELS_F16 if pixels.dtype is torch.float16 else 0


class _Clip:
    """Runs the towers of one CLIP model in one native call, for Transformers and open_clip."""

    def __init__(
        self,
        model: Any,
        vision: BareCudaViT,
        text: BareCudaViT | None,
        record: dict[str, Any],
        parts: tuple[PackedModel, PackedModel | None],
        image_size: tuple[int, ...] | None,
        param: Any,
    ) -> None:
        self.torch = torch_module()
        try:
            self._model_ref: Any = weakref.ref(model)
        except TypeError:
            self._model_ref = lambda _m=model: _m
        self.vision, self.text = vision, text
        self.record, self.parts, self.image_size, self.param = record, parts, image_size, param
        self.codes = _mask_codes(self.torch)
        self.positions = int(text.config.get("max_pos", 0)) if text is not None else 0
        self.usable = (
            vision._run_fn is not None
            and param is not None
            and vision.head_type == HEAD_CLIP_PROJ
            and bool(vision.config.get("has_visual_proj", 1))
            and (text is None or (bool(text.config.get("is_causal", 0)) and vision.proj_dim == text.proj_dim))
        )
        self._owner_refs: tuple[Any, Any] = (self._model_ref, self._model_ref)
        self._ahead: tuple[Any, tuple[Any, ...]] | None = None
        self.kept_texts: tuple[list[str], Any, Any, Any] | None = None

    @property
    def model(self) -> Any:
        return self._model_ref()

    @property
    def owners(self) -> tuple[Any, Any]:
        return (
            self._owner_refs[0]() if self._owner_refs[0] is self._model_ref else self._owner_refs[0],
            self._owner_refs[1]() if self._owner_refs[1] is self._model_ref else self._owner_refs[1],
        )

    @owners.setter
    def owners(self, value: tuple[Any, Any]) -> None:
        model = self._model_ref()
        self._owner_refs = (
            self._model_ref if value[0] is model else value[0],
            self._model_ref if value[1] is model else value[1],
        )

    def _new_outputs(self, key: tuple[Any, ...]) -> tuple[Any, ...]:
        images, tokens, texts, length, hidden, logits, dtype, device = key[:8]
        empty = self.torch.empty
        out: list[Any] = [None] * 7
        for at, rows, steps, tower in ((0, images, tokens, self.vision), (3, texts, length, self.text)):
            if rows:
                out[at] = empty((rows, tower.proj_dim), device=device, dtype=dtype)
                if hidden:
                    out[at + 1] = empty((rows, tower.hidden_dim), device=device, dtype=dtype)
                    out[at + 2] = empty((rows, steps, tower.hidden_dim), device=device, dtype=dtype)
        if logits:
            out[6] = empty((texts, images), device=device, dtype=dtype)
        return tuple(out)

    def _context_blocked(self, model: Any, dtype: Any) -> bool:
        torch = self.torch
        if not self.usable or model is None or model.training or not self.param.is_cuda:
            return True
        return bool(
            torch.compiler.is_compiling()
            or not runs_now()
            or torch.is_grad_enabled()
            or (dtype is None and torch.is_autocast_enabled())
        )

    def _context_dtype(self, dtype: Any) -> Any:
        if self._context_blocked(self.model, dtype):
            return None
        torch, have = self.torch, self.param.dtype
        return have if have in (torch.float32, torch.float16, torch.bfloat16) else None

    def _pixel_dtype_ok(self, pixels: Any, have: Any, cast: bool, exact: bool) -> bool:
        return bool(
            pixels.dtype is have or ((cast or exact) and pixels.dtype is self.torch.float32)
        )

    def _validate_pixels(
        self, pixels: Any, have: Any, device: Any, cast: bool, exact: bool
    ) -> tuple[int, int, int, int] | None:
        if pixels is None:
            return (0, 0, 0, 0)
        if type(pixels) is not self.torch.Tensor or pixels.device != device or _has_neg_or_conj(pixels):
            return None
        if not self._pixel_dtype_ok(pixels, have, cast, exact):
            return None
        if not _vision_shape(pixels.shape, self.vision.patch_size, self.image_size):
            return None
        images, _, height, width = pixels.shape
        tokens = self.vision._tokens(height, width)
        return None if images * tokens > 65535 or images > 512 else (images, height, width, tokens)

    def _ids_shape_ok(self, ids: Any) -> bool:
        return bool(
            ids.ndim == 2
            and ids.dtype in (self.torch.int32, self.torch.int64)
            and 0 < ids.shape[1] <= self.positions
            and 0 < ids.shape[0] <= 512
        )

    def _validate_ids(self, ids: Any, device: Any) -> tuple[int, int] | None:
        if ids is None:
            return (0, 0)
        if (
            self.text is None
            or type(ids) is not self.torch.Tensor
            or ids.device != device
            or not self._ids_shape_ok(ids)
            or _has_neg_or_conj(ids)
        ):
            return None
        return (int(ids.shape[0]), int(ids.shape[1]))

    def _validate_mask(self, mask: Any, ids: Any, device: Any) -> tuple[int, int] | None:
        if mask is None:
            return (0, 0)
        if (
            type(mask) is not self.torch.Tensor
            or mask.shape != ids.shape
            or mask.device != device
            or mask.dtype not in self.codes
            or _has_neg_or_conj(mask)
        ):
            return None
        return self.codes[mask.dtype]

    def _validate_scale(self, scale: Any, device: Any) -> bool:
        return scale is None or _valid_clip_scale(self.torch, scale, device)

    def _prep_clip_scale(self, scale: Any) -> tuple[Any, int]:
        if scale is None:
            return None, 0
        if scale.dtype is self.torch.bfloat16:
            scale = scale.float()
        return scale, _SCALE_F16 if scale.dtype is self.torch.float16 else 0

    def _prepare_inputs(
        self, pixels: Any, ids: Any, mask: Any, scale: Any,
        have: Any, exact: bool, half: bool, normalize: bool,
    ) -> tuple[Any, Any, Any, Any, int]:
        torch = self.torch
        flags = (
            (_OUT_F16 if half else 0)
            | (_NORMALIZE if normalize else 0)
            | (_GRAPH if self.vision.use_cuda_graph else 0)
        )
        if pixels is not None:
            pixels, pflag = _prep_clip_pixels(torch, pixels, have, exact)
            flags |= pflag
        if ids is not None:
            ids = ids.contiguous()
            flags |= _IDS_I64 if ids.dtype is torch.int64 else 0
        if mask is not None:
            mask = mask.contiguous()
        scale, sflag = self._prep_clip_scale(scale)
        return pixels, ids, mask, scale, flags | sflag

    def _select_outputs(self, key: tuple[Any, ...]) -> tuple[Any, ...]:
        ahead, self._ahead = self._ahead, None
        return ahead[1] if ahead is not None and ahead[0] == key else self._new_outputs(key)

    def _execute_run(
        self, pixels: Any, ids: Any, mask: Any, scale: Any, code: tuple[int, int],
        dims: tuple[int, int, int, int, int, int], *, hidden: bool, half: bool, flags: int,
    ) -> tuple[bool, tuple[Any, ...]]:
        torch, device = self.torch, self.param.device
        images, height, width, tokens, texts, length = dims
        stream = _raw_cuda_stream(torch, device)
        key = (
            images, tokens, texts, length, hidden, scale is not None,
            torch.float16 if half else torch.float32,
            device, stream, torch.is_inference_mode_enabled(),
        )
        out = self._select_outputs(key)
        at = [0 if x is None else x.data_ptr() for x in (pixels, ids, mask)]
        to = [0 if x is None else x.data_ptr() for x in out]
        started = self.vision._run(
            self.vision if images else None, self.text if texts else None,
            *at, stream, *to, 0 if scale is None else scale.data_ptr(),
            code[1], images, height, width, texts, length, code[0], flags,
        )
        if sum(x.numel() for x in out if x is not None) <= _AHEAD_NUMEL:
            self._ahead = (key, self._new_outputs(key))
        return started, out

    def _finish_call(
        self, started: bool, out: tuple[Any, ...], images: int, want_text: int, want: Any, count: bool
    ) -> tuple[Any, ...] | None:
        if not started:
            return None
        if not self._unchanged(images, want_text):
            accelerator_failed(
                self.record,
                RuntimeError("layers, config, or weights changed during native execution"),
                "vit clip",
            )
        if count:
            count_accelerated(self.record)
        if want in (self.torch.float16, self.torch.float32):
            return out
        return tuple(None if x is None else x.to(want) for x in out)

    def _validate_call(
        self, pixels: Any, ids: Any, mask: Any, scale: Any,
        have: Any, device: Any, cast: bool, exact: bool,
    ) -> tuple[tuple[int, int, int, int, int, int], tuple[int, int]] | None:
        pixel_dims = self._validate_pixels(pixels, have, device, cast, exact)
        id_dims = None if pixel_dims is None else self._validate_ids(ids, device)
        code = None if id_dims is None else self._validate_mask(mask, ids, device)
        if code is None or not self._validate_scale(scale, device):
            return None
        return (*pixel_dims, *id_dims), code  # type: ignore[misc]

    def __call__(
        self, pixels: Any = None, ids: Any = None, mask: Any = None,
        *, normalize: bool = False, scale: Any = None, hidden: bool = False,
        cast: bool = True, exact: bool = False, dtype: Any = None,
        check_text: bool = False, count: bool = True,
    ) -> tuple[Any, ...] | None:
        have = self._context_dtype(dtype)
        if have is None:
            return None
        device = self.param.device
        want = have if dtype is None else dtype
        validated = self._validate_call(pixels, ids, mask, scale, have, device, cast, exact)
        if validated is None:
            return None
        dims, code = validated
        images, texts = dims[0], dims[4]
        half = want is self.torch.float16
        hidden = hidden or scale is not None
        want_text = texts or int(check_text)
        if not self._unchanged(images, want_text):
            return None
        try:
            pixels, ids, mask, scale, flags = self._prepare_inputs(
                pixels, ids, mask, scale, have, exact, half, normalize
            )
            started, out = self._execute_run(
                pixels, ids, mask, scale, code, dims,
                hidden=hidden, half=half, flags=flags,
            )
        except Exception as exc:
            accelerator_failed(self.record, exc, "vit clip")
        return self._finish_call(started, out, images, want_text, want, count)

    def _unchanged(self, images: int, texts: int) -> bool:
        vision, text = self.parts
        v_owner, t_owner = self.owners
        return (not images or (v_owner is not None and vision.unchanged(v_owner))) and (
            not texts or (text is not None and t_owner is not None and text.unchanged(t_owner))
        )


def _clip_features(config: Any, features: Any, hidden: Any, kwargs: Mapping[str, Any]) -> Any:
    result = _modeling_outputs().BaseModelOutputWithPooling(
        last_hidden_state=hidden, pooler_output=features
    )
    return result if return_model_output(config, kwargs) else result.to_tuple()


def _call_clip_with_scale(
    clip: _Clip, model: Any, pixel_values: Any, input_ids: Any, attention_mask: Any, projected: bool
) -> tuple[Any, tuple[Any, ...] | None]:
    scale = getattr(model, "logit_scale", None)
    if scale is None:
        return None, None
    if projected:
        if clip.param is None or not _valid_clip_scale(clip.torch, scale, clip.param.device):
            return None, None
        return scale, clip(pixel_values, input_ids, attention_mask, hidden=True)
    return scale, clip(pixel_values, input_ids, attention_mask, normalize=True, scale=scale)


_CLIP_PLAIN_OPTIONS = frozenset({
    "return_dict", "return_loss", "output_attentions",
    "output_hidden_states", "interpolate_pos_encoding", "position_ids",
})


def _clip_forward_reason(
    config: Any, input_ids: Any, pixel_values: Any, call_args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> str | None:
    shared = {k: v for k, v in kwargs.items() if k in _VISION_ALLOWED_OPTIONS}
    own = (
        kwargs.keys() - _CLIP_PLAIN_OPTIONS
        or kwargs.get("return_loss")
        or kwargs.get("position_ids") is not None
    )
    if call_args or own or not _vision_options(config, shared):
        return f"CLIP options {sorted(kwargs)}"
    if input_ids is None or pixel_values is None:
        return "CLIP call without images or texts"
    return None


def _build_clip_output(
    outputs: Any, clip_mod: Any, config: Any, kwargs: Mapping[str, Any],
    out: tuple[Any, ...], scale: Any, projected: bool,
) -> Any:
    image, image_pooled, image_hidden, text, text_pooled, text_hidden, logits = out
    if projected:
        image_pooled, text_pooled, dtype = image, text, image.dtype
        image, text = (x.float() / x.float().norm(dim=-1, keepdim=True) for x in (image, text))
        logits = (text @ image.t() * scale.float().exp()).to(dtype)
        image, text = image.to(dtype), text.to(dtype)
    result = clip_mod.CLIPOutput(
        logits_per_image=logits.t(), logits_per_text=logits,
        text_embeds=text, image_embeds=image,
        text_model_output=outputs.BaseModelOutputWithPooling(
            last_hidden_state=text_hidden, pooler_output=text_pooled
        ),
        vision_model_output=outputs.BaseModelOutputWithPooling(
            last_hidden_state=image_hidden, pooler_output=image_pooled
        ),
    )
    return result if return_model_output(config, kwargs) else result.to_tuple()


def _clip_forward(
    model: Any, config: Any, clip: _Clip, original: Any, record: dict[str, Any], projected: bool
) -> Any:
    outputs, clip_mod = _modeling_outputs(), _clip_mod()

    @wraps(original)
    def forward(
        input_ids: Any = None, pixel_values: Any = None, attention_mask: Any = None,
        *call_args: Any, **kwargs: Any,
    ) -> Any:
        reason = _clip_forward_reason(config, input_ids, pixel_values, call_args, kwargs)
        if reason is None:
            scale, out = _call_clip_with_scale(
                clip, model, pixel_values, input_ids, attention_mask, projected
            )
            if out is not None:
                return _build_clip_output(outputs, clip_mod, config, kwargs, out, scale, projected)
            reason = refused_context(
                model, "CLIP inputs, autocast, or layers or weights changed after loading"
            )
        return delegate(record, original, reason, input_ids, pixel_values, attention_mask, *call_args, **kwargs)

    return forward


def _text_inference_dtype(torch: Any, model: Any, input_ids: Any) -> Any:
    return _shared.text_inference_dtype(torch, model, input_ids, model_dtype)


def _clip_pool_indices(torch: Any, input_ids: Any, native: BareCudaViT) -> Any:
    eos_id = int(native.config.get("eos_token_id", 2))
    return input_ids.argmax(dim=-1) if eos_id == 2 else (input_ids == eos_id).to(dtype=torch.int32).argmax(dim=-1)


def _mask_shape_or_binary_err(torch: Any, input_ids: Any, attention_mask: Any) -> str | None:
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.shape != input_ids.shape
        or attention_mask.device != input_ids.device
    ):
        return "attention_mask shape or device mismatch"
    if (
        hasattr(attention_mask, "ne")
        and getattr(attention_mask, "dtype", None) != getattr(torch, "bool", None)
        and bool((attention_mask.ne(0) & attention_mask.ne(1)).any())
    ):
        return "non-binary attention_mask"
    return None


def _text_mask_reason(
    torch: Any, input_ids: Any, attention_mask: Any, pool_idx: Any,
    *, is_causal: bool, full_tokens: bool, native: Any | None = None,
) -> str | None:
    if attention_mask is None:
        return None
    basic_err = _mask_shape_or_binary_err(torch, input_ids, attention_mask)
    if basic_err is not None:
        return basic_err
    mask_bool = attention_mask.bool()
    if full_tokens or not is_causal:
        return None if bool(mask_bool.all()) else "masked tokens in full/bidirectional text"
    gap = (mask_bool[:, 1:] & ~mask_bool[:, :-1]).any()
    rows = torch.arange(input_ids.shape[0], device=input_ids.device)
    eos_masked = (~mask_bool[rows, pool_idx]).any()
    has_gap, has_eos_masked = torch.stack([gap, eos_masked]).cpu().tolist()
    if has_gap:
        return "non-right-padded attention_mask"
    return "EOS token is masked out" if has_eos_masked else None


def _text_gate(
    model: Any, config: Any, native: BareCudaViT, input_ids: Any, attention_mask: Any,
    call_args: tuple[Any, ...], kwargs: Mapping[str, Any],
    *, full_tokens: bool, need_pool_idx: bool = False,
) -> tuple[str | None, Any, Any]:
    torch = torch_module()
    reason, dtype = _shared.text_gate_prefix(
        _SELF, torch, model, config, native, input_ids, call_args, kwargs
    )
    if reason is not None:
        return reason, None, None
    is_causal = bool(native.config.get("is_causal", 0))
    pool_idx = (
        _clip_pool_indices(torch, input_ids, native)
        if is_causal and (need_pool_idx or attention_mask is not None)
        else None
    )
    mask_err = _text_mask_reason(
        torch, input_ids, attention_mask, pool_idx,
        is_causal=is_causal, full_tokens=full_tokens, native=native,
    )
    return mask_err, dtype, pool_idx


def _text_output(
    native: BareCudaViT, input_ids: Any, pool_idx: Any, dtype: Any,
    kind: str, feature_output: bool, return_dict: bool,
) -> Any:
    torch, outputs, device = torch_module(), _modeling_outputs(), input_ids.device
    need_tokens = kind in {"clip_text", "clip_text_proj", "siglip_text"} or feature_output
    if bool(input_ids.is_cuda and native.has_tokens_device_forward):
        res = native.forward_tokens_device(
            input_ids, pool_indices=pool_idx, return_tokens=need_tokens, out_dtype=dtype
        )
    else:
        ids_np = np.ascontiguousarray(input_ids.detach().cpu().numpy(), dtype=np.int32)
        pidx_np = (
            np.ascontiguousarray(pool_idx.detach().cpu().numpy(), dtype=np.int32)
            if pool_idx is not None
            else None
        )
        res = native.forward_input_ids(ids_np, pool_indices=pidx_np, return_tokens=need_tokens)
    if not need_tokens:
        return _as_output(torch, res, device, dtype)
    primary, tokens = res
    hidden = _as_output(torch, tokens, device, dtype)
    pooled = (
        hidden[torch.arange(hidden.shape[0], device=device), pool_idx]
        if kind == "clip_text"
        else _as_output(torch, primary, device, dtype)
    )
    return _shared.format_text_output(outputs, _clip_mod, hidden, pooled, kind, return_dict)


def _make_text_forward(
    model: Any, config: Any, native: BareCudaViT, packed: PackedModel,
    record: dict[str, Any], original: Any, kind: str,
    *, feature_output: bool, full_tokens: bool,
) -> Any:
    need_pool_idx = kind == "clip_text"

    def gate(ids: Any, mask: Any, args: tuple[Any, ...], kw: Mapping[str, Any]) -> tuple[str | None, Any]:
        reason, dtype, pool_idx = _text_gate(
            model, config, native, ids, mask, args, kw,
            full_tokens=full_tokens, need_pool_idx=need_pool_idx,
        )
        return reason, (dtype, pool_idx)

    return _shared.make_text_forward_wrapper(
        _SELF,
        model,
        config,
        packed,
        record,
        original,
        kind,
        gate,
        lambda payload, ids, rd: _text_output(
            native, ids, payload[1], payload[0], kind, feature_output, rd
        ),
    )


def _has_duplicate_clip_text_args(call_args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
    return (
        len(call_args) > 2
        or (len(call_args) >= 1 and "input_ids" in kwargs)
        or (len(call_args) >= 2 and "attention_mask" in kwargs)
    )


def _parse_clip_text_args(
    config: Any, call_args: tuple[Any, ...], kwargs: Mapping[str, Any]
) -> tuple[Any, Any, dict[str, Any]] | None:
    if _has_duplicate_clip_text_args(call_args, kwargs):
        return None
    input_ids = call_args[0] if len(call_args) >= 1 else kwargs.get("input_ids")
    attention_mask = call_args[1] if len(call_args) >= 2 else kwargs.get("attention_mask")
    extra_kw = {k: v for k, v in kwargs.items() if k not in ("input_ids", "attention_mask")}
    if input_ids is None or not _text_options(config, extra_kw):
        return None
    return input_ids, attention_mask, extra_kw


def _attach_companion_text(
    kind: str, model: Any, config: Any, ref: Any, cache_dir: str | Path | None,
    record: dict[str, Any], vision_native: BareCudaViT,
    images: tuple[PackedModel, tuple[int, ...] | None, Any],
) -> dict[str, Any]:
    loaded = _shared.load_companion_text(
        _SELF, kind, model, config, ref, cache_dir, vision_native
    )
    if loaded is None:
        return {}
    text_native, packed_text, orig_text, feature_output = loaded
    if kind != "clip":
        txt_fwd = _make_text_forward(
            model, config, text_native, packed_text, record, orig_text, kind,
            feature_output=feature_output, full_tokens=feature_output,
        )
        return {"get_text_features": txt_fwd}
    packed_images, image_size, param = images
    clip = _Clip(model, vision_native, text_native, record, (packed_images, packed_text), image_size, param)
    vision_native._clip = clip

    @wraps(orig_text)
    def text_features(*call_args: Any, **kwargs: Any) -> Any:
        parsed = _parse_clip_text_args(config, call_args, kwargs)
        reason = "unsupported CLIP text call arguments"
        if parsed is not None:
            input_ids, attention_mask, extra_kw = parsed
            out = clip(None, input_ids, attention_mask, hidden=feature_output)
            if out is not None:
                return _clip_features(config, out[3], out[5], extra_kw) if feature_output else out[3]
            reason = "unsupported CLIP text input, options or state"
        return delegate(record, orig_text, reason, *call_args, **kwargs)

    return {
        "get_text_features": text_features,
        "forward": _clip_forward(model, config, clip, model.forward, record, feature_output),
    }


def _text_setup(kind: str, cache_dir: str | Path | None) -> Any:
    return _shared.make_text_setup(_SELF, kind, cache_dir, require_cap=require_capability)


def _prepare_pixels(native: Any, pixel_values: Any) -> Any:
    if (
        getattr(pixel_values, "is_cuda", False) is not True
        or getattr(native, "has_device_forward", False) is not True
    ):
        return np.asarray(as_array(pixel_values))
    torch = torch_module()
    if (
        pixel_values.dtype == torch.float16
        and getattr(native, "supports_f16_pixel_input", False) is True
    ):
        return pixel_values.contiguous()
    return pixel_values.float().contiguous()


def _vision_gate(
    model: Any, config: Any, native: Any, fixed_size: Any, pixel_values: Any,
    call_args: tuple[Any, ...], kwargs: Mapping[str, Any],
    *, kind: str = "", first_param: Any = None,
) -> str | None:
    del kind
    return _shared.vision_gate(
        _SELF, torch_module(), model, config, native, fixed_size,
        pixel_values, call_args, kwargs, first_param=first_param,
    )


def _load_vision(
    kind: str, model: Any, reference: Any, cache_dir: str | Path | None, record: dict[str, Any]
) -> BareCudaViT:
    if kind != "dinov2":
        return BareCudaViT.from_pretrained(reference, cache_dir=cache_dir)
    require_cuda_vit_heads(model.config)
    native = BareCudaViT.from_pretrained(reference, cache_dir=cache_dir)
    native.input_dtype = model_dtype(model)
    record["precision"] = "mixed"
    return native


def _first_model_param(model: Any) -> Any:
    if (
        hasattr(model, "parameters")
        and model_dtype(model) is not None
        and model_device(model) is not None
    ):
        return next(model.parameters(), None)
    return None


def _vision_refused(
    config: Any, native: Any, fixed_size: Any, packed: PackedModel, kind: str,
    first_param: Any, model: Any, pixel_values: Any,
    call_args: tuple[Any, ...] = (), kwargs: Mapping[str, Any] | None = None,
) -> str | None:
    reason = _vision_gate(
        model, config, native, fixed_size, pixel_values, call_args,
        {} if kwargs is None else kwargs, kind=kind, first_param=first_param,
    )
    return "layers or weights changed after loading" if reason is None and not packed.unchanged(model) else reason


def _vision_begin(kind: str, native: Any, first_param: Any, pixels: Any) -> Any:
    return _call_vision_native(
        native, _prepare_pixels(native, pixels), first_param.dtype,
        return_tokens=kind not in {"vit_cls", "depth_anything"},
    )


def _try_clip_vision(
    native: BareCudaViT, config: Any, pixel_values: Any,
    call_args: tuple[Any, ...], kwargs: Mapping[str, Any], feature_output: bool,
) -> tuple[bool, Any]:
    clip = native._clip
    if clip is None or call_args or pixel_values is None or not _vision_options(config, kwargs):
        return False, None
    out = clip(pixel_values, hidden=feature_output)
    if out is None:
        return False, None
    return True, _clip_features(config, out[0], out[2], kwargs) if feature_output else out[0]


def _vision_output_dtype(first_param: Any, model: Any, pixel_values: Any) -> Any:
    return (
        first_param.dtype
        if first_param is not None
        else inference_dtype(torch_module(), model, pixel_values)
    )


def _make_vision_forward(
    kind: str, model: Any, config: Any, native: BareCudaViT, packed: PackedModel,
    fixed_size: Any, first_param: Any, original: Any, method: str,
    feature_output: bool, features: bool, record: dict[str, Any],
) -> tuple[_Ahead | None, Any]:
    refused = partial(_vision_refused, config, native, fixed_size, packed, kind, first_param)
    begin = partial(_vision_begin, kind, native, first_param)
    ahead = None if features or first_param is None else _Ahead(refused, packed, begin, record)

    @wraps(original)
    def forward(pixel_values: Any = None, *call_args: Any, **kwargs: Any) -> Any:
        handled, clip_result = _try_clip_vision(
            native, config, pixel_values, call_args, kwargs, feature_output
        )
        if handled:
            return clip_result
        begun = None if ahead is None or call_args or kwargs else ahead.take(pixel_values)
        reason = refused(model, pixel_values, call_args, kwargs) if begun is None else None
        if reason is not None:
            return delegate(record, original, reason, pixel_values, *call_args, **kwargs)
        pixels = _prepare_pixels(native, pixel_values)
        dtype = _vision_output_dtype(first_param, model, pixel_values)
        return run_accelerated(
            record, f"vit {method}", _vision_output,
            native, pixels, pixel_values, dtype, kind, feature_output,
            return_model_output(config, kwargs), model, begun,
        )

    return ahead, forward


def _run_vision_setup(
    kind: str, cache_dir: str | Path | None, model: Any, ref: Any,
    args: tuple[Any, ...], options: dict[str, Any], record: dict[str, Any],
) -> Any:
    (
        config,
        resolved_ref,
        native,
        fixed_size,
        features,
        packed,
        method,
        original,
        feature_output,
    ) = _shared.prepare_vision_setup(
        _SELF, kind, model, ref, args, options, cache_dir, record,
        require_cap=require_capability, set_torch_global=True,
    )
    first_param = _first_model_param(model)
    ahead, forward = _make_vision_forward(
        kind, model, config, native, packed, fixed_size, first_param,
        original, method, feature_output, features, record,
    )
    methods: dict[str, Any] = {method: forward}
    if features:
        methods.update(
            _attach_companion_text(
                kind, model, config, resolved_ref, cache_dir, record, native,
                (packed, fixed_size, first_param),
            )
        )
    _photo.attach(model, native, first_param, record, None if ahead is None else ahead.start)
    return native, methods


def _vision_setup(kind: str, cache_dir: str | Path | None) -> Any:
    return partial(_run_vision_setup, kind, cache_dir)


_OPEN_CLIP_INNER = ("transformer", "token_embedding", "ln_final")
_OPEN_CLIP_LOOSE = ("positional_embedding", "text_projection")
_OPEN_CLIP_ATTRS = (*_OPEN_CLIP_INNER, *_OPEN_CLIP_LOOSE)
_OPEN_CLIP_REASON = "open_clip inputs, inference context, or layers or weights changed after loading"


def _build_open_clip_holders(torch: Any, model: Any) -> tuple[Any, Any]:
    holder = torch.nn.Module()
    for name in _OPEN_CLIP_ATTRS:
        setattr(holder, name, getattr(model, name))
    owner = torch.nn.Module()
    owner.text = holder
    return holder, owner


def _open_clip_unchanged(
    torch: Any, model: Any, holder: Any, pixels_param: Any, ids_param: Any, ids: Any
) -> bool:
    if (
        pixels_param is not model.visual.conv1.weight
        or ids_param.dtype is not pixels_param.dtype
        or any(getattr(model, name) is not getattr(holder, name) for name in _OPEN_CLIP_ATTRS)
    ):
        return False
    return ids is None or (
        type(ids) is torch.Tensor and ids.ndim == 2 and ids.shape[1] == model.context_length
    )


def _make_open_clip_runner(
    torch: Any, model: Any, clip: _Clip, holder: Any, pixels_param: Any, ids_param: Any
) -> Any:
    def run(images: Any, ids: Any, normalize: bool) -> tuple[Any, ...] | None:
        if not _open_clip_unchanged(torch, model, holder, pixels_param, ids_param, ids):
            return None
        dtype = None
        if torch.is_autocast_enabled():
            dtype = torch.float32 if normalize else torch.get_autocast_dtype("cuda")
        return clip(images, ids, normalize=normalize, cast=False, dtype=dtype)

    return run


def _wrap_open_clip_methods(model: Any, run: Any, record: dict[str, Any]) -> dict[str, Any]:
    originals = {name: getattr(model, name) for name in ("encode_image", "encode_text", "forward")}

    @wraps(originals["encode_image"])
    def encode_image(image: Any, normalize: bool = False) -> Any:
        out = run(image, None, bool(normalize)) if image is not None else None
        return out[0] if out is not None else delegate(record, originals["encode_image"], _OPEN_CLIP_REASON, image, normalize)

    @wraps(originals["encode_text"])
    def encode_text(text: Any, normalize: bool = False) -> Any:
        out = run(None, text, bool(normalize)) if text is not None else None
        return out[3] if out is not None else delegate(record, originals["encode_text"], _OPEN_CLIP_REASON, text, normalize)

    @wraps(originals["forward"])
    def forward(image: Any = None, text: Any = None) -> Any:
        out = run(image, text, True) if image is not None or text is not None else None
        if out is None:
            return delegate(record, originals["forward"], _OPEN_CLIP_REASON, image, text)
        scale = model.logit_scale.exp()
        if model.output_dict:
            return {"image_features": out[0], "text_features": out[3], "logit_scale": scale}
        return out[0], out[3], scale

    return {"encode_image": encode_image, "encode_text": encode_text, "forward": forward}


def _open_clip_setup(model: Any, cache_dir: str | Path | None, record: dict[str, Any]) -> Any:
    from tinyfused_cuda.packers.open_clip import pack_open_clip

    require_capability("vit")
    torch = torch_module()
    globals()["torch"] = torch
    config, packs = pack_open_clip(torch, model, Path(cache_dir) if cache_dir else default_cache_dir("vit"))
    vision = BareCudaViT(packs["vision"])
    try:
        text = vision._companion = BareCudaViT(packs["text"])
    except Exception:
        vision.close()
        raise
    holder, owner = _build_open_clip_holders(torch, model)
    texts = PackedModel(torch, owner, ignored=("training",))
    images = PackedModel(torch, model, ("visual",), ignored=("training",))
    pixels_param, ids_param = model.visual.conv1.weight, model.transformer.resblocks[0].mlp.c_fc.weight
    size = config["vision_config"]["image_size"]
    clip = vision._clip = _Clip(model, vision, text, record, (images, texts), (size, size), pixels_param)
    if not clip.usable:
        vision.close()
        raise ValueError("the native engine cannot run this CLIP")
    clip.owners = (model, owner)
    run = _make_open_clip_runner(torch, model, clip, holder, pixels_param, ids_param)
    return vision, _wrap_open_clip_methods(model, run, record)


def _open_clip_factory(cache_dir: str | Path | None) -> Any:
    loading = threading.local()

    def factory(original: Any) -> Any:
        @wraps(original)
        def created(*args: Any, **kwargs: Any) -> Any:
            if getattr(loading, "active", False):
                # not a gate: the outer call attaches the model
                return original(*args, **kwargs)
            loading.active = True
            try:
                model = original(*args, **kwargs)
            finally:
                loading.active = False
            kind = type(model)
            if kind.__module__ == "open_clip.model" and kind.__name__ == "CLIP":
                name = str(args[0] if args else kwargs.get("model_name", ""))
                _patches.load(model, lambda record: _open_clip_setup(model, cache_dir, record), name)
            return model

        return created

    return factory


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Accelerate supported vision & dual-encoder checkpoints of Transformers, and open_clip CLIP."""
    return _shared.install_vit(
        _SELF,
        cache_dir=cache_dir,
        extra_targets=(
            ("open_clip.factory", "", "create_model", _open_clip_factory(cache_dir)),
            *_photo.targets("CLIP", "ViT", "Bit", "DPT"),
        ),
    )


def uninstall() -> None:
    """Restore the upstream vision loaders and models."""
    _shared.uninstall_vit(_SELF)
