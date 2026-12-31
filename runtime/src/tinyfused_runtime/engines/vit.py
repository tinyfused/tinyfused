# SPDX-License-Identifier: MIT
"""Shared Vision Transformer engine base, ctypes ABI, and HuggingFace drop-in hooks."""

from __future__ import annotations

import ctypes
import importlib
import json
import pathlib
from collections.abc import Mapping
from functools import wraps
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._torch_state import refused_context

HEAD_CLIP_PROJ = 0
HEAD_SIGLIP_MAP = 1
HEAD_DINOV2 = 2
HEAD_DPT_DEPTH = 3
HEAD_VITPOSE = 4  # ViTPose heatmaps [B, K, h, w] from the commuted decoder
HEAD_VIT_CLS = 5  # ViTForImageClassification logits [B, num_labels]
HEAD_TEXT_POOL = 6  # CLIP / SigLIP text tower pooled embeddings [B, proj_dim]

VISION_ALLOWED_OPTIONS = {
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "interpolate_pos_encoding",
    "bool_masked_pos",
    "head_mask",
    "labels",
}

TEXT_ALLOWED_OPTIONS = {
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "position_ids",
}

TEXT_MODEL_TYPES: dict[str, tuple[str, ...]] = {
    "clip_text": ("clip", "clip_text_model"),
    "clip_text_proj": ("clip", "clip_text_model"),
    "siglip_text": ("siglip", "siglip_text_model"),
}

VISION_TARGETS: tuple[tuple[str, str], ...] = (
    ("CLIPModel", "clip"),
    ("SiglipModel", "siglip"),
    ("Dinov2Model", "dinov2"),
    ("AutoModelForDepthEstimation", "depth_anything"),
    ("ViTForImageClassification", "vit_cls"),
    ("ViTModel", "vit"),
    ("DINOv3ViTModel", "dinov3_vit"),
)

TEXT_TARGETS: tuple[tuple[str, str], ...] = (
    ("CLIPTextModel", "clip_text"),
    ("CLIPTextModelWithProjection", "clip_text_proj"),
    ("SiglipTextModel", "siglip_text"),
)


def bind_common_vit_lib(lib: ctypes.CDLL) -> None:
    """Bind the C ABI symbols shared identically by Metal and CUDA ViT libraries."""
    vp, ci, cf, cd = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    )
    lib.tf_vit_destroy.argtypes = [vp]
    lib.tf_vit_destroy.restype = None
    lib.tf_vit_last_error.argtypes = []
    lib.tf_vit_last_error.restype = ctypes.c_char_p
    lib.tf_vit_get_info.argtypes = [vp, *[ctypes.POINTER(ci)] * 8]
    lib.tf_vit_get_info.restype = ci
    lib.tf_vit_forward_f32.argtypes = [vp, cf, ci, ci, ci, ci, ci, cf, cf, cd]
    lib.tf_vit_forward_f32.restype = ci
    lib.tf_vit_forward_rgb_u8.argtypes = [
        vp,
        ctypes.POINTER(ctypes.c_uint8),
        ci,
        ci,
        ci,
        ci,
        ci,
        ci,
        ci,
        cf,
        cf,
        cd,
    ]
    lib.tf_vit_forward_rgb_u8.restype = ci


def read_vit_meta(tfw_path: pathlib.Path) -> dict[str, Any]:
    return dict(
        json.loads(pathlib.Path(str(tfw_path) + ".json").read_text(encoding="utf-8"))
    )


def build_tfw_cache_path(
    model_id_or_dir: str | pathlib.Path,
    cache_dir: str | pathlib.Path | None,
    default_cache_dir: Any,
    *,
    tower: str = "vision",
    suffix: str = "",
) -> pathlib.Path:
    slug = str(model_id_or_dir).strip("/").replace("/", "__")
    if tower != "vision":
        slug = f"{slug}__{tower}"
    cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir("vit")
    return cdir / f"{slug}{suffix}.tfw"


class ViTEngineMixin:
    """Shared host-forward, geometry, info-query, and lifecycle logic for ViT engines."""

    _lib: Any
    _handle: Any
    _meta: dict[str, Any]
    _companion: Any
    tfw_path: pathlib.Path
    config: dict[str, Any]
    arch: str
    model_id: str
    head_type: int
    patch_size: int
    default_h: int
    default_w: int
    hidden_dim: int
    proj_dim: int
    num_layers: int
    num_heads: int
    has_cls_token: int
    num_register_tokens: int
    is_text: bool
    last_ms: float

    def _populate_vit_info(self) -> None:
        if not self._handle:
            err = self._lib.tf_vit_last_error()
            raise RuntimeError(
                f"tf_vit_create failed: {err.decode() if err else 'unknown'}"
            )
        fields = [ctypes.c_int() for _ in range(8)]
        self._lib.tf_vit_get_info(self._handle, *(ctypes.byref(f) for f in fields))
        (
            self.head_type,
            self.patch_size,
            self.default_h,
            self.default_w,
            self.hidden_dim,
            self.proj_dim,
            self.num_layers,
            self.num_heads,
        ) = (f.value for f in fields)
        self.has_cls_token = int(self.config.get("has_cls_token", 1))
        self.num_register_tokens = int(self.config.get("num_register_tokens", 0))
        self.is_text = bool(self.config.get("is_text", 0))
        self.last_ms = 0.0

    def _tokens(self, H: int, W: int) -> int:
        """Sequence length for an H x W input, counting prefix tokens and patch padding."""
        pad, p = int(self.config.get("patch_pad", 0)), self.patch_size
        grid = [(n + 2 * pad - p) // p + 1 for n in (H, W)]
        return self.has_cls_token + self.num_register_tokens + grid[0] * grid[1]

    def _primary_shape(self, B: int, H: int, W: int) -> tuple[int, ...]:
        if self.head_type == HEAD_DPT_DEPTH:
            return (B, H, W)
        if self.head_type == HEAD_VITPOSE:
            return (B, self.config["heatmap_channels"], *self.config["heatmap_size"])
        return (B, self.proj_dim)

    def _check_vit_rc(self, rc: int, name: str, ms: ctypes.c_double) -> None:
        if rc != 0:
            err = self._lib.tf_vit_last_error()
            raise RuntimeError(f"{name} failed: {err.decode() if err else 'unknown'}")
        self.last_ms = ms.value

    def _close_vit_handles(self) -> None:
        companion = getattr(self, "_companion", None)
        if companion is not None:
            self._companion = None
            companion.close()
        if getattr(self, "_handle", None):
            self._lib.tf_vit_destroy(self._handle)
            self._handle = None

    def _run_host_vision_common(
        self,
        name: str,
        fn: Any,
        head_args: tuple[Any, ...],
        B: int,
        H: int,
        W: int,
        *,
        l2_normalize: bool,
        return_tokens: bool,
        control_arg: int,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        out_primary = np.empty(self._primary_shape(B, H, W), dtype=np.float32)
        out_tokens = (
            np.empty((B, self._tokens(H, W), self.hidden_dim), dtype=np.float32)
            if return_tokens and self.head_type != HEAD_DPT_DEPTH
            else None
        )
        floats = ctypes.POINTER(ctypes.c_float)
        ms = ctypes.c_double(0.0)
        rc = fn(
            self._handle,
            *head_args,
            1 if l2_normalize else 0,
            control_arg,
            out_primary.ctypes.data_as(floats),
            out_tokens.ctypes.data_as(floats) if out_tokens is not None else None,
            ctypes.byref(ms),
        )
        self._check_vit_rc(rc, name, ms)
        return (out_primary, out_tokens) if return_tokens else out_primary

    def _forward_pixel_values_host(
        self,
        pixel_values: np.ndarray,
        *,
        l2_normalize: bool,
        return_tokens: bool,
        control_arg: int,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        arr = self._coerce_pixel_values(pixel_values)
        B, _, H, W = arr.shape
        return self._run_host_vision_common(
            "tf_vit_forward_f32",
            self._lib.tf_vit_forward_f32,
            (arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), B, H, W),
            B,
            H,
            W,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=control_arg,
        )

    def _forward_rgb_u8_host(
        self,
        rgb_u8: np.ndarray,
        target_size: tuple[int, int] | None,
        *,
        l2_normalize: bool,
        return_tokens: bool,
        control_arg: int,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        arr, B, H_in, W_in, tH, tW = self._coerce_rgb_u8(rgb_u8, target_size)
        return self._run_host_vision_common(
            "tf_vit_forward_rgb_u8",
            self._lib.tf_vit_forward_rgb_u8,
            (arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), B, H_in, W_in, tH, tW),
            B,
            tH,
            tW,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=control_arg,
        )

    def _forward_input_ids_host(
        self,
        input_ids: np.ndarray,
        pool_indices: np.ndarray | None,
        *,
        l2_normalize: bool,
        return_tokens: bool,
        control_arg: int,
        lengths: np.ndarray | None = None,
        pass_lengths: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        arr, B, S, pidx, lens = self._coerce_input_ids(input_ids, pool_indices, lengths)
        out_primary = np.empty((B, self.proj_dim), dtype=np.float32)
        out_tokens = (
            np.empty((B, S, self.hidden_dim), dtype=np.float32)
            if return_tokens
            else None
        )
        i32p, fp = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        ms = ctypes.c_double(0.0)
        ptr_args: tuple[Any, ...] = (
            arr.ctypes.data_as(i32p),
            pidx.ctypes.data_as(i32p) if pidx is not None else None,
        )
        if pass_lengths:
            ptr_args += (lens.ctypes.data_as(i32p) if lens is not None else None,)
        rc = self._lib.tf_vit_forward_tokens_i32(
            self._handle,
            *ptr_args,
            B,
            S,
            1 if l2_normalize else 0,
            control_arg,
            out_primary.ctypes.data_as(fp),
            out_tokens.ctypes.data_as(fp) if out_tokens is not None else None,
            ctypes.byref(ms),
        )
        self._check_vit_rc(rc, "tf_vit_forward_tokens_i32", ms)
        return (out_primary, out_tokens) if return_tokens else out_primary

    @staticmethod
    def _coerce_pixel_values(pixel_values: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(pixel_values, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if not (arr.ndim == 4 and arr.shape[1] == 3):
            raise ValueError(f"Expected [B, 3, H, W], got {arr.shape}")
        return arr

    def _coerce_rgb_u8(
        self, rgb_u8: np.ndarray, target_size: tuple[int, int] | None
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        if arr.ndim == 3:
            arr = arr[None, ...]
        if not (arr.ndim == 4 and arr.shape[3] == 3):
            raise ValueError(f"Expected [B, H, W, 3] uint8, got {arr.shape}")
        B, H_in, W_in, _ = arr.shape
        tH, tW = (
            target_size if target_size is not None else (self.default_h, self.default_w)
        )
        return arr, B, H_in, W_in, tH, tW

    @staticmethod
    def _coerce_input_ids(
        input_ids: np.ndarray,
        pool_indices: np.ndarray | None,
        lengths: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int, int, np.ndarray | None, np.ndarray | None]:
        arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected [B, S] input_ids, got {arr.shape}")
        B, S = arr.shape
        pidx = (
            np.ascontiguousarray(pool_indices, dtype=np.int32).reshape(B)
            if pool_indices is not None
            else None
        )
        lens = (
            np.ascontiguousarray(lengths, dtype=np.int32).reshape(B)
            if lengths is not None
            else None
        )
        return arr, B, S, pidx, lens


def modeling_outputs() -> Any:
    return importlib.import_module("transformers.modeling_outputs")


def clip_mod() -> Any:
    return importlib.import_module("transformers.models.clip.modeling_clip")


def vision_options(config_flag: Any, config: Any, options: Mapping[str, Any]) -> bool:
    if options.keys() - VISION_ALLOWED_OPTIONS:
        return False
    if any(
        options.get(name) is not None
        for name in ("bool_masked_pos", "head_mask", "labels")
    ):
        return False
    return not options.get("interpolate_pos_encoding") and not any(
        config_flag(options, part, name)
        for part in (
            config,
            getattr(config, "vision_config", None),
            getattr(config, "backbone_config", None),
        )
        for name in ("output_attentions", "output_hidden_states")
    )


def text_options(config_flag: Any, config: Any, options: Mapping[str, Any]) -> bool:
    if options.keys() - TEXT_ALLOWED_OPTIONS:
        return False
    if options.get("position_ids") is not None:
        return False
    return not any(
        config_flag(options, part, name)
        for part in (config, getattr(config, "text_config", None))
        for name in ("output_attentions", "output_hidden_states")
    )


def vision_shape(shape: Any, patch: int, fixed_size: Any) -> bool:
    return (
        len(shape) == 4
        and shape[1] == 3
        and all(shape)
        and (fixed_size is None or tuple(shape[2:]) == fixed_size)
        and all(size % patch == 0 for size in shape[2:])
    )


def fixed_image_size(config: Any, kind: str) -> tuple[int, ...] | None:
    if kind not in {"clip", "siglip", "vit", "vit_cls"}:
        return None
    size = getattr(getattr(config, "vision_config", config), "image_size", ())
    return (size, size) if isinstance(size, int) else tuple(size or ())


def as_output(torch: Any, value: Any, device: Any, dtype: Any) -> Any:
    if (
        isinstance(value, getattr(torch, "Tensor", ()))
        and value.device == device
        and value.dtype == dtype
    ):
        return value
    return torch.as_tensor(value, device=device, dtype=dtype)


def _format_pooled_vision_output(
    torch: Any,
    outputs: Any,
    pooled: Any,
    tokens: Any,
    device: Any,
    dtype: Any,
    kind: str,
    return_dict: bool,
    model: Any,
) -> Any:
    hidden = as_output(torch, tokens, device, dtype)
    if kind == "vit":
        pooler = getattr(model, "pooler", None)
        summary = pooler(hidden) if pooler is not None else None
        if return_dict:
            return outputs.BaseModelOutputWithPooling(
                last_hidden_state=hidden, pooler_output=summary
            )
        return (hidden, summary) if summary is not None else (hidden,)
    summary = (
        hidden[:, 0]
        if kind in {"dinov2", "dinov3_vit"}
        else as_output(torch, pooled, device, dtype)
    )
    if return_dict:
        return outputs.BaseModelOutputWithPooling(
            last_hidden_state=hidden, pooler_output=summary
        )
    return (hidden, summary)


def format_vision_output(
    torch: Any,
    outputs: Any,
    run_native: Any,
    device: Any,
    dtype: Any,
    kind: str,
    feature_output: bool,
    return_dict: bool,
    model: Any = None,
    ready: Any = None,
) -> Any:
    if kind in {"clip", "siglip"} and not feature_output:
        return as_output(torch, run_native(False), device, dtype)
    if kind in {"vit_cls", "depth_anything"}:
        tensor = as_output(
            torch, run_native(False) if ready is None else ready, device, dtype
        )
        if not return_dict:
            return (tensor,)
        if kind == "vit_cls":
            return outputs.ImageClassifierOutput(logits=tensor)
        return outputs.DepthEstimatorOutput(predicted_depth=tensor)
    pooled, tokens = run_native(True) if ready is None else ready
    return _format_pooled_vision_output(
        torch, outputs, pooled, tokens, device, dtype, kind, return_dict, model
    )


def text_inference_dtype(
    torch: Any, model: Any, input_ids: Any, model_dtype: Any
) -> Any:
    if (
        getattr(model, "training", True)
        or torch.is_grad_enabled()
        or not isinstance(input_ids, torch.Tensor)
        or input_ids.ndim != 2
        or not all(input_ids.shape)
        or input_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None
    dtype = model_dtype(model)
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return None
    return dtype


def _valid_first_param_input(
    torch: Any, model: Any, pixel_values: Any, first_param: Any
) -> bool:
    return (
        not getattr(model, "training", True)
        and not torch.is_grad_enabled()
        and isinstance(pixel_values, torch.Tensor)
        and pixel_values.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and first_param.dtype == pixel_values.dtype
    )


def _check_vision_context(
    mod: Any, torch: Any, model: Any, pixel_values: Any, first_param: Any
) -> tuple[str | None, Any]:
    fn = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(fn) and fn():
        return "torch.compile active", None
    if first_param is not None:
        if not _valid_first_param_input(torch, model, pixel_values, first_param):
            return (
                refused_context(model, "pixel_values dtype, layout or inference context"),
                None,
            )
        return None, first_param.device
    if mod.inference_dtype(torch, model, pixel_values) is None:
        return (
            refused_context(model, "pixel_values dtype, layout or inference context"),
            None,
        )
    return None, mod.model_device(model)


def vision_gate(
    mod: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    fixed_size: Any,
    pixel_values: Any,
    call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    first_param: Any = None,
) -> str | None:
    """Name the first reason a vision call is outside native coverage, or None."""
    reason, dev = _check_vision_context(mod, torch, model, pixel_values, first_param)
    if reason is not None:
        return reason
    if call_args:
        return "positional arguments after pixel_values"
    if pixel_values.device != dev:
        return "pixel_values device differs from the model"
    bound = getattr(native, "input_dtype", None)
    if bound is not None and pixel_values.dtype != bound:
        return "vision precision changed after loading"
    if not mod._vision_options(config, kwargs):
        return f"vision options {sorted(kwargs)}"
    if not vision_shape(pixel_values.shape, native.patch_size, fixed_size):
        return f"image shape {tuple(pixel_values.shape)}"
    return None


def validate_vision_setup(
    mod: Any,
    kind: str,
    expected_type: str,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    cache_dir: str | Path | None,
    record: dict[str, Any],
    *,
    require_cap: Any = None,
) -> tuple[Any, Any, Any]:
    if require_cap is not None:
        require_cap(expected_type)
    mod.load_options(args, options, *mod.HF_LOAD_OPTIONS, "attn_implementation")
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != expected_type:
        raise ValueError(f"expected model_type={expected_type}")
    if kind == "dinov2" and getattr(config, "use_swiglu_ffn", False):
        raise ValueError("DINOv2 SwiGLU requires the original feed-forward layers")
    resolved_ref = mod.pretrained_reference(ref, model, options)
    native = mod._load_vision(kind, model, resolved_ref, cache_dir, record)
    if kind == "vit_cls" and native.head_type != HEAD_VIT_CLS:
        native.close()
        raise ValueError("checkpoint does not include a ViT classifier head")
    mismatch = mod.vision_mismatch(expected_type, config, native.config)
    if mismatch is not None:
        native.close()
        raise ValueError(f"the native engine cannot follow this {mismatch}")
    return config, resolved_ref, native


def prepare_vision_setup(
    mod: Any,
    kind: str,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    cache_dir: str | Path | None,
    record: dict[str, Any],
    *,
    require_cap: Any = None,
    set_torch_global: bool = False,
) -> tuple[Any, Any, Any, tuple[int, ...] | None, bool, Any, str, Any, bool]:
    expected_type = "vit" if kind == "vit_cls" else kind
    config, resolved_ref, native = validate_vision_setup(
        mod,
        kind,
        expected_type,
        model,
        ref,
        args,
        options,
        cache_dir,
        record,
        require_cap=require_cap,
    )
    fixed_size = fixed_image_size(config, kind)
    features = kind in {"clip", "siglip"}
    torch = mod.torch_module()
    if set_torch_global:
        mod.__dict__["torch"] = torch
    packed = mod.PackedModel(
        torch,
        model,
        ("vision_model", "visual_projection") if features else (),
    )
    method = "get_image_features" if features else "forward"
    original = getattr(model, method)
    feature_output = features and "BaseModelOutputWithPooling" in str(
        signature(original).return_annotation
    )
    return (
        config,
        resolved_ref,
        native,
        fixed_size,
        features,
        packed,
        method,
        original,
        feature_output,
    )


def make_text_forward_wrapper(
    mod: Any,
    model: Any,
    config: Any,
    packed: Any,
    record: dict[str, Any],
    original: Any,
    kind: str,
    gate_fn: Any,
    run_fn: Any,
) -> Any:
    @wraps(original)
    def forward(
        input_ids: Any = None,
        attention_mask: Any = None,
        *call_args: Any,
        **kwargs: Any,
    ) -> Any:
        reason, payload = gate_fn(input_ids, attention_mask, call_args, kwargs)
        if reason is None and not packed.unchanged(model):
            reason = "layers or weights changed after loading"
        if reason is not None:
            return mod.delegate(
                record,
                original,
                reason,
                input_ids,
                attention_mask,
                *call_args,
                **kwargs,
            )
        return mod.run_accelerated(
            record,
            f"vit {kind}",
            run_fn,
            payload,
            input_ids,
            mod.return_model_output(config, kwargs),
        )

    return forward


def validate_text_setup(
    mod: Any,
    kind: str,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    cache_dir: str | Path | None,
    *,
    require_cap: Any = None,
) -> tuple[Any, Any]:
    if require_cap is not None:
        require_cap("vit")
    mod.load_options(args, options, *mod.HF_LOAD_OPTIONS, "attn_implementation")
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) not in TEXT_MODEL_TYPES[kind]:
        raise ValueError(f"expected model_type in {TEXT_MODEL_TYPES[kind]}")
    native = mod.ViTEngine.from_pretrained(
        mod.pretrained_reference(ref, model, options),
        cache_dir=cache_dir,
        tower="text",
    )
    check_kind = "siglip_text" if kind == "siglip_text" else "clip_text"
    mismatch = mod.vision_mismatch(check_kind, config, native.config)
    if mismatch is not None:
        native.close()
        raise ValueError(f"the native engine cannot follow this {mismatch}")
    if kind == "clip_text_proj" and not native.config.get("has_visual_proj"):
        native.close()
        raise ValueError("checkpoint lacks text_projection weights")
    return config, native


def load_companion_text(
    mod: Any,
    kind: str,
    model: Any,
    config: Any,
    ref: Any,
    cache_dir: str | Path | None,
    vision_native: Any,
) -> tuple[Any, Any, Any, bool] | None:
    """Load and validate a companion text tower for CLIP/SigLIP, or return None."""
    if not hasattr(model, "get_text_features") or getattr(model, "text_model", None) is None:
        return None
    try:
        text_native = mod.ViTEngine.from_pretrained(ref, cache_dir=cache_dir, tower="text")
    except TypeError:
        return None
    mismatch = mod.vision_mismatch(f"{kind}_text", config, text_native.config)
    if mismatch is not None:
        text_native.close()
        return None
    vision_native._companion = text_native
    branches = ("text_model", "text_projection") if kind == "clip" else ("text_model",)
    packed_text = mod.PackedModel(mod.torch_module(), model, branches)
    orig_text = model.get_text_features
    feature_output = "BaseModelOutputWithPooling" in str(
        signature(orig_text).return_annotation
    )
    return text_native, packed_text, orig_text, feature_output


def text_gate_prefix(
    mod: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    input_ids: Any,
    call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    on_host: bool = False,
) -> tuple[str | None, Any]:
    fn = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(fn) and fn():
        return "torch.compile active", None
    dtype = text_inference_dtype(torch, model, input_ids, mod.model_dtype)
    if dtype is None:
        return refused_context(model, "input_ids dtype, shape or inference context"), None
    if call_args:
        return "positional arguments after attention_mask", None
    expected_dev = torch.device("cpu") if on_host else mod.model_device(model)
    if input_ids.device != expected_dev:
        return "input_ids device differs from the model", None
    if not mod._text_options(config, kwargs):
        return f"text options {sorted(kwargs)}", None
    max_pos = int(native.config.get("max_pos", 0))
    if input_ids.shape[1] > max_pos:
        return f"sequence length {input_ids.shape[1]} exceeds max_pos={max_pos}", None
    return None, dtype


def format_text_output(
    outputs: Any,
    clip_mod_fn: Any,
    hidden: Any,
    pooled: Any,
    kind: str,
    return_dict: bool,
) -> Any:
    if kind == "clip_text_proj":
        return (
            clip_mod_fn().CLIPTextModelOutput(
                text_embeds=pooled, last_hidden_state=hidden
            )
            if return_dict
            else (pooled, hidden)
        )
    return (
        outputs.BaseModelOutputWithPooling(
            last_hidden_state=hidden, pooler_output=pooled
        )
        if return_dict
        else (hidden, pooled)
    )


def make_text_setup(
    mod: Any, kind: str, cache_dir: str | Path | None, *, require_cap: Any = None
) -> Any:
    def setup(
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
    ) -> Any:
        config, native = validate_text_setup(
            mod, kind, model, ref, args, options, cache_dir, require_cap=require_cap
        )
        torch = mod.torch_module()
        if require_cap is not None:
            mod.__dict__["torch"] = torch
        packed = mod.PackedModel(torch, model)
        fwd = mod._make_text_forward(
            model,
            config,
            native,
            packed,
            record,
            model.forward,
            kind,
            feature_output=False,
            full_tokens=True,
        )
        return native, {"forward": fwd}

    return setup


def install_vit(
    mod: Any,
    *,
    cache_dir: str | Path | None = None,
    extra_targets: tuple[Any, ...] = (),
) -> bool:
    """Install all Vision and Text ViT drop-in hooks plus backend photo targets."""
    return bool(
        mod._patches.install(
            *(
                (
                    "transformers",
                    cls,
                    "from_pretrained",
                    mod._patches.loader(mod._vision_setup(kind, cache_dir)),
                )
                for cls, kind in VISION_TARGETS
            ),
            *(
                (
                    "transformers",
                    cls,
                    "from_pretrained",
                    mod._patches.loader(mod._text_setup(kind, cache_dir)),
                )
                for cls, kind in TEXT_TARGETS
            ),
            *extra_targets,
            cache_dir=cache_dir,
        )
    )


def uninstall_vit(mod: Any) -> None:
    """Restore upstream vision loaders and detach photo hooks."""
    mod._patches.uninstall()
    mod._photo.detach("vit")
