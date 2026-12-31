# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for tinyfused bare-Metal ViT Engine.

Supports CLIP, SigLIP (with MAP head), DINOv2 (with LayerScale + bicubic pos_embed),
Depth-Anything-V2 (bare-Metal DPT neck + depth head), ViT, DINOv3, and ViTPose.
"""

from __future__ import annotations

import ctypes
import pathlib
import sys
from collections.abc import Mapping
from functools import wraps
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._vision import Ahead, PackedModel, vision_mismatch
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

from tinyfused_metal import load_library, shader_path
from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

from .. import _dropin, _photo
from .._dropin import (
    HF_LOAD_OPTIONS,
    ModelPatches,
    as_array,
    config_flag,
    delegate,
    inference_dtype,
    load_options,
    model_device,
    model_dtype,
    pretrained_reference,
    return_model_output,
    run_accelerated,
    torch_module,
)

_SELF = sys.modules[__name__]
_HERE = pathlib.Path(__file__).resolve().parent


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    lib = load_library("vit", lib_path=lib_path)
    _shared.bind_common_vit_lib(lib)
    lib.tf_vit_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.tf_vit_create.restype = ctypes.c_void_p
    lib.tf_vit_takes_lengths.argtypes = [ctypes.c_void_p]
    lib.tf_vit_takes_lengths.restype = ctypes.c_int
    tok_fwd = getattr(lib, "tf_vit_forward_tokens_i32", None)
    if tok_fwd is not None:
        i32p = ctypes.POINTER(ctypes.c_int32)
        fp = ctypes.POINTER(ctypes.c_float)
        tok_fwd.argtypes = [
            ctypes.c_void_p, i32p, i32p, i32p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            fp, fp, ctypes.POINTER(ctypes.c_double),
        ]
        tok_fwd.restype = ctypes.c_int
    return lib


class BareMetalViT(ViTEngineMixin, NativeCalls):
    """Unified zero-PyTorch bare-Metal Apple Silicon Vision Transformer Engine."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        layers_per_commit: int = -1,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.layers_per_commit = int(layers_per_commit)
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path else None)
        self._meta = _shared.read_vit_meta(self.tfw_path)
        self.config = self._meta["config"]
        self.arch = self._meta["arch"]
        self.model_id = self._meta["model_id"]

        common_msl = str(shader_path("tf_metal_common.metal", "vit")).encode()
        vit_msl = str(shader_path("tf_vit.metal", "vit")).encode()
        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_vit_create(
            common_msl, vit_msl, str(self.tfw_path).encode()
        )
        self._populate_vit_info()
        self.takes_lengths = self.is_text and bool(
            self._lib.tf_vit_takes_lengths(self._handle)
        )
        self.input_dtype: Any = None
        self._companion: BareMetalViT | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir: str | pathlib.Path,
        cache_dir: str | pathlib.Path | None = None,
        layers_per_commit: int = -1,
        *,
        dino_fp32: bool = False,
        tower: str = "vision",
    ) -> BareMetalViT:
        from tinyfused_metal.packers.vit import pack_vit_weights

        out_path = _shared.build_tfw_cache_path(
            model_id_or_dir,
            cache_dir,
            default_cache_dir,
            tower=tower,
            suffix=".fp32" if dino_fp32 else "",
        )
        tfw_path = pack_vit_weights(
            model_id_or_dir, out_path, dino_fp32=dino_fp32, tower=tower
        )
        return cls(tfw_path, layers_per_commit=layers_per_commit)

    @native_close
    def close(self) -> None:
        self._close_vit_handles()

    def __del__(self) -> None:
        self.close()

    def _commit_arg(self, layers_per_commit: int | None) -> int:
        return (
            self.layers_per_commit
            if layers_per_commit is None
            else int(layers_per_commit)
        )

    @native_call
    def forward_pixel_values(
        self,
        pixel_values: np.ndarray,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        layers_per_commit: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run on exact HF NCHW float32 `pixel_values` of shape [B, 3, H, W]."""
        return self._forward_pixel_values_host(
            pixel_values,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=self._commit_arg(layers_per_commit),
        )

    @native_call
    def forward_input_ids(
        self,
        input_ids: np.ndarray,
        pool_indices: np.ndarray | None = None,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        layers_per_commit: int | None = None,
        lengths: np.ndarray | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run a CLIP/SigLIP text tower on int32 token IDs of shape [B, S]."""
        return self._forward_input_ids_host(
            input_ids,
            pool_indices,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=self._commit_arg(layers_per_commit),
            lengths=lengths,
            pass_lengths=True,
        )

    @native_call
    def forward_rgb_u8(
        self,
        rgb_u8: np.ndarray,
        target_size: tuple[int, int] | None = None,
        l2_normalize: bool = False,
        return_tokens: bool = False,
        layers_per_commit: int | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Run directly on raw uint8 RGB [B, H_in, W_in, 3] with fused GPU resize+normalize+patch."""
        return self._forward_rgb_u8_host(
            rgb_u8,
            target_size,
            l2_normalize=l2_normalize,
            return_tokens=return_tokens,
            control_arg=self._commit_arg(layers_per_commit),
        )


ViTEngine = BareMetalViT
_patches = ModelPatches("vit")
_modeling_outputs = _shared.modeling_outputs
_clip_mod = _shared.clip_mod
_vision_shape = _shared.vision_shape
_fixed_image_size = _shared.fixed_image_size


def _vision_options(config: Any, options: Mapping[str, Any]) -> bool:
    return _shared.vision_options(config_flag, config, options)


def _text_options(config: Any, options: Mapping[str, Any]) -> bool:
    return _shared.text_options(config_flag, config, options)


def _vision_output(
    native: Any,
    torch: Any,
    pixels: Any,
    pixel_values: Any,
    dtype: Any,
    kind: str,
    feature_output: bool,
    return_dict: bool,
    model: Any = None,
) -> Any:
    return _shared.format_vision_output(
        torch,
        _modeling_outputs(),
        lambda rt: native.forward_pixel_values(pixels, return_tokens=True)
        if rt
        else native.forward_pixel_values(pixels),
        getattr(pixel_values, "device", None),
        dtype,
        kind,
        feature_output,
        return_dict,
        model,
    )


def _text_inference_dtype(torch: Any, model: Any, input_ids: Any) -> Any:
    return _shared.text_inference_dtype(torch, model, input_ids, model_dtype)


class _Texts(NamedTuple):
    """A batch of texts on the host, as the native pass takes it."""

    ids: np.ndarray
    pool: np.ndarray | None
    lengths: np.ndarray | None
    dtype: Any

    def same(self, other: _Texts) -> bool:
        return self.dtype == other.dtype and all(
            (a is None) == (b is None) and (a is None or np.array_equal(a, b))
            for a, b in zip(self[:3], other[:3])
        )


class _LastTexts:
    """The outputs for the texts of the last call."""

    _MOST_VALUES = 1 << 22

    def __init__(self) -> None:
        self._last: tuple[_Texts, Any, tuple[Any, ...]] | None = None

    def find(self, texts: _Texts, device: Any) -> tuple[Any, ...] | None:
        last = self._last
        if last is None or last[1] != device or not texts.same(last[0]):
            return None
        return tuple(x.clone() for x in last[2])

    def keep(self, texts: _Texts, device: Any, values: tuple[Any, ...]) -> None:
        if sum(x.numel() for x in values) <= self._MOST_VALUES:
            self._last = (texts, device, tuple(x.clone() for x in values))


def _read_mask(
    torch: Any, input_ids: Any, attention_mask: Any
) -> tuple[Any, Any, str | None]:
    ids = input_ids.detach()
    if attention_mask is None:
        return ids.cpu().numpy(), None, None
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.shape != input_ids.shape
        or attention_mask.device != input_ids.device
    ):
        return None, None, "attention_mask shape or device mismatch"
    mask = attention_mask.detach()
    if mask.dtype == ids.dtype:
        ids, mask = torch.stack((ids, mask)).cpu().numpy()
    else:
        ids = ids.cpu().numpy()
        mask = (mask.float() if mask.dtype is torch.bfloat16 else mask).cpu().numpy()
    if not ((mask == 0) | (mask == 1)).all():
        return None, None, "non-binary attention_mask"
    return ids, mask != 0, None


def _check_causal_mask(mask: Any, pool: Any, full_tokens: bool) -> tuple[Any, str | None]:
    if not mask[:, 0].all() or (mask[:, 1:] & ~mask[:, :-1]).any():
        return None, "non-right-padded attention_mask"
    if full_tokens:
        return mask.sum(axis=1).astype(np.int32), None
    if not mask[np.arange(len(mask)), pool].all():
        return None, "EOS token is masked out"
    return None, None


def _text_lengths(
    native: BareMetalViT, mask: Any, pool: Any, full_tokens: bool
) -> tuple[Any, str | None]:
    if mask is None or mask.all():
        return None, None
    if not native.config.get("is_causal", 0) or (
        full_tokens and not native.takes_lengths
    ):
        return None, "masked tokens in full/bidirectional text"
    return _check_causal_mask(mask, pool, full_tokens)


def _text_gate(
    model: Any,
    config: Any,
    native: BareMetalViT,
    input_ids: Any,
    attention_mask: Any,
    call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    full_tokens: bool,
    need_pool_idx: bool = False,
    on_host: bool = False,
) -> tuple[str | None, _Texts | None]:
    torch = torch_module()
    reason, dtype = _shared.text_gate_prefix(
        _SELF, torch, model, config, native, input_ids, call_args, kwargs, on_host=on_host
    )
    if reason is not None:
        return reason, None
    ids, mask, reason = _read_mask(torch, input_ids, attention_mask)
    if reason is not None:
        return reason, None
    pool = None
    if native.config.get("is_causal", 0) and (need_pool_idx or mask is not None):
        eos = int(native.config.get("eos_token_id", 2))
        pool = (ids if eos == 2 else ids == eos).argmax(axis=-1).astype(np.int32)
    if ids.size and not 0 <= ids.min() <= ids.max() < native.config["vocab_size"]:
        return "tokens outside the vocabulary", None
    lengths, reason = _text_lengths(native, mask, pool, full_tokens)
    return reason, _Texts(np.array(ids, dtype=np.int32, order="C"), pool, lengths, dtype)


def _text_values(
    native: BareMetalViT, texts: _Texts, device: Any, kind: str, need_tokens: bool
) -> tuple[Any, ...]:
    torch = torch_module()
    res = native.forward_input_ids(
        texts.ids, texts.pool, return_tokens=need_tokens, lengths=texts.lengths
    )
    values: list[Any] = list(res) if need_tokens else [res]
    if kind == "clip_text":
        values[0] = values[1][np.arange(len(texts.ids)), texts.pool]
    return tuple(torch.as_tensor(x, device=device, dtype=texts.dtype) for x in values)


def _text_output(
    native: BareMetalViT,
    texts: _Texts,
    last: _LastTexts,
    device: Any,
    kind: str,
    feature_output: bool,
    return_dict: bool,
) -> Any:
    need_tokens = kind in {"clip_text", "clip_text_proj", "siglip_text"} or feature_output
    values = last.find(texts, device)
    if values is None:
        values = _text_values(native, texts, device, kind, need_tokens)
        last.keep(texts, device, values)
    if not need_tokens:
        return values[0]
    pooled, hidden = values
    return _shared.format_text_output(
        _modeling_outputs(), _clip_mod, hidden, pooled, kind, return_dict
    )


class _Encoder:
    """Host-memory text encoder for zero-shot image classification pipelines."""

    def __init__(self, config: Any, native: BareMetalViT, packed: PackedModel) -> None:
        self._config, self._native, self._packed = config, native, packed
        self._last: tuple[_Texts, Any] | None = None

    def ask(self, model: Any, tokens: Mapping[str, Any]) -> _Texts | None:
        names = "input_ids", "attention_mask"
        others = {key: value for key, value in tokens.items() if key not in names}
        ids, mask = map(tokens.get, names)
        reason, texts = _text_gate(
            model, self._config, self._native, ids, mask, (), others,
            full_tokens=False, on_host=True,
        )
        return texts if reason is None and self._packed.unchanged(model) else None

    def features(self, model: Any, texts: _Texts) -> Any:
        last = self._last
        if last is None or not texts.same(last[0]):
            rows = torch_module().from_numpy(
                self._native.forward_input_ids(texts.ids, texts.pool, lengths=texts.lengths)
            )
            last = texts, rows / rows.norm(dim=-1, keepdim=True)
        if not self._packed.unchanged(model):
            raise RuntimeError("layers, config, or weights changed during native execution")
        self._last = last
        return last[1]


def _make_text_forward(
    model: Any,
    config: Any,
    native: BareMetalViT,
    packed: PackedModel,
    record: dict[str, Any],
    original: Any,
    kind: str,
    *,
    feature_output: bool,
    full_tokens: bool,
) -> Any:
    need_pool_idx = kind == "clip_text"
    last = _LastTexts()
    return _shared.make_text_forward_wrapper(
        _SELF,
        model,
        config,
        packed,
        record,
        original,
        kind,
        lambda ids, mask, args, kw: _text_gate(
            model, config, native, ids, mask, args, kw,
            full_tokens=full_tokens, need_pool_idx=need_pool_idx,
        ),
        lambda texts, ids, rd: _text_output(
            native, texts, last, ids.device, kind, feature_output, rd
        ),
    )


def _attach_companion_text(
    kind: str,
    model: Any,
    config: Any,
    ref: Any,
    cache_dir: str | Path | None,
    record: dict[str, Any],
    vision_native: BareMetalViT,
) -> tuple[dict[str, Any], _Encoder | None]:
    loaded = _shared.load_companion_text(
        _SELF, kind, model, config, ref, cache_dir, vision_native
    )
    if loaded is None:
        return {}, None
    text_native, packed_text, orig_text, feature_output = loaded
    txt_fwd = _make_text_forward(
        model, config, text_native, packed_text, record, orig_text, kind,
        feature_output=feature_output, full_tokens=feature_output,
    )
    encoder = _Encoder(config, text_native, packed_text) if kind == "clip" else None
    return {"get_text_features": txt_fwd}, encoder


def _text_setup(kind: str, cache_dir: str | Path | None) -> Any:
    return _shared.make_text_setup(_SELF, kind, cache_dir)


def _vision_gate(
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    fixed_size: Any,
    pixel_values: Any,
    call_args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> str | None:
    return _shared.vision_gate(
        _SELF, torch, model, config, native, fixed_size, pixel_values, call_args, kwargs
    )


def _load_vision(
    kind: str,
    model: Any,
    reference: Any,
    cache_dir: str | Path | None,
    record: dict[str, Any],
) -> BareMetalViT:
    dtype_at_load = model_dtype(model) if kind == "dinov2" else None
    native = BareMetalViT.from_pretrained(
        reference,
        cache_dir=cache_dir,
        dino_fp32=kind == "dinov2" and dtype_at_load == torch_module().float32,
    )
    if kind == "dinov2" and getattr(native, "arch", None) == "dinov2":
        native.input_dtype = dtype_at_load
        record["precision"] = "fp32" if native.config.get("dino_fp32") else "mixed"
    return native


def _make_vision_forward(
    kind: str,
    model: Any,
    config: Any,
    native: BareMetalViT,
    packed: PackedModel,
    fixed_size: Any,
    original: Any,
    method: str,
    feature_output: bool,
    record: dict[str, Any],
) -> Any:
    @wraps(original)
    def forward(pixel_values: Any = None, *call_args: Any, **kwargs: Any) -> Any:
        torch = torch_module()
        reason = _vision_gate(
            torch, model, config, native, fixed_size, pixel_values, call_args, kwargs
        )
        if reason is None and not packed.unchanged(model):
            reason = "layers or weights changed after loading"
        if reason is not None:
            return delegate(
                record, original, reason, pixel_values, *call_args, **kwargs
            )
        dtype = inference_dtype(torch, model, pixel_values)
        pixels = np.asarray(as_array(pixel_values))
        return run_accelerated(
            record,
            f"vit {method}",
            _vision_output,
            native,
            torch,
            pixels,
            pixel_values,
            dtype,
            kind,
            feature_output,
            return_model_output(config, kwargs),
            model,
        )

    return forward


def _attach_photo_ahead(
    kind: str,
    model: Any,
    config: Any,
    native: BareMetalViT,
    packed: PackedModel,
    fixed_size: Any,
    method: str,
    record: dict[str, Any],
    texts: Any,
) -> None:
    if texts is None and kind not in {"vit_cls", "vit", "dinov2", "dinov3_vit"}:
        return

    def gate(m: Any, pv: Any) -> bool | str:
        return _vision_gate(torch_module(), m, config, native, fixed_size, pv, (), {}) or True

    def run(pixels: Any) -> Any:
        if kind in {"vit_cls", "clip"}:
            return torch_module().from_numpy(native.forward_pixel_values(pixels.numpy()))
        return torch_module().from_numpy(
            native.forward_pixel_values(pixels.numpy(), return_tokens=True)[1]
        )

    ahead = Ahead(_dropin, record, f"vit {method}", gate, packed, run)
    _photo.attach_to("vit", _load_lib, wide=True, texts=texts)(model, record, ahead)


def _vision_setup(kind: str, cache_dir: str | Path | None) -> Any:
    def setup(
        model: Any,
        ref: Any,
        args: tuple[Any, ...],
        options: dict[str, Any],
        record: dict[str, Any],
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
            _SELF, kind, model, ref, args, options, cache_dir, record
        )
        forward = _make_vision_forward(
            kind, model, config, native, packed, fixed_size, original, method, feature_output, record
        )
        methods: dict[str, Any] = {method: forward}
        texts = None
        if features:
            more, texts = _attach_companion_text(
                kind, model, config, resolved_ref, cache_dir, record, native
            )
            methods.update(more)
        _attach_photo_ahead(kind, model, config, native, packed, fixed_size, method, record, texts)
        return native, methods

    return setup


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Accelerate supported vision & dual-encoder checkpoints exposed by Transformers."""
    return _shared.install_vit(
        _SELF,
        cache_dir=cache_dir,
        extra_targets=_photo.targets(
            "ImageClassificationPipeline",
            "ImageFeatureExtractionPipeline",
            "ZeroShotImageClassificationPipeline",
        ),
    )


def uninstall() -> None:
    """Restore the upstream vision loaders and models."""
    _shared.uninstall_vit(_SELF)
