# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for Hugging Face Swin Transformer and SegFormer models."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial, wraps
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

from ._torch_state import fp16_only, refused_context, supports_device
from ._vision import Ahead, PackedModel, SwinWindows, run_packed
from ._vision_dropin_common import vision_config_mismatch

_CLS_SPECS: dict[str, tuple[str, bool, str]] = {
    "SwinForImageClassification": (
        "swin",
        True,
        "transformers.models.swin.modeling_swin",
    ),
    "SwinModel": (
        "swin",
        False,
        "transformers.models.swin.modeling_swin",
    ),
    "SegformerForSemanticSegmentation": (
        "segformer",
        True,
        "transformers.models.segformer.modeling_segformer",
    ),
}

_ALL_CLASSES: tuple[str, ...] = (
    "SwinForImageClassification",
    "SwinModel",
    "SegformerForSemanticSegmentation",
    "AutoModelForImageClassification",
    "AutoModelForSemanticSegmentation",
    "AutoModel",
)

_SWIN_CLS_ARGS = frozenset({
    "pixel_values", "head_mask", "labels", "output_attentions",
    "output_hidden_states", "interpolate_pos_encoding", "return_dict",
})
_SWIN_BASE_ARGS = frozenset({
    "pixel_values", "bool_masked_pos", "head_mask", "output_attentions",
    "output_hidden_states", "interpolate_pos_encoding", "return_dict",
})
_SEG_ARGS = frozenset({
    "pixel_values", "labels", "output_attentions",
    "output_hidden_states", "return_dict",
})


@dataclass(frozen=True)
class _SwinSegSpec:
    cls_name: str
    model_type: str
    is_head: bool
    allowed_args: frozenset[str]


def _is_supported_class(model: Any) -> bool:
    cls = type(model)
    entry = _CLS_SPECS.get(cls.__name__)
    return entry is not None and cls.__module__ == entry[2]


def _spec_for(model: Any) -> _SwinSegSpec:
    cls = type(model)
    entry = _CLS_SPECS.get(cls.__name__)
    if entry is None or cls.__module__ != entry[2]:
        raise ValueError(f"unsupported Swin/SegFormer class {cls.__name__}")
    mtype, is_head, _ = entry
    if mtype == "segformer":
        allowed = _SEG_ARGS
    else:
        allowed = _SWIN_CLS_ARGS if is_head else _SWIN_BASE_ARGS
    return _SwinSegSpec(cls.__name__, mtype, is_head, allowed)


def _config_mismatch(
    config: Any, packed: Mapping[str, Any], spec: _SwinSegSpec
) -> str | None:
    def _extra() -> dict[str, tuple[Any, Any]]:
        extra: dict[str, tuple[Any, Any]] = {}
        if spec.model_type == "swin":
            extra["patch_size"] = (
                int(getattr(config, "patch_size", 4)),
                int(packed.get("patch_size", -1)),
            )
            extra["window_size"] = (
                int(getattr(config, "window_size", 7)),
                int(packed.get("window_size", -1)),
            )
            extra["embed_dim"] = (
                int(getattr(config, "embed_dim", 96)),
                int(packed.get("embed_dim", -1)),
            )
        else:
            extra["hidden_sizes"] = (
                [int(x) for x in getattr(config, "hidden_sizes", ())],
                [int(x) for x in packed.get("hidden_sizes", ())],
            )
            extra["sr_ratios"] = (
                [int(x) for x in getattr(config, "sr_ratios", ())],
                [int(x) for x in packed.get("sr_ratios", ())],
            )
        if spec.is_head:
            extra["num_classes"] = (
                int(getattr(config, "num_labels", 0)),
                int(packed.get("num_classes", -1)),
            )
        return extra

    return vision_config_mismatch(config, packed, spec.model_type, _extra)


def _bind_forward_args(
    sig: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any], allowed: frozenset[str]
) -> dict[str, Any] | str:
    if not args and len(kwargs) == 1 and "pixel_values" in kwargs:
        return {"pixel_values": kwargs["pixel_values"]}
    if len(args) == 1 and not kwargs:
        return {"pixel_values": args[0]}
    try:
        bound = sig.bind(*args, **kwargs)
    except TypeError:
        return "forward arguments do not match expected signature"
    bound.apply_defaults()
    arguments: dict[str, Any] = dict(bound.arguments)
    for name, param in sig.parameters.items():
        if param.kind == Parameter.VAR_KEYWORD:
            extra_kw = arguments.pop(name, None)
            if isinstance(extra_kw, Mapping):
                arguments.update(extra_kw)
    extra = set(arguments.keys()) - allowed
    if extra:
        return f"unsupported forward options {sorted(extra)}"
    return arguments


def _option_gate(hooks: Any, bound: Mapping[str, Any], config: Any) -> str | None:
    if bound.get("labels") is not None:
        return "labels require original"
    if bound.get("head_mask") is not None:
        return "head_mask requires original"
    if bound.get("bool_masked_pos") is not None:
        return "bool_masked_pos requires original"
    if hooks.config_flag(bound, config, "output_attentions"):
        return "output_attentions=True"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    return None


def _resolve_num_channels(config: Any) -> int | None:
    try:
        raw = getattr(config, "num_channels", 3)
        if isinstance(raw, bool):
            return None
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def _spatial_gate(spec: _SwinSegSpec, config: Any, h: int, w: int) -> str | None:
    if spec.model_type == "swin":
        try:
            raw_ps = getattr(config, "patch_size", 4)
            raw_ws = getattr(config, "window_size", 7)
            if isinstance(raw_ps, bool) or isinstance(raw_ws, bool):
                return "invalid Swin patch_size or window_size"
            ps = int(raw_ps)
            ws = int(raw_ws)
        except (TypeError, ValueError, OverflowError):
            return "invalid Swin patch_size or window_size"
        if ps <= 0 or ws <= 0 or h < ps * ws or w < ps * ws or (h % ps) != 0 or (w % ps) != 0:
            return f"Swin spatial size {(h, w)} requires multiples of patch_size={ps} >= {ps * ws}"
        depths = getattr(config, "depths", None)
        if depths and -(-(min(h, w) // ps) >> (len(depths) - 1)) < ws:
            return f"Swin spatial size {(h, w)} leaves less than a window in the last stage"  # an error in the original
        return None
    if h < 32 or w < 32 or (h % 32) != 0 or (w % 32) != 0:
        return f"SegFormer spatial size {(h, w)} requires multiples of 32"
    return None


def _input_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    spec: _SwinSegSpec,
    pixel_values: Any,
    first_param: Any = None,
    device_type: str = "cuda",
) -> Any:
    if pixel_values is None:
        return "pixel_values is None"
    dtype = hooks.inference_dtype(torch, model, pixel_values)
    if dtype is None:
        return refused_context(model, "pixel_values dtype, layout, or inference context")
    if dtype != torch.float16:
        return f"{fp16_only(dtype)} ({dtype} != float16)"
    dev = first_param.device if first_param is not None else hooks.model_device(model)
    if pixel_values.device != dev or not supports_device(dev, device_type):
        return f"requires {device_type.upper()} device 0 placement"
    if pixel_values.ndim != 4 or int(pixel_values.shape[0]) <= 0:
        return f"unsupported pixel_values shape {tuple(pixel_values.shape)}"
    expected_c = _resolve_num_channels(config)
    if expected_c is None:
        return "invalid config num_channels"
    if int(pixel_values.shape[1]) != expected_c:
        return f"channel count mismatch {int(pixel_values.shape[1])}"
    return _spatial_gate(spec, config, int(pixel_values.shape[2]), int(pixel_values.shape[3])) or dtype


def _run_native(
    run: Callable[[Any], Any], pixel_values: Any, spec: _SwinSegSpec, return_dict: bool, out_mod: Any
) -> Any:
    if spec.model_type == "segformer":
        logits = run(pixel_values)
        if not return_dict:
            return (logits,)
        return out_mod.SemanticSegmenterOutput(loss=None, logits=logits, hidden_states=None, attentions=None)

    out = run(pixel_values)
    if spec.is_head:
        if not return_dict:
            return (out,)
        return out_mod.SwinImageClassifierOutput(loss=None, logits=out, hidden_states=None, attentions=None)
    pooled = out.mean(dim=1)
    if not return_dict:
        return (out, pooled)
    return out_mod.SwinModelOutput(
        last_hidden_state=out, pooler_output=pooled, hidden_states=None, attentions=None, reshaped_hidden_states=None
    )


def _prepare_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    fwd_sig: Any,
    spec: _SwinSegSpec,
    first_param: Any,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
    device_type: str = "cuda",
) -> tuple[Any, bool] | str:
    bound = _bind_forward_args(fwd_sig, call_args, call_kwargs, spec.allowed_args)
    if isinstance(bound, str):
        return bound
    if err := _option_gate(hooks, bound, config):
        return err
    pixel_values = bound.get("pixel_values")
    checked = _input_gate(
        hooks, torch, model, config, spec, pixel_values, first_param, device_type
    )
    if isinstance(checked, str):
        return checked
    return pixel_values, hooks.return_model_output(config, bound)


def _patches(pixels: Any, patch: int) -> tuple[int, int]:
    return pixels.shape[2] // patch, pixels.shape[3] // patch


def _refusal(windows: SwinWindows, patch: int, has_room: Callable[[Any], bool] | None, pixels: Any) -> str | None:
    """What keeps photos from the kernels that the arguments of the call do not show."""
    if not windows.as_loaded(*_patches(pixels, patch)):
        return "windows that a smaller photo has changed"
    if has_room is not None and not has_room(pixels):
        return "no memory on the GPU for this batch"
    return None


def _setup(
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    model: Any,
    _ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    device_type: str = "cuda",
    attached: Callable[..., None] | None = None,
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
    spec = _spec_for(model)
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("model has no config")

    native = engine_cls.from_model(model, cache_dir=cache_dir)
    try:
        mismatch = _config_mismatch(config, native.config, spec)
        if mismatch is not None:
            raise ValueError(f"unsupported Swin/SegFormer config: {mismatch}")

        torch = hooks.torch_module()
        out_mod = importlib.import_module(
            "transformers.modeling_outputs"
            if spec.model_type == "segformer"
            else "transformers.models.swin.modeling_swin"
        )
        windows, patch = SwinWindows(model, config.depths), getattr(config, "patch_size", 1)  # SegFormer has no windows
        packed = (
            PackedModel(torch, model, ignored=SwinWindows.NAMES)
            if "ignored" in signature(PackedModel).parameters
            else PackedModel(torch, model)
        )
        first_param = next(model.parameters(), None)
        original = model.forward
        fwd_sig = signature(original)
        record.update(
            arch=spec.model_type,
            model_class=spec.cls_name,
            precision="fp16",
            effective_precision="fp16",
        )
        where = f"swin_segformer {spec.cls_name}.forward"
        refusal = partial(_refusal, windows, patch, getattr(native, "has_room", None))

        def prepare(model: Any, call_args: tuple[Any, ...], call_kwargs: Mapping[str, Any]) -> tuple[Any, bool] | str:
            prepared = _prepare_call(hooks, torch, model, config, fwd_sig, spec, first_param, call_args, call_kwargs, device_type)
            return prepared if isinstance(prepared, str) else refusal(prepared[0]) or prepared

        def gate(model: Any, pixels: Any) -> bool | str:
            prepared = prepare(model, (), {"pixel_values": pixels})
            return prepared if isinstance(prepared, str) else prepared[1]

        def leave(pixels: Any) -> None:
            windows.fit(*_patches(pixels, patch))

        native_run = native.forward_segformer_device if spec.model_type == "segformer" else native.forward_swin_device
        ahead = Ahead(hooks, record, where, gate, packed, native_run, lambda pixels: refusal(pixels) is None, leave)

        @wraps(original)
        def forward(*call_args: Any, **call_kwargs: Any) -> Any:
            begun = ahead.begun(call_args, call_kwargs)
            prepared = prepare(model, call_args, call_kwargs) if begun is None else begun
            if isinstance(prepared, str):
                return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
            pixel_values, ret_dict = prepared
            run = partial(_run_native, ahead.output, pixel_values, spec, ret_dict, out_mod)
            answer = run_packed(hooks, record, where, packed, model, run, original, call_args, call_kwargs, begun is not None)
            leave(pixel_values)
            return answer

        if attached is not None:
            attached(model, record, ahead)
        return native, {"forward": forward}
    except BaseException:
        native.close()
        raise


def install(
    hooks: Any,
    patches: Any,
    engine_cls: Any,
    *,
    cache_dir: str | Path | None = None,
    device_type: str = "cuda",
    attached: Callable[..., None] | None = None,
    more: Iterable[tuple[str, str, str, Any]] = (),
) -> bool:
    """Install drop-in HF Swin and SegFormer hooks on transformers loaders."""

    def setup(model: Any, ref: Any, args: Any, options: Any, record: Any) -> Any:
        return _setup(
            hooks, engine_cls, cache_dir, model, ref, args, options, record, device_type, attached
        )

    loader = patches.loader(
        setup,
        matches=lambda model, _ref: _is_supported_class(model),
    )
    return bool(
        patches.install(
            *(("transformers", cls, "from_pretrained", loader) for cls in _ALL_CLASSES),
            *more,
            cache_dir=cache_dir,
        )
    )
