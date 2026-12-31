# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for Hugging Face AST (Audio Spectrogram Transformer) models."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

from . import _ast_input, _sound_files
from ._torch_state import refused_context, supports_device
from ._vision import PackedModel

_AST_MODULE = "transformers.models.audio_spectrogram_transformer.modeling_audio_spectrogram_transformer"

_ALL_CLASSES: tuple[str, ...] = (
    "ASTModel",
    "ASTForAudioClassification",
    "AutoModel",
    "AutoModelForAudioClassification",
)

_BASE_FORWARD_ARGS = frozenset(
    {
        "input_values",
        "head_mask",
        "attention_mask",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)
_CLS_FORWARD_ARGS = _BASE_FORWARD_ARGS | frozenset({"labels"})


@dataclass(frozen=True)
class _AstSpec:
    cls_name: str
    is_classifier: bool
    allowed_args: frozenset[str]


def _is_supported_class(model: Any) -> bool:
    cls = type(model)
    return cls.__module__ == _AST_MODULE and cls.__name__ in (
        "ASTModel",
        "ASTForAudioClassification",
    )


def _model_spec(model: Any) -> _AstSpec:
    if not _is_supported_class(model):
        raise ValueError(f"unsupported AST class {type(model).__name__}")
    is_cls = type(model).__name__ == "ASTForAudioClassification"
    return _AstSpec(
        cls_name=type(model).__name__,
        is_classifier=is_cls,
        allowed_args=_CLS_FORWARD_ARGS if is_cls else _BASE_FORWARD_ARGS,
    )


def _config_mismatch(
    config: Any, packed: Mapping[str, Any], is_classifier: bool
) -> str | None:
    """Compare live HF ASTConfig against packed engine metadata (W6 fail-closed)."""
    if getattr(config, "model_type", None) != "audio-spectrogram-transformer":
        return f"model_type={getattr(config, 'model_type', None)!r}"
    if getattr(config, "pruned_heads", None):
        return "pruned_heads"
    if not bool(getattr(config, "qkv_bias", True)):
        return "qkv_bias=False"
    checks: dict[str, tuple[Any, Any]] = {
        "hidden_act": (str(getattr(config, "hidden_act", "gelu")).lower(), "gelu"),
        "hidden_size": (getattr(config, "hidden_size", None), int(packed["d_model"])),
        "num_hidden_layers": (
            getattr(config, "num_hidden_layers", None),
            int(packed["num_layers"]),
        ),
        "num_attention_heads": (
            getattr(config, "num_attention_heads", None),
            int(packed["num_heads"]),
        ),
        "intermediate_size": (
            getattr(config, "intermediate_size", None),
            int(packed["mlp_dim"]),
        ),
        "patch_size": (getattr(config, "patch_size", None), int(packed["patch_h"])),
        "frequency_stride": (
            getattr(config, "frequency_stride", None),
            int(packed["stride_h"]),
        ),
        "time_stride": (
            getattr(config, "time_stride", None),
            int(packed["stride_w"]),
        ),
        "max_length": (
            getattr(config, "max_length", None),
            int(packed["max_length"]),
        ),
        "num_mel_bins": (
            getattr(config, "num_mel_bins", None),
            int(packed["num_mel_bins"]),
        ),
        "layer_norm_eps": (
            float(getattr(config, "layer_norm_eps", 1e-12)),
            float(packed["ln_eps"]),
        ),
    }
    if is_classifier:
        checks["has_head"] = (1, int(packed.get("has_head", 0)))
        checks["has_head_ln"] = (1, int(packed.get("has_head_ln", 0)))
        checks["num_labels"] = (
            getattr(config, "num_labels", None),
            int(packed.get("num_classes", 0)),
        )
    return next((k for k, (live, used) in checks.items() if live != used), None)


def _bind_forward_args(
    sig: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any], allowed: frozenset[str]
) -> dict[str, Any] | str:
    """Bind positional & keyword args against the upstream forward signature (W5)."""
    if not kwargs and len(args) == 1:
        return {"input_values": args[0]}
    if not args and len(kwargs) == 1 and "input_values" in kwargs:
        return {"input_values": kwargs["input_values"]}
    try:
        bound = sig.bind(*args, **kwargs)
    except TypeError:
        return "forward arguments do not match expected signature"
    bound.apply_defaults()
    merged = dict(bound.arguments)
    for name, param in sig.parameters.items():
        if param.kind == Parameter.VAR_KEYWORD:
            merged.update(merged.pop(name, ()))
    extra = set(merged.keys()) - allowed
    if extra:
        return f"unsupported forward options {sorted(extra)}"
    return merged


def _option_gate(hooks: Any, bound: Mapping[str, Any], config: Any) -> str | None:
    if bound.get("head_mask") is not None:
        return "head_mask requires original"
    if bound.get("attention_mask") is not None:
        return "attention_mask requires original"
    if bound.get("labels") is not None:
        return "classification loss labels require original"
    if hooks.config_flag(bound, config, "output_attentions"):
        return "output_attentions=True"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    return None


def _input_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    packed_cfg: Mapping[str, Any],
    input_values: Any,
) -> Any:
    if input_values is None:
        return "input_values is None"
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and getattr(compiler, "is_compiling", lambda: False)():
        return "torch.compile active"
    dtype = hooks.inference_dtype(torch, model, input_values)
    if dtype is None:
        return refused_context(model, "input_values dtype, layout, or inference context")
    dev = hooks.model_device(model)
    target = "mps" if getattr(hooks, "_BACKEND", "cuda") == "metal" else "cuda"
    if input_values.device != dev or not supports_device(dev, target):
        return f"requires {target.upper()} device placement"
    if input_values.ndim != 3 or input_values.shape[0] <= 0:
        return f"unsupported input_values shape {tuple(input_values.shape)}"
    exp_t = int(packed_cfg["max_length"])
    exp_f = int(packed_cfg["num_mel_bins"])
    if int(input_values.shape[1]) != exp_t or int(input_values.shape[2]) != exp_f:
        return f"input_values shape {tuple(input_values.shape[1:])} != {(exp_t, exp_f)}"
    return dtype


def _s1_reason(batch: int, dtype: Any, torch: Any, packed_cfg: Mapping[str, Any]) -> str | None:
    """Return a delegation reason if this shape is gated under S1, else None."""
    del batch, dtype, torch, packed_cfg
    return None


def _run_native(
    native: Any,
    input_values: Any,
    dtype: Any,
    spec: _AstSpec,
    return_dict: bool,
    outputs: Any,
) -> Any:
    if spec.is_classifier:
        logits = native.forward_ast_device(
            input_values, transpose_tf=True, return_backbone=False, out_dtype=dtype
        )
        if logits.dtype != dtype:
            logits = logits.to(dtype=dtype)
        if not return_dict:
            return (logits,)
        return outputs.SequenceClassifierOutput(
            loss=None, logits=logits, hidden_states=None, attentions=None
        )

    lhs, pool = native.forward_ast_device(
        input_values, transpose_tf=True, return_backbone=True, out_dtype=dtype
    )
    if lhs.dtype != dtype:
        lhs = lhs.to(dtype=dtype)
    if pool.dtype != dtype:
        pool = pool.to(dtype=dtype)
    if not return_dict:
        return (lhs, pool)
    return outputs.BaseModelOutputWithPooling(
        last_hidden_state=lhs,
        pooler_output=pool,
        hidden_states=None,
        attentions=None,
    )


def _prepare_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    packed: PackedModel,
    fwd_sig: Any,
    spec: _AstSpec,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
) -> tuple[Any, Any, bool] | str:
    bound = _bind_forward_args(fwd_sig, call_args, call_kwargs, spec.allowed_args)
    if isinstance(bound, str):
        return bound
    if err := _option_gate(hooks, bound, config):
        return err
    input_values: Any = bound.get("input_values")
    dtype = _input_gate(hooks, torch, model, native.config, input_values)
    if isinstance(dtype, str):
        return dtype
    if gate_reason := _s1_reason(int(input_values.shape[0]), dtype, torch, native.config):
        return gate_reason
    if not packed.unchanged(model):
        return "layers, config, or weights changed after loading"
    return input_values, dtype, hooks.return_model_output(config, bound)


def _setup(
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    in_use: Any,
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    spec = _model_spec(model)
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("model has no config")

    source = hooks.pretrained_reference(ref, model, options)
    native = engine_cls.from_pretrained_ast(source, cache_dir=cache_dir)
    mismatch = _config_mismatch(config, native.config, spec.is_classifier)
    if mismatch is not None:
        native.close()
        raise ValueError(f"unsupported AST config: {mismatch}")

    torch = hooks.torch_module()
    outputs = importlib.import_module("transformers.modeling_outputs")
    packed = PackedModel(torch, model)
    original = model.forward
    fwd_sig = signature(original)
    record.update(
        arch="ast",
        model_class=spec.cls_name,
        precision="fp16",
        effective_precision="fp16",
    )

    reads_waves = getattr(engine_cls, "reads_waves", False)
    if reads_waves:
        _ast_input.attach(native, model, in_use)

    @wraps(original)
    def forward(*call_args: Any, **call_kwargs: Any) -> Any:
        prepared = _prepare_call(
            hooks, torch, model, config, native, packed, fwd_sig, spec, call_args, call_kwargs
        )
        if isinstance(prepared, str):
            return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
        input_values, dtype, ret_dict = prepared
        if reads_waves:
            _ast_input.used(native)
        return hooks.run_accelerated(
            record,
            f"audio_ext {spec.cls_name}.forward",
            _run_native,
            native,
            input_values,
            dtype,
            spec,
            ret_dict,
            outputs,
        )

    return native, {"forward": forward}


def install(
    hooks: Any,
    patches: Any,
    engine_cls: Any,
    *,
    cache_dir: str | Path | None = None,
) -> bool:
    """Patch HF AST ``from_pretrained`` loaders."""
    loader = patches.loader(
        lambda model, ref, args, options, record: _setup(
            hooks, engine_cls, cache_dir, model, ref, args, options, record, patches.state
        ),
        matches=lambda model, _ref: _is_supported_class(model),
    )
    targets = [("transformers", cls, "from_pretrained", loader) for cls in _ALL_CLASSES]
    if getattr(engine_cls, "reads_waves", False):
        targets.append(("transformers", "ASTFeatureExtractor", "__call__", _ast_input.processor))
    targets.extend(_sound_files.targets("AudioClassificationPipeline"))
    return bool(patches.install(*targets, cache_dir=cache_dir))
