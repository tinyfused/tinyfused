# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for Hugging Face Wav2Vec2, HuBERT, and WavLM models."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

from . import _sound_files, _wave_input
from ._torch_state import refused_context, supports_device
from ._vision import PackedModel, run_packed

_BASE_MODELS: dict[str, tuple[str, bool]] = {
    "Wav2Vec2Model": ("wav2vec2", True),
    "HubertModel": ("hubert", False),
    "WavLMModel": ("wavlm", True),
}

_CTC_MODELS: dict[str, str] = {
    "Wav2Vec2ForCTC": "wav2vec2",
    "HubertForCTC": "hubert",
    "WavLMForCTC": "wavlm",
}

_ALL_CLASSES: tuple[str, ...] = (
    "Wav2Vec2Model",
    "Wav2Vec2ForCTC",
    "HubertModel",
    "HubertForCTC",
    "WavLMModel",
    "WavLMForCTC",
    "AutoModel",
    "AutoModelForCTC",
)

_EXPECTED_MODULES: dict[str, str] = {
    "Wav2Vec2Model": "transformers.models.wav2vec2.modeling_wav2vec2",
    "Wav2Vec2ForCTC": "transformers.models.wav2vec2.modeling_wav2vec2",
    "HubertModel": "transformers.models.hubert.modeling_hubert",
    "HubertForCTC": "transformers.models.hubert.modeling_hubert",
    "WavLMModel": "transformers.models.wavlm.modeling_wavlm",
    "WavLMForCTC": "transformers.models.wavlm.modeling_wavlm",
}

_BASE_FORWARD_ARGS = frozenset(
    {
        "input_values",
        "attention_mask",
        "mask_time_indices",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)
_CTC_FORWARD_ARGS = frozenset(
    {
        "input_values",
        "attention_mask",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "labels",
    }
)


@dataclass(frozen=True)
class _ModelSpec:
    cls_name: str
    expected_type: str
    is_ctc: bool
    wants_extract: bool
    allowed_args: frozenset[str]


def _is_supported_class(model: Any) -> bool:
    cls = type(model)
    expected = _EXPECTED_MODULES.get(cls.__name__)
    return expected is not None and cls.__module__ == expected


def _model_spec(model: Any) -> _ModelSpec:
    if not _is_supported_class(model):
        raise ValueError(f"unsupported Wav2Vec2/HuBERT/WavLM class {type(model).__name__}")
    cls_name = type(model).__name__
    if cls_name in _CTC_MODELS:
        return _ModelSpec(cls_name, _CTC_MODELS[cls_name], True, False, _CTC_FORWARD_ARGS)
    expected_type, wants_extract = _BASE_MODELS[cls_name]
    return _ModelSpec(cls_name, expected_type, False, wants_extract, _BASE_FORWARD_ARGS)


def _check_unsupported_flags(config: Any, expected_type: str) -> str | None:
    if getattr(config, "model_type", None) != expected_type:
        return f"model_type={getattr(config, 'model_type', None)!r}"
    flag_checks = (
        ("add_adapter=True", bool(getattr(config, "add_adapter", False))),
        ("conv_pos_batch_norm=True", bool(getattr(config, "conv_pos_batch_norm", False))),
        ("feat_proj_layer_norm=False", not bool(getattr(config, "feat_proj_layer_norm", True))),
        ("pruned_heads", bool(getattr(config, "pruned_heads", None))),
        (
            f"position_embeddings_type={getattr(config, 'position_embeddings_type', None)!r}",
            getattr(config, "position_embeddings_type", None) not in (None, ""),
        ),
    )
    return next((msg for msg, bad in flag_checks if bad), None)


def _config_mismatch(
    config: Any, packed: Mapping[str, Any], expected_type: str, is_ctc: bool
) -> str | None:
    """Compare live HF model config against packed engine metadata (W6 fail-closed)."""
    if err := _check_unsupported_flags(config, expected_type):
        return err

    feat_norm = 1 if getattr(config, "feat_extract_norm", "group") == "layer" else 0
    checks: dict[str, tuple[Any, Any]] = {
        "feat_extract_norm": (feat_norm, int(packed["feat_extract_norm"])),
        "feat_extract_activation": (
            str(getattr(config, "feat_extract_activation", "gelu")).lower(),
            "gelu",
        ),
        "hidden_act": (str(getattr(config, "hidden_act", "gelu")).lower(), "gelu"),
        "conv_dim": (list(getattr(config, "conv_dim", ())), list(packed["conv_dim"])),
        "conv_kernel": (
            list(getattr(config, "conv_kernel", ())),
            list(packed["conv_kernel"]),
        ),
        "conv_stride": (
            list(getattr(config, "conv_stride", ())),
            list(packed["conv_stride"]),
        ),
        "conv_bias": (
            int(bool(getattr(config, "conv_bias", False))),
            int(packed["conv_bias"]),
        ),
        "hidden_size": (getattr(config, "hidden_size", None), int(packed["hidden_dim"])),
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
        "num_conv_pos_embeddings": (
            getattr(config, "num_conv_pos_embeddings", None),
            int(packed["pos_conv_kernel"]),
        ),
        "num_conv_pos_embedding_groups": (
            getattr(config, "num_conv_pos_embedding_groups", None),
            int(packed["pos_conv_groups"]),
        ),
        "do_stable_layer_norm": (
            int(bool(getattr(config, "do_stable_layer_norm", False))),
            int(packed["do_stable_layer_norm"]),
        ),
        "layer_norm_eps": (
            float(getattr(config, "layer_norm_eps", 1e-5)),
            float(packed["ln_eps"]),
        ),
    }
    if expected_type == "wavlm":
        checks["has_rel_pos"] = (1, int(packed.get("has_rel_pos", 0)))
        checks["num_buckets"] = (getattr(config, "num_buckets", None), int(packed["num_buckets"]))
        checks["max_bucket_distance"] = (
            getattr(config, "max_bucket_distance", None),
            int(packed["max_bucket_distance"]),
        )
    if is_ctc:
        checks["has_lm_head"] = (1, int(packed.get("has_lm_head", 0)))
        checks["vocab_size"] = (getattr(config, "vocab_size", None), int(packed.get("vocab_size", 0)))
    return next((k for k, (live, used) in checks.items() if live != used), None)


def _bind_forward_args(
    sig: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any], allowed: frozenset[str]
) -> dict[str, Any] | str:
    """Bind positional & keyword args against the exact upstream forward signature (W5)."""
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


def _validate_mask_tensor(torch: Any, mask: Any, input_values: Any) -> str | None:
    if not isinstance(mask, torch.Tensor) or mask.layout != torch.strided:
        return "attention_mask is not a strided Tensor"
    if mask.device != input_values.device:
        return "attention_mask device differs from input_values"
    if mask.shape != input_values.shape:
        return f"attention_mask shape {tuple(mask.shape)} != {tuple(input_values.shape)}"
    valid_dtypes = (
        torch.bool,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
    )
    if mask.dtype not in valid_dtypes:
        return f"attention_mask dtype {mask.dtype} unsupported"
    return None


def _mask_non_padded_lengths(torch: Any, mask: Any) -> tuple[Any, str | None]:
    if mask.dtype == torch.bool:
        return mask.to(dtype=torch.int64).sum(dim=-1).cpu().numpy(), None
    bad = ((mask != 0) & (mask != 1)).any().to(dtype=torch.int64)
    sums = mask.to(dtype=torch.int64).sum(dim=-1)
    packed_stats = torch.cat((bad.view(1), sums), dim=0).cpu().numpy()
    if int(packed_stats[0]) != 0:
        return None, "attention_mask contains non-binary values"
    return packed_stats[1:], None


def _extract_valid_lengths(
    torch: Any,
    native: Any,
    attention_mask: Any,
    input_values: Any,
    T: int,
) -> tuple[Any, str | None]:
    """Validate attention_mask and compute per-row output frame lengths for W4."""
    if attention_mask is None:
        return None, None
    if err := _validate_mask_tensor(torch, attention_mask, input_values):
        return None, err
    non_padded, err = _mask_non_padded_lengths(torch, attention_mask)
    if err is not None:
        return None, err
    import numpy as np  # type: ignore[import-not-found]

    lens = np.asarray(non_padded, dtype=np.int64)
    for k, s in zip(native._conv_kernel, native._conv_stride, strict=True):
        lens = (lens - k) // s + 1
    if np.any(lens <= 0) or np.any(lens > T):
        return None, f"computed feature lengths {lens.tolist()} out of range [1, {T}]"
    if bool(np.all(lens == T)):
        return None, None
    return np.ascontiguousarray(lens, dtype=np.int32), None


def _speed_gate_reason(
    B: int, L_in: int, T: int, dtype: Any, torch: Any, config: Any
) -> str | None:
    """Return a delegation reason if this shape is gated under S1, else None."""
    del B, L_in, T, dtype, torch, config
    return None


def _option_gate(hooks: Any, bound: Mapping[str, Any], config: Any) -> str | None:
    if bound.get("mask_time_indices") is not None:
        return "mask_time_indices requires original"
    if bound.get("labels") is not None:
        return "CTC loss labels require original"
    if hooks.config_flag(bound, config, "output_attentions"):
        return "output_attentions=True"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    return None


def _fast_dtype_device(
    hooks: Any, torch: Any, model: Any, input_values: Any, first_param: Any
) -> tuple[Any, Any] | None:
    if first_param is None:
        dtype = hooks.inference_dtype(torch, model, input_values)
        return (dtype, hooks.model_device(model)) if dtype is not None else None
    if not hooks.strided_tensor(torch, input_values) or not hooks.inference_context(
        torch, model, input_values
    ):
        return None
    dtype = first_param.dtype
    if dtype not in (torch.float32, torch.float16) or input_values.dtype != dtype:
        return None
    return dtype, first_param.device


def _input_gate(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    input_values: Any,
    target: str,
    first_param: Any = None,
) -> tuple[Any, int] | str:
    if input_values is None:
        return "input_values is None"
    checked_dd = _fast_dtype_device(hooks, torch, model, input_values, first_param)
    if checked_dd is None:
        return refused_context(model, "input_values dtype, layout, or inference context")
    dtype, dev = checked_dd
    if input_values.device != dev or not supports_device(dev, target):
        return f"requires {target.upper()} device 0 placement"
    if input_values.ndim != 2 or input_values.shape[0] <= 0 or input_values.shape[1] <= 0:
        return f"unsupported input_values shape {tuple(input_values.shape)}"
    T = int(native.output_length(int(input_values.shape[1])))
    if T <= 0:
        return f"audio length {int(input_values.shape[1])} too short"
    return dtype, T


def _run_native(
    native: Any,
    input_values: Any,
    valid_lengths: Any,
    dtype: Any,
    spec: _ModelSpec,
    return_dict: bool,
    out_cls: Any,
) -> Any:
    full = None
    if getattr(native, "supports_full_input", False) and input_values.element_size() == 2:
        full = _wave_input.kept(native, importlib.import_module("torch"))
    res = native.forward_device(
        input_values,
        **({} if full is None else {"full": full}),
        return_hidden=not spec.is_ctc,
        return_extract_features=spec.wants_extract,
        valid_lengths=valid_lengths,
        out_dtype=dtype if getattr(native, "supports_f16_io", False) else None,
    )
    if spec.wants_extract:
        main_out, ext_out = res
        if dtype != main_out.dtype:
            main_out = main_out.to(dtype=dtype)
        if dtype != ext_out.dtype:
            ext_out = ext_out.to(dtype=dtype)
        if not return_dict:
            return (main_out, ext_out)
        return out_cls(
            last_hidden_state=main_out,
            extract_features=ext_out,
            hidden_states=None,
            attentions=None,
        )

    main_out = res.to(dtype=dtype) if dtype != res.dtype else res
    if not return_dict:
        return (main_out,)
    if spec.is_ctc:
        return out_cls(loss=None, logits=main_out, hidden_states=None, attentions=None)
    return out_cls(last_hidden_state=main_out, hidden_states=None, attentions=None)


def _reject_adapters(model: Any, spec: _ModelSpec) -> None:
    if getattr(model, "adapter", None) is not None:
        raise ValueError("Wav2Vec2/WavLM adapter module is not supported")
    if spec.is_ctc:
        backbone = getattr(model, spec.expected_type, None)
        if backbone is not None and getattr(backbone, "adapter", None) is not None:
            raise ValueError("Wav2Vec2/WavLM CTC backbone adapter is not supported")


def _extract_single_input(
    call_args: tuple[Any, ...], call_kwargs: Mapping[str, Any]
) -> tuple[bool, Any]:
    if len(call_args) == 1 and not call_kwargs:
        return True, call_args[0]
    if not call_args and len(call_kwargs) == 1 and "input_values" in call_kwargs:
        return True, call_kwargs["input_values"]
    return False, None


def _prepare_single_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    spec: _ModelSpec,
    target: str,
    input_values: Any,
    first_param: Any = None,
) -> tuple[Any, Any, Any, bool] | str:
    if getattr(config, "output_attentions", False):
        return "output_attentions=True"
    if getattr(config, "output_hidden_states", False):
        return "output_hidden_states=True"
    if spec.wants_extract and not getattr(native, "supports_extract_features", True):
        return "extract_features requires original on this backend"
    checked = _input_gate(hooks, torch, model, native, input_values, target, first_param)
    if isinstance(checked, str):
        return checked
    dtype, T = checked
    if gate_reason := _speed_gate_reason(
        int(input_values.shape[0]), int(input_values.shape[1]), T, dtype, torch, config
    ):
        return gate_reason
    return input_values, None, dtype, bool(getattr(config, "use_return_dict", True))


def _prepare_bound_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    bound: Mapping[str, Any],
    spec: _ModelSpec,
    target: str,
) -> tuple[Any, Any, Any, bool] | str:
    if err := _option_gate(hooks, bound, config):
        return err
    if spec.wants_extract and not getattr(native, "supports_extract_features", True):
        return "extract_features requires original on this backend"
    input_values: Any = bound.get("input_values")
    checked = _input_gate(hooks, torch, model, native, input_values, target)
    if isinstance(checked, str):
        return checked
    dtype, T = checked
    valid_lengths, mask_err = _extract_valid_lengths(
        torch, native, bound.get("attention_mask"), input_values, T
    )
    if mask_err is not None:
        return mask_err
    if valid_lengths is not None and not getattr(native, "supports_valid_lengths", True):
        return "variable-length attention_mask requires original on this backend"
    B, L_in = int(input_values.shape[0]), int(input_values.shape[1])
    if gate_reason := _speed_gate_reason(B, L_in, T, dtype, torch, config):
        return gate_reason
    return input_values, valid_lengths, dtype, hooks.return_model_output(config, bound)


def _prepare_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    fwd_sig: Any,
    spec: _ModelSpec,
    target: str,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
    first_param: Any = None,
) -> tuple[Any, Any, Any, bool] | str:
    is_single, single_x = _extract_single_input(call_args, call_kwargs)
    if is_single:
        return _prepare_single_call(
            hooks, torch, model, config, native, spec, target, single_x, first_param
        )
    bound = _bind_forward_args(fwd_sig, call_args, call_kwargs, spec.allowed_args)
    if isinstance(bound, str):
        return bound
    return _prepare_bound_call(hooks, torch, model, config, native, bound, spec, target)


def _setup(
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    target: str,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    spec = _model_spec(model)
    _reject_adapters(model, spec)
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("model has no config")

    source = hooks.pretrained_reference(ref, model, options)
    native = engine_cls.from_pretrained(source, cache_dir=cache_dir)
    mismatch = _config_mismatch(config, native.config, spec.expected_type, spec.is_ctc)
    if mismatch is not None:
        native.close()
        raise ValueError(f"unsupported Wav2Vec2/HuBERT/WavLM config: {mismatch}")

    torch = hooks.torch_module()
    outputs = importlib.import_module("transformers.modeling_outputs")
    out_cls = (
        outputs.Wav2Vec2BaseModelOutput
        if spec.wants_extract
        else (outputs.CausalLMOutput if spec.is_ctc else outputs.BaseModelOutput)
    )
    packed = PackedModel(torch, model)
    first_param = next(model.parameters(), None) if hasattr(model, "parameters") else None
    if getattr(native, "supports_full_input", False) and first_param is not None:
        _wave_input.attach(native, first_param)
    original = model.forward
    fwd_sig = signature(original)
    record.update(
        arch=spec.expected_type,
        model_class=spec.cls_name,
        precision="fp16",
        effective_precision="fp16",
    )

    @wraps(original)
    def forward(*call_args: Any, **call_kwargs: Any) -> Any:
        prepared = _prepare_call(
            hooks,
            torch,
            model,
            config,
            native,
            fwd_sig,
            spec,
            target,
            call_args,
            call_kwargs,
            first_param,
        )
        if isinstance(prepared, str):
            return hooks.delegate(record, original, prepared, *call_args, **call_kwargs)
        input_values, valid_lengths, dtype, ret_dict = prepared

        def run() -> Any:
            return _run_native(native, input_values, valid_lengths, dtype, spec, ret_dict, out_cls)

        return run_packed(
            hooks,
            record,
            f"wav2vec2 {spec.cls_name}.forward",
            packed,
            model,
            run,
            original,
            call_args,
            call_kwargs,
        )

    return native, {"forward": forward}


def install(
    hooks: Any,
    patches: Any,
    engine_cls: Any,
    *,
    cache_dir: str | Path | None = None,
    target: str = "cuda",
) -> bool:
    """Patch HF Wav2Vec2 / HuBERT / WavLM ``from_pretrained`` loaders."""
    loader = patches.loader(
        lambda model, ref, args, options, record: _setup(
            hooks, engine_cls, cache_dir, target, model, ref, args, options, record
        ),
        matches=lambda model, _ref: _is_supported_class(model),
    )
    targets = [("transformers", cls, "from_pretrained", loader) for cls in _ALL_CLASSES]
    if getattr(engine_cls, "supports_full_input", False):
        targets.append(("transformers", "Wav2Vec2FeatureExtractor", "__call__", _wave_input.processor))
    targets.extend(_sound_files.targets("AutomaticSpeechRecognitionPipeline", "AudioClassificationPipeline"))
    return bool(patches.install(*targets, cache_dir=cache_dir))
