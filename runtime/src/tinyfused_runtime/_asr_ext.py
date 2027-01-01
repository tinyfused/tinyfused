# SPDX-License-Identifier: MIT
"""Drop-in runtime hook for Hugging Face Whisper models via Bare-CUDA asr_ext."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import Parameter, signature
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import _sound_files, _whisper_chunks
from ._dropin_shared import switched_off
from ._torch_state import fp16_only, own_calls, refused_context, supports_device
from ._vision import PackedModel

_WHISPER_MOD = "transformers.models.whisper.modeling_whisper"
_SUPPORTED_CLASSES = frozenset(
    {
        "WhisperModel",
        "WhisperForConditionalGeneration",
        "WhisperForAudioClassification",
    }
)
_LOADER_CLASSES: tuple[str, ...] = (
    "WhisperModel",
    "WhisperForConditionalGeneration",
    "WhisperForAudioClassification",
    "AutoModel",
    "AutoModelForSpeechSeq2Seq",
    "AutoModelForAudioClassification",
)

_IN_DELEGATED_GEN: ContextVar[bool] = ContextVar("_asr_ext_in_delegated_gen", default=False)
# The call with timestamps whose windows the kernels answer, while the loop of Transformers goes through its audio.
_WINDOWS: ContextVar[Any] = ContextVar("_asr_ext_windows", default=None)

_ALLOWED_SEQ2SEQ_FWD = frozenset(
    {
        "input_features",
        "attention_mask",
        "decoder_input_ids",
        "decoder_attention_mask",
        "head_mask",
        "decoder_head_mask",
        "cross_attn_head_mask",
        "encoder_outputs",
        "past_key_values",
        "cache",
        "decoder_inputs_embeds",
        "decoder_position_ids",
        "labels",
        "use_cache",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "cache_position",
    }
)
_ALLOWED_CLS_FWD = frozenset(
    {
        "input_features",
        "head_mask",
        "encoder_outputs",
        "labels",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)
_ALLOWED_GEN_KWARGS = frozenset(
    {
        "input_features",
        "inputs",
        "decoder_input_ids",
        "max_new_tokens",
        "max_length",
        "num_beams",
        "do_sample",
        "return_timestamps",
        "forced_decoder_ids",
        "suppress_tokens",
        "begin_suppress_tokens",
        "eos_token_id",
        "pad_token_id",
        "decoder_start_token_id",
        "use_cache",
        "no_repeat_ngram_size",
        "num_return_sequences",
        "temperature",
        "task",
        "language",
        "force_unique_generate_call",
        "attention_mask",
        "generation_config",
        "early_stopping",
        "length_penalty",
    }
)

# Arguments of Whisper's own generate(), where None means "as the model says".
_WHISPER_ARGUMENTS = frozenset({"return_timestamps", "temperature", "task", "language", "generation_config"})

_MODEL_GEN_SETTINGS = (
    "do_sample", "num_beams", "num_return_sequences", "return_timestamps", "no_repeat_ngram_size", "temperature",
    "early_stopping", "length_penalty",
)
# Settings that the search obeys, or that cannot change the tokens of a search without sampling and helpers.
_KNOWN_GEN_SETTINGS = frozenset(_MODEL_GEN_SETTINGS) | {
    "max_length", "max_new_tokens", "use_cache", "cache_implementation", "cache_config", "return_legacy_cache",
    "prefill_chunk_size", "compile_config", "disable_compile", "top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff",
    "eta_cutoff", "suppress_tokens", "begin_suppress_tokens", "pad_token_id", "bos_token_id", "eos_token_id",
    "decoder_start_token_id", "num_assistant_tokens", "num_assistant_tokens_schedule", "assistant_confidence_threshold",
    "max_matching_ngram_size", "assistant_early_exit", "assistant_lookbehind", "target_lookbehind", "transformers_version",
}
# 32 recordings in FP32 on an M1: Whisper base takes 5.8 s here and 5.7 s in the original, small 22.2 s
# and 21.7 s, with 1.5 GB more memory. Eight are 2 to 9 % faster here.
_METAL_FP32_BATCH = 8
# Logits in memory at once while the text of a model in FP32 is checked: 256 MB.
_LOGITS_AT_ONCE = 1 << 26
# What Transformers takes for no limit at all.
_DEFAULT_MAX_LENGTH = 20
# Whisper's own settings by which a finished text is thrown away.
_WHISPER_CHECKS = ("no_speech_threshold", "logprob_threshold", "compression_ratio_threshold")


@dataclass(frozen=True)
class _Windows:
    """What every window of a call with timestamps has in common."""

    native: Any
    eos_id: int
    pad_id: int
    suppress: Any
    begin_suppress: Any
    times: tuple[int, int]  # the tokens of the moment 0.00 and of the last moment at which a text may start
    search: dict[str, Any]


@dataclass(frozen=True)
class _WhisperSpec:
    cls_name: str
    is_cond_gen: bool
    is_cls: bool


def _is_supported_class(model: Any) -> bool:
    cls = type(model)
    return cls.__name__ in _SUPPORTED_CLASSES and cls.__module__ == _WHISPER_MOD


def _spec_for(model: Any) -> _WhisperSpec:
    if not _is_supported_class(model):
        raise ValueError(f"unsupported asr_ext class {type(model).__name__}")
    name = type(model).__name__
    return _WhisperSpec(
        cls_name=name,
        is_cond_gen=(name == "WhisperForConditionalGeneration"),
        is_cls=(name == "WhisperForAudioClassification"),
    )


def _config_mismatch(config: Any, packed: Mapping[str, Any], spec: _WhisperSpec) -> str | None:
    if getattr(config, "model_type", None) != "whisper":
        return f"model_type={getattr(config, 'model_type', None)!r}"
    if str(getattr(config, "activation_function", "gelu")).lower() != "gelu":
        return f"activation_function={getattr(config, 'activation_function', None)!r}"
    if bool(getattr(config, "use_weighted_layer_sum", False)):
        return "use_weighted_layer_sum=True"
    if getattr(config, "pruned_heads", None):
        return "pruned_heads"
    checks: dict[str, tuple[Any, Any]] = {
        "num_mel_bins": (getattr(config, "num_mel_bins", None), int(packed["n_mels"])),
        "d_model": (getattr(config, "d_model", None), int(packed["enc_d"])),
        "encoder_layers": (getattr(config, "encoder_layers", None), int(packed["enc_layers"])),
        "encoder_attention_heads": (
            getattr(config, "encoder_attention_heads", None),
            int(packed["enc_heads"]),
        ),
        "encoder_ffn_dim": (getattr(config, "encoder_ffn_dim", None), int(packed["enc_mlp_dim"])),
        "max_source_positions": (
            getattr(config, "max_source_positions", None),
            int(packed["enc_max_pos"]),
        ),
    }
    if not spec.is_cls:
        checks["has_decoder"] = (1, int(packed.get("has_decoder", 0)))
        checks["decoder_layers"] = (getattr(config, "decoder_layers", None), int(packed["dec_layers"]))
        checks["decoder_attention_heads"] = (
            getattr(config, "decoder_attention_heads", None),
            int(packed["dec_heads"]),
        )
        checks["decoder_ffn_dim"] = (getattr(config, "decoder_ffn_dim", None), int(packed["dec_mlp_dim"]))
        checks["max_target_positions"] = (
            getattr(config, "max_target_positions", None),
            int(packed["dec_max_pos"]),
        )
        checks["vocab_size"] = (getattr(config, "vocab_size", None), int(packed["dec_vocab_size"]))
    if spec.is_cond_gen:
        checks["has_lm_head"] = (1, int(packed.get("has_lm_head", 0)))
    if spec.is_cls:
        checks["has_cls_head"] = (1, int(packed.get("has_cls_head", 0)))
    return next((k for k, (live, used) in checks.items() if live != used), None)


def _bind_args(sig: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any], allowed: frozenset[str]) -> dict[str, Any] | str:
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


def _check_seq2seq_options(hooks: Any, bound: Mapping[str, Any], config: Any) -> str | None:
    if hooks.config_flag(bound, config, "use_cache"):
        return "use_cache=True (past_key_values requested)"
    for key in (
        "past_key_values",
        "cache",
        "labels",
        "head_mask",
        "decoder_head_mask",
        "cross_attn_head_mask",
        "decoder_inputs_embeds",
        "decoder_position_ids",
        "cache_position",
    ):
        if bound.get(key) is not None:
            return f"{key} requires original"
    if hooks.config_flag(bound, config, "output_attentions"):
        return "output_attentions=True"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    return None


def _extract_enc_tensor(encoder_outputs: Any) -> Any:
    if encoder_outputs is None:
        return None
    if hasattr(encoder_outputs, "last_hidden_state"):
        return encoder_outputs.last_hidden_state
    if isinstance(encoder_outputs, (tuple, list)) and len(encoder_outputs) > 0:
        return encoder_outputs[0]
    return encoder_outputs


def _validate_cuda_fp16(
    hooks: Any, torch: Any, model: Any, tensor: Any, name: str, fp32: bool = False
) -> str | None:
    """Why the kernels cannot take `tensor`, or None. With `fp32` a model in FP32 will do, too."""
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        return f"{name} is not a strided Tensor"
    if not hooks.inference_context(torch, model, tensor):
        return refused_context(model, "autocast")
    dev = hooks.model_device(model)
    target = "mps" if getattr(hooks, "_BACKEND", "cuda") == "metal" else "cuda"
    if tensor.device != dev or not supports_device(dev, target):
        return f"requires {target.upper()} device placement"
    dtype = hooks.model_dtype(model)
    if dtype != torch.float16 and not (fp32 and dtype == torch.float32):
        return fp16_only(dtype)
    if tensor.dtype != dtype:
        return f"{name} dtype {tensor.dtype} != {str(dtype).removeprefix('torch.')}"
    return None


def _validate_dec_mask(torch: Any, mask: Any, dec_ids: Any) -> str | None:
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor) or mask.layout != torch.strided:
        return "decoder_attention_mask is not a strided Tensor"
    if mask.device != dec_ids.device or mask.shape != dec_ids.shape:
        return "decoder_attention_mask device/shape mismatch"
    if mask.dtype not in (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return f"decoder_attention_mask dtype {mask.dtype} unsupported"
    return None


def _validate_audio_or_enc(
    hooks: Any, torch: Any, model: Any, native: Any, mel: Any, enc_tensor: Any, batch: int, fp32: bool = False
) -> str | None:
    if enc_tensor is None:
        if mel is None:
            return "missing input_features and encoder_outputs"
        if err := _validate_cuda_fp16(hooks, torch, model, mel, "input_features", fp32):
            return err
        exp_t = int(native.config["enc_max_pos"]) * 2
        if (
            mel.ndim != 3
            or mel.shape[0] != batch
            or mel.shape[1] != int(native.config["n_mels"])
            or mel.shape[2] != exp_t
        ):
            return f"unsupported input_features shape {tuple(mel.shape)}"
        return None
    if err := _validate_cuda_fp16(hooks, torch, model, enc_tensor, "encoder_outputs"):
        return err
    if (
        enc_tensor.ndim != 3
        or enc_tensor.shape[0] != batch
        or enc_tensor.shape[1] <= 0
        or enc_tensor.shape[2] != int(native.config["enc_d"])
    ):
        return f"unsupported encoder_outputs shape {tuple(enc_tensor.shape)}"
    return None


def _prepare_seq2seq_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    packed: PackedModel,
    fwd_sig: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[Any, Any, Any, Any, bool] | str:
    bound = _bind_args(fwd_sig, args, kwargs, _ALLOWED_SEQ2SEQ_FWD)
    if isinstance(bound, str):
        return bound
    if err := _check_seq2seq_options(hooks, bound, config):
        return err
    dec_ids = bound.get("decoder_input_ids")
    if (
        not isinstance(dec_ids, torch.Tensor)
        or dec_ids.ndim != 2
        or dec_ids.shape[0] <= 0
        or dec_ids.shape[1] <= 0
        or dec_ids.shape[1] > int(native.config["dec_max_pos"])
    ):
        return "invalid decoder_input_ids"
    if dec_ids.device != hooks.model_device(model):
        return "decoder_input_ids device mismatch"
    enc_tensor = _extract_enc_tensor(bound.get("encoder_outputs"))
    mel = bound.get("input_features")
    if err := _validate_audio_or_enc(hooks, torch, model, native, mel, enc_tensor, int(dec_ids.shape[0])):
        return err
    dec_mask = bound.get("decoder_attention_mask")
    if err := _validate_dec_mask(torch, dec_mask, dec_ids):
        return err
    if not packed.unchanged(model):
        return "layers, config, or weights changed after loading"
    return mel, enc_tensor, dec_ids, dec_mask, hooks.return_model_output(config, bound)


def _run_seq2seq_native(
    torch: Any,
    native: Any,
    mel: Any,
    enc_tensor: Any,
    dec_ids: Any,
    dec_mask: Any,
    spec: _WhisperSpec,
    return_dict: bool,
) -> Any:
    outputs = importlib.import_module("transformers.modeling_outputs")
    if getattr(native, "has_tensor_api", False):
        out_main, out_enc = native.whisper_forward_tensor(
            torch, mel, enc_tensor, dec_ids, dec_mask, spec.is_cond_gen
        )
    else:
        dev = dec_ids.device
        B, S_dec = int(dec_ids.shape[0]), int(dec_ids.shape[1])
        T_in = int(mel.shape[2]) if enc_tensor is None else int(enc_tensor.shape[1])
        T_enc = T_in // 2 if enc_tensor is None else T_in
        mel_c = mel.contiguous() if enc_tensor is None else None
        enc_c = enc_tensor.contiguous() if enc_tensor is not None else None
        ids_i32 = dec_ids.to(dtype=torch.int32).contiguous()
        mask_i32 = dec_mask.to(dtype=torch.int32).contiguous() if dec_mask is not None else None

        out_dim = int(native.config["dec_vocab_size"]) if spec.is_cond_gen else int(native.config["dec_d"])
        out_main = torch.empty((B, S_dec, out_dim), device=dev, dtype=torch.float16)
        out_enc = (
            torch.empty((B, T_enc, int(native.config["enc_d"])), device=dev, dtype=torch.float16)
            if enc_c is None
            else enc_c
        )
        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        native.whisper_forward_device(
            int(mel_c.data_ptr()) if mel_c is not None else 0,
            True,
            int(enc_c.data_ptr()) if enc_c is not None else 0,
            True,
            B,
            T_in,
            int(ids_i32.data_ptr()),
            int(mask_i32.data_ptr()) if mask_i32 is not None else 0,
            S_dec,
            int(out_main.data_ptr()),
            int(out_enc.data_ptr()) if enc_c is None else 0,
            True,
            spec.is_cond_gen,
            stream,
        )
    if not return_dict:
        return (out_main, out_enc)
    if spec.is_cond_gen:
        return outputs.Seq2SeqLMOutput(
            loss=None,
            logits=out_main,
            past_key_values=None,
            decoder_hidden_states=None,
            decoder_attentions=None,
            cross_attentions=None,
            encoder_last_hidden_state=out_enc,
            encoder_hidden_states=None,
            encoder_attentions=None,
        )
    return outputs.Seq2SeqModelOutput(
        last_hidden_state=out_main,
        past_key_values=None,
        decoder_hidden_states=None,
        decoder_attentions=None,
        cross_attentions=None,
        encoder_last_hidden_state=out_enc,
        encoder_hidden_states=None,
        encoder_attentions=None,
    )


def _named_prompt(gc: Any, cfg: Any, B: int, kwargs: Mapping[str, Any]) -> Any:
    """The start tokens that Transformers builds from the call, the model's settings and `forced_decoder_ids`.

    A window whose language has to be detected gets -1 in its place. None if the call brings its
    own start tokens, a string if only the original can tell.
    """
    import numpy as np

    unclear = "language or task needs the checks of the original"
    language = kwargs.get("language")
    if kwargs.get("decoder_input_ids") is not None:
        if language is None and kwargs.get("task") is None:
            return None  # start tokens in the call win over all that the model forces
        return unclear
    language = getattr(gc, "language", None) if language is None else language
    task = kwargs.get("task")
    task = getattr(gc, "task", None) if task is None else task
    languages, tasks = getattr(gc, "lang_to_id", None), getattr(gc, "task_to_id", None)
    multilingual = bool(getattr(gc, "is_multilingual", False) and languages)
    start = kwargs.get("decoder_start_token_id", getattr(gc, "decoder_start_token_id", None))
    if start is None:
        start = getattr(cfg, "decoder_start_token_id", None)
    if start is None:
        return "missing decoder_start_token_id"
    row = [int(start)]
    if language is None and task is None:
        # The old way: the model forces tokens behind the start, and may leave the language open.
        forced = kwargs.get("forced_decoder_ids", getattr(gc, "forced_decoder_ids", None))
        forced = getattr(cfg, "forced_decoder_ids", None) if forced is None else forced
        for position, forced_token in forced or ():
            if position != len(row) or (forced_token is None and position != 1):
                return "dynamic or non-contiguous forced_decoder_ids requires original"
            row.append(-1 if forced_token is None else int(forced_token))
        if len(row) == 1 and hasattr(gc, "lang_to_id"):
            row.append(-1)
        if row[1:2] == [-1] and not multilingual:
            return unclear
    else:
        if (
            not multilingual
            or not tasks
            or not (language is None or isinstance(language, str))
            or not (task is None or task in tasks)
        ):
            return unclear
        token = -1
        if language is not None:
            codes = importlib.import_module("transformers.models.whisper.tokenization_whisper").TO_LANGUAGE_CODE
            name = language.lower()
            token = languages.get(name, languages.get(f"<|{codes.get(name, name)}|>"))
            if token is None:
                return unclear
        row += [int(token), int(tasks["transcribe" if task is None else task])]
    no_timestamps = getattr(gc, "no_timestamps_token_id", None)
    if no_timestamps is not None and row[-1] != no_timestamps:
        row.append(int(no_timestamps))
    return np.tile(np.asarray(row, dtype=np.int32)[None, :], (B, 1))


def _resolve_whisper_prompt(
    torch: Any,
    model: Any,
    B: int,
    kwargs: Mapping[str, Any],
    gc: Any,
) -> tuple[Any, int, int, list[int], list[int]] | str:
    """Resolve exact Whisper prompt tokens & suppress lists, or return delegation reason."""
    cfg = model.config
    dec_ids = kwargs.get("decoder_input_ids")
    named = _named_prompt(gc, cfg, B, kwargs)
    if isinstance(named, str):
        return named
    if named is not None:
        prompt_np = named
    else:
        if not isinstance(dec_ids, torch.Tensor) or dec_ids.ndim != 2 or int(dec_ids.shape[0]) != B:
            return "invalid decoder_input_ids for generate"
        prompt_np = dec_ids.detach().to(dtype=torch.int32).cpu().numpy()

    eos_raw = kwargs.get("eos_token_id", getattr(gc, "eos_token_id", getattr(cfg, "eos_token_id", None)))
    if eos_raw is None or isinstance(eos_raw, (list, tuple)):
        return "missing or multi-id eos_token_id requires original"
    eos_id = int(eos_raw)
    pad_raw = kwargs.get("pad_token_id", getattr(gc, "pad_token_id", getattr(cfg, "pad_token_id", eos_id)))
    pad_id = eos_id if pad_raw is None else int(pad_raw)
    sup = kwargs.get("suppress_tokens", getattr(gc, "suppress_tokens", None)) or []
    bsup = kwargs.get("begin_suppress_tokens", getattr(gc, "begin_suppress_tokens", None)) or []
    return prompt_np, eos_id, pad_id, [int(x) for x in sup], [int(x) for x in bsup]


def _call_settings(model: Any, given: Any) -> Any:
    """The settings of a call with `generation_config`, or a reason to leave it to the original.

    Transformers fills what the given settings leave at its defaults from those of the model.
    """
    if given is None:
        return getattr(model, "generation_config", None)
    prepare = getattr(model, "_prepare_generation_config", None)
    if prepare is None:
        return "generation_config requires original"
    settings, rest = prepare(given)
    return "outputs of generation_config require original" if rest else settings


def _unknown_setting(gc: Any) -> str | None:
    """The first setting outside of its default that the search here does not know."""
    if gc is None:
        return None
    kind = type(gc)
    defaults = vars(kind()) if hasattr(gc, "to_diff_dict") else {}
    # Transformers 5 leaves a setting at None until the call starts, which then fills in these.
    filled = getattr(kind, "_get_default_generation_params", dict)()
    for name, value in defaults.items():
        now = getattr(gc, name, value)
        if name in _KNOWN_GEN_SETTINGS or name[0] == "_" or now == value:
            continue
        # A saved model often holds False for a flag that is not set.
        if value is not None or not (now is False or now == filled.get(name)):
            return name
    return next((name for name in _WHISPER_CHECKS if getattr(gc, name, None) is not None), None)


def _check_generate_options(kwargs: Mapping[str, Any], gc: Any, max_beams: int = 1, times: bool = False) -> str | None:
    """Why the search cannot do what the call asks for. With `times` the kernels write timestamps."""
    extra = set(kwargs.keys()) - _ALLOWED_GEN_KWARGS
    if extra:
        return f"unsupported generate kwargs {sorted(extra)}"
    if off := switched_off(gc, {name: value for name, value in kwargs.items() if name not in _WHISPER_ARGUMENTS}):
        return f"{off}=None requires original"
    # Whisper takes the temperature from the call alone, and samples at any above zero.
    if kwargs.get("temperature") not in (None, 0):
        return f"temperature={kwargs['temperature']} requires original"
    # A setting that the call leaves out comes from the model.
    given = {name: value for name, value in kwargs.items() if value is not None}
    kwargs = {**kwargs, **{name: getattr(gc, name, None) for name in _MODEL_GEN_SETTINGS}, **given}
    if bool(kwargs.get("do_sample", False)):
        return "do_sample=True requires original"
    beams = int(kwargs.get("num_beams", 1) or 1)
    if not 1 <= beams <= max_beams:
        return f"num_beams={beams} exceeds {max_beams}"
    if beams > 1 and kwargs.get("early_stopping") not in (None, False):
        return f"early_stopping={kwargs['early_stopping']!r} requires original"
    if int(kwargs.get("num_return_sequences", 1) or 1) != 1:
        return "num_return_sequences > 1 requires original"
    if bool(kwargs.get("return_timestamps", False)) and not times:
        return "return_timestamps=True requires original"
    if int(kwargs.get("no_repeat_ngram_size", 0) or 0) != 0:
        return "no_repeat_ngram_size requires original"
    temp = kwargs.get("temperature")
    if temp is not None and temp not in (0.0, 1.0):  # a saved model may hold a tuple, for the retries of Whisper
        return f"temperature={temp} requires original"
    if name := _unknown_setting(gc):
        return f"generation setting {name} requires original"
    if gc is not None and (bool(getattr(gc, "return_dict_in_generate", False)) or bool(getattr(gc, "output_scores", False))):
        return "return_dict_in_generate/output_scores requires original"
    return None


def _total_length(model: Any, prompt_len: int, max_len: int) -> int:
    """`max_length` as the model counts it: some releases of Transformers add the start tokens to it."""
    count = getattr(model, "_set_max_new_tokens_and_length", None)
    if count is None:
        return max_len
    limits = SimpleNamespace(max_new_tokens=None, max_length=max_len)
    count(model.config, SimpleNamespace(shape=(1, prompt_len)), limits)
    return int(limits.max_length)


def _resolve_max_new(
    merged: Mapping[str, Any], prompt_len: int, max_pos: int, gc: Any = None, model: Any = None
) -> int | str:
    max_new = merged.get("max_new_tokens")
    max_len = merged.get("max_length")
    # As in Transformers, a number of new tokens counts before a total length, wherever each of them was set.
    max_new = getattr(gc, "max_new_tokens", None) if max_new is None else max_new
    max_len = getattr(gc, "max_length", None) if max_len is None else max_len
    if max_new is None:
        if gc is not None and max_len in (None, _DEFAULT_MAX_LENGTH):
            return "max_new_tokens or max_length unset"  # a default counts by rules of its own
        cap = max_pos if max_len is None else _total_length(model, prompt_len, int(max_len))
        max_new = cap - prompt_len
    max_new_i = int(max_new)
    if max_new_i <= 0 or prompt_len + max_new_i > max_pos:
        return "max_new_tokens out of range"
    return max_new_i


def _prepare_windows(
    torch: Any,
    native: Any,
    mel: Any,
    asked: Mapping[str, Any],
    gc: Any,
    eos_id: int,
    pad_id: int,
    sup: list[int],
    bsup: list[int],
    search: dict[str, Any],
) -> _Windows | str:
    """A call with timestamps, or why only the original can answer it."""
    import numpy as np

    vocab, silent = int(native.config["dec_vocab_size"]), getattr(gc, "no_timestamps_token_id", None)
    if silent is None or silent + 1 >= vocab:
        return "a vocabulary without timestamps"
    if asked.get("decoder_input_ids") is not None:
        return "decoder_input_ids with timestamps requires original"
    if getattr(gc, "condition_on_prev_tokens", None) or not getattr(gc, "_detect_timestamp_from_logprob", True):
        return "condition_on_prev_tokens or a rule of its own for timestamps requires original"
    first, start = int(silent) + 1, getattr(gc, "max_initial_timestamp_index", None)
    latest = vocab - 1 if start is None else min(first + int(start), vocab - 1)
    if len(set(range(first, latest + 1)).difference(sup, bsup)) < 2 * int(search.get("beams", 1)):
        return "too few timestamps at which a text may start"
    mask = asked.get("attention_mask")
    if len(mel) > 1 and mel.shape[2] > 2 * int(native.config["enc_max_pos"]):
        # The frames of each audio count from here on. Without them Transformers asks for them.
        if not isinstance(mask, torch.Tensor) or mask.shape != (mel.shape[0], mel.shape[2]):
            return "long audio of several speakers without a fitting attention_mask"
    ids = [np.asarray(tokens, dtype=np.int32) if tokens else None for tokens in (sup, bsup)]
    return _Windows(native, eos_id, pad_id, ids[0], ids[1], (first, latest), search)


def _window_texts(torch: Any, windows: _Windows, asked: Mapping[str, Any]) -> tuple[Any, ...]:
    """What ``generate_with_fallback`` of Transformers returns for one round of windows, with the texts of the kernels."""
    settings, mel, prompt = asked["generation_config"], asked["segment_input"].contiguous(), asked["decoder_input_ids"]
    start = int(prompt.shape[1])
    new = int(settings.max_length) - start if settings.max_new_tokens is None else int(settings.max_new_tokens)
    ids = windows.native.whisper_generate_device(
        int(mel.data_ptr()),
        True,
        int(mel.shape[0]),
        int(mel.shape[2]),
        prompt.to(torch.int32).cpu().numpy(),
        new,
        windows.eos_id,
        windows.pad_id,
        windows.suppress,
        windows.begin_suppress,
        int(torch.cuda.current_stream(mel.device).cuda_stream),
        times=windows.times,
        **windows.search,
    )
    whole = list(torch.from_numpy(ids).to(device=mel.device, dtype=torch.long))
    texts = []
    for row, out in zip(ids[:, start:], whole, strict=True):
        size = len(row)
        if row[-1] == windows.pad_id:
            size -= int((row == windows.pad_id).sum()) - (windows.pad_id == windows.eos_id)
        texts.append(out[start : start + size - bool(row[size - 1] == windows.eos_id)])
    return texts, whole, [False] * len(whole), asked["do_condition_on_prev_tokens"], torch.Tensor


def _run_windows(original_gen: Any, windows: _Windows, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
    """The loop of Transformers over the audio of a call. ``generate_with_fallback`` inside it runs on the kernels."""
    now, inside = _WINDOWS.set(windows), _IN_DELEGATED_GEN.set(True)
    try:
        return original_gen(*args, **kwargs)
    finally:
        _IN_DELEGATED_GEN.reset(inside)
        _WINDOWS.reset(now)


def _writes_times(model: Any, native: Any, asked: Mapping[str, Any], gc: Any, is_long: bool) -> bool:
    """Whether the kernels write the timestamps that the call, the settings or the length of the audio ask for."""
    times = asked.get("return_timestamps")
    times = getattr(gc, "return_timestamps", None) if times is None else times
    if times is None:
        times = is_long  # as in Transformers, which needs them to go through long audio
    return times is True and hasattr(native, "whisper_times") and hasattr(model, "generate_with_fallback")


def _prepare_generate_call(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    packed: PackedModel,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[Any, Any, int, int, int, list[int], list[int], bool, list[int], int | None, dict[str, Any]] | _Windows | str:
    if len(args) > 1:
        return "positional generate args beyond input_features unsupported"
    merged = dict(kwargs)
    if args:
        merged["input_features"] = args[0]
    gc = _call_settings(model, merged.get("generation_config"))
    if isinstance(gc, str):
        return gc
    mel: Any = merged.get("input_features", merged.get("inputs"))
    batch = int(mel.shape[0]) if isinstance(mel, torch.Tensor) and mel.ndim == 3 else -1
    frames = 2 * int(native.config["enc_max_pos"])
    times = _writes_times(model, native, merged, gc, batch > 0 and mel.shape[2] > frames)
    if err := _check_generate_options(merged, gc, int(getattr(native, "max_beams", 1)), times):
        return err
    window = mel[:, :, :frames] if times and batch > 0 else mel
    if err := _validate_audio_or_enc(hooks, torch, model, native, window, None, batch, fp32=not times):
        return err
    beams = int(merged.get("num_beams", getattr(gc, "num_beams", 1)) or 1)
    if beams > 1 and mel.dtype != torch.float16:
        return fp16_only(mel.dtype)  # a single pass checks one text, not the beams that lost against it
    if getattr(hooks, "_BACKEND", "cuda") == "metal" and mel.dtype == torch.float32 and batch > _METAL_FP32_BATCH:
        return f"more than {_METAL_FP32_BATCH} recordings in {mel.dtype} take as long in the original, with less memory"
    resolved = _resolve_whisper_prompt(torch, model, batch, merged, gc)
    if isinstance(resolved, str):
        return resolved
    prompt_np, eos_id, pad_id, sup, bsup = resolved
    if times and prompt_np[0, -1] == getattr(gc, "no_timestamps_token_id", None):
        prompt_np = prompt_np[:, :-1]
    max_new_i = _resolve_max_new(merged, int(prompt_np.shape[1]), int(native.config["dec_max_pos"]), gc, model)
    if isinstance(max_new_i, str):
        return max_new_i
    if own_calls(model) or not packed.unchanged(model):
        return "layers, config, or weights changed after loading"
    f_unique = merged.get("force_unique_generate_call")
    if f_unique is None:
        f_unique = getattr(gc, "force_unique_generate_call", None)
    if f_unique is None:
        f_unique = getattr(getattr(model, "generation_config", None), "force_unique_generate_call", False)
    languages = sorted(gc.lang_to_id.values()) if (prompt_np < 0).any() else []
    penalty = merged.get("length_penalty", getattr(gc, "length_penalty", 1.0))
    search = {} if beams == 1 else {"beams": beams, "length_penalty": 1.0 if penalty is None else float(penalty)}
    if times:
        return _prepare_windows(torch, native, mel, merged, gc, eos_id, pad_id, sup, bsup, search)
    no_timestamps = getattr(gc, "no_timestamps_token_id", None)
    return mel, prompt_np, max_new_i, eos_id, pad_id, sup, bsup, bool(f_unique), languages, no_timestamps, search


def _format_whisper_generate_output(
    ids_np: Any, prompt_len: int, eos_id: int, pad_id: int, force_unique: bool
) -> Any:
    """Match HF WhisperGenerationMixin.generate output slicing (W3)."""
    if force_unique:
        return ids_np
    gen = ids_np[:, prompt_len:]
    max_len = 0
    for row in gen:
        eos_pos = int(row.shape[0])
        for idx, tok in enumerate(row):
            if int(tok) == eos_id:
                eos_pos = idx
                break
        max_len = max(max_len, eos_pos)
    out = gen[:, :max_len].copy()
    for r_idx in range(out.shape[0]):
        seen_eos = False
        for c_idx in range(out.shape[1]):
            if seen_eos or int(out[r_idx, c_idx]) == eos_id:
                seen_eos = True
                out[r_idx, c_idx] = pad_id
    return out


def _search_ids(
    torch: Any,
    native: Any,
    mel: Any,
    prompt_np: Any,
    max_new: int,
    eos_id: int,
    pad_id: int,
    sup: Any,
    bsup: Any,
    languages: list[int],
    search: Mapping[str, Any],
) -> Any:
    """The prompt and the tokens after it. With `languages`, the second token of the prompt is found first."""
    import numpy as np

    if getattr(native, "has_tensor_api", False):
        if languages:
            others = np.ones(int(native.config["dec_vocab_size"]), dtype=bool)
            others[languages] = False
            others = np.flatnonzero(others).astype(np.int32)
            start = prompt_np[:, :1].copy()
            found = native.whisper_generate_greedy_tensor(torch, mel, start, 1, eos_id, pad_id, others, None)
            prompt_np = prompt_np.copy()
            prompt_np[:, 1] = found[:, 1]
        return native.whisper_generate_greedy_tensor(torch, mel, prompt_np, max_new, eos_id, pad_id, sup, bsup)
    return native.whisper_generate_device(
        int(mel.data_ptr()),
        True,
        int(mel.shape[0]),
        int(mel.shape[2]),
        prompt_np,
        max_new,
        eos_id,
        pad_id,
        sup,
        bsup,
        int(torch.cuda.current_stream(mel.device).cuda_stream),
        languages,
        **search,
    )


def _own_tokens(
    torch: Any, model: Any, encoded: Any, text: Any, prompt_len: int, sup: list[int], bsup: list[int], languages: list[int]
) -> Any:
    """`text` with the token that the original decoder itself chooses at each place, given the tokens before it.

    The prompt stays, but for a language that had to be found.
    """
    hidden = model.model.decoder(input_ids=text[:, :-1], encoder_hidden_states=encoded, use_cache=False)[0]
    own = text.clone()

    def best(states: Any, banned: list[int]) -> Any:
        logits = model.proj_out(states)
        return logits.index_fill_(-1, torch.tensor(banned, dtype=torch.long, device=text.device), -torch.inf).argmax(-1)

    states = hidden[:, prompt_len - 1 :]
    at_once = max(1, _LOGITS_AT_ONCE // int(model.config.vocab_size))
    own[:, prompt_len:] = torch.cat([best(part, sup) for part in states.flatten(0, 1).split(at_once)]).view(states.shape[:2])
    own[:, prompt_len] = best(states[:, 0], sup + bsup)
    if languages:
        named = torch.tensor(languages, device=text.device)
        own[:, 1] = named[model.proj_out(hidden[:, 0])[:, named].argmax(-1)]
    return own


def _text_of_the_model(
    torch: Any,
    model: Any,
    search: Any,
    mel: Any,
    drafts: Any,
    prompt_len: int,
    total: int,
    eos_id: int,
    pad_id: int,
    sup: list[int],
    bsup: list[int],
    languages: list[int],
) -> Any:
    """The texts that the model writes in its own precision, `drafts` being those of a search in FP16.

    One pass of the original decoder over a draft tells its own choice behind every token. Up to the first other choice the
    draft is the text of the model. There its own token goes in, and ``search(row, start)`` drafts the rest.
    """
    import numpy as np

    encoded = model.model.encoder(mel)[0]
    found: dict[int, Any] = {}
    open_rows = dict(enumerate(drafts))
    while open_rows:
        text = np.full((len(open_rows), max(map(len, open_rows.values()))), pad_id, dtype=np.int64)
        for place, row in zip(text, open_rows.values(), strict=True):
            place[: len(row)] = row
        rows = list(open_rows)
        kept = encoded if len(rows) == len(encoded) else encoded[rows]
        own = _own_tokens(torch, model, kept, torch.from_numpy(text).to(mel.device), prompt_len, sup, bsup, languages)
        again: dict[int, Any] = {}
        for b, draft, mine in zip(rows, text, own.cpu().numpy(), strict=True):
            ends = np.flatnonzero(draft[prompt_len:] == eos_id)
            length = prompt_len + int(ends[0]) + 1 if ends.size else len(open_rows[b])
            other = np.flatnonzero(draft[:length] != mine[:length])
            if not other.size:
                found[b] = draft[:length]
                continue
            at = int(other[0])
            start = np.append(draft[:at], mine[at])
            if at < prompt_len:
                start = np.append(start, draft[at + 1 : prompt_len])
            elif mine[at] == eos_id or len(start) == total:
                found[b] = start
                continue
            again[b] = search(b, start)
        open_rows = again
    out = np.full((len(found), max(map(len, found.values()))), pad_id, dtype=np.int32)
    for b, row in found.items():
        out[b, : len(row)] = row
    return out


def _run_generate_native(
    torch: Any,
    model: Any,
    native: Any,
    mel: Any,
    prompt_np: Any,
    max_new: int,
    eos_id: int,
    pad_id: int,
    sup: list[int],
    bsup: list[int],
    force_unique: bool,
    languages: list[int],
    no_timestamps: int | None,
    search: Mapping[str, Any],
) -> Any:
    """The tokens, or None if the model wrote timestamps: the original goes on from those with another search."""
    import numpy as np

    mel_c = mel.to(dtype=torch.float16).contiguous()
    sup_arr = np.asarray(sup, dtype=np.int32) if sup else None
    bsup_arr = np.asarray(bsup, dtype=np.int32) if bsup else None
    ids_np = _search_ids(torch, native, mel_c, prompt_np, max_new, eos_id, pad_id, sup_arr, bsup_arr, languages, search)
    prompt_len = int(prompt_np.shape[1])
    if mel.dtype != torch.float16:
        total = prompt_len + max_new

        def go_on(b: int, start: Any) -> Any:
            begin = bsup_arr if len(start) == prompt_len else None
            prompt = start[None].astype(np.int32)
            return _search_ids(
                torch, native, mel_c[b : b + 1], prompt, total - len(start), eos_id, pad_id, sup_arr, begin, [], search
            )[0]

        with torch.no_grad():
            ids_np = _text_of_the_model(
                torch, model, go_on, mel, ids_np, prompt_len, total, eos_id, pad_id, sup, bsup, languages
            )
    if no_timestamps is not None and (ids_np[:, prompt_len:] > no_timestamps).any():
        return None
    formatted = _format_whisper_generate_output(ids_np, prompt_len, eos_id, pad_id, force_unique)
    return torch.from_numpy(formatted).to(device=mel_c.device, dtype=torch.long)


def _prepare_cls_call(
    hooks: Any,
    torch: Any,
    model: Any,
    config: Any,
    native: Any,
    packed: PackedModel,
    fwd_sig: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> tuple[Any, bool] | str:
    bound = _bind_args(fwd_sig, args, kwargs, _ALLOWED_CLS_FWD)
    if isinstance(bound, str):
        return bound
    for key in ("head_mask", "encoder_outputs", "labels"):
        if bound.get(key) is not None:
            return f"{key} requires original"
    if hooks.config_flag(bound, config, "output_attentions"):
        return "output_attentions=True"
    if hooks.config_flag(bound, config, "output_hidden_states"):
        return "output_hidden_states=True"
    mel: Any = bound.get("input_features")
    if err := _validate_cuda_fp16(hooks, torch, model, mel, "input_features"):
        return err
    exp_t = int(native.config["enc_max_pos"]) * 2
    if mel.ndim != 3 or mel.shape[0] <= 0 or mel.shape[1] != int(native.config["n_mels"]) or mel.shape[2] != exp_t:
        return f"unsupported input_features shape {tuple(mel.shape)}"
    if not packed.unchanged(model):
        return "layers, config, or weights changed after loading"
    return mel, hooks.return_model_output(config, bound)


def _run_cls_native(torch: Any, native: Any, mel: Any, return_dict: bool) -> Any:
    outputs = importlib.import_module("transformers.modeling_outputs")
    mel_c = mel.contiguous()
    if getattr(native, "has_tensor_api", False):
        out = native.whisper_classify_tensor(torch, mel_c)
    else:
        dev = mel_c.device
        B, T_in = int(mel_c.shape[0]), int(mel_c.shape[2])
        out = torch.empty((B, int(native.config["num_labels"])), device=dev, dtype=torch.float16)
        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        native.whisper_classify_device(int(mel_c.data_ptr()), True, B, T_in, int(out.data_ptr()), True, stream)
    if not return_dict:
        return (out,)
    return outputs.SequenceClassifierOutput(loss=None, logits=out, hidden_states=None, attentions=None)


def _wrap_cls_forward(
    hooks: Any, torch: Any, model: Any, config: Any, native: Any, packed: PackedModel,
    spec: _WhisperSpec, record: dict[str, Any],
) -> Any:
    original_fwd = model.forward
    fwd_sig = signature(original_fwd)

    @wraps(original_fwd)
    def cls_forward(*call_args: Any, **call_kwargs: Any) -> Any:
        prepared = _prepare_cls_call(
            hooks, torch, model, config, native, packed, fwd_sig, call_args, call_kwargs
        )
        if isinstance(prepared, str):
            return hooks.delegate(record, original_fwd, prepared, *call_args, **call_kwargs)
        mel, ret_dict = prepared
        return hooks.run_accelerated(
            record, f"asr_ext {spec.cls_name}.forward", _run_cls_native, torch, native, mel, ret_dict
        )

    return cls_forward


def _wrap_seq2seq_forward(
    hooks: Any, torch: Any, model: Any, config: Any, native: Any, packed: PackedModel,
    spec: _WhisperSpec, record: dict[str, Any],
) -> Any:
    original_fwd = model.forward
    fwd_sig = signature(original_fwd)

    @wraps(original_fwd)
    def seq2seq_forward(*call_args: Any, **call_kwargs: Any) -> Any:
        windows = _WINDOWS.get()
        if _IN_DELEGATED_GEN.get() and windows is None:
            return original_fwd(*call_args, **call_kwargs)
        prepared = _prepare_seq2seq_call(
            hooks, torch, model, config, native, packed, fwd_sig, call_args, call_kwargs
        )
        if windows is not None:  # a step of `generate`, which looks for the language here and counts as one call
            if isinstance(prepared, str):
                return original_fwd(*call_args, **call_kwargs)
            mel, enc_t, dec_ids, dec_mask, ret_dict = prepared
            return _run_seq2seq_native(torch, native, mel, enc_t, dec_ids, dec_mask, spec, ret_dict)
        if isinstance(prepared, str):
            return hooks.delegate(record, original_fwd, prepared, *call_args, **call_kwargs)
        mel, enc_t, dec_ids, dec_mask, ret_dict = prepared
        return hooks.run_accelerated(
            record,
            f"asr_ext {spec.cls_name}.forward",
            _run_seq2seq_native,
            torch, native, mel, enc_t, dec_ids, dec_mask, spec, ret_dict,
        )

    return seq2seq_forward


def _wrap_generate(
    hooks: Any, torch: Any, model: Any, native: Any, packed: PackedModel,
    spec: _WhisperSpec, record: dict[str, Any],
) -> Any:
    original_gen = model.generate

    def give_back(reason: str, call_args: Any, call_kwargs: Any) -> Any:
        tok = _IN_DELEGATED_GEN.set(True)
        try:
            return hooks.delegate(record, original_gen, reason, *call_args, **call_kwargs)
        finally:
            _IN_DELEGATED_GEN.reset(tok)

    @wraps(original_gen)
    def generate(*call_args: Any, **call_kwargs: Any) -> Any:
        with torch.no_grad():  # generate never records gradients, whatever its caller has set
            prepared = _prepare_generate_call(hooks, torch, model, native, packed, call_args, call_kwargs)
        if isinstance(prepared, str):
            return give_back(prepared, call_args, call_kwargs)
        where = f"asr_ext {spec.cls_name}.generate"
        if isinstance(prepared, _Windows):
            return hooks.run_accelerated(record, where, _run_windows, original_gen, prepared, call_args, call_kwargs)
        mel, *rest = prepared
        ids = hooks.run_accelerated(
            record,
            where,
            _run_generate_native,
            torch, model, native, mel, *rest,
        )
        if ids is None:
            return give_back("timestamps without return_timestamps", call_args, call_kwargs)
        return ids

    return generate


def _wrap_windows(torch: Any, model: Any) -> Any:
    original_windows = model.generate_with_fallback

    @wraps(original_windows)
    def generate_with_fallback(*call_args: Any, **call_kwargs: Any) -> Any:
        windows = _WINDOWS.get()
        if windows is None:
            return original_windows(*call_args, **call_kwargs)
        return _window_texts(torch, windows, call_kwargs)

    return generate_with_fallback


def _setup(
    hooks: Any,
    engine_cls: Any,
    cache_dir: str | Path | None,
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    spec = _spec_for(model)
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("model has no config")

    source = hooks.pretrained_reference(ref, model, options)
    native = engine_cls.from_pretrained(source, cache_dir=cache_dir)
    if mismatch := _config_mismatch(config, native.config, spec):
        native.close()
        raise ValueError(f"unsupported Whisper config: {mismatch}")

    native.closes_without_memory = True  # its weights and buffers would leave too little to the original
    torch = hooks.torch_module()
    packed = PackedModel(torch, model)
    record.update(
        arch="whisper",
        model_class=spec.cls_name,
        precision="fp16",
        effective_precision="fp16",
    )
    if spec.is_cls:
        return native, {"forward": _wrap_cls_forward(hooks, torch, model, config, native, packed, spec, record)}

    replacements: dict[str, Any] = {
        "forward": _wrap_seq2seq_forward(hooks, torch, model, config, native, packed, spec, record)
    }
    if spec.is_cond_gen:
        replacements["generate"] = _wrap_generate(hooks, torch, model, native, packed, spec, record)
        if hasattr(native, "whisper_times") and hasattr(model, "generate_with_fallback"):
            replacements["generate_with_fallback"] = _wrap_windows(torch, model)
    return native, replacements


def install(
    hooks: Any,
    patches: Any,
    engine_cls: Any,
    *,
    cache_dir: str | Path | None = None,
) -> bool:
    """Patch HF Whisper ``from_pretrained`` loaders."""
    loader = patches.loader(
        lambda model, ref, args, options, record: _setup(
            hooks, engine_cls, cache_dir, model, ref, args, options, record
        ),
        matches=lambda model, _ref: _is_supported_class(model),
    )
    return bool(
        patches.install(
            *(("transformers", cls, "from_pretrained", loader) for cls in _LOADER_CLASSES),
            *_sound_files.targets("AutomaticSpeechRecognitionPipeline"),
            (*_whisper_chunks.TARGET, _whisper_chunks.find_longest_common_sequence),
            cache_dir=cache_dir,
        )
    )
