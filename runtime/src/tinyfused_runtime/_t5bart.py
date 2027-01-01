# SPDX-License-Identifier: MIT
"""Drop-in Hugging Face runtime hook for T5 / Flan-T5 / mT5 / UMT5 / BART / mBART.

Accelerates real Transformers ``forward()`` and ``generate()`` calls through the
native Bare-CUDA ``t5bart`` engine while failing closed to the original model on
any unsupported dtype, device, forward kwarg, generation option, or weight/config
mutation. Every call increments real ``accelerated`` / ``original`` counters in
``model.tinyfused["calls"]`` and process-wide telemetry.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from functools import partial, wraps
from inspect import signature
from typing import Any, NamedTuple

from ._dropin_shared import switched_off
from ._generation_methods import preserve_methods
from ._torch_state import fp16_only, own_calls, refused_context
from ._vision import PackedModel

SUPPORTED_MODEL_TYPES = frozenset({"t5", "mt5", "umt5", "bart", "mbart"})
_IN_DELEGATED_GENERATE: ContextVar[bool] = ContextVar(
    "_t5bart_in_delegated_generate", default=False
)

_ENCODER_CLASSES = frozenset(
    {"T5EncoderModel", "MT5EncoderModel", "UMT5EncoderModel"}
)
_SEQ2SEQ_LM_CLASSES = frozenset(
    {
        "T5ForConditionalGeneration",
        "MT5ForConditionalGeneration",
        "UMT5ForConditionalGeneration",
        "BartForConditionalGeneration",
        "MBartForConditionalGeneration",
    }
)

# generate() kwargs that the native greedy and beam searches reproduce faithfully.
_ALLOWED_GENERATE_KWARGS = frozenset(
    {
        "inputs",
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "max_length",
        "min_length",
        "min_new_tokens",
        "do_sample",
        "num_beams",
        "num_return_sequences",
        "forced_bos_token_id",
        "forced_eos_token_id",
        "no_repeat_ngram_size",
        "decoder_start_token_id",
        "eos_token_id",
        "pad_token_id",
        "early_stopping",
        "length_penalty",
        "use_cache",
        "generation_config",
    }
)

_HANDLED_GEN_CFG_FIELDS = (
    "min_length",
    "min_new_tokens",
    "no_repeat_ngram_size",
    "early_stopping",
    "length_penalty",
    "use_cache",
)

# Seq2seq LM families whose FP16 decoder logits exceed the locked D2 3e-3 cap on real
# released checkpoints. They run the original unless the backend computes them in FP32;
# encoder-only classes stay native.
_D2_DELEGATED_SEQ2SEQ = {
    "umt5": "UMT5 seq2seq FP16 logits exceed the D2 3e-3 cap; UMT5EncoderModel only",
    "mbart": "mBART seq2seq FP16 logits exceed the D2 3e-3 cap",
}

# Classes whose released weights lose too much in FP16: a backend that can computes them in FP32. Worst logits error of
# google/mt5-small and google/umt5-small over 58 rows: 1.1e-1 and 4.3e-2 in FP16, 1.2e-4 and 9.0e-5 in FP32. The encoder
# of mT5 has 1.69e-3 in FP16, where stock has 1.64e-3; that of UMT5 is closer than stock.
_FP32_CLASSES = frozenset({"MT5EncoderModel", "MT5ForConditionalGeneration", "UMT5ForConditionalGeneration"})

_ENCODER_FORWARD_KWARGS = frozenset({"input_ids", "attention_mask", "return_dict"})
_SEQ2SEQ_FORWARD_KWARGS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "decoder_input_ids",
        "decoder_attention_mask",
        "use_cache",
        "return_dict",
    }
)


def matches_model(model: Any, _ref: Any = None) -> bool:
    """Return True only for supported T5/mT5/UMT5/BART/mBART HF classes."""
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    if model_type not in SUPPORTED_MODEL_TYPES:
        return False
    cls_name = type(model).__name__
    return cls_name in _ENCODER_CLASSES or cls_name in _SEQ2SEQ_LM_CLASSES


# Largest encoder inputs, rows * length * d_model**2, for which a native model in FP32 takes less time than the
# original as it is called here, in FP16 without torch.compile. google/umt5-small on the RTX 3090: the encoder takes
# 3 us per token in FP32, while the original needs 12 ms up to 4096 tokens because it launches so many operations.
# With torch.compile the original encoder is the faster one from 192 tokens on (2.5 against 4.7 ms at 8 x 192).
# generate() with 48 new tokens is ahead of compiled steps too: 114 against 123 ms at 64 x 192 = 12288 tokens. Larger
# inputs were not measured.
_FP32_FORWARD_SIZE = 4096 * 512**2
_FP32_GENERATE_SIZE = 12288 * 512**2
_FP32_REASON = "input too large for FP32 to be faster than the original in FP16"


# Single inputs of T5, FLAN-T5 and BART come out farther from FP32 than the original in FP16 does, though most are
# closer. generate() keeps the same tokens and stays accelerated.
_FP16_LOGITS_REASON = "logits of a whole decoder pass: the original in FP16 can be closer to FP32"


def _too_large_for_fp32(native: Any, input_ids: Any, limit: int) -> bool:
    if getattr(native, "precision", "fp16") != "fp32":
        return False
    return int(input_ids.shape[0]) * int(input_ids.shape[1]) * int(native.d_model) ** 2 > limit


def needs_fp32(model: Any) -> bool:
    """Return True for a model that keeps its error within the limits only in FP32."""
    return type(model).__name__ in _FP32_CLASSES


class _ModelCheckpoint:
    """Tracks model weights & config via PackedModel with O(1) steady-state overhead."""

    def __init__(self, torch: Any, model: Any, hooked_sub: Any | None = None) -> None:
        if hooked_sub is not None and "forward" in vars(hooked_sub):
            raise ValueError("encoder.forward already replaced")
        ignored = ("forward",) if hooked_sub is not None else ()
        self._packed = PackedModel(torch, model, ignored=ignored)
        self._config = deepcopy(model.config)
        self._hooked_sub = hooked_sub
        self._sub_route: Any | None = None
        self._other_forwards: tuple[tuple[Any, Any], ...] = (
            tuple(
                (m, vars(m).get("forward"))
                for m in model.modules()
                if m is not model and m is not hooked_sub
            )
            if hooked_sub is not None
            else ()
        )

    def _sub_forwards_unchanged(self) -> bool:
        if self._hooked_sub is None:
            return True
        cur = vars(self._hooked_sub).get("forward")
        if self._sub_route is None:
            if (
                type(cur).__name__ != "_InstanceRoute"
                or getattr(cur, "_owner", None) is not self._hooked_sub
                or getattr(cur, "_attribute", None) != "forward"
            ):
                return False
            self._sub_route = cur
        elif cur is not self._sub_route:
            return False
        return all(vars(m).get("forward") is orig for m, orig in self._other_forwards)

    def matches(self, _torch: Any, model: Any, _device: Any) -> bool:
        return bool(
            model.config == self._config
            and self._packed.unchanged(model)
            and self._sub_forwards_unchanged()
        )


def _valid_device(hooks: Any, torch: Any, device: Any) -> bool:
    if getattr(hooks, "_BACKEND", "cuda") == "metal":
        return bool(getattr(device, "type", None) == "mps")
    return bool(
        getattr(device, "type", None) == "cuda"
        and (device.index in (None, 0))
        and torch.cuda.current_device() == 0
    )


def _valid_token_tensor(torch: Any, tensor: Any, device: Any) -> bool:
    return bool(
        isinstance(tensor, torch.Tensor)
        and tensor.layout == torch.strided
        and tensor.dtype in (torch.int32, torch.int64)
        and tensor.ndim == 2
        and tensor.shape[0] > 0
        and tensor.shape[1] > 0
        and tensor.device == device
    )


def _valid_mask_tensor(
    torch: Any, mask: Any, shape: tuple[int, int], device: Any
) -> bool:
    if mask is None:
        return True
    return bool(
        isinstance(mask, torch.Tensor)
        and mask.layout == torch.strided
        and mask.dtype in (torch.int32, torch.int64, torch.bool)
        and tuple(mask.shape) == shape
        and mask.device == device
    )


def _check_pos_limit(native: Any, length: int) -> bool:
    return not native.has_pos_emb or length + native.pos_offset <= native.max_pos


def _single_int_or_none(value: Any, vocab_size: int) -> tuple[bool, int | None]:
    if value is None:
        return True, None
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            return False, None
        value = value[0]
    if type(value) is int and 0 <= value < vocab_size:
        return True, value
    return False, None


class _GreedyRequest(NamedTuple):
    input_ids: Any
    attention_mask: Any
    max_new_tokens: int
    decoder_start_token_id: int
    eos_token_id: int
    pad_token_id: int
    forced_bos_token_id: int | None
    forced_eos_token_id: int | None
    min_length: int
    no_repeat_ngram_size: int
    num_beams: int = 1
    length_penalty: float = 1.0
    early_stopping: bool | str = False


class _SpecialTokens(NamedTuple):
    start_id: int
    eos_id: int
    pad_id: int
    forced_bos: int | None
    forced_eos: int | None


def _is_default_length(config: Any, length: int) -> bool:
    kind = type(config)
    return kind.__name__ == "GenerationConfig" and length == kind().max_length


def _library_defaults(config: Any) -> dict[str, Any]:
    """Return what Transformers 5 puts in settings that nobody set. Transformers 4 has it in the class."""
    defaults = getattr(config, "_get_default_generation_params", None)
    return defaults() if callable(defaults) else {}


def _generation_config(model: Any, kwargs: dict[str, Any]) -> Any:
    """Return the settings below the other arguments, or why they are not supported.

    A ``generation_config`` argument, as pipelines pass it, goes over the config of the model.
    """
    config = getattr(model, "generation_config", None)
    given = kwargs.get("generation_config")
    if config is None:
        return "missing generation_config"
    if given is None:
        return config
    merge = getattr(model, "_prepare_generation_config", None)
    if merge is None or type(given) is not type(config):
        return "unsupported generation_config argument"
    merged = merge(given)[0]
    # generate() has written its defaults too. Unset, they mean the same here, but a length that was set does not.
    length_set = given.max_length is not None or config.max_length is not None
    for name, value in _library_defaults(config).items():
        if getattr(merged, name, None) == value and not (name == "max_length" and length_set):
            setattr(merged, name, None)
    return merged


def _resolve_token_limit(
    setting: Callable[..., Any], gen_cfg: Any, kwargs: dict[str, Any]
) -> int | None:
    limit = setting("max_new_tokens")
    if limit is not None:
        return limit if type(limit) is int and 1 <= limit <= 0x7FFFFFFF else None
    length = setting("max_length")
    if length is None and (default := _library_defaults(gen_cfg).get("max_length")):
        return default  # Transformers 5 counts its default without the start token
    if type(length) is not int or not 2 <= length <= 0x7FFFFFFF:
        return None
    unset = kwargs.get("max_length") is None and _is_default_length(gen_cfg, length)
    return length if unset else length - 1


def _check_beams(
    setting: Callable[..., Any], native: Any, tokens: _SpecialTokens, beams: int, rows: int
) -> str | None:
    """Return why the native beam search cannot run this request, None when it can."""
    most = getattr(native, "max_beams", 0)
    if beams > most:
        return f"num_beams={beams} exceeds the native limit of {most}"
    if rows * beams > native.max_beam_rows:
        return f"batch*num_beams={rows * beams} exceeds the native limit of {native.max_beam_rows}"
    vocab = getattr(native, "vocab_size", None)
    if vocab is not None and int(vocab) < 2 * beams + 1:
        return f"vocab_size={vocab} too small for num_beams={beams}"
    penalty = setting("length_penalty", 1.0)
    # The range compared with Transformers. Strong penalties in long searches push
    # its scores below the -1e9 that it gives to empty places.
    if type(penalty) not in (int, float) or not -1 <= penalty <= 4:
        return f"length_penalty={penalty!r} with num_beams={beams}"
    if tokens.forced_eos not in (None, tokens.eos_id):
        return f"forced_eos_token_id={tokens.forced_eos!r} with num_beams={beams}"
    return None


def _check_search(
    setting: Callable[..., Any], native: Any, tokens: _SpecialTokens, beams: int, ids: Any, mask: Any
) -> str | None:
    if beams > 1:
        beam_reason = _check_beams(setting, native, tokens, beams, int(ids.shape[0]))
        if beam_reason:
            return beam_reason
    vocab = getattr(native, "vocab_size", None)
    if vocab is not None and hasattr(ids, "min") and hasattr(ids, "max"):
        if int(ids.min().item()) < 0 or int(ids.max().item()) >= int(vocab):
            return "input_ids out of vocabulary range"
    if mask is not None and hasattr(mask, "ne"):
        if bool(((mask != 0) & (mask != 1)).any().item()):
            return "non-binary attention_mask"
    if mask is None and tokens.pad_id != tokens.eos_id and bool(ids.eq(tokens.pad_id).any()):
        # Transformers 4 infers a mask from the padding here, Transformers 5 attends to it.
        return "padding in input_ids without an attention_mask, pass the one of the tokenizer"
    return None


def _check_generate_strategy(
    hooks: Any, gen_cfg: Any, setting: Callable[..., Any]
) -> str | None:
    if setting("do_sample", False):
        return "do_sample=True"
    beams = setting("num_beams", 1)
    if type(beams) is not int or beams < 1:
        return f"num_beams={beams!r}"
    early = setting("early_stopping", False)
    if type(early) not in (bool, str) or early not in (False, True, "never"):
        return f"early_stopping={early!r}"
    n_ret = setting("num_return_sequences", 1)
    if type(n_ret) is not int or n_ret != 1:
        return f"num_return_sequences={n_ret!r}"
    if not hooks.generation_settings_supported(gen_cfg, *_HANDLED_GEN_CFG_FIELDS):
        return "unsupported generation_config settings"
    return None


def _resolve_special_tokens(
    model: Any, native: Any, setting: Callable[..., Any]
) -> _SpecialTokens | str:
    vocab = native.vocab_size
    # generate() asks generation_config alone: a token that is None there is off, whatever model.config says.
    ok_s, start_id = _single_int_or_none(setting("decoder_start_token_id", setting("bos_token_id")), vocab)
    if not ok_s or start_id is None:
        return "missing decoder_start_token_id"
    ok_e, eos_id = _single_int_or_none(setting("eos_token_id"), vocab)
    if not ok_e or eos_id is None:
        return "unsupported eos_token_id"
    ok_p, pad_id = _single_int_or_none(setting("pad_token_id"), vocab)
    if not ok_p:
        return "unsupported pad_token_id"
    ok_fb, forced_bos = _single_int_or_none(setting("forced_bos_token_id"), vocab)
    ok_fe, forced_eos = _single_int_or_none(setting("forced_eos_token_id"), vocab)
    if not ok_fb or not ok_fe:
        return "invalid forced_bos_token_id or forced_eos_token_id"
    tokens = _SpecialTokens(
        start_id, eos_id, eos_id if pad_id is None else pad_id, forced_bos, forced_eos
    )
    if getattr(native, "fixed_tokens", False):
        for name, token in (("decoder_start", start_id), ("eos", eos_id), ("pad", tokens.pad_id)):
            if token != getattr(native, f"{name}_token_id"):
                return f"{name}_token_id={token} is not that of the model"
    return tokens


def _resolve_constraints(
    setting: Callable[..., Any], limit: int
) -> tuple[int, int] | str:
    raw_min_len = setting("min_length", 0)
    raw_min_new = setting("min_new_tokens")
    if raw_min_new is None:
        raw_min_new = 0
    else:
        raw_min_len = 0  # as in the original, a number of new tokens replaces the length
    if type(raw_min_len) is not int or raw_min_len < 0:
        return f"invalid min_length={raw_min_len!r}"
    if type(raw_min_new) is not int or raw_min_new < 0:
        return f"invalid min_new_tokens={raw_min_new!r}"
    eff_min_len = max(raw_min_len, (raw_min_new + 1) if raw_min_new > 0 else 0)
    if eff_min_len > limit + 1:
        return "min_length exceeds max_length"
    ngram = setting("no_repeat_ngram_size", 0)
    if type(ngram) is not int or ngram < 0:
        return f"invalid no_repeat_ngram_size={ngram!r}"
    return eff_min_len, ngram


def _extract_generate_inputs(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any] | str:
    found = [
        *args,
        *(
            kwargs[k]
            for k in ("input_ids", "inputs")
            if k in kwargs and kwargs[k] is not None
        ),
    ]
    if len(found) != 1:
        return "expected single input_ids tensor"
    input_ids = found[0]
    device = hooks.model_device(model)
    if not _valid_device(hooks, torch, device):
        return f"unsupported device {device}"
    if not _valid_token_tensor(torch, input_ids, device):
        return "invalid input_ids tensor"
    mask = kwargs.get("attention_mask")
    shape = (int(input_ids.shape[0]), int(input_ids.shape[1]))
    if not _valid_mask_tensor(torch, mask, shape, device):
        return "invalid attention_mask tensor"
    if not _check_pos_limit(native, shape[1]):
        return "sequence length exceeds max_pos"
    return input_ids, mask


def _check_generate_env(
    hooks: Any, torch: Any, model: Any, kwargs: dict[str, Any]
) -> Any:
    if getattr(model, "training", False) or hooks.autocast_enabled(torch, model):
        return "training or autocast mode"
    dtype = hooks.model_dtype(model)
    if dtype not in (torch.float16, torch.float32):
        return f"unsupported model dtype {dtype}"
    extra = sorted(set(kwargs) - _ALLOWED_GENERATE_KWARGS)
    if extra:
        return f"unsupported generate kwargs: {', '.join(extra)}"
    settings = _generation_config(model, kwargs)
    off = None if isinstance(settings, str) else switched_off(settings, kwargs)
    return f"{off}=None" if off else settings


def _parse_generate_request(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> _GreedyRequest | str:
    gen_cfg = _check_generate_env(hooks, torch, model, kwargs)
    if isinstance(gen_cfg, str):
        return gen_cfg
    setting = partial(hooks.generation_setting, gen_cfg, kwargs)
    if type(kwargs.get("use_cache", setting("use_cache", True))) is not bool:
        return "use_cache is neither True nor False"
    if err := _check_generate_strategy(hooks, gen_cfg, setting):
        return err
    tensors = _extract_generate_inputs(hooks, torch, model, native, args, kwargs)
    if isinstance(tensors, str):
        return tensors
    limit = _resolve_token_limit(setting, gen_cfg, kwargs)
    if limit is None or not _check_pos_limit(native, limit + 1):
        return "invalid max_new_tokens / max_length"
    tokens = _resolve_special_tokens(model, native, setting)
    if isinstance(tokens, str):
        return tokens
    constraints = _resolve_constraints(setting, limit)
    if isinstance(constraints, str):
        return constraints
    beams = setting("num_beams", 1)
    if err := _check_search(setting, native, tokens, beams, *tensors):
        return err
    return _GreedyRequest(
        input_ids=tensors[0],
        attention_mask=tensors[1],
        max_new_tokens=limit,
        decoder_start_token_id=tokens.start_id,
        eos_token_id=tokens.eos_id,
        pad_token_id=tokens.pad_id,
        # As in the original, the last token is the end, also where it is the first one.
        forced_bos_token_id=tokens.forced_bos if limit > 1 or tokens.forced_eos is None else None,
        forced_eos_token_id=tokens.forced_eos,
        min_length=constraints[0],
        no_repeat_ngram_size=constraints[1],
        num_beams=beams,
        length_penalty=float(setting("length_penalty", 1.0)) if beams > 1 else 1.0,
        early_stopping=setting("early_stopping", False) if beams > 1 else False,
    )


def _merge_positional(
    args: tuple[Any, ...], kwargs: dict[str, Any], names: tuple[str, ...]
) -> dict[str, Any] | str:
    if len(args) > len(names):
        return "positional forward args"
    merged = dict(kwargs)
    for name, val in zip(names, args):
        if name in merged:
            return f"duplicate {name}"
        merged[name] = val
    return merged


def _check_common_forward_kwargs(
    hooks: Any,
    model: Any,
    kwargs: dict[str, Any],
    allowed: frozenset[str],
) -> str | None:
    bad = sorted(
        k for k, v in kwargs.items() if k not in allowed and v is not None and v is not False
    )
    if bad:
        return f"unsupported forward kwargs: {', '.join(bad)}"
    if hooks.config_flag(kwargs, model.config, "output_attentions") or hooks.config_flag(
        kwargs, model.config, "output_hidden_states"
    ):
        return "output_attentions/output_hidden_states"
    return None


def _validate_encoder_call(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any, Any, bool] | str:
    merged = _merge_positional(args, kwargs, ("input_ids", "attention_mask"))
    if isinstance(merged, str):
        return merged
    if err := _check_common_forward_kwargs(hooks, model, merged, _ENCODER_FORWARD_KWARGS):
        return err
    dtype = hooks.model_dtype(model)
    if dtype != torch.float16:
        return fp16_only(dtype)
    input_ids, mask = merged.get("input_ids"), merged.get("attention_mask")
    device = hooks.model_device(model)
    if not hooks.inference_context(torch, model, input_ids):
        return refused_context(model, "autocast")
    if (
        input_ids is None
        or not _valid_device(hooks, torch, device)
        or not _valid_token_tensor(torch, input_ids, device)
    ):
        return "invalid input_ids or device"
    shape = (int(input_ids.shape[0]), int(input_ids.shape[1]))
    if not _valid_mask_tensor(torch, mask, shape, device) or not _check_pos_limit(native, shape[1]):
        return "invalid attention_mask or sequence length"
    ret_dict = hooks.return_model_output(model.config, merged)
    return input_ids, mask, device, dtype, ret_dict


def _make_encoder_forward(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
    *,
    target: Any | None = None,
) -> Callable[..., Any]:
    original = (model if target is None else target).forward
    from transformers import modeling_outputs  # type: ignore[import-not-found]

    # T5 has one class for both stacks, so its encoder returns the output of a decoder without a cache.
    output = (
        modeling_outputs.BaseModelOutput
        if native.arch in ("bart", "mbart")
        else modeling_outputs.BaseModelOutputWithPastAndCrossAttentions
    )

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if _IN_DELEGATED_GENERATE.get():
            return original(*args, **kwargs)
        torch = hooks.torch_module()
        parsed = _validate_encoder_call(hooks, torch, model, native, args, kwargs)
        if isinstance(parsed, str):
            return hooks.delegate(record, original, parsed, *args, **kwargs)
        input_ids, mask, device, dtype, ret_dict = parsed
        if _too_large_for_fp32(native, input_ids, _FP32_FORWARD_SIZE):
            return hooks.delegate(record, original, _FP32_REASON, *args, **kwargs)
        if not checkpoint.matches(torch, model, device):
            return hooks.delegate(record, original, "modified t5bart model", *args, **kwargs)

        def infer() -> Any:
            if getattr(native, "has_typed_device_api", False):
                out = native.encode_tensor(input_ids, attention_mask=mask, dtype=dtype)
            else:
                B, S = int(input_ids.shape[0]), int(input_ids.shape[1])
                ids_i32 = input_ids.to(dtype=torch.int32).contiguous()
                mask_i32 = mask.to(dtype=torch.int32).contiguous() if mask is not None else None
                out = torch.empty((B, S, native.d_model), dtype=dtype, device=device)
                stream = int(torch.cuda.current_stream(device).cuda_stream)
                native.encode_device(
                    int(ids_i32.data_ptr()),
                    int(mask_i32.data_ptr()) if mask_i32 is not None else 0,
                    B,
                    S,
                    int(out.data_ptr()),
                    dtype == torch.float16,
                    stream,
                )
            return output(last_hidden_state=out) if ret_dict else (out,)

        return hooks.run_accelerated(record, "t5bart encoder forward", infer)

    return forward


class _Seq2SeqCall(NamedTuple):
    input_ids: Any
    enc_mask: Any
    dec_ids: Any
    dec_mask: Any
    device: Any
    dtype: Any
    ret_dict: bool


def _validate_seq2seq_tensors(
    hooks: Any,
    torch: Any,
    native: Any,
    device: Any,
    input_ids: Any,
    enc_mask: Any,
    dec_ids: Any,
    dec_mask: Any,
) -> str | None:
    if not _valid_device(hooks, torch, device):
        return f"unsupported device {device}"
    if not _valid_token_tensor(torch, input_ids, device) or not _valid_token_tensor(
        torch, dec_ids, device
    ):
        return "invalid input_ids/decoder_input_ids"
    B, S_enc = int(input_ids.shape[0]), int(input_ids.shape[1])
    if int(dec_ids.shape[0]) != B:
        return "batch size mismatch"
    S_dec = int(dec_ids.shape[1])
    if not _valid_mask_tensor(torch, enc_mask, (B, S_enc), device) or not _valid_mask_tensor(
        torch, dec_mask, (B, S_dec), device
    ):
        return "invalid attention_mask"
    if not _check_pos_limit(native, S_enc) or not _check_pos_limit(native, S_dec):
        return "sequence length exceeds max_pos"
    return None


def _validate_seq2seq_call(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> _Seq2SeqCall | str:
    merged = _merge_positional(
        args, kwargs, ("input_ids", "attention_mask", "decoder_input_ids", "decoder_attention_mask")
    )
    if isinstance(merged, str):
        return merged
    if err := _check_common_forward_kwargs(hooks, model, merged, _SEQ2SEQ_FORWARD_KWARGS):
        return err
    if hooks.config_flag(merged, model.config, "use_cache"):
        return "use_cache=True (past_key_values requested)"
    dtype = hooks.model_dtype(model)
    if dtype != torch.float16:
        return fp16_only(dtype)
    input_ids, dec_ids = merged.get("input_ids"), merged.get("decoder_input_ids")
    if input_ids is None or dec_ids is None:
        return "missing input_ids or decoder_input_ids"
    if not hooks.inference_context(torch, model, input_ids):
        return refused_context(model, "autocast")
    device = hooks.model_device(model)
    enc_mask, dec_mask = merged.get("attention_mask"), merged.get("decoder_attention_mask")
    if err := _validate_seq2seq_tensors(
        hooks, torch, native, device, input_ids, enc_mask, dec_ids, dec_mask
    ):
        return err
    ret_dict = hooks.return_model_output(model.config, merged)
    return _Seq2SeqCall(input_ids, enc_mask, dec_ids, dec_mask, device, dtype, ret_dict)


def _make_seq2seq_forward(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
) -> Callable[..., Any]:
    original = model.forward
    from transformers.modeling_outputs import Seq2SeqLMOutput

    def _delegate_forward(reason: str, *args: Any, **kwargs: Any) -> Any:
        token = _IN_DELEGATED_GENERATE.set(True)
        try:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        finally:
            _IN_DELEGATED_GENERATE.reset(token)

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if _IN_DELEGATED_GENERATE.get():
            return original(*args, **kwargs)
        torch = hooks.torch_module()
        call = _validate_seq2seq_call(hooks, torch, model, native, args, kwargs)
        if isinstance(call, str):
            return _delegate_forward(call, *args, **kwargs)
        if getattr(native, "precision", "fp16") != "fp32":
            return _delegate_forward(_FP16_LOGITS_REASON, *args, **kwargs)
        if _too_large_for_fp32(native, call.input_ids, _FP32_FORWARD_SIZE):
            return _delegate_forward(_FP32_REASON, *args, **kwargs)
        if not checkpoint.matches(torch, model, call.device):
            return _delegate_forward("modified t5bart model", *args, **kwargs)

        def infer() -> Any:
            if getattr(native, "has_typed_device_api", False):
                logits, enc_hidden = native.decode_logits_tensor(
                    call.input_ids,
                    call.dec_ids,
                    attention_mask=call.enc_mask,
                    decoder_attention_mask=call.dec_mask,
                    dtype=call.dtype,
                    return_encoder_hidden=True,
                )
            else:
                B, S_enc = int(call.input_ids.shape[0]), int(call.input_ids.shape[1])
                S_dec = int(call.dec_ids.shape[1])
                enc_i32 = call.input_ids.to(dtype=torch.int32).contiguous()
                dec_i32 = call.dec_ids.to(dtype=torch.int32).contiguous()
                em_i32 = call.enc_mask.to(dtype=torch.int32).contiguous() if call.enc_mask is not None else None
                dm_i32 = call.dec_mask.to(dtype=torch.int32).contiguous() if call.dec_mask is not None else None
                logits = torch.empty((B, S_dec, native.vocab_size), dtype=call.dtype, device=call.device)
                enc_hidden = torch.empty((B, S_enc, native.d_model), dtype=call.dtype, device=call.device)
                stream = int(torch.cuda.current_stream(call.device).cuda_stream)
                native.decode_logits_device(
                    int(enc_i32.data_ptr()),
                    int(em_i32.data_ptr()) if em_i32 is not None else 0,
                    B,
                    S_enc,
                    int(dec_i32.data_ptr()),
                    int(dm_i32.data_ptr()) if dm_i32 is not None else 0,
                    S_dec,
                    int(logits.data_ptr()),
                    int(enc_hidden.data_ptr()),
                    call.dtype == torch.float16,
                    stream,
                )
            if call.ret_dict:
                return Seq2SeqLMOutput(logits=logits, encoder_last_hidden_state=enc_hidden)
            return (logits, enc_hidden)

        return hooks.run_accelerated(record, "t5bart seq2seq forward", infer)

    return forward


def _beam_fill(model: Any, req: _GreedyRequest) -> int:
    """Return what stands behind a finished text. Releases with a beam scorer keep a padding token of 0, later ones do not."""
    search = getattr(type(model), "_beam_search", None)
    scorer = search is not None and "beam_scorer" in signature(search).parameters
    return req.pad_token_id if scorer else req.pad_token_id or req.eos_token_id


def _make_seq2seq_generate(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
) -> Callable[..., Any]:
    original = model.generate

    def _delegate_generate(reason: str, *args: Any, **kwargs: Any) -> Any:
        token = _IN_DELEGATED_GENERATE.set(True)
        try:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        finally:
            _IN_DELEGATED_GENERATE.reset(token)

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        torch = hooks.torch_module()
        req = _parse_generate_request(hooks, torch, model, native, args, kwargs)
        if isinstance(req, str):
            return _delegate_generate(req, *args, **kwargs)
        if _too_large_for_fp32(native, req.input_ids, _FP32_GENERATE_SIZE):
            return _delegate_generate(_FP32_REASON, *args, **kwargs)
        device = req.input_ids.device
        if own_calls(model) or not checkpoint.matches(torch, model, device):
            return _delegate_generate("modified t5bart model", *args, **kwargs)

        def search() -> Any:
            return native.generate_beam_tensor(
                req.input_ids,
                req.max_new_tokens,
                num_beams=req.num_beams,
                attention_mask=req.attention_mask,
                decoder_start_token_id=req.decoder_start_token_id,
                eos_token_id=req.eos_token_id,
                fill_token_id=_beam_fill(model, req),
                forced_bos_token_id=req.forced_bos_token_id,
                forced_eos=req.forced_eos_token_id is not None,
                min_length=req.min_length,
                no_repeat_ngram_size=req.no_repeat_ngram_size,
                length_penalty=req.length_penalty,
                early_stopping=req.early_stopping,
            )

        def infer() -> Any:
            if getattr(native, "has_typed_device_api", False):
                return native.generate_greedy_tensor(
                    req.input_ids,
                    req.max_new_tokens,
                    attention_mask=req.attention_mask,
                    decoder_start_token_id=req.decoder_start_token_id,
                    eos_token_id=req.eos_token_id,
                    pad_token_id=req.pad_token_id,
                    forced_bos_token_id=req.forced_bos_token_id,
                    forced_eos_token_id=req.forced_eos_token_id,
                    min_length=req.min_length,
                    no_repeat_ngram_size=req.no_repeat_ngram_size,
                )
            enc_i32 = req.input_ids.to(dtype=torch.int32).contiguous()
            em_i32 = (
                req.attention_mask.to(dtype=torch.int32).contiguous()
                if req.attention_mask is not None
                else None
            )
            B, S_enc = int(enc_i32.shape[0]), int(enc_i32.shape[1])
            stream = int(torch.cuda.current_stream(device).cuda_stream)
            ids_np = native.generate_greedy_device(
                int(enc_i32.data_ptr()),
                int(em_i32.data_ptr()) if em_i32 is not None else 0,
                B,
                S_enc,
                req.max_new_tokens,
                decoder_start_token_id=req.decoder_start_token_id,
                eos_token_id=req.eos_token_id,
                pad_token_id=req.pad_token_id,
                forced_bos_token_id=req.forced_bos_token_id,
                forced_eos_token_id=req.forced_eos_token_id,
                min_length=req.min_length,
                no_repeat_ngram_size=req.no_repeat_ngram_size,
                stream=stream,
            )
            return torch.as_tensor(ids_np, dtype=torch.long, device=device)

        return hooks.run_accelerated(record, "t5bart generate", search if req.num_beams > 1 else infer)

    return preserve_methods(hooks, model, record, generate)


def _encoder_submodule(model: Any) -> tuple[str, Any] | None:
    enc = getattr(model, "encoder", None)
    if enc is not None and hasattr(enc, "forward"):
        return "encoder", enc
    inner = getattr(model, "model", None)
    enc = getattr(inner, "encoder", None) if inner is not None else None
    if enc is not None and hasattr(enc, "forward"):
        return "model.encoder", enc
    return None


def setup(
    hooks: Any,
    load: Callable[..., Any],
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    *,
    fp32: bool = False,
) -> Any:
    """Attach native T5/mT5/UMT5/BART/mBART hooks to a loaded HF model.

    ``fp32``: ``load`` returns a native model that computes in FP32 where needs_fp32() asks for it.
    """
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    if not matches_model(model, ref):
        raise ValueError(f"unsupported model class {type(model).__name__} for t5bart")
    model_type = str(getattr(model.config, "model_type", "") or "").lower()
    full = fp32 and needs_fp32(model)
    if not full and model_type in _D2_DELEGATED_SEQ2SEQ and type(model).__name__ in _SEQ2SEQ_LM_CLASSES:
        # Measured FP16 decoder logits vs FP32 exceed the locked D2 3e-3 cap on real checkpoints
        # (google/umt5-small 2.2e-2, stock 5.2e-2; facebook/mbart-large-50 5.0e-3, stock 5.1e-3),
        # so in FP16 these seq2seq LMs stay on the original (D2 / S1). Their encoders are unaffected.
        raise ValueError(_D2_DELEGATED_SEQ2SEQ[model_type])
    torch = hooks.torch_module()
    if getattr(model, "dtype", None) not in (torch.float16, torch.float32):
        raise ValueError(f"expected FP16 or FP32 weights, got {getattr(model, 'dtype', None)}")

    cls_name = type(model).__name__
    sub = _encoder_submodule(model) if cls_name in _SEQ2SEQ_LM_CLASSES else None
    checkpoint = _ModelCheckpoint(torch, model, hooked_sub=sub[1] if sub is not None else None)
    native = load(ref, model, options)
    precision = getattr(native, "precision", "fp16")
    if full and precision != "fp32":
        raise ValueError(f"{type(model).__name__} needs a native model in FP32, got {precision}")
    record.update(precision=precision, arch=native.arch)

    methods: dict[str, Callable[..., Any]] = {}
    if cls_name in _ENCODER_CLASSES:
        methods["forward"] = _make_encoder_forward(hooks, model, native, checkpoint, record)
    elif cls_name in _SEQ2SEQ_LM_CLASSES:
        if not native.has_decoder:
            raise ValueError("packed t5bart checkpoint is missing decoder weights")
        methods["forward"] = _make_seq2seq_forward(hooks, model, native, checkpoint, record)
        methods["generate"] = _make_seq2seq_generate(hooks, model, native, checkpoint, record)
        if sub is not None:
            methods[f"{sub[0]}.forward"] = _make_encoder_forward(
                hooks, model, native, checkpoint, record, target=sub[1]
            )
    else:
        raise ValueError(f"unsupported model class {cls_name} for t5bart")
    return native, methods
