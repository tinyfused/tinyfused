# SPDX-License-Identifier: MIT
"""Drop-in Hugging Face runtime hook for LLM-Codec TTS (Bark Semantic/Coarse/Fine, Qwen2-TTS).

Accelerates real Transformers ``BarkModel`` (``semantic``, ``coarse_acoustics``,
``fine_acoustics``) and LLM-Codec TTS ``Qwen2ForCausalLM`` checkpoints
(``OuteTTS``, ``Spark-TTS``) while failing closed to original on any unsupported
dtype, device, forward/generate option, or weight/config mutation.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
from typing import Any, NamedTuple

from ._dropin_shared import _InstanceRoute, generation_settings_supported, switched_off
from ._generation_methods import preserve_methods
from ._release_trial import RELEASES
from ._torch_state import own_calls
from ._vision import PackedModel, run_with_state_check

_IN_DELEGATED_GENERATE: ContextVar[bool] = ContextVar(
    "_llm_tts_in_delegated_generate", default=False
)

_BARK_SUB_CLASSES = frozenset(
    {"BarkSemanticModel", "BarkCoarseModel", "BarkFineModel"}
)
_UNSUPPORTED_GEN_KWARGS = frozenset(
    {
        "bad_words_ids",
        "force_words_ids",
        "begin_suppress_tokens",
        "suppress_tokens",
        "stopping_criteria",
        "logits_processor",
        "prefix_allowed_tokens_fn",
        "streamer",
        "constraints",
        "sequence_bias",
        "guidance_scale",
        "penalty_alpha",
        "assistant_model",
        "prompt_lookup_num_tokens",
        "synced_gpus",
        "max_time",
    }
)
# Every generate() kwarg the native path either reproduces or validates; anything else
# (with a non-None value) fails closed instead of being silently dropped (W5).
_GEN_KNOWN_KWARGS = _UNSUPPORTED_GEN_KWARGS | frozenset(
    {
        "max_new_tokens",
        "min_new_tokens",
        "do_sample",
        "temperature",
        "top_k",
        "top_p",
        "repetition_penalty",
        "renormalize_logits",
        "use_cache",
        "num_beams",
        "num_beam_groups",
        "num_return_sequences",
        "return_dict_in_generate",
        "output_scores",
        "output_logits",
        "output_attentions",
        "output_hidden_states",
        "no_repeat_ngram_size",
        "encoder_no_repeat_ngram_size",
        "typical_p",
        "epsilon_cutoff",
        "eta_cutoff",
        "forced_bos_token_id",
        "forced_eos_token_id",
    }
)
_QWEN2_GEN_EXTRA = frozenset(
    {
        "inputs",
        "input_ids",
        "attention_mask",
        "position_ids",
        "generation_config",
        "max_length",
        "min_length",
        "eos_token_id",
        "pad_token_id",
    }
)


# What the engines read from the settings of the model, beside the names that every decoder here knows.
_GEN_SETTINGS = (
    *("min_new_tokens", "min_length", "temperature", "top_k", "top_p", "repetition_penalty", "renormalize_logits"),
    *("typical_p", "epsilon_cutoff", "eta_cutoff", "num_beam_groups"),  # checked above for the value that does nothing
)


def is_qwen2_tts_model(model: Any, ref: Any = None) -> bool:
    """Return True only for Qwen2ForCausalLM checkpoints that are audio/TTS codec models."""
    cfg = getattr(model, "config", None)
    if cfg is None or str(getattr(cfg, "model_type", "")) != "qwen2":
        return False
    vocab = int(getattr(cfg, "vocab_size", 0))
    name = f"{getattr(cfg, '_name_or_path', '')} {ref or ''}".lower()
    return vocab > 152064 or "tts" in name or "spark" in name or "oute" in name


def matches_model(model: Any, ref: Any = None) -> bool:
    """Return True only for supported Bark or Qwen2 LLM-Codec TTS models."""
    cls_name = type(model).__name__
    if cls_name == "BarkModel" or cls_name in _BARK_SUB_CLASSES:
        return True
    if cls_name == "Qwen2ForCausalLM":
        return is_qwen2_tts_model(model, ref)
    return False


class _ModelCheckpoint:
    """Verify packed parameters and configuration before using the checkpoint."""

    def __init__(self, torch: Any, model: Any) -> None:
        self._packed = PackedModel(torch, model)
        self._config = deepcopy(model.config)

    def matches(self, model: Any) -> bool:
        return bool(self._packed.unchanged(model))


class _CausalFwdReq(NamedTuple):
    ids_dev: Any | None
    ids_bytes: int
    emb_c: Any | None
    emb_f16: bool
    mask_i32: Any | None
    pos_i32: Any | None
    b_sz: int
    s_len: int
    device: Any
    ret_dict: bool


class _FineFwdReq(NamedTuple):
    ids_dev: Any | None
    ids_bytes: int
    emb_c: Any | None
    emb_f16: bool
    mask_i32: Any | None
    pos_i32: Any | None
    b_sz: int
    s_len: int
    head_idx: int
    active_k: int
    device: Any
    ret_dict: bool


class _SamplingParams(NamedTuple):
    do_sample: bool
    temperature: float
    top_k: int
    top_p: float
    rep_penalty: float


def _target_device_type(hooks: Any) -> str:
    return "mps" if getattr(hooks, "_BACKEND", "cuda") == "metal" else "cuda"


def _check_cuda_fp16_eval_device(
    torch: Any, model: Any, target: str = "cuda"
) -> tuple[Any, str]:
    if model.training:
        return None, "training mode"
    if torch.is_grad_enabled():
        return None, "autograd enabled"
    try:
        param = next(model.parameters())
    except StopIteration:
        return None, "model has no parameters"
    if param.device.type != target or (target == "cuda" and param.device.index not in (None, 0)):
        return None, f"unsupported device {param.device}"
    if target == "cuda" and torch.cuda.current_device() != 0:
        return None, "non-zero active cuda device"
    if param.dtype != torch.float16:
        return None, f"unsupported dtype {param.dtype} (FP16 required per D2)"
    return param.device, ""


def _check_cuda_fp16_eval(torch: Any, model: Any, target: str = "cuda") -> str:
    return _check_cuda_fp16_eval_device(torch, model, target=target)[1]


def _bad_token_ids(torch: Any, model: Any, ids: Any) -> bool:
    """Whether the original would refuse these tokens ``[batch, length]``, or has a path of its own for them."""
    return (
        not isinstance(ids, torch.Tensor)
        or ids.ndim != 2
        or ids.numel() == 0
        or ids.dtype not in (torch.int32, torch.int64)
        or ids.device != next(model.parameters()).device
    )


def _cuda_stream(torch: Any, device: Any) -> int:
    get_raw = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)
    if get_raw is not None:
        return int(get_raw(device.index or 0))
    return int(torch.cuda.current_stream(device).cuda_stream)


def _next_seed(torch: Any) -> int:
    return int(torch.randint(0, 2**31 - 1, (1,), device="cpu").item())


class TokenDraws:
    """The random numbers behind ``torch.multinomial(p, 1)`` for the tokens of one ``generate``.

    PyTorch takes the largest ``p / e`` with ``e = empty_like(p).exponential_(1)``. Those of token ``i`` go to row
    ``i % rows`` of an array ``[rows, batch, vocab]`` on the card. The decoder runs ahead of the end token, so ``keep``
    puts the generator back to where it was after the last token.
    """

    def __init__(self, torch: Any, device: Any, batch: int, vocab: int, *, ends: bool) -> None:
        self.rows = 16 if vocab < 20_000 else 4
        self._ring = torch.empty((self.rows, batch, vocab), dtype=torch.float32, device=device)
        self._row = self._ring.unbind(0)
        self._generator = torch.cuda.default_generators[device.index or 0]
        self._states: list[Any] | None = [] if ends else None
        self.pointer = int(self._ring.data_ptr())

    def draw(self, first: int, count: int) -> None:
        for index in range(first, first + count):
            self._row[index % self.rows].exponential_(1)
            if self._states is not None:
                self._states.append(self._generator.get_state())

    def keep(self, tokens: int) -> None:
        if self._states is not None:
            self._generator.set_state(self._states[tokens - 1])


# As TTS_MAX_ROWS in tf_llm_tts_cuda.cuh.
_MAX_ROWS = 1024


def _cannot_generate(native: Any, sp: _SamplingParams, b_sz: int, s_prompt: int, max_new: int) -> str:
    """Why the engine cannot write ``max_new`` tokens, or an empty string."""
    on_cuda = not getattr(native, "has_tensor_api", False)
    # The last token is not fed, so it needs no position.
    if max_new <= 0 or (native.max_pos > 0 and s_prompt + max_new - on_cuda > native.max_pos):
        return "max_pos exceeded"
    if on_cuda and b_sz > _MAX_ROWS:
        return "batch too large"
    if on_cuda and sp.do_sample and not (sp.temperature > 0.0 and sp.top_k >= 0 and 0.0 < sp.top_p <= 1.0):
        return "invalid sampling options"
    return ""


def _generate_tokens(
    torch: Any, native: Any, sp: _SamplingParams, *, b_sz: int, max_new: int, device: Any, eos_id: int = -1, **request: Any
) -> Any:
    """Tokens ``[b_sz, up to max_new]`` of the CUDA engine, with the draws of the original."""
    draws = TokenDraws(torch, device, b_sz, native.codec_vocab, ends=eos_id >= 0) if sp.do_sample else None
    out = torch.empty((b_sz, max_new), dtype=torch.int32, device=device)
    steps = native.generate_causal_device(
        b_sz=b_sz,
        max_new_steps=max_new,
        out_tokens_ptr=int(out.data_ptr()),
        do_sample=sp.do_sample,
        temperature=sp.temperature,
        top_k=sp.top_k,
        top_p=sp.top_p,
        rep_penalty=sp.rep_penalty,
        draws=draws,
        eos_id=eos_id,
        stream_ptr=_cuda_stream(torch, device),
        **request,
    )
    if draws is not None:
        draws.keep(steps)
    return out[:, :steps].to(dtype=torch.long)


def _prepare_mask(
    torch: Any, mask: Any, b_sz: int, s_len: int, device: Any
) -> tuple[Any | None, str]:
    if mask is None:
        return None, ""
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        return None, "attention_mask must be 2D tensor"
    if tuple(mask.shape) != (b_sz, s_len) or mask.device != device:
        return None, "attention_mask shape or device mismatch"
    return (mask != 0).to(dtype=torch.int32).contiguous(), ""


def _prepare_pos(
    torch: Any,
    pos_ids: Any,
    mask_i32: Any | None,
    b_sz: int,
    s_len: int,
    device: Any,
    auto_causal_pos: bool,
) -> tuple[Any | None, str]:
    if pos_ids is not None:
        if not isinstance(pos_ids, torch.Tensor) or pos_ids.device != device:
            return None, "position_ids device mismatch"
        if pos_ids.ndim == 2 and pos_ids.shape[0] == 1 and pos_ids.shape[1] == s_len:
            return pos_ids.expand(b_sz, s_len).to(dtype=torch.int32).contiguous(), ""
        if tuple(pos_ids.shape) == (b_sz, s_len):
            return pos_ids.to(dtype=torch.int32).contiguous(), ""
        return None, "position_ids shape mismatch"
    if auto_causal_pos and mask_i32 is not None and not bool(mask_i32.all().item()):
        pos = mask_i32.long().cumsum(-1) - 1
        pos = pos.masked_fill(mask_i32 == 0, 1)
        return pos.to(dtype=torch.int32).contiguous(), ""
    return None, ""


def _bind_args(names: tuple[str, ...], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    bound = dict(kwargs)
    for idx, val in enumerate(args):
        if idx < len(names):
            bound[names[idx]] = val
    return bound


# transformers 4.x and 5.x spell the same forward inputs differently.
_FWD_ALIASES = {"cache": "past_key_values", "input_embeds": "inputs_embeds"}
_CAUSAL_FWD_KEYS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "position_ids",
        "past_key_values",
        "inputs_embeds",
        "labels",
        "head_mask",
        "use_cache",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
        "cache_position",
        "logits_to_keep",
    }
)
_FINE_FWD_KEYS = frozenset(
    {
        "codebook_idx",
        "input_ids",
        "attention_mask",
        "position_ids",
        "head_mask",
        "labels",
        "inputs_embeds",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)


def _flatten_bound(sig: inspect.Signature, arguments: dict[str, Any]) -> dict[str, Any] | str:
    out: dict[str, Any] = {}
    for name, val in arguments.items():
        kind = sig.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            out.update(val)
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            if val:
                return "unexpected extra positional arguments"
        else:
            out[name] = val
    return out


_SIG_CACHE: dict[Any, inspect.Signature] = {}


def _forward_signature(fn: Any) -> inspect.Signature:
    sig = _SIG_CACHE.get(fn)
    if sig is None:
        if len(_SIG_CACHE) >= 64:
            _SIG_CACHE.clear()
        sig = inspect.signature(fn)
        _SIG_CACHE[fn] = sig
    return sig


def _bind_forward(
    model: Any, args: tuple[Any, ...], kwargs: dict[str, Any], allowed: frozenset[str]
) -> dict[str, Any] | str:
    """Bind against the real upstream signature (4.x or 5.x), flatten **kwargs, fail closed on extras."""
    sig = _forward_signature(type(model).forward)
    try:
        ba = sig.bind(model, *args, **kwargs)
    except TypeError as exc:
        return f"unbindable forward call: {exc}"
    flat = _flatten_bound(sig, dict(list(ba.arguments.items())[1:]))
    if isinstance(flat, str):
        return flat
    for old, new in _FWD_ALIASES.items():
        if old in flat:
            val = flat.pop(old)
            if flat.get(new) is None:
                flat[new] = val
    bad = sorted(k for k, v in flat.items() if k not in allowed and v is not None and v is not False)
    return f"unsupported forward kwargs: {', '.join(bad)}" if bad else flat


def _bind_causal(model: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | str:
    if len(args) == 1 and (not kwargs or (len(kwargs) == 1 and "use_cache" in kwargs)):
        bound: dict[str, Any] = {"input_ids": args[0]}
        if kwargs:
            bound["use_cache"] = kwargs["use_cache"]
        return _check_causal_fwd_flags(model, bound) or bound
    bound_res = _bind_forward(model, args, kwargs, _CAUSAL_FWD_KEYS)
    if isinstance(bound_res, str):
        return bound_res
    return _check_causal_fwd_flags(model, bound_res) or bound_res


def _bind_fine(model: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | str:
    if len(args) == 2 and not kwargs:
        cb_idx, ids = args
        if not isinstance(cb_idx, int) or cb_idx <= 0:
            return "invalid codebook_idx"
        if ids is None:
            return "unsupported bark fine option"
        return {"codebook_idx": cb_idx, "input_ids": ids}
    bound = _bind_forward(model, args, kwargs, _FINE_FWD_KEYS)
    if isinstance(bound, str):
        return bound
    cb_idx = bound.get("codebook_idx")
    if not isinstance(cb_idx, int) or cb_idx <= 0:
        return "invalid codebook_idx"
    if (
        bound.get("head_mask") is not None
        or bound.get("labels") is not None
        or bound.get("output_attentions")
        or bound.get("output_hidden_states")
        or (bound.get("input_ids") is None) == (bound.get("inputs_embeds") is None)
    ):
        return "unsupported bark fine option"
    return bound


def _check_causal_fwd_flags(model: Any, bound: dict[str, Any]) -> str:
    for bad in ("past_key_values", "labels", "head_mask", "cache_position"):
        if bound.get(bad) is not None:
            return f"unsupported {bad}"
    if bound.get("logits_to_keep", 0) != 0:
        return "unsupported logits_to_keep"
    use_cache = bound.get("use_cache")
    if use_cache is None:
        use_cache = bool(getattr(model.config, "use_cache", False))
    if use_cache:
        return "use_cache=True"
    for flag in ("output_attentions", "output_hidden_states"):
        val = bound.get(flag)
        if val or (val is None and bool(getattr(model.config, flag, False))):
            return f"{flag}=True"
    if (bound.get("input_ids") is None) == (bound.get("inputs_embeds") is None):
        return "requires exactly one of input_ids or embeds"
    return ""


def _prepare_ids_or_embeds(
    torch: Any,
    native: Any,
    ids: Any,
    embeds: Any,
    device: Any,
) -> tuple[Any, int, Any, bool, int, int] | str:
    if ids is not None:
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.device != device:
            return "invalid input_ids"
        b_sz, s_len = int(ids.shape[0]), int(ids.shape[1])
        if getattr(native, "has_typed_forward", False) and ids.dtype in (torch.int32, torch.int64):
            ids_dev = ids.contiguous()
            return ids_dev, int(ids_dev.element_size()), None, True, b_sz, s_len
        return ids.to(dtype=torch.int32).contiguous(), 4, None, True, b_sz, s_len
    if (
        not isinstance(embeds, torch.Tensor)
        or embeds.ndim != 3
        or embeds.device != device
        or embeds.dtype not in (torch.float16, torch.float32)
        or not bool(torch.isfinite(embeds).all().item())
    ):
        return "invalid input_embeds"
    return (
        None,
        4,
        embeds.contiguous(),
        embeds.dtype == torch.float16,
        int(embeds.shape[0]),
        int(embeds.shape[1]),
    )


def _parse_causal_fwd(
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    is_qwen2: bool,
    target: str = "cuda",
) -> _CausalFwdReq | str:
    device, reason = _check_cuda_fp16_eval_device(torch, model, target=target)
    if reason:
        return reason
    bound = _bind_causal(model, args, kwargs)
    if isinstance(bound, str):
        return bound
    prep = _prepare_ids_or_embeds(
        torch, native, bound.get("input_ids"), bound.get("inputs_embeds"), device
    )
    if isinstance(prep, str):
        return prep
    ids_dev, ids_bytes, emb_c, emb_f16, b_sz, s_len = prep
    if b_sz <= 0 or s_len <= 0 or (native.max_pos > 0 and s_len > native.max_pos):
        return "sequence length out of range"
    mask_i32, reason = _prepare_mask(torch, bound.get("attention_mask"), b_sz, s_len, device)
    if reason:
        return reason
    pos_i32, reason = _prepare_pos(
        torch, bound.get("position_ids"), mask_i32, b_sz, s_len, device, is_qwen2
    )
    if reason:
        return reason
    ret_dict = (
        bool(bound["return_dict"])
        if bound.get("return_dict") is not None
        else bool(getattr(model.config, "use_return_dict", True))
    )
    return _CausalFwdReq(
        ids_dev, ids_bytes, emb_c, emb_f16, mask_i32, pos_i32, b_sz, s_len, device, ret_dict
    )


def _gen_opt(gen_cfg: Any, kwargs: dict[str, Any], name: str, default: Any) -> Any:
    if name in kwargs and kwargs[name] is not None:
        return kwargs[name]
    if gen_cfg is not None and getattr(gen_cfg, name, None) is not None:
        return getattr(gen_cfg, name)
    return default


def _check_gen_options(
    gen_cfg: Any, kwargs: dict[str, Any], extra_allowed: frozenset[str] = frozenset()
) -> str:
    unknown = sorted(
        k
        for k, v in kwargs.items()
        if v is not None and k not in _GEN_KNOWN_KWARGS and k not in extra_allowed
    )
    if unknown:
        return f"unsupported generate kwargs: {', '.join(unknown)}"
    if off := switched_off(gen_cfg, kwargs):
        return f"{off}=None"
    for key in _UNSUPPORTED_GEN_KWARGS:
        if _gen_opt(gen_cfg, kwargs, key, None) is not None:
            return f"unsupported generate option {key}"
    if "min_length" not in extra_allowed and _gen_opt(gen_cfg, kwargs, "min_length", 0):
        return "min_length"
    checks: tuple[tuple[str, Any, Any, str], ...] = (
        ("num_beams", 1, 1, "beam search unsupported"),
        ("num_beam_groups", 1, 1, "beam groups unsupported"),
        ("num_return_sequences", 1, 1, "num_return_sequences != 1"),
        ("return_dict_in_generate", False, False, "return_dict_in_generate"),
        ("output_scores", False, False, "output_scores"),
        ("output_logits", False, False, "output_logits"),
        ("output_attentions", False, False, "output_attentions"),
        ("output_hidden_states", False, False, "output_hidden_states"),
        ("no_repeat_ngram_size", 0, 0, "no_repeat_ngram_size"),
        ("encoder_no_repeat_ngram_size", 0, 0, "encoder_no_repeat_ngram_size"),
        ("typical_p", 1.0, 1.0, "typical_p"),
        ("epsilon_cutoff", 0.0, 0.0, "epsilon_cutoff"),
        ("eta_cutoff", 0.0, 0.0, "eta_cutoff"),
        ("forced_bos_token_id", None, None, "forced_bos_token_id"),
        ("forced_eos_token_id", None, None, "forced_eos_token_id"),
    )
    for name, default, allowed, msg in checks:
        if _gen_opt(gen_cfg, kwargs, name, default) != allowed:
            return msg
    return "" if generation_settings_supported(gen_cfg, *_GEN_SETTINGS) else "unsupported generation_config settings"


def _resolve_sampling(gen_cfg: Any, kwargs: dict[str, Any]) -> _SamplingParams:
    do_sample = bool(_gen_opt(gen_cfg, kwargs, "do_sample", False))
    temp = float(_gen_opt(gen_cfg, kwargs, "temperature", 1.0))
    top_k = int(_gen_opt(gen_cfg, kwargs, "top_k", 50 if do_sample else 1))
    top_p = float(_gen_opt(gen_cfg, kwargs, "top_p", 1.0))
    rep_p = float(_gen_opt(gen_cfg, kwargs, "repetition_penalty", 1.0))
    return _SamplingParams(do_sample, temp, top_k, top_p, rep_p)


def _make_causal_forward(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
    *,
    is_qwen2: bool,
) -> Callable[..., Any]:
    original = model.forward
    from transformers.modeling_outputs import CausalLMOutputWithPast  # type: ignore[import-not-found]

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        if _IN_DELEGATED_GENERATE.get():
            return original(*args, **kwargs)
        torch = hooks.torch_module()
        req = _parse_causal_fwd(
            torch, model, native, args, kwargs, is_qwen2, target=_target_device_type(hooks)
        )
        if isinstance(req, str):
            return hooks.delegate(record, original, req, *args, **kwargs)
        if not checkpoint.matches(model):
            return hooks.delegate(record, original, "modified llm_tts model", *args, **kwargs)

        def infer() -> Any:
            if getattr(native, "has_tensor_api", False):
                out_logits = native.forward_tensor(
                    torch,
                    b_sz=req.b_sz,
                    s_len=req.s_len,
                    device=req.device,
                    ids_dev=req.ids_dev,
                    embeds=req.emb_c,
                    mask_i32=req.mask_i32,
                    pos_i32=req.pos_i32,
                )
            else:
                out_logits = torch.empty(
                    (req.b_sz, req.s_len, native.codec_vocab), dtype=torch.float16, device=req.device
                )
                native.forward_device(
                    b_sz=req.b_sz,
                    s_len=req.s_len,
                    out_logits_ptr=int(out_logits.data_ptr()),
                    out_is_f16=True,
                    ids_ptr=int(req.ids_dev.data_ptr()) if req.ids_dev is not None else 0,
                    ids_bytes=req.ids_bytes,
                    embeds_ptr=int(req.emb_c.data_ptr()) if req.emb_c is not None else 0,
                    embeds_is_f16=req.emb_f16,
                    mask_ptr=int(req.mask_i32.data_ptr()) if req.mask_i32 is not None else 0,
                    pos_ids_ptr=int(req.pos_i32.data_ptr()) if req.pos_i32 is not None else 0,
                    stream_ptr=_cuda_stream(torch, req.device),
                )
            if not req.ret_dict:
                return (out_logits,)
            return CausalLMOutputWithPast(
                loss=None, logits=out_logits, past_key_values=None, hidden_states=None, attentions=None
            )

        return run_with_state_check(
            hooks, record, "llm_tts causal forward", lambda: checkpoint.matches(model), infer
        )

    return forward


def _bark_semantic_embeds(
    torch: Any,
    model: Any,
    input_ids: Any,
    sem_cfg: Any,
    history_prompt: Any,
    attention_mask: Any,
) -> Any:
    b_sz = int(input_ids.shape[0])
    max_in = int(sem_cfg.max_input_semantic_length)
    ids = input_ids + int(sem_cfg.text_encoding_offset)
    if attention_mask is not None:
        ids = ids.masked_fill((1 - attention_mask).bool(), int(sem_cfg.text_pad_token))
    if history_prompt is not None:
        sem_hist = history_prompt["semantic_prompt"][-max_in:]
        sem_hist = torch.nn.functional.pad(
            sem_hist, (0, max_in - len(sem_hist)), value=int(sem_cfg.semantic_pad_token)
        )
    else:
        sem_hist = torch.full(
            (max_in,), int(sem_cfg.semantic_pad_token), dtype=torch.int32, device=model.device
        )
    sem_hist = torch.repeat_interleave(sem_hist[None], b_sz, dim=0)
    infer = torch.full(
        (b_sz, 1), int(sem_cfg.semantic_infer_token), dtype=torch.int32, device=model.device
    )
    return torch.cat(
        [
            model.input_embeds_layer(ids[:, :max_in])
            + model.input_embeds_layer(sem_hist[:, : max_in + 1]),
            model.input_embeds_layer(infer),
        ],
        dim=1,
    ).contiguous()


def _bark_semantic_infer(
    torch: Any,
    model: Any,
    native: Any,
    input_ids: Any,
    sem_cfg: Any,
    bound: dict[str, Any],
    extra: dict[str, Any],
    s_prompt: int,
    max_new: int,
) -> Any:
    embeds = _bark_semantic_embeds(
        torch, model, input_ids, sem_cfg, bound.get("history_prompt"), bound.get("attention_mask")
    )
    sp = _resolve_sampling(sem_cfg, extra)
    min_eos_p = extra.get("min_eos_p", getattr(sem_cfg, "min_eos_p", None))
    eos_id = int(sem_cfg.eos_token_id) if sem_cfg.eos_token_id is not None else -1
    if getattr(native, "has_tensor_api", False):
        out_i32, actual = native.generate_causal_tensor(
            torch,
            b_sz=int(input_ids.shape[0]),
            s_prompt=s_prompt,
            max_new_steps=max_new,
            device=input_ids.device,
            embeds=embeds,
            do_sample=sp.do_sample,
            temperature=sp.temperature,
            top_k=sp.top_k,
            top_p=sp.top_p,
            seed=_next_seed(torch) if sp.do_sample else 0,
            eos_id=eos_id,
            pad_id=int(sem_cfg.semantic_pad_token),
            min_new_tokens=int(_gen_opt(sem_cfg, extra, "min_new_tokens", 0)),
            min_eos_p=float(min_eos_p) if min_eos_p else 0.0,
            rep_penalty=sp.rep_penalty,
            suppress_mode=1,
            sem_vocab=int(sem_cfg.semantic_vocab_size),
        )
        return out_i32[:, :actual].to(dtype=torch.long)
    return _generate_tokens(
        torch,
        native,
        sp,
        b_sz=int(input_ids.shape[0]),
        max_new=max_new,
        device=input_ids.device,
        eos_id=eos_id,
        s_prompt=s_prompt,
        embeds_ptr=int(embeds.data_ptr()),
        embeds_is_f16=embeds.dtype == torch.float16,
        pad_id=int(sem_cfg.semantic_pad_token),
        min_new_tokens=int(_gen_opt(sem_cfg, extra, "min_new_tokens", 0)),
        min_eos_p=float(min_eos_p) if min_eos_p else 0.0,
        suppress_mode=1,
        sem_vocab=int(sem_cfg.semantic_vocab_size),
    )


def _make_bark_semantic_generate(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
) -> Callable[..., Any]:
    original = model.generate

    def _delegate(reason: str, *args: Any, **kwargs: Any) -> Any:
        tok = _IN_DELEGATED_GENERATE.set(True)
        try:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        finally:
            _IN_DELEGATED_GENERATE.reset(tok)

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        torch = hooks.torch_module()
        reason = _check_cuda_fp16_eval(torch, model, target=_target_device_type(hooks))
        if reason:
            return _delegate(reason, *args, **kwargs)
        names = ("input_ids", "semantic_generation_config", "history_prompt", "attention_mask")
        bound = _bind_args(names, args, kwargs)
        sem_cfg, input_ids = bound.get("semantic_generation_config"), bound.get("input_ids")
        if sem_cfg is None or _bad_token_ids(torch, model, input_ids):
            return _delegate("invalid bark semantic generate inputs", *args, **kwargs)
        extra = {k: v for k, v in bound.items() if k not in names}
        reason = _check_gen_options(sem_cfg, extra, frozenset({"min_eos_p"}))
        if reason:
            return _delegate(reason, *args, **kwargs)
        if own_calls(model) or not checkpoint.matches(model):
            return _delegate("modified bark semantic model", *args, **kwargs)
        s_prompt = int(sem_cfg.max_input_semantic_length) + 1
        max_new = int(extra.get("max_new_tokens") or getattr(sem_cfg, "max_new_tokens", None) or 768)
        reason = _cannot_generate(native, _resolve_sampling(sem_cfg, extra), int(input_ids.shape[0]), s_prompt, max_new)
        if reason:
            return _delegate(f"bark semantic {reason}", *args, **kwargs)

        def infer() -> Any:
            return _bark_semantic_infer(
                torch, model, native, input_ids, sem_cfg, bound, extra, s_prompt, max_new
            )

        return run_with_state_check(
            hooks, record, "bark semantic generate", lambda: checkpoint.matches(model), infer
        )

    return preserve_methods(hooks, model, record, generate)


def _run_coarse_windows(
    torch: Any,
    model: Any,
    native: Any,
    sem_out: Any,
    sem_cfg: Any,
    coarse_cfg: Any,
    codebook_size: int,
    history_prompt: Any,
    sp: _SamplingParams,
) -> tuple[Any, Any]:
    max_in = int(coarse_cfg.max_coarse_input_length)
    max_hist = int(coarse_cfg.max_coarse_history)
    win_len = int(coarse_cfg.sliding_window_len)
    sem_work = sem_out.clone()
    sem_work.masked_fill_(
        sem_work == int(sem_cfg.semantic_pad_token), int(coarse_cfg.coarse_semantic_pad_token)
    )
    ratio = coarse_cfg.coarse_rate_hz / sem_cfg.semantic_rate_hz * coarse_cfg.n_coarse_codebooks
    max_sem_hist = math.floor(max_hist / ratio)
    out_lens = (sem_work != int(coarse_cfg.coarse_semantic_pad_token)).sum(1)
    out_lens = torch.round(
        torch.floor(out_lens * ratio / coarse_cfg.n_coarse_codebooks) * coarse_cfg.n_coarse_codebooks
    ).int()
    max_gen = int(torch.max(out_lens).item())
    b_sz = int(sem_work.shape[0])
    x_sem_hist, x_coarse = model.preprocess_histories(
        history_prompt=history_prompt,
        max_coarse_history=max_hist,
        semantic_to_coarse_ratio=ratio,
        batch_size=b_sz,
        semantic_generation_config=sem_cfg,
        codebook_size=codebook_size,
    )
    base_idx = int(x_sem_hist.shape[1])
    sem_full = torch.hstack([x_sem_hist, sem_work])
    len_hist = int(x_coarse.shape[1])
    total_gen = 0
    infer_col = torch.full(
        (b_sz, 1), int(coarse_cfg.coarse_infer_token), dtype=torch.long, device=sem_work.device
    )
    on_cuda = not getattr(native, "has_tensor_api", False)

    def first_semantic(done: int) -> int:
        return max(0, base_idx + round(done / ratio) - max_sem_hist)

    while total_gen < max_gen:
        start = first_semantic(total_gen)
        inp = sem_full[:, start:][:, :max_in]
        inp = torch.nn.functional.pad(
            inp, (0, max_in - int(inp.shape[-1])), "constant", int(coarse_cfg.coarse_semantic_pad_token)
        )
        inp_c = torch.hstack([inp, infer_col, x_coarse[:, -max_hist:]]).to(dtype=torch.int32).contiguous()
        step_new = min(win_len, max_gen - total_gen)
        # While the next window begins with this whole one, its tokens simply follow. The codebooks take turns, so they
        # still do when a window has an even length.
        while (
            on_cuda
            and win_len % 2 == 0
            and total_gen + step_new < max_gen
            and first_semantic(total_gen + step_new) == start
            and len_hist + total_gen + step_new <= max_hist
        ):
            step_new += min(win_len, max_gen - total_gen - step_new)
        if getattr(native, "has_tensor_api", False):
            out_win, actual = native.generate_causal_tensor(
                torch,
                b_sz=b_sz,
                s_prompt=int(inp_c.shape[1]),
                max_new_steps=step_new,
                device=sem_work.device,
                ids_dev=inp_c,
                do_sample=sp.do_sample,
                temperature=sp.temperature,
                top_k=sp.top_k,
                top_p=sp.top_p,
                seed=_next_seed(torch) if sp.do_sample else 0,
                eos_id=-1,
                pad_id=0,
                rep_penalty=sp.rep_penalty,
                suppress_mode=2,
                cb_offset=int(sem_cfg.semantic_vocab_size),
                cb_size=codebook_size,
            )
        else:
            out_win = _generate_tokens(
                torch,
                native,
                sp,
                b_sz=b_sz,
                max_new=step_new,
                device=sem_work.device,
                s_prompt=int(inp_c.shape[1]),
                ids_ptr=int(inp_c.data_ptr()),
                pad_id=0,
                suppress_mode=2,
                cb_offset=int(sem_cfg.semantic_vocab_size),
                cb_size=codebook_size,
            )
            actual = step_new
        x_coarse = torch.hstack([x_coarse, out_win[:, :actual].to(dtype=torch.long)])
        total_gen = int(x_coarse.shape[1]) - len_hist
    return x_coarse[:, len_hist:], out_lens


def _make_bark_coarse_generate(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
) -> Callable[..., Any]:
    original = model.generate

    def _delegate(reason: str, *args: Any, **kwargs: Any) -> Any:
        tok = _IN_DELEGATED_GENERATE.set(True)
        try:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        finally:
            _IN_DELEGATED_GENERATE.reset(tok)

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        torch = hooks.torch_module()
        reason = _check_cuda_fp16_eval(torch, model, target=_target_device_type(hooks))
        if reason:
            return _delegate(reason, *args, **kwargs)
        names = (
            "semantic_output",
            "semantic_generation_config",
            "coarse_generation_config",
            "codebook_size",
            "history_prompt",
            "return_output_lengths",
        )
        bound = _bind_args(names, args, kwargs)
        sem_out = bound.get("semantic_output")
        sem_cfg = bound.get("semantic_generation_config")
        coarse_cfg = bound.get("coarse_generation_config")
        if sem_out is None or sem_cfg is None or coarse_cfg is None:
            return _delegate("missing bark coarse arguments", *args, **kwargs)
        extra = {k: v for k, v in bound.items() if k not in names}
        reason = _check_gen_options(coarse_cfg, extra)
        if reason:
            return _delegate(reason, *args, **kwargs)
        if own_calls(model) or not checkpoint.matches(model):
            return _delegate("modified bark coarse model", *args, **kwargs)
        reason = _cannot_generate(
            native,
            _resolve_sampling(coarse_cfg, extra),
            int(sem_out.shape[0]),
            int(coarse_cfg.max_coarse_input_length) + 1 + int(coarse_cfg.max_coarse_history),
            int(coarse_cfg.sliding_window_len),
        )
        if reason:
            return _delegate(f"bark coarse {reason}", *args, **kwargs)

        def infer() -> Any:
            coarse_out, out_lens = _run_coarse_windows(
                torch,
                model,
                native,
                sem_out,
                sem_cfg,
                coarse_cfg,
                int(bound.get("codebook_size", 1024)),
                bound.get("history_prompt"),
                _resolve_sampling(coarse_cfg, extra),
            )
            return (coarse_out, out_lens) if bound.get("return_output_lengths") else coarse_out

        return run_with_state_check(
            hooks, record, "bark coarse generate", lambda: checkpoint.matches(model), infer
        )

    return preserve_methods(hooks, model, record, generate)


def _extract_fine_inputs(
    torch: Any,
    bound: dict[str, Any],
    native: Any,
    device: Any,
) -> tuple[Any | None, int, Any | None, bool, int, int, str]:
    ids, embeds = bound.get("input_ids"), bound.get("inputs_embeds")
    if ids is not None:
        if not isinstance(ids, torch.Tensor) or ids.ndim != 3 or ids.device != device:
            return None, 4, None, True, 0, 0, "invalid fine input_ids"
        if int(ids.shape[2]) != native.num_codebooks:
            return None, 4, None, True, 0, 0, "fine codebook count mismatch"
        b_sz, s_len = int(ids.shape[0]), int(ids.shape[1])
        if getattr(native, "has_typed_forward", False) and ids.dtype in (torch.int32, torch.int64):
            ids_c = ids.contiguous()
            return ids_c, int(ids_c.element_size()), None, True, b_sz, s_len, ""
        return ids.to(dtype=torch.int32).contiguous(), 4, None, True, b_sz, s_len, ""
    if (
        not isinstance(embeds, torch.Tensor)
        or embeds.ndim != 3
        or embeds.device != device
        or embeds.dtype not in (torch.float16, torch.float32)
        or not bool(torch.isfinite(embeds).all().item())
    ):
        return None, 4, None, True, 0, 0, "invalid fine input_embeds"
    b_sz, s_len = int(embeds.shape[0]), int(embeds.shape[1])
    return None, 4, embeds.contiguous(), embeds.dtype == torch.float16, b_sz, s_len, ""


def _parse_bark_fine_fwd(
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    target: str = "cuda",
) -> _FineFwdReq | str:
    device, reason = _check_cuda_fp16_eval_device(torch, model, target=target)
    if reason:
        return reason
    bound = _bind_fine(model, args, kwargs)
    if isinstance(bound, str):
        return bound
    cb_idx = int(bound["codebook_idx"])
    head_idx = cb_idx - native.n_codes_given
    if head_idx < 0 or head_idx >= native.num_heads_out or cb_idx + 1 > native.num_codebooks:
        return "codebook_idx out of range"
    ids_dev, ids_bytes, emb_c, emb_f16, b_sz, s_len, reason = _extract_fine_inputs(torch, bound, native, device)
    if reason:
        return reason
    if b_sz <= 0 or s_len <= 0 or (native.max_pos > 0 and s_len > native.max_pos):
        return "fine sequence length out of range"
    mask_i32, reason = _prepare_mask(torch, bound.get("attention_mask"), b_sz, s_len, device)
    if reason:
        return reason
    pos_i32, reason = _prepare_pos(torch, bound.get("position_ids"), mask_i32, b_sz, s_len, device, False)
    if reason:
        return reason
    ret_dict = (
        bool(bound["return_dict"])
        if bound.get("return_dict") is not None
        else bool(getattr(model.config, "use_return_dict", True))
    )
    return _FineFwdReq(
        ids_dev, ids_bytes, emb_c, emb_f16, mask_i32, pos_i32, b_sz, s_len, head_idx, cb_idx + 1, device, ret_dict
    )


def _make_bark_fine_forward(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
) -> Callable[..., Any]:
    original = model.forward
    from transformers.modeling_outputs import MaskedLMOutput

    @wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        torch = hooks.torch_module()
        req = _parse_bark_fine_fwd(
            torch, model, native, args, kwargs, target=_target_device_type(hooks)
        )
        if isinstance(req, str):
            return hooks.delegate(record, original, req, *args, **kwargs)
        if not checkpoint.matches(model):
            return hooks.delegate(record, original, "modified bark fine model", *args, **kwargs)

        def infer() -> Any:
            if getattr(native, "has_tensor_api", False):
                out_logits = native.forward_tensor(
                    torch,
                    b_sz=req.b_sz,
                    s_len=req.s_len,
                    device=req.device,
                    ids_dev=req.ids_dev,
                    embeds=req.emb_c,
                    mask_i32=req.mask_i32,
                    pos_i32=req.pos_i32,
                    head_idx=req.head_idx,
                    fine_active_k=req.active_k,
                )
            else:
                out_logits = torch.empty(
                    (req.b_sz, req.s_len, native.codec_vocab), dtype=torch.float16, device=req.device
                )
                native.forward_device(
                    b_sz=req.b_sz,
                    s_len=req.s_len,
                    out_logits_ptr=int(out_logits.data_ptr()),
                    out_is_f16=True,
                    ids_ptr=int(req.ids_dev.data_ptr()) if req.ids_dev is not None else 0,
                    ids_bytes=req.ids_bytes,
                    embeds_ptr=int(req.emb_c.data_ptr()) if req.emb_c is not None else 0,
                    embeds_is_f16=req.emb_f16,
                    mask_ptr=int(req.mask_i32.data_ptr()) if req.mask_i32 is not None else 0,
                    pos_ids_ptr=int(req.pos_i32.data_ptr()) if req.pos_i32 is not None else 0,
                    head_idx=req.head_idx,
                    fine_active_k=req.active_k,
                    stream_ptr=_cuda_stream(torch, req.device),
                )
            if not req.ret_dict:
                return (out_logits,)
            return MaskedLMOutput(loss=None, logits=out_logits, hidden_states=None, attentions=None)

        return run_with_state_check(
            hooks, record, "bark fine forward", lambda: checkpoint.matches(model), infer
        )

    return forward


def _resolve_qwen2_eos_pad(gen_cfg: Any, model: Any, kwargs: dict[str, Any]) -> tuple[int, int, str]:
    raw_eos = _gen_opt(gen_cfg, kwargs, "eos_token_id", None)
    if isinstance(raw_eos, (list, tuple)):
        if len(raw_eos) != 1:
            return -1, -1, "multi eos_token_id unsupported"
        raw_eos = raw_eos[0]
    eos_id = int(raw_eos) if raw_eos is not None else -1
    raw_pad = _gen_opt(gen_cfg, kwargs, "pad_token_id", None)
    pad_id = int(raw_pad) if raw_pad is not None else max(eos_id, 0)
    return eos_id, pad_id, ""


def _resolve_qwen2_max_new(gen_cfg: Any, kwargs: dict[str, Any], s_prompt: int) -> int:
    """As in the original, a number of new tokens counts before a length, wherever each was set."""
    new = _gen_opt(gen_cfg, kwargs, "max_new_tokens", None)
    if new is not None:
        return int(new)
    length = _gen_opt(gen_cfg, kwargs, "max_length", None)
    if length is None:
        return 20
    if kwargs.get("max_length") is None and length == 20:
        return 0  # the default of Transformers 4 or a length with the prompt: the original knows
    return int(length) - s_prompt


class _Qwen2GenReq(NamedTuple):
    inputs: Any
    mask_i32: Any | None
    pos_i32: Any | None
    pos_bias_i32: Any | None
    max_new: int
    min_new: int
    eos_id: int
    pad_id: int
    sp: _SamplingParams


def _resolve_left_pad_bias(torch: Any, mask_i32: Any | None) -> tuple[Any | None, str]:
    if mask_i32 is None or bool(mask_i32.all().item()):
        return None, ""
    if not bool((mask_i32[:, -1] != 0).all().item()):
        return None, "right-padded causal generate unsupported"
    return (mask_i32 == 0).sum(dim=1).to(dtype=torch.int32).contiguous(), ""


def _parse_qwen2_gen(
    torch: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    target: str = "cuda",
) -> _Qwen2GenReq | str:
    reason = _check_cuda_fp16_eval(torch, model, target=target)
    if reason:
        return reason
    inputs = args[0] if args else kwargs.get("inputs", kwargs.get("input_ids"))
    if _bad_token_ids(torch, model, inputs):
        return "invalid qwen2 generate inputs"
    # As in the original, None stands for the settings of the model.
    gen_cfg = getattr(model, "generation_config", None)
    if kwargs.get("generation_config", gen_cfg) not in (None, gen_cfg):
        return "a generation_config argument"  # the original fills it from that of the model
    if gen_cfg is None:
        return "no generation_config"
    if len(args) > 1:
        return "generate arguments without a name"
    reason = _check_gen_options(gen_cfg, kwargs, _QWEN2_GEN_EXTRA)
    if reason:
        return reason
    eos_id, pad_id, reason = _resolve_qwen2_eos_pad(gen_cfg, model, kwargs)
    if reason:
        return reason
    b_sz, s_prompt = int(inputs.shape[0]), int(inputs.shape[1])
    max_new = _resolve_qwen2_max_new(gen_cfg, kwargs, s_prompt)
    sp = _resolve_sampling(gen_cfg, kwargs)
    reason = _cannot_generate(native, sp, b_sz, s_prompt, max_new)
    if reason:
        return f"qwen2 {reason}"
    mask_i32, reason = _prepare_mask(torch, kwargs.get("attention_mask"), b_sz, s_prompt, inputs.device)
    if reason:
        return reason
    pos_i32, reason = _prepare_pos(
        torch, kwargs.get("position_ids"), mask_i32, b_sz, s_prompt, inputs.device, True
    )
    if reason:
        return reason
    pos_bias_i32, reason = _resolve_left_pad_bias(torch, mask_i32)
    if reason:
        return reason
    # Without padding the CUDA engine needs no mask.
    mask_i32 = mask_i32 if pos_bias_i32 is not None or target != "cuda" else None
    # As in the original, a number of new tokens wins over a length with the prompt.
    min_new = _gen_opt(gen_cfg, kwargs, "min_new_tokens", None)
    if min_new is None:
        min_new = int(_gen_opt(gen_cfg, kwargs, "min_length", 0)) - s_prompt
    min_new = max(0, int(min_new))
    return _Qwen2GenReq(
        inputs, mask_i32, pos_i32, pos_bias_i32, max_new, min_new, eos_id, pad_id, sp
    )


def _make_qwen2_generate(
    hooks: Any,
    model: Any,
    native: Any,
    checkpoint: _ModelCheckpoint,
    record: dict[str, Any],
) -> Callable[..., Any]:
    original = model.generate

    def _delegate(reason: str, *args: Any, **kwargs: Any) -> Any:
        tok = _IN_DELEGATED_GENERATE.set(True)
        try:
            return hooks.delegate(record, original, reason, *args, **kwargs)
        finally:
            _IN_DELEGATED_GENERATE.reset(tok)

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        torch = hooks.torch_module()
        req = _parse_qwen2_gen(
            torch, model, native, args, kwargs, target=_target_device_type(hooks)
        )
        if isinstance(req, str):
            return _delegate(req, *args, **kwargs)
        if own_calls(model) or not checkpoint.matches(model):
            return _delegate("modified qwen2 tts model", *args, **kwargs)

        def infer() -> Any:
            b_sz, s_prompt = int(req.inputs.shape[0]), int(req.inputs.shape[1])
            ids_i32 = req.inputs.to(dtype=torch.int32).contiguous()
            if getattr(native, "has_tensor_api", False):
                out_i32, actual = native.generate_causal_tensor(
                    torch,
                    b_sz=b_sz,
                    s_prompt=s_prompt,
                    max_new_steps=req.max_new,
                    device=req.inputs.device,
                    ids_dev=ids_i32,
                    mask_i32=req.mask_i32,
                    pos_i32=req.pos_i32,
                    pos_bias_i32=req.pos_bias_i32,
                    do_sample=req.sp.do_sample,
                    temperature=req.sp.temperature,
                    top_k=req.sp.top_k,
                    top_p=req.sp.top_p,
                    seed=_next_seed(torch) if req.sp.do_sample else 0,
                    eos_id=req.eos_id,
                    pad_id=req.pad_id,
                    min_new_tokens=req.min_new,
                    rep_penalty=req.sp.rep_penalty,
                )
                return torch.cat([req.inputs, out_i32[:, :actual].to(dtype=req.inputs.dtype)], dim=1)
            out = _generate_tokens(
                torch,
                native,
                req.sp,
                b_sz=b_sz,
                max_new=req.max_new,
                device=req.inputs.device,
                eos_id=req.eos_id,
                s_prompt=s_prompt,
                ids_ptr=int(ids_i32.data_ptr()),
                mask_ptr=int(req.mask_i32.data_ptr()) if req.mask_i32 is not None else 0,
                pos_ids_ptr=int(req.pos_i32.data_ptr()) if req.pos_i32 is not None else 0,
                pos_bias_ptr=int(req.pos_bias_i32.data_ptr()) if req.pos_bias_i32 is not None else 0,
                pad_id=req.pad_id,
                min_new_tokens=req.min_new,
            )
            return torch.cat([req.inputs, out.to(dtype=req.inputs.dtype)], dim=1)

        return run_with_state_check(
            hooks, record, "qwen2 tts generate", lambda: checkpoint.matches(model), infer
        )

    return preserve_methods(hooks, model, record, generate)


class _BarkBundle:
    """Owns the three native Bark submodel handles and restores submodule patches on close()."""

    def __init__(
        self,
        natives: tuple[Any, Any, Any],
        patched_attrs: list[tuple[Any, str, Any]],
    ) -> None:
        self._natives = natives
        self._patched = patched_attrs

    def close(self) -> None:
        for obj, name, orig in self._patched:
            if orig is None:
                obj.__dict__.pop(name, None)
            else:
                setattr(obj, name, orig)
        self._patched.clear()
        for eng in self._natives:
            eng.close()


def _patch_sub(patched: list[tuple[Any, str, Any]], obj: Any, name: str, fn: Any) -> None:
    prev = obj.__dict__.get(name)
    setattr(obj, name, _InstanceRoute(obj, name, fn))  # a deep copy of the model gets its own method
    patched.append((obj, name, prev))


def setup(
    hooks: Any,
    load: Callable[..., Any],
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    """Attach native LLM-Codec TTS hooks to a loaded Bark or Qwen2-TTS model."""
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS, "attn_implementation")
    if not matches_model(model, ref):
        raise ValueError(f"unsupported model class {type(model).__name__} for llm_tts")
    torch = hooks.torch_module()
    cls_name = type(model).__name__

    if cls_name == "BarkModel":
        if release := RELEASES.get((hooks._BACKEND, "transformers")):
            raise ValueError(f"{release} was not tested, and nothing compares the parts of a whole BarkModel")
        sem_ck = _ModelCheckpoint(torch, model.semantic)
        crs_ck = _ModelCheckpoint(torch, model.coarse_acoustics)
        fin_ck = _ModelCheckpoint(torch, model.fine_acoustics)
        sem_eng, crs_eng, fin_eng = load(ref, model, options)
        record.update(precision="fp16", arch="bark")
        patched: list[tuple[Any, str, Any]] = []

        def patch(part: Any, name: str, method: Any) -> None:
            _patch_sub(patched, part, name, hooks._part(getattr(part, name), method, "llm_tts", "transformers", record))

        patch(model.semantic, "forward", _make_causal_forward(hooks, model.semantic, sem_eng, sem_ck, record, is_qwen2=False))
        patch(model.semantic, "generate", _make_bark_semantic_generate(hooks, model.semantic, sem_eng, sem_ck, record))
        patch(model.coarse_acoustics, "forward", _make_causal_forward(hooks, model.coarse_acoustics, crs_eng, crs_ck, record, is_qwen2=False))
        patch(model.coarse_acoustics, "generate", _make_bark_coarse_generate(hooks, model.coarse_acoustics, crs_eng, crs_ck, record))
        patch(model.fine_acoustics, "forward", _make_bark_fine_forward(hooks, model.fine_acoustics, fin_eng, fin_ck, record))
        return _BarkBundle((sem_eng, crs_eng, fin_eng), patched), {}

    checkpoint = _ModelCheckpoint(torch, model)
    native = load(ref, model, options)
    record.update(precision="fp16", arch=str(native.config.get("model_type", "llm_tts")))
    methods: dict[str, Callable[..., Any]] = {}
    if cls_name == "BarkSemanticModel":
        methods["forward"] = _make_causal_forward(hooks, model, native, checkpoint, record, is_qwen2=False)
        methods["generate"] = _make_bark_semantic_generate(hooks, model, native, checkpoint, record)
    elif cls_name == "BarkCoarseModel":
        methods["forward"] = _make_causal_forward(hooks, model, native, checkpoint, record, is_qwen2=False)
        methods["generate"] = _make_bark_coarse_generate(hooks, model, native, checkpoint, record)
    elif cls_name == "BarkFineModel":
        methods["forward"] = _make_bark_fine_forward(hooks, model, native, checkpoint, record)
    elif cls_name == "Qwen2ForCausalLM":
        methods["forward"] = _make_causal_forward(hooks, model, native, checkpoint, record, is_qwen2=True)
        methods["generate"] = _make_qwen2_generate(hooks, model, native, checkpoint, record)
    else:
        raise ValueError(f"unsupported model class {cls_name} for llm_tts")
    return native, methods
