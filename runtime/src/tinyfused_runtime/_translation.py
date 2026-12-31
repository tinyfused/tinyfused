# SPDX-License-Identifier: MIT
"""Shared Marian and M2M100 generation contract for native translation engines."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from functools import partial, wraps
from threading import Lock
from typing import Any, NamedTuple

import numpy as np

from ._torch_state import FingerprintState, plain_layer


class _Checkpoint:
    """The weights as they were loaded, in FP32 or FP16, or in FP16 after ``model.half()``.

    The kernels read the same files and compute in FP16 or less, so both types get the same words from them.
    """

    def __init__(self, torch: Any, model: Any) -> None:
        dtype = model.dtype if model.dtype == torch.float16 else torch.float32
        smaller = () if dtype == torch.float16 else (torch.float16,)
        self.state = FingerprintState(torch, model, dtype=dtype, round_dtypes=smaller)
        self._round_lock = Lock()

    def matches(self, torch: Any, model: Any) -> bool:
        # Two first calls after model.half() share a single saved FP16 checksum.
        with self._round_lock:
            if model.dtype == torch.float16 and self.state.dtype == torch.float32:
                self.state.round_to(torch, torch.float16)
        return plain_layer(model) and self.state.matches(torch, model, model.device)


class _Decoding(NamedTuple):
    """How stock would choose tokens: greedy (one beam) or beam search."""

    beams: int
    suppressed: int | None
    renormalize: bool
    length_penalty: float
    early_stopping: bool | str


class _TranslationRequest(NamedTuple):
    ids: Any
    source: Any
    limit: int
    start: int
    pad: int
    bos: int | None
    forced_eos: int | None
    decoding: _Decoding


# Decoder weights translate_beams() can read.
_BEAM_WEIGHTS = ("fp16", "bf12")

# generate() keywords the native path reproduces, besides the inputs.
_GENERATE_OPTIONS = (
    "input_ids",
    "inputs",
    "forced_bos_token_id",
    "max_length",
    "num_return_sequences",
    "length_penalty",
    "early_stopping",
    "renormalize_logits",
)


def _translation_tokens(
    model_config: Any, setting: Callable[..., Any], vocab_size: int
) -> tuple[int, int, int | None, int | None] | None:
    start = setting("decoder_start_token_id")
    eos = setting("eos_token_id")
    bos = setting("forced_bos_token_id")
    forced_eos = setting("forced_eos_token_id")
    pad = setting("pad_token_id", eos)
    if (
        start is None
        or start != getattr(model_config, "decoder_start_token_id", None)
        or eos != getattr(model_config, "eos_token_id", None)
        or forced_eos not in (None, eos)
        or (bos is not None and (type(bos) is not int or not 0 <= bos < vocab_size))
    ):
        return None
    return start, pad, bos, forced_eos


def _decoding(
    setting: Callable[..., Any], native: Any, bos: int | None
) -> _Decoding | str:
    """Return how stock would decode this request, or why the native path cannot."""
    if setting("do_sample", False):
        return "do_sample=True"
    sequences = setting("num_return_sequences", 1)
    if sequences != 1:
        return f"num_return_sequences={sequences}"
    beams = setting("num_beams", 1)
    if type(beams) is not int or beams < 1:
        return f"num_beams={beams!r}"
    bad_words = setting("bad_words_ids")
    suppressed = getattr(native, "suppressed_token", None)
    if beams == 1:
        # Greedy always suppresses the checkpoint's token (none when it has none),
        # so the request's bad words must be exactly that token; renormalize_logits,
        # length_penalty and early_stopping never move the greedy argmax.
        if (bad_words or None) != (None if suppressed is None else [[suppressed]]):
            return "bad_words_ids"
        return _Decoding(1, suppressed, False, 1.0, True)
    return _beam_search(setting, native, beams, bos)


def _beam_bad_words(
    bad_words: Any, vocab_size: int, eos_id: Any
) -> tuple[bool, int | None]:
    if bad_words is None:
        return True, None
    if not (
        isinstance(bad_words, list)
        and len(bad_words) == 1
        and isinstance(bad_words[0], list)
        and len(bad_words[0]) == 1
    ):
        return False, None
    token = bad_words[0][0]
    if type(token) is int and 0 <= token < vocab_size and token != eos_id:
        return True, token
    return False, None


def _beam_search(
    setting: Callable[..., Any], native: Any, beams: int, bos: int | None
) -> _Decoding | str:
    if beams > native.max_beams:
        return f"num_beams={beams} exceeds the native limit of {native.max_beams}"
    if native.decoder_quant not in _BEAM_WEIGHTS:
        return f"num_beams={beams} with {native.decoder_quant} decoder weights"
    if bos is not None:
        return f"forced_bos_token_id with num_beams={beams}"
    ok, suppressed = _beam_bad_words(
        setting("bad_words_ids"), native.vocab_size, setting("eos_token_id")
    )
    if not ok:
        return "bad_words_ids"
    early = setting("early_stopping", False)
    if type(early) not in (bool, str) or early not in (False, True, "never"):
        return f"early_stopping={early!r}"
    penalty = setting("length_penalty", 1.0)
    # The range compared with Transformers. Strong penalties in long searches push
    # its scores below the -1e9 that it gives to empty places.
    if type(penalty) not in (int, float) or not -1 <= penalty <= 4:
        return f"length_penalty={penalty!r}"
    renormalize = bool(setting("renormalize_logits", False))
    return _Decoding(beams, suppressed, renormalize, float(penalty), early)


def _token_limit(
    setting: Callable[..., Any], config: Any, options: dict[str, Any]
) -> Any:
    """Return the stock token budget: ``max_new_tokens``, else ``max_length`` - start.

    Transformers 4 has a default ``max_length`` of 20 and reads it as new tokens.
    """
    limit = setting("max_new_tokens")
    if limit is not None:
        return limit
    length = setting("max_length")
    if type(length) is not int:
        return None
    unset = options.get("max_length") is None and _is_default_length(config, length)
    return length if unset else length - 1


def _is_default_length(config: Any, length: int) -> bool:
    kind = type(config)
    return kind.__name__ == "GenerationConfig" and length == kind().max_length


def _source_rows(hooks: Any, source: Any, mask: Any, pad: Any) -> list[Any] | None:
    """Each row's attended tokens: a right-padded row is trimmed, nothing else is."""
    if mask is None:
        return list(source) if hooks.dense_attention(source, None, pad) else None
    keep = np.asarray(hooks.as_array(mask))
    if keep.shape != source.shape or not np.isin(keep, (0, 1)).all():
        return None
    lengths = keep.sum(axis=1, dtype=np.int64)
    prefix = np.arange(source.shape[1]) < lengths[:, None]
    if (lengths < 1).any() or not (keep.astype(bool) == prefix).all():
        return None
    return [row[:length] for row, length in zip(source, lengths)]


def _translation_inputs(
    hooks: Any,
    model: Any,
    native: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    torch: Any,
) -> _TranslationRequest | str:
    """Return the native request, or why stock generation must run instead."""
    cfg = model.generation_config
    setting = partial(hooks.generation_setting, cfg, kwargs)
    rejected = hooks.generation_options_rejected(kwargs, *_GENERATE_OPTIONS)
    if (
        "renormalize_logits" in kwargs
        and type(kwargs["renormalize_logits"]) is not bool
    ):
        return "renormalize_logits must be boolean"
    if rejected:
        return f"generate options {rejected}"
    request = hooks.generation_request(
        args,
        kwargs,
        *_GENERATE_OPTIONS,
        default_limit=_token_limit(setting, cfg, kwargs),
    )
    if request is None:
        return "generate inputs or token limit"
    if getattr(model, "training", False):
        return "training mode"
    if not hooks.generation_settings_supported(
        cfg, "bad_words_ids", "renormalize_logits", "length_penalty", "early_stopping"
    ):
        return "generation_config settings"
    tokens = _translation_tokens(model.config, setting, native.vocab_size)
    if tokens is None:
        return "decoder special tokens"
    decoding = _decoding(setting, native, tokens[2])
    if isinstance(decoding, str):
        return decoding
    return _prepare_batch(
        hooks,
        torch,
        model,
        native,
        request,
        kwargs.get("attention_mask"),
        tokens,
        decoding,
    )


def _marian_mps_sdpa_28(torch: Any, model: Any, ids: Any) -> bool:
    # On torch 2.8.0, MPS SDPA can change even greedy tokens with source
    # padding. Keep the upstream result, including that shape dependence.
    return bool(
        ids.device.type == "mps"
        and torch.__version__.split("+")[0] == "2.8.0"
        and model.config.model_type == "marian"
        and getattr(model.config, "_attn_implementation", None) == "sdpa"
    )


def _prepare_batch(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    request: tuple[Any, int],
    mask: Any,
    tokens: tuple[int, int, int | None, int | None],
    decoding: _Decoding,
) -> _TranslationRequest | str:
    ids, limit = request
    if (
        not hooks.generation_tensors(torch, ids, mask)
        or ids.device != hooks.model_device(model)
        or hooks.autocast_enabled(torch, ids)
    ):
        return "input tensors"
    if _marian_mps_sdpa_28(torch, model, ids):
        return "Marian MPS SDPA on torch 2.8.0"
    source = np.asarray(hooks.as_array(ids))
    rows = _source_rows(hooks, source, mask, tokens[1])
    if rows is None:
        return "attention_mask other than right padding"
    if not _translation_shape(source, limit, native):
        return "input length or token limit"
    if decoding.beams > 1 and len(rows) * decoding.beams > native.max_beam_rows:
        return (
            f"batch*num_beams={len(rows) * decoding.beams} exceeds the native "
            f"limit of {native.max_beam_rows}"
        )
    return _TranslationRequest(ids, rows, limit, *tokens, decoding)


def _translation_shape(source: Any, limit: int, native: Any) -> bool:
    return bool(
        source.shape[1] <= native.max_positions
        and 1 <= limit <= native.max_positions
        and source.min() >= 0
        and source.max() < native.vocab_size
    )


def _generated(native: Any, request: _TranslationRequest) -> list[list[int]]:
    """Each row's generated tokens after the start token, EOS included."""
    decoding = request.decoding
    # Greedy is a one-beam search that stops at its first EOS, so a batch can decode
    # together. A lone sentence, a forced BOS and quantized weights need translate().
    if decoding.beams > 1 or (
        len(request.source) > 1
        and request.bos is None
        and native.decoder_quant in _BEAM_WEIGHTS
    ):
        size = native.max_beam_rows // decoding.beams
        return [
            tokens.tolist()
            for first in range(0, len(request.source), size)
            for tokens in native.translate_beams(
                request.source[first : first + size],
                num_beams=decoding.beams,
                max_new_tokens=request.limit,
                length_penalty=decoding.length_penalty,
                early_stopping=decoding.early_stopping,
                forced_eos_id=request.forced_eos,
                renormalize=decoding.renormalize,
                suppressed_id=decoding.suppressed,
            ).tokens
        ]
    rows = []
    for row in request.source:
        tokens = native.translate(
            row, max_new_tokens=request.limit, forced_bos_id=request.bos
        ).tokens.tolist()
        if request.forced_eos is not None and len(tokens) == request.limit:
            tokens[-1] = request.forced_eos
        rows.append(tokens)
    return rows


def _translate(native: Any, request: _TranslationRequest, torch: Any) -> Any:
    rows = [[request.start, *tokens] for tokens in _generated(native, request)]
    length = max(map(len, rows))
    return torch.tensor(
        [row + [request.pad] * (length - len(row)) for row in rows],
        dtype=torch.long,
        device=request.ids.device,
    )


def setup(
    hooks: Any,
    load: Callable[..., Any],
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(args, options, *hooks.HF_LOAD_OPTIONS)
    if getattr(getattr(model, "config", None), "model_type", None) not in {
        "marian",
        "m2m_100",
    }:
        raise ValueError("expected Marian or M2M100 translation weights")
    config = deepcopy(model.config)
    checkpoint = _Checkpoint(hooks.torch_module(), model)
    native = load(ref, model, options)
    original = model.generate

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        torch = hooks.torch_module()
        request = _translation_inputs(hooks, model, native, args, kwargs, torch)
        if isinstance(request, str):
            return hooks.delegate(record, original, request, *args, **kwargs)
        if model.config != config or not checkpoint.matches(torch, model):
            return hooks.delegate(
                record, original, "modified translation model", *args, **kwargs
            )
        return hooks.run_accelerated(
            record, "seq2seq_mt generate", _translate, native, request, torch
        )

    return native, {"generate": generate}
