# SPDX-License-Identifier: MIT
"""Share Florence-2 generation checks between native Metal and CUDA engines."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from copy import deepcopy
from functools import partial, wraps
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from . import _vlm_state

POLYGON_PROMPTS = {
    "<REFERRING_EXPRESSION_SEGMENTATION>": "Locate {input} in the image with mask",
    "<REGION_TO_SEGMENTATION>": "What is the polygon mask of region {input}",
}


def image_key(rgb: NDArray[np.uint8]) -> bytes:
    """Hash the complete RGB image so even a single changed channel invalidates it."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(rgb.shape).encode())
    digest.update(np.ascontiguousarray(rgb).data)
    return digest.digest()


def _polygon_prompt(tokenizer: Any, tokens: Any) -> bool:
    # The processor expands task tokens before calling generate(). The FP16
    # native decoder can move an individual polygon vertex on the base model.
    prompt = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    for template in POLYGON_PROMPTS.values():
        prefix, _, suffix = template.partition("{input}")
        if prompt.startswith(prefix.rstrip()) and prompt.endswith(suffix.lstrip()):
            return True
    return False


# The validated size: Florence-2-base / base-ft (text d_model 768, 6 + 6 layers).
# Florence-2-large diverged from stock FP32 on the native path, so it stays on stock.
_VALIDATED_TEXT = {"d_model": 768, "encoder_layers": 6, "decoder_layers": 6}


def is_florence2(model: Any, ref: Any) -> bool:
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    if model_type:
        text = getattr(config, "text_config", None)
        return model_type in {"florence2", "florence_2"} and all(
            getattr(text, key, None) == value for key, value in _VALIDATED_TEXT.items()
        )
    return isinstance(ref, (str, Path)) and "florence-2" in Path(ref).name.lower()


_FLORENCE_OPTIONS = ("no_repeat_ngram_size", "length_penalty", "early_stopping")
NATIVE_TOKENS = 1022  # new tokens that fit in the native decoder
IMAGE_TOKENS = 577  # image features the encoder prepends to the prompt


class _FlorenceDecode(NamedTuple):
    beams: int
    ngram: int
    length_penalty: float
    early_stopping: bool | str
    forced_bos: int | None
    forced_eos: bool


def _florence_tokens(setting: Callable[..., Any]) -> bool:
    return (
        not setting("do_sample", False)
        and setting("num_return_sequences", 1) == 1
        # Without them, Transformers starts at the BOS token and never stops early.
        and setting("decoder_start_token_id") == 2
        and setting("eos_token_id") == 2
        and setting("forced_bos_token_id") in (0, None)
        and setting("forced_eos_token_id") in (2, None)
    )


def _florence_beams(setting: Callable[..., Any]) -> int | None:
    beams = setting("num_beams", 1)
    return beams if type(beams) is int and 1 <= beams <= 8 else None


def _end_rules(native: Any, model: Any) -> tuple[Any, ...]:
    """Name the early_stopping values with which this engine ends a search as stock does."""
    # The older beam search, as in Transformers 4.49, compares another score for the others.
    if hasattr(type(model), "_check_early_stop_heuristic"):
        return getattr(native, "early_stopping_values", (True,))
    return (True,)


def supports_search(ngram: Any, penalty: Any) -> bool:
    """Match the decoder's n-gram support and the penalties compared with stock."""
    if type(ngram) is not int or ngram == 1 or not 0 <= ngram < 2**31:
        return False
    return type(penalty) in (int, float) and -1 <= penalty <= 4


def _valid_end_rule(early: Any, rules: tuple[Any, ...], limit: int) -> bool:
    if not any(early is rule or early == rule == "never" for rule in rules):
        return False
    # early_stopping="never" depends on the full limit.
    return not (early == "never" and limit > NATIVE_TOKENS)


def _florence_limit_ok(setting: Callable[..., Any], limit: int, any_limit: bool) -> bool:
    return (
        limit >= 2
        and (limit <= NATIVE_TOKENS or any_limit)
        and _florence_tokens(setting)
    )


def _florence_decode(
    setting: Callable[..., Any], limit: int, any_limit: bool, rules: tuple[Any, ...]
) -> _FlorenceDecode | str:
    if not _florence_limit_ok(setting, limit, any_limit):
        return "token limit or special tokens"
    beams = _florence_beams(setting)
    ngram = setting("no_repeat_ngram_size", 0)
    # Greedy decoding never uses the penalty or the end rule.
    penalty = 1.0 if beams == 1 else setting("length_penalty", 1.0)
    early = True if beams == 1 else setting("early_stopping", False)
    if beams is None or not supports_search(ngram, penalty):
        return "decoding strategy"
    if not _valid_end_rule(early, rules, limit):
        return "decoding strategy"
    return _FlorenceDecode(
        beams,
        ngram,
        penalty,
        early,
        setting("forced_bos_token_id"),
        setting("forced_eos_token_id") == 2,
    )


def _stock_casts_pixels(hooks: Any, model: Any) -> bool:
    # Transformers 5's own Florence-2 vision tower casts pixels to its conv dtype
    # (it loads the checkpoint's float16 while the processor gives float32).
    # Transformers 4 and the remote-code model feed them unchanged, so a dtype
    # mismatch raises in stock and must not be answered natively.
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "florence2":
        return False
    version = hooks.upstream_version("transformers") or ""
    major = version.split(".", 1)[0]
    return major.isdigit() and int(major) >= 5


def _florence_pixels(
    torch: Any, pixels: Any, ids: Any, dtype: Any, casts: bool = False
) -> bool:
    floats = (torch.float32, torch.float16)
    return (
        isinstance(pixels, torch.Tensor)
        and dtype in floats
        and (pixels.dtype == dtype or (casts and pixels.dtype in floats))
        and pixels.layout == torch.strided
        and pixels.device == ids.device
        and pixels.shape == (ids.shape[0], 3, 768, 768)
    )


def _florence_images(hooks: Any, torch: Any, native: Any, pixels: Any) -> Any | None:
    """Return the normalized planes of every row for the engine, or None if a value is not finite."""
    if getattr(native, "reads_device_pixels", None) is True and pixels.is_cuda:
        # The engine reads them where they are, so nothing goes through the host.
        planes = pixels.contiguous()
        return planes if torch.isfinite(planes).all().item() else None
    values = np.asarray(hooks.as_array(pixels))
    return values if np.isfinite(values).all() else None


def _florence_inputs_gate(
    hooks: Any,
    native: Any,
    torch: Any,
    model: Any,
    ids: Any,
    pixels: Any,
    mask: Any,
    pad: Any,
) -> str | None:
    if not _vlm_state.generation_tensors(hooks, torch, model, ids, mask):
        return "input tensors"
    if not _florence_pixels(
        torch,
        pixels,
        ids,
        getattr(model, "dtype", None),
        _stock_casts_pixels(hooks, model),
    ):
        return "input tensors"
    rows = ids.shape[0]
    together = getattr(native, "generate_rows", None)
    several = rows > 1 and together is not None and type(pad) is int
    if not (rows == 1 or several) or ids.shape[1] > IMAGE_TOKENS + 447:
        return "batch size or prompt length"
    return None


def _florence_inputs(
    hooks: Any,
    native: Any,
    torch: Any,
    model: Any,
    ids: Any,
    pixels: Any,
    mask: Any,
    pad: Any,
    vocab_size: int,
) -> list[tuple[Any, Any]] | str:
    """Return the prompt and the image of every row, or why the original has to take the call."""
    if reason := _florence_inputs_gate(
        hooks, native, torch, model, ids, pixels, mask, pad
    ):
        return reason
    tokens = np.asarray(hooks.as_array(ids))
    images = _florence_images(hooks, torch, native, pixels.to(model.dtype))
    if not hooks.dense_attention(tokens, mask, pad) or images is None:
        return "attention mask or nonfinite pixels"
    image_token = getattr(model.config, "image_token_id", None)
    texts = [_florence_text(native.tokenizer, row, image_token, vocab_size) for row in tokens]
    refused = next((text for text in texts if isinstance(text, str)), None)
    return list(zip(texts, images, strict=True)) if refused is None else refused


def _florence_text(tokenizer: Any, text: Any, image_token: Any, vocab_size: int) -> Any:
    if isinstance(image_token, int):
        # Transformers' own Florence-2 puts one placeholder per image feature before the prompt;
        # the native encoder places the image features there itself.
        # Stock requires exactly one per feature; the vocabulary bound rejects any further one.
        if text.size <= IMAGE_TOKENS or not (text[:IMAGE_TOKENS] == image_token).all():
            return "image placeholders"
        text = text[IMAGE_TOKENS:]
        vocab_size = min(vocab_size, image_token)
    if not 0 < text.size <= 447 or text.min() < 0 or text.max() >= vocab_size:
        return "text vocabulary or length"
    if _polygon_prompt(tokenizer, text):
        return "polygon coordinates require Transformers"
    return text


def _florence_generate(
    native: Any,
    torch: Any,
    inputs: list[tuple[Any, Any]],
    limit: int,
    decode: _FlorenceDecode,
    pad: Any,
    device: Any,
) -> Any | str:
    # Older engine packages know no other rule than True.
    rule = (
        {}
        if decode.early_stopping is True
        else {"early_stopping": decode.early_stopping}
    )
    search = {
        "max_new_tokens": limit,
        "num_beams": decode.beams,
        "no_repeat_ngram_size": decode.ngram,
        "length_penalty": decode.length_penalty,
        "forced_bos": decode.forced_bos,
        "forced_eos": decode.forced_eos,
        **rule,
    }
    if len(inputs) > 1:
        results = native.generate_rows(inputs, **search)
    else:
        result = native.generate_ids(*inputs[0], **search)
        results = None if result is None else [result]
    if results is None:
        # The search is still open where the native decoder ends.
        return f"text longer than {NATIVE_TOKENS} tokens"
    if len(results) == 1:
        return torch.as_tensor(results[0][None], device=device, dtype=torch.long)
    # Every row ends on its own, as in the original, which fills the shorter ones up.
    tokens = np.full((len(results), max(map(len, results))), pad, np.int64)
    for row, result in zip(tokens, results, strict=True):
        row[: len(result)] = result
    return torch.as_tensor(tokens, device=device, dtype=torch.long)


def _checkpoint(hooks: Any, model: Any) -> Callable[[Any], bool]:
    torch = hooks.torch_module()
    if model.dtype not in (torch.float16, torch.float32):
        raise ValueError("expected FP16 or FP32 Florence-2 weights")
    return _vlm_state.checkpoint(torch, model)


def _token_limit(setting: Callable[..., Any], kwargs: dict[str, Any]) -> int | None:
    """Count only generated tokens, excluding the decoder start token."""
    limit = setting("max_new_tokens")
    if type(limit) is int:
        return limit
    length = kwargs.get("max_length")
    return length - 1 if type(length) is int else None


def _vocabulary(model: Any) -> int:
    vocab_size = getattr(getattr(model.config, "text_config", None), "vocab_size", None)
    if not isinstance(vocab_size, int):
        raise TypeError("the Florence-2 text configuration is unavailable")
    return vocab_size


def setup(
    hooks: Any,
    load: Callable[..., Any],
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
    quant: str | None = None,
) -> Any:
    hooks.load_options(
        # The native attention replaces the module, so any backend choice
        # computes the same function.
        args,
        options,
        *hooks.HF_LOAD_OPTIONS,
        "attn_implementation",
    )
    vocab_size = _vocabulary(model)
    config = deepcopy(model.config)
    matches = _checkpoint(hooks, model)
    native = load(model, ref, options, quant)
    rules = _end_rules(native, model)
    original = model.generate

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        # use_cache only selects how upstream computes the same tokens (Microsoft remote code needs False on 4.57).
        cfg = model.generation_config
        setting = partial(hooks.generation_setting, cfg, kwargs)
        request = hooks.generation_request(
            args,
            kwargs,
            "pixel_values",
            "use_cache",
            "max_length",
            *_FLORENCE_OPTIONS,
            default_limit=_token_limit(setting, kwargs),
        )
        if request is None:
            return hooks.delegate(record, original, "generate options", *args, **kwargs)
        if getattr(model, "training", False):
            return hooks.delegate(
                record, original, "model is in training mode", *args, **kwargs
            )
        if not hooks.generation_settings_supported(cfg, *_FLORENCE_OPTIONS):
            return hooks.delegate(
                record, original, "generation_config", *args, **kwargs
            )
        ids, limit = request
        # Older engine packages refuse a limit that their decoder cannot reach.
        any_limit = getattr(native, "reports_decoder_end", None) is True
        decode = _florence_decode(setting, limit, any_limit, rules)
        if isinstance(decode, str):
            return hooks.delegate(record, original, decode, *args, **kwargs)
        torch = hooks.torch_module()
        pad = setting(
            "pad_token_id", getattr(model.config.text_config, "pad_token_id", None)
        )
        inputs = _florence_inputs(
            hooks,
            native,
            torch,
            model,
            ids,
            kwargs.get("pixel_values"),
            kwargs.get("attention_mask"),
            pad,
            vocab_size,
        )
        if isinstance(inputs, str):
            return hooks.delegate(record, original, inputs, *args, **kwargs)
        same = _vlm_state.begin(matches, ids.device) if model.config == config else None
        if same is None:
            return hooks.delegate(
                record, original, "modified Florence-2 model", *args, **kwargs
            )
        result = _vlm_state.run_until_full(
            hooks,
            record,
            "florence2 generate",
            same,
            _florence_generate,
            native,
            torch,
            inputs,
            limit,
            decode,
            pad,
            ids.device,
        )
        if isinstance(result, str):
            return hooks.delegate(record, original, result, *args, **kwargs)
        return result

    return native, {"generate": generate}
