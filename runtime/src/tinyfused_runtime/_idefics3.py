# SPDX-License-Identifier: MIT
"""``Idefics3ForConditionalGeneration.generate`` drop-in shared by the Metal and CUDA engines.

The native path supports greedy search over one or more prompts with their image tiles.
An engine with ``generate_rows`` decodes the rows of a batch together, another one after another.
Both engines use the same eligibility checks and original generation method.

The engine supplies ``generate_ids(ids, pixel_values, max_new_tokens=, eos_ids=)`` plus
``vocab``, ``max_ctx``, ``tile`` and ``image_seq_len``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from copy import deepcopy
from functools import partial, wraps
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import _vlm_state
from ._model_types import type_name
from ._rotary import check_theta

# Seen with Transformers 5.27.0: text layer 4 leaves the range of FP16. The engine packs the file, so it has no such failure.
_HALF_NOTE = (
    "Granite Docling in FP16: on an NVIDIA A10G and a T4, Transformers returned NaN "
    "scores in this type. The engine gives the text of the FP32 model, so the two differ."
)
_ZERO_TILE = "an all-zero tile, which stock drops as padding"
_OPTIONS = ("pixel_values", "pixel_attention_mask", "use_cache")


def _eos(setting: Callable[..., Any]) -> tuple[int, ...] | str:
    """Return the EOS ids of a greedy call, or why the call is not greedy search."""
    # Native EOS IDs only stop decoding. They never force a first or last token.
    for key in ("forced_bos_token_id", "forced_eos_token_id"):
        if setting(key) is not None:
            return key
    if (
        setting("do_sample", False)
        or setting("num_beams", 1) != 1
        or setting("num_return_sequences", 1) != 1
    ):
        return "decoding strategy: only greedy search runs natively"
    return _eos_ids(setting("eos_token_id"))


def _eos_ids(eos: Any) -> tuple[int, ...] | str:
    ids = (eos,) if type(eos) is int else eos
    if (
        not isinstance(ids, (list, tuple))
        or not 1 <= len(ids) <= 4
        or any(type(token) is not int or not 0 <= token < 2**31 for token in ids)
    ):
        return "eos_token_id"
    return tuple(ids)


def _tile_mask(
    hooks: Any, torch: Any, mask: Any, device: Any, shape: tuple[int, ...]
) -> Any:
    """Return which tiles are attended to in full, None without a mask, or why not covered."""
    if mask is None:
        return None
    if (
        not isinstance(mask, torch.Tensor)
        or mask.layout != torch.strided
        or mask.device != device
    ):
        return "pixel_attention_mask"
    dense = np.asarray(hooks.as_array(mask))
    if dense.shape != shape:
        return "pixel_attention_mask"
    return (dense == 1).all(axis=(2, 3))


def _pixel_error(torch: Any, pixels: Any, device: Any, rows: int, tile: int) -> str | None:
    if (
        not isinstance(pixels, torch.Tensor)
        or pixels.layout != torch.strided
        or pixels.device != device
        or type_name(torch, pixels.dtype) is None
    ):
        return "pixel_values dtype, layout or device"
    if pixels.ndim != 5 or tuple(pixels.shape[:1] + pixels.shape[2:]) != (
        rows,
        3,
        tile,
        tile,
    ):
        return f"pixel_values shape {tuple(pixels.shape)}"
    if not pixels.shape[1]:
        return "empty image tiles"
    return None


def _row_error(filled: Any, dense: Any, count: int) -> str | None:
    if not filled[:count].all():
        return _ZERO_TILE
    if dense is not None and not dense[:count].all():
        return "pixel_attention_mask"
    return None


def _validate_tile_rows(
    filled: Any, dense: Any, counts: Any, images: list[int], image_seq_len: int
) -> str | None:
    if len(images) == 1 and not filled.all():
        return _ZERO_TILE
    for row, count in enumerate(counts):
        error = _row_error(filled[row], None if dense is None else dense[row], count)
        if error is not None:
            return error
    if images != [count * image_seq_len for count in counts]:
        return "image tokens do not match the tiles"
    return None


def _pixels(
    hooks: Any,
    torch: Any,
    native: Any,
    device: Any,
    kwargs: dict[str, Any],
    images: list[int],
) -> list[Any] | str:
    """Return the ``[tiles, 3, tile, tile]`` float32 tiles or None for each row, or why not covered."""
    pixels = kwargs.get("pixel_values")
    if pixels is None:
        return "image tokens without pixel_values" if any(images) else [None] * len(images)
    tile = native.tile
    error = _pixel_error(torch, pixels, device, len(images), tile)
    if error is not None:
        return error
    values = np.asarray(hooks.as_array(pixels), dtype=np.float32)
    if not np.isfinite(values).all():
        return "non-finite pixel_values"
    filled = values.reshape(*values.shape[:2], -1).any(axis=2)
    dense = _tile_mask(
        hooks, torch, kwargs.get("pixel_attention_mask"), device, (*filled.shape, tile, tile)
    )
    if isinstance(dense, str):
        return dense
    counts = filled.sum(axis=1)
    if err := _validate_tile_rows(filled, dense, counts, images, native.image_seq_len):
        return err
    return [
        np.ascontiguousarray(row[:count]) if count else None
        for row, count in zip(values, counts, strict=True)
    ]


def _prompts(hooks: Any, tokens: Any, mask: Any, pad: Any) -> list[Any] | str:
    """Return the tokens of each row without the padding on its left, or why not covered."""
    if mask is None or len(tokens) == 1:
        dense = hooks.dense_attention(tokens, mask, pad)
        return list(tokens) if dense else "attention_mask or padding"
    kept = np.asarray(hooks.as_array(mask)).astype(np.int64)
    # Zeros and then ones: a row with padding on its right or inside stays with the original.
    if ((kept != 0) & (kept != 1)).any() or (np.diff(kept, axis=1) < 0).any():
        return "attention_mask or padding"
    counts = kept.sum(axis=1)
    if not counts.all():
        return "attention_mask or padding"
    return [row[len(row) - count :] for row, count in zip(tokens, counts, strict=True)]


def _prompt_images(
    tokens: Any, prompts: list[Any], native: Any, image: Any
) -> list[int] | str:
    # The original looks up the padding too, and counts an image token there.
    if tokens.min() < 0 or tokens.max() >= native.vocab:
        return "token ids outside the vocabulary"
    if max(map(len, prompts)) >= native.max_ctx:
        return f"prompt fills the context of {native.max_ctx}"
    images = [int((prompt == image).sum()) for prompt in prompts]
    if sum(images) != int((tokens == image).sum()):
        return "attention_mask or padding"
    return images


def _inputs(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    ids: Any,
    kwargs: dict[str, Any],
    limit: int,
    pad: Any,
) -> tuple[Any, list[Any], list[Any]] | str:
    """Return ``(ids, prompt of each row, tiles of each row)`` or the first reason not covered."""
    if limit < 1:
        return "max_new_tokens"
    mask = kwargs.get("attention_mask")
    if not _vlm_state.generation_tensors(hooks, torch, model, ids, mask):
        return "input tensors, device or autocast"
    if type_name(torch, getattr(model, "dtype", None)) is None:
        return "model dtype"
    tokens = np.asarray(hooks.as_array(ids)).astype(np.int64)
    prompts = _prompts(hooks, tokens, mask, pad)
    if isinstance(prompts, str):
        return prompts
    images = _prompt_images(tokens, prompts, native, model.config.image_token_id)
    if isinstance(images, str):
        return images
    tiles = _pixels(hooks, torch, native, ids.device, kwargs, images)
    if isinstance(tiles, str):
        return tiles
    return tokens, prompts, tiles


def _cut_reason(new: Any, limit: int, room: int, eos: tuple[int, ...], max_ctx: int) -> str | None:
    """Return why a text stopped before its end, or None for a whole text."""
    if len(new) == limit or (len(new) and int(new[-1]) in eos):
        return None
    if len(new) == room:
        return f"text longer than the context of {max_ctx}"
    # The sampler stops without a token where no score is a number.
    return "the scores left the range of FP16"


def _texts(
    native: Any, prompts: list[Any], tiles: list[Any], rooms: list[int], eos: tuple[int, ...]
) -> Iterable[Any]:
    together = getattr(native, "generate_rows", None)
    if together is not None and len(prompts) > 1:
        return together(prompts, tiles, rooms, eos)
    # Each text when it is asked for: after one without an end the others are not needed.
    return (
        native.generate_ids(prompt, row, max_new_tokens=room, eos_ids=eos)
        for prompt, row, room in zip(prompts, tiles, rooms, strict=True)
    )


def _generate(
    native: Any,
    torch: Any,
    tokens: Any,
    prompts: list[Any],
    tiles: list[Any],
    limit: int,
    eos: tuple[int, ...],
    fill: int,
    device: Any,
) -> Any | str:
    """Return the sequences, or why the text of a row stopped before its end."""
    rooms = [min(limit, native.max_ctx - len(prompt)) for prompt in prompts]
    texts = []
    for text, room in zip(_texts(native, prompts, tiles, rooms, eos), rooms, strict=True):
        reason = _cut_reason(text, limit, room, eos, native.max_ctx)
        if reason is not None:
            return reason
        texts.append(text)
    new = np.full((len(texts), max(map(len, texts))), fill, dtype=np.int64)
    for row, text in zip(new, texts, strict=True):
        row[: len(text)] = text
    sequences = np.concatenate([tokens, new], axis=1)
    return torch.as_tensor(sequences, device=device, dtype=torch.long)


class _Table:
    """Stands in for the position table of the vision tower and keeps the rows that were asked for."""

    def __init__(self, torch: Any) -> None:
        self.weight = torch.zeros(1, device="cpu")
        self.rows: Any = None

    def __call__(self, rows: Any) -> Any:
        self.rows = rows
        return self.weight


def position_rows(torch: Any, model: Any) -> Any:
    """Return the row of the position table that the original adds to each patch of a full tile.

    The rows depend on the type of the model. Transformers 4.57 multiplies the place ``i / side`` of a
    patch by 1 - 1e-6 in that type. FP16 and bfloat16 round this factor to 1, so patch ``i`` takes row
    ``i``. In FP32 every place falls just below its row, so the rows are 0, 0, 1, 2 and so on, and the
    text differs. Version 4.49 has row ``i`` in every type. Therefore the original's own code gives the
    answer, without its weights.
    """
    layer = model.model.vision_model.embeddings
    side, size = layer.num_patches_per_side, layer.num_patches_per_side * layer.patch_size
    table = _Table(torch)
    stand_in = SimpleNamespace(
        patch_embedding=lambda pixels: pixels.new_zeros((1, 1, side, side)),
        position_embedding=table,
        num_patches_per_side=side,
        patch_size=layer.patch_size,
    )
    type(layer).forward(
        stand_in,
        pixel_values=torch.zeros((1, 3, size, size), dtype=model.dtype, device="cpu"),
        patch_attention_mask=torch.ones((1, side, side), dtype=torch.bool, device="cpu"),
    )
    return table.rows[0].cpu().numpy()


def _check_config(config: Any) -> None:
    if getattr(config, "model_type", None) != "idefics3":
        raise ValueError("expected model_type=idefics3")
    if not getattr(config, "tie_word_embeddings", False):
        # SmolDocling-256M-preview, for one, ships a separate lm_head.
        raise ValueError(
            "the native engine computes a tied LM head; this lm_head is untied"
        )
    text = getattr(config, "text_config", None)
    rope = getattr(text, "rope_parameters", None) or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("only unscaled RoPE runs natively")


def _checkpoint(torch: Any, model: Any) -> Callable[[Any], Callable[[], bool] | None]:
    """Return the function that begins the check of the model, see ``_vlm_state.checkpoint``."""
    config = deepcopy(model.config)
    matches = _vlm_state.checkpoint(torch, model)

    def begin(device: Any) -> Callable[[], bool] | None:
        return _vlm_state.begin(matches, device) if model.config == config else None

    return begin


def _plan(
    hooks: Any,
    torch: Any,
    model: Any,
    native: Any,
    begin: Callable[[Any], Callable[[], bool] | None],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, ...] | str:
    """Return the check of the weights that has begun and the arguments of ``_generate``, or why the call is not covered."""
    request = hooks.generation_request(args, kwargs, *_OPTIONS)
    if request is None:
        return "generate options"
    if getattr(model, "training", False):
        return "model is in training mode"
    cfg = model.generation_config
    if not hooks.generation_settings_supported(cfg, "use_cache"):
        return "generation_config"
    ids, limit = request
    setting = partial(hooks.generation_setting, cfg, kwargs)
    eos = _eos(setting)
    if isinstance(eos, str):
        return eos
    pad = setting(
        "pad_token_id", getattr(model.config.text_config, "pad_token_id", None)
    )
    # The original fills the rows that end early with the first end token if no other is set.
    fill = setting("pad_token_id", eos[0])
    if type(fill) is not int:
        return "pad_token_id"
    inputs = _inputs(hooks, torch, model, native, ids, kwargs, limit, pad)
    if isinstance(inputs, str):
        return inputs
    same = begin(ids.device)
    if same is None:
        return _vlm_state.CHANGED
    return (same, *inputs, limit, eos, fill, ids.device)


def setup(
    hooks: Any,
    load: Callable[[Any, Any, dict[str, Any]], Any],
) -> Callable[..., Any]:
    """Build the ``ModelPatches.loader`` setup that attaches the native ``generate``."""
    return partial(_attach, hooks, load)


def _attach(
    hooks: Any,
    load: Callable[[Any, Any, dict[str, Any]], Any],
    model: Any,
    ref: Any,
    args: tuple[Any, ...],
    options: dict[str, Any],
    record: dict[str, Any],
) -> Any:
    hooks.load_options(
        args,
        options,
        *hooks.HF_LOAD_OPTIONS,
        "attn_implementation",
        "_attn_implementation",
    )
    _check_config(model.config)
    torch = hooks.torch_module()
    original = model.generate
    precision = type_name(torch, model.dtype)
    if precision is None:
        fallback = partial(hooks.delegate, record, original, "model dtype")
        return None, {"generate": wraps(original)(fallback)}
    begin = _checkpoint(torch, model)
    native = load(model, ref, options)
    live = hooks.as_array(model.model.text_model.rotary_emb.inv_freq)
    check_theta(live, native.config["text"]["rope_theta"])
    record.update(model_precision=precision, effective_precision="fp16")
    if precision == "fp16" and hooks._BACKEND == "cuda":
        warnings.warn(_HALF_NOTE, stacklevel=2)

    @wraps(original)
    def generate(*args: Any, **kwargs: Any) -> Any:
        plan = _plan(hooks, torch, model, native, begin, args, kwargs)
        if isinstance(plan, str):
            return hooks.delegate(record, original, plan, *args, **kwargs)
        same, *request = plan
        result = _vlm_state.run_until_full(
            hooks, record, "idefics3 generate", same, _generate, native, torch, *request
        )
        if isinstance(result, str):
            return hooks.delegate(record, original, result, *args, **kwargs)
        return result

    return native, {"generate": generate}
