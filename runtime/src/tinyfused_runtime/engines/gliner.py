# SPDX-License-Identifier: Apache-2.0
"""Shared GLiNER span scoring engine logic."""

from __future__ import annotations

import ctypes as C
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

_HANDLE = C.c_void_p
_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "create": ([C.c_char_p, C.c_char_p, C.c_int], _HANDLE),
    "destroy": ([_HANDLE], None),
    "last_error": ([], C.c_char_p),
    "score_spans": ([_HANDLE] * 4 + [C.c_int] * 6 + [_HANDLE], C.c_int),
}


def bind_gliner_lib(lib: C.CDLL) -> C.CDLL:
    return bind_signatures(lib, "tf_gliner", _SIGNATURES)


def _matrix(values: Any, name: str) -> np.ndarray:
    a = np.asarray(values)
    if a.ndim == 1:
        a = a[None, :]
    if (
        a.ndim != 2
        or not a.size
        or a.dtype.kind not in "iu"
        or np.any(a < np.iinfo(np.int32).min)
        or np.any(a > np.iinfo(np.int32).max)
    ):
        raise ValueError(f"{name} must be a nonempty integer matrix in the int32 range")
    return np.ascontiguousarray(a, dtype=np.int32)


def _raise_native(self: Any) -> None:
    raise RuntimeError(
        decode_last_error(self._lib, "tf_gliner_last_error", "GLiNER GPU call failed")
    )


def _resolve_positions(
    meta: dict[str, Any],
    ids: np.ndarray,
    nonpad: np.ndarray,
    pad: int,
    position_ids: Any,
    encoder: str,
) -> np.ndarray:
    if position_ids is not None:
        return _matrix(position_ids, "position IDs")
    if meta.get(encoder + ".architecture") == "roberta":
        return np.cumsum(nonpad, axis=1, dtype=np.int32) * nonpad + pad
    return np.broadcast_to(np.arange(ids.shape[1], dtype=np.int32), ids.shape)


def _resolve_mask(
    ids: np.ndarray, nonpad: np.ndarray, attention_mask: Any
) -> np.ndarray:
    mask = nonpad if attention_mask is None else np.asarray(attention_mask)
    if mask.ndim == 1 and len(ids) == 1:
        mask = mask[None, :]
    if mask.shape != ids.shape or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a binary attention mask matching token IDs")
    return mask


def _pack_tokens(
    self: Any,
    ids: Any,
    attention_mask: Any,
    position_ids: Any,
    token_type_ids: Any,
    encoder: str,
) -> np.ndarray:
    ids = _matrix(ids, "token IDs")
    if ids.shape[1] > 2048:
        raise ValueError("GLiNER supports up to 2048 input tokens")
    pad = self._meta.get(encoder + ".pad_id", 0)
    nonpad = ids != pad
    mask = _resolve_mask(ids, nonpad, attention_mask)
    pos = _resolve_positions(self._meta, ids, nonpad, pad, position_ids, encoder)
    types = (
        np.zeros_like(ids)
        if token_type_ids is None
        else _matrix(token_type_ids, "token type IDs")
    )
    if pos.shape != ids.shape or types.shape != ids.shape:
        raise ValueError("Position and token type IDs must match token IDs")
    return np.ascontiguousarray(
        np.stack((ids, pos, mask.astype(np.int32), types), axis=-1)
    )


def _prepare_span_labels(
    engine: Any,
    batch: int,
    seq: int,
    prompt_indices: Any,
    label_input_ids: Any,
    label_attention_mask: Any,
    label_position_ids: Any,
    label_token_type_ids: Any,
) -> tuple[np.ndarray, int, int]:
    if engine.bi_encoder:
        if prompt_indices is not None or label_input_ids is None:
            raise ValueError(
                "Bi-encoder scoring requires separate label token sequences"
            )
        labels = engine._pack_tokens(
            label_input_ids,
            label_attention_mask,
            label_position_ids,
            label_token_type_ids,
            "label",
        )
        return labels, labels.shape[0], labels.shape[1]
    label_args = (
        label_input_ids,
        label_attention_mask,
        label_position_ids,
        label_token_type_ids,
    )
    if prompt_indices is None or any(v is not None for v in label_args):
        raise ValueError("Uni-encoder scoring requires prompt token indices")
    labels = _matrix(prompt_indices, "prompt indices")
    if labels.shape[0] != batch or labels.shape[1] > seq:
        raise ValueError("Prompt indices must have shape [batch, classes <= tokens]")
    return labels, labels.shape[1], 0


@native_call
def score_spans(
    self: Any,
    input_ids: Any,
    word_starts: Any,
    prompt_indices: Any = None,
    *,
    attention_mask: Any = None,
    position_ids: Any = None,
    token_type_ids: Any = None,
    label_input_ids: Any = None,
    label_attention_mask: Any = None,
    label_position_ids: Any = None,
    label_token_type_ids: Any = None,
    interactive: bool | None = None,
    sigmoid: bool = False,
) -> np.ndarray:
    """Return float32 [batch, words, max_width, classes] logits or probabilities."""
    tokens = self._pack_tokens(
        input_ids, attention_mask, position_ids, token_type_ids, "text"
    )
    batch, seq, _ = tokens.shape
    words = _matrix(word_starts, "word starts")
    if not 1 <= batch <= 64 or words.shape[0] != batch or words.shape[1] > seq:
        raise ValueError(
            "Word starts must have shape [batch, words <= tokens] with batch <= 64"
        )
    labels, classes, label_seq = _prepare_span_labels(
        self,
        batch,
        seq,
        prompt_indices,
        label_input_ids,
        label_attention_mask,
        label_position_ids,
        label_token_type_ids,
    )
    shape = (batch, words.shape[1], self.max_width, classes)
    if classes > 2048 or batch * words.shape[1] * self.max_width * classes > 1 << 26:
        raise ValueError("GLiNER output is too large")
    out = np.empty(shape, dtype=np.float32)
    mode = self.interactive if interactive is None else interactive
    if self._lib.tf_gliner_score_spans(
        self._handle,
        tokens.ctypes.data,
        words.ctypes.data,
        labels.ctypes.data,
        batch,
        seq,
        words.shape[1],
        classes,
        label_seq,
        int(bool(mode)),
        out.ctypes.data,
    ):
        self._raise_native()
    if sigmoid:
        return np.exp(-np.logaddexp(np.float32(0), -out))
    return out


METHODS: dict[str, Any] = {
    "_raise_native": _raise_native,
    "_pack_tokens": _pack_tokens,
    "score_spans": score_spans,
}


def make_gliner_from_pretrained(
    pack_fn: Any, default_cache_dir_fn: Any, model_id: str
) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path = model_id,
        *,
        tfw_path: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        import hashlib

        key = str(Path(model).resolve()) if Path(model).is_dir() else str(model)
        suffix = hashlib.sha256(key.encode()).hexdigest()[:12]
        output = (
            tfw_path or default_cache_dir_fn("gliner") / f"{Path(model).name}-{suffix}.tfw"
        )
        return cls(pack_fn(model, output), **kwargs)

    return from_pretrained
