# SPDX-License-Identifier: MIT
"""Shared token-level encoder-decoder translation engine logic."""

from __future__ import annotations

import ctypes as C
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

_I32 = C.POINTER(C.c_int)
_F32 = C.POINTER(C.c_float)
_F64 = C.POINTER(C.c_double)
_EARLY_STOPPING = {False: 0, True: 1, "never": 2}

_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "create": ([C.c_char_p, C.c_char_p], C.c_void_p),
    "destroy": ([C.c_void_p], None),
    "last_error": ([], C.c_char_p),
    "translate": (
        [
            C.c_void_p,
            _I32,
            C.c_int,
            C.c_int,
            _I32,
            C.c_int,
            C.c_int,
            C.c_int,
            _I32,
            C.c_int,
            _F64,
            _F32,
            C.c_size_t,
        ],
        C.c_int,
    ),
    "translate_beams": (
        [
            C.c_void_p,
            _I32,
            _I32,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_double,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_int,
            _I32,
            C.c_int,
            _I32,
            _F32,
            _F64,
        ],
        C.c_int,
    ),
    "max_beams": ([], C.c_int),
    "max_beam_rows": ([], C.c_int),
}


def bind_seq2seq_lib(lib: C.CDLL) -> C.CDLL:
    return bind_signatures(lib, "tf_seq2seq_mt", _SIGNATURES)


def _error(lib: C.CDLL) -> RuntimeError:
    return RuntimeError(
        decode_last_error(lib, "tf_seq2seq_mt_last_error", "seq2seq_mt failed")
    )


def _ids(values: Sequence[int] | np.ndarray, vocab: int, maximum: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or len(array) > maximum:
        raise ValueError(
            f"Expected a one-dimensional sequence of up to {maximum} tokens"
        )
    if array.size and (
        array.dtype.kind not in "iu" or np.any(array < 0) or np.any(array >= vocab)
    ):
        raise ValueError("Token IDs must be integers in the model vocabulary")
    return np.ascontiguousarray(array, dtype=np.int32)


@dataclass(frozen=True)
class TranslationTiming:
    encode_ms: float
    decode_ms: float
    max_gpu_submission_ms: float
    accelerated_encoder_gemms: int
    graph_replays: int


@dataclass(frozen=True)
class Translation:
    tokens: np.ndarray
    timing: TranslationTiming
    logits: np.ndarray | None = None


@dataclass(frozen=True)
class BeamTranslation:
    """Each sentence's best hypothesis (EOS included) and its length-normalised score."""

    tokens: list[np.ndarray]
    scores: np.ndarray
    timing: TranslationTiming
    steps: int


@property
def vocab_size(self: Any) -> int:
    return int(self._config["vocab_size"])


@property
def max_positions(self: Any) -> int:
    return int(self._config["max_positions"])


@property
def suppressed_token(self: Any) -> int | None:
    """The token the decoder never emits (Marian's pad), or None."""
    plus_one = int(self._config.get("suppress_token_id_plus_one", 0))
    return plus_one - 1 if plus_one > 0 else None


@property
def decoder_quant(self: Any) -> str:
    return str(self._config["decoder_quant"])


@property
def max_beams(self: Any) -> int:
    return int(self._lib.tf_seq2seq_mt_max_beams())


@property
def max_beam_rows(self: Any) -> int:
    """The largest batch size times num_beams one call decodes."""
    return int(self._lib.tf_seq2seq_mt_max_beam_rows())


def _prepare_translate_inputs(
    engine: Any,
    source_ids: Sequence[int] | np.ndarray,
    forced_bos_id: int | None,
    decoder_prefix_ids: Sequence[int] | np.ndarray,
    max_new_tokens: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    vocab, maximum = engine.vocab_size, engine.max_positions
    source = _ids(source_ids, vocab, maximum)
    prefix = _ids(decoder_prefix_ids, vocab, maximum)
    limit = operator.index(max_new_tokens)
    if not 1 <= limit <= maximum - max(len(prefix), 1) + 1:
        raise ValueError("max_new_tokens exceeds the decoder position budget")
    bos = -1 if forced_bos_id is None else operator.index(forced_bos_id)
    if forced_bos_id is not None and not 0 <= bos < vocab:
        raise ValueError("Forced BOS token is outside the vocabulary")
    return source, prefix, limit, bos


@native_call
def translate(
    self: Any,
    source_ids: Sequence[int] | np.ndarray,
    *,
    forced_bos_id: int | None = None,
    decoder_prefix_ids: Sequence[int] | np.ndarray = (),
    max_new_tokens: int = 64,
    interactive: bool = False,
    return_logits: bool = False,
) -> Translation:
    """Generate continuation IDs, including EOS if reached."""
    source, prefix, limit, bos = _prepare_translate_inputs(
        self, source_ids, forced_bos_id, decoder_prefix_ids, max_new_tokens
    )
    output = np.empty(limit, dtype=np.int32)
    logits = np.empty((limit, self.vocab_size), dtype=np.float32) if return_logits else None
    stats = (C.c_double * 5)()
    count = self._lib.tf_seq2seq_mt_translate(
        self._handle,
        source.ctypes.data_as(_I32),
        len(source),
        bos,
        prefix.ctypes.data_as(_I32),
        len(prefix),
        limit,
        int(interactive),
        output.ctypes.data_as(_I32),
        len(output),
        stats,
        logits.ctypes.data_as(_F32) if logits is not None else None,
        logits.size if logits is not None else 0,
    )
    if count < 0:
        raise _error(self._lib)
    timing = TranslationTiming(
        stats[0], stats[1], stats[2], int(stats[3]), int(stats[4])
    )
    return Translation(
        output[:count], timing, None if logits is None else logits[:count]
    )


def _prepare_beam_inputs(
    engine: Any,
    sources: Sequence[Sequence[int] | np.ndarray],
    max_new_tokens: int,
    early_stopping: bool | str,
    forced_eos_id: int | None,
) -> tuple[list[np.ndarray], int, np.ndarray, np.ndarray]:
    vocab, maximum = engine.vocab_size, engine.max_positions
    rows = [_ids(row, vocab, maximum) for row in sources]
    limit = operator.index(max_new_tokens)
    if not 1 <= limit <= maximum:
        raise ValueError("max_new_tokens exceeds the decoder position limit")
    if type(early_stopping) not in (bool, str) or early_stopping not in _EARLY_STOPPING:
        raise ValueError("early_stopping must be False, True or 'never'")
    if forced_eos_id not in (None, int(engine._config["eos_token_id"])):
        raise ValueError("forced_eos_id must be the checkpoint's EOS token")
    lengths = np.asarray([len(row) for row in rows], dtype=np.int32)
    flat = np.ascontiguousarray(
        np.concatenate(rows) if rows else np.empty(0), dtype=np.int32
    )
    return rows, limit, lengths, flat


@native_call
def translate_beams(
    self: Any,
    sources: Sequence[Sequence[int] | np.ndarray],
    *,
    num_beams: int,
    max_new_tokens: int = 64,
    length_penalty: float = 1.0,
    early_stopping: bool | str = False,
    forced_eos_id: int | None = None,
    renormalize: bool = True,
    suppressed_id: int | None = None,
) -> BeamTranslation:
    """Beam search over a batch, as Transformers' beam search decides it."""
    rows, limit, lengths, flat = _prepare_beam_inputs(
        self, sources, max_new_tokens, early_stopping, forced_eos_id
    )
    output = np.zeros((len(rows), limit), dtype=np.int32)
    output_lens = np.zeros(len(rows), dtype=np.int32)
    scores = np.zeros(len(rows), dtype=np.float32)
    stats = (C.c_double * 6)()
    status = self._lib.tf_seq2seq_mt_translate_beams(
        self._handle,
        flat.ctypes.data_as(_I32),
        lengths.ctypes.data_as(_I32),
        len(rows),
        operator.index(num_beams),
        limit,
        float(length_penalty),
        _EARLY_STOPPING[early_stopping],
        int(forced_eos_id is not None),
        int(bool(renormalize)),
        -1 if suppressed_id is None else operator.index(suppressed_id),
        output.ctypes.data_as(_I32),
        limit,
        output_lens.ctypes.data_as(_I32),
        scores.ctypes.data_as(_F32),
        stats,
    )
    if status < 0:
        raise _error(self._lib)
    timing = TranslationTiming(
        stats[0], stats[1], stats[2], int(stats[3]), int(stats[4])
    )
    return BeamTranslation(
        [output[i, :n].copy() for i, n in enumerate(output_lens)],
        scores,
        timing,
        int(stats[5]),
    )


METHODS: dict[str, Any] = {
    "vocab_size": vocab_size,
    "max_positions": max_positions,
    "suppressed_token": suppressed_token,
    "decoder_quant": decoder_quant,
    "max_beams": max_beams,
    "max_beam_rows": max_beam_rows,
    "translate": translate,
    "translate_beams": translate_beams,
}


def install_seq2seq_mt(patches: Any, dropin: Any, load_dropin_fn: Any) -> bool:
    """Install Marian and M2M100 drop-in hooks."""
    from functools import partial
    from tinyfused_runtime import _translation

    setup = partial(_translation.setup, dropin, load_dropin_fn)
    return bool(
        patches.install(
            *(
                ("transformers", cls, "from_pretrained", patches.loader(setup))
                for cls in ("MarianMTModel", "M2M100ForConditionalGeneration")
            )
        )
    )
