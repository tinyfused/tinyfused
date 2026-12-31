# SPDX-License-Identifier: MIT
"""Shared VieNeu Turbo synthesis engine logic."""

from __future__ import annotations

import ctypes
import math
import operator
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, make_close, native_call

ENGINE = "vieneu_tts"
SAMPLE_RATE = 48000
FRAME_VALUES = 7680
MAX_POSITIONS = 1024
AUDIO_PAD = 1024
AUDIO_START = 5
AUDIO_END = 6
QUANTS = {"fp16": 0, "q8": 1, "bf12": 2}

_I = ctypes.c_int
_P = ctypes.c_void_p
_F = ctypes.c_float
_STR = ctypes.c_char_p
_IP = ctypes.POINTER(_I)
_FP = ctypes.POINTER(_F)


def _pointer(arr: Any, dtype: Any) -> Any:
    return None if arr is None else arr.ctypes.data_as(dtype)


def _ids(values: Any, name: str, low: int, high: int) -> Any:
    arr = np.asarray(values)
    if arr.size and (
        arr.dtype.kind not in "iu" or np.any(arr < low) or np.any(arr > high)
    ):
        raise ValueError(f"{name} must contain integers in [{low}, {high}]")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _vector(values: Any, count: int, name: str) -> Any:
    arr = np.ascontiguousarray(values, dtype=np.float32)
    if arr.shape != (count,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite vector of length {count}")
    return arr


def token_prompt(text_tokens: Any, reference_codes: Any = None) -> np.ndarray:
    """Compose preformatted text tokens and optional reference audio rows [T, 17]."""
    ids = _ids(text_tokens, "text tokens", 0, 418)
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("Text tokens must be a nonempty vector")
    if reference_codes is None:
        ref = np.empty((0, 16), dtype=np.int32)
    else:
        ref = _ids(reference_codes, "reference codes", 0, 1023)
        if ref.ndim != 2 or ref.shape[1] != 16:
            raise ValueError("Reference codes must have shape [frames, 16]")
    if ids.size + len(ref) > MAX_POSITIONS:
        raise ValueError("Prompt exceeds semantic context")
    rows = np.full((ids.size + len(ref), 17), AUDIO_PAD, dtype=np.int32)
    rows[: ids.size, 0] = ids
    rows[ids.size :, 0] = 7
    rows[ids.size :, 1:] = ref
    return rows


@dataclass(frozen=True)
class Sampling:
    greedy: bool = True
    temperature: float = 0.8
    top_k: int = 25
    top_p: float = 0.95
    seed: int = 0

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.temperature)
            and 1e-20 <= self.temperature <= 1e20
            and 0 < self.top_p <= 1
            and 0 <= operator.index(self.top_k) <= 1024
            and operator.index(self.seed) >= 0
        ):
            raise ValueError("Invalid sampling configuration")


def load_vieneu_lib(
    path: str | Path | None,
    *,
    create_arity: int,
    loader: Callable[[str], Any],
    load_library: Callable[[str], Any],
) -> Any:
    lib = loader(os.fspath(path)) if path is not None else load_library(ENGINE)
    signatures = {
        "create": ([_STR] * create_arity, _P),
        "destroy": ([_P], None),
        "last_error": ([], _STR),
        "get_info": ([_P, _IP], _I),
        "prefill": ([_P, _IP, _I, _FP, _I, _I, _FP, _FP], _I),
        "depth": (
            [_P, _FP, _I, _IP, _FP, _I, _I, _F, _F, _I, _I, _I, _I, _IP, _FP, _FP],
            _I,
        ),
        "decode": ([_P, _IP, _I, _I, _I, _FP], _I),
    }
    return bind_signatures(lib, "tf_vieneu_tts", signatures)


def init_vieneu_info(self: Any) -> None:
    info = np.empty(3, dtype=np.int32)
    self._check(
        self._lib.tf_vieneu_tts_get_info(self._handle, _pointer(info, _IP)),
        "get_info",
    )
    self.acoustic_layers = int(info[0])
    self.supports_speaker = bool(info[1])
    self.codec_channels = int(info[2])
    self.samples_per_frame = FRAME_VALUES // self.codec_channels
    self.sample_rate = SAMPLE_RATE


def vieneu_error(self: Any) -> str:
    return decode_last_error(
        self._lib, "tf_vieneu_tts_last_error", "unknown native error"
    )


def vieneu_check(self: Any, code: int, operation: str) -> None:
    if code != 0:
        raise RuntimeError(f"VieNeu {operation} failed: {self._error()}")


vieneu_close = make_close("tf_vieneu_tts_destroy")


@native_call
def vieneu_phoneme_prompt(
    self: Any, phonemes: str, reference_codes: Any = None, *, style: int = 16
) -> np.ndarray:
    """Tokenize upstream phonemes and add style, prompt boundaries and reference codes."""
    if self._tokenizer is None:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        if self._tokenizer_path is not None:
            self._tokenizer = Tokenizer.from_file(str(self._tokenizer_path))
        elif isinstance(self._tokenizer_json, str):
            self._tokenizer = Tokenizer.from_str(self._tokenizer_json)
        else:
            raise ValueError("No tokenizer JSON was supplied with the checkpoint")
    ids = self._tokenizer.encode(phonemes, add_special_tokens=False).ids
    return token_prompt([style, 3, *ids, 4], reference_codes)


@native_call
def vieneu_semantic(
    self: Any,
    prompt: Any,
    *,
    speaker: Any = None,
    quant: str = "fp16",
    interactive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run tokenized semantic prefill and return the final hidden state and tied text logits."""
    rows = _ids(prompt, "prompt", 0, AUDIO_PAD)
    if (
        rows.ndim != 2
        or rows.shape[1] != 17
        or not 1 <= len(rows) <= MAX_POSITIONS
        or np.any(rows[:, 0] >= 419)
    ):
        raise ValueError("Expected a valid prompt [T, 17] with T in [1, 1024]")
    speaker_vec = None if speaker is None else _vector(speaker, 192, "speaker")
    h = np.empty(768, dtype=np.float32)
    logits = np.empty(419, dtype=np.float32)
    self._check(
        self._lib.tf_vieneu_tts_prefill(
            self._handle,
            _pointer(rows, _IP),
            len(rows),
            _pointer(speaker_vec, _FP),
            QUANTS[quant],
            int(interactive),
            _pointer(h, _FP),
            _pointer(logits, _FP),
        ),
        "semantic prefill",
    )
    return h, logits


@native_call
def vieneu_depth(
    self: Any,
    hidden: Any,
    text_id: int,
    teacher: Any,
    draws: Any,
    sampling: Sampling,
    quant: str,
    graph: bool,
    interactive: bool,
    advance: bool,
    return_logits: bool,
) -> tuple[np.ndarray, Any, np.ndarray]:
    code = np.empty(16, dtype=np.int32)
    logits = np.empty((16, 1024), dtype=np.float32) if return_logits else None
    eos = np.empty(419, dtype=np.float32)
    self._check(
        self._lib.tf_vieneu_tts_depth(
            self._handle,
            _pointer(hidden, _FP),
            text_id,
            _pointer(teacher, _IP),
            _pointer(draws, _FP),
            int(sampling.greedy),
            sampling.top_k,
            sampling.temperature,
            sampling.top_p,
            QUANTS[quant],
            int(graph),
            int(interactive),
            int(advance),
            _pointer(code, _IP),
            _pointer(logits, _FP),
            _pointer(eos, _FP),
        ),
        "acoustic decode",
    )
    return code, logits, eos


@native_call
def vieneu_acoustic(
    self: Any,
    hidden: Any,
    *,
    text_id: int = AUDIO_START,
    teacher_codes: Any = None,
    sampling: Sampling = Sampling(),
    draws: Any = None,
    quant: str = "fp16",
    graph: bool = False,
    interactive: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return sampled or teacher-forced codes, per-slot logits, and acoustic EOS logits."""
    state = _vector(hidden, 768, "hidden")
    teacher = (
        None
        if teacher_codes is None
        else _ids(teacher_codes, "teacher codes", 0, 1023)
    )
    if teacher is not None and teacher.shape != (16,):
        raise ValueError("Teacher codes must have shape [16]")
    text_id = operator.index(text_id)
    if not -1 <= text_id < 419:
        raise ValueError("Text conditioning token out of range")
    d = (
        np.random.default_rng(sampling.seed).random(16, dtype=np.float32)
        if draws is None
        else _vector(draws, 16, "draws")
    )
    return self._depth(
        state, text_id, teacher, d, sampling, quant, graph, interactive, False, True
    )


@native_call
def vieneu_decode(
    self: Any, codes: Any, *, interleaved: bool = False, interactive: bool = False
) -> np.ndarray:
    """Decode codes [T, 16] to 48 kHz mono, or return raw interleaved codec output."""
    frames = _ids(codes, "codec codes", 0, 1023)
    if frames.ndim != 2 or frames.shape[1] != 16 or len(frames) > MAX_POSITIONS:
        raise ValueError("Codec codes must have shape [T, 16] with T <= 1024")
    pcm = np.empty(
        len(frames) * (FRAME_VALUES if interleaved else self.samples_per_frame),
        dtype=np.float32,
    )
    if len(frames):
        self._check(
            self._lib.tf_vieneu_tts_decode(
                self._handle,
                _pointer(frames, _IP),
                len(frames),
                int(interleaved),
                int(interactive),
                _pointer(pcm, _FP),
            ),
            "codec decode",
        )
    return pcm


@native_call
def vieneu_synthesize(
    self: Any,
    prompt: Any,
    *,
    max_frames: int = 128,
    speaker: Any = None,
    sampling: Sampling = Sampling(),
    draws: Any = None,
    quant: str = "fp16",
    graph: bool = True,
    interactive: bool = False,
    stop_at_eos: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate codes and waveform from a tokenized prompt, stopping at acoustic EOS."""
    count = operator.index(max_frames)
    if not 1 <= count <= MAX_POSITIONS:
        raise ValueError("max_frames must be in [1, 1024]")
    rows = np.asarray(prompt)
    self.semantic(rows, speaker=speaker, quant=quant, interactive=interactive)
    count = min(count, MAX_POSITIONS + 1 - len(rows))
    if draws is None:
        random = np.random.default_rng(sampling.seed).random(
            (count, 16), dtype=np.float32
        )
    else:
        random = np.ascontiguousarray(draws, dtype=np.float32)
        if random.shape != (count, 16) or not np.all((random >= 0) & (random < 1)):
            raise ValueError(
                f"draws must have shape [{count}, 16] and values in [0, 1)"
            )
    frames = []
    for i in range(count):
        frame, _, eos = self._depth(
            None,
            AUDIO_START,
            None,
            random[i],
            sampling,
            quant,
            graph,
            interactive,
            i + 1 < count,
            False,
        )
        frames.append(frame)
        if stop_at_eos and int(np.argmax(eos)) == AUDIO_END:
            break
    codes = np.stack(frames)
    return self.decode(codes, interactive=interactive), codes


def make_vieneu_from_pretrained(
    pack_fn: Any, default_cache_dir_fn: Any, model_id: str
) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path = model_id,
        *,
        cache_dir: str | Path | None = None,
        codec_dir: str | Path | None = None,
        lib_path: str | Path | None = None,
    ) -> Any:
        output = Path(cache_dir) if cache_dir is not None else default_cache_dir_fn(ENGINE)
        return cls(
            pack_fn(model, output / "vieneu_turbo.tfw", codec_dir=codec_dir),
            lib_path=lib_path,
        )

    return from_pretrained
