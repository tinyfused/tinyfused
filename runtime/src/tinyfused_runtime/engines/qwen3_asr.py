# SPDX-License-Identifier: MIT
"""Shared Qwen3-ASR engine logic from mono 16 kHz PCM and packed weights."""

from __future__ import annotations

import ctypes
import math
import operator
import os
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._qwen3_asr_tokenizer import load_tokenizer as _tokenizer

from ._ctypes_wrapper import bind_signatures, decode_last_error, make_close, native_call

ENGINE = "qwen3_asr"
SAMPLE_RATE = 16000
HOP = 160
MAX_FRAMES = 120000
CHUNK = 100
MEL_BINS = 128
QUANTS = {"fp16": 0, "q8": 1, "bf12": 2, "q4": 3, "q8_g32": 1, "q4_g32": 3}

_F = ctypes.POINTER(ctypes.c_float)
_I = ctypes.POINTER(ctypes.c_int)
_P = ctypes.c_void_p
_N = ctypes.c_int
_C = ctypes.c_char_p

_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "create": ([_C, _C, _N], _P),
    "destroy": ([_P], None),
    "last_error": ([], _C),
    "features": ([_P, _F, _N, _N, _F, _N], _N),
    "encode": ([_P, _F, _N, _F, _N], _N),
    "encode_features": ([_P, _F, _N, _F, _N], _N),
    "clear_audio": ([_P], _N),
    "prefill": ([_P, _I, _N, _F, _N], _N),
    "step": ([_P, _N, _N, _F], _N),
    "last_logits": ([_P, _F], _N),
    "bf12_stats": ([_P, _I], _N),
    "generate": (
        [
            _P,
            _N,
            _N,
            _I,
            _N,
            _N,
            _N,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint64,
            _N,
            _N,
            _I,
        ],
        _N,
    ),
}


@dataclass(frozen=True)
class SampleConfig:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or not 1e-6 <= self.temperature <= 1e6:
            raise ValueError("temperature must be finite and in [1e-6, 1e6]")
        if not 0 <= operator.index(self.top_k) <= 64:
            raise ValueError("top_k must be in [0, 64]")
        if not 0 < self.top_p <= 1 or float(ctypes.c_float(self.top_p).value) == 0:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 <= operator.index(self.seed) < 1 << 64:
            raise ValueError("seed must be an unsigned 64-bit integer")


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str


def audio_token_count(frames: int) -> int:
    """Count valid CNN outputs after splitting the mel sequence into 100-frame chunks."""
    full, tail = divmod(operator.index(frames), CHUNK)
    if full < 0:
        raise ValueError("Frame count must be nonnegative")
    return full * 13 + (tail + 7) // 8


def asr_prompt(
    audio_tokens: int, *, context: str = "", language: str | None = None
) -> str:
    """Create the Qwen3-ASR chat prompt with one placeholder for each projected audio row."""
    if audio_tokens <= 0:
        raise ValueError("A transcription prompt needs at least one audio token")
    special = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|audio_")
    if any(token in context for token in special):
        raise ValueError("Context includes ASR prompt control tokens")
    if language is not None and not language.strip().isalpha():
        raise ValueError("language must be a language name")
    suffix = f"language {language.strip().capitalize()}<asr_text>" if language else ""
    span = "<|audio_start|>" + "<|audio_pad|>" * audio_tokens + "<|audio_end|>"
    return (
        f"<|im_start|>system\n{context}<|im_end|>\n"
        f"<|im_start|>user\n{span}<|im_end|>\n<|im_start|>assistant\n{suffix}"
    )


def load_qwen3_asr_lib(
    path: str | pathlib.Path | None,
    *,
    lib_name: str,
    lib_env: str,
    load_library: Callable[..., ctypes.CDLL],
) -> ctypes.CDLL:
    if path is not None:
        lib = load_library(ENGINE, lib_path=pathlib.Path(path).resolve())
    else:
        directory = os.environ.get(lib_env)
        override = pathlib.Path(directory) / lib_name if directory else None
        if override is not None and override.is_file():
            lib = load_library(ENGINE, lib_path=override.resolve())
        else:
            lib = load_library(ENGINE)
    return bind_signatures(lib, "tf_qwen3_asr", _SIGNATURES)


def _pcm(samples: Any) -> Any:
    buf = np.asarray(samples)
    if buf.ndim != 1 or not HOP <= buf.size <= MAX_FRAMES * HOP:
        raise ValueError("Expected 10 ms to 20 minutes of mono 16 kHz PCM")
    if buf.dtype == np.int16:
        return np.ascontiguousarray(buf, dtype=np.float32) / np.float32(32768)
    if buf.dtype.kind != "f":
        raise TypeError("PCM samples must be floating point or signed int16")
    buf = np.ascontiguousarray(buf, dtype=np.float32)
    if not np.isfinite(buf).all():
        raise ValueError("PCM samples must be finite")
    return buf


def _fp(arr: Any) -> Any:
    return arr.ctypes.data_as(_F)


def _ip(arr: Any) -> Any:
    return arr.ctypes.data_as(_I)


def _quant(name: str) -> int:
    try:
        return QUANTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown decode weight mode {name!r}") from exc


def init_qwen3_asr_meta(
    self: Any,
    meta: dict[str, Any],
    *,
    packer_format: str,
    max_ctx: int,
    tokenizer_dir: str | pathlib.Path | None,
) -> None:
    if meta.get("format") != packer_format or not isinstance(meta.get("config"), dict):
        raise ValueError("Expected packed Qwen3-ASR weights")
    self.config = meta["config"]
    self.dim = int(self.config["dim"])
    self.vocab = int(self.config["vocab"])
    self.max_ctx = operator.index(max_ctx)
    if not 1 <= self.max_ctx <= self.config["max_pos"]:
        raise ValueError("max_ctx is outside the checkpoint context range")
    self.audio_token_id = int(self.config["audio_token_id"])
    self.eos_token_ids = tuple(operator.index(i) for i in meta["eos_token_ids"])
    if not 1 <= len(self.eos_token_ids) <= 4 or any(
        not 0 <= i < self.vocab for i in self.eos_token_ids
    ):
        raise ValueError("Invalid EOS token ids in Qwen3-ASR manifest")
    self.tokenizer = (
        _tokenizer(pathlib.Path(tokenizer_dir)) if tokenizer_dir is not None else None
    )


def qwen3_asr_raise(self: Any, stage: str) -> None:
    message = decode_last_error(
        self._lib, "tf_qwen3_asr_last_error", "unknown native error"
    )
    raise RuntimeError(f"Qwen3-ASR {stage} failed: {message}")


def qwen3_asr_check(self: Any, rc: int, stage: str) -> None:
    if rc != 0:
        self._raise(stage)


qwen3_asr_close = make_close("tf_qwen3_asr_destroy")


@native_call
def qwen3_asr_features(
    self: Any, samples: Any, *, right_pad: int = 0, interactive: bool = False
) -> Any:
    """Return Whisper log-mel features for one mono 16 kHz sample sequence."""
    pcm = _pcm(samples)
    padding = operator.index(right_pad)
    if not 0 <= padding <= MAX_FRAMES * HOP - pcm.size:
        raise ValueError("Invalid PCM right padding")
    out = np.empty((MEL_BINS, (pcm.size + padding) // HOP), dtype=np.float32)
    self._check(
        self._lib.tf_qwen3_asr_features(
            self._handle, _fp(pcm), pcm.size, padding, _fp(out), int(interactive)
        ),
        "frontend",
    )
    return out


@native_call
def qwen3_asr_encode_audio(
    self: Any, samples: Any, *, interactive: bool = False, readback: bool = True
) -> Any:
    """Run the audio tower and retain projected rows for the next prompt."""
    pcm = _pcm(samples)
    rows = audio_token_count(pcm.size // HOP)
    out = np.empty((rows, self.dim), dtype=np.float32) if readback else None
    self._check(
        self._lib.tf_qwen3_asr_encode(
            self._handle,
            _fp(pcm),
            pcm.size,
            _fp(out) if readback else None,
            int(interactive),
        ),
        "audio encoder",
    )
    return out


@native_call
def qwen3_asr_encode_features(
    self: Any, features: Any, *, interactive: bool = False
) -> Any:
    """Encode an unpadded [128, frames] log-mel array."""
    mel = np.ascontiguousarray(features, dtype=np.float32)
    if (
        mel.ndim != 2
        or mel.shape[0] != MEL_BINS
        or not 1 <= mel.shape[1] <= MAX_FRAMES
        or not np.isfinite(mel).all()
    ):
        raise ValueError("Expected finite [128, frames] log-mel features")
    out = np.empty((audio_token_count(mel.shape[1]), self.dim), dtype=np.float32)
    self._check(
        self._lib.tf_qwen3_asr_encode_features(
            self._handle, _fp(mel), mel.shape[1], _fp(out), int(interactive)
        ),
        "audio encoder",
    )
    return out


@native_call
def qwen3_asr_clear_audio(self: Any) -> None:
    self._check(self._lib.tf_qwen3_asr_clear_audio(self._handle), "clear audio")


@native_call
def qwen3_asr_prefill(
    self: Any, token_ids: Any, *, interactive: bool = False, readback: bool = True
) -> Any:
    """Initialize the KV cache, inserting audio rows at the audio token ids."""
    ids = np.asarray(token_ids)
    if (
        ids.ndim != 1
        or not 1 <= ids.size <= self.max_ctx
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= self.vocab)
    ):
        raise ValueError("Expected a sequence of in-vocabulary token ids within max_ctx")
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    out = np.empty(self.vocab, dtype=np.float32) if readback else None
    self._check(
        self._lib.tf_qwen3_asr_prefill(
            self._handle,
            _ip(ids),
            ids.size,
            _fp(out) if readback else None,
            int(interactive),
        ),
        "prefill",
    )
    return out


@native_call
def qwen3_asr_last_logits(self: Any) -> Any:
    out = np.empty(self.vocab, dtype=np.float32)
    self._check(
        self._lib.tf_qwen3_asr_last_logits(self._handle, _fp(out)), "last logits"
    )
    return out


@native_call
def qwen3_asr_bf12_stats(self: Any) -> dict[str, int]:
    """Return the number of packed matrices and FP16 CSR entries."""
    out = np.empty(3, dtype=np.int32)
    self._check(
        self._lib.tf_qwen3_asr_bf12_stats(self._handle, _ip(out)), "BF12 stats"
    )
    return {"packed": int(out[0]), "total": int(out[1]), "escapes": int(out[2])}


@native_call
def qwen3_asr_step(self: Any, token: int, *, quant: str = "fp16") -> Any:
    """Feed one teacher-forced token and return the resulting logits."""
    token = operator.index(token)
    if not 0 <= token < self.vocab:
        raise ValueError("Token id is outside the vocabulary")
    out = np.empty(self.vocab, dtype=np.float32)
    self._check(
        self._lib.tf_qwen3_asr_step(self._handle, token, _quant(quant), _fp(out)),
        "decode step",
    )
    return out


@native_call
def qwen3_asr_decode(
    self: Any,
    max_new_tokens: int = 256,
    *,
    quant: str = "fp16",
    sample: SampleConfig | None = None,
    eos: Sequence[int] | None = None,
    interactive: bool = False,
    use_graph: bool = True,
) -> Any:
    """Generate token ids from the current logits and cache, including a terminating EOS."""
    steps = operator.index(max_new_tokens)
    if not 1 <= steps <= self.max_ctx:
        raise ValueError("max_new_tokens must be in [1, max_ctx]")
    stop_ids = tuple(
        operator.index(i) for i in (self.eos_token_ids if eos is None else eos)
    )
    if len(stop_ids) > 4 or any(not 0 <= i < self.vocab for i in stop_ids):
        raise ValueError("Invalid EOS token ids")
    eos_array = np.asarray(stop_ids, dtype=np.int32)
    out = np.empty(steps, dtype=np.int32)
    sc = sample or SampleConfig()
    n = self._lib.tf_qwen3_asr_generate(
        self._handle,
        steps,
        _quant(quant),
        _ip(eos_array),
        eos_array.size,
        int(sample is not None),
        sc.top_k,
        sc.top_p,
        sc.temperature,
        sc.seed,
        int(interactive),
        int(use_graph),
        _ip(out),
    )
    if n < 0:
        self._raise("generation")
    return out[:n]


@native_call
def qwen3_asr_generate_ids(
    self: Any,
    input_ids: Any,
    samples: Any,
    max_new_tokens: int = 256,
    *,
    quant: str = "fp16",
    sample: SampleConfig | None = None,
    interactive: bool = False,
    use_graph: bool = True,
) -> Any:
    """Run one complete audio-conditioned generation under the native handle lock."""
    self.encode_audio(samples, interactive=interactive, readback=False)
    self.prefill(input_ids, interactive=interactive, readback=False)
    return self.decode(
        max_new_tokens,
        quant=quant,
        sample=sample,
        interactive=interactive,
        use_graph=use_graph,
    )


@native_call
def qwen3_asr_transcribe(
    self: Any,
    samples: Any,
    *,
    context: str = "",
    language: str | None = None,
    max_new_tokens: int = 256,
    quant: str = "fp16",
    sample: SampleConfig | None = None,
    interactive: bool = False,
    use_graph: bool = True,
) -> Transcription:
    """Transcribe 16 kHz PCM with optional context and a forced language."""
    if self.tokenizer is None:
        raise RuntimeError(
            "Transcription needs a tokenizer directory or from_pretrained()"
        )
    pcm = _pcm(samples)
    prompt = asr_prompt(
        audio_token_count(pcm.size // HOP), context=context, language=language
    )
    ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
    generated = self.generate_ids(
        ids,
        pcm,
        max_new_tokens,
        quant=quant,
        sample=sample,
        interactive=interactive,
        use_graph=use_graph,
    )
    decoded = str(
        self.tokenizer.decode(generated.tolist(), skip_special_tokens=True)
    ).strip()
    if language is not None:
        return Transcription(decoded, language.strip().capitalize())
    header, marker, text = decoded.partition("<asr_text>")
    if marker and header.startswith("language "):
        return Transcription(text.strip(), header[len("language ") :].strip())
    return Transcription(decoded, "")


def make_qwen3_asr_from_pretrained(
    resolve_fn: Any, pack_fn: Any, default_cache_dir_fn: Any
) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model_id_or_dir: str | pathlib.Path,
        cache_dir: str | pathlib.Path | None = None,
        max_ctx: int = 4096,
        *,
        lib_path: str | pathlib.Path | None = None,
    ) -> Any:
        model = resolve_fn(model_id_or_dir)
        slug = str(model_id_or_dir).rstrip("/").replace("/", "__")
        directory = (
            pathlib.Path(cache_dir)
            if cache_dir is not None
            else default_cache_dir_fn(ENGINE)
        )
        weights = pack_fn(model, directory / f"{slug}.tfw")
        return cls(weights, max_ctx=max_ctx, tokenizer_dir=model, lib_path=lib_path)

    return from_pretrained
