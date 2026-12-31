# SPDX-License-Identifier: MIT
"""Shared KittenTTS synthesis engine logic."""

from __future__ import annotations

import ctypes
import math
import os
import pathlib
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any, cast

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

_F32 = ctypes.POINTER(ctypes.c_float)
_I32 = ctypes.POINTER(ctypes.c_int32)
Frontend = Callable[[str, str], Sequence[str]]

_BASE_SIGNATURES: dict[str, tuple[list[Any], Any]] = {
    "create": ([ctypes.c_char_p, ctypes.c_int32], ctypes.c_void_p),
    "destroy": ([ctypes.c_void_p], None),
    "last_error": ([], ctypes.c_char_p),
    "synthesize": (
        [
            ctypes.c_void_p,
            _I32,
            ctypes.c_int32,
            _F32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.POINTER(_F32),
            _I32,
            _I32,
        ],
        ctypes.c_int,
    ),
}


def load_kitten_lib(
    path: str | pathlib.Path | None,
    *,
    lib_name: str,
    lib_env: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], ctypes.CDLL],
    has_max_command_ms: bool,
) -> ctypes.CDLL:
    if path is None:
        override = os.environ.get(lib_env)
        folder = (
            pathlib.Path(override)
            if override
            else pathlib.Path(pkg_file).resolve().parents[1] / "_libs"
        )
        path = folder / lib_name
    sigs = dict(_BASE_SIGNATURES)
    if has_max_command_ms:
        sigs["max_command_ms"] = ([ctypes.c_void_p], ctypes.c_double)
    return bind_signatures(loader(os.fspath(path)), "tf_kitten_tts", sigs)


def _error(lib: ctypes.CDLL) -> RuntimeError:
    return RuntimeError(
        decode_last_error(
            lib, "tf_kitten_tts_last_error", "KittenTTS native engine failed"
        )
    )


def _valid_voice_entry(
    key: Any, entry: Any, seen: dict[str, int], style_width: int
) -> bool:
    return (
        isinstance(key, str)
        and key.casefold() not in seen
        and isinstance(entry, dict)
        and entry.get("shape") == [510, style_width]
        and entry.get("nbytes") == 510 * style_width * 4
        and entry.get("dtype") == "float32"
        and type(entry.get("offset")) is int
    )


def _style_pack_offsets(meta: dict[str, Any], style_width: int) -> dict[str, int]:
    result: dict[str, int] = {}
    voices = meta.get("voices")
    table = meta.get("tensors")
    if not isinstance(voices, list) or not voices or not isinstance(table, dict):
        raise ValueError("Missing KittenTTS voice pack metadata")
    for i, key in enumerate(voices):
        entry = table.get(f"voice.{i}")
        if not _valid_voice_entry(key, entry, result, style_width):
            raise ValueError("Invalid KittenTTS voice pack metadata")
        result[key.casefold()] = entry["offset"]
    return result


def _finish_chunk(
    waveform: np.ndarray, durations: np.ndarray, keep_start: bool
) -> np.ndarray:
    output = np.clip(waveform, -1.0, 1.0)
    spf = max(1, round(len(output) / max(1, int(durations.sum()))))
    start = 0 if keep_start else max(0, int(durations[0]) - 1) * spf
    end = max(0, int(durations[-1]) - 1) * spf
    if start + end + spf < len(output):
        output = output[start : len(output) - end]
    output = np.ascontiguousarray(output)
    fade = min(120, len(output) // 8)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        output[:fade] *= ramp
        output[-fade:] *= ramp[::-1]
    return output


def _valid_vocab(vocab: Any, language: Any, vocab_size: int) -> bool:
    if not isinstance(vocab, dict) or not isinstance(language, str):
        return False
    return all(
        isinstance(k, str) and len(k) == 1 and type(v) is int and 0 <= v < vocab_size
        for k, v in vocab.items()
    )


def init_kitten_meta(
    self: Any,
    meta: dict[str, Any],
    *,
    packer_format: str,
    sample_rate: int,
    vocab_size: int,
    style_width: int,
    max_tokens: int,
    device: int,
    frontend: Frontend | None,
    g2p_dir: str | pathlib.Path | None,
) -> None:
    if meta.get("format") != packer_format or meta.get("sample_rate") != sample_rate:
        raise ValueError("Expected a packed KittenTTS acoustic checkpoint")
    self._style_width = style_width
    self._vocab_size = vocab_size
    self._max_tokens = max_tokens
    self._voice_offsets = _style_pack_offsets(meta, style_width)
    vocab, language = meta.get("vocab"), meta.get("language")
    if not _valid_vocab(vocab, language, vocab_size):
        raise ValueError("Invalid KittenTTS phoneme vocabulary or language")
    self._vocab = vocab
    self.language = language
    self.family = str(meta["family"])
    self._model_id = str(meta["model_id"])
    self._style_bytes = np.memmap(self._tfw, dtype="u1", mode="r")
    self._frontend = frontend
    self._g2p_dir = pathlib.Path(g2p_dir) if g2p_dir is not None else None
    if not 0 <= device <= 2**31 - 1:
        raise ValueError("Device index is outside the native integer range")


@property
def voices(self: Any) -> tuple[str, ...]:
    return tuple(self._voice_offsets)


def tokenize(self: Any, phonemes: str) -> list[int]:
    """Convert phoneme symbols to the model's boundary-marked IDs."""
    ids = [0]
    for char in phonemes:
        if char in self._vocab:
            ids.append(self._vocab[char])
        elif char in "()" and "," in self._vocab:
            ids.append(self._vocab[","])
    ids.extend((10, 0))
    if len(ids) > self._max_tokens:
        raise ValueError(
            f"KittenTTS accepts at most {self._max_tokens} tokens per chunk"
        )
    return ids


def _voice_style(self: Any, voice: str | None, count: int) -> np.ndarray:
    key = self.voices[0] if voice is None else voice.casefold()
    offset = self._voice_offsets.get(key)
    if offset is None:
        raise ValueError(f"Unknown voice {voice!r} in the {self.language} pack")
    row = min(count - 1, 509)
    width = self._style_width
    start = offset + row * width * 4
    return self._style_bytes[start : start + width * 4].view("<f4")


def _validate_synth_tokens(
    tokens: Sequence[int] | np.ndarray, max_tokens: int, vocab_size: int
) -> np.ndarray:
    ids = np.asarray(tokens)
    bad_ids = (
        ids.ndim != 1
        or not 1 <= ids.size <= max_tokens
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= vocab_size)
    )
    if bad_ids:
        raise ValueError("Invalid KittenTTS input token IDs")
    return np.ascontiguousarray(ids, dtype=np.int32)


def _validate_synth_style(
    engine: Any, voice: str | None, style: np.ndarray | None, token_count: int
) -> np.ndarray:
    if style is None:
        style = engine._voice_style(voice, token_count)
    elif voice is not None:
        raise ValueError("Pass either a voice or an explicit style")
    arr = np.ascontiguousarray(style, dtype=np.float32)
    if arr.size != engine._style_width or not np.isfinite(arr).all():
        raise ValueError(
            f"Style must contain {engine._style_width} finite float32 values"
        )
    return arr


def _validate_synth_inputs(
    engine: Any,
    tokens: Sequence[int] | np.ndarray,
    voice: str | None,
    style: np.ndarray | None,
    speed: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    ids = _validate_synth_tokens(tokens, engine._max_tokens, engine._vocab_size)
    f32_speed = np.float32(speed)
    if not math.isfinite(speed) or not np.isfinite(f32_speed) or f32_speed <= 0:
        raise ValueError("Speed must be finite and positive in float32")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    return ids, _validate_synth_style(engine, voice, style, ids.size)


@native_call
def synthesize_tokens(
    self: Any,
    tokens: Sequence[int] | np.ndarray,
    *,
    voice: str | None = None,
    style: np.ndarray | None = None,
    speed: float = 1.0,
    seed: int = 1,
    use_graph: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the raw 24 kHz waveform and integer token durations. A zero seed disables source noise."""
    ids, style_arr = _validate_synth_inputs(self, tokens, voice, style, speed, seed)
    durations = np.empty(ids.size, dtype=np.int32)
    audio = _F32()
    length = ctypes.c_int32()
    status = self._lib.tf_kitten_tts_synthesize(
        self._handle,
        ids.ctypes.data_as(_I32),
        ids.size,
        style_arr.ctypes.data_as(_F32),
        speed,
        seed,
        use_graph,
        ctypes.byref(audio),
        ctypes.byref(length),
        durations.ctypes.data_as(_I32),
    )
    if status != 0:
        raise _error(self._lib)
    if length.value <= 0 or not audio:
        raise RuntimeError("KittenTTS native engine returned no waveform")
    return np.ctypeslib.as_array(audio, shape=(length.value,)).copy(), durations


@native_call
def generate_phonemes(
    self: Any,
    phonemes: str,
    *,
    voice: str | None = None,
    speed: float = 1.0,
    seed: int = 1,
) -> np.ndarray:
    audio, durations = self.synthesize_tokens(
        self.tokenize(phonemes), voice=voice, speed=speed, seed=seed
    )
    return _finish_chunk(audio, durations, keep_start=True)


def _phonemize(self: Any, text: str) -> Sequence[str]:
    if self._frontend is None:
        try:
            module = import_module("kittenml.kittentts2_tiny.frontend")
        except ImportError as exc:
            raise RuntimeError(
                "Text synthesis requires the KittenML frontend or a phonemizer callback"
            ) from exc
        if self.language == "en" and self._g2p_dir is None:
            self._g2p_dir = self._resolve_g2p_dir(self._model_id)
        scheme = "v" + str(2 if self.family == "mini" else 1)
        upstream = module.Frontend(
            scheme, self._vocab, os.fspath(self._g2p_dir or pathlib.Path("g2p"))
        )
        self._frontend = cast(
            Frontend, lambda phrase, language: upstream(phrase, language)[0]
        )
    return self._frontend(text, self.language)


@native_call
def generate(
    self: Any, text: str, *, voice: str | None = None, speed: float = 1.0, seed: int = 1
) -> np.ndarray:
    """Synthesize text using the KittenML phonemizer or the supplied callback."""
    if not text.strip():
        return np.empty(0, dtype=np.float32)
    pause = np.zeros(3600, dtype=np.float32)
    output = []
    for i, phonemes in enumerate(self._phonemize(text)):
        wave, durations = self.synthesize_tokens(
            self.tokenize(phonemes), voice=voice, speed=speed, seed=seed
        )
        if i:
            output.append(pause)
        output.append(_finish_chunk(wave, durations, keep_start=i == 0))
    return np.concatenate(output) if output else np.empty(0, dtype=np.float32)


METHODS: dict[str, Any] = {
    "voices": voices,
    "tokenize": tokenize,
    "_voice_style": _voice_style,
    "synthesize_tokens": synthesize_tokens,
    "generate_phonemes": generate_phonemes,
    "_phonemize": _phonemize,
    "generate": generate,
}


def make_kitten_from_checkpoint(
    pack_fn: Any, default_cache_dir_fn: Any
) -> Any:
    @classmethod
    def from_checkpoint(
        cls: type[Any],
        model: str | pathlib.Path,
        *,
        language: str = "en",
        output: str | pathlib.Path | None = None,
        lib_path: str | pathlib.Path | None = None,
        device: int = 0,
        frontend: Frontend | None = None,
        g2p_dir: str | pathlib.Path | None = None,
    ) -> Any:
        import hashlib

        if output is None:
            key = hashlib.sha256(f"{model}\n{language}".encode()).hexdigest()[:20]
            output = default_cache_dir_fn() / "kitten_tts" / "packed" / f"{key}.tfw"
        tfw = pack_fn(model, output, language=language)
        if g2p_dir is None and pathlib.Path(model).is_dir():
            g2p_dir = pathlib.Path(model) / "g2p"
        return cls(
            tfw, lib_path=lib_path, device=device, frontend=frontend, g2p_dir=g2p_dir
        )

    return from_checkpoint
