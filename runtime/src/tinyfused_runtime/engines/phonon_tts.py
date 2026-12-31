# SPDX-License-Identifier: MIT
"""Shared Phonon-31M-EN streaming 24 kHz TTS tokenizer and engine logic."""

from __future__ import annotations

import ctypes
import json
import math
import os
import pathlib
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    bind_signatures,
    decode_last_error,
    make_cached_loader,
    make_close,
    native_call,
)

PRECISIONS = {"fp16": 0, "bf12": 1, "q8": 2}
DEFAULT_MODEL_ID = "gradium/phonon-31m-en"
_METASPACE = "\u2581"

_F32P = ctypes.POINTER(ctypes.c_float)
_F64P = ctypes.POINTER(ctypes.c_double)
_I32P = ctypes.POINTER(ctypes.c_int32)

# Code points in Unicode ``[\p{Alphabetic}\p{N}]`` that ``str.isalnum`` rejects (Other_Alphabetic
# combining marks such as Indic vowel signs, circled letters, and letters newer than this Python's
# Unicode tables), as hex ranges.
_EXTRA_ALNUM = (
    "345 363-36F 558 58B-58C 5B0-5BD 5BF 5C1-5C2 5C4-5C5 5C7-5C9 610-61A 64B-657 659-65F 670 6D6-6DC "
    "6E1-6E4 6E7-6E8 6ED 711 730-73F 7A6-7B0 816-817 81B-823 825-827 829-82C 88F 897 8D4-8DF 8E3-8E9 "
    "8F0-903 93A-93B 93E-94C 94E-94F 955-957 962-963 981-983 9BE-9C4 9C7-9C8 9CB-9CC 9D7 9E2-9E3 A01-A03 "
    "A3E-A42 A47-A48 A4B-A4C A51 A70-A71 A75 A81-A83 ABE-AC5 AC7-AC9 ACB-ACC AE2-AE3 AFA-AFC B01-B03 "
    "B3E-B44 B47-B48 B4B-B4C B56-B57 B62-B63 B82 BBE-BC2 BC6-BC8 BCA-BCC BD7 C00-C04 C3E-C44 C46-C48 "
    "C4A-C4C C55-C56 C5C C62-C63 C81-C83 CBE-CC4 CC6-CC8 CCA-CCC CD5-CD6 CDC CE2-CE3 CF3 D00-D03 D3E-D44 "
    "D46-D48 D4A-D4C D57 D62-D63 D81-D83 DCF-DD4 DD6 DD8-DDF DF2-DF3 E31 E34-E3A E4D EB1 EB4-EB9 EBB-EBC "
    "ECD F71-F83 F8D-F97 F99-FBC 102B-1036 1038 103B-103E 1056-1059 105E-1060 1062-1064 1067-106D "
    "1071-1074 1082-108D 108F 109A-109D 1712-1713 1732-1733 1752-1753 1772-1773 17B6-17C8 1885-1886 18A9 "
    "1920-192B 1930-1938 1A17-1A1B 1A55-1A5E 1A61-1A74 1ABF-1AC0 1ACC-1ACE 1B00-1B04 1B35-1B43 1B80-1B82 "
    "1BA1-1BA9 1BAC-1BAD 1BE7-1BF1 1C24-1C36 1C89-1C8A 1DD3-1DF4 208F 209D-209F 24B6-24E9 2DE0-2DFF "
    "A674-A67B A69E-A69F A7CB-A7CF A7D2 A7D4 A7DA-A7DD A7E2 A7F1 A802 A80B A823-A827 A880-A881 A8B4-A8C3 "
    "A8C5 A8FF A926-A92A A947-A952 A980-A983 A9B4-A9BF A9E5 AA29-AA36 AA43 AA4C-AA4D AA7B-AA7D AAB0 "
    "AAB2-AAB4 AAB7-AAB8 AABE AAEB-AAEF AAF5 AB6C-AB6D ABE3-ABEA FB1E 10376-1037A 105C0-105F3 107BB-107BF "
    "10940-10959 10A01-10A03 10A05-10A06 10A0C-10A0F 10D24-10D27 10D40-10D65 10D69 10D6F-10D85 "
    "10EAB-10EAC 10EC2-10EC7 10ECB-10ECD 10ED9-10EEE 10EF3 10EF5 10EF7-10EF8 10EFA-10EFC 11000-11002 "
    "11038-11045 11073-11074 11080-11082 110B0-110B8 110C2 11100-11102 11127-11132 11145-11146 "
    "11180-11182 111B3-111BF 111CE-111CF 1122C-11234 11237 1123E 11241 112DF-112E8 11300-11303 "
    "1133E-11344 11347-11348 1134B-1134C 11357 11362-11363 11380-11389 1138B 1138E 11390-113B5 "
    "113B7-113C0 113C2 113C5 113C7-113CA 113CC-113CD 113D1 113D3 11435-11441 11443-11445 114B0-114C1 "
    "115AF-115B5 115B8-115BE 115DC-115DD 11630-1163E 11640 116AB-116B5 116D0-116E3 1171D-1172A "
    "1182C-11838 11930-11935 11937-11938 1193B-1193C 11940 11942 119D1-119D7 119DA-119DF 119E4 "
    "11A01-11A0A 11A35-11A39 11A3B-11A3E 11A51-11A5B 11A8A-11A97 11B0A 11B60-11B67 11BC0-11BE0 "
    "11BF0-11BF9 11C2F-11C36 11C38-11C3E 11C92-11CA7 11CA9-11CB6 11D31-11D36 11D3A 11D3C-11D3D "
    "11D3F-11D41 11D43 11D47 11D8A-11D8E 11D90-11D91 11D93-11D96 11DB0-11DDB 11DE0-11DE9 11DF0-11DF1 "
    "11EF3-11EF6 11F00-11F01 11F03 11F34-11F3A 11F3E-11F40 1246F 12475-1247F 12550-12686 13460-143FA "
    "16100-1612E 16130-16139 16D40-16D6C 16D70-16D79 16EA0-16EB8 16EBB-16ED3 16F4F 16F51-16F87 "
    "16F8F-16F92 16FF0-16FF6 187F8-187FF 18CD6-18CDA 18CFF 18D09-18D20 18D80-18DF2 18E00-19191 "
    "191A0-191D2 1B123-1B128 1B168 1BC9E 1CCF0-1CCF9 1D6A6 1DF1F-1DF24 1DF2B-1DF81 1DF90-1DF96 "
    "1DFCD-1E006 1E008-1E018 1E01B-1E021 1E023-1E024 1E026-1E02A 1E08F 1E5D0-1E5ED 1E5F0-1E5FA "
    "1E6C0-1E6DE 1E6E0-1E6F5 1E6FE-1E6FF 1E947 1F130-1F149 1F150-1F169 1F170-1F189 2B73A-2B73F 2B81E "
    "2CEA2-2CEAD 2EBF0-2EE5D 323B0-33479 3D000-3FC3F "
)


def _extra_alnum_class() -> str:
    parts: list[str] = []
    for item in "".join(_EXTRA_ALNUM).split():
        lo, _, hi = item.partition("-")
        parts.append(f"\\U{int(lo, 16):08x}" + (f"-\\U{int(hi, 16):08x}" if hi else ""))
    return "[" + "".join(parts) + "]"


_ONIG_CLASSES = (
    (r"[\p{Alphabetic}\p{N}]", r"(?:[^\W_]|" + _extra_alnum_class() + ")"),
    (r"\p{Cc}", r"\x00-\x1f\x7f-\x9f"),
)
_ONIG_HEX = re.compile(r"\\x\{([0-9A-Fa-f]{1,6})\}")


def onig_to_python(pattern: str) -> str:
    """Translate the Oniguruma regex subset of the normalizer to Python ``re`` syntax."""
    out = pattern
    for onig, py in _ONIG_CLASSES:
        out = out.replace(onig, py)
    out = _ONIG_HEX.sub(lambda m: f"\\U{int(m.group(1), 16):08x}", out)
    if "\\p{" in out or "\\P{" in out:
        raise ValueError(
            f"Unsupported Unicode property in normalizer pattern {pattern!r}"
        )
    re.compile(out)
    return out


def _strip_step(left: bool, right: bool) -> Callable[[str], str]:
    def strip(s: str) -> str:
        if left:
            s = s.lstrip()
        return s.rstrip() if right else s

    return strip


def _replace_step(pattern: dict[str, Any], content: str) -> Callable[[str], str]:
    if "String" in pattern:
        literal = str(pattern["String"])

        def replace_literal(s: str) -> str:
            return s.replace(literal, content)

        return replace_literal
    if "Regex" in pattern:
        rx = re.compile(onig_to_python(str(pattern["Regex"])))

        def replace_regex(s: str) -> str:
            return rx.sub(lambda _m: content, s)

        return replace_regex
    raise ValueError(f"Unsupported Replace pattern {pattern!r}")


def _prepend_step(prefix: str) -> Callable[[str], str]:
    def prepend(s: str) -> str:
        return prefix + s if s else s

    return prepend


def _compile_normalizer(spec: Any) -> list[Callable[[str], str]]:
    if spec is None:
        return []
    if not isinstance(spec, dict):
        raise ValueError("normalizer must be an object")
    kind = spec.get("type")
    if kind == "Sequence":
        steps: list[Callable[[str], str]] = []
        for sub in spec.get("normalizers", []):
            steps.extend(_compile_normalizer(sub))
        return steps
    if kind == "Replace":
        return [_replace_step(spec.get("pattern", {}), str(spec.get("content", "")))]
    if kind == "Strip":
        left = bool(spec.get("strip_left", True))
        return [_strip_step(left, bool(spec.get("strip_right", True)))]
    if kind == "Prepend":
        return [_prepend_step(str(spec.get("prepend", "")))]
    raise ValueError(f"Unsupported normalizer type {kind!r}")


@dataclass(frozen=True)
class _Node:
    score: float
    start: int
    token: int


class PhononTokenizer:
    """Unigram tokenizer with the packed normalizer, Metaspace pre-tokenizer and byte fallback."""

    def __init__(self, spec: dict[str, Any]) -> None:
        vocab = spec.get("vocab")
        if not isinstance(vocab, list) or not vocab:
            raise ValueError("tokenizer vocab missing")
        self.pieces: dict[str, int] = {}
        self.scores: list[float] = []
        for i, entry in enumerate(vocab):
            piece, score = str(entry[0]), float(entry[1])
            self.pieces.setdefault(piece, i)
            self.scores.append(score)
        self.unk_id = int(spec.get("unk_id", 0))
        self.byte_fallback = bool(spec.get("byte_fallback", False))
        self.unk_score = min(self.scores) - 10.0
        self.max_piece = max(len(p) for p in self.pieces)
        self._normalize = _compile_normalizer(spec.get("normalizer"))
        pre = spec.get("pre_tokenizer") or {}
        if (
            pre.get("type") not in (None, "Metaspace")
            or pre.get("replacement", _METASPACE) != _METASPACE
        ):
            raise ValueError(f"Unsupported pre_tokenizer {pre!r}")
        self._prepend = pre.get("prepend_scheme", "always") in ("always", "first")
        self._split = bool(pre.get("split", True))

    @classmethod
    def from_blob(cls, blob: bytes) -> PhononTokenizer:
        spec = json.loads(blob.decode("utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("tokenizer blob is not a JSON object")
        return cls(spec)

    def normalize(self, text: str) -> str:
        for step in self._normalize:
            text = step(text)
        return text

    def pre_tokenize(self, normalized: str) -> list[str]:
        s = normalized.replace(" ", _METASPACE)
        if self._prepend and s and not s.startswith(_METASPACE):
            s = _METASPACE + s
        if not self._split:
            return [s] if s else []
        words: list[str] = []
        start = 0
        for i in range(1, len(s)):
            if s[i] == _METASPACE:
                words.append(s[start:i])
                start = i
        if s:
            words.append(s[start:])
        return words

    def _relax_pos(
        self, word: str, i: int, here: _Node, best: list[_Node | None]
    ) -> None:
        single = False
        for j in range(i + 1, min(len(word), i + self.max_piece) + 1):
            tok = self.pieces.get(word[i:j])
            if tok is None:
                continue
            cand = here.score + self.scores[tok]
            node = best[j]
            if node is None or cand > node.score:
                best[j] = _Node(cand, i, tok)
            single = single or j == i + 1
        if not single:
            cand = here.score + self.unk_score
            node = best[i + 1]
            if node is None or cand > node.score:
                best[i + 1] = _Node(cand, i, self.unk_id)

    def _viterbi_forward(self, word: str) -> list[_Node | None]:
        best: list[_Node | None] = [None] * (len(word) + 1)
        best[0] = _Node(0.0, 0, -1)
        for i in range(len(word)):
            here = best[i]
            if here is not None:
                self._relax_pos(word, i, here, best)
        return best

    def _viterbi(self, word: str) -> list[str]:
        best = self._viterbi_forward(word)
        out: list[str] = []
        unk_run: list[str] = []
        end = len(word)
        while end > 0:
            node = best[end]
            if node is None:
                raise ValueError("tokenizer lattice is disconnected")
            piece = word[node.start : end]
            if node.token == self.unk_id:
                unk_run.append(piece)
            else:
                if unk_run:
                    out.append("".join(reversed(unk_run)))
                    unk_run = []
                out.append(piece)
            end = node.start
        if unk_run:
            out.append("".join(reversed(unk_run)))
        out.reverse()
        return out

    def _ids(self, piece: str) -> list[int]:
        tok = self.pieces.get(piece)
        if tok is not None:
            return [tok]
        if self.byte_fallback:
            ids = [self.pieces.get(f"<0x{b:02X}>") for b in piece.encode("utf-8")]
            if all(i is not None for i in ids):
                return [int(i) for i in ids if i is not None]
        return [self.unk_id]

    def encode(self, text: str) -> list[int]:
        """Token ids of ``text`` (no special tokens)."""
        ids: list[int] = []
        for word in self.pre_tokenize(self.normalize(text)):
            for piece in self._viterbi(word):
                ids.extend(self._ids(piece))
        return ids

    def num_words(self, text: str) -> int:
        """Word count of the normalized text (the reference counts words of the decoded prompt)."""
        return len(self.normalize(text).replace(_METASPACE, " ").split())


def configure_phonon_lib(
    lib: ctypes.CDLL,
    *,
    info_type: type[ctypes.Structure],
    has_device_id: bool,
    has_graphs: bool,
) -> None:
    create_args: list[Any] = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    if has_device_id:
        create_args.append(ctypes.c_int)
    signatures: dict[str, tuple[list[Any], Any]] = {
        "last_error": ([], ctypes.c_char_p),
        "create": (create_args, ctypes.c_void_p),
        "destroy": ([ctypes.c_void_p], None),
        "get_info": ([ctypes.c_void_p, ctypes.POINTER(info_type)], ctypes.c_int),
        "prefill": (
            [ctypes.c_void_p, _F32P, ctypes.c_int, _I32P, ctypes.c_int, _F32P, _F32P, _F64P],
            ctypes.c_int,
        ),
        "step": (
            [ctypes.c_void_p, _F32P, _F32P, _F32P, _F32P, _F32P, _F32P, _F64P],
            ctypes.c_int,
        ),
        "generate": (
            [
                ctypes.c_void_p,
                _F32P,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_int,
                _F32P,
                _F64P,
            ],
            ctypes.c_int,
        ),
        "mimi_reset": ([ctypes.c_void_p], ctypes.c_int),
        "mimi_decode": (
            [ctypes.c_void_p, _F32P, ctypes.c_int, _F32P, ctypes.c_int, _F64P],
            ctypes.c_int,
        ),
    }
    if has_graphs:
        signatures["set_graphs"] = ([ctypes.c_void_p, ctypes.c_int], ctypes.c_int)
    bind_signatures(lib, "tf_phonon", signatures)


load_phonon_lib = make_cached_loader("phonon_tts")


def last_error(lib: ctypes.CDLL) -> str:
    return decode_last_error(lib, "tf_phonon_last_error", "unknown native error")


def _f32(arr: np.ndarray | None) -> Any:
    return arr.ctypes.data_as(_F32P) if arr is not None else None


def read_tensor_bytes(tfw_path: pathlib.Path, offset: int, nbytes: int) -> bytes:
    with tfw_path.open("rb") as fh:
        fh.seek(offset)
        data = fh.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"{tfw_path}: truncated tensor at offset {offset}")
    return data


@dataclass
class StepResult:
    """One generated frame."""

    latent: np.ndarray  # [latent_dim] normalized latent
    eos_logit: float  # EOS logit of the hidden state that conditioned this frame
    audio: np.ndarray | None  # [frame_size] float32 samples when decoded
    hidden: np.ndarray | None  # [d_model] flow-LM hidden state when requested


def init_phonon_tokenizer(self: Any) -> None:
    self.config = dict(self._meta.get("config", {}))
    self.model_id = str(self._meta.get("model_id", self.tfw_path.stem))
    offsets = self._meta.get("offsets", {})
    tok_off = offsets.get("tokenizer.json")
    tok_n = int(self.config.get("tokenizer_nbytes", 0))
    if not isinstance(tok_off, int) or tok_n <= 0:
        raise ValueError(f"{self.tfw_path}: packed tokenizer missing")
    self.tokenizer = PhononTokenizer.from_blob(
        read_tensor_bytes(self.tfw_path, tok_off, tok_n)
    )


def init_phonon_info(self: Any, info: Any, precision: str) -> None:
    self.precision = precision
    self.d_model = int(info.d_model)
    self.vocab_size = int(info.vocab_size)
    self.latent_dim = int(info.latent_dim)
    self.voice_dim = int(info.voice_dim)
    self.default_voice_frames = int(info.default_voice_frames)
    self.frame_size = int(info.frame_size)
    self.sample_rate = int(info.sample_rate)
    self.max_ctx = int(info.max_ctx)
    self.max_chunk_frames = int(info.max_chunk_frames)
    self.bf12_matrices = int(info.bf12_matrices)
    self.eos_threshold = float(self.config.get("eos_threshold", info.eos_threshold))
    self.temperature = float(self.config.get("temperature", info.temperature))
    self.min_frames_before_eos = int(self.config.get("min_frames_before_eos", 0))
    self.last_ms = 0.0
    self._prompt_len = 0
    self._frames = 0
    self._decoder_calls = 0


phonon_close = make_close("tf_phonon_destroy")


def phonon_tokenize(self: Any, text: str) -> list[int]:
    return self.tokenizer.encode(text)


def phonon_frames_after_eos(self: Any, text: str) -> int:
    short = self.tokenizer.num_words(text) <= int(
        self.config.get("short_text_max_words", 4)
    )
    key = "frames_after_eos_short_text" if short else "frames_after_eos"
    return int(self.config.get(key, 3 if short else 1))


def phonon_max_frames(self: Any, n_text_tokens: int) -> int:
    """Reference frame budget: ceil((text tokens / 3 + 2) * frame_rate)."""
    frame_rate = self.sample_rate / self.frame_size
    return int(math.ceil((n_text_tokens / 3.0 + 2.0) * frame_rate))


def phonon_voice_array(self: Any, voice: np.ndarray | None) -> np.ndarray | None:
    if voice is None:
        return None
    arr = np.ascontiguousarray(voice, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != self.voice_dim or arr.shape[0] <= 0:
        raise ValueError(f"voice must be [frames, {self.voice_dim}], got {arr.shape}")
    return arr


@native_call
def phonon_prefill(
    self: Any, text_ids: Sequence[int], voice: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Start an utterance: prompt ``[voice, text_ids, BOS]``. Returns (hidden, EOS logit)."""
    ids = np.ascontiguousarray(np.asarray(text_ids, dtype=np.int64).reshape(-1))
    if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.vocab_size):
        raise ValueError(f"token id out of range [0, {self.vocab_size})")
    ids = ids.astype(np.int32)
    varr = self._voice_array(voice)
    n_voice = self.default_voice_frames if varr is None else int(varr.shape[0])
    hidden = np.zeros(self.d_model, dtype=np.float32)
    eos = np.zeros(1, dtype=np.float32)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_phonon_prefill(
        self._handle,
        _f32(varr),
        n_voice,
        ids.ctypes.data_as(_I32P),
        int(ids.size),
        _f32(hidden),
        _f32(eos),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"tf_phonon_prefill failed: {last_error(self._lib)}")
    self.last_ms = float(ms.value)
    self._prompt_len = n_voice + int(ids.size) + 1
    self._frames = 0
    self._decoder_calls += 1
    return hidden, float(eos[0])


@native_call
def phonon_step(
    self: Any,
    z: np.ndarray,
    *,
    decode_audio: bool = True,
    force_latent: np.ndarray | None = None,
    return_hidden: bool = False,
) -> StepResult:
    """Generate one frame from noise ``z`` ([latent_dim], already scaled by sqrt(temperature))."""
    zz = np.ascontiguousarray(z, dtype=np.float32).reshape(-1)
    if zz.size != self.latent_dim:
        raise ValueError(f"z must have {self.latent_dim} values, got {zz.size}")
    force = None
    if force_latent is not None:
        force = np.ascontiguousarray(force_latent, dtype=np.float32).reshape(-1)
        if force.size != self.latent_dim:
            raise ValueError(f"force_latent must have {self.latent_dim} values")
    latent = np.zeros(self.latent_dim, dtype=np.float32)
    eos = np.zeros(1, dtype=np.float32)
    audio = np.zeros(self.frame_size, dtype=np.float32) if decode_audio else None
    hidden = np.zeros(self.d_model, dtype=np.float32) if return_hidden else None
    ms = ctypes.c_double(0.0)
    self._decoder_calls += 1
    rc = self._lib.tf_phonon_step(
        self._handle,
        _f32(zz),
        _f32(force),
        _f32(latent),
        _f32(eos),
        _f32(audio),
        _f32(hidden),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"tf_phonon_step failed: {last_error(self._lib)}")
    self.last_ms = float(ms.value)
    self._frames += 1
    return StepResult(
        latent=latent, eos_logit=float(eos[0]), audio=audio, hidden=hidden
    )


@native_call
def phonon_generate_latents(
    self: Any, noise: np.ndarray, frames_after_eos: int
) -> np.ndarray:
    """Latents ``[frames, latent_dim]`` for noise as in ``step``, up to the tail after EOS."""
    z = np.ascontiguousarray(noise, dtype=np.float32)
    if z.ndim != 2 or z.shape[1] != self.latent_dim or z.shape[0] == 0:
        raise ValueError(f"noise must be [frames, {self.latent_dim}], got {z.shape}")
    latents = np.zeros_like(z)
    ms = ctypes.c_double(0.0)
    self._decoder_calls += 1
    frames = self._lib.tf_phonon_generate(
        self._handle,
        _f32(z),
        int(z.shape[0]),
        int(self.min_frames_before_eos),
        float(self.eos_threshold),
        int(frames_after_eos),
        _f32(latents),
        ctypes.byref(ms),
    )
    if frames < 0:
        raise RuntimeError(f"tf_phonon_generate failed: {last_error(self._lib)}")
    self.last_ms = float(ms.value)
    self._frames += frames
    return latents[:frames]


@native_call
def phonon_reset_decoder(self: Any) -> None:
    self._decoder_calls += 1
    if self._lib.tf_phonon_mimi_reset(self._handle) != 0:
        raise RuntimeError(f"tf_phonon_mimi_reset failed: {last_error(self._lib)}")


@native_call
def phonon_decode_latents(
    self: Any, latents: np.ndarray, frames_per_cb: int = 16
) -> np.ndarray:
    """Stream normalized latents ``[frames, latent_dim]`` through the Mimi decoder (stateful)."""
    lat = np.ascontiguousarray(latents, dtype=np.float32)
    if lat.ndim != 2 or lat.shape[1] != self.latent_dim or lat.shape[0] == 0:
        raise ValueError(
            f"latents must be [frames, {self.latent_dim}], got {lat.shape}"
        )
    out = np.zeros(lat.shape[0] * self.frame_size, dtype=np.float32)
    ms = ctypes.c_double(0.0)
    self._decoder_calls += 1
    rc = self._lib.tf_phonon_mimi_decode(
        self._handle,
        _f32(lat),
        int(lat.shape[0]),
        _f32(out),
        int(frames_per_cb),
        ctypes.byref(ms),
    )
    if rc != 0:
        raise RuntimeError(f"tf_phonon_mimi_decode failed: {last_error(self._lib)}")
    self.last_ms = float(ms.value)
    return out


def _stream_step(engine: Any, z: np.ndarray, own: int) -> tuple[StepResult, int]:
    with engine._call_lock:
        if engine._decoder_calls != own:
            raise RuntimeError(
                "another call used the decoder of this engine and ended this stream; "
                "use one engine for each stream that runs at the same time"
            )
        result = engine.step(z)
        return result, engine._decoder_calls


def phonon_stream(
    self: Any,
    text: str,
    *,
    voice: np.ndarray | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    max_frames: int | None = None,
    noise: np.ndarray | None = None,
) -> Iterator[np.ndarray]:
    """Yield 80 ms float32 audio frames as they are generated."""
    with self._call_lock:
        zs, tail = self._start(text, voice, seed, temperature, max_frames, noise)
        own = self._decoder_calls
    remaining = -1
    for k, z in enumerate(zs):
        result, own = _stream_step(self, z, own)
        eos_hit = k >= self.min_frames_before_eos and result.eos_logit > self.eos_threshold
        if remaining < 0 and eos_hit:
            remaining = tail
        if result.audio is not None:
            yield result.audio
        if remaining == 0:
            return
        if remaining > 0:
            remaining -= 1


def phonon_start(
    self: Any,
    text: str,
    voice: np.ndarray | None,
    seed: int | None,
    temperature: float | None,
    max_frames: int | None,
    noise: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    """Prefill the prompt. Returns the noise of every frame allowed and the frames after EOS."""
    ids = self.tokenize(text)
    if not ids:
        raise ValueError("text is empty after normalization")
    budget = self.max_frames(len(ids)) if max_frames is None else int(max_frames)
    n_voice = (
        self.default_voice_frames
        if voice is None
        else int(np.asarray(voice).shape[0])
    )
    budget = max(0, min(budget, self.max_ctx - (n_voice + len(ids) + 1)))
    if noise is None:
        std = math.sqrt(self.temperature if temperature is None else float(temperature))
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((budget, self.latent_dim)) * std
    self.prefill(ids, voice)
    return np.asarray(noise, dtype=np.float32)[:budget], self.frames_after_eos(text)


def phonon_synthesize(
    self: Any,
    text: str,
    *,
    voice: np.ndarray | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    max_frames: int | None = None,
    noise: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize ``text`` to float32 24 kHz mono audio, the same samples as ``stream``."""
    with self._call_lock:
        zs, tail = self._start(text, voice, seed, temperature, max_frames, noise)
        if len(zs) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.decode_latents(self.generate_latents(zs, tail))


def pack_phonon_pretrained(
    pack_module: str,
    model_id_or_dir: str | pathlib.Path,
    cache_dir: str | pathlib.Path | None,
    default_cache_dir_fn: Any,
    force_pack: bool,
) -> pathlib.Path:
    import importlib

    pack_fn = importlib.import_module(pack_module).pack_phonon_tts_weights
    slug = str(model_id_or_dir).strip("/").replace("/", "__")
    cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn("phonon_tts")
    return pathlib.Path(pack_fn(model_id_or_dir, cdir / f"{slug}.tfw", force=force_pack))
