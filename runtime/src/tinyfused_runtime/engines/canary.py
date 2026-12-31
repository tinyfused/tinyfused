# SPDX-License-Identifier: MIT
"""Shared NVIDIA Canary 1B engine helpers and ctypes bindings for CUDA and Metal."""

from __future__ import annotations

import ctypes
import json
import math
import os
import pathlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

DEC_QUANTS: dict[str, int] = {"fp16": 0, "q8": 1, "bf12": 2}
# Transformers' early_stopping as the native decoder numbers it.
EARLY_STOPPING: dict[bool | str, int] = {False: 0, True: 1, "never": 2}
MAX_BEAMS = 8
CONFIG_FIELDS: tuple[str, ...] = (
    "n_mels",
    "enc_layers",
    "enc_d_model",
    "enc_heads",
    "enc_head_dim",
    "enc_ffn",
    "dec_layers",
    "dec_d_model",
    "dec_heads",
    "dec_head_dim",
    "dec_ffn",
    "vocab_size",
    "max_pos",
    "has_enc_proj",
    "has_dec_q8",
    "bf12_ready",
)
DEFAULT_MAX_NEW_TOKENS = 256
_FEATURE_BINS = 128
_MAX_FEATURE_FRAMES = 4096
_PROMPT_HEAD = ("<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>")
_PROMPT_TAIL = ("<|noitn|>", "<|notimestamp|>", "<|nodiarize|>")

_F32P = ctypes.POINTER(ctypes.c_float)
_F64P = ctypes.POINTER(ctypes.c_double)
_I32P = ctypes.POINTER(ctypes.c_int)

_VP, _CP, _CI = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int

_COMMON_SIGNATURES = {
    "last_error": ([], _CP),
    "destroy": ([_VP], None),
    "device_name": ([_VP], _CP),
    "get_config": ([_VP, _I32P, _CI], _CI),
    "encode_audio": ([_VP, _F32P, _CI, _CI, _CI, _F32P, _I32P, _F32P, _F64P], _CI),
    "decode": (
        [
            _VP, _I32P, _CI, _CI, ctypes.c_float, _CI, _CI, _CI, _CI, _CI, _CI, _CI,
            _I32P, _CI, _F32P, _F32P, _F64P, _CI,
        ],
        _CI,
    ),
}

_CUDA_EXTRA = {
    "create": ([_CP, _CP, _CP], _VP),
    "audit_kernels": ([_VP, _CP, _CI], _CI),
    "bf12_stats": ([_VP, _I32P, _I32P, ctypes.POINTER(ctypes.c_longlong)], _CI),
}

_METAL_EXTRA = {
    "create": ([_CP, _CP, _CP, _CP], _VP),
}


def configure_canary_lib(lib: ctypes.CDLL, *, cuda: bool) -> None:
    """Bind ``tf_cn_*`` ctypes signatures on ``lib``."""
    sigs = {**_COMMON_SIGNATURES, **(_CUDA_EXTRA if cuda else _METAL_EXTRA)}
    bind_signatures(lib, "tf_cn", sigs)
    # Standalone libraries built before this optional ABI still support PCM.
    features = getattr(lib, "tf_cn_encode_features", None)
    if features is not None:
        features.argtypes = [_VP, _F32P, _CI, _CI, _CI, _F64P]
        features.restype = _CI


def last_canary_error(lib: ctypes.CDLL) -> str:
    return decode_last_error(lib, "tf_cn_last_error", "unknown native error")


def lang_code(lang: str, languages: Mapping[str, str]) -> str:
    code = lang.strip().lower()
    if code in languages:
        return code
    for iso, name in languages.items():
        if name.lower() == code:
            return iso
    raise ValueError(f"Unsupported Canary language {lang!r}")


def build_prompt_for(
    languages: Mapping[str, str],
    special_tokens: Mapping[str, int],
    source_lang: str,
    target_lang: str | None = None,
    punctuation: bool = True,
) -> list[int]:
    src = lang_code(source_lang, languages)
    tgt = lang_code(target_lang, languages) if target_lang is not None else src
    pieces = (
        *_PROMPT_HEAD,
        f"<|{src}|>",
        f"<|{tgt}|>",
        "<|pnc|>" if punctuation else "<|nopnc|>",
        *_PROMPT_TAIL,
    )
    missing = [p for p in pieces if p not in special_tokens]
    if missing:
        raise ValueError(f"Packed vocabulary lacks Canary prompt tokens {missing}")
    return [int(special_tokens[p]) for p in pieces]


def detokenize(
    vocabulary: Sequence[str], special_ids: frozenset[int], tokens: Sequence[int]
) -> str:
    """SentencePiece ``Metaspace`` decode: drop specials, join pieces, ``▁`` -> space."""
    pieces = [
        vocabulary[t]
        for t in tokens
        if t not in special_ids and 0 <= t < len(vocabulary)
    ]
    return "".join(pieces).replace("▁", " ").strip()


def encoder_frames(n_samples: int, hop_length: int) -> tuple[int, int]:
    """Return ``(mel_frames, encoder_frames)`` for ``n_samples`` (three stride-2 convs)."""
    t_mel = n_samples // hop_length
    t_enc = t_mel
    for _ in range(3):
        t_enc = (t_enc - 1) // 2 + 1
    return t_mel, t_enc


def _validate_feature_shape(features: np.ndarray, *, cuda: bool) -> None:
    if features.ndim != 2 or features.shape[1] != _FEATURE_BINS:
        msg = (
            "expected features of shape [frames, 128]"
            if cuda
            else "features must have shape [T, 128] with 1 <= T <= 4096"
        )
        raise ValueError(msg)
    if not 1 <= features.shape[0] <= _MAX_FEATURE_FRAMES:
        msg = (
            f"expected 1 to {_MAX_FEATURE_FRAMES} feature frames"
            if cuda
            else "features must have shape [T, 128] with 1 <= T <= 4096"
        )
        raise ValueError(msg)


def feature_matrix(
    features: Any, *, cuda: bool
) -> np.ndarray[Any, np.dtype[np.float32]]:
    if not isinstance(features, np.ndarray) or features.dtype != np.float32:
        raise ValueError("features must be a float32 NumPy array")
    _validate_feature_shape(features, cuda=cuda)
    if not np.isfinite(features).all():
        raise ValueError("features must be finite")
    return (
        np.ascontiguousarray(features)
        if cuda
        else np.require(features, requirements=["C", "A", "E"])
    )


@dataclass(frozen=True)
class Encoded:
    """Result of ``encode``; ``mel``/``enc`` only when requested."""

    frames: int
    ms: float
    mel: Any = None
    enc: Any = None


@dataclass(frozen=True)
class Decoded:
    """Result of ``decode``: generated ids without the prompt."""

    tokens: list[int]
    score: float
    ms: float
    first_logits: Any = None


@dataclass(frozen=True)
class CanaryResult:
    """Text plus the token ids and timings behind it."""

    text: str
    tokens: list[int]
    enc_ms: float
    dec_ms: float


def validate_canary_options(
    dec_quant: str, profile: str, profiles: Mapping[str, Any]
) -> None:
    if dec_quant not in DEC_QUANTS:
        raise ValueError(f"dec_quant must be one of {sorted(DEC_QUANTS)}")
    if profile not in profiles:
        raise ValueError(f"profile must be one of {sorted(profiles)}")


def load_canary_sidecar(engine: Any, sidecar_path: pathlib.Path) -> None:
    meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    engine.special_tokens = {
        str(k): int(v) for k, v in meta.get("special_tokens", {}).items()
    }
    engine.vocabulary = [str(p) for p in meta.get("vocabulary", [])]
    engine._special_ids = frozenset(engine.special_tokens.values())
    engine.hop_length = int(meta["config"].get("hop_length", 160))


def finish_canary_init(engine: Any) -> None:
    if not engine._handle:
        raise RuntimeError(f"tf_cn_create failed: {last_canary_error(engine._lib)}")
    engine.device_name = (engine._lib.tf_cn_device_name(engine._handle) or b"").decode(
        "utf-8"
    )
    cfg = (ctypes.c_int * len(CONFIG_FIELDS))()
    if engine._lib.tf_cn_get_config(engine._handle, cfg, len(CONFIG_FIELDS)) != len(
        CONFIG_FIELDS
    ):
        engine.close()
        raise RuntimeError("tf_cn_get_config failed")
    engine.config = dict(zip(CONFIG_FIELDS, (int(v) for v in cfg)))


@native_call
def canary_encode(
    self: Any,
    audio: Any,
    *,
    xkv_q8: bool = False,
    want_mel: bool = False,
    want_enc: bool = False,
) -> Encoded:
    """Run the frontend + encoder on 16 kHz mono ``audio`` and cache cross-attention K/V."""
    self._encoded = False
    a = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    t_mel, t_enc = encoder_frames(int(a.shape[0]), self.hop_length)
    mel = np.empty((t_mel, self.config["n_mels"]), np.float32) if want_mel else None
    enc = (
        np.empty((t_enc, self.config["enc_d_model"]), np.float32) if want_enc else None
    )
    out_t_mel, ms = ctypes.c_int(0), ctypes.c_double(0.0)
    n = self._lib.tf_cn_encode_audio(
        self._handle,
        a.ctypes.data_as(_F32P),
        int(a.shape[0]),
        int(getattr(self, "layers_per_commit", 0)),
        int(xkv_q8),
        mel.ctypes.data_as(_F32P) if mel is not None else None,
        ctypes.byref(out_t_mel),
        enc.ctypes.data_as(_F32P) if enc is not None else None,
        ctypes.byref(ms),
    )
    if n < 0:
        raise RuntimeError(f"tf_cn_encode_audio failed: {last_canary_error(self._lib)}")
    if n != t_enc or out_t_mel.value != t_mel:
        raise RuntimeError(f"encoder frame count mismatch: native {n}, expected {t_enc}")
    self._encoded = True
    return Encoded(frames=n, ms=ms.value, mel=mel, enc=enc)


def _supports_features(self: Any) -> bool:
    return self.config["n_mels"] == _FEATURE_BINS and hasattr(
        self._lib, "tf_cn_encode_features"
    )


def _validate_decode_args(
    engine: Any,
    prompt_len: int,
    beam_size: int,
    max_new_tokens: int,
    length_penalty: float,
    early_stopping: bool | str,
) -> None:
    if not engine._encoded:
        raise RuntimeError("decode called before encode_audio or encode_features")
    if not 1 <= beam_size <= MAX_BEAMS:
        raise ValueError(f"beam_size must be 1 to {MAX_BEAMS}")
    if early_stopping not in EARLY_STOPPING:
        raise ValueError("early_stopping must be False, True or 'never'")
    if not math.isfinite(length_penalty):
        raise ValueError("length_penalty must be finite")
    if beam_size > 1 and not -1 <= length_penalty <= 4:
        raise ValueError("length_penalty of a beam search must be -1 to 4")
    room = engine.config["max_pos"] - prompt_len - 1
    if early_stopping == "never" and max_new_tokens > room:
        # The rule depends on the full limit, which the decoder does not reach.
        raise ValueError("early_stopping='never' needs a native token limit")


@native_call
def canary_decode(
    self: Any,
    prompt: Sequence[int],
    *,
    beam_size: int = 1,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    length_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    xkv_q8: bool = False,
    dec_quant: str | None = None,
    want_first_logits: bool = False,
    early_stopping: bool | str = True,
) -> Decoded:
    """Return new ids only if the most recent audio or feature encode succeeded."""
    p = np.ascontiguousarray(np.asarray(prompt, dtype=np.int32).reshape(-1))
    plen = int(p.shape[0])
    _validate_decode_args(
        self, plen, beam_size, max_new_tokens, length_penalty, early_stopping
    )
    qmode = DEC_QUANTS[dec_quant or self.dec_quant]
    cap = int(max_new_tokens) + plen + 1
    out = np.zeros(cap, np.int32)
    logits = (
        np.empty(self.config["vocab_size"], np.float32) if want_first_logits else None
    )
    score, ms = ctypes.c_float(0.0), ctypes.c_double(0.0)
    n = self._lib.tf_cn_decode(
        self._handle,
        p.ctypes.data_as(_I32P),
        plen,
        int(beam_size),
        float(length_penalty),
        int(max_new_tokens),
        -1,
        int(no_repeat_ngram),
        qmode,
        qmode,
        int(xkv_q8),
        self.steps_per_batch,
        out.ctypes.data_as(_I32P),
        cap,
        ctypes.byref(score),
        logits.ctypes.data_as(_F32P) if logits is not None else None,
        ctypes.byref(ms),
        EARLY_STOPPING[early_stopping],
    )
    if n < 0:
        raise RuntimeError(f"tf_cn_decode failed: {last_canary_error(self._lib)}")
    # The native hypothesis carries the prompt, then the new ids (EOS included, as HF).
    if n < plen or not np.array_equal(out[:plen], p):
        raise RuntimeError(
            "tf_cn_decode returned a hypothesis that does not start with the prompt"
        )
    return Decoded(
        tokens=[int(t) for t in out[plen:n]],
        score=score.value,
        ms=ms.value,
        first_logits=logits,
    )


def make_canary_methods(
    *,
    cuda: bool,
    languages: Mapping[str, str],
    pack_weights_fn: Callable[..., pathlib.Path],
    default_cache_dir_fn: Callable[[], pathlib.Path],
) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        source: str | os.PathLike[str],
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        enc_quant: str = "fp16",
        dec_quant: str = "bf12",
        profile: str = "interactive",
    ) -> Any:
        """Pack ``source`` (HF directory, ``.safetensors`` or ``.nemo``) once, then load it."""
        src = pathlib.Path(source).expanduser().resolve()
        base = (
            pathlib.Path(cache_dir)
            if cache_dir is not None
            else default_cache_dir_fn() / "canary"
        )
        tfw = pack_weights_fn(
            src, base / f"canary_{src.stem}_{enc_quant}.tfw", enc_quant=enc_quant
        )
        return cls(tfw, dec_quant=dec_quant, profile=profile)

    @native_call
    def encode_features(self: Any, features: Any) -> Encoded:
        self._encoded = False
        if not self.supports_features:
            raise RuntimeError(
                "tf_cn_encode_features requires a compatible library and 128 mel bins"
            )
        matrix = feature_matrix(features, cuda=cuda)
        rows, bins = matrix.shape
        ms = ctypes.c_double()
        n = self._lib.tf_cn_encode_features(
            self._handle,
            matrix.ctypes.data_as(_F32P),
            rows,
            bins,
            int(getattr(self, "layers_per_commit", 0)),
            ctypes.byref(ms),
        )
        if n < 0:
            raise RuntimeError(
                f"tf_cn_encode_features failed: {last_canary_error(self._lib)}"
            )
        expected = (rows + 7) // 8
        if n != expected:
            raise RuntimeError(
                f"encoder frame count mismatch: native {n}, expected {expected}"
            )
        self._encoded = True
        return Encoded(frames=n, ms=ms.value)

    def transcribe(
        self: Any,
        audio: Any,
        *,
        source_lang: str = "en",
        target_lang: str | None = None,
        punctuation: bool = True,
        beam_size: int = 1,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        xkv_q8: bool = False,
    ) -> CanaryResult:
        """Transcribe (``target_lang`` unset or equal) or translate 16 kHz mono audio."""
        prompt = build_prompt_for(
            languages, self.special_tokens, source_lang, target_lang, punctuation
        )
        with self._call_lock:
            enc = self.encode(audio, xkv_q8=xkv_q8)
            dec = self.decode(
                prompt,
                beam_size=beam_size,
                max_new_tokens=max_new_tokens,
                xkv_q8=xkv_q8,
            )
        text = detokenize(self.vocabulary, self._special_ids, dec.tokens)
        return CanaryResult(text=text, tokens=dec.tokens, enc_ms=enc.ms, dec_ms=dec.ms)

    return {
        "from_pretrained": from_pretrained,
        "encode": canary_encode,
        "supports_features": property(_supports_features),
        "encode_features": encode_features,
        "decode": canary_decode,
        "transcribe": transcribe,
    }
