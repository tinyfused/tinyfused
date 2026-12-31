# SPDX-License-Identifier: MIT
"""Shared CLAP audio/text feature extraction, ctypes bindings, and engine base."""

from __future__ import annotations

import ctypes as C
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines._ctypes_wrapper import native_call

SAMPLE_RATE = 48000
FRAMES = 1001
EMBEDDING_DIM = 512
_BATCH_CHUNK = 32
_MOST_KEPT = 3 << 20
_MAX_SAMPLES = 480000
_WINDOW = np.hanning(1025)[:-1]


def _mel_filterbank() -> Any:
    endpoints = 2595.0 * np.log10(1.0 + np.asarray([50.0, 14000.0]) / 700.0)
    edges = 700.0 * (10.0 ** (np.linspace(*endpoints, 66) / 2595.0) - 1.0)
    delta = edges[None, :] - np.linspace(0.0, 24000.0, 513)[:, None]
    span = np.diff(edges)
    return np.maximum(
        0.0, np.minimum(-delta[:, :-2] / span[:-1], delta[:, 2:] / span[1:])
    )


_MEL = _mel_filterbank()


def _log_mel(wave: Any) -> Any:
    padded = np.pad(wave, 512, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::480]
    spectrum = np.fft.rfft(frames * _WINDOW).astype(np.complex64)
    power = np.abs(spectrum, dtype=np.float64) ** 2
    return (10.0 * np.log10(np.maximum(1e-10, power @ _MEL))).astype(np.float32)


def _crop_long_mel(mel: Any, rng: Any) -> Any:
    out = np.empty((4, FRAMES, 64), np.float32)
    x = (np.arange(FRAMES, dtype=np.float32) + 0.5) * np.float32(mel.shape[0] / FRAMES) - 0.5
    lo = x.astype(np.intp)
    hi = np.minimum(lo + 1, mel.shape[0] - 1)
    alpha = (x - lo.astype(np.float32))[:, None]
    out[0] = mel[lo] * (1.0 - alpha) + mel[hi] * alpha
    windows = np.array_split(np.arange(mel.shape[0] - FRAMES + 1), 3)
    for crop, choices in enumerate(windows, 1):
        start = int(rng.choice(choices if choices.size else [0]))
        out[crop] = mel[start : start + FRAMES]
    return out


def audio_features(
    waveforms: Any, *, sampling_rate: int = SAMPLE_RATE, rng: Any = None
) -> tuple[Any, Any]:
    """Convert 48 kHz mono PCM to `[batch, 4, 1001, 64]` and fusion flags.

    Use a NumPy RandomState or Generator for reproducible long-clip crops.
    The returned flag is false for short clips, including all-short batches.
    """
    if sampling_rate != SAMPLE_RATE:
        raise ValueError(f"CLAP requires {SAMPLE_RATE} Hz mono PCM")
    if len(waveforms) == 0:
        raise ValueError("At least one waveform is required")
    if np.ndim(waveforms[0]) == 0:
        waveforms = [waveforms]
    rng = np.random.default_rng() if rng is None else rng
    features = np.empty((len(waveforms), 4, FRAMES, 64), np.float32)
    flags = np.zeros((len(waveforms), 1), dtype=np.bool_)
    for i, samples in enumerate(waveforms):
        wave = np.asarray(samples, dtype=np.float64)
        if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
            raise ValueError("Expected finite nonempty mono waveforms")
        if wave.size < _MAX_SAMPLES:
            wave = np.tile(wave, _MAX_SAMPLES // wave.size)
            wave = np.pad(wave, (0, _MAX_SAMPLES - wave.size))
        mel = _log_mel(wave)
        if mel.shape[0] == FRAMES:
            features[i] = mel
            continue
        flags[i, 0] = True
        features[i] = _crop_long_mel(mel, rng)
    return features, flags


def bind_clap_lib(lib: C.CDLL, *, cuda: bool) -> C.CDLL:
    """Bind ``tf_clap_*`` ctypes signatures for CUDA or Metal."""
    h = C.c_void_p
    lib.tf_clap_create.argtypes = [C.c_char_p, C.c_char_p, C.c_int]
    lib.tf_clap_create.restype = h
    lib.tf_clap_destroy.argtypes = [h]
    lib.tf_clap_destroy.restype = None
    lib.tf_clap_last_error.argtypes = []
    lib.tf_clap_last_error.restype = C.c_char_p
    lib.tf_clap_audio.argtypes = [h, h, h, C.c_int, C.c_int, h]
    lib.tf_clap_audio.restype = C.c_int
    lib.tf_clap_text.argtypes = [h, h, C.c_int, C.c_int, C.c_int, h]
    lib.tf_clap_text.restype = C.c_int
    if cuda:
        if hasattr(lib, "tf_clap_audio_pcm"):
            lib.tf_clap_audio_pcm.argtypes = [h, h, h, C.c_int, C.c_int, C.c_int, h]
            lib.tf_clap_audio_pcm.restype = C.c_int
        if hasattr(lib, "tf_clap_audio_device"):
            lib.tf_clap_audio_device.argtypes = [
                h, h, C.c_int, C.c_int, h, C.c_int,
                C.c_int, C.c_int, C.c_int, h, C.c_int, h, C.c_int, h,
            ]
            lib.tf_clap_audio_device.restype = C.c_int
        if hasattr(lib, "tf_clap_text_device"):
            lib.tf_clap_text_device.argtypes = [
                h, h, C.c_int, h, C.c_int,
                C.c_int, C.c_int, C.c_int, h, C.c_int, h, C.c_int, h,
            ]
            lib.tf_clap_text_device.restype = C.c_int
    else:
        if hasattr(lib, "tf_clap_audio_hidden"):
            lib.tf_clap_audio_hidden.argtypes = [h, h, h, C.c_int, C.c_int, h, h]
            lib.tf_clap_audio_hidden.restype = C.c_int
        if hasattr(lib, "tf_clap_text_hidden"):
            lib.tf_clap_text_hidden.argtypes = [h, h, C.c_int, C.c_int, C.c_int, h, h]
            lib.tf_clap_text_hidden.restype = C.c_int
    return lib


def int_elem_bytes(torch: Any, tensor: Any | None) -> tuple[Any | None, int]:
    if tensor is None:
        return None, 0
    t = tensor.contiguous()
    if t.dtype == torch.bool or t.dtype == torch.uint8:
        return t, 1
    if t.dtype == torch.int32:
        return t, 4
    if t.dtype == torch.int64:
        return t, 8
    return t.to(dtype=torch.int32).contiguous(), 4


def batch_parts(rows: int) -> list[slice]:
    """The rows of a batch in the numbers that the engine takes at once."""
    return [slice(first, first + _BATCH_CHUNK) for first in range(0, rows, _BATCH_CHUNK)]


def join_batch_answers(torch: Any, answers: list[Any]) -> Any:
    """The answers to the parts of a batch, each a tensor or a pair of them, as one."""
    if isinstance(answers[0], tuple):
        return tuple(torch.cat(tensors) for tensors in zip(*answers, strict=True))
    return torch.cat(answers)


def prepare_audio_device_inputs(
    torch: Any,
    input_features: Any,
    is_longer: Any | None,
) -> tuple[Any, Any | None, int, int, int]:
    mel = input_features if input_features.is_contiguous() else input_features.contiguous()
    if mel.ndim != 4 or mel.shape[1] not in (1, 4) or mel.shape[2:] != (FRAMES, 64):
        raise ValueError(f"Expected [B, 4|1, 1001, 64] mel tensor, got {tuple(mel.shape)}")
    batch, mel_crops = int(mel.shape[0]), int(mel.shape[1])
    if batch < 1:
        raise ValueError(f"CLAP device batch must be positive, got {batch}")
    if mel.dtype not in (torch.float16, torch.float32):
        mel = mel.float()
    flags_t, flags_eb = int_elem_bytes(torch, is_longer)
    if flags_t is not None and flags_t.numel() != batch:
        raise ValueError(f"Expected {batch} fusion flags, got {flags_t.numel()}")
    return mel, flags_t, flags_eb, batch, mel_crops


def resolve_audio_fusion(mel_crops: int, flags_t: Any | None, fusion: bool | None) -> bool:
    if fusion is None:
        use_fusion = mel_crops == 4 and flags_t is not None and bool(flags_t.any().item())
    else:
        use_fusion = bool(fusion)
    if use_fusion and mel_crops != 4:
        raise ValueError("CLAP fusion requires 4 mel crops")
    return use_fusion


def prepare_text_device_inputs(
    torch: Any,
    input_ids: Any,
    attention_mask: Any | None,
) -> tuple[Any, Any | None, int, int, int]:
    ids = input_ids if input_ids.is_contiguous() else input_ids.contiguous()
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids, got {tuple(ids.shape)}")
    batch, seq = int(ids.shape[0]), int(ids.shape[1])
    if batch < 1 or seq < 1 or seq > 512:
        raise ValueError(f"Invalid CLAP text shape ({batch}, {seq})")
    if ids.dtype not in (torch.int32, torch.int64):
        ids = ids.to(dtype=torch.int64).contiguous()
    mask_t, mask_eb = int_elem_bytes(torch, attention_mask)
    if mask_t is not None and tuple(mask_t.shape) != (batch, seq):
        raise ValueError(f"attention_mask shape {tuple(mask_t.shape)} != {(batch, seq)}")
    return ids, mask_t, mask_eb, batch, seq


def validate_roberta_tokens(input_ids: Any, attention_mask: Any) -> tuple[np.ndarray, int]:
    ids = np.asarray(input_ids)
    if ids.ndim == 1:
        ids = ids[None, :]
    if (
        ids.ndim != 2
        or ids.shape[0] == 0
        or not 1 <= ids.shape[1] <= 512
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= 50265)
    ):
        raise ValueError("Expected valid RoBERTa token IDs of shape [batch, 1..512]")
    mask = ids != 1 if attention_mask is None else np.asarray(attention_mask)
    if mask.ndim == 1 and len(ids) == 1:
        mask = mask[None, :]
    if (
        mask.shape != ids.shape
        or not bool(((mask == 0) | (mask == 1)).all())
        or not bool(mask.any(axis=1).all())
    ):
        raise ValueError(
            "Each sequence must have a matching mask with at least one visible token"
        )
    # RoBERTa positions depend on the input IDs, even with an explicit attention mask.
    positions = np.cumsum(ids != 1, axis=1) * (ids != 1) + 1
    tokens = np.ascontiguousarray(np.stack((ids, positions, mask), axis=-1), dtype=np.int32)
    return tokens, int(ids.shape[1])


from tinyfused_runtime._native import NativeCalls


class ClapEngineBase(NativeCalls):
    """Shared host-array, tokenizer, and similarity logic for BareCudaClap and BareMetalClap."""

    _cache_last_texts: bool = False
    _handle: int | None
    _lib: C.CDLL
    tfw_path: Path
    logit_scale_a: float
    logit_scale_t: float
    _tokenizer: Any
    _tokenizer_span: dict[str, Any]
    _last_texts: tuple[Any, Any] | None

    def _init_clap_common(
        self,
        tfw_path: str | Path,
        *,
        validate_tfw_fn: Callable[[Path], dict[str, Any]],
        packer_format: str,
        load_lib_fn: Callable[[str | Path | None], C.CDLL],
        lib_path: str | Path | None,
        shader_path: str | Path | None,
        device_id: int,
    ) -> None:
        self._handle = None
        self.tfw_path = Path(tfw_path)
        meta = validate_tfw_fn(self.tfw_path)
        if meta.get("format") != packer_format:
            raise ValueError("Expected a CLAP weight file")
        self.logit_scale_a = float(meta["logit_scale_a"])
        self.logit_scale_t = float(meta["logit_scale_t"])
        if not all(
            math.isfinite(x) and abs(x) < 80
            for x in (self.logit_scale_a, self.logit_scale_t)
        ):
            raise ValueError("Invalid CLAP logit scales")
        self._tokenizer = None
        self._tokenizer_span = meta["tensors"]["tokenizer"]
        self._last_texts = None
        self._lib = load_lib_fn(lib_path)
        self._handle = self._lib.tf_clap_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            device_id,
        )
        if not self._handle:
            self._raise_native()

    def _mode_flag(self) -> int:
        raise NotImplementedError

    def _raise_native(self) -> None:
        error = self._lib.tf_clap_last_error()
        raise RuntimeError(
            error.decode("utf-8", errors="replace") if error else "CLAP GPU call failed"
        )

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()  # type: ignore[attr-defined]

    def __del__(self) -> None:
        self.close()  # type: ignore[attr-defined]

    @native_call
    def encode_audio_features(self, input_features: Any, is_longer: Any) -> Any:
        """Encode HF-compatible log-mels using the supplied fusion flags."""
        mel = np.ascontiguousarray(input_features, dtype=np.float32)
        if mel.ndim != 4 or mel.shape[1:] != (4, FRAMES, 64) or len(mel) == 0:
            raise ValueError("Expected nonempty log-mels of shape [batch, 4, 1001, 64]")
        if not np.isfinite(mel).all():
            raise ValueError("Log-mel features must be finite")
        flags = np.asarray(is_longer)
        if flags.shape not in ((len(mel),), (len(mel), 1)) or not np.isin(flags, (0, 1)).all():
            raise ValueError("Expected one boolean fusion flag per log-mel example")
        flags = np.ascontiguousarray(flags, dtype=np.int32)
        output = np.empty((len(mel), EMBEDDING_DIM), dtype=np.float32)
        mode = self._mode_flag()
        for sub in batch_parts(len(mel)):
            if self._lib.tf_clap_audio(
                self._handle,
                mel[sub].ctypes.data,
                flags[sub].ctypes.data,
                len(mel[sub]),
                mode,
                output[sub].ctypes.data,
            ):
                self._raise_native()
        return output

    @native_call
    def encode_tokens(self, input_ids: Any, attention_mask: Any = None) -> Any:
        """Encode RoBERTa token IDs using the given key mask, or mask pad IDs by default."""
        tokens, seq = validate_roberta_tokens(input_ids, attention_mask)
        if self._cache_last_texts:
            last = self._last_texts
            if last is not None and np.array_equal(tokens, last[0]):
                return last[1].copy()
        output = np.empty((len(tokens), EMBEDDING_DIM), dtype=np.float32)
        mode = self._mode_flag()
        for sub in batch_parts(len(tokens)):
            if self._lib.tf_clap_text(
                self._handle,
                tokens[sub].ctypes.data,
                len(tokens[sub]),
                seq,
                mode,
                output[sub].ctypes.data,
            ):
                self._raise_native()
        if self._cache_last_texts and tokens.nbytes + output.nbytes <= _MOST_KEPT:
            self._last_texts = tokens, output.copy()
        return output

    @native_call
    def encode_text(self, text: str | Sequence[str]) -> Any:
        """Tokenize and encode one or more captions."""
        captions = [text] if isinstance(text, str) else list(text)
        if not captions:
            raise ValueError("Provide at least one caption")
        if self._tokenizer is None:
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            with self.tfw_path.open("rb") as source:
                source.seek(int(self._tokenizer_span["offset"]))
                raw = source.read(int(self._tokenizer_span["nbytes"]))
            self._tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
            self._tokenizer.enable_truncation(max_length=512)
            self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        batch = self._tokenizer.encode_batch(captions)
        return self.encode_tokens(
            [item.ids for item in batch], [item.attention_mask for item in batch]
        )

    def similarity(self, audio: Any, text: Any, *, scale: bool = False) -> Any:
        """Return the [audio, text] cosine matrix from normalized embeddings."""
        scores = np.asarray(audio, dtype=np.float32) @ np.asarray(text, dtype=np.float32).T
        return scores * math.exp(self.logit_scale_a) if scale else scores

    def logits(self, audio: Any, text: Any) -> tuple[Any, Any]:
        """Return HF-style logits per audio and logits per text, in that order."""
        scores = self.similarity(audio, text)
        return scores * math.exp(self.logit_scale_a), scores.T * math.exp(self.logit_scale_t)


def pack_hf_clap_state(
    state: Any, output: Path, write_clap_pack: Callable[..., Path], array_checkpoint_cls: type[Any]
) -> Path:
    arrays = {
        k: v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        for k, v in state.items()
    }
    return write_clap_pack(output, array_checkpoint_cls(arrays), b"{}", output.stem)


def load_hf_clap(
    dropin: Any,
    engine_cls: type[Any],
    write_clap_pack: Callable[..., Path],
    array_checkpoint_cls: type[Any],
    pack_version: str,
    model: Any,
    ref: Any,
    options: dict[str, Any],
) -> Any:
    source = dropin.pretrained_reference(ref, model, options)
    if isinstance(source, (str, Path)):
        src_dir = Path(source)
        if src_dir.is_dir() and (src_dir / "model.safetensors").is_file():
            return engine_cls.from_pretrained(src_dir)
    path = dropin.cached_state_pack(
        "clap",
        model.state_dict(),
        "hf-clap-fused",
        lambda st, out: pack_hf_clap_state(st, out, write_clap_pack, array_checkpoint_cls),
        version=pack_version,
    )
    return engine_cls(path)
