# SPDX-License-Identifier: MIT
"""Shared VoxCPM2 synthesis engine logic."""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    CTypesABI,
    decode_last_error,
    make_bundled_loader,
    native_call,
)

_F32 = ctypes.POINTER(ctypes.c_float)
_I32 = ctypes.POINTER(ctypes.c_int32)
_MODEL = "openbmb/VoxCPM2"
_AUDIO_START = 101
Tokenizer = Callable[[str], Sequence[int]]

_ABI = CTypesABI(
    "tf_voxcpm2",
    {
        "create": (("s", "s", "i32", "i32", "i32"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "prefill": (("v", "i32*", "f*", "i32"), "i32"),
        "step": (("v", "f*", "i32", "f", "i32", "f*", "f*"), "i32"),
        "inspect": (("v", "f*", "f*", "f*", "f*", "f*"), "i32"),
        "reset_audio": (("v", "i32"), "i32"),
        "decode": (("v", "f*", "i32", "f*"), "i32"),
    },
)


class VoxCPMState(NamedTuple):
    locenc: np.ndarray
    base_lm: np.ndarray
    fsq: np.ndarray
    residual_lm: np.ndarray
    stop_logits: np.ndarray


load_voxcpm2_lib = make_bundled_loader(_ABI, strict_env=True)


def _int(value: object, low: int, high: int, name: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _floats(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.ascontiguousarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} and contain finite values")
    return array


def build_tokenizer(
    source: str | Path, resolve_model_dir: Callable[..., Path]
) -> Tokenizer:
    from tokenizers import Tokenizer as FastTokenizer  # type: ignore[import-not-found]

    backend = FastTokenizer.from_file(
        os.fspath(resolve_model_dir(source, tokenizer=True) / "tokenizer.json")
    )
    vocab = backend.get_vocab()
    chinese = {
        token
        for token in vocab
        if len(token) >= 2 and all("\u4e00" <= char <= "\u9fff" for char in token)
    }
    unknown = vocab["<unk>"]

    def tokenize(text: str) -> list[int]:
        encoding = backend.encode(text, add_special_tokens=False)
        ids: list[int] = []
        for token, idx in zip(encoding.tokens, encoding.ids, strict=True):
            clean = token.replace("▁", "")
            if clean in chinese:
                ids.extend(vocab.get(char, unknown) for char in clean)
            else:
                ids.append(idx)
        return ids

    return tokenize


def init_voxcpm2_meta(
    self: Any,
    manifest: dict[str, Any],
    *,
    packer_format: str,
    precisions: Any,
    max_context: int | None,
    device: int,
    tokenizer: Tokenizer | None,
    tokenizer_source: str | Path,
) -> None:
    cfg = manifest.get("config")
    if (
        manifest.get("format") != packer_format
        or manifest.get("precision") not in precisions
        or not isinstance(cfg, dict)
        or not isinstance(cfg.get("base"), dict)
        or not isinstance(cfg.get("rates"), list)
        or not 1 <= len(cfg["rates"]) <= 6
    ):
        raise ValueError("Expected a VoxCPM2 weight pack")
    limit = _int(cfg.get("max_length"), 1, 32768, "max_length")
    self.max_context = (
        limit if max_context is None else _int(max_context, 1, limit, "max_context")
    )
    self.patch_size = _int(cfg.get("patch"), 1, 16, "patch")
    self.feature_dim = _int(cfg.get("feat"), 32, 128, "feat")
    self.sample_rate = _int(cfg.get("sample_rate"), 1, 96000, "sample_rate")
    self.hop_length = math.prod(_int(rate, 2, 8, "stride") for rate in cfg["rates"])
    self._vocab = _int(cfg.get("vocab"), 105, 262144, "vocab")
    self._width = _int(cfg["base"].get("dim"), 32, 4096, "base.dim")
    self._tokenizer = tokenizer
    self._tokenizer_source = tokenizer_source
    _int(device, 0, 2**31 - 1, "device")


def _check(self: Any, status: int) -> None:
    if status != 0:
        raise RuntimeError(
            decode_last_error(
                self._lib, "tf_voxcpm2_last_error", "VoxCPM2 native call failed"
            )
        )


@native_call
def prefill(
    self: Any, tokens: Sequence[int] | np.ndarray, audio: np.ndarray | None = None
) -> None:
    """Reset the LM and consume IDs. An ID of -1 selects the matching audio row."""
    ids = np.asarray(tokens)
    low = 0 if audio is None else -1
    if (
        ids.ndim != 1
        or not 1 <= len(ids) <= self.max_context
        or ids.dtype.kind not in "iu"
        or np.any(ids < low)
        or np.any(ids >= self._vocab)
    ):
        raise ValueError("Invalid VoxCPM2 prompt tokens")
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    patches = None
    if audio is not None:
        audio = _floats(audio, (len(ids), self.patch_size, self.feature_dim), "audio")
        patches = audio.ctypes.data_as(_F32)
    self._check(
        self._lib.tf_voxcpm2_prefill(
            self._handle, ids.ctypes.data_as(_I32), patches, len(ids)
        )
    )


@native_call
def inspect(self: Any) -> VoxCPMState:
    """Return the last encoded patch and the current LM states and stop logits."""
    hidden = np.empty((4, self._width), dtype=np.float32)
    state = VoxCPMState(
        hidden[0], hidden[1], hidden[2], hidden[3], np.empty(2, dtype=np.float32)
    )
    self._check(
        self._lib.tf_voxcpm2_inspect(
            self._handle, *(array.ctypes.data_as(_F32) for array in state)
        )
    )
    return state


@native_call
def step(
    self: Any,
    noise: np.ndarray,
    *,
    diffusion_steps: int = 10,
    guidance: float = 2.0,
    use_graph: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one patch with caller-supplied noise and return its pre-step stop logits."""
    _int(diffusion_steps, 1, 64, "diffusion_steps")
    if not math.isfinite(guidance) or not 0 <= guidance <= 100:
        raise ValueError("guidance must be finite and in [0, 100]")
    noise = _floats(noise, (self.patch_size, self.feature_dim), "noise")
    patch = np.empty_like(noise)
    stop = np.empty(2, dtype=np.float32)
    self._check(
        self._lib.tf_voxcpm2_step(
            self._handle,
            noise.ctypes.data_as(_F32),
            diffusion_steps,
            guidance,
            use_graph,
            patch.ctypes.data_as(_F32),
            stop.ctypes.data_as(_F32),
        )
    )
    return patch, stop


@native_call
def reset_audio(self: Any, sample_rate: int | None = None) -> None:
    """Clear decoder history and set sample-rate conditioning."""
    rate = (
        self.sample_rate
        if sample_rate is None
        else _int(sample_rate, 1, 96000, "sample_rate")
    )
    self._check(self._lib.tf_voxcpm2_reset_audio(self._handle, rate))


@native_call
def decode(self: Any, latents: np.ndarray) -> np.ndarray:
    """Decode one or more latent rows while retaining AudioVAE history."""
    rows = np.asarray(latents)
    if rows.ndim != 2 or not rows.shape[0]:
        raise ValueError("latents must be a non-empty matrix")
    rows = _floats(rows, (len(rows), self.feature_dim), "latents")
    wave = np.empty(len(rows) * self.hop_length, dtype=np.float32)
    for start in range(0, len(rows), self.patch_size):
        chunk = rows[start : start + self.patch_size]
        dest = wave[start * self.hop_length :]
        self._check(
            self._lib.tf_voxcpm2_decode(
                self._handle,
                chunk.ctypes.data_as(_F32),
                len(chunk),
                dest.ctypes.data_as(_F32),
            )
        )
    return wave


@native_call
def generate_tokens(
    self: Any,
    tokens: Sequence[int] | np.ndarray,
    *,
    max_patches: int = 256,
    min_patches: int = 4,
    diffusion_steps: int = 10,
    guidance: float = 2.0,
    seed: int | None = None,
    use_graph: bool = True,
) -> np.ndarray:
    """Synthesize a complete waveform from IDs that include the audio-start marker."""
    _int(max_patches, 1, 32768, "max_patches")
    _int(min_patches, 1, 32768, "min_patches")
    available = self.max_context - len(tokens)
    if available < 1:
        raise ValueError("The token sequence leaves no context for audio")
    self.prefill(tokens)
    self.reset_audio()
    rng = np.random.default_rng(seed)
    output = []
    for index in range(min(max_patches, available)):
        noise = rng.standard_normal(
            (self.patch_size, self.feature_dim), dtype=np.float32
        )
        patch, stop = self.step(
            noise,
            diffusion_steps=diffusion_steps,
            guidance=guidance,
            use_graph=use_graph,
        )
        output.append(self.decode(patch))
        if index + 1 >= min_patches and stop[1] > stop[0]:
            break
    return np.concatenate(output)


@native_call
def generate(
    self: Any,
    text: str,
    *,
    max_patches: int = 256,
    min_patches: int = 4,
    diffusion_steps: int = 10,
    guidance: float = 2.0,
    seed: int | None = None,
    use_graph: bool = True,
) -> np.ndarray:
    """Tokenize text and generate speech at the checkpoint's output rate."""
    if not text.strip():
        return np.empty(0, dtype=np.float32)
    if self._tokenizer is None:
        self._tokenizer = build_tokenizer(self._tokenizer_source, self._resolve_model_dir)
    ids = [*self._tokenizer(text.replace("\n", " ").strip()), _AUDIO_START]
    return self.generate_tokens(
        ids,
        max_patches=max_patches,
        min_patches=min_patches,
        diffusion_steps=diffusion_steps,
        guidance=guidance,
        seed=seed,
        use_graph=use_graph,
    )


METHODS: dict[str, Any] = {
    "_check": _check,
    "prefill": prefill,
    "inspect": inspect,
    "step": step,
    "reset_audio": reset_audio,
    "decode": decode,
    "generate_tokens": generate_tokens,
    "generate": generate,
}


def make_voxcpm2_from_checkpoint(
    pack_fn: Any, default_cache_dir_fn: Any
) -> Any:
    @classmethod
    def from_checkpoint(
        cls: type[Any],
        source: str | Path = _MODEL,
        *,
        precision: str = "fp16",
        output: str | Path | None = None,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        max_context: int | None = None,
        interactive: bool = False,
        device: int = 0,
        tokenizer: Tokenizer | None = None,
    ) -> Any:
        import hashlib

        if output is None:
            key = hashlib.sha256(f"{source}\n{precision}".encode("utf-8")).hexdigest()[:20]
            output = default_cache_dir_fn("voxcpm2") / f"{key}.tfw"
        return cls(
            pack_fn(source, output, precision=precision),
            lib_path=lib_path,
            shader_path=shader_path,
            max_context=max_context,
            interactive=interactive,
            device=device,
            tokenizer=tokenizer,
            tokenizer_source=source,
        )

    return from_checkpoint
