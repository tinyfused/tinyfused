# SPDX-License-Identifier: MIT
"""Bare-CUDA Qwen3-ASR inference from mono 16 kHz PCM and packed weights."""

from __future__ import annotations

import ctypes
import os
import pathlib

from tinyfused_runtime import _qwen3_asr
from tinyfused_runtime.engines import qwen3_asr as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.qwen3_asr import (
    ENGINE,
    HOP,
    MAX_FRAMES,
    QUANTS,
    SAMPLE_RATE,
    SampleConfig,
    Transcription,
    asr_prompt,
    audio_token_count,
)

from tinyfused_cuda import _dropin, load_library, shader_path
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.qwen3_asr import (
    PACKER_FORMAT,
    pack_qwen3_asr_weights,
    resolve_model_dir,
)
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

SHADER = "tf_qwen3_asr_cuda.cuh"
LIB_NAME = "libtf_qwen3_asr_cuda.so"
LIB_ENV = "TINYFUSED_CUDA_LIB_DIR"


def _load_lib(path: str | pathlib.Path | None) -> ctypes.CDLL:
    return _shared.load_qwen3_asr_lib(
        path, lib_name=LIB_NAME, lib_env=LIB_ENV, load_library=load_library
    )


@attach_methods(
    {
        "_raise": _shared.qwen3_asr_raise,
        "_check": _shared.qwen3_asr_check,
        "close": _shared.qwen3_asr_close,
        "features": _shared.qwen3_asr_features,
        "encode_audio": _shared.qwen3_asr_encode_audio,
        "encode_features": _shared.qwen3_asr_encode_features,
        "clear_audio": _shared.qwen3_asr_clear_audio,
        "prefill": _shared.qwen3_asr_prefill,
        "last_logits": _shared.qwen3_asr_last_logits,
        "bf12_stats": _shared.qwen3_asr_bf12_stats,
        "step": _shared.qwen3_asr_step,
        "decode": _shared.qwen3_asr_decode,
        "generate_ids": _shared.qwen3_asr_generate_ids,
        "transcribe": _shared.qwen3_asr_transcribe,
    }
)
class BareCudaQwen3ASR(NativeCalls):
    """Single-stream Qwen3-ASR for the 0.6B and 1.7B checkpoints."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        max_ctx: int = 4096,
        *,
        tokenizer_dir: str | pathlib.Path | None = None,
        lib_path: str | pathlib.Path | None = None,
        kernel_path: str | pathlib.Path | None = None,
    ) -> None:
        self._handle: int | None = None
        self.tfw_path = pathlib.Path(tfw_path)
        meta = validate_tfw(self.tfw_path)
        _shared.init_qwen3_asr_meta(
            self,
            meta,
            packer_format=PACKER_FORMAT,
            max_ctx=max_ctx,
            tokenizer_dir=tokenizer_dir,
        )
        self._lib = _load_lib(lib_path)
        shader = (
            pathlib.Path(kernel_path) if kernel_path else shader_path(SHADER, ENGINE)
        )
        self._handle = self._lib.tf_qwen3_asr_create(
            os.fsencode(shader), os.fsencode(self.tfw_path), self.max_ctx
        )
        if not self._handle:
            self._raise("create")

    from_pretrained = _shared.make_qwen3_asr_from_pretrained(
        resolve_model_dir, pack_qwen3_asr_weights, default_cache_dir
    )


_PATCHES = _dropin.ModelPatches(ENGINE)


def install() -> bool:
    """Enable Qwen3ASRModel.transcribe and the 1.7B models of Qwen3TTSModel."""
    from . import _qwen3_tts

    speech = _PATCHES.install(_qwen3_tts.target())
    return (
        _qwen3_asr.install(
            _PATCHES, _dropin, BareCudaQwen3ASR.from_pretrained, audio_token_count
        )
        or speech
    )


def uninstall() -> None:
    """Restore the SDK loaders and live instances."""
    _PATCHES.uninstall()


__all__ = [
    "BareCudaQwen3ASR",
    "ENGINE",
    "HOP",
    "LIB_ENV",
    "LIB_NAME",
    "MAX_FRAMES",
    "QUANTS",
    "SAMPLE_RATE",
    "SHADER",
    "SampleConfig",
    "Transcription",
    "asr_prompt",
    "audio_token_count",
    "install",
    "uninstall",
]
