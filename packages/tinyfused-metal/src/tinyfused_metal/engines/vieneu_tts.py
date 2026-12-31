# SPDX-License-Identifier: MIT
"""Bare-Metal VieNeu Turbo synthesis from tokenized prompts or phonemes."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines import vieneu_tts as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.vieneu_tts import (
    AUDIO_END,
    AUDIO_PAD,
    AUDIO_START,
    ENGINE,
    FRAME_VALUES,
    MAX_POSITIONS,
    QUANTS,
    SAMPLE_RATE,
    Sampling,
    token_prompt,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.vieneu_tts import (
    MODEL_ID,
    PACKER_FORMAT,
    pack_vieneu_tts_weights,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw


def _load_lib(path: str | Path | None) -> Any:
    return _shared.load_vieneu_lib(
        path, create_arity=3, loader=ctypes.CDLL, load_library=load_library
    )


@attach_methods(
    {
        "_error": _shared.vieneu_error,
        "_check": _shared.vieneu_check,
        "close": _shared.vieneu_close,
        "phoneme_prompt": _shared.vieneu_phoneme_prompt,
        "semantic": _shared.vieneu_semantic,
        "_depth": _shared.vieneu_depth,
        "acoustic": _shared.vieneu_acoustic,
        "decode": _shared.vieneu_decode,
        "synthesize": _shared.vieneu_synthesize,
    }
)
class BareMetalVieNeuTTS(NativeCalls):
    """Run the semantic backbone, acoustic decoder and MOSS Nano codec."""

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        tokenizer_json: str | Path | None = None,
        kernel_path: str | Path | None = None,
    ) -> None:
        self._handle: int | None = None
        self.tfw_path = Path(tfw_path)
        meta = validate_tfw(self.tfw_path)
        if meta.get("format") != PACKER_FORMAT:
            raise ValueError("Expected VieNeu weights")
        self._tokenizer_path = (
            Path(tokenizer_json) if tokenizer_json is not None else None
        )
        self._tokenizer_json = meta.get("tokenizer_json")
        self._tokenizer: Any = None
        self._lib = _load_lib(lib_path)
        shader = kernel_path or shader_path("tf_vieneu_tts.metal", ENGINE)
        common = shader_path("tf_metal_common.metal", ENGINE)
        self._handle = self._lib.tf_vieneu_tts_create(
            os.fsencode(common), os.fsencode(shader), os.fsencode(self.tfw_path)
        )
        if not self._handle:
            raise RuntimeError(f"VieNeu create failed: {self._error()}")
        _shared.init_vieneu_info(self)

    from_pretrained = _shared.make_vieneu_from_pretrained(
        pack_vieneu_tts_weights, default_cache_dir, MODEL_ID
    )


_patches = _dropin.ModelPatches(ENGINE)


def install() -> bool:
    """Decode complete VieNeu v3 Turbo utterances with the MOSS Nano codec."""
    from tinyfused_runtime import _vieneu_tts

    return _vieneu_tts.install(_dropin, _patches, BareMetalVieNeuTTS)


def uninstall() -> None:
    """Restore VieNeu constructors and attached decoders."""
    _patches.uninstall()


__all__ = [
    "AUDIO_END",
    "AUDIO_PAD",
    "AUDIO_START",
    "BareMetalVieNeuTTS",
    "ENGINE",
    "FRAME_VALUES",
    "MAX_POSITIONS",
    "QUANTS",
    "SAMPLE_RATE",
    "Sampling",
    "install",
    "token_prompt",
    "uninstall",
]
