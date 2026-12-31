# SPDX-License-Identifier: MIT
"""Shared Kokoro-82M ctypes bindings, buffer setup, and standalone voice helpers."""

from __future__ import annotations

import ctypes
import json
import pathlib
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import bind_signatures, decode_last_error

MAX_AUDIO_SAMPLES = 24000 * 60

_VP, _CP, _CI, _CF, _U32 = (
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_uint32,
)
_F32P, _I32P, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
)

_COMMON_SIGNATURES = {
    "create": ([_CP] * 4, _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "device_name": ([_VP], _CP),
    "synthesize": ([_VP, _I32P, _CI, _F32P, _CF, _CI, _U32, _F32P, _CI, _F32P, _CI, _I32P, _F64P, _F64P], _CI),
}

_CUDA_SIGNATURES = {
    "cubin_path": ([_VP], _CP),
    "synthesize_ex": ([_VP, _I32P, _CI, _F32P, _CF, _U32, _F32P, _CI, _F32P, _F32P, _CI, _I32P, _F64P, _F64P], _CI),
}

_METAL_SIGNATURES = {
    "decode": ([_VP, *([_F32P] * 5), _CI, _CI, _F32P, _CI], _CI),
}


def bind_kokoro_lib(lib: Any, *, cuda: bool, draw_type: Any = None) -> Any:
    """Bind ``tf_kk_*`` ctypes signatures on ``lib``."""
    extra = _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    bind_signatures(lib, "tf_kk", {**_COMMON_SIGNATURES, **extra})
    if not cuda:
        return lib
    if hasattr(lib, "tf_kk_create_sdk") and hasattr(lib, "tf_kk_synthesize_sdk_cuda"):
        lib.tf_kk_create_sdk.argtypes = lib.tf_kk_create.argtypes
        lib.tf_kk_create_sdk.restype = _VP
        lib.tf_kk_synthesize_sdk_cuda.argtypes = [
            *lib.tf_kk_synthesize_ex.argtypes[:5],
            draw_type,
            *lib.tf_kk_synthesize_ex.argtypes[9:],
        ]
        lib.tf_kk_synthesize_sdk_cuda.restype = _CI
    if hasattr(lib, "tf_kk_create_sdk_tf32"):
        lib.tf_kk_create_sdk_tf32.argtypes = lib.tf_kk_create.argtypes
        lib.tf_kk_create_sdk_tf32.restype = _VP
    return lib


def init_kokoro_meta(engine: Any, tfw_path: pathlib.Path) -> None:
    engine.tfw_path = tfw_path
    meta = json.loads(pathlib.Path(f"{tfw_path}.json").read_text(encoding="utf-8"))
    engine.config = meta["config"]
    engine.vocab = engine.config["vocab"]
    engine.context_length = int(engine.config["plbert"]["max_position_embeddings"])


def finish_kokoro_init(engine: Any) -> None:
    if not engine._handle:
        err = decode_last_error(engine.lib, "tf_kk_last_error", "unknown")
        raise RuntimeError(f"tf_kk_create failed: {err}")
    engine.device_name = engine.lib.tf_kk_device_name(engine._handle).decode()
    engine._out_audio = np.empty(engine.MAX_AUDIO_SAMPLES, dtype=np.float32)
    engine._out_dur = np.empty(512, dtype=np.int32)
    engine._ms_front = ctypes.c_double(0.0)
    engine._ms_gen = ctypes.c_double(0.0)
    engine._seed_counter = 1001


def kokoro_marked(vocab: dict[str, int], phonemes: str) -> list[int]:
    """Return the tokens as KModel makes them: it drops what the vocabulary lacks."""
    known = (vocab.get(p) for p in phonemes)
    return [0, *(i for i in known if i is not None), 0]


def load_kokoro_voice(
    voices: dict[str, np.ndarray],
    model_dir: pathlib.Path,
    voice: str,
    load_voice_fn: Callable[[pathlib.Path], np.ndarray],
) -> np.ndarray:
    if voice in voices:
        return voices[voice]
    parts = [v.strip() for v in voice.split(",")]
    packs = [
        load_voice_fn(pathlib.Path(v) if v.endswith(".pt") else (model_dir / "voices" / f"{v}.pt"))
        for v in parts
    ]
    pack = packs[0] if len(packs) == 1 else np.mean(np.stack(packs, axis=0), axis=0)
    voices[voice] = pack
    return pack
