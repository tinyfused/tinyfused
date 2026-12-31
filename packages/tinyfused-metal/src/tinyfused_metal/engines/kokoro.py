# SPDX-License-Identifier: MIT
"""Bare-Metal engine for Kokoro-82M (`kokoro`): a drop-in decoder and a standalone class."""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _kokoro, _kokoro_decoder
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, decode_last_error
from tinyfused_runtime.engines.kokoro import (
    MAX_AUDIO_SAMPLES,
    bind_kokoro_lib,
    finish_kokoro_init,
    init_kokoro_meta,
    kokoro_marked,
    load_kokoro_voice,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._dropin import engine_uninstall, legacy_install
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.packers.kokoro import (
    PACK_VERSION,
    load_voice_pt_numpy,
    pack_kokoro_weights,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_LIB: ctypes.CDLL | None = None


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_kokoro_lib(load_library("kokoro"), cuda=False)
    return _LIB


@attach_methods({}, destroy_fn="tf_kk_destroy", lib_attr="lib", context_manager=False)
class BareMetalKokoroHandle(NativeCalls):
    """Zero-PyTorch bare-Metal Kokoro-82M runtime handle (mmap .tfw + Metal 4 / Metal 3)."""

    MAX_AUDIO_SAMPLES = MAX_AUDIO_SAMPLES
    max_frames = MAX_AUDIO_SAMPLES // 600

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        profile: str = "interactive",
    ):
        self.lib = _load_lib()
        self.profile = profile
        self.commit_mode = {
            "throughput": 0,
            "balanced": 1,
            "interactive": 2,
            "ultra_interactive": 2,
        }.get(profile, 2)

        key = hashlib.sha256(str(model_dir.resolve()).encode()).hexdigest()[:12]
        tfw_path = default_cache_dir("kokoro") / f"kokoro_{key}_{PACK_VERSION}.tfw"
        pack_kokoro_weights(model_dir, tfw_path)
        init_kokoro_meta(self, tfw_path)

        validate_tfw(tfw_path)
        self._handle = self.lib.tf_kk_create(
            str(shader_path("tf_metal_common.metal", "kokoro")).encode(),
            str(shader_path("tf_metal_conv1d.metal", "kokoro")).encode(),
            str(shader_path("tf_kokoro.metal", "kokoro")).encode(),
            str(tfw_path).encode(),
        )
        finish_kokoro_init(self)

    @native_call
    def synthesize_ids(
        self,
        input_ids: list[int] | np.ndarray,
        ref_s: np.ndarray,
        speed: float = 1.0,
        seed: Optional[int] = None,
        ext_noise: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        ids = np.ascontiguousarray(input_ids, dtype=np.int32).reshape(-1)
        rs = np.ascontiguousarray(ref_s, dtype=np.float32).reshape(256)
        if seed is None:
            self._seed_counter = (self._seed_counter + 1) & 0xFFFFFFFF
            seed = self._seed_counter
        en = (
            None
            if ext_noise is None
            else np.ascontiguousarray(ext_noise, dtype=np.float32).reshape(-1)
        )
        n = self.lib.tf_kk_synthesize(
            self._handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            len(ids),
            rs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(speed),
            self.commit_mode,
            int(seed),
            None if en is None else en.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            0 if en is None else int(en.size),
            self._out_audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.MAX_AUDIO_SAMPLES,
            self._out_dur.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            ctypes.byref(self._ms_front),
            ctypes.byref(self._ms_gen),
        )
        if n < 0:
            err = decode_last_error(self.lib, "tf_kk_last_error", "unknown")
            raise RuntimeError(f"tf_kk_synthesize failed ({n}): {err}")
        audio = self._out_audio[:n].copy()
        pred_dur = self._out_dur[: len(ids)].astype(np.int64, copy=True)
        return audio, pred_dur, float(self._ms_front.value), float(self._ms_gen.value)

    def synthesize_phonemes(
        self,
        phonemes: str,
        ref_s: np.ndarray,
        speed: float = 1.0,
        seed: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        ids = kokoro_marked(self.vocab, phonemes)
        if len(ids) > self.context_length:
            raise ValueError(
                f"Phoneme sequence too long: {len(ids)} > {self.context_length}"
            )
        return self.synthesize_ids(ids, ref_s, speed=speed, seed=seed)

    @native_call
    def decode(
        self,
        text: np.ndarray,
        pitch: np.ndarray,
        energy: np.ndarray,
        style: np.ndarray,
        spectrum: np.ndarray,
    ) -> np.ndarray:
        """Render FP32 decoder inputs. Text and spectrum have one row per time step."""
        frames = pitch.size // 2
        inputs = (text, pitch, energy, style, spectrum)
        sizes = [frames * 512, frames * 2, frames * 2, 128, (frames * 120 + 1) * 22]
        if [part.size for part in inputs] != sizes:
            raise ValueError("Kokoro decoder inputs do not fit each other")
        floats = ctypes.POINTER(ctypes.c_float)
        parts = [np.ascontiguousarray(part, dtype=np.float32) for part in inputs]
        n = self.lib.tf_kk_decode(
            self._handle,
            *(part.ctypes.data_as(floats) for part in parts),
            frames,
            self.commit_mode,
            self._out_audio.ctypes.data_as(floats),
            self.MAX_AUDIO_SAMPLES,
        )
        if n != frames * 600:
            err = decode_last_error(self.lib, "tf_kk_last_error", "unknown")
            raise RuntimeError(f"tf_kk_decode failed ({n}): {err}")
        return self._out_audio[:n].copy()


def _model_opener(profile: str) -> Any:
    def open_model(
        repo_id: str | None, config: dict[str, Any] | str | None, model: str | None
    ) -> BareMetalKokoroHandle:
        return _kokoro.open_native(
            lambda directory: BareMetalKokoroHandle(directory, profile=profile),
            repo_id,
            config,
            model,
        )

    return open_model


_kokoro_hook = _kokoro_decoder.DecoderHook(_dropin)


@legacy_install("kokoro")
def install(*, profile: str = "interactive", lazy_torch: bool = True) -> bool | None:
    """Accelerate instance inference while retaining the upstream KModel weights."""
    return _kokoro_hook.install(
        _model_opener(profile), backend="bare-metal", profile=profile
    )


@engine_uninstall("kokoro")
def uninstall() -> None:
    """Revoke live inference routes and restore the stock KModel initializer."""
    _kokoro_hook.uninstall()


class BareMetalKokoroTTS:
    """100% PyTorch-free, MLX-free, ONNX-free standalone bare-Metal Kokoro-82M engine."""

    def __init__(self, model_dir: str | pathlib.Path, *, profile: str = "interactive"):
        self.model_dir = pathlib.Path(model_dir)
        self.handle = BareMetalKokoroHandle(self.model_dir, profile=profile)
        self.voices: dict[str, np.ndarray] = {}

    def load_voice(self, voice: str) -> np.ndarray:
        return load_kokoro_voice(self.voices, self.model_dir, voice, load_voice_pt_numpy)

    def synthesize_phonemes(
        self,
        phonemes: str,
        voice: str = "af_heart",
        speed: float = 1.0,
        seed: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        pack = self.load_voice(voice)
        audio, dur, _, _ = self.handle.synthesize_phonemes(
            phonemes, pack[len(phonemes) - 1], speed=speed, seed=seed
        )
        return audio, dur

    def close(self) -> None:
        self.handle.close()
