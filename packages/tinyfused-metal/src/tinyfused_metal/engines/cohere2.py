# SPDX-License-Identifier: MIT
"""Bare-Metal Apple Silicon accelerator & drop-in for CohereLabs/cohere-transcribe-2.0-nano."""

from __future__ import annotations

import ctypes
import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._env import resolve_weight_quant
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.cohere2 import (
    cohere2_transcribe_features_core,
    _NO_SPACE_LANGS,
    StandaloneTokenizer as _StandaloneTokenizer,
    TranscriptionResult,
    bind_cohere2_lib,
    check_cohere2_n,
    init_cohere2_buffers,
    load_audio_16k as _load_audio_16k,
    load_processor_audio_config,
    prepare_cohere2_tfw,
    run_cohere2_transcribe,
    split_audio_chunks_energy_np as _split_audio_chunks_energy_np,
)

from tinyfused_metal import _cohere2_hook, load_library, shader_path
from tinyfused_metal._dropin import count_accelerated, engine_uninstall, legacy_install
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal._suite import bf12_stats
from tinyfused_metal.packers.cohere2 import pack_cohere2_weights
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_LIB: ctypes.CDLL | None = None

# quant mode -> decoder weight format; auto is lossless.
COHERE2_DEC_QUANT = {"auto": "fp16", "fp16": "fp16", "q8": "q8", "q4": "q4"}


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_cohere2_lib(load_library("cohere2"), cuda=False)
    return _LIB


@attach_methods({}, destroy_fn="tf_c2_destroy", lib_attr="lib", context_manager=False)
class BareMetalCohere2Handle(NativeCalls):
    """Owns the native bare-Metal Cohere 2.0 Nano engine and reusable output buffers."""

    MAX_OUT = 4096

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        enc_quant: str = "fp16",
        dec_quant: str | None = None,
        profile: str = "interactive",
    ):
        self.lib = _load_lib()
        self.model_dir = model_dir
        self.enc_quant = enc_quant
        self.dec_quant = resolve_weight_quant("cohere2", dec_quant, COHERE2_DEC_QUANT)
        self.dec_qmode = {"fp16": 0, "q8": 1, "q4": 2}[self.dec_quant]
        self.profile = profile
        self.layers_per_commit = 1 if profile == "interactive" else 0
        self.steps_per_batch = 2 if profile == "interactive" else 16

        tfw_path = prepare_cohere2_tfw(
            self,
            model_dir,
            tfw_path=None,
            enc_quant=enc_quant,
            pack_weights_fn=pack_cohere2_weights,
            default_cache_dir_fn=default_cache_dir,
        )
        validate_tfw(tfw_path)
        self._handle = self.lib.tf_c2_create(
            str(shader_path("tf_metal_common.metal", "cohere2")).encode(),
            str(shader_path("tf_cohere2.metal", "cohere2")).encode(),
            str(tfw_path).encode(),
        )
        init_cohere2_buffers(self)

    @native_call
    def bf12_stats(self) -> dict[str, int]:
        """Matrices that ``fp16`` decodes from 12 bits without losing a bit; the others stay FP16."""
        return bf12_stats(self.lib.tf_c2_bf12_stats, self._handle)

    @native_call
    def transcribe_pcm(
        self,
        audio_f32: np.ndarray,
        prefix_ids: list[int],
        max_new_tokens: int = 256,
    ) -> tuple[list[int], float, float]:
        a = np.ascontiguousarray(audio_f32, dtype=np.float32)
        pref = (ctypes.c_int * len(prefix_ids))(*prefix_ids)
        n = self.lib.tf_c2_transcribe(
            self._handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(a),
            pref,
            len(prefix_ids),
            int(max_new_tokens),
            self.dec_qmode,
            self.layers_per_commit,
            self.steps_per_batch,
            self._otok,
            self.MAX_OUT,
            ctypes.byref(self._ms_enc),
            ctypes.byref(self._ms_dec),
        )
        return check_cohere2_n(self, n, "tf_c2_transcribe")

    @native_call
    def transcribe_features(
        self,
        mel_f32: np.ndarray,
        prefix_ids: list[int],
        max_new_tokens: int = 256,
    ) -> tuple[list[int], float, float]:
        return cohere2_transcribe_features_core(
            self,
            mel_f32,
            prefix_ids,
            max_new_tokens,
            (self.layers_per_commit, self.steps_per_batch),
            "tf_c2_transcribe",
        )


class BareMetalCohere2:
    """Standalone zero-PyTorch / zero-MLX / zero-CoreML Cohere Transcribe 2.0 Nano engine."""

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        enc_quant: str = "fp16",
        dec_quant: str | None = None,
        profile: str = "interactive",
    ):
        self.bm = BareMetalCohere2Handle(
            model_dir, enc_quant=enc_quant, dec_quant=dec_quant, profile=profile
        )
        load_processor_audio_config(self, model_dir)
        self.tinyfused: dict[str, Any] = {
            "accelerated": True,
            "path": "tinyfused",
            "backend": "bare-metal",
            "device": self.bm.device_name,
            "profile": profile,
            "enc_quant": enc_quant,
            "dec_quant": resolve_weight_quant("cohere2", dec_quant, COHERE2_DEC_QUANT),
            "calls": {"accelerated": 0, "original": 0},
            "last_ms_enc": 0.0,
            "last_ms_dec": 0.0,
            "last_tok_s": 0.0,
        }

    @classmethod
    def from_pretrained(
        cls,
        hf_id_or_path: str | pathlib.Path = "CohereLabs/cohere-transcribe-2.0-nano",
        *,
        enc_quant: str = "fp16",
        dec_quant: str | None = None,
        profile: str = "interactive",
        cache_dir: Any = None,
    ) -> "BareMetalCohere2":
        from tinyfused_runtime._cohere2 import config_is_compatible

        mdir = _cohere2_hook._resolve_model_dir(hf_id_or_path, {"cache_dir": cache_dir})
        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        ok, reason = config_is_compatible(cfg)
        if not ok:
            raise ValueError(f"Incompatible model config: {reason}")
        return cls(mdir, enc_quant=enc_quant, dec_quant=dec_quant, profile=profile)

    def transcribe(
        self,
        audio: str | pathlib.Path | np.ndarray,
        *,
        language: str | None = "en",
        transcript_mode: str = "verbatim",
        pnc: bool = True,
        itn: bool | None = None,
        timestamps: bool | None = None,
        prompt_ids: list[int] | None = None,
        max_new_tokens: int = 256,
        chunk: bool = True,
    ) -> TranscriptionResult:
        return run_cohere2_transcribe(
            self,
            lambda ch, pids: self.bm.transcribe_pcm(
                ch, pids, max_new_tokens=max_new_tokens
            ),
            count_accelerated,
            audio,
            language=language,
            transcript_mode=transcript_mode,
            pnc=pnc,
            itn=itn,
            timestamps=timestamps,
            prompt_ids=prompt_ids,
            chunk=chunk,
            record_last_timings=True,
        )

    def close(self) -> None:
        self.bm.close()


@legacy_install("cohere2")
def install(
    *,
    enc_quant: str = "fp16",
    dec_quant: str | None = None,
    profile: str = "interactive",
    lazy_torch: bool = True,
) -> bool | None:
    """Install 1-line fail-closed drop-in on CohereAsrV2ForConditionalGeneration.from_pretrained."""
    record = {
        "backend": "bare-metal",
        "profile": profile,
        "enc_quant": enc_quant,
        "dec_quant": resolve_weight_quant("cohere2", dec_quant, COHERE2_DEC_QUANT),
    }
    return _cohere2_hook.install(
        lambda directory: BareMetalCohere2Handle(
            directory, enc_quant=enc_quant, dec_quant=dec_quant, profile=profile
        ),
        record=record,
        lazy_torch=lazy_torch,
    )


@engine_uninstall("cohere2")
def uninstall() -> None:
    """Restore the original attribute exactly; idempotent."""
    _cohere2_hook.uninstall()
