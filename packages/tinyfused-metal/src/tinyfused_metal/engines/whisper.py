#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""1-line fail-closed bare-Metal Apple Silicon drop-in for openai-whisper and faster-whisper."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _ctranslate2, _openai_whisper, _whisper_loader
from tinyfused_runtime._dropin_shared import none_if_full
from tinyfused_runtime._env import resolve_weight_quant
from tinyfused_runtime.engines import whisper as _shared

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._dropin import (
    Activation,
    InPlacePatch,
    count_accelerated,
    engine_uninstall,
    legacy_install,
    warn_load_fallback,
)
from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal._suite import bf12_stats
from tinyfused_metal.packers.whisper import PACK_VERSION, pack_to_tfw
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

HERE = Path(__file__).resolve().parent
DYLIB_PATH = HERE / "libtf_whisper_metal.dylib"

_LOCK = threading.Lock()
_ORIG_OW_LOAD: Any = None
_ORIG_FW_INIT: Any = None
_PATCHES: List[InPlacePatch] = []
_ACTIVATION = Activation()
_CONFIG: Dict[str, Any] = {}
_LAST_FALLBACK_REASON: Optional[str] = None

_BMGenResult = _shared.WhisperGenResult
_BMEncodedAudio = _shared.WhisperEncodedAudio


def _record_load_fallback(
    block: str, reason: Any, exc: BaseException | None = None
) -> str:
    return _shared.record_load_fallback(
        sys.modules[__name__], warn_load_fallback, block, reason, exc
    )


def status() -> Dict[str, Any]:
    """Return hook installation status, active config, and last load-time fallback reason."""
    return _shared.whisper_status(sys.modules[__name__])


def _fast_load_audio_16k(audio: Union[str, Path, np.ndarray]) -> np.ndarray:
    """Fast 16 kHz mono float32 loader via soundfile, falling back cleanly to ffmpeg/av."""
    return _shared.fast_load_audio_16k(audio, allow_f32=False)


_tfw_cache_path = partial(_whisper_loader.cache_path, version=PACK_VERSION)


def _ensure_tfw(source: Path, cache_dir: Path, include_q4: bool = False) -> Path:
    return _shared.ensure_whisper_tfw_core(
        _tfw_cache_path, pack_to_tfw, source, cache_dir, include_q4=include_q4
    )


class BareMetalWhisperCore(NativeCalls):
    """Thin ctypes wrapper around libtf_whisper_metal.dylib."""

    _handle_attr = "h"
    _lib: Optional[ctypes.CDLL] = None

    @classmethod
    def _get_lib(cls) -> ctypes.CDLL:
        if cls._lib is None:
            cls._lib = _shared.bind_whisper_lib(load_library("whisper"), cuda=False)
        return cls._lib

    def __init__(self, tfw_path: Path):
        self.lib = self._get_lib()
        self.tfw_path = Path(tfw_path)
        t0 = time.perf_counter()
        validate_tfw(self.tfw_path)
        self.h = self.lib.tf_wh_create(
            str(shader_path("tf_metal_common.metal", "whisper")).encode(),
            str(shader_path("tf_whisper.metal", "whisper")).encode(),
            str(shader_path("tf_transformer_dec.metal", "whisper")).encode(),
            str(self.tfw_path).encode(),
        )
        _shared.init_whisper_core(self, t0)
        self.last_mel_audio_id = 0

    @native_close
    def close(self) -> None:
        h = getattr(self, "h", None)
        if h:
            self.lib.tf_wh_destroy(h)
            self.h = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @native_call
    def bf12_stats(self) -> Dict[str, int]:
        """Matrices that ``fp16`` decodes from 12 bits without losing a bit; the others stay FP16."""
        return bf12_stats(self.lib.tf_wh_bf12_stats, self.h)

    compute_mel = _shared.whisper_core_compute_mel
    encode = _shared.whisper_core_encode_metal
    detect_language = _shared.whisper_core_detect_language
    decode = _shared.whisper_core_decode_metal


WHISPER_QUANT = {"auto": "fp16", "fp16": "fp16", "q8": "q8", "q4": "q4"}
_DEC_CODES = {"fp16": 0, "q8": 1, "q4": 2}
_LOGITS_CODES = {"fp16": 0, "q8": 1}


def _dec_mode(cfg: Dict[str, Any]) -> str:
    return resolve_weight_quant("whisper", cfg.get("dec_quant"), WHISPER_QUANT)


def _resolve_quant_codes(cfg: Dict[str, Any], n_dec: int) -> Tuple[int, int, int]:
    return _shared.resolve_quant_codes(
        cfg, n_dec, dec_mode=_dec_mode(cfg), dec_codes=_DEC_CODES, logits_codes=_LOGITS_CODES, fp16_code=0
    )


def _resolve_profile_knobs(cfg: Dict[str, Any], n_dec: int, d_model: int = 768) -> Tuple[int, int]:
    if str(cfg.get("profile", "interactive")).lower() == "throughput":
        return int(cfg.get("lpc", 0)), int(cfg.get("steps_per_batch", 16))
    return int(cfg.get("lpc", -2)), int(cfg.get("steps_per_batch", 1))


def _metal_telemetry(
    frontend: str, model_name: str, core: BareMetalWhisperCore, tfw_path: Path, cfg: Dict[str, Any]
) -> tuple[int, int, int, int, int, Dict[str, Any]]:
    dq, lq, xq = _resolve_quant_codes(cfg, core.n_dec)
    lpc, spb = _resolve_profile_knobs(cfg, core.n_dec, core.D)
    return dq, lq, xq, lpc, spb, {
        "engine": "whisper",
        "backend": "bare-metal-whisper",
        "frontend": frontend,
        "model": model_name,
        "profile": cfg.get("profile", "interactive"),
        "enc_quant": "fp16",
        "dec_quant": {0: "fp16", 1: "q8", 2: "q4_mlp_q8_attn"}[dq],
        "logits_quant": {0: "fp16", 1: "q8"}[lq],
        "xkv_quant": {0: "fp16", 1: "q8"}[xq],
        "lpc": lpc,
        "steps_per_batch": spb,
        "init_ms": round(core.init_ms, 2),
        "tfw_path": str(tfw_path),
        "calls": {"accelerated": 0, "original": 0},
        "last_fallback_reason": None,
        "total_ms_mel": 0.0,
        "total_ms_enc": 0.0,
        "total_ms_dec": 0.0,
    }


class BareMetalOpenAIWhisper(_shared.OpenAIWhisperBase):
    """Drop-in replacement for whisper.model.Whisper with lazy PyTorch fallback."""

    def __init__(
        self,
        name: str,
        pt_path: Path,
        load_kwargs: dict[str, Any],
        cfg: Dict[str, Any],
        *,
        original_loader: Any = None,
        activation: Activation | None = None,
    ) -> None:
        cache_dir = Path(cfg.get("cache_dir") or default_cache_dir("whisper"))
        tfw_path = _ensure_tfw(pt_path, cache_dir, include_q4=(_dec_mode(cfg) == "q4"))
        core = BareMetalWhisperCore(tfw_path)
        dq, lq, xq, lpc, spb, tel = _metal_telemetry("openai-whisper", name, core, tfw_path, cfg)
        self._init_openai_common(
            name=name, pt_path=pt_path, load_kwargs=load_kwargs, cfg=cfg,
            original_loader=original_loader, orig_ow_load=_ORIG_OW_LOAD, activation=activation,
            core=core, dq=dq, lq=lq, xq=xq, lpc=lpc, spb=spb, telemetry=tel,
        )

    _dispatch: _openai_whisper.WhisperBackend = _dropin
    transcribe = _openai_whisper.transcribe
    _load_audio = staticmethod(_fast_load_audio_16k)


class _BMFeatureExtractor:
    """Drop-in GPU replacement for faster_whisper.FeatureExtractor."""

    def __init__(
        self, core: BareMetalWhisperCore, base_fe: Any, telemetry: Dict[str, Any], activation: Activation
    ):
        self._core = core
        self._base = base_fe
        self._activation = activation
        self._tel = telemetry

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def __call__(
        self, waveform: np.ndarray, padding: int = 160, chunk_length: Optional[int] = None
    ) -> Any:
        if not _faster_whisper_active(self._activation) or padding != 160 or chunk_length is not None:
            return self._base(waveform, padding=padding, chunk_length=chunk_length)
        made = none_if_full(lambda: self._core.compute_mel(waveform, pad_mode=1, return_mel=True))
        if made is None:
            return self._base(waveform, padding=padding, chunk_length=chunk_length)
        self._tel["total_ms_mel"] += made[1]
        return made[2]


def _faster_whisper_active(activation: Activation) -> bool:
    return _shared.faster_whisper_active(_dropin, activation)


class _BareMetalCT2Proxy(_shared.CT2ProxyBase):
    """Drop-in replacement for ctranslate2.models.Whisper with lazy CT2 fallback."""

    _dropin = _dropin
    _multi_window = False
    _non_proxy_reason = "non_bm_encoder_output"

    def _is_active(self) -> bool:
        return _faster_whisper_active(self._activation)

    def __init__(
        self,
        model_path: str,
        core: BareMetalWhisperCore,
        hf_tokenizer: Any,
        ct2_kwargs: dict[str, Any],
        cfg: Dict[str, Any],
        telemetry: Dict[str, Any],
        activation: Activation,
    ):
        dq, lq, xq = _resolve_quant_codes(cfg, core.n_dec)
        self._lpc, spb = _resolve_profile_knobs(cfg, core.n_dec, core.D)
        self._init_ct2_base(
            model_path=model_path, core=core, hf_tokenizer=hf_tokenizer, ct2_kwargs=ct2_kwargs,
            cfg=cfg, telemetry=telemetry, activation=activation, device_name="metal",
            no_ts_defaults=(50363, 50362), no_speech_defaults=(50362, 50361),
            dq=dq, lq=lq, xq=xq, spb=spb,
        )

    def _stock_encoder_output(self, output: Any) -> Any:
        return self._stock_encode(output.mel_view) if isinstance(output, _BMEncodedAudio) else output


@legacy_install("whisper")
def install(
    profile: str = "interactive",
    dec_quant: str | None = None,
    logits_quant: str = "auto",
    xkv_quant: str = "fp16",
    lpc: Optional[int] = None,
    steps_per_batch: Optional[int] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any] | bool:
    """Install bare-Metal Apple Silicon acceleration for openai-whisper AND faster-whisper."""
    whisper, ft, import_errors = _shared.prepare_whisper_upstreams(_dropin)
    with _LOCK:
        activation = _ACTIVATION
        need_openai, need_faster = _ORIG_OW_LOAD is None, _ORIG_FW_INIT is None

    config: dict[str, Any] = {
        "profile": str(profile),
        "dec_quant": dec_quant,
        "logits_quant": str(logits_quant),
        "xkv_quant": str(xkv_quant),
        "cache_dir": str(cache_dir) if cache_dir else None,
    }
    if lpc is not None:
        config["lpc"] = int(lpc)
    if steps_per_batch is not None:
        config["steps_per_batch"] = int(steps_per_batch)

    openai_patch = openai_router = None
    if need_openai:
        openai_patch, openai_router = _shared.build_openai_patches(
            _dropin, whisper, "mps", BareMetalOpenAIWhisper, activation, lambda: _CONFIG, _record_load_fallback
        )
    faster_patches = _shared.build_faster_whisper_patches(
        _dropin, ft, need_faster=need_faster, activation=activation, is_active_fn=_faster_whisper_active,
        get_config=lambda: _CONFIG, fallback_fn=_record_load_fallback,
        ensure_tfw_fn=lambda mp, cfg: _ensure_tfw(
            mp, Path(cfg.get("cache_dir") or default_cache_dir("whisper")), include_q4=(_dec_mode(cfg) == "q4")
        ),
        core_cls=BareMetalWhisperCore, proxy_cls=_BareMetalCT2Proxy, fe_cls=_BMFeatureExtractor,
        build_telemetry_fn=lambda name, core, tfw, cfg: _metal_telemetry("faster-whisper", name, core, tfw, cfg)[5],
        default_ct2_device="cpu", require_model_bin=True, english_tok_suffix=True,
    )
    return _shared.commit_whisper_install(
        sys.modules[__name__], _dropin, activation, config, openai_patch, openai_router, faster_patches, import_errors
    )


@engine_uninstall("whisper")
def uninstall() -> None:
    """Restore original openai-whisper and faster-whisper entrypoints; idempotent."""
    _shared.uninstall_whisper(sys.modules[__name__], _dropin)
