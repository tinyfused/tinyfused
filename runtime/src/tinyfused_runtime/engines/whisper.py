# SPDX-License-Identifier: MIT
"""Shared Whisper engine & drop-in helpers across CUDA and Metal."""

from __future__ import annotations

import ctypes
import importlib
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from weakref import ReferenceType, ref

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _ctranslate2, _openai_whisper, _sound_files, _whisper_loader
from tinyfused_runtime._dropin_shared import MEMORY_FULL, none_if_full
from tinyfused_runtime._model_watch import LoadedWeights, global_hooks
from tinyfused_runtime.engines._ctypes_wrapper import CTypesABI, native_call

WHISPER_CORE_ABI = CTypesABI(
    "tf_wh",
    {
        "destroy": (["v"], None),
        "last_error": ([], "s"),
        "get_config": (["v", "i*", "i"], "i"),
        "compute_mel": (["v", "f*", "i", "i", "f*", "d*"], "i"),
        "encode": (["v", "f*", "i", "i", "i", "i", "f*", "d*"], "i"),
        "detect_language": (["v", "i", "i*", "i", "i", "i", "i", "f*", "f*"], "i"),
        "decode": (
            [
                "v", "i*", "i", "i", "i", "u8*", "i", "f", "i", "f",
                *(["i"] * 12), "i*", "i", "f*", "f*", "f*", "f*", "d*",
            ],
            "i",
        ),
    },
)

WHISPER_CUDA_ABI = CTypesABI(
    "tf_wh",
    {
        "create": (["s", "s", "s"], "v"),
        "get_bf12_stats": (["v", "i*", "i*", "i*"], "i"),
        "get_cubin_paths": (["v", "s", "i", "s", "i"], "i"),
        "numpy_power": (["v", "v", "i", "v", "v"], "i"),
        "log_scale": (["v", "z"], "i"),
        "encode_device": (["v", "v", "i", "v", "i", "i", "i", "v", "d*"], "i"),
        "read_encoding": (["v", "v"], "i"),
        "reserve_windows": (["v", "i", "i"], "i"),
        "hold_window": (["v", "i"], "i"),
        "decode_windows": (
            [
                "v", "i", "i*", "i", "i*", "i", "u8*", "i", "f", "f",
                *(["i"] * 12), "i*", "i", "i*", "f*", "f*", "f*", "d*",
            ],
            "i",
        ),
    },
)

WHISPER_METAL_ABI = CTypesABI("tf_wh", {"create": (["s", "s", "s", "s"], "v")})


def bind_whisper_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_wh_*`` ctypes signatures for CUDA or Metal Whisper."""
    WHISPER_CORE_ABI.bind(lib)
    return (WHISPER_CUDA_ABI if cuda else WHISPER_METAL_ABI).bind(lib)


def init_whisper_core(core: Any, t0: float) -> None:
    """Verify ``tf_wh_create`` handle and load Whisper model geometry."""
    if not core.h:
        raise RuntimeError(f"tf_wh_create failed: {core.lib.tf_wh_last_error().decode()}")
    core.init_ms = (time.perf_counter() - t0) * 1000.0
    cfg = (ctypes.c_int * 10)()
    core.lib.tf_wh_get_config(core.h, cfg, 10)
    (
        core.n_mels,
        core.n_audio_ctx,
        core.D,
        core.H,
        core.n_enc,
        core.vocab,
        core.n_text_ctx,
        core.n_dec,
        core.d_ff,
        core.has_q4,
    ) = list(cfg)
    core._lock = core._call_lock
    core._out_buf = np.empty(448, dtype=np.int32)
    core.last_mel_frames = 0


@native_call
def whisper_core_compute_mel(
    self: Any, audio: np.ndarray, pad_mode: int = 1, return_mel: bool = False
) -> Any:
    audio_c = np.ascontiguousarray(audio, dtype=np.float32)
    right_pad = 480000 if pad_mode == 0 else 160
    expected_frames = (int(audio_c.shape[0]) + right_pad) // 160
    mel_out = (
        np.empty((self.n_mels, expected_frames), dtype=np.float32)
        if return_mel
        else None
    )
    ms = ctypes.c_double(0.0)
    nf = self.lib.tf_wh_compute_mel(
        self.h,
        audio_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(audio_c.shape[0]),
        int(pad_mode),
        mel_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if mel_out is not None
        else None,
        ctypes.byref(ms),
    )
    if nf < 0:
        raise RuntimeError(self.lib.tf_wh_last_error().decode())
    self.last_mel_frames = int(nf)
    if return_mel:
        return int(nf), float(ms.value), mel_out
    return int(nf), float(ms.value)


def _whisper_core_encode_impl(
    core: Any,
    mel_3000: Optional[np.ndarray],
    seek: int,
    valid_len: int,
    mode_arg: int,
    xkv_q8: int,
    return_enc: bool,
) -> Any:
    ms = ctypes.c_double(0.0)
    mel_ptr = None
    if mel_3000 is not None:
        mel_c = np.ascontiguousarray(mel_3000, dtype=np.float32)
        mel_ptr = mel_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    enc_out = (
        np.empty((core.n_audio_ctx, core.D), dtype=np.float32) if return_enc else None
    )
    rc = core.lib.tf_wh_encode(
        core.h,
        mel_ptr,
        int(seek),
        int(valid_len),
        int(mode_arg),
        int(xkv_q8),
        enc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if enc_out is not None
        else None,
        ctypes.byref(ms),
    )
    if rc < 0:
        raise RuntimeError(core.lib.tf_wh_last_error().decode())
    if return_enc:
        return float(ms.value), enc_out
    return float(ms.value)


@native_call
def whisper_core_encode_cuda(
    self: Any,
    mel_3000: Optional[np.ndarray],
    seek: int = 0,
    valid_len: int = 0,
    use_cuda_graph: int = 1,
    xkv_q8: int = 0,
    return_enc: bool = False,
) -> Any:
    return _whisper_core_encode_impl(self, mel_3000, seek, valid_len, use_cuda_graph, xkv_q8, return_enc)


@native_call
def whisper_core_encode_metal(
    self: Any, mel_3000: Optional[np.ndarray], seek: int, valid_len: int, lpc: int, xkv_q8: int, return_enc: bool = False
) -> Any:
    return _whisper_core_encode_impl(self, mel_3000, seek, valid_len, lpc, xkv_q8, return_enc)


def _whisper_core_decode_impl(
    core: Any,
    prompt: Sequence[int],
    sot_index: int,
    no_speech_id: int,
    suppress_mask: Optional[np.ndarray],
    beam_size: int,
    patience: float,
    length_penalty: float,
    max_new_tokens: int,
    eot_id: int,
    no_ts_id: int,
    ts_begin_id: int,
    blank_tok_id: int,
    use_ts_rules: bool,
    suppress_blank: bool,
    max_init_ts: int,
    dec_qmode: int,
    logits_qmode: int,
    xkv_q8: int,
    steps_per_batch: int,
    return_first_logits: bool,
    openai_candidates: int,
) -> Any:
    p_arr = np.ascontiguousarray(prompt, dtype=np.int32)
    sup_ptr = None
    if suppress_mask is not None:
        sup_c = np.ascontiguousarray(suppress_mask, dtype=np.uint8)
        sup_ptr = sup_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    first_logits = (
        np.empty(core.vocab, dtype=np.float32) if return_first_logits else None
    )
    cum_lp, norm_sc, nsp = ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0)
    ms = ctypes.c_double(0.0)
    n_out = core.lib.tf_wh_decode(
        core.h,
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(p_arr),
        int(sot_index),
        int(no_speech_id),
        sup_ptr,
        int(beam_size),
        float(patience),
        int(openai_candidates),
        float(length_penalty),
        int(max_new_tokens),
        int(eot_id),
        int(no_ts_id),
        int(ts_begin_id),
        int(blank_tok_id),
        1 if use_ts_rules else 0,
        1 if suppress_blank else 0,
        int(max_init_ts),
        int(dec_qmode),
        int(logits_qmode),
        int(xkv_q8),
        int(steps_per_batch),
        core._out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(core._out_buf),
        ctypes.byref(cum_lp),
        ctypes.byref(norm_sc),
        ctypes.byref(nsp),
        first_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        if first_logits is not None
        else None,
        ctypes.byref(ms),
    )
    if n_out < 0:
        raise RuntimeError(core.lib.tf_wh_last_error().decode())
    base = (
        core._out_buf[:n_out].tolist(),
        float(cum_lp.value),
        float(norm_sc.value),
        float(nsp.value),
        float(ms.value),
    )
    return (*base, first_logits) if return_first_logits else base


@native_call
def whisper_core_decode_cuda(
    self: Any,
    prompt: Sequence[int],
    sot_index: int,
    no_speech_id: int,
    suppress_mask: Optional[np.ndarray],
    beam_size: int,
    patience: float,
    length_penalty: float,
    max_new_tokens: int,
    eot_id: int,
    no_ts_id: int,
    ts_begin_id: int,
    blank_tok_id: int,
    use_ts_rules: bool,
    suppress_blank: bool,
    max_init_ts: int,
    dec_qmode: int,
    logits_qmode: int,
    xkv_q8: int,
    steps_per_batch: int = 1,
    return_first_logits: bool = False,
    openai_candidates: int = 0,
) -> Any:
    """Decode one window: greedy for one beam, else a beam search under one of two rules."""
    return _whisper_core_decode_impl(
        self,
        prompt,
        sot_index,
        no_speech_id,
        suppress_mask,
        beam_size,
        patience,
        length_penalty,
        max_new_tokens,
        eot_id,
        no_ts_id,
        ts_begin_id,
        blank_tok_id,
        use_ts_rules,
        suppress_blank,
        max_init_ts,
        dec_qmode,
        logits_qmode,
        xkv_q8,
        steps_per_batch,
        return_first_logits,
        openai_candidates,
    )


@native_call
def whisper_core_decode_metal(
    self: Any,
    prompt: Sequence[int],
    sot_index: int,
    no_speech_id: int,
    suppress_mask: Optional[np.ndarray],
    beam_size: int,
    patience: float,
    length_penalty: float,
    max_new_tokens: int,
    eot_id: int,
    no_ts_id: int,
    ts_begin_id: int,
    blank_tok_id: int,
    use_ts_rules: bool,
    suppress_blank: bool,
    max_init_ts: int,
    dec_qmode: int,
    logits_qmode: int,
    xkv_q8: int,
    steps_per_batch: int,
    openai_candidates: int = 0,
) -> Tuple[List[int], float, float, float, float]:
    """Decode one window: greedy for one beam, else a beam search under one of two rules."""
    return _whisper_core_decode_impl(
        self,
        prompt,
        sot_index,
        no_speech_id,
        suppress_mask,
        beam_size,
        patience,
        length_penalty,
        max_new_tokens,
        eot_id,
        no_ts_id,
        ts_begin_id,
        blank_tok_id,
        use_ts_rules,
        suppress_blank,
        max_init_ts,
        dec_qmode,
        logits_qmode,
        xkv_q8,
        steps_per_batch,
        False,
        openai_candidates,
    )


def fast_load_audio_16k(
    audio: Union[str, Path, np.ndarray], *, allow_f32: bool = False
) -> np.ndarray:
    """Fast 16 kHz mono float32 loader via soundfile, falling back cleanly to ffmpeg/av."""
    if isinstance(audio, np.ndarray):
        return np.ascontiguousarray(audio, dtype=np.float32)
    path = str(audio)
    if allow_f32 and path.endswith(".f32"):
        return np.fromfile(path, dtype=np.float32)
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        info = sf.info(path)
        if info.samplerate == 16000 and info.channels == 1:
            data, _ = sf.read(path, dtype="float32", always_2d=False)
            return np.ascontiguousarray(data, dtype=np.float32)
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        import whisper.audio as wa  # type: ignore[import-not-found]

        return np.ascontiguousarray(wa.load_audio(path), dtype=np.float32)
    except Exception:
        from faster_whisper.audio import decode_audio  # type: ignore[import-not-found]

        return np.ascontiguousarray(
            decode_audio(path, sampling_rate=16000), dtype=np.float32
        )


def resolve_quant_codes(
    cfg: Dict[str, Any],
    n_dec: int,
    *,
    dec_mode: str,
    dec_codes: Dict[str, int],
    logits_codes: Dict[str, int],
    fp16_code: int,
) -> Tuple[int, int, int]:
    dq = dec_codes[dec_mode]
    lq_s = str(cfg.get("logits_quant", "auto")).lower()
    if lq_s == "auto":
        lq = fp16_code if (n_dec >= 8 or dq == fp16_code) else dec_codes["q8"]
    elif lq_s in logits_codes:
        lq = logits_codes[lq_s]
    else:
        raise ValueError(
            f"whisper logits_quant must be auto or one of {sorted(logits_codes)}, not {lq_s!r}"
        )
    xq = 1 if str(cfg.get("xkv_quant", "fp16")).lower() == "q8" else 0
    return dq, lq, xq


@native_call
def whisper_core_detect_language(
    self: Any,
    sot_id: int,
    lang_ids: Sequence[int],
    dec_qmode: int,
    logits_qmode: int,
    xkv_q8: int,
) -> np.ndarray:
    lids = np.ascontiguousarray(lang_ids, dtype=np.int32)
    probs = np.empty(len(lids), dtype=np.float32)
    rc = self.lib.tf_wh_detect_language(
        self.h,
        int(sot_id),
        lids.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        len(lids),
        int(dec_qmode),
        int(logits_qmode),
        int(xkv_q8),
        probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        None,
    )
    if rc < 0:
        raise RuntimeError(self.lib.tf_wh_last_error().decode())
    return probs


class OpenAIWhisperBase:
    """Shared base for openai-whisper drop-in wrappers with lazy PyTorch fallback."""

    _stock_model: Any = None
    _loaded: Any = None

    def _init_openai_common(
        self,
        *,
        name: str,
        pt_path: Path,
        load_kwargs: dict[str, Any],
        cfg: Dict[str, Any],
        original_loader: Any,
        orig_ow_load: Any,
        activation: Any,
        core: Any,
        dq: int,
        lq: int,
        xq: int,
        lpc: int,
        spb: int,
        telemetry: Dict[str, Any],
    ) -> None:
        import whisper.model as wm  # type: ignore[import-not-found]

        self._name = name
        self._pt_path = pt_path
        self._load_kwargs = dict(load_kwargs)
        self._cfg = dict(cfg)
        if original_loader is None:
            original_loader = (
                orig_ow_load or importlib.import_module("whisper").load_model
            )
        self._original_loader = original_loader
        self._activation = activation
        self._core = core
        self.dims = wm.ModelDimensions(
            n_mels=core.n_mels,
            n_audio_ctx=core.n_audio_ctx,
            n_audio_state=core.D,
            n_audio_head=core.H,
            n_audio_layer=core.n_enc,
            n_vocab=core.vocab,
            n_text_ctx=core.n_text_ctx,
            n_text_state=core.D,
            n_text_head=core.H,
            n_text_layer=core.n_dec,
        )
        self.is_multilingual = self.dims.n_vocab >= 51865
        self.num_languages = self.dims.n_vocab - 51765 - int(self.is_multilingual)
        self._dq, self._lq, self._xq = dq, lq, xq
        self._lpc, self._spb = lpc, spb
        self.tinyfused = telemetry

    def _get_stock(self) -> Any:
        if self._stock_model is None:
            stock = self._original_loader(self._name, **self._load_kwargs)
            if callable(getattr(stock, "parameters", None)):
                self._loaded = LoadedWeights(stock)
            self._stock_model = stock
        return self._stock_model

    def _changed(self) -> bool:
        """Tell whether the program changed the model of PyTorch, which it gets with the first attribute."""
        if self._loaded is None:
            return global_hooks()  # they see each layer, and here no layer runs
        return not self._loaded.same(self._stock_model)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._get_stock()(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._get_stock(), item)

    def __setattr__(self, item: str, value: Any) -> None:
        if item in ("encoder", "decoder"):
            setattr(self._get_stock(), item, value)
        else:
            super().__setattr__(item, value)


@dataclass
class WhisperGenResult:
    sequences_ids: List[List[int]]
    scores: List[float]
    no_speech_prob: float


class WhisperEncodedAudio:
    """Hold the features needed to restore this encoding or delegate to CT2."""

    def __init__(self, core: Any, mel_view: np.ndarray):
        self.core = core
        self.mel_view = mel_view
        self.states: Optional[np.ndarray] = None


def record_load_fallback(
    mod: Any, warn_fn: Callable[..., str], block: str, reason: Any, exc: BaseException | None = None
) -> str:
    detail = f"{type(exc).__name__}: {exc}" if exc is not None else ""
    recorded = warn_fn(block, reason, detail)
    mod._LAST_FALLBACK_REASON = recorded
    return recorded


def whisper_status(mod: Any) -> Dict[str, Any]:
    with mod._LOCK:
        return {
            "installed": bool(mod._PATCHES),
            "config": dict(mod._CONFIG),
            "last_fallback_reason": mod._LAST_FALLBACK_REASON,
        }


def faster_whisper_active(dropin: Any, activation: Any) -> bool:
    return activation.active and dropin._eligible(
        ("whisper", "faster-whisper"), "faster_whisper"
    )


class CT2ProxyBase:
    """Shared base for ctranslate2.models.Whisper drop-in proxies."""

    _dropin: Any
    _multi_window: bool = False
    _lpc: int = 1

    def _init_ct2_base(
        self,
        *,
        model_path: str,
        core: Any,
        hf_tokenizer: Any,
        ct2_kwargs: dict[str, Any],
        cfg: Dict[str, Any],
        telemetry: Dict[str, Any],
        activation: Any,
        device_name: str,
        no_ts_defaults: Tuple[int, int],
        no_speech_defaults: Tuple[int, int],
        dq: int,
        lq: int,
        xq: int,
        spb: int,
    ) -> None:
        self._model_path = model_path
        self._core = core
        self._hf_tok = hf_tokenizer
        self._ct2_kwargs = dict(ct2_kwargs)
        self._cfg = dict(cfg)
        self._tel = telemetry
        self._ct2_real = None
        self._encoding: ReferenceType[WhisperEncodedAudio] | None = None
        self._encoded_window = 0
        self._detected_mel: np.ndarray | None = None
        self._activation = activation
        self.device = device_name
        self.device_index = [0]
        self.n_mels = core.n_mels
        self.is_multilingual = core.vocab >= 51865

        cfg_file = Path(model_path) / "config.json"
        ct2_cfg = (
            json.loads(cfg_file.read_text(encoding="utf-8"))
            if cfg_file.exists()
            else {}
        )
        self._suppress_ids: List[int] = list(ct2_cfg.get("suppress_ids", []))
        self._suppress_ids_begin: List[int] = list(
            ct2_cfg.get("suppress_ids_begin", [220, 50257])
        )
        self._lang_ids: List[int] = list(ct2_cfg.get("lang_ids", []))

        self._sot_id = self._tok_id("<|startoftranscript|>", 50258)
        self._eot_id = self._tok_id("<|endoftext|>", 50257)
        no_ts_def = no_ts_defaults[0] if self.n_mels == 128 else no_ts_defaults[1]
        self._no_ts_id = self._tok_id("<|notimestamps|>", no_ts_def)
        self._ts_begin_id = self._tok_id("<|0.00|>", self._no_ts_id + 1)
        no_sp_def = (
            no_speech_defaults[0] if self.n_mels == 128 else no_speech_defaults[1]
        )
        self._no_speech_id = self._tok_id(
            "<|nospeech|>", self._tok_id("<|nocaptions|>", no_sp_def)
        )
        self._blank_id = (
            self._suppress_ids_begin[0] if self._suppress_ids_begin else 220
        )
        self._lang_strs = [self._hf_tok.id_to_token(lid) for lid in self._lang_ids]
        self._dq, self._lq, self._xq = dq, lq, xq
        self._spb = spb

    def _tok_id(self, s: str, default: int) -> int:
        tid = self._hf_tok.token_to_id(s)
        return int(tid) if tid is not None else default

    def _get_real_ct2(self) -> Any:
        if self._ct2_real is None:
            import ctranslate2  # type: ignore[import-not-found]

            self._ct2_real = ctranslate2.models.Whisper(
                self._model_path, **self._ct2_kwargs
            )
        return self._ct2_real

    def _stock_encode(self, features: Any, to_cpu: bool = False) -> Any:
        if isinstance(features, np.ndarray):
            if features.shape[-1] < 3000:
                padding = [(0, 0)] * features.ndim
                padding[-1] = (0, 3000 - features.shape[-1])
                features = np.pad(features, padding)
            if features.ndim == 2:
                features = features[None]
            transcribe = importlib.import_module("faster_whisper.transcribe")
            features = transcribe.get_ctranslate2_storage(features)
        return self._get_real_ct2().encode(features, to_cpu=to_cpu)

    def _ensure_encoding(self, output: WhisperEncodedAudio, window: int = 0) -> None:
        # The core holds one encoding. This method runs with the core lock held.
        detected, self._detected_mel = self._detected_mel, None
        if (
            self._encoding is not None
            and self._encoding() is output
            and (not self._multi_window or self._encoded_window == window)
        ):
            return
        mel = output.mel_view[window] if self._multi_window else output.mel_view
        self._encoding = None
        if detected is None or not np.array_equal(mel, detected):
            self._tel["total_ms_enc"] += self._core.encode(
                mel, 0, 3000, self._lpc, self._xq
            )
        self._encoding = ref(output)
        self._encoded_window = window

    def _is_active(self) -> bool:
        return faster_whisper_active(self._dropin, self._activation)

    def encode(self, features: Any, to_cpu: bool = False) -> Any:
        if not self._is_active():
            return self._stock_encode(features, to_cpu=to_cpu)
        arr = np.asarray(features)
        if self._multi_window:
            if arr.ndim == 2:
                arr = arr[None]
            if arr.shape[1:] != (self.n_mels, 3000) or not arr.shape[0]:
                return self._stock_encode(features, to_cpu=to_cpu)
        else:
            if arr.shape == (1, self.n_mels, 3000):
                arr = arr[0]
            if arr.shape != (self.n_mels, 3000):
                return self._stock_encode(features, to_cpu=to_cpu)
        output = WhisperEncodedAudio(
            self._core, np.array(arr, dtype=np.float32, order="C", copy=True)
        )

        def attempt() -> WhisperEncodedAudio:
            with self._core._lock:
                self._ensure_encoding(output)
            return output

        return self._dropin.or_original(self._tel, attempt, lambda: self._stock_encode(features, to_cpu=to_cpu))

    def detect_language(self, encoder_output: Any) -> Any:
        if (
            not self._is_active()
            or not isinstance(encoder_output, WhisperEncodedAudio)
            or encoder_output.core is not self._core
        ):
            return self._get_real_ct2().detect_language(
                self._stock_encoder_output(encoder_output)
            )
        return self._dropin.or_original(
            self._tel,
            lambda: self._detected(encoder_output),
            lambda: self._get_real_ct2().detect_language(self._stock_encoder_output(encoder_output)),
        )

    def _detected(self, encoder_output: WhisperEncodedAudio) -> Any:
        found = []
        n_win = len(encoder_output.mel_view) if self._multi_window else 1
        with self._core._lock:
            for window in range(n_win):
                self._ensure_encoding(encoder_output, window)
                probs = self._core.detect_language(
                    self._sot_id, self._lang_ids, self._dq, self._lq, self._xq
                )
                pairs = list(zip(self._lang_strs, map(float, probs)))
                pairs.sort(key=lambda x: x[1], reverse=True)
                found.append(pairs)
            # faster-whisper now encodes this window a second time, to read it.
            self._detected_mel = (
                encoder_output.mel_view[self._encoded_window]
                if self._multi_window
                else encoder_output.mel_view
            )
        return found

    def _common_generate_reason(
        self,
        encoder_output: Any,
        prompts: List[List[int]],
        *,
        beam_size: int,
        sampling_topk: int,
        sampling_temperature: float,
        num_hypotheses: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        limit_reason: Optional[str],
        extra: Dict[str, Any],
        non_proxy_reason: str,
    ) -> Optional[str]:
        if not self._is_active():
            return "inactive"
        if not isinstance(encoder_output, WhisperEncodedAudio) or encoder_output.core is not self._core:
            return non_proxy_reason
        if self._multi_window:
            if len(prompts) != len(encoder_output.mel_view):
                return f"{len(prompts)} prompts"
            if len({len(p) for p in prompts}) != 1:
                return "prompts of several lengths"
            if len({p[-1:] == [self._no_ts_id] for p in prompts}) != 1:
                return "prompts with and without timestamps"
        elif len(prompts) != 1:
            return f"batch={len(prompts)}"
        if not 1 <= beam_size <= 8:
            return f"beam_size={beam_size}"
        if self._multi_window:
            if sampling_topk != 1 or num_hypotheses != 1:
                return "sampling"
            if repetition_penalty != 1.0 or no_repeat_ngram_size != 0:
                return "penalty"
            if any(map(self._has_prefix, prompts)):
                return "prefix"
        else:
            if (sampling_topk, sampling_temperature, num_hypotheses) != (1, 1.0, 1):
                return f"sampling(topk={sampling_topk},temp={sampling_temperature},nhyp={num_hypotheses})"
            if repetition_penalty != 1.0:
                return f"repetition_penalty={repetition_penalty}"
            if no_repeat_ngram_size != 0:
                return f"no_repeat_ngram_size={no_repeat_ngram_size}"
            if self._has_prefix(prompts[0]):
                return "prefix"
        return limit_reason or (f"options {sorted(extra)}" if extra else None)

    def _delegate_generate(
        self,
        reason: str,
        encoder_output: Any,
        prompts: List[List[int]],
        *,
        beam_size: int,
        patience: float,
        length_penalty: float,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        max_length: int,
        return_scores: bool,
        return_no_speech_prob: bool,
        suppress_blank: bool,
        suppress_tokens: Optional[Sequence[int]],
        max_initial_timestamp_index: int,
        sampling_topk: int,
        sampling_temperature: float,
        num_hypotheses: int,
        extra: Dict[str, Any],
    ) -> Any:
        self._dropin.note_delegation(self._tel, reason)
        return self._get_real_ct2().generate(
            self._stock_encoder_output(encoder_output),
            prompts,
            beam_size=beam_size,
            patience=patience,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_length=max_length,
            return_scores=return_scores,
            return_no_speech_prob=return_no_speech_prob,
            suppress_blank=suppress_blank,
            suppress_tokens=None if suppress_tokens is None else list(suppress_tokens),
            max_initial_timestamp_index=max_initial_timestamp_index,
            sampling_topk=sampling_topk,
            sampling_temperature=sampling_temperature,
            num_hypotheses=num_hypotheses,
            **extra,
        )

    def _has_prefix(self, prompt: List[int]) -> bool:
        """Tokens after the start sequence (sot, language, task, no-timestamps)."""
        if self._sot_id not in prompt:
            return False
        i = prompt.index(self._sot_id) + 1
        while i < len(prompt) and self._eot_id <= prompt[i] < self._ts_begin_id:
            i += 1
        return i < len(prompt)

    def _build_suppress_mask(
        self, suppress_tokens: Optional[Sequence[int]]
    ) -> np.ndarray:
        vocab = self._core.vocab
        sup_mask = np.zeros(vocab, dtype=np.uint8)
        if suppress_tokens is None:
            return sup_mask
        for tid in suppress_tokens:
            if tid == -1:
                for sid in self._suppress_ids:
                    if 0 <= sid < vocab:
                        sup_mask[sid] = 1
            elif 0 <= tid < vocab:
                sup_mask[tid] = 1
        return sup_mask

    def align(self, encoder_output: Any, *args: Any, **kwargs: Any) -> Any:
        self._dropin.note_delegation(self._tel, "align(word_timestamps)")
        return self._get_real_ct2().align(
            self._stock_encoder_output(encoder_output), *args, **kwargs
        )

    _non_proxy_reason = "non_proxy_encoder_output"
    _use_sampling_temperature = True

    def _decode_prompts(
        self,
        encoder_output: Any,
        prompts: List[List[int]],
        beam_size: int,
        search: tuple[Any, ...],
    ) -> list[WhisperGenResult]:
        del beam_size
        prompt = list(prompts[0])
        sot_idx = prompt.index(self._sot_id) if self._sot_id in prompt else 0
        with self._core._lock:
            self._ensure_encoding(encoder_output)
            tokens, _cum_lp, norm_score, nsp, ms_d = self._core.decode(
                prompt, sot_idx, self._no_speech_id, *search
            )
        self._tel["total_ms_dec"] += ms_d
        return [WhisperGenResult(sequences_ids=[tokens], scores=[norm_score], no_speech_prob=nsp)]

    def generate(
        self,
        encoder_output: Any,
        prompts: List[List[int]],
        *,
        beam_size: int = 5,
        patience: float = 1.0,
        length_penalty: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        max_length: int = 448,
        return_scores: bool = True,
        return_no_speech_prob: bool = True,
        suppress_blank: bool = True,
        suppress_tokens: Optional[Sequence[int]] = (-1,),
        max_initial_timestamp_index: int = 50,
        sampling_topk: int = 1,
        sampling_temperature: float = 1.0,
        num_hypotheses: int = 1,
        **extra: Any,
    ) -> Any:
        max_prompt = max(map(len, prompts), default=1)
        max_new, limit_reason = _ctranslate2.search_limits(
            beam_size, patience, length_penalty, max_length, max_prompt, self._core.n_text_ctx
        )
        reason = self._common_generate_reason(
            encoder_output,
            prompts,
            beam_size=beam_size,
            sampling_topk=sampling_topk,
            sampling_temperature=sampling_temperature if self._use_sampling_temperature else 1.0,
            num_hypotheses=num_hypotheses,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            limit_reason=limit_reason,
            extra=extra,
            non_proxy_reason=self._non_proxy_reason,
        )

        def original(reason: str) -> Any:
            return self._delegate_generate(
                reason,
                encoder_output,
                prompts,
                beam_size=beam_size,
                patience=patience,
                length_penalty=length_penalty,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                max_length=max_length,
                return_scores=return_scores,
                return_no_speech_prob=return_no_speech_prob,
                suppress_blank=suppress_blank,
                suppress_tokens=suppress_tokens,
                max_initial_timestamp_index=max_initial_timestamp_index,
                sampling_topk=sampling_topk,
                sampling_temperature=sampling_temperature,
                num_hypotheses=num_hypotheses,
                extra=extra,
            )

        if reason is not None:
            return original(reason)
        search = (
            self._build_suppress_mask(suppress_tokens),
            beam_size,
            patience,
            length_penalty,
            max_new,
            self._eot_id,
            self._no_ts_id,
            self._ts_begin_id,
            self._blank_id,
            prompts[0][-1:] != [self._no_ts_id],
            suppress_blank,
            max_initial_timestamp_index,
            self._dq,
            self._lq,
            self._xq,
            self._spb,
        )
        results = none_if_full(lambda: self._decode_prompts(encoder_output, prompts, beam_size, search))
        if results is None:
            return original(MEMORY_FULL)
        self._dropin.count_accelerated(self._tel)
        return results


def prepare_whisper_upstreams(dropin: Any) -> tuple[Any, Any, List[ImportError]]:
    whisper: Any = None
    ft: Any = None
    import_errors: List[ImportError] = []
    if dropin.available_tested_upstream("whisper", ("whisper", "openai-whisper")):
        try:
            whisper = dropin._prepare_module("whisper")
        except ImportError as exc:
            import_errors.append(exc)
    if dropin.available_tested_upstream("faster_whisper", ("whisper", "faster-whisper")):
        try:
            ft = dropin._prepare_module("faster_whisper.transcribe")
        except ImportError as exc:
            ft = None
            import_errors.append(exc)
    return whisper, ft, import_errors


def build_openai_patches(
    dropin: Any,
    whisper: Any,
    device_name: str,
    wrapper_cls: Any,
    activation: Any,
    get_config: Callable[[], Dict[str, Any]],
    fallback: Callable[..., str],
) -> tuple[Any, Any]:
    if (
        not dropin.ordinary_owner(whisper)
        or dropin._target_export(whisper, "load_model") is None
    ):
        return None, None
    make_load = _whisper_loader.factory(
        whisper,
        device_name,
        wrapper_cls,
        activation=activation,
        eligible=dropin._eligible,
        config=get_config,
        fallback=fallback,
    )
    patch = dropin.InPlacePatch(whisper, "load_model", make_load, deferred=True)
    router = None
    module = sys.modules.get("whisper.transcribe")
    if module is not None and dropin.InPlacePatch.supports(module, "transcribe"):
        route = _openai_whisper.route_module_transcribe(wrapper_cls)
        router = dropin.InPlacePatch(module, "transcribe", route, deferred=True)
    return patch, router


def make_fw_encode_factory(proxy_cls: type) -> Callable[[Any], Any]:
    def _make_fw_encode(orig_fw_encode: Any) -> Any:
        def _patched_fw_encode(self: Any, features: Any) -> Any:
            if isinstance(self.model, proxy_cls):
                return self.model.encode(features, to_cpu=False)
            return orig_fw_encode(self, features)

        return _patched_fw_encode

    return _make_fw_encode


def _load_fw_tokenizer(mp: Path, core: Any, *, english_suffix: bool) -> Any:
    tokenizers = importlib.import_module("tokenizers")
    tok_file = mp / "tokenizer.json"
    if tok_file.is_file():
        return tokenizers.Tokenizer.from_file(str(tok_file))
    suffix = ".en" if (english_suffix and core.vocab < 51865) else ""
    return tokenizers.Tokenizer.from_pretrained("openai/whisper-tiny" + suffix)


def _attach_fw_attributes(
    inst: Any,
    ft: Any,
    model_path: str,
    core: Any,
    ct2_kwargs: dict[str, Any],
    cfg: Dict[str, Any],
    proxy_cls: type,
    fe_cls: type,
    activation: Any,
) -> None:
    inst.model = proxy_cls(
        model_path,
        core,
        inst.hf_tokenizer,
        ct2_kwargs,
        cfg,
        inst.tinyfused,
        activation,
    )
    inst.feat_kwargs = inst._get_feature_kwargs(model_path, None)
    base_fe = ft.FeatureExtractor(**inst.feat_kwargs)
    inst.feature_extractor = fe_cls(core, base_fe, inst.tinyfused, activation)
    inst.input_stride = 2
    inst.num_samples_per_token = inst.feature_extractor.hop_length * inst.input_stride
    inst.frames_per_second = (
        inst.feature_extractor.sampling_rate // inst.feature_extractor.hop_length
    )
    inst.tokens_per_second = (
        inst.feature_extractor.sampling_rate // inst.num_samples_per_token
    )
    inst.time_precision = 0.02
    inst.max_length = 448


def make_fw_init_factory(
    ft: Any,
    *,
    activation: Any,
    is_active_fn: Callable[[Any], bool],
    get_config: Callable[[], Dict[str, Any]],
    fallback_fn: Callable[..., str],
    ensure_tfw_fn: Callable[[Path, Dict[str, Any]], Path],
    core_cls: type,
    proxy_cls: type,
    fe_cls: type,
    build_telemetry_fn: Callable[[str, Any, Path, Dict[str, Any]], Dict[str, Any]],
    default_ct2_device: str,
    require_model_bin: bool = False,
    english_tok_suffix: bool = False,
) -> Callable[[Any], Any]:
    from tinyfused_runtime import Reason

    def _make_fw_init(orig_fw_init: Any) -> Any:
        def _patched_fw_init(
            self: Any,
            model_size_or_path: str,
            device: str = "auto",
            device_index: Any = 0,
            compute_type: str = "default",
            cpu_threads: int = 0,
            num_workers: int = 1,
            download_root: Any = None,
            local_files_only: bool = False,
            files: Any = None,
            revision: Any = None,
            use_auth_token: Any = None,
            **model_kwargs: Any,
        ) -> Any:
            call_kw = dict(
                device=device,
                device_index=device_index,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                num_workers=num_workers,
                download_root=download_root,
                local_files_only=local_files_only,
                files=files,
                revision=revision,
                use_auth_token=use_auth_token,
                **model_kwargs,
            )
            if not is_active_fn(activation) or files is not None:
                return orig_fw_init(self, model_size_or_path, **call_kw)
            try:
                self.logger = ft.get_logger()
                model_path = (
                    model_size_or_path
                    if os.path.isdir(model_size_or_path)
                    else ft.download_model(
                        model_size_or_path,
                        local_files_only=local_files_only,
                        cache_dir=download_root,
                        revision=revision,
                        use_auth_token=use_auth_token,
                    )
                )
                mp = Path(model_path)
                if require_model_bin and not (mp / "model.bin").exists():
                    raise FileNotFoundError(f"No model.bin in {mp}")
                cfg = get_config()
                tfw_path = ensure_tfw_fn(mp, cfg)
                core = core_cls(tfw_path)
                self.hf_tokenizer = _load_fw_tokenizer(
                    mp, core, english_suffix=english_tok_suffix
                )
                self.tinyfused = build_telemetry_fn(
                    str(model_size_or_path), core, tfw_path, cfg
                )
                ct2_kwargs = dict(
                    device=default_ct2_device if device == "auto" else device,
                    device_index=device_index,
                    compute_type=compute_type,
                    intra_threads=cpu_threads,
                    inter_threads=num_workers,
                    **model_kwargs,
                )
                _attach_fw_attributes(
                    self, ft, model_path, core, ct2_kwargs, cfg, proxy_cls, fe_cls, activation
                )
            except Exception as exc:
                fallback_fn("faster-whisper", Reason.BACKEND_ERROR, exc)
                return orig_fw_init(self, model_size_or_path, **call_kw)

        return _patched_fw_init

    return _make_fw_init


def _collect_planned_patches(
    mod: Any,
    openai_patch: Any,
    openai_router: Any,
    faster_patches: Sequence[Any],
) -> list[Any]:
    planned: list[Any] = []
    if openai_patch is not None and mod._ORIG_OW_LOAD is None:
        planned.append(openai_patch)
        if openai_router is not None:
            planned.append(openai_router)
    if mod._ORIG_FW_INIT is None:
        planned.extend(faster_patches)
    return planned


def _publish_whisper_patches(
    mod: Any,
    dropin: Any,
    config: Dict[str, Any],
    planned: list[Any],
    openai_patch: Any,
    faster_patches: Sequence[Any],
) -> Dict[str, Any]:
    previous, mod._CONFIG = mod._CONFIG, config
    dropin.retain_displaced(previous)
    try:
        dropin.publish_patches(mod._PATCHES, planned)
    except Exception:
        mod._CONFIG = previous
        raise
    if openai_patch is not None and mod._ORIG_OW_LOAD is None:
        mod._ORIG_OW_LOAD = openai_patch.original
    if faster_patches and mod._ORIG_FW_INIT is None:
        mod._ORIG_FW_INIT = faster_patches[-1].original
    return dict(config)


def commit_whisper_install(
    mod: Any,
    dropin: Any,
    activation: Any,
    config: Dict[str, Any],
    openai_patch: Any,
    openai_router: Any,
    faster_patches: Sequence[Any],
    import_errors: List[ImportError],
) -> Dict[str, Any] | bool:
    with dropin.commit_install("whisper") as allowed, mod._LOCK:
        if not allowed or activation is not mod._ACTIVATION:
            return False
        planned = _collect_planned_patches(
            mod, openai_patch, openai_router, faster_patches
        )
        if not planned and mod._ORIG_OW_LOAD is None and mod._ORIG_FW_INIT is None:
            if import_errors:
                raise import_errors[-1]
            return False
        return _publish_whisper_patches(
            mod, dropin, config, planned, openai_patch, faster_patches
        )


def build_faster_whisper_patches(
    dropin: Any,
    ft: Any,
    *,
    need_faster: bool,
    activation: Any,
    is_active_fn: Callable[[Any], bool],
    get_config: Callable[[], Dict[str, Any]],
    fallback_fn: Callable[..., str],
    ensure_tfw_fn: Callable[[Path, Dict[str, Any]], Path],
    core_cls: type,
    proxy_cls: type,
    fe_cls: type,
    build_telemetry_fn: Callable[[str, Any, Path, Dict[str, Any]], Dict[str, Any]],
    default_ct2_device: str,
    require_model_bin: bool = False,
    english_tok_suffix: bool = False,
) -> tuple[Any, ...]:
    faster_model = dropin._target_export(ft, "WhisperModel")
    if not need_faster or faster_model is None or not dropin.ordinary_owner(faster_model):
        return ()
    patches: list[Any] = [
        dropin.InPlacePatch(
            faster_model, "encode", make_fw_encode_factory(proxy_cls), deferred=True
        ),
        dropin.InPlacePatch(
            faster_model,
            "__init__",
            make_fw_init_factory(
                ft,
                activation=activation,
                is_active_fn=is_active_fn,
                get_config=get_config,
                fallback_fn=fallback_fn,
                ensure_tfw_fn=ensure_tfw_fn,
                core_cls=core_cls,
                proxy_cls=proxy_cls,
                fe_cls=fe_cls,
                build_telemetry_fn=build_telemetry_fn,
                default_ct2_device=default_ct2_device,
                require_model_bin=require_model_bin,
                english_tok_suffix=english_tok_suffix,
            ),
            deferred=True,
        ),
    ]
    audio = sys.modules.get("faster_whisper.audio")
    if audio is not None and dropin.InPlacePatch.supports(audio, "decode_audio"):
        decode = partial(_sound_files.decode_audio, partial(is_active_fn, activation))
        patches.insert(0, dropin.InPlacePatch(audio, "decode_audio", decode, deferred=True))
    return tuple(patches)


def ensure_whisper_tfw_core(
    cache_path_fn: Callable[..., Path],
    pack_fn: Callable[..., Any],
    source: Path,
    cache_dir: Path,
    *,
    include_q4: bool = False,
) -> Path:
    tfw = cache_path_fn(source, cache_dir, include_q4=include_q4) if include_q4 else cache_path_fn(source, cache_dir)
    if tfw.exists() and Path(f"{tfw}.json").exists():
        return tfw
    pack_fn(source, tfw, include_q4=include_q4)
    return tfw


def uninstall_whisper(mod: Any, dropin: Any) -> None:
    with mod._LOCK:
        mod._ACTIVATION.invalidate()
        mod._ACTIVATION = dropin.Activation()
        dropin.restore_patches(mod._PATCHES)
        mod._LAST_FALLBACK_REASON = None
        mod._ORIG_OW_LOAD = mod._ORIG_FW_INIT = None
