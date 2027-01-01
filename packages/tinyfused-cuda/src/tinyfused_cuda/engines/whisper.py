#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bare-CUDA Whisper drop-in & zero-PyTorch standalone runner (libtf_whisper_cuda.so)."""

from __future__ import annotations

import ctypes
import importlib
import json
import sys
import tempfile
import threading
import time
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _ctranslate2, _openai_whisper, _whisper_loader
from tinyfused_runtime._dropin_shared import MEMORY_FULL, none_if_full
from tinyfused_runtime._env import resolve_weight_quant
from tinyfused_runtime.engines import whisper as _shared

from tinyfused_cuda import _dropin, load_library, shader_path
from tinyfused_cuda._dropin import (
    Activation,
    InPlacePatch,
    _target_export,
    count_accelerated,
    delegate,
    engine_uninstall,
    legacy_install,
    ordinary_owner,
    warn_load_fallback,
)
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.packers.whisper import PACK_VERSION, pack_to_tfw
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

_LOCK = threading.Lock()
_ORIG_OW_LOAD: Any = None
_ORIG_FW_INIT: Any = None
_PATCHES: List[InPlacePatch] = []
_ACTIVATION = Activation()
_CONFIG: Dict[str, Any] = {}
_LAST_FALLBACK_REASON: Optional[str] = None

_BCGenResult = _shared.WhisperGenResult
_BCEncodedAudio = _shared.WhisperEncodedAudio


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
    return _shared.fast_load_audio_16k(audio, allow_f32=True)


_tfw_cache_path = partial(_whisper_loader.cache_path, version=PACK_VERSION)


def ensure_whisper_tfw(
    source: Union[str, Path], cache_dir: Optional[Union[str, Path]] = None
) -> Path:
    cdir = Path(cache_dir) if cache_dir else default_cache_dir("whisper")
    return _shared.ensure_whisper_tfw_core(_tfw_cache_path, pack_to_tfw, Path(source), cdir)


class BareCudaWhisperCore(NativeCalls):
    """Thin ctypes wrapper around libtf_whisper_cuda.so (ZERO PyTorch/CT2/Transformers)."""

    _handle_attr = "h"
    _lib: Optional[ctypes.CDLL] = None

    @classmethod
    def _get_lib(cls) -> ctypes.CDLL:
        if cls._lib is None:
            cls._lib = _shared.bind_whisper_lib(load_library("whisper"), cuda=True)
        return cls._lib

    def __init__(self, tfw_path: Union[str, Path]):
        self.lib = self._get_lib()
        self.tfw_path = Path(tfw_path)
        t0 = time.perf_counter()
        validate_tfw(self.tfw_path)
        self.h = self.lib.tf_wh_create(
            str(shader_path("tf_whisper_cuda.cuh", "whisper")).encode(),
            str(shader_path("tf_whisper_dec_cuda.cuh", "whisper")).encode(),
            str(self.tfw_path).encode(),
        )
        _shared.init_whisper_core(self, t0)
        self.last_enc_ms = 0.0
        self._enc_ms = ctypes.c_double(0.0)
        self._enc_ms_ref = ctypes.byref(self._enc_ms)
        self._power: Optional[np.ndarray] = None
        self._torch: Any = None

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
        esc, hi8, lo4 = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        n_mats = int(
            self.lib.tf_wh_get_bf12_stats(
                self.h, ctypes.byref(esc), ctypes.byref(hi8), ctypes.byref(lo4)
            )
        )
        return {"n_mats": n_mats, "total_escapes": esc.value, "hi8_kb": hi8.value, "lo4_kb": lo4.value}

    @native_call
    def cubin_paths(self) -> Tuple[str, str]:
        eb, db = ctypes.create_string_buffer(512), ctypes.create_string_buffer(512)
        self.lib.tf_wh_get_cubin_paths(self.h, eb, 512, db, 512)
        return eb.value.decode(), db.value.decode()

    compute_mel = _shared.whisper_core_compute_mel
    encode = _shared.whisper_core_encode_cuda
    detect_language = _shared.whisper_core_detect_language
    decode = _shared.whisper_core_decode_cuda

    @native_call
    def log_mel_of_faster_whisper(
        self, audio: np.ndarray, filters: np.ndarray
    ) -> np.ndarray:
        """The features of faster-whisper's extractor in the same bits, for more than 200 samples."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        frames = (audio.size + 160) // 160
        if frames > _POWER_FRAMES:
            power = np.empty((frames, 201), dtype=np.float32)
        else:
            if self._power is None:
                self._power = np.empty((_POWER_FRAMES, 201), dtype=np.float32)
            power = self._power[:frames]
        made = self.lib.tf_wh_numpy_power(
            self.h, audio.ctypes.data, audio.size, _MEL_WINDOW.ctypes.data, power.ctypes.data
        )
        if made != frames:
            raise RuntimeError(self.lib.tf_wh_last_error().decode())
        mel = filters @ power.T
        if not (_numpy_has_the_log_of_glibc(self.lib) and self.lib.tf_wh_log_scale(mel.ctypes.data, mel.size)):
            _log_scale(mel)
        return mel

    def _prep_mel_device(self, torch: Any, mel: Any) -> tuple[Any, bool]:
        x = mel.contiguous()
        if x.ndim == 3 and int(x.shape[0]) == 1:
            m_bins, t_frames, squeeze = int(x.shape[1]), int(x.shape[2]), False
        elif x.ndim == 2:
            m_bins, t_frames, squeeze = int(x.shape[0]), int(x.shape[1]), True
        else:
            raise ValueError(f"Whisper encode_device expects [n_mels, 3000] or [1, n_mels, 3000], got {tuple(x.shape)}")
        if m_bins != self.n_mels or t_frames != self.n_audio_ctx * 2:
            raise ValueError(f"Expected mel ({self.n_mels}, {self.n_audio_ctx * 2}), got ({m_bins}, {t_frames})")
        if x.dtype not in (torch.float16, torch.float32):
            x = x.float()
        return x, squeeze

    @native_call
    def encode_device(
        self,
        mel: Any,
        *,
        return_enc: bool = True,
        precompute_xkv: bool = False,
        xkv_q8: int = 0,
        out_dtype: Any | None = None,
        stream: Any | None = None,
    ) -> Any:
        """Zero-copy GPU encoder forward on a CUDA `[n_mels, 3000]` or `[1, n_mels, 3000]` tensor."""
        torch = self._torch
        if torch is None:
            torch = self._torch = importlib.import_module("torch")
        x, squeeze_batch = self._prep_mel_device(torch, mel)
        target_dtype = x.dtype if out_dtype is None else out_dtype
        out_is_f16 = 1 if target_dtype == torch.float16 else 0
        alloc_dtype = torch.float16 if out_is_f16 else torch.float32
        out_shape = (self.n_audio_ctx, self.D) if squeeze_batch else (1, self.n_audio_ctx, self.D)
        if stream is None:
            raw_stream = int(torch._C._cuda_getCurrentRawStream(x.device.index or 0))
            out_t = torch.empty(out_shape, device=x.device, dtype=alloc_dtype) if return_enc else None
        else:
            raw_stream = int(stream.cuda_stream)
            with torch.cuda.stream(stream):
                out_t = torch.empty(out_shape, device=x.device, dtype=alloc_dtype) if return_enc else None
        rc = self.lib.tf_wh_encode_device(
            self.h,
            x.data_ptr(),
            1 if x.dtype == torch.float16 else 0,
            out_t.data_ptr() if out_t is not None else 0,
            out_is_f16,
            1 if precompute_xkv else 0,
            int(xkv_q8),
            raw_stream,
            self._enc_ms_ref,
        )
        if rc < 0:
            raise RuntimeError(self.lib.tf_wh_last_error().decode())
        self.last_enc_ms = float(self._enc_ms.value)
        return out_t

    @native_call
    def read_encoding(self) -> np.ndarray:
        """The output of the last encode, FP16 [positions, width]."""
        out = np.empty((self.n_audio_ctx, self.D), dtype=np.float16)
        if self.lib.tf_wh_read_encoding(self.h, out.ctypes.data):
            raise RuntimeError(self.lib.tf_wh_last_error().decode())
        return out

    @native_call
    def reserve_windows(self, windows: int, beam_size: int) -> int:
        """How many of these windows ``decode_windows`` takes in one call; 1 if it has no room."""
        return max(1, self.lib.tf_wh_reserve_windows(self.h, windows, beam_size))

    @native_call
    def hold_window(self, window: int) -> None:
        """Keep the last encoding as this window of the next ``decode_windows``."""
        if self.lib.tf_wh_hold_window(self.h, window):
            raise RuntimeError(self.lib.tf_wh_last_error().decode())

    @native_call
    def decode_windows(
        self,
        prompts: Sequence[Sequence[int]],
        sot_index: Sequence[int],
        no_speech_id: int,
        suppress_mask: np.ndarray,
        beam_size: int,
        patience: float,
        length_penalty: float,
        max_new_tokens: int,
        *rest: Any,
    ) -> Any:
        """Decode the held windows together, each as ``decode`` with CTranslate2's search would."""
        n, most = len(prompts), len(self._out_buf)
        ids = np.ascontiguousarray(prompts, dtype=np.int32)
        sot = np.ascontiguousarray(sot_index, dtype=np.int32)
        mask = np.ascontiguousarray(suppress_mask, dtype=np.uint8)
        tokens = np.empty((n, most), dtype=np.int32)
        lengths = np.empty(n, dtype=np.int32)
        numbers = np.empty((3, n), dtype=np.float32)
        ms = ctypes.c_double(0.0)
        i32p, u8p, f32p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)
        done = self.lib.tf_wh_decode_windows(
            self.h,
            n,
            ids.ctypes.data_as(i32p),
            ids.shape[1],
            sot.ctypes.data_as(i32p),
            int(no_speech_id),
            mask.ctypes.data_as(u8p),
            int(beam_size),
            float(patience),
            float(length_penalty),
            int(max_new_tokens),
            *map(int, rest),
            tokens.ctypes.data_as(i32p),
            most,
            lengths.ctypes.data_as(i32p),
            *[row.ctypes.data_as(f32p) for row in numbers],
            ctypes.byref(ms),
        )
        if done != n:
            raise RuntimeError(self.lib.tf_wh_last_error().decode())
        texts = [(tokens[w, : lengths[w]].tolist(), *map(float, numbers[:, w])) for w in range(n)]
        return texts, float(ms.value)


WHISPER_QUANT = {"auto": "fp16", "fp16": "fp16", "fp16_raw": "fp16", "q8": "q8", "bf12": "bf12"}
_DEC_CODES = {"fp16": 2, "q8": 1, "bf12": 0}
_LOGITS_CODES = {"fp16": 2, "fp16_raw": 2, "q8": 1, "bf12": 0}


def _dec_mode(cfg: Dict[str, Any]) -> str:
    return resolve_weight_quant("whisper", cfg.get("dec_quant"), WHISPER_QUANT)


def _resolve_quant_codes(cfg: Dict[str, Any], n_dec: int) -> Tuple[int, int, int]:
    return _shared.resolve_quant_codes(
        cfg, n_dec, dec_mode=_dec_mode(cfg), dec_codes=_DEC_CODES, logits_codes=_LOGITS_CODES, fp16_code=2
    )


class BareCudaWhisper:
    """Zero-PyTorch, Zero-CTranslate2, Zero-Transformers Whisper runner on Bare-CUDA."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        tfw_path: Union[str, Path],
        dec_quant: str | None = None,
        logits_quant: str = "auto",
        xkv_quant: str = "fp16",
        steps_per_batch: int = 1,
    ):
        import tokenizers  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.tfw_path = Path(tfw_path)
        self.core = BareCudaWhisperCore(self.tfw_path)
        self.hf_tok = tokenizers.Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        cfg_file = self.model_dir / "config.json"
        ct2_cfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        self.suppress_ids: List[int] = list(ct2_cfg.get("suppress_ids", []))
        self.suppress_ids_begin: List[int] = list(ct2_cfg.get("suppress_ids_begin", [220, 50257]))
        self.lang_ids: List[int] = list(ct2_cfg.get("lang_ids", []))
        m128 = self.core.n_mels == 128
        self.sot_id = self._tid("<|startoftranscript|>", 50258)
        self.eot_id = self._tid("<|endoftext|>", 50257)
        self.transcribe_id = self._tid("<|transcribe|>", 50360 if m128 else 50359)
        self.no_ts_id = self._tid("<|notimestamps|>", 50364 if m128 else 50363)
        self.ts_begin_id = self._tid("<|0.00|>", self.no_ts_id + 1)
        self.no_speech_id = self._tid("<|nospeech|>", self._tid("<|nocaptions|>", 50363 if m128 else 50362))
        self.blank_id = self.suppress_ids_begin[0] if self.suppress_ids_begin else 220
        self.sup_mask = np.zeros(self.core.vocab, dtype=np.uint8)
        for sid in self.suppress_ids:
            if 0 <= sid < self.core.vocab:
                self.sup_mask[sid] = 1
        self.dq, self.lq, self.xq = _resolve_quant_codes(
            {"dec_quant": dec_quant, "logits_quant": str(logits_quant), "xkv_quant": str(xkv_quant)},
            self.core.n_dec,
        )
        self.spb = steps_per_batch
        self.load_ms = (time.perf_counter() - t0) * 1000.0

    def _tid(self, token: str, default: int) -> int:
        val = self.hf_tok.token_to_id(token)
        return int(val) if val is not None else default

    def _advance_seek(self, toks: List[int], all_tokens: List[int], seg_size: int) -> int:
        ts_flags = [t >= self.ts_begin_id for t in toks]
        single_ts_ending = len(ts_flags) >= 2 and (not ts_flags[-2]) and ts_flags[-1]
        consecutive = [i + 1 for i in range(len(ts_flags) - 1) if ts_flags[i] and ts_flags[i + 1]]
        if consecutive and not single_ts_ending:
            last_slice = consecutive[-1]
            all_tokens.extend(toks[:last_slice])
            return max(1, (toks[last_slice - 1] - self.ts_begin_id) * 2)
        all_tokens.extend(toks)
        return seg_size

    def transcribe(
        self,
        audio: Union[str, Path, np.ndarray],
        language: str = "en",
        beam_size: int = 5,
        without_timestamps: bool = False,
        condition_on_previous_text: bool = True,
        max_initial_timestamp: float = 1.0,
    ) -> Dict[str, Any]:
        wav = _fast_load_audio_16k(audio)
        t0 = time.perf_counter()
        content_frames, ms_mel = self.core.compute_mel(wav, pad_mode=1)
        lang_tok = self.hf_tok.token_to_id(f"<|{language}|>")
        sot_seq = [self.sot_id, int(50259 if lang_tok is None else lang_tok), self.transcribe_id]
        if without_timestamps:
            sot_seq.append(self.no_ts_id)
        max_init_idx = int(round(max_initial_timestamp / 0.02)) if max_initial_timestamp is not None else -1
        sot_prev_id = self.hf_tok.token_to_id("<|startofprev|>") or 50361

        all_tokens: List[int] = []
        seek = n_gen_toks = 0
        ms_enc_tot = ms_dec_tot = 0.0
        while seek < content_frames:
            seg_size = min(3000, content_frames - seek)
            ms_enc_tot += self.core.encode(None, seek, seg_size, use_cuda_graph=1, xkv_q8=self.xq)
            prompt = [int(sot_prev_id)] + all_tokens[-(self.core.n_text_ctx // 2 - 1) :] if (condition_on_previous_text and all_tokens) else []
            sot_idx = len(prompt)
            prompt = prompt + sot_seq
            max_new = min(self.core.n_text_ctx // 2, self.core.n_text_ctx - len(prompt) + 1)
            toks, _, _, _, ms_d = self.core.decode(
                prompt, sot_idx, self.no_speech_id, self.sup_mask, beam_size, 1.0, 1.0,
                max_new, self.eot_id, self.no_ts_id, self.ts_begin_id, self.blank_id,
                not without_timestamps, True, max_init_idx, self.dq, self.lq, self.xq, self.spb,
            )
            ms_dec_tot += ms_d
            n_gen_toks += len(toks) + 1
            seek += self._advance_seek(toks, all_tokens, seg_size)

        text = self.hf_tok.decode([t for t in all_tokens if t < self.eot_id]).strip()
        return {
            "text": text,
            "tokens": all_tokens,
            "n_gen_toks": n_gen_toks,
            "ms_mel": ms_mel,
            "ms_enc": ms_enc_tot,
            "ms_dec": ms_dec_tot,
            "ms_total": (time.perf_counter() - t0) * 1000.0,
        }


def _cuda_telemetry(
    frontend: str, model_name: str, core: BareCudaWhisperCore, tfw_path: Path, cfg: Dict[str, Any]
) -> tuple[int, int, int, Dict[str, Any]]:
    dq, lq, xq = _resolve_quant_codes(cfg, core.n_dec)
    return dq, lq, xq, {
        "engine": "whisper",
        "backend": "bare-cuda-whisper",
        "frontend": frontend,
        "model": model_name,
        "dec_quant": {0: "bf12", 1: "q8", 2: "fp16_raw"}[dq],
        "logits_quant": {0: "bf12", 1: "q8", 2: "fp16_raw"}[lq],
        "xkv_quant": {0: "fp16", 1: "q8"}[xq],
        "init_ms": round(core.init_ms, 2),
        "tfw_path": str(tfw_path),
        "calls": {"accelerated": 0, "original": 0},
        "total_ms_mel": 0.0,
        "total_ms_enc": 0.0,
        "total_ms_dec": 0.0,
    }


class BareCudaOpenAIWhisper(_shared.OpenAIWhisperBase):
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
        tfw_path = ensure_whisper_tfw(pt_path, cache_dir)
        core = BareCudaWhisperCore(tfw_path)
        dq, lq, xq, tel = _cuda_telemetry("openai-whisper", name, core, tfw_path, cfg)
        self._init_openai_common(
            name=name, pt_path=pt_path, load_kwargs=load_kwargs, cfg=cfg,
            original_loader=original_loader, orig_ow_load=_ORIG_OW_LOAD, activation=activation,
            core=core, dq=dq, lq=lq, xq=xq, lpc=1, spb=int(cfg.get("steps_per_batch", 1)), telemetry=tel,
        )

    _dispatch: _openai_whisper.WhisperBackend = _dropin
    transcribe = _openai_whisper.transcribe
    _load_audio = staticmethod(_fast_load_audio_16k)


_POWER_FRAMES = 3200
_LONGEST_MEL = 6 * 3600 * 16000
_MEL_WINDOW = np.hanning(401)[:-1].astype(np.float32)


def _log_scale(mel: np.ndarray) -> np.ndarray:
    np.log10(np.clip(mel, a_min=1e-10, a_max=None, out=mel), out=mel)
    np.maximum(mel, mel.max() - 8.0, out=mel)
    return np.divide(np.add(mel, 4.0, out=mel), 4.0, out=mel)


@lru_cache(maxsize=1)
def _numpy_has_the_log_of_glibc(lib: Any) -> bool:
    mel = np.geomspace(1e-10, 1e-2, 1 << 16, dtype=np.float32)
    found = mel.copy()
    return bool(lib.tf_wh_log_scale(found.ctypes.data, found.size)) and np.array_equal(found, _log_scale(mel))


class _BCFeatureExtractor:
    sampling_rate: int
    hop_length: int
    n_samples: int
    nb_max_frames: int

    def __init__(
        self, core: BareCudaWhisperCore, base_fe: Any, telemetry: Dict[str, Any], activation: Activation
    ) -> None:
        self._core = core
        self._base = base_fe
        self._activation = activation
        self._tel = telemetry
        self._same: Optional[bool] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def _filters_for_card(self) -> Any:
        base = self._base
        filters = getattr(base, "mel_filters", None)
        if not (
            getattr(base, "n_fft", None) == 400
            and getattr(base, "hop_length", None) == 160
            and type(filters) is np.ndarray
            and filters.dtype == np.float32
            and filters.ndim == 2
            and filters.shape[1] == 201
        ):
            return None
        if self._same is None:
            sound = np.random.default_rng(0).standard_normal(40077, dtype=np.float32) * np.geomspace(0.5, 1e-6, 40077, dtype=np.float32)
            self._same = np.array_equal(self._core.log_mel_of_faster_whisper(sound, filters), base(sound))
        return filters if self._same else None

    def __call__(
        self, waveform: np.ndarray, padding: int = 160, chunk_length: Optional[int] = None
    ) -> Any:
        filters = None
        if (
            _faster_whisper_active(self._activation)
            and padding == 160
            and chunk_length is None
            and isinstance(waveform, np.ndarray)
            and waveform.ndim == 1
            and 200 < waveform.size <= _LONGEST_MEL
        ):
            filters = none_if_full(self._filters_for_card)
        if filters is None:
            return self._base(waveform, padding=padding, chunk_length=chunk_length)
        start = time.perf_counter()
        features = none_if_full(lambda: self._core.log_mel_of_faster_whisper(waveform, filters))
        if features is None:
            return self._base(waveform, padding=padding, chunk_length=chunk_length)
        self._tel["total_ms_mel"] += (time.perf_counter() - start) * 1e3
        return features


def _faster_whisper_active(activation: Activation) -> bool:
    return _shared.faster_whisper_active(_dropin, activation)


_VAD_CHUNKS = 100_000


def _open_faster_whisper_vad(detector: Any) -> Any:
    from tinyfused_cuda.engines.silero_vad import BareCudaSileroVad
    from tinyfused_cuda.packers.faster_whisper_vad import read_state

    state = read_state(detector.session._model_path)
    with tempfile.TemporaryDirectory() as work:
        return BareCudaSileroVad.from_pretrained(state, tfw_path=Path(work) / "vad.tfw")


def _speech_probabilities(kernels: Any, audio: np.ndarray) -> np.ndarray:
    audio[-64:] = 0
    step = _VAD_CHUNKS * 512
    with kernels._call_lock:
        kernels.reset()
        parts = [kernels.process_batch(audio[i : i + step]) for i in range(0, audio.size, step)]
    return np.concatenate(parts)


def _make_vad_call(activation: Activation) -> Any:
    def factory(original: Any) -> Any:
        def patched(self: Any, audio: np.ndarray, num_samples: int = 512, context_size_samples: int = 64) -> Any:
            options = (num_samples, context_size_samples)
            if not _faster_whisper_active(activation):
                # not a gate: uninstalled or disabled
                return original(self, audio, *options)
            record = self.__dict__.setdefault(
                "tinyfused",
                {"engine": "whisper", "backend": "bare-cuda-silero-vad", "frontend": "faster-whisper", "calls": {"accelerated": 0, "original": 0}},
            )
            reason = None
            if getattr(self, "_tinyfused_vad_failed", False):
                reason = "voice detector did not load"
            elif options != (512, 64):
                reason = f"voice detector chunks {options}"
            elif audio.dtype != np.float32 or audio.ndim != 1:
                reason = f"voice detector input {audio.dtype} with {audio.ndim} axes"
            elif not audio.size or audio.size % 512:
                reason = f"voice detector input of {audio.size} samples"
            kernels = self.__dict__.get("_tinyfused_vad")
            if reason is None and kernels is None:
                from tinyfused_runtime import Reason

                try:
                    kernels = self._tinyfused_vad = _open_faster_whisper_vad(self)
                except Exception as exc:
                    self._tinyfused_vad_failed = True
                    _record_load_fallback("faster-whisper", Reason.BACKEND_ERROR, exc)
                    reason = "voice detector did not load"
            if reason is not None:
                return delegate(record, original, reason, self, audio, *options)
            out = none_if_full(lambda: _speech_probabilities(kernels, audio))
            if out is None:
                return delegate(record, original, MEMORY_FULL, self, audio, *options)
            count_accelerated(record)
            return out

        return patched

    return factory


class _BareCudaCT2Proxy(_shared.CT2ProxyBase):
    _dropin = _dropin
    _multi_window = True
    _lpc = 1
    _non_proxy_reason = "non_bc_encoder_output"
    _use_sampling_temperature = False

    def _is_active(self) -> bool:
        return _faster_whisper_active(self._activation)

    def __init__(
        self,
        model_path: str,
        core: BareCudaWhisperCore,
        hf_tokenizer: Any,
        ct2_kwargs: dict[str, Any],
        cfg: Dict[str, Any],
        telemetry: Dict[str, Any],
        activation: Activation,
    ):
        dq, lq, xq = _resolve_quant_codes(cfg, core.n_dec)
        self._init_ct2_base(
            model_path=model_path, core=core, hf_tokenizer=hf_tokenizer, ct2_kwargs=ct2_kwargs,
            cfg=cfg, telemetry=telemetry, activation=activation, device_name="cuda",
            no_ts_defaults=(50364, 50363), no_speech_defaults=(50363, 50362),
            dq=dq, lq=lq, xq=xq, spb=int(cfg.get("steps_per_batch", 1)),
        )

    def _stock_encoder_output(self, output: Any) -> Any:
        if not isinstance(output, _BCEncodedAudio):
            return output
        real = self._get_real_ct2()
        if "float16" not in getattr(real, "compute_type", "").split("_") or output.core is not self._core:
            return self._stock_encode(output.mel_view)
        import ctranslate2

        if output.states is None:
            output.states = none_if_full(lambda: self._read_encodings(output))
        if output.states is None:
            return self._stock_encode(output.mel_view)
        return ctranslate2.StorageView.from_array(output.states)

    def _read_encodings(self, output: _BCEncodedAudio) -> np.ndarray:
        with self._core._lock:
            states = []
            for window in range(len(output.mel_view)):
                self._ensure_encoding(output, window)
                states.append(self._core.read_encoding())
        return np.stack(states)

    def _decode_prompts(
        self, encoder_output: _BCEncodedAudio, prompts: List[List[int]], beam_size: int, search: tuple[Any, ...]
    ) -> list[_BCGenResult]:
        sot = [p.index(self._sot_id) if self._sot_id in p else 0 for p in prompts]
        fp16 = (self._dq, self._lq, self._xq) == (_DEC_CODES["fp16"], _LOGITS_CODES["fp16"], 0)
        results: list[_BCGenResult] = []
        with self._core._lock:
            at = 0
            while at < len(prompts):
                left = len(prompts) - at
                n = self._core.reserve_windows(left, beam_size) if (fp16 and left > 1) else 1
                if n == 1:
                    self._ensure_encoding(encoder_output, at)
                    *text, ms = self._core.decode(prompts[at], sot[at], self._no_speech_id, *search)
                    texts = [text]
                else:
                    for i in range(n):
                        self._ensure_encoding(encoder_output, at + i)
                        self._core.hold_window(i)
                    texts, ms = self._core.decode_windows(
                        prompts[at : at + n], sot[at : at + n], self._no_speech_id, *search
                    )
                self._tel["total_ms_dec"] += ms
                for tokens, _cum_lp, norm_score, nsp in texts:
                    results.append(_BCGenResult([tokens], [norm_score], nsp))
                at += n
        return results


@legacy_install("whisper")
def install(
    dec_quant: str | None = None,
    logits_quant: str = "auto",
    xkv_quant: str = "fp16",
    steps_per_batch: int = 1,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any] | bool:
    """Install Bare-CUDA drop-in acceleration for openai-whisper AND faster-whisper."""
    whisper, ft, import_errors = _shared.prepare_whisper_upstreams(_dropin)
    with _LOCK:
        activation = _ACTIVATION
        need_openai, need_faster = _ORIG_OW_LOAD is None, _ORIG_FW_INIT is None

    config = {
        "dec_quant": dec_quant,
        "logits_quant": str(logits_quant),
        "xkv_quant": str(xkv_quant),
        "steps_per_batch": int(steps_per_batch),
        "cache_dir": str(cache_dir) if cache_dir else None,
    }
    openai_patch = openai_router = None
    if need_openai:
        openai_patch, openai_router = _shared.build_openai_patches(
            _dropin, whisper, "cuda", BareCudaOpenAIWhisper, activation, lambda: _CONFIG, _record_load_fallback
        )
    faster_patches = _shared.build_faster_whisper_patches(
        _dropin, ft, need_faster=need_faster, activation=activation, is_active_fn=_faster_whisper_active,
        get_config=lambda: _CONFIG, fallback_fn=_record_load_fallback,
        ensure_tfw_fn=lambda mp, cfg: ensure_whisper_tfw(mp, cfg.get("cache_dir")),
        core_cls=BareCudaWhisperCore, proxy_cls=_BareCudaCT2Proxy, fe_cls=_BCFeatureExtractor,
        build_telemetry_fn=lambda name, core, tfw, cfg: _cuda_telemetry("faster-whisper", name, core, tfw, cfg)[3],
        default_ct2_device="cuda",
    )
    if faster_patches:
        detector = _target_export(sys.modules.get("faster_whisper.vad"), "SileroVADModel")
        if detector is not None and ordinary_owner(detector):
            faster_patches = (
                InPlacePatch(detector, "__call__", _make_vad_call(activation), deferred=True),
                *faster_patches,
            )
    return _shared.commit_whisper_install(
        sys.modules[__name__], _dropin, activation, config, openai_patch, openai_router, faster_patches, import_errors
    )


@engine_uninstall("whisper")
def uninstall() -> None:
    """Restore original openai-whisper and faster-whisper entrypoints; idempotent."""
    _shared.uninstall_whisper(sys.modules[__name__], _dropin)
