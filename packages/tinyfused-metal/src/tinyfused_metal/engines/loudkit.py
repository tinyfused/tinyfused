# SPDX-License-Identifier: MIT
"""Bare-Metal Apple Silicon LoudKit & Chatterbox TTS engine and drop-in backend."""

from __future__ import annotations

import ctypes
import hashlib
import json
import pathlib
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines._ctypes_wrapper import load_cached_lib
from tinyfused_runtime.engines.loudkit import (
    STREAM_FLOW as _STREAM_FLOW,
    STREAM_VOCODER as _STREAM_VOCODER,
    UPSAMPLE_PER_FRAME as _UPSAMPLE_PER_FRAME,
    LkModelConfig as _LkModelConfig,
    bind_loudkit_lib,
    build_loudkit_text_frontend,
    commit_loudkit_patches,
    derive_window_seed as derive_seed,
    frame_flow_window,
    make_cancel_cb,
    plan_loudkit_patches,
    prepare_t3_arrays,
    resolve_loudkit_targets,
    run_stepwise_t3_decode,
    uninstall_loudkit_patches,
    vocoder_padded_frames,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._dropin import (
    Activation,
    AttrPatch,
    InPlacePatch,
    ItemPatch,
    _prepare_module,
    accelerator_failed,
    commit_install,
    engine_uninstall,
    legacy_install,
    publish_patches,
    restore_patches,
    retain_displaced,
)
from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal.packers.loudkit import (
    PACKER_FORMAT,
    load_voice_profile_arrays,
    pack_loudkit_weights,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_PATCH_LOCK = threading.RLock()
_PATCHES: list[AttrPatch | InPlacePatch | ItemPatch] = []
_INSTALLED = False

_QUANT_MAP: dict[str, int] = {"fp16": 0, "bf12": 1, "q8": 2, "auto": 0}
_PROFILE_LPC: dict[str, int] = {
    "throughput": 0, "balanced": 4, "interactive": 2, "ultra_interactive": 1
}
_HOOK_ACTIVATION = Activation()
_HOOK_CONFIG: dict[str, Any] = {
    "profile": "interactive",
    "quant": "auto",
    "vocoder_ragged": True,
    "intercept_mps": True,
    "cache_dir": None,
}
_VOCODER_RIGHT_CONTEXT = 32


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    _LIB = load_cached_lib(
        None,
        engine="loudkit",
        lib_name="libtf_loudkit_metal.dylib",
        env_var="TINYFUSED_METAL_LIB_DIR",
        backend_label="Metal",
        pkg_file=__file__,
        loader=ctypes.CDLL,
        load_library=load_library,
        configure=lambda lib: bind_loudkit_lib(lib, cuda=False),
        cache=_LIB_CACHE,
        lock=_LIB_LOCK,
    )
    return _LIB


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.tf_lk_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown native error"


def philox_4x32_10_native(
    ctr: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Invoke the native C++ Philox-4x32-10 primitive directly (for KAT verification)."""
    lib = _load_lib()
    out = (ctypes.c_uint32 * 4)()
    lib.tf_lk_philox_4x32_10(
        ctypes.c_uint32(ctr[0]), ctypes.c_uint32(ctr[1]), ctypes.c_uint32(ctr[2]),
        ctypes.c_uint32(ctr[3]), ctypes.c_uint32(key[0]), ctypes.c_uint32(key[1]), out,
    )
    return (int(out[0]), int(out[1]), int(out[2]), int(out[3]))


def sample_step_native(
    logits: np.ndarray,
    *,
    seed: int,
    step: int,
    seen: np.ndarray,
    silence_ids: Sequence[int] = (),
    temperature: float = 0.8,
    repetition_penalty: float = 1.2,
    min_p: float = 0.05,
    stop_token: int = -1,
    eos_floor: int = 0,
    observe_eos: bool = True,
    peak_at: int = -1,
    peak_prob: float = 0.0,
) -> tuple[int, int, float]:
    """Invoke the exact FP64 C++ sampling law directly."""
    lib = _load_lib()
    log_f32 = np.ascontiguousarray(logits, dtype=np.float32).reshape(-1)
    seen_u8 = np.ascontiguousarray(seen, dtype=np.uint8).reshape(-1)
    if seen_u8.shape[0] != log_f32.shape[0]:
        raise ValueError(f"seen length {seen_u8.shape[0]} != logits length {log_f32.shape[0]}")
    sil_arr = np.ascontiguousarray(list(silence_ids), dtype=np.int32)
    c_peak_at, c_peak_prob = ctypes.c_int(int(peak_at)), ctypes.c_double(float(peak_prob))
    tok = int(
        lib.tf_lk_sample_step(
            log_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(log_f32.shape[0]),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), ctypes.c_int(int(step)),
            seen_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sil_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if sil_arr.size else None,
            int(sil_arr.size),
            ctypes.c_double(float(temperature)), ctypes.c_double(float(repetition_penalty)),
            ctypes.c_double(float(min_p)), ctypes.c_int(int(stop_token)),
            ctypes.c_int(int(eos_floor)), ctypes.c_int(1 if observe_eos else 0),
            ctypes.byref(c_peak_at), ctypes.byref(c_peak_prob),
        )
    )
    if tok < 0:
        raise RuntimeError(f"tf_lk_sample_step failed: {_last_error(lib)}")
    return tok, int(c_peak_at.value), float(c_peak_prob.value)


def _resolve_quant_code(quant: str, config: Mapping[str, Any]) -> int:
    key = quant.lower()
    if key not in _QUANT_MAP:
        raise ValueError(f"Unsupported quant mode {quant!r}; expected one of {sorted(_QUANT_MAP)}")
    if key == "q8" and not bool(config.get("t3_has_q8")):
        raise ValueError(
            "quant='q8' requested, but this .tfw was packed without Q8 weights (repack with include_q8=True)"
        )
    return _QUANT_MAP[key]


def _resolve_lpc(profile: str, lpc: int | None) -> int:
    return max(0, int(lpc)) if lpc is not None else _PROFILE_LPC.get(profile, 2)


class BareMetalLoudkitHandle(NativeCalls):
    """Thread-safe native handle wrapping ``libtf_loudkit_metal.dylib``."""

    def __init__(self, tfw_path: str | pathlib.Path) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.meta: dict[str, Any] = validate_tfw(self.tfw_path)
        if self.meta.get("format") != PACKER_FORMAT:
            raise ValueError(
                f"{self.tfw_path} was packed by another TinyFused release: pack the checkpoint again"
            )
        self._lib = _load_lib()
        t0 = time.perf_counter()
        self._handle: int | None = self._lib.tf_lk_create(
            str(shader_path("tf_metal_common.metal", "loudkit")).encode("utf-8"),
            str(shader_path("tf_metal_conv1d.metal", "loudkit")).encode("utf-8"),
            str(shader_path("tf_loudkit.metal", "loudkit")).encode("utf-8"),
            str(self.tfw_path).encode("utf-8"),
        )
        if not self._handle:
            raise RuntimeError(f"tf_lk_create failed: {_last_error(self._lib)}")
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        raw_cfg = _LkModelConfig()
        if not self._lib.tf_lk_get_config(self._handle, ctypes.byref(raw_cfg)):
            err = _last_error(self._lib)
            self.close()
            raise RuntimeError(f"tf_lk_get_config failed: {err}")
        self.config: dict[str, Any] = {fld[0]: getattr(raw_cfg, fld[0]) for fld in _LkModelConfig._fields_}
        raw_dev = self._lib.tf_lk_device_name(self._handle)
        self.device_name: str = raw_dev.decode("utf-8", errors="replace") if raw_dev else ""

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_lk_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @native_call
    def gpu_gaussian_field(self, seed: int, stream: int, rows: int, cols: int) -> np.ndarray:
        out = np.empty((rows, cols), dtype=np.float32)
        ok = self._lib.tf_lk_gpu_gaussian_field(
            self._handle, ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_uint32(int(stream) & 0xFFFFFFFF), int(rows), int(cols),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if not ok:
            raise RuntimeError(f"tf_lk_gpu_gaussian_field failed: {_last_error(self._lib)}")
        return out

    @native_call
    def t3_generate(
        self,
        text_tokens: np.ndarray | Sequence[int],
        speaker_embedding: np.ndarray,
        cond_prompt_tokens: np.ndarray | Sequence[int],
        *,
        seed: int,
        max_new_tokens: int = 255,
        eos_floor: int = 10,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        silence_ids: Sequence[int] = (),
        observe_eos: bool = True,
        prefix: Sequence[int] = (),
        quant: str = "auto",
        cfg_weight: float = 0.0,
        lpc: int = 2,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[list[int], int, float, float]:
        txt, spkr, cond_t, pref = prepare_t3_arrays(text_tokens, speaker_embedding, cond_prompt_tokens, prefix)
        sil = np.ascontiguousarray(list(silence_ids), dtype=np.int32).reshape(-1)
        if spkr.shape[0] != 256:
            raise ValueError(f"speaker_embedding must have 256 elements, got {spkr.shape}")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        if max_new_tokens == 0:
            return [], -1, 0.0, 0.0

        qm = _resolve_quant_code(quant, self.config)
        out_buf = np.empty(max_new_tokens, dtype=np.int32)
        c_peak_at, c_peak_prob, c_ms = ctypes.c_int32(-1), ctypes.c_double(0.0), ctypes.c_double(0.0)
        cb_fn, cancel_exc = make_cancel_cb(should_cancel, capture_exc=True)
        i32p, f32p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        n_gen = int(
            self._lib.tf_lk_t3_generate(
                self._handle,
                txt.ctypes.data_as(i32p) if txt.size else None, int(txt.size),
                spkr.ctypes.data_as(f32p),
                cond_t.ctypes.data_as(i32p), int(cond_t.size),
                pref.ctypes.data_as(i32p) if pref.size else None, int(pref.size),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), int(max_new_tokens), int(eos_floor),
                ctypes.c_double(float(temperature)), ctypes.c_double(float(repetition_penalty)),
                ctypes.c_double(float(min_p)),
                sil.ctypes.data_as(i32p) if sil.size else None, int(sil.size),
                1 if observe_eos else 0, int(qm), ctypes.c_float(float(cfg_weight)), int(lpc),
                cb_fn, None, out_buf.ctypes.data_as(i32p), int(max_new_tokens),
                ctypes.byref(c_peak_at), ctypes.byref(c_peak_prob), ctypes.byref(c_ms),
            )
        )
        if cancel_exc:
            raise cancel_exc[0]
        if n_gen == -2:
            raise InterruptedError("T3 generation cancelled")
        if n_gen < 0:
            raise RuntimeError(f"tf_lk_t3_generate failed: {_last_error(self._lib)}")
        return out_buf[:n_gen].tolist(), int(c_peak_at.value), float(c_peak_prob.value), float(c_ms.value)

    @native_call
    def t3_prefill(
        self,
        text_tokens: np.ndarray | Sequence[int],
        speaker_embedding: np.ndarray,
        cond_prompt_tokens: np.ndarray | Sequence[int],
        *,
        prefix: Sequence[int] = (),
        cfg_weight: float = 0.0,
        lpc: int = 2,
    ) -> np.ndarray:
        txt, spkr, cond_t, pref = prepare_t3_arrays(text_tokens, speaker_embedding, cond_prompt_tokens, prefix)
        i32p, f32p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        logits = np.empty(int(self.config["t3_speech_vocab"]), dtype=np.float32)
        ok = self._lib.tf_lk_t3_prefill(
            self._handle, txt.ctypes.data_as(i32p) if txt.size else None, int(txt.size),
            spkr.ctypes.data_as(f32p), cond_t.ctypes.data_as(i32p), int(cond_t.size),
            pref.ctypes.data_as(i32p) if pref.size else None, int(pref.size),
            ctypes.c_float(float(cfg_weight)), int(lpc), logits.ctypes.data_as(f32p),
        )
        if not ok:
            raise RuntimeError(f"tf_lk_t3_prefill failed: {_last_error(self._lib)}")
        return logits

    @native_call
    def bf12_stats(self, quant: str = "auto") -> dict[str, int]:
        out = (ctypes.c_int * 3)()
        if not self._lib.tf_lk_bf12_stats(self._handle, _resolve_quant_code(quant, self.config), out):
            raise RuntimeError(f"tf_lk_bf12_stats failed: {_last_error(self._lib)}")
        return dict(zip(("packed", "total", "escapes"), out))

    def precision(self, quant: str = "auto") -> str:
        code = _resolve_quant_code(quant, self.config)
        if code == 1 and not self.bf12_stats(quant)["packed"]:
            return "fp16"
        return ("fp16", "bf12", "q8")[code]

    @native_call
    def t3_step(
        self,
        tok_a: int,
        tok_b: int = 0,
        *,
        mode: int = 0,
        speech_pos: int = 1,
        quant: str = "auto",
        cfg_weight: float = 0.0,
        lpc: int = 2,
    ) -> np.ndarray:
        qm = _resolve_quant_code(quant, self.config)
        logits = np.empty(int(self.config["t3_speech_vocab"]), dtype=np.float32)
        ok = self._lib.tf_lk_t3_step(
            self._handle, int(tok_a), int(tok_b), int(mode), int(speech_pos), int(qm),
            ctypes.c_float(float(cfg_weight)), int(lpc), logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if not ok:
            raise RuntimeError(f"tf_lk_t3_step failed: {_last_error(self._lib)}")
        return logits

    @native_call
    def t3_teacher_forced(
        self,
        text_tokens: np.ndarray | Sequence[int],
        speaker_embedding: np.ndarray,
        cond_prompt_tokens: np.ndarray | Sequence[int],
        forced_tokens: Sequence[int],
        *,
        lpc: int = 2,
    ) -> np.ndarray:
        txt, spkr, cond_t, forced = prepare_t3_arrays(text_tokens, speaker_embedding, cond_prompt_tokens, forced_tokens)
        i32p, f32p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
        out = np.empty((int(forced.size) + 1, int(self.config["t3_speech_vocab"])), dtype=np.float32)
        ok = self._lib.tf_lk_t3_teacher_forced(
            self._handle, txt.ctypes.data_as(i32p) if txt.size else None, int(txt.size),
            spkr.ctypes.data_as(f32p), cond_t.ctypes.data_as(i32p), int(cond_t.size),
            forced.ctypes.data_as(i32p) if forced.size else None, int(forced.size),
            int(lpc), out.ctypes.data_as(f32p),
        )
        if not ok:
            raise RuntimeError(f"tf_lk_t3_teacher_forced failed: {_last_error(self._lib)}")
        return out

    @native_call
    def flow_decode(
        self,
        row_tokens: np.ndarray,
        cond_mel: np.ndarray,
        flow_embedding: np.ndarray,
        *,
        seed: int,
        euler_steps: int | None = None,
        guidance_mode: int | None = None,
        guidance_rate: float | None = None,
        prompt_frames: int,
        n_query: int,
        lpc: int = 2,
        return_mu: bool = False,
    ) -> tuple[np.ndarray, float, float] | tuple[np.ndarray, np.ndarray, float, float]:
        row = np.ascontiguousarray(row_tokens, dtype=np.int32).reshape(-1)
        t_tok = int(row.size)
        t_mel = 2 * t_tok
        cond = np.ascontiguousarray(cond_mel, dtype=np.float32)
        if cond.ndim == 3 and cond.shape[0] == 1:
            cond = cond[0]
        if cond.shape != (80, t_mel):
            raise ValueError(f"cond_mel must have shape (80, {t_mel}), got {cond.shape}")
        femb = np.ascontiguousarray(flow_embedding, dtype=np.float32).reshape(-1)
        if femb.shape[0] != 192:
            raise ValueError(f"flow_embedding must have 192 elements, got {femb.shape}")
        out_mel = np.empty((80, 2 * n_query), dtype=np.float32)
        out_mu = np.empty((80, t_mel), dtype=np.float32) if return_mu else None
        c_enc_ms, c_est_ms = ctypes.c_double(0.0), ctypes.c_double(0.0)
        f32p = ctypes.POINTER(ctypes.c_float)
        ok = self._lib.tf_lk_flow_decode(
            self._handle, row.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), t_tok,
            cond.ctypes.data_as(f32p), femb.ctypes.data_as(f32p),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            int(self.config["euler_steps"] if euler_steps is None else euler_steps),
            int(self.config["flow_guidance"] if guidance_mode is None else guidance_mode),
            ctypes.c_float(float(self.config["flow_guidance_rate"] if guidance_rate is None else guidance_rate)),
            int(prompt_frames), int(n_query), int(lpc),
            out_mel.ctypes.data_as(f32p), out_mu.ctypes.data_as(f32p) if out_mu is not None else None,
            ctypes.byref(c_enc_ms), ctypes.byref(c_est_ms),
        )
        if not ok:
            raise RuntimeError(f"tf_lk_flow_decode failed: {_last_error(self._lib)}")
        if out_mu is not None:
            return out_mel, out_mu, float(c_enc_ms.value), float(c_est_ms.value)
        return out_mel, float(c_enc_ms.value), float(c_est_ms.value)

    @native_call
    def vocode(
        self, mel: np.ndarray, *, padded_frames: int | None = None, seed: int, lpc: int = 2
    ) -> tuple[np.ndarray, float]:
        m = np.ascontiguousarray(mel, dtype=np.float32)
        if m.ndim != 2 or m.shape[0] != 80:
            raise ValueError(f"mel must have shape (80, frames), got {m.shape}")
        n_frames = int(m.shape[1])
        if n_frames <= 0:
            return np.zeros(0, dtype=np.float32), 0.0
        p_frames = n_frames if padded_frames is None else int(padded_frames)
        out_wav = np.empty(min(n_frames, p_frames) * _UPSAMPLE_PER_FRAME, dtype=np.float32)
        c_ms = ctypes.c_double(0.0)
        f32p = ctypes.POINTER(ctypes.c_float)
        ok = self._lib.tf_lk_vocode(
            self._handle, m.ctypes.data_as(f32p), n_frames, p_frames,
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), int(lpc),
            out_wav.ctypes.data_as(f32p), ctypes.byref(c_ms),
        )
        if not ok:
            raise RuntimeError(f"tf_lk_vocode failed: {_last_error(self._lib)}")
        return out_wav, float(c_ms.value)


def _tfw_path_for_source(
    source: pathlib.Path, *, s3gen_path: pathlib.Path | None = None, include_q8: bool = False, cache_dir: pathlib.Path | None = None
) -> pathlib.Path:
    base = cache_dir if cache_dir is not None else default_cache_dir("loudkit")
    base.mkdir(parents=True, exist_ok=True)
    key_src = f"{source.resolve()}|{s3gen_path.resolve() if s3gen_path else ''}|q8={int(include_q8)}"
    digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:16]
    return base / f"{source.stem if source.is_file() else source.name}_{digest}.tfw"


class BareMetalLoudkitTTS:
    """Zero-PyTorch standalone LoudKit / Chatterbox bare-Metal synthesizer."""

    def __init__(
        self,
        handle: BareMetalLoudkitHandle,
        *,
        profile: str = "interactive",
        quant: str = "auto",
        vocoder_ragged: bool = True,
        lpc: int | None = None,
    ) -> None:
        self.handle = handle
        self.profile = profile
        self.quant = quant
        self.vocoder_ragged = vocoder_ragged
        self.lpc = _resolve_lpc(profile, lpc)
        self.meta = handle.meta
        self.config = handle.config
        manifest = self.meta.get("manifest")
        self._manifest: dict[str, Any] = dict(manifest) if isinstance(manifest, dict) else {}

    @classmethod
    def from_checkpoint(
        cls,
        source: str | pathlib.Path,
        *,
        s3gen_path: str | pathlib.Path | None = None,
        profile: str = "interactive",
        quant: str = "auto",
        vocoder_ragged: bool = True,
        include_q8: bool = False,
        cache_dir: str | pathlib.Path | None = None,
        lpc: int | None = None,
    ) -> BareMetalLoudkitTTS:
        src = pathlib.Path(source)
        s3p = pathlib.Path(s3gen_path) if s3gen_path is not None else None
        cdir = pathlib.Path(cache_dir) if cache_dir is not None else None
        want_q8 = include_q8 or quant.lower() == "q8"
        tfw_path = _tfw_path_for_source(src, s3gen_path=s3p, include_q8=want_q8, cache_dir=cdir)
        pack_loudkit_weights(src, tfw_path, s3gen_path=s3p, include_q8=want_q8)
        return cls(
            BareMetalLoudkitHandle(tfw_path), profile=profile, quant=quant, vocoder_ragged=vocoder_ragged, lpc=lpc
        )

    def close(self) -> None:
        self.handle.close()

    def load_voice(self, voice_path: str | pathlib.Path) -> dict[str, np.ndarray]:
        return load_voice_profile_arrays(voice_path)

    def synthesize_tokens(
        self,
        text_tokens: np.ndarray | Sequence[int],
        voice: Mapping[str, np.ndarray],
        *,
        seed: int = 7,
        max_new_tokens: int | None = None,
        temperature: float = 0.8,
        repetition_penalty: float = 1.2,
        min_p: float = 0.05,
        cfg_weight: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, float]]:
        t_start = time.perf_counter()
        txt = np.asarray(text_tokens, dtype=np.int32).reshape(-1)
        sampling = self._manifest.get("sampling_defaults", {})
        cap = int(max_new_tokens if max_new_tokens is not None else sampling.get("max_new_tokens", 255))
        eos_cfg = self._manifest.get("eos_floor", {})
        floor = max(
            int(eos_cfg.get("min_tokens_floor", 10)),
            int(int(txt.size) * float(eos_cfg.get("min_tokens_text_ratio", 1.2))),
        )
        tokens, _, _, t3_ms = self.handle.t3_generate(
            txt, voice["speaker_embedding"], voice["cond_prompt_tokens"],
            seed=seed, max_new_tokens=cap, eos_floor=floor, temperature=temperature,
            repetition_penalty=repetition_penalty, min_p=min_p,
            silence_ids=list(self._manifest.get("silence_token_ids", ())),
            quant=self.quant, cfg_weight=cfg_weight, lpc=self.lpc,
        )
        stop = int(self.config["t3_stop_speech"])
        speech = [t for t in tokens if t != stop and t < int(self.config["t3_start_speech"])]
        if not speech:
            return np.zeros(0, dtype=np.float32), {
                "t3_ms": t3_ms, "flow_enc_ms": 0.0, "flow_est_ms": 0.0, "voc_ms": 0.0,
                "total_ms": (time.perf_counter() - t_start) * 1000.0, "n_tokens": 0.0,
            }
        static_len = int(self.config["static_length"])
        row, cond, p_frames, n_q = frame_flow_window(
            speech, voice["prompt_tokens"], voice["prompt_mel"],
            static_length=static_len or None,
            static_prompt_tokens=int(self.config["static_prompt_tokens"]) or None,
            pad_token_id=int(self.config["pad_token_id"]), max_speech_tokens=None,
        )
        flow_res = self.handle.flow_decode(
            row, cond, voice["flow_embedding"], seed=derive_seed(seed, _STREAM_FLOW),
            prompt_frames=p_frames, n_query=n_q, lpc=self.lpc,
        )
        mel, enc_ms, est_ms = flow_res[0], flow_res[1], flow_res[2]
        p_voc = vocoder_padded_frames(
            int(mel.shape[1]), static_length=static_len or None,
            ragged=self.vocoder_ragged, right_context=_VOCODER_RIGHT_CONTEXT,
        )
        wav, voc_ms = self.handle.vocode(
            mel, padded_frames=p_voc, seed=derive_seed(seed, _STREAM_VOCODER), lpc=self.lpc
        )
        return wav, {
            "t3_ms": t3_ms, "flow_enc_ms": enc_ms, "flow_est_ms": est_ms,
            "flow_ms": enc_ms + est_ms, "voc_ms": voc_ms,
            "total_ms": (time.perf_counter() - t_start) * 1000.0, "n_tokens": float(len(speech)),
        }


class TinyFusedTokenGenerator:
    """``loudkit.contracts.TokenGenerator`` backed by bare-Metal ``libtf_loudkit``."""

    def __init__(self, handle: BareMetalLoudkitHandle, config: Any, *, quant: str = "auto", lpc: int = 2) -> None:
        self._handle = handle
        self.config = config
        self._quant = quant
        self._lpc = lpc
        self.tinyfused: dict[str, Any] = {
            "engine": "loudkit-metal", "device": handle.device_name, "quant": quant,
            "precision": handle.precision(quant), "calls": 0, "last_ms": 0.0, "last_error": None,
        }

    def generate(
        self,
        text_tokens: np.ndarray,
        voice: Any,
        *,
        sampler: Any,
        max_new_tokens: int | None = None,
        prefix: Sequence[int] = (),
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[int]:
        from loudkit.errors import CancelledError  # type: ignore[import-not-found]
        from loudkit.models.windowing import eos_floor  # type: ignore[import-not-found]
        from loudkit.sampler import LRSamplerV1  # type: ignore[import-not-found]

        cap = int(self.config.sampling.max_new_tokens if max_new_tokens is None else max_new_tokens)
        floor = int(eos_floor(len(text_tokens), self.config))
        stop = int(self.config.stop_speech_token)
        if type(sampler) is LRSamplerV1:
            cfg = sampler.config
            try:
                tokens, peak_at, peak_prob, ms = self._handle.t3_generate(
                    text_tokens, voice.speaker_embedding, voice.cond_prompt_tokens,
                    seed=int(sampler.seed), max_new_tokens=cap, eos_floor=floor,
                    temperature=float(cfg.temperature), repetition_penalty=float(cfg.repetition_penalty),
                    min_p=float(cfg.min_p), silence_ids=tuple(cfg.silence_token_ids),
                    observe_eos=(getattr(sampler, "_stop_token", None) is not None),
                    prefix=prefix, quant=self._quant, lpc=self._lpc, should_cancel=should_cancel,
                )
            except InterruptedError as exc:
                raise CancelledError("decode cancelled") from exc
            except Exception as exc:
                accelerator_failed(self.tinyfused, exc, "tinyfused_metal.loudkit.token_generator")
            if peak_at >= 0:
                sampler.absorb_peak(peak_at, peak_prob)
            self.tinyfused["calls"] += 1
            self.tinyfused["last_ms"] = ms
            return tokens

        return self._generate_custom_sampler(
            text_tokens, voice, sampler=sampler, cap=cap, floor=floor, stop=stop,
            prefix=prefix, should_cancel=should_cancel,
        )

    def _generate_custom_sampler(
        self,
        text_tokens: np.ndarray,
        voice: Any,
        *,
        sampler: Any,
        cap: int,
        floor: int,
        stop: int,
        prefix: Sequence[int],
        should_cancel: Callable[[], bool] | None,
    ) -> list[int]:
        from loudkit.errors import CancelledError

        t0 = time.perf_counter()
        vocab = int(self._handle.config["t3_speech_vocab"])
        fused = int(self._handle.config["decode_mode"]) == 1
        pref_list = [int(t) for t in prefix]
        if fused and len(pref_list) % 2 == 1:
            pref_list = pref_list[:-1]
        logits = self._handle.t3_prefill(
            text_tokens, voice.speaker_embedding, voice.cond_prompt_tokens, prefix=pref_list, lpc=self._lpc
        )
        out = run_stepwise_t3_decode(
            logits, pref_list=pref_list, fused=fused, vocab=vocab, max_new_tokens=cap,
            eos_floor=floor, stop_token=stop, sampler=sampler, should_cancel=should_cancel,
            cancel_exc_type=CancelledError,
            head2_fn=lambda tok_a: self._handle.t3_step(tok_a, mode=1, quant=self._quant, lpc=self._lpc),
            step_fn=lambda tok_a, tok_b, pair: self._handle.t3_step(
                tok_a, tok_b, mode=2 if fused else 0,
                speech_pos=(len(pref_list) // 2 if fused else len(pref_list)) + pair + 1,
                quant=self._quant, lpc=self._lpc,
            ),
            copy_for_floor=True,
        )
        self.tinyfused["calls"] += 1
        self.tinyfused["last_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def teacher_forced_logits(self, text_tokens: np.ndarray, voice: Any, forced: Sequence[int]) -> np.ndarray:
        try:
            return self._handle.t3_teacher_forced(
                text_tokens, voice.speaker_embedding, voice.cond_prompt_tokens, forced, lpc=self._lpc
            )
        except Exception as exc:
            accelerator_failed(self.tinyfused, exc, "tinyfused_metal.loudkit.teacher_forced_logits")


class TinyFusedMelDecoder:
    """``loudkit.contracts.MelDecoder`` backed by bare-Metal Conformer FP32 + U-Net FP16."""

    def __init__(self, handle: BareMetalLoudkitHandle, config: Any, *, lpc: int = 2) -> None:
        self._handle = handle
        self.config = config
        self._lpc = lpc
        self.tinyfused: dict[str, Any] = {
            "engine": "loudkit-metal", "device": handle.device_name,
            "calls": 0, "last_enc_ms": 0.0, "last_est_ms": 0.0, "last_error": None,
        }

    def decode(self, tokens: Sequence[int], voice: Any, *, seed: int) -> np.ndarray:
        from loudkit.models.windowing import frame_windows

        framed = frame_windows(self.config, tokens, voice)
        guidance_mode = 1 if self.config.guidance == "cfg_dual_path" else 0
        try:
            res = self._handle.flow_decode(
                framed.row[0], framed.cond[0], voice.flow_embedding, seed=seed,
                euler_steps=int(self.config.euler_steps), guidance_mode=guidance_mode,
                guidance_rate=float(self.config.guidance_rate),
                prompt_frames=int(framed.prompt_frames), n_query=int(framed.n), lpc=self._lpc,
            )
        except Exception as exc:
            accelerator_failed(self.tinyfused, exc, "tinyfused_metal.loudkit.mel_decoder")
        mel, enc_ms, est_ms = res[0], res[1], res[2]
        self.tinyfused["calls"] += 1
        self.tinyfused["last_enc_ms"] = enc_ms
        self.tinyfused["last_est_ms"] = est_ms
        return mel


class TinyFusedVocoder:
    """``loudkit.contracts.Vocoder`` backed by bare-Metal STRICT FP32 HiFT."""

    def __init__(self, handle: BareMetalLoudkitHandle, config: Any, *, ragged: bool = True, lpc: int = 2) -> None:
        self._handle = handle
        self.config = config
        self.ragged = ragged
        self._lpc = lpc
        self.tinyfused: dict[str, Any] = {
            "engine": "loudkit-metal", "device": handle.device_name, "ragged": ragged,
            "calls": 0, "last_ms": 0.0, "last_error": None,
        }

    def synthesize(self, mel: np.ndarray, voice: Any, *, seed: int) -> np.ndarray:
        del voice
        win = self.config.window
        static_len = None if win.static_length is None else int(win.max_speech_tokens)
        p_frames = vocoder_padded_frames(
            int(mel.shape[1]), static_length=static_len, ragged=self.ragged, right_context=_VOCODER_RIGHT_CONTEXT
        )
        try:
            wav, ms = self._handle.vocode(mel, padded_frames=p_frames, seed=seed, lpc=self._lpc)
        except Exception as exc:
            accelerator_failed(self.tinyfused, exc, "tinyfused_metal.loudkit.vocoder")
        self.tinyfused["calls"] += 1
        self.tinyfused["last_ms"] = ms
        return wav


def build_metal_engine(
    ckpt: Any, execution: Any, algorithm: Any, *, settings: Mapping[str, Any] | None = None
) -> Any:
    """``loudkit`` backend builder assembling a bare-Metal ``Engine`` (zero PyTorch!)."""
    from loudkit.engine import Engine  # type: ignore[import-not-found]

    settings = dict(_HOOK_CONFIG) if settings is None else settings
    profile = str(settings.get("profile", "interactive"))
    quant = str(settings.get("quant", "auto"))
    lpc = _resolve_lpc(profile, None)
    want_q8 = quant.lower() == "q8"
    cdir = pathlib.Path(settings["cache_dir"]) if settings.get("cache_dir") else None
    ckpt_path = pathlib.Path(ckpt.path)
    tfw_path = _tfw_path_for_source(ckpt_path, include_q8=want_q8, cache_dir=cdir)
    pack_loudkit_weights(ckpt_path, tfw_path, include_q8=want_q8)
    handle = BareMetalLoudkitHandle(tfw_path)
    ragged = (
        bool(execution.vocoder_ragged)
        if getattr(execution, "vocoder_ragged", None) is not None
        else bool(settings.get("vocoder_ragged", True))
    )
    engine = Engine(
        frontend=build_loudkit_text_frontend(ckpt),
        token_generator=TinyFusedTokenGenerator(handle, algorithm, quant=quant, lpc=lpc),
        mel_decoder=TinyFusedMelDecoder(handle, algorithm, lpc=lpc),
        vocoder=TinyFusedVocoder(handle, algorithm, ragged=ragged, lpc=lpc),
        algorithm=algorithm,
        execution=execution,
        backend="tinyfused-metal",
        checkpoint_sha256=ckpt.file_digest,
        checkpoint_path=str(ckpt.path),
    )
    object.__setattr__(
        engine,
        "tinyfused",
        {
            "engine": "loudkit-metal", "device": handle.device_name, "quant": quant,
            "precision": handle.precision(quant), "vocoder_ragged": ragged,
            "profile": profile, "tfw_path": str(tfw_path),
        },
    )
    return engine


@legacy_install("loudkit")
def install(
    *,
    profile: str = "interactive",
    quant: str = "auto",
    vocoder_ragged: bool = True,
    intercept_mps: bool = True,
    cache_dir: str | pathlib.Path | None = None,
) -> bool | None:
    """Register ``tinyfused-metal`` in ``loudkit`` and optionally accelerate ``device='mps'``."""
    global _INSTALLED, _HOOK_ACTIVATION
    if profile not in _PROFILE_LPC:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(_PROFILE_LPC)}")
    if quant.lower() not in _QUANT_MAP:
        raise ValueError(f"Unknown quant {quant!r}; expected one of {sorted(_QUANT_MAP)}")
    lk_backends = _prepare_module("loudkit.backends")
    lk_exec = _prepare_module("loudkit.execution")
    if lk_backends is None or lk_exec is None:
        return False
    with _PATCH_LOCK:
        if _PATCHES:
            return None if _INSTALLED else False
        activation = _HOOK_ACTIVATION
    targets = resolve_loudkit_targets(
        _dropin, lk_backends, lk_exec, stock_device="mps", intercept=intercept_mps, need_default_exec=True
    )
    if targets is None:
        return False
    registry, stock_devices, original_require, execution = targets
    settings = {
        "profile": profile, "quant": quant, "vocoder_ragged": bool(vocoder_ragged),
        "intercept_mps": bool(intercept_mps),
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
    }
    planned = plan_loudkit_patches(
        _dropin, lk_backends, lk_exec, device_name="tinyfused-metal", stock_device="mps",
        builder_backend="metal", build_engine_fn=build_metal_engine, registry=registry,
        stock_devices=stock_devices, original_require=original_require, settings=settings,
        intercept=intercept_mps, activation=activation, execution=execution, vocoder_ragged=vocoder_ragged,
    )
    def _set_act(act: Activation) -> None:
        global _HOOK_ACTIVATION
        _HOOK_ACTIVATION = act

    def _on_committed() -> None:
        global _INSTALLED
        _INSTALLED = True

    return commit_loudkit_patches(
        _dropin, _PATCH_LOCK, _PATCHES, planned, _HOOK_CONFIG, settings,
        activation, lambda: _HOOK_ACTIVATION, _set_act,
        on_already_installed=lambda: None if _INSTALLED else False,
        on_committed=_on_committed,
    )


@engine_uninstall("loudkit")
def uninstall() -> None:
    """Restore every ``loudkit`` attribute and registry entry patched by :func:`install`."""
    global _INSTALLED

    def _set_act(act: Activation) -> None:
        global _HOOK_ACTIVATION
        _HOOK_ACTIVATION = act

    with _PATCH_LOCK:
        uninstall_loudkit_patches(
            _dropin, _PATCH_LOCK, _PATCHES, _HOOK_CONFIG, lambda: _HOOK_ACTIVATION, _set_act
        )
        _INSTALLED = False


def is_installed() -> bool:
    """Return whether the ``loudkit`` drop-in backend hook is currently active."""
    with _PATCH_LOCK:
        return _INSTALLED


def inspect_tfw(tfw_path: str | pathlib.Path) -> dict[str, Any]:
    """Read and validate a packed LoudKit ``.tfw.json`` sidecar."""
    path = pathlib.Path(tfw_path)
    meta = validate_tfw(path)
    sidecar = pathlib.Path(f"{path}.json")
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Malformed sidecar JSON: {sidecar}")
    return dict(meta)
