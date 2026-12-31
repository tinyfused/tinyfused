# SPDX-License-Identifier: MIT
"""Zero-PyTorch Bare-CUDA accelerator & drop-in backend for LoudKit and Chatterbox."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib
import json
import math
import os
import pathlib
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from weakref import WeakValueDictionary

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import NDArray  # type: ignore[import-not-found]
from tinyfused_runtime.engines.loudkit import (
    DRAW_CB_TYPE as _DRAW_CB_TYPE,
    MEL_BINS as _MEL_BINS,
    TOKEN_MEL_RATIO as _TOKEN_MEL_RATIO,
    UPSAMPLE_PER_FRAME as _UPSAMPLE_PER_FRAME,
    LoudkitSynthTiming,
    LoudkitVoice as _BaseLoudkitVoice,
    TokenDraws,
    bind_loudkit_lib,
    build_loudkit_text_frontend,
    commit_loudkit_patches,
    derive_stage_seed,
    derive_window_seed,
    eos_floor_from_config as _eos_floor_from_config,
    frame_flow_window,
    make_cancel_cb,
    parse_device_ordinal as _parse_device_ordinal,
    plan_loudkit_patches,
    prepare_t3_arrays,
    resolve_loudkit_targets,
    run_stepwise_t3_decode,
    uninstall_loudkit_patches,
    vocoder_padded_frames,
)

from tinyfused_cuda import _dropin
from tinyfused_cuda._dropin import (
    Activation,
    AttrPatch,
    ItemPatch,
    _prepare_module,
    available_tested_upstream,
    commit_install,
    engine_uninstall,
    legacy_install,
    publish_patches,
    restore_patches,
    retain_displaced,
)
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.packers.loudkit import load_voice_safetensors, pack_loudkit_weights
from tinyfused_cuda.tfw import default_cache_dir, tfw_sidecar_path, validate_tfw

from .._suite import _try_register_pywatch, cdll

__all__ = [
    "BareCudaLoudkitHandle",
    "BareCudaLoudkitTTS",
    "LoudkitSynthTiming",
    "LoudkitVoice",
    "TinyFusedMelDecoder",
    "TinyFusedTokenGenerator",
    "TinyFusedVocoder",
    "TokenDraws",
    "derive_stage_seed",
    "derive_window_seed",
    "frame_flow_window",
    "install",
    "status",
    "uninstall",
]

_QUANT_MODES: dict[str, int] = {"fp16": 0, "bf12": 1, "q8": 2, "q8_g32": 2}
_VOCODER_RIGHT_CONTEXT = 16

_LIB: ctypes.CDLL | None = None
_LIB_LOCK = threading.Lock()
_HOOK_LOCK = threading.RLock()
_HOOK_PATCHES: list[AttrPatch | ItemPatch] = []
_HOOK_ACTIVATION = Activation()
_HOOK_OPTIONS: dict[str, Any] = {}
_HANDLE_CACHE_LOCK = threading.RLock()
_HANDLE_CACHE: WeakValueDictionary[tuple[str, int, bool], BareCudaLoudkitHandle] = (
    WeakValueDictionary()
)


class LoudkitVoice(_BaseLoudkitVoice):
    @classmethod
    def from_safetensors(
        cls,
        path: str | pathlib.Path,
        *,
        emotion_adv: float = 0.5,
        loader: Callable[[str | pathlib.Path], dict[str, Any]] | None = None,
    ) -> LoudkitVoice:
        raw = (loader or load_voice_safetensors)(path)
        return cls(
            speaker_embedding=raw["speaker_embedding"],
            cond_prompt_tokens=raw["cond_prompt_tokens"],
            prompt_tokens=raw["prompt_tokens"],
            prompt_mel=raw["prompt_mel"],
            flow_embedding=raw["flow_embedding"],
            emotion_adv=float(emotion_adv),
            name=str(raw.get("name", "")),
        )


def _repo_root_candidates() -> list[pathlib.Path]:
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / "native" / "cuda").is_dir():
            return [parent]
    return []


def _resolve_library_path() -> pathlib.Path:
    env_dir = os.environ.get("TINYFUSED_CUDA_LIB_DIR")
    pkg_dir = pathlib.Path(__file__).resolve().parent.parent
    candidates = [
        *([pathlib.Path(env_dir) / "libtf_loudkit_cuda.so"] if env_dir else []),
        pkg_dir / "_libs" / "libtf_loudkit_cuda.so",
        *(r / "native" / "cuda" / "engines" / "loudkit" / "libtf_loudkit_cuda.so" for r in _repo_root_candidates()),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    with contextlib.suppress(ImportError, OSError, RuntimeError, FileNotFoundError):
        from tinyfused_cuda import library_path

        resolved = pathlib.Path(library_path("loudkit"))
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "Could not locate libtf_loudkit_cuda.so; build native/cuda/engines/loudkit or set TINYFUSED_CUDA_LIB_DIR"
    )


def _resolve_shader_path(filename: str) -> pathlib.Path:
    env_dir = os.environ.get("TF_CUDA_SHADER_DIR")
    pkg_dir = pathlib.Path(__file__).resolve().parent.parent
    candidates = [
        *([pathlib.Path(env_dir) / filename] if env_dir else []),
        pkg_dir / "_shaders" / filename,
        pkg_dir / "_shaders" / "loudkit" / filename,
        *(
            r / rel
            for r in _repo_root_candidates()
            for rel in (
                pathlib.Path("native") / "cuda" / "engines" / "loudkit" / filename,
                pathlib.Path("native") / "tf_cuda_core" / filename,
            )
        ),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    try:
        from tinyfused_cuda import shader_path

        return pathlib.Path(shader_path(filename, "loudkit"))
    except Exception as exc:
        raise FileNotFoundError(f"Could not locate CUDA shader {filename!r}") from exc


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        lib_path = _resolve_library_path()
        lib = bind_loudkit_lib(cdll(str(lib_path)), cuda=True)
        _try_register_pywatch(lib_path)
        _LIB = lib
        return lib


def _as_quant_id(quant_mode: str | int) -> int:
    if isinstance(quant_mode, int):
        if quant_mode in (0, 1, 2):
            return quant_mode
        raise ValueError(f"Unsupported quant_mode integer: {quant_mode}")
    key = quant_mode.lower().strip()
    if key not in _QUANT_MODES:
        raise ValueError(f"Unsupported quant_mode {quant_mode!r}; expected one of {sorted(_QUANT_MODES)}")
    return _QUANT_MODES[key]


class BareCudaLoudkitHandle(NativeCalls):
    """Thread-safe, use-after-close-guarded native Bare-CUDA LoudKit handle."""

    def __init__(
        self,
        model_path: str | pathlib.Path,
        *,
        s3gen_path: str | pathlib.Path | None = None,
        tfw_path: str | pathlib.Path | None = None,
        device_id: int = 0,
        estimator_fp32: bool = False,
        force_pack: bool = False,
    ) -> None:
        self._handle: int | None = None
        self.lib = _load_lib()
        self.model_path = pathlib.Path(model_path)
        self.device_id = int(device_id)
        if tfw_path is None:
            key_src = str(self.model_path.resolve())
            if s3gen_path is not None:
                key_src += "|" + str(pathlib.Path(s3gen_path).resolve())
            key_src += f"|est32={int(estimator_fp32)}"
            digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:12]
            resolved_tfw = default_cache_dir("loudkit") / f"loudkit_{digest}.tfw"
        else:
            resolved_tfw = pathlib.Path(tfw_path)

        pack_loudkit_weights(
            self.model_path, resolved_tfw, s3gen_path=s3gen_path, estimator_fp32=estimator_fp32, force=force_pack
        )
        self.tfw_path = resolved_tfw
        validate_tfw(self.tfw_path)
        meta = json.loads(tfw_sidecar_path(self.tfw_path).read_text(encoding="utf-8"))
        self.config: dict[str, Any] = dict(meta["config"])
        self.model_variant: str = str(meta.get("model_variant", "loudr-1"))
        self.silence_token_ids: tuple[int, ...] = tuple(int(tok) for tok in meta.get("silence_token_ids", ()))

        handle = self.lib.tf_lk_create(
            str(_resolve_shader_path("tf_cuda_common.cuh")).encode("utf-8"),
            str(_resolve_shader_path("tf_cuda_conv1d.cuh")).encode("utf-8"),
            str(_resolve_shader_path("tf_loudkit_cuda.cuh")).encode("utf-8"),
            str(self.tfw_path).encode("utf-8"),
            int(self.device_id),
        )
        if not handle:
            self._raise_native("tf_lk_create")
        self._handle = int(handle)
        dev_raw = self.lib.tf_lk_device_name(self._handle)
        cubin_raw = self.lib.tf_lk_cubin_path(self._handle)
        self.device_name: str = dev_raw.decode("utf-8", errors="replace") if dev_raw else ""
        self.cubin_path: str = cubin_raw.decode("utf-8", errors="replace") if cubin_raw else ""

    def _raise_native(self, where: str) -> None:
        err = self.lib.tf_lk_last_error()
        raise RuntimeError(f"{where} failed: {err.decode('utf-8', errors='replace') if err else 'unknown native error'}")

    def _eff_cfg_weight(self, cfg_weight: float | None) -> float:
        return float(cfg_weight) if cfg_weight is not None else (0.5 if int(self.config.get("t3_cfg_batch", 1)) >= 2 else 0.0)

    @native_call
    def audit_kernels(self) -> tuple[int, int, str]:
        max_loc, max_reg, buf = ctypes.c_int(0), ctypes.c_int(0), ctypes.create_string_buffer(32768)
        rc = int(self.lib.tf_lk_audit_kernels(self._handle, ctypes.byref(max_loc), ctypes.byref(max_reg), buf, len(buf)))
        if rc < 0:
            self._raise_native("tf_lk_audit_kernels")
        return int(max_loc.value), int(max_reg.value), buf.value.decode("utf-8", errors="replace")

    @native_call
    def bf12_stats(self) -> dict[str, int]:
        hi8, lo4, n_esc = ctypes.c_int64(0), ctypes.c_int64(0), ctypes.c_int(0)
        n_mats = int(self.lib.tf_lk_bf12_stats(self._handle, ctypes.byref(hi8), ctypes.byref(lo4), ctypes.byref(n_esc)))
        if n_mats < 0:
            self._raise_native("tf_lk_bf12_stats")
        return {"n_matrices": n_mats, "hi8_bytes": int(hi8.value), "lo4_bytes": int(lo4.value), "n_escapes": int(n_esc.value)}

    @native_call
    def philox_kat(self, ctrs: NDArray[Any], keys: NDArray[Any]) -> NDArray[Any]:
        c_arr = np.ascontiguousarray(ctrs, dtype=np.uint32)
        k_arr = np.ascontiguousarray(keys, dtype=np.uint32)
        if c_arr.ndim != 2 or c_arr.shape[1] != 4 or k_arr.shape != (c_arr.shape[0], 2):
            raise ValueError("Expected ctrs shape (N, 4) and keys shape (N, 2)")
        out = np.empty_like(c_arr)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        if int(self.lib.tf_lk_philox_kat(self._handle, c_arr.ctypes.data_as(u32p), k_arr.ctypes.data_as(u32p), out.ctypes.data_as(u32p), int(c_arr.shape[0]))) != 0:
            self._raise_native("tf_lk_philox_kat")
        return out

    @native_call
    def t3_generate(
        self,
        text_tokens: Sequence[int] | NDArray[Any],
        speaker_embedding: NDArray[Any],
        cond_prompt_tokens: Sequence[int] | NDArray[Any],
        *,
        emotion_adv: float = 0.5,
        prefix: Sequence[int] = (),
        silence_ids: Sequence[int] | None = None,
        seed: int = 0,
        max_new_tokens: int = 255,
        eos_floor: int = 0,
        temperature: float = 0.8,
        rep_penalty: float = 1.2,
        min_p: float = 0.05,
        greedy: bool = False,
        observe_eos: bool = True,
        quant_mode: str | int = "fp16",
        cfg_weight: float | None = None,
        should_cancel: Callable[[], bool] | None = None,
        cancel_exc_type: type[Exception] = RuntimeError,
        draws: TokenDraws | None = None,
    ) -> tuple[list[int], int, float, float]:
        """Run zero-sync CUDA-Graph T3 generation. Returns ``(tokens, peak_at, peak_prob, t3_ms)``."""
        i32p, f32p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
        txt, spkr, ptok, pref = prepare_t3_arrays(text_tokens, speaker_embedding, cond_prompt_tokens, prefix)
        sil_arr = None if silence_ids is None else np.ascontiguousarray(silence_ids, dtype=np.int32).reshape(-1)
        sil_ptr = sil_arr.ctypes.data_as(i32p) if (sil_arr is not None and sil_arr.size > 0) else i32p()
        n_sil = -1 if sil_arr is None else int(sil_arr.size)

        cap = max(int(max_new_tokens), 1)
        out_buf = np.empty(cap, dtype=np.int32)
        peak_at, peak_prob, ms_out = ctypes.c_int(-1), ctypes.c_double(0.0), ctypes.c_double(0.0)
        cancel_cb, _ = make_cancel_cb(should_cancel)
        failure: list[BaseException] = []
        fill = None if draws is None else draws.draw

        def _draw(_ctx: Any, first: int, count: int) -> int:
            try:
                if fill is not None:
                    fill(first, count)
            except BaseException as exc:
                failure.append(exc)
                return -1
            return 0

        draw_cb = _DRAW_CB_TYPE(0) if draws is None else _DRAW_CB_TYPE(_draw)
        n_out = int(
            self.lib.tf_lk_t3_generate(
                self._handle,
                txt.ctypes.data_as(i32p) if txt.size else i32p(), int(txt.size),
                spkr.ctypes.data_as(f32p),
                ptok.ctypes.data_as(i32p), int(ptok.size),
                ctypes.c_float(float(emotion_adv)),
                pref.ctypes.data_as(i32p) if pref.size else i32p(), int(pref.size),
                sil_ptr, n_sil,
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                int(max_new_tokens), int(eos_floor),
                ctypes.c_double(float(temperature)), ctypes.c_double(float(rep_penalty)), ctypes.c_double(float(min_p)),
                int(bool(greedy)), int(bool(observe_eos)), _as_quant_id(quant_mode),
                ctypes.c_float(self._eff_cfg_weight(cfg_weight)),
                out_buf.ctypes.data_as(i32p), cap,
                ctypes.byref(peak_at), ctypes.byref(peak_prob), ctypes.byref(ms_out),
                cancel_cb, ctypes.c_void_p(0),
                draws.pointer if draws else None, draws.rows if draws else 0, draws.stream if draws else None,
                draw_cb, None,
            )
        )
        del pref, sil_arr, cancel_cb, draw_cb
        if failure:
            raise failure[0]
        if n_out == -2:
            raise cancel_exc_type("cancelled during token generation")
        if n_out < 0:
            self._raise_native("tf_lk_t3_generate")
        return out_buf[:n_out].tolist(), int(peak_at.value), float(peak_prob.value), float(ms_out.value)

    @native_call
    def t3_teacher_forced(
        self,
        text_tokens: Sequence[int] | NDArray[Any],
        speaker_embedding: NDArray[Any],
        cond_prompt_tokens: Sequence[int] | NDArray[Any],
        forced: Sequence[int] | NDArray[Any],
        *,
        emotion_adv: float = 0.5,
    ) -> NDArray[Any]:
        i32p, f32p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
        txt, spkr, ptok, frc = prepare_t3_arrays(text_tokens, speaker_embedding, cond_prompt_tokens, forced)
        out = np.empty((int(frc.size) + 1, int(self.config["speech_vocab"])), dtype=np.float32)
        rows = int(
            self.lib.tf_lk_t3_teacher_forced(
                self._handle,
                txt.ctypes.data_as(i32p) if txt.size else i32p(), int(txt.size),
                spkr.ctypes.data_as(f32p),
                ptok.ctypes.data_as(i32p), int(ptok.size),
                ctypes.c_float(float(emotion_adv)),
                frc.ctypes.data_as(i32p) if frc.size else i32p(), int(frc.size),
                out.ctypes.data_as(f32p),
            )
        )
        if rows < 0:
            self._raise_native("tf_lk_t3_teacher_forced")
        return out[:rows]

    @native_call
    def _t3_prefill_for_stepwise(
        self,
        text_tokens: Sequence[int] | NDArray[Any],
        speaker_embedding: NDArray[Any],
        cond_prompt_tokens: Sequence[int] | NDArray[Any],
        emotion_adv: float,
        pref_list: list[int],
        max_new_tokens: int,
        qmode: int,
        cfg_weight: float | None,
        logits: NDArray[np.float32],
    ) -> int:
        i32p, f32p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
        txt, spkr, ptok, pref = prepare_t3_arrays(text_tokens, speaker_embedding, cond_prompt_tokens, pref_list)
        prefill_len = int(
            self.lib.tf_lk_t3_prefill_step(
                self._handle,
                txt.ctypes.data_as(i32p) if txt.size else i32p(), int(txt.size),
                spkr.ctypes.data_as(f32p),
                ptok.ctypes.data_as(i32p), int(ptok.size),
                ctypes.c_float(float(emotion_adv)),
                pref.ctypes.data_as(i32p) if pref.size else i32p(), int(pref.size),
                int(max_new_tokens), qmode, ctypes.c_float(self._eff_cfg_weight(cfg_weight)),
                logits.ctypes.data_as(f32p),
            )
        )
        if prefill_len < 0:
            self._raise_native("tf_lk_t3_prefill_step")
        del pref
        return prefill_len

    @native_call
    def t3_generate_stepwise(
        self,
        text_tokens: Sequence[int] | NDArray[Any],
        speaker_embedding: NDArray[Any],
        cond_prompt_tokens: Sequence[int] | NDArray[Any],
        *,
        sampler: Callable[..., int],
        max_new_tokens: int,
        eos_floor: int,
        stop_token: int,
        emotion_adv: float = 0.5,
        prefix: Sequence[int] = (),
        should_cancel: Callable[[], bool] | None = None,
        quant_mode: str | int = "fp16",
        cfg_weight: float | None = None,
        cancel_exc_type: type[Exception] = RuntimeError,
    ) -> list[int]:
        """Step-by-step host-sampler decode (used for custom ``Sampler`` or per-token cancellation)."""
        if max_new_tokens <= 0:
            return []
        fused = bool(int(self.config.get("has_fusion_mtp2", 0)))
        pref_list = [int(t) for t in prefix]
        if fused and pref_list:
            pref_list = pref_list[: len(pref_list) - (len(pref_list) % 2)]
        vocab = int(self.config["speech_vocab"])
        logits = np.empty(vocab, dtype=np.float32)
        qmode = _as_quant_id(quant_mode)
        prefill_len = self._t3_prefill_for_stepwise(
            text_tokens, speaker_embedding, cond_prompt_tokens, emotion_adv,
            pref_list, max_new_tokens, qmode, cfg_weight, logits,
        )
        p_slots = (len(pref_list) // 2) if fused else len(pref_list)
        logits_ptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        def _head2(tok_a: int) -> NDArray[np.float32]:
            if int(self.lib.tf_lk_t3_head2_logits(self._handle, tok_a, qmode, logits_ptr)) != 0:
                self._raise_native("tf_lk_t3_head2_logits")
            return logits

        def _step(tok_a: int, tok_b: int, pair_idx: int) -> NDArray[np.float32]:
            rc = int(
                self.lib.tf_lk_t3_decode_step_logits(
                    self._handle, tok_a, tok_b, prefill_len + pair_idx, p_slots + pair_idx + 1, qmode, logits_ptr
                )
            )
            if rc != 0:
                self._raise_native("tf_lk_t3_decode_step_logits")
            return logits

        return run_stepwise_t3_decode(
            logits, pref_list=pref_list, fused=fused, vocab=vocab, max_new_tokens=max_new_tokens,
            eos_floor=eos_floor, stop_token=stop_token, sampler=sampler,
            should_cancel=should_cancel, cancel_exc_type=cancel_exc_type,
            head2_fn=_head2, step_fn=_step,
        )

    @native_call
    def flow_decode(
        self,
        row_tokens: NDArray[Any],
        cond_mel: NDArray[Any],
        flow_embedding: NDArray[Any],
        *,
        prompt_frames: int,
        n_speech: int,
        seed: int = 0,
        euler_steps: int | None = None,
        euler_grid: Sequence[float] | None = None,
        guidance: str | None = None,
        guidance_rate: float | None = None,
    ) -> tuple[NDArray[Any], float]:
        if n_speech == 0:
            return np.zeros((_MEL_BINS, 0), dtype=np.float32), 0.0
        row = np.ascontiguousarray(row_tokens, dtype=np.int32).reshape(-1)
        cond = np.ascontiguousarray(cond_mel, dtype=np.float32)
        femb = np.ascontiguousarray(flow_embedding, dtype=np.float32).reshape(-1)
        eff_steps = int(euler_steps if euler_steps is not None else self.config["euler_steps"])
        f32p = ctypes.POINTER(ctypes.c_float)
        grid_arr = None if euler_grid is None else np.ascontiguousarray(euler_grid, dtype=np.float32).reshape(-1)
        grid_ptr = grid_arr.ctypes.data_as(f32p) if grid_arr is not None else f32p()
        g_cfg = int((str(self.config.get("flow_guidance", "single_path")) if guidance is None else guidance) == "cfg_dual_path")
        eff_rate = float(self.config.get("flow_guidance_rate", 0.0) if guidance_rate is None else guidance_rate)
        out_mel = np.empty((_MEL_BINS, int(n_speech) * _TOKEN_MEL_RATIO), dtype=np.float32)
        ms_out = ctypes.c_double(0.0)
        rc = int(
            self.lib.tf_lk_flow_decode(
                self._handle, row.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), int(row.size),
                cond.ctypes.data, femb.ctypes.data_as(f32p), int(prompt_frames), int(n_speech),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF), eff_steps, grid_ptr,
                0 if grid_arr is None else int(grid_arr.size), g_cfg, ctypes.c_float(eff_rate),
                out_mel.ctypes.data, ctypes.byref(ms_out), None,
            )
        )
        if rc < 0:
            self._raise_native("tf_lk_flow_decode")
        del grid_arr
        return out_mel, float(ms_out.value)

    @native_call
    def flow_decode_device(
        self,
        row_tokens: NDArray[Any],
        flow_embedding: NDArray[Any],
        *,
        cond_mel: int,
        prior: int,
        out_mel: int,
        prompt_frames: int,
        n_speech: int,
        euler_steps: int,
    ) -> float:
        row = np.ascontiguousarray(row_tokens, dtype=np.int32).reshape(-1)
        femb = np.ascontiguousarray(flow_embedding, dtype=np.float32).reshape(-1)
        ms_out = ctypes.c_double(0.0)
        rc = self.lib.tf_lk_flow_decode(
            self._handle, row.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), int(row.size),
            cond_mel, femb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(prompt_frames), int(n_speech), ctypes.c_uint64(0), int(euler_steps), None, 0,
            int(str(self.config.get("flow_guidance")) == "cfg_dual_path"),
            ctypes.c_float(float(self.config.get("flow_guidance_rate", 0.0))),
            out_mel, ctypes.byref(ms_out), prior,
        )
        if rc < 0:
            self._raise_native("tf_lk_flow_decode")
        return float(ms_out.value)

    @native_call
    def flow_debug(
        self, row_tokens: NDArray[Any], cond_mel: NDArray[Any], flow_embedding: NDArray[Any], *, seed: int = 0
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        row = np.ascontiguousarray(row_tokens, dtype=np.int32).reshape(-1)
        cond = np.ascontiguousarray(cond_mel, dtype=np.float32)
        femb = np.ascontiguousarray(flow_embedding, dtype=np.float32).reshape(-1)
        t_mel = int(row.size) * _TOKEN_MEL_RATIO
        prior = np.empty((_MEL_BINS, t_mel), dtype=np.float32)
        mu = np.empty((t_mel, _MEL_BINS), dtype=np.float32)
        f32p = ctypes.POINTER(ctypes.c_float)
        rc = int(
            self.lib.tf_lk_flow_debug(
                self._handle, row.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), int(row.size),
                cond.ctypes.data_as(f32p), femb.ctypes.data_as(f32p),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                prior.ctypes.data_as(f32p), mu.ctypes.data_as(f32p),
            )
        )
        if rc != 0:
            self._raise_native("tf_lk_flow_debug")
        return prior, mu

    @native_call
    def voc_synthesize(
        self, mel_ct: NDArray[Any], *, pad_frames: int = 0, seed: int = 0
    ) -> tuple[NDArray[Any], float]:
        mel = np.ascontiguousarray(mel_ct, dtype=np.float32)
        if mel.ndim != 2 or mel.shape[0] != _MEL_BINS:
            raise ValueError(f"Expected mel shape (80, F), got {mel.shape}")
        n_frames = int(mel.shape[1])
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32), 0.0
        eff_pad = max(int(pad_frames), n_frames) if pad_frames > 0 else n_frames
        wav = np.empty(n_frames * _UPSAMPLE_PER_FRAME, dtype=np.float32)
        ms_out = ctypes.c_double(0.0)
        rc = int(
            self.lib.tf_lk_voc_synthesize(
                self._handle, mel.ctypes.data, n_frames, eff_pad,
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                wav.ctypes.data, ctypes.byref(ms_out), None, None, None,
            )
        )
        if rc < 0:
            self._raise_native("tf_lk_voc_synthesize")
        return wav[:rc], float(ms_out.value)

    @native_call
    def voc_synthesize_device(
        self, frames: int, *, mel: int, phases: int, noise: int, wav: int, source: int
    ) -> float:
        ms_out = ctypes.c_double(0.0)
        rc = self.lib.tf_lk_voc_synthesize(
            self._handle, mel, int(frames), int(frames), ctypes.c_uint64(0),
            wav, ctypes.byref(ms_out), phases, noise, source,
        )
        if rc < 0:
            self._raise_native("tf_lk_voc_synthesize")
        return float(ms_out.value)

    @native_close
    def close(self) -> None:
        if self._handle:
            self.lib.tf_lk_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> BareCudaLoudkitHandle:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class BareCudaLoudkitTTS:
    """Standalone zero-PyTorch Bare-CUDA LoudKit / Chatterbox synthesis engine."""

    def __init__(
        self,
        model_path: str | pathlib.Path,
        *,
        s3gen_path: str | pathlib.Path | None = None,
        tfw_path: str | pathlib.Path | None = None,
        device_id: int = 0,
        quant_mode: str = "fp16",
        estimator_fp32: bool = False,
        vocoder_ragged: bool = True,
    ) -> None:
        self.handle = BareCudaLoudkitHandle(
            model_path, s3gen_path=s3gen_path, tfw_path=tfw_path,
            device_id=device_id, estimator_fp32=estimator_fp32,
        )
        self.quant_mode = quant_mode
        self.vocoder_ragged = bool(vocoder_ragged)

    @property
    def sample_rate(self) -> int:
        return int(self.handle.config.get("sample_rate", 24000))

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> BareCudaLoudkitTTS:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def synthesize_tokens(
        self,
        text_tokens: Sequence[int] | NDArray[Any],
        voice: LoudkitVoice | Any,
        *,
        seed: int = 7,
        max_new_tokens: int = 255,
        eos_floor: int | None = None,
        temperature: float = 0.8,
        rep_penalty: float = 1.2,
        min_p: float = 0.05,
        greedy: bool = False,
        quant_mode: str | None = None,
        vocoder_ragged: bool | None = None,
        euler_steps: int | None = None,
    ) -> tuple[NDArray[Any], list[int], LoudkitSynthTiming]:
        cfg = self.handle.config
        txt = np.asarray(text_tokens, dtype=np.int32).reshape(-1)
        floor = max(10, int(math.floor(float(txt.size) * 1.2))) if eos_floor is None else eos_floor
        tokens, _, _, t3_ms = self.handle.t3_generate(
            txt, voice.speaker_embedding, voice.cond_prompt_tokens,
            emotion_adv=float(getattr(voice, "emotion_adv", 0.5)),
            seed=int(seed) & 0xFFFFFFFFFFFFFFFF, max_new_tokens=max_new_tokens, eos_floor=floor,
            temperature=temperature, rep_penalty=rep_penalty, min_p=min_p, greedy=greedy,
            quant_mode=quant_mode or self.quant_mode,
        )
        stop_tok = int(cfg["stop_speech_token"])
        speech = [tok for tok in tokens if tok != stop_tok and 0 <= tok < 6561]
        if not speech:
            return np.zeros(0, dtype=np.float32), tokens, LoudkitSynthTiming(t3_ms, 0.0, 0.0, t3_ms, len(tokens), 0, self.sample_rate)

        use_static = str(cfg.get("window_mode", "static")) == "static"
        static_len = int(cfg.get("static_length", 255)) if use_static else None
        static_prompt = int(cfg.get("static_prompt_tokens", 238)) if use_static else None
        max_speech = int(static_len or 255)
        row, cond, prompt_frames, n_speech = frame_flow_window(
            speech[:max_speech], voice.prompt_tokens, voice.prompt_mel,
            static_length=static_len, static_prompt_tokens=static_prompt,
            pad_token_id=int(cfg.get("pad_token_id", 4254)), max_speech_tokens=max_speech,
        )
        mel, flow_ms = self.handle.flow_decode(
            row, cond, voice.flow_embedding, prompt_frames=prompt_frames, n_speech=n_speech,
            seed=derive_window_seed(seed, 1), euler_steps=euler_steps,
        )
        ragged = self.vocoder_ragged if vocoder_ragged is None else bool(vocoder_ragged)
        pad_frames = vocoder_padded_frames(
            int(mel.shape[1]), static_length=static_len, ragged=ragged, right_context=_VOCODER_RIGHT_CONTEXT
        )
        wav, voc_ms = self.handle.voc_synthesize(mel, pad_frames=pad_frames, seed=derive_window_seed(seed, 2))
        timing = LoudkitSynthTiming(t3_ms, flow_ms, voc_ms, t3_ms + flow_ms + voc_ms, len(tokens), int(wav.size), self.sample_rate)
        return wav, tokens, timing


class TinyFusedTokenGenerator:
    """Drop-in ``loudkit.contracts.TokenGenerator`` backed by Bare-CUDA T3."""

    def __init__(self, handle: BareCudaLoudkitHandle, config: Any, *, quant_mode: str = "fp16") -> None:
        self._handle = handle
        self.config = config
        self._quant_mode = quant_mode

    def generate(
        self,
        text_tokens: NDArray[Any],
        voice: Any,
        *,
        sampler: Any,
        max_new_tokens: int | None = None,
        prefix: Sequence[int] = (),
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[int]:
        cap = int(self.config.sampling.max_new_tokens if max_new_tokens is None else max_new_tokens)
        if cap <= 0:
            return []
        floor = _eos_floor_from_config(int(len(text_tokens)), self.config)
        stop_tok = int(self.config.stop_speech_token)
        emo = float(getattr(voice, "emotion_adv", 0.5))
        cancel_cls: type[Exception] = RuntimeError
        with contextlib.suppress(ImportError):
            cancel_cls = getattr(importlib.import_module("loudkit.errors"), "CancelledError", RuntimeError)

        is_stock = (
            type(sampler).__name__ == "LRSamplerV1"
            and hasattr(sampler, "config")
            and hasattr(sampler, "seed")
            and hasattr(sampler, "absorb_peak")
            and getattr(sampler, "_eos_floor", floor) == floor
            and getattr(sampler, "_stop_token", stop_tok) in (None, stop_tok)
        )
        if is_stock:
            scfg = sampler.config
            tokens, peak_at, peak_prob, _ = self._handle.t3_generate(
                text_tokens, voice.speaker_embedding, voice.cond_prompt_tokens,
                emotion_adv=emo, prefix=prefix, silence_ids=tuple(int(x) for x in scfg.silence_token_ids),
                seed=int(sampler.seed), max_new_tokens=cap, eos_floor=floor,
                temperature=float(scfg.temperature), rep_penalty=float(scfg.repetition_penalty),
                min_p=float(scfg.min_p), greedy=False,
                observe_eos=(getattr(sampler, "_stop_token", None) is not None),
                quant_mode=self._quant_mode, should_cancel=should_cancel, cancel_exc_type=cancel_cls,
            )
            if peak_at >= 0:
                sampler.absorb_peak(peak_at, peak_prob)
            return tokens

        return self._handle.t3_generate_stepwise(
            text_tokens, voice.speaker_embedding, voice.cond_prompt_tokens,
            sampler=sampler, max_new_tokens=cap, eos_floor=floor, stop_token=stop_tok,
            emotion_adv=emo, prefix=prefix, should_cancel=should_cancel,
            quant_mode=self._quant_mode, cancel_exc_type=cancel_cls,
        )

    def teacher_forced_logits(self, text_tokens: NDArray[Any], voice: Any, forced: Sequence[int]) -> NDArray[Any]:
        return self._handle.t3_teacher_forced(
            text_tokens, voice.speaker_embedding, voice.cond_prompt_tokens, forced,
            emotion_adv=float(getattr(voice, "emotion_adv", 0.5)),
        )


class TinyFusedMelDecoder:
    """Drop-in ``loudkit.contracts.MelDecoder`` backed by Bare-CUDA Flow."""

    def __init__(self, handle: BareCudaLoudkitHandle, config: Any) -> None:
        self._handle = handle
        self.config = config

    def decode(self, tokens: Sequence[int], voice: Any, *, seed: int) -> NDArray[Any]:
        win = self.config.window
        pad_id = win.pad_token_id
        if pad_id is None:
            sil = getattr(self.config.sampling, "silence_token_ids", ())
            pad_id = int(sil[0]) if sil else int(self._handle.config.get("pad_token_id", 4254))
        row, cond, prompt_frames, n_speech = frame_flow_window(
            tokens, voice.prompt_tokens, voice.prompt_mel,
            static_length=win.static_length, static_prompt_tokens=win.static_prompt_tokens,
            pad_token_id=int(pad_id), max_speech_tokens=int(win.max_speech_tokens),
        )
        mel, _ = self._handle.flow_decode(
            row, cond, voice.flow_embedding, prompt_frames=prompt_frames, n_speech=n_speech,
            seed=int(seed), euler_steps=int(self.config.euler_steps), euler_grid=self.config.euler_grid,
            guidance=str(self.config.guidance), guidance_rate=float(self.config.guidance_rate),
        )
        return mel


class TinyFusedVocoder:
    """Drop-in ``loudkit.contracts.Vocoder`` backed by Bare-CUDA Strict-FP32 HiFT."""

    def __init__(self, handle: BareCudaLoudkitHandle, config: Any, *, ragged: bool = False) -> None:
        self._handle = handle
        self.config = config
        self.ragged = bool(ragged)

    def synthesize(self, mel: NDArray[Any], voice: Any, *, seed: int) -> NDArray[Any]:
        del voice
        mel_arr = np.asarray(mel, dtype=np.float32)
        n_frames = int(mel_arr.shape[1])
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)
        pad_frames = vocoder_padded_frames(
            n_frames, static_length=self.config.window.static_length,
            ragged=self.ragged, right_context=_VOCODER_RIGHT_CONTEXT,
        )
        if n_frames > pad_frames:
            mel_arr = mel_arr[:, :pad_frames]
        wav, _ = self._handle.voc_synthesize(mel_arr, pad_frames=pad_frames, seed=int(seed))
        return wav


def _get_cached_handle(checkpoint_path: str, device_id: int, estimator_fp32: bool) -> BareCudaLoudkitHandle:
    key = (str(pathlib.Path(checkpoint_path).resolve()), int(device_id), bool(estimator_fp32))
    with _HANDLE_CACHE_LOCK:
        existing = _HANDLE_CACHE.get(key)
        if existing is not None and existing._handle:
            return existing
        handle = BareCudaLoudkitHandle(checkpoint_path, device_id=device_id, estimator_fp32=estimator_fp32)
        _HANDLE_CACHE[key] = handle
        return handle


def _build_loudkit_engine(
    ckpt: Any, execution: Any, algorithm: Any, *, settings: Mapping[str, Any] | None = None
) -> Any:
    lk_engine = importlib.import_module("loudkit.engine")
    opts = dict(_HOOK_OPTIONS) if settings is None else settings
    dev_id = _parse_device_ordinal(getattr(execution, "device", None), int(opts.get("device_id", 0)))
    prec = getattr(execution, "precision", None) or {}
    est_fp32 = bool(opts.get("estimator_fp32", False)) or (str(prec.get("mel_decoder.estimator", "fp16")) == "fp32")
    ragged = bool(opts.get("vocoder_ragged", getattr(execution, "vocoder_ragged", False) or False))
    handle = _get_cached_handle(str(ckpt.path), dev_id, est_fp32)
    return lk_engine.Engine(
        frontend=build_loudkit_text_frontend(ckpt),
        token_generator=TinyFusedTokenGenerator(handle, algorithm, quant_mode=str(opts.get("quant_mode", "fp16"))),
        mel_decoder=TinyFusedMelDecoder(handle, algorithm),
        vocoder=TinyFusedVocoder(handle, algorithm, ragged=ragged),
        algorithm=algorithm,
        execution=execution,
        backend="tinyfused-cuda",
        checkpoint_sha256=getattr(ckpt, "file_digest", ""),
        checkpoint_path=str(ckpt.path),
    )


@legacy_install("loudkit")
def install(
    *,
    replace_cuda: bool = True,
    quant_mode: str = "fp16",
    device_id: int = 0,
    estimator_fp32: bool = False,
    vocoder_ragged: bool | None = None,
) -> Mapping[str, Any] | bool:
    """Register ``"tinyfused-cuda"`` (and optionally replace ``"cuda"``) in ``loudkit``."""
    from . import _chatterbox

    _as_quant_id(quant_mode)
    chatterbox = replace_cuda and _chatterbox.install()
    return (
        _install_loudkit(
            replace_cuda=replace_cuda, quant_mode=quant_mode, device_id=device_id,
            estimator_fp32=estimator_fp32, vocoder_ragged=vocoder_ragged,
        )
        or chatterbox
    )


def _install_loudkit(
    *, replace_cuda: bool, quant_mode: str, device_id: int, estimator_fp32: bool, vocoder_ragged: bool | None
) -> Mapping[str, Any] | bool:
    global _HOOK_ACTIVATION
    if not available_tested_upstream("loudkit", ("loudkit",)):
        return False
    lk_backends = _prepare_module("loudkit.backends")
    try:
        lk_exec = _prepare_module("loudkit.execution")
    except ImportError:
        lk_exec = _prepare_module("loudkit.config")
    if lk_backends is None or lk_exec is None:
        return False
    with _HOOK_LOCK:
        if _HOOK_PATCHES:
            return status() if _HOOK_OPTIONS else False
        activation = _HOOK_ACTIVATION
    targets = resolve_loudkit_targets(_dropin, lk_backends, lk_exec, stock_device="cuda", intercept=replace_cuda)
    if targets is None:
        return False
    registry, stock_devices, original_require, _ = targets
    settings: dict[str, Any] = {
        "replace_cuda": bool(replace_cuda), "quant_mode": quant_mode,
        "device_id": int(device_id), "estimator_fp32": bool(estimator_fp32),
    }
    if vocoder_ragged is not None:
        settings["vocoder_ragged"] = bool(vocoder_ragged)
    planned = plan_loudkit_patches(
        _dropin, lk_backends, lk_exec, device_name="tinyfused-cuda", stock_device="cuda",
        builder_backend="cuda", build_engine_fn=_build_loudkit_engine, registry=registry,
        stock_devices=stock_devices, original_require=original_require, settings=settings,
        intercept=replace_cuda, activation=activation,
    )
    def _set_act(act: Activation) -> None:
        global _HOOK_ACTIVATION
        _HOOK_ACTIVATION = act

    return commit_loudkit_patches(
        _dropin, _HOOK_LOCK, _HOOK_PATCHES, planned, _HOOK_OPTIONS, settings,
        activation, lambda: _HOOK_ACTIVATION, _set_act,
        on_already_installed=lambda: status() if _HOOK_OPTIONS else False,
        on_committed=status,
    )


@engine_uninstall("loudkit")
def uninstall() -> None:
    """Restore ``loudkit`` backend registry and execution device list cleanly."""
    from . import _chatterbox

    def _set_act(act: Activation) -> None:
        global _HOOK_ACTIVATION
        _HOOK_ACTIVATION = act

    uninstall_loudkit_patches(
        _dropin, _HOOK_LOCK, _HOOK_PATCHES, _HOOK_OPTIONS, lambda: _HOOK_ACTIVATION, _set_act
    )
    with _HANDLE_CACHE_LOCK:
        _HANDLE_CACHE.clear()
    _chatterbox.patches.uninstall()


def status() -> dict[str, Any]:
    """Return current drop-in hook installation status."""
    with _HOOK_LOCK:
        return {
            "installed": bool(_HOOK_PATCHES),
            "devices": (
                ["tinyfused-cuda", "cuda"]
                if _HOOK_PATCHES and _HOOK_OPTIONS.get("replace_cuda")
                else (["tinyfused-cuda"] if _HOOK_PATCHES else [])
            ),
            "options": dict(_HOOK_OPTIONS),
        }
