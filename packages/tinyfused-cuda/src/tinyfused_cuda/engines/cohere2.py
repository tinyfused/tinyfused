# SPDX-License-Identifier: MIT
"""Bare-CUDA accelerator and drop-in for CohereLabs/cohere-transcribe-2.0-nano."""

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

from tinyfused_cuda import _cohere2_hook, load_library, shader_path
from tinyfused_cuda._dropin import count_accelerated, engine_uninstall, legacy_install
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.packers.cohere2 import pack_cohere2_weights
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

_LIB: ctypes.CDLL | None = None

# quant mode -> decoder weight format; auto is lossless.
COHERE2_DEC_QUANT = {"auto": "fp16", "fp16": "fp16", "q8": "q8", "bf12": "bf12"}


def _load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_cohere2_lib(load_library("cohere2"), cuda=True)
    return _LIB


@attach_methods({}, destroy_fn="tf_c2_destroy", lib_attr="lib", context_manager=False)
class BareCudaCohere2Handle(NativeCalls):
    MAX_OUT = 4096

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        tfw_path: pathlib.Path | None = None,
        dec_quant: str | None = None,
        enable_bf12: bool = True,
        use_graph: bool = True,
    ):
        self.lib = _load_lib()
        self.model_dir = model_dir
        self.dec_quant = resolve_weight_quant("cohere2", dec_quant, COHERE2_DEC_QUANT)
        self.dec_qmode = {"fp16": 0, "q8": 1, "bf12": 2}[self.dec_quant]
        self.use_graph = 1 if use_graph else 0

        tfw_path = prepare_cohere2_tfw(
            self,
            model_dir,
            tfw_path=tfw_path,
            enc_quant="fp16",
            pack_weights_fn=pack_cohere2_weights,
            default_cache_dir_fn=default_cache_dir,
        )
        common_cuh = shader_path("tf_cuda_common.cuh", "cohere2")
        c2_cuh = shader_path("tf_cohere2_cuda.cuh", "cohere2")
        validate_tfw(tfw_path)
        self._handle = self.lib.tf_c2_create(
            str(common_cuh).encode(),
            str(c2_cuh).encode(),
            str(tfw_path).encode(),
            1 if (enable_bf12 or dec_quant == "bf12") else 0,
        )
        init_cohere2_buffers(self)
        self.cubin_path = self.lib.tf_c2_cubin_path(self._handle).decode()

    @native_call
    def audit_kernels(self) -> tuple[int, dict[str, Any]]:
        buf = ctypes.create_string_buffer(8192)
        max_local = self.lib.tf_c2_audit_kernels(self._handle, buf, 8192)
        return int(max_local), json.loads(buf.value.decode())

    @native_call
    def bf12_stats(self) -> dict[str, Any]:
        esc = ctypes.c_int(0)
        nbytes = ctypes.c_size_t(0)
        ok = self.lib.tf_c2_bf12_stats(
            self._handle, ctypes.byref(esc), ctypes.byref(nbytes)
        )
        return {"built": bool(ok), "total_esc": esc.value, "total_bytes": nbytes.value}

    @native_call
    def transcribe_pcm(
        self,
        audio_f32: np.ndarray,
        prefix_ids: list[int],
        max_new_tokens: int = 256,
        dec_quant: str | None = None,
        use_graph: bool | None = None,
    ) -> tuple[list[int], float, float]:
        a = np.ascontiguousarray(audio_f32, dtype=np.float32)
        pref = (ctypes.c_int * len(prefix_ids))(*prefix_ids)
        qm = (
            {"fp16": 0, "q8": 1, "bf12": 2}[dec_quant]
            if dec_quant is not None
            else self.dec_qmode
        )
        ug = (1 if use_graph else 0) if use_graph is not None else self.use_graph
        n = self.lib.tf_c2_transcribe(
            self._handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(a),
            pref,
            len(prefix_ids),
            int(max_new_tokens),
            qm,
            ug,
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
        """Encode precomputed log-mel features ``[T, 128]`` and decode greedily."""
        return cohere2_transcribe_features_core(
            self, mel_f32, prefix_ids, max_new_tokens, (self.use_graph,), "tf_c2_transcribe_features"
        )

    @native_call
    def debug_stages(
        self,
        audio_f32: np.ndarray,
        prefix_ids: list[int],
        max_layer: int = 24,
        dec_quant: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        a = np.ascontiguousarray(audio_f32, dtype=np.float32)
        pref = (ctypes.c_int * len(prefix_ids))(*prefix_ids)
        t_mel = max(1, len(a) // 160)
        t3 = (((t_mel - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1
        mel_out = np.empty((t_mel, 128), dtype=np.float32)
        enc_out = np.empty((t3, 768), dtype=np.float32)
        logits_out = np.empty((16384,), dtype=np.float32) if max_layer == 24 else None
        out_tm, out_te = ctypes.c_int(0), ctypes.c_int(0)
        qm = (
            {"fp16": 0, "q8": 1, "bf12": 2}[dec_quant]
            if dec_quant is not None
            else self.dec_qmode
        )
        self.lib.tf_c2_debug_stages(
            self._handle,
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(a),
            pref,
            len(prefix_ids),
            int(max_layer),
            qm,
            mel_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_tm),
            enc_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_te),
            logits_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if logits_out is not None
            else None,
        )
        err = self.lib.tf_c2_last_error()
        if err:
            raise RuntimeError(f"tf_c2_debug_stages failed: {err.decode()}")
        return mel_out[: out_tm.value], enc_out[: out_te.value], logits_out


class BareCudaCohere2:
    """Standalone zero-PyTorch / zero-transformers Bare-CUDA Cohere Transcribe 2.0 Nano engine."""

    def __init__(
        self,
        model_dir: pathlib.Path,
        *,
        tfw_path: pathlib.Path | None = None,
        dec_quant: str | None = None,
        enable_bf12: bool = True,
        use_graph: bool = True,
    ):
        self.engine = BareCudaCohere2Handle(
            model_dir,
            tfw_path=tfw_path,
            dec_quant=dec_quant,
            enable_bf12=enable_bf12,
            use_graph=use_graph,
        )
        load_processor_audio_config(self, model_dir)
        self.tinyfused: dict[str, Any] = {
            "accelerated": True,
            "path": "tinyfused",
            "backend": "bare-cuda",
            "device": self.engine.device_name,
            "dec_quant": resolve_weight_quant("cohere2", dec_quant, COHERE2_DEC_QUANT),
            "calls": {"accelerated": 0, "original": 0},
        }

    @classmethod
    def from_pretrained(
        cls,
        hf_id_or_path: str | pathlib.Path = "CohereLabs/cohere-transcribe-2.0-nano",
        *,
        tfw_path: pathlib.Path | None = None,
        dec_quant: str | None = None,
        enable_bf12: bool = True,
        use_graph: bool = True,
        cache_dir: Any = None,
    ) -> "BareCudaCohere2":
        mdir = _cohere2_hook._resolve_model_dir(hf_id_or_path, {"cache_dir": cache_dir})
        return cls(
            mdir,
            tfw_path=tfw_path,
            dec_quant=dec_quant,
            enable_bf12=enable_bf12,
            use_graph=use_graph,
        )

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
        dec_quant: str | None = None,
        use_graph: bool | None = None,
    ) -> TranscriptionResult:
        return run_cohere2_transcribe(
            self,
            lambda ch, pids: self.engine.transcribe_pcm(
                ch,
                pids,
                max_new_tokens=max_new_tokens,
                dec_quant=dec_quant,
                use_graph=use_graph,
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
        )

    def close(self) -> None:
        self.engine.close()


@legacy_install("cohere2")
def install(
    *,
    enc_quant: str = "fp16",
    dec_quant: str | None = None,
    profile: str = "interactive",
    lazy_torch: bool = True,
) -> bool | None:
    """Install the fail-closed drop-in on CohereAsrV2ForConditionalGeneration.from_pretrained."""
    if enc_quant != "fp16":
        raise ValueError(f"cohere2 on CUDA encodes in fp16 only, not {enc_quant!r}")
    quant = resolve_weight_quant("cohere2", dec_quant, COHERE2_DEC_QUANT)
    record = {
        "backend": "bare-cuda",
        "profile": profile,
        "enc_quant": enc_quant,
        "dec_quant": quant,
    }
    return _cohere2_hook.install(
        lambda directory: BareCudaCohere2Handle(
            directory, dec_quant=dec_quant, enable_bf12=quant == "bf12"
        ),
        record=record,
        lazy_torch=lazy_torch,
    )


@engine_uninstall("cohere2")
def uninstall() -> None:
    """Restore the original attribute exactly; idempotent."""
    _cohere2_hook.uninstall()
