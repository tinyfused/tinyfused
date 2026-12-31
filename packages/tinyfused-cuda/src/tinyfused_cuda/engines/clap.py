# SPDX-License-Identifier: MIT
"""Fused CLAP audio and text embeddings using the native GPU engine."""

from __future__ import annotations

import ctypes as C
import importlib
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _clap
from tinyfused_runtime.engines.clap import (
    EMBEDDING_DIM,
    FRAMES,
    SAMPLE_RATE,
    ClapEngineBase,
    _BATCH_CHUNK,
    _MAX_SAMPLES,
    audio_features,
    batch_parts,
    bind_clap_lib,
    join_batch_answers,
    load_hf_clap,
    prepare_audio_device_inputs,
    prepare_text_device_inputs,
    resolve_audio_fusion,
)

from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.packers.clap import (
    MODEL_ID,
    PACK_VERSION,
    PACKER_FORMAT,
    _ArrayCheckpoint,
    _write_clap_pack,
    pack_clap_weights,
    pack_laion_clap_weights,
)
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _dropin
from .._suite import cdll

_FRAMES_AT_ONCE = 4096
_LONGEST_WAVE = 600 * SAMPLE_RATE  # longer recordings stay on the CPU instead of filling the card


def _log_mel_on_card(device: Any, wave: Any, size: int, hop: int, filters: Any) -> Any:
    """Return `[frames, bands]` in decibels as the library computes it, or None where it has to do it itself."""
    torch = _dropin.torch_module()
    if (
        device.type != "cuda"
        or torch.cuda._is_in_bad_fork()
        or not isinstance(wave, np.ndarray)
        or wave.ndim != 1
        or wave.dtype not in (np.float32, np.float64)
        or not size // 2 < wave.size <= _LONGEST_WAVE
        or not isinstance(filters, np.ndarray)
        or filters.shape[0] != size // 2 + 1
    ):
        return None
    try:
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            samples = torch.from_numpy(np.require(wave, requirements=("C", "W", "A"))).to(device).double()
            half = size // 2
            samples = torch.cat((samples[1 : half + 1].flip(0), samples, samples[-half - 1 : -1].flip(0)))
            window = torch.from_numpy(np.hanning(size + 1)[:-1].copy()).to(device)
            bands = torch.from_numpy(np.asarray(filters, dtype=np.float64)).to(device)
            parts = []
            for frames in samples.unfold(0, size, hop).split(_FRAMES_AT_ONCE):
                spectrum = torch.view_as_real(torch.fft.rfft(frames * window).to(torch.complex64)).double()
                power = spectrum.square().sum(-1) @ bands
                parts.append((10.0 * power.clamp_min(1e-10).log10()).float())
            return torch.cat(parts).cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        return None


def _load(lib_path: str | Path | None) -> C.CDLL:
    if lib_path is not None:
        lib = cdll(os.fspath(lib_path))
    else:
        from tinyfused_cuda import load_library

        lib = load_library("clap")
    return bind_clap_lib(lib, cuda=True)


class BareCudaClap(ClapEngineBase, NativeCalls):
    """Own a CLAP GPU handle and expose waveform, log-mel and token entry points."""

    text_options: ClassVar[dict[str, bool]] = {"exact": True}

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device_id: int = 0,
        use_cuda_graph: bool = True,
    ) -> None:
        self.use_cuda_graph = use_cuda_graph
        self._torch: Any = None
        self._get_stream: Any = None
        self._init_clap_common(
            tfw_path,
            validate_tfw_fn=validate_tfw,
            packer_format=PACKER_FORMAT,
            load_lib_fn=_load,
            lib_path=lib_path,
            shader_path=shader_path,
            device_id=device_id,
        )
        self._fn_audio_dev: Any = getattr(self._lib, "tf_clap_audio_device", None)
        self._fn_text_dev: Any = getattr(self._lib, "tf_clap_text_device", None)

    def _mode_flag(self) -> int:
        return int(self.use_cuda_graph)

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path = MODEL_ID,
        *,
        tfw_path: str | Path | None = None,
        **kwargs: Any,
    ) -> BareCudaClap:
        packed = pack_clap_weights(model, tfw_path or default_cache_dir("clap") / "clap.tfw")
        return cls(packed, **kwargs)

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_clap_destroy(self._handle)
            self._handle = None

    def _encode_audio_pcm_gpu(self, arrays: list[np.ndarray]) -> np.ndarray:
        n = len(arrays)
        output = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        mode = int(self.use_cuda_graph)
        for sub in batch_parts(n):
            chunk = arrays[sub]
            max_len = max(a.size for a in chunk)
            pcm = np.zeros((len(chunk), max_len), dtype=np.float32)
            lens = np.empty(len(chunk), dtype=np.int32)
            for i, a in enumerate(chunk):
                pcm[i, : a.size] = a
                lens[i] = a.size
            if self._lib.tf_clap_audio_pcm(
                self._handle,
                pcm.ctypes.data,
                lens.ctypes.data,
                max_len,
                len(chunk),
                mode,
                output[sub].ctypes.data,
            ):
                self._raise_native()
        return output

    @native_call
    def encode_audio(
        self, waveforms: Any, *, sampling_rate: int = SAMPLE_RATE, rng: Any = None
    ) -> Any:
        if sampling_rate != SAMPLE_RATE:
            raise ValueError(f"CLAP requires {SAMPLE_RATE} Hz mono PCM")
        if len(waveforms) == 0:
            raise ValueError("At least one waveform is required")
        if np.ndim(waveforms[0]) == 0:
            waveforms = [waveforms]
        if os.getenv("TF_CLAP_GPU_MEL") == "1" and hasattr(self._lib, "tf_clap_audio_pcm"):
            arrays = [np.asarray(w, dtype=np.float32) for w in waveforms]
            if all(a.ndim == 1 and 0 < a.size <= _MAX_SAMPLES and np.isfinite(a).all() for a in arrays):
                return self._encode_audio_pcm_gpu(arrays)
        mel, longer = audio_features(waveforms, sampling_rate=sampling_rate, rng=rng)
        return self.encode_audio_features(mel, longer)

    def _ensure_torch(self) -> Any:
        torch = self._torch
        if torch is None:
            torch = self._torch = importlib.import_module("torch")
            self._get_stream = torch._C._cuda_getCurrentRawStream
        return torch

    def _alloc_device_outputs(
        self,
        torch: Any,
        device: Any,
        batch: int,
        hidden_shape: tuple[int, ...] | None,
        target_dtype: Any,
        stream: Any | None,
    ) -> tuple[Any, Any | None, int, int]:
        out_is_f16 = 1 if target_dtype == torch.float16 else 0
        alloc_dtype = torch.float16 if out_is_f16 else torch.float32
        raw_s = int(stream.cuda_stream) if stream is not None else int(self._get_stream(device.index or 0))
        out_t = torch.empty((batch, EMBEDDING_DIM), device=device, dtype=alloc_dtype)
        hid_t = torch.empty(hidden_shape, device=device, dtype=alloc_dtype) if hidden_shape is not None else None
        return out_t, hid_t, out_is_f16, raw_s

    @native_call
    def encode_audio_device(
        self,
        input_features: Any,
        is_longer: Any | None = None,
        *,
        fusion: bool | None = None,
        return_hidden: bool = False,
        out_dtype: Any | None = None,
        stream: Any | None = None,
    ) -> Any:
        """Zero-copy GPU audio forward on CUDA `[B, 4|1, 1001, 64]` tensor."""
        torch = self._ensure_torch()
        mel, flags_t, flags_eb, batch, mel_crops = prepare_audio_device_inputs(
            torch, input_features, is_longer
        )
        if batch > _BATCH_CHUNK:
            options: dict[str, Any] = {
                "fusion": fusion,
                "return_hidden": return_hidden,
                "out_dtype": out_dtype,
                "stream": stream,
            }
            flags = None if flags_t is None else flags_t.reshape(-1)
            with torch.cuda.stream(stream):
                return join_batch_answers(
                    torch,
                    [
                        self.encode_audio_device(mel[part], None if flags is None else flags[part], **options)
                        for part in batch_parts(batch)
                    ],
                )
        use_fusion = resolve_audio_fusion(mel_crops, flags_t, fusion)
        target_dtype = mel.dtype if out_dtype is None else out_dtype
        out_t, hid_t, out_is_f16, raw_s = self._alloc_device_outputs(
            torch, mel.device, batch, (batch, 64, 768) if return_hidden else None, target_dtype, stream
        )
        rc = self._fn_audio_dev(
            self._handle,
            mel.data_ptr(),
            mel_crops,
            1 if mel.dtype == torch.float16 else 0,
            flags_t.data_ptr() if flags_t is not None else 0,
            flags_eb,
            batch,
            1 if use_fusion else 0,
            int(self.use_cuda_graph),
            out_t.data_ptr(),
            out_is_f16,
            hid_t.data_ptr() if hid_t is not None else 0,
            out_is_f16,
            raw_s,
        )
        if rc:
            self._raise_native()
        return (out_t, hid_t) if return_hidden else out_t

    @native_call
    def encode_text_device(
        self,
        input_ids: Any,
        attention_mask: Any | None = None,
        *,
        return_hidden: bool = False,
        out_dtype: Any | None = None,
        stream: Any | None = None,
        exact: bool = False,
    ) -> Any:
        """Zero-copy GPU text forward on CUDA `[B, seq]` RoBERTa token IDs."""
        torch = self._ensure_torch()
        ids, mask_t, mask_eb, batch, seq = prepare_text_device_inputs(
            torch, input_ids, attention_mask
        )
        if batch > _BATCH_CHUNK:
            options: dict[str, Any] = {
                "return_hidden": return_hidden,
                "out_dtype": out_dtype,
                "stream": stream,
                "exact": exact,
            }
            with torch.cuda.stream(stream):
                return join_batch_answers(
                    torch,
                    [
                        self.encode_text_device(ids[part], None if mask_t is None else mask_t[part], **options)
                        for part in batch_parts(batch)
                    ],
                )
        target_dtype = torch.float32 if out_dtype is None else out_dtype
        out_t, hid_t, out_is_f16, raw_s = self._alloc_device_outputs(
            torch, ids.device, batch, (batch, seq, 768) if return_hidden else None, target_dtype, stream
        )
        rc = self._fn_text_dev(
            self._handle,
            ids.data_ptr(),
            1 if ids.dtype == torch.int64 else 0,
            mask_t.data_ptr() if mask_t is not None else 0,
            mask_eb,
            batch,
            seq,
            int(self.use_cuda_graph) | (2 if exact else 0),
            out_t.data_ptr(),
            out_is_f16,
            hid_t.data_ptr() if hid_t is not None else 0,
            out_is_f16,
            raw_s,
        )
        if rc:
            self._raise_native()
        return (out_t, hid_t) if return_hidden else out_t


_DROPIN = _dropin.ModelPatches("clap")


def _load_laion_clap(model: Any, *, implicit: bool) -> Any:
    return _clap.load(
        model, _dropin, "cuda", pack_laion_clap_weights, BareCudaClap, version=PACK_VERSION, implicit=implicit
    )


def _load_hf_clap(model: Any, ref: Any, options: dict[str, Any]) -> BareCudaClap:
    return load_hf_clap(
        _dropin, BareCudaClap, _write_clap_pack, _ArrayCheckpoint, PACK_VERSION, model, ref, options
    )


def install() -> bool:
    """Accelerate LAION CLAP and Hugging Face Transformers ClapModel."""
    return _clap.install(_DROPIN, _dropin, _load_laion_clap, hf_loader=_load_hf_clap, log_mel=_log_mel_on_card)


def uninstall() -> None:
    """Restore LAION CLAP and Transformers ClapModel loaders."""
    _DROPIN.uninstall()
