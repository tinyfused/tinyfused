# SPDX-License-Identifier: MIT
"""Fused CLAP audio and text embeddings using the native GPU engine."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _clap
from tinyfused_runtime.engines.clap import (
    EMBEDDING_DIM,
    FRAMES,
    SAMPLE_RATE,
    ClapEngineBase,
    _BATCH_CHUNK,
    audio_features,
    batch_parts,
    bind_clap_lib,
    load_hf_clap,
)

from tinyfused_metal._native import NativeCalls, native_call, native_close
from tinyfused_metal.packers.clap import (
    MODEL_ID,
    PACK_VERSION,
    PACKER_FORMAT,
    _ArrayCheckpoint,
    _write_clap_pack,
    pack_clap_weights,
    pack_laion_clap_weights,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

from .. import _dropin


def _load(lib_path: str | Path | None) -> C.CDLL:
    if lib_path is not None:
        lib = C.CDLL(os.fspath(lib_path))
    else:
        from tinyfused_metal import load_library

        lib = load_library("clap")
    return bind_clap_lib(lib, cuda=False)


class BareMetalClap(ClapEngineBase, NativeCalls):
    """Own a CLAP GPU handle and expose waveform, log-mel and token entry points."""

    _cache_last_texts = True

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device_id: int = 0,
        interactive: bool = False,
    ) -> None:
        self.interactive = interactive
        self._init_clap_common(
            tfw_path,
            validate_tfw_fn=validate_tfw,
            packer_format=PACKER_FORMAT,
            load_lib_fn=_load,
            lib_path=lib_path,
            shader_path=shader_path,
            device_id=device_id,
        )
        self.supports_hidden = hasattr(self._lib, "tf_clap_audio_hidden") and hasattr(
            self._lib, "tf_clap_text_hidden"
        )

    def _mode_flag(self) -> int:
        return int(self.interactive)

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path = MODEL_ID,
        *,
        tfw_path: str | Path | None = None,
        **kwargs: Any,
    ) -> BareMetalClap:
        packed = pack_clap_weights(model, tfw_path or default_cache_dir("clap") / "clap.tfw")
        return cls(packed, **kwargs)

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_clap_destroy(self._handle)
            self._handle = None

    @native_call
    def encode_audio(
        self, waveforms: Any, *, sampling_rate: int = SAMPLE_RATE, rng: Any = None
    ) -> Any:
        mel, longer = audio_features(waveforms, sampling_rate=sampling_rate, rng=rng)
        return self.encode_audio_features(mel, longer)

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
        del fusion, stream
        if return_hidden and not self.supports_hidden:
            raise ValueError("Metal CLAP does not expose last_hidden_state")
        torch = _dropin.torch_module()
        dev = input_features.device
        mel_np = np.ascontiguousarray(
            input_features.detach().cpu().to(dtype=torch.float32).contiguous().numpy(),
            dtype=np.float32,
        )
        flags_np = (
            np.zeros((len(mel_np), 1), dtype=np.int32)
            if is_longer is None
            else np.ascontiguousarray(is_longer.detach().to(device="cpu").contiguous().numpy(), dtype=np.int32)
        )
        target_dt = input_features.dtype if out_dtype is None else out_dtype
        if not return_hidden:
            return torch.from_numpy(self.encode_audio_features(mel_np, flags_np)).to(device=dev, dtype=target_dt)
        n = len(mel_np)
        out_np = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        hid_np = np.empty((n, 64, 768), dtype=np.float16)
        mode = int(self.interactive)
        for sub in batch_parts(n):
            if self._lib.tf_clap_audio_hidden(
                self._handle,
                mel_np[sub].ctypes.data,
                flags_np[sub].ctypes.data,
                len(mel_np[sub]),
                mode,
                out_np[sub].ctypes.data,
                hid_np[sub].ctypes.data,
            ):
                self._raise_native()
        return (
            torch.from_numpy(out_np).to(device=dev, dtype=target_dt),
            torch.from_numpy(hid_np).to(device=dev, dtype=target_dt),
        )

    @native_call
    def encode_text_device(
        self,
        input_ids: Any,
        attention_mask: Any | None = None,
        *,
        return_hidden: bool = False,
        out_dtype: Any | None = None,
        stream: Any | None = None,
    ) -> Any:
        del stream
        if return_hidden and not self.supports_hidden:
            raise ValueError("Metal CLAP does not expose last_hidden_state")
        torch = _dropin.torch_module()
        dev = input_ids.device
        ids_np = input_ids.detach().to(device="cpu").contiguous().numpy()
        mask_np = None if attention_mask is None else attention_mask.detach().to(device="cpu").contiguous().numpy()
        target_dt = torch.float32 if out_dtype is None else out_dtype
        if not return_hidden:
            return torch.from_numpy(self.encode_tokens(ids_np, mask_np)).to(device=dev, dtype=target_dt)
        ids_a = np.asarray(ids_np)
        if ids_a.ndim == 1:
            ids_a = ids_a[None, :]
        mask_a = ids_a != 1 if mask_np is None else np.asarray(mask_np)
        positions = np.cumsum(ids_a != 1, axis=1) * (ids_a != 1) + 1
        tokens = np.ascontiguousarray(np.stack((ids_a, positions, mask_a), axis=-1), dtype=np.int32)
        n, seq = ids_a.shape
        out_np = np.empty((n, EMBEDDING_DIM), dtype=np.float32)
        hid_np = np.empty((n, seq, 768), dtype=np.float16)
        mode = int(self.interactive)
        for sub in batch_parts(n):
            if self._lib.tf_clap_text_hidden(
                self._handle,
                tokens[sub].ctypes.data,
                len(tokens[sub]),
                seq,
                mode,
                out_np[sub].ctypes.data,
                hid_np[sub].ctypes.data,
            ):
                self._raise_native()
        return (
            torch.from_numpy(out_np).to(device=dev, dtype=target_dt),
            torch.from_numpy(hid_np).to(device=dev, dtype=target_dt),
        )


_DROPIN = _dropin.ModelPatches("clap")


def _load_laion_clap(model: Any, *, implicit: bool) -> Any:
    return _clap.load(
        model, _dropin, "mps", pack_laion_clap_weights, BareMetalClap, version=PACK_VERSION, implicit=implicit
    )


def _load_hf_clap(model: Any, ref: Any, options: dict[str, Any]) -> BareMetalClap:
    return load_hf_clap(
        _dropin, BareMetalClap, _write_clap_pack, _ArrayCheckpoint, PACK_VERSION, model, ref, options
    )


def install() -> bool:
    """Accelerate LAION CLAP and Hugging Face Transformers ClapModel on Metal."""
    return _clap.install(
        _DROPIN, _dropin, _load_laion_clap, hf_loader=_load_hf_clap, log_mel=_clap.log_mel_on_host, target="mps"
    )


def uninstall() -> None:
    """Restore the LAION CLAP loader and original feature methods."""
    _DROPIN.uninstall()
