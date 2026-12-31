# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper and drop-in hook for Bare-Metal LLM-Codec TTS Engine."""

from __future__ import annotations

import ctypes
import pathlib
from functools import partial
from typing import Any

import numpy as np
from tinyfused_runtime import _llm_tts
from tinyfused_runtime._checkpoint import pack_version
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.llm_tts import (
    LLM_TTS_TARGET_CLASSES as _TARGET_CLASSES,
    bind_llm_tts_lib,
    check_llm_tts_create,
    init_llm_tts_meta,
    install_llm_tts,
    llm_tts_check_rc,
    llm_tts_generate_metal,
    llm_tts_load_dropin,
)

from tinyfused_metal import load_library
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.tfw import validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, cached_pack, snapshot_path

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "llm_tts", lambda lib: bind_llm_tts_lib(lib, cuda=False), lib_path
    )


def _to_i32_np(torch: Any, tensor: Any | None) -> np.ndarray | None:
    if tensor is None:
        return None
    return np.ascontiguousarray(
        tensor.detach().cpu().to(dtype=torch.int32).numpy(), dtype=np.int32
    )


def _to_emb_np(torch: Any, embeds: Any | None) -> tuple[np.ndarray | None, bool]:
    if embeds is None:
        return None, False
    is_f16 = bool(embeds.dtype == torch.float16)
    arr = np.ascontiguousarray(
        embeds.detach()
        .cpu()
        .to(dtype=torch.float16 if is_f16 else torch.float32)
        .numpy(),
        dtype=np.float16 if is_f16 else np.float32,
    )
    return arr, is_f16


@attach_methods(
    {"_check_rc": llm_tts_check_rc, "generate": llm_tts_generate_metal},
    destroy_fn="tf_llm_tts_destroy",
    context_manager=False,
)
class BareMetalLlmTts(NativeCalls):
    """Unified Bare-Metal LLM-Codec TTS engine (Bark, Qwen2-TTS, Qwen3-TTS, multi-codebook)."""

    has_tensor_api = True

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_llm_tts_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_llm_tts_create(
            self._lib, self._lib.tf_llm_tts_create(None, str(path).encode())
        )

    @native_call
    def forward_tensor(
        self,
        torch: Any,
        *,
        b_sz: int,
        s_len: int,
        device: Any,
        ids_dev: Any | None = None,
        embeds: Any | None = None,
        mask_i32: Any | None = None,
        pos_i32: Any | None = None,
        head_idx: int = 0,
        fine_active_k: int = 0,
    ) -> Any:
        c_ip = ctypes.POINTER(ctypes.c_int32)
        ids_np = _to_i32_np(torch, ids_dev)
        emb_np, emb_is_f16 = _to_emb_np(torch, embeds)
        mask_np = _to_i32_np(torch, mask_i32)
        pos_np = _to_i32_np(torch, pos_i32)
        out_np = np.empty((b_sz, s_len, self.codec_vocab), dtype=np.float16)
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_llm_tts_forward_host(
            self._handle,
            ids_np.ctypes.data if ids_np is not None else 0,
            4,
            emb_np.ctypes.data if emb_np is not None else 0,
            1 if emb_is_f16 else 0,
            mask_np.ctypes.data_as(c_ip) if mask_np is not None else None,
            pos_np.ctypes.data_as(c_ip) if pos_np is not None else None,
            int(b_sz),
            int(s_len),
            int(head_idx),
            int(fine_active_k),
            out_np.ctypes.data,
            1,
            ctypes.byref(ms),
        )
        self._check_rc(rc, "tf_llm_tts_forward_host")
        self.last_ms = float(ms.value)
        return torch.as_tensor(out_np, dtype=torch.float16, device=device)

    @native_call
    def generate_causal_tensor(
        self,
        torch: Any,
        *,
        b_sz: int,
        s_prompt: int,
        max_new_steps: int,
        device: Any,
        ids_dev: Any | None = None,
        embeds: Any | None = None,
        mask_i32: Any | None = None,
        pos_i32: Any | None = None,
        pos_bias_i32: Any | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 0,
        eos_id: int = -1,
        pad_id: int = -1,
        min_new_tokens: int = 0,
        min_eos_p: float = 0.0,
        rep_penalty: float = 1.0,
        suppress_mode: int = 0,
        sem_vocab: int = 0,
        cb_offset: int = 0,
        cb_size: int = 0,
    ) -> tuple[Any, int]:
        c_ip = ctypes.POINTER(ctypes.c_int32)
        ids_np = _to_i32_np(torch, ids_dev)
        emb_np, emb_is_f16 = _to_emb_np(torch, embeds)
        mask_np = _to_i32_np(torch, mask_i32)
        pos_np = _to_i32_np(torch, pos_i32)
        pb_np = _to_i32_np(torch, pos_bias_i32)
        out_np = np.empty((b_sz, max_new_steps), dtype=np.int32)
        actual, ms = ctypes.c_int32(0), ctypes.c_double(0.0)
        rc = self._lib.tf_llm_tts_generate_causal_host(
            self._handle,
            ids_np.ctypes.data_as(c_ip) if ids_np is not None else None,
            emb_np.ctypes.data if emb_np is not None else 0,
            1 if emb_is_f16 else 0,
            mask_np.ctypes.data_as(c_ip) if mask_np is not None else None,
            pos_np.ctypes.data_as(c_ip) if pos_np is not None else None,
            pb_np.ctypes.data_as(c_ip) if pb_np is not None else None,
            int(b_sz),
            int(s_prompt),
            int(max_new_steps),
            1 if do_sample else 0,
            float(temperature),
            int(top_k),
            float(top_p),
            int(seed) & 0xFFFFFFFF,
            int(eos_id),
            int(pad_id),
            int(min_new_tokens),
            float(min_eos_p),
            float(rep_penalty),
            int(suppress_mode),
            int(sem_vocab),
            int(cb_offset),
            int(cb_size),
            out_np.ctypes.data_as(c_ip),
            ctypes.byref(actual),
            ctypes.byref(ms),
        )
        self._check_rc(rc, "tf_llm_tts_generate_causal_host")
        self.last_ms = float(ms.value)
        act_n = int(actual.value)
        return (
            torch.as_tensor(out_np[:, :act_n].copy(), dtype=torch.int32, device=device),
            act_n,
        )


_patches = ModelPatches("llm_tts")


def _pack_submodel(
    submodel: Any, source: pathlib.Path, variant: str
) -> BareMetalLlmTts:
    from ..packers.llm_tts import PACK_VERSION, pack_hf_llm_tts

    def _do_pack(_src: pathlib.Path, staged: pathlib.Path) -> pathlib.Path:
        return pack_hf_llm_tts(submodel, staged)

    return BareMetalLlmTts(
        cached_pack("llm_tts", source, _do_pack, variant=variant, version=PACK_VERSION)
    )


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> Any:
    return llm_tts_load_dropin(
        ref,
        model,
        options,
        snapshot_path_fn=snapshot_path,
        pack_version_fn=pack_version,
        pack_submodel_fn=_pack_submodel,
    )


def install() -> bool:
    """Accelerate HF Bark and Qwen2-TTS models on Apple Silicon Metal."""
    return install_llm_tts(_patches, _dropin, _load_dropin)


def uninstall() -> None:
    """Restore original HF Bark and Qwen2-TTS loaders."""
    _patches.uninstall()
