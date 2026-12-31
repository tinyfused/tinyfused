# SPDX-License-Identifier: MIT
"""Shared LLM-Codec TTS (Bark, Qwen2-TTS, Qwen3-TTS) ctypes and metadata helpers."""

from __future__ import annotations

import ctypes
import pathlib
from functools import partial
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _llm_tts

from ._ctypes_wrapper import (
    CTypesABI,
    check_native_handle,
    check_native_rc,
    load_tfw_meta,
    native_call,
)

_VP, _CP, _CI, _CF, _U32 = (
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_uint32,
)
_I32P, _F32P, _F64P = (
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_double),
)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "generate": ([_VP, _I32P, _CI, _CI, _CI, _I32P, _F32P, _F64P], _CI),
}

_METAL_SIGNATURES = {
    "forward_host": ([_VP, _VP, _CI, _VP, _CI, _I32P, _I32P, _CI, _CI, _CI, _CI, _VP, _CI, _F64P], _CI),
    "generate_causal_host": (
        [
            _VP, _I32P, _VP, _CI, _I32P, _I32P, _I32P,
            _CI, _CI, _CI, _CI, _CF, _CI, _CF, _U32,
            _CI, _CI, _CI, _CF, _CF, _CI, _CI, _CI, _CI,
            _I32P, _I32P, _F64P,
        ],
        _CI,
    ),
}

LLM_TTS_TARGET_CLASSES = (
    "BarkModel",
    "BarkSemanticModel",
    "BarkCoarseModel",
    "BarkFineModel",
    "Qwen2ForCausalLM",
    "AutoModelForCausalLM",
    "AutoModel",
)


def bind_llm_tts_lib(lib: Any, *, cuda: bool, request_cls: Any = None) -> Any:
    """Bind ``tf_llm_tts_*`` ctypes signatures on ``lib``."""
    if not cuda:
        return CTypesABI("tf_llm_tts", {**_COMMON_SIGNATURES, **_METAL_SIGNATURES}).bind(lib)
    req_p = ctypes.POINTER(request_cls)
    cuda_sigs = {
        **_COMMON_SIGNATURES,
        "generate_ex": ([_VP, _I32P, _I32P, _CI, _CI, _CI, _CF, _CI, _CF, _U32, _I32P, _F32P, _F64P], _CI),
        "forward_device": ([_VP, _VP, _VP, _CI, _VP, _VP, _CI, _CI, _CI, _CI, _VP, _CI, _VP, _F64P], _CI),
        "generate_causal": ([_VP, req_p, _I32P, _F64P], _CI),
        "step_launches": ([_VP], _CI),
        "choose": ([_VP, req_p, _VP, _CI, _CI], _CI),
        "sample_logits": ([_VP, _F32P, _CI, _CI, _CF, _CI, _CF, _U32, _I32P], _CI),
    }
    optional = {
        "forward_device_typed": (
            [_VP, _VP, _CI, _VP, _CI, _VP, _VP, _CI, _CI, _CI, _CI, _VP, _CI, _VP, _F64P],
            _CI,
        ),
    }
    return CTypesABI("tf_llm_tts", cuda_sigs, optional).bind(lib)


def init_llm_tts_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    path = load_tfw_meta(
        engine,
        tfw_path,
        int_fields={
            "arch_mode": ("arch_mode", 0),
            "num_codebooks": ("num_codebooks", None),
            "n_codes_given": ("n_codes_given", 0),
            "codec_vocab": ("codec_vocab", None),
            "d_model": ("d_model", None),
            "max_pos": ("max_pos", 0),
        },
    )
    engine.num_heads_out = int(
        engine.config.get("num_heads_out", engine.num_codebooks)
    )
    return path


def check_llm_tts_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(
        handle, lib, "tf_llm_tts_last_error", "tf_llm_tts_create"
    )


def llm_tts_check_rc(self: Any, rc: int, op: str) -> None:
    check_native_rc(rc, self._lib, "tf_llm_tts_last_error", op)


def _prepare_llm_tts_generate(
    engine: Any, prompt_ids: np.ndarray, max_new_steps: int, return_first_logits: bool
) -> tuple[np.ndarray, int, int, np.ndarray, np.ndarray | None]:
    arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    b_sz, s_len = arr.shape
    codes = np.empty((b_sz, max_new_steps, engine.num_codebooks), dtype=np.int32)
    logits = (
        np.empty((b_sz, engine.num_codebooks, engine.codec_vocab), dtype=np.float32)
        if return_first_logits
        else None
    )
    return arr, b_sz, s_len, codes, logits


@native_call
def llm_tts_generate_cuda(
    self: Any,
    prompt_ids: np.ndarray,
    max_new_steps: int = 32,
    return_first_logits: bool = False,
    attention_mask: np.ndarray | None = None,
    temperature: float = 0.0,
    top_k: int = 1,
    top_p: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    arr, b_sz, s_len, codes, logits = _prepare_llm_tts_generate(
        self, prompt_ids, max_new_steps, return_first_logits
    )
    mask_arr = (
        np.ascontiguousarray(attention_mask, dtype=np.int32)
        if attention_mask is not None
        else None
    )
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_llm_tts_generate_ex(
        self._handle,
        arr.ctypes.data_as(_I32P),
        mask_arr.ctypes.data_as(_I32P) if mask_arr is not None else None,
        b_sz,
        s_len,
        max_new_steps,
        float(temperature),
        int(top_k),
        float(top_p),
        int(seed) & 0xFFFFFFFF,
        codes.ctypes.data_as(_I32P),
        logits.ctypes.data_as(_F32P) if logits is not None else None,
        ctypes.byref(ms),
    )
    self._check_rc(rc, "tf_llm_tts_generate_ex")
    self.last_ms = float(ms.value)
    return codes, logits


@native_call
def llm_tts_generate_metal(
    self: Any,
    prompt_ids: np.ndarray,
    max_new_steps: int = 32,
    return_first_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    arr, b_sz, s_len, codes, logits = _prepare_llm_tts_generate(
        self, prompt_ids, max_new_steps, return_first_logits
    )
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_llm_tts_generate(
        self._handle,
        arr.ctypes.data_as(_I32P),
        b_sz,
        s_len,
        max_new_steps,
        codes.ctypes.data_as(_I32P),
        logits.ctypes.data_as(_F32P) if logits is not None else None,
        ctypes.byref(ms),
    )
    self._check_rc(rc, "tf_llm_tts_generate")
    self.last_ms = float(ms.value)
    return codes, logits


def install_llm_tts(patches: Any, dropin: Any, load_dropin_fn: Any) -> bool:
    setup = partial(_llm_tts.setup, dropin, load_dropin_fn)
    return bool(
        patches.install(
            *(
                (
                    "transformers",
                    cls,
                    "from_pretrained",
                    patches.loader(setup, matches=_llm_tts.matches_model),
                )
                for cls in LLM_TTS_TARGET_CLASSES
            )
        )
    )


def llm_tts_load_dropin(
    ref: Any,
    model: Any,
    options: dict[str, Any],
    *,
    snapshot_path_fn: Any,
    pack_version_fn: Any,
    pack_submodel_fn: Any,
) -> Any:
    source = snapshot_path_fn(ref, model, options)
    sub = options.get("subfolder")
    if isinstance(sub, str) and sub and (source / sub).is_dir():
        source = source / sub
    pv = pack_version_fn(source)
    if type(model).__name__ == "BarkModel":
        return (
            pack_submodel_fn(model.semantic, source, f"{pv}_semantic"),
            pack_submodel_fn(model.coarse_acoustics, source, f"{pv}_coarse"),
            pack_submodel_fn(model.fine_acoustics, source, f"{pv}_fine"),
        )
    return pack_submodel_fn(model, source, pv)
