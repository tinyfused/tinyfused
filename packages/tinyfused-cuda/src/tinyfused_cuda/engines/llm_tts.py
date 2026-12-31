# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper and drop-in hook for Bare-CUDA LLM-Codec TTS Engine."""

from __future__ import annotations

import ctypes
import pathlib
from functools import partial
from typing import Any

import numpy as np  # type: ignore[import-not-found]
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
    llm_tts_generate_cuda,
    llm_tts_load_dropin,
)

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, cached_pack, snapshot_path

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()

_DRAW = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_int)


class _Request(ctypes.Structure):
    """As TtsRequest in tf_llm_tts_engine.cpp."""

    _fields_ = [
        *((name, ctypes.c_void_p) for name in ("ids", "embeds", "mask", "pos_ids", "pos_bias", "out", "draws")),
        ("draw", _DRAW),
        *((name, ctypes.c_void_p) for name in ("stream", "forced", "logits")),
        *(
            (name, ctypes.c_int)
            for name in (
                "embeds_is_f16", "rows", "prompt", "max_new", "sample", "top_k", "draw_rows", "eos", "pad",
                "min_new", "mode", "sem_vocab", "cb_offset", "cb_size",
            )
        ),
        *((name, ctypes.c_float) for name in ("temperature", "top_p", "min_eos_p", "penalty")),
    ]


def _draw_fields(draws: _llm_tts.TokenDraws | None) -> dict[str, int]:
    return {} if draws is None else {"draws": draws.pointer, "draw_rows": draws.rows}


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library,
        _BOUND_LIBS,
        "llm_tts",
        lambda lib: bind_llm_tts_lib(lib, cuda=True, request_cls=_Request),
        lib_path,
    )


@attach_methods(
    {"_check_rc": llm_tts_check_rc, "generate": llm_tts_generate_cuda},
    destroy_fn="tf_llm_tts_destroy",
    context_manager=False,
)
class BareCudaLlmTts(NativeCalls):
    """Unified Bare-CUDA LLM-Codec TTS engine (Bark, Qwen2-TTS, Qwen3-TTS, multi-codebook)."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_llm_tts_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_llm_tts_create(
            self._lib, self._lib.tf_llm_tts_create(None, str(path).encode())
        )
        self._ms = ctypes.c_double(0.0)
        self._ms_ref = ctypes.byref(self._ms)
        self._fn_fwd_typed = getattr(self._lib, "tf_llm_tts_forward_device_typed", None)
        self._fn_fwd = self._lib.tf_llm_tts_forward_device

    @property
    def has_typed_forward(self) -> bool:
        return self._fn_fwd_typed is not None

    @native_call
    def forward_device(
        self,
        *,
        b_sz: int,
        s_len: int,
        out_logits_ptr: int,
        out_is_f16: bool = True,
        ids_ptr: int = 0,
        ids_bytes: int = 4,
        embeds_ptr: int = 0,
        embeds_is_f16: bool = True,
        mask_ptr: int = 0,
        pos_ids_ptr: int = 0,
        head_idx: int = 0,
        fine_active_k: int = 0,
        stream_ptr: int = 0,
    ) -> None:
        fn_typed = self._fn_fwd_typed
        if fn_typed is not None:
            rc = fn_typed(
                self._handle, ids_ptr, ids_bytes, embeds_ptr, 1 if embeds_is_f16 else 0,
                mask_ptr, pos_ids_ptr, b_sz, s_len, head_idx, fine_active_k,
                out_logits_ptr, 1 if out_is_f16 else 0, stream_ptr, self._ms_ref,
            )
        else:
            rc = self._fn_fwd(
                self._handle, ids_ptr, embeds_ptr, 1 if embeds_is_f16 else 0,
                mask_ptr, pos_ids_ptr, b_sz, s_len, head_idx, fine_active_k,
                out_logits_ptr, 1 if out_is_f16 else 0, stream_ptr, self._ms_ref,
            )
        self._check_rc(rc, "tf_llm_tts_forward_device")
        self.last_ms = float(self._ms.value)

    @native_call
    def generate_causal_device(
        self,
        *,
        b_sz: int,
        s_prompt: int,
        max_new_steps: int,
        out_tokens_ptr: int,
        ids_ptr: int = 0,
        embeds_ptr: int = 0,
        embeds_is_f16: bool = True,
        mask_ptr: int = 0,
        pos_ids_ptr: int = 0,
        pos_bias_ptr: int = 0,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        draws: _llm_tts.TokenDraws | None = None,
        eos_id: int = -1,
        pad_id: int = -1,
        min_new_tokens: int = 0,
        min_eos_p: float = 0.0,
        rep_penalty: float = 1.0,
        suppress_mode: int = 0,
        sem_vocab: int = 0,
        cb_offset: int = 0,
        cb_size: int = 0,
        stream_ptr: int = 0,
        forced_ptr: int = 0,
        logits_ptr: int = 0,
    ) -> int:
        """Write [b_sz, max_new_steps] tokens to ``out_tokens_ptr`` and return how many each row has."""
        raised: list[BaseException] = []

        def draw(first: int, count: int) -> int:
            try:
                draws.draw(first, count)  # type: ignore[union-attr]
            except BaseException as error:  # noqa: BLE001 - raised again after the native call
                raised.append(error)
                return 1
            return 0

        request = _Request(
            draw=_DRAW(draw) if draws is not None else _DRAW(0),
            **_draw_fields(draws),
            ids=ids_ptr or None,
            embeds=embeds_ptr or None,
            mask=mask_ptr or None,
            pos_ids=pos_ids_ptr or None,
            pos_bias=pos_bias_ptr or None,
            out=out_tokens_ptr,
            stream=stream_ptr or None,
            forced=forced_ptr or None,
            logits=logits_ptr or None,
            embeds_is_f16=embeds_is_f16,
            rows=b_sz,
            prompt=s_prompt,
            max_new=max_new_steps,
            sample=do_sample,
            top_k=top_k,
            eos=eos_id,
            pad=pad_id,
            min_new=min_new_tokens,
            mode=suppress_mode,
            sem_vocab=sem_vocab,
            cb_offset=cb_offset,
            cb_size=cb_size,
            temperature=temperature,
            top_p=top_p,
            min_eos_p=min_eos_p,
            penalty=rep_penalty,
        )
        steps, ms = ctypes.c_int32(0), ctypes.c_double(0.0)
        rc = self._lib.tf_llm_tts_generate_causal(
            self._handle, ctypes.byref(request), ctypes.byref(steps), ctypes.byref(ms)
        )
        if raised:
            raise raised[0]
        self._check_rc(rc, "tf_llm_tts_generate_causal")
        self.last_ms = float(ms.value)
        return int(steps.value)

    @property
    @native_call
    def step_launches(self) -> int:
        """How many times a persistent decoder kernel was launched."""
        return int(self._lib.tf_llm_tts_step_launches(self._handle))

    @native_call
    def choose(
        self,
        logits_ptr: int,
        vocab: int,
        step: int,
        *,
        draws: _llm_tts.TokenDraws | None = None,
        **request: Any,
    ) -> None:
        """Choose one token per row from FP32 logits on the card."""
        fields = {
            "top_p": 1.0,
            "temperature": 1.0,
            "penalty": 1.0,
            "eos": -1,
            **_draw_fields(draws),
            **request,
        }
        rc = self._lib.tf_llm_tts_choose(
            self._handle, ctypes.byref(_Request(**fields)), logits_ptr, vocab, step
        )
        self._check_rc(rc, "tf_llm_tts_choose")

    @native_call
    def sample_logits(
        self,
        logits: np.ndarray,
        *,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> np.ndarray:
        arr = np.ascontiguousarray(logits, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        b_sz, v_sz = arr.shape
        out = np.empty((b_sz,), dtype=np.int32)
        rc = self._lib.tf_llm_tts_sample_logits(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b_sz,
            v_sz,
            float(temperature),
            int(top_k),
            float(top_p),
            int(seed) & 0xFFFFFFFF,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        self._check_rc(rc, "tf_llm_tts_sample_logits")
        return out


_patches = ModelPatches("llm_tts")


def _pack_submodel(
    submodel: Any, source: pathlib.Path, variant: str
) -> BareCudaLlmTts:
    from ..packers.llm_tts import PACK_VERSION, pack_hf_llm_tts

    def _do_pack(_src: pathlib.Path, staged: pathlib.Path) -> pathlib.Path:
        return pack_hf_llm_tts(submodel, staged)

    return BareCudaLlmTts(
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
    """Accelerate Hugging Face Bark and Qwen2 LLM-Codec TTS models."""
    return install_llm_tts(_patches, _dropin, _load_dropin)


def uninstall() -> None:
    """Restore upstream LLM-Codec TTS loaders and release native handles."""
    _patches.uninstall()
