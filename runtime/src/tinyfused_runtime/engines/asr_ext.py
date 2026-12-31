# SPDX-License-Identifier: MIT
"""Shared Extended ASR engine (HF Whisper, FastConformer CTC, Voxtral) helpers."""

from __future__ import annotations

import ctypes
import importlib
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    bind_signatures,
    check_native_handle,
    load_tfw_meta,
    native_call,
)

_VP, _CP, _CI, _CF = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_float
_F32P, _I32P, _CIP, _F64P = (
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
)

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "forward_ctc": ([_VP, _F32P, _CI, _CI, _F32P, _I32P, _CIP, _F64P], _CI),
    "forward_voxtral": ([_VP, _F32P, _CI, _CI, _F32P, _CIP, _F64P], _CI),
}

_CUDA_SIGNATURES = {
    "whisper_encode_device": ([_VP, _VP, _CI, _CI, _CI, _VP, _CI, _VP, _CIP, _F64P], _CI),
    "whisper_forward_device": (
        [_VP, _VP, _CI, _VP, _CI, _CI, _CI, _VP, _VP, _CI, _VP, _VP, _CI, _CI, _VP, _F64P],
        _CI,
    ),
    "whisper_generate_device_ex": (
        [
            _VP, _VP, _CI, _CI, _CI, _CI, _CF, _I32P, _CI, _CI, _CI, _CI,
            _I32P, _CI, _I32P, _CI, _I32P, _CI, _CI, _CI, _I32P, _CIP, _VP, _F64P,
        ],
        _CI,
    ),
    "whisper_draft_rounds": ([_VP], _CI),
    "whisper_classify_device": ([_VP, _VP, _CI, _CI, _CI, _VP, _CI, _VP, _F64P], _CI),
}

_METAL_SIGNATURES = {
    "whisper_encode_host": ([_VP, _VP, _CI, _CI, _CI, _VP, _CI, _CIP, _F64P], _CI),
    "whisper_forward_host": (
        [_VP, _VP, _CI, _VP, _CI, _CI, _CI, _I32P, _I32P, _CI, _VP, _VP, _CI, _CI, _F64P],
        _CI,
    ),
    "whisper_generate_greedy_host": (
        [
            _VP, _VP, _CI, _CI, _CI, _I32P, _CI, _CI, _CI, _CI,
            _I32P, _CI, _I32P, _CI, _I32P, _CIP, _F64P,
        ],
        _CI,
    ),
    "whisper_classify_host": ([_VP, _VP, _CI, _CI, _CI, _VP, _CI, _F64P], _CI),
}


def bind_asr_ext_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_asr_ext_*`` ctypes signatures on ``lib``."""
    extra = _CUDA_SIGNATURES if cuda else _METAL_SIGNATURES
    return bind_signatures(lib, "tf_asr_ext", {**_COMMON_SIGNATURES, **extra})


def init_asr_ext_meta(engine: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    return load_tfw_meta(engine, tfw_path, int_fields={"mode": ("mode", None)})


def check_asr_ext_create(lib: Any, handle: Any) -> Any:
    return check_native_handle(handle, lib, "tf_asr_ext_last_error", "tf_asr_ext_create")


def asr_ext_err(self: Any, fallback: str) -> RuntimeError:
    err = self._lib.tf_asr_ext_last_error()
    return RuntimeError(err.decode() if err else fallback)


def _call_timed(engine: Any, fn_name: str, *args: object) -> None:
    ms = ctypes.c_double(0.0)
    rc = getattr(engine._lib, fn_name)(engine._handle, *args, ctypes.byref(ms))
    if rc != 0:
        raise engine._err(f"{fn_name} failed ({rc})")
    engine.last_ms = float(ms.value)


def _opt_i32_arr(values: np.ndarray | None) -> tuple[np.ndarray | None, Any, int]:
    if values is None or len(values) == 0:
        return None, None, 0
    arr = np.ascontiguousarray(values, dtype=np.int32)
    return arr, arr.ctypes.data_as(_I32P), int(arr.size)


def _to_host_np(torch: Any, tensor: Any, torch_dtype: Any, np_dtype: Any) -> np.ndarray:
    return np.ascontiguousarray(
        tensor.detach().cpu().to(dtype=torch_dtype).numpy(), dtype=np_dtype
    )


@native_call
def asr_ext_forward_ctc(self: Any, mel_ntc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run FastConformer-CTC on `[B, T_in, n_mels]` FP32 -> `(logits [B, T, V], argmax [B, T])`."""
    arr = np.ascontiguousarray(mel_ntc, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    B, T_in, _ = arr.shape
    T_out = (T_in + 2 - 3) // 2 + 1
    V = int(self.config["vocab_size"])
    logits = np.empty((B, T_out, V), dtype=np.float32)
    ids = np.empty((B, T_out), dtype=np.int32)
    out_t = ctypes.c_int(0)
    _call_timed(
        self,
        "tf_asr_ext_forward_ctc",
        arr.ctypes.data_as(_F32P),
        B,
        T_in,
        logits.ctypes.data_as(_F32P),
        ids.ctypes.data_as(_I32P),
        ctypes.byref(out_t),
    )
    return logits[:, : out_t.value, :], ids[:, : out_t.value]


@native_call
def asr_ext_forward_voxtral(self: Any, mel_ntc: np.ndarray) -> np.ndarray:
    """Run Voxtral audio encoder + projector + causal decoder on `[B, T_in, n_mels]` -> `[B, S, V]`."""
    arr = np.ascontiguousarray(mel_ntc, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    B, T_in, _ = arr.shape
    T_enc = (T_in + 2 - 3) // 2 + 1
    k = int(self.config.get("stack_k", 4))
    S_aud = (T_enc + k - 1) // k
    V = int(self.config["dec_vocab_size"])
    logits = np.empty((B, S_aud, V), dtype=np.float32)
    out_s = ctypes.c_int(0)
    _call_timed(
        self,
        "tf_asr_ext_forward_voxtral",
        arr.ctypes.data_as(_F32P),
        B,
        T_in,
        logits.ctypes.data_as(_F32P),
        ctypes.byref(out_s),
    )
    return logits[:, : out_s.value, :]


def asr_ext_max_beams(self: Any) -> int:
    """The widest beam search with kernels for this model."""
    c = self.config
    return 5 if c.get("dec_d") and c["dec_d"] == 64 * c["dec_heads"] and c["dec_max_pos"] <= 448 else 1


@native_call
def asr_ext_whisper_encode_device(
    self: Any,
    mel_ptr: int,
    mel_is_f16: bool,
    B: int,
    T_in: int,
    out_ptr: int,
    out_is_f16: bool,
    stream: int = 0,
) -> int:
    out_t = ctypes.c_int(0)
    _call_timed(
        self,
        "tf_asr_ext_whisper_encode_device",
        _VP(mel_ptr), int(mel_is_f16), B, T_in,
        _VP(out_ptr), int(out_is_f16), _VP(stream), ctypes.byref(out_t),
    )
    return int(out_t.value)


@native_call
def asr_ext_whisper_forward_device(
    self: Any,
    mel_ptr: int,
    mel_is_f16: bool,
    enc_in_ptr: int,
    enc_in_is_f16: bool,
    B: int,
    T_in: int,
    dec_ids_ptr: int,
    dec_mask_ptr: int,
    S_dec: int,
    out_main_ptr: int,
    out_enc_ptr: int,
    out_is_f16: bool,
    want_logits: bool,
    stream: int = 0,
) -> None:
    _call_timed(
        self,
        "tf_asr_ext_whisper_forward_device",
        _VP(mel_ptr), int(mel_is_f16), _VP(enc_in_ptr), int(enc_in_is_f16),
        B, T_in, _VP(dec_ids_ptr), _VP(dec_mask_ptr), S_dec,
        _VP(out_main_ptr), _VP(out_enc_ptr), int(out_is_f16), int(want_logits), _VP(stream),
    )


@native_call
def asr_ext_whisper_draft_rounds(self: Any) -> int:
    """How often the decoder checked drafts in the last search, 0 if it made one token per pass."""
    return self._lib.tf_asr_ext_whisper_draft_rounds(self._handle)


@native_call
def asr_ext_whisper_generate_device(
    self: Any,
    mel_ptr: int,
    mel_is_f16: bool,
    B: int,
    T_in: int,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    eos_id: int,
    pad_id: int,
    suppress_ids: np.ndarray | None = None,
    begin_suppress_ids: np.ndarray | None = None,
    stream: int = 0,
    languages: list[int] | None = None,
    beams: int = 1,
    length_penalty: float = 1.0,
    times: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Greedy or beam search with optional language selection and timestamp bounds."""
    p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
    prompt_len = int(p_arr.shape[1])
    out = np.empty((B, prompt_len + max_new_tokens), dtype=np.int32)
    sup_arr, sup_ptr, sup_n = _opt_i32_arr(suppress_ids)
    bsup_arr, bsup_ptr, bsup_n = _opt_i32_arr(begin_suppress_ids)
    lang_arr = np.asarray(languages or [], dtype=np.int32)
    out_len = ctypes.c_int(0)
    _call_timed(
        self,
        "tf_asr_ext_whisper_generate_device_ex",
        _VP(mel_ptr), int(mel_is_f16), B, T_in, beams, length_penalty,
        p_arr.ctypes.data_as(_I32P), prompt_len, max_new_tokens, eos_id, pad_id,
        sup_ptr, sup_n, bsup_ptr, bsup_n,
        lang_arr.ctypes.data_as(_I32P), int(lang_arr.size), *times,
        out.ctypes.data_as(_I32P), ctypes.byref(out_len), _VP(stream),
    )
    del sup_arr, bsup_arr
    return out[:, : int(out_len.value)]


@native_call
def asr_ext_whisper_classify_device(
    self: Any,
    mel_ptr: int,
    mel_is_f16: bool,
    B: int,
    T_in: int,
    out_ptr: int,
    out_is_f16: bool,
    stream: int = 0,
) -> None:
    _call_timed(
        self,
        "tf_asr_ext_whisper_classify_device",
        _VP(mel_ptr), int(mel_is_f16), B, T_in,
        _VP(out_ptr), int(out_is_f16), _VP(stream),
    )


@native_call
def asr_ext_whisper_forward_tensor(
    self: Any,
    torch: Any,
    mel: Any | None,
    enc_tensor: Any | None,
    dec_ids: Any,
    dec_mask: Any | None,
    want_logits: bool,
) -> tuple[Any, Any]:
    dev = dec_ids.device
    B, S_dec = int(dec_ids.shape[0]), int(dec_ids.shape[1])
    if enc_tensor is None:
        if mel is None:
            raise ValueError("whisper_forward_tensor requires mel or enc_tensor")
        T_in, T_enc = int(mel.shape[2]), int(mel.shape[2]) // 2
        mel_np = _to_host_np(torch, mel, torch.float16, np.float16)
        enc_np = None
    else:
        T_in = T_enc = int(enc_tensor.shape[1])
        mel_np = None
        enc_np = _to_host_np(torch, enc_tensor, torch.float16, np.float16)
    ids_np = _to_host_np(torch, dec_ids, torch.int32, np.int32)
    mask_np = _to_host_np(torch, dec_mask, torch.int32, np.int32) if dec_mask is not None else None
    out_dim = int(self.config["dec_vocab_size"]) if want_logits else int(self.config["dec_d"])
    out_main_np = np.empty((B, S_dec, out_dim), dtype=np.float16)
    out_enc_np = np.empty((B, T_enc, int(self.config["enc_d"])), dtype=np.float16) if enc_np is None else None
    _call_timed(
        self,
        "tf_asr_ext_whisper_forward_host",
        mel_np.ctypes.data if mel_np is not None else 0,
        1,
        enc_np.ctypes.data if enc_np is not None else 0,
        1,
        B,
        T_in,
        ids_np.ctypes.data_as(_I32P),
        mask_np.ctypes.data_as(_I32P) if mask_np is not None else None,
        S_dec,
        out_main_np.ctypes.data,
        out_enc_np.ctypes.data if out_enc_np is not None else 0,
        1,
        int(want_logits),
    )
    out_main = torch.as_tensor(out_main_np, dtype=torch.float16, device=dev)
    out_enc = torch.as_tensor(out_enc_np, dtype=torch.float16, device=dev) if out_enc_np is not None else enc_tensor
    return out_main, out_enc


@native_call
def asr_ext_whisper_generate_greedy_tensor(
    self: Any,
    torch: Any,
    mel: Any,
    prompt_ids: np.ndarray,
    max_new_tokens: int,
    eos_id: int,
    pad_id: int,
    suppress_ids: np.ndarray | None = None,
    begin_suppress_ids: np.ndarray | None = None,
) -> np.ndarray:
    mel_np = _to_host_np(torch, mel, torch.float16, np.float16)
    B, T_in = int(mel_np.shape[0]), int(mel_np.shape[2])
    p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int32)
    prompt_len = int(p_arr.shape[1])
    out = np.empty((B, prompt_len + max_new_tokens), dtype=np.int32)
    sup_arr, sup_ptr, sup_n = _opt_i32_arr(suppress_ids)
    bsup_arr, bsup_ptr, bsup_n = _opt_i32_arr(begin_suppress_ids)
    out_len = ctypes.c_int(0)
    _call_timed(
        self,
        "tf_asr_ext_whisper_generate_greedy_host",
        mel_np.ctypes.data, 1, B, T_in,
        p_arr.ctypes.data_as(_I32P), prompt_len, max_new_tokens, eos_id, pad_id,
        sup_ptr, sup_n, bsup_ptr, bsup_n,
        out.ctypes.data_as(_I32P), ctypes.byref(out_len),
    )
    del sup_arr, bsup_arr
    return out[:, : int(out_len.value)]


@native_call
def asr_ext_whisper_classify_tensor(self: Any, torch: Any, mel: Any) -> Any:
    mel_np = _to_host_np(torch, mel, torch.float16, np.float16)
    B, T_in = int(mel_np.shape[0]), int(mel_np.shape[2])
    out_np = np.empty((B, int(self.config["num_labels"])), dtype=np.float16)
    _call_timed(
        self,
        "tf_asr_ext_whisper_classify_host",
        mel_np.ctypes.data, 1, B, T_in, out_np.ctypes.data, 1,
    )
    return torch.as_tensor(out_np, dtype=torch.float16, device=mel.device)


def make_asr_ext_methods(packer_module: str, *, cuda: bool | None = None) -> dict[str, Any]:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        source: str | pathlib.Path,
        *,
        cache_dir: str | pathlib.Path | None = None,
        lib_path: str | pathlib.Path | None = None,
    ) -> Any:
        pack_fn = importlib.import_module(packer_module).pack_hf_whisper_weights
        return cls(pack_fn(source, cache_dir=cache_dir), lib_path=lib_path)

    methods: dict[str, Any] = {
        "from_pretrained": from_pretrained,
        "_err": asr_ext_err,
        "forward_ctc": asr_ext_forward_ctc,
        "forward_voxtral": asr_ext_forward_voxtral,
    }
    if cuda is True:
        methods.update(
            {
                "max_beams": property(asr_ext_max_beams),
                "whisper_encode_device": asr_ext_whisper_encode_device,
                "whisper_forward_device": asr_ext_whisper_forward_device,
                "whisper_draft_rounds": property(asr_ext_whisper_draft_rounds),
                "whisper_generate_device": asr_ext_whisper_generate_device,
                "whisper_classify_device": asr_ext_whisper_classify_device,
            }
        )
    elif cuda is False:
        methods.update(
            {
                "whisper_forward_tensor": asr_ext_whisper_forward_tensor,
                "whisper_generate_greedy_tensor": asr_ext_whisper_generate_greedy_tensor,
                "whisper_classify_tensor": asr_ext_whisper_classify_tensor,
            }
        )
    return methods
