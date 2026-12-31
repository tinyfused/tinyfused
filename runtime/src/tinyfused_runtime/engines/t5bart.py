# SPDX-License-Identifier: MIT
"""Shared T5 / mT5 / UMT5 / BART / mBART ctypes bindings and forward helpers."""

from __future__ import annotations

import ctypes
import importlib
import json
import pathlib
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime._checkpoint import pack_version

from ._ctypes_wrapper import bind_signatures, decode_last_error, native_call

_VP, _CP, _CI, _SZ, _F64 = (
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_size_t,
    ctypes.c_double,
)
_I32P, _F32P, _CIP, _F64P, _U16P = (
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint16),
)
_EARLY_STOPPING = {False: 0, True: 1, "never": 2}

_COMMON_SIGNATURES = {
    "create": ([_CP, _CP], _VP),
    "destroy": ([_VP], None),
    "last_error": ([], _CP),
    "encode": ([_VP, _I32P, _CI, _CI, _F32P, _F64P], _CI),
    "decode_logits": ([_VP, _I32P, _CI, _CI, _I32P, _CI, _F32P, _F64P], _CI),
    "generate_greedy": ([_VP, _I32P, _CI, _CI, _CI, _I32P, _CIP, _F64P], _CI),
}

_CUDA_OPTIONAL = (
    ("tf_t5bart_encode_masked", [_VP, _I32P, _I32P, _CI, _CI, _F32P, _F64P]),
    ("tf_t5bart_encode_device", [_VP, _SZ, _SZ, _CI, _CI, _SZ, _CI, _SZ, _F64P]),
    ("tf_t5bart_encode_device_typed", [_VP, _SZ, _CI, _SZ, _CI, _CI, _CI, _SZ, _CI, _SZ, _F64P]),
    ("tf_t5bart_decode_logits_masked", [_VP, _I32P, _I32P, _CI, _CI, _I32P, _I32P, _CI, _F32P, _F32P, _F64P]),
    ("tf_t5bart_decode_logits_device", [_VP, _SZ, _SZ, _CI, _CI, _SZ, _SZ, _CI, _SZ, _SZ, _CI, _SZ, _F64P]),
    (
        "tf_t5bart_decode_logits_device_typed",
        [_VP, _SZ, _CI, _SZ, _CI, _CI, _CI, _SZ, _CI, _SZ, _CI, _CI, _SZ, _SZ, _CI, _SZ, _F64P],
    ),
    (
        "tf_t5bart_generate_greedy_ex",
        [_VP, _I32P, _I32P, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _I32P, _CIP, _F64P],
    ),
    (
        "tf_t5bart_generate_greedy_device",
        [_VP, _SZ, _SZ, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _I32P, _CIP, _SZ, _F64P],
    ),
    (
        "tf_t5bart_generate_greedy_device_typed",
        [_VP, _SZ, _CI, _SZ, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _I32P, _SZ, _CIP, _SZ, _F64P],
    ),
    ("tf_t5bart_max_beams", [_VP]),
    ("tf_t5bart_max_beam_rows", []),
    ("tf_t5bart_steps_in_one_kernel", [_VP]),
    (
        "tf_t5bart_generate_beam_device",
        [
            _VP, _SZ, _CI, _SZ, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _CI,
            _CI, _CI, _F64, _CI, _I32P, _CIP, _SZ, _F64P,
        ],
    ),
)

_METAL_SIGNATURES = {
    "encode_masked": ([_VP, _I32P, _I32P, _CI, _CI, _F32P, _F64P], _CI),
    "decode_logits_masked": ([_VP, _I32P, _I32P, _CI, _CI, _I32P, _I32P, _CI, _F32P, _F32P, _F64P], _CI),
    "decode_logits_masked_f16": ([_VP, _I32P, _I32P, _CI, _CI, _I32P, _I32P, _CI, _U16P, _U16P, _F64P], _CI),
    "generate_greedy_opts": ([_VP, _I32P, _I32P, _CI, _CI, _CI, _CI, _CI, _CI, _CI, _I32P, _CIP, _F64P], _CI),
}

T5BART_TARGET_CLASSES = (
    "T5ForConditionalGeneration",
    "T5EncoderModel",
    "MT5ForConditionalGeneration",
    "MT5EncoderModel",
    "UMT5ForConditionalGeneration",
    "UMT5EncoderModel",
    "BartForConditionalGeneration",
    "MBartForConditionalGeneration",
    "AutoModelForSeq2SeqLM",
    "AutoModel",
)


def bind_t5bart_lib(lib: Any, *, cuda: bool) -> Any:
    """Bind ``tf_t5bart_*`` ctypes signatures on ``lib``."""
    sigs = _COMMON_SIGNATURES if cuda else {**_COMMON_SIGNATURES, **_METAL_SIGNATURES}
    bind_signatures(lib, "tf_t5bart", sigs)
    if cuda:
        for name, argtypes in _CUDA_OPTIONAL:
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = _CI
    return lib


def init_t5bart_meta(
    engine: Any,
    tfw_path: str | pathlib.Path,
    *,
    default_arch: str = "",
    allow_fp32: bool = True,
) -> pathlib.Path:
    path = pathlib.Path(tfw_path)
    engine.tfw_path = path
    engine._meta = json.loads(pathlib.Path(f"{path}.json").read_text(encoding="utf-8"))
    engine.config = engine._meta["config"]
    engine.arch = str(engine._meta.get("arch", default_arch))
    engine.d_model = int(engine.config["d_model"])
    engine.vocab_size = int(engine.config["vocab_size"])
    engine.has_decoder = int(engine.config.get("dec_layers", 0)) > 0
    meta_prec = str(engine._meta.get("precision", "")).lower()
    is_fp32 = bool(engine.config.get("compute_f32")) or meta_prec == "fp32"
    if not allow_fp32 and (is_fp32 or (meta_prec and meta_prec != "fp16")):
        raise ValueError(
            "BareMetalT5Bart only supports FP16 packed weights; "
            f"got unsupported precision {meta_prec or 'fp32'!r}"
        )
    engine.precision = "fp32" if is_fp32 else "fp16"
    engine.has_pos_emb = bool(engine.config.get("has_pos_emb", 0))
    engine.max_pos = int(engine.config.get("max_pos", 4096))
    engine.pos_offset = int(engine.config.get("pos_offset", 0))
    engine.pad_token_id = int(engine.config.get("pad_token_id", 0))
    engine.decoder_start_token_id = int(engine.config.get("decoder_start_token_id", 0))
    engine.eos_token_id = int(engine.config.get("eos_token_id", 1))
    engine.last_ms = 0.0
    return path


def check_t5bart_create(lib: Any, handle: Any) -> Any:
    if not handle:
        err = decode_last_error(lib, "tf_t5bart_last_error", "unknown")
        raise RuntimeError(f"tf_t5bart_create failed: {err}")
    return handle


def prep_mask_np(
    mask: np.ndarray | None, expected: tuple[int, int], name: str = "attention_mask"
) -> tuple[np.ndarray | None, Any]:
    if mask is None:
        return None, None
    arr = np.ascontiguousarray(mask, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape != expected:
        raise ValueError(f"{name} shape {arr.shape} != expected {expected}")
    return arr, arr.ctypes.data_as(_I32P)


def t5bart_err(self: Any, fallback: str) -> RuntimeError:
    err = self._lib.tf_t5bart_last_error()
    return RuntimeError(err.decode() if err else fallback)


def _opt_id(val: int | None) -> int:
    return -1 if val is None else int(val)


def _prep_cuda_int_tensor(
    torch: Any,
    tensor: Any,
    name: str,
    *,
    allow_bool: bool = False,
    expected_shape: tuple[int, int] | None = None,
) -> tuple[Any, int]:
    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
        raise TypeError(f"{name} must be a CUDA torch.Tensor")
    allowed = (torch.int32, torch.int64, torch.bool) if allow_bool else (torch.int32, torch.int64)
    if tensor.dtype not in allowed:
        raise TypeError(f"{name} dtype {tensor.dtype} unsupported (expected {allowed})")
    t = tensor.unsqueeze(0) if tensor.ndim == 1 else tensor
    if t.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(tensor.shape)}")
    if expected_shape is not None and tuple(t.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(t.shape)} != {expected_shape}")
    return t.contiguous(), int(t.element_size())


def _prep_opt_cuda_mask(
    torch: Any, mask: Any | None, name: str, shape: tuple[int, int]
) -> tuple[Any | None, int, int]:
    if mask is None:
        return None, 0, 4
    mt, mb = _prep_cuda_int_tensor(torch, mask, name, allow_bool=True, expected_shape=shape)
    return mt, int(mt.data_ptr()), mb


def _resolve_out_dtype(torch: Any, dtype: Any | None) -> tuple[Any, bool]:
    dt = torch.float16 if dtype is None else dtype
    if dt not in (torch.float16, torch.float32):
        raise TypeError(f"Unsupported output dtype {dt} (expected float16 or float32)")
    return dt, bool(dt == torch.float16)


def _to_i32_np(torch: Any, tensor: Any | None) -> np.ndarray | None:
    if tensor is None:
        return None
    return tensor.detach().cpu().to(dtype=torch.int32).numpy()


def install_t5bart(
    patches: Any,
    dropin: Any,
    load_dropin_fn: Any,
    target_classes: tuple[str, ...],
    *,
    fp32: bool = False,
) -> bool:
    """Install T5 / BART drop-in hooks for CUDA or Metal."""
    from tinyfused_runtime import _t5bart

    setup = (
        partial(_t5bart.setup, dropin, load_dropin_fn, fp32=True)
        if fp32
        else partial(_t5bart.setup, dropin, load_dropin_fn)
    )
    return bool(
        patches.install(
            *(
                (
                    "transformers",
                    cls,
                    "from_pretrained",
                    patches.loader(setup, matches=_t5bart.matches_model),
                )
                for cls in target_classes
            )
        )
    )


def load_t5bart_dropin(
    engine_cls: type[Any],
    packer_module: str,
    cached_pack: Any,
    snapshot_path: Any,
    ref: Any,
    model: Any,
    options: dict[str, Any],
    *,
    allow_fp32: bool,
) -> Any:
    from tinyfused_runtime import _t5bart

    mod = importlib.import_module(packer_module)
    source = snapshot_path(ref, model, options)
    if allow_fp32:
        full = _t5bart.needs_fp32(model)
        packer = (
            partial(mod.pack_t5bart_weights, precision="fp32")
            if full
            else mod.pack_t5bart_weights
        )
        return engine_cls(
            cached_pack(
                "t5bart",
                source,
                packer,
                variant=pack_version(source) + ("-fp32" if full else ""),
                version=mod.PACK_VERSION,
            )
        )
    return engine_cls(
        cached_pack("t5bart", source, mod.pack_t5bart_weights, version=mod.PACK_VERSION)
    )


@native_call
def t5bart_encode(
    self: Any, input_ids: np.ndarray, attention_mask: np.ndarray | None = None
) -> np.ndarray:
    arr = np.ascontiguousarray(input_ids, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    bsz, seq_len = arr.shape
    _m_arr, m_ptr = prep_mask_np(attention_mask, (bsz, seq_len))
    out = np.empty((bsz, seq_len, self.d_model), dtype=np.float32)
    ms = ctypes.c_double(0.0)
    if m_ptr is not None or not hasattr(self._lib, "tf_t5bart_encode") or getattr(self, "_always_masked_encode", False):
        rc = self._lib.tf_t5bart_encode_masked(
            self._handle, arr.ctypes.data_as(_I32P), m_ptr, bsz, seq_len, out.ctypes.data_as(_F32P), ctypes.byref(ms)
        )
    else:
        rc = self._lib.tf_t5bart_encode(
            self._handle, arr.ctypes.data_as(_I32P), bsz, seq_len, out.ctypes.data_as(_F32P), ctypes.byref(ms)
        )
    if rc != 0:
        raise self._err("tf_t5bart_encode failed")
    self.last_ms = ms.value
    return out


@native_call
def t5bart_decode_logits(
    self: Any,
    input_ids: np.ndarray,
    decoder_input_ids: np.ndarray,
    attention_mask: np.ndarray | None = None,
    decoder_attention_mask: np.ndarray | None = None,
    return_encoder_hidden: bool = False,
) -> Any:
    enc = np.ascontiguousarray(input_ids, dtype=np.int32)
    dec = np.ascontiguousarray(decoder_input_ids, dtype=np.int32)
    if enc.ndim == 1:
        enc = enc[None, :]
    if dec.ndim == 1:
        dec = dec[None, :]
    bsz, s_enc = enc.shape
    if dec.shape[0] != bsz:
        raise ValueError(f"Batch mismatch: enc {enc.shape} vs dec {dec.shape}")
    s_dec = dec.shape[1]
    _em, em_ptr = prep_mask_np(attention_mask, (bsz, s_enc))
    _dm, dm_ptr = prep_mask_np(decoder_attention_mask, (bsz, s_dec), "decoder_attention_mask")
    out = np.empty((bsz, s_dec, self.vocab_size), dtype=np.float32)
    enc_h = np.empty((bsz, s_enc, self.d_model), dtype=np.float32) if return_encoder_hidden else None
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_t5bart_decode_logits_masked(
        self._handle,
        enc.ctypes.data_as(_I32P),
        em_ptr,
        bsz,
        s_enc,
        dec.ctypes.data_as(_I32P),
        dm_ptr,
        s_dec,
        out.ctypes.data_as(_F32P),
        enc_h.ctypes.data_as(_F32P) if enc_h is not None else None,
        ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_decode_logits failed")
    self.last_ms = ms.value
    return (out, enc_h) if enc_h is not None else out


@native_call
def _cuda_encode_device(
    self: Any,
    enc_ids_ptr: int,
    enc_mask_ptr: int,
    bsz: int,
    s_enc: int,
    out_hidden_ptr: int,
    out_is_f16: bool,
    stream: int,
) -> None:
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_t5bart_encode_device(
        self._handle, enc_ids_ptr, enc_mask_ptr, bsz, s_enc, out_hidden_ptr, int(out_is_f16), stream, ctypes.byref(ms)
    )
    if rc != 0:
        raise self._err("tf_t5bart_encode_device failed")
    self.last_ms = ms.value


@native_call
def _cuda_encode_tensor(
    self: Any,
    input_ids: Any,
    attention_mask: Any | None = None,
    *,
    dtype: Any | None = None,
) -> Any:
    import torch  # type: ignore[import-not-found]

    ids, ids_b = _prep_cuda_int_tensor(torch, input_ids, "input_ids")
    bsz, seq_len = int(ids.shape[0]), int(ids.shape[1])
    _mt, mask_ptr, mask_b = _prep_opt_cuda_mask(torch, attention_mask, "attention_mask", (bsz, seq_len))
    out_dt, out_f16 = _resolve_out_dtype(torch, dtype)
    out = torch.empty((bsz, seq_len, self.d_model), dtype=out_dt, device=ids.device)
    stream = int(torch.cuda.current_stream(ids.device).cuda_stream)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_t5bart_encode_device_typed(
        self._handle, int(ids.data_ptr()), ids_b, mask_ptr, mask_b, bsz, seq_len,
        int(out.data_ptr()), int(out_f16), stream, ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_encode_device_typed failed")
    self.last_ms = ms.value
    return out


@native_call
def _cuda_decode_logits_device(
    self: Any,
    enc_ids_ptr: int,
    enc_mask_ptr: int,
    bsz: int,
    s_enc: int,
    dec_ids_ptr: int,
    dec_mask_ptr: int,
    s_dec: int,
    out_logits_ptr: int,
    out_enc_hidden_ptr: int,
    out_is_f16: bool,
    stream: int,
) -> None:
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_t5bart_decode_logits_device(
        self._handle, enc_ids_ptr, enc_mask_ptr, bsz, s_enc, dec_ids_ptr, dec_mask_ptr,
        s_dec, out_logits_ptr, out_enc_hidden_ptr, int(out_is_f16), stream, ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_decode_logits_device failed")
    self.last_ms = ms.value


@native_call
def _cuda_decode_logits_tensor(
    self: Any,
    input_ids: Any,
    decoder_input_ids: Any,
    attention_mask: Any | None = None,
    decoder_attention_mask: Any | None = None,
    *,
    dtype: Any | None = None,
    return_encoder_hidden: bool = False,
) -> Any:
    import torch

    enc, enc_b = _prep_cuda_int_tensor(torch, input_ids, "input_ids")
    dec, dec_b = _prep_cuda_int_tensor(torch, decoder_input_ids, "decoder_input_ids")
    bsz, s_enc, s_dec = int(enc.shape[0]), int(enc.shape[1]), int(dec.shape[1])
    if int(dec.shape[0]) != bsz:
        raise ValueError(f"Batch mismatch: enc {tuple(enc.shape)} vs dec {tuple(dec.shape)}")
    _em, em_ptr, em_b = _prep_opt_cuda_mask(torch, attention_mask, "attention_mask", (bsz, s_enc))
    _dm, dm_ptr, dm_b = _prep_opt_cuda_mask(torch, decoder_attention_mask, "decoder_attention_mask", (bsz, s_dec))
    out_dt, out_f16 = _resolve_out_dtype(torch, dtype)
    logits = torch.empty((bsz, s_dec, self.vocab_size), dtype=out_dt, device=enc.device)
    enc_h = torch.empty((bsz, s_enc, self.d_model), dtype=out_dt, device=enc.device) if return_encoder_hidden else None
    stream = int(torch.cuda.current_stream(enc.device).cuda_stream)
    ms = ctypes.c_double(0.0)
    rc = self._lib.tf_t5bart_decode_logits_device_typed(
        self._handle, int(enc.data_ptr()), enc_b, em_ptr, em_b, bsz, s_enc,
        int(dec.data_ptr()), dec_b, dm_ptr, dm_b, s_dec, int(logits.data_ptr()),
        int(enc_h.data_ptr()) if enc_h is not None else 0, int(out_f16), stream, ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_decode_logits_device_typed failed")
    self.last_ms = ms.value
    return (logits, enc_h) if enc_h is not None else logits


def _greedy_opts_args(
    decoder_start_token_id: int | None,
    eos_token_id: int | None,
    pad_token_id: int | None,
    forced_bos_token_id: int | None,
    forced_eos_token_id: int | None,
    min_length: int,
    no_repeat_ngram_size: int,
) -> tuple[int, ...]:
    return (
        _opt_id(decoder_start_token_id),
        _opt_id(eos_token_id),
        _opt_id(pad_token_id),
        _opt_id(forced_bos_token_id),
        _opt_id(forced_eos_token_id),
        int(min_length),
        int(no_repeat_ngram_size),
    )


@native_call
def _cuda_generate_greedy(
    self: Any,
    input_ids: np.ndarray,
    max_new_tokens: int = 32,
    *,
    attention_mask: np.ndarray | None = None,
    decoder_start_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    forced_bos_token_id: int | None = None,
    forced_eos_token_id: int | None = None,
    min_length: int = 0,
    no_repeat_ngram_size: int = 0,
) -> np.ndarray:
    enc = np.ascontiguousarray(input_ids, dtype=np.int32)
    if enc.ndim == 1:
        enc = enc[None, :]
    bsz, s_enc = enc.shape
    _em, em_ptr = prep_mask_np(attention_mask, (bsz, s_enc))
    out = np.zeros((bsz, max_new_tokens + 1), dtype=np.int32)
    out_len, ms = ctypes.c_int(0), ctypes.c_double(0.0)
    opts = _greedy_opts_args(
        decoder_start_token_id, eos_token_id, pad_token_id,
        forced_bos_token_id, forced_eos_token_id, min_length, no_repeat_ngram_size,
    )
    rc = self._lib.tf_t5bart_generate_greedy_ex(
        self._handle, enc.ctypes.data_as(_I32P), em_ptr, bsz, s_enc, max_new_tokens,
        *opts, out.ctypes.data_as(_I32P), ctypes.byref(out_len), ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_generate_greedy failed")
    self.last_ms = ms.value
    return out[:, : out_len.value]


@native_call
def _cuda_generate_greedy_device(
    self: Any,
    enc_ids_ptr: int,
    enc_mask_ptr: int,
    bsz: int,
    s_enc: int,
    max_new_tokens: int,
    *,
    decoder_start_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    forced_bos_token_id: int | None = None,
    forced_eos_token_id: int | None = None,
    min_length: int = 0,
    no_repeat_ngram_size: int = 0,
    stream: int = 0,
) -> np.ndarray:
    out = np.zeros((bsz, max_new_tokens + 1), dtype=np.int32)
    out_len, ms = ctypes.c_int(0), ctypes.c_double(0.0)
    opts = _greedy_opts_args(
        decoder_start_token_id, eos_token_id, pad_token_id,
        forced_bos_token_id, forced_eos_token_id, min_length, no_repeat_ngram_size,
    )
    rc = self._lib.tf_t5bart_generate_greedy_device(
        self._handle, enc_ids_ptr, enc_mask_ptr, bsz, s_enc, max_new_tokens,
        *opts, out.ctypes.data_as(_I32P), ctypes.byref(out_len), stream, ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_generate_greedy_device failed")
    self.last_ms = ms.value
    return out[:, : out_len.value]


@native_call
def _cuda_generate_greedy_tensor(
    self: Any,
    input_ids: Any,
    max_new_tokens: int = 32,
    *,
    attention_mask: Any | None = None,
    decoder_start_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    forced_bos_token_id: int | None = None,
    forced_eos_token_id: int | None = None,
    min_length: int = 0,
    no_repeat_ngram_size: int = 0,
) -> Any:
    import torch

    enc, enc_b = _prep_cuda_int_tensor(torch, input_ids, "input_ids")
    bsz, s_enc = int(enc.shape[0]), int(enc.shape[1])
    _em, em_ptr, em_b = _prep_opt_cuda_mask(torch, attention_mask, "attention_mask", (bsz, s_enc))
    out_flat = torch.empty(bsz * (max_new_tokens + 1), dtype=torch.int64, device=enc.device)
    out_len, ms = ctypes.c_int(0), ctypes.c_double(0.0)
    stream = int(torch.cuda.current_stream(enc.device).cuda_stream)
    opts = _greedy_opts_args(
        decoder_start_token_id, eos_token_id, pad_token_id,
        forced_bos_token_id, forced_eos_token_id, min_length, no_repeat_ngram_size,
    )
    rc = self._lib.tf_t5bart_generate_greedy_device_typed(
        self._handle, int(enc.data_ptr()), enc_b, em_ptr, em_b, bsz, s_enc, max_new_tokens,
        *opts, None, int(out_flat.data_ptr()), ctypes.byref(out_len), stream, ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_generate_greedy_device_typed failed")
    self.last_ms = ms.value
    gen = out_len.value
    return out_flat[: bsz * gen].view(bsz, gen)


@native_call
def _cuda_generate_beam_tensor(
    self: Any,
    input_ids: Any,
    max_new_tokens: int,
    *,
    num_beams: int,
    decoder_start_token_id: int,
    eos_token_id: int,
    fill_token_id: int,
    attention_mask: Any | None = None,
    forced_bos_token_id: int | None = None,
    forced_eos: bool = False,
    min_length: int = 0,
    no_repeat_ngram_size: int = 0,
    length_penalty: float = 1.0,
    early_stopping: bool | str = False,
) -> Any:
    import torch

    enc, enc_b = _prep_cuda_int_tensor(torch, input_ids, "input_ids")
    bsz, s_enc = int(enc.shape[0]), int(enc.shape[1])
    _em, em_ptr, em_b = _prep_opt_cuda_mask(torch, attention_mask, "attention_mask", (bsz, s_enc))
    out = np.empty((bsz, max_new_tokens + 1), dtype=np.int32)
    out_len, ms = ctypes.c_int(0), ctypes.c_double(0.0)
    stream = int(torch.cuda.current_stream(enc.device).cuda_stream)
    rc = self._lib.tf_t5bart_generate_beam_device(
        self._handle, int(enc.data_ptr()), enc_b, em_ptr, em_b, bsz, s_enc,
        int(num_beams), int(max_new_tokens), int(decoder_start_token_id), int(eos_token_id),
        int(fill_token_id), _opt_id(forced_bos_token_id), int(forced_eos), int(min_length),
        int(no_repeat_ngram_size), float(length_penalty), _EARLY_STOPPING[early_stopping],
        out.ctypes.data_as(_I32P), ctypes.byref(out_len), stream, ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_generate_beam_device failed")
    self.last_ms = ms.value
    return torch.from_numpy(out[:, : out_len.value].astype(np.int64)).to(enc.device)


@native_call
def _metal_generate_greedy(
    self: Any,
    input_ids: np.ndarray,
    max_new_tokens: int = 32,
    *,
    attention_mask: np.ndarray | None = None,
    min_length: int = 0,
    forced_bos_token_id: int | None = None,
    forced_eos_token_id: int | None = None,
    no_repeat_ngram_size: int = 0,
) -> np.ndarray:
    enc = np.ascontiguousarray(input_ids, dtype=np.int32)
    if enc.ndim == 1:
        enc = enc[None, :]
    bsz, s_enc = enc.shape
    _em, em_ptr = prep_mask_np(attention_mask, (bsz, s_enc))
    out = np.zeros((bsz, max_new_tokens + 1), dtype=np.int32)
    out_len, ms = ctypes.c_int(0), ctypes.c_double(0.0)
    min_new = max(0, int(min_length) - 1) if min_length > 0 else 0
    rc = self._lib.tf_t5bart_generate_greedy_opts(
        self._handle, enc.ctypes.data_as(_I32P), em_ptr, bsz, s_enc, int(max_new_tokens),
        min_new, _opt_id(forced_bos_token_id), _opt_id(forced_eos_token_id),
        int(no_repeat_ngram_size), out.ctypes.data_as(_I32P), ctypes.byref(out_len), ctypes.byref(ms),
    )
    if rc != 0:
        raise self._err("tf_t5bart_generate_greedy_opts failed")
    self.last_ms = ms.value
    return out[:, : out_len.value]


def _metal_encode_tensor(
    self: Any, input_ids: Any, attention_mask: Any | None = None, *, dtype: Any | None = None
) -> Any:
    import torch  # type: ignore[import-not-found]

    out_np = self.encode(_to_i32_np(torch, input_ids), attention_mask=_to_i32_np(torch, attention_mask))
    return torch.as_tensor(out_np, dtype=dtype if dtype is not None else torch.float16, device=input_ids.device)


@native_call
def _metal_decode_logits_tensor(
    self: Any,
    input_ids: Any,
    decoder_input_ids: Any,
    attention_mask: Any | None = None,
    decoder_attention_mask: Any | None = None,
    *,
    dtype: Any | None = None,
    return_encoder_hidden: bool = False,
) -> Any:
    import torch

    enc_np, dec_np = _to_i32_np(torch, input_ids), _to_i32_np(torch, decoder_input_ids)
    em_np, dm_np = _to_i32_np(torch, attention_mask), _to_i32_np(torch, decoder_attention_mask)
    out_dt = dtype if dtype is not None else torch.float16
    if out_dt == torch.float16:
        enc_a = np.ascontiguousarray(enc_np, dtype=np.int32)
        dec_a = np.ascontiguousarray(dec_np, dtype=np.int32)
        bsz, s_enc, s_dec = enc_a.shape[0], enc_a.shape[1], dec_a.shape[1]
        _em, em_p = prep_mask_np(em_np, (bsz, s_enc))
        _dm, dm_p = prep_mask_np(dm_np, (bsz, s_dec))
        logits_f16 = np.empty((bsz, s_dec, self.vocab_size), dtype=np.float16)
        enc_f16 = np.empty((bsz, s_enc, self.d_model), dtype=np.float16) if return_encoder_hidden else None
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_t5bart_decode_logits_masked_f16(
            self._handle, enc_a.ctypes.data_as(_I32P), em_p, bsz, s_enc,
            dec_a.ctypes.data_as(_I32P), dm_p, s_dec,
            logits_f16.ctypes.data_as(_U16P),
            enc_f16.ctypes.data_as(_U16P) if enc_f16 is not None else None,
            ctypes.byref(ms),
        )
        if rc != 0:
            raise self._err("tf_t5bart_decode_logits_masked_f16 failed")
        self.last_ms = ms.value
        res: Any = (logits_f16, enc_f16) if (return_encoder_hidden and enc_f16 is not None) else logits_f16
    else:
        res = self.decode_logits(
            enc_np, dec_np, attention_mask=em_np, decoder_attention_mask=dm_np,
            return_encoder_hidden=return_encoder_hidden,
        )
    if return_encoder_hidden:
        return (
            torch.as_tensor(res[0], dtype=out_dt, device=input_ids.device),
            torch.as_tensor(res[1], dtype=out_dt, device=input_ids.device),
        )
    return torch.as_tensor(res, dtype=out_dt, device=input_ids.device)


def _metal_generate_greedy_tensor(
    self: Any,
    input_ids: Any,
    max_new_tokens: int,
    *,
    attention_mask: Any | None = None,
    decoder_start_token_id: int | None = None,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    forced_bos_token_id: int | None = None,
    forced_eos_token_id: int | None = None,
    min_length: int = 0,
    no_repeat_ngram_size: int = 0,
) -> Any:
    import torch

    del decoder_start_token_id, eos_token_id, pad_token_id
    ids_np = self.generate_greedy(
        _to_i32_np(torch, input_ids),
        max_new_tokens=max_new_tokens,
        attention_mask=_to_i32_np(torch, attention_mask),
        min_length=min_length,
        forced_bos_token_id=forced_bos_token_id,
        forced_eos_token_id=forced_eos_token_id,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    return torch.as_tensor(ids_np, dtype=torch.long, device=input_ids.device)


T5BART_COMMON_METHODS = {
    "_err": t5bart_err,
    "encode": t5bart_encode,
    "decode_logits": t5bart_decode_logits,
}


def make_t5bart_methods(
    *,
    cuda: bool,
    packer_module: str,
    default_cache_dir_fn: Callable[[str], pathlib.Path],
) -> dict[str, Any]:
    methods = dict(T5BART_COMMON_METHODS)
    if cuda:
        @classmethod
        def from_pretrained(
            cls: type[Any],
            model_id_or_dir: str | pathlib.Path,
            cache_dir: str | pathlib.Path | None = None,
            lib_path: str | pathlib.Path | None = None,
            precision: str = "fp16",
        ) -> Any:
            pack_fn = importlib.import_module(packer_module).pack_t5bart_weights
            slug = str(model_id_or_dir).strip("/").replace("/", "__") + (
                "-fp32" if precision == "fp32" else ""
            )
            cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn("t5bart")
            return cls(pack_fn(model_id_or_dir, cdir / f"{slug}.tfw", precision=precision), lib_path=lib_path)

        @native_call
        def steps_in_one_kernel(self: Any) -> bool:
            return bool(self._lib.tf_t5bart_steps_in_one_kernel(self._handle))

        methods.update(
            {
                "from_pretrained": from_pretrained,
                "has_device_api": property(lambda self: hasattr(self._lib, "tf_t5bart_encode_device")),
                "has_typed_device_api": property(lambda self: hasattr(self._lib, "tf_t5bart_encode_device_typed")),
                "max_beam_rows": property(lambda self: int(self._lib.tf_t5bart_max_beam_rows())),
                "steps_in_one_kernel": property(steps_in_one_kernel),
                "encode_device": _cuda_encode_device,
                "encode_tensor": _cuda_encode_tensor,
                "decode_logits_device": _cuda_decode_logits_device,
                "decode_logits_tensor": _cuda_decode_logits_tensor,
                "generate_greedy": _cuda_generate_greedy,
                "generate_greedy_device": _cuda_generate_greedy_device,
                "generate_greedy_tensor": _cuda_generate_greedy_tensor,
                "generate_beam_tensor": _cuda_generate_beam_tensor,
            }
        )
    else:
        @classmethod
        def from_pretrained(  # type: ignore[misc]
            cls: type[Any],
            model_id_or_dir: str | pathlib.Path,
            cache_dir: str | pathlib.Path | None = None,
            lib_path: str | pathlib.Path | None = None,
        ) -> Any:
            pack_fn = importlib.import_module(packer_module).pack_t5bart_weights
            slug = str(model_id_or_dir).strip("/").replace("/", "__")
            cdir = pathlib.Path(cache_dir) if cache_dir else default_cache_dir_fn("t5bart")
            return cls(pack_fn(model_id_or_dir, cdir / f"{slug}.tfw"), lib_path=lib_path)

        methods.update(
            {
                "from_pretrained": from_pretrained,
                "generate_greedy": _metal_generate_greedy,
                "encode_tensor": _metal_encode_tensor,
                "decode_logits_tensor": _metal_decode_logits_tensor,
                "generate_greedy_tensor": _metal_generate_greedy_tensor,
            }
        )
    return methods
