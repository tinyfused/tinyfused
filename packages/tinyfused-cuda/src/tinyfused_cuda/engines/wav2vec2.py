# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA Wav2Vec2 / HuBERT / WavLM engine."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.wav2vec2 import (
    bind_wav2vec2_lib,
    check_wav2vec2_create,
    check_wav2vec2_rc,
    init_wav2vec2_meta,
    make_wav2vec2_from_pretrained,
    prepare_wav2vec2_forward,
)

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._dropin import ModelPatches, torch_module
from tinyfused_cuda._native import NativeCalls, native_call, native_close
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "wav2vec2", lambda lib: bind_wav2vec2_lib(lib, cuda=True), lib_path
    )


@attach_methods(
    {
        "from_pretrained": make_wav2vec2_from_pretrained(
            "tinyfused_cuda.packers.wav2vec2", default_cache_dir
        ),
    },
    destroy_fn=None,
    context_manager=False,
)
class BareCudaWav2Vec2(NativeCalls):
    """Unified Bare-CUDA Wav2Vec2 / HuBERT / WavLM encoder & CTC engine."""

    supports_f16_io = True
    supports_full_input = True  # forward_device takes `full`
    full_input: Any = None  # the stream and values of tinyfused_runtime._wave_input

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        use_cuda_graph: bool = True,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_wav2vec2_meta(self, tfw_path, use_cuda_graph)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_wav2vec2_create(
            self._lib, self._lib.tf_wav2vec2_create(None, str(path).encode())
        )
        self._null_vl = ctypes.POINTER(ctypes.c_int32)()
        self._fwd_io = self._lib.tf_wav2vec2_forward_device_full
        self.normalise = self._lib.tf_wav2vec2_normalise
        self.sum_pieces = self._lib.tf_wav2vec2_sum_pieces
        self.scale = self._lib.tf_wav2vec2_scale

    @native_close
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tf_wav2vec2_destroy(self._handle)
            self._handle = None
            self.full_input = None

    def output_length(self, L_in: int) -> int:
        """Compute feature-extractor output sequence length ``T`` for ``L_in`` samples."""
        L = int(L_in)
        for k, s in zip(self._conv_kernel, self._conv_stride):
            if L < k:
                return 0
            L = (L - k) // s + 1
        return L

    def _valid_lengths(
        self, attention_mask: Any | None, B: int, L_in: int, T: int
    ) -> np.ndarray | None:
        if attention_mask is None:
            return None
        if hasattr(attention_mask, "detach"):
            m = attention_mask.detach()
            if m.ndim == 1:
                m = m.unsqueeze(0)
            if tuple(m.shape) != (B, L_in):
                raise ValueError(
                    f"attention_mask shape {tuple(m.shape)} != {(B, L_in)}"
                )
            non_padded = m.to(dtype=torch_module().int64).sum(dim=-1).cpu().numpy()
        else:
            m = np.asarray(attention_mask)
            if m.ndim == 1:
                m = m[None, :]
            if m.shape != (B, L_in):
                raise ValueError(f"attention_mask shape {m.shape} != {(B, L_in)}")
            non_padded = m.astype(np.int64).sum(axis=-1)

        lens = np.asarray(non_padded, dtype=np.int64)
        for k, s in zip(self._conv_kernel, self._conv_stride):
            lens = (lens - k) // s + 1
        if np.any(lens <= 0) or np.any(lens > T):
            raise ValueError(
                f"Computed feature lengths {lens.tolist()} out of range [1, {T}]"
            )
        if bool(np.all(lens == T)):
            return None
        return np.ascontiguousarray(lens, dtype=np.int32)

    @native_call
    def forward(
        self,
        input_values: np.ndarray,
        attention_mask: np.ndarray | None = None,
        return_hidden: bool = False,
        return_extract_features: bool = False,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        arr, B, L_in, T, out = prepare_wav2vec2_forward(self, input_values, return_hidden)
        valid_lens = self._valid_lengths(attention_mask, B, L_in, T)
        vl_ptr = (
            valid_lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if valid_lens is not None
            else ctypes.POINTER(ctypes.c_int32)()
        )
        ext = (
            np.empty((B, T, self.conv_dim_last), dtype=np.float32)
            if return_extract_features
            else None
        )
        ext_ptr = (
            ext.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if ext is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        out_t, ms = ctypes.c_int(0), ctypes.c_double(0.0)
        cg = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
        rc = self._lib.tf_wav2vec2_forward_f32_ex(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vl_ptr,
            B,
            L_in,
            1 if return_hidden else 0,
            1 if cg else 0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ext_ptr,
            ctypes.byref(out_t),
            ctypes.byref(ms),
        )
        check_wav2vec2_rc(self._lib, rc, "tf_wav2vec2_forward_f32_ex")
        self.last_ms = ms.value
        return (out, ext) if ext is not None else out

    def _resolve_valid_ptr(
        self,
        attention_mask: Any | None,
        valid_lengths: np.ndarray | None,
        B: int,
        L_in: int,
        T: int,
    ) -> tuple[np.ndarray | None, Any]:
        if valid_lengths is None:
            valid_lengths = self._valid_lengths(attention_mask, B, L_in, T)
        else:
            valid_lengths = np.ascontiguousarray(valid_lengths, dtype=np.int32)
            if valid_lengths.shape != (B,):
                raise ValueError(f"valid_lengths shape {valid_lengths.shape} != {(B,)}")
        vl_ptr = (
            valid_lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if valid_lengths is not None
            else ctypes.POINTER(ctypes.c_int32)()
        )
        return valid_lengths, vl_ptr

    def _alloc_device_outputs(
        self,
        torch: Any,
        device: Any,
        stream: Any | None,
        B: int,
        T: int,
        out_dim: int,
        alloc_dtype: Any,
        return_extract_features: bool,
    ) -> tuple[Any, Any, Any]:
        extract_dtype = alloc_dtype if self.conv_dim_last % 4 == 0 else torch.float32
        if stream is None:
            cur = torch.cuda.current_stream(device)
            out = torch.empty((B, T, out_dim), device=device, dtype=alloc_dtype)
            ext = (
                torch.empty(
                    (B, T, self.conv_dim_last), device=device, dtype=extract_dtype
                )
                if return_extract_features
                else None
            )
            return cur, out, ext
        with torch.cuda.stream(stream):
            out = torch.empty((B, T, out_dim), device=device, dtype=alloc_dtype)
            ext = (
                torch.empty(
                    (B, T, self.conv_dim_last), device=device, dtype=extract_dtype
                )
                if return_extract_features
                else None
            )
        return stream, out, ext

    @native_call
    def start(self, full: Any, stream: Any) -> bool:
        """Run the next pass ahead on `full` if the last calls went that way."""
        return bool(
            self._lib.tf_wav2vec2_start(
                self._handle, full.data_ptr(), *full.shape, stream.cuda_stream
            )
        )

    @native_call
    def start_waves(
        self, rows: list[int], size: int, stream: Any, normalise: bool = True
    ) -> list[tuple[float, float]] | None:
        """The same from the addresses of FP32 waves on the host."""
        count = len(rows)
        at = (ctypes.c_size_t * count)(*rows)
        means, divisors = (ctypes.c_float * count)(), (ctypes.c_float * count)()
        fn_ex = getattr(self._lib, "tf_wav2vec2_start_waves_ex", None)
        if fn_ex is None:
            return None
        if not fn_ex(
            self._handle,
            at,
            count,
            size,
            int(normalise),
            means,
            divisors,
            stream.cuda_stream,
        ):
            return None
        return list(zip(means, divisors))

    def _prepare_device_input(
        self, torch: Any, input_values: Any, full: Any | None
    ) -> tuple[Any, bool, int, int, int, Any | None]:
        x = input_values if input_values.is_contiguous() else input_values.contiguous()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        in_f16 = x.dtype == torch.float16
        if not in_f16 and x.dtype != torch.float32:
            x = x.float()
        B, L_in = int(x.shape[0]), int(x.shape[1])
        T = self.output_length(L_in)
        if T <= 0:
            raise ValueError(f"Audio length {L_in} too short")
        if full is not None and (not in_f16 or full.shape != x.shape or full.device != x.device):
            full = None
        return x, in_f16, B, L_in, T, full

    @native_call
    def forward_device(
        self,
        input_values: Any,
        attention_mask: Any | None = None,
        return_hidden: bool = False,
        return_extract_features: bool = False,
        use_cuda_graph: bool | None = None,
        stream: Any | None = None,
        valid_lengths: np.ndarray | None = None,
        out_dtype: Any | None = None,
        full: Any | None = None,
    ) -> Any:
        torch = torch_module()
        x, in_f16, B, L_in, T, full = self._prepare_device_input(torch, input_values, full)
        if attention_mask is None and valid_lengths is None:
            _vl_keep, vl_ptr = None, self._null_vl
        else:
            _vl_keep, vl_ptr = self._resolve_valid_ptr(
                attention_mask, valid_lengths, B, L_in, T
            )
        out_dim = self.vocab_size if (self.has_lm_head and not return_hidden) else self.hidden_dim
        out_f16 = out_dtype == torch.float16
        cur_stream, out, ext = self._alloc_device_outputs(
            torch,
            x.device,
            stream,
            B,
            T,
            out_dim,
            torch.float16 if out_f16 else torch.float32,
            return_extract_features,
        )
        out_t, ms = ctypes.c_int(0), ctypes.c_double(0.0)
        cg = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
        rc = self._fwd_io(
            self._handle,
            x.data_ptr(),
            full.data_ptr() if full is not None else 0,
            vl_ptr,
            B,
            L_in,
            int(return_hidden),
            int(cg),
            int(in_f16),
            int(out_f16),
            int(ext is not None and ext.dtype == torch.float16),
            out.data_ptr(),
            ext.data_ptr() if ext is not None else 0,
            cur_stream.cuda_stream,
            ctypes.byref(out_t),
            ctypes.byref(ms),
        )
        if rc != 0:
            err = self._lib.tf_wav2vec2_last_error()
            raise RuntimeError(
                err.decode() if err else "tf_wav2vec2_forward_device_full failed"
            )
        self.last_ms = ms.value
        return (out, ext) if ext is not None else out


_patches = ModelPatches("wav2vec2")


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Accelerate HF Wav2Vec2 / HuBERT / WavLM models & CTC heads on CUDA."""
    from tinyfused_runtime import _wav2vec2

    return _wav2vec2.install(_dropin, _patches, BareCudaWav2Vec2, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore upstream Wav2Vec2 / HuBERT / WavLM loaders and models."""
    _patches.uninstall()
