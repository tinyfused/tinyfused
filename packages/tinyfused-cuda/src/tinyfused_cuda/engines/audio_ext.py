# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-CUDA Extended Audio Engine (ECAPA-TDNN, AST, MusicGen)."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, decode_last_error, load_bound_lib
from tinyfused_runtime.engines.audio_ext import (
    ast_seq_len,
    bind_audio_ext_lib,
    check_audio_ext_create,
    init_audio_ext_meta,
    make_audio_ext_methods,
)

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._dropin import ModelPatches, torch_module
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "audio_ext", lambda lib: bind_audio_ext_lib(lib, cuda=True), lib_path
    )


@attach_methods(
    make_audio_ext_methods("tinyfused_cuda.packers.audio_ext", default_cache_dir),
    destroy_fn="tf_audio_ext_destroy",
    context_manager=False,
)
class BareCudaAudioExt(NativeCalls):
    """Unified Bare-CUDA ECAPA-TDNN / AST / MusicGen engine."""

    reads_waves = True  # it has the filter bank of the AST extractor, see set_bank

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_audio_ext_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_audio_ext_create(
            self._lib, self._lib.tf_audio_ext_create(None, str(path).encode())
        )
        # Calls of the extractor that the card has done, passes started in them, and those that a model call has used.
        self.extracted = self.passes_started = self.passes_used = 0

    @native_call
    def set_bank(
        self,
        window: np.ndarray,
        matrix: np.ndarray,
        frames: int,
        mean: float,
        divisor: float,
    ) -> None:
        """Set the filter bank for ``extract``: FP32, a window of 400 samples and weights of [bands, 257]."""
        rc = self._lib.tf_audio_ext_ast_set_bank(
            self._handle,
            window.ctypes.data,
            matrix.ctypes.data,
            matrix.shape[0],
            frames,
            mean,
            divisor,
        )
        if rc != 0:
            raise RuntimeError("tf_audio_ext_ast_set_bank failed")

    @native_call
    def extract(self, rows: list[np.ndarray], out: int, stream: int) -> bool:
        """Write the normalised log filter bank of FP32 waves to ``out``. False: a value is not finite, nothing written.

        The next model call on these values may find its pass already under way. ``torch.cuda.OutOfMemoryError``: the card has no
        room for it, and nothing has started.
        """
        count = len(rows)
        at = (ctypes.c_void_p * count)(*(row.__array_interface__["data"][0] for row in rows))
        sizes = (ctypes.c_int64 * count)(*(row.size for row in rows))
        rc = self._lib.tf_audio_ext_ast_extract(self._handle, at, sizes, count, out, stream)
        if rc < 0:
            err = decode_last_error(self._lib, "tf_audio_ext_last_error", "unknown")
            text = f"tf_audio_ext_ast_extract failed: {err}"
            raise torch_module().cuda.OutOfMemoryError(text) if "no memory" in text else RuntimeError(text)
        self.extracted += rc > 0
        self.passes_started += rc == 2
        return rc > 0

    @native_call
    def forward_ast_device(
        self,
        input_values: Any,
        *,
        transpose_tf: bool = True,
        return_backbone: bool = False,
        out_dtype: Any | None = None,
        stream: Any | None = None,
    ) -> Any:
        torch = torch_module()
        x = input_values.contiguous()
        if x.ndim != 3:
            raise ValueError(f"AST input must be 3D, got {tuple(x.shape)}")
        if x.dtype not in (torch.float16, torch.float32):
            x = x.float()
        in_is_f16 = 1 if x.dtype == torch.float16 else 0
        B = int(x.shape[0])
        H, W = (int(x.shape[2]), int(x.shape[1])) if transpose_tf else (int(x.shape[1]), int(x.shape[2]))
        target_dtype = x.dtype if out_dtype is None else out_dtype
        out_is_f16 = 1 if target_dtype == torch.float16 else 0
        alloc_dtype = torch.float16 if out_is_f16 else torch.float32
        if stream is None:
            raw_stream = int(torch._C._cuda_getCurrentRawStream(x.device.index or 0))
            out_main, out_pool = self._alloc_ast_out(
                torch, x.device, alloc_dtype, B, H, W, return_backbone
            )
        else:
            raw_stream = int(stream.cuda_stream)
            with torch.cuda.stream(stream):
                out_main, out_pool = self._alloc_ast_out(
                    torch, x.device, alloc_dtype, B, H, W, return_backbone
                )
        rc = self._lib.tf_audio_ext_ast_device(
            self._handle,
            x.data_ptr(),
            B,
            H,
            W,
            in_is_f16,
            1 if transpose_tf else 0,
            1 if return_backbone else 0,
            out_is_f16,
            out_main.data_ptr(),
            out_pool.data_ptr() if out_pool is not None else 0,
            raw_stream,
            self._ms_ref,
        )
        self.passes_used += rc == 1
        if rc < 0:
            err = decode_last_error(self._lib, "tf_audio_ext_last_error", "unknown")
            raise RuntimeError(f"tf_audio_ext_ast_device failed: {err}")
        self.last_ms = float(self._ms.value)
        return (out_main, out_pool) if return_backbone else out_main

    def _alloc_ast_out(
        self,
        torch: Any,
        device: Any,
        dtype: Any,
        B: int,
        H: int,
        W: int,
        return_backbone: bool,
    ) -> tuple[Any, Any]:
        if return_backbone:
            seq_len = ast_seq_len(self, H, W)
            return (
                torch.empty((B, seq_len, self._ast_d), device=device, dtype=dtype),
                torch.empty((B, self._ast_d), device=device, dtype=dtype),
            )
        return torch.empty((B, self._ast_nc), device=device, dtype=dtype), None


_patches = ModelPatches("audio_ext")


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Accelerate HF AST (Audio Spectrogram Transformer) models on CUDA."""
    from tinyfused_runtime import _audio_ext

    return _audio_ext.install(_dropin, _patches, BareCudaAudioExt, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore upstream AST loaders and models."""
    _patches.uninstall()
