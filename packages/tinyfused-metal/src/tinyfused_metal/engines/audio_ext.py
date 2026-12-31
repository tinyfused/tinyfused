# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal Extended Audio Engine (ECAPA-TDNN, AST, MusicGen)."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

import numpy as np
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, decode_last_error, load_bound_lib
from tinyfused_runtime.engines.audio_ext import (
    ast_seq_len,
    bind_audio_ext_lib,
    check_audio_ext_create,
    init_audio_ext_meta,
    make_audio_ext_methods,
)

from tinyfused_metal import _dropin, load_library
from tinyfused_metal._dropin import ModelPatches, torch_module
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "audio_ext", lambda lib: bind_audio_ext_lib(lib, cuda=False), lib_path
    )


@attach_methods(
    make_audio_ext_methods("tinyfused_metal.packers.audio_ext", default_cache_dir),
    destroy_fn="tf_audio_ext_destroy",
    context_manager=False,
)
class BareMetalAudioExt(NativeCalls):
    """Unified Bare-Metal ECAPA-TDNN / AST / MusicGen engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_audio_ext_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_audio_ext_create(
            self._lib, self._lib.tf_audio_ext_create(None, str(path).encode())
        )

    @native_call
    def forward_ast_device(
        self,
        input_values: Any,
        *,
        transpose_tf: bool = True,
        return_backbone: bool = False,
        out_dtype: Any | None = None,
    ) -> Any:
        torch = torch_module()
        if input_values.ndim != 3:
            raise ValueError(f"AST input must be 3D, got {tuple(input_values.shape)}")
        in_is_f16 = 1 if input_values.dtype == torch.float16 else 0
        np_in_dt = np.float16 if in_is_f16 else np.float32
        x_np = np.ascontiguousarray(
            input_values.detach()
            .cpu()
            .to(dtype=torch.float16 if in_is_f16 else torch.float32)
            .numpy(),
            dtype=np_in_dt,
        )
        B = int(x_np.shape[0])
        H, W = (int(x_np.shape[2]), int(x_np.shape[1])) if transpose_tf else (int(x_np.shape[1]), int(x_np.shape[2]))
        target_dtype = input_values.dtype if out_dtype is None else out_dtype
        out_is_f16 = 1 if target_dtype == torch.float16 else 0
        np_out_dt = np.float16 if out_is_f16 else np.float32
        out_t_dt = torch.float16 if out_is_f16 else torch.float32
        if return_backbone:
            seq_len = ast_seq_len(self, H, W)
            out_main_np = np.empty((B, seq_len, self._ast_d), dtype=np_out_dt)
            out_pool_np: np.ndarray | None = np.empty((B, self._ast_d), dtype=np_out_dt)
        else:
            out_main_np = np.empty((B, self._ast_nc), dtype=np_out_dt)
            out_pool_np = None
        rc = self._lib.tf_audio_ext_ast_ex(
            self._handle,
            x_np.ctypes.data,
            B,
            H,
            W,
            in_is_f16,
            1 if transpose_tf else 0,
            1 if return_backbone else 0,
            out_is_f16,
            out_main_np.ctypes.data,
            out_pool_np.ctypes.data if out_pool_np is not None else 0,
            self._ms_ref,
        )
        if rc != 0:
            err = decode_last_error(self._lib, "tf_audio_ext_last_error", "unknown")
            raise RuntimeError(f"tf_audio_ext_ast_ex failed: {err}")
        self.last_ms = float(self._ms.value)
        dev = input_values.device
        if return_backbone and out_pool_np is not None:
            return (
                torch.as_tensor(out_main_np, dtype=out_t_dt, device=dev),
                torch.as_tensor(out_pool_np, dtype=out_t_dt, device=dev),
            )
        return torch.as_tensor(out_main_np, dtype=out_t_dt, device=dev)


_patches = ModelPatches("audio_ext")


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Accelerate HF AST (Audio Spectrogram Transformer) models on Metal."""
    from tinyfused_runtime import _audio_ext

    return _audio_ext.install(_dropin, _patches, BareMetalAudioExt, cache_dir=cache_dir)


def uninstall() -> None:
    """Restore original HF AST loaders."""
    _patches.uninstall()
