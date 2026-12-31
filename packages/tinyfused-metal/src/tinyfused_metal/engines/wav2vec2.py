# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal Wav2Vec2 / HuBERT / WavLM engine."""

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

from tinyfused_metal import _dropin, load_library
from tinyfused_metal._dropin import ModelPatches, torch_module
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "wav2vec2", lambda lib: bind_wav2vec2_lib(lib, cuda=False), lib_path
    )


@attach_methods(
    {
        "from_pretrained": make_wav2vec2_from_pretrained(
            "tinyfused_metal.packers.wav2vec2", default_cache_dir
        ),
    },
    destroy_fn="tf_wav2vec2_destroy",
    context_manager=False,
)
class BareMetalWav2Vec2(NativeCalls):
    """Unified Bare-Metal Wav2Vec2 / HuBERT / WavLM encoder & CTC engine."""

    supports_full_input = True  # see tinyfused_runtime._wave_input
    full_input: Any = None

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        use_cuda_graph: bool = True,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_wav2vec2_meta(self, tfw_path, use_cuda_graph)
        self.supports_extract_features = True
        self.supports_valid_lengths = False
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_wav2vec2_create(
            self._lib, self._lib.tf_wav2vec2_create(None, str(path).encode())
        )

    @native_call
    def forward(
        self,
        input_values: np.ndarray,
        return_hidden: bool = False,
        use_cuda_graph: bool | None = None,
    ) -> np.ndarray:
        arr, B, L_in, _T, out = prepare_wav2vec2_forward(self, input_values, return_hidden)
        out_t, ms = ctypes.c_int(0), ctypes.c_double(0.0)
        rc = self._lib.tf_wav2vec2_forward_f32(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            B,
            L_in,
            int(return_hidden),
            int(self.use_cuda_graph if use_cuda_graph is None else use_cuda_graph),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(out_t),
            ctypes.byref(ms),
        )
        check_wav2vec2_rc(self._lib, rc, "tf_wav2vec2_forward_f32")
        self.last_ms = ms.value
        return out

    @native_call
    def output_length(self, L_in: int) -> int:
        return int(self._lib.tf_wav2vec2_output_length(self._handle, int(L_in)))

    @native_call
    def forward_device(
        self,
        input_values: Any,
        return_hidden: bool = False,
        return_extract_features: bool = False,
        valid_lengths: Any | None = None,
        use_cuda_graph: bool | None = None,
        stream: Any | None = None,
        out_dtype: Any | None = None,
        full: Any | None = None,
    ) -> Any:
        del stream, use_cuda_graph
        if valid_lengths is not None:
            raise ValueError(
                "Metal Wav2Vec2 does not support variable-length valid_lengths"
            )
        torch = torch_module()
        x = input_values.detach().resolve_neg()
        x = (
            x
            if x.dtype in (torch.float16, torch.float32)
            else x.to(torch.float32)
        ).contiguous()
        x = x[None] if x.ndim == 1 else x
        found = (
            self._in_place(torch, x, full, return_hidden, return_extract_features)
            if x.device.type == "mps"
            else None
        )
        if found is None:
            out = self.forward(x.float().cpu().numpy(), return_hidden=return_hidden)
            found = [
                out,
                *([self._features(*out.shape[:2])] if return_extract_features else []),
            ]
            found = [torch.from_numpy(a).to(x.dtype).to(x.device) for a in found]
        dtype = input_values.dtype if out_dtype is None else out_dtype
        if dtype in (torch.float16, torch.float32) and dtype != x.dtype:
            found = [t.to(dtype) for t in found]
        return tuple(found) if return_extract_features else found[0]

    @native_call
    def _in_place(
        self, torch: Any, x: Any, full: Any, return_hidden: bool, features: bool
    ) -> list[Any] | None:
        batch, samples = x.shape
        frames = self.output_length(samples)
        if frames <= 0:
            raise ValueError(f"Audio length {samples} too short")
        if full is not None and (
            full.shape != x.shape
            or full.dtype != torch.float32
            or not full.is_contiguous()
        ):
            full = None
        width = (
            self.vocab_size
            if (self.has_lm_head and not return_hidden)
            else self.hidden_dim
        )
        widths = [width, *([self._conv_dim] if features else [])]
        out = [
            torch.empty((batch, frames, w), dtype=x.dtype, device=x.device)
            for w in widths
        ]
        torch.mps.synchronize()
        places = [
            (t.untyped_storage().data_ptr(), t.storage_offset() * t.element_size())
            for t in (x, *out)
        ]
        ms = ctypes.c_double(0.0)
        rc = self._lib.tf_wav2vec2_forward_buffers(
            self._handle,
            *places[0],
            None if full is None else full.data_ptr(),
            *places[1],
            *(places[2] if features else (None, 0)),
            int(x.dtype == torch.float16),
            batch,
            samples,
            int(return_hidden),
            ctypes.byref(ms),
        )
        if rc == 1:
            return None
        if rc != 0:
            err = self._lib.tf_wav2vec2_last_error()
            raise RuntimeError(
                err.decode() if err else "tf_wav2vec2_forward_buffers failed"
            )
        self.last_ms = ms.value
        return out

    @native_call
    def _features(self, batch: int, frames: int) -> np.ndarray:
        out = np.empty((batch, frames, self._conv_dim), dtype=np.float16)
        if (
            self._lib.tf_wav2vec2_features_f16(self._handle, out.ctypes.data, out.size)
            != 0
        ):
            err = self._lib.tf_wav2vec2_last_error()
            raise RuntimeError(
                err.decode() if err else "tf_wav2vec2_features_f16 failed"
            )
        return out


_patches = ModelPatches("wav2vec2")


def install(*, cache_dir: str | pathlib.Path | None = None) -> bool:
    """Accelerate HF Wav2Vec2 / HuBERT / WavLM models & CTC heads on Metal."""
    from tinyfused_runtime import _wav2vec2

    return _wav2vec2.install(
        _dropin, _patches, BareMetalWav2Vec2, cache_dir=cache_dir, target="mps"
    )


def uninstall() -> None:
    """Restore upstream Wav2Vec2 / HuBERT / WavLM loaders and models."""
    _patches.uninstall()
