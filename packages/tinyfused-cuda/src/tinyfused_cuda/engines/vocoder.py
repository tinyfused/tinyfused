# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper and drop-in hook for Bare-CUDA Neural Vocoders (Vocos + BigVGAN)."""

from __future__ import annotations

import ctypes
import pathlib
from functools import partial
from typing import Any

from tinyfused_runtime import _vocoder
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.vocoder import (
    VOCODER_METHODS,
    bind_vocoder_lib,
    check_vocoder_create,
    init_vocoder_meta,
)

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._dropin import ModelPatches, cached_pack, snapshot_path
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import validate_tfw

_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "vocoder", lambda lib: bind_vocoder_lib(lib, cuda=True), lib_path
    )


@attach_methods(VOCODER_METHODS, destroy_fn="tf_vocoder_destroy", context_manager=False)
class BareCudaVocoder(NativeCalls):
    """Unified Bare-CUDA Vocos & BigVGAN vocoder engine."""

    device_type = "cuda"
    dtypes = ("torch.float32", "torch.float16")

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_vocoder_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_vocoder_create(
            self._lib, self._lib.tf_vocoder_create(None, str(path).encode())
        )

    @native_call
    def decode_device(
        self,
        mel_ptr: int,
        b_sz: int,
        t_len: int,
        *,
        in_is_ncl: bool,
        in_is_f16: bool,
        out_ptr: int,
        out_is_f16: bool,
        stream_ptr: int = 0,
    ) -> int:
        """Zero-copy GPU Vocos decode on caller's CUDA stream."""
        out_len = ctypes.c_int(0)
        rc = self._lib.tf_vocoder_forward_device(
            self._handle,
            ctypes.c_void_p(mel_ptr),
            int(b_sz),
            int(t_len),
            1 if in_is_ncl else 0,
            1 if in_is_f16 else 0,
            ctypes.c_void_p(out_ptr),
            1 if out_is_f16 else 0,
            ctypes.byref(out_len),
            ctypes.c_void_p(stream_ptr),
            None,
        )
        if rc != 0:
            err = self._lib.tf_vocoder_last_error()
            raise RuntimeError(
                f"tf_vocoder_forward_device failed: {err.decode() if err else rc}"
            )
        return int(out_len.value)

    def has_room(self, b_sz: int, t_len: int) -> bool:
        """The engine says it itself, with an error."""
        del b_sz, t_len
        return True

    def decode_tensors(self, torch: Any, features: Any, out: Any) -> None:
        """Decode features ``[B, C, T]`` into samples, both contiguous tensors of one dtype on the GPU."""
        is_f16 = features.dtype == torch.float16
        self.decode_device(
            int(features.data_ptr()),
            int(features.shape[0]),
            int(features.shape[2]),
            in_is_ncl=True,
            in_is_f16=is_f16,
            out_ptr=int(out.data_ptr()),
            out_is_f16=is_f16,
            stream_ptr=int(torch.cuda.current_stream(features.device).cuda_stream),
        )


_patches = ModelPatches("vocoder")


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> BareCudaVocoder:
    from ..packers.vocoder import PACK_VERSION, pack_hf_vocos

    source = snapshot_path(ref, model, options)

    def _do_pack(_src: pathlib.Path, staged: pathlib.Path) -> pathlib.Path:
        return pack_hf_vocos(model, staged)

    variant = _vocoder.pack_variant(source, model)
    return BareCudaVocoder(
        cached_pack("vocoder", source, _do_pack, variant=variant, version=PACK_VERSION)
    )


def install() -> bool:
    """Accelerate ``vocos.Vocos`` neural vocoder models on CUDA."""
    setup = partial(_vocoder.setup, _dropin, _load_dropin)
    return _patches.install(
        (
            "vocos",
            "Vocos",
            "from_pretrained",
            _patches.loader(setup, matches=_vocoder.matches_model),
        ),
    )


def uninstall() -> None:
    """Restore upstream ``vocos.Vocos`` loaders and release native handles."""
    _patches.uninstall()
