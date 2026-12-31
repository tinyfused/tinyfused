# SPDX-License-Identifier: MIT
"""Native VoxCPM2 synthesis from token IDs, text, or precomputed prompt patches."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from pathlib import Path

from tinyfused_runtime.engines import voxcpm2 as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.voxcpm2 import _MODEL, Tokenizer, VoxCPMState

from tinyfused_cuda import _dropin
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.voxcpm2 import (
    FORMAT,
    PRECISIONS,
    pack_voxcpm2_weights,
    resolve_model_dir,
)
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .._suite import cdll

_LIBRARY_NAME = "libtf_voxcpm2_cuda.so"
_LIBRARY_ENV = "TINYFUSED_CUDA_LIB_DIR"


def _load_library(path: str | Path | None) -> ctypes.CDLL:
    return _shared.load_voxcpm2_lib(
        path,
        lib_name=_LIBRARY_NAME,
        lib_env=_LIBRARY_ENV,
        pkg_file=__file__,
        loader=cdll,
    )


@attach_methods(_shared.METHODS, destroy_fn="tf_voxcpm2_destroy")
class VoxCPM2(NativeCalls):
    """Stateful autoregressive model and causal AudioVAE decoder."""

    _resolve_model_dir = staticmethod(resolve_model_dir)

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        max_context: int | None = None,
        interactive: bool = False,
        device: int = 0,
        tokenizer: Tokenizer | None = None,
        tokenizer_source: str | Path = _MODEL,
    ) -> None:
        self._handle: int | None = None
        tfw = Path(tfw_path).resolve()
        manifest = validate_tfw(tfw)
        _shared.init_voxcpm2_meta(
            self,
            manifest,
            packer_format=FORMAT,
            precisions=PRECISIONS,
            max_context=max_context,
            device=device,
            tokenizer=tokenizer,
            tokenizer_source=tokenizer_source,
        )
        self._lib = _load_library(lib_path)
        self._handle = self._lib.tf_voxcpm2_create(
            os.fsencode(shader_path) if shader_path is not None else None,
            os.fsencode(tfw),
            self.max_context,
            interactive,
            device,
        )
        if not self._handle:
            self._check(-1)

    from_checkpoint = _shared.make_voxcpm2_from_checkpoint(
        pack_voxcpm2_weights, default_cache_dir
    )


VoxCPM2CUDA = VoxCPM2
_patches = _dropin.ModelPatches("voxcpm2", runs_engine=False)
_COMPARED = ("NVIDIA GeForce RTX 3090", "Tesla T4")


def _refusal() -> str | None:
    from tinyfused_runtime._cuda_kernel import capable_card

    cuda = sys.modules["torch"].cuda
    if not cuda.is_available():
        return "the AudioVAE needs a CUDA GPU"
    if not capable_card("voxcpm2", cuda, 0, *_COMPARED):
        return "the AudioVAE needs a GPU with compute capability 7.5 or later"
    return None


def install() -> bool:
    """Enable eligible offline AudioVAE operations in VoxCPM2."""
    from tinyfused_runtime import _vox_audio

    from . import _vox_kernels as kernels

    backend = _vox_audio.Backend(
        device="cuda:0",
        refusal=_refusal,
        served=kernels.served,
        snake=kernels.snake,
        depth=kernels.depth,
        transpose=kernels.transpose,
    )
    return _vox_audio.install(_dropin, _patches, backend)


def uninstall() -> None:
    """Restore the SDK's original decoder and layer methods."""
    _patches.uninstall()
