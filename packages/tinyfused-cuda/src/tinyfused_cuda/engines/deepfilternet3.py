# SPDX-License-Identifier: MIT OR Apache-2.0
"""Bare CUDA DeepFilterNet3 for 48 kHz mono float32 PCM."""

from __future__ import annotations

import ctypes as C
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tinyfused_runtime import _deepfilter
from tinyfused_runtime.engines import deepfilternet3 as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from .. import _dropin
from .._dropin import ModelPatches, cached_state_pack
from .._native import NativeCalls
from .._suite import cdll
from ..packers.deepfilternet3 import PACK_VERSION, pack_deepfilternet3_weights
from ..tfw import validate_tfw


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_deepfilternet3_lib(
        "libtf_deepfilternet3_cuda.so", __file__, cdll, lib_path
    )


@attach_methods(
    {
        "_error": _shared.df3_error,
        "enhance": _shared.df3_enhance,
        "close": _shared.df3_close,
    }
)
class BareCudaDeepFilterNet3(NativeCalls):
    """Enhance a whole clip, with fresh normalization and recurrent state on each call."""

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        shader_path: str | Path | None = None,
        lib_path: str | Path | None = None,
        device_id: int = 0,
    ) -> None:
        self._handle = None
        self.tfw_path = Path(tfw_path)
        self.manifest = validate_tfw(self.tfw_path)
        self.sample_rate = 48000
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_deepfilternet3_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            device_id,
        )
        if not self._handle:
            raise RuntimeError(self._error())

    from_checkpoint = _shared.make_deepfilternet3_from_checkpoint(
        pack_deepfilternet3_weights
    )


DeepFilterNet3 = BareCudaDeepFilterNet3

_DROPIN = ModelPatches("deepfilternet3")


def _load_deepfilter(model: Any, config: Path) -> BareCudaDeepFilterNet3:
    return _shared.load_deepfilter_dropin(
        model,
        config,
        cached_state_pack=cached_state_pack,
        pack_fn=pack_deepfilternet3_weights,
        version=PACK_VERSION,
        engine_cls=BareCudaDeepFilterNet3,
        use_cuda_device=True,
    )


def install() -> bool:
    """Accelerate the original DeepFilterNet3 SDK calls."""
    return _deepfilter.install(_DROPIN, _dropin, _load_deepfilter, "cuda")


def uninstall() -> None:
    """Restore the upstream DeepFilterNet enhancement API."""
    _DROPIN.uninstall()
