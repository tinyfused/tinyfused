# SPDX-License-Identifier: MIT
"""Stateful Silero VAD v5 inference on CUDA."""

from __future__ import annotations

import ctypes as C
import operator
import os
import tempfile
from pathlib import Path
from typing import Any

from tinyfused_runtime import _silero
from tinyfused_runtime.engines import silero_vad as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from tinyfused_cuda import _dropin
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.silero_vad import (
    PACKER_FORMAT,
    SAMPLE_RATES,
    pack_silero_vad_weights,
)
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .._suite import cdll


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_silero_lib(
        lib_path, lib_name="libtf_silero_vad_cuda.so", pkg_file=__file__, loader=cdll
    )


@attach_methods(_shared.CUDA_METHODS, destroy_fn="tf_silero_vad_destroy")
class BareCudaSileroVad(NativeCalls):
    """Own one GPU audio stream, including its context and LSTM state."""

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device_id: int = 0,
        use_cuda_graph: bool = True,
    ) -> None:
        self._handle: int | None = None
        self.tfw_path = Path(tfw_path)
        meta = validate_tfw(self.tfw_path)
        if meta.get("format") != PACKER_FORMAT:
            raise ValueError("Expected Silero VAD weights")
        self.use_cuda_graph = use_cuda_graph
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_silero_vad_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            operator.index(device_id),
        )
        if not self._handle:
            self._raise_native()
        self.sample_rates = tuple(
            rate for rate in SAMPLE_RATES if str(rate) in meta["models"]
        )

    from_pretrained = _shared.make_silero_vad_from_pretrained(
        pack_silero_vad_weights, default_cache_dir
    )


_hook = _silero.SileroHook(_dropin, seconds=3600)


def _open_clip(model: Any) -> _silero.Clip:
    with tempfile.TemporaryDirectory() as work:
        return BareCudaSileroVad.from_pretrained(
            model, tfw_path=Path(work) / "clip.tfw"
        )


@_dropin.legacy_install("silero_vad")
def install() -> bool | None:
    return _hook.install(_open_clip)


@_dropin.engine_uninstall("silero_vad")
def uninstall() -> None:
    _hook.uninstall()
