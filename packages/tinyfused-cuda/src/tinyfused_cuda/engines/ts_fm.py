# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper and drop-in hook for Bare-CUDA Time-Series Foundation Engine."""

from __future__ import annotations

import ctypes
import pathlib
from functools import partial
from typing import Any

from tinyfused_runtime import _ts_fm
from tinyfused_runtime._checkpoint import pack_version
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.ts_fm import (
    TS_FM_METHODS,
    bind_ts_fm_lib,
    check_ts_fm_create,
    init_ts_fm_meta,
)

from tinyfused_cuda import _dropin, load_library
from tinyfused_cuda._dropin import ModelPatches, cached_pack, snapshot_path
from tinyfused_cuda._native import NativeCalls, native_call
from tinyfused_cuda.tfw import validate_tfw

_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "ts_fm", lambda lib: bind_ts_fm_lib(lib, cuda=True), lib_path
    )


@attach_methods(TS_FM_METHODS, destroy_fn="tf_ts_fm_destroy", context_manager=False)
class BareCudaTsFm(NativeCalls):
    """Unified Bare-CUDA TimesFM 2.5 / Kronos / TTM-R2 / PatchTST-FM engine."""

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_ts_fm_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_ts_fm_create(
            self._lib, self._lib.tf_ts_fm_create(None, str(path).encode())
        )

    @native_call
    def ttm_threads(self, series: int) -> int:
        """Return the threads per series of a TTM-R2 call with ``series`` (batch x channels), 0 if it runs as a graph."""
        return int(self._lib.tf_ts_fm_ttm_threads(self._handle, series))

    @native_call
    def ttm_turns(self, series: int) -> tuple[int, int]:
        """Return how many series of a TTM-R2 call go to blocks of four series and how many to blocks of two."""
        four, two = ctypes.c_int(), ctypes.c_int()
        self._lib.tf_ts_fm_ttm_turns(
            self._handle, series, ctypes.byref(four), ctypes.byref(two)
        )
        return four.value, two.value

    @native_call
    def forward_ttm_r2_device(
        self,
        past_ptr: int,
        mask_ptr: int,
        b_sz: int,
        l_in: int,
        channels: int,
        *,
        in_is_f16: bool,
        pred_ptr: int,
        loc_ptr: int = 0,
        scale_ptr: int = 0,
        enc_ptr: int = 0,
        dec_ptr: int = 0,
        out_is_f16: bool = False,
        stream_ptr: int = 0,
    ) -> None:
        """Zero-copy GPU TTM-R2 forecast on caller's CUDA stream."""
        rc = self._lib.tf_ts_fm_ttm_r2_forward_device(
            self._handle,
            past_ptr,
            mask_ptr or None,
            b_sz,
            l_in,
            channels,
            1 if in_is_f16 else 0,
            pred_ptr,
            loc_ptr or None,
            scale_ptr or None,
            enc_ptr or None,
            dec_ptr or None,
            1 if out_is_f16 else 0,
            stream_ptr or None,
            None,
        )
        if rc != 0:
            err = self._lib.tf_ts_fm_last_error()
            raise RuntimeError(
                f"tf_ts_fm_ttm_r2_forward_device failed: {err.decode() if err else rc}"
            )


_patches = ModelPatches("ts_fm")


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> BareCudaTsFm:
    from ..packers.ts_fm import PACK_VERSION, pack_hf_ttm_r2

    source = snapshot_path(ref, model, options)
    pv = pack_version(source)

    def _do_pack(_src: pathlib.Path, staged: pathlib.Path) -> pathlib.Path:
        return pack_hf_ttm_r2(model, staged)

    return BareCudaTsFm(
        cached_pack("ts_fm", source, _do_pack, variant=pv, version=PACK_VERSION)
    )


def install() -> bool:
    """Accelerate Granite TinyTimeMixer (TTM-R2) models on CUDA."""
    setup = partial(_ts_fm.setup, _dropin, _load_dropin)
    return _patches.install(
        (
            "tsfm_public.models.tinytimemixer",
            "TinyTimeMixerForPrediction",
            "from_pretrained",
            _patches.loader(setup, matches=_ts_fm.matches_model),
        ),
    )


def uninstall() -> None:
    """Restore upstream TTM loaders and release native handles."""
    _patches.uninstall()
