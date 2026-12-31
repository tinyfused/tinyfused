# SPDX-License-Identifier: MIT
"""Fail-closed 1-line drop-in accelerator for `piper-tts` using tinyfused bare-Metal Apple Silicon engine."""

from __future__ import annotations

import ctypes
import pathlib
import time
from typing import Any, Optional, Union

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, decode_last_error
from tinyfused_runtime.engines.piper import (
    make_piper_voice_loader,
    bind_piper_lib,
    dp_noise as _dp_noise,
    piper_synthesize_metal,
    refuse_multi_speaker as _refuse_multi_speaker,
)

from tinyfused_metal import _piper_hook, load_library, shader_path
from tinyfused_metal._dropin import engine_uninstall, legacy_install
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import validate_tfw

_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_piper_lib(load_library("piper"), include_cuda_queries=False)
    return _LIB


@attach_methods(
    {"synthesize_ids": piper_synthesize_metal},
    destroy_fn="tf_pp_destroy",
    handle_attr="handle",
    lib_attr="lib",
    context_manager=False,
)
class _BareMetalPiperHandle(NativeCalls):
    _handle_attr = "handle"

    def __init__(self, tfw_path: pathlib.Path) -> None:
        _refuse_multi_speaker(pathlib.Path(tfw_path))
        self.lib = _get_lib()
        self.tfw_path = tfw_path
        t0 = time.perf_counter()
        validate_tfw(tfw_path)
        self.handle = self.lib.tf_pp_create(
            str(shader_path("tf_metal_common.metal", "piper")).encode(),
            str(shader_path("tf_metal_conv1d.metal", "piper")).encode(),
            str(shader_path("tf_piper.metal", "piper")).encode(),
            str(tfw_path).encode(),
        )
        if not self.handle:
            err = decode_last_error(self.lib, "tf_pp_last_error", "unknown")
            raise RuntimeError(f"tf_pp_create failed: {err}")
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        self.sample_rate = int(self.lib.tf_pp_sample_rate(self.handle))
        self.hop_length = int(self.lib.tf_pp_hop_length(self.handle))


load_bare_metal = make_piper_voice_loader(_piper_hook, _BareMetalPiperHandle)


@legacy_install("piper")
def install(
    *,
    profile: str = "interactive",
    lpc: Optional[int] = None,
    lazy_ort: bool = False,
    cache_dir: Optional[Union[str, pathlib.Path]] = None,
    seed: Optional[int] = None,
) -> bool | None:
    """Install bare-Metal acceleration into `piper_tts.PiperVoice.load` (idempotent)."""
    return _piper_hook.install(
        lambda *args, **kwargs: load_bare_metal(*args, **kwargs),
        profile=profile, lpc=lpc, lazy_ort=lazy_ort, cache_dir=cache_dir, seed=seed,
    )


@engine_uninstall("piper")
def uninstall() -> None:
    """Restore PiperVoice.load in place; idempotent."""
    _piper_hook.uninstall()
