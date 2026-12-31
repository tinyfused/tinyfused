# SPDX-License-Identifier: MIT
"""Bare-CUDA accelerator and fail-closed drop-in for Piper TTS (VITS HiFi-GAN).

Links ONLY against libtf_piper_cuda.so (libcuda, libcudart, libnvrtc, libcublasLt).
`install()` makes `PiperVoice.load(...)` return a voice whose `phoneme_ids_to_audio`
runs `BareCudaPiperHandle` (zero ONNX Runtime at inference time with `lazy_ort=True`);
the hook itself is the shared `_piper_hook` module.
"""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import time
from typing import Any, Optional, Union

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, decode_last_error
from tinyfused_runtime.engines.piper import (
    make_piper_voice_loader,
    bind_piper_lib,
    dp_noise as _dp_noise,
    piper_synthesize_cuda,
    refuse_multi_speaker as _refuse_multi_speaker,
)

from tinyfused_cuda import _piper_hook, load_library, shader_path
from tinyfused_cuda._dropin import engine_uninstall, legacy_install
from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.piper import pack_piper_weights
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = bind_piper_lib(load_library("piper"), include_cuda_queries=True)
    return _LIB


@attach_methods(
    {"synthesize_ids": piper_synthesize_cuda},
    destroy_fn="tf_pp_destroy",
    handle_attr="handle",
    lib_attr="lib",
    context_manager=False,
)
class BareCudaPiperHandle(NativeCalls):
    """100% ONNX-Runtime-free Bare-CUDA Piper VITS HiFi-GAN handle."""

    _handle_attr = "handle"

    def __init__(self, tfw_path: str | pathlib.Path) -> None:
        _refuse_multi_speaker(pathlib.Path(tfw_path))
        self.lib = _get_lib()
        self.tfw_path = pathlib.Path(tfw_path)
        common_cuh = shader_path("tf_cuda_common.cuh", "piper")
        conv1d_cuh = shader_path("tf_cuda_conv1d.cuh", "piper")
        piper_cuh = shader_path("tf_piper_cuda.cuh", "piper")

        t0 = time.perf_counter()
        validate_tfw(self.tfw_path)
        self.handle = self.lib.tf_pp_create(
            str(common_cuh).encode(),
            str(conv1d_cuh).encode(),
            str(piper_cuh).encode(),
            str(self.tfw_path).encode(),
        )
        if not self.handle:
            err = decode_last_error(self.lib, "tf_pp_last_error", "unknown")
            raise RuntimeError(f"tf_pp_create failed: {err}")
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        self.device_name = self.lib.tf_pp_device_name(self.handle).decode()
        self.cubin_path = self.lib.tf_pp_cubin_path(self.handle).decode()
        self.sample_rate = int(self.lib.tf_pp_sample_rate(self.handle))
        self.hop_length = int(self.lib.tf_pp_hop_length(self.handle))


def load_bare_cuda(
    onnx_path: Union[str, pathlib.Path],
    config_path: Optional[Union[str, pathlib.Path]] = None,
    tfw_path: Optional[Union[str, pathlib.Path]] = None,
) -> BareCudaPiperHandle:
    """Pack ONNX -> .tfw (if needed) and return a zero-ORT BareCudaPiperHandle."""
    mp = pathlib.Path(onnx_path)
    cp = pathlib.Path(config_path) if config_path else pathlib.Path(f"{onnx_path}.json")
    if tfw_path is None:
        st = mp.stat()
        h = hashlib.sha256(f"{mp.resolve()}:{st.st_size}".encode()).hexdigest()[:10]
        tfw_path = default_cache_dir("piper") / f"{mp.stem}_{h}.tfw"
    else:
        tfw_path = pathlib.Path(tfw_path)
    pack_piper_weights(mp, tfw_path, cp)
    return BareCudaPiperHandle(tfw_path)


load_bare_cuda_voice = make_piper_voice_loader(_piper_hook, BareCudaPiperHandle)


@legacy_install("piper")
def install(
    *,
    profile: str = "interactive",
    lpc: Optional[int] = None,
    lazy_ort: bool = False,
    cache_dir: Optional[Union[str, pathlib.Path]] = None,
    seed: Optional[int] = None,
) -> bool | None:
    """Install bare-CUDA acceleration into `piper.PiperVoice.load` (idempotent)."""
    return _piper_hook.install(
        lambda *args, **kwargs: load_bare_cuda_voice(*args, **kwargs),
        profile=profile, lpc=lpc, lazy_ort=lazy_ort, cache_dir=cache_dir, seed=seed,
    )


@engine_uninstall("piper")
def uninstall() -> None:
    """Restore PiperVoice.load in place; idempotent."""
    _piper_hook.uninstall()
