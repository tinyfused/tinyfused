# SPDX-License-Identifier: MIT
"""HTDemucs v4 stereo music source separation on CUDA."""

from __future__ import annotations

import ctypes as C
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from tinyfused_runtime import _htdemucs
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.htdemucs import (
    bind_htdemucs_lib,
    htdemucs_checkpoint_options,
    make_htdemucs_methods,
    validate_htdemucs_meta,
)

from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.packers.htdemucs import (
    MODEL_ID,
    PACK_VERSION,
    PACKER_FORMAT,
    SAMPLE_RATE,
    SOURCES,
    _config,
    pack_htdemucs_state,
    pack_htdemucs_weights,
)
from tinyfused_cuda.tfw import validate_tfw

from .. import _dropin
from .._suite import load_library


def _load(lib_path: str | Path | None) -> C.CDLL:
    lib = (
        load_library("htdemucs", lib_path=Path(lib_path))
        if lib_path is not None
        else load_library("htdemucs")
    )
    return bind_htdemucs_lib(lib, has_cufft_dc=True)


@attach_methods(
    make_htdemucs_methods(
        model_id=MODEL_ID,
        sample_rate=SAMPLE_RATE,
        pack_weights_fn=pack_htdemucs_weights,
        has_cufft_dc=True,
    ),
    destroy_fn="tf_htdemucs_destroy",
)
class BareCudaHTDemucs(NativeCalls):
    """Separate stereo 44.1 kHz PCM into drums, bass, other and vocals."""

    sources = SOURCES
    sample_rate = SAMPLE_RATE

    def __init__(
        self,
        tfw_path: str | Path,
        *,
        lib_path: str | Path | None = None,
        shader_path: str | Path | None = None,
        device_id: int = 0,
        interactive: bool = False,
    ) -> None:
        self._handle: int | None = None
        self.tfw_path = Path(tfw_path)
        meta = validate_tfw(self.tfw_path)
        self.config = validate_htdemucs_meta(meta, PACKER_FORMAT, SOURCES, _config)
        self.interactive = bool(interactive)
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_htdemucs_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            device_id,
        )
        if not self._handle:
            self._raise_native()

    def options_for(self, mix: Any) -> dict[str, bool]:
        """Options that make ``separate`` follow the stock model on the device of ``mix``.

        The engine always runs on the GPU, but the stock model may run on the
        CPU, whose inverse FFT has another rule than the one of some GPUs.
        """
        # Demucs pads the inverse transform by two frames on each side.
        frames = math.ceil(mix.shape[-1] / self.config["hop"]) + 4
        return {"cufft_dc": _stock_rule(frames, str(mix.device))}


_DROPIN = _dropin.ModelPatches("htdemucs")


def _unpacks_imaginary_dc(torch: Any, frames: int, device: str) -> bool:
    """Ask the inverse FFT of the stock model what it makes of an imaginary DC bin.

    For a DC value a+ib some cuFFT plans return a everywhere. Others return a-b
    on even and a+b on odd samples. cuFFT picks the plan by card, size and batch,
    so the question has the shape of one forward: four stems of two channels.
    """
    spectrum = torch.zeros(8, frames, 2049, dtype=torch.complex64, device=device)
    spectrum[..., 0] = 1 + 2j
    pairs = torch.fft.irfft(spectrum, norm="forward").unflatten(-1, (-1, 2))
    for answer, unpacks in (((1, 1), False), ((-1, 3), True)):
        if (pairs - torch.tensor(answer, device=device)).abs().max() < 1e-3:
            return unpacks
    raise ValueError("unknown treatment of an imaginary DC bin by the inverse FFT")


@lru_cache
def _stock_rule(frames: int, device: str) -> bool:
    return _unpacks_imaginary_dc(_dropin.torch_module(), frames, device)


def _load_htdemucs(model: Any) -> BareCudaHTDemucs:
    options = htdemucs_checkpoint_options(model)
    path = _dropin.cached_state_pack(
        "htdemucs",
        model.state_dict(),
        repr(sorted(options.items())),
        lambda state, output: pack_htdemucs_state(state, output, options),
        version=PACK_VERSION,
    )
    return BareCudaHTDemucs(path)


def install() -> bool:
    """Route HTDemucs inference through the native separator."""
    return _htdemucs.install(_DROPIN, _dropin, _load_htdemucs, "cuda")


def uninstall() -> None:
    """Restore Demucs' application entry point and attached model methods."""
    _DROPIN.uninstall()
