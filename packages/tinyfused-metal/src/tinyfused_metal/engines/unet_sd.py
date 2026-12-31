# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper for Bare-Metal Stable Diffusion UNet (SD1.5/SDXL/ControlNet) & VAE."""

from __future__ import annotations

import ctypes
import pathlib

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.unet_sd import (
    UNET_SD_METHODS,
    bind_unet_sd_lib,
    check_unet_sd_create,
    init_unet_sd_meta,
)

from tinyfused_metal import load_library
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import validate_tfw

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "unet_sd", lambda lib: bind_unet_sd_lib(lib, cuda=False), lib_path
    )


@attach_methods(UNET_SD_METHODS, destroy_fn="tf_unet_sd_destroy", context_manager=False)
class BareMetalUnetSd(NativeCalls):
    """Unified Bare-Metal SD 1.5 / SDXL / ControlNet UNet & VAE Decoder engine."""

    def __init__(
        self, tfw_path: str | pathlib.Path, lib_path: str | pathlib.Path | None = None
    ) -> None:
        path = init_unet_sd_meta(self, tfw_path)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_unet_sd_create(
            self._lib, self._lib.tf_unet_sd_create(None, str(path).encode())
        )
