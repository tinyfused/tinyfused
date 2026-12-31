# SPDX-License-Identifier: MIT
"""HTDemucs v4 stereo music source separation on Metal."""

from __future__ import annotations

import ctypes as C
import os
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

from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.htdemucs import (
    MODEL_ID,
    PACK_VERSION,
    PACKER_FORMAT,
    SAMPLE_RATE,
    SOURCES,
    _config,
    pack_htdemucs_state,
    pack_htdemucs_weights,
)
from tinyfused_metal.tfw import validate_tfw

from .. import _dropin


def _load(lib_path: str | Path | None) -> C.CDLL:
    if lib_path is None:
        lib_path = (
            Path(__file__).resolve().parents[1] / "_libs" / "libtf_htdemucs_metal.dylib"
        )
    return bind_htdemucs_lib(C.CDLL(os.fspath(lib_path)), has_cufft_dc=False)


@attach_methods(
    make_htdemucs_methods(
        model_id=MODEL_ID,
        sample_rate=SAMPLE_RATE,
        pack_weights_fn=pack_htdemucs_weights,
        has_cufft_dc=False,
    ),
    destroy_fn="tf_htdemucs_destroy",
)
class BareMetalHTDemucs(NativeCalls):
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


_DROPIN = _dropin.ModelPatches("htdemucs")


def _load_htdemucs(model: Any) -> BareMetalHTDemucs:
    options = htdemucs_checkpoint_options(model)
    path = _dropin.cached_state_pack(
        "htdemucs",
        model.state_dict(),
        repr(sorted(options.items())),
        lambda state, output: pack_htdemucs_state(state, output, options),
        version=PACK_VERSION,
    )
    return BareMetalHTDemucs(path)


def install() -> bool:
    """Route HTDemucs inference through the native separator."""
    return _htdemucs.install(_DROPIN, _dropin, _load_htdemucs, "mps")


def uninstall() -> None:
    """Restore Demucs' application entry point and attached model methods."""
    _DROPIN.uninstall()
