# SPDX-License-Identifier: MIT
"""ACE-Step diffusion over frame-major latents and pre-encoded conditioning."""

from __future__ import annotations

import ctypes as C
import operator
import os
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

from tinyfused_runtime._vision import PackedModel
from tinyfused_runtime.engines import acestep as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.acestep import (
    MODEL_ID,
    PACKER_FORMAT,
    pack_acestep_weights,
)
from tinyfused_metal.tfw import validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, checkpoint_pack_path
from . import _ace15_vae

_LIBRARY = "libtf_acestep_metal.dylib"
_LIB_DIR_ENV = "TINYFUSED_METAL_LIB_DIR"
_MAX_TOKENS = _shared._MAX_TOKENS
_MAX_STEPS = _shared._MAX_STEPS


def _load(lib_path: str | Path | None) -> C.CDLL:
    return _shared.load_acestep_lib(_LIBRARY, _LIB_DIR_ENV, __file__, C.CDLL, lib_path)


@attach_methods(
    {
        "_raise_native": _shared.acestep_raise_native,
        "close": _shared.acestep_close,
        "denoise_step": _shared.acestep_denoise_step,
        "generate": _shared.acestep_generate,
    }
)
class BareMetalAceStep(NativeCalls):
    """Own a native ACE-Step DiT and its optional stereo decoder."""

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
        if meta.get("format") != PACKER_FORMAT or meta.get("license") != "MIT":
            raise ValueError("Expected an MIT tinyfused ACE-Step weight format")
        self.interactive = interactive
        self._lib = _load(lib_path)
        self._handle = self._lib.tf_acestep_create(
            os.fsencode(self.tfw_path),
            os.fsencode(shader_path) if shader_path is not None else None,
            operator.index(device_id),
        )
        if not self._handle:
            self._raise_native()
        _shared.init_acestep_meta(self, meta)

    from_pretrained = _shared.make_acestep_from_pretrained(
        pack_acestep_weights, MODEL_ID
    )


_DROPIN = ModelPatches("acestep")
_ACCELERATE_DIT: ContextVar[bool] = ContextVar("acestep_dit", default=True)
_LOADED: WeakKeyDictionary[Any, PackedModel] = WeakKeyDictionary()
_CHANGED = _shared._CHANGED


def _load_ace_step(pipeline: Any, checkpoint_dir: Any) -> BareMetalAceStep:
    source = Path(pipeline.get_checkpoint_path(checkpoint_dir, MODEL_ID))
    return BareMetalAceStep.from_pretrained(
        source,
        tfw_path=checkpoint_pack_path("acestep", source),
        include_music_dcae=False,
    )


_ace_setup, _ace_checkpoint, _ace_call = _shared.make_acestep_hooks(
    sys.modules[__name__], _dropin, _load_ace_step
)


def install() -> bool:
    """Accelerate v1 velocity predictions, or the VAE decode of version 1.5."""
    return _DROPIN.install(
        (
            "acestep.pipeline_ace_step",
            "ACEStepPipeline",
            "load_checkpoint",
            _ace_checkpoint,
        ),
        ("acestep.pipeline_ace_step", "ACEStepPipeline", "__call__", _ace_call),
        *_ace15_vae.targets(_DROPIN),
        required=True,
    )


def uninstall() -> None:
    """Restore ACE-Step pipeline methods and DiT decoders."""
    _DROPIN.uninstall()
    _LOADED.clear()
