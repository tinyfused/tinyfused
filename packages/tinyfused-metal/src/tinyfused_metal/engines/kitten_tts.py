# SPDX-License-Identifier: MIT
"""Bare-Metal synthesis for packed Apache-2.0 KittenML checkpoints."""

from __future__ import annotations

import ctypes
import os
import pathlib

from tinyfused_runtime import _kitten
from tinyfused_runtime.engines import kitten_tts as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.kitten_tts import Frontend, _error

from tinyfused_metal import _dropin
from tinyfused_metal._native import NativeCalls, native_call
from tinyfused_metal.packers.kitten_tts import (
    FORMAT,
    MAX_TOKENS,
    SAMPLE_RATE,
    STYLE_WIDTH,
    VOCAB_SIZE,
    pack_kitten_tts_weights,
    resolve_g2p_dir,
)
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

_LIBRARY_NAME = "libtf_kitten_tts_metal.dylib"
_LIBRARY_ENV = "TINYFUSED_METAL_LIB_DIR"


def _load_library(path: str | pathlib.Path | None) -> ctypes.CDLL:
    return _shared.load_kitten_lib(
        path,
        lib_name=_LIBRARY_NAME,
        lib_env=_LIBRARY_ENV,
        pkg_file=__file__,
        loader=ctypes.CDLL,
        has_max_command_ms=True,
    )


@attach_methods(_shared.METHODS, destroy_fn="tf_kitten_tts_destroy")
class KittenTTS(NativeCalls):
    """One packed KittenML language and its length-indexed voice styles."""

    sample_rate = SAMPLE_RATE
    _resolve_g2p_dir = staticmethod(resolve_g2p_dir)

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        *,
        lib_path: str | pathlib.Path | None = None,
        device: int = 0,
        frontend: Frontend | None = None,
        g2p_dir: str | pathlib.Path | None = None,
    ) -> None:
        self._handle: int | None = None
        self._tfw = pathlib.Path(tfw_path).resolve()
        meta = validate_tfw(self._tfw)
        _shared.init_kitten_meta(
            self,
            meta,
            packer_format=FORMAT,
            sample_rate=SAMPLE_RATE,
            vocab_size=VOCAB_SIZE,
            style_width=STYLE_WIDTH,
            max_tokens=MAX_TOKENS,
            device=device,
            frontend=frontend,
            g2p_dir=g2p_dir,
        )
        self._lib = _load_library(lib_path)
        self._handle = self._lib.tf_kitten_tts_create(os.fsencode(self._tfw), device)
        if not self._handle:
            raise _error(self._lib)

    from_checkpoint = _shared.make_kitten_from_checkpoint(
        pack_kitten_tts_weights, default_cache_dir
    )

    @native_call
    def max_command_ms(self) -> float:
        """Return the longest Metal command buffer in the previous synthesis."""
        return float(self._lib.tf_kitten_tts_max_command_ms(self._handle))


KittenTTSMetal = KittenTTS
_DROPIN = _dropin.ModelPatches("kitten_tts")


def install() -> bool:
    """Run the decoder of KittenML Pico EN torch synthesis in the native engine."""
    return _kitten.install(_DROPIN, _dropin, KittenTTS.from_checkpoint, "mps")


def uninstall() -> None:
    """Restore KittenML's acoustic runtime and detach loaded checkpoints."""
    _DROPIN.uninstall()
