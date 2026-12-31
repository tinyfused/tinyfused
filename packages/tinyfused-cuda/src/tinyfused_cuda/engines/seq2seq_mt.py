# SPDX-License-Identifier: MIT
"""Bare-CUDA token-level encoder-decoder translation."""

from __future__ import annotations

import ctypes as C
import os
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

from tinyfused_runtime import _translation
from tinyfused_runtime._checkpoint import pack_version
from tinyfused_runtime.engines import seq2seq_mt as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.seq2seq_mt import (
    BeamTranslation,
    Translation,
    TranslationTiming,
    _error,
)

from tinyfused_cuda._native import NativeCalls
from tinyfused_cuda.tfw import validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, cached_pack, snapshot_path
from .._suite import load_library

_LIBRARY = "libtf_seq2seq_mt_cuda.so"
_LIB_DIR = "TINYFUSED_CUDA_LIB_DIR"


@lru_cache(maxsize=1)
def _load_lib(directory: str | None) -> C.CDLL:
    lib = (
        load_library("seq2seq_mt", lib_path=Path(directory).resolve() / _LIBRARY)
        if directory
        else load_library("seq2seq_mt")
    )
    return _shared.bind_seq2seq_lib(lib)


@attach_methods(_shared.METHODS, destroy_fn="tf_seq2seq_mt_destroy")
class BareCudaSeq2SeqMT(NativeCalls):
    """Translate token IDs with a packed Marian or M2M100-family model."""

    def __init__(
        self, weights: str | Path, *, shader: str | Path | None = None
    ) -> None:
        self._handle = None
        self._config = validate_tfw(weights)
        self._lib = _load_lib(os.environ.get(_LIB_DIR))
        self._handle = self._lib.tf_seq2seq_mt_create(
            os.fsencode(weights),
            os.fsencode(shader) if shader is not None else None,
        )
        if not self._handle:
            raise _error(self._lib)


_patches = ModelPatches("seq2seq_mt")


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> BareCudaSeq2SeqMT:
    from ..packers.seq2seq_mt import PACK_VERSION, pack_seq2seq_mt_weights

    source = snapshot_path(ref, model, options)
    return BareCudaSeq2SeqMT(
        cached_pack(
            "seq2seq_mt",
            source,
            pack_seq2seq_mt_weights,
            variant=pack_version(source),
            version=PACK_VERSION,
        )
    )


def install() -> bool:
    """Accelerate greedy and beam-search Marian and M2M100 generation."""
    return _shared.install_seq2seq_mt(
        _patches, _dropin, lambda ref, model, options: _load_dropin(ref, model, options)
    )


def uninstall() -> None:
    """Restore upstream translation loaders and models."""
    _patches.uninstall()
