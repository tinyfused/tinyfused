# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in hook for Bare-Metal T5 / mT5 / UMT5 / BART / mBART."""

from __future__ import annotations

import ctypes
import pathlib
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib
from tinyfused_runtime.engines.t5bart import (
    T5BART_TARGET_CLASSES as _TARGET_CLASSES,
    bind_t5bart_lib,
    check_t5bart_create,
    init_t5bart_meta,
    install_t5bart,
    load_t5bart_dropin,
    make_t5bart_methods,
)

from tinyfused_metal import load_library
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

from .. import _dropin
from .._dropin import ModelPatches, cached_pack, snapshot_path

# The handles themselves: the id of a freed handle can come back on a new one.
_BOUND_LIBS: set[ctypes.CDLL] = set()


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "t5bart", lambda lib: bind_t5bart_lib(lib, cuda=False), lib_path
    )


@attach_methods(
    make_t5bart_methods(
        cuda=False,
        packer_module="tinyfused_metal.packers.t5bart",
        default_cache_dir_fn=default_cache_dir,
    ),
    destroy_fn="tf_t5bart_destroy",
    context_manager=False,
)
class BareMetalT5Bart(NativeCalls):
    """Unified Bare-Metal T5 / mT5 / UMT5 / BART / mBART engine."""

    has_typed_device_api = True
    _always_masked_encode = True
    fixed_tokens = True  # generate() has the start, end and padding token of the packed model

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        path = init_t5bart_meta(self, tfw_path, default_arch="t5", allow_fp32=False)
        self._lib = _load_lib(lib_path)
        validate_tfw(path)
        self._handle = check_t5bart_create(
            self._lib, self._lib.tf_t5bart_create(None, str(path).encode())
        )


_patches = ModelPatches("t5bart")


def _load_dropin(ref: Any, model: Any, options: dict[str, Any]) -> BareMetalT5Bart:
    return load_t5bart_dropin(
        BareMetalT5Bart,
        "tinyfused_metal.packers.t5bart",
        cached_pack,
        snapshot_path,
        ref,
        model,
        options,
        allow_fp32=False,
    )


def install() -> bool:
    """Accelerate Hugging Face T5 / Flan-T5 / mT5 / UMT5 / BART / mBART models on Metal."""
    return install_t5bart(
        _patches,
        _dropin,
        lambda ref, model, options: _load_dropin(ref, model, options),
        _TARGET_CLASSES,
    )


def uninstall() -> None:
    """Restore upstream T5 / BART loaders and models."""
    _patches.uninstall()
