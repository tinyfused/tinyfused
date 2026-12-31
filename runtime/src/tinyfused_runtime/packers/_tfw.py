# SPDX-License-Identifier: MIT
"""Backend-agnostic loader for shared ``tfw`` helpers used by canonical packers."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import Any


def load_backend_module(submodule: str) -> ModuleType:
    """Import ``tinyfused_{cuda,metal}.<submodule>`` from whichever backend is active."""
    for pkg in ("tinyfused_cuda", "tinyfused_metal"):
        mod = sys.modules.get(f"{pkg}.{submodule}")
        if mod is not None:
            return mod
    for pkg in ("tinyfused_cuda", "tinyfused_metal"):
        if pkg in sys.modules:
            return importlib.import_module(f"{pkg}.{submodule}")
    for pkg in ("tinyfused_cuda", "tinyfused_metal"):
        try:
            return importlib.import_module(f"{pkg}.{submodule}")
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        f"tinyfused_cuda.{submodule} or tinyfused_metal.{submodule} is required"
    )


_TFW = load_backend_module("tfw")

TFW_PAGE_ALIGN = _TFW.TFW_PAGE_ALIGN
TFW_TENSOR_ALIGN = _TFW.TFW_TENSOR_ALIGN
TFW_VEC_ALIGN = _TFW.TFW_VEC_ALIGN
TORCH_STORAGE_DTYPES = _TFW.TORCH_STORAGE_DTYPES
TfwWriter = _TFW.TfwWriter
TorchStorage = _TFW.TorchStorage
TorchTensor = _TFW.TorchTensor
TorchZip = _TFW.TorchZip
_SafeUnpickler = _TFW._SafeUnpickler
align_up = _TFW.align_up
atomic_output = _TFW.atomic_output
atomic_tfw_output = _TFW.atomic_tfw_output
atomic_write_text = _TFW.atomic_write_text
cache_is_fresh = _TFW.cache_is_fresh
check_tfw_manifest = _TFW.check_tfw_manifest
checked_strided_view = _TFW.checked_strided_view
default_cache_dir = _TFW.default_cache_dir
load_torch_zip = _TFW.load_torch_zip
source_signature = _TFW.source_signature
tfw_sidecar_path = _TFW.tfw_sidecar_path
validate_tfw = _TFW.validate_tfw


def __getattr__(name: str) -> Any:
    return getattr(_TFW, name)
