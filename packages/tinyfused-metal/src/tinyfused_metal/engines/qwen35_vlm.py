# SPDX-License-Identifier: MIT
"""Bare-Metal Qwen3.5 hybrid OCR VLM engine (OvisOCR3, surya-ocr-2.5, MiniCPM-OCR-1.0)."""

from __future__ import annotations

import ctypes
import os
import pathlib
import threading
from typing import Any

from tinyfused_runtime.engines import qwen35_vlm as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.qwen35_vlm import (
    ENGINE,
    FMT_NAMES,
    LOGITS_MODES,
    MAX_EOS,
    WEIGHT_MODES,
    VisionBatch,
    image_rows,
    linear_positions,
    mrope_positions,
    qwen_vision_batch,
    siglip_bucket_ids,
    siglip_vision_batch,
)

from tinyfused_metal import _dropin, load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.packers.qwen35_vlm import FORMAT, pack_qwen35_vlm_weights
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

DYLIB = "libtf_qwen35_vlm_metal.dylib"
_LIB: list[ctypes.CDLL | None] = [None]
_LIB_LOCK = threading.Lock()


def _configure(lib: ctypes.CDLL) -> None:
    _shared.configure_q35_lib(lib, create_char_args=4, has_audit=False)


def _load_lib(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    return _shared.load_q35_lib(
        lib_path,
        dylib=DYLIB,
        env_var="TINYFUSED_METAL_LIB_DIR",
        pkg_file=__file__,
        loader=ctypes.CDLL,
        load_library=load_library,
        configure=_configure,
        cache=_LIB,
        lock=_LIB_LOCK,
    )


@attach_methods(
    {
        "_error": _shared.q35_error,
        "_check": _shared.q35_check,
        "close": _shared.q35_close,
        "__del__": _shared.q35_del,
        "info": _shared.q35_info,
        "set_commit": _shared.q35_set_commit,
        "encode_vision": _shared.q35_encode_vision,
        "_prompt": _shared.q35_prompt,
        "prefill": _shared.q35_prefill,
        "decode_step": _shared.q35_decode_step,
        "generate": _shared.q35_generate,
        "generate_qwen": _shared.q35_generate_qwen,
        "generate_minicpm": _shared.q35_generate_minicpm,
    }
)
class BareMetalQwen35VLM(NativeCalls):
    """One native engine instance (not thread-safe across calls; calls are serialized)."""

    def __init__(
        self,
        tfw_path: str | os.PathLike[str],
        *,
        weight_mode: str = "auto",
        max_ctx: int = 4096,
        layers_per_commit: int = 0,
        steps_per_commit: int = 8,
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Validate ``tfw_path`` and create the native engine."""
        self._handle: int | None = None
        if weight_mode not in WEIGHT_MODES:
            raise ValueError(f"weight_mode must be one of {sorted(WEIGHT_MODES)}")
        self.tfw_path = pathlib.Path(tfw_path)
        self.meta: dict[str, Any] = validate_tfw(self.tfw_path)
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{self.tfw_path} is not a {FORMAT} pack")
        self.config: dict[str, Any] = dict(self.meta["config"])
        self._lib = _load_lib(lib_path)
        common = shader_path("tf_metal_common.metal", ENGINE)
        q35 = shader_path("tf_qwen35_vlm.metal", ENGINE)
        dec = shader_path("tf_transformer_dec.metal", ENGINE)
        handle = self._lib.tf_q35_create(
            str(common).encode("utf-8"),
            str(q35).encode("utf-8"),
            str(dec).encode("utf-8"),
            str(self.tfw_path).encode("utf-8"),
            WEIGHT_MODES[weight_mode],
            int(max_ctx),
        )
        if not handle:
            raise RuntimeError(f"tf_q35_create failed: {self._error()}")
        self._handle = handle
        self.set_commit(layers_per_commit, steps_per_commit)

    from_pretrained = _shared.make_q35_from_pretrained(
        pack_qwen35_vlm_weights, default_cache_dir
    )


_patches = _dropin.ModelPatches(ENGINE)


def install() -> bool:
    """Keep Transformers generation and replace eligible FP32 recurrent updates."""
    from tinyfused_runtime import _qwen35_delta as route

    from . import _qwen35_delta as kernel

    return route.install(_dropin, _patches, kernel)


def uninstall() -> None:
    """Restore the upstream recurrent function."""
    _patches.uninstall()


__all__ = [
    "BareMetalQwen35VLM",
    "DYLIB",
    "ENGINE",
    "FMT_NAMES",
    "LOGITS_MODES",
    "MAX_EOS",
    "WEIGHT_MODES",
    "VisionBatch",
    "image_rows",
    "install",
    "linear_positions",
    "mrope_positions",
    "qwen_vision_batch",
    "siglip_bucket_ids",
    "siglip_vision_batch",
    "uninstall",
]
