# SPDX-License-Identifier: MIT
"""Native Surya SegFormer page and text-line heatmaps."""

from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
from typing import Any

from tinyfused_runtime.engines._ctypes_wrapper import attach_methods
from tinyfused_runtime.engines.surya_ocr import (
    _ATTENTION,
    _COL,
    _DEPTHWISE,
    _EPILOGUE,
    _HEATMAP,
    _LINEAR,
    _NORM,
    _POINTER,
    _REC_ADD,
    _REC_ATTENTION,
    _REC_CAST,
    _REC_CAST_BIAS,
    _REC_EMBED,
    _REC_GEGLU,
    _REC_GEMM,
    _REC_HALF_ADD,
    _REC_LAST,
    _REC_LAYER_NORM,
    _REC_PARTITION,
    _REC_PATCH,
    _REC_PATCH_MERGE,
    _REC_RESTORE,
    _REC_RMS,
    _REC_SCATTER,
    _REC_SPLIT_KV,
    _REC_SPLIT_Q,
    _REC_SWIN_ATTN,
    _RESIZE_JOIN,
    _ROWS,
    _ArenaTooLarge,
    _BatchDecoder,
    _Op,
    _Plan,
    _RecIo,
    _RecOp,
    _RecPlan,
    _RecStorage,
    bind_surya_ocr_lib,
    bind_surya_rec_lib,
    make_surya_ocr_methods,
    make_surya_rec_methods,
    recognition_tables,
    recognition_weights,
)

from .. import _dropin, load_library, shader_path
from .._native import NativeCalls
from ..packers.surya_ocr import (
    FORMAT,
    PACK_VERSION,
    RECOGNITION_FORMAT,
    pack_surya_detection_weights,
    pack_surya_recognition_weights,
    packed_shape,
    recognition_configuration,
    recognition_tensors,
)
from ..tfw import TFW_PAGE_ALIGN, validate_tfw

_CUDA = __package__ == "tinyfused_cuda.engines"
_LIB_ENV, _LIB_NAME, _REC_CORE_SHADER = (
    ("TINYFUSED_CUDA_LIB_DIR", "libtf_surya_ocr_cuda.so", "tf_transformer_dec_cuda.cuh")
    if _CUDA
    else ("TINYFUSED_METAL_LIB_DIR", "libtf_surya_ocr_metal.dylib", "tf_metal_common.metal")
)


def _library(lib_path: Path | None) -> C.CDLL:
    if lib_path is None:
        env = os.environ.get(_LIB_ENV)
        directory = Path(env) if env else Path(__file__).resolve().parents[1] / "_libs"
        lib_path = directory / _LIB_NAME
    return bind_surya_ocr_lib(load_library("surya_ocr", lib_path=lib_path))


def _recognition_library(lib_path: Path | None) -> C.CDLL:
    return bind_surya_rec_lib(_library(lib_path))


def _recognition_tables(manifest: dict[str, Any], file_bytes: int) -> tuple[dict[str, Any], dict[str, Any]]:
    return recognition_tables(
        manifest, file_bytes, recognition_format=RECOGNITION_FORMAT, page_align=TFW_PAGE_ALIGN
    )


def _recognition_weights(manifest: dict[str, Any], file_bytes: int) -> tuple[dict[str, Any], dict[str, Any]]:
    return recognition_weights(
        manifest,
        file_bytes,
        recognition_format=RECOGNITION_FORMAT,
        page_align=TFW_PAGE_ALIGN,
        recognition_configuration=recognition_configuration,
        recognition_tensors=recognition_tensors,
        packed_shape=packed_shape,
    )


@attach_methods(make_surya_ocr_methods(pack_surya_detection_weights), context_manager=False)
class _SuryaOCR(NativeCalls):
    """Run one packed SegFormer detector. Inputs and returned probability maps are CHW."""

    def __init__(self, tfw_path: str | os.PathLike[str], *, lib_path: Path | None = None) -> None:
        self._handle: int | None = None
        self._manifest = validate_tfw(tfw_path)
        if self._manifest.get("format") != FORMAT:
            raise ValueError("Expected a packed Surya SegFormer checkpoint")
        self.labels = dict(self._manifest["config"]["labels"])
        self._lib = _library(lib_path)
        self._plan: Any = None
        self._shape: Any = None
        self._handle = self._lib.tf_surya_ocr_create(str(tfw_path).encode())
        self._check(bool(self._handle), "create")


@attach_methods(
    make_surya_rec_methods(pack_surya_recognition_weights, is_cuda_fn=lambda: _CUDA),
    context_manager=False,
)
class _SuryaRecognizer(NativeCalls):
    """Run a local Surya rec2 checkpoint with an explicit learned-query context."""

    def __init__(
        self,
        tfw_path: str | os.PathLike[str],
        *,
        max_sequence: int = 256,
        lib_path: Path | None = None,
        use_graph: bool = True,
        query_residual_from_cross: bool = False,
        flat_cross_queries: bool = False,
    ) -> None:
        self._handle: int | None = None
        if _CUDA and flat_cross_queries:
            raise ValueError("Flat cross-attention queries require Metal")
        if type(max_sequence) is not int or not 1 <= max_sequence <= 4096:
            raise ValueError("Invalid Surya KV capacity")
        manifest = validate_tfw(tfw_path)
        self.config, self._weights = _recognition_weights(manifest, Path(tfw_path).stat().st_size)
        self.capacity = max_sequence
        c = self.config
        c["learned"]["residual_from_cross"] = query_residual_from_cross
        c["decoder"]["flat_cross_queries"] = flat_cross_queries
        self.context_shape = (c["queries"], c["learned"]["width"])
        storage = _RecStorage()
        final = c["stages"][-1]
        learned = storage.caches(c["learned"], final["width"] * final["height"], c["queries"])
        self._decoder = storage.caches(c["decoder"], c["queries"], max_sequence)
        self._base = storage.end
        line, step, prefill = (self._plan() for _ in range(3))
        self._line = line.line(c, learned)
        self._step = step.text(c, max_sequence, self._decoder, 1, False)
        self._prefill = prefill.text(c, max_sequence, self._decoder, max_sequence, True)
        self._prefill_rows = max_sequence
        self._arena = max(p.capacity for p in (line, step, prefill))
        self._zero = max(p.zero for p in (line, step, prefill))
        self._batch_base = line.capacity
        self._batch: _BatchDecoder | None = None
        self._lib = _recognition_library(lib_path)
        shader = shader_path(_REC_CORE_SHADER, "surya_ocr")
        self._handle = self._lib.tf_surya_rec_create(
            os.fsencode(tfw_path),
            os.fsencode(shader),
            self._arena,
            self._zero,
            max_sequence,
            c["decoder"]["vocab"],
            bool(use_graph),
        )
        self._check(bool(self._handle), "create")

    def _plan(self) -> _RecPlan:
        return _RecPlan(self._base, self._weights)


if _CUDA:

    class BareCudaSuryaOCR(_SuryaOCR):
        """Bare-CUDA Surya detector."""

    class BareCudaSuryaRecognizer(_SuryaRecognizer):
        """Bare-CUDA Surya recognizer."""
else:

    class BareMetalSuryaOCR(_SuryaOCR):
        """Bare-Metal Surya detector."""

    class BareMetalSuryaRecognizer(_SuryaRecognizer):
        """Bare-Metal Surya recognizer."""


_patches = _dropin.ModelPatches("surya_ocr")


def install() -> bool:
    """Accelerate REC2 line recognition inside Surya's predictor."""
    from tinyfused_runtime import _surya

    if not _CUDA and not hasattr(_surya, "_mps_reads_flat_queries"):
        return False
    recognizer = BareCudaSuryaRecognizer if _CUDA else BareMetalSuryaRecognizer
    return _surya.install(
        _dropin, _patches, recognizer, pack_surya_recognition_weights, version=PACK_VERSION
    )


def uninstall() -> None:
    """Restore predictor constructors and active recognition routes."""
    _patches.uninstall()
