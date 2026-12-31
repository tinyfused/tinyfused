# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for tinyfused Bare-CUDA Text Encoder & Reranker."""

from __future__ import annotations

import ctypes
import pathlib
import threading
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _label_lists, _text_lists, _token_labels
from tinyfused_runtime._embeddings import NATIVE, EmbeddingVariant
from tinyfused_runtime._long_texts import LongTexts
from tinyfused_runtime._wordpiece import WordPieceRows
from tinyfused_runtime.engines import text_enc as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods, load_bound_lib

from tinyfused_cuda import load_library
from tinyfused_cuda._native import NativeCalls, native_close
from tinyfused_cuda.tfw import default_cache_dir, validate_tfw

from .. import _dropin
from .._dropin import torch_module
from .._suite import require_capability

POOL_CLS = _shared.POOL_CLS
POOL_MEAN = _shared.POOL_MEAN
HEAD_RERANK = _shared.HEAD_RERANK
HEAD_TOKEN = _shared.HEAD_TOKEN

_COUNTED_TYPES = _shared.DEFAULT_COUNTED_TYPES
_BOUND_LIBS: set[ctypes.CDLL] = set()
_length_buckets = _shared.length_buckets
_modeling_outputs = _shared.modeling_outputs
_uniform_cu_pair = _shared.uniform_cu_pair
_uniform_cu = _shared.uniform_cu
_hf_config_mismatch = _shared.hf_config_mismatch
_raw_cuda_stream = _shared.raw_cuda_stream
_mask_codes = _shared.mask_codes
_HF_TARGETS = _shared.HF_TARGETS_CUDA


def _load_lib(lib_path: pathlib.Path | str | None = None) -> ctypes.CDLL:
    return load_bound_lib(
        load_library, _BOUND_LIBS, "text_enc", _shared.bind_text_enc_cuda_lib, lib_path
    )


@attach_methods(
    _shared.make_text_enc_cuda_methods(
        lambda: torch_module(),
        lambda: _COUNTED_TYPES,
        "tinyfused_cuda.packers.text_enc",
        default_cache_dir,
    ),
    context_manager=False,
)
class BareCudaTextEncoder(NativeCalls):
    """Unified zero-PyTorch Bare-CUDA Text Encoder & CrossEncoder Reranker."""

    _tokenizer_lock: threading.Lock
    _type_rules: dict[Any, int | None]
    _word_pieces: WordPieceRows | None = None
    _long_texts: LongTexts | None = None

    def __new__(cls, *args: Any, **kwargs: Any) -> BareCudaTextEncoder:
        obj: BareCudaTextEncoder = super().__new__(cls, *args, **kwargs)
        obj._tokenizer_lock = threading.Lock()
        obj._type_rules = {}
        return obj

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        use_cuda_graph: bool = True,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.use_cuda_graph = bool(use_cuda_graph)
        self._lib = _load_lib(lib_path)
        _shared.init_text_enc_meta(self, self.tfw_path, ignore_missing_tokenizer=True)
        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_te_create(None, None, str(self.tfw_path).encode())
        _shared.init_text_enc_info(self, cuda=True)

    @native_close
    def close(self) -> None:
        self._next_outputs = None
        if getattr(self, "_handle", None):
            self._lib.tf_te_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


__all__ = [
    "HEAD_RERANK",
    "HEAD_TOKEN",
    "POOL_CLS",
    "POOL_MEAN",
    "BareCudaTextEncoder",
]

_patches = _dropin.ModelPatches("text_enc")
_variants: tuple[EmbeddingVariant[BareCudaTextEncoder], ...] = (NATIVE,)


def _mask_sig(mask: Any) -> tuple[int, tuple[int, ...], tuple[int, ...], Any, int] | None:
    return _shared.mask_sig(mask, require_cuda=True)


def _hf_parse_mask(
    torch: Any, input_ids: Any, attention_mask: Any, native: Any | None = None
) -> tuple[str | None, Any | None, np.ndarray[Any, Any] | None]:
    return _shared.hf_parse_mask(
        torch, input_ids, attention_mask, native, sig_fn=_mask_sig, gpu_facts=True
    )


def _hf_setup(model_type: str, task: str, cache_dir: str | Path | None) -> Any:
    return _shared.make_hf_setup(
        dropin=_dropin,
        patches=_patches,
        encoder_cls=BareCudaTextEncoder,
        model_type=model_type,
        task=task,
        cache_dir=cache_dir,
        cuda=True,
        parse_mask_fn=_hf_parse_mask,
        config_mismatch_fn=lambda *a: _hf_config_mismatch(*a),
        require_cap=lambda name: require_capability(name),
        module_globals=globals(),
    )


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Route sentence embeddings, cross-encoders, and HF text encoders through this suite."""
    return _shared.install_text_enc(
        _patches,
        _dropin,
        BareCudaTextEncoder.from_pretrained,
        _variants,
        _HF_TARGETS,
        _hf_setup,
        extra_targets=(
            *_token_labels.targets(),
            *_text_lists.targets(),
            *_label_lists.targets(),
        ),
        cache_dir=cache_dir,
    )


def uninstall() -> None:
    """Restore the upstream text encoders."""
    _patches.uninstall()
