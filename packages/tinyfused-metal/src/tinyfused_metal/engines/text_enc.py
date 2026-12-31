# SPDX-License-Identifier: MIT
"""Zero-PyTorch Python wrapper & drop-in runner for tinyfused bare-Metal Text Encoder & Reranker."""

from __future__ import annotations

import ctypes
import pathlib
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime import _label_lists, _text_lists, _token_labels
from tinyfused_runtime._embeddings import NATIVE, EmbeddingVariant
from tinyfused_runtime._long_texts import LongTexts
from tinyfused_runtime._wordpiece import WordPieceRows
from tinyfused_runtime.engines import text_enc as _shared
from tinyfused_runtime.engines._ctypes_wrapper import attach_methods

from tinyfused_metal import load_library, shader_path
from tinyfused_metal._native import NativeCalls
from tinyfused_metal.tfw import default_cache_dir, validate_tfw

from .. import _dropin

POOL_CLS = _shared.POOL_CLS
POOL_MEAN = _shared.POOL_MEAN
HEAD_RERANK = _shared.HEAD_RERANK
HEAD_TOKEN = _shared.HEAD_TOKEN

_ForwardStats = _shared.MetalForwardStats
_length_buckets = _shared.length_buckets
_modeling_outputs = _shared.modeling_outputs
_uniform_cu = _shared.uniform_cu
_hf_config_mismatch = _shared.hf_config_mismatch
_mask_sig = _shared.mask_sig
_HF_TARGETS = _shared.HF_TARGETS_METAL


def _load_lib(lib_path: pathlib.Path | None = None) -> ctypes.CDLL:
    return _shared.bind_text_enc_metal_lib(
        load_library("text_enc", lib_path=lib_path), _ForwardStats
    )


@attach_methods(
    _shared.make_text_enc_metal_methods("tinyfused_metal.packers.text_enc", default_cache_dir),
    destroy_fn="tf_te_destroy",
)
class BareMetalTextEncoder(NativeCalls):
    """Unified zero-PyTorch bare-Metal Apple Silicon Text Encoder & CrossEncoder Reranker."""

    _word_pieces: WordPieceRows | None = None
    _long_texts: LongTexts | None = None

    def __init__(
        self,
        tfw_path: str | pathlib.Path,
        layers_per_commit: int = 0,
        lib_path: str | pathlib.Path | None = None,
    ) -> None:
        self.tfw_path = pathlib.Path(tfw_path)
        self.layers_per_commit = int(layers_per_commit)
        self._lib = _load_lib(pathlib.Path(lib_path) if lib_path else None)
        _shared.init_text_enc_meta(self, self.tfw_path, ignore_missing_tokenizer=False)
        common_msl = str(shader_path("tf_metal_common.metal", "text_enc")).encode()
        te_msl = str(shader_path("tf_text_enc.metal", "text_enc")).encode()
        validate_tfw(self.tfw_path)
        self._handle = self._lib.tf_te_create(common_msl, te_msl, str(self.tfw_path).encode())
        _shared.init_text_enc_info(self, cuda=False)


_patches = _dropin.ModelPatches("text_enc")
_variants: tuple[EmbeddingVariant[BareMetalTextEncoder], ...] = (NATIVE,)


def _hf_parse_mask(
    torch: Any, input_ids: Any, attention_mask: Any, native: Any | None = None
) -> tuple[str | None, Any | None, np.ndarray[Any, Any] | None]:
    return _shared.hf_parse_mask(
        torch, input_ids, attention_mask, native, sig_fn=_mask_sig, gpu_facts=False
    )


def _hf_setup(model_type: str, task: str, cache_dir: str | Path | None) -> Any:
    return _shared.make_hf_setup(
        dropin=_dropin,
        patches=_patches,
        encoder_cls=BareMetalTextEncoder,
        model_type=model_type,
        task=task,
        cache_dir=cache_dir,
        cuda=False,
        parse_mask_fn=_hf_parse_mask,
        config_mismatch_fn=lambda *a: _hf_config_mismatch(*a),
        module_globals=globals(),
    )


def install(*, cache_dir: str | Path | None = None) -> bool:
    """Route sentence embeddings, cross-encoders, and HF text encoders through this suite."""
    return _shared.install_text_enc(
        _patches,
        _dropin,
        BareMetalTextEncoder.from_pretrained,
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
