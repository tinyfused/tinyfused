# SPDX-License-Identifier: MIT
"""Re-export canonical extended audio packer from ``tinyfused_runtime.packers.audio_ext``."""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any

from tinyfused_runtime.packers import audio_ext as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = _impl.PACK_VERSION


def _cache_sig(sig_parts: list[str]) -> str:
    return hashlib.sha256((":".join(sig_parts) + ":" + PACK_VERSION).encode()).hexdigest()[:16]


def pack_ast_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    return _impl.pack_ast_from_module(model, config, tfw_path, include_max_pos=False)


def pack_musicgen_from_module(
    model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path
) -> pathlib.Path:
    return _impl.pack_musicgen_from_module(model, config, tfw_path, include_max_pos=False)


def pack_hf_ast_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: str | pathlib.Path,
    force: bool = False,
) -> pathlib.Path:
    """Pack a real HF ASTModel / ASTForAudioClassification checkpoint into ``.tfw``."""
    return _impl.pack_hf_ast_weights(
        model_id_or_dir, out_path, force=force, _sig_fn=_cache_sig
    )


alias_packer(
    __name__,
    "audio_ext",
    local=(
        "PACK_VERSION",
        "pack_ast_from_module",
        "pack_musicgen_from_module",
        "pack_hf_ast_weights",
    ),
)
