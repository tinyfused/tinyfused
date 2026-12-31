# SPDX-License-Identifier: MIT
"""Re-export canonical Wav2Vec2 packer from ``tinyfused_runtime.packers.wav2vec2``."""

from __future__ import annotations

import hashlib
import pathlib

from tinyfused_runtime.packers import wav2vec2 as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = "wav2vec2_tfw_v1"


def _cache_sig(sig_parts: list[str]) -> str:
    return hashlib.sha256((":".join(sig_parts) + ":" + PACK_VERSION).encode()).hexdigest()[:16]


def pack_wav2vec2_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: pathlib.Path,
    force: bool = False,
) -> pathlib.Path:
    """Pack a HF Wav2Vec2 / HuBERT / WavLM checkpoint into ``.tfw`` + ``.tfw.json``."""
    return _impl.pack_wav2vec2_weights(
        model_id_or_dir, out_path, force=force, strict_w6=False, _sig_fn=_cache_sig
    )


alias_packer(__name__, "wav2vec2", local=("PACK_VERSION", "pack_wav2vec2_weights"))
