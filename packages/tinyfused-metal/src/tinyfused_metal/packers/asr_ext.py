# SPDX-License-Identifier: MIT
"""Re-export canonical extended ASR packer from ``tinyfused_runtime.packers.asr_ext``."""

from __future__ import annotations

import hashlib
import pathlib

from tinyfused_runtime.packers import asr_ext as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = _impl.PACK_VERSION


def _cache_digest(model_dir: pathlib.Path) -> str:
    return hashlib.sha256(f"{PACK_VERSION}:{model_dir}".encode()).hexdigest()[:16]


def pack_hf_whisper_weights(
    source: str | pathlib.Path,
    tfw_path: str | pathlib.Path | None = None,
    *,
    cache_dir: str | pathlib.Path | None = None,
) -> pathlib.Path:
    """Pack a real Hugging Face Whisper checkpoint into ``.tfw`` + ``.tfw.json``."""
    return _impl.pack_hf_whisper_weights(
        source, tfw_path, cache_dir=cache_dir, _digest_fn=_cache_digest
    )


alias_packer(__name__, "asr_ext", local=("PACK_VERSION", "pack_hf_whisper_weights"))
