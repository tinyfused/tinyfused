# SPDX-License-Identifier: MIT
"""Re-export canonical ACE-Step packer from ``tinyfused_runtime.packers.acestep``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tinyfused_runtime.packers import acestep as _impl

from ..tfw import source_signature

__doc__ = _impl.__doc__
PACK_VERSION = _impl.PACK_VERSION


def _source_sig(
    config_path: Path, checkpoint: Path, extra: list[Path], config: dict[str, Any]
) -> str:
    return source_signature(
        config_path,
        checkpoint,
        *extra,
        version=f"{PACK_VERSION}:" + json.dumps(config, sort_keys=True),
    )


def pack_acestep_weights(
    model_id_or_dir: str | Path = _impl.MODEL_ID,
    tfw_path: str | Path | None = None,
    *,
    revision: str | None = None,
    decoder_safetensors: str | Path | None = None,
    decoder_config: list[dict[str, int]] | None = None,
    include_music_dcae: bool | None = None,
) -> Path:
    """Pack v1 DiT for pre-encoded speaker, text and lyric conditioning."""
    return _impl.pack_acestep_weights(
        model_id_or_dir,
        tfw_path,
        revision=revision,
        decoder_safetensors=decoder_safetensors,
        decoder_config=decoder_config,
        include_music_dcae=include_music_dcae,
        _sig_fn=_source_sig,
    )


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))
