# SPDX-License-Identifier: MIT
"""Re-export canonical pyannote diarization packer from ``tinyfused_runtime.packers.pyannote_diar``."""

from __future__ import annotations

import os
import pathlib
from typing import Any

from tinyfused_runtime.packers import pyannote_diar as _impl

from ..tfw import source_signature

__doc__ = _impl.__doc__
PACK_VERSION = _impl.PACK_VERSION


def pack_pyannote_diar_weights(
    model: str | os.PathLike[str],
    out_tfw_path: str | os.PathLike[str],
    *,
    force: bool = False,
) -> pathlib.Path:
    """Pack a PyanNet or WeSpeaker ResNet34 checkpoint into one ``.tfw`` + sidecar."""
    out_tfw = pathlib.Path(out_tfw_path)
    ckpt = _impl.resolve_checkpoint(model)
    sig = source_signature(ckpt, version=PACK_VERSION)
    return _impl._pack_resolved(
        ckpt, out_tfw, model_id=str(model), sig=sig, force=force
    )


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_impl)))


if __name__ == "__main__":
    _impl.main()
