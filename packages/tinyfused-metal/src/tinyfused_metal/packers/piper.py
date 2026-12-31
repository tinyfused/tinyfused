# SPDX-License-Identifier: MIT
"""Re-export canonical Piper TTS packer from ``tinyfused_runtime.packers.piper``."""

from __future__ import annotations

import pathlib
import sys as _sys

from tinyfused_runtime.packers import piper as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = "piper_tfw_v3"


def pack_piper_weights(
    onnx_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    config_path: str | pathlib.Path | None = None,
    force: bool = False,
) -> pathlib.Path:
    """Pack a Piper VITS ``.onnx`` voice into ``.tfw`` + ``.tfw.json``."""
    return _impl.pack_piper_weights(
        onnx_path,
        out_path,
        config_path=config_path,
        force=force,
        fp32_generator=False,
        pack_version=getattr(_sys.modules.get(__name__), "PACK_VERSION", PACK_VERSION),
    )


def main() -> None:
    _impl.main(
        pack_fn=getattr(
            _sys.modules.get(__name__), "pack_piper_weights", pack_piper_weights
        )
    )


alias_packer(__name__, "piper", local=("PACK_VERSION", "pack_piper_weights", "main"))
