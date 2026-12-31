# SPDX-License-Identifier: MIT
"""Re-export canonical Kokoro packer from ``tinyfused_runtime.packers.kokoro``."""

from __future__ import annotations

import pathlib
import sys as _sys

import numpy as np  # type: ignore[import-not-found]
from tinyfused_runtime.packers import kokoro as _impl
from tinyfused_runtime.packers._shim import alias_packer

from . import _kokoro_sdk

PACK_VERSION = "kokoro_v3"


def pack_kokoro_weights(
    model_dir: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    force: bool = False,
    sdk: bool = False,
) -> pathlib.Path:
    """Pack kokoro-v1_0.pth + config.json -> out_path (.tfw) + out_path.json."""
    return _impl.pack_kokoro_weights(
        model_dir,
        out_path,
        force=force,
        sdk=sdk,
        pack_version=getattr(_sys.modules.get(__name__), "PACK_VERSION", PACK_VERSION),
        dec_dtype=np.float16,
        conv_stream_fn=None,
        include_conv_post_f16=True,
        sdk_mod=_kokoro_sdk,
        metal_sig=False,
    )


def main() -> None:
    _impl.main(
        pack_fn=getattr(
            _sys.modules.get(__name__), "pack_kokoro_weights", pack_kokoro_weights
        )
    )


alias_packer(__name__, "kokoro", local=("PACK_VERSION", "pack_kokoro_weights", "main"))
