# SPDX-License-Identifier: MIT
"""Re-export canonical packer from ``tinyfused_runtime.packers.t5bart``."""

from __future__ import annotations

import pathlib

from tinyfused_runtime.packers import t5bart as _impl
from tinyfused_runtime.packers._shim import alias_packer

PACK_VERSION = _impl.PACK_VERSION


def pack_t5bart_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: pathlib.Path,
    force: bool = False,
) -> pathlib.Path:
    """Pack a HF T5 / mT5 / UMT5 / BART / mBART checkpoint for Metal (FP16, 64B/4KB aligned)."""
    return _impl.pack_t5bart_weights(
        model_id_or_dir,
        out_path,
        force=force,
        precision="fp16",
        align=64,
        page_size=4096,
    )


alias_packer(__name__, "t5bart", local=("PACK_VERSION", "pack_t5bart_weights"))
