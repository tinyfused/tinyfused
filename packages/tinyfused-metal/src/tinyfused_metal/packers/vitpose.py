# SPDX-License-Identifier: MIT
"""Re-export canonical ViTPose packer from ``tinyfused_runtime.packers.vitpose``."""

from __future__ import annotations

import os
from pathlib import Path

from tinyfused_runtime.packers import vitpose as _impl
from tinyfused_runtime.packers._shim import alias_packer


def pack_vitpose_vit(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    dataset: int = 0,
) -> Path:
    """Pack a simple-decoder ViTPose for Metal with fp16 patch weights."""
    return _impl.pack_vitpose_vit(
        source, output, dataset=dataset, patch_w_f32=False
    )


alias_packer(__name__, "vitpose", local=("pack_vitpose_vit",))
