# SPDX-License-Identifier: MIT
"""Pack VGGT depth, point and camera weights for the native GPU engines."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tinyfused_runtime._vggt_layout import (
    DEFAULT_CONFIG,
    SYNTHETIC_CONFIG,
    synthetic_state_dict,
)
from tinyfused_runtime._vggt_pack import (
    MODEL_ALLOWLIST,
    MODEL_ID,
    PACK_VERSION,
    PACKER_FORMAT,
    VERSION,
    VggtPacker,
)

from . import _tfw as tfw

__all__ = [
    "DEFAULT_CONFIG",
    "MODEL_ALLOWLIST",
    "MODEL_ID",
    "PACKER_FORMAT",
    "PACK_VERSION",
    "SYNTHETIC_CONFIG",
    "VERSION",
    "main",
    "pack_synthetic_vggt_weights",
    "pack_vggt_weights",
    "synthetic_state_dict",
]

_packer = VggtPacker(tfw)


def pack_vggt_weights(
    source: str | Path = MODEL_ID,
    tfw_path: str | Path | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    force: bool = False,
) -> Path:
    """Pack a local checkpoint or the allowlisted Hub model for VGGT."""
    return _packer.pack_vggt_weights(source, tfw_path, config=config, force=force)


def pack_synthetic_vggt_weights(
    tfw_path: str | Path,
    *,
    seed: int = 0,
    config: Mapping[str, Any] | None = None,
) -> Path:
    """Write deterministic miniature weights for testing."""
    return _packer.pack_synthetic_vggt_weights(tfw_path, seed=seed, config=config)


def main() -> None:
    """Run the standalone VGGT packer."""
    _packer.main()


if __name__ == "__main__":
    main()
