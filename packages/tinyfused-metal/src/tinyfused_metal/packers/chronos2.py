# SPDX-License-Identifier: MIT
"""Re-export canonical packer from ``tinyfused_runtime.packers.chronos2``."""

from __future__ import annotations

import pathlib

from tinyfused_runtime.packers import chronos2 as _impl
from tinyfused_runtime.packers._shim import alias_packer


def pack_chronos2_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    force: bool = False,
) -> pathlib.Path:
    """Pack a local or downloaded Chronos-2 checkpoint without importing Torch."""
    from tinyfused_metal import _dropin

    return _impl.pack_chronos2_weights(
        model_id_or_dir, out_tfw_path, force=force, cached_snapshot=_dropin.cached_snapshot
    )


alias_packer(__name__, "chronos2", local=("pack_chronos2_weights",))
