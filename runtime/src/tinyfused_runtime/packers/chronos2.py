# SPDX-License-Identifier: MIT
"""Pack Chronos-2 tensors at 256-byte-aligned offsets for the CUDA and Metal engines."""

from __future__ import annotations

import pathlib

from tinyfused_runtime import _chronos2_pack

from . import _tfw as tfw
from ._common import make_packer_main
from ._tfw import load_backend_module

PACK_VERSION = _chronos2_pack.PACK_VERSION


def pack_chronos2_weights(
    model_id_or_dir: str | pathlib.Path,
    out_tfw_path: str | pathlib.Path,
    force: bool = False,
    *,
    cached_snapshot=None,
) -> pathlib.Path:
    """Pack a local or downloaded Chronos-2 checkpoint without importing Torch."""
    if cached_snapshot is None:
        cached_snapshot = load_backend_module("_dropin").cached_snapshot

    return _chronos2_pack.pack(
        tfw,
        _chronos2_pack.resolve(model_id_or_dir, cached_snapshot),
        str(model_id_or_dir),
        pathlib.Path(out_tfw_path),
        force,
    )


main = make_packer_main(
    pack_chronos2_weights,
    default_model="amazon/chronos-2",
    out_fn=lambda slug: pathlib.Path(__file__).resolve().parent.parent
    / "tfw_cache"
    / f"{slug}.tfw",
    print_packed=False,
)


if __name__ == "__main__":
    main()
