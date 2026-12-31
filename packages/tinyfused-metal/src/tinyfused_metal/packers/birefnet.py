# SPDX-License-Identifier: MIT
"""Re-export canonical BiRefNet packer from ``tinyfused_runtime.packers.birefnet``."""

from __future__ import annotations

import os
import pathlib
import sys as _sys
from typing import Any

from tinyfused_runtime.packers._shim import alias_packer

_base_pack: Any
_base_main: Any

if __name__ != "__main__":
    alias_packer(__name__, "birefnet")
    _base_pack = pack_birefnet_weights  # type: ignore[name-defined]  # noqa: F821
    _base_main = main  # type: ignore[name-defined]  # noqa: F821
else:
    from tinyfused_runtime.packers import birefnet as _rt_birefnet

    _base_pack = _rt_birefnet.pack_birefnet_weights
    _base_main = _rt_birefnet.main


def pack_birefnet_weights(
    onnx_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    precision: str = "bf16",
    force: bool = False,
) -> pathlib.Path:
    """Pack birefnet-general.onnx -> out_path (.tfw) and out_path.json."""
    return _base_pack(onnx_path, out_path, precision=precision, force=force)


def main() -> None:
    _base_main(
        default_precision="bf16",
        default_onnx=os.path.expanduser(
            "~/.u2net/models/birefnet-general/birefnet-general.onnx"
        ),
        pack_fn=getattr(
            _sys.modules.get(__name__), "pack_birefnet_weights", pack_birefnet_weights
        ),
    )


if __name__ == "__main__":
    main()
