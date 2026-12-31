# SPDX-License-Identifier: MIT
"""Re-export canonical packer from ``tinyfused_runtime.packers.cohere2``."""

from __future__ import annotations

import glob
import os
import pathlib
import sys as _sys
import time

from tinyfused_runtime.packers import cohere2 as _impl
from tinyfused_runtime.packers._shim import alias_packer


def main() -> None:
    from tinyfused_metal.tfw import default_cache_dir

    eq = _sys.argv[1] if len(_sys.argv) > 1 else "fp16"
    snaps = sorted(
        glob.glob(
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/*"
            )
        )
    )
    if not snaps:
        raise ValueError("Model snapshot not found in ~/.cache/huggingface/hub")
    mdir = pathlib.Path(snaps[-1])
    out = default_cache_dir("cohere2") / f"cohere2_nano_{eq}.tfw"
    t0 = time.perf_counter()
    _impl.pack_cohere2_weights(mdir, out, enc_quant=eq)
    dt = time.perf_counter() - t0
    print(
        f"Packed {out} ({out.stat().st_size / 1e6:.1f} MB, enc_quant={eq}) in {dt:.2f} s"
    )


alias_packer(__name__, "cohere2", local=("main",))
