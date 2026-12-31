# SPDX-License-Identifier: MIT
"""Zero-PyTorch unified ``.tfw`` weight packer for Bare-CUDA LoudKit & Chatterbox."""

from __future__ import annotations

import json
import pathlib

from tinyfused_runtime.packers.loudkit import (
    SafetensorsReader,
    compute_llama3_inv_freq,
    load_voice_safetensors,
    pack_loudkit_cuda,
)

from tinyfused_cuda import tfw as _tfw

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "loudkit_cuda_pack_canonical"

__all__ = [
    "PACK_VERSION",
    "SafetensorsReader",
    "compute_llama3_inv_freq",
    "load_voice_safetensors",
    "pack_loudkit_weights",
]


def pack_loudkit_weights(
    model_path: str | pathlib.Path,
    out_path: str | pathlib.Path,
    *,
    s3gen_path: str | pathlib.Path | None = None,
    estimator_fp32: bool = False,
    force: bool = False,
) -> pathlib.Path:
    """Pack a LoudKit (``loudr-1`` / ``loudr-1-turbo``) or Chatterbox checkpoint to ``.tfw``."""
    return pack_loudkit_cuda(
        model_path,
        out_path,
        tfw_mod=_tfw,
        pack_version=PACK_VERSION,
        s3gen_path=s3gen_path,
        estimator_fp32=estimator_fp32,
        force=force,
    )


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) < 3:
        print("Usage: python -m tinyfused_cuda.packers.loudkit <model_path> <out.tfw> [s3gen.safetensors]")
        raise SystemExit(2)
    t_start = time.perf_counter()
    s3_arg = sys.argv[3] if len(sys.argv) > 3 else None
    written = pack_loudkit_weights(sys.argv[1], sys.argv[2], s3gen_path=s3_arg, force=True)
    elapsed = time.perf_counter() - t_start
    meta = json.loads(_tfw.tfw_sidecar_path(written).read_text(encoding="utf-8"))
    print(
        f"Packed {written} ({written.stat().st_size / 1e6:.2f} MB, "
        f"{len(meta['offsets'])} tensors, variant={meta['model_variant']}) in {elapsed:.2f} s"
    )
