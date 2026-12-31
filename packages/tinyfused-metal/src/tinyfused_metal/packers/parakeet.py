# SPDX-License-Identifier: MIT
"""Automatic weight packer for tinyfused bare-Metal 4 Parakeet Ultra / TDT 0.6B v3."""

from __future__ import annotations

import hashlib
import pathlib

from tinyfused_runtime.packers._common import (
    quantize_q4_g32 as _quantize_q4_g32,
    quantize_q8_g32 as _quantize_q8_g32,
)
from tinyfused_runtime.packers.parakeet import (
    ALIGN,
    PAGE_SIZE,
    pack_parakeet_weights_core,
    parakeet_mel_filterbank as _slaney_mel_filterbank,
    parse_parakeet_cfg as _parse_parakeet_cfg,
)

from tinyfused_metal.tfw import (
    atomic_tfw_output,
    atomic_write_text,
    default_cache_dir,
    source_signature,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "parakeet-v4"


def checkpoint_signature(model_dir: pathlib.Path, enc_quant: str) -> str:
    """Track weight re-exports and the vocabulary and decoder in config.json."""
    weights = model_dir / "model.safetensors"
    config = (model_dir / "config.json").read_bytes()
    signature = source_signature(weights, version=f"{PACK_VERSION}-{enc_quant}")
    return hashlib.sha256(f"{weights.resolve()}:{signature}:".encode() + config).hexdigest()


def pack_parakeet_weights(
    model_dir: pathlib.Path,
    out_path: pathlib.Path,
    enc_quant: str = "fp16",
) -> pathlib.Path:
    """Pack model.safetensors + config.json -> out_path (.tfw) and out_path.json."""
    return pack_parakeet_weights_core(
        model_dir,
        out_path,
        enc_quant=enc_quant,
        sig=checkpoint_signature(model_dir, enc_quant),
        include_mel_mode=False,
        slice_embed=False,
        atomic_tfw_output_fn=atomic_tfw_output,
        atomic_write_text_fn=atomic_write_text,
        q8_fn=_quantize_q8_g32,
        q4_fn=_quantize_q4_g32,
        parse_cfg_fn=_parse_parakeet_cfg,
        mel_fn=_slaney_mel_filterbank,
    )


if __name__ == "__main__":
    import sys
    import time

    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    eq = sys.argv[1] if len(sys.argv) > 1 else "fp16"
    t0 = time.perf_counter()
    mdir = pathlib.Path(
        snapshot_download("selcukkubur/parakeet-ultra-mlx", local_files_only=True)
    )
    out = default_cache_dir("parakeet") / f"parakeet_ultra_{eq}.tfw"
    pack_parakeet_weights(mdir, out, enc_quant=eq)
    dt = time.perf_counter() - t0
    print(f"Packed {out} ({out.stat().st_size / 1e6:.1f} MB, enc_quant={eq}) in {dt:.2f} s")
