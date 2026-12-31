#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-Python/NumPy weight packer for tinyfused Bare-CUDA Parakeet (TDT 0.6B v3 & Ultra)."""

from __future__ import annotations

import argparse
import pathlib
import time

from tinyfused_runtime.packers._common import (
    quantize_q4_g32 as _quantize_q4_g32,
    quantize_q8_g32 as _quantize_q8_g32,
    resolve_hf_safetensors_dir as resolve_hf_dir,
)
from tinyfused_runtime.packers.parakeet import (
    ALIGN,
    PAGE_SIZE,
    pack_parakeet_weights_core,
    parakeet_mel_filterbank as _slaney_mel_filterbank,
    parse_parakeet_cfg as _parse_parakeet_cfg,
)

from tinyfused_cuda.tfw import atomic_tfw_output, atomic_write_text, source_signature

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "pk_cuda_v2"


def pack_parakeet_weights(
    model_dir: pathlib.Path,
    out_path: pathlib.Path,
    enc_quant: str = "fp16",
) -> pathlib.Path:
    """Pack model.safetensors + config.json -> out_path (.tfw) and out_path.json."""
    st_path, cfg_path = model_dir / "model.safetensors", model_dir / "config.json"
    sources = [
        st_path,
        cfg_path,
        *(
            model_dir / n
            for n in ("tokenizer.json", "processor_config.json")
            if (model_dir / n).is_file()
        ),
    ]
    sig = source_signature(*sources, version=f"{PACK_VERSION}:{st_path.resolve()}:{enc_quant}")
    return pack_parakeet_weights_core(
        model_dir,
        out_path,
        enc_quant=enc_quant,
        sig=sig,
        include_mel_mode=True,
        slice_embed=True,
        atomic_tfw_output_fn=atomic_tfw_output,
        atomic_write_text_fn=atomic_write_text,
        q8_fn=_quantize_q8_g32,
        q4_fn=_quantize_q4_g32,
        parse_cfg_fn=_parse_parakeet_cfg,
        mel_fn=_slaney_mel_filterbank,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v3")
    ap.add_argument("--out", default="/content/tf_voice/tfw_cache/parakeet_v3_fp16.tfw")
    ap.add_argument("--enc-quant", default="fp16", choices=["fp16", "q8", "w4ffn"])
    args = ap.parse_args()
    mdir = resolve_hf_dir(args.model)
    t0 = time.perf_counter()
    out = pack_parakeet_weights(mdir, pathlib.Path(args.out), enc_quant=args.enc_quant)
    dt = time.perf_counter() - t0
    print(f"Packed {out} ({out.stat().st_size / 1e6:.2f} MB) in {dt:.2f} s")
