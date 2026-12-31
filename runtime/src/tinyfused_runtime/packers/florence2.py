#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-copy 16 KB page-aligned .tfw weight packer for bare-Metal Florence-2.

Reads HuggingFace `model.safetensors` + `config.json` directly using only
`safetensors` + `numpy` (ZERO PyTorch / transformers required at pack time!).

Packs:
  - DaViT 4-stage vision encoder weights (FP16 linear/conv, NHWC-coalesced [9, C] DWConv FP32, LN FP32)
  - Image 2D pos embed, temporal embed, projection (FP16), proj_norm (FP32)
  - Tied shared/lm_head table in BOTH FP16 and Q8_g32 (for 2x faster decode)
  - BART 6L encoder weights (FP16 GEMM, FP32 biases/LN, pos_emb pre-sliced by offset=2)
  - BART 6L decoder weights in BOTH FP16 and Q8_g32 (plus FP16 cross-KV projections)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from ._common import quantize_q8_g32 as _q8_g32


def quantize_q8_g32(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _q8_g32(w, zero_scale=0.0)  # type: ignore[import-not-found]

from ._tfw import atomic_tfw_output, atomic_write_text

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"


# Transformers' own Florence-2 conversion (florence-community/*) renames the original Microsoft tensors;
# each rule rewrites an original name into the converted one, applied in order.
CONVERTED_NAMES = (
    (r"^vision_tower\.convs\.(\d+)\.proj\.", r"vision_tower.convs.\1.conv."),
    (r"\.(?:window|channel)_attn\.norm\.", ".norm1."),
    (r"\.ffn\.norm\.", ".norm2."),
    (r"\.fn\.(?:dw\.|net\.)?", "."),
    (r"^vision_tower\.", "model.vision_tower."),
    (r"^image_pos_embed\.", "model.multi_modal_projector.image_position_embed."),
    (
        r"^(visual_temporal_embed|image_proj_norm)\.",
        r"model.multi_modal_projector.\1.",
    ),
    (r"^image_projection$", "model.multi_modal_projector.image_projection.weight"),
    (r"^language_model\.model\.", "model.language_model."),
)


def converted_name(name: str) -> str:
    """Name of an original Florence-2 tensor in a Transformers-converted checkpoint."""
    for pattern, replacement in CONVERTED_NAMES:
        name = re.sub(pattern, replacement, name)
    return name


class TfwWriter:
    def __init__(self, out_path: Path, align: int = 256):
        self.out_path = out_path
        self.align = align
        self.offsets: Dict[str, int] = {}
        self.buf = bytearray()

    def add(self, name: str, arr: np.ndarray) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        pad = (-len(self.buf)) % self.align
        if pad:
            self.buf.extend(b"\x00" * pad)
        self.offsets[name] = len(self.buf)
        self.buf.extend(raw)

    def add_f32(self, name: str, arr: np.ndarray) -> None:
        self.add(name, np.asarray(arr, dtype=np.float32))

    def add_f16(self, name: str, arr: np.ndarray) -> None:
        self.add(name, np.asarray(arr, dtype=np.float16))

    def add_f16_and_q8(self, prefix: str, arr: np.ndarray) -> None:
        w32 = np.asarray(arr, dtype=np.float32)
        self.add(f"{prefix}.f16", w32.astype(np.float16))
        q, s = quantize_q8_g32(w32)
        self.add(f"{prefix}.q8", q)
        self.add(f"{prefix}.s8", s)

    def finish(self, cfg: dict[str, Any]) -> Tuple[int, Path]:
        # Pad final file size to 16 KB page boundary for zero-copy mmap
        page = 16384
        pad = (-len(self.buf)) % page
        if pad:
            self.buf.extend(b"\x00" * pad)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_tfw_output(self.out_path) as f:
            f.write(self.buf)
        meta = {
            "format": "tfw_florence2_v1",
            "config": cfg,
            "total_bytes": len(self.buf),
            "offsets": self.offsets,
        }
        meta_path = Path(str(self.out_path) + ".json")
        atomic_write_text(meta_path, json.dumps(meta, indent=2))
        return len(self.buf), meta_path


def find_snapshot_dir(model_ref: str) -> Path:
    p = Path(model_ref)
    if p.is_dir() and (p / "model.safetensors").exists():
        return p
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    return Path(snapshot_download(model_ref))


def pack_florence2(model_dir: Path, out_path: Path) -> None:
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    vcfg = cfg_raw["vision_config"]
    tcfg = cfg_raw["text_config"]

    dims = list(vcfg["dim_embed"])  # [128, 256, 512, 1024]
    depths = list(vcfg["depths"])  # [1, 1, 9, 1]
    num_heads = list(vcfg["num_heads"])  # [4, 8, 16, 32]
    num_groups = list(vcfg["num_groups"])  # [4, 8, 16, 32]
    patch_size = list(vcfg["patch_size"])  # [7, 3, 3, 3]
    patch_stride = list(vcfg["patch_stride"])  # [4, 2, 2, 2]
    patch_padding = list(vcfg["patch_padding"])  # [3, 1, 1, 1]
    patch_prenorm = [1 if x else 0 for x in vcfg["patch_prenorm"]]  # [0, 1, 1, 1]
    window_size = int(vcfg["window_size"])  # 12
    proj_dim = int(vcfg["projection_dim"])  # 768

    d_model = int(tcfg["d_model"])  # 768
    enc_layers = int(tcfg["encoder_layers"])  # 6
    dec_layers = int(tcfg["decoder_layers"])  # 6
    enc_heads = int(tcfg["encoder_attention_heads"])  # 12
    dec_heads = int(tcfg["decoder_attention_heads"])  # 12
    enc_ffn = int(tcfg["encoder_ffn_dim"])  # 3072
    dec_ffn = int(tcfg["decoder_ffn_dim"])  # 3072
    # Converted checkpoints append <image> (image_token_id) to the text vocabulary, then pad it.
    vocab_size = min(
        int(tcfg["vocab_size"]), int(cfg_raw.get("image_token_id", tcfg["vocab_size"]))
    )  # 51289
    gen_path = model_dir / "generation_config.json"
    gen_cfg = (
        json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
    )

    def token_id(name: str) -> int:
        # Converted checkpoints keep the special token ids in generation_config.json only.
        for source in (tcfg, cfg_raw, gen_cfg):
            if source.get(name) is not None:
                return int(source[name])
        raise KeyError(f"Florence-2 checkpoint has no {name}")

    max_pos = int(tcfg["max_position_embeddings"])  # 1024

    from safetensors import safe_open  # type: ignore[import-not-found]

    w = TfwWriter(out_path)

    with safe_open(str(model_dir / "model.safetensors"), framework="numpy") as sf:
        names = set(sf.keys())

        def get(k: str) -> np.ndarray:
            if k in names:
                return sf.get_tensor(k)
            tensor = sf.get_tensor(converted_name(k))
            # The converted projection is an nn.Linear weight: the original matrix transposed.
            return tensor.T if k == "image_projection" else tensor

        # ------------------------------------------------------------------
        # 1. DaViT Vision Tower (4 stages)
        # ------------------------------------------------------------------
        for s in range(4):
            # ConvEmbed
            pw = get(f"vision_tower.convs.{s}.proj.weight").astype(
                np.float32
            )  # [Cout, Cin, kH, kW]
            pb = get(f"vision_tower.convs.{s}.proj.bias")
            cout, cin, kh, kw = pw.shape
            # Transpose to [Cout, kH, kW, Cin] -> [Cout, kH*kW*Cin] for NHWC im2col
            pw_nhwc = np.transpose(pw, (0, 2, 3, 1)).reshape(cout, kh * kw * cin)
            if (kh * kw * cin) % 32 != 0:
                k_pad = ((kh * kw * cin + 31) // 32) * 32
                padded = np.zeros((cout, k_pad), dtype=np.float32)
                padded[:, : kh * kw * cin] = pw_nhwc
                pw_nhwc = padded
            w.add_f16(f"vis.conv.{s}.proj.w", pw_nhwc)
            w.add_f32(f"vis.conv.{s}.proj.b", pb)
            w.add_f32(
                f"vis.conv.{s}.norm.w", get(f"vision_tower.convs.{s}.norm.weight")
            )
            w.add_f32(f"vis.conv.{s}.norm.b", get(f"vision_tower.convs.{s}.norm.bias"))

            # Spatial & Channel blocks
            for b in range(depths[s]):
                for kind, blk_name, attn_name in [
                    ("sp", "spatial_block", "window_attn"),
                    ("ch", "channel_block", "channel_attn"),
                ]:
                    src = f"vision_tower.blocks.{s}.{b}.{blk_name}"
                    dst = f"vis.s{s}.b{b}.{kind}"

                    # DepthWiseConv2d weights: PyTorch (C, 1, 3, 3) -> [9, C] fp32 for coalesced float4 loads!
                    dw1_w = (
                        get(f"{src}.conv1.fn.dw.weight")
                        .astype(np.float32)
                        .reshape(dims[s], 9)
                        .T
                    )
                    dw2_w = (
                        get(f"{src}.conv2.fn.dw.weight")
                        .astype(np.float32)
                        .reshape(dims[s], 9)
                        .T
                    )
                    w.add_f32(f"{dst}.dw1.w", dw1_w)
                    w.add_f32(f"{dst}.dw1.b", get(f"{src}.conv1.fn.dw.bias"))
                    w.add_f32(f"{dst}.dw2.w", dw2_w)
                    w.add_f32(f"{dst}.dw2.b", get(f"{src}.conv2.fn.dw.bias"))

                    w.add_f32(f"{dst}.attn.ln.w", get(f"{src}.{attn_name}.norm.weight"))
                    w.add_f32(f"{dst}.attn.ln.b", get(f"{src}.{attn_name}.norm.bias"))
                    w.add_f16(
                        f"{dst}.attn.qkv.w", get(f"{src}.{attn_name}.fn.qkv.weight")
                    )
                    w.add_f32(
                        f"{dst}.attn.qkv.b", get(f"{src}.{attn_name}.fn.qkv.bias")
                    )
                    w.add_f16(
                        f"{dst}.attn.proj.w", get(f"{src}.{attn_name}.fn.proj.weight")
                    )
                    w.add_f32(
                        f"{dst}.attn.proj.b", get(f"{src}.{attn_name}.fn.proj.bias")
                    )

                    w.add_f32(f"{dst}.ffn.ln.w", get(f"{src}.ffn.norm.weight"))
                    w.add_f32(f"{dst}.ffn.ln.b", get(f"{src}.ffn.norm.bias"))
                    w.add_f16(f"{dst}.ffn.fc1.w", get(f"{src}.ffn.fn.net.fc1.weight"))
                    w.add_f32(f"{dst}.ffn.fc1.b", get(f"{src}.ffn.fn.net.fc1.bias"))
                    w.add_f16(f"{dst}.ffn.fc2.w", get(f"{src}.ffn.fn.net.fc2.weight"))
                    w.add_f32(f"{dst}.ffn.fc2.b", get(f"{src}.ffn.fn.net.fc2.bias"))

        # Image-Feature Fusion & Projection
        w.add_f32(
            "vis.pos_col", get("image_pos_embed.column_embeddings.weight")
        )  # [50, 512]
        w.add_f32(
            "vis.pos_row", get("image_pos_embed.row_embeddings.weight")
        )  # [50, 512]
        w.add_f32(
            "vis.temp_emb", get("visual_temporal_embed.pos_idx_to_embed")[0]
        )  # [1024]
        # Transpose image_projection from (1024, 768) -> (768, 1024) for X @ W^T!
        img_proj = get("image_projection").astype(np.float32).T  # [768, 1024]
        w.add_f16("vis.proj.w", img_proj)
        w.add_f32("vis.proj_norm.w", get("image_proj_norm.weight"))
        w.add_f32("vis.proj_norm.b", get("image_proj_norm.bias"))

        # ------------------------------------------------------------------
        # 2. Shared Token Embeddings / Tied lm_head
        # ------------------------------------------------------------------
        # Converted checkpoints pad the table past the text vocabulary.
        shared = get("language_model.model.shared.weight")[:vocab_size]  # [51289, 768]
        w.add_f16_and_q8("lm.shared", shared)

        # ------------------------------------------------------------------
        # 3. Multimodal BART Encoder (6L, Post-LN)
        # ------------------------------------------------------------------
        # Pre-slice BART offset=2 so runtime position index starts at 0!
        enc_pos = get("language_model.model.encoder.embed_positions.weight")[
            2 : 2 + max_pos
        ]
        w.add_f32("enc.pos_emb", enc_pos)
        w.add_f32(
            "enc.ln_emb.w",
            get("language_model.model.encoder.layernorm_embedding.weight"),
        )
        w.add_f32(
            "enc.ln_emb.b", get("language_model.model.encoder.layernorm_embedding.bias")
        )

        for layer_idx in range(enc_layers):
            src = f"language_model.model.encoder.layers.{layer_idx}"
            dst = f"enc.L{layer_idx}"
            qkv_w = np.concatenate(
                [
                    get(f"{src}.self_attn.q_proj.weight"),
                    get(f"{src}.self_attn.k_proj.weight"),
                    get(f"{src}.self_attn.v_proj.weight"),
                ],
                axis=0,
            )
            qkv_b = np.concatenate(
                [
                    get(f"{src}.self_attn.q_proj.bias"),
                    get(f"{src}.self_attn.k_proj.bias"),
                    get(f"{src}.self_attn.v_proj.bias"),
                ],
                axis=0,
            )
            w.add_f16(f"{dst}.qkv.w", qkv_w)
            w.add_f32(f"{dst}.qkv.b", qkv_b)
            w.add_f16(f"{dst}.out.w", get(f"{src}.self_attn.out_proj.weight"))
            w.add_f32(f"{dst}.out.b", get(f"{src}.self_attn.out_proj.bias"))
            w.add_f32(f"{dst}.attn_ln.w", get(f"{src}.self_attn_layer_norm.weight"))
            w.add_f32(f"{dst}.attn_ln.b", get(f"{src}.self_attn_layer_norm.bias"))
            w.add_f16(f"{dst}.fc1.w", get(f"{src}.fc1.weight"))
            w.add_f32(f"{dst}.fc1.b", get(f"{src}.fc1.bias"))
            w.add_f16(f"{dst}.fc2.w", get(f"{src}.fc2.weight"))
            w.add_f32(f"{dst}.fc2.b", get(f"{src}.fc2.bias"))
            w.add_f32(f"{dst}.final_ln.w", get(f"{src}.final_layer_norm.weight"))
            w.add_f32(f"{dst}.final_ln.b", get(f"{src}.final_layer_norm.bias"))

        # ------------------------------------------------------------------
        # 4. Multimodal BART Decoder (6L, Post-LN, FP16 + Q8_g32)
        # ------------------------------------------------------------------
        dec_pos = get("language_model.model.decoder.embed_positions.weight")[
            2 : 2 + max_pos
        ]
        w.add_f32("dec.pos_emb", dec_pos)
        w.add_f32(
            "dec.ln_emb.w",
            get("language_model.model.decoder.layernorm_embedding.weight"),
        )
        w.add_f32(
            "dec.ln_emb.b", get("language_model.model.decoder.layernorm_embedding.bias")
        )

        for layer_idx in range(dec_layers):
            src = f"language_model.model.decoder.layers.{layer_idx}"
            dst = f"dec.L{layer_idx}"

            sa_qkv_w = np.concatenate(
                [
                    get(f"{src}.self_attn.q_proj.weight"),
                    get(f"{src}.self_attn.k_proj.weight"),
                    get(f"{src}.self_attn.v_proj.weight"),
                ],
                axis=0,
            )
            sa_qkv_b = np.concatenate(
                [
                    get(f"{src}.self_attn.q_proj.bias"),
                    get(f"{src}.self_attn.k_proj.bias"),
                    get(f"{src}.self_attn.v_proj.bias"),
                ],
                axis=0,
            )
            w.add_f16_and_q8(f"{dst}.sa_qkv", sa_qkv_w)
            w.add_f32(f"{dst}.sa_qkv.b", sa_qkv_b)

            w.add_f16_and_q8(f"{dst}.sa_out", get(f"{src}.self_attn.out_proj.weight"))
            w.add_f32(f"{dst}.sa_out.b", get(f"{src}.self_attn.out_proj.bias"))
            w.add_f32(f"{dst}.sa_ln.w", get(f"{src}.self_attn_layer_norm.weight"))
            w.add_f32(f"{dst}.sa_ln.b", get(f"{src}.self_attn_layer_norm.bias"))

            w.add_f16_and_q8(f"{dst}.xa_q", get(f"{src}.encoder_attn.q_proj.weight"))
            w.add_f32(f"{dst}.xa_q.b", get(f"{src}.encoder_attn.q_proj.bias"))

            xa_kv_w = np.concatenate(
                [
                    get(f"{src}.encoder_attn.k_proj.weight"),
                    get(f"{src}.encoder_attn.v_proj.weight"),
                ],
                axis=0,
            )
            xa_kv_b = np.concatenate(
                [
                    get(f"{src}.encoder_attn.k_proj.bias"),
                    get(f"{src}.encoder_attn.v_proj.bias"),
                ],
                axis=0,
            )
            w.add_f16(f"{dst}.xa_kv.f16", xa_kv_w)
            w.add_f32(f"{dst}.xa_kv.b", xa_kv_b)

            w.add_f16_and_q8(
                f"{dst}.xa_out", get(f"{src}.encoder_attn.out_proj.weight")
            )
            w.add_f32(f"{dst}.xa_out.b", get(f"{src}.encoder_attn.out_proj.bias"))
            w.add_f32(f"{dst}.xa_ln.w", get(f"{src}.encoder_attn_layer_norm.weight"))
            w.add_f32(f"{dst}.xa_ln.b", get(f"{src}.encoder_attn_layer_norm.bias"))

            w.add_f16_and_q8(f"{dst}.fc1", get(f"{src}.fc1.weight"))
            w.add_f32(f"{dst}.fc1.b", get(f"{src}.fc1.bias"))
            w.add_f16_and_q8(f"{dst}.fc2", get(f"{src}.fc2.weight"))
            w.add_f32(f"{dst}.fc2.b", get(f"{src}.fc2.bias"))
            w.add_f32(f"{dst}.final_ln.w", get(f"{src}.final_layer_norm.weight"))
            w.add_f32(f"{dst}.final_ln.b", get(f"{src}.final_layer_norm.bias"))

    cfg = {
        "image_size": 768,
        "window_size": window_size,
        "dim0": dims[0],
        "dim1": dims[1],
        "dim2": dims[2],
        "dim3": dims[3],
        "depth0": depths[0],
        "depth1": depths[1],
        "depth2": depths[2],
        "depth3": depths[3],
        "heads0": num_heads[0],
        "heads1": num_heads[1],
        "heads2": num_heads[2],
        "heads3": num_heads[3],
        "groups0": num_groups[0],
        "groups1": num_groups[1],
        "groups2": num_groups[2],
        "groups3": num_groups[3],
        "patch0": patch_size[0],
        "patch1": patch_size[1],
        "patch2": patch_size[2],
        "patch3": patch_size[3],
        "stride0": patch_stride[0],
        "stride1": patch_stride[1],
        "stride2": patch_stride[2],
        "stride3": patch_stride[3],
        "pad0": patch_padding[0],
        "pad1": patch_padding[1],
        "pad2": patch_padding[2],
        "pad3": patch_padding[3],
        "prenorm0": patch_prenorm[0],
        "prenorm1": patch_prenorm[1],
        "prenorm2": patch_prenorm[2],
        "prenorm3": patch_prenorm[3],
        "proj_dim": proj_dim,
        "d_model": d_model,
        "enc_layers": enc_layers,
        "dec_layers": dec_layers,
        "enc_heads": enc_heads,
        "dec_heads": dec_heads,
        "d_head": d_model // enc_heads,
        "enc_ffn": enc_ffn,
        "dec_ffn": dec_ffn,
        "vocab_size": vocab_size,
        "max_pos": max_pos,
        "bos_token_id": token_id("bos_token_id"),
        "eos_token_id": token_id("eos_token_id"),
        "pad_token_id": token_id("pad_token_id"),
        "decoder_start_token_id": token_id("decoder_start_token_id"),
        "eps": 1e-5,
    }
    total_bytes, meta_path = w.finish(cfg)
    print(
        f"Packed {len(w.offsets)} tensors -> {out_path} ({total_bytes / 1e6:.2f} MB) + {meta_path}",
        file=sys.stderr,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pack Florence-2 safetensors into zero-copy .tfw"
    )
    ap.add_argument(
        "--model",
        default="microsoft/Florence-2-base-ft",
        help="HF repo id or local snapshot dir",
    )
    ap.add_argument("--out", required=True, help="Output .tfw path")
    args = ap.parse_args()
    model_dir = find_snapshot_dir(args.model)
    pack_florence2(model_dir, Path(args.out))


if __name__ == "__main__":
    main()
