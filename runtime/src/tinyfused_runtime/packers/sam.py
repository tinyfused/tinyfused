# SPDX-License-Identifier: MIT
"""Zero-PyTorch weight packer for tinyfused Bare-CUDA & Bare-Metal SAM (ViT-B / ViT-L / ViT-H / SlimSAM).

Produces the EXACT SAME `.tfw` + `.tfw.json` binary format shared across Metal & CUDA engines!
Reads an official PyTorch SAM `.pth` checkpoint using pure Python `zipfile` + `pickle` + `numpy`
(ZERO `torch` import required at pack time; falls back to `torch.load` only for legacy non-zip
checkpoints).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import zipfile
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TorchTensor,
    TorchZip,
    atomic_tfw_output,
    atomic_write_text,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "sam_tfw_v2"

ALIGN = 256  # 256B GPU buffer offset alignment
PAGE_SIZE = 16384  # 16 KB page alignment (shared Metal + CUDA .tfw format)


def _load_pth_pure_numpy(pth_path: pathlib.Path) -> dict[str, np.ndarray]:
    """Read a PyTorch zip checkpoint directly into `{key: np.ndarray(float32)}` without importing torch."""
    if not zipfile.is_zipfile(pth_path):
        import torch  # type: ignore[import-not-found]  # fallback only for legacy pre-1.6 pickle checkpoints

        sd = torch.load(pth_path, map_location="cpu", weights_only=True)
        return {k: v.detach().cpu().float().numpy() for k, v in sd.items()}

    with TorchZip(pth_path) as reader:
        raw_sd = reader.load()
        if isinstance(raw_sd, dict) and isinstance(raw_sd.get("model"), dict):
            raw_sd = raw_sd["model"]
        return {
            key: np.ascontiguousarray(reader.array(value), dtype=np.float32)
            for key, value in raw_sd.items()
            if isinstance(value, TorchTensor)
        }


def _precompute_dense_pe(
    gaussian_matrix: np.ndarray, grid_h: int = 64, grid_w: int = 64
) -> np.ndarray:
    """Exact replica of `PromptEncoder.get_dense_pe()` returned in [H*W, 256] float32 layout."""
    y_embed = (np.arange(1, grid_h + 1, dtype=np.float32) - 0.5) / float(grid_h)
    x_embed = (np.arange(1, grid_w + 1, dtype=np.float32) - 0.5) / float(grid_w)
    gx, gy = np.meshgrid(x_embed, y_embed)
    coords = np.stack([gx, gy], axis=-1)
    coords = 2.0 * coords - 1.0
    proj = coords @ gaussian_matrix.astype(np.float32)
    proj = (2.0 * math.pi) * proj
    pe = np.concatenate([np.sin(proj), np.cos(proj)], axis=-1)
    return np.ascontiguousarray(pe.reshape(grid_h * grid_w, -1), dtype=np.float32)


def pack_sam_weights(
    pth_path: pathlib.Path | str, out_path: pathlib.Path | str
) -> pathlib.Path:
    """Pack a SAM `.pth` checkpoint into page-aligned `.tfw` + `.tfw.json`."""
    pth_path = pathlib.Path(pth_path)
    out_path = pathlib.Path(out_path)
    meta_path = pathlib.Path(str(out_path) + ".json")

    st = pth_path.stat()
    sig = hashlib.sha256(
        f"{pth_path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{PACK_VERSION}".encode()
    ).hexdigest()[:16]

    if out_path.exists() and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = None
        if isinstance(old, dict) and old.get("sig") == sig:
            return out_path

    return pack_state(_load_pth_pure_numpy(pth_path), out_path, sig)


def pack_state(
    sd: dict[str, np.ndarray], out_path: pathlib.Path, sig: str
) -> pathlib.Path:
    """Pack the verified in-memory model without serializing another checkpoint."""
    meta_path = pathlib.Path(str(out_path) + ".json")

    pe_w = sd["image_encoder.patch_embed.proj.weight"]
    embed_dim = int(pe_w.shape[0])
    patch_size = int(pe_w.shape[2])
    pos_embed = sd["image_encoder.pos_embed"]
    grid_h, grid_w = int(pos_embed.shape[1]), int(pos_embed.shape[2])
    img_size = grid_h * patch_size
    depth = 0
    while f"image_encoder.blocks.{depth}.norm1.weight" in sd:
        depth += 1
    head_dim = int(sd["image_encoder.blocks.0.attn.rel_pos_h"].shape[1])
    num_heads = embed_dim // head_dim
    mlp_dim = int(sd["image_encoder.blocks.0.mlp.lin1.weight"].shape[0])
    global_idxs = []
    window_size = 0
    for i in range(depth):
        rh_len = int(sd[f"image_encoder.blocks.{i}.attn.rel_pos_h"].shape[0])
        if rh_len == 2 * grid_h - 1:
            global_idxs.append(i)
        else:
            window_size = (rh_len + 1) // 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: list[tuple[str, bytes, list[int], str]] = []

    def add(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        tensors.append((name, arr.tobytes(), list(arr.shape), str(arr.dtype)))

    def get(k: str) -> np.ndarray:
        return sd[k]

    # 1. ImageEncoder: PatchEmbed + PosEmbed
    add("enc.patch.w", pe_w.reshape(embed_dim, -1).astype(np.float16))
    patch_pos_bias = (
        pos_embed.reshape(grid_h * grid_w, embed_dim)
        + get("image_encoder.patch_embed.proj.bias")[None, :]
    )
    add("enc.patch_pos_bias", patch_pos_bias.astype(np.float32))

    # 2. ImageEncoder: ViT Blocks
    log2e = float(1.0 / math.log(2.0))
    for i in range(depth):
        p = f"image_encoder.blocks.{i}"
        op = f"L{i}"
        add(f"{op}.norm1.w", get(f"{p}.norm1.weight"))
        add(f"{op}.norm1.b", get(f"{p}.norm1.bias"))
        add(f"{op}.qkv.w", get(f"{p}.attn.qkv.weight").astype(np.float16))
        add(f"{op}.qkv.b", get(f"{p}.attn.qkv.bias"))
        rh = get(f"{p}.attn.rel_pos_h") * log2e
        rw = get(f"{p}.attn.rel_pos_w") * log2e
        if i in global_idxs:
            rel_hw = np.zeros((256, head_dim), dtype=np.float16)
            rel_hw[: rh.shape[0]] = rh.astype(np.float16)
            rel_hw[128 : 128 + rw.shape[0]] = rw.astype(np.float16)
            add(f"{op}.rel_hw", rel_hw)
        else:
            add(f"{op}.rel_h", rh.astype(np.float16))
            add(f"{op}.rel_w", rw.astype(np.float16))
        add(f"{op}.proj.w", get(f"{p}.attn.proj.weight").astype(np.float16))
        add(f"{op}.proj.b", get(f"{p}.attn.proj.bias"))
        add(f"{op}.norm2.w", get(f"{p}.norm2.weight"))
        add(f"{op}.norm2.b", get(f"{p}.norm2.bias"))
        add(f"{op}.mlp1.w", get(f"{p}.mlp.lin1.weight").astype(np.float16))
        add(f"{op}.mlp1.b", get(f"{p}.mlp.lin1.bias"))
        add(f"{op}.mlp2.w", get(f"{p}.mlp.lin2.weight").astype(np.float16))
        add(f"{op}.mlp2.b", get(f"{p}.mlp.lin2.bias"))

    # 3. ImageEncoder: Neck
    add(
        "neck.c0.w",
        get("image_encoder.neck.0.weight").reshape(256, embed_dim).astype(np.float16),
    )
    add("neck.ln1.w", get("image_encoder.neck.1.weight"))
    add("neck.ln1.b", get("image_encoder.neck.1.bias"))
    c2_w = np.transpose(get("image_encoder.neck.2.weight"), (0, 2, 3, 1)).reshape(
        256, 9 * 256
    )
    add("neck.c2.w", c2_w.astype(np.float16))
    add("neck.ln3.w", get("image_encoder.neck.3.weight"))
    add("neck.ln3.b", get("image_encoder.neck.3.bias"))

    # 4. PromptEncoder (all fp32)
    gauss = get("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix")
    add("pe.gaussian", gauss)
    add("pe.dense", _precompute_dense_pe(gauss, grid_h, grid_w))
    pts = np.concatenate(
        [
            get("prompt_encoder.point_embeddings.0.weight"),
            get("prompt_encoder.point_embeddings.1.weight"),
            get("prompt_encoder.point_embeddings.2.weight"),
            get("prompt_encoder.point_embeddings.3.weight"),
            get("prompt_encoder.not_a_point_embed.weight"),
        ],
        axis=0,
    )
    add("pe.points", pts)
    add("pe.no_mask", get("prompt_encoder.no_mask_embed.weight").reshape(256))
    add("pe.mc0.w", get("prompt_encoder.mask_downscaling.0.weight").reshape(4, 4))
    add("pe.mc0.b", get("prompt_encoder.mask_downscaling.0.bias"))
    add("pe.mln1.w", get("prompt_encoder.mask_downscaling.1.weight"))
    add("pe.mln1.b", get("prompt_encoder.mask_downscaling.1.bias"))
    add(
        "pe.mc3.w",
        np.transpose(
            get("prompt_encoder.mask_downscaling.3.weight"), (0, 2, 3, 1)
        ).reshape(16, 16),
    )
    add("pe.mc3.b", get("prompt_encoder.mask_downscaling.3.bias"))
    add("pe.mln4.w", get("prompt_encoder.mask_downscaling.4.weight"))
    add("pe.mln4.b", get("prompt_encoder.mask_downscaling.4.bias"))
    add("pe.mc6.w", get("prompt_encoder.mask_downscaling.6.weight").reshape(256, 16))
    add("pe.mc6.b", get("prompt_encoder.mask_downscaling.6.bias"))

    # 5. MaskDecoder (all fp32)
    iou_mask_tok = np.concatenate(
        [
            get("mask_decoder.iou_token.weight"),
            get("mask_decoder.mask_tokens.weight"),
        ],
        axis=0,
    )
    add("dec.iou_mask_tok", iou_mask_tok)

    def add_attn(src_pfx: str, dst_pfx: str) -> None:
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            tag = proj[0]
            add(f"{dst_pfx}.{tag}.w", get(f"{src_pfx}.{proj}.weight"))
            add(f"{dst_pfx}.{tag}.b", get(f"{src_pfx}.{proj}.bias"))

    for li in (0, 1):
        sp = f"mask_decoder.transformer.layers.{li}"
        dp = f"dec.L{li}"
        add_attn(f"{sp}.self_attn", f"{dp}.sa")
        add(f"{dp}.norm1.w", get(f"{sp}.norm1.weight"))
        add(f"{dp}.norm1.b", get(f"{sp}.norm1.bias"))
        add_attn(f"{sp}.cross_attn_token_to_image", f"{dp}.t2i")
        add(f"{dp}.norm2.w", get(f"{sp}.norm2.weight"))
        add(f"{dp}.norm2.b", get(f"{sp}.norm2.bias"))
        add(f"{dp}.mlp.w1", get(f"{sp}.mlp.lin1.weight"))
        add(f"{dp}.mlp.b1", get(f"{sp}.mlp.lin1.bias"))
        add(f"{dp}.mlp.w2", get(f"{sp}.mlp.lin2.weight"))
        add(f"{dp}.mlp.b2", get(f"{sp}.mlp.lin2.bias"))
        add(f"{dp}.norm3.w", get(f"{sp}.norm3.weight"))
        add(f"{dp}.norm3.b", get(f"{sp}.norm3.bias"))
        add_attn(f"{sp}.cross_attn_image_to_token", f"{dp}.i2t")
        add(f"{dp}.norm4.w", get(f"{sp}.norm4.weight"))
        add(f"{dp}.norm4.b", get(f"{sp}.norm4.bias"))

    add_attn("mask_decoder.transformer.final_attn_token_to_image", "dec.final_t2i")
    add("dec.norm_final.w", get("mask_decoder.transformer.norm_final_attn.weight"))
    add("dec.norm_final.b", get("mask_decoder.transformer.norm_final_attn.bias"))

    up0_w = np.transpose(
        get("mask_decoder.output_upscaling.0.weight"), (2, 3, 1, 0)
    ).reshape(4 * 64, 256)
    add("dec.up0.w", up0_w)
    add("dec.up0.b", get("mask_decoder.output_upscaling.0.bias"))
    add("dec.up1.w", get("mask_decoder.output_upscaling.1.weight"))
    add("dec.up1.b", get("mask_decoder.output_upscaling.1.bias"))
    up3_w = np.transpose(
        get("mask_decoder.output_upscaling.3.weight"), (2, 3, 1, 0)
    ).reshape(4 * 32, 64)
    add("dec.up3.w", up3_w)
    add("dec.up3.b", get("mask_decoder.output_upscaling.3.bias"))

    for hi in range(4):
        for li in range(3):
            add(
                f"dec.hyper{hi}.w{li}",
                get(f"mask_decoder.output_hypernetworks_mlps.{hi}.layers.{li}.weight"),
            )
            add(
                f"dec.hyper{hi}.b{li}",
                get(f"mask_decoder.output_hypernetworks_mlps.{hi}.layers.{li}.bias"),
            )

    for li in range(3):
        add(
            f"dec.iou.w{li}",
            get(f"mask_decoder.iou_prediction_head.layers.{li}.weight"),
        )
        add(f"dec.iou.b{li}", get(f"mask_decoder.iou_prediction_head.layers.{li}.bias"))

    index: dict[str, Any] = {}
    offset = 0
    with atomic_tfw_output(out_path) as f:
        for name, raw, shape, dtype in tensors:
            pad = (ALIGN - (offset % ALIGN)) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
                offset += pad
            index[name] = {
                "offset": offset,
                "nbytes": len(raw),
                "shape": shape,
                "dtype": dtype,
            }
            f.write(raw)
            offset += len(raw)
        tail_pad = (PAGE_SIZE - (offset % PAGE_SIZE)) % PAGE_SIZE
        if tail_pad:
            f.write(b"\x00" * tail_pad)
            offset += tail_pad

    meta = {
        "sig": sig,
        "total_bytes": offset,
        "config": {
            "img_size": img_size,
            "patch_size": patch_size,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "head_dim": head_dim,
            "mlp_dim": mlp_dim,
            "window_size": window_size,
            "global_attn_indexes": global_idxs,
            "prompt_embed_dim": 256,
        },
        "tensors": index,
    }
    atomic_write_text(meta_path, json.dumps(meta, indent=1))
    return out_path


if __name__ == "__main__":
    import sys
    import time

    pth = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    t0 = time.perf_counter()
    pack_sam_weights(pth, out)
    dt = time.perf_counter() - t0
    print(f"Packed {out} ({out.stat().st_size / 1e6:.1f} MB) in {dt:.3f} s")
