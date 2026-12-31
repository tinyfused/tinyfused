# SPDX-License-Identifier: MIT
"""Pure safetensors-to-.tfw weight packer for tinyfused bare-Metal Moonshine (base & tiny).

Reads model.safetensors + config.json using ONLY `safetensors` + `numpy` (ZERO PyTorch / MLX /
transformers required!) and writes:
  - <out>.tfw      (16 KB page-aligned binary for zero-copy mmap -> MTLBuffer)
  - <out>.tfw.json (tensor byte offsets + full Moonshine architecture metadata)

Packs BOTH fp16 AND group-32 int8 (q8_g32) decoder matrices into a single .tfw so runtime
can switch between exact fp16 (quant_mode=0) and 2x-less-DRAM q8_g32 (quant_mode=1) with
zero repacking; also optionally packs fp32 encoder/decoder weights for exact fp32 mode (quant_mode=2).
"""

from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

from ._common import (
    ChunkedTfwWriter,
    quantize_q8_g32 as _quantize_q8_g32,  # type: ignore[import-not-found]
    safetensors_get_f32 as _load_f32,
)

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "ms_tfw_v2"

ALIGN = 256
PAGE_SIZE = 16384


class TfwWriter(ChunkedTfwWriter):
    def add_dec_mat(
        self, prefix: str, w_f32: np.ndarray, include_fp32: bool = False
    ) -> None:
        self.add(f"{prefix}.f16", w_f32.astype(np.float16))
        q, s = _quantize_q8_g32(w_f32)
        self.add(f"{prefix}.q8", q)
        self.add(f"{prefix}.q8_s", s)
        if include_fp32:
            self.add(f"{prefix}.f32", w_f32.astype(np.float32))


def pack_moonshine_weights(
    model_dir: str | pathlib.Path,
    out_path: str | pathlib.Path,
    include_fp32_dec: bool = False,
    force: bool = False,
) -> pathlib.Path:
    model_dir = pathlib.Path(model_dir)
    out_path = pathlib.Path(out_path)
    st_path = model_dir / "model.safetensors"
    cfg_path = model_dir / "config.json"

    st_stat = st_path.stat()
    sig = hashlib.sha256(
        f"{st_path.resolve()}:{st_stat.st_size}:{st_stat.st_mtime_ns}:{PACK_VERSION}:f32={int(include_fp32_dec)}".encode()
    ).hexdigest()[:16]
    json_path = pathlib.Path(str(out_path) + ".json")
    if not force and out_path.exists() and json_path.exists():
        try:
            old = json.loads(json_path.read_text(encoding="utf-8"))
            if (
                isinstance(old, dict)
                and old.get("signature") == sig
                and out_path.is_file()
                and type(tb := old.get("total_bytes", 1)) is int
                and 0 <= tb <= out_path.stat().st_size
            ):
                return out_path
        except (OSError, ValueError, KeyError, TypeError):
            pass

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    D = int(cfg["hidden_size"])
    inter_size = int(cfg["intermediate_size"])
    n_enc = int(cfg["encoder_num_hidden_layers"])
    n_dec = int(cfg["decoder_num_hidden_layers"])
    n_heads = int(cfg["encoder_num_attention_heads"])
    head_dim = D // n_heads
    # Transformers 5 saves both rotary values inside rope_parameters.
    rope = {**cfg, **(cfg.get("rope_parameters") or {})}
    partial_rotary = float(rope.get("partial_rotary_factor", 0.9))
    rotary_dim = int(head_dim * partial_rotary)
    rotary_dim = (rotary_dim // 2) * 2
    rope_theta = float(rope.get("rope_theta", 10000.0))
    vocab_size = int(cfg["vocab_size"])
    bos_id = int(cfg.get("decoder_start_token_id", cfg.get("bos_token_id", 1)))
    eos_id = int(cfg.get("eos_token_id", 2))
    max_pos = int(cfg.get("max_position_embeddings", 194))

    if not (D % 32 == 0 and inter_size % 32 == 0):
        raise ValueError(f"Expected D={D}, inter_size={inter_size} divisible by 32")

    from safetensors import safe_open  # type: ignore[import-not-found]

    wtr = TfwWriter()

    with safe_open(str(st_path), framework="numpy") as st:
        # 1. RoPE inverse frequencies [rotary_dim // 2]
        inv_freq = (
            1.0
            / (
                rope_theta
                ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim)
            )
        ).astype(np.float32)
        wtr.add("rope.inv_freq", inv_freq)

        # 2. Encoder Conv Front-End (raw 16 kHz PCM -> 384x downsampled [T_enc, D])
        # conv1: [D, 1, 127] -> pad to [D, 128] fp32 for vectorized float4 dot
        c1 = _load_f32(st, "model.encoder.conv1.weight")[:, 0, :]  # [D, 127]
        c1_pad = np.zeros((D, 128), dtype=np.float32)
        c1_pad[:, :127] = c1
        wtr.add("enc.conv1_w", c1_pad)
        wtr.add("enc.gn_w", _load_f32(st, "model.encoder.groupnorm.weight"))
        wtr.add("enc.gn_b", _load_f32(st, "model.encoder.groupnorm.bias"))

        # conv2: [2*D, D, 7] -> [2*D, 7*D] fp16 (matches contiguous [k, c_in] im2col window!)
        c2 = _load_f32(st, "model.encoder.conv2.weight")  # [2*D, D, 7]
        c2_mat = np.transpose(c2, (0, 2, 1)).reshape(2 * D, 7 * D)
        wtr.add("enc.conv2_w", c2_mat.astype(np.float16))
        wtr.add("enc.conv2_b", _load_f32(st, "model.encoder.conv2.bias"))

        # conv3: [D, 2*D, 3] -> [D, 3*2*D] fp16
        c3 = _load_f32(st, "model.encoder.conv3.weight")  # [D, 2*D, 3]
        c3_mat = np.transpose(c3, (0, 2, 1)).reshape(D, 3 * 2 * D)
        wtr.add("enc.conv3_w", c3_mat.astype(np.float16))
        wtr.add("enc.conv3_b", _load_f32(st, "model.encoder.conv3.bias"))

        # 3. Encoder Transformer Layers (8L base / 6L tiny)
        for i in range(n_enc):
            p = f"model.encoder.layers.{i}"
            wtr.add(f"enc.l{i}.ln1_w", _load_f32(st, f"{p}.input_layernorm.weight"))
            wq = _load_f32(st, f"{p}.self_attn.q_proj.weight")
            wk = _load_f32(st, f"{p}.self_attn.k_proj.weight")
            wv = _load_f32(st, f"{p}.self_attn.v_proj.weight")
            wtr.add(
                f"enc.l{i}.qkv_w",
                np.concatenate([wq, wk, wv], axis=0).astype(np.float16),
            )
            wtr.add(
                f"enc.l{i}.o_w",
                _load_f32(st, f"{p}.self_attn.o_proj.weight").astype(np.float16),
            )
            wtr.add(
                f"enc.l{i}.ln2_w", _load_f32(st, f"{p}.post_attention_layernorm.weight")
            )
            wtr.add(
                f"enc.l{i}.fc1_w",
                _load_f32(st, f"{p}.mlp.fc1.weight").astype(np.float16),
            )
            wtr.add(f"enc.l{i}.fc1_b", _load_f32(st, f"{p}.mlp.fc1.bias"))
            wtr.add(
                f"enc.l{i}.fc2_w",
                _load_f32(st, f"{p}.mlp.fc2.weight").astype(np.float16),
            )
            wtr.add(f"enc.l{i}.fc2_b", _load_f32(st, f"{p}.mlp.fc2.bias"))

        wtr.add("enc.ln_f_w", _load_f32(st, "model.encoder.layer_norm.weight"))

        # 4. Decoder Embeddings / Tied LM Head [vocab_size, D]
        emb = _load_f32(st, "model.decoder.embed_tokens.weight")  # [32768, D]
        wtr.add("dec.embed.f32", emb)
        wtr.add_dec_mat(
            "dec.embed", emb, include_fp32=False
        )  # f32 already stored above!

        # 5. Decoder Layers (8L base / 6L tiny)
        for i in range(n_dec):
            p = f"model.decoder.layers.{i}"
            wtr.add(f"dec.l{i}.ln1_w", _load_f32(st, f"{p}.input_layernorm.weight"))
            sq = _load_f32(st, f"{p}.self_attn.q_proj.weight")
            sk = _load_f32(st, f"{p}.self_attn.k_proj.weight")
            sv = _load_f32(st, f"{p}.self_attn.v_proj.weight")
            wtr.add_dec_mat(
                f"dec.l{i}.self_qkv",
                np.concatenate([sq, sk, sv], axis=0),
                include_fp32_dec,
            )
            wtr.add_dec_mat(
                f"dec.l{i}.self_o",
                _load_f32(st, f"{p}.self_attn.o_proj.weight"),
                include_fp32_dec,
            )

            wtr.add(
                f"dec.l{i}.ln2_w", _load_f32(st, f"{p}.post_attention_layernorm.weight")
            )
            cq = _load_f32(st, f"{p}.encoder_attn.q_proj.weight")
            ck = _load_f32(st, f"{p}.encoder_attn.k_proj.weight")
            cv = _load_f32(st, f"{p}.encoder_attn.v_proj.weight")
            wtr.add_dec_mat(f"dec.l{i}.cross_q", cq, include_fp32_dec)
            # Cross KV projected ONCE per utterance from enc_out via MPS GEMM: fused [2*D, D] fp16!
            wtr.add(
                f"dec.l{i}.cross_kv_w",
                np.concatenate([ck, cv], axis=0).astype(np.float16),
            )
            wtr.add_dec_mat(
                f"dec.l{i}.cross_o",
                _load_f32(st, f"{p}.encoder_attn.o_proj.weight"),
                include_fp32_dec,
            )

            wtr.add(f"dec.l{i}.ln3_w", _load_f32(st, f"{p}.final_layernorm.weight"))
            # Moonshine DecoderMLP: fc1 -> [up (0..I), gate (I..2I)] -> silu(gate) * up -> fc2
            wtr.add_dec_mat(
                f"dec.l{i}.fc1", _load_f32(st, f"{p}.mlp.fc1.weight"), include_fp32_dec
            )
            wtr.add(f"dec.l{i}.fc1_b", _load_f32(st, f"{p}.mlp.fc1.bias"))
            wtr.add_dec_mat(
                f"dec.l{i}.fc2", _load_f32(st, f"{p}.mlp.fc2.weight"), include_fp32_dec
            )
            wtr.add(f"dec.l{i}.fc2_b", _load_f32(st, f"{p}.mlp.fc2.bias"))

        wtr.add("dec.norm_w", _load_f32(st, "model.decoder.norm.weight"))

    meta = {
        "format": "tinyfused_moonshine_v1",
        "signature": sig,
        "model_name": model_dir.name,
        "hidden_size": D,
        "intermediate_size": inter_size,
        "n_enc_layers": n_enc,
        "n_dec_layers": n_dec,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "rope_theta": rope_theta,
        "vocab_size": vocab_size,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "max_position_embeddings": max_pos,
        "has_fp32_dec": include_fp32_dec,
    }
    wtr.write(out_path, meta)
    return out_path


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python pack_moonshine_weights.py <model_dir> <out.tfw> [--fp32]")
        sys.exit(2)
    inc_f32 = "--fp32" in sys.argv[3:]
    out = pack_moonshine_weights(
        sys.argv[1], sys.argv[2], include_fp32_dec=inc_f32, force=True
    )
    meta = json.loads(pathlib.Path(str(out) + ".json").read_text(encoding="utf-8"))
    print(
        f"Packed {out} ({meta['total_bytes'] / 1e6:.2f} MB, {len(meta['offsets'])} tensors)"
    )
    print(
        f"  D={meta['hidden_size']}, I={meta['intermediate_size']}, enc={meta['n_enc_layers']}L, dec={meta['n_dec_layers']}L, H={meta['n_heads']}, hd={meta['head_dim']}, rope={meta['rotary_dim']}, fp32_dec={meta['has_fp32_dec']}"
    )
