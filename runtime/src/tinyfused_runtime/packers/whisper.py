#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Zero-copy 16 KB page-aligned .tfw weight packer for bare-Metal Whisper.

Supports four weight sources seamlessly:
  1. CTranslate2 faster-whisper directory / model.bin (ZERO torch/CT2/MLX needed!)
  2. MLX weights.npz + config.json (ZERO torch/MLX needed!)
  3. HuggingFace model.safetensors + config.json (safetensors + numpy only)
  4. OpenAI Whisper PyTorch checkpoint (.pt, e.g. small.pt in whisper's download root)

Packs encoder weights in FP16 (for Apple MPSMatrixMultiplication), decoder weights
in BOTH FP16 and group-32 Q8 (q8_g32) + optional Q4 (q4_g32) for MLP, plus exact
Whisper periodic Hann window, Slaney Mel filterbank, and 20x20 Cooley-Tukey 400-pt
DFT tables into a single 16 KB aligned binary blob + JSON index.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from ._common import quantize_q8_g32 as _q8_g32
from ._tfw import atomic_tfw_output, atomic_write_text


def quantize_q8_g32(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _q8_g32(w, zero_scale=0.0)  # type: ignore[import-not-found]


# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "tfw-v3"


def mel_filters_whisper(
    sr: int = 16000, n_fft: int = 400, n_mels: int = 80
) -> np.ndarray:
    """Exact Slaney-normalized Whisper mel filterbank [n_mels, n_fft//2 + 1] float32.
    Matches openai-whisper and faster-whisper to < 2.5e-9 max abs error.
    """
    f_min = 0.0
    f_max = sr / 2.0
    n_freqs = n_fft // 2 + 1

    # Slaney mel scale
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freqs: Any) -> np.ndarray:
        freqs = np.asarray(freqs, dtype=np.float64)
        mels = (freqs - f_min) / f_sp
        log_t = freqs >= min_log_hz
        mels = np.where(
            log_t,
            min_log_mel + np.log(np.maximum(freqs, 1e-30) / min_log_hz) / logstep,
            mels,
        )
        return mels

    def mel_to_hz(mels: Any) -> np.ndarray:
        mels = np.asarray(mels, dtype=np.float64)
        freqs = f_min + f_sp * mels
        log_t = mels >= min_log_mel
        freqs = np.where(
            log_t, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs
        )
        return freqs

    all_freqs = np.linspace(0.0, f_max, n_freqs, dtype=np.float64)
    m_min = hz_to_mel(f_min)
    m_max = hz_to_mel(f_max)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = np.diff(f_pts)

    slopes = f_pts[None, :] - all_freqs[:, None]
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes)).T  # [n_mels, n_freqs]

    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb *= enorm[:, None]
    return fb.astype(np.float32)


def sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> np.ndarray:
    """Exact OpenAI Whisper sinusoidal positional embeddings [length, channels] float32."""
    if channels % 2 != 0:
        raise ValueError("check failed: channels % 2 == 0")
    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = np.exp(
        -log_timescale_increment * np.arange(channels // 2, dtype=np.float64)
    )
    scaled_time = np.arange(length, dtype=np.float64)[:, None] * inv_timescales[None, :]
    return np.concatenate([np.sin(scaled_time), np.cos(scaled_time)], axis=1).astype(
        np.float32
    )


def quantize_q4_g32(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 4-bit quantization (offset +8, 2 nibbles/byte) with FP16 scales."""
    w32 = np.asarray(w, dtype=np.float32)
    rows, cols = w32.shape
    if cols % 32 != 0:
        raise ValueError(f"Q4_g32 requires cols % 32 == 0, got {w32.shape}")
    g = w32.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(g), axis=2)
    scales = (amax / 7.0).astype(np.float16)
    # A scale that is 0 after the fp16 cast belongs to an all-zero (or
    # sub-fp16) group: quantize it to 0 instead of dividing by 0.
    s32 = np.where(scales == 0, 1.0, scales.astype(np.float32))[..., None]
    q = np.clip(np.rint(g / s32), -7, 7).astype(np.int32).reshape(rows, cols) + 8
    lo = q[:, 0::2].astype(np.uint8)
    hi = q[:, 1::2].astype(np.uint8)
    packed = (lo | (hi << 4)).astype(np.uint8)
    return packed, scales


def load_ct2_bin(
    model_dir_or_bin: Path,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Pure Python + NumPy CTranslate2 Whisper model.bin reader."""
    bin_path = (
        model_dir_or_bin / "model.bin"
        if model_dir_or_bin.is_dir()
        else model_dir_or_bin
    )
    raw_vars: Dict[str, np.ndarray] = {}
    with open(bin_path, "rb") as f:
        version = struct.unpack("<I", f.read(4))[0]
        spec_len = struct.unpack("<H", f.read(2))[0]
        _spec = f.read(spec_len).decode().rstrip("\x00")
        _spec_rev = struct.unpack("<I", f.read(4))[0]
        num_vars = struct.unpack("<I", f.read(4))[0]
        for _ in range(num_vars):
            nlen = struct.unpack("<H", f.read(2))[0]
            name = f.read(nlen).decode().rstrip("\x00")
            rank = struct.unpack("<B", f.read(1))[0]
            dims = struct.unpack(f"<{rank}I", f.read(4 * rank))
            if version >= 4:
                dtype = struct.unpack("<B", f.read(1))[0]
                nbytes = struct.unpack("<I", f.read(4))[0]
            else:
                item_size = struct.unpack("<B", f.read(1))[0]
                num_items = struct.unpack("<I", f.read(4))[0]
                dtype = {4: 0, 1: 1, 2: 4}.get(item_size, 0)
                nbytes = item_size * num_items
            buf = f.read(nbytes)
            if dtype == 0:
                arr = np.frombuffer(buf, dtype=np.float32).reshape(dims)
            elif dtype == 4:
                arr = np.frombuffer(buf, dtype=np.float16).reshape(dims)
            elif dtype == 1:
                arr = np.frombuffer(buf, dtype=np.int8).reshape(dims)
            elif dtype == 2:
                arr = np.frombuffer(buf, dtype=np.int16).reshape(dims)
            elif dtype == 3:
                arr = np.frombuffer(buf, dtype=np.int32).reshape(dims)
            elif dtype == 5:
                # bfloat16 -> float32
                u16 = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
                arr = u16.view(np.float32).reshape(dims)
            else:
                raise ValueError(f"Unsupported CT2 dtype {dtype} for {name}")
            raw_vars[name] = arr.copy()

    def dequant_ct2(prefix: str) -> np.ndarray:
        w = raw_vars[prefix + "/weight"]
        if (prefix + "/weight_scale") in raw_vars:
            sc = raw_vars[prefix + "/weight_scale"].astype(np.float32)
            return w.astype(np.float32) / sc[:, None]
        return w.astype(np.float32)

    # Infer dimensions
    c1_w = raw_vars["encoder/conv1/weight"]  # [D, n_mels, 3]
    D, n_mels, _ = c1_w.shape
    n_audio_ctx = raw_vars["encoder/position_encodings/encodings"].shape[0]
    n_audio_head = int(raw_vars["encoder/num_heads"].item())
    n_text_ctx = raw_vars["decoder/position_encodings/encodings"].shape[0]
    n_text_head = int(raw_vars["decoder/num_heads"].item())
    n_vocab = raw_vars["decoder/embeddings/weight"].shape[0]
    d_ff = raw_vars["encoder/layer_0/ffn/linear_0/weight"].shape[0]

    n_enc = 0
    while f"encoder/layer_{n_enc}/self_attention/linear_0/weight" in raw_vars:
        n_enc += 1
    n_dec = 0
    while f"decoder/layer_{n_dec}/self_attention/linear_0/weight" in raw_vars:
        n_dec += 1

    cfg = {
        "n_mels": int(n_mels),
        "n_audio_ctx": int(n_audio_ctx),
        "n_audio_state": int(D),
        "n_audio_head": int(n_audio_head),
        "n_audio_layer": int(n_enc),
        "n_vocab": int(n_vocab),
        "n_text_ctx": int(n_text_ctx),
        "n_text_state": int(D),
        "n_text_head": int(n_text_head),
        "n_text_layer": int(n_dec),
        "d_head": int(D // n_audio_head),
        "d_ff": int(d_ff),
        "act_type": 0,  # 0=gelu_exact, 1=gelu_tanh, 2=silu, 3=swiglu
        "pos_type": 0,  # 0=abs_pos, 1=rope
        "norm_type": 0,  # 0=layernorm, 1=rmsnorm
        "eps": 1e-5,
    }

    t: Dict[str, np.ndarray] = {}
    t["enc.conv1.w"] = (
        raw_vars["encoder/conv1/weight"]
        .astype(np.float32)
        .transpose(0, 2, 1)
        .reshape(D, 3 * n_mels)
    )
    t["enc.conv1.b"] = raw_vars["encoder/conv1/bias"].astype(np.float32)
    t["enc.conv2.w"] = (
        raw_vars["encoder/conv2/weight"]
        .astype(np.float32)
        .transpose(0, 2, 1)
        .reshape(D, 3 * D)
    )
    t["enc.conv2.b"] = raw_vars["encoder/conv2/bias"].astype(np.float32)
    t["enc.pos_emb"] = raw_vars["encoder/position_encodings/encodings"].astype(
        np.float32
    )
    t["enc.ln_post.w"] = raw_vars["encoder/layer_norm/gamma"].astype(np.float32)
    t["enc.ln_post.b"] = raw_vars["encoder/layer_norm/beta"].astype(np.float32)

    for i in range(n_enc):
        p = f"encoder/layer_{i}"
        t[f"enc.L{i}.attn_ln.w"] = raw_vars[
            f"{p}/self_attention/layer_norm/gamma"
        ].astype(np.float32)
        t[f"enc.L{i}.attn_ln.b"] = raw_vars[
            f"{p}/self_attention/layer_norm/beta"
        ].astype(np.float32)
        t[f"enc.L{i}.qkv.w"] = dequant_ct2(f"{p}/self_attention/linear_0")
        t[f"enc.L{i}.qkv.b"] = raw_vars[f"{p}/self_attention/linear_0/bias"].astype(
            np.float32
        )
        t[f"enc.L{i}.out.w"] = dequant_ct2(f"{p}/self_attention/linear_1")
        t[f"enc.L{i}.out.b"] = raw_vars[f"{p}/self_attention/linear_1/bias"].astype(
            np.float32
        )
        t[f"enc.L{i}.mlp_ln.w"] = raw_vars[f"{p}/ffn/layer_norm/gamma"].astype(
            np.float32
        )
        t[f"enc.L{i}.mlp_ln.b"] = raw_vars[f"{p}/ffn/layer_norm/beta"].astype(
            np.float32
        )
        t[f"enc.L{i}.fc1.w"] = dequant_ct2(f"{p}/ffn/linear_0")
        t[f"enc.L{i}.fc1.b"] = raw_vars[f"{p}/ffn/linear_0/bias"].astype(np.float32)
        t[f"enc.L{i}.fc2.w"] = dequant_ct2(f"{p}/ffn/linear_1")
        t[f"enc.L{i}.fc2.b"] = raw_vars[f"{p}/ffn/linear_1/bias"].astype(np.float32)

    t["dec.tok_emb"] = raw_vars["decoder/embeddings/weight"].astype(np.float32)
    t["dec.pos_emb"] = raw_vars["decoder/position_encodings/encodings"].astype(
        np.float32
    )
    t["dec.ln.w"] = raw_vars["decoder/layer_norm/gamma"].astype(np.float32)
    t["dec.ln.b"] = raw_vars["decoder/layer_norm/beta"].astype(np.float32)

    for layer_idx in range(n_dec):
        p = f"decoder/layer_{layer_idx}"
        t[f"dec.L{layer_idx}.sa_ln.w"] = raw_vars[
            f"{p}/self_attention/layer_norm/gamma"
        ].astype(np.float32)
        t[f"dec.L{layer_idx}.sa_ln.b"] = raw_vars[
            f"{p}/self_attention/layer_norm/beta"
        ].astype(np.float32)
        t[f"dec.L{layer_idx}.sa_qkv.w"] = dequant_ct2(f"{p}/self_attention/linear_0")
        t[f"dec.L{layer_idx}.sa_qkv.b"] = raw_vars[
            f"{p}/self_attention/linear_0/bias"
        ].astype(np.float32)
        t[f"dec.L{layer_idx}.sa_out.w"] = dequant_ct2(f"{p}/self_attention/linear_1")
        t[f"dec.L{layer_idx}.sa_out.b"] = raw_vars[
            f"{p}/self_attention/linear_1/bias"
        ].astype(np.float32)

        t[f"dec.L{layer_idx}.xa_ln.w"] = raw_vars[
            f"{p}/attention/layer_norm/gamma"
        ].astype(np.float32)
        t[f"dec.L{layer_idx}.xa_ln.b"] = raw_vars[
            f"{p}/attention/layer_norm/beta"
        ].astype(np.float32)
        t[f"dec.L{layer_idx}.xa_q.w"] = dequant_ct2(f"{p}/attention/linear_0")
        t[f"dec.L{layer_idx}.xa_q.b"] = raw_vars[f"{p}/attention/linear_0/bias"].astype(
            np.float32
        )
        t[f"dec.L{layer_idx}.xa_kv.w"] = dequant_ct2(f"{p}/attention/linear_1")
        t[f"dec.L{layer_idx}.xa_kv.b"] = raw_vars[
            f"{p}/attention/linear_1/bias"
        ].astype(np.float32)
        t[f"dec.L{layer_idx}.xa_out.w"] = dequant_ct2(f"{p}/attention/linear_2")
        t[f"dec.L{layer_idx}.xa_out.b"] = raw_vars[
            f"{p}/attention/linear_2/bias"
        ].astype(np.float32)

        t[f"dec.L{layer_idx}.mlp_ln.w"] = raw_vars[f"{p}/ffn/layer_norm/gamma"].astype(
            np.float32
        )
        t[f"dec.L{layer_idx}.mlp_ln.b"] = raw_vars[f"{p}/ffn/layer_norm/beta"].astype(
            np.float32
        )
        t[f"dec.L{layer_idx}.fc1.w"] = dequant_ct2(f"{p}/ffn/linear_0")
        t[f"dec.L{layer_idx}.fc1.b"] = raw_vars[f"{p}/ffn/linear_0/bias"].astype(
            np.float32
        )
        t[f"dec.L{layer_idx}.fc2.w"] = dequant_ct2(f"{p}/ffn/linear_1")
        t[f"dec.L{layer_idx}.fc2.b"] = raw_vars[f"{p}/ffn/linear_1/bias"].astype(
            np.float32
        )

    return cfg, t


def load_openai_pt(pt_path: Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load standard openai-whisper .pt checkpoint."""
    import torch  # type: ignore[import-not-found]

    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    dims = ckpt["dims"]
    sd = ckpt["model_state_dict"]

    def g(k: str) -> np.ndarray:
        return sd[k].detach().float().numpy()

    D = int(dims["n_audio_state"])
    n_mels = int(dims["n_mels"])
    n_audio_ctx = int(dims["n_audio_ctx"])
    n_enc = int(dims["n_audio_layer"])
    n_dec = int(dims["n_text_layer"])
    d_ff = int(sd["encoder.blocks.0.mlp.0.weight"].shape[0])

    cfg = {
        "n_mels": n_mels,
        "n_audio_ctx": n_audio_ctx,
        "n_audio_state": D,
        "n_audio_head": int(dims["n_audio_head"]),
        "n_audio_layer": n_enc,
        "n_vocab": int(dims["n_vocab"]),
        "n_text_ctx": int(dims["n_text_ctx"]),
        "n_text_state": int(dims["n_text_state"]),
        "n_text_head": int(dims["n_text_head"]),
        "n_text_layer": n_dec,
        "d_head": int(D // int(dims["n_audio_head"])),
        "d_ff": d_ff,
        "act_type": 0,
        "pos_type": 0,
        "norm_type": 0,
        "eps": 1e-5,
    }

    zeros_d = np.zeros(D, dtype=np.float32)
    t: Dict[str, np.ndarray] = {}
    t["enc.conv1.w"] = (
        g("encoder.conv1.weight").transpose(0, 2, 1).reshape(D, 3 * n_mels)
    )
    t["enc.conv1.b"] = g("encoder.conv1.bias")
    t["enc.conv2.w"] = g("encoder.conv2.weight").transpose(0, 2, 1).reshape(D, 3 * D)
    t["enc.conv2.b"] = g("encoder.conv2.bias")
    t["enc.pos_emb"] = (
        g("encoder.positional_embedding")
        if "encoder.positional_embedding" in sd
        else sinusoids(n_audio_ctx, D)
    )
    t["enc.ln_post.w"] = g("encoder.ln_post.weight")
    t["enc.ln_post.b"] = g("encoder.ln_post.bias")

    for i in range(n_enc):
        p = f"encoder.blocks.{i}"
        t[f"enc.L{i}.attn_ln.w"] = g(f"{p}.attn_ln.weight")
        t[f"enc.L{i}.attn_ln.b"] = g(f"{p}.attn_ln.bias")
        t[f"enc.L{i}.qkv.w"] = np.concatenate(
            [
                g(f"{p}.attn.query.weight"),
                g(f"{p}.attn.key.weight"),
                g(f"{p}.attn.value.weight"),
            ],
            axis=0,
        )
        t[f"enc.L{i}.qkv.b"] = np.concatenate(
            [g(f"{p}.attn.query.bias"), zeros_d, g(f"{p}.attn.value.bias")], axis=0
        )
        t[f"enc.L{i}.out.w"] = g(f"{p}.attn.out.weight")
        t[f"enc.L{i}.out.b"] = g(f"{p}.attn.out.bias")
        t[f"enc.L{i}.mlp_ln.w"] = g(f"{p}.mlp_ln.weight")
        t[f"enc.L{i}.mlp_ln.b"] = g(f"{p}.mlp_ln.bias")
        t[f"enc.L{i}.fc1.w"] = g(f"{p}.mlp.0.weight")
        t[f"enc.L{i}.fc1.b"] = g(f"{p}.mlp.0.bias")
        t[f"enc.L{i}.fc2.w"] = g(f"{p}.mlp.2.weight")
        t[f"enc.L{i}.fc2.b"] = g(f"{p}.mlp.2.bias")

    t["dec.tok_emb"] = g("decoder.token_embedding.weight")
    t["dec.pos_emb"] = g("decoder.positional_embedding")
    t["dec.ln.w"] = g("decoder.ln.weight")
    t["dec.ln.b"] = g("decoder.ln.bias")

    for layer_idx in range(n_dec):
        p = f"decoder.blocks.{layer_idx}"
        t[f"dec.L{layer_idx}.sa_ln.w"] = g(f"{p}.attn_ln.weight")
        t[f"dec.L{layer_idx}.sa_ln.b"] = g(f"{p}.attn_ln.bias")
        t[f"dec.L{layer_idx}.sa_qkv.w"] = np.concatenate(
            [
                g(f"{p}.attn.query.weight"),
                g(f"{p}.attn.key.weight"),
                g(f"{p}.attn.value.weight"),
            ],
            axis=0,
        )
        t[f"dec.L{layer_idx}.sa_qkv.b"] = np.concatenate(
            [g(f"{p}.attn.query.bias"), zeros_d, g(f"{p}.attn.value.bias")], axis=0
        )
        t[f"dec.L{layer_idx}.sa_out.w"] = g(f"{p}.attn.out.weight")
        t[f"dec.L{layer_idx}.sa_out.b"] = g(f"{p}.attn.out.bias")

        t[f"dec.L{layer_idx}.xa_ln.w"] = g(f"{p}.cross_attn_ln.weight")
        t[f"dec.L{layer_idx}.xa_ln.b"] = g(f"{p}.cross_attn_ln.bias")
        t[f"dec.L{layer_idx}.xa_q.w"] = g(f"{p}.cross_attn.query.weight")
        t[f"dec.L{layer_idx}.xa_q.b"] = g(f"{p}.cross_attn.query.bias")
        t[f"dec.L{layer_idx}.xa_kv.w"] = np.concatenate(
            [g(f"{p}.cross_attn.key.weight"), g(f"{p}.cross_attn.value.weight")], axis=0
        )
        t[f"dec.L{layer_idx}.xa_kv.b"] = np.concatenate(
            [zeros_d, g(f"{p}.cross_attn.value.bias")], axis=0
        )
        t[f"dec.L{layer_idx}.xa_out.w"] = g(f"{p}.cross_attn.out.weight")
        t[f"dec.L{layer_idx}.xa_out.b"] = g(f"{p}.cross_attn.out.bias")

        t[f"dec.L{layer_idx}.mlp_ln.w"] = g(f"{p}.mlp_ln.weight")
        t[f"dec.L{layer_idx}.mlp_ln.b"] = g(f"{p}.mlp_ln.bias")
        t[f"dec.L{layer_idx}.fc1.w"] = g(f"{p}.mlp.0.weight")
        t[f"dec.L{layer_idx}.fc1.b"] = g(f"{p}.mlp.0.bias")
        t[f"dec.L{layer_idx}.fc2.w"] = g(f"{p}.mlp.2.weight")
        t[f"dec.L{layer_idx}.fc2.b"] = g(f"{p}.mlp.2.bias")

    return cfg, t


def load_mlx_or_hf(model_dir: Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load MLX weights.npz or HuggingFace model.safetensors (+ config.json)."""
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    npz_path = model_dir / "weights.npz"
    sf_path = model_dir / "model.safetensors"
    if npz_path.exists():
        sd = dict(np.load(npz_path))
        is_hf = False
    elif sf_path.exists():
        from safetensors.numpy import load_file  # type: ignore[import-not-found]

        sd = load_file(str(sf_path))
        is_hf = any(k.startswith("model.encoder.") for k in sd.keys())
    else:
        raise FileNotFoundError(f"No weights.npz or model.safetensors in {model_dir}")

    def g(k: str) -> np.ndarray:
        return np.asarray(sd[k], dtype=np.float32)

    if not is_hf:
        # MLX layout (same names as openai-whisper except mlp1/mlp2 and conv [D, 3, C])
        D = int(cfg_raw["n_audio_state"])
        n_mels = int(cfg_raw["n_mels"])
        n_audio_ctx = int(cfg_raw["n_audio_ctx"])
        n_enc = int(cfg_raw["n_audio_layer"])
        n_dec = int(cfg_raw["n_text_layer"])
        d_ff = int(sd["encoder.blocks.0.mlp1.weight"].shape[0])
        cfg = {
            "n_mels": n_mels,
            "n_audio_ctx": n_audio_ctx,
            "n_audio_state": D,
            "n_audio_head": int(cfg_raw["n_audio_head"]),
            "n_audio_layer": n_enc,
            "n_vocab": int(cfg_raw["n_vocab"]),
            "n_text_ctx": int(cfg_raw["n_text_ctx"]),
            "n_text_state": int(cfg_raw["n_text_state"]),
            "n_text_head": int(cfg_raw["n_text_head"]),
            "n_text_layer": n_dec,
            "d_head": int(D // int(cfg_raw["n_audio_head"])),
            "d_ff": d_ff,
            "act_type": 0,
            "pos_type": 0,
            "norm_type": 0,
            "eps": 1e-5,
        }
        zeros_d = np.zeros(D, dtype=np.float32)
        t: Dict[str, np.ndarray] = {}
        c1 = g("encoder.conv1.weight")
        t["enc.conv1.w"] = (
            c1.reshape(D, 3 * n_mels)
            if c1.shape[1] == 3
            else c1.transpose(0, 2, 1).reshape(D, 3 * n_mels)
        )
        t["enc.conv1.b"] = g("encoder.conv1.bias")
        c2 = g("encoder.conv2.weight")
        t["enc.conv2.w"] = (
            c2.reshape(D, 3 * D)
            if c2.shape[1] == 3
            else c2.transpose(0, 2, 1).reshape(D, 3 * D)
        )
        t["enc.conv2.b"] = g("encoder.conv2.bias")
        t["enc.pos_emb"] = (
            g("encoder.positional_embedding")
            if "encoder.positional_embedding" in sd
            else sinusoids(n_audio_ctx, D)
        )
        t["enc.ln_post.w"] = g("encoder.ln_post.weight")
        t["enc.ln_post.b"] = g("encoder.ln_post.bias")
        for i in range(n_enc):
            p = f"encoder.blocks.{i}"
            t[f"enc.L{i}.attn_ln.w"] = g(f"{p}.attn_ln.weight")
            t[f"enc.L{i}.attn_ln.b"] = g(f"{p}.attn_ln.bias")
            t[f"enc.L{i}.qkv.w"] = np.concatenate(
                [
                    g(f"{p}.attn.query.weight"),
                    g(f"{p}.attn.key.weight"),
                    g(f"{p}.attn.value.weight"),
                ],
                axis=0,
            )
            t[f"enc.L{i}.qkv.b"] = np.concatenate(
                [g(f"{p}.attn.query.bias"), zeros_d, g(f"{p}.attn.value.bias")], axis=0
            )
            t[f"enc.L{i}.out.w"] = g(f"{p}.attn.out.weight")
            t[f"enc.L{i}.out.b"] = g(f"{p}.attn.out.bias")
            t[f"enc.L{i}.mlp_ln.w"] = g(f"{p}.mlp_ln.weight")
            t[f"enc.L{i}.mlp_ln.b"] = g(f"{p}.mlp_ln.bias")
            t[f"enc.L{i}.fc1.w"] = g(f"{p}.mlp1.weight")
            t[f"enc.L{i}.fc1.b"] = g(f"{p}.mlp1.bias")
            t[f"enc.L{i}.fc2.w"] = g(f"{p}.mlp2.weight")
            t[f"enc.L{i}.fc2.b"] = g(f"{p}.mlp2.bias")
        t["dec.tok_emb"] = g("decoder.token_embedding.weight")
        t["dec.pos_emb"] = g("decoder.positional_embedding")
        t["dec.ln.w"] = g("decoder.ln.weight")
        t["dec.ln.b"] = g("decoder.ln.bias")
        for layer_idx in range(n_dec):
            p = f"decoder.blocks.{layer_idx}"
            t[f"dec.L{layer_idx}.sa_ln.w"] = g(f"{p}.attn_ln.weight")
            t[f"dec.L{layer_idx}.sa_ln.b"] = g(f"{p}.attn_ln.bias")
            t[f"dec.L{layer_idx}.sa_qkv.w"] = np.concatenate(
                [
                    g(f"{p}.attn.query.weight"),
                    g(f"{p}.attn.key.weight"),
                    g(f"{p}.attn.value.weight"),
                ],
                axis=0,
            )
            t[f"dec.L{layer_idx}.sa_qkv.b"] = np.concatenate(
                [g(f"{p}.attn.query.bias"), zeros_d, g(f"{p}.attn.value.bias")], axis=0
            )
            t[f"dec.L{layer_idx}.sa_out.w"] = g(f"{p}.attn.out.weight")
            t[f"dec.L{layer_idx}.sa_out.b"] = g(f"{p}.attn.out.bias")
            t[f"dec.L{layer_idx}.xa_ln.w"] = g(f"{p}.cross_attn_ln.weight")
            t[f"dec.L{layer_idx}.xa_ln.b"] = g(f"{p}.cross_attn_ln.bias")
            t[f"dec.L{layer_idx}.xa_q.w"] = g(f"{p}.cross_attn.query.weight")
            t[f"dec.L{layer_idx}.xa_q.b"] = g(f"{p}.cross_attn.query.bias")
            t[f"dec.L{layer_idx}.xa_kv.w"] = np.concatenate(
                [g(f"{p}.cross_attn.key.weight"), g(f"{p}.cross_attn.value.weight")],
                axis=0,
            )
            t[f"dec.L{layer_idx}.xa_kv.b"] = np.concatenate(
                [zeros_d, g(f"{p}.cross_attn.value.bias")], axis=0
            )
            t[f"dec.L{layer_idx}.xa_out.w"] = g(f"{p}.cross_attn.out.weight")
            t[f"dec.L{layer_idx}.xa_out.b"] = g(f"{p}.cross_attn.out.bias")
            t[f"dec.L{layer_idx}.mlp_ln.w"] = g(f"{p}.mlp_ln.weight")
            t[f"dec.L{layer_idx}.mlp_ln.b"] = g(f"{p}.mlp_ln.bias")
            t[f"dec.L{layer_idx}.fc1.w"] = g(f"{p}.mlp1.weight")
            t[f"dec.L{layer_idx}.fc1.b"] = g(f"{p}.mlp1.bias")
            t[f"dec.L{layer_idx}.fc2.w"] = g(f"{p}.mlp2.weight")
            t[f"dec.L{layer_idx}.fc2.b"] = g(f"{p}.mlp2.bias")
        return cfg, t
    else:
        # HuggingFace transformers WhisperForConditionalGeneration layout
        D = int(cfg_raw["d_model"])
        n_mels = int(cfg_raw.get("num_mel_bins", 80))
        n_audio_ctx = int(cfg_raw.get("max_source_positions", 1500))
        n_enc = int(cfg_raw["encoder_layers"])
        n_dec = int(cfg_raw["decoder_layers"])
        d_ff = int(cfg_raw["encoder_ffn_dim"])
        cfg = {
            "n_mels": n_mels,
            "n_audio_ctx": n_audio_ctx,
            "n_audio_state": D,
            "n_audio_head": int(cfg_raw["encoder_attention_heads"]),
            "n_audio_layer": n_enc,
            "n_vocab": int(cfg_raw["vocab_size"]),
            "n_text_ctx": int(cfg_raw.get("max_target_positions", 448)),
            "n_text_state": D,
            "n_text_head": int(cfg_raw["decoder_attention_heads"]),
            "n_text_layer": n_dec,
            "d_head": int(D // int(cfg_raw["encoder_attention_heads"])),
            "d_ff": d_ff,
            "act_type": 0,
            "pos_type": 0,
            "norm_type": 0,
            "eps": 1e-5,
        }
        zeros_d = np.zeros(D, dtype=np.float32)
        t = {}
        t["enc.conv1.w"] = (
            g("model.encoder.conv1.weight").transpose(0, 2, 1).reshape(D, 3 * n_mels)
        )
        t["enc.conv1.b"] = g("model.encoder.conv1.bias")
        t["enc.conv2.w"] = (
            g("model.encoder.conv2.weight").transpose(0, 2, 1).reshape(D, 3 * D)
        )
        t["enc.conv2.b"] = g("model.encoder.conv2.bias")
        t["enc.pos_emb"] = g("model.encoder.embed_positions.weight")
        t["enc.ln_post.w"] = g("model.encoder.layer_norm.weight")
        t["enc.ln_post.b"] = g("model.encoder.layer_norm.bias")
        for i in range(n_enc):
            p = f"model.encoder.layers.{i}"
            t[f"enc.L{i}.attn_ln.w"] = g(f"{p}.self_attn_layer_norm.weight")
            t[f"enc.L{i}.attn_ln.b"] = g(f"{p}.self_attn_layer_norm.bias")
            t[f"enc.L{i}.qkv.w"] = np.concatenate(
                [
                    g(f"{p}.self_attn.q_proj.weight"),
                    g(f"{p}.self_attn.k_proj.weight"),
                    g(f"{p}.self_attn.v_proj.weight"),
                ],
                axis=0,
            )
            t[f"enc.L{i}.qkv.b"] = np.concatenate(
                [
                    g(f"{p}.self_attn.q_proj.bias"),
                    zeros_d,
                    g(f"{p}.self_attn.v_proj.bias"),
                ],
                axis=0,
            )
            t[f"enc.L{i}.out.w"] = g(f"{p}.self_attn.out_proj.weight")
            t[f"enc.L{i}.out.b"] = g(f"{p}.self_attn.out_proj.bias")
            t[f"enc.L{i}.mlp_ln.w"] = g(f"{p}.final_layer_norm.weight")
            t[f"enc.L{i}.mlp_ln.b"] = g(f"{p}.final_layer_norm.bias")
            t[f"enc.L{i}.fc1.w"] = g(f"{p}.fc1.weight")
            t[f"enc.L{i}.fc1.b"] = g(f"{p}.fc1.bias")
            t[f"enc.L{i}.fc2.w"] = g(f"{p}.fc2.weight")
            t[f"enc.L{i}.fc2.b"] = g(f"{p}.fc2.bias")
        t["dec.tok_emb"] = g("model.decoder.embed_tokens.weight")
        t["dec.pos_emb"] = g("model.decoder.embed_positions.weight")
        t["dec.ln.w"] = g("model.decoder.layer_norm.weight")
        t["dec.ln.b"] = g("model.decoder.layer_norm.bias")
        for layer_idx in range(n_dec):
            p = f"model.decoder.layers.{layer_idx}"
            t[f"dec.L{layer_idx}.sa_ln.w"] = g(f"{p}.self_attn_layer_norm.weight")
            t[f"dec.L{layer_idx}.sa_ln.b"] = g(f"{p}.self_attn_layer_norm.bias")
            t[f"dec.L{layer_idx}.sa_qkv.w"] = np.concatenate(
                [
                    g(f"{p}.self_attn.q_proj.weight"),
                    g(f"{p}.self_attn.k_proj.weight"),
                    g(f"{p}.self_attn.v_proj.weight"),
                ],
                axis=0,
            )
            t[f"dec.L{layer_idx}.sa_qkv.b"] = np.concatenate(
                [
                    g(f"{p}.self_attn.q_proj.bias"),
                    zeros_d,
                    g(f"{p}.self_attn.v_proj.bias"),
                ],
                axis=0,
            )
            t[f"dec.L{layer_idx}.sa_out.w"] = g(f"{p}.self_attn.out_proj.weight")
            t[f"dec.L{layer_idx}.sa_out.b"] = g(f"{p}.self_attn.out_proj.bias")
            t[f"dec.L{layer_idx}.xa_ln.w"] = g(f"{p}.encoder_attn_layer_norm.weight")
            t[f"dec.L{layer_idx}.xa_ln.b"] = g(f"{p}.encoder_attn_layer_norm.bias")
            t[f"dec.L{layer_idx}.xa_q.w"] = g(f"{p}.encoder_attn.q_proj.weight")
            t[f"dec.L{layer_idx}.xa_q.b"] = g(f"{p}.encoder_attn.q_proj.bias")
            t[f"dec.L{layer_idx}.xa_kv.w"] = np.concatenate(
                [
                    g(f"{p}.encoder_attn.k_proj.weight"),
                    g(f"{p}.encoder_attn.v_proj.weight"),
                ],
                axis=0,
            )
            t[f"dec.L{layer_idx}.xa_kv.b"] = np.concatenate(
                [zeros_d, g(f"{p}.encoder_attn.v_proj.bias")], axis=0
            )
            t[f"dec.L{layer_idx}.xa_out.w"] = g(f"{p}.encoder_attn.out_proj.weight")
            t[f"dec.L{layer_idx}.xa_out.b"] = g(f"{p}.encoder_attn.out_proj.bias")
            t[f"dec.L{layer_idx}.mlp_ln.w"] = g(f"{p}.final_layer_norm.weight")
            t[f"dec.L{layer_idx}.mlp_ln.b"] = g(f"{p}.final_layer_norm.bias")
            t[f"dec.L{layer_idx}.fc1.w"] = g(f"{p}.fc1.weight")
            t[f"dec.L{layer_idx}.fc1.b"] = g(f"{p}.fc1.bias")
            t[f"dec.L{layer_idx}.fc2.w"] = g(f"{p}.fc2.weight")
            t[f"dec.L{layer_idx}.fc2.b"] = g(f"{p}.fc2.bias")
        return cfg, t


_WHISPER_ENC_SUFFIXES: tuple[tuple[str, Any], ...] = (
    ("attn_ln.w", np.float32),
    ("attn_ln.b", np.float32),
    ("qkv.w", np.float16),
    ("qkv.b", np.float32),
    ("out.w", np.float16),
    ("out.b", np.float32),
    ("mlp_ln.w", np.float32),
    ("mlp_ln.b", np.float32),
    ("fc1.w", np.float16),
    ("fc1.b", np.float32),
    ("fc2.w", np.float16),
    ("fc2.b", np.float32),
)
_WHISPER_DEC_F32_SUFFIXES: tuple[str, ...] = (
    "sa_ln.w",
    "sa_ln.b",
    "sa_qkv.b",
    "sa_out.b",
    "xa_ln.w",
    "xa_ln.b",
    "xa_q.b",
    "xa_kv.b",
    "xa_out.b",
    "mlp_ln.w",
    "mlp_ln.b",
    "fc1.b",
    "fc2.b",
)


def _load_whisper_source(
    src: Path,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], str]:
    if src.is_file() and src.suffix == ".pt":
        cfg, tensors = load_openai_pt(src)
        return cfg, tensors, "openai-pt"
    if (src.is_dir() and (src / "model.bin").exists()) or (
        src.is_file() and src.name == "model.bin"
    ):
        cfg, tensors = load_ct2_bin(src)
        return cfg, tensors, "ctranslate2"
    if src.is_dir() and (
        (src / "weights.npz").exists() or (src / "model.safetensors").exists()
    ):
        cfg, tensors = load_mlx_or_hf(src)
        return cfg, tensors, "mlx-or-hf"
    raise ValueError(f"Unrecognized Whisper weight source: {src}")


def _build_whisper_frontend_and_enc(
    cfg: Dict[str, Any], tensors: Dict[str, np.ndarray]
) -> list[tuple[str, np.ndarray]]:
    hann = np.hanning(401)[:-1].astype(np.float32)  # periodic Hann(400)
    mel_fb = mel_filters_whisper(16000, 400, cfg["n_mels"])  # [n_mels, 201]

    # 20x20 Cooley-Tukey 400-pt DFT tables
    idx = np.arange(20, dtype=np.float64)
    ang20 = -2.0 * np.pi * np.outer(idx, idx) / 20.0
    ang400 = -2.0 * np.pi * np.outer(idx, idx) / 400.0

    packed_items: list[tuple[str, np.ndarray]] = [
        ("audio.hann", hann),
        ("audio.mel_fb", mel_fb),
        ("audio.dft20_cos", np.cos(ang20).astype(np.float32)),
        ("audio.dft20_sin", np.sin(ang20).astype(np.float32)),
        ("audio.tw400_cos", np.cos(ang400).astype(np.float32)),
        ("audio.tw400_sin", np.sin(ang400).astype(np.float32)),
        ("enc.conv1.w", tensors["enc.conv1.w"].astype(np.float16)),
        ("enc.conv1.b", tensors["enc.conv1.b"].astype(np.float32)),
        ("enc.conv2.w", tensors["enc.conv2.w"].astype(np.float16)),
        ("enc.conv2.b", tensors["enc.conv2.b"].astype(np.float32)),
        ("enc.pos_emb", tensors["enc.pos_emb"].astype(np.float32)),
        ("enc.ln_post.w", tensors["enc.ln_post.w"].astype(np.float32)),
        ("enc.ln_post.b", tensors["enc.ln_post.b"].astype(np.float32)),
    ]
    for i in range(cfg["n_audio_layer"]):
        for suf, dt in _WHISPER_ENC_SUFFIXES:
            k = f"enc.L{i}.{suf}"
            packed_items.append((k, tensors[k].astype(dt)))
    return packed_items


def _append_whisper_decoder_items(
    packed_items: list[tuple[str, np.ndarray]],
    cfg: Dict[str, Any],
    tensors: Dict[str, np.ndarray],
    include_q4: bool,
) -> None:
    tok_emb = tensors["dec.tok_emb"]
    tok_q8, tok_s8 = quantize_q8_g32(tok_emb)
    packed_items.extend(
        [
            ("dec.tok_emb.f16", tok_emb.astype(np.float16)),
            ("dec.tok_emb.q8", tok_q8),
            ("dec.tok_emb.s8", tok_s8),
            ("dec.pos_emb", tensors["dec.pos_emb"].astype(np.float32)),
            ("dec.ln.w", tensors["dec.ln.w"].astype(np.float32)),
            ("dec.ln.b", tensors["dec.ln.b"].astype(np.float32)),
        ]
    )
    for layer_idx in range(cfg["n_text_layer"]):
        for suf in _WHISPER_DEC_F32_SUFFIXES:
            k = f"dec.L{layer_idx}.{suf}"
            packed_items.append((k, tensors[k].astype(np.float32)))
        packed_items.append(
            (
                f"dec.L{layer_idx}.xa_kv.f16",
                tensors[f"dec.L{layer_idx}.xa_kv.w"].astype(np.float16),
            )
        )
        for mat in ("sa_qkv", "sa_out", "xa_q", "xa_out", "fc1", "fc2"):
            w = tensors[f"dec.L{layer_idx}.{mat}.w"]
            q8, s8 = quantize_q8_g32(w)
            packed_items.append((f"dec.L{layer_idx}.{mat}.f16", w.astype(np.float16)))
            packed_items.append((f"dec.L{layer_idx}.{mat}.q8", q8))
            packed_items.append((f"dec.L{layer_idx}.{mat}.s8", s8))
            if include_q4 and mat in ("sa_qkv", "sa_out", "fc1", "fc2"):
                q4, s4 = quantize_q4_g32(w)
                packed_items.append((f"dec.L{layer_idx}.{mat}.q4", q4))
                packed_items.append((f"dec.L{layer_idx}.{mat}.s4", s4))


def _write_whisper_tfw(
    out: Path, packed_items: list[tuple[str, np.ndarray]]
) -> tuple[int, Dict[str, int], Dict[str, list[int]], Dict[str, str]]:
    offsets: Dict[str, int] = {}
    shapes: Dict[str, list[int]] = {}
    dtypes: Dict[str, str] = {}
    cur = 0
    with atomic_tfw_output(out) as f:
        for name, arr in packed_items:
            arr_c = np.ascontiguousarray(arr)
            pad = (256 - (cur % 256)) % 256
            if pad:
                f.write(b"\x00" * pad)
                cur += pad
            offsets[name] = cur
            shapes[name] = list(arr_c.shape)
            dtypes[name] = str(arr_c.dtype)
            raw = arr_c.tobytes()
            f.write(raw)
            cur += len(raw)
        tail = (16384 - (cur % 16384)) % 16384
        if tail:
            f.write(b"\x00" * tail)
            cur += tail
    return cur, offsets, shapes, dtypes


def pack_to_tfw(
    source: str | Path, out_tfw: str | Path, include_q4: bool = False
) -> Path:
    """Pack any Whisper checkpoint into 16 KB aligned .tfw + .tfw.json."""
    src = Path(source).expanduser()
    out = Path(out_tfw).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg, tensors, fmt = _load_whisper_source(src)
    packed_items = _build_whisper_frontend_and_enc(cfg, tensors)
    _append_whisper_decoder_items(packed_items, cfg, tensors, include_q4)
    cur, offsets, shapes, dtypes = _write_whisper_tfw(out, packed_items)

    meta = {
        "format": "tfw_whisper_v1",
        "source_format": fmt,
        "has_q4": bool(include_q4),
        "total_bytes": cur,
        "config": cfg,
        "offsets": offsets,
        "shapes": shapes,
        "dtypes": dtypes,
    }
    meta_path = Path(str(out) + ".json")
    atomic_write_text(meta_path, json.dumps(meta, indent=2))
    print(
        f"Packed {fmt} -> {out} ({cur / 1e6:.1f} MB, {len(offsets)} tensors, "
        f"enc={cfg['n_audio_layer']}L/{cfg['n_audio_state']}D/{cfg['n_mels']}mel, "
        f"dec={cfg['n_text_layer']}L/{cfg['n_vocab']}V, q4={include_q4})",
        file=sys.stderr,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pack Whisper weights into bare-Metal .tfw"
    )
    ap.add_argument("source", help="Path to .pt file, CT2 dir/model.bin, or MLX/HF dir")
    ap.add_argument("output", help="Output .tfw path")
    ap.add_argument(
        "--include-q4", action="store_true", help="Also pack Q4_g32 for decoder MLP/SA"
    )
    args = ap.parse_args()
    pack_to_tfw(args.source, args.output, include_q4=args.include_q4)


if __name__ == "__main__":
    main()
