#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-Python/NumPy weight packer for tinyfused Bare-CUDA Cohere Transcribe 2.0 Nano.

Produces the EXACT SAME .tfw + .tfw.json format as tinyfused-metal (100% cross-platform!).
Zero PyTorch / MLX / transformers dependencies!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import time
from typing import Any

import numpy as np

from ._common import (
    quantize_q4_g32 as _quantize_q4_g32,  # type: ignore[import-not-found]
    quantize_q8_g32 as _quantize_q8_g32,
    resolve_hf_safetensors_dir as resolve_hf_dir,
    slaney_mel_filterbank as _slaney_mel_filterbank,
)

from ._tfw import atomic_tfw_output, atomic_write_text, default_cache_dir

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "c2v2"

ALIGN = 256
PAGE_SIZE = 16384


class _Cohere2Builder:
    def __init__(self, enc_quant: str) -> None:
        self.enc_quant = enc_quant
        self.tensors: list[tuple[str, bytes, list[int], str]] = []

    def add(self, name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        self.tensors.append((name, arr.tobytes(), list(arr.shape), str(arr.dtype)))

    def add_enc_mat(self, name: str, w_f32: np.ndarray) -> None:
        if self.enc_quant == "q8":
            q8, s8 = _quantize_q8_g32(w_f32)
            self.add(name, q8)
            self.add(name + ".s", s8)
        else:
            self.add(name, w_f32.astype(np.float16))

    def add_dec_mat(self, name: str, w_f32: np.ndarray) -> None:
        self.add(name + ".f16", w_f32.astype(np.float16))
        q8, s8 = _quantize_q8_g32(w_f32)
        self.add(name + ".q8", q8)
        self.add(name + ".s8", s8)
        q4, s4 = _quantize_q4_g32(w_f32)
        self.add(name + ".q4", q4)
        self.add(name + ".s4", s4)


class _Cohere2Reader:
    def __init__(self, f: Any) -> None:
        self.f = f
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        self.hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        self.data_base = 8 + hdr_len

    def has_key(self, key: str) -> bool:
        return key in self.hdr

    def get_f32(self, key: str) -> np.ndarray:
        info = self.hdr[key]
        dtype = info["dtype"]
        shape = info["shape"]
        s0, s1 = info["data_offsets"]
        self.f.seek(self.data_base + s0)
        raw = self.f.read(s1 - s0)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u16.view(np.float32).reshape(shape).copy()
        if dtype == "F16":
            return (
                np.frombuffer(raw, dtype=np.float16)
                .astype(np.float32)
                .reshape(shape)
                .copy()
            )
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {key}")


def _pack_cohere2_subsampler(
    b: _Cohere2Builder, r: _Cohere2Reader, nemo_style: bool
) -> None:
    pfx = "encoder.pre_encode.conv." if nemo_style else "model.encoder.subsampler.layers."
    out_pfx = "encoder.pre_encode.out." if nemo_style else "model.encoder.subsampler.linear."
    for idx, name, is_pw in (
        (0, "conv0", False),
        (2, "conv2", False),
        (3, "conv3", True),
        (5, "conv5", False),
        (6, "conv6", True),
    ):
        w = r.get_f32(f"{pfx}{idx}.weight")
        w_out = w.reshape(256, 256).astype(np.float16) if is_pw else w.reshape(256, 9)
        b.add(f"pre.{name}.w", w_out)
        b.add(f"pre.{name}.b", r.get_f32(f"{pfx}{idx}.bias"))
    b.add("pre.out.w", r.get_f32(f"{out_pfx}weight").astype(np.float16))
    b.add("pre.out.b", r.get_f32(f"{out_pfx}bias"))


def _pack_cohere2_encoder(
    b: _Cohere2Builder,
    r: _Cohere2Reader,
    nemo_style: bool,
    n_enc_layers: int,
    enc_d: int,
    res_scale: float,
) -> None:
    for i in range(n_enc_layers):
        p = f"encoder.layers.{i}." if nemo_style else f"model.encoder.layers.{i}."
        op = f"E{i}"

        b.add(f"{op}.n_ff1", r.get_f32(p + "norm_feed_forward1.weight"))
        b.add(f"{op}.n_att", r.get_f32(p + "norm_self_att.weight"))
        b.add(f"{op}.n_conv", r.get_f32(p + "norm_conv.weight"))
        b.add(f"{op}.n_ff2", r.get_f32(p + "norm_feed_forward2.weight"))

        for tag, fn in (("ff1", "feed_forward1"), ("ff2", "feed_forward2")):
            gw = r.get_f32(p + f"{fn}.gate_proj.weight")
            uw = r.get_f32(p + f"{fn}.up_proj.weight")
            gb = r.get_f32(p + f"{fn}.gate_proj.bias")
            ub = r.get_f32(p + f"{fn}.up_proj.bias")
            dw = r.get_f32(p + f"{fn}.down_proj.weight")
            db = r.get_f32(p + f"{fn}.down_proj.bias") * res_scale
            b.add_enc_mat(f"{op}.{tag}.gu_w", np.concatenate([gw, uw], axis=0))
            b.add(f"{op}.{tag}.gu_b", np.concatenate([gb, ub], axis=0))
            b.add_enc_mat(f"{op}.{tag}.d_w", dw)
            b.add(f"{op}.{tag}.d_b", db.astype(np.float32))

        q_k, k_k, v_k, o_k = (
            ("linear_q", "linear_k", "linear_v", "linear_out")
            if nemo_style
            else ("q_proj", "k_proj", "v_proj", "o_proj")
        )
        wq = r.get_f32(f"{p}self_attn.{q_k}.weight")
        wk = r.get_f32(f"{p}self_attn.{k_k}.weight")
        wv = r.get_f32(f"{p}self_attn.{v_k}.weight")
        b.add_enc_mat(f"{op}.att.qkv", np.concatenate([wq, wk, wv], axis=0))
        b.add(f"{op}.att.qn", r.get_f32(p + "self_attn.q_norm.weight"))
        b.add(f"{op}.att.kn", r.get_f32(p + "self_attn.k_norm.weight"))
        b.add_enc_mat(f"{op}.att.o_w", r.get_f32(f"{p}self_attn.{o_k}.weight"))
        b.add(f"{op}.att.o_b", r.get_f32(f"{p}self_attn.{o_k}.bias"))

        b.add_enc_mat(
            f"{op}.conv.pw1_w",
            r.get_f32(p + "conv.pointwise_conv1.weight").reshape(2 * enc_d, enc_d),
        )
        b.add(f"{op}.conv.pw1_b", r.get_f32(p + "conv.pointwise_conv1.bias"))

        dw_w = r.get_f32(p + "conv.depthwise_conv.weight").reshape(enc_d, 9)
        dw_b = r.get_f32(p + "conv.depthwise_conv.bias")
        bn_pfx = "conv.batch_norm." if nemo_style else "conv.norm."
        bn_w = r.get_f32(p + bn_pfx + "weight")
        bn_b = r.get_f32(p + bn_pfx + "bias")
        bn_m = r.get_f32(p + bn_pfx + "running_mean")
        bn_v = r.get_f32(p + bn_pfx + "running_var")
        bn_scale = bn_w / np.sqrt(bn_v + 1e-5)
        b.add(f"{op}.conv.dw_w", (dw_w * bn_scale[:, None]).astype(np.float32))
        b.add(f"{op}.conv.dw_b", ((dw_b - bn_m) * bn_scale + bn_b).astype(np.float32))

        b.add_enc_mat(
            f"{op}.conv.pw2_w",
            r.get_f32(p + "conv.pointwise_conv2.weight").reshape(enc_d, enc_d),
        )
        b.add(f"{op}.conv.pw2_b", r.get_f32(p + "conv.pointwise_conv2.bias"))


def _pack_cohere2_decoder(
    b: _Cohere2Builder,
    r: _Cohere2Reader,
    nemo_style: bool,
    n_dec_layers: int,
    bridge: np.ndarray,
) -> None:
    if nemo_style:
        l_pfx = "transf_decoder._decoder.layers."
        n_keys = ("self_norm.weight", "cross_norm.weight", "ffn_norm.weight")
        sa_k, xa_k, ff_k = "self_attention.", "cross_attention.", "ffn."
    else:
        l_pfx = "model.decoder.layers."
        n_keys = (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "final_layernorm.weight",
        )
        sa_k, xa_k, ff_k = "self_attn.", "encoder_attn.", "mlp."

    for i in range(n_dec_layers):
        op = f"D{i}"
        p = f"{l_pfx}{i}."
        b.add(f"{op}.n_in", r.get_f32(p + n_keys[0]))
        b.add(f"{op}.n_x", r.get_f32(p + n_keys[1]))
        b.add(f"{op}.n_ff", r.get_f32(p + n_keys[2]))

        sq = r.get_f32(p + sa_k + "q_proj.weight")
        sk = r.get_f32(p + sa_k + "k_proj.weight")
        sv = r.get_f32(p + sa_k + "v_proj.weight")
        so = r.get_f32(p + sa_k + "o_proj.weight")
        xq = r.get_f32(p + xa_k + "q_proj.weight")
        xk = r.get_f32(p + xa_k + "k_proj.weight")
        xv = r.get_f32(p + xa_k + "v_proj.weight")
        xo = r.get_f32(p + xa_k + "o_proj.weight")
        fg = r.get_f32(p + ff_k + "gate_proj.weight")
        fu = r.get_f32(p + ff_k + "up_proj.weight")
        fd = r.get_f32(p + ff_k + "down_proj.weight")

        b.add(f"{op}.sqn", r.get_f32(p + sa_k + "q_norm.weight"))
        b.add(f"{op}.skn", r.get_f32(p + sa_k + "k_norm.weight"))
        b.add(f"{op}.xqn", r.get_f32(p + xa_k + "q_norm.weight"))
        b.add(f"{op}.xkn", r.get_f32(p + xa_k + "k_norm.weight"))

        xkv_folded = (
            np.concatenate([xk, xv], axis=0).astype(np.float64)
            @ bridge.astype(np.float64)
        ).astype(np.float16)
        b.add(f"{op}.xkv", xkv_folded)

        b.add_dec_mat(f"{op}.sqkv", np.concatenate([sq, sk, sv], axis=0))
        b.add_dec_mat(f"{op}.so", so)
        b.add_dec_mat(f"{op}.xq", xq)
        b.add_dec_mat(f"{op}.xo", xo)
        b.add_dec_mat(f"{op}.gu", np.concatenate([fg, fu], axis=0))
        b.add_dec_mat(f"{op}.d", fd)


def _write_cohere2_tfw(
    out_path: pathlib.Path,
    tensors: list[tuple[str, bytes, list[int], str]],
) -> tuple[dict[str, Any], int]:
    index: dict[str, Any] = {}
    offset = 0
    with atomic_tfw_output(out_path) as out_f:
        for name, raw, shape, dtype in tensors:
            pad = (ALIGN - (offset % ALIGN)) % ALIGN
            if pad:
                out_f.write(b"\x00" * pad)
                offset += pad
            index[name] = {
                "offset": offset,
                "nbytes": len(raw),
                "shape": shape,
                "dtype": dtype,
            }
            out_f.write(raw)
            offset += len(raw)
        tail_pad = (PAGE_SIZE - (offset % PAGE_SIZE)) % PAGE_SIZE
        if tail_pad:
            out_f.write(b"\x00" * tail_pad)
            offset += tail_pad
    return index, offset


def pack_cohere2_weights(
    model_dir: pathlib.Path,
    out_path: pathlib.Path,
    enc_quant: str = "fp16",
) -> pathlib.Path:
    """Pack CohereLabs/cohere-transcribe-2.0-nano safetensors -> .tfw + .tfw.json."""
    if enc_quant not in ("fp16", "q8"):
        raise ValueError(f"Unsupported enc_quant={enc_quant!r}")
    st_path = model_dir / "model.safetensors"
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]

    from tinyfused_runtime._checkpoint import pack_version

    sig = hashlib.sha256(
        f"{pack_version(model_dir)}:{PACK_VERSION}:{enc_quant}".encode()
    ).hexdigest()[:16]
    meta_path = pathlib.Path(str(out_path) + ".json")
    if out_path.exists() and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                isinstance(old, dict)
                and old.get("sig") == sig
                and out_path.is_file()
                and type(tb := old.get("total_bytes", 1)) is int
                and 0 <= tb <= out_path.stat().st_size
            ):
                return out_path
        except (OSError, ValueError, KeyError, TypeError):
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    b = _Cohere2Builder(enc_quant)

    proc_cfg_path = model_dir / "processor_config.json"
    fe = (
        json.loads(proc_cfg_path.read_text(encoding="utf-8")).get(
            "feature_extractor", {}
        )
        if proc_cfg_path.exists()
        else {}
    )
    sr = int(fe.get("sampling_rate", 16000))
    n_fft = int(fe.get("n_fft", 512))
    win_len = int(fe.get("win_length", 400))
    hop_len = int(fe.get("hop_length", 160))
    n_mels = int(fe.get("feature_size", ec["num_mel_bins"]))
    preemph = float(fe.get("preemphasis", 0.97))

    b.add("mel_fb", _slaney_mel_filterbank(sr, n_fft, n_mels))
    b.add("hann_win", np.hanning(win_len).astype(np.float32))

    enc_d, enc_h = int(ec["hidden_size"]), int(ec["num_attention_heads"])
    enc_dh = enc_d // enc_h
    enc_theta = float(ec["rope_parameters"]["rope_theta"])
    b.add(
        "enc.inv_freq",
        (1.0 / (enc_theta ** (np.arange(0, enc_dh, 2, dtype=np.float64) / enc_dh))).astype(np.float32),
    )

    dec_d = int(dc["hidden_size"])
    dec_dh = int(dc["head_dim"])
    dec_theta = float(dc["rope_parameters"]["rope_theta"])
    b.add(
        "dec.inv_freq",
        (1.0 / (dec_theta ** (np.arange(0, dec_dh, 2, dtype=np.float64) / dec_dh))).astype(np.float32),
    )

    n_enc_layers = int(ec["num_hidden_layers"])
    n_dec_layers = int(dc["num_hidden_layers"])
    res_scale = float(ec.get("feed_forward_residual_scale", 0.5))

    with open(st_path, "rb") as f:
        r = _Cohere2Reader(f)
        nemo_style = r.has_key("encoder.pre_encode.conv.0.weight")
        _pack_cohere2_subsampler(b, r, nemo_style)
        _pack_cohere2_encoder(b, r, nemo_style, n_enc_layers, enc_d, res_scale)

        b.add(
            "enc.final_norm",
            r.get_f32(
                "encoder.final_norm.weight" if nemo_style else "model.encoder.out_norm.weight"
            ),
        )
        bridge = r.get_f32(
            "transf_decoder._decoder.encoder_bridge.weight"
            if nemo_style
            else "model.multi_modal_projector.linear.weight"
        )
        b.add_dec_mat(
            "dec.embed",
            r.get_f32(
                "transf_decoder._decoder.embedding.token_embedding.weight"
                if nemo_style
                else "model.decoder.embed_tokens.weight"
            ),
        )
        b.add(
            "dec.final_norm",
            r.get_f32(
                "transf_decoder._decoder.final_norm.weight"
                if nemo_style
                else "model.decoder.norm.weight"
            ),
        )
        _pack_cohere2_decoder(b, r, nemo_style, n_dec_layers, bridge)

    index, offset = _write_cohere2_tfw(out_path, b.tensors)
    meta = {
        "sig": sig,
        "enc_quant": enc_quant,
        "total_bytes": offset,
        "config": {
            "sample_rate": sr,
            "n_fft": n_fft,
            "win_length": win_len,
            "hop_length": hop_len,
            "n_mels": n_mels,
            "preemphasis": preemph,
            "enc_layers": n_enc_layers,
            "enc_d": enc_d,
            "enc_heads": enc_h,
            "enc_ffn": int(ec["intermediate_size"]),
            "enc_rms_eps": float(ec["rms_norm_eps"]),
            "dec_layers": n_dec_layers,
            "dec_d": dec_d,
            "dec_heads": int(dc["num_attention_heads"]),
            "dec_kv_heads": int(dc["num_key_value_heads"]),
            "dec_head_dim": dec_dh,
            "dec_ffn": int(dc["intermediate_size"]),
            "dec_rms_eps": float(dc["rms_norm_eps"]),
            "vocab_size": int(dc["vocab_size"]),
            "eos_token_id": int(dc["eos_token_id"]),
            "decoder_start_token_id": int(cfg["decoder_start_token_id"]),
            "max_position_embeddings": int(dc["max_position_embeddings"]),
        },
        "tensors": index,
    }
    atomic_write_text(meta_path, json.dumps(meta, indent=1))
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    ap.add_argument(
        "--out", default="/content/tf_voice/tfw_cache/cohere2_nano_fp16.tfw"
    )
    ap.add_argument("--enc-quant", default="fp16", choices=["fp16", "q8"])
    args = ap.parse_args()
    mdir = resolve_hf_dir(args.model)
    t0 = time.perf_counter()
    target = pathlib.Path(args.out) if args.out else default_cache_dir("cohere2") / f"cohere2_nano_{args.enc_quant}.tfw"
    out = pack_cohere2_weights(mdir, target, enc_quant=args.enc_quant)
    dt = time.perf_counter() - t0
    print(f"Packed {out} ({out.stat().st_size / 1e6:.2f} MB) in {dt:.2f} s")
