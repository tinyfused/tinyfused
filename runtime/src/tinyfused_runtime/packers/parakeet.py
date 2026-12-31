# SPDX-License-Identifier: MIT
"""Shared pure-Python/NumPy weight packer helpers for Parakeet (TDT 0.6B v3 & Ultra)."""

from __future__ import annotations

import json
import pathlib
import struct
from collections.abc import Callable
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from tinyfused_runtime.packers._common import (
    quantize_q4_g32,
    quantize_q8_g32,
    slaney_mel_filterbank,
    write_aligned_tensor_records,
)

ALIGN = 256
PAGE_SIZE = 16384


def parakeet_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Compute Slaney Mel filterbank matching Parakeet CUDA & Metal kernels."""
    return slaney_mel_filterbank(sample_rate, n_fft, n_mels, cast_before_norm=True)


def extract_vocab_from_tokenizer_json(
    tok_path: pathlib.Path, vocab_size: int = 8192
) -> list[str]:
    """Extract SentencePiece/BPE token list from a HuggingFace ``tokenizer.json``."""
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    v = raw["model"]["vocab"]
    if isinstance(v, list):
        pieces = [item[0] for item in v]
    elif isinstance(v, dict):
        pieces = [""] * len(v)
        for tok, idx in v.items():
            if 0 <= int(idx) < len(pieces):
                pieces[int(idx)] = tok
    else:
        raise ValueError(f"Unsupported tokenizer.json vocab format: {type(v)}")
    return pieces[:vocab_size]


def parse_parakeet_cfg(
    model_dir: pathlib.Path,
    cfg: dict[str, Any],
    *,
    include_mel_mode: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """Parse HuggingFace ``parakeet_tdt`` or parakeet-mlx ``config.json``."""
    if cfg.get("model_type") == "parakeet_tdt":
        ec = cfg["encoder_config"]
        proc_path = model_dir / "processor_config.json"
        fe = (
            json.loads(proc_path.read_text(encoding="utf-8")).get("feature_extractor", {})
            if proc_path.exists()
            else {}
        )
        vocab_size = int(cfg.get("blank_token_id", 8192))
        vocabulary = extract_vocab_from_tokenizer_json(model_dir / "tokenizer.json", vocab_size)
        out: dict[str, Any] = {
            "sample_rate": int(fe.get("sampling_rate", 16000)),
            "n_fft": int(fe.get("n_fft", 512)),
            "win_length": int(fe.get("win_length", 400)),
            "hop_length": int(fe.get("hop_length", 160)),
            "n_mels": int(fe.get("feature_size", ec.get("num_mel_bins", 128))),
            "preemph": float(fe.get("preemphasis", 0.97)),
        }
        if include_mel_mode:
            out["mel_mode"] = 0
        out.update(
            {
                "n_layers": int(ec["num_hidden_layers"]),
                "d_model": int(ec["hidden_size"]),
                "n_heads": int(ec["num_attention_heads"]),
                "vocab_size": vocab_size,
                "durations": list(cfg.get("tdt_durations", [0, 1, 2, 3, 4])),
                "max_symbols": int(cfg.get("max_symbols_per_step", 10)),
            }
        )
        return out, vocabulary

    pre = cfg["preprocessor"]
    sr = int(pre["sample_rate"])
    vocabulary = list(cfg["joint"]["vocabulary"])
    out = {
        "sample_rate": sr,
        "n_fft": int(pre["n_fft"]),
        "win_length": int(round(float(pre["window_size"]) * sr)),
        "hop_length": int(round(float(pre["window_stride"]) * sr)),
        "n_mels": int(pre["features"]),
        "preemph": float(pre.get("preemph", 0.97) or 0.97),
    }
    if include_mel_mode:
        out["mel_mode"] = 1
    out.update(
        {
            "n_layers": int(cfg["encoder"]["n_layers"]),
            "d_model": int(cfg["encoder"]["d_model"]),
            "n_heads": int(cfg["encoder"]["n_heads"]),
            "vocab_size": len(vocabulary),
            "durations": list(cfg["decoding"]["durations"]),
            "max_symbols": int((cfg["decoding"].get("greedy") or {}).get("max_symbols", 10)),
        }
    )
    return out, vocabulary


class ParakeetReader:
    """Zero-dependency raw safetensors reader converting BF16/F16/F32 tensors to FP32."""

    def __init__(self, f: Any, st_name: str) -> None:
        self._f = f
        self._name = st_name
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        self._hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        self._base = 8 + hdr_len

    def has_key(self, key: str) -> bool:
        return key in self._hdr

    def get_f32(self, key: str) -> np.ndarray:
        info = self._hdr[key]
        dtype, shape = info["dtype"], info["shape"]
        s0, s1 = info["data_offsets"]
        self._f.seek(self._base + s0)
        raw = self._f.read(s1 - s0)
        if dtype == "BF16":
            return (
                (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(shape)
                .copy()
            )
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dtype} for {key}")

    def get_first(self, candidates: list[str]) -> np.ndarray:
        for k in candidates:
            if k in self._hdr:
                return self.get_f32(k)
        raise KeyError(
            f"None of {candidates} found in {self._name}; sample keys: {list(self._hdr.keys())[:20]}"
        )


def _pack_subsampling(rd: ParakeetReader, add: Callable[..., Any], hf_keys: bool, enc_pfx: str) -> None:
    sub_p = (enc_pfx + "subsampling.layers.") if hf_keys else "encoder.pre_encode.conv."
    for idx, shape, f16 in (
        (0, (256, 9), False),
        (2, (256, 9), False),
        (3, (256, 256), True),
        (5, (256, 9), False),
        (6, (256, 256), True),
    ):
        w = rd.get_f32(f"{sub_p}{idx}.weight").reshape(*shape)
        add(f"pre.conv{idx}.w", w.astype(np.float16) if f16 else w)
        add(f"pre.conv{idx}.b", rd.get_f32(f"{sub_p}{idx}.bias"))
    out_w_cands = (
        [enc_pfx + "subsampling.linear.weight", enc_pfx + "subsampling.out.weight"]
        if hf_keys
        else ["encoder.pre_encode.out.weight"]
    )
    out_b_cands = (
        [enc_pfx + "subsampling.linear.bias", enc_pfx + "subsampling.out.bias"]
        if hf_keys
        else ["encoder.pre_encode.out.bias"]
    )
    add("pre.out.w", rd.get_first(out_w_cands).astype(np.float16))
    add("pre.out.b", rd.get_first(out_b_cands))


def _pack_layer(
    rd: ParakeetReader,
    add: Callable[..., Any],
    add_enc_mat: Callable[..., Any],
    i: int,
    hf_keys: bool,
    enc_pfx: str,
    n_heads: int,
    d_model: int,
) -> None:
    pfx, op = f"{enc_pfx}layers.{i}", f"L{i}"
    for nm in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"):
        add(f"{op}.{nm}.w", rd.get_f32(f"{pfx}.{nm}.weight"))
        add(f"{op}.{nm}.b", rd.get_f32(f"{pfx}.{nm}.bias"))
    for ff_idx in (1, 2):
        add_enc_mat(f"{op}.ff{ff_idx}.w1", rd.get_f32(f"{pfx}.feed_forward{ff_idx}.linear1.weight"), is_ffn=True)
        add_enc_mat(f"{op}.ff{ff_idx}.w2", rd.get_f32(f"{pfx}.feed_forward{ff_idx}.linear2.weight"), is_ffn=True)
    if hf_keys:
        wq = rd.get_first([f"{pfx}.self_attn.q_proj.weight", f"{pfx}.self_attn.linear_q.weight"])
        wk = rd.get_first([f"{pfx}.self_attn.k_proj.weight", f"{pfx}.self_attn.linear_k.weight"])
        wv = rd.get_first([f"{pfx}.self_attn.v_proj.weight", f"{pfx}.self_attn.linear_v.weight"])
        wpos = rd.get_first([f"{pfx}.self_attn.relative_k_proj.weight", f"{pfx}.self_attn.linear_pos.weight"])
        wout = rd.get_first([f"{pfx}.self_attn.o_proj.weight", f"{pfx}.self_attn.linear_out.weight"])
        bu = rd.get_first([f"{pfx}.self_attn.bias_u", f"{pfx}.self_attn.pos_bias_u"]).reshape(
            n_heads, d_model // n_heads
        )
        bv = rd.get_first([f"{pfx}.self_attn.bias_v", f"{pfx}.self_attn.pos_bias_v"]).reshape(
            n_heads, d_model // n_heads
        )
        bn_p = f"{pfx}.conv.norm." if rd.has_key(f"{pfx}.conv.norm.weight") else f"{pfx}.conv.batch_norm."
    else:
        wq = rd.get_f32(f"{pfx}.self_attn.linear_q.weight")
        wk = rd.get_f32(f"{pfx}.self_attn.linear_k.weight")
        wv = rd.get_f32(f"{pfx}.self_attn.linear_v.weight")
        wpos = rd.get_f32(f"{pfx}.self_attn.linear_pos.weight")
        wout = rd.get_f32(f"{pfx}.self_attn.linear_out.weight")
        bu = rd.get_f32(f"{pfx}.self_attn.pos_bias_u")
        bv = rd.get_f32(f"{pfx}.self_attn.pos_bias_v")
        bn_p = f"{pfx}.conv.batch_norm."
    add_enc_mat(f"{op}.attn.qkv", np.concatenate([wq, wk, wv], axis=0))
    add(f"{op}.attn.pos", wpos.astype(np.float16))
    add_enc_mat(f"{op}.attn.out", wout)
    add(f"{op}.attn.u", bu)
    add(f"{op}.attn.v", bv)
    add_enc_mat(
        f"{op}.conv.pw1", rd.get_f32(f"{pfx}.conv.pointwise_conv1.weight").reshape(2 * d_model, d_model)
    )
    dw = rd.get_f32(f"{pfx}.conv.depthwise_conv.weight").reshape(d_model, 9)
    bn_scale = rd.get_f32(bn_p + "weight") / np.sqrt(rd.get_f32(bn_p + "running_var") + 1e-5)
    add(f"{op}.conv.dw_w", (dw * bn_scale[:, None]).astype(np.float32))
    add(
        f"{op}.conv.dw_b",
        (rd.get_f32(bn_p + "bias") - rd.get_f32(bn_p + "running_mean") * bn_scale).astype(np.float32),
    )
    add_enc_mat(
        f"{op}.conv.pw2", rd.get_f32(f"{pfx}.conv.pointwise_conv2.weight").reshape(d_model, d_model)
    )


def _pack_decoder_joint(
    rd: ParakeetReader,
    add: Callable[..., Any],
    vocab_size: int,
    *,
    slice_embed: bool,
    q8_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] = quantize_q8_g32,
    q4_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] = quantize_q4_g32,
) -> None:
    emb = rd.get_first(
        [
            "decoder.prediction.embed.weight",
            "decoder.embed.weight",
            "prediction_network.embed.weight",
            "decoder.embedding.weight",
        ]
    )
    add("dec.embed", (emb[:vocab_size] if slice_embed else emb).astype(np.float16))
    for li in (0, 1):
        if rd.has_key(f"decoder.prediction.dec_rnn.lstm.{li}.Wx"):
            wx = rd.get_f32(f"decoder.prediction.dec_rnn.lstm.{li}.Wx")
            wh = rd.get_f32(f"decoder.prediction.dec_rnn.lstm.{li}.Wh")
            b = rd.get_f32(f"decoder.prediction.dec_rnn.lstm.{li}.bias")
        else:
            pfxs = [
                "decoder.lstm",
                "decoder.rnn",
                "prediction_network.lstm",
                "decoder.prediction.dec_rnn.lstm",
            ]
            wx = rd.get_first([f"{p}.weight_ih_l{li}" for p in pfxs])
            wh = rd.get_first([f"{p}.weight_hh_l{li}" for p in pfxs])
            b = rd.get_first([f"{p}.bias_ih_l{li}" for p in pfxs]) + rd.get_first(
                [f"{p}.bias_hh_l{li}" for p in pfxs]
            )
        wxh = np.concatenate([wx, wh], axis=1)
        add(f"dec.lstm{li}.wxh_f16", wxh.astype(np.float16))
        q8, s8 = q8_fn(wxh)
        add(f"dec.lstm{li}.wxh_q8", q8)
        add(f"dec.lstm{li}.wxh_s8", s8)
        q4, s4 = q4_fn(wxh)
        add(f"dec.lstm{li}.wxh_q4", q4)
        add(f"dec.lstm{li}.wxh_s4", s4)
        add(f"dec.lstm{li}.b", b.astype(np.float32))

    je_cands = ["joint.enc", "encoder_projector", "joint_network.enc_proj", "joint.encoder_proj"]
    add("joint.enc.w", rd.get_first([f"{p}.weight" for p in je_cands]).astype(np.float16))
    add("joint.enc.b", rd.get_first([f"{p}.bias" for p in je_cands]).astype(np.float32))
    jp_cands = [
        "joint.pred",
        "decoder.decoder_projector",
        "joint_network.dec_proj",
        "joint.decoder_proj",
    ]
    jp_w = rd.get_first([f"{p}.weight" for p in jp_cands])
    add("joint.pred.w_f16", jp_w.astype(np.float16))
    jp_q8, jp_s8 = q8_fn(jp_w)
    add("joint.pred.w_q8", jp_q8)
    add("joint.pred.s8", jp_s8)
    add("joint.pred.b", rd.get_first([f"{p}.bias" for p in jp_cands]).astype(np.float32))
    jo_cands = [
        "joint.joint_net.2",
        "joint.head",
        "joint_network.out_proj",
        "joint.output_proj",
    ]
    jo_w = rd.get_first([f"{p}.weight" for p in jo_cands])
    add("joint.out.w_f16", jo_w.astype(np.float16))
    jo_q8, jo_s8 = q8_fn(jo_w)
    add("joint.out.w_q8", jo_q8)
    add("joint.out.s8", jo_s8)
    jo_q4, jo_s4 = q4_fn(jo_w)
    add("joint.out.w_q4", jo_q4)
    add("joint.out.s4", jo_s4)
    add("joint.out.b", rd.get_first([f"{p}.bias" for p in jo_cands]).astype(np.float32))


def _parakeet_cache_hit(out_path: pathlib.Path, meta_path: pathlib.Path, sig: str) -> bool:
    if not (out_path.exists() and meta_path.exists()):
        return False
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            isinstance(old, dict)
            and old.get("sig") == sig
            and out_path.is_file()
            and type(tb := old.get("total_bytes", 1)) is int
            and 0 <= tb <= out_path.stat().st_size
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _prepare_parakeet_preprocessor(
    model_dir: pathlib.Path,
    cfg: dict[str, Any],
    add: Callable[..., Any],
    *,
    include_mel_mode: bool,
    parse_cfg_fn: Callable[..., Any],
    mel_fn: Callable[..., np.ndarray],
) -> tuple[dict[str, Any], list[str]]:
    if include_mel_mode:
        config, vocabulary = parse_cfg_fn(model_dir, cfg, include_mel_mode=True)
        add("mel_fb", mel_fn(config["sample_rate"], config["n_fft"], config["n_mels"]))
        add("hann_win", np.hanning(config["win_length"] + 1)[:-1].astype(np.float32))
        return config, vocabulary
    pre = cfg["preprocessor"]
    sr = int(pre["sample_rate"])
    win_len = int(round(float(pre["window_size"]) * sr))
    add("mel_fb", mel_fn(sr, int(pre["n_fft"]), int(pre["features"])))
    add("hann_win", np.hanning(win_len + 1)[:-1].astype(np.float32))
    return parse_cfg_fn(model_dir, cfg, include_mel_mode=False)


def pack_parakeet_weights_core(
    model_dir: pathlib.Path,
    out_path: pathlib.Path,
    *,
    enc_quant: str,
    sig: str,
    include_mel_mode: bool,
    slice_embed: bool,
    atomic_tfw_output_fn: Callable[..., Any],
    atomic_write_text_fn: Callable[..., Any],
    q8_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] = quantize_q8_g32,
    q4_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] = quantize_q4_g32,
    parse_cfg_fn: Callable[..., Any] = parse_parakeet_cfg,
    mel_fn: Callable[..., np.ndarray] = parakeet_mel_filterbank,
) -> pathlib.Path:
    """Shared Parakeet weight packer core for CUDA and Metal."""
    if enc_quant not in ("fp16", "q8", "w4ffn"):
        raise ValueError(f"Unsupported enc_quant={enc_quant!r}")
    st_path, cfg_path = model_dir / "model.safetensors", model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    meta_path = pathlib.Path(str(out_path) + ".json")
    if _parakeet_cache_hit(out_path, meta_path, sig):
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: list[tuple[str, bytes, list[int], str]] = []

    def add(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        tensors.append((name, arr.tobytes(), list(arr.shape), str(arr.dtype)))

    def add_enc_mat(name: str, w_f32: np.ndarray, is_ffn: bool = False) -> None:
        if enc_quant == "w4ffn" and is_ffn:
            q, s = q4_fn(w_f32)
            add(name, q)
            add(name + ".s", s)
        elif enc_quant in ("q8", "w4ffn"):
            q, s = q8_fn(w_f32)
            add(name, q)
            add(name + ".s", s)
        else:
            add(name, w_f32.astype(np.float16))

    config, vocabulary = _prepare_parakeet_preprocessor(
        model_dir,
        cfg,
        add,
        include_mel_mode=include_mel_mode,
        parse_cfg_fn=parse_cfg_fn,
        mel_fn=mel_fn,
    )

    with open(st_path, "rb") as f:
        rd = ParakeetReader(f, st_path.name)
        hf_keys = rd.has_key("encoder.subsampling.layers.0.weight") or rd.has_key(
            "model.encoder.subsampling.layers.0.weight"
        )
        enc_pfx = (
            "model.encoder."
            if rd.has_key("model.encoder.subsampling.layers.0.weight")
            else "encoder."
        )
        _pack_subsampling(rd, add, hf_keys, enc_pfx)
        for i in range(config["n_layers"]):
            _pack_layer(
                rd, add, add_enc_mat, i, hf_keys, enc_pfx, config["n_heads"], config["d_model"]
            )
        _pack_decoder_joint(
            rd, add, config["vocab_size"], slice_embed=slice_embed, q8_fn=q8_fn, q4_fn=q4_fn
        )

    index, offset = write_aligned_tensor_records(
        out_path, tensors, align=ALIGN, page_size=PAGE_SIZE, atomic_output_fn=atomic_tfw_output_fn
    )
    meta = {
        "sig": sig,
        "enc_quant": enc_quant,
        "total_bytes": offset,
        "config": config,
        "vocabulary": vocabulary,
        "tensors": index,
    }
    atomic_write_text_fn(meta_path, json.dumps(meta, indent=1))
    return out_path
