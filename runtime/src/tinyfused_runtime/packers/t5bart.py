# SPDX-License-Identifier: MIT
"""Config-driven weight packer for TinyFused T5 / mT5 / UMT5 / BART / mBART engine."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._p90_tfw import _TrackedWeightStore, _pad_rows_8, _TfwWriter
from ._tfw import atomic_write_text, load_backend_module

PACK_VERSION = "t5bart_tfw_v3"

ACT_RELU = 0
ACT_GELU_EXACT = 1
ACT_GELU_TANH = 2
ACT_GEGLU_TANH = 3


def _single_token_id(value: Any, default: int, name: str) -> int:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        if len(value) != 1 or not isinstance(value[0], int) or isinstance(value[0], bool):
            raise ValueError(f"Unsupported multi-value {name}={value!r} for t5bart")
        return int(value[0])
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"Invalid {name}={value!r} for t5bart")
    return int(value)


def _validate_common_dims(
    *,
    d_model: int,
    enc_layers: int,
    dec_layers: int,
    num_heads: int,
    head_dim: int,
    mlp_dim: int,
    vocab_size: int,
) -> None:
    if d_model <= 0 or d_model % 4 != 0:
        raise ValueError(f"d_model={d_model} must be a positive multiple of 4")
    if mlp_dim <= 0 or mlp_dim % 4 != 0:
        raise ValueError(f"mlp_dim={mlp_dim} must be a positive multiple of 4")
    if enc_layers <= 0:
        raise ValueError(f"enc_layers={enc_layers} must be >= 1")
    if dec_layers < 0:
        raise ValueError(f"dec_layers={dec_layers} must be >= 0")
    if num_heads <= 0:
        raise ValueError(f"num_heads={num_heads} must be >= 1")
    if head_dim < 8 or head_dim > 128 or head_dim % 8 != 0:
        raise ValueError(f"head_dim={head_dim} must be a multiple of 8 in [8, 128]")
    if vocab_size <= 0:
        raise ValueError(f"vocab_size={vocab_size} must be >= 1")


def _resolve_t5_activation(cfg_raw: dict[str, Any]) -> tuple[bool, int]:
    ff_proj = str(cfg_raw.get("feed_forward_proj", "") or "").strip().lower()
    dense_act = str(cfg_raw.get("dense_act_fn", "") or "").strip().lower()
    is_gated = bool(cfg_raw.get("is_gated_act", False)) or ff_proj.startswith("gated-")

    if is_gated:
        base_act = ff_proj.removeprefix("gated-") if ff_proj.startswith("gated-") else dense_act
        if base_act in ("", "gelu", "gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
            return True, ACT_GEGLU_TANH
        raise ValueError(
            f"Unsupported T5 gated activation feed_forward_proj={ff_proj!r}, dense_act_fn={dense_act!r}"
        )

    act_name = ff_proj or dense_act or "relu"
    if act_name == "relu":
        return False, ACT_RELU
    if act_name == "gelu":
        return False, ACT_GELU_EXACT
    if act_name in ("gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
        return False, ACT_GELU_TANH
    raise ValueError(
        f"Unsupported T5 activation feed_forward_proj={ff_proj!r}, dense_act_fn={dense_act!r}"
    )


def _pack_t5_encoder(
    ws: Any, w: _TfwWriter, add: Any, enc_layers: int, is_umt5: bool, is_gated: bool
) -> None:
    for i in range(enc_layers):
        bp = f"encoder.block.{i}."
        w.add_f32(f"enc.L{i}.ln1.w", ws.get_f32(f"{bp}layer.0.layer_norm.weight"))
        wq = ws.get_f32(f"{bp}layer.0.SelfAttention.q.weight")
        wk = ws.get_f32(f"{bp}layer.0.SelfAttention.k.weight")
        wv = ws.get_f32(f"{bp}layer.0.SelfAttention.v.weight")
        add(f"enc.L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        add(f"enc.L{i}.out.w", ws.get_f32(f"{bp}layer.0.SelfAttention.o.weight"))
        if i == 0 or is_umt5:
            w.add_f32(
                f"enc.L{i}.rel_bias",
                ws.get_f32(f"{bp}layer.0.SelfAttention.relative_attention_bias.weight"),
            )
        w.add_f32(f"enc.L{i}.ln2.w", ws.get_f32(f"{bp}layer.1.layer_norm.weight"))
        if is_gated:
            w0 = ws.get_f32(f"{bp}layer.1.DenseReluDense.wi_0.weight")
            w1 = ws.get_f32(f"{bp}layer.1.DenseReluDense.wi_1.weight")
            add(f"enc.L{i}.fc1.w", np.concatenate([w0, w1], axis=0))
        else:
            add(f"enc.L{i}.fc1.w", ws.get_f32(f"{bp}layer.1.DenseReluDense.wi.weight"))
        add(f"enc.L{i}.fc2.w", ws.get_f32(f"{bp}layer.1.DenseReluDense.wo.weight"))
    w.add_f32("enc.final_ln.w", ws.get_f32("encoder.final_layer_norm.weight"))


def _pack_t5_decoder(
    ws: Any,
    w: _TfwWriter,
    add: Any,
    *,
    dec_layers: int,
    d_model: int,
    vocab_size: int,
    tok_key: str,
    tok_w: np.ndarray,
    full: bool,
    is_umt5: bool,
    is_gated: bool,
) -> tuple[int, int]:
    dec_tok_key = (
        "decoder.embed_tokens.weight" if ws.has("decoder.embed_tokens.weight") else tok_key
    )
    dec_tok_w = tok_w if dec_tok_key == tok_key else ws.get_f32(dec_tok_key)
    if dec_tok_key == tok_key or (full and np.array_equal(dec_tok_w, tok_w)):
        w.tensors["dec.tok_emb"] = w.tensors["enc.tok_emb"]
    else:
        add("dec.tok_emb", dec_tok_w)
    for i in range(dec_layers):
        bp = f"decoder.block.{i}."
        w.add_f32(f"dec.L{i}.ln1.w", ws.get_f32(f"{bp}layer.0.layer_norm.weight"))
        wq = ws.get_f32(f"{bp}layer.0.SelfAttention.q.weight")
        wk = ws.get_f32(f"{bp}layer.0.SelfAttention.k.weight")
        wv = ws.get_f32(f"{bp}layer.0.SelfAttention.v.weight")
        add(f"dec.L{i}.self_qkv.w", np.concatenate([wq, wk, wv], axis=0))
        add(f"dec.L{i}.self_out.w", ws.get_f32(f"{bp}layer.0.SelfAttention.o.weight"))
        if i == 0 or is_umt5:
            w.add_f32(
                f"dec.L{i}.rel_bias",
                ws.get_f32(f"{bp}layer.0.SelfAttention.relative_attention_bias.weight"),
            )
        w.add_f32(f"dec.L{i}.ln2.w", ws.get_f32(f"{bp}layer.1.layer_norm.weight"))
        add(f"dec.L{i}.cross_q.w", ws.get_f32(f"{bp}layer.1.EncDecAttention.q.weight"))
        ck = ws.get_f32(f"{bp}layer.1.EncDecAttention.k.weight")
        cv = ws.get_f32(f"{bp}layer.1.EncDecAttention.v.weight")
        add(f"dec.L{i}.cross_kv.w", np.concatenate([ck, cv], axis=0))
        add(f"dec.L{i}.cross_out.w", ws.get_f32(f"{bp}layer.1.EncDecAttention.o.weight"))
        w.add_f32(f"dec.L{i}.ln3.w", ws.get_f32(f"{bp}layer.2.layer_norm.weight"))
        if is_gated:
            w0 = ws.get_f32(f"{bp}layer.2.DenseReluDense.wi_0.weight")
            w1 = ws.get_f32(f"{bp}layer.2.DenseReluDense.wi_1.weight")
            add(f"dec.L{i}.fc1.w", np.concatenate([w0, w1], axis=0))
        else:
            add(f"dec.L{i}.fc1.w", ws.get_f32(f"{bp}layer.2.DenseReluDense.wi.weight"))
        add(f"dec.L{i}.fc2.w", ws.get_f32(f"{bp}layer.2.DenseReluDense.wo.weight"))

    w.add_f32("dec.final_ln.w", ws.get_f32("decoder.final_layer_norm.weight"))
    lm_key = "lm_head.weight" if ws.has("lm_head.weight") else tok_key
    lm_raw = ws.get_f32(lm_key)
    if lm_raw.shape != (vocab_size, d_model):
        raise ValueError(f"Unexpected {lm_key} shape {lm_raw.shape} vs ({vocab_size}, {d_model})")
    lm_w, vocab_size, vocab_pad = _pad_rows_8(lm_raw)
    w.add_f16("lm_head.w", lm_w)
    return vocab_size, vocab_pad


def _load_t5_tok_embedding(
    ws: Any, cfg_raw: dict[str, Any], d_model: int
) -> tuple[str, np.ndarray, int]:
    tok_key = "shared.weight" if ws.has("shared.weight") else "encoder.embed_tokens.weight"
    tok_w = ws.get_f32(tok_key)
    if tok_w.ndim != 2 or int(tok_w.shape[1]) != d_model:
        raise ValueError(f"Unexpected {tok_key} shape {tok_w.shape} for d_model={d_model}")
    vocab_size = int(tok_w.shape[0])
    cfg_vocab = cfg_raw.get("vocab_size")
    if cfg_vocab is not None and int(cfg_vocab) != vocab_size:
        raise ValueError(f"vocab_size mismatch: config={cfg_vocab} vs weights={vocab_size}")
    return tok_key, tok_w, vocab_size


def _parse_t5_config(
    ws: Any, cfg_raw: dict[str, Any], model_type: str, precision: str
) -> tuple[dict[str, Any], str, np.ndarray, bool, bool, bool]:
    d_model = int(cfg_raw.get("d_model", 768))
    enc_layers = int(cfg_raw.get("num_layers", 12))
    has_decoder = ws.has("decoder.block.0.layer.0.SelfAttention.q.weight")
    dec_layers = int(cfg_raw.get("num_decoder_layers", enc_layers)) if has_decoder else 0
    num_heads = int(cfg_raw.get("num_heads", 12))
    head_dim = int(cfg_raw.get("d_kv", d_model // num_heads))
    mlp_dim = int(cfg_raw.get("d_ff", d_model * 4))
    is_gated, act_type = _resolve_t5_activation(cfg_raw)

    is_umt5 = model_type == "umt5" or ws.has(
        "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight"
    )
    num_buckets = int(cfg_raw.get("relative_attention_num_buckets", 32))
    max_distance = int(cfg_raw.get("relative_attention_max_distance", 128))
    if num_buckets <= 0 or num_buckets % 2 != 0 or max_distance <= 0:
        raise ValueError(
            f"Unsupported relative attention config: num_buckets={num_buckets}, max_distance={max_distance}"
        )
    tok_key, tok_w, vocab_size = _load_t5_tok_embedding(ws, cfg_raw, d_model)
    _validate_common_dims(
        d_model=d_model, enc_layers=enc_layers, dec_layers=dec_layers,
        num_heads=num_heads, head_dim=head_dim, mlp_dim=mlp_dim, vocab_size=vocab_size,
    )
    full = precision == "fp32"
    if full and (head_dim != 64 or d_model % 8 or mlp_dim % 8):
        raise ValueError("precision='fp32' needs heads of 64 channels and sizes that are multiples of 8")

    tie_emb = bool(cfg_raw.get("tie_word_embeddings", True))
    scale_out = bool(cfg_raw.get("scale_decoder_outputs", tie_emb and model_type != "mt5"))
    pad_id = _single_token_id(cfg_raw.get("pad_token_id"), 0, "pad_token_id")
    start_id = _single_token_id(cfg_raw.get("decoder_start_token_id"), pad_id, "decoder_start_token_id")
    eos_id = _single_token_id(cfg_raw.get("eos_token_id"), 1, "eos_token_id")
    meta_cfg: dict[str, Any] = {
        "d_model": d_model, "enc_layers": enc_layers, "dec_layers": dec_layers,
        "num_heads": num_heads, "head_dim": head_dim, "mlp_dim": mlp_dim,
        "vocab_size": vocab_size, "vocab_size_pad": vocab_size,
        "is_rms": 1, "is_pre_ln": 1, "has_bias": 0, "has_pos_emb": 0, "max_pos": 4096,
        "pos_offset": 0, "has_emb_ln": 0, "emb_scale": 1.0,
        "ln_eps": float(cfg_raw.get("layer_norm_epsilon", 1e-6)),
        "has_rel_pos": 1, "per_layer_rel_bias": int(is_umt5), "num_buckets": num_buckets,
        "max_distance": max_distance, "attn_scale": 1.0, "act_type": act_type,
        "has_enc_final_ln": 1, "has_dec_final_ln": 1, "has_lm_head": int(has_decoder),
        "has_lm_bias": 0, "lm_head_scale": (d_model ** -0.5) if scale_out else 1.0,
        "tie_word_embeddings": int(tie_emb), "pad_token_id": pad_id,
        "decoder_start_token_id": start_id, "eos_token_id": eos_id,
        **({"compute_f32": 1} if full else {}),
    }
    return meta_cfg, tok_key, tok_w, has_decoder, is_umt5, is_gated


def _pack_t5_family(
    ws: Any,
    w: _TfwWriter,
    cfg_raw: dict[str, Any],
    model_type: str,
    precision: str = "fp16",
) -> dict[str, Any]:
    meta_cfg, tok_key, tok_w, has_decoder, is_umt5, is_gated = _parse_t5_config(
        ws, cfg_raw, model_type, precision
    )
    full = precision == "fp32"
    add = w.add_f32 if full else w.add_f16
    add("enc.tok_emb", tok_w)
    _pack_t5_encoder(ws, w, add, meta_cfg["enc_layers"], is_umt5, is_gated)
    if has_decoder:
        vocab_size, vocab_pad = _pack_t5_decoder(
            ws, w, add,
            dec_layers=meta_cfg["dec_layers"],
            d_model=meta_cfg["d_model"],
            vocab_size=meta_cfg["vocab_size"],
            tok_key=tok_key,
            tok_w=tok_w,
            full=full,
            is_umt5=is_umt5,
            is_gated=is_gated,
        )
        meta_cfg["vocab_size"] = vocab_size
        meta_cfg["vocab_size_pad"] = vocab_pad
    return meta_cfg


def _resolve_bart_activation(cfg_raw: dict[str, Any]) -> int:
    act_str = str(cfg_raw.get("activation_function", "gelu") or "gelu").strip().lower()
    if act_str == "relu":
        return ACT_RELU
    if act_str == "gelu":
        return ACT_GELU_EXACT
    if act_str in ("gelu_new", "gelu_fast", "gelu_pytorch_tanh"):
        return ACT_GELU_TANH
    raise ValueError(f"Unsupported BART/mBART activation_function={act_str!r}")


def _pack_bart_encoder(
    ws: Any, w: _TfwWriter, pfx: str, tok_w: np.ndarray, enc_layers: int, is_pre_ln: int
) -> tuple[int, int, int]:
    w.add_f16("enc.tok_emb", tok_w)
    enc_pos = ws.get_f32(f"{pfx}encoder.embed_positions.weight")
    max_pos = int(enc_pos.shape[0])
    w.add_f32("enc.pos_emb", enc_pos)
    has_emb_ln = int(ws.has(f"{pfx}encoder.layernorm_embedding.weight"))
    if has_emb_ln:
        w.add_f32("enc.emb_ln.w", ws.get_f32(f"{pfx}encoder.layernorm_embedding.weight"))
        w.add_f32("enc.emb_ln.b", ws.get_f32(f"{pfx}encoder.layernorm_embedding.bias"))
    for i in range(enc_layers):
        lp = f"{pfx}encoder.layers.{i}."
        w.add_f32(f"enc.L{i}.ln1.w", ws.get_f32(f"{lp}self_attn_layer_norm.weight"))
        w.add_f32(f"enc.L{i}.ln1.b", ws.get_f32(f"{lp}self_attn_layer_norm.bias"))
        wq = ws.get_f32(f"{lp}self_attn.q_proj.weight")
        wk = ws.get_f32(f"{lp}self_attn.k_proj.weight")
        wv = ws.get_f32(f"{lp}self_attn.v_proj.weight")
        bq = ws.get_f32(f"{lp}self_attn.q_proj.bias")
        bk = ws.get_f32(f"{lp}self_attn.k_proj.bias")
        bv = ws.get_f32(f"{lp}self_attn.v_proj.bias")
        w.add_f16(f"enc.L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"enc.L{i}.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"enc.L{i}.out.w", ws.get_f32(f"{lp}self_attn.out_proj.weight"))
        w.add_f32(f"enc.L{i}.out.b", ws.get_f32(f"{lp}self_attn.out_proj.bias"))
        w.add_f32(f"enc.L{i}.ln2.w", ws.get_f32(f"{lp}final_layer_norm.weight"))
        w.add_f32(f"enc.L{i}.ln2.b", ws.get_f32(f"{lp}final_layer_norm.bias"))
        w.add_f16(f"enc.L{i}.fc1.w", ws.get_f32(f"{lp}fc1.weight"))
        w.add_f32(f"enc.L{i}.fc1.b", ws.get_f32(f"{lp}fc1.bias"))
        w.add_f16(f"enc.L{i}.fc2.w", ws.get_f32(f"{lp}fc2.weight"))
        w.add_f32(f"enc.L{i}.fc2.b", ws.get_f32(f"{lp}fc2.bias"))
    has_enc_final = int(ws.has(f"{pfx}encoder.layer_norm.weight"))
    if has_enc_final and not is_pre_ln:
        raise ValueError("Unsupported BART config: encoder.layer_norm with normalize_before=False")
    if has_enc_final:
        w.add_f32("enc.final_ln.w", ws.get_f32(f"{pfx}encoder.layer_norm.weight"))
        w.add_f32("enc.final_ln.b", ws.get_f32(f"{pfx}encoder.layer_norm.bias"))
    return max_pos, has_emb_ln, has_enc_final


def _pack_bart_decoder(
    ws: Any,
    w: _TfwWriter,
    pfx: str,
    *,
    dec_layers: int,
    d_model: int,
    vocab_size: int,
    tok_key: str,
    has_emb_ln: int,
    is_pre_ln: int,
) -> tuple[int, int, int, int]:
    dec_tok_key = (
        f"{pfx}decoder.embed_tokens.weight"
        if ws.has(f"{pfx}decoder.embed_tokens.weight")
        else tok_key
    )
    if dec_tok_key == tok_key:
        w.tensors["dec.tok_emb"] = w.tensors["enc.tok_emb"]
    else:
        w.add_f16("dec.tok_emb", ws.get_f32(dec_tok_key))
    w.add_f32("dec.pos_emb", ws.get_f32(f"{pfx}decoder.embed_positions.weight"))
    if has_emb_ln:
        w.add_f32("dec.emb_ln.w", ws.get_f32(f"{pfx}decoder.layernorm_embedding.weight"))
        w.add_f32("dec.emb_ln.b", ws.get_f32(f"{pfx}decoder.layernorm_embedding.bias"))
    for i in range(dec_layers):
        lp = f"{pfx}decoder.layers.{i}."
        w.add_f32(f"dec.L{i}.ln1.w", ws.get_f32(f"{lp}self_attn_layer_norm.weight"))
        w.add_f32(f"dec.L{i}.ln1.b", ws.get_f32(f"{lp}self_attn_layer_norm.bias"))
        wq = ws.get_f32(f"{lp}self_attn.q_proj.weight")
        wk = ws.get_f32(f"{lp}self_attn.k_proj.weight")
        wv = ws.get_f32(f"{lp}self_attn.v_proj.weight")
        bq = ws.get_f32(f"{lp}self_attn.q_proj.bias")
        bk = ws.get_f32(f"{lp}self_attn.k_proj.bias")
        bv = ws.get_f32(f"{lp}self_attn.v_proj.bias")
        w.add_f16(f"dec.L{i}.self_qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"dec.L{i}.self_qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"dec.L{i}.self_out.w", ws.get_f32(f"{lp}self_attn.out_proj.weight"))
        w.add_f32(f"dec.L{i}.self_out.b", ws.get_f32(f"{lp}self_attn.out_proj.bias"))
        w.add_f32(f"dec.L{i}.ln2.w", ws.get_f32(f"{lp}encoder_attn_layer_norm.weight"))
        w.add_f32(f"dec.L{i}.ln2.b", ws.get_f32(f"{lp}encoder_attn_layer_norm.bias"))
        w.add_f16(f"dec.L{i}.cross_q.w", ws.get_f32(f"{lp}encoder_attn.q_proj.weight"))
        w.add_f32(f"dec.L{i}.cross_q.b", ws.get_f32(f"{lp}encoder_attn.q_proj.bias"))
        ck = ws.get_f32(f"{lp}encoder_attn.k_proj.weight")
        cv = ws.get_f32(f"{lp}encoder_attn.v_proj.weight")
        cbk = ws.get_f32(f"{lp}encoder_attn.k_proj.bias")
        cbv = ws.get_f32(f"{lp}encoder_attn.v_proj.bias")
        w.add_f16(f"dec.L{i}.cross_kv.w", np.concatenate([ck, cv], axis=0))
        w.add_f32(f"dec.L{i}.cross_kv.b", np.concatenate([cbk, cbv], axis=0))
        w.add_f16(f"dec.L{i}.cross_out.w", ws.get_f32(f"{lp}encoder_attn.out_proj.weight"))
        w.add_f32(f"dec.L{i}.cross_out.b", ws.get_f32(f"{lp}encoder_attn.out_proj.bias"))
        w.add_f32(f"dec.L{i}.ln3.w", ws.get_f32(f"{lp}final_layer_norm.weight"))
        w.add_f32(f"dec.L{i}.ln3.b", ws.get_f32(f"{lp}final_layer_norm.bias"))
        w.add_f16(f"dec.L{i}.fc1.w", ws.get_f32(f"{lp}fc1.weight"))
        w.add_f32(f"dec.L{i}.fc1.b", ws.get_f32(f"{lp}fc1.bias"))
        w.add_f16(f"dec.L{i}.fc2.w", ws.get_f32(f"{lp}fc2.weight"))
        w.add_f32(f"dec.L{i}.fc2.b", ws.get_f32(f"{lp}fc2.bias"))

    has_dec_final = int(ws.has(f"{pfx}decoder.layer_norm.weight"))
    if has_dec_final and not is_pre_ln:
        raise ValueError("Unsupported BART config: decoder.layer_norm with normalize_before=False")
    if has_dec_final:
        w.add_f32("dec.final_ln.w", ws.get_f32(f"{pfx}decoder.layer_norm.weight"))
        w.add_f32("dec.final_ln.b", ws.get_f32(f"{pfx}decoder.layer_norm.bias"))
    lm_key = "lm_head.weight" if ws.has("lm_head.weight") else tok_key
    lm_raw = ws.get_f32(lm_key)
    if lm_raw.shape != (vocab_size, d_model):
        raise ValueError(f"Unexpected {lm_key} shape {lm_raw.shape} vs ({vocab_size}, {d_model})")
    lm_w, vocab_size, vocab_pad = _pad_rows_8(lm_raw)
    w.add_f16("lm_head.w", lm_w)
    has_lm_bias = 0
    if ws.has("final_logits_bias"):
        w.add_f32("lm_head.b", ws.get_f32("final_logits_bias").reshape(vocab_size))
        has_lm_bias = 1
    return vocab_size, vocab_pad, has_dec_final, has_lm_bias


def _pack_bart_family(
    ws: Any, w: _TfwWriter, cfg_raw: dict[str, Any]
) -> dict[str, Any]:
    if bool(cfg_raw.get("static_position_embeddings", False)):
        raise ValueError("BART static_position_embeddings=True is not supported")

    pfx = "model." if ws.has("model.encoder.embed_positions.weight") else ""
    d_model = int(cfg_raw.get("d_model", 768))
    enc_layers = int(cfg_raw.get("encoder_layers", 6))
    has_decoder = ws.has(f"{pfx}decoder.layers.0.self_attn.q_proj.weight")
    dec_layers = int(cfg_raw.get("decoder_layers", enc_layers)) if has_decoder else 0
    num_heads = int(cfg_raw.get("encoder_attention_heads", 12))
    mlp_dim = int(cfg_raw.get("encoder_ffn_dim", d_model * 4))
    if d_model % num_heads != 0:
        raise ValueError(f"d_model={d_model} is not divisible by encoder_attention_heads={num_heads}")
    head_dim = d_model // num_heads

    if has_decoder:
        dec_heads = int(cfg_raw.get("decoder_attention_heads", num_heads))
        dec_ffn = int(cfg_raw.get("decoder_ffn_dim", mlp_dim))
        if dec_heads != num_heads:
            raise ValueError(
                f"Unsupported asymmetric heads: decoder_attention_heads={dec_heads} != encoder_attention_heads={num_heads}"
            )
        if dec_ffn != mlp_dim:
            raise ValueError(
                f"Unsupported asymmetric FFN: decoder_ffn_dim={dec_ffn} != encoder_ffn_dim={mlp_dim}"
            )

    is_pre_ln = int(bool(cfg_raw.get("normalize_before", False)))
    emb_scale = math.sqrt(d_model) if bool(cfg_raw.get("scale_embedding", False)) else 1.0
    act_type = _resolve_bart_activation(cfg_raw)

    tok_key = next(
        (
            cand
            for cand in (
                f"{pfx}shared.weight",
                f"{pfx}encoder.embed_tokens.weight",
                f"{pfx}decoder.embed_tokens.weight",
                "lm_head.weight",
            )
            if ws.has(cand)
        ),
        f"{pfx}encoder.embed_tokens.weight",
    )
    tok_w = ws.get_f32(tok_key)
    if tok_w.ndim != 2 or int(tok_w.shape[1]) != d_model:
        raise ValueError(f"Unexpected {tok_key} shape {tok_w.shape} for d_model={d_model}")
    vocab_size = int(tok_w.shape[0])
    cfg_vocab = cfg_raw.get("vocab_size")
    if cfg_vocab is not None and int(cfg_vocab) != vocab_size:
        raise ValueError(f"vocab_size mismatch: config={cfg_vocab} vs weights={vocab_size}")

    _validate_common_dims(
        d_model=d_model, enc_layers=enc_layers, dec_layers=dec_layers,
        num_heads=num_heads, head_dim=head_dim, mlp_dim=mlp_dim, vocab_size=vocab_size,
    )
    max_pos, has_emb_ln, has_enc_final = _pack_bart_encoder(ws, w, pfx, tok_w, enc_layers, is_pre_ln)

    has_dec_final, has_lm_head, has_lm_bias, vocab_pad = 0, 0, 0, vocab_size
    if has_decoder:
        vocab_size, vocab_pad, has_dec_final, has_lm_bias = _pack_bart_decoder(
            ws, w, pfx, dec_layers=dec_layers, d_model=d_model, vocab_size=vocab_size,
            tok_key=tok_key, has_emb_ln=has_emb_ln, is_pre_ln=is_pre_ln,
        )
        has_lm_head = 1

    pad_id = _single_token_id(cfg_raw.get("pad_token_id"), 1, "pad_token_id")
    start_id = _single_token_id(cfg_raw.get("decoder_start_token_id"), 2, "decoder_start_token_id")
    eos_id = _single_token_id(cfg_raw.get("eos_token_id"), 2, "eos_token_id")

    return {
        "d_model": d_model,
        "enc_layers": enc_layers,
        "dec_layers": dec_layers,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "mlp_dim": mlp_dim,
        "vocab_size": vocab_size,
        "vocab_size_pad": vocab_pad,
        "is_rms": 0,
        "is_pre_ln": is_pre_ln,
        "has_bias": 1,
        "has_pos_emb": 1,
        "max_pos": max_pos,
        "pos_offset": 2,
        "has_emb_ln": has_emb_ln,
        "emb_scale": emb_scale,
        "ln_eps": 1e-5,
        "has_rel_pos": 0,
        "per_layer_rel_bias": 0,
        "num_buckets": 0,
        "max_distance": 0,
        "attn_scale": 1.0 / math.sqrt(head_dim),
        "act_type": act_type,
        "has_enc_final_ln": has_enc_final,
        "has_dec_final_ln": has_dec_final,
        "has_lm_head": has_lm_head,
        "has_lm_bias": has_lm_bias,
        "lm_head_scale": 1.0,
        "tie_word_embeddings": int(bool(cfg_raw.get("tie_word_embeddings", True))),
        "pad_token_id": pad_id,
        "decoder_start_token_id": start_id,
        "eos_token_id": eos_id,
    }


_ARCH_TO_MODEL_TYPE = {
    "T5ForConditionalGeneration": "t5",
    "T5EncoderModel": "t5",
    "MT5ForConditionalGeneration": "mt5",
    "MT5EncoderModel": "mt5",
    "UMT5ForConditionalGeneration": "umt5",
    "UMT5EncoderModel": "umt5",
    "BartForConditionalGeneration": "bart",
    "MBartForConditionalGeneration": "mbart",
}


def _resolve_model_type(cfg_raw: dict[str, Any]) -> str:
    mt = str(cfg_raw.get("model_type", "") or "").strip().lower()
    if mt:
        return mt
    archs = cfg_raw.get("architectures") or []
    if isinstance(archs, list):
        for arch in archs:
            mapped = _ARCH_TO_MODEL_TYPE.get(str(arch))
            if mapped:
                return mapped
    return ""


_ALLOWED_TIED_WEIGHTS = frozenset({
    "shared.weight",
    "encoder.embed_tokens.weight",
    "decoder.embed_tokens.weight",
    "lm_head.weight",
    "model.shared.weight",
    "model.encoder.embed_tokens.weight",
    "model.decoder.embed_tokens.weight",
    "final_logits_bias",
    # Unused legacy key ignored by HF T5ForConditionalGeneration._keys_to_ignore_on_load_unexpected.
    "decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight",
})


def pack_t5bart_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: pathlib.Path,
    force: bool = False,
    *,
    precision: str = "fp16",
    align: int | None = None,
    page_size: int | None = None,
) -> pathlib.Path:
    """Pack a HF T5 / mT5 / UMT5 / BART / mBART checkpoint into `.tfw` + `.tfw.json`.

    ``precision="fp32"`` (T5 family) keeps every weight but ``lm_head`` in FP32 and makes the engine
    compute in FP32. The other packs do not change by a byte.
    """
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"precision={precision!r}, expected 'fp16' or 'fp32'")
    model_dir = load_backend_module("packers.vit").resolve_hf_model_dir(model_id_or_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type = _resolve_model_type(cfg_raw)

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = pathlib.Path(str(out_path) + ".json")

    ws = _TrackedWeightStore(model_dir)
    try:
        sig_parts = [
            f"{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
            for p in ws.source_files
        ]
        sig = hashlib.sha256(
            (":".join(sig_parts) + ":" + PACK_VERSION + (":fp32" if precision == "fp32" else "")).encode()
        ).hexdigest()[:16]
        if not force and out_path.exists() and meta_path.exists():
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

        writer_kw: dict[str, int] = {}
        if align is not None:
            writer_kw["align"] = align
        if page_size is not None:
            writer_kw["page_size"] = page_size
        with _TfwWriter(out_path, **writer_kw) as w:
            if model_type in ("t5", "mt5", "umt5"):
                config = _pack_t5_family(ws, w, cfg_raw, model_type, precision)
            elif model_type in ("bart", "mbart"):
                if precision != "fp16":
                    raise ValueError(f"precision={precision!r} is for the T5 family, not {model_type}")
                config = _pack_bart_family(ws, w, cfg_raw)
            else:
                raise ValueError(f"Unsupported model_type {model_type!r} for t5bart")

            unexpected = sorted(ws.keys() - ws.consumed - _ALLOWED_TIED_WEIGHTS)
            if unexpected:
                raise ValueError(
                    f"Unsupported extra weights in {model_type} checkpoint: {unexpected[:4]}"
                )

            total_bytes = w.finish()
        meta = {
            "version": 1,
            "sig": sig,
            "model_id": str(model_id_or_dir),
            "arch": model_type,
            "total_bytes": total_bytes,
            "config": config,
            "tensors": w.tensors,
        }
        atomic_write_text(meta_path, json.dumps(meta, indent=2))
        return out_path
    finally:
        ws.close()
