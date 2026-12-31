# SPDX-License-Identifier: MIT
"""Config-driven weight packer for TinyFused Wav2Vec2 / HuBERT / WavLM engine."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._p90_tfw import _TrackedWeightStore, _pad_rows_8, _TfwWriter, detect_store_prefix
from ._tfw import atomic_write_text, load_backend_module

PACK_VERSION = "wav2vec2_tfw_v2"
SUPPORTED_MODEL_TYPES = ("wav2vec2", "hubert", "wavlm")


def _validate_w2v_flags(cfg_raw: dict[str, Any]) -> tuple[str, int, str, str]:
    model_type = str(cfg_raw.get("model_type", "")).lower()
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type={model_type!r}; expected one of {SUPPORTED_MODEL_TYPES}"
        )
    feat_norm_str = str(cfg_raw.get("feat_extract_norm", "group")).lower()
    if feat_norm_str not in ("group", "layer"):
        raise ValueError(f"Unsupported feat_extract_norm={feat_norm_str!r}")
    feat_act = str(cfg_raw.get("feat_extract_activation", "gelu")).lower()
    if feat_act != "gelu":
        raise ValueError(f"Unsupported feat_extract_activation={feat_act!r}; only 'gelu' is supported")
    hidden_act = str(cfg_raw.get("hidden_act", "gelu")).lower()
    if hidden_act != "gelu":
        raise ValueError(f"Unsupported hidden_act={hidden_act!r}; only 'gelu' is supported")
    for bad, msg in (
        (bool(cfg_raw.get("add_adapter", False)), "Wav2Vec2/WavLM adapter layers (add_adapter=True) are not supported"),
        (bool(cfg_raw.get("conv_pos_batch_norm", False)), "conv_pos_batch_norm=True is not supported"),
        (not bool(cfg_raw.get("feat_proj_layer_norm", True)), "feat_proj_layer_norm=False is not supported"),
        (bool(cfg_raw.get("pruned_heads")), "pruned_heads is not supported"),
    ):
        if bad:
            raise ValueError(msg)
    pos_emb_type = cfg_raw.get("position_embeddings_type")
    if pos_emb_type not in (None, ""):
        raise ValueError(f"Unsupported position_embeddings_type={pos_emb_type!r}")
    return model_type, (1 if feat_norm_str == "layer" else 0), feat_act, hidden_act


def _validate_w2v_conv(cfg_raw: dict[str, Any]) -> tuple[list[int], list[int], list[int]]:
    conv_dim = [int(x) for x in cfg_raw.get("conv_dim", [512] * 7)]
    conv_kernel = [int(x) for x in cfg_raw.get("conv_kernel", [10, 3, 3, 3, 3, 2, 2])]
    conv_stride = [int(x) for x in cfg_raw.get("conv_stride", [5, 2, 2, 2, 2, 2, 2])]
    if not conv_dim or len(conv_dim) != len(conv_kernel) or len(conv_dim) != len(conv_stride):
        raise ValueError("Invalid conv_dim/conv_kernel/conv_stride lengths")
    if any(c <= 0 or (c % 4) != 0 for c in conv_dim):
        raise ValueError(f"conv_dim entries must be positive multiples of 4, got {conv_dim}")
    if any(k <= 0 for k in conv_kernel) or any(s <= 0 for s in conv_stride):
        raise ValueError("conv_kernel and conv_stride entries must be positive")
    return conv_dim, conv_kernel, conv_stride


def _validate_w2v_dims(cfg_raw: dict[str, Any], model_type: str) -> dict[str, Any]:
    D = int(cfg_raw.get("hidden_size", 768))
    L = int(cfg_raw.get("num_hidden_layers", 12))
    H = int(cfg_raw.get("num_attention_heads", 12))
    mlp_dim = int(cfg_raw.get("intermediate_size", D * 4))
    pos_k = int(cfg_raw.get("num_conv_pos_embeddings", 128))
    pos_g = int(cfg_raw.get("num_conv_pos_embedding_groups", 16))
    ln_eps = float(cfg_raw.get("layer_norm_eps", 1e-5))
    num_buckets = int(cfg_raw.get("num_buckets", 320))
    max_dist = int(cfg_raw.get("max_bucket_distance", 800))
    for bad, msg in (
        (D <= 0 or (D % 4) != 0, f"hidden_size must be a positive multiple of 4, got {D}"),
        (L <= 0 or H <= 0 or (D % H) != 0, f"Invalid num_hidden_layers={L} or num_attention_heads={H} for hidden_size={D}"),
        (mlp_dim <= 0 or (mlp_dim % 4) != 0, f"intermediate_size must be a positive multiple of 4, got {mlp_dim}"),
        (pos_k < 2 or (pos_k % 2) != 0, f"num_conv_pos_embeddings must be an even integer >= 2, got {pos_k}"),
        (pos_g <= 0 or (D % pos_g) != 0 or ((D // pos_g) % 4) != 0, f"hidden_size={D} must divide evenly by num_conv_pos_embedding_groups={pos_g} with per-group channels divisible by 4"),
        (ln_eps <= 0.0, f"layer_norm_eps must be positive, got {ln_eps}"),
        (model_type == "wavlm" and (num_buckets < 2 or (num_buckets % 2) != 0 or max_dist <= 0), f"Invalid WavLM bucket config: num_buckets={num_buckets}, max_bucket_distance={max_dist}"),
    ):
        if bad:
            raise ValueError(msg)
    return {
        "ln_eps": ln_eps, "hidden_dim": D, "num_layers": L, "num_heads": H, "head_dim": D // H,
        "mlp_dim": mlp_dim, "pos_conv_kernel": pos_k, "pos_conv_groups": pos_g,
        "conv_bias": int(bool(cfg_raw.get("conv_bias", False))),
        "do_stable_layer_norm": int(bool(cfg_raw.get("do_stable_layer_norm", False))),
        "num_buckets": num_buckets, "max_bucket_distance": max_dist,
    }


def validate_wav2vec2_config(cfg_raw: dict[str, Any]) -> dict[str, Any]:
    """Validate HF Wav2Vec2 / HuBERT / WavLM config and return normalized fields.

    Fails closed with ``ValueError`` for any unsupported architecture, activation,
    adapter, batch-norm positional conv, pruned heads, or misaligned geometry.
    """
    model_type, feat_norm, feat_act, hidden_act = _validate_w2v_flags(cfg_raw)
    conv_dim, conv_kernel, conv_stride = _validate_w2v_conv(cfg_raw)
    dims = _validate_w2v_dims(cfg_raw, model_type)
    return {
        "model_type": model_type,
        "conv_dim": conv_dim,
        "conv_kernel": conv_kernel,
        "conv_stride": conv_stride,
        "feat_extract_norm": feat_norm,
        "feat_extract_activation": feat_act,
        "hidden_act": hidden_act,
        **dims,
    }


def _detect_prefix(ws: Any) -> str:
    return detect_store_prefix(
        ws, ("wav2vec2.", "hubert.", "wavlm.", ""), "feature_extractor.conv_layers.0.conv.weight"
    )


def _extract_pos_conv_weight(ws: Any, pfx: str) -> np.ndarray:
    base = f"{pfx}encoder.pos_conv_embed.conv."
    if ws.has(f"{base}parametrizations.weight.original0"):
        g = ws.get_f32(f"{base}parametrizations.weight.original0").astype(np.float64)
        v = ws.get_f32(f"{base}parametrizations.weight.original1").astype(np.float64)
        norm_v = np.sqrt(np.sum(v * v, axis=(0, 1), keepdims=True))
        return (v * (g / np.maximum(norm_v, 1e-12))).astype(np.float32)
    if ws.has(f"{base}weight_g"):
        g = ws.get_f32(f"{base}weight_g").astype(np.float64)
        v = ws.get_f32(f"{base}weight_v").astype(np.float64)
        norm_v = np.sqrt(np.sum(v * v, axis=(0, 1), keepdims=True))
        return (v * (g / np.maximum(norm_v, 1e-12))).astype(np.float32)
    return ws.get_f32(f"{base}weight")


_WAV2VEC2_OPTIONAL_SUFFIXES = ("masked_spec_embed",)
_WAV2VEC2_OPTIONAL_PREFIXES = ("quantizer.", "project_q.", "project_hid.")


def _verify_wav2vec2_weights(ws: _TrackedWeightStore, model_type: str) -> None:
    extra = sorted(
        k
        for k in (ws.keys() - ws.consumed)
        if not k.endswith(_WAV2VEC2_OPTIONAL_SUFFIXES)
        and not k.startswith(_WAV2VEC2_OPTIONAL_PREFIXES)
    )
    if extra:
        raise ValueError(f"Unsupported extra weights in {model_type} checkpoint: {extra[:4]}")



_WAV2VEC2_TYPES = frozenset(
    {"wav2vec2", "hubert", "wavlm", "unispeech", "unispeech_sat", "data2vec-audio"}
)


def _validate_wav2vec2_config(cfg_raw: dict[str, Any], model_type: str) -> dict[str, Any]:
    if model_type not in _WAV2VEC2_TYPES:
        raise ValueError(f"Unsupported wav2vec2 model_type={model_type!r}")
    feat_act = str(cfg_raw.get("feat_extract_activation", "gelu")).lower()
    hidden_act = str(cfg_raw.get("hidden_act", "gelu")).lower()
    if feat_act != "gelu" or hidden_act != "gelu":
        raise ValueError(
            f"Unsupported wav2vec2 activations feat_extract_activation={feat_act!r}, hidden_act={hidden_act!r}"
        )
    feat_norm_str = str(cfg_raw.get("feat_extract_norm", "group")).lower()
    if feat_norm_str not in ("group", "layer"):
        raise ValueError(f"Unsupported wav2vec2 feat_extract_norm={feat_norm_str!r}")
    conv_dim = [int(x) for x in cfg_raw.get("conv_dim", [512] * 7)]
    conv_kernel = [int(x) for x in cfg_raw.get("conv_kernel", [10, 3, 3, 3, 3, 2, 2])]
    conv_stride = [int(x) for x in cfg_raw.get("conv_stride", [5, 2, 2, 2, 2, 2, 2])]
    if not conv_dim or not (len(conv_dim) == len(conv_kernel) == len(conv_stride)):
        raise ValueError("Mismatched wav2vec2 conv_dim/conv_kernel/conv_stride lengths")
    D = int(cfg_raw.get("hidden_size", 768))
    H = int(cfg_raw.get("num_attention_heads", 12))
    return {
        "model_type": model_type,
        "conv_dim": conv_dim,
        "conv_kernel": conv_kernel,
        "conv_stride": conv_stride,
        "conv_bias": int(bool(cfg_raw.get("conv_bias", False))),
        "feat_extract_norm": 1 if feat_norm_str == "layer" else 0,
        "feat_extract_activation": feat_act,
        "hidden_act": hidden_act,
        "ln_eps": float(cfg_raw.get("layer_norm_eps", 1e-5)),
        "hidden_dim": D,
        "num_layers": int(cfg_raw.get("num_hidden_layers", 12)),
        "num_heads": H,
        "head_dim": D // H,
        "mlp_dim": int(cfg_raw.get("intermediate_size", D * 4)),
        "pos_conv_kernel": int(cfg_raw.get("num_conv_pos_embeddings", 128)),
        "pos_conv_groups": int(cfg_raw.get("num_conv_pos_embedding_groups", 16)),
        "do_stable_layer_norm": int(bool(cfg_raw.get("do_stable_layer_norm", False))),
        "num_buckets": int(cfg_raw.get("num_buckets", 320)),
        "max_bucket_distance": int(cfg_raw.get("max_bucket_distance", 800)),
    }


def _compute_w2v_sig(ws: _TrackedWeightStore, _sig_fn: Any) -> str:
    sig_parts = [
        f"{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
        for p in ws.source_files
    ]
    if _sig_fn is not None:
        return _sig_fn(sig_parts)
    return hashlib.sha256(
        (":".join(sig_parts) + ":" + PACK_VERSION).encode()
    ).hexdigest()[:16]


def _is_w2v_cache_hit(
    out_path: pathlib.Path, meta_path: pathlib.Path, sig: str, force: bool
) -> bool:
    if force or not (out_path.exists() and meta_path.exists()):
        return False
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(old, dict) and old.get("sig") == sig


def _pack_w2v_frontend(
    w: _TfwWriter,
    ws: _TrackedWeightStore,
    pfx: str,
    norm_cfg: dict[str, Any],
    has_rel_pos: int,
) -> None:
    conv_dim = norm_cfg["conv_dim"]
    conv_kernel = norm_cfg["conv_kernel"]
    conv_bias = norm_cfg["conv_bias"]
    feat_norm = norm_cfg["feat_extract_norm"]
    D = norm_cfg["hidden_dim"]
    pos_k = norm_cfg["pos_conv_kernel"]
    pos_g = norm_cfg["pos_conv_groups"]

    # 1. Feature extractor conv layers
    for i in range(len(conv_dim)):
        cp = f"{pfx}feature_extractor.conv_layers.{i}."
        cw = ws.get_f32(f"{cp}conv.weight")
        if i == 0:
            w.add_f32("conv0.w", cw.reshape(conv_dim[0], conv_kernel[0]))
        else:
            # [C_out, C_in, K] -> [C_out, K * C_in]
            c_out, c_in, k = cw.shape
            w.add_f16(f"conv{i}.w", cw.transpose(0, 2, 1).reshape(c_out, k * c_in))
        if conv_bias:
            w.add_f32(f"conv{i}.b", ws.get_f32(f"{cp}conv.bias"))
        if i == 0 or feat_norm == 1:
            w.add_f32(f"conv{i}.ln.w", ws.get_f32(f"{cp}layer_norm.weight"))
            w.add_f32(f"conv{i}.ln.b", ws.get_f32(f"{cp}layer_norm.bias"))

    # 2. Feature projection
    w.add_f32("fp.ln.w", ws.get_f32(f"{pfx}feature_projection.layer_norm.weight"))
    w.add_f32("fp.ln.b", ws.get_f32(f"{pfx}feature_projection.layer_norm.bias"))
    w.add_f16("fp.proj.w", ws.get_f32(f"{pfx}feature_projection.projection.weight"))
    w.add_f32("fp.proj.b", ws.get_f32(f"{pfx}feature_projection.projection.bias"))

    # 3. Positional conv1d (weight_norm folded, split per group g -> [C_g, K * C_g])
    pos_w = _extract_pos_conv_weight(ws, pfx)  # [D, C_g, K]
    c_g = D // pos_g
    for g in range(pos_g):
        wg = pos_w[g * c_g : (g + 1) * c_g].transpose(0, 2, 1).reshape(c_g, pos_k * c_g)
        w.add_f16(f"pos_conv.w.g{g}", wg)
    w.add_f32("pos_conv.b", ws.get_f32(f"{pfx}encoder.pos_conv_embed.conv.bias"))
    w.add_f32("enc.ln.w", ws.get_f32(f"{pfx}encoder.layer_norm.weight"))
    w.add_f32("enc.ln.b", ws.get_f32(f"{pfx}encoder.layer_norm.bias"))

    if has_rel_pos:
        w.add_f32(
            "rel_attn_embed",
            ws.get_f32(f"{pfx}encoder.layers.0.attention.rel_attn_embed.weight"),
        )


def _pack_w2v_encoder_layers(
    w: _TfwWriter,
    ws: _TrackedWeightStore,
    pfx: str,
    num_layers: int,
    num_heads: int,
    has_rel_pos: int,
) -> None:
    for i in range(num_layers):
        lp = f"{pfx}encoder.layers.{i}."
        w.add_f32(f"L{i}.ln1.w", ws.get_f32(f"{lp}layer_norm.weight"))
        w.add_f32(f"L{i}.ln1.b", ws.get_f32(f"{lp}layer_norm.bias"))
        wq = ws.get_f32(f"{lp}attention.q_proj.weight")
        wk = ws.get_f32(f"{lp}attention.k_proj.weight")
        wv = ws.get_f32(f"{lp}attention.v_proj.weight")
        bq = ws.get_f32(f"{lp}attention.q_proj.bias")
        bk = ws.get_f32(f"{lp}attention.k_proj.bias")
        bv = ws.get_f32(f"{lp}attention.v_proj.bias")
        w.add_f16(f"L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"L{i}.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"L{i}.out.w", ws.get_f32(f"{lp}attention.out_proj.weight"))
        w.add_f32(f"L{i}.out.b", ws.get_f32(f"{lp}attention.out_proj.bias"))
        w.add_f32(f"L{i}.ln2.w", ws.get_f32(f"{lp}final_layer_norm.weight"))
        w.add_f32(f"L{i}.ln2.b", ws.get_f32(f"{lp}final_layer_norm.bias"))
        w.add_f16(f"L{i}.fc1.w", ws.get_f32(f"{lp}feed_forward.intermediate_dense.weight"))
        w.add_f32(f"L{i}.fc1.b", ws.get_f32(f"{lp}feed_forward.intermediate_dense.bias"))
        w.add_f16(f"L{i}.fc2.w", ws.get_f32(f"{lp}feed_forward.output_dense.weight"))
        w.add_f32(f"L{i}.fc2.b", ws.get_f32(f"{lp}feed_forward.output_dense.bias"))
        if has_rel_pos:
            w.add_f32(f"L{i}.gru.w", ws.get_f32(f"{lp}attention.gru_rel_pos_linear.weight"))
            w.add_f32(f"L{i}.gru.b", ws.get_f32(f"{lp}attention.gru_rel_pos_linear.bias"))
            w.add_f32(
                f"L{i}.gru.const",
                ws.get_f32(f"{lp}attention.gru_rel_pos_const").reshape(num_heads),
            )


def _build_w2v_meta_config(
    norm_cfg: dict[str, Any],
    model_type: str,
    strict_w6: bool,
    has_rel_pos: int,
    has_lm_head: int,
    vocab_size: int,
    vocab_size_pad: int,
) -> dict[str, Any]:
    D = norm_cfg["hidden_dim"]
    H = norm_cfg["num_heads"]
    config: dict[str, Any] = {}
    if strict_w6:
        config["model_type"] = model_type
    config.update(
        {
            "conv_dim": norm_cfg["conv_dim"],
            "conv_kernel": norm_cfg["conv_kernel"],
            "conv_stride": norm_cfg["conv_stride"],
            "conv_bias": norm_cfg["conv_bias"],
            "feat_extract_norm": norm_cfg["feat_extract_norm"],
        }
    )
    if strict_w6:
        config["feat_extract_activation"] = norm_cfg["feat_extract_activation"]
        config["hidden_act"] = norm_cfg["hidden_act"]
    config.update(
        {
            "ln_eps": norm_cfg["ln_eps"],
            "hidden_dim": D,
            "num_layers": norm_cfg["num_layers"],
            "num_heads": H,
            "head_dim": D // H,
            "mlp_dim": norm_cfg["mlp_dim"],
            "pos_conv_kernel": norm_cfg["pos_conv_kernel"],
            "pos_conv_groups": norm_cfg["pos_conv_groups"],
            "do_stable_layer_norm": norm_cfg["do_stable_layer_norm"],
            "has_rel_pos": has_rel_pos,
            "num_buckets": norm_cfg["num_buckets"],
            "max_bucket_distance": norm_cfg["max_bucket_distance"],
            "has_lm_head": has_lm_head,
            "vocab_size": vocab_size,
            "vocab_size_pad": vocab_size_pad,
        }
    )
    return config


def pack_wav2vec2_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: pathlib.Path,
    force: bool = False,
    *,
    strict_w6: bool = True,
    _sig_fn: Any = None,
) -> pathlib.Path:
    """Pack a HF Wav2Vec2 / HuBERT / WavLM checkpoint into `.tfw` + `.tfw.json`."""
    model_dir = load_backend_module("packers.vit").resolve_hf_model_dir(model_id_or_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if strict_w6:
        norm_cfg = validate_wav2vec2_config(cfg_raw)
        model_type = norm_cfg["model_type"]
    else:
        model_type = str(cfg_raw.get("model_type", "wav2vec2")).lower()
        norm_cfg = _validate_wav2vec2_config(cfg_raw, model_type)

    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = pathlib.Path(str(out_path) + ".json")

    ws = _TrackedWeightStore(model_dir)
    try:
        sig = _compute_w2v_sig(ws, _sig_fn)
        if _is_w2v_cache_hit(out_path, meta_path, sig, force):
            return out_path

        pfx = _detect_prefix(ws)
        has_rel_pos = int(
            model_type == "wavlm"
            or ws.has(f"{pfx}encoder.layers.0.attention.rel_attn_embed.weight")
        )

        w = _TfwWriter(out_path)
        _pack_w2v_frontend(w, ws, pfx, norm_cfg, has_rel_pos)
        _pack_w2v_encoder_layers(
            w, ws, pfx, norm_cfg["num_layers"], norm_cfg["num_heads"], has_rel_pos
        )

        # 5. Optional CTC lm_head
        has_lm_head = int(ws.has("lm_head.weight"))
        vocab_size = 0
        vocab_size_pad = 0
        if has_lm_head:
            hw, vocab_size, vocab_size_pad = _pad_rows_8(ws.get_f32("lm_head.weight"))
            w.add_f16("lm_head.w", hw)
            w.add_f32("lm_head.b", ws.get_f32("lm_head.bias"))

        _verify_wav2vec2_weights(ws, model_type)
        total_bytes = w.finish()
        config = _build_w2v_meta_config(
            norm_cfg, model_type, strict_w6, has_rel_pos, has_lm_head, vocab_size, vocab_size_pad
        )
        meta = {
            "version": 2 if strict_w6 else 1,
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
