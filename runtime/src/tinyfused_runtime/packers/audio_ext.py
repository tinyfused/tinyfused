# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused Extended Audio Engine (ECAPA-TDNN, AST, MusicGen)."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]

from ._p90_tfw import _TrackedWeightStore, _pad_rows_8, _TfwWriter, detect_store_prefix
from ._tfw import atomic_write_text, load_backend_module

AST_PACK_VERSION = "audio_ext_ast_v2"
PACK_VERSION = AST_PACK_VERSION


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def _fold_conv1d_bn(conv: torch.nn.Conv1d, bn: torch.nn.BatchNorm1d | None = None) -> tuple[np.ndarray, np.ndarray]:
    w = _np32(conv.weight)
    b = _np32(conv.bias) if conv.bias is not None else np.zeros((w.shape[0],), np.float32)
    if bn is None:
        return w, b
    gamma = _np32(bn.weight) if bn.weight is not None else np.ones_like(b)
    beta = _np32(bn.bias) if bn.bias is not None else np.zeros_like(b)
    scale = gamma / np.sqrt(_np32(bn.running_var) + bn.eps)
    return (w * scale[:, None, None]).astype(np.float32), (beta + (b - _np32(bn.running_mean)) * scale).astype(np.float32)


def pack_ecapa_from_module(model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path) -> pathlib.Path:
    cfg = dict(config)
    cfg["mode"] = 0
    fc_w, emb_d, emb_pad = _pad_rows_8(_np32(model.fc.weight))
    cfg["emb_dim"] = emb_d
    cfg["emb_dim_pad"] = emb_pad
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    sw, sb = _fold_conv1d_bn(model.stem_c, model.stem_bn)
    w.add_f32("stem.w", sw)
    w.add_f32("stem.b", sb)
    for i, blk in enumerate(model.blocks):
        p = f"B{i}."
        t1w, t1b = _fold_conv1d_bn(blk.t1_c, blk.t1_bn)
        w.add_f16(f"{p}t1.w", t1w[:, :, 0])
        w.add_f32(f"{p}t1.b", t1b)
        for s, (rc, rbn) in enumerate(zip(blk.r2_c, blk.r2_bn)):
            rw, rb = _fold_conv1d_bn(rc, rbn)
            w.add_f32(f"{p}r{s}.w", rw)
            w.add_f32(f"{p}r{s}.b", rb)
        t2w, t2b = _fold_conv1d_bn(blk.t2_c, blk.t2_bn)
        w.add_f16(f"{p}t2.w", t2w[:, :, 0])
        w.add_f32(f"{p}t2.b", t2b)
        w.add_f16(f"{p}se1.w", _np32(blk.se1.weight))
        w.add_f32(f"{p}se1.b", _np32(blk.se1.bias))
        w.add_f16(f"{p}se2.w", _np32(blk.se2.weight))
        w.add_f32(f"{p}se2.b", _np32(blk.se2.bias))
    mw, mb = _fold_conv1d_bn(model.mfa_c, model.mfa_bn)
    w.add_f16("mfa.w", mw[:, :, 0])
    w.add_f32("mfa.b", mb)
    w.add_f16("asp1.w", _np32(model.asp1.weight))
    w.add_f32("asp1.b", _np32(model.asp1.bias))
    w.add_f16("asp2.w", _np32(model.asp2.weight))
    w.add_f32("asp2.b", _np32(model.asp2.bias))
    w.add_f16("fc.w", fc_w)
    w.add_f32("fc.b", _np32(model.fc.bias))
    total = w.finish()
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps({"version": 1, "arch": "ecapa_tdnn", "total_bytes": total, "config": cfg, "tensors": w.tensors}, indent=2))
    return out_path


def pack_ast_from_module(model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path, *, include_max_pos: bool = True) -> pathlib.Path:
    cfg = dict(config)
    cfg["mode"] = 1
    if include_max_pos:
        pos_np = _np32(model.pos_emb)
        cfg["max_pos"] = int(pos_np.shape[-2])
    hw, nc, ncp = _pad_rows_8(_np32(model.head.weight))
    cfg["num_classes"] = nc
    cfg["num_classes_pad"] = ncp
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    pw = _np32(model.patch.weight)  # [D, 1, kh, kw]
    w.add_f16("patch.w", np.ascontiguousarray(pw.transpose(0, 2, 3, 1).reshape(pw.shape[0], -1)))
    w.add_f32("patch.b", _np32(model.patch.bias))
    w.add_f32("cls_tok", _np32(model.cls_tok).reshape(-1))
    w.add_f32("dist_tok", _np32(model.dist_tok).reshape(-1))
    w.add_f32("pos_emb", _np32(model.pos_emb))
    for i, lyr in enumerate(model.layers):
        p = f"L{i}."
        w.add_f32(f"{p}ln1.w", _np32(lyr.ln1.weight))
        w.add_f32(f"{p}ln1.b", _np32(lyr.ln1.bias))
        w.add_f16(f"{p}qkv.w", np.concatenate([_np32(lyr.q.weight), _np32(lyr.k.weight), _np32(lyr.v.weight)], axis=0))
        w.add_f32(f"{p}qkv.b", np.concatenate([_np32(lyr.q.bias), _np32(lyr.k.bias), _np32(lyr.v.bias)], axis=0))
        w.add_f16(f"{p}out.w", _np32(lyr.out.weight))
        w.add_f32(f"{p}out.b", _np32(lyr.out.bias))
        w.add_f32(f"{p}ln2.w", _np32(lyr.ln2.weight))
        w.add_f32(f"{p}ln2.b", _np32(lyr.ln2.bias))
        w.add_f16(f"{p}fc1.w", _np32(lyr.fc1.weight))
        w.add_f32(f"{p}fc1.b", _np32(lyr.fc1.bias))
        w.add_f16(f"{p}fc2.w", _np32(lyr.fc2.weight))
        w.add_f32(f"{p}fc2.b", _np32(lyr.fc2.bias))
    w.add_f32("fin_ln.w", _np32(model.fin_ln.weight))
    w.add_f32("fin_ln.b", _np32(model.fin_ln.bias))
    w.add_f16("head.w", hw)
    w.add_f32("head.b", _np32(model.head.bias))
    total = w.finish()
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps({"version": 1, "arch": "ast", "total_bytes": total, "config": cfg, "tensors": w.tensors}, indent=2))
    return out_path


def validate_hf_ast_config(cfg_raw: dict[str, Any]) -> dict[str, Any]:
    """Validate HF ASTConfig and return normalized fields (W6 fail-closed)."""
    model_type = str(cfg_raw.get("model_type", "")).lower()
    if model_type != "audio-spectrogram-transformer":
        raise ValueError(
            f"Unsupported model_type={model_type!r}; expected 'audio-spectrogram-transformer'"
        )
    hidden_act = str(cfg_raw.get("hidden_act", "gelu")).lower()
    if hidden_act != "gelu":
        raise ValueError(f"Unsupported hidden_act={hidden_act!r}; only 'gelu' is supported")
    if not bool(cfg_raw.get("qkv_bias", True)):
        raise ValueError("qkv_bias=False is not supported")
    if cfg_raw.get("pruned_heads"):
        raise ValueError("pruned_heads is not supported")

    d_model = int(cfg_raw.get("hidden_size", 768))
    num_layers = int(cfg_raw.get("num_hidden_layers", 12))
    num_heads = int(cfg_raw.get("num_attention_heads", 12))
    mlp_dim = int(cfg_raw.get("intermediate_size", d_model * 4))
    ln_eps = float(cfg_raw.get("layer_norm_eps", 1e-12))
    patch_size = int(cfg_raw.get("patch_size", 16))
    freq_stride = int(cfg_raw.get("frequency_stride", 10))
    time_stride = int(cfg_raw.get("time_stride", 10))
    max_length = int(cfg_raw.get("max_length", 1024))
    num_mel_bins = int(cfg_raw.get("num_mel_bins", 128))

    if d_model <= 0 or (d_model % 4) != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 4, got {d_model}")
    if num_layers <= 0 or num_heads <= 0 or (d_model % num_heads) != 0:
        raise ValueError(f"Invalid num_hidden_layers={num_layers} or num_attention_heads={num_heads}")
    if mlp_dim <= 0 or (mlp_dim % 4) != 0:
        raise ValueError(f"intermediate_size must be a positive multiple of 4, got {mlp_dim}")
    if patch_size <= 0 or freq_stride <= 0 or time_stride <= 0:
        raise ValueError("patch_size, frequency_stride, and time_stride must be positive")
    if num_mel_bins < patch_size or max_length < patch_size:
        raise ValueError(f"Spectrogram ({num_mel_bins}x{max_length}) smaller than patch_size={patch_size}")
    if ln_eps <= 0.0:
        raise ValueError(f"layer_norm_eps must be positive, got {ln_eps}")

    ho = (num_mel_bins - patch_size) // freq_stride + 1
    wo = (max_length - patch_size) // time_stride + 1
    return {
        "mode": 1,
        "model_type": model_type,
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "head_dim": d_model // num_heads,
        "mlp_dim": mlp_dim,
        "hidden_act": hidden_act,
        "qkv_bias": 1,
        "ln_eps": ln_eps,
        "patch_h": patch_size,
        "patch_w": patch_size,
        "stride_h": freq_stride,
        "stride_w": time_stride,
        "max_length": max_length,
        "num_mel_bins": num_mel_bins,
        "max_pos": ho * wo + 2,
    }


def _ast_prefix(ws: _WeightStore) -> str:
    return detect_store_prefix(
        ws, ("audio_spectrogram_transformer.", ""), "embeddings.patch_embeddings.projection.weight"
    )


def _ast_layer_tensors(ws: Any, pfx: str, idx: int) -> dict[str, np.ndarray]:
    v4 = f"{pfx}encoder.layer.{idx}."
    v5 = f"{pfx}layers.{idx}."
    if ws.has(f"{v4}layernorm_before.weight"):
        lp = v4
        q_k, k_k, v_k, o_k = (
            f"{lp}attention.attention.query",
            f"{lp}attention.attention.key",
            f"{lp}attention.attention.value",
            f"{lp}attention.output.dense",
        )
        fc1_k, fc2_k = f"{lp}intermediate.dense", f"{lp}output.dense"
    elif ws.has(f"{v5}layernorm_before.weight"):
        lp = v5
        q_k, k_k, v_k, o_k = (
            f"{lp}attention.q_proj",
            f"{lp}attention.k_proj",
            f"{lp}attention.v_proj",
            f"{lp}attention.o_proj",
        )
        fc1_k, fc2_k = f"{lp}mlp.fc1", f"{lp}mlp.fc2"
    else:
        raise KeyError(f"Could not locate AST layer {idx} weights under {v4} or {v5}")
    return {
        "ln1.w": ws.get_f32(f"{lp}layernorm_before.weight"),
        "ln1.b": ws.get_f32(f"{lp}layernorm_before.bias"),
        "qkv.w": np.concatenate(
            [ws.get_f32(f"{q_k}.weight"), ws.get_f32(f"{k_k}.weight"), ws.get_f32(f"{v_k}.weight")],
            axis=0,
        ),
        "qkv.b": np.concatenate(
            [ws.get_f32(f"{q_k}.bias"), ws.get_f32(f"{k_k}.bias"), ws.get_f32(f"{v_k}.bias")],
            axis=0,
        ),
        "out.w": ws.get_f32(f"{o_k}.weight"),
        "out.b": ws.get_f32(f"{o_k}.bias"),
        "ln2.w": ws.get_f32(f"{lp}layernorm_after.weight"),
        "ln2.b": ws.get_f32(f"{lp}layernorm_after.bias"),
        "fc1.w": ws.get_f32(f"{fc1_k}.weight"),
        "fc1.b": ws.get_f32(f"{fc1_k}.bias"),
        "fc2.w": ws.get_f32(f"{fc2_k}.weight"),
        "fc2.b": ws.get_f32(f"{fc2_k}.bias"),
    }


def pack_hf_ast_weights(
    model_id_or_dir: str | pathlib.Path,
    out_path: str | pathlib.Path,
    force: bool = False,
    *,
    _sig_fn: Any = None,
) -> pathlib.Path:
    """Pack a real HF ASTModel / ASTForAudioClassification checkpoint into `.tfw` + `.tfw.json`."""
    model_dir = load_backend_module("packers.vit").resolve_hf_model_dir(model_id_or_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = validate_hf_ast_config(cfg_raw)

    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta_path = pathlib.Path(f"{out_p}.json")

    ws = _TrackedWeightStore(model_dir)
    try:
        sig_parts = [f"{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in ws.source_files]
        sig = (
            _sig_fn(sig_parts)
            if _sig_fn is not None
            else hashlib.sha256((":".join(sig_parts) + ":" + PACK_VERSION).encode()).hexdigest()[:16]
        )
        if not force and out_p.exists() and meta_path.exists():
            try:
                old = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = None
            if isinstance(old, dict) and old.get("sig") == sig:
                return out_p

        pfx = _ast_prefix(ws)
        w = _TfwWriter(out_p)
        pw = ws.get_f32(f"{pfx}embeddings.patch_embeddings.projection.weight")
        w.add_f16("patch.w", np.ascontiguousarray(pw.transpose(0, 2, 3, 1).reshape(pw.shape[0], -1)))
        w.add_f32("patch.b", ws.get_f32(f"{pfx}embeddings.patch_embeddings.projection.bias"))
        w.add_f32("cls_tok", ws.get_f32(f"{pfx}embeddings.cls_token").reshape(-1))
        w.add_f32("dist_tok", ws.get_f32(f"{pfx}embeddings.distillation_token").reshape(-1))
        pos = ws.get_f32(f"{pfx}embeddings.position_embeddings")
        if pos.ndim == 3 and pos.shape[0] == 1:
            pos = pos[0]
        if int(pos.shape[0]) != int(cfg["max_pos"]):
            raise ValueError(
                f"position_embeddings length {pos.shape[0]} != expected {cfg['max_pos']}"
            )
        w.add_f32("pos_emb", pos)

        for i in range(int(cfg["num_layers"])):
            lt = _ast_layer_tensors(ws, pfx, i)
            p = f"L{i}."
            for k in ("ln1.w", "ln1.b", "qkv.b", "out.b", "ln2.w", "ln2.b", "fc1.b", "fc2.b"):
                w.add_f32(f"{p}{k}", lt[k])
            for k in ("qkv.w", "out.w", "fc1.w", "fc2.w"):
                w.add_f16(f"{p}{k}", lt[k])

        w.add_f32("fin_ln.w", ws.get_f32(f"{pfx}layernorm.weight"))
        w.add_f32("fin_ln.b", ws.get_f32(f"{pfx}layernorm.bias"))

        has_head_ln = int(ws.has("classifier.layernorm.weight") and ws.has("classifier.layernorm.bias"))
        if has_head_ln:
            w.add_f32("head_ln.w", ws.get_f32("classifier.layernorm.weight"))
            w.add_f32("head_ln.b", ws.get_f32("classifier.layernorm.bias"))

        has_head = int(ws.has("classifier.dense.weight") and ws.has("classifier.dense.bias"))
        if has_head:
            hw, nc, ncp = _pad_rows_8(ws.get_f32("classifier.dense.weight"))
            w.add_f16("head.w", hw)
            w.add_f32("head.b", ws.get_f32("classifier.dense.bias"))
            cfg["num_classes"] = nc
            cfg["num_classes_pad"] = ncp
        else:
            cfg["num_classes"] = 0
            cfg["num_classes_pad"] = 0
        cfg["has_head"] = has_head
        cfg["has_head_ln"] = has_head_ln

        unexpected = sorted(ws.keys() - ws.consumed)
        if unexpected:
            raise ValueError(f"Unsupported extra weights in AST checkpoint: {unexpected[:4]}")

        total = w.finish()
        meta = {
            "version": 2,
            "sig": sig,
            "model_id": str(model_id_or_dir),
            "arch": "ast",
            "total_bytes": total,
            "config": cfg,
            "tensors": w.tensors,
        }
        atomic_write_text(meta_path, json.dumps(meta, indent=2))
        return out_p
    finally:
        ws.close()


def pack_musicgen_from_module(model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path, *, include_max_pos: bool = True) -> pathlib.Path:
    cfg = dict(config)
    cfg["mode"] = 2
    if include_max_pos:
        pos_np = _np32(model.pos_emb)
        cfg["max_pos"] = int(pos_np.shape[-2])
    V = int(cfg["codec_vocab"])
    cfg["codec_vocab_pad"] = ((V + 7) // 8) * 8
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f16("mg.emb", np.stack([_np32(e.weight) for e in model.embs], axis=0))
    w.add_f32("mg.pos", _np32(model.pos_emb))
    for i, lyr in enumerate(model.layers):
        p = f"L{i}."
        w.add_f32(f"{p}ln1.w", _np32(lyr.ln1.weight))
        w.add_f32(f"{p}ln1.b", _np32(lyr.ln1.bias))
        w.add_f16(f"{p}qkv.w", np.concatenate([_np32(lyr.q.weight), _np32(lyr.k.weight), _np32(lyr.v.weight)], axis=0))
        w.add_f16(f"{p}out.w", _np32(lyr.out.weight))
        w.add_f32(f"{p}lnxa.w", _np32(lyr.ln_xa.weight))
        w.add_f32(f"{p}lnxa.b", _np32(lyr.ln_xa.bias))
        w.add_f16(f"{p}xa.q", _np32(lyr.xa_q.weight))
        w.add_f16(f"{p}xa.k", _np32(lyr.xa_k.weight))
        w.add_f16(f"{p}xa.v", _np32(lyr.xa_v.weight))
        w.add_f16(f"{p}xa.o", _np32(lyr.xa_o.weight))
        w.add_f32(f"{p}ln2.w", _np32(lyr.ln2.weight))
        w.add_f32(f"{p}ln2.b", _np32(lyr.ln2.bias))
        w.add_f16(f"{p}fc1.w", _np32(lyr.fc1.weight))
        w.add_f16(f"{p}fc2.w", _np32(lyr.fc2.weight))
    w.add_f32("fin_ln.w", _np32(model.fin_ln.weight))
    w.add_f32("fin_ln.b", _np32(model.fin_ln.bias))
    heads = [_pad_rows_8(_np32(h.weight))[0] for h in model.heads]
    w.add_f16("mg.heads", np.concatenate(heads, axis=0))
    total = w.finish()
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps({"version": 1, "arch": "musicgen", "total_bytes": total, "config": cfg, "tensors": w.tensors}, indent=2))
    return out_path
