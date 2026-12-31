# SPDX-License-Identifier: MIT
"""Weight packer for TinyFused Swin Transformer & SegFormer Engine (Package 14)."""

from __future__ import annotations

import json
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np  # type: ignore[import-not-found]

if TYPE_CHECKING:
    import torch  # type: ignore[import-not-found]
    from torch import nn

from ._p90_tfw import _pad_rows_8, _TfwWriter, conv_nhwc as _conv_nhwc, mark_module_params as _mark_params
from ._tfw import atomic_write_text


# Bump when the tensors in the file change. v2: the SegFormer decode head is stored folded.
FORMAT_VERSION = 2
PACK_VERSION = "swin_segformer_tfw_v2"


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().float().numpy()


def _bias32(layer: Any, dim: int) -> np.ndarray:
    b = getattr(layer, "bias", None)
    if b is None:
        return np.zeros((dim,), dtype=np.float32)
    return _np32(b)


def _add_folded_decode_head(
    w: _TfwWriter,
    projections: list[tuple[np.ndarray, np.ndarray]],
    fuse_chunks: list[np.ndarray],
    scale: np.ndarray,
    bias: np.ndarray,
) -> None:
    """Fold the per-stage projections of the SegFormer decode head into its ``linear_fuse`` weight.

    Up to the ReLU the head is ``scale * (sum_s F_s @ up(P_s @ x_s + p_s)) + bias``. Bilinear upsampling works per
    channel with weights that add up to one, so it commutes with ``F_s`` and keeps constants:
    ``scale * sum_s up((F_s @ P_s) @ x_s) + (bias + scale * sum_s F_s @ p_s)``. The products are formed in FP64 and
    rounded to FP16 once. One power of two per output channel, shared by the stages, moves small products out of the
    FP16 subnormal range and is undone in the FP32 scale.
    """
    folded = []
    bias64 = bias.astype(np.float64)
    for (proj_w, proj_b), chunk in zip(projections, fuse_chunks, strict=True):
        f64 = chunk.astype(np.float64)
        folded.append(f64 @ proj_w.astype(np.float64))
        bias64 = bias64 + scale * (f64 @ proj_b.astype(np.float64))
    peak = np.max([np.abs(a).max(axis=1) for a in folded], axis=0)
    unit = np.exp2(np.floor(np.log2(np.where(peak > 0.0, peak, 1.0))))
    for s, a in enumerate(folded):
        w.add_f16(f"S{s}.fold.w", a / unit[:, None])
    w.add_f32("fold.scale", scale * unit)
    w.add_f32("fold.b", bias64)


def pack_swin_from_module(model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path) -> pathlib.Path:
    cfg = dict(config)
    cfg["mode"] = 0
    hw, nc, ncp = _pad_rows_8(_np32(model.head.weight))
    cfg["num_classes"] = nc
    cfg["num_classes_pad"] = ncp
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    w.add_f16("stem.w", _conv_nhwc(model.stem))
    w.add_f32("stem.b", _np32(model.stem.bias))
    w.add_f32("stem.ln.w", _np32(model.stem_ln.weight))
    w.add_f32("stem.ln.b", _np32(model.stem_ln.bias))

    for s, st in enumerate(model.stages):
        for b, blk in enumerate(st.blocks):
            p = f"S{s}.B{b}."
            w.add_f32(f"{p}ln1.w", _np32(blk.ln1.weight))
            w.add_f32(f"{p}ln1.b", _np32(blk.ln1.bias))
            w.add_f16(f"{p}qkv.w", _np32(blk.qkv.weight))
            w.add_f32(f"{p}qkv.b", _np32(blk.qkv.bias))
            w.add_f32(f"{p}rpb", _np32(blk.rpb))
            if blk.attn_mask is not None:
                w.add_f32(f"{p}mask", _np32(blk.attn_mask))
            w.add_f16(f"{p}proj.w", _np32(blk.proj.weight))
            w.add_f32(f"{p}proj.b", _np32(blk.proj.bias))
            w.add_f32(f"{p}ln2.w", _np32(blk.ln2.weight))
            w.add_f32(f"{p}ln2.b", _np32(blk.ln2.bias))
            w.add_f16(f"{p}fc1.w", _np32(blk.fc1.weight))
            w.add_f32(f"{p}fc1.b", _np32(blk.fc1.bias))
            w.add_f16(f"{p}fc2.w", _np32(blk.fc2.weight))
            w.add_f32(f"{p}fc2.b", _np32(blk.fc2.bias))
        if st.merge_ln is not None:
            w.add_f32(f"S{s}.M.ln.w", _np32(st.merge_ln.weight))
            w.add_f32(f"S{s}.M.ln.b", _np32(st.merge_ln.bias))
            w.add_f16(f"S{s}.M.fc.w", _np32(st.merge_fc.weight))

    w.add_f32("fin.ln.w", _np32(model.fin_ln.weight))
    w.add_f32("fin.ln.b", _np32(model.fin_ln.bias))
    w.add_f16("head.w", hw)
    w.add_f32("head.b", _np32(model.head.bias))
    total = w.finish()
    atomic_write_text(
        pathlib.Path(f"{out_path}.json"),
        json.dumps({"version": FORMAT_VERSION, "arch": "swin", "total_bytes": total, "config": cfg, "tensors": w.tensors}, indent=2),
    )
    return out_path


def pack_segformer_from_module(model: Any, config: dict[str, Any], tfw_path: str | pathlib.Path) -> pathlib.Path:
    cfg = dict(config)
    cfg["mode"] = 1
    hw, nc, ncp = _pad_rows_8(_np32(model.head.weight))
    cfg["num_classes"] = nc
    cfg["num_classes_pad"] = ncp
    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)

    for s, st in enumerate(model.stages):
        sp = f"S{s}."
        w.add_f16(f"{sp}pe.w", _conv_nhwc(st.pe))
        w.add_f32(f"{sp}pe.b", _np32(st.pe.bias))
        w.add_f32(f"{sp}peln.w", _np32(st.pe_ln.weight))
        w.add_f32(f"{sp}peln.b", _np32(st.pe_ln.bias))
        for b, blk in enumerate(st.blocks):
            p = f"{sp}B{b}."
            w.add_f32(f"{p}ln1.w", _np32(blk.ln1.weight))
            w.add_f32(f"{p}ln1.b", _np32(blk.ln1.bias))
            w.add_f16(f"{p}q.w", _np32(blk.q.weight))
            w.add_f32(f"{p}q.b", _np32(blk.q.bias))
            w.add_f16(f"{p}k.w", _np32(blk.k.weight))
            w.add_f32(f"{p}k.b", _np32(blk.k.bias))
            w.add_f16(f"{p}v.w", _np32(blk.v.weight))
            w.add_f32(f"{p}v.b", _np32(blk.v.bias))
            w.add_f16(f"{p}o.w", _np32(blk.o.weight))
            w.add_f32(f"{p}o.b", _np32(blk.o.bias))
            if blk.sr is not None:
                w.add_f16(f"{p}sr.w", _conv_nhwc(blk.sr))
                w.add_f32(f"{p}sr.b", _np32(blk.sr.bias))
                w.add_f32(f"{p}srln.w", _np32(blk.sr_ln.weight))
                w.add_f32(f"{p}srln.b", _np32(blk.sr_ln.bias))
            w.add_f32(f"{p}ln2.w", _np32(blk.ln2.weight))
            w.add_f32(f"{p}ln2.b", _np32(blk.ln2.bias))
            w.add_f16(f"{p}fc1.w", _np32(blk.fc1.weight))
            w.add_f32(f"{p}fc1.b", _np32(blk.fc1.bias))
            w.add_f32(f"{p}dw.w", np.ascontiguousarray(_np32(blk.dw.weight)[:, 0, :, :]))
            w.add_f32(f"{p}dw.b", _np32(blk.dw.bias))
            w.add_f16(f"{p}fc2.w", _np32(blk.fc2.weight))
            w.add_f32(f"{p}fc2.b", _np32(blk.fc2.bias))
        w.add_f32(f"{sp}fln.w", _np32(st.fin_ln.weight))
        w.add_f32(f"{sp}fln.b", _np32(st.fin_ln.bias))

    fuse_w = _np32(model.fuse.weight)
    _add_folded_decode_head(
        w,
        [(_np32(st.dec.weight), _np32(st.dec.bias)) for st in model.stages],
        np.split(fuse_w, 4, axis=1),
        np.ones((fuse_w.shape[0],), dtype=np.float64),
        _np32(model.fuse.bias),
    )
    w.add_f16("head.w", hw)
    w.add_f32("head.b", _np32(model.head.bias))
    total = w.finish()
    atomic_write_text(
        pathlib.Path(f"{out_path}.json"),
        json.dumps({"version": FORMAT_VERSION, "arch": "segformer", "total_bytes": total, "config": cfg, "tensors": w.tensors}, indent=2),
    )
    return out_path


def _validate_hf_swin_config(cfg: Any) -> None:
    if cfg is None or getattr(cfg, "model_type", None) != "swin":
        raise ValueError(f"Unsupported Swin config model_type={getattr(cfg, 'model_type', None)!r}")
    act = str(getattr(cfg, "hidden_act", "gelu")).lower()
    if act != "gelu":
        raise ValueError(f"Unsupported Swin hidden_act={act!r}")
    if bool(getattr(cfg, "use_absolute_embeddings", False)):
        raise ValueError("Swin use_absolute_embeddings=True is not supported")
    if not bool(getattr(cfg, "qkv_bias", True)):
        raise ValueError("Swin qkv_bias=False is not supported")
    if getattr(cfg, "pruned_heads", None):
        raise ValueError("Swin pruned_heads is not supported")
    depths = list(getattr(cfg, "depths", ()))
    heads = list(getattr(cfg, "num_heads", ()))
    if not depths or len(depths) != len(heads):
        raise ValueError(f"Invalid Swin depths={depths} / num_heads={heads}")


def _expand_swin_rpb(attn_self: Any, ws: int) -> np.ndarray:
    table = attn_self.relative_position_bias_table.detach().cpu().float()
    index = attn_self.relative_position_index.detach().cpu().long().view(-1)
    rpb = table[index].view(ws * ws, ws * ws, -1).permute(2, 0, 1).contiguous()
    return np.ascontiguousarray(rpb.numpy(), dtype=np.float32)


def _hf_swin_layers(blk: Any) -> tuple[Any, ...]:
    """Return query, key, value, output, fc1, fc2 and the owner of the position table, for old and new transformers."""
    attn = blk.attention
    if hasattr(blk, "mlp"):
        return attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, blk.mlp.fc1, blk.mlp.fc2, attn.relative_position_bias
    own = attn.self
    return own.query, own.key, own.value, attn.output.dense, blk.intermediate.dense, blk.output.dense, own


def _verify_params(model: Any, used: set[int], arch: str) -> None:
    extra = [name for name, p in model.named_parameters() if id(p) not in used]
    if extra:
        raise ValueError(f"{arch} model has unsupported extra parameters: {extra[:4]}")


def _pack_hf_swin_block(
    w: _TfwWriter, prefix: str, blk: Any, ws: int, used: set[int]
) -> None:
    query, key, value, out, fc1, fc2, positions = _hf_swin_layers(blk)
    _mark_params(
        used,
        blk.layernorm_before,
        query,
        key,
        value,
        out,
        blk.layernorm_after,
        fc1,
        fc2,
        positions.relative_position_bias_table,
    )
    q_w, k_w, v_w = _np32(query.weight), _np32(key.weight), _np32(value.weight)
    dim = q_w.shape[0]
    qkv_w = np.ascontiguousarray(np.concatenate([q_w, k_w, v_w], axis=0))
    qkv_b = np.ascontiguousarray(
        np.concatenate([_bias32(query, dim), _bias32(key, dim), _bias32(value, dim)])
    )
    w.add_f32(f"{prefix}ln1.w", _np32(blk.layernorm_before.weight))
    w.add_f32(f"{prefix}ln1.b", _np32(blk.layernorm_before.bias))
    w.add_f16(f"{prefix}qkv.w", qkv_w)
    w.add_f32(f"{prefix}qkv.b", qkv_b)
    w.add_f32(f"{prefix}rpb", _expand_swin_rpb(positions, ws))
    w.add_f16(f"{prefix}proj.w", _np32(out.weight))
    w.add_f32(f"{prefix}proj.b", _bias32(out, dim))
    w.add_f32(f"{prefix}ln2.w", _np32(blk.layernorm_after.weight))
    w.add_f32(f"{prefix}ln2.b", _np32(blk.layernorm_after.bias))
    fc1_w = _np32(fc1.weight)
    w.add_f16(f"{prefix}fc1.w", fc1_w)
    w.add_f32(f"{prefix}fc1.b", _bias32(fc1, fc1_w.shape[0]))
    w.add_f16(f"{prefix}fc2.w", _np32(fc2.weight))
    w.add_f32(f"{prefix}fc2.b", _bias32(fc2, dim))


def pack_hf_swin(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a Hugging Face ``SwinForImageClassification`` or ``SwinModel`` into `.tfw`."""
    from torch import nn

    cfg = getattr(model, "config", None)
    _validate_hf_swin_config(cfg)
    if cfg is None:
        raise RuntimeError("failed to resolve Swin/SegFormer model config")
    is_cls = hasattr(model, "swin") and hasattr(model, "classifier")
    backbone = model.swin if is_cls else model
    if not (hasattr(backbone, "embeddings") and hasattr(backbone, "encoder")):
        raise ValueError("Model does not expose Swin embeddings/encoder")

    in_c = int(getattr(cfg, "num_channels", 3))
    patch_size = int(getattr(cfg, "patch_size", 4))
    ws = int(getattr(cfg, "window_size", 7))
    embed_dim = int(getattr(cfg, "embed_dim", 96))
    depths = [int(d) for d in cfg.depths]
    num_heads = [int(h) for h in cfg.num_heads]
    ln_eps = float(getattr(backbone.embeddings.norm, "eps", getattr(cfg, "layer_norm_eps", 1e-5)))

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    used_params: set[int] = set()
    proj = backbone.embeddings.patch_embeddings.projection
    _mark_params(used_params, proj, backbone.embeddings.norm)
    w.add_f16("stem.w", _conv_nhwc(proj))
    w.add_f32("stem.b", _bias32(proj, embed_dim))
    w.add_f32("stem.ln.w", _np32(backbone.embeddings.norm.weight))
    w.add_f32("stem.ln.b", _np32(backbone.embeddings.norm.bias))

    actual_depths = [len(stage.blocks) for stage in backbone.encoder.layers]
    if actual_depths != depths:
        raise ValueError(
            f"Swin config depths={depths} != actual stage block counts={actual_depths}"
        )

    stages_cfg: list[dict[str, Any]] = []
    for s, stage in enumerate(backbone.encoder.layers):
        dim = embed_dim * (2**s)
        mlp_dim = int(_hf_swin_layers(stage.blocks[0])[4].out_features)
        has_merge = 1 if stage.downsample is not None else 0
        stages_cfg.append({
            "dim": dim, "depth": len(stage.blocks), "heads": num_heads[s],
            "mlp_dim": mlp_dim, "win_size": ws, "has_merge": has_merge,
        })
        for b, blk in enumerate(stage.blocks):
            _pack_hf_swin_block(w, f"S{s}.B{b}.", blk, ws, used_params)
        if stage.downsample is not None:
            _mark_params(used_params, stage.downsample.norm, stage.downsample.reduction)
            w.add_f32(f"S{s}.M.ln.w", _np32(stage.downsample.norm.weight))
            w.add_f32(f"S{s}.M.ln.b", _np32(stage.downsample.norm.bias))
            w.add_f16(f"S{s}.M.fc.w", _np32(stage.downsample.reduction.weight))

    _mark_params(used_params, backbone.layernorm)
    w.add_f32("fin.ln.w", _np32(backbone.layernorm.weight))
    w.add_f32("fin.ln.b", _np32(backbone.layernorm.bias))

    nc, ncp = 0, 0
    if is_cls:
        if not isinstance(model.classifier, nn.Linear):
            raise ValueError("SwinForImageClassification classifier must be nn.Linear")
        _mark_params(used_params, model.classifier)
        hw, nc, ncp = _pad_rows_8(_np32(model.classifier.weight))
        w.add_f16("head.w", hw)
        w.add_f32("head.b", _bias32(model.classifier, nc))
    _verify_params(model, used_params, "Swin")

    packed_cfg: dict[str, Any] = {
        "mode": 0,
        "model_type": "swin",
        "in_c": in_c,
        "patch_size": patch_size,
        "window_size": ws,
        "embed_dim": embed_dim,
        "depths": depths,
        "num_heads": num_heads,
        "hidden_act": "gelu",
        "is_classifier": int(is_cls),
        "num_classes": nc,
        "num_classes_pad": ncp,
        "ln_eps": ln_eps,
        "stages": stages_cfg,
    }
    total = w.finish()
    atomic_write_text(
        pathlib.Path(f"{out_path}.json"),
        json.dumps({"version": FORMAT_VERSION, "arch": "hf_swin", "total_bytes": total, "config": packed_cfg, "tensors": w.tensors}, indent=2),
    )
    return out_path


def _validate_hf_segformer_config(cfg: Any, model: Any) -> None:
    if cfg is None or getattr(cfg, "model_type", None) != "segformer":
        raise ValueError(f"Unsupported SegFormer config model_type={getattr(cfg, 'model_type', None)!r}")
    act = str(getattr(cfg, "hidden_act", "gelu")).lower()
    if act != "gelu":
        raise ValueError(f"Unsupported SegFormer hidden_act={act!r}")
    if int(getattr(cfg, "num_encoder_blocks", 0)) != 4:
        raise ValueError(f"SegFormer requires 4 encoder blocks, got {getattr(cfg, 'num_encoder_blocks', None)}")
    if not (hasattr(model, "segformer") and hasattr(model, "decode_head")):
        raise ValueError("SegFormer model must expose segformer and decode_head")


def _hf_segformer_stages(model: Any) -> list[tuple[Any, list[Any], Any]]:
    """Return patch embedding, blocks and final norm of every stage, for old and new transformers."""
    backbone = model.segformer
    if hasattr(backbone, "stages"):
        return [(st.patch_embeddings, list(st.blocks), st.layer_norm) for st in backbone.stages]
    enc = backbone.encoder
    return [(pe, list(blocks), ln) for pe, blocks, ln in zip(enc.patch_embeddings, enc.block, enc.layer_norm, strict=True)]


def _hf_segformer_layers(blk: Any) -> tuple[Any, ...]:
    """Return norm 1, norm 2, query, key, value, output, fc1, fc2 and the reduction's convolution and norm."""
    attn, mlp = blk.attention, blk.mlp
    if hasattr(attn, "q_proj"):
        red = getattr(attn, "sequence_reduction", None)
        return (
            blk.layernorm_before, blk.layernorm_after, attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
            mlp.fc1, mlp.fc2, getattr(red, "sequence_reduction", None), getattr(red, "layer_norm", None),
        )
    own = attn.self
    return (
        blk.layer_norm_1, blk.layer_norm_2, own.query, own.key, own.value, attn.output.dense,
        mlp.dense1, mlp.dense2, getattr(own, "sr", None), getattr(own, "layer_norm", None),
    )


def _pack_hf_seg_block(
    w: _TfwWriter, prefix: str, blk: Any, sr_ratio: int, used: set[int]
) -> None:
    ln1, ln2, query, key, value, out, fc1, fc2, sr, sr_ln = _hf_segformer_layers(blk)
    dw_conv = blk.mlp.dwconv.dwconv
    _mark_params(used, ln1, ln2, query, key, value, out, fc1, fc2, dw_conv)
    if sr_ratio > 1:
        _mark_params(used, sr, sr_ln)
    dim = int(query.out_features)
    w.add_f32(f"{prefix}ln1.w", _np32(ln1.weight))
    w.add_f32(f"{prefix}ln1.b", _np32(ln1.bias))
    w.add_f16(f"{prefix}q.w", _np32(query.weight))
    w.add_f32(f"{prefix}q.b", _bias32(query, dim))
    w.add_f16(f"{prefix}k.w", _np32(key.weight))
    w.add_f32(f"{prefix}k.b", _bias32(key, dim))
    w.add_f16(f"{prefix}v.w", _np32(value.weight))
    w.add_f32(f"{prefix}v.b", _bias32(value, dim))
    w.add_f16(f"{prefix}o.w", _np32(out.weight))
    w.add_f32(f"{prefix}o.b", _bias32(out, dim))
    if sr_ratio > 1:
        w.add_f16(f"{prefix}sr.w", _conv_nhwc(sr))
        w.add_f32(f"{prefix}sr.b", _bias32(sr, dim))
        w.add_f32(f"{prefix}srln.w", _np32(sr_ln.weight))
        w.add_f32(f"{prefix}srln.b", _np32(sr_ln.bias))
    w.add_f32(f"{prefix}ln2.w", _np32(ln2.weight))
    w.add_f32(f"{prefix}ln2.b", _np32(ln2.bias))
    fc1_w = _np32(fc1.weight)
    mlp_dim = fc1_w.shape[0]
    w.add_f16(f"{prefix}fc1.w", fc1_w)
    w.add_f32(f"{prefix}fc1.b", _bias32(fc1, mlp_dim))
    dw_conv = blk.mlp.dwconv.dwconv
    w.add_f32(f"{prefix}dw.w", np.ascontiguousarray(_np32(dw_conv.weight)[:, 0, :, :]))
    w.add_f32(f"{prefix}dw.b", _bias32(dw_conv, mlp_dim))
    w.add_f16(f"{prefix}fc2.w", _np32(fc2.weight))
    w.add_f32(f"{prefix}fc2.b", _bias32(fc2, dim))


def _pack_hf_seg_decode_head(
    w: _TfwWriter, head: Any, dec_dim: int, used: set[int]
) -> tuple[int, int]:
    # HF SegformerDecodeHead concatenates [stage3, stage2, stage1, stage0] before linear_fuse, so stage s reads
    # chunk 3 - s of the fuse weight.
    fuse_w = _np32(head.linear_fuse.weight).reshape(dec_dim, 4 * dec_dim)
    projections = head.linear_projections if hasattr(head, "linear_projections") else head.linear_c
    bn = head.batch_norm
    _mark_params(used, head.linear_fuse, bn, head.classifier, *(lin.proj for lin in projections))
    ones, zeros = np.ones((dec_dim,)), np.zeros((dec_dim,))
    gamma = _np32(bn.weight).astype(np.float64) if bn.weight is not None else ones
    beta = _np32(bn.bias).astype(np.float64) if bn.bias is not None else zeros
    bn_scale = gamma / np.sqrt(_np32(bn.running_var).astype(np.float64) + float(bn.eps))
    fuse_b = beta + (_bias32(head.linear_fuse, dec_dim).astype(np.float64) - _np32(bn.running_mean)) * bn_scale
    _add_folded_decode_head(
        w,
        [(_np32(lin.proj.weight), _bias32(lin.proj, dec_dim)) for lin in projections],
        np.split(fuse_w, 4, axis=1)[::-1],
        bn_scale,
        fuse_b,
    )

    cls_w = _np32(head.classifier.weight).reshape(head.classifier.out_channels, dec_dim)
    hw, nc, ncp = _pad_rows_8(cls_w)
    w.add_f16("head.w", hw)
    w.add_f32("head.b", _bias32(head.classifier, nc))
    return nc, ncp


def pack_hf_segformer(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Pack a Hugging Face ``SegformerForSemanticSegmentation`` into `.tfw`."""
    cfg = getattr(model, "config", None)
    _validate_hf_segformer_config(cfg, model)
    if cfg is None:
        raise RuntimeError("failed to resolve Swin/SegFormer model config")
    stages = _hf_segformer_stages(model)
    head = model.decode_head
    in_c = int(getattr(cfg, "num_channels", 3))
    dec_dim = int(getattr(cfg, "decoder_hidden_size", 256))
    pe_ln_eps = float(stages[0][0].layer_norm.eps)
    blk_ln_eps = float(_hf_segformer_layers(stages[0][1][0])[0].eps)
    fin_ln_eps = float(stages[0][2].eps)

    out_path = pathlib.Path(tfw_path)
    w = _TfwWriter(out_path)
    used_params: set[int] = set()
    cfg_depths = [int(x) for x in cfg.depths]
    actual_depths = [len(blocks) for _, blocks, _ in stages]
    if actual_depths != cfg_depths:
        raise ValueError(
            f"SegFormer config depths={cfg_depths} != actual stage block counts={actual_depths}"
        )
    stages_cfg: list[dict[str, Any]] = []
    for s in range(4):
        pe, blocks, fin_ln = stages[s]
        _mark_params(used_params, pe.proj, pe.layer_norm, fin_ln)
        pk = int(cfg.patch_sizes[s])
        ps = int(cfg.strides[s])
        pp = pk // 2
        dim = int(cfg.hidden_sizes[s])
        heads = int(cfg.num_attention_heads[s])
        sr = int(cfg.sr_ratios[s])
        mlp_dim = int(_hf_segformer_layers(blocks[0])[6].out_features)
        c_in_s = in_c if s == 0 else int(cfg.hidden_sizes[s - 1])
        stages_cfg.append({
            "c_in": c_in_s, "dim": dim, "depth": len(blocks), "heads": heads,
            "mlp_dim": mlp_dim, "sr_ratio": sr, "pk": pk, "ps": ps, "pp": pp,
        })
        sp = f"S{s}."
        w.add_f16(f"{sp}pe.w", _conv_nhwc(pe.proj))
        w.add_f32(f"{sp}pe.b", _bias32(pe.proj, dim))
        w.add_f32(f"{sp}peln.w", _np32(pe.layer_norm.weight))
        w.add_f32(f"{sp}peln.b", _np32(pe.layer_norm.bias))
        for b, blk in enumerate(blocks):
            _pack_hf_seg_block(w, f"{sp}B{b}.", blk, sr, used_params)
        w.add_f32(f"{sp}fln.w", _np32(fin_ln.weight))
        w.add_f32(f"{sp}fln.b", _np32(fin_ln.bias))

    nc, ncp = _pack_hf_seg_decode_head(w, head, dec_dim, used_params)
    _verify_params(model, used_params, "SegFormer")
    packed_cfg: dict[str, Any] = {
        "mode": 1,
        "model_type": "segformer",
        "in_c": in_c,
        "dec_dim": dec_dim,
        "num_classes": nc,
        "num_classes_pad": ncp,
        "hidden_act": "gelu",
        "hidden_sizes": [int(x) for x in cfg.hidden_sizes],
        "depths": [int(x) for x in cfg.depths],
        "sr_ratios": [int(x) for x in cfg.sr_ratios],
        "ln_eps": fin_ln_eps,
        "pe_ln_eps": pe_ln_eps,
        "blk_ln_eps": blk_ln_eps,
        "fin_ln_eps": fin_ln_eps,
        "stages": stages_cfg,
    }
    total = w.finish()
    atomic_write_text(
        pathlib.Path(f"{out_path}.json"),
        json.dumps({"version": FORMAT_VERSION, "arch": "hf_segformer", "total_bytes": total, "config": packed_cfg, "tensors": w.tensors}, indent=2),
    )
    return out_path


def pack_hf_swin_segformer(model: Any, tfw_path: str | pathlib.Path) -> pathlib.Path:
    """Dispatch HF Swin / SegFormer packing with fail-closed validation (W6)."""
    mtype = getattr(getattr(model, "config", None), "model_type", None)
    if mtype == "swin":
        return pack_hf_swin(model, tfw_path)
    if mtype == "segformer":
        return pack_hf_segformer(model, tfw_path)
    raise ValueError(f"Unsupported HF Swin/SegFormer model_type={mtype!r}")
