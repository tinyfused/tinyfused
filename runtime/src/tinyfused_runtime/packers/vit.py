# SPDX-License-Identifier: MIT
"""Shared Vision Transformer weight packer used by CUDA and Metal ``packers.vit``."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from contextlib import nullcontext
from math import isqrt
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from tinyfused_runtime.packers._vit_shared import (
    ACT_GELU_EXACT,
    ACT_GELU_QUICK,
    ACT_GELU_TANH,
    ALIGN,
    HEAD_CLIP_PROJ,
    HEAD_DINOV2,
    HEAD_DPT_DEPTH,
    HEAD_SIGLIP_MAP,
    HEAD_TEXT_POOL,
    HEAD_VIT_CLS,
    PAGE_SIZE,
    _VIT_OPTIONAL_KEYS,
    _TfwWriter,
    _TrackedWeightStore,
    _WeightStore,
    _act_from_str,
    _pack_dinov3,
    _pack_text_tower,
    _pack_vit_cls,
    _pad_patch_weight,
    _pad_rows_8,
    _read_preprocessor,
    _verify_vit_weights,
    pack_clip_siglip_layers,
    resolve_hf_model_dir,
)


def _no_depth() -> dict[str, Any]:
    return {
        "dpt_tap_layers": [-1, -1, -1, -1], "dpt_neck_dims": [0, 0, 0, 0],
        "dpt_fusion_dim": 0, "dpt_head_dim": 0, "dpt_is_metric": 0, "dpt_max_depth": 1.0,
    }


def _vit_base_config(
    *,
    P: int, k_raw: int, k_pad: int, base_img: int, pp: dict[str, Any],
    D: int, L: int, H: int, mlp_dim: int, ln_eps: float,
    has_cls_token: int, has_patch_bias: bool, has_pre_ln: int, has_layerscale: int,
    act_type: int, head_type: int, proj_dim: int,
    extra: dict[str, Any], depth_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "patch_size": P, "patch_k_raw": k_raw, "patch_k_pad": k_pad,
        "base_img_h": base_img, "base_img_w": base_img,
        "default_img_h": pp["img_h"], "default_img_w": pp["img_w"],
        "hidden_dim": D, "num_layers": L, "num_heads": H, "head_dim": D // H,
        "mlp_dim": mlp_dim, "ln_eps": ln_eps,
        "has_cls_token": has_cls_token, "has_patch_bias": int(has_patch_bias),
        "has_pre_ln": has_pre_ln, "has_post_ln": 1, "has_layerscale": has_layerscale,
        "act_type": act_type, "head_type": head_type, "proj_dim": proj_dim,
        **extra,
        **(depth_cfg if depth_cfg is not None else _no_depth()),
        "norm_mean": pp["mean"], "norm_std": pp["std"],
    }


def _pack_contrastive_encoder(ws: Any, w: Any, pfx: str, num_layers: int) -> None:
    pack_clip_siglip_layers(ws, w, pfx, num_layers)
    w.add_f32("post_ln.w", ws.get_f32(f"{pfx}post_layernorm.weight"))
    w.add_f32("post_ln.b", ws.get_f32(f"{pfx}post_layernorm.bias"))


def _pack_patch_embed(
    ws: Any, w: Any, weight_key: str, bias_key: str, *, f32: bool
) -> tuple[int, int, bool]:
    pw2, k_raw, k_pad = _pad_patch_weight(ws.get_f32(weight_key))
    (w.add_f32 if f32 else w.add_f16)("patch.w", pw2)
    has_bias = ws.has(bias_key)
    if has_bias:
        w.add_f32("patch.b", ws.get_f32(bias_key))
    return k_raw, k_pad, has_bias


def _pack_clip(
    ws: Any, w: Any, cfg_raw: dict[str, Any], model_dir: pathlib.Path, *, patch_w_f32: bool
) -> tuple[str, dict[str, Any]]:
    vc = cfg_raw.get("vision_config", cfg_raw)
    D, L = int(vc.get("hidden_size", 768)), int(vc.get("num_hidden_layers", 12))
    H, mlp_dim = int(vc.get("num_attention_heads", D // 64)), int(vc.get("intermediate_size", D * 4))
    P, base_img = int(vc.get("patch_size", 32)), int(vc.get("image_size", 224))
    ln_eps, act_type = float(vc.get("layer_norm_eps", 1e-5)), _act_from_str(vc.get("hidden_act", "quick_gelu"))
    pp = _read_preprocessor(model_dir, base_img, base_img)

    pfx = "vision_model." if ws.has("vision_model.embeddings.class_embedding") else ""
    k_raw, k_pad, has_patch_bias = _pack_patch_embed(
        ws, w, f"{pfx}embeddings.patch_embedding.weight", f"{pfx}embeddings.patch_embedding.bias", f32=patch_w_f32
    )
    w.add_f32("cls_token", ws.get_f32(f"{pfx}embeddings.class_embedding").reshape(D))
    w.add_f32("pos_embed", ws.get_f32(f"{pfx}embeddings.position_embedding.weight"))
    w.add_f32("pre_ln.w", ws.get_f32(f"{pfx}pre_layrnorm.weight"))
    w.add_f32("pre_ln.b", ws.get_f32(f"{pfx}pre_layrnorm.bias"))
    _pack_contrastive_encoder(ws, w, pfx, L)
    has_proj = ws.has("visual_projection.weight")
    if has_proj:
        vp = ws.get_f32("visual_projection.weight")
        proj_dim = int(vp.shape[0])
        w.add_f16("head.proj.w", vp)
    else:
        proj_dim = D
    extra = {"has_visual_proj": int(has_proj), **({"patch_w_f32": 1} if patch_w_f32 else {})}
    return "clip", _vit_base_config(
        P=P, k_raw=k_raw, k_pad=k_pad, base_img=base_img, pp=pp, D=D, L=L, H=H,
        mlp_dim=mlp_dim, ln_eps=ln_eps, has_cls_token=1, has_patch_bias=has_patch_bias,
        has_pre_ln=1, has_layerscale=0, act_type=act_type, head_type=HEAD_CLIP_PROJ,
        proj_dim=proj_dim, extra=extra,
    )


def _pack_siglip_map_head(ws: Any, w: Any, pfx: str, D: int) -> None:
    probe = ws.get_f32(f"{pfx}head.probe").reshape(D)
    in_proj_w = ws.get_f32(f"{pfx}head.attention.in_proj_weight")
    in_proj_b = ws.get_f32(f"{pfx}head.attention.in_proj_bias")
    q_probe = (
        probe.astype(np.float64) @ in_proj_w[:D, :].astype(np.float64).T
        + in_proj_b[:D].astype(np.float64)
    ).astype(np.float32)
    w.add_f32("head.q_probe", q_probe)
    w.add_f16("head.kv.w", in_proj_w[D:, :])
    w.add_f32("head.kv.b", in_proj_b[D:])
    w.add_f16("head.out.w", ws.get_f32(f"{pfx}head.attention.out_proj.weight"))
    w.add_f32("head.out.b", ws.get_f32(f"{pfx}head.attention.out_proj.bias"))
    w.add_f32("head.ln.w", ws.get_f32(f"{pfx}head.layernorm.weight"))
    w.add_f32("head.ln.b", ws.get_f32(f"{pfx}head.layernorm.bias"))
    for dst, src in (
        ("head.fc1", "head.mlp.fc1"),
        ("head.fc2", "head.mlp.fc2"),
    ):
        w.add_f16(f"{dst}.w", ws.get_f32(f"{pfx}{src}.weight"))
        w.add_f32(f"{dst}.b", ws.get_f32(f"{pfx}{src}.bias"))


def _pack_siglip(
    ws: Any, w: Any, cfg_raw: dict[str, Any], model_dir: pathlib.Path, *, patch_w_f32: bool
) -> tuple[str, dict[str, Any]]:
    vc = cfg_raw.get("vision_config", cfg_raw)
    D, L = int(vc.get("hidden_size", 768)), int(vc.get("num_hidden_layers", 12))
    H, mlp_dim = int(vc.get("num_attention_heads", 12)), int(vc.get("intermediate_size", 3072))
    P, base_img = int(vc.get("patch_size", 16)), int(vc.get("image_size", 224))
    ln_eps = float(vc.get("layer_norm_eps", 1e-6))
    act_type = _act_from_str(vc.get("hidden_act", "gelu_pytorch_tanh"))
    pp = _read_preprocessor(model_dir, base_img, base_img)

    pfx = "vision_model." if ws.has("vision_model.embeddings.patch_embedding.weight") else ""
    k_raw, k_pad, has_patch_bias = _pack_patch_embed(
        ws, w, f"{pfx}embeddings.patch_embedding.weight", f"{pfx}embeddings.patch_embedding.bias", f32=patch_w_f32
    )
    pos = ws.get_f32(f"{pfx}embeddings.position_embedding.weight")
    base_img = int(round(pos.shape[0] ** 0.5)) * P
    w.add_f32("pos_embed", pos)
    _pack_contrastive_encoder(ws, w, pfx, L)
    use_map = ws.has(f"{pfx}head.probe")
    if use_map:
        _pack_siglip_map_head(ws, w, pfx, D)
    extra = {"has_map_head": int(use_map), **({"patch_w_f32": 1} if patch_w_f32 else {})}
    return "siglip", _vit_base_config(
        P=P, k_raw=k_raw, k_pad=k_pad, base_img=base_img, pp=pp, D=D, L=L, H=H,
        mlp_dim=mlp_dim, ln_eps=ln_eps, has_cls_token=0, has_patch_bias=has_patch_bias,
        has_pre_ln=0, has_layerscale=0, act_type=act_type, head_type=HEAD_SIGLIP_MAP,
        proj_dim=D, extra=extra,
    )


def _depth_reassembly(w: Any, ws: Any, D: int, neck_dims: list[int]) -> None:
    for s in range(4):
        rp = f"neck.reassemble_stage.layers.{s}."
        w.add_f16(f"dpt.reasm{s}.proj.w", ws.get_f32(f"{rp}projection.weight").reshape(neck_dims[s], D))
        w.add_f32(f"dpt.reasm{s}.proj.b", ws.get_f32(f"{rp}projection.bias"))
        if s in (0, 1):
            rw = ws.get_f32(f"{rp}resize.weight")
            c_in, c_out, kh, kw = rw.shape
            w.add_f16(f"dpt.reasm{s}.resize.w", rw.transpose(2, 3, 1, 0).reshape(kh * kw * c_out, c_in))
            w.add_f32(f"dpt.reasm{s}.resize.b", ws.get_f32(f"{rp}resize.bias"))
        elif s == 3:
            rw = ws.get_f32(f"{rp}resize.weight")
            c_out, c_in, kh, kw = rw.shape
            w.add_f16("dpt.reasm3.resize.w", rw.transpose(0, 2, 3, 1).reshape(c_out, kh * kw * c_in))
            w.add_f32("dpt.reasm3.resize.b", ws.get_f32(f"{rp}resize.bias"))


def _depth_head(w: Any, ws: Any, fusion_dim: int, head_dim_dpt: int) -> None:
    for s in range(4):
        cw = ws.get_f32(f"neck.convs.{s}.weight")
        w.add_f16(f"dpt.neck_conv{s}.w", cw.transpose(2, 3, 0, 1).reshape(9, cw.shape[0], cw.shape[1]))
    for f in range(4):
        fp = f"neck.fusion_stage.layers.{f}."
        for r_idx in (1, 2):
            for c_idx in (1, 2):
                cw = ws.get_f32(f"{fp}residual_layer{r_idx}.convolution{c_idx}.weight")
                w.add_f16(f"dpt.fuse{f}.r{r_idx}.c{c_idx}.w", cw.transpose(2, 3, 0, 1).reshape(9, cw.shape[0], cw.shape[1]))
                w.add_f32(f"dpt.fuse{f}.r{r_idx}.c{c_idx}.b", ws.get_f32(f"{fp}residual_layer{r_idx}.convolution{c_idx}.bias"))
        w.add_f16(f"dpt.fuse{f}.proj.w", ws.get_f32(f"{fp}projection.weight").reshape(fusion_dim, fusion_dim))
        w.add_f32(f"dpt.fuse{f}.proj.b", ws.get_f32(f"{fp}projection.bias"))
    for cname in ("conv1", "conv2"):
        hc = ws.get_f32(f"head.{cname}.weight")
        w.add_f16(f"dpt.head.{cname}.w", hc.transpose(2, 3, 0, 1).reshape(9, hc.shape[0], hc.shape[1]))
        w.add_f32(f"dpt.head.{cname}.b", ws.get_f32(f"head.{cname}.bias"))
    w.add_f32("dpt.head.conv3.w", ws.get_f32("head.conv3.weight").reshape(head_dim_dpt))
    w.add_f32("dpt.head.conv3.b", ws.get_f32("head.conv3.bias").reshape(1))


def _pack_depth(
    w: Any, ws: Any, cfg_raw: dict[str, Any], bc: dict[str, Any], D: int
) -> dict[str, Any]:
    tap_layers = [int(idx) - 1 for idx in bc.get("out_indices", [3, 6, 9, 12])]
    neck_dims = [int(c) for c in cfg_raw.get("neck_hidden_sizes", [48, 96, 192, 384])]
    fusion_dim, head_dim_dpt = int(cfg_raw.get("fusion_hidden_size", 64)), int(cfg_raw.get("head_hidden_size", 32))
    is_metric = 1 if cfg_raw.get("depth_estimation_type", "relative") == "metric" else 0
    max_depth = float(cfg_raw.get("max_depth", 1.0))
    _depth_reassembly(w, ws, D, neck_dims)
    _depth_head(w, ws, fusion_dim, head_dim_dpt)
    return {
        "dpt_tap_layers": tap_layers, "dpt_neck_dims": neck_dims, "dpt_fusion_dim": fusion_dim,
        "dpt_head_dim": head_dim_dpt, "dpt_is_metric": is_metric, "dpt_max_depth": max_depth,
    }


def _dino_image_size(pos: np.ndarray, patch_size: int, *, strict: bool) -> int:
    patches = pos.shape[0] - 1
    if not strict:
        return int(round(patches**0.5)) * patch_size
    side = isqrt(patches)
    if not side or side * side != patches:
        raise ValueError("DINOv2 position embeddings must form a nonempty square patch grid")
    return side * patch_size


def _pack_cuda_dino_layer(ws: Any, w: Any, pfx: str, i: int, D: int, *, is_dpt: bool) -> None:
    lp = f"{pfx}encoder.layer.{i}."
    w.add_f32(f"L{i}.ln1.w", ws.get_f32(f"{lp}norm1.weight"))
    w.add_f32(f"L{i}.ln1.b", ws.get_f32(f"{lp}norm1.bias"))
    wq = ws.get_f32(f"{lp}attention.attention.query.weight")
    wk = ws.get_f32(f"{lp}attention.attention.key.weight")
    wv = ws.get_f32(f"{lp}attention.attention.value.weight")
    bq = ws.get_f32(f"{lp}attention.attention.query.bias")
    bv = ws.get_f32(f"{lp}attention.attention.value.bias")
    w.add_f16(f"L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
    key_bias_k = f"{lp}attention.attention.key.bias"
    if ws.has(key_bias_k):
        ws.consumed.add(key_bias_k)
    w.add_f32(f"L{i}.qkv.b", np.concatenate([bq, np.zeros(2 * D)]))
    wo = ws.get_f32(f"{lp}attention.output.dense.weight")
    bo = ws.get_f32(f"{lp}attention.output.dense.bias")
    w.add_f16(f"L{i}.out.w", wo)
    w.add_f32(f"L{i}.out.b", bo + wo.astype(np.float64) @ bv)
    w.add_f32(f"L{i}.ls1", ws.get_f32(f"{lp}layer_scale1.lambda1").reshape(D))
    w.add_f32(f"L{i}.ln2.w", ws.get_f32(f"{lp}norm2.weight"))
    w.add_f32(f"L{i}.ln2.b", ws.get_f32(f"{lp}norm2.bias"))
    w1 = ws.get_f32(f"{lp}mlp.fc1.weight")
    w.add_f16(f"L{i}.fc1.w", w1)
    if i < 2 and not is_dpt:
        w.add_f16(f"L{i}.fc1.lost", w1 - w1.astype(np.float16).astype(np.float32))
    w.add_f32(f"L{i}.fc1.b", ws.get_f32(f"{lp}mlp.fc1.bias"))
    w.add_f16(f"L{i}.fc2.w", ws.get_f32(f"{lp}mlp.fc2.weight"))
    w.add_f32(f"L{i}.fc2.b", ws.get_f32(f"{lp}mlp.fc2.bias"))
    w.add_f32(f"L{i}.ls2", ws.get_f32(f"{lp}layer_scale2.lambda1").reshape(D))


def _pack_metal_dino_layer(ws: Any, w: Any, pfx: str, i: int, hidden: int, *, fp32: bool) -> None:
    layer, name = f"{pfx}encoder.layer.{i}.", f"L{i}."
    if ws.has(layer + "attention.q_proj.weight"):
        qkv, out = ("attention.q_proj", "attention.k_proj", "attention.v_proj"), "attention.o_proj"
    else:
        qkv, out = ("attention.attention.query", "attention.attention.key", "attention.attention.value"), "attention.output.dense"
    for j in (1, 2):
        w.add_f32(name + f"ln{j}.w", ws.get_f32(layer + f"norm{j}.weight"))
        w.add_f32(name + f"ln{j}.b", ws.get_f32(layer + f"norm{j}.bias"))
        w.add_f32(name + f"ls{j}", ws.get_f32(layer + f"layer_scale{j}.lambda1").reshape(hidden))
    for target, sources in (("qkv", qkv), ("out", (out,)), ("fc1", ("mlp.fc1",)), ("fc2", ("mlp.fc2",))):
        w.projection(name + target + ".w", np.concatenate([ws.get_f32(layer + src + ".weight") for src in sources]), fp32)
        w.add_f32(name + target + ".b", np.concatenate([ws.get_f32(layer + src + ".bias") for src in sources]))


def _pack_dino_layers(ws: Any, w: Any, pfx: str, L: int, D: int, *, backend: str, is_dpt: bool, dino_fp32: bool) -> None:
    for i in range(L):
        if backend == "cuda":
            _pack_cuda_dino_layer(ws, w, pfx, i, D, is_dpt=is_dpt)
        else:
            _pack_metal_dino_layer(ws, w, pfx, i, D, fp32=dino_fp32)


def _pack_dino_embeddings(
    ws: Any, w: Any, pfx: str, D: int, P: int, *, backend: str, dino_fp32: bool
) -> tuple[int, int, bool, int]:
    pw2, k_raw, k_pad = _pad_patch_weight(
        ws.get_f32(f"{pfx}embeddings.patch_embeddings.projection.weight")
    )
    if backend == "cuda":
        w.add_f32("patch.w", pw2)
    else:
        w.projection("patch.w", pw2, dino_fp32)
    has_patch_bias = ws.has(f"{pfx}embeddings.patch_embeddings.projection.bias")
    if has_patch_bias:
        w.add_f32("patch.b", ws.get_f32(f"{pfx}embeddings.patch_embeddings.projection.bias"))
    w.add_f32("cls_token", ws.get_f32(f"{pfx}embeddings.cls_token").reshape(D))
    pos = ws.get_f32(f"{pfx}embeddings.position_embeddings").reshape(-1, D)
    base_img = _dino_image_size(pos, P, strict=(backend == "metal"))
    w.add_f32("pos_embed", pos)
    return k_raw, k_pad, has_patch_bias, base_img


def _pack_dino(
    ws: Any, w: Any, cfg_raw: dict[str, Any], model_dir: pathlib.Path,
    *, is_dpt: bool, backend: str, dino_fp32: bool = False,
) -> tuple[str, dict[str, Any]]:
    bc = cfg_raw.get("backbone_config", cfg_raw) if is_dpt else cfg_raw
    pfx = "backbone." if is_dpt else ""
    D, L = int(bc.get("hidden_size", 768)), int(bc.get("num_hidden_layers", 12))
    H, mlp_dim = int(bc.get("num_attention_heads", D // 64)), int(D * float(bc.get("mlp_ratio", 4)))
    P, ln_eps = int(bc.get("patch_size", 14)), float(bc.get("layer_norm_eps", 1e-6))
    act_type = _act_from_str(bc.get("hidden_act", "gelu"))
    size = 518 if is_dpt else 224
    pp = _read_preprocessor(model_dir, size, size)

    k_raw, k_pad, has_patch_bias, base_img = _pack_dino_embeddings(
        ws, w, pfx, D, P, backend=backend, dino_fp32=dino_fp32
    )
    _pack_dino_layers(ws, w, pfx, L, D, backend=backend, is_dpt=is_dpt, dino_fp32=dino_fp32)
    w.add_f32("post_ln.w", ws.get_f32(f"{pfx}layernorm.weight"))
    w.add_f32("post_ln.b", ws.get_f32(f"{pfx}layernorm.bias"))
    backend_extra = {"patch_w_f32": 1} if backend == "cuda" else {"dino_fp32": int(dino_fp32)}
    depth_cfg = _pack_depth(w, ws, cfg_raw, bc, D) if is_dpt else _no_depth()
    return ("depth_anything_v2" if is_dpt else "dinov2"), _vit_base_config(
        P=P, k_raw=k_raw, k_pad=k_pad, base_img=base_img, pp=pp, D=D, L=L, H=H,
        mlp_dim=mlp_dim, ln_eps=ln_eps, has_cls_token=1, has_patch_bias=has_patch_bias,
        has_pre_ln=0, has_layerscale=1, act_type=act_type,
        head_type=HEAD_DPT_DEPTH if is_dpt else HEAD_DINOV2,
        proj_dim=D, extra=backend_extra, depth_cfg=depth_cfg,
    )


def _is_text_tower(model_type: str, tower: str) -> bool:
    return model_type in ("clip_text_model", "siglip_text_model") or (
        tower == "text" and model_type in ("clip", "siglip")
    )


def write_vision_weights(
    w: Any, ws: Any, model_dir: pathlib.Path, cfg_raw: dict[str, Any], model_type: str,
    *, backend: str, dino_fp32: bool = False, tower: str = "vision",
) -> tuple[str, dict[str, Any]]:
    patch_w_f32 = backend == "cuda"
    extra_cfg = None if patch_w_f32 else _no_depth()
    if _is_text_tower(model_type, tower):
        return _pack_text_tower(ws, w, cfg_raw, is_siglip=("siglip" in model_type), patch_w_f32=patch_w_f32, extra_cfg=extra_cfg)
    if model_type in ("clip", "clip_vision_model"):
        return _pack_clip(ws, w, cfg_raw, model_dir, patch_w_f32=patch_w_f32)
    if model_type in ("siglip", "siglip_vision_model"):
        return _pack_siglip(ws, w, cfg_raw, model_dir, patch_w_f32=patch_w_f32)
    if model_type in ("dinov2", "depth_anything"):
        return _pack_dino(ws, w, cfg_raw, model_dir, is_dpt=(model_type == "depth_anything"), backend=backend, dino_fp32=dino_fp32)
    if model_type == "vit":
        return _pack_vit_cls(ws, w, cfg_raw, model_dir, patch_w_f32=patch_w_f32, extra_cfg=extra_cfg)
    if model_type == "dinov3_vit":
        return _pack_dinov3(ws, w, cfg_raw, model_dir, patch_w_f32=patch_w_f32, extra_cfg=extra_cfg)
    raise ValueError(f"Unsupported model_type: {model_type!r} in {model_dir}")


def metal_pack_signature(
    root: pathlib.Path, weights: Any, fp32: bool, *, pack_version: str, tower: str = "vision"
) -> str:
    files = [*weights.source_files, root / "config.json"]
    processor = root / "preprocessor_config.json"
    if processor.exists():
        files.append(processor)
    mode = "f32" if fp32 else "mixed"
    digest = hashlib.sha256(f"vit-{mode}-{pack_version}-{tower}".encode())
    for path in files:
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ctime_ns}".encode())
    return digest.hexdigest()[:16]


def cuda_pack_signature(weights: Any, *, pack_version: str, tower: str = "vision") -> str:
    sig_parts = [f"{p.resolve()}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in weights.source_files]
    return hashlib.sha256((":".join(sig_parts) + ":" + pack_version + ":" + tower).encode()).hexdigest()[:16]


def _cache_valid(out_path: pathlib.Path, meta_path: pathlib.Path, sig: str) -> bool:
    if not (out_path.exists() and meta_path.exists()):
        return False
    try:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        return bool(
            isinstance(old, dict)
            and old.get("sig") == sig
            and out_path.is_file()
            and type(tb := old.get("total_bytes", 1)) is int
            and 0 <= tb <= out_path.stat().st_size
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def pack_vit_weights_for_backend(
    mod: Any, model_id_or_dir: str | pathlib.Path, out_path: pathlib.Path,
    *, backend: str, force: bool = False, dino_fp32: bool = False, tower: str = "vision",
) -> pathlib.Path:
    """Pack a HF ViT or CLIP/SigLIP text model for ``cuda`` or ``metal``."""
    model_dir = mod.resolve_hf_model_dir(model_id_or_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model_type = cfg_raw.get("model_type", "").lower()

    if dino_fp32 and model_type != "dinov2":
        raise ValueError("FP32 vision projections require DINOv2")
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = pathlib.Path(str(out_path) + ".json")

    ws = mod._TrackedWeightStore(model_dir)
    try:
        sig = (
            mod._pack_signature(model_dir, ws, dino_fp32, tower=tower)
            if backend == "metal"
            else cuda_pack_signature(ws, pack_version=mod.PACK_VERSION, tower=tower)
        )
        if not force and _cache_valid(out_path, meta_path, sig):
            return out_path
        target_ctx = mod.atomic_tfw_output(out_path) if backend == "metal" else nullcontext(out_path)
        with target_ctx as dest:
            w = mod._TfwWriter(dest)
            arch, config = write_vision_weights(
                w, ws, model_dir, cfg_raw, model_type, backend=backend, dino_fp32=dino_fp32, tower=tower
            )
            _verify_vit_weights(ws, arch, model_type, tower)
            total_bytes = w.finish()
        meta = {
            "version": 1, "sig": sig, "model_id": str(model_id_or_dir), "arch": arch,
            "total_bytes": total_bytes, "config": config, "tensors": w.tensors,
        }
        mod.atomic_write_text(meta_path, json.dumps(meta, indent=2))
        return out_path
    finally:
        ws.close()


def cli_main(pack_fn: Any) -> None:
    if len(sys.argv) < 3:
        print("Usage: python pack_vit_weights.py <hf_model_id_or_dir> <out.tfw>", file=sys.stderr)
        sys.exit(2)
    out = pack_fn(sys.argv[1], pathlib.Path(sys.argv[2]), force="--force" in sys.argv)
    meta = json.loads(pathlib.Path(str(out) + ".json").read_text(encoding="utf-8"))
    print(f"Packed {meta['model_id']} ({meta['arch']}) -> {out} ({meta['total_bytes'] / 1e6:.2f} MB, {len(meta['tensors'])} tensors)")
