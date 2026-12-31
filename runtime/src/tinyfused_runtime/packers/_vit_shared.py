# SPDX-License-Identifier: MIT
"""Shared Vision Transformer packer helpers used by CUDA and Metal ``vit.py``."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._p90_tfw import ALIGN, PAGE_SIZE, _pad_rows_8, _TfwWriter, _TrackedWeightStore

ACT_GELU_EXACT = 0
ACT_GELU_QUICK = 1
ACT_GELU_TANH = 2

HEAD_CLIP_PROJ = 0
HEAD_SIGLIP_MAP = 1
HEAD_DINOV2 = 2
HEAD_DPT_DEPTH = 3
HEAD_VIT_CLS = 5
HEAD_TEXT_POOL = 6

_VIT_OPTIONAL_KEYS = frozenset({
    "logit_scale",
    "logit_bias",
    "embeddings.mask_token",
    "vit.embeddings.mask_token",
    "dinov2.embeddings.mask_token",
    "backbone.embeddings.mask_token",
    "pooler.dense.weight",
    "pooler.dense.bias",
    "vit.pooler.dense.weight",
    "vit.pooler.dense.bias",
    "text_model.embeddings.position_ids",
    "vision_model.embeddings.position_ids",
})

def _pad_patch_weight(w_4d: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Flatten Conv2d patch weight [D, 3, P, P] -> [D, K_pad] fp32 (K_pad multiple of 16)."""
    d, c, ph, pw = w_4d.shape
    k_raw = c * ph * pw
    k_pad = ((k_raw + 15) // 16) * 16
    w2d = w_4d.reshape(d, k_raw)
    if k_pad > k_raw:
        out = np.zeros((d, k_pad), dtype=np.float32)
        out[:, :k_raw] = w2d
        w2d = out
    return w2d, k_raw, k_pad


def _act_from_str(s: str) -> int:
    key = (s or "gelu").lower()
    if key in ("quick_gelu", "quickgelu"):
        return ACT_GELU_QUICK
    if key in ("gelu_pytorch_tanh", "gelu_new", "gelu_fast", "gelu_tanh"):
        return ACT_GELU_TANH
    if key in ("gelu", "gelu_exact"):
        return ACT_GELU_EXACT
    raise ValueError(f"Unsupported ViT activation {s!r}")


class _WeightStore:
    """Unified read-only accessor over `.safetensors` (zero PyTorch) or legacy `.bin`."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        self.model_dir = model_dir
        # A repository may hold the weights once more for another library, such as open_clip_model.safetensors.
        # Transformers reads model.safetensors where there is one, and so must we.
        whole = model_dir / "model.safetensors"
        sts = [whole] if whole.exists() else sorted(model_dir.glob("*.safetensors"))
        self._st_handles: list[Any] = []
        self._key_to_st: dict[str, Any] = {}
        self._pt_sd: dict[str, Any] | None = None
        self.source_files: list[pathlib.Path] = []

        if sts:
            from safetensors import safe_open  # type: ignore[import-not-found]
            for st_path in sts:
                h = safe_open(str(st_path), framework="numpy")
                self._st_handles.append(h)
                for k in h.keys():
                    self._key_to_st[k] = h
                self.source_files.append(st_path)
        else:
            pt_path = model_dir / "pytorch_model.bin"
            if not pt_path.exists():
                raise FileNotFoundError(
                    f"No .safetensors or pytorch_model.bin found in {model_dir}"
                )
            import torch  # type: ignore[import-not-found]  # fallback only for legacy .bin checkpoints

            self._pt_sd = torch.load(
                str(pt_path), map_location="cpu", weights_only=True
            )
            self.source_files.append(pt_path)

    def keys(self) -> set[str]:
        if self._pt_sd is not None:
            return set(self._pt_sd.keys())
        return set(self._key_to_st.keys())

    def has(self, key: str) -> bool:
        if self._pt_sd is not None:
            return key in self._pt_sd
        return key in self._key_to_st

    def get_f32(self, key: str) -> np.ndarray:
        if self._pt_sd is not None:
            arr = self._pt_sd[key].detach().cpu().float().numpy()
            return np.ascontiguousarray(arr, dtype=np.float32)
        arr = self._key_to_st[key].get_tensor(key)
        if arr.dtype == np.float32:
            return np.ascontiguousarray(arr)
        if arr.dtype == np.float16:
            return np.ascontiguousarray(arr.astype(np.float32))
        if str(arr.dtype) == "bfloat16":
            u16 = arr.view(np.uint16).astype(np.uint32) << 16
            return np.ascontiguousarray(u16.view(np.float32))
        return np.ascontiguousarray(arr.astype(np.float32))

    def close(self) -> None:
        self._st_handles.clear()
        self._key_to_st.clear()
        self._pt_sd = None


def _read_preprocessor(
    model_dir: pathlib.Path, default_h: int, default_w: int
) -> dict[str, Any]:
    pp_path = model_dir / "preprocessor_config.json"
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    img_h, img_w = default_h, default_w
    if pp_path.exists():
        pp = json.loads(pp_path.read_text(encoding="utf-8"))
        if "image_mean" in pp and pp["image_mean"] is not None:
            mean = [float(x) for x in pp["image_mean"]]
        if "image_std" in pp and pp["image_std"] is not None:
            std = [float(x) for x in pp["image_std"]]
        crop = pp.get("crop_size")
        size = pp.get("size")
        if isinstance(crop, dict) and "height" in crop and "width" in crop:
            img_h, img_w = int(crop["height"]), int(crop["width"])
        elif isinstance(crop, int):
            img_h = img_w = int(crop)
        elif isinstance(size, dict) and "height" in size and "width" in size:
            img_h, img_w = int(size["height"]), int(size["width"])
        elif isinstance(size, int):
            img_h = img_w = int(size)
    return {"mean": mean, "std": std, "img_h": img_h, "img_w": img_w}


def _verify_vit_weights(
    ws: _TrackedWeightStore, arch: str, model_type: str, tower: str
) -> None:
    ignored_prefixes: tuple[str, ...] = ()
    if model_type in ("clip", "siglip"):
        ignored_prefixes = (
            ("text_model.", "text_projection.")
            if tower == "vision"
            else ("vision_model.", "visual_projection.")
        )
    extra = sorted(
        k
        for k in (ws.keys() - ws.consumed - _VIT_OPTIONAL_KEYS)
        if not k.startswith(ignored_prefixes)
    )
    if extra:
        raise ValueError(f"Unsupported extra weights in {arch} checkpoint: {extra[:4]}")


def resolve_hf_model_dir(model_id_or_dir: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(model_id_or_dir)
    if p.exists() and (p / "config.json").exists():
        return p
    from huggingface_hub import (  # type: ignore[import-not-found]
        list_repo_files,
        snapshot_download,
    )

    # Prefer safetensors; only pull pytorch_model.bin if repo has no safetensors
    try:
        files = list_repo_files(str(model_id_or_dir))
        has_st = any(f.endswith(".safetensors") for f in files)
    except Exception:
        has_st = True
    allow = ["*.json", "*.safetensors"] if has_st else ["*.json", "pytorch_model.bin"]
    local = snapshot_download(
        str(model_id_or_dir),
        allow_patterns=allow,
        ignore_patterns=["*flax*", "*tf*", "*onnx*", "*openvino*", "*rust*"],
    )
    return pathlib.Path(local)


def pack_clip_siglip_layers(ws: Any, w: Any, pfx: str, num_layers: int) -> None:
    """Pack CLIP / SigLIP encoder transformer layers."""
    for i in range(num_layers):
        lp = f"{pfx}encoder.layers.{i}."
        w.add_f32(f"L{i}.ln1.w", ws.get_f32(f"{lp}layer_norm1.weight"))
        w.add_f32(f"L{i}.ln1.b", ws.get_f32(f"{lp}layer_norm1.bias"))
        wq = ws.get_f32(f"{lp}self_attn.q_proj.weight")
        wk = ws.get_f32(f"{lp}self_attn.k_proj.weight")
        wv = ws.get_f32(f"{lp}self_attn.v_proj.weight")
        bq = ws.get_f32(f"{lp}self_attn.q_proj.bias")
        bk = ws.get_f32(f"{lp}self_attn.k_proj.bias")
        bv = ws.get_f32(f"{lp}self_attn.v_proj.bias")
        w.add_f16(f"L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"L{i}.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"L{i}.out.w", ws.get_f32(f"{lp}self_attn.out_proj.weight"))
        w.add_f32(f"L{i}.out.b", ws.get_f32(f"{lp}self_attn.out_proj.bias"))
        w.add_f32(f"L{i}.ln2.w", ws.get_f32(f"{lp}layer_norm2.weight"))
        w.add_f32(f"L{i}.ln2.b", ws.get_f32(f"{lp}layer_norm2.bias"))
        w.add_f16(f"L{i}.fc1.w", ws.get_f32(f"{lp}mlp.fc1.weight"))
        w.add_f32(f"L{i}.fc1.b", ws.get_f32(f"{lp}mlp.fc1.bias"))
        w.add_f16(f"L{i}.fc2.w", ws.get_f32(f"{lp}mlp.fc2.weight"))
        w.add_f32(f"L{i}.fc2.b", ws.get_f32(f"{lp}mlp.fc2.bias"))


def _pack_dinov3(
    ws: Any,
    w: Any,
    cfg_raw: dict[str, Any],
    model_dir: pathlib.Path,
    *,
    patch_w_f32: bool = True,
    extra_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    D = int(cfg_raw.get("hidden_size", 768))
    L = int(cfg_raw.get("num_hidden_layers", 12))
    H = int(cfg_raw.get("num_attention_heads", 12))
    mlp_dim = int(cfg_raw.get("intermediate_size", D * 4))
    P = int(cfg_raw.get("patch_size", 16))
    base_img = int(cfg_raw.get("image_size", 224))
    ln_eps = float(cfg_raw.get("layer_norm_eps", 1e-5))
    num_regs = int(cfg_raw.get("num_register_tokens", 0))
    rope_theta = float(cfg_raw.get("rope_theta", 100.0))
    use_gated = int(bool(cfg_raw.get("use_gated_mlp", False)))
    act_type = _act_from_str(cfg_raw.get("hidden_act", "gelu"))
    pp = _read_preprocessor(model_dir, base_img, base_img)

    pfx = "dinov3_vit." if ws.has("dinov3_vit.embeddings.cls_token") else ""
    pw4 = ws.get_f32(f"{pfx}embeddings.patch_embeddings.weight")
    pw2, k_raw, k_pad = _pad_patch_weight(pw4)
    (w.add_f32 if patch_w_f32 else w.add_f16)("patch.w", pw2)
    has_patch_bias = ws.has(f"{pfx}embeddings.patch_embeddings.bias")
    if has_patch_bias:
        w.add_f32("patch.b", ws.get_f32(f"{pfx}embeddings.patch_embeddings.bias"))
    w.add_f32("cls_token", ws.get_f32(f"{pfx}embeddings.cls_token").reshape(D))
    if num_regs > 0:
        w.add_f32("reg_tokens", ws.get_f32(f"{pfx}embeddings.register_tokens").reshape(num_regs, D))

    zeros_d = np.zeros(D, dtype=np.float32)
    zeros_mlp = np.zeros(mlp_dim, dtype=np.float32)
    for i in range(L):
        lp = f"{pfx}layer.{i}."
        w.add_f32(f"L{i}.ln1.w", ws.get_f32(f"{lp}norm1.weight"))
        w.add_f32(f"L{i}.ln1.b", ws.get_f32(f"{lp}norm1.bias"))
        wq = ws.get_f32(f"{lp}attention.q_proj.weight")
        wk = ws.get_f32(f"{lp}attention.k_proj.weight")
        wv = ws.get_f32(f"{lp}attention.v_proj.weight")
        bq = ws.get_f32(f"{lp}attention.q_proj.bias") if ws.has(f"{lp}attention.q_proj.bias") else zeros_d
        bk = ws.get_f32(f"{lp}attention.k_proj.bias") if ws.has(f"{lp}attention.k_proj.bias") else zeros_d
        bv = ws.get_f32(f"{lp}attention.v_proj.bias") if ws.has(f"{lp}attention.v_proj.bias") else zeros_d
        w.add_f16(f"L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"L{i}.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"L{i}.out.w", ws.get_f32(f"{lp}attention.o_proj.weight"))
        bo = ws.get_f32(f"{lp}attention.o_proj.bias") if ws.has(f"{lp}attention.o_proj.bias") else zeros_d
        w.add_f32(f"L{i}.out.b", bo)
        w.add_f32(f"L{i}.ls1", ws.get_f32(f"{lp}layer_scale1.lambda1").reshape(D))
        w.add_f32(f"L{i}.ln2.w", ws.get_f32(f"{lp}norm2.weight"))
        w.add_f32(f"L{i}.ln2.b", ws.get_f32(f"{lp}norm2.bias"))
        if use_gated:
            wg = ws.get_f32(f"{lp}mlp.gate_proj.weight")
            wu = ws.get_f32(f"{lp}mlp.up_proj.weight")
            bg = ws.get_f32(f"{lp}mlp.gate_proj.bias") if ws.has(f"{lp}mlp.gate_proj.bias") else zeros_mlp
            bu = ws.get_f32(f"{lp}mlp.up_proj.bias") if ws.has(f"{lp}mlp.up_proj.bias") else zeros_mlp
            w.add_f16(f"L{i}.fc1.w", np.concatenate([wg, wu], axis=0))
            w.add_f32(f"L{i}.fc1.b", np.concatenate([bg, bu], axis=0))
        else:
            w.add_f16(f"L{i}.fc1.w", ws.get_f32(f"{lp}mlp.up_proj.weight"))
            bu = ws.get_f32(f"{lp}mlp.up_proj.bias") if ws.has(f"{lp}mlp.up_proj.bias") else zeros_mlp
            w.add_f32(f"L{i}.fc1.b", bu)
        w.add_f16(f"L{i}.fc2.w", ws.get_f32(f"{lp}mlp.down_proj.weight"))
        bd = ws.get_f32(f"{lp}mlp.down_proj.bias") if ws.has(f"{lp}mlp.down_proj.bias") else zeros_d
        w.add_f32(f"L{i}.fc2.b", bd)
        w.add_f32(f"L{i}.ls2", ws.get_f32(f"{lp}layer_scale2.lambda1").reshape(D))

    w.add_f32("post_ln.w", ws.get_f32(f"{pfx}norm.weight"))
    w.add_f32("post_ln.b", ws.get_f32(f"{pfx}norm.bias"))

    return "dinov3", {
        "patch_size": P,
        "patch_k_raw": k_raw,
        "patch_k_pad": k_pad,
        "patch_w_f32": 1,
        "base_img_h": base_img,
        "base_img_w": base_img,
        "default_img_h": pp["img_h"],
        "default_img_w": pp["img_w"],
        "hidden_dim": D,
        "num_layers": L,
        "num_heads": H,
        "head_dim": D // H,
        "mlp_dim": mlp_dim,
        "ln_eps": ln_eps,
        "has_cls_token": 1,
        "num_register_tokens": num_regs,
        "has_pos_embed": 0,
        "has_rope_2d": 1,
        "rope_theta": rope_theta,
        "use_gated_mlp": use_gated,
        "is_text": 0,
        "is_causal": 0,
        "has_patch_bias": int(has_patch_bias),
        "has_pre_ln": 0,
        "has_post_ln": 1,
        "has_layerscale": 1,
        "act_type": act_type,
        "head_type": HEAD_DINOV2,
        "proj_dim": D,
        "proj_dim_pad": D,
        "norm_mean": pp["mean"],
        "norm_std": pp["std"],
    }


def _pack_text_tower(
    ws: Any,
    w: Any,
    cfg_raw: dict[str, Any],
    is_siglip: bool,
    *,
    patch_w_f32: bool = True,
    extra_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    tc = cfg_raw.get("text_config", cfg_raw)
    D = int(tc.get("hidden_size", 768 if is_siglip else 512))
    L = int(tc.get("num_hidden_layers", 12))
    H = int(tc.get("num_attention_heads", 12 if is_siglip else 8))
    mlp_dim = int(tc.get("intermediate_size", D * 4))
    ln_eps = float(tc.get("layer_norm_eps", 1e-6 if is_siglip else 1e-5))
    act_type = _act_from_str(
        tc.get("hidden_act", "gelu_pytorch_tanh" if is_siglip else "quick_gelu")
    )
    pfx = (
        "text_model."
        if ws.has("text_model.embeddings.token_embedding.weight")
        else ""
    )
    tok_w = ws.get_f32(f"{pfx}embeddings.token_embedding.weight")
    pos_w = ws.get_f32(f"{pfx}embeddings.position_embedding.weight")
    vocab_size = int(tok_w.shape[0])
    max_pos = int(pos_w.shape[0])
    w.add_f16("tok_embed", tok_w)
    w.add_f32("pos_embed", pos_w)

    for i in range(L):
        lp = f"{pfx}encoder.layers.{i}."
        w.add_f32(f"L{i}.ln1.w", ws.get_f32(f"{lp}layer_norm1.weight"))
        w.add_f32(f"L{i}.ln1.b", ws.get_f32(f"{lp}layer_norm1.bias"))
        wq = ws.get_f32(f"{lp}self_attn.q_proj.weight")
        wk = ws.get_f32(f"{lp}self_attn.k_proj.weight")
        wv = ws.get_f32(f"{lp}self_attn.v_proj.weight")
        bq = ws.get_f32(f"{lp}self_attn.q_proj.bias")
        bk = ws.get_f32(f"{lp}self_attn.k_proj.bias")
        bv = ws.get_f32(f"{lp}self_attn.v_proj.bias")
        w.add_f16(f"L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"L{i}.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"L{i}.out.w", ws.get_f32(f"{lp}self_attn.out_proj.weight"))
        w.add_f32(f"L{i}.out.b", ws.get_f32(f"{lp}self_attn.out_proj.bias"))
        w.add_f32(f"L{i}.ln2.w", ws.get_f32(f"{lp}layer_norm2.weight"))
        w.add_f32(f"L{i}.ln2.b", ws.get_f32(f"{lp}layer_norm2.bias"))
        w.add_f16(f"L{i}.fc1.w", ws.get_f32(f"{lp}mlp.fc1.weight"))
        w.add_f32(f"L{i}.fc1.b", ws.get_f32(f"{lp}mlp.fc1.bias"))
        w.add_f16(f"L{i}.fc2.w", ws.get_f32(f"{lp}mlp.fc2.weight"))
        w.add_f32(f"L{i}.fc2.b", ws.get_f32(f"{lp}mlp.fc2.bias"))

    w.add_f32("post_ln.w", ws.get_f32(f"{pfx}final_layer_norm.weight"))
    w.add_f32("post_ln.b", ws.get_f32(f"{pfx}final_layer_norm.bias"))

    has_proj = False
    has_bias = False
    proj_dim = D
    proj_dim_pad = D
    if is_siglip and ws.has(f"{pfx}head.weight"):
        hw, proj_dim, proj_dim_pad = _pad_rows_8(ws.get_f32(f"{pfx}head.weight"))
        w.add_f16("head.proj.w", hw)
        has_proj = True
        if ws.has(f"{pfx}head.bias"):
            w.add_f32("head.proj.b", ws.get_f32(f"{pfx}head.bias"))
            has_bias = True
    elif ws.has("text_projection.weight"):
        hw, proj_dim, proj_dim_pad = _pad_rows_8(ws.get_f32("text_projection.weight"))
        w.add_f16("head.proj.w", hw)
        has_proj = True

    arch = "siglip_text" if is_siglip else "clip_text"
    return arch, {
        "patch_size": 1,
        "patch_k_raw": 0,
        "patch_k_pad": 0,
        "patch_w_f32": 1,
        "base_img_h": 0,
        "base_img_w": 0,
        "default_img_h": 0,
        "default_img_w": 0,
        "hidden_dim": D,
        "num_layers": L,
        "num_heads": H,
        "head_dim": D // H,
        "mlp_dim": mlp_dim,
        "ln_eps": ln_eps,
        "has_cls_token": 0,
        "num_register_tokens": 0,
        "has_pos_embed": 1,
        "has_rope_2d": 0,
        "rope_theta": 100.0,
        "use_gated_mlp": 0,
        "is_text": 1,
        "is_causal": 0 if is_siglip else 1,
        "vocab_size": vocab_size,
        "max_pos": max_pos,
        "text_pool_mode": 1 if is_siglip else 0,
        "eos_token_id": int(tc.get("eos_token_id", 2)),
        "has_patch_bias": 0,
        "has_pre_ln": 0,
        "has_post_ln": 1,
        "has_layerscale": 0,
        "act_type": act_type,
        "head_type": HEAD_TEXT_POOL,
        "has_visual_proj": int(has_proj),
        "has_head_bias": int(has_bias),
        "proj_dim": proj_dim,
        "proj_dim_pad": proj_dim_pad,
    }


def _pack_vit_cls(
    ws: Any,
    w: Any,
    cfg_raw: dict[str, Any],
    model_dir: pathlib.Path,
    *,
    patch_w_f32: bool = True,
    extra_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    D = int(cfg_raw.get("hidden_size", 768))
    L = int(cfg_raw.get("num_hidden_layers", 12))
    H = int(cfg_raw.get("num_attention_heads", 12))
    mlp_dim = int(cfg_raw.get("intermediate_size", D * 4))
    P = int(cfg_raw.get("patch_size", 16))
    base_img = int(cfg_raw.get("image_size", 224))
    ln_eps = float(cfg_raw.get("layer_norm_eps", 1e-12))
    act_type = _act_from_str(cfg_raw.get("hidden_act", "gelu"))
    pp = _read_preprocessor(model_dir, base_img, base_img)

    pfx = "vit." if ws.has("vit.embeddings.cls_token") else ""
    pw4 = ws.get_f32(f"{pfx}embeddings.patch_embeddings.projection.weight")
    pw2, k_raw, k_pad = _pad_patch_weight(pw4)
    (w.add_f32 if patch_w_f32 else w.add_f16)("patch.w", pw2)
    has_patch_bias = ws.has(f"{pfx}embeddings.patch_embeddings.projection.bias")
    if has_patch_bias:
        w.add_f32("patch.b", ws.get_f32(f"{pfx}embeddings.patch_embeddings.projection.bias"))
    w.add_f32("cls_token", ws.get_f32(f"{pfx}embeddings.cls_token").reshape(D))
    pos = ws.get_f32(f"{pfx}embeddings.position_embeddings").reshape(-1, D)
    base_grid = int(round((pos.shape[0] - 1) ** 0.5))
    base_img = base_grid * P
    w.add_f32("pos_embed", pos)

    for i in range(L):
        lp = f"{pfx}encoder.layer.{i}."
        w.add_f32(f"L{i}.ln1.w", ws.get_f32(f"{lp}layernorm_before.weight"))
        w.add_f32(f"L{i}.ln1.b", ws.get_f32(f"{lp}layernorm_before.bias"))
        wq = ws.get_f32(f"{lp}attention.attention.query.weight")
        wk = ws.get_f32(f"{lp}attention.attention.key.weight")
        wv = ws.get_f32(f"{lp}attention.attention.value.weight")
        bq = ws.get_f32(f"{lp}attention.attention.query.bias")
        bk = ws.get_f32(f"{lp}attention.attention.key.bias")
        bv = ws.get_f32(f"{lp}attention.attention.value.bias")
        w.add_f16(f"L{i}.qkv.w", np.concatenate([wq, wk, wv], axis=0))
        w.add_f32(f"L{i}.qkv.b", np.concatenate([bq, bk, bv], axis=0))
        w.add_f16(f"L{i}.out.w", ws.get_f32(f"{lp}attention.output.dense.weight"))
        w.add_f32(f"L{i}.out.b", ws.get_f32(f"{lp}attention.output.dense.bias"))
        w.add_f32(f"L{i}.ln2.w", ws.get_f32(f"{lp}layernorm_after.weight"))
        w.add_f32(f"L{i}.ln2.b", ws.get_f32(f"{lp}layernorm_after.bias"))
        w.add_f16(f"L{i}.fc1.w", ws.get_f32(f"{lp}intermediate.dense.weight"))
        w.add_f32(f"L{i}.fc1.b", ws.get_f32(f"{lp}intermediate.dense.bias"))
        w.add_f16(f"L{i}.fc2.w", ws.get_f32(f"{lp}output.dense.weight"))
        w.add_f32(f"L{i}.fc2.b", ws.get_f32(f"{lp}output.dense.bias"))

    w.add_f32("post_ln.w", ws.get_f32(f"{pfx}layernorm.weight"))
    w.add_f32("post_ln.b", ws.get_f32(f"{pfx}layernorm.bias"))

    has_cls_head = ws.has("classifier.weight")
    if has_cls_head:
        cw, proj_dim, proj_dim_pad = _pad_rows_8(ws.get_f32("classifier.weight"))
        w.add_f16("head.proj.w", cw)
        has_head_bias = ws.has("classifier.bias")
        if has_head_bias:
            w.add_f32("head.proj.b", ws.get_f32("classifier.bias"))
        head_type = HEAD_VIT_CLS
        arch = "vit_cls"
    else:
        proj_dim = proj_dim_pad = D
        has_head_bias = False
        head_type = HEAD_DINOV2
        arch = "vit"

    return arch, {
        "patch_size": P,
        "patch_k_raw": k_raw,
        "patch_k_pad": k_pad,
        "patch_w_f32": 1,
        "base_img_h": base_img,
        "base_img_w": base_img,
        "default_img_h": pp["img_h"],
        "default_img_w": pp["img_w"],
        "hidden_dim": D,
        "num_layers": L,
        "num_heads": H,
        "head_dim": D // H,
        "mlp_dim": mlp_dim,
        "ln_eps": ln_eps,
        "has_cls_token": 1,
        "num_register_tokens": 0,
        "has_pos_embed": 1,
        "has_rope_2d": 0,
        "use_gated_mlp": 0,
        "is_text": 0,
        "is_causal": 0,
        "has_patch_bias": int(has_patch_bias),
        "has_pre_ln": 0,
        "has_post_ln": 1,
        "has_layerscale": 0,
        "act_type": act_type,
        "head_type": head_type,
        "has_visual_proj": int(has_cls_head),
        "has_head_bias": int(has_head_bias),
        "proj_dim": proj_dim,
        "proj_dim_pad": proj_dim_pad,
        "norm_mean": pp["mean"],
        "norm_std": pp["std"],
    }
