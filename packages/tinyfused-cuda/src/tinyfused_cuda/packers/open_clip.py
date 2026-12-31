# SPDX-License-Identifier: MIT
"""Reads a live ``open_clip.model.CLIP`` as the checkpoint that Transformers would hold for the same function."""

from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
from typing import Any

# Raise it when the names or the config below change. The version of the ViT packer goes into the key as well.
PACK_VERSION = "open_clip-cuda-tfw-v1"

_BLOCK = {
    "ln_1.weight": "layer_norm1.weight",
    "ln_1.bias": "layer_norm1.bias",
    "attn.out_proj.weight": "self_attn.out_proj.weight",
    "attn.out_proj.bias": "self_attn.out_proj.bias",
    "ln_2.weight": "layer_norm2.weight",
    "ln_2.bias": "layer_norm2.bias",
    "mlp.c_fc.weight": "mlp.fc1.weight",
    "mlp.c_fc.bias": "mlp.fc1.bias",
    "mlp.c_proj.weight": "mlp.fc2.weight",
    "mlp.c_proj.bias": "mlp.fc2.bias",
}
_REST = {
    "logit_scale": "logit_scale",
    "visual.class_embedding": "vision_model.embeddings.class_embedding",
    "visual.positional_embedding": "vision_model.embeddings.position_embedding.weight",
    "visual.conv1.weight": "vision_model.embeddings.patch_embedding.weight",
    "visual.ln_pre.weight": "vision_model.pre_layrnorm.weight",
    "visual.ln_pre.bias": "vision_model.pre_layrnorm.bias",
    "visual.ln_post.weight": "vision_model.post_layernorm.weight",
    "visual.ln_post.bias": "vision_model.post_layernorm.bias",
    "positional_embedding": "text_model.embeddings.position_embedding.weight",
    "token_embedding.weight": "text_model.embeddings.token_embedding.weight",
    "ln_final.weight": "text_model.final_layer_norm.weight",
    "ln_final.bias": "text_model.final_layer_norm.bias",
}


def _name(kind: type) -> str:
    return f"{kind.__module__}.{kind.__qualname__}"


def _plain_attention(torch: Any, attention: Any) -> bool:
    """Whether this is softmax attention with one matrix for queries, keys and values, and nothing in between."""
    if _name(type(attention)) != "open_clip.transformer.Attention":
        return False
    between = (attention.ln_q, attention.ln_k, attention.ln_inner)
    return (
        attention.in_proj_weight is not None
        and attention.in_proj_bias is not None
        and attention.logit_scale is None
        and attention.head_scale is None
        and all(type(m) is torch.nn.Identity for m in between)
        and attention.attn_drop.p == attention.out_drop.p == 0
    )


def _blocks(torch: Any, transformer: Any, norms: list[Any]) -> tuple[list[Any], str]:
    """The blocks of one tower and its activation. Raises ValueError for a block that computes something else."""
    blocks = list(transformer.resblocks)
    activations = set()
    for block in blocks:
        if (
            _name(type(block)) != "open_clip.transformer.ResidualAttentionBlock"
            or hasattr(block, "ln_1_kv")
            or not _plain_attention(torch, block.attn)
            or type(block.ls_1) is not torch.nn.Identity
            or type(block.ls_2) is not torch.nn.Identity
            or [n for n, _ in block.mlp.named_children()] != ["c_fc", "gelu", "c_proj"]
        ):
            raise ValueError("a block of another kind")
        act = block.mlp.gelu
        if type(act) is torch.nn.GELU and act.approximate == "none":
            activations.add("gelu")
        elif type(act).__module__.startswith("open_clip.") and type(act).__name__ == "QuickGELU":
            activations.add("quick_gelu")
        else:
            raise ValueError(f"the activation {type(act).__name__}")
        norms += [block.ln_1, block.ln_2]
    if len(activations) != 1:
        raise ValueError("several activations in one tower")
    return blocks, activations.pop()


def _tower(blocks: list[Any], act: str, norms: list[Any]) -> dict[str, Any]:
    eps = {n.eps for n in norms}
    known = {"open_clip.transformer.LayerNorm", "open_clip.transformer.LayerNormFp32", "open_clip.layers.LayerNorm", "open_clip.layers.LayerNormFp32"}
    if len(eps) != 1 or any(_name(type(n)) not in known for n in norms):
        raise ValueError("a normalization of another kind")
    attention = blocks[0].attn
    return {
        "hidden_size": attention.num_heads * attention.head_dim,
        "intermediate_size": blocks[0].mlp.c_fc.out_features,
        "num_hidden_layers": len(blocks),
        "num_attention_heads": attention.num_heads,
        "hidden_act": act,
        "layer_norm_eps": eps.pop(),
    }


def describe(torch: Any, model: Any) -> dict[str, Any]:
    """The ``config.json`` of the same model in Transformers. Raises ValueError where there is none."""
    visual = model.visual
    if _name(type(model)) != "open_clip.model.CLIP" or _name(type(visual)) != "open_clip.transformer.VisionTransformer":
        raise ValueError(f"no plain CLIP: {type(model).__name__} with {type(visual).__name__}")
    side, patch = tuple(visual.image_size), tuple(visual.patch_size)
    pool = model.text_pool_type
    width = model.context_length
    causal = torch.full((width, width), float("-inf")).triu(1)
    if (
        visual.pool_type != "tok"
        or visual.attn_pool is not None
        or visual.final_ln_after_pool
        or visual.output_tokens
        or type(visual.patch_dropout) is not torch.nn.Identity
        or side[0] != side[1]
        or patch[0] != patch[1]
        or pool not in ("argmax", "eos")
        or getattr(model, "logit_bias", None) is not None
        or not isinstance(model.text_projection, torch.nn.Parameter)
        or model.attn_mask is None
        or not torch.equal(model.attn_mask.float().cpu(), causal)
    ):
        raise ValueError("pooling, projection or mask of another kind")
    images, texts = [visual.ln_pre, visual.ln_post], [model.ln_final]
    vision = _tower(*_blocks(torch, visual.transformer, images), images)
    text = _tower(*_blocks(torch, model.transformer, texts), texts)
    return {
        "model_type": "clip",
        "projection_dim": model.text_projection.shape[1],
        "vision_config": {**vision, "image_size": side[0], "patch_size": patch[0]},
        "text_config": {
            **text,
            "vocab_size": model.vocab_size,
            "max_position_embeddings": width,
            # Two stands for the highest id in Transformers too.
            "eos_token_id": 2 if pool == "argmax" else int(model.text_eos_id),
        },
    }


def tensors(torch: Any, model: Any) -> dict[str, Any]:
    """The weights under the names of Transformers. Raises ValueError for a tensor that has no place there."""
    out: dict[str, Any] = {}
    for name, value in model.state_dict().items():
        value = value.detach().cpu()
        head, _, tail = name.partition("transformer.resblocks.")
        if tail:
            layer, _, leaf = tail.partition(".")
            base = f"{'vision_model' if head else 'text_model'}.encoder.layers.{layer}."
            if leaf in ("attn.in_proj_weight", "attn.in_proj_bias"):
                for part, piece in zip("qkv", value.chunk(3), strict=True):
                    out[f"{base}self_attn.{part}_proj.{leaf.rpartition('_')[2]}"] = piece.contiguous().clone()
                continue
            if leaf in _BLOCK:
                out[base + _BLOCK[leaf]] = value.contiguous()
                continue
        elif name in _REST:
            out[_REST[name]] = value.contiguous()
            continue
        elif name in ("visual.proj", "text_projection"):
            out["visual_projection.weight" if name == "visual.proj" else "text_projection.weight"] = value.t().contiguous()
            continue
        raise ValueError(f"unknown tensor {name}")
    return out


def pack_open_clip(torch: Any, model: Any, cache_dir: pathlib.Path) -> tuple[dict[str, Any], dict[str, pathlib.Path]]:
    """Pack both towers. The name of a pack is the hash of its weights, so another model never finds it."""
    from safetensors.torch import save_file

    from .vit import PACK_VERSION as VIT_VERSION
    from .vit import pack_vit_weights

    config = describe(torch, model)
    weights = tensors(torch, model)
    digest = hashlib.sha256(f"{PACK_VERSION}{VIT_VERSION}{json.dumps(config, sort_keys=True)}".encode())
    for name in sorted(weights):
        value = weights[name]
        digest.update(f"{name}{value.dtype}{tuple(value.shape)}".encode())
        digest.update(memoryview(value.view(torch.uint8).numpy() if value.ndim else value.reshape(1).view(torch.uint8).numpy()))
    packs = {tower: cache_dir / f"open_clip_{digest.hexdigest()[:24]}__{tower}.tfw" for tower in ("vision", "text")}
    if not all(p.exists() and pathlib.Path(f"{p}.json").exists() for p in packs.values()):
        with tempfile.TemporaryDirectory(dir=cache_dir) as folder:
            source = pathlib.Path(folder)
            save_file(weights, str(source / "model.safetensors"))
            (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
            # Only pixels that are normalized already come here, so these two numbers are never used.
            (source / "preprocessor_config.json").write_text('{"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}', encoding="utf-8")
            for tower, path in packs.items():
                pack_vit_weights(source, path, tower=tower)
    return config, packs
