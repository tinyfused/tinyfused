# SPDX-License-Identifier: MIT
"""Pack Hugging Face ViTPose with a fixed crop and dataset expert."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from .turn_detect import Graph, attention, checkpoint, normalize, project

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"


def fold_batchnorm(
    weight: Any,
    bias: Any,
    gamma: Any,
    beta: Any,
    mean: Any,
    variance: Any,
    eps: float = 1e-5,
) -> tuple[Any, Any]:
    """Fold a post-convolution affine into per-output-channel weights and bias."""
    if bias is None:
        bias = np.zeros_like(mean)
    scale = gamma / np.sqrt(variance + eps)
    return weight * scale.reshape((-1,) + (1,) * (weight.ndim - 1)), (
        bias - mean
    ) * scale + beta


HEAD_VITPOSE = 4  # the tf_vit head type that writes heatmaps
PATCH_PAD = 2  # Transformers' ViTPose patch embedding pads every side by 2


def pack_vitpose_vit(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    dataset: int = 0,
    patch_w_f32: bool = True,
) -> Path:
    """Pack a simple-decoder ViTPose for the batched ``tf_vit`` engine.

    The decoder is ReLU, 4x bilinear upsampling, then a 3x3 convolution. A
    per-channel linear map commutes with bilinear upsampling, so the head
    projects ``ReLU(x)`` onto the nine conv taps at token resolution
    (``head.tap.w``: row ``t * K + k`` is tap ``t = 3 * dy + dx`` of joint
    ``k``), and the engine upsamples those ``9 * K`` channels and sums the
    shifted taps, instead of convolving 768 channels at 4x resolution.
    """
    with checkpoint(source) as (config, weights):
        return _pack_vit(Path(source), config, weights, Path(output), dataset, patch_w_f32=patch_w_f32)


def _pack_vit(
    source: Path,
    config: dict[str, Any],
    weights: Any,
    output: Path,
    dataset: int,
    *,
    patch_w_f32: bool = True,
) -> Path:
    from tinyfused_runtime.packers._p90_tfw import _TfwWriter
    from tinyfused_runtime.packers._tfw import atomic_write_text, load_backend_module

    _vit = load_backend_module("packers.vit")
    ACT_GELU_EXACT = _vit.ACT_GELU_EXACT
    _pad_patch_weight = _vit._pad_patch_weight
    _read_preprocessor = _vit._read_preprocessor

    if config.get("model_type") != "vitpose" or not config.get(
        "use_simple_decoder", True
    ):
        raise ValueError("Expected a Hugging Face ViTPose with the simple decoder")
    backbone = config["backbone_config"]
    size = tuple(backbone.get("image_size", (256, 192)))
    patch = backbone.get("patch_size", (16, 16))
    patch = (patch, patch) if isinstance(patch, int) else tuple(patch)
    if patch[0] != patch[1]:
        raise ValueError("tf_vit needs a square ViTPose patch")
    num_experts = backbone.get("num_experts", 1)
    if type(dataset) is not int or not 0 <= dataset < num_experts:
        raise ValueError("The selected dataset expert is outside the checkpoint")
    get = weights.get_f32
    stem = "backbone.embeddings."
    patch_w, k_raw, k_pad = _pad_patch_weight(
        get(stem + "patch_embeddings.projection.weight")
    )
    hidden = patch_w.shape[0]
    heads = backbone.get("num_attention_heads", 12)
    if hidden % heads:
        raise ValueError("ViTPose hidden size must be divisible by the number of heads")
    grid = [(n + 2 * PATCH_PAD - patch[0]) // patch[0] + 1 for n in size]
    pos = get(stem + "position_embeddings").reshape(-1, hidden)
    if pos.shape[0] != 1 + grid[0] * grid[1]:
        raise ValueError("ViTPose position embeddings do not match the image size")
    layers = backbone.get("num_hidden_layers", 12)
    conv = get("head.conv.weight")  # [K, D, 3, 3]
    joints = conv.shape[0]
    if conv.shape[1:] != (hidden, 3, 3):
        raise ValueError("Expected a 3x3 ViTPose heatmap convolution")
    taps = conv.transpose(2, 3, 0, 1).reshape(9 * joints, hidden)
    rows = -(-taps.shape[0] // 16) * 16  # GEMM-friendly width; extra rows are 0
    with _TfwWriter(output) as w:
        (w.add_f32 if patch_w_f32 else w.add_f16)("patch.w", patch_w)
        w.add_f32("patch.b", get(stem + "patch_embeddings.projection.bias"))
        w.add_f32("pos_embed", pos[1:] + pos[:1])
        for i in range(layers):
            p, o = f"backbone.encoder.layer.{i}.", f"L{i}."
            a = p + "attention.attention."
            w.add_f32(o + "ln1.w", get(p + "layernorm_before.weight"))
            w.add_f32(o + "ln1.b", get(p + "layernorm_before.bias"))
            qkv = ("query", "key", "value")
            w.add_f16(o + "qkv.w", np.concatenate([get(a + n + ".weight") for n in qkv]))
            w.add_f32(o + "qkv.b", np.concatenate([get(a + n + ".bias") for n in qkv]))
            w.add_f16(o + "out.w", get(p + "attention.output.dense.weight"))
            w.add_f32(o + "out.b", get(p + "attention.output.dense.bias"))
            w.add_f32(o + "ln2.w", get(p + "layernorm_after.weight"))
            w.add_f32(o + "ln2.b", get(p + "layernorm_after.bias"))
            w.add_f16(o + "fc1.w", get(p + "mlp.fc1.weight"))
            w.add_f32(o + "fc1.b", get(p + "mlp.fc1.bias"))
            fc = [p + "mlp.fc2"] + (
                [p + f"mlp.experts.{dataset}"] if num_experts > 1 else []
            )
            w.add_f16(o + "fc2.w", np.concatenate([get(n + ".weight") for n in fc]))
            w.add_f32(o + "fc2.b", np.concatenate([get(n + ".bias") for n in fc]))
        w.add_f32("post_ln.w", get("backbone.layernorm.weight"))
        w.add_f32("post_ln.b", get("backbone.layernorm.bias"))
        w.add_f16("head.tap.w", np.pad(taps, ((0, rows - taps.shape[0]), (0, 0))))
        w.add_f32("head.tap.b", get("head.conv.bias"))
        total = w.finish()
    scale = int(config.get("scale_factor", 4))
    pp = _read_preprocessor(source, *size)
    manifest = {
        "version": 1,
        "model_id": str(source),
        "arch": "vitpose",
        "total_bytes": total,
        "config": {
            "patch_size": patch[0],
            "patch_pad": PATCH_PAD,
            "patch_k_raw": k_raw,
            "patch_k_pad": k_pad,
            **({"patch_w_f32": 1} if patch_w_f32 else {}),
            "base_img_h": size[0],
            "base_img_w": size[1],
            "default_img_h": size[0],
            "default_img_w": size[1],
            "hidden_dim": hidden,
            "num_layers": layers,
            "num_heads": heads,
            "head_dim": hidden // heads,
            "mlp_dim": int(get("backbone.encoder.layer.0.mlp.fc1.bias").shape[0]),
            "ln_eps": float(backbone.get("layer_norm_eps", 1e-12)),
            "has_cls_token": 0,
            "has_patch_bias": 1,
            "has_pre_ln": 0,
            "has_post_ln": 1,
            "has_layerscale": 0,
            "act_type": ACT_GELU_EXACT,
            "head_type": HEAD_VITPOSE,
            "proj_dim": hidden,
            "head_rows": rows,
            "heatmap_channels": joints,
            "heatmap_size": [grid[0] * scale, grid[1] * scale],
            "scale_factor": scale,
            "dataset": dataset,
            "norm_mean": pp["mean"],
            "norm_std": pp["std"],
        },
        "tensors": w.tensors,
    }
    atomic_write_text(Path(f"{output}.json"), json.dumps(manifest, indent=2))
    return output


def pack_vitpose_weights(
    source: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    dataset: int = 0,
    decode: bool = True,
) -> Path:
    with checkpoint(source) as (config, weights):
        return _pack(config, weights, output, dataset, decode)


def _pack(
    config: dict[str, Any],
    weights: Any,
    output: str | os.PathLike[str],
    dataset: int,
    decode: bool,
) -> Path:
    if config.get("model_type") != "vitpose":
        raise ValueError("Expected a Hugging Face ViTPose checkpoint")
    backbone = config["backbone_config"]
    size = tuple(backbone.get("image_size", (256, 192)))
    stride = backbone.get("patch_size", (16, 16))
    stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
    heads = backbone.get("num_attention_heads", 12)
    eps = backbone.get("layer_norm_eps", 1e-12)
    num_experts = backbone.get("num_experts", 1)
    if type(dataset) is not int or not 0 <= dataset < num_experts:
        raise ValueError("The selected dataset expert is outside the checkpoint")
    get = weights.get_f32
    graph = Graph((*size, 3))
    stem = "backbone.embeddings.patch_embeddings.projection"
    w = get(stem + ".weight").transpose(0, 2, 3, 1)
    x, shape = graph.conv(
        graph.input, (*size, 3), w, get(stem + ".bias"), stride, (2, 2)
    )
    h, width, hidden = shape
    if hidden % heads:
        raise ValueError("ViTPose hidden size must be divisible by the number of heads")
    pos = get("backbone.embeddings.position_embeddings")
    x = graph.add(x, graph.weight(pos[:, 1:] + pos[:, :1]))
    for i in range(backbone.get("num_hidden_layers", 12)):
        layer = f"backbone.encoder.layer.{i}."
        a = layer + "attention.attention."
        y = normalize(graph, x, weights, layer + "layernorm_before", eps)
        q, k, v = [
            project(graph, y, weights, a + name) for name in ("query", "key", "value")
        ]
        y = attention(graph, q, k, v, h * width, heads, heads, hidden // heads)
        x = graph.add(x, project(graph, y, weights, layer + "attention.output.dense"))
        y = normalize(graph, x, weights, layer + "layernorm_after", eps)
        y = graph.activation(project(graph, y, weights, layer + "mlp.fc1"), 1)
        fc = layer + "mlp.fc2"
        if num_experts == 1:
            y = project(graph, y, weights, fc)
        else:
            expert = layer + f"mlp.experts.{dataset}"
            w = np.concatenate((get(fc + ".weight"), get(expert + ".weight")))
            b = np.concatenate((get(fc + ".bias"), get(expert + ".bias")))
            y = graph.linear(y, w, b)
        x = graph.add(x, y)
    x = normalize(graph, x, weights, "backbone.layernorm", eps)
    simple = config.get("use_simple_decoder", True)
    if simple:
        scale = config.get("scale_factor", 4)
        x = graph.activation(x, 0)
        x = graph.op(
            "resize",
            h * width * scale**2 * hidden,
            [h, width, h * scale, width * scale, hidden, 0],
            x,
        )
        shape = (h * scale, width * scale, hidden)
    else:
        for i in (1, 2):
            bn = f"head.batchnorm{i}."
            w = get(f"head.deconv{i}.weight").transpose(1, 2, 3, 0)
            w, b = fold_batchnorm(
                w,
                None,
                get(bn + "weight"),
                get(bn + "bias"),
                get(bn + "running_mean"),
                get(bn + "running_var"),
            )
            x, shape = graph.conv(x, shape, w, b, (2, 2), (1, 1), transposed=True)
            x = graph.activation(x, 0)
    w = get("head.conv.weight").transpose(0, 2, 3, 1)
    pad = (w.shape[1] // 2, w.shape[2] // 2)
    heatmaps, shape = graph.conv(x, shape, w, get("head.conv.bias"), padding=pad)
    if decode:
        graph.op("udp", shape[2], list(shape), heatmaps)
    return graph.write(
        output,
        engine="vitpose",
        variant="simple" if simple else "classic",
        metadata={"dataset": dataset, "decode": decode, "heatmap_shape": shape},
    )
