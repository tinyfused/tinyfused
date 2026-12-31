# SPDX-License-Identifier: MIT
"""The numbers in the graph of a CNN, and the graph of timm's EfficientNet. The engines of both backends read the same."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

ACT_NONE = 0
ACT_RELU = 1
ACT_SILU = 2
ACT_GELU = 3
ACT_RELU6 = 4
ACT_HARDSWISH = 5
ACT_HARDSIGMOID = 6
ACT_SIGMOID = 7
ACT_LEAKY_RELU = 8

OP_CONV2D = 0
OP_DWCONV2D = 1
OP_POOL2D = 2
OP_GAP = 3
OP_SE_BLOCK = 4
OP_LAYERNORM = 5
OP_GROUPNORM = 6
OP_UPSAMPLE2D = 7
OP_CONCAT2 = 8
OP_LINEAR = 9
OP_ADD2 = 10
OP_SLICE_C = 11


def _activation(act_mod: Any) -> int:
    from torch import nn  # type: ignore[import-not-found]

    if act_mod is None or isinstance(act_mod, nn.Identity):
        return ACT_NONE
    name = type(act_mod).__name__.lower()
    mapping = {
        "relu": ACT_RELU,
        "silu": ACT_SILU,
        "swish": ACT_SILU,
        "gelu": ACT_GELU,
        "relu6": ACT_RELU6,
        "hardswish": ACT_HARDSWISH,
        "hardsigmoid": ACT_HARDSIGMOID,
        "sigmoid": ACT_SIGMOID,
        "leakyrelu": ACT_LEAKY_RELU,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported timm CNN activation {type(act_mod).__name__!r}")
    return mapping[name]


def _pads_as_tensorflow(conv: Any) -> bool:
    return type(conv).__name__ == "Conv2dSame"


def _squeeze(g: Any, in0: int, out: int, se: Any) -> int:
    from torch import nn

    if se is None or isinstance(se, nn.Identity):
        return in0
    if type(se).__name__ != "SqueezeExcite":
        raise ValueError(f"Unsupported timm SE module {type(se).__name__!r}")
    act1 = _activation(getattr(se, "act1", None))
    gate_act = _activation(getattr(se, "gate", None))
    return int(g.se_block(in0, out, se.conv_reduce, se.conv_expand, act1=act1, gate_act=gate_act))


def _block(g: Any, cur: int, blk: Any) -> int:
    from torch import nn

    cls_name = type(blk).__name__
    if type(getattr(blk, "aa", nn.Identity())) is not nn.Identity:
        raise ValueError(f"Unsupported anti-aliasing layer in {cls_name}")
    if getattr(blk, "conv_s2d", None) is not None:
        raise ValueError(f"Unsupported conv_s2d in {cls_name}")
    has_skip = bool(getattr(blk, "has_skip", False))
    nxt = 1 - cur
    if cls_name == "ConvBnAct":
        act1 = _activation(getattr(blk.bn1, "act", None))
        g.conv2d(
            cur,
            nxt,
            blk.conv,
            blk.bn1,
            act=act1,
            res=(cur if has_skip else -1),
            same_pad=_pads_as_tensorflow(blk.conv),
        )
        return nxt
    if cls_name == "EdgeResidual":
        act1 = _activation(getattr(blk.bn1, "act", None))
        act2 = _activation(getattr(blk.bn2, "act", None))
        g.conv2d(cur, 2, blk.conv_exp, blk.bn1, act=act1, same_pad=_pads_as_tensorflow(blk.conv_exp))
        mid = _squeeze(g, 2, 3, getattr(blk, "se", None))
        g.conv2d(
            mid,
            nxt,
            blk.conv_pwl,
            blk.bn2,
            act=act2,
            res=(cur if has_skip else -1),
            same_pad=_pads_as_tensorflow(blk.conv_pwl),
        )
        return nxt
    if cls_name == "InvertedResidual":
        act1 = _activation(getattr(blk.bn1, "act", None))
        act2 = _activation(getattr(blk.bn2, "act", None))
        act3 = _activation(getattr(blk.bn3, "act", None))
        g.conv2d(cur, 2, blk.conv_pw, blk.bn1, act=act1, same_pad=_pads_as_tensorflow(blk.conv_pw))
        g.conv2d(2, 3, blk.conv_dw, blk.bn2, act=act2, same_pad=_pads_as_tensorflow(blk.conv_dw))
        mid = _squeeze(g, 3, 2, getattr(blk, "se", None))
        g.conv2d(
            mid,
            nxt,
            blk.conv_pwl,
            blk.bn3,
            act=act3,
            res=(cur if has_skip else -1),
            same_pad=_pads_as_tensorflow(blk.conv_pwl),
        )
        return nxt
    raise ValueError(f"Unsupported timm EfficientNet block {cls_name!r}")


def pack_timm_efficientnet(graph: Callable[..., Any], model: Any, tfw_path: str | Path) -> Path:
    """Pack an ``EfficientNet`` of timm, for example ``tf_efficientnetv2_s``, with the ``CnnGraphPacker`` of a backend."""
    from torch import nn

    if type(model).__name__ != "EfficientNet" or type(model).__module__ != "timm.models.efficientnet":
        raise ValueError(f"Unsupported timm CNN class {type(model).__module__}.{type(model).__name__}")
    for attr, expected in (
        ("conv_stem", nn.Conv2d),
        ("bn1", nn.BatchNorm2d),
        ("conv_head", nn.Conv2d),
        ("bn2", nn.BatchNorm2d),
        ("classifier", nn.Linear),
    ):
        val = getattr(model, attr, None)
        if not isinstance(val, expected):
            raise TypeError(f"Unsupported timm EfficientNet {attr}: {type(val).__name__!r}")
    gp = getattr(model, "global_pool", None)
    pool_type = getattr(gp, "pool_type", None) or getattr(getattr(gp, "pool", None), "pool_type", None)
    if pool_type != "avg":
        raise ValueError(f"Unsupported timm EfficientNet global_pool type {pool_type!r}")
    fc = model.classifier

    in_c = int(model.conv_stem.in_channels)
    g = graph(tfw_path, in_c=in_c, arch="timm_efficientnet", fold=False)
    stem_act = _activation(getattr(model.bn1, "act", None))
    g.conv2d(0, 1, model.conv_stem, model.bn1, act=stem_act, same_pad=_pads_as_tensorflow(model.conv_stem))
    cur = 1
    for stage in model.blocks:
        for blk in stage:
            cur = _block(g, cur, blk)

    head_act = _activation(getattr(model.bn2, "act", None))
    g.conv2d(cur, 2, model.conv_head, model.bn2, act=head_act, same_pad=_pads_as_tensorflow(model.conv_head))
    g.gap(2, 3)
    g.linear(3, 2, fc)
    extra = {
        "model_type": "timm_efficientnet",
        "is_classifier": 1,
        "num_labels": int(fc.out_features),
        "architecture": str(getattr(model, "default_cfg", {}).get("architecture", "")),
    }
    packed: Path = g.finalize(2, int(fc.out_features), out_is_spatial=False, extra_config=extra)
    return packed
