# SPDX-License-Identifier: MIT
"""Pack SPAN (Apache-2.0) and Real-ESRGAN RRDBNet (BSD-3-Clause) for super_res."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import TfwWriter, load_torch_zip

# Raise this when the packed bytes change, so that no cache returns an older pack.
PACK_VERSION = "1"

PACKER_FORMAT = "tfw_super_res"


def fold_conv3xc(
    weight1: np.ndarray,
    bias1: np.ndarray,
    weight2: np.ndarray,
    bias2: np.ndarray,
    weight3: np.ndarray,
    bias3: np.ndarray,
    skip_weight: np.ndarray,
    skip_bias: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse 1x1 → 3x3 → 1x1 plus a 1x1 skip, with padding before the first layer."""
    w1, w2, w3, skip = [
        np.asarray(w, dtype=np.float64)
        for w in (weight1, weight2, weight3, skip_weight)
    ]
    b1, b2, b3, bs = [
        np.asarray(b, dtype=np.float64) for b in (bias1, bias2, bias3, skip_bias)
    ]
    if (
        any(w.ndim != 4 for w in (w1, w2, w3, skip))
        or w1.shape[2:] != (1, 1)
        or w2.shape[2:] != (3, 3)
        or w3.shape[2:] != (1, 1)
        or skip.shape != (w3.shape[0], w1.shape[1], 1, 1)
        or w2.shape[1] != w1.shape[0]
        or w3.shape[1] != w2.shape[0]
        or any(
            b.shape != (w.shape[0],)
            for b, w in zip((b1, b2, b3, bs), (w1, w2, w3, skip))
        )
    ):
        raise ValueError("Invalid Conv3XC branch shapes")
    w = np.einsum("ob,bayx,ai->oiyx", w3[:, :, 0, 0], w2, w1[:, :, 0, 0], optimize=True)
    b = w3[:, :, 0, 0] @ (b2 + w2.sum(axis=(2, 3)) @ b1) + b3 + bs
    w[:, :, 1, 1] += skip[:, :, 0, 0]
    return w, b


def _state(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        obj = source
    else:
        path = Path(source)
        if path.suffix == ".safetensors":
            from safetensors.numpy import load_file  # type: ignore[import-not-found]

            obj = load_file(path)
        else:
            obj = load_torch_zip(path)
    if isinstance(obj, Mapping):
        obj = obj.get("params_ema", obj.get("params", obj.get("state_dict", obj)))
    if not isinstance(obj, Mapping) or not obj:
        raise ValueError("Expected a super_res checkpoint state dictionary")
    if all(key.startswith("module.") for key in obj):
        return {key[7:]: value for key, value in obj.items()}
    return dict(obj)


def _conv(state: Mapping[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    if f"{key}.weight" not in state:
        raise ValueError(f"Missing super_res tensor {key}.weight")
    w = np.asarray(state[f"{key}.weight"])
    if w.ndim != 4 or w.dtype.kind != "f":
        raise ValueError(f"Expected an OIHW floating point kernel for {key}")
    b = np.asarray(state.get(f"{key}.bias", np.zeros(w.shape[0], dtype=np.float32)))
    if b.shape != (w.shape[0],) or b.dtype.kind != "f":
        raise ValueError(f"Expected a matching floating point bias for {key}")
    return w, b


def _span_conv(state: Mapping[str, Any], key: str) -> tuple[np.ndarray, np.ndarray]:
    branches = (f"{key}.conv.0", f"{key}.conv.1", f"{key}.conv.2", f"{key}.sk")
    if any(f"{branch}.weight" in state for branch in branches):
        return fold_conv3xc(
            *(item for branch in branches for item in _conv(state, branch))
        )
    if f"{key}.eval_conv.weight" in state:
        return _conv(state, f"{key}.eval_conv")
    return _conv(state, key)


def _layers(
    arch: str, scale: int, c: int, blocks: int, g: int, unshuffle: int
) -> list[tuple[str, int, int, int]]:
    if arch == "span":
        layers = [("conv_1", c, 3, 3)]
        layers.extend(
            (f"block_{i}.c{j}_r", c, c, 3)
            for i in range(1, blocks + 1)
            for j in range(1, 4)
        )
        return layers + [
            ("conv_cat", c, 4 * c, 1),
            ("conv_2", c, c, 3),
            ("upsampler", 3 * scale * scale, c, 3),
        ]
    layers = [("conv_first", c, 3 * unshuffle**2, 3)]
    layers.extend(
        (f"body.{i}.rdb{j}.conv{k + 1}", c if k == 4 else g, c + k * g, 3)
        for i in range(blocks)
        for j in range(1, 4)
        for k in range(5)
    )
    layers += [("conv_body", c, c, 3), ("conv_up1", c, c, 3)]
    if scale * unshuffle == 4:
        layers.append(("conv_up2", c, c, 3))
    return layers + [("conv_hr", c, c, 3), ("conv_last", 3, c, 3)]


def _block_count(state: Mapping[str, Any], span: bool) -> int:
    pattern = r"block_(\d+)\." if span else r"body\.(\d+)\."
    indices = {int(match[1]) for key in state if (match := re.match(pattern, key))}
    first = int(span)
    if indices != set(range(first, first + len(indices))) or not indices:
        raise ValueError("Expected contiguous super_res trunk blocks")
    return len(indices)


def _resolve_span_spec(
    state: Mapping[str, Any],
    span_layout: str | None,
    input_range: float | None,
    rgb_mean: tuple[float, float, float] | None,
) -> tuple[int, int, int, int, str, float, tuple[float, float, float], str]:
    first, _ = _span_conv(state, "conv_1")
    up_name = "upsampler.0" if "upsampler.0.weight" in state else "upsampler"
    up, _ = _conv(state, up_name)
    inferred_scale = math.isqrt(up.shape[0] // 3)
    layout = (
        span_layout
        if span_layout is not None
        else ("upstream" if up_name == "upsampler.0" else "specified")
    )
    if layout not in ("specified", "upstream"):
        raise ValueError("Invalid SPAN layout")
    if input_range is None:
        input_range = 255.0 if layout == "upstream" else 1.0
    if rgb_mean is None:
        rgb_mean = (
            (0.4488, 0.4371, 0.4040) if layout == "upstream" else (0.0, 0.0, 0.0)
        )
    return (
        int(first.shape[0]),
        inferred_scale,
        0,
        1,
        layout,
        float(input_range),
        rgb_mean,
        up_name,
    )


def _resolve_rrdbnet_spec(
    state: Mapping[str, Any],
    span_layout: str | None,
    input_range: float | None,
    rgb_mean: tuple[float, float, float] | None,
) -> tuple[int, int, int, int, str, float, tuple[float, float, float], str]:
    first, _ = _conv(state, "conv_first")
    g = int(_conv(state, "body.0.rdb1.conv1")[0].shape[0])
    unshuffle = 2 if first.shape[1] == 12 else 1
    has_up2 = "conv_up2.weight" in state
    if unshuffle == 2 and not has_up2:
        raise ValueError("Pixel-unshuffle RRDBNet requires two upsampling stages")
    inferred_scale = (4 if has_up2 else 2) // unshuffle
    if span_layout is not None or input_range is not None or rgb_mean is not None:
        raise ValueError("SPAN preprocessing and layout apply only to SPAN")
    return (
        int(first.shape[0]),
        inferred_scale,
        g,
        unshuffle,
        "specified",
        1.0,
        (0.0, 0.0, 0.0),
        "upsampler",
    )


def _pack_super_res_layer(
    state: Mapping[str, Any],
    span: bool,
    up_name: str,
    key: str,
    co: int,
    ci: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if span and key not in ("upsampler", "conv_cat"):
        weight, bias = _span_conv(state, key)
    else:
        weight, bias = _conv(state, up_name if span and key == "upsampler" else key)
    if weight.shape != (co, ci, k, k):
        raise ValueError(f"Unexpected weight shape for {key}: {weight.shape}")
    n = (co + 7) & ~7
    cols = ci * k * k
    matrix = np.zeros((n, (cols + 7) & ~7), dtype="<f2")
    vector = np.zeros(n, dtype="<f4")
    with np.errstate(over="ignore", invalid="ignore"):
        matrix[:co, :cols] = weight.transpose(0, 2, 3, 1).reshape(co, cols)
        vector[:co] = bias
    if not np.isfinite(matrix).all() or not np.isfinite(vector).all():
        raise ValueError(f"Nonfinite or out-of-range super_res tensor {key}")
    return matrix, vector


def pack_super_res_weights(
    source: str | Path | Mapping[str, Any],
    out_path: str | Path,
    *,
    arch: str | None = None,
    scale: int | None = None,
    span_layout: str | None = None,
    input_range: float | None = None,
    rgb_mean: tuple[float, float, float] | None = None,
) -> Path:
    """Pack a local checkpoint or state mapping with 256-byte-aligned tensors.

    Upstream SPAN keys select the upstream head and RGB normalization by default.
    Fused weights use the specified head by default. Override the layout or input
    normalization for checkpoints trained with different settings.
    """
    state = _state(source)
    if arch is None:
        arch = "rrdbnet" if "conv_first.weight" in state else "span"
    if arch not in ("span", "rrdbnet"):
        raise ValueError("super_res arch must be span or rrdbnet")
    span = arch == "span"
    blocks = _block_count(state, span)
    resolver = _resolve_span_spec if span else _resolve_rrdbnet_spec
    c, inferred_scale, g, unshuffle, layout, resolved_range, resolved_mean, up_name = (
        resolver(state, span_layout, input_range, rgb_mean)
    )
    scale = inferred_scale if scale is None else scale
    if type(scale) is not int or scale not in (2, 4) or scale != inferred_scale:
        raise ValueError(
            "Checkpoint does not match the requested super_res scale (2 or 4)"
        )
    if not (
        1 <= c <= 128 and (2 if span else 1) <= blocks <= 32 and (span or 1 <= g <= 64)
    ):
        raise ValueError("Invalid super_res channel or block count")
    if (
        not 0 < resolved_range <= 255
        or len(resolved_mean) != 3
        or any(not 0 <= float(value) <= 1 for value in resolved_mean)
    ):
        raise ValueError("Invalid SPAN input normalization")

    packed = {}
    for key, co, ci, k in _layers(arch, scale, c, blocks, g, unshuffle):
        matrix, vector = _pack_super_res_layer(state, span, up_name, key, co, ci, k)
        packed[f"{key}.weight"] = matrix
        packed[f"{key}.bias"] = vector

    writer = TfwWriter(out_path)
    tensors = {
        key: {
            "offset": writer.write_tensor(key, arr),
            "nbytes": arr.nbytes,
            "shape": list(arr.shape),
            "dtype": arr.dtype.name,
        }
        for key, arr in packed.items()
    }
    return writer.finish(
        {
            "format": PACKER_FORMAT,
            "arch": arch,
            "scale": scale,
            "channels": c,
            "num_blocks": blocks,
            "growth_channels": g,
            "pixel_unshuffle": unshuffle,
            "span_layout": layout,
            "input_range": resolved_range,
            "rgb_mean": [float(x) for x in resolved_mean],
            "tensors": tensors,
        }
    )


def make_super_res_test_state(
    *,
    arch: str = "span",
    scale: int = 4,
    channels: int = 8,
    num_blocks: int | None = None,
    growth_channels: int = 4,
    pixel_unshuffle: bool = True,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Generate seeded, nonzero fixtures in checkpoint OIHW layout."""
    if arch not in ("span", "rrdbnet") or scale not in (2, 4):
        raise ValueError("Expected SPAN or RRDBNet at 2x or 4x")
    if num_blocks is None:
        num_blocks = 6 if arch == "span" else 23
    unshuffle = 2 if arch == "rrdbnet" and scale == 2 and pixel_unshuffle else 1
    rng = np.random.default_rng(seed)
    result = {}
    for name, co, ci, k in _layers(
        arch, scale, channels, num_blocks, growth_channels, unshuffle
    ):
        deviation = 0.8 / math.sqrt(ci * k * k)
        if name == "conv_body":
            # Prevent deep random residual stacks from saturating the test image.
            deviation *= 1.2**-num_blocks
        result[f"{name}.weight"] = rng.normal(0, deviation, (co, ci, k, k)).astype(
            np.float32
        )
        offset = 0.32 if name in ("upsampler", "conv_last") else 0.0
        result[f"{name}.bias"] = rng.uniform(offset - 0.15, offset + 0.15, co).astype(
            np.float32
        )
    return result


def write_super_res_test_weights(out_path: str | Path, **kwargs: Any) -> Path:
    """Write deterministic weights and their manifest for either architecture."""
    return pack_super_res_weights(make_super_res_test_state(**kwargs), out_path)
