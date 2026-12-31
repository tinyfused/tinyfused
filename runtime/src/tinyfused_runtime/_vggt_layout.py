# SPDX-License-Identifier: MIT
"""Describe the shared VGGT tensor layout and miniature test fixtures."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_CONFIG: dict[str, Any] = {
    "patch_size": 14,
    "embed_dim": 1024,
    "depth": 24,
    "num_heads": 16,
    "register_tokens": 4,
    "backbone_depth": 24,
    "backbone_grid": 37,
    "camera_depth": 4,
    "camera_heads": 16,
    "camera_iterations": 4,
    "intermediate_layer_idx": (4, 11, 17, 23),
    "dpt_features": 256,
    "dpt_channels": (256, 512, 1024, 1024),
    "dpt_output_features": 32,
}
SYNTHETIC_CONFIG = {
    **DEFAULT_CONFIG,
    "patch_size": 4,
    "embed_dim": 32,
    "depth": 5,
    "num_heads": 4,
    "register_tokens": 2,
    "backbone_depth": 2,
    "backbone_grid": 5,
    "camera_depth": 2,
    "camera_heads": 4,
    "intermediate_layer_idx": (0, 1, 2, 4),
    "dpt_features": 16,
    "dpt_channels": (16, 24, 32, 32),
    "dpt_output_features": 12,
}
_BOUNDS = {
    "patch_size": (1, 64),
    "embed_dim": (4, 2048),
    "depth": (4, 64),
    "num_heads": (1, 64),
    "register_tokens": (0, 32),
    "backbone_depth": (1, 64),
    "backbone_grid": (1, 128),
    "camera_depth": (1, 16),
    "camera_heads": (1, 64),
    "camera_iterations": (1, 16),
    "dpt_features": (8, 1024),
    "dpt_output_features": (1, 256),
}
_BACKBONE = "aggregator.patch_embed"


def _config(
    initial: Mapping[str, Any], overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    c = {**initial, **(overrides or {})}
    if set(c) != set(DEFAULT_CONFIG):
        raise ValueError(
            f"Unknown or missing VGGT configuration fields: {sorted(set(c) ^ set(DEFAULT_CONFIG))}"
        )
    for key, (low, high) in _BOUNDS.items():
        value = c[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"Invalid VGGT configuration field {key}")
    _check_dimensions(c)
    _validate_taps_and_channels(c)
    return c


def _check_dimensions(c: Mapping[str, Any]) -> None:
    d, heads, ch = c["embed_dim"], c["num_heads"], c["camera_heads"]
    if (
        d % heads
        or (d // heads) % 4
        or d // heads > 128
        or 2 * d % ch
        or 2 * d // ch > 128
        or c["dpt_features"] % 8
    ):
        raise ValueError("Invalid VGGT attention or DPT dimensions")


def _validate_taps_and_channels(c: dict[str, Any]) -> None:
    for key in ("intermediate_layer_idx", "dpt_channels"):
        values = c[key]
        if (
            not isinstance(values, (tuple, list))
            or len(values) != 4
            or not all(type(v) is int for v in values)
        ):
            raise ValueError(f"Invalid VGGT configuration field {key}")
        c[key] = tuple(values)
    taps = c["intermediate_layer_idx"]
    if tuple(sorted(set(taps))) != taps or not 0 <= taps[0] <= taps[-1] < c["depth"]:
        raise ValueError("Invalid VGGT tap indices")
    if any(n % 4 or not 4 <= n <= 2048 for n in c["dpt_channels"]):
        raise ValueError("Invalid VGGT DPT channel counts")


@dataclass(frozen=True)
class _Tensor:
    name: str
    source: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: str = "float32"
    transpose_stride: int = 0

    def convert(self, array: NDArray[Any]) -> NDArray[Any]:
        if tuple(array.shape) != self.source or array.dtype.kind != "f":
            raise ValueError(f"Invalid VGGT checkpoint shape or dtype for {self.name}")
        if self.transpose_stride:
            if len(self.source) == 4:
                array = array.transpose(2, 3, 1, 0)
            else:
                array = np.tile(array, self.transpose_stride**2)
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.asarray(
                array, dtype=np.dtype(self.dtype).newbyteorder("<")
            ).reshape(self.shape)
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite or out-of-range VGGT tensor {self.name}")
        return result


def _linear(
    key: str,
    n: int,
    k: int,
    kernel: int = 0,
    *,
    bias: bool = True,
    transpose: bool = False,
) -> Iterator[_Tensor]:
    if transpose:
        if kernel <= 1 or n != k:
            raise ValueError("Invalid VGGT transposed convolution dimensions")
        yield _Tensor(
            key + ".weight",
            (k, n, kernel, kernel),
            (n * kernel**2, k),
            "float16",
            kernel,
        )
        yield _Tensor(key + ".bias", (n,), (n * kernel**2,), transpose_stride=kernel)
    else:
        source = (n, k, kernel, kernel) if kernel else (n, k)
        yield _Tensor(key + ".weight", source, (n, k * max(1, kernel) ** 2), "float16")
        if bias:
            yield _Tensor(key + ".bias", (n,), (n,))


def _norm(key: str, d: int) -> Iterator[_Tensor]:
    for param in ("weight", "bias"):
        yield _Tensor(f"{key}.{param}", (d,), (d,))


def _blocks(
    name: str, count: int, d: int, heads: int, *, qk_norm: bool = False
) -> Iterator[_Tensor]:
    for i in range(count):
        prefix = f"{name}.{i}"
        yield from _norm(prefix + ".norm1", d)
        yield from _norm(prefix + ".norm2", d)
        yield from _linear(prefix + ".attn.qkv", 3 * d, d)
        yield from _linear(prefix + ".attn.proj", d, d)
        if qk_norm:
            yield from _norm(prefix + ".attn.q_norm", d // heads)
            yield from _norm(prefix + ".attn.k_norm", d // heads)
        yield from _linear(prefix + ".mlp.fc1", 4 * d, d)
        yield from _linear(prefix + ".mlp.fc2", d, 4 * d)
        for key in ("ls1", "ls2"):
            yield _Tensor(f"{prefix}.{key}.gamma", (d,), (d,))


def _dense_tensors(head: str, c: dict[str, Any], output: int) -> Iterator[_Tensor]:
    features = c["dpt_features"]
    scratch = head + ".scratch"
    yield from _norm(head + ".norm", 2 * c["embed_dim"])
    for i, n in enumerate(c["dpt_channels"]):
        yield from _linear(f"{head}.projects.{i}", n, 2 * c["embed_dim"], 1)
        if i < 2:
            yield from _linear(
                f"{head}.resize_layers.{i}", n, n, 4 >> i, transpose=True
            )
        if i == 3:
            yield from _linear(f"{head}.resize_layers.{i}", n, n, 3)
        yield from _linear(f"{scratch}.layer{i + 1}_rn", features, n, 3, bias=False)
        ref = f"{scratch}.refinenet{i + 1}"
        for unit in (1, 2) if i < 3 else (2,):
            for conv in (1, 2):
                yield from _linear(
                    f"{ref}.resConfUnit{unit}.conv{conv}", features, features, 3
                )
        yield from _linear(ref + ".out_conv", features, features, 1)
    yield from _linear(scratch + ".output_conv1", features // 2, features, 3)
    yield from _linear(
        scratch + ".output_conv2.0", c["dpt_output_features"], features // 2, 3
    )
    yield from _linear(scratch + ".output_conv2.2", output, c["dpt_output_features"], 1)


def _tensors(c: dict[str, Any]) -> Iterator[_Tensor]:
    d, r, heads = c["embed_dim"], c["register_tokens"], c["num_heads"]
    p = 1 + c["backbone_grid"] ** 2
    yield from _linear(_BACKBONE + ".patch_embed.proj", d, 3, c["patch_size"])
    yield _Tensor(_BACKBONE + ".cls_token", (1, 1, d), (d,))
    yield _Tensor(_BACKBONE + ".pos_embed", (1, p, d), (p, d))
    yield _Tensor("aggregator.camera_token", (1, 2, 1, d), (2, d))
    if r:
        yield _Tensor(_BACKBONE + ".register_tokens", (1, r, d), (r, d))
        yield _Tensor("aggregator.register_token", (1, 2, r, d), (2, r, d))
    yield from _blocks(_BACKBONE + ".blocks", c["backbone_depth"], d, heads)
    yield from _norm(_BACKBONE + ".norm", d)
    for branch in ("frame", "global"):
        yield from _blocks(
            f"aggregator.{branch}_blocks", c["depth"], d, heads, qk_norm=True
        )

    camera = "camera_head"
    yield from _blocks(camera + ".trunk", c["camera_depth"], 2 * d, c["camera_heads"])
    yield from _norm(camera + ".token_norm", 2 * d)
    yield from _norm(camera + ".trunk_norm", 2 * d)
    yield _Tensor(camera + ".empty_pose_tokens", (1, 1, 9), (9,))
    yield from _linear(camera + ".embed_pose", 2 * d, 9)
    yield from _linear(camera + ".poseLN_modulation.1", 6 * d, 2 * d)
    yield from _linear(camera + ".pose_branch.fc1", d, 2 * d)
    yield from _linear(camera + ".pose_branch.fc2", 9, d)
    yield from _dense_tensors("depth_head", c, 2)
    yield from _dense_tensors("point_head", c, 4)


def _synthetic(spec: _Tensor, rng: np.random.Generator) -> NDArray[Any]:
    name = spec.name
    if spec.dtype == "float16":
        fan_in = int(np.prod(spec.source[1:]))
        if spec.transpose_stride:
            fan_in = spec.source[0]
        return rng.normal(0.0, 0.6 / np.sqrt(fan_in), spec.source).astype(np.float32)
    value = rng.normal(0.0, 0.08, spec.source).astype(np.float32)
    if name.endswith(".weight"):
        value += 1.0
    if name.endswith(".gamma"):
        value += 0.45
    if name == "camera_head.pose_branch.fc2.bias":
        value[6:9] += (0.25, 0.20, 0.23)
    return value


def synthetic_state_dict(
    seed: int = 0, config: Mapping[str, Any] | None = None
) -> dict[str, NDArray[Any]]:
    """Generate a deterministic miniature checkpoint with upstream tensor names and layouts."""
    rng = np.random.default_rng(seed)
    return {
        t.name: _synthetic(t, rng) for t in _tensors(_config(SYNTHETIC_CONFIG, config))
    }
