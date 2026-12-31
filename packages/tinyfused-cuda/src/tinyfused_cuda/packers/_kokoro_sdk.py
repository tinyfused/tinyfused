# SPDX-License-Identifier: MIT
"""Unmerged KModel parameters needed by CUDA for the pitch trajectory."""

from __future__ import annotations

import numpy as np


def _fp32(
    state: dict[str, np.ndarray], name: str, shape: tuple[int, ...]
) -> np.ndarray:
    value = state[name]
    if (
        value.dtype != np.float32
        or value.shape != shape
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"invalid Kokoro tensor {name}")
    return value


def recurrent(state: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    """Keep PyTorch IFGO ordering and the two independently rounded biases."""
    shapes = (
        ("weight_ih", (1024, 640)),
        ("weight_hh", (1024, 256)),
        ("bias_ih", (1024,)),
        ("bias_hh", (1024,)),
    )
    return np.concatenate(
        [
            _fp32(state, f"{prefix}.{name}_l0{direction}", shape).ravel()
            for direction in ("", "_reverse")
            for name, shape in shapes
        ]
    )


def embeddings(state: dict[str, np.ndarray]) -> np.ndarray:
    """Only token type zero is used. Do not pre-add it to position vectors."""
    pos = _fp32(state, "embeddings.position_embeddings.weight", (512, 128))
    name = "embeddings.token_type_embeddings.weight"
    token = state[name]
    if token.ndim != 2 or len(token) < 1:
        raise ValueError(f"invalid Kokoro tensor {name}")
    return np.concatenate([_fp32(state, name, (len(token), 128))[:1], pos])


def pitch_weight(state: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    """Use the same CUDA weight normalization as KModel on cold pack only."""
    import torch

    v, g = (
        torch.from_numpy(state[f"{prefix}.weight_{suffix}"].copy()).to("cuda:0")
        for suffix in ("v", "g")
    )
    weight = torch._weight_norm(v, g, 0).cpu().numpy()
    if weight.dtype != np.float32 or not np.isfinite(weight).all():
        raise ValueError(f"invalid Kokoro pitch weights for {prefix}")
    return weight
