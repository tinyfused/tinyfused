# SPDX-License-Identifier: MIT
"""Buffalo L parameters in dispatch order for the FP32 Metal plan."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._onnx_pb import Graph, _graph, iter_fields

CHECKPOINT = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"
_FOUR = np.array(
    [
        [1 / 4, 0, 0],
        [-1 / 6, -1 / 6, -1 / 6],
        [-1 / 6, 1 / 6, -1 / 6],
        [1 / 24, 1 / 12, 1 / 6],
        [1 / 24, -1 / 12, 1 / 6],
        [0, 0, 1],
    ],
    dtype=np.float32,
)
_TWO = np.array(
    [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], dtype=np.float32
)


def _panels(weights: Any, columns: int = 4) -> Any:
    planes, k, n = weights.shape
    tiles = weights.reshape(planes, k // 8, 8, n // (columns * 8), columns, 8)
    return tiles.transpose(0, 3, 1, 4, 2, 5)


def _winograd(weights: Any) -> Any:
    n, k, _, _ = weights.shape
    basis = _FOUR if k <= 128 else _TWO
    transformed = basis @ weights @ basis.T
    columns = 8 if k == 256 else 4
    flat = transformed.reshape(n, k, -1).transpose(2, 1, 0)
    return _panels(flat, columns)


def _merged(main: Any, skip: Any) -> Any:
    n = main.shape[0]

    def flatten(weights: Any) -> Any:
        return weights.transpose(0, 2, 3, 1).reshape(n, -1)

    joined = np.concatenate([flatten(main), flatten(skip)], axis=1)
    return _panels(joined.T[None])


class _Writer:
    """Consume only the known graph. No weights or activations go to disk."""

    def __init__(self, graph: Graph):
        self.nodes = iter(graph.node)
        self.weights = graph.initializer
        self.data = bytearray()

    def take(self, op: str) -> list[Any]:
        node = next(self.nodes)
        if node.op_type != op:
            raise ValueError(f"Expected {op} in Buffalo L")
        return [self.weights[name] for name in node.input[1:]] if op != "Add" else []

    def store(self, *arrays: Any) -> None:
        for array in arrays:
            self.data.extend(memoryview(np.ascontiguousarray(array)).cast("B"))

    def affine(self) -> None:
        weight, bias, mean, variance = self.take("BatchNormalization")
        scale = weight / np.sqrt(variance + np.float32(1e-5))
        self.store(scale, bias - scale * mean)

    def block(self, first: bool) -> None:
        self.affine()
        w, b = self.take("Conv")
        self.store(_winograd(w), *self.take("PRelu"), b)
        w, b = self.take("Conv")
        if first:
            shortcut, offset = self.take("Conv")
            self.store(_merged(w, shortcut), b + offset)
        else:
            self.store(_winograd(w), b)
        self.take("Add")

    def build(self) -> bytearray:
        w, b = self.take("Conv")
        self.store(w.transpose(2, 3, 1, 0), b, *self.take("PRelu"))
        for blocks in (3, 4, 14, 3):
            for index in range(blocks):
                self.block(index == 0)
        self.affine()
        self.take("Flatten")
        w, b = self.take("Gemm")
        fc = w.reshape(512, 512, 7, 7).transpose(0, 2, 3, 1)
        self.store(fc, b)
        self.affine()
        return self.data


def pack(snapshot: bytes) -> bytearray:
    """Validate the exact bytes parsed, including all batch statistics."""
    if hashlib.sha256(snapshot).hexdigest() != CHECKPOINT:
        raise ValueError("Unsupported Buffalo L checkpoint")
    graph = next(data for number, _, data in iter_fields(snapshot) if number == 7)
    return _Writer(_graph(graph, Path())).build()
