# SPDX-License-Identifier: MIT
"""Numeric regression ensembles with 32 columns and at most six binary splits."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np  # type: ignore[import-not-found]

FEATURES, TREES, LEAVES = 32, 128, 64


def require(condition: bool) -> None:
    if not condition:
        raise ValueError("Unsupported numeric forest layout")


def _first_right(threshold: float, *, inclusive: bool) -> int:
    """Compare ordered float32 keys without losing signed zero or NaN routing."""
    require(not math.isnan(threshold))
    if threshold == math.inf and not inclusive:
        # Positive infinity has the greatest non-NaN key. Only missing values
        # can take the right branch here, via the independent missing bit.
        return 0xFF800001
    with np.errstate(over="ignore"):
        cut = np.float32(threshold)
        if inclusive:
            if float(cut) < threshold:
                cut = np.nextafter(cut, np.float32(np.inf))
        elif float(cut) <= threshold:
            cut = np.nextafter(cut, np.float32(np.inf))
    bits = int(cut.view(np.uint32)) if cut else 0
    return bits ^ (0xFFFFFFFF if bits >> 31 else 0x80000000)


class Tree:
    def __init__(self, rows: Any) -> None:
        self.rows = rows

    def split(
        self,
        index: int,
        column: int,
        threshold: float,
        missing_right: bool,
        *,
        inclusive: bool = False,
    ) -> None:
        require(0 < index < LEAVES and 0 <= column < FEATURES)
        self.rows[index, 0] = _first_right(threshold, inclusive=inclusive)
        self.rows[index, 1] = column | (int(missing_right) << 5)

    def leaf(self, index: int, value: float) -> None:
        # Duplicate a shallow leaf at every possible terminal position.
        require(0 < index < 2 * LEAVES and math.isfinite(value))
        span = 1 << (7 - index.bit_length())
        start = index * span - LEAVES
        self.rows[start : start + span, 2] = np.float32(value).view(np.uint32)


def pack(
    trees: list[Any], encode: Callable[[Tree, Any], None], bias: float = 0.0
) -> tuple[Any, float]:
    require(len(trees) == TREES and math.isfinite(bias))
    table = np.zeros((LEAVES, TREES, 4), dtype=np.uint32)
    table[:, :, 2] = np.float32(np.nan).view(np.uint32)
    for i, source in enumerate(trees):
        encode(Tree(table[:, i]), source)
    require(bool(np.isfinite(table[:, :, 2].view(np.float32)).all()))
    return table.view(np.int32), float(np.float32(bias))
