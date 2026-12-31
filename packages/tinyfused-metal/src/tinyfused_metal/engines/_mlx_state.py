# SPDX-License-Identifier: MIT
"""Notice changes to MLX parameters after their weights were packed."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any


def same_tree(before: Any, after: Any) -> bool:
    """Compare MLX parameter structure and leaf identity without GPU reads."""
    if isinstance(before, dict) and isinstance(after, dict):
        return before.keys() == after.keys() and all(
            same_tree(value, after[key]) for key, value in before.items()
        )
    if isinstance(before, (tuple, list)) and type(after) is type(before):
        return len(before) == len(after) and all(
            same_tree(left, right) for left, right in zip(before, after)
        )
    return before is after


def pin_weights(weights: Any) -> Callable[[], bool]:
    """Pin MLX buffers with views so item assignment cannot recycle their addresses."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    leaves = [value for _, value in tree_flatten(weights)]
    views = [array[:] for array in leaves]
    mx.eval(views)

    def buffer_id(array: Any) -> int:
        return ctypes.addressof(ctypes.c_ubyte.from_buffer(array))

    def unchanged() -> bool:
        try:
            return all(
                value.shape == view.shape
                and value.dtype == view.dtype
                and buffer_id(value) == buffer_id(view)
                for value, view in zip(leaves, views)
            )
        except (TypeError, ValueError, BufferError):
            # A broadcast update can produce a non-contiguous array.
            return False

    return unchanged
