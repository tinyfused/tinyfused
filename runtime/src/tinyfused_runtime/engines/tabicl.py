# SPDX-License-Identifier: MIT
"""Shared TabICL v1 classifier engine logic."""

from __future__ import annotations

import ctypes as C
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
from numpy.typing import ArrayLike, NDArray  # type: ignore[import-not-found]
from tinyfused_runtime._tabicl import NO_MEMORY, TOO_LARGE

from ._ctypes_wrapper import (
    CTypesABI,
    make_bundled_loader,
    make_raise_native,
    native_call,
)

_ABI = CTypesABI(
    "tf_tabicl",
    {
        "create": (("s", "s", "i"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "reserve": (("v", "i", "i", "i", "i"), "i"),
        "predict": (("v", "v", "v", "i", "i", "i", "i", "i", "v"), "i"),
    },
)


load_tabicl_lib = make_bundled_loader(_ABI)


_raise_native = make_raise_native(
    "tf_tabicl_last_error", "TabICL inference failed"
)


@native_call
def reserve(self: Any, train: int, test: int, columns: int) -> str:
    """Allocate the memory for a table, or tell why it cannot run here."""
    limit = np.iinfo(np.int32).max
    if max(train + test, columns) > limit:
        return TOO_LARGE
    status = self._lib.tf_tabicl_reserve(
        self._handle, train, test, columns, int(self.interactive)
    )
    if status < 0:
        self._raise_native()
    return ("", TOO_LARGE, NO_MEMORY)[status]


def _validate_tabicl_labels(
    labels: NDArray[Any], max_classes: int
) -> tuple[NDArray[Any], int]:
    if labels.dtype.kind not in "iuf" or not np.isfinite(labels).all():
        raise ValueError("TabICL labels must be finite numeric class IDs")
    out_of_range = (labels < 0).any() or (labels >= max_classes).any()
    non_int = labels.dtype.kind == "f" and (labels != np.trunc(labels)).any()
    if out_of_range or non_int:
        raise ValueError("TabICL labels must be integer class IDs in [0, max_classes)")
    dtype = int(labels.dtype.kind == "f")
    return np.ascontiguousarray(labels, dtype=np.float32 if dtype else np.int32), dtype


def _validate_tabicl_table(
    x: ArrayLike, y_train: ArrayLike, max_classes: int
) -> tuple[NDArray[np.float32], NDArray[Any], int, int, int, int]:
    features, labels = np.asarray(x), np.asarray(y_train)
    if features.ndim != 2 or not features.shape[1] or labels.ndim != 1:
        raise ValueError(
            "Expected a two-dimensional table and one-dimensional training labels"
        )
    rows, cols = features.shape
    train = labels.shape[0]
    limit = np.iinfo(np.int32).max
    if not 0 < train < rows <= limit or cols > limit:
        raise ValueError(
            "Expected training and test rows within the supported table dimensions"
        )
    if features.dtype.kind not in "iuf":
        raise ValueError("TabICL features must be real numbers")
    y_arr, dtype = _validate_tabicl_labels(labels, max_classes)
    with np.errstate(over="ignore", invalid="ignore"):
        f32 = np.ascontiguousarray(features, dtype=np.float32)
    if not np.isfinite(f32).all():
        raise ValueError("TabICL features must be finite float32 values")
    return f32, y_arr, train, rows - train, cols, dtype


@native_call
def predict(
    self: Any,
    x: ArrayLike,
    y_train: ArrayLike,
    *,
    interactive: bool | None = None,
) -> NDArray[np.float32]:
    """Return float32 logits of shape (test_rows, max_classes)."""
    features, labels, train, test, cols, dtype = _validate_tabicl_table(
        x, y_train, self.max_classes
    )
    output = np.empty((test, self.max_classes), dtype=np.float32)
    paced = self.interactive if interactive is None else interactive
    status = self._lib.tf_tabicl_predict(
        self._handle,
        features.ctypes.data,
        labels.ctypes.data,
        train,
        test,
        cols,
        dtype,
        int(bool(paced)),
        output.ctypes.data,
    )
    if status != 0:
        self._raise_native()
    return output


METHODS: dict[str, Any] = {
    "_raise_native": _raise_native,
    "reserve": reserve,
    "predict": predict,
}
