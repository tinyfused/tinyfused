# SPDX-License-Identifier: Apache-2.0
"""Shared RF-DETR single-image object detection engine logic."""

from __future__ import annotations

import ctypes as C
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import (
    CTypesABI,
    make_bundled_loader,
    make_raise_native,
    native_call,
)

_ABI = CTypesABI(
    "tf_rf_detr",
    {
        "create": (("s", "s", "i"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "detect": (("v", "v", "i", "i", "i", "i", "v", "v"), "i"),
    },
)


load_rf_detr_lib = make_bundled_loader(_ABI, strict_env=True)


def _valid_rf_detr_manifest(
    manifest: dict[str, Any], packer_format: str, variants: Any
) -> bool:
    return (
        manifest.get("format") == packer_format
        and manifest.get("version") == 1
        and manifest.get("license") == "apache-2.0"
        and manifest.get("variant") in variants
    )


def parse_rf_detr_dims(
    manifest: dict[str, Any], *, packer_format: str, variants: Any
) -> tuple[int, int]:
    if not _valid_rf_detr_manifest(manifest, packer_format, variants):
        raise ValueError("Invalid RF-DETR manifest")
    cfg = manifest.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("Missing RF-DETR configuration")
    n, c = cfg.get("num_queries"), cfg.get("num_classes")
    if type(n) is not int or type(c) is not int or not (1 <= n <= 1024 and 1 <= c <= 2048):
        raise ValueError("Invalid RF-DETR output dimensions")
    return n, c


def verify_rf_detr_identity(
    self: Any, identity: tuple[os.stat_result, os.stat_result], sidecar: Path
) -> None:
    try:
        opened = (self.tfw_path.stat(), sidecar.stat())
        if any(
            not os.path.samestat(a, b)
            or a.st_mtime_ns != b.st_mtime_ns
            or a.st_size != b.st_size
            for a, b in zip(identity, opened, strict=True)
        ):
            raise RuntimeError("RF-DETR weights changed while being loaded")
    except Exception:
        self.close()
        raise


@property
def num_queries(self: Any) -> int:
    return self._output_dims[0]


@property
def num_classes(self: Any) -> int:
    return self._output_dims[1]


_raise_native = make_raise_native(
    "tf_rf_detr_last_error", "RF-DETR native inference failed"
)


def _valid_rf_detr_shape(arr: np.ndarray) -> bool:
    return (
        arr.ndim == 3
        and arr.shape[-1] == 3
        and all(0 < axis <= 8192 for axis in arr.shape[:2])
        and arr.dtype in (np.dtype("uint8"), np.dtype("float32"))
    )


def _validate_rf_detr_image(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if not _valid_rf_detr_shape(arr):
        raise ValueError(
            "Expected uint8 or float32 RGB image of shape [height, width, 3]"
        )
    if arr.dtype == np.float32 and (
        not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 1
    ):
        raise ValueError("Float32 RGB values must be finite and in [0, 1]")
    return np.ascontiguousarray(arr)


@native_call
def detect(
    self: Any, image: Any, *, interactive: bool | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Accept uint8 RGB or float32 RGB in [0, 1], shaped [height, width, 3]."""
    arr = _validate_rf_detr_image(image)
    logits = np.empty((self.num_queries, self.num_classes), dtype=np.float32)
    boxes = np.empty((self.num_queries, 4), dtype=np.float32)
    paced = self.interactive if interactive is None else bool(interactive)
    if self._lib.tf_rf_detr_detect(
        self._handle,
        arr.ctypes.data,
        arr.shape[0],
        arr.shape[1],
        int(arr.dtype == np.float32),
        int(paced),
        logits.ctypes.data,
        boxes.ctypes.data,
    ):
        self._raise_native()
    return logits, boxes


METHODS: dict[str, Any] = {
    "num_queries": num_queries,
    "num_classes": num_classes,
    "_raise_native": _raise_native,
    "detect": detect,
}


def make_rf_detr_from_pretrained(pack_fn: Any) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        checkpoint: str | Path | None = None,
        *,
        variant: str = "nano",
        output_path: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        """Pack an official detection model, then load it into the native backend."""
        return cls(pack_fn(checkpoint, output_path, variant=variant), **kwargs)

    return from_pretrained
