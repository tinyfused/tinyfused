# SPDX-License-Identifier: MIT
"""Shared VGGT multi-view camera, depth and point-map engine logic."""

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

OUTPUTS = ("camera_pose", "depth", "depth_conf", "world_points", "world_conf")

_ABI = CTypesABI(
    "tf_vggt",
    {
        "create": (("s", "s", "i"), "v"),
        "destroy": (("v",), None),
        "last_error": ((), "s"),
        "reconstruct": (("v", "v", "i", "i", "i", "i", "i", "v", "v", "v", "v", "v"), "i"),
    },
)


load_vggt_lib = make_bundled_loader(_ABI, strict_env=True)


def _identity(path: Path) -> tuple[int, int, int, int]:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def parse_vggt_patch_size(
    meta: dict[str, Any], *, packer_format: str, expected_version: int
) -> int:
    if meta.get("format") != packer_format or meta.get("version") != expected_version:
        raise ValueError("Invalid VGGT manifest format or version")
    config = meta.get("config")
    if not isinstance(config, dict):
        raise ValueError("Invalid VGGT manifest config")
    patch_size = config.get("patch_size")
    if type(patch_size) is not int or not 1 <= patch_size <= 64:
        raise ValueError("Invalid VGGT patch size")
    return patch_size


def verify_vggt_identity(
    self: Any, expected: tuple[tuple[int, int, int, int], tuple[int, int, int, int]], sidecar: Path
) -> None:
    try:
        if expected != (_identity(self.tfw_path), _identity(sidecar)):
            raise RuntimeError("VGGT weights changed while being loaded")
    except Exception:
        self.close()
        raise


_raise_native = make_raise_native(
    "tf_vggt_last_error", "VGGT GPU call failed"
)


def _validate_vggt_dtype(array: np.ndarray) -> int:
    if array.dtype == np.uint8:
        return 1
    if array.dtype != np.float32:
        raise TypeError("VGGT RGB views must have dtype float32 or uint8")
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError("VGGT float32 RGB values must be finite and in [0, 1]")
    return 0


def _validate_vggt_images(images: Any, patch_size: int) -> tuple[np.ndarray, int]:
    array = np.asarray(images)
    if array.ndim != 4 or array.shape[-1] != 3 or not all(array.shape[:3]):
        raise ValueError("Expected nonempty VGGT RGB views of shape [S, H, W, 3]")
    s, h, w, _ = array.shape
    if h % patch_size or w % patch_size or max(s, h, w) >= 2**31:
        raise ValueError(
            f"VGGT image dimensions must be multiples of patch size {patch_size}"
        )
    dtype = _validate_vggt_dtype(array)
    return np.ascontiguousarray(array), dtype


@native_call
def reconstruct(
    self: Any, images: Any, *, interactive: bool | None = None
) -> dict[str, np.ndarray]:
    """Reconstruct RGB views of shape [S, H, W, 3]."""
    array, dtype = _validate_vggt_images(images, self.patch_size)
    s, h, w, _ = array.shape
    shapes = ((s, 9), (s, h, w), (s, h, w), (s, h, w, 3), (s, h, w))
    result = {key: np.empty(shape, np.float32) for key, shape in zip(OUTPUTS, shapes)}
    mode = self.interactive if interactive is None else bool(interactive)
    if self._lib.tf_vggt_reconstruct(
        self._handle,
        array.ctypes.data,
        s,
        h,
        w,
        dtype,
        int(mode),
        *(x.ctypes.data for x in result.values()),
    ):
        self._raise_native()
    return result


METHODS: dict[str, Any] = {
    "_raise_native": _raise_native,
    "reconstruct": reconstruct,
}


def make_vggt_from_pretrained(pack_fn: Any, model_id: str) -> Any:
    @classmethod
    def from_pretrained(
        cls: type[Any],
        model: str | Path = model_id,
        *,
        tfw_path: str | Path | None = None,
        **kwargs: Any,
    ) -> Any:
        """Pack a local or allowlisted checkpoint and open it."""
        return cls(pack_fn(model, tfw_path), **kwargs)

    return from_pretrained
