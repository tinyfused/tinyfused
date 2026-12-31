# SPDX-License-Identifier: MIT
"""Shared `.tfw` writer & row-padding helpers for Plan-90 packers."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._tfw import (
    TFW_PAGE_ALIGN,
    TFW_TENSOR_ALIGN,
    atomic_tfw_output,
    atomic_write_text,
    load_backend_module,
)

ALIGN = TFW_TENSOR_ALIGN
PAGE_SIZE = TFW_PAGE_ALIGN


def _pad_rows_8(w_2d: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad a 2D weight matrix `[N, K]` along `N` to a multiple of 8."""
    arr = np.ascontiguousarray(w_2d, dtype=np.float32)
    n, k = int(arr.shape[0]), int(arr.shape[1])
    n_pad = ((n + 7) // 8) * 8
    if n_pad == n:
        return arr, n, n
    out = np.zeros((n_pad, k), dtype=np.float32)
    out[:n, :] = arr
    return out, n, n_pad


class _TfwWriter:
    """Atomic `.tfw` writer shared by Plan-90 CUDA & Metal packers."""

    def __init__(
        self,
        path_or_handle: Any,
        *,
        align: int = ALIGN,
        page_size: int = PAGE_SIZE,
    ) -> None:
        self._align = align
        self._page_size = page_size
        self._closed = False
        if hasattr(path_or_handle, "write"):
            self.path = None
            self._out = None
            self.f = path_or_handle
        else:
            self.path = pathlib.Path(path_or_handle)
            self._out = atomic_tfw_output(self.path)
            self.f = self._out.__enter__()
        self.offset = 0
        self.tensors: dict[str, int] = {}

    def __enter__(self) -> _TfwWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._out is not None and not self._closed:
            self._closed = True
            self._out.__exit__(exc_type, exc, tb)

    def abort(self) -> None:
        if self._out is not None and not self._closed:
            self._closed = True
            self._out.__exit__(RuntimeError, RuntimeError("aborted"), None)

    def _pad(self, align: int) -> None:
        rem = self.offset % align
        if rem:
            pad = align - rem
            self.f.write(b"\x00" * pad)
            self.offset += pad

    def add(self, name: str, arr: np.ndarray) -> None:
        self._pad(self._align)
        self.tensors[name] = self.offset
        raw = np.ascontiguousarray(arr).tobytes()
        self.f.write(raw)
        self.offset += len(raw)

    def add_f16(self, name: str, arr: np.ndarray) -> None:
        self.add(name, np.ascontiguousarray(arr, dtype=np.float16))

    def add_f32(self, name: str, arr: np.ndarray) -> None:
        self.add(name, np.ascontiguousarray(arr, dtype=np.float32))

    def projection(self, name: str, arr: np.ndarray, fp32: bool) -> None:
        # Distinct keys prevent an older dylib from reading float weights as half.
        if fp32:
            self.add_f32(name + "_f32", arr)
        else:
            self.add_f16(name, arr)

    def finish(self) -> int:
        self._pad(self._page_size)
        total = self.offset
        if self._out is not None and not self._closed:
            self._closed = True
            self._out.__exit__(None, None, None)
        return total


class _TrackedWeightStore:
    """Wrap backend ``vit._WeightStore`` to track consumed checkpoint tensors."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        self._store = load_backend_module("packers.vit")._WeightStore(model_dir)
        self.consumed: set[str] = set()

    @property
    def source_files(self) -> list[pathlib.Path]:
        return list(self._store.source_files)

    def has(self, key: str) -> bool:
        return bool(self._store.has(key))

    def keys(self) -> set[str]:
        return set(self._store.keys())

    def get_f32(self, key: str) -> np.ndarray:
        self.consumed.add(key)
        return self._store.get_f32(key)

    def close(self) -> None:
        self._store.close()


def conv_nhwc(conv: Any) -> np.ndarray:
    """Convert a ``Conv2d`` weight ``[Co, Ci, Kh, Kw]`` to NHWC 2D ``[Co, Kh*Kw*Ci]`` FP32."""
    w = conv.weight.detach().cpu().float().numpy()
    co, ci, kh, kw = w.shape
    return np.ascontiguousarray(w.transpose(0, 2, 3, 1).reshape(co, kh * kw * ci))


def mark_module_params(used: set[int], *items: Any) -> None:
    """Record parameter object IDs consumed from direct modules or bare ``nn.Parameter`` items."""
    for item in items:
        if item is None:
            continue
        if hasattr(item, "parameters"):
            for p in item.parameters(recurse=False):
                used.add(id(p))
        else:
            used.add(id(item))


def finalize_p90_tfw(
    out_path: pathlib.Path,
    w: _TfwWriter,
    cfg: dict[str, Any],
    arch: str,
    *,
    version: int = 1,
    pack_version: str | None = None,
) -> pathlib.Path:
    """Finish a Plan-90 ``_TfwWriter`` and atomically write its ``.json`` sidecar."""
    total_bytes = w.finish()
    meta: dict[str, Any] = {"version": version}
    if pack_version is not None:
        meta["pack_version"] = pack_version
    meta.update({"arch": arch, "total_bytes": total_bytes, "config": cfg, "tensors": w.tensors})
    atomic_write_text(pathlib.Path(f"{out_path}.json"), json.dumps(meta, indent=2))
    return out_path


def detect_store_prefix(
    store: Any, prefixes: tuple[str, ...], suffix: str
) -> str:
    """Return the first matching key prefix in ``store`` for ``suffix`` or raise ``KeyError``."""
    for pfx in prefixes:
        if store.has(f"{pfx}{suffix}"):
            return pfx
    raise KeyError(f"Could not locate {suffix}")
