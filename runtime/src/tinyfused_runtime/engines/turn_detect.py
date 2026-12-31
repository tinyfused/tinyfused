# SPDX-License-Identifier: MIT
"""Shared plan-engine implementation for turn_detect, vitpose, and insightface."""

from __future__ import annotations

import ctypes as C
import math
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]

from ._ctypes_wrapper import native_call, native_close


class _Step(C.Structure):
    _fields_ = [("op", C.c_int32), ("count", C.c_int32), ("params", C.c_int32 * 16)]


class _Source(C.Structure):
    _fields_ = [("offset", C.c_uint32), ("weight", C.c_uint32)]


class _Dispatch(C.Structure):
    _fields_ = [("step", _Step), ("sources", _Source * 4), ("output", C.c_uint32)]


# C symbol prefix of each library built from the shared plan engine source; equals
# ENGINE_SPECS[engine].c_prefix, so no two libraries export the same C name.
C_PREFIX = {"turn_detect": "tf_td", "vitpose": "tf_vp", "insightface": "tf_if"}


class _Api:
    """One plan library's C entry points as ``tf_plan_*``, whatever its own prefix."""

    def __init__(self, lib: C.CDLL, prefix: str, backend: str) -> None:
        self.lib = lib
        self.tf_plan_create = getattr(lib, f"{prefix}_create")
        self.tf_plan_create.argtypes = (
            [C.c_char_p, C.POINTER(_Dispatch), C.c_size_t]
            + [C.c_uint32] * 4
            + [C.c_int] * 2
        )
        self.tf_plan_create.restype = C.c_void_p
        self.tf_plan_destroy = getattr(lib, f"{prefix}_destroy")
        self.tf_plan_destroy.argtypes = [C.c_void_p]
        self.tf_plan_destroy.restype = None
        self.tf_plan_run = getattr(lib, f"{prefix}_run")
        self.tf_plan_run.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        self.tf_plan_run.restype = C.c_int
        self.tf_plan_run_device: Any = None
        if backend == "cuda":
            self.tf_plan_run_device = getattr(lib, f"{prefix}_run_device")
            self.tf_plan_run_device.argtypes = [
                C.c_void_p,
                C.c_size_t,
                C.c_size_t,
                C.c_size_t,
            ]
            self.tf_plan_run_device.restype = C.c_int
        self.tf_plan_last_error = getattr(lib, f"{prefix}_last_error")
        self.tf_plan_last_error.argtypes = []
        self.tf_plan_last_error.restype = C.c_char_p


def load_plan_api(
    engine: str,
    path: str | os.PathLike[str] | None,
    *,
    backend: str,
    pkg_file: str | os.PathLike[str],
    loader: Callable[[str], Any],
) -> _Api:
    if path is None:
        directory: str | Path | None = os.getenv(f"TINYFUSED_{backend.upper()}_LIB_DIR")
        directory = (
            Path(directory)
            if directory
            else Path(pkg_file).absolute().parents[1] / "_libs"
        )
        ext = "dylib" if backend == "metal" else "so"
        path = directory / f"libtf_{engine}_{backend}.{ext}"
    return _Api(loader(os.fspath(path)), C_PREFIX[engine], backend)


def make_dispatch(
    ops: Sequence[str],
    op: str,
    count: int,
    params: Sequence[int],
    refs: Iterable[tuple[int, bool]],
    dest: int,
) -> _Dispatch:
    sources = [_Source(offset, int(weight)) for offset, weight in refs]
    return _Dispatch(
        _Step(ops.index(op), count, (C.c_int32 * 16)(*params)),
        (_Source * 4)(*sources),
        dest,
    )


@native_call
def engine_forward(self: Any, flattened: Any) -> Any:
    output = np.empty(self.output_count, dtype=np.float32)
    rc = self._lib.tf_plan_run(self._handle, flattened.ctypes.data, output.ctypes.data)
    if rc != 0:
        raise RuntimeError(self._lib.tf_plan_last_error().decode())
    return output


@native_close
def engine_close(self: Any) -> None:
    if getattr(self, "_handle", None):
        handle, self._handle = self._handle, None
        self._lib.tf_plan_destroy(handle)


def operation_init(
    self: Any,
    op: str,
    input_counts: Sequence[int],
    params: Sequence[int],
    *,
    lib_path: str | os.PathLike[str] | None = None,
    device: int = 0,
    precision: str = "f32",
) -> None:
    counts: dict[str, Callable[[], int]] = {
        "turn_mean": lambda: 1,
        "udp": lambda: params[2],
        "l2": lambda: params[0],
        "linear": lambda: params[0] * params[2],
        "norm": lambda: input_counts[0],
        "rope": lambda: input_counts[0],
        "qkv_attention": lambda: params[0] * params[2] * params[4],
    }
    count = counts[op]() if op in counts else None
    if count is None:
        raise ValueError(f"Unsupported standalone operation {op}")
    sizes, output = self._signature(op, count, params)
    if tuple(input_counts) != sizes or not all(sizes):
        raise ValueError(f"Expected input lengths {sizes}")
    offsets = [0]
    for size in sizes:
        offsets.append(self._align(offsets[-1] + size * 4))
    self.sizes, self.offsets = sizes, offsets
    self.staging = np.empty(offsets[-1] // 4, dtype=np.float32)
    steps = [
        make_dispatch(
            self._ops, op, count, params, [(i, False) for i in offsets[:-1]], offsets[-1]
        )
    ]
    self._handle = self._open(
        None,
        steps,
        self._align(offsets[-1] + output * 4),
        self.staging.size,
        output,
        offsets[-1],
        lib_path,
        device,
        precision,
    )


def operation_call(self: Any, *values: Any) -> Any:
    if tuple(np.size(x) for x in values) != self.sizes:
        raise ValueError(f"Expected input lengths {self.sizes}")
    with self._call_lock:
        for value, size, offset in zip(values, self.sizes, self.offsets):
            self.staging[offset // 4 : offset // 4 + size] = np.asarray(
                value, dtype=np.float32
            ).reshape(-1)
        return self._forward(self.staging)


def _validate_plan_layout(
    manifest: dict[str, Any], engine: str, packer_format: str
) -> tuple[int, int]:
    if (manifest.get("format"), manifest.get("version"), manifest.get("engine")) != (
        packer_format,
        1,
        engine,
    ):
        raise ValueError(f"Invalid {engine} pack")
    arena = manifest["arena_bytes"]
    shape = tuple(manifest["input_shape"])
    bad_shape = not shape or any(type(x) is not int or x <= 0 for x in shape)
    bad_arena = type(arena) is not int or not 0 < arena < 2**32 or arena % 4
    if bad_shape or bad_arena:
        raise ValueError("Invalid execution plan memory layout")
    return arena, math.prod(shape)


def _valid_source_extent(
    start: int, weight: bool, size: int, table: dict[int, int]
) -> bool:
    if type(weight) is not bool or type(start) is not int or start < 0 or start % 4:
        return False
    stop = start + size * 4
    return any(base <= start and stop <= base + length for base, length in table.items())


def _validate_step_sources(
    refs: Sequence[tuple[int, bool]],
    sizes: Sequence[int],
    dest: int,
    output_bytes: int,
    weights: dict[int, int],
    live: dict[int, int],
) -> None:
    for (start, weight), size in zip(refs, sizes):
        table = weights if weight is True else live
        if not _valid_source_extent(start, weight, size, table):
            raise ValueError("Invalid operation source extent")
        if not weight and start < dest + output_bytes and dest < start + size * 4:
            raise ValueError("Operation source and destination overlap")


def _valid_dest(dest: int, output_bytes: int, arena: int) -> bool:
    return type(dest) is int and 0 <= dest and dest % 4 == 0 and dest + output_bytes <= arena


def _validate_step(
    op: str,
    count: int,
    params: Sequence[int],
    refs: Sequence[tuple[int, bool]],
    dest: int,
    arena: int,
    weights: dict[int, int],
    live: dict[int, int],
    signature: Callable[[str, int, Sequence[int]], tuple[tuple[int, ...], int]],
) -> tuple[int, dict[int, int]]:
    sizes, output = signature(op, count, params)
    if len(refs) != len(sizes) or not all(sizes):
        raise ValueError("Invalid operation operands")
    output_bytes = output * 4
    if not _valid_dest(dest, output_bytes, arena):
        raise ValueError("Invalid operation destination")
    _validate_step_sources(refs, sizes, dest, output_bytes, weights, live)
    updated = {
        start: size
        for start, size in live.items()
        if start + size <= dest or start >= dest + output_bytes
    }
    updated[dest] = output_bytes
    return output, updated


def read_plan(
    path: str | os.PathLike[str],
    engine: str,
    *,
    validate_tfw: Callable[[str | os.PathLike[str]], dict[str, Any]],
    packer_format: str,
    ops: Sequence[str],
    signature: Callable[[str, int, Sequence[int]], tuple[tuple[int, ...], int]],
) -> tuple[dict[str, Any], list[_Dispatch], int, int]:
    manifest = validate_tfw(path)
    arena, input_count = _validate_plan_layout(manifest, engine, packer_format)
    live = {0: input_count * 4}
    weights = {x["offset"]: x["nbytes"] for x in manifest["tensors"].values()}
    steps = []
    output = 0
    dest = 0
    for op, count, params, refs, dest in manifest["steps"]:
        output, live = _validate_step(
            op, count, params, refs, dest, arena, weights, live, signature
        )
        steps.append(make_dispatch(ops, op, count, params, refs, dest))
    if not steps or output != manifest["output_count"] or input_count * 4 > arena:
        raise ValueError("Invalid operation output")
    return manifest, steps, input_count, dest


def turn_detector_init(
    self: Any,
    path: str | os.PathLike[str],
    *,
    lib_path: str | os.PathLike[str] | None = None,
    device: int = 0,
    precision: str = "mixed",
) -> None:
    self.manifest, steps, count, dest = read_plan(
        path,
        self.engine,
        validate_tfw=self._validate_tfw,
        packer_format=self._format,
        ops=self._ops,
        signature=self._signature,
    )
    self.input_shape = tuple(self.manifest["input_shape"])
    self._handle = self._open(
        path,
        steps,
        self.manifest["arena_bytes"],
        count,
        self.manifest["output_count"],
        dest,
        lib_path,
        device,
        precision,
    )


@property
@native_call
def smart_turn_active(self: Any) -> bool:
    """Whether the library recognizes this exact v2 plan for specialization."""
    query = getattr(self._lib.lib, "tf_td_smart_turn_active", None)
    if query is None:
        return False
    query.argtypes = [C.c_void_p]
    query.restype = C.c_int
    return bool(query(self._handle))


def turn_detector_forward(self: Any, value: Any) -> Any:
    x = np.ascontiguousarray(value, dtype=np.float32)
    if x.shape != self.input_shape:
        raise ValueError(f"Expected input shape {self.input_shape}, got {x.shape}")
    if self.manifest.get("variant") == "smart-turn-v2":
        length = float(x.flat[-1])
        if not length.is_integer() or not 400 <= length < x.size:
            raise ValueError("Invalid Smart-Turn v2 audio length")
    return self._forward(x)


@native_call
def turn_detector_forward_device(
    self: Any, input_ptr: int, output_ptr: int, *, stream: int
) -> None:
    """Enqueue into caller-owned CUDA buffers on an explicit CUDA stream."""
    if self._lib.tf_plan_run_device is None:
        raise RuntimeError("Device-pointer inference requires the CUDA backend")
    if (
        self._lib.tf_plan_run_device(self._handle, input_ptr, output_ptr, stream)
        != 0
    ):
        raise RuntimeError(self._lib.tf_plan_last_error().decode())


def turn_detector_score_waveform(self: Any, samples: Any) -> float:
    """Apply the Smart-Turn v2 feature extractor's 16 kHz waveform normalization."""
    if self.manifest["variant"] != "smart-turn-v2":
        raise ValueError("Raw waveform scoring is available for Smart-Turn v2")
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 1 or len(values) < 400:
        raise ValueError("Expected at least 400 mono samples at 16 kHz")
    length = min(len(values), self.input_count - 1)
    value = np.zeros(self.input_count, dtype=np.float32)
    clip = values[:length]
    value[:length] = (clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)
    value[-1] = length
    return float(self.forward(value)[0])


def turn_detector_call(self: Any, value: Any) -> float:
    return float(self.forward(value)[0])
