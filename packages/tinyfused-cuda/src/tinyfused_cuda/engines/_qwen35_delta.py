# SPDX-License-Identifier: MIT
"""Qwen3.5 FP32 single-token gated delta update on the current CUDA stream."""

from __future__ import annotations

import sys
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from threading import Lock
from typing import Any

TARGET = "cuda"


@cache
def _kernel() -> Any:
    triton = import_module("triton")
    tl = import_module("triton.language")

    # tf_qwen35_vlm_cuda.cuh q35_gdn_scan at T=1, with q35_gdn_step's key and
    # query normalization. The SDK keeps the state [head, key, value], so one
    # program owns 32 value columns of a head and all 128 of its keys.
    def qwen35_delta(q, k, v, g, beta, state, out, next_state):
        # type: (Any, Any, Any, Any, Any, Any, Any, Any) -> None
        head = tl.program_id(0) // 4
        column = head * 128 + tl.program_id(0) % 4 * 32 + tl.arange(0, 32)
        row = head * 128 + tl.arange(0, 128)
        cell = row[:, None] * 128 + column[None, :] % 128
        key, query = tl.load(k + row), tl.load(q + row)
        key = (key * tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6))[:, None]
        query = query * tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6)
        query = (query / 128**0.5)[:, None]
        memory = tl.load(state + cell) * tl.exp(tl.load(g + head))
        error = tl.load(v + column) - tl.sum(memory * key, axis=0)
        memory += key * (error * tl.load(beta + head))[None, :]
        tl.store(next_state + cell, memory)
        tl.store(out + column, tl.sum(memory * query, axis=0))

    return triton.jit(qwen35_delta)


def supported() -> bool:
    try:
        return find_spec("triton") is not None
    except ValueError:  # a module set to None in sys.modules has no spec
        return False


@cache
def _warmed() -> str:
    """Compile and launch once on zeros. Return the failure, or an empty string.

    Triton compiles the kernel and, with a C compiler, its launcher at the first
    launch. A failure there must leave the caller's request to the original.
    """
    torch = sys.modules["torch"]
    try:
        vectors = torch.zeros(1, 1, 16, 128, device=TARGET)
        heads = torch.zeros(1, 1, 16, device=TARGET)
        state = torch.zeros(1, 16, 128, 128, device=TARGET)
        update(vectors, vectors, vectors, heads, heads, state)
    except Exception as exc:  # noqa: BLE001 - builds fail in many ways
        detail = next(iter(str(exc).splitlines()), "")
        return f"Triton cannot run the kernel: {type(exc).__name__}: {detail}"
    return ""


_first_launch = Lock()


def unready() -> str:
    """Why the kernel cannot run in this process, or an empty string."""
    with _first_launch:  # a cache alone would let two threads compile at once
        return _warmed()


def update(q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any) -> tuple[Any, Any]:
    """Write a new state with PyTorch's separate multiply and add roundings."""
    y = sys.modules["torch"].empty_like(v)  # the SDK's output keeps v's strides
    next_state = state.new_empty(state.shape)
    _kernel()[(16 * 4,)](q, k, v, g, beta, state, y, next_state, enable_fp_fusion=False)
    return y, next_state
