# SPDX-License-Identifier: MIT
"""Qwen3.5 FP32 single-token gated delta update on the current MPS stream."""

from __future__ import annotations

import sys
from functools import cache
from typing import Any

from .._dropin import warn_load_fallback
from ._mps_chip import refusal

TARGET = "mps"
# tf_qwen35_vlm.metal q35_gdn_scan specialized to T=1. The SDK keeps state
# [head,key,value], and MPS sums keys in 16 stripes before a halving tree.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;

inline float reduce_keys(float x) {
    for (ushort d = 8; d; d >>= 1)
        x += simd_shuffle_xor(x, d);
    return x;
}

kernel void q35_update(device const float *q, device const float *k,
                       device const float *v, device const float *decay,
                       device const float *beta, device const float *state,
                       device float *y, device float *next,
                       uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint col = i >> 4, h = col >> 7, lane = i & 15;
    uint row = h * 128 + lane;
    uint addr = 128 * row + (col & 127);
    float s[8];
    float sum = 0;
    for (uint j = 0; j < 8; ++j) {
        s[j] = state[addr + 2048*j] * decay[h];
        sum += s[j] * k[row + 16*j];
    }
    float d = (v[col] - reduce_keys(sum)) * beta[h];
    sum = 0;
    for (uint j = 0; j < 8; ++j) {
        float z = s[j] + d * k[row + 16*j];
        next[addr + 2048*j] = z;
        sum += z * q[row + 16*j];
    }
    float out = reduce_keys(sum);
    if (!lane) y[col] = out;
}
"""


@cache
def _shader() -> Any:
    compile_shader = getattr(sys.modules["torch"].mps, "compile_shader", None)
    if not callable(compile_shader):
        return None
    try:
        return compile_shader(_SOURCE).q35_update
    except (AttributeError, RuntimeError):
        return None


def supported() -> bool:
    reason = refusal("qwen35_vlm", "Qwen3.5 recurrent update")
    if reason:
        warn_load_fallback("qwen35_vlm", reason)
    return reason is None


def unready() -> str:
    return "" if _shader() is not None else "no Metal shader compiler"


def _normalized(x: Any) -> Any:
    return x * ((x * x).sum(dim=-1, keepdim=True) + 1e-6).rsqrt()


def update(q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any) -> tuple[Any, Any]:
    """Write a new state. Preserve MPS rounding for normalization and decay."""
    y = sys.modules["torch"].empty_like(v)
    next_state = state.new_empty(state.shape)
    _shader()(
        _normalized(q) / (128**0.5),
        _normalized(k),
        v,
        g.exp(),
        beta,
        state,
        y,
        next_state,
        threads=16 * 128 * 16,
        group_size=128,
    )
    return y, next_state
