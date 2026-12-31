# SPDX-License-Identifier: MIT
"""FP32 VGGT rotary embedding on the current MPS stream."""

import sys
from functools import cache
from typing import Any

_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void vggt_rotate(device const float4 *x, device const float4 *c,
                        device const float4 *s, device float4 *out,
                        constant uint &width, uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint t = (i / (16 * width)) * width + i % width;
    float4 other = x[i ^ 4];
    if ((i & 4) == 0) other = -other;
    float4 a = x[i] * c[t], b = other * s[t];
    out[i] = a + b;
}
"""


@cache
def _kernel() -> Any:
    return sys.modules["torch"].mps.compile_shader(_SOURCE).vggt_rotate


def rotate(tokens: Any, cos: Any, sin: Any) -> Any:
    """Rotate two 32-channel axes using one pair of tables shared by all heads."""
    x = tokens.contiguous()
    out = x.new_empty(x.shape)
    _kernel()(x, cos, sin, out, x.shape[2] * 16, threads=x.numel() // 4, group_size=256)
    return out
