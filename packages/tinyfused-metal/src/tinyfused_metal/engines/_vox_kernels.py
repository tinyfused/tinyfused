# SPDX-License-Identifier: MIT
"""Stateless FP32 Metal operations for offline VoxCPM2 AudioVAE decoding."""

from __future__ import annotations

import sys
from functools import cache
from typing import Any

# vox_mix_f32, vox_depth_f32 and vox_up_f32 in the SDK's contiguous
# [channel, time] order. Whole utterances start with zero causal history.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void vox_snake(device const float *x, device const float *alpha,
                      device float *y, constant uint &frames,
                      uint i [[thread_position_in_grid]]) {
    float a = alpha[i / frames];
    float s = precise::sin(a * x[i]);
    y[i] = x[i] + (s * s) / (a + 1e-9f);
}

kernel void vox_depth(device const float *x, device const float *w,
                      device const float *bias, device float *y,
                      constant uint &frames, constant uint &dilation,
                      uint i [[thread_position_in_grid]]) {
    uint channel = i / frames;
    uint t = i % frames;
    float sum = bias[channel];
    for (uint tap = 0; tap < 7; ++tap) {
        uint lag = (6 - tap) * dilation;
        if (t >= lag)
            sum = fma(x[i - lag], w[channel * 7 + tap], sum);
    }
    y[i] = sum;
}

kernel void vox_overlap(device const float *z, device const float *bias,
                        device float *y, constant uint &frames,
                        constant uint &stride, constant uint &hop,
                        uint i [[thread_position_in_grid]]) {
    uint t = i % frames;
    uint channel = i / frames;
    uint row = t / stride;
    uint j = row * 2 * hop + channel * 2 * stride + t % stride;
    float prior = row ? z[j - 2 * hop + stride] : 0.0f;
    y[i] = z[j] + prior + bias[channel];
}
"""


@cache
def library() -> Any:
    try:
        return sys.modules["torch"].mps.compile_shader(_SOURCE)
    except (AttributeError, RuntimeError, TypeError):
        return None


def snake(layer: Any, x: Any) -> Any:
    y = x.new_empty(x.shape)
    library().vox_snake(x.contiguous(), layer.alpha, y, x.size(2), threads=y.numel())
    return y


def depth(layer: Any, x: Any) -> Any:
    y = x.new_empty(x.shape)
    library().vox_depth(
        x.contiguous(),
        layer.weight,
        layer.bias,
        y,
        x.size(2),
        layer.dilation[0],
        threads=y.numel(),
    )
    return y


def transpose(layer: Any, x: Any) -> Any:
    # Each input frame contributes to two adjacent hops. Project the live
    # weight-normalized kernel once, then add overlap and trim the final hop.
    stride = layer.stride[0]
    channels = layer.bias.numel()
    frames = x.size(2) * stride
    projected = x[0].T @ layer.weight.flatten(1)
    y = x.new_empty((1, channels, frames))
    library().vox_overlap(
        projected.contiguous(),
        layer.bias,
        y,
        frames,
        stride,
        channels * stride,
        threads=y.numel(),
    )
    return y
