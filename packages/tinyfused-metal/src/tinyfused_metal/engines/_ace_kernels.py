# SPDX-License-Identifier: MIT
"""FP32 Metal kernels for the ACE-Step 1.5 Oobleck decoder on MLX arrays."""

from __future__ import annotations

from functools import cache
from typing import Any

_SNAKE = """
    uint c = thread_position_in_grid.x;
    size_t i = size_t(thread_position_in_grid.y) * scale_shape[0] + c;
    float s = precise::sin(alpha[c] * x[i]);
    y[i] = fma(scale[c], s * s, x[i]);
"""

# Eight-row SIMD-group products over 32 output frames and 64 output channels.
# A convolution is the sum of one product per tap. The final accumulators get
# the bias and either the next Snake activation or the residual input.
_CONV = """
    const uint ROWS = 32, COLS = 64, DEPTH = 16;
    const uint frames = x_shape[0], Ci = x_shape[1], Co = bias_shape[0];
    const uint row0 = threadgroup_position_in_grid.y * ROWS;
    const uint col0 = threadgroup_position_in_grid.x * COLS;
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float A[ROWS][DEPTH + 4];
    threadgroup float B[COLS][DEPTH + 4];
    const uint sg_row = (sg >> 1) * 16, sg_col = (sg & 1) * 32;
    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint ar = tid >> 2, ac = (tid & 3) * 4;
    const uint br = tid >> 1, bc = (tid & 1) * 8;
    for (uint tap = 0; tap < TAPS; ++tap) {
        const int t = int(row0 + ar) + (int(tap) - TAPS / 2) * DILATION;
        const bool inside = t >= 0 && t < int(frames);
        const device float* xs = x + (inside ? size_t(t) * Ci : 0);
        const device float* ws = w + (size_t(col0 + br) * TAPS + tap) * Ci;
        for (uint k0 = 0; k0 < Ci; k0 += DEPTH) {
            *(threadgroup float4*)(&A[ar][ac]) =
                inside ? *(const device float4*)(xs + k0 + ac) : float4(0.0f);
            *(threadgroup float4*)(&B[br][bc]) = *(const device float4*)(ws + k0 + bc);
            *(threadgroup float4*)(&B[br][bc + 4]) = *(const device float4*)(ws + k0 + bc + 4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < DEPTH; k += 8) {
                simdgroup_float8x8 a0, a1, b;
                simdgroup_load(a0, &A[sg_row][k], DEPTH + 4);
                simdgroup_load(a1, &A[sg_row + 8][k], DEPTH + 4);
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(b, &B[sg_col + j * 8][k], DEPTH + 4, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup float* out = (threadgroup float*)B + sg * 256;
    const uint lane = tid & 31, er = lane >> 2, ec = (lane & 3) * 8;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], out + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint t = row0 + sg_row + i * 8 + er;
        if (t < frames) {
            for (uint c = ec; c < ec + 8; ++c) {
                const uint col = col0 + sg_col + c;
                const size_t at = size_t(t) * Co + col;
                float v = out[er * 32 + c] + bias[col];
                EPILOGUE
                y[at] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
_EPILOGUES = {
    "ace_conv": ((), ""),
    "ace_conv_snake": (
        ("alpha", "scale"),
        "float s = precise::sin(alpha[col] * v); v = fma(scale[col], s * s, v);",
    ),
    "ace_conv_residual": (("residual",), "v += residual[at];"),
}

# Each input frame reaches two adjacent hops of a transposed convolution whose
# kernel is twice its stride. ``z`` holds [frames, channels * 2 * stride].
_OVERLAP = """
    uint c = thread_position_in_grid.x, t = thread_position_in_grid.y;
    uint channels = bias_shape[0], width = z_shape[1], frames = z_shape[0];
    uint padded = t + PAD, row = padded / STRIDE, tap = padded % STRIDE;
    size_t at = size_t(row) * width + c * 2 * STRIDE + tap;
    float v = bias[c];
    if (row < frames) v += z[at];
    if (row > 0) v += z[at - width + STRIDE];
    y[size_t(t) * channels + c] = v;
"""

_STEREO = """
    int t = int(threadgroup_position_in_grid.x), frames = int(x_shape[0]);
    uint c = thread_index_in_threadgroup * 4;
    float2 sum = 0.0f;
    for (int tap = 0; tap < 7; ++tap) {
        int at = t + tap - 3;
        if (at < 0 || at >= frames) continue;
        float4 v = *(const device float4*)(x + size_t(at) * 128 + c);
        sum.x += dot(v, *(const device float4*)(w + tap * 128 + c));
        sum.y += dot(v, *(const device float4*)(w + (7 + tap) * 128 + c));
    }
    sum = simd_sum(sum);
    if (thread_index_in_threadgroup == 0) {
        y[2 * t] = sum.x;
        y[2 * t + 1] = sum.y;
    }
"""


@cache
def _kernel(name: str) -> Any:
    import mlx.core as mx

    simple = {
        "ace_snake": (("x", "alpha", "scale"), _SNAKE),
        "ace_overlap": (("z", "bias"), _OVERLAP),
        "ace_stereo": (("x", "w"), _STEREO),
    }
    if name in simple:
        inputs, source = simple[name]
    else:
        extra, epilogue = _EPILOGUES[name]
        inputs = ("x", "w", "bias", *extra)
        source = _CONV.replace("EPILOGUE", epilogue)
    return mx.fast.metal_kernel(
        name=name, input_names=list(inputs), output_names=["y"], source=source
    )


def _run(
    name: str,
    inputs: tuple[Any, ...],
    shape: tuple[int, int],
    grid: tuple[int, int, int],
    group: tuple[int, int, int],
    **constants: int,
) -> Any:
    (y,) = _kernel(name)(
        inputs=list(inputs),
        template=list(constants.items()),
        grid=grid,
        threadgroup=group,
        output_shapes=[shape],
        output_dtypes=[inputs[0].dtype],
    )
    return y


def _activation(layer: Any) -> tuple[Any, Any]:
    import mlx.core as mx

    return mx.exp(layer.alpha), mx.reciprocal(mx.exp(layer.beta) + 1e-9)


def _snake(layer: Any, x: Any) -> Any:
    frames, channels = x.shape
    return _run(
        "ace_snake",
        (x, *_activation(layer)),
        x.shape,
        (channels, frames, 1),
        (32, 4, 1),
    )


def _conv(name: str, layer: Any, x: Any, *extra: Any) -> Any:
    channels, taps, _ = layer.weight.shape
    frames = x.shape[0]
    return _run(
        name,
        (x, layer.weight, layer.bias, *extra),
        (frames, channels),
        (2 * channels, -(-frames // 32), 1),
        (128, 1, 1),
        TAPS=taps,
        DILATION=layer.dilation,
    )


def _upsample(layer: Any, x: Any) -> Any:
    channels, taps, inputs = layer.weight.shape
    frames = x.shape[0] * layer.stride
    projected = x @ layer.weight.reshape(channels * taps, inputs).T
    return _run(
        "ace_overlap",
        (projected, layer.bias),
        (frames, channels),
        (channels, frames, 1),
        (32, 4, 1),
        STRIDE=layer.stride,
        PAD=layer.padding,
    )


def decode(decoder: Any, latents: Any) -> Any:
    """Decode one window of latents [1, frames, 64] to stereo audio."""
    import mlx.core as mx

    x = _conv("ace_conv", decoder.conv1, latents[0])
    for block in decoder.block:
        x = _upsample(block.conv_t1, _snake(block.snake1, x))
        for unit in (block.res_unit1, block.res_unit2, block.res_unit3):
            h = _snake(unit.snake1, x)
            h = _conv("ace_conv_snake", unit.conv1, h, *_activation(unit.snake2))
            x = _conv("ace_conv_residual", unit.conv2, h, x)
    x = _snake(decoder.snake1, x)
    frames = x.shape[0]
    audio = _run(
        "ace_stereo",
        (x, decoder.conv2.weight),
        (frames, 2),
        (32 * frames, 1, 1),
        (32, 1, 1),
    )
    audio = audio[None]
    # Errors have to surface here, inside the accelerated call.
    mx.eval(audio)
    return audio
