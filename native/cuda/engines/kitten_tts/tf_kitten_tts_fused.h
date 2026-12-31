// SPDX-License-Identifier: MIT
#pragma once

namespace tfkitten {

// The fused layers of the shared program for CUDA. No product goes through cuBLASLt here: it prepares each
// new shape, and in speech nearly every sentence has a new length.
inline constexpr char fused_kernels[] = R"kitten(
constexpr int stats_rows = 512;

KT_INLINE float4 kt_all(float x) { return make_float4(x, x, x, x); }
KT_INLINE float4 kt_add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
KT_INLINE float4 kt_fma(float4 a, float4 b, float4 c) {
    return make_float4(fma(a.x, b.x, c.x), fma(a.y, b.y, c.y), fma(a.z, b.z, c.z), fma(a.w, b.w, c.w));
}

// The sum over all 128 threads of the group.
KT_INLINE float4 kt_sum_group(float4 x, float4* warps) {
    x = make_float4(kt_sum(x.x), kt_sum(x.y), kt_sum(x.z), kt_sum(x.w));
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = x;
    KT_SYNC();
    x = kt_add(kt_add(warps[0], warps[1]), kt_add(warps[2], warps[3]));
    KT_SYNC();
    return x;
}

// One group reduces 512 rows of four channels to a mean and a sum of squared deviations from it. The second
// scan also corrects the mean.
KT_KERNEL void kitten_stats(KT_BUFFERS) {
    KT_IDS
    KT_LOCAL float4 warps[4];
    const int quads = p.cols / 4, first = int(group) / quads * stats_rows;
    const int count = min(stats_rows, p.rows - first);
    const float4* x = reinterpret_cast<const float4*>(a) + first * quads + int(group) % quads;
    const float4 share = kt_all(1.f / float(count)), negative = kt_all(-1.f / float(count));
    float4 sum = kt_all(0.f), square = kt_all(0.f);
    for (int row = int(lane); row < count; row += 128) sum = kt_add(x[row * quads], sum);
    sum = kt_sum_group(sum, warps);
    const float4 mean = kt_fma(sum, share, kt_all(0.f)), minus = kt_fma(sum, negative, kt_all(0.f));
    sum = kt_all(0.f);
    for (int row = int(lane); row < count; row += 128) {
        const float4 delta = kt_add(x[row * quads], minus);
        sum = kt_add(delta, sum);
        square = kt_fma(delta, delta, square);
    }
    sum = kt_sum_group(sum, warps);
    square = kt_sum_group(square, warps);
    if (lane != 0) return;
    float4* result = reinterpret_cast<float4*>(out) + 2 * group;
    result[0] = kt_fma(sum, share, mean);
    square = kt_fma(sum, kt_fma(sum, negative, kt_all(0.f)), square);
    result[1] = make_float4(fmax(square.x, 0.f), fmax(square.y, 0.f), fmax(square.z, 0.f), fmax(square.w, 0.f));
}

// Merge the blocks and apply the style: (mean, gain / deviation, bias, gain) per channel.
KT_KERNEL void kitten_style(KT_BUFFERS) {
    KT_IDS
    const int col = int(gid);
    if (col >= p.cols) return;
    const int blocks = (p.rows + stats_rows - 1) / stats_rows;
    const float* stats = a + col / 4 * 8 + col % 4;
    const float origin = stats[0];
    float mean = 0.f, square = 0.f;
    for (int i = 0; i < blocks; ++i)
        mean = fma(stats[i * 2 * p.cols] - origin, float(min(stats_rows, p.rows - i * stats_rows)), mean);
    mean = origin + kt_divide(mean, float(p.rows));
    for (int i = 0; i < blocks; ++i) {
        const float delta = stats[i * 2 * p.cols] - mean;
        square += fma(delta * delta, float(min(stats_rows, p.rows - i * stats_rows)), stats[i * 2 * p.cols + 4]);
    }
    float gain = 1.f + d[col], offset = d[p.cols + col];
    for (int i = 0; i < 128; ++i) {
        gain = fma(c[col * 128 + i], b[i], gain);
        offset = fma(c[(p.cols + col) * 128 + i], b[i], offset);
    }
    const float deviation = __fsqrt_rn(kt_divide(square, float(p.rows)) + 1e-5f);
    reinterpret_cast<float4*>(out)[col] = make_float4(mean, kt_divide(gain, deviation), offset, gain);
}

// With p.b rows of zeros on each side. The normalization may have a gain and a bias of its own (p.c) before
// the style. Inputs: x, style, snake, gain, bias.
KT_KERNEL void kitten_activate(KT_BUFFERS) {
    KT_IDS
    const float4* style = reinterpret_cast<const float4*>(b);
    float result[4] = {0.f, 0.f, 0.f, 0.f};
    const int row = int(gid) / (p.cols / 4) - p.b, first = int(gid) % (p.cols / 4) * 4;
    if (row >= p.rows + p.b + 31) return;
    if (row >= 0 && row < p.rows) {
        const float4 x = reinterpret_cast<const float4*>(a)[(row * p.cols + first) / 4];
        const float values[4] = {x.x, x.y, x.z, x.w};
        for (int i = 0; i < 4; ++i) {
            const int col = first + i;
            const float4 s = style[col];
            const float scaled = (values[i] - s.x) * s.y;
            const float y = p.c ? fma(scaled, d[col], fma(s.w, e[col], s.z)) : scaled + s.z;
            const float sine = p.a ? kt_sin(c[col] * y) : 0.f;
            result[i] = p.a ? y + kt_divide(sine * sine, c[col]) : y >= 0.f ? y : 0.2f * y;
        }
    }
    reinterpret_cast<float4*>(out)[gid] = make_float4(result[0], result[1], result[2], result[3]);
}

// Each thread computes two rows of 16 outputs. That reuses every value it loads, because loading takes longer than
// the arithmetic. The threads of a warp read the same weights, and the warps of a group share up to 64 outputs. The
// program asks for more groups than that, and the rest return at once. Inputs: x, weight, bias, residual.
KT_KERNEL void kitten_conv(KT_BUFFERS) {
    KT_IDS
    const int warps = p.a <= 16 ? 1 : p.a <= 32 ? 2 : 4, tiles = (p.a + warps * 16 - 1) / (warps * 16);
    const int row = int(group) / tiles * (256 / warps) + int(lane / 32) / warps * 64 + int(lane % 32) * 2;
    const int first = (int(group) % tiles * warps + int(lane / 32) % warps) * 16;
    const int rows = min(2, p.rows - row), count = min(16, p.a - first);
    if (rows <= 0 || count <= 0) return;
    const int inner = p.b * p.cols, whole = p.cols % 4 ? 0 : p.cols;
    const float *x[2], *w[16];
    float y[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        x[r] = a + (row + min(r, rows - 1)) * p.cols;
        #pragma unroll
        for (int i = 0; i < 16; ++i) y[r][i] = 0.f;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = b + (first + min(i, count - 1)) * inner;
    for (int tap = 0; tap < p.b; ++tap) {
        const int from = tap * p.c * p.cols, at = tap * p.cols;
        for (int k = 0; k < whole; k += 4) {
            float4 u[2];
            #pragma unroll
            for (int r = 0; r < 2; ++r) u[r] = *reinterpret_cast<const float4*>(x[r] + from + k);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 v = *reinterpret_cast<const float4*>(w[i] + at + k);
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                    y[r][i] = fma(u[r].w, v.w, fma(u[r].z, v.z, fma(u[r].y, v.y, fma(u[r].x, v.x, y[r][i]))));
            }
        }
        for (int k = whole; k < p.cols; ++k) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) y[r][i] = fma(x[r][from + k], w[i][at + k], y[r][i]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (r >= rows || i >= count) continue;
            const int to = (row + r) * p.a + first + i;
            float z = y[r][i];
            if (p.e & 1) z += c[first + i];
            if (p.e & 2) z *= 0.5f * (1.f + kt_tanh(0.7978845608028654f * fma(0.044715f * z, z * z, z)));
            out[to] = p.d ? kt_divide(z + d[to], p.scale) : z;
        }
    }
}

// The same product, one output per thread, for a few outputs.
KT_KERNEL void kitten_dot(KT_BUFFERS) {
    KT_IDS
    const int row = int(gid) / p.a, col = int(gid) % p.a;
    if (row >= p.rows) return;
    float y = 0.f;
    for (int k = 0; k < p.cols; ++k) y = fma(a[row * p.cols + k], b[col * p.cols + k], y);
    out[gid] = y + (p.e & 1 ? c[col] : 0.f);
}
)kitten";

} // namespace tfkitten
