// SPDX-License-Identifier: MIT
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

// The two native backends use the same SegFormer execution plan. The host
// specializes dense projections to the backend GEMM and dispatches the remaining
// operations using the shader below.
enum SuryaOpcode {
    SuryaRows, SuryaColumns, SuryaNorm, SuryaLinear, SuryaEpilogue,
    SuryaAttention, SuryaDepthwise, SuryaResizeJoin, SuryaHeatmap
};

struct SuryaOp {
    int code, count;
    int dst, x, r, weight, bias;
    int rows, channels, inner;
    int width, height, out_width, out_height;
    int window, stride, padding, mode;
    float eps;
};

static constexpr const char kSuryaOps[] = R"SURYA(
struct SuryaOp {
    int code, count;
    int dst, x, r, weight, bias;
    int rows, channels, inner;
    int width, height, out_width, out_height;
    int window, stride, padding, mode;
    float eps;
};

SURYA_FN float surya_gelu(float x) {
    const float a = fabs(x) * 0.7071067811865475f, t = 1.0f / (1.0f + 0.3275911f * a);
    const float v = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return x * 0.5f * (1.0f + copysign(v, x));
}

SURYA_FN void surya_run(SURYA_RW float* arena, SURYA_RO float* weights, SuryaOp p, int i) {
    if (i >= p.count) return;
    SURYA_RO float* x = arena + p.x;
    SURYA_RW float* y = arena + p.dst;
    const int c = p.channels;
    switch (p.code) {
    case 0:
        y[i] = x[(i % c) * p.rows + i / c];
        return;
    case 1: {
        const int area = p.window * p.window, col = i % p.inner, row = i / p.inner;
        const int sy = (row / p.out_width) * p.stride + (col % area) / p.window - p.padding;
        const int sx = (row % p.out_width) * p.stride + col % p.window - p.padding;
        y[i] = (sy >= 0 && sx >= 0 && sy < p.height && sx < p.width)
            ? x[(sy * p.width + sx) * c + col / area] : 0.0f;
        return;
    }
    case 2: {
        const int base = i * c;
        const float shift = x[base];
        float sum = 0.0f, sq = 0.0f;
        for (int d = 0; d < c; ++d) {
            const float v = x[base + d] - shift;
            sum += v;
            sq = fma(v, v, sq);
        }
        const float mean = sum / c, inv = rsqrt(fmax(sq / c - mean * mean, 0.0f) + p.eps);
        for (int d = 0; d < c; ++d) {
            const float norm = fma(x[base + d] - shift, inv, -mean * inv);
            y[base + d] = fma(norm, weights[p.weight + d], weights[p.bias + d]);
        }
        return;
    }
    case 4: {
        float v = x[i] + weights[p.bias + i % c];
        if (p.r >= 0) v += arena[p.r + i];
        y[i] = p.mode ? fmax(v, 0.0f) : v;
        return;
    }
    case 5: {
        // Q and KV projections are standard token-major [S,C] and [K,2C].
        // One online softmax per query/head keeps the score matrix implicit.
        const int head = i % p.mode, row = i / p.mode, d0 = head * p.window, D = p.window;
        SURYA_RO float* q = x + row * c + d0;
        SURYA_RO float* kv = arena + p.r + d0;
        float acc[64];
        for (int d = 0; d < D; ++d) acc[d] = 0.0f;
        float peak = -SURYA_INFINITY, den = 0.0f;
        const float scale = rsqrt(float(D));
        for (int s = 0; s < p.inner; ++s) {
            SURYA_RO float* key = kv + s * c * 2;
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot = fma(q[d], key[d], dot);
            const float score = dot * scale;
            const float next = fmax(peak, score);
            const float decay = exp(peak - next), mass = exp(score - next);
            for (int d = 0; d < D; ++d) acc[d] = fma(acc[d], decay, mass * key[c + d]);
            den = fma(den, decay, mass);
            peak = next;
        }
        for (int d = 0; d < D; ++d) y[row * c + d0 + d] = acc[d] / den;
        return;
    }
    case 6: {
        const int channel = i % c, row = i / c;
        const int cy = row / p.width, cx = row % p.width;
        float dot = weights[p.bias + channel];
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            const int sy = cy + dy, sx = cx + dx;
            if (sy >= 0 && sx >= 0 && sy < p.height && sx < p.width) {
                dot = fma(x[(sy * p.width + sx) * c + channel],
                          weights[p.weight + channel * 9 + (dy + 1) * 3 + dx + 1], dot);
            }
        }
        y[i] = surya_gelu(dot);
        return;
    }
    case 7: {
        const int row = i / c, channel = i % c;
        const float fy = fmax((float(row / p.out_width) + 0.5f) * p.height / p.out_height - 0.5f, 0.0f);
        const float fx = fmax((float(row % p.out_width) + 0.5f) * p.width / p.out_width - 0.5f, 0.0f);
        const int y0 = min(int(fy), p.height - 1), y1 = min(y0 + 1, p.height - 1);
        const int x0 = min(int(fx), p.width - 1), x1 = min(x0 + 1, p.width - 1);
        const float wy = fy - y0, wx = fx - x0;
        const float tl = x[(y0 * p.width + x0) * c + channel];
        const float tr = x[(y0 * p.width + x1) * c + channel];
        const float bl = x[(y1 * p.width + x0) * c + channel];
        const float br = x[(y1 * p.width + x1) * c + channel];
        const float t = fma(wx, tr - tl, tl), b = fma(wx, br - bl, bl);
        y[row * p.inner + p.mode + channel] = fma(wy, b - t, t);
        return;
    }
    case 8:
        y[i] = 1.0f / (1.0f + exp(-x[(i % p.rows) * c + i / p.rows]));
        return;
    }
}
)SURYA";

static_assert(sizeof(SuryaOp) == 76, "SuryaOp must match the ctypes and GPU layouts");

inline bool surya_range(int offset, int64_t count, size_t capacity) {
    return offset >= 0 && count > 0 && (uint64_t)offset + (uint64_t)count <= capacity;
}

inline bool surya_valid(const SuryaOp& p, size_t scratch, size_t weights) {
    for (int d : {p.rows, p.channels, p.inner, p.width, p.height, p.out_width, p.out_height,
                  p.window, p.stride, p.padding, p.mode}) {
        if (d < 0 || d > 16 * 1024 * 1024) return false;
    }
    const int64_t n = p.count, c = p.channels, m = p.rows, k = p.inner;
    auto s = [scratch](int off, int64_t len) { return surya_range(off, len, scratch); };
    auto w = [weights](int off, int64_t len) { return surya_range(off, len, weights); };
    switch (p.code) {
    case SuryaRows:
    case SuryaHeatmap:
        return n == m * c && s(p.x, n) && s(p.dst, n);
    case SuryaColumns:
        return p.window <= 32 && p.stride > 0 && p.stride <= 32 && p.out_width > 0 &&
            p.out_width <= 2048 && p.width <= 2048 && p.height <= 2048 &&
            n > 0 && k > 0 && n % (k * p.out_width) == 0 &&
            k == int64_t(p.window) * p.window * c && s(p.x, int64_t(p.width) * p.height * c) && s(p.dst, n);
    case SuryaNorm:
        return c > 0 && std::isfinite(p.eps) && p.eps > 0 && s(p.x, n * c) && s(p.dst, n * c) &&
            w(p.weight, c) && w(p.bias, c);
    case SuryaLinear:
        return n == m * c && s(p.x, m * k) && s(p.dst, n) && w(p.weight, c * k);
    case SuryaEpilogue:
        return c > 0 && n % c == 0 && s(p.x, n) && s(p.dst, n) && (p.r == -1 || s(p.r, n)) && w(p.bias, c);
    case SuryaAttention:
        return p.window > 0 && p.window <= 64 && c == int64_t(p.mode) * p.window && n == m * p.mode &&
            s(p.x, m * c) && s(p.dst, m * c) && s(p.r, k * c * 2);
    case SuryaDepthwise:
        return p.width > 0 && p.width <= 2048 && p.height > 0 && p.height <= 2048 &&
            n == int64_t(p.width) * p.height * c && s(p.x, n) && s(p.dst, n) &&
            w(p.weight, c * 9) && w(p.bias, c);
    case SuryaResizeJoin:
        return p.width > 0 && p.width <= 2048 && p.height > 0 && p.height <= 2048 &&
            p.out_width > 0 && p.out_width <= 2048 && p.out_height > 0 && p.out_height <= 2048 &&
            n > 0 && p.mode + c <= k && n == int64_t(p.out_width) * p.out_height * c &&
            s(p.x, int64_t(p.width) * p.height * c) && s(p.dst, int64_t(p.out_width) * p.out_height * k);
    default:
        return false;
    }
}
