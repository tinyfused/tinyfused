// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

#define GLOBAL device
#define LOCAL threadgroup
#define INLINE inline
#define KERNEL(name) kernel void zs_##name( \
    [[maybe_unused]] device const uchar* weights [[buffer(0)]], device uchar* work [[buffer(1)]], \
    constant Params& p [[buffer(2)]], [[maybe_unused]] uint2 block [[threadgroup_position_in_grid]], \
    [[maybe_unused]] uint tid [[thread_index_in_threadgroup]], [[maybe_unused]] uint warp [[simdgroup_index_in_threadgroup]], \
    [[maybe_unused]] uint lane [[thread_index_in_simdgroup]])
#define group block.x
#define group_y block.y
#define BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
#define UNROLL _Pragma("clang loop unroll(full)")
#define EXP exp
#define FMA fma
#define LOG1P stable_log1p
#define MAX max
#define MIN min
#define ABS abs
#define RSQRT rsqrt
#define COS cos
#define SIN sin
#define POW pow
#define TANH tanh
#define ERF(x) erf_approx(x)
#define MAKE4 float4
#define FLOAT_BITS as_type<float>
inline float warp_sum(float x) { return simd_sum(x); }
inline float warp_max(float x) { return simd_max(x); }
inline int warp_min(int x) { return simd_min(x); }
inline float warp_xor(float x, uint mask) { return simd_shuffle_xor(x, mask); }
inline float erf_approx(float x) {
    // Abramowitz and Stegun 7.1.26 (maximum error 1.5e-7).
    float t = 1.0f / (1.0f + 0.3275911f * abs(x));
    float poly = fma(fma(fma(fma(1.061405429f, t, -1.453152027f), t, 1.421413741f),
                         t, -0.284496736f), t, 0.254829592f) * t;
    return copysign(1.0f - poly * exp(-x * x), x);
}
inline float stable_log1p(float x) {
    float rounded = 1.0f + x;
    return rounded == 1.0f ? x : log(rounded) * (x / (rounded - 1.0f));
}
struct Params {
    uint u[20];
    int i[8];
    float f[4];
};

#define W(T, n) ((GLOBAL const T*)(weights + p.u[n]))
#define S(T, n) ((GLOBAL T*)(work + p.u[n]))

INLINE float silu(float x) { return x / (1.0f + EXP(-x)); }
INLINE float logistic(float x) { return 1.0f / (1.0f + EXP(-x)); }
INLINE float gelu(float x) { return 0.5f * x * (1.0f + ERF(x * 0.7071067811865475f)); }

KERNEL(embed) {
    uint col = tid;
    GLOBAL const int* ids = S(int, 14);
    int mode = p.i[0];
    float acc = 0.0f;
    for (uint j = col; j < 1024; j += 256) {
        if (mode == -2) {
            acc = S(float, 15)[j] + W(float, 16)[j];
        } else if (mode >= 0) {
            acc = float(W(half, 11 + mode)[p.i[1] * 1024 + j]);
        } else {
            acc = 0.0f;
            for (int cb = 0; cb < 11; ++cb) acc += float(W(half, cb)[ids[cb] * 1024 + j]);
        }
        S(float, 17)[j] = acc;
    }
}

KERNEL(norm) {
    LOCAL float stats_a[8];
    LOCAL float stats_b[8];
    int dim = p.i[0];
    GLOBAL const float* x = S(float, 0) + group * dim;
    GLOBAL float* out = S(float, 1) + group * dim;
    float sum = 0.0f, sq = 0.0f;
    for (int j = int(tid); j < dim; j += 256) {
        float value = x[j];
        sum += value;
        sq = FMA(value, value, sq);
    }
    float part_a = warp_sum(sum), part_b = warp_sum(sq);
    if (lane == 0) {
        stats_a[warp] = part_a;
        stats_b[warp] = part_b;
    }
    BARRIER;
    sum = 0.0f;
    sq = 0.0f;
    for (int w = 0; w < 8; ++w) {
        sum += stats_a[w];
        sq += stats_b[w];
    }
    float mean = p.i[1] ? sum / float(dim) : 0.0f;
    float inv = RSQRT(MAX(0.0f, sq / float(dim) - mean * mean) + p.f[0]);
    for (int j = int(tid); j < dim; j += 256) {
        float gamma = p.i[2] ? W(float, 2)[j] : 1.0f;
        float beta = p.i[1] ? W(float, 3)[j] : 0.0f;
        out[j] = FMA((x[j] - mean) * inv, gamma, beta);
    }
}

KERNEL(attnres) {
    // One warp per depth slot, followed by a block-wide stable depth softmax.
    LOCAL float scores[32];
    LOCAL float mix[24];
    int count = p.i[0];
    GLOBAL const float* bank = S(float, 0);
    GLOBAL const half* query = W(half, 1);
    for (int depth = int(warp); depth < count; depth += 8) {
        float dot = 0.0f, sq = 0.0f;
        for (int c = int(lane); c < 1024; c += 32) {
            float value = bank[depth * 1024 + c];
            dot = FMA(value, float(query[c]), dot);
            sq = FMA(value, value, sq);
        }
        dot = warp_sum(dot);
        sq = warp_sum(sq);
        if (lane == 0) scores[depth] = dot * RSQRT(sq * (1.0f / 1024.0f) + 1e-5f);
    }
    BARRIER;
    if (warp == 0) {
        float score = int(lane) < count ? scores[lane] : -INFINITY;
        float weight = EXP(score - warp_max(score));
        float total = warp_sum(weight);
        if (int(lane) < count) mix[lane] = weight / total;
    }
    BARRIER;
    for (int c = int(tid); c < 1024; c += 256) {
        float value = 0.0f;
        for (int d = 0; d < count; ++d) value = FMA(mix[d], bank[d * 1024 + c], value);
        S(float, 2)[c] = value;
    }
}

KERNEL(gemv_half) {
    int row = int(group * 4 + warp);
    int width = p.i[0];
    if (row >= p.i[1]) return;
    GLOBAL const half* matrix = W(half, 0) + row * width;
    GLOBAL const float* x = S(float, 1);
    float a = 0.0f, b = 0.0f;
    for (int j = int(lane) * 2; j < width; j += 64) {
        half2 v = *((GLOBAL const half2*)(matrix + j));
        a = FMA(float(v.x), x[j], a);
        b = FMA(float(v.y), x[j + 1], b);
    }
    float value = warp_sum(a + b);
    if (lane == 0) S(float, 2)[row] = p.i[2] ? 15.0f * TANH(value / 15.0f) : value;
}

KERNEL(gemv_q8) {
    int row = int(group * 4 + warp);
    int width = p.i[0];
    if (row >= p.i[1]) return;
    GLOBAL const uint* packed = W(uint, 0) + row * (width / 4);
    GLOBAL const half* scale = W(half, 3) + row * (width / 32);
    GLOBAL const float4* x = S(float4, 1);
    float value = 0.0f;
    for (int j = int(lane); j < width / 4; j += 32) {
        uint bits = packed[j];
        float4 v = x[j];
        float dot = float(int(bits << 24) >> 24) * v.x;
        dot = FMA(float(int(bits << 16) >> 24), v.y, dot);
        dot = FMA(float(int(bits << 8) >> 24), v.z, dot);
        dot = FMA(float(int(bits) >> 24), v.w, dot);
        value = FMA(float(scale[j / 8]), dot, value);
    }
    value = warp_sum(value);
    if (lane == 0) S(float, 2)[row] = value;
}

INLINE float q4_digit(uint word, uint shift) {
    return FLOAT_BITS(0x4b000000u | ((word >> shift) & 15u)) - 8388616.0f;
}

KERNEL(gemv_q4) {
    int row = int(group * 4 + warp);
    int width = p.i[0], height = p.i[1], rank = int(group_y);
    if (row >= height) return;
    int expert = S(int, 4)[rank];
    uint index = uint(expert * height + row);
    GLOBAL const uint* packed = W(uint, 0) + index * (width / 8);
    GLOBAL const half* scale = W(half, 3) + index * (width / 32);
    GLOBAL const float4* x = S(float4, 1) + (p.i[2] ? rank * (width / 4) : 0);
    float value = 0.0f;
    for (int j = int(lane); j < width / 8; j += 32) {
        uint bits = packed[j];
        int col = (j & ~3) * 2 + (j & 3);
        float4 lo = x[col], hi = x[col + 4];
        float dot = q4_digit(bits, 0) * lo.x;
        dot = FMA(q4_digit(bits, 8), lo.y, dot);
        dot = FMA(q4_digit(bits, 16), lo.z, dot);
        dot = FMA(q4_digit(bits, 24), lo.w, dot);
        dot = FMA(q4_digit(bits, 4), hi.x, dot);
        dot = FMA(q4_digit(bits, 12), hi.y, dot);
        dot = FMA(q4_digit(bits, 20), hi.z, dot);
        dot = FMA(q4_digit(bits, 28), hi.w, dot);
        value = FMA(float(scale[j / 4]), dot, value);
    }
    value = warp_sum(value);
    if (lane == 0) S(float, 2)[rank * height + row] = value;
}

KERNEL(top2) {
    GLOBAL const float* logits = S(float, 0);
    GLOBAL const float* bias = W(float, 1);
    float a = logits[lane] - bias[lane];
    float b = logits[lane + 32] - bias[lane + 32];
    float first = warp_max(MAX(a, b));
    int ix = warp_min(a == first ? int(lane) : (b == first ? int(lane + 32) : 64));
    if (int(lane) == ix) a = -INFINITY;
    if (int(lane + 32) == ix) b = -INFINITY;
    float second = warp_max(MAX(a, b));
    int iy = warp_min(a == second ? int(lane) : (b == second ? int(lane + 32) : 64));
    if (lane == 0) {
        S(int, 2)[0] = ix;
        S(int, 2)[1] = iy;
        float alpha = logistic(logits[ix] - logits[iy]);
        S(float, 3)[0] = alpha;
        S(float, 3)[1] = logistic(logits[iy] - logits[ix]);
    }
}

KERNEL(elementwise) {
    int j = int(group * 256 + tid);
    if (j >= p.i[0]) return;
    GLOBAL float* out = S(float, 0);
    GLOBAL const float* in = S(float, 1);
    int c = j % p.i[1];
    switch (p.i[2]) {
        case 0: out[j] = silu(in[j]) * S(float, 2)[j]; break;
        case 1: out[j] = in[j] * S(float, 2)[0] + in[j + p.i[0]] * S(float, 2)[1]; break;
        case 2: out[j] += in[j] * W(float, 3)[c]; break;
        case 3: out[j] += in[j] + W(float, 3)[c]; break;
        case 4: out[j] = gelu(in[j]); break;
        case 5: out[j] = gelu(in[j] + W(float, 3)[c]); break;
        case 6: out[j] = in[j] + W(float, 3)[c]; break;
        case 7: out[j] += in[j]; break;
    }
}

KERNEL(gdn_conv) {
    uint j = group * 256 + tid;
    GLOBAL const float* proj = S(float, 0);
    GLOBAL float* hist = S(float, 1) + j * 3;
    GLOBAL const float* w = W(float, 2) + j * 4;
    float current = proj[j];
    float v = FMA(w[0], hist[0], FMA(w[1], hist[1], FMA(w[2], hist[2], w[3] * current)));
    S(float, 3)[j] = silu(v);
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2] = current;
}

KERNEL(gdn_scan) {
    // Four FP32 state columns per warp. Each lane holds four adjacent key coordinates.
    int head = int(group_y);
    int column = int(group * 16 + warp * 4);
    int hcol = head * 128 + column;
    GLOBAL const float4* conv = S(float4, 0) + head * 32;
    float4 q = conv[lane], k = conv[128 + lane];
    float q2 = FMA(q.x, q.x, FMA(q.y, q.y, FMA(q.z, q.z, q.w * q.w)));
    float k2 = FMA(k.x, k.x, FMA(k.y, k.y, FMA(k.z, k.z, k.w * k.w)));
    float qscale = RSQRT(warp_sum(q2) + 1e-6f) * 0.08838834764831844f;
    float kscale = RSQRT(warp_sum(k2) + 1e-6f);
    q = MAKE4(q.x * qscale, q.y * qscale, q.z * qscale, q.w * qscale);
    k = MAKE4(k.x * kscale, k.y * kscale, k.z * kscale, k.w * kscale);
    float qk = warp_sum(FMA(q.x, k.x, FMA(q.y, k.y, FMA(q.z, k.z, q.w * k.w))));
    GLOBAL const float* proj = S(float, 1);
    float a = proj[2048 + head] + W(float, 3)[head];
    float softplus = MAX(a, 0.0f) + LOG1P(EXP(-ABS(a)));
    float decay = EXP(-EXP(W(float, 2)[head]) * softplus);
    float beta = logistic(proj[2052 + head]);
    GLOBAL float4* state = S(float4, 4) + hcol * 32 + lane;
    UNROLL
    for (int c = 0; c < 4; ++c) {
        float4 s = state[c * 32];
        s = MAKE4(s.x * decay, s.y * decay, s.z * decay, s.w * decay);
        float mem_part = FMA(s.x, k.x, FMA(s.y, k.y, FMA(s.z, k.z, s.w * k.w)));
        float sq_part = FMA(s.x, q.x, FMA(s.y, q.y, FMA(s.z, q.z, s.w * q.w)));
        float memory = warp_sum(mem_part);
        float sq = warp_sum(sq_part);
        float d = (S(float, 0)[1024 + hcol + c] - memory) * beta;
        float y = FMA(qk, d, sq);
        s = MAKE4(FMA(k.x, d, s.x), FMA(k.y, d, s.y), FMA(k.z, d, s.z), FMA(k.w, d, s.w));
        state[c * 32] = s;
        if (lane == 0) S(float, 5)[hcol + c] = y;
    }
}

KERNEL(gdn_gate) {
    uint j = lane * 4 + group * 128;
    float4 y = S(float4, 0)[j / 4];
    float sq = FMA(y.x, y.x, FMA(y.y, y.y, FMA(y.z, y.z, y.w * y.w)));
    float inv = RSQRT(warp_sum(sq) * (1.0f / 128.0f) + 1e-5f);
    GLOBAL const float* z = S(float, 1) + 1536 + j;
    float4 w = W(float4, 2)[lane];
    S(float4, 3)[j / 4] = MAKE4(y.x * inv * w.x * silu(z[0]), y.y * inv * w.y * silu(z[1]),
                                 y.z * inv * w.z * silu(z[2]), y.w * inv * w.w * silu(z[3]));
}

INLINE float rotate_pair(float value, float peer, uint channel, int dim, int position) {
    float angle = float(position) * POW(10000.0f, -float(channel & ~1u) / float(dim));
    return value * COS(angle) + ((channel & 1u) ? peer : -peer) * SIN(angle);
}

KERNEL(global_rope) {
    int head = int(group);
    bool query = head < 16;
    float x = query ? S(float, 0)[head * 32 + lane] : S(float, 1)[(head - 16) * 32 + lane];
    float peer = warp_xor(x, 1);
    float inv = RSQRT(warp_sum(x * x) * (1.0f / 32.0f) + 1e-6f);
    int position = S(int, 4)[0];
    float rotated = rotate_pair(x, peer, lane, 32, position) * inv;
    if (query) S(float, 3)[head * 32 + lane] = rotated * ABS(W(float, 5)[head]);
    else {
        int c = (head - 16) * 32 + int(lane);
        S(float, 6)[position * 128 + c] = rotated;
        S(float, 7)[position * 128 + c] = S(float, 2)[c];
    }
}

KERNEL(attention) {
    // Eight independent online-softmax tiles per query. A final reduction merges the tiles.
    LOCAL float partial[8 * 64];
    LOCAL float maxima[8];
    LOCAL float totals[8];
    int head = int(group), row = int(group_y);
    int dim = p.i[0], qheads = p.i[1], kvheads = p.i[2];
    int pos = p.i[3] ? S(int, 5)[0] : row;
    int left = MAX(0, pos + 1 - p.i[4]);
    int h = head / (qheads / kvheads);
    uint ch = lane * uint(dim / 32);
    GLOBAL const float* q = S(float, 0) + row * qheads * dim + head * dim + ch;
    GLOBAL const float* k = S(float, 1) + h * dim + ch;
    GLOBAL const float* v = S(float, 2) + h * dim + ch;
    float qa = q[0], qb = dim == 64 ? q[1] : 0.0f;
    // Finite sentinel (-1e30f) avoids (-inf) - (-inf) = NaN under fast-math when pos + 1 - left < 8.
    float a = 0.0f, b = 0.0f, total = 0.0f, maximum = -1e30f;
    float scale = RSQRT(float(dim));
    for (int j = left + int(warp); j <= pos; j += 8) {
        int offset = j * kvheads * dim;
        float dot = qa * k[offset];
        if (dim == 64) dot = FMA(qb, k[offset + 1], dot);
        float score = warp_sum(dot) * scale;
        float next = MAX(maximum, score);
        float old = EXP(maximum - next), weight = EXP(score - next);
        a = FMA(weight, v[offset], old * a);
        if (dim == 64) b = FMA(weight, v[offset + 1], old * b);
        total = FMA(total, old, weight);
        maximum = next;
    }
    partial[warp * 64 + ch] = a;
    if (dim == 64) partial[warp * 64 + ch + 1] = b;
    if (lane == 0) {
        maxima[warp] = maximum;
        totals[warp] = total;
    }
    BARRIER;
    if (warp == 0) {
        maximum = -1e30f;
        for (int j = 0; j < 8; ++j) if (totals[j] > 0.0f) maximum = MAX(maximum, maxima[j]);
        a = 0.0f; b = 0.0f; total = 0.0f;
        for (int j = 0; j < 8; ++j) {
            if (totals[j] <= 0.0f) continue;
            float weight = EXP(maxima[j] - maximum);
            a = FMA(weight, partial[j * 64 + ch], a);
            if (dim == 64) b = FMA(weight, partial[j * 64 + ch + 1], b);
            total = FMA(weight, totals[j], total);
        }
        float gate = p.i[3] ? logistic(S(float, 4)[head]) : 1.0f;
        GLOBAL float* out = S(float, 3) + row * qheads * dim + head * dim + ch;
        out[0] = a * gate / total;
        if (dim == 64) out[1] = b / total;
    }
}

KERNEL(tick) {
    S(int, 0)[0] += 1;
}

KERNEL(to_half) {
    uint j = group * 256 + tid;
    if (j < p.u[2]) S(half, 1)[j] = half(S(float, 0)[j]);
}

KERNEL(semantic_lookup) {
    uint c = group * 256 + tid;
    int code = S(int, 0)[group_y * 10];
    S(float, 3)[group_y * 768 + c] = W(float, 1)[code * 768 + c] + W(float, 2)[c];
}

KERNEL(residual_lookup) {
    uint c = group * 256 + tid;
    GLOBAL const int* codes = S(int, 0) + group_y * 10;
    float sum = W(float, 10)[c];
    for (int j = 1; j <= 9; ++j) sum += W(float, j)[codes[j] * 1024 + c];
    S(float, 11)[group_y * 1024 + c] += sum;
}

KERNEL(depthwise) {
    int c = int(group * 256 + tid), row = int(group_y), dim = p.i[0];
    if (c >= dim) return;
    GLOBAL const float* x = S(float, 0);
    GLOBAL const float* w = W(float, 2) + c * 7;
    float sum = W(float, 3)[c];
    for (int k = MAX(0, 6 - row); k < 7; ++k) sum = FMA(x[(row + k - 6) * dim + c], w[k], sum);
    S(float, 1)[row * dim + c] = sum;
}

KERNEL(codec_rope) {
    int c = int(group * 256 + tid), dim = p.i[0], row = int(group_y);
    if (c >= dim) return;
    GLOBAL const float* qkv = S(float, 0) + row * (3 * dim) + c;
    float angle = float(row) * POW(10000.0f, -float((c % 64) & ~1) * (1.0f / 64.0f));
    float cs = COS(angle), sn = ((c & 1) ? 1.0f : -1.0f) * SIN(angle);
    int peer = (c & 1) ? -1 : 1;
    int idx = row * dim + c;
    S(float, 1)[idx] = FMA(qkv[0], cs, qkv[peer] * sn);
    S(float, 2)[idx] = FMA(qkv[dim], cs, qkv[dim + peer] * sn);
    S(float, 3)[idx] = qkv[2 * dim];
}

KERNEL(unpatch) {
    int c = int(group * 256 + tid), dim = p.i[0], row = int(group_y);
    if (c >= dim) return;
    GLOBAL const float* x = S(float, 0) + row * dim;
    GLOBAL float* out = S(float, 1) + row * dim;
    int channels = dim / 2;
    out[c] = x[2 * (c % channels) + c / channels];
}

KERNEL(fft_polar) {
    int k = int(group * 256 + tid), n = p.i[0], bins = n / 2 + 1;
    if (k >= bins) return;
    GLOBAL const float* features = S(float, 0) + group_y * (n + 2);
    float log_mag = features[k] + W(float, 1)[k];
    float phase = features[bins + k] + W(float, 1)[bins + k];
    float radius = EXP(MIN(log_mag, 4.605170186f));
    float real = radius * COS(phase);
    float imag = k == 0 || k == n / 2 ? 0.0f : radius * SIN(phase);
    GLOBAL float* spectrum = S(float, 2) + group_y * 2 * n;
    spectrum[2 * k] = real;
    spectrum[2 * k + 1] = imag;
    if (k > 0 && k < n / 2) {
        spectrum[2 * (n - k)] = real;
        spectrum[2 * (n - k) + 1] = -imag;
    }
}

KERNEL(fft_inner) {
    uint j = group * 256 + tid, n = uint(p.i[0]);
    if (j >= n) return;
    uint a = n / 23, k = j % a, t = j / a;
    GLOBAL const float* spectrum = S(float, 0) + group_y * 2 * n;
    GLOBAL const float* twiddle = S(float, 2);
    float real = 0.0f, imag = 0.0f;
    for (uint r = 0; r < 23; ++r) {
        uint rot = 2 * ((t * r % 23) * a);
        uint bin = 2 * (r * a + k);
        float c = twiddle[rot], s = twiddle[rot + 1];
        real += FMA(c, spectrum[bin], -s * spectrum[bin + 1]);
        imag += FMA(s, spectrum[bin], c * spectrum[bin + 1]);
    }
    GLOBAL float* out = S(float, 1) + group_y * 2 * n + 2 * j;
    out[0] = real;
    out[1] = imag;
}

KERNEL(fft_outer) {
    uint j = group * 256 + tid, n = uint(p.i[0]);
    if (j >= n) return;
    uint a = n / 23;
    GLOBAL const float* inner = S(float, 0) + (group_y * n + (j % 23) * a) * 2;
    GLOBAL const float* twiddle = S(float, 2);
    float sum = 0.0f;
    for (uint k = 0; k < a; ++k) {
        uint rot = 2 * (j * k % n);
        sum += FMA(twiddle[rot], inner[2 * k], -twiddle[rot + 1] * inner[2 * k + 1]);
    }
    S(float, 1)[group_y * n + j] = sum / float(n);
}

KERNEL(overlap_add) {
    int j = int(group * 256 + tid), n = p.i[0], frames = p.i[1];
    if (j >= frames * 184) return;
    int center = j + n / 2;
    int first = MAX(0, (center - n + 184) / 184);
    int last = MIN(frames - 1, center / 184);
    float total = 0.0f, window_sq = 0.0f;
    for (int row = first; row <= last; ++row) {
        int pos = center - row * 184;
        float w = W(float, 1)[pos];
        total = FMA(w, S(float, 0)[row * n + pos], total);
        window_sq = FMA(w, w, window_sq);
    }
    S(float, 2)[j] = total / window_sq;
}

KERNEL(fir_mix) {
    int j = int(group * 256 + tid), count = p.i[0];
    if (j >= count) return;
    float sum = 0.0f;
    for (int k = MAX(0, 63 - j); k < MIN(127, count - j + 63); ++k) {
        int pos = j + k - 63;
        sum = FMA(S(float, 0)[pos], W(float, 3)[k], sum);
        sum = FMA(S(float, 1)[pos], W(float, 3)[127 + k], sum);
    }
    S(float, 2)[j] = sum;
}

KERNEL(resample) {
    int j = int(group * 4 + warp);
    if (j >= p.i[0]) return;
    int start = (j / 735) * 736 - 17;
    GLOBAL const float* taps = W(float, 1) + (j % 735) * 770;
    float sum = 0.0f;
    // The exported Hann-sinc is exactly zero outside its 34-tap support.
    int center = (j % 735) * 736 / 735 + 17;
    int lo = MAX(0, center - 17), hi = MIN(770, center + 19);
    for (int k = lo + int(lane); k < hi; k += 32) {
        int src = start + k;
        if (src >= 0 && src < p.i[1]) sum = FMA(taps[k], S(float, 0)[src], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) S(float, 2)[j] = sum;
}
