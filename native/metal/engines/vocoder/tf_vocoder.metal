// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal Neural Vocoder Kernels (tf_vocoder.metal)
// Covers Package 10: Vocos (ConvNeXt-1D + GPU ISTFT) & BigVGAN (ConvTranspose1d + SnakeBeta MRF)

#include <metal_stdlib>
using namespace metal;

struct VocConv1dParams {
    int B, T_in, T_out, C_in, C_out, K, stride, pad, dil, groups, has_bias;
};
struct VocConvT1dParams {
    int B, T_in, T_out, C_in, C_out, K, stride, pad;
};
struct VocSnakeParams {
    int M, C, log_scale, has_beta;
};
struct VocAxpbyParams {
    float wd, ws;
    int n;
};
kernel void voc_conv1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocConv1dParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int co = int(gid.x), bt = int(gid.y);
    if (co >= p.C_out || bt >= p.B * p.T_out) return;
    int bn = bt / p.T_out, t = bt - bn * p.T_out;
    int cin_g = p.C_in / p.groups;
    int g = co / (p.C_out / p.groups);
    int c0 = g * cin_g;
    float acc = p.has_bias ? b[co] : 0.0f;
    device const float* wr = w + size_t(co) * cin_g * p.K;
    for (int k = 0; k < p.K; ++k) {
        int ti = t * p.stride - p.pad + k * p.dil;
        if (ti < 0 || ti >= p.T_in) continue;
        device const float* xr = x + (size_t(bn) * p.T_in + ti) * p.C_in + c0;
        for (int ci = 0; ci < cin_g; ++ci) {
            acc = fma(xr[ci], wr[size_t(ci) * p.K + k], acc);
        }
    }
    out[size_t(bt) * p.C_out + co] = acc;
}

kernel void voc_conv_transpose1d_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocConvT1dParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int co = int(gid.x), bt = int(gid.y);
    if (co >= p.C_out || bt >= p.B * p.T_out) return;
    int bn = bt / p.T_out, to = bt - bn * p.T_out;
    float acc = b[co];
    for (int k = 0; k < p.K; ++k) {
        int num = to + p.pad - k;
        if (num < 0 || (num % p.stride) != 0) continue;
        int ti = num / p.stride;
        if (ti >= p.T_in) continue;
        device const float* xr = x + (size_t(bn) * p.T_in + ti) * p.C_in;
        for (int ci = 0; ci < p.C_in; ++ci) {
            acc = fma(xr[ci], w[(size_t(ci) * p.C_out + co) * p.K + k], acc);
        }
    }
    out[size_t(bt) * p.C_out + co] = acc;
}

kernel void voc_snake_f32(
    device const float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocSnakeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.C || m >= p.M) return;
    float a = p.log_scale ? exp(alpha[c]) : alpha[c];
    float bv = p.has_beta ? (p.log_scale ? exp(beta[c]) : beta[c]) : a;
    size_t idx = size_t(m) * p.C + c;
    float v = x[idx];
    float s = sin(a * v);
    out[idx] = v + (s * s) / (bv + 1e-9f);
}

kernel void voc_axpby_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant VocAxpbyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < p.n) dst[gid] = dst[gid] * p.wd + src[gid] * p.ws;
}

kernel void voc_tanh_f32(
    device float* x [[buffer(0)]],
    constant int& n [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) x[gid] = tanh(x[gid]);
}

kernel void voc_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) dst[gid] = src[gid];
}

// ---------------------------------------------------------------------------
// Vocos, in FP32. A row holds the channels of one frame, and the frames of an item follow each other.
constant bool VOC_CONV [[function_constant(50)]]; // voc_norm: a depthwise convolution of seven taps comes first
constant int VOC_END [[function_constant(51)]];   // voc_product: 0 stores the sums, 1 takes their GELU, 2 adds them to out
constant bool VOC_DOWN [[function_constant(52)]]; // voc_product: tfmetal::BlockTile::down
constant int VOC_HALF [[function_constant(53)]];  // voc_inverse: half of the samples of a frame

struct VocWindowsParams { int B, T, C, K, by_channel; };
struct VocNormParams { int B, T, C; float eps; };
struct VocProductParams { int M, N, K; };
struct VocOverlapParams { int B, T, n_fft, hop, trim; };

// The seven frames around each frame, K values with zeros at the end: the rows for the product that is the first convolution.
kernel void voc_windows(
    device const float* x [[buffer(0)]], // [B, C, T] if by_channel, else [B, T, C]
    device float* rows [[buffer(1)]],
    constant VocWindowsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), row = int(gid.y), b = row / p.T, t = row - b * p.T;
    device float* to = rows + size_t(row) * p.K;
    if (c >= p.C) {
        to[c + 6 * p.C] = 0.0f;
        return;
    }
    const size_t first = p.by_channel ? (size_t(b) * p.C + c) * p.T : size_t(b) * p.T * p.C + c, step = p.by_channel ? 1 : p.C;
    BLOCK_EACH(k, 7) {
        const int at = t + k - 3;
        const float v = x[first + clamp(at, 0, p.T - 1) * step];
        to[k * p.C + c] = at >= 0 && at < p.T ? v : 0.0f;
    }
}

inline float4 voc_frame(device const float4* x, int t, constant VocNormParams& p)
{
    const float4 v = x[size_t(clamp(t, 0, p.T - 1)) * (p.C / 4)];
    return t >= 0 && t < p.T ? v : float4(0.0f);
}

// The sums of all lanes, one for each of eight frames.
inline void voc_sum(thread float (&sum)[8], threadgroup float* part, uint sg, uint groups)
{
    BLOCK_EACH(f, 8) {
        const float s = simd_sum(sum[f]);
        if (simd_is_first()) part[sg * 8 + f] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    BLOCK_EACH(f, 8) {
        sum[f] = 0.0f;
        for (uint g = 0; g < groups; ++g) sum[f] += part[g * 8 + f];
    }
}

// The convolution, if there is one, and the layer norm for eight frames of an item. Lane c has the channels from 4 c on. The seven
// frames that a sum needs stay in its registers, so every frame is read once.
kernel void voc_norm(
    device const float4* x [[buffer(0)]],
    device const float4* taps [[buffer(1)]], // [7, C]
    device const float4* bias [[buffer(2)]],
    device const float4* scale [[buffer(3)]],
    device const float4* shift [[buffer(4)]],
    device float4* y [[buffer(5)]],
    constant VocNormParams& p [[buffer(6)]],
    threadgroup float* part [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint c [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]])
{
    const int first = int(tg.x) * 8;
    const size_t item = size_t(tg.y) * p.T * (p.C / 4) + c;
    float4 v[8];
    if (VOC_CONV) {
        float4 w[7], near[7];
        const float4 b = bias[c];
        BLOCK_EACH(k, 7) w[k] = taps[k * (p.C / 4) + int(c)];
        BLOCK_EACH(k, 6) near[k] = voc_frame(x + item, first + k - 3, p);
        BLOCK_EACH(f, 8) {
            near[(f + 6) % 7] = voc_frame(x + item, first + f + 3, p);
            v[f] = b;
            BLOCK_EACH(k, 7) v[f] = fma(w[k], near[(f + k) % 7], v[f]);
        }
    } else {
        BLOCK_EACH(f, 8) v[f] = voc_frame(x + item, first + f, p);
    }
    float sum[8];
    BLOCK_EACH(f, 8) sum[f] = dot(v[f], float4(1.0f));
    voc_sum(sum, part, sg, groups);
    BLOCK_EACH(f, 8) {
        v[f] -= sum[f] / float(p.C);
        sum[f] = dot(v[f], v[f]);
    }
    voc_sum(sum, part + groups * 8, sg, groups);
    const float4 by = scale[c], plus = shift[c];
    BLOCK_EACH(f, 8) {
        if (first + f < p.T) y[item + size_t(first + f) * (p.C / 4)] = v[f] * rsqrt(sum[f] / float(p.C) + p.eps) * by + plus;
    }
}

// out[M, N] = X[M, K] * W[N, K]^T + bias and then VOC_END. N is even.
template <int RM, int RN, int U>
kernel void voc_product(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant VocProductParams& p [[buffer(4)]],
    threadgroup float2* part [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const int m0 = int(VOC_DOWN ? tg.x : tg.y) * RM * 8, n0 = int(VOC_DOWN ? tg.y : tg.x) * RN * 8;
    float2 sum[RM][RN];
    block_sums<RM, RN, U, 1>(sum, X, W, p.M, p.N, p.K, m0, n0, false, part, lane, sg);
    BLOCK_EACH(r, RM) {
        const int m = m0 + r * 8 + block_row(lane);
        if (m >= p.M) continue;
        BLOCK_EACH(n, RN) {
            const int c = n0 + n * 8 + block_col(lane);
            if (c >= p.N) continue;
            device float2* to = (device float2*)(out + size_t(m) * p.N + c);
            const float2 v = sum[r][n] + *(device const float2*)(bias + c);
            *to = VOC_END == 1 ? cnn_gelu(v) : VOC_END == 2 ? *to + v : v;
        }
    }
}
#define VOC_PRODUCT(RM, RN, U) template [[host_name("voc_product_" #RM "x" #RN "x" #U)]] kernel void voc_product<RM, RN, U>( \
    device const float*, device const float*, device const float*, device float*, constant VocProductParams&, threadgroup float2*, uint2, uint, uint);
VOC_PRODUCT(3, 2, 4) VOC_PRODUCT(3, 4, 2) VOC_PRODUCT(3, 2, 2)

inline float2 voc_times(float2 a, float2 b) { return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x)); }
inline float2 voc_times_i(float2 a) { return float2(-a.y, a.x); }

// The sums over j of v[j] * exp(2 pi i j n / 8) for n = 0 ... 7.
inline void voc_eighths(thread float2 (&v)[8])
{
    const float h = 0.70710678118654752440f;
    const float2 a0 = v[0] + v[4], a1 = v[1] + v[5], a2 = v[2] + v[6], a3 = v[3] + v[7], d1 = v[1] - v[5], d3 = v[3] - v[7];
    const float2 a4 = v[0] - v[4], a5 = h * (d1 + voc_times_i(d1)), a6 = voc_times_i(v[2] - v[6]), a7 = h * (voc_times_i(d3) - d3);
    const float2 b0 = a0 + a2, b1 = a0 - a2, b2 = a1 + a3, b3 = voc_times_i(a1 - a3);
    const float2 c0 = a4 + a6, c1 = a4 - a6, c2 = a5 + a7, c3 = voc_times_i(a5 - a7);
    v[0] = b0 + b2, v[1] = c0 + c2, v[2] = b1 + b3, v[3] = c1 + c3, v[4] = b0 - b2, v[5] = c0 - c2, v[6] = b1 - b3, v[7] = c1 - c3;
}

// Windowed frames from log magnitude and phase. The inverse transform of a real frame is a complex one of half its length, in
// passes of eight after a first one of two or four where the length asks for it. turns[k] = exp(2 pi i k / (2 * VOC_HALF)).
kernel void voc_inverse(
    device const float* head [[buffer(0)]], // [M, 2 * VOC_HALF + 2]
    device const float2* window [[buffer(1)]],
    device const float2* turns [[buffer(2)]],
    device float2* frames [[buffer(3)]],    // [M, VOC_HALF] pairs of samples
    threadgroup float2* z [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const int r = int(lane), eighth = VOC_HALF / 8, bits = 31 - clz(VOC_HALF);
    device const float* magnitude = head + size_t(row) * (2 * VOC_HALF + 2);
    for (int k = r; k <= VOC_HALF; k += eighth) {
        float re;
        const float im = precise::sincos(magnitude[VOC_HALF + 1 + k], re);
        z[k] = min(exp(magnitude[k]), 100.0f) * float2(re, k == 0 || k == VOC_HALF ? 0.0f : im);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 v[8];
    BLOCK_EACH(j, 8) {
        const int k = r + eighth * j;
        const float2 a = z[k], b = z[VOC_HALF - k] * float2(1.0f, -1.0f);
        v[j] = a + b + voc_times_i(voc_times(a - b, turns[k]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int done = 1; // the length of the transforms that are finished
    if (bits % 3) {
        if (bits % 3 == 1) {
            BLOCK_EACH(q, 4) {
                const int at = 2 * (r + q * eighth);
                z[at] = v[q] + v[q + 4];
                z[at + 1] = v[q] - v[q + 4];
            }
        } else {
            BLOCK_EACH(q, 2) {
                const int at = 4 * (r + q * eighth);
                const float2 a0 = v[q] + v[q + 4], a1 = v[q] - v[q + 4], a2 = v[q + 2] + v[q + 6], a3 = voc_times_i(v[q + 2] - v[q + 6]);
                z[at] = a0 + a2, z[at + 1] = a1 + a3, z[at + 2] = a0 - a2, z[at + 3] = a1 - a3;
            }
        }
        done = 1 << (bits % 3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        BLOCK_EACH(j, 8) v[j] = z[r + eighth * j];
    }
    while (true) {
        const int low = r % done, at = (r - low) * 8 + low;
        BLOCK_EACH(j, 7) v[j + 1] = voc_times(v[j + 1], turns[(j + 1) * low * (VOC_HALF / 4 / done)]);
        voc_eighths(v);
        if (done * 8 == VOC_HALF) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        BLOCK_EACH(j, 8) z[at + j * done] = v[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        BLOCK_EACH(j, 8) v[j] = z[r + eighth * j];
        done *= 8;
    }
    BLOCK_EACH(j, 8) {
        const int n = r + j * eighth;
        frames[size_t(row) * VOC_HALF + n] = v[j] * window[n] * (0.5f / float(VOC_HALF));
    }
}

// Four samples: the sum of the frames that hold them, over that of the squared windows.
kernel void voc_overlap(
    device const float* frames [[buffer(0)]],
    device const float* window [[buffer(1)]],
    device packed_float4* out [[buffer(2)]], // [B, samples / 4]
    constant VocOverlapParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]])
{
    const int at = int(gid.x) * 4 + p.trim, last = min(at / p.hop, p.T - 1);
    device const float* from = frames + size_t(gid.y) * p.T * p.n_fft;
    float4 sum = 0.0f, weight = 0.0f;
    for (int t = at < p.n_fft ? 0 : (at - p.n_fft) / p.hop + 1; t <= last; ++t) {
        const int j = at - t * p.hop;
        const float4 w = *(device const float4*)(window + j);
        sum += *(device const float4*)(from + size_t(t) * p.n_fft + j);
        weight += w * w;
    }
    out[size_t(gid.y) * grid.x + gid.x] = sum / weight;
}
