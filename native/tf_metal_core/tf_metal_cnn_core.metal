// SPDX-License-Identifier: MIT
// Shared Bare-Metal NHWC CNN / Vision / Diffusion / Audio Core (tf_metal_cnn_core.metal)
// Exact Apple Silicon Metal port of tf_cnn_core.cuh.
#include <metal_stdlib>
using namespace metal;

// T is float or float4: one channel or four.
template <typename T> inline T cnn_sigmoid(T x) { return 1.0f / (1.0f + exp(-x)); }
template <typename T> inline T cnn_gelu(T x) {
    T ax = fabs(x) * 0.7071067811865475f;
    T t = 1.0f / (1.0f + 0.3275911f * ax);
    T poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    T erf_v = 1.0f - poly * exp(-ax * ax);
    erf_v = select(erf_v, -erf_v, x < 0.0f);
    return 0.5f * x * (1.0f + erf_v);
}
template <typename T> inline T cnn_act(T x, int act) {
    if (act == 0) return x;
    if (act == 1) return max(x, T(0.0f));
    if (act == 2) return x * cnn_sigmoid(x);
    if (act == 3) return cnn_gelu(x);
    if (act == 4) return clamp(x, T(0.0f), T(6.0f));
    if (act == 5) return x * clamp(x + 3.0f, T(0.0f), T(6.0f)) * (1.0f / 6.0f);
    if (act == 6) return clamp(x + 3.0f, T(0.0f), T(6.0f)) * (1.0f / 6.0f);
    if (act == 7) return cnn_sigmoid(x);
    if (act == 8) return select(0.1f * x, x, x >= 0.0f);
    return x;
}

// Kernels ending in _by4 work on four neighbouring channels per thread (MetalBase::pso_by4).
template <typename T> struct CnnLane;
template <> struct CnnLane<float> { enum { N = 1 }; typedef float F; typedef half H; };
template <> struct CnnLane<float4> { enum { N = 4 }; typedef packed_float4 F; typedef packed_half4 H; };
template <typename T> inline T cnn_get(device const float* p) { return T(*(device const typename CnnLane<T>::F*)p); }
inline half vec_half(float v) { return half(v); }
inline half4 vec_half(float4 v) { return half4(v); }
template <typename T> inline void cnn_put(T v, device float* f32, device half* f16, size_t at, int write_f32, int write_f16) {
    if (write_f32) *(device typename CnnLane<T>::F*)(f32 + at) = v;
    if (write_f16) *(device typename CnnLane<T>::H*)(f16 + at) = vec_half(v);
}
#define CNN_ONE_AND_BY4(name) \
    template [[host_name(#name)]] kernel decltype(name##_t<float>) name##_t<float>; \
    template [[host_name(#name "_by4")]] kernel decltype(name##_t<float4>) name##_t<float4>;

struct CnnIm2ColParams {
    int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw;
};
struct CnnDwConvParams {
    int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, has_bias, act, write_f32, write_f16;
};
struct CnnBiasActParams {
    int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16;
};
struct CnnLnParams { int M, C, write_f32, write_f16; float eps; };
struct CnnGnParams { int B, HW, C, G, act, write_f32, write_f16; float eps; };
struct CnnGapParams { int B, HW, C, write_f32, write_f16; };
struct CnnSeParams { int B, HW, C, has_bias, gate_act, write_f32, write_f16; };
struct CnnPoolParams { int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, mode; };
struct CnnUpParams { int B, H_in, W_in, C, H_out, W_out, mode; };
struct CnnConcatParams { int M, C1, C2; };
struct CnnAdd2Params { int n, act; };
struct CnnSliceCParams { int M, C_in, c_start, C_out; };
struct CnnSliceBiasParams { int M, N, N_pad, has_bias, act; };

kernel void cnn_im2col_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant CnnIm2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int K_col = p.Kh * p.Kw * p.C_in;
    int k = int(gid.x), row = int(gid.y);
    int M = p.B * p.H_out * p.W_out;
    if (k >= K_col || row >= M) return;
    int hw = p.H_out * p.W_out;
    int b = row / hw, rem = row - b * hw;
    int oh = rem / p.W_out, ow = rem - oh * p.W_out;
    int ci = k % p.C_in, kk = k / p.C_in;
    int kw = kk % p.Kw, kh = kk / p.Kw;
    int ih = oh * p.sh - p.ph + kh * p.dh;
    int iw = ow * p.sw - p.pw + kw * p.dw;
    float v = 0.0f;
    if (ih >= 0 && ih < p.H_in && iw >= 0 && iw < p.W_in) {
        v = src[((size_t(b) * p.H_in + ih) * p.W_in + iw) * p.C_in + ci];
    }
    col[size_t(row) * K_col + k] = half(v);
}

// The same for input channels in multiples of 4 * N: one thread copies 4 * N channels of one kernel position.
// Grid: [Kh * Kw * C_in / (4 * N), M].
template <int N>
kernel void cnn_im2col_wide(
    device const float* src [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant CnnIm2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int per = p.C_in / (4 * N), kk = int(gid.x) / per, c = (int(gid.x) - kk * per) * 4 * N;
    const int kh = kk / p.Kw, kw = kk - kh * p.Kw;
    const int line = int(gid.y) / p.W_out, ow = int(gid.y) - line * p.W_out, b = line / p.H_out, oh = line - b * p.H_out;
    const int ih = oh * p.sh - p.ph + kh * p.dh, iw = ow * p.sw - p.pw + kw * p.dw;
    device half4* out = (device half4*)(col + (size_t(gid.y) * (p.Kh * p.Kw) + kk) * p.C_in + c);
    if (ih >= 0 && ih < p.H_in && iw >= 0 && iw < p.W_in) {
        device const float4* in = (device const float4*)(src + ((size_t(b) * p.H_in + ih) * p.W_in + iw) * p.C_in + c);
        _Pragma("unroll")
        for (int j = 0; j < N; ++j) out[j] = half4(in[j]);
    } else {
        _Pragma("unroll")
        for (int j = 0; j < N; ++j) out[j] = half4(0.0h);
    }
}
template [[host_name("cnn_im2col4_f32_to_f16")]] kernel decltype(cnn_im2col_wide<1>) cnn_im2col_wide<1>;
template [[host_name("cnn_im2col16_f32_to_f16")]] kernel decltype(cnn_im2col_wide<4>) cnn_im2col_wide<4>;

// Weights are [Kh * Kw][C], see MetalBase::disp_dwconv.
template <typename T>
kernel void cnn_dwconv2d_f32_t(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device half* dst_f16 [[buffer(4)]],
    constant CnnDwConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    int M = p.B * p.H_out * p.W_out;
    if (c >= p.C || row >= M) return;
    int hw = p.H_out * p.W_out;
    int bn = row / hw, rem = row - bn * hw;
    int oh = rem / p.W_out, ow = rem - oh * p.W_out;
    T acc = p.has_bias ? cnn_get<T>(b + c) : T(0.0f);
    const int y0 = oh * p.sh - p.ph, x0 = ow * p.sw - p.pw;
    const int kh0 = max(0, -y0), kh1 = min(p.Kh, p.H_in - y0), kw0 = max(0, -x0), kw1 = min(p.Kw, p.W_in - x0);
    device const float* image = src + size_t(bn) * p.H_in * p.W_in * p.C + c;
    for (int kh = kh0; kh < kh1; ++kh) {
        device const float* line = image + (y0 + kh) * p.W_in * p.C;
        device const float* taps = w + kh * p.Kw * p.C + c;
        for (int kw = kw0; kw < kw1; ++kw) acc = fma(cnn_get<T>(line + (x0 + kw) * p.C), cnn_get<T>(taps + kw * p.C), acc);
    }
    acc = cnn_act(acc, p.act);
    size_t idx = size_t(row) * p.C + c;
    cnn_put(acc, dst_f32, dst_f16, idx, p.write_f32, p.write_f16);
}
CNN_ONE_AND_BY4(cnn_dwconv2d_f32)

template <typename T>
kernel void cnn_bias_act_res_f32_t(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* res [[buffer(3)]],
    device float* dst_f32 [[buffer(4)]],
    device half* dst_f16 [[buffer(5)]],
    constant CnnBiasActParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, m = int(gid.y);
    if (c >= p.C || m >= p.M) return;
    size_t idx = size_t(m) * p.C + c;
    T v = cnn_get<T>(src + size_t(m) * p.C_src_stride + c);
    if (p.has_bias) v += cnn_get<T>(bias + c);
    v = cnn_act(v, p.act);
    if (p.has_gamma) v *= cnn_get<T>(gamma + c);
    if (p.has_res) v += cnn_get<T>(res + idx);
    cnn_put(v, dst_f32, dst_f16, idx, p.write_f32, p.write_f16);
}
CNN_ONE_AND_BY4(cnn_bias_act_res_f32)

template <typename T>
kernel void cnn_f32_to_f16_t(
    device const float* s [[buffer(0)]],
    device half* d [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const int i = int(gid) * CnnLane<T>::N;
    if (i < n) cnn_put(cnn_get<T>(s + i), nullptr, d, i, 0, 1);
}
CNN_ONE_AND_BY4(cnn_f32_to_f16)

kernel void cnn_layernorm_f32(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device half* dst_f16 [[buffer(4)]],
    constant CnnLnParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int m = int(bid);
    if (m >= p.M) return;
    device const float* row = src + size_t(m) * p.C;
    float s1 = 0.0f, s2 = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tpg)) { float v = row[c]; s1 += v; s2 += v * v; }
    threadgroup float sm1[8], sm2[8];
    threadgroup float s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.C);
        s_mean = mean;
        s_inv = rsqrt(max(ts2 / float(p.C) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    size_t base = size_t(m) * p.C;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        float v = (row[c] - mean) * inv * w[c] + b[c];
        if (p.write_f32) dst_f32[base + c] = v;
        if (p.write_f16) dst_f16[base + c] = half(v);
    }
}

inline float cnn_add_up(float v) { return v; }
inline float cnn_add_up(float4 v) { return v.x + v.y + v.z + v.w; }

template <typename T, typename H, int N>
kernel void cnn_groupnorm_act(
    device const float* src [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device half* dst_f16 [[buffer(4)]],
    constant CnnGnParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    uint tpg = tpg2.x;
    int bn = int(bid.x), g = int(bid.y);
    if (bn >= p.B || g >= p.G) return;
    // One item is N channels of one position.
    const int CpG = p.C / p.G, c0 = g * CpG, per = CpG / N, items = p.HW * per;
    const float total = float(p.HW) * float(CpG);
    const size_t start = size_t(bn) * p.HW * p.C + c0;
    // Two-pass mean + centered variance in FP32 for exact GroupNorm stability on Metal (no fp64 needed!)
    T sum = T(0.0f);
    for (int idx = int(tid); idx < items; idx += int(tpg)) {
        const int pos = idx / per, cc = (idx - pos * per) * N;
        const T x = *(device const T*)(src + start + size_t(pos) * p.C + cc);
        sum += x;
    }
    threadgroup float sm[8], s_mean, s_inv;
    float s1 = simd_sum(cnn_add_up(sum));
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) sm[wid] = s1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = 0.0f; for (uint j = 0; j < nw; ++j) ts += sm[j];
        s_mean = ts / total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = s_mean;
    T sq = T(0.0f);
    for (int idx = int(tid); idx < items; idx += int(tpg)) {
        const int pos = idx / per, cc = (idx - pos * per) * N;
        const T x = *(device const T*)(src + start + size_t(pos) * p.C + cc);
        const T d = x - mean;
        sq += d * d;
    }
    float s2 = simd_sum(cnn_add_up(sq));
    if ((tid & 31) == 0) sm[wid] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts2 = 0.0f; for (uint j = 0; j < nw; ++j) ts2 += sm[j];
        s_inv = rsqrt(max(ts2 / total, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (int idx = int(tid); idx < items; idx += int(tpg)) {
        const int pos = idx / per, c = c0 + (idx - pos * per) * N;
        const size_t at = (size_t(bn) * p.HW + pos) * p.C + c;
        T v = (*(device const T*)(src + at) - mean) * inv * *(device const T*)(w + c) + *(device const T*)(b + c);
        v = cnn_act(v, p.act);
        if (p.write_f32) *(device T*)(dst_f32 + at) = v;
        if (p.write_f16) *(device H*)(dst_f16 + at) = H(v);
    }
}
template [[host_name("cnn_groupnorm_act_f32")]] kernel decltype(cnn_groupnorm_act<float, half, 1>) cnn_groupnorm_act<float, half, 1>;
template [[host_name("cnn_groupnorm4_act_f32")]] kernel decltype(cnn_groupnorm_act<float4, half4, 4>) cnn_groupnorm_act<float4, half4, 4>;

template <typename T>
kernel void cnn_global_avg_pool_f32_t(
    device const float* src [[buffer(0)]],
    device float* dst_f32 [[buffer(1)]],
    device half* dst_f16 [[buffer(2)]],
    constant CnnGapParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, bn = int(gid.y);
    if (c >= p.C || bn >= p.B) return;
    device const float* base = src + size_t(bn) * p.HW * p.C + c;
    T sum = T(0.0f);
    int i = 0;
    for (; i + 8 <= p.HW; i += 8) { // a load takes far longer than an addition, so eight are on their way together
        T v[8];
        _Pragma("clang loop unroll(full)") for (int k = 0; k < 8; ++k) v[k] = cnn_get<T>(base + size_t(i + k) * p.C);
        _Pragma("clang loop unroll(full)") for (int k = 0; k < 8; ++k) sum += v[k];
    }
    for (; i < p.HW; ++i) sum += cnn_get<T>(base + size_t(i) * p.C);
    T avg = sum / float(p.HW);
    size_t oi = size_t(bn) * p.C + c;
    cnn_put(avg, dst_f32, dst_f16, oi, p.write_f32, p.write_f16);
}
CNN_ONE_AND_BY4(cnn_global_avg_pool_f32)

template <typename T>
kernel void cnn_se_scale_f32_t(
    device const float* src [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* dst_f32 [[buffer(3)]],
    device half* dst_f16 [[buffer(4)]],
    constant CnnSeParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.HW) return;
    int bn = row / p.HW;
    T g = cnn_get<T>(gate + size_t(bn) * p.C + c) + (p.has_bias ? cnn_get<T>(bias + c) : T(0.0f));
    g = cnn_act(g, p.gate_act);
    size_t idx = size_t(row) * p.C + c;
    T v = cnn_get<T>(src + idx) * g;
    cnn_put(v, dst_f32, dst_f16, idx, p.write_f32, p.write_f16);
}
CNN_ONE_AND_BY4(cnn_se_scale_f32)

template <typename T>
kernel void cnn_pool2d_f32_t(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CnnPoolParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.H_out * p.W_out) return;
    const int line = row / p.W_out, b = line / p.H_out, y0 = (line - b * p.H_out) * p.sh - p.ph, x0 = (row - line * p.W_out) * p.sw - p.pw;
    const int kh0 = max(0, -y0), kh1 = min(p.Kh, p.H_in - y0), kw0 = max(0, -x0), kw1 = min(p.Kw, p.W_in - x0);
    device const float* image = src + size_t(b) * p.H_in * p.W_in * p.C + c;
    T acc = T(p.mode == 0 ? -INFINITY : 0.0f);
    for (int kh = kh0; kh < kh1; ++kh) {
        for (int kw = kw0; kw < kw1; ++kw) {
            const T v = cnn_get<T>(image + ((y0 + kh) * p.W_in + x0 + kw) * p.C);
            acc = p.mode == 0 ? max(acc, v) : acc + v;
        }
    }
    if (p.mode != 0) acc /= float(max(max(kh1 - kh0, 0) * max(kw1 - kw0, 0), 1));
    *(device typename CnnLane<T>::F*)(dst + size_t(row) * p.C + c) = acc;
}
CNN_ONE_AND_BY4(cnn_pool2d_f32)

// The largest values of halves under the window, four channels per thread: the same as those of the values in FP32, rounded.
kernel void cnn_max_pool_halves(
    device const half4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    constant CnnPoolParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int fours = p.C / 4, row = int(gid.y), line = row / p.W_out, b = line / p.H_out;
    const int y0 = (line - b * p.H_out) * p.sh - p.ph, x0 = (row - line * p.W_out) * p.sw - p.pw;
    device const half4* image = src + size_t(b) * p.H_in * p.W_in * fours + gid.x;
    half4 most = image[(max(y0, 0) * p.W_in + max(x0, 0)) * fours];
    for (int y = max(y0, 0); y < min(y0 + p.Kh, p.H_in); ++y)
        for (int x = max(x0, 0); x < min(x0 + p.Kw, p.W_in); ++x) most = max(most, image[(y * p.W_in + x) * fours]);
    dst[size_t(row) * fours + gid.x] = most;
}

template <typename T>
kernel void cnn_upsample2d_f32_t(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CnnUpParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x) * CnnLane<T>::N, row = int(gid.y);
    if (c >= p.C || row >= p.B * p.H_out * p.W_out) return;
    int hw = p.H_out * p.W_out;
    int bn = row / hw, rem = row - bn * hw;
    int oh = rem / p.W_out, ow = rem - oh * p.W_out;
    device const float* sb = src + size_t(bn) * p.H_in * p.W_in * p.C;
    T v = T(0.0f);
    if (p.mode == 0) {
        int ih = min((oh * p.H_in) / p.H_out, p.H_in - 1);
        int iw = min((ow * p.W_in) / p.W_out, p.W_in - 1);
        v = cnn_get<T>(sb + (size_t(ih) * p.W_in + iw) * p.C + c);
    } else {
        float fy = (float(oh) + 0.5f) * (float(p.H_in) / float(p.H_out)) - 0.5f;
        float fx = (float(ow) + 0.5f) * (float(p.W_in) / float(p.W_out)) - 0.5f;
        int y0 = max(int(floor(fy)), 0), y1 = min(y0 + 1, p.H_in - 1);
        int x0 = max(int(floor(fx)), 0), x1 = min(x0 + 1, p.W_in - 1);
        float wy = clamp(fy - float(y0), 0.0f, 1.0f);
        float wx = clamp(fx - float(x0), 0.0f, 1.0f);
        T v00 = cnn_get<T>(sb + (size_t(y0) * p.W_in + x0) * p.C + c);
        T v01 = cnn_get<T>(sb + (size_t(y0) * p.W_in + x1) * p.C + c);
        T v10 = cnn_get<T>(sb + (size_t(y1) * p.W_in + x0) * p.C + c);
        T v11 = cnn_get<T>(sb + (size_t(y1) * p.W_in + x1) * p.C + c);
        v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) + (v10 * (1.0f - wx) + v11 * wx) * wy;
    }
    cnn_put(v, dst, nullptr, size_t(row) * p.C + c, 1, 0);
}
CNN_ONE_AND_BY4(cnn_upsample2d_f32)

kernel void cnn_concat2_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant CnnConcatParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    int C = p.C1 + p.C2;
    if (c >= C || m >= p.M) return;
    dst[size_t(m) * C + c] = (c < p.C1) ? a[size_t(m) * p.C1 + c] : b[size_t(m) * p.C2 + (c - p.C1)];
}

template <typename T>
kernel void cnn_add2_f32_t(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant CnnAdd2Params& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const int i = int(gid) * CnnLane<T>::N;
    if (i < p.n) cnn_put(cnn_act(cnn_get<T>(a + i) + cnn_get<T>(b + i), p.act), dst, nullptr, i, 1, 0);
}
CNN_ONE_AND_BY4(cnn_add2_f32)

kernel void cnn_slice_c_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant CnnSliceCParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.C_out || m >= p.M) return;
    dst[size_t(m) * p.C_out + c] = src[size_t(m) * p.C_in + (p.c_start + c)];
}

kernel void cnn_slice_bias_act_f32(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant CnnSliceBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    float v = src[size_t(m) * p.N_pad + n];
    if (p.has_bias) v += bias[n];
    dst[size_t(m) * p.N + n] = cnn_act(v, p.act);
}
