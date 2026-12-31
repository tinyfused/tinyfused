// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Wav2Vec2 / HuBERT / WavLM Kernels (tf_wav2vec2.metal)
// Covers Package 2: Wav2Vec2 base/large (XLSR-53), HuBERT, WavLM (O(T) gated rel-pos).

#include <metal_stdlib>
using namespace metal;

static inline float w2v_erf(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}
static inline float w2v_gelu(float x) {
    return 0.5f * x * (1.0f + w2v_erf(x * 0.70710678118654752440f));
}
static inline float4 w2v_gelu(float4 x) {
    const float4 ax = fabs(x * 0.70710678118654752440f), t = 1.0f / (1.0f + 0.3275911f * ax);
    const float4 y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return 0.5f * x * (1.0f + copysign(y, x));
}
static inline float w2v_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

struct Conv0Params     { int B, L_in, T_out, C_out, K, stride, has_bias, J; };
struct GroupNormParams { int B, T, C; float eps; };
struct LayerNormParams { int M, C, has_bias, do_gelu; float eps; };
// One wave of T rows if n_from is 1, else n_from of them, each with J_from triples of rows or T rows. They become the waves
// from `wave` on of n_to waves with J_to triples or rows_to rows.
struct ConvActParams   { int T, C, J_from, J_to, has_bias, norm, n_from, n_to, wave, rows_to; float eps; };
struct PosIm2ColParams { int B, T, D, C_g, K, pad, g; };
struct PosScatterParams{ int M, D, C_g, g; };
struct PosMergeParams  { int M, D, is_pre_ln; float eps; };
struct RelBias1DParams { int T, H, num_buckets, max_distance; };
struct WavLMGateParams { int B, T, H, Dh; };
struct W2VAttnParams   { int B, T, H, Dh, has_rel_pos; float scale; };
struct W2VResLnParams  { int M, D, do_ln; float eps; };
struct BiasActParams   { int M, N; };
struct MatrixActParams { int stride, gelu; };
struct SliceBiasParams { int M, N, N_pad, has_bias; };

kernel void w2v_conv1d_in1_f32(
    device const float* wav [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Conv0Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), bt = int(gid.y);
    if (c >= p.C_out || bt >= p.B * p.T_out) return;
    int b = bt / p.T_out, t = bt - b * p.T_out;
    device const float* x = wav + size_t(b) * p.L_in + size_t(t) * p.stride;
    device const float* w = weight + size_t(c) * p.K;
    float acc = p.has_bias ? bias[c] : 0.0f;
    for (int k = 0; k < p.K; ++k) acc = fma(x[k], w[k], acc);
    out[size_t(bt) * p.C_out + c] = acc;
}

// GroupNorm with one group per channel over time. x is [b][t][c], so every pass keeps the channels in the lanes and walks
// whole rows. The first pass takes the mean and the squared deviations of W2V_GN_ROWS rows, the second merges them.
constant int W2V_GN_ROWS = 64;

kernel void w2v_groupnorm_part_f32(
    device const float* x [[buffer(0)]],
    device float2* part [[buffer(1)]],
    constant GroupNormParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), i = int(gid.y), b = int(gid.z), chunks = (p.T + W2V_GN_ROWS - 1) / W2V_GN_ROWS;
    const int t0 = i * W2V_GN_ROWS, rows = min(W2V_GN_ROWS, p.T - t0);
    device const float* xc = x + (size_t(b) * p.T + t0) * p.C + c;
    float sum = 0.0f, sq = 0.0f;
    for (int t = 0; t < rows; ++t) sum += xc[size_t(t) * p.C];
    const float mean = sum / float(rows);
    for (int t = 0; t < rows; ++t) { const float d = xc[size_t(t) * p.C] - mean; sq = fma(d, d, sq); }
    part[(size_t(b) * chunks + i) * p.C + c] = float2(mean, sq);
}

// Leaves the mean and the scale of each channel in stat.
kernel void w2v_groupnorm_merge_f32(
    device const float2* part [[buffer(0)]],
    device float2* stat [[buffer(1)]],
    constant GroupNormParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int c = int(gid.x), b = int(gid.y), chunks = (p.T + W2V_GN_ROWS - 1) / W2V_GN_ROWS;
    device const float2* pc = part + size_t(b) * chunks * p.C + c;
    float mean = 0.0f, sq = 0.0f;
    for (int i = 0; i < chunks; ++i) mean += pc[size_t(i) * p.C].x * float(min(W2V_GN_ROWS, p.T - i * W2V_GN_ROWS));
    mean /= float(p.T);
    for (int i = 0; i < chunks; ++i) {
        const float2 v = pc[size_t(i) * p.C];
        const float d = v.x - mean;
        sq += v.y + d * d * float(min(W2V_GN_ROWS, p.T - i * W2V_GN_ROWS));
    }
    stat[size_t(b) * p.C + c] = float2(mean, rsqrt(sq / float(p.T) + p.eps));
}

// Convolutions of 3 taps and stride 2 need no overlapping windows. With e[n] = x[6j + 2n] and o[n] = x[6j + 2n + 1], three
// rows of the output are
//   y[3j]     = o[0] W1 + (e[0] - e[2]) W0 + P - Q      P = (e[1] + e[2]) (W0 + W2) / 2
//   y[3j + 1] = o[1] W1 + P + Q                         Q = (e[1] - e[2]) (W0 - W2) / 2
//   y[3j + 2] = o[2] W1 + (e[3] - e[1]) W2 + P - Q
// which is seven products of C_in columns, in place of nine. In this split form a matrix for J triples of rows has 7 J rows:
// the four sums of e, then o[0], o[1] and o[2]. The output has 5 J rows: P, Q, and the sums of the others for each row.
// All but the output of the first convolution is FP32: the rounding of these activations to FP16 would be the largest error
// of the model.
template <class V>
static inline void w2v_store_split(device V* x, int col, int J, int j, thread const float4* v, int cols) {
    x[size_t(j) * cols + col] = V(v[0] - v[4]);
    x[size_t(J + j) * cols + col] = V(v[6] - v[2]);
    x[size_t(2 * J + j) * cols + col] = V(v[2] + v[4]);
    x[size_t(3 * J + j) * cols + col] = V(v[2] - v[4]);
    _Pragma("unroll") for (int k = 0; k < 3; ++k) x[size_t((4 + k) * J + j) * cols + col] = V(v[2 * k + 1]);
}

// Row t of wave w of a convolution with bias, from its products if SPLIT
template <bool SPLIT>
static inline float4 w2v_conv_row(device const float4* y, constant ConvActParams& p, float4 bias, int col, int w, int t) {
    const int cols = p.C / 4, J = p.J_from * p.n_from, k = t % 3, j = w * p.J_from + t / 3;
    if (!SPLIT) return y[size_t(w * p.T + t) * cols + col] + bias;
    const float4 P = y[size_t(j) * cols + col], Q = y[size_t(J + j) * cols + col];
    return y[size_t((2 + k) * J + j) * cols + col] + (k == 1 ? P + Q : P - Q) + bias;
}

// Mean and scale of each row, for a layer norm. Grid: [32, T * n_from].
template <bool FROM>
kernel void w2v_conv_row_stat(
    device const float4* y [[buffer(0)]],
    device float2* stat [[buffer(1)]],
    constant ConvActParams& p [[buffer(2)]],
    device const packed_float4* bias [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int w = int(gid.y) / p.T, t = int(gid.y) - w * p.T;
    float s1 = 0.0f, s2 = 0.0f;
    for (int col = int(gid.x); col < p.C / 4; col += 32) {
        const float4 v = w2v_conv_row<FROM>(y, p, p.has_bias ? float4(bias[col]) : float4(0.0f), col, w, t);
        s1 += dot(v, float4(1.0f));
        s2 += dot(v, v);
    }
    const float mean = simd_sum(s1) / float(p.C), square = simd_sum(s2) / float(p.C);
    if (gid.x == 0) stat[gid.y] = float2(mean, rsqrt(max(square - mean * mean, 0.0f) + p.eps));
}
template [[host_name("w2v_conv_row_stat_0")]] kernel decltype(w2v_conv_row_stat<0>) w2v_conv_row_stat<0>;
template [[host_name("w2v_conv_row_stat_1")]] kernel decltype(w2v_conv_row_stat<1>) w2v_conv_row_stat<1>;

// Bias, norm and GELU, four channels per thread. norm: 0 none, 1 layer norm with stat[row], 2 group norm with stat[channel].
// Zero behind the last row. Grid: [C / 4, n_from * J_to] if the next convolution takes the split form, else
// [C / 4, n_from * rows_to].
template <bool FROM, bool TO, class V>
kernel void w2v_conv_act(
    device const float4* y [[buffer(0)]],
    device V* x [[buffer(1)]],
    constant ConvActParams& p [[buffer(2)]],
    device const packed_float4* bias [[buffer(3)]],
    device const float2* stat [[buffer(4)]],
    device const packed_float4* ln_w [[buffer(5)]],
    device const packed_float4* ln_b [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int col = int(gid.x), each = TO ? p.J_to : p.rows_to, w = int(gid.y) / each, j = int(gid.y) - w * each;
    const float4 b = p.has_bias ? float4(bias[col]) : float4(0.0f);
    const float4 scale = p.norm ? float4(ln_w[col]) : float4(1.0f), shift = p.norm ? float4(ln_b[col]) : float4(0.0f);
    float4 mean = float4(0.0f), inv = float4(1.0f), v[7];
    if (p.norm == 2) { _Pragma("unroll") for (int k = 0; k < 4; ++k) { const float2 st = stat[col * 4 + k]; mean[k] = st.x; inv[k] = st.y; } }
    const int n = TO ? 7 : 1, t0 = TO ? 6 * j : j;
    _Pragma("unroll") for (int i = 0; i < n; ++i) {
        const int t = t0 + i;
        if (t >= p.T) { v[i] = float4(0.0f); continue; }
        if (p.norm == 1) { const float2 st = stat[w * p.T + t]; mean = float4(st.x); inv = float4(st.y); }
        v[i] = w2v_conv_row<FROM>(y, p, b, col, w, t);
        if (p.norm) v[i] = (v[i] - mean) * inv * scale + shift;
        v[i] = w2v_gelu(v[i]);
    }
    const int to = (p.wave + w) * each + j;
    if (TO) w2v_store_split(x, col, p.J_to * p.n_to, to, v, p.C / 4);
    else x[size_t(to) * (p.C / 4) + col] = V(v[0]);
}
#define CONV_ACT(FROM, TO, V) \
template [[host_name("w2v_conv_act_" #FROM #TO "_" #V)]] kernel decltype(w2v_conv_act<FROM, TO, V>) w2v_conv_act<FROM, TO, V>;
CONV_ACT(0, 0, float4)
CONV_ACT(0, 1, float4)
CONV_ACT(1, 0, float4)
CONV_ACT(1, 1, float4)
CONV_ACT(0, 0, half4)
CONV_ACT(0, 1, half4)
#undef CONV_ACT

// The first convolution, 10 taps and stride 5, of one wave with its group norm. It costs less to compute it twice than to
// write it to memory in between. Four channels per thread, weights [tap][C].
static inline float4 w2v_conv0_row(device const float* x, thread const float4* w, float4 bias) {
    float4 v = bias;
    _Pragma("unroll") for (int k = 0; k < 10; ++k) v = fma(float4(x[k]), w[k], v);
    return v;
}

// Mean and squared deviations of W2V_GN_ROWS rows. Grid: [C / 4, chunks].
kernel void w2v_conv0_gn_part_f32(
    device const float* wav [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device const packed_float4* bias [[buffer(2)]],
    device float2* part [[buffer(3)]],
    constant Conv0Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int col = int(gid.x), i = int(gid.y), t0 = i * W2V_GN_ROWS, rows = min(W2V_GN_ROWS, p.T_out - t0);
    float4 w[10];
    _Pragma("unroll") for (int k = 0; k < 10; ++k) w[k] = weight[k * (p.C_out / 4) + col];
    const float4 b = p.has_bias ? float4(bias[col]) : float4(0.0f);
    float4 mean = float4(0.0f), sq = float4(0.0f);
    for (int t = 0; t < rows; ++t) {
        const float4 v = w2v_conv0_row(wav + size_t(t0 + t) * 5, w, b), d = v - mean;
        mean += d / float(t + 1);
        sq = fma(d, v - mean, sq);
    }
    _Pragma("unroll") for (int k = 0; k < 4; ++k) part[size_t(i) * p.C_out + col * 4 + k] = float2(mean[k], sq[k]);
}

// Norm and GELU, in the split form if J > 0. Grid: [C / 4, chunks] of W2V_GN_ROWS rows or W2V_SPLITS groups of six.
constant int W2V_SPLITS = 10;
template <class V>
kernel void w2v_conv0_gn_gelu(
    device const float* wav [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device const packed_float4* bias [[buffer(2)]],
    device const packed_float4* ln_w [[buffer(3)]],
    device const packed_float4* ln_b [[buffer(4)]],
    device const float2* stat [[buffer(5)]],
    device V* y [[buffer(6)]],
    constant Conv0Params& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int col = int(gid.x), cols = p.C_out / 4;
    float4 w[10], mean, scale;
    _Pragma("unroll") for (int k = 0; k < 10; ++k) w[k] = weight[k * cols + col];
    _Pragma("unroll") for (int k = 0; k < 4; ++k) { const float2 st = stat[col * 4 + k]; mean[k] = st.x; scale[k] = st.y; }
    scale *= float4(ln_w[col]);
    const float4 b = (p.has_bias ? float4(bias[col]) : float4(0.0f)) - mean, shift = float4(ln_b[col]);
    if (p.J == 0) {
        const int t0 = int(gid.y) * W2V_GN_ROWS, t1 = min(t0 + W2V_GN_ROWS, p.T_out);
        for (int t = t0; t < t1; ++t) y[size_t(t) * cols + col] = V(w2v_gelu(w2v_conv0_row(wav + size_t(t) * 5, w, b) * scale + shift));
        return;
    }
    const int j0 = int(gid.y) * W2V_SPLITS, j1 = min(j0 + W2V_SPLITS, p.J);
    float4 v[7];
    v[6] = 6 * j0 < p.T_out ? w2v_gelu(w2v_conv0_row(wav + size_t(j0) * 30, w, b) * scale + shift) : float4(0.0f);
    for (int j = j0; j < j1; ++j) {
        v[0] = v[6];
        _Pragma("unroll") for (int i = 1; i < 7; ++i) {
            const int t = 6 * j + i;
            v[i] = t < p.T_out ? w2v_gelu(w2v_conv0_row(wav + size_t(t) * 5, w, b) * scale + shift) : float4(0.0f);
        }
        w2v_store_split(y, col, p.J, j, v, cols);
    }
}
template [[host_name("w2v_conv0_gn_gelu_half4")]] kernel decltype(w2v_conv0_gn_gelu<half4>) w2v_conv0_gn_gelu<half4>;
template [[host_name("w2v_conv0_gn_gelu_float4")]] kernel decltype(w2v_conv0_gn_gelu<float4>) w2v_conv0_gn_gelu<float4>;

kernel void w2v_layernorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* pre_bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant LayerNormParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    device const float* xr = x + size_t(row) * p.C;
    device half* yr = y + size_t(row) * p.C;
    float s1 = 0.0f, s2 = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        float v = xr[c] + (p.has_bias ? pre_bias[c] : 0.0f);
        s1 += v; s2 += v * v;
    }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.C);
        s_mean = mean; s_inv = rsqrt(max(ts2 / float(p.C) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        float v = xr[c] + (p.has_bias ? pre_bias[c] : 0.0f);
        float o = (v - mean) * inv * ln_w[c] + ln_b[c];
        if (p.do_gelu) o = w2v_gelu(o);
        yr[c] = half(o);
    }
}

// Adds a bias to the first `cols` columns of an FP16 matrix, with GELU if asked. Grid: [cols / 4, rows].
kernel void w2v_bias_act_f16(
    device half4* y [[buffer(0)]],
    device const packed_float4* bias [[buffer(1)]],
    constant MatrixActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    device half4& at = y[size_t(gid.y) * (p.stride / 4) + gid.x];
    const float4 v = float4(at) + float4(bias[gid.x]);
    at = half4(p.gelu ? w2v_gelu(v) : v);
}

kernel void w2v_proj_bias_copy_f16(
    device float* res [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant BiasActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.N || m >= p.M) return;
    size_t idx = size_t(m) * p.N + c;
    float v = res[idx] + bias[c];
    res[idx] = v;
    out_f16[idx] = half(v);
}

kernel void w2v_pos_im2col_group_f16(
    device const half* src [[buffer(0)]],
    device half* col [[buffer(1)]],
    constant PosIm2ColParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int kc = int(gid.x), bt = int(gid.y);
    int KC = p.K * p.C_g;
    if (kc >= KC || bt >= p.B * p.T) return;
    int b = bt / p.T, t = bt - b * p.T;
    int k = kc / p.C_g, c = kc - k * p.C_g;
    int t_in = t + k - p.pad;
    half v = half(0.0f);
    if (t_in >= 0 && t_in < p.T) v = src[(size_t(b) * p.T + t_in) * p.D + p.g * p.C_g + c];
    col[size_t(bt) * KC + kc] = v;
}

kernel void w2v_scatter_pos_group_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PosScatterParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.C_g || m >= p.M) return;
    dst[size_t(m) * p.D + p.g * p.C_g + c] = src[size_t(m) * p.C_g + c];
}

// Grouped positional convolution of up to 128 taps through the spectrum: blocks of 256 points give 128 outputs each.
// The products per output fall from K * C_g to about 4 * C_g. FP32 throughout, the spectrum of the weights is FP16.
// A row is one block of one wave, and a product takes `tile` rows. Spectra are complex, [bin][group][rows][channel] with the 129
// bins of real signals: neighbouring channels come from one threadgroup, which then writes whole cache lines.
constant int POS_BINS = 129, POS_STEP = 128, POS_PAIRS = 8;
struct PosFftParams { int B, T, D, C_g, K, G, tiles, tile, row0; };

static inline size_t w2v_pos_at(constant PosFftParams& p, int f, int c, int row) {
    const int g = c / p.C_g;
    return ((size_t(f) * p.G + g) * p.tiles * p.tile + row) * p.C_g + (c - g * p.C_g);
}

static inline float2 w2v_cmul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

static inline void w2v_fft4(thread float2& a, thread float2& b, thread float2& c, thread float2& d) {
    const float2 s0 = a + c, d0 = a - c, s1 = b + d, e = b - d, d1 = float2(e.y, -e.x);
    a = s0 + s1; b = d0 + d1; c = s0 - s1; d = d0 - d1;
}

// 16 points in place. Value k of the result is at w2v_at16(k). tw[n] = exp(-2 pi i n / 256).
static inline int w2v_at16(int k) { return (k & 3) * 4 + (k >> 2); }
static inline void w2v_fft16(thread float2* v, constant float2* tw) {
    _Pragma("unroll") for (int b = 0; b < 4; ++b) w2v_fft4(v[b], v[4 + b], v[8 + b], v[12 + b]);
    _Pragma("unroll") for (int c = 1; c < 4; ++c)
        _Pragma("unroll") for (int b = 1; b < 4; ++b) v[4 * c + b] = w2v_cmul(v[4 * c + b], tw[16 * b * c]);
    _Pragma("unroll") for (int c = 0; c < 4; ++c) w2v_fft4(v[4 * c], v[4 * c + 1], v[4 * c + 2], v[4 * c + 3]);
}

// Weights of one group, [C_out][tap][C_in], to [bin][group][C_in][C_out / 4][re, im][4]: sum of w[k] exp(2 pi i f k / 256).
kernel void w2v_pos_spectrum(
    device const char* weights [[buffer(0)]],
    device half* H [[buffer(1)]],
    constant PosFftParams& p [[buffer(2)]],
    constant float2* tw [[buffer(3)]],
    constant ulong* w_off [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int ci = int(gid.x) % p.C_g, co = int(gid.x) / p.C_g, g = int(gid.y), f = int(gid.z);
    device const half* w = reinterpret_cast<device const half*>(weights + w_off[g]) + size_t(co) * p.K * p.C_g + ci;
    float2 sum = float2(0.0f);
    for (int k = 0; k < p.K; ++k) sum = fma(float2(float(w[size_t(k) * p.C_g])), tw[(f * k) & 255], sum);
    device half* h = H + ((size_t(f) * p.G + g) * p.C_g + ci) * 2 * p.C_g + co / 4 * 8 + co % 4;
    h[0] = half(sum.x);
    h[4] = half(-sum.y);
}

// Two real channels are one complex signal. Grid: [D / 16, rows], 128 threads: 8 pairs of channels with 16 threads each.
kernel void w2v_pos_fft(
    device const float* x [[buffer(0)]],  // [B, T, D]
    device float2* U [[buffer(1)]],
    constant PosFftParams& p [[buffer(2)]],
    constant float2* tw [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int row = p.row0 + int(bid.y), blocks = (p.T + POS_STEP - 1) / POS_STEP, b = row / blocks;
    const int t0 = (row - b * blocks) * POS_STEP - p.K / 2, c0 = int(bid.x) * 2 * POS_PAIRS;
    const int pair = int(tid) >> 4, i = int(tid) & 15;
    threadgroup float2 z[POS_PAIRS * 256];
    threadgroup float2* zp = z + pair * 256;
    device const float* xc = x + size_t(b) * p.T * p.D + c0 + pair * 2;
    float2 v[16];
    _Pragma("unroll") for (int a = 0; a < 16; ++a) {
        const int t = t0 + 16 * a + i;
        v[a] = (t >= 0 && t < p.T) ? float2(*(device const packed_float2*)(xc + size_t(t) * p.D)) : float2(0.0f);
    }
    w2v_fft16(v, tw);
    _Pragma("unroll") for (int c = 0; c < 16; ++c) zp[16 * c + i] = w2v_cmul(v[w2v_at16(c)], tw[(i * c) & 255]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll") for (int c = 0; c < 16; ++c) v[c] = zp[16 * i + c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    w2v_fft16(v, tw);
    // Bin f is at 16 * (f % 16) + f / 16.
    _Pragma("unroll") for (int d = 0; d < 16; ++d) zp[16 * i + d] = v[w2v_at16(d)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int n = int(tid); n < POS_BINS * POS_PAIRS; n += 16 * POS_PAIRS) {
        const int f = n / POS_PAIRS, m = (256 - f) & 255, q = n % POS_PAIRS, c = c0 + 2 * q;
        const float2 a = z[q * 256 + 16 * (f & 15) + (f >> 4)], e = z[q * 256 + 16 * (m & 15) + (m >> 4)];
        const size_t at = w2v_pos_at(p, f, c, int(bid.y));
        *(device float4*)(U + at) = 0.5f * float4(a.x + e.x, a.y - e.y, a.y + e.y, e.x - a.x);
    }
}

// Y[row] = U[row] * H for each bin and group. A thread takes R rows and four channels. Grid: [C_g / 4, G * tiles, 129].
template <int R>
kernel void w2v_pos_product(
    device const float2* U [[buffer(0)]],
    device const half4* H [[buffer(1)]],
    constant PosFftParams& p [[buffer(2)]],
    device float2* Y [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    const int S = p.C_g, c4 = int(gid.x), g = int(gid.y) / p.tiles, i = int(gid.y) % p.tiles;
    const size_t at = size_t(gid.z) * p.G + g, tile = (at * p.tiles + i) * S * R;
    device const float2* u = U + tile;
    device const half4* h = H + at * S * (S / 2) + 2 * c4;
    float4 re[R], im[R];
    _Pragma("unroll") for (int r = 0; r < R; ++r) re[r] = im[r] = float4(0.0f);
    for (int c = 0; c < S; c += 2, u += 2, h += S) {
        const float4 a = float4(h[0]), b = float4(h[1]), a1 = float4(h[S / 2]), b1 = float4(h[S / 2 + 1]);
        _Pragma("unroll") for (int r = 0; r < R; ++r) {
            const float4 v = *(device const float4*)(u + r * S);
            re[r] = fma(v.z, a1, fma(-v.w, b1, fma(v.x, a, fma(-v.y, b, re[r]))));
            im[r] = fma(v.z, b1, fma(v.w, a1, fma(v.x, b, fma(v.y, a, im[r]))));
        }
    }
    device float4* y = (device float4*)(Y + tile + c4 * 4);
    _Pragma("unroll") for (int r = 0; r < R; ++r) {
        y[r * (S / 2)] = float4(re[r].x, im[r].x, re[r].y, im[r].y);
        y[r * (S / 2) + 1] = float4(re[r].z, im[r].z, re[r].w, im[r].w);
    }
}
template [[host_name("w2v_pos_product_2")]] kernel decltype(w2v_pos_product<2>) w2v_pos_product<2>;
template [[host_name("w2v_pos_product_8")]] kernel decltype(w2v_pos_product<8>) w2v_pos_product<8>;

// The way back, through the same transform with the parts swapped. Grid as in w2v_pos_fft.
kernel void w2v_pos_ifft(
    device const float2* U [[buffer(0)]],
    device float* y [[buffer(1)]],  // [B, T, D]
    constant PosFftParams& p [[buffer(2)]],
    constant float2* tw [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int row = p.row0 + int(bid.y), blocks = (p.T + POS_STEP - 1) / POS_STEP, b = row / blocks;
    const int t0 = (row - b * blocks) * POS_STEP;
    const int pair = int(tid) >> 4, i = int(tid) & 15, c0 = int(bid.x) * 2 * POS_PAIRS + pair * 2;
    threadgroup float2 z[POS_PAIRS * 256];
    threadgroup float2* zp = z + pair * 256;
    float2 v[16];
    _Pragma("unroll") for (int a = 0; a < 16; ++a) {
        const int f = 16 * a + i, m = f < POS_BINS ? f : 256 - f;
        const size_t at = w2v_pos_at(p, m, c0, int(bid.y));
        const float s = f < POS_BINS ? 1.0f : -1.0f;
        const float4 u = *(device const float4*)(U + at);
        v[a] = float2(s * u.y + u.z, u.x - s * u.w);
    }
    w2v_fft16(v, tw);
    _Pragma("unroll") for (int c = 0; c < 16; ++c) zp[16 * c + i] = w2v_cmul(v[w2v_at16(c)], tw[(i * c) & 255]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    _Pragma("unroll") for (int c = 0; c < 16; ++c) v[c] = zp[16 * i + c];
    w2v_fft16(v, tw);
    device float* out = y + size_t(b) * p.T * p.D + c0;
    _Pragma("unroll") for (int d = 0; d < POS_STEP / 16; ++d) {
        const int t = t0 + i + 16 * d;
        if (t < p.T) *(device packed_float2*)(out + size_t(t) * p.D) = v[w2v_at16(d)].yx * (1.0f / 256.0f);
    }
}

kernel void w2v_pos_gelu_res_ln(
    device float* res [[buffer(0)]],
    device const float* pos_out [[buffer(1)]],
    device const float* pos_b [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device const float* ln_b [[buffer(4)]],
    device half* xnorm [[buffer(5)]],
    constant PosMergeParams& p [[buffer(6)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    size_t base = size_t(row) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float v = res[base + d] + w2v_gelu(pos_out[base + d] + pos_b[d]);
        res[base + d] = v;
        s1 += v; s2 += v * v;
    }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.D);
        s_mean = mean; s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float o = (res[base + d] - mean) * inv * ln_w[d] + ln_b[d];
        if (!p.is_pre_ln) res[base + d] = o;
        xnorm[base + d] = half(o);
    }
}

kernel void w2v_wavlm_rel_bias_1d(
    device const float* rel_embed [[buffer(0)]],
    device float* rel_bias_1d [[buffer(1)]],
    constant RelBias1DParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int idx = int(gid.x), h = int(gid.y);
    int span = 2 * p.T - 1;
    if (idx >= span || h >= p.H) return;
    int diff = idx - (p.T - 1);
    int half_b = p.num_buckets >> 1;
    int bucket = (diff > 0) ? half_b : 0;
    int abs_d = diff < 0 ? -diff : diff;
    int max_exact = half_b >> 1;
    if (abs_d < max_exact) {
        bucket += abs_d;
    } else {
        float val = log(float(abs_d) / float(max_exact)) /
                    log(float(p.max_distance) / float(max_exact)) *
                    float(half_b - max_exact);
        int large_b = max_exact + int(val);
        if (large_b >= half_b) large_b = half_b - 1;
        bucket += large_b;
    }
    rel_bias_1d[size_t(h) * span + idx] = rel_embed[size_t(bucket) * p.H + h];
}

kernel void w2v_wavlm_gate_f32(
    device const half* xnorm [[buffer(0)]],
    device const float* gru_w [[buffer(1)]],
    device const float* gru_b [[buffer(2)]],
    device const float* gru_const [[buffer(3)]],
    device float* gate_out [[buffer(4)]],
    constant WavLMGateParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int t = int(bid.x), bh = int(bid.y);
    if (t >= p.T || bh >= p.B * p.H) return;
    int b = bh / p.H, h = bh - b * p.H;
    device const half* x = xnorm + (size_t(b) * p.T + t) * (p.H * p.Dh) + h * p.Dh;
    float sum_a = 0.0f, sum_b = 0.0f;
    for (int d = int(tid); d < p.Dh; d += 32) {
        float xv = float(x[d]);
        float wa = gru_w[0 * p.Dh + d] + gru_w[1 * p.Dh + d] + gru_w[2 * p.Dh + d] + gru_w[3 * p.Dh + d];
        float wb = gru_w[4 * p.Dh + d] + gru_w[5 * p.Dh + d] + gru_w[6 * p.Dh + d] + gru_w[7 * p.Dh + d];
        sum_a = fma(xv, wa, sum_a);
        sum_b = fma(xv, wb, sum_b);
    }
    sum_a = simd_sum(sum_a); sum_b = simd_sum(sum_b);
    if (tid == 0) {
        sum_a += gru_b[0] + gru_b[1] + gru_b[2] + gru_b[3];
        sum_b += gru_b[4] + gru_b[5] + gru_b[6] + gru_b[7];
        float ga = w2v_sigmoid(sum_a), gb = w2v_sigmoid(sum_b);
        gate_out[size_t(bh) * p.T + t] = ga * (gb * gru_const[h] - 1.0f) + 2.0f;
    }
}

kernel void w2v_flash_attn_f16(
    device const half* QKV [[buffer(0)]],
    device const float* qkv_bias [[buffer(1)]],
    device const float* rel_bias_1d [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant W2VAttnParams& p [[buffer(5)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int q_row = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (q_row >= p.T || h >= p.H || b >= p.B) return;
    int D = p.H * p.Dh, stride = 3 * D, h_off = h * p.Dh;
    size_t base = size_t(b) * p.T * stride;

    threadgroup float s_q[256], s_acc[256];
    for (int d = int(tid); d < p.Dh; d += 32) {
        s_q[d] = (float(QKV[base + size_t(q_row) * stride + h_off + d]) + qkv_bias[h_off + d]) * p.scale;
        s_acc[d] = 0.0f;
    }
    float g_val = p.has_rel_pos ? gate[(size_t(b) * p.H + h) * p.T + q_row] : 0.0f;
    device const float* rb_h = p.has_rel_pos ? (rel_bias_1d + size_t(h) * (2 * p.T - 1)) : nullptr;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int j = 0; j < p.T; ++j) {
        size_t ro = base + size_t(j) * stride + h_off;
        float dp = 0.0f;
        for (int d = int(tid); d < p.Dh; d += 32) {
            float kv = float(QKV[ro + D + d]) + qkv_bias[D + h_off + d];
            dp = fma(s_q[d], kv, dp);
        }
        float sc = simd_sum(dp);
        if (p.has_rel_pos) sc += g_val * rb_h[j - q_row + (p.T - 1)];
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int d = int(tid); d < p.Dh; d += 32) {
            float vv = float(QKV[ro + 2 * D + d]) + qkv_bias[2 * D + h_off + d];
            s_acc[d] = fma(w, vv, s_acc[d] * alpha);
        }
    }
    float inv_l = 1.0f / max(l_i, 1e-20f);
    for (int d = int(tid); d < p.Dh; d += 32) {
        Out[(size_t(b) * p.T + q_row) * D + h_off + d] = half(s_acc[d] * inv_l);
    }
}

kernel void w2v_res_bias_post_ln(
    device float* res [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* xnorm [[buffer(4)]],
    constant W2VResLnParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    size_t base = size_t(row) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float v = res[base + d] + bias[d];
        res[base + d] = v;
        s1 += v; s2 += v * v;
    }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.D);
        s_mean = mean; s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float o = (res[base + d] - mean) * inv * ln_w[d] + ln_b[d];
        res[base + d] = o;
        if (p.do_ln) xnorm[base + d] = half(o);
    }
}

kernel void w2v_res_bias_pre_ln(
    device float* res [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* xnorm [[buffer(4)]],
    constant W2VResLnParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    size_t base = size_t(row) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        float v = res[base + d] + bias[d];
        res[base + d] = v;
        if (p.do_ln) { s1 += v; s2 += v * v; }
    }
    if (!p.do_ln) return;
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.D);
        s_mean = mean; s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int d = int(tid); d < p.D; d += int(tpg)) {
        xnorm[base + d] = half((res[base + d] - mean) * inv * ln_w[d] + ln_b[d]);
    }
}

kernel void w2v_slice_bias_f32(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant SliceBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int n = int(gid.x), m = int(gid.y);
    if (n >= p.N || m >= p.M) return;
    dst[size_t(m) * p.N + n] = src[size_t(m) * p.N_pad + n] + (p.has_bias ? bias[n] : 0.0f);
}
