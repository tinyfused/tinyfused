// SPDX-License-Identifier: MIT
// tinyfused bare-Metal phonon_tts kernels (gradium/phonon-31m-en: flow LM + 1-step LSD head + Mimi decoder).
//
// Data layout: every activation is FP32, time-major [rows, channels]. Weights are FP16 (GEMM/GEMV),
// group-32 int8 (Q8 GEMV) or the 12-bit BF12 planes packed on device from FP16.
//
// One GEMM serves the flow-LM prefill, the Mimi transformer and every SEANet convolution: a causal
// Conv1d(k) reads A[m, kk] = act(X[m * lda + kk]) with lda = Cin and K = k * Cin (k consecutive rows),
// a causal ConvTranspose1d(k = 2s) reads the rows [x(t - 1), x(t)] (K = 2 * Cin) and writes s output
// rows per input row. Streaming keeps `hist` raw history rows in front of each layer input.
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Shared math
// ---------------------------------------------------------------------------
inline float ph_erf(float x) {
    // Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7)
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float r = 1.0f - poly * exp(-a * a);
    return x >= 0.0f ? r : -r;
}
inline float ph_gelu(float x) { return 0.5f * x * (1.0f + ph_erf(x * 0.70710678118654752f)); }
inline float ph_silu(float x) { return x / (1.0f + exp(-x)); }
inline float ph_elu(float x) { return x > 0.0f ? x : (exp(x) - 1.0f); }

constant int ACT_GELU = 1;  // act_out 0 = none
constant int ACT_SILU = 2;

struct GemmP {
    int M, N, K;
    int lda;        // A row stride (elements); lda < K reads overlapping rows (causal conv)
    int ldy;        // Y row stride
    int ldr;        // residual row stride
    int act_in;     // 1: ELU applied to A on load
    int act_out;    // ACT_*
    int has_bias;
    int has_res;    // Y = R + scale * v
    int has_scale;
    int kchunk;     // split-K: threadgroup z sums k in [z * kchunk, (z + 1) * kchunk)
    int splits;     // 1: epilogue in place; > 1: raw partials to part[z][M][N], ph_gemm_reduce applies it
    int pad0;
};

// v = act(acc + bias); Y = has_res ? R + scale * v : v
inline void ph_store(float acc, int m, int n, constant GemmP& p,
                     device const float* bias, device const float* R, device const float* scale, device float* Y) {
    float v = acc + (p.has_bias ? bias[n] : 0.0f);
    if (p.act_out == ACT_GELU) v = ph_gelu(v);
    else if (p.act_out == ACT_SILU) v = ph_silu(v);
    if (p.has_res) v = R[(size_t)m * p.ldr + n] + (p.has_scale ? scale[n] : 1.0f) * v;
    Y[(size_t)m * p.ldy + n] = v;
}

// ---------------------------------------------------------------------------
// 1. Tiled GEMM: Y[M, N] = epi(act_in(A)[M, K] x W[N, K]^T), 32x32x32 tiles, 4 simdgroups x (16x16).
//    Split-K over threadgroup z; the chunk depends on K only, so a Mimi chunk of F frames sums every
//    output element in the same order for any F.
// ---------------------------------------------------------------------------
constant int GT = 32;
constant int GPAD = 4;

kernel void ph_gemm(
    device const float* A     [[buffer(0)]],
    device const half*  W     [[buffer(1)]],
    device const float* bias  [[buffer(2)]],
    device const float* R     [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device float*       Y     [[buffer(5)]],
    constant GemmP& p         [[buffer(6)]],
    device float*       part  [[buffer(7)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[GT][GT + GPAD];
    threadgroup float Ws[GT][GT + GPAD];
    const int m0 = int(tg.y) * GT;
    const int n0 = int(tg.x) * GT;
    const int sr = int(sg >> 1) * 16;  // simdgroup row offset in tile
    const int sc = int(sg & 1) * 16;   // simdgroup col offset in tile

    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int kb = int(tg.z) * p.kchunk, ke = min(p.K, kb + p.kchunk);
    for (int k0 = kb; k0 < ke; k0 += GT) {
        for (int e = int(tid); e < GT * GT; e += 128) {
            int r = e / GT, c = e % GT;
            int gm = m0 + r, gk = k0 + c, gn = n0 + r;
            float a = 0.0f;
            if (gm < p.M && gk < ke) {
                a = A[(size_t)gm * p.lda + gk];
                if (p.act_in) a = ph_elu(a);
            }
            As[r][c] = a;
            Ws[r][c] = (gn < p.N && gk < ke) ? float(W[(size_t)gn * p.K + gk]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < GT; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sr][kk], GT + GPAD);
            simdgroup_load(a1, &As[sr + 8][kk], GT + GPAD);
            simdgroup_load(b0, &Ws[sc][kk], GT + GPAD, ulong2(0, 0), true);
            simdgroup_load(b1, &Ws[sc + 8][kk], GT + GPAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], &As[sr + 8 * i][sc + 8 * j], GT + GPAD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(tid); e < GT * GT; e += 128) {
        int r = e / GT, c = e % GT;
        int gm = m0 + r, gn = n0 + c;
        if (gm >= p.M || gn >= p.N) continue;
        if (p.splits == 1)
            ph_store(As[r][c], gm, gn, p, bias, R, scale, Y);
        else
            part[((size_t)tg.z * p.M + gm) * p.N + gn] = As[r][c];
    }
}

// Sums the split-K partials in split order and applies the epilogue
kernel void ph_gemm_reduce(
    device const float* part  [[buffer(0)]],
    device const float* bias  [[buffer(2)]],
    device const float* R     [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device float*       Y     [[buffer(5)]],
    constant GemmP& p         [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    const size_t mn = (size_t)p.M * p.N;
    if ((size_t)i >= mn) return;
    float acc = part[i];
    for (int z = 1; z < p.splits; ++z) acc += part[(size_t)z * mn + i];
    ph_store(acc, int(i) / p.N, int(i) % p.N, p, bias, R, scale, Y);
}

// ---------------------------------------------------------------------------
// 2. GEMV (M = 1): 4 simdgroups x 2 rows per threadgroup
// ---------------------------------------------------------------------------
kernel void ph_gemv_f16(
    device const float* X     [[buffer(0)]],
    device const half*  W     [[buffer(1)]],
    device const float* bias  [[buffer(2)]],
    device const float* R     [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device float*       Y     [[buffer(5)]],
    constant GemmP& p         [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int n0 = int(tg) * 8 + int(sg) * 2;
    if (n0 >= p.N) return;
    bool two = n0 + 1 < p.N;
    device const half* w0 = W + (size_t)n0 * p.K;
    device const half* w1 = two ? w0 + p.K : w0;
    float a0 = 0.0f, a1 = 0.0f;
    int k8 = p.K & ~7;
    for (int k = int(lane) * 8; k < k8; k += 256) {
        float4 xl = *(device const float4*)(X + k);
        float4 xh = *(device const float4*)(X + k + 4);
        half4 wl0 = *(device const half4*)(w0 + k), wh0 = *(device const half4*)(w0 + k + 4);
        half4 wl1 = *(device const half4*)(w1 + k), wh1 = *(device const half4*)(w1 + k + 4);
        a0 += dot(float4(wl0), xl) + dot(float4(wh0), xh);
        a1 += dot(float4(wl1), xl) + dot(float4(wh1), xh);
    }
    for (int k = k8 + int(lane); k < p.K; k += 32) {
        a0 += float(w0[k]) * X[k];
        a1 += float(w1[k]) * X[k];
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        ph_store(a0, 0, n0, p, bias, R, scale, Y);
        if (two) ph_store(a1, 0, n0 + 1, p, bias, R, scale, Y);
    }
}

// Q8_g32: int8 [N, K] + half scales [N, K / 32]
kernel void ph_gemv_q8(
    device const float* X     [[buffer(0)]],
    device const char*  Wq    [[buffer(1)]],
    device const float* bias  [[buffer(2)]],
    device const float* R     [[buffer(3)]],
    device const float* scale [[buffer(4)]],
    device float*       Y     [[buffer(5)]],
    constant GemmP& p         [[buffer(6)]],
    device const half*  Ws    [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int n0 = int(tg) * 8 + int(sg) * 2;
    if (n0 >= p.N) return;
    bool two = n0 + 1 < p.N;
    int G = p.K >> 5;
    device const char* q0 = Wq + (size_t)n0 * p.K;
    device const char* q1 = two ? q0 + p.K : q0;
    device const half* s0 = Ws + (size_t)n0 * G;
    device const half* s1 = two ? s0 + G : s0;
    float a0 = 0.0f, a1 = 0.0f;
    // each lane takes 16 contiguous weights (half a group) per pass
    for (int k = int(lane) * 16; k < p.K; k += 512) {
        int g = k >> 5;
        float4 x0 = *(device const float4*)(X + k), x1 = *(device const float4*)(X + k + 4);
        float4 x2 = *(device const float4*)(X + k + 8), x3 = *(device const float4*)(X + k + 12);
        char4 c0 = *(device const char4*)(q0 + k), c1 = *(device const char4*)(q0 + k + 4);
        char4 c2 = *(device const char4*)(q0 + k + 8), c3 = *(device const char4*)(q0 + k + 12);
        a0 += float(s0[g]) * (dot(float4(c0), x0) + dot(float4(c1), x1) + dot(float4(c2), x2) + dot(float4(c3), x3));
        char4 e0 = *(device const char4*)(q1 + k), e1 = *(device const char4*)(q1 + k + 4);
        char4 e2 = *(device const char4*)(q1 + k + 8), e3 = *(device const char4*)(q1 + k + 12);
        a1 += float(s1[g]) * (dot(float4(e0), x0) + dot(float4(e1), x1) + dot(float4(e2), x2) + dot(float4(e3), x3));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        ph_store(a0, 0, n0, p, bias, R, scale, Y);
        if (two) ph_store(a1, 0, n0 + 1, p, bias, R, scale, Y);
    }
}

// BF12 planes: hi8 [N, K] (sign + 7-bit exp/mantissa head) + lo4 [N, K / 2]; outliers in CSR escapes
inline float4 ph_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h = ushort4(hi);
    ushort4 nib = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

kernel void ph_gemv_bf12(
    device const float*  X       [[buffer(0)]],
    device const uchar*  Wh      [[buffer(1)]],
    device const float*  bias    [[buffer(2)]],
    device const float*  R       [[buffer(3)]],
    device const float*  scale   [[buffer(4)]],
    device float*        Y       [[buffer(5)]],
    constant GemmP& p            [[buffer(6)]],
    device const uchar*  Wl      [[buffer(7)]],
    device const int*    esc_ptr [[buffer(8)]],
    device const ushort* esc_col [[buffer(9)]],
    device const half*   esc_val [[buffer(10)]],
    constant int& n_esc          [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int n0 = int(tg) * 8 + int(sg) * 2;
    if (n0 >= p.N) return;
    bool two = n0 + 1 < p.N;
    int K2 = p.K >> 1;
    device const uchar* h0 = Wh + (size_t)n0 * p.K;
    device const uchar* l0 = Wl + (size_t)n0 * K2;
    device const uchar* h1 = two ? h0 + p.K : h0;
    device const uchar* l1 = two ? l0 + K2 : l0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane) * 8; k < p.K; k += 256) {
        float4 xl = *(device const float4*)(X + k), xh = *(device const float4*)(X + k + 4);
        uint2 hv0 = *(device const uint2*)(h0 + k);
        uint lv0 = *(device const uint*)(l0 + (k >> 1));
        a0 += dot(ph_unpack_bf12_x4(as_type<uchar4>(hv0.x), ushort(lv0 & 0xFFFFu)), xl)
            + dot(ph_unpack_bf12_x4(as_type<uchar4>(hv0.y), ushort(lv0 >> 16)), xh);
        uint2 hv1 = *(device const uint2*)(h1 + k);
        uint lv1 = *(device const uint*)(l1 + (k >> 1));
        a1 += dot(ph_unpack_bf12_x4(as_type<uchar4>(hv1.x), ushort(lv1 & 0xFFFFu)), xl)
            + dot(ph_unpack_bf12_x4(as_type<uchar4>(hv1.y), ushort(lv1 >> 16)), xh);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0) {
        if (n_esc != 0) {
            for (int e = esc_ptr[n0]; e < esc_ptr[n0 + 1]; ++e) a0 += float(esc_val[e]) * X[esc_col[e]];
            if (two)
                for (int e = esc_ptr[n0 + 1]; e < esc_ptr[n0 + 2]; ++e) a1 += float(esc_val[e]) * X[esc_col[e]];
        }
        ph_store(a0, 0, n0, p, bias, R, scale, Y);
        if (two) ph_store(a1, 0, n0 + 1, p, bias, R, scale, Y);
    }
}

// Device BF12 packer (parameter and escape layout of tfmetal::pack_bf12_pool)
struct Bf12PackParams { int N, K, esc_cap, pad0; };
struct Bf12RawEsc { int row; ushort col; ushort val_bits; };

inline void ph_bf12_one(ushort bits, int row, ushort col, device atomic_uint* cnt, device Bf12RawEsc* raw,
                        int cap, thread uchar& hi, thread uchar& lo) {
    uint h32 = uint(bits);
    uint e = (h32 >> 10) & 0x1Fu;
    uint hr = (h32 + 3u + ((h32 >> 3) & 1u)) & ~7u;  // round mantissa 10 -> 7 bits, ties to even
    if (e >= 16u || ((hr >> 10) & 0x1Fu) >= 16u) {
        uint slot = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
        if (int(slot) < cap) raw[slot] = Bf12RawEsc{row, col, ushort(bits)};
        hi = 0u;
        lo = 0u;
    } else {
        hi = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
        lo = uchar((hr >> 3) & 0xFu);
    }
}

kernel void ph_pack_bf12(
    device const ushort* src     [[buffer(0)]],
    device uchar*        hi8     [[buffer(1)]],
    device uchar*        lo4     [[buffer(2)]],
    device atomic_uint*  esc_cnt [[buffer(3)]],
    device Bf12RawEsc*   esc_raw [[buffer(4)]],
    constant Bf12PackParams& p   [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    if (gid >= uint(p.N) * uint(K2)) return;
    int row = int(gid) / K2;
    int col = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);
    uchar hi0, lo0, hi1, lo1;
    ph_bf12_one(w.x, row, ushort(col), esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    ph_bf12_one(w.y, row, ushort(col + 1), esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    hi8[(size_t)gid * 2] = hi0;
    hi8[(size_t)gid * 2 + 1] = hi1;
    lo4[gid] = uchar(lo0 | (lo1 << 4));
}

// ---------------------------------------------------------------------------
// 3. LayerNorm over rows, optional affine and adaLN modulation: y = (LN(x) * w + b) * (1 + scale) + shift
// ---------------------------------------------------------------------------
struct LnP { int M, D, ldx, ldy; float eps; int has_affine; int has_mod; int pad0; };

kernel void ph_layernorm(
    device const float* X     [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device const float* b     [[buffer(2)]],
    device const float* shift [[buffer(3)]],
    device const float* scl   [[buffer(4)]],
    device float*       Y     [[buffer(5)]],
    constant LnP& p           [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float red[4];
    device const float* x = X + (size_t)row * p.ldx;
    float s = 0.0f;
    for (int i = int(tid); i < p.D; i += 128) s += x[i];
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (red[0] + red[1] + red[2] + red[3]) / float(p.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = 0.0f;
    for (int i = int(tid); i < p.D; i += 128) { float d = x[i] - mean; v += d * d; }
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = rsqrt((red[0] + red[1] + red[2] + red[3]) / float(p.D) + p.eps);
    device float* y = Y + (size_t)row * p.ldy;
    for (int i = int(tid); i < p.D; i += 128) {
        float t = (x[i] - mean) * rstd;
        if (p.has_affine) t = t * w[i] + b[i];
        if (p.has_mod) t = t * (1.0f + scl[i]) + shift[i];
        y[i] = t;
    }
}

// ---------------------------------------------------------------------------
// 4. Interleaved RoPE on q/k rows of a fused QKV buffer + K/V cache write (slot = pos % cap)
// ---------------------------------------------------------------------------
struct RopeP { int M, D, pos0, cap; };

kernel void ph_rope_kv(
    device float*       QKV  [[buffer(0)]],
    device float*       Kc   [[buffer(1)]],
    device float*       Vc   [[buffer(2)]],
    device const float* invf [[buffer(3)]],  // [32] inverse frequencies
    constant RopeP& p        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int i = int(gid.x);  // pair index in [0, D / 2)
    int m = int(gid.y);
    if (m >= p.M || i >= p.D / 2) return;
    int pos = p.pos0 + m;
    float ang = float(pos) * invf[i & 31];
    float c = precise::cos(ang), s = precise::sin(ang);
    device float* row = QKV + (size_t)m * 3 * p.D;
    float2 q = float2(row[2 * i], row[2 * i + 1]);
    float2 k = float2(row[p.D + 2 * i], row[p.D + 2 * i + 1]);
    row[2 * i] = q.x * c - q.y * s;
    row[2 * i + 1] = q.x * s + q.y * c;
    size_t slot = (size_t)(pos % p.cap) * p.D;
    Kc[slot + 2 * i] = k.x * c - k.y * s;
    Kc[slot + 2 * i + 1] = k.x * s + k.y * c;
    Vc[slot + 2 * i] = row[2 * p.D + 2 * i];
    Vc[slot + 2 * i + 1] = row[2 * p.D + 2 * i + 1];
}

// ---------------------------------------------------------------------------
// 5. Causal (optionally windowed) attention, Dh = 64: one threadgroup of ATTN_SG simdgroups per
//    (query, head). Simdgroups take 32-key tiles round-robin (lane = key for scores, lane = 2 output dims
//    for values; the value tile is loaded before the scores so both loads overlap) and merge their online
//    softmax states in threadgroup memory in fixed simdgroup order.
// ---------------------------------------------------------------------------
struct AttnP { int M, D, H, pos0, cap, window; float scale; int pad0; };
#define ATTN_SG 8

[[max_total_threads_per_threadgroup(32 * ATTN_SG)]] kernel void ph_attn(
    device const float* QKV [[buffer(0)]],
    device const float* Kc  [[buffer(1)]],
    device const float* Vc  [[buffer(2)]],
    device float*       O   [[buffer(3)]],
    constant AttnP& p       [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float wm[ATTN_SG], wl[ATTN_SG];
    threadgroup float2 wacc[ATTN_SG][32];
    const int m = int(tg) / p.H, h = int(tg) % p.H;
    const int pos = p.pos0 + m;
    const int lo = p.window > 0 ? max(0, pos - p.window + 1) : 0;
    device const float* q = QKV + (size_t)m * 3 * p.D + h * 64;
    float4 qv[16];
    for (int d = 0; d < 16; ++d) qv[d] = *(device const float4*)(q + 4 * d) * p.scale;
    float mx = -INFINITY, l = 0.0f;
    float2 acc = float2(0.0f);
    for (int k0 = lo + int(sg) * 32; k0 <= pos; k0 += 32 * ATTN_SG) {
        float2 vt[32];
        for (int j = 0; j < 32; ++j) {
            const int kj = min(k0 + j, pos);  // keys past pos read the row of pos and get weight 0
            vt[j] = *(device const float2*)(Vc + (size_t)(kj % p.cap) * p.D + h * 64 + 2 * lane);
        }
        const int key = k0 + int(lane);
        const bool ok = key <= pos;
        float s = -INFINITY;
        if (ok) {
            device const float* kr = Kc + (size_t)(key % p.cap) * p.D + h * 64;
            float t = 0.0f;
            for (int d = 0; d < 16; ++d) t += dot(qv[d], *(device const float4*)(kr + 4 * d));
            s = t;
        }
        const float nm = max(mx, simd_max(s));
        const float corr = exp(mx - nm);
        const float pr = ok ? exp(s - nm) : 0.0f;
        l = l * corr + simd_sum(pr);
        acc *= corr;
        for (int j = 0; j < 32; ++j) acc += simd_shuffle(pr, ushort(j)) * vt[j];
        mx = nm;
    }
    if (lane == 0) {
        wm[sg] = mx;
        wl[sg] = l;
    }
    wacc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float gm = wm[0];
        for (int w = 1; w < ATTN_SG; ++w) gm = max(gm, wm[w]);
        float2 num = float2(0.0f);
        float den = 0.0f;
        for (int w = 0; w < ATTN_SG; ++w) {
            const float c = wl[w] > 0.0f ? exp(wm[w] - gm) : 0.0f;
            num += c * wacc[w][tid];
            den += c * wl[w];
        }
        *(device float2*)(O + (size_t)m * p.D + h * 64 + 2 * tid) = num / den;
    }
}

// ---------------------------------------------------------------------------
// 6. Prompt assembly: text embedding rows (FP16 table) and the BOS row
// ---------------------------------------------------------------------------
struct EmbedP { int n_text, D, row0, vocab; };

kernel void ph_embed_prompt(
    device const int*   ids [[buffer(0)]],
    device const half*  emb [[buffer(1)]],
    device const float* bos [[buffer(2)]],
    device float*       X   [[buffer(3)]],
    constant EmbedP& p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), r = int(gid.y);
    if (d >= p.D || r > p.n_text) return;
    float v;
    if (r < p.n_text) {
        int id = clamp(ids[r], 0, p.vocab - 1);
        v = float(emb[(size_t)id * p.D + d]);
    } else {
        v = bos[d];
    }
    X[(size_t)(p.row0 + r) * p.D + d] = v;
}

// ---------------------------------------------------------------------------
// 7. Small vector kernels: EOS logit, latent denormalisation
// ---------------------------------------------------------------------------
kernel void ph_eos(
    device const float* h [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]], constant int& D [[buffer(4)]], uint lane [[thread_index_in_simdgroup]])
{
    float s = 0.0f;
    for (int i = int(lane); i < D; i += 32) s += h[i] * w[i];
    s = simd_sum(s);
    if (lane == 0) out[0] = s + b[0];
}

kernel void ph_denorm(
    device const float* x [[buffer(0)]], device const float* std_ [[buffer(1)]], device const float* mean [[buffer(2)]],
    device float* y [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if (int(i) < n) y[i] = x[i] * std_[i % 32] + mean[i % 32];
}

// ---------------------------------------------------------------------------
// 8. Mimi input: latent projection (1x1 conv) + depthwise ConvTranspose1d(k = 2S, stride S)
//    out[f * S + j, c] = up[c, j] * proj(f)[c] + up[c, j + S] * proj(f - 1)[c]; f = -1 is the history latent
// ---------------------------------------------------------------------------
struct MimiInP { int F, C, L, S; };

kernel void ph_mimi_in(
    device const float* den  [[buffer(0)]],  // [F, L] denormalised latents
    device const float* hist [[buffer(1)]],  // [L] previous latent
    device const float* Wp   [[buffer(2)]],  // [C, L]
    device const float* up   [[buffer(3)]],  // [C, 2S]
    device float*       Y    [[buffer(4)]],  // [F * S, C]
    constant MimiInP& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), t = int(gid.y);
    if (c >= p.C || t >= p.F * p.S) return;
    int f = t / p.S, j = t % p.S;
    device const float* cur = den + (size_t)f * p.L;
    device const float* prev = f > 0 ? den + (size_t)(f - 1) * p.L : hist;
    device const float* wr = Wp + (size_t)c * p.L;
    float pc = 0.0f, pp = 0.0f;
    for (int k = 0; k < p.L; ++k) { pc += wr[k] * cur[k]; pp += wr[k] * prev[k]; }
    Y[(size_t)t * p.C + c] = up[(size_t)c * 2 * p.S + j] * pc + up[(size_t)c * 2 * p.S + j + p.S] * pp;
}

// History carry: copy n floats from arena[src] to arena[dst] per descriptor (regions never overlap)
struct CarryDesc { uint src, dst, n, pad0; };

kernel void ph_carry(
    device float* arena [[buffer(0)]], device const CarryDesc* desc [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    CarryDesc d = desc[gid.y];
    if (gid.x < d.n) arena[d.dst + gid.x] = arena[d.src + gid.x];
}

// Final SEANet conv (Cin -> 1, kernel k) with ELU on load, one simdgroup per output sample:
// out[t] = b + sum_kk elu(Z[t * Cin + kk]) * w[kk], lanes stride kk, fixed-order simd reduction
struct ConvOutP { int T, Cin, K; float bias; };

kernel void ph_conv_out(
    device const float* Z [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]],
    constant ConvOutP& p [[buffer(3)]], uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int t = int(gid >> 5);
    if (t >= p.T) return;
    device const float* z = Z + (size_t)t * p.Cin;
    float s = 0.0f;
    for (int kk = int(lane); kk < p.K; kk += 32) s += ph_elu(z[kk]) * w[kk];
    s = simd_sum(s);
    if (lane == 0) out[t] = s + p.bias;
}
