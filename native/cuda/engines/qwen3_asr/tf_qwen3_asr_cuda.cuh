// SPDX-License-Identifier: MIT
// Qwen3-ASR frontend and windowed audio encoder, QK-normalized GQA decoder.

#include "tf_cuda_common.cuh"

#define Asr_MAX_K      8192   // largest decode GEMV reduction length (FFN)
#define Asr_ATTN_CHUNK 128    // keys per decode-attention block
#define Asr_MAX_EOS    4
#define Asr_SAMPLER_TB 1024

// Must match AsrState in tf_qwen3_asr_engine.cpp byte-for-byte.
struct AsrState {
    int pos;          // position of the last fed token; the sampler advances it
    int step;         // tokens emitted so far
    int max_steps;
    int done;
    int cur_tok;
    int max_pos;      // KV-cache capacity in positions
    int n_eos;
    int eos[Asr_MAX_EOS];
    int do_sample;
    int top_k;
    float temperature;
    float top_p;
    unsigned int seed_lo;
    unsigned int seed_hi;
    float rms_eps;
};

struct AsrRowsParams     { int T, D, n_audio, vocab; };
struct AsrNormParams     { int M, D; float eps; };
struct AsrActParams      { int M, F; float out_scale; };
struct AsrGemvParams     { int N, K, n_esc, pad; };
struct AsrDecAttnParams  { int H, KVH, max_pos, max_chunks; float scale; };
struct AsrSampleParams   { int vocab, steps_cap; };
struct Bf12PackParams   { int N, K, esc_cap, pad0; };
struct Bf12RawEsc       { int32_t row; uint16_t col; uint16_t val_bits; };

__device__ __forceinline__ float asr_silu(float x) {
    float e = __expf(-fabsf(x));
    return x * ((x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e)));
}

__device__ __forceinline__ uint32_t asr_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void asr_mma(float& d0, float& d1, float& d2, float& d3,
                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void asr_embed_rows(
    const int* __restrict__ src, const __half* __restrict__ embed, const float* __restrict__ audio,
    float* __restrict__ res, AsrRowsParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= p.D || t >= p.T) return;
    int s = src[t];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (s >= 0) {
        if (s < p.vocab) v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(embed + (size_t)s * p.D + d));
    } else if (-1 - s < p.n_audio) {
        v = *reinterpret_cast<const float4*>(audio + (size_t)(-1 - s) * p.D + d);
    }
    *reinterpret_cast<float4*>(res + (size_t)t * p.D + d) = v;
}

// y = x * rsqrt(mean(x^2) + eps) * w (FP32 in, FP16 out); 1 block (128 threads) per row
extern "C" __global__ void __launch_bounds__(128) asr_rmsnorm_f16(
    const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ y, AsrNormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, D4 = p.D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * p.D);
    float sq = 0.0f;
    for (int i = tid; i < D4; i += 128) sq += tf_dot4(x4[i], x4[i]);
    __shared__ float s_sq[4];
    sq = tf_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / (float)p.D + p.eps);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    uint2* y2 = reinterpret_cast<uint2*>(y + (size_t)row * p.D);
    for (int i = tid; i < D4; i += 128) {
        float4 v = x4[i], g = w4[i];
        y2[i] = tf_pack_float4_u2(make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w));
    }
}

// act[m, j] = silu(gu[m, j]) * gu[m, F + j] * out_scale;  grid ((F/4 + 63)/64, (M + 3)/4), block (64, 4)
extern "C" __global__ void asr_swiglu_f16(const __half* __restrict__ gu, __half* __restrict__ act, AsrActParams p)
{
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (j >= p.F || m >= p.M) return;
    const __half* row = gu + (size_t)m * 2 * p.F;
    float4 g = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(row + j));
    float4 u = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(row + p.F + j));
    float s = p.out_scale;
    float4 a = make_float4(asr_silu(g.x) * u.x * s, asr_silu(g.y) * u.y * s, asr_silu(g.z) * u.z * s, asr_silu(g.w) * u.w * s);
    *reinterpret_cast<uint2*>(act + (size_t)m * p.F + j) = tf_pack_float4_u2(a);
}

extern "C" __global__ void asr_dec_embed(const AsrState* __restrict__ st, const __half* __restrict__ embed,
                                        float* __restrict__ x, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (st->done || d >= D) return;
    x[d] = __half2float(embed[(size_t)st->cur_tok * D + d]);
}

// Vectorized 16-weight dot for FMT 1 (Q8_g32 uint4) and FMT 3 (Q4_g32 uint2) with preloaded x0..x3!
template <int FMT>
__device__ __forceinline__ float asr_row_dot16(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    int row, int K, int k, float4 x0, float4 x1, float4 x2, float4 x3)
{
    if (FMT == 1) {
        return tf_dot16_q8_g32(W0, W1, row, K, k, x0, x1, x2, x3);
    } else if (FMT == 3) {
        return tf_dot16_q4_g32(W0, W1, row, K, k, x0, x1, x2, x3);
    } else if (FMT == 0) {
        size_t e = (size_t)row * K + k;
        uint4 u0 = tf_ld_cs_u4(W0 + e * 2);
        uint4 u1 = tf_ld_cs_u4(W0 + (e + 8) * 2);
        return tf_dot4(tf_unpack_half4_u2(make_uint2(u0.x, u0.y)), x0)
             + tf_dot4(tf_unpack_half4_u2(make_uint2(u0.z, u0.w)), x1)
             + tf_dot4(tf_unpack_half4_u2(make_uint2(u1.x, u1.y)), x2)
             + tf_dot4(tf_unpack_half4_u2(make_uint2(u1.z, u1.w)), x3);
    } else {
        size_t e = (size_t)row * K + k;
        uint4 hi = tf_ld_cs_u4(W0 + e);
        uint2 lo = tf_ld_cs_u2(W1 + (e >> 1));
        return tf_dot4(tf_bf12x4_fixed_to_float4(hi.x, lo.x & 0xFFFFu), x0)
             + tf_dot4(tf_bf12x4_fixed_to_float4(hi.y, lo.x >> 16), x1)
             + tf_dot4(tf_bf12x4_fixed_to_float4(hi.z, lo.y & 0xFFFFu), x2)
             + tf_dot4(tf_bf12x4_fixed_to_float4(hi.w, lo.y >> 16), x3);
    }
}

// Dot of one weight row with xs[k .. k+7] (8 weights per lane per iteration, tail fallback).
template <int FMT>
__device__ __forceinline__ float asr_row_dot8(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                                             int row, int K, int k, const float* xs)
{
    float4 xlo = *reinterpret_cast<const float4*>(xs + k);
    float4 xhi = *reinterpret_cast<const float4*>(xs + k + 4);
    size_t e = (size_t)row * K + k;
    if (FMT == 0) {
        uint4 u = tf_ld_cs_u4(W0 + e * 2);
        return tf_dot4(tf_unpack_half4_u2(make_uint2(u.x, u.y)), xlo) + tf_dot4(tf_unpack_half4_u2(make_uint2(u.z, u.w)), xhi);
    } else if (FMT == 1) {
        uint2 u = *reinterpret_cast<const uint2*>(W0 + e);
        float s = __half2float(*reinterpret_cast<const __half*>(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        return s * (tf_dot4(tf_q8x4_to_float4(u.x), xlo) + tf_dot4(tf_q8x4_to_float4(u.y), xhi));
    } else if (FMT == 3) {
        uint32_t q = *reinterpret_cast<const uint32_t*>(W0 + (e >> 1));
        float s = __half2float(*reinterpret_cast<const __half*>(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        return s * (tf_dot4(tf_q4x4_to_float4(q), xlo) + tf_dot4(tf_q4x4_to_float4(q >> 16), xhi));
    } else {
        uint2 hi = *reinterpret_cast<const uint2*>(W0 + e);
        uint32_t lo = *reinterpret_cast<const uint32_t*>(W1 + (e >> 1));
        return tf_dot4(tf_bf12x4_fixed_to_float4(hi.x, lo & 0xFFFFu), xlo)
             + tf_dot4(tf_bf12x4_fixed_to_float4(hi.y, lo >> 16), xhi);
    }
}

__device__ __forceinline__ float asr_row_escapes(const int32_t* __restrict__ ep, const uint16_t* __restrict__ ec,
                                                const __half* __restrict__ ev, int row, int lane, const float* xs)
{
    float acc = 0.0f;
    for (int e = ep[row] + lane; e < ep[row + 1]; e += 32) acc += __half2float(ev[e]) * xs[ec[e]];
    return acc;
}

// y[N] (= | += | SwiGLU) W @ norm?(x). Block 128 = 4 warps x 4 rows (16 outputs / block).
// EPI 0 store, 1 add into y, 2 SwiGLU pair: rows j (gate) and N + j (up) -> silu(gate) * up.
template <int FMT, int EPI, bool NORM>
__device__ __forceinline__ void asr_dec_gemv_impl(
    const AsrState* __restrict__ st, const float* __restrict__ x, const float* __restrict__ norm_w,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col, const __half* __restrict__ esc_val, float* __restrict__ y,
    AsrGemvParams p)
{
    if (st->done) return;
    __shared__ __align__(16) float xs[NORM ? Asr_MAX_K / 2 : 4];
    __shared__ float s_sq[4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K = p.K;
    float sq = 0.0f;
    if (NORM) {
    for (int k = tid * 4; k < K; k += 512) {
        float4 v = *reinterpret_cast<const float4*>(x + k);
        *reinterpret_cast<float4*>(xs + k) = v;
        sq += tf_dot4(v, v);
    }
        sq = tf_warp_sum(sq);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / (float)K + st->rms_eps);
        for (int k = tid * 4; k < K; k += 512) {
            float4 v = *reinterpret_cast<float4*>(xs + k), w = *reinterpret_cast<const float4*>(norm_w + k);
            *reinterpret_cast<float4*>(xs + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();
    const int n0 = (int)blockIdx.x * 16 + warp * 4;
    if (n0 >= p.N) return;
    const int nr = min(4, p.N - n0);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    const float* xp = NORM ? xs : x;
    if (FMT != 0 && (K & 15) == 0) {
        for (int k = lane * 16; k < K; k += 512) {
            float4 x0 = *reinterpret_cast<const float4*>(xp + k);
            float4 x1 = *reinterpret_cast<const float4*>(xp + k + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xp + k + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xp + k + 12);
            a0 += asr_row_dot16<FMT>(W0, W1, n0, K, k, x0, x1, x2, x3);
            if (EPI == 2) b0 += asr_row_dot16<FMT>(W0, W1, p.N + n0, K, k, x0, x1, x2, x3);
            if (nr > 1) { a1 += asr_row_dot16<FMT>(W0, W1, n0 + 1, K, k, x0, x1, x2, x3); if (EPI == 2) b1 += asr_row_dot16<FMT>(W0, W1, p.N + n0 + 1, K, k, x0, x1, x2, x3); }
            if (nr > 2) { a2 += asr_row_dot16<FMT>(W0, W1, n0 + 2, K, k, x0, x1, x2, x3); if (EPI == 2) b2 += asr_row_dot16<FMT>(W0, W1, p.N + n0 + 2, K, k, x0, x1, x2, x3); }
            if (nr > 3) { a3 += asr_row_dot16<FMT>(W0, W1, n0 + 3, K, k, x0, x1, x2, x3); if (EPI == 2) b3 += asr_row_dot16<FMT>(W0, W1, p.N + n0 + 3, K, k, x0, x1, x2, x3); }
        }
    } else {
        for (int k = lane * 8; k < K; k += 256) {
            a0 += asr_row_dot8<FMT>(W0, W1, n0, K, k, xp);
            if (EPI == 2) b0 += asr_row_dot8<FMT>(W0, W1, p.N + n0, K, k, xp);
            if (nr > 1) { a1 += asr_row_dot8<FMT>(W0, W1, n0 + 1, K, k, xp); if (EPI == 2) b1 += asr_row_dot8<FMT>(W0, W1, p.N + n0 + 1, K, k, xp); }
            if (nr > 2) { a2 += asr_row_dot8<FMT>(W0, W1, n0 + 2, K, k, xp); if (EPI == 2) b2 += asr_row_dot8<FMT>(W0, W1, p.N + n0 + 2, K, k, xp); }
            if (nr > 3) { a3 += asr_row_dot8<FMT>(W0, W1, n0 + 3, K, k, xp); if (EPI == 2) b3 += asr_row_dot8<FMT>(W0, W1, p.N + n0 + 3, K, k, xp); }
        }
    }
    if (FMT == 2 && p.n_esc > 0) {
        a0 += asr_row_escapes(esc_ptr, esc_col, esc_val, n0, lane, NORM ? xs : x);
        if (EPI == 2) b0 += asr_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0, lane, NORM ? xs : x);
        if (nr > 1) { a1 += asr_row_escapes(esc_ptr, esc_col, esc_val, n0 + 1, lane, NORM ? xs : x); if (EPI == 2) b1 += asr_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + 1, lane, NORM ? xs : x); }
        if (nr > 2) { a2 += asr_row_escapes(esc_ptr, esc_col, esc_val, n0 + 2, lane, NORM ? xs : x); if (EPI == 2) b2 += asr_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + 2, lane, NORM ? xs : x); }
        if (nr > 3) { a3 += asr_row_escapes(esc_ptr, esc_col, esc_val, n0 + 3, lane, NORM ? xs : x); if (EPI == 2) b3 += asr_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + 3, lane, NORM ? xs : x); }
    }
    a0 = tf_warp_sum(a0); a1 = tf_warp_sum(a1); a2 = tf_warp_sum(a2); a3 = tf_warp_sum(a3);
    if (EPI == 2) { b0 = tf_warp_sum(b0); b1 = tf_warp_sum(b1); b2 = tf_warp_sum(b2); b3 = tf_warp_sum(b3); }
    if (lane < nr) {
        float va = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : a3;
        float vb = (lane == 0) ? b0 : (lane == 1) ? b1 : (lane == 2) ? b2 : b3;
        int r = n0 + lane;
        if (EPI == 0) y[r] = va;
        else if (EPI == 1) y[r] += va;
        else y[r] = asr_silu(va) * vb;
    }
}

#define Asr_GEMV_ARGS const AsrState* st, const float* x, const float* nw, const uint8_t* W0, const uint8_t* W1, \
                     const int32_t* ep, const uint16_t* ec, const __half* ev, float* y, AsrGemvParams p
#define Asr_GEMV_PASS st, x, nw, W0, W1, ep, ec, ev, y, p
extern "C" __global__ void __launch_bounds__(128) asr_gemv_f16_ns (Asr_GEMV_ARGS) { asr_dec_gemv_impl<0, 0, true >(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_f16_add(Asr_GEMV_ARGS) { asr_dec_gemv_impl<0, 1, false>(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_f16_sw (Asr_GEMV_ARGS) { asr_dec_gemv_impl<0, 2, true >(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_q8_ns  (Asr_GEMV_ARGS) { asr_dec_gemv_impl<1, 0, true >(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_q8_add (Asr_GEMV_ARGS) { asr_dec_gemv_impl<1, 1, false>(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_q8_sw  (Asr_GEMV_ARGS) { asr_dec_gemv_impl<1, 2, true >(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_bf12_ns (Asr_GEMV_ARGS) { asr_dec_gemv_impl<2, 0, true >(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_bf12_add(Asr_GEMV_ARGS) { asr_dec_gemv_impl<2, 1, false>(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_bf12_sw (Asr_GEMV_ARGS) { asr_dec_gemv_impl<2, 2, true >(Asr_GEMV_PASS); }

extern "C" __global__ void __launch_bounds__(128) asr_gemv_q4_ns(Asr_GEMV_ARGS) { asr_dec_gemv_impl<3, 0, true>(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_q4_add(Asr_GEMV_ARGS) { asr_dec_gemv_impl<3, 1, false>(Asr_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) asr_gemv_q4_sw(Asr_GEMV_ARGS) { asr_dec_gemv_impl<3, 2, true>(Asr_GEMV_PASS); }
// Split-K decode attention: block (chunk c, kv group g) scores 128 keys for the group's
// H/KVH (<= 4) query heads (K/V read once per group), writes per-head (max, sum, o[128]).
// grid (max_chunks, KVH) with chunks past the current length exiting; block 128.
extern "C" __global__ void __launch_bounds__(128) asr_dec_attn_split(
    const AsrState* __restrict__ st, const float* __restrict__ q, const __half* __restrict__ Kc,
    const __half* __restrict__ Vc, float* __restrict__ part, AsrDecAttnParams p)
{
    if (st->done) return;
    const int kv_len = st->pos + 1, c = (int)blockIdx.x, g = (int)blockIdx.y;
    const int j0 = c * Asr_ATTN_CHUNK;
    if (j0 >= kv_len || g >= p.KVH) return;
    const int GQ = p.H / p.KVH, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float qs[4 * 128];
    __shared__ float ps[4 * Asr_ATTN_CHUNK];
    __shared__ float red[16];
    const float sl2 = p.scale * 1.4426950408889634f;
    for (int e = tid; e < GQ * 128; e += Asr_ATTN_CHUNK) qs[e] = q[g * GQ * 128 + e] * sl2;
    __syncthreads();

    const int j = j0 + tid;
    const bool valid = j < kv_len;
    float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
    if (valid) {
        const uint4* kr = reinterpret_cast<const uint4*>(Kc + ((size_t)g * p.max_pos + j) * 128);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
            uint4 u = kr[d8];
            float4 k0 = tf_unpack_half4_u2(make_uint2(u.x, u.y)), k1 = tf_unpack_half4_u2(make_uint2(u.z, u.w));
            const float* qd = qs + d8 * 8;
            a0 += tf_dot4(k0, *reinterpret_cast<const float4*>(qd)) + tf_dot4(k1, *reinterpret_cast<const float4*>(qd + 4));
            if (GQ > 1) a1 += tf_dot4(k0, *reinterpret_cast<const float4*>(qd + 128)) + tf_dot4(k1, *reinterpret_cast<const float4*>(qd + 132));
            if (GQ > 2) a2 += tf_dot4(k0, *reinterpret_cast<const float4*>(qd + 256)) + tf_dot4(k1, *reinterpret_cast<const float4*>(qd + 260));
            if (GQ > 3) a3 += tf_dot4(k0, *reinterpret_cast<const float4*>(qd + 384)) + tf_dot4(k1, *reinterpret_cast<const float4*>(qd + 388));
        }
        s0 = a0; s1 = (GQ > 1) ? a1 : -INFINITY; s2 = (GQ > 2) ? a2 : -INFINITY; s3 = (GQ > 3) ? a3 : -INFINITY;
    }
    float w0 = tf_warp_max(s0), w1 = tf_warp_max(s1), w2 = tf_warp_max(s2), w3 = tf_warp_max(s3);
    if (lane == 0) { red[warp] = w0; red[4 + warp] = w1; red[8 + warp] = w2; red[12 + warp] = w3; }
    __syncthreads();
    float m0 = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float m1 = fmaxf(fmaxf(red[4], red[5]), fmaxf(red[6], red[7]));
    float m2 = fmaxf(fmaxf(red[8], red[9]), fmaxf(red[10], red[11]));
    float m3 = fmaxf(fmaxf(red[12], red[13]), fmaxf(red[14], red[15]));
    __syncthreads();
    float p0 = valid ? exp2f(fminf(s0 - m0, 0.0f)) : 0.0f;
    float p1 = (valid && GQ > 1) ? exp2f(fminf(s1 - m1, 0.0f)) : 0.0f;
    float p2 = (valid && GQ > 2) ? exp2f(fminf(s2 - m2, 0.0f)) : 0.0f;
    float p3 = (valid && GQ > 3) ? exp2f(fminf(s3 - m3, 0.0f)) : 0.0f;
    ps[tid] = p0; ps[Asr_ATTN_CHUNK + tid] = p1; ps[2 * Asr_ATTN_CHUNK + tid] = p2; ps[3 * Asr_ATTN_CHUNK + tid] = p3;
    w0 = tf_warp_sum(p0); w1 = tf_warp_sum(p1); w2 = tf_warp_sum(p2); w3 = tf_warp_sum(p3);
    if (lane == 0) { red[warp] = w0; red[4 + warp] = w1; red[8 + warp] = w2; red[12 + warp] = w3; }
    __syncthreads();
    const int n_keys = min(Asr_ATTN_CHUNK, kv_len - j0);
    for (int o = tid; o < GQ * 128; o += Asr_ATTN_CHUNK) {
        int hq = o >> 7, d = o & 127;
        const __half* vcol = Vc + ((size_t)g * p.max_pos + j0) * 128 + d;
        const float* pr = ps + hq * Asr_ATTN_CHUNK;
        float acc = 0.0f;
        for (int jj = 0; jj < n_keys; ++jj) acc += pr[jj] * __half2float(vcol[(size_t)jj * 128]);
        float* dst = part + ((size_t)(g * GQ + hq) * p.max_chunks + c) * 130;
        dst[2 + d] = acc;
        if (d == 0) {
            dst[0] = (hq == 0) ? m0 : (hq == 1) ? m1 : (hq == 2) ? m2 : m3;
            dst[1] = red[hq * 4 + 0] + red[hq * 4 + 1] + red[hq * 4 + 2] + red[hq * 4 + 3];
        }
    }
}

// out[h*128 + d] = sum_c 2^(m_c - M) o_c[d] / sum_c 2^(m_c - M) l_c;  grid H, block 128
extern "C" __global__ void asr_dec_attn_merge(
    const AsrState* __restrict__ st, const float* __restrict__ part, float* __restrict__ out, AsrDecAttnParams p)
{
    const int h = (int)blockIdx.x, d = (int)threadIdx.x;
    if (st->done || h >= p.H) return;
    const int n_chunks = (st->pos + Asr_ATTN_CHUNK) / Asr_ATTN_CHUNK;
    const float* base = part + (size_t)h * p.max_chunks * 130;
    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, base[c * 130]);
    float num = 0.0f, den = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        float w = exp2f(fminf(base[c * 130] - M, 0.0f));
        num += w * base[c * 130 + 2 + d];
        den += w * base[c * 130 + 1];
    }
    out[h * 128 + d] = num / fmaxf(den, 1e-20f);
}

__device__ __forceinline__ uint32_t asr_hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Block-wide sum broadcast to every thread (red needs 33 floats).
__device__ __forceinline__ float asr_block_sum(float v, float* red, int tid) {
    v = tf_warp_sum(v);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float t = tf_warp_sum(red[tid]);
        if (tid == 0) red[32] = t;
    }
    __syncthreads();
    return red[32];
}

__device__ __forceinline__ float asr_block_max(float v, float* red, int tid) {
    v = tf_warp_max(v);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        float t = tf_warp_max(red[tid]);
        if (tid == 0) red[32] = t;
    }
    __syncthreads();
    return red[32];
}

// Appends a token, advances pos / step and raises done on EOS, max_steps or a full KV cache.
__device__ __forceinline__ void asr_emit(AsrState* st, int* out_tokens, int tok, AsrSampleParams p) {
    int step = st->step;
    if (step < p.steps_cap) out_tokens[step] = tok;
    st->step = step + 1;
    st->cur_tok = tok;
    st->pos = st->pos + 1;
    bool stop = (st->step >= st->max_steps) || (st->pos >= st->max_pos);
    for (int e = 0; e < st->n_eos && e < Asr_MAX_EOS; ++e) stop = stop || (tok == st->eos[e]);
    st->done = stop ? 1 : 0;
}

// Greedy argmax (first index on ties, like torch.argmax) or temperature / top-k / top-p
// sampling with a counter-based hash RNG keyed by (seed, step).
extern "C" __global__ void __launch_bounds__(Asr_SAMPLER_TB) asr_sample(
    AsrState* __restrict__ st, const float* __restrict__ logits, int* __restrict__ out_tokens, AsrSampleParams p)
{
    if (st->done) return;
    __shared__ float red[33];
    __shared__ int redi[32];
    __shared__ int pick_s;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, V = p.vocab;

    float best = -INFINITY, lo = INFINITY;
    int besti = 0x7fffffff;
    for (int i = tid; i < V; i += Asr_SAMPLER_TB) {
        float v = logits[i];
        if (v > best) { best = v; besti = i; }
        lo = fminf(lo, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ob = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, besti, off);
        if (ob > best || (ob == best && oi < besti)) { best = ob; besti = oi; }
    }
    if (lane == 0) { red[warp] = best; redi[warp] = besti; }
    __syncthreads();
    if (tid == 0) {
        float b = red[0];
        int bi = redi[0];
        for (int s = 1; s < 32; ++s) {
            if (red[s] > b || (red[s] == b && redi[s] < bi)) { b = red[s]; bi = redi[s]; }
        }
        red[32] = b;
        pick_s = bi;
    }
    __syncthreads();
    const float mx = red[32];
    int tok = pick_s < V ? pick_s : 0;
    __syncthreads();

    if (st->do_sample) {
        const float lo_all = -asr_block_max(-lo, red, tid);
        const float inv_t = 1.0f / fmaxf(st->temperature, 1e-5f);
        float tk = lo_all;  // top-k: largest logit threshold keeping >= k tokens
        const int k = st->top_k;
        if (k > 0 && k < V) {
            float a = lo_all, b = mx;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b), cnt = 0.0f;
                for (int i = tid; i < V; i += Asr_SAMPLER_TB) cnt += (logits[i] >= mid) ? 1.0f : 0.0f;
                cnt = asr_block_sum(cnt, red, tid);
                if (cnt >= (float)k) a = mid; else b = mid;
            }
            tk = a;
        }
        float z = 0.0f;
        for (int i = tid; i < V; i += Asr_SAMPLER_TB) { float v = logits[i]; z += (v >= tk) ? __expf((v - mx) * inv_t) : 0.0f; }
        z = asr_block_sum(z, red, tid);
        float tp = tk;      // top-p: largest threshold whose kept mass >= top_p * z
        if (st->top_p < 1.0f) {
            float a = tk, b = mx, target = st->top_p * z;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b), mass = 0.0f;
                for (int i = tid; i < V; i += Asr_SAMPLER_TB) { float v = logits[i]; mass += (v >= mid) ? __expf((v - mx) * inv_t) : 0.0f; }
                mass = asr_block_sum(mass, red, tid);
                if (mass >= target) a = mid; else b = mid;
            }
            tp = a;
        }
        // Inverse-CDF draw over kept tokens in index order (contiguous slice per thread).
        const int per = (V + Asr_SAMPLER_TB - 1) / Asr_SAMPLER_TB;
        const int i0 = tid * per, i1 = min(V, i0 + per);
        float mine = 0.0f;
        for (int i = i0; i < i1; ++i) { float v = logits[i]; mine += (v >= tp) ? __expf((v - mx) * inv_t) : 0.0f; }
        float incl = mine;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float t = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += t;
        }
        __syncthreads();
        if (lane == 31) red[warp] = incl;
        if (tid == 0) pick_s = V;
        __syncthreads();
        float sg_off = 0.0f, total = 0.0f;
        for (int s = 0; s < 32; ++s) { float r = red[s]; total += r; if (s < warp) sg_off += r; }
        const float before = sg_off + incl - mine;
        uint32_t hsh = asr_hash(st->seed_lo ^ asr_hash((uint32_t)st->step * 0x9E3779B9u + st->seed_hi));
        const float u = ((float)(hsh >> 8) + 0.5f) * (1.0f / 16777216.0f) * total;
        if (mine > 0.0f && u >= before && u < before + mine) {
            float acc = before;
            int pick = -1;
            for (int i = i0; i < i1; ++i) {
                float v = logits[i];
                if (v >= tp) {
                    pick = i;
                    acc += __expf((v - mx) * inv_t);
                    if (u < acc) break;
                }
            }
            if (pick >= 0) atomicMin(&pick_s, pick);
        }
        __syncthreads();
        if (pick_s < V) tok = pick_s;
    }

    if (tid == 0) asr_emit(st, out_tokens, tok, p);
}

// =========================================================================
// Steps on tensor cores, for weights that tf_pack12 holds
// =========================================================================
struct AsrDense { int N, K, epi; float scale; };

extern "C" __global__ void asr_dense_survey(const unsigned* src, int pairs, unsigned* top, unsigned* finer) { tf_survey12(src, pairs, top, finer); }
extern "C" __global__ void asr_dense_pack(const __half* src, uint4* dst, int N, int K, float power, int order) {
    tf_pack12(src, dst, N, K, power, [&](int n) { return order == 2 ? tf_swiglu_row(n, N) : n; });
}

// y = RMSNorm(x), up to 4096 values, for the row blockIdx.x of x and y. Blocks of 128 threads. store(i, v): values 4i ... 4i + 3.
// Returns what x is multiplied by before w, or 0 if the row has ended.
template <class Store>
__device__ __forceinline__ float asr_dense_norm_row(const AsrState* st, const float4* x, const float4* w, int D, Store store) {
    const int tid = (int)threadIdx.x;
    st += blockIdx.x;
    x += (size_t)blockIdx.x * (D / 4);
    __shared__ float sums[4];
    float4 v[8], g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (tid + 128 * i < D / 4) { v[i] = x[tid + 128 * i]; g[i] = w[tid + 128 * i]; }
    if (st->done) return 0.0f;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) if (tid + 128 * i < D / 4) sum += tf_dot4(v[i], v[i]);
    sum = tf_warp_sum(sum);
    if ((tid & 31) == 0) sums[tid >> 5] = sum;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / (float)D + st->rms_eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        if (tid + 128 * i < D / 4) store((size_t)blockIdx.x * (D / 4) + tid + 128 * i, make_float4(v[i].x * inv * g[i].x, v[i].y * inv * g[i].y, v[i].z * inv * g[i].z, v[i].w * inv * g[i].w));
    return inv;
}
extern "C" __global__ void asr_dense_norm(const AsrState* __restrict__ st, const float4* __restrict__ x, const float4* __restrict__ w, float4* __restrict__ y, int D) {
    asr_dense_norm_row(st, x, w, D, [&](size_t i, float4 v) { y[i] = v; });
}

// Grid N / 16, 32 threads for every 16 * TILES of K. epi: 0 store, 1 add to Y, 2 SwiGLU, rows as in tf_swiglu_row.
template <int TILES>
__device__ __forceinline__ void asr_dense_project(const AsrState* st, const float* X, const uint4* W, float* Y, AsrDense p) {
    float gate = 0.0f;
    tf_project_tiles<TILES, 12>(X, W, nullptr, nullptr, p.epi == 1 ? Y : nullptr, p.N, p.K, 1, [&] { return st->done ? 0 : 1; },
        [&](int n, int, float y) {
            if (p.epi != 2) Y[n] = y;
            else if ((n & 8) == 0) gate = asr_silu(y);
            else Y[(n >> 4) * 8 + (n & 7)] = gate * y;
        }, p.scale);
}
extern "C" __global__ void asr_dense_project16(const AsrState* __restrict__ st, const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, AsrDense p) {
    asr_dense_project<16>(st, X, W, Y, p);
}
extern "C" __global__ void asr_dense_project32(const AsrState* __restrict__ st, const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, AsrDense p) {
    asr_dense_project<32>(st, X, W, Y, p);
}

// The logits, and the largest of each block with its token.
extern "C" __global__ void asr_dense_head(const AsrState* __restrict__ st, const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ logits,
                                          float2* __restrict__ tops, AsrDense p) {
    float top = -INFINITY;
    int token = 0x7fffffff;
    tf_project_tiles<16, 12>(X, W, nullptr, nullptr, nullptr, p.N, p.K, 1, [&] { return st->done ? 0 : 1; },
        [&](int n, int, float y) {
            logits[n] = y;
            if (y > top) { top = y; token = n; }
        }, p.scale);
    if (threadIdx.x >= 32 || st->done) return;
    const float best = tf_warp_max(top);
    token = tf_warp_min_i(top == best ? token : 0x7fffffff);
    if (threadIdx.x == 0) tops[blockIdx.x] = make_float2(best, __int_as_float(token));
}

// The greedy choice of asr_sample from the largest logit of each of N / 16 blocks. One block of 1024 threads.
extern "C" __global__ void asr_dense_pick(AsrState* __restrict__ st, const float2* __restrict__ tops, int* __restrict__ out_tokens, AsrSampleParams p) {
    const int tid = (int)threadIdx.x, lane = tid & 31, blocks = p.vocab / 16;
    constexpr int EACH = 262144 / 16 / 1024;
    __shared__ float best_of[32];
    __shared__ int token_of[32];
    float2 v[EACH];
    #pragma unroll
    for (int i = 0; i < EACH; ++i) v[i] = tid + 1024 * i < blocks ? tops[tid + 1024 * i] : make_float2(-INFINITY, 0.0f);
    if (st->done) return;
    float best = -INFINITY;
    int token = 0x7fffffff;
    #pragma unroll
    for (int i = 0; i < EACH; ++i) if (v[i].x > best) { best = v[i].x; token = __float_as_int(v[i].y); }
    const float top = tf_warp_max(best);
    token = tf_warp_min_i(best == top ? token : 0x7fffffff);
    if (lane == 0) { best_of[tid >> 5] = top; token_of[tid >> 5] = token; }
    __syncthreads();
    if (tid) return;
    for (int i = 1; i < 32; ++i)
        if (best_of[i] > best_of[0] || (best_of[i] == best_of[0] && token_of[i] < token_of[0])) { best_of[0] = best_of[i]; token_of[0] = token_of[i]; }
    asr_emit(st, out_tokens, token_of[0] < p.vocab ? token_of[0] : 0, p);
}

// The two query heads that share keys are the rows of tf_attend. Grid (blocks of 256 keys, heads of keys), block 256.
extern "C" __global__ void __launch_bounds__(256) asr_dense_attention(const AsrState* st, const float* q, const __half* Kc, const __half* Vc, float* partials,
        unsigned* arrivals, float* out, AsrDecAttnParams p) {
    const int split = (int)blockIdx.x, g = (int)blockIdx.y, last = st->pos;
    if (st->done || split * 256 > last) return;
    const size_t base = ((size_t)g * p.max_pos + split * 256) * 128;
    tf_attend<2, 128>(q + g * 256, 128, Kc, Vc, [&](int t) { return base + (size_t)t * 128; }, min(256, last + 1 - split * 256), split, last / 256 + 1,
        partials + (size_t)g * 2 * gridDim.x * 130, arrivals + g, 2, [] { return 2; }, p.scale,
        [&](int b, int d, float y) { out[(g * 2 + b) * 128 + d] = y; });
}

// =========================================================================
// 5. BF12 2-plane packer (layout shared with the core pools: hi8 = sign | exp4 | mant3,
//    lo4 = mant[3..6]; |w| >= 2 escapes to the FP16 CSR list built by Bf12Pool::build)
// =========================================================================
__device__ __forceinline__ void asr_bf12_encode(uint16_t hbits, int row, int col, uint32_t* esc_cnt,
                                               Bf12RawEsc* esc_raw, int esc_cap, uint8_t& hi, uint8_t& lo)
{
    uint32_t h32 = hbits, exp = (h32 >> 10) & 0x1Fu;
    uint32_t hr = (h32 + 3u + ((h32 >> 3) & 1u)) & ~7u;  // round mantissa to 7 bits (ties to even)
    if (exp >= 16u || ((hr >> 10) & 0x1Fu) >= 16u) {
        uint32_t slot = atomicAdd(esc_cnt, 1u);
        if ((int)slot < esc_cap) { Bf12RawEsc e; e.row = row; e.col = (uint16_t)col; e.val_bits = hbits; esc_raw[slot] = e; }
        hi = 0u; lo = 0u;
    } else {
        hi = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
        lo = (uint8_t)((hr >> 3) & 0xFu);
    }
}

extern "C" __global__ void asr_pack_bf12(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ W_hi8, uint8_t* __restrict__ W_lo4,
    uint32_t* __restrict__ esc_cnt, Bf12RawEsc* __restrict__ esc_raw, Bf12PackParams p)
{
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int K2 = p.K >> 1;
    if (gid >= (uint64_t)p.N * (uint64_t)K2) return;
    int row = (int)(gid / (uint64_t)K2), col0 = (int)(gid - (uint64_t)row * K2) << 1;
    uint8_t hi0, lo0, hi1, lo1;
    asr_bf12_encode(src[gid * 2], row, col0, esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    asr_bf12_encode(src[gid * 2 + 1], row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    W_hi8[gid * 2] = hi0;
    W_hi8[gid * 2 + 1] = hi1;
    W_lo4[gid] = (uint8_t)(lo0 | (lo1 << 4));
}

struct AsrMelParams { int n_samples, right_pad, n_frames, n_mels; };
__device__ __forceinline__ float asr_sample_reflect(const float* __restrict__ audio, int n_samples, int n_eff, int idx_padded) {
    int p = idx_padded - 200;
    if (n_eff <= 1) {
        p = 0;
    } else {
        int period = 2 * (n_eff - 1);
        if (p < 0) p = -p;
        if (p >= period) p = p % period;
        if (p >= n_eff) p = period - p;
    }
    return (p < n_samples) ? audio[p] : 0.0f;
}

// Grid: (n_frames, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void asr_mel_stft(
    const float* __restrict__ audio,
    const float* __restrict__ hann,      // [400]
    const float* __restrict__ mel_fb,    // [n_mels, 201]
    const float* __restrict__ dft20_cos, // [20, 20]
    const float* __restrict__ dft20_sin, // [20, 20]
    const float* __restrict__ tw400_cos, // [20, 20]
    const float* __restrict__ tw400_sin, // [20, 20]
    float* __restrict__ mel_raw,         // [n_mels, n_frames]
    AsrMelParams p)
{
    int frame = (int)blockIdx.x;
    if (frame >= p.n_frames) return;
    int tid = (int)threadIdx.x;
    int n_eff = p.n_samples + p.right_pad;
    int base = frame * 160;

    __shared__ float xw[400];
    __shared__ float re1[400];
    __shared__ float im1[400];

    for (int k = tid; k < 400; k += 256) {
        xw[k] = asr_sample_reflect(audio, p.n_samples, n_eff, base + k) * hann[k];
    }
    __syncthreads();

    // Stage 1: 20 inner 20-pt real DFTs + twiddle W_400^(n2 * k1)
    for (int idx = tid; idx < 400; idx += 256) {
        int n2 = idx / 20;
        int k1 = idx - n2 * 20;
        float sr = 0.0f, si = 0.0f;
        const float* c20 = dft20_cos + k1 * 20;
        const float* s20 = dft20_sin + k1 * 20;
        #pragma unroll 4
        for (int n1 = 0; n1 < 20; ++n1) {
            float v = xw[n1 * 20 + n2];
            sr = fmaf(v, c20[n1], sr);
            si = fmaf(v, s20[n1], si);
        }
        float wr = tw400_cos[idx];
        float wi = tw400_sin[idx];
        re1[idx] = sr * wr - si * wi;
        im1[idx] = sr * wi + si * wr;
    }
    __syncthreads();

    // Stage 2: 201 output frequency bins k = k1 + 20 * k2 in [0..200]
    if (tid <= 200) {
        int k = tid;
        int k2 = k / 20;
        int k1 = k - k2 * 20;
        float sr = 0.0f, si = 0.0f;
        const float* c20 = dft20_cos + k2 * 20;
        const float* s20 = dft20_sin + k2 * 20;
        #pragma unroll 4
        for (int n2 = 0; n2 < 20; ++n2) {
            int j = n2 * 20 + k1;
            float r = re1[j];
            float m = im1[j];
            float cr = c20[n2];
            float ci = s20[n2];
            sr = fmaf(r, cr, sr) - m * ci;
            si = fmaf(r, ci, si) + m * cr;
        }
        xw[k] = sr * sr + si * si;
    }
    __syncthreads();

    // Stage 3: Mel filterbank matvec + log10(max(val, 1e-10))
    if (tid < p.n_mels) {
        const float* fb = mel_fb + tid * 201;
        float acc = 0.0f;
        for (int k = 0; k < 201; ++k) {
            acc = fmaf(fb[k], xw[k], acc);
        }
        mel_raw[(size_t)tid * p.n_frames + frame] = log10f(fmaxf(acc, 1e-10f));
    }
}

extern "C" __global__ void asr_mel_max_stage1(
    const float* __restrict__ mel_raw,
    float* __restrict__ partial_max,
    int total_elems)
{
    int tid = (int)threadIdx.x;
    int tgid = (int)blockIdx.x;
    int stride = (int)gridDim.x * 256;
    float mx = -1e30f;
    for (int i = tgid * 256 + tid; i < total_elems; i += stride) {
        mx = fmaxf(mx, mel_raw[i]);
    }
    mx = tf_warp_max(mx);
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) g = fmaxf(g, s_mx[j]);
        partial_max[tgid] = g;
    }
}

extern "C" __global__ void asr_mel_max_stage2(
    const float* __restrict__ partial_max,
    float* __restrict__ global_max,
    int n_partials)
{
    int tid = (int)threadIdx.x;
    float mx = (tid < n_partials) ? partial_max[tid] : -1e30f;
    mx = tf_warp_max(mx);
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) g = fmaxf(g, s_mx[j]);
        global_max[0] = g;
    }
}

extern "C" __global__ void asr_mel_norm_inplace(
    float* __restrict__ mel,
    const float* __restrict__ gmax,
    int total_elems)
{
    int gid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (gid >= total_elems) return;
    float floor_v = gmax[0] - 8.0f;
    float v = fmaxf(mel[gid], floor_v);
    mel[gid] = (v + 4.0f) * 0.25f;
}


struct AsrConv { int height, width, channels, start, frames; };
struct AsrGather { int width, channels, rows; };
struct AsrBias { int rows, dim, gelu; };
struct AsrAttention { int start, length, heads, kv_heads, stride; float scale; };
struct AsrQkv { int rows, heads, kv_heads, stride; float eps; };

extern "C" __global__ void asr_mel_col(
    const float* mel, __half* out,
    AsrConv p)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    int w = (p.width + 1) / 2, h = (p.height + 1) / 2;
    int row = int(index) / 16, col = int(index) % 16;
    if (row >= h * w) return;
    int y = 2 * (row / w) + col / 3 - 1;
    int x = 2 * (row % w) + col % 3 - 1;
    bool valid = col < 9 && y >= 0 && y < p.height && x >= 0 && x < p.width
              && p.start + x < p.frames;
    out[index] = valid ? __float2half(mel[y * p.frames + p.start + x]) : __float2half(0);
}

extern "C" __global__ void asr_conv_col(
    const __half* in, __half* out,
    AsrConv p)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    int w = (p.width + 1) / 2, h = (p.height + 1) / 2;
    int cols = 9 * p.channels / 4;
    int row = int(index) / cols, col = int(index) % cols;
    if (row >= h * w) return;
    int tap = col / (p.channels / 4), c = col % (p.channels / 4);
    int y = 2 * (row / w) + tap / 3 - 1;
    int x = 2 * (row % w) + tap % 3 - 1;
    const uint2* input = (const uint2*)in;
    uint2* output = (uint2*)out;
    output[index] = y >= 0 && y < p.height && x >= 0 && x < p.width
                  ? input[(y * p.width + x) * (p.channels / 4) + c] : make_uint2(0, 0);
}

extern "C" __global__ void asr_conv_gather(
    const __half* in, __half* out,
    AsrGather p)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    int row = int(index) / (p.channels * 16), col = int(index) % (p.channels * 16);
    if (row >= p.rows) return;
    out[index] = in[((col % 16) * p.width + row) * p.channels + col / 16];
}

extern "C" __global__ void asr_bias_half(
    const float* in, const float* b,
    __half* out, AsrBias p)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (int(index) >= p.rows * p.dim) return;
    float x = in[index] + b[index % static_cast<unsigned>(p.dim)];
    out[index] = __float2half(p.gelu ? tf_geluf(x) : x);
}

extern "C" __global__ void asr_bias_float(
    float* in, const float* b,
    AsrBias p)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (int(index) < p.rows * p.dim) in[index] += b[index % static_cast<unsigned>(p.dim)];
}

extern "C" __global__ void asr_audio_position(
    const float* in, const float* pos,
    float* out, int count)
{
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (int(index) < count) out[index] = in[index] + pos[index];
}

extern "C" __global__ void __launch_bounds__(128) asr_layernorm(
    const float* x, const float* w, const float* b, __half* y, AsrNormParams p)
{
    int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* in = reinterpret_cast<const float4*>(x + size_t(row) * p.D);
    uint2* out = reinterpret_cast<uint2*>(y + size_t(row) * p.D);
    int n = p.D / 4;
    __shared__ float partial[4];
    float sum = 0.0f;
    for (int i = tid; i < n; i += 128) {
        float4 v = in[i];
        sum += v.x + v.y + v.z + v.w;
    }
    sum = tf_warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float mean = (partial[0] + partial[1] + partial[2] + partial[3]) / p.D;
    __syncthreads();
    float square = 0.0f;
    for (int i = tid; i < n; i += 128) {
        float4 v = in[i];
        v = make_float4(v.x - mean, v.y - mean, v.z - mean, v.w - mean);
        square += tf_dot4(v, v);
    }
    square = tf_warp_sum(square);
    if (lane == 0) partial[warp] = square;
    __syncthreads();
    float inv = rsqrtf((partial[0] + partial[1] + partial[2] + partial[3]) / p.D + p.eps);
    for (int i = tid; i < n; i += 128) {
        float4 v = in[i], g = reinterpret_cast<const float4*>(w)[i], z = reinterpret_cast<const float4*>(b)[i];
        out[i] = tf_pack_float4_u2(make_float4(
            (v.x - mean) * inv * g.x + z.x, (v.y - mean) * inv * g.y + z.y,
            (v.z - mean) * inv * g.z + z.z, (v.w - mean) * inv * g.w + z.w));
    }
}

extern "C" __global__ void asr_audio_qkv(
    const float* x, const float* bias,
    __half* q, __half* k, __half* v,
    AsrQkv p)
{
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4, d = p.heads * 64;
    if (t >= p.rows || idx >= 3 * d) return;
    float4 z = *reinterpret_cast<const float4*>(x + size_t(t) * 3 * d + idx);
    float4 b = *reinterpret_cast<const float4*>(bias + idx);
    uint2 value = tf_pack_float4_u2(make_float4(z.x + b.x, z.y + b.y, z.z + b.z, z.w + b.w));
    if (idx < d) {
        *(uint2*)(q + size_t(t) * d + idx) = value;
    } else {
        int component = idx % d, head = component / 64;
        __half* dst = idx < 2 * d ? k : v;
        *(uint2*)(dst + (size_t(head) * p.stride + t) * 64 + component % 64) = value;
    }
}

__device__ __forceinline__ float4 asr_rotate(
    float4 x, const float* w, const float2* rope, int lane, float eps)
{
    int hi = lane + 32;
    float inv = rsqrtf(tf_warp_sum(tf_dot4(x, x)) * (1.0f / 128.0f) + eps);
    x = make_float4(x.x * inv * w[lane], x.y * inv * w[hi],
                    x.z * inv * w[lane + 64], x.w * inv * w[hi + 64]);
    float2 cs0 = rope[lane], cs1 = rope[hi];
    return make_float4(x.x * cs0.x - x.z * cs0.y, x.y * cs1.x - x.w * cs1.y,
                  x.z * cs0.x + x.x * cs0.y, x.w * cs1.x + x.y * cs1.y);
}

extern "C" __global__ void asr_prefill_rope(
    const float* qkv, const float2* rope,
    const float* qw, const float* kw,
    __half* q, __half* k, __half* v,
    AsrQkv p)
{
    int total = p.heads + 2 * p.kv_heads;
    int t = blockIdx.x / total, head = blockIdx.x % total, i = threadIdx.x;
    const float* src = qkv + (size_t(t) * total + head) * 128;
    float4 x = make_float4(src[i], src[i + 32], src[i + 64], src[i + 96]);
    __half* dst;
    if (head < p.heads + p.kv_heads) {
        x = asr_rotate(x, head < p.heads ? qw : kw, rope + t * 64, i, p.eps);
    }
    if (head < p.heads) dst = q + (size_t(t) * p.heads + head) * 128;
    else if (head < p.heads + p.kv_heads) dst = k + (size_t(head - p.heads) * p.stride + t) * 128;
    else dst = v + (size_t(head - p.heads - p.kv_heads) * p.stride + t) * 128;
    dst[i] = __float2half(x.x); dst[i + 32] = __float2half(x.y); dst[i + 64] = __float2half(x.z); dst[i + 96] = __float2half(x.w);
}

extern "C" __global__ void asr_decode_rope(
    const AsrState* state,
    const float* qkv, const float2* rope,
    const float* qw, const float* kw,
    float* q, __half* k, __half* v,
    AsrQkv p)
{
    if (state->done) return;
    int t = state->pos, head = blockIdx.x, i = threadIdx.x;
    const float* src = qkv + head * 128;
    float4 x = make_float4(src[i], src[i + 32], src[i + 64], src[i + 96]);
    if (head < p.heads + p.kv_heads) {
        x = asr_rotate(x, head < p.heads ? qw : kw, rope + t * 64, i, p.eps);
    }
    if (head < p.heads) {
        float* dst = q + head * 128;
        dst[i] = x.x; dst[i + 32] = x.y; dst[i + 64] = x.z; dst[i + 96] = x.w;
    } else {
        __half* dst = head < p.heads + p.kv_heads
            ? k + (size_t(head - p.heads) * p.stride + t) * 128
            : v + (size_t(head - p.heads - p.kv_heads) * p.stride + t) * 128;
        dst[i] = __float2half(x.x); dst[i + 32] = __float2half(x.y); dst[i + 64] = __float2half(x.z); dst[i + 96] = __float2half(x.w);
    }
}

template <int DH, bool CAUSAL>
__device__ __forceinline__ void asr_flash(
    const __half* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
    __half* __restrict__ O, AsrAttention p)
{
    constexpr int LD = DH + 8, VLD = 24, NT = 2, DT = DH / 8, QT = 32;  // padded row stride (halves): conflict-free fragment loads
    __shared__ __align__(16) __half sK[16 * LD];
    __shared__ __align__(16) __half sVt[DH * VLD];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = (int)blockIdx.y, g = h / (p.heads / p.kv_heads);
    const int q0 = (int)blockIdx.x * QT, qw = q0 + warp * 16;
    const int gr = lane >> 2, c2 = (lane & 3) * 2;
    const int ldq = p.heads * DH;
    const float sl2 = p.scale * 1.4426950408889634f;
    const __half* kbase = Kc + ((size_t)g * p.stride + p.start) * DH;
    const __half* vbase = Vc + ((size_t)g * p.stride + p.start) * DH;

    // Q fragments (A operand, over the head dimension)
    uint32_t qa[DH / 16][4];
    {
        int ra = qw + gr, rb = qw + gr + 8;
        const __half* qra = Q + (size_t)(p.start + ra) * ldq + h * DH;
        const __half* qrb = Q + (size_t)(p.start + rb) * ldq + h * DH;
#pragma unroll
        for (int kk = 0; kk < DH / 16; ++kk) {
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                int col = kk * 16 + hi * 8 + c2;
                float2 va = (ra < p.length) ? __half22float2(*reinterpret_cast<const __half2*>(qra + col)) : make_float2(0.f, 0.f);
                float2 vb = (rb < p.length) ? __half22float2(*reinterpret_cast<const __half2*>(qrb + col)) : make_float2(0.f, 0.f);
                qa[kk][hi * 2 + 0] = asr_pack_h2(va.x, va.y);
                qa[kk][hi * 2 + 1] = asr_pack_h2(vb.x, vb.y);
            }
        }
    }
    float o[DT][4];
#pragma unroll
    for (int j = 0; j < DT; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; o[j][2] = 0.f; o[j][3] = 0.f; }
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    const int qa_abs = qw + gr, qb_abs = qa_abs + 8;
    const int kv_end = CAUSAL ? min(q0 + QT, p.length) : p.length;
    const int warp_last = qw + 15;  // largest position any row of this warp can see

    for (int j0 = 0; j0 < kv_end; j0 += 16) {
        __syncthreads();
        for (int i = tid; i < 16 * DH / 8; i += 64) {
            int key = i / (DH / 8), col = (i % (DH / 8)) * 8;
            int t = j0 + key;
            uint4 kk = make_uint4(0u, 0u, 0u, 0u), vv = kk;
            if (t < kv_end) {
                kk = *reinterpret_cast<const uint4*>(kbase + size_t(t) * DH + col);
                vv = *reinterpret_cast<const uint4*>(vbase + size_t(t) * DH + col);
            }
            *reinterpret_cast<uint4*>(sK + key * LD + col) = kk;
            const __half* values = reinterpret_cast<const __half*>(&vv);
#pragma unroll
            for (int e = 0; e < 8; ++e) sVt[(col + e) * VLD + key] = values[e];
        }
        __syncthreads();
        if ((CAUSAL && j0 > warp_last) || qw >= p.length) continue;  // whole tile masked for this warp

        float s[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
            const __half* krow = sK + (nt * 8 + gr) * LD + c2;
#pragma unroll
            for (int kk = 0; kk < DH / 16; ++kk) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + kk * 16);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + kk * 16 + 8);
                asr_mma(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
            }
        }
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int key = j0 + nt * 8 + c2;
            s[nt][0] = key >= kv_end || (CAUSAL && key > qa_abs) ? -INFINITY : s[nt][0] * sl2;
            s[nt][1] = key + 1 >= kv_end || (CAUSAL && key + 1 > qa_abs) ? -INFINITY : s[nt][1] * sl2;
            s[nt][2] = key >= kv_end || (CAUSAL && key > qb_abs) ? -INFINITY : s[nt][2] * sl2;
            s[nt][3] = key + 1 >= kv_end || (CAUSAL && key + 1 > qb_abs) ? -INFINITY : s[nt][3] * sl2;
            mx_a = fmaxf(mx_a, fmaxf(s[nt][0], s[nt][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[nt][2], s[nt][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        // A row whose every key so far is masked keeps m = -inf; use 0 as the exp2 reference.
        float ref_a = (mn_a == -INFINITY) ? 0.0f : mn_a, ref_b = (mn_b == -INFINITY) ? 0.0f : mn_b;
        float al_a = exp2f(m_a - ref_a), al_b = exp2f(m_b - ref_b);
        m_a = mn_a; m_b = mn_b;
        l_a *= al_a; l_b *= al_b;
#pragma unroll
        for (int j = 0; j < DT; ++j) { o[j][0] *= al_a; o[j][1] *= al_a; o[j][2] *= al_b; o[j][3] *= al_b; }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - ref_a); s[nt][1] = exp2f(s[nt][1] - ref_a);
            s[nt][2] = exp2f(s[nt][2] - ref_b); s[nt][3] = exp2f(s[nt][3] - ref_b);
            l_a += s[nt][0] + s[nt][1];
            l_b += s[nt][2] + s[nt][3];
        }
#pragma unroll
        for (int kj = 0; kj < NT / 2; ++kj) {   // 16 keys per k-step: S tiles 2kj, 2kj+1 -> A operand
            uint32_t a0 = asr_pack_h2(s[2 * kj][0], s[2 * kj][1]);
            uint32_t a1 = asr_pack_h2(s[2 * kj][2], s[2 * kj][3]);
            uint32_t a2 = asr_pack_h2(s[2 * kj + 1][0], s[2 * kj + 1][1]);
            uint32_t a3 = asr_pack_h2(s[2 * kj + 1][2], s[2 * kj + 1][3]);
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                const __half* vrow = sVt + (dt * 8 + gr) * VLD + kj * 16 + c2;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vrow);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vrow + 8);
                asr_mma(o[dt][0], o[dt][1], o[dt][2], o[dt][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    float inv_a = 1.0f / fmaxf(l_a, 1e-20f), inv_b = 1.0f / fmaxf(l_b, 1e-20f);
    int ra = qw + gr, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        int col = h * DH + dt * 8 + c2;
        if (ra < p.length) *reinterpret_cast<uint32_t*>(O + (size_t)(p.start + ra) * ldq + col) = asr_pack_h2(o[dt][0] * inv_a, o[dt][1] * inv_a);
        if (rb < p.length) *reinterpret_cast<uint32_t*>(O + (size_t)(p.start + rb) * ldq + col) = asr_pack_h2(o[dt][2] * inv_b, o[dt][3] * inv_b);
    }
}

extern "C" __global__ void __launch_bounds__(64) asr_audio_flash(
    const __half* q, const __half* k, const __half* v, __half* out, AsrAttention p)
{
    asr_flash<64, false>(q, k, v, out, p);
}

extern "C" __global__ void __launch_bounds__(64) asr_text_flash(
    const __half* q, const __half* k, const __half* v, __half* out, AsrAttention p)
{
    asr_flash<128, true>(q, k, v, out, p);
}

// =========================================================================
// Codes of a Qwen3-TTS frame. Blocks of 256 threads.

// As in tf_qwen3_tts.h.
struct TtsCall { int text_rows, vocab, eos, min_new, top_k, sub_top_k; float inv_t, sub_inv_t, penalty; };
#define Tts_DIM 2048
#define Tts_SUB_DIM 1024
#define Tts_VOCAB 3072
#define Tts_SUB_VOCAB 2048
#define Tts_GROUPS 16
#define Tts_DRAW_ROWS 4

__device__ __forceinline__ const float* tts_draws(const float* draws, int frame, int group, int rows, int row) {
    return draws + ((size_t)(frame % Tts_DRAW_ROWS) * Tts_GROUPS + group) * rows * Tts_VOCAB + (size_t)row * (group ? Tts_SUB_VOCAB : Tts_VOCAB);
}

// The largest softmax(s / t) / e over the k largest s, with e from an exponential distribution: torch.multinomial of one
// sample. The best of all is mostly among those k. If it is not, nothing at or below it is, and the search goes on above.
__device__ __forceinline__ int tts_pick(const float* s, const float* e, int V, int k, float inv_t, float* red, int* redi) {
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float above = -INFINITY;
    int pick = 0;
    for (int round = 0; round < V; ++round) {
        float best = -INFINITY;
        int at = 0x7fffffff;
        for (int i = tid; i < V; i += 256) {
            if (!(s[i] > above)) continue;
            float v = s[i] * inv_t - logf(e[i]);
            if (v > best) { best = v; at = i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ob = __shfl_down_sync(0xffffffffu, best, off);
            int oi = __shfl_down_sync(0xffffffffu, at, off);
            if (ob > best || (ob == best && oi < at)) { best = ob; at = oi; }
        }
        if (lane == 0) { red[warp] = best; redi[warp] = at; }
        __syncthreads();
        best = red[0]; at = redi[0];
        for (int w = 1; w < 8; ++w) if (red[w] > best || (red[w] == best && redi[w] < at)) { best = red[w]; at = redi[w]; }
        __syncthreads();
        if (at >= V) break;
        pick = at;
        const float mine = s[at];
        int larger = 0;
        for (int i = tid; i < V; i += 256) larger += s[i] > mine;
        larger = (int)tf_warp_sum((float)larger);
        if (lane == 0) redi[warp] = larger;
        __syncthreads();
        larger = 0;
        for (int w = 0; w < 8; ++w) larger += redi[w];
        __syncthreads();
        if (larger < k) break;
        above = mine;
    }
    return pick;
}

// A call has up to 32 texts, the rows here, and a block works on one of them. A row that ended stays in its place until the
// last one ends: its codes are the end mark, then zeros, and its states are zeros.

// The normed state of the last position, for the caller and for the small decoder, whose input starts from its bias.
extern "C" __global__ void tts_hidden(const AsrState* __restrict__ st, const float4* __restrict__ x, const float4* __restrict__ w,
                                      const float4* __restrict__ bias, float4* __restrict__ h, float4* __restrict__ states, float4* __restrict__ sub_x, int rows) {
    __shared__ float red[8];
    const int tid = (int)threadIdx.x, D4 = Tts_DIM / 4, row = (int)blockIdx.x;
    st += row;
    x += (size_t)row * D4;
    h += (size_t)row * D4;
    sub_x += (size_t)row * (Tts_SUB_DIM / 4);
    states += ((size_t)st->step * rows + row) * D4;
    if (st->done) {
        for (int i = tid; i < D4; i += 256) states[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    float sq = 0.0f;
    for (int i = tid; i < D4; i += 256) sq += tf_dot4(x[i], x[i]);
    sq = tf_warp_sum(sq);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    sq = 0.0f;
    for (int i = 0; i < 8; ++i) sq += red[i];
    const float inv = rsqrtf(sq / (float)Tts_DIM + st->rms_eps);
    for (int i = tid; i < D4; i += 256) {
        float4 v = x[i], g = w[i];
        v = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
        h[i] = v;
        states[i] = v;
    }
    for (int i = tid; i < Tts_SUB_DIM / 4; i += 256) sub_x[i] = bias[i];
}

// The first code of a frame. The upper 1024 entries of the vocabulary are marks, of which only the end mark may come.
extern "C" __global__ void tts_token(AsrState* __restrict__ st, const TtsCall* __restrict__ call, const float* __restrict__ logits,
                                     const float* __restrict__ draws, unsigned char* __restrict__ seen, int* __restrict__ codes, int rows) {
    __shared__ float s[Tts_VOCAB], red[8];
    __shared__ int redi[8];
    const int tid = (int)threadIdx.x, row = (int)blockIdx.x;
    st += row;
    const int step = st->step;
    codes += ((size_t)step * rows + row) * Tts_GROUPS;
    if (st->done) {
        __syncthreads();
        if (tid == 0) {
            codes[0] = call->eos;
            st->step = step + 1;
        }
        return;
    }
    logits += (size_t)row * Tts_VOCAB;
    seen += (size_t)row * Tts_VOCAB;
    for (int i = tid; i < Tts_VOCAB; i += 256) {
        float v = logits[i];
        if (seen[i]) v = v < 0.0f ? v * call->penalty : v / call->penalty;
        if (i >= Tts_SUB_VOCAB && (i != call->eos || step < call->min_new)) v = -INFINITY;
        s[i] = v;
    }
    __syncthreads();
    const int token = tts_pick(s, tts_draws(draws, step, 0, rows, row), Tts_VOCAB, call->top_k, call->inv_t, red, redi);
    __syncthreads();
    if (tid == 0) {
        codes[0] = token;
        seen[token] = 1;
        st->cur_tok = token;
        st->pos = st->pos + 1;
        st->step = step + 1;
        st->done = token == call->eos || step + 1 >= st->max_steps;
    }
}

// The next input of the small decoder, the embedding of a code, with its norm for the first layer as from tts_rows_norm.
// Blocks of 256 threads.
__device__ __forceinline__ void tts_embed(const AsrState* st, int row, const float* from, float* x, const float* g, void* normed, float* by, int half) {
    __shared__ float sums[8];
    const int tid = (int)threadIdx.x;
    const float4 v = reinterpret_cast<const float4*>(from)[tid], w = reinterpret_cast<const float4*>(g)[tid];
    const size_t at = (size_t)row * (Tts_SUB_DIM / 4) + tid;
    reinterpret_cast<float4*>(x)[at] = v;
    float sum = tf_warp_sum(tf_dot4(v, v));
    if ((tid & 31) == 0) sums[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sum += sums[i];
    const float inv = rsqrtf(sum / (float)Tts_SUB_DIM + st[row].rms_eps);
    const float4 y = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    if (half) reinterpret_cast<uint2*>(normed)[at] = tf_pack_float4_u2(y);
    else reinterpret_cast<float4*>(normed)[at] = y;
    if (tid == 0) by[row] = inv;
}

extern "C" __global__ void tts_first(const AsrState* __restrict__ st, const float* __restrict__ table, float* __restrict__ sub_x,
                                     const float* __restrict__ g, void* __restrict__ normed, float* __restrict__ by, int half) {
    const int row = (int)blockIdx.x;
    if (st[row].done) return;
    tts_embed(st, row, table + (size_t)st[row].cur_tok * Tts_SUB_DIM, sub_x, g, normed, by, half);
}

extern "C" __global__ void tts_code(const AsrState* __restrict__ st, const TtsCall* __restrict__ call, const float* __restrict__ logits,
                                    const float* __restrict__ draws, const float* __restrict__ table, int* __restrict__ codes,
                                    float* __restrict__ sub_x, const float* __restrict__ g, void* __restrict__ normed, float* __restrict__ by, int half,
                                    int group, int rows) {
    __shared__ float s[Tts_SUB_VOCAB], red[8];
    __shared__ int redi[8];
    const int tid = (int)threadIdx.x, row = (int)blockIdx.x, frame = st[row].step - 1;
    codes += ((size_t)frame * rows + row) * Tts_GROUPS + group;
    if (st[row].done) {
        if (tid == 0) *codes = 0;
        return;
    }
    for (int i = tid; i < Tts_SUB_VOCAB; i += 256) s[i] = logits[(size_t)row * Tts_SUB_VOCAB + i];
    __syncthreads();
    const int code = tts_pick(s, tts_draws(draws, frame, group, rows, row), Tts_SUB_VOCAB, call->sub_top_k, call->sub_inv_t, red, redi);
    if (tid == 0) *codes = code;
    tts_embed(st, row, table + (size_t)code * Tts_SUB_DIM, sub_x, g, normed, by, half);
}

// The next input of the talker: the embeddings of the 16 codes and of the next piece of text, or of padding after its end.
extern "C" __global__ void tts_frame(const AsrState* __restrict__ st, const TtsCall* __restrict__ call, const __half* __restrict__ first,
                                     const __half* __restrict__ others, const float* __restrict__ text, const int* __restrict__ codes,
                                     float* __restrict__ x, int rows) {
    const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x), row = (int)blockIdx.y, frame = st[row].step - 1;
    if (st[row].done || d >= Tts_DIM) return;
    codes += ((size_t)frame * rows + row) * Tts_GROUPS;
    float v = __half2float(first[(size_t)codes[0] * Tts_DIM + d]);
    for (int g = 1; g < Tts_GROUPS; ++g) v += __half2float(others[((size_t)(g - 1) * Tts_SUB_VOCAB + codes[g]) * Tts_DIM + d]);
    x[(size_t)row * Tts_DIM + d] = v + text[((size_t)row * call->text_rows + min(frame, call->text_rows - 1)) * Tts_DIM + d];
}

// Steps of one or more rows, each with a cache and a position of its own: at, or that of its state if at < 0. One pass over
// the weights serves all rows, as reading them takes most of the time. X of more than eight rows is FP16, of fewer FP32.
// by: null, or where the factor of each row goes.
extern "C" __global__ void tts_rows_norm(const AsrState* __restrict__ st, const float4* __restrict__ x, const float4* __restrict__ w, void* __restrict__ y,
                                         float* __restrict__ by, int D, int half) {
    const float inv = asr_dense_norm_row(st, x, w, D, [&](size_t i, float4 v) {
        if (half) reinterpret_cast<uint2*>(y)[i] = tf_pack_float4_u2(v);
        else reinterpret_cast<float4*>(y)[i] = v;
    });
    if (by && inv != 0.0f && threadIdx.x == 0) by[blockIdx.x] = inv;
}

// Rotary positions and attention of one row, the third dimension of the grid, the others as in asr_dense_attention. Each
// block makes the two queries that it needs, and the one with the newest position adds its key and value to the caches: a
// kernel before this one would take longer to start and end than to run.
extern "C" __global__ void __launch_bounds__(256) tts_rows_attention(const AsrState* st, int at, const float* qkv, const float2* rope, const float* qw, const float* kw,
        float* q, __half* Kc, __half* Vc, float* partials, unsigned* arrivals, void* out, int half, AsrDecAttnParams p, float eps) {
    const int split = (int)blockIdx.x, g = (int)blockIdx.y, row = (int)blockIdx.z, last = at < 0 ? st[row].pos : at;
    if (st[row].done || split * 256 > last) return;
    const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
    const size_t head = (size_t)row * p.KVH + g, base = (head * p.max_pos + split * 256) * 128;
    q += head * 256;
    if (warp < 2 || (warp < 4 && split == last / 256)) {  // two queries, the key, the value
        const float* src = qkv + ((size_t)row * (p.H + 2 * p.KVH) + (warp < 2 ? 2 * g + warp : p.H + (warp - 2) * p.KVH + g)) * 128;
        float4 x = make_float4(src[lane], src[lane + 32], src[lane + 64], src[lane + 96]);
        if (warp < 3) x = asr_rotate(x, warp < 2 ? qw : kw, rope + (size_t)last * 64, lane, eps);
        if (warp < 2) {
            float* to = q + warp * 128;
            to[lane] = x.x; to[lane + 32] = x.y; to[lane + 64] = x.z; to[lane + 96] = x.w;
        } else {
            __half* to = (warp == 2 ? Kc : Vc) + (head * p.max_pos + last) * 128;
            to[lane] = __float2half(x.x); to[lane + 32] = __float2half(x.y); to[lane + 64] = __float2half(x.z); to[lane + 96] = __float2half(x.w);
        }
    }
    __syncthreads();
    tf_attend<2, 128>(q, 128, Kc, Vc, [&](int t) { return base + (size_t)t * 128; }, min(256, last + 1 - split * 256), split, last / 256 + 1,
        partials + head * 2 * gridDim.x * 130, arrivals + head, 2, [] { return 2; }, p.scale, [&](int b, int d, float y) {
            const size_t to = (head * 2 + b) * 128 + d;
            if (half) reinterpret_cast<__half*>(out)[to] = __float2half(y);
            else reinterpret_cast<float*>(out)[to] = y;
        });
}

// Attention at the first two positions of a text at once, where row and rows + row of qkv and out are those of text `row`, the
// second dimension of the grid. The first position sees only itself, so its result is its value and its queries are not made.
extern "C" __global__ void tts_pair_attention(const float* __restrict__ qkv, const float2* __restrict__ rope, const float* __restrict__ qw, const float* __restrict__ kw,
                                              __half* __restrict__ Kc, __half* __restrict__ Vc, float* __restrict__ out, AsrDecAttnParams p, int rows, float eps) {
    __shared__ float4 part[6][32];  // two queries of the second position, the key and then the value of each position
    __shared__ float score[2][2];
    const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5, g = (int)blockIdx.x, row = (int)blockIdx.y;
    if (warp < 6) {
        const int at = warp < 2 ? 1 : warp & 1;
        const float* src = qkv + ((size_t)(row + at * rows) * (p.H + 2 * p.KVH) + (warp < 2 ? 2 * g + warp : p.H + (warp < 4 ? 0 : p.KVH) + g)) * 128;
        float4 x = make_float4(src[lane], src[lane + 32], src[lane + 64], src[lane + 96]);
        if (warp < 4) x = asr_rotate(x, warp < 2 ? qw : kw, rope + at * 64, lane, eps);
        if (warp >= 2) {
            __half* to = (warp < 4 ? Kc : Vc) + (((size_t)row * p.KVH + g) * p.max_pos + at) * 128;
            const __half h[4] = { __float2half(x.x), __float2half(x.y), __float2half(x.z), __float2half(x.w) };
            to[lane] = h[0]; to[lane + 32] = h[1]; to[lane + 64] = h[2]; to[lane + 96] = h[3];
            x = make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
        }
        part[warp][lane] = x;
    }
    __syncthreads();
    if (warp < 4) {
        const float s = tf_warp_sum(tf_dot4(part[warp >> 1][lane], part[2 + (warp & 1)][lane]));
        if (lane == 0) score[warp >> 1][warp & 1] = s * p.scale;
    }
    __syncthreads();
    if (warp >= 4) return;
    const int b = warp >> 1, at = warp & 1;
    float4 y = part[4][lane];
    if (at) {
        const float4 v = part[5][lane];
        const float e = __expf(tf_clampf(score[b][0] - score[b][1], -80.0f, 80.0f)), w1 = 1.0f / (1.0f + e), w0 = e * w1;
        y = make_float4(w0 * y.x + w1 * v.x, w0 * y.y + w1 * v.y, w0 * y.z + w1 * v.z, w0 * y.w + w1 * v.w);
    }
    out += ((size_t)(row + at * rows) * p.H + 2 * g + b) * 128 + lane;
    out[0] = y.x; out[32] = y.y; out[64] = y.z; out[96] = y.w;
}

// Asks for the first pieces of 32 bytes of the weights that the next product reads. A product keeps the memory of the card
// busy, but between two of them it would wait: while the last blocks end, while a kernel starts, and during an attention
// step. The hint does not hold up this kernel, and the weights go to L2 in that time. The last blocks ask, as what the first
// ones ask for would be gone from L2 when it is needed.
struct TtsAhead { const char* w; int pieces; };
__device__ __forceinline__ void tts_ask(TtsAhead next) {
    const int askers = min((int)gridDim.x, 64), block = (int)blockIdx.x - ((int)gridDim.x - askers), stride = askers * (int)blockDim.x;
    if (block < 0) return;
    for (int i = block * (int)blockDim.x + (int)threadIdx.x; i < next.pieces; i += stride)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(next.w + (size_t)i * 32));
}

// Grid and epi as in asr_dense_project, for up to eight rows. Those that ended are computed too, and nothing reads them.
template <int TILES>
__device__ __forceinline__ void tts_rows_project(const float* X, const uint4* W, float* Y, AsrDense p, int rows) {
    float gate[2] = {};
    tf_project_tiles<TILES, 12>(X, W, nullptr, nullptr, p.epi == 1 ? Y : nullptr, p.N, p.K, rows, [&] { return rows; },
        [&](int n, int b, float y) {
            if (p.epi != 2) Y[(size_t)b * p.N + n] = y;
            else if ((n & 8) == 0) gate[b & 1] = asr_silu(y);
            else Y[(size_t)b * (p.N / 2) + (n >> 4) * 8 + (n & 7)] = gate[b & 1] * y;
        }, p.scale);
}
extern "C" __global__ void tts_rows_project8(const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, AsrDense p, int rows, TtsAhead ahead) {
    tts_rows_project<8>(X, W, Y, p, rows);
    tts_ask(ahead);
}
extern "C" __global__ void tts_rows_project16(const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, AsrDense p, int rows, TtsAhead ahead) {
    tts_rows_project<16>(X, W, Y, p, rows);
    tts_ask(ahead);
}
extern "C" __global__ void tts_rows_project32(const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, AsrDense p, int rows, TtsAhead ahead) {
    tts_rows_project<32>(X, W, Y, p, rows);
    tts_ask(ahead);
}

// A norm between two products without a kernel of its own, for up to eight rows. The product that adds to the residual x
// also writes `next` = x g by[row], where g holds the weights of the norm and by[row] is the factor of the norm before, and
// for each 16 values the sum of (x by[row])^2. So `next` has about the size that it should have, and the product after it
// multiplies its results by the rest of the factor: from[row] is by[row], to[row] the factor of this norm.
template <int TILES>
__device__ __forceinline__ void tts_rows_residual(const float* X, const uint4* W, float* Y, const float* g, const float* by, float* next, float* squares, AsrDense p, int rows) {
    const int lane = (int)threadIdx.x & 31, n = (int)blockIdx.x * 16 + (lane >> 2), pair = (lane & 3) * 2;
    const float weight[2] = { g[n], g[n + 8] }, scale[2] = { by[min(pair, rows - 1)], by[min(pair + 1, rows - 1)] };
    float sum[2] = {};
    tf_project_tiles<TILES, 12>(X, W, nullptr, nullptr, Y, p.N, p.K, rows, [&] { return rows; }, [&](int to, int b, float y) {
        const size_t at = (size_t)b * p.N + to;
        Y[at] = y;
        y *= scale[b & 1];
        next[at] = y * weight[(to >> 3) & 1];
        sum[b & 1] += y * y;
    }, p.scale);
    if (threadIdx.x >= 32) return;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int d = 16; d > 2; d >>= 1) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], d);
        if (lane < 4 && pair + i < rows) squares[(size_t)(pair + i) * (p.N / 16) + blockIdx.x] = sum[i];
    }
}
extern "C" __global__ void tts_rows_residual16(const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, const float* __restrict__ g,
                                               const float* __restrict__ by, float* __restrict__ next, float* __restrict__ squares, AsrDense p, int rows, TtsAhead ahead) {
    tts_rows_residual<16>(X, W, Y, g, by, next, squares, p, rows);
    tts_ask(ahead);
}
extern "C" __global__ void tts_rows_residual32(const float* __restrict__ X, const uint4* __restrict__ W, float* __restrict__ Y, const float* __restrict__ g,
                                               const float* __restrict__ by, float* __restrict__ next, float* __restrict__ squares, AsrDense p, int rows, TtsAhead ahead) {
    tts_rows_residual<32>(X, W, Y, g, by, next, squares, p, rows);
    tts_ask(ahead);
}

// K is 1024 in tiles of 8 or 2048 in tiles of 16, so all weights are on their way at once or nearly, and the first threads of
// the block have one for every four sums of eight rows.
template <int TILES>
__device__ __forceinline__ void tts_rows_normed(const float* __restrict__ next, const uint4* __restrict__ W, float* __restrict__ Y, const float* __restrict__ squares,
                                           const float* __restrict__ from, float* __restrict__ to, AsrDense p, int rows, float eps, TtsAhead ahead) {
    __shared__ float total[8];
    const int tid = (int)threadIdx.x, lane = tid & 31, pair = (lane & 3) * 2, lanes = p.K / 64, row = tid / lanes;
    const float scale[2] = { from[min(pair, rows - 1)], from[min(pair + 1, rows - 1)] };
    const float4 v = row < rows ? reinterpret_cast<const float4*>(squares)[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float gate[2] = {};
    tf_project_tiles<TILES, 12>(next, W, nullptr, nullptr, nullptr, p.N, p.K, rows, [&] {
        float sum = v.x + v.y + v.z + v.w;
        for (int d = lanes / 2; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        if (tid % lanes == 0 && row < 8) total[row] = sum;  // read after the barrier behind the products
        return rows;
    }, [&](int n, int b, float y) {
        const float s = scale[b & 1], rest = rsqrtf(total[b] / (float)p.K + eps * s * s);
        y *= rest;
        if (n == 0) to[b] = s * rest;
        if (p.epi != 2) Y[(size_t)b * p.N + n] = y;
        else if ((n & 8) == 0) gate[b & 1] = asr_silu(y);
        else Y[(size_t)b * (p.N / 2) + (n >> 4) * 8 + (n & 7)] = gate[b & 1] * y;
    }, p.scale);
    tts_ask(ahead);
}

extern "C" __global__ void tts_rows_normed16(const float* __restrict__ next, const uint4* __restrict__ W, float* __restrict__ Y, const float* __restrict__ squares,
                                             const float* __restrict__ from, float* __restrict__ to, AsrDense p, int rows, float eps, TtsAhead ahead) {
    tts_rows_normed<16>(next, W, Y, squares, from, to, p, rows, eps, ahead);
}
extern "C" __global__ void tts_rows_normed8(const float* __restrict__ next, const uint4* __restrict__ W, float* __restrict__ Y, const float* __restrict__ squares,
                                            const float* __restrict__ from, float* __restrict__ to, AsrDense p, int rows, float eps, TtsAhead ahead) {
    tts_rows_normed<8>(next, W, Y, squares, from, to, p, rows, eps, ahead);
}

// The same for up to 8 * EIGHTS rows: tf_project_tiles with every tile of W used EIGHTS times. X and the output of SwiGLU,
// times act_scale, are FP16.
template <int TILES, int EIGHTS>
__device__ __forceinline__ void tts_wide_project(const __half* X, const uint4* W, void* Y, AsrDense p, int rows, float act_scale) {
    constexpr int AHEAD = EIGHTS > 2 ? 8 : 12; // tiles a warp has on their way at once
    __shared__ float4 parts[12][EIGHTS][32];
    const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5, warps = (int)blockDim.x >> 5, row = lane >> 2, pair = (lane & 3) * 2;
    const int n[2] = { (int)blockIdx.x * 16 + row, (int)blockIdx.x * 16 + row + 8 };
    const unsigned* x = reinterpret_cast<const unsigned*>(X + (size_t)row * p.K + warp * 16 * TILES + pair);
    const uint4* w = W + (size_t)blockIdx.x * (p.K / 2 * 3) + warp * (TILES / 4 * 3) * 32 + lane;
    float* sums = reinterpret_cast<float*>(Y);

    uint4 a[AHEAD];
    unsigned rest[3], in[AHEAD][EIGHTS][2];
    auto load = [&](int i) {
        if (i % 4 < 3) a[i % AHEAD] = w[32 * (i / 4 * 3 + i % 4)];
        #pragma unroll
        for (int e = 0; e < EIGHTS; ++e)
            #pragma unroll
            for (int j = 0; j < 2; ++j) in[i % AHEAD][e][j] = e * 8 + row < rows ? x[(size_t)e * 4 * p.K + 8 * i + 4 * j] : 0u;
    };
    float own[EIGHTS][4] = {};
    #pragma unroll
    for (int i = 0; i < AHEAD; ++i) load(i);
    if (warp == 0 && p.epi == 1) {
        #pragma unroll
        for (int i = 0; i < 4 * EIGHTS; ++i) {
            const int b = i / 4 * 8 + pair + (i & 1);
            if (b < rows) own[i / 4][i % 4] = sums[(size_t)b * p.N + n[(i >> 1) & 1]];
        }
    }
    float4 d[EIGHTS];
    #pragma unroll
    for (int e = 0; e < EIGHTS; ++e) d[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < TILES; ++i) {
        uint4 ai = a[i % AHEAD];
        if (i % 4 < 3) {
            rest[i % 4] = ai.w;
            ai = tf_unpack12(ai.x, ai.y, ai.z);
        } else {
            ai = tf_unpack12(rest[0], rest[1], rest[2]);
        }
        unsigned now[EIGHTS][2];
        #pragma unroll
        for (int e = 0; e < EIGHTS; ++e) { now[e][0] = in[i % AHEAD][e][0]; now[e][1] = in[i % AHEAD][e][1]; }
        if (i + AHEAD < TILES) load(i + AHEAD);
        #pragma unroll
        for (int e = 0; e < EIGHTS; ++e)
            tf_mma_m16n8k16_f16_f32_compat(d[e].x, d[e].y, d[e].z, d[e].w, ai.x, ai.y, ai.z, ai.w, now[e][0], now[e][1], d[e].x, d[e].y, d[e].z, d[e].w);
    }
    #pragma unroll
    for (int e = 0; e < EIGHTS; ++e) parts[warp][e][lane] = d[e];
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int e = 0; e < EIGHTS; ++e) {
        float sum[4] = {}, gate[2] = {};
        for (int j = 0; j < warps; ++j) {
            const float4 part = parts[j][e][lane];
            sum[0] += part.x;
            sum[1] += part.y;
            sum[2] += part.z;
            sum[3] += part.w;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int to = n[i >> 1], b = e * 8 + pair + (i & 1);
            const float y = own[e][i] + sum[i] * p.scale;
            if (b >= rows) continue;
            if (p.epi != 2) sums[(size_t)b * p.N + to] = y;
            else if (i < 2) gate[i] = asr_silu(y) * act_scale;
            else reinterpret_cast<__half*>(Y)[(size_t)b * (p.N / 2) + (to >> 4) * 8 + (to & 7)] = __float2half(gate[i - 2] * y);
        }
    }
}
#define Tts_WIDE(name, TILES, EIGHTS) \
    extern "C" __global__ void name(const __half* __restrict__ X, const uint4* __restrict__ W, void* __restrict__ Y, AsrDense p, int rows, float act_scale, TtsAhead ahead) { \
        tts_wide_project<TILES, EIGHTS>(X, W, Y, p, rows, act_scale); \
        tts_ask(ahead); \
    }
Tts_WIDE(tts_wide16_2, 16, 2)
Tts_WIDE(tts_wide16_4, 16, 4)
Tts_WIDE(tts_wide32_2, 32, 2)
Tts_WIDE(tts_wide32_4, 32, 4)

// Prompts of several rows, one after the other without padding. place: of every position, its row and its place there.
extern "C" __global__ void tts_prompt_rope(const float* __restrict__ qkv, const int2* __restrict__ place, const float2* __restrict__ rope,
                                           const float* __restrict__ qw, const float* __restrict__ kw, __half* __restrict__ q, __half* __restrict__ k,
                                           __half* __restrict__ v, AsrQkv p) {
    const int total = p.heads + 2 * p.kv_heads, m = (int)(blockIdx.x / total), head = (int)(blockIdx.x % total), i = (int)threadIdx.x;
    const float* src = qkv + ((size_t)m * total + head) * 128;
    float4 x = make_float4(src[i], src[i + 32], src[i + 64], src[i + 96]);
    const int2 of = place[m];
    if (head < p.heads + p.kv_heads) x = asr_rotate(x, head < p.heads ? qw : kw, rope + (size_t)of.y * 64, i, p.eps);
    __half* to = q + ((size_t)m * p.heads + head) * 128;
    if (head >= p.heads) {
        const int own = head - p.heads, value = own >= p.kv_heads;
        to = (value ? v : k) + (((size_t)of.x * p.kv_heads + own - value * p.kv_heads) * p.stride + of.y) * 128;
    }
    to[i] = __float2half(x.x); to[i + 32] = __float2half(x.y); to[i + 64] = __float2half(x.z); to[i + 96] = __float2half(x.w);
}

// asr_text_flash with the row as the third dimension of the grid. spans: of every row, its first position and their number.
extern "C" __global__ void __launch_bounds__(64) tts_prompt_flash(const __half* q, const __half* k, const __half* v, __half* out, const int2* spans, AsrAttention p) {
    const int2 span = spans[blockIdx.z];
    if ((int)blockIdx.x * 32 >= span.y) return;
    p.length = span.y;
    const size_t from = (size_t)span.x * p.heads * 128, cache = (size_t)blockIdx.z * p.kv_heads * p.stride * 128;
    asr_flash<128, true>(q + from, k + cache, v + cache, out + from, p);
}

// =========================================================================
// Qwen3-TTS: the convolutions that turn frames into a waveform
// =========================================================================
struct TtsConv { int length, in, out, period, taps, dilation, flags; };
#define Tts_ADD 1    // add the residual
#define Tts_KEEP 2   // the sum becomes the residual
#define Tts_SNAKE 4  // x + sin(a x)^2 / b, with snake = (a, 1 / b) of each channel

// Causal convolution of X [texts, length, in] with W [taps, out, in], in FP16 with sums in FP32, then bias, residual and
// activation. A transposed convolution of stride r and 2 r taps is one with two taps and r times the channels, whose rows are
// r rows of the output: `period` is the number of channels of those. Grid (out / 96, length / 128, texts), 12 warps. A block
// holds 32 channels of its rows and of those before them, and the weights of the taps pass by in two buffers.
extern "C" __global__ void __launch_bounds__(384) tts_conv(const __half* __restrict__ X, const __half* __restrict__ W, const float* __restrict__ bias,
        const float2* __restrict__ snake, __half* __restrict__ residual, __half* __restrict__ Y, TtsConv p) {
    constexpr int ROWS = 128, COLS = 96, TM = 2, TN = 4, STRIDE = 40, THREADS = 384; // STRIDE: of 32 values, so that no two lanes share a bank
    __shared__ __align__(16) __half a[(ROWS + 54) * STRIDE], b[2][COLS * STRIDE];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp_m = (tid >> 5) / 3, warp_n = (tid >> 5) % 3;
    const int n0 = (int)blockIdx.x * COLS, t0 = (int)blockIdx.y * ROWS, before = (p.taps - 1) * p.dilation;
    const size_t text = (size_t)blockIdx.z * p.length;
    if (n0 >= p.out || t0 >= p.length) return;
    X += text * p.in;

    float d[TM][TN][4] = {};
    auto weights = [&](int tap, int k) {
        for (int i = tid; i < COLS * 4; i += THREADS) {
            const int row = i >> 2, at = (i & 3) * 8;
            const bool there = n0 + row < p.out;
            tf_cp_async_16_zero(b[tap & 1] + row * STRIDE + at, W + ((size_t)tap * p.out + (there ? n0 + row : 0)) * p.in + k + at, there);
        }
    };
    for (int k = 0; k < p.in; k += 32) {
        for (int i = tid; i < (ROWS + before) * 4; i += THREADS) {
            const int row = i >> 2, at = (i & 3) * 8, t = t0 - before + row;
            const bool there = t >= 0 && t < p.length;
            tf_cp_async_16_zero(a + row * STRIDE + at, X + (size_t)(there ? t : 0) * p.in + k + at, there);
        }
        weights(0, k);
        tf_cp_async_commit();
        tf_cp_async_wait_all();
        __syncthreads();
        for (int tap = 0; tap < p.taps; ++tap) {
            if (tap + 1 < p.taps) {
                weights(tap + 1, k);
                tf_cp_async_commit();
            }
            #pragma unroll
            for (int half = 0; half < 32; half += 16) {
                unsigned av[TM][4];
                #pragma unroll
                for (int m = 0; m < TM; ++m)
                    tf_ldmatrix_x4(av[m][0], av[m][1], av[m][2], av[m][3],
                                   a + (tap * p.dilation + (warp_m * TM + m) * 16 + (lane & 15)) * STRIDE + half + (lane >> 4) * 8);
                #pragma unroll
                for (int n = 0; n < TN; n += 2) {
                    unsigned bv[4];
                    tf_ldmatrix_x4(bv[0], bv[1], bv[2], bv[3], b[tap & 1] + ((warp_n * TN + n + (lane >> 4)) * 8 + (lane & 7)) * STRIDE + half + ((lane >> 3) & 1) * 8);
                    #pragma unroll
                    for (int m = 0; m < TM; ++m)
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            float* c = d[m][n + j];
                            tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], av[m][0], av[m][1], av[m][2], av[m][3], bv[2 * j], bv[2 * j + 1], c[0], c[1], c[2], c[3]);
                        }
                }
            }
            if (tap + 1 < p.taps) tf_cp_async_wait_all();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int col = n0 + (warp_n * TN + n) * 8 + (lane & 3) * 2;
        if (col >= p.out) continue;
        const int channel = col % p.period;
        const float2 add = *reinterpret_cast<const float2*>(bias + channel);
        const float4 wave = p.flags & Tts_SNAKE ? *reinterpret_cast<const float4*>(snake + channel) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int m = 0; m < 2 * TM; ++m) {
            const int t = t0 + warp_m * TM * 16 + m * 8 + (lane >> 2);
            if (t >= p.length) continue;
            const size_t to = (text + t) * p.out + col;
            float2 v = make_float2(d[m >> 1][n][(m & 1) * 2] + add.x, d[m >> 1][n][(m & 1) * 2 + 1] + add.y);
            if (p.flags & Tts_ADD) {
                const float2 r = __half22float2(*reinterpret_cast<const __half2*>(residual + to));
                v = make_float2(v.x + r.x, v.y + r.y);
            }
            if (p.flags & Tts_KEEP) *reinterpret_cast<__half2*>(residual + to) = __floats2half2_rn(v.x, v.y);
            if (p.flags & Tts_SNAKE) {
                const float s = sinf(v.x * wave.x), u = sinf(v.y * wave.z);
                v = make_float2(v.x + wave.y * s * s, v.y + wave.w * u * u);
            }
            *reinterpret_cast<__half2*>(Y + to) = __floats2half2_rn(v.x, v.y);
        }
    }
}

// The products of tts_unit and tts_wave: d += a b^T over 16 channels, for TM * 16 rows and TN * 8 columns of a warp.
template <int TM, int TN, int AS, int BS>
__device__ __forceinline__ void tts_mma(float (&d)[TM][TN][4], const __half* a, const __half* b, int warp_m, int warp_n) {
    const int lane = (int)threadIdx.x & 31;
    unsigned av[TM][4];
    #pragma unroll
    for (int m = 0; m < TM; ++m)
        tf_ldmatrix_x4(av[m][0], av[m][1], av[m][2], av[m][3], a + ((warp_m * TM + m) * 16 + (lane & 15)) * AS + (lane >> 4) * 8);
    #pragma unroll
    for (int n = 0; n < TN; n += 2) {
        unsigned bv[4];
        tf_ldmatrix_x4(bv[0], bv[1], bv[2], bv[3], b + ((warp_n * TN + n + (TN > 1 ? lane >> 4 : 0)) * 8 + (lane & 7)) * BS + ((lane >> 3) & 1) * 8);
        #pragma unroll
        for (int m = 0; m < TM; ++m)
            #pragma unroll
            for (int j = 0; j < (TN > 1 ? 2 : 1); ++j) {
                float* c = d[m][n + j];
                tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], av[m][0], av[m][1], av[m][2], av[m][3], bv[2 * j], bv[2 * j + 1], c[0], c[1], c[2], c[3]);
            }
    }
}

__device__ __forceinline__ float2 tts_snake(float2 v, const float2* snake) {
    const float4 p = *reinterpret_cast<const float4*>(snake);
    const float s = sinf(v.x * p.x), u = sinf(v.y * p.z);
    return make_float2(v.x + p.y * s * s, v.y + p.w * u * u);
}

// The products of a block of tts_unit_96 between its rows a and all taps of W, of which b holds two times C rows of 16 at once.
// Calls write(row, column, two sums). A template and no generic lambda, as some versions of NVRTC take those for host code.
struct TtsUnitTile { enum { C = 96, ROWS = 128, WARPS_M = 4, WARPS_N = 3, THREADS = WARPS_M * WARPS_N * 32, TM = ROWS / 16 / WARPS_M, TN = C / 8 / WARPS_N, AS = C + 8, BS = 24 }; };
template <class Write>
__device__ __forceinline__ void tts_unit_products(const __half* a, __half* b, const __half* W, int taps, int dilation, Write write) {
    using T = TtsUnitTile;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp_m = (tid >> 5) / T::WARPS_N, warp_n = (tid >> 5) % T::WARPS_N, steps = T::C / 16 * taps;
    float d[T::TM][T::TN][4] = {};
    auto load = [&](int step) {
        const __half* from = W + (size_t)(step % taps) * T::C * T::C + step / taps * 16;
        for (int i = tid; i < T::C * 2; i += T::THREADS) tf_cp_async_cg_16(b + ((step & 1) * T::C + (i >> 1)) * T::BS + (i & 1) * 8, from + (size_t)(i >> 1) * T::C + (i & 1) * 8);
        tf_cp_async_commit();
    };
    load(0);
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            load(step + 1);
            tf_cp_async_wait_group<1>();
        } else tf_cp_async_wait_all();
        __syncthreads();
        tts_mma<T::TM, T::TN, T::AS, T::BS>(d, a + step % taps * dilation * T::AS + step / taps * 16, b + (step & 1) * T::C * T::BS, warp_m, warp_n);
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < T::TN; ++n)
        #pragma unroll
        for (int m = 0; m < 2 * T::TM; ++m)
            write(warp_m * T::TM * 16 + m * 8 + (lane >> 2), (warp_n * T::TN + n) * 8 + (lane & 3) * 2, make_float2(d[m >> 1][n][(m & 1) * 2], d[m >> 1][n][(m & 1) * 2 + 1]));
}

// A residual unit of 96 channels: y = x + conv1(snake(conv7(snake(x)))), and with `last` the activation after it. Alone, the two
// convolutions pass the rows through memory six times, which takes as long as their products if there are so few channels. Here a
// block holds all C channels of its rows, so x comes in once and y goes out once. With 192 channels this gains nothing: the
// products take four times as long and the copies only twice, and the shared memory holds fewer rows. Grid (length / 128, texts),
// and the launch gives a block 2 (C + 8) bytes for each of its rows and the 6 dilation before them, and 96 for each channel. A
// block should need less than half of the shared memory of an SM, so that one computes while another waits for its rows.
extern __shared__ __align__(16) __half tts_shared[];
struct TtsUnit { int length, dilation, last; };
extern "C" __global__ void __launch_bounds__(384) tts_unit_96(const __half* __restrict__ X, const float2* __restrict__ snake_in, const __half* __restrict__ W7, const float* __restrict__ bias7,
        const float2* __restrict__ snake_mid, const __half* __restrict__ W1, const float* __restrict__ bias1, const float2* __restrict__ snake_out,
        __half* __restrict__ Y, TtsUnit p) {
    constexpr int C = TtsUnitTile::C, ROWS = TtsUnitTile::ROWS, THREADS = TtsUnitTile::THREADS, AS = TtsUnitTile::AS, TAPS = 7;
    const int tid = (int)threadIdx.x;
    const int t0 = (int)blockIdx.x * ROWS, before = (TAPS - 1) * p.dilation;
    __half *const a = tts_shared, *const b = a + (ROWS + before) * AS;  // rows, and twice C rows of 16 weights
    const size_t text = (size_t)blockIdx.y * p.length;
    if (t0 >= p.length) return;
    X += text * C;
    Y += text * C;
    auto half2 = [](const __half* from) { return __half22float2(*reinterpret_cast<const __half2*>(from)); };
    auto add = [](float2 v, float2 u) { return make_float2(v.x + u.x, v.y + u.y); };

    for (int i = tid; i < (ROWS + before) * (C / 4); i += THREADS) {
        const int row = i / (C / 4), c = i % (C / 4) * 4, t = t0 - before + row;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t >= 0 && t < p.length) {
            v = tf_load_half4_as_float4(X + (size_t)t * C + c);
            const float2 u = tts_snake(make_float2(v.x, v.y), snake_in + c), w = tts_snake(make_float2(v.z, v.w), snake_in + c + 2);
            v = make_float4(u.x, u.y, w.x, w.y);
        }
        tf_store_float4_as_half4(a + row * AS + c, v);
    }
    tts_unit_products(a, b, W7, TAPS, p.dilation, [&](int row, int col, float2 v) {
        v = tts_snake(add(v, *reinterpret_cast<const float2*>(bias7 + col)), snake_mid + col);
        *reinterpret_cast<__half2*>(a + row * AS + col) = __floats2half2_rn(v.x, v.y);
    });
    tts_unit_products(a, b, W1, 1, p.dilation, [&](int row, int col, float2 v) {
        const int t = t0 + row;
        if (t >= p.length) return;
        v = add(add(v, *reinterpret_cast<const float2*>(bias1 + col)), half2(X + (size_t)t * C + col));
        if (p.last) v = tts_snake(v, snake_out + col);
        *reinterpret_cast<__half2*>(Y + (size_t)t * C + col) = __floats2half2_rn(v.x, v.y);
    });
}

// The last convolution, of 96 channels and 7 taps to one, between -1 and 1. A warp takes 32 of the 128 samples of a block.
extern "C" __global__ void __launch_bounds__(128) tts_wave(const __half* __restrict__ X, const __half* __restrict__ W, const float* __restrict__ bias, float* __restrict__ wave, int length) {
    constexpr int ROWS = 128, C = 96, AS = C + 8;
    __shared__ __align__(16) __half a[(ROWS + 6) * AS], b[7][8 * AS];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, t0 = (int)blockIdx.x * ROWS;
    const size_t text = (size_t)blockIdx.y * length;
    if (t0 >= length) return;
    for (int i = tid; i < (ROWS + 6) * 12; i += 128) {
        const int row = i / 12, c = i % 12 * 8, t = t0 - 6 + row;
        const bool there = t >= 0 && t < length;
        tf_cp_async_16_zero(a + row * AS + c, X + (text + (there ? t : 0)) * C + c, there);
    }
    // The products come in groups of eight columns, of which only the first has weights.
    for (int i = tid; i < 7 * 8 * 12; i += 128) {
        const int tap = i / 96, row = i / 12 % 8, c = i % 12 * 8;
        tf_cp_async_16_zero(b[tap] + row * AS + c, W + tap * C + c, row == 0);
    }
    tf_cp_async_commit();
    tf_cp_async_wait_all();
    __syncthreads();
    float d[2][1][4] = {};
    #pragma unroll 1
    for (int tap = 0; tap < 7; ++tap)
        #pragma unroll
        for (int k = 0; k < C; k += 16) tts_mma<2, 1, AS, AS>(d, a + tap * AS + k, b[tap] + k, warp, 0);
    if (lane & 3) return;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int t = t0 + warp * 32 + m * 8 + (lane >> 2);
        if (t < length) wave[text + t] = tf_clampf(d[m >> 1][0][(m & 1) * 2] + *bias, -1.0f, 1.0f);
    }
}

// The layers before those convolutions. Rows are [texts, length, channels].
// tables: of each of 16 codes the row of 512 values that it adds. codes: [texts, 16, length].
extern "C" __global__ void tts_codes(const long long* __restrict__ codes, const float* __restrict__ tables, __half* __restrict__ x, int length, int size) {
    const int i = (int)threadIdx.x, t = (int)blockIdx.x;
    const size_t text = blockIdx.y;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int g = 0; g < Tts_GROUPS; ++g) {
        const float4 v = reinterpret_cast<const float4*>(tables + ((size_t)g * size + codes[(text * Tts_GROUPS + g) * length + t]) * 512)[i];
        sum = make_float4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w);
    }
    reinterpret_cast<uint2*>(x + (text * length + t) * 512)[i] = tf_pack_float4_u2(sum);
}

// 16 heads of 64 values. A warp turns one head of q, k or v, which is in the FP32 rows [q, k, v] of qkv.
extern "C" __global__ void tts_codec_rope(const float* __restrict__ qkv, const float* __restrict__ inverse, __half* __restrict__ q, __half* __restrict__ k,
                                          __half* __restrict__ v, int rows, int length) {
    const int i = (int)threadIdx.x & 31, at = (int)(blockIdx.x * 8 + (threadIdx.x >> 5)), m = at / 48, part = at % 48 / 16, head = at % 16;
    if (m >= rows) return;
    const float* from = qkv + ((size_t)m * 48 + at % 48) * 64;
    float x = from[i], y = from[i + 32];
    if (part < 2) {
        float s, c;
        sincosf((float)(m % length) * inverse[i], &s, &c);
        const float turned = x * c - y * s;
        y = y * c + x * s;
        x = turned;
    }
    __half* to = (part == 0 ? q : part == 1 ? k : v) + ((size_t)m * 16 + head) * 64;
    to[i] = __float2half(x);
    to[i + 32] = __float2half(y);
}

// A row sees itself and the window - 1 rows before it. A warp takes one head of one row, eight keys at a time.
extern "C" __global__ void __launch_bounds__(256) tts_codec_attention(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
                                                                      __half* __restrict__ out, int rows, int length, int window) {
    const int lane = (int)threadIdx.x & 31, at = (int)(blockIdx.x * 8 + (threadIdx.x >> 5)), m = at / 16, head = at % 16;
    if (m >= rows) return;
    const size_t place = (size_t)head * 64 + lane * 2;
    auto read = [&](const __half* from, int row) { return __half22float2(*reinterpret_cast<const __half2*>(from + (size_t)row * 1024 + place)); };
    const float2 query = read(q, m);
    float top = -INFINITY, all = 0.0f;
    float2 sum = make_float2(0.0f, 0.0f);
    for (int first = m - min(m % length, window - 1); first <= m; first += 8) {
        float2 keys[8], values[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (first + j <= m) { keys[j] = read(k, first + j); values[j] = read(v, first + j); }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (first + j > m) break;
            const float score = tf_warp_sum(query.x * keys[j].x + query.y * keys[j].y) * 0.125f, next = fmaxf(top, score);
            const float old = __expf(top - next), now = __expf(score - next);
            all = all * old + now;
            sum = make_float2(sum.x * old + now * values[j].x, sum.y * old + now * values[j].y);
            top = next;
        }
    }
    *reinterpret_cast<__half2*>(out + (size_t)m * 1024 + place) = __floats2half2_rn(sum.x / all, sum.y / all);
}

// Causal convolution of each of 1024 channels alone, with W [channels, 7].
extern "C" __global__ void tts_codec_depth(const __half* __restrict__ x, const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ y,
                                           int rows, int length) {
    const int c = (int)threadIdx.x * 2, half = (int)(blockIdx.x & 1) * 512, m = (int)(blockIdx.x >> 1), t = m % length;
    if (m >= rows) return;
    float2 sum = *reinterpret_cast<const float2*>(bias + half + c);
    #pragma unroll
    for (int tap = 0; tap < 7; ++tap) {
        if (t - 6 + tap < 0) continue;
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(x + (size_t)(m - 6 + tap) * 1024 + half + c));
        sum.x += v.x * w[(half + c) * 7 + tap];
        sum.y += v.y * w[(half + c + 1) * 7 + tap];
    }
    *reinterpret_cast<float2*>(y + (size_t)m * 1024 + half + c) = sum;
}

// x += gamma (y + bias)
extern "C" __global__ void tts_codec_scale(__half* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ gamma, int rows) {
    const int m = (int)blockIdx.x, i = (int)threadIdx.x;
    if (m >= rows) return;
    uint2* to = reinterpret_cast<uint2*>(x + (size_t)m * 1024) + i;
    const float4 a = tf_unpack_half4_u2(*to), b = reinterpret_cast<const float4*>(y + (size_t)m * 1024)[i];
    const float4 c = reinterpret_cast<const float4*>(bias)[i], g = reinterpret_cast<const float4*>(gamma)[i];
    *to = tf_pack_float4_u2(make_float4(a.x + g.x * (b.x + c.x), a.y + g.y * (b.y + c.y), a.z + g.z * (b.z + c.z), a.w + g.w * (b.w + c.w)));
}
