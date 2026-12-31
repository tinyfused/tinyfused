// SPDX-License-Identifier: MIT
// tinyfused bare-CUDA Idefics3 VLM kernels (granite-docling-258M class), NVRTC-compiled.
//
// Engine-own kernels only; the SigLIP tower reuses tf_vit_cuda.cuh as a separate module.
//   1. Connector: 4x4 pixel shuffle gather (the projection is a cuBLASLt GEMM).
//   2. Prefill: image-row injection, RMSNorm, NeoX RoPE + KV-cache write, causal GQA
//      FlashAttention-2 on mma.sync.m16n8k16 (Dh = 64, 18 KB smem; two m16n8k8 on sm_75), SwiGLU.
//   3. Decode (CUDA-Graph-capturable, all state on the GPU): fused RMSNorm + GEMV in FP16,
//      zero-I2F Q8_g32 or BF12 (2-plane + FP16 CSR escapes), split-K GQA attention + merge,
//      greedy / top-k / top-p sampler.
//      FP16 steps run as one persistent kernel where a block fits on every SM.
//   4. BF12 2-plane packer for tfcuda::Bf12Pool::build.

#include "tf_transformer_dec_cuda.cuh"

#define I3_MAX_K      1536   // largest decode GEMV reduction length (FFN)
#define I3_ATTN_CHUNK 128    // keys per decode-attention block
#define I3_MAX_EOS    4
#define I3_SAMPLER_TB 1024
#define I3_DONE_NO_TOKEN 2

// Must match I3State in tf_idefics3_vlm_engine.cpp byte-for-byte.
struct I3State {
    int pos;          // position of the last fed token; the sampler advances it
    int step;         // tokens emitted so far
    int max_steps;
    int done;
    int cur_tok;
    int max_pos;      // KV-cache capacity in positions
    int n_eos;
    int eos[I3_MAX_EOS];
    int do_sample;
    int top_k;
    float temperature;
    float top_p;
    unsigned int seed_lo;
    unsigned int seed_hi;
    float rms_eps;
    unsigned int arrived;  // blocks of i3_step that reached its last barrier
};

struct I3ShuffleParams  { int n_tiles, G, s, C; };
struct I3RowsParams     { int T, D, n_img, vocab; };
struct I3NormParams     { int M, D; float eps; };
struct I3RopeParams     { int T, pos0, H, KVH, max_pos, layer_off; };
struct I3CausalParams   { int T, pos0, H, KVH, max_pos; float scale; int head_major_q; };
struct I3ActParams      { int M, F; float out_scale; };
struct I3GemvParams     { int N, K, n_esc, pad; };
struct I3TwoParams      { int N, K; float eps; };
// row_kv: halves between the caches of two rows of a batch.
struct I3DecRopeParams  { int H, KVH, max_pos; long long row_kv; };
struct I3DecAttnParams  { int H, KVH, max_pos, max_chunks; float scale; long long row_kv; };
struct I3SampleParams   { int vocab, steps_cap; };
struct Bf12PackParams   { int N, K, esc_cap, pad0; };
struct Bf12RawEsc       { int32_t row; uint16_t col; uint16_t val_bits; };

__device__ __forceinline__ float i3_silu(float x) {
    float e = __expf(-fabsf(x));
    return x * ((x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e)));
}

__device__ __forceinline__ uint32_t i3_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void i3_mma(float& d0, float& d1, float& d2, float& d3,
                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
}

// =========================================================================
// 1. Connector pixel shuffle (HF Idefics3Connector.pixel_shuffle)
//    out[t = h2*G2 + w2][(i*s + j)*C + c] = x[(h2*s + i)*G + (w2*s + j)][c]
//    grid ((F/4 + 63) / 64, (rows + 3) / 4), block (64, 4)
// =========================================================================
extern "C" __global__ void i3_pixel_shuffle_f16(
    const __half* __restrict__ x, __half* __restrict__ out, I3ShuffleParams p)
{
    int G2 = p.G / p.s, seq = G2 * G2, F = p.s * p.s * p.C;
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (row >= p.n_tiles * seq || f >= F) return;
    int tile = row / seq, t = row - tile * seq;
    int h2 = t / G2, w2 = t - h2 * G2;
    int blk = f / p.C, c = f - blk * p.C;
    int i = blk / p.s, j = blk - i * p.s;
    int src = tile * p.G * p.G + (h2 * p.s + i) * p.G + (w2 * p.s + j);
    *reinterpret_cast<uint2*>(out + (size_t)row * F + f) =
        *reinterpret_cast<const uint2*>(x + (size_t)src * p.C + c);
}

extern "C" __global__ void i3_f16_to_f32(const __half* __restrict__ x, float* __restrict__ y, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y[i] = __half2float(x[i]);
}

// =========================================================================
// 2. Prefill
// =========================================================================
// res[t] = src[t] >= 0 ? embed[src[t]] : img[-1 - src[t]];  grid ((D/4 + 63)/64, (T + 3)/4), block (64, 4)
extern "C" __global__ void i3_embed_rows(
    const int* __restrict__ src, const __half* __restrict__ embed, const float* __restrict__ img,
    float* __restrict__ res, I3RowsParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= p.D || t >= p.T) return;
    int s = src[t];
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (s >= 0) {
        if (s < p.vocab) v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(embed + (size_t)s * p.D + d));
    } else if (-1 - s < p.n_img) {
        v = *reinterpret_cast<const float4*>(img + (size_t)(-1 - s) * p.D + d);
    }
    *reinterpret_cast<float4*>(res + (size_t)t * p.D + d) = v;
}

// y = x * rsqrt(mean(x^2) + eps) * w (FP32 in, FP16 out); 1 block (128 threads) per row
extern "C" __global__ void __launch_bounds__(128) i3_rmsnorm_f16(
    const float* __restrict__ x, const float* __restrict__ w, __half* __restrict__ y, I3NormParams p)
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

// qkv [T, (H + 2*KVH)*64] -> q [T, H*64] (rotated) + K/V cache [KVH][max_pos][64] at pos0 + t
// grid (H + 2*KVH, T), block 32
extern "C" __global__ void i3_rope_kv_prefill(
    const __half* __restrict__ qkv, const float2* __restrict__ rope, __half* __restrict__ q_out,
    __half* __restrict__ kc, __half* __restrict__ vc, I3RopeParams p)
{
    int i = (int)threadIdx.x, hh = (int)blockIdx.x, t = (int)blockIdx.y;
    int NH = p.H + 2 * p.KVH;
    if (hh >= NH || t >= p.T) return;
    int pos = p.pos0 + t;
    const __half* src = qkv + (size_t)t * NH * 64 + hh * 64;
    float x1 = __half2float(src[i]), x2 = __half2float(src[i + 32]);
    __half* dst;
    if (hh >= p.H + p.KVH) {
        dst = vc + ((size_t)(hh - p.H - p.KVH) * p.max_pos + pos) * 64;
        dst[i] = __float2half(x1);
        dst[i + 32] = __float2half(x2);
        return;
    }
    float2 cs = rope[pos * 32 + i];
    float o1 = x1 * cs.x - x2 * cs.y, o2 = x2 * cs.x + x1 * cs.y;
    dst = (hh < p.H) ? q_out + (size_t)t * p.H * 64 + hh * 64
                     : kc + ((size_t)(hh - p.H) * p.max_pos + pos) * 64;
    dst[i] = __float2half(o1);
    dst[i + 32] = __float2half(o2);
}

// Causal GQA FlashAttention-2, Dh = 64, mma.sync.m16n8k16 (FP16 in, FP32 accumulate).
// Query rows t in [0, T) sit at positions pos0 + t; keys are cache rows [0, pos0 + T).
// grid (ceil(T / 64), H), block 128: 4 warps x 16 query rows; K and V^T tiles in 18 KB smem.
extern "C" __global__ void __launch_bounds__(128) i3_flash_attn_causal_hd64(
    const __half* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
    __half* __restrict__ O, I3CausalParams p)
{
    constexpr int LD = 72;  // padded row stride (halves): conflict-free fragment loads
    __shared__ __align__(16) __half sK[64 * LD];
    __shared__ __align__(16) __half sVt[64 * LD];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = (int)blockIdx.y, g = h / (p.H / p.KVH);
    const int q0 = (int)blockIdx.x * 64, qw = q0 + warp * 16;
    const int gr = lane >> 2, c2 = (lane & 3) * 2;
    const int ldq = p.H * 64;
    const float sl2 = p.scale * 1.4426950408889634f;
    const __half* kbase = Kc + (size_t)g * p.max_pos * 64;
    const __half* vbase = Vc + (size_t)g * p.max_pos * 64;

    // Q fragments (A operand, 4 k-steps over Dh), pre-scaled by scale * log2(e)
    uint32_t qa[4][4];
    {
        int ra = qw + gr, rb = qw + gr + 8;
        size_t qhead = p.head_major_q ? (size_t)h * p.T * 64 : h * 64;
        int qstride = p.head_major_q ? 64 : ldq;
        const __half* qra = Q + qhead + (size_t)ra * qstride;
        const __half* qrb = Q + qhead + (size_t)rb * qstride;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                int col = kk * 16 + hi * 8 + c2;
                float2 va = (ra < p.T) ? __half22float2(*reinterpret_cast<const __half2*>(qra + col)) : make_float2(0.f, 0.f);
                float2 vb = (rb < p.T) ? __half22float2(*reinterpret_cast<const __half2*>(qrb + col)) : make_float2(0.f, 0.f);
                qa[kk][hi * 2 + 0] = i3_pack_h2(va.x * sl2, va.y * sl2);
                qa[kk][hi * 2 + 1] = i3_pack_h2(vb.x * sl2, vb.y * sl2);
            }
        }
    }
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; o[j][2] = 0.f; o[j][3] = 0.f; }
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    const int qa_abs = p.pos0 + qw + gr, qb_abs = qa_abs + 8;
    const int kv_end = p.pos0 + min(q0 + 64, p.T);
    const int warp_last = p.pos0 + qw + 15;  // largest position any row of this warp can see

    for (int j0 = 0; j0 < kv_end; j0 += 64) {
        __syncthreads();
        {   // K tile row-major, V tile transposed: thread -> (key, 32-dim half)
            int key = tid >> 1, d0 = (tid & 1) * 32;
            bool ok = (j0 + key) < kv_end;
            const uint4* ksrc = reinterpret_cast<const uint4*>(kbase + (size_t)(j0 + key) * 64 + d0);
            const uint4* vsrc = reinterpret_cast<const uint4*>(vbase + (size_t)(j0 + key) * 64 + d0);
#pragma unroll
            for (int vec = 0; vec < 4; ++vec) {
                uint4 kv = ok ? ksrc[vec] : make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = ok ? vsrc[vec] : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sK + key * LD + d0 + vec * 8) = kv;
                const __half* vh = reinterpret_cast<const __half*>(&vv);
#pragma unroll
                for (int e = 0; e < 8; ++e) sVt[(d0 + vec * 8 + e) * LD + key] = vh[e];
            }
        }
        __syncthreads();
        if (j0 > warp_last || qw >= p.T) continue;  // whole tile masked for this warp

        float s[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
            const __half* krow = sK + (nt * 8 + gr) * LD + c2;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + kk * 16);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + kk * 16 + 8);
                i3_mma(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
            }
        }
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int key = j0 + nt * 8 + c2;
            if (key > qa_abs)     s[nt][0] = -INFINITY;
            if (key + 1 > qa_abs) s[nt][1] = -INFINITY;
            if (key > qb_abs)     s[nt][2] = -INFINITY;
            if (key + 1 > qb_abs) s[nt][3] = -INFINITY;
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
        for (int j = 0; j < 8; ++j) { o[j][0] *= al_a; o[j][1] *= al_a; o[j][2] *= al_b; o[j][3] *= al_b; }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - ref_a); s[nt][1] = exp2f(s[nt][1] - ref_a);
            s[nt][2] = exp2f(s[nt][2] - ref_b); s[nt][3] = exp2f(s[nt][3] - ref_b);
            l_a += s[nt][0] + s[nt][1];
            l_b += s[nt][2] + s[nt][3];
        }
#pragma unroll
        for (int kj = 0; kj < 4; ++kj) {   // 16 keys per k-step: S tiles 2kj, 2kj+1 -> A operand
            uint32_t a0 = i3_pack_h2(s[2 * kj][0], s[2 * kj][1]);
            uint32_t a1 = i3_pack_h2(s[2 * kj][2], s[2 * kj][3]);
            uint32_t a2 = i3_pack_h2(s[2 * kj + 1][0], s[2 * kj + 1][1]);
            uint32_t a3 = i3_pack_h2(s[2 * kj + 1][2], s[2 * kj + 1][3]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const __half* vrow = sVt + (dt * 8 + gr) * LD + kj * 16 + c2;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vrow);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vrow + 8);
                i3_mma(o[dt][0], o[dt][1], o[dt][2], o[dt][3], a0, a1, a2, a3, b0, b1);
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
    for (int dt = 0; dt < 8; ++dt) {
        int col = h * 64 + dt * 8 + c2;
        if (ra < p.T) *reinterpret_cast<uint32_t*>(O + (size_t)ra * ldq + col) = i3_pack_h2(o[dt][0] * inv_a, o[dt][1] * inv_a);
        if (rb < p.T) *reinterpret_cast<uint32_t*>(O + (size_t)rb * ldq + col) = i3_pack_h2(o[dt][2] * inv_b, o[dt][3] * inv_b);
    }
}

// act[m, j] = silu(gu[m, j]) * gu[m, F + j] * out_scale;  grid ((F/4 + 63)/64, (M + 3)/4), block (64, 4)
extern "C" __global__ void i3_swiglu_f16(const __half* __restrict__ gu, __half* __restrict__ act, I3ActParams p)
{
    int j = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (j >= p.F || m >= p.M) return;
    const __half* row = gu + (size_t)m * 2 * p.F;
    float4 g = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(row + j));
    float4 u = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(row + p.F + j));
    float s = p.out_scale;
    float4 a = make_float4(i3_silu(g.x) * u.x * s, i3_silu(g.y) * u.y * s, i3_silu(g.z) * u.z * s, i3_silu(g.w) * u.w * s);
    *reinterpret_cast<uint2*>(act + (size_t)m * p.F + j) = tf_pack_float4_u2(a);
}

// =========================================================================
// 3. Decode step (one token; reads everything it needs from I3State on the GPU)
//    The embedding, RoPE, attention and sampler kernels also take a batch: one I3State and one cache
//    for each row, so the rows may differ in length. A grid of one row is the decode of one prompt.
// =========================================================================
extern "C" __global__ void i3_dec_embed(const I3State* __restrict__ st, const __half* __restrict__ embed,
                                        float* __restrict__ x, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    st += blockIdx.y;
    if (st->done || d >= D) return;
    x[(size_t)blockIdx.y * D + d] = __half2float(embed[(size_t)st->cur_tok * D + d]);
}

// Dot of one weight row with pre-loaded (xlo, xhi) (8 weights per lane).
template <int FMT>
__device__ __forceinline__ float i3_row_dot8_reg(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                                                 int row, int K, int k, float4 xlo, float4 xhi)
{
    size_t e = (size_t)row * K + k;
    if (FMT == 0) {
        uint4 u = tf_ld_cs_u4(W0 + e * 2);
        return tf_dot4(tf_unpack_half4_u2(make_uint2(u.x, u.y)), xlo) + tf_dot4(tf_unpack_half4_u2(make_uint2(u.z, u.w)), xhi);
    } else if (FMT == 1) {
        uint2 u = *reinterpret_cast<const uint2*>(W0 + e);
        float s = __half2float(*reinterpret_cast<const __half*>(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        return s * (tf_dot4(tf_q8x4_to_float4(u.x), xlo) + tf_dot4(tf_q8x4_to_float4(u.y), xhi));
    } else {
        uint2 hi = *reinterpret_cast<const uint2*>(W0 + e);
        uint32_t lo = *reinterpret_cast<const uint32_t*>(W1 + (e >> 1));
        return tf_dot4(tf_bf12x4_fixed_to_float4(hi.x, lo & 0xFFFFu), xlo)
             + tf_dot4(tf_bf12x4_fixed_to_float4(hi.y, lo >> 16), xhi);
    }
}

// Vectorized 16-byte uint4 Q8_g32 dot (16 weights per lane -> 512 weights/warp pass, 1 scale load per 16 weights!)
__device__ __forceinline__ float i3_row_dot16_q8(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                                                 int row, int K, int k, float4 x0, float4 x1, float4 x2, float4 x3)
{
    size_t e = (size_t)row * K + k;
    uint4 u = tf_ld_cs_u4(W0 + e);
    float s = __half2float(*reinterpret_cast<const __half*>(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
    return s * ((tf_dot4(tf_q8x4_to_float4(u.x), x0) + tf_dot4(tf_q8x4_to_float4(u.y), x1)) +
                (tf_dot4(tf_q8x4_to_float4(u.z), x2) + tf_dot4(tf_q8x4_to_float4(u.w), x3)));
}

__device__ __forceinline__ float i3_row_escapes(const int32_t* __restrict__ ep, const uint16_t* __restrict__ ec,
                                                const __half* __restrict__ ev, int row, int lane, const float* xs)
{
    float acc = 0.0f;
    for (int e = ep[row] + lane; e < ep[row + 1]; e += 32) acc += __half2float(ev[e]) * xs[ec[e]];
    return acc;
}

// High-occupancy 4-row/block (1 row/warp) GEMV for layer projections (N <= 2048 -> 144..384 blocks on L4!)
template <int FMT, int EPI, bool NORM>
__device__ __forceinline__ void i3_dec_gemv_4row_impl(
    const I3State* __restrict__ st, const float* __restrict__ x, const float* __restrict__ norm_w,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col, const __half* __restrict__ esc_val, float* __restrict__ y,
    I3GemvParams p)
{
    if (st->done) return;
    __shared__ __align__(16) float xs[I3_MAX_K];
    __shared__ float s_sq[4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K = p.K;
    float sq = 0.0f;
    for (int k = tid * 4; k < K; k += 512) {
        float4 v = *reinterpret_cast<const float4*>(x + k);
        *reinterpret_cast<float4*>(xs + k) = v;
        sq += tf_dot4(v, v);
    }
    if (NORM) {
        sq = tf_warp_sum(sq);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / (float)K + st->rms_eps);
        for (int k = tid * 4; k < K; k += 512) {
            float4 v = *reinterpret_cast<const float4*>(xs + k), w = *reinterpret_cast<const float4*>(norm_w + k);
            *reinterpret_cast<float4*>(xs + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();
    const int r = (int)blockIdx.x * 4 + warp;
    if (r >= p.N) return;
    float a0 = 0.f, b0 = 0.f;
    if (FMT == 1 || FMT == 3) {
        // 16-weight coalesced pass: uint4 (16B) for Q8, uint2 (8B) for Q4_g32!
        for (int k = lane * 16; k < K; k += 512) {
            float4 x0 = *reinterpret_cast<const float4*>(xs + k);
            float4 x1 = *reinterpret_cast<const float4*>(xs + k + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xs + k + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xs + k + 12);
            if (FMT == 1) {
                a0 += i3_row_dot16_q8(W0, W1, r, K, k, x0, x1, x2, x3);
                if (EPI == 2) b0 += i3_row_dot16_q8(W0, W1, p.N + r, K, k, x0, x1, x2, x3);
            } else {
                a0 += tf_dot16_q4_g32(W0, W1, r, K, k, x0, x1, x2, x3);
                if (EPI == 2) b0 += tf_dot16_q4_g32(W0, W1, p.N + r, K, k, x0, x1, x2, x3);
            }
        }
    } else {
        for (int k = lane * 8; k < K; k += 256) {
            float4 xlo = *reinterpret_cast<const float4*>(xs + k);
            float4 xhi = *reinterpret_cast<const float4*>(xs + k + 4);
            a0 += i3_row_dot8_reg<FMT>(W0, W1, r, K, k, xlo, xhi);
            if (EPI == 2) b0 += i3_row_dot8_reg<FMT>(W0, W1, p.N + r, K, k, xlo, xhi);
        }
    }
    if (FMT == 2 && p.n_esc > 0) {
        a0 += i3_row_escapes(esc_ptr, esc_col, esc_val, r, lane, xs);
        if (EPI == 2) b0 += i3_row_escapes(esc_ptr, esc_col, esc_val, p.N + r, lane, xs);
    }
    a0 = tf_warp_sum(a0);
    if (EPI == 2) b0 = tf_warp_sum(b0);
    if (lane == 0) {
        if (EPI == 0) y[r] = a0;
        else if (EPI == 1) y[r] += a0;
        else y[r] = i3_silu(a0) * b0;
    }
}

// 16-row/block (4 rows/warp) with hoisted xs registers + uint4 Q8 (for huge vocab LM head!)
template <int FMT, int EPI, bool NORM>
__device__ __forceinline__ void i3_dec_gemv_impl(
    const I3State* __restrict__ st, const float* __restrict__ x, const float* __restrict__ norm_w,
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col, const __half* __restrict__ esc_val, float* __restrict__ y,
    I3GemvParams p)
{
    if (st->done) return;
    __shared__ __align__(16) float xs[I3_MAX_K];
    __shared__ float s_sq[4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K = p.K;
    float sq = 0.0f;
    for (int k = tid * 4; k < K; k += 512) {
        float4 v = *reinterpret_cast<const float4*>(x + k);
        *reinterpret_cast<float4*>(xs + k) = v;
        sq += tf_dot4(v, v);
    }
    if (NORM) {
        sq = tf_warp_sum(sq);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / (float)K + st->rms_eps);
        for (int k = tid * 4; k < K; k += 512) {
            float4 v = *reinterpret_cast<const float4*>(xs + k), w = *reinterpret_cast<const float4*>(norm_w + k);
            *reinterpret_cast<float4*>(xs + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();
    const int n0 = (int)blockIdx.x * 16 + warp * 4;
    if (n0 >= p.N) return;
    const int nr = min(4, p.N - n0);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    if (FMT == 1 || FMT == 3) {
        for (int k = lane * 16; k < K; k += 512) {
            float4 x0 = *reinterpret_cast<const float4*>(xs + k);
            float4 x1 = *reinterpret_cast<const float4*>(xs + k + 4);
            float4 x2 = *reinterpret_cast<const float4*>(xs + k + 8);
            float4 x3 = *reinterpret_cast<const float4*>(xs + k + 12);
            if (FMT == 1) {
                a0 += i3_row_dot16_q8(W0, W1, n0, K, k, x0, x1, x2, x3);
                if (EPI == 2) b0 += i3_row_dot16_q8(W0, W1, p.N + n0, K, k, x0, x1, x2, x3);
                if (nr > 1) { a1 += i3_row_dot16_q8(W0, W1, n0 + 1, K, k, x0, x1, x2, x3); if (EPI == 2) b1 += i3_row_dot16_q8(W0, W1, p.N + n0 + 1, K, k, x0, x1, x2, x3); }
                if (nr > 2) { a2 += i3_row_dot16_q8(W0, W1, n0 + 2, K, k, x0, x1, x2, x3); if (EPI == 2) b2 += i3_row_dot16_q8(W0, W1, p.N + n0 + 2, K, k, x0, x1, x2, x3); }
                if (nr > 3) { a3 += i3_row_dot16_q8(W0, W1, n0 + 3, K, k, x0, x1, x2, x3); if (EPI == 2) b3 += i3_row_dot16_q8(W0, W1, p.N + n0 + 3, K, k, x0, x1, x2, x3); }
            } else {
#if __CUDA_ARCH__ >= 610
                const TfXq16Q4 xq = tf_quant_x16_q4_dp2a(x0, x1, x2, x3);
                a0 += tf_dot16_q4_g32_dp2a(W0, W1, n0, K, k, xq);
                if (EPI == 2) b0 += tf_dot16_q4_g32_dp2a(W0, W1, p.N + n0, K, k, xq);
                if (nr > 1) { a1 += tf_dot16_q4_g32_dp2a(W0, W1, n0 + 1, K, k, xq); if (EPI == 2) b1 += tf_dot16_q4_g32_dp2a(W0, W1, p.N + n0 + 1, K, k, xq); }
                if (nr > 2) { a2 += tf_dot16_q4_g32_dp2a(W0, W1, n0 + 2, K, k, xq); if (EPI == 2) b2 += tf_dot16_q4_g32_dp2a(W0, W1, p.N + n0 + 2, K, k, xq); }
                if (nr > 3) { a3 += tf_dot16_q4_g32_dp2a(W0, W1, n0 + 3, K, k, xq); if (EPI == 2) b3 += tf_dot16_q4_g32_dp2a(W0, W1, p.N + n0 + 3, K, k, xq); }
#else
                a0 += tf_dot16_q4_g32(W0, W1, n0, K, k, x0, x1, x2, x3);
                if (EPI == 2) b0 += tf_dot16_q4_g32(W0, W1, p.N + n0, K, k, x0, x1, x2, x3);
                if (nr > 1) { a1 += tf_dot16_q4_g32(W0, W1, n0 + 1, K, k, x0, x1, x2, x3); if (EPI == 2) b1 += tf_dot16_q4_g32(W0, W1, p.N + n0 + 1, K, k, x0, x1, x2, x3); }
                if (nr > 2) { a2 += tf_dot16_q4_g32(W0, W1, n0 + 2, K, k, x0, x1, x2, x3); if (EPI == 2) b2 += tf_dot16_q4_g32(W0, W1, p.N + n0 + 2, K, k, x0, x1, x2, x3); }
                if (nr > 3) { a3 += tf_dot16_q4_g32(W0, W1, n0 + 3, K, k, x0, x1, x2, x3); if (EPI == 2) b3 += tf_dot16_q4_g32(W0, W1, p.N + n0 + 3, K, k, x0, x1, x2, x3); }
#endif
            }
        }
    } else {
        for (int k = lane * 8; k < K; k += 256) {
            float4 xlo = *reinterpret_cast<const float4*>(xs + k);
            float4 xhi = *reinterpret_cast<const float4*>(xs + k + 4);
            a0 += i3_row_dot8_reg<FMT>(W0, W1, n0, K, k, xlo, xhi);
            if (EPI == 2) b0 += i3_row_dot8_reg<FMT>(W0, W1, p.N + n0, K, k, xlo, xhi);
            if (nr > 1) { a1 += i3_row_dot8_reg<FMT>(W0, W1, n0 + 1, K, k, xlo, xhi); if (EPI == 2) b1 += i3_row_dot8_reg<FMT>(W0, W1, p.N + n0 + 1, K, k, xlo, xhi); }
            if (nr > 2) { a2 += i3_row_dot8_reg<FMT>(W0, W1, n0 + 2, K, k, xlo, xhi); if (EPI == 2) b2 += i3_row_dot8_reg<FMT>(W0, W1, p.N + n0 + 2, K, k, xlo, xhi); }
            if (nr > 3) { a3 += i3_row_dot8_reg<FMT>(W0, W1, n0 + 3, K, k, xlo, xhi); if (EPI == 2) b3 += i3_row_dot8_reg<FMT>(W0, W1, p.N + n0 + 3, K, k, xlo, xhi); }
        }
    }
    if (FMT == 2 && p.n_esc > 0) {
        a0 += i3_row_escapes(esc_ptr, esc_col, esc_val, n0, lane, xs);
        if (EPI == 2) b0 += i3_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0, lane, xs);
        if (nr > 1) { a1 += i3_row_escapes(esc_ptr, esc_col, esc_val, n0 + 1, lane, xs); if (EPI == 2) b1 += i3_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + 1, lane, xs); }
        if (nr > 2) { a2 += i3_row_escapes(esc_ptr, esc_col, esc_val, n0 + 2, lane, xs); if (EPI == 2) b2 += i3_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + 2, lane, xs); }
        if (nr > 3) { a3 += i3_row_escapes(esc_ptr, esc_col, esc_val, n0 + 3, lane, xs); if (EPI == 2) b3 += i3_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + 3, lane, xs); }
    }
    a0 = tf_warp_sum(a0); a1 = tf_warp_sum(a1); a2 = tf_warp_sum(a2); a3 = tf_warp_sum(a3);
    if (EPI == 2) { b0 = tf_warp_sum(b0); b1 = tf_warp_sum(b1); b2 = tf_warp_sum(b2); b3 = tf_warp_sum(b3); }
    if (lane < nr) {
        float va = (lane == 0) ? a0 : (lane == 1) ? a1 : (lane == 2) ? a2 : a3;
        float vb = (lane == 0) ? b0 : (lane == 1) ? b1 : (lane == 2) ? b2 : b3;
        int r = n0 + lane;
        if (EPI == 0) y[r] = va;
        else if (EPI == 1) y[r] += va;
        else y[r] = i3_silu(va) * vb;
    }
}

#define I3_GEMV_ARGS const I3State* st, const float* x, const float* nw, const uint8_t* W0, const uint8_t* W1, \
                     const int32_t* ep, const uint16_t* ec, const __half* ev, float* y, I3GemvParams p
#define I3_GEMV_PASS st, x, nw, W0, W1, ep, ec, ev, y, p
extern "C" __global__ void __launch_bounds__(128) i3_gemv_f16_ns (I3_GEMV_ARGS) { i3_dec_gemv_impl<0, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_f16_add(I3_GEMV_ARGS) { i3_dec_gemv_impl<0, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_f16_sw (I3_GEMV_ARGS) { i3_dec_gemv_impl<0, 2, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_q8_ns  (I3_GEMV_ARGS) { i3_dec_gemv_impl<1, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_q8_add (I3_GEMV_ARGS) { i3_dec_gemv_impl<1, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_q8_sw  (I3_GEMV_ARGS) { i3_dec_gemv_impl<1, 2, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_bf12_ns (I3_GEMV_ARGS) { i3_dec_gemv_impl<2, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_bf12_add(I3_GEMV_ARGS) { i3_dec_gemv_impl<2, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_bf12_sw (I3_GEMV_ARGS) { i3_dec_gemv_impl<2, 2, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_q4_ns   (I3_GEMV_ARGS) { i3_dec_gemv_impl<3, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_q4_add  (I3_GEMV_ARGS) { i3_dec_gemv_impl<3, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv_q4_sw   (I3_GEMV_ARGS) { i3_dec_gemv_impl<3, 2, true >(I3_GEMV_PASS); }

extern "C" __global__ void __launch_bounds__(128) i3_gemv4_f16_ns (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<0, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_f16_add(I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<0, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_f16_sw (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<0, 2, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_q8_ns  (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<1, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_q8_add (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<1, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_q8_sw  (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<1, 2, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_bf12_ns (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<2, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_bf12_add(I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<2, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_bf12_sw (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<2, 2, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_q4_ns   (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<3, 0, true >(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_q4_add  (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<3, 1, false>(I3_GEMV_PASS); }
extern "C" __global__ void __launch_bounds__(128) i3_gemv4_q4_sw   (I3_GEMV_ARGS) { i3_dec_gemv_4row_impl<3, 2, true >(I3_GEMV_PASS); }

// The same product for two rows x: every weight is read once and used for both, so on a card with slow memory the
// second row costs little. Each warp sums G rows of W one after another. grid ceil(N / (4 * G)), block 128
template <int EPI, bool NORM, int G>
__device__ __forceinline__ void i3_dec_two_impl(
    const float* __restrict__ x, const float* __restrict__ norm_w, const uint8_t* __restrict__ W,
    float* __restrict__ y, I3TwoParams p)
{
    constexpr int R = 2;
    __shared__ __align__(16) float xs[R][I3_MAX_K];
    __shared__ float s_sq[R][4];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, K = p.K;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sq = 0.0f;
        for (int k = tid * 4; k < K; k += 512) {
            float4 v = *reinterpret_cast<const float4*>(x + (size_t)r * K + k);
            *reinterpret_cast<float4*>(xs[r] + k) = v;
            sq += tf_dot4(v, v);
        }
        if (NORM) {
            sq = tf_warp_sum(sq);
            if (lane == 0) s_sq[r][warp] = sq;
        }
    }
    __syncthreads();
    if (NORM) {
        for (int k = tid * 4; k < K; k += 512) {
            float4 w = *reinterpret_cast<const float4*>(norm_w + k);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float* s = s_sq[r];
                float inv = rsqrtf((s[0] + s[1] + s[2] + s[3]) / (float)K + p.eps);
                float4 v = *reinterpret_cast<const float4*>(xs[r] + k);
                *reinterpret_cast<float4*>(xs[r] + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int n = ((int)blockIdx.x * 4 + warp) * G + g;
        if (n >= p.N) return;
        float a[R] = {}, b[R] = {};
        for (int k = lane * 8; k < K; k += 256) {
            uint4 u = tf_ld_cs_u4(W + ((size_t)n * K + k) * 2);
            const float4 ulo = tf_unpack_half4_u2(make_uint2(u.x, u.y)), uhi = tf_unpack_half4_u2(make_uint2(u.z, u.w));
            float4 vlo = ulo, vhi = uhi;
            if (EPI == 2) {
                u = tf_ld_cs_u4(W + ((size_t)(p.N + n) * K + k) * 2);
                vlo = tf_unpack_half4_u2(make_uint2(u.x, u.y));
                vhi = tf_unpack_half4_u2(make_uint2(u.z, u.w));
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 xlo = *reinterpret_cast<const float4*>(xs[r] + k);
                const float4 xhi = *reinterpret_cast<const float4*>(xs[r] + k + 4);
                a[r] += tf_dot4(ulo, xlo) + tf_dot4(uhi, xhi);
                if (EPI == 2) b[r] += tf_dot4(vlo, xlo) + tf_dot4(vhi, xhi);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            a[r] = tf_warp_sum(a[r]);
            if (EPI == 2) b[r] = tf_warp_sum(b[r]);
            if (lane != 0) continue;
            float* out = y + (size_t)r * p.N + n;
            if (EPI == 0) *out = a[r];
            else if (EPI == 1) *out += a[r];
            else *out = i3_silu(a[r]) * b[r];
        }
    }
}

#define I3_TWO_ARGS const float* x, const float* nw, const uint8_t* W, float* y, I3TwoParams p
extern "C" __global__ void __launch_bounds__(128) i3_two_ns  (I3_TWO_ARGS) { i3_dec_two_impl<0, true, 1>(x, nw, W, y, p); }
extern "C" __global__ void __launch_bounds__(128) i3_two_add (I3_TWO_ARGS) { i3_dec_two_impl<1, false, 1>(x, nw, W, y, p); }
extern "C" __global__ void __launch_bounds__(128) i3_two_sw  (I3_TWO_ARGS) { i3_dec_two_impl<2, true, 1>(x, nw, W, y, p); }
extern "C" __global__ void __launch_bounds__(128) i3_two_head(I3_TWO_ARGS) { i3_dec_two_impl<0, true, 4>(x, nw, W, y, p); }

extern "C" __global__ void __launch_bounds__(256) i3_pack_q8_to_q4_g32(
    const int8_t* __restrict__ src_q8, const __half* __restrict__ src_s8,
    uint8_t* __restrict__ dst_q4, __half* __restrict__ dst_s4, int num_groups)
{
    tf_pack_q8_to_q4_g32_body(src_q8, src_s8, dst_q4, dst_s4, num_groups);
}

// qkv [rows, (H + 2*KVH)*64] FP32 at st->pos -> q (rotated, FP16) + K/V cache row (FP16)
// grid (H + 2*KVH, rows), block 32
extern "C" __global__ void i3_dec_rope_kv(
    const I3State* __restrict__ st, const float* __restrict__ qkv, const float2* __restrict__ rope,
    __half* __restrict__ q_out, __half* __restrict__ kc, __half* __restrict__ vc, I3DecRopeParams p)
{
    const int row = (int)blockIdx.y;
    st += row;
    if (st->done) return;
    int i = (int)threadIdx.x, hh = (int)blockIdx.x;
    if (hh >= p.H + 2 * p.KVH) return;
    qkv += (size_t)row * (p.H + 2 * p.KVH) * 64;
    q_out += (size_t)row * p.H * 64;
    kc += row * p.row_kv;
    vc += row * p.row_kv;
    int pos = st->pos;
    float x1 = qkv[hh * 64 + i], x2 = qkv[hh * 64 + i + 32];
    if (hh >= p.H + p.KVH) {
        __half* dst = vc + ((size_t)(hh - p.H - p.KVH) * p.max_pos + pos) * 64;
        dst[i] = __float2half(x1);
        dst[i + 32] = __float2half(x2);
        return;
    }
    float2 cs = rope[pos * 32 + i];
    float o1 = x1 * cs.x - x2 * cs.y, o2 = x2 * cs.x + x1 * cs.y;
    if (hh < p.H) {
        q_out[hh * 64 + i] = __float2half_rn(o1);
        q_out[hh * 64 + i + 32] = __float2half_rn(o2);
    } else {
        __half* dst = kc + ((size_t)(hh - p.H) * p.max_pos + pos) * 64;
        dst[i] = __float2half(o1);
        dst[i + 32] = __float2half(o2);
    }
}

// The current sequence length stays on the device so graph replay can advance it.
// grid (max_chunks, KVH, rows)
extern "C" __global__ void i3_dec_gqa_split(
    const I3State* st, const __half* q, const __half* k, const __half* v,
    float* partial, I3DecAttnParams p)
{
    const int row = (int)blockIdx.z;
    st += row;
    const int keys = st->pos + 1;
    const int live = (keys + I3_ATTN_CHUNK - 1) / I3_ATTN_CHUNK;
    if (st->done || keys <= 0 || blockIdx.x >= (unsigned)live) return;
    const int splits = max(2, live);
    GqaDecodeParams params{row + 1, p.H, p.KVH, keys, p.max_pos, splits,
                           I3_ATTN_CHUNK, p.scale * 1.4426950408889634f};
    // The shared kernel steps from row to row by caches and splits of this row's own size.
    const long long cache = row * (p.row_kv - (long long)p.KVH * p.max_pos * 64);
    const long long before = (long long)row * p.H * splits;
    partial += (size_t)row * p.H * p.max_chunks * 66;
    auto* moments = reinterpret_cast<float2*>(partial + (size_t)p.H * p.max_chunks * 64);
    tf_dec_gqa_decode_impl<64>(q, k + cache, v + cache, nullptr, partial - before * 64, moments - before, params);
}

__device__ __forceinline__ void i3_store(float* out, float v) { *out = v; }
__device__ __forceinline__ void i3_store(__half* out, float v) { *out = __float2half_rn(v); }

// grid (H, rows), block 64
template <class T>
__device__ __forceinline__ void i3_gqa_merge_impl(const I3State* st, const float* partial, T* out, const I3DecAttnParams& p)
{
    const int row = (int)blockIdx.y;
    st += row;
    const int keys = st->pos + 1;
    if (st->done || keys <= 0) return;
    partial += (size_t)row * p.H * p.max_chunks * 66;
    const int head = (int)blockIdx.x, d = (int)threadIdx.x;
    const int live = (keys + I3_ATTN_CHUNK - 1) / I3_ATTN_CHUNK;
    const size_t base = (size_t)head * max(2, live);
    const auto* ml = reinterpret_cast<const float2*>(partial + (size_t)p.H * p.max_chunks * 64) + base;
    float peak = -INFINITY;
    for (int split = 0; split < live; ++split) peak = fmaxf(peak, ml[split].x);
    float num = 0.0f, den = 0.0f;
    for (int split = 0; split < live; ++split) {
        if (!(ml[split].y <= 0.0f)) {  // exclude an empty split, retain NaN mass
            const float weight = tf_ex2_ftz(ml[split].x - peak);
            num = fmaf(partial[(base + split) * 64 + d], weight, num);
            den = fmaf(ml[split].y, weight, den);
        }
    }
    i3_store(out + ((size_t)row * p.H + head) * 64 + d, den == 0.0f ? 0.0f : num / den);
}

extern "C" __global__ void i3_dec_gqa_merge(
    const I3State* st, const float* partial, float* out, I3DecAttnParams p) { i3_gqa_merge_impl(st, partial, out, p); }
extern "C" __global__ void i3_dec_gqa_merge_f16(
    const I3State* st, const float* partial, __half* out, I3DecAttnParams p) { i3_gqa_merge_impl(st, partial, out, p); }

// =========================================================================
// 3b. The same FP16 step as one persistent kernel, for devices that can hold a block on every SM.
//    Launch gaps go away, the weights of the next layer arrive in L2 while this one computes, and
//    each query head's keys are shared out over many blocks.
// =========================================================================
#define I3_MAX_UNITS 16   // most key ranges one K/V head is split into

// Must match I3StepLayer / I3StepParams in tf_idefics3_vlm_engine.cpp.
struct I3StepLayer {
    const uint8_t *qkv, *o, *gu, *down;
    const float *in_norm, *post_norm;
    __half *k, *v;
};
struct I3StepParams {
    const uint8_t* embed;
    const float* norm;
    const float2* rope;
    float *x, *qkv, *part, *act, *logits;
    int layers, D, H, KVH, ffn, vocab, max_pos, prefetch;
    float scale;
};

// Every block stays resident for the step. Phases that read what another block wrote are separated by
// this barrier: `arrived` counts blocks, and the last one to leave the step wraps it back to zero.
__device__ __forceinline__ void i3_grid_sync(unsigned int* arrived, unsigned int& target) {
    __syncthreads();
    target += gridDim.x;
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(arrived, 1u);
        while (*(volatile unsigned int*)arrived < target) {}
        __threadfence();
    }
    __syncthreads();
}

// Asks for the part [from, to) / 100 of rows [lo, hi) in L2 without waiting for it.
__device__ __forceinline__ void i3_prefetch(const uint8_t* w, int row_bytes, int lo, int hi, int from = 0, int to = 100) {
    const int lines = ((hi - lo) * row_bytes + 127) / 128;
    const uint8_t* at = w + (size_t)lo * row_bytes;
    for (int i = lines * from / 100 + (int)(threadIdx.x & 31); i < lines * to / 100; i += 32)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(at + (size_t)i * 128));
}

// Rows [lo, hi) of N that this warp owns in every matrix with N rows.
__device__ __forceinline__ void i3_share(int N, int& lo, int& hi) {
    const int warps = (int)(gridDim.x * (blockDim.x >> 5)), warp = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
    lo = (int)((long long)N * warp / warps);
    hi = (int)((long long)N * (warp + 1) / warps);
}

// The input of the next matmul goes to shared memory, zero-padded to whole rounds of i3_dots.
__device__ __forceinline__ int i3_padded(int K) { return (K + 767) / 768 * 768; }

template <bool NORM, class Load>
__device__ __forceinline__ void i3_stage(Load load, int K, const float* norm_w, float eps, float* xs, float* s_sq) {
    const int tid = (int)threadIdx.x, pad = i3_padded(K);
    float sq = 0.0f;
    for (int k = tid * 4; k < pad; k += 512) {
        const float4 v = k < K ? load(k) : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(xs + k) = v;
        sq += tf_dot4(v, v);
    }
    if (NORM) {
        sq = tf_warp_sum(sq);
        if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
        __syncthreads();
        const float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / (float)K + eps);
        for (int k = tid * 4; k < K; k += 512) {
            const float4 v = *reinterpret_cast<float4*>(xs + k), w = *reinterpret_cast<const float4*>(norm_w + k);
            *reinterpret_cast<float4*>(xs + k) = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();
}

// R rows times xs. All loads of a round are issued before the first is used.
template <int R>
__device__ __forceinline__ void i3_dots(const uint8_t* const* w, int K, const float* xs, float* acc) {
    const int k0 = (int)(threadIdx.x & 31) * 8;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int base = k0; base < K; base += 768) {
        uint4 u[3][R];
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r) u[j][r] = tf_ld_cs_u4(w[r] + 2 * min(base + 256 * j, K - 8));
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const float4 lo = *reinterpret_cast<const float4*>(xs + base + 256 * j), hi = *reinterpret_cast<const float4*>(xs + base + 256 * j + 4);
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] += tf_dot4(tf_unpack_half4_u2(make_uint2(u[j][r].x, u[j][r].y)), lo) + tf_dot4(tf_unpack_half4_u2(make_uint2(u[j][r].z, u[j][r].w)), hi);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = tf_warp_sum(acc[r]);
}

// y[r] = base(r) + W[r] . xs, or with PAIR silu(W[r] . xs) * (W[N + r] . xs), for R rows from r0.
template <int R, bool PAIR, class Base>
__device__ __forceinline__ void i3_rows(const uint8_t* W, int N, int K, const float* xs, float* y, int r0, Base base) {
    constexpr int M = PAIR ? 2 * R : R;
    const uint8_t* w[M];
    float acc[M];
#pragma unroll
    for (int r = 0; r < M; ++r) w[r] = W + (size_t)(r < R ? r0 + r : N + r0 + r - R) * K * 2;
    i3_dots<M>(w, K, xs, acc);
    const int lane = (int)(threadIdx.x & 31);
#pragma unroll
    for (int r = 0; r < R; ++r)
        if (lane == r) y[r0 + r] = PAIR ? i3_silu(acc[r]) * acc[M - R + r] : base(r0 + r) + acc[r];
}

template <int R, bool PAIR, class Base>
__device__ __forceinline__ void i3_last_rows(const uint8_t* W, int N, int K, const float* xs, float* y, int r0, int rows, Base base) {
    if (rows == R) i3_rows<R, PAIR>(W, N, K, xs, y, r0, base);
    else if constexpr (R > 1) i3_last_rows<R - 1, PAIR>(W, N, K, xs, y, r0, rows, base);
}

// The last round takes up to seven rows, so that a warp never waits for a round of one or two.
template <bool PAIR, class Base>
__device__ __forceinline__ void i3_matmul(const uint8_t* W, int N, int K, const float* xs, float* y, int lo, int hi, Base base) {
    constexpr int most = 7;
    for (; hi - lo > most; lo += 4) {
        i3_prefetch(W, K * 2, min(lo + 8, hi), min(lo + 12, hi));
        i3_rows<4, PAIR>(W, N, K, xs, y, lo, base);
    }
    i3_last_rows<most, PAIR>(W, N, K, xs, y, lo, hi - lo, base);
}

// One key range of one K/V head for its group of query heads. A lane holds 8 channels of one key, and
// each of the 16 key streams of the block keeps its own running maximum, merged at the end.
__device__ __forceinline__ void i3_attend(const I3StepLayer& L, const I3StepParams& p, int pos, int units, int per, float* smem) {
    constexpr int G = 3, AHEAD = 4;   // query heads per K/V head; keys per lane loaded together
    const int unit = (int)blockIdx.x % units, kh = (int)blockIdx.x / units;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, c = (lane & 7) * 8;
    const int first = unit * per, last = min(pos + 1, first + per);
    const size_t head = (size_t)kh * p.max_pos;
    float (*sq)[64] = reinterpret_cast<float (*)[64]>(smem);
    // Threads 0-95 rotate the queries, 96-127 the new key. The range that holds it also writes the cache.
    {
        const int i = lane, h = warp < G ? kh * G + warp : p.H + kh;
        const float2 cs = p.rope[(size_t)pos * 32 + i];
        const float x1 = p.qkv[h * 64 + i], x2 = p.qkv[h * 64 + i + 32];
        const float o1 = x1 * cs.x - x2 * cs.y, o2 = x2 * cs.x + x1 * cs.y;
        if (warp < G) {
            sq[warp][i] = o1 * p.scale;
            sq[warp][i + 32] = o2 * p.scale;
        } else if (last == pos + 1) {
            __half *k = L.k + (head + pos) * 64, *v = L.v + (head + pos) * 64;
            const float* src = p.qkv + (p.H + p.KVH + kh) * 64;
            k[i] = __float2half(o1);
            k[i + 32] = __float2half(o2);
            v[i] = __float2half(src[i]);
            v[i + 32] = __float2half(src[i + 32]);
        }
    }
    __syncthreads();
    float4 q[G][2], acc[G][2];
    float m[G], mass[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        q[g][0] = *reinterpret_cast<const float4*>(sq[g] + c);
        q[g][1] = *reinterpret_cast<const float4*>(sq[g] + c + 4);
        acc[g][0] = acc[g][1] = make_float4(0.f, 0.f, 0.f, 0.f);
        m[g] = -INFINITY;
        mass[g] = 0.0f;
    }
    __syncthreads();
    const __half *kc = L.k + head * 64 + c, *vc = L.v + head * 64 + c;
    for (int j = first + 4 * warp + (lane >> 3); j < first + per; j += 16 * AHEAD) {
        uint4 ku[AHEAD], vu[AHEAD];
#pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const size_t at = (size_t)min(j + 16 * t, pos) * 64;
            ku[t] = *reinterpret_cast<const uint4*>(kc + at);
            vu[t] = *reinterpret_cast<const uint4*>(vc + at);
        }
#pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const bool live = j + 16 * t < last;
            const float4 k0 = tf_unpack_half4_u2(make_uint2(ku[t].x, ku[t].y)), k1 = tf_unpack_half4_u2(make_uint2(ku[t].z, ku[t].w));
            const float4 v0 = tf_unpack_half4_u2(make_uint2(vu[t].x, vu[t].y)), v1 = tf_unpack_half4_u2(make_uint2(vu[t].z, vu[t].w));
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float s = tf_dot4(q[g][0], k0) + tf_dot4(q[g][1], k1);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                if (s == INFINITY) s = 3.402823466e38f;
                if (!live) s = -INFINITY;
                const float top = fmaxf(m[g], s), decay = m[g] == top ? 1.0f : tf_ex2_ftz(m[g] - top);
                const float w = s == -INFINITY ? 0.0f : tf_ex2_ftz(s - top);
                m[g] = top;
                mass[g] = mass[g] * decay + w;
                acc[g][0] = make_float4(acc[g][0].x * decay + w * v0.x, acc[g][0].y * decay + w * v0.y, acc[g][0].z * decay + w * v0.z, acc[g][0].w * decay + w * v0.w);
                acc[g][1] = make_float4(acc[g][1].x * decay + w * v1.x, acc[g][1].y * decay + w * v1.y, acc[g][1].z * decay + w * v1.z, acc[g][1].w * decay + w * v1.w);
            }
        }
    }
    // smem: per warp and query head 64 sums, then maximum and mass.
    float* out = smem + warp * G * 66;
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float top = fmaxf(m[g], __shfl_xor_sync(0xffffffffu, m[g], 8));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float w = m[g] == -INFINITY ? 0.0f : tf_ex2_ftz(m[g] - top);
        float a[9] = {acc[g][0].x, acc[g][0].y, acc[g][0].z, acc[g][0].w, acc[g][1].x, acc[g][1].y, acc[g][1].z, acc[g][1].w, mass[g]};
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            a[i] *= w;
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
        }
        if (lane < 8) {
            float* dst = out + g * 66 + c;
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = a[i];
        }
        if (lane == 0) { out[g * 66 + 64] = top; out[g * 66 + 65] = a[8]; }
    }
    __syncthreads();
    // Range sums go out as [unit][head][64], with (maximum, mass) of all ranges behind them.
    float2* moments = reinterpret_cast<float2*>(p.part + (size_t)I3_MAX_UNITS * p.H * 64);
    for (int e = tid; e < G * 64; e += 128) {
        const int g = e / 64, d = e % 64;
        const float *a = smem + g * 66, *b = a + G * 66, *cc = b + G * 66, *dd = cc + G * 66;
        const float top = fmaxf(fmaxf(a[64], b[64]), fmaxf(cc[64], dd[64]));
        const float wa = a[64] == -INFINITY ? 0.0f : tf_ex2_ftz(a[64] - top), wb = b[64] == -INFINITY ? 0.0f : tf_ex2_ftz(b[64] - top);
        const float wc = cc[64] == -INFINITY ? 0.0f : tf_ex2_ftz(cc[64] - top), wd = dd[64] == -INFINITY ? 0.0f : tf_ex2_ftz(dd[64] - top);
        const int h = kh * G + g;
        p.part[(size_t)(unit * p.H + h) * 64 + d] = (a[d] * wa + b[d] * wb) + (cc[d] * wc + dd[d] * wd);
        if (d == 0) moments[h * I3_MAX_UNITS + unit] = make_float2(top, (a[65] * wa + b[65] * wb) + (cc[65] * wc + dd[65] * wd));
    }
}

extern "C" __global__ void __launch_bounds__(128) i3_step(I3State* st, const I3StepLayer* __restrict__ layers, I3StepParams p)
{
    if (st->done) return;
    __shared__ __align__(16) float xs[I3_MAX_K];
    __shared__ float s_sq[4];
    const int pos = st->pos, keys = pos + 1, D = p.D, qkv_rows = (p.H + 2 * p.KVH) * 64;
    const float eps = st->rms_eps;
    const __half* token = reinterpret_cast<const __half*>(p.embed) + (size_t)st->cur_tok * D;
    const int most = min(I3_MAX_UNITS, (int)gridDim.x / p.KVH);
    const int per = (max(64, (keys + most - 1) / most) + 15) / 16 * 16, units = (keys + per - 1) / per;
    unsigned int target = 0;
    int q0, q1, d0, d1, f0, f1, v0, v1;
    i3_share(qkv_rows, q0, q1);
    i3_share(D, d0, d1);
    i3_share(p.ffn, f0, f1);
    i3_share(p.vocab, v0, v1);
    auto zero = [](int) { return 0.0f; };
    auto residual = [&](int k) { return *reinterpret_cast<const float4*>(p.x + k); };
    auto embedded = [&](int k) { return tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(token + k)); };
    I3StepLayer L = layers[0], next = L;
    bool last = false;
    // Memory should never idle, nor hold a burst that delays the reads of the current phase. Each phase
    // therefore asks for about a fifth of what the following layer reads, at least four phases early.
    auto ahead = [&](int phase) {
        if (!p.prefetch) return;
        if (last) {
            i3_prefetch(p.embed, D * 2, v0, v1, phase, phase + 1);
            return;
        }
        const uint8_t* up = next.gu + (size_t)p.ffn * D * 2;
        if (phase == 0) i3_prefetch(next.qkv, D * 2, q0, q1);
        else if (phase == 4) i3_prefetch(next.down, p.ffn * 2, d0, d1);
        else {
            const int from = phase == 1 ? 0 : phase == 2 ? 20 : 60, to = phase == 1 ? 20 : phase == 2 ? 60 : 100;
            if (phase == 1) i3_prefetch(next.o, D * 2, d0, d1);
            i3_prefetch(next.gu, D * 2, f0, f1, from, to);
            i3_prefetch(up, D * 2, f0, f1, from, to);
        }
    };
    for (int l = 0; l < p.layers; ++l) {
        last = l + 1 == p.layers;
        if (!last) next = layers[l + 1];
        if (l == 0) i3_stage<true>(embedded, D, L.in_norm, eps, xs, s_sq);
        else i3_stage<true>(residual, D, L.in_norm, eps, xs, s_sq);
        i3_matmul<false>(L.qkv, qkv_rows, D, xs, p.qkv, q0, q1, zero);
        ahead(0);
        i3_grid_sync(&st->arrived, target);

        if ((int)blockIdx.x < p.KVH * units) i3_attend(L, p, pos, units, per, xs);
        ahead(1);
        i3_grid_sync(&st->arrived, target);

        {
            const float2* moments = reinterpret_cast<const float2*>(p.part + (size_t)I3_MAX_UNITS * p.H * 64);
            auto merged = [&](int k) {
                const int h = k / 64;
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                float top = -INFINITY, mass = 0.0f;
                for (int base = 0; base < units; base += 8) {
                    float2 ml[8];
                    float4 a[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int at = min(base + u, units - 1);
                        ml[u] = moments[h * I3_MAX_UNITS + at];
                        a[u] = *reinterpret_cast<const float4*>(p.part + (size_t)at * D + k);
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        if (base + u >= units) ml[u] = make_float2(-INFINITY, 0.0f);
                        const float peak = fmaxf(top, ml[u].x), decay = top == peak ? 1.0f : tf_ex2_ftz(top - peak);
                        const float w = ml[u].x == -INFINITY ? 0.0f : tf_ex2_ftz(ml[u].x - peak);
                        top = peak;
                        sum = make_float4(sum.x * decay + w * a[u].x, sum.y * decay + w * a[u].y, sum.z * decay + w * a[u].z, sum.w * decay + w * a[u].w);
                        mass = mass * decay + w * ml[u].y;
                    }
                }
                const float inv = mass == 0.0f ? 0.0f : 1.0f / mass;
                return make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv);
            };
            i3_stage<false>(merged, D, nullptr, eps, xs, s_sq);
            if (l == 0) i3_matmul<false>(L.o, D, D, xs, p.x, d0, d1, [&](int r) { return __half2float(token[r]); });
            else i3_matmul<false>(L.o, D, D, xs, p.x, d0, d1, [&](int r) { return p.x[r]; });
        }
        ahead(2);
        i3_grid_sync(&st->arrived, target);

        i3_stage<true>(residual, D, L.post_norm, eps, xs, s_sq);
        i3_matmul<true>(L.gu, p.ffn, D, xs, p.act, f0, f1, zero);
        ahead(3);
        i3_grid_sync(&st->arrived, target);

        i3_stage<false>([&](int k) { return *reinterpret_cast<const float4*>(p.act + k); }, p.ffn, nullptr, eps, xs, s_sq);
        i3_matmul<false>(L.down, D, p.ffn, xs, p.x, d0, d1, [&](int r) { return p.x[r]; });
        ahead(4);
        i3_grid_sync(&st->arrived, target);
        L = next;
    }
    i3_stage<true>(residual, D, p.norm, eps, xs, s_sq);
    i3_matmul<false>(p.embed, p.vocab, D, xs, p.logits, v0, v1, zero);
    __syncthreads();
    if (threadIdx.x == 0) atomicInc(&st->arrived, target + gridDim.x - 1);
}

// =========================================================================
// 4. Sampler: one block of 1024 threads over the vocabulary
// =========================================================================
__device__ __forceinline__ uint32_t i3_hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Block-wide sum broadcast to every thread (red needs 33 floats).
__device__ __forceinline__ float i3_block_sum(float v, float* red, int tid) {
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

__device__ __forceinline__ float i3_block_max(float v, float* red, int tid) {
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

// Greedy argmax (first index on ties, like torch.argmax) or temperature / top-k / top-p
// sampling with a counter-based hash RNG keyed by (seed, step). Emits the token, advances
// pos/step and raises done on EOS, max_steps or a full KV cache. One block for each row.
extern "C" __global__ void __launch_bounds__(I3_SAMPLER_TB) i3_sample(
    I3State* __restrict__ st, const float* __restrict__ logits, int* __restrict__ out_tokens, I3SampleParams p)
{
    st += blockIdx.x;
    logits += (size_t)blockIdx.x * p.vocab;
    out_tokens += (size_t)blockIdx.x * p.steps_cap;
    if (st->done) return;
    __shared__ float red[33];
    __shared__ int redi[32];
    __shared__ int pick_s;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, V = p.vocab;

    float best = -INFINITY, lo = INFINITY;
    int besti = 0x7fffffff;
    for (int i = tid; i < V; i += I3_SAMPLER_TB) {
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
    int tok = pick_s;
    __syncthreads();

    if (tok < 0 || tok >= V) {
        if (tid == 0) st->done = I3_DONE_NO_TOKEN;
        return;
    }

    if (st->do_sample) {
        const float lo_all = -i3_block_max(-lo, red, tid);
        const float inv_t = 1.0f / fmaxf(st->temperature, 1e-5f);
        float tk = lo_all;  // top-k: largest logit threshold keeping >= k tokens
        const int k = st->top_k;
        if (k > 0 && k < V) {
            float a = lo_all, b = mx;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b), cnt = 0.0f;
                for (int i = tid; i < V; i += I3_SAMPLER_TB) cnt += (logits[i] >= mid) ? 1.0f : 0.0f;
                cnt = i3_block_sum(cnt, red, tid);
                if (cnt >= (float)k) a = mid; else b = mid;
            }
            tk = a;
        }
        float z = 0.0f;
        for (int i = tid; i < V; i += I3_SAMPLER_TB) { float v = logits[i]; z += (v >= tk) ? __expf((v - mx) * inv_t) : 0.0f; }
        z = i3_block_sum(z, red, tid);
        float tp = tk;      // top-p: largest threshold whose kept mass >= top_p * z
        if (st->top_p < 1.0f) {
            float a = tk, b = mx, target = st->top_p * z;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b), mass = 0.0f;
                for (int i = tid; i < V; i += I3_SAMPLER_TB) { float v = logits[i]; mass += (v >= mid) ? __expf((v - mx) * inv_t) : 0.0f; }
                mass = i3_block_sum(mass, red, tid);
                if (mass >= target) a = mid; else b = mid;
            }
            tp = a;
        }
        // Inverse-CDF draw over kept tokens in index order (contiguous slice per thread).
        const int per = (V + I3_SAMPLER_TB - 1) / I3_SAMPLER_TB;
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
        if (tid == 0) pick_s = -1;
        __syncthreads();
        float sg_off = 0.0f, total = 0.0f;
        for (int s = 0; s < 32; ++s) { float r = red[s]; total += r; if (s < warp) sg_off += r; }
        const float before = sg_off + incl - mine;
        uint32_t hsh = i3_hash(st->seed_lo ^ i3_hash((uint32_t)st->step * 0x9E3779B9u + st->seed_hi));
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
            pick_s = pick;
        }
        __syncthreads();
        if (pick_s >= 0) tok = pick_s;
    }

    if (tid == 0) {
        int step = st->step;
        if (step < p.steps_cap) out_tokens[step] = tok;
        st->step = step + 1;
        st->cur_tok = tok;
        st->pos = st->pos + 1;
        bool stop = (st->step >= st->max_steps) || (st->pos >= st->max_pos);
        for (int e = 0; e < st->n_eos && e < I3_MAX_EOS; ++e) stop = stop || (tok == st->eos[e]);
        st->done = stop ? 1 : 0;
    }
}

// =========================================================================
// 5. BF12 2-plane packer (layout shared with the core pools: hi8 = sign | exp4 | mant3,
//    lo4 = mant[3..6]; |w| >= 2 escapes to the FP16 CSR list built by Bf12Pool::build)
// =========================================================================
__device__ __forceinline__ void i3_bf12_encode(uint16_t hbits, int row, int col, uint32_t* esc_cnt,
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

extern "C" __global__ void i3_pack_bf12(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ W_hi8, uint8_t* __restrict__ W_lo4,
    uint32_t* __restrict__ esc_cnt, Bf12RawEsc* __restrict__ esc_raw, Bf12PackParams p)
{
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int K2 = p.K >> 1;
    if (gid >= (uint64_t)p.N * (uint64_t)K2) return;
    int row = (int)(gid / (uint64_t)K2), col0 = (int)(gid - (uint64_t)row * K2) << 1;
    uint8_t hi0, lo0, hi1, lo1;
    i3_bf12_encode(src[gid * 2], row, col0, esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    i3_bf12_encode(src[gid * 2 + 1], row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    W_hi8[gid * 2] = hi0;
    W_hi8[gid * 2 + 1] = hi1;
    W_lo4[gid] = (uint8_t)(lo0 | (lo1 << 4));
}
