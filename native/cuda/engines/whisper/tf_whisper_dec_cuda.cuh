// SPDX-License-Identifier: MIT
// tinyfused Zero-Sync Bare-CUDA Whisper Autoregressive Decoder Kernels (tf_whisper_dec_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN / CTranslate2!).
//
// Kernel Optimization Features:
//   1. Zero-I2F vectorized __half2 Q8_g32 GEMV (PRMT + HSUB2 + half22float2, 1 scale/8 weights!)
//   2. BF12: 12-bit BF16-precision (lossless for BF16, 25% smaller than FP16) 2-plane (W_hi8 + W_lo4) + CSR escape list GEMV (-25% DRAM BW vs FP16!)
//      Unpacks 2 weights in parallel directly into __half2 via __byte_perm + bit-ops (zero I2F!)
//   3. 128-bit uint4 FP16 GEMV (for direct FP16 vs BF12 vs Q8 ablation!)
//   4. 1 row/warp (4 rows/blk) on decoder layers + 2 rows/warp (8 rows/blk) on LM head!
//   5. Vectorized 8-warp __half2 Causal Self-Attention + Split-K=8 Cross-Attention (FP16 & Q8 xKV)
//   6. Zero-spill register-resident Top-10 Whisper timestamp/suppression filter + CT2 Beam-5 commit!
//      (ALL local arrays eliminated or placed in __shared__ -> local = 0 B across every kernel!)

#include "tf_cuda_common.cuh"

#define MAX_BEAMS   8
#define MAX_DEC_CTX 512
#define MAX_FIN_HYP 16
#define XATTN_SPLIT 16
#ifndef WH_TILES
#define WH_TILES 12 // width of the model / 64
#endif
#define AHEAD 8 // keys of a warp that travel together
#define LOGITS_AHEAD 8 // logits of a thread that travel together

__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ int warp_min_i(int v) { return tf_warp_min_i(v); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return tf_clampf(x, lo, hi); }
__device__ __forceinline__ float dec_gelu_exact(float x) { return tf_geluf(x); }
__device__ __forceinline__ float dec_gelu_tanh(float x) { return tf_gelu_tanhf(x); }
__device__ __forceinline__ float dec_silu(float x) { return tf_siluf(x); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return tf_dot4(a, b); }
__device__ __forceinline__ float4 q8x4_to_float4(uint32_t packed) { return tf_q8x4_to_float4(packed); }
__device__ __forceinline__ float4 bf12x4_to_float4(uint32_t hi32, uint32_t lo16) { return tf_bf12x4_fixed_to_float4(hi32, lo16); }

// Must match C++ WhDecState byte-for-byte!
struct DecState {
    int pos;
    int step;
    int max_steps;
    int prompt_len;
    int beam_size;
    int active_beams;
    int done;
    int n_finished;
    int target_finished;
    float length_penalty;
    int eot_id;
    int no_ts_id;
    int ts_begin_id;
    int blank_tok_id;
    int use_ts_rules;
    int suppress_blank;
    int max_init_ts;
    int ping;
    int best_fin_idx;
    int enc_len;
    int eot_ranks;  // beam search: how many of the best candidates may end a text

    int   cur_tok[MAX_BEAMS];
    float beam_score[MAX_BEAMS];
    int   seq_len[MAX_BEAMS];

    float fin_score[MAX_FIN_HYP];
    float fin_cum_lp[MAX_FIN_HYP];
    int   fin_len[MAX_FIN_HYP];

    int    out_tokens[2][MAX_BEAMS][MAX_DEC_CTX];
    int    fin_tokens[MAX_FIN_HYP][MAX_DEC_CTX];
    int8_t kv_map[2][MAX_BEAMS][MAX_DEC_CTX];
};

// A decoder step has `beams` rows for each window, one window after the other, and each window its own state. Moves `st` and
// `b` from a row of the step to its window. False if nobody needs the row.
__device__ __forceinline__ bool dec_row(const DecState* __restrict__& st, int& b, int beams) {
    st += b / beams;
    b %= beams;
    return !st->done && b < st->active_beams;
}

// =========================================================================
// 0. GPU BF12 2-PLANE PACKER KERNEL
// =========================================================================
struct Bf12PackParams { int N, K, esc_cap, pad0; };
struct Bf12RawEsc { int32_t row; uint16_t col; uint16_t val_bits; };

extern "C" __global__ void tf_dec_pack_bf12(
    const uint16_t* __restrict__ src,
    uint8_t* __restrict__ W_hi8,
    uint8_t* __restrict__ W_lo4,
    uint32_t* __restrict__ esc_cnt,
    Bf12RawEsc* __restrict__ esc_raw,
    Bf12PackParams p)
{
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int K2 = p.K >> 1;
    uint64_t total = (uint64_t)p.N * (uint64_t)K2;
    if (gid >= total) return;

    int row  = (int)(gid / (uint64_t)K2);
    int col0 = (int)(gid - (uint64_t)row * (uint64_t)K2) << 1;
    uint16_t wx = src[gid * 2 + 0];
    uint16_t wy = src[gid * 2 + 1];

    uint8_t hi0, lo0, hi1, lo1;
    {
        uint32_t h32 = (uint32_t)wx;
        uint32_t exp = (h32 >> 10) & 0x1Fu;
        uint32_t rb  = 3u + ((h32 >> 3) & 1u);
        uint32_t hr  = (h32 + rb) & ~7u;
        uint32_t hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u) {
            uint32_t slot = atomicAdd(esc_cnt, 1u);
            if ((int)slot < p.esc_cap) esc_raw[slot] = { row, (uint16_t)col0, wx };
            hi0 = 0u; lo0 = 0u;
        } else {
            hi0 = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo0 = (uint8_t)((hr >> 3) & 0xFu);
        }
    }
    {
        uint32_t h32 = (uint32_t)wy;
        uint32_t exp = (h32 >> 10) & 0x1Fu;
        uint32_t rb  = 3u + ((h32 >> 3) & 1u);
        uint32_t hr  = (h32 + rb) & ~7u;
        uint32_t hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u) {
            uint32_t slot = atomicAdd(esc_cnt, 1u);
            if ((int)slot < p.esc_cap) esc_raw[slot] = { row, (uint16_t)(col0 + 1), wy };
            hi1 = 0u; lo1 = 0u;
        } else {
            hi1 = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo1 = (uint8_t)((hr >> 3) & 0xFu);
        }
    }
    W_hi8[gid * 2 + 0] = hi0;
    W_hi8[gid * 2 + 1] = hi1;
    W_lo4[gid]         = (uint8_t)(lo0 | (lo1 << 4));
}

// =========================================================================
// 1. TOKEN + POSITIONAL EMBEDDING
// =========================================================================
struct DecEmbedParams { int D, M, pos_offset, is_prefill, vocab, beams; };

extern "C" __global__ void tf_dec_retile(const unsigned* src, unsigned* dst, unsigned* tail, int N, int K, int to_tiles) {
    tf_retile(src, dst, tail, N, K, to_tiles);
}

extern "C" __global__ void tf_dec_embed(
    const DecState* __restrict__ st,
    const int* __restrict__ prompt_toks,
    const void* __restrict__ tok_emb,
    const void* __restrict__ tok_tail,
    const float* __restrict__ pos_emb,
    float* __restrict__ h_res,
    DecEmbedParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int row = (int)blockIdx.y;
    int b = row;
    if (d >= p.D || !(p.is_prefill ? b < p.M : dec_row(st, b, p.beams))) return;

    int tok = p.is_prefill ? prompt_toks[b] : st->cur_tok[b];
    int pos = p.is_prefill ? (p.pos_offset + b) : st->pos;
    h_res[(size_t)row * p.D + d] = __half2float(reinterpret_cast<const __half*>(tf_tile_at(tok_emb, tok_tail, p.vocab, p.D, tok, d & ~1))[d & 1]) + pos_emb[(size_t)pos * p.D + d];
}

// =========================================================================
// 2. FAST REGISTER-RESIDENT VECTORIZED DECODER LAYERNORM (0 spills!)
//    128 threads/block: handles D up to 2048 (small=768, medium=1024, large=1280)
//    with SINGLE global read + 4-warp reduction + vectorized float4 write!
// =========================================================================
struct DecNormParams { int D, M, norm_type, is_prefill; float eps; int beams; };

extern "C" __global__ void tf_dec_norm(
    const DecState* __restrict__ st,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b_vec,
    float* __restrict__ y,
    DecNormParams p)
{
    int row = (int)blockIdx.x, b = row;
    int tid = (int)threadIdx.x; // 128 threads
    int D4 = p.D >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * p.D);
    const float4* w4  = reinterpret_cast<const float4*>(w);
    const float4* b4  = reinterpret_cast<const float4*>(b_vec);
    const size_t yr   = (size_t)row * D4;

    // Everything is on its way before the state says whether the row is wanted: the kernel waits once and not three times.
    float4 v[4], ww[4], bb[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int at = tid + 128 * i;
        v[i] = ww[i] = bb[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (at < D4) { v[i] = xr4[at]; ww[i] = w4[at]; bb[i] = b4[at]; }
    }
    if (!(p.is_prefill ? row < p.M : dec_row(st, b, p.beams))) return;
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (tid + 128 * i >= D4) continue;
        sum += v[i].x + v[i].y + v[i].z + v[i].w;
        sum2 += v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w;
    }

    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts  = s_sum[0]  + s_sum[1]  + s_sum[2]  + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int at = tid + 128 * i;
        if (at < D4) reinterpret_cast<float4*>(y)[yr + at] = make_float4(
            fmaf((v[i].x - mean) * inv, ww[i].x, bb[i].x), fmaf((v[i].y - mean) * inv, ww[i].y, bb[i].y),
            fmaf((v[i].z - mean) * inv, ww[i].z, bb[i].z), fmaf((v[i].w - mean) * inv, ww[i].w, bb[i].w));
    }
}

// =========================================================================
// 3. HIGH-OCCUPANCY VECTORIZED MULTI-BEAM GEMVs (Q8_g32, BF12, FP16)
// =========================================================================
struct DecGemvParams { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off, beams; };
struct DecBf12Params { DecGemvParams base; int n_esc; int pad0; };

__device__ __forceinline__ void dec_gemv_store_epi(
    int epi, int n, int b, int pos, float val,
    const DecGemvParams& p,
    float* Y, __half* self_K, __half* self_V)
{
    if (epi == 0) {
        Y[(size_t)b * p.N + n] = val;
    } else if (epi == 1) {
        Y[(size_t)b * p.N + n] += val;
    } else if (epi < 5) {
        const float y = epi == 2 ? dec_gelu_exact(val) : epi == 3 ? dec_gelu_tanh(val) : dec_silu(val);
        Y[(size_t)b * p.N + n] = y;
    } else if (epi == 5) {
        int D = p.D;
        if (n < D) {
            Y[(size_t)b * D + n] = val;
        } else if (n < 2 * D) {
            int dn = n - D;
            int h = dn / p.Dh, dh = dn - h * p.Dh;
            int kv_b = p.is_prefill ? 0 : b;
            int kv_t = p.is_prefill ? b : pos;
            self_K[(((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh + dh] = __float2half(val);
        } else {
            int dn = n - 2 * D;
            int h = dn / p.Dh, dh = dn - h * p.Dh;
            int kv_b = p.is_prefill ? 0 : b;
            int kv_t = p.is_prefill ? b : pos;
            self_V[(((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh + dh] = __float2half(val);
        }
    }
}

// --- 3a. Q8_g32 Zero-I2F Layer GEMV (1 row/warp, 4 rows/blk) ---
template <int CAP, bool HAS_BIAS>
__device__ __forceinline__ void tf_dec_gemv_q8_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    __half* __restrict__ self_K,
    __half* __restrict__ self_V,
    DecGemvParams p)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid  = (int)threadIdx.x;
    int sgid = tid >> 5;
    int lane = tid & 31;
    int n = (int)blockIdx.x * 4 + sgid;
    if (n >= p.N) return;

    int K = p.K;
    int nGroups = K >> 5;
    const int8_t* w_row = Wq + (size_t)n * K;
    const __half* s_row = Ws + (size_t)n * nGroups;

    float acc[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    // Vectorized 16-byte uint4 Q8_g32 loads (16 weights/lane = 512/warp pass, 2x fewer iters & scale loads!)
    int lane16 = lane << 4;
    for (int base = 0; base < K; base += 512) {
        int gk = base + lane16;
        if (gk < K) {
            float sc = __half2float(s_row[gk >> 5]);
            uint4 w16 = tf_ld_cs_u4(w_row + gk);
            float4 wf0 = q8x4_to_float4(w16.x);
            float4 wf1 = q8x4_to_float4(w16.y);
            float4 wf2 = q8x4_to_float4(w16.z);
            float4 wf3 = q8x4_to_float4(w16.w);
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    float4 xv0 = __ldg(reinterpret_cast<const float4*>(xb));
                    float4 xv1 = __ldg(reinterpret_cast<const float4*>(xb + 4));
                    float4 xv2 = __ldg(reinterpret_cast<const float4*>(xb + 8));
                    float4 xv3 = __ldg(reinterpret_cast<const float4*>(xb + 12));
                    acc[b] = fmaf(sc, (dot4(wf0, xv0) + dot4(wf1, xv1)) + (dot4(wf2, xv2) + dot4(wf3, xv3)), acc[b]);
                }
            }
        }
    }

    float bv = HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    #pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = warp_sum(acc[b]) + bv;
            if (lane == 0) dec_gemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
        }
    }
}

// --- 3b. Q8_g32 Specialized LM-Head GEMV (2 rows/warp, 8 rows/blk, X reused in regs!) ---
template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_q8_lm_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const int8_t* __restrict__ Wq,
    const __half* __restrict__ Ws,
    float* __restrict__ Y,
    DecGemvParams p)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid  = (int)threadIdx.x;
    int sgid = tid >> 5;
    int lane = tid & 31;
    int n0 = (int)blockIdx.x * 8 + sgid * 2;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1 < p.N);

    int K = p.K;
    int nGroups = K >> 5;
    const int8_t* w0 = Wq + (size_t)n0 * K;
    const __half* s0 = Ws + (size_t)n0 * nGroups;
    const int8_t* w1 = has1 ? (w0 + K) : w0;
    const __half* s1 = has1 ? (s0 + nGroups) : s0;

    float a0[CAP], a1[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    int lane16 = lane << 4;
    for (int base = 0; base < K; base += 512) {
        int gk = base + lane16;
        if (gk < K) {
            int g = gk >> 5;
            float sc0 = __half2float(s0[g]);
            uint4 u0 = tf_ld_cs_u4(w0 + gk);
            float4 w0a = q8x4_to_float4(u0.x), w0b = q8x4_to_float4(u0.y);
            float4 w0c = q8x4_to_float4(u0.z), w0d = q8x4_to_float4(u0.w);

            float sc1 = has1 ? __half2float(s1[g]) : 0.0f;
            uint4 u1 = has1 ? tf_ld_cs_u4(w1 + gk) : make_uint4(0u, 0u, 0u, 0u);
            float4 w1a = has1 ? q8x4_to_float4(u1.x) : make_float4(0,0,0,0);
            float4 w1b = has1 ? q8x4_to_float4(u1.y) : make_float4(0,0,0,0);
            float4 w1c = has1 ? q8x4_to_float4(u1.z) : make_float4(0,0,0,0);
            float4 w1d = has1 ? q8x4_to_float4(u1.w) : make_float4(0,0,0,0);

            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    float4 xv0 = __ldg(reinterpret_cast<const float4*>(xb));
                    float4 xv1 = __ldg(reinterpret_cast<const float4*>(xb + 4));
                    float4 xv2 = __ldg(reinterpret_cast<const float4*>(xb + 8));
                    float4 xv3 = __ldg(reinterpret_cast<const float4*>(xb + 12));
                    a0[b] = fmaf(sc0, (dot4(w0a, xv0) + dot4(w0b, xv1)) + (dot4(w0c, xv2) + dot4(w0d, xv3)), a0[b]);
                    if (has1) a1[b] = fmaf(sc1, (dot4(w1a, xv0) + dot4(w1b, xv1)) + (dot4(w1c, xv2) + dot4(w1d, xv3)), a1[b]);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float r0 = warp_sum(a0[b]);
            float r1 = has1 ? warp_sum(a1[b]) : 0.0f;
            if (lane == 0) {
                Y[(size_t)(p.b_off + b) * p.N + n0] = r0;
                if (has1) Y[(size_t)(p.b_off + b) * p.N + n0 + 1] = r1;
            }
        }
    }
}

// --- 3c. BF12 2-Plane + CSR Escape List Layer GEMV (1 row/warp, 4 rows/blk) ---
template <int CAP, bool HAS_BIAS>
__device__ __forceinline__ void tf_dec_gemv_bf12_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const __half* __restrict__ esc_val,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    __half* __restrict__ self_K,
    __half* __restrict__ self_V,
    DecBf12Params bp)
{
    const DecGemvParams& p = bp.base;
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid  = (int)threadIdx.x;
    int sgid = tid >> 5;
    int lane = tid & 31;
    int n = (int)blockIdx.x * 4 + sgid;
    if (n >= p.N) return;

    int K = p.K;
    int K2 = K >> 1;
    const uint8_t* wh = W_hi8 + (size_t)n * K;
    const uint8_t* wl = W_lo4 + (size_t)n * K2;

    float acc[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        if (gk < K) {
            uint2 h8   = *reinterpret_cast<const uint2*>(wh + gk);
            uint32_t l = *reinterpret_cast<const uint32_t*>(wl + (gk >> 1));
            float4 wf0 = bf12x4_to_float4(h8.x, l & 0xFFFFu);
            float4 wf1 = bf12x4_to_float4(h8.y, l >> 16);
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    float4 xv0 = *reinterpret_cast<const float4*>(xb);
                    float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
                    acc[b] += dot4(wf0, xv0) + dot4(wf1, xv1);
                }
            }
        }
    }

    float bv = HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    #pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = warp_sum(acc[b]) + bv;
            if (lane == 0) {
                if (bp.n_esc != 0) {
                    const float* xb = X + (size_t)(p.b_off + b) * K;
                    for (int e = esc_ptr[n], ee = esc_ptr[n + 1]; e < ee; ++e) {
                        v = fmaf(__half2float(esc_val[e]), xb[esc_col[e]], v);
                    }
                }
                dec_gemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
            }
        }
    }
}

// --- 3d. BF12 Specialized LM-Head GEMV (2 rows/warp, 8 rows/blk, -25% DRAM BW!) ---
template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_bf12_lm_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_hi8,
    const uint8_t* __restrict__ W_lo4,
    const int32_t* __restrict__ esc_ptr,
    const uint16_t* __restrict__ esc_col,
    const __half* __restrict__ esc_val,
    float* __restrict__ Y,
    DecBf12Params bp)
{
    const DecGemvParams& p = bp.base;
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid  = (int)threadIdx.x;
    int sgid = tid >> 5;
    int lane = tid & 31;
    int n0 = (int)blockIdx.x * 8 + sgid * 2;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1 < p.N);

    int K = p.K;
    int K2 = K >> 1;
    const uint8_t* wh0 = W_hi8 + (size_t)n0 * K;
    const uint8_t* wl0 = W_lo4 + (size_t)n0 * K2;
    const uint8_t* wh1 = has1 ? (wh0 + K)  : wh0;
    const uint8_t* wl1 = has1 ? (wl0 + K2) : wl0;

    float a0[CAP], a1[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        if (gk < K) {
            uint2 h0   = *reinterpret_cast<const uint2*>(wh0 + gk);
            uint32_t l0 = *reinterpret_cast<const uint32_t*>(wl0 + (gk >> 1));
            float4 w0a = bf12x4_to_float4(h0.x, l0 & 0xFFFFu);
            float4 w0b = bf12x4_to_float4(h0.y, l0 >> 16);

            uint2 h1   = has1 ? *reinterpret_cast<const uint2*>(wh1 + gk) : make_uint2(0u, 0u);
            uint32_t l1 = has1 ? *reinterpret_cast<const uint32_t*>(wl1 + (gk >> 1)) : 0u;
            float4 w1a = has1 ? bf12x4_to_float4(h1.x, l1 & 0xFFFFu) : make_float4(0,0,0,0);
            float4 w1b = has1 ? bf12x4_to_float4(h1.y, l1 >> 16)     : make_float4(0,0,0,0);

            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    float4 xv0 = *reinterpret_cast<const float4*>(xb);
                    float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
                    a0[b] += dot4(w0a, xv0) + dot4(w0b, xv1);
                    if (has1) a1[b] += dot4(w1a, xv0) + dot4(w1b, xv1);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float r0 = warp_sum(a0[b]);
            float r1 = has1 ? warp_sum(a1[b]) : 0.0f;
            if (lane == 0) {
                if (bp.n_esc != 0) {
                    const float* xb = X + (size_t)(p.b_off + b) * K;
                    for (int e = esc_ptr[n0], ee = esc_ptr[n0 + 1]; e < ee; ++e)
                        r0 = fmaf(__half2float(esc_val[e]), xb[esc_col[e]], r0);
                    if (has1) {
                        for (int e = esc_ptr[n0 + 1], ee = esc_ptr[n0 + 2]; e < ee; ++e)
                            r1 = fmaf(__half2float(esc_val[e]), xb[esc_col[e]], r1);
                    }
                }
                Y[(size_t)(p.b_off + b) * p.N + n0] = r0;
                if (has1) Y[(size_t)(p.b_off + b) * p.N + n0 + 1] = r1;
            }
        }
    }
}

// --- 3e. FP16 GEMVs ---
// Grid: (N / 16, inputs / 8), see tf_project_tiles.
extern "C" __global__ void tf_dec_project_f16(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint4* __restrict__ W,
    const uint4* __restrict__ tail,
    const float* __restrict__ bias,          // null: none
    float* __restrict__ Y,
    __half* __restrict__ self_K,
    __half* __restrict__ self_V,
    DecGemvParams p)
{
    const int done = st->done, pos = st->pos, active = st->active_beams, b0 = (int)blockIdx.y * 8, upto = min(8, p.M - b0);
    tf_project_tiles<WH_TILES>(X + (size_t)b0 * p.K, W, tail, bias, p.epi == 1 ? Y + (size_t)b0 * p.N : nullptr, p.N, p.K, upto,
        [&] { return p.is_prefill ? upto : done ? 0 : min(upto, active - b0); },
        [&](int n, int b, float y) { dec_gemv_store_epi(p.epi == 1 ? 0 : p.epi, n, b0 + b, pos, y, p, Y, self_K, self_V); });
}

// The same product for a step of several windows. A block keeps 16 rows of the weights for up to 8 * CHUNKS inputs, because
// reading the weights again for every 8 inputs costs more than the arithmetic. Grid (inputs / 8 / CHUNKS, N / 16): blocks
// with the same weights start together and find them in the L2. The layout and the two halves of X are those of
// tf_project_tiles.
#define CHUNKS 5
template <int WARPS>
__device__ __forceinline__ void dec_project_windows(const DecState* __restrict__ st, const float* __restrict__ X, const uint4* __restrict__ W,
                                                    const uint4* __restrict__ tail, const float* __restrict__ bias, float* __restrict__ Y,
                                                    __half* __restrict__ self_K, __half* __restrict__ self_V, const DecGemvParams& p) {
    constexpr int TILES = WH_TILES, AHEAD_W = 4, AHEAD_X = 2;
    __shared__ float4 parts[WARPS][CHUNKS][32];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, block = (int)blockIdx.y, first = (int)blockIdx.x * 8 * CHUNKS;
    const int row = lane >> 2, pair = (lane & 3) * 2, k0 = warp * 16 * TILES + pair;
    const uint4* w = (block + 1) * 16 <= p.N ? W + (size_t)block * 2 * p.K : tail;
    w += warp * TILES * 32 + lane;

    uint4 a[AHEAD_W];
    #pragma unroll
    for (int i = 0; i < AHEAD_W; ++i) a[i] = w[32 * i];
    bool live[CHUNKS];
    float2 in[AHEAD_X][CHUNKS][2];
    float4 d[CHUNKS];
    bool any = false;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        live[c] = false;
        const int end = min(first + 8 * c + 8, p.M);
        for (int r = first + 8 * c; r < end; r = (r / p.beams + 1) * p.beams) live[c] |= !st[r / p.beams].done;
        any |= live[c];
        d[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (!any) return;
    const auto load = [&](int i, int c) {
        const int r = first + 8 * c + row;
        const float2* x = reinterpret_cast<const float2*>(X + (size_t)r * p.K + k0);
        #pragma unroll
        for (int j = 0; j < 2; ++j) in[i % AHEAD_X][c][j] = r < p.M ? x[8 * i + 4 * j] : make_float2(0.0f, 0.0f);
    };
    #pragma unroll
    for (int i = 0; i < AHEAD_X; ++i)
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) if (live[c]) load(i, c);
    #pragma unroll
    for (int i = 0; i < TILES; ++i) {
        const uint4 ai = a[i % AHEAD_W];
        if (i + AHEAD_W < TILES) a[i % AHEAD_W] = w[32 * (i + AHEAD_W)];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            if (!live[c]) continue;
            const uint2 x0 = tf_split_pair(in[i % AHEAD_X][c][0]), x1 = tf_split_pair(in[i % AHEAD_X][c][1]);
            if (i + AHEAD_X < TILES) load(i + AHEAD_X, c);
            float4& y = d[c];
            tf_mma_m16n8k16_f16_f32_compat(y.x, y.y, y.z, y.w, ai.x, ai.y, ai.z, ai.w, x0.x, x1.x, y.x, y.y, y.z, y.w);
            tf_mma_m16n8k16_f16_f32_compat(y.x, y.y, y.z, y.w, ai.x, ai.y, ai.z, ai.w, x0.y, x1.y, y.x, y.y, y.z, y.w);
        }
    }
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) parts[warp][c][lane] = d[c];
    __syncthreads();
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        if (c % WARPS != warp || !live[c]) continue;
        float sum[4] = {};
        #pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            const float4 part = parts[j][c][lane];
            sum[0] += part.x;
            sum[1] += part.y;
            sum[2] += part.z;
            sum[3] += part.w;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = block * 16 + row + 8 * (i >> 1), r = first + 8 * c + pair + (i & 1);
            if (n >= p.N || r >= p.M) continue;
            // A finished window has no position left to write to. The order of the sums is that of tf_project_tiles, so a
            // window gets the same bits here as alone.
            const DecState* of = st + r / p.beams;
            if (of->done) continue;
            float own = 0.0f;
            if (bias) own = bias[n];
            if (p.epi == 1) own += Y[(size_t)r * p.N + n];
            own += sum[i];
            dec_gemv_store_epi(p.epi == 1 ? 0 : p.epi, n, r, of->pos, own, p, Y, self_K, self_V);
        }
    }
}
#define DEF_PROJECT_WINDOWS(WARPS) \
extern "C" __global__ void tf_dec_project_windows_##WARPS(const DecState* st, const float* X, const uint4* W, const uint4* tail, const float* bias, \
                                                         float* Y, __half* self_K, __half* self_V, DecGemvParams p) { \
    dec_project_windows<WARPS>(st, X, W, tail, bias, Y, self_K, self_V, p); \
}
DEF_PROJECT_WINDOWS(4) DEF_PROJECT_WINDOWS(16)

#define DEF_GEMV_Q8(CAP, HB, SUF) \
extern "C" __global__ void tf_dec_gemv_q8_b##CAP##_##SUF( \
    const DecState* st, const float* X, const int8_t* Wq, const __half* Ws, const float* bias, \
    float* Y, __half* sK, __half* sV, DecGemvParams p) { \
    tf_dec_gemv_q8_impl<CAP, HB>(st, X, Wq, Ws, bias, Y, sK, sV, p); \
}

#define DEF_GEMV_BF12(CAP, HB, SUF) \
extern "C" __global__ void tf_dec_gemv_bf12_b##CAP##_##SUF( \
    const DecState* st, const float* X, const uint8_t* Wh, const uint8_t* Wl, \
    const int32_t* ep, const uint16_t* ec, const __half* ev, const float* bias, \
    float* Y, __half* sK, __half* sV, DecBf12Params bp) { \
    tf_dec_gemv_bf12_impl<CAP, HB>(st, X, Wh, Wl, ep, ec, ev, bias, Y, sK, sV, bp); \
}

#define DEF_GEMV_LM(CAP) \
extern "C" __global__ void tf_dec_gemv_q8_lm_b##CAP( \
    const DecState* st, const float* X, const int8_t* Wq, const __half* Ws, float* Y, DecGemvParams p) { \
    tf_dec_gemv_q8_lm_impl<CAP>(st, X, Wq, Ws, Y, p); \
} \
extern "C" __global__ void tf_dec_gemv_bf12_lm_b##CAP( \
    const DecState* st, const float* X, const uint8_t* Wh, const uint8_t* Wl, \
    const int32_t* ep, const uint16_t* ec, const __half* ev, float* Y, DecBf12Params bp) { \
    tf_dec_gemv_bf12_lm_impl<CAP>(st, X, Wh, Wl, ep, ec, ev, Y, bp); \
}

DEF_GEMV_Q8(1, false, nb)   DEF_GEMV_Q8(1, true, b)
DEF_GEMV_Q8(5, false, nb)   DEF_GEMV_Q8(5, true, b)
DEF_GEMV_Q8(8, false, nb)   DEF_GEMV_Q8(8, true, b)

DEF_GEMV_BF12(1, false, nb) DEF_GEMV_BF12(1, true, b)
DEF_GEMV_BF12(5, false, nb) DEF_GEMV_BF12(5, true, b)
DEF_GEMV_BF12(8, false, nb) DEF_GEMV_BF12(8, true, b)


DEF_GEMV_LM(1) DEF_GEMV_LM(5) DEF_GEMV_LM(8)

// =========================================================================
// 4. VECTORIZED 8-WARP CAUSAL SELF-ATTENTION (Dh=64 -> 1x __half2/lane!)
// =========================================================================
struct SelfAttnParams { int D, H, Dh, max_ctx, is_prefill, M; float scale; int beams; };

extern "C" __global__ void tf_dec_self_attn(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,
    const __half* __restrict__ self_K,
    const __half* __restrict__ self_V,
    float* __restrict__ Out,
    SelfAttnParams p)
{
    const int h = (int)blockIdx.x, row = (int)blockIdx.y;
    int b = row;
    if (h >= p.H || !(p.is_prefill ? b < p.M : dec_row(st, b, p.beams))) return;
    const int first_row = row - b; // of the window

    int tid = (int)threadIdx.x; // 256 threads = 8 warps
    int sgid = tid >> 5;
    int lane = tid & 31;
    int cur_pos = p.is_prefill ? b : st->pos;
    int ping = st->ping;

    const float2* qb2 = reinterpret_cast<const float2*>(Q + (size_t)row * p.D + h * 64);
    float2 qv = qb2[lane];

    float m_sg = -INFINITY, l_sg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    const __half2* K2 = reinterpret_cast<const __half2*>(self_K);
    const __half2* V2 = reinterpret_cast<const __half2*>(self_V);
    size_t h_stride = (size_t)p.H * p.max_ctx * 32;
    size_t h_off    = (size_t)h * p.max_ctx * 32;

    for (int first = sgid; first <= cur_pos; first += 8 * AHEAD) {
        int src_b[AHEAD];
        __half2 k[AHEAD], v[AHEAD];
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int t = first + 8 * i;
            src_b[i] = p.is_prefill ? 0 : (t < cur_pos ? first_row + (int)st->kv_map[ping][b][t] : row);
        }
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            const int t = first + 8 * i;
            const size_t kv_off = (size_t)src_b[i] * h_stride + h_off + (size_t)t * 32 + lane;
            if (t <= cur_pos) { k[i] = K2[kv_off]; v[i] = V2[kv_off]; }
        }
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (first + 8 * i > cur_pos) break;
            const float2 kv = __half22float2(k[i]), vv = __half22float2(v[i]);
            float score = warp_sum(fmaf(qv.x, kv.x, qv.y * kv.y)) * p.scale;
            float m_new = fmaxf(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : __expf(clampf(m_sg - m_new, -80.0f, 0.0f));
            float w     = __expf(clampf(score - m_new, -80.0f, 0.0f));
            l_sg = fmaf(l_sg, alpha, w);
            m_sg = m_new;
            o0 = fmaf(o0, alpha, w * vv.x);
            o1 = fmaf(o1, alpha, w * vv.y);
        }
    }

    __shared__ float s_m[8], s_l[8], s_o[8 * 64];
    if (lane == 0) { s_m[sgid] = m_sg; s_l[sgid] = l_sg; }
    s_o[sgid * 64 + lane * 2 + 0] = o0;
    s_o[sgid * 64 + lane * 2 + 1] = o1;
    __syncthreads();

    if (sgid == 0) {
        float mg = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 8; ++s) mg = fmaxf(mg, s_m[s]);
        float lg = 0.0f, og0 = 0.0f, og1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s_l[s] > 0.0f) {
                float w = __expf(clampf(s_m[s] - mg, -80.0f, 0.0f));
                lg  = fmaf(s_l[s], w, lg);
                og0 = fmaf(s_o[s * 64 + lane * 2 + 0], w, og0);
                og1 = fmaf(s_o[s * 64 + lane * 2 + 1], w, og1);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const size_t at = (size_t)row * p.D + h * 64 + lane * 2;
        Out[at] = og0 * inv_l;
        Out[at + 1] = og1 * inv_l;
    }
}

// =========================================================================
// 5. SPLIT-K MULTI-BEAM CROSS-ATTENTION (one kernel for FP16 xKV, two for Q8_g32)
// =========================================================================
// window_values: from one window's keys or values to the next one's
struct CrossAttnParams { int D, H, Dh, enc_len, is_prefill, M; float scale; int beams, window_values; };

// One head for up to ROWS queries of 64 values, in blocks of 128 threads with up to 96 keys each. It works as tf_attend
// does and adds the same numbers in the same order. A block is smaller, so that five fit a core: with two, a T4 needs three
// rounds for the 192 blocks of whisper-small, and its memory waits while each round computes.
#define XATTN_KEYS 96
template <int ROWS, class Live, class Store>
__device__ __forceinline__ void cross_attend(const float* Q, int stride, const __half* K, const __half* V, int keys, int split, int splits,
                                             float* partials, unsigned* arrivals, int inputs, Live live, float scale, Store store) {
    constexpr int DH = 64, SPAN = DH + 2, EACH = XATTN_KEYS / 8, PARTS = (ROWS * DH + 127) / 128; // EACH: keys of one of the 8 sums
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    struct Scores { float q[ROWS][DH], weight[ROWS][128]; };
    __shared__ __align__(16) union { Scores of; float sums[8][ROWS][DH]; } s; // the scores are read before the sums are written
    __shared__ float2 peaks[4][ROWS]; // of a warp: the largest score, the sum of the weights
    __shared__ unsigned arrival;

    uint4 key[DH / 8];
    unsigned value[EACH][2]; // keys warp + 8 i and warp + 8 i + 4
    float mine[PARTS] = {};
    if (tid < keys) {
        const uint4* k = reinterpret_cast<const uint4*>(K + (size_t)tid * DH);
        #pragma unroll
        for (int i = 0; i < DH / 8; ++i) key[i] = k[i];
    }
    #pragma unroll
    for (int i = 0; i < 2 * EACH; ++i)
        if (warp + 4 * i < keys) value[i / 2][i % 2] = reinterpret_cast<const unsigned*>(V + (size_t)(warp + 4 * i) * DH)[lane];
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) {
        const int to = tid + 128 * i, b = to / DH;
        if (b < inputs && b < ROWS) mine[i] = Q[(size_t)b * stride + to % DH];
    }
    const int rows = live();
    if (rows <= 0) return;
    #pragma unroll
    for (int i = 0; i < PARTS; ++i) if (tid + 128 * i < ROWS * DH) s.of.q[0][tid + 128 * i] = mine[i] * scale;
    __syncthreads();

    float score[ROWS];
    #pragma unroll
    for (int b = 0; b < ROWS; ++b) {
        score[b] = -INFINITY;
        if (tid < keys) {
            const float4* qb = reinterpret_cast<const float4*>(s.of.q[b]);
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < DH / 8; ++i)
                sum += tf_dot4(tf_unpack_half4_u2(make_uint2(key[i].x, key[i].y)), qb[2 * i]) + tf_dot4(tf_unpack_half4_u2(make_uint2(key[i].z, key[i].w)), qb[2 * i + 1]);
            score[b] = sum;
        }
        const float top = tf_warp_max(score[b]);
        if (lane == 0) peaks[warp][b].x = top;
    }
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < ROWS; ++b) {
        float top = -INFINITY;
        #pragma unroll
        for (int j = 0; j < 4; ++j) top = fmaxf(top, peaks[j][b].x);
        const float w = tid < keys ? __expf(tf_clampf(score[b] - top, -80.0f, 0.0f)) : 0.0f, sum = tf_warp_sum(w);
        s.of.weight[b][tid] = w;
        if (lane == 0) peaks[warp][b].y = sum;
    }
    __syncthreads();

    float2 out[2][ROWS];
    #pragma unroll
    for (int i = 0; i < 2 * ROWS; ++i) out[i / ROWS][i % ROWS] = make_float2(0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 2 * EACH; ++i) {
        const int t = warp + 4 * i;
        if (t >= keys) break;
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&value[i / 2][i % 2]));
        #pragma unroll
        for (int b = 0; b < ROWS; ++b) {
            const float w = s.of.weight[b][t];
            out[i % 2][b].x = fmaf(w, v.x, out[i % 2][b].x);
            out[i % 2][b].y = fmaf(w, v.y, out[i % 2][b].y);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2 * ROWS; ++i) reinterpret_cast<float2*>(s.sums[warp + 4 * (i / ROWS)][i % ROWS])[lane] = out[i / ROWS][i % ROWS];
    __syncthreads();

    volatile float* shared = partials; // [ROWS, splits, SPAN]
    for (int to = tid; to < rows * DH; to += 128) {
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) sum += s.sums[j][0][to];
        shared[((to / DH) * splits + split) * SPAN + to % DH] = sum;
    }
    if (tid < rows) {
        float top = -INFINITY, all = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            top = fmaxf(top, peaks[j][tid].x);
            all += peaks[j][tid].y;
        }
        shared[(tid * splits + split) * SPAN + DH] = top;
        shared[(tid * splits + split) * SPAN + DH + 1] = all;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) arrival = atomicInc(arrivals, splits - 1);
    __syncthreads();
    if (arrival != (unsigned)splits - 1) return;
    __threadfence();
    for (int to = tid; to < rows * DH; to += 128) {
        volatile float* row = shared + (to / DH) * splits * SPAN;
        float top = -INFINITY, all = 0.0f, y = 0.0f;
        for (int first = 0; first < splits; first += 8) {
            float peak[8], weights[8], part[8], next = top;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                volatile float* at_split = row + (first + j) * SPAN;
                const bool there = first + j < splits;
                peak[j] = there ? at_split[DH] : -INFINITY;
                weights[j] = there ? at_split[DH + 1] : 0.0f;
                part[j] = there ? at_split[to % DH] : 0.0f;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) next = fmaxf(next, peak[j]);
            const float old = __expf(tf_clampf(top - next, -80.0f, 0.0f));
            all *= old;
            y *= old;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = __expf(tf_clampf(peak[j] - next, -80.0f, 0.0f));
                all = fmaf(weights[j], w, all);
                y = fmaf(part[j], w, y);
            }
            top = next;
        }
        store(to / DH, to % DH, y / all);
    }
}

// Grid (XATTN_SPLIT, H, chunks), 128 threads (see cross_attend) or 256 (see tf_attend) with the same bits. A chunk has CAP rows of
// a prompt, or the beams of one window.
template <int CAP, int THREADS>
__device__ __forceinline__ void tf_dec_cross_attn(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,
    const __half* __restrict__ xK,           // [H, enc_len, 64]
    const __half* __restrict__ xV,
    float* partials,                         // [chunks, H, CAP, XATTN_SPLIT, 66]
    unsigned* arrivals,                      // [chunks, H]
    float* __restrict__ Out,
    CrossAttnParams p)
{
    const int window = p.is_prefill ? 0 : (int)blockIdx.z, rows = p.is_prefill ? CAP : p.beams;
    const int split = (int)blockIdx.x, h = (int)blockIdx.y, b0 = (int)blockIdx.z * rows, upto = min(min(CAP, rows), p.M - b0);
    st += window;
    xK += (size_t)window * p.window_values;
    xV += (size_t)window * p.window_values;
    const int chunk = (p.enc_len + XATTN_SPLIT - 1) / XATTN_SPLIT, begin = split * chunk;
    const int done = st->done, active = st->active_beams;
    const size_t head = blockIdx.z * p.H + h, base = ((size_t)h * p.enc_len + begin) * 64;
    const auto live = [&] { return p.is_prefill ? upto : done ? 0 : min(upto, active); };
    const auto store = [&](int b, int d, float y) { Out[(size_t)(b0 + b) * p.D + h * 64 + d] = y; };
    const float* q = Q + (size_t)b0 * p.D + h * 64;
    const int keys = min(chunk, p.enc_len - begin);
    partials += head * CAP * XATTN_SPLIT * 66;
    arrivals += head;
    if (THREADS == 128) cross_attend<CAP>(q, p.D, xK + base, xV + base, keys, split, XATTN_SPLIT, partials, arrivals, upto, live, p.scale, store);
    else tf_attend<CAP, 64>(q, p.D, xK + base, xV + base, [](int t) { return (size_t)t * 64; }, keys, split, XATTN_SPLIT, partials, arrivals, upto, live, p.scale, store);
}

#define DEF_CROSS_ATTN_OF(THREADS, BLOCKS, CAP) \
extern "C" __global__ void __launch_bounds__(THREADS, BLOCKS) tf_dec_cross_attn_f16_##THREADS##_b##CAP( \
    const DecState* st, const float* Q, const __half* xK, const __half* xV, float* pt, unsigned* arrivals, float* Out, CrossAttnParams p) { \
    tf_dec_cross_attn<CAP, THREADS>(st, Q, xK, xV, pt, arrivals, Out, p); \
}
#define DEF_CROSS_ATTN(CAP) DEF_CROSS_ATTN_OF(128, 5, CAP) DEF_CROSS_ATTN_OF(256, 2, CAP)
DEF_CROSS_ATTN(1) DEF_CROSS_ATTN(5) DEF_CROSS_ATTN(8)

template <int CAP>
__device__ __forceinline__ void tf_dec_cross_attn_split_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,
    const void* __restrict__ xK,
    const __half* __restrict__ xK_s,
    const void* __restrict__ xV,
    const __half* __restrict__ xV_s,
    float* __restrict__ partials,
    CrossAttnParams p)
{
    if (!p.is_prefill && st->done) return;
    int split = (int)blockIdx.x, h = (int)blockIdx.y, b0 = (int)blockIdx.z * CAP;
    int M = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, M - b0);
    if (h >= p.H || B <= 0) return;

    int tid = (int)threadIdx.x; // 256 threads = 8 warps
    int sgid = tid >> 5;
    int lane = tid & 31;
    int enc_len = p.enc_len;
    int chunk = (enc_len + XATTN_SPLIT - 1) / XATTN_SPLIT;
    int t_start = split * chunk;
    int t_end   = min(t_start + chunk, enc_len);

    float q0[CAP], q1[CAP], m_sg[CAP], l_sg[CAP], o0[CAP], o1[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            const float2* qb2 = reinterpret_cast<const float2*>(Q + (size_t)(b0 + b) * p.D + h * 64);
            float2 qv = qb2[lane];
            q0[b] = qv.x; q1[b] = qv.y;
        } else { q0[b] = 0.0f; q1[b] = 0.0f; }
        m_sg[b] = -INFINITY; l_sg[b] = 0.0f; o0[b] = 0.0f; o1[b] = 0.0f;
    }

    size_t h_base = (size_t)h * enc_len;
    const uint16_t* xKh16 = reinterpret_cast<const uint16_t*>(xK) + h_base * 32;
    const __half* xKsh    = xK_s + h_base * 2;
    const uint16_t* xVh16 = reinterpret_cast<const uint16_t*>(xV) + h_base * 32;
    const __half* xVsh    = xV_s + h_base * 2;
    int g = lane >> 4;
    for (int t = t_start + sgid; t < t_end; t += 8) {
        size_t off = (size_t)t * 32 + lane;
        float ks = __half2float(__ldg(xKsh + (size_t)t * 2 + g));
        float vs = __half2float(__ldg(xVsh + (size_t)t * 2 + g));
        uint16_t kp = __ldg(xKh16 + off);
        uint16_t vp = __ldg(xVh16 + off);
        float k0 = (float)(int8_t)(kp & 0xFFu) * ks, k1 = (float)(int8_t)(kp >> 8) * ks;
        float v0 = (float)(int8_t)(vp & 0xFFu) * vs, v1 = (float)(int8_t)(vp >> 8) * vs;
        #pragma unroll
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                float score = warp_sum(fmaf(q0[b], k0, q1[b] * k1)) * p.scale;
                float m_new = fmaxf(m_sg[b], score);
                float alpha = (m_sg[b] == -INFINITY) ? 0.0f : __expf(clampf(m_sg[b] - m_new, -80.0f, 0.0f));
                float w     = __expf(clampf(score - m_new, -80.0f, 0.0f));
                l_sg[b] = fmaf(l_sg[b], alpha, w);
                m_sg[b] = m_new;
                o0[b]   = fmaf(o0[b], alpha, w * v0);
                o1[b]   = fmaf(o1[b], alpha, w * v1);
            }
        }
    }

    __shared__ float s_m[8], s_l[8], s_o[8 * 64];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b >= B) break;
        if (lane == 0) { s_m[sgid] = m_sg[b]; s_l[sgid] = l_sg[b]; }
        s_o[sgid * 64 + lane * 2 + 0] = o0[b];
        s_o[sgid * 64 + lane * 2 + 1] = o1[b];
        __syncthreads();
        if (sgid == 0) {
            float mg = -INFINITY;
            #pragma unroll
            for (int s = 0; s < 8; ++s) mg = fmaxf(mg, s_m[s]);
            float lg = 0.0f, og0 = 0.0f, og1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                if (s_l[s] > 0.0f) {
                    float w = __expf(clampf(s_m[s] - mg, -80.0f, 0.0f));
                    lg  = fmaf(s_l[s], w, lg);
                    og0 = fmaf(s_o[s * 64 + lane * 2 + 0], w, og0);
                    og1 = fmaf(s_o[s * 64 + lane * 2 + 1], w, og1);
                }
            }
            size_t po = (((size_t)(b0 + b) * p.H + h) * XATTN_SPLIT + split) * 66;
            partials[po + lane * 2 + 0] = og0;
            partials[po + lane * 2 + 1] = og1;
            if (lane == 0) { partials[po + 64] = mg; partials[po + 65] = lg; }
        }
        __syncthreads();
    }
}

extern "C" __global__ void tf_dec_cross_attn_split_b1(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, CrossAttnParams p) { tf_dec_cross_attn_split_impl<1>(st,Q,xK,xKs,xV,xVs,pt,p); }
extern "C" __global__ void tf_dec_cross_attn_split_b5(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, CrossAttnParams p) { tf_dec_cross_attn_split_impl<5>(st,Q,xK,xKs,xV,xVs,pt,p); }
extern "C" __global__ void tf_dec_cross_attn_split_b8(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, CrossAttnParams p) { tf_dec_cross_attn_split_impl<8>(st,Q,xK,xKs,xV,xVs,pt,p); }

extern "C" __global__ void tf_dec_cross_attn_reduce(
    const DecState* __restrict__ st,
    const float* __restrict__ partials,
    float* __restrict__ Out,
    CrossAttnParams p)
{
    if (!p.is_prefill && st->done) return;
    int h = (int)blockIdx.x, b = (int)blockIdx.y, d = (int)threadIdx.x;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M || d >= p.Dh) return;

    size_t base = ((size_t)b * p.H + h) * XATTN_SPLIT * 66;
    float mg = -INFINITY;
    #pragma unroll
    for (int s = 0; s < XATTN_SPLIT; ++s) {
        if (partials[base + s * 66 + 65] > 0.0f) mg = fmaxf(mg, partials[base + s * 66 + 64]);
    }
    float lg = 0.0f, og = 0.0f;
    #pragma unroll
    for (int s = 0; s < XATTN_SPLIT; ++s) {
        float ls = partials[base + s * 66 + 65];
        if (ls > 0.0f) {
            float w = __expf(clampf(partials[base + s * 66 + 64] - mg, -80.0f, 0.0f));
            lg = fmaf(ls, w, lg);
            og = fmaf(partials[base + s * 66 + d], w, og);
        }
    }
    Out[(size_t)b * p.D + h * p.Dh + d] = (lg > 0.0f) ? (og / lg) : 0.0f;
}

// =========================================================================
// 6. WHISPER SOT NO-SPEECH PROBABILITY HELPER
// =========================================================================
struct SotProbParams { int vocab, no_speech_id; };

extern "C" __global__ void tf_wh_sot_no_speech_prob(
    const float* __restrict__ sot_logits,
    float* __restrict__ out_prob,
    SotProbParams p)
{
    int tid = (int)threadIdx.x; // 256 threads
    float mx = -INFINITY;
    for (int v = tid; v < p.vocab; v += 256) mx = fmaxf(mx, sot_logits[v]);
    __shared__ float s_mx[8], s_sum[8];
    mx = warp_max(mx);
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -INFINITY;
        for (int j = 0; j < 8; ++j) g = fmaxf(g, s_mx[j]);
        s_mx[0] = g;
    }
    __syncthreads();
    float gmax = s_mx[0];

    float sum = 0.0f;
    for (int v = tid; v < p.vocab; v += 256) sum += __expf(clampf(sot_logits[v] - gmax, -80.0f, 0.0f));
    sum = warp_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < 8; ++j) ts += s_sum[j];
        float ns_val = sot_logits[p.no_speech_id];
        out_prob[0] = (ts > 0.0f) ? (__expf(clampf(ns_val - gmax, -80.0f, 0.0f)) / ts) : 0.0f;
    }
}

// =========================================================================
// 7. WHISPER LOGIT SUPPRESSION + TIMESTAMP RULES + THE BEST CANDIDATES
//    Grid: (rows of the step, 1, 1), Block: (512, 1, 1)
// =========================================================================
struct FilterParams { int vocab, beams; };

// use(v, row[v]) for the tokens v of this thread, in order.
template <class Use>
__device__ __forceinline__ void each_logit(const float* row, int vocab, Use use) {
    for (int first = (int)threadIdx.x; first < vocab; first += 512 * LOGITS_AHEAD) {
        float ahead[LOGITS_AHEAD];
        #pragma unroll
        for (int i = 0; i < LOGITS_AHEAD; ++i) if (first + 512 * i < vocab) ahead[i] = row[first + 512 * i];
        #pragma unroll
        for (int i = 0; i < LOGITS_AHEAD; ++i) if (first + 512 * i < vocab) use(first + 512 * i, ahead[i]);
    }
}

extern "C" __global__ void tf_wh_logits_filter_topk(
    const DecState* __restrict__ st,
    float* __restrict__ logits,          // [active_beams, vocab]
    const uint8_t* __restrict__ sup_mask,// [vocab]
    float* __restrict__ cand_lp,         // [MAX_BEAMS * 16]
    int* __restrict__ cand_tok,          // [MAX_BEAMS * 16]
    FilterParams p)
{
    const int at = (int)blockIdx.x; // the row among all windows
    int b = at;
    if (!dec_row(st, b, p.beams)) return;

    int tid  = (int)threadIdx.x; // 0..511 (16 warps)
    int sgid = tid >> 5;
    int lane = tid & 31;

    int vocab    = p.vocab;
    int step     = st->step;
    int ping     = st->ping;
    int ts_begin = st->ts_begin_id;
    int eot_id   = st->eot_id;
    int no_ts_id = st->no_ts_id;
    int blank_id = st->blank_tok_id;
    bool use_ts  = (st->use_ts_rules != 0);
    bool sup_blk = (st->suppress_blank != 0);
    int max_init = st->max_init_ts;

    bool last_was_ts = false;
    bool penult_was_ts = true;
    int last_ts = -1;
    if (use_ts && step >= 1) {
        int lt = st->out_tokens[ping][b][step - 1];
        last_was_ts = (lt >= ts_begin);
        if (step >= 2) penult_was_ts = (st->out_tokens[ping][b][step - 2] >= ts_begin);
        for (int i = step - 1; i >= 0; --i) {
            int tk = st->out_tokens[ping][b][i];
            if (tk >= ts_begin) { last_ts = tk; break; }
        }
    }
    int ts_min_allowed = -1;
    if (last_ts >= 0) ts_min_allowed = (last_was_ts && !penult_was_ts) ? last_ts : (last_ts + 1);

    float* row = logits + (size_t)at * vocab;

    // Pass 1: Apply masks + find global max
    float local_max = -INFINITY;
    for (int first = tid; first < vocab; first += 512 * LOGITS_AHEAD) {
        float ahead[LOGITS_AHEAD];
        uint8_t masked[LOGITS_AHEAD];
        #pragma unroll
        for (int i = 0; i < LOGITS_AHEAD; ++i)
            if (first + 512 * i < vocab) { ahead[i] = row[first + 512 * i]; masked[i] = sup_mask[first + 512 * i]; }
        #pragma unroll
        for (int i = 0; i < LOGITS_AHEAD; ++i) {
            const int v = first + 512 * i;
            if (v >= vocab) break;
            float val = ahead[i];
            if (masked[i] != 0) val = -INFINITY;
            if (step == 0 && sup_blk && (v == blank_id || v == eot_id)) val = -INFINITY;
            if (use_ts) {
                if (v == no_ts_id) val = -INFINITY;
                if (step == 0) {
                    if (v < ts_begin) val = -INFINITY;
                    if (max_init >= 0 && v > ts_begin + max_init) val = -INFINITY;
                }
                if (last_was_ts) {
                    if (penult_was_ts && v >= ts_begin) val = -INFINITY;
                    if (!penult_was_ts && v < eot_id) val = -INFINITY;
                }
                if (ts_min_allowed >= 0 && v >= ts_begin && v < ts_min_allowed) val = -INFINITY;
            }
            if (val != ahead[i]) row[v] = val;
            local_max = fmaxf(local_max, val);
        }
    }

    __shared__ float s_max1[16];
    __shared__ float s_sum_all[16];
    __shared__ float s_sum_ts[16];
    __shared__ float s_max_txt[16];
    __shared__ float s_max_ts[16];

    local_max = warp_max(local_max);
    if (lane == 0) s_max1[sgid] = local_max;
    __syncthreads();
    if (tid == 0) {
        float g = -INFINITY;
        for (int j = 0; j < 16; ++j) g = fmaxf(g, s_max1[j]);
        s_max1[0] = g;
    }
    __syncthreads();
    float gmax = s_max1[0];

    // Pass 2: sum_all, sum_ts, the best text and the best timestamp of each warp
    float sa = 0.0f, sts = 0.0f, mtxt = -INFINITY, mts = -INFINITY;
    each_logit(row, vocab, [&](int v, float val) {
        if (!(val > -1e30f)) return;
        const float ev = __expf(clampf(val - gmax, -80.0f, 0.0f));
        sa += ev;
        if (v >= ts_begin) { sts += ev; mts = fmaxf(mts, val); }
        else mtxt = fmaxf(mtxt, val);
    });
    sa   = warp_sum(sa);
    sts  = warp_sum(sts);
    mtxt = warp_max(mtxt);
    mts  = warp_max(mts);
    if (lane == 0) { s_sum_all[sgid] = sa; s_sum_ts[sgid] = sts; s_max_txt[sgid] = mtxt; s_max_ts[sgid] = mts; }
    __syncthreads();

    __shared__ float s_logZ;
    __shared__ int   s_force_ts;
    if (tid == 0) {
        float t_all = 0.0f, t_ts = 0.0f, t_mtxt = -INFINITY;
        for (int j = 0; j < 16; ++j) {
            t_all += s_sum_all[j];
            t_ts  += s_sum_ts[j];
            t_mtxt = fmaxf(t_mtxt, s_max_txt[j]);
        }
        bool fts = use_ts && (t_ts > 0.0f) && ((logf(t_ts) + gmax) > t_mtxt);
        s_force_ts = fts ? 1 : 0;
        float denom = fts ? t_ts : t_all;
        s_logZ = (denom > 0.0f) ? (logf(denom) + gmax) : gmax;
    }
    __syncthreads();
    bool force_ts = (s_force_ts != 0);
    float logZ = s_logZ;

    // Pass 3: the K_top best tokens, the smaller one first among equals. K_top warps have a token that reaches the K_top-th
    // of the 16 best ones, so no other token than those that reach it can be among them. They are few.
    const int K_top = st->beam_size == 1 ? 1 : min(16, 2 * st->beam_size);
    __shared__ float s_least, s_lp[512];
    __shared__ int   s_tok[512], s_found;
    if (tid < 16) {
        const auto best = [&](int j) { return force_ts ? s_max_ts[j] : fmaxf(s_max_txt[j], s_max_ts[j]); };
        const float own = best(tid);
        int before = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) before += best(j) > own || (best(j) == own && j < tid);
        if (before == K_top - 1) s_least = own;
    }
    if (tid == 0) s_found = 0;
    __syncthreads();
    const float least = s_least - logZ;
    each_logit(row, vocab, [&](int v, float val) {
        if ((force_ts && v < ts_begin) || !(val > -1e30f) || !(val - logZ >= least)) return;
        const int slot = atomicAdd(&s_found, 1);
        if (slot < 512) { s_lp[slot] = val - logZ; s_tok[slot] = v; }
    });
    __syncthreads();
    const int found = s_found;
    if (found <= 512) {
        int rank = tid; // past the last one: a place without a token
        float lp = -INFINITY;
        int tok = -1;
        if (tid < found) {
            lp = s_lp[tid];
            tok = s_tok[tid];
            rank = 0;
            for (int j = 0; j < found; ++j) rank += s_lp[j] > lp || (s_lp[j] == lp && s_tok[j] < tok);
        }
        if (rank < K_top) { cand_lp[at * 16 + rank] = lp; cand_tok[at * 16 + rank] = tok; }
        return;
    }

    __shared__ float s_kv_a[16], s_kv_b[16];
    __shared__ int   s_ki_a[16], s_ki_b[16];
    // Hundreds of equal logits: one token after the other
    for (int k = 0; k < K_top; ++k) {
        float bv = -INFINITY; int bi = -1;
        for (int v = tid; v < vocab; v += 512) {
            float val = row[v];
            if (force_ts && v < ts_begin) continue;
            if (val <= -1e30f) continue;
            float lp = val - logZ;
            if (lp > bv || (lp == bv && (bi < 0 || v < bi))) { bv = lp; bi = v; }
        }
        float sg_max = warp_max(bv);
        int match_id = (bv == sg_max && bi >= 0) ? bi : 0x7fffffff;
        int sg_win = warp_min_i(match_id);
        bool even = ((k & 1) == 0);
        if (lane == 0) {
            if (even) { s_kv_a[sgid] = sg_max; s_ki_a[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
            else      { s_kv_b[sgid] = sg_max; s_ki_b[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
        }
        __syncthreads();
        if (tid == 0) {
            float gbv = -INFINITY; int gbi = -1;
            for (int j = 0; j < 16; ++j) {
                float cv = even ? s_kv_a[j] : s_kv_b[j];
                int   ci = even ? s_ki_a[j] : s_ki_b[j];
                if (ci >= 0 && (cv > gbv || (cv == gbv && (gbi < 0 || ci < gbi)))) { gbv = cv; gbi = ci; }
            }
            cand_lp[at * 16 + k]  = gbv;
            cand_tok[at * 16 + k] = gbi;
            if (gbi >= 0) row[gbi] = -INFINITY;
        }
        __syncthreads();
    }
}

// =========================================================================
// 8. ZERO-SYNC GREEDY & BEAM STATE COMMIT (1 Block of 128 threads!)
//    All sort buffers live in __shared__ -> ZERO local memory spills!
// =========================================================================
#define WH_FN __device__ __forceinline__
#define WH_STATE
#define WH_CAND
#define WH_NEXT
// [beam rule] The same lines are in tf_transformer_dec.metal and tf_whisper_dec_cuda.cuh; a test compares them.
// One walk for both searches: from the best score down, ties in the order in which the candidates were made, until
// beam_size continuations are found. An end of text finishes if it is among the first eot_ranks candidates: the
// first beam_size for CTranslate2, all for openai-whisper. A used candidate gets the token -1.
WH_FN int wh_select(WH_STATE DecState* st, WH_CAND float* score, WH_CAND int* parent, WH_CAND int* token,
                    int count, WH_NEXT int* next_parent, WH_NEXT int* next_tok, WH_NEXT float* next_score)
{
    int kept = 0;
    for (int rank = 0; kept < st->beam_size; ++rank) {
        int best = -1;
        for (int j = 0; j < count; ++j)
            if (token[j] >= 0 && (best < 0 || score[j] > score[best])) best = j;
        if (best < 0) break;
        const int tok = token[best], from = parent[best], nf = st->n_finished;
        token[best] = -1;
        if (tok != st->eot_id) {
            next_parent[kept] = from;
            next_tok[kept] = tok;
            next_score[kept] = score[best];
            ++kept;
        } else if (rank < st->eot_ranks && nf < MAX_FIN_HYP) {
            st->fin_cum_lp[nf] = score[best];
            st->fin_len[nf] = st->step;
            for (int i = 0; i < st->step; ++i) st->fin_tokens[nf][i] = st->out_tokens[st->ping][from][i];
            st->n_finished = nf + 1;
        }
    }
    return kept;
}
// [end of beam rule]

extern "C" __global__ void tf_wh_beam_commit(
    DecState* __restrict__ st,
    const float* __restrict__ cand_lp,
    const int* __restrict__ cand_tok)
{
    st += blockIdx.x; // a block for each window
    if (st->done) return;
    cand_lp += (size_t)blockIdx.x * st->beam_size * 16;
    cand_tok += (size_t)blockIdx.x * st->beam_size * 16;
    int tid = (int)threadIdx.x;

    int beam_size = st->beam_size;
    int active    = st->active_beams;
    int step      = st->step;
    int pos       = st->pos;
    int ping      = st->ping;
    int eot_id    = st->eot_id;
    float lp_exp  = st->length_penalty;

    if (beam_size == 1) {
        if (tid == 0) {
            int tok  = cand_tok[0];
            float lp = cand_lp[0];
            st->beam_score[0] += lp;
            if (tok == eot_id || tok < 0) {
                st->fin_len[0]    = step;
                st->fin_cum_lp[0] = st->beam_score[0];
                float denom = (step > 0 && lp_exp != 0.0f) ? powf((float)step, lp_exp) : 1.0f;
                st->fin_score[0]  = st->beam_score[0] / denom;
                for (int i = 0; i < step; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                st->n_finished   = 1;
                st->best_fin_idx = 0;
                st->done         = 1;
            } else {
                st->out_tokens[ping][0][step] = tok;
                st->cur_tok[0] = tok;
                if (step > 0) st->kv_map[ping][0][pos] = 0;
                st->step = step + 1;
                st->pos  = pos + 1;
                if (st->step >= st->max_steps || st->pos >= MAX_DEC_CTX) {
                    int fl = st->step;
                    st->fin_len[0]    = fl;
                    st->fin_cum_lp[0] = st->beam_score[0];
                    float denom = (fl > 0 && lp_exp != 0.0f) ? powf((float)fl, lp_exp) : 1.0f;
                    st->fin_score[0]  = st->beam_score[0] / denom;
                    for (int i = 0; i < fl; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                    st->n_finished   = 1;
                    st->best_fin_idx = 0;
                    st->done         = 1;
                }
            }
        }
        return;
    }

    __shared__ float c_sc[128];
    __shared__ int   c_pa[128];
    __shared__ int   c_tk[128];
    __shared__ int   s_next_parent[MAX_BEAMS];
    __shared__ int   s_next_tok[MAX_BEAMS];
    __shared__ float s_next_score[MAX_BEAMS];
    __shared__ int   s_new_active;
    __shared__ int   s_should_stop;

    const int K_top = min(16, 2 * beam_size), nc = active * K_top;
    if (tid < nc) { // all at once: one read after the other took most of the kernel's time
        const int b = tid / K_top, k = tid % K_top;
        c_tk[tid] = cand_tok[b * 16 + k];
        c_sc[tid] = st->beam_score[b] + cand_lp[b * 16 + k];
        c_pa[tid] = b;
    }
    __syncthreads();
    if (tid == 0) {
        int na = wh_select(st, c_sc, c_pa, c_tk, nc, s_next_parent, s_next_tok, s_next_score);
        s_new_active = na;
        bool stop = (st->n_finished >= st->target_finished) || (step + 1 >= st->max_steps) ||
                    (pos + 1 >= MAX_DEC_CTX) || (na == 0);
        s_should_stop = stop ? 1 : 0;
    }
    __syncthreads();

    int na = s_new_active;
    int next_ping = 1 - ping;

    for (int bn = 0; bn < na; ++bn) {
        int pa = s_next_parent[bn];
        for (int i = tid; i < step; i += 128) st->out_tokens[next_ping][bn][i] = st->out_tokens[ping][pa][i];
        for (int t = tid; t < pos; t += 128)  st->kv_map[next_ping][bn][t]     = st->kv_map[ping][pa][t];
        if (tid == 0) {
            st->out_tokens[next_ping][bn][step] = s_next_tok[bn];
            st->kv_map[next_ping][bn][pos]      = (step == 0) ? (int8_t)0 : (int8_t)pa;
            st->cur_tok[bn]    = s_next_tok[bn];
            st->beam_score[bn] = s_next_score[bn];
            st->seq_len[bn]    = step + 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        st->ping         = next_ping;
        st->active_beams = na;
        st->step         = step + 1;
        st->pos          = pos + 1;
        if (s_should_stop != 0) st->done = 1; // the host ranks: tf_whisper_rank.h
    }
}
