// SPDX-License-Identifier: MIT
// tinyfused Zero-Sync Bare-CUDA Autoregressive Transformer Decoder Kernels (tf_transformer_dec_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN!).
//
// Features:
//   - MAX_DEC_CTX = 1024, CAP = 1 / 3 / 5 / 8
//   - Fused tok_emb + pos_emb + layernorm_embedding (BART Post-LN)
//   - Fast register-resident vectorized float4 LayerNorm (single-read, 64 threads for D=768)
//   - Warp-parallel vectorized FP16 (128-bit uint4) & Q8_g32 (64-bit uint2 + PRMT/HSUB2 half2
//     zero-I2F bit-exact dequant -> FP32 accum) GEMV reading weights ONCE across active beams!
//     * 1 row/warp (4 rows/blk) for decoder layer GEMVs -> saturates all 82 SMs on RTX 3090
//     * 2 rows/warp (8 rows/blk) for lm_head (51289x768) -> max GDDR6X bandwidth & X reuse
//   - Vectorized __half2 8-warp Self-Attention & Split-K=8 Cross-Attention with hardware __expf
//   - Single-pass fused float4 online log_softmax + exact HF NoRepeatNGram + zero-spill Top-6
//   - Exact HF BeamSearchScorer (`early_stopping=True`) commit -> 100% CUDA-Graph capturable!

#include "tf_cuda_common.cuh"

#define MAX_BEAMS   8
#define MAX_DEC_CTX 1024
#define MAX_FIN_HYP 16
#define XATTN_SPLIT 8

__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ int warp_min_i(int v) { return tf_warp_min_i(v); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return tf_clampf(x, lo, hi); }
__device__ __forceinline__ float dec_gelu_exact(float x) { return tf_geluf(x); }
__device__ __forceinline__ float dec_gelu_tanh(float x) { return tf_gelu_tanhf(x); }
__device__ __forceinline__ float dec_silu(float x) { return tf_siluf(x); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }
__device__ __forceinline__ float dot4(float4 a, float4 b) { return tf_dot4(a, b); }

// Bit-exact zero-I2F int8x4 -> float4 via vectorized __half2 PRMT + HSUB2 (full-rate on SM 8.6!).
// Shifts signed int8 [-128..127] by ^0x80 -> uint8 [0..255], packs into FP16 exponent 2^10 (0x6400),
// subtracts 1152.0h (0x6480) = 1024+128 -> exact signed integer in [-128..127] without XU/I2F!
__device__ __forceinline__ float4 q8x4_to_float4(uint32_t packed) {
    uint32_t ux = packed ^ 0x80808080u;
    uint32_t h01_u = __byte_perm(ux, 0x00006464u, 0x4140u);
    uint32_t h23_u = __byte_perm(ux, 0x00006464u, 0x4342u);
    const uint32_t bias_u = 0x64806480u; // __half2(1152.0h, 1152.0h)
    const __half2 bias_h = *reinterpret_cast<const __half2*>(&bias_u);
    __half2 h01 = __hsub2(*reinterpret_cast<const __half2*>(&h01_u), bias_h);
    __half2 h23 = __hsub2(*reinterpret_cast<const __half2*>(&h23_u), bias_h);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
    return make_float4(f01.x, f01.y, f23.x, f23.y);
}

// Must match C++ DecState byte-for-byte!
struct DecState {
    int pos;
    int step;
    int max_steps;
    int prompt_len;
    int beam_size;
    int active_beams;
    int done;
    int n_finished;
    // tf_fl_beam_commit: finished texts that end the search (early_stopping=True), 0 for
    // early_stopping=False, -1 for "never".
    int target_finished;
    float length_penalty;
    int eos_id;
    int no_repeat_ngram;
    // >= 0: the first new token (HF forced_bos_token_id), else -1. A host may put it at the end of
    // dec_prompt itself. Then nothing is forced, and the length penalty still counts it as new.
    int forced_bos_id;
    int ping;
    int best_fin_idx;
    int enc_len;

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

// =========================================================================
// 1. FUSED TOKEN + POSITIONAL EMBEDDING + LAYERNORM_EMBEDDING
// =========================================================================
struct DecEmbedLnParams {
    int D, M, pos_offset, is_prefill, do_ln;
    float eps;
};

extern "C" __global__ void tf_dec_embed_ln(
    const DecState* __restrict__ st,
    const int* __restrict__ prompt_toks,
    const __half* __restrict__ tok_emb,
    const float* __restrict__ pos_emb,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ h_res,
    DecEmbedLnParams p)
{
    if (!p.is_prefill && st->done) return;
    int b = (int)blockIdx.x;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (b >= M) return;

    int tid = (int)threadIdx.x;
    int D = p.D;
    int D4 = D >> 2;
    int tok = p.is_prefill ? prompt_toks[b] : st->cur_tok[b];
    int pos = p.is_prefill ? (p.pos_offset + b) : st->pos;

    const uint2*  te4 = reinterpret_cast<const uint2*>(tok_emb + (size_t)tok * D);
    const float4* pe4 = reinterpret_cast<const float4*>(pos_emb + (size_t)pos * D);
    float4*       hr4 = reinterpret_cast<float4*>(h_res + (size_t)b * D);
    const float4* lw4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4 = reinterpret_cast<const float4*>(ln_b);

    auto load_emb4 = [&](int i) -> float4 {
        float4 tv = half4_u2_to_float4(te4[i]);
        float4 pv = pe4[i];
        return make_float4(tv.x + pv.x, tv.y + pv.y, tv.z + pv.z, tv.w + pv.w);
    };

    // Zero-stack vectorized float4 registers (0 B local frame; covers D <= 1024 in 1 pass!)
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f, sum2 = 0.0f;
    if (tid < D4) {
        v0 = load_emb4(tid);
        sum  += v0.x + v0.y + v0.z + v0.w;
        sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
    }
    if (tid + 128 < D4) {
        v1 = load_emb4(tid + 128);
        sum  += v1.x + v1.y + v1.z + v1.w;
        sum2 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    }
    for (int i = tid + 256; i < D4; i += 128) {
        float4 v = load_emb4(i);
        hr4[i] = v;
        sum  += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (p.do_ln == 0) {
        if (tid < D4) hr4[tid] = v0;
        if (tid + 128 < D4) hr4[tid + 128] = v1;
        return;
    }
    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    auto store_ln4 = [&](int i, float4 v) {
        float4 w = lw4[i], bv = lb4[i];
        hr4[i] = make_float4(
            fmaf((v.x - mean) * inv, w.x, bv.x),
            fmaf((v.y - mean) * inv, w.y, bv.y),
            fmaf((v.z - mean) * inv, w.z, bv.z),
            fmaf((v.w - mean) * inv, w.w, bv.w));
    };
    if (tid < D4) store_ln4(tid, v0);
    if (tid + 128 < D4) store_ln4(tid + 128, v1);
    for (int i = tid + 256; i < D4; i += 128) store_ln4(i, hr4[i]);
}

// =========================================================================
// 2. FAST REGISTER-RESIDENT VECTORIZED DECODER LAYERNORM (Safe In-Place)
//    For D=768 & blockDim.x=64: each thread holds 3 float4s in registers ->
//    SINGLE global read + 2-warp reduction + vectorized float4 write!
// =========================================================================
struct DecNormParams { int D, M, norm_type, is_prefill; float eps; };

extern "C" __global__ void tf_dec_norm(
    const DecState* __restrict__ st,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b_vec,
    float* __restrict__ y,
    DecNormParams p)
{
    if (!p.is_prefill && st->done) return;
    int row = (int)blockIdx.x;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (row >= M) return;

    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* xr = x + (size_t)row * p.D;
    float* yr = y + (size_t)row * p.D;

    if (p.D == 768 && tpg == 64 && p.norm_type == 0) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const float4* w4  = reinterpret_cast<const float4*>(w);
        const float4* b4  = reinterpret_cast<const float4*>(b_vec);
        float4* yr4       = reinterpret_cast<float4*>(yr);

        float4 v0 = xr4[tid];
        float4 v1 = xr4[tid + 64];
        float4 v2 = xr4[tid + 128];

        float sum  = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w) + (v2.x + v2.y + v2.z + v2.w);
        float sum2 = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
                   + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w)
                   + (v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w);

        __shared__ float s_sum[2], s_sum2[2], s_mean, s_inv;
        sum = warp_sum(sum); sum2 = warp_sum(sum2);
        if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
        __syncthreads();
        if (tid == 0) {
            float ts = s_sum[0] + s_sum[1];
            float ts2 = s_sum2[0] + s_sum2[1];
            float mean = ts * (1.0f / 768.0f);
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 * (1.0f / 768.0f) - mean * mean, 0.0f) + p.eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        #define NORM_F4(v, idx) do { \
            float4 ww = w4[idx], bb = b4[idx]; \
            yr4[idx] = make_float4( \
                fmaf((v.x - mean) * inv, ww.x, bb.x), \
                fmaf((v.y - mean) * inv, ww.y, bb.y), \
                fmaf((v.z - mean) * inv, ww.z, bb.z), \
                fmaf((v.w - mean) * inv, ww.w, bb.w)); \
        } while (0)
        NORM_F4(v0, tid);
        NORM_F4(v1, tid + 64);
        NORM_F4(v2, tid + 128);
        #undef NORM_F4
        return;
    }

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = tid; i < p.D; i += tpg) { float v = xr[i]; sum += v; sum2 += v * v; }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        if (p.norm_type == 0) {
            float mean = ts / (float)p.D;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
        } else {
            s_mean = 0.0f;
            s_inv = rsqrtf(ts2 / (float)p.D + p.eps);
        }
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    if (p.norm_type == 0) {
        for (int i = tid; i < p.D; i += tpg) yr[i] = (xr[i] - mean) * inv * w[i] + b_vec[i];
    } else {
        for (int i = tid; i < p.D; i += tpg) yr[i] = xr[i] * inv * w[i];
    }
}

// =========================================================================
// 3. HIGH-OCCUPANCY VECTORIZED MULTI-BEAM GEMV (Q8_g32 & FP16)
//    - Layer GEMVs: 1 row/warp (4 rows/block) -> 192..768 blocks on 82 SMs!
//      * Q8_g32: 64-bit uint2 (8 int8/lane = 256 elems/iter) + zero-I2F
//        PRMT+HSUB2 half2 dequant + 1 FP32 scale mul per 8 elems!
//      * FP16:   128-bit uint4 (8 half/lane = 256 elems/iter) -> max BW!
//    - LM-Head GEMV (N=51289, K=768, no bias, epi=0): 2 rows/warp (8/blk)
//      reuses X in registers across 2 rows with zero epilogue branch overhead!
// =========================================================================
struct DecGemvParams { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off; };

__device__ __forceinline__ void dec_gemv_store_epi(
    int epi, int n, int b, int pos, float val,
    const DecGemvParams& p,
    float* Y, __half* self_K, __half* self_V)
{
    if (epi == 0) {
        Y[(size_t)b * p.N + n] = val;
    } else if (epi == 1) {
        Y[(size_t)b * p.N + n] += val;
    } else if (epi == 2) {
        Y[(size_t)b * p.N + n] = dec_gelu_exact(val);
    } else if (epi == 3) {
        Y[(size_t)b * p.N + n] = dec_gelu_tanh(val);
    } else if (epi == 4) {
        Y[(size_t)b * p.N + n] = dec_silu(val);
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

// Layer Q8_g32 GEMV: 1 row per warp (4 rows per 128-thread block)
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

    if ((K & 255) == 0) {
        // Fast branchless 256-elem/iter path: 1x uint2 (8 int8) + 1x scale per lane!
        int k_end = K;
        int lane8 = lane << 3;
        for (int base = 0; base < k_end; base += 256) {
            int gk = base + lane8;
            float sc = __half2float(s_row[gk >> 5]);
            uint2 w8 = tf_ld_cs_u2(w_row + gk);
            float4 wf0 = q8x4_to_float4(w8.x);
            float4 wf1 = q8x4_to_float4(w8.y);
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    float4 xv0 = *reinterpret_cast<const float4*>(xb);
                    float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
                    acc[b] = fmaf(sc, dot4(wf0, xv0) + dot4(wf1, xv1), acc[b]);
                }
            }
        }
    } else {
        int nChunks = (K + 127) >> 7;
        for (int ch = 0; ch < nChunks; ++ch) {
            int gk = (ch << 7) + (lane << 2);
            if (gk < K) {
                float sc = __half2float(s_row[gk >> 5]);
                float4 wf = q8x4_to_float4(*reinterpret_cast<const uint32_t*>(w_row + gk));
                #pragma unroll
                for (int b = 0; b < CAP; ++b) {
                    if (b < B) {
                        float4 xv = *reinterpret_cast<const float4*>(X + (size_t)(p.b_off + b) * K + gk);
                        acc[b] = fmaf(sc, dot4(wf, xv), acc[b]);
                    }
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

// Specialized LM-Head Q8_g32 GEMV: 2 rows/warp (8 rows/block), no bias, epi=0, X reused in regs!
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

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        int g = gk >> 5;
        float sc0 = __half2float(s0[g]);
        uint2 u0 = tf_ld_cs_u2(w0 + gk);
        float4 w0a = q8x4_to_float4(u0.x);
        float4 w0b = q8x4_to_float4(u0.y);

        float sc1 = has1 ? __half2float(s1[g]) : 0.0f;
        uint2 u1 = has1 ? tf_ld_cs_u2(w1 + gk) : make_uint2(0u, 0u);
        float4 w1a = has1 ? q8x4_to_float4(u1.x) : make_float4(0,0,0,0);
        float4 w1b = has1 ? q8x4_to_float4(u1.y) : make_float4(0,0,0,0);

        #pragma unroll
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                float4 xv0 = *reinterpret_cast<const float4*>(xb);
                float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
                a0[b] = fmaf(sc0, dot4(w0a, xv0) + dot4(w0b, xv1), a0[b]);
                if (has1) a1[b] = fmaf(sc1, dot4(w1a, xv0) + dot4(w1b, xv1), a1[b]);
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

// Layer FP16 GEMV: 1 row per warp (4 rows per 128-thread block), 128-bit uint4 weight loads!
template <int CAP, bool HAS_BIAS>
__device__ __forceinline__ void tf_dec_gemv_f16_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const __half* __restrict__ W,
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
    const __half* w_row = W + (size_t)n * K;
    float acc[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    if ((K & 255) == 0) {
        int lane8 = lane << 3;
        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            uint4 u = tf_ld_cs_u4(w_row + gk);
            float4 wf0 = half4_u2_to_float4(make_uint2(u.x, u.y));
            float4 wf1 = half4_u2_to_float4(make_uint2(u.z, u.w));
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
    } else {
        for (int gk = lane * 4; gk < K; gk += 128) {
            float4 wv = half4_u2_to_float4(*reinterpret_cast<const uint2*>(w_row + gk));
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) acc[b] += dot4(wv, *reinterpret_cast<const float4*>(X + (size_t)(p.b_off + b) * K + gk));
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

// Specialized LM-Head FP16 GEMV: 2 rows/warp (8 rows/block), 128-bit uint4 loads, no bias, epi=0!
template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_f16_lm_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const __half* __restrict__ W,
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
    const __half* w0 = W + (size_t)n0 * K;
    const __half* w1 = has1 ? (w0 + K) : w0;

    float a0[CAP], a1[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        uint4 u0 = tf_ld_cs_u4(w0 + gk);
        float4 w0a = half4_u2_to_float4(make_uint2(u0.x, u0.y));
        float4 w0b = half4_u2_to_float4(make_uint2(u0.z, u0.w));
        uint4 u1 = has1 ? tf_ld_cs_u4(w1 + gk) : make_uint4(0u, 0u, 0u, 0u);
        float4 w1a = has1 ? half4_u2_to_float4(make_uint2(u1.x, u1.y)) : make_float4(0,0,0,0);
        float4 w1b = has1 ? half4_u2_to_float4(make_uint2(u1.z, u1.w)) : make_float4(0,0,0,0);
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

#define DEF_GEMV_Q8(CAP, HB, SUF) \
extern "C" __global__ void tf_dec_gemv_q8_b##CAP##_##SUF( \
    const DecState* st, const float* X, const int8_t* Wq, const __half* Ws, const float* bias, \
    float* Y, __half* sK, __half* sV, DecGemvParams p) { \
    tf_dec_gemv_q8_impl<CAP, HB>(st, X, Wq, Ws, bias, Y, sK, sV, p); \
}

#define DEF_GEMV_F16(CAP, HB, SUF) \
extern "C" __global__ void tf_dec_gemv_f16_b##CAP##_##SUF( \
    const DecState* st, const float* X, const __half* W, const float* bias, \
    float* Y, __half* sK, __half* sV, DecGemvParams p) { \
    tf_dec_gemv_f16_impl<CAP, HB>(st, X, W, bias, Y, sK, sV, p); \
}

#define DEF_GEMV_LM(CAP) \
extern "C" __global__ void tf_dec_gemv_q8_lm_b##CAP( \
    const DecState* st, const float* X, const int8_t* Wq, const __half* Ws, float* Y, DecGemvParams p) { \
    tf_dec_gemv_q8_lm_impl<CAP>(st, X, Wq, Ws, Y, p); \
} \
extern "C" __global__ void tf_dec_gemv_f16_lm_b##CAP( \
    const DecState* st, const float* X, const __half* W, float* Y, DecGemvParams p) { \
    tf_dec_gemv_f16_lm_impl<CAP>(st, X, W, Y, p); \
}

DEF_GEMV_Q8(1, false, nb) DEF_GEMV_Q8(1, true, b)
DEF_GEMV_Q8(3, false, nb) DEF_GEMV_Q8(3, true, b)
DEF_GEMV_Q8(5, false, nb) DEF_GEMV_Q8(5, true, b)
DEF_GEMV_Q8(8, false, nb) DEF_GEMV_Q8(8, true, b)

DEF_GEMV_F16(1, false, nb) DEF_GEMV_F16(1, true, b)
DEF_GEMV_F16(3, false, nb) DEF_GEMV_F16(3, true, b)
DEF_GEMV_F16(5, false, nb) DEF_GEMV_F16(5, true, b)
DEF_GEMV_F16(8, false, nb) DEF_GEMV_F16(8, true, b)

DEF_GEMV_LM(1) DEF_GEMV_LM(3) DEF_GEMV_LM(5) DEF_GEMV_LM(8)

// =========================================================================
// 3b. 12-BIT BF16-PRECISION (BF12: lossless for BF16, 25% smaller than FP16)
//     & BIT-EXACT 14-BIT FP16 (FP14)
//     WEIGHT COMPRESSION + SPARSE FP16 ESCAPE LIST (ZERO .tfw FORMAT CHANGE!)
//     - BF12: 8B sm8 (uint2) + 4B exp4 (uint32) = 12B / 8 weights (25% BW cut!)
//             Zero half->float conversion (BF16<<16 == IEEE FP32 directly!)
//     - FP14: 8B lo8 (uint2) + 4B mid4 (uint32) + 2B hi2 (uint16) = 14B / 8 weights
//             (12.5% BW cut, 100.000% BIT-EXACT FP16 reconstruction!)
//     - Sparse CSR escape list: esc_row_off[N+1], esc_kv[n_esc] = (k<<16)|h16
//       Escaped weights encode code=0 (0.0f) in main planes -> 0 branches in K-loop!
// =========================================================================

// Round FP16 -> BF16 (exact RNE via FP32)
__device__ __forceinline__ uint16_t tf_h16_to_bf16_rn(__half h) {
    float f = __half2float(h);
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) == 0u) return (uint16_t)(u >> 16);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Pass 1: 256-bin BF16 exponent histogram (for auto-selecting optimal 15-exp window)
extern "C" __global__ void tf_compress_f16_to_bf12_hist(
    const __half* __restrict__ W, unsigned int* __restrict__ hist, int total)
{
    __shared__ unsigned int sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0u;
    __syncthreads();
    int stride = blockDim.x * gridDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        uint16_t bf = tf_h16_to_bf16_rn(W[idx]);
        if ((bf & 0x7FFFu) != 0u) {
            uint32_t e = (bf >> 7) & 0xFFu;
            atomicAdd(&sh[e], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist[i], sh[i]);
    }
}

// Pass 2: Count escapes per row (1 warp = 1 row)
extern "C" __global__ void tf_compress_f16_to_bf12_count(
    const __half* __restrict__ W, uint32_t* __restrict__ row_cnt, int N, int K, uint32_t exp_base)
{
    int n = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (n >= N) return;
    const __half* row = W + (size_t)n * K;
    unsigned int c = 0u;
    for (int k = lane; k < K; k += 32) {
        uint16_t bf = tf_h16_to_bf16_rn(row[k]);
        if ((bf & 0x7FFFu) != 0u) {
            uint32_t e = (bf >> 7) & 0xFFu;
            if (e < exp_base || e >= exp_base + 15u) c++;
        }
    }
    c = tf_warp_sum_u32(c);
    if (lane == 0) row_cnt[n] = c;
}

// Pass 3: Pack BF12 planes + CSR escapes (1 warp = 1 row, K % 256 == 0)
extern "C" __global__ void tf_compress_f16_to_bf12_pack(
    const __half* __restrict__ W,
    uint8_t* __restrict__ out_sm8,
    uint32_t* __restrict__ out_exp4,
    const uint32_t* __restrict__ esc_off,
    uint32_t* __restrict__ esc_kv,
    int N, int K, uint32_t exp_base)
{
    int n = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (n >= N) return;

    const __half* w_row = W + (size_t)n * K;
    uint8_t* sm_row = out_sm8 + (size_t)n * K;
    uint32_t* ex_row = out_exp4 + (size_t)n * (K >> 3);
    uint32_t e_cursor = esc_off[n];

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        uint32_t sm_lo = 0u, sm_hi = 0u;
        uint32_t ex_pack = 0u;
        uint32_t esc_mask = 0u;
        int loc_n_esc = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half h = w_row[gk + i];
            uint16_t bf = tf_h16_to_bf16_rn(h);
            uint32_t sm_b = 0u;
            if ((bf & 0x7FFFu) != 0u) {
                uint32_t e = (bf >> 7) & 0xFFu;
                if (e >= exp_base && e < exp_base + 15u) {
                    uint32_t code = (e - exp_base) + 1u;
                    sm_b = ((bf >> 8) & 0x80u) | (bf & 0x7Fu);
                    ex_pack |= (code << (i * 4));
                } else {
                    esc_mask |= (1u << i);
                    loc_n_esc++;
                }
            }
            if (i < 4) sm_lo |= (sm_b << (i * 8));
            else       sm_hi |= (sm_b << ((i - 4) * 8));
        }
        *reinterpret_cast<uint2*>(sm_row + gk) = make_uint2(sm_lo, sm_hi);
        ex_row[gk >> 3] = ex_pack;

        // Warp-exclusive prefix sum of loc_n_esc so CSR escape writes are lock-free & 0-stack!
        int prefix = loc_n_esc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, prefix, off);
            if (lane >= off) prefix += v;
        }
        int my_pos = (int)e_cursor + (prefix - loc_n_esc);
        if (esc_mask) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (esc_mask & (1u << i)) {
                    uint16_t hbits = *reinterpret_cast<const uint16_t*>(w_row + gk + i);
                    esc_kv[my_pos++] = (((uint32_t)(gk + i)) << 16) | (uint32_t)hbits;
                }
            }
        }
        e_cursor += (uint32_t)__shfl_sync(0xffffffffu, prefix, 31);
    }
}

// Pass 1..3 for 100% Bit-Exact Lossless 14-Bit FP16 (FP14)
extern "C" __global__ void tf_compress_f16_to_fp14_hist(
    const __half* __restrict__ W, unsigned int* __restrict__ hist, int total)
{
    __shared__ unsigned int sh[32];
    if (threadIdx.x < 32) sh[threadIdx.x] = 0u;
    __syncthreads();
    int stride = blockDim.x * gridDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        uint16_t h = *reinterpret_cast<const uint16_t*>(W + idx);
        if ((h & 0x7FFFu) != 0u) {
            uint32_t e = (h >> 10) & 0x1Fu;
            atomicAdd(&sh[e], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 32 && sh[threadIdx.x]) atomicAdd(&hist[threadIdx.x], sh[threadIdx.x]);
}

extern "C" __global__ void tf_compress_f16_to_fp14_count(
    const __half* __restrict__ W, uint32_t* __restrict__ row_cnt, int N, int K, uint32_t exp_base)
{
    int n = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (n >= N) return;
    const uint16_t* row = reinterpret_cast<const uint16_t*>(W + (size_t)n * K);
    unsigned int c = 0u;
    for (int k = lane; k < K; k += 32) {
        uint16_t h = row[k];
        if ((h & 0x7FFFu) != 0u) {
            uint32_t e = (h >> 10) & 0x1Fu;
            if (e < exp_base || e >= exp_base + 7u) c++;
        }
    }
    c = tf_warp_sum_u32(c);
    if (lane == 0) row_cnt[n] = c;
}

extern "C" __global__ void tf_compress_f16_to_fp14_pack(
    const __half* __restrict__ W,
    uint8_t* __restrict__ out_lo8,
    uint32_t* __restrict__ out_mid4,
    uint16_t* __restrict__ out_hi2,
    const uint32_t* __restrict__ esc_off,
    uint32_t* __restrict__ esc_kv,
    int N, int K, uint32_t exp_base)
{
    int n = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (n >= N) return;

    const uint16_t* w_row = reinterpret_cast<const uint16_t*>(W + (size_t)n * K);
    uint8_t* lo_row = out_lo8 + (size_t)n * K;
    uint32_t* mid_row = out_mid4 + (size_t)n * (K >> 3);
    uint16_t* hi_row = out_hi2 + (size_t)n * (K >> 3);
    uint32_t e_cursor = esc_off[n];

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        uint32_t lo_lo = 0u, lo_hi = 0u;
        uint32_t mid_pack = 0u;
        uint32_t hi_pack = 0u;
        uint32_t esc_mask = 0u;
        int loc_n_esc = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint16_t h = w_row[gk + i];
            uint32_t lo_b = 0u;
            if ((h & 0x7FFFu) != 0u) {
                uint32_t e = (h >> 10) & 0x1Fu;
                if (e >= exp_base && e < exp_base + 7u) {
                    uint32_t code3 = (e - exp_base) + 1u;
                    uint32_t nib4 = ((h >> 12) & 8u) | ((h >> 7) & 6u) | (code3 & 1u);
                    lo_b = (uint32_t)(h & 0xFFu);
                    mid_pack |= (nib4 << (i * 4));
                    hi_pack  |= ((code3 >> 1) << (i * 2));
                } else {
                    esc_mask |= (1u << i);
                    loc_n_esc++;
                }
            }
            if (i < 4) lo_lo |= (lo_b << (i * 8));
            else       lo_hi |= (lo_b << ((i - 4) * 8));
        }
        *reinterpret_cast<uint2*>(lo_row + gk) = make_uint2(lo_lo, lo_hi);
        mid_row[gk >> 3] = mid_pack;
        hi_row[gk >> 3] = (uint16_t)hi_pack;

        int prefix = loc_n_esc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, prefix, off);
            if (lane >= off) prefix += v;
        }
        int my_pos = (int)e_cursor + (prefix - loc_n_esc);
        if (esc_mask) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (esc_mask & (1u << i)) {
                    uint16_t hbits = w_row[gk + i];
                    esc_kv[my_pos++] = (((uint32_t)(gk + i)) << 16) | (uint32_t)hbits;
                }
            }
        }
        e_cursor += (uint32_t)__shfl_sync(0xffffffffu, prefix, 31);
    }
}

// Fast branchless BF12 4-weight unpack (sm32 = 4 sm8 bytes, ex16 = 4 x 4-bit codes -> float4 directly!)
__device__ __forceinline__ float bf12_elem(uint32_t sm_byte, uint32_t code4, uint32_t exp_bm1) {
    if (code4 == 0u) return 0.0f;
    uint32_t bits = ((sm_byte & 0x80u) << 24)
                  | ((code4 + exp_bm1) << 23)
                  | ((sm_byte & 0x7Fu) << 16);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float4 bf12_unpack4(uint32_t sm32, uint32_t ex16, uint32_t exp_bm1) {
    return make_float4(
        bf12_elem((sm32      ) & 0xFFu, (ex16      ) & 0xFu, exp_bm1),
        bf12_elem((sm32 >>  8) & 0xFFu, (ex16 >>  4) & 0xFu, exp_bm1),
        bf12_elem((sm32 >> 16) & 0xFFu, (ex16 >>  8) & 0xFu, exp_bm1),
        bf12_elem((sm32 >> 24)        , (ex16 >> 12) & 0xFu, exp_bm1)
    );
}

// Fast branchless 100% bit-exact FP14 4-weight unpack (lo32 + mid16 + hi8 -> 2x half2 -> float4!)
__device__ __forceinline__ uint32_t fp14_elem_h16(uint32_t lo_b, uint32_t nib4, uint32_t hi2_b, uint32_t exp_bm1) {
    uint32_t c3 = (hi2_b << 1) | (nib4 & 1u);
    if (c3 == 0u) return 0u;
    return ((nib4 & 8u) << 12) | ((c3 + exp_bm1) << 10) | ((nib4 & 6u) << 7) | lo_b;
}

__device__ __forceinline__ float4 fp14_unpack4(uint32_t lo32, uint32_t mid16, uint32_t hi8, uint32_t exp_bm1) {
    uint32_t h0 = fp14_elem_h16((lo32      ) & 0xFFu, (mid16      ) & 0xFu, (hi8     ) & 3u, exp_bm1);
    uint32_t h1 = fp14_elem_h16((lo32 >>  8) & 0xFFu, (mid16 >>  4) & 0xFu, (hi8 >> 2) & 3u, exp_bm1);
    uint32_t h2 = fp14_elem_h16((lo32 >> 16) & 0xFFu, (mid16 >>  8) & 0xFu, (hi8 >> 4) & 3u, exp_bm1);
    uint32_t h3 = fp14_elem_h16((lo32 >> 24)        , (mid16 >> 12) & 0xFu, (hi8 >> 6) & 3u, exp_bm1);
    uint2 u;
    u.x = h0 | (h1 << 16);
    u.y = h2 | (h3 << 16);
    return half4_u2_to_float4(u);
}

// Layer BF12 GEMV (1 row/warp, 4 rows/blk, 25% less DRAM bandwidth + exact FP16 sparse escape list!)
template <int CAP, bool HAS_BIAS>
__device__ __forceinline__ void tf_dec_gemv_bf12_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_sm8,
    const uint32_t* __restrict__ W_exp4,
    const uint32_t* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_kv,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    __half* __restrict__ self_K,
    __half* __restrict__ self_V,
    DecGemvParams p, uint32_t exp_bm1)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid = (int)threadIdx.x, sgid = tid >> 5, lane = tid & 31;
    int n = (int)blockIdx.x * 4 + sgid;
    if (n >= p.N) return;

    int K = p.K;
    const uint8_t* sm_row  = W_sm8 + (size_t)n * K;
    const uint32_t* ex_row = W_exp4 + (size_t)n * (K >> 3);

    float acc[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        uint2 sm_u = tf_ld_cs_u2(sm_row + gk);
        uint32_t ex_u = tf_ld_cs_u32(ex_row + (gk >> 3));
        float4 wf0 = bf12_unpack4(sm_u.x, ex_u & 0xFFFFu, exp_bm1);
        float4 wf1 = bf12_unpack4(sm_u.y, ex_u >> 16,     exp_bm1);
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

    uint32_t es = esc_off[n], ee = esc_off[n + 1];
    if (es < ee) {
        for (uint32_t e = es + (uint32_t)lane; e < ee; e += 32u) {
            uint32_t kv = esc_kv[e];
            int ek = (int)(kv >> 16);
            uint16_t hb = (uint16_t)(kv & 0xFFFFu);
            float ew = __half2float(*reinterpret_cast<const __half*>(&hb));
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) acc[b] = fmaf(ew, X[(size_t)(p.b_off + b) * K + ek], acc[b]);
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

// LM-Head BF12 GEMV (2 rows/warp, 8 rows/blk, 25% less DRAM bandwidth!)
template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_bf12_lm_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_sm8,
    const uint32_t* __restrict__ W_exp4,
    const uint32_t* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_kv,
    float* __restrict__ Y,
    DecGemvParams p, uint32_t exp_bm1)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid = (int)threadIdx.x, sgid = tid >> 5, lane = tid & 31;
    int n0 = (int)blockIdx.x * 8 + sgid * 2;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1 < p.N);

    int K = p.K;
    int K8 = K >> 3;
    const uint8_t* sm0  = W_sm8 + (size_t)n0 * K;
    const uint32_t* ex0 = W_exp4 + (size_t)n0 * K8;
    const uint8_t* sm1  = has1 ? (sm0 + K) : sm0;
    const uint32_t* ex1 = has1 ? (ex0 + K8) : ex0;

    float a0[CAP], a1[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        int g8 = gk >> 3;
        uint2 sm_u0 = tf_ld_cs_u2(sm0 + gk);
        uint32_t ex_u0 = tf_ld_cs_u32(ex0 + g8);
        float4 w0a = bf12_unpack4(sm_u0.x, ex_u0 & 0xFFFFu, exp_bm1);
        float4 w0b = bf12_unpack4(sm_u0.y, ex_u0 >> 16,     exp_bm1);

        uint2 sm_u1 = has1 ? tf_ld_cs_u2(sm1 + gk) : make_uint2(0u, 0u);
        uint32_t ex_u1 = has1 ? tf_ld_cs_u32(ex1 + g8) : 0u;
        float4 w1a = has1 ? bf12_unpack4(sm_u1.x, ex_u1 & 0xFFFFu, exp_bm1) : make_float4(0,0,0,0);
        float4 w1b = has1 ? bf12_unpack4(sm_u1.y, ex_u1 >> 16,     exp_bm1) : make_float4(0,0,0,0);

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

    uint32_t es0 = esc_off[n0], ee0 = esc_off[n0 + 1];
    if (es0 < ee0) {
        for (uint32_t e = es0 + (uint32_t)lane; e < ee0; e += 32u) {
            uint32_t kv = esc_kv[e];
            int ek = (int)(kv >> 16);
            uint16_t hb = (uint16_t)(kv & 0xFFFFu);
            float ew = __half2float(*reinterpret_cast<const __half*>(&hb));
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) a0[b] = fmaf(ew, X[(size_t)(p.b_off + b) * K + ek], a0[b]);
            }
        }
    }
    if (has1) {
        uint32_t es1 = esc_off[n0 + 1], ee1 = esc_off[n0 + 2];
        if (es1 < ee1) {
            for (uint32_t e = es1 + (uint32_t)lane; e < ee1; e += 32u) {
                uint32_t kv = esc_kv[e];
                int ek = (int)(kv >> 16);
                uint16_t hb = (uint16_t)(kv & 0xFFFFu);
                float ew = __half2float(*reinterpret_cast<const __half*>(&hb));
                #pragma unroll
                for (int b = 0; b < CAP; ++b) {
                    if (b < B) a1[b] = fmaf(ew, X[(size_t)(p.b_off + b) * K + ek], a1[b]);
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

// Layer 100% Bit-Exact Lossless FP14 GEMV
template <int CAP, bool HAS_BIAS>
__device__ __forceinline__ void tf_dec_gemv_fp14_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_lo8,
    const uint32_t* __restrict__ W_mid4,
    const uint16_t* __restrict__ W_hi2,
    const uint32_t* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_kv,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    __half* __restrict__ self_K,
    __half* __restrict__ self_V,
    DecGemvParams p, uint32_t exp_bm1)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid = (int)threadIdx.x, sgid = tid >> 5, lane = tid & 31;
    int n = (int)blockIdx.x * 4 + sgid;
    if (n >= p.N) return;

    int K = p.K;
    int K8 = K >> 3;
    const uint8_t* lo_row   = W_lo8 + (size_t)n * K;
    const uint32_t* mid_row = W_mid4 + (size_t)n * K8;
    const uint16_t* hi_row  = W_hi2 + (size_t)n * K8;

    float acc[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        int g8 = gk >> 3;
        uint2 lo_u = tf_ld_cs_u2(lo_row + gk);
        uint32_t mid_u = tf_ld_cs_u32(mid_row + g8);
        uint32_t hi_u  = (uint32_t)tf_ld_cs_u16(hi_row + g8);
        float4 wf0 = fp14_unpack4(lo_u.x, mid_u & 0xFFFFu, hi_u & 0xFFu, exp_bm1);
        float4 wf1 = fp14_unpack4(lo_u.y, mid_u >> 16,     hi_u >> 8,    exp_bm1);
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

    uint32_t es = esc_off[n], ee = esc_off[n + 1];
    if (es < ee) {
        for (uint32_t e = es + (uint32_t)lane; e < ee; e += 32u) {
            uint32_t kv = esc_kv[e];
            int ek = (int)(kv >> 16);
            uint16_t hb = (uint16_t)(kv & 0xFFFFu);
            float ew = __half2float(*reinterpret_cast<const __half*>(&hb));
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) acc[b] = fmaf(ew, X[(size_t)(p.b_off + b) * K + ek], acc[b]);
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

// LM-Head 100% Bit-Exact Lossless FP14 GEMV
template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_fp14_lm_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_lo8,
    const uint32_t* __restrict__ W_mid4,
    const uint16_t* __restrict__ W_hi2,
    const uint32_t* __restrict__ esc_off,
    const uint32_t* __restrict__ esc_kv,
    float* __restrict__ Y,
    DecGemvParams p, uint32_t exp_bm1)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid = (int)threadIdx.x, sgid = tid >> 5, lane = tid & 31;
    int n0 = (int)blockIdx.x * 8 + sgid * 2;
    if (n0 >= p.N) return;
    bool has1 = (n0 + 1 < p.N);

    int K = p.K;
    int K8 = K >> 3;
    const uint8_t* lo0   = W_lo8 + (size_t)n0 * K;
    const uint32_t* mid0 = W_mid4 + (size_t)n0 * K8;
    const uint16_t* hi0  = W_hi2 + (size_t)n0 * K8;
    const uint8_t* lo1   = has1 ? (lo0 + K) : lo0;
    const uint32_t* mid1 = has1 ? (mid0 + K8) : mid0;
    const uint16_t* hi1  = has1 ? (hi0 + K8) : hi0;

    float a0[CAP], a1[CAP];
    #pragma unroll
    for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        int g8 = gk >> 3;
        uint2 lo_u0 = tf_ld_cs_u2(lo0 + gk);
        uint32_t mid_u0 = tf_ld_cs_u32(mid0 + g8);
        uint32_t hi_u0  = (uint32_t)tf_ld_cs_u16(hi0 + g8);
        float4 w0a = fp14_unpack4(lo_u0.x, mid_u0 & 0xFFFFu, hi_u0 & 0xFFu, exp_bm1);
        float4 w0b = fp14_unpack4(lo_u0.y, mid_u0 >> 16,     hi_u0 >> 8,    exp_bm1);

        uint2 lo_u1 = has1 ? tf_ld_cs_u2(lo1 + gk) : make_uint2(0u, 0u);
        uint32_t mid_u1 = has1 ? tf_ld_cs_u32(mid1 + g8) : 0u;
        uint32_t hi_u1  = has1 ? (uint32_t)tf_ld_cs_u16(hi1 + g8) : 0u;
        float4 w1a = has1 ? fp14_unpack4(lo_u1.x, mid_u1 & 0xFFFFu, hi_u1 & 0xFFu, exp_bm1) : make_float4(0,0,0,0);
        float4 w1b = has1 ? fp14_unpack4(lo_u1.y, mid_u1 >> 16,     hi_u1 >> 8,    exp_bm1) : make_float4(0,0,0,0);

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

    uint32_t es0 = esc_off[n0], ee0 = esc_off[n0 + 1];
    if (es0 < ee0) {
        for (uint32_t e = es0 + (uint32_t)lane; e < ee0; e += 32u) {
            uint32_t kv = esc_kv[e];
            int ek = (int)(kv >> 16);
            uint16_t hb = (uint16_t)(kv & 0xFFFFu);
            float ew = __half2float(*reinterpret_cast<const __half*>(&hb));
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) a0[b] = fmaf(ew, X[(size_t)(p.b_off + b) * K + ek], a0[b]);
            }
        }
    }
    if (has1) {
        uint32_t es1 = esc_off[n0 + 1], ee1 = esc_off[n0 + 2];
        if (es1 < ee1) {
            for (uint32_t e = es1 + (uint32_t)lane; e < ee1; e += 32u) {
                uint32_t kv = esc_kv[e];
                int ek = (int)(kv >> 16);
                uint16_t hb = (uint16_t)(kv & 0xFFFFu);
                float ew = __half2float(*reinterpret_cast<const __half*>(&hb));
                #pragma unroll
                for (int b = 0; b < CAP; ++b) {
                    if (b < B) a1[b] = fmaf(ew, X[(size_t)(p.b_off + b) * K + ek], a1[b]);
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

#define DEF_GEMV_BF12(CAP, HB, SUF) \
extern "C" __global__ void tf_dec_gemv_bf12_b##CAP##_##SUF( \
    const DecState* st, const float* X, const uint8_t* Wsm, const uint32_t* Wex, \
    const uint32_t* eoff, const uint32_t* ekv, const float* bias, \
    float* Y, __half* sK, __half* sV, DecGemvParams p, uint32_t exp_bm1) { \
    tf_dec_gemv_bf12_impl<CAP, HB>(st, X, Wsm, Wex, eoff, ekv, bias, Y, sK, sV, p, exp_bm1); \
}

#define DEF_GEMV_FP14(CAP, HB, SUF) \
extern "C" __global__ void tf_dec_gemv_fp14_b##CAP##_##SUF( \
    const DecState* st, const float* X, const uint8_t* Wlo, const uint32_t* Wmid, const uint16_t* Whi, \
    const uint32_t* eoff, const uint32_t* ekv, const float* bias, \
    float* Y, __half* sK, __half* sV, DecGemvParams p, uint32_t exp_bm1) { \
    tf_dec_gemv_fp14_impl<CAP, HB>(st, X, Wlo, Wmid, Whi, eoff, ekv, bias, Y, sK, sV, p, exp_bm1); \
}

#define DEF_GEMV_COMP_LM(CAP) \
extern "C" __global__ void tf_dec_gemv_bf12_lm_b##CAP( \
    const DecState* st, const float* X, const uint8_t* Wsm, const uint32_t* Wex, \
    const uint32_t* eoff, const uint32_t* ekv, float* Y, DecGemvParams p, uint32_t exp_bm1) { \
    tf_dec_gemv_bf12_lm_impl<CAP>(st, X, Wsm, Wex, eoff, ekv, Y, p, exp_bm1); \
} \
extern "C" __global__ void tf_dec_gemv_fp14_lm_b##CAP( \
    const DecState* st, const float* X, const uint8_t* Wlo, const uint32_t* Wmid, const uint16_t* Whi, \
    const uint32_t* eoff, const uint32_t* ekv, float* Y, DecGemvParams p, uint32_t exp_bm1) { \
    tf_dec_gemv_fp14_lm_impl<CAP>(st, X, Wlo, Wmid, Whi, eoff, ekv, Y, p, exp_bm1); \
}

DEF_GEMV_BF12(1, false, nb) DEF_GEMV_BF12(1, true, b)
DEF_GEMV_BF12(3, false, nb) DEF_GEMV_BF12(3, true, b)
DEF_GEMV_BF12(5, false, nb) DEF_GEMV_BF12(5, true, b)
DEF_GEMV_BF12(8, false, nb) DEF_GEMV_BF12(8, true, b)

DEF_GEMV_FP14(1, false, nb) DEF_GEMV_FP14(1, true, b)
DEF_GEMV_FP14(3, false, nb) DEF_GEMV_FP14(3, true, b)
DEF_GEMV_FP14(5, false, nb) DEF_GEMV_FP14(5, true, b)
DEF_GEMV_FP14(8, false, nb) DEF_GEMV_FP14(8, true, b)

DEF_GEMV_COMP_LM(1) DEF_GEMV_COMP_LM(3) DEF_GEMV_COMP_LM(5) DEF_GEMV_COMP_LM(8)

// =========================================================================
// 3c. LEVER 4B: IN-CTA JIT TAIL-STEALING (`cmpp` Pattern) + SMEM-CACHED X
//     Each CTA owns 32 rows (16 pairs) of LM-Head; 4 warps dynamically steal
//     pairs via `__shared__ unsigned int work_idx` + `atomicAdd`, while X is
//     staged ONCE in shared memory (9 KB for B=3, K=768 -> 4x less L2 X traffic!)
// =========================================================================
template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_q8_lm_jit_impl(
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

    int tid = (int)threadIdx.x, lane = tid & 31;
    int row_base = (int)blockIdx.x * 32;
    if (row_base >= p.N) return;

    __shared__ unsigned int s_work_idx;
    __shared__ __align__(16) float sX[CAP * 768];
    if (tid == 0) s_work_idx = 0u;
    int K = p.K;
    bool use_smem_x = (K == 768);
    if (use_smem_x) {
        int K4 = 192;
        for (int b = 0; b < B; ++b) {
            const float4* src4 = reinterpret_cast<const float4*>(X + (size_t)(p.b_off + b) * 768);
            float4* dst4 = reinterpret_cast<float4*>(sX + b * 768);
            for (int i = tid; i < K4; i += 128) dst4[i] = src4[i];
        }
    }
    __syncthreads();

    int nGroups = K >> 5;
    int lane8 = lane << 3;
    while (true) {
        unsigned int slot = 0u;
        if (lane == 0) slot = atomicAdd(&s_work_idx, 1u);
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (slot >= 16u) break;
        int n0 = row_base + (int)(slot * 2u);
        if (n0 >= p.N) break;
        bool has1 = (n0 + 1 < p.N);

        const int8_t* w0 = Wq + (size_t)n0 * K;
        const __half* s0 = Ws + (size_t)n0 * nGroups;
        const int8_t* w1 = has1 ? (w0 + K) : w0;
        const __half* s1 = has1 ? (s0 + nGroups) : s0;

        float a0[CAP], a1[CAP];
        #pragma unroll
        for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            int g = gk >> 5;
            float sc0 = __half2float(s0[g]);
            uint2 u0 = tf_ld_cs_u2(w0 + gk);
            float4 w0a = q8x4_to_float4(u0.x);
            float4 w0b = q8x4_to_float4(u0.y);

            float sc1 = has1 ? __half2float(s1[g]) : 0.0f;
            uint2 u1 = has1 ? tf_ld_cs_u2(w1 + gk) : make_uint2(0u, 0u);
            float4 w1a = has1 ? q8x4_to_float4(u1.x) : make_float4(0,0,0,0);
            float4 w1b = has1 ? q8x4_to_float4(u1.y) : make_float4(0,0,0,0);

            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = use_smem_x ? (sX + b * 768 + gk) : (X + (size_t)(p.b_off + b) * K + gk);
                    float4 xv0 = *reinterpret_cast<const float4*>(xb);
                    float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
                    a0[b] = fmaf(sc0, dot4(w0a, xv0) + dot4(w0b, xv1), a0[b]);
                    if (has1) a1[b] = fmaf(sc1, dot4(w1a, xv0) + dot4(w1b, xv1), a1[b]);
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
}

template <int CAP>
__device__ __forceinline__ void tf_dec_gemv_f16_lm_jit_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ X,
    const __half* __restrict__ W,
    float* __restrict__ Y,
    DecGemvParams p)
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int tid = (int)threadIdx.x, lane = tid & 31;
    int row_base = (int)blockIdx.x * 32;
    if (row_base >= p.N) return;

    __shared__ unsigned int s_work_idx;
    __shared__ __align__(16) float sX[CAP * 768];
    if (tid == 0) s_work_idx = 0u;
    int K = p.K;
    bool use_smem_x = (K == 768);
    if (use_smem_x) {
        int K4 = 192;
        for (int b = 0; b < B; ++b) {
            const float4* src4 = reinterpret_cast<const float4*>(X + (size_t)(p.b_off + b) * 768);
            float4* dst4 = reinterpret_cast<float4*>(sX + b * 768);
            for (int i = tid; i < K4; i += 128) dst4[i] = src4[i];
        }
    }
    __syncthreads();

    int lane8 = lane << 3;
    while (true) {
        unsigned int slot = 0u;
        if (lane == 0) slot = atomicAdd(&s_work_idx, 1u);
        slot = __shfl_sync(0xffffffffu, slot, 0);
        if (slot >= 16u) break;
        int n0 = row_base + (int)(slot * 2u);
        if (n0 >= p.N) break;
        bool has1 = (n0 + 1 < p.N);

        const __half* w0 = W + (size_t)n0 * K;
        const __half* w1 = has1 ? (w0 + K) : w0;

        float a0[CAP], a1[CAP];
        #pragma unroll
        for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

        for (int base = 0; base < K; base += 256) {
            int gk = base + lane8;
            uint4 u0 = tf_ld_cs_u4(w0 + gk);
            float4 w0a = half4_u2_to_float4(make_uint2(u0.x, u0.y));
            float4 w0b = half4_u2_to_float4(make_uint2(u0.z, u0.w));
            uint4 u1 = has1 ? tf_ld_cs_u4(w1 + gk) : make_uint4(0u, 0u, 0u, 0u);
            float4 w1a = has1 ? half4_u2_to_float4(make_uint2(u1.x, u1.y)) : make_float4(0,0,0,0);
            float4 w1b = has1 ? half4_u2_to_float4(make_uint2(u1.z, u1.w)) : make_float4(0,0,0,0);
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    const float* xb = use_smem_x ? (sX + b * 768 + gk) : (X + (size_t)(p.b_off + b) * K + gk);
                    float4 xv0 = *reinterpret_cast<const float4*>(xb);
                    float4 xv1 = *reinterpret_cast<const float4*>(xb + 4);
                    a0[b] += dot4(w0a, xv0) + dot4(w0b, xv1);
                    if (has1) a1[b] += dot4(w1a, xv0) + dot4(w1b, xv1);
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
}

#define DEF_GEMV_JIT_LM(CAP) \
extern "C" __global__ void tf_dec_gemv_q8_lm_jit_b##CAP( \
    const DecState* st, const float* X, const int8_t* Wq, const __half* Ws, float* Y, DecGemvParams p) { \
    tf_dec_gemv_q8_lm_jit_impl<CAP>(st, X, Wq, Ws, Y, p); \
} \
extern "C" __global__ void tf_dec_gemv_f16_lm_jit_b##CAP( \
    const DecState* st, const float* X, const __half* W, float* Y, DecGemvParams p) { \
    tf_dec_gemv_f16_lm_jit_impl<CAP>(st, X, W, Y, p); \
}

DEF_GEMV_JIT_LM(1) DEF_GEMV_JIT_LM(3) DEF_GEMV_JIT_LM(5) DEF_GEMV_JIT_LM(8)

// =========================================================================
// 4. VECTORIZED 8-WARP CAUSAL SELF-ATTENTION (Dh=64 -> 1x __half2/lane!)
// =========================================================================
struct SelfAttnParams { int D, H, Dh, max_ctx, is_prefill, M; float scale; };

extern "C" __global__ void tf_dec_self_attn(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,
    const __half* __restrict__ self_K,
    const __half* __restrict__ self_V,
    float* __restrict__ Out,
    SelfAttnParams p)
{
    if (!p.is_prefill && st->done) return;
    int h = (int)blockIdx.x, b = (int)blockIdx.y;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M) return;

    int tid = (int)threadIdx.x; // 256 threads = 8 warps
    int sgid = tid >> 5;
    int lane = tid & 31;
    int cur_pos = p.is_prefill ? b : st->pos;
    int ping = st->ping;

    // Dh == 64 fast vectorized __half2 path (each lane holds 2 contiguous elements: 2*lane, 2*lane+1)
    const float2* qb2 = reinterpret_cast<const float2*>(Q + (size_t)b * p.D + h * 64);
    float2 qv = qb2[lane];

    float m_sg = -INFINITY, l_sg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    const __half2* K2 = reinterpret_cast<const __half2*>(self_K);
    const __half2* V2 = reinterpret_cast<const __half2*>(self_V);
    size_t h_stride = (size_t)p.H * p.max_ctx * 32;
    size_t h_off    = (size_t)h * p.max_ctx * 32;

    // Online softmax step. score is warp-uniform (warp_sum), so the branches never diverge. When the running max
    // is finite and does not move (score <= m_sg), the legacy alpha is __expf(clampf(0)) == 1 exactly: the rescale
    // is skipped and the update is the same IEEE ops (fmaf(a, 1, b) == __fadd_rn(a, b)), so results stay
    // bit-identical. Every other case (a new max, a NaN score, a non-finite running max: -Inf before the first key
    // or after -Inf scores, +Inf after a +Inf score) runs the legacy update verbatim, so nonfinite inputs give
    // exactly the baseline's result (including its alpha = 0 reset while the max is still -Inf).
    auto step = [&](float score, float2 vv) {
        if (score <= m_sg && m_sg > -INFINITY && m_sg < INFINITY) {
            float w = __expf(clampf(score - m_sg, -80.0f, 0.0f));
            l_sg = __fadd_rn(l_sg, w);
            o0 = __fadd_rn(o0, __fmul_rn(w, vv.x));
            o1 = __fadd_rn(o1, __fmul_rn(w, vv.y));
        } else {
            float m_new = fmaxf(m_sg, score);
            float alpha = (m_sg == -INFINITY) ? 0.0f : __expf(clampf(m_sg - m_new, -80.0f, 0.0f));
            float w     = __expf(clampf(score - m_new, -80.0f, 0.0f));
            l_sg = fmaf(l_sg, alpha, w);
            m_sg = m_new;
            o0 = fmaf(o0, alpha, w * vv.x);
            o1 = fmaf(o1, alpha, w * vv.y);
        }
    };

    // Past tokens through the beam map (kv_map entry for t + 8 prefetched one iteration ahead), then the
    // current token from this beam's own cache row. Warp cur_pos % 8 sees the current token last, exactly
    // where the interleaved loop put it, so the accumulation order is unchanged. A map entry outside the
    // MAX_BEAMS cache rows (corrupt state) is skipped instead of read out of bounds (warp-uniform: all lanes
    // read the same entry); valid maps never take that branch.
    const int8_t* map = p.is_prefill ? nullptr : st->kv_map[ping][b];   // prefill rows may exceed MAX_BEAMS
    int src_next = (map && sgid < cur_pos) ? (int)map[sgid] : 0;
    for (int t = sgid; t < cur_pos; t += 8) {
        int src_b = src_next;
        if (map && t + 8 < cur_pos) src_next = (int)map[t + 8];
        if ((unsigned)src_b >= (unsigned)MAX_BEAMS) continue;
        size_t kv_off = (size_t)src_b * h_stride + h_off + (size_t)t * 32 + lane;
        float2 kv = __half22float2(K2[kv_off]);
        float2 vv = __half22float2(V2[kv_off]);
        step(warp_sum(fmaf(qv.x, kv.x, qv.y * kv.y)) * p.scale, vv);
    }
    if (sgid == (cur_pos & 7)) {
        size_t kv_off = (size_t)(p.is_prefill ? 0 : b) * h_stride + h_off + (size_t)cur_pos * 32 + lane;
        float2 kv = __half22float2(K2[kv_off]);
        float2 vv = __half22float2(V2[kv_off]);
        step(warp_sum(fmaf(qv.x, kv.x, qv.y * kv.y)) * p.scale, vv);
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
        float2* ob2 = reinterpret_cast<float2*>(Out + (size_t)b * p.D + h * 64);
        ob2[lane] = make_float2(og0 * inv_l, og1 * inv_l);
    }
}

// =========================================================================
// 5. VECTORIZED 8-WARP SPLIT-K MULTI-BEAM CROSS-ATTENTION (FP16 & Q8_g32 xKV)
//    Scalar base pointers + constant offsets -> low register pressure!
// =========================================================================
struct CrossAttnParams { int D, H, Dh, is_prefill, M, xkv_q8; float scale; };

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
    int enc_len = st->enc_len;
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
    if (p.xkv_q8 == 0) {
        const __half2* xKh2 = reinterpret_cast<const __half2*>(xK) + h_base * 32;
        const __half2* xVh2 = reinterpret_cast<const __half2*>(xV) + h_base * 32;
        for (int t = t_start + sgid; t < t_end; t += 8) {
            size_t off = (size_t)t * 32 + lane;
            float2 kv = __half22float2(xKh2[off]);
            float2 vv = __half22float2(xVh2[off]);
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = warp_sum(fmaf(q0[b], kv.x, q1[b] * kv.y)) * p.scale;
                    float m_new = fmaxf(m_sg[b], score);
                    float alpha = (m_sg[b] == -INFINITY) ? 0.0f : __expf(clampf(m_sg[b] - m_new, -80.0f, 0.0f));
                    float w     = __expf(clampf(score - m_new, -80.0f, 0.0f));
                    l_sg[b] = fmaf(l_sg[b], alpha, w);
                    m_sg[b] = m_new;
                    o0[b]   = fmaf(o0[b], alpha, w * vv.x);
                    o1[b]   = fmaf(o1[b], alpha, w * vv.y);
                }
            }
        }
    } else {
        const int8_t* xKh  = reinterpret_cast<const int8_t*>(xK) + h_base * 64;
        const __half* xKsh = xK_s + h_base * 2;
        const int8_t* xVh  = reinterpret_cast<const int8_t*>(xV) + h_base * 64;
        const __half* xVsh = xV_s + h_base * 2;
        int d0 = lane * 2, d1 = d0 + 1;
        int g = lane >> 4; // 0 for lanes 0..15 (d=0..31), 1 for lanes 16..31 (d=32..63)
        for (int t = t_start + sgid; t < t_end; t += 8) {
            size_t off = (size_t)t * 64;
            float ks = __half2float(xKsh[(size_t)t * 2 + g]);
            float vs = __half2float(xVsh[(size_t)t * 2 + g]);
            float k0 = (float)xKh[off + d0] * ks, k1 = (float)xKh[off + d1] * ks;
            float v0 = (float)xVh[off + d0] * vs, v1 = (float)xVh[off + d1] * vs;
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
    }

    __shared__ float s_m[8], s_l[8], s_o[8 * 64];
    for (int b = 0; b < B; ++b) {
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
extern "C" __global__ void tf_dec_cross_attn_split_b3(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, CrossAttnParams p) { tf_dec_cross_attn_split_impl<3>(st,Q,xK,xKs,xV,xVs,pt,p); }
extern "C" __global__ void tf_dec_cross_attn_split_b5(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, CrossAttnParams p) { tf_dec_cross_attn_split_impl<5>(st,Q,xK,xKs,xV,xVs,pt,p); }
extern "C" __global__ void tf_dec_cross_attn_split_b8(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, CrossAttnParams p) { tf_dec_cross_attn_split_impl<8>(st,Q,xK,xKs,xV,xVs,pt,p); }

// =========================================================================
// 5b. LEVER 4C: LOCK-FREE SPLIT-K SELF-RESET CROSS-ATTENTION (1 LAUNCH!)
//     Fuses split + reduce via __threadfence() + atomicAdd(arrived_ctr) +
//     self-reset on last arriving CTA + ld.global.cg (L2-coherent read).
//     ZERO cudaMemset, 100% CUDA-Graph safe, cuts 6 launches/barriers per step!
// =========================================================================
template <int CAP>
__device__ __forceinline__ void tf_dec_cross_attn_fused_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,
    const void* __restrict__ xK,
    const __half* __restrict__ xK_s,
    const void* __restrict__ xV,
    const __half* __restrict__ xV_s,
    float* __restrict__ partials,
    int* __restrict__ arrived_ctr,
    float* __restrict__ Out,
    CrossAttnParams p,
    int ctr_base)
{
    if (!p.is_prefill && st->done) return;
    int split = (int)blockIdx.x, h = (int)blockIdx.y, b0 = (int)blockIdx.z * CAP;
    int M = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, M - b0);
    if (h >= p.H || B <= 0) return;

    int tid = (int)threadIdx.x;
    int sgid = tid >> 5;
    int lane = tid & 31;
    int enc_len = st->enc_len;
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
    if (p.xkv_q8 == 0) {
        const __half2* xKh2 = reinterpret_cast<const __half2*>(xK) + h_base * 32;
        const __half2* xVh2 = reinterpret_cast<const __half2*>(xV) + h_base * 32;
        for (int t = t_start + sgid; t < t_end; t += 8) {
            size_t off = (size_t)t * 32 + lane;
            float2 kv = __half22float2(xKh2[off]);
            float2 vv = __half22float2(xVh2[off]);
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = warp_sum(fmaf(q0[b], kv.x, q1[b] * kv.y)) * p.scale;
                    if (m_sg[b] == -INFINITY) {
                        m_sg[b] = score; l_sg[b] = 1.0f; o0[b] = vv.x; o1[b] = vv.y;
                    } else if (score > m_sg[b]) {
                        float alpha = __expf(clampf(m_sg[b] - score, -80.0f, 0.0f));
                        l_sg[b] = fmaf(l_sg[b], alpha, 1.0f);
                        o0[b] = fmaf(o0[b], alpha, vv.x);
                        o1[b] = fmaf(o1[b], alpha, vv.y);
                        m_sg[b] = score;
                    } else {
                        float w = __expf(clampf(score - m_sg[b], -80.0f, 0.0f));
                        l_sg[b] += w;
                        o0[b] = fmaf(w, vv.x, o0[b]);
                        o1[b] = fmaf(w, vv.y, o1[b]);
                    }
                }
            }
        }
    } else {
        const int8_t* xKh  = reinterpret_cast<const int8_t*>(xK) + h_base * 64;
        const __half* xKsh = xK_s + h_base * 2;
        const int8_t* xVh  = reinterpret_cast<const int8_t*>(xV) + h_base * 64;
        const __half* xVsh = xV_s + h_base * 2;
        int d0 = lane * 2, d1 = d0 + 1;
        int g = lane >> 4;
        for (int t = t_start + sgid; t < t_end; t += 8) {
            size_t off = (size_t)t * 64;
            float ks = __half2float(xKsh[(size_t)t * 2 + g]);
            float vs = __half2float(xVsh[(size_t)t * 2 + g]);
            float k0 = (float)xKh[off + d0] * ks, k1 = (float)xKh[off + d1] * ks;
            float v0 = (float)xVh[off + d0] * vs, v1 = (float)xVh[off + d1] * vs;
            #pragma unroll
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = warp_sum(fmaf(q0[b], k0, q1[b] * k1)) * p.scale;
                    if (m_sg[b] == -INFINITY) {
                        m_sg[b] = score; l_sg[b] = 1.0f; o0[b] = v0; o1[b] = v1;
                    } else if (score > m_sg[b]) {
                        float alpha = __expf(clampf(m_sg[b] - score, -80.0f, 0.0f));
                        l_sg[b] = fmaf(l_sg[b], alpha, 1.0f);
                        o0[b] = fmaf(o0[b], alpha, v0);
                        o1[b] = fmaf(o1[b], alpha, v1);
                        m_sg[b] = score;
                    } else {
                        float w = __expf(clampf(score - m_sg[b], -80.0f, 0.0f));
                        l_sg[b] += w;
                        o0[b] = fmaf(w, v0, o0[b]);
                        o1[b] = fmaf(w, v1, o1[b]);
                    }
                }
            }
        }
    }

    __shared__ float s_m[8], s_l[8], s_o[8 * 64];
    for (int b = 0; b < B; ++b) {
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

    // Lock-free split-K arrival + self-reset (zero cudaMemset, 100% CUDA-Graph safe!)
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0) {
        int cidx = ctr_base + (int)blockIdx.z * p.H + h;
        int prev = atomicAdd(&arrived_ctr[cidx], 1);
        if (prev + 1 == XATTN_SPLIT) {
            arrived_ctr[cidx] = 0;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();

    if (s_is_last && tid < 64) {
        for (int b = 0; b < B; ++b) {
            size_t base = ((size_t)(b0 + b) * p.H + h) * XATTN_SPLIT * 66;
            float mg = -INFINITY;
            #pragma unroll
            for (int s = 0; s < XATTN_SPLIT; ++s) {
                float ls = tf_ld_cg_f32(partials + base + s * 66 + 65);
                if (ls > 0.0f) mg = fmaxf(mg, tf_ld_cg_f32(partials + base + s * 66 + 64));
            }
            float lg = 0.0f, og = 0.0f;
            #pragma unroll
            for (int s = 0; s < XATTN_SPLIT; ++s) {
                float ls = tf_ld_cg_f32(partials + base + s * 66 + 65);
                if (ls > 0.0f) {
                    float ms = tf_ld_cg_f32(partials + base + s * 66 + 64);
                    float w = __expf(clampf(ms - mg, -80.0f, 0.0f));
                    lg = fmaf(ls, w, lg);
                    og = fmaf(tf_ld_cg_f32(partials + base + s * 66 + tid), w, og);
                }
            }
            Out[(size_t)(b0 + b) * p.D + h * 64 + tid] = (lg > 0.0f) ? (og / lg) : 0.0f;
        }
    }
}

extern "C" __global__ void tf_dec_cross_attn_fused_b1(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, int* ctr, float* Out, CrossAttnParams p, int cb) { tf_dec_cross_attn_fused_impl<1>(st,Q,xK,xKs,xV,xVs,pt,ctr,Out,p,cb); }
extern "C" __global__ void tf_dec_cross_attn_fused_b3(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, int* ctr, float* Out, CrossAttnParams p, int cb) { tf_dec_cross_attn_fused_impl<3>(st,Q,xK,xKs,xV,xVs,pt,ctr,Out,p,cb); }
extern "C" __global__ void tf_dec_cross_attn_fused_b5(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, int* ctr, float* Out, CrossAttnParams p, int cb) { tf_dec_cross_attn_fused_impl<5>(st,Q,xK,xKs,xV,xVs,pt,ctr,Out,p,cb); }
extern "C" __global__ void tf_dec_cross_attn_fused_b8(const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, const __half* xVs, float* pt, int* ctr, float* Out, CrossAttnParams p, int cb) { tf_dec_cross_attn_fused_impl<8>(st,Q,xK,xKs,xV,xVs,pt,ctr,Out,p,cb); }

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
// 6. SINGLE-PASS FUSED FLOAT4 ONLINE LOG_SOFTMAX + NO_REPEAT_NGRAM + TOP-K
// =========================================================================
struct FilterParams { int vocab; int forced_eos_at_max; };  // mirrored by the Florence-2 and Canary hosts

extern "C" __global__ void tf_fl_logits_filter_topk(
    const DecState* __restrict__ st,
    float* __restrict__ logits,
    float* __restrict__ cand_lp,
    int* __restrict__ cand_tok,
    FilterParams p)
{
    int b = (int)blockIdx.x;
    if (st->done || b >= st->active_beams) return;

    int tid = (int)threadIdx.x; // 0..511 (16 warps)
    int sgid = tid >> 5;
    int lane = tid & 31;

    int vocab = p.vocab;
    int step  = st->step;
    int ping  = st->ping;
    int cur_len = st->prompt_len + step;
    float* row = logits + (size_t)b * vocab;

    // Forced EOS on the last step (Transformers' ForcedEOSTokenLogitsProcessor, which runs after ForcedBOS):
    // EOS scores 0, every other token -inf.
    if (p.forced_eos_at_max != 0 && step == st->max_steps - 1) {
        if (tid == 0) {
            cand_lp[b * 16 + 0] = 0.0f;
            cand_tok[b * 16 + 0] = st->eos_id;
            for (int k = 1; k < 16; ++k) { cand_lp[b * 16 + k] = -INFINITY; cand_tok[b * 16 + k] = -1; }
        }
        return;
    }

    if (cur_len == 1 && st->forced_bos_id >= 0) {
        if (tid == 0) {
            cand_lp[b * 16 + 0] = 0.0f;
            cand_tok[b * 16 + 0] = st->forced_bos_id;
            for (int k = 1; k < 16; ++k) { cand_lp[b * 16 + k] = -INFINITY; cand_tok[b * 16 + k] = -1; }
        }
        return;
    }

    // Fused Pass 1+2: Single-pass online softmax (m, d) with 128-bit aligned float4 loads!
    // Exact HF order: compute logZ across FULL raw vocab BEFORE NoRepeatNGram masking.
    int head_align = (int)(((16ULL - ((uint64_t)row & 15ULL)) & 15ULL) >> 2);
    if (head_align > vocab) head_align = vocab;
    int n_rem  = vocab - head_align;
    int vocab4 = n_rem >> 2;
    int tail0  = head_align + (vocab4 << 2);
    const float4* row4 = reinterpret_cast<const float4*>(row + head_align);

    float m_loc = -INFINITY, d_loc = 0.0f;
    if (tid < head_align) {
        float x = row[tid];
        m_loc = x;
        d_loc = 1.0f;
    }
    for (int v4 = tid; v4 < vocab4; v4 += 512) {
        float4 x = row4[v4];
        float mx = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
        if (mx > m_loc) {
            d_loc = (m_loc == -INFINITY) ? 0.0f : (d_loc * __expf(clampf(m_loc - mx, -80.0f, 0.0f)));
            m_loc = mx;
        }
        d_loc += __expf(clampf(x.x - m_loc, -80.0f, 0.0f))
               + __expf(clampf(x.y - m_loc, -80.0f, 0.0f))
               + __expf(clampf(x.z - m_loc, -80.0f, 0.0f))
               + __expf(clampf(x.w - m_loc, -80.0f, 0.0f));
    }
    if (tid < vocab - tail0) {
        float x = row[tail0 + tid];
        if (x > m_loc) {
            d_loc = (m_loc == -INFINITY) ? 0.0f : (d_loc * __expf(clampf(m_loc - x, -80.0f, 0.0f)));
            m_loc = x;
        }
        d_loc += __expf(clampf(x - m_loc, -80.0f, 0.0f));
    }

    __shared__ float s_m[16], s_d[16], s_logZ;
    float wm = warp_max(m_loc);
    float wd = warp_sum((m_loc == -INFINITY) ? 0.0f : (d_loc * __expf(clampf(m_loc - wm, -80.0f, 0.0f))));
    if (lane == 0) { s_m[sgid] = wm; s_d[sgid] = wd; }
    __syncthreads();
    if (tid == 0) {
        float gmax = -INFINITY;
        for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, s_m[j]);
        float tot = 0.0f;
        for (int j = 0; j < 16; ++j) {
            if (s_d[j] > 0.0f) tot += s_d[j] * __expf(clampf(s_m[j] - gmax, -80.0f, 0.0f));
        }
        s_logZ = (tot > 0.0f) ? (logf(tot) + gmax) : gmax;
    }
    __syncthreads();
    float logZ = s_logZ;

    // Exact HF NoRepeatNGramLogitsProcessor applied AFTER logZ
    int ng = st->no_repeat_ngram;
    if (ng >= 2 && cur_len >= ng) {
        int limit = cur_len - ng;
        for (int i = tid; i <= limit; i += 512) {
            bool match = true;
            for (int k = 0; k < ng - 1; ++k) {
                if (st->out_tokens[ping][b][i + k] != st->out_tokens[ping][b][cur_len - (ng - 1) + k]) {
                    match = false; break;
                }
            }
            if (match) {
                int banned = st->out_tokens[ping][b][i + ng - 1];
                if (banned >= 0 && banned < vocab) row[banned] = -INFINITY;
            }
        }
        __threadfence_block();
        __syncthreads();
    }

    // Pass 2 (Greedy fast path with 128-bit aligned float4 loads!)
    if (st->beam_size == 1) {
        float bv = -INFINITY; int bi = -1;
        #define CHK_G(val, idx) do { \
            if ((val) > -1e30f) { \
                float lp = (val) - logZ; \
                if (lp > bv || (lp == bv && (bi < 0 || (idx) < bi))) { bv = lp; bi = (idx); } \
            } \
        } while (0)
        if (tid < head_align) {
            CHK_G(row[tid], tid);
        }
        for (int v4 = tid; v4 < vocab4; v4 += 512) {
            float4 x = row4[v4];
            int base_v = head_align + (v4 << 2);
            CHK_G(x.x, base_v + 0);
            CHK_G(x.y, base_v + 1);
            CHK_G(x.z, base_v + 2);
            CHK_G(x.w, base_v + 3);
        }
        if (tid < vocab - tail0) {
            int idx = tail0 + tid;
            CHK_G(row[idx], idx);
        }
        #undef CHK_G
        float sg_max = warp_max(bv);
        int match_id = (bv == sg_max && bi >= 0) ? bi : 0x7fffffff;
        int sg_win = warp_min_i(match_id);
        __shared__ float s_gv[16];
        __shared__ int   s_gi[16];
        if (lane == 0) { s_gv[sgid] = sg_max; s_gi[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
        __syncthreads();
        if (tid == 0) {
            float gbv = -INFINITY; int gbi = -1;
            for (int j = 0; j < 16; ++j) {
                if (s_gi[j] >= 0 && (s_gv[j] > gbv || (s_gv[j] == gbv && (gbi < 0 || s_gi[j] < gbi)))) {
                    gbv = s_gv[j]; gbi = s_gi[j];
                }
            }
            cand_lp[b * 16] = gbv;
            cand_tok[b * 16] = gbi;
        }
        return;
    }

    int K_top = min(16, 2 * st->beam_size);
    __shared__ float s_kv_a[16], s_kv_b[16];
    __shared__ int   s_ki_a[16], s_ki_b[16];
    __shared__ int   s_win_tok;

    if (K_top <= 6) {
        float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY, v4_r = -INFINITY, v5 = -INFINITY;
        int   i0 = -1,        i1 = -1,        i2 = -1,        i3 = -1,        i4_r = -1,        i5 = -1;
        #define INS_TOP6(val, idx) do { \
            if ((val) > -1e30f) { \
                float lp = (val) - logZ; \
                if (lp > v5) { \
                    if (lp > v0)        { v5=v4_r; i5=i4_r; v4_r=v3; i4_r=i3; v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=lp; i0=(idx); } \
                    else if (lp > v1)   { v5=v4_r; i5=i4_r; v4_r=v3; i4_r=i3; v3=v2; i3=i2; v2=v1; i2=i1; v1=lp; i1=(idx); } \
                    else if (lp > v2)   { v5=v4_r; i5=i4_r; v4_r=v3; i4_r=i3; v3=v2; i3=i2; v2=lp; i2=(idx); } \
                    else if (lp > v3)   { v5=v4_r; i5=i4_r; v4_r=v3; i4_r=i3; v3=lp; i3=(idx); } \
                    else if (lp > v4_r) { v5=v4_r; i5=i4_r; v4_r=lp; i4_r=(idx); } \
                    else                { v5=lp; i5=(idx); } \
                } \
            } \
        } while (0)
        if (tid < head_align) {
            INS_TOP6(row[tid], tid);
        }
        for (int v4 = tid; v4 < vocab4; v4 += 512) {
            float4 x = row4[v4];
            int base_v = head_align + (v4 << 2);
            INS_TOP6(x.x, base_v + 0);
            INS_TOP6(x.y, base_v + 1);
            INS_TOP6(x.z, base_v + 2);
            INS_TOP6(x.w, base_v + 3);
        }
        if (tid < vocab - tail0) {
            int idx = tail0 + tid;
            INS_TOP6(row[idx], idx);
        }
        #undef INS_TOP6
        int ptr = 0;
        for (int k = 0; k < K_top; ++k) {
            float my_v = (ptr==0)?v0 : (ptr==1)?v1 : (ptr==2)?v2 : (ptr==3)?v3 : (ptr==4)?v4_r : (ptr==5)?v5 : -INFINITY;
            int   my_i = (ptr==0)?i0 : (ptr==1)?i1 : (ptr==2)?i2 : (ptr==3)?i3 : (ptr==4)?i4_r : (ptr==5)?i5 : -1;
            float sg_max = warp_max(my_v);
            int match_id = (my_v == sg_max && my_i >= 0) ? my_i : 0x7fffffff;
            int sg_win = warp_min_i(match_id);
            bool even = ((k & 1) == 0);
            if (lane == 0) {
                if (even) { s_kv_a[sgid] = sg_max; s_ki_a[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
                else      { s_kv_b[sgid] = sg_max; s_ki_b[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
            }
            __syncthreads();
            if (tid == 0) {
                float bv = -INFINITY; int bi = -1;
                for (int j = 0; j < 16; ++j) {
                    float cv = even ? s_kv_a[j] : s_kv_b[j];
                    int   ci = even ? s_ki_a[j] : s_ki_b[j];
                    if (ci >= 0 && (cv > bv || (cv == bv && (bi < 0 || ci < bi)))) { bv = cv; bi = ci; }
                }
                cand_lp[b * 16 + k] = bv;
                cand_tok[b * 16 + k] = bi;
                s_win_tok = bi;
            }
            __syncthreads();
            if (my_i == s_win_tok) ptr++;
        }
        return;
    }

    // Zero-stack K_top > 6 fallback (beams 4..8): iterative argmax masking chosen tokens in-place (0 B stack!)
    for (int k = 0; k < K_top; ++k) {
        float bv = -INFINITY; int bi = -1;
        #define CHK_K(val, idx) do { \
            if ((val) > -1e30f) { \
                float lp = (val) - logZ; \
                if (lp > bv || (lp == bv && (bi < 0 || (idx) < bi))) { bv = lp; bi = (idx); } \
            } \
        } while (0)
        if (tid < head_align) { CHK_K(row[tid], tid); }
        for (int v4 = tid; v4 < vocab4; v4 += 512) {
            float4 x = row4[v4];
            int base_v = head_align + (v4 << 2);
            CHK_K(x.x, base_v + 0); CHK_K(x.y, base_v + 1);
            CHK_K(x.z, base_v + 2); CHK_K(x.w, base_v + 3);
        }
        if (tid < vocab - tail0) { int idx = tail0 + tid; CHK_K(row[idx], idx); }
        #undef CHK_K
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
            cand_lp[b * 16 + k] = gbv;
            cand_tok[b * 16 + k] = gbi;
            if (gbi >= 0 && gbi < vocab) row[gbi] = -INFINITY;
        }
        __threadfence_block();
        __syncthreads();
    }
}

// =========================================================================
// 7. ZERO-SYNC GREEDY & EXACT HF BEAM-SEARCH COMMIT (1 Block of 128 threads!)
// =========================================================================
__device__ __forceinline__ float tf_fl_length_norm(int new_tokens, float length_penalty) {
    return (length_penalty != 0.0f) ? powf((float)new_tokens, length_penalty) : 1.0f;
}

extern "C" __global__ void tf_fl_beam_commit(
    DecState* __restrict__ st,
    const float* __restrict__ cand_lp,
    const int* __restrict__ cand_tok)
{
    if (st->done) return;
    int tid = (int)threadIdx.x;

    int beam_size  = st->beam_size;
    int active     = st->active_beams;
    int step       = st->step;
    int pos        = st->pos;
    int prompt_len = st->prompt_len;
    int cur_len    = prompt_len + step;
    int ping       = st->ping;
    int eos_id     = st->eos_id;
    float lp_exp   = st->length_penalty;
    // New tokens after this step, EOS included. A forced first token that the host already put at the end
    // of the prompt is one of them.
    int forced     = int(prompt_len > 1 && st->forced_bos_id >= 0 &&
                         st->out_tokens[ping][0][prompt_len - 1] == st->forced_bos_id);
    int new_tokens = step + 1 + forced;

    if (beam_size == 1) {
        if (tid == 0) {
            int tok = cand_tok[0];
            float lp = cand_lp[0];
            st->beam_score[0] += lp;
            if (tok == eos_id || tok < 0) {
                int fl = cur_len + 1;
                for (int i = 0; i < cur_len; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                st->fin_tokens[0][cur_len] = eos_id;
                st->fin_len[0]    = fl;
                st->fin_cum_lp[0] = st->beam_score[0];
                st->fin_score[0]  = st->beam_score[0] / tf_fl_length_norm(new_tokens, lp_exp);
                st->n_finished    = 1;
                st->best_fin_idx  = 0;
                st->done          = 1;
            } else {
                st->out_tokens[ping][0][cur_len] = tok;
                st->cur_tok[0] = tok;
                if (step > 0) st->kv_map[ping][0][pos] = 0;
                st->step = step + 1;
                st->pos  = pos + 1;
                if (st->step >= st->max_steps || st->pos >= MAX_DEC_CTX - 1) {
                    int fl = prompt_len + st->step;
                    for (int i = 0; i < fl; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                    st->fin_len[0]    = fl;
                    st->fin_cum_lp[0] = st->beam_score[0];
                    st->fin_score[0]  = st->beam_score[0] / tf_fl_length_norm(new_tokens, lp_exp);
                    st->n_finished    = 1;
                    st->best_fin_idx  = 0;
                    st->done          = 1;
                }
            }
        }
        return;
    }

    __shared__ int   s_next_parent[MAX_BEAMS];
    __shared__ int   s_next_tok[MAX_BEAMS];
    __shared__ float s_next_score[MAX_BEAMS];
    __shared__ int   s_new_active;
    __shared__ int   s_should_stop;
    __shared__ float c_sc[128];
    __shared__ int   c_pa[128];
    __shared__ int   c_tk[128];

    if (tid == 0) {
        int K_top = min(16, 2 * beam_size);
        int nc = 0;
        for (int b = 0; b < active; ++b) {
            float base = st->beam_score[b];
            for (int k = 0; k < K_top; ++k) {
                int tk = cand_tok[b * 16 + k];
                if (tk < 0) continue;
                c_sc[nc] = base + cand_lp[b * 16 + k];
                c_pa[nc] = b;
                c_tk[nc] = tk;
                nc++;
            }
        }
        int top_n = min(nc, 2 * beam_size);
        for (int i = 0; i < top_n; ++i) {
            int best = i;
            for (int j = i + 1; j < nc; ++j) if (c_sc[j] > c_sc[best]) best = j;
            if (best != i) {
                float ts = c_sc[i]; c_sc[i] = c_sc[best]; c_sc[best] = ts;
                int tp = c_pa[i]; c_pa[i] = c_pa[best]; c_pa[best] = tp;
                int tt = c_tk[i]; c_tk[i] = c_tk[best]; c_tk[best] = tt;
            }
        }
        // Transformers' rule: a sequence ends with EOS or at the length limit. Only the first beam_size
        // candidates may end, the others are there to keep the beams filled.
        bool at_limit = (step + 1 >= st->max_steps) || (pos + 1 >= MAX_DEC_CTX - 1);
        // early_stopping=True ends at a count of finished texts. The other two values keep the beam_size
        // best of them and may go on, so a better text takes the place of the worst.
        bool until_count = st->target_finished > 0;
        int na = 0;
        for (int r = 0; r < min(top_n, beam_size); ++r) {
            if (at_limit || c_tk[r] == eos_id) {
                int nf = st->n_finished;
                float clp = c_sc[r];
                float score = clp / tf_fl_length_norm(new_tokens, lp_exp);
                int place = nf;
                if (nf >= (until_count ? MAX_FIN_HYP : beam_size)) {
                    // The worst text below this score. The best one stays: of equal scores the first wins.
                    place = -1;
                    for (int f = 0; f < nf; ++f) {
                        float least = place < 0 ? score : st->fin_score[place];
                        if (f != st->best_fin_idx && st->fin_score[f] < least) place = f;
                    }
                }
                if (place >= 0) {
                    int pa = c_pa[r];
                    if (nf == 0 || score > st->fin_score[st->best_fin_idx]) st->best_fin_idx = place;
                    st->fin_cum_lp[place] = clp;
                    st->fin_len[place]    = cur_len + 1;
                    st->fin_score[place]  = score;
                    for (int i = 0; i < cur_len; ++i) st->fin_tokens[place][i] = st->out_tokens[ping][pa][i];
                    st->fin_tokens[place][cur_len] = c_tk[r];
                    if (place == nf) st->n_finished = nf + 1;
                }
            } else {
                s_next_parent[na] = c_pa[r];
                s_next_tok[na]    = c_tk[r];
                s_next_score[na]  = c_sc[r];
                na++;
            }
        }
        for (int r = beam_size; r < top_n && na < beam_size; ++r) {
            if (c_tk[r] != eos_id) {
                s_next_parent[na] = c_pa[r];
                s_next_tok[na]    = c_tk[r];
                s_next_score[na]  = c_sc[r];
                na++;
            }
        }
        s_new_active = na;
        bool stop = at_limit || (na == 0) || (until_count && st->n_finished >= st->target_finished);
        if (!stop && !until_count && st->n_finished >= beam_size) {
            // Go on only while the best open beam beats the worst text kept. "never" with a positive
            // penalty measures the open beam at the longest length allowed.
            bool longest = st->target_finished < 0 && lp_exp > 0.0f;
            float worst = st->fin_score[0];
            for (int f = 1; f < beam_size; ++f) worst = min(worst, st->fin_score[f]);
            float norm = tf_fl_length_norm(longest ? st->max_steps + forced : new_tokens, lp_exp);
            stop = !(s_next_score[0] / norm > worst);
        }
        s_should_stop = stop ? 1 : 0;
    }
    __syncthreads();

    int na = s_new_active;
    int next_ping = 1 - ping;
    for (int bn = 0; bn < na; ++bn) {
        int pa = s_next_parent[bn];
        for (int i = tid; i < cur_len; i += 128) st->out_tokens[next_ping][bn][i] = st->out_tokens[ping][pa][i];
        for (int t = tid; t < pos; t += 128) st->kv_map[next_ping][bn][t] = st->kv_map[ping][pa][t];
        if (tid == 0) {
            st->out_tokens[next_ping][bn][cur_len] = s_next_tok[bn];
            st->kv_map[next_ping][bn][pos] = (step == 0) ? (int8_t)0 : (int8_t)pa;
            st->cur_tok[bn]    = s_next_tok[bn];
            st->beam_score[bn] = s_next_score[bn];
            st->seq_len[bn]    = cur_len + 1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        st->ping         = next_ping;
        st->active_beams = na;
        st->step         = step + 1;
        st->pos          = pos + 1;
        if (s_should_stop != 0) st->done = 1;
    }
}

// =========================================================================
// 9. FUSED QKV SPLIT + 1D RoPE + KV-CACHE SCATTER (FP16, one pass)
// =========================================================================
// qkv [B, S, (Hq + 2 Hkv) * D] half (Q heads, K heads, V heads) ->
//   q_out [B, Hq, S, D] (rotated), k_cache / v_cache [B, Hkv, max_seq, D] at slot pos_offset + s (K rotated).
// angle = (pos_offset + s) * theta^(-2i / rope_dims) in fp32. The angle is reduced in turns and evaluated with
// sincospif, which --use_fast_math does not replace (sincosf would become __sincosf, whose range loss shows at
// large positions). rope_dims even, <= D; dims >= rope_dims pass through. interleaved = 0: rotate_half pairs
// (i, i + rope_dims / 2) (NeoX / HF); 1: pairs (2i, 2i + 1) (GPT-J).
// Grid: (B * S) blocks x 128 threads (launch through tfcuda::launch_qkv_rope_scatter, which validates the shape).
//   D % 4 == 0, rope_dims % 4 == 0 and every buffer 8 B aligned: each item moves 4 halves (8 B load + store).
//   Anything else (odd D, rope_dims % 4 == 2, a 2 B-aligned framework slice): one pair / element per item.
struct QkvRopeParams { int B, S, Hq, Hkv, D, rope_dims, max_seq, pos_offset, interleaved; float log2_theta; };

__device__ __forceinline__ float2 tf_rope_cs(float pos, int i, int rd, float log2_theta) {
    const float turns = pos * exp2f(-(float)(2 * i) / (float)rd * log2_theta) * 0.15915494309189535f;   // / 2 pi
    float s, c;
    sincospif(2.0f * (turns - rintf(turns)), &s, &c);
    return make_float2(c, s);
}

extern "C" __global__ void tf_dec_qkv_rope_kv_scatter(
    const __half* __restrict__ qkv,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    QkvRopeParams p)
{
    const int tok = (int)blockIdx.x;
    const int D = p.D, rd = p.rope_dims;
    if (tok >= p.B * p.S || D <= 0 || rd < 0 || rd > D || (rd & 1)) return;
    const int bb = tok / p.S, s = tok - bb * p.S;
    const int slot = p.pos_offset + s;
    if (slot < 0 || slot >= p.max_seq) return;
    const int H = p.Hq + 2 * p.Hkv, hp = rd >> 1;
    const bool vec = ((D | rd) & 3) == 0 &&
        ((((size_t)qkv | (size_t)q_out | (size_t)k_cache | (size_t)v_cache) & 7) == 0);
    const int units = vec ? (D >> 2) : D - hp;   // per head
    const float pos = (float)slot;
    for (int item = (int)threadIdx.x; item < H * units; item += (int)blockDim.x) {
        const int head = item / units, t = item - head * units;
        const __half* src = qkv + ((size_t)tok * H + head) * D;
        const bool rot = head < p.Hq + p.Hkv;
        __half* dst;
        if (head < p.Hq) {
            dst = q_out + (((size_t)bb * p.Hq + head) * p.S + s) * D;
        } else {
            const int kh = rot ? head - p.Hq : head - p.Hq - p.Hkv;
            dst = (rot ? k_cache : v_cache) + (((size_t)bb * p.Hkv + kh) * p.max_seq + slot) * D;
        }
        if (!vec) {
            if (!rot) {   // V: elements t and t + units (units >= D / 2): each written once
                dst[t] = src[t];
                if (t + units < D) dst[t + units] = src[t + units];
            } else if (t >= hp) {
                const int e = rd + (t - hp);
                dst[e] = src[e];
            } else {
                const int i0 = p.interleaved ? 2 * t : t, i1 = p.interleaved ? 2 * t + 1 : t + hp;
                const float2 cs = tf_rope_cs(pos, t, rd, p.log2_theta);
                const float a = __half2float(src[i0]), bv = __half2float(src[i1]);
                dst[i0] = __float2half_rn(a * cs.x - bv * cs.y);
                dst[i1] = __float2half_rn(bv * cs.x + a * cs.y);
            }
            continue;
        }
        const int nrot = rd >> 2;
        if (!rot || t >= nrot) {
            const int e = rot ? rd + ((t - nrot) << 2) : (t << 2);
            *reinterpret_cast<uint2*>(dst + e) = *reinterpret_cast<const uint2*>(src + e);
            continue;
        }
        const float2 c0 = tf_rope_cs(pos, 2 * t, rd, p.log2_theta), c1 = tf_rope_cs(pos, 2 * t + 1, rd, p.log2_theta);
        if (p.interleaved) {
            const float4 v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(src + 4 * t));
            const uint2 o = tf_pack_float4_u2(make_float4(v.x * c0.x - v.y * c0.y, v.y * c0.x + v.x * c0.y,
                                                          v.z * c1.x - v.w * c1.y, v.w * c1.x + v.z * c1.y));
            *reinterpret_cast<uint2*>(dst + 4 * t) = o;
        } else {
            const int i0 = 2 * t;
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(src + i0));
            const float2 bv = __half22float2(*reinterpret_cast<const __half2*>(src + i0 + hp));
            const __half2 oa = __floats2half2_rn(a.x * c0.x - bv.x * c0.y, a.y * c1.x - bv.y * c1.y);
            const __half2 ob = __floats2half2_rn(bv.x * c0.x + a.x * c0.y, bv.y * c1.x + a.y * c1.y);
            *reinterpret_cast<__half2*>(dst + i0) = oa;
            *reinterpret_cast<__half2*>(dst + i0 + hp) = ob;
        }
    }
}

// =========================================================================
// 10. OKC GQA DECODE ATTENTION: SHARED Q-HEAD KV READ + SPLIT-KV + SKIP-RESCALE
// =========================================================================
// One query token per (b, q head); KV cache [B, Hkv, max_seq, D] half, context [0, Skv). A block owns ONE KV head
// and one KV split: each 64-key K / V tile is streamed into shared memory ONCE (ld.global.cs, L2 evict-first)
// and consumed by all G = Hq / Hkv query heads of the group (one warp per query head) -> KV DRAM traffic / G.
// Online softmax in the exp2 domain; the accumulator rescale is skipped when the running max does not move
// (warp-uniform branch). n_splits > 1 writes un-normalised partials (o, m, l) that tf_dec_gqa_combine merges;
// n_splits == 1 writes the normalised output directly. Grid (n_splits, Hkv, B), block exactly 32 * G (G <= 16).
// Shared memory: GQA_TILE * (2 D + 8) halves + G * (D + GQA_TILE) floats (dynamic; 26.5 KB at D 64, G 8).
// Launch through tfcuda::launch_gqa_decode, which validates the shape, grid, block, shared memory, scratch and
// 16 B K / V alignment; the kernel re-checks the shape uniformly (whole grid) ahead of every barrier.
// Nonfinite policy: a +Inf score saturates to FLT_MAX (the softmax limit: weight shared by the +Inf keys), a -Inf
// score has weight 0 (a fully -Inf context gives 0, like an empty one), a NaN score or value propagates to the
// output (also through the split combine).
#define GQA_TILE 64
struct GqaDecodeParams {
    int B, Hq, Hkv, Skv, max_seq, n_splits, split_len;
    float scale_log2;   // softmax scale * log2(e)
};

template <int D>
__device__ __forceinline__ void tf_dec_gqa_decode_impl(
    const __half* __restrict__ Q,        // [B, Hq, D]
    const __half* __restrict__ k_cache,  // [B, Hkv, max_seq, D]
    const __half* __restrict__ v_cache,
    __half* __restrict__ Out,            // [B, Hq, D] (n_splits == 1)
    float* __restrict__ part_o,          // [B, Hq, n_splits, D] (n_splits > 1)
    float2* __restrict__ part_ml,        // [B, Hq, n_splits] = (m, l)
    const GqaDecodeParams& p)
{
    static_assert(D % 64 == 0 && D <= 256, "D must be 64, 128, 192 or 256");
    constexpr int KS = D + 8;            // padded K row: 16 B lane reads hit distinct bank groups
    constexpr int DPL = D / 32;          // output dims per lane (pairs of half2)
    if (p.Hkv <= 0 || p.Hq <= 0 || p.Hq % p.Hkv != 0 || (int)blockDim.x != 32 * (p.Hq / p.Hkv) ||
        p.Skv < 0 || p.Skv > p.max_seq || p.n_splits <= 0 || p.split_len < 0) return;
    const int split = (int)blockIdx.x, kh = (int)blockIdx.y, b = (int)blockIdx.z;
    if (split >= p.n_splits || kh >= p.Hkv || b >= p.B) return;
    const int G = p.Hq / p.Hkv;
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int hq = kh * G + warp;
    const int start = split * p.split_len, end = min(p.Skv, start + p.split_len);

    extern __shared__ __align__(16) unsigned char gqa_smem[];
    __half* sK = reinterpret_cast<__half*>(gqa_smem);                 // [TILE][KS]
    __half* sV = sK + GQA_TILE * KS;                                   // [TILE][D]
    float* sQ = reinterpret_cast<float*>(sV + GQA_TILE * D);           // [G][D]
    float* sP = sQ + G * D;                                            // [G][TILE]

    for (int i = lane; i < D; i += 32)
        sQ[warp * D + i] = __half2float(Q[((size_t)b * p.Hq + hq) * D + i]) * p.scale_log2;

    float m = -INFINITY, l = 0.0f;
    float acc[DPL];
    #pragma unroll
    for (int j = 0; j < DPL; ++j) acc[j] = 0.0f;

    const size_t kv_base = ((size_t)b * p.Hkv + kh) * (size_t)p.max_seq * D;
    const int nthr = (int)blockDim.x;
    for (int t0 = start; t0 < end; t0 += GQA_TILE) {
        const int n = min(GQA_TILE, end - t0);
        __syncthreads();   // previous tile fully consumed (and sQ visible on the first pass)
        for (int c = (int)threadIdx.x; c < GQA_TILE * (D / 8); c += nthr) {
            const int r = c / (D / 8), col = (c - r * (D / 8)) * 8;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
            if (r < n) {
                const size_t g = kv_base + (size_t)(t0 + r) * D + col;
                kv = tf_ld_cs_u4(k_cache + g);
                vv = tf_ld_cs_u4(v_cache + g);
            }
            *reinterpret_cast<uint4*>(sK + r * KS + col) = kv;
            *reinterpret_cast<uint4*>(sV + r * D + col) = vv;
        }
        __syncthreads();
        if (warp < G) {
            // scores for keys lane and lane + 32 (q pre-scaled by scale * log2 e)
            float s0 = 0.0f, s1 = 0.0f;
            const float* q = sQ + warp * D;
            #pragma unroll 4
            for (int c = 0; c < D; c += 8) {
                const float4 qa = *reinterpret_cast<const float4*>(q + c), qb = *reinterpret_cast<const float4*>(q + c + 4);
                const uint4 k0 = *reinterpret_cast<const uint4*>(sK + lane * KS + c);
                const uint4 k1 = *reinterpret_cast<const uint4*>(sK + (lane + 32) * KS + c);
                const float4 k0a = tf_unpack_half4_u2(make_uint2(k0.x, k0.y)), k0b = tf_unpack_half4_u2(make_uint2(k0.z, k0.w));
                const float4 k1a = tf_unpack_half4_u2(make_uint2(k1.x, k1.y)), k1b = tf_unpack_half4_u2(make_uint2(k1.z, k1.w));
                s0 += tf_dot4(qa, k0a) + tf_dot4(qb, k0b);
                s1 += tf_dot4(qa, k1a) + tf_dot4(qb, k1b);
            }
            const bool v0 = lane < n, v1 = lane + 32 < n;
            if (s0 == INFINITY) s0 = 3.402823466e38f;   // FLT_MAX (no <cfloat> under NVRTC)
            if (s1 == INFINITY) s1 = 3.402823466e38f;
            const float tmax = warp_max(fmaxf(v0 ? s0 : -INFINITY, v1 ? s1 : -INFINITY));
            if (tmax > m) {                       // warp-uniform; skipped when the max does not move
                const float alpha = (m == -INFINITY) ? 0.0f : tf_ex2_ftz(m - tmax);
                l *= alpha;
                #pragma unroll
                for (int j = 0; j < DPL; ++j) acc[j] *= alpha;
                m = tmax;
            }
            // -Inf keys weigh 0 (and never form -Inf - -Inf); NaN scores pass through to the output
            const float p0 = (v0 && s0 != -INFINITY) ? tf_ex2_ftz(s0 - m) : 0.0f;
            const float p1 = (v1 && s1 != -INFINITY) ? tf_ex2_ftz(s1 - m) : 0.0f;
            l += p0 + p1;                         // per-lane partial, reduced once at the end
            sP[warp * GQA_TILE + lane] = p0;
            sP[warp * GQA_TILE + lane + 32] = p1;
            __syncwarp();
            const float* pw = sP + warp * GQA_TILE;
            for (int k = 0; k < n; ++k) {
                const float pk = pw[k];
                #pragma unroll
                for (int j = 0; j < DPL / 2; ++j) {
                    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(sV + k * D + 64 * j + 2 * lane));
                    acc[2 * j] = fmaf(pk, v.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(pk, v.y, acc[2 * j + 1]);
                }
            }
            __syncwarp();
        }
    }
    if (warp >= G) return;
    l = warp_sum(l);
    const size_t row = (size_t)b * p.Hq + hq;
    if (p.n_splits == 1) {
        const float inv = (l == 0.0f) ? 0.0f : 1.0f / l;   // l >= 0; NaN stays NaN
        #pragma unroll
        for (int j = 0; j < DPL / 2; ++j)
            *reinterpret_cast<__half2*>(Out + row * D + 64 * j + 2 * lane) = __floats2half2_rn(acc[2 * j] * inv, acc[2 * j + 1] * inv);
        return;
    }
    float* po = part_o + (row * p.n_splits + split) * D;
    #pragma unroll
    for (int j = 0; j < DPL / 2; ++j)
        *reinterpret_cast<float2*>(po + 64 * j + 2 * lane) = make_float2(acc[2 * j], acc[2 * j + 1]);
    if (lane == 0) part_ml[row * p.n_splits + split] = make_float2(m, l);   // empty split: (-inf, 0)
}

extern "C" __global__ void tf_dec_gqa_decode_d64(const __half* Q, const __half* K, const __half* V, __half* Out,
                                                 float* po, float2* pml, GqaDecodeParams p) {
    tf_dec_gqa_decode_impl<64>(Q, K, V, Out, po, pml, p);
}
extern "C" __global__ void tf_dec_gqa_decode_d128(const __half* Q, const __half* K, const __half* V, __half* Out,
                                                  float* po, float2* pml, GqaDecodeParams p) {
    tf_dec_gqa_decode_impl<128>(Q, K, V, Out, po, pml, p);
}

// Merge of the n_splits partials of each (b, q head): grid (Hq, B), block D threads.
extern "C" __global__ void tf_dec_gqa_combine(
    const float* __restrict__ part_o, const float2* __restrict__ part_ml, __half* __restrict__ Out,
    GqaDecodeParams p, int D)
{
    const int hq = (int)blockIdx.x, b = (int)blockIdx.y, d = (int)threadIdx.x;
    if (hq >= p.Hq || b >= p.B || d >= D || p.n_splits <= 0) return;
    const size_t row = (size_t)b * p.Hq + hq;
    const float2* ml = part_ml + row * p.n_splits;
    float mg = -INFINITY;
    for (int s = 0; s < p.n_splits; ++s) mg = fmaxf(mg, ml[s].x);
    float lg = 0.0f, og = 0.0f;
    for (int s = 0; s < p.n_splits; ++s) {
        if (!(ml[s].y <= 0.0f)) {   // l > 0, or NaN (propagated)
            const float w = tf_ex2_ftz(ml[s].x - mg);
            lg = fmaf(ml[s].y, w, lg);
            og = fmaf(part_o[(row * p.n_splits + s) * D + d], w, og);
        }
    }
    Out[row * D + d] = __float2half_rn(lg == 0.0f ? 0.0f : og / lg);
}
