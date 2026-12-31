// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA T5 / mT5 / UMT5 / BART Engine Kernels (tf_t5bart_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN!).
//
// Dynamic config-driven support for ALL sizes (small/base/large/xl/xxl):
//   - T5 / T5-v1.1 / Flan-T5 / mT5 / UMT5 (RMSNorm, GeGLU or ReLU, shared or per-layer rel bias,
//     encoder-only mode for diffusion/embeddings + full encoder-decoder KV-cached generation)
//   - BART / mBART / BART-large-CNN (LayerNorm, Post-LN or Pre-LN, learned pos_embed + offset, GELU)
//   - Full encoder & decoder padding mask support (W4) + GPU-side CUDA-graphed greedy decoding (W5)

#include "tf_cuda_common.cuh"

__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }

// `real` holds activations, weights and caches: FP16, or FP32 with -DT5B_FP32 for a checkpoint whose logits FP16
// cannot keep (config key compute_f32 of the pack). real2 and real4 are 2 and 4 of them as one load or store.
#ifdef T5B_FP32
typedef float real;
typedef float2 real2;
typedef float4 real4;
__device__ __forceinline__ float get1(float v) { return v; }
__device__ __forceinline__ float2 get2(float2 v) { return v; }
__device__ __forceinline__ float4 get4(float4 v) { return v; }
__device__ __forceinline__ float put1(float v) { return v; }
__device__ __forceinline__ float2 put2(float a, float b) { return make_float2(a, b); }
__device__ __forceinline__ float4 put4(float4 v) { return v; }
__device__ __forceinline__ float2 stream2(const real* p) { return __ldg(reinterpret_cast<const float2*>(p)); }
__device__ __forceinline__ float4 stream4(const real* p) { return tf_ld_cs_f4(p); }
struct real8 { float4 a, b; };
typedef real8 raw8;  // eight values as they are in memory
__device__ __forceinline__ raw8 load8(const real* p) {
    const float4* v = reinterpret_cast<const float4*>(p);
    return { v[0], v[1] };
}
__device__ __forceinline__ real8 wide8(raw8 v) { return v; }
#else
typedef __half real;
typedef uint32_t real2;
typedef uint2 real4;
__device__ __forceinline__ float get1(__half v) { return __half2float(v); }
__device__ __forceinline__ float2 get2(uint32_t v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
__device__ __forceinline__ float4 get4(uint2 v) { return tf_unpack_half4_u2(v); }
__device__ __forceinline__ __half put1(float v) { return __float2half(v); }
__device__ __forceinline__ uint32_t put2(float a, float b) { return pack_f2_h2(a, b); }
__device__ __forceinline__ uint2 put4(float4 v) { return tf_pack_float4_u2(v); }
__device__ __forceinline__ float2 stream2(const real* p) { return get2(tf_ld_cs_u32(p)); }
__device__ __forceinline__ float4 stream4(const real* p) { return get4(tf_ld_cs_u2(p)); }
struct real8 { float4 a, b; };
typedef uint4 raw8;
__device__ __forceinline__ raw8 load8(const real* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ real8 wide8(raw8 u) {
    return { tf_unpack_half4_u2(make_uint2(u.x, u.y)), tf_unpack_half4_u2(make_uint2(u.z, u.w)) };
}
#endif

#if TF_HAS_MMA_SM75
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    tf_ldmatrix_x2_trans(b0, b1, smem_ptr);
}
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
#endif

struct EmbedParams {
    int B, S, D, vocab_size, max_pos, pos_offset, pos_start;
    int has_pos_emb, has_emb_ln, is_rms, is_pre_ln;
    float emb_scale, eps;
};
struct NormParams      { int M, D, is_rms, has_bias; float eps; };
struct RelBiasParams   { int S, H, num_buckets, max_distance, bidirectional; };
struct AttnParams      { int B, S_q, S_k, H, Dh, is_causal, step_offset; float scale; };
struct KVScatterParams { int B, S, H, Dh, max_steps, step_offset; };
struct ResNormParams   { int M, D, is_rms, has_bias, do_ln, is_pre_ln; float eps; };
struct ActParams       { int M, N, act_type, has_bias; };
struct ArgmaxParams    { int B, V; };
struct GreedyStepParams {
    int B, V, total_steps, max_new_tokens;
    int pad_id, eos_id, forced_bos_id, forced_eos_id;
    int min_length, no_repeat_ngram_size;
};

// =========================================================================
// 1. Embedding Lookup (+ optional scale + pos_embed + emb_ln / L0 norm)
// =========================================================================
extern "C" __global__ void t5b_embed_f32(
    const int* __restrict__ ids,
    const real* __restrict__ tok_emb,
    const float* __restrict__ pos_emb,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    const int* __restrict__ d_step_ptr,
    float* __restrict__ out_res,
    real* __restrict__ out_xnorm,
    EmbedParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.B * p.S) return;
    int s = row % p.S;
    int tok = ids[row];
    if (tok < 0) tok = 0;
    if (tok >= p.vocab_size) tok = p.vocab_size - 1;
    int pos_start = d_step_ptr ? *d_step_ptr : p.pos_start;
    int pos = pos_start + s + p.pos_offset;
    if (pos < 0) pos = 0;
    if (p.has_pos_emb && pos >= p.max_pos) pos = p.max_pos - 1;

    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    const real4* te4 = reinterpret_cast<const real4*>(tok_emb + (size_t)tok * p.D);
    const float4* pe4 = p.has_pos_emb ? reinterpret_cast<const float4*>(pos_emb + (size_t)pos * p.D) : nullptr;
    float4* r4 = reinterpret_cast<float4*>(out_res + (size_t)row * p.D);
    real4* y4 = reinterpret_cast<real4*>(out_xnorm + (size_t)row * p.D);

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = get4(te4[i]);
        v.x *= p.emb_scale; v.y *= p.emb_scale; v.z *= p.emb_scale; v.w *= p.emb_scale;
        if (pe4) {
            float4 pv = pe4[i];
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
        }
        if (cnt < 4) loc[cnt] = v;
        if (p.is_pre_ln || !p.has_emb_ln) r4[i] = v;
        cnt++;
        if (p.has_emb_ln || p.is_pre_ln) {
            if (!p.is_rms) sum += v.x + v.y + v.z + v.w;
            sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    if (!p.has_emb_ln && !p.is_pre_ln) {
        int idx = 0;
        for (int i = tid; i < D4; i += tpg) {
            float4 v = (idx < 4) ? loc[idx] : r4[i];
            idx++;
            y4[i] = put4(v);
        }
        return;
    }

    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        if (p.is_rms) {
            s_mean = 0.0f;
            s_inv = rsqrtf(ts2 / (float)p.D + p.eps);
        } else {
            float mean = ts / (float)p.D;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
        }
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = (!p.is_rms && ln_b) ? reinterpret_cast<const float4*>(ln_b) : nullptr;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) v = loc[idx];
        else {
            v = get4(te4[i]);
            v.x *= p.emb_scale; v.y *= p.emb_scale; v.z *= p.emb_scale; v.w *= p.emb_scale;
            if (pe4) { float4 pv = pe4[i]; v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w; }
        }
        idx++;
        float4 ww = w4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x,
            (v.y - mean) * inv * ww.y,
            (v.z - mean) * inv * ww.z,
            (v.w - mean) * inv * ww.w);
        if (b4) {
            float4 bb = b4[i];
            o.x += bb.x; o.y += bb.y; o.z += bb.z; o.w += bb.w;
        }
        if (p.has_emb_ln && !p.is_pre_ln) r4[i] = o;
        y4[i] = put4(o);
    }
}

// Standalone Norm: FP32 [M, D] -> FP32 (optional in-place) + FP16
extern "C" __global__ void t5b_norm_f32_to_f16(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    real* __restrict__ y_f16,
    int write_f32,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* x4 = reinterpret_cast<float4*>(x) + base4;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = (p.has_bias && b) ? reinterpret_cast<const float4*>(b) : nullptr;
    real4* y4 = y_f16 ? (reinterpret_cast<real4*>(y_f16) + base4) : nullptr;

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = x4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        if (!p.is_rms) sum += v.x + v.y + v.z + v.w;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        if (p.is_rms) { s_mean = 0.0f; s_inv = rsqrtf(ts2 / (float)p.D + p.eps); }
        else {
            float mean = ts / (float)p.D;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
        }
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : x4[i];
        idx++;
        float4 ww = w4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x, (v.y - mean) * inv * ww.y,
            (v.z - mean) * inv * ww.z, (v.w - mean) * inv * ww.w);
        if (b4) { float4 bb = b4[i]; o.x += bb.x; o.y += bb.y; o.z += bb.z; o.w += bb.w; }
        if (write_f32) x4[i] = o;
        if (y4) y4[i] = put4(o);
    }
}

// =========================================================================
// 2. T5 / mT5 / UMT5 Relative Position Bias 1D Table [H, 2*S - 1]
// =========================================================================
extern "C" __global__ void t5b_rel_bias_1d(
    const float* __restrict__ rel_embed, // [num_buckets, H]
    float* __restrict__ rel_bias_1d,     // [H, 2*S - 1]
    RelBiasParams p)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int span = 2 * p.S - 1;
    int h = (int)blockIdx.y;
    if (idx >= span || h >= p.H) return;
    int rel = idx - (p.S - 1); // k - q
    int nb = p.num_buckets;
    int bucket = 0;
    if (p.bidirectional) {
        nb >>= 1;
        if (rel > 0) bucket += nb;
        rel = rel < 0 ? -rel : rel;
    } else {
        rel = (rel < 0) ? -rel : 0; // max(-rel, 0) for causal decoder
    }
    int max_exact = nb >> 1;
    if (rel < max_exact) {
        bucket += rel;
    } else {
        float val = logf((float)rel / (float)max_exact) /
                    logf((float)p.max_distance / (float)max_exact) *
                    (float)(nb - max_exact);
        int large_b = max_exact + (int)val;
        if (large_b >= nb) large_b = nb - 1;
        bucket += large_b;
    }
    rel_bias_1d[(size_t)h * span + idx] = rel_embed[(size_t)bucket * p.H + h];
}

// =========================================================================
// 3. Encoder FlashAttention-2 (Tensor-Core mma.sync.m16n8k16 + O(H*S) RelBias + W4 Mask)
// =========================================================================
#if TF_HAS_MMA_SM75 && defined(T5B_HEAD_DIM)
template <bool HAS_REL, bool HAS_MASK>
__device__ __forceinline__ void t5b_flash_attn_enc_impl(
    const __half* __restrict__ QKV,
    const float* __restrict__ rel_bias_1d, // [H, 2*rel_center + 1]
    const int* __restrict__ enc_mask,      // [B, S_k] (1=attend, 0=pad)
    __half* __restrict__ Out,
    int rel_center,
    AttnParams p)
{
    constexpr int DH = T5B_HEAD_DIM;
    constexpr int KC = (DH + 15) / 16;
    constexpr int VC = DH / 8;
    constexpr int BK = 32;
    constexpr int STRIDE = KC * 16 + 8;
    const int b = (int)blockIdx.z, h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int D = p.H * DH, pitch = 3 * D;
    const int row = (int)blockIdx.x * 64 + (tid >> 5) * 16;
    const __half* q = QKV + (size_t)b * p.S_q * pitch + h * DH;
    const __half* k = q + D;
    const __half* v = k + D;
    const float* rb_h = HAS_REL ? (rel_bias_1d + (size_t)h * (2 * rel_center + 1)) : nullptr;
    const int* mask_b = HAS_MASK ? (enc_mask + (size_t)b * p.S_k) : nullptr;
    const int k0_end = p.is_causal ? min(p.S_k, (int)blockIdx.x * 64 + 64) : p.S_k;

    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    uint32_t qf[KC][4];
    #pragma unroll
    for (int d = 0; d < KC; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8 + pair;
            qf[d][i] = (r < p.S_q && c < DH) ? *reinterpret_cast<const uint32_t*>(q + (size_t)r * pitch + c) : 0u;
        }
    }

    __shared__ __align__(16) __half tiles[2][2][BK * STRIDE];
    if constexpr (DH % 16 != 0) {
        for (int i = 0; i < 2; ++i) *reinterpret_cast<uint32_t*>(tiles[i][0] + (tid >> 2) * STRIDE + DH + pair) = 0u;
    }
    const auto fetch = [&](int k0) {
        const int slot = (k0 / BK) & 1;
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i / VC, c = (i % VC) * 8;
            const size_t src = (size_t)(k0 + r) * pitch + c;
            tf_cp_async_16_zero(tiles[slot][0] + r * STRIDE + c, k + src, k0 + r < p.S_k);
            tf_cp_async_16_zero(tiles[slot][1] + r * STRIDE + c, v + src, k0 + r < p.S_k);
        }
        tf_cp_async_commit();
    };
    fetch(0);
    const int k_at = (lane & 7) * STRIDE + ((lane >> 3) & 1) * 8, v_at = (lane & 15) * STRIDE;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale = p.scale * LOG2E;
    float acc[VC][4] = {};
    float top[2] = { -INFINITY, -INFINITY }, denom[2] = { 0.0f, 0.0f };

    for (int k0 = 0; k0 < k0_end; k0 += BK) {
        const int count = min(BK, p.S_k - k0);
        const __half *sK = tiles[(k0 / BK) & 1][0], *sV = tiles[(k0 / BK) & 1][1];
        if (k0 + BK < k0_end) { fetch(k0 + BK); tf_cp_async_wait_group<1>(); }
        else { tf_cp_async_wait_all(); }
        __syncthreads();

        uint32_t k_mask_bits = 0xffffffffu;
        if constexpr (HAS_MASK) {
            const int gk = k0 + lane;
            const int valid = (gk < p.S_k) ? (mask_b[gk] != 0) : 0;
            k_mask_bits = __ballot_sync(0xffffffffu, valid);
            if (k_mask_bits == 0u) {
                __syncthreads();
                continue;
            }
        }

        float s[4][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + n * 8 * STRIDE + d * 16 + k_at);
                mma_m16n8k16_f32_f16(s[n][0], s[n][1], s[n][2], s[n][3], qf[d][0], qf[d][1], qf[d][2], qf[d][3],
                                     b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kl = n * 8 + pair + (i & 1);
                const int rr = rows[i >> 1];
                bool key_ok = (kl < count) && (!p.is_causal || k0 + kl <= rr);
                if constexpr (HAS_MASK) key_ok = key_ok && (((k_mask_bits >> kl) & 1u) != 0u);
                if (key_ok) {
                    float val = s[n][i] * scale;
                    if constexpr (HAS_REL) {
                        if (rr < p.S_q) val = fmaf(rb_h[(k0 + kl) - rr + rel_center], LOG2E, val);
                    }
                    s[n][i] = val;
                } else {
                    s[n][i] = -INFINITY;
                }
            }
        }

        uint32_t prob[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 4; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz(top[r] - m) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float s0 = s[n][2 * r], s1 = s[n][2 * r + 1];
                const float p0 = (s0 > -INFINITY) ? tf_ex2_ftz(s0 - top[r]) : 0.0f;
                const float p1 = (s1 > -INFINITY) ? tf_ex2_ftz(s1 - top[r]) : 0.0f;
                sum += p0 + p1;
                prob[n >> 1][(n & 1) * 2 + r] = pack_f2_h2(p0, p1);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            denom[r] += sum;
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int j = 0; j < VC; ++j) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, sV + t * 16 * STRIDE + j * 8 + v_at);
                mma_m16n8k16_f32_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                     prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                                     acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= p.S_q) continue;
        __half* dst = Out + ((size_t)b * p.S_q + rows[r]) * D + h * DH + pair;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) = pack_f2_h2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}

extern "C" __global__ void t5b_flash_attn_enc(const __half* QKV, const float* rb, const int* mask, __half* Out, int rc, AttnParams p) {
    t5b_flash_attn_enc_impl<false, false>(QKV, rb, mask, Out, rc, p);
}
extern "C" __global__ void t5b_flash_attn_enc_rel(const __half* QKV, const float* rb, const int* mask, __half* Out, int rc, AttnParams p) {
    t5b_flash_attn_enc_impl<true, false>(QKV, rb, mask, Out, rc, p);
}
extern "C" __global__ void t5b_flash_attn_enc_mask(const __half* QKV, const float* rb, const int* mask, __half* Out, int rc, AttnParams p) {
    t5b_flash_attn_enc_impl<false, true>(QKV, rb, mask, Out, rc, p);
}
extern "C" __global__ void t5b_flash_attn_enc_rel_mask(const __half* QKV, const float* rb, const int* mask, __half* Out, int rc, AttnParams p) {
    t5b_flash_attn_enc_impl<true, true>(QKV, rb, mask, Out, rc, p);
}

// Decoder Cross-Attention Tensor-Core FlashAttention-2 (for S_q > 1, reads contiguous K_cache/V_cache!)
template <bool HAS_MASK>
__device__ __forceinline__ void t5b_flash_attn_cross_impl(
    const __half* __restrict__ Q,
    const __half* __restrict__ K_cache,
    const __half* __restrict__ V_cache,
    const int* __restrict__ enc_mask,
    __half* __restrict__ Out,
    int kv_max_steps,
    AttnParams p)
{
    constexpr int DH = T5B_HEAD_DIM;
    constexpr int KC = (DH + 15) / 16;
    constexpr int VC = DH / 8;
    constexpr int BK = 32;
    constexpr int STRIDE = KC * 16 + 8;
    const int b = (int)blockIdx.z, h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int D = p.H * DH;
    const int row = (int)blockIdx.x * 64 + (tid >> 5) * 16;
    const __half* q = Q + (size_t)b * p.S_q * D + h * DH;
    const __half* k = K_cache + ((size_t)b * p.H + h) * kv_max_steps * DH;
    const __half* v = V_cache + ((size_t)b * p.H + h) * kv_max_steps * DH;
    const int* mask_b = HAS_MASK ? (enc_mask + (size_t)b * p.S_k) : nullptr;

    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    uint32_t qf[KC][4];
    #pragma unroll
    for (int d = 0; d < KC; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8 + pair;
            qf[d][i] = (r < p.S_q && c < DH) ? *reinterpret_cast<const uint32_t*>(q + (size_t)r * D + c) : 0u;
        }
    }

    __shared__ __align__(16) __half tiles[2][2][BK * STRIDE];
    if constexpr (DH % 16 != 0) {
        for (int i = 0; i < 2; ++i) *reinterpret_cast<uint32_t*>(tiles[i][0] + (tid >> 2) * STRIDE + DH + pair) = 0u;
    }
    const auto fetch = [&](int k0) {
        const int slot = (k0 / BK) & 1;
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i / VC, c = (i % VC) * 8;
            const size_t src = (size_t)(k0 + r) * DH + c;
            tf_cp_async_16_zero(tiles[slot][0] + r * STRIDE + c, k + src, k0 + r < p.S_k);
            tf_cp_async_16_zero(tiles[slot][1] + r * STRIDE + c, v + src, k0 + r < p.S_k);
        }
        tf_cp_async_commit();
    };
    fetch(0);
    const int k_at = (lane & 7) * STRIDE + ((lane >> 3) & 1) * 8, v_at = (lane & 15) * STRIDE;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale = p.scale * LOG2E;
    float acc[VC][4] = {};
    float top[2] = { -INFINITY, -INFINITY }, denom[2] = { 0.0f, 0.0f };

    for (int k0 = 0; k0 < p.S_k; k0 += BK) {
        const int count = min(BK, p.S_k - k0);
        const __half *sK = tiles[(k0 / BK) & 1][0], *sV = tiles[(k0 / BK) & 1][1];
        if (k0 + BK < p.S_k) { fetch(k0 + BK); tf_cp_async_wait_group<1>(); }
        else { tf_cp_async_wait_all(); }
        __syncthreads();

        uint32_t k_mask_bits = 0xffffffffu;
        if constexpr (HAS_MASK) {
            const int gk = k0 + lane;
            const int valid = (gk < p.S_k) ? (mask_b[gk] != 0) : 0;
            k_mask_bits = __ballot_sync(0xffffffffu, valid);
            if (k_mask_bits == 0u) {
                __syncthreads();
                continue;
            }
        }

        float s[4][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + n * 8 * STRIDE + d * 16 + k_at);
                mma_m16n8k16_f32_f16(s[n][0], s[n][1], s[n][2], s[n][3], qf[d][0], qf[d][1], qf[d][2], qf[d][3],
                                     b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kl = n * 8 + pair + (i & 1);
                bool key_ok = (kl < count);
                if constexpr (HAS_MASK) key_ok = key_ok && (((k_mask_bits >> kl) & 1u) != 0u);
                s[n][i] = key_ok ? (s[n][i] * scale) : -INFINITY;
            }
        }

        uint32_t prob[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 4; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz(top[r] - m) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float s0 = s[n][2 * r], s1 = s[n][2 * r + 1];
                const float p0 = (s0 > -INFINITY) ? tf_ex2_ftz(s0 - top[r]) : 0.0f;
                const float p1 = (s1 > -INFINITY) ? tf_ex2_ftz(s1 - top[r]) : 0.0f;
                sum += p0 + p1;
                prob[n >> 1][(n & 1) * 2 + r] = pack_f2_h2(p0, p1);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            denom[r] += sum;
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int j = 0; j < VC; ++j) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, sV + t * 16 * STRIDE + j * 8 + v_at);
                mma_m16n8k16_f32_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                     prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                                     acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= p.S_q) continue;
        __half* dst = Out + ((size_t)b * p.S_q + rows[r]) * D + h * DH + pair;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) = pack_f2_h2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}

extern "C" __global__ void t5b_flash_attn_cross(
    const __half* Q, const __half* K, const __half* V, const int* mask, __half* Out, int kv_max, AttnParams p) {
    t5b_flash_attn_cross_impl<false>(Q, K, V, mask, Out, kv_max, p);
}
extern "C" __global__ void t5b_flash_attn_cross_mask(
    const __half* Q, const __half* K, const __half* V, const int* mask, __half* Out, int kv_max, AttnParams p) {
    t5b_flash_attn_cross_impl<true>(Q, K, V, mask, Out, kv_max, p);
}
#endif

// Scatter K, V from packed [B, S, 2*H*Dh] (or [B, S, 3*H*Dh]) into cache [B, H, max_steps, Dh]
extern "C" __global__ void t5b_kv_scatter(
    const real* __restrict__ src,
    real* __restrict__ k_cache,
    real* __restrict__ v_cache,
    const int* __restrict__ d_step_ptr,
    int src_stride,
    int k_off,
    int v_off,
    KVScatterParams p)
{
    int hd = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total_hd = p.H * p.Dh;
    if (hd >= total_hd) return;
    int h = hd / p.Dh;
    int d = hd - h * p.Dh;
    int step_off = d_step_ptr ? *d_step_ptr : p.step_offset;
    int total_bs = p.B * p.S;
    for (int bs = (int)(blockIdx.y * blockDim.y + threadIdx.y); bs < total_bs; bs += (int)(gridDim.y * blockDim.y)) {
        int b = bs / p.S;
        int s = bs - b * p.S;
        size_t s_base = (size_t)bs * src_stride + hd;
        size_t c_idx = (((size_t)b * p.H + h) * p.max_steps + (step_off + s)) * p.Dh + d;
        k_cache[c_idx] = src[s_base + k_off];
        v_cache[c_idx] = src[s_base + v_off];
    }
}

#ifdef T5B_FP32
// Products of up to eight FP32 rows: a warp reads the weights of two outputs once for all rows. K is a multiple of 8.
__device__ __forceinline__ real8 stream8(const float* p) { return { tf_ld_cs_f4(p), tf_ld_cs_f4(p + 4) }; }
__device__ __forceinline__ real8 stream8(const __half* p) {
    const uint4 u = tf_ld_cs_u4(p);
    return { tf_unpack_half4_u2(make_uint2(u.x, u.y)), tf_unpack_half4_u2(make_uint2(u.z, u.w)) };
}

// The warp computes the products of M <= R rows with w[0] and w[1]. Each lane returns one row and leaves its two
// products in `sums`; a lane that returns M or more has none. R is a power of two.
template <int R, class Weight>
__device__ __forceinline__ int t5b_dot_rows(const float* X, const Weight* const (&w)[2], int M, int K, float (&sums)[2]) {
    const int lane = (int)threadIdx.x & 31;
    float a[2][R];
    #pragma unroll
    for (int m = 0; m < R; ++m) a[0][m] = a[1][m] = 0.0f;
    for (int k = lane * 8; k < K; k += 512) {
        const bool two = k + 256 < K;
        const int k1 = two ? k + 256 : k;
        const real8 u0 = stream8(w[0] + k), u1 = stream8(w[1] + k), v0 = stream8(w[0] + k1), v1 = stream8(w[1] + k1);
        // No branch on M: rows past the last repeat it, so that the loads of all rows run together.
        real8 x[R], y[R];
        #pragma unroll
        for (int m = 0; m < R; ++m) {
            const float* row = X + (size_t)min(m, M - 1) * K;
            x[m] = load8(row + k);
            y[m] = load8(row + k1);
        }
        #pragma unroll
        for (int m = 0; m < R; ++m) {
            const float s0 = tf_dot4(v0.a, y[m].a) + tf_dot4(v0.b, y[m].b), s1 = tf_dot4(v1.a, y[m].a) + tf_dot4(v1.b, y[m].b);
            a[0][m] += tf_dot4(u0.a, x[m].a) + tf_dot4(u0.b, x[m].b) + (two ? s0 : 0.0f);
            a[1][m] += tf_dot4(u1.a, x[m].a) + tf_dot4(u1.b, x[m].b) + (two ? s1 : 0.0f);
        }
    }
    // Lanes that differ in one bit split the rows between them, until each has one row; then plain sums.
    int row = 0;
    #pragma unroll
    for (int step = 0; step < 5; ++step) {
        const int bit = 1 << step, half = R >> (step + 1);
        const bool up = (lane & bit) != 0;
        if (half > 0) {
            if (up) row += half;
            #pragma unroll
            for (int i = 0; i < R / 2; ++i) {
                if (i >= half) continue;
                #pragma unroll
                for (int o = 0; o < 2; ++o)
                    a[o][i] = (up ? a[o][i + half] : a[o][i]) + __shfl_xor_sync(0xffffffffu, up ? a[o][i] : a[o][i + half], bit);
            }
        } else {
            a[0][0] += __shfl_xor_sync(0xffffffffu, a[0][0], bit);
            a[1][0] += __shfl_xor_sync(0xffffffffu, a[1][0], bit);
        }
    }
    sums[0] = a[0][0];
    sums[1] = a[1][0];
    return lane < R ? row : M;
}

template <class Weight>
__device__ __forceinline__ int t5b_few_rows(const float* X, const Weight* const (&w)[2], int M, int K, float (&sums)[2]) {
    if (M <= 1) return t5b_dot_rows<1>(X, w, M, K, sums);
    if (M <= 4) return t5b_dot_rows<4>(X, w, M, K, sums);
    return t5b_dot_rows<8>(X, w, M, K, sums);
}

// Grid: ((N + 7) / 8), N is even.
extern "C" __global__ void t5b_gemv(
    const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias, float* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    const int n = ((int)blockIdx.x * 4 + ((int)threadIdx.x >> 5)) * 2;
    if (n >= N) return;
    const float* const w[2] = { W + (size_t)n * K, W + (size_t)(n + 1) * K };
    float a[2];
    const int m = t5b_few_rows(X, w, M, K, a);
    if (m >= M) return;
    float* y = Y + (size_t)m * N + n;
    #pragma unroll
    for (int o = 0; o < 2; ++o) {
        const float v = tf_gemv_act(a[o] + (bias ? bias[n + o] : 0.0f), act);
        y[o] = has_beta ? y[o] + v : v;
    }
}

// Grid: ((N + 3) / 4)
extern "C" __global__ void t5b_gemv_geglu(
    const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ bias, float* __restrict__ Y, int M, int N, int K)
{
    const int n = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (n >= N) return;
    const float* const w[2] = { W + (size_t)n * K, W + (size_t)(n + N) * K };
    float a[2];
    const int m = t5b_few_rows(X, w, M, K, a);
    if (m >= M) return;
    Y[(size_t)m * N + n] = tf_gelu_tanhf(a[0] + (bias ? bias[n] : 0.0f)) * (a[1] + (bias ? bias[n + N] : 0.0f));
}

// The weights of the output layer stay FP16: rounding them moves the logits by 6e-5, and they are most of what a step
// reads. They are padded to a multiple of 8 outputs. Grid: ((V + 7) / 8), M <= 4.
extern "C" __global__ void t5b_gemv_lm_head(
    const float* __restrict__ X, const __half* __restrict__ W, const float* __restrict__ bias, float* __restrict__ Y,
    int M, int V, int K, float scale)
{
    const int n = ((int)blockIdx.x * 4 + ((int)threadIdx.x >> 5)) * 2;
    if (n >= V) return;
    const __half* const w[2] = { W + (size_t)n * K, W + (size_t)(n + 1) * K };
    float a[2];
    const int m = M <= 1 ? t5b_dot_rows<1>(X, w, M, K, a) : t5b_dot_rows<4>(X, w, M, K, a);
    if (m >= M) return;
    #pragma unroll
    for (int o = 0; o < 2; ++o)
        if (n + o < V) Y[(size_t)m * V + n + o] = a[o] * scale + (bias ? bias[n + o] : 0.0f);
}
#else
// High-Bandwidth FP16 NT GEMV (M <= 4) for T5/BART autoregressive decode
extern "C" __global__ void t5b_gemv_f16_f16(
    const __half* __restrict__ X, const __half* __restrict__ W,
    const float* __restrict__ bias, __half* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    tf_gemv_f16_nt_impl<false>(X, W, bias, Y, M, N, K, has_beta, act);
}

extern "C" __global__ void t5b_gemv_f16_f32(
    const __half* __restrict__ X, const __half* __restrict__ W,
    const float* __restrict__ bias, float* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    tf_gemv_f16_nt_impl<true>(X, W, bias, Y, M, N, K, has_beta, act);
}

// Fused GeGLU-tanh FP16 NT GEMV (M <= 4): Y[M, N] = gelu_tanh(X @ W_gate^T + b_g) * (X @ W_up^T + b_u)
extern "C" __global__ void t5b_gemv_geglu_f16(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    __half* __restrict__ Y,
    int M, int N, int K)
{
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n    = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    const __half* wg = W + (size_t)n * K;
    const __half* wu = W + (size_t)(n + N) * K;
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0) {
        if (M == 1) {
            float sg = 0.0f, su = 0.0f;
            for (int gk = lane * 8; gk < K; gk += 256) {
                uint4 xu = *reinterpret_cast<const uint4*>(X + gk);
                uint4 ug = tf_ld_cs_u4(wg + gk);
                uint4 uu = tf_ld_cs_u4(wu + gk);
                float4 x0 = tf_unpack_half4_u2(make_uint2(xu.x, xu.y));
                float4 x1 = tf_unpack_half4_u2(make_uint2(xu.z, xu.w));
                sg += tf_dot4(tf_unpack_half4_u2(make_uint2(ug.x, ug.y)), x0)
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(ug.z, ug.w)), x1);
                su += tf_dot4(tf_unpack_half4_u2(make_uint2(uu.x, uu.y)), x0)
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(uu.z, uu.w)), x1);
            }
            ag[0] = sg; au[0] = su;
        } else {
            for (int gk = lane * 8; gk < K; gk += 256) {
                uint4 ug = tf_ld_cs_u4(wg + gk);
                uint4 uu = tf_ld_cs_u4(wu + gk);
                float4 g0 = tf_unpack_half4_u2(make_uint2(ug.x, ug.y));
                float4 g1 = tf_unpack_half4_u2(make_uint2(ug.z, ug.w));
                float4 u0 = tf_unpack_half4_u2(make_uint2(uu.x, uu.y));
                float4 u1 = tf_unpack_half4_u2(make_uint2(uu.z, uu.w));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        uint4 xu = *reinterpret_cast<const uint4*>(X + (size_t)m * K + gk);
                        float4 x0 = tf_unpack_half4_u2(make_uint2(xu.x, xu.y));
                        float4 x1 = tf_unpack_half4_u2(make_uint2(xu.z, xu.w));
                        ag[m] += tf_dot4(g0, x0) + tf_dot4(g1, x1);
                        au[m] += tf_dot4(u0, x0) + tf_dot4(u1, x1);
                    }
                }
            }
        }
    } else {
        for (int gk = lane; gk < K; gk += 32) {
            float fg = __half2float(wg[gk]), fu = __half2float(wu[gk]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < M) {
                    float fx = __half2float(X[(size_t)m * K + gk]);
                    ag[m] = fmaf(fg, fx, ag[m]);
                    au[m] = fmaf(fu, fx, au[m]);
                }
            }
        }
    }

    float bg = bias ? bias[n] : 0.0f;
    float bu = bias ? bias[n + N] : 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float g = tf_warp_sum(ag[m]) + bg;
            float u = tf_warp_sum(au[m]) + bu;
            if (lane == 0) Y[(size_t)m * N + n] = __float2half(tf_gelu_tanhf(g) * u);
        }
    }
}

// Fused LM-Head FP16 NT GEMV (M <= 4): Y[M, V] = (X @ W^T) * scale + bias (zero intermediate!)
extern "C" __global__ void t5b_gemv_lm_head_f32(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int M, int V, int K, float scale)
{
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n    = (int)blockIdx.x * 4 + warp;
    if (n >= V) return;

    const __half* w = W + (size_t)n * K;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if ((K & 7) == 0) {
        if (M == 1) {
            float s0 = 0.0f, s1 = 0.0f;
            int gk = lane * 8;
            for (; gk + 256 < K; gk += 512) {
                uint4 xu0 = *reinterpret_cast<const uint4*>(X + gk);
                uint4 xu1 = *reinterpret_cast<const uint4*>(X + gk + 256);
                uint4 wu0 = tf_ld_cs_u4(w + gk);
                uint4 wu1 = tf_ld_cs_u4(w + gk + 256);
                s0 += tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.x, wu0.y)), tf_unpack_half4_u2(make_uint2(xu0.x, xu0.y)))
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.z, wu0.w)), tf_unpack_half4_u2(make_uint2(xu0.z, xu0.w)));
                s1 += tf_dot4(tf_unpack_half4_u2(make_uint2(wu1.x, wu1.y)), tf_unpack_half4_u2(make_uint2(xu1.x, xu1.y)))
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(wu1.z, wu1.w)), tf_unpack_half4_u2(make_uint2(xu1.z, xu1.w)));
            }
            if (gk < K) {
                uint4 xu0 = *reinterpret_cast<const uint4*>(X + gk);
                uint4 wu0 = tf_ld_cs_u4(w + gk);
                s0 += tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.x, wu0.y)), tf_unpack_half4_u2(make_uint2(xu0.x, xu0.y)))
                    + tf_dot4(tf_unpack_half4_u2(make_uint2(wu0.z, wu0.w)), tf_unpack_half4_u2(make_uint2(xu0.z, xu0.w)));
            }
            a[0] = s0 + s1;
        } else {
            for (int gk = lane * 8; gk < K; gk += 256) {
                uint4 wu = tf_ld_cs_u4(w + gk);
                float4 wa = tf_unpack_half4_u2(make_uint2(wu.x, wu.y));
                float4 wb = tf_unpack_half4_u2(make_uint2(wu.z, wu.w));
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < M) {
                        uint4 xu = *reinterpret_cast<const uint4*>(X + (size_t)m * K + gk);
                        a[m] += tf_dot4(wa, tf_unpack_half4_u2(make_uint2(xu.x, xu.y)))
                              + tf_dot4(wb, tf_unpack_half4_u2(make_uint2(xu.z, xu.w)));
                    }
                }
            }
        }
    } else {
        for (int gk = lane; gk < K; gk += 32) {
            float fw = __half2float(w[gk]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < M) a[m] = fmaf(fw, __half2float(X[(size_t)m * K + gk]), a[m]);
            }
        }
    }

    float bv = bias ? bias[n] : 0.0f;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < M) {
            float v = tf_warp_sum(a[m]) * scale + bv;
            if (lane == 0) Y[(size_t)m * V + n] = v;
        }
    }
}

#endif  // T5B_FP32

// 4-Warp Split-KV Register-Resident Decoder Self/Cross Attention (with W4 k_mask + CUDA-Graph d_step_ptr!)
// Grid: (S_q, H, B), Block: (128, 1, 1)
extern "C" __global__ void t5b_kv_attn_f16(
    const real* __restrict__ Q,
    const real* __restrict__ K_cache,
    const real* __restrict__ V_cache,
    const float* __restrict__ rel_bias_1d, // [H, 2*max_S - 1] or null
    const int* __restrict__ k_mask,        // [B, S_k] (1=attend, 0=pad) or null
    const int* __restrict__ d_step_ptr,    // optional device step for graphed causal decode
    real* __restrict__ Out,
    int q_stride,
    int kv_max_steps,
    int rel_center,
    AttnParams p)
{
    int q_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (q_idx >= p.S_q || h >= p.H || b >= p.B) return;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int D = p.H * p.Dh;
    const real* qr = Q + ((size_t)b * p.S_q + q_idx) * q_stride + h * p.Dh;
    const real* kh = K_cache + ((size_t)b * p.H + h) * kv_max_steps * p.Dh;
    const real* vh = V_cache + ((size_t)b * p.H + h) * kv_max_steps * p.Dh;
    const float* rb_h = rel_bias_1d ? (rel_bias_1d + (size_t)h * (2 * rel_center + 1)) : nullptr;
    const int* mask_b = k_mask ? (k_mask + (size_t)b * p.S_k) : nullptr;
    real* dst = Out + ((size_t)b * p.S_q + q_idx) * D + h * p.Dh;

    int step_off = d_step_ptr ? *d_step_ptr : p.step_offset;
    int abs_q = step_off + q_idx;
    int s_k = (d_step_ptr && p.is_causal) ? (abs_q + 1) : p.S_k;
    int k_end = p.is_causal ? min(s_k, abs_q + 1) : s_k;
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_log2 = p.scale * LOG2E;

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4 * 256];

    if (p.Dh == 64) {
        float2 qf = get2(*reinterpret_cast<const real2*>(qr + lane * 2));
        float q0 = qf.x * sc_log2, q1 = qf.y * sc_log2;
        float a0 = 0.0f, a1 = 0.0f;
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = warp; k < k_end; k += 4) {
            if (mask_b && mask_b[k] == 0) continue;
            float2 kf = stream2(kh + (size_t)k * 64 + lane * 2);
            float sc = warp_sum(fmaf(q0, kf.x, q1 * kf.y));
            if (rb_h) sc = fmaf(rb_h[k - abs_q + rel_center], LOG2E, sc);
            float m_new = fmaxf(m_i, sc);
            float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
            float w = tf_ex2_ftz(fmaxf(sc - m_new, -115.0f));
            l_i = l_i * alpha + w;
            m_i = m_new;
            float2 vf = stream2(vh + (size_t)k * 64 + lane * 2);
            a0 = fmaf(w, vf.x, a0 * alpha);
            a1 = fmaf(w, vf.y, a1 * alpha);
        }
        if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
        sm_o[warp * 64 + lane * 2 + 0] = a0;
        sm_o[warp * 64 + lane * 2 + 1] = a1;
        __syncthreads();
        if (warp == 0) {
            float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float l_all = 0.0f, o0 = 0.0f, o1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float f = tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f));
                    l_all += sm_l[w] * f;
                    o0 = fmaf(sm_o[w * 64 + lane * 2 + 0], f, o0);
                    o1 = fmaf(sm_o[w * 64 + lane * 2 + 1], f, o1);
                }
            }
            float inv = 1.0f / fmaxf(l_all, 1e-20f);
            *reinterpret_cast<real2*>(dst + lane * 2) = put2(o0 * inv, o1 * inv);
        }
        return;
    }

    if (p.Dh == 128) {
        float4 qf = get4(*reinterpret_cast<const real4*>(qr + lane * 4));
        qf.x *= sc_log2; qf.y *= sc_log2; qf.z *= sc_log2; qf.w *= sc_log2;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = warp; k < k_end; k += 4) {
            if (mask_b && mask_b[k] == 0) continue;
            float4 kf = stream4(kh + (size_t)k * 128 + lane * 4);
            float sc = warp_sum(tf_dot4(qf, kf));
            if (rb_h) sc = fmaf(rb_h[k - abs_q + rel_center], LOG2E, sc);
            float m_new = fmaxf(m_i, sc);
            float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
            float w = tf_ex2_ftz(fmaxf(sc - m_new, -115.0f));
            l_i = l_i * alpha + w;
            m_i = m_new;
            float4 vf = stream4(vh + (size_t)k * 128 + lane * 4);
            acc.x = fmaf(w, vf.x, acc.x * alpha); acc.y = fmaf(w, vf.y, acc.y * alpha);
            acc.z = fmaf(w, vf.z, acc.z * alpha); acc.w = fmaf(w, vf.w, acc.w * alpha);
        }
        if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
        *reinterpret_cast<float4*>(sm_o + warp * 128 + lane * 4) = acc;
        __syncthreads();
        if (warp == 0) {
            float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float l_all = 0.0f;
            float4 out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float f = tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f));
                    l_all += sm_l[w] * f;
                    float4 ov = *reinterpret_cast<const float4*>(sm_o + w * 128 + lane * 4);
                    out.x = fmaf(ov.x, f, out.x); out.y = fmaf(ov.y, f, out.y);
                    out.z = fmaf(ov.z, f, out.z); out.w = fmaf(ov.w, f, out.w);
                }
            }
            float inv = 1.0f / fmaxf(l_all, 1e-20f);
            out.x *= inv; out.y *= inv; out.z *= inv; out.w *= inv;
            *reinterpret_cast<real4*>(dst + lane * 4) = put4(out);
        }
        return;
    }

    float rq[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        rq[j] = (d < p.Dh) ? (get1(qr[d]) * sc_log2) : 0.0f;
        acc[j] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = warp; k < k_end; k += 4) {
        if (mask_b && mask_b[k] == 0) continue;
        const real* kr = kh + (size_t)k * p.Dh;
        float dp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < p.Dh) dp = fmaf(rq[j], get1(kr[d]), dp);
        }
        float sc = warp_sum(dp);
        if (rb_h) sc = fmaf(rb_h[k - abs_q + rel_center], LOG2E, sc);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
        float w = tf_ex2_ftz(fmaxf(sc - m_new, -115.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const real* vr = vh + (size_t)k * p.Dh;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < p.Dh) acc[j] = fmaf(w, get1(vr[d]), acc[j] * alpha);
        }
    }
    if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        if (d < p.Dh) sm_o[warp * 256 + d] = acc[j];
    }
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float l_all = 0.0f, fw[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            fw[w] = (sm_l[w] > 0.0f) ? tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f)) : 0.0f;
            l_all += sm_l[w] * fw[w];
        }
        float inv = 1.0f / fmaxf(l_all, 1e-20f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < p.Dh) {
                float o = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) o = fmaf(sm_o[w * 256 + d], fw[w], o);
                dst[d] = put1(o * inv);
            }
        }
    }
}

// =========================================================================
// 4. Residual + Optional Bias + Optional Norm (Pre-LN / Post-LN, RMS / LN)
// =========================================================================
extern "C" __global__ void t5b_res_norm(
    float* __restrict__ res,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    real* __restrict__ xnorm,
    ResNormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const float4* b4 = (p.has_bias && bias) ? reinterpret_cast<const float4*>(bias) : nullptr;
    real4* y4 = xnorm ? (reinterpret_cast<real4*>(xnorm) + base4) : nullptr;

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = r4[i];
        if (b4) { float4 bv = b4[i]; v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        if (p.is_pre_ln || !p.do_ln) r4[i] = v;
        else if (cnt >= 4) r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        if (p.do_ln) {
            if (!p.is_rms) sum += v.x + v.y + v.z + v.w;
            sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    if (!p.do_ln) {
        if (y4) {
            int idx = 0;
            for (int i = tid; i < D4; i += tpg) {
                float4 v = (idx < 4) ? loc[idx] : r4[i];
                idx++;
                y4[i] = put4(v);
            }
        }
        return;
    }

    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        if (p.is_rms) { s_mean = 0.0f; s_inv = rsqrtf(ts2 / (float)p.D + p.eps); }
        else {
            float mean = ts / (float)p.D;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
        }
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4 = (!p.is_rms && ln_b) ? reinterpret_cast<const float4*>(ln_b) : nullptr;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 ww = w4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x, (v.y - mean) * inv * ww.y,
            (v.z - mean) * inv * ww.z, (v.w - mean) * inv * ww.w);
        if (lb4) { float4 lb = lb4[i]; o.x += lb.x; o.y += lb.y; o.z += lb.z; o.w += lb.w; }
        if (!p.is_pre_ln) r4[i] = o;
        if (y4) y4[i] = put4(o);
    }
}

// =========================================================================
// 5. FFN Activations (ReLU, GELU exact, GELU tanh, GeGLU tanh) + Bias + Cast
// =========================================================================
extern "C" __global__ void t5b_bias_act_f16(
    const real* __restrict__ in_x,
    const float* __restrict__ bias,
    real* __restrict__ out_x,
    ActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        if (p.act_type == 3) {
            size_t base = (size_t)m * (2 * p.N);
            float4 g = get4(*reinterpret_cast<const real4*>(in_x + base + c4));
            float4 u = get4(*reinterpret_cast<const real4*>(in_x + base + p.N + c4));
            if (p.has_bias) {
                float4 bg = *reinterpret_cast<const float4*>(bias + c4);
                float4 bu = *reinterpret_cast<const float4*>(bias + p.N + c4);
                g.x += bg.x; g.y += bg.y; g.z += bg.z; g.w += bg.w;
                u.x += bu.x; u.y += bu.y; u.z += bu.z; u.w += bu.w;
            }
            float4 o = make_float4(
                tf_gelu_tanhf(g.x) * u.x, tf_gelu_tanhf(g.y) * u.y,
                tf_gelu_tanhf(g.z) * u.z, tf_gelu_tanhf(g.w) * u.w);
            *reinterpret_cast<real4*>(out_x + (size_t)m * p.N + c4) = put4(o);
            continue;
        }

        float4 v = get4(*reinterpret_cast<const real4*>(in_x + (size_t)m * p.N + c4));
        if (p.has_bias) {
            float4 bv = *reinterpret_cast<const float4*>(bias + c4);
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        if (p.act_type == 0) {
            v.x = fmaxf(v.x, 0.0f); v.y = fmaxf(v.y, 0.0f); v.z = fmaxf(v.z, 0.0f); v.w = fmaxf(v.w, 0.0f);
        } else if (p.act_type == 1) {
            v.x = tf_geluf(v.x); v.y = tf_geluf(v.y); v.z = tf_geluf(v.z); v.w = tf_geluf(v.w);
        } else {
            v.x = tf_gelu_tanhf(v.x); v.y = tf_gelu_tanhf(v.y); v.z = tf_gelu_tanhf(v.z); v.w = tf_gelu_tanhf(v.w);
        }
        *reinterpret_cast<real4*>(out_x + (size_t)m * p.N + c4) = put4(v);
    }
}

extern "C" __global__ void t5b_add_bias_f16(real* __restrict__ x, const float* __restrict__ b, int M, int N) {
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= N) return;
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        real4* ptr = reinterpret_cast<real4*>(x + (size_t)m * N + c4);
        float4 v = get4(*ptr);
        *ptr = put4(make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w));
    }
}

extern "C" __global__ void t5b_scale_bias_slice_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int M, int N, int N_pad, int has_bias, float scale)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = has_bias ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        dst[(size_t)m * N + n] = src[(size_t)m * N_pad + n] * scale + bv;
    }
}

extern "C" __global__ void t5b_scale_bias_slice_f16(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    __half* __restrict__ dst,
    int M, int N, int N_pad, int has_bias, float scale)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = has_bias ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        dst[(size_t)m * N + n] = __float2half(src[(size_t)m * N_pad + n] * scale + bv);
    }
}

extern "C" __global__ void t5b_scale_bias_slice_f16_from_f16(
    const __half* __restrict__ src,
    const float* __restrict__ bias,
    __half* __restrict__ dst,
    int M, int N, int N_pad, int has_bias, float scale)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = has_bias ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        dst[(size_t)m * N + n] = __float2half(__half2float(src[(size_t)m * N_pad + n]) * scale + bv);
    }
}

extern "C" __global__ void t5b_cast_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t count)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = count >> 2;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<uint2*>(dst)[i] = tf_pack_float4_u2(v);
    } else if (i == n4) {
        for (size_t j = n4 << 2; j < count; ++j) dst[j] = __float2half(src[j]);
    }
}

// =========================================================================
// 6. GPU-Side Greedy Decode Init / Logits Processing / Argmax / Step Advance
// =========================================================================
extern "C" __global__ void t5b_greedy_init(
    int* __restrict__ dec_ids,
    int* __restrict__ out_ids,
    int* __restrict__ finished,
    int* __restrict__ d_step,
    int* __restrict__ d_all_done,
    int* __restrict__ d_done_len,
    int B, int total_steps, int start_id)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < B) {
        dec_ids[i] = start_id;
        out_ids[(size_t)i * total_steps] = start_id;
        finished[i] = 0;
    }
    if (i == 0) {
        *d_step = 0;
        *d_all_done = 0;
        *d_done_len = 0;
    }
}

extern "C" __global__ void t5b_greedy_step_select(
    float* __restrict__ logits,
    int* __restrict__ dec_ids,
    int* __restrict__ out_ids,
    int* __restrict__ finished,
    const int* __restrict__ d_step,
    const int* __restrict__ d_done_len,
    GreedyStepParams p)
{
    int b = (int)blockIdx.x;
    if (b >= p.B) return;
    if (*d_done_len > 0) return;
    int step = *d_step;
    int cur_len = step + 1;
    if (cur_len >= p.total_steps) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;

    // Already finished row emits pad_id
    if (finished[b] != 0) {
        if (tid == 0) {
            dec_ids[b] = p.pad_id;
            out_ids[(size_t)b * p.total_steps + cur_len] = p.pad_id;
        }
        return;
    }

    // HF processor order: ForcedEOS runs after ForcedBOS (so at max_new_tokens==1, ForcedEOS wins)
    if (p.forced_eos_id >= 0 && cur_len == p.max_new_tokens) {
        if (tid == 0) {
            int tok = p.forced_eos_id;
            dec_ids[b] = tok;
            out_ids[(size_t)b * p.total_steps + cur_len] = tok;
            if (tok == p.eos_id) finished[b] = 1;
        }
        return;
    }
    if (p.forced_bos_id >= 0 && cur_len == 1) {
        if (tid == 0) {
            int tok = p.forced_bos_id;
            dec_ids[b] = tok;
            out_ids[(size_t)b * p.total_steps + cur_len] = tok;
            if (tok == p.eos_id) finished[b] = 1;
        }
        return;
    }

    float* row = logits + (size_t)b * p.V;
    const int* hist = out_ids + (size_t)b * p.total_steps;

    // NoRepeatNGramLogitsProcessor (matches HF exact prefix comparison)
    if (p.no_repeat_ngram_size >= 1 && cur_len >= p.no_repeat_ngram_size) {
        int n = p.no_repeat_ngram_size;
        if (n == 1) {
            for (int i = tid; i < cur_len; i += tpg) {
                int tok = hist[i];
                if (tok >= 0 && tok < p.V) row[tok] = -INFINITY;
            }
        } else {
            int max_i = cur_len - n;
            int suf_base = cur_len - (n - 1);
            for (int i = tid; i <= max_i; i += tpg) {
                bool match = true;
                for (int k = 0; k < n - 1; ++k) {
                    if (hist[i + k] != hist[suf_base + k]) { match = false; break; }
                }
                if (match) {
                    int tok = hist[i + n - 1];
                    if (tok >= 0 && tok < p.V) row[tok] = -INFINITY;
                }
            }
        }
        __syncthreads();
    }

    // MinLengthLogitsProcessor / MinNewTokensLengthLogitsProcessor
    if (p.min_length > 0 && cur_len < p.min_length && p.eos_id >= 0 && p.eos_id < p.V) {
        if (tid == 0) row[p.eos_id] = -INFINITY;
        __syncthreads();
    }

    // Argmax over [0, V) with smallest-index tie-break (matches torch.argmax)
    float best_v = -INFINITY;
    int best_i = 0;
    for (int i = tid; i < p.V; i += tpg) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[32];
    __shared__ int s_i[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int bi = s_i[0];
        for (int j = 1; j < nw; ++j) {
            if (s_v[j] > bv || (s_v[j] == bv && s_i[j] < bi)) { bv = s_v[j]; bi = s_i[j]; }
        }
        dec_ids[b] = bi;
        out_ids[(size_t)b * p.total_steps + cur_len] = bi;
        if (bi == p.eos_id) finished[b] = 1;
    }
}

extern "C" __global__ void t5b_greedy_step_advance(
    const int* __restrict__ finished,
    int* __restrict__ d_step,
    int* __restrict__ d_all_done,
    int* __restrict__ d_done_len,
    int B, int max_new_tokens)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (*d_done_len > 0) return;
    int next_step = *d_step + 1;
    *d_step = next_step;
    int all_done = 1;
    for (int b = 0; b < B; ++b) {
        if (finished[b] == 0) { all_done = 0; break; }
    }
    if (all_done || next_step >= max_new_tokens) {
        *d_all_done = 1;
        *d_done_len = next_step + 1;
    }
}

// =========================================================================
// 7. Beam Search: every row of every beam advances one position together
// =========================================================================
// The keys that row r attends to at position t lie in the cache of row slots[t * rows + r], the row whose
// hypothesis wrote that position, so choosing beams never copies a cache. The encoder keys belong to the
// sentence and are read once for up to four of its beams.
// `head` holds what changes between steps: position, encoder length, then one token per row.
constexpr int kBeamHeadTokens = 2;
constexpr int kBeamChunk = 4096;      // logits per scoring block
constexpr int kBeamPartStride = 34;   // maximum, sum of exp, then up to 16 (value, token) pairs

// One head for G queries over keys [0, keys). A lane holds 8 channels of one key; the 4 * W key streams of the
// block keep running maxima that are merged at the end. key(t) and value(t) point at 64 channels, bias(g, t) is added
// to the exponent of 2 of query g.
template <int W, int G, class Key, class Value, class Live, class Bias>
__device__ __forceinline__ void t5b_attend(
    const real* const* query, Key key, Value value, Live live, Bias bias, int keys, float scale, float* smem, real* const* out)
{
    constexpr int AHEAD = G > 4 ? 2 : 4, STREAMS = 4 * W;   // keys per lane that are loaded together
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, c = (lane & 7) * 8;
    float4 q[G][2], acc[G][2];
    float m[G], mass[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const real8 u = wide8(load8(query[g] + c));
        q[g][0] = u.a;
        q[g][1] = u.b;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            q[g][i].x *= scale; q[g][i].y *= scale; q[g][i].z *= scale; q[g][i].w *= scale;
            acc[g][i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m[g] = -INFINITY;
        mass[g] = 0.0f;
    }
    for (int j = 4 * warp + (lane >> 3); j < (keys + STREAMS - 1) / STREAMS * STREAMS; j += STREAMS * AHEAD) {
        raw8 ku[AHEAD], vu[AHEAD];
        #pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const int at = min(j + STREAMS * t, keys - 1);
            ku[t] = load8(key(at) + c);
            vu[t] = load8(value(at) + c);
        }
        #pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const int at = j + STREAMS * t;
            const bool on = at < keys && live(min(at, keys - 1));
            const real8 ks = wide8(ku[t]), vs = wide8(vu[t]);
            const float4 k0 = ks.a, k1 = ks.b, v0 = vs.a, v1 = vs.b;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float s = tf_dot4(q[g][0], k0) + tf_dot4(q[g][1], k1);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s = on ? s + bias(g, at) : -INFINITY;
                const float top = fmaxf(m[g], s), decay = m[g] == top ? 1.0f : tf_ex2_ftz(m[g] - top);
                const float w = s == -INFINITY ? 0.0f : tf_ex2_ftz(s - top);
                m[g] = top;
                mass[g] = mass[g] * decay + w;
                acc[g][0] = make_float4(acc[g][0].x * decay + w * v0.x, acc[g][0].y * decay + w * v0.y,
                                        acc[g][0].z * decay + w * v0.z, acc[g][0].w * decay + w * v0.w);
                acc[g][1] = make_float4(acc[g][1].x * decay + w * v1.x, acc[g][1].y * decay + w * v1.y,
                                        acc[g][1].z * decay + w * v1.z, acc[g][1].w * decay + w * v1.w);
            }
        }
    }
    // smem: per warp and query 64 sums, then maximum and mass
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        float top = fmaxf(m[g], __shfl_xor_sync(0xffffffffu, m[g], 8));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float w = m[g] == -INFINITY ? 0.0f : tf_ex2_ftz(m[g] - top);
        float a[9] = { acc[g][0].x, acc[g][0].y, acc[g][0].z, acc[g][0].w, acc[g][1].x, acc[g][1].y, acc[g][1].z, acc[g][1].w, mass[g] };
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            a[i] *= w;
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
        }
        float* dst = smem + (warp * G + g) * 66;
        if (lane < 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[c + i] = a[i];
        }
        if (lane == 0) { dst[64] = top; dst[65] = a[8]; }
    }
    __syncthreads();
    for (int e = tid; e < G * 32; e += 32 * W) {
        const int g = e / 32, d = e % 32 * 2;
        if (!out[g]) continue;
        float top = -INFINITY, s0 = 0.0f, s1 = 0.0f, total = 0.0f;
        #pragma unroll
        for (int i = 0; i < W; ++i) top = fmaxf(top, smem[(i * G + g) * 66 + 64]);
        #pragma unroll
        for (int i = 0; i < W; ++i) {
            const float* a = smem + (i * G + g) * 66;
            const float w = a[64] == -INFINITY ? 0.0f : tf_ex2_ftz(a[64] - top);
            s0 += w * a[d];
            s1 += w * a[d + 1];
            total += w * a[65];
        }
        const float inv = 1.0f / fmaxf(total, 1e-20f);
        *reinterpret_cast<real2*>(out[g] + d) = put2(s0 * inv, s1 * inv);
    }
}

// Saves this position's key and value and attends to the row's past, its own row without `slots`. Grid: (H, rows).
extern "C" __global__ void t5b_beam_self(
    const real* __restrict__ QKV, real* K_cache, real* V_cache,
    const float* __restrict__ rel_bias_1d, const int* __restrict__ head, const unsigned short* __restrict__ slots,
    real* __restrict__ Out, int rows, int H, int kv_max, int rel_center, float scale)
{
    constexpr float LOG2E = 1.4426950408889634f;
    __shared__ float smem[4 * 66];
    const int h = (int)blockIdx.x, row = (int)blockIdx.y, step = head[0], D = H * 64, tid = (int)threadIdx.x;
    const real* q = QKV + (size_t)row * 3 * D + h * 64;
    const real *k_new = q + D, *v_new = k_new + D;
    if (tid < 32) {
        const size_t at = (((size_t)row * H + h) * kv_max + step) * 64 + tid * 2;
        *reinterpret_cast<real2*>(K_cache + at) = *reinterpret_cast<const real2*>(k_new + tid * 2);
        *reinterpret_cast<real2*>(V_cache + at) = *reinterpret_cast<const real2*>(v_new + tid * 2);
    }
    const float* rb = rel_bias_1d ? rel_bias_1d + (size_t)h * (2 * rel_center + 1) + rel_center - step : nullptr;
    const auto past = [&](int t) { return (((size_t)(slots ? slots[(size_t)t * rows + row] : row) * H + h) * kv_max + t) * 64; };
    const real* query[1] = { q };
    real* out[1] = { Out + (size_t)row * D + h * 64 };
    t5b_attend<4, 1>(query, [&](int t) { return t < step ? K_cache + past(t) : k_new; },
                     [&](int t) { return t < step ? V_cache + past(t) : v_new; }, [](int) { return true; },
                     [&](int, int t) { return rb ? rb[t] * LOG2E : 0.0f; }, step + 1, scale * LOG2E, smem, out);
}

// Cross-attention of up to G beams to their own sentence, whose mask has `width` columns.
template <int G>
__device__ __forceinline__ void t5b_cross_step(
    const real* Q, const real* K_cache, const real* V_cache, const int* enc_mask, const int* lens,
    real* Out, int width, int beams, int H, int kv_max, float scale, float* smem)
{
    constexpr float LOG2E = 1.4426950408889634f;
    const int h = (int)blockIdx.x, b = (int)blockIdx.z, D = H * 64;
    const size_t base = ((size_t)b * H + h) * kv_max * 64;
    const int* mask = enc_mask ? enc_mask + (size_t)b * width : nullptr;
    const real* query[G];
    real* out[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const int beam = (int)blockIdx.y * G + g;
        const size_t at = ((size_t)b * beams + min(beam, beams - 1)) * D + h * 64;
        query[g] = Q + at;
        out[g] = beam < beams ? Out + at : nullptr;
    }
    t5b_attend<8, G>(query, [&](int t) { return K_cache + base + (size_t)t * 64; }, [&](int t) { return V_cache + base + (size_t)t * 64; },
                     [&](int t) { return !mask || mask[t] != 0; }, [](int, int) { return 0.0f; }, lens[b], scale * LOG2E, smem, out);
}

// Grid: (H, groups of four beams, sentences).
extern "C" __global__ void t5b_beam_cross(
    const real* __restrict__ Q, const real* __restrict__ K_cache, const real* __restrict__ V_cache,
    const int* __restrict__ enc_mask, const int* __restrict__ head, const int* __restrict__ lens,
    real* __restrict__ Out, int beams, int H, int kv_max, float scale)
{
    __shared__ float smem[8 * 4 * 66];
    t5b_cross_step<4>(Q, K_cache, V_cache, enc_mask, lens, Out, head[1], beams, H, kv_max, scale, smem);
}

// One row for each sentence, as greedy search has. Grid: (H, 1, sentences).
extern "C" __global__ void t5b_greedy_cross(
    const real* __restrict__ Q, const real* __restrict__ K_cache, const real* __restrict__ V_cache,
    const int* __restrict__ enc_mask, const int* __restrict__ lens, real* __restrict__ Out,
    int width, int H, int kv_max, float scale)
{
    __shared__ float smem[8 * 66];
    t5b_cross_step<1>(Q, K_cache, V_cache, enc_mask, lens, Out, width, 1, H, kv_max, scale, smem);
}

#ifdef T5B_FP32
// Attention of whole sequences without tensor cores: eight rows of one head in each block, in the place of
// t5b_flash_attn_enc and t5b_flash_attn_cross. Grid: ((S_q + 7) / 8, H, B).
// Up to kScoreKeys keys the scores of the block stay in shared memory: products, then maxima, then the weighted sums.
constexpr int kScoreKeys = 1024;
template <class Key, class Value, class Bias>
__device__ __forceinline__ void t5b_attend_rows(
    const float* Q, int q_stride, Key key, Value value, const int* mask, Bias bias, float* Out, AttnParams p)
{
    constexpr int G = 8, W = 4, STREAMS = 4 * W, AHEAD = 4;
    __shared__ float smem[W * G * 66];
    __shared__ float4 score[kScoreKeys][2];  // of each key: the eight queries
    const int first = (int)blockIdx.x * G, h = (int)blockIdx.y, D = p.H * 64, keys = p.S_k;
    const size_t base = (size_t)blockIdx.z * p.S_q;
    const float scale = p.scale * 1.4426950408889634f;
    if (keys > kScoreKeys) {
        const float* query[G];
        float* out[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int row = min(first + g, p.S_q - 1);
            query[g] = Q + (base + row) * q_stride + h * 64;
            out[g] = first + g < p.S_q ? Out + (base + row) * D + h * 64 : nullptr;
        }
        t5b_attend<W, G>(query, key, value, [&](int t) { return !mask || mask[t] != 0; },
                         [&](int g, int t) { return bias(first + g, t); }, keys, scale, smem, out);
        return;
    }
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, part = lane & 7, c = part * 8, stream = 4 * warp + (lane >> 3);
    const int end = (keys + STREAMS - 1) / STREAMS * STREAMS;
    const bool b0 = (part & 1) != 0, b1 = (part & 2) != 0, b2 = (part & 4) != 0;
    const int mine = (b0 ? 4 : 0) + (b1 ? 2 : 0) + (b2 ? 1 : 0);  // the query whose scores end in this lane
    float *tops = smem + W * G * 64, *masses = tops + W * G;
    float4 q[G][2];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const real8 u = load8(Q + (base + min(first + g, p.S_q - 1)) * q_stride + h * 64 + c);
        q[g][0] = make_float4(u.a.x * scale, u.a.y * scale, u.a.z * scale, u.a.w * scale);
        q[g][1] = make_float4(u.b.x * scale, u.b.y * scale, u.b.z * scale, u.b.w * scale);
    }
    float top = -INFINITY;
    for (int j = stream; j < end; j += STREAMS * AHEAD) {
        real8 k[AHEAD];
        #pragma unroll
        for (int t = 0; t < AHEAD; ++t) k[t] = load8(key(min(j + STREAMS * t, keys - 1)) + c);
        #pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            float s[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) s[g] = tf_dot4(q[g][0], k[t].a) + tf_dot4(q[g][1], k[t].b);
            // Lanes that differ in one bit split the queries between them, until each has one.
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = (b0 ? s[i + 4] : s[i]) + __shfl_xor_sync(0xffffffffu, b0 ? s[i] : s[i + 4], 1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) s[i] = (b1 ? s[i + 2] : s[i]) + __shfl_xor_sync(0xffffffffu, b1 ? s[i] : s[i + 2], 2);
            s[0] = (b2 ? s[1] : s[0]) + __shfl_xor_sync(0xffffffffu, b2 ? s[0] : s[1], 4);
            const int at = j + STREAMS * t;
            if (at >= keys) continue;
            const float v = !mask || mask[at] != 0 ? s[0] + bias(first + mine, at) : -INFINITY;
            reinterpret_cast<float*>(score[at])[mine] = v;
            top = fmaxf(top, v);
        }
    }
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 8));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
    if (lane < 8) tops[warp * G + mine] = top;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < W; ++i) top = fmaxf(top, tops[i * G + mine]);
    float mass = 0.0f;
    for (int t = stream; t < keys; t += STREAMS) {
        float* s = reinterpret_cast<float*>(score[t]) + mine;
        const float w = *s == -INFINITY ? 0.0f : tf_ex2_ftz(*s - top);
        *s = w;
        mass += w;
    }
    mass += __shfl_xor_sync(0xffffffffu, mass, 8);
    mass += __shfl_xor_sync(0xffffffffu, mass, 16);
    if (lane < 8) masses[warp * G + mine] = mass;
    __syncthreads();
    float acc[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = 0.0f;
    for (int j = stream; j < end; j += STREAMS * AHEAD) {
        real8 v[AHEAD];
        #pragma unroll
        for (int t = 0; t < AHEAD; ++t) v[t] = load8(value(min(j + STREAMS * t, keys - 1)) + c);
        #pragma unroll
        for (int t = 0; t < AHEAD; ++t) {
            const int at = j + STREAMS * t;
            if (at >= keys) continue;
            const float4 wa = score[at][0], wb = score[at][1];
            const float w[G] = { wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w };
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g][0] += w[g] * v[t].a.x; acc[g][1] += w[g] * v[t].a.y; acc[g][2] += w[g] * v[t].a.z; acc[g][3] += w[g] * v[t].a.w;
                acc[g][4] += w[g] * v[t].b.x; acc[g][5] += w[g] * v[t].b.y; acc[g][6] += w[g] * v[t].b.z; acc[g][7] += w[g] * v[t].b.w;
            }
        }
    }
    // The four streams of the warp split the queries in the same way: two each.
    const bool b3 = (lane & 8) != 0, b4 = (lane & 16) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) acc[g][i] = (b3 ? acc[g + 4][i] : acc[g][i]) + __shfl_xor_sync(0xffffffffu, b3 ? acc[g][i] : acc[g + 4][i], 8);
        #pragma unroll
        for (int g = 0; g < 2; ++g) acc[g][i] = (b4 ? acc[g + 2][i] : acc[g][i]) + __shfl_xor_sync(0xffffffffu, b4 ? acc[g][i] : acc[g + 2][i], 16);
        #pragma unroll
        for (int g = 0; g < 2; ++g) smem[(warp * G + (b3 ? 4 : 0) + (b4 ? 2 : 0) + g) * 64 + c + i] = acc[g][i];
    }
    __syncthreads();
    for (int e = tid; e < G * 32; e += 32 * W) {
        const int g = e / 32, d = e % 32 * 2, row = first + g;
        if (row >= p.S_q) continue;
        float s0 = 0.0f, s1 = 0.0f, total = 0.0f;
        #pragma unroll
        for (int i = 0; i < W; ++i) {
            const float* a = smem + (i * G + g) * 64 + d;
            s0 += a[0];
            s1 += a[1];
            total += masses[i * G + g];
        }
        const float inv = 1.0f / fmaxf(total, 1e-20f);
        *reinterpret_cast<float2*>(Out + (base + row) * D + h * 64 + d) = make_float2(s0 * inv, s1 * inv);
    }
}

extern "C" __global__ void t5b_attn_self_rows(
    const float* __restrict__ QKV, const float* __restrict__ rel_bias_1d, const int* __restrict__ mask,
    float* __restrict__ Out, int rel_center, AttnParams p)
{
    const int h = (int)blockIdx.y, D = p.H * 64;
    const float* k = QKV + (size_t)blockIdx.z * p.S_q * 3 * D + D + h * 64;
    const float* rb = rel_bias_1d ? rel_bias_1d + (size_t)h * (2 * rel_center + 1) + rel_center : nullptr;
    t5b_attend_rows(QKV, 3 * D, [&](int t) { return k + (size_t)t * 3 * D; }, [&](int t) { return k + D + (size_t)t * 3 * D; },
                    mask ? mask + (size_t)blockIdx.z * p.S_k : nullptr,
                    [&](int row, int t) { return p.is_causal && t > row ? -INFINITY : rb && row < p.S_q ? rb[t - row] * 1.4426950408889634f : 0.0f; }, Out, p);
}

extern "C" __global__ void t5b_attn_cross_rows(
    const float* __restrict__ Q, const float* __restrict__ K_cache, const float* __restrict__ V_cache, const int* __restrict__ mask,
    float* __restrict__ Out, int kv_max, AttnParams p)
{
    const size_t base = ((size_t)blockIdx.z * p.H + blockIdx.y) * kv_max * 64;
    t5b_attend_rows(Q, p.H * 64, [&](int t) { return K_cache + base + (size_t)t * 64; }, [&](int t) { return V_cache + base + (size_t)t * 64; },
                    mask ? mask + (size_t)blockIdx.z * p.S_k : nullptr, [](int, int) { return 0.0f; }, Out, p);
}
#endif

// Keys of each sentence up to its last attended one, so that padding at the end is never read.
extern "C" __global__ void t5b_beam_lens(const int* __restrict__ enc_mask, int* __restrict__ lens, int S)
{
    __shared__ int part[8];
    const int b = (int)blockIdx.x, tid = (int)threadIdx.x;
    int last = 0;
    if (!enc_mask) last = S;
    else for (int i = tid; i < S; i += 256) if (enc_mask[(size_t)b * S + i]) last = i + 1;
    for (int s = 16; s > 0; s >>= 1) last = max(last, __shfl_xor_sync(0xffffffffu, last, s));
    if ((tid & 31) == 0) part[tid >> 5] = last;
    __syncthreads();
    if (tid == 0) {
        for (int i = 0; i < 8; ++i) last = max(last, part[i]);
        lens[b] = max(last, 1);
    }
}

struct BeamCandidate { float value; int token; };
__device__ __forceinline__ bool t5b_before(BeamCandidate a, BeamCandidate b) {
    return a.value > b.value || (a.value == b.value && a.token < b.token);
}
// The best candidate of the block: highest value, then lowest token, as torch.topk orders them.
__device__ __forceinline__ BeamCandidate t5b_block_best(BeamCandidate c, BeamCandidate* scratch) {
    const int tid = (int)threadIdx.x;
    for (int s = 16; s > 0; s >>= 1) {
        const BeamCandidate o = { __shfl_xor_sync(0xffffffffu, c.value, s), __shfl_xor_sync(0xffffffffu, c.token, s) };
        if (t5b_before(o, c)) c = o;
    }
    if ((tid & 31) == 0) scratch[tid >> 5] = c;
    __syncthreads();
    BeamCandidate best = scratch[0];
    for (int i = 1; i < 8; ++i) if (t5b_before(scratch[i], best)) best = scratch[i];
    __syncthreads();
    return best;
}
__device__ __forceinline__ float t5b_block_reduce(float x, bool maximum, float* scratch) {
    const int tid = (int)threadIdx.x;
    x = maximum ? warp_max(x) : warp_sum(x);
    if ((tid & 31) == 0) scratch[tid >> 5] = x;
    __syncthreads();
    float r = scratch[0];
    for (int i = 1; i < 8; ++i) r = maximum ? fmaxf(r, scratch[i]) : r + scratch[i];
    __syncthreads();
    return r;
}

// One block per (part of the vocabulary, row): maximum and sum of exp over all its logits, then its best `keep`
// that are not banned. Transformers bans tokens after log_softmax, so they stay in the sum.
// `bans`: rows + 1 offsets, then the tokens.
extern "C" __global__ void t5b_beam_score(
    const float* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ bans, float* __restrict__ parts,
    int rows, int V, int stride, int n_parts, int keep, float scale)
{
    __shared__ float values[kBeamChunk], scratch[8];
    __shared__ BeamCandidate best_scratch[8];
    const int tid = (int)threadIdx.x, part = (int)blockIdx.x, row = (int)blockIdx.y;
    const int begin = part * kBeamChunk, count = min(V - begin, kBeamChunk);
    const float* src = logits + (size_t)row * stride + begin;
    float peak = -INFINITY, sum = 0.0f;
    for (int i = tid; i < count; i += 256) {
        const float v = src[i] * scale + (bias ? bias[begin + i] : 0.0f);
        values[i] = v;
        peak = fmaxf(peak, v);
    }
    peak = t5b_block_reduce(peak, true, scratch);
    for (int i = tid; i < count; i += 256) sum += expf(values[i] - peak);
    sum = t5b_block_reduce(sum, false, scratch);
    for (int i = bans[row] + tid; i < bans[row + 1]; i += 256) {
        const int at = bans[rows + 1 + i] - begin;
        if (at >= 0 && at < count) values[at] = -INFINITY;
    }
    __syncthreads();
    float* out = parts + ((size_t)row * n_parts + part) * kBeamPartStride;
    if (tid == 0) { out[0] = peak; out[1] = sum; }
    BeamCandidate prev = { INFINITY, -1 };
    for (int k = 0; k < keep; ++k) {
        BeamCandidate best = { -INFINITY, V };
        for (int i = tid; i < count; i += 256) {
            const BeamCandidate c = { values[i], begin + i };
            if (t5b_before(prev, c) && t5b_before(c, best)) best = c;
        }
        best = t5b_block_best(best, best_scratch);
        if (tid == 0) { out[2 + 2 * k] = best.value; out[3 + 2 * k] = __int_as_float(best.token); }
        prev = best;
    }
}

// One block per row: the row's best `keep` pairs of log-probability and token. out: rows * keep values, then tokens.
extern "C" __global__ void t5b_beam_merge(
    const float* __restrict__ parts, float* __restrict__ out, int rows, int V, int n_parts, int keep)
{
    __shared__ float scratch[8];
    __shared__ BeamCandidate best_scratch[8];
    const int tid = (int)threadIdx.x, row = (int)blockIdx.x;
    const float* first = parts + (size_t)row * n_parts * kBeamPartStride;
    float peak = -INFINITY, sum = 0.0f;
    for (int i = tid; i < n_parts; i += 256) peak = fmaxf(peak, first[i * kBeamPartStride]);
    peak = t5b_block_reduce(peak, true, scratch);
    for (int i = tid; i < n_parts; i += 256) sum += first[i * kBeamPartStride + 1] * expf(first[i * kBeamPartStride] - peak);
    const float total = peak + logf(t5b_block_reduce(sum, false, scratch));
    int* tokens = reinterpret_cast<int*>(out + (size_t)rows * keep);
    BeamCandidate prev = { INFINITY, -1 };
    for (int k = 0; k < keep; ++k) {
        BeamCandidate best = { -INFINITY, V };
        for (int i = tid; i < n_parts * keep; i += 256) {
            const float* at = first + (i / keep) * kBeamPartStride + 2 + 2 * (i % keep);
            const BeamCandidate c = { at[0], __float_as_int(at[1]) };
            if (t5b_before(prev, c) && t5b_before(c, best)) best = c;
        }
        best = t5b_block_best(best, best_scratch);
        if (tid == 0) { out[(size_t)row * keep + k] = best.value - total; tokens[(size_t)row * keep + k] = best.token; }
        prev = best;
    }
}

// =========================================================================
// 9. Zero-Copy GPU Tensor Type Adapters (native PyTorch int64 / bool <-> int32)
// =========================================================================
extern "C" __global__ void t5b_copy_i64_to_i32(
    const long long* __restrict__ src, int* __restrict__ dst, int n)
{
    int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = (int)src[i];
    }
}

extern "C" __global__ void t5b_copy_u8_to_i32(
    const unsigned char* __restrict__ src, int* __restrict__ dst, int n)
{
    int stride = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += stride) {
        dst[i] = src[i] ? 1 : 0;
    }
}

extern "C" __global__ void t5b_copy_i32_to_i64(
    const int* __restrict__ src, long long* __restrict__ dst,
    int B, int src_stride, int copy_len)
{
    int total = B * copy_len;
    int stride = (int)(gridDim.x * blockDim.x);
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < total; idx += stride) {
        int b = idx / copy_len;
        int t = idx - b * copy_len;
        dst[idx] = (long long)src[(size_t)b * src_stride + t];
    }
}
