// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Text Encoder & Reranker Kernel Suite (tf_text_enc_cuda.cuh)
// Zero PyTorch / Transformers / ONNX / TensorRT — NVRTC SM 8.0+ Ampere CUDA only.
//
// Compile-time specialization macros (passed via NVRTC -D flags per model):
//   TE_POS_MODE            : 0=ABS, 1=MPNET, 2=ROPE
//   TE_HAS_QKV_BIAS        : 0 or 1
//   TE_ATTN_FUSES_QKV_BIAS : 0 or 1 (1 iff pos_mode != ROPE && has_qkv_bias && !qk_norm && !v_norm)
//   TE_ACT_TYPE            : 0=GELU_EXACT, 1=GELU_TANH, 2=SILU
//   TE_HEAD_ACT_TYPE       : 0=GELU_EXACT, 1=GELU_TANH, 2=SILU
//   TE_HAS_O_BIAS          : 0 or 1
//   TE_HAS_FC1_BIAS        : 0 or 1
//   TE_HAS_FC2_BIAS        : 0 or 1
//   TE_HAS_POS_EMB         : 0 or 1
//   TE_HAS_TT_EMB          : 0 or 1
//   TE_NORM_TYPE           : 0=LayerNorm, 1=RMSNorm
//   TE_HAS_NORM_BIAS       : 0 or 1 (LayerNorm affine bias)
//   TE_RMSNORM_ADD_ONE     : 0 or 1 (Gemma-style (1 + w) RMSNorm)
//   TE_EMB_NORM            : 0 or 1
//   TE_QK_NORM             : 0 or 1 (per-head Q/K RMSNorm)
//   TE_V_NORM              : 0 or 1 (unit-weight per-head V RMSNorm)
//   TE_HAS_SOFTCAP         : 0 or 1 (attention logit tanh softcap)
//   TE_HAS_CLS_DENSE_BIAS  : 0 or 1 (ModernBERT head.dense bias)

#include "tf_cuda_common.cuh"

#ifndef TE_POS_MODE
#define TE_POS_MODE 0
#endif
#ifndef TE_HAS_QKV_BIAS
#define TE_HAS_QKV_BIAS 1
#endif
#ifndef TE_ATTN_FUSES_QKV_BIAS
#define TE_ATTN_FUSES_QKV_BIAS 1
#endif
#ifndef TE_TWO_INPUTS
#define TE_TWO_INPUTS 0  // 1: some products read their activations as two FP16 halves (see te_put_rest)
#endif
#ifndef TE_FINE_WEIGHTS
#define TE_FINE_WEIGHTS 0  // 1: some of these products read their weights in the same way, and so do the embeddings
#endif
#ifndef TE_ACT_TYPE
#define TE_ACT_TYPE 0
#endif
#ifndef TE_TOKEN_OUTPUT
#define TE_TOKEN_OUTPUT 0
#endif
#ifndef TE_DEBERTA_HEAD
#define TE_DEBERTA_HEAD 0
#endif
#ifndef TE_EMBED_TOKEN_DROPOUT
#define TE_EMBED_TOKEN_DROPOUT 0
#endif
#ifndef TE_HEAD_ACT_TYPE
#define TE_HEAD_ACT_TYPE TE_ACT_TYPE
#endif
#ifndef TE_HAS_O_BIAS
#define TE_HAS_O_BIAS 1
#endif
#ifndef TE_HAS_FC1_BIAS
#define TE_HAS_FC1_BIAS 1
#endif
#ifndef TE_HAS_FC2_BIAS
#define TE_HAS_FC2_BIAS 1
#endif
#ifndef TE_HAS_POS_EMB
#define TE_HAS_POS_EMB 1
#endif
#ifndef TE_HAS_TT_EMB
#define TE_HAS_TT_EMB 1
#endif
#ifndef TE_NORM_TYPE
#define TE_NORM_TYPE 0
#endif
#ifndef TE_HAS_NORM_BIAS
#define TE_HAS_NORM_BIAS 1
#endif
#ifndef TE_RMSNORM_ADD_ONE
#define TE_RMSNORM_ADD_ONE 0
#endif
#ifndef TE_EMB_NORM
#define TE_EMB_NORM 1
#endif
#ifndef TE_QK_NORM
#define TE_QK_NORM 0
#endif
#ifndef TE_V_NORM
#define TE_V_NORM 0
#endif
#ifndef TE_HAS_SOFTCAP
#define TE_HAS_SOFTCAP 0
#endif
#ifndef TE_HAS_CLS_DENSE_BIAS
#define TE_HAS_CLS_DENSE_BIAS 1
#endif

// =========================================================================
// Device Helpers (delegating to unified tf_cuda_common.cuh)
// =========================================================================
struct TextEncDynParams {
    int M_active;
    int B;
    int total_q_tiles;
    int l2_norm;
};

__device__ __forceinline__ float warp_sum_f32(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ uint32_t pack_h2_u32(__half lo, __half hi) { return tf_pack_h2_u32(lo, hi); }
__device__ __forceinline__ uint32_t pack_f2_to_h2_u32(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ void unpack_h4_to_f4(uint2 raw, float4& out) { out = tf_unpack_half4_u2(raw); }
__device__ __forceinline__ uint2 pack_f4_to_h4(float4 v) { return tf_pack_float4_u2(v); }

#if TF_HAS_MMA_SM75
__device__ __forceinline__ void mma_m16n8k16_f32(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1)
{
    tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3]);
}
#endif

__device__ __forceinline__ float te_tanh_safe(float x) {
    if ((__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u) return x;
    return tf_tanhf(x);
}

// GELU through the same erf approximation as tf_geluf, without its division and its branch: both keep the compiler from
// interleaving neighbouring values. The hardware reciprocal is exact to one unit in the last place, and for large |x|
// the exponential reaches zero by itself.
__device__ __forceinline__ float te_geluf(float x) {
    const float u = x * 0.7071067811865475244f, a = fabsf(u);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(a, 0.3275911f, 1.0f)));
    const float p = r * fmaf(r, fmaf(r, fmaf(r, fmaf(r, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    // 1 + erf(u) is 2 - q for u >= 0 and q below, with q = p * exp(-u * u).
    const float q = p * tf_ex2_ftz(-1.4426950408889634f * a * a);
    return 0.5f * x * (x < 0.0f ? q : 2.0f - q);
}

// FP16 keeps 11 bits of a value. Where that is too few for the next product, `to` takes what the rounding of v lost, and
// the product adds W * high and W * rest in FP32: 22 bits for one more product and no FP32 tensor cores.
__device__ __forceinline__ void te_put_rest(uint2* to, float4 v, uint2 rounded) {
    float4 r;
    unpack_h4_to_f4(rounded, r);
    *to = pack_f4_to_h4(make_float4(v.x - r.x, v.y - r.y, v.z - r.z, v.w - r.w));
}

template <int ACT_ID>
__device__ __forceinline__ float te_act_t(float x) {
    if constexpr (ACT_ID == 3) return fmaxf(x, 0.0f);
    else if constexpr (ACT_ID == 2) return tf_siluf(x);
    else if constexpr (ACT_ID == 1) return tf_gelu_tanhf(x);
    else return te_geluf(x);
}

__device__ __forceinline__ float te_act(float x) { return te_act_t<TE_ACT_TYPE>(x); }
__device__ __forceinline__ float te_head_act(float x) { return te_act_t<TE_HEAD_ACT_TYPE>(x); }

__device__ __forceinline__ float4 te_apply_norm_vec(
    float4 v, float mean, float inv, float4 lw, float4 lb)
{
#if TE_NORM_TYPE == 1
#if TE_RMSNORM_ADD_ONE
    lw.x += 1.0f; lw.y += 1.0f; lw.z += 1.0f; lw.w += 1.0f;
#endif
    (void)mean; (void)lb;
    return make_float4(v.x * inv * lw.x, v.y * inv * lw.y, v.z * inv * lw.z, v.w * inv * lw.w);
#else
    float4 y = make_float4(
        fmaf(v.x, inv, -mean * inv) * lw.x,
        fmaf(v.y, inv, -mean * inv) * lw.y,
        fmaf(v.z, inv, -mean * inv) * lw.z,
        fmaf(v.w, inv, -mean * inv) * lw.w);
#if TE_HAS_NORM_BIAS
    y.x += lb.x; y.y += lb.y; y.z += lb.z; y.w += lb.w;
#else
    (void)lb;
#endif
    return y;
#endif
}

__device__ __forceinline__ float4 te_apply_rms_vec(float4 v, float inv, float4 lw) {
#if TE_RMSNORM_ADD_ONE
    lw.x += 1.0f; lw.y += 1.0f; lw.z += 1.0f; lw.w += 1.0f;
#endif
    return make_float4(v.x * inv * lw.x, v.y * inv * lw.y, v.z * inv * lw.z, v.w * inv * lw.w);
}

// =========================================================================
// 1. Unpadded Embedding Lookup (+ optional scale + optional Norm) -> res (fp32) & xnorm (fp16)
//    Grid: (M_bucket, 1, 1), Block: (ln_tpg, 1, 1)
// =========================================================================
#if TE_EMBED_TOKEN_DROPOUT
extern "C" __global__ void te_token_dropout_scales(
    const int* ids, const int* cu, int* scales, const TextEncDynParams* dyn, int mask_id)
{
    const int b = (int)blockIdx.x;
    if (b >= dyn->B) return;
    const int lane = (int)threadIdx.x;
    const int start = cu[b], end = cu[b + 1];
    float ordinary = 0.0f;
    for (int i = start + lane; i < end; i += 32) ordinary += ids[i] != mask_id;
    ordinary = warp_sum_f32(ordinary);
    const float weight = ordinary ? 0.88f * (end - start) / ordinary : __int_as_float(0x7fc00000);
    for (int i = start + lane; i < end; i += 32)
        scales[i] = __float_as_int(ordinary && ids[i] == mask_id ? 0.0f : weight);
}
#endif

// Four values of an embedding, with what FP16 lost of them where a second table has that, `rest` further on.
__device__ __forceinline__ void te_embedding(float4& v, const uint2* at, size_t rest) {
    unpack_h4_to_f4(*at, v);
#if TE_FINE_WEIGHTS
    float4 r;
    unpack_h4_to_f4(at[rest], r);
    v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
#else
    (void)rest;
#endif
}

extern "C" __global__ void te_embed_ln_f16(
    const int* __restrict__ input_ids,
    const int* __restrict__ tok_pos,
    const int* __restrict__ tok_type_ids,
    const __half* __restrict__ word_emb,
    const __half* __restrict__ pos_emb,
    const __half* __restrict__ tt_emb,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float* __restrict__ res_out,
    __half* __restrict__ xnorm_out,
    const TextEncDynParams* __restrict__ dyn,
    int M_bucket, int D, int vocab_size, int max_pos, int type_vocab_size, int pos_offset,
    float eps, float emb_scale)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (row >= M_bucket) return;

    int D4 = D >> 2;
    if (row >= dyn->M_active) {
        // Zero padded tail rows in xnorm so cuBLASLt GEMM never sees NaN/garbage
        uint2* y4 = reinterpret_cast<uint2*>(xnorm_out) + (size_t)row * D4;
        uint2 z = make_uint2(0, 0);
        for (int i = tid; i < D4; i += tpg) {
            y4[i] = z;
            if (TE_TWO_INPUTS) y4[(size_t)M_bucket * D4 + i] = z;
        }
        return;
    }

#if TE_EMBED_TOKEN_DROPOUT
    emb_scale = __int_as_float(tok_type_ids[row]);
#endif
    int wid = input_ids[row];
    wid = wid < 0 ? 0 : (wid >= vocab_size ? vocab_size - 1 : wid);
#if TE_HAS_POS_EMB
    int pid = tok_pos[row] + pos_offset;
    pid = pid < 0 ? 0 : (pid >= max_pos ? max_pos - 1 : pid);
    const uint2* p4 = reinterpret_cast<const uint2*>(pos_emb) + (size_t)pid * D4;
#else
    (void)tok_pos; (void)pos_emb; (void)max_pos; (void)pos_offset;
#endif
#if TE_HAS_TT_EMB
    int ttid = (type_vocab_size > 1) ? tok_type_ids[row] : 0;
    ttid = ttid < 0 ? 0 : (ttid >= type_vocab_size ? type_vocab_size - 1 : ttid);
    const uint2* t4 = reinterpret_cast<const uint2*>(tt_emb) + (size_t)ttid * D4;
    const size_t t_rest = (size_t)type_vocab_size * D4;
#else
    (void)tok_type_ids; (void)tt_emb; (void)type_vocab_size;
#endif
    const uint2* w4 = reinterpret_cast<const uint2*>(word_emb) + (size_t)wid * D4;
    const size_t w_rest = (size_t)vocab_size * D4;
    float4* r4 = reinterpret_cast<float4*>(res_out) + (size_t)row * D4;
    uint2* y4  = reinterpret_cast<uint2*>(xnorm_out) + (size_t)row * D4;

#if !TE_EMB_NORM
    (void)ln_w; (void)ln_b; (void)eps;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        te_embedding(v, w4 + i, w_rest);
#if TE_HAS_POS_EMB
        { float4 pv; unpack_h4_to_f4(p4[i], pv); v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w; }
#endif
#if TE_HAS_TT_EMB
        { float4 tv; te_embedding(tv, t4 + i, t_rest); v.x += tv.x; v.y += tv.y; v.z += tv.z; v.w += tv.w; }
#endif
        v.x *= emb_scale; v.y *= emb_scale; v.z *= emb_scale; v.w *= emb_scale;
        r4[i] = v;
        y4[i] = pack_f4_to_h4(v);
    }
#else
    const float shift = TE_NORM_TYPE == 0 ? (emb_scale * (__half2float(word_emb[(size_t)wid * D])
#if TE_HAS_POS_EMB
        + __half2float(pos_emb[(size_t)pid * D])
#endif
#if TE_HAS_TT_EMB
        + __half2float(tt_emb[(size_t)ttid * D])
#endif
        )) : 0.0f;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        te_embedding(v, w4 + i, w_rest);
#if TE_HAS_POS_EMB
        {
            float4 pv;
            unpack_h4_to_f4(p4[i], pv);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
        }
#endif
#if TE_HAS_TT_EMB
        {
            float4 tv;
            te_embedding(tv, t4 + i, t_rest);
            v.x += tv.x; v.y += tv.y; v.z += tv.z; v.w += tv.w;
        }
#endif
        v.x *= emb_scale; v.y *= emb_scale; v.z *= emb_scale; v.w *= emb_scale;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum  += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_sum2[16];
    __shared__ float s_mean;
    __shared__ float s_inv;

    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    int w_id = tid >> 5;
    if ((tid & 31) == 0) { s_sum[w_id] = sum; s_sum2[w_id] = sum2; }
    __syncthreads();

    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
#if TE_NORM_TYPE == 1
        s_mean = 0.0f;
        s_inv = rsqrtf(ts2 / (float)D + eps);
#else
        float mean = ts / (float)D;
        float var = fmaxf(ts2 / (float)D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + eps);
#endif
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
#else
    (void)ln_b;
#endif

    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            te_embedding(v, w4 + i, w_rest);
#if TE_HAS_POS_EMB
            { float4 pv; unpack_h4_to_f4(p4[i], pv); v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w; }
#endif
#if TE_HAS_TT_EMB
            { float4 tv; te_embedding(tv, t4 + i, t_rest); v.x += tv.x; v.y += tv.y; v.z += tv.z; v.w += tv.w; }
#endif
            v.x *= emb_scale; v.y *= emb_scale; v.z *= emb_scale; v.w *= emb_scale;
        }
        idx++;
        float4 lw = lnw4[i];
        float4 lb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
        lb = lnb4[i];
#endif
        float4 y = te_apply_norm_vec(make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift), mean, inv, lw, lb);
        r4[i] = y;
        const uint2 high = pack_f4_to_h4(y);
        y4[i] = high;
        if (TE_TWO_INPUTS) te_put_rest(y4 + (size_t)M_bucket * D4 + i, y, high);
    }
#endif
}

// =========================================================================
// 2. Unified In-Place QKV Prep: Optional Bias + Optional Q/K/(V) RMSNorm + RoPE
//    Supports MHA and GQA for Dh in {32, 64, 128, 256, 512}!
//    Grid: (M_bucket, num_qkv_heads, 1), Block: (max(32, Dh/2), 1, 1); only x has room for every token of a large batch
// =========================================================================
extern "C" __global__ void te_qkv_prep_f16(
    __half* __restrict__ QKV,
    const float* __restrict__ qkv_b,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ tok_pos,
    const float* __restrict__ inv_frq,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, int Dh, float eps)
{
    int head_idx = (int)blockIdx.y;
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;

    int total_heads = H + 2 * H_kv;
    if (head_idx >= total_heads) return;

    int q_dim = H * Dh;
    int kv_dim = H_kv * Dh;
    int stride_qkv = q_dim + 2 * kv_dim;
    int half_dh = Dh >> 1;
    int tid = (int)threadIdx.x;

    bool is_q = (head_idx < H);
    bool is_k = (!is_q && head_idx < H + H_kv);

    int col_off = is_q ? (head_idx * Dh)
                       : (is_k ? (q_dim + (head_idx - H) * Dh)
                               : (q_dim + kv_dim + (head_idx - H - H_kv) * Dh));
    size_t row_off = (size_t)row * (size_t)stride_qkv + (size_t)col_off;

    float v0 = 0.0f, v1 = 0.0f;
    if (tid < half_dh) {
        v0 = __half2float(QKV[row_off + tid]);
        v1 = __half2float(QKV[row_off + tid + half_dh]);
#if TE_HAS_QKV_BIAS
        v0 += qkv_b[col_off + tid];
        v1 += qkv_b[col_off + tid + half_dh];
#else
        (void)qkv_b;
#endif
    }

#if TE_QK_NORM || TE_V_NORM
    bool is_v_norm = (!is_q && !is_k);
    bool do_norm = (!is_v_norm && (TE_QK_NORM != 0)) || (is_v_norm && (TE_V_NORM != 0));
    if (do_norm) {
        int tpg = (int)blockDim.x;
        float sq = (tid < half_dh) ? (v0 * v0 + v1 * v1) : 0.0f;
        sq = warp_sum_f32(sq);
        __shared__ float s_sum[16];
        __shared__ float s_inv;
        int wid = tid >> 5;
        if ((tid & 31) == 0) s_sum[wid] = sq;
        __syncthreads();
        if (tid == 0) {
            int nw = tpg >> 5;
            float tot = 0.0f;
            for (int j = 0; j < nw; ++j) tot += s_sum[j];
            s_inv = rsqrtf(tot / (float)Dh + eps);
        }
        __syncthreads();
        float inv = s_inv;
        if (tid < half_dh) {
            if (!is_v_norm) {
                const float* nw = is_q ? (q_norm_w + head_idx * Dh)
                                       : (k_norm_w + (head_idx - H) * Dh);
                float w0 = nw[tid] + (TE_RMSNORM_ADD_ONE ? 1.0f : 0.0f);
                float w1 = nw[tid + half_dh] + (TE_RMSNORM_ADD_ONE ? 1.0f : 0.0f);
                v0 = v0 * inv * w0;
                v1 = v1 * inv * w1;
            } else {
                v0 *= inv;
                v1 *= inv;
            }
        }
    }
#else
    (void)q_norm_w; (void)k_norm_w; (void)eps;
#endif

#if TE_POS_MODE == 2
    if ((is_q || is_k) && tid < half_dh) {
        int pos = tok_pos[row];
        float angle = (float)pos * inv_frq[tid];
        float sn, cs;
        __sincosf(angle, &sn, &cs);
        float r0 = v0 * cs - v1 * sn;
        float r1 = v1 * cs + v0 * sn;
        v0 = r0;
        v1 = r1;
    }
#else
    (void)tok_pos; (void)inv_frq;
#endif

    if (tid < half_dh) {
        QKV[row_off + tid]           = __float2half_rn(v0);
        QKV[row_off + tid + half_dh] = __float2half_rn(v1);
    }
#if TE_HAS_QKV_BIAS
    if ((Dh & 1) && tid == 0) {
        const int tail = Dh - 1;
        QKV[row_off + tail] = __float2half_rn(__half2float(QKV[row_off + tail]) + qkv_b[col_off + tail]);
    }
#endif
}

// Legacy fast MHA-only RoPE kernel (kept for zero-overhead on MHA Dh=32/64 without QK-norm)
extern "C" __global__ void te_qkv_bias_rope_f16(
    __half* __restrict__ QKV,
    const float* __restrict__ qkv_b,
    const int* __restrict__ tok_pos,
    const float* __restrict__ inv_frq,
    const TextEncDynParams* __restrict__ dyn,
    int H, int Dh)
{
    int half_dh = Dh >> 1;
    int i = (int)threadIdx.x;
    int h = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int row = (int)blockIdx.x;
    if (i >= half_dh || h >= H || row >= dyn->M_active) return;

    int pos = tok_pos[row];
    float angle = (float)pos * inv_frq[i];
    float sn, cs;
    __sincosf(angle, &sn, &cs);

    int D = H * Dh;
    int col0 = h * Dh + i;
    int col1 = col0 + half_dh;
    size_t row_base = (size_t)row * (size_t)(3 * D);

    float q0 = __half2float(QKV[row_base + col0]);
    float q1 = __half2float(QKV[row_base + col1]);
#if TE_HAS_QKV_BIAS
    q0 += qkv_b[col0];
    q1 += qkv_b[col1];
#else
    (void)qkv_b;
#endif
    QKV[row_base + col0] = __float2half_rn(q0 * cs - q1 * sn);
    QKV[row_base + col1] = __float2half_rn(q1 * cs + q0 * sn);

    size_t kbase = row_base + (size_t)D;
    float k0 = __half2float(QKV[kbase + col0]);
    float k1 = __half2float(QKV[kbase + col1]);
#if TE_HAS_QKV_BIAS
    k0 += qkv_b[D + col0];
    k1 += qkv_b[D + col1];
#endif
    QKV[kbase + col0] = __float2half_rn(k0 * cs - k1 * sn);
    QKV[kbase + col1] = __float2half_rn(k1 * cs + k0 * sn);

#if TE_HAS_QKV_BIAS
    size_t vbase = row_base + (size_t)(2 * D);
    QKV[vbase + col0] = __float2half_rn(__half2float(QKV[vbase + col0]) + qkv_b[2 * D + col0]);
    QKV[vbase + col1] = __float2half_rn(__half2float(QKV[vbase + col1]) + qkv_b[2 * D + col1]);
#endif
}

#if TE_TWO_INPUTS && TE_POS_MODE == 2
// The same for a QKV in two halves, the second ones lo_rows rows further on.
extern "C" __global__ void te_qkv_bias_rope_two_f16(
    __half* __restrict__ QKV, const float* __restrict__ qkv_b, const int* __restrict__ tok_pos, const float* __restrict__ inv_frq,
    const TextEncDynParams* __restrict__ dyn, int H, int Dh, int lo_rows)
{
    const int half_dh = Dh >> 1, i = (int)threadIdx.x, h = (int)(blockIdx.y * blockDim.y + threadIdx.y), row = (int)blockIdx.x;
    if (i >= half_dh || h >= H || row >= dyn->M_active) return;
    float sn, cs;
    __sincosf((float)tok_pos[row] * inv_frq[i], &sn, &cs);
    const size_t rest = (size_t)lo_rows * 3 * H * Dh;
    #pragma unroll
    for (int part = 0; part < 3; ++part) {
        const int col = (part * H + h) * Dh + i;
        __half* at = QKV + (size_t)row * (3 * H * Dh) + col;
        float a = __half2float(at[0]) + __half2float(at[rest]), b = __half2float(at[half_dh]) + __half2float(at[rest + half_dh]);
#if TE_HAS_QKV_BIAS
        a += qkv_b[col];
        b += qkv_b[col + half_dh];
#else
        (void)qkv_b;
#endif
        if (part < 2) {
            const float turned = a * cs - b * sn;
            b = b * cs + a * sn;
            a = turned;
        }
        const __half ha = __float2half_rn(a), hb = __float2half_rn(b);
        at[0] = ha;
        at[half_dh] = hb;
        at[rest] = __float2half_rn(a - __half2float(ha));
        at[rest + half_dh] = __float2half_rn(b - __half2float(hb));
    }
}
#endif

// Helper: add float4 bias (2x float4) + optional scale onto 8 packed halfs (uint4)
__device__ __forceinline__ uint4 add_bias_scale_h8(uint4 raw, float4 b0, float4 b1, float scale) {
    __half2* ph = reinterpret_cast<__half2*>(&raw);
    float2 f0 = __half22float2(ph[0]);
    float2 f1 = __half22float2(ph[1]);
    float2 f2 = __half22float2(ph[2]);
    float2 f3 = __half22float2(ph[3]);
    ph[0] = __floats2half2_rn((f0.x + b0.x) * scale, (f0.y + b0.y) * scale);
    ph[1] = __floats2half2_rn((f1.x + b0.z) * scale, (f1.y + b0.w) * scale);
    ph[2] = __floats2half2_rn((f2.x + b1.x) * scale, (f2.y + b1.y) * scale);
    ph[3] = __floats2half2_rn((f3.x + b1.z) * scale, (f3.y + b1.w) * scale);
    return raw;
}

__device__ __forceinline__ uint4 scale_h8(uint4 raw, float scale) {
    __half2* ph = reinterpret_cast<__half2*>(&raw);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(ph[k]);
        ph[k] = __floats2half2_rn(f.x * scale, f.y * scale);
    }
    return raw;
}

__device__ __forceinline__ uint4 add_bias_h8(uint4 raw, float4 b0, float4 b1) {
    __half2* ph = reinterpret_cast<__half2*>(&raw);
    float2 f0 = __half22float2(ph[0]);
    float2 f1 = __half22float2(ph[1]);
    float2 f2 = __half22float2(ph[2]);
    float2 f3 = __half22float2(ph[3]);
    ph[0] = __floats2half2_rn(f0.x + b0.x, f0.y + b0.y);
    ph[1] = __floats2half2_rn(f1.x + b0.z, f1.y + b0.w);
    ph[2] = __floats2half2_rn(f2.x + b1.x, f2.y + b1.y);
    ph[3] = __floats2half2_rn(f3.x + b1.z, f3.y + b1.w);
    return raw;
}

__device__ __forceinline__ float te_apply_softcap(float s, float cap_log2) {
#if TE_HAS_SOFTCAP
    return cap_log2 * te_tanh_safe(s);
#else
    (void)cap_log2;
    return s;
#endif
}

// =========================================================================
__device__ __forceinline__ float te_softmax_weight(float score, float maximum) {
#if TE_HAS_SOFTCAP
    if ((__float_as_uint(score) & 0x7fffffffu) > 0x7f800000u) return score;
#endif
    return score > -INFINITY ? tf_ex2_ftz(fmaxf(score - maximum, -115.0f)) : 0.0f;
}

#if TE_POS_MODE == 1
__device__ __forceinline__ void te_add_mpnet_bias(
    float (&s_acc)[4][4], const float* sRel, const unsigned char* sLut,
    const int* positions, int seq_start, int S, int qr0, int qr1, int k0, int t)
{
    const int* pos = positions ? positions + seq_start : nullptr;
    const int q0_pos = pos ? pos[min(qr0, S - 1)] : qr0;
    const int q1_pos = pos ? pos[min(qr1, S - 1)] : qr1;
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int kp0 = k0 + n * 8 + 2 * t;
        const int kp1 = kp0 + 1;
        const int k0_pos = pos ? pos[min(kp0, S - 1)] : kp0;
        const int k1_pos = pos ? pos[min(kp1, S - 1)] : kp1;
        s_acc[n][0] += sRel[sLut[128 + max(-128, min(128, k0_pos - q0_pos))]];
        s_acc[n][1] += sRel[sLut[128 + max(-128, min(128, k1_pos - q0_pos))]];
        s_acc[n][2] += sRel[sLut[128 + max(-128, min(128, k0_pos - q1_pos))]];
        s_acc[n][3] += sRel[sLut[128 + max(-128, min(128, k1_pos - q1_pos))]];
    }
}
#endif

// 3a. Unpadded Ampere Tensor-Core FlashAttention-2 (Dh = 64, GQA + Sliding Window + Softcap!)
//     Grid: (tiles_bucket, H, 1), Block: (64, 1, 1) -> 2 warps, BQ=32, BK=32
// =========================================================================
#ifndef TE_FA_BQ
#define TE_FA_BQ 32
#endif

extern "C" __global__ void te_flash_attn2_hd64(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    constexpr int BQ = TE_FA_BQ;
    constexpr int THREADS = (BQ == 64) ? 128 : 64;
    constexpr int KV_ROW_STRIDE = THREADS / 8;
    constexpr int Q_STEPS = BQ / KV_ROW_STRIDE;
    constexpr int KV_STEPS = 32 / KV_ROW_STRIDE;

    int t_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (t_idx >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[t_idx];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * BQ;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2; // 0..7
    int t = lane & 3;  // 0..3

    int kh = h / (H / H_kv);
    int q_dim = H * 64;
    int kv_dim = H_kv * 64;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 64;
    int k_off = q_dim + kh * 64;
    int v_off = q_dim + kv_dim + kh * 64;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 72;
#if !TE_ATTN_FUSES_QKV_BIAS
    __shared__ __align__(16) __half tiles[2][2][32 * K_STRIDE];
    __half* sQ = &tiles[0][0][0];
#else
    __shared__ __align__(16) __half sQ_buf[BQ * K_STRIDE];
    __shared__ __align__(16) __half sK_buf[32 * K_STRIDE];
    __shared__ __align__(16) __half sV_buf[32 * K_STRIDE];
    __half* sQ = sQ_buf;
#endif
#if TE_POS_MODE == 1
    __shared__ float sRel[32];
    __shared__ unsigned char sLut[260];
#else
    (void)rel_pos_bias; (void)rel_lut;
#endif

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

#if TE_POS_MODE == 1
    if (tid < 32) sRel[tid] = rel_pos_bias[tid * H + h] * LOG2E;
    for (int i = tid; i < 257; i += THREADS) sLut[i] = rel_lut[i];
#endif

    int my_c8 = (tid & 7) << 3;
    int my_r0 = tid >> 3;

#if TE_ATTN_FUSES_QKV_BIAS
    float4 bq0 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8);
    float4 bq1 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8 + 4);
    float4 bk0 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8);
    float4 bk1 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8 + 4);
    float4 bv0 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8);
    float4 bv1 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8 + 4);
#else
    (void)qkv_bias;
#endif

    // 1. Load Q[q0..q0+BQ-1] into sQ -> q_reg[4][4] via ldmatrix.x4
    #pragma unroll
    for (int step = 0; step < Q_STEPS; ++step) {
        int r = my_r0 + step * KV_ROW_STRIDE;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
#if TE_ATTN_FUSES_QKV_BIAS
            qv = add_bias_scale_h8(qv, bq0, bq1, q_scale);
#else
            qv = scale_h8(qv, q_scale);
#endif
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncthreads();

    uint32_t q_reg[4][4];
    int wr = warp_id * 16;
    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        tf_ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                       sQ + (wr + a_ld_row) * K_STRIDE + kk * 16 + a_ld_col);
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int qr0 = q0 + wr + g;
    int qr1 = qr0 + 8;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    int q_end = min(q0 + BQ, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~31) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

#if !TE_ATTN_FUSES_QKV_BIAS
    auto fetch_kv = [&](int tile_k0, int slot) {
        #pragma unroll
        for (int step = 0; step < KV_STEPS; ++step) {
            int r = my_r0 + step * KV_ROW_STRIDE;
            int gk = tile_k0 + r;
            bool valid = (gk < S_kv);
            int gk_s = valid ? gk : max(S_kv - 1, 0);
            size_t row_off = b_qkv_base + (size_t)gk_s * stride_qkv + my_c8;
            tf_cp_async_16_zero(tiles[slot][0] + r * K_STRIDE + my_c8, QKV + row_off + k_off, valid);
            tf_cp_async_16_zero(tiles[slot][1] + r * K_STRIDE + my_c8, QKV + row_off + v_off, valid);
        }
        tf_cp_async_commit();
    };
    if (k_start < k_end) fetch_kv(k_start, 0);
#endif

    for (int k0 = k_start, tile_idx = 0; k0 < k_end; k0 += 32, ++tile_idx) {
        bool full_tile = (k0 + 32 <= S_kv);
        bool win_interior = (half_win <= 0) ||
                            (((q0 + (BQ - 1)) - k0 <= half_win) && ((k0 + 31) - q0 <= half_win));
        bool mask_free = full_tile && win_interior;

#if !TE_ATTN_FUSES_QKV_BIAS
        int cur = tile_idx & 1;
        if (k0 + 32 < k_end) {
            fetch_kv(k0 + 32, cur ^ 1);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();
        const __half* sK = tiles[cur][0];
        const __half* sV = tiles[cur][1];
#else
        #pragma unroll
        for (int step = 0; step < KV_STEPS; ++step) {
            int r = my_r0 + step * KV_ROW_STRIDE;
            int gk = k0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (full_tile || gk < S_kv) {
                size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + my_c8;
                kv = *reinterpret_cast<const uint4*>(QKV + row_off + k_off);
                vv = *reinterpret_cast<const uint4*>(QKV + row_off + v_off);
                kv = add_bias_h8(kv, bk0, bk1);
                vv = add_bias_h8(vv, bv0, bv1);
            }
            *reinterpret_cast<uint4*>(sK_buf + r * K_STRIDE + my_c8) = kv;
            *reinterpret_cast<uint4*>(sV_buf + r * K_STRIDE + my_c8) = vv;
        }
        __syncthreads();
        const __half* sK = sK_buf;
        const __half* sV = sV_buf;
#endif

        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32(s_acc[n], q_reg[kk], b0, b1);
            }
        }

#if TE_HAS_SOFTCAP
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
            s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
            s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
            s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
        }
#endif

#if TE_POS_MODE == 1
        te_add_mpnet_bias(s_acc, sRel, sLut, positions, seq_start, S_kv, qr0, qr1, k0, t);
#endif
        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (mask_free) {
            m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                           fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                           fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                bool ok00 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr0) <= half_win);
                bool ok01 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr1) <= half_win);
                bool ok10 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr0) <= half_win);
                bool ok11 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr1) <= half_win);
                if (!ok00) s_acc[n][0] = -INFINITY;
                if (!ok10) s_acc[n][1] = -INFINITY;
                if (!ok01) s_acc[n][2] = -INFINITY;
                if (!ok11) s_acc[n][3] = -INFINITY;
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }

        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

        if (m_blk0 > m_i0) {
            if (m_i0 > -INFINITY) {
                float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l_i0 *= a0;
            }
            m_i0 = m_blk0;
        }
        if (m_blk1 > m_i1) {
            if (m_i1 > -INFINITY) {
                float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l_i1 *= a1;
            }
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float p0 = te_softmax_weight(s_acc[n][0], m_i0);
            float p1 = te_softmax_weight(s_acc[n][1], m_i0);
            float p2 = te_softmax_weight(s_acc[n][2], m_i1);
            float p3 = te_softmax_weight(s_acc[n][3], m_i1);
            l_blk0 += p0 + p1;
            l_blk1 += p2 + p3;
            p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
            p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
        l_i0 += l_blk0; l_i1 += l_blk1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int oc = j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// =========================================================================
// 3a-sm. Small-M (M <= 256) 1-Warp BQ=16 FlashAttention-2 (Dh = 64 & Dh = 32)
//        Grid: (tiles_bucket * 4, H, 1), Block: (32, 1, 1) -> ZERO __syncthreads()!
//        Saturates all 82 SMs at B=1, S=128 (96-128 CTAs vs 24-32 CTAs with BQ=64).
// =========================================================================
extern "C" __global__ __launch_bounds__(32, 4) void te_flash_attn2_hd64_bq16(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    int base_t = (int)blockIdx.x >> 2;
    int sub_q  = (int)blockIdx.x & 3;
    int h = (int)blockIdx.y;
    if (base_t >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[base_t];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * 64 + sub_q * 16;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int lane = (int)threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int kh = h / (H / H_kv);
    int q_dim = H * 64;
    int kv_dim = H_kv * 64;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 64;
    int k_off = q_dim + kh * 64;
    int v_off = q_dim + kv_dim + kh * 64;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 72;
#if !TE_ATTN_FUSES_QKV_BIAS
    __shared__ __align__(16) __half tiles[2][2][32 * K_STRIDE];
    __half* sQ = &tiles[0][0][0];
#else
    __shared__ __align__(16) __half sQ_buf[16 * K_STRIDE];
    __shared__ __align__(16) __half sK_buf[32 * K_STRIDE];
    __shared__ __align__(16) __half sV_buf[32 * K_STRIDE];
    __half* sQ = sQ_buf;
#endif
#if TE_POS_MODE == 1
    __shared__ float sRel[32];
    __shared__ unsigned char sLut[260];
#else
    (void)rel_pos_bias; (void)rel_lut;
#endif

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

#if TE_POS_MODE == 1
    sRel[lane] = rel_pos_bias[lane * H + h] * LOG2E;
    for (int i = lane; i < 257; i += 32) sLut[i] = rel_lut[i];
#endif

    int my_c8 = (lane & 7) << 3;
    int my_r0 = lane >> 3; // 0..3

#if TE_ATTN_FUSES_QKV_BIAS
    float4 bq0 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8);
    float4 bq1 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8 + 4);
    float4 bk0 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8);
    float4 bk1 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8 + 4);
    float4 bv0 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8);
    float4 bv1 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8 + 4);
#else
    (void)qkv_bias;
#endif

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 4;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
#if TE_ATTN_FUSES_QKV_BIAS
            qv = add_bias_scale_h8(qv, bq0, bq1, q_scale);
#else
            qv = scale_h8(qv, q_scale);
#endif
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncwarp();

    uint32_t q_reg[4][4];
    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        tf_ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                       sQ + a_ld_row * K_STRIDE + kk * 16 + a_ld_col);
    }
    __syncwarp();

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int qr0 = q0 + g;
    int qr1 = qr0 + 8;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    int q_end = min(q0 + 16, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~31) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

#if !TE_ATTN_FUSES_QKV_BIAS
    auto fetch_kv = [&](int tile_k0, int slot) {
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int r = my_r0 + step * 4;
            int gk = tile_k0 + r;
            bool valid = (gk < S_kv);
            int gk_s = valid ? gk : max(S_kv - 1, 0);
            size_t row_off = b_qkv_base + (size_t)gk_s * stride_qkv + my_c8;
            tf_cp_async_16_zero(tiles[slot][0] + r * K_STRIDE + my_c8, QKV + row_off + k_off, valid);
            tf_cp_async_16_zero(tiles[slot][1] + r * K_STRIDE + my_c8, QKV + row_off + v_off, valid);
        }
        tf_cp_async_commit();
    };
    if (k_start < k_end) fetch_kv(k_start, 0);
#endif

    for (int k0 = k_start, tile_idx = 0; k0 < k_end; k0 += 32, ++tile_idx) {
        bool full_tile = (k0 + 32 <= S_kv);
        bool win_interior = (half_win <= 0) ||
                            (((q0 + 15) - k0 <= half_win) && ((k0 + 31) - q0 <= half_win));
        bool mask_free = full_tile && win_interior;

#if !TE_ATTN_FUSES_QKV_BIAS
        int cur = tile_idx & 1;
        if (k0 + 32 < k_end) {
            fetch_kv(k0 + 32, cur ^ 1);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncwarp();
        const __half* sK = tiles[cur][0];
        const __half* sV = tiles[cur][1];
#else
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int r = my_r0 + step * 4;
            int gk = k0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (full_tile || gk < S_kv) {
                size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + my_c8;
                kv = *reinterpret_cast<const uint4*>(QKV + row_off + k_off);
                vv = *reinterpret_cast<const uint4*>(QKV + row_off + v_off);
                kv = add_bias_h8(kv, bk0, bk1);
                vv = add_bias_h8(vv, bv0, bv1);
            }
            *reinterpret_cast<uint4*>(sK_buf + r * K_STRIDE + my_c8) = kv;
            *reinterpret_cast<uint4*>(sV_buf + r * K_STRIDE + my_c8) = vv;
        }
        __syncwarp();
        const __half* sK = sK_buf;
        const __half* sV = sV_buf;
#endif

        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32(s_acc[n], q_reg[kk], b0, b1);
            }
        }

#if TE_HAS_SOFTCAP
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
            s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
            s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
            s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
        }
#endif

#if TE_POS_MODE == 1
        te_add_mpnet_bias(s_acc, sRel, sLut, positions, seq_start, S_kv, qr0, qr1, k0, t);
#endif
        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (mask_free) {
            m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                           fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                           fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                bool ok00 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr0) <= half_win);
                bool ok01 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr1) <= half_win);
                bool ok10 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr0) <= half_win);
                bool ok11 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr1) <= half_win);
                if (!ok00) s_acc[n][0] = -INFINITY;
                if (!ok10) s_acc[n][1] = -INFINITY;
                if (!ok01) s_acc[n][2] = -INFINITY;
                if (!ok11) s_acc[n][3] = -INFINITY;
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }

        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

        if (m_blk0 > m_i0) {
            if (m_i0 > -INFINITY) {
                float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l_i0 *= a0;
            }
            m_i0 = m_blk0;
        }
        if (m_blk1 > m_i1) {
            if (m_i1 > -INFINITY) {
                float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l_i1 *= a1;
            }
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float p0 = te_softmax_weight(s_acc[n][0], m_i0);
            float p1 = te_softmax_weight(s_acc[n][1], m_i0);
            float p2 = te_softmax_weight(s_acc[n][2], m_i1);
            float p3 = te_softmax_weight(s_acc[n][3], m_i1);
            l_blk0 += p0 + p1;
            l_blk1 += p2 + p3;
            p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
            p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
        l_i0 += l_blk0; l_i1 += l_blk1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
            }
        }
        __syncwarp();
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int oc = j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 6) void te_flash_attn2_hd32_bq16(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    int base_t = (int)blockIdx.x >> 2;
    int sub_q  = (int)blockIdx.x & 3;
    int h = (int)blockIdx.y;
    if (base_t >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[base_t];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * 64 + sub_q * 16;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int lane = (int)threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int kh = h / (H / H_kv);
    int q_dim = H * 32;
    int kv_dim = H_kv * 32;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 32;
    int k_off = q_dim + kh * 32;
    int v_off = q_dim + kv_dim + kh * 32;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 40;
#if !TE_ATTN_FUSES_QKV_BIAS
    __shared__ __align__(16) __half tiles[2][2][32 * K_STRIDE];
    __half* sQ = &tiles[0][0][0];
#else
    __shared__ __align__(16) __half sQ_buf[16 * K_STRIDE];
    __shared__ __align__(16) __half sK_buf[32 * K_STRIDE];
    __shared__ __align__(16) __half sV_buf[32 * K_STRIDE];
    __half* sQ = sQ_buf;
#endif
#if TE_POS_MODE == 1
    __shared__ float sRel[32];
    __shared__ unsigned char sLut[260];
#else
    (void)rel_pos_bias; (void)rel_lut;
#endif

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

#if TE_POS_MODE == 1
    sRel[lane] = rel_pos_bias[lane * H + h] * LOG2E;
    for (int i = lane; i < 257; i += 32) sLut[i] = rel_lut[i];
#endif

    int my_c8 = (lane & 3) << 3;
    int my_r0 = lane >> 2; // 0..7

#if TE_ATTN_FUSES_QKV_BIAS
    float4 bq0 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8);
    float4 bq1 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8 + 4);
    float4 bk0 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8);
    float4 bk1 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8 + 4);
    float4 bv0 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8);
    float4 bv1 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8 + 4);
#else
    (void)qkv_bias;
#endif

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
#if TE_ATTN_FUSES_QKV_BIAS
            qv = add_bias_scale_h8(qv, bq0, bq1, q_scale);
#else
            qv = scale_h8(qv, q_scale);
#endif
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncwarp();

    uint32_t q_reg[2][4];
    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        tf_ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                       sQ + a_ld_row * K_STRIDE + kk * 16 + a_ld_col);
    }
    __syncwarp();

    float o_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int qr0 = q0 + g;
    int qr1 = qr0 + 8;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    int q_end = min(q0 + 16, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~31) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

#if !TE_ATTN_FUSES_QKV_BIAS
    auto fetch_kv = [&](int tile_k0, int slot) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = tile_k0 + r;
            bool valid = (gk < S_kv);
            int gk_s = valid ? gk : max(S_kv - 1, 0);
            size_t row_off = b_qkv_base + (size_t)gk_s * stride_qkv + my_c8;
            tf_cp_async_16_zero(tiles[slot][0] + r * K_STRIDE + my_c8, QKV + row_off + k_off, valid);
            tf_cp_async_16_zero(tiles[slot][1] + r * K_STRIDE + my_c8, QKV + row_off + v_off, valid);
        }
        tf_cp_async_commit();
    };
    if (k_start < k_end) fetch_kv(k_start, 0);
#endif

    for (int k0 = k_start, tile_idx = 0; k0 < k_end; k0 += 32, ++tile_idx) {
        bool full_tile = (k0 + 32 <= S_kv);
        bool win_interior = (half_win <= 0) ||
                            (((q0 + 15) - k0 <= half_win) && ((k0 + 31) - q0 <= half_win));
        bool mask_free = full_tile && win_interior;

#if !TE_ATTN_FUSES_QKV_BIAS
        int cur = tile_idx & 1;
        if (k0 + 32 < k_end) {
            fetch_kv(k0 + 32, cur ^ 1);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncwarp();
        const __half* sK = tiles[cur][0];
        const __half* sV = tiles[cur][1];
#else
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (full_tile || gk < S_kv) {
                size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + my_c8;
                kv = *reinterpret_cast<const uint4*>(QKV + row_off + k_off);
                vv = *reinterpret_cast<const uint4*>(QKV + row_off + v_off);
                kv = add_bias_h8(kv, bk0, bk1);
                vv = add_bias_h8(vv, bv0, bv1);
            }
            *reinterpret_cast<uint4*>(sK_buf + r * K_STRIDE + my_c8) = kv;
            *reinterpret_cast<uint4*>(sV_buf + r * K_STRIDE + my_c8) = vv;
        }
        __syncwarp();
        const __half* sK = sK_buf;
        const __half* sV = sV_buf;
#endif

        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32(s_acc[n], q_reg[kk], b0, b1);
            }
        }

#if TE_HAS_SOFTCAP
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
            s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
            s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
            s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
        }
#endif

#if TE_POS_MODE == 1
        te_add_mpnet_bias(s_acc, sRel, sLut, positions, seq_start, S_kv, qr0, qr1, k0, t);
#endif
        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (mask_free) {
            m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                           fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                           fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                bool ok00 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr0) <= half_win);
                bool ok01 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr1) <= half_win);
                bool ok10 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr0) <= half_win);
                bool ok11 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr1) <= half_win);
                if (!ok00) s_acc[n][0] = -INFINITY;
                if (!ok10) s_acc[n][1] = -INFINITY;
                if (!ok01) s_acc[n][2] = -INFINITY;
                if (!ok11) s_acc[n][3] = -INFINITY;
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }

        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

        if (m_blk0 > m_i0) {
            if (m_i0 > -INFINITY) {
                float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l_i0 *= a0;
            }
            m_i0 = m_blk0;
        }
        if (m_blk1 > m_i1) {
            if (m_i1 > -INFINITY) {
                float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l_i1 *= a1;
            }
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float p0 = te_softmax_weight(s_acc[n][0], m_i0);
            float p1 = te_softmax_weight(s_acc[n][1], m_i0);
            float p2 = te_softmax_weight(s_acc[n][2], m_i1);
            float p3 = te_softmax_weight(s_acc[n][3], m_i1);
            l_blk0 += p0 + p1;
            l_blk1 += p2 + p3;
            p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
            p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
        l_i0 += l_blk0; l_i1 += l_blk1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
            }
        }
        __syncwarp();
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int oc = j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// =========================================================================
// 3b. Dedicated Unpadded Ampere Tensor-Core FlashAttention-2 (Dh = 32 — gte-small, e5-small)
//     Grid: (tiles_bucket, H, 1), Block: (64, 1, 1) -> 2 warps, BQ=32, BK=32
// =========================================================================
extern "C" __global__ __launch_bounds__((TE_FA_BQ == 64) ? 128 : 64, 4) void te_flash_attn2_hd32(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    constexpr int BQ = TE_FA_BQ;
    constexpr int THREADS = (BQ == 64) ? 128 : 64;
    constexpr int KV_ROW_STRIDE = THREADS / 4;
    constexpr int Q_STEPS = BQ / KV_ROW_STRIDE;
    constexpr int FAST_BK64 = (BQ == 64 && !TE_ATTN_FUSES_QKV_BIAS && TE_POS_MODE == 0) ? 1 : 0;
    constexpr int BK = FAST_BK64 ? 64 : 32;
    constexpr int KV_STEPS = BK / KV_ROW_STRIDE;

    int t_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (t_idx >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[t_idx];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * BQ;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int kh = h / (H / H_kv);
    int q_dim = H * 32;
    int kv_dim = H_kv * 32;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 32;
    int k_off = q_dim + kh * 32;
    int v_off = q_dim + kv_dim + kh * 32;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 40;
#if !TE_ATTN_FUSES_QKV_BIAS
#if TF_HAS_MMA_SM80
    constexpr int STAGES = 2;
#else
    constexpr int STAGES = FAST_BK64 ? 1 : 2;
#endif
    __shared__ __align__(16) __half tiles[STAGES][2][BK * K_STRIDE];
    __half* sQ = &tiles[0][0][0];
#else
    __shared__ __align__(16) __half sQ_buf[BQ * K_STRIDE];
    __shared__ __align__(16) __half sK_buf[32 * K_STRIDE];
    __shared__ __align__(16) __half sV_buf[32 * K_STRIDE];
    __half* sQ = sQ_buf;
#endif
#if TE_POS_MODE == 1
    __shared__ float sRel[32];
    __shared__ unsigned char sLut[260];
#else
    (void)rel_pos_bias; (void)rel_lut;
#endif

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

#if TE_POS_MODE == 1
    if (tid < 32) sRel[tid] = rel_pos_bias[tid * H + h] * LOG2E;
    for (int i = tid; i < 257; i += THREADS) sLut[i] = rel_lut[i];
#endif

    int my_c8 = (tid & 3) << 3; // 0, 8, 16, 24
    int my_r0 = tid >> 2;       // 0..31 (128T) or 0..15 (64T)

#if TE_ATTN_FUSES_QKV_BIAS
    float4 bq0 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8);
    float4 bq1 = *reinterpret_cast<const float4*>(qkv_bias + q_off + my_c8 + 4);
    float4 bk0 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8);
    float4 bk1 = *reinterpret_cast<const float4*>(qkv_bias + k_off + my_c8 + 4);
    float4 bv0 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8);
    float4 bv1 = *reinterpret_cast<const float4*>(qkv_bias + v_off + my_c8 + 4);
#else
    (void)qkv_bias;
#endif

    #pragma unroll
    for (int step = 0; step < Q_STEPS; ++step) {
        int r = my_r0 + step * KV_ROW_STRIDE;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
#if TE_ATTN_FUSES_QKV_BIAS
            qv = add_bias_scale_h8(qv, bq0, bq1, q_scale);
#else
            qv = scale_h8(qv, q_scale);
#endif
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncthreads();

    uint32_t q_reg[2][4];
    int wr = warp_id * 16;
    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        tf_ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                       sQ + (wr + a_ld_row) * K_STRIDE + kk * 16 + a_ld_col);
    }
    __syncthreads();

    float o_acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int qr0 = q0 + wr + g;
    int qr1 = qr0 + 8;

    int q_end = min(q0 + BQ, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~(BK - 1)) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

#if !TE_ATTN_FUSES_QKV_BIAS
    auto fetch_kv = [&](int tile_k0, int slot) {
        #pragma unroll
        for (int step = 0; step < KV_STEPS; ++step) {
            int r = my_r0 + step * KV_ROW_STRIDE;
            int gk = tile_k0 + r;
            bool valid = (gk < S_kv);
            int gk_s = valid ? gk : max(S_kv - 1, 0);
            size_t row_off = b_qkv_base + (size_t)gk_s * stride_qkv + my_c8;
            tf_cp_async_16_zero(tiles[slot][0] + r * K_STRIDE + my_c8, QKV + row_off + k_off, valid);
            tf_cp_async_16_zero(tiles[slot][1] + r * K_STRIDE + my_c8, QKV + row_off + v_off, valid);
        }
        tf_cp_async_commit();
    };
    if constexpr (STAGES == 2) {
        if (k_start < k_end) fetch_kv(k_start, 0);
    }
#endif

    if constexpr (FAST_BK64) {
        (void)positions;
        const int k4_row = (lane & 7) + ((lane >> 4) * 8);
        const int k4_col = ((lane >> 3) & 1) * 8;
        const int v4_row = lane & 15;
        const int v4_col = (lane >> 4) * 8;

        for (int k0 = k_start, tile_idx = 0; k0 < k_end; k0 += 64, ++tile_idx) {
            bool full_tile = (k0 + 64 <= S_kv);
            bool win_interior = (half_win <= 0) ||
                                (((q0 + (BQ - 1)) - k0 <= half_win) && ((k0 + 63) - q0 <= half_win));
            bool mask_free = full_tile && win_interior;

            const __half* sK;
            const __half* sV;
#if !TE_ATTN_FUSES_QKV_BIAS
            if constexpr (STAGES == 2) {
                int cur = tile_idx & 1;
                if (k0 + 64 < k_end) {
                    fetch_kv(k0 + 64, cur ^ 1);
                    tf_cp_async_wait_group<1>();
                } else {
                    tf_cp_async_wait_all();
                }
                __syncthreads();
                sK = tiles[cur][0];
                sV = tiles[cur][1];
            } else {
                fetch_kv(k0, 0);
                __syncthreads();
                sK = tiles[0][0];
                sV = tiles[0][1];
            }
#endif

            float s_acc[8][4];
            #pragma unroll
            for (int n = 0; n < 8; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b0, b1, b2, b3;
                    tf_ldmatrix_x4(b0, b1, b2, b3, sK + (np * 16 + k4_row) * K_STRIDE + kk * 16 + k4_col);
                    mma_m16n8k16_f32(s_acc[2 * np],     q_reg[kk], b0, b1);
                    mma_m16n8k16_f32(s_acc[2 * np + 1], q_reg[kk], b2, b3);
                }
            }

#if TE_HAS_SOFTCAP
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
                s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
                s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
                s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
            }
#endif
            float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
            if (mask_free) {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    int kp0 = k0 + n * 8 + 2 * t;
                    int kp1 = kp0 + 1;
                    bool ok00 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr0) <= half_win);
                    bool ok01 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr1) <= half_win);
                    bool ok10 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr0) <= half_win);
                    bool ok11 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr1) <= half_win);
                    if (!ok00) s_acc[n][0] = -INFINITY;
                    if (!ok10) s_acc[n][1] = -INFINITY;
                    if (!ok01) s_acc[n][2] = -INFINITY;
                    if (!ok11) s_acc[n][3] = -INFINITY;
                    m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
            }
            m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1)); m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
            m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1)); m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

            if (m_blk0 > m_i0) {
                if (m_i0 > -INFINITY) {
                    float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l_i0 *= a0;
                }
                m_i0 = m_blk0;
            }
            if (m_blk1 > m_i1) {
                if (m_i1 > -INFINITY) {
                    float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                    l_i1 *= a1;
                }
                m_i1 = m_blk1;
            }

            float l_blk0 = 0.0f, l_blk1 = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t p_reg[2][4];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int ni = half * 4 + n;
                    float p0 = te_softmax_weight(s_acc[ni][0], m_i0);
                    float p1 = te_softmax_weight(s_acc[ni][1], m_i0);
                    float p2 = te_softmax_weight(s_acc[ni][2], m_i1);
                    float p3 = te_softmax_weight(s_acc[ni][3], m_i1);
                    l_blk0 += p0 + p1; l_blk1 += p2 + p3;
                    p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
                    p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
                }
                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    #pragma unroll
                    for (int jp = 0; jp < 2; ++jp) {
                        uint32_t b0, b1, b2, b3;
                        tf_ldmatrix_x4_trans(b0, b1, b2, b3, sV + ((half * 2 + kk) * 16 + v4_row) * K_STRIDE + jp * 16 + v4_col);
                        mma_m16n8k16_f32(o_acc[2 * jp],     p_reg[kk], b0, b1);
                        mma_m16n8k16_f32(o_acc[2 * jp + 1], p_reg[kk], b2, b3);
                    }
                }
            }
            l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
            l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
            l_i0 += l_blk0; l_i1 += l_blk1;
            __syncthreads();
        }
    } else {
        int k_ld_row = lane & 7;
        int k_ld_col = ((lane >> 3) & 1) * 8;
        int v_ld_row = lane & 15;

        for (int k0 = k_start, tile_idx = 0; k0 < k_end; k0 += 32, ++tile_idx) {
            bool full_tile = (k0 + 32 <= S_kv);
            bool win_interior = (half_win <= 0) ||
                                (((q0 + (BQ - 1)) - k0 <= half_win) && ((k0 + 31) - q0 <= half_win));
            bool mask_free = full_tile && win_interior;

#if !TE_ATTN_FUSES_QKV_BIAS
            int cur = tile_idx & 1;
            if (k0 + 32 < k_end) {
                fetch_kv(k0 + 32, cur ^ 1);
                tf_cp_async_wait_group<1>();
            } else {
                tf_cp_async_wait_all();
            }
            __syncthreads();
            const __half* sK = tiles[cur][0];
            const __half* sV = tiles[cur][1];
#else
            #pragma unroll
            for (int step = 0; step < KV_STEPS; ++step) {
                int r = my_r0 + step * KV_ROW_STRIDE;
                int gk = k0 + r;
                uint4 kv = make_uint4(0, 0, 0, 0);
                uint4 vv = make_uint4(0, 0, 0, 0);
                if (full_tile || gk < S_kv) {
                    size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + my_c8;
                    kv = *reinterpret_cast<const uint4*>(QKV + row_off + k_off);
                    vv = *reinterpret_cast<const uint4*>(QKV + row_off + v_off);
                    kv = add_bias_h8(kv, bk0, bk1);
                    vv = add_bias_h8(vv, bv0, bv1);
                }
                *reinterpret_cast<uint4*>(sK_buf + r * K_STRIDE + my_c8) = kv;
                *reinterpret_cast<uint4*>(sV_buf + r * K_STRIDE + my_c8) = vv;
            }
            __syncthreads();
            const __half* sK = sK_buf;
            const __half* sV = sV_buf;
#endif

            float s_acc[4][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, sK + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                    mma_m16n8k16_f32(s_acc[n], q_reg[kk], b0, b1);
                }
            }

#if TE_HAS_SOFTCAP
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
                s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
                s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
                s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
            }
#endif

#if TE_POS_MODE == 1
            te_add_mpnet_bias(s_acc, sRel, sLut, positions, seq_start, S_kv, qr0, qr1, k0, t);
#endif
            float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
            if (mask_free) {
                m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                               fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
                m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                               fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
            } else {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int kp0 = k0 + n * 8 + 2 * t;
                    int kp1 = kp0 + 1;
                    bool ok00 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr0) <= half_win);
                    bool ok01 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr1) <= half_win);
                    bool ok10 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr0) <= half_win);
                    bool ok11 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr1) <= half_win);
                    if (!ok00) s_acc[n][0] = -INFINITY;
                    if (!ok10) s_acc[n][1] = -INFINITY;
                    if (!ok01) s_acc[n][2] = -INFINITY;
                    if (!ok11) s_acc[n][3] = -INFINITY;
                    m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                    m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
            }
            m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1)); m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
            m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1)); m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

            if (m_blk0 > m_i0) {
                if (m_i0 > -INFINITY) {
                    float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l_i0 *= a0;
                }
                m_i0 = m_blk0;
            }
            if (m_blk1 > m_i1) {
                if (m_i1 > -INFINITY) {
                    float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                    l_i1 *= a1;
                }
                m_i1 = m_blk1;
            }

            float l_blk0 = 0.0f, l_blk1 = 0.0f;
            uint32_t p_reg[2][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float p0 = te_softmax_weight(s_acc[n][0], m_i0);
                float p1 = te_softmax_weight(s_acc[n][1], m_i0);
                float p2 = te_softmax_weight(s_acc[n][2], m_i1);
                float p3 = te_softmax_weight(s_acc[n][3], m_i1);
                l_blk0 += p0 + p1; l_blk1 += p2 + p3;
                p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
                p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
            }
            l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
            l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
            l_i0 += l_blk0; l_i1 += l_blk1;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2_trans(b0, b1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                    mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
                }
            }
            __syncthreads();
        }
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int oc = j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// =========================================================================
// 3c. Ampere Tensor-Core FlashAttention-2 (Dh = 128 — PLaMoBi GQA!)
//     Grid: (tiles_bucket, H, 1), Block: (128, 1, 1) -> 4 warps (2 in Q x 2 in D), BQ=32, BK=32
//     25.5 KB SRAM, 0 B spills!
// =========================================================================
extern "C" __global__ void te_flash_attn2_hd128(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    (void)qkv_bias; (void)rel_pos_bias; (void)rel_lut; (void)positions;
    int t_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (t_idx >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[t_idx];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * 32;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp_id = tid >> 5;     // 0..3
    int warp_m = warp_id >> 1;  // 0..1 (16 Q rows)
    int warp_n = warp_id & 1;   // 0..1 (64 D cols)
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int kh = h / (H / H_kv);
    int q_dim = H * 128;
    int kv_dim = H_kv * 128;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 128;
    int k_off = q_dim + kh * 128;
    int v_off = q_dim + kv_dim + kh * 128;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 136;
    __shared__ __align__(16) __half sQ[32 * K_STRIDE];
    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

    // 128 threads load 32 x 128 halfs via uint4 (8 halfs): 16 threads/row, 8 rows/step, 4 steps
    int my_c8 = (tid & 15) << 3;
    int my_r0 = tid >> 4; // 0..7

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
            qv = scale_h8(qv, q_scale);
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int wr = warp_m * 16;
    int d_base = warp_n * 64;
    int qr0 = q0 + wr + g;
    int qr1 = qr0 + 8;

    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    int q_end = min(q0 + 32, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~31) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        bool full_tile = (k0 + 32 <= S_kv);
        bool win_interior = (half_win <= 0) ||
                            (((q0 + 31) - k0 <= half_win) && ((k0 + 31) - q0 <= half_win));
        bool mask_free = full_tile && win_interior;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (full_tile || gk < S_kv) {
                size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + my_c8;
                kv = *reinterpret_cast<const uint4*>(QKV + row_off + k_off);
                vv = *reinterpret_cast<const uint4*>(QKV + row_off + v_off);
            }
            *reinterpret_cast<uint4*>(sK + r * K_STRIDE + my_c8) = kv;
            *reinterpret_cast<uint4*>(sV + r * K_STRIDE + my_c8) = vv;
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll 1
        for (int kk = 0; kk < 8; ++kk) {
            uint32_t a_reg[4];
            tf_ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                           sQ + (wr + a_ld_row) * K_STRIDE + kk * 16 + a_ld_col);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32(s_acc[n], a_reg, b0, b1);
            }
        }

#if TE_HAS_SOFTCAP
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
            s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
            s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
            s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
        }
#endif

        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (mask_free) {
            m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                           fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                           fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                bool ok00 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr0) <= half_win);
                bool ok01 = (kp0 < S_kv) && (half_win <= 0 || abs(kp0 - qr1) <= half_win);
                bool ok10 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr0) <= half_win);
                bool ok11 = (kp1 < S_kv) && (half_win <= 0 || abs(kp1 - qr1) <= half_win);
                if (!ok00) s_acc[n][0] = -INFINITY;
                if (!ok10) s_acc[n][1] = -INFINITY;
                if (!ok01) s_acc[n][2] = -INFINITY;
                if (!ok11) s_acc[n][3] = -INFINITY;
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

        if (m_blk0 > m_i0) {
            if (m_i0 > -INFINITY) {
                float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l_i0 *= a0;
            }
            m_i0 = m_blk0;
        }
        if (m_blk1 > m_i1) {
            if (m_i1 > -INFINITY) {
                float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l_i1 *= a1;
            }
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float p0 = te_softmax_weight(s_acc[n][0], m_i0);
            float p1 = te_softmax_weight(s_acc[n][1], m_i0);
            float p2 = te_softmax_weight(s_acc[n][2], m_i1);
            float p3 = te_softmax_weight(s_acc[n][3], m_i1);
            l_blk0 += p0 + p1; l_blk1 += p2 + p3;
            p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
            p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
        l_i0 += l_blk0; l_i1 += l_blk1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + (kk * 16 + v_ld_row) * K_STRIDE + d_base + j * 8);
                mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int oc = d_base + j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// =========================================================================
// 3d. Ampere Tensor-Core FlashAttention-2 (Dh = 256 — EmbeddingGemma-2 sliding!)
//     Grid: (tiles_bucket_16, H, 1), Block: (128, 1, 1) -> 4 warps (1 in Q x 4 in D), BQ=16, BK=32
//     32.7 KB SRAM, split-K Q@K^T + reused sKV, 0 B spills!
// =========================================================================
extern "C" __global__ void te_flash_attn2_hd256(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    (void)qkv_bias; (void)rel_pos_bias; (void)rel_lut; (void)positions;
    int t_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (t_idx >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[t_idx];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * 16;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int tid = (int)threadIdx.x; // 0..127
    int warp_id = tid >> 5;     // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int kh = h / (H / H_kv);
    int q_dim = H * 256;
    int kv_dim = H_kv * 256;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 256;
    int k_off = q_dim + kh * 256;
    int v_off = q_dim + kv_dim + kh * 256;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 264;
    __shared__ __align__(16) __half sQ[16 * K_STRIDE];  // 8,448 B
    __shared__ __align__(16) __half sKV[32 * K_STRIDE]; // 16,896 B
    __shared__ float sS[4 * 16 * 32];                   // 8,192 B

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

    // 128 threads load rows of 256 halfs (32 uint4/row): 32 threads/row, 4 rows/step
    int my_c8 = (tid & 31) << 3;
    int my_r0 = tid >> 5; // 0..3

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 4;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
            qv = scale_h8(qv, q_scale);
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int d_base = warp_id * 64;
    int qr0 = q0 + g;
    int qr1 = qr0 + 8;

    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    int q_end = min(q0 + 16, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~31) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        bool full_tile = (k0 + 32 <= S_kv);
        bool win_interior = (half_win <= 0) ||
                            (((q0 + 15) - k0 <= half_win) && ((k0 + 31) - q0 <= half_win));
        bool mask_free = full_tile && win_interior;

        // 1. Load K[32 x 256] into sKV
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int r = my_r0 + step * 4;
            int gk = k0 + r;
            uint4 kv = (full_tile || gk < S_kv)
                ? *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gk * stride_qkv + k_off + my_c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sKV + r * K_STRIDE + my_c8) = kv;
        }
        __syncthreads();

        // 2. Split-K Q @ K^T: each warp handles 4 kk steps (= 64 dims)
        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        int kk0 = warp_id * 4;
        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            int kk = kk0 + dk;
            uint32_t a_reg[4];
            tf_ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                           sQ + a_ld_row * K_STRIDE + kk * 16 + a_ld_col);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sKV + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32(s_acc[n], a_reg, b0, b1);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            sS[(warp_id * 16 + n * 4 + 0) * 32 + lane] = s_acc[n][0];
            sS[(warp_id * 16 + n * 4 + 1) * 32 + lane] = s_acc[n][1];
            sS[(warp_id * 16 + n * 4 + 2) * 32 + lane] = s_acc[n][2];
            sS[(warp_id * 16 + n * 4 + 3) * 32 + lane] = s_acc[n][3];
        }
        __syncthreads();

        // 3. Load V[32 x 256] into sKV while reducing sS + online softmax
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int r = my_r0 + step * 4;
            int gk = k0 + r;
            uint4 vv = (full_tile || gk < S_kv)
                ? *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gk * stride_qkv + v_off + my_c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sKV + r * K_STRIDE + my_c8) = vv;
        }

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s_acc[n][0] = sS[(0 * 16 + n * 4 + 0) * 32 + lane] + sS[(1 * 16 + n * 4 + 0) * 32 + lane]
                        + sS[(2 * 16 + n * 4 + 0) * 32 + lane] + sS[(3 * 16 + n * 4 + 0) * 32 + lane];
            s_acc[n][1] = sS[(0 * 16 + n * 4 + 1) * 32 + lane] + sS[(1 * 16 + n * 4 + 1) * 32 + lane]
                        + sS[(2 * 16 + n * 4 + 1) * 32 + lane] + sS[(3 * 16 + n * 4 + 1) * 32 + lane];
            s_acc[n][2] = sS[(0 * 16 + n * 4 + 2) * 32 + lane] + sS[(1 * 16 + n * 4 + 2) * 32 + lane]
                        + sS[(2 * 16 + n * 4 + 2) * 32 + lane] + sS[(3 * 16 + n * 4 + 2) * 32 + lane];
            s_acc[n][3] = sS[(0 * 16 + n * 4 + 3) * 32 + lane] + sS[(1 * 16 + n * 4 + 3) * 32 + lane]
                        + sS[(2 * 16 + n * 4 + 3) * 32 + lane] + sS[(3 * 16 + n * 4 + 3) * 32 + lane];
#if TE_HAS_SOFTCAP
            s_acc[n][0] = te_apply_softcap(s_acc[n][0], cap_log2);
            s_acc[n][1] = te_apply_softcap(s_acc[n][1], cap_log2);
            s_acc[n][2] = te_apply_softcap(s_acc[n][2], cap_log2);
            s_acc[n][3] = te_apply_softcap(s_acc[n][3], cap_log2);
#endif
        }

        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (mask_free) {
            m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                           fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                           fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                if (!(kp0 < S_kv && (half_win <= 0 || abs(kp0 - qr0) <= half_win))) s_acc[n][0] = -INFINITY;
                if (!(kp1 < S_kv && (half_win <= 0 || abs(kp1 - qr0) <= half_win))) s_acc[n][1] = -INFINITY;
                if (!(kp0 < S_kv && (half_win <= 0 || abs(kp0 - qr1) <= half_win))) s_acc[n][2] = -INFINITY;
                if (!(kp1 < S_kv && (half_win <= 0 || abs(kp1 - qr1) <= half_win))) s_acc[n][3] = -INFINITY;
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

        if (m_blk0 > m_i0) {
            if (m_i0 > -INFINITY) {
                float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l_i0 *= a0;
            }
            m_i0 = m_blk0;
        }
        if (m_blk1 > m_i1) {
            if (m_i1 > -INFINITY) {
                float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l_i1 *= a1;
            }
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float p0 = te_softmax_weight(s_acc[n][0], m_i0);
            float p1 = te_softmax_weight(s_acc[n][1], m_i0);
            float p2 = te_softmax_weight(s_acc[n][2], m_i1);
            float p3 = te_softmax_weight(s_acc[n][3], m_i1);
            l_blk0 += p0 + p1; l_blk1 += p2 + p3;
            p_reg[n >> 1][(n & 1) * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
            p_reg[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
        l_i0 += l_blk0; l_i1 += l_blk1;
        __syncthreads();

        // 4. P @ V for warp_id's 64 output columns
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sKV + (kk * 16 + v_ld_row) * K_STRIDE + d_base + j * 8);
                mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int oc = d_base + j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// =========================================================================
// 3e. Ampere Tensor-Core FlashAttention-2 (Dh = 512 — EmbeddingGemma-2 full!)
//     Grid: (tiles_bucket_16, H, 1), Block: (256, 1, 1) -> 8 warps (1 in Q x 8 in D), BQ=16, BK=16
//     40.5 KB SRAM, 8-way split-K Q@K^T + reused sKV, 0 B spills!
// =========================================================================
extern "C" __global__ void te_flash_attn2_hd512(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc,
    const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut,
    __half* __restrict__ Out,
    const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, int half_win, float softcap,
    const int* __restrict__ positions,
    const int* __restrict__ k_lens)
{
    (void)qkv_bias; (void)rel_pos_bias; (void)rel_lut; (void)positions;
    int t_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (t_idx >= dyn->total_q_tiles || h >= H) return;

    uint32_t td = q_tile_desc[t_idx];
    int b = (int)(td >> 16);
    int q0 = (int)(td & 0xFFFFu) * 16;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_kv = (k_lens != nullptr) ? k_lens[b] : S;
    if (q0 >= S) return;

    int tid = (int)threadIdx.x; // 0..255
    int warp_id = tid >> 5;     // 0..7
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int kh = h / (H / H_kv);
    int q_dim = H * 512;
    int kv_dim = H_kv * 512;
    int stride_qkv = q_dim + 2 * kv_dim;
    int q_off = h * 512;
    int k_off = q_dim + kh * 512;
    int v_off = q_dim + kv_dim + kh * 512;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr int K_STRIDE = 520;
    __shared__ __align__(16) __half sQ[16 * K_STRIDE];  // 16,640 B
    __shared__ __align__(16) __half sKV[16 * K_STRIDE]; // 16,640 B
    __shared__ float sS[8 * 8 * 32];                    // 8,192 B

    constexpr float LOG2E = 1.4426950408889634f;
#if TE_HAS_SOFTCAP
    float q_scale = scale / softcap;
    float cap_log2 = softcap * LOG2E;
#else
    float q_scale = scale * LOG2E;
    (void)softcap;
#endif

    // 256 threads load 16 x 512 halfs (64 uint4/row): 64 threads/row, 4 rows/step, 4 steps
    int my_c8 = (tid & 63) << 3;
    int my_r0 = tid >> 6; // 0..3

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 4;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            qv = *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gq * stride_qkv + q_off + my_c8);
            qv = scale_h8(qv, q_scale);
        }
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + my_c8) = qv;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    int d_base = warp_id * 64;
    int qr0 = q0 + g;
    int qr1 = qr0 + 8;

    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    int q_end = min(q0 + 16, S);
    int k_start = (half_win > 0) ? (max(0, q0 - half_win) & ~15) : 0;
    int k_end   = (half_win > 0) ? min(S_kv, q_end + half_win) : S_kv;

    for (int k0 = k_start; k0 < k_end; k0 += 16) {
        bool full_tile = (k0 + 16 <= S_kv);
        bool win_interior = (half_win <= 0) ||
                            (((q0 + 15) - k0 <= half_win) && ((k0 + 15) - q0 <= half_win));
        bool mask_free = full_tile && win_interior;

        // 1. Load K[16 x 512] into sKV
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 4;
            int gk = k0 + r;
            uint4 kv = (full_tile || gk < S_kv)
                ? *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gk * stride_qkv + k_off + my_c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sKV + r * K_STRIDE + my_c8) = kv;
        }
        __syncthreads();

        // 2. 8-way Split-K Q @ K^T: each warp handles 4 kk steps (= 64 dims)
        float s_acc[2][4];
        s_acc[0][0] = s_acc[0][1] = s_acc[0][2] = s_acc[0][3] = 0.0f;
        s_acc[1][0] = s_acc[1][1] = s_acc[1][2] = s_acc[1][3] = 0.0f;
        int kk0 = warp_id * 4;
        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            int kk = kk0 + dk;
            uint32_t a_reg[4];
            tf_ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                           sQ + a_ld_row * K_STRIDE + kk * 16 + a_ld_col);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sKV + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                mma_m16n8k16_f32(s_acc[n], a_reg, b0, b1);
            }
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            sS[(warp_id * 8 + n * 4 + 0) * 32 + lane] = s_acc[n][0];
            sS[(warp_id * 8 + n * 4 + 1) * 32 + lane] = s_acc[n][1];
            sS[(warp_id * 8 + n * 4 + 2) * 32 + lane] = s_acc[n][2];
            sS[(warp_id * 8 + n * 4 + 3) * 32 + lane] = s_acc[n][3];
        }
        __syncthreads();

        // 3. Load V[16 x 512] into sKV while reducing sS + online softmax
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 4;
            int gk = k0 + r;
            uint4 vv = (full_tile || gk < S_kv)
                ? *reinterpret_cast<const uint4*>(QKV + b_qkv_base + (size_t)gk * stride_qkv + v_off + my_c8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sKV + r * K_STRIDE + my_c8) = vv;
        }

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                r0 += sS[(w * 8 + n * 4 + 0) * 32 + lane];
                r1 += sS[(w * 8 + n * 4 + 1) * 32 + lane];
                r2 += sS[(w * 8 + n * 4 + 2) * 32 + lane];
                r3 += sS[(w * 8 + n * 4 + 3) * 32 + lane];
            }
#if TE_HAS_SOFTCAP
            s_acc[n][0] = te_apply_softcap(r0, cap_log2);
            s_acc[n][1] = te_apply_softcap(r1, cap_log2);
            s_acc[n][2] = te_apply_softcap(r2, cap_log2);
            s_acc[n][3] = te_apply_softcap(r3, cap_log2);
#else
            s_acc[n][0] = r0; s_acc[n][1] = r1; s_acc[n][2] = r2; s_acc[n][3] = r3;
#endif
        }

        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (mask_free) {
            m_blk0 = fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1]));
            m_blk1 = fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3]));
        } else {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                if (!(kp0 < S_kv && (half_win <= 0 || abs(kp0 - qr0) <= half_win))) s_acc[n][0] = -INFINITY;
                if (!(kp1 < S_kv && (half_win <= 0 || abs(kp1 - qr0) <= half_win))) s_acc[n][1] = -INFINITY;
                if (!(kp0 < S_kv && (half_win <= 0 || abs(kp0 - qr1) <= half_win))) s_acc[n][2] = -INFINITY;
                if (!(kp1 < S_kv && (half_win <= 0 || abs(kp1 - qr1) <= half_win))) s_acc[n][3] = -INFINITY;
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffff, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffff, m_blk1, 2));

        if (m_blk0 > m_i0) {
            if (m_i0 > -INFINITY) {
                float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l_i0 *= a0;
            }
            m_i0 = m_blk0;
        }
        if (m_blk1 > m_i1) {
            if (m_i1 > -INFINITY) {
                float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l_i1 *= a1;
            }
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            float p0 = te_softmax_weight(s_acc[n][0], m_i0);
            float p1 = te_softmax_weight(s_acc[n][1], m_i0);
            float p2 = te_softmax_weight(s_acc[n][2], m_i1);
            float p3 = te_softmax_weight(s_acc[n][3], m_i1);
            l_blk0 += p0 + p1; l_blk1 += p2 + p3;
            p_reg[n * 2 + 0] = pack_f2_to_h2_u32(p0, p1);
            p_reg[n * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 1); l_blk0 += __shfl_xor_sync(0xffffffff, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 1); l_blk1 += __shfl_xor_sync(0xffffffff, l_blk1, 2);
        l_i0 += l_blk0; l_i1 += l_blk1;
        __syncthreads();

        // 4. P @ V for warp_id's 64 output columns (BK=16 -> single kk=0!)
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t b0, b1;
            tf_ldmatrix_x2_trans(b0, b1, sKV + v_ld_row * K_STRIDE + d_base + j * 8);
            mma_m16n8k16_f32(o_acc[j], p_reg, b0, b1);
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l_i0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l_i1, 1e-20f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int oc = d_base + j * 8 + t * 2;
        if (qr0 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * q_dim + q_off + oc) =
                pack_f2_to_h2_u32(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

// =========================================================================
// 4. Post-LN Residual + Optional Bias + LayerNorm (existing BERT/RoBERTa/MPNet/Nomic/GTE)
// =========================================================================
template <bool HAS_BIAS, bool WRITE_F16>
__device__ __forceinline__ void te_post_ln_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * D4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delta) + (size_t)row * D4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    const float shift = r4[0].x + __half2float(delta[(size_t)row * D]) + (HAS_BIAS ? bias[0] : 0.0f);
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i];
        float4 dv;
        unpack_h4_to_f4(d4[i], dv);
        float4 v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
        if constexpr (HAS_BIAS) {
            float4 bv = b4[i];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum  += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_sum2[16];
    __shared__ float s_mean;
    __shared__ float s_inv;

    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();

    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)D;
        float var = fmaxf(ts2 / (float)D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * D4;
    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);

    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            float4 rv = r4[i];
            float4 dv;
            unpack_h4_to_f4(d4[i], dv);
            v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
            if constexpr (HAS_BIAS) {
                float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
        }
        idx++;
        float4 lw = lnw4[i], lb = lnb4[i];
        float4 y = make_float4(
            fmaf(v.x - shift, inv, -mean * inv) * lw.x + lb.x,
            fmaf(v.y - shift, inv, -mean * inv) * lw.y + lb.y,
            fmaf(v.z - shift, inv, -mean * inv) * lw.z + lb.z,
            fmaf(v.w - shift, inv, -mean * inv) * lw.w + lb.w);
        r4[i] = y;
        if constexpr (WRITE_F16) y4[i] = pack_f4_to_h4(y);
    }
}

extern "C" __global__ void te_post_ln_attn_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_impl<(TE_HAS_O_BIAS != 0), true>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_mid_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_impl<(TE_HAS_FC2_BIAS != 0), true>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_last_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_impl<(TE_HAS_FC2_BIAS != 0), false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

// 1-warp-per-row (4 rows/block, ZERO SMEM, ZERO __syncthreads()) FP16-residual Post-LN for D <= 768
// (MiniLM-L6/BGE-small D=384 with MAX_C=4; BERT-base/BGE-base/MPNet/ELECTRA/ALBERT D=768 with MAX_C=6):
// reads xnorm (FP16) + delta (FP16) and writes xnorm (FP16) only, cutting DRAM traffic by 50% (6 vs 12 B/elem)!
template <bool HAS_BIAS, bool WRITE_F32, bool WRITE_F16, int MAX_C = 4>
__device__ __forceinline__ void te_post_ln_fp16res_w1_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (row >= dyn->M_active) return;

    const int lane = (int)threadIdx.x & 31;
    const int D4 = D >> 2;
    const size_t base4 = (size_t)row * (size_t)D4;
    uint2* x4 = reinterpret_cast<uint2*>(xnorm) + base4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delta) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    float4 loc[MAX_C];
    int cnt = 0;
    for (int i = lane; i < D4; i += 32) {
        float4 xv, dv;
        unpack_h4_to_f4(x4[i], xv);
        unpack_h4_to_f4(d4[i], dv);
        float4 v = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
        if constexpr (HAS_BIAS) {
            float4 bv = b4[i];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        loc[cnt++] = v;
    }

    const float shift = __shfl_sync(0xffffffffu, loc[0].x, 0);
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < MAX_C; ++k) {
        if (k < cnt) {
            const float4 z = make_float4(loc[k].x - shift, loc[k].y - shift, loc[k].z - shift, loc[k].w - shift);
            sum  += z.x + z.y + z.z + z.w;
            sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
        }
    }
    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    const float inv_d = 1.0f / (float)D;
    const float mean = sum * inv_d;
    const float inv  = rsqrtf(fmaxf(sum2 * inv_d - mean * mean, 0.0f) + eps);
    const float neg_mean_inv = -mean * inv;

    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
    int k = 0;
    for (int i = lane; i < D4; i += 32) {
        const float4 v = loc[k++];
        const float4 lw = lnw4[i], lb = lnb4[i];
        const float4 y = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * lw.x + lb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * lw.y + lb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * lw.z + lb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * lw.w + lb.w);
        if constexpr (WRITE_F32) r4[i] = y;
        if constexpr (WRITE_F16) x4[i] = pack_f4_to_h4(y);
    }
}

extern "C" __global__ void te_post_ln_attn_w1_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_O_BIAS != 0), false, true, 4>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_mid_w1_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_FC2_BIAS != 0), false, true, 4>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_both_w1_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_FC2_BIAS != 0), true, true, 4>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_last_w1_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_FC2_BIAS != 0), true, false, 4>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_attn_w1_768_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_O_BIAS != 0), false, true, 6>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_mid_w1_768_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_FC2_BIAS != 0), false, true, 6>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_both_w1_768_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_FC2_BIAS != 0), true, true, 6>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_last_w1_768_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_fp16res_w1_impl<(TE_HAS_FC2_BIAS != 0), true, false, 6>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

// 2-warp-per-row (64 threads/row, 2 rows/block = 128 threads, 4 float4/lane, 0 spills!)
// Post-LN for D == 1024 with an FP16 product and the residual in FP32. A residual in FP16 would cost 3% less time and make the
// error of bge-large above a few texts 1.3 times as large.
template <bool HAS_BIAS, bool WRITE_F16>
__device__ __forceinline__ void te_post_ln_w2_1024_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    const int row_in_blk = (int)threadIdx.x >> 6; // 0 or 1
    const int row = (int)blockIdx.x * 2 + row_in_blk;
    const int lid = (int)threadIdx.x & 63;        // 0..63
    const int sub_warp = lid >> 5;                // 0 or 1
    const int lane = lid & 31;
    const int D4 = D >> 2;
    const bool active = (row < dyn->M_active);
    const size_t base4 = active ? ((size_t)row * (size_t)D4) : 0;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    uint2* x4 = reinterpret_cast<uint2*>(xnorm) + base4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delta) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    __shared__ float s_shift[2];
    __shared__ float s_sum[4];
    __shared__ float s_sum2[4];

    float4 loc[4];
    int cnt = 0;
    if (active) {
        for (int i = lid; i < D4; i += 64) {
            const float4 xv = r4[i];
            float4 dv;
            unpack_h4_to_f4(d4[i], dv);
            float4 v = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
            if constexpr (HAS_BIAS) {
                float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            loc[cnt++] = v;
        }
        if (lid == 0) s_shift[row_in_blk] = loc[0].x;
    }
    __syncthreads();

    float sum = 0.0f, sum2 = 0.0f;
    const float shift = active ? s_shift[row_in_blk] : 0.0f;
    if (active) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < cnt) {
                const float4 z = make_float4(loc[k].x - shift, loc[k].y - shift, loc[k].z - shift, loc[k].w - shift);
                sum  += z.x + z.y + z.z + z.w;
                sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
            }
        }
    }
    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    if (lane == 0) {
        s_sum[row_in_blk * 2 + sub_warp]  = sum;
        s_sum2[row_in_blk * 2 + sub_warp] = sum2;
    }
    __syncthreads();
    if (!active) return;

    const float tsum  = s_sum[row_in_blk * 2]  + s_sum[row_in_blk * 2 + 1];
    const float tsum2 = s_sum2[row_in_blk * 2] + s_sum2[row_in_blk * 2 + 1];
    const float inv_d = 1.0f / (float)D;
    const float mean = tsum * inv_d;
    const float inv  = rsqrtf(fmaxf(tsum2 * inv_d - mean * mean, 0.0f) + eps);
    const float neg_mean_inv = -mean * inv;

    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
    int k = 0;
    for (int i = lid; i < D4; i += 64) {
        const float4 v = loc[k++];
        const float4 lw = lnw4[i], lb = lnb4[i];
        const float4 y = make_float4(
            fmaf(v.x - shift, inv, neg_mean_inv) * lw.x + lb.x,
            fmaf(v.y - shift, inv, neg_mean_inv) * lw.y + lb.y,
            fmaf(v.z - shift, inv, neg_mean_inv) * lw.z + lb.z,
            fmaf(v.w - shift, inv, neg_mean_inv) * lw.w + lb.w);
        r4[i] = y;
        if constexpr (WRITE_F16) x4[i] = pack_f4_to_h4(y);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void te_post_ln_attn_w2_1024_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_w2_1024_impl<(TE_HAS_O_BIAS != 0), true>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ __launch_bounds__(128, 6) void te_post_ln_ffn_mid_w2_1024_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_w2_1024_impl<(TE_HAS_FC2_BIAS != 0), true>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ __launch_bounds__(128, 6) void te_post_ln_ffn_last_w2_1024_f16(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_w2_1024_impl<(TE_HAS_FC2_BIAS != 0), false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

// Post-LN when cuBLASLt already accumulated FP32 delta directly into res (alpha=1, beta=1):
// eliminates FP16 rounding of o_proj/fc2 outputs AND cuts 1 DRAM read/write per sublayer!
template <bool HAS_BIAS, bool WRITE_F16>
__device__ __forceinline__ void te_post_ln_inplace_impl(
    float* __restrict__ res,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * D4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    const float shift = r4[0].x + (HAS_BIAS ? bias[0] : 0.0f);
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = r4[i];
        if constexpr (HAS_BIAS) {
            float4 bv = b4[i];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum  += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_sum2[16];
    __shared__ float s_mean;
    __shared__ float s_inv;

    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();

    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)D;
        float var = fmaxf(ts2 / (float)D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * D4;
    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);

    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            v = r4[i];
            if constexpr (HAS_BIAS) {
                float4 bv = b4[i];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
        }
        idx++;
        float4 lw = lnw4[i], lb = lnb4[i];
        float4 y = make_float4(
            fmaf(v.x - shift, inv, -mean * inv) * lw.x + lb.x,
            fmaf(v.y - shift, inv, -mean * inv) * lw.y + lb.y,
            fmaf(v.z - shift, inv, -mean * inv) * lw.z + lb.z,
            fmaf(v.w - shift, inv, -mean * inv) * lw.w + lb.w);
        r4[i] = y;
        if constexpr (WRITE_F16) y4[i] = pack_f4_to_h4(y);
    }
}

extern "C" __global__ void te_post_ln_attn_inplace_f16(
    float* res, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_inplace_impl<(TE_HAS_O_BIAS != 0), true>(res, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_mid_inplace_f16(
    float* res, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_inplace_impl<(TE_HAS_FC2_BIAS != 0), true>(res, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_post_ln_ffn_last_inplace_f16(
    float* res, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_post_ln_inplace_impl<(TE_HAS_FC2_BIAS != 0), false>(res, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

// =========================================================================
// 5. Pre-Norm & Post-Sublayer-Norm Kernels (ModernBERT / PLaMoBi / EmbeddingGemma-2)
// =========================================================================
// xnorm = fp16(Norm(res)), or res = Norm(res) in FP32
template <bool FINAL_INPLACE>
__device__ __forceinline__ void te_norm_impl(
    float* __restrict__ res,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * D4;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * D4;

    const float shift = TE_NORM_TYPE == 0 ? r4[0].x : 0.0f;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = r4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum  += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_sum2[16];
    __shared__ float s_mean;
    __shared__ float s_inv;

    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();

    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
#if TE_NORM_TYPE == 1
        s_mean = 0.0f;
        s_inv = rsqrtf(ts2 / (float)D + eps);
#else
        float mean = ts / (float)D;
        float var = fmaxf(ts2 / (float)D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + eps);
#endif
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
#else
    (void)ln_b;
#endif

    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 lw = lnw4[i];
        float4 lb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
        lb = lnb4[i];
#endif
        const float4 y = te_apply_norm_vec(make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift), mean, inv, lw, lb);
        if constexpr (FINAL_INPLACE) r4[i] = y;
        else y4[i] = pack_f4_to_h4(y);
    }
}

extern "C" __global__ void te_norm_f32_to_f16(
    float* res, const float* ln_w, const float* ln_b, __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_norm_impl<false>(res, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_norm_final_f32(
    float* res, const float* ln_w, const float* ln_b, __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_norm_impl<true>(res, ln_w, ln_b, xnorm, dyn, D, eps);
}

// Fused Pre-Norm Residual Add + Next Sublayer Norm (or Final Norm in-place!)
//   delta is FP32 so high-dynamic-range BF16-trained projections (e.g. PLaMoBi down_proj > 65504) never overflow FP16!
//   res = res + delta (+ bias);
//   if (FINAL_INPLACE): res = Norm(res, ln_w, ln_b)
//   else:               xnorm = fp16(Norm(res, ln_w, ln_b))
template <bool HAS_BIAS, bool FINAL_INPLACE>
__device__ __forceinline__ void te_prenorm_res_impl(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;

#if defined(TF_CUDA_CORE_FUSED_NORM) && TF_CUDA_CORE_FUSED_NORM
    if constexpr (!HAS_BIAS && !FINAL_INPLACE && !TE_RMSNORM_ADD_ONE) {
        TfFusedNormParams params{dyn->M_active, D, eps, TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS};
        tf_fused_residual_norm_impl<(TE_NORM_TYPE == 1)>(delta, res, ln_w, ln_b, res, xnorm, params);
        return;
    }
#endif

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * D4;
    const float4* d4 = reinterpret_cast<const float4*>(delta) + (size_t)row * D4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    const float shift = TE_NORM_TYPE == 0 ? (r4[0].x + d4[0].x + (HAS_BIAS ? bias[0] : 0.0f)) : 0.0f;
    __syncthreads();  // every warp reads h[0] before res can change
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i];
        float4 dv = d4[i];
        float4 v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
        if constexpr (HAS_BIAS) {
            float4 bv = b4[i];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        if constexpr (!FINAL_INPLACE) r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum  += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_sum2[16];
    __shared__ float s_mean;
    __shared__ float s_inv;

    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();

    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
#if TE_NORM_TYPE == 1
        s_mean = 0.0f;
        s_inv = rsqrtf(ts2 / (float)D + eps);
#else
        float mean = ts / (float)D;
        float var = fmaxf(ts2 / (float)D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + eps);
#endif
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * D4;
    const float4* lnw4 = reinterpret_cast<const float4*>(ln_w);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
    const float4* lnb4 = reinterpret_cast<const float4*>(ln_b);
#else
    (void)ln_b;
#endif

    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            if constexpr (!FINAL_INPLACE) {
                v = r4[i];
            } else {
                float4 rv = r4[i];
                float4 dv = d4[i];
                v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
                if constexpr (HAS_BIAS) {
                    float4 bv = b4[i];
                    v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
                }
            }
        }
        idx++;
        float4 lw = lnw4[i];
        float4 lb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
        lb = lnb4[i];
#endif
        float4 y = te_apply_norm_vec(make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift), mean, inv, lw, lb);
        if constexpr (FINAL_INPLACE) {
            r4[i] = y;
        } else {
            y4[i] = pack_f4_to_h4(y);
        }
    }
}

extern "C" __global__ void te_prenorm_res_attn_f16(
    float* res, const float* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_prenorm_res_impl<(TE_HAS_O_BIAS != 0), false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_prenorm_res_ffn_mid_f16(
    float* res, const float* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_prenorm_res_impl<(TE_HAS_FC2_BIAS != 0), false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

extern "C" __global__ void te_prenorm_res_ffn_final_f32(
    float* res, const float* delta, const float* bias, const float* ln_w, const float* ln_b,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps)
{
    te_prenorm_res_impl<(TE_HAS_FC2_BIAS != 0), true>(res, delta, bias, ln_w, ln_b, xnorm, dyn, D, eps);
}

// =========================================================================
// 5b. Fused Post-Sublayer-RMSNorm + ResAdd + Optional Scale + Next-Pre-RMSNorm (EmbeddingGemma-2!)
//     MODE 0: y = RMSNorm(delta, post_w); res = (res + y) * scale; xnorm = fp16(RMSNorm(res, next_w))
//     MODE 1: y = RMSNorm(delta, post_w); res = (res + y) * scale; xnorm = fp16(res)
//     MODE 2: y = RMSNorm(delta, post_w); res = RMSNorm((res + y) * scale, next_w)  [final norm!]
// =========================================================================
template <int MODE>
__device__ __forceinline__ void te_post_rms_res_impl(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    const float* __restrict__ next_w,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps, float layer_scale)
{
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * D4;
    const float4* d4 = reinterpret_cast<const float4*>(delta) + (size_t)row * D4;
    const float4* pw4 = reinterpret_cast<const float4*>(post_w);

    // Pass 1: compute RMS of delta
    float4 dloc[4];
    float s2_d = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 dv = d4[i];
        if (cnt < 4) dloc[cnt] = dv;
        cnt++;
        s2_d += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_inv;
    s2_d = warp_sum_f32(s2_d);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = s2_d;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float tot = 0.0f;
        for (int j = 0; j < nw; ++j) tot += s_sum[j];
        s_inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_d = s_inv;

    // Pass 2: apply post_w, add residual, apply layer_scale, optionally accumulate RMS of new res
    float s2_r = 0.0f;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * D4;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 dv = (idx < 4) ? dloc[idx] : d4[i];
        float4 y = te_apply_rms_vec(dv, inv_d, pw4[i]);
        float4 rv = r4[i];
        float4 v = make_float4(
            (rv.x + y.x) * layer_scale,
            (rv.y + y.y) * layer_scale,
            (rv.z + y.z) * layer_scale,
            (rv.w + y.w) * layer_scale);
        if constexpr (MODE != 2) r4[i] = v;
        if constexpr (MODE == 1) {
            y4[i] = pack_f4_to_h4(v);
        } else {
            if (idx < 4) dloc[idx] = v;
            s2_r += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        idx++;
    }

    if constexpr (MODE == 1) {
        (void)next_w;
        return;
    }

    s2_r = warp_sum_f32(s2_r);
    if ((tid & 31) == 0) s_sum[wid] = s2_r;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float tot = 0.0f;
        for (int j = 0; j < nw; ++j) tot += s_sum[j];
        s_inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_r = s_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(next_w);

    idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = dloc[idx];
        } else if constexpr (MODE != 2) {
            v = r4[i];
        } else {
            float4 dv = d4[i];
            float4 y = te_apply_rms_vec(dv, inv_d, pw4[i]);
            float4 rv = r4[i];
            v = make_float4(
                (rv.x + y.x) * layer_scale,
                (rv.y + y.y) * layer_scale,
                (rv.z + y.z) * layer_scale,
                (rv.w + y.w) * layer_scale);
        }
        idx++;
        float4 o = te_apply_rms_vec(v, inv_r, nw4[i]);
        if constexpr (MODE == 2) r4[i] = o;
        else y4[i] = pack_f4_to_h4(o);
    }
}

extern "C" __global__ void te_post_rms_res_prenorm_f16(
    float* res, const float* delta, const float* post_w, const float* next_w,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps, float layer_scale)
{
    te_post_rms_res_impl<0>(res, delta, post_w, next_w, xnorm, dyn, D, eps, layer_scale);
}

extern "C" __global__ void te_post_rms_res_tof16(
    float* res, const float* delta, const float* post_w, const float* next_w,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps, float layer_scale)
{
    te_post_rms_res_impl<1>(res, delta, post_w, next_w, xnorm, dyn, D, eps, layer_scale);
}

extern "C" __global__ void te_post_rms_res_final_f32(
    float* res, const float* delta, const float* post_w, const float* next_w,
    __half* xnorm, const TextEncDynParams* dyn, int D, float eps, float layer_scale)
{
    te_post_rms_res_impl<2>(res, delta, post_w, next_w, xnorm, dyn, D, eps, layer_scale);
}

// =========================================================================
// 5c. Per-Layer Embedding (PLE) Kernels (EmbeddingGemma-2)
// =========================================================================
// In-place RMSNorm over [M, L, ple_dim] -> each block owns one (m, l) slice of length ple_dim
extern "C" __global__ void te_ple_proj_norm_f16(
    __half* __restrict__ ple_all,
    const float* __restrict__ norm_w,
    const TextEncDynParams* __restrict__ dyn,
    int L, int ple_dim, float eps)
{
    int l = (int)blockIdx.y;
    int m = (int)blockIdx.x;
    if (l >= L || m >= dyn->M_active) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int P4 = ple_dim >> 2;
    uint2* p4 = reinterpret_cast<uint2*>(ple_all + ((size_t)m * L + l) * ple_dim);

    float4 loc[4];
    float s2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < P4; i += tpg) {
        float4 v;
        unpack_h4_to_f4(p4[i], v);
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_inv;
    s2 = warp_sum_f32(s2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float tot = 0.0f;
        for (int j = 0; j < nw; ++j) tot += s_sum[j];
        s_inv = rsqrtf(tot / (float)ple_dim + eps);
    }
    __syncthreads();
    float inv = s_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);

    int idx = 0;
    for (int i = tid; i < P4; i += tpg) {
        float4 v;
        if (idx < 4) v = loc[idx];
        else unpack_h4_to_f4(p4[i], v);
        idx++;
        p4[i] = pack_f4_to_h4(te_apply_rms_vec(v, inv, nw4[i]));
    }
}

// In-place gelu_tanh(gate[m, c]) * ple_all[m, l, c]
extern "C" __global__ void te_ple_gate_mul_f16(
    __half* __restrict__ gate,
    const __half* __restrict__ ple_all,
    const TextEncDynParams* __restrict__ dyn,
    int l, int L, int ple_dim)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= ple_dim || m >= dyn->M_active) return;
    uint2* gp = reinterpret_cast<uint2*>(gate + (size_t)m * ple_dim + c4);
    const uint2* pp = reinterpret_cast<const uint2*>(ple_all + ((size_t)m * L + l) * ple_dim + c4);
    float4 gv, pv;
    unpack_h4_to_f4(*gp, gv);
    unpack_h4_to_f4(*pp, pv);
    float4 y = make_float4(
        tf_gelu_tanhf(gv.x) * pv.x,
        tf_gelu_tanhf(gv.y) * pv.y,
        tf_gelu_tanhf(gv.z) * pv.z,
        tf_gelu_tanhf(gv.w) * pv.w);
    *gp = pack_f4_to_h4(y);
}

// =========================================================================
// 6. Standard FFN Bias+Act AND Gated FFN (SwiGLU / GEGLU / GEGLU_TANH)
// =========================================================================
extern "C" __global__ void te_bias_act_f16(
    __half* __restrict__ x,
    const float* __restrict__ b,
    const TextEncDynParams* __restrict__ dyn,
    int F)
{
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (m >= dyn->M_active) return;
    if ((F & 7) == 0) {
        int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
        if (c8 >= F) return;
        uint4* ptr = reinterpret_cast<uint4*>(x + (size_t)m * F + c8);
        uint4 raw = *ptr;
        float4 v0, v1;
        unpack_h4_to_f4(make_uint2(raw.x, raw.y), v0);
        unpack_h4_to_f4(make_uint2(raw.z, raw.w), v1);
#if TE_HAS_FC1_BIAS
        float4 b0 = *reinterpret_cast<const float4*>(b + c8);
        float4 b1 = *reinterpret_cast<const float4*>(b + c8 + 4);
        v0.x += b0.x; v0.y += b0.y; v0.z += b0.z; v0.w += b0.w;
        v1.x += b1.x; v1.y += b1.y; v1.z += b1.z; v1.w += b1.w;
#else
        (void)b;
#endif
        v0.x = te_act(v0.x); v0.y = te_act(v0.y); v0.z = te_act(v0.z); v0.w = te_act(v0.w);
        v1.x = te_act(v1.x); v1.y = te_act(v1.y); v1.z = te_act(v1.z); v1.w = te_act(v1.w);
        uint2 o0 = pack_f4_to_h4(v0);
        uint2 o1 = pack_f4_to_h4(v1);
        *ptr = make_uint4(o0.x, o0.y, o1.x, o1.y);
        return;
    }
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= F) return;
    if (F % 4) {
        for (int c = c4; c < F && c < c4 + 4; ++c) {
            const size_t at = (size_t)m * F + c;
            float v = __half2float(x[at]);
#if TE_HAS_FC1_BIAS
            v += b[c];
#endif
            x[at] = __float2half_rn(te_act(v));
        }
        return;
    }
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * F + c4);
    float4 v;
    unpack_h4_to_f4(*ptr, v);
#if TE_HAS_FC1_BIAS
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
#else
    (void)b;
#endif
    v.x = te_act(v.x);
    v.y = te_act(v.y);
    v.z = te_act(v.z);
    v.w = te_act(v.w);
    *ptr = pack_f4_to_h4(v);
}

extern "C" __global__ void te_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n4 = N >> 2;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<uint2*>(dst)[i] = pack_f4_to_h4(v);
        return;
    }
    int idx = (n4 << 2) + (i - n4);
    if (idx < N) dst[idx] = __float2half_rn(src[idx]);
}

// BLOCKED writes the layout of tf_cuda_lean_gemm.cuh, tiles of 64 rows and in them chunks of 32 columns.
template <bool BLOCKED>
__device__ __forceinline__ void te_gated_act_impl(
    const __half* __restrict__ up_gate, // [M_bucket, 2*F] = [up, gate]
    const float* __restrict__ fc1_b,    // optional [2*F]
    __half* __restrict__ out,           // [M_bucket, F]
    const TextEncDynParams* __restrict__ dyn,
    int F)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= F || m >= dyn->M_active) return;
    size_t in_base = (size_t)m * (size_t)(2 * F);
    if (F % 4) {
        for (int c = c4; c < F && c < c4 + 4; ++c) {
            float u = __half2float(up_gate[in_base + c]);
            float g = __half2float(up_gate[in_base + F + c]);
#if TE_HAS_FC1_BIAS
            u += fc1_b[c];
            g += fc1_b[F + c];
#endif
            out[(size_t)m * F + c] = __float2half_rn(te_act(g) * u);
        }
        return;
    }
    float4 u, g;
    unpack_h4_to_f4(*reinterpret_cast<const uint2*>(up_gate + in_base + c4), u);
    unpack_h4_to_f4(*reinterpret_cast<const uint2*>(up_gate + in_base + F + c4), g);
#if TE_HAS_FC1_BIAS
    float4 bu = *reinterpret_cast<const float4*>(fc1_b + c4);
    float4 bg = *reinterpret_cast<const float4*>(fc1_b + F + c4);
    u.x += bu.x; u.y += bu.y; u.z += bu.z; u.w += bu.w;
    g.x += bg.x; g.y += bg.y; g.z += bg.z; g.w += bg.w;
#else
    (void)fc1_b;
#endif
    float4 y = make_float4(te_act(g.x) * u.x, te_act(g.y) * u.y, te_act(g.z) * u.z, te_act(g.w) * u.w);
    const size_t at = BLOCKED ? (size_t)(m >> 6) * 64 * F + (c4 >> 5) * 2048 + (m & 63) * 32 + (c4 & 31) : (size_t)m * F + c4;
    *reinterpret_cast<uint2*>(out + at) = pack_f4_to_h4(y);
}
extern "C" __global__ void te_gated_act_f16(
    const __half* __restrict__ up_gate, const float* __restrict__ fc1_b, __half* __restrict__ out,
    const TextEncDynParams* __restrict__ dyn, int F) { te_gated_act_impl<false>(up_gate, fc1_b, out, dyn, F); }
#if !TF_HAS_MMA_SM80
extern "C" __global__ void te_gated_act_blocked_f16(
    const __half* __restrict__ up_gate, const float* __restrict__ fc1_b, __half* __restrict__ out,
    const TextEncDynParams* __restrict__ dyn, int F) { te_gated_act_impl<true>(up_gate, fc1_b, out, dyn, F); }
#endif

// =========================================================================
// 7. Pooling, Reranker Classification Heads, and Dense Projection L2 Norm
// =========================================================================
extern "C" __global__ void te_pool_cls_f32(
    const float* __restrict__ res,
    const int* __restrict__ cu_seqlens,
    float* __restrict__ out,
    const TextEncDynParams* __restrict__ dyn,
    int D, int force_no_l2)
{
    int b = (int)blockIdx.x;
    if (b >= dyn->B) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int cls_row = cu_seqlens[b];
    const float* src = res + (size_t)cls_row * D;
    float* dst = out + (size_t)b * D;

    int do_l2 = force_no_l2 ? 0 : dyn->l2_norm;
    if (!do_l2) {
        for (int i = tid; i < D; i += tpg) dst[i] = src[i];
        return;
    }
    float s2 = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float v = src[i];
        s2 += v * v;
    }
    __shared__ float s_sum[16];
    __shared__ float s_inv;
    s2 = warp_sum_f32(s2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nw; ++j) t += s_sum[j];
        s_inv = rsqrtf(fmaxf(t, 1e-12f));
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D; i += tpg) dst[i] = src[i] * inv;
}

extern "C" __global__ void te_pool_mean_f32(
    const float* __restrict__ res,
    const int* __restrict__ cu_seqlens,
    float* __restrict__ out,
    const TextEncDynParams* __restrict__ dyn,
    int D, int force_no_l2)
{
    int b = (int)blockIdx.x;
    if (b >= dyn->B) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int start = cu_seqlens[b];
    int end = cu_seqlens[b + 1];
    float inv_len = 1.0f / fmaxf((float)(end - start), 1.0f);
    int D4 = D >> 2;
    float4* dst4 = reinterpret_cast<float4*>(out) + (size_t)b * D4;

    float s2 = 0.0f;
    for (int i = tid; i < D4; i += tpg) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int r = start; r < end; ++r) {
            float4 rv = (reinterpret_cast<const float4*>(res) + (size_t)r * D4)[i];
            acc.x += rv.x; acc.y += rv.y; acc.z += rv.z; acc.w += rv.w;
        }
        float4 v = make_float4(acc.x * inv_len, acc.y * inv_len, acc.z * inv_len, acc.w * inv_len);
        dst4[i] = v;
        s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (force_no_l2 || !dyn->l2_norm) return;

    __shared__ float s_sum[16];
    __shared__ float s_inv;
    s2 = warp_sum_f32(s2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nw; ++j) t += s_sum[j];
        s_inv = rsqrtf(fmaxf(t, 1e-12f));
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = dst4[i];
        dst4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
}

extern "C" __global__ void te_l2_norm_f32(
    float* __restrict__ out,
    const TextEncDynParams* __restrict__ dyn,
    int out_dim)
{
    int b = (int)blockIdx.x;
    if (b >= dyn->B || !dyn->l2_norm) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    float* row = out + (size_t)b * out_dim;

    float s2 = 0.0f;
    for (int i = tid; i < out_dim; i += tpg) {
        float v = row[i];
        s2 += v * v;
    }
    __shared__ float s_sum[16];
    __shared__ float s_inv;
    s2 = warp_sum_f32(s2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nw; ++j) t += s_sum[j];
        s_inv = rsqrtf(fmaxf(t, 1e-12f));
    }
    __syncthreads();
    float inv = s_inv;
    for (int i = tid; i < out_dim; i += tpg) row[i] *= inv;
}

extern "C" __global__ void te_rerank_tanh_proj_f32(
    const float* __restrict__ dense_out,
    const float* __restrict__ dense_b,
    const float* __restrict__ out_proj_w,
    const float* __restrict__ out_proj_b,
    float* __restrict__ logits_out,
    const TextEncDynParams* __restrict__ dyn,
    int D, int num_labels)
{
    int c = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (c >= num_labels || b >= dyn->B) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    const float* xr = dense_out + (size_t)b * D;
    const float* wr = out_proj_w + (size_t)c * D;
    float acc = 0.0f;
    for (int i = tid; i < D; i += tpg) {
        float h = TE_DEBERTA_HEAD ? te_head_act(xr[i] + dense_b[i])
                                  : te_tanh_safe(xr[i] + dense_b[i]);
        acc += h * wr[i];
    }

    __shared__ float s_sum[16];
    acc = warp_sum_f32(acc);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float t = out_proj_b[c];
        for (int j = 0; j < nw; ++j) t += s_sum[j];
        logits_out[b * num_labels + c] = t;
    }
}

// Add emb_proj bias in-place to d_res (FP32) and mirror to d_xnorm (FP16) for ELECTRA / ALBERT
extern "C" __global__ void te_emb_proj_bias_f32_to_f16(
    float* __restrict__ res,
    const float* __restrict__ bias,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int D)
{
    int row = (int)blockIdx.x;
    if (row >= dyn->M_active) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    size_t base4 = ((size_t)row * D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = r4[i], bv = b4[i];
        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        r4[i] = v;
        y4[i] = pack_f4_to_h4(v);
    }
}

// ModernBERT Classification Head Step 1: in-place optional bias + head_act + LayerNorm/RMSNorm
extern "C" __global__ void te_modernbert_head_norm_f32(
    float* __restrict__ dense_io,
    const float* __restrict__ dense_b,
    const float* __restrict__ norm_w,
    const float* __restrict__ norm_b,
    const TextEncDynParams* __restrict__ dyn,
    int D, float eps)
{
    int b = (int)blockIdx.x;
    if (b >= (TE_TOKEN_OUTPUT ? dyn->M_active : dyn->B)) return;

    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int D4 = D >> 2;
    float4* x4 = reinterpret_cast<float4*>(dense_io) + (size_t)b * D4;

#if TE_NORM_TYPE == 1
    const float shift = 0.0f;
#else
    __shared__ float s_shift;
    if (tid == 0) {
        float first = x4[0].x;
#if TE_HAS_CLS_DENSE_BIAS
        first += dense_b[0];
#endif
        s_shift = te_head_act(first);
    }
    __syncthreads();
    const float shift = s_shift;
#endif
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = x4[i];
#if TE_HAS_CLS_DENSE_BIAS
        float4 bv = reinterpret_cast<const float4*>(dense_b)[i];
        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
#else
        (void)dense_b;
#endif
        v.x = te_head_act(v.x);
        v.y = te_head_act(v.y);
        v.z = te_head_act(v.z);
        v.w = te_head_act(v.w);
        if (cnt < 4) loc[cnt] = v;
        else x4[i] = v;
        cnt++;
        const float4 z = make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift);
        sum  += z.x + z.y + z.z + z.w;
        sum2 += z.x * z.x + z.y * z.y + z.z * z.z + z.w * z.w;
    }

    __shared__ float s_sum[16];
    __shared__ float s_sum2[16];
    __shared__ float s_mean;
    __shared__ float s_inv;

    sum  = warp_sum_f32(sum);
    sum2 = warp_sum_f32(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        int nw = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
#if TE_NORM_TYPE == 1
        s_mean = 0.0f;
        s_inv = rsqrtf(ts2 / (float)D + eps);
#else
        float mean = ts / (float)D;
        float var = fmaxf(ts2 / (float)D - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrtf(var + eps);
#endif
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
    const float4* nb4 = reinterpret_cast<const float4*>(norm_b);
#else
    (void)norm_b;
#endif

    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : x4[i];
        idx++;
        float4 lw = nw4[i];
        float4 lb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS
        lb = nb4[i];
#endif
        x4[i] = te_apply_norm_vec(make_float4(v.x - shift, v.y - shift, v.z - shift, v.w - shift), mean, inv, lw, lb);
    }
}

// ModernBERT Classification Head Step 2: linear classifier projection + bias -> logits
// One warp per row works out all labels, so a row of the encoder output is read once however many labels there are.
extern "C" __global__ __launch_bounds__(128) void te_head_linear_proj_f32(
    const float* __restrict__ head_in,
    const float* __restrict__ out_w,
    const float* __restrict__ out_b,
    float* __restrict__ logits_out,
    const TextEncDynParams* __restrict__ dyn,
    int D, int num_labels)
{
    constexpr int kLabels = 8;  // sums held at a time
    const int row = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5), lane = (int)threadIdx.x & 31;
    if (row >= (TE_TOKEN_OUTPUT ? dyn->M_active : dyn->B)) return;
    const float* x = head_in + (size_t)row * D;
    const bool aligned = (D & 3) == 0;  // otherwise rows do not start at a multiple of 16 bytes
    for (int first = 0; first < num_labels; first += kLabels) {
        const int count = min(kLabels, num_labels - first);
        float acc[kLabels] = {};
        for (int i = lane * 4; i < D; i += 128) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (aligned) v = *reinterpret_cast<const float4*>(x + i);
            else for (int j = i; j < D; ++j) (&v.x)[j - i] = x[j];
            for (int c = 0; c < count; ++c) {
                const float* w = out_w + (size_t)(first + c) * D + i;
                if (aligned) {
                    const float4 q = *reinterpret_cast<const float4*>(w);
                    acc[c] += v.x * q.x + v.y * q.y + v.z * q.z + v.w * q.w;
                } else {
                    for (int j = 0; j < 4 && i + j < D; ++j) acc[c] += (&v.x)[j] * w[j];
                }
            }
        }
        for (int c = 0; c < count; ++c) {
            const float t = warp_sum_f32(acc[c]);
            if (lane == 0) logits_out[(size_t)row * num_labels + first + c] = t + out_b[first + c];
        }
    }
}

// Four packed queries share a K/V tile, with one warp per softmax row.
extern "C" __global__ void te_attention_online(
    const __half* qkv, const float* bias, const int* cu, const unsigned* tiles,
    const __half* relative, const int* rel_lut, __half* out, const TextEncDynParams* dyn,
    int H, int Hkv, int D, float scale, int window, float softcap, int rel_center, int tile_size,
    const int* positions, const int* k_lens, const float* rel_shift)
{
    if (blockIdx.x >= (unsigned)dyn->total_q_tiles) return;
    constexpr int KeyTile = 8, RowsPerBlock = 4;
    extern __shared__ __half shared[];
    __half* sk = shared;
    __half* sv = shared + KeyTile * D;
    const unsigned tile = tiles[blockIdx.x];
    const int b = (int)(tile >> 16), h = (int)blockIdx.y;
    const int start = cu[b], end = cu[b + 1];
    const int kv_end = (k_lens != nullptr) ? (start + k_lens[b]) : end;
    const int thread = (int)threadIdx.x, lane = thread & 31;
    const int tileStart = start + (int)(tile & 0xffff) * tile_size;
    const int qd = H * D, kd = Hkv * D, stride = qd + 2 * kd;
    const int qh = h * D, kh = qd + (h / (H / Hkv)) * D, vh = kh + kd;

    for (int offset = 0; offset < tile_size; offset += RowsPerBlock) {
        const int qstart = tileStart + offset;
        if (qstart >= end) break;
        const int row = qstart + thread / 32;
        const int first = window ? max(start, qstart - window) : start;
        const int last = window ? min(kv_end, qstart + RowsPerBlock + window) : kv_end;

        float q[16], acc[16] = {};
        for (int d = lane, j = 0; d < D; d += 32, ++j)
            q[j] = __half2float(qkv[(size_t)min(row, end - 1) * stride + qh + d]) +
                (TE_ATTN_FUSES_QKV_BIAS ? bias[qh + d] : 0.0f);

        float m = -3.402823466e+38f, l = 0.0f;
        for (int kstart = first; kstart < last; kstart += KeyTile) {
            const int nk = min(KeyTile, last - kstart);
            for (int i = thread; i < nk * D; i += 128) {
                const size_t base = (size_t)(kstart + i / D) * stride + i % D;
                sk[i] = qkv[base + kh];
                sv[i] = qkv[base + vh];
            }
            __syncthreads();
            if (row < end) for (int j = 0; j < nk; ++j) {
                const int krow = kstart + j;
                const int distance = positions[row] - positions[krow];
                if (window && abs(distance) > window) continue;
                const size_t bucket = rel_center >= 0 ? (size_t)rel_lut[rel_center + distance] : 0;
                const size_t rbase = bucket * 2 * qd + qh;
                float dot = 0.0f;
                for (int d = lane, i = 0; d < D; d += 32, ++i) {
                    const float k = __half2float(sk[j * D + d]) +
                        (TE_ATTN_FUSES_QKV_BIAS ? bias[kh + d] : 0.0f);
                    dot += q[i] * k;
                    if (rel_center >= 0) dot += q[i] * __half2float(relative[rbase + qd + d]) +
                        k * __half2float(relative[rbase + d]);
                }
                float score = warp_sum_f32(dot) * scale;
                if (rel_shift != nullptr) score += rel_shift[bucket * H + h];
                if (softcap > 0) score = softcap * te_tanh_safe(score / softcap);
                const float next = fmaxf(m, score);
                const float prev = expf(m - next), weight = expf(score - next);
                for (int d = lane, i = 0; d < D; d += 32, ++i) {
                    const float v = __half2float(sv[j * D + d]) +
                        (TE_ATTN_FUSES_QKV_BIAS ? bias[vh + d] : 0.0f);
                    acc[i] = fmaf(prev, acc[i], weight * v);
                }
                l = fmaf(prev, l, weight);
                m = next;
            }
            __syncthreads();
        }
        if (row < end) for (int d = lane, i = 0; d < D; d += 32, ++i)
            out[(size_t)row * qd + qh + d] = __float2half_rn(acc[i] / l);
    }
}

// One pass on tensors of a caller. The first kernel takes it as an argument and leaves a copy on the card for the last
// ones, so that one captured graph serves every caller tensor and every [B, S] of its bucket. Mirrored in tf_text_enc_engine.cpp.
struct TeIoPtrs {
    const void* ids;             // [B, stride], int32 or int64. Null: only the mask is read.
    const void* types;           // as ids, or null for zeros
    const void* mask;            // [B, stride] of mask_bytes wide elements, or null
    void* out;
    const void* pool_w;
    const void* pool_b;
    void* pool_out;
    long long* facts;            // host memory: for each row the ticket (high half) and what the mask looks like (low)
    unsigned long long mask_one; // the bit pattern of a one in the type of the mask
    int B, S, stride, n_out, l2, ticket;
    int ids_i64, types_i64, mask_bytes;
};

extern "C" __global__ void te_i64_to_i32(
    const long long* __restrict__ src,
    int* __restrict__ dst,
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < N) dst[i] = (int)src[i];
}

__device__ __forceinline__ unsigned long long te_load_bits(const void* p, int bytes, long long i) {
    if (bytes == 8) return reinterpret_cast<const unsigned long long*>(p)[i];
    if (bytes == 4) return reinterpret_cast<const unsigned int*>(p)[i];
    if (bytes == 2) return reinterpret_cast<const unsigned short*>(p)[i];
    return reinterpret_cast<const unsigned char*>(p)[i];
}

__device__ __forceinline__ int te_load_id(const void* p, int i64, long long i) {
    return i64 ? (int)reinterpret_cast<const long long*>(p)[i] : reinterpret_cast<const int*>(p)[i];
}

// The first kernel of a pass over B rows of S tokens each, one block per row. It copies the ids and types of the caller
// and writes the layout that the other kernels follow, so a new shape needs no upload. It also tells the host what the
// attention mask looks like: the number of leading ones of a row (0: none), -1 for a value other than 0 and 1, -2 for a
// one after a zero. Each row is one 8-byte store that carries the ticket of this pass, so the card needs no fence.
extern "C" __global__ void te_inputs_io(
    TeIoPtrs io, TeIoPtrs* __restrict__ io_copy,
    int* __restrict__ ids, int* __restrict__ types, int* __restrict__ pos,
    int* __restrict__ cu_seqlens, unsigned int* __restrict__ q_tile_desc, TextEncDynParams* __restrict__ dyn,
    int q_tile)
{
    __shared__ int s_ones, s_last, s_odd;
    const int b = (int)blockIdx.x, S = io.S;
    if (b >= io.B) return;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const long long row = (long long)b * io.stride;
    if (io.ids != nullptr) {
        const int base = b * S, tiles = (S + q_tile - 1) / q_tile;
        for (int p = tid; p < S; p += (int)blockDim.x) {
            ids[base + p] = te_load_id(io.ids, io.ids_i64, row + p);
            types[base + p] = io.types != nullptr ? te_load_id(io.types, io.types_i64, row + p) : 0;
            pos[base + p] = p;
        }
        for (int t = tid; t < tiles; t += (int)blockDim.x) q_tile_desc[b * tiles + t] = ((unsigned)b << 16) | (unsigned)t;
        if (tid == 0) {
            cu_seqlens[b] = base;
            if (b == io.B - 1) cu_seqlens[io.B] = io.B * S;
            if (b == 0) {
                *io_copy = io;
                dyn[0] = TextEncDynParams{io.B * S, io.B, io.B * tiles, io.l2};
                dyn[1] = TextEncDynParams{io.B, io.B, io.B, io.l2};  // one row and one tile per sequence
            }
        }
    }
    if (io.mask == nullptr) return;
    if (tid == 0) { s_ones = 0; s_last = -1; s_odd = 0; }
    __syncthreads();
    int ones = 0, last = -1, odd = 0;
    for (int p0 = tid - lane; p0 < S; p0 += (int)blockDim.x) {
        const int p = p0 + lane;
        const unsigned long long v = p < S ? te_load_bits(io.mask, io.mask_bytes, row + p) : 0ull;
        const unsigned int hit = __ballot_sync(0xffffffffu, v == io.mask_one);
        odd |= __any_sync(0xffffffffu, v != 0ull && v != io.mask_one);
        ones += __popc(hit);
        if (hit) last = p0 + 31 - __clz(hit);
    }
    if (lane == 0) {
        atomicAdd(&s_ones, ones);
        atomicMax(&s_last, last);
        atomicOr(&s_odd, odd);
    }
    __syncthreads();
    if (tid == 0) {
        const int fact = s_odd ? -1 : (s_ones != s_last + 1 ? -2 : s_ones);
        *(volatile long long*)&io.facts[b] = ((long long)io.ticket << 32) | (unsigned int)fact;
    }
}

// Packs the first cu_seqlens[b + 1] - cu_seqlens[b] tokens of each row of [B, stride], one block per row.
extern "C" __global__ void te_gather_rows(
    const void* __restrict__ src_ids, const void* __restrict__ src_types,
    const int* __restrict__ cu_seqlens, int* __restrict__ ids, int* __restrict__ types,
    int stride, int ids_i64, int types_i64)
{
    const int b = (int)blockIdx.x, base = cu_seqlens[b], len = cu_seqlens[b + 1] - base;
    const long long row = (long long)b * stride;
    for (int p = (int)threadIdx.x; p < len; p += (int)blockDim.x) {
        ids[base + p] = te_load_id(src_ids, ids_i64, row + p);
        types[base + p] = src_types != nullptr ? te_load_id(src_types, types_i64, row + p) : 0;
    }
}

extern "C" __global__ void te_f32_to_f16_io(
    const float* __restrict__ src,
    const TeIoPtrs* __restrict__ io)
{
    const int N = io->n_out;
    __half* dst = reinterpret_cast<__half*>(io->out);
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n4 = N >> 2;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<uint2*>(dst)[i] = pack_f4_to_h4(v);
        return;
    }
    int idx = (n4 << 2) + (i - n4);
    if (idx < N) dst[idx] = __float2half_rn(src[idx]);
}

extern "C" __global__ void te_copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n4 = N >> 2;
    if (i < n4) {
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
        return;
    }
    int idx = (n4 << 2) + (i - n4);
    if (idx < N) dst[idx] = src[idx];
}

extern "C" __global__ void te_copy_f32_io(
    const float* __restrict__ src,
    const TeIoPtrs* __restrict__ io)
{
    const int N = io->n_out;
    float* dst = reinterpret_cast<float*>(io->out);
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n4 = N >> 2;
    if (i < n4) {
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
        return;
    }
    int idx = (n4 << 2) + (i - n4);
    if (idx < N) dst[idx] = src[idx];
}

// Fused CLS Pooler GEMV + Tanh (FP32 res -> FP16 pooled) for small-batch Bert/MPNet/RoBERTa/ALBERT:
// 1 warp per output channel (4 warps/block), 0 SMEM, reads live PyTorch FP16 pooler weights.
__device__ __forceinline__ void te_pooler_gemv_tanh_f16_impl(
    const float* __restrict__ res,
    const int* __restrict__ cu_seqlens,
    const __half* __restrict__ pool_w,
    const __half* __restrict__ pool_b,
    __half* __restrict__ pool_out,
    int B, int D)
{
    int b = (int)blockIdx.y;
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int c = (int)blockIdx.x * 4 + warp_id;
    if (b >= B || c >= D) return;

    int row = cu_seqlens[b];
    int D4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(res + (size_t)row * D);
    const uint2* w4 = reinterpret_cast<const uint2*>(pool_w + (size_t)c * D);
    float acc = 0.0f;
    for (int i = lane; i < D4; i += 32) {
        float4 xv = x4[i];
        float4 wv;
        unpack_h4_to_f4(w4[i], wv);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) {
        if (pool_b != nullptr) acc += __half2float(pool_b[c]);
        pool_out[(size_t)b * D + c] = __float2half_rn(te_tanh_safe(acc));
    }
}

extern "C" __global__ void te_pooler_gemv_tanh_f16(
    const float* __restrict__ res,
    const int* __restrict__ cu_seqlens,
    const __half* __restrict__ pool_w,
    const __half* __restrict__ pool_b,
    __half* __restrict__ pool_out,
    int B, int D)
{
    te_pooler_gemv_tanh_f16_impl(res, cu_seqlens, pool_w, pool_b, pool_out, B, D);
}

extern "C" __global__ void te_pooler_gemv_tanh_f16_io(
    const float* __restrict__ res,
    const int* __restrict__ cu_seqlens,
    const TeIoPtrs* __restrict__ io,
    int D)
{
    te_pooler_gemv_tanh_f16_impl(
        res, cu_seqlens,
        reinterpret_cast<const __half*>(io->pool_w),
        reinterpret_cast<const __half*>(io->pool_b),
        reinterpret_cast<__half*>(io->pool_out),
        io->B, D);
}

// =========================================================================
// 9. Ampere+ Small-M (M <= 128) Fused TensorCore GEMM + Zero-SMEM 1-Warp Post-LN Suite
//    - te_smallm_gemm_128x64_sk_f32: 8 warps (256T), 3-stage cp.async, XOR-swizzled 0-conflict SMEM
//      (beats cuBLASLt+splitKreduce on OutProj/384D FC2: 4.24us / 6.90us / 8.30us!).
//    - te_smallm_gemm_64x64_bias_act_f16: 4 warps (128T), 3-stage cp.async, XOR-swizzled SMEM,
//      48..128 CTAs on 82 SMs fusing FC1 + bias + exact/tanh GELU in registers.
//    - te_post_ln_*_w1_f32_{384,768,1024} & te_splitk_post_ln_*_w1_{384,768,1024}:
//      1 warp per row (32T/blk -> M CTAs), ZERO SMEM, ZERO __syncthreads(), ZERO stack frame,
//      100% bit-exact FP32 residual precision!
// =========================================================================
extern "C" __global__ __launch_bounds__(256, 2) void te_smallm_gemm_128x64_sk_f32(
    const __half* __restrict__ A,
    const __half* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K, int split_k)
{
#if TF_HAS_MMA_SM80
    const int n0 = (int)blockIdx.x * 64;
    const int sk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1; // 0..3 -> row wm*32
    const int wn = wid & 1;  // 0..1 -> col wn*32

    __shared__ __align__(16) __half sA[3][128 * 32];
    __shared__ __align__(16) __half sB[3][64 * 32];

    const int ld_r = tid >> 2;
    const int ld_c = tid & 3;
    const int sw_a0 = (ld_c ^ ((ld_r >> 1) & 3)) << 3;
    const int sw_a1 = (ld_c ^ (((ld_r + 64) >> 1) & 3)) << 3;
    const bool valid_a0 = (ld_r < M);
    const bool valid_a1 = (ld_r + 64 < M);

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int k_chunk = K / split_k;
    const int k_beg = sk * k_chunk;
    const int n_steps = k_chunk >> 5;
    auto load_stage = [&](int step, int st) {
        const int k0 = k_beg + (step << 5);
        tf_cp_async_16_zero(sA[st] + ld_r * 32 + sw_a0,
                            A + (size_t)(valid_a0 ? ld_r : 0) * K + k0 + (ld_c << 3), valid_a0);
        tf_cp_async_16_zero(sA[st] + (ld_r + 64) * 32 + sw_a1,
                            A + (size_t)(valid_a1 ? (ld_r + 64) : 0) * K + k0 + (ld_c << 3), valid_a1);
        tf_cp_async_16_zero(sB[st] + ld_r * 32 + sw_a0,
                            W + (size_t)(n0 + ld_r) * K + k0 + (ld_c << 3), true);
        tf_cp_async_commit();
    };
    load_stage(0, 0);
    if (n_steps > 1) load_stage(1, 1);

    const int a_r = lane & 15;
    const int a_c_hi = lane >> 4;
    const int b_r = lane & 7;
    const int b_c_hi = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        if (step + 2 < n_steps) load_stage(step + 2, (step + 2) % 3);
        const int rem = n_steps - 1 - step;
        if (rem >= 2) tf_cp_async_wait_group<2>();
        else if (rem == 1) tf_cp_async_wait_group<1>();
        else tf_cp_async_wait_all();
        __syncthreads();

        const __half* pA = sA[step % 3];
        const __half* pB = sB[step % 3];
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r = wm * 32 + im * 16 + a_r;
                const int c = ((kk * 2 + a_c_hi) ^ ((r >> 1) & 3)) << 3;
                tf_ldmatrix_x4(a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], pA + r * 32 + c);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int r = wn * 32 + in * 8 + b_r;
                const int c = ((kk * 2 + b_c_hi) ^ ((r >> 1) & 3)) << 3;
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, pB + r * 32 + c);
                mma_m16n8k16_f32(acc[0][in], a_reg[0], b0, b1);
                mma_m16n8k16_f32(acc[1][in], a_reg[1], b0, b1);
            }
        }
        __syncthreads();
    }

    float* base = C + (size_t)sk * (size_t)M * (size_t)N;
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int col = n0 + wn * 32 + in * 8 + t * 2;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = wm * 32 + im * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(base + (size_t)r0 * N + col) = make_float2(acc[im][in][0], acc[im][in][1]);
            if (r1 < M) *reinterpret_cast<float2*>(base + (size_t)r1 * N + col) = make_float2(acc[im][in][2], acc[im][in][3]);
        }
    }
#else
    const int n0 = (int)blockIdx.x * 64;
    const int sk = (int)blockIdx.y;
    const int k_chunk = K / split_k;
    const int k_beg = sk * k_chunk;
    const int k_end = k_beg + k_chunk;
    float* base = C + (size_t)sk * (size_t)M * (size_t)N;
    for (int idx = (int)threadIdx.x; idx < M * 64; idx += (int)blockDim.x) {
        const int r = idx >> 6;
        const int c = n0 + (idx & 63);
        float s = 0.0f;
        for (int k = k_beg; k < k_end; ++k)
            s = fmaf(__half2float(A[(size_t)r * K + k]), __half2float(W[(size_t)c * K + k]), s);
        base[(size_t)r * N + c] = s;
    }
#endif
}

template <bool APPLY_ACT>
__device__ __forceinline__ void te_smallm_gemm_128x32x64_f16_impl(
    const __half* __restrict__ A,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    __half* __restrict__ C,
    int M, int N, int K)
{
#if TF_HAS_MMA_SM80
    const int n0 = (int)blockIdx.x * 32;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;   // 0..3 -> row wid*32
    const int lane = tid & 31;

    __shared__ __align__(16) __half sA[2][128 * 64];
    __shared__ __align__(16) __half sB[2][32 * 64];

    const int ld_r = tid >> 3;  // 0..15
    const int ld_c = tid & 7;   // 0..7 (x8 halves = 128B/row coalesced!)

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int n_steps = K >> 6;
    auto load_stage = [&](int step, int st) {
        const int k0 = step << 6;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = ld_r + p * 16;
            const int sw = (ld_c ^ (r & 7)) << 3;
            const bool va = (r < M);
            tf_cp_async_16_zero(sA[st] + r * 64 + sw,
                                A + (size_t)(va ? r : 0) * K + k0 + (ld_c << 3), va);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = ld_r + p * 16;
            const int sw = (ld_c ^ (r & 7)) << 3;
            tf_cp_async_16_zero(sB[st] + r * 64 + sw,
                                W + (size_t)(n0 + r) * K + k0 + (ld_c << 3), true);
        }
        tf_cp_async_commit();
    };
    load_stage(0, 0);

    const int a_r = lane & 15;
    const int a_c_hi = lane >> 4;
    const int b_r = lane & 7;
    const int b_c_hi = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        if (step + 1 < n_steps) {
            load_stage(step + 1, cur ^ 1);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        const __half* pA = sA[cur];
        const __half* pB = sB[cur];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r = wid * 32 + im * 16 + a_r;
                const int c = ((kk * 2 + a_c_hi) ^ (r & 7)) << 3;
                tf_ldmatrix_x4(a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], pA + r * 64 + c);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int r = in * 8 + b_r;
                const int c = ((kk * 2 + b_c_hi) ^ (r & 7)) << 3;
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, pB + r * 64 + c);
                mma_m16n8k16_f32(acc[0][in], a_reg[0], b0, b1);
                mma_m16n8k16_f32(acc[1][in], a_reg[1], b0, b1);
            }
        }
        __syncthreads();
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int col = n0 + in * 8 + t * 2;
        float b0 = 0.0f, b1 = 0.0f;
        if (bias != nullptr) {
            float2 bv = *reinterpret_cast<const float2*>(bias + col);
            b0 = bv.x; b1 = bv.y;
        }
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = wid * 32 + im * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) {
                float v0 = acc[im][in][0] + b0;
                float v1 = acc[im][in][1] + b1;
                if constexpr (APPLY_ACT) { v0 = te_act(v0); v1 = te_act(v1); }
                *reinterpret_cast<uint32_t*>(C + (size_t)r0 * N + col) = pack_f2_to_h2_u32(v0, v1);
            }
            if (r1 < M) {
                float v2 = acc[im][in][2] + b0;
                float v3 = acc[im][in][3] + b1;
                if constexpr (APPLY_ACT) { v2 = te_act(v2); v3 = te_act(v3); }
                *reinterpret_cast<uint32_t*>(C + (size_t)r1 * N + col) = pack_f2_to_h2_u32(v2, v3);
            }
        }
    }
#else
    const int n0 = (int)blockIdx.x * 32;
    for (int idx = (int)threadIdx.x; idx < M * 32; idx += (int)blockDim.x) {
        const int r = idx >> 5;
        const int c = n0 + (idx & 31);
        float s = 0.0f;
        for (int k = 0; k < K; ++k)
            s = fmaf(__half2float(A[(size_t)r * K + k]), __half2float(W[(size_t)c * K + k]), s);
        if (bias != nullptr) s += bias[c];
        if constexpr (APPLY_ACT) s = te_act(s);
        C[(size_t)r * N + c] = __float2half_rn(s);
    }
#endif
}

extern "C" __global__ __launch_bounds__(128, 2) void te_smallm_gemm_128x32x64_bias_act_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    __half* __restrict__ C,
    int M, int N, int K)
{
    te_smallm_gemm_128x32x64_f16_impl<true>(A, W, bias, C, M, N, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void te_smallm_gemm_128x32x64_bias_f16(
    const __half* __restrict__ A,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    __half* __restrict__ C,
    int M, int N, int K)
{
    te_smallm_gemm_128x32x64_f16_impl<false>(A, W, bias, C, M, N, K);
}

// 4-warp (128T) BM=128, BN=32, BK=64 split-K FP32 output GEMM:
// 128B-coalesced loads, 40 KB SMEM -> 2 CTAs/SM, halves d_smallm_sk traffic on 768D & unlocks 1024D FC2!
extern "C" __global__ __launch_bounds__(128, 2) void te_smallm_gemm_128x32x64_sk_f32(
    const __half* __restrict__ A,
    const __half* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K, int split_k)
{
#if TF_HAS_MMA_SM80
    const int n0 = (int)blockIdx.x * 32;
    const int sk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half sA[2][128 * 64];
    __shared__ __align__(16) __half sB[2][32 * 64];

    const int ld_r = tid >> 3;
    const int ld_c = tid & 7;

    float acc[2][4][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    const int k_chunk = K / split_k;
    const int k_beg = sk * k_chunk;
    const int n_steps = k_chunk >> 6;
    auto load_stage = [&](int step, int st) {
        const int k0 = k_beg + (step << 6);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int r = ld_r + p * 16;
            const int sw = (ld_c ^ (r & 7)) << 3;
            const bool va = (r < M);
            tf_cp_async_16_zero(sA[st] + r * 64 + sw,
                                A + (size_t)(va ? r : 0) * K + k0 + (ld_c << 3), va);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = ld_r + p * 16;
            const int sw = (ld_c ^ (r & 7)) << 3;
            tf_cp_async_16_zero(sB[st] + r * 64 + sw,
                                W + (size_t)(n0 + r) * K + k0 + (ld_c << 3), true);
        }
        tf_cp_async_commit();
    };
    load_stage(0, 0);

    const int a_r = lane & 15;
    const int a_c_hi = lane >> 4;
    const int b_r = lane & 7;
    const int b_c_hi = (lane >> 3) & 1;

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        if (step + 1 < n_steps) {
            load_stage(step + 1, cur ^ 1);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        const __half* pA = sA[cur];
        const __half* pB = sB[cur];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                const int r = wid * 32 + im * 16 + a_r;
                const int c = ((kk * 2 + a_c_hi) ^ (r & 7)) << 3;
                tf_ldmatrix_x4(a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], pA + r * 64 + c);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                const int r = in * 8 + b_r;
                const int c = ((kk * 2 + b_c_hi) ^ (r & 7)) << 3;
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, pB + r * 64 + c);
                mma_m16n8k16_f32(acc[0][in], a_reg[0], b0, b1);
                mma_m16n8k16_f32(acc[1][in], a_reg[1], b0, b1);
            }
        }
        __syncthreads();
    }

    float* base = C + (size_t)sk * (size_t)M * (size_t)N;
    const int g = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int in = 0; in < 4; ++in) {
        const int col = n0 + in * 8 + t * 2;
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            const int r0 = wid * 32 + im * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(base + (size_t)r0 * N + col) = make_float2(acc[im][in][0], acc[im][in][1]);
            if (r1 < M) *reinterpret_cast<float2*>(base + (size_t)r1 * N + col) = make_float2(acc[im][in][2], acc[im][in][3]);
        }
    }
#else
    const int n0 = (int)blockIdx.x * 32;
    const int sk = (int)blockIdx.y;
    const int k_chunk = K / split_k;
    const int k_beg = sk * k_chunk;
    const int k_end = k_beg + k_chunk;
    float* base = C + (size_t)sk * (size_t)M * (size_t)N;
    for (int idx = (int)threadIdx.x; idx < M * 32; idx += (int)blockDim.x) {
        const int r = idx >> 5;
        const int c = n0 + (idx & 31);
        float s = 0.0f;
        for (int k = k_beg; k < k_end; ++k)
            s = fmaf(__half2float(A[(size_t)r * K + k]), __half2float(W[(size_t)c * K + k]), s);
        base[(size_t)r * N + c] = s;
    }
#endif
}

// High-MLP 1-float4/thread (D/4 threads/blk: 96T for 384D, 192T for 768D, 256T for 1024D, ZERO stack frame!)
// Full FP32-Residual Post-LN & Split-K Reduce + Post-LN for small-M (100% bit-exact FP32 residual!).
// Drops lines from L2 whose data nobody reads again. Otherwise L2 writes them back to DRAM when the next weights push them
// out, about 1 us per MB on a card with 600 GB/s. The caller owns every line completely: address and size are multiples of 128.
__device__ __forceinline__ void te_drop_lines(const void* p, int bytes) {
#if TF_HAS_MMA_SM80
    for (int at = (int)threadIdx.x * 128; at < bytes; at += (int)blockDim.x * 128)
        asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(reinterpret_cast<const char*>(p) + at) : "memory");
#else
    (void)p; (void)bytes;
#endif
}

// PRENORM keeps the sum itself in res and gives the norm of the next sublayer in xnorm.
// REST also writes the second halves of xnorm, M_bucket rows further on.
template <int N_WARPS, bool HAS_BIAS, bool WRITE_F16, bool FROM_SPLITK, bool PRENORM = false, bool REST = false>
__device__ __forceinline__ void te_post_ln_f32res_w1_impl(
    float* __restrict__ res,
    const void* __restrict__ delta_or_sk,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    const TextEncDynParams* __restrict__ dyn,
    int M_bucket, int split_k, float eps,
    const void* __restrict__ dead_a = nullptr, int dead_a_row = 0,
    const void* __restrict__ dead_b = nullptr, int dead_b_row = 0)
{
    const int row = (int)blockIdx.x;  // below M_bucket, so the reads are in bounds before M_active is known

    constexpr int D4 = N_WARPS * 32;
    constexpr int D  = D4 * 4;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off4 = (size_t)row * (size_t)D4;
    float4* r4 = reinterpret_cast<float4*>(res) + row_off4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    // Every read leaves before the first one is waited for: the trips to L2 are most of the time of this kernel.
    const int active = dyn->M_active;
    const float4 lw = reinterpret_cast<const float4*>(ln_w)[tid];
    float4 lb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (!PRENORM || TE_HAS_NORM_BIAS) lb = reinterpret_cast<const float4*>(ln_b)[tid];
    float4 v;
    if constexpr (FROM_SPLITK) {
        const size_t slice_stride4 = (size_t)M_bucket * (size_t)D4;
        const float4* sk4 = reinterpret_cast<const float4*>(delta_or_sk) + row_off4;
        v = r4[tid];
        float4 part[8];
        #pragma unroll
        for (int sk = 0; sk < 8; ++sk)
            part[sk] = sk < split_k ? sk4[(size_t)sk * slice_stride4 + tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int sk = 0; sk < 8; ++sk) { v.x += part[sk].x; v.y += part[sk].y; v.z += part[sk].z; v.w += part[sk].w; }
        if constexpr (HAS_BIAS) {
            float4 bv = b4[tid];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
    } else {
        (void)M_bucket; (void)split_k;
        const uint2* d4 = reinterpret_cast<const uint2*>(delta_or_sk) + row_off4;
        float4 rv = r4[tid];
        float4 dv;
        unpack_h4_to_f4(d4[tid], dv);
        v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
        if constexpr (HAS_BIAS) {
            float4 bv = b4[tid];
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
    }

    if (row >= active) return;

    __shared__ float s_shift;
    __shared__ float s_sum[N_WARPS];
    __shared__ float s_sum2[N_WARPS];
    if (tid == 0) s_shift = v.x;
    __syncthreads();

    const float shift = s_shift;
    const float z0 = v.x - shift;
    const float z1 = v.y - shift;
    const float z2 = v.z - shift;
    const float z3 = v.w - shift;
    float sum  = warp_sum_f32(z0 + z1 + z2 + z3);
    float sum2 = warp_sum_f32(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3);
    if (lane == 0) {
        s_sum[wid]  = sum;
        s_sum2[wid] = sum2;
    }
    __syncthreads();

    float tsum = 0.0f, tsum2 = 0.0f;
    #pragma unroll
    for (int w = 0; w < N_WARPS; ++w) {
        tsum  += s_sum[w];
        tsum2 += s_sum2[w];
    }
    const float inv_d = 1.0f / (float)D;
    const float mean = tsum * inv_d;
    const float inv  = rsqrtf(fmaxf(tsum2 * inv_d - mean * mean, 0.0f) + eps);
    const float neg_mean_inv = -mean * inv;

    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + row_off4;
    const float4 y = make_float4(
        fmaf(z0, inv, neg_mean_inv) * lw.x + lb.x,
        fmaf(z1, inv, neg_mean_inv) * lw.y + lb.y,
        fmaf(z2, inv, neg_mean_inv) * lw.z + lb.z,
        fmaf(z3, inv, neg_mean_inv) * lw.w + lb.w);
    r4[tid] = PRENORM && WRITE_F16 ? v : y;
    if constexpr (WRITE_F16) {
        const uint2 high = pack_f4_to_h4(y);
        y4[tid] = high;
        if constexpr (REST) te_put_rest(y4 + (size_t)M_bucket * D4 + tid, y, high);
    }
    if constexpr (FROM_SPLITK) {
        // The sums were read before the barriers above. dead_a and dead_b are inputs of the kernels before this one.
        for (int sk = 0; sk < split_k; ++sk)
            te_drop_lines(reinterpret_cast<const float4*>(delta_or_sk) + row_off4 + (size_t)sk * (size_t)M_bucket * (size_t)D4, D * 4);
        te_drop_lines(reinterpret_cast<const char*>(dead_a) + (size_t)row * dead_a_row, dead_a_row);
        te_drop_lines(reinterpret_cast<const char*>(dead_b) + (size_t)row * dead_b_row, dead_b_row);
    }
}

#define DEFINE_W1_F32_LN(DIM, WARPS) \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_post_ln_attn_w1_f32_##DIM( \
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_O_BIAS != 0), true, false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_post_ln_ffn_mid_w1_f32_##DIM( \
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), true, false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_post_ln_ffn_last_w1_f32_##DIM( \
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), false, false>(res, delta, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_splitk_post_ln_attn_w1_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_O_BIAS != 0), true, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_splitk_post_ln_ffn_mid_w1_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), true, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_splitk_post_ln_ffn_last_w1_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), false, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
}

// The same norms for a product that follows with two halves. split_k = 0: the sums are in res already.
#define DEFINE_W1_TWO_LN(DIM, WARPS) \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_two_post_ln_attn_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_O_BIAS != 0), true, true, false, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_two_post_ln_ffn_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), true, true, false, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
}
#if TE_TWO_INPUTS
DEFINE_W1_TWO_LN(384, 3)
DEFINE_W1_TWO_LN(768, 6)
DEFINE_W1_TWO_LN(1024, 8)
#endif
#undef DEFINE_W1_TWO_LN

#define DEFINE_W1_F32_PRENORM(DIM, WARPS) \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_splitk_prenorm_attn_w1_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_O_BIAS != 0), true, true, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_splitk_prenorm_ffn_mid_w1_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), true, true, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
} \
extern "C" __global__ __launch_bounds__(WARPS * 32, 4) void te_splitk_prenorm_ffn_last_w1_##DIM( \
    float* res, const float* sk_buf, const float* bias, const float* ln_w, const float* ln_b, \
    __half* xnorm, const TextEncDynParams* dyn, int M_bucket, int split_k, float eps, \
    const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row) { \
    te_post_ln_f32res_w1_impl<WARPS, (TE_HAS_FC2_BIAS != 0), false, true, true>(res, sk_buf, bias, ln_w, ln_b, xnorm, dyn, M_bucket, split_k, eps, dead_a, dead_a_row, dead_b, dead_b_row); \
}

DEFINE_W1_F32_LN(384, 3)
DEFINE_W1_F32_LN(768, 6)
DEFINE_W1_F32_LN(1024, 8)
#undef DEFINE_W1_F32_LN
#if TE_NORM_TYPE == 0
DEFINE_W1_F32_PRENORM(384, 3)
DEFINE_W1_F32_PRENORM(768, 6)
DEFINE_W1_F32_PRENORM(1024, 8)
#endif
#undef DEFINE_W1_F32_PRENORM

// =========================================================================
// 9. Products of up to 128 rows that keep every core busy
//    At this size a product has fewer tiles than the card has cores, and one more block than cores costs a second
//    wave. So the tile is 64 rows by BN columns and K may be cut into S parts; the engine picks BN and S from the core
//    count. Four warps share a tile in 2 x 2. Stages of 64 K-steps are in flight: three up to 64 columns, so
//    that a tile does not wait for one trip to L2 per step (9 to 15% on an RTX 3090), two for wider tiles.
//    Tiles next to each other start their sums at different K, so that they do not all read the same activations at
//    once.
//    Grid: (rows of a band / 64, N / BN, bands * S), Block: (128, 1, 1)
// =========================================================================
// Tile widths, one for up to 128 rows and one for up to 512 (chosen by the engine from the number of cores).
#ifndef TE_TILE_BN_QKV
#define TE_TILE_BN_QKV 64
#define TE_TILE_BN_FC1 64
#define TE_TILE_BN_OUT 64
#define TE_TILE_BN_FC2 64
#define TE_TILE_WIDE_QKV 80
#define TE_TILE_WIDE_FC1 80
#define TE_TILE_WIDE_OUT 80
#define TE_TILE_WIDE_FC2 80
#endif

#ifndef TE_TILE_FINE
#define TE_TILE_FINE 0
#endif
#ifndef TE_TILE_ACT_FC1
#define TE_TILE_ACT_FC1 1
#endif
#ifndef TE_TILE_STAGES
#define TE_TILE_STAGES(BN) ((BN) <= 64 ? 3 : 2)
#define TE_TILE_TURN 1
#endif

// Two rests of weights (see FINE_W below) in the lower halves of `bytes` as FP16 values, 2^11 times what the weights `high` are
// short of. The byte is the end of a number between 8 and 10, whose last place is 1/128, and the exponent of the weight gives the scale.
__device__ __forceinline__ uint32_t te_weight_rest(uint32_t bytes, uint32_t high) {
    const uint32_t a = (bytes & 0x00FF00FFu) | 0x48004800u, scale = high & 0x7C007C00u, nine = 0x48804880u;
    const __half2 r = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&nine)),
                              *reinterpret_cast<const __half2*>(&scale));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// ACT 1 applies the activation. ACT 2 is a gated layer: the N = 2F columns are F values and F gates, a tile takes BN / 2 of
// each and writes their F products, so no other kernel has to read the two halves again.
// PARTS 1 writes FP32 sums, one block of rows for each part. PARTS 2 adds the whole product to FP32 values.
// HALVES 2 reads A as two halves, the second one M rows after the first. REST writes C in the same way. FINE_W also adds
// the first half of A times what FP16 lost of W, one byte for each weight: small batches wait for the weights, and a byte in
// units of 1/256 of the last place of its FP16 weight keeps enough. For the same reason all that one step reads of W lies
// together, first the FP16 weights of the BN columns and then their bytes; steps follow each other, and tiles after that
// (_with_rests in the packer). ldmatrix hands a lane four bytes in a row, so the bytes for its places 2t, 2t + 8, 2t + 1 and
// 2t + 9 of 16 are next to each other.
// A tile has the BM rows from m0 on. With 64 two warps share them, and two the columns. With 48 or 32 each warp takes all
// rows and a quarter of the columns.
template <int BN, int BK, int ST, int HALVES, bool FINE_W, int BM>
struct TeTileRoom {  // shared memory of a tile, in FP16 values
    static constexpr int STAGE = (BM * HALVES + BN) * BK + (FINE_W ? BN * BK / 2 : 0);
    static constexpr int SIZE = ST * STAGE + (ST == 3 && BK == 64 ? 0 : BN * 2);
};
template <int BN, int ACT, int PARTS, int BK, int ST, int HALVES, bool REST, bool FINE_W, int BM>
__device__ __forceinline__ void te_tile_gemm_body(
    __half* sT, int m0, int tile, int part,
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias,
    void* __restrict__ C, int M, int N, int K, int S)
{
#if TF_HAS_MMA_SM80 || (TF_HAS_MMA_SM75 && TE_TWO_INPUTS)  // Turing has no asynchronous loads and takes these tiles for two halves only
    constexpr bool ALL_ROWS = BM < 64;
    constexpr int GM = ALL_ROWS ? BM / 16 : 2, WN = ALL_ROWS ? BN / 32 : BN / 16;  // groups of 16 rows and 8 columns of a warp
    constexpr int STAGE = TeTileRoom<BN, BK, ST, HALVES, FINE_W, BM>::STAGE;
    constexpr int CHUNKS = BK / 8, LOADS = 128 / CHUNKS;  // one thread loads 8 values, all of them LOADS rows
    constexpr bool FULL = ST == 3 && BK == 64;  // the stages take all the shared memory of a block
    static_assert(BN % 16 == 0 && BN <= 96, "tile width");
    static_assert(BM == 64 || ((BM == 48 || BM == 32) && BN == 64 && BK == 32 && HALVES == 2), "tile height");
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, n0 = tile * BN;
    const int total = K / BK, first = total * part / S, steps = total * (part + 1) / S - first;
    const int wm = ALL_ROWS ? 0 : (wid >> 1) * 32, wn = (ALL_ROWS ? wid : wid & 1) * WN * 8, turn = TE_TILE_TURN ? tile % steps : 0;
    A += first * BK;
    if constexpr (FINE_W) W += ((size_t)tile * total + first) * (BN * BK * 3 / 2);
    else W += first * BK;
    const int F = N / 2, HALF = BN / 2;
    // The column of the product that column r of the tile computes, or -1 past the last one.
    auto column = [&](int r) {
        if constexpr (ACT != 2) return n0 + r < N ? n0 + r : -1;
        const int c = n0 / 2 + (r < HALF ? r : r - HALF);
        return c < F ? (r < HALF ? c : F + c) : -1;
    };

    // sT: the stages of both tiles, later the sums of the finished tile.
    static_assert(BM * BN * sizeof(float) <= (FULL ? 1 : ST) * STAGE * sizeof(__half), "tile sums");
    // The bias comes in while the sums are formed. Read in the last loop, it would cost a trip to L2 per turn. Three
    // stages of 64 columns are all the shared memory of a block, so there it uses the stage that is free first and
    // the sums use the one that is free next.
    float* sBias = reinterpret_cast<float*>(sT + (FULL ? steps % ST : ST) * STAGE);
    auto load_bias = [&]() {
        if (!PARTS && bias != nullptr && tid < BN / 4) {
            const int c = column(tid * 4);
            tf_cp_async_16_zero(reinterpret_cast<__half*>(sBias + tid * 4), reinterpret_cast<const __half*>(bias + (c < 0 ? 0 : c)), c >= 0);
        }
    };
    if (!FULL) load_bias();
    // Eight rows of 16 bytes that are read together must lie in different banks.
    auto bank = [](int r) { return BK == 64 ? r & 7 : (r >> 1) & 3; };
    static_assert(BK == 64 || BK == 32, "steps of K");
    const int lr = tid / CHUNKS, lc = tid % CHUNKS;
    auto load = [&](int s) {
        if (s < steps) {
            __half* d = sT + (s % ST) * STAGE;
            const int q = s + turn < steps ? s + turn : s + turn - steps;
            if constexpr (ALL_ROWS) {
                #pragma unroll
                for (int p = 0; p < HALVES * BM / LOADS; ++p) {
                    const int to = lr + p * LOADS, half = to >= BM, r = to - half * BM;
                    const bool ok = m0 + r < M;
                    tf_cp_async_16_zero(d + to * BK + ((lc ^ bank(to)) << 3),
                                        A + ((size_t)half * M + (ok ? m0 + r : 0)) * K + q * BK + (lc << 3), ok);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < BM / LOADS; ++p) {
                    const int r = lr + p * LOADS;
                    const bool ok = m0 + r < M;
                    #pragma unroll
                    for (int half = 0; half < HALVES; ++half)
                        tf_cp_async_16_zero(d + (half * BM + r) * BK + ((lc ^ bank(r)) << 3),
                                            A + ((size_t)half * M + (ok ? m0 + r : 0)) * K + q * BK + (lc << 3), ok);
                }
            }
            const __half* w = FINE_W ? W + (size_t)q * (BN * BK * 3 / 2) : nullptr;  // all weights of this step
            #pragma unroll
            for (int p = 0; p < BN / LOADS; ++p) {
                const int r = lr + p * LOADS;
                if constexpr (FINE_W) {
                    tf_cp_async_16_zero(d + (HALVES * BM + r) * BK + ((lc ^ bank(r)) << 3), w + r * BK + (lc << 3), true);
                } else {
                    const int c = column(r);
                    tf_cp_async_16_zero(d + HALVES * BM * BK + r * BK + ((lc ^ bank(r)) << 3),
                                        W + (size_t)(c < 0 ? 0 : c) * K + q * BK + (lc << 3), c >= 0);
                }
            }
            if constexpr (FINE_W) {
                static_assert(BK == 32 && BN == 64, "one load of 16 bytes for each thread");
                const int r = tid >> 1;
                tf_cp_async_16_zero(d + (HALVES * BM + BN) * BK + r * 16 + (((tid ^ (r >> 2)) & 1) << 3), w + BN * BK + tid * 8, true);
            }
        } else if (FULL && s == steps) {
            load_bias();
        }
        tf_cp_async_commit();
    };

    float acc[GM][WN][4];
    #pragma unroll
    for (int i = 0; i < GM; ++i)
        #pragma unroll
        for (int j = 0; j < WN; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    float rest[GM][WN][4];  // the sums with the rests of the weights, 2^11 times too large
    if constexpr (FINE_W)
        #pragma unroll
        for (int i = 0; i < GM; ++i)
            #pragma unroll
            for (int j = 0; j < WN; ++j) rest[i][j][0] = rest[i][j][1] = rest[i][j][2] = rest[i][j][3] = 0.0f;

    const int ar = lane & 15, ah = lane >> 4, br = lane & 7, bh = (lane >> 3) & 1;
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s) load(s);
    for (int s = 0; s < steps; ++s) {
        // The stage read below is complete, and every warp has left the stage that the next load fills.
        tf_cp_async_wait_group<ST - 2>();
        __syncthreads();
        load(s + ST - 1);
        const __half* pA = sT + (s % ST) * STAGE;
        const __half* pB = pA + HALVES * BM * BK;
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            uint32_t a[GM * HALVES][4];
            #pragma unroll
            for (int i = 0; i < GM * HALVES; ++i) {
                const int r = wm + (i / GM) * BM + (i % GM) * 16 + ar;
                tf_ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3], pA + r * BK + (((k * 2 + ah) ^ bank(r)) << 3));
            }
            uint32_t bytes[4];  // the rests of the weights of all columns, one matrix for 8
            if constexpr (FINE_W) {
                const int r = wn + (lane & (WN * 8 - 1));
                const __half* from = pB + BN * BK + r * 16 + (((k ^ (r >> 2)) & 1) << 3);
                if constexpr (WN == 2) tf_ldmatrix_x2(bytes[0], bytes[1], from);
                else tf_ldmatrix_x4(bytes[0], bytes[1], bytes[2], bytes[3], from);
            }
            if constexpr (BK == 32 && WN % 2 == 0) {  // one wide load for 16 columns
                #pragma unroll
                for (int j = 0; j < WN; j += 2) {
                    const int r = wn + (j + ah) * 8 + br;
                    uint32_t b[4];
                    tf_ldmatrix_x4(b[0], b[1], b[2], b[3], pB + r * BK + (((k * 2 + bh) ^ bank(r)) << 3));
                    #pragma unroll
                    for (int i = 0; i < GM * HALVES; ++i) {
                        mma_m16n8k16_f32(acc[i % GM][j], a[i], b[0], b[1]);
                        mma_m16n8k16_f32(acc[i % GM][j + 1], a[i], b[2], b[3]);
                    }
                    if constexpr (FINE_W) {
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const uint32_t v = bytes[j + c], b0 = te_weight_rest(v, b[c * 2]), b1 = te_weight_rest(v >> 8, b[c * 2 + 1]);
                            #pragma unroll
                            for (int i = 0; i < GM; ++i) mma_m16n8k16_f32(rest[i][j + c], a[i], b0, b1);
                        }
                    }
                }
            } else {
                static_assert(HALVES == 1 && !FINE_W, "two halves need the wide loads");
                #pragma unroll
                for (int j = 0; j < WN; ++j) {
                    const int r = wn + j * 8 + br;
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, pB + r * BK + (((k * 2 + bh) ^ bank(r)) << 3));
                    mma_m16n8k16_f32(acc[0][j], a[0], b0, b1);
                    mma_m16n8k16_f32(acc[1][j], a[1], b0, b1);
                }
            }
        }
    }

    // The sums go through shared memory, so that one short loop finishes the tile. Written out per register, the
    // activation alone is tens of kilobytes of code that every core has to fetch for a few microseconds of work.
    if (ST == 3) tf_cp_async_wait_group<0>();
    __syncthreads();
    float* sums = reinterpret_cast<float*>(sT + (FULL ? (steps + 1) % ST : 0) * STAGE);
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int j = 0; j < WN; ++j)
        #pragma unroll
        for (int i = 0; i < 2 * GM; ++i) {
            float2 v = make_float2(acc[i >> 1][j][(i & 1) * 2], acc[i >> 1][j][(i & 1) * 2 + 1]);
            if constexpr (FINE_W) {
                v.x += rest[i >> 1][j][(i & 1) * 2] * 0x1p-11f;
                v.y += rest[i >> 1][j][(i & 1) * 2 + 1] * 0x1p-11f;
            }
            *reinterpret_cast<float2*>(sums + (wm + i * 8 + g) * BN + wn + j * 8 + t * 2) = v;
        }
    __syncthreads();
    if constexpr (ACT == 2) {
        const float4* s4 = reinterpret_cast<const float4*>(sums);
        const float4* b4 = reinterpret_cast<const float4*>(sBias);
        for (int e = tid; e < BM * HALF / 4; e += 128) {
            const int row = e / (HALF / 4), c4 = e % (HALF / 4), r = m0 + row, col = n0 / 2 + c4 * 4;
            if (r >= M || col >= F) continue;
            float4 u = s4[row * (BN / 4) + c4], v = s4[row * (BN / 4) + HALF / 4 + c4];
            if (bias != nullptr) {
                const float4 bu = b4[c4], bv = b4[HALF / 4 + c4];
                u.x += bu.x; u.y += bu.y; u.z += bu.z; u.w += bu.w;
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            v = make_float4(te_act(v.x) * u.x, te_act(v.y) * u.y, te_act(v.z) * u.z, te_act(v.w) * u.w);
            uint2* to = reinterpret_cast<uint2*>((__half*)C + (size_t)r * F + col);
            const uint2 high = pack_f4_to_h4(v);
            *to = high;
            if constexpr (REST) te_put_rest(to + (size_t)M * (F / 4), v, high);
        }
        return;
    }
    for (int e = tid; e < BM * BN / 4; e += 128) {
        const int r = m0 + e / (BN / 4), col = n0 + (e % (BN / 4)) * 4;
        if (r >= M || col >= N) continue;
        float4 v = reinterpret_cast<const float4*>(sums)[e];
        if constexpr (PARTS == 2) {
            float4* to = reinterpret_cast<float4*>((float*)C + (size_t)r * N + col);
            const float4 old = *to;
            *to = make_float4(old.x + v.x, old.y + v.y, old.z + v.z, old.w + v.w);
        } else if constexpr (PARTS) {
            *reinterpret_cast<float4*>((float*)C + ((size_t)part * M + r) * N + col) = v;
        } else {
            if (bias != nullptr) {
                const float4 bv = reinterpret_cast<const float4*>(sBias)[e % (BN / 4)];
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            if constexpr (ACT == 1) { v.x = te_act(v.x); v.y = te_act(v.y); v.z = te_act(v.z); v.w = te_act(v.w); }
            uint2* to = reinterpret_cast<uint2*>((__half*)C + (size_t)r * N + col);
            const uint2 high = pack_f4_to_h4(v);
            *to = high;
            if constexpr (REST) te_put_rest(to + (size_t)M * (N / 4), v, high);
        }
    }
#endif
}

template <int BN, int ACT, int PARTS, int BK = 64, int ST = TE_TILE_STAGES(BN), int HALVES = 1, bool REST = false>
__device__ __forceinline__ void te_tile_gemm_impl(
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias,
    void* __restrict__ C, int M, int N, int K, int S)
{
    // Bands of rows come one after another in z (see launch_tiles), each with all its parts.
    const int part = (int)blockIdx.z % S, band = (int)blockIdx.z / S;
    const int m0 = (band * (int)gridDim.x + (int)blockIdx.x) * 64;
    if (m0 >= M) return;
    __shared__ __align__(16) __half sT[TeTileRoom<BN, BK, ST, HALVES, false, 64>::SIZE];
    te_tile_gemm_body<BN, ACT, PARTS, BK, ST, HALVES, REST, false, 64>(sT, m0, (int)blockIdx.y, part, A, W, bias, C, M, N, K, S);
}

#define TE_TILE_GEMM(NAME, BN, ACT, PARTS) \
extern "C" __global__ __launch_bounds__(128, 2) void NAME( \
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, \
    void* __restrict__ C, int M, int N, int K, int S) { te_tile_gemm_impl<BN, ACT, PARTS>(A, W, bias, C, M, N, K, S); }
TE_TILE_GEMM(te_tile_gemm_qkv, TE_TILE_BN_QKV, 0, 0)
TE_TILE_GEMM(te_tile_gemm_fc1, TE_TILE_BN_FC1, TE_TILE_ACT_FC1, 0)
TE_TILE_GEMM(te_tile_gemm_out, TE_TILE_BN_OUT, 0, 1)
TE_TILE_GEMM(te_tile_gemm_fc2, TE_TILE_BN_FC2, 0, 1)
TE_TILE_GEMM(te_tile_gemm_out_f16, 96, 0, 0)
#if TE_TILE_WIDE_QKV != TE_TILE_BN_QKV
TE_TILE_GEMM(te_tile_gemm_qkv_wide, TE_TILE_WIDE_QKV, 0, 0)
#endif
#if TE_TILE_WIDE_FC1 != TE_TILE_BN_FC1
TE_TILE_GEMM(te_tile_gemm_fc1_wide, TE_TILE_WIDE_FC1, TE_TILE_ACT_FC1, 0)
#endif
#if TE_TILE_WIDE_OUT != TE_TILE_BN_OUT
TE_TILE_GEMM(te_tile_gemm_out_wide, TE_TILE_WIDE_OUT, 0, 1)
#endif
#if TE_TILE_WIDE_FC2 != TE_TILE_BN_FC2
TE_TILE_GEMM(te_tile_gemm_fc2_wide, TE_TILE_WIDE_FC2, 0, 1)
#endif
#if TE_TILE_FINE
// For products with many more blocks than cores. Short stages leave room for three blocks on a core, so more warps are
// ready while others wait for shared memory. On an A10G (tensor cores at half rate) this takes 5 to 15% off a product
// of 1024 rows or more against the wider tiles; at full rate loading is the limit and wider tiles are better.
#define TE_TILE_FINE_GEMM(NAME, ACT, PARTS) \
extern "C" __global__ __launch_bounds__(128, 3) void NAME( \
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, \
    void* __restrict__ C, int M, int N, int K, int S) { te_tile_gemm_impl<64, ACT, PARTS, 32, 3>(A, W, bias, C, M, N, K, S); }
TE_TILE_FINE_GEMM(te_tile_gemm_fine, 0, 0)
TE_TILE_FINE_GEMM(te_tile_gemm_fine_fc1, TE_TILE_ACT_FC1, 0)
TE_TILE_FINE_GEMM(te_tile_gemm_fine_f32, 0, 1)
TE_TILE_FINE_GEMM(te_tile_gemm_fine_add, 0, 2)
#undef TE_TILE_FINE_GEMM
#endif
#if TE_TILE_TEAMS && TF_HAS_MMA_SM80
// Tiles of 64 columns and up to 176 rows for cards with half-rate tensor cores. One block fills a core. Its two teams of four
// warps walk one half of K each, with stages and a barrier of their own, so one team multiplies while the other one waits for
// its loads. Their sums meet in shared memory. The rows of the call are cut into gridDim.x tiles whose heights differ by eight
// rows at most, so every core gets the same work and no tile computes empty rows.
constexpr int TE_TEAM_BN = 64, TE_TEAM_BK = 32, TE_TEAM_ST = 3, TE_TEAM_UNITS = 22;  // units of eight rows
constexpr int TE_TEAM_ROOM = (TE_TEAM_UNITS * 8 + 8 + TE_TEAM_BN) * TE_TEAM_BK * TE_TEAM_ST;  // of one team, in FP16 values

__device__ __forceinline__ void te_team_sync(int team) { asm volatile("barrier.sync %0, 128;" :: "r"(team + 1) : "memory"); }

// One team: U units of rows from m0 on, `steps` steps of K from `first` on, beginning with number `turn`.
template <int U>
__device__ __forceinline__ void te_team_walk(
    __half* room, const __half* __restrict__ A, const __half* __restrict__ W, int K, int rows, int m0, int n0,
    int first, int steps, int turn, int team)
{
    constexpr int BN = TE_TEAM_BN, BK = TE_TEAM_BK, ST = TE_TEAM_ST, PAIRS = (U + 1) / 2, BM = PAIRS * 16, STAGE = (BM + BN) * BK;
    static_assert(ST * STAGE <= TE_TEAM_ROOM && U * 8 * BN * 2 <= TE_TEAM_ROOM, "shared memory of a team");
    const int tid = (int)threadIdx.x & 127, lane = tid & 31, wn = (tid >> 5) * 16, lr = tid >> 2, lc = tid & 3;
    auto bank = [](int r) { return (r >> 1) & 3; };  // eight rows that are read together lie in different banks
    turn %= steps;
    A += first * BK;
    W += (size_t)n0 * K + first * BK;
    auto load = [&](int s) {
        if (s < steps) {
            __half* d = room + (s % ST) * STAGE;
            const int q = (s + turn < steps ? s + turn : s + turn - steps) * BK + (lc << 3);
            #pragma unroll
            for (int p = 0; p < (U * 8 + 31) / 32; ++p) {
                const int r = lr + p * 32;
                if (r < U * 8) {
                    const bool ok = m0 + r < rows;
                    tf_cp_async_16_zero(d + r * BK + ((lc ^ bank(r)) << 3), A + (size_t)(ok ? m0 + r : 0) * K + q, ok);
                }
            }
            #pragma unroll
            for (int p = 0; p < BN / 32; ++p) {
                const int r = lr + p * 32;
                tf_cp_async_16_zero(d + (BM + r) * BK + ((lc ^ bank(r)) << 3), W + (size_t)r * K + q, true);
            }
        }
        tf_cp_async_commit();
    };
    float acc[U][4];
    #pragma unroll
    for (int u = 0; u < U; ++u) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.0f;
    const int wr = wn + (lane & 15), wh = lane >> 4, ar = lane & 7, ah = (lane >> 3) & 1;
    load(0);
    load(1);
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_group<1>();
        te_team_sync(team);
        load(s + 2);
        const __half* pA = room + (s % ST) * STAGE;
        const __half* pW = pA + BM * BK;
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            uint32_t w[4], a[PAIRS][4];
            tf_ldmatrix_x4(w[0], w[1], w[2], w[3], pW + wr * BK + (((k * 2 + wh) ^ bank(wr)) << 3));
            #pragma unroll
            for (int p = 0; p < PAIRS; ++p) {
                const int r = (p * 2 + wh) * 8 + ar;
                tf_ldmatrix_x4(a[p][0], a[p][1], a[p][2], a[p][3], pA + r * BK + (((k * 2 + ah) ^ bank(r)) << 3));
            }
            #pragma unroll
            for (int u = 0; u < U; ++u) mma_m16n8k16_f32(acc[u], w, a[u >> 1][(u & 1) * 2], a[u >> 1][(u & 1) * 2 + 1]);
        }
    }
    tf_cp_async_wait_group<0>();
    te_team_sync(team);
    // The weights are the 16 rows of the operation, so a thread holds two columns, eight apart, of two rows.
    const int g = lane >> 2, t = (lane & 3) * 2;
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        float* to = reinterpret_cast<float*>(room) + (u * 8 + t) * BN + wn + g;
        to[0] = acc[u][0];
        to[BN] = acc[u][1];
        to[8] = acc[u][2];
        to[BN + 8] = acc[u][3];
    }
}
// Every height has code of its own: an operation on rows that are not there would take as long as any other.
template <int U>
__device__ __forceinline__ void te_team_pick(
    int units, __half* room, const __half* __restrict__ A, const __half* __restrict__ W, int K, int rows, int m0, int n0,
    int first, int steps, int turn, int team)
{
    if constexpr (U == 1) te_team_walk<1>(room, A, W, K, rows, m0, n0, first, steps, turn, team);
    else if (units == U) te_team_walk<U>(room, A, W, K, rows, m0, n0, first, steps, turn, team);
    else te_team_pick<U - 1>(units, room, A, W, K, rows, m0, n0, first, steps, turn, team);
}
// ACT 1 applies the activation. PARTS as in te_tile_gemm_body.
template <int ACT, int PARTS>
__device__ __forceinline__ void te_tile_teams_impl(
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, void* __restrict__ C,
    int N, int K, int rows)
{
    constexpr int BN = TE_TEAM_BN;
    const int all = (rows + 7) >> 3, tile = (int)blockIdx.x, tiles = (int)gridDim.x;
    const int from = all * tile / tiles, units = all * (tile + 1) / tiles - from, m0 = from * 8, n0 = (int)blockIdx.y * BN;
    if (units <= 0) return;
    extern __shared__ __align__(16) __half room[];
    const int tid = (int)threadIdx.x, team = tid >> 7, half = K / TE_TEAM_BK / 2;
    float* sBias = reinterpret_cast<float*>(room + 2 * TE_TEAM_ROOM);
    if (bias != nullptr && tid < BN / 4)
        tf_cp_async_16_zero(reinterpret_cast<__half*>(sBias + tid * 4), reinterpret_cast<const __half*>(bias + n0 + tid * 4), true);
    te_team_pick<TE_TEAM_UNITS>(units, room + team * TE_TEAM_ROOM, A, W, K, rows, m0, n0, team * half, half, (int)blockIdx.y, team);
    __syncthreads();
    const float4* s0 = reinterpret_cast<const float4*>(room);
    const float4* s1 = reinterpret_cast<const float4*>(room + TE_TEAM_ROOM);
    for (int e = tid; e < units * 8 * BN / 4; e += 256) {
        const int r = m0 + e / (BN / 4), c4 = e % (BN / 4);
        if (r >= rows) continue;
        float4 v = make_float4(s0[e].x + s1[e].x, s0[e].y + s1[e].y, s0[e].z + s1[e].z, s0[e].w + s1[e].w);
        const size_t at = (size_t)r * N + n0 + c4 * 4;
        if constexpr (PARTS == 2) {
            float4* to = reinterpret_cast<float4*>((float*)C + at);
            const float4 old = *to;
            *to = make_float4(old.x + v.x, old.y + v.y, old.z + v.z, old.w + v.w);
        } else if constexpr (PARTS == 1) {
            *reinterpret_cast<float4*>((float*)C + at) = v;
        } else {
            if (bias != nullptr) {
                const float4 b = reinterpret_cast<const float4*>(sBias)[c4];
                v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
            }
            if constexpr (ACT == 1) { v.x = te_act(v.x); v.y = te_act(v.y); v.z = te_act(v.z); v.w = te_act(v.w); }
            *reinterpret_cast<uint2*>((__half*)C + at) = pack_f4_to_h4(v);
        }
    }
}
#define TE_TILE_TEAMS_GEMM(NAME, ACT, PARTS) \
extern "C" __global__ __launch_bounds__(256, 1) void NAME( \
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, void* __restrict__ C, \
    int N, int K, const TextEncDynParams* __restrict__ dyn) { te_tile_teams_impl<ACT, PARTS>(A, W, bias, C, N, K, dyn->M_active); }
TE_TILE_TEAMS_GEMM(te_tile_teams, 0, 0)
#if TE_TILE_ACT_FC1 == 1
TE_TILE_TEAMS_GEMM(te_tile_teams_fc1, 1, 0)
#endif
TE_TILE_TEAMS_GEMM(te_tile_teams_f32, 0, 1)
TE_TILE_TEAMS_GEMM(te_tile_teams_add, 0, 2)
#undef TE_TILE_TEAMS_GEMM
#endif
#if TE_TWO_INPUTS
#define TE_TILE_TWO_GEMM(NAME, ACT, PARTS, REST) \
extern "C" __global__ __launch_bounds__(128, 2) void NAME( \
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, \
    void* __restrict__ C, int M, int N, int K, int S) { te_tile_gemm_impl<64, ACT, PARTS, 32, 3, 2, REST>(A, W, bias, C, M, N, K, S); }
TE_TILE_TWO_GEMM(te_tile_two_qkv, 0, 0, false)
TE_TILE_TWO_GEMM(te_tile_two_qkv_rest, 0, 0, true)
TE_TILE_TWO_GEMM(te_tile_two_fc1, TE_TILE_ACT_FC1, 0, true)
TE_TILE_TWO_GEMM(te_tile_two_sum, 0, 1, false)
TE_TILE_TWO_GEMM(te_tile_two_add, 0, 2, false)
#if TE_FINE_WEIGHTS
// A graph is made for up to a quarter more rows than there are, so the rows are cut here: into as many tiles of 64 as they
// need, some of which have only 48 rows, so that less than 16 rows stay empty. 65 to 80 rows take one of 48 and one of 32,
// and up to 64 a single one of the three. The blocks behind the last tile leave at once. They have the highest numbers: the
// card hands out blocks in turn, and with gaps between them some cores would get three tiles and others none.
// `at_once`: all blocks start together. Then the tiles of one height come first, which spreads them better. Otherwise the
// tiles of a group of columns follow each other, because the weights of a product do not fit in L2.
// Two stages leave room for three blocks on a core. The split sums have two blocks for each core at most.
template <int ACT, int PARTS, bool REST, int ST>
__device__ __forceinline__ void te_tile_fine_w_impl(
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias,
    void* __restrict__ C, int M, int N, int K, int S, int rows, int at_once)
{
    const int groups = (rows + 15) >> 4, tiles = (groups + 3) >> 2, high = groups - tiles * 3;
    const int across = (int)gridDim.x, columns = (int)gridDim.y;
    int row, column, part;
    if ((int)gridDim.z == S) {
        const int id = (int)blockIdx.x + across * ((int)blockIdx.y + columns * (int)blockIdx.z), each = tiles * columns;
        part = id / each;
        if (part >= S) return;
        const int at = id - part * each;
        row = at_once ? at / columns : at % tiles;
        column = at_once ? at % columns : at / tiles;
    } else {
        // Bands of rows come one after another in z (see launch_tiles), each with all its parts.
        part = (int)blockIdx.z % S;
        row = (int)blockIdx.z / S * across + (int)blockIdx.x;
        column = (int)blockIdx.y;
        if (row >= tiles) return;
    }
    __shared__ __align__(16) __half sT[TeTileRoom<64, 32, ST, 2, true, 64>::SIZE];
    // Tiles of 64 come first, then those of 48 and at most one of 32. `high` counts the tiles of 64. Below zero, one tile
    // has 32 rows.
    const int m0 = row * 48 + max(min(row, high), 0) * 16;
    if (row < high) {
        te_tile_gemm_body<64, ACT, PARTS, 32, ST, 2, REST, true, 64>(sT, m0, column, part, A, W, bias, C, M, N, K, S);
    } else if (row < tiles + min(high, 0)) {
        te_tile_gemm_body<64, ACT, PARTS, 32, ST, 2, REST, true, 48>(sT, m0, column, part, A, W, bias, C, M, N, K, S);
    } else {
        te_tile_gemm_body<64, ACT, PARTS, 32, ST, 2, REST, true, 32>(sT, m0, column, part, A, W, bias, C, M, N, K, S);
    }
}
#define TE_TILE_FINE_W(NAME, ACT, PARTS, REST, ST) \
extern "C" __global__ __launch_bounds__(128, 2) void NAME( \
    const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias, void* __restrict__ C, \
    int M, int N, int K, int S, const TextEncDynParams* __restrict__ dyn, int at_once) { \
    te_tile_fine_w_impl<ACT, PARTS, REST, ST>(A, W, bias, C, M, N, K, S, dyn->M_active, at_once); }
TE_TILE_FINE_W(te_tile_fine_w_qkv, 0, 0, true, 2)
TE_TILE_FINE_W(te_tile_fine_w_fc1, TE_TILE_ACT_FC1, 0, true, 2)
TE_TILE_FINE_W(te_tile_fine_w_sum, 0, 1, false, 3)
TE_TILE_FINE_W(te_tile_fine_w_add, 0, 2, false, 2)
#undef TE_TILE_FINE_W
#endif
#undef TE_TILE_TWO_GEMM
#endif
#undef TE_TILE_GEMM

// =========================================================================
// 10. Attention of 16 query rows whose keys are shared out to four warps
//     A single warp walks 128 keys in four dependent steps. Here each warp takes 32 of them, then the four partial
//     softmax sums are brought to a common maximum and added.
//     Grid: (tiles_bucket * 4, H, 1), Block: (128, 1, 1). No sliding window.
// =========================================================================
template <int HD>
__device__ __forceinline__ void te_attn_bq16_k4_impl(
    const __half* __restrict__ QKV, const float* __restrict__ qkv_bias, const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc, const float* __restrict__ rel_pos_bias,
    const unsigned char* __restrict__ rel_lut, __half* __restrict__ Out, const TextEncDynParams* __restrict__ dyn,
    int H, int H_kv, float scale, float softcap, const int* __restrict__ positions, const int* __restrict__ k_lens)
{
#if TF_HAS_MMA_SM80
    constexpr int KS = HD + 8, C8 = HD / 8, NK = HD / 16;
    constexpr float LOG2E = 1.4426950408889634f;
    const int base_t = (int)blockIdx.x >> 2, h = (int)blockIdx.y;
    const uint32_t td = q_tile_desc[base_t];  // the grid ends at the bucket this table is sized for
    if (base_t >= dyn->total_q_tiles || h >= H) return;
    const int b = (int)(td >> 16), q0 = (int)(td & 0xFFFFu) * 64 + ((int)blockIdx.x & 3) * 16;
    const int seq_start = cu_seqlens[b], S = cu_seqlens[b + 1] - seq_start;
    const int S_kv = k_lens != nullptr ? k_lens[b] : S;
    if (q0 >= S) return;

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int kh = h / (H / H_kv), q_dim = H * HD, kv_dim = H_kv * HD, stride = q_dim + 2 * kv_dim;
    const int q_off = h * HD, k_off = q_dim + kh * HD, v_off = q_dim + kv_dim + kh * HD;
    const __half* base = QKV + (size_t)seq_start * stride;

    __shared__ __align__(16) __half sQ[16 * KS];
    __shared__ __align__(16) __half sKV[4][2][32 * KS];
    __shared__ float sMax[4][16], sSum[4][16];
#if TE_POS_MODE == 1
    __shared__ float sRel[32];
    __shared__ unsigned char sLut[260];
    if (tid < 32) sRel[tid] = rel_pos_bias[tid * H + h] * LOG2E;
    for (int i = tid; i < 257; i += 128) sLut[i] = rel_lut[i];
#else
    (void)rel_pos_bias; (void)rel_lut; (void)positions;
#endif
#if TE_HAS_SOFTCAP
    const float q_scale = scale / softcap, cap_log2 = softcap * LOG2E;
#else
    const float q_scale = scale * LOG2E;
    (void)softcap;
#endif
#if !TE_ATTN_FUSES_QKV_BIAS
    (void)qkv_bias;
#endif
    auto with_bias = [&](uint4 v, int off) {
#if TE_ATTN_FUSES_QKV_BIAS
        return add_bias_h8(v, *reinterpret_cast<const float4*>(qkv_bias + off),
                           *reinterpret_cast<const float4*>(qkv_bias + off + 4));
#else
        (void)off;
        return v;
#endif
    };

    if (tid < 16 * C8) {
        const int r = tid / C8, c = (tid % C8) << 3, gq = q0 + r;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gq < S) {
            v = *reinterpret_cast<const uint4*>(base + (size_t)gq * stride + q_off + c);
#if TE_ATTN_FUSES_QKV_BIAS
            v = add_bias_scale_h8(v, *reinterpret_cast<const float4*>(qkv_bias + q_off + c),
                                  *reinterpret_cast<const float4*>(qkv_bias + q_off + c + 4), q_scale);
#else
            v = scale_h8(v, q_scale);
#endif
        }
        *reinterpret_cast<uint4*>(sQ + r * KS + c) = v;
    }

    __half* sK = sKV[wid][0];
    __half* sV = sKV[wid][1];
    auto fetch = [&](int k0) {
        const int c = (lane % C8) << 3;
        uint4 kv[C8], vv[C8];
        #pragma unroll
        for (int i = 0; i < C8; ++i) {
            const int gk = k0 + lane / C8 + i * (32 / C8);
            kv[i] = vv[i] = make_uint4(0, 0, 0, 0);
            if (gk < S_kv) {
                const __half* row = base + (size_t)gk * stride + c;
                kv[i] = *reinterpret_cast<const uint4*>(row + k_off);
                vv[i] = *reinterpret_cast<const uint4*>(row + v_off);
            }
        }
        #pragma unroll
        for (int i = 0; i < C8; ++i) {
            const int r = lane / C8 + i * (32 / C8);
            if (k0 + r < S_kv) { kv[i] = with_bias(kv[i], k_off + c); vv[i] = with_bias(vv[i], v_off + c); }
            *reinterpret_cast<uint4*>(sK + r * KS + c) = kv[i];
            *reinterpret_cast<uint4*>(sV + r * KS + c) = vv[i];
        }
    };
    fetch(wid * 32);
    __syncthreads();

    uint32_t q_reg[NK][4];
    #pragma unroll
    for (int k = 0; k < NK; ++k)
        tf_ldmatrix_x4(q_reg[k][0], q_reg[k][1], q_reg[k][2], q_reg[k][3],
                       sQ + (lane & 15) * KS + k * 16 + (lane >> 4) * 8);

    float o[C8][4], m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < C8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const int qr0 = q0 + g, qr1 = qr0 + 8;

    for (int k0 = wid * 32; k0 < S_kv; k0 += 128) {
        if (k0 >= 128) { fetch(k0); __syncwarp(); }
        float s[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
            #pragma unroll
            for (int k = 0; k < NK; ++k) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (n * 8 + (lane & 7)) * KS + k * 16 + ((lane >> 3) & 1) * 8);
                mma_m16n8k16_f32(s[n], q_reg[k], b0, b1);
            }
#if TE_HAS_SOFTCAP
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = te_apply_softcap(s[n][i], cap_log2);
#endif
        }
#if TE_POS_MODE == 1
        te_add_mpnet_bias(s, sRel, sLut, positions, seq_start, S_kv, qr0, qr1, k0, t);
#endif
        float n0 = -INFINITY, n1 = -INFINITY;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int kp = k0 + n * 8 + 2 * t;
            if (kp >= S_kv) s[n][0] = s[n][2] = -INFINITY;
            if (kp + 1 >= S_kv) s[n][1] = s[n][3] = -INFINITY;
            n0 = fmaxf(n0, fmaxf(s[n][0], s[n][1]));
            n1 = fmaxf(n1, fmaxf(s[n][2], s[n][3]));
        }
        n0 = fmaxf(n0, __shfl_xor_sync(0xffffffff, n0, 1)); n0 = fmaxf(n0, __shfl_xor_sync(0xffffffff, n0, 2));
        n1 = fmaxf(n1, __shfl_xor_sync(0xffffffff, n1, 1)); n1 = fmaxf(n1, __shfl_xor_sync(0xffffffff, n1, 2));
        n0 = fmaxf(n0, m0);
        n1 = fmaxf(n1, m1);
        if (k0 >= 128) {
            const float a0 = tf_ex2_ftz(fmaxf(m0 - n0, -115.0f)), a1 = tf_ex2_ftz(fmaxf(m1 - n1, -115.0f));
            l0 *= a0;
            l1 *= a1;
            #pragma unroll
            for (int j = 0; j < C8; ++j) { o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1; }
        }
        m0 = n0;
        m1 = n1;

        float e0 = 0.0f, e1 = 0.0f;
        uint32_t p[2][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float p0 = te_softmax_weight(s[n][0], m0), p1 = te_softmax_weight(s[n][1], m0);
            const float p2 = te_softmax_weight(s[n][2], m1), p3 = te_softmax_weight(s[n][3], m1);
            e0 += p0 + p1;
            e1 += p2 + p3;
            p[n >> 1][(n & 1) * 2] = pack_f2_to_h2_u32(p0, p1);
            p[n >> 1][(n & 1) * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
        }
        e0 += __shfl_xor_sync(0xffffffff, e0, 1); e0 += __shfl_xor_sync(0xffffffff, e0, 2);
        e1 += __shfl_xor_sync(0xffffffff, e1, 1); e1 += __shfl_xor_sync(0xffffffff, e1, 2);
        l0 += e0;
        l1 += e1;
        #pragma unroll
        for (int k = 0; k < 2; ++k)
            #pragma unroll
            for (int j = 0; j < C8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + (k * 16 + (lane & 15)) * KS + j * 8);
                mma_m16n8k16_f32(o[j], p[k], b0, b1);
            }
        __syncwarp();
    }

    if (t == 0) { sMax[wid][g] = m0; sMax[wid][g + 8] = m1; }
    __syncthreads();
    const float x0 = fmaxf(fmaxf(sMax[0][g], sMax[1][g]), fmaxf(sMax[2][g], sMax[3][g]));
    const float x1 = fmaxf(fmaxf(sMax[0][g + 8], sMax[1][g + 8]), fmaxf(sMax[2][g + 8], sMax[3][g + 8]));
    const float a0 = tf_ex2_ftz(fmaxf(m0 - x0, -115.0f)), a1 = tf_ex2_ftz(fmaxf(m1 - x1, -115.0f));
    // The key and value tiles are no longer needed: they carry the partial sums to the warp that adds them.
    float4* part = reinterpret_cast<float4*>(&sKV[0][0][0]);
    if (t == 0) { sSum[wid][g] = l0 * a0; sSum[wid][g + 8] = l1 * a1; }
    #pragma unroll
    for (int j = 0; j < C8; ++j)
        part[(wid * C8 + j) * 32 + lane] = make_float4(o[j][0] * a0, o[j][1] * a0, o[j][2] * a1, o[j][3] * a1);
    __syncthreads();
    const float inv0 = 1.0f / fmaxf(sSum[0][g] + sSum[1][g] + sSum[2][g] + sSum[3][g], 1e-20f);
    const float inv1 = 1.0f / fmaxf(sSum[0][g + 8] + sSum[1][g + 8] + sSum[2][g + 8] + sSum[3][g + 8], 1e-20f);
    __half* out = Out + (size_t)seq_start * q_dim + q_off;
    #pragma unroll
    for (int i = 0; i < C8 / 4; ++i) {
        const int j = wid * (C8 / 4) + i;
        const float4 u0 = part[j * 32 + lane], u1 = part[(C8 + j) * 32 + lane];
        const float4 u2 = part[(2 * C8 + j) * 32 + lane], u3 = part[(3 * C8 + j) * 32 + lane];
        if (qr0 < S)
            *reinterpret_cast<uint32_t*>(out + (size_t)qr0 * q_dim + j * 8 + t * 2) =
                pack_f2_to_h2_u32((u0.x + u1.x + u2.x + u3.x) * inv0, (u0.y + u1.y + u2.y + u3.y) * inv0);
        if (qr1 < S)
            *reinterpret_cast<uint32_t*>(out + (size_t)qr1 * q_dim + j * 8 + t * 2) =
                pack_f2_to_h2_u32((u0.z + u1.z + u2.z + u3.z) * inv1, (u0.w + u1.w + u2.w + u3.w) * inv1);
    }
#endif
}

#define TE_ATTN_K4(HD) \
extern "C" __global__ __launch_bounds__(128, 2) void te_attn_bq16_k4_hd##HD( \
    const __half* __restrict__ QKV, const float* __restrict__ qkv_bias, const int* __restrict__ cu_seqlens, \
    const uint32_t* __restrict__ q_tile_desc, const float* __restrict__ rel_pos_bias, \
    const unsigned char* __restrict__ rel_lut, __half* __restrict__ Out, const TextEncDynParams* __restrict__ dyn, \
    int H, int H_kv, float scale, int half_win, float softcap, const int* __restrict__ positions, \
    const int* __restrict__ k_lens) { \
    (void)half_win; \
    te_attn_bq16_k4_impl<HD>(QKV, qkv_bias, cu_seqlens, q_tile_desc, rel_pos_bias, rel_lut, Out, dyn, H, H_kv, scale, \
                             softcap, positions, k_lens); \
}
TE_ATTN_K4(64)
TE_ATTN_K4(32)
#undef TE_ATTN_K4

#if (TE_POS_MODE == 3 || TE_TWO_INPUTS) && TF_HAS_MMA_SM75
// =========================================================================
// 11. DeBERTa attention on the tensor cores: 32 query rows, 64 columns per head
//     The score of query q and key k with distance d = q - k is  q . k + q . Rk[d] + k . Rq[d]  (+ T[d], see below).
//     T is there for packs that keep the keys without their mean c (see the packer): c . Rq[d], with the scale.
//     A tile of 32 x 32 pairs has 63 distances, so the last two terms are products with 64 rows of the tables, and
//     each pair picks its value from them. The next key tile moves the distances by 32: one half of the rows of Rq, and
//     of the products with q, stays. So they live in a ring, distance d at d & 63.
//     Four warps: two groups of 16 queries by two groups of 16 keys. A warp keeps the running softmax of its own keys,
//     and the two halves are added at the end.
//     Grid: (tiles_bucket, H, 1), Block: (128, 1, 1)
// =========================================================================
// TWO reads queries, keys and values as two halves, the second ones lo_rows rows further on, and the tables with
// relative_rest. It splits the weights of the softmax in the same way and writes both halves of the result. Products of
// two second halves are far below FP16. The tables need it as much as the rest: all pairs with the same distance share
// their rounding, so it does not average out.
// RELATIVE false leaves the tables out: plain scores, for models whose positions are in the queries and keys already.
// Their list has tiles of 64 queries, two blocks each.
template <bool TWO, bool RELATIVE = true>
__device__ __forceinline__ void te_attn_relative_impl(
    const __half* __restrict__ QKV, const float* __restrict__ qkv_bias, const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc, const __half* __restrict__ relative, const __half* __restrict__ relative_rest,
    const int* __restrict__ rel_lut, const float* __restrict__ rel_shift, __half* __restrict__ Out, const TextEncDynParams* __restrict__ dyn,
    int H, float scale, int rel_center, const int* __restrict__ k_lens, int lo_rows)
{
    constexpr int HD = 64, C8 = HD / 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const int t_idx = RELATIVE ? (int)blockIdx.x : (int)blockIdx.x >> 1, h = (int)blockIdx.y;
    if (t_idx >= dyn->total_q_tiles) return;
    const uint32_t td = q_tile_desc[t_idx];
    const int b = (int)(td >> 16), q0 = RELATIVE ? (int)(td & 0xFFFFu) * 32 : (int)(td & 0xFFFFu) * 64 + ((int)blockIdx.x & 1) * 32;
    const int seq_start = cu_seqlens[b], S = cu_seqlens[b + 1] - seq_start;
    const int S_kv = k_lens != nullptr ? k_lens[b] : S;
    if (q0 >= S) return;

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wq = wid & 1, wk = wid >> 1, row16 = lane & 15, hi8 = (lane >> 4) * 8;
    const int q_dim = H * HD, stride = 3 * q_dim, q_off = h * HD, k_off = q_dim + q_off, v_off = 2 * q_dim + q_off;
    const __half* base = QKV + (size_t)seq_start * stride;

    constexpr int HALVES = TWO ? 2 : 1;
    // 48 KB with two halves, all that a block may have. So rows are not padded against bank conflicts: groups of 8
    // values change places with the row instead.
    __shared__ __align__(16) __half sK[HALVES][32 * HD], sV[HALVES][32 * HD];
    // The room of the values has two more uses. The queries move from there to registers before the loop. With two halves
    // the rest of Rq is there until the scores are done, and the values come after that.
    __half (*sQ)[32 * HD] = sV;
    __half* sRqRest = &sV[0][0];
    __shared__ __align__(16) __half sRq[RELATIVE ? 64 * HD : 8], sRk[HALVES][RELATIVE ? 32 * HD : 8];
    __shared__ __align__(16) float sPair[2][32 * 64];  // [0]: query by distance, [1]: key by distance
    auto at = [](int row, int col) { return row * HD + (col ^ ((row & 7) << 3)); };
    auto pair_at = [](int row, int col) { return row * 64 + (col ^ ((row & 3) << 3)); };

    auto with_bias = [&](uint4 v, int off) {
#if TE_ATTN_FUSES_QKV_BIAS
        return add_bias_h8(v, *reinterpret_cast<const float4*>(qkv_bias + off),
                           *reinterpret_cast<const float4*>(qkv_bias + off + 4));
#else
        (void)off;
        return v;
#endif
    };
    const int r0 = tid >> 3, c8 = (tid & 7) << 3;
    auto table_row = [&](int d) {
        return (size_t)rel_lut[rel_center + max(-rel_center, min(rel_center, d))] * 2 * q_dim + q_off + c8;
    };
    // Rows d0 .. d0 + 31 of both tables; d0 is a multiple of 32.
    auto load_distances = [&](int d0) {
        const int first = d0 & 63;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0 + p * 16;
            const size_t from = table_row(d0 + r);
            *reinterpret_cast<uint4*>(sRq + at(first + r, c8)) = *reinterpret_cast<const uint4*>(relative + from);
            *reinterpret_cast<uint4*>(sRk[0] + at(r, c8)) = *reinterpret_cast<const uint4*>(relative + from + q_dim);
            if (TWO) *reinterpret_cast<uint4*>(sRk[HALVES - 1] + at(r, c8)) = *reinterpret_cast<const uint4*>(relative_rest + from + q_dim);
        }
    };

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = r0 + p * 16, gq = q0 + r;
        #pragma unroll
        for (int i = 0; i < HALVES; ++i) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gq < S) v = *reinterpret_cast<const uint4*>(base + ((size_t)i * lo_rows + gq) * stride + q_off + c8);
            if (i == 0 && gq < S) v = with_bias(v, q_off + c8);
            *reinterpret_cast<uint4*>(sQ[i] + at(r, c8)) = v;
        }
    }
    if constexpr (RELATIVE) load_distances(q0);
    __syncthreads();

    uint32_t q_reg[HALVES][4][4];
    #pragma unroll
    for (int i = 0; i < HALVES; ++i)
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            tf_ldmatrix_x4(q_reg[i][k][0], q_reg[i][k][1], q_reg[i][k][2], q_reg[i][k][3], sQ[i] + at(wq * 16 + row16, k * 16 + hi8));

    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 8;
    auto store_pairs = [&](float* to, int row, int col, const float (&s)[4]) {
        *reinterpret_cast<float2*>(to + pair_at(row + g, col + 2 * t)) = make_float2(s[0], s[1]);
        *reinterpret_cast<float2*>(to + pair_at(row + g + 8, col + 2 * t)) = make_float2(s[2], s[3]);
    };
    // For the 32 distances from d0 on. T[d] comes in here, because it is the same for all queries.
    auto queries_by_distance = [&](int d0) {
        const int half = d0 & 63;
        float s[2][4] = {};
        float shift[2][2] = {};
        if (rel_shift != nullptr)
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int d = max(-rel_center, min(rel_center, d0 + wk * 16 + (n >> 1) * 8 + 2 * t + (n & 1)));
                shift[n >> 1][n & 1] = rel_shift[(size_t)rel_lut[rel_center + d] * H + h];
            }
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sRk[0] + at(wk * 16 + n * 8 + b_row, k * 16 + b_col));
                #pragma unroll
                for (int i = 0; i < HALVES; ++i) mma_m16n8k16_f32(s[n], q_reg[i][k], b0, b1);
                if (TWO) {
                    tf_ldmatrix_x2(b0, b1, sRk[HALVES - 1] + at(wk * 16 + n * 8 + b_row, k * 16 + b_col));
                    mma_m16n8k16_f32(s[n], q_reg[0][k], b0, b1);
                }
            }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = s[n][i] * scale + shift[n][i & 1];
            store_pairs(sPair[0], wq * 16, half + wk * 16 + n * 8, s[n]);
        }
    };
    if constexpr (RELATIVE) queries_by_distance(q0);

    float o[C8][4];
    #pragma unroll
    for (int j = 0; j < C8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    const int qr = wq * 16 + g;

    // The keys or the values of the tile from k0 on.
    auto load_rows = [&](__half (*to)[32 * HD], int k0, int off) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0 + p * 16, gk = k0 + r;
            #pragma unroll
            for (int i = 0; i < HALVES; ++i) {
                uint4 v = make_uint4(0, 0, 0, 0);
                if (gk < S_kv) v = *reinterpret_cast<const uint4*>(base + ((size_t)i * lo_rows + gk) * stride + off + c8);
                if (i == 0 && gk < S_kv) v = with_bias(v, off + c8);
                *reinterpret_cast<uint4*>(to[i] + at(r, c8)) = v;
            }
        }
    };
    for (int k0 = 0; k0 < S_kv; k0 += 32) {
        __syncthreads();  // the last tile has been read
        const int d0 = q0 - k0 - 32;
        load_rows(sK, k0, k_off);
        if (!TWO) load_rows(sV, k0, v_off);
        if constexpr (RELATIVE) load_distances(d0);
        if (TWO && RELATIVE)
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int d = d0 + r0 + p * 16;
                *reinterpret_cast<uint4*>(sRqRest + at(d & 63, c8)) = *reinterpret_cast<const uint4*>(relative_rest + table_row(d));
            }
        __syncthreads();

        if constexpr (RELATIVE) {
            queries_by_distance(d0);
            float s[4][4] = {};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a[HALVES][4];
                #pragma unroll
                for (int i = 0; i < HALVES; ++i)
                    tf_ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3], sK[i] + at(wk * 16 + row16, k * 16 + hi8));
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, sRq + at(wq * 32 + n * 8 + b_row, k * 16 + b_col));
                    #pragma unroll
                    for (int i = 0; i < HALVES; ++i) mma_m16n8k16_f32(s[n], a[i], b0, b1);
                    if (TWO) {
                        tf_ldmatrix_x2(b0, b1, sRqRest + at(wq * 32 + n * 8 + b_row, k * 16 + b_col));
                        mma_m16n8k16_f32(s[n], a[0], b0, b1);
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) store_pairs(sPair[1], wk * 16, wq * 32 + n * 8, s[n]);
        }
        float s[2][4] = {};
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK[0] + at(wk * 16 + n * 8 + b_row, k * 16 + b_col));
                #pragma unroll
                for (int i = 0; i < HALVES; ++i) mma_m16n8k16_f32(s[n], q_reg[i][k], b0, b1);
                if (TWO) {
                    tf_ldmatrix_x2(b0, b1, sK[HALVES - 1] + at(wk * 16 + n * 8 + b_row, k * 16 + b_col));
                    mma_m16n8k16_f32(s[n], q_reg[0][k], b0, b1);
                }
            }
        __syncthreads();
        if (TWO) load_rows(sV, k0, v_off);

        float n0 = m0, n1 = m1;
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = qr + (i >> 1) * 8, k = wk * 16 + n * 8 + 2 * t + (i & 1);
                const int d = (q0 + q - k0 - k) & 63;
                float v = RELATIVE ? ((s[n][i] + sPair[1][pair_at(k, d)]) * scale + sPair[0][pair_at(q, d)]) * LOG2E : s[n][i] * scale * LOG2E;
                if (k0 + k >= S_kv) v = -INFINITY;
                s[n][i] = v;
                if (i < 2) n0 = fmaxf(n0, v); else n1 = fmaxf(n1, v);
            }
        n0 = fmaxf(n0, __shfl_xor_sync(0xffffffff, n0, 1)); n0 = fmaxf(n0, __shfl_xor_sync(0xffffffff, n0, 2));
        n1 = fmaxf(n1, __shfl_xor_sync(0xffffffff, n1, 1)); n1 = fmaxf(n1, __shfl_xor_sync(0xffffffff, n1, 2));
        const float a0 = m0 > -INFINITY ? tf_ex2_ftz(fmaxf(m0 - n0, -115.0f)) : 0.0f;
        const float a1 = m1 > -INFINITY ? tf_ex2_ftz(fmaxf(m1 - n1, -115.0f)) : 0.0f;
        m0 = n0;
        m1 = n1;
        float e0 = 0.0f, e1 = 0.0f;
        uint32_t p[HALVES][4];
        auto rest_of = [](uint32_t v, float a, float c) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
            return pack_f2_to_h2_u32(a - f.x, c - f.y);
        };
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float p0 = te_softmax_weight(s[n][0], m0), p1 = te_softmax_weight(s[n][1], m0);
            const float p2 = te_softmax_weight(s[n][2], m1), p3 = te_softmax_weight(s[n][3], m1);
            e0 += p0 + p1;
            e1 += p2 + p3;
            p[0][n * 2] = pack_f2_to_h2_u32(p0, p1);
            p[0][n * 2 + 1] = pack_f2_to_h2_u32(p2, p3);
            if (TWO) {
                p[HALVES - 1][n * 2] = rest_of(p[0][n * 2], p0, p1);
                p[HALVES - 1][n * 2 + 1] = rest_of(p[0][n * 2 + 1], p2, p3);
            }
        }
        e0 += __shfl_xor_sync(0xffffffff, e0, 1); e0 += __shfl_xor_sync(0xffffffff, e0, 2);
        e1 += __shfl_xor_sync(0xffffffff, e1, 1); e1 += __shfl_xor_sync(0xffffffff, e1, 2);
        l0 = l0 * a0 + e0;
        l1 = l1 * a1 + e1;
        if (TWO) __syncthreads();
        #pragma unroll
        for (int j = 0; j < C8; ++j) {
            uint32_t b0, b1;
            tf_ldmatrix_x2_trans(b0, b1, sV[0] + at(wk * 16 + row16, j * 8));
            o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
            #pragma unroll
            for (int i = 0; i < HALVES; ++i) mma_m16n8k16_f32(o[j], p[i], b0, b1);
            if (TWO) {
                tf_ldmatrix_x2_trans(b0, b1, sV[HALVES - 1] + at(wk * 16 + row16, j * 8));
                mma_m16n8k16_f32(o[j], p[0], b0, b1);
            }
        }
    }

    // Bring the sums over both key groups to one maximum and add them. The keys are done with, so their room serves.
    __syncthreads();
    float (*sMax)[16] = reinterpret_cast<float (*)[16]>(&sK[0][0]);
    float (*sSum)[16] = sMax + 4;
    if (t == 0) { sMax[wid][g] = m0; sMax[wid][g + 8] = m1; }
    __syncthreads();
    const float x0 = fmaxf(sMax[wq][g], sMax[wq + 2][g]), x1 = fmaxf(sMax[wq][g + 8], sMax[wq + 2][g + 8]);
    const float a0 = tf_ex2_ftz(fmaxf(m0 - x0, -115.0f)), a1 = tf_ex2_ftz(fmaxf(m1 - x1, -115.0f));
    if (t == 0) { sSum[wid][g] = l0 * a0; sSum[wid][g + 8] = l1 * a1; }
    float4* part = reinterpret_cast<float4*>(&sPair[0][0]);
    #pragma unroll
    for (int j = 0; j < C8; ++j)
        part[(wid * C8 + j) * 32 + lane] = make_float4(o[j][0] * a0, o[j][1] * a0, o[j][2] * a1, o[j][3] * a1);
    __syncthreads();
    const float inv0 = 1.0f / fmaxf(sSum[wq][g] + sSum[wq + 2][g], 1e-20f);
    const float inv1 = 1.0f / fmaxf(sSum[wq][g + 8] + sSum[wq + 2][g + 8], 1e-20f);
    __half* out = Out + (size_t)(seq_start + q0 + qr) * q_dim + q_off + 2 * t;
    auto put = [&](size_t at, float a, float c) {
        const uint32_t v = pack_f2_to_h2_u32(a, c);
        *reinterpret_cast<uint32_t*>(out + at) = v;
        if (TWO) {
            const float2 r = __half22float2(*reinterpret_cast<const __half2*>(&v));
            *reinterpret_cast<uint32_t*>(out + at + (size_t)lo_rows * q_dim) = pack_f2_to_h2_u32(a - r.x, c - r.y);
        }
    };
    #pragma unroll
    for (int i = 0; i < C8 / 2; ++i) {
        const int j = wk * (C8 / 2) + i;
        const float4 u = part[(wq * C8 + j) * 32 + lane], v = part[((wq + 2) * C8 + j) * 32 + lane];
        if (q0 + qr < S) put(j * 8, (u.x + v.x) * inv0, (u.y + v.y) * inv0);
        if (q0 + qr + 8 < S) put(j * 8 + (size_t)8 * q_dim, (u.z + v.z) * inv1, (u.w + v.w) * inv1);
    }
}

#define TE_ATTN_RELATIVE(NAME, TWO, BLOCKS) \
extern "C" __global__ __launch_bounds__(128, BLOCKS) void NAME( \
    const __half* __restrict__ QKV, const float* __restrict__ qkv_bias, const int* __restrict__ cu_seqlens, \
    const uint32_t* __restrict__ q_tile_desc, const __half* __restrict__ relative, const __half* __restrict__ relative_rest, \
    const int* __restrict__ rel_lut, const float* __restrict__ rel_shift, __half* __restrict__ Out, const TextEncDynParams* __restrict__ dyn, \
    int H, float scale, int rel_center, const int* __restrict__ k_lens, int lo_rows) { \
    te_attn_relative_impl<TWO>(QKV, qkv_bias, cu_seqlens, q_tile_desc, relative, relative_rest, rel_lut, rel_shift, Out, dyn, \
                               H, scale, rel_center, k_lens, lo_rows); \
}
#if TE_POS_MODE == 3
TE_ATTN_RELATIVE(te_attn_relative_hd64, false, 2)
#if TE_TWO_INPUTS
TE_ATTN_RELATIVE(te_attn_relative_two_hd64, true, 2)
#endif
#else
extern "C" __global__ __launch_bounds__(128, 2) void te_attn_two_hd64(
    const __half* __restrict__ QKV, const float* __restrict__ qkv_bias, const int* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ q_tile_desc, __half* __restrict__ Out, const TextEncDynParams* __restrict__ dyn,
    int H, float scale, const int* __restrict__ k_lens, int lo_rows)
{
    te_attn_relative_impl<true, false>(QKV, qkv_bias, cu_seqlens, q_tile_desc, nullptr, nullptr, nullptr, nullptr, Out, dyn,
                                       H, scale, 0, k_lens, lo_rows);
}
#endif
#undef TE_ATTN_RELATIVE
#endif
