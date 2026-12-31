// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Apple Silicon Text Encoder & Reranker Kernel Suite (tf_text_enc.metal)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — Metal 3 / Metal 4 MSL only.
//
// Supports in ONE unified config-driven engine:
//   - XLM-RoBERTa-Large / RoBERTa (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `Snowflake/snowflake-arctic-embed-l-v2.0`)
//   - MPNet (`sentence-transformers/all-mpnet-base-v2` — shared 32-bucket relative-position bias in FlashAttn2 SRAM!)
//   - NomicBert (`nomic-ai/nomic-embed-text-v1.5` — RoPE theta=1000 + SwiGLU)
//   - GTE-Multilingual (`Alibaba-NLP/gte-multilingual-base` — linear-scaled RoPE theta=160000 + GEGLU)
//   - BERT (`thenlper/gte-small`, `BAAI/bge-large-en-v1.5`, `intfloat/e5-small-v2` — Dh=32 & Dh=64 fast paths!)
//   - ModernBERT (`hindsight-ai/hs-rerank-1`, `deepvk/USER2-base`, `Horizon-Labs/multilingual-reranker-small` — Pre-LN, alternating local/global RoPE + sliding window, GEGLU, ModernBERT classifier head!)
//   - PLaMoBi (`pfnet/plamo-embedding-1b` — Pre-RMSNorm, 16:1 GQA, per-head QK-norm, RoPE, Dh=128 simdgroup FlashAttn2, SwiGLU!)
//   - EmbeddingGemma-2 (`google/embeddinggemma-2`, `onnx-community/embeddinggemma-2-ONNX` — Pre+Post RMSNorm, QKV-norm, hybrid Dh=256/512 GQA sliding/global attention, PLE sub-block, layer_scalar, output projection!)
//
// Key Architectural Optimizations:
//   1. True unpadded sequence packing: M_active = sum(seq_lens) — ZERO wasted FLOPs on PAD tokens!
//   2. Pure FP16->FP16 MPSMatrixMultiplication + FP32 residual stream fused with Post-LN / Pre-Norm!
//   3. 1-Encoder simdgroup_half8x8 FlashAttention-2 (Dh=32, Dh=64, Dh=128 fast paths + Dh=256/512 cooperative SRAM path),
//      GQA, sliding-window block skipping, fused QKV bias, fused MPNet relative-position bias LUT in SRAM, hardware exp2!

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int  TE_POS_MODE       [[function_constant(20)]]; // 0=ABS, 1=MPNET, 2=ROPE
constant bool TE_HAS_QKV_BIAS   [[function_constant(21)]];
constant int  TE_ACT_TYPE       [[function_constant(22)]]; // 0=GELU_EXACT, 1=GELU_TANH, 2=SILU
constant bool TE_HAS_BIAS       [[function_constant(23)]];
constant bool TE_WRITE_F16      [[function_constant(24)]];
constant bool TE_HAS_POS_EMB    [[function_constant(25)]];
constant bool TE_HAS_TT_EMB     [[function_constant(26)]];
constant int  TE_NORM_TYPE      [[function_constant(27)]]; // 0=LayerNorm, 1=RMSNorm
constant bool TE_HAS_NORM_BIAS  [[function_constant(28)]]; // true if LN has bias tensor
constant bool TE_RMS_ADD_ONE    [[function_constant(29)]]; // true if RMSNorm scales by (1 + w)
constant bool TE_EMB_NORM       [[function_constant(30)]]; // true if embedding applies norm
constant bool TE_HAS_WINDOW     [[function_constant(31)]]; // true if local sliding-window mask active
constant bool TE_QK_PER_HEAD    [[function_constant(32)]]; // true if q_norm_w is [H, Dh] & k_norm_w is [H_kv, Dh]
constant bool TE_V_NORM         [[function_constant(33)]]; // true if V has unit-RMS norm (EmbeddingGemma-2)
constant bool TE_WRITE_RES_NORM [[function_constant(34)]]; // true if norm output overwrites res (fp32)
constant bool TE_HAS_SOFTCAP    [[function_constant(35)]]; // true if attn logit softcap > 0
constant bool TE_HAS_NEXT_NORM  [[function_constant(36)]]; // true if post-delta norm also computes next pre-norm
constant bool TE_HAS_SCALAR     [[function_constant(37)]]; // true if residual multiplied by layer_scalar

// =========================================================================
// Saturated activations and explicit NaN propagation
// =========================================================================
inline float te_tanh_safe(float x) {
    // Test the bits so fast-math cannot fold away the NaN check.
    if ((as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u) return x;
    return tanh(clamp(x, -15.0f, 15.0f));
}

inline float te_softmax_weight(float score, float maximum, bool visible) {
    if (!visible) return 0.0f;
    if (TE_HAS_SOFTCAP && (as_type<uint>(score) & 0x7fffffffu) > 0x7f800000u) return score;
    return maximum > -INFINITY ? fast::exp2(clamp(score - maximum, -115.0f, 0.0f)) : 0.0f;
}

inline float te_silu_safe(float x) {
    return x / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

// Exact Abramowitz & Stegun 7.1.26 erf (max error 1.5e-7, 0 NaNs)
inline float te_erf_as(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(clamp(-ax * ax, -80.0f, 0.0f));
    return s * y;
}

inline float te_act(float x) {
    if (TE_ACT_TYPE == 3) {
        return max(x, 0.0f);
    } else if (TE_ACT_TYPE == 2) {
        return te_silu_safe(x);
    } else if (TE_ACT_TYPE == 1) {
        float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + te_tanh_safe(inner));
    } else {
        return 0.5f * x * (1.0f + te_erf_as(x * 0.7071067811865475f));
    }
}

// =========================================================================
// 1. Unpadded Embedding Lookup + Optional Scale + Optional Norm -> b_res & b_xnorm
// =========================================================================
struct EmbedParams {
    int M, D;
    int vocab_size, max_pos, type_vocab_size, pos_offset;
    float eps;
    float emb_scale;
    int token_dropout;
};

kernel void te_embed_ln_f16(
    device const int* input_ids       [[buffer(0)]], // [M]
    device const int* tok_pos         [[buffer(1)]], // [M]
    device const int* tok_type_ids    [[buffer(2)]], // [M] (or dummy if !TE_HAS_TT_EMB)
    device const half* word_emb       [[buffer(3)]], // [V, D] fp16
    device const half* pos_emb        [[buffer(4)]], // [max_pos, D] fp16
    device const half* tt_emb         [[buffer(5)]], // [type_vocab, D] fp16
    device const float* ln_w          [[buffer(6)]], // [D] fp32
    device const float* ln_b          [[buffer(7)]], // [D] fp32
    device float* res_out             [[buffer(8)]], // [M, D] fp32
    device half* xnorm_out            [[buffer(9)]], // [M, D] fp16
    constant EmbedParams& p           [[buffer(10)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;

    const float scale = p.token_dropout ? as_type<float>(tok_type_ids[row]) : p.emb_scale;
    int D4 = p.D >> 2;
    int wid = clamp(input_ids[row], 0, p.vocab_size - 1);
    int pid = TE_HAS_POS_EMB ? clamp(tok_pos[row] + p.pos_offset, 0, p.max_pos - 1) : 0;
    int ttid = (TE_HAS_TT_EMB && p.type_vocab_size > 1)
        ? clamp(tok_type_ids[row], 0, p.type_vocab_size - 1) : 0;

    device const half4* w4 = (device const half4*)word_emb + (size_t)wid * D4;
    device const half4* p4 = TE_HAS_POS_EMB ? ((device const half4*)pos_emb + (size_t)pid * D4) : nullptr;
    device const half4* t4 = TE_HAS_TT_EMB  ? ((device const half4*)tt_emb + (size_t)ttid * D4) : nullptr;
    device float4* r4 = (device float4*)res_out + (size_t)row * D4;
    device half4* y4  = (device half4*)xnorm_out + (size_t)row * D4;

    if (!TE_EMB_NORM) {
        for (int i = int(tid); i < D4; i += int(tpg)) {
            float4 v = float4(w4[i]) * scale;
            if (TE_HAS_POS_EMB) v += float4(p4[i]);
            if (TE_HAS_TT_EMB)  v += float4(t4[i]);
            r4[i] = v;
            y4[i] = half4(v);
        }
        return;
    }

    const float shift = (TE_NORM_TYPE == 0) ? (float(w4[0].x) * scale + (TE_HAS_POS_EMB ? float(p4[0].x) : 0.0f) + (TE_HAS_TT_EMB ? float(t4[0].x) : 0.0f)) : 0.0f;
    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = float4(w4[i]) * scale;
        if (TE_HAS_POS_EMB) v += float4(p4[i]);
        if (TE_HAS_TT_EMB)  v += float4(t4[i]);
        float4 z = v - shift;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        if (TE_NORM_TYPE == 0) sum += z.x + z.y + z.z + z.w;
        sum2 += dot(z, z);
    }

    threadgroup float s_sum[32];
    threadgroup float s_sum2[32];
    threadgroup float s_mean;
    threadgroup float s_inv;

    if (TE_NORM_TYPE == 0) sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) {
        if (TE_NORM_TYPE == 0) s_sum[sg] = sum;
        s_sum2[sg] = sum2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) {
            if (TE_NORM_TYPE == 0) ts += s_sum[j];
            ts2 += s_sum2[j];
        }
        if (TE_NORM_TYPE == 0) {
            float mean = ts / float(p.D);
            float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
            s_mean = mean;
            s_inv = rsqrt(var + p.eps);
        } else {
            s_mean = 0.0f;
            s_inv = rsqrt(ts2 / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean, inv = s_inv;
    device const float4* lnw4 = (device const float4*)ln_w;
    device const float4* lnb4 = (device const float4*)ln_b;

    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            v = float4(w4[i]) * scale;
            if (TE_HAS_POS_EMB) v += float4(p4[i]);
            if (TE_HAS_TT_EMB)  v += float4(t4[i]);
        }
        idx++;
        float4 nw = lnw4[i];
        if (TE_NORM_TYPE == 1 && TE_RMS_ADD_ONE) nw += 1.0f;
        float4 y = (TE_NORM_TYPE == 0) ? (fma(v - shift, float4(inv), float4(-mean * inv)) * nw) : (v * inv * nw);
        if (TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS) y += lnb4[i];
        r4[i] = y;
        y4[i] = half4(y);
    }
}

// =========================================================================
// 1b. Standalone Norm (FP32 res -> FP16 xnorm and/or in-place FP32 res)
//     AND In-Place FP16 Scale + RMSNorm (for EmbeddingGemma-2 PLE projections!)
// =========================================================================
struct PostLnParams {
    int M, D;
    float eps;
    float scale;
    int residual_added;
};

kernel void te_norm_f32_f16(
    device float* res         [[buffer(0)]], // [M, D] fp32
    device const float* ln_w  [[buffer(1)]], // [D] fp32
    device const float* ln_b  [[buffer(2)]], // [D] fp32 (if TE_NORM_TYPE==0 && TE_HAS_NORM_BIAS)
    device half* xnorm        [[buffer(3)]], // [M, D] fp16 (if TE_WRITE_F16)
    constant PostLnParams& p  [[buffer(4)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;

    if (TE_NORM_TYPE == 0) {
        threadgroup float sum[64];
        size_t base = size_t(row) * p.D;
        if (TE_WRITE_F16) {
            tfc_norm_row<false, false, false, true>(res + base, nullptr, nullptr,
                ln_w, ln_b, TE_HAS_NORM_BIAS, xnorm + base, p.D, p.eps, sum, tid, tpg);
        } else {
            tfc_norm_row<false, false, false, false>(res + base, nullptr, nullptr,
                ln_w, ln_b, TE_HAS_NORM_BIAS, res + base, p.D, p.eps, sum, tid, tpg);
        }
        return;
    }
    int D4 = p.D >> 2;
    device float4* r4 = (device float4*)res + (size_t)row * D4;

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = r4[i];
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        if (TE_NORM_TYPE == 0) sum += v.x + v.y + v.z + v.w;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum[32];
    threadgroup float s_sum2[32];
    threadgroup float s_mean;
    threadgroup float s_inv;

    if (TE_NORM_TYPE == 0) sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) {
        if (TE_NORM_TYPE == 0) s_sum[sg] = sum;
        s_sum2[sg] = sum2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) {
            if (TE_NORM_TYPE == 0) ts += s_sum[j];
            ts2 += s_sum2[j];
        }
        if (TE_NORM_TYPE == 0) {
            float mean = ts / float(p.D);
            float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
            s_mean = mean;
            s_inv = rsqrt(var + p.eps);
        } else {
            s_mean = 0.0f;
            s_inv = rsqrt(ts2 / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean, inv = s_inv;
    device half4* y4 = (device half4*)xnorm + (size_t)row * D4;
    device const float4* lnw4 = (device const float4*)ln_w;
    device const float4* lnb4 = (device const float4*)ln_b;

    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 nw = lnw4[i];
        if (TE_NORM_TYPE == 1 && TE_RMS_ADD_ONE) nw += 1.0f;
        float4 y = (TE_NORM_TYPE == 0) ? ((v - mean) * inv * nw) : (v * inv * nw);
        if (TE_NORM_TYPE == 0 && TE_HAS_NORM_BIAS) y += lnb4[i];
        if (TE_WRITE_RES_NORM) r4[i] = y;
        if (TE_WRITE_F16) y4[i] = half4(y);
    }
}

kernel void te_ple_scale_rmsnorm_f16(
    device half* x            [[buffer(0)]], // [M*L, ple_dim] fp16 in-place
    device const float* nw    [[buffer(1)]], // [ple_dim] fp32
    constant PostLnParams& p  [[buffer(2)]], // M = total rows (M_tok * L), D = ple_dim, eps, scale
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;

    int D4 = p.D >> 2;
    device half4* x4 = (device half4*)x + (size_t)row * D4;
    float4 loc[4];
    float sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = float4(x4[i]) * p.scale;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum2[32];
    threadgroup float s_inv;
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum2[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) ts2 += s_sum2[j];
        s_inv = rsqrt(ts2 / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    device const float4* w4 = (device const float4*)nw;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : (float4(x4[i]) * p.scale);
        idx++;
        x4[i] = half4(v * inv * w4[i]);
    }
}

// =========================================================================
// 2. In-Place Optional QKV Bias + NeoX Half-Split RoPE (GQA-aware!)
//    AND Fused QK(V) RMSNorm + RoPE (for PLaMoBi & EmbeddingGemma-2!)
// =========================================================================
struct RopeParams {
    int M, H, H_kv, Dh;
    float eps;
};

kernel void te_qkv_bias_rope_f16(
    device half* QKV            [[buffer(0)]], // [M, (H + 2*H_kv)*Dh] fp16
    device const float* qkv_b   [[buffer(1)]], // [(H + 2*H_kv)*Dh] fp32 (if TE_HAS_QKV_BIAS)
    device const int* tok_pos   [[buffer(2)]], // [M]
    device const float* inv_frq [[buffer(3)]], // [Dh/2] fp32
    constant RopeParams& p      [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])     // x = i [0..Dh/2), y = h [0..H), z = row [0..M)
{
    int half_dh = p.Dh >> 1;
    int i = int(gid.x);
    int h = int(gid.y);
    int row = int(gid.z);
    if (i >= half_dh + int(p.Dh & 1) || h >= p.H || row >= p.M) return;

    int pos = tok_pos[row];
    float angle = i < half_dh ? float(pos) * inv_frq[i] : 0.0f;
    float cs = cos(angle);
    float sn = sin(angle);

    int q_dim = p.H * p.Dh;
    int kv_dim = p.H_kv * p.Dh;
    int stride_qkv = q_dim + 2 * kv_dim;
    int col0 = h * p.Dh + i;
    int col1 = col0 + half_dh;
    size_t row_base = (size_t)row * (size_t)stride_qkv;

    if (i == half_dh) {
        if (TE_HAS_QKV_BIAS) {
            int tail = h * p.Dh + p.Dh - 1;
            QKV[row_base + tail] = half(float(QKV[row_base + tail]) + qkv_b[tail]);
            if (h < p.H_kv) {
                tail += q_dim;
                QKV[row_base + tail] = half(float(QKV[row_base + tail]) + qkv_b[tail]);
                tail += kv_dim;
                QKV[row_base + tail] = half(float(QKV[row_base + tail]) + qkv_b[tail]);
            }
        }
        return;
    }

    // Q
    float q0 = float(QKV[row_base + col0]) + (TE_HAS_QKV_BIAS ? qkv_b[col0] : 0.0f);
    float q1 = float(QKV[row_base + col1]) + (TE_HAS_QKV_BIAS ? qkv_b[col1] : 0.0f);
    QKV[row_base + col0] = half(q0 * cs - q1 * sn);
    QKV[row_base + col1] = half(q1 * cs + q0 * sn);

    // K & optional V bias (only for h < H_kv)
    if (h < p.H_kv) {
        size_t kbase = row_base + (size_t)q_dim;
        float k0 = float(QKV[kbase + col0]) + (TE_HAS_QKV_BIAS ? qkv_b[q_dim + col0] : 0.0f);
        float k1 = float(QKV[kbase + col1]) + (TE_HAS_QKV_BIAS ? qkv_b[q_dim + col1] : 0.0f);
        QKV[kbase + col0] = half(k0 * cs - k1 * sn);
        QKV[kbase + col1] = half(k1 * cs + k0 * sn);

        if (TE_HAS_QKV_BIAS) {
            size_t vbase = row_base + (size_t)(q_dim + kv_dim);
            QKV[vbase + col0] = half(float(QKV[vbase + col0]) + qkv_b[q_dim + kv_dim + col0]);
            QKV[vbase + col1] = half(float(QKV[vbase + col1]) + qkv_b[q_dim + kv_dim + col1]);
        }
    }
}

// Fused per-head Q/K RMSNorm + optional V unit-RMSNorm + NeoX RoPE (supports Dh up to 512!)
kernel void te_qkv_qknorm_rope_f16(
    device half* QKV            [[buffer(0)]], // [M, (H + 2*H_kv)*Dh] fp16
    device const float* qkv_b   [[buffer(1)]], // optional bias
    device const float* q_nw    [[buffer(2)]], // [H*Dh] if TE_QK_PER_HEAD else [Dh]
    device const float* k_nw    [[buffer(3)]], // [H_kv*Dh] if TE_QK_PER_HEAD else [Dh]
    device const int* tok_pos   [[buffer(4)]], // [M]
    device const float* inv_frq [[buffer(5)]], // [Dh/2] fp32
    constant RopeParams& p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = head slot [0..H+H_kv+(V?H_kv:0)), y = row [0..M)
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    uint tpg = tpg2.x;
    int slot = int(tgid.x);
    int row = int(tgid.y);
    int total_slots = p.H + p.H_kv + (TE_V_NORM ? p.H_kv : 0);
    if (slot >= total_slots || row >= p.M) return;

    int q_dim = p.H * p.Dh;
    int kv_dim = p.H_kv * p.Dh;
    int stride_qkv = q_dim + 2 * kv_dim;
    size_t row_base = (size_t)row * (size_t)stride_qkv;

    int col_off = 0;
    bool is_v = false;
    device const float* nw = nullptr;
    if (slot < p.H) {
        col_off = slot * p.Dh;
        nw = q_nw + (TE_QK_PER_HEAD ? (slot * p.Dh) : 0);
    } else if (slot < p.H + p.H_kv) {
        int kh = slot - p.H;
        col_off = q_dim + kh * p.Dh;
        nw = k_nw + (TE_QK_PER_HEAD ? (kh * p.Dh) : 0);
    } else {
        int vh = slot - (p.H + p.H_kv);
        col_off = q_dim + kv_dim + vh * p.Dh;
        is_v = true;
    }

    device half* dst = QKV + row_base + (size_t)col_off;
    threadgroup float s_v[512];
    threadgroup float s_red[16];
    threadgroup float s_inv;

    float sum2 = 0.0f;
    for (int d = int(tid); d < p.Dh; d += int(tpg)) {
        float val = float(dst[d]);
        if (TE_HAS_QKV_BIAS) val += qkv_b[col_off + d];
        s_v[d] = val;
        sum2 += val * val;
    }

    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_red[sg] = sum2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_red[j];
        s_inv = rsqrt(t / float(p.Dh) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = s_inv;
    if (is_v) {
        for (int d = int(tid); d < p.Dh; d += int(tpg)) {
            dst[d] = half(s_v[d] * inv);
        }
        return;
    }

    for (int d = int(tid); d < p.Dh; d += int(tpg)) {
        float w = TE_RMS_ADD_ONE ? (1.0f + nw[d]) : nw[d];
        s_v[d] = s_v[d] * inv * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int half_dh = p.Dh >> 1;
    int pos = tok_pos[row];
    for (int i = int(tid); i < half_dh; i += int(tpg)) {
        float angle = float(pos) * inv_frq[i];
        float cs = cos(angle);
        float sn = sin(angle);
        float v0 = s_v[i];
        float v1 = s_v[i + half_dh];
        dst[i]           = half(v0 * cs - v1 * sn);
        dst[i + half_dh] = half(v1 * cs + v0 * sn);
    }
}

// =========================================================================
// 3. Attention over texts of different lengths that lie one after another (heads of 32, 64, 96 and 128 channels)
// =========================================================================
struct AttnParams {
    int B, H, H_kv, Dh;
    float scale;
    int half_window; // 0 = global; > 0 = attend iff abs(k - q) <= half_window
    float softcap;   // 0.0f = disabled
};

// One head of one text, for attn_pairs (tf_metal_attn.metal).
struct TextHead {
    using number = half;
    using pair = half2;
    device const half *q, *k, *v;
    device half* out;
    device const float *bias_q, *bias_k, *bias_v;
    device const float* rel;      // [bucket, H], from the column of this head on
    device const uchar* rel_lut;  // the bucket of a distance in [-128, 128]
    device const int* positions;  // of this text, negative where a token has none of its own
    int row, out_row, H, half_window;
    float scale, softcap;

    half2 query(int i, int c) const {
        const half2 x = *(device const half2*)(q + size_t(i) * row + c);
        return TE_HAS_QKV_BIAS ? half2(float2(x) + *(device const packed_float2*)(bias_q + c)) : x;
    }
    // Without a cap the bias of K adds the same number to all scores of a query, which the softmax takes out again.
    half key(int i, int c) const {
        const half x = k[size_t(i) * row + c];
        return TE_HAS_QKV_BIAS && TE_HAS_SOFTCAP ? half(float(x) + bias_k[c]) : x;
    }
    half2 value(int i, int c) const { return *(device const half2*)(v + size_t(i) * row + c); }
    float2 scores(float2 s, int i, int a, int b) const {
        s *= scale;
        if (TE_HAS_SOFTCAP) s = softcap * ATTN_LOG2E * float2(te_tanh_safe(s.x / softcap), te_tanh_safe(s.y / softcap));
        if (TE_POS_MODE == 1) {
            const int from = place(i);
            s += ATTN_LOG2E * float2(near(place(a) - from), near(place(b) - from));
        }
        return TE_HAS_WINDOW ? select(s, float2(ATTN_NEVER), abs(int2(a, b) - i) > half_window) : s;
    }
    int place(int i) const { const int p = positions[i]; return p < 0 ? i : p; }
    float near(int apart) const { return rel[size_t(rel_lut[clamp(apart, -128, 128) + 128]) * H]; }
    void write(int i, int c, float2 y) const {
        *(device half2*)(out + size_t(i) * out_row + c) = half2(TE_HAS_QKV_BIAS ? y + *(device const packed_float2*)(bias_v + c) : y);
    }
};

// Grid: [(longest text + QB * 8 - 1) / (QB * 8), H, B], 32 threads.
template <int D, int QB, int KB>
kernel void te_attn(
    device const half* QKV           [[buffer(0)]], // [M_active, (H + 2*H_kv)*D]
    device const float* qkv_bias     [[buffer(1)]], // [(H + 2*H_kv)*D] (used iff TE_HAS_QKV_BIAS)
    device const int* cu_seqlens     [[buffer(2)]], // [B+1]
    device const float* rel_pos_bias [[buffer(3)]], // [32, H] (used iff TE_POS_MODE == 1)
    device const uchar* rel_lut      [[buffer(4)]], // [257]
    device half* Out                 [[buffer(5)]], // [M_active, H*D]
    constant AttnParams& p           [[buffer(6)]],
    device const int* positions      [[buffer(7)]],
    device const int* k_lens         [[buffer(8)]], // [B]
    uint3 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int q0 = int(at.x) * QB * 8, h = int(at.y), b = int(at.z), start = cu_seqlens[b], S = cu_seqlens[b + 1] - start;
    if (q0 >= S) return;
    const int kvh = h / (p.H / p.H_kv), k_at = p.H * D + kvh * D, v_at = k_at + p.H_kv * D;
    TextHead head;
    head.row = (p.H + 2 * p.H_kv) * D; head.out_row = p.H * D;
    device const half* text = QKV + size_t(start) * head.row;
    head.q = text + h * D; head.k = text + k_at; head.v = text + v_at;
    head.out = Out + size_t(start) * head.out_row + h * D;
    head.bias_q = qkv_bias + h * D; head.bias_k = qkv_bias + k_at; head.bias_v = qkv_bias + v_at;
    head.rel = rel_pos_bias + h; head.rel_lut = rel_lut; head.positions = positions + start;
    head.H = p.H; head.half_window = p.half_window; head.softcap = p.softcap;
    head.scale = TE_HAS_SOFTCAP ? p.scale : p.scale * ATTN_LOG2E;
    const int S_k = k_lens[b];
    attn_pairs<D, QB, KB>(head, q0, S, TE_HAS_WINDOW ? max(0, q0 - p.half_window) : 0, TE_HAS_WINDOW ? min(S_k, q0 + QB * 8 + p.half_window) : S_k, lane);
}
template [[host_name("te_attn_hd32")]] kernel decltype(te_attn<32, 2, 4>) te_attn<32, 2, 4>;
template [[host_name("te_attn_hd64")]] kernel decltype(te_attn<64, 2, 2>) te_attn<64, 2, 2>;
template [[host_name("te_attn_hd96")]] kernel decltype(te_attn<96, 1, 2>) te_attn<96, 1, 2>;
template [[host_name("te_attn_hd128")]] kernel decltype(te_attn<128, 1, 2>) te_attn<128, 1, 2>;

// =========================================================================
// 4c. Cooperative SRAM-Tiled FlashAttention-2 for Large Dh (256 / 512 — EmbeddingGemma-2!)
//     4 simdgroups (128 threads) = 4 query rows per TG; caches 4 K & 4 V rows in 8 KB SRAM!
// =========================================================================
kernel void te_flash_attn2_large_dh(
    device const half* QKV           [[buffer(0)]],
    device const float* qkv_bias     [[buffer(1)]],
    device const int* cu_seqlens     [[buffer(2)]],
    device const float* rel_pos_bias [[buffer(3)]],
    device const uchar* rel_lut      [[buffer(4)]],
    device half* Out                 [[buffer(5)]],
    constant AttnParams& p           [[buffer(6)]],
    device const int* k_lens         [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q_blk (4 rows/TG), y = head, z = batch
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int b = int(tgid.z);
    int h = int(tgid.y);
    int q0 = int(tgid.x) * 4;
    if (b >= p.B || h >= p.H) return;

    int seq_start = cu_seqlens[b];
    int S = cu_seqlens[b + 1] - seq_start;
    int S_k = k_lens[b];
    if (q0 >= S) return;

    int Dh = p.Dh;
    int q_dim = p.H * Dh;
    int kv_dim = p.H_kv * Dh;
    int stride_qkv = q_dim + 2 * kv_dim;
    int kvh = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
    int qh_off = h * Dh;
    int kvh_off = kvh * Dh;
    size_t b_qkv_base = (size_t)seq_start * (size_t)stride_qkv;
    size_t b_out_base = (size_t)seq_start * (size_t)q_dim;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = TE_HAS_SOFTCAP ? p.scale : (p.scale * LOG2E);

    int q_row = q0 + int(sgid);
    int n_it = Dh >> 5; // Dh / 32 (8 for 256, 16 for 512)
    float q_loc[16];
    float acc_loc[16];
    for (int k = 0; k < n_it; ++k) {
        int d = int(lane) + k * 32;
        if (q_row < S) {
            float v = float(QKV[b_qkv_base + (size_t)q_row * stride_qkv + qh_off + d]);
            if (TE_HAS_QKV_BIAS) v += qkv_bias[qh_off + d];
            q_loc[k] = v * q_scale;
        } else {
            q_loc[k] = 0.0f;
        }
        acc_loc[k] = 0.0f;
    }

    threadgroup half sK[4 * 512]; // 4 KB
    threadgroup half sV[4 * 512]; // 4 KB

    float m_i = -INFINITY;
    float l_i = 0.0f;

    int k_start = TE_HAS_WINDOW ? (max(0, q0 - p.half_window) & ~3) : 0;
    int k_end   = TE_HAS_WINDOW ? min(S_k, q0 + 3 + p.half_window + 1) : S_k;
    int dh4 = Dh >> 2; // 64 for 256, 128 for 512

    for (int k0 = k_start; k0 < k_end; k0 += 4) {
        // Cooperatively load 4 K & V rows via half4
        for (int idx = int(tid); idx < 4 * dh4; idx += 128) {
            int kr = idx / dh4;
            int c4 = (idx - kr * dh4) << 2;
            int gk = k0 + kr;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (gk < S_k) {
                size_t row_off = b_qkv_base + (size_t)gk * stride_qkv + kvh_off + c4;
                if (TE_HAS_QKV_BIAS) {
                    kv = half4(float4(*(device const half4*)(QKV + row_off + q_dim))
                             + *(device const float4*)(qkv_bias + q_dim + kvh_off + c4));
                    vv = half4(float4(*(device const half4*)(QKV + row_off + q_dim + kv_dim))
                             + *(device const float4*)(qkv_bias + q_dim + kv_dim + kvh_off + c4));
                } else {
                    kv = *(device const half4*)(QKV + row_off + q_dim);
                    vv = *(device const half4*)(QKV + row_off + q_dim + kv_dim);
                }
            }
            *(threadgroup half4*)(sK + kr * Dh + c4) = kv;
            *(threadgroup half4*)(sV + kr * Dh + c4) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < S) {
            for (int kr = 0; kr < 4; ++kr) {
                int gk = k0 + kr;
                if (gk >= S_k) break;
                if (TE_HAS_WINDOW && abs(gk - q_row) > p.half_window) continue;
                float dp = 0.0f;
                int kbase = kr * Dh;
                for (int k = 0; k < n_it; ++k) {
                    int d = int(lane) + k * 32;
                    dp = fma(q_loc[k], float(sK[kbase + d]), dp);
                }
                float score = simd_sum(dp);
                if (TE_HAS_SOFTCAP) {
                    score = p.softcap * te_tanh_safe(score / p.softcap) * LOG2E;
                }
                float m_new = max(m_i, score);
                float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(clamp(m_i - m_new, -115.0f, 0.0f));
                float w = te_softmax_weight(score, m_new, true);
                l_i = fma(l_i, alpha, w);
                m_i = m_new;
                for (int k = 0; k < n_it; ++k) {
                    int d = int(lane) + k * 32;
                    acc_loc[k] = fma(acc_loc[k], alpha, w * float(sV[kbase + d]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_row < S) {
        float inv_l = 1.0f / max(l_i, 1e-20f);
        for (int k = 0; k < n_it; ++k) {
            int d = int(lane) + k * 32;
            Out[b_out_base + (size_t)q_row * q_dim + qh_off + d] = half(acc_loc[k] * inv_l);
        }
    }
}

// =========================================================================
// 5. Residual + bias + norm of all models without a norm of the layer's own output
// =========================================================================
// Adds the output of a layer to the residual and normalises the sum: for the next layer, while the residual keeps the sum (pre-norm
// models), or as the new residual (TE_WRITE_RES_NORM). One thread group for each row. With a thread for every 8 channels no channel is
// read twice.
kernel void te_res_norm_f16(
    device float4* res        [[buffer(0)]], // [M, D] fp32 residual
    device const half4* delta [[buffer(1)]], // [M, D] fp16 output of the layer, unless p.residual_added
    device const float4* bias [[buffer(2)]], // [D] fp32 its bias (if TE_HAS_BIAS)
    device const float4* ln_w [[buffer(3)]], // [D] fp32 norm weight
    device const float4* ln_b [[buffer(4)]], // [D] fp32 norm bias (if LN + TE_HAS_NORM_BIAS)
    device half4* xnorm       [[buffer(5)]], // [M, D] fp16 output for the next product (if TE_WRITE_F16)
    constant PostLnParams& p  [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int D4 = p.D >> 2, step = int(tpg);
    const size_t at = size_t(row) * D4;
    auto value = [&](int i) {
        float4 v = res[at + i];
        if (!p.residual_added) v += float4(delta[at + i]) + (TE_HAS_BIAS ? bias[i] : float4(0.0f));
        return v;
    };
    if (!TE_WRITE_F16 && !TE_WRITE_RES_NORM) {
        for (int i = int(tid); i < D4; i += step) res[at + i] = value(i);
        return;
    }
    const bool rms = TE_NORM_TYPE == 1;
    const float shift = rms ? 0.0f : value(0).x;
    float4 kept[2] = {float4(0.0f), float4(0.0f)}; // the first values of this thread
    float2 s = float2(0.0f);                       // the sums of the shifted values and of their squares
    for (int i = int(tid); i < D4; i += step) {
        const float4 v = value(i), z = v - shift;
        if (i < step) kept[0] = v;
        else if (i < 2 * step) kept[1] = v;
        s += float2(rms ? 0.0f : dot(z, float4(1.0f)), dot(z, z));
    }
    threadgroup float2 part[32];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); // all have read res[0] before it changes
    s = float2(0.0f);
    for (uint j = 0; j < nsg; ++j) s += part[j];
    s /= float(p.D);
    const float inv = rsqrt(max(s.y - s.x * s.x, 0.0f) + p.eps);
    for (int i = int(tid); i < D4; i += step) {
        const float4 v = i < step ? kept[0] : i < 2 * step ? kept[1] : value(i);
        float4 y = (v - shift - s.x) * inv * (rms && TE_RMS_ADD_ONE ? ln_w[i] + 1.0f : ln_w[i]);
        if (!rms && TE_HAS_NORM_BIAS) y += ln_b[i];
        res[at + i] = TE_WRITE_RES_NORM ? y : v;
        if (TE_WRITE_F16) xnorm[at + i] = half4(y);
    }
}

// =========================================================================
// 5c. Fused Post-Sublayer RMSNorm(delta) + Residual Add (+ layer_scalar) + Optional Next RMSNorm
//     (EmbeddingGemma-2: fuses post_attn/post_ffn/post_ple norm + residual + next pre-norm in 1 dispatch!)
// =========================================================================
kernel void te_norm_delta_add_res_norm_f16(
    device float* res              [[buffer(0)]], // [M, D] fp32 residual
    device const half* delta       [[buffer(1)]], // [M, D] fp16 sublayer output
    device const float* post_nw    [[buffer(2)]], // [D] fp32 post-sublayer RMSNorm weight
    device const float* next_nw    [[buffer(3)]], // [D] fp32 next pre-sublayer (or final) RMSNorm weight
    device half* xnorm             [[buffer(4)]], // [M, D] fp16 output for next GEMM (if TE_WRITE_F16)
    constant PostLnParams& p       [[buffer(5)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;

    int D4 = p.D >> 2;
    device float4* r4 = (device float4*)res + (size_t)row * D4;
    device const half4* d4 = (device const half4*)delta + (size_t)row * D4;
    device const float4* pnw4 = (device const float4*)post_nw;

    // Pass 1: RMS of delta
    float4 loc_d[4];
    float sum2_d = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 dv = float4(d4[i]);
        if (cnt < 4) loc_d[cnt] = dv;
        cnt++;
        sum2_d += dot(dv, dv);
    }

    threadgroup float s_red[32];
    threadgroup float s_inv1;
    threadgroup float s_inv2;

    sum2_d = simd_sum(sum2_d);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_red[sg] = sum2_d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_red[j];
        s_inv1 = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv1 = s_inv1;
    float sc = TE_HAS_SCALAR ? p.scale : 1.0f;

    // Pass 2: res = (res + norm(delta)) * sc; optionally accumulate sum2 for next norm
    float4 loc_r[4];
    float sum2_r = 0.0f;
    device half4* y4 = (device half4*)xnorm + (size_t)row * D4;
    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 dv = (idx < 4) ? loc_d[idx] : float4(d4[i]);
        float4 pw = TE_RMS_ADD_ONE ? (1.0f + pnw4[i]) : pnw4[i];
        float4 v = (r4[i] + dv * inv1 * pw) * sc;
        if (!TE_WRITE_RES_NORM) r4[i] = v;
        if (TE_HAS_NEXT_NORM) {
            if (idx < 4) loc_r[idx] = v;
            sum2_r += dot(v, v);
        } else if (TE_WRITE_F16) {
            y4[i] = half4(v);
        }
        idx++;
    }
    if (!TE_HAS_NEXT_NORM) return;

    sum2_r = simd_sum(sum2_r);
    if ((tid & 31) == 0) s_red[sg] = sum2_r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_red[j];
        s_inv2 = rsqrt(t / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv2 = s_inv2;
    device const float4* nnw4 = (device const float4*)next_nw;
    idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v;
        if (idx < 4) {
            v = loc_r[idx];
        } else if (TE_WRITE_RES_NORM) {
            float4 dv = float4(d4[i]);
            float4 pw = TE_RMS_ADD_ONE ? (1.0f + pnw4[i]) : pnw4[i];
            v = (r4[i] + dv * inv1 * pw) * sc;
        } else {
            v = r4[i];
        }
        idx++;
        float4 nw = TE_RMS_ADD_ONE ? (1.0f + nnw4[i]) : nnw4[i];
        float4 y = v * inv2 * nw;
        if (TE_WRITE_RES_NORM) r4[i] = y;
        if (TE_WRITE_F16) y4[i] = half4(y);
    }
}

// =========================================================================
// 6. Standard FFN Bias + Act, Gated FFN (SwiGLU / GEGLU), and PLE Gate * Input
// =========================================================================
struct ActParams {
    int M, F;
};

kernel void te_bias_act_f16(
    device half* x          [[buffer(0)]], // [M, F]
    device const float* b   [[buffer(1)]], // [F] (if TE_HAS_BIAS)
    constant ActParams& p   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = c4 [0..F/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.F || m >= p.M) return;
    if (p.F % 4) {
        for (int c = c4; c < min(p.F, c4 + 4); ++c) {
            size_t at = size_t(m) * p.F + c;
            x[at] = half(te_act(float(x[at]) + (TE_HAS_BIAS ? b[c] : 0.0f)));
        }
        return;
    }
    device half4* ptr = (device half4*)(x + (size_t)m * p.F + c4);
    float4 v = float4(*ptr);
    if (TE_HAS_BIAS) v += *(device const float4*)(b + c4);
    v.x = te_act(v.x);
    v.y = te_act(v.y);
    v.z = te_act(v.z);
    v.w = te_act(v.w);
    *ptr = half4(v);
}

// Gated MLP: input up_gate [M, 2*F] with [up (0..F), gate (F..2*F)] -> out [M, F] = act(gate) * up
kernel void te_gated_act_f16(
    device const half* up_gate [[buffer(0)]], // [M, 2*F]
    device half* out           [[buffer(1)]], // [M, F]
    constant ActParams& p      [[buffer(2)]],
    device const float* b      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])    // x = c4 [0..F/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.F || m >= p.M) return;
    size_t in_base = (size_t)m * (size_t)(2 * p.F);
    if (p.F % 4) {
        for (int c = c4; c < min(p.F, c4 + 4); ++c) {
            float u = float(up_gate[in_base + c]) + (TE_HAS_BIAS ? b[c] : 0.0f);
            float g = float(up_gate[in_base + p.F + c]) + (TE_HAS_BIAS ? b[p.F + c] : 0.0f);
            out[size_t(m) * p.F + c] = half(clamp(te_act(g) * u, -65504.0f, 65504.0f));
        }
        return;
    }
    float4 u = float4(*(device const half4*)(up_gate + in_base + c4));
    float4 g = float4(*(device const half4*)(up_gate + in_base + p.F + c4));
    if (TE_HAS_BIAS) {
        u += *(device const float4*)(b + c4);
        g += *(device const float4*)(b + p.F + c4);
    }
    float4 y;
    y.x = clamp(te_act(g.x) * u.x, -65504.0f, 65504.0f);
    y.y = clamp(te_act(g.y) * u.y, -65504.0f, 65504.0f);
    y.z = clamp(te_act(g.z) * u.z, -65504.0f, 65504.0f);
    y.w = clamp(te_act(g.w) * u.w, -65504.0f, 65504.0f);
    *(device half4*)(out + (size_t)m * p.F + c4) = half4(y);
}

struct PleGateParams {
    int M, L, ple_dim, layer_idx;
};

// In-place: gate_buf[m, c] = act(gate_buf[m, c]) * ple_all[(m * L + layer_idx) * ple_dim + c]
kernel void te_ple_act_mul_f16(
    device half* gate_buf        [[buffer(0)]], // [M, ple_dim]
    device const half* ple_all   [[buffer(1)]], // [M, L, ple_dim]
    constant PleGateParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])      // x = c4 [0..ple_dim/4), y = m [0..M)
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.ple_dim || m >= p.M) return;
    device half4* gptr = (device half4*)(gate_buf + (size_t)m * p.ple_dim + c4);
    float4 g = float4(*gptr);
    size_t ple_off = ((size_t)m * (size_t)p.L + (size_t)p.layer_idx) * (size_t)p.ple_dim + (size_t)c4;
    float4 pi = float4(*(device const half4*)(ple_all + ple_off));
    float4 y;
    y.x = te_act(g.x) * pi.x;
    y.y = te_act(g.y) * pi.y;
    y.z = te_act(g.z) * pi.z;
    y.w = te_act(g.w) * pi.w;
    *gptr = half4(y);
}

// =========================================================================
// 7. Pooling, L2 Normalize, & Classification Heads (CLS, Mean, RoBERTa & ModernBERT Rerankers)
// =========================================================================
struct PoolParams {
    int B, D, l2_norm, num_labels;
};

// POOL_CLS: extract b_res[cu_seqlens[b]] + optional L2 normalize -> out [B, D] fp32
kernel void te_pool_cls_f32(
    device const float* res      [[buffer(0)]], // [M_active, D] fp32
    device const int* cu_seqlens [[buffer(1)]], // [B+1]
    device float* out            [[buffer(2)]], // [B, D] fp32
    constant PoolParams& p       [[buffer(3)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(b_u);
    if (b >= p.B) return;
    int cls_row = cu_seqlens[b];
    device const float* src = res + (size_t)cls_row * p.D;
    device float* dst = out + (size_t)b * p.D;

    if (!p.l2_norm) {
        for (int i = int(tid); i < p.D; i += int(tpg)) dst[i] = src[i];
        return;
    }
    float s2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = src[i];
        s2 += v * v;
    }
    threadgroup float s_sum[32];
    threadgroup float s_inv;
    s2 = simd_sum(s2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum[j];
        s_inv = rsqrt(max(t, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (int i = int(tid); i < p.D; i += int(tpg)) dst[i] = src[i] * inv;
}

// POOL_MEAN: mean over b_res[cu_seqlens[b] .. cu_seqlens[b+1]-1] + optional L2 normalize -> out [B, D] fp32
kernel void te_pool_mean_f32(
    device const float* res      [[buffer(0)]], // [M_active, D] fp32
    device const int* cu_seqlens [[buffer(1)]], // [B+1]
    device float* out            [[buffer(2)]], // [B, D] fp32
    constant PoolParams& p       [[buffer(3)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(b_u);
    if (b >= p.B) return;
    int start = cu_seqlens[b];
    int end = cu_seqlens[b + 1];
    float inv_len = 1.0f / max(float(end - start), 1.0f);
    device float* dst = out + (size_t)b * p.D;

    float s2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float acc = 0.0f;
        for (int r = start; r < end; ++r) {
            acc += res[(size_t)r * p.D + i];
        }
        float v = acc * inv_len;
        dst[i] = v;
        s2 += v * v;
    }
    if (!p.l2_norm) return;

    threadgroup float s_sum[32];
    threadgroup float s_inv;
    s2 = simd_sum(s2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum[j];
        s_inv = rsqrt(max(t, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (int i = int(tid); i < p.D; i += int(tpg)) dst[i] *= inv;
}

// In-place L2 normalize [B, D] fp32 (used after output projection in EmbeddingGemma-2!)
kernel void te_l2_norm_f32(
    device float* x        [[buffer(0)]], // [B, D] fp32
    constant PoolParams& p [[buffer(1)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(b_u);
    if (b >= p.B) return;
    device float* dst = x + (size_t)b * p.D;
    float s2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = dst[i];
        s2 += v * v;
    }
    threadgroup float s_sum[32];
    threadgroup float s_inv;
    s2 = simd_sum(s2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = s2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = 0.0f;
        for (uint j = 0; j < nsg; ++j) t += s_sum[j];
        s_inv = rsqrt(max(t, 1e-12f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv;
    for (int i = int(tid); i < p.D; i += int(tpg)) dst[i] *= inv;
}

// HEAD_RERANK (RoBERTa / XLM-R): tanh(dense_out + dense_b) dot out_proj_w[c] + out_proj_b[c]
kernel void te_rerank_tanh_proj_f32(
    device const float* dense_out  [[buffer(0)]], // [B, D] fp32
    device const float* dense_b    [[buffer(1)]], // [D] fp32
    device const float* out_proj_w [[buffer(2)]], // [num_labels, D] fp32
    device const float* out_proj_b [[buffer(3)]], // [num_labels] fp32
    device float* logits_out       [[buffer(4)]], // [B, num_labels] fp32
    constant PoolParams& p         [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],  // x = c [0..num_labels), y = b [0..B)
    uint tid [[thread_index_in_threadgroup]],
    uint2 tpg2 [[threads_per_threadgroup]])
{
    uint tpg = tpg2.x;
    int c = int(tgid.x);
    int b = int(tgid.y);
    if (c >= p.num_labels || b >= p.B) return;

    device const float* xr = dense_out + (size_t)b * p.D;
    device const float* wr = out_proj_w + (size_t)c * p.D;
    float acc = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float h = te_tanh_safe(xr[i] + dense_b[i]);
        acc += h * wr[i];
    }

    threadgroup float s_sum[32];
    acc = simd_sum(acc);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint nsg = tpg >> 5;
        float t = out_proj_b[c];
        for (uint j = 0; j < nsg; ++j) t += s_sum[j];
        logits_out[b * p.num_labels + c] = t;
    }
}

// HEAD_MODERNBERT_RERANK: LN(act(dense_out + opt dense_b), norm_w, opt norm_b) dot out_w[c] + out_b[c]
struct MbHeadParams {
    int B, D, num_labels;
    float eps;
};

kernel void te_modernbert_head_proj_f32(
    device const float* dense_out  [[buffer(0)]], // [B, D] fp32
    device const float* dense_b    [[buffer(1)]], // [D] fp32 (if TE_HAS_BIAS)
    device const float* norm_w     [[buffer(2)]], // [D] fp32
    device const float* norm_b     [[buffer(3)]], // [D] fp32 (if TE_HAS_NORM_BIAS)
    device const float* out_w      [[buffer(4)]], // [num_labels, D] fp32
    device const float* out_b      [[buffer(5)]], // [num_labels] fp32
    device float* logits_out       [[buffer(6)]], // [B, num_labels] fp32
    constant MbHeadParams& p       [[buffer(7)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(b_u);
    if (b >= p.B) return;

    device const float* xr = dense_out + (size_t)b * p.D;
    const float shift = te_act(xr[0] + (TE_HAS_BIAS ? dense_b[0] : 0.0f));
    float loc[16];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        if (TE_HAS_BIAS) v += dense_b[i];
        v = te_act(v);
        if (cnt < 16) loc[cnt] = v;
        cnt++;
        const float centered = v - shift;
        sum  += centered;
        sum2 += centered * centered;
    }

    threadgroup float s_sum[32];
    threadgroup float s_sum2[32];
    threadgroup float s_mean;
    threadgroup float s_inv;

    sum  = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) {
        s_sum[sg] = sum;
        s_sum2[sg] = sum2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) {
            ts  += s_sum[j];
            ts2 += s_sum2[j];
        }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean, inv = s_inv;
    for (int c = 0; c < p.num_labels; ++c) {
        device const float* wr = out_w + (size_t)c * p.D;
        float acc = 0.0f;
        int idx = 0;
        for (int i = int(tid); i < p.D; i += int(tpg)) {
            float v;
            if (idx < 16) {
                v = loc[idx];
            } else {
                v = xr[i];
                if (TE_HAS_BIAS) v += dense_b[i];
                v = te_act(v);
            }
            idx++;
            float n = fma(v - shift, inv, -mean * inv) * norm_w[i];
            if (TE_HAS_NORM_BIAS) n += norm_b[i];
            acc += n * wr[i];
        }
        acc = simd_sum(acc);
        if ((tid & 31) == 0) s_sum[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint nsg = tpg >> 5;
            float t = out_b[c];
            for (uint j = 0; j < nsg; ++j) t += s_sum[j];
            logits_out[b * p.num_labels + c] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

constant int TE_HEAD_INPUT_ACT [[function_constant(38)]]; // 0=linear, 1=configured activation

kernel void te_classification_projection(
    device const float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* out_bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant PoolParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const int label = int(group.x), row = int(group.y);
    float sum = 0.0f;
    for (int d = int(lane); d < p.D; d += 32) {
        float v = x[size_t(row) * p.D + d];
        if (TE_HEAD_INPUT_ACT == 1) v = te_act(v + bias[d]);
        sum += v * w[size_t(label) * p.D + d];
    }
    sum = simd_sum(sum);
    if (!lane) out[size_t(row) * p.num_labels + label] = sum + out_bias[label];
}

// Four packed queries share a K/V tile; each SIMD group owns its running softmax.
// The relative terms follow the GLiNER q-k convention.
kernel void te_attention_online(
    device const half* qkv [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const int* cu [[buffer(2)]],
    device const half* relative [[buffer(3)]],
    device const int* rel_lut [[buffer(4)]],
    device half* out [[buffer(5)]],
    constant AttnParams& p [[buffer(6)]],
    constant int& rel_center [[buffer(7)]],
    device const uint* q_tiles [[buffer(8)]],
    device const int* positions [[buffer(9)]],
    device const int* k_lens [[buffer(10)]],
    threadgroup half* shared [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    constexpr int KeyTile = 8;
    const uint tile = q_tiles[group.x];
    const int b = int(tile >> 16), h = int(group.y);
    const int start = cu[b], end = cu[b + 1], k_end = start + k_lens[b], D = p.Dh;
    const int qstart = start + 4 * int(tile & 0xffffu);
    const int qrow = qstart + int(simd);
    const int qd = p.H * D, kd = p.H_kv * D;
    const int stride = qd + 2 * kd;
    const int qh = h * D, kh = qd + (h / (p.H / p.H_kv)) * D;
    const int vh = kh + kd, half_window = p.half_window;
    const int first = half_window ? max(start, qstart - half_window) : start;
    const int last = half_window ? min(k_end, qstart + 4 + half_window) : k_end;

    threadgroup half* sk = shared;
    threadgroup half* sv = shared + KeyTile * D;
    float q[16], acc[16] = {};
    for (int d = int(lane), j = 0; d < D; d += 32, ++j)
        q[j] = float(qkv[size_t(min(qrow, end - 1)) * stride + qh + d]) +
            (TE_HAS_QKV_BIAS ? bias[qh + d] : 0.0f);

    float m = -INFINITY, l = 0.0f;
    for (int kstart = first; kstart < last; kstart += KeyTile) {
        const int nk = min(KeyTile, last - kstart);
        for (int i = int(tid); i < nk * D; i += 128) {
            const size_t base = size_t(kstart + i / D) * stride + i % D;
            sk[i] = qkv[base + kh];
            sv[i] = qkv[base + vh];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qrow < end) for (int j = 0; j < nk; ++j) {
            const int krow = kstart + j;
            const int distance = positions[qrow] - positions[krow];
            if (half_window && abs(distance) > half_window) continue;
            const size_t rbase = rel_center >= 0 ? size_t(rel_lut[rel_center + distance]) * 2 * qd + qh : 0;
            float dot = 0.0f;
            for (int d = int(lane), i = 0; d < D; d += 32, ++i) {
                const float k = float(sk[j * D + d]) + (TE_HAS_QKV_BIAS ? bias[kh + d] : 0.0f);
                dot += q[i] * k;
                if (rel_center >= 0) dot += q[i] * float(relative[rbase + qd + d]) + k * float(relative[rbase + d]);
            }
            float score = simd_sum(dot) * p.scale;
            if (p.softcap > 0) score = p.softcap * te_tanh_safe(score / p.softcap);
            const float next = max(m, score);
            const float prev = m == -INFINITY ? 0.0f : exp(m - next);
            const float weight = exp(score - next);
            for (int d = int(lane), i = 0; d < D; d += 32, ++i) {
                const float v = float(sv[j * D + d]) + (TE_HAS_QKV_BIAS ? bias[vh + d] : 0.0f);
                acc[i] = fma(prev, acc[i], weight * v);
            }
            l = fma(prev, l, weight);
            m = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (qrow < end) for (int d = int(lane), i = 0; d < D; d += 32, ++i)
        out[size_t(qrow) * qd + qh + d] = half(acc[i] / l);
}

// Add emb_proj bias in-place to b_res (FP32) and mirror to b_xnorm (FP16) for ELECTRA / ALBERT
kernel void te_emb_proj_bias_f32_to_f16(
    device float* res [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* xnorm [[buffer(2)]],
    constant int2& md [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= md.y || m >= md.x) return;
    size_t idx = size_t(m) * md.y + d;
    float v = res[idx] + bias[d];
    res[idx] = v;
    xnorm[idx] = half(v);
}
