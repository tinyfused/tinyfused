// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA LLM-Codec TTS Kernels (tf_llm_tts_cuda.cuh)
// Covers Package 3: Bark (Semantic/Coarse/Fine), Qwen2-TTS (OuteTTS/Spark-TTS), Qwen3-TTS, multi-codebook codec LLMs.
// Reuses shared tf_causal_lm_core.cuh (RMS/LN, QK-norm, RoPE, GQA KV-cache, SwiGLU/GELU, clm_sample_f32).

// The engine compiles this file once for all but the persistent kernels, and once more for those of the model it loads: with
// TTS_BARK_ONLY or TTS_QWEN_ONLY.
#include "tf_cuda_common.cuh"
#if !defined(TTS_BARK_ONLY) && !defined(TTS_QWEN_ONLY)
#include "tf_causal_lm_core.cuh"

// Cast int64 caller ids directly to int32 engine buffer on GPU (N4 grid-stride safe)
extern "C" __global__ void tts_copy_i64_to_i32(
    const long long* __restrict__ src,
    int* __restrict__ dst,
    int n)
{
    int i0 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);
    for (int i = i0; i < n; i += stride) {
        dst[i] = (int)src[i];
    }
}

// Zero-SMEM persistent 4-warp/block exact FP32-QKV bias + QK-norm + RoPE + FP16 scatter for Dh==64.
// Capped grid amortizes logf/expf across multiple tokens/heads per warp with 0 bytes SMEM.
extern "C" __global__ void __launch_bounds__(128) tts_qkv_f32_rope64_scatter_f16(
    const float* __restrict__ QKV_f32,
    __half* __restrict__ QKV_f16,
    const float* __restrict__ qkv_b,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ pos_ids,
    const int* __restrict__ pos_bias_b,
    const int* __restrict__ d_step,
    ClmQkvRopeParams p)
{
    int total_slots = p.H + 2 * p.H_kv;
    int total_work = p.B * p.S * total_slots;
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int qkv_dim = total_slots * 64;
    int idx_stride = (int)gridDim.x * 4;
    float freq64 = p.has_rope ? expf(-logf(p.rope_theta) * ((float)lane * (2.0f / 64.0f))) : 0.0f;

    for (int idx = (int)blockIdx.x * 4 + warp; idx < total_work; idx += idx_stride) {
        int bs = idx / total_slots;
        int head_slot = idx - bs * total_slots;
        int b = bs / p.S;
        int s = bs - b * p.S;
        int kv_pos = (d_step ? *d_step : p.step_offset) + s;
        const float* sptr = QKV_f32 + (size_t)bs * qkv_dim + head_slot * 64;
        const float* bp = (p.has_bias && qkv_b) ? (qkv_b + head_slot * 64) : nullptr;
        float x0 = sptr[lane] + (bp ? bp[lane] : 0.0f);
        float x1 = sptr[lane + 32] + (bp ? bp[lane + 32] : 0.0f);

        bool is_q = (head_slot < p.H);
        bool is_k = (!is_q && head_slot < p.H + p.H_kv);

        if (!is_q && !is_k) {
            int hv = head_slot - p.H - p.H_kv;
            __half* dst = v_cache + (((size_t)b * p.H_kv + hv) * p.max_steps + kv_pos) * 64;
            dst[lane] = __float2half(x0);
            dst[lane + 32] = __float2half(x1);
            continue;
        }
        if (p.has_qk_norm) {
            const float* nw = is_q ? q_nw : k_nw;
            float sq = tf_warp_sum(x0 * x0 + x1 * x1);
            float inv = rsqrtf(sq * (1.0f / 64.0f) + p.eps);
            x0 = x0 * inv * nw[lane];
            x1 = x1 * inv * nw[lane + 32];
        }
        if (p.has_rope) {
            int rope_pos = pos_ids ? pos_ids[bs] : (pos_bias_b ? (kv_pos - pos_bias_b[b]) : kv_pos);
            if (rope_pos < 0) rope_pos = 0;
            float c, sn;
            sincosf((float)rope_pos * freq64, &sn, &c);
            float r0 = fmaf(x0, c, -x1 * sn);
            float r1 = fmaf(x1, c,  x0 * sn);
            x0 = r0;
            x1 = r1;
        }
        if (is_q) {
            __half* dptr = QKV_f16 + (size_t)bs * qkv_dim + head_slot * 64;
            dptr[lane] = __float2half(x0);
            dptr[lane + 32] = __float2half(x1);
        } else {
            int hk = head_slot - p.H;
            __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + kv_pos) * 64;
            dst[lane] = __float2half(x0);
            dst[lane + 32] = __float2half(x1);
        }
    }
}

// Fast 4-warp/block exact FP32-QKV bias + optional QK-norm + exact FP32 RoPE + FP16 scatter.
// Register-resident zero-SMEM path for Dh==64, rotary_dim==64; general fallback for other Dh.
extern "C" __global__ void __launch_bounds__(128) tts_qkv_f32_rope_scatter_fast_f16(
    const float* __restrict__ QKV_f32,
    __half* __restrict__ QKV_f16,
    const float* __restrict__ qkv_b,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ pos_ids,
    const int* __restrict__ pos_bias_b,
    const int* __restrict__ d_step,
    ClmQkvRopeParams p)
{
    int total_slots = p.H + 2 * p.H_kv;
    int total_work = p.B * p.S * total_slots;
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int qkv_dim = total_slots * p.Dh;
    int idx_stride = (int)gridDim.x * 4;
    float neg_log_theta = p.has_rope ? -logf(p.rope_theta) : 0.0f;
    float inv_rot = (p.has_rope && p.rotary_dim > 0) ? (2.0f / (float)p.rotary_dim) : 0.0f;
    float freq64 = (p.has_rope && p.Dh == 64 && p.rotary_dim == 64)
        ? expf(neg_log_theta * ((float)lane * inv_rot))
        : 0.0f;

    __shared__ float sbuf[4][256];

    for (int idx = (int)blockIdx.x * 4 + warp; idx < total_work; idx += idx_stride) {
        int bs = idx / total_slots;
        int head_slot = idx - bs * total_slots;
        int b = bs / p.S;
        int s = bs - b * p.S;
        int kv_pos = (d_step ? *d_step : p.step_offset) + s;
        const float* sptr = QKV_f32 + (size_t)bs * qkv_dim + head_slot * p.Dh;
        __half* dptr = QKV_f16 + (size_t)bs * qkv_dim + head_slot * p.Dh;
        const float* bp = (p.has_bias && qkv_b) ? (qkv_b + head_slot * p.Dh) : nullptr;

        bool is_q = (head_slot < p.H);
        bool is_k = (!is_q && head_slot < p.H + p.H_kv);

        if (!is_q && !is_k) {
            int hv = head_slot - p.H - p.H_kv;
            __half* dst = v_cache + (((size_t)b * p.H_kv + hv) * p.max_steps + kv_pos) * p.Dh;
            if (p.Dh == 64) {
                float v0 = sptr[lane] + (bp ? bp[lane] : 0.0f);
                float v1 = sptr[lane + 32] + (bp ? bp[lane + 32] : 0.0f);
                dst[lane] = __float2half(v0);
                dst[lane + 32] = __float2half(v1);
            } else {
                for (int d = lane; d < p.Dh; d += 32) {
                    dst[d] = __float2half(sptr[d] + (bp ? bp[d] : 0.0f));
                }
            }
            continue;
        }

        int rope_pos = pos_ids ? pos_ids[bs] : (pos_bias_b ? (kv_pos - pos_bias_b[b]) : kv_pos);
        if (rope_pos < 0) rope_pos = 0;

        if (p.Dh == 64 && (!p.has_rope || p.rotary_dim == 64)) {
            float x0 = sptr[lane] + (bp ? bp[lane] : 0.0f);
            float x1 = sptr[lane + 32] + (bp ? bp[lane + 32] : 0.0f);
            if (p.has_qk_norm) {
                const float* nw = is_q ? q_nw : k_nw;
                float sq = tf_warp_sum(x0 * x0 + x1 * x1);
                float inv = rsqrtf(sq * (1.0f / 64.0f) + p.eps);
                x0 = x0 * inv * nw[lane];
                x1 = x1 * inv * nw[lane + 32];
            }
            if (p.has_rope) {
                float c, sn;
                sincosf((float)rope_pos * freq64, &sn, &c);
                float r0 = fmaf(x0, c, -x1 * sn);
                float r1 = fmaf(x1, c,  x0 * sn);
                x0 = r0;
                x1 = r1;
            }
            if (is_q) {
                dptr[lane] = __float2half(x0);
                dptr[lane + 32] = __float2half(x1);
            } else {
                int hk = head_slot - p.H;
                __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + kv_pos) * 64;
                dst[lane] = __float2half(x0);
                dst[lane + 32] = __float2half(x1);
            }
            continue;
        }

        float* buf = sbuf[warp];
        for (int d = lane; d < p.Dh; d += 32) buf[d] = sptr[d] + (bp ? bp[d] : 0.0f);
        __syncwarp();
        if (p.has_qk_norm) {
            const float* nw = is_q ? q_nw : k_nw;
            float sq = 0.0f;
            for (int d = lane; d < p.Dh; d += 32) sq += buf[d] * buf[d];
            sq = tf_warp_sum(sq);
            float inv = rsqrtf(sq / (float)p.Dh + p.eps);
            for (int d = lane; d < p.Dh; d += 32) buf[d] = buf[d] * inv * nw[d];
            __syncwarp();
        }
        if (p.has_rope) {
            int half_r = p.rotary_dim >> 1;
            float pos_f = (float)rope_pos;
            for (int d = lane; d < half_r; d += 32) {
                float freq = expf(neg_log_theta * ((float)d * inv_rot));
                float c, sn;
                sincosf(pos_f * freq, &sn, &c);
                float x0 = buf[d], x1 = buf[d + half_r];
                buf[d] = fmaf(x0, c, -x1 * sn);
                buf[d + half_r] = fmaf(x1, c, x0 * sn);
            }
            __syncwarp();
        }
        if (is_q) {
            for (int d = lane; d < p.Dh; d += 32) dptr[d] = __float2half(buf[d]);
        } else {
            int hk = head_slot - p.H;
            __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + kv_pos) * p.Dh;
            for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
        }
    }
}

// Prefill / decode token embedding + optional learned positional embedding:
// ids [B, S] -> out [B*S, D] FP32 (N4 grid-stride safe!)
extern "C" __global__ void tts_text_embed_f32(
    const int* __restrict__ ids,
    const __half* __restrict__ tbl,
    float* __restrict__ out,
    int M, int D, int V)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    for (int m = m_start; m < M; m += m_stride) {
        int t = ids[m];
        if (t < 0) t = 0;
        if (t >= V) t = V - 1;
        out[(size_t)m * D + d] = __half2float(tbl[(size_t)t * D + d]);
    }
}

// Token embedding + optional learned pos_emb (supports explicit pos_ids OR step_offset / d_step - pos_bias_b)
extern "C" __global__ void tts_text_embed_pos_f32(
    const int* __restrict__ ids,
    const __half* __restrict__ tbl,
    const __half* __restrict__ pos_tbl,
    const int* __restrict__ pos_ids,
    const int* __restrict__ pos_bias_b,
    const int* __restrict__ d_step,
    float* __restrict__ out,
    int B, int S, int D, int V, int max_pos, int step_offset)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int M = B * S;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    int off = d_step ? *d_step : step_offset;
    for (int m = m_start; m < M; m += m_stride) {
        int t = ids[m];
        if (t < 0) t = 0;
        if (t >= V) t = V - 1;
        float v = __half2float(tbl[(size_t)t * D + d]);
        if (pos_tbl && max_pos > 0) {
            int b = m / S;
            int s = m - b * S;
            int p = pos_ids ? pos_ids[m] : (off + s - (pos_bias_b ? pos_bias_b[b] : 0));
            if (p < 0) p = 0;
            if (p >= max_pos) p = max_pos - 1;
            v += __half2float(pos_tbl[(size_t)p * D + d]);
        }
        out[(size_t)m * D + d] = v;
    }
}

// Precomputed input_embeds (FP16 or FP32) + optional learned pos_emb -> out [B*S, D] FP32
extern "C" __global__ void tts_embeds_pos_f32(
    const void* __restrict__ in_embeds,
    const __half* __restrict__ pos_tbl,
    const int* __restrict__ pos_ids,
    float* __restrict__ out,
    int B, int S, int D, int max_pos, int step_offset, int is_f16)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int M = B * S;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    const __half* h_in = static_cast<const __half*>(in_embeds);
    const float* f_in = static_cast<const float*>(in_embeds);
    for (int m = m_start; m < M; m += m_stride) {
        size_t idx = (size_t)m * D + d;
        float v = is_f16 ? __half2float(h_in[idx]) : f_in[idx];
        if (pos_tbl && max_pos > 0) {
            int p = pos_ids ? pos_ids[m] : (step_offset + (m % S));
            if (p < 0) p = 0;
            if (p >= max_pos) p = max_pos - 1;
            v += __half2float(pos_tbl[(size_t)p * D + d]);
        }
        out[idx] = v;
    }
}

// BarkFineModel summed codebook embeddings [B, S, K] over k=0..active_k-1 + learned pos_emb -> [B*S, D] FP32
extern "C" __global__ void tts_fine_embed_sum_pos_f32(
    const int* __restrict__ codes,
    const __half* __restrict__ tbl,
    const __half* __restrict__ pos_tbl,
    const int* __restrict__ pos_ids,
    float* __restrict__ out,
    int B, int S, int K_total, int K_sum, int V_c, int D, int max_pos)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int M = B * S;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    for (int m = m_start; m < M; m += m_stride) {
        const int* crow = codes + (size_t)m * K_total;
        float sum = 0.0f;
        for (int k = 0; k < K_sum; ++k) {
            int c = crow[k];
            if (c < 0) c = 0;
            if (c >= V_c) c = V_c - 1;
            sum += __half2float(tbl[((size_t)k * V_c + c) * D + d]);
        }
        if (pos_tbl && max_pos > 0) {
            int p = pos_ids ? pos_ids[m] : (m % S);
            if (p < 0) p = 0;
            if (p >= max_pos) p = max_pos - 1;
            sum += __half2float(pos_tbl[(size_t)p * D + d]);
        }
        out[(size_t)m * D + d] = sum;
    }
}

// Multi-codebook summed acoustic embedding for decode step:
// codes [B, K] int32, tbl [K, V_c, D] FP16 -> out [B, D] FP32 (N4 grid-stride safe)
extern "C" __global__ void tts_codebook_embed_sum_f32(
    const int* __restrict__ codes,
    const __half* __restrict__ tbl,
    float* __restrict__ out,
    int B, int K, int V_c, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    for (int b = (int)blockIdx.y; b < B; b += (int)gridDim.y) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int c = codes[b * K + k];
            if (c < 0) c = 0;
            if (c >= V_c) c = V_c - 1;
            sum += __half2float(tbl[((size_t)k * V_c + c) * D + d]);
        }
        out[(size_t)b * D + d] = sum;
    }
}

// Extract last token hidden state [B, S, D] FP16 -> [B, D] FP16
extern "C" __global__ void tts_take_last_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int B, int S, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    for (int b = (int)blockIdx.y; b < B; b += (int)gridDim.y) {
        dst[(size_t)b * D + d] = src[((size_t)b * S + (S - 1)) * D + d];
    }
}

// QKV bias + optional QK-norm + optional RoPE with explicit per-token pos_ids + KV scatter!
// Supports left-padded batches (pos_ids[bs]) AND CUDA-Graph decode (d_step + pos_offset_b[b]).
extern "C" __global__ void tts_qkv_rope_pos_scatter_f16(
    __half* __restrict__ QKV,
    const float* __restrict__ qkv_b,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ pos_ids,     // optional [B*S] for prefill
    const int* __restrict__ pos_bias_b,  // optional [B] for decode (rope_pos = kv_pos - pos_bias_b[b])
    const int* __restrict__ d_step,      // optional [2] for decode
    ClmQkvRopeParams p)
{
    int bs = (int)blockIdx.x;
    int head_slot = (int)blockIdx.y;
    int total_slots = p.H + 2 * p.H_kv;
    if (bs >= p.B * p.S || head_slot >= total_slots) return;

    int b = bs / p.S;
    int s = bs - b * p.S;
    int kv_pos = (d_step ? *d_step : p.step_offset) + s;
    int rope_pos = pos_ids ? pos_ids[bs] : (pos_bias_b ? (kv_pos - pos_bias_b[b]) : kv_pos);
    if (rope_pos < 0) rope_pos = 0;

    int lane = (int)threadIdx.x;
    int qkv_dim = total_slots * p.Dh;
    __half* ptr = QKV + (size_t)bs * qkv_dim + head_slot * p.Dh;
    const float* bp = (p.has_bias && qkv_b) ? (qkv_b + head_slot * p.Dh) : nullptr;

    __shared__ float buf[256];
    for (int d = lane; d < p.Dh; d += 32) {
        float v = __half2float(ptr[d]);
        if (bp) v += bp[d];
        buf[d] = v;
    }
    __syncwarp();

    bool is_q = (head_slot < p.H);
    bool is_k = (head_slot >= p.H && head_slot < p.H + p.H_kv);
    bool is_v = (head_slot >= p.H + p.H_kv);

    if (p.has_qk_norm && (is_q || is_k)) {
        const float* nw = is_q ? q_nw : k_nw;
        float sq = 0.0f;
        for (int d = lane; d < p.Dh; d += 32) sq += buf[d] * buf[d];
        sq = tf_warp_sum(sq);
        float inv = rsqrtf(sq / (float)p.Dh + p.eps);
        for (int d = lane; d < p.Dh; d += 32) buf[d] = buf[d] * inv * nw[d];
        __syncwarp();
    }

    if (p.has_rope && (is_q || is_k)) {
        int half_r = p.rotary_dim >> 1;
        float neg_log_theta = -logf(p.rope_theta);
        float inv_rot = 2.0f / (float)p.rotary_dim;
        float pos_f = (float)rope_pos;
        for (int d = lane; d < half_r; d += 32) {
            float freq = expf(neg_log_theta * ((float)d * inv_rot));
            float ang = pos_f * freq;
            float c, sn;
            sincosf(ang, &sn, &c);
            float x0 = buf[d], x1 = buf[d + half_r];
            buf[d]          = fmaf(x0, c, -x1 * sn);
            buf[d + half_r] = fmaf(x1, c,  x0 * sn);
        }
        __syncwarp();
    }

    if (is_q) {
        for (int d = lane; d < p.Dh; d += 32) ptr[d] = __float2half(buf[d]);
    } else if (is_k) {
        int hk = head_slot - p.H;
        __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + kv_pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    } else if (is_v) {
        int hv = head_slot - p.H - p.H_kv;
        __half* dst = v_cache + (((size_t)b * p.H_kv + hv) * p.max_steps + kv_pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    }
}

// FP32-QKV bias + optional QK-norm + exact FP32 RoPE + FP16 scatter (eliminates Qwen2 huge-QKV-bias FP16 drift!)
extern "C" __global__ void tts_qkv_f32_rope_pos_scatter_f16(
    const float* __restrict__ QKV_f32,
    __half* __restrict__ QKV_f16,
    const float* __restrict__ qkv_b,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ pos_ids,
    const int* __restrict__ pos_bias_b,
    const int* __restrict__ d_step,
    ClmQkvRopeParams p)
{
    int bs = (int)blockIdx.x;
    int head_slot = (int)blockIdx.y;
    int total_slots = p.H + 2 * p.H_kv;
    if (bs >= p.B * p.S || head_slot >= total_slots) return;

    int b = bs / p.S;
    int s = bs - b * p.S;
    int kv_pos = (d_step ? *d_step : p.step_offset) + s;
    int rope_pos = pos_ids ? pos_ids[bs] : (pos_bias_b ? (kv_pos - pos_bias_b[b]) : kv_pos);
    if (rope_pos < 0) rope_pos = 0;

    int lane = (int)threadIdx.x;
    int qkv_dim = total_slots * p.Dh;
    const float* sptr = QKV_f32 + (size_t)bs * qkv_dim + head_slot * p.Dh;
    __half* dptr = QKV_f16 + (size_t)bs * qkv_dim + head_slot * p.Dh;
    const float* bp = (p.has_bias && qkv_b) ? (qkv_b + head_slot * p.Dh) : nullptr;

    __shared__ float buf[256];
    for (int d = lane; d < p.Dh; d += 32) {
        float v = sptr[d];
        if (bp) v += bp[d];
        buf[d] = v;
    }
    __syncwarp();

    bool is_q = (head_slot < p.H);
    bool is_k = (head_slot >= p.H && head_slot < p.H + p.H_kv);
    bool is_v = (head_slot >= p.H + p.H_kv);

    if (p.has_qk_norm && (is_q || is_k)) {
        const float* nw = is_q ? q_nw : k_nw;
        float sq = 0.0f;
        for (int d = lane; d < p.Dh; d += 32) sq += buf[d] * buf[d];
        sq = tf_warp_sum(sq);
        float inv = rsqrtf(sq / (float)p.Dh + p.eps);
        for (int d = lane; d < p.Dh; d += 32) buf[d] = buf[d] * inv * nw[d];
        __syncwarp();
    }

    if (p.has_rope && (is_q || is_k)) {
        int half_r = p.rotary_dim >> 1;
        float neg_log_theta = -logf(p.rope_theta);
        float inv_rot = 2.0f / (float)p.rotary_dim;
        float pos_f = (float)rope_pos;
        for (int d = lane; d < half_r; d += 32) {
            float freq = expf(neg_log_theta * ((float)d * inv_rot));
            float ang = pos_f * freq;
            float c, sn;
            sincosf(ang, &sn, &c);
            float x0 = buf[d], x1 = buf[d + half_r];
            buf[d]          = fmaf(x0, c, -x1 * sn);
            buf[d + half_r] = fmaf(x1, c,  x0 * sn);
        }
        __syncwarp();
    }

    if (is_q) {
        for (int d = lane; d < p.Dh; d += 32) dptr[d] = __float2half(buf[d]);
    } else if (is_k) {
        int hk = head_slot - p.H;
        __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + kv_pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    } else if (is_v) {
        int hv = head_slot - p.H - p.H_kv;
        __half* dst = v_cache + (((size_t)b * p.H_kv + hv) * p.max_steps + kv_pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    }
}

// 4-Warp Split-KV GQA Attention with optional key padding mask (W4) + causal/non-causal + d_step!
// Grid: (S_q, H, B), Block: (128, 1, 1)
extern "C" __global__ void tts_gqa_attn_mask_f16(
    const __half* __restrict__ QKV,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ k_mask,   // optional [B, mask_len] (0=pad, 1=valid); k >= mask_len -> valid
    int mask_len,
    __half* __restrict__ Out,
    const int* __restrict__ d_step,
    ClmAttnParams p)
{
    int q_idx = (int)blockIdx.x;
    int h     = (int)blockIdx.y;
    int b     = (int)blockIdx.z;
    if (q_idx >= p.S_q || h >= p.H || b >= p.B) return;

    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int step_off = d_step ? *d_step : p.step_offset;
    int S_k      = d_step ? (step_off + p.S_q) : p.S_k;
    int abs_q    = step_off + q_idx;
    int k_end    = p.is_causal ? min(S_k, abs_q + 1) : S_k;
    int k_start  = (p.window > 0 && abs_q >= p.window) ? (abs_q - p.window + 1) : 0;

    int q_stride = (p.H + 2 * p.H_kv) * p.Dh;
    int hk = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
    const __half* qr = QKV + ((size_t)b * p.S_q + q_idx) * q_stride + h * p.Dh;
    const __half* kh = k_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * p.Dh;
    const __half* vh = v_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * p.Dh;
    const int* km    = k_mask ? (k_mask + (size_t)b * mask_len) : nullptr;
    __half* dst      = Out + ((size_t)b * p.S_q + q_idx) * (p.H * p.Dh) + h * p.Dh;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_log2 = (p.softcap > 0.0f) ? p.scale : (p.scale * LOG2E);

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4 * 256];

    if (p.Dh == 64) {
        uint32_t qu = *reinterpret_cast<const uint32_t*>(qr + lane * 2);
        float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&qu));
        float q0 = qf.x * sc_log2, q1 = qf.y * sc_log2;
        float a0 = 0.0f, a1 = 0.0f;
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = k_start + warp; k < k_end; k += 4) {
            if (km && k < mask_len && km[k] == 0) continue;
            uint32_t ku = tf_ld_cs_u32(kh + (size_t)k * 64 + lane * 2);
            float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&ku));
            float dp = tf_warp_sum(fmaf(q0, kf.x, q1 * kf.y));
            if (p.softcap > 0.0f) dp = p.softcap * tf_tanhf(dp / p.softcap) * LOG2E;
            float m_new = fmaxf(m_i, dp);
            float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
            float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
            l_i = l_i * alpha + w;
            m_i = m_new;
            uint32_t vu = tf_ld_cs_u32(vh + (size_t)k * 64 + lane * 2);
            float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vu));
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
            float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            *reinterpret_cast<uint32_t*>(dst + lane * 2) = tf_pack_f32x2_to_f16x2(o0 * inv, o1 * inv);
        }
        return;
    }

    // Generic Dh (including Dh == 128)
    float q_reg[8];
    float a_reg[8];
    int n_el = (p.Dh + 31) / 32;
    for (int e = 0; e < n_el; ++e) {
        int d = lane + e * 32;
        q_reg[e] = (d < p.Dh) ? (__half2float(qr[d]) * sc_log2) : 0.0f;
        a_reg[e] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = k_start + warp; k < k_end; k += 4) {
        if (km && k < mask_len && km[k] == 0) continue;
        const __half* kr = kh + (size_t)k * p.Dh;
        const __half* vr = vh + (size_t)k * p.Dh;
        float dp = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = lane + e * 32;
            if (d < p.Dh) dp = fmaf(q_reg[e], __half2float(kr[d]), dp);
        }
        dp = tf_warp_sum(dp);
        if (p.softcap > 0.0f) dp = p.softcap * tf_tanhf(dp / p.softcap) * LOG2E;
        float m_new = fmaxf(m_i, dp);
        float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
        float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int e = 0; e < n_el; ++e) {
            int d = lane + e * 32;
            if (d < p.Dh) a_reg[e] = fmaf(w, __half2float(vr[d]), a_reg[e] * alpha);
        }
    }
    if (lane == 0) { sm_m[warp] = m_i; sm_l[warp] = l_i; }
    for (int e = 0; e < n_el; ++e) {
        int d = lane + e * 32;
        if (d < p.Dh) sm_o[warp * p.Dh + d] = a_reg[e];
    }
    __syncthreads();
    if (warp == 0) {
        float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        for (int e = 0; e < n_el; ++e) {
            int d = lane + e * 32;
            if (d >= p.Dh) continue;
            float l_all = 0.0f, acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (sm_l[w] > 0.0f) {
                    float f = tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f));
                    l_all += sm_l[w] * f;
                    acc = fmaf(sm_o[w * p.Dh + d], f, acc);
                }
            }
            float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            dst[d] = __float2half(acc * inv);
        }
    }
}

#if TF_HAS_MMA_SM75
// Tensor Core MMA FlashAttention-2 supporting BOTH non-causal (BarkFineModel), masked (W4), AND direct-QKV (skip scatter)!
template <int DH, bool HAS_MASK, bool DIRECT_QKV = false, int BQ = 64>
__device__ __forceinline__ void tts_fa2_gqa_mma_impl(
    const __half* __restrict__ QKV,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ k_mask,
    int mask_len,
    __half* __restrict__ Out,
    ClmAttnParams p)
{
    constexpr int K_STRIDE = DH + 8;
    constexpr int NJ = DH / 8;
    constexpr int NK = DH / 16;
    constexpr int NTPB = (BQ / 16) * 32;

    int q_tile = (int)blockIdx.x;
    int h      = (int)blockIdx.y;
    int b      = (int)blockIdx.z;
    if (h >= p.H || b >= p.B) return;

    int tid   = (int)threadIdx.x;
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int g_id  = lane >> 2;
    int t_grp = lane & 3;

    int q_base_row = q_tile * BQ + warp * 16;
    int gq0 = q_base_row + g_id;
    int gq1 = q_base_row + g_id + 8;
    int aq0 = p.step_offset + gq0;
    int aq1 = p.step_offset + gq1;

    int q_stride = (p.H + 2 * p.H_kv) * DH;
    int o_stride = p.H * DH;
    int kv_row_stride = DIRECT_QKV ? q_stride : DH;
    int hk = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
    const __half* q_base = QKV + (size_t)b * p.S_q * q_stride + h * DH;
    const __half* k_base = DIRECT_QKV
        ? (QKV + (size_t)b * p.S_q * q_stride + (p.H + hk) * DH)
        : (k_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * DH);
    const __half* v_base = DIRECT_QKV
        ? (QKV + (size_t)b * p.S_q * q_stride + (p.H + p.H_kv + hk) * DH)
        : (v_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * DH);
    const int* km        = (HAS_MASK && k_mask) ? (k_mask + (size_t)b * mask_len) : nullptr;
    __half* o_base       = Out + (size_t)b * p.S_q * o_stride + h * DH;

    __shared__ __half sQ[BQ * K_STRIDE];
    __shared__ __half sK[32 * K_STRIDE];
    __shared__ __half sV[32 * K_STRIDE];

    constexpr int VECS = DH / 8;
    for (int i = tid; i < BQ * VECS; i += NTPB) {
        int r = i / VECS, c8 = (i - r * VECS) * 8;
        int gr = q_tile * BQ + r;
        uint4 v = (gr < p.S_q) ? *reinterpret_cast<const uint4*>(q_base + (size_t)gr * q_stride + c8)
                               : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sQ + r * K_STRIDE + c8) = v;
    }
    __syncthreads();

    uint32_t q_reg[NK][4];
    int q_ld_row = warp * 16 + (lane & 15);
    int q_ld_col = (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < NK; ++kk) {
        tf_ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                       sQ + q_ld_row * K_STRIDE + kk * 16 + q_ld_col);
    }

    float o_acc[NJ][4];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc = p.scale * LOG2E;
    int k_max_tile = p.is_causal ? min(p.S_k, p.step_offset + q_tile * BQ + BQ) : p.S_k;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    for (int k0 = 0; k0 < k_max_tile; k0 += 32) {
        uint32_t tile_mask = 0xffffffffu;
        if (HAS_MASK && km) {
            int k_lane = k0 + lane;
            int valid = (k_lane < p.S_k) && (k_lane >= mask_len || km[k_lane] != 0);
            tile_mask = __ballot_sync(0xffffffffu, valid);
            if (tile_mask == 0u) continue;
        }
        for (int i = tid; i < 32 * VECS; i += NTPB) {
            int r = i / VECS, c8 = (i - r * VECS) * 8;
            int gk = k0 + r;
            bool ok = (gk < p.S_k) && (!HAS_MASK || !km || gk >= mask_len || km[gk] != 0);
            uint4 kv = ok ? *reinterpret_cast<const uint4*>(k_base + (size_t)gk * kv_row_stride + c8) : make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = ok ? *reinterpret_cast<const uint4*>(v_base + (size_t)gk * kv_row_stride + c8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sK + r * K_STRIDE + c8) = kv;
            *reinterpret_cast<uint4*>(sV + r * K_STRIDE + c8) = vv;
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < NK; ++kk) {
                uint32_t kb0, kb1;
                tf_ldmatrix_x2(kb0, kb1, sK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    kb0, kb1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int lk0 = nt * 8 + t_grp * 2, lk1 = lk0 + 1;
            int gk0 = k0 + lk0, gk1 = k0 + lk1;
            bool v0 = (gk0 < p.S_k) && (!p.is_causal || gk0 <= aq0) && (!HAS_MASK || ((tile_mask >> lk0) & 1u));
            bool v1 = (gk1 < p.S_k) && (!p.is_causal || gk1 <= aq0) && (!HAS_MASK || ((tile_mask >> lk1) & 1u));
            bool v2 = (gk0 < p.S_k) && (!p.is_causal || gk0 <= aq1) && (!HAS_MASK || ((tile_mask >> lk0) & 1u));
            bool v3 = (gk1 < p.S_k) && (!p.is_causal || gk1 <= aq1) && (!HAS_MASK || ((tile_mask >> lk1) & 1u));
            s_acc[nt][0] = v0 ? (s_acc[nt][0] * sc) : -INFINITY;
            s_acc[nt][1] = v1 ? (s_acc[nt][1] * sc) : -INFINITY;
            s_acc[nt][2] = v2 ? (s_acc[nt][2] * sc) : -INFINITY;
            s_acc[nt][3] = v3 ? (s_acc[nt][3] * sc) : -INFINITY;
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float a0 = (m0 == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m0 - m0_new, -115.0f));
        float a1 = (m1 == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m1 - m1_new, -115.0f));
        m0 = m0_new; m1 = m1_new;
        l0 *= a0; l1 *= a1;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            o_acc[j][0] *= a0; o_acc[j][1] *= a0;
            o_acc[j][2] *= a1; o_acc[j][3] *= a1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s_acc[nt][0] > -INFINITY && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (s_acc[nt][1] > -INFINITY && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (s_acc[nt][2] > -INFINITY && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (s_acc[nt][3] > -INFINITY && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < NJ; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (gq0 < p.S_q) {
        __half* d0 = o_base + (size_t)gq0 * o_stride;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int c = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(d0 + c) = tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv0, o_acc[j][1] * inv0);
        }
    }
    if (gq1 < p.S_q) {
        __half* d1 = o_base + (size_t)gq1 * o_stride;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int c = j * 8 + t_grp * 2;
            *reinterpret_cast<uint32_t*>(d1 + c) = tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv1, o_acc[j][3] * inv1);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd64_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<64, false>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd64_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<64, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd128_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<128, false>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd128_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<128, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_direct_hd64_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<64, false, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_direct_hd64_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<64, true, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(64) tts_fa2_direct_hd64_bq32_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<64, false, true, 32>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(64) tts_fa2_direct_hd64_bq32_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_gqa_mma_impl<64, true, true, 32>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}
#else
// Pre-Turing (sm_52/61/70) exact online-softmax fallback so kernels work on every CUDA arch!
template <int DH, bool HAS_MASK, bool DIRECT_QKV = false, int BQ = 64>
__device__ __forceinline__ void tts_fa2_scalar_fallback_impl(
    const __half* __restrict__ QKV,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ k_mask,
    int mask_len,
    __half* __restrict__ Out,
    ClmAttnParams p)
{
    int q_tile = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (h >= p.H || b >= p.B) return;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    constexpr int NWARPS = BQ / 16;
    int q_stride = (p.H + 2 * p.H_kv) * DH;
    int o_stride = p.H * DH;
    int kv_row_stride = DIRECT_QKV ? q_stride : DH;
    int hk = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
    const __half* k_base = DIRECT_QKV
        ? (QKV + (size_t)b * p.S_q * q_stride + (p.H + hk) * DH)
        : (k_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * DH);
    const __half* v_base = DIRECT_QKV
        ? (QKV + (size_t)b * p.S_q * q_stride + (p.H + p.H_kv + hk) * DH)
        : (v_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * DH);
    const int* km = (HAS_MASK && k_mask) ? (k_mask + (size_t)b * mask_len) : nullptr;
    constexpr int NEL = DH / 32;
    for (int r = warp; r < BQ; r += NWARPS) {
        int q_idx = q_tile * BQ + r;
        if (q_idx >= p.S_q) continue;
        int abs_q = p.step_offset + q_idx;
        int k_end = p.is_causal ? min(p.S_k, abs_q + 1) : p.S_k;
        const __half* qr = QKV + ((size_t)b * p.S_q + q_idx) * q_stride + h * DH;
        __half* dst = Out + ((size_t)b * p.S_q + q_idx) * o_stride + h * DH;
        float qv[NEL], acc[NEL];
        #pragma unroll
        for (int e = 0; e < NEL; ++e) {
            qv[e] = __half2float(qr[lane + e * 32]) * p.scale;
            acc[e] = 0.0f;
        }
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = 0; k < k_end; ++k) {
            if (HAS_MASK && km && k < mask_len && km[k] == 0) continue;
            const __half* kr = k_base + (size_t)k * kv_row_stride;
            const __half* vr = v_base + (size_t)k * kv_row_stride;
            float dp = 0.0f;
            #pragma unroll
            for (int e = 0; e < NEL; ++e) dp = fmaf(qv[e], __half2float(kr[lane + e * 32]), dp);
            dp = tf_warp_sum(dp);
            float m_new = fmaxf(m_i, dp);
            float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            float w = expf(dp - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;
            #pragma unroll
            for (int e = 0; e < NEL; ++e) acc[e] = fmaf(w, __half2float(vr[lane + e * 32]), acc[e] * alpha);
        }
        float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int e = 0; e < NEL; ++e) dst[lane + e * 32] = __float2half(acc[e] * inv);
    }
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd64_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<64, false>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd64_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<64, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd128_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<128, false>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_hd128_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<128, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_direct_hd64_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<64, false, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_fa2_direct_hd64_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<64, true, true>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(64) tts_fa2_direct_hd64_bq32_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<64, false, true, 32>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}

extern "C" __global__ void __launch_bounds__(64) tts_fa2_direct_hd64_bq32_mask_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const int* __restrict__ k_mask, int mask_len,
    __half* __restrict__ Out, ClmAttnParams p) {
    tts_fa2_scalar_fallback_impl<64, true, true, 32>(QKV, k_cache, v_cache, k_mask, mask_len, Out, p);
}
#endif // TF_HAS_MMA_SM75

// Per-codebook argmax/greedy over [B, K, V_pad] -> cur_codes [B, K] and history[step]
extern "C" __global__ void tts_multi_codebook_argmax_f32(
    const float* __restrict__ logits,
    int* __restrict__ cur_codes,
    int* __restrict__ out_hist,
    int B, int K, int V, int V_pad, int step, int max_steps)
{
    int bk = (int)blockIdx.x;
    if (bk >= B * K) return;
    int b = bk / K;
    int k = bk - b * K;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = logits + ((size_t)b * K + k) * V_pad;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < V; i += tpg) {
        if (row[i] > bv) { bv = row[i]; bi = i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float m = sv[0]; int mi = si[0];
        for (int j = 1; j < nw; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        cur_codes[bk] = mi;
        out_hist[((size_t)b * max_steps + step) * K + k] = mi;
    }
}

extern "C" __global__ void tts_set_step_i32(int* __restrict__ d_step, int kv_pos, int hist_step) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_step[0] = kv_pos;
        d_step[1] = hist_step;
    }
}

extern "C" __global__ void tts_inc_step_i32(int* __restrict__ d_step) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_step[0] += 1;
        d_step[1] += 1;
    }
}

// GPU-step-indexed multi-codebook argmax (CUDA-Graph capturable!)
extern "C" __global__ void tts_multi_codebook_argmax_step_f32(
    const float* __restrict__ logits,
    int* __restrict__ cur_codes,
    int* __restrict__ out_hist,
    int B, int K, int V, int V_pad, const int* __restrict__ d_step, int max_steps)
{
    int bk = (int)blockIdx.x;
    if (bk >= B * K) return;
    int b = bk / K;
    int k = bk - b * K;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = logits + ((size_t)b * K + k) * V_pad;
    float bv = -INFINITY;
    int bi = 0;
    for (int i = tid; i < V; i += tpg) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float m = sv[0]; int mi = si[0];
        for (int j = 1; j < nw; ++j) if (sv[j] > m || (sv[j] == m && si[j] < mi)) { m = sv[j]; mi = si[j]; }
        int step = d_step[1];
        cur_codes[bk] = mi;
        out_hist[((size_t)b * max_steps + step) * K + k] = mi;
    }
}

// Scatter sampled multi-codebook codes [B*K] -> out_hist[b, step, k]
extern "C" __global__ void tts_multi_codebook_scatter_hist_i32(
    const int* __restrict__ cur_codes,
    int* __restrict__ out_hist,
    int B, int K, int step, int max_steps)
{
    int bk = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (bk >= B * K) return;
    int b = bk / K;
    int k = bk - b * K;
    out_hist[((size_t)b * max_steps + step) * K + k] = cur_codes[bk];
}

// FP32-input gated/ungated FFN activation -> FP16 output (eliminates FP16 gate/up rounding before SiLU*up!)
extern "C" __global__ void tts_ffn_act_f32_to_f16(
    const float* __restrict__ in_x,
    const float* __restrict__ bias,
    __half* __restrict__ out_x,
    ClmActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    for (int m = m_start; m < p.M; m += m_stride) {
        if (p.is_gated) {
            size_t base = (size_t)m * (2 * p.N);
            float4 g = *reinterpret_cast<const float4*>(in_x + base + c4);
            float4 u = *reinterpret_cast<const float4*>(in_x + base + p.N + c4);
            if (p.has_bias && bias) {
                float4 bg = *reinterpret_cast<const float4*>(bias + c4);
                float4 bu = *reinterpret_cast<const float4*>(bias + p.N + c4);
                g.x += bg.x; g.y += bg.y; g.z += bg.z; g.w += bg.w;
                u.x += bu.x; u.y += bu.y; u.z += bu.z; u.w += bu.w;
            }
            float4 o = make_float4(
                clm_act_fn(g.x, p.act_type) * u.x, clm_act_fn(g.y, p.act_type) * u.y,
                clm_act_fn(g.z, p.act_type) * u.z, clm_act_fn(g.w, p.act_type) * u.w);
            *reinterpret_cast<uint2*>(out_x + (size_t)m * p.N + c4) = tf_pack_float4_u2(o);
        } else {
            float4 v = *reinterpret_cast<const float4*>(in_x + (size_t)m * p.N + c4);
            if (p.has_bias && bias) {
                float4 bv = *reinterpret_cast<const float4*>(bias + c4);
                v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
            }
            float4 o = make_float4(
                clm_act_fn(v.x, p.act_type), clm_act_fn(v.y, p.act_type),
                clm_act_fn(v.z, p.act_type), clm_act_fn(v.w, p.act_type));
            *reinterpret_cast<uint2*>(out_x + (size_t)m * p.N + c4) = tf_pack_float4_u2(o);
        }
    }
}

// N4 grid-stride safe slice/cast kernels
extern "C" __global__ void tts_slice_logits_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int M, int V, int V_pad)
{
    int v = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= V) return;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    for (int m = m_start; m < M; m += m_stride) {
        dst[(size_t)m * V + v] = src[(size_t)m * V_pad + v];
    }
}

extern "C" __global__ void tts_slice_logits_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int M, int V, int V_pad)
{
    int v = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= V) return;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    for (int m = m_start; m < M; m += m_stride) {
        dst[(size_t)m * V + v] = src[(size_t)m * V_pad + v];
    }
}

// Zero-SMEM, zero-barrier 1-warp-per-row (4 warps/block) exact two-pass FP32 residual+LayerNorm for D==768!
// Eliminates all 50 __syncthreads() barriers across Bark's 25 LayerNorms while keeping full FP32 precision.
template <bool HAS_DELTA>
__device__ __forceinline__ void tts_res_ln_w1_768_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta_f16,
    const float* __restrict__ add_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y_f16,
    ClmResNormParams p)
{
    int warp = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int row_stride = (int)gridDim.x * 4;
    const float4* ab4 = (p.has_bias && add_b) ? reinterpret_cast<const float4*>(add_b) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = (ln_b != nullptr) ? reinterpret_cast<const float4*>(ln_b) : nullptr;

    for (int row = (int)blockIdx.x * 4 + warp; row < p.M; row += row_stride) {
        size_t base4 = (size_t)row * 192;
        float4* r4 = reinterpret_cast<float4*>(res) + base4;
        const uint2* d4 = HAS_DELTA ? (reinterpret_cast<const uint2*>(delta_f16) + base4) : nullptr;
        uint2* y4 = reinterpret_cast<uint2*>(y_f16) + base4;

        float4 loc[6];
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = lane + k * 32;
            float4 rv = r4[i];
            if (HAS_DELTA) {
                uint2 dv = d4[i];
                __half2 h0 = *reinterpret_cast<const __half2*>(&dv.x);
                __half2 h1 = *reinterpret_cast<const __half2*>(&dv.y);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                rv.x += f0.x; rv.y += f0.y; rv.z += f1.x; rv.w += f1.y;
            }
            if (ab4) {
                float4 ab = ab4[i];
                rv.x += ab.x; rv.y += ab.y; rv.z += ab.z; rv.w += ab.w;
            }
            if (HAS_DELTA || ab4) r4[i] = rv;
            loc[k] = rv;
            sum += rv.x + rv.y + rv.z + rv.w;
        }
        float mean = tf_warp_sum(sum) * (1.0f / 768.0f);
        float var = 0.0f;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            float d0 = loc[k].x - mean;
            float d1 = loc[k].y - mean;
            float d2 = loc[k].z - mean;
            float d3 = loc[k].w - mean;
            var += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        float inv = rsqrtf(tf_warp_sum(var) * (1.0f / 768.0f) + p.eps);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = lane + k * 32;
            float4 ww = w4[i];
            float4 o = make_float4(
                (loc[k].x - mean) * inv * ww.x,
                (loc[k].y - mean) * inv * ww.y,
                (loc[k].z - mean) * inv * ww.z,
                (loc[k].w - mean) * inv * ww.w);
            if (b4) {
                float4 bb = b4[i];
                o.x += bb.x; o.y += bb.y; o.z += bb.z; o.w += bb.w;
            }
            y4[i] = tf_pack_float4_u2(o);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) tts_res_ln_w1_768_f16(
    float* __restrict__ res,
    const float* __restrict__ add_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y_f16,
    ClmResNormParams p)
{
    tts_res_ln_w1_768_impl<false>(res, nullptr, add_b, ln_w, ln_b, y_f16, p);
}

extern "C" __global__ void __launch_bounds__(128) tts_res_delta_ln_w1_768_f16(
    float* __restrict__ res,
    const __half* __restrict__ delta_f16,
    const float* __restrict__ add_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y_f16,
    ClmResNormParams p)
{
    tts_res_ln_w1_768_impl<true>(res, delta_f16, add_b, ln_w, ln_b, y_f16, p);
}

// Fused FP32 residual += FP16 delta (+ optional FP32 bias) + RMSNorm/LayerNorm -> FP16 xnorm!
// Separate s_sum/s_sum2 shared arrays eliminate any WAR race; grid-stride safe over M rows.
extern "C" __global__ void tts_res_delta_norm_f16(
    float* __restrict__ res,
    const __half* __restrict__ delta_f16,
    const float* __restrict__ add_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y_f16,
    ClmResNormParams p)
{
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int wid = tid >> 5, nw = tpg >> 5;
    __shared__ float s_sum[16], s_sum2[16], s_mean, s_inv;

    for (int row = (int)blockIdx.x; row < p.M; row += (int)gridDim.x) {
        if ((p.D & 3) == 0) {
            int D4 = p.D >> 2;
            size_t base4 = ((size_t)row * p.D) >> 2;
            float4* r4 = reinterpret_cast<float4*>(res) + base4;
            const uint2* d4 = reinterpret_cast<const uint2*>(delta_f16) + base4;
            const float4* ab4 = (p.has_bias && add_b) ? reinterpret_cast<const float4*>(add_b) : nullptr;
            const float4* w4 = reinterpret_cast<const float4*>(ln_w);
            const float4* b4 = (ln_b != nullptr) ? reinterpret_cast<const float4*>(ln_b) : nullptr;
            uint2* y4 = reinterpret_cast<uint2*>(y_f16) + base4;

            float4 loc[4];
            float sum = 0.0f, sum2 = 0.0f;
            int cnt = 0;
            for (int i = tid; i < D4; i += tpg) {
                float4 rv = r4[i];
                uint2 dv = d4[i];
                __half2 h0 = *reinterpret_cast<const __half2*>(&dv.x);
                __half2 h1 = *reinterpret_cast<const __half2*>(&dv.y);
                float2 f0 = __half22float2(h0);
                float2 f1 = __half22float2(h1);
                rv.x += f0.x; rv.y += f0.y; rv.z += f1.x; rv.w += f1.y;
                if (ab4) {
                    float4 ab = ab4[i];
                    rv.x += ab.x; rv.y += ab.y; rv.z += ab.z; rv.w += ab.w;
                }
                r4[i] = rv;
                if (cnt < 4) loc[cnt] = rv;
                cnt++;
                if (!p.is_rms) sum += rv.x + rv.y + rv.z + rv.w;
                sum2 += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
            }
            if (!p.is_rms) sum = tf_warp_sum(sum);
            sum2 = tf_warp_sum(sum2);
            if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
            __syncthreads();
            if (tid == 0) {
                float ts = 0.0f, ts2 = 0.0f;
                for (int j = 0; j < nw; ++j) {
                    if (!p.is_rms) ts += s_sum[j];
                    ts2 += s_sum2[j];
                }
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
            int idx = 0;
            for (int i = tid; i < D4; i += tpg) {
                float4 v = (idx < 4) ? loc[idx] : r4[i];
                idx++;
                float4 ww = w4[i];
                float4 o = make_float4(
                    (v.x - mean) * inv * ww.x, (v.y - mean) * inv * ww.y,
                    (v.z - mean) * inv * ww.z, (v.w - mean) * inv * ww.w);
                if (b4) { float4 bb = b4[i]; o.x += bb.x; o.y += bb.y; o.z += bb.z; o.w += bb.w; }
                y4[i] = tf_pack_float4_u2(o);
            }
        } else {
            float* rr = res + (size_t)row * p.D;
            const __half* dd = delta_f16 + (size_t)row * p.D;
            __half* yr = y_f16 + (size_t)row * p.D;
            float sum = 0.0f, sum2 = 0.0f;
            for (int i = tid; i < p.D; i += tpg) {
                float v = rr[i] + __half2float(dd[i]) + ((p.has_bias && add_b) ? add_b[i] : 0.0f);
                rr[i] = v;
                if (!p.is_rms) sum += v;
                sum2 += v * v;
            }
            if (!p.is_rms) sum = tf_warp_sum(sum);
            sum2 = tf_warp_sum(sum2);
            if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
            __syncthreads();
            if (tid == 0) {
                float ts = 0.0f, ts2 = 0.0f;
                for (int j = 0; j < nw; ++j) {
                    if (!p.is_rms) ts += s_sum[j];
                    ts2 += s_sum2[j];
                }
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
            for (int i = tid; i < p.D; i += tpg) {
                float o = (rr[i] - mean) * inv * ln_w[i] + (ln_b ? ln_b[i] : 0.0f);
                yr[i] = __float2half(o);
            }
        }
        __syncthreads();
    }
}

// Vectorized 16-byte (8x FP16) SwiGLU activation: silu(gate) * up (N4 grid-stride safe)
extern "C" __global__ void tts_swiglu_f16_vec8(
    const __half* __restrict__ in_x,
    __half* __restrict__ out_x,
    int M, int N)
{
    int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c8 >= N) return;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    for (int m = m_start; m < M; m += m_stride) {
        size_t base = (size_t)m * (2 * N);
        uint4 vg = *reinterpret_cast<const uint4*>(in_x + base + c8);
        uint4 vu = *reinterpret_cast<const uint4*>(in_x + base + N + c8);
        uint32_t g[4] = { vg.x, vg.y, vg.z, vg.w };
        uint32_t u[4] = { vu.x, vu.y, vu.z, vu.w };
        uint32_t o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half2 hg = *reinterpret_cast<const __half2*>(&g[i]);
            __half2 hu = *reinterpret_cast<const __half2*>(&u[i]);
            float2 fg = __half22float2(hg);
            float2 fu = __half22float2(hu);
            float s0 = (fg.x / (1.0f + expf(-fg.x))) * fu.x;
            float s1 = (fg.y / (1.0f + expf(-fg.y))) * fu.y;
            o[i] = tf_pack_f32x2_to_f16x2(s0, s1);
        }
        *reinterpret_cast<uint4*>(out_x + (size_t)m * N + c8) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// Vectorized 16-byte (8x FP16) exact erf-GELU activation for Bark FFN (N4 grid-stride safe)
extern "C" __global__ void tts_gelu_exact_f16_vec8(
    const __half* __restrict__ in_x,
    __half* __restrict__ out_x,
    int M, int N)
{
    int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c8 >= N) return;
    int m_start = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int m_stride = (int)(gridDim.y * blockDim.y);
    constexpr float INV_SQRT2 = 0.7071067811865475244f;
    for (int m = m_start; m < M; m += m_stride) {
        size_t off = (size_t)m * N + c8;
        uint4 vi = *reinterpret_cast<const uint4*>(in_x + off);
        uint32_t x[4] = { vi.x, vi.y, vi.z, vi.w };
        uint32_t o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half2 hx = *reinterpret_cast<const __half2*>(&x[i]);
            float2 fx = __half22float2(hx);
            float y0 = 0.5f * fx.x * (1.0f + erff(fx.x * INV_SQRT2));
            float y1 = 0.5f * fx.y * (1.0f + erff(fx.y * INV_SQRT2));
            o[i] = tf_pack_f32x2_to_f16x2(y0, y1);
        }
        *reinterpret_cast<uint4*>(out_x + off) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

#endif  // !defined(TTS_BARK_ONLY) && !defined(TTS_QWEN_ONLY)

// =========================================================================
// Choice of the next token
// =========================================================================

// Eight warps wait for each other. A block of a persistent kernel can have a ninth one, which goes on meanwhile.
#if defined(TTS_BARK_ONLY) || defined(TTS_QWEN_ONLY)
#define TTS_MEET() asm volatile("bar.sync 1, 256;" ::: "memory")
#else
#define TTS_MEET() __syncthreads()
#endif

// As in tf_llm_tts_engine.cpp. The kernels of one step read `pos` and `step` through a pointer to the first field.
#define TTS_MAX_ROWS 1024
struct TtsState {
    int pos, step;         // the place of the next input in the caches, and how many tokens were chosen
    int done;              // every row has ended
    unsigned int arrived;  // blocks at the barrier, zero between launches
    int cur[TTS_MAX_ROWS], ended[TTS_MAX_ROWS];
};
struct TtsChoice {
    int rows, V, stride;   // logits are [rows][stride], draws [draw_rows][rows][V]
    int mode;              // 0: any token, 1: the first `sem_vocab` ones and the end mark, 2: two codebooks in turns
    int sem_vocab, cb_offset, cb_size, eos, pad, min_new, max_steps;
    int sample, top_k, draw_rows;
    float inv_t, top_p, min_eos_p, penalty;
};

// f(0), f(1) and so on. The places in a local array are constants before the first passes of the compiler, which then keep it
// in registers. It leaves some arrays in memory if it has to unroll a loop first.
template <int N, int I = 0, class F>
__device__ __forceinline__ void tts_each(const F& f) {
    if constexpr (I < N) {
        f(I);
        tts_each<N, I + 1>(f);
    }
}

// The tokens [lo, hi) that may come at a step. Everything outside has probability zero.
__device__ __forceinline__ void tts_range(const TtsChoice& c, int step, int& lo, int& hi) {
    lo = 0;
    hi = c.V;
    if (c.mode == 1) hi = min(c.V, max(c.sem_vocab, c.eos + 1));
    if (c.mode == 2) {
        lo = c.cb_offset + ((step & 1) ? c.cb_size : 0);
        if (!(step & 1)) hi = min(c.V, lo + c.cb_size);
    }
}

// Sums over 256 threads, for all of them.
__device__ __forceinline__ float tts_block_sum(float v, float* red) {
    v = tf_warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    TTS_MEET();
    v = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w];
    TTS_MEET();
    return v;
}

// The largest value of 256 threads and the lowest place that has it.
__device__ __forceinline__ void tts_block_best(float& best, int& at, float* red, int* redi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, at, off);
        if (ob > best || (ob == best && oi < at)) { best = ob; at = oi; }
    }
    if ((threadIdx.x & 31) == 0) { red[threadIdx.x >> 5] = best; redi[threadIdx.x >> 5] = at; }
    TTS_MEET();
    best = red[0];
    at = redi[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) if (red[w] > best || (red[w] == best && redi[w] < at)) { best = red[w]; at = redi[w]; }
    TTS_MEET();
}

// The k-th largest of value(lo) to value(hi - 1), by bisection over the order of the floats. Nothing is above `top`.
template <class F>
__device__ __forceinline__ float tts_kth(int lo, int hi, int k, float top, const F& value, float* red) {
    const auto order = [](float v) { const unsigned int b = __float_as_uint(v); return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u); };
    unsigned int low = 0u, high = order(top);
    while (low < high) {
        const unsigned int mid = low + (high - low) / 2u + 1u;
        float n = 0.0f;
        for (int i = lo + (int)threadIdx.x; i < hi; i += 256) n += order(value(i)) >= mid;
        if (tts_block_sum(n, red) >= (float)k) low = mid;
        else high = mid - 1u;
    }
    return __uint_as_float((low & 0x80000000u) ? (low ^ 0x80000000u) : ~low);
}

// A token that came before is less likely. `seen` has one bit per token and TTS_MARKS(V) words per row.
#define TTS_MARKS(V) (((V) + 31) / 32)
__device__ __forceinline__ float tts_penalised(float v, bool marked, const TtsChoice& c) {
    return marked ? (v < 0.0f ? v * c.penalty : v / c.penalty) : v;
}

// The token that Transformers takes after its processors: penalty, allowed tokens, least length, early end, temperature,
// top k, top p. For a sample, torch.multinomial takes the largest p / e with exponential numbers e, and so does this
// with the same e. The best of all is mostly among the tokens that the cuts keep. If it is not, nothing before it in the
// order of the values is, and the search goes on behind it. Of equal values top k keeps all or none. For top p they come in
// the order of their places, as torch.sort leaves them. One block of 256 threads per row looks at the places [lo, hi).
template <class Value, class Draw>
__device__ __forceinline__ int tts_sample(int lo, int hi, float top, const Value& value, const Draw& draw, const TtsChoice& c, float* red, int* redi) {
    const int tid = (int)threadIdx.x, k = c.top_k > 0 ? c.top_k : hi - lo;
    const bool nucleus = c.top_p > 0.0f && c.top_p < 1.0f;
    float limit = INFINITY;   // of the weight above a token of the nucleus
    if (nucleus) {
        // The weight of the k largest.
        const float cut = k < hi - lo ? tts_kth(lo, hi, k, top, value, red) : -INFINITY;
        float sum = 0.0f;
        for (int i = lo + tid; i < hi; i += 256) {
            const float v = value(i);
            if (v >= cut) sum += expf((v - top) * c.inv_t);
        }
        limit = c.top_p * tts_block_sum(sum, red);
    }
    float last = -INFINITY;
    int pick = lo, end = 0x7fffffff;  // the search goes on behind the value `last` at the place `end`
    for (int round = lo; round < hi; ++round) {
        float best = -INFINITY;
        int at = 0x7fffffff;
        for (int i = lo + tid; i < hi; i += 256) {
            const float v = value(i);
            if (!(v > last || (v == last && i > end))) continue;
            const float score = v * c.inv_t - logf(draw(i));
            if (score > best) { best = score; at = i; }
        }
        tts_block_best(best, at, red, redi);
        if (at >= hi) break;
        pick = at;
        const float mine = value(at);
        float larger = 0.0f, weight = 0.0f;
        for (int i = lo + tid; i < hi; i += 256) {
            const float v = value(i);
            larger += v > mine;
            if (nucleus && (v > mine || (v == mine && i > at))) weight += expf((v - top) * c.inv_t);
        }
        larger = tts_block_sum(larger, red);
        if (nucleus) weight = tts_block_sum(weight, red);
        if (larger < (float)k && weight < limit) break;
        last = mine;
        end = larger < (float)k ? at : 0x7fffffff;
    }
    return pick;
}
__device__ __forceinline__ int tts_choose(const float* logits, const float* e, const unsigned int* seen, const TtsChoice& c,
                                          int step, float* red, int* redi) {
    const int tid = (int)threadIdx.x;
    int lo, hi;
    tts_range(c, step, lo, hi);
    const auto value = [&](int i) {
        const float v = tts_penalised(logits[i], seen && (seen[i >> 5] >> (i & 31) & 1u), c);
        if (c.mode == 1 && i >= c.sem_vocab && i != c.eos) return -INFINITY;
        return i == c.eos && step < c.min_new ? -INFINITY : v;
    };
    const bool nucleus = c.sample && c.top_p > 0.0f && c.top_p < 1.0f;
    const bool early = c.min_eos_p > 0.0f && c.eos >= lo && c.eos < hi && step >= c.min_new;
    float top = -INFINITY;
    int at = 0x7fffffff;
    if (!c.sample || nucleus || early) {
        for (int i = lo + tid; i < hi; i += 256) {
            const float v = value(i);
            if (v > top) { top = v; at = i; }
        }
        tts_block_best(top, at, red, redi);
    }
    if (early) {
        float sum = 0.0f;
        for (int i = lo + tid; i < hi; i += 256) sum += expf(value(i) - top);
        sum = tts_block_sum(sum, red);
        if (expf(value(c.eos) - top) > c.min_eos_p * sum) return c.eos;
    }
    if (!c.sample) return at < hi ? at : lo;
    return tts_sample(lo, hi, top, value, [&](int i) { return e[i]; }, c, red, redi);
}

// The same token without a look at every logit, for a sample among the top k of a large vocabulary. tops[g] is the largest value
// of the tokens 16 g to 16 g + 15 after the rules. At least k tokens are not below the k-th largest of some of these, so the
// top k lie in the few groups that reach it. As in tts_few_tokens of the engine.
#define TTS_GROUPS 10240  // at most
#define TTS_FEW 256       // groups to look into
#define TTS_ROOM (TTS_GROUPS + TTS_GROUPS / 32 + TTS_FEW)  // floats of shared memory
__device__ __forceinline__ bool tts_few_tokens(const TtsChoice& c) {
    return c.sample && c.mode == 0 && c.top_k > 0 && c.top_k <= 128 && !(c.min_eos_p > 0.0f) && c.V <= 16 * TTS_GROUPS;
}
// -1 if the top k lie in more groups, which takes many equal logits.
__device__ __forceinline__ int tts_choose_few(const float* logits, const float* tops, const float* e, const unsigned int* seen, const TtsChoice& c,
                                              int step, float* room, float* red, int* redi) {
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, groups = (c.V + 15) / 16, rounds = (groups + 255) / 256;
    unsigned int* bits = reinterpret_cast<unsigned int*>(room + TTS_GROUPS);
    int* list = reinterpret_cast<int*>(bits + TTS_GROUPS / 32);
    float best = -INFINITY;
#pragma unroll 1
    for (int from = tid; from < groups; from += 256 * 16) {
        float v[16];
        tts_each<16>([&](int i) { v[i] = from + 256 * i < groups ? tops[from + 256 * i] : -INFINITY; });
        tts_each<16>([&](int i) {
            if (from + 256 * i < groups) room[from + 256 * i] = v[i];
            best = fmaxf(best, v[i]);
        });
    }
    // The k-th largest of what the threads found, each among groups that lie far apart.
    reinterpret_cast<float*>(list)[tid] = best;
    TTS_MEET();
    int larger = 0;
#pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        const float4 o = reinterpret_cast<const float4*>(list)[i];
        larger += (o.x > best) + (o.y > best) + (o.z > best) + (o.w > best);
    }
    float least = larger < c.top_k ? -best : -INFINITY;
    int nobody = 0;
    tts_block_best(least, nobody, red, redi);
    least = -least;
    // One bit for every group that reaches it, and a list of them in their order.
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        const int i = r * 256 + tid;
        const unsigned int mask = __ballot_sync(0xffffffffu, i < groups && room[i] >= least);
        if (lane == 0) bits[r * 8 + warp] = mask;
    }
    TTS_MEET();
    int n = 0;
#pragma unroll 1
    for (int w = tid; w < 512; w += 256) {
        unsigned int b = w < rounds * 8 ? bits[w] : 0u;
        const int mine = __popc(b);
        int upto = mine;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int o = __shfl_up_sync(0xffffffffu, upto, off);
            if (lane >= off) upto += o;
        }
        if (lane == 31) redi[warp] = upto;
        TTS_MEET();
        int at = n + upto - mine;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < warp) at += redi[i];
            n += redi[i];
        }
        for (; b; b &= b - 1u, ++at) if (at < TTS_FEW) list[at] = w * 32 + __ffs(b) - 1;
        TTS_MEET();
    }
    if (n > TTS_FEW) return -1;
    float *values = room, *draws = room + 16 * TTS_FEW;
#pragma unroll 1
    for (int from = tid; from < 16 * n; from += 256 * 4) {
        float v[4], d[4];
        unsigned int marks[4];
        const auto token = [&](int i) { const int at = from + 256 * i; return at < 16 * n ? list[at >> 4] * 16 + (at & 15) : c.V; };
        tts_each<4>([&](int i) {
            const int id = token(i);
            v[i] = id < c.V ? logits[id] : -INFINITY;
            d[i] = id < c.V ? e[id] : 1.0f;
            marks[i] = id < c.V && seen ? seen[id >> 5] : 0u;
        });
        tts_each<4>([&](int i) {
            const int id = token(i), at = from + 256 * i;
            if (at >= 16 * n) return;
            values[at] = id == c.eos && step < c.min_new ? -INFINITY : tts_penalised(v[i], marks[i] >> (id & 31) & 1u, c);
            draws[at] = d[i];
        });
    }
    TTS_MEET();
    float top = -INFINITY;
    for (int i = tid; i < 16 * n; i += 256) top = fmaxf(top, values[i]);
    tts_block_best(top, nobody, red, redi);
    const int place = tts_sample(0, 16 * n, top, [&](int i) { return values[i]; }, [&](int i) { return draws[i]; }, c, red, redi);
    return list[place >> 4] * 16 + (place & 15);
}

// A row that has ended goes on with the pad token, as in Transformers. For one thread.
__device__ __forceinline__ void tts_commit(TtsState* st, int* hist, unsigned int* seen, const TtsChoice& c, int row, int step, int token) {
    if (st->ended[row]) token = c.pad;
    else if (c.eos >= 0 && token == c.eos) st->ended[row] = 1;
    st->cur[row] = token;
    if (step < c.max_steps) hist[(size_t)row * c.max_steps + step] = token;
    if (seen && token >= 0 && token < c.V) seen[token >> 5] |= 1u << (token & 31);
}

#if !defined(TTS_BARK_ONLY) && !defined(TTS_QWEN_ONLY)
// Marks the tokens of the prompts [rows][length] for the repetition penalty. Bark gives embeddings, and Transformers then
// takes a prompt of ones.
extern "C" __global__ void tts_mark_prompt(const int* __restrict__ ids, unsigned int* __restrict__ seen, int count, int length, int V) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < count; i += (int)(gridDim.x * blockDim.x)) {
        const int token = ids ? ids[i] : 1;
        if (token >= 0 && token < V) atomicOr(seen + (size_t)(i / length) * TTS_MARKS(V) + (token >> 5), 1u << (token & 31));
    }
}

// Writes the choice of a row. With `advance` the input before this choice filled one more place of the caches.
__device__ __forceinline__ void tts_finish(TtsState* st, int* hist, unsigned int* mine, const TtsChoice& c, int row, int step, int token, int advance) {
    __syncthreads();
    if (threadIdx.x != 0) return;
    if (!st->done) tts_commit(st, hist, mine, c, row, step, token);
    __threadfence();
    if (atomicAdd(&st->arrived, 1u) + 1u < (unsigned int)c.rows) return;
    __threadfence();
    // The last block sees the choices of all.
    st->arrived = 0u;
    if (st->done) return;
    int left = 0;
    for (int b = 0; b < c.rows; ++b) left += !*(volatile int*)&st->ended[b];
    st->done = c.eos >= 0 && left == 0;
    st->step = step + 1;
    st->pos += advance;
}

// grid (rows), block 256
extern "C" __global__ void tts_choose_token(TtsState* __restrict__ st, const float* __restrict__ logits, const float* __restrict__ draws,
                                            unsigned int* __restrict__ seen, int* __restrict__ hist, int advance, TtsChoice c) {
    __shared__ float red[8];
    __shared__ int redi[8];
    const int row = (int)blockIdx.x, step = st->step;
    unsigned int* mine = seen ? seen + (size_t)row * TTS_MARKS(c.V) : nullptr;
    int token = c.pad;
    if (!st->done) {
        const float* e = draws ? draws + ((size_t)(step % c.draw_rows) * c.rows + row) * c.V : nullptr;
        token = tts_choose(logits + (size_t)row * c.stride, e, mine, c, step, red, redi);
    }
    tts_finish(st, hist, mine, c, row, step, token, advance);
}

// The largest values of sixteen tokens each, [rows][groups], for tts_choose_among_few. A thread per group.
extern "C" __global__ void tts_group_tops(const TtsState* __restrict__ st, const float* __restrict__ logits, const unsigned int* __restrict__ seen,
                                          float* __restrict__ tops, TtsChoice c) {
    if (st->done) return;
    const int groups = (c.V + 15) / 16, ban = st->step < c.min_new ? c.eos : -1;
    for (int n = (int)(blockIdx.x * blockDim.x + threadIdx.x); n < c.rows * groups; n += (int)(gridDim.x * blockDim.x)) {
        const int row = n / groups, first = n % groups * 16;
        const unsigned int marks = seen ? seen[(size_t)row * TTS_MARKS(c.V) + (first >> 5)] >> (first & 31) : 0u;
        float v[16], top = -INFINITY;
        tts_each<16>([&](int i) { v[i] = first + i < c.V && first + i != ban ? logits[(size_t)row * c.stride + first + i] : -INFINITY; });
        tts_each<16>([&](int i) { top = fmaxf(top, tts_penalised(v[i], marks >> i & 1u, c)); });
        tops[n] = top;
    }
}

// As tts_choose_token, after tts_group_tops. grid (rows), block 256
extern "C" __global__ void tts_choose_among_few(TtsState* __restrict__ st, const float* __restrict__ logits, const float* __restrict__ draws,
                                                unsigned int* __restrict__ seen, int* __restrict__ hist, int advance, TtsChoice c, const float* __restrict__ tops) {
    __shared__ __align__(16) float room[TTS_ROOM];
    __shared__ float red[8];
    __shared__ int redi[8];
    const int row = (int)blockIdx.x, step = st->step;
    unsigned int* mine = seen ? seen + (size_t)row * TTS_MARKS(c.V) : nullptr;
    int token = c.pad;
    if (!st->done) {
        const float *l = logits + (size_t)row * c.stride, *e = draws + ((size_t)(step % c.draw_rows) * c.rows + row) * c.V;
        token = tts_choose_few(l, tops + (size_t)row * ((c.V + 15) / 16), e, mine, c, step, room, red, redi);
        if (token < 0) token = tts_choose(l, e, mine, c, step, red, redi);
    }
    tts_finish(st, hist, mine, c, row, step, token, advance);
}

#endif  // !defined(TTS_BARK_ONLY) && !defined(TTS_QWEN_ONLY)

// =========================================================================
// What the persistent kernels share
// =========================================================================
// They need tensor cores. The product of 16 channels came with sm_80, and sm_75 puts it together from two of eight.
#if __CUDA_ARCH__ >= 750

__device__ __forceinline__ void tts_grid_sync(unsigned int* arrived, unsigned int& target) {
    TTS_MEET();
    target += gridDim.x;
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(arrived, 1u);
        while (*(volatile unsigned int*)arrived < target) {}
        __threadfence();
    }
    TTS_MEET();
}

// The rows [lo, hi) of N that this block owns.
struct TtsRows { int lo, hi; };
__device__ __forceinline__ TtsRows tts_share(int N) {
    const int blocks = (int)gridDim.x, block = (int)blockIdx.x;
    return {N * block / blocks, N * (block + 1) / blocks};
}
__device__ __forceinline__ uint2 tts_pack(float4 v) {
    const __half2 lo = __floats2half2_rn(v.x, v.y), hi = __floats2half2_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const unsigned int*>(&lo), *reinterpret_cast<const unsigned int*>(&hi));
}

struct TtsPair { float4 lo, hi; };
__device__ __forceinline__ TtsPair tts_eight(const float* x) { return {reinterpret_cast<const float4*>(x)[0], reinterpret_cast<const float4*>(x)[1]}; }
__device__ __forceinline__ TtsPair tts_eight(uint4 u) { return {tf_unpack_half4_u2(make_uint2(u.x, u.y)), tf_unpack_half4_u2(make_uint2(u.z, u.w))}; }

#endif  // __CUDA_ARCH__ >= 750

// =========================================================================
// The decoder steps of Bark as one persistent kernel
// =========================================================================
// One block stays on every processor for many tokens. There are no launches between the matrices, and a token never waits for
// the host. Eight warps compute. For one or two texts a ninth does nothing but ask for the weights, keys and values of its block
// in L2, in the order of their use and a fixed distance ahead, also while the others wait for other blocks. Rows are the texts
// of a batch.
// State lies in FP32, weights, caches and the activation of the MLP in FP16. For models of width 768 without biases.
#if __CUDA_ARCH__ >= 750 && !defined(TTS_QWEN_ONLY) && !defined(TTS_WITHOUT_STEPS)

#define TTS_D 768
#define TTS_H 12
#define TTS_FFN 3072
#define TTS_SPAN_BLOCKS 84   // most blocks that share the attention, so that a head has at most eight parts

struct TtsStepLayer { const __half *qkv, *out, *fc1, *fc2; const float *ln1, *ln2; __half *k, *v; };  // as in the engine
struct TtsStepParams {
    const __half *embed, *place, *head;
    const float* norm;
    float *x, *q, *part, *logits;
    __half* act;
    int* hist;
    const float* draws;
    int layers, cap, tokens;
    int ahead;  // bytes between what the ninth warp of a block asks for and what the others are done with
    TtsChoice c;
};

// What a kernel for B texts keeps in shared memory: the input of a matrix in CUT parts of its channels, and the sums of TILES
// tiles of 8 rows and 128 channels.
template <int B>
struct TtsStepShape {
    static constexpr int CUT = B <= 8 ? 1 : B / 8;  // of the 3072 inputs of the last matrix. The others are not cut
    static constexpr int TILES = B <= 8 ? 48 : B == 16 || __CUDA_ARCH__ >= 800 ? 24 : 12;
    static constexpr int SUMS = B <= 8 ? 1 : B / 16;  // products of a lane with one tile
};
// A block takes its rows of a matrix in tiles of 8 rows and 128 channels, 2 KB.
struct TtsMatrix { const __half* W; int K; TtsRows rows; };
struct TtsStepShares { TtsRows qkv, d, ffn, vocab; };
// The matrix of a phase: queries, keys and values; none; the output of the attention; the two of the MLP. Behind the layers
// comes the head.
__device__ __forceinline__ TtsMatrix tts_step_matrix(const TtsStepLayer& L, const TtsStepParams& p, const TtsStepShares& own, int phase, bool tail) {
    if (tail) return {p.head, TTS_D, own.vocab};
    return phase == 0 ? TtsMatrix{L.qkv, TTS_D, own.qkv} : phase <= 2 ? TtsMatrix{L.out, TTS_D, own.d}
         : phase == 3 ? TtsMatrix{L.fc1, TTS_D, own.ffn} : TtsMatrix{L.fc2, TTS_FFN, own.d};
}
__device__ __forceinline__ TtsRows tts_step_vocab(const TtsChoice& c, int step) {
    int lo, hi;
    tts_range(c, step, lo, hi);
    const TtsRows r = tts_share(hi - lo);
    return {lo + r.lo, lo + r.hi};
}

// The keys of a head that a block works on. Every head of every row is cut into as many parts as there are blocks, and a
// block takes B * H parts in a row, so all have the same number of keys. Calls f(head, first key, last key).
template <int B, class F>
__device__ __forceinline__ void tts_step_parts(int keys, const F& f) {
    constexpr int heads = B * TTS_H;
    const int blocks = min((int)gridDim.x, TTS_SPAN_BLOCKS), block = (int)blockIdx.x;
    if (block >= blocks) return;
    const int from = heads * block, to = from + heads;
#pragma unroll 1
    for (int g = from / blocks; g * blocks < to; ++g)
        if (!f(g, max(from - g * blocks, 0) * keys / blocks, min(to - g * blocks, blocks) * keys / blocks)) return;
}

// With more than two texts there is no ninth warp, as a block of nine leaves a thread 168 registers and not 255. The others
// ask for a part (in percent) of this block's rows in L2 themselves, without waiting.
__device__ __forceinline__ void tts_ask(const TtsMatrix& m, int from, int to) {
    const int lines = (m.rows.hi - m.rows.lo) * (m.K / 64);
    const char* at = reinterpret_cast<const char*>(m.W + (size_t)m.rows.lo * m.K);
    for (int i = lines * from / 100 + (int)threadIdx.x; i < lines * to / 100; i += 256)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(at + (size_t)i * 128));
}

// The ninth warp, for B <= 2. used[w] counts the bytes that warp w is done with, used[8] tells that the others have ended.
template <int B>
__device__ __forceinline__ void tts_steps_ahead(const TtsStepLayer* layers, const TtsStepParams& p, TtsStepShares own, int pos, int step, volatile int* used) {
    const int lane = (int)threadIdx.x & 31, line = (int)blockIdx.x + (int)gridDim.x * lane;
    int asked = 0;
    bool ended = false;
    const auto room = [&] {
        while (!ended) {
            int u = used[lane & 7];
            ended = __shfl_sync(0xffffffffu, (int)used[8], 0) != 0;
            u += __shfl_xor_sync(0xffffffffu, u, 1);
            u += __shfl_xor_sync(0xffffffffu, u, 2);
            u += __shfl_xor_sync(0xffffffffu, u, 4);
            u = __shfl_sync(0xffffffffu, u, 0);
            if (asked - u <= p.ahead) break;
        }
        return !ended;
    };
    const auto ask = [](const void* at) {  // 128 bytes. An sm_75 takes 64 at a time
        asm volatile("prefetch.global.L2 [%0];" :: "l"(at));
        if (__CUDA_ARCH__ < 800) asm volatile("prefetch.global.L2 [%0];" :: "l"(static_cast<const char*>(at) + 64));
    };
#pragma unroll 1
    for (int t = 0; t < p.tokens; ++t) {
        own.vocab = tts_step_vocab(p.c, step + t);
#pragma unroll 1
        for (int l = 0; l <= p.layers; ++l) {
            const bool tail = l == p.layers;
            const TtsStepLayer& L = layers[tail ? 0 : l];
            // The gains of the norms, each line once on the whole card.
            if (line < 24) ask((tail ? p.norm : L.ln1) + line * 32);
            else if (line < 48 && !tail) ask(L.ln2 + (line - 24) * 32);
#pragma unroll 1
            for (int phase = 0; phase < (tail ? 1 : 5); ++phase) {
                if (phase == 1) {
                    tts_step_parts<B>(pos + t + 1, [&](int g, int first, int last) {
#pragma unroll 1
                        for (int j = first; j < last; j += 16) {
                            if (!room()) return false;
                            const int key = j + (lane & 15);
                            if (key < last) ask((lane < 16 ? L.k : L.v) + ((size_t)g * p.cap + key) * 64);
                            asked += 4096;
                        }
                        return true;
                    });
                } else {
                    const TtsMatrix m = tts_step_matrix(L, p, own, phase, tail);
                    const int units = m.K / 128, all = (m.rows.hi - m.rows.lo + 7) / 8 * units;
#pragma unroll 1
                    for (int n = 0; n < all; n += 2) {
                        if (!room()) break;
                        const int tile = n + (lane >> 4), r = m.rows.lo + tile / units * 8 + (lane >> 1 & 7);
                        if (tile < all && r < m.rows.hi) ask(m.W + (size_t)r * m.K + tile % units * 128 + (lane & 1) * 64);
                        asked += 2048 * min(2, all - n);
                    }
                }
                if (ended) return;
            }
        }
    }
}

// The input of a matmul in shared memory, normalised if NORM. load(b, k) gives four channels of row b. A warp takes 128
// channels at a time, up to N of them at once.
template <int B, bool NORM, class Load>
__device__ __forceinline__ void tts_stage(Load load, const float* gain, __half* xs, float* part) {
    if constexpr (B > 8) {
#pragma unroll 1
        for (int b = 0; b < B; b += 8) tts_stage<8, NORM>([&](int i, int k) { return load(b + i, k); }, gain, xs + b * TTS_D, part);
        return;
    }
    constexpr int UNITS = TTS_D / 128 * B, N = (UNITS + 7) / 8;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float4 v[N];
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (const int u = warp + 8 * i; u < UNITS) v[i] = load(u / 6, u % 6 * 128 + lane * 4);
        else v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (!NORM) {
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (warp + 8 * i < UNITS) reinterpret_cast<uint2*>(xs)[tid + 256 * i] = tts_pack(v[i]);
    } else {
        float4* gains = reinterpret_cast<float4*>(part + 128);
        float2 *sums = reinterpret_cast<float2*>(part), *stats = reinterpret_cast<float2*>(part + 128 + TTS_D);
        float sum[N], square[N];
        if (warp < 6) gains[tid] = reinterpret_cast<const float4*>(gain)[tid];
#pragma unroll
        for (int i = 0; i < N; ++i) { sum[i] = v[i].x + v[i].y + v[i].z + v[i].w; square[i] = tf_dot4(v[i], v[i]); }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int i = 0; i < N; ++i) {
                sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], off);
                square[i] += __shfl_xor_sync(0xffffffffu, square[i], off);
            }
        if (lane == 0)
#pragma unroll
            for (int i = 0; i < N; ++i)
                if (warp + 8 * i < UNITS) sums[warp + 8 * i] = make_float2(sum[i], square[i]);
        TTS_MEET();
        if (tid < B) {
            float mean = 0.0f, all = 0.0f;
#pragma unroll
            for (int w = 0; w < 6; ++w) { mean += sums[tid * 6 + w].x; all += sums[tid * 6 + w].y; }
            mean *= 1.0f / TTS_D;
            stats[tid] = make_float2(mean, rsqrtf(fmaxf(all * (1.0f / TTS_D) - mean * mean, 0.0f) + 1e-5f));
        }
        TTS_MEET();
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (const int u = warp + 8 * i; u < UNITS) {
                const float2 t = stats[u / 6];
                const float4 f = v[i], g = gains[u % 6 * 32 + lane];
                reinterpret_cast<uint2*>(xs)[tid + 256 * i] =
                    tts_pack(make_float4((f.x - t.x) * t.y * g.x, (f.y - t.x) * t.y * g.y, (f.z - t.x) * t.y * g.z, (f.w - t.x) * t.y * g.w));
            }
    }
    TTS_MEET();
}

// put(i, r, b, sum) for the rows of this block, where sum is W[r] . xs[b] over the `units` times 128 channels from `from`, which
// lie in xs. On tensor cores with sums in FP32: an instruction takes 16 channels of 16 texts (or 8, and 8 of zeros) and 8 rows.
// Lane i holds text or row i / 4 and four lanes share its channels, in the same order on both sides. The warps share out tiles
// of 8 rows and 128 channels, so that a few rows are enough for all of them. Loads of four tiles go out together. i counts the
// values of a block from its first row.
template <int B, class Put>
__device__ __forceinline__ void tts_rows(const TtsMatrix& m, int from, int units, const __half* xs, float* part, volatile int* used, Put put) {
    constexpr int SUMS = TtsStepShape<B>::SUMS;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, row = lane >> 2, c = (lane & 3) * 8;
    const int stride = units * 128, most = TtsStepShape<B>::TILES / units;
    const __half* x = xs + (row < B ? row : 0) * stride + c;
    const unsigned int real = row < B ? 0xffffffffu : 0u;
    for (int r0 = m.rows.lo; r0 < m.rows.hi; r0 += 8 * most) {
        const int groups = min((m.rows.hi - r0 + 7) / 8, most), tiles = groups * units;
        for (int first = warp; first < tiles; first += 32) {
            uint4 u[4][4];
            int k[4];
            float a[4][SUMS][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int n = first + 8 * i < tiles ? first + 8 * i : first;
                const __half* w = m.W + (size_t)min(r0 + n / units * 8 + row, m.rows.hi - 1) * m.K + from * 128 + c;
                k[i] = n % units * 128;
#pragma unroll
                for (int j = 0; j < 4; ++j) u[i][j] = tf_ld_cs_u4(w + k[i] + j * 32);
#pragma unroll
                for (int j = 0; j < 4 * SUMS; ++j) a[i][j >> 2][j & 3] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int s = 0; s < SUMS; ++s) {
                        uint4 v = *reinterpret_cast<const uint4*>(x + (s * 16) * stride + k[i] + j * 32), o = make_uint4(0u, 0u, 0u, 0u);
                        if constexpr (B > 8) o = *reinterpret_cast<const uint4*>(x + (s * 16 + 8) * stride + k[i] + j * 32);
                        else v = make_uint4(v.x & real, v.y & real, v.z & real, v.w & real);
                        float* d = a[i][s];
                        tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], v.x, o.x, v.y, o.y, u[i][j].x, u[i][j].y, d[0], d[1], d[2], d[3]);
                        tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], v.z, o.z, v.w, o.w, u[i][j].z, u[i][j].w, d[0], d[1], d[2], d[3]);
                    }
            if (used && lane == 0) used[warp] = used[warp] + 2048 * min(4, (tiles - first + 7) / 8);
            if (row < B)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (first + 8 * i < tiles)
#pragma unroll
                        for (int s = 0; s < SUMS; ++s) {
                            float2* to = reinterpret_cast<float2*>(part) + ((first + 8 * i) * B + s * 16 + row) * 4 + (lane & 3);
                            to[0] = make_float2(a[i][s][0], a[i][s][1]);
                            if constexpr (B > 8) to[32] = make_float2(a[i][s][2], a[i][s][3]);
                        }
        }
        TTS_MEET();
        for (int i = tid; i < groups * 8 * B; i += 256) {
            const int g = i / (8 * B), j = i % (8 * B), r = r0 + 8 * g + j % 8;
            float sum = 0.0f;
#pragma unroll 1
            for (int t = 0; t < units; t += 6) {
                const float* at = part + (g * units + t) * 8 * B + j;
                sum += (at[0] + at[8 * B] + at[16 * B]) + (at[24 * B] + at[32 * B] + at[40 * B]);
            }
            if (r < m.rows.hi) put(i, r, j / 8, sum);
        }
        TTS_MEET();
    }
}

// A block works on parts of up to `slots` heads and leaves sum, maximum and mass of each.
template <int B>
__device__ __forceinline__ void tts_attend(const TtsStepLayer& L, const TtsStepParams& p, int keys, int slots, float* smem, volatile int* used) {
    constexpr int AHEAD = 4;
    const int blocks = min((int)gridDim.x, TTS_SPAN_BLOCKS), block = (int)blockIdx.x;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, c = (lane & 7) * 8;
    int slot = 0;
    tts_step_parts<B>(keys, [&](int g, int first, int last) {
        const TtsPair q = tts_eight(p.q + g * 64 + c);
        const __half *kc = L.k + (size_t)g * p.cap * 64 + c, *vc = L.v + (size_t)g * p.cap * 64 + c;
        float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
        float m = -INFINITY, mass = 0.0f;
        for (int from_key = first + 4 * warp; from_key < last; from_key += 32 * AHEAD) {  // the same for all lanes of a warp
            const int j = from_key + (lane >> 3);
            uint4 ku[AHEAD], vu[AHEAD];
#pragma unroll
            for (int t = 0; t < AHEAD; ++t) {
                const size_t at = (size_t)min(j + 32 * t, keys - 1) * 64;
                ku[t] = *reinterpret_cast<const uint4*>(kc + at);
                vu[t] = *reinterpret_cast<const uint4*>(vc + at);
            }
#pragma unroll
            for (int t = 0; t < AHEAD; ++t) {
                const TtsPair k = tts_eight(ku[t]), v = tts_eight(vu[t]);
                float s = tf_dot4(q.lo, k.lo) + tf_dot4(q.hi, k.hi);
                // The eight lanes of a key meet in the first one's rows of eight.
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s *= 0.125f * 1.4426950408889634f;
                if (j + 32 * t >= last) s = -INFINITY;
                const float peak = fmaxf(m, s), decay = m == peak ? 1.0f : tf_ex2_ftz(m - peak), w = s == -INFINITY ? 0.0f : tf_ex2_ftz(s - peak);
                m = peak;
                mass = mass * decay + w;
                a0 = make_float4(a0.x * decay + w * v.lo.x, a0.y * decay + w * v.lo.y, a0.z * decay + w * v.lo.z, a0.w * decay + w * v.lo.w);
                a1 = make_float4(a1.x * decay + w * v.hi.x, a1.y * decay + w * v.hi.y, a1.z * decay + w * v.hi.z, a1.w * decay + w * v.hi.w);
            }
            if (used && lane == 0 && from_key - 4 * warp + 32 * AHEAD <= last) used[warp] = used[warp] + 4096;
        }
        // The ninth warp counts in pieces of sixteen keys, so one warp adds what is not a full round of all eight.
        if (used && tid == 0) used[0] = used[0] + (last - first) % (32 * AHEAD) / 16 * 4096 + ((last - first) % 16 ? 4096 : 0);
        // First the four keys of a warp, then the warps.
        float peak = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 16));
        const float w = m == -INFINITY ? 0.0f : tf_ex2_ftz(m - peak);
        float a[9] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, mass};
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            a[i] *= w;
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
        }
        float* mine = smem + warp * 66;
        if (lane < 8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mine[c + i] = a[i];
        }
        if (lane == 0) { mine[64] = peak; mine[65] = a[8]; }
        TTS_MEET();
        if (tid < 64) {
            float top = -INFINITY, sum = 0.0f, total = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) top = fmaxf(top, smem[i * 66 + 64]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float own = smem[i * 66 + 64], f = own == -INFINITY ? 0.0f : tf_ex2_ftz(own - top);
                sum += smem[i * 66 + tid] * f;
                total += smem[i * 66 + 65] * f;
            }
            const int out = block * slots + slot;
            p.part[(size_t)out * 64 + tid] = sum;
            if (tid == 0) reinterpret_cast<float2*>(p.part + (size_t)blocks * slots * 64)[out] = make_float2(top, total);
        }
        TTS_MEET();
        ++slot;
        return true;
    });
}

// Four channels of the attention of row b from the parts of its head.
template <int B>
__device__ __forceinline__ float4 tts_merge(const TtsStepParams& p, int slots, int b, int k) {
    constexpr int heads = B * TTS_H, S = B == 1 ? 8 : B == 2 ? 5 : B == 4 ? 3 : 2;
    const int blocks = min((int)gridDim.x, TTS_SPAN_BLOCKS), g = b * TTS_H + k / 64;
    const int i0 = g * blocks / heads, i1 = ((g + 1) * blocks - 1) / heads;
    const float2* moments = reinterpret_cast<const float2*>(p.part + (size_t)blocks * slots * 64);
    float4 a[S], sum = make_float4(0.f, 0.f, 0.f, 0.f);
    float2 ml[S];
    float top = -INFINITY, mass = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int i = min(i0 + s, i1), at = i * slots + g - heads * i / blocks;
        a[s] = *reinterpret_cast<const float4*>(p.part + (size_t)at * 64 + k % 64);
        ml[s] = moments[at];
        if (i0 + s > i1) ml[s] = make_float2(-INFINITY, 0.0f);
    }
#pragma unroll
    for (int s = 0; s < S; ++s) top = fmaxf(top, ml[s].x);
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float w = ml[s].x == -INFINITY ? 0.0f : tf_ex2_ftz(ml[s].x - top);
        sum = make_float4(sum.x + w * a[s].x, sum.y + w * a[s].y, sum.z + w * a[s].z, sum.w + w * a[s].w);
        mass += w * ml[s].y;
    }
    const float inv = mass > 0.0f ? 1.0f / mass : 0.0f;
    return make_float4(sum.x * inv, sum.y * inv, sum.z * inv, sum.w * inv);
}

// The first state of row b for its last token at a position. One block per row.
__device__ __forceinline__ void tts_enter(const TtsState* st, const TtsStepParams& p, int b, int pos, int* at) {
    if (threadIdx.x == 0) at[0] = st->cur[b];
    TTS_MEET();
    const int k = (int)threadIdx.x * 4;
    if (k >= TTS_D) return;
    const float4 e = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(p.embed + (size_t)at[0] * TTS_D + k));
    const float4 o = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(p.place + (size_t)min(pos, p.cap - 1) * TTS_D + k));
    *reinterpret_cast<float4*>(p.x + b * TTS_D + k) = make_float4(e.x + o.x, e.y + o.y, e.z + o.z, e.w + o.w);
}

template <int B>
__device__ __forceinline__ void tts_steps_impl(TtsState* st, const TtsStepLayer* layers, const TtsStepParams& p) {
    extern __shared__ __align__(16) __half smem[];   // the inputs of a matmul
    __shared__ __align__(16) float part[TtsStepShape<B>::TILES * 8 * (B < 8 ? 8 : B)];
    __shared__ float red[8];
    __shared__ int redi[8];
    __shared__ volatile int used[9];
    if (st->done) return;
    const int tid = (int)threadIdx.x, row = (int)blockIdx.x;
    const int blocks = min((int)gridDim.x, TTS_SPAN_BLOCKS), slots = (B * TTS_H + blocks - 1) / blocks + 1;
    TtsStepShares own = {tts_share(3 * TTS_D), tts_share(TTS_D), tts_share(TTS_FFN), {0, 0}};
    int pos = st->pos, step = st->step;
    constexpr bool NINTH = B <= 2;
    volatile int* const count = NINTH ? used : nullptr;
    if constexpr (NINTH) {
        if (tid < 9) used[tid] = 0;
        __syncthreads();
        if (tid >= 256) {
            tts_steps_ahead<B>(layers, p, own, pos, step, used);
            return;
        }
    }
    // Percent of a matrix that the phase before asks for once its own loads are in. The rest is asked for at the start of the
    // phase, while its input is normalised. Asking for more delays the loads of the running phase.
    const auto ahead = [](int phase, bool tail) { return phase == 0 || phase == 5 ? (tail ? 60 : 100) : phase >= 3 ? 60 : 0; };
    bool done = false;
    unsigned int target = 0;
    auto residual = [&](int b, int k) { return *reinterpret_cast<const float4*>(p.x + b * TTS_D + k); };
    if (row < p.c.rows) tts_enter(st, p, row, pos, redi);
    tts_grid_sync(&st->arrived, target);
    for (int t = 0; t < p.tokens && !done; ++t) {
        own.vocab = tts_step_vocab(p.c, step);
        // Five phases a layer: queries, keys and values; attention; its output; the two matrices of the MLP. The head comes
        // last, as the first phase of a layer behind the others. All go through the same instructions, because a step that does
        // not fit in the instruction cache waits for its own code.
        for (int l = 0; l <= p.layers; ++l) {
            const bool tail = l == p.layers;
            const TtsStepLayer L = layers[tail ? 0 : l];
#pragma unroll 1
            for (int phase = 0; phase < (tail ? 1 : 5); ++phase) {
                const TtsMatrix m = tts_step_matrix(L, p, own, phase, tail);
                float old = 0.0f;
                // What comes after this phase. The head follows the last layer.
                const bool last = l + 1 >= p.layers;
                const auto next = [&](int to) { return to < 5 ? tts_step_matrix(L, p, own, to, false) : tts_step_matrix(layers[last ? 0 : l + 1], p, own, 0, last); };
                if (phase == 1) tts_attend<B>(L, p, pos + 1, slots, part, count);
                else {
                    if (!NINTH) tts_ask(m, l + phase ? ahead(phase, tail) : 0, 100);
                    const bool add = phase == 2 || phase == 4, early = add && B <= 8 && m.rows.hi - m.rows.lo <= 16;  // then a thread has one value
                    if (early && tid < 16 * B)
                        if (const int r = m.rows.lo + tid / (8 * B) * 8 + tid % 8; r < m.rows.hi) old = p.x[tid % (8 * B) / 8 * TTS_D + r];
                    constexpr int CUT = TtsStepShape<B>::CUT, WIDE = TTS_FFN / CUT, N = (B * WIDE + 2047) / 2048;
#pragma unroll 1
                    for (int cut = 0; cut < (phase == 4 ? CUT : 1); ++cut) {
                        if (phase == 2) tts_stage<B, false>([&](int b, int k) { return tts_merge<B>(p, slots, b, k); }, nullptr, smem, part);
                        else if (phase == 4) {
                            uint4 act[N];
                            const auto place = [&](int i) { return tid + 256 * i; };  // of eight channels
#pragma unroll
                            for (int i = 0; i < N; ++i)
                                if (const int e = place(i); e * 8 < B * WIDE) act[i] = *reinterpret_cast<const uint4*>(p.act + (CUT == 1 ? e * 8 : e / (WIDE / 8) * TTS_FFN + cut * WIDE + e % (WIDE / 8) * 8));
#pragma unroll
                            for (int i = 0; i < N; ++i)
                                if (const int e = place(i); e * 8 < B * WIDE) reinterpret_cast<uint4*>(smem)[e] = act[i];
                            TTS_MEET();
                        } else tts_stage<B, true>(residual, tail ? p.norm : phase == 0 ? L.ln1 : L.ln2, smem, part);
                        const int units = phase == 4 ? WIDE / 128 : TTS_D / 128;
                        tts_rows<B>(m, cut * units, units, smem, part, count, [&](int i, int r, int b, float v) {
                            if (add) {
                                float* x = p.x + b * TTS_D + r;
                                *x = (early ? old : *x) + v;
                            } else if (phase == 3) p.act[b * TTS_FFN + r] = __float2half_rn(0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)));
                            else if (tail) p.logits[(size_t)b * p.c.stride + r] = v;
                            else if (r < TTS_D) p.q[b * TTS_D + r] = v;
                            else {
                                const bool value = r >= 2 * TTS_D;
                                const int e = r - (value ? 2 : 1) * TTS_D;
                                (value ? L.v : L.k)[((size_t)(b * TTS_H + e / 64) * p.cap + pos) * 64 + e % 64] = __float2half_rn(v);
                            }
                        });
                    }
                }
                if (!NINTH && !tail && phase >= 2) tts_ask(next(phase + 1), 0, ahead(phase + 1, last));
                tts_grid_sync(&st->arrived, target);
            }
        }

        if (row < p.c.rows) {
            const float* e = p.draws ? p.draws + ((size_t)(step % p.c.draw_rows) * p.c.rows + row) * p.c.V : nullptr;
            const int choice = tts_choose(p.logits + (size_t)row * p.c.stride, e, nullptr, p.c, step, red, redi);
            TTS_MEET();
            if (tid == 0) tts_commit(st, p.hist, nullptr, p.c, row, step, choice);
            tts_enter(st, p, row, pos + 1, redi);
        }
        tts_grid_sync(&st->arrived, target);
        ++pos;
        ++step;
        if (p.c.eos >= 0) {
            int left = 0;
            for (int b = 0; b < p.c.rows; ++b) left += !st->ended[b];
            done = left == 0;
        }
    }
    TTS_MEET();
    if (tid != 0) return;
    if (NINTH) used[8] = 1;
    if (blockIdx.x == 0) {
        st->pos = pos;
        st->step = step;
        st->done = done;
        __threadfence();
    }
    atomicInc(&st->arrived, target + gridDim.x - 1);
}

#define TTS_STEPS_ARGS TtsState* st, const TtsStepLayer* layers, TtsStepParams p
extern "C" __global__ void __launch_bounds__(288) tts_steps_1(TTS_STEPS_ARGS) { tts_steps_impl<1>(st, layers, p); }
extern "C" __global__ void __launch_bounds__(288) tts_steps_2(TTS_STEPS_ARGS) { tts_steps_impl<2>(st, layers, p); }
extern "C" __global__ void __launch_bounds__(256) tts_steps_4(TTS_STEPS_ARGS) { tts_steps_impl<4>(st, layers, p); }
extern "C" __global__ void __launch_bounds__(256) tts_steps_8(TTS_STEPS_ARGS) { tts_steps_impl<8>(st, layers, p); }
extern "C" __global__ void __launch_bounds__(256) tts_steps_16(TTS_STEPS_ARGS) { tts_steps_impl<16>(st, layers, p); }
extern "C" __global__ void __launch_bounds__(256) tts_steps_32(TTS_STEPS_ARGS) { tts_steps_impl<32>(st, layers, p); }
#endif  // __CUDA_ARCH__ >= 750

// =========================================================================
// The decoder steps of a Qwen2 of width 896 as one persistent kernel
// =========================================================================
// As Bark's: one block on every processor for many tokens, FP32 states and sums, FP16 weights and caches. Here the weights
// of a token (1 GB) decide the time, so the memory must never wait. A ninth warp does nothing but ask for the weights of
// its block in L2, in the order of their use and a fixed distance ahead, also while the other eight wait for other blocks.
// The rows of a matrix go in pairs that belong together: the two halves of a rotation, gate and value of a channel.
#if __CUDA_ARCH__ >= 800 && !defined(TTS_BARK_ONLY) && !defined(TTS_WITHOUT_STEPS)

#define TTS_QWEN_D 896
#define TTS_QWEN_FFN 4864
#define TTS_QWEN_LAYERS 32  // at most
#define TTS_QWEN_HALF 7     // query heads that share keys and values
#define TTS_QWEN_CUT 464    // floats that one block leaves of the attention of these heads: sums, maxima, masses
#define TTS_QWEN_KEYS 128   // that a block takes at once

struct TtsQwenLayer { const __half *qkv, *out, *fc1, *fc2; const float *bias, *ln1, *ln2; __half *k, *v; };  // as in the engine
struct TtsQwenTable {
    TtsQwenLayer layers[TTS_QWEN_LAYERS];
    float turn[32];  // of a position over pi, per pair of channels
};
struct TtsQwenParams {
    const __half *embed, *head;
    const float* norm;
    float *x, *q, *part, *logits;
    __half *att, *act;
    __half* ready;           // [rows][896]: x times the gains of the next norm, over the root mean square of the last one
    float* squares;          // [rows][blocks, rounded up to four]: sums of x * x over the channels of a block
    float* rest;             // [CUT][rows][896]: the last matrix of a layer in parts by its inputs
    float2* best;            // [rows][blocks]: value and token
    unsigned int* met;       // blocks that are done with their part of a group of heads
    int* hist;
    const float* draws;
    unsigned int* seen;
    float* tops;             // [rows][groups of sixteen tokens]: the largest logits after the rules, for a sample
    const int *mask, *left;  // [rows][mask_len] of the prompt, and the padding on its left
    int mask_len, layers, cap, tokens;
    int ahead;               // bytes between what the ninth warp of a block asks for and what the others are done with
    // What the head does: choose the best token itself, write the largest logit of every group of sixteen tokens, write the
    // logits. Not worked out in the kernel, whose registers are short.
    int greedy, few, write, groups;
    float eps;
    TtsChoice c;
};

template <int B>
struct TtsQwenShape {
    static constexpr int SUMS = B <= 8 ? 4 : B / 2;               // of a lane for sixteen rows of a matrix
    static constexpr int PAIRS = SUMS / 2;
    static constexpr int CUT = B <= 8 ? 1 : B == 16 ? 2 : 4;      // parts of the 4864 inputs of the last matrix, each for other blocks
    static constexpr int PHASES = CUT > 1 ? 6 : 5;
};
// A group of heads is cut into this many parts by its keys, each for another block. To join them takes longer than some keys.
template <int B>
__device__ __forceinline__ int tts_qwen_cuts(int keys) { return max(1, min(min(4, (keys + 511) / 512), (int)gridDim.x / (2 * B))); }
// The keys and values in pieces of sixteen, 4 KB. All blocks ask for them, also the ones without a group of heads.
template <int B>
__device__ __forceinline__ TtsRows tts_qwen_pieces(int keys) { return tts_share(2 * B * ((keys + 15) / 16)); }

// Pairs [lo, hi) of rows, and `units` times 64 inputs from `from`. Two rows of a pair are `apart` rows from each other: 1, 32
// (within 64) or a whole half.
struct TtsPairs {
    const __half* W;
    int K, from, units, lo, hi, apart;
    __device__ __forceinline__ const __half* at(int pair, int second, int unit) const {
        const int row = (apart == 1 ? 2 * pair : apart == 32 ? pair + (pair & ~31) : pair) + second * apart;
        return W + (size_t)row * K + from + unit * 64;
    }
};
struct TtsQwenShares { TtsRows qkv, d, ffn, vocab, last; int cut; };
template <int B>
__device__ __forceinline__ TtsQwenShares tts_qwen_shares(int V) {
    constexpr int CUT = TtsQwenShape<B>::CUT, N = TTS_QWEN_D / 2;
    const int team = (int)gridDim.x / CUT, cut = (int)blockIdx.x / team, i = (int)blockIdx.x % team;
    const TtsRows words = tts_share((V + 15) / 16);  // whole groups of eight pairs
    return {tts_share(576), tts_share(N), tts_share(TTS_QWEN_FFN), {8 * words.lo, min(8 * words.hi, V / 2)},
            cut < CUT ? TtsRows{N * i / team, N * (i + 1) / team} : TtsRows{0, 0}, min(cut, CUT - 1)};
}
template <int B>
__device__ __forceinline__ TtsPairs tts_qwen_matrix(const TtsQwenLayer& L, const TtsQwenParams& p, const TtsQwenShares& own, int phase, bool tail) {
    constexpr int UNITS = TTS_QWEN_FFN / 64 / TtsQwenShape<B>::CUT;
    if (tail) return {p.head, TTS_QWEN_D, 0, TTS_QWEN_D / 64, own.vocab.lo, own.vocab.hi, 1};
    if (phase == 0) return {L.qkv, TTS_QWEN_D, 0, TTS_QWEN_D / 64, own.qkv.lo, own.qkv.hi, 32};
    if (phase == 2) return {L.out, TTS_QWEN_D, 0, TTS_QWEN_D / 64, own.d.lo, own.d.hi, 1};
    if (phase == 3) return {L.fc1, TTS_QWEN_D, 0, TTS_QWEN_D / 64, own.ffn.lo, own.ffn.hi, TTS_QWEN_FFN};
    return {L.fc2, TTS_QWEN_FFN, own.cut * UNITS * 64, UNITS, own.last.lo, own.last.hi, 1};
}

// The ninth warp. used[w] counts the bytes that warp w is done with, used[8] tells that the others have ended.
template <int B>
__device__ __forceinline__ void tts_qwen_ahead(const TtsQwenLayer* layers, const TtsQwenParams& p, const TtsQwenShares& own, int pos, volatile int* used) {
    const int lane = (int)threadIdx.x & 31, blocks = (int)gridDim.x, block = (int)blockIdx.x;
    int asked = 0;
    const auto room = [&] {
        for (;;) {
            int u = used[lane & 7];
            const int ended = __shfl_sync(0xffffffffu, (int)used[8], 0);
            u += __shfl_xor_sync(0xffffffffu, u, 1);
            u += __shfl_xor_sync(0xffffffffu, u, 2);
            u += __shfl_xor_sync(0xffffffffu, u, 4);
            u = __shfl_sync(0xffffffffu, u, 0);
            if (ended) return false;
            if (asked - u <= p.ahead) return true;
        }
    };
    const auto ask = [](const void* at) { asm volatile("prefetch.global.L2 [%0];" :: "l"(at)); };
    for (int t = 0; t < p.tokens; ++t)
        for (int l = 0; l <= p.layers; ++l) {
            const bool tail = l == p.layers;
            const TtsQwenLayer& L = layers[tail ? 0 : l];
            // The small ones, each line once on the whole card.
            const int line = block + blocks * lane;
            if (tail) { if (line < 28) ask(p.norm + line * 32); }
            else if (line < 28) ask(L.ln1 + line * 32);
            else if (line < 56) ask(L.ln2 + (line - 28) * 32);
            else if (line < 92 && L.bias) ask(L.bias + (line - 56) * 32);
#pragma unroll 1
            for (int phase = 0; phase < (tail ? 1 : 5); ++phase) {  // the sixth one has no weights
                if (phase == 1) {
                    const int keys = pos + t + 1, each = (keys + 15) / 16;
                    const TtsRows pieces = tts_qwen_pieces<B>(keys);
                    for (int i = pieces.lo; i < pieces.hi; ++i) {
                        if (!room()) return;
                        const int j = i % each * 16 + (lane & 15);
                        if (j < keys) ask((lane < 16 ? L.k : L.v) + ((size_t)(i / each) * p.cap + j) * 64);
                        asked += 4096;
                    }
                    continue;
                }
                // Eight pairs of rows and 128 inputs at a time, as the others load them. For a matrix with many rows every one
                // of them has its own eight pairs and goes through the inputs.
                const TtsPairs m = tts_qwen_matrix<B>(L, p, own, phase, tail);
                const int groups = tail || phase == 3 ? 8 : 1;
                for (int first = m.lo; first < m.hi; first += 8 * groups)
                    for (int unit = 0; unit < m.units; unit += 2)
                        for (int at = first; at < min(first + 8 * groups, m.hi); at += 8) {
                            if (!room()) return;
                            const int pair = at + (lane >> 2), half = lane & 1;
                            if (pair < m.hi && unit + half < m.units) ask(m.at(pair, (lane >> 1) & 1, unit + half));
                            asked += min(8, m.hi - at) * min(2, m.units - unit) * 256;
                        }
            }
        }
}

// The channels [from, from + K) of [B][stride] halves in shared memory. N loads of 16 bytes per thread are enough. All blocks
// read the same, so each begins at another place. Otherwise they wait for the same part of L2.
template <int B, int N>
__device__ __forceinline__ void tts_qwen_copy(const __half* a, int stride, int from, int K, __half* xs) {
    const int tid = (int)threadIdx.x, each = K / 8, all = B * each, turn = all * (int)blockIdx.x / (int)gridDim.x & ~31;
    const auto place = [&](int i) { const int e = tid + 256 * i + turn; return e < all ? e : e - all; };
    uint4 v[N];
    tts_each<N>([&](int i) {
        const int e = place(i);
        v[i] = tid + 256 * i < all ? *reinterpret_cast<const uint4*>(a + e / each * stride + from + e % each * 8) : make_uint4(0u, 0u, 0u, 0u);
    });
    tts_each<N>([&](int i) {
        if (tid + 256 * i < all) reinterpret_cast<uint4*>(xs)[place(i)] = v[i];
    });
}

// The normalised input of a matrix in shared memory, up to a factor per text: xs * factor = x * gain / rms(x). The blocks that
// wrote x left the products with the gains over the last root mean square (1 / scale), and their part of the new one.
template <int B>
__device__ __forceinline__ void tts_qwen_take(const TtsQwenParams& p, __half* xs, float* scale, float* factor) {
    constexpr int N = B <= 8 ? 1 : B / 8;
    const int tid = (int)threadIdx.x, each = ((int)gridDim.x + 3) / 4, all = B * each, turn = all * (int)blockIdx.x / (int)gridDim.x & ~7;
    float* sums = reinterpret_cast<float*>(xs + B * TTS_QWEN_D);
    float4 v[N];
    const auto place = [&](int e) { e += turn; return e < all ? e : e - all; };
    const auto load = [&](int from) {
        tts_each<N>([&](int i) {
            const int e = from + tid + 256 * i;
            v[i] = e < all ? reinterpret_cast<const float4*>(p.squares)[place(e)] : make_float4(0.f, 0.f, 0.f, 0.f);
        });
    };
    const auto keep = [&](int from) {
        tts_each<N>([&](int i) {
            const int e = from + tid + 256 * i;
            if (e < all) sums[place(e)] = (v[i].x + v[i].y) + (v[i].z + v[i].w);
        });
    };
    load(0);
    tts_qwen_copy<B, (B * 112 + 255) / 256>(p.ready, TTS_QWEN_D, 0, TTS_QWEN_D, xs);
    keep(0);
    for (int from = 256 * N; from < all; from += 256 * N) { load(from); keep(from); }
    TTS_MEET();
    // Eight lanes add up the parts of a text.
    const int b = tid >> 3;
    float sum = 0.0f;
    if (b < B)
        for (int j = tid & 7; j < each; j += 8) sum += sums[b * each + j];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (b < B && (tid & 7) == 0) {
        const float now = rsqrtf(sum * (1.0f / TTS_QWEN_D) + p.eps);
        factor[b] = now / scale[b];
        scale[b] = now;
    }
    TTS_MEET();
}

__device__ __forceinline__ void tts_qwen_mma(float* s, unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Adds 64 channels of the products of eight pairs of rows with the texts. Four lanes share 32 channels, in the same order
// on both sides. Up to eight texts are the side of eight of the instruction, more of them its side of sixteen.
template <int B>
__device__ __forceinline__ void tts_qwen_add(const uint4* u, const uint4* v, const __half* x, int stride, float* sums) {
    const int g = ((int)threadIdx.x & 31) >> 2;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if constexpr (B <= 8) {
            const unsigned int real = g < B ? 0xffffffffu : 0u;
            const uint4 t = *reinterpret_cast<const uint4*>(x + (g < B ? g : 0) * stride + 32 * j);
            tts_qwen_mma(sums, u[j].x, v[j].x, u[j].y, v[j].y, t.x & real, t.y & real);
            tts_qwen_mma(sums, u[j].z, v[j].z, u[j].w, v[j].w, t.z & real, t.w & real);
        } else {
#pragma unroll
            for (int s = 0; s < B / 16; ++s) {
                const uint4 t0 = *reinterpret_cast<const uint4*>(x + (16 * s + g) * stride + 32 * j);
                const uint4 t1 = *reinterpret_cast<const uint4*>(x + (16 * s + 8 + g) * stride + 32 * j);
                tts_qwen_mma(sums + 8 * s, t0.x, t1.x, t0.y, t1.y, u[j].x, u[j].y);
                tts_qwen_mma(sums + 8 * s, t0.z, t1.z, t0.w, t1.w, u[j].z, u[j].w);
                tts_qwen_mma(sums + 8 * s + 4, t0.x, t1.x, t0.y, t1.y, v[j].x, v[j].y);
                tts_qwen_mma(sums + 8 * s + 4, t0.z, t1.z, t0.w, t1.w, v[j].z, v[j].w);
            }
        }
    }
}
// Where the i-th pair of sums of a lane belongs: the pair of rows (of eight), the text, and the places of both sums.
struct TtsPlace { int pair, b, s0, s1; };
template <int B>
__device__ __forceinline__ TtsPlace tts_qwen_place(int lane, int i) {
    const int g = lane >> 2, c = lane & 3;
    if constexpr (B <= 8) return {g, 2 * c + i, i, i + 2};
    else return {2 * c + (i & 1), i / 4 * 16 + (i & 2) * 4 + g, i / 4 * 8 + (i & 3), i / 4 * 8 + (i & 3) + 4};
}

// S parts of 464 floats, of which `count` exist, become one: sums over e^top, the top and the mass. Then put(n, sum, top, mass)
// for each of the 448 channels.
template <int S, class Put>
__device__ __forceinline__ void tts_qwen_join(const float* parts, int count, const Put& put) {
    const int tid = (int)threadIdx.x;
    float value[2][S], high[2][S], total[2][S];
    tts_each<2>([&](int r) {
        const int n = tid + 256 * r;
        tts_each<S>([&](int j) {
            const bool real = n < 448 && j < count;
            const float* from = parts + j * TTS_QWEN_CUT;
            value[r][j] = real ? from[n] : 0.0f;
            high[r][j] = real ? from[448 + (n >> 6)] : -INFINITY;
            total[r][j] = real ? from[456 + (n >> 6)] : 0.0f;
        });
    });
    tts_each<2>([&](int r) {
        float peak = -INFINITY, sum = 0.0f, mass = 0.0f;
        tts_each<S>([&](int j) { peak = fmaxf(peak, high[r][j]); });
        tts_each<S>([&](int j) {
            const float w = high[r][j] == -INFINITY ? 0.0f : tf_ex2_ftz(high[r][j] - peak);
            sum += w * value[r][j];
            mass += w * total[r][j];
        });
        if (const int n = tid + 256 * r; n < 448) put(n, sum, peak, mass);
    });
}

// Seven heads of queries over the keys that they share. A block takes one part of the keys of a group. The last block of a
// group joins its parts, so nobody else reads them. Keys and values come to shared memory in rounds, the next ones while the
// present ones compute: with the memory as busy as it is, every wait for a load takes a microsecond.
template <int B>
__device__ __forceinline__ void tts_qwen_attend(const TtsQwenLayer& L, const TtsQwenParams& p, int keys, __half* smem, int* flag, volatile int* used) {
    constexpr int H = TTS_QWEN_HALF, ROUND = TTS_QWEN_KEYS;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, c = lane & 3, blocks = (int)gridDim.x, cuts = tts_qwen_cuts<B>(keys);
    const TtsRows pieces = tts_qwen_pieces<B>(keys);
    int owed = (pieces.hi - pieces.lo) * 4096;  // bytes that the ninth warp asked for in this phase
    __half *ks = smem, *vs = ks + ROUND * 64, *qs = vs + ROUND * 64;
    float *ws = reinterpret_cast<float*>(qs + 8 * 64) + warp * 17 * 8, *parts = reinterpret_cast<float*>(qs + 8 * 64) + 8 * 17 * 8;
#pragma unroll 1
    for (int a = (int)blockIdx.x; a < 2 * B * cuts; a += blocks) {
        const int group = a / cuts, b = group >> 1, first = keys * (a % cuts) / cuts, last = keys * (a % cuts + 1) / cuts;
        if (b >= p.c.rows) continue;  // a batch may be smaller than its kernel
        __half* to = p.att + b * TTS_QWEN_D + (group & 1) * (TTS_QWEN_D / 2);
        const size_t cache = (size_t)group * p.cap * 64;
        uint4 k[4], v[4];
        const auto load = [&](int from) {
            tts_each<4>([&](int i) {
                const int e = tid + 256 * i;
                const bool real = from + (e >> 3) < last;
                const size_t at = cache + (size_t)from * 64 + e * 8;
                k[i] = real ? *reinterpret_cast<const uint4*>(L.k + at) : make_uint4(0u, 0u, 0u, 0u);
                v[i] = real ? *reinterpret_cast<const uint4*>(L.v + at) : make_uint4(0u, 0u, 0u, 0u);
            });
        };
        load(first);
        if (tid < H * 16) {
            const float4 q = reinterpret_cast<const float4*>(p.q + b * TTS_QWEN_D + (group & 1) * (TTS_QWEN_D / 2))[tid];
            reinterpret_cast<uint2*>(qs)[tid] = tts_pack(q);
        }
        float2 sum[H], top = make_float2(-INFINITY, -INFINITY), mass = make_float2(0.f, 0.f);  // a lane has two channels, and two heads
        tts_each<H>([&](int i) { sum[i] = make_float2(0.f, 0.f); });
#pragma unroll 1
        for (int from = first; from < last; from += ROUND) {
            tts_each<4>([&](int i) {
                reinterpret_cast<uint4*>(ks)[tid + 256 * i] = k[i];
                reinterpret_cast<uint4*>(vs)[tid + 256 * i] = v[i];
            });
            TTS_MEET();
            if (from + ROUND < last) load(from + ROUND);
            // Scores of sixteen keys: those of the places g and g + 8 for the heads 2 c and 2 c + 1.
            const int place = warp * 16 + g, j = from + place;
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint4 lo[2], hi[2];
            tts_each<2>([&](int i) {
                lo[i] = *reinterpret_cast<const uint4*>(ks + place * 64 + c * 8 + 32 * i);
                hi[i] = *reinterpret_cast<const uint4*>(ks + (place + 8) * 64 + c * 8 + 32 * i);
            });
            tts_qwen_add<8>(lo, hi, qs + c * 8, 64, s);
            const auto seen = [&](int at) { return at < last && (!p.mask || at >= p.mask_len || p.mask[b * p.mask_len + at]); };
            const bool real0 = seen(j), real1 = seen(j + 8);
            tts_each<4>([&](int i) { s[i] = (i < 2 ? real0 : real1) ? s[i] * (0.125f * 1.4426950408889634f) : -INFINITY; });
            float2 peak = make_float2(fmaxf(s[0], s[2]), fmaxf(s[1], s[3]));
#pragma unroll
            for (int off = 4; off < 32; off <<= 1) {
                peak.x = fmaxf(peak.x, __shfl_xor_sync(0xffffffffu, peak.x, off));
                peak.y = fmaxf(peak.y, __shfl_xor_sync(0xffffffffu, peak.y, off));
            }
            peak = make_float2(fmaxf(peak.x, top.x), fmaxf(peak.y, top.y));
            const float2 decay = make_float2(peak.x == top.x ? 1.0f : tf_ex2_ftz(top.x - peak.x), peak.y == top.y ? 1.0f : tf_ex2_ftz(top.y - peak.y));
            top = peak;
            tts_each<4>([&](int i) { s[i] = s[i] == -INFINITY ? 0.0f : tf_ex2_ftz(s[i] - (i & 1 ? peak.y : peak.x)); });
            mass = make_float2(mass.x * decay.x + s[0] + s[2], mass.y * decay.y + s[1] + s[3]);
            reinterpret_cast<float2*>(ws)[g * 4 + c] = make_float2(s[0], s[1]);
            reinterpret_cast<float2*>(ws)[(g + 8) * 4 + c] = make_float2(s[2], s[3]);
            if (g == 0) reinterpret_cast<float2*>(ws)[16 * 4 + c] = decay;
            __syncwarp();
            // The values with these weights.
            tts_each<H>([&](int i) { const float d = ws[16 * 8 + i]; sum[i] = make_float2(sum[i].x * d, sum[i].y * d); });
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const float2 x = __half22float2(reinterpret_cast<const __half2*>(vs)[(warp * 16 + i) * 32 + lane]);
                const float4 w0 = reinterpret_cast<const float4*>(ws)[2 * i], w1 = reinterpret_cast<const float4*>(ws)[2 * i + 1];
                const float w[H] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z};
                tts_each<H>([&](int h) { sum[h] = make_float2(fmaf(w[h], x.x, sum[h].x), fmaf(w[h], x.y, sum[h].y)); });
            }
            TTS_MEET();
            if (tid == 0) {  // in equal parts to the last round
                const int part = owed / ((last - from + ROUND - 1) / ROUND);
                used[0] = used[0] + part;
                owed -= part;
            }
        }
        // First the warps, then the parts.
        float* mine = parts + warp * TTS_QWEN_CUT;
        tts_each<H>([&](int i) { reinterpret_cast<float2*>(mine)[i * 32 + lane] = sum[i]; });
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            mass.x += __shfl_xor_sync(0xffffffffu, mass.x, off);
            mass.y += __shfl_xor_sync(0xffffffffu, mass.y, off);
        }
        if (g == 0) {
            reinterpret_cast<float2*>(mine + 448)[c] = top;
            reinterpret_cast<float2*>(mine + 456)[c] = mass;
        }
        TTS_MEET();
        const auto finish = [&](int n, float sum, float, float mass) { to[n] = __float2half_rn(mass > 0.0f ? sum / mass : 0.0f); };
        if (cuts == 1) {
            tts_qwen_join<8>(parts, 8, finish);
            TTS_MEET();
            continue;
        }
        float* left = p.part + (size_t)a * TTS_QWEN_CUT;
        tts_qwen_join<8>(parts, 8, [&](int n, float sum, float peak, float mass) {
            left[n] = sum;
            if ((n & 63) == 0) { left[448 + (n >> 6)] = peak; left[456 + (n >> 6)] = mass; }
        });
        TTS_MEET();
        if (tid == 0) {
            __threadfence();
            flag[0] = atomicAdd(p.met + group, 1u) + 1u == (unsigned int)cuts;
            __threadfence();
            if (flag[0]) p.met[group] = 0u;
        }
        TTS_MEET();
        if (flag[0]) tts_qwen_join<4>(p.part + (size_t)group * cuts * TTS_QWEN_CUT, cuts, finish);
        TTS_MEET();
    }
    if (tid == 0) used[0] = used[0] + owed;
}

// The first states of the rows for their last tokens.
template <int B>
__device__ __forceinline__ void tts_qwen_enter(const TtsState* st, const TtsQwenParams& p, const float* gain, float* scale, float* red, int* at) {
    const int tid = (int)threadIdx.x, k = tid * 4, blocks = (int)gridDim.x, stride = (blocks + 3) / 4 * 4;
    float* mine = p.squares + blockIdx.x;
    if (tid < B) {
        scale[tid] = 1.0f;
        mine[tid * stride] = 0.0f;
    }
#pragma unroll 1
    for (int b = (int)blockIdx.x; b < p.c.rows; b += blocks) {
        if (tid == 0) at[0] = st->cur[b];
        TTS_MEET();
        float square = 0.0f;
        if (k < TTS_QWEN_D) {
            const float4 v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(p.embed + (size_t)at[0] * TTS_QWEN_D + k)), g = *reinterpret_cast<const float4*>(gain + k);
            *reinterpret_cast<float4*>(p.x + b * TTS_QWEN_D + k) = v;
            *reinterpret_cast<uint2*>(p.ready + b * TTS_QWEN_D + k) = tts_pack(make_float4(v.x * g.x, v.y * g.y, v.z * g.z, v.w * g.w));
            square = tf_dot4(v, v);
        }
        square = tts_block_sum(square, red);
        if (tid == 0) mine[b * stride] = square;
        TTS_MEET();
    }
}

template <int B>
__device__ __forceinline__ void tts_qwen_steps_impl(TtsState* st, const TtsQwenTable* table, const TtsQwenParams& p) {
    using Shape = TtsQwenShape<B>;
    constexpr int SUMS = Shape::SUMS, PAIRS = Shape::PAIRS, BEST = B <= 8 ? 2 : B / 8;  // BEST: texts that a lane sees in the head
    extern __shared__ __align__(16) __half smem[];  // the input of a matrix, or what the warps leave of the attention
    __shared__ __align__(16) float part[256 * SUMS];
    __shared__ float scale[B], factor[B], mass[2 * B];
    __shared__ __align__(16) TtsQwenLayer layers[TTS_QWEN_LAYERS];
    __shared__ float turn[32];
    __shared__ volatile int used[9];
    __shared__ TtsQwenShares own;
    __shared__ float red[8];
    __shared__ int redi[8];
    if (st->done) return;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, c = (lane & 3) * 8, blocks = (int)gridDim.x, block = (int)blockIdx.x;
    int pos = st->pos, step = st->step;
    // The table in shared memory: between two uses a token has pushed it out of the caches.
    for (int i = tid; i < p.layers * (int)(sizeof(TtsQwenLayer) / 8); i += 288)
        reinterpret_cast<unsigned long long*>(layers)[i] = reinterpret_cast<const unsigned long long*>(table->layers)[i];
    if (tid < 32) turn[tid] = table->turn[tid];
    if (tid < 9) used[tid] = 0;
    if (tid == 0) own = tts_qwen_shares<B>(p.c.stride);  // registers are short
    if (tid < 2 * B) mass[tid] = 0.0f;
    __syncthreads();
    if (warp == 8) {
        tts_qwen_ahead<B>(layers, p, own, pos, used);
        return;
    }
    bool done = false;
    unsigned int target = 0;
    tts_qwen_enter<B>(st, p, layers[0].ln1, scale, red, redi);
    tts_grid_sync(&st->arrived, target);
#pragma unroll 1
    for (int t = 0; t < p.tokens && !done; ++t) {
        const int ban = step < p.c.min_new ? p.c.eos : -1;
        // Phases of a layer: queries, keys and values; attention; its output; the two matrices of the MLP; the sum of the parts
        // of the last one. The head comes at the end, as the first phase of a layer behind the others. All matrices go
        // through the same instructions, which must fit in the instruction cache.
#pragma unroll 1
        for (int l = 0; l <= p.layers; ++l) {
            const bool tail = l == p.layers;
            const TtsQwenLayer& L = layers[tail ? 0 : l];
#pragma unroll 1
            for (int phase = 0; phase < (tail ? 1 : Shape::PHASES); ++phase) {
                float top[BEST];
                int at[BEST];
#pragma unroll
                for (int i = 0; i < BEST; ++i) { top[i] = -INFINITY; at[i] = 0x7fffffff; }
                if (phase == 1) {
                    tts_qwen_attend<B>(L, p, pos + 1, smem, redi, used);
                } else {
                    TtsPairs m = tts_qwen_matrix<B>(L, p, own, phase, tail);
                    if (phase == 5) { m.lo = own.d.lo; m.hi = own.d.hi; m.units = 0; }
                    // Many pairs of rows: a warp takes eight and all their inputs. Few of them: the warps share the inputs.
                    const bool many = tail || phase == 3, add = phase == 2 || phase == Shape::PHASES - 1;
                    TtsPlace mine = {0, B, 0, 0};
                    if (warp < PAIRS) mine = tts_qwen_place<B>(lane, warp);
                    // What this lane adds to. The next norm needs the new states times its gains, and their squares.
                    const float* gain = phase == 2 ? L.ln2 : l + 1 < p.layers ? layers[l + 1 < p.layers ? l + 1 : 0].ln1 : p.norm;
                    float2 old = make_float2(0.f, 0.f), g = old;
                    const auto before = [&](int first) {
                        if (const int pair = first + mine.pair; mine.b < B && pair < m.hi) {
                            old = *reinterpret_cast<const float2*>(p.x + mine.b * TTS_QWEN_D + 2 * pair);
                            g = *reinterpret_cast<const float2*>(gain + 2 * pair);
                        }
                    };
                    const auto after = [&](int first, float v0, float v1) {
                        float square = 0.0f;
                        if (const int pair = first + mine.pair; mine.b < B && pair < m.hi) {
                            v0 += old.x;
                            v1 += old.y;
                            *reinterpret_cast<float2*>(p.x + mine.b * TTS_QWEN_D + 2 * pair) = make_float2(v0, v1);
                            *reinterpret_cast<__half2*>(p.ready + mine.b * TTS_QWEN_D + 2 * pair) = __floats2half2_rn(v0 * g.x * scale[mine.b], v1 * g.y * scale[mine.b]);
                            square = v0 * v0 + v1 * v1;
                        }
                        if constexpr (B <= 8) {
                            square += __shfl_xor_sync(0xffffffffu, square, 4);
                            square += __shfl_xor_sync(0xffffffffu, square, 8);
                            square += __shfl_xor_sync(0xffffffffu, square, 16);
                            if (lane < 4 && mine.b < B) mass[mine.b] += square;
                        } else {
                            square += __shfl_xor_sync(0xffffffffu, square, 1);
                            square += __shfl_xor_sync(0xffffffffu, square, 2);
                            if ((lane & 3) == 0 && mine.b < B) mass[(warp & 1) * B + mine.b] += square;
                        }
                    };
                    const auto load = [&](int first, int unit, uint4* u, uint4* v) {
                        const int pair = first + (lane >> 2);
                        if (pair < m.hi) {
                            const __half *w0 = m.at(pair, 0, unit) + c, *w1 = m.at(pair, 1, unit) + c;
#pragma unroll
                            for (int j = 0; j < 2; ++j) u[j] = tf_ld_cs_u4(w0 + 32 * j);
#pragma unroll
                            for (int j = 0; j < 2; ++j) v[j] = tf_ld_cs_u4(w1 + 32 * j);
                        } else {
#pragma unroll
                            for (int j = 0; j < 2; ++j) u[j] = v[j] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    };
                    // The first weights come together with the inputs.
                    const int start = many ? 0 : warp, across = many ? 64 : 8;
                    int first = m.lo + (many ? 8 * warp : 0);
                    uint4 u[2], v[2];
                    if (first < m.hi && start < m.units) load(first, start, u, v);
                    const bool early = add && m.hi - m.lo <= 8;
                    if (early) before(m.lo);
                    if (phase == 2) tts_qwen_copy<B, (B * 112 + 255) / 256>(p.att, TTS_QWEN_D, 0, TTS_QWEN_D, smem);
                    else if (phase == 4) tts_qwen_copy<B, (B * TTS_QWEN_FFN / Shape::CUT / 8 + 255) / 256>(p.act, TTS_QWEN_FFN, m.from, m.units * 64, smem);
                    else if (phase != 5) tts_qwen_take<B>(p, smem, scale, factor);
                    TTS_MEET();
                    const int stride = phase == 4 ? m.units * 64 : TTS_QWEN_D;
#pragma unroll 1
                    for (; first < m.hi; first += across) {
                        if (add && !early) before(first);
                        if (Shape::CUT > 1 && phase == 5) {
                            float2 v[Shape::CUT];
                            const bool real = mine.b < B && first + mine.pair < m.hi;
                            tts_each<Shape::CUT>([&](int i) {
                                v[i] = real ? *reinterpret_cast<const float2*>(p.rest + (i * B + mine.b) * TTS_QWEN_D + 2 * (first + mine.pair)) : make_float2(0.f, 0.f);
                            });
                            float2 sum = v[0];
                            tts_each<Shape::CUT - 1>([&](int i) { sum.x += v[i + 1].x; sum.y += v[i + 1].y; });
                            after(first, sum.x, sum.y);
                            TTS_MEET();
                            continue;
                        }
                        float sums[SUMS];
#pragma unroll
                        for (int i = 0; i < SUMS; ++i) sums[i] = 0.0f;
                        int unit = start;
#pragma unroll 1
                        while (unit < m.units) {
                            const int next = unit + (many ? 1 : 8);
                            uint4 u1[2], v1[2];
                            if (next < m.units) load(first, next, u1, v1);
                            tts_qwen_add<B>(u, v, smem + unit * 64 + c, stride, sums);
                            if (lane == 0) used[warp] = used[warp] + min(8, m.hi - first) * 256;
                            unit = next;
#pragma unroll
                            for (int j = 0; j < 2; ++j) { u[j] = u1[j]; v[j] = v1[j]; }
                        }
                        if (first + across < m.hi && start < m.units) load(first + across, start, u, v);
                        if (many) {
                            const auto text = [&](int i) { return B <= 8 ? 2 * (lane & 3) + i : (i >> 1) * 16 + (i & 1) * 8 + (lane >> 2); };
                            unsigned int marks[BEST];  // of the sixteen tokens, for the texts of this lane
                            tts_each<BEST>([&](int i) { marks[i] = 0u; });
                            if (tail && p.seen)
                                tts_each<BEST>([&](int i) {
                                    if (text(i) < p.c.rows) marks[i] = reinterpret_cast<const unsigned short*>(p.seen + text(i) * TTS_MARKS(p.c.V))[min(first >> 3, p.groups - 1)];
                                });
#pragma unroll
                            for (int i = 0; i < PAIRS; ++i) {
                                const TtsPlace o = tts_qwen_place<B>(lane, i);
                                const int pair = first + o.pair;
                                if (pair >= m.hi || o.b >= B) continue;
                                const float v0 = sums[o.s0] * factor[o.b], v1 = sums[o.s1] * factor[o.b];
                                if (!tail) {
                                    p.act[o.b * TTS_QWEN_FFN + pair] = __float2half_rn(tf_siluf(v0) * v1);
                                    continue;
                                }
                                if (p.write) *reinterpret_cast<float2*>(p.logits + (size_t)o.b * p.c.stride + 2 * pair) = make_float2(v0, v1);
                                if (!p.greedy) continue;
                                const int e = B <= 8 ? i : i >> 1;
                                const auto better = [&](float value, int id) {
                                    if (id >= p.c.V || id == ban) return;
                                    value = tts_penalised(value, marks[e] >> (id & 15) & 1u, p.c);
                                    if (value > top[e] || (value == top[e] && id < at[e])) { top[e] = value; at[e] = id; }
                                };
                                better(v0, 2 * pair);
                                better(v1, 2 * pair + 1);
                            }
                            // The largest of the sixteen tokens after the rules. A lane has some of them for each of its texts.
                            if (tail && p.few)
                                tts_each<BEST>([&](int e) {
                                    float v = -INFINITY;
                                    tts_each<PAIRS / BEST>([&](int n) {
                                        const TtsPlace o = tts_qwen_place<B>(lane, e * (PAIRS / BEST) + n);
                                        const int id = 2 * (first + o.pair);
                                        if (id < p.c.V && id != ban) v = fmaxf(v, tts_penalised(sums[o.s0] * factor[o.b], marks[e] >> (id & 15) & 1u, p.c));
                                        if (id + 1 < p.c.V && id + 1 != ban) v = fmaxf(v, tts_penalised(sums[o.s1] * factor[o.b], marks[e] >> (id & 15) & 2u, p.c));
                                    });
#pragma unroll
                                    for (int off = B <= 8 ? 16 : 2; off >= (B <= 8 ? 4 : 1); off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
                                    if ((B <= 8 ? lane < 4 : (lane & 3) == 0) && text(e) < p.c.rows && first >> 3 < p.groups) p.tops[(size_t)text(e) * p.groups + (first >> 3)] = v;
                                });
                            continue;
                        }
#pragma unroll
                        for (int i = 0; i < SUMS; ++i) part[tid * SUMS + i] = sums[i];
                        TTS_MEET();
                        float v0 = 0.0f, v1 = 0.0f;
                        if (mine.b < B)
#pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                v0 += part[(w * 32 + lane) * SUMS + mine.s0];
                                v1 += part[(w * 32 + lane) * SUMS + mine.s1];
                            }
                        if (add) after(first, v0, v1);
                        else if (const int pair = first + mine.pair; mine.b < B && pair < m.hi) {
                            if (phase == 4) *reinterpret_cast<float2*>(p.rest + (own.cut * B + mine.b) * TTS_QWEN_D + 2 * pair) = make_float2(v0, v1);
                            else {
                                const int slot = pair >> 5, e = pair & 31;
                                v0 *= factor[mine.b];
                                v1 *= factor[mine.b];
                                if (L.bias) { v0 += L.bias[slot * 64 + e]; v1 += L.bias[slot * 64 + e + 32]; }
                                if (slot < 16) {
                                    float s, co;
                                    sincospif((float)max(0, pos - (p.left && mine.b < p.c.rows ? p.left[mine.b] : 0)) * turn[e], &s, &co);
                                    const float r = fmaf(v0, co, -v1 * s);
                                    v1 = fmaf(v1, co, v0 * s);
                                    v0 = r;
                                }
                                if (slot < 14) {
                                    p.q[mine.b * TTS_QWEN_D + slot * 64 + e] = v0;
                                    p.q[mine.b * TTS_QWEN_D + slot * 64 + e + 32] = v1;
                                } else {
                                    __half* to = (slot < 16 ? L.k : L.v) + ((size_t)(mine.b * 2 + (slot & 1)) * p.cap + pos) * 64 + e;
                                    to[0] = __float2half_rn(v0);
                                    to[32] = __float2half_rn(v1);
                                }
                            }
                        }
                        TTS_MEET();
                    }
                    if (add && tid < B) {
                        p.squares[tid * ((blocks + 3) / 4 * 4) + block] = B <= 8 ? mass[tid] : mass[tid] + mass[B + tid];
                        mass[tid] = mass[B + tid] = 0.0f;
                    }
                }
                if (tail && p.greedy) {
                    // The best of the lanes that see the same text, then of the warps.
                    TTS_MEET();
#pragma unroll
                    for (int i = 0; i < BEST; ++i) {
#pragma unroll
                        for (int off = B <= 8 ? 16 : 2; off >= (B <= 8 ? 4 : 1); off >>= 1) {
                            const float ov = __shfl_xor_sync(0xffffffffu, top[i], off);
                            const int oi = __shfl_xor_sync(0xffffffffu, at[i], off);
                            if (ov > top[i] || (ov == top[i] && oi < at[i])) { top[i] = ov; at[i] = oi; }
                        }
                        const int b = B <= 8 ? 2 * (lane & 3) + i : (i >> 1) * 16 + (i & 1) * 8 + (lane >> 2);
                        if (B <= 8 ? lane < 4 : (lane & 3) == 0)
                            if (b < B) reinterpret_cast<float2*>(part)[warp * B + b] = make_float2(top[i], __int_as_float(at[i]));
                    }
                    TTS_MEET();
                    if (tid < B) {
                        float2 e = reinterpret_cast<const float2*>(part)[tid];
#pragma unroll
                        for (int w = 1; w < 8; ++w) {
                            const float2 o = reinterpret_cast<const float2*>(part)[w * B + tid];
                            if (o.x > e.x || (o.x == e.x && __float_as_int(o.y) < __float_as_int(e.y))) e = o;
                        }
                        p.best[tid * blocks + block] = e;
                    }
                }
                tts_grid_sync(&st->arrived, target);
            }
        }

#pragma unroll 1
        for (int row = block; row < p.c.rows; row += blocks) {
            unsigned int* seen = p.seen ? p.seen + (size_t)row * TTS_MARKS(p.c.V) : nullptr;
            int choice;
            if (p.greedy) {
                float value = -INFINITY;
                int id = 0x7fffffff;
                if (tid < blocks) {
                    const float2 e = p.best[row * blocks + tid];
                    value = e.x;
                    id = __float_as_int(e.y);
                }
                tts_block_best(value, id, red, redi);
                choice = id < p.c.V ? id : 0;
            } else {
                const float* e = p.draws ? p.draws + ((size_t)(step % p.c.draw_rows) * p.c.rows + row) * p.c.V : nullptr;
                const float* logits = p.logits + (size_t)row * p.c.stride;
                choice = p.few ? tts_choose_few(logits, p.tops + (size_t)row * p.groups, e, seen, p.c, step, reinterpret_cast<float*>(smem), red, redi) : -1;
                if (choice < 0) choice = tts_choose(logits, e, seen, p.c, step, red, redi);
            }
            TTS_MEET();
            if (tid == 0) tts_commit(st, p.hist, seen, p.c, row, step, choice);
            TTS_MEET();
        }
        tts_qwen_enter<B>(st, p, layers[0].ln1, scale, red, redi);
        tts_grid_sync(&st->arrived, target);
        ++pos;
        ++step;
        if (p.c.eos >= 0) {
            int left = 0;
            for (int b = 0; b < p.c.rows; ++b) left += !st->ended[b];
            done = left == 0;
        }
    }
    TTS_MEET();
    if (tid != 0) return;
    used[8] = 1;
    if (block == 0) {
        st->pos = pos;
        st->step = step;
        st->done = done;
        __threadfence();
    }
    atomicInc(&st->arrived, target + gridDim.x - 1);
}

#define TTS_QWEN_ARGS TtsState* st, const TtsQwenTable* table, TtsQwenParams p
extern "C" __global__ void __launch_bounds__(288, 1) tts_qwen_steps_1(TTS_QWEN_ARGS) { tts_qwen_steps_impl<1>(st, table, p); }
extern "C" __global__ void __launch_bounds__(288, 1) tts_qwen_steps_2(TTS_QWEN_ARGS) { tts_qwen_steps_impl<2>(st, table, p); }
extern "C" __global__ void __launch_bounds__(288, 1) tts_qwen_steps_4(TTS_QWEN_ARGS) { tts_qwen_steps_impl<4>(st, table, p); }
extern "C" __global__ void __launch_bounds__(288, 1) tts_qwen_steps_8(TTS_QWEN_ARGS) { tts_qwen_steps_impl<8>(st, table, p); }
extern "C" __global__ void __launch_bounds__(288, 1) tts_qwen_steps_16(TTS_QWEN_ARGS) { tts_qwen_steps_impl<16>(st, table, p); }
extern "C" __global__ void __launch_bounds__(288, 1) tts_qwen_steps_32(TTS_QWEN_ARGS) { tts_qwen_steps_impl<32>(st, table, p); }
#endif  // __CUDA_ARCH__ >= 800
