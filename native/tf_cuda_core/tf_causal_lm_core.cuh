// SPDX-License-Identifier: MIT
// Shared Bare-CUDA Causal RoPE GQA Transformer Core (tf_causal_lm_core.cuh)
// Reused across Voxtral (Pkg 5), TimesFM 2.5 & Kronos (Pkg 6),
// LLM-Codec TTS Qwen3-TTS / XTTS-v2 / OmniVoice (Pkg 9), and MusicGen (Pkg 13).
#pragma once

#include "tf_cuda_common.cuh"

struct ClmNormParams { int M, D, is_rms, has_bias; float eps; };
struct ClmQkvRopeParams {
    int B, S, H, H_kv, Dh, max_steps, step_offset;
    int has_bias, has_qk_norm, has_rope, rotary_dim;
    float rope_theta, eps;
};
struct ClmAttnParams {
    int B, S_q, S_k, H, H_kv, Dh, kv_max_steps, step_offset, is_causal, window;
    float scale, softcap;
};
struct ClmResNormParams { int M, D, is_rms, has_bias, do_ln; float eps; };
struct ClmActParams     { int M, N, act_type, is_gated, has_bias; };
struct ClmSampleParams  { int B, V, top_k; float temperature, top_p; uint32_t seed; };

extern "C" __global__ void clm_norm_f32_to_f16(
    float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y_f16,
    int write_f32,
    ClmNormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    if ((p.D & 3) != 0) {
        float* xr = x + (size_t)row * p.D;
        __half* yr = y_f16 ? (y_f16 + (size_t)row * p.D) : nullptr;
        float sum = 0.0f, sum2 = 0.0f;
        for (int i = tid; i < p.D; i += tpg) {
            float v = xr[i];
            if (!p.is_rms) sum += v;
            sum2 += v * v;
        }
        __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
        sum = tf_warp_sum(sum); sum2 = tf_warp_sum(sum2);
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
        for (int i = tid; i < p.D; i += tpg) {
            float o = (xr[i] - mean) * inv * w[i] + ((p.has_bias && b) ? b[i] : 0.0f);
            if (write_f32) xr[i] = o;
            if (yr) yr[i] = __float2half(o);
        }
        return;
    }
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* x4 = reinterpret_cast<float4*>(x) + base4;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = (p.has_bias && b) ? reinterpret_cast<const float4*>(b) : nullptr;
    uint2* y4 = y_f16 ? (reinterpret_cast<uint2*>(y_f16) + base4) : nullptr;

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
    sum = tf_warp_sum(sum); sum2 = tf_warp_sum(sum2);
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
        if (y4) y4[i] = tf_pack_float4_u2(o);
    }
}

// Fused QKV bias + optional QK RMSNorm + 1D RoPE + KV Cache Scatter!
// Grid: (B * S, H + 2 * H_kv, 1), Block: (32, 1, 1) — 1 warp per (token, head)
extern "C" __global__ void clm_qkv_rope_scatter_f16(
    __half* __restrict__ QKV,         // [B*S, (H + 2*H_kv)*Dh]
    const float* __restrict__ qkv_b,  // optional
    const float* __restrict__ q_nw,   // optional [Dh]
    const float* __restrict__ k_nw,   // optional [Dh]
    __half* __restrict__ k_cache,     // [B, H_kv, max_steps, Dh]
    __half* __restrict__ v_cache,     // [B, H_kv, max_steps, Dh]
    ClmQkvRopeParams p)
{
    int bs = (int)blockIdx.x;
    int head_slot = (int)blockIdx.y;
    int total_slots = p.H + 2 * p.H_kv;
    if (bs >= p.B * p.S || head_slot >= total_slots) return;

    int b = bs / p.S;
    int s = bs - b * p.S;
    int pos = p.step_offset + s;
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
        for (int d = lane; d < half_r; d += 32) {
            float freq = 1.0f / powf(p.rope_theta, (2.0f * (float)d) / (float)p.rotary_dim);
            float ang = (float)pos * freq;
            float c, sn;
            __sincosf(ang, &sn, &c);
            float x0 = buf[d], x1 = buf[d + half_r];
            buf[d]          = x0 * c - x1 * sn;
            buf[d + half_r] = x1 * c + x0 * sn;
        }
        __syncwarp();
    }

    if (is_q) {
        for (int d = lane; d < p.Dh; d += 32) ptr[d] = __float2half(buf[d]);
    } else if (is_k) {
        int hk = head_slot - p.H;
        __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    } else if (is_v) {
        int hv = head_slot - p.H - p.H_kv;
        __half* dst = v_cache + (((size_t)b * p.H_kv + hv) * p.max_steps + pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    }
}

// GPU-step-indexed variant of clm_qkv_rope_scatter_f16 for CUDA-Graph-captured decode!
extern "C" __global__ void clm_qkv_rope_scatter_step_f16(
    __half* __restrict__ QKV,
    const float* __restrict__ qkv_b,
    const float* __restrict__ q_nw,
    const float* __restrict__ k_nw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ d_step,
    ClmQkvRopeParams p)
{
    int bs = (int)blockIdx.x;
    int head_slot = (int)blockIdx.y;
    int total_slots = p.H + 2 * p.H_kv;
    if (bs >= p.B * p.S || head_slot >= total_slots) return;

    int b = bs / p.S;
    int s = bs - b * p.S;
    int pos = (d_step ? *d_step : p.step_offset) + s;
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
        for (int d = lane; d < half_r; d += 32) {
            float freq = 1.0f / powf(p.rope_theta, (2.0f * (float)d) / (float)p.rotary_dim);
            float ang = (float)pos * freq;
            float c, sn;
            __sincosf(ang, &sn, &c);
            float x0 = buf[d], x1 = buf[d + half_r];
            buf[d]          = x0 * c - x1 * sn;
            buf[d + half_r] = x1 * c + x0 * sn;
        }
        __syncwarp();
    }

    if (is_q) {
        for (int d = lane; d < p.Dh; d += 32) ptr[d] = __float2half(buf[d]);
    } else if (is_k) {
        int hk = head_slot - p.H;
        __half* dst = k_cache + (((size_t)b * p.H_kv + hk) * p.max_steps + pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    } else if (is_v) {
        int hv = head_slot - p.H - p.H_kv;
        __half* dst = v_cache + (((size_t)b * p.H_kv + hv) * p.max_steps + pos) * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(buf[d]);
    }
}

// High-Bandwidth FP16 NT GEMV (M <= 4) for causal LM decode: 2 rows/warp x 4 warps = 8 rows/block
extern "C" __global__ void clm_gemv_f16_f16(
    const __half* __restrict__ X, const __half* __restrict__ W,
    const float* __restrict__ bias, __half* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    tf_gemv_f16_nt_impl<false>(X, W, bias, Y, M, N, K, has_beta, act);
}

extern "C" __global__ void clm_gemv_f16_f32(
    const __half* __restrict__ X, const __half* __restrict__ W,
    const float* __restrict__ bias, float* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    tf_gemv_f16_nt_impl<true>(X, W, bias, Y, M, N, K, has_beta, act);
}

extern "C" __global__ void clm_gemv_swiglu_f16(
    const __half* __restrict__ X, const __half* __restrict__ W,
    __half* __restrict__ Y, int M, int N, int K)
{
    tf_gemv_swiglu_f16_nt_impl(X, W, Y, M, N, K);
}

// High-Speed 4-Warp Split-KV Register-Resident GQA Decode Attention (S_q small / decode)!
// Supports static p.step_offset OR GPU-side const int* d_step (CUDA Graph capturable!).
// Grid: (S_q, H, B), Block: (128, 1, 1) — 4 warps split KV cache, zero SMEM inside KV loop!
extern "C" __global__ void clm_gqa_decode_f16(
    const __half* __restrict__ QKV,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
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
    __half* dst      = Out + ((size_t)b * p.S_q + q_idx) * (p.H * p.Dh) + h * p.Dh;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_log2 = (p.softcap > 0.0f) ? p.scale : (p.scale * LOG2E);

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4 * 256];

    if (p.Dh == 64) {
        // 32 lanes x 2 halfs = 128B full coalesced cache line per token! 100% register-resident!
        uint32_t qu = *reinterpret_cast<const uint32_t*>(qr + lane * 2);
        float2 qf = __half22float2(*reinterpret_cast<const __half2*>(&qu));
        float q0 = qf.x * sc_log2, q1 = qf.y * sc_log2;
        float a0 = 0.0f, a1 = 0.0f;
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = k_start + warp; k < k_end; k += 4) {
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
            float inv = 1.0f / fmaxf(l_all, 1e-20f);
            *reinterpret_cast<uint32_t*>(dst + lane * 2) = tf_pack_f32x2_to_f16x2(o0 * inv, o1 * inv);
        }
        return;
    }

    if (p.Dh == 128) {
        // 32 lanes x 4 halfs (uint2 = 8B) = 256B coalesced per token!
        float4 qf = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(qr + lane * 4));
        qf.x *= sc_log2; qf.y *= sc_log2; qf.z *= sc_log2; qf.w *= sc_log2;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k = k_start + warp; k < k_end; k += 4) {
            float4 kf = tf_unpack_half4_u2(tf_ld_cs_u2(kh + (size_t)k * 128 + lane * 4));
            float dp = tf_warp_sum(tf_dot4(qf, kf));
            if (p.softcap > 0.0f) dp = p.softcap * tf_tanhf(dp / p.softcap) * LOG2E;
            float m_new = fmaxf(m_i, dp);
            float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
            float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
            l_i = l_i * alpha + w;
            m_i = m_new;
            float4 vf = tf_unpack_half4_u2(tf_ld_cs_u2(vh + (size_t)k * 128 + lane * 4));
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
            *reinterpret_cast<uint2*>(dst + lane * 4) = tf_pack_float4_u2(out);
        }
        return;
    }

    // General Dh <= 256 register-resident 4-warp split-KV path
    float rq[8], acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = lane + j * 32;
        rq[j] = (d < p.Dh) ? (__half2float(qr[d]) * sc_log2) : 0.0f;
        acc[j] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = k_start + warp; k < k_end; k += 4) {
        const __half* kr = kh + (size_t)k * p.Dh;
        float dp = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < p.Dh) dp = fmaf(rq[j], __half2float(kr[d]), dp);
        }
        dp = tf_warp_sum(dp);
        if (p.softcap > 0.0f) dp = p.softcap * tf_tanhf(dp / p.softcap) * LOG2E;
        float m_new = fmaxf(m_i, dp);
        float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(fmaxf(m_i - m_new, -115.0f));
        float w = tf_ex2_ftz(fmaxf(dp - m_new, -115.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vr = vh + (size_t)k * p.Dh;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < p.Dh) acc[j] = fmaf(w, __half2float(vr[d]), acc[j] * alpha);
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
        float l_all = 0.0f;
        float f_w[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            f_w[w] = (sm_l[w] > 0.0f) ? tf_ex2_ftz(fmaxf(sm_m[w] - m_all, -115.0f)) : 0.0f;
            l_all += sm_l[w] * f_w[w];
        }
        float inv = 1.0f / fmaxf(l_all, 1e-20f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d = lane + j * 32;
            if (d < p.Dh) {
                float o = 0.0f;
                #pragma unroll
                for (int w = 0; w < 4; ++w) o = fmaf(sm_o[w * 256 + d], f_w[w], o);
                dst[d] = __float2half(o * inv);
            }
        }
    }
}

// Causal / Sliding-Window GQA Attention (Prefill & KV-Cached Decode)
// Grid: (S_q, H, B), Block: (32, 1, 1)
extern "C" __global__ void clm_gqa_attn_f16(
    const __half* __restrict__ QKV,     // [B*S_q, (H + 2*H_kv)*Dh] (Q is in first H*Dh)
    const __half* __restrict__ k_cache, // [B, H_kv, kv_max_steps, Dh]
    const __half* __restrict__ v_cache, // [B, H_kv, kv_max_steps, Dh]
    __half* __restrict__ Out,           // [B*S_q, H*Dh]
    ClmAttnParams p)
{
    int q_idx = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (q_idx >= p.S_q || h >= p.H || b >= p.B) return;

    int lane = (int)threadIdx.x;
    int q_stride = (p.H + 2 * p.H_kv) * p.Dh;
    int hk = h / (p.H / p.H_kv);
    const __half* qr = QKV + ((size_t)b * p.S_q + q_idx) * q_stride + h * p.Dh;
    const __half* kh = k_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * p.Dh;
    const __half* vh = v_cache + ((size_t)b * p.H_kv + hk) * p.kv_max_steps * p.Dh;

    __shared__ float s_q[256], s_acc[256];
    for (int d = lane; d < p.Dh; d += 32) {
        s_q[d] = __half2float(qr[d]) * p.scale;
        s_acc[d] = 0.0f;
    }

    int abs_q = p.step_offset + q_idx;
    int k_end = p.is_causal ? min(p.S_k, abs_q + 1) : p.S_k;
    int k_start = (p.window > 0 && abs_q >= p.window) ? (abs_q - p.window + 1) : 0;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = k_start; k < k_end; ++k) {
        const __half* kr = kh + (size_t)k * p.Dh;
        float dp = 0.0f;
        for (int d = lane; d < p.Dh; d += 32) dp = fmaf(s_q[d], __half2float(kr[d]), dp);
        float sc = tf_warp_sum(dp);
        if (p.softcap > 0.0f) sc = p.softcap * tf_tanhf(sc / p.softcap);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vr = vh + (size_t)k * p.Dh;
        for (int d = lane; d < p.Dh; d += 32) {
            s_acc[d] = fmaf(w, __half2float(vr[d]), s_acc[d] * alpha);
        }
    }
    float inv = 1.0f / fmaxf(l_i, 1e-20f);
    __half* dst = Out + ((size_t)b * p.S_q + q_idx) * (p.H * p.Dh) + h * p.Dh;
    for (int d = lane; d < p.Dh; d += 32) dst[d] = __float2half(s_acc[d] * inv);
}

// =========================================================================
// Ampere/Turing Tensor Core FlashAttention-2 for Head-Major GQA KV-Cache
// Q in QKV[B*Sq, (H+2*Hkv)*Dh], K/V in [B, Hkv, kv_max_steps, Dh], Out[B*Sq, H*Dh].
// Grid: ((Sq + 63)/64, H, B), Block: (128, 1, 1).
// =========================================================================
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
template <int DH>
__device__ __forceinline__ void clm_fa2_gqa_mma_impl(
    const __half* __restrict__ QKV,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ Out,
    ClmAttnParams p)
{
    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (b >= p.B || h >= p.H || q0 >= p.S_q) return;

    int tid   = (int)threadIdx.x;
    int warp  = tid >> 5;
    int lane  = tid & 31;
    int grp   = lane >> 2;
    int t_grp = lane & 3;

    int hk = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
    int q_stride = (p.H + 2 * p.H_kv) * DH;
    int o_stride = p.H * DH;
    const __half* q_base = QKV + (size_t)b * (size_t)p.S_q * (size_t)q_stride + (size_t)h * DH;
    const __half* k_base = k_cache + ((size_t)b * p.H_kv + hk) * (size_t)p.kv_max_steps * DH;
    const __half* v_base = v_cache + ((size_t)b * p.H_kv + hk) * (size_t)p.kv_max_steps * DH;
    __half* o_base       = Out + (size_t)b * (size_t)p.S_q * (size_t)o_stride + (size_t)h * DH;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;
    constexpr int KK = DH / 16;
    constexpr int NJ = DH / 8;
    constexpr int K_STRIDE = DH + 8;

    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[KK][4];
    #pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < p.S_q) {
            const __half* qr0 = q_base + (size_t)gq0 * q_stride;
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
            q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0.x * q_scale, f0.y * q_scale);
            q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f2.x * q_scale, f2.y * q_scale);
        } else { q_reg[kk][0] = 0u; q_reg[kk][2] = 0u; }
        if (gq1 < p.S_q) {
            const __half* qr1 = q_base + (size_t)gq1 * q_stride;
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
            q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f1.x * q_scale, f1.y * q_scale);
            q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f3.x * q_scale, f3.y * q_scale);
        } else { q_reg[kk][1] = 0u; q_reg[kk][3] = 0u; }
    }

    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];

    float o_acc[NJ][4];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;
    constexpr int DH8 = DH >> 3;

    int k_limit = p.is_causal ? min(p.S_k, p.step_offset + q0 + 64) : p.S_k;
    int k_full_end = p.is_causal ? (min(p.step_offset + q0, k_limit) & ~31) : (k_limit & ~31);

    auto async_load_tile = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * DH8; idx += 128) {
            int r = idx / DH8, c8 = (idx - r * DH8) << 3;
            int gk = k_tile + r;
            bool ok = !check_sk || (gk < p.S_k);
            size_t ro = (size_t)(ok ? gk : 0) * DH + c8;
            tf_cp_async_16_zero(sK[stage] + r * K_STRIDE + c8, k_base + ro, ok);
            tf_cp_async_16_zero(sV[stage] + r * K_STRIDE + c8, v_base + ro, ok);
        }
        tf_cp_async_commit();
    };

    // 2-stage cp.async.cg double-buffered pipeline over mask-free interior tiles
    if (k_full_end > 0) {
        int stage = 0;
        async_load_tile(stage, 0, false);
        for (int k0 = 0; k0 < k_full_end; k0 += 32) {
            int next_k0 = k0 + 32;
            if (next_k0 < k_full_end) {
                async_load_tile(stage ^ 1, next_k0, false);
                tf_cp_async_wait_group<1>();
            } else {
                tf_cp_async_wait_all();
            }
            __syncthreads();

            const __half* curK = sK[stage];
            const __half* curV = sV[stage];
            float s_acc[4][4] = {{0}};
            #pragma unroll
            for (int kk = 0; kk < KK; ++kk) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, curK + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                    tf_mma_m16n8k16_f16_f32_compat(
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                        q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                        b0, b1,
                        s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
                }
            }
            float mb0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                              fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            float mb1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                              fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
            if (k0 == 0) { m0 = mb0; m1 = mb1; l0 = 0.0f; l1 = 0.0f; }
            else {
                if (mb0 > m0) {
                    float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                    l0 *= a0; m0 = mb0;
                }
                if (mb1 > m1) {
                    float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                    #pragma unroll
                    for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                    l1 *= a1; m1 = mb1;
                }
            }
            float lb0 = 0.0f, lb1 = 0.0f;
            uint32_t p_reg[2][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float p0 = tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f));
                float p1 = tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f));
                float p2 = tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f));
                float p3 = tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f));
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
                    tf_ldmatrix_x2_trans(vb0, vb1, curV + row_ld * K_STRIDE + j * 8);
                    tf_mma_m16n8k16_f16_f32_compat(
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                        p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                        vb0, vb1,
                        o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    int aq0 = p.step_offset + gq0;
    int aq1 = p.step_offset + gq1;
    for (int k0 = k_full_end; k0 < k_limit; k0 += 32) {
        async_load_tile(0, k0, true);
        tf_cp_async_wait_all();
        __syncthreads();

        float s_acc[4][4] = {{0}};
        #pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK[0] + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                tf_mma_m16n8k16_f16_f32_compat(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }
        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2, gk1 = gk0 + 1;
            if (!(gk0 < p.S_k && (!p.is_causal || gk0 <= aq0))) s_acc[nt][0] = -INFINITY;
            if (!(gk1 < p.S_k && (!p.is_causal || gk1 <= aq0))) s_acc[nt][1] = -INFINITY;
            if (!(gk0 < p.S_k && (!p.is_causal || gk0 <= aq1))) s_acc[nt][2] = -INFINITY;
            if (!(gk1 < p.S_k && (!p.is_causal || gk1 <= aq1))) s_acc[nt][3] = -INFINITY;
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1)); mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1)); mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));
        if (m0 == -INFINITY) { m0 = mb0; l0 = 0.0f; }
        else if (mb0 > m0) {
            float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) { m1 = mb1; l1 = 0.0f; }
        else if (mb1 > m1) {
            float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
            #pragma unroll
            for (int j = 0; j < NJ; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l1 *= a1; m1 = mb1;
        }
        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int gk0 = k0 + nt * 8 + t_grp * 2, gk1 = gk0 + 1;
            float p0 = (gk0 < p.S_k && (!p.is_causal || gk0 <= aq0) && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = (gk1 < p.S_k && (!p.is_causal || gk1 <= aq0) && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = (gk0 < p.S_k && (!p.is_causal || gk0 <= aq1) && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = (gk1 < p.S_k && (!p.is_causal || gk1 <= aq1) && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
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
                tf_ldmatrix_x2_trans(vb0, vb1, sV[0] + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32_compat(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv1 = 1.0f / fmaxf(l1, 1e-20f);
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

extern "C" __global__ void __launch_bounds__(128) clm_fa2_gqa_hd64_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ Out, ClmAttnParams p) {
    clm_fa2_gqa_mma_impl<64>(QKV, k_cache, v_cache, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) clm_fa2_gqa_hd128_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ Out, ClmAttnParams p) {
    clm_fa2_gqa_mma_impl<128>(QKV, k_cache, v_cache, Out, p);
}
#endif // TF_HAS_MMA_SM75

// Pre-LN Residual + Optional Bias + Next Norm (RMS or LayerNorm) -> xnorm (FP16)
extern "C" __global__ void clm_res_norm_f32_to_f16(
    float* __restrict__ res,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    ClmResNormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    if ((p.D & 3) != 0) {
        float* rr = res + (size_t)row * p.D;
        __half* yr = xnorm + (size_t)row * p.D;
        float sum = 0.0f, sum2 = 0.0f;
        for (int i = tid; i < p.D; i += tpg) {
            float v = rr[i] + ((p.has_bias && bias) ? bias[i] : 0.0f);
            rr[i] = v;
            if (p.do_ln) {
                if (!p.is_rms) sum += v;
                sum2 += v * v;
            }
        }
        if (!p.do_ln) return;
        __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
        sum = tf_warp_sum(sum); sum2 = tf_warp_sum(sum2);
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
        for (int i = tid; i < p.D; i += tpg) {
            float o = (rr[i] - mean) * inv * ln_w[i] + ((!p.is_rms && ln_b) ? ln_b[i] : 0.0f);
            yr[i] = __float2half(o);
        }
        return;
    }
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const float4* b4 = (p.has_bias && bias) ? reinterpret_cast<const float4*>(bias) : nullptr;

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = r4[i];
        if (b4) { float4 bv = b4[i]; v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        if (p.do_ln) {
            if (!p.is_rms) sum += v.x + v.y + v.z + v.w;
            sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    if (!p.do_ln) return;
    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = tf_warp_sum(sum); sum2 = tf_warp_sum(sum2);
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
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 ww = w4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x, (v.y - mean) * inv * ww.y,
            (v.z - mean) * inv * ww.z, (v.w - mean) * inv * ww.w);
        if (lb4) { float4 lb = lb4[i]; o.x += lb.x; o.y += lb.y; o.z += lb.z; o.w += lb.w; }
        y4[i] = tf_pack_float4_u2(o);
    }
}

__device__ __forceinline__ float clm_act_fn(float x, int act_type) {
    if (act_type == 0) return x * tf_sigmoidf(x); // SiLU
    if (act_type == 1) return tf_geluf(x);        // GELU exact
    if (act_type == 2) return tf_gelu_tanhf(x);   // GELU tanh
    return fmaxf(x, 0.0f);                        // ReLU
}

extern "C" __global__ void clm_ffn_act_f16(
    const __half* __restrict__ in_x,
    const float* __restrict__ bias,
    __half* __restrict__ out_x,
    ClmActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    // The caller clamps gridDim.y to 65535, so each block row also takes every gridDim.y-th row group after its first.
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
    if (p.is_gated) {
        size_t base = (size_t)m * (2 * p.N);
        float4 g = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(in_x + base + c4));
        float4 u = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(in_x + base + p.N + c4));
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
        float4 v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(in_x + (size_t)m * p.N + c4));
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

// Score of token i in Gumbel-max sampling. Depends only on the seed, the row and the token.
__device__ __forceinline__ float clm_gumbel_score(float v, float max_v, float inv_t, uint32_t base_seed, int i) {
    uint32_t h = base_seed ^ ((uint32_t)i * 2246822519u);
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    float u = ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return (v - max_v) * inv_t - logf(-logf(u));
}

// exp((v - max) / T) as a 44-bit fraction. Integer sums do not depend on the order of the additions.
__device__ __forceinline__ unsigned long long clm_fixed_weight(float v, float max_v, float inv_t) {
    return (unsigned long long)(expf((v - max_v) * inv_t) * 17592186044416.0f);
}

#define CLM_SAMPLE_BINS 1024
#define CLM_SAMPLE_CAND 1024

// Bin 0 holds the largest logits. The bin never decreases when v gets smaller, so a cut between bins is a cut by value.
__device__ __forceinline__ int clm_sample_bin(float v, float max_v, float scale) {
    int bin = (int)((max_v - v) * scale);
    return bin < CLM_SAMPLE_BINS - 1 ? bin : CLM_SAMPLE_BINS - 1;
}

// Largest value over the block; every thread gets the result.
__device__ __forceinline__ float clm_block_max(float x, float* s, int tid, int nw) {
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
    if ((tid & 31) == 0) s[tid >> 5] = x;
    __syncthreads();
    x = s[0];
    for (int j = 1; j < nw; ++j) x = fmaxf(x, s[j]);
    __syncthreads();
    return x;
}

// GPU-side greedy argmax OR exact temperature + arbitrary top-k + top-p (nucleus) sampling!
// Zero extra global memory, CUDA-Graph capturable, matches HF Temperature -> TopK -> TopP semantics.
// Usual case: one pass finds the maximum, one builds a histogram by distance from it, one collects the tokens above
// the cut, and the exact limits are found among those. A cut that keeps more than CLM_SAMPLE_CAND tokens is found by
// bisection over the whole row instead.
extern "C" __global__ void clm_sample_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    ClmSampleParams p)
{
    int b = (int)blockIdx.x;
    if (b >= p.B) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int wid = tid >> 5, nw = tpg >> 5;
    const float* row = logits + (size_t)b * p.V;

    // Step 1: Global max (greedy argmax, lowest index wins ties) + min finite + finite count.
    float best_v = -INFINITY;
    int best_i = 0;
    float min_v = INFINITY;
    int n_fin = 0;
    for (int i = tid; i < p.V; i += tpg) {
        float v = row[i];
        if (!isnan(v)) {
            if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
            if (isfinite(v)) {
                if (v < min_v) min_v = v;
                n_fin += 1;
            }
        }
    }
    __shared__ float s_v[32];
    __shared__ int s_i[32];
    __shared__ float s_min[32];
    __shared__ int s_cnt[32];
    __shared__ float s_f0[32], s_f1[32];
    __shared__ int s_c0[32], s_c1[32];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        float om = __shfl_xor_sync(0xffffffffu, min_v, off);
        if (om < min_v) min_v = om;
        n_fin += __shfl_xor_sync(0xffffffffu, n_fin, off);
    }
    if ((tid & 31) == 0) {
        s_v[wid] = best_v; s_i[wid] = best_i;
        s_min[wid] = min_v; s_cnt[wid] = n_fin;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0], mv = s_min[0];
        int bi = s_i[0], nf = s_cnt[0];
        for (int j = 1; j < nw; ++j) {
            if (s_v[j] > bv || (s_v[j] == bv && s_i[j] < bi)) { bv = s_v[j]; bi = s_i[j]; }
            if (s_min[j] < mv) mv = s_min[j];
            nf += s_cnt[j];
        }
        s_v[0] = bv; s_i[0] = bi; s_min[0] = mv; s_cnt[0] = nf;
    }
    __syncthreads();

    float max_v = s_v[0];
    int total_fin = s_cnt[0];
    if (p.temperature <= 1e-6f || p.top_k == 1 || p.V <= 1 || !isfinite(max_v) || total_fin <= 1) {
        if (tid == 0) out_ids[b] = s_i[0];
        return;
    }

    const float inv_t = 1.0f / p.temperature;
    const uint32_t base_seed = p.seed ^ ((uint32_t)b * 2654435761u);
    const bool use_k = p.top_k > 1 && p.top_k < total_fin;
    const bool use_p = p.top_p > 0.0f && p.top_p < 1.0f;

    if (use_k || use_p) {
        __shared__ int s_hist[CLM_SAMPLE_BINS];
        __shared__ unsigned long long s_mass[CLM_SAMPLE_BINS];
        __shared__ float s_cand_v[CLM_SAMPLE_CAND];
        __shared__ int s_cand_i[CLM_SAMPLE_CAND];
        __shared__ unsigned long long s_total;
        __shared__ int s_cut, s_kept, s_next;
        const float range = fminf(max_v - s_min[0], 40.0f * fmaxf(p.temperature, 1.0f));
        const float scale = range > 0.0f ? (float)CLM_SAMPLE_BINS / range : 0.0f;
        for (int j = tid; j < CLM_SAMPLE_BINS; j += tpg) { s_hist[j] = 0; s_mass[j] = 0ull; }
        __syncthreads();
        for (int i = tid; i < p.V; i += tpg) {
            float v = row[i];
            if (!isfinite(v)) continue;
            int bin = clm_sample_bin(v, max_v, scale);
            atomicAdd(&s_hist[bin], 1);
            if (!use_k) atomicAdd(&s_mass[bin], clm_fixed_weight(v, max_v, inv_t));
        }
        __syncthreads();
        if (tid == 0) {
            unsigned long long total = 0ull, mass = 0ull;
            if (!use_k) for (int j = 0; j < CLM_SAMPLE_BINS; ++j) total += s_mass[j];
            const double target = (double)p.top_p * (double)total;
            int kept = 0, cut = 0;
            for (; cut < CLM_SAMPLE_BINS; ++cut) {
                kept += s_hist[cut];
                mass += s_mass[cut];
                if (use_k ? kept >= p.top_k : (double)mass >= target) break;
                if (kept > CLM_SAMPLE_CAND) break;
            }
            s_total = total; s_cut = cut; s_kept = kept; s_next = 0;
        }
        __syncthreads();
        const int n = s_kept, cut = s_cut;
        if (n <= CLM_SAMPLE_CAND && cut < CLM_SAMPLE_BINS) {
            for (int i = tid; i < p.V; i += tpg) {
                float v = row[i];
                if (isfinite(v) && clm_sample_bin(v, max_v, scale) <= cut) {
                    int at = atomicAdd(&s_next, 1);
                    s_cand_v[at] = v;
                    s_cand_i[at] = i;
                }
            }
            __syncthreads();
            float tau = -INFINITY;
            if (use_k) {
                // The k-th largest value: the largest one with at least k values that are not smaller.
                for (int j = tid; j < n; j += tpg) {
                    int ge = 0;
                    for (int m = 0; m < n; ++m) ge += s_cand_v[m] >= s_cand_v[j];
                    if (ge >= p.top_k) tau = fmaxf(tau, s_cand_v[j]);
                }
                tau = clm_block_max(tau, s_f0, tid, nw);
            }
            if (use_p) {
                // Weights replace the histogram, which is no longer needed.
                for (int j = tid; j < n; j += tpg)
                    s_mass[j] = s_cand_v[j] >= tau ? clm_fixed_weight(s_cand_v[j], max_v, inv_t) : 0ull;
                __syncthreads();
                if (use_k && tid == 0) {
                    unsigned long long total = 0ull;
                    for (int j = 0; j < n; ++j) total += s_mass[j];
                    s_total = total;
                }
                __syncthreads();
                const double target = (double)p.top_p * (double)s_total;
                float tau_p = -INFINITY;
                for (int j = tid; j < n; j += tpg) {
                    if (s_cand_v[j] < tau) continue;
                    unsigned long long mass = 0ull;
                    for (int m = 0; m < n; ++m)
                        if (s_cand_v[m] >= s_cand_v[j]) mass += s_mass[m];
                    if ((double)mass >= target) tau_p = fmaxf(tau_p, s_cand_v[j]);
                }
                tau = fmaxf(tau, clm_block_max(tau_p, s_f0, tid, nw));
            }
            float g_best = -INFINITY;
            int g_idx = 0x7fffffff;
            for (int j = tid; j < n; j += tpg) {
                if (s_cand_v[j] < tau) continue;
                float score = clm_gumbel_score(s_cand_v[j], max_v, inv_t, base_seed, s_cand_i[j]);
                if (score > g_best || (score == g_best && s_cand_i[j] < g_idx)) { g_best = score; g_idx = s_cand_i[j]; }
            }
            const float top = clm_block_max(g_best, s_f0, tid, nw);
            if (g_best != top) g_idx = 0x7fffffff;
            for (int off = 16; off > 0; off >>= 1) {
                int other = __shfl_xor_sync(0xffffffffu, g_idx, off);
                if (other < g_idx) g_idx = other;
            }
            if ((tid & 31) == 0) s_c0[wid] = g_idx;
            __syncthreads();
            if (tid == 0) {
                int token = s_c0[0];
                for (int j = 1; j < nw; ++j) if (s_c0[j] < token) token = s_c0[j];
                out_ids[b] = token;
            }
            return;
        }
    }

    float tau = s_min[0];
    // Order-preserving IEEE-754 float <-> uint32 conversion for exact 0-ULP bisection.
    uint32_t max_bits = __float_as_uint(max_v);
    uint32_t hi_max_u = (max_bits & 0x80000000u) ? ~max_bits : (max_bits ^ 0x80000000u);

    // Step 2: Exact arbitrary top_k (1 < top_k < total_fin), keeping all logits >= kth largest.
    if (p.top_k > 1 && p.top_k < total_fin) {
        uint32_t min_bits = __float_as_uint(tau);
        uint32_t lo_u = (min_bits & 0x80000000u) ? ~min_bits : (min_bits ^ 0x80000000u);
        uint32_t hi_u = hi_max_u;
        float tau_k = tau;
        for (int it = 0; it < 33 && lo_u <= hi_u; ++it) {
            uint32_t mid_u = lo_u + ((hi_u - lo_u) >> 1);
            uint32_t mid_bits = (mid_u & 0x80000000u) ? (mid_u ^ 0x80000000u) : ~mid_u;
            float mid = __uint_as_float(mid_bits);
            int c_gt = 0, c_ge = 0;
            for (int i = tid; i < p.V; i += tpg) {
                float v = row[i];
                if (isfinite(v)) {
                    if (v > mid) c_gt += 1;
                    if (v >= mid) c_ge += 1;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                c_gt += __shfl_xor_sync(0xffffffffu, c_gt, off);
                c_ge += __shfl_xor_sync(0xffffffffu, c_ge, off);
            }
            if ((tid & 31) == 0) { s_c0[wid] = c_gt; s_c1[wid] = c_ge; }
            __syncthreads();
            if (tid == 0) {
                int tgt = 0, tge = 0;
                for (int j = 0; j < nw; ++j) { tgt += s_c0[j]; tge += s_c1[j]; }
                s_c0[0] = tgt; s_c1[0] = tge;
            }
            __syncthreads();
            int tot_gt = s_c0[0], tot_ge = s_c1[0];
            if (tot_ge >= p.top_k) tau_k = mid;
            if (tot_gt < p.top_k && tot_ge >= p.top_k) break;
            if (tot_gt >= p.top_k) {
                if (mid_u == 0xffffffffu) break;
                lo_u = mid_u + 1u;
            } else {
                if (mid_u == 0u) break;
                hi_u = mid_u - 1u;
            }
        }
        tau = fminf(fmaxf(tau, tau_k), max_v);
    }

    // Step 3: Exact top_p (nucleus) filtering over temperature-scaled active logits (>= tau).
    // Matches HF TopPLogitsWarper (min_tokens_to_keep=1, includes boundary token crossing top_p).
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        float loc_z = 0.0f;
        for (int i = tid; i < p.V; i += tpg) {
            float v = row[i];
            if (isfinite(v) && v >= tau) loc_z += expf((v - max_v) * inv_t);
        }
        loc_z = tf_warp_sum(loc_z);
        if ((tid & 31) == 0) s_f0[wid] = loc_z;
        __syncthreads();
        if (tid == 0) {
            float tz = 0.0f;
            for (int j = 0; j < nw; ++j) tz += s_f0[j];
            s_f0[0] = tz;
        }
        __syncthreads();
        float Z = s_f0[0];
        if (Z > 0.0f && isfinite(Z)) {
            float target = p.top_p * Z;
            uint32_t t_bits = __float_as_uint(tau);
            uint32_t lo_u = (t_bits & 0x80000000u) ? ~t_bits : (t_bits ^ 0x80000000u);
            uint32_t hi_u = hi_max_u;
            float tau_p = tau;
            for (int it = 0; it < 33 && lo_u <= hi_u; ++it) {
                uint32_t mid_u = lo_u + ((hi_u - lo_u) >> 1);
                uint32_t mid_bits = (mid_u & 0x80000000u) ? (mid_u ^ 0x80000000u) : ~mid_u;
                float mid = __uint_as_float(mid_bits);
                float m_gt = 0.0f, m_ge = 0.0f;
                for (int i = tid; i < p.V; i += tpg) {
                    float v = row[i];
                    if (isfinite(v) && v >= tau) {
                        float w = expf((v - max_v) * inv_t);
                        if (v > mid) m_gt += w;
                        if (v >= mid) m_ge += w;
                    }
                }
                m_gt = tf_warp_sum(m_gt);
                m_ge = tf_warp_sum(m_ge);
                if ((tid & 31) == 0) { s_f0[wid] = m_gt; s_f1[wid] = m_ge; }
                __syncthreads();
                if (tid == 0) {
                    float t0 = 0.0f, t1 = 0.0f;
                    for (int j = 0; j < nw; ++j) { t0 += s_f0[j]; t1 += s_f1[j]; }
                    s_f0[0] = t0; s_f1[0] = t1;
                }
                __syncthreads();
                float tot_gt = s_f0[0], tot_ge = s_f1[0];
                if (tot_ge >= target) tau_p = mid;
                if (tot_gt < target && tot_ge >= target) break;
                if (tot_gt >= target) {
                    if (mid_u == 0xffffffffu) break;
                    lo_u = mid_u + 1u;
                } else {
                    if (mid_u == 0u) break;
                    hi_u = mid_u - 1u;
                }
            }
            tau = fminf(fmaxf(tau, tau_p), max_v);
        }
    }

    // Step 4: Exact categorical sampling via Gumbel-max over surviving tokens (v >= tau).
    float g_best = -INFINITY;
    int g_idx = s_i[0];
    for (int i = tid; i < p.V; i += tpg) {
        float v = row[i];
        if (!isfinite(v) || v < tau) continue;
        float score = clm_gumbel_score(v, max_v, inv_t, base_seed, i);
        if (score > g_best || (score == g_best && i < g_idx)) { g_best = score; g_idx = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, g_best, off);
        int oi = __shfl_xor_sync(0xffffffffu, g_idx, off);
        if (ov > g_best || (ov == g_best && oi < g_idx)) { g_best = ov; g_idx = oi; }
    }
    if ((tid & 31) == 0) { s_v[wid] = g_best; s_i[wid] = g_idx; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_v[0]; int bi = s_i[0];
        for (int j = 1; j < nw; ++j) {
            if (s_v[j] > bv || (s_v[j] == bv && s_i[j] < bi)) { bv = s_v[j]; bi = s_i[j]; }
        }
        out_ids[b] = bi;
    }
}
