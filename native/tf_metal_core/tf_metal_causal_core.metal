// SPDX-License-Identifier: MIT
// Shared Bare-Metal Causal RoPE GQA Transformer Core (tf_metal_causal_core.metal)
// Apple Silicon M1-M4 unified SIMD-group kernels matching tf_causal_lm_core.cuh 1:1.
#include <metal_stdlib>
using namespace metal;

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

inline float clm_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float clm_gelu(float x) {
    // Exact erf approximation matching CUDA/PyTorch erff(x * 0.70710678)
    float ax = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_v = 1.0f - poly * exp(-ax * ax);
    erf_v = (x < 0.0f) ? -erf_v : erf_v;
    return 0.5f * x * (1.0f + erf_v);
}
inline float clm_gelu_tanh(float x) {
    float c = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(c, -15.0f, 15.0f)));
}
inline float clm_act_fn(float x, int act_type) {
    if (act_type == 0) return x * clm_sigmoid(x); // SiLU
    if (act_type == 1) return clm_gelu(x);        // GELU exact
    if (act_type == 2) return clm_gelu_tanh(x);   // GELU tanh
    return max(x, 0.0f);                          // ReLU
}

kernel void clm_norm_f32_to_f16(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device half* y_f16 [[buffer(3)]],
    constant int& write_f32 [[buffer(4)]],
    constant ClmNormParams& p [[buffer(5)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(bid);
    if (row >= p.M) return;
    int D4 = p.D >> 2;
    size_t base4 = (size_t(row) * p.D) >> 2;
    device float4* x4 = reinterpret_cast<device float4*>(x) + base4;
    device const float4* w4 = reinterpret_cast<device const float4*>(w);
    device const float4* b4 = reinterpret_cast<device const float4*>(b);
    device half4* y4 = reinterpret_cast<device half4*>(y_f16) + base4;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = x4[i];
        if (!p.is_rms) sum += v.x + v.y + v.z + v.w;
        sum2 += dot(v, v);
    }
    threadgroup float s_sum[8], s_sum2[8];
    threadgroup float s_mean, s_inv;
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        if (p.is_rms) { s_mean = 0.0f; s_inv = rsqrt(ts2 / float(p.D) + p.eps); }
        else {
            float m = ts / float(p.D);
            s_mean = m;
            s_inv = rsqrt(max(ts2 / float(p.D) - m * m, 0.0f) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = x4[i];
        float4 o = (v - mean) * inv * w4[i];
        if (p.has_bias) o += b4[i];
        if (write_f32) x4[i] = o;
        y4[i] = half4(o);
    }
}

kernel void clm_qkv_rope_scatter_f16(
    device half* QKV [[buffer(0)]],
    device const float* qkv_b [[buffer(1)]],
    device const float* q_nw [[buffer(2)]],
    device const float* k_nw [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    constant ClmQkvRopeParams& p [[buffer(6)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int bs = int(bid.x), head_slot = int(bid.y);
    int total_slots = p.H + 2 * p.H_kv;
    if (bs >= p.B * p.S || head_slot >= total_slots) return;

    int b = bs / p.S;
    int s = bs - b * p.S;
    int pos = p.step_offset + s;
    int qkv_dim = total_slots * p.Dh;
    device half* ptr = QKV + size_t(bs) * qkv_dim + head_slot * p.Dh;

    threadgroup float buf[256];
    for (int d = int(lane); d < p.Dh; d += 32) {
        float v = float(ptr[d]);
        if (p.has_bias) v += qkv_b[head_slot * p.Dh + d];
        buf[d] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool is_q = (head_slot < p.H);
    bool is_k = (head_slot >= p.H && head_slot < p.H + p.H_kv);
    bool is_v = (head_slot >= p.H + p.H_kv);

    if (p.has_qk_norm && (is_q || is_k)) {
        device const float* nw = is_q ? q_nw : k_nw;
        float sq = 0.0f;
        for (int d = int(lane); d < p.Dh; d += 32) sq += buf[d] * buf[d];
        sq = simd_sum(sq);
        float inv = rsqrt(sq / float(p.Dh) + p.eps);
        for (int d = int(lane); d < p.Dh; d += 32) buf[d] = buf[d] * inv * nw[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.has_rope && (is_q || is_k)) {
        int half_r = p.rotary_dim >> 1;
        for (int d = int(lane); d < half_r; d += 32) {
            float freq = 1.0f / pow(p.rope_theta, (2.0f * float(d)) / float(p.rotary_dim));
            float ang = float(pos) * freq;
            float c = cos(ang), sn = sin(ang);
            float x0 = buf[d], x1 = buf[d + half_r];
            buf[d]          = x0 * c - x1 * sn;
            buf[d + half_r] = x1 * c + x0 * sn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        for (int d = int(lane); d < p.Dh; d += 32) ptr[d] = half(buf[d]);
    } else if (is_k) {
        int hk = head_slot - p.H;
        device half* dst = k_cache + ((size_t(b) * p.H_kv + hk) * p.max_steps + pos) * p.Dh;
        for (int d = int(lane); d < p.Dh; d += 32) dst[d] = half(buf[d]);
    } else if (is_v) {
        int hv = head_slot - p.H - p.H_kv;
        device half* dst = v_cache + ((size_t(b) * p.H_kv + hv) * p.max_steps + pos) * p.Dh;
        for (int d = int(lane); d < p.Dh; d += 32) dst[d] = half(buf[d]);
    }
}

kernel void clm_gqa_attn_f16(
    device const half* QKV [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant ClmAttnParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    int q_idx = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (q_idx >= p.S_q || h >= p.H || b >= p.B) return;

    int q_stride = (p.H + 2 * p.H_kv) * p.Dh;
    int hk = h / (p.H / p.H_kv);
    device const half* qr = QKV + (size_t(b) * p.S_q + q_idx) * q_stride + h * p.Dh;
    device const half* kh = k_cache + (size_t(b) * p.H_kv + hk) * p.kv_max_steps * p.Dh;
    device const half* vh = v_cache + (size_t(b) * p.H_kv + hk) * p.kv_max_steps * p.Dh;

    threadgroup float s_q[256], s_acc[256];
    for (int d = int(lane); d < p.Dh; d += 32) {
        s_q[d] = float(qr[d]) * p.scale;
        s_acc[d] = 0.0f;
    }

    int abs_q = p.step_offset + q_idx;
    int k_end = p.is_causal ? min(p.S_k, abs_q + 1) : p.S_k;
    int k_start = (p.window > 0 && abs_q >= p.window) ? (abs_q - p.window + 1) : 0;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = k_start; k < k_end; ++k) {
        device const half* kr = kh + size_t(k) * p.Dh;
        float dp = 0.0f;
        for (int d = int(lane); d < p.Dh; d += 32) dp = fma(s_q[d], float(kr[d]), dp);
        float sc = simd_sum(dp);
        if (p.softcap > 0.0f) sc = p.softcap * tanh(sc / p.softcap);
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        device const half* vr = vh + size_t(k) * p.Dh;
        for (int d = int(lane); d < p.Dh; d += 32) {
            s_acc[d] = fma(w, float(vr[d]), s_acc[d] * alpha);
        }
    }
    float inv = 1.0f / max(l_i, 1e-20f);
    device half* dst = Out + (size_t(b) * p.S_q + q_idx) * (p.H * p.Dh) + h * p.Dh;
    for (int d = int(lane); d < p.Dh; d += 32) dst[d] = half(s_acc[d] * inv);
}

// One thread group for each row. With a thread for every 4 channels no channel is read twice.
kernel void clm_res_norm_f32_to_f16(
    device float4* res [[buffer(0)]],
    device const float4* bias [[buffer(1)]],
    device const float4* ln_w [[buffer(2)]],
    device const float4* ln_b [[buffer(3)]],
    device half4* xnorm [[buffer(4)]],
    constant ClmResNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int D4 = p.D >> 2, step = int(tpg);
    device float4* r = res + size_t(row) * D4;
    float4 kept = float4(0.0f); // the first value of this thread
    float2 s = float2(0.0f);    // the sums of the values and of their squares
    for (int i = int(tid); i < D4; i += step) {
        float4 v = r[i];
        if (p.has_bias) { v += bias[i]; r[i] = v; }
        if (i < step) kept = v;
        s += float2(p.is_rms ? 0.0f : dot(v, float4(1.0f)), dot(v, v));
    }
    if (!p.do_ln) return;
    threadgroup float2 part[32];
    s = simd_sum(s);
    if (lane == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = float2(0.0f);
    for (uint j = 0; j < nsg; ++j) s += part[j];
    s /= float(p.D);
    const float mean = p.is_rms ? 0.0f : s.x, inv = rsqrt(max(s.y - mean * mean, 0.0f) + p.eps);
    for (int i = int(tid); i < D4; i += step) {
        float4 o = ((i < step ? kept : r[i]) - mean) * inv * ln_w[i];
        if (!p.is_rms) o += ln_b[i];
        xnorm[size_t(row) * D4 + i] = half4(o);
    }
}

kernel void clm_ffn_act_f16(
    device const half* in_x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out_x [[buffer(2)]],
    constant ClmActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    if (p.is_gated) {
        size_t base = size_t(m) * (2 * p.N);
        float4 g = float4(*reinterpret_cast<device const half4*>(in_x + base + c4));
        float4 u = float4(*reinterpret_cast<device const half4*>(in_x + base + p.N + c4));
        if (p.has_bias) {
            g += *reinterpret_cast<device const float4*>(bias + c4);
            u += *reinterpret_cast<device const float4*>(bias + p.N + c4);
        }
        float4 o = float4(
            clm_act_fn(g.x, p.act_type) * u.x, clm_act_fn(g.y, p.act_type) * u.y,
            clm_act_fn(g.z, p.act_type) * u.z, clm_act_fn(g.w, p.act_type) * u.w);
        *reinterpret_cast<device half4*>(out_x + size_t(m) * p.N + c4) = half4(o);
    } else {
        size_t base = size_t(m) * p.N;
        float4 v = float4(*reinterpret_cast<device const half4*>(in_x + base + c4));
        if (p.has_bias) v += *reinterpret_cast<device const float4*>(bias + c4);
        float4 o = float4(
            clm_act_fn(v.x, p.act_type), clm_act_fn(v.y, p.act_type),
            clm_act_fn(v.z, p.act_type), clm_act_fn(v.w, p.act_type));
        *reinterpret_cast<device half4*>(out_x + base + c4) = half4(o);
    }
}
