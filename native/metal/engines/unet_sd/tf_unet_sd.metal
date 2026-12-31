// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal UNet (SD 1.5 / SDXL / ControlNet) & VAE Decoder Kernels (tf_unet_sd.metal)

#include <metal_stdlib>
using namespace metal;

struct UnetSinParams     { int B, D; float max_period; };
struct UnetAddTembParams { int B, HW, C, has_bias; };
struct UnetGegluParams   { int M, N, has_bias; };
struct UnetAttnParams    { int B, Sq, Sk, H, Dh; float scale; };
struct UnetWideParams    { int rows, n; float scale; };
struct UnetAddBiasParams { int M, D; };

kernel void unet_sin_embed_f32(
    device const float* timesteps [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant UnetSinParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int half_d = p.D >> 1;
    int i = int(gid.x), b = int(gid.y);
    if (i >= half_d || b >= p.B) return;
    float freq = exp(-log(p.max_period) * float(i) / float(half_d));
    float arg = timesteps[b] * freq;
    out[size_t(b) * p.D + i] = cos(arg);
    out[size_t(b) * p.D + half_d + i] = sin(arg);
}

kernel void unet_add_temb_f32(
    device float* x [[buffer(0)]],
    device const float* temb [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    constant UnetAddTembParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), row = int(gid.y);
    if (c >= p.C || row >= p.B * p.HW) return;
    int b = row / p.HW;
    x[size_t(row) * p.C + c] += temb[size_t(b) * p.C + c] + (p.has_bias ? bias[c] : 0.0f);
}

kernel void unet_geglu_f16(
    device const half* in_x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* out_x [[buffer(2)]],
    constant UnetGegluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), m = int(gid.y);
    if (c >= p.N || m >= p.M) return;
    size_t base = size_t(m) * (2 * p.N);
    float x = float(in_x[base + c]) + (p.has_bias ? bias[c] : 0.0f);
    float g = float(in_x[base + p.N + c]) + (p.has_bias ? bias[p.N + c] : 0.0f);
    out_x[size_t(m) * p.N + c] = half(x * cnn_gelu(g));
}

// Attention for head sizes without a tiled kernel (tf_metal_attn.metal).
kernel void unet_mh_attn_f16(
    device const half* Q [[buffer(0)]],
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant UnetAttnParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.Sq || h >= p.H || b >= p.B) return;
    int D = p.H * p.Dh;
    device const half* qr = Q + (size_t(b) * p.Sq + qi) * D + h * p.Dh;
    device const half* kb = K + size_t(b) * p.Sk * D + h * p.Dh;
    device const half* vb = V + size_t(b) * p.Sk * D + h * p.Dh;

    threadgroup float s_q[512], s_acc[512];
    for (int d = int(tid); d < p.Dh; d += 32) {
        s_q[d] = float(qr[d]) * p.scale;
        s_acc[d] = 0.0f;
    }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < p.Sk; ++k) {
        device const half* kr = kb + size_t(k) * D;
        float dp = 0.0f;
        for (int d = int(tid); d < p.Dh; d += 32) dp = fma(s_q[d], float(kr[d]), dp);
        float sc = simd_sum(dp);
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        device const half* vr = vb + size_t(k) * D;
        for (int d = int(tid); d < p.Dh; d += 32) {
            s_acc[d] = fma(w, float(vr[d]), s_acc[d] * alpha);
        }
    }
    float inv = 1.0f / max(l_i, 1e-20f);
    device half* dst = Out + (size_t(b) * p.Sq + qi) * D + h * p.Dh;
    for (int d = int(tid); d < p.Dh; d += 32) dst[d] = half(s_acc[d] * inv);
}

// Softmax weights relative to the largest one of the row, which keeps them exact enough in FP16 for any number of keys.
// total holds the sum of the row. Grid: [rows, 1, 1], 256 threads.
kernel void unet_wide_softmax_f32_to_f16(
    device const float* scores [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float* total [[buffer(2)]],
    constant UnetWideParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    device const float* s = scores + size_t(row) * p.n;
    device half* w = weights + size_t(row) * p.n;
    threadgroup float part[64];
    float m = -INFINITY;
    for (int k = int(tid); k < p.n; k += int(tpg)) m = max(m, s[k]);
    part[sg] = simd_max(m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sgs; ++j) m = max(m, part[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (int k = int(tid); k < p.n; k += int(tpg)) {
        const float v = exp(max((s[k] - m) * p.scale, -80.0f));
        w[k] = half(v);
        sum += v;
    }
    part[sg] = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint j = 0; j < sgs; ++j) t += part[j];
        total[row] = t;
    }
}

kernel void unet_wide_out_f32_to_f16(
    device const float* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    device const float* total [[buffer(2)]],
    constant UnetWideParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const size_t i = size_t(gid.y) * p.n + gid.x;
    out[i] = half(x[i] / total[gid.y]);
}

kernel void unet_add_bias_f16(
    device half* x [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant UnetAddBiasParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t idx = size_t(m) * p.D + d;
    x[idx] = half(float(x[idx]) + b[d]);
}

kernel void unet_add_vec_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) dst[gid] += src[gid];
}

kernel void unet_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) dst[gid] = src[gid];
}
