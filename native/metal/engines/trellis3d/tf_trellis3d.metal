// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal 3D Generation Kernels (tf_trellis3d.metal)
// Covers Package 15: TRELLIS / TRELLIS.2 Sparse Structure 3D Flow Transformer (AdaLN-Zero + QK-Norm + 3D RoPE) & SF3D.

#include <metal_stdlib>
using namespace metal;

struct T3dAdalnParams { int B, S, D; float eps; };
struct T3dGateParams  { int B, S, D, has_bias; };
struct T3dModParams   { int B, K, D, has_bias; };
struct T3dQkvParams   { int B, S, H, Dh, has_bias, has_qk_norm, has_rope3d; float theta, eps; };
struct T3dBiasParams  { int M, D; };
struct T3dMhaParams   { int B, Sq, Sk, H, Dh; float scale; };

kernel void t3d_adaln_f32_to_f16(
    device const float* x [[buffer(0)]], device const float* shift [[buffer(1)]], device const float* scale [[buffer(2)]],
    device half* out_f16 [[buffer(3)]], constant T3dAdalnParams& p [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]])
{
    int m = int(bid);
    if (m >= p.B * p.S) return;
    int b = m / p.S;
    device const float* row = x + size_t(m) * p.D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = int(tid); d < p.D; d += int(tpg)) { float v = row[d]; s1 += v; s2 += v * v; }
    threadgroup float sm1[8], sm2[8], s_mean, s_inv;
    s1 = simd_sum(s1); s2 = simd_sum(s2);
    uint wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / float(p.D);
        s_mean = mean; s_inv = rsqrt(max(ts2 / float(p.D) - mean * mean, 0.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_mean, inv = s_inv;
    device const float* sh = shift + size_t(b) * p.D;
    device const float* sc = scale + size_t(b) * p.D;
    device half* dst = out_f16 + size_t(m) * p.D;
    for (int d = int(tid); d < p.D; d += int(tpg)) dst[d] = half(((row[d] - mean) * inv) * (1.0f + sc[d]) + sh[d]);
}

kernel void t3d_gate_res_f32(
    device float* res [[buffer(0)]], device const float* delta [[buffer(1)]],
    device const float* bias [[buffer(2)]], device const float* gate [[buffer(3)]],
    constant T3dGateParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.B * p.S) return;
    int b = m / p.S; size_t i = size_t(m) * p.D + d;
    float v = delta[i] + (p.has_bias ? bias[d] : 0.0f);
    res[i] = fma(gate[size_t(b) * p.D + d], v, res[i]);
}

kernel void t3d_split_mod6_f32(
    device const float* src [[buffer(0)]], device const float* bias [[buffer(1)]],
    device float* dst [[buffer(2)]], constant T3dModParams& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]])
{
    int kd = int(gid.x), b = int(gid.y);
    if (kd >= p.K * p.D || b >= p.B) return;
    int k = kd / p.D, d = kd - k * p.D;
    float v = src[size_t(b) * (p.K * p.D) + kd] + (p.has_bias ? bias[kd] : 0.0f);
    dst[(size_t(k) * p.B + b) * p.D + d] = v;
}

kernel void t3d_qkv_qknorm_rope3d_f16(
    device const half* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
    device const float* q_nw [[buffer(2)]], device const float* k_nw [[buffer(3)]],
    device const float* coords [[buffer(4)]],
    device half* Q [[buffer(5)]], device half* K [[buffer(6)]], device half* V [[buffer(7)]],
    constant T3dQkvParams& p [[buffer(8)]], uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    int m = int(bid.x), h = int(bid.y), lane = int(tid);
    if (m >= p.B * p.S || h >= p.H) return;
    int D = p.H * p.Dh;
    device const half* srow = qkv + size_t(m) * (3 * D);
    threadgroup float sq[128], sk[128];
    for (int d = lane; d < p.Dh; d += 32) {
        int ch = h * p.Dh + d;
        sq[d] = float(srow[ch]) + (p.has_bias ? bias[ch] : 0.0f);
        sk[d] = float(srow[D + ch]) + (p.has_bias ? bias[D + ch] : 0.0f);
        V[size_t(m) * D + ch] = half(float(srow[2 * D + ch]) + (p.has_bias ? bias[2 * D + ch] : 0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.has_qk_norm) {
        float rq = 0.0f, rk = 0.0f;
        for (int d = lane; d < p.Dh; d += 32) { rq += sq[d] * sq[d]; rk += sk[d] * sk[d]; }
        float iq = rsqrt(simd_sum(rq) / float(p.Dh) + p.eps);
        float ik = rsqrt(simd_sum(rk) / float(p.Dh) + p.eps);
        for (int d = lane; d < p.Dh; d += 32) { sq[d] = sq[d] * iq * q_nw[d]; sk[d] = sk[d] * ik * k_nw[d]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.has_rope3d) {
        int r_pairs = p.Dh / 6;
        float ax[3] = { coords[size_t(m) * 3 + 0], coords[size_t(m) * 3 + 1], coords[size_t(m) * 3 + 2] };
        for (int a = 0; a < 3; ++a) {
            int base = a * (2 * r_pairs);
            for (int i = lane; i < r_pairs; i += 32) {
                float freq = 1.0f / pow(p.theta, (2.0f * float(i)) / float(2 * r_pairs));
                float ang = ax[a] * freq, cs = cos(ang), sn = sin(ang);
                int i0 = base + 2 * i, i1 = i0 + 1;
                float q0 = sq[i0], q1 = sq[i1]; sq[i0] = q0 * cs - q1 * sn; sq[i1] = q1 * cs + q0 * sn;
                float k0 = sk[i0], k1 = sk[i1]; sk[i0] = k0 * cs - k1 * sn; sk[i1] = k1 * cs + k0 * sn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int d = lane; d < p.Dh; d += 32) {
        int ch = h * p.Dh + d;
        Q[size_t(m) * D + ch] = half(sq[d]); K[size_t(m) * D + ch] = half(sk[d]);
    }
}

kernel void t3d_add_bias_f16(
    device half* x [[buffer(0)]], device const float* b [[buffer(1)]],
    constant T3dBiasParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t i = size_t(m) * p.D + d;
    x[i] = half(float(x[i]) + b[d]);
}

kernel void t3d_mha_f16(
    device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
    device half* Out [[buffer(3)]], constant T3dMhaParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int NQ = 4, BK = 32;
    int warp = int(tid) >> 5, lane = int(tid) & 31;
    int qi = int(bid.x) * NQ + warp, h = int(bid.y), b = int(bid.z);
    if (h >= p.H || b >= p.B) return;
    int D = p.H * p.Dh;
    device const half* kb = K + size_t(b) * p.Sk * D + h * p.Dh;
    device const half* vb = V + size_t(b) * p.Sk * D + h * p.Dh;
    float rq[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    bool valid = (qi < p.Sq);
    if (valid) {
        device const half* qr = Q + (size_t(b) * p.Sq + qi) * D + h * p.Dh;
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) rq[j] = float(qr[d]) * p.scale; }
    }
    threadgroup half sK[BK * 128], sV[BK * 128];
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k0 = 0; k0 < p.Sk; k0 += BK) {
        int lim = min(BK, p.Sk - k0);
        for (int idx = int(tid); idx < lim * p.Dh; idx += 128) {
            int r = idx / p.Dh, c = idx - r * p.Dh;
            sK[r * p.Dh + c] = kb[size_t(k0 + r) * D + c];
            sV[r * p.Dh + c] = vb[size_t(k0 + r) * D + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (int r = 0; r < lim; ++r) {
                float dp = 0.0f;
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) dp = fma(rq[j], float(sK[r * p.Dh + d]), dp); }
                float sc = simd_sum(dp);
                float m_new = max(m_i, sc);
                float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
                float w = exp(max(sc - m_new, -80.0f));
                l_i = l_i * alpha + w; m_i = m_new;
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) acc[j] = fma(w, float(sV[r * p.Dh + d]), acc[j] * alpha); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        float inv = 1.0f / max(l_i, 1e-20f);
        device half* dst = Out + (size_t(b) * p.Sq + qi) * D + h * p.Dh;
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) dst[d] = half(acc[j] * inv); }
    }
}
