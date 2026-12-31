// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal DETR Family Kernels (tf_detr_ext.metal)
// Covers Package 12: RT-DETR v2, Table Transformer, Grounding DINO (fused 4-level MS deformable attention).

#include <metal_stdlib>
using namespace metal;

struct DetrMdParams   { int M, D; };
struct DetrMhaParams  { int B, Sq, Sk, H, Dh; float scale; };
struct DeformAttnParams {
    int B, Q, S_val, H, Dh, L, P;
    int h0, w0, h1, w1, h2, w2, h3, w3;
};

kernel void detr_split_qkv_f16(
    device const half* qkv [[buffer(0)]], device const float* b [[buffer(1)]],
    device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]],
    constant DetrMdParams& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t sb = size_t(m) * (3 * p.D), db = size_t(m) * p.D + d;
    Q[db] = half(float(qkv[sb + d]) + b[d]);
    K[db] = half(float(qkv[sb + p.D + d]) + b[p.D + d]);
    V[db] = half(float(qkv[sb + 2 * p.D + d]) + b[2 * p.D + d]);
}

kernel void detr_add_bias_f16(
    device half* x [[buffer(0)]], device const float* b [[buffer(1)]],
    constant DetrMdParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t i = size_t(m) * p.D + d;
    x[i] = half(float(x[i]) + b[d]);
}

kernel void detr_mha_f16(
    device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
    device half* Out [[buffer(3)]], constant DetrMhaParams& p [[buffer(4)]],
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

static inline float detr_to_pixel(float loc, float extent) {
    float grid = 2.0f * loc - 1.0f;
    float px = 0.5f * fma(grid + 1.0f, extent, -1.0f);
    return (px >= -1.0f && px < extent) ? px : -2.0f;
}

kernel void detr_ms_deform_attn_f32_to_f16(
    device const float* value [[buffer(0)]],
    device const float* ref_pts [[buffer(1)]],
    device const float* offsets [[buffer(2)]],
    device const float* raw_weights [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant DeformAttnParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int bq = int(bid.x), h = int(bid.y), d = int(tid);
    if (bq >= p.B * p.Q || h >= p.H || d >= p.Dh) return;
    int b = bq / p.Q, D = p.H * p.Dh, LP = p.L * p.P;
    int hs[4] = { p.h0, p.h1, p.h2, p.h3 };
    int ws[4] = { p.w0, p.w1, p.w2, p.w3 };
    device const float* w_base = raw_weights + (size_t(bq) * p.H + h) * LP;
    device const float* o_base = offsets + (size_t(bq) * p.H + h) * LP * 2;
    device const float* r_base = ref_pts + size_t(bq) * p.L * 2;
    device const float* v_b = value + size_t(b) * p.S_val * D;

    float wmax = -INFINITY;
    for (int i = 0; i < LP; ++i) wmax = max(wmax, w_base[i]);
    float wsum = 0.0f, w_sm[32];
    for (int i = 0; i < LP; ++i) { w_sm[i] = exp(w_base[i] - wmax); wsum += w_sm[i]; }
    float inv_w = 1.0f / max(wsum, 1e-20f);

    float acc = 0.0f; int lvl_base = 0, ch = h * p.Dh + d;
    for (int l = 0; l < p.L; ++l) {
        int H_l = hs[l], W_l = ws[l];
        float rx = r_base[l * 2 + 0], ry = r_base[l * 2 + 1];
        for (int pt = 0; pt < p.P; ++pt) {
            int idx = l * p.P + pt;
            float px = detr_to_pixel(rx + o_base[idx * 2 + 0] / float(W_l), float(W_l));
            float py = detr_to_pixel(ry + o_base[idx * 2 + 1] / float(H_l), float(H_l));
            int x0 = int(floor(px)), y0 = int(floor(py));
            float wx1 = px - float(x0), wx0 = 1.0f - wx1;
            float wy1 = py - float(y0), wy0 = 1.0f - wy1;
            float sample = 0.0f;
            if (y0 >= 0 && y0 < H_l && x0 >= 0 && x0 < W_l)
                sample = fma(v_b[size_t(lvl_base + y0 * W_l + x0) * D + ch], wx0 * wy0, sample);
            if (y0 >= 0 && y0 < H_l && (x0 + 1) >= 0 && (x0 + 1) < W_l)
                sample = fma(v_b[size_t(lvl_base + y0 * W_l + x0 + 1) * D + ch], wx1 * wy0, sample);
            if ((y0 + 1) >= 0 && (y0 + 1) < H_l && x0 >= 0 && x0 < W_l)
                sample = fma(v_b[size_t(lvl_base + (y0 + 1) * W_l + x0) * D + ch], wx0 * wy1, sample);
            if ((y0 + 1) >= 0 && (y0 + 1) < H_l && (x0 + 1) >= 0 && (x0 + 1) < W_l)
                sample = fma(v_b[size_t(lvl_base + (y0 + 1) * W_l + x0 + 1) * D + ch], wx1 * wy1, sample);
            acc = fma(sample, w_sm[idx] * inv_w, acc);
        }
        lvl_base += H_l * W_l;
    }
    out[size_t(bq) * D + ch] = half(acc);
}
