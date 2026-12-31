// SPDX-License-Identifier: MIT
// tinyfused Bare-Metal SAM 2.1 (Hiera + Memory Attention) & SAM 3 Kernels (tf_sam23.metal)

#include <metal_stdlib>
using namespace metal;

struct Sam23PosParams   { int B, HW, C; };
struct Sam23WinParams   { int B, H, W, C, ws; };
struct Sam23QkvParams   { int M, D, has_bias; };
struct Sam23PoolParams  { int B, H, W, C; };
struct Sam23Rope2Params { int B, H_sp, W_sp, num_heads, Dh; float theta; };
struct Sam23MhaParams   { int B, Sq, Sk, H, Dh, Dv; float scale; };
struct Sam23BiasParams  { int M, D; };

kernel void sam23_add_pos2d_f32(
    device float* x [[buffer(0)]], device const float* pos [[buffer(1)]],
    constant Sam23PosParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), row = int(gid.y);
    if (c >= p.C || row >= p.B * p.HW) return;
    x[size_t(row) * p.C + c] += pos[size_t(row % p.HW) * p.C + c];
}

kernel void sam23_win_part_f16(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant Sam23WinParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), row = int(gid.y);
    if (p.ws <= 0 || c >= p.C || row >= p.B * p.H * p.W) return;
    int b = row / (p.H * p.W), rem = row - b * (p.H * p.W);
    int y = rem / p.W, x = rem - y * p.W;
    int nw_h = p.H / p.ws, nw_w = p.W / p.ws;
    int wy = y / p.ws, wx = x / p.ws, ly = y - wy * p.ws, lx = x - wx * p.ws;
    if (wy >= nw_h || wx >= nw_w) return;
    size_t out_row = ((size_t(b) * nw_h + wy) * nw_w + wx) * (p.ws * p.ws) + ly * p.ws + lx;
    dst[out_row * p.C + c] = src[size_t(row) * p.C + c];
}

kernel void sam23_win_unpart_f16(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant Sam23WinParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), row = int(gid.y);
    if (p.ws <= 0 || c >= p.C || row >= p.B * p.H * p.W) return;
    int b = row / (p.H * p.W), rem = row - b * (p.H * p.W);
    int y = rem / p.W, x = rem - y * p.W;
    int nw_h = p.H / p.ws, nw_w = p.W / p.ws;
    int wy = y / p.ws, wx = x / p.ws, ly = y - wy * p.ws, lx = x - wx * p.ws;
    if (wy >= nw_h || wx >= nw_w) {
        dst[size_t(row) * p.C + c] = half(0.0f);
        return;
    }
    size_t in_row = ((size_t(b) * nw_h + wy) * nw_w + wx) * (p.ws * p.ws) + ly * p.ws + lx;
    dst[size_t(row) * p.C + c] = src[in_row * p.C + c];
}

kernel void sam23_split_qkv_f16(
    device const half* qkv [[buffer(0)]], device const float* bias [[buffer(1)]],
    device half* Q [[buffer(2)]], device half* K [[buffer(3)]], device half* V [[buffer(4)]],
    constant Sam23QkvParams& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t sb = size_t(m) * (3 * p.D), db = size_t(m) * p.D + d;
    Q[db] = half(float(qkv[sb + d]) + (p.has_bias ? bias[d] : 0.0f));
    K[db] = half(float(qkv[sb + p.D + d]) + (p.has_bias ? bias[p.D + d] : 0.0f));
    V[db] = half(float(qkv[sb + 2 * p.D + d]) + (p.has_bias ? bias[2 * p.D + d] : 0.0f));
}

kernel void sam23_maxpool2x2_f16(
    device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
    constant Sam23PoolParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int Ho = p.H >> 1, Wo = p.W >> 1;
    int c = int(gid.x), row = int(gid.y);
    if (c >= p.C || row >= p.B * Ho * Wo) return;
    int b = row / (Ho * Wo), rem = row - b * (Ho * Wo);
    int oh = rem / Wo, ow = rem - oh * Wo;
    int y = oh * 2, x = ow * 2;
    device const half* sb = src + size_t(b) * p.H * p.W * p.C;
    float v0 = float(sb[(size_t(y) * p.W + x) * p.C + c]);
    float v1 = float(sb[(size_t(y) * p.W + x + 1) * p.C + c]);
    float v2 = float(sb[(size_t(y + 1) * p.W + x) * p.C + c]);
    float v3 = float(sb[(size_t(y + 1) * p.W + x + 1) * p.C + c]);
    dst[size_t(row) * p.C + c] = half(max(max(v0, v1), max(v2, v3)));
}

kernel void sam23_rope2d_f16(
    device half* x [[buffer(0)]],
    constant Sam23Rope2Params& p [[buffer(1)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int bhw = int(bid.x), h = int(bid.y), HW = p.H_sp * p.W_sp;
    if (bhw >= p.B * HW || h >= p.num_heads) return;
    int hw = bhw % HW, py = hw / p.W_sp, px = hw - py * p.W_sp;
    int quarter = p.Dh >> 2;
    device half* ptr = x + size_t(bhw) * (p.num_heads * p.Dh) + h * p.Dh;
    for (int i = int(tid); i < quarter; i += 32) {
        float freq = 1.0f / pow(p.theta, (2.0f * float(i)) / float(p.Dh >> 1));
        float ax = float(px) * freq, ay = float(py) * freq;
        float cx = cos(ax), sx = sin(ax), cy = cos(ay), sy = sin(ay);
        float x0 = float(ptr[2 * i]), x1 = float(ptr[2 * i + 1]);
        ptr[2 * i] = half(x0 * cx - x1 * sx); ptr[2 * i + 1] = half(x1 * cx + x0 * sx);
        int off = (p.Dh >> 1) + 2 * i;
        float y0 = float(ptr[off]), y1 = float(ptr[off + 1]);
        ptr[off] = half(y0 * cy - y1 * sy); ptr[off + 1] = half(y1 * cy + y0 * sy);
    }
}

// 4-SIMD-group Shared-Memory Tiled Multi-Head FlashAttention (NQ=4, BK=32)
kernel void sam23_mha_f16(
    device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],
    device half* Out [[buffer(3)]], constant Sam23MhaParams& p [[buffer(4)]],
    uint3 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    constexpr int NQ = 4, BK = 32;
    int warp = int(tid) >> 5, lane = int(tid) & 31;
    int qi = int(bid.x) * NQ + warp, h = int(bid.y), b = int(bid.z);
    if (h >= p.H || b >= p.B) return;
    int Dq = p.H * p.Dh, Do = p.H * p.Dv;
    device const half* kb = K + size_t(b) * p.Sk * Dq + h * p.Dh;
    device const half* vb = V + size_t(b) * p.Sk * Do + h * p.Dv;
    float rq[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    bool valid = (qi < p.Sq);
    if (valid) {
        device const half* qr = Q + (size_t(b) * p.Sq + qi) * Dq + h * p.Dh;
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dh) rq[j] = float(qr[d]) * p.scale; }
    }
    threadgroup half sK[BK * 128], sV[BK * 128];
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k0 = 0; k0 < p.Sk; k0 += BK) {
        int lim = min(BK, p.Sk - k0);
        for (int idx = int(tid); idx < lim * p.Dh; idx += 128) {
            int r = idx / p.Dh, c = idx - r * p.Dh; sK[r * p.Dh + c] = kb[size_t(k0 + r) * Dq + c];
        }
        for (int idx = int(tid); idx < lim * p.Dv; idx += 128) {
            int r = idx / p.Dv, c = idx - r * p.Dv; sV[r * p.Dv + c] = vb[size_t(k0 + r) * Do + c];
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
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dv) acc[j] = fma(w, float(sV[r * p.Dv + d]), acc[j] * alpha); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid) {
        float inv = 1.0f / max(l_i, 1e-20f);
        device half* dst = Out + (size_t(b) * p.Sq + qi) * Do + h * p.Dv;
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < p.Dv) dst[d] = half(acc[j] * inv); }
    }
}

kernel void sam23_add_bias_f16(
    device half* x [[buffer(0)]], device const float* b [[buffer(1)]],
    constant Sam23BiasParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    size_t idx = size_t(m) * p.D + d;
    x[idx] = half(float(x[idx]) + b[d]);
}

kernel void sam23_copy_f32(
    device const float* s [[buffer(0)]], device float* d [[buffer(1)]],
    constant int& n [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) d[gid] = s[gid];
}
