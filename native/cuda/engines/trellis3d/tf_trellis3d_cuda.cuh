// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA 3D Generation Kernels (tf_trellis3d_cuda.cuh)
// Covers Package 15: TRELLIS / TRELLIS.2 (Sparse Structure 3D Flow Transformer:
//   AdaLN-Zero + QK-RMSNorm + 3D RoPE + DINOv2 Cross-Attention) & Stable Fast 3D (Triplane Transformer).

#include "tf_cnn_core.cuh"

// Register-cached float4 vectorized LayerNorm + AdaLN modulation: out_f16 = norm(x) * (1 + scale) + shift
// Grid: (M, 1, 1), Block: (tpg, 1, 1)
extern "C" __global__ void t3d_adaln_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ shift, // [B, D]
    const float* __restrict__ scale, // [B, D]
    __half* __restrict__ out_f16,
    int B, int S, int D, float eps)
{
    int m = (int)blockIdx.x;
    if (m >= B * S) return;
    int b = m / S;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = x + (size_t)m * D;
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;

    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(row);
        float4 loc[4];
        float s1 = 0.0f, s2 = 0.0f;
        int cnt = 0;
        for (int i = tid; i < D4; i += tpg) {
            float4 v = r4[i];
            if (cnt < 4) loc[cnt] = v;
            cnt++;
            s1 += v.x + v.y + v.z + v.w;
            s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
        int wid = tid >> 5, nw = tpg >> 5;
        if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
        __syncthreads();
        if (tid == 0) {
            float ts1 = 0.0f, ts2 = 0.0f;
            for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
            float mean = ts1 / (float)D;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)D - mean * mean, 0.0f) + eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        const float4* sh4 = reinterpret_cast<const float4*>(shift + (size_t)b * D);
        const float4* sc4 = reinterpret_cast<const float4*>(scale + (size_t)b * D);
        uint2* o4 = reinterpret_cast<uint2*>(out_f16 + (size_t)m * D);
        int idx = 0;
        for (int i = tid; i < D4; i += tpg) {
            float4 v = (idx < 4) ? loc[idx] : r4[i];
            idx++;
            float4 sh = sh4[i], sc = sc4[i];
            float4 o = make_float4(
                (v.x - mean) * inv * (1.0f + sc.x) + sh.x,
                (v.y - mean) * inv * (1.0f + sc.y) + sh.y,
                (v.z - mean) * inv * (1.0f + sc.z) + sh.z,
                (v.w - mean) * inv * (1.0f + sc.w) + sh.w);
            o4[i] = tf_pack_float4_u2(o);
        }
        return;
    }

    float s1 = 0.0f, s2 = 0.0f;
    for (int d = tid; d < D; d += tpg) { float v = row[d]; s1 += v; s2 += v * v; }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / (float)D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)D - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    const float* sh = shift + (size_t)b * D;
    const float* sc = scale + (size_t)b * D;
    __half* dst = out_f16 + (size_t)m * D;
    for (int d = tid; d < D; d += tpg) {
        float n = (row[d] - mean) * inv;
        dst[d] = __float2half(n * (1.0f + sc[d]) + sh[d]);
    }
}

// t3d_gate_res_vec4_f32 and the normalisation that follows it, in one pass over the row (D a multiple of 4):
//   x += gate * (delta + bias); out = norm(x) * (1 + scale) + shift with [B, D] scale and shift (adaptive), or norm(x) * scale + shift.
// Grid: (M, 1, 1), Block: (tpg, 1, 1), tpg * 16 >= D
extern "C" __global__ void t3d_gate_norm_f32_to_f16(
    float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ bias, const float* __restrict__ gate,
    const float* __restrict__ shift, const float* __restrict__ scale, int adaptive,
    __half* __restrict__ out_f16, int B, int S, int D, float eps)
{
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x, tpg = (int)blockDim.x, D4 = D >> 2;
    if (m >= B * S) return;
    const int b = m / S;
    float4* x4 = reinterpret_cast<float4*>(x) + (size_t)m * D4;
    const float4* d4 = reinterpret_cast<const float4*>(delta) + (size_t)m * D4;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4* g4 = reinterpret_cast<const float4*>(gate) + (size_t)b * D4;
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    float4 loc[4];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        float4 v = x4[i], d = d4[i], bv = b4[i], g = g4[i];
        v.x = fmaf(g.x, d.x + bv.x, v.x); v.y = fmaf(g.y, d.y + bv.y, v.y);
        v.z = fmaf(g.z, d.z + bv.z, v.z); v.w = fmaf(g.w, d.w + bv.w, v.w);
        x4[i] = v; loc[j] = v;
        s1 += v.x + v.y + v.z + v.w;
        s2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) { sm1[tid >> 5] = s1; sm2[tid >> 5] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < (tpg >> 5); ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        const float mean = ts1 / (float)D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)D - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    const float mean = s_mean, inv = s_inv, one = adaptive ? 1.0f : 0.0f;
    const float4* sh4 = reinterpret_cast<const float4*>(shift) + (adaptive ? (size_t)b * D4 : 0);
    const float4* sc4 = reinterpret_cast<const float4*>(scale) + (adaptive ? (size_t)b * D4 : 0);
    uint2* o4 = reinterpret_cast<uint2*>(out_f16) + (size_t)m * D4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 v = loc[j], sh = sh4[i], sc = sc4[i];
        o4[i] = tf_pack_float4_u2(make_float4(
            (v.x - mean) * inv * (one + sc.x) + sh.x, (v.y - mean) * inv * (one + sc.y) + sh.y,
            (v.z - mean) * inv * (one + sc.z) + sh.z, (v.w - mean) * inv * (one + sc.w) + sh.w));
    }
}

// Vectorized float4 AdaLN-Zero gated residual add: res[m, d] += gate[b, d] * (delta[m, d] + bias[d])
extern "C" __global__ void t3d_gate_res_vec4_f32(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ gate,
    int B, int S, int D)
{
    int D4 = D >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= D4 || m >= B * S) return;
    int b = m / S;
    size_t i4 = (size_t)m * D4 + c4;
    float4 dv = reinterpret_cast<const float4*>(delta)[i4];
    if (bias) {
        float4 bv = reinterpret_cast<const float4*>(bias)[c4];
        dv.x += bv.x; dv.y += bv.y; dv.z += bv.z; dv.w += bv.w;
    }
    float4 gv = reinterpret_cast<const float4*>(gate)[(size_t)b * D4 + c4];
    float4 rv = reinterpret_cast<const float4*>(res)[i4];
    rv.x = fmaf(gv.x, dv.x, rv.x); rv.y = fmaf(gv.y, dv.y, rv.y);
    rv.z = fmaf(gv.z, dv.z, rv.z); rv.w = fmaf(gv.w, dv.w, rv.w);
    reinterpret_cast<float4*>(res)[i4] = rv;
}

// Fused AdaLN-Zero gated residual add: res[m, d] += gate[b, d] * (delta[m, d] + bias[d])
extern "C" __global__ void t3d_gate_res_f32(
    float* __restrict__ res,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ gate, // [B, D]
    int B, int S, int D)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= D || m >= B * S) return;
    int b = m / S;
    size_t i = (size_t)m * D + d;
    float v = delta[i] + (bias ? bias[d] : 0.0f);
    res[i] = fmaf(gate[(size_t)b * D + d], v, res[i]);
}

// Split AdaLN K*D modulation vector [B, K*D] + bias -> [K, B, D] (contiguous [B, D] per slot for any B!)
extern "C" __global__ void t3d_split_mod6_f32(
    const float* __restrict__ src, const float* __restrict__ bias,
    float* __restrict__ dst, int B, int K, int D)
{
    int kd = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int b = (int)blockIdx.y;
    if (kd >= K * D || b >= B) return;
    int k = kd / D, d = kd - k * D;
    float v = src[(size_t)b * (K * D) + kd] + (bias ? bias[kd] : 0.0f);
    dst[((size_t)k * B + b) * D + d] = v;
}

// Fused QKV split + bias + optional QK-RMSNorm + 3D RoPE on voxel coordinates coords[B, S, 3] (x, y, z)!
// Grid: (B*S, H, 1), Block: (32, 1, 1)
extern "C" __global__ void t3d_qkv_qknorm_rope3d_f16(
    const __half* __restrict__ qkv, const float* __restrict__ bias,
    const float* __restrict__ q_nw, const float* __restrict__ k_nw,
    const float* __restrict__ coords, // [B, S, 3] float32 (x, y, z)
    __half* __restrict__ Q, __half* __restrict__ K, __half* __restrict__ V,
    int B, int S, int H, int Dh, int has_qk_norm, int has_rope3d, float theta, float eps)
{
    int m = (int)blockIdx.x, h = (int)blockIdx.y, lane = (int)threadIdx.x;
    if (m >= B * S || h >= H) return;
    int D = H * Dh;
    const __half* srow = qkv + (size_t)m * (3 * D);
    __shared__ float sq[128], sk[128];
    for (int d = lane; d < Dh; d += 32) {
        int ch = h * Dh + d;
        sq[d] = __half2float(srow[ch]) + (bias ? bias[ch] : 0.0f);
        sk[d] = __half2float(srow[D + ch]) + (bias ? bias[D + ch] : 0.0f);
        float sv = __half2float(srow[2 * D + ch]) + (bias ? bias[2 * D + ch] : 0.0f);
        V[(size_t)m * D + ch] = __float2half(sv);
    }
    __syncwarp();
    if (has_qk_norm) {
        float rq = 0.0f, rk = 0.0f;
        for (int d = lane; d < Dh; d += 32) { rq += sq[d] * sq[d]; rk += sk[d] * sk[d]; }
        float iq = rsqrtf(tf_warp_sum(rq) / (float)Dh + eps);
        float ik = rsqrtf(tf_warp_sum(rk) / (float)Dh + eps);
        for (int d = lane; d < Dh; d += 32) {
            sq[d] = sq[d] * iq * q_nw[d];
            sk[d] = sk[d] * ik * k_nw[d];
        }
        __syncwarp();
    }
    if (has_rope3d && coords) {
        // Split Dh into 3 equal rotary bands of size r_dim (even, 3*r_dim <= Dh) for (x, y, z)
        int r_pairs = (Dh / 6); // pairs per axis
        float cx = coords[(size_t)m * 3 + 0];
        float cy = coords[(size_t)m * 3 + 1];
        float cz = coords[(size_t)m * 3 + 2];
        float ax[3] = { cx, cy, cz };
        for (int a = 0; a < 3; ++a) {
            int base = a * (2 * r_pairs);
            for (int i = lane; i < r_pairs; i += 32) {
                float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)(2 * r_pairs));
                float sn, cs;
                __sincosf(ax[a] * freq, &sn, &cs);
                int i0 = base + 2 * i, i1 = i0 + 1;
                float q0 = sq[i0], q1 = sq[i1];
                sq[i0] = q0 * cs - q1 * sn; sq[i1] = q1 * cs + q0 * sn;
                float k0 = sk[i0], k1 = sk[i1];
                sk[i0] = k0 * cs - k1 * sn; sk[i1] = k1 * cs + k0 * sn;
            }
        }
        __syncwarp();
    }
    for (int d = lane; d < Dh; d += 32) {
        int ch = h * Dh + d;
        Q[(size_t)m * D + ch] = __float2half(sq[d]);
        K[(size_t)m * D + ch] = __float2half(sk[d]);
    }
}

extern "C" __global__ void t3d_add_bias_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int D) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= D || m >= M) return;
    size_t i = (size_t)m * D + d;
    x[i] = __float2half(__half2float(x[i]) + b[d]);
}

// y = gelu_tanh(x + b), for a bias that cuBLASLt cannot take in FP16. Grid: ((N + 63) / 64, min((M + 3) / 4, 65535), 1), Block: (64, 4, 1)
extern "C" __global__ void t3d_bias_gelu_tanh_f32_to_f16(
    const float* __restrict__ x, const float* __restrict__ b, __half* __restrict__ y, int M, int N)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t i = (size_t)m * N + n;
        y[i] = __float2half(tf_gelu_tanhf(x[i] + b[n]));
    }
}

// 4-Warp Shared-Memory Tiled Multi-Head FlashAttention
extern "C" __global__ void t3d_mha_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out, int B, int Sq, int Sk, int H, int Dh, float scale)
{
    constexpr int NQ = 4, BK = 32;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int qi = (int)blockIdx.x * NQ + warp, h = (int)blockIdx.y, b = (int)blockIdx.z;
    if (h >= H || b >= B) return;
    int D = H * Dh;
    const __half* kb = K + (size_t)b * Sk * D + h * Dh;
    const __half* vb = V + (size_t)b * Sk * D + h * Dh;
    float rq[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    bool valid = (qi < Sq);
    if (valid) {
        const __half* qr = Q + ((size_t)b * Sq + qi) * D + h * Dh;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < Dh) rq[j] = __half2float(qr[d]) * scale; }
    }
    __shared__ __half sK[BK * 128], sV[BK * 128];
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k0 = 0; k0 < Sk; k0 += BK) {
        int lim = min(BK, Sk - k0);
        for (int idx = tid; idx < lim * Dh; idx += 128) {
            int r = idx / Dh, c = idx - r * Dh;
            sK[r * Dh + c] = kb[(size_t)(k0 + r) * D + c];
            sV[r * Dh + c] = vb[(size_t)(k0 + r) * D + c];
        }
        __syncthreads();
        if (valid) {
            for (int r = 0; r < lim; ++r) {
                const __half* kr = sK + r * Dh;
                float dp = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < Dh) dp = fmaf(rq[j], __half2float(kr[d]), dp); }
                float sc = tf_warp_sum(dp);
                float m_new = fmaxf(m_i, sc);
                float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
                float w = __expf(fmaxf(sc - m_new, -80.0f));
                l_i = l_i * alpha + w;
                m_i = m_new;
                const __half* vr = sV + r * Dh;
                #pragma unroll
                for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < Dh) acc[j] = fmaf(w, __half2float(vr[d]), acc[j] * alpha); }
            }
        }
        __syncthreads();
    }
    if (valid) {
        float inv = 1.0f / fmaxf(l_i, 1e-20f);
        __half* dst = Out + ((size_t)b * Sq + qi) * D + h * Dh;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < Dh) dst[d] = __float2half(acc[j] * inv); }
    }
}
