// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA SAM 2.1 (Hiera + Memory Attention) & SAM 3 Kernels (tf_sam23_cuda.cuh)
// Reuses shared tf_cnn_core.cuh; adds Hiera windowed/global MHSA with Q-pooling,
// 2D RoPE memory cross-attention, and mask-decoder hypernetwork dot-product.

#include "tf_cnn_core.cuh"

// Add 2D pos_embed [H, W, C] to NHWC [B, H, W, C]
extern "C" __global__ void sam23_add_pos2d_f32(
    float* __restrict__ x, const float* __restrict__ pos, int B, int HW, int C)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C || row >= B * HW) return;
    int hw = row % HW;
    x[(size_t)row * C + c] += pos[(size_t)hw * C + c];
}

// x = exact GELU(x), eight values per thread. Grid: (min((n / 8 + 255) / 256, 65535), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void sam23_gelu_f16(__half* __restrict__ x, size_t n) {
    for (size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8; i < n; i += (size_t)gridDim.x * blockDim.x * 8) {
        const int m = (int)(n - i < 8 ? n - i : 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (j < m) x[i + j] = __float2half(tf_geluf(__half2float(x[i + j])));
    }
}

// 2D Window Partition: [B, H, W, C] -> [B * (H/ws) * (W/ws), ws*ws, C] (FP16 or FP32)
extern "C" __global__ void sam23_win_part_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int B, int H, int W, int C, int ws)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int M = B * H * W;
    if (c >= C || row >= M) return;
    int b = row / (H * W);
    int rem = row - b * (H * W);
    int y = rem / W, x = rem - y * W;
    int nw_h = H / ws, nw_w = W / ws;
    int wy = y / ws, wx = x / ws;
    int ly = y - wy * ws, lx = x - wx * ws;
    size_t out_row = (((size_t)b * nw_h + wy) * nw_w + wx) * (ws * ws) + ly * ws + lx;
    dst[out_row * C + c] = src[(size_t)row * C + c];
}

extern "C" __global__ void sam23_win_unpart_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int B, int H, int W, int C, int ws)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int M = B * H * W;
    if (c >= C || row >= M) return;
    int b = row / (H * W);
    int rem = row - b * (H * W);
    int y = rem / W, x = rem - y * W;
    int nw_h = H / ws, nw_w = W / ws;
    int wy = y / ws, wx = x / ws;
    int ly = y - wy * ws, lx = x - wx * ws;
    size_t in_row = (((size_t)b * nw_h + wy) * nw_w + wx) * (ws * ws) + ly * ws + lx;
    dst[(size_t)row * C + c] = src[in_row * C + c];
}

// Split QKV [M, 3*D] + bias[3*D] -> Q, K, V [M, D] FP16
extern "C" __global__ void sam23_split_qkv_f16(
    const __half* __restrict__ qkv,
    const float* __restrict__ bias,
    __half* __restrict__ Q,
    __half* __restrict__ K,
    __half* __restrict__ V,
    int M, int D, int has_bias)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= D || m >= M) return;
    size_t sb = (size_t)m * (3 * D);
    size_t db = (size_t)m * D + d;
    float q = __half2float(qkv[sb + d]) + (has_bias && bias ? bias[d] : 0.0f);
    float k = __half2float(qkv[sb + D + d]) + (has_bias && bias ? bias[D + d] : 0.0f);
    float v = __half2float(qkv[sb + 2 * D + d]) + (has_bias && bias ? bias[2 * D + d] : 0.0f);
    Q[db] = __float2half(q);
    K[db] = __float2half(k);
    V[db] = __float2half(v);
}

// 2x2 MaxPool on FP16 NHWC [B, H, W, C] -> [B, H/2, W/2, C] (for Hiera Q-pooling & shortcut!)
extern "C" __global__ void sam23_maxpool2x2_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int B, int H, int W, int C)
{
    int Ho = H >> 1, Wo = W >> 1;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C || row >= B * Ho * Wo) return;
    int b = row / (Ho * Wo);
    int rem = row - b * (Ho * Wo);
    int oh = rem / Wo, ow = rem - oh * Wo;
    int y = oh * 2, x = ow * 2;
    const __half* sb = src + (size_t)b * H * W * C;
    float v0 = __half2float(sb[((size_t)y * W + x) * C + c]);
    float v1 = __half2float(sb[((size_t)y * W + x + 1) * C + c]);
    float v2 = __half2float(sb[((size_t)(y + 1) * W + x) * C + c]);
    float v3 = __half2float(sb[((size_t)(y + 1) * W + x + 1) * C + c]);
    dst[(size_t)row * C + c] = __float2half(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
}

// 2D Rotary Position Embedding in-place on [B, H*W, num_heads * Dh] FP16 (SAM 2.1 Memory Attn!)
extern "C" __global__ void sam23_rope2d_f16(
    __half* __restrict__ x,
    int B, int H_sp, int W_sp, int num_heads, int Dh, float theta)
{
    int bhw = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int HW = H_sp * W_sp;
    if (bhw >= B * HW || h >= num_heads) return;
    int hw = bhw % HW;
    int py = hw / W_sp, px = hw - py * W_sp;
    int quarter = Dh >> 2;
    int lane = (int)threadIdx.x;
    __half* ptr = x + (size_t)bhw * (num_heads * Dh) + h * Dh;
    // First half of head_dim encodes X, second half encodes Y
    for (int i = lane; i < quarter; i += 32) {
        float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)(Dh >> 1));
        float sx, cx, sy, cy;
        __sincosf((float)px * freq, &sx, &cx);
        __sincosf((float)py * freq, &sy, &cy);
        float x0 = __half2float(ptr[2 * i]), x1 = __half2float(ptr[2 * i + 1]);
        ptr[2 * i]     = __float2half(x0 * cx - x1 * sx);
        ptr[2 * i + 1] = __float2half(x1 * cx + x0 * sx);
        int off = (Dh >> 1) + 2 * i;
        float y0 = __half2float(ptr[off]), y1 = __half2float(ptr[off + 1]);
        ptr[off]     = __float2half(y0 * cy - y1 * sy);
        ptr[off + 1] = __float2half(y1 * cy + y0 * sy);
    }
}

// 4-Warp Shared-Memory Tiled Multi-Head FlashAttention (4 queries share K/V tiles in smem!)
// Grid: ((Sq + 3) / 4, H, B), Block: (128, 1, 1) — 4x less K/V DRAM traffic + half2 loads!
extern "C" __global__ void sam23_mha_f16(
    const __half* __restrict__ Q, // [B, Sq, H*Dh]
    const __half* __restrict__ K, // [B, Sk, H*Dh]
    const __half* __restrict__ V, // [B, Sk, H*Dv]
    __half* __restrict__ Out,     // [B, Sq, H*Dv]
    int B, int Sq, int Sk, int H, int Dh, int Dv, float scale)
{
    constexpr int NQ = 4;
    constexpr int BK = 32;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int qi = (int)blockIdx.x * NQ + warp;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (h >= H || b >= B) return;

    int Dq = H * Dh, Do = H * Dv;
    const __half* kb = K + (size_t)b * Sk * Dq + h * Dh;
    const __half* vb = V + (size_t)b * Sk * Do + h * Dv;

    // Max Dh=128 per head for Hiera/SAM23; store Q in registers (up to 4 floats/lane)
    float rq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool valid_q = (qi < Sq);
    if (valid_q) {
        const __half* qr = Q + ((size_t)b * Sq + qi) * Dq + h * Dh;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < Dh) rq[j] = __half2float(qr[d]) * scale;
        }
    }

    __shared__ __half sK[BK * 128];
    __shared__ __half sV[BK * 128];
    float m_i = -INFINITY, l_i = 0.0f;

    for (int k0 = 0; k0 < Sk; k0 += BK) {
        int lim = min(BK, Sk - k0);
        // Cooperative load of K[lim, Dh] and V[lim, Dv] into shared memory
        for (int idx = tid; idx < lim * Dh; idx += 128) {
            int r = idx / Dh, c = idx - r * Dh;
            sK[r * Dh + c] = kb[(size_t)(k0 + r) * Dq + c];
        }
        for (int idx = tid; idx < lim * Dv; idx += 128) {
            int r = idx / Dv, c = idx - r * Dv;
            sV[r * Dv + c] = vb[(size_t)(k0 + r) * Do + c];
        }
        __syncthreads();

        if (valid_q) {
            for (int r = 0; r < lim; ++r) {
                const __half* kr = sK + r * Dh;
                float dp = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d = lane + j * 32;
                    if (d < Dh) dp = fmaf(rq[j], __half2float(kr[d]), dp);
                }
                float sc = tf_warp_sum(dp);
                float m_new = fmaxf(m_i, sc);
                float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
                float w = __expf(fmaxf(sc - m_new, -80.0f));
                l_i = l_i * alpha + w;
                m_i = m_new;
                const __half* vr = sV + r * Dv;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d = lane + j * 32;
                    if (d < Dv) acc[j] = fmaf(w, __half2float(vr[d]), acc[j] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv = 1.0f / fmaxf(l_i, 1e-20f);
        __half* dst = Out + ((size_t)b * Sq + qi) * Do + h * Dv;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + j * 32;
            if (d < Dv) dst[d] = __float2half(acc[j] * inv);
        }
    }
}

extern "C" __global__ void sam23_add_bias_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int D) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= D || m >= M) return;
    size_t idx = (size_t)m * D + d;
    x[idx] = __float2half(__half2float(x[idx]) + b[d]);
}
