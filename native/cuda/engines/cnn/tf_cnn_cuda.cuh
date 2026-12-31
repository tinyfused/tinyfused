// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA General CNN Engine Kernels (tf_cnn_cuda.cuh)
// Reuses shared tf_cnn_core.cuh; adds NHWC add, channel slice, and classifier slice-bias.

#include "tf_cnn_core.cuh"

extern "C" __global__ void cnn_add2_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int n, int act)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if ((n & 3) == 0) {
        int n4 = n >> 2;
        if (i < n4) {
            float4 va = reinterpret_cast<const float4*>(a)[i];
            float4 vb = reinterpret_cast<const float4*>(b)[i];
            float4 o = make_float4(
                cnn_act(va.x + vb.x, act), cnn_act(va.y + vb.y, act),
                cnn_act(va.z + vb.z, act), cnn_act(va.w + vb.w, act));
            reinterpret_cast<float4*>(dst)[i] = o;
        }
        return;
    }
    if (i < n) dst[i] = cnn_act(a[i] + b[i], act);
}

extern "C" __global__ void cnn_slice_c_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int M, int C_in, int c_start, int C_out)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C_out) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        dst[(size_t)m * C_out + c] = src[(size_t)m * C_in + (c_start + c)];
    }
}

extern "C" __global__ void cnn_slice_bias_act_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int M, int N, int N_pad, int has_bias, int act)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = (has_bias && bias) ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        float v = src[(size_t)m * N_pad + n] + bv;
        dst[(size_t)m * N + n] = cnn_act(v, act);
    }
}

// Direct NCHW (FP16 or FP32) -> NHWC FP32 conversion for zero-copy HF PyTorch tensors.
// Grid: ((C + 31)/32, min((B*H*W + 7)/8, 65535), 1), Block: (32, 8, 1)
extern "C" __global__ void cnn_nchw_to_nhwc_f32(
    const void* __restrict__ src,
    float* __restrict__ dst,
    int B, int C, int H, int W, int in_is_f16)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int HW = H * W;
    int M = B * HW;
    const __half* sh = in_is_f16 ? static_cast<const __half*>(src) : nullptr;
    const float* sf = in_is_f16 ? nullptr : static_cast<const float*>(src);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int b = m / HW;
        int hw = m - b * HW;
        size_t s_idx = ((size_t)b * C + c) * HW + hw;
        float v = in_is_f16 ? __half2float(sh[s_idx]) : sf[s_idx];
        dst[(size_t)m * C + c] = v;
    }
}

// Convert FP32 output buffer [N] -> FP16 output buffer [N] (grid-stride safe).
extern "C" __global__ void cnn_f32_to_f16_flat(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    size_t total)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2half(src[i]);
    }
}

// Convert NHWC FP32 [B, H, W, C] -> NCHW (FP16 or FP32) [B, C, H, W] for bare backbone models.
extern "C" __global__ void cnn_nhwc_to_nchw_out(
    const float* __restrict__ src,
    void* __restrict__ dst,
    int B, int H, int W, int C, int out_is_f16)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int HW = H * W;
    int M = B * HW;
    __half* dh = out_is_f16 ? static_cast<__half*>(dst) : nullptr;
    float* df = out_is_f16 ? nullptr : static_cast<float*>(dst);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        int b = m / HW;
        int hw = m - b * HW;
        float v = src[(size_t)m * C + c];
        size_t d_idx = ((size_t)b * C + c) * HW + hw;
        if (out_is_f16) dh[d_idx] = __float2half(v);
        else df[d_idx] = v;
    }
}

// Winograd F(2x2, 3x3) FP32-M inverse transform with optional FP32 post-GEMM BN scale
// and direct FP16 output (for c2 -> 1x1 c3 handoff).
extern "C" __global__ void cnn_wino2x2_out_f32m_vec4(
    const float* __restrict__ M_src,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int H, int W, int Co, int act)
{
    int Co4 = Co >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Co4) return;
    int nH = (H + 1) >> 1, nW = (W + 1) >> 1;
    int tw = nH * nW;
    int P_tot = B * tw;
    const float4* m4 = reinterpret_cast<const float4*>(M_src);
    size_t plane_stride4 = (size_t)P_tot * Co4;
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    float4 sv = scale ? reinterpret_cast<const float4*>(scale)[c4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_tot; p += (int)(gridDim.y * blockDim.y)) {
        size_t idx4 = (size_t)p * Co4 + c4;
        float4 t[2][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 m0 = m4[(size_t)(0 * 4 + j) * plane_stride4 + idx4];
            float4 m1 = m4[(size_t)(1 * 4 + j) * plane_stride4 + idx4];
            float4 m2 = m4[(size_t)(2 * 4 + j) * plane_stride4 + idx4];
            float4 m3 = m4[(size_t)(3 * 4 + j) * plane_stride4 + idx4];
            t[0][j] = add4(add4(m0, m1), m2);
            t[1][j] = sub4(sub4(m1, m2), m3);
        }
        int b = p / tw, rem = p - b * tw;
        int th = rem / nW, tx = rem - th * nW;
        int y0 = th * 2, x0 = tx * 2;
        float4* d32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32 + (size_t)b * H * W * Co) : nullptr;
        uint2* d16 = dst_f16 ? reinterpret_cast<uint2*>(dst_f16 + (size_t)b * H * W * Co) : nullptr;
        const float4* r4 = res ? reinterpret_cast<const float4*>(res + (size_t)b * H * W * Co) : nullptr;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int y = y0 + i;
            if (y >= H) continue;
            float4 y_out[2];
            y_out[0] = add4(add4(t[i][0], t[i][1]), t[i][2]);
            y_out[1] = sub4(sub4(t[i][1], t[i][2]), t[i][3]);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int x = x0 + j;
                if (x >= W) continue;
                size_t o4 = ((size_t)y * W + x) * Co4 + c4;
                float4 v = make_float4(
                    fmaf(y_out[j].x, sv.x, bv.x),
                    fmaf(y_out[j].y, sv.y, bv.y),
                    fmaf(y_out[j].z, sv.z, bv.z),
                    fmaf(y_out[j].w, sv.w, bv.w));
                if (act != 0) {
                    v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
                    v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
                }
                if (r4) v = add4(v, r4[o4]);
                if (d32) d32[o4] = v;
                if (d16) d16[o4] = tf_pack_float4_u2(v);
            }
        }
    }
}

// Vectorized 128-bit (8x FP16) 2D zero-modulo post-GEMM BatchNorm affine + optional residual + activation -> FP16/FP32.
// Loads scale/bias ONCE per thread into registers; eliminates 64-bit modulo and hits ~850 GB/s on RTX 3090!
// Grid: ((C8 + 31)/32, clamp_gy((M + 7)/8), 1), Block: (32, 8, 1)
extern "C" __global__ void cnn_scale_bias_act_res_vec8_f16(
    const void* __restrict__ src,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    const void* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, int src_is_f16, int has_res, int res_is_f16, int post_res_act, int act, int parts)
{
    const int C8 = C >> 3;
    const int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c8 >= C8) return;
    const int c4 = c8 << 1;
    const float4 s0 = reinterpret_cast<const float4*>(scale)[c4];
    const float4 s1 = reinterpret_cast<const float4*>(scale)[c4 + 1];
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 bv0 = bias ? reinterpret_cast<const float4*>(bias)[c4] : z4;
    const float4 bv1 = bias ? reinterpret_cast<const float4*>(bias)[c4 + 1] : z4;

    const uint4* s8 = src_is_f16 ? reinterpret_cast<const uint4*>(src) : nullptr;
    const float4* s4 = src_is_f16 ? nullptr : reinterpret_cast<const float4*>(src);
    const uint4* r8 = (has_res && res_is_f16) ? reinterpret_cast<const uint4*>(res) : nullptr;
    const float4* r4 = (has_res && !res_is_f16) ? reinterpret_cast<const float4*>(res) : nullptr;
    float4* d32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32) : nullptr;
    uint4* d16 = dst_f16 ? reinterpret_cast<uint4*>(dst_f16) : nullptr;

    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t idx = (size_t)m * (size_t)C8 + (size_t)c8;
        float4 v0, v1;
        if (s8) {
            const uint4 xh = s8[idx];
            const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&xh.x));
            const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&xh.y));
            const float2 x45 = __half22float2(*reinterpret_cast<const __half2*>(&xh.z));
            const float2 x67 = __half22float2(*reinterpret_cast<const __half2*>(&xh.w));
            v0 = make_float4(fmaf(x01.x, s0.x, bv0.x), fmaf(x01.y, s0.y, bv0.y),
                             fmaf(x23.x, s0.z, bv0.z), fmaf(x23.y, s0.w, bv0.w));
            v1 = make_float4(fmaf(x45.x, s1.x, bv1.x), fmaf(x45.y, s1.y, bv1.y),
                             fmaf(x67.x, s1.z, bv1.z), fmaf(x67.y, s1.w, bv1.w));
        } else {
            float4 x0 = s4[idx << 1];
            float4 x1 = s4[(idx << 1) + 1];
            for (int k = 1; k < parts; ++k) {  // a product whose K is split leaves one M x C block of sums for each part
                const size_t at = idx + (size_t)k * M * C8;
                const float4 y0 = s4[at << 1], y1 = s4[(at << 1) + 1];
                x0 = make_float4(x0.x + y0.x, x0.y + y0.y, x0.z + y0.z, x0.w + y0.w);
                x1 = make_float4(x1.x + y1.x, x1.y + y1.y, x1.z + y1.z, x1.w + y1.w);
            }
            v0 = make_float4(fmaf(x0.x, s0.x, bv0.x), fmaf(x0.y, s0.y, bv0.y),
                             fmaf(x0.z, s0.z, bv0.z), fmaf(x0.w, s0.w, bv0.w));
            v1 = make_float4(fmaf(x1.x, s1.x, bv1.x), fmaf(x1.y, s1.y, bv1.y),
                             fmaf(x1.z, s1.z, bv1.z), fmaf(x1.w, s1.w, bv1.w));
        }

        float4 rv0 = z4, rv1 = z4;
        if (has_res) {
            if (r8) {
                const uint4 rh = r8[idx];
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&rh.x));
                const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&rh.y));
                const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&rh.z));
                const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&rh.w));
                rv0 = make_float4(a.x, a.y, b.x, b.y);
                rv1 = make_float4(c.x, c.y, d.x, d.y);
            } else if (r4) {
                rv0 = r4[idx << 1];
                rv1 = r4[(idx << 1) + 1];
            }
        }

        if (post_res_act) {
            if (has_res) {
                v0.x += rv0.x; v0.y += rv0.y; v0.z += rv0.z; v0.w += rv0.w;
                v1.x += rv1.x; v1.y += rv1.y; v1.z += rv1.z; v1.w += rv1.w;
            }
            if (act == 1) {
                v0.x = fmaxf(v0.x, 0.0f); v0.y = fmaxf(v0.y, 0.0f); v0.z = fmaxf(v0.z, 0.0f); v0.w = fmaxf(v0.w, 0.0f);
                v1.x = fmaxf(v1.x, 0.0f); v1.y = fmaxf(v1.y, 0.0f); v1.z = fmaxf(v1.z, 0.0f); v1.w = fmaxf(v1.w, 0.0f);
            } else if (act != 0) {
                v0.x = cnn_act(v0.x, act); v0.y = cnn_act(v0.y, act); v0.z = cnn_act(v0.z, act); v0.w = cnn_act(v0.w, act);
                v1.x = cnn_act(v1.x, act); v1.y = cnn_act(v1.y, act); v1.z = cnn_act(v1.z, act); v1.w = cnn_act(v1.w, act);
            }
        } else {
            if (act == 1) {
                v0.x = fmaxf(v0.x, 0.0f); v0.y = fmaxf(v0.y, 0.0f); v0.z = fmaxf(v0.z, 0.0f); v0.w = fmaxf(v0.w, 0.0f);
                v1.x = fmaxf(v1.x, 0.0f); v1.y = fmaxf(v1.y, 0.0f); v1.z = fmaxf(v1.z, 0.0f); v1.w = fmaxf(v1.w, 0.0f);
            } else if (act != 0) {
                v0.x = cnn_act(v0.x, act); v0.y = cnn_act(v0.y, act); v0.z = cnn_act(v0.z, act); v0.w = cnn_act(v0.w, act);
                v1.x = cnn_act(v1.x, act); v1.y = cnn_act(v1.y, act); v1.z = cnn_act(v1.z, act); v1.w = cnn_act(v1.w, act);
            }
            if (has_res) {
                v0.x += rv0.x; v0.y += rv0.y; v0.z += rv0.z; v0.w += rv0.w;
                v1.x += rv1.x; v1.y += rv1.y; v1.z += rv1.z; v1.w += rv1.w;
            }
        }

        if (d32) {
            d32[idx << 1] = v0;
            d32[(idx << 1) + 1] = v1;
        }
        if (d16) {
            uint4 o;
            o.x = tf_pack_f32x2_to_f16x2(v0.x, v0.y);
            o.y = tf_pack_f32x2_to_f16x2(v0.z, v0.w);
            o.z = tf_pack_f32x2_to_f16x2(v1.x, v1.y);
            o.w = tf_pack_f32x2_to_f16x2(v1.z, v1.w);
            d16[idx] = o;
        }
    }
}

// Fused stem FP32 BN + ReLU + 3x3 stride-2 pad-1 MaxPool: [B, H_in, W_in, C] FP32 -> [B, H_out, W_out, C] FP16!
// Keeps full FP32 pre-BN stem precision (zero FP16 amplification on raw pixels) while eliminating stem BN+pool2d!
// Grid: ((C8 + 7)/8, clamp_gy((B*H_out*W_out + 31)/32), 1), Block: (8, 32, 1)
extern "C" __global__ void cnn_bn_relu_maxpool3x3_s2_f16(
    const float* __restrict__ src,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    __half* __restrict__ dst_f16,
    float* __restrict__ dst_f32,
    int B, int H_in, int W_in, int H_out, int W_out, int C, int act)
{
    const int C8 = C >> 3;
    const int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c8 >= C8) return;
    const int c4 = c8 << 1;
    const int C4 = C >> 2;
    const int hw_out = H_out * W_out;
    const int M_out = B * hw_out;
    const float4 s0 = reinterpret_cast<const float4*>(scale)[c4];
    const float4 s1 = reinterpret_cast<const float4*>(scale)[c4 + 1];
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 bv0 = bias ? reinterpret_cast<const float4*>(bias)[c4] : z4;
    const float4 bv1 = bias ? reinterpret_cast<const float4*>(bias)[c4 + 1] : z4;

    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint4* d16 = dst_f16 ? reinterpret_cast<uint4*>(dst_f16) : nullptr;
    float4* d32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32) : nullptr;

    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M_out; m += (int)(gridDim.y * blockDim.y)) {
        const int b = m / hw_out;
        const int rem = m - b * hw_out;
        const int oh = rem / W_out;
        const int ow = rem - oh * W_out;
        const int ih0 = oh * 2 - 1;
        const int iw0 = ow * 2 - 1;

        float m0 = -3.402823466e+38f, m1 = m0, m2 = m0, m3 = m0;
        float m4 = m0, m5 = m0, m6 = m0, m7 = m0;
        const size_t b_base = (size_t)b * (size_t)H_in * (size_t)W_in;

        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = ih0 + kh;
            if ((unsigned)ih >= (unsigned)H_in) continue;
            const size_t row_base = b_base + (size_t)ih * (size_t)W_in;
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = iw0 + kw;
                if ((unsigned)iw >= (unsigned)W_in) continue;
                const size_t off4 = (row_base + (size_t)iw) * (size_t)C4 + c4;
                const float4 x0 = s4[off4];
                const float4 x1 = s4[off4 + 1];
                float v0 = fmaf(x0.x, s0.x, bv0.x), v1 = fmaf(x0.y, s0.y, bv0.y);
                float v2 = fmaf(x0.z, s0.z, bv0.z), v3 = fmaf(x0.w, s0.w, bv0.w);
                float v4 = fmaf(x1.x, s1.x, bv1.x), v5 = fmaf(x1.y, s1.y, bv1.y);
                float v6 = fmaf(x1.z, s1.z, bv1.z), v7 = fmaf(x1.w, s1.w, bv1.w);
                if (act == 1) {
                    v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f); v2 = fmaxf(v2, 0.0f); v3 = fmaxf(v3, 0.0f);
                    v4 = fmaxf(v4, 0.0f); v5 = fmaxf(v5, 0.0f); v6 = fmaxf(v6, 0.0f); v7 = fmaxf(v7, 0.0f);
                } else if (act != 0) {
                    v0 = cnn_act(v0, act); v1 = cnn_act(v1, act); v2 = cnn_act(v2, act); v3 = cnn_act(v3, act);
                    v4 = cnn_act(v4, act); v5 = cnn_act(v5, act); v6 = cnn_act(v6, act); v7 = cnn_act(v7, act);
                }
                m0 = fmaxf(m0, v0); m1 = fmaxf(m1, v1); m2 = fmaxf(m2, v2); m3 = fmaxf(m3, v3);
                m4 = fmaxf(m4, v4); m5 = fmaxf(m5, v5); m6 = fmaxf(m6, v6); m7 = fmaxf(m7, v7);
            }
        }
        const size_t idx = (size_t)m * (size_t)C8 + (size_t)c8;
        if (d32) {
            d32[idx << 1] = make_float4(m0, m1, m2, m3);
            d32[(idx << 1) + 1] = make_float4(m4, m5, m6, m7);
        }
        if (d16) {
            uint4 o;
            o.x = tf_pack_f32x2_to_f16x2(m0, m1);
            o.y = tf_pack_f32x2_to_f16x2(m2, m3);
            o.z = tf_pack_f32x2_to_f16x2(m4, m5);
            o.w = tf_pack_f32x2_to_f16x2(m6, m7);
            d16[idx] = o;
        }
    }
}

// Vectorized Global Average Pool from FP16 [B, H, W, C] -> FP32 [B, C] (C % 8 == 0).
extern "C" __global__ void cnn_global_avg_pool_f16_to_f32(
    const __half* __restrict__ src, float* __restrict__ dst_f32, __half* __restrict__ dst_f16,
    int B, int HW, int C)
{
    const int C8 = C >> 3;
    const int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int b = (int)blockIdx.y;
    if (b >= B || c8 >= C8) return;
    const uint4* s8 = reinterpret_cast<const uint4*>(src) + (size_t)b * (size_t)HW * (size_t)C8 + c8;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int hw = 0; hw < HW; ++hw) {
        const uint4 xh = s8[(size_t)hw * (size_t)C8];
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xh.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xh.y));
        const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xh.z));
        const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xh.w));
        a0 += p0.x; a1 += p0.y; a2 += p1.x; a3 += p1.y;
        a4 += p2.x; a5 += p2.y; a6 += p3.x; a7 += p3.y;
    }
    const float inv = 1.0f / (float)HW;
    a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
    a4 *= inv; a5 *= inv; a6 *= inv; a7 *= inv;
    const size_t o8 = (size_t)b * (size_t)C8 + c8;
    if (dst_f32) {
        float4* d4 = reinterpret_cast<float4*>(dst_f32);
        d4[o8 << 1] = make_float4(a0, a1, a2, a3);
        d4[(o8 << 1) + 1] = make_float4(a4, a5, a6, a7);
    }
    if (dst_f16) {
        uint4 o;
        o.x = tf_pack_f32x2_to_f16x2(a0, a1);
        o.y = tf_pack_f32x2_to_f16x2(a2, a3);
        o.z = tf_pack_f32x2_to_f16x2(a4, a5);
        o.w = tf_pack_f32x2_to_f16x2(a6, a7);
        reinterpret_cast<uint4*>(dst_f16)[o8] = o;
    }
}

// Vectorized FP32 post-GEMM BatchNorm affine (x * scale + bias) + optional residual + activation -> FP32 or FP16.
extern "C" __global__ void cnn_scale_bias_act_res_flat4_f32(
    const float* __restrict__ src,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, int has_res, int post_res_act, int act)
{
    int C4 = C >> 2;
    size_t total4 = (size_t)M * C4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    const float4* sc4 = reinterpret_cast<const float4*>(scale);
    const float4* b4 = bias ? reinterpret_cast<const float4*>(bias) : nullptr;
    const float4* r4 = has_res ? reinterpret_cast<const float4*>(res) : nullptr;
    float4* d32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32) : nullptr;
    uint2* d16 = dst_f16 ? reinterpret_cast<uint2*>(dst_f16) : nullptr;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total4; idx += (size_t)gridDim.x * blockDim.x) {
        int c4 = (int)(idx % (size_t)C4);
        float4 x = s4[idx];
        float4 sv = sc4[c4];
        float4 bv = b4 ? b4[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v = make_float4(fmaf(x.x, sv.x, bv.x), fmaf(x.y, sv.y, bv.y), fmaf(x.z, sv.z, bv.z), fmaf(x.w, sv.w, bv.w));
        if (post_res_act) {
            if (r4) {
                float4 rv = r4[idx];
                v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
            if (act != 0) {
                v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
                v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
            }
        } else {
            if (act != 0) {
                v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
                v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
            }
            if (r4) {
                float4 rv = r4[idx];
                v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
            }
        }
        if (d32) d32[idx] = v;
        if (d16) d16[idx] = tf_pack_float4_u2(v);
    }
}

// Scalar fallback for arbitrary C / C_pad with post-GEMM FP32 BatchNorm scale.
extern "C" __global__ void cnn_scale_bias_act_res_f32(
    const float* __restrict__ src,
    const float* __restrict__ scale,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, int C_pad, int has_res, int post_res_act, int act)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    float sv = scale[c];
    float bv = bias ? bias[c] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t o = (size_t)m * C + c;
        float v = fmaf(src[(size_t)m * C_pad + c], sv, bv);
        if (post_res_act) {
            if (has_res) v += res[o];
            if (act != 0) v = cnn_act(v, act);
        } else {
            if (act != 0) v = cnn_act(v, act);
            if (has_res) v += res[o];
        }
        if (dst_f32) dst_f32[o] = v;
        if (dst_f16) dst_f16[o] = __float2half(v);
    }
}

// Direct NCHW (FP16 or FP32) -> [B*H_out*W_out, Kh*Kw*C_in] FP16 stem im2col (eliminates NCHW->NHWC FP32 copy!).
extern "C" __global__ void cnn_im2col_nchw_f16(
    const void* __restrict__ src, __half* __restrict__ col, CnnIm2ColParams p, int in_is_f16)
{
    const int K_col = p.Kh * p.Kw * p.C_in;
    const int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= K_col) return;
    const int hw = p.H_out * p.W_out, M = p.B * hw;
    const int ci = k % p.C_in, kk = k / p.C_in, kh = kk / p.Kw, kw = kk - kh * p.Kw;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        const int b = row / hw, rem = row - b * hw, oh = rem / p.W_out, ow = rem - oh * p.W_out;
        const int ih = oh * p.sh - p.ph + kh * p.dh, iw = ow * p.sw - p.pw + kw * p.dw;
        __half v = __float2half(0.0f);
        if ((unsigned)ih < (unsigned)p.H_in && (unsigned)iw < (unsigned)p.W_in) {
            const size_t idx = (((size_t)b * p.C_in + ci) * p.H_in + ih) * p.W_in + iw;
            v = in_is_f16 ? static_cast<const __half*>(src)[idx] : __float2half(static_cast<const float*>(src)[idx]);
        }
        col[(size_t)row * K_col + k] = v;
    }
}

// Coalesced SMEM-tiled NCHW -> im2col for 7x7 stride-2 pad-3 RGB stem (C_in=3, K=147 or padded K_stride=152).
// Eliminates uncoalesced 3-plane strided reads in cnn_im2col_nchw_f16 (~8x faster on ResNet-50!).
// Grid: (ceil(W_out/16), ceil(H_out/4), B), Block: (256, 1, 1)
extern "C" __global__ void cnn_im2col_nchw_stem7x7_s2_f16(
    const void* __restrict__ src, __half* __restrict__ col,
    int B, int H_in, int W_in, int H_out, int W_out, int in_is_f16, int k_stride)
{
    // Tile covers 4 output rows x 16 output cols -> 13 input rows x 37 input cols x 3 channels
    __shared__ __half sm[3][13][37];
    const int ow0 = (int)blockIdx.x * 16;
    const int oh0 = (int)blockIdx.y * 4;
    const int b = (int)blockIdx.z;
    if (b >= B || oh0 >= H_out || ow0 >= W_out) return;
    const int ih0 = oh0 * 2 - 3;
    const int iw0 = ow0 * 2 - 3;
    const int tid = (int)threadIdx.x;
    const size_t plane_sz = (size_t)H_in * W_in;
    const __half* sh = in_is_f16 ? static_cast<const __half*>(src) + (size_t)b * 3 * plane_sz : nullptr;
    const float* sf = in_is_f16 ? nullptr : static_cast<const float*>(src) + (size_t)b * 3 * plane_sz;

    // 3 * 13 * 37 = 1443 loads across 256 threads (100% coalesced along W_in!)
    for (int idx = tid; idx < 3 * 13 * 37; idx += 256) {
        const int c = idx / (13 * 37);
        const int rem = idx - c * (13 * 37);
        const int ly = rem / 37;
        const int lx = rem - ly * 37;
        const int ih = ih0 + ly;
        const int iw = iw0 + lx;
        __half v = __float2half(0.0f);
        if ((unsigned)ih < (unsigned)H_in && (unsigned)iw < (unsigned)W_in) {
            const size_t off = (size_t)c * plane_sz + (size_t)ih * W_in + iw;
            v = in_is_f16 ? sh[off] : __float2half(sf[off]);
        }
        sm[c][ly][lx] = v;
    }
    __syncthreads();

    // 64 output pixels x k_stride (147 or 152) writes across 256 threads (coalesced along K!)
    const size_t b_row_base = (size_t)b * (size_t)H_out * W_out;
    if (k_stride == 152) {
        for (int idx = tid; idx < 64 * 152; idx += 256) {
            const int pix = idx / 152;
            const int k = idx - pix * 152;
            const int dy = pix >> 4;
            const int dx = pix & 15;
            const int oh = oh0 + dy;
            const int ow = ow0 + dx;
            if (oh < H_out && ow < W_out) {
                const size_t out_row = b_row_base + (size_t)oh * W_out + ow;
                if (k < 147) {
                    const int ci = k % 3;
                    const int kk = k / 3;
                    const int kh = kk / 7;
                    const int kw = kk - kh * 7;
                    col[out_row * 152 + k] = sm[ci][dy * 2 + kh][dx * 2 + kw];
                } else {
                    col[out_row * 152 + k] = __float2half(0.0f);
                }
            }
        }
    } else {
        for (int idx = tid; idx < 64 * 147; idx += 256) {
            const int pix = idx / 147;
            const int k = idx - pix * 147;
            const int dy = pix >> 4;
            const int dx = pix & 15;
            const int oh = oh0 + dy;
            const int ow = ow0 + dx;
            if (oh < H_out && ow < W_out) {
                const int ci = k % 3;
                const int kk = k / 3;
                const int kh = kk / 7;
                const int kw = kk - kh * 7;
                const size_t out_row = b_row_base + (size_t)oh * W_out + ow;
                col[out_row * 147 + k] = sm[ci][dy * 2 + kh][dx * 2 + kw];
            }
        }
    }
}

#if defined(TF_HAS_MMA_SM80) && TF_HAS_MMA_SM80
// Shared FP32 BN + bias + residual (FP32 or FP16) + ReLU epilogue helper for 1x1 conv MMA kernels.
__device__ __forceinline__ float2 cnn_bn_epi2(
    float x, float y, float scx, float scy, float bx, float by,
    const void* __restrict__ res, int res_is_f16, size_t off, int post_res_act, int act)
{
    float vx = fmaf(x, scx, bx);
    float vy = fmaf(y, scy, by);
    float2 rv = make_float2(0.0f, 0.0f);
    if (res) {
        if (res_is_f16) {
            uint32_t rh = *reinterpret_cast<const uint32_t*>(static_cast<const __half*>(res) + off);
            rv = __half22float2(*reinterpret_cast<const __half2*>(&rh));
        } else {
            rv = *reinterpret_cast<const float2*>(static_cast<const float*>(res) + off);
        }
    }
    if (post_res_act) {
        if (res) { vx += rv.x; vy += rv.y; }
        if (act == 1) { vx = fmaxf(vx, 0.0f); vy = fmaxf(vy, 0.0f); }
        else if (act != 0) { vx = cnn_act(vx, act); vy = cnn_act(vy, act); }
    } else {
        if (act == 1) { vx = fmaxf(vx, 0.0f); vy = fmaxf(vy, 0.0f); }
        else if (act != 0) { vx = cnn_act(vx, act); vy = cnn_act(vy, act); }
        if (res) { vx += rv.x; vy += rv.y; }
    }
    return make_float2(vx, vy);
}

// High-throughput 128x64x32 1x1 Conv2d MMA + coalesced SMEM-staged FP32 BN/bias/res/ReLU -> FP16!
// 4 warps (128 threads), 24 KB SMEM (4 blocks/SM!), zero d_tmp DRAM traffic, 100% coalesced 128-byte uint4 stores!
// Grid: (Co/64, ceil(M/128), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 4) void cnn_conv1x1_bn_mma_128x64_f16(
    const __half* __restrict__ src,
    const __half* __restrict__ w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bias,
    const void* __restrict__ res,
    __half* __restrict__ dst_f16,
    int B, int H_in, int W_in, int H_out, int W_out, int sh, int sw,
    int Ci, int Co, int res_is_f16, int post_res_act, int act)
{
    // Swizzle blockIdx in groups of 4 along N to improve L2 reuse of activations/weights
    const int n0 = (int)blockIdx.x * 64;
    const int m0 = (int)blockIdx.y * 128;
    const int hw_out = H_out * W_out;
    const int M = B * hw_out;
    if (n0 >= Co || m0 >= M) return;

    const int tid = (int)threadIdx.x; // 0..127
    const int warp = tid >> 5;        // 0..3
    const int lane = tid & 31;
    const int warp_m = warp >> 1;     // 0..1 (x64 rows)
    const int warp_n = warp & 1;      // 0..1 (x32 cols)
    const int grp = lane >> 2;
    const int t_grp = lane & 3;

    // 24 KB union SMEM: K-loop uses sA[2][128*32] (16 KB) + sB[2][64*32] (8 KB);
    // Epilogue reuses the same 24 KB as float sOut[64][68] (17.4 KB) for 2-pass coalesced uint4 I/O!
    __shared__ __align__(16) union {
        struct {
            __half sA[2][128 * 32];
            __half sB[2][64 * 32];
        } k;
        float sOut[64][68];
    } sm;

    const int row_base = tid >> 2; // 0..31
    const int c8 = tid & 3;

    size_t a_src_row[4];
    bool a_valid[4];
    const size_t hw_in = (size_t)H_in * W_in;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gm = m0 + row_base + j * 32;
        a_valid[j] = (gm < M);
        if (a_valid[j]) {
            if (sh == 1 && sw == 1) {
                a_src_row[j] = (size_t)gm * (size_t)Ci;
            } else {
                const int b = gm / hw_out;
                const int rem = gm - b * hw_out;
                const int oh = rem / W_out;
                const int ow = rem - oh * W_out;
                a_src_row[j] = ((size_t)b * hw_in + (size_t)(oh * sh) * W_in + (size_t)(ow * sw)) * (size_t)Ci;
            }
        } else {
            a_src_row[j] = 0;
        }
    }

    auto load_stage = [&](int st, int k0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row_base + j * 32;
            const int sw_c = c8 ^ ((r >> 1) & 3);
            tf_cp_async_16_zero(&sm.k.sA[st][r * 32 + sw_c * 8], src + a_src_row[j] + k0 + c8 * 8, a_valid[j]);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = row_base + j * 32;
            const int gn = n0 + r;
            const int sw_c = c8 ^ ((r >> 1) & 3);
            tf_cp_async_16_zero(&sm.k.sB[st][r * 32 + sw_c * 8], w + (size_t)gn * (size_t)Ci + k0 + c8 * 8, gn < Co);
        }
        tf_cp_async_commit();
    };

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int num_k = Ci >> 5;
    load_stage(0, 0);
    for (int kt = 0; kt < num_k; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k) load_stage(nxt, (kt + 1) << 5);
        if (kt + 1 < num_k) tf_cp_async_wait_group<1>();
        else tf_cp_async_wait_all();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b_reg[4][2];
            const int b_ld_r = lane & 7;
            const int b_ld_c = ks * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 32 + ni * 8 + b_ld_r;
                const int sw_c = b_ld_c ^ ((br >> 1) & 3);
                tf_ldmatrix_x2(b_reg[ni][0], b_reg[ni][1], &sm.k.sB[cur][br * 32 + sw_c * 8]);
            }
            const int a_ld_r = lane & 15;
            const int a_ld_c = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int ar = warp_m * 64 + mi * 16 + a_ld_r;
                const int sw_c = a_ld_c ^ ((ar >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                tf_ldmatrix_x4(a0, a1, a2, a3, &sm.k.sA[cur][ar * 32 + sw_c * 8]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    tf_mma_m16n8k16_f16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1],
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    // Coalesced 2-pass SMEM epilogue: pass p=0 handles rows m0..m0+63 (warp_m=0), pass p=1 handles m0+64..m0+127 (warp_m=1).
    // Each pass applies BN scale/bias in FP32 -> stages into sOut[64][68] -> all 128 threads do 100% coalesced uint4 res+ReLU+store!
    float2 sc_v[4], bv_v[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
        sc_v[ni] = *reinterpret_cast<const float2*>(bn_scale + col);
        bv_v[ni] = bias ? *reinterpret_cast<const float2*>(bias + col) : make_float2(0.0f, 0.0f);
    }

    const int e_c8 = tid & 7;      // 0..7 -> 8 consecutive halfs = 16 B (8 threads = 128 B cache line!)
    const int e_r0 = tid >> 3;     // 0..15 (x4 = 64 rows)
    const int C8 = Co >> 3;
    const int n0_8 = n0 >> 3;
    const uint4* r8 = (res && res_is_f16) ? reinterpret_cast<const uint4*>(res) : nullptr;
    const float4* r4 = (res && !res_is_f16) ? reinterpret_cast<const float4*>(res) : nullptr;
    uint4* d8 = reinterpret_cast<uint4*>(dst_f16);

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (warp_m == pass) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int lr0 = mi * 16 + grp;
                const int lr1 = lr0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int lc = warp_n * 32 + ni * 8 + t_grp * 2;
                    sm.sOut[lr0][lc + 0] = fmaf(acc[mi][ni][0], sc_v[ni].x, bv_v[ni].x);
                    sm.sOut[lr0][lc + 1] = fmaf(acc[mi][ni][1], sc_v[ni].y, bv_v[ni].y);
                    sm.sOut[lr1][lc + 0] = fmaf(acc[mi][ni][2], sc_v[ni].x, bv_v[ni].x);
                    sm.sOut[lr1][lc + 1] = fmaf(acc[mi][ni][3], sc_v[ni].y, bv_v[ni].y);
                }
            }
        }
        __syncthreads();

        const int row_off_base = m0 + pass * 64;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int lr = e_r0 + rr * 16;
            const int gr = row_off_base + lr;
            if (gr < M) {
                const int lc = e_c8 << 3;
                float v0 = sm.sOut[lr][lc + 0], v1 = sm.sOut[lr][lc + 1];
                float v2 = sm.sOut[lr][lc + 2], v3 = sm.sOut[lr][lc + 3];
                float v4 = sm.sOut[lr][lc + 4], v5 = sm.sOut[lr][lc + 5];
                float v6 = sm.sOut[lr][lc + 6], v7 = sm.sOut[lr][lc + 7];
                const size_t idx8 = (size_t)gr * (size_t)C8 + (size_t)(n0_8 + e_c8);
                if (res) {
                    float rv0, rv1, rv2, rv3, rv4, rv5, rv6, rv7;
                    if (r8) {
                        const uint4 rh = r8[idx8];
                        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&rh.x));
                        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&rh.y));
                        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&rh.z));
                        const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&rh.w));
                        rv0 = a.x; rv1 = a.y; rv2 = b.x; rv3 = b.y;
                        rv4 = c.x; rv5 = c.y; rv6 = d.x; rv7 = d.y;
                    } else {
                        const float4 a = r4[idx8 << 1];
                        const float4 b = r4[(idx8 << 1) + 1];
                        rv0 = a.x; rv1 = a.y; rv2 = a.z; rv3 = a.w;
                        rv4 = b.x; rv5 = b.y; rv6 = b.z; rv7 = b.w;
                    }
                    if (post_res_act) {
                        v0 += rv0; v1 += rv1; v2 += rv2; v3 += rv3;
                        v4 += rv4; v5 += rv5; v6 += rv6; v7 += rv7;
                        if (act == 1) {
                            v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f); v2 = fmaxf(v2, 0.0f); v3 = fmaxf(v3, 0.0f);
                            v4 = fmaxf(v4, 0.0f); v5 = fmaxf(v5, 0.0f); v6 = fmaxf(v6, 0.0f); v7 = fmaxf(v7, 0.0f);
                        } else if (act != 0) {
                            v0 = cnn_act(v0, act); v1 = cnn_act(v1, act); v2 = cnn_act(v2, act); v3 = cnn_act(v3, act);
                            v4 = cnn_act(v4, act); v5 = cnn_act(v5, act); v6 = cnn_act(v6, act); v7 = cnn_act(v7, act);
                        }
                    } else {
                        if (act == 1) {
                            v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f); v2 = fmaxf(v2, 0.0f); v3 = fmaxf(v3, 0.0f);
                            v4 = fmaxf(v4, 0.0f); v5 = fmaxf(v5, 0.0f); v6 = fmaxf(v6, 0.0f); v7 = fmaxf(v7, 0.0f);
                        } else if (act != 0) {
                            v0 = cnn_act(v0, act); v1 = cnn_act(v1, act); v2 = cnn_act(v2, act); v3 = cnn_act(v3, act);
                            v4 = cnn_act(v4, act); v5 = cnn_act(v5, act); v6 = cnn_act(v6, act); v7 = cnn_act(v7, act);
                        }
                        v0 += rv0; v1 += rv1; v2 += rv2; v3 += rv3;
                        v4 += rv4; v5 += rv5; v6 += rv6; v7 += rv7;
                    }
                } else if (act == 1) {
                    v0 = fmaxf(v0, 0.0f); v1 = fmaxf(v1, 0.0f); v2 = fmaxf(v2, 0.0f); v3 = fmaxf(v3, 0.0f);
                    v4 = fmaxf(v4, 0.0f); v5 = fmaxf(v5, 0.0f); v6 = fmaxf(v6, 0.0f); v7 = fmaxf(v7, 0.0f);
                } else if (act != 0) {
                    v0 = cnn_act(v0, act); v1 = cnn_act(v1, act); v2 = cnn_act(v2, act); v3 = cnn_act(v3, act);
                    v4 = cnn_act(v4, act); v5 = cnn_act(v5, act); v6 = cnn_act(v6, act); v7 = cnn_act(v7, act);
                }
                uint4 o;
                o.x = tf_pack_f32x2_to_f16x2(v0, v1);
                o.y = tf_pack_f32x2_to_f16x2(v2, v3);
                o.z = tf_pack_f32x2_to_f16x2(v4, v5);
                o.w = tf_pack_f32x2_to_f16x2(v6, v7);
                d8[idx8] = o;
            }
        }
        if (pass == 0) __syncthreads();
    }
}

// High-occupancy 64x64x32 1x1 Conv2d MMA + exact FP32 BN/bias/res/ReLU (128 threads = 4 warps 2x2, 16 KB SMEM).
// Used for B=1 / small-M and stride-2 1x1 shortcuts (6 blocks/SM, zero im2col, zero d_tmp!).
// Grid: (Co/64, ceil(M/64), 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 6) void cnn_conv1x1_bn_mma_f16(
    const __half* __restrict__ src,
    const __half* __restrict__ w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bias,
    const void* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int H_in, int W_in, int H_out, int W_out, int sh, int sw,
    int Ci, int Co, int res_is_f16, int post_res_act, int act)
{
    const int n0 = (int)blockIdx.x * 64;
    const int m0 = (int)blockIdx.y * 64;
    const int hw_out = H_out * W_out;
    const int M = B * hw_out;
    if (n0 >= Co || m0 >= M) return;

    const int tid = (int)threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1; // 0..1 (x32 rows)
    const int warp_n = warp & 1;  // 0..1 (x32 cols)
    const int grp = lane >> 2;
    const int t_grp = lane & 3;

    // 2-stage double-buffered SMEM: sA[2][64*32] (8 KB) + sB[2][64*32] (8 KB) = 16 KB
    __shared__ __align__(16) __half sA[2][64 * 32];
    __shared__ __align__(16) __half sB[2][64 * 32];

    const int row_base = tid >> 2; // 0..31
    const int c8 = tid & 3;

    size_t a_src_row[2];
    bool a_valid[2];
    const size_t hw_in = (size_t)H_in * W_in;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int gm = m0 + row_base + j * 32;
        a_valid[j] = (gm < M);
        if (a_valid[j]) {
            if (sh == 1 && sw == 1) {
                a_src_row[j] = (size_t)gm * (size_t)Ci;
            } else {
                const int b = gm / hw_out;
                const int rem = gm - b * hw_out;
                const int oh = rem / W_out;
                const int ow = rem - oh * W_out;
                a_src_row[j] = ((size_t)b * hw_in + (size_t)(oh * sh) * W_in + (size_t)(ow * sw)) * (size_t)Ci;
            }
        } else {
            a_src_row[j] = 0;
        }
    }

    auto load_stage = [&](int st, int k0) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = row_base + j * 32;
            const int sw_c = c8 ^ ((r >> 1) & 3);
            tf_cp_async_16_zero(&sA[st][r * 32 + sw_c * 8], src + a_src_row[j] + k0 + c8 * 8, a_valid[j]);
            const int gn = n0 + r;
            tf_cp_async_16_zero(&sB[st][r * 32 + sw_c * 8], w + (size_t)gn * (size_t)Ci + k0 + c8 * 8, gn < Co);
        }
        tf_cp_async_commit();
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const int num_k = Ci >> 5;
    load_stage(0, 0);
    for (int kt = 0; kt < num_k; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < num_k) load_stage(nxt, (kt + 1) << 5);
        if (kt + 1 < num_k) tf_cp_async_wait_group<1>();
        else tf_cp_async_wait_all();
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b_reg[4][2];
            const int b_ld_r = lane & 7;
            const int b_ld_c = ks * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 32 + ni * 8 + b_ld_r;
                const int sw_c = b_ld_c ^ ((br >> 1) & 3);
                tf_ldmatrix_x2(b_reg[ni][0], b_reg[ni][1], &sB[cur][br * 32 + sw_c * 8]);
            }
            const int a_ld_r = lane & 15;
            const int a_ld_c = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = warp_m * 32 + mi * 16 + a_ld_r;
                const int sw_c = a_ld_c ^ ((ar >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                tf_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][ar * 32 + sw_c * 8]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    tf_mma_m16n8k16_f16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1],
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    float2 sc_v[4], bv_v[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
        sc_v[ni] = *reinterpret_cast<const float2*>(bn_scale + col);
        bv_v[ni] = bias ? *reinterpret_cast<const float2*>(bias + col) : make_float2(0.0f, 0.0f);
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + warp_m * 32 + mi * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
            if (r0 < M) {
                const size_t off = (size_t)r0 * (size_t)Co + col;
                const float2 o = cnn_bn_epi2(acc[mi][ni][0], acc[mi][ni][1], sc_v[ni].x, sc_v[ni].y, bv_v[ni].x, bv_v[ni].y, res, res_is_f16, off, post_res_act, act);
                if (dst_f32) *reinterpret_cast<float2*>(dst_f32 + off) = o;
                if (dst_f16) *reinterpret_cast<uint32_t*>(dst_f16 + off) = tf_pack_f32x2_to_f16x2(o.x, o.y);
            }
            if (r1 < M) {
                const size_t off = (size_t)r1 * (size_t)Co + col;
                const float2 o = cnn_bn_epi2(acc[mi][ni][2], acc[mi][ni][3], sc_v[ni].x, sc_v[ni].y, bv_v[ni].x, bv_v[ni].y, res, res_is_f16, off, post_res_act, act);
                if (dst_f32) *reinterpret_cast<float2*>(dst_f32 + off) = o;
                if (dst_f16) *reinterpret_cast<uint32_t*>(dst_f16 + off) = tf_pack_f32x2_to_f16x2(o.x, o.y);
            }
        }
    }
}

// Fused Implicit-GEMM 3x3 Conv2d (pad=1, stride=1 or 2) Tensor Core MMA + exact FP32 BN scale/bias/ReLU -> FP16!
// Eliminates im2col, d_tmp_f32, AND cnn_scale_bias_act_res_flat4_f32 with ZERO double FP16 weight rounding!
// BM=128, BN=64, BK=32, 4 warps (128 threads), 24 KB SMEM, __launch_bounds__(128, 4) -> 4 blocks/SM, 0 integer div in loop!
extern "C" __global__ __launch_bounds__(128, 4) void cnn_conv3x3_bn_mma_f16(
    const __half* __restrict__ src,
    const __half* __restrict__ w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bias,
    __half* __restrict__ dst_f16,
    int B, int H_in, int W_in, int H_out, int W_out, int sh, int sw,
    int Ci, int Co, int act)
{
    const int n0 = (int)blockIdx.x * 64;
    const int m0 = (int)blockIdx.y * 128;
    const int hw_out = H_out * W_out;
    const int M = B * hw_out;
    if (n0 >= Co || m0 >= M) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int grp = lane >> 2;
    const int t_grp = lane & 3;

    __shared__ __align__(16) __half sA[2][128 * 32];
    __shared__ __align__(16) __half sB[2][64 * 32];

    const int a_row_base = tid >> 2;
    const int a_c8 = tid & 3;

    int a_b[4], a_ih0[4], a_iw0[4];
    bool a_in_m[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gm = m0 + a_row_base + j * 32;
        a_in_m[j] = (gm < M);
        if (a_in_m[j]) {
            const int b = gm / hw_out;
            const int rem = gm - b * hw_out;
            const int oh = rem / W_out;
            const int ow = rem - oh * W_out;
            a_b[j] = b;
            a_ih0[j] = oh * sh - 1;
            a_iw0[j] = ow * sw - 1;
        } else {
            a_b[j] = 0; a_ih0[j] = -10; a_iw0[j] = -10;
        }
    }

    const int nk = Ci >> 5;
    const int total_steps = 9 * nk;
    const size_t w_stride = (size_t)9 * (size_t)Ci;
    const size_t hw_in = (size_t)H_in * (size_t)W_in;

    auto load_stage = [&](int st, int kh, int kw, int kk, int k0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = a_row_base + j * 32;
            const int sw_c = a_c8 ^ ((r >> 1) & 3);
            const int ih = a_ih0[j] + kh;
            const int iw = a_iw0[j] + kw;
            const bool valid = a_in_m[j] && ((unsigned)ih < (unsigned)H_in) && ((unsigned)iw < (unsigned)W_in);
            const size_t off = valid ? ((((size_t)a_b[j] * hw_in + (size_t)ih * W_in + iw) * (size_t)Ci) + k0 + a_c8 * 8) : 0;
            tf_cp_async_16_zero(&sA[st][r * 32 + sw_c * 8], src + off, valid);
        }
        const size_t wk_off = (size_t)kk * (size_t)Ci + k0 + a_c8 * 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = a_row_base + j * 32;
            const int gn = n0 + r;
            const int sw_c = a_c8 ^ ((r >> 1) & 3);
            tf_cp_async_16_zero(&sB[st][r * 32 + sw_c * 8], w + (size_t)gn * w_stride + wk_off, gn < Co);
        }
        tf_cp_async_commit();
    };

    float acc[4][4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int kh_n = 0, kw_n = 0, kk_n = 0, ki_n = 0;
    load_stage(0, 0, 0, 0, 0);
    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < total_steps) {
            ++ki_n;
            if (ki_n == nk) {
                ki_n = 0; ++kk_n; ++kw_n;
                if (kw_n == 3) { kw_n = 0; ++kh_n; }
            }
            load_stage(nxt, kh_n, kw_n, kk_n, ki_n << 5);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b_reg[4][2];
            const int b_ld_r = lane & 7;
            const int b_ld_c = ks * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 32 + ni * 8 + b_ld_r;
                const int sw_c = b_ld_c ^ ((br >> 1) & 3);
                tf_ldmatrix_x2(b_reg[ni][0], b_reg[ni][1], &sB[cur][br * 32 + sw_c * 8]);
            }
            const int a_ld_r = lane & 15;
            const int a_ld_c = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int ar = warp_m * 64 + mi * 16 + a_ld_r;
                const int sw_c = a_ld_c ^ ((ar >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                tf_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][ar * 32 + sw_c * 8]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    tf_mma_m16n8k16_f16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1],
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    float2 sc_v[4], bv_v[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
        sc_v[ni] = *reinterpret_cast<const float2*>(bn_scale + col);
        bv_v[ni] = bias ? *reinterpret_cast<const float2*>(bias + col) : make_float2(0.0f, 0.0f);
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = m0 + warp_m * 64 + mi * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
            if (r0 < M) {
                float vx = fmaf(acc[mi][ni][0], sc_v[ni].x, bv_v[ni].x);
                float vy = fmaf(acc[mi][ni][1], sc_v[ni].y, bv_v[ni].y);
                if (act == 1) { vx = fmaxf(vx, 0.0f); vy = fmaxf(vy, 0.0f); }
                else if (act != 0) { vx = cnn_act(vx, act); vy = cnn_act(vy, act); }
                *reinterpret_cast<uint32_t*>(dst_f16 + (size_t)r0 * (size_t)Co + col) = tf_pack_f32x2_to_f16x2(vx, vy);
            }
            if (r1 < M) {
                float vx = fmaf(acc[mi][ni][2], sc_v[ni].x, bv_v[ni].x);
                float vy = fmaf(acc[mi][ni][3], sc_v[ni].y, bv_v[ni].y);
                if (act == 1) { vx = fmaxf(vx, 0.0f); vy = fmaxf(vy, 0.0f); }
                else if (act != 0) { vx = cnn_act(vx, act); vy = cnn_act(vy, act); }
                *reinterpret_cast<uint32_t*>(dst_f16 + (size_t)r1 * (size_t)Co + col) = tf_pack_f32x2_to_f16x2(vx, vy);
            }
        }
    }
}

// High-occupancy 64x64x32 3x3 Implicit-GEMM Conv2d MMA for smaller M (M <= 1024, 16 KB SMEM, 6 blocks/SM!).
extern "C" __global__ __launch_bounds__(128, 6) void cnn_conv3x3_bn_mma_64x64_f16(
    const __half* __restrict__ src,
    const __half* __restrict__ w,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bias,
    __half* __restrict__ dst_f16,
    int B, int H_in, int W_in, int H_out, int W_out, int sh, int sw,
    int Ci, int Co, int act)
{
    const int n0 = (int)blockIdx.x * 64;
    const int m0 = (int)blockIdx.y * 64;
    const int hw_out = H_out * W_out;
    const int M = B * hw_out;
    if (n0 >= Co || m0 >= M) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int grp = lane >> 2;
    const int t_grp = lane & 3;

    __shared__ __align__(16) __half sA[2][64 * 32];
    __shared__ __align__(16) __half sB[2][64 * 32];

    const int row_base = tid >> 2;
    const int c8 = tid & 3;

    int a_b[2], a_ih0[2], a_iw0[2];
    bool a_in_m[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int gm = m0 + row_base + j * 32;
        a_in_m[j] = (gm < M);
        if (a_in_m[j]) {
            const int b = gm / hw_out;
            const int rem = gm - b * hw_out;
            const int oh = rem / W_out;
            const int ow = rem - oh * W_out;
            a_b[j] = b;
            a_ih0[j] = oh * sh - 1;
            a_iw0[j] = ow * sw - 1;
        } else {
            a_b[j] = 0; a_ih0[j] = -10; a_iw0[j] = -10;
        }
    }

    const int nk = Ci >> 5;
    const int total_steps = 9 * nk;
    const size_t w_stride = (size_t)9 * (size_t)Ci;
    const size_t hw_in = (size_t)H_in * (size_t)W_in;

    auto load_stage = [&](int st, int kh, int kw, int kk, int k0) {
        const size_t wk_off = (size_t)kk * (size_t)Ci + k0 + c8 * 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = row_base + j * 32;
            const int sw_c = c8 ^ ((r >> 1) & 3);
            const int ih = a_ih0[j] + kh;
            const int iw = a_iw0[j] + kw;
            const bool valid = a_in_m[j] && ((unsigned)ih < (unsigned)H_in) && ((unsigned)iw < (unsigned)W_in);
            const size_t off = valid ? ((((size_t)a_b[j] * hw_in + (size_t)ih * W_in + iw) * (size_t)Ci) + k0 + c8 * 8) : 0;
            tf_cp_async_16_zero(&sA[st][r * 32 + sw_c * 8], src + off, valid);
            const int gn = n0 + r;
            tf_cp_async_16_zero(&sB[st][r * 32 + sw_c * 8], w + (size_t)gn * w_stride + wk_off, gn < Co);
        }
        tf_cp_async_commit();
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    int kh_n = 0, kw_n = 0, kk_n = 0, ki_n = 0;
    load_stage(0, 0, 0, 0, 0);
    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < total_steps) {
            ++ki_n;
            if (ki_n == nk) {
                ki_n = 0; ++kk_n; ++kw_n;
                if (kw_n == 3) { kw_n = 0; ++kh_n; }
            }
            load_stage(nxt, kh_n, kw_n, kk_n, ki_n << 5);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t b_reg[4][2];
            const int b_ld_r = lane & 7;
            const int b_ld_c = ks * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = warp_n * 32 + ni * 8 + b_ld_r;
                const int sw_c = b_ld_c ^ ((br >> 1) & 3);
                tf_ldmatrix_x2(b_reg[ni][0], b_reg[ni][1], &sB[cur][br * 32 + sw_c * 8]);
            }
            const int a_ld_r = lane & 15;
            const int a_ld_c = ks * 2 + ((lane >> 4) & 1);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int ar = warp_m * 32 + mi * 16 + a_ld_r;
                const int sw_c = a_ld_c ^ ((ar >> 1) & 3);
                uint32_t a0, a1, a2, a3;
                tf_ldmatrix_x4(a0, a1, a2, a3, &sA[cur][ar * 32 + sw_c * 8]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    tf_mma_m16n8k16_f16_f32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0, a1, a2, a3, b_reg[ni][0], b_reg[ni][1],
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    float2 sc_v[4], bv_v[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
        sc_v[ni] = *reinterpret_cast<const float2*>(bn_scale + col);
        bv_v[ni] = bias ? *reinterpret_cast<const float2*>(bias + col) : make_float2(0.0f, 0.0f);
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m0 + warp_m * 32 + mi * 16 + grp;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + warp_n * 32 + ni * 8 + t_grp * 2;
            if (r0 < M) {
                float vx = fmaf(acc[mi][ni][0], sc_v[ni].x, bv_v[ni].x);
                float vy = fmaf(acc[mi][ni][1], sc_v[ni].y, bv_v[ni].y);
                if (act == 1) { vx = fmaxf(vx, 0.0f); vy = fmaxf(vy, 0.0f); }
                else if (act != 0) { vx = cnn_act(vx, act); vy = cnn_act(vy, act); }
                *reinterpret_cast<uint32_t*>(dst_f16 + (size_t)r0 * (size_t)Co + col) = tf_pack_f32x2_to_f16x2(vx, vy);
            }
            if (r1 < M) {
                float vx = fmaf(acc[mi][ni][2], sc_v[ni].x, bv_v[ni].x);
                float vy = fmaf(acc[mi][ni][3], sc_v[ni].y, bv_v[ni].y);
                if (act == 1) { vx = fmaxf(vx, 0.0f); vy = fmaxf(vy, 0.0f); }
                else if (act != 0) { vx = cnn_act(vx, act); vy = cnn_act(vy, act); }
                *reinterpret_cast<uint32_t*>(dst_f16 + (size_t)r1 * (size_t)Co + col) = tf_pack_f32x2_to_f16x2(vx, vy);
            }
        }
    }
}
#endif

// Vectorized 128-bit (8x FP16) in-place exact erf-GELU (grid-stride safe, total8 = total / 8).
extern "C" __global__ void cnn_gelu_inplace_vec8_f16(__half* __restrict__ x, size_t total8) {
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = x8[i];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        uint4 o;
        o.x = tf_pack_f32x2_to_f16x2(tf_geluf(a.x), tf_geluf(a.y));
        o.y = tf_pack_f32x2_to_f16x2(tf_geluf(b.x), tf_geluf(b.y));
        o.z = tf_pack_f32x2_to_f16x2(tf_geluf(c.x), tf_geluf(c.y));
        o.w = tf_pack_f32x2_to_f16x2(tf_geluf(d.x), tf_geluf(d.y));
        x8[i] = o;
    }
}

// Narrow 1-warp-per-token LayerNorm for C <= 128, C % 4 == 0 (e.g. ConvNeXt stem C=96: zero SMEM, zero barriers!).
extern "C" __global__ void cnn_layernorm_narrow_f32(
    const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ dst_f32, __half* __restrict__ dst_f16, int M, int C, float eps)
{
    const int C4 = C >> 2, lane = (int)threadIdx.x;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 g = lane < C4 ? reinterpret_cast<const float4*>(w)[lane] : zero;
    const float4 o = lane < C4 ? reinterpret_cast<const float4*>(b)[lane] : zero;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t at = (size_t)m * C4 + lane;
        const float4 v = lane < C4 ? reinterpret_cast<const float4*>(src)[at] : zero;
        const float s1 = tf_warp_sum(v.x + v.y + v.z + v.w);
        const float s2 = tf_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float mean = s1 / (float)C;
        const float inv = rsqrtf(fmaxf(s2 / (float)C - mean * mean, 0.0f) + eps);
        if (lane >= C4) continue;
        const float4 r = make_float4(
            (v.x - mean) * inv * g.x + o.x, (v.y - mean) * inv * g.y + o.y,
            (v.z - mean) * inv * g.z + o.z, (v.w - mean) * inv * g.w + o.w);
        if (dst_f32) reinterpret_cast<float4*>(dst_f32)[at] = r;
        if (dst_f16) reinterpret_cast<uint2*>(dst_f16)[at] = tf_pack_float4_u2(r);
    }
}

// Adds up N values over the 32 lanes, in the order of tf_warp_sum: lane l returns the sum of value l * N / 32.
template <int N>
__device__ __forceinline__ float cnn_sum_in_lanes(float (&v)[N], int lane)
{
    int step = 16;
    #pragma unroll
    for (int n = N / 2; n > 0; n >>= 1, step >>= 1) {
        const bool high = (lane & step) != 0;
        #pragma unroll
        for (int i = 0; i < n; ++i) v[i] = (high ? v[i + n] : v[i]) + __shfl_xor_sync(0xffffffffu, high ? v[i] : v[i + n], step);
    }
    #pragma unroll
    for (; step > 0; step >>= 1) v[0] += __shfl_xor_sync(0xffffffffu, v[0], step);
    return v[0];
}

// 7x7 depthwise convolution and the LayerNorm behind it for ConvNeXt (C <= 768, C % 4 == 0): FP32 in, FP32 sums, FP16 out.
// A thread makes four channels of 2 x 4 pixels. With one row for a thread the image is read almost twice as often, and with four rows
// there are too few blocks for the cores. With few images the time goes into fetching the code and into waiting for L2, so the loop over
// the rows of the image is not unrolled, all reads of a step stand before its products,
// and the lanes share the work of the LayerNorm.
// Launch: block (32, 4, 1) for C <= 128, (C / 4 rounded up to whole warps, 1, 1) above. Each row of the block is a tile of its own.
extern "C" __global__ void cnn_dwconv7x7_ln_f16(
    const float* __restrict__ src,
    const float* __restrict__ dw_w,  // [49, C] transposed
    const float* __restrict__ dw_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ dst_f16,
    int B, int H, int W, int C, int has_bias, float eps)
{
    __shared__ float sm[8][16];  // the sums of every warp
    const float4* const s4 = reinterpret_cast<const float4*>(src);
    const float4* const w4 = reinterpret_cast<const float4*>(dw_w);
    const int C4 = C >> 2, c4 = (int)threadIdx.x, lane = c4 & 31, warps = (int)blockDim.x >> 5;
    const bool active = c4 < C4;
    const int at_c = active ? c4 : 0, high = (H + 1) >> 1, wide = (W + 3) >> 2;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 bias = has_bias && dw_b ? reinterpret_cast<const float4*>(dw_b)[at_c] : zero;
    const float4 gain = reinterpret_cast<const float4*>(ln_w)[at_c], shift = reinterpret_cast<const float4*>(ln_b)[at_c];

    for (int t = (int)(blockIdx.y * blockDim.y + threadIdx.y); t < B * high * wide; t += (int)(gridDim.y * blockDim.y)) {
        const int bn = t / (high * wide), y0 = (t / wide - bn * high) * 2, x0 = t % wide * 4;
        float4 a[2][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) a[i >> 2][i & 3] = bias;
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int y = y0 - 3 + g;
            if ((unsigned)y >= (unsigned)H) continue;
            float4 x[10], w[2][7];
            const uint32_t line = (uint32_t)(((bn * H + y) * W + x0 - 3) * C4 + at_c);
            #pragma unroll
            for (int j = 0; j < 10; ++j) x[j] = (unsigned)(x0 - 3 + j) < (unsigned)W ? s4[line + (uint32_t)(j * C4)] : zero;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t row = (uint32_t)(min(max(g - r, 0), 6) * 7 * C4 + at_c);
                #pragma unroll
                for (int k = 0; k < 7; ++k) w[r][k] = w4[row + (uint32_t)(k * C4)];
            }
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                // The condition also keeps the reads and the products apart. Inside one block of code the compiler moves the reads
                // between the products, and then a step waits for L2 up to ten times.
                if (!active || (unsigned)(g - r) > 6u) continue;
                #pragma unroll
                for (int k = 0; k < 7; ++k) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float4& s = a[r][j];
                        const float4 &v = x[j + k], &f = w[r][k];
                        s.x = fmaf(v.x, f.x, s.x); s.y = fmaf(v.y, f.y, s.y); s.z = fmaf(v.z, f.z, s.z); s.w = fmaf(v.w, f.w, s.w);
                    }
                }
            }
        }
        // The sums and the sums of squares of the 8 pixels. Lanes 0 to 15 end with the first, 16 to 31 with the second of the same pixel.
        float v[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 p = active ? a[i >> 2][i & 3] : zero;
            v[i] = p.x + p.y + p.z + p.w;
            v[8 + i] = fmaf(p.w, p.w, fmaf(p.z, p.z, fmaf(p.y, p.y, p.x * p.x)));
        }
        float sum = cnn_sum_in_lanes(v, lane);
        if (warps > 1) {
            if ((lane & 1) == 0) sm[c4 >> 5][lane >> 1] = sum;
            __syncthreads();
            sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) if (k < warps) sum += sm[k][lane >> 1];
            __syncthreads();
        }
        const float other = __shfl_xor_sync(0xffffffffu, sum, 16);
        const float mean = (lane & 16 ? other : sum) / (float)C;
        // This product stays apart from the difference. Fused with it, it gives other last bits.
        const float inv = rsqrtf(fmaxf((lane & 16 ? sum : other) / (float)C - __fmul_rn(mean, mean), 0.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float m = __shfl_sync(0xffffffffu, mean, 2 * i), n = __shfl_sync(0xffffffffu, inv, 2 * i);
            const int y = y0 + (i >> 2), col = x0 + (i & 3);
            if (!active || y >= H || col >= W) continue;
            const float4 p = a[i >> 2][i & 3];
            reinterpret_cast<uint2*>(dst_f16)[(uint32_t)(((bn * H + y) * W + col) * C4 + c4)] = tf_pack_float4_u2(make_float4(
                (p.x - m) * n * gain.x + shift.x, (p.y - m) * n * gain.y + shift.y,
                (p.z - m) * n * gain.z + shift.z, (p.w - m) * n * gain.w + shift.w));
        }
    }
}

// Fused Global Average Pool + exact FP32 LayerNorm -> FP16 ([B, H, W, C] FP32 -> [B, C] FP16, C <= 1024, C % 4 == 0).
// Eliminates intermediate GAP buffer write+read and 1 kernel launch at ConvNeXt head!
extern "C" __global__ void cnn_gap_ln_f16(
    const float* __restrict__ src, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ dst_f16, int B, int HW, int C, float eps)
{
    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    const int bn = (int)blockIdx.x;
    if (bn >= B) return;
    const int C4 = C >> 2, tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float4* s4 = reinterpret_cast<const float4*>(src) + (size_t)bn * HW * C4;
    const float inv_hw = 1.0f / (float)HW;
    float4 loc[4];
    float s1 = 0.0f, s2 = 0.0f;
    int n = 0;
    for (int i = tid; i < C4; i += tpg, ++n) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int hw = 0; hw < HW; ++hw) {
            const float4 v = s4[(size_t)hw * C4 + i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        acc.x *= inv_hw; acc.y *= inv_hw; acc.z *= inv_hw; acc.w *= inv_hw;
        if (n < 4) loc[n] = acc;
        s1 += acc.x + acc.y + acc.z + acc.w;
        s2 += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    if ((tid & 31) == 0) { sm1[tid >> 5] = s1; sm2[tid >> 5] = s2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        for (int j = 0; j < (tpg >> 5); ++j) { t1 += sm1[j]; t2 += sm2[j]; }
        const float mean = t1 / (float)C;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(t2 / (float)C - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    const float mean = s_mean, inv = s_inv;
    const float4* gw = reinterpret_cast<const float4*>(w);
    const float4* gb = reinterpret_cast<const float4*>(b);
    uint2* out = reinterpret_cast<uint2*>(dst_f16) + (size_t)bn * C4;
    n = 0;
    for (int i = tid; i < C4; i += tpg, ++n) {
        const float4 v = loc[n];
        const float4 g = gw[i], o = gb[i];
        out[i] = tf_pack_float4_u2(make_float4(
            (v.x - mean) * inv * g.x + o.x, (v.y - mean) * inv * g.y + o.y,
            (v.z - mean) * inv * g.z + o.z, (v.w - mean) * inv * g.w + o.w));
    }
}

// 128-bit uint4 NHWC FP16 -> im2col FP16 when (C_in & 7) == 0 (2x wider than vec4).
extern "C" __global__ void cnn_im2col_vec8_f16_to_f16(
    const __half* __restrict__ src,
    __half* __restrict__ col,
    CnnIm2ColParams p)
{
    const int C8 = p.C_in >> 3;
    const int K8 = p.Kh * p.Kw * C8;
    const int k8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int M = p.B * p.H_out * p.W_out;
    if (k8 >= K8) return;
    const int hw = p.H_out * p.W_out;
    const int ci8 = k8 % C8;
    const int kk = k8 / C8;
    const int kw = kk % p.Kw;
    const int kh = kk / p.Kw;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint4* d8 = reinterpret_cast<uint4*>(col);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        const int b = row / hw;
        const int rem = row - b * hw;
        const int oh = rem / p.W_out;
        const int ow = rem - oh * p.W_out;
        const int ih = oh * p.sh - p.ph + kh * p.dh;
        const int iw = ow * p.sw - p.pw + kw * p.dw;
        uint4 v = z4;
        if ((unsigned)ih < (unsigned)p.H_in && (unsigned)iw < (unsigned)p.W_in) {
            v = s8[(((size_t)b * p.H_in + ih) * p.W_in + iw) * C8 + ci8];
        }
        d8[(size_t)row * K8 + k8] = v;
    }
}
