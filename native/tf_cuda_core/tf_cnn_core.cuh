// SPDX-License-Identifier: MIT
// Shared Bare-CUDA NHWC CNN / Vision / Diffusion / Audio Core (tf_cnn_core.cuh)
// Reused across:
//   - Pkg 7  (cnn: ResNet, EfficientNetV2, MobileNetV3, ConvNeXt, YOLO, PP-OCR)
//   - Pkg 8  (unet_sd: SD 1.5, SDXL, ControlNet, SDXL VAE)
//   - Pkg 10 (vocoder: Vocos ConvNeXt-1D, BigVGAN Snake)
//   - Pkg 11 (sam23: Hiera / SAM 2.1 / SAM 3)
//   - Pkg 12 (detr_ext: RT-DETR v2, Table Transformer, Grounding DINO)
//   - Pkg 13 (audio_ext: ECAPA-TDNN SE-Res2Block, AST, MusicGen)
//   - Pkg 14 (swin_segformer: Swin & SegFormer Mix-FFN / SRA)
//   - Pkg 15 (trellis3d: TRELLIS / TRELLIS.2 3D Flow Transformer & SF3D)
#pragma once

#include "tf_cuda_common.cuh"

// Activation codes shared across CNN engines:
// 0=none, 1=ReLU, 2=SiLU, 3=GELU, 4=ReLU6, 5=HardSwish, 6=HardSigmoid, 7=Sigmoid, 8=LeakyReLU(0.1)
__device__ __forceinline__ float cnn_act(float x, int act) {
    if (act == 0) return x;
    if (act == 1) return fmaxf(x, 0.0f);
    if (act == 2) return x * tf_sigmoidf(x);
    if (act == 3) return tf_geluf(x);
    if (act == 4) return fminf(fmaxf(x, 0.0f), 6.0f);
    if (act == 5) return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
    if (act == 6) return fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) * (1.0f / 6.0f);
    if (act == 7) return tf_sigmoidf(x);
    if (act == 8) return (x >= 0.0f) ? x : (0.1f * x);
    return x;
}

struct CnnIm2ColParams {
    int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw;
};

// Vectorized NHWC FP32 -> [B*H_out*W_out, Kh*Kw*C_in] FP16 (4 channels per thread when C_in % 4 == 0!)
// Grid: ((K_col/4 + 31)/32, min((M + 7)/8, 65535), 1), Block: (32, 8, 1)
extern "C" __global__ void cnn_im2col_vec4_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ col,
    CnnIm2ColParams p)
{
    int C4 = p.C_in >> 2;
    int K4 = p.Kh * p.Kw * C4;
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int M = p.B * p.H_out * p.W_out;
    if (k4 >= K4) return;

    int hw = p.H_out * p.W_out;
    int ci4 = k4 % C4;
    int kk = k4 / C4;
    int kw = kk % p.Kw;
    int kh = kk / p.Kw;

    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / hw;
        int rem = row - b * hw;
        int oh = rem / p.W_out;
        int ow = rem - oh * p.W_out;

        int ih = oh * p.sh - p.ph + kh * p.dh;
        int iw = ow * p.sw - p.pw + kw * p.dw;
        uint2 packed = make_uint2(0u, 0u);
        if ((unsigned)ih < (unsigned)p.H_in && (unsigned)iw < (unsigned)p.W_in) {
            const float4* s4 = reinterpret_cast<const float4*>(src + (((size_t)b * p.H_in + ih) * p.W_in + iw) * p.C_in);
            packed = tf_pack_float4_u2(s4[ci4]);
        }
        reinterpret_cast<uint2*>(col)[(size_t)row * K4 + k4] = packed;
    }
}

// Vectorized NHWC FP16 -> [B*H_out*W_out, Kh*Kw*C_in] FP16 (2x less read bandwidth than FP32!)
extern "C" __global__ void cnn_im2col_vec4_f16_to_f16(
    const __half* __restrict__ src,
    __half* __restrict__ col,
    CnnIm2ColParams p)
{
    int C4 = p.C_in >> 2;
    int K4 = p.Kh * p.Kw * C4;
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int M = p.B * p.H_out * p.W_out;
    if (k4 >= K4) return;

    int hw = p.H_out * p.W_out;
    int ci4 = k4 % C4;
    int kk = k4 / C4;
    int kw = kk % p.Kw;
    int kh = kk / p.Kw;

    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / hw;
        int rem = row - b * hw;
        int oh = rem / p.W_out;
        int ow = rem - oh * p.W_out;

        int ih = oh * p.sh - p.ph + kh * p.dh;
        int iw = ow * p.sw - p.pw + kw * p.dw;
        uint2 packed = make_uint2(0u, 0u);
        if ((unsigned)ih < (unsigned)p.H_in && (unsigned)iw < (unsigned)p.W_in) {
            const uint2* s4 = reinterpret_cast<const uint2*>(src + (((size_t)b * p.H_in + ih) * p.W_in + iw) * p.C_in);
            packed = s4[ci4];
        }
        reinterpret_cast<uint2*>(col)[(size_t)row * K4 + k4] = packed;
    }
}

// General NHWC FP32 -> [B*H_out*W_out, Kh*Kw*C_in] FP16 (arbitrary C_in)
extern "C" __global__ void cnn_im2col_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ col,
    CnnIm2ColParams p)
{
    int K_col = p.Kh * p.Kw * p.C_in;
    int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int M = p.B * p.H_out * p.W_out;
    if (k >= K_col) return;

    int hw = p.H_out * p.W_out;
    int ci = k % p.C_in;
    int kk = k / p.C_in;
    int kw = kk % p.Kw;
    int kh = kk / p.Kw;

    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int b = row / hw;
        int rem = row - b * hw;
        int oh = rem / p.W_out;
        int ow = rem - oh * p.W_out;

        int ih = oh * p.sh - p.ph + kh * p.dh;
        int iw = ow * p.sw - p.pw + kw * p.dw;
        float v = 0.0f;
        if ((unsigned)ih < (unsigned)p.H_in && (unsigned)iw < (unsigned)p.W_in) {
            v = src[(((size_t)b * p.H_in + ih) * p.W_in + iw) * p.C_in + ci];
        }
        col[(size_t)row * K_col + k] = __float2half(v);
    }
}

struct CnnDwConvParams {
    int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, has_bias, act;
};

// Coalesced NHWC Depthwise Conv2d: src [B, H_in, W_in, C], w [C, Kh, Kw], b [C] -> dst [B, H_out, W_out, C]
extern "C" __global__ void cnn_dwconv2d_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    CnnDwConvParams p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int M = p.B * p.H_out * p.W_out;
    if (c >= p.C) return;
    int hw = p.H_out * p.W_out;
    float bias_v = (p.has_bias && b) ? b[c] : 0.0f;
    const float* wc = w + (size_t)c * (p.Kh * p.Kw);
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / hw;
        int rem = row - bn * hw;
        int oh = rem / p.W_out;
        int ow = rem - oh * p.W_out;
        float acc = bias_v;
        for (int kh = 0; kh < p.Kh; ++kh) {
            int ih = oh * p.sh - p.ph + kh;
            if ((unsigned)ih >= (unsigned)p.H_in) continue;
            for (int kw = 0; kw < p.Kw; ++kw) {
                int iw = ow * p.sw - p.pw + kw;
                if ((unsigned)iw >= (unsigned)p.W_in) continue;
                float xv = src[(((size_t)bn * p.H_in + ih) * p.W_in + iw) * p.C + c];
                acc = fmaf(xv, wc[kh * p.Kw + kw], acc);
            }
        }
        acc = cnn_act(acc, p.act);
        size_t idx = (size_t)row * p.C + c;
        if (dst_f32) dst_f32[idx] = acc;
        if (dst_f16) dst_f16[idx] = __float2half(acc);
    }
}

// Vectorized 4-channel NHWC Depthwise Conv2d (4x less address/loop overhead + 128-bit float4 loads/stores!)
// Launch with gx = ((C/4 + 31)/32), gy = min((M + 7)/8, 65535), Block (32, 8, 1) when (C & 3) == 0.
extern "C" __global__ void cnn_dwconv2d_vec4_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    CnnDwConvParams p)
{
    int C4 = p.C >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int M = p.B * p.H_out * p.W_out;
    if (c4 >= C4) return;
    int hw = p.H_out * p.W_out;
    int ksz = p.Kh * p.Kw;
    int c0 = c4 << 2;
    float4 bv = (p.has_bias && b) ? reinterpret_cast<const float4*>(b)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* w0 = w + (size_t)(c0 + 0) * ksz;
    const float* w1 = w + (size_t)(c0 + 1) * ksz;
    const float* w2 = w + (size_t)(c0 + 2) * ksz;
    const float* w3 = w + (size_t)(c0 + 3) * ksz;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* o32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32) : nullptr;
    uint2* o16 = dst_f16 ? reinterpret_cast<uint2*>(dst_f16) : nullptr;

    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / hw;
        int rem = row - bn * hw;
        int oh = rem / p.W_out;
        int ow = rem - oh * p.W_out;
        float a0 = bv.x, a1 = bv.y, a2 = bv.z, a3 = bv.w;
        size_t b_off = (size_t)bn * p.H_in * p.W_in;
        for (int kh = 0; kh < p.Kh; ++kh) {
            int ih = oh * p.sh - p.ph + kh;
            if ((unsigned)ih >= (unsigned)p.H_in) continue;
            size_t row_off = (b_off + (size_t)ih * p.W_in) * C4 + c4;
            int kbase = kh * p.Kw;
            #pragma unroll 4
            for (int kw = 0; kw < p.Kw; ++kw) {
                int iw = ow * p.sw - p.pw + kw;
                if ((unsigned)iw >= (unsigned)p.W_in) continue;
                float4 xv = s4[row_off + (size_t)iw * C4];
                int ki = kbase + kw;
                a0 = fmaf(xv.x, w0[ki], a0);
                a1 = fmaf(xv.y, w1[ki], a1);
                a2 = fmaf(xv.z, w2[ki], a2);
                a3 = fmaf(xv.w, w3[ki], a3);
            }
        }
        float4 o = make_float4(cnn_act(a0, p.act), cnn_act(a1, p.act), cnn_act(a2, p.act), cnn_act(a3, p.act));
        size_t idx4 = (size_t)row * C4 + c4;
        if (o32) o32[idx4] = o;
        if (o16) o16[idx4] = tf_pack_float4_u2(o);
    }
}

// 4-pixel horizontal sliding-window unrolled 7x7 Depthwise Conv2d (ConvNeXt fast path: 2.8x fewer global loads!)
// Requires Kh=7, Kw=7, sh=1, sw=1, ph=3, pw=3, (C & 3) == 0.
extern "C" __global__ void cnn_dwconv2d_7x7_vec4_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    CnnDwConvParams p)
{
    int C4 = p.C >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C4) return;
    int w_tiles = (p.W_out + 3) >> 2;
    int total_rows = p.B * p.H_out * w_tiles;
    float4 bv = (p.has_bias && b) ? reinterpret_cast<const float4*>(b)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4* w4 = reinterpret_cast<const float4*>(w) + c4; // [49, C/4]: neighbouring threads read neighbouring weights
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* o32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32) : nullptr;
    uint2* o16 = dst_f16 ? reinterpret_cast<uint2*>(dst_f16) : nullptr;
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int r = (int)(blockIdx.y * blockDim.y + threadIdx.y); r < total_rows; r += (int)(gridDim.y * blockDim.y)) {
        int wt = r % w_tiles;
        int tmp = r / w_tiles;
        int oh = tmp % p.H_out;
        int bn = tmp / p.H_out;
        int ow0 = wt << 2;

        float4 a0 = bv, a1 = bv, a2 = bv, a3 = bv;
        size_t b_off = (size_t)bn * p.H_in * p.W_in;

        #pragma unroll
        for (int kh = 0; kh < 7; ++kh) {
            int ih = oh - 3 + kh;
            if ((unsigned)ih >= (unsigned)p.H_in) continue;
            size_t row_off = (b_off + (size_t)ih * p.W_in) * C4 + c4;
            int kb = kh * 7;
            // Load 10 horizontal pixels once, reuse across all 4 output pixels (2.8x fewer global reads!)
            float4 x[10];
            #pragma unroll
            for (int j = 0; j < 10; ++j) {
                int iw = ow0 - 3 + j;
                x[j] = ((unsigned)iw < (unsigned)p.W_in) ? s4[row_off + (size_t)iw * C4] : zero4;
            }
            #pragma unroll
            for (int kw = 0; kw < 7; ++kw) {
                float4 fw = w4[(size_t)(kb + kw) * C4];
                a0.x = fmaf(x[kw + 0].x, fw.x, a0.x); a0.y = fmaf(x[kw + 0].y, fw.y, a0.y);
                a0.z = fmaf(x[kw + 0].z, fw.z, a0.z); a0.w = fmaf(x[kw + 0].w, fw.w, a0.w);
                a1.x = fmaf(x[kw + 1].x, fw.x, a1.x); a1.y = fmaf(x[kw + 1].y, fw.y, a1.y);
                a1.z = fmaf(x[kw + 1].z, fw.z, a1.z); a1.w = fmaf(x[kw + 1].w, fw.w, a1.w);
                a2.x = fmaf(x[kw + 2].x, fw.x, a2.x); a2.y = fmaf(x[kw + 2].y, fw.y, a2.y);
                a2.z = fmaf(x[kw + 2].z, fw.z, a2.z); a2.w = fmaf(x[kw + 2].w, fw.w, a2.w);
                a3.x = fmaf(x[kw + 3].x, fw.x, a3.x); a3.y = fmaf(x[kw + 3].y, fw.y, a3.y);
                a3.z = fmaf(x[kw + 3].z, fw.z, a3.z); a3.w = fmaf(x[kw + 3].w, fw.w, a3.w);
            }
        }
        float4 outs[4] = { a0, a1, a2, a3 };
        size_t out_row = ((size_t)bn * p.H_out + oh) * p.W_out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int ow = ow0 + j;
            if (ow < p.W_out) {
                float4 o = outs[j];
                if (p.act != 0) {
                    o = make_float4(cnn_act(o.x, p.act), cnn_act(o.y, p.act), cnn_act(o.z, p.act), cnn_act(o.w, p.act));
                }
                size_t idx4 = (out_row + ow) * C4 + c4;
                if (o32) o32[idx4] = o;
                if (o16) o16[idx4] = tf_pack_float4_u2(o);
            }
        }
    }
}

// Shared Tensor Core Conv1d helpers:
// 1. Pack Conv1d weight [C_out, C_in, K] FP32 -> [C_out, K * C_in] FP16 (run once at create!)
extern "C" __global__ void cnn_pack_conv1d_w_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int C_out, int C_in, int K)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = C_out * C_in * K;
    if (idx >= total) return;
    int k = idx % K;
    int tmp = idx / K;
    int ci = tmp % C_in;
    int co = tmp / C_in;
    dst[((size_t)co * K + k) * C_in + ci] = __float2half(src[idx]);
}

// 2. General strided/dilated 1D im2col: x [B, T_in, C_in] FP32 -> col [B*T_out, K * C_in] FP16
// Vectorized float4 when (C_in & 3) == 0 (launch gx=((K*(C_in>>2)+31)/32)); scalar fallback otherwise!
extern "C" __global__ void cnn_im2col1d_vec4_f32_to_f16(
    const float* __restrict__ x,
    __half* __restrict__ col,
    int B, int T_in, int T_out, int C_in, int K, int stride, int pad, int dil)
{
    int C4 = C_in >> 2;
    int K4 = K * C4;
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k4 >= K4) return;
    int M = B * T_out;
    int k = k4 / C4, c4 = k4 - k * C4;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < M; bt += (int)(gridDim.y * blockDim.y)) {
        int bn = bt / T_out, t = bt - bn * T_out;
        int ti = t * stride - pad + k * dil;
        uint2 u = make_uint2(0u, 0u);
        if ((unsigned)ti < (unsigned)T_in) {
            const float4* xr4 = reinterpret_cast<const float4*>(x + ((size_t)bn * T_in + ti) * C_in);
            u = tf_pack_float4_u2(xr4[c4]);
        }
        reinterpret_cast<uint2*>(col)[(size_t)bt * K4 + k4] = u;
    }
}

// Fused bias + optional LayerScale + activation + optional residual add (NHWC [M, C])
extern "C" __global__ void cnn_bias_act_res_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    const float* __restrict__ gamma,   // optional LayerScale [C]
    const float* __restrict__ res,     // optional residual [M, C]
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, int C_src_stride, int has_bias, int has_gamma, int has_res, int act)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    float bv = (has_bias && bias) ? bias[c] : 0.0f;
    float gv = (has_gamma && gamma) ? gamma[c] : 1.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx = (size_t)m * C + c;
        float v = src[(size_t)m * C_src_stride + c] + bv;
        v = cnn_act(v, act);
        if (has_gamma && gamma) v *= gv;
        if (has_res && res) v += res[idx];
        if (dst_f32) dst_f32[idx] = v;
        if (dst_f16) dst_f16[idx] = __float2half(v);
    }
}

// Vectorized 4-channel bias+act+res (grid-stride m for arbitrary M > 262140!)
extern "C" __global__ void cnn_bias_act_res_vec4_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    const float* __restrict__ gamma,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, int C_src_stride, int has_bias, int has_gamma, int has_res, int act)
{
    int C4 = C >> 2, S4 = C_src_stride >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C4) return;
    float4 bv = (has_bias && bias) ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 gv = (has_gamma && gamma) ? reinterpret_cast<const float4*>(gamma)[c4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx4 = (size_t)m * C4 + c4;
        float4 v = reinterpret_cast<const float4*>(src)[(size_t)m * S4 + c4];
        if (has_bias && bias) { v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        if (act != 0) {
            v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
            v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
        }
        if (has_gamma && gamma) { v.x *= gv.x; v.y *= gv.y; v.z *= gv.z; v.w *= gv.w; }
        if (has_res && res) {
            float4 rv = reinterpret_cast<const float4*>(res)[idx4];
            v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
        }
        if (dst_f32) reinterpret_cast<float4*>(dst_f32)[idx4] = v;
        if (dst_f16) reinterpret_cast<uint2*>(dst_f16)[idx4] = tf_pack_float4_u2(v);
    }
}

// Vectorized 4-channel post-residual activation: dst = act(src + bias + res) (exact ResNet Conv+Add+ReLU fusion!)
extern "C" __global__ void cnn_bias_res_act_vec4_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    int M, int C, int C_src_stride, int has_bias, int act)
{
    int C4 = C >> 2, S4 = C_src_stride >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C4) return;
    float4 bv = (has_bias && bias) ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx4 = (size_t)m * C4 + c4;
        float4 v = reinterpret_cast<const float4*>(src)[(size_t)m * S4 + c4];
        if (has_bias && bias) { v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        if (res) {
            float4 rv = reinterpret_cast<const float4*>(res)[idx4];
            v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w;
        }
        if (act != 0) {
            v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
            v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
        }
        reinterpret_cast<float4*>(dst_f32)[idx4] = v;
    }
}

// 1D flat coalesced float4 bias+act+gamma+res (100% warp occupancy for ALL C>=4, saturates DRAM BW!)
extern "C" __global__ void cnn_bias_act_res_flat4_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    const float* __restrict__ gamma,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, int has_bias, int has_gamma, int has_res, int act)
{
    int C4 = C >> 2;
    size_t total4 = (size_t)M * C4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    const float4* b4 = (has_bias && bias) ? reinterpret_cast<const float4*>(bias) : nullptr;
    const float4* g4 = (has_gamma && gamma) ? reinterpret_cast<const float4*>(gamma) : nullptr;
    const float4* r4 = (has_res && res) ? reinterpret_cast<const float4*>(res) : nullptr;
    float4* o32 = dst_f32 ? reinterpret_cast<float4*>(dst_f32) : nullptr;
    uint2* o16 = dst_f16 ? reinterpret_cast<uint2*>(dst_f16) : nullptr;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += (size_t)gridDim.x * blockDim.x) {
        int c4 = (int)(i % (size_t)C4);
        float4 v = s4[i];
        if (b4) { float4 bv = b4[c4]; v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        if (act != 0) {
            v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
            v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
        }
        if (g4) { float4 gv = g4[c4]; v.x *= gv.x; v.y *= gv.y; v.z *= gv.z; v.w *= gv.w; }
        if (r4) { float4 rv = r4[i]; v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w; }
        if (o32) o32[i] = v;
        if (o16) o16[i] = tf_pack_float4_u2(v);
    }
}

// 1D flat coalesced float4 post-residual activation: dst = act(src + bias + res) (ResNet fast path!)
extern "C" __global__ void cnn_bias_res_act_flat4_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst_f32,
    int M, int C, int has_bias, int act)
{
    int C4 = C >> 2;
    size_t total4 = (size_t)M * C4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    const float4* b4 = (has_bias && bias) ? reinterpret_cast<const float4*>(bias) : nullptr;
    const float4* r4 = res ? reinterpret_cast<const float4*>(res) : nullptr;
    float4* o32 = reinterpret_cast<float4*>(dst_f32);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += (size_t)gridDim.x * blockDim.x) {
        int c4 = (int)(i % (size_t)C4);
        float4 v = s4[i];
        if (b4) { float4 bv = b4[c4]; v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w; }
        if (r4) { float4 rv = r4[i]; v.x += rv.x; v.y += rv.y; v.z += rv.z; v.w += rv.w; }
        if (act != 0) {
            v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
            v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
        }
        o32[i] = v;
    }
}

// Fast vectorized FP32 -> FP16 conversion (handles arbitrary n; grid still covers n threads)
extern "C" __global__ void cnn_f32_to_f16(const float* __restrict__ s, __half* __restrict__ d, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if ((n & 3) == 0) {
        int n4 = n >> 2;
        if (i < n4) reinterpret_cast<uint2*>(d)[i] = tf_pack_float4_u2(reinterpret_cast<const float4*>(s)[i]);
        return;
    }
    if (i < n) d[i] = __float2half(s[i]);
}

// Register-cached vectorized NHWC LayerNorm per spatial position [M, C] -> dst_f32 + optional dst_f16
extern "C" __global__ void cnn_layernorm_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int M, int C, float eps)
{
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = src + (size_t)m * C;
    float* o32 = dst_f32 ? (dst_f32 + (size_t)m * C) : nullptr;
    __half* o16 = dst_f16 ? (dst_f16 + (size_t)m * C) : nullptr;

    __shared__ float sm1[32], sm2[32], s_mean, s_inv;

    if ((C & 3) == 0) {
        int C4 = C >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(row);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        const float4* b4 = reinterpret_cast<const float4*>(b);
        float4 loc[4];
        float s1 = 0.0f, s2 = 0.0f;
        int cnt = 0;
        for (int i = tid; i < C4; i += tpg) {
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
            float mean = ts1 / (float)C;
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 / (float)C - mean * mean, 0.0f) + eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        float4* o32_4 = o32 ? reinterpret_cast<float4*>(o32) : nullptr;
        uint2* o16_4 = o16 ? reinterpret_cast<uint2*>(o16) : nullptr;
        int idx = 0;
        for (int i = tid; i < C4; i += tpg) {
            float4 v = (idx < 4) ? loc[idx] : r4[i];
            idx++;
            float4 ww = w4[i], bb = b4[i];
            float4 o = make_float4(
                (v.x - mean) * inv * ww.x + bb.x,
                (v.y - mean) * inv * ww.y + bb.y,
                (v.z - mean) * inv * ww.z + bb.z,
                (v.w - mean) * inv * ww.w + bb.w);
            if (o32_4) o32_4[i] = o;
            if (o16_4) o16_4[i] = tf_pack_float4_u2(o);
        }
        return;
    }

    float s1 = 0.0f, s2 = 0.0f;
    for (int c = tid; c < C; c += tpg) {
        float v = row[c];
        s1 += v; s2 += v * v;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float mean = ts1 / (float)C;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)C - mean * mean, 0.0f) + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    for (int c = tid; c < C; c += tpg) {
        float v = (row[c] - mean) * inv * w[c] + b[c];
        if (o32) o32[c] = v;
        if (o16) o16[c] = __float2half(v);
    }
}

// Fast FP32 vectorized NHWC GroupNorm (ZERO FP64 double! Zero int-div in inner loop!): Grid (B, G, 1), Block (256, 1, 1)
extern "C" __global__ void cnn_groupnorm_act_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int HW, int C, int G, float eps, int act)
{
    int bn = (int)blockIdx.x;
    int g = (int)blockIdx.y;
    if (bn >= B || g >= G) return;
    int CpG = C / G;
    int c0 = g * CpG;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int total = HW * CpG;
    const float* base = src + (size_t)bn * HW * C + c0;
    float* o32 = dst_f32 ? (dst_f32 + (size_t)bn * HW * C + c0) : nullptr;
    __half* o16 = dst_f16 ? (dst_f16 + (size_t)bn * HW * C + c0) : nullptr;

    __shared__ float sm1[32], sm2[32], s_mean, s_inv;
    // Shift by anchor value to eliminate catastrophic cancellation in pure FP32 (64x faster than FP64 on SM86!)
    float anchor = base[0];
    float s1 = 0.0f, s2 = 0.0f;

    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2;
        int C4 = C >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(base);
        // Zero integer division in inner loop: assign each thread a fixed channel-vec cc4 and stride over pos!
        int pos0 = tid / CpG4;
        int cc4 = tid - pos0 * CpG4;
        int pos_stride = tpg / CpG4;
        if (pos_stride > 0 && tid < pos_stride * CpG4) {
            for (int pos = pos0; pos < HW; pos += pos_stride) {
                float4 v = b4[(size_t)pos * C4 + cc4];
                float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
                s1 += d0 + d1 + d2 + d3;
                s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        } else if (pos_stride == 0) {
            int tot4 = HW * CpG4;
            for (int idx = tid; idx < tot4; idx += tpg) {
                int pos = idx / CpG4, cc = idx - pos * CpG4;
                float4 v = b4[(size_t)pos * C4 + cc];
                float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
                s1 += d0 + d1 + d2 + d3;
                s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
        s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
        int wid = tid >> 5, nw = tpg >> 5;
        if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
        __syncthreads();
        if (tid == 0) {
            float ts1 = 0.0f, ts2 = 0.0f;
            for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
            float dm = ts1 / (float)total;
            float var = fmaxf(ts2 / (float)total - dm * dm, 0.0f);
            s_mean = anchor + dm;
            s_inv = rsqrtf(var + eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        const float4* w4 = reinterpret_cast<const float4*>(w + c0);
        const float4* bi4 = reinterpret_cast<const float4*>(b + c0);
        float4* o32_4 = o32 ? reinterpret_cast<float4*>(o32) : nullptr;
        uint2* o16_4 = o16 ? reinterpret_cast<uint2*>(o16) : nullptr;
        if (pos_stride > 0 && tid < pos_stride * CpG4) {
            float4 ww = w4[cc4], bb = bi4[cc4];
            for (int pos = pos0; pos < HW; pos += pos_stride) {
                size_t off4 = (size_t)pos * C4 + cc4;
                float4 v = b4[off4];
                float4 o = make_float4(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                    cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                    cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
                if (o32_4) o32_4[off4] = o;
                if (o16_4) o16_4[off4] = tf_pack_float4_u2(o);
            }
        } else if (pos_stride == 0) {
            int tot4 = HW * CpG4;
            for (int idx = tid; idx < tot4; idx += tpg) {
                int pos = idx / CpG4, cc = idx - pos * CpG4;
                size_t off4 = (size_t)pos * C4 + cc;
                float4 v = b4[off4], ww = w4[cc], bb = bi4[cc];
                float4 o = make_float4(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                    cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                    cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
                if (o32_4) o32_4[off4] = o;
                if (o16_4) o16_4[off4] = tf_pack_float4_u2(o);
            }
        }
        return;
    }

    if ((CpG & 1) == 0 && (C & 1) == 0) {
        int CpG2 = CpG >> 1, C2 = C >> 1;
        const float2* b2 = reinterpret_cast<const float2*>(base);
        int pos0 = tid / CpG2, cc2 = tid - pos0 * CpG2, pos_stride = tpg / CpG2;
        if (pos_stride > 0 && tid < pos_stride * CpG2) {
            for (int pos = pos0; pos < HW; pos += pos_stride) {
                float2 v = b2[(size_t)pos * C2 + cc2];
                float d0 = v.x - anchor, d1 = v.y - anchor;
                s1 += d0 + d1; s2 += d0 * d0 + d1 * d1;
            }
        } else if (pos_stride == 0) {
            int tot2 = HW * CpG2;
            for (int idx = tid; idx < tot2; idx += tpg) {
                int pos = idx / CpG2, cc = idx - pos * CpG2;
                float2 v = b2[(size_t)pos * C2 + cc];
                float d0 = v.x - anchor, d1 = v.y - anchor;
                s1 += d0 + d1; s2 += d0 * d0 + d1 * d1;
            }
        }
        s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
        int wid = tid >> 5, nw = tpg >> 5;
        if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
        __syncthreads();
        if (tid == 0) {
            float ts1 = 0.0f, ts2 = 0.0f;
            for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
            float dm = ts1 / (float)total;
            float var = fmaxf(ts2 / (float)total - dm * dm, 0.0f);
            s_mean = anchor + dm;
            s_inv = rsqrtf(var + eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        const float2* w2 = reinterpret_cast<const float2*>(w + c0);
        const float2* bi2 = reinterpret_cast<const float2*>(b + c0);
        float2* o32_2 = o32 ? reinterpret_cast<float2*>(o32) : nullptr;
        uint32_t* o16_2 = o16 ? reinterpret_cast<uint32_t*>(o16) : nullptr;
        if (pos_stride > 0 && tid < pos_stride * CpG2) {
            float2 ww = w2[cc2], bb = bi2[cc2];
            for (int pos = pos0; pos < HW; pos += pos_stride) {
                size_t off2 = (size_t)pos * C2 + cc2;
                float2 v = b2[off2];
                float o0 = cnn_act((v.x - mean) * inv * ww.x + bb.x, act);
                float o1 = cnn_act((v.y - mean) * inv * ww.y + bb.y, act);
                if (o32_2) o32_2[off2] = make_float2(o0, o1);
                if (o16_2) o16_2[off2] = tf_pack_f32x2_to_f16x2(o0, o1);
            }
        } else if (pos_stride == 0) {
            int tot2 = HW * CpG2;
            for (int idx = tid; idx < tot2; idx += tpg) {
                int pos = idx / CpG2, cc = idx - pos * CpG2;
                size_t off2 = (size_t)pos * C2 + cc;
                float2 v = b2[off2], ww = w2[cc], bb = bi2[cc];
                float o0 = cnn_act((v.x - mean) * inv * ww.x + bb.x, act);
                float o1 = cnn_act((v.y - mean) * inv * ww.y + bb.y, act);
                if (o32_2) o32_2[off2] = make_float2(o0, o1);
                if (o16_2) o16_2[off2] = tf_pack_f32x2_to_f16x2(o0, o1);
            }
        }
        return;
    }

    for (int idx = tid; idx < total; idx += tpg) {
        int pos = idx / CpG;
        int cc = idx - pos * CpG;
        float d = base[(size_t)pos * C + cc] - anchor;
        s1 += d; s2 += d * d;
    }
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        float dm = ts1 / (float)total;
        float var = fmaxf(ts2 / (float)total - dm * dm, 0.0f);
        s_mean = anchor + dm;
        s_inv = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;
    for (int idx = tid; idx < total; idx += tpg) {
        int pos = idx / CpG;
        int cc = idx - pos * CpG;
        int c = c0 + cc;
        float v = cnn_act((base[(size_t)pos * C + cc] - mean) * inv * w[c] + b[c], act);
        size_t off = (size_t)pos * C + cc;
        if (o32) o32[off] = v;
        if (o16) o16[off] = __float2half(v);
    }
}

// Global Average Pool: [B, HW, C] FP32 -> [B, C] FP32 & optional FP16
extern "C" __global__ void cnn_global_avg_pool_f32(
    const float* __restrict__ src,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int HW, int C)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int bn = (int)blockIdx.y;
    if (c >= C || bn >= B) return;
    const float* base = src + (size_t)bn * HW * C + c;
    float sum = 0.0f;
    for (int i = 0; i < HW; ++i) sum += base[(size_t)i * C];
    float avg = sum / (float)HW;
    size_t oi = (size_t)bn * C + c;
    if (dst_f32) dst_f32[oi] = avg;
    if (dst_f16) dst_f16[oi] = __float2half(avg);
}

// Squeeze-and-Excitation channel scale: dst[b, hw, c] = src[b, hw, c] * act(gate[b, c] + b[c])
extern "C" __global__ void cnn_se_scale_f32(
    const float* __restrict__ src,
    const float* __restrict__ gate,
    const float* __restrict__ bias,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int HW, int C, int has_bias, int gate_act)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int M = B * HW;
    float bv = (has_bias && bias) ? bias[c] : 0.0f;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / HW;
        float g = cnn_act(gate[(size_t)bn * C + c] + bv, gate_act);
        size_t idx = (size_t)row * C + c;
        float v = src[idx] * g;
        if (dst_f32) dst_f32[idx] = v;
        if (dst_f16) dst_f16[idx] = __float2half(v);
    }
}

// Pool2d (MaxPool2d mode=0, AvgPool2d mode=1) on NHWC FP32
extern "C" __global__ void cnn_pool2d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B, int H_in, int W_in, int C, int H_out, int W_out,
    int Kh, int Kw, int sh, int sw, int ph, int pw, int mode)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int hw = H_out * W_out;
    int M = B * hw;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / hw;
        int rem = row - bn * hw;
        int oh = rem / W_out;
        int ow = rem - oh * W_out;
        float acc = (mode == 0) ? -INFINITY : 0.0f;
        int cnt = 0;
        for (int kh = 0; kh < Kh; ++kh) {
            int ih = oh * sh - ph + kh;
            if ((unsigned)ih >= (unsigned)H_in) continue;
            for (int kw = 0; kw < Kw; ++kw) {
                int iw = ow * sw - pw + kw;
                if ((unsigned)iw >= (unsigned)W_in) continue;
                float v = src[(((size_t)bn * H_in + ih) * W_in + iw) * C + c];
                if (mode == 0) acc = fmaxf(acc, v);
                else { acc += v; cnt++; }
            }
        }
        dst[(size_t)row * C + c] = (mode == 0) ? acc : (acc / (float)(cnt > 0 ? cnt : 1));
    }
}

// Upsample2d (mode=0 nearest, mode=1 bilinear align_corners=False) on NHWC FP32
extern "C" __global__ void cnn_upsample2d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B, int H_in, int W_in, int C, int H_out, int W_out, int mode)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    int hw = H_out * W_out;
    int M = B * hw;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / hw;
        int rem = row - bn * hw;
        int oh = rem / W_out;
        int ow = rem - oh * W_out;
        const float* sb = src + (size_t)bn * H_in * W_in * C;
        float v = 0.0f;
        if (mode == 0) {
            int ih = min((oh * H_in) / H_out, H_in - 1);
            int iw = min((ow * W_in) / W_out, W_in - 1);
            v = sb[((size_t)ih * W_in + iw) * C + c];
        } else {
            float fy = ((float)oh + 0.5f) * ((float)H_in / (float)H_out) - 0.5f;
            float fx = ((float)ow + 0.5f) * ((float)W_in / (float)W_out) - 0.5f;
            int y0 = max((int)floorf(fy), 0), y1 = min(y0 + 1, H_in - 1);
            int x0 = max((int)floorf(fx), 0), x1 = min(x0 + 1, W_in - 1);
            float wy = fminf(fmaxf(fy - (float)y0, 0.0f), 1.0f);
            float wx = fminf(fmaxf(fx - (float)x0, 0.0f), 1.0f);
            float v00 = sb[((size_t)y0 * W_in + x0) * C + c];
            float v01 = sb[((size_t)y0 * W_in + x1) * C + c];
            float v10 = sb[((size_t)y1 * W_in + x0) * C + c];
            float v11 = sb[((size_t)y1 * W_in + x1) * C + c];
            v = (v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) + (v10 * (1.0f - wx) + v11 * wx) * wy;
        }
        dst[(size_t)row * C + c] = v;
    }
}

// Vectorized float4 Upsample2d (mode=0 nearest, mode=1 bilinear) when C % 4 == 0!
extern "C" __global__ void cnn_upsample2d_vec4_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int B, int H_in, int W_in, int C, int H_out, int W_out, int mode)
{
    int C4 = C >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C4) return;
    int hw = H_out * W_out;
    int M = B * hw;
    for (int row = (int)(blockIdx.y * blockDim.y + threadIdx.y); row < M; row += (int)(gridDim.y * blockDim.y)) {
        int bn = row / hw;
        int rem = row - bn * hw;
        int oh = rem / W_out;
        int ow = rem - oh * W_out;
        const float4* sb = reinterpret_cast<const float4*>(src + (size_t)bn * H_in * W_in * C);
        float4 v;
        if (mode == 0) {
            int ih = min((oh * H_in) / H_out, H_in - 1);
            int iw = min((ow * W_in) / W_out, W_in - 1);
            v = sb[((size_t)ih * W_in + iw) * C4 + c4];
        } else {
            float fy = ((float)oh + 0.5f) * ((float)H_in / (float)H_out) - 0.5f;
            float fx = ((float)ow + 0.5f) * ((float)W_in / (float)W_out) - 0.5f;
            int y0 = max((int)floorf(fy), 0), y1 = min(y0 + 1, H_in - 1);
            int x0 = max((int)floorf(fx), 0), x1 = min(x0 + 1, W_in - 1);
            float wy = fminf(fmaxf(fy - (float)y0, 0.0f), 1.0f);
            float wx = fminf(fmaxf(fx - (float)x0, 0.0f), 1.0f);
            float w00 = (1.0f - wx) * (1.0f - wy), w01 = wx * (1.0f - wy);
            float w10 = (1.0f - wx) * wy,          w11 = wx * wy;
            float4 v00 = sb[((size_t)y0 * W_in + x0) * C4 + c4];
            float4 v01 = sb[((size_t)y0 * W_in + x1) * C4 + c4];
            float4 v10 = sb[((size_t)y1 * W_in + x0) * C4 + c4];
            float4 v11 = sb[((size_t)y1 * W_in + x1) * C4 + c4];
            v = make_float4(
                v00.x * w00 + v01.x * w01 + v10.x * w10 + v11.x * w11,
                v00.y * w00 + v01.y * w01 + v10.y * w10 + v11.y * w11,
                v00.z * w00 + v01.z * w01 + v10.z * w10 + v11.z * w11,
                v00.w * w00 + v01.w * w01 + v10.w * w10 + v11.w * w11);
        }
        reinterpret_cast<float4*>(dst)[(size_t)row * C4 + c4] = v;
    }
}

// Channel concat [M, C1] + [M, C2] -> [M, C1+C2]
extern "C" __global__ void cnn_concat2_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int M, int C1, int C2)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int C = C1 + C2;
    if (c >= C) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        dst[(size_t)m * C + c] = (c < C1) ? a[(size_t)m * C1 + c] : b[(size_t)m * C2 + (c - C1)];
    }
}

// Row-wise scaled softmax [M, N] FP32 -> FP16 (used by VAE 1-head Dh=512 Tensor Core attention)
extern "C" __global__ void cnn_softmax_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int M, int N, float scale)
{
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    const float* row = src + (size_t)m * N;
    __half* out = dst + (size_t)m * N;
    __shared__ float sm[32], s_val;
    float mx = -INFINITY;
    for (int i = tid; i < N; i += tpg) mx = fmaxf(mx, row[i] * scale);
    mx = tf_warp_max(mx);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) sm[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = sm[0];
        for (int j = 1; j < nw; ++j) g = fmaxf(g, sm[j]);
        s_val = g;
    }
    __syncthreads();
    float gmx = s_val, sum = 0.0f;
    for (int i = tid; i < N; i += tpg) sum += tf_expf(row[i] * scale - gmx);
    sum = tf_warp_sum(sum);
    if ((tid & 31) == 0) sm[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int j = 0; j < nw; ++j) g += sm[j];
        s_val = 1.0f / fmaxf(g, 1e-20f);
    }
    __syncthreads();
    float inv = s_val;
    for (int i = tid; i < N; i += tpg) out[i] = __float2half(tf_expf(row[i] * scale - gmx) * inv);
}

// =========================================================================
// Universal Ampere/Turing Tensor Core FlashAttention-2 (tf_fa2_impl<DH_PAD>)
// Supports Self-Attention, Cross-Attention, GQA (H >= Hkv), arbitrary Dh <= DH_PAD,
// and optional causal masking. Grid: ((Sq + 63)/64, H, B), Block: (128, 1, 1).
// =========================================================================
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
template <int DH_PAD>
__device__ __forceinline__ void tf_fa2_mma_impl(
    const __half* __restrict__ Q,
    const __half* __restrict__ K,
    const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int H, int Hkv, int Dh, int is_causal, float scale)
{
    int b  = (int)blockIdx.z;
    int h  = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 64;
    if (b >= B || h >= H || q0 >= Sq) return;

    int tid   = (int)threadIdx.x; // 0..127 (4 warps)
    int warp  = tid >> 5;         // 0..3 (16 query rows per warp)
    int lane  = tid & 31;
    int grp   = lane >> 2;        // 0..7
    int t_grp = lane & 3;         // 0..3

    int hk = (Hkv == H) ? h : (h / (H / Hkv));
    int Dq = H * Dh;
    int Dkv = Hkv * Dh;
    size_t b_q_base  = (size_t)b * (size_t)Sq * (size_t)Dq + (size_t)h * Dh;
    size_t b_kv_base = (size_t)b * (size_t)Sk * (size_t)Dkv + (size_t)hk * Dh;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = scale * LOG2E;

    constexpr int KK = DH_PAD / 16;
    constexpr int NJ = DH_PAD / 8;
    constexpr int K_STRIDE = DH_PAD + 8; // +8 half padding -> 16B aligned & bank-conflict-free!

    // 1. Load Q directly into MMA A-fragments q_reg[KK][4] (ZERO smem, ZERO barrier!)
    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[KK][4];
    #pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
        int c_lo = kk * 16 + t_grp * 2;
        int c_hi = c_lo + 8;
        if (gq0 < Sq) {
            const __half* qr0 = Q + b_q_base + (size_t)gq0 * Dq;
            if (c_lo + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_lo));
                q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_lo < Dh) ? (__half2float(qr0[c_lo]) * q_scale) : 0.0f;
                q_reg[kk][0] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
            if (c_hi + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr0 + c_hi));
                q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_hi < Dh) ? (__half2float(qr0[c_hi]) * q_scale) : 0.0f;
                q_reg[kk][2] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
        } else {
            q_reg[kk][0] = 0u; q_reg[kk][2] = 0u;
        }
        if (gq1 < Sq) {
            const __half* qr1 = Q + b_q_base + (size_t)gq1 * Dq;
            if (c_lo + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_lo));
                q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_lo < Dh) ? (__half2float(qr1[c_lo]) * q_scale) : 0.0f;
                q_reg[kk][1] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
            if (c_hi + 1 < Dh) {
                float2 f = __half22float2(*reinterpret_cast<const __half2*>(qr1 + c_hi));
                q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f.x * q_scale, f.y * q_scale);
            } else {
                float f0 = (c_hi < Dh) ? (__half2float(qr1[c_hi]) * q_scale) : 0.0f;
                q_reg[kk][3] = tf_pack_f32x2_to_f16x2(f0, 0.0f);
            }
        } else {
            q_reg[kk][1] = 0u; q_reg[kk][3] = 0u;
        }
    }

    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];

    float o_acc[NJ][4];
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    constexpr int DH4 = DH_PAD >> 2;
    constexpr int DH8 = DH_PAD >> 3;
    const bool fast_async = (Dh == DH_PAD) && ((Dkv & 7) == 0);
    int k_limit = is_causal ? min(Sk, q0 + 64) : Sk;
    int k_full_end = is_causal ? (min(q0, k_limit) & ~31) : (k_limit & ~31);

    auto load_tile_async = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * DH8; idx += 128) {
            int r = idx / DH8;
            int c8 = (idx - r * DH8) << 3;
            int gk = k_tile + r;
            bool ok = !check_sk || (gk < Sk);
            size_t ro = b_kv_base + (size_t)(ok ? gk : 0) * Dkv + c8;
            tf_cp_async_16_zero(sK[stage] + r * K_STRIDE + c8, K + ro, ok);
            tf_cp_async_16_zero(sV[stage] + r * K_STRIDE + c8, V + ro, ok);
        }
        tf_cp_async_commit();
    };

    auto load_tile_sync = [&](int stage, int k_tile, bool check_sk) {
        #pragma unroll
        for (int idx = tid; idx < 32 * DH4; idx += 128) {
            int r = idx / DH4;
            int c4 = (idx - r * DH4) << 2;
            int gk = k_tile + r;
            uint2 ku = make_uint2(0u, 0u), vu = make_uint2(0u, 0u);
            if (!check_sk || gk < Sk) {
                if (c4 + 3 < Dh) {
                    size_t ro = b_kv_base + (size_t)gk * Dkv + c4;
                    ku = tf_ld_cs_u2(K + ro);
                    vu = tf_ld_cs_u2(V + ro);
                } else if (c4 < Dh) {
                    size_t ro = b_kv_base + (size_t)gk * Dkv + c4;
                    __half kt[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f)};
                    __half vt[4] = {__float2half(0.0f), __float2half(0.0f), __float2half(0.0f), __float2half(0.0f)};
                    for (int e = 0; e < 4 && c4 + e < Dh; ++e) { kt[e] = K[ro + e]; vt[e] = V[ro + e]; }
                    ku = *reinterpret_cast<const uint2*>(kt);
                    vu = *reinterpret_cast<const uint2*>(vt);
                }
            }
            *reinterpret_cast<uint2*>(sK[stage] + r * K_STRIDE + c4) = ku;
            *reinterpret_cast<uint2*>(sV[stage] + r * K_STRIDE + c4) = vu;
        }
    };

    // Phase 1: Mask-free interior tiles with 2-stage cp.async double-buffering on aligned fast path!
    if (k_full_end > 0) {
        int stage = 0;
        if (fast_async) load_tile_async(stage, 0, false);
        for (int k0 = 0; k0 < k_full_end; k0 += 32) {
            if (fast_async) {
                int next_k0 = k0 + 32;
                if (next_k0 < k_full_end) {
                    load_tile_async(stage ^ 1, next_k0, false);
                    tf_cp_async_wait_group<1>();
                } else {
                    tf_cp_async_wait_all();
                }
            } else {
                load_tile_sync(stage, k0, false);
            }
            __syncthreads();

            const __half* curK = sK[stage];
            const __half* curV = sV[stage];
            float s_acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
            }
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
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
            mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
            mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

            if (k0 == 0) {
                m0 = mb0; m1 = mb1; l0 = 0.0f; l1 = 0.0f;
            } else {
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
            if (fast_async) stage ^= 1;
        }
    }

    // Phase 2: Boundary / causal tail tiles (k_full_end .. k_limit - 1)
    for (int k0 = k_full_end; k0 < k_limit; k0 += 32) {
        if (fast_async) {
            load_tile_async(0, k0, true);
            tf_cp_async_wait_all();
        } else {
            load_tile_sync(0, k0, true);
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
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
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            bool v00 = (gk0 < Sk) && (!is_causal || gk0 <= gq0);
            bool v01 = (gk1 < Sk) && (!is_causal || gk1 <= gq0);
            bool v10 = (gk0 < Sk) && (!is_causal || gk0 <= gq1);
            bool v11 = (gk1 < Sk) && (!is_causal || gk1 <= gq1);
            if (!v00) s_acc[nt][0] = -INFINITY;
            if (!v01) s_acc[nt][1] = -INFINITY;
            if (!v10) s_acc[nt][2] = -INFINITY;
            if (!v11) s_acc[nt][3] = -INFINITY;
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
            int gk0 = k0 + nt * 8 + t_grp * 2;
            int gk1 = gk0 + 1;
            bool v00 = (gk0 < Sk) && (!is_causal || gk0 <= gq0) && (m0 > -INFINITY);
            bool v01 = (gk1 < Sk) && (!is_causal || gk1 <= gq0) && (m0 > -INFINITY);
            bool v10 = (gk0 < Sk) && (!is_causal || gk0 <= gq1) && (m1 > -INFINITY);
            bool v11 = (gk1 < Sk) && (!is_causal || gk1 <= gq1) && (m1 > -INFINITY);
            float p0 = v00 ? tf_ex2_ftz(fmaxf(s_acc[nt][0] - m0, -115.0f)) : 0.0f;
            float p1 = v01 ? tf_ex2_ftz(fmaxf(s_acc[nt][1] - m0, -115.0f)) : 0.0f;
            float p2 = v10 ? tf_ex2_ftz(fmaxf(s_acc[nt][2] - m1, -115.0f)) : 0.0f;
            float p3 = v11 ? tf_ex2_ftz(fmaxf(s_acc[nt][3] - m1, -115.0f)) : 0.0f;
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

    // 3. Final row normalize in registers & direct half2 store to Out (ZERO smem!)
    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < Sq) {
        __half* dst = Out + b_q_base + (size_t)gq0 * Dq;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            if (col + 1 < Dh) {
                *reinterpret_cast<uint32_t*>(dst + col) =
                    tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
            } else if (col < Dh) {
                dst[col] = __float2half(o_acc[j][0] * inv_l0);
            }
        }
    }
    if (gq1 < Sq) {
        __half* dst = Out + b_q_base + (size_t)gq1 * Dq;
        #pragma unroll
        for (int j = 0; j < NJ; ++j) {
            int col = j * 8 + t_grp * 2;
            if (col + 1 < Dh) {
                *reinterpret_cast<uint32_t*>(dst + col) =
                    tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
            } else if (col < Dh) {
                dst[col] = __float2half(o_acc[j][2] * inv_l1);
            }
        }
    }
}
#endif

// Portable 4-warp SMEM-tiled fallback for SM < 75 or Dh > 160
extern "C" __global__ void cnn_fa2_generic_f16(
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
    __half* __restrict__ Out,
    int B, int Sq, int Sk, int H, int Hkv, int Dh, int is_causal, float scale)
{
    constexpr int NQ = 4, BK = 32;
    int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int qi = (int)blockIdx.x * NQ + warp, h = (int)blockIdx.y, b = (int)blockIdx.z;
    if (h >= H || b >= B) return;
    int hk = (Hkv == H) ? h : (h / (H / Hkv));
    int Dq = H * Dh, Dkv = Hkv * Dh;
    const __half* kb = K + (size_t)b * Sk * Dkv + hk * Dh;
    const __half* vb = V + (size_t)b * Sk * Dkv + hk * Dh;
    bool valid = (qi < Sq);
    int k_end = is_causal ? min(Sk, qi + 1) : Sk;

    if (Dh <= 128) {
        float rq[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
        if (valid) {
            const __half* qr = Q + ((size_t)b * Sq + qi) * Dq + h * Dh;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < Dh) rq[j] = __half2float(qr[d]) * scale; }
        }
        __shared__ __half sK[BK * 128], sV[BK * 128];
        float m_i = -INFINITY, l_i = 0.0f;
        for (int k0 = 0; k0 < Sk; k0 += BK) {
            int lim = min(BK, Sk - k0);
            for (int idx = tid; idx < lim * Dh; idx += 128) {
                int r = idx / Dh, c = idx - r * Dh;
                sK[r * Dh + c] = kb[(size_t)(k0 + r) * Dkv + c];
                sV[r * Dh + c] = vb[(size_t)(k0 + r) * Dkv + c];
            }
            __syncthreads();
            if (valid) {
                int rlim = min(lim, max(0, k_end - k0));
                for (int r = 0; r < rlim; ++r) {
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
            __half* dst = Out + ((size_t)b * Sq + qi) * Dq + h * Dh;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { int d = lane + j * 32; if (d < Dh) dst[d] = __float2half(acc[j] * inv); }
        }
        return;
    }

    // Large Dh > 128 fallback (e.g. Dh=512 on pre-SM75)
    if (!valid) return;
    __shared__ float s_q[4 * 512], s_a[4 * 512];
    float* sq = s_q + warp * 512;
    float* sa = s_a + warp * 512;
    const __half* qr = Q + ((size_t)b * Sq + qi) * Dq + h * Dh;
    for (int d = lane; d < Dh; d += 32) { sq[d] = __half2float(qr[d]) * scale; sa[d] = 0.0f; }
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < k_end; ++k) {
        const __half* kr = kb + (size_t)k * Dkv;
        float dp = 0.0f;
        for (int d = lane; d < Dh; d += 32) dp = fmaf(sq[d], __half2float(kr[d]), dp);
        float sc = tf_warp_sum(dp);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        const __half* vr = vb + (size_t)k * Dkv;
        for (int d = lane; d < Dh; d += 32) sa[d] = fmaf(w, __half2float(vr[d]), sa[d] * alpha);
    }
    float inv = 1.0f / fmaxf(l_i, 1e-20f);
    __half* dst = Out + ((size_t)b * Sq + qi) * Dq + h * Dh;
    for (int d = lane; d < Dh; d += 32) dst[d] = __float2half(sa[d] * inv);
}

#define TF_DEFINE_CNN_FA2(DH_PAD) \
extern "C" __global__ void cnn_fa2_hd##DH_PAD##_f16( \
    const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V, \
    __half* __restrict__ Out, \
    int B, int Sq, int Sk, int H, int Hkv, int Dh, int is_causal, float scale) \
{ \
    tf_fa2_mma_impl<DH_PAD>(Q, K, V, Out, B, Sq, Sk, H, Hkv, Dh, is_causal, scale); \
}

#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
TF_DEFINE_CNN_FA2(32)
TF_DEFINE_CNN_FA2(48)
TF_DEFINE_CNN_FA2(64)
TF_DEFINE_CNN_FA2(80)
TF_DEFINE_CNN_FA2(96)
TF_DEFINE_CNN_FA2(128)
TF_DEFINE_CNN_FA2(160)
#endif
#undef TF_DEFINE_CNN_FA2

// =========================================================================
// High-Bandwidth FP16 NT GEMV (M <= 4) for CNN/Vision/Audio/Diffusion engines
// =========================================================================
extern "C" __global__ void cnn_gemv_f16_f16(
    const __half* __restrict__ X, const __half* __restrict__ W,
    const float* __restrict__ bias, __half* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    tf_gemv_f16_nt_impl<false>(X, W, bias, Y, M, N, K, has_beta, act);
}

extern "C" __global__ void cnn_gemv_f16_f32(
    const __half* __restrict__ X, const __half* __restrict__ W,
    const float* __restrict__ bias, float* __restrict__ Y,
    int M, int N, int K, int has_beta, int act)
{
    tf_gemv_f16_nt_impl<true>(X, W, bias, Y, M, N, K, has_beta, act);
}

// =========================================================================
// 2-Pass Split-HW GroupNorm (saturates all 82 SMs when HW >= 1024!)
// Pass 1: Grid (splits, G, B), Block (256, 1, 1) -> partial_stats[B, G, splits, 2]
// Pass 2: Grid (splits, G, B), Block (256, 1, 1) -> dst_f32 / dst_f16
// =========================================================================
extern "C" __global__ void cnn_groupnorm_pass1_f32(
    const float* __restrict__ src,
    float* __restrict__ partial_stats, // [B * G * splits * 2]
    int B, int HW, int C, int G, int splits)
{
    int sp = (int)blockIdx.x;
    int g  = (int)blockIdx.y;
    int bn = (int)blockIdx.z;
    if (sp >= splits || g >= G || bn >= B) return;

    int CpG = C / G;
    int c0 = g * CpG;
    int hw_per = (HW + splits - 1) / splits;
    int hw_s = sp * hw_per;
    int hw_e = min(HW, hw_s + hw_per);

    const float* base = src + (size_t)bn * HW * C + c0;
    float anchor = base[0];
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    float s1 = 0.0f, s2 = 0.0f;

    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2, C4 = C >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(base);
        int pos0 = tid / CpG4, cc4 = tid - pos0 * CpG4, pos_stride = tpg / CpG4;
        if (pos_stride > 0 && tid < pos_stride * CpG4) {
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                float4 v = b4[(size_t)pos * C4 + cc4];
                float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
                s1 += d0 + d1 + d2 + d3;
                s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        } else if (pos_stride == 0) {
            int npos = max(0, hw_e - hw_s);
            int tot4 = npos * CpG4;
            for (int idx = tid; idx < tot4; idx += tpg) {
                int lp = idx / CpG4, cc = idx - lp * CpG4;
                float4 v = b4[(size_t)(hw_s + lp) * C4 + cc];
                float d0 = v.x - anchor, d1 = v.y - anchor, d2 = v.z - anchor, d3 = v.w - anchor;
                s1 += d0 + d1 + d2 + d3;
                s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
    } else if ((CpG & 1) == 0 && (C & 1) == 0) {
        int CpG2 = CpG >> 1, C2 = C >> 1;
        const float2* b2 = reinterpret_cast<const float2*>(base);
        int pos0 = tid / CpG2, cc2 = tid - pos0 * CpG2, pos_stride = tpg / CpG2;
        if (pos_stride > 0 && tid < pos_stride * CpG2) {
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                float2 v = b2[(size_t)pos * C2 + cc2];
                float d0 = v.x - anchor, d1 = v.y - anchor;
                s1 += d0 + d1; s2 += d0 * d0 + d1 * d1;
            }
        } else if (pos_stride == 0) {
            int npos = max(0, hw_e - hw_s);
            int tot2 = npos * CpG2;
            for (int idx = tid; idx < tot2; idx += tpg) {
                int lp = idx / CpG2, cc = idx - lp * CpG2;
                float2 v = b2[(size_t)(hw_s + lp) * C2 + cc];
                float d0 = v.x - anchor, d1 = v.y - anchor;
                s1 += d0 + d1; s2 += d0 * d0 + d1 * d1;
            }
        }
    } else {
        int npos = max(0, hw_e - hw_s);
        int tot = npos * CpG;
        for (int idx = tid; idx < tot; idx += tpg) {
            int lp = idx / CpG, cc = idx - lp * CpG;
            float d = base[(size_t)(hw_s + lp) * C + cc] - anchor;
            s1 += d; s2 += d * d;
        }
    }

    __shared__ float sm1[32], sm2[32];
    s1 = tf_warp_sum(s1); s2 = tf_warp_sum(s2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { sm1[wid] = s1; sm2[wid] = s2; }
    __syncthreads();
    if (tid == 0) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts1 += sm1[j]; ts2 += sm2[j]; }
        size_t o = ((size_t)(bn * G + g) * splits + sp) * 2;
        partial_stats[o + 0] = ts1;
        partial_stats[o + 1] = ts2;
    }
}

extern "C" __global__ void cnn_groupnorm_pass2_act_f32(
    const float* __restrict__ src,
    const float* __restrict__ partial_stats,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int HW, int C, int G, int splits, float eps, int act)
{
    int sp = (int)blockIdx.x;
    int g  = (int)blockIdx.y;
    int bn = (int)blockIdx.z;
    if (sp >= splits || g >= G || bn >= B) return;

    int CpG = C / G;
    int c0 = g * CpG;
    int hw_per = (HW + splits - 1) / splits;
    int hw_s = sp * hw_per;
    int hw_e = min(HW, hw_s + hw_per);
    const float* base = src + (size_t)bn * HW * C + c0;
    float* o32 = dst_f32 ? (dst_f32 + (size_t)bn * HW * C + c0) : nullptr;
    __half* o16 = dst_f16 ? (dst_f16 + (size_t)bn * HW * C + c0) : nullptr;

    __shared__ float s_mean, s_inv;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    if (tid == 0) {
        const float* ps = partial_stats + ((size_t)(bn * G + g) * splits) * 2;
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int i = 0; i < splits; ++i) { ts1 += ps[i * 2 + 0]; ts2 += ps[i * 2 + 1]; }
        float total = (float)(HW * CpG);
        float dm = ts1 / total;
        float var = fmaxf(ts2 / total - dm * dm, 0.0f);
        s_mean = base[0] + dm;
        s_inv = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;

    if ((CpG & 3) == 0 && (C & 3) == 0) {
        int CpG4 = CpG >> 2, C4 = C >> 2;
        const float4* b4 = reinterpret_cast<const float4*>(base);
        const float4* w4 = reinterpret_cast<const float4*>(w + c0);
        const float4* bi4 = reinterpret_cast<const float4*>(b + c0);
        float4* o32_4 = o32 ? reinterpret_cast<float4*>(o32) : nullptr;
        uint2* o16_4 = o16 ? reinterpret_cast<uint2*>(o16) : nullptr;
        int pos0 = tid / CpG4, cc4 = tid - pos0 * CpG4, pos_stride = tpg / CpG4;
        if (pos_stride > 0 && tid < pos_stride * CpG4) {
            float4 ww = w4[cc4], bb = bi4[cc4];
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                size_t off4 = (size_t)pos * C4 + cc4;
                float4 v = b4[off4];
                float4 o = make_float4(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                    cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                    cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
                if (o32_4) o32_4[off4] = o;
                if (o16_4) o16_4[off4] = tf_pack_float4_u2(o);
            }
        } else if (pos_stride == 0) {
            int npos = max(0, hw_e - hw_s);
            int tot4 = npos * CpG4;
            for (int idx = tid; idx < tot4; idx += tpg) {
                int lp = idx / CpG4, cc = idx - lp * CpG4;
                size_t off4 = (size_t)(hw_s + lp) * C4 + cc;
                float4 v = b4[off4], ww = w4[cc], bb = bi4[cc];
                float4 o = make_float4(
                    cnn_act((v.x - mean) * inv * ww.x + bb.x, act),
                    cnn_act((v.y - mean) * inv * ww.y + bb.y, act),
                    cnn_act((v.z - mean) * inv * ww.z + bb.z, act),
                    cnn_act((v.w - mean) * inv * ww.w + bb.w, act));
                if (o32_4) o32_4[off4] = o;
                if (o16_4) o16_4[off4] = tf_pack_float4_u2(o);
            }
        }
    } else if ((CpG & 1) == 0 && (C & 1) == 0) {
        int CpG2 = CpG >> 1, C2 = C >> 1;
        const float2* b2 = reinterpret_cast<const float2*>(base);
        const float2* w2 = reinterpret_cast<const float2*>(w + c0);
        const float2* bi2 = reinterpret_cast<const float2*>(b + c0);
        float2* o32_2 = o32 ? reinterpret_cast<float2*>(o32) : nullptr;
        uint32_t* o16_2 = o16 ? reinterpret_cast<uint32_t*>(o16) : nullptr;
        int pos0 = tid / CpG2, cc2 = tid - pos0 * CpG2, pos_stride = tpg / CpG2;
        if (pos_stride > 0 && tid < pos_stride * CpG2) {
            float2 ww = w2[cc2], bb = bi2[cc2];
            for (int pos = hw_s + pos0; pos < hw_e; pos += pos_stride) {
                size_t off2 = (size_t)pos * C2 + cc2;
                float2 v = b2[off2];
                float o0 = cnn_act((v.x - mean) * inv * ww.x + bb.x, act);
                float o1 = cnn_act((v.y - mean) * inv * ww.y + bb.y, act);
                if (o32_2) o32_2[off2] = make_float2(o0, o1);
                if (o16_2) o16_2[off2] = tf_pack_f32x2_to_f16x2(o0, o1);
            }
        } else if (pos_stride == 0) {
            int npos = max(0, hw_e - hw_s);
            int tot2 = npos * CpG2;
            for (int idx = tid; idx < tot2; idx += tpg) {
                int lp = idx / CpG2, cc = idx - lp * CpG2;
                size_t off2 = (size_t)(hw_s + lp) * C2 + cc;
                float2 v = b2[off2], ww = w2[cc], bb = bi2[cc];
                float o0 = cnn_act((v.x - mean) * inv * ww.x + bb.x, act);
                float o1 = cnn_act((v.y - mean) * inv * ww.y + bb.y, act);
                if (o32_2) o32_2[off2] = make_float2(o0, o1);
                if (o16_2) o16_2[off2] = tf_pack_f32x2_to_f16x2(o0, o1);
            }
        }
    } else {
        int npos = max(0, hw_e - hw_s);
        int tot = npos * CpG;
        for (int idx = tid; idx < tot; idx += tpg) {
            int lp = idx / CpG, cc = idx - lp * CpG;
            int c = c0 + cc;
            size_t off = (size_t)(hw_s + lp) * C + cc;
            float v = cnn_act((base[off] - mean) * inv * w[c] + b[c], act);
            if (o32) o32[off] = v;
            if (o16) o16[off] = __float2half(v);
        }
    }
}

// =========================================================================
// 100% Coalesced NHWC GroupNorm (processes all G groups contiguously in float4!)
// Eliminates 16x uncoalesced cache-line waste when C/G is small (e.g. C=64, G=32 -> CpG=2).
// Requires: (C & 3) == 0, C <= 1024, G <= 64, ((C / G) & 1) == 0.
// Grid: (splits, B, 1), Block: (tpg, 1, 1) where C4 = C >> 2, p_stride = max(1, 256 / C4), tpg = p_stride * C4.
// =========================================================================
extern "C" __global__ void cnn_groupnorm_nhwc_p1_f32(
    const float* __restrict__ src,
    float* __restrict__ stats, // [B, splits, G, 2]
    int B, int HW, int C, int G, int splits)
{
    int sp = (int)blockIdx.x;
    int bn = (int)blockIdx.y;
    if (sp >= splits || bn >= B) return;
    int CpG = C / G;
    int C4 = C >> 2;
    int tid = (int)threadIdx.x;
    int p_stride = (int)blockDim.x / C4;
    int p_lane = tid / C4;
    int c4 = tid - p_lane * C4;

    const float* base = src + (size_t)bn * HW * C;
    const float4* b4 = reinterpret_cast<const float4*>(base);

    __shared__ float s_anchor[64], sm1[64], sm2[64];
    if (tid < G) {
        s_anchor[tid] = base[tid * CpG];
        sm1[tid] = 0.0f;
        sm2[tid] = 0.0f;
    }
    __syncthreads();

    int chunk = (HW + splits - 1) / splits;
    int hw_s = sp * chunk;
    int hw_e = min(HW, hw_s + chunk);

    int c_base = c4 << 2;
    int g0 = c_base / CpG;
    int g1 = (c_base + 2) / CpG;

    if (g0 == g1) {
        float anch = s_anchor[g0];
        float s1 = 0.0f, s2 = 0.0f;
        for (int pos = hw_s + p_lane; pos < hw_e; pos += p_stride) {
            float4 v = b4[(size_t)pos * C4 + c4];
            float d0 = v.x - anch, d1 = v.y - anch, d2 = v.z - anch, d3 = v.w - anch;
            s1 += d0 + d1 + d2 + d3;
            s2 += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        atomicAdd(&sm1[g0], s1);
        atomicAdd(&sm2[g0], s2);
    } else {
        float a0 = s_anchor[g0], a1 = s_anchor[g1];
        float s1a = 0.0f, s2a = 0.0f, s1b = 0.0f, s2b = 0.0f;
        for (int pos = hw_s + p_lane; pos < hw_e; pos += p_stride) {
            float4 v = b4[(size_t)pos * C4 + c4];
            float d0 = v.x - a0, d1 = v.y - a0, d2 = v.z - a1, d3 = v.w - a1;
            s1a += d0 + d1; s2a += d0 * d0 + d1 * d1;
            s1b += d2 + d3; s2b += d2 * d2 + d3 * d3;
        }
        atomicAdd(&sm1[g0], s1a); atomicAdd(&sm2[g0], s2a);
        atomicAdd(&sm1[g1], s1b); atomicAdd(&sm2[g1], s2b);
    }
    __syncthreads();
    if (tid < G) {
        size_t o = ((size_t)(bn * splits + sp) * G + tid) * 2;
        stats[o] = sm1[tid];
        stats[o + 1] = sm2[tid];
    }
}

extern "C" __global__ void cnn_groupnorm_nhwc_p2_act_f32(
    const float* __restrict__ src,
    const float* __restrict__ stats, // [B, splits, G, 2]
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_f16,
    int B, int HW, int C, int G, int splits, float eps, int act)
{
    int sp = (int)blockIdx.x;
    int bn = (int)blockIdx.y;
    if (sp >= splits || bn >= B) return;
    int CpG = C / G;
    int C4 = C >> 2;
    int tid = (int)threadIdx.x;
    int p_stride = (int)blockDim.x / C4;
    int p_lane = tid / C4;
    int c4 = tid - p_lane * C4;

    const float* base = src + (size_t)bn * HW * C;
    const float4* b4 = reinterpret_cast<const float4*>(base);
    float4* o32_4 = dst_f32 ? reinterpret_cast<float4*>(dst_f32 + (size_t)bn * HW * C) : nullptr;
    uint2* o16_4 = dst_f16 ? reinterpret_cast<uint2*>(dst_f16 + (size_t)bn * HW * C) : nullptr;

    __shared__ float s_mean[64], s_inv[64];
    if (tid < G) {
        float ts1 = 0.0f, ts2 = 0.0f;
        for (int s = 0; s < splits; ++s) {
            size_t o = ((size_t)(bn * splits + s) * G + tid) * 2;
            ts1 += stats[o];
            ts2 += stats[o + 1];
        }
        float inv_tot = 1.0f / (float)(HW * CpG);
        float dm = ts1 * inv_tot;
        float var = fmaxf(ts2 * inv_tot - dm * dm, 0.0f);
        s_mean[tid] = base[tid * CpG] + dm;
        s_inv[tid] = rsqrtf(var + eps);
    }
    __syncthreads();

    int c_base = c4 << 2;
    int g0 = c_base / CpG;
    int g1 = (c_base + 2) / CpG;
    float m0 = s_mean[g0], iv0 = s_inv[g0];
    float m1 = s_mean[g1], iv1 = s_inv[g1];
    float4 ww = reinterpret_cast<const float4*>(w)[c4];
    float4 bb = reinterpret_cast<const float4*>(b)[c4];
    float sc0 = iv0 * ww.x, sh0 = bb.x - m0 * sc0;
    float sc1 = iv0 * ww.y, sh1 = bb.y - m0 * sc1;
    float sc2 = iv1 * ww.z, sh2 = bb.z - m1 * sc2;
    float sc3 = iv1 * ww.w, sh3 = bb.w - m1 * sc3;

    int chunk = (HW + splits - 1) / splits;
    int hw_s = sp * chunk;
    int hw_e = min(HW, hw_s + chunk);

    for (int pos = hw_s + p_lane; pos < hw_e; pos += p_stride) {
        size_t off4 = (size_t)pos * C4 + c4;
        float4 v = b4[off4];
        float4 o = make_float4(
            cnn_act(fmaf(v.x, sc0, sh0), act),
            cnn_act(fmaf(v.y, sc1, sh1), act),
            cnn_act(fmaf(v.z, sc2, sh2), act),
            cnn_act(fmaf(v.w, sc3, sh3), act));
        if (o32_4) o32_4[off4] = o;
        if (o16_4) o16_4[off4] = tf_pack_float4_u2(o);
    }
}

// =========================================================================
// FP16 Tensor Core Winograd F(2x2, 3x3) (exact {+1,-1,0.5} transform!)
// Cuts 3x3 stride-1 pad-1 conv FLOPs & im2col traffic by 2.25x with zero precision loss!
// =========================================================================
// 1. Weight transform (run ONCE at create()): W_src [Co, 9*Ci] FP16 (kh, kw, ci) -> U_dst [16, Co, Ci] FP16
extern "C" __global__ void cnn_wino2x2_weights_f16(
    const __half* __restrict__ W_src,
    __half* __restrict__ U_dst,
    int Co, int Ci)
{
    int ci = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int co = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (ci >= Ci || co >= Co) return;
    const __half* wr = W_src + (size_t)co * (9 * Ci) + ci;
    float g[3][3];
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh)
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw)
            g[kh][kw] = __half2float(wr[(size_t)(kh * 3 + kw) * Ci]);
    float t[4][3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        t[0][j] = g[0][j];
        t[1][j] = 0.5f * (g[0][j] + g[1][j] + g[2][j]);
        t[2][j] = 0.5f * (g[0][j] - g[1][j] + g[2][j]);
        t[3][j] = g[2][j];
    }
    size_t plane_stride = (size_t)Co * Ci;
    size_t idx = (size_t)co * Ci + ci;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float u0 = t[i][0];
        float u1 = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
        float u2 = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
        float u3 = t[i][2];
        U_dst[(size_t)(i * 4 + 0) * plane_stride + idx] = __float2half(u0);
        U_dst[(size_t)(i * 4 + 1) * plane_stride + idx] = __float2half(u1);
        U_dst[(size_t)(i * 4 + 2) * plane_stride + idx] = __float2half(u2);
        U_dst[(size_t)(i * 4 + 3) * plane_stride + idx] = __float2half(u3);
    }
}

// 2. Input transform: src [B, H, W, Ci] FP32 -> V_dst [16, P_tot, Ci] FP16 (grid-stride p, 64-reg in-place!)
extern "C" __global__ void cnn_wino2x2_in_vec4_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ V_dst,
    int B, int H, int W, int Ci)
{
    int Ci4 = Ci >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Ci4) return;
    int nH = (H + 1) >> 1, nW = (W + 1) >> 1;
    int tw = nH * nW;
    int P_tot = B * tw;
    uint2* v4 = reinterpret_cast<uint2*>(V_dst);
    size_t plane_stride4 = (size_t)P_tot * Ci4;
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_tot; p += (int)(gridDim.y * blockDim.y)) {
        int b = p / tw, rem = p - b * tw;
        int th = rem / nW, tx = rem - th * nW;
        int y0 = th * 2 - 1, x0 = tx * 2 - 1;
        const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)b * H * W * Ci);

        float4 t[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = x0 + j;
            bool xok = ((unsigned)x < (unsigned)W);
            float4 d0 = (xok && (unsigned)(y0 + 0) < (unsigned)H) ? s4[((size_t)(y0 + 0) * W + x) * Ci4 + c4] : z4;
            float4 d1 = (xok && (unsigned)(y0 + 1) < (unsigned)H) ? s4[((size_t)(y0 + 1) * W + x) * Ci4 + c4] : z4;
            float4 d2 = (xok && (unsigned)(y0 + 2) < (unsigned)H) ? s4[((size_t)(y0 + 2) * W + x) * Ci4 + c4] : z4;
            float4 d3 = (xok && (unsigned)(y0 + 3) < (unsigned)H) ? s4[((size_t)(y0 + 3) * W + x) * Ci4 + c4] : z4;
            t[0][j] = sub4(d0, d2);
            t[1][j] = add4(d1, d2);
            t[2][j] = sub4(d2, d1);
            t[3][j] = sub4(d1, d3);
        }
        size_t idx4 = (size_t)p * Ci4 + c4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[(size_t)(i * 4 + 0) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][0], t[i][2]));
            v4[(size_t)(i * 4 + 1) * plane_stride4 + idx4] = tf_pack_float4_u2(add4(t[i][1], t[i][2]));
            v4[(size_t)(i * 4 + 2) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][2], t[i][1]));
            v4[(size_t)(i * 4 + 3) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][1], t[i][3]));
        }
    }
}

// 2b. FP16-input Winograd Input transform: src [B, H, W, Ci] FP16 -> V_dst [16, P_tot, Ci] FP16 (grid-stride p!)
extern "C" __global__ void cnn_wino2x2_in_vec4_f16_to_f16(
    const __half* __restrict__ src,
    __half* __restrict__ V_dst,
    int B, int H, int W, int Ci)
{
    int Ci4 = Ci >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= Ci4) return;
    int nH = (H + 1) >> 1, nW = (W + 1) >> 1;
    int tw = nH * nW;
    int P_tot = B * tw;
    uint2* v4 = reinterpret_cast<uint2*>(V_dst);
    size_t plane_stride4 = (size_t)P_tot * Ci4;
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_tot; p += (int)(gridDim.y * blockDim.y)) {
        int b = p / tw, rem = p - b * tw;
        int th = rem / nW, tx = rem - th * nW;
        int y0 = th * 2 - 1, x0 = tx * 2 - 1;
        const uint2* s4 = reinterpret_cast<const uint2*>(src + (size_t)b * H * W * Ci);

        float4 t[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int x = x0 + j;
            bool xok = ((unsigned)x < (unsigned)W);
            float4 d0 = (xok && (unsigned)(y0 + 0) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 0) * W + x) * Ci4 + c4]) : z4;
            float4 d1 = (xok && (unsigned)(y0 + 1) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 1) * W + x) * Ci4 + c4]) : z4;
            float4 d2 = (xok && (unsigned)(y0 + 2) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 2) * W + x) * Ci4 + c4]) : z4;
            float4 d3 = (xok && (unsigned)(y0 + 3) < (unsigned)H) ? tf_unpack_half4_u2(s4[((size_t)(y0 + 3) * W + x) * Ci4 + c4]) : z4;
            t[0][j] = sub4(d0, d2);
            t[1][j] = add4(d1, d2);
            t[2][j] = sub4(d2, d1);
            t[3][j] = sub4(d1, d3);
        }
        size_t idx4 = (size_t)p * Ci4 + c4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[(size_t)(i * 4 + 0) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][0], t[i][2]));
            v4[(size_t)(i * 4 + 1) * plane_stride4 + idx4] = tf_pack_float4_u2(add4(t[i][1], t[i][2]));
            v4[(size_t)(i * 4 + 2) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][2], t[i][1]));
            v4[(size_t)(i * 4 + 3) * plane_stride4 + idx4] = tf_pack_float4_u2(sub4(t[i][1], t[i][3]));
        }
    }
}

    // 3b. FP16-input Winograd Output transform (grid-stride p, 2x less M_src DRAM traffic!):
    extern "C" __global__ void cnn_wino2x2_out_vec4_f16_to_f32(
        const __half* __restrict__ M_src,
        const float* __restrict__ bias,
        const float* __restrict__ res,
        float* __restrict__ dst,
        int B, int H, int W, int Co, int act)
    {
        int Co4 = Co >> 2;
        int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (c4 >= Co4) return;
        int nH = (H + 1) >> 1, nW = (W + 1) >> 1;
        int tw = nH * nW;
        int P_tot = B * tw;
        const uint2* m4 = reinterpret_cast<const uint2*>(M_src);
        size_t plane_stride4 = (size_t)P_tot * Co4;
        auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
        auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };
        float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int p = (int)(blockIdx.y * blockDim.y + threadIdx.y); p < P_tot; p += (int)(gridDim.y * blockDim.y)) {
            size_t idx4 = (size_t)p * Co4 + c4;
            float4 t[2][4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 m0 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(0 * 4 + j) * plane_stride4 + idx4));
                float4 m1 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(1 * 4 + j) * plane_stride4 + idx4));
                float4 m2 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(2 * 4 + j) * plane_stride4 + idx4));
                float4 m3 = tf_unpack_half4_u2(tf_ld_cs_u2(m4 + (size_t)(3 * 4 + j) * plane_stride4 + idx4));
                t[0][j] = add4(add4(m0, m1), m2);
                t[1][j] = sub4(sub4(m1, m2), m3);
            }
            int b = p / tw, rem = p - b * tw;
            int th = rem / nW, tx = rem - th * nW;
            int y0 = th * 2, x0 = tx * 2;
            float4* d4 = reinterpret_cast<float4*>(dst + (size_t)b * H * W * Co);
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
                    float4 v = add4(y_out[j], bv);
                    if (act != 0) {
                        v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
                        v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
                    }
                    if (r4) v = add4(v, r4[o4]);
                    d4[o4] = v;
                }
            }
        }
    }

// 3. Output transform + fused bias + act + optional residual:
// M_src [16, P_tot, Co] FP32 -> dst [B, H, W, Co] FP32 (vectorized float4 when Co%4==0)
// Grid: ((Co/4 + 31)/32, (P_tot + 7)/8, 1), Block: (32, 8, 1)
extern "C" __global__ void cnn_wino2x2_out_vec4_f32(
    const float* __restrict__ M_src,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ dst,
    int B, int H, int W, int Co, int act)
{
    int Co4 = Co >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int nH = (H + 1) >> 1, nW = (W + 1) >> 1;
    int P_tot = B * nH * nW;
    if (c4 >= Co4 || p >= P_tot) return;

    const float4* m4 = reinterpret_cast<const float4*>(M_src);
    size_t plane_stride4 = (size_t)P_tot * Co4;
    size_t idx4 = (size_t)p * Co4 + c4;
    auto add4 = [](float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); };
    auto sub4 = [](float4 a, float4 b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); };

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

    float4 bv = bias ? reinterpret_cast<const float4*>(bias)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int tw = nH * nW;
    int b = p / tw, rem = p - b * tw;
    int th = rem / nW, tx = rem - th * nW;
    int y0 = th * 2, x0 = tx * 2;
    float4* d4 = reinterpret_cast<float4*>(dst + (size_t)b * H * W * Co);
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
            float4 v = add4(y_out[j], bv);
            if (act != 0) {
                v.x = cnn_act(v.x, act); v.y = cnn_act(v.y, act);
                v.z = cnn_act(v.z, act); v.w = cnn_act(v.w, act);
            }
            if (r4) v = add4(v, r4[o4]);
            d4[o4] = v;
        }
    }
}
