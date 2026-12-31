// SPDX-License-Identifier: MIT
// tinyfused reusable Bare-CUDA Zero-Im2col Dilated Conv1d, Vocoder & BiLSTM Kernel Suite
// Shared by BOTH bare_cuda_kokoro (Kokoro-82M) and bare_cuda_piper (Piper VITS HiFi-GAN)!
//
// Features:
//   - Zero-im2col sliding-window Ampere/Ada Tensor Core dilated Conv1d:
//       * mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (FP16 inputs/weights, IEEE FP32 accum)
//       * cp.async.cg.shared.global 16-byte hardware async copies with predicated zero-fill
//       * Double-buffered weight taps sB[2] overlapping L2/DRAM fetches with Tensor Core MMA
//       * Bank-conflict-free STRIDE=40 halfs (80 B) + 2x N-tile ldmatrix.x4 loads
//       * Direct register-to-global vectorized float2/half2 fused epilogues (0 smem staging, 0 spills!)
//   - Polyphase ConvTranspose1d col2im + bias + reflect_left_1 + add_src + optional fused LeakyReLU->FP16
//   - Depthwise ConvTranspose1d (k=3, s=2) for AdaINResBlk1d.pool
//   - Single-pass shifted FP32 InstanceNorm1d + fused AdaIN + Snake1d / LeakyReLU
//   - Coalesced GPU BiLSTM (H=256, both directions in parallel: exact FP32 + 1024-thread FP16-weight)
//
// Assumes tf_cuda_common.cuh is available on NVRTC include path or prepended.
#pragma once
#ifndef TF_CUDA_CONV1D_CUH
#define TF_CUDA_CONV1D_CUH

#include "tf_cuda_common.cuh"

static constexpr int CEPI_STORE_F32          = 0; // out[t,c] = y
static constexpr int CEPI_RESIDUAL_F32       = 1; // out[t,c] += y
static constexpr int CEPI_SC_SCALE_F32       = 2; // out[t,c] = (y + skip[t,c]) * scale
static constexpr int CEPI_STORE_F16          = 3; // out_f16[t,c] = half(y)
static constexpr int CEPI_ACC_SCALE          = 4; // out[t,c] += y * scale
static constexpr int CEPI_RB_SKIP_LRELU      = 5; // r = y + skip[t,c]; out[t,c] = r; aux_f16[t,c] = half(lrelu(r, scale))
static constexpr int CEPI_RB_SKIP_ACC        = 6; // out[t,c] += y + skip[t,c]
static constexpr int CEPI_RB_SKIP_STORE      = 7; // out[t,c]  = y + skip[t,c]
static constexpr int CEPI_STORE_LRELU_F16    = 8; // out[t,c] = y; aux_f16[t,c] = half(lrelu(y, scale))
static constexpr int CEPI_RESIDUAL_LRELU_F16 = 9; // r = out[t,c] + y; out[t,c] = r; aux_f16[t,c] = half(lrelu(r, scale))
static constexpr int CEPI_LRELU_F16_ONLY     = 10; // out_f16[t,c] = half(lrelu(y, scale)) (zero FP32 DRAM write!)

// =========================================================================
// 1. ZERO-IM2COL SLIDING-WINDOW TENSOR CORE DILATED CONV1D (FP16 -> FP32)
//    Layout: X[T, C_in_pad] fp16, W[K_sz, C_out, C_in_pad] fp16, bias[C_out] fp32
//    Dynamic shared memory layout:
//      sB[2][BN * 40] halfs  (2 * BN * 80 bytes)
//      sA[span * 40]  halfs  ((BM + (K_sz - 1) * dilation) * 80 bytes)
// =========================================================================

__device__ __forceinline__ void tf_conv1d_epi_scalar(
    int epi, size_t oi, float y,
    void* out, const float* skip, __half* aux_f16, float scale)
{
    float* out_f32 = reinterpret_cast<float*>(out);
    switch (epi) {
        case CEPI_RESIDUAL_F32:
            out_f32[oi] += y;
            break;
        case CEPI_SC_SCALE_F32:
            out_f32[oi] = (y + skip[oi]) * scale;
            break;
        case CEPI_STORE_F16:
            reinterpret_cast<__half*>(out)[oi] = __float2half_rn(y);
            break;
        case CEPI_ACC_SCALE:
            out_f32[oi] += y * scale;
            break;
        case CEPI_RB_SKIP_LRELU: {
            float r = y + skip[oi];
            out_f32[oi] = r;
            aux_f16[oi] = __float2half_rn((r >= 0.0f) ? r : (r * scale));
            break;
        }
        case CEPI_RB_SKIP_ACC:
            out_f32[oi] += y + skip[oi];
            break;
        case CEPI_RB_SKIP_STORE:
            out_f32[oi] = y + skip[oi];
            break;
        case CEPI_STORE_LRELU_F16:
            out_f32[oi] = y;
            aux_f16[oi] = __float2half_rn((y >= 0.0f) ? y : (y * scale));
            break;
        case CEPI_RESIDUAL_LRELU_F16: {
            float r = out_f32[oi] + y;
            out_f32[oi] = r;
            aux_f16[oi] = __float2half_rn((r >= 0.0f) ? r : (r * scale));
            break;
        }
        case CEPI_LRELU_F16_ONLY: {
            float a = (y >= 0.0f) ? y : (y * scale);
            reinterpret_cast<__half*>(out)[oi] = __float2half_rn(a);
            break;
        }
        default: // CEPI_STORE_F32
            out_f32[oi] = y;
            break;
    }
}

__device__ __forceinline__ void tf_conv1d_epi_pair(
    int epi, int gt, int gn, int T, int C_out,
    float v0, float v1,
    const float* __restrict__ bias,
    void* __restrict__ out,
    const float* __restrict__ skip,
    __half* __restrict__ aux_f16,
    float scale)
{
    if (gt >= T || gn >= C_out) return;
    if ((gn + 1 < C_out) && ((C_out & 1) == 0)) {
        float2 b2 = *reinterpret_cast<const float2*>(bias + gn);
        float y0 = v0 + b2.x;
        float y1 = v1 + b2.y;
        size_t oi = (size_t)gt * (size_t)C_out + (size_t)gn;
        float* out_f32 = reinterpret_cast<float*>(out);
        switch (epi) {
            case CEPI_RESIDUAL_F32: {
                float2 cur = *reinterpret_cast<const float2*>(out_f32 + oi);
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(cur.x + y0, cur.y + y1);
                break;
            }
            case CEPI_SC_SCALE_F32: {
                float2 sk = *reinterpret_cast<const float2*>(skip + oi);
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2((y0 + sk.x) * scale, (y1 + sk.y) * scale);
                break;
            }
            case CEPI_STORE_F16: {
                *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(out) + oi) = __floats2half2_rn(y0, y1);
                break;
            }
            case CEPI_ACC_SCALE: {
                float2 cur = *reinterpret_cast<const float2*>(out_f32 + oi);
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(cur.x + y0 * scale, cur.y + y1 * scale);
                break;
            }
            case CEPI_RB_SKIP_LRELU: {
                float2 sk = *reinterpret_cast<const float2*>(skip + oi);
                float r0 = y0 + sk.x;
                float r1 = y1 + sk.y;
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(r0, r1);
                float a0 = (r0 >= 0.0f) ? r0 : (r0 * scale);
                float a1 = (r1 >= 0.0f) ? r1 : (r1 * scale);
                *reinterpret_cast<__half2*>(aux_f16 + oi) = __floats2half2_rn(a0, a1);
                break;
            }
            case CEPI_RB_SKIP_ACC: {
                float2 sk = *reinterpret_cast<const float2*>(skip + oi);
                float2 cur = *reinterpret_cast<const float2*>(out_f32 + oi);
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(cur.x + y0 + sk.x, cur.y + y1 + sk.y);
                break;
            }
            case CEPI_RB_SKIP_STORE: {
                float2 sk = *reinterpret_cast<const float2*>(skip + oi);
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(y0 + sk.x, y1 + sk.y);
                break;
            }
            case CEPI_STORE_LRELU_F16: {
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(y0, y1);
                float a0 = (y0 >= 0.0f) ? y0 : (y0 * scale);
                float a1 = (y1 >= 0.0f) ? y1 : (y1 * scale);
                *reinterpret_cast<__half2*>(aux_f16 + oi) = __floats2half2_rn(a0, a1);
                break;
            }
            case CEPI_RESIDUAL_LRELU_F16: {
                float2 cur = *reinterpret_cast<const float2*>(out_f32 + oi);
                float r0 = cur.x + y0;
                float r1 = cur.y + y1;
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(r0, r1);
                float a0 = (r0 >= 0.0f) ? r0 : (r0 * scale);
                float a1 = (r1 >= 0.0f) ? r1 : (r1 * scale);
                *reinterpret_cast<__half2*>(aux_f16 + oi) = __floats2half2_rn(a0, a1);
                break;
            }
            case CEPI_LRELU_F16_ONLY: {
                float a0 = (y0 >= 0.0f) ? y0 : (y0 * scale);
                float a1 = (y1 >= 0.0f) ? y1 : (y1 * scale);
                *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(out) + oi) = __floats2half2_rn(a0, a1);
                break;
            }
            default: // CEPI_STORE_F32
                *reinterpret_cast<float2*>(out_f32 + oi) = make_float2(y0, y1);
                break;
        }
    } else {
        size_t oi = (size_t)gt * (size_t)C_out + (size_t)gn;
        tf_conv1d_epi_scalar(epi, oi, v0 + bias[gn], out, skip, aux_f16, scale);
        if (gn + 1 < C_out) {
            tf_conv1d_epi_scalar(epi, oi + 1, v1 + bias[gn + 1], out, skip, aux_f16, scale);
        }
    }
}

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void tf_conv1d_mma_f16_impl(
    const __half* __restrict__ X,
    const __half* __restrict__ W,
    const float* __restrict__ bias,
    void* __restrict__ out,
    const float* __restrict__ skip,
    __half* __restrict__ aux_f16,
    int T, int C_in_pad, int C_out,
    int K_sz, int dilation, int pad,
    int epi, float scale)
{
    constexpr int BK = 32;
    constexpr int STRIDE = 40; // 40 halfs = 80 B: 16B aligned + 0 bank conflicts on ldmatrix!
    constexpr int TPG = WM * WN * 32;
    constexpr int TM = (BM / WM) / 16;
    constexpr int TN = (BN / WN) / 8;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sB0 = reinterpret_cast<__half*>(smem_raw);
    __half* sB1 = sB0 + BN * STRIDE;
    __half* sA  = sB1 + BN * STRIDE;

    const int n0 = (int)blockIdx.x * BN;
    const int t0 = (int)blockIdx.y * BM;
    if (t0 >= T || n0 >= C_out) return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = wid / WN;
    const int warp_n = wid % WN;

    const int span = BM + (K_sz - 1) * dilation;
    const int a_u4 = span * 4;      // 4 x 16B chunks per row (BK = 32 halfs)
    constexpr int B_U4 = BN * 4;
    const int t_base = t0 - pad;
    const size_t w_tap_stride = (size_t)C_out * (size_t)C_in_pad;

#if TF_HAS_MMA_SM75
    float acc[TM][TN][4];
    #pragma unroll
    for (int im = 0; im < TM; ++im) {
        #pragma unroll
        for (int in = 0; in < TN; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    for (int c0 = 0; c0 < C_in_pad; c0 += BK) {
        // 1. Async-load full receptive field tile sA[span, 32] ONCE for all K_sz taps!
        for (int idx = tid; idx < a_u4; idx += TPG) {
            int r = idx >> 2;
            int c8 = (idx & 3) << 3;
            int gt = t_base + r;
            bool valid = (gt >= 0 && gt < T);
            const void* src = valid ? static_cast<const void*>(X + (size_t)gt * C_in_pad + c0 + c8)
                                    : static_cast<const void*>(X);
            tf_cp_async_16_zero(sA + r * STRIDE + c8, src, valid);
        }
        // Also async-load tap ki = 0 into sB0 in the SAME async batch!
        {
            const __half* W0 = W;
            for (int idx = tid; idx < B_U4; idx += TPG) {
                int r = idx >> 2;
                int c8 = (idx & 3) << 3;
                int gn = n0 + r;
                bool valid = (gn < C_out);
                const void* src = valid ? static_cast<const void*>(W0 + (size_t)gn * C_in_pad + c0 + c8)
                                        : static_cast<const void*>(W0);
                tf_cp_async_16_zero(sB0 + r * STRIDE + c8, src, valid);
            }
        }
        tf_cp_async_commit();
        tf_cp_async_wait_all();
        __syncthreads();

        // 2. Stream K_sz weight taps with double-buffered sB0/sB1 while sA stays pinned in SMEM!
        for (int ki = 0; ki < K_sz; ++ki) {
            __half* sB_cur = (ki & 1) ? sB1 : sB0;
            __half* sB_nxt = (ki & 1) ? sB0 : sB1;

            if (ki + 1 < K_sz) {
                const __half* W_nxt = W + (size_t)(ki + 1) * w_tap_stride;
                for (int idx = tid; idx < B_U4; idx += TPG) {
                    int r = idx >> 2;
                    int c8 = (idx & 3) << 3;
                    int gn = n0 + r;
                    bool valid = (gn < C_out);
                    const void* src = valid ? static_cast<const void*>(W_nxt + (size_t)gn * C_in_pad + c0 + c8)
                                            : static_cast<const void*>(W_nxt);
                    tf_cp_async_16_zero(sB_nxt + r * STRIDE + c8, src, valid);
                }
                tf_cp_async_commit();
            }

            const int a_row_off = ki * dilation;
            const int q = lane >> 3;
            const int b_row_lane = ((q >> 1) << 3) + (lane & 7);
            const int b_col_lane = (q & 1) << 3;
            const int a_row_lane = lane & 15;
            const int a_col_lane = (lane >> 4) << 3;

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                unsigned int a_reg[TM][4];
                #pragma unroll
                for (int im = 0; im < TM; ++im) {
                    int ar = a_row_off + (warp_m * TM + im) * 16 + a_row_lane;
                    tf_ldmatrix_x4(a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                                   sA + ar * STRIDE + kk + a_col_lane);
                }
                #pragma unroll
                for (int in = 0; in < TN; in += 2) {
                    int br = (warp_n * TN + in) * 8 + b_row_lane;
                    unsigned int b0, b1, b2, b3;
                    tf_ldmatrix_x4(b0, b1, b2, b3, sB_cur + br * STRIDE + kk + b_col_lane);
                    #pragma unroll
                    for (int im = 0; im < TM; ++im) {
                        tf_mma_m16n8k16_f16_f32_compat(
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                            b0, b1,
                            acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3]);
                        tf_mma_m16n8k16_f16_f32_compat(
                            acc[im][in + 1][0], acc[im][in + 1][1], acc[im][in + 1][2], acc[im][in + 1][3],
                            a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3],
                            b2, b3,
                            acc[im][in + 1][0], acc[im][in + 1][1], acc[im][in + 1][2], acc[im][in + 1][3]);
                    }
                }
            }

            if (ki + 1 < K_sz) {
                tf_cp_async_wait_all();
            }
            __syncthreads();
        }
    }

    // 3. Zero-SMEM direct register-to-global vectorized fused epilogue!
    const int grp = lane >> 2;         // 0..7
    const int tig = lane & 3;          // 0..3
    #pragma unroll
    for (int im = 0; im < TM; ++im) {
        int r0 = t0 + (warp_m * TM + im) * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < TN; ++in) {
            int gn = n0 + (warp_n * TN + in) * 8 + tig * 2;
            tf_conv1d_epi_pair(epi, r0, gn, T, C_out,
                               acc[im][in][0], acc[im][in][1],
                               bias, out, skip, aux_f16, scale);
            tf_conv1d_epi_pair(epi, r1, gn, T, C_out,
                               acc[im][in][2], acc[im][in][3],
                               bias, out, skip, aux_f16, scale);
        }
    }
#else
    // Portable fallback for SM < 80 (e.g. T4 sm_75, Pascal sm_61)
    for (int elem = tid; elem < BM * BN; elem += TPG) {
        int lm = elem / BN;
        int ln = elem % BN;
        int gt = t0 + lm;
        int gn = n0 + ln;
        if (gt >= T || gn >= C_out) continue;
        float sum = 0.0f;
        for (int ki = 0; ki < K_sz; ++ki) {
            int ti = gt - pad + ki * dilation;
            if (ti < 0 || ti >= T) continue;
            const __half* xp = X + (size_t)ti * C_in_pad;
            const __half* wp = W + (size_t)ki * w_tap_stride + (size_t)gn * C_in_pad;
            for (int ci = 0; ci < C_in_pad; ++ci) {
                sum = fmaf(__half2float(xp[ci]), __half2float(wp[ci]), sum);
            }
        }
        size_t oi = (size_t)gt * (size_t)C_out + (size_t)gn;
        tf_conv1d_epi_scalar(epi, oi, sum + bias[gn], out, skip, aux_f16, scale);
    }
#endif
}

#define TF_DEFINE_CONV1D_TILE(NAME, BM, BN, WM, WN)                                        \
extern "C" __global__ void __launch_bounds__((WM) * (WN) * 32) NAME(                       \
    const __half* __restrict__ X,                                                          \
    const __half* __restrict__ W,                                                          \
    const float* __restrict__ bias,                                                        \
    void* __restrict__ out,                                                                \
    const float* __restrict__ skip,                                                        \
    __half* __restrict__ aux_f16,                                                          \
    int T, int C_in_pad, int C_out,                                                        \
    int K_sz, int dilation, int pad,                                                       \
    int epi, float scale)                                                                  \
{                                                                                          \
    tf_conv1d_mma_f16_impl<BM, BN, WM, WN>(                                                \
        X, W, bias, out, skip, aux_f16,                                                    \
        T, C_in_pad, C_out, K_sz, dilation, pad, epi, scale);                              \
}

TF_DEFINE_CONV1D_TILE(tf_conv1d_mma_f16_128x64, 128,  64, 4, 2)
TF_DEFINE_CONV1D_TILE(tf_conv1d_mma_f16_64x128,  64, 128, 2, 4)
TF_DEFINE_CONV1D_TILE(tf_conv1d_mma_f16_64x64,   64,  64, 2, 2)
TF_DEFINE_CONV1D_TILE(tf_conv1d_mma_f16_64x32,   64,  32, 4, 1)
TF_DEFINE_CONV1D_TILE(tf_conv1d_mma_f16_32x64,   32,  64, 2, 2)
TF_DEFINE_CONV1D_TILE(tf_conv1d_mma_f16_32x32,   32,  32, 2, 2)

// =========================================================================
// 2. GENERAL FP32 STRIDED / SMALL-CHANNEL CONV1D
//    Used for noise_convs[0..1], F0_conv/N_conv, F0_proj/N_proj, etc.
// =========================================================================
extern "C" __global__ void tf_conv1d_f32(
    const float* __restrict__ X,
    const float* __restrict__ W,    // [K_sz, C_out, C_in]
    const float* __restrict__ bias, // [C_out]
    float* __restrict__ out,        // [T_out, C_out]
    int T_in, int T_out, int C_in, int C_out,
    int K_sz, int stride, int pad, int dilation)
{
    int co = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int to = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (co >= C_out || to >= T_out) return;
    float acc = bias[co];
    int t_start = to * stride - pad;
    size_t w_k_stride = (size_t)C_out * (size_t)C_in;
    for (int ki = 0; ki < K_sz; ++ki) {
        int ti = t_start + ki * dilation;
        if (ti < 0 || ti >= T_in) continue;
        const float* xp = X + (size_t)ti * C_in;
        const float* wp = W + (size_t)ki * w_k_stride + (size_t)co * C_in;
        for (int ci = 0; ci < C_in; ++ci) {
            acc = fmaf(xp[ci], wp[ci], acc);
        }
    }
    out[(size_t)to * C_out + co] = acc;
}

// =========================================================================
// 3. POLYPHASE CONVTRANSPOSE1D COL2IM + BIAS + REFLECT_LEFT_1 + ADD_SRC
//    + OPTIONAL FUSED LEAKYRELU -> FP16 (eliminates extra pass in Piper!)
// =========================================================================
extern "C" __global__ void tf_col2im_transpose1d_f32(
    const float* __restrict__ P,    // [T_in, K_sz * C_out]
    const float* __restrict__ bias, // [C_out]
    const float* __restrict__ src,  // optional [T_out_final, C_out]
    float* __restrict__ out,        // [T_out_final, C_out]
    __half* __restrict__ aux_f16,   // optional [T_out_final, C_out_pad]
    int T_in, int T_out_raw, int T_out_final,
    int C_out, int C_out_pad, int K_sz, int stride, int pad,
    int reflect_left_1, int add_src, int emit_lrelu_f16, float lrelu_slope)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int to = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (to >= T_out_final) return;
    if (c >= C_out) {
        if (emit_lrelu_f16 && c < C_out_pad) {
            aux_f16[(size_t)to * C_out_pad + c] = __float2half_rn(0.0f);
        }
        return;
    }

    int t_raw = reflect_left_1 ? ((to == 0) ? 1 : (to - 1)) : to;
    int num = t_raw + pad - (K_sz - 1);
    int i_min = (num <= 0) ? 0 : ((num + stride - 1) / stride);
    int i_max = min(T_in - 1, (t_raw + pad) / stride);
    size_t row_stride = (size_t)K_sz * (size_t)C_out;

    float acc = bias[c];
    for (int i = i_min; i <= i_max; ++i) {
        int k = t_raw + pad - i * stride;
        acc += P[(size_t)i * row_stride + (size_t)k * C_out + c];
    }
    if (add_src) {
        acc += src[(size_t)to * C_out + c];
    }
    out[(size_t)to * C_out + c] = acc;
    if (emit_lrelu_f16) {
        float lr = (acc >= 0.0f) ? acc : (acc * lrelu_slope);
        aux_f16[(size_t)to * C_out_pad + c] = __float2half_rn(lr);
    }
}

// =========================================================================
// 4. DEPTHWISE CONVTRANSPOSE1D (k=3, s=2, pad=1, output_padding=1)
// =========================================================================
extern "C" __global__ void tf_dw_conv_transpose1d_k3_s2_f32(
    const float* __restrict__ X,    // [T_in, C]
    const float* __restrict__ W,    // [C, 3]
    const float* __restrict__ bias, // [C]
    float* __restrict__ out,        // [2*T_in, C]
    int T_in, int C)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int to = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C || to >= 2 * T_in) return;
    int i = to >> 1;
    float y = bias[c];
    if ((to & 1) == 0) {
        y = fmaf(X[(size_t)i * C + c], W[c * 3 + 1], y);
    } else {
        y = fmaf(X[(size_t)i * C + c], W[c * 3 + 2], y);
        if (i + 1 < T_in) {
            y = fmaf(X[(size_t)(i + 1) * C + c], W[c * 3 + 0], y);
        }
    }
    out[(size_t)to * C + c] = y;
}

extern "C" __global__ void tf_dw_conv_transpose1d_k3_s2_to_f16(
    const float* __restrict__ X,    // [T_in, C]
    const float* __restrict__ W,    // [C, 3]
    const float* __restrict__ bias, // [C]
    __half* __restrict__ out,       // [2*T_in, C_out_pad]
    int T_in, int C, int C_out_pad)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int to = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C_out_pad || to >= 2 * T_in) return;
    if (c >= C) {
        out[(size_t)to * C_out_pad + c] = __float2half_rn(0.0f);
        return;
    }
    int i = to >> 1;
    float y = bias[c];
    if ((to & 1) == 0) {
        y = fmaf(X[(size_t)i * C + c], W[c * 3 + 1], y);
    } else {
        y = fmaf(X[(size_t)i * C + c], W[c * 3 + 2], y);
        if (i + 1 < T_in) {
            y = fmaf(X[(size_t)(i + 1) * C + c], W[c * 3 + 0], y);
        }
    }
    out[(size_t)to * C_out_pad + c] = __float2half_rn(y);
}

// =========================================================================
// 5. FAST 1-PASS SHIFTED INSTANCENORM1D + FUSED ADAIN + SNAKE1D / LEAKYRELU
// =========================================================================
// Grid: (ceil(C / 32), n_blocks, 1), Block: (32, 8, 1)
extern "C" __global__ void tf_inorm_partial_f32(
    const float* __restrict__ X,
    float* __restrict__ partial_d,  // [n_blocks, C]
    float* __restrict__ partial_d2, // [n_blocks, C]
    int T, int C, int n_blocks)
{
    int c = (int)blockIdx.x * 32 + (int)threadIdx.x;
    int b = (int)blockIdx.y;
    int ly = (int)threadIdx.y;

    int chunk = (T + n_blocks - 1) / n_blocks;
    int t_start = b * chunk;
    int t_end = min(T, t_start + chunk);

    float sd = 0.0f, sd2 = 0.0f;
    if (c < C) {
        float ref = X[c];
        for (int t = t_start + ly; t < t_end; t += 8) {
            float d = X[(size_t)t * C + c] - ref;
            sd += d;
            sd2 = fmaf(d, d, sd2);
        }
    }
    __shared__ float s_d[8][32];
    __shared__ float s_d2[8][32];
    s_d[ly][threadIdx.x] = sd;
    s_d2[ly][threadIdx.x] = sd2;
    __syncthreads();

    if (ly == 0 && c < C) {
        float td = 0.0f, td2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            td += s_d[j][threadIdx.x];
            td2 += s_d2[j][threadIdx.x];
        }
        partial_d[(size_t)b * C + c] = td;
        partial_d2[(size_t)b * C + c] = td2;
    }
}

// Vectorized float4 1-pass shifted InstanceNorm partial (for C % 32 == 0)
// Grid: (C/32, n_blocks, 1), Block: (8, 32, 1)
extern "C" __global__ void tf_inorm_partial_vec4_f32(
    const float4* __restrict__ X4,
    float4* __restrict__ pd4,
    float4* __restrict__ pd2_4,
    int T, int C, int n_blocks)
{
    int C4 = C >> 2;
    int c4 = (int)blockIdx.x * 8 + (int)threadIdx.x;
    int b  = (int)blockIdx.y;
    int ly = (int)threadIdx.y;

    int chunk = (T + n_blocks - 1) / n_blocks;
    int t_start = b * chunk;
    int t_end = min(T, t_start + chunk);

    float4 sd = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sd2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (c4 < C4) {
        float4 ref = X4[c4];
        for (int t = t_start + ly; t < t_end; t += 32) {
            float4 x = X4[(size_t)t * C4 + c4];
            float dx = x.x - ref.x;
            float dy = x.y - ref.y;
            float dz = x.z - ref.z;
            float dw = x.w - ref.w;
            sd.x += dx; sd.y += dy; sd.z += dz; sd.w += dw;
            sd2.x = fmaf(dx, dx, sd2.x);
            sd2.y = fmaf(dy, dy, sd2.y);
            sd2.z = fmaf(dz, dz, sd2.z);
            sd2.w = fmaf(dw, dw, sd2.w);
        }
    }
    __shared__ float4 s_d[32][8];
    __shared__ float4 s_d2[32][8];
    s_d[ly][threadIdx.x] = sd;
    s_d2[ly][threadIdx.x] = sd2;
    __syncthreads();

    if (ly == 0 && c4 < C4) {
        float4 td = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 td2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < 32; ++j) {
            float4 a = s_d[j][threadIdx.x];
            float4 a2 = s_d2[j][threadIdx.x];
            td.x += a.x; td.y += a.y; td.z += a.z; td.w += a.w;
            td2.x += a2.x; td2.y += a2.y; td2.z += a2.z; td2.w += a2.w;
        }
        pd4[(size_t)b * C4 + c4] = td;
        pd2_4[(size_t)b * C4 + c4] = td2;
    }
}

extern "C" __global__ void tf_inorm_finalize_adain_f32(
    const float* __restrict__ X,
    const float* __restrict__ partial_d,
    const float* __restrict__ partial_d2,
    const float* __restrict__ gamma_p1,
    const float* __restrict__ beta,
    float* __restrict__ eff_scale,
    float* __restrict__ eff_bias,
    int T, int C, int n_blocks, float eps)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    float td = 0.0f, td2 = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        td += partial_d[(size_t)b * C + c];
        td2 += partial_d2[(size_t)b * C + c];
    }
    float invT = 1.0f / (float)T;
    float mean_d = td * invT;
    float mean = X[c] + mean_d;
    float var = fmaxf(td2 * invT - mean_d * mean_d, 0.0f);
    float sc = gamma_p1[c] * rsqrtf(var + eps);
    eff_scale[c] = sc;
    eff_bias[c] = beta[c] - mean * sc;
}

extern "C" __global__ void tf_adain_snake_vec4_f32_to_f16(
    const float4* __restrict__ X4,
    const float4* __restrict__ eff_scale4,
    const float4* __restrict__ eff_bias4,
    const float4* __restrict__ alpha4,
    __half* __restrict__ out,
    int T, int C)
{
    int C4 = C >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= C4 || t >= T) return;
    float4 x = X4[(size_t)t * C4 + c4];
    float4 sc = eff_scale4[c4];
    float4 bi = eff_bias4[c4];
    float4 a = alpha4[c4];
    float y0 = fmaf(x.x, sc.x, bi.x); float ay0 = a.x * y0; float s0 = (fabsf(ay0) < 50.0f) ? __sinf(ay0) : sinf(ay0); y0 += (s0 * s0) / a.x;
    float y1 = fmaf(x.y, sc.y, bi.y); float ay1 = a.y * y1; float s1 = (fabsf(ay1) < 50.0f) ? __sinf(ay1) : sinf(ay1); y1 += (s1 * s1) / a.y;
    float y2 = fmaf(x.z, sc.z, bi.z); float ay2 = a.z * y2; float s2 = (fabsf(ay2) < 50.0f) ? __sinf(ay2) : sinf(ay2); y2 += (s2 * s2) / a.z;
    float y3 = fmaf(x.w, sc.w, bi.w); float ay3 = a.w * y3; float s3 = (fabsf(ay3) < 50.0f) ? __sinf(ay3) : sinf(ay3); y3 += (s3 * s3) / a.w;
    tf_store_float4_as_half4(out + ((size_t)t * C4 + c4) * 4, make_float4(y0, y1, y2, y3));
}

extern "C" __global__ void tf_adain_lrelu_f32_to_f16(
    const float* __restrict__ X,
    const float* __restrict__ eff_scale,
    const float* __restrict__ eff_bias,
    __half* __restrict__ out,
    int T, int C, int C_pad, float slope)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C_pad || t >= T) return;
    if (c >= C) {
        out[(size_t)t * C_pad + c] = __float2half_rn(0.0f);
        return;
    }
    float y = fmaf(X[(size_t)t * C + c], eff_scale[c], eff_bias[c]);
    y = (y >= 0.0f) ? y : (y * slope);
    out[(size_t)t * C_pad + c] = __float2half_rn(y);
}

extern "C" __global__ void tf_adain_lrelu_f32(
    const float* __restrict__ X,
    const float* __restrict__ eff_scale,
    const float* __restrict__ eff_bias,
    float* __restrict__ out,
    int T, int C, float slope)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C || t >= T) return;
    float y = fmaf(X[(size_t)t * C + c], eff_scale[c], eff_bias[c]);
    out[(size_t)t * C + c] = (y >= 0.0f) ? y : (y * slope);
}

extern "C" __global__ void tf_lrelu_f32_to_f16(
    const float* __restrict__ X,
    __half* __restrict__ out,
    int T, int C, int C_pad, float slope)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= C_pad || t >= T) return;
    if (c >= C) {
        out[(size_t)t * C_pad + c] = __float2half_rn(0.0f);
        return;
    }
    float y = X[(size_t)t * C + c];
    out[(size_t)t * C_pad + c] = __float2half_rn((y >= 0.0f) ? y : (y * slope));
}

extern "C" __global__ void tf_scale_lrelu_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst_f16,
    int N, float inv_k, float slope)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N) return;
    float v = src[i] * inv_k;
    dst_f16[i] = __float2half_rn((v >= 0.0f) ? v : (v * slope));
}

extern "C" __global__ void tf_cast_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int N)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < N) dst[i] = __float2half_rn(src[i]);
}

// =========================================================================
// 6. FUSED BIDIRECTIONAL LSTM (H=256 per direction, both dirs in parallel!)
//    v1: tf_bilstm_h256_f32     — 256t coalesced float4 unrolled 4x, W_hh [2,256,1024] FP32 (IEEE exact!)
//    v2: tf_bilstm_h256_w16_f32 — 1024t (32 warps), W_hh_f16 [2,1024,256] FP16 (ultra-fast, FP32 states/gates!)
// =========================================================================
extern "C" __global__ void __launch_bounds__(256) tf_bilstm_h256_f32(
    const float4* __restrict__ gates_x4, // [T, 512] float4
    const float4* __restrict__ W_hh4,    // [2, 256, 256] float4
    float* __restrict__ out,             // [T, 512]
    int T)
{
    int dir = (int)blockIdx.x; // 0 = forward, 1 = reverse
    int tid = (int)threadIdx.x;
    __shared__ float s_h[256];
    __shared__ __align__(16) float s_gates[1024];
    s_h[tid] = 0.0f;
    float c_val = 0.0f;
    __syncthreads();

    const float4* whh = W_hh4 + (size_t)dir * 256 * 256;
    int gx_off4 = dir * 256;
    int out_off = dir * 256;

    for (int step = 0; step < T; ++step) {
        int t = (dir == 0) ? step : (T - 1 - step);
        float4 acc = gates_x4[(size_t)t * 512 + gx_off4 + tid];
        if (step > 0) {
            for (int k = 0; k < 256; k += 4) {
                float h0 = s_h[k], h1 = s_h[k + 1], h2 = s_h[k + 2], h3 = s_h[k + 3];
                float4 w0 = whh[(k + 0) * 256 + tid];
                float4 w1 = whh[(k + 1) * 256 + tid];
                float4 w2 = whh[(k + 2) * 256 + tid];
                float4 w3 = whh[(k + 3) * 256 + tid];
                acc.x = fmaf(h0, w0.x, fmaf(h1, w1.x, fmaf(h2, w2.x, fmaf(h3, w3.x, acc.x))));
                acc.y = fmaf(h0, w0.y, fmaf(h1, w1.y, fmaf(h2, w2.y, fmaf(h3, w3.y, acc.y))));
                acc.z = fmaf(h0, w0.z, fmaf(h1, w1.z, fmaf(h2, w2.z, fmaf(h3, w3.z, acc.z))));
                acc.w = fmaf(h0, w0.w, fmaf(h1, w1.w, fmaf(h2, w2.w, fmaf(h3, w3.w, acc.w))));
            }
        }
        reinterpret_cast<float4*>(s_gates)[tid] = acc;
        __syncthreads();

        float gi = tf_sigmoidf(s_gates[tid]);
        float gf = tf_sigmoidf(s_gates[tid + 256]);
        float gg = tf_tanhf(s_gates[tid + 512]);
        float go = tf_sigmoidf(s_gates[tid + 768]);
        c_val = fmaf(gf, c_val, gi * gg);
        float hn = go * tf_tanhf(c_val);
        s_h[tid] = hn;
        out[(size_t)t * 512 + out_off + tid] = hn;
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(1024) tf_bilstm_h256_w16_f32(
    const float* __restrict__ gates_x, // [T, 2048]
    const __half* __restrict__ W_hh,   // [2, 1024, 256] fp16
    float* __restrict__ out,           // [T, 512]
    int T)
{
    int dir = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ float4 s_h4[64];
    __shared__ float s_gates[1024];
    if (tid < 64) s_h4[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float c_val = 0.0f;
    __syncthreads();

    const __half* whh = W_hh + (size_t)dir * 1024 * 256;
    int gx_off = dir * 1024;
    int out_off = dir * 256;

    for (int step = 0; step < T; ++step) {
        int t = (dir == 0) ? step : (T - 1 - step);
        const float* gx = gates_x + (size_t)t * 2048 + gx_off;
        if (step == 0) {
            s_gates[tid] = gx[tid];
        } else {
            float4 hv0 = s_h4[lane];
            float4 hv1 = s_h4[lane + 32];
            int r0 = wid * 32;
            for (int ri = 0; ri < 32; ++ri) {
                int r = r0 + ri;
                const __half* wr = whh + (size_t)r * 256;
                float4 w0 = tf_load_half4_as_float4(wr + lane * 4);
                float4 w1 = tf_load_half4_as_float4(wr + (lane + 32) * 4);
                float d = tf_dot4(hv0, w0) + tf_dot4(hv1, w1);
                float tot = tf_warp_sum(d);
                if (lane == 0) s_gates[r] = gx[r] + tot;
            }
        }
        __syncthreads();

        if (tid < 256) {
            float gi = tf_sigmoidf(s_gates[tid]);
            float gf = tf_sigmoidf(s_gates[tid + 256]);
            float gg = tf_tanhf(s_gates[tid + 512]);
            float go = tf_sigmoidf(s_gates[tid + 768]);
            c_val = fmaf(gf, c_val, gi * gg);
            float hn = go * tf_tanhf(c_val);
            reinterpret_cast<float*>(s_h4)[tid] = hn;
            out[(size_t)t * 512 + out_off + tid] = hn;
        }
        __syncthreads();
    }
}

// v3: SMEM-PINNED 32-SM EXACT IEEE FP32 BiLSTM (16 blocks fwd + 16 blocks rev = 32 SMs!)
// Each block pins its 64-gate x 256-hidden FP32 weight slice (64 KB) in Shared Memory ONCE
// for the entire sequence T -> ZERO DRAM/L2 weight reads per timestep!
// Requires sm_count >= 32 and dynamic SMEM = 65536 B (L4/3090/A100/H100).
// Grid: (16, 2, 1), Block: (256, 1, 1), Dynamic SMEM: 65536 B.
__device__ __forceinline__ int tf_ld_acquire_s32(const int* ptr) {
    int val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.acquire.gpu.s32 %0, [%1];\n" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = __ldcg(ptr);
#endif
    return val;
}

extern "C" __global__ void __launch_bounds__(256, 1) tf_bilstm_h256_smem16_f32(
    const float* __restrict__ gates_x, // [T, 2048]
    const float* __restrict__ W_hh,    // [2, 256, 1024] fp32
    float* __restrict__ out,           // [T, 512]
    float* __restrict__ tmp_gates,     // [2, 1024] scratch
    float* __restrict__ tmp_h,         // [2, 256] scratch
    int* __restrict__ sync_bar,        // [4] zeroed before launch (2 per dir)
    int T)
{
    int blk = (int)blockIdx.x; // 0..15 (owns 64 consecutive gates: blk*64 .. blk*64+63)
    int dir = (int)blockIdx.y; // 0 = forward, 1 = reverse
    int tid = (int)threadIdx.x; // 0..255

    extern __shared__ __align__(16) float s_W[]; // [256][64] = 65536 B
    __shared__ float s_h[256];
    __shared__ float s_part[4][64];

    const int g0 = blk * 64;
    const float* whh_dir = W_hh + (size_t)dir * 256 * 1024 + g0;

    // Load 256 x 64 FP32 weights ONCE into SMEM (100% coalesced float4 loads!)
    // 256 threads, each loads 16 float4s = 64 floats across rows k
    for (int idx = tid; idx < 256 * 16; idx += 256) {
        int k = idx >> 4;
        int c4 = idx & 15;
        reinterpret_cast<float4*>(s_W + k * 64)[c4] =
            *reinterpret_cast<const float4*>(whh_dir + (size_t)k * 1024 + c4 * 4);
    }
    __syncthreads();

    const int col = tid & 63;       // 0..63 (gate within block's 64 gates)
    const int k_chunk = tid >> 6;   // 0..3
    const int k_start = k_chunk * 64;

    const int gx_off = dir * 1024;
    const int out_off = dir * 256;
    float* dir_gates = tmp_gates + dir * 1024;
    float* dir_h = tmp_h + dir * 256;
    int* bar_a = sync_bar + dir * 2;
    int* bar_b = sync_bar + dir * 2 + 1;

    float c_val = 0.0f;

    for (int step = 0; step < T; ++step) {
        int t = (dir == 0) ? step : (T - 1 - step);
        if (step == 0) {
            if (tid < 64) {
                dir_gates[g0 + tid] = gates_x[(size_t)t * 2048 + gx_off + g0 + tid];
            }
        } else {
            s_h[tid] = __ldcg(&dir_h[tid]);
            __syncthreads();

            float acc = 0.0f;
            #pragma unroll 4
            for (int k = k_start; k < k_start + 64; ++k) {
                acc = fmaf(s_h[k], s_W[k * 64 + col], acc);
            }
            s_part[k_chunk][col] = acc;
            __syncthreads();

            if (tid < 64) {
                float sum = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
                dir_gates[g0 + tid] = gates_x[(size_t)t * 2048 + gx_off + g0 + tid] + sum;
            }
        }

        // Barrier A: all 16 blocks finish writing their 64 gates into L2
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(bar_a, 1);
            int target = (step + 1) * 16;
            while (tf_ld_acquire_s32(bar_a) < target) {}
        }
        __syncthreads();

        // Blocks 0..3 update the 256 LSTM neurons (64 neurons per block)
        if (blk < 4) {
            if (tid < 64) {
                int n = g0 + tid;
                float gi = tf_sigmoidf(__ldcg(&dir_gates[n]));
                float gf = tf_sigmoidf(__ldcg(&dir_gates[n + 256]));
                float gg = tf_tanhf(__ldcg(&dir_gates[n + 512]));
                float go = tf_sigmoidf(__ldcg(&dir_gates[n + 768]));
                c_val = fmaf(gf, c_val, gi * gg);
                float hn = go * tf_tanhf(c_val);
                dir_h[n] = hn;
                out[(size_t)t * 512 + out_off + n] = hn;
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(bar_b, 1);
            }
        }

        // Barrier B: all 16 blocks wait for the 4 neuron-updating blocks to publish dir_h
        if (tid == 0) {
            int target_b = (step + 1) * 4;
            while (tf_ld_acquire_s32(bar_b) < target_b) {}
        }
        __syncthreads();
    }
}

#endif // TF_CUDA_CONV1D_CUH
