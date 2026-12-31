// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Wav2Vec2 / HuBERT / WavLM Kernel Suite (tf_wav2vec2_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN!).
//
// Supports arbitrary hidden_size, num_heads, num_layers, intermediate_size:
//   - Wav2Vec2 Base & Large (XLSR-53), HuBERT Base & Large, WavLM Base & Large
//   - Both feat_extract_norm="group" (fused zero-DRAM Conv0+GroupNorm+GELU) and "layer" (fused Conv0+LayerNorm+GELU)
//   - Both Post-LN (do_stable_layer_norm=False) and Pre-LN (do_stable_layer_norm=True)
//   - Variable-length batch attention_mask (valid_len[B] zeroing before pos_conv + FA2 key masking)
//   - Fused WavLM gated relative position bias inside FlashAttention-2 (ZERO [B*H, T, T] DRAM!)

#include "tf_cuda_common.cuh"

__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ uint2 float4_to_half4_u2(float4 v) { return tf_pack_float4_u2(v); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }

#if TF_HAS_MMA_SM75
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    tf_ldmatrix_x2_trans(b0, b1, smem_ptr);
}
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
#endif

// Parameter structs (must match host C++ byte-for-byte)
struct Conv0Params        { int B, L_in, T_out, C_out, K, stride, has_bias; };
struct Conv0GNStatsParams { int B, L_in, T_out, C_out, K, stride, splits; };
struct Conv0GNApplyParams { int B, L_in, T_out, C_out, K, stride, splits; float eps; int rows; }; // rows: per batch item in y
struct Conv0LNParams      { int B, L_in, T_out, C_out, K, stride, has_bias; float eps; int rows; };
struct GroupNormParams    { int B, T, C; float eps; };
struct LayerNormParams    { int M, C; float eps; int has_bias; int do_gelu; int T, rows; }; // T > 0: x has `rows` rows per T outputs
struct Im2Col1DParams     { int B, T_in, T_out, C_in, K, stride; };
struct ProjBiasParams     { int B, T, D, parts; };  // parts > 0: the product is in `sums` [parts, B * T, D]
struct PosIm2ColParams    { int B, T, D, C_g, K, pad, g; };
struct PosConvMmaParams   { int B, T, D, G, splits; };
struct PosMergeParams     { int M, D; float eps; int is_pre_ln; int pos_splits; };
struct RelBias1DParams    { int T, H, num_buckets, max_distance; };
struct WavLMGateParams    { int B, T, H, Dh; };
struct W2VAttnParams      { int B, T, H, Dh; float scale; };
struct W2VResLnParams     { int M, D; float eps; int do_ln; int parts; }; // parts > 0: delta holds FP32 sums [parts, M, D]
struct BiasActParams      { int M, N; };
struct SliceBiasParams    { int M, N, N_pad, has_bias, parts; };  // src [parts, M, N_pad]

// =========================================================================
// 1. Conv Feature Extractor Kernels (Fused Zero-DRAM Conv0 + Fallback)
// =========================================================================

// GELU through the same erf approximation as tf_geluf, without its division and its branch, which keep the compiler from
// interleaving neighbouring values. The hardware reciprocal is exact to one unit in the last place, and for large |x| the
// exponential reaches zero by itself.
__device__ __forceinline__ float w2v_geluf(float x) {
    const float u = x * 0.7071067811865475244f, a = fabsf(u);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(a, 0.3275911f, 1.0f)));
    const float p = r * fmaf(r, fmaf(r, fmaf(r, fmaf(r, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    // 1 + erf(u) is 2 - q for u >= 0 and q below, with q = p * exp(-u * u).
    const float q = p * tf_ex2_ftz(-1.4426950408889634f * a * a);
    return 0.5f * x * (x < 0.0f ? q : 2.0f - q);
}

// Mean and variance of every channel of a convolution with width 10 and stride 5 over one input channel, without the
// convolution. A channel is y[t] = sum_k w[k] x[5 t + k], so
//     sum_t y[t]   = sum_k w[k] s[k]             with s[k]    = sum_t x[5 t + k]
//     sum_t y[t]^2 = sum_k,l w[k] w[l] r[k][l]   with r[k][l] = sum_t x[5 t + k] x[5 t + l],
// and the 65 sums s and r are the same for all 512 channels. Filters of speech cancel most of r, so the sums need more
// than FP32: they are pairs of FP32 values, because FP64 runs at 1/64 of the rate.
#define W2V_MOMENTS 65
#define W2V_MOMENT_STEPS 128
struct Conv0MomentsParams { int B, L_in, T_out, C_out, parts; float eps; };

// (hi, lo) += v, exact in hi
__device__ __forceinline__ void w2v_add_pair(float& hi, float& lo, float v) {
    const float sum = hi + v, part = sum - hi;
    lo += (hi - (sum - part)) + (v - part);
    hi = sum;
}

// moments [B, parts, 65]: s, then the lower half of r row by row.
// Grid: (parts, B, 1), Block: (96, 1, 1)
extern "C" __global__ void w2v_conv0_moments(const float* __restrict__ wav, float2* __restrict__ moments, Conv0MomentsParams p) {
    const int tid = (int)threadIdx.x, begin = (int)blockIdx.x * W2V_MOMENT_STEPS;
    const int steps = min(W2V_MOMENT_STEPS, p.T_out - begin);
    const float* from = wav + (size_t)blockIdx.y * p.L_in + (size_t)begin * 5;
    __shared__ float x[W2V_MOMENT_STEPS * 5 + 5];
    for (int i = tid; i < steps * 5 + 5; i += 96) x[i] = from[i];
    __syncthreads();
    if (tid >= W2V_MOMENTS) return;
    int k = tid, l = -1;
    if (tid >= 10) {
        l = tid - 10;
        for (k = 0; l > k; ++k) l -= k + 1;
    }
    float hi = 0.0f, lo = 0.0f;
    for (int t = 0; t < steps; ++t) {
        const float a = x[t * 5 + k];
        if (l < 0) {
            w2v_add_pair(hi, lo, a);
        } else {
            const float b = x[t * 5 + l], v = a * b;
            lo += fmaf(a, b, -v);
            w2v_add_pair(hi, lo, v);
        }
    }
    moments[((size_t)blockIdx.y * p.parts + blockIdx.x) * W2V_MOMENTS + tid] = make_float2(hi, lo);
}

// scale [B, C_out]: the factor and the shift that GroupNorm with one channel per group applies to a channel. After them,
// [B]: the power of two that brings the input of an item into the range of FP16, and its inverse.
// Grid: ((C_out + 63) / 64, B, 1), Block: (224, 1, 1)
extern "C" __global__ void w2v_conv0_gn_scale(const float2* __restrict__ moments, const float* __restrict__ weight,
                                              const float* __restrict__ gn_w, const float* __restrict__ gn_b,
                                              float2* __restrict__ scale, Conv0MomentsParams p) {
    const int tid = (int)threadIdx.x, c = (int)blockIdx.x * 64 + tid;
    const float2* from = moments + (size_t)blockIdx.y * p.parts * W2V_MOMENTS;
    __shared__ float2 third[3 * W2V_MOMENTS];
    __shared__ double sum[W2V_MOMENTS];
    if (tid < 3 * W2V_MOMENTS) {
        const int m = tid % W2V_MOMENTS, q = tid / W2V_MOMENTS;
        float hi = 0.0f, lo = 0.0f;
        for (int i = p.parts * q / 3; i < p.parts * (q + 1) / 3; ++i) {
            const float2 v = from[(size_t)i * W2V_MOMENTS + m];
            lo += v.y;
            w2v_add_pair(hi, lo, v.x);
        }
        third[tid] = make_float2(hi, lo);
    }
    __syncthreads();
    if (tid < W2V_MOMENTS) {
        double all = 0.0;
        for (int q = 0; q < 3; ++q) all += (double)third[q * W2V_MOMENTS + tid].x + (double)third[q * W2V_MOMENTS + tid].y;
        sum[tid] = all / p.T_out;
    }
    __syncthreads();
    if (tid >= 64 || c >= p.C_out) return;
    double w[10], mean = 0.0, power = 0.0;
    #pragma unroll
    for (int k = 0; k < 10; ++k) w[k] = weight[c * 10 + k];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        mean = fma(w[k], sum[k], mean);
        double row = 0.0;  // r is symmetric: twice the values left of the diagonal
        #pragma unroll
        for (int l = 0; l < k; ++l) row = fma(w[l], sum[10 + k * (k + 1) / 2 + l], row);
        power = fma(w[k], fma(w[k], sum[10 + k * (k + 1) / 2 + k], row + row), power);
    }
    if (c == 0) {
        double energy = 0.0;  // of all samples, so its root is at least the largest one
        for (int k = 0; k < 10; ++k) energy += sum[10 + k * (k + 1) / 2 + k];
        const float most = sqrtf((float)(energy * p.T_out));
        const int e = most > 0.0f && isfinite(most) ? max(-100, min(100, 14 - (ilogbf(most) + 1))) : 0;
        scale[(size_t)p.B * p.C_out + blockIdx.y] = make_float2(ldexpf(1.0f, e), ldexpf(1.0f, -e));
    }
    const float variance = fmaxf((float)fma(-mean, mean, power), 0.0f), factor = rsqrtf(variance + p.eps) * gn_w[c];
    scale[(size_t)blockIdx.y * p.C_out + c] = make_float2(factor, gn_b[c] - (float)mean * factor);
}

#if TF_HAS_MMA_SM80
__device__ __forceinline__ uint32_t w2v_two_halves(__half a, __half b) {
    return (uint32_t)__half_as_ushort(a) | (uint32_t)__half_as_ushort(b) << 16;
}

// Conv 0 of width 10 and stride 5 with its norm and GELU, on tensor cores. They multiply FP16 values, so a sample and a
// weight are the sum of two of them each, x = xh + xl and w = wh + wl, and the 32 steps of a product are
//     xh wh (10 steps), xl wh (10), xh wl (10), two zeros.
// What is left out, xl wl, is 2^-22 of the product, as much as FP32 rounds away.
// Grid: ((C_out + 127) / 128, (T_out + 319) / 320, B), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 3) void w2v_conv0_apply_mma(
    const float* __restrict__ wav, const float* __restrict__ weight, const float2* __restrict__ scale, __half* __restrict__ y, Conv0GNApplyParams p)
{
    constexpr int BM = 64, BN = 128, WN = 8, SAMPLES = BM * 5 + 5;
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, t2 = (lane & 3) * 2;
    const int c0 = (int)blockIdx.x * BN, b = (int)blockIdx.z, wm = (wid >> 1) * 32, wn = (wid & 1) * 64;
    const int begin = (int)blockIdx.y * 320, end = min(begin + 320, p.T_out);
    const float* from = wav + (size_t)b * p.L_in;
    __half* to = y + (size_t)b * p.rows * p.C_out + c0;
    __shared__ __align__(16) float sW[BN * 10];
    __shared__ __align__(16) __half sX[2][SAMPLES + 3];
    __shared__ __align__(16) __half sY[BM * BN];

    for (int i = tid; i < BN * 10; i += 128) sW[i] = c0 + i / 10 < p.C_out ? weight[(size_t)c0 * 10 + i] : 0.0f;
    const float2 range = scale[(size_t)p.B * p.C_out + b];
    __syncthreads();
    // The weights and the scales stay in registers: columns wn + j * 8 + g for the product, wn + j * 8 + t2 for the result.
    const auto weights = [&](int column, int k) {
        if (k >= 30) return __float2half(0.0f);
        const float w = sW[column * 10 + k % 10];
        const __half high = __float2half(w);
        return k < 20 ? high : __float2half(w - __half2float(high));
    };
    uint32_t wb[WN][2][2];
    float2 own[WN][2];
    #pragma unroll
    for (int j = 0; j < WN; ++j) {
        const int column = wn + j * 8 + g;
        #pragma unroll
        for (int k = 0; k < 2; ++k)
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int at = k * 16 + i * 8 + t2;
                wb[j][k][i] = w2v_two_halves(weights(column, at), weights(column, at + 1));
            }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = c0 + wn + j * 8 + t2 + i;
            const float2 v = c < p.C_out ? scale[(size_t)b * p.C_out + c] : make_float2(0.0f, 0.0f);
            own[j][i] = make_float2(v.x * range.y, v.y);
        }
    }
    for (int first = begin; first < end; first += BM) {
        const int rows = min(BM, end - first);
        for (int i = tid; i < SAMPLES; i += 128) {
            const float v = i < rows * 5 + 5 ? from[(size_t)first * 5 + i] * range.x : 0.0f;
            const __half high = __float2half(v);
            sX[0][i] = high;
            sX[1][i] = __float2half(v - __half2float(high));
        }
        __syncthreads();
        const auto samples = [&](int row, int k) {
            return k >= 30 ? __float2half(0.0f) : sX[k >= 10 && k < 20][row * 5 + k % 10];
        };
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t a[2][4];
            #pragma unroll
            for (int k = 0; k < 2; ++k)
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = wm + i * 16 + g + (q & 1) * 8, at = k * 16 + (q >> 1) * 8 + t2;
                    a[k][q] = w2v_two_halves(samples(row, at), samples(row, at + 1));
                }
            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                float v[4] = {};
                #pragma unroll
                for (int k = 0; k < 2; ++k)
                    mma_m16n8k16_f32_f16(v[0], v[1], v[2], v[3], a[k][0], a[k][1], a[k][2], a[k][3], wb[j][k][0], wb[j][k][1], v[0], v[1], v[2], v[3]);
                #pragma unroll
                for (int q = 0; q < 2; ++q)
                    *reinterpret_cast<__half2*>(sY + (wm + i * 16 + g + q * 8) * BN + wn + j * 8 + t2) =
                        __floats2half2_rn(w2v_geluf(fmaf(v[q * 2], own[j][0].x, own[j][0].y)), w2v_geluf(fmaf(v[q * 2 + 1], own[j][1].x, own[j][1].y)));
            }
        }
        __syncthreads();
        for (int e = tid; e < rows * BN / 8; e += 128) {
            const int row = e / (BN / 8), c = e % (BN / 8) * 8;
            if (c0 + c < p.C_out) *reinterpret_cast<uint4*>(to + (size_t)(first + row) * p.C_out + c) = reinterpret_cast<const uint4*>(sY)[e];
        }
    }
}
#endif

// Fused Conv0 + GroupNorm Pass 1 (K <= 16): computes per-(b, split, c) anchor-shifted (sum, sq)
// Eliminates [B, T0, 512] FP32 DRAM buffer (~1 GB at B=32, 5s!) and keeps w[c, 0..K-1] in registers.
// Grid: ((C_out + 31) / 32, splits, B), Block: (32, 8, 1)
extern "C" __global__ void w2v_conv0_gn_stats_f32(
    const float* __restrict__ wav,
    const float* __restrict__ weight, // [C_out, K]
    float2* __restrict__ stats,       // [B, splits, C_out]
    Conv0GNStatsParams p)
{
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = ty * 32 + tx;
    int c = (int)blockIdx.x * 32 + tx;
    int sp = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (b >= p.B || sp >= p.splits) return;

    const float* wav_b = wav + (size_t)b * p.L_in;
    __shared__ float s_x0[16];
    if (tid < p.K) s_x0[tid] = wav_b[tid];
    __syncthreads();

    int t_begin = (int)(((int64_t)sp * p.T_out) / p.splits);
    int t_end   = (int)(((int64_t)(sp + 1) * p.T_out) / p.splits);

    float sum = 0.0f, sq = 0.0f;
    {
        float w_reg[16];
        if (c < p.C_out) {
            const float* wp = weight + (size_t)c * p.K;
            #pragma unroll
            for (int k = 0; k < 16; ++k) w_reg[k] = (k < p.K) ? wp[k] : 0.0f;
        }
        float dot0 = 0.0f;
        if (c < p.C_out) {
            for (int k = 0; k < p.K; ++k) dot0 = fmaf(s_x0[k], w_reg[k], dot0);
        }
        __shared__ float s_x[8][16];
        for (int t_base = t_begin; t_base < t_end; t_base += 8) {
            int t = t_base + ty;
            if (t < t_end && tx < p.K) s_x[ty][tx] = wav_b[(size_t)t * p.stride + tx];
            __syncthreads();
            if (t < t_end && c < p.C_out) {
                float acc = 0.0f;
                for (int k = 0; k < p.K; ++k) acc = fmaf(s_x[ty][k], w_reg[k], acc);
                float d = acc - dot0;
                sum += d;
                sq = fmaf(d, d, sq);
            }
            __syncthreads();
        }
    }

    __shared__ float s_sum[8][32];
    __shared__ float s_sq[8][32];
    s_sum[ty][tx] = sum;
    s_sq[ty][tx] = sq;
    __syncthreads();
    if (ty == 0 && c < p.C_out) {
        float ts = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { ts += s_sum[j][tx]; tq += s_sq[j][tx]; }
        stats[((size_t)b * p.splits + sp) * p.C_out + c] = make_float2(ts, tq);
    }
}

// Fused Conv0 + GroupNorm + GELU Pass 2 (K <= 16): reads L2-hot wav + tiny partial stats, writes FP16 directly
// Grid: ((C_out + 31) / 32, splits, B), Block: (32, 8, 1)
extern "C" __global__ void w2v_conv0_gn_apply_f32_to_f16(
    const float* __restrict__ wav,
    const float* __restrict__ weight, // [C_out, K]
    const float2* __restrict__ stats, // [B, splits, C_out]
    const float* __restrict__ gn_w,   // [C_out]
    const float* __restrict__ gn_b,   // [C_out]
    __half* __restrict__ y,           // [B, T_out, C_out]
    Conv0GNApplyParams p)
{
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int tid = ty * 32 + tx;
    int c = (int)blockIdx.x * 32 + tx;
    int sp = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (b >= p.B || sp >= p.splits) return;

    const float* wav_b = wav + (size_t)b * p.L_in;
    __shared__ float s_x0[16];
    __shared__ float s_sc[32];
    __shared__ float s_sh[32];
    if (tid < p.K) s_x0[tid] = wav_b[tid];
    __syncthreads();

    int t_begin = (int)(((int64_t)sp * p.T_out) / p.splits);
    int t_end   = (int)(((int64_t)(sp + 1) * p.T_out) / p.splits);
    __half* yb = y + (size_t)b * p.rows * p.C_out + c;

    if (p.K == 10 && p.stride == 5) {
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
        float w5 = 0.0f, w6 = 0.0f, w7 = 0.0f, w8 = 0.0f, w9 = 0.0f;
        if (c < p.C_out) {
            const float* wp = weight + (size_t)c * 10;
            w0 = wp[0]; w1 = wp[1]; w2 = wp[2]; w3 = wp[3]; w4 = wp[4];
            w5 = wp[5]; w6 = wp[6]; w7 = wp[7]; w8 = wp[8]; w9 = wp[9];
        }
        // For this shape `stats` holds the scale and shift of each channel, see w2v_conv0_gn_scale.
        const float2 own = c < p.C_out ? stats[(size_t)b * p.C_out + c] : make_float2(0.0f, 0.0f);
        const float sc = own.x, sh = own.y;

        __shared__ float s_wav[336];
        for (int t_base = t_begin; t_base < t_end; t_base += 64) {
            int n_t = min(64, t_end - t_base);
            int n_s = (n_t - 1) * 5 + 10;
            size_t in_base = (size_t)t_base * 5;
            for (int i = tid; i < n_s; i += 256) s_wav[i] = wav_b[in_base + i];
            __syncthreads();
            if (c < p.C_out) {
                for (int u = ty; u < n_t; u += 8) {
                    const float* x = s_wav + u * 5;
                    float acc = fmaf(x[0], w0, fmaf(x[1], w1, fmaf(x[2], w2,
                                fmaf(x[3], w3, fmaf(x[4], w4, fmaf(x[5], w5,
                                fmaf(x[6], w6, fmaf(x[7], w7, fmaf(x[8], w8, x[9] * w9)))))))));
                    float v = fmaf(acc, sc, sh);
                    yb[(size_t)(t_base + u) * p.C_out] = __float2half(tf_geluf(v));
                }
            }
            __syncthreads();
        }
        return;
    }

    float w_reg[16];
    if (c < p.C_out) {
        const float* wp = weight + (size_t)c * p.K;
        #pragma unroll
        for (int k = 0; k < 16; ++k) w_reg[k] = (k < p.K) ? wp[k] : 0.0f;
    }
    if (ty == 0 && c < p.C_out) {
        float dot0 = 0.0f;
        for (int k = 0; k < p.K; ++k) dot0 = fmaf(s_x0[k], w_reg[k], dot0);
        float ts = 0.0f, tq = 0.0f;
        const float2* sb = stats + (size_t)b * p.splits * p.C_out + c;
        for (int s = 0; s < p.splits; ++s) {
            float2 st = sb[(size_t)s * p.C_out];
            ts += st.x;
            tq += st.y;
        }
        float inv_T = 1.0f / (float)p.T_out;
        float dm = ts * inv_T;
        float var = fmaxf(tq * inv_T - dm * dm, 0.0f);
        float sc = rsqrtf(var + p.eps) * gn_w[c];
        s_sc[tx] = sc;
        s_sh[tx] = gn_b[c] - (dot0 + dm) * sc;
    }
    __syncthreads();
    float sc = (c < p.C_out) ? s_sc[tx] : 0.0f;
    float sh = (c < p.C_out) ? s_sh[tx] : 0.0f;

    __shared__ float s_x[8][16];
    for (int t_base = t_begin; t_base < t_end; t_base += 8) {
        int t = t_base + ty;
        if (t < t_end && tx < p.K) s_x[ty][tx] = wav_b[(size_t)t * p.stride + tx];
        __syncthreads();
        if (t < t_end && c < p.C_out) {
            float acc = 0.0f;
            for (int k = 0; k < p.K; ++k) acc = fmaf(s_x[ty][k], w_reg[k], acc);
            float v = fmaf(acc, sc, sh);
            yb[(size_t)t * p.C_out] = __float2half(tf_geluf(v));
        }
        __syncthreads();
    }
}

// Fused Conv0 + LayerNorm + GELU (K <= 16, feat_extract_norm="layer"): single launch, ZERO d_conv_f32!
// Grid: (B * T_out, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void w2v_conv0_ln_gelu_f32_to_f16(
    const float* __restrict__ wav,
    const float* __restrict__ weight, // [C_out, K]
    const float* __restrict__ bias,   // [C_out] or null
    const float* __restrict__ ln_w,   // [C_out]
    const float* __restrict__ ln_b,   // [C_out]
    __half* __restrict__ y,           // [B * T_out, C_out]
    Conv0LNParams p)
{
    int bt = (int)blockIdx.x;
    if (bt >= p.B * p.T_out) return;
    int b = bt / p.T_out;
    int t = bt - b * p.T_out;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;

    __shared__ float s_x[16];
    if (tid < p.K) {
        s_x[tid] = wav[(size_t)b * p.L_in + (size_t)t * p.stride + tid];
    }
    __syncthreads();

    float loc[8];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int c = tid; c < p.C_out; c += tpg) {
        const float* wp = weight + (size_t)c * p.K;
        float acc = p.has_bias ? bias[c] : 0.0f;
        for (int k = 0; k < p.K; ++k) acc = fmaf(s_x[k], wp[k], acc);
        if (cnt < 8) loc[cnt] = acc;
        cnt++;
        sum += acc;
        sum2 = fmaf(acc, acc, sum2);
    }

    __shared__ float s_sum[32], s_sum2[32], s_mean, s_inv;
    sum = warp_sum(sum);
    sum2 = warp_sum(sum2);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < nw; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / (float)p.C_out;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.C_out - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();

    float mean = s_mean, inv = s_inv;
    __half* y_row = y + ((size_t)b * p.rows + t) * p.C_out;
    int idx = 0;
    for (int c = tid; c < p.C_out; c += tpg) {
        float acc;
        if (idx < 8) {
            acc = loc[idx];
        } else {
            const float* wp = weight + (size_t)c * p.K;
            acc = p.has_bias ? bias[c] : 0.0f;
            for (int k = 0; k < p.K; ++k) acc = fmaf(s_x[k], wp[k], acc);
        }
        idx++;
        float v = (acc - mean) * inv * ln_w[c] + ln_b[c];
        y_row[c] = __float2half(tf_geluf(v));
    }
}

// Fast tiled Conv0 + LayerNorm + GELU for K==10, stride==5, C_out==512:
// Each 256-thread block owns 32 consecutive timesteps, holding each thread's 2 channels x 10 weights
// in registers (32x weight reuse) and staging 165 wav samples in SMEM with exact two-pass LayerNorm.
// Grid: ((T_out + 31) / 32, B, 1), Block: (256, 1, 1)
template <int ROWS>
__device__ __forceinline__ void w2v_conv0_ln_gelu_k10s5_impl(
    const float* __restrict__ wav,
    const float* __restrict__ weight, // [512, 10]
    const float* __restrict__ bias,   // [512] or null
    const float* __restrict__ ln_w,   // [512]
    const float* __restrict__ ln_b,   // [512]
    __half* __restrict__ y,           // [B, rows, 512]
    Conv0LNParams p)
{
    int t_base = (int)blockIdx.x * ROWS;
    int b = (int)blockIdx.y;
    if (b >= p.B || t_base >= p.T_out) return;
    int tid = (int)threadIdx.x;
    int c0 = tid;
    int c1 = tid + 256;
    int n_t = min(ROWS, p.T_out - t_base);
    int n_s = (n_t - 1) * 5 + 10;

    __shared__ float s_wav[ROWS * 5 + 8];
    __shared__ float s_sum[8];
    __shared__ float s_sum2[8];
    __shared__ float s_mean, s_inv;

    const float* wav_b = wav + (size_t)b * p.L_in + (size_t)t_base * 5;
    if (tid < n_s) s_wav[tid] = wav_b[tid];

    const float* wp0 = weight + (size_t)c0 * 10;
    const float* wp1 = weight + (size_t)c1 * 10;
    float w0_0 = wp0[0], w0_1 = wp0[1], w0_2 = wp0[2], w0_3 = wp0[3], w0_4 = wp0[4];
    float w0_5 = wp0[5], w0_6 = wp0[6], w0_7 = wp0[7], w0_8 = wp0[8], w0_9 = wp0[9];
    float w1_0 = wp1[0], w1_1 = wp1[1], w1_2 = wp1[2], w1_3 = wp1[3], w1_4 = wp1[4];
    float w1_5 = wp1[5], w1_6 = wp1[6], w1_7 = wp1[7], w1_8 = wp1[8], w1_9 = wp1[9];
    float b0 = p.has_bias ? bias[c0] : 0.0f;
    float b1 = p.has_bias ? bias[c1] : 0.0f;
    float lw0 = ln_w[c0], lb0 = ln_b[c0];
    float lw1 = ln_w[c1], lb1 = ln_b[c1];
    __syncthreads();

    int wid = tid >> 5;
    int lane = tid & 31;
    __half* y_base = y + ((size_t)b * p.rows + t_base) * 512;

    for (int u = 0; u < n_t; ++u) {
        const float* x = s_wav + u * 5;
        float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4];
        float x5 = x[5], x6 = x[6], x7 = x[7], x8 = x[8], x9 = x[9];
        float a0 = fmaf(x0, w0_0, fmaf(x2, w0_2, fmaf(x4, w0_4, fmaf(x6, w0_6, fmaf(x8, w0_8, b0)))))
                 + fmaf(x1, w0_1, fmaf(x3, w0_3, fmaf(x5, w0_5, fmaf(x7, w0_7, x9 * w0_9))));
        float a1 = fmaf(x0, w1_0, fmaf(x2, w1_2, fmaf(x4, w1_4, fmaf(x6, w1_6, fmaf(x8, w1_8, b1)))))
                 + fmaf(x1, w1_1, fmaf(x3, w1_3, fmaf(x5, w1_5, fmaf(x7, w1_7, x9 * w1_9))));

        float ws = warp_sum(a0 + a1);
        float ws2 = warp_sum(fmaf(a0, a0, a1 * a1));
        if (lane == 0) { s_sum[wid] = ws; s_sum2[wid] = ws2; }
        __syncthreads();
        if (tid == 0) {
            float ts = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3])
                     + (s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]);
            float ts2 = (s_sum2[0] + s_sum2[1]) + (s_sum2[2] + s_sum2[3])
                      + (s_sum2[4] + s_sum2[5]) + (s_sum2[6] + s_sum2[7]);
            float mean = ts * (1.0f / 512.0f);
            s_mean = mean;
            s_inv = rsqrtf(fmaxf(ts2 * (1.0f / 512.0f) - mean * mean, 0.0f) + p.eps);
        }
        __syncthreads();
        float mean = s_mean, inv = s_inv;
        __half* y_row = y_base + (size_t)u * 512;
        y_row[c0] = __float2half(tf_geluf(fmaf((a0 - mean) * inv, lw0, lb0)));
        y_row[c1] = __float2half(tf_geluf(fmaf((a1 - mean) * inv, lw1, lb1)));
    }
}
#define W2V_CONV0(ROWS) \
extern "C" __global__ void w2v_conv0_ln_gelu_k10s5_##ROWS(const float* __restrict__ wav, const float* __restrict__ weight, const float* __restrict__ bias, \
    const float* __restrict__ ln_w, const float* __restrict__ ln_b, __half* __restrict__ y, Conv0LNParams p) { \
    w2v_conv0_ln_gelu_k10s5_impl<ROWS>(wav, weight, bias, ln_w, ln_b, y, p); }
W2V_CONV0(8)
W2V_CONV0(16)
W2V_CONV0(32)
#undef W2V_CONV0

// Fallback Layer 0 Conv1d for K > 16: input [B, L_in] FP32 -> output [B, T_out, C_out] FP32
extern "C" __global__ void w2v_conv1d_in1_f32(
    const float* __restrict__ wav,
    const float* __restrict__ weight, // [C_out, K]
    const float* __restrict__ bias,   // [C_out] or null
    float* __restrict__ out,
    Conv0Params p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int ty = (int)threadIdx.y;
    int tx = (int)threadIdx.x;
    int total_bt = p.B * p.T_out;
    __shared__ float s_x[8][16];

    for (int bt = (int)(blockIdx.y * blockDim.y + ty); bt < total_bt; bt += (int)(gridDim.y * blockDim.y)) {
        int b = bt / p.T_out;
        int t = bt - b * p.T_out;
        if (tx < p.K && p.K <= 16) {
            s_x[ty][tx] = wav[(size_t)b * p.L_in + (size_t)t * p.stride + tx];
        }
        __syncthreads();
        if (c < p.C_out) {
            const float* w = weight + (size_t)c * p.K;
            float acc = p.has_bias ? bias[c] : 0.0f;
            if (p.K <= 16) {
                #pragma unroll
                for (int k = 0; k < p.K; ++k) acc = fmaf(s_x[ty][k], w[k], acc);
            } else {
                const float* x = wav + (size_t)b * p.L_in + (size_t)t * p.stride;
                for (int k = 0; k < p.K; ++k) acc = fmaf(x[k], w[k], acc);
            }
            out[(size_t)bt * p.C_out + c] = acc;
        }
        __syncthreads();
    }
}

// Coalesced 2-pass anchor-shifted GroupNorm(C, C) fallback for K > 16
extern "C" __global__ void w2v_groupnorm_gelu_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    GroupNormParams p)
{
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int c = (int)blockIdx.x * 32 + tx;
    int batch = (int)blockIdx.y;
    if (c >= p.C || batch >= p.B) return;

    const float* xb = x + (size_t)batch * p.T * p.C + c;
    __half* yb = y + (size_t)batch * p.T * p.C + c;

    __shared__ float s_sum[8][32];
    __shared__ float s_sq[8][32];
    __shared__ float s_anch[32];
    if (ty == 0) s_anch[tx] = xb[0];
    __syncthreads();
    float anch = s_anch[tx];

    float sum = 0.0f, sq = 0.0f;
    for (int t = ty; t < p.T; t += 8) {
        float d = xb[(size_t)t * p.C] - anch;
        sum += d;
        sq = fmaf(d, d, sq);
    }
    s_sum[ty][tx] = sum;
    s_sq[ty][tx] = sq;
    __syncthreads();
    if (ty == 0) {
        float ts = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { ts += s_sum[j][tx]; tq += s_sq[j][tx]; }
        float inv_T = 1.0f / (float)p.T;
        float dm = ts * inv_T;
        float var = fmaxf(tq * inv_T - dm * dm, 0.0f);
        s_sum[0][tx] = anch + dm;
        s_sq[0][tx] = rsqrtf(var + p.eps);
    }
    __syncthreads();
    float mean = s_sum[0][tx];
    float inv = s_sq[0][tx];
    float sc = inv * w[c];
    float sh = b[c] - mean * sc;
    for (int t = ty; t < p.T; t += 8) {
        float v = fmaf(xb[(size_t)t * p.C], sc, sh);
        yb[(size_t)t * p.C] = __float2half(tf_geluf(v));
    }
}

// Per-timestep LayerNorm (+ optional pre-bias, + optional pre/post GELU, + optional FP32 copy):
// FP32 [M, C] (or strided [B, rows, C] when p.T > 0) -> FP16 [M, C]
// p.do_gelu == 1: post-LN GELU (feat_extract_norm == 1 conv layers)
// p.do_gelu == 2: pre-LN GELU (fused final conv -> GELU -> feature_projection.layer_norm)
extern "C" __global__ void w2v_layernorm_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ pre_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y,
    float* __restrict__ y_f32,
    LayerNormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int C4 = p.C >> 2;
    size_t x_row = p.T > 0 ? (size_t)(row / p.T) * p.rows + row % p.T : (size_t)row;
    const float4* x4 = reinterpret_cast<const float4*>(x + x_row * p.C);
    const float4* pb4 = p.has_bias ? reinterpret_cast<const float4*>(pre_bias) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b);
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * p.C);
    float4* yf4 = y_f32 ? reinterpret_cast<float4*>(y_f32 + (size_t)row * p.C) : nullptr;

    float4 loc[4];
    float sum = 0.0f;
    int cnt = 0;
    for (int i = tid; i < C4; i += tpg) {
        float4 v = x4[i];
        if (pb4) {
            float4 pb = pb4[i];
            v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
        }
        if (p.do_gelu == 2) {
            v.x = tf_geluf(v.x); v.y = tf_geluf(v.y); v.z = tf_geluf(v.z); v.w = tf_geluf(v.w);
        }
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
    }
    __shared__ float s_buf[32], s_mean, s_inv;
    sum = warp_sum(sum);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < nw; ++j) ts += s_buf[j];
        s_mean = ts / (float)p.C;
    }
    __syncthreads();
    float mean = s_mean;
    float var_sum = 0.0f;
    int idx = 0;
    for (int i = tid; i < C4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            v = x4[i];
            if (pb4) {
                float4 pb = pb4[i];
                v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
            }
            if (p.do_gelu == 2) {
                v.x = tf_geluf(v.x); v.y = tf_geluf(v.y); v.z = tf_geluf(v.z); v.w = tf_geluf(v.w);
            }
        }
        idx++;
        float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
        var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    var_sum = warp_sum(var_sum);
    if ((tid & 31) == 0) s_buf[wid] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nw; ++j) tv += s_buf[j];
        s_inv = rsqrtf(tv / (float)p.C + p.eps);
    }
    __syncthreads();
    float inv = s_inv;
    idx = 0;
    for (int i = tid; i < C4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            v = x4[i];
            if (pb4) {
                float4 pb = pb4[i];
                v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
            }
            if (p.do_gelu == 2) {
                v.x = tf_geluf(v.x); v.y = tf_geluf(v.y); v.z = tf_geluf(v.z); v.w = tf_geluf(v.w);
            }
        }
        idx++;
        float4 ww = w4[i], bb = b4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x + bb.x,
            (v.y - mean) * inv * ww.y + bb.y,
            (v.z - mean) * inv * ww.z + bb.z,
            (v.w - mean) * inv * ww.w + bb.w);
        if (p.do_gelu == 1) {
            o.x = tf_geluf(o.x); o.y = tf_geluf(o.y); o.z = tf_geluf(o.z); o.w = tf_geluf(o.w);
        }
        y4[i] = float4_to_half4_u2(o);
        if (yf4) yf4[i] = o;
    }
}

// The same as w2v_layernorm_f32_to_f16 with do_gelu == 1 for rows of 512 values, bit for bit. A warp has a row to itself, so
// nothing passes through shared memory and no warp waits for another: 1600 rows are all on the card at once. x may hold the
// sums of PARTS parts of a product, [PARTS, M, 512].
// Grid: ((M + 3) / 4, 1, 1), Block: (128, 1, 1)
template <int PARTS>
__device__ __forceinline__ void w2v_conv_ln_gelu_512_impl(
    const float* __restrict__ x,
    const float* __restrict__ pre_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y,
    LayerNormParams p)
{
    const int row = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5), lane = (int)threadIdx.x & 31;
    if (row >= p.M) return;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * 512) + lane;
    const float4* p4 = reinterpret_cast<const float4*>(pre_bias) + lane;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w) + lane;
    const float4* b4 = reinterpret_cast<const float4*>(ln_b) + lane;
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * 512) + lane;
    float4 part[4][PARTS], v[4], w[4], b[4], pb[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int s = 0; s < PARTS; ++s) part[i][s] = x4[(size_t)s * p.M * 128 + i * 32];
        pb[i] = p.has_bias ? p4[i * 32] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        w[i] = w4[i * 32];
        b[i] = b4[i * 32];
    }
    float sum[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = part[i][0];
        #pragma unroll
        for (int s = 1; s < PARTS; ++s) { v[i].x += part[i][s].x; v[i].y += part[i][s].y; v[i].z += part[i][s].z; v[i].w += part[i][s].w; }
        if (p.has_bias) { v[i].x += pb[i].x; v[i].y += pb[i].y; v[i].z += pb[i].z; v[i].w += pb[i].w; }
        sum[i] = warp_sum(v[i].x + v[i].y + v[i].z + v[i].w);
    }
    const float mean = (((sum[0] + sum[1]) + sum[2]) + sum[3]) / 512.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i].x -= mean; v[i].y -= mean; v[i].z -= mean; v[i].w -= mean;
        sum[i] = warp_sum(v[i].x * v[i].x + v[i].y * v[i].y + v[i].z * v[i].z + v[i].w * v[i].w);
    }
    const float inv = rsqrtf((((sum[0] + sum[1]) + sum[2]) + sum[3]) / 512.0f + p.eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        y4[i * 32] = float4_to_half4_u2(make_float4(
            tf_geluf(v[i].x * inv * w[i].x + b[i].x),
            tf_geluf(v[i].y * inv * w[i].y + b[i].y),
            tf_geluf(v[i].z * inv * w[i].z + b[i].z),
            tf_geluf(v[i].w * inv * w[i].w + b[i].w)));
}
#define W2V_CONV_LN(PARTS) \
extern "C" __global__ void w2v_conv_ln_gelu_512_##PARTS(const float* __restrict__ x, const float* __restrict__ pre_bias, const float* __restrict__ ln_w, \
    const float* __restrict__ ln_b, __half* __restrict__ y, LayerNormParams p) { w2v_conv_ln_gelu_512_impl<PARTS>(x, pre_bias, ln_w, ln_b, y, p); }
W2V_CONV_LN(1)
W2V_CONV_LN(2)
W2V_CONV_LN(3)
W2V_CONV_LN(4)
W2V_CONV_LN(5)
W2V_CONV_LN(6)
W2V_CONV_LN(7)
W2V_CONV_LN(8)
#undef W2V_CONV_LN

// Per-timestep LayerNorm on FP16 input (+ optional pre-bias, + optional GELU, + optional FP32 copy for extract_features)
extern "C" __global__ void w2v_layernorm_f16_to_f16(
    const __half* __restrict__ x,
    const float* __restrict__ pre_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y,
    float* __restrict__ y_f32,
    LayerNormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int C4 = p.C >> 2;
    size_t x_row = p.T > 0 ? (size_t)(row / p.T) * p.rows + row % p.T : (size_t)row;
    const uint2* x4 = reinterpret_cast<const uint2*>(x + x_row * p.C);
    const float4* pb4 = p.has_bias ? reinterpret_cast<const float4*>(pre_bias) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b);
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * p.C);
    float4* yf4 = y_f32 ? reinterpret_cast<float4*>(y_f32 + (size_t)row * p.C) : nullptr;

    float4 loc[4];
    float sum = 0.0f;
    int cnt = 0;
    for (int i = tid; i < C4; i += tpg) {
        float4 v = half4_u2_to_float4(x4[i]);
        if (pb4) {
            float4 pb = pb4[i];
            v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
        }
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
    }
    __shared__ float s_buf[32], s_mean, s_inv;
    sum = warp_sum(sum);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < nw; ++j) ts += s_buf[j];
        s_mean = ts / (float)p.C;
    }
    __syncthreads();
    float mean = s_mean;
    float var_sum = 0.0f;
    int idx = 0;
    for (int i = tid; i < C4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : half4_u2_to_float4(x4[i]);
        if (idx >= 4 && pb4) {
            float4 pb = pb4[i];
            v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
        }
        idx++;
        float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
        var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    var_sum = warp_sum(var_sum);
    if ((tid & 31) == 0) s_buf[wid] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nw; ++j) tv += s_buf[j];
        s_inv = rsqrtf(tv / (float)p.C + p.eps);
    }
    __syncthreads();
    float inv = s_inv;
    idx = 0;
    for (int i = tid; i < C4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : half4_u2_to_float4(x4[i]);
        if (idx >= 4 && pb4) {
            float4 pb = pb4[i];
            v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
        }
        idx++;
        float4 ww = w4[i], bb = b4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x + bb.x,
            (v.y - mean) * inv * ww.y + bb.y,
            (v.z - mean) * inv * ww.z + bb.z,
            (v.w - mean) * inv * ww.w + bb.w);
        if (p.do_gelu) {
            o.x = tf_geluf(o.x); o.y = tf_geluf(o.y); o.z = tf_geluf(o.z); o.w = tf_geluf(o.w);
        }
        y4[i] = float4_to_half4_u2(o);
        if (yf4) yf4[i] = o;
    }
}

// Optional bias + GELU in-place on FP16 [M, C] (grid-stride safe for gridDim.y <= 65535)
extern "C" __global__ void w2v_bias_gelu_f16_inplace(
    __half* __restrict__ y,
    const float* __restrict__ bias,
    LayerNormParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.C) return;
    float4 bv = p.has_bias ? *reinterpret_cast<const float4*>(bias + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        uint2* ptr = reinterpret_cast<uint2*>(y + (size_t)m * p.C + c4);
        float4 v = half4_u2_to_float4(*ptr);
        if (p.has_bias) {
            v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        }
        if (p.do_gelu) {
            v.x = tf_geluf(v.x); v.y = tf_geluf(v.y); v.z = tf_geluf(v.z); v.w = tf_geluf(v.w);
        }
        *ptr = float4_to_half4_u2(v);
    }
}

// 1D im2col for Conv layers 1..6: [B, T_in, C_in] FP16 -> [B * T_out, K * C_in] FP16 (grid-stride safe)
extern "C" __global__ void w2v_im2col1d_f16(
    const __half* __restrict__ src,
    __half* __restrict__ col,
    Im2Col1DParams p)
{
    int kc4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int KC = p.K * p.C_in;
    if (kc4 >= KC) return;
    int k = kc4 / p.C_in;
    int c = kc4 - k * p.C_in;
    int total_bt = p.B * p.T_out;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += (int)(gridDim.y * blockDim.y)) {
        int b = bt / p.T_out;
        int t = bt - b * p.T_out;
        int t_in = t * p.stride + k;
        uint2 v = *reinterpret_cast<const uint2*>(src + ((size_t)b * p.T_in + t_in) * p.C_in + c);
        *reinterpret_cast<uint2*>(col + (size_t)bt * KC + kc4) = v;
    }
}

// Add feature_projection bias to d_res (FP32) AND write FP16 copy to d_pos_in,
// zeroing padded timesteps t >= valid_len[b] (matches HF hidden_states[~expand_attention_mask] = 0).
extern "C" __global__ void w2v_proj_bias_copy_f16(
    float* __restrict__ res,
    const float* __restrict__ bias,
    const int32_t* __restrict__ valid_len,
    __half* __restrict__ out_f16,
    const float* __restrict__ sums,
    ProjBiasParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.D) return;
    float4 bv = *reinterpret_cast<const float4*>(bias + c4);
    int M = p.B * p.T;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        float4* rp = reinterpret_cast<float4*>(res + (size_t)m * p.D + c4);
        uint2* op = reinterpret_cast<uint2*>(out_f16 + (size_t)m * p.D + c4);
        if (valid_len) {
            int b = m / p.T;
            int t = m - b * p.T;
            if (t >= valid_len[b]) {
                *rp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *op = make_uint2(0u, 0u);
                continue;
            }
        }
        const float4* from = p.parts ? reinterpret_cast<const float4*>(sums + (size_t)m * p.D + c4) : rp;
        float4 v = *from;
        for (int s = 1; s < p.parts; ++s) {
            const float4 u = from[(size_t)s * M * (p.D >> 2)];
            v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
        }
        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
        *rp = v;
        *op = float4_to_half4_u2(v);
    }
}

// =========================================================================
// 2. Positional Conv1d Embedding (Grouped Conv1d K=128, pad=64, SamePadLayer)
// =========================================================================
#if TF_HAS_MMA_SM75 && defined(W2V_POS_CG) && defined(W2V_POS_K)
// 1-Launch Implicit-GEMM Tensor-Core Grouped Conv1d (with deterministic Split-K for small B*T):
// Eliminates 16x im2col + 16x GEMM (32 launches -> 1 launch) and 3.14 GB DRAM traffic -> 34 MB at B=32, 5s!
// Grid: ((T + 63) / 64, G, B * splits), Block: (128, 1, 1)
extern "C" __global__ void w2v_pos_conv_mma_f16_to_f32(
    const __half* __restrict__ src,               // [B, T, D]
    const uint64_t* __restrict__ w_group_ptrs,    // [G] each [CG, PK * CG] FP16
    float* __restrict__ dst,                      // [splits, B, T, D]
    PosConvMmaParams p)
{
    constexpr int CG = W2V_POS_CG;
    constexpr int PK = W2V_POS_K;
    constexpr int PAD = PK / 2;
    constexpr int BT = 64;
    constexpr int X_ROWS = BT + PK - 1;
    constexpr int X_STRIDE = CG + 8;
    constexpr int W_STRIDE = CG + 8;
    constexpr int NC = CG / 8;
    constexpr int KC = CG / 16;
    constexpr int VEC_CG = CG / 8;

    const int splits = p.splits > 0 ? p.splits : 1;
    const int t0 = (int)blockIdx.x * BT;
    const int g  = (int)blockIdx.y;
    const int bz = (int)blockIdx.z;
    const int b  = bz / splits;
    const int sp = bz - b * splits;
    if (b >= p.B || g >= p.G || t0 >= p.T) return;

    const int k_per_sp = PK / splits;
    const int k_start = sp * k_per_sp;
    const int k_end = k_start + k_per_sp;
    const int x_rows_need = BT + k_per_sp - 1;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half sX[X_ROWS * X_STRIDE];
    __shared__ __align__(16) __half sW[2][CG * W_STRIDE];

    const __half* x_base = src + (size_t)b * p.T * p.D + g * CG;
    // Load only the needed X slice [t0 + k_start - PAD .. t0 + k_start + x_rows_need - 1 - PAD] via cp.async
    for (int i = tid; i < x_rows_need * VEC_CG; i += 128) {
        const int r = i / VEC_CG;
        const int c = (i % VEC_CG) * 8;
        const int t_in = t0 + k_start + r - PAD;
        const bool valid = (t_in >= 0 && t_in < p.T);
        const __half* src_ptr = valid ? (x_base + (size_t)t_in * p.D + c) : x_base;
        tf_cp_async_16_zero(sX + r * X_STRIDE + c, src_ptr, valid);
    }
    tf_cp_async_commit();

    const __half* w_g = reinterpret_cast<const __half*>(w_group_ptrs[g]);
    const int w_row_stride = PK * CG;
    const auto fetch_w = [&](int k) {
        const int slot = k & 1;
        #pragma unroll
        for (int i = tid; i < CG * VEC_CG; i += 128) {
            const int co = i / VEC_CG;
            const int ci = (i % VEC_CG) * 8;
            tf_cp_async_cg_16(sW[slot] + co * W_STRIDE + ci, w_g + (size_t)co * w_row_stride + k * CG + ci);
        }
        tf_cp_async_commit();
    };
    fetch_w(k_start);
    tf_cp_async_wait_all();
    __syncthreads();

    const int a_at = (lane & 15) * X_STRIDE + (lane >> 4) * 8;
    const int b_at = (lane & 7) * W_STRIDE + ((lane >> 3) & 1) * 8;
    float acc[NC][4] = {};

    for (int k = k_start; k < k_end; ++k) {
        if (k + 1 < k_end) {
            fetch_w(k + 1);
        }
        const __half* sw_cur = sW[k & 1];
        const __half* sx_cur = sX + (wid * 16 + (k - k_start)) * X_STRIDE;

        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            uint32_t a0, a1, a2, a3;
            tf_ldmatrix_x4(a0, a1, a2, a3, sx_cur + kc * 16 + a_at);
            #pragma unroll
            for (int nc = 0; nc < NC; ++nc) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sw_cur + nc * 8 * W_STRIDE + kc * 16 + b_at);
                mma_m16n8k16_f32_f16(
                    acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3]);
            }
        }
        if (k + 1 < k_end) {
            tf_cp_async_wait_all();
            __syncthreads();
        }
    }

    const int r0 = t0 + wid * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int pair = (lane & 3) * 2;
    float* y_base = dst + ((size_t)sp * p.B + b) * p.T * p.D + g * CG;
    if (r0 < p.T) {
        float* y0 = y_base + (size_t)r0 * p.D + pair;
        #pragma unroll
        for (int nc = 0; nc < NC; ++nc) {
            *reinterpret_cast<float2*>(y0 + nc * 8) = make_float2(acc[nc][0], acc[nc][1]);
        }
    }
    if (r1 < p.T) {
        float* y1 = y_base + (size_t)r1 * p.D + pair;
        #pragma unroll
        for (int nc = 0; nc < NC; ++nc) {
            *reinterpret_cast<float2*>(y1 + nc * 8) = make_float2(acc[nc][2], acc[nc][3]);
        }
    }
}
// Grouped convolution over the frames as one product for every group, with its windows read in place. A block has 32 * RF rows and all CG
// outputs of a group, a warp half of the rows and half of the outputs, so that each scheduler of a core has the same work.
//  - The samples that tap k + 16 multiplies for some 16 rows are those that tap k multiplies for the next 16. So the taps go k0, k0 + 16, ..
//    and a warp keeps the samples of its rows in registers and loads one new piece of 16 rows for a tap instead of RF.
//  - The weights of the next tap are on their way to registers while the warps multiply, and take the place of those of the last tap afterwards.
// Grid: ((T + 32 * RF - 1) / (32 * RF), G, B * splits), Block: (128, 1, 1)
// Dynamic shared memory: 2 * (CG + 8) * (32 * RF + PK - 1 + 2 * CG) bytes. src [B, T, D], w_group_ptrs [G] each [CG, PK * CG] FP16, dst [splits, B, T, D].
template <int RF>
__device__ __forceinline__ void w2v_pos_conv_slide_impl(
    const __half* __restrict__ src, const uint64_t* __restrict__ w_group_ptrs, float* __restrict__ dst, PosConvMmaParams p)
{
    constexpr int CG = W2V_POS_CG, PK = W2V_POS_K, PAD = PK / 2, BT = 32 * RF, X_ROWS = BT + PK - 1, STRIDE = CG + 8, NH = CG / 16, KC = CG / 16, UNITS = CG / 8;
    constexpr int STEPS = PK / 16, HELD = (CG * UNITS + 127) / 128;
    const int t0 = (int)blockIdx.x * BT, g = (int)blockIdx.y, b = (int)blockIdx.z / p.splits, sp = (int)blockIdx.z % p.splits;
    const int from = sp * 16 / p.splits, to = (sp + 1) * 16 / p.splits;
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, half_n = (wid & 1) * (NH * 8), half_m = (wid >> 1) * (RF * 16);
    extern __shared__ __align__(16) __half w2v_pos_shared[];
    __half* const sX = w2v_pos_shared;
    __half* const sW = sX + X_ROWS * STRIDE;

    const __half* x = src + (size_t)b * p.T * p.D + g * CG;
    for (int i = tid; i < X_ROWS * UNITS; i += 4 * 128) {
        uint4 v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = i + j * 128, t = t0 - PAD + at / UNITS;
            v[j] = at < X_ROWS * UNITS && t >= 0 && t < p.T ? *reinterpret_cast<const uint4*>(x + (size_t)t * p.D + (at % UNITS) * 8) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = i + j * 128;
            if (at < X_ROWS * UNITS) *reinterpret_cast<uint4*>(sX + (at / UNITS) * STRIDE + (at % UNITS) * 8) = v[j];
        }
    }
    const __half* w = reinterpret_cast<const __half*>(w_group_ptrs[g]);
    uint4 held[HELD];
    const auto fetch = [&](int k) {
        #pragma unroll
        for (int j = 0; j < HELD; ++j) {
            const int at = tid + j * 128;
            if (at < CG * UNITS) held[j] = *reinterpret_cast<const uint4*>(w + (size_t)(at / UNITS) * (PK * CG) + k * CG + (at % UNITS) * 8);
        }
    };
    const auto store = [&](int slot) {
        #pragma unroll
        for (int j = 0; j < HELD; ++j) {
            const int at = tid + j * 128;
            if (at < CG * UNITS) *reinterpret_cast<uint4*>(sW + (slot * CG + at / UNITS) * STRIDE + (at % UNITS) * 8) = held[j];
        }
    };
    fetch(from);
    store(0);
    __syncthreads();

    const int a_at = (lane & 15) * STRIDE + (lane >> 4) * 8, b_at = (half_n + (lane & 7)) * STRIDE + ((lane >> 3) & 1) * 8;
    float acc[RF][NH][4];
    #pragma unroll
    for (int i = 0; i < RF; ++i)
        #pragma unroll
        for (int n = 0; n < NH; ++n) acc[i][n][0] = acc[i][n][1] = acc[i][n][2] = acc[i][n][3] = 0.0f;
    #pragma unroll 1
    for (int k0 = from; k0 < to; ++k0) {
        uint32_t a[RF][KC][4];
        const __half* rows = sX + (half_m + k0) * STRIDE + a_at;
        const auto piece = [&](int f) {  // rows 16 f .. 16 f + 15 from the first of this warp at tap k0
            #pragma unroll
            for (int c = 0; c < KC; ++c) tf_ldmatrix_x4(a[f % RF][c][0], a[f % RF][c][1], a[f % RF][c][2], a[f % RF][c][3], rows + f * 16 * STRIDE + c * 16);
        };
        #pragma unroll
        for (int f = 0; f < RF - 1; ++f) piece(f);
        #pragma unroll
        for (int l = 0; l < STEPS; ++l) {
            const bool more = l + 1 < STEPS || k0 + 1 < to;
            if (more) fetch(l + 1 < STEPS ? k0 + 16 * (l + 1) : k0 + 1);
            piece(l + RF - 1);
            const __half* now = sW + (l & 1) * CG * STRIDE + b_at;
            #pragma unroll
            for (int c = 0; c < KC; ++c)
                #pragma unroll
                for (int n = 0; n < NH; ++n) {
                    uint32_t b0, b1;
                    tf_ldmatrix_x2(b0, b1, now + n * 8 * STRIDE + c * 16);
                    #pragma unroll
                    for (int i = 0; i < RF; ++i) {
                        float (&v)[4] = acc[i][n];
                        const uint32_t (&s)[4] = a[(l + i) % RF][c];
                        mma_m16n8k16_f32_f16(v[0], v[1], v[2], v[3], s[0], s[1], s[2], s[3], b0, b1, v[0], v[1], v[2], v[3]);
                    }
                }
            if (more) {
                store((l + 1) & 1);
                __syncthreads();
            }
        }
    }
    float* y = dst + ((size_t)sp * p.B + b) * p.T * p.D + g * CG + half_n + (lane & 3) * 2;
    #pragma unroll
    for (int i = 0; i < 2 * RF; ++i) {
        const int t = t0 + half_m + i * 8 + (lane >> 2);
        if (t < p.T)
            #pragma unroll
            for (int n = 0; n < NH; ++n) *reinterpret_cast<float2*>(y + (size_t)t * p.D + n * 8) = make_float2(acc[i >> 1][n][(i & 1) * 2], acc[i >> 1][n][(i & 1) * 2 + 1]);
    }
}
#define W2V_POS_SLIDE(RF) \
extern "C" __global__ void w2v_pos_conv_slide_##RF(const __half* src, const uint64_t* w_group_ptrs, float* dst, PosConvMmaParams p) { w2v_pos_conv_slide_impl<RF>(src, w_group_ptrs, dst, p); }
W2V_POS_SLIDE(2)
W2V_POS_SLIDE(3)
W2V_POS_SLIDE(4)
W2V_POS_SLIDE(5)
// The first one with weights read further ahead, for K cut into parts so that there is a block for every core.
// Dynamic shared memory: 2 * (CG + 8) * (4 * CG + 63 + the most taps of a part) bytes. Grid and block as above.
#ifdef W2V_DEEP_TILES
extern "C" __global__ void w2v_pos_conv_deep(
    const __half* __restrict__ src,               // [B, T, D]
    const uint64_t* __restrict__ w_group_ptrs,    // [G] each [CG, PK * CG] FP16
    float* __restrict__ dst,                      // [splits, B, T, D]
    PosConvMmaParams p)
{
    constexpr int CG = W2V_POS_CG;
    constexpr int PK = W2V_POS_K;
    constexpr int PAD = PK / 2;
    constexpr int BT = 64;
    constexpr int DEPTH = 4;  // taps whose weights are in shared memory or on their way
    constexpr int X_STRIDE = CG + 8;
    constexpr int W_STRIDE = CG + 8;
    constexpr int NC = CG / 8;
    constexpr int KC = CG / 16;
    constexpr int VEC_CG = CG / 8;

    const int splits = p.splits > 0 ? p.splits : 1;
    const int t0 = (int)blockIdx.x * BT;
    const int g  = (int)blockIdx.y;
    const int bz = (int)blockIdx.z;
    const int b  = bz / splits;
    const int sp = bz - b * splits;
    if (b >= p.B || g >= p.G || t0 >= p.T) return;

    // The other taps meet nothing but the zeros around the sequence.
    const int k_first = max(0, PAD - (min(t0 + BT, p.T) - 1)), k_count = min(PK, PAD + p.T - t0) - k_first;
    const int k_start = k_first + k_count * sp / splits;
    const int k_end = k_first + k_count * (sp + 1) / splits;
    const int x_rows_need = BT + k_end - k_start - 1;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(16) __half sTaps[];
    __half (*sW)[CG * W_STRIDE] = reinterpret_cast<__half (*)[CG * W_STRIDE]>(sTaps);
    __half* sX = sTaps + DEPTH * CG * W_STRIDE;

    const __half* x_base = src + (size_t)b * p.T * p.D + g * CG;
    // Load only the needed X slice [t0 + k_start - PAD .. t0 + k_start + x_rows_need - 1 - PAD] via cp.async
    for (int i = tid; i < x_rows_need * VEC_CG; i += 128) {
        const int r = i / VEC_CG;
        const int c = (i % VEC_CG) * 8;
        const int t_in = t0 + k_start + r - PAD;
        const bool valid = (t_in >= 0 && t_in < p.T);
        const __half* src_ptr = valid ? (x_base + (size_t)t_in * p.D + c) : x_base;
        tf_cp_async_16_zero(sX + r * X_STRIDE + c, src_ptr, valid);
    }
    tf_cp_async_commit();

    const __half* w_g = reinterpret_cast<const __half*>(w_group_ptrs[g]);
    const int w_row_stride = PK * CG;
    const auto fetch_w = [&](int k) {
        if (k < k_end) {
            const int slot = (k - k_start) % DEPTH;
            #pragma unroll
            for (int i = tid; i < CG * VEC_CG; i += 128) {
                const int co = i / VEC_CG;
                const int ci = (i % VEC_CG) * 8;
                tf_cp_async_cg_16(sW[slot] + co * W_STRIDE + ci, w_g + (size_t)co * w_row_stride + k * CG + ci);
            }
        }
        tf_cp_async_commit();
    };
    #pragma unroll 1
    for (int i = 0; i < DEPTH - 1; ++i) fetch_w(k_start + i);

    const int a_at = (lane & 15) * X_STRIDE + (lane >> 4) * 8;
    const int b_at = (lane & 7) * W_STRIDE + ((lane >> 3) & 1) * 8;
    float acc[NC][4] = {};

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        tf_cp_async_wait_group<DEPTH - 2>();
        __syncthreads();
        fetch_w(k + DEPTH - 1);
        const __half* sw_cur = sW[(k - k_start) % DEPTH];
        const __half* sx_cur = sX + (wid * 16 + (k - k_start)) * X_STRIDE;

        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            uint32_t a0, a1, a2, a3;
            tf_ldmatrix_x4(a0, a1, a2, a3, sx_cur + kc * 16 + a_at);
            #pragma unroll
            for (int nc = 0; nc < NC; ++nc) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sw_cur + nc * 8 * W_STRIDE + kc * 16 + b_at);
                mma_m16n8k16_f32_f16(
                    acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3]);
            }
        }
    }

    const int r0 = t0 + wid * 16 + (lane >> 2);
    const int r1 = r0 + 8;
    const int pair = (lane & 3) * 2;
    float* y_base = dst + ((size_t)sp * p.B + b) * p.T * p.D + g * CG;
    if (r0 < p.T) {
        float* y0 = y_base + (size_t)r0 * p.D + pair;
        #pragma unroll
        for (int nc = 0; nc < NC; ++nc) {
            *reinterpret_cast<float2*>(y0 + nc * 8) = make_float2(acc[nc][0], acc[nc][1]);
        }
    }
    if (r1 < p.T) {
        float* y1 = y_base + (size_t)r1 * p.D + pair;
        #pragma unroll
        for (int nc = 0; nc < NC; ++nc) {
            *reinterpret_cast<float2*>(y1 + nc * 8) = make_float2(acc[nc][2], acc[nc][3]);
        }
    }
}
#endif
#endif

extern "C" __global__ void w2v_pos_im2col_group_f16(
    const __half* __restrict__ src, // [B, T, D]
    __half* __restrict__ col,       // [B * T, K * C_g]
    PosIm2ColParams p)
{
    int kc4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int KC = p.K * p.C_g;
    if (kc4 >= KC) return;
    int k = kc4 / p.C_g;
    int c = kc4 - k * p.C_g;
    int total_bt = p.B * p.T;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < total_bt; bt += (int)(gridDim.y * blockDim.y)) {
        int b = bt / p.T;
        int t = bt - b * p.T;
        int t_in = t + k - p.pad;
        uint2 v = make_uint2(0u, 0u);
        if (t_in >= 0 && t_in < p.T) {
            v = *reinterpret_cast<const uint2*>(src + ((size_t)b * p.T + t_in) * p.D + p.g * p.C_g + c);
        }
        *reinterpret_cast<uint2*>(col + (size_t)bt * KC + kc4) = v;
    }
}

// Merge pos_conv_embed: res += GELU(pos_out + pos_b), then apply LN -> xnorm (and res if Post-LN)
extern "C" __global__ void w2v_pos_gelu_res_ln(
    float* __restrict__ res,
    const float* __restrict__ pos_out,
    const float* __restrict__ pos_b,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    PosMergeParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const float4* po4 = reinterpret_cast<const float4*>(pos_out) + base4;
    const float4* pb4 = reinterpret_cast<const float4*>(pos_b);
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b);
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;

    float4 loc[4];
    float sum = 0.0f;
    int cnt = 0;
    const size_t split_stride4 = ((size_t)p.M * p.D) >> 2;
    const int pos_splits = p.pos_splits > 1 ? p.pos_splits : 1;
    auto load_po = [&](int i) -> float4 {
        float4 pv = po4[i];
        for (int s = 1; s < pos_splits; ++s) {
            float4 ps = po4[i + (size_t)s * split_stride4];
            pv.x += ps.x; pv.y += ps.y; pv.z += ps.z; pv.w += ps.w;
        }
        return pv;
    };
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i], pv = load_po(i), pb = pb4[i];
        float4 v = make_float4(
            rv.x + tf_geluf(pv.x + pb.x),
            rv.y + tf_geluf(pv.y + pb.y),
            rv.z + tf_geluf(pv.z + pb.z),
            rv.w + tf_geluf(pv.w + pb.w));
        if (p.is_pre_ln) r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
    }
    __shared__ float s_buf[32], s_mean, s_inv;
    sum = warp_sum(sum);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < nw; ++j) ts += s_buf[j];
        s_mean = ts / (float)p.D;
    }
    __syncthreads();
    float mean = s_mean;
    float var_sum = 0.0f;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            float4 rv = r4[i], pv = load_po(i), pb = pb4[i];
            v = p.is_pre_ln ? rv : make_float4(
                rv.x + tf_geluf(pv.x + pb.x),
                rv.y + tf_geluf(pv.y + pb.y),
                rv.z + tf_geluf(pv.z + pb.z),
                rv.w + tf_geluf(pv.w + pb.w));
        }
        idx++;
        float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
        var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    var_sum = warp_sum(var_sum);
    if ((tid & 31) == 0) s_buf[wid] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nw; ++j) tv += s_buf[j];
        s_inv = rsqrtf(tv / (float)p.D + p.eps);
    }
    __syncthreads();
    float inv = s_inv;
    idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v;
        if (idx < 4) {
            v = loc[idx];
        } else {
            float4 rv = r4[i], pv = load_po(i), pb = pb4[i];
            v = p.is_pre_ln ? rv : make_float4(
                rv.x + tf_geluf(pv.x + pb.x),
                rv.y + tf_geluf(pv.y + pb.y),
                rv.z + tf_geluf(pv.z + pb.z),
                rv.w + tf_geluf(pv.w + pb.w));
        }
        idx++;
        float4 ww = w4[i], bb = b4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x + bb.x,
            (v.y - mean) * inv * ww.y + bb.y,
            (v.z - mean) * inv * ww.z + bb.z,
            (v.w - mean) * inv * ww.w + bb.w);
        if (!p.is_pre_ln) r4[i] = o;
        y4[i] = float4_to_half4_u2(o);
    }
}

// =========================================================================
// 3. WavLM Relative Position Bias 1D Table + Per-Layer Gating
// =========================================================================
extern "C" __global__ void w2v_wavlm_rel_bias_1d(
    const float* __restrict__ rel_embed, // [num_buckets, H]
    float* __restrict__ rel_bias_1d,     // [H, 2*T - 1]
    RelBias1DParams p)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int span = 2 * p.T - 1;
    int h = (int)blockIdx.y;
    if (idx >= span || h >= p.H) return;
    int diff = idx - (p.T - 1); // k - q
    int half_b = p.num_buckets >> 1;
    int bucket = (diff > 0) ? half_b : 0;
    int abs_d = diff < 0 ? -diff : diff;
    int max_exact = half_b >> 1;
    if (abs_d < max_exact) {
        bucket += abs_d;
    } else {
        float val = logf((float)abs_d / (float)max_exact) /
                    logf((float)p.max_distance / (float)max_exact) *
                    (float)(half_b - max_exact);
        int large_b = max_exact + (int)val;
        if (large_b >= half_b) large_b = half_b - 1;
        bucket += large_b;
    }
    rel_bias_1d[(size_t)h * span + idx] = rel_embed[(size_t)bucket * p.H + h];
}

// Compute WavLM per-token per-head gate[B, H, T] — 1 warp per token
extern "C" __global__ void w2v_wavlm_gate_f32(
    const __half* __restrict__ xnorm,
    const float* __restrict__ gru_w,     // [8, Dh]
    const float* __restrict__ gru_b,     // [8]
    const float* __restrict__ gru_const, // [H]
    float* __restrict__ gate_out,        // [B, H, T]
    WavLMGateParams p)
{
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int t = (int)blockIdx.x * 4 + warp;
    int bh = (int)blockIdx.y;
    if (t >= p.T || bh >= p.B * p.H) return;
    int b = bh / p.H;
    int h = bh - b * p.H;
    const __half* x = xnorm + ((size_t)b * p.T + t) * (p.H * p.Dh) + h * p.Dh;
    float sum_a = 0.0f, sum_b = 0.0f;
    for (int d = lane; d < p.Dh; d += 32) {
        float xv = __half2float(x[d]);
        float wa = gru_w[0 * p.Dh + d] + gru_w[1 * p.Dh + d] + gru_w[2 * p.Dh + d] + gru_w[3 * p.Dh + d];
        float wb = gru_w[4 * p.Dh + d] + gru_w[5 * p.Dh + d] + gru_w[6 * p.Dh + d] + gru_w[7 * p.Dh + d];
        sum_a = fmaf(xv, wa, sum_a);
        sum_b = fmaf(xv, wb, sum_b);
    }
    sum_a = warp_sum(sum_a);
    sum_b = warp_sum(sum_b);
    if (lane == 0) {
        sum_a += gru_b[0] + gru_b[1] + gru_b[2] + gru_b[3];
        sum_b += gru_b[4] + gru_b[5] + gru_b[6] + gru_b[7];
        float ga = tf_sigmoidf(sum_a);
        float gb = tf_sigmoidf(sum_b);
        gate_out[(size_t)bh * p.T + t] = ga * (gb * gru_const[h] - 1.0f) + 2.0f;
    }
}

// =========================================================================
// 4. Tensor-Core FlashAttention-2 (with optional WavLM bias & valid_len mask!)
// =========================================================================
#if TF_HAS_MMA_SM75 && defined(W2V_HEAD_DIM)
// FP32_IN: QKV is FP32 without its bias. Queries and keys are then split into the nearest FP16 value and the FP16 rest, and the
// score is the sum of three products. That keeps 22 bits, which the last layer needs: its queries and keys pass 150, where FP16
// moves a score by more than the softmax forgives.
// HALVES: with 2, a block has twice the warps, and each half of them takes half of the keys. That halves the time of a block
// that has its core to itself, which waits for its own results more than for the tensor cores.
// ROWS queries are the work of a block, and BK keys that of one step. If the card has cores to spare, 16 or 32 rows and four pieces of the
// keys (HALVES = 4) leave each warp a quarter of the tensor work of 64 rows and two halves.
template <bool HAS_REL_POS, bool FP32_IN, int HALVES = 1, int ROWS = 64, int BK = 32>
__device__ __forceinline__ void w2v_flash_attn_impl(
    const void* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const float* __restrict__ rel_bias_1d, // [H, 2*T - 1]
    const __half* __restrict__ X,          // [B, T, D], the normalised state that the gate of WavLM is made of
    const float* __restrict__ gate,        // [2, Dh], 2 biases and [H], see W2VCudaEngine::load_gates
    const int32_t* __restrict__ valid_len, // [B] or nullptr
    __half* __restrict__ Out,
    W2VAttnParams p)
{
    constexpr int DH = W2V_HEAD_DIM;
    constexpr int KC = (DH + 15) / 16;
    constexpr int VC = DH / 8;
    constexpr int TEAM = ROWS * 2;  // threads that share a piece of the keys
    static_assert(DH % 16 == 0 || (TEAM == 128 && BK == 32), "padding of the head");
    constexpr int STRIDE = KC * 16 + 8;
    const int b = (int)blockIdx.z, h = (int)blockIdx.y;
    const int half = (int)(threadIdx.x / TEAM), tid = (int)(threadIdx.x % TEAM), lane = tid & 31;
    const int D = p.H * DH, pitch = 3 * D;
    const int row = (int)blockIdx.x * ROWS + (tid >> 5) * 16;
    const int T_valid = valid_len ? valid_len[b] : p.T;
    const size_t at = (size_t)b * p.T * pitch + h * DH;
    const __half* q = reinterpret_cast<const __half*>(QKV) + at;
    const __half* k = q + D;
    const __half* v = k + D;

    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    if (T_valid <= 0) {
        if (half) return;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (rows[r] >= p.T) continue;
            __half* dst = Out + ((size_t)b * p.T + rows[r]) * D + h * DH + pair;
            #pragma unroll
            for (int j = 0; j < VC; ++j) *reinterpret_cast<uint32_t*>(dst + j * 8) = 0u;
        }
        return;
    }

    const float* qkv32 = reinterpret_cast<const float*>(QKV) + at;
    const float* bias = qkv_bias + h * DH;
    const auto split = [](float v, __half& hi, __half& lo) { hi = __float2half(v); lo = __float2half(v - __half2float(hi)); };
    uint32_t qf[KC][4], ql[KC][4];
    #pragma unroll
    for (int d = 0; d < KC; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8 + pair;
            if constexpr (FP32_IN) {
                float2 x = make_float2(0.0f, 0.0f);
                if (r < p.T && c < DH) {
                    x = *reinterpret_cast<const float2*>(qkv32 + (size_t)r * pitch + c);
                    const float2 y = *reinterpret_cast<const float2*>(bias + c);
                    x.x += y.x; x.y += y.y;
                }
                __half2 hi, lo;
                split(x.x, hi.x, lo.x);
                split(x.y, hi.y, lo.y);
                qf[d][i] = *reinterpret_cast<uint32_t*>(&hi);
                ql[d][i] = *reinterpret_cast<uint32_t*>(&lo);
            } else {
                qf[d][i] = (r < p.T && c < DH) ? *reinterpret_cast<const uint32_t*>(q + (size_t)r * pitch + c) : 0u;
            }
        }
    }

    float g_row[2] = { 0.0f, 0.0f };
    const float* rb_h = nullptr;
    if constexpr (HAS_REL_POS) {
        // Four lanes share a row of the tile, and so the two dot products of its gate.
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float ga = 0.0f, gb = 0.0f;
            if (rows[r] < p.T) {
                const __half* x = X + ((size_t)b * p.T + rows[r]) * D + h * DH;
                #pragma unroll
                for (int c = (lane & 3) * 4; c < DH; c += 16) {
                    const float4 xv = half4_u2_to_float4(*reinterpret_cast<const uint2*>(x + c));
                    const float4 wa = *reinterpret_cast<const float4*>(gate + c), wb = *reinterpret_cast<const float4*>(gate + DH + c);
                    ga += xv.x * wa.x + xv.y * wa.y + xv.z * wa.z + xv.w * wa.w;
                    gb += xv.x * wb.x + xv.y * wb.y + xv.z * wb.z + xv.w * wb.w;
                }
            }
            ga += __shfl_xor_sync(0xffffffffu, ga, 1);
            gb += __shfl_xor_sync(0xffffffffu, gb, 1);
            ga += __shfl_xor_sync(0xffffffffu, ga, 2);
            gb += __shfl_xor_sync(0xffffffffu, gb, 2);
            const float open = tf_sigmoidf(ga + gate[2 * DH]) * (tf_sigmoidf(gb + gate[2 * DH + 1]) * gate[2 * DH + 2 + h] - 1.0f) + 2.0f;
            g_row[r] = open * 1.4426950408889634f;
        }
        rb_h = rel_bias_1d + (size_t)h * (2 * p.T - 1);
    }

    // Keys, values and, for FP32 input, the rests of the keys.
    // FP32 values come through registers, so there is nothing to read ahead and one group in shared memory is enough.
    constexpr int SLOTS = FP32_IN ? 1 : 2;
    __shared__ __align__(16) __half room[HALVES][SLOTS][FP32_IN ? 3 : 2][BK * STRIDE];
    auto& tiles = room[half];
    // The groups of BK keys of this piece. The last ones may be past the end: they are all zeros.
    const int groups = ((T_valid + BK - 1) / BK + HALVES - 1) / HALVES, k_first = half * groups * BK, k_end = k_first + groups * BK;
    if constexpr (DH % 16 != 0) {
        for (int i = 0; i < SLOTS; ++i) {
            *reinterpret_cast<uint32_t*>(tiles[i][0] + (tid >> 2) * STRIDE + DH + pair) = 0u;
            if constexpr (FP32_IN) *reinterpret_cast<uint32_t*>(tiles[i][2] + (tid >> 2) * STRIDE + DH + pair) = 0u;
        }
    }
    const auto fetch = [&](int k0) {
        const int slot = (k0 / BK) % SLOTS;
        if constexpr (FP32_IN) {
            #pragma unroll
            for (int i = tid; i < BK * DH / 4; i += TEAM) {
                const int r = i / (DH / 4), c = (i % (DH / 4)) * 4;
                float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kv;
                if (k0 + r < T_valid) {
                    const float* src = qkv32 + (size_t)(k0 + r) * pitch + D + c;
                    kv = *reinterpret_cast<const float4*>(src);
                    vv = *reinterpret_cast<const float4*>(src + D);
                    const float4 kb = *reinterpret_cast<const float4*>(bias + D + c), vb = *reinterpret_cast<const float4*>(bias + 2 * D + c);
                    kv.x += kb.x; kv.y += kb.y; kv.z += kb.z; kv.w += kb.w;
                    vv.x += vb.x; vv.y += vb.y; vv.z += vb.z; vv.w += vb.w;
                }
                __half hi[4], lo[4];
                split(kv.x, hi[0], lo[0]); split(kv.y, hi[1], lo[1]); split(kv.z, hi[2], lo[2]); split(kv.w, hi[3], lo[3]);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    tiles[slot][0][r * STRIDE + c + e] = hi[e];
                    tiles[slot][2][r * STRIDE + c + e] = lo[e];
                }
                *reinterpret_cast<uint2*>(tiles[slot][1] + r * STRIDE + c) = float4_to_half4_u2(vv);
            }
            return;
        }
        #pragma unroll
        for (int i = tid; i < BK * VC; i += TEAM) {
            const int r = i / VC, c = (i % VC) * 8;
            const size_t src = (size_t)(k0 + r) * pitch + c;
            tf_cp_async_16_zero(tiles[slot][0] + r * STRIDE + c, k + src, k0 + r < T_valid);
            tf_cp_async_16_zero(tiles[slot][1] + r * STRIDE + c, v + src, k0 + r < T_valid);
        }
        tf_cp_async_commit();
    };
    if constexpr (!FP32_IN) fetch(k_first);
    const int k_at = (lane & 7) * STRIDE + ((lane >> 3) & 1) * 8, v_at = (lane & 15) * STRIDE;
    const float scale = p.scale * 1.4426950408889634f;
    float acc[VC][4] = {};
    float top[2] = { -INFINITY, -INFINITY }, denom[2] = { 0.0f, 0.0f };

    for (int k0 = k_first; k0 < k_end; k0 += BK) {
        const int count = min(BK, T_valid - k0);
        const __half *sK = tiles[(k0 / BK) % SLOTS][0], *sV = tiles[(k0 / BK) % SLOTS][1];
        if constexpr (FP32_IN) {
            fetch(k0);
        } else if (k0 + BK < k_end) {
            fetch(k0 + BK);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
        __syncthreads();

        float s[BK / 8][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            #pragma unroll
            for (int n = 0; n < BK / 8; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + n * 8 * STRIDE + d * 16 + k_at);
                mma_m16n8k16_f32_f16(s[n][0], s[n][1], s[n][2], s[n][3], qf[d][0], qf[d][1], qf[d][2], qf[d][3],
                                     b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
                if constexpr (FP32_IN) {
                    mma_m16n8k16_f32_f16(s[n][0], s[n][1], s[n][2], s[n][3], ql[d][0], ql[d][1], ql[d][2], ql[d][3],
                                         b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
                    tf_ldmatrix_x2(b0, b1, sK + 2 * BK * STRIDE + n * 8 * STRIDE + d * 16 + k_at);
                    mma_m16n8k16_f32_f16(s[n][0], s[n][1], s[n][2], s[n][3], qf[d][0], qf[d][1], qf[d][2], qf[d][3],
                                         b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < BK / 8; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kl = n * 8 + pair + (i & 1);
                if (kl < count) {
                    float val = s[n][i] * scale;
                    if constexpr (HAS_REL_POS) {
                        const int rr = rows[i >> 1];
                        if (rr < p.T) {
                            val = fmaf(g_row[i >> 1], rb_h[(k0 + kl) - rr + (p.T - 1)], val);
                        }
                    }
                    s[n][i] = val;
                } else {
                    s[n][i] = -INFINITY;
                }
            }
        }

        uint32_t prob[BK / 16][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < BK / 8; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz(top[r] - m) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < BK / 8; ++n) {
                const float s0 = s[n][2 * r], s1 = s[n][2 * r + 1];
                const float p0 = (s0 > -INFINITY) ? tf_ex2_ftz(s0 - top[r]) : 0.0f;
                const float p1 = (s1 > -INFINITY) ? tf_ex2_ftz(s1 - top[r]) : 0.0f;
                sum += p0 + p1;
                prob[n >> 1][(n & 1) * 2 + r] = pack_f2_h2(p0, p1);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            denom[r] += sum;
        }
        #pragma unroll
        for (int t = 0; t < BK / 16; ++t) {
            #pragma unroll
            for (int j = 0; j < VC; ++j) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, sV + t * 16 * STRIDE + j * 8 + v_at);
                mma_m16n8k16_f32_f16(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                     prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                                     acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            }
        }
        __syncthreads();
    }

    if constexpr (HALVES > 1) {
        // The same softmax over all pieces: each has its greatest score, the sum of its weights and its weighted values.
        constexpr int WORDS = 4 + 4 * VC;
        static_assert((HALVES - 1) * TEAM * WORDS * sizeof(float) <= sizeof(room), "room");
        const auto other = [&](int piece) { return reinterpret_cast<float*>(room) + (piece - 1) * TEAM * WORDS + tid; };
        if (half) {
            float* to = other(half);
            #pragma unroll
            for (int r = 0; r < 2; ++r) { to[r * TEAM] = top[r]; to[(2 + r) * TEAM] = denom[r]; }
            #pragma unroll
            for (int j = 0; j < 4 * VC; ++j) to[(4 + j) * TEAM] = acc[j >> 2][j & 3];
        }
        __syncthreads();
        if (half) return;
        #pragma unroll
        for (int piece = 1; piece < HALVES; ++piece) {
            const float* from = other(piece);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float top1 = from[r * TEAM], most = fmaxf(top[r], top1);
                const float w0 = (top[r] > -INFINITY) ? tf_ex2_ftz(top[r] - most) : 0.0f, w1 = (top1 > -INFINITY) ? tf_ex2_ftz(top1 - most) : 0.0f;
                denom[r] = denom[r] * w0 + from[(2 + r) * TEAM] * w1;
                top[r] = most;
                #pragma unroll
                for (int j = 0; j < VC; ++j)
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        acc[j][2 * r + i] = acc[j][2 * r + i] * w0 + from[(4 + 4 * j + 2 * r + i) * TEAM] * w1;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= p.T) continue;
        __half* dst = Out + ((size_t)b * p.T + rows[r]) * D + h * DH + pair;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) = pack_f2_h2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}

extern "C" __global__ void w2v_flash_attn(
    const __half* QKV, const float* rb, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<false, false>(QKV, nullptr, rb, nullptr, g, vl, Out, p);
}
// The same with 256 threads in a block, for passes with no more blocks than the card has cores.
extern "C" __global__ void w2v_flash_attn_halves(
    const __half* QKV, const float* rb, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<false, false, 2>(QKV, nullptr, rb, nullptr, g, vl, Out, p);
}
extern "C" __global__ void w2v_flash_attn_relpos(
    const __half* QKV, const float* rb, const __half* x, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<true, false>(QKV, nullptr, rb, x, g, vl, Out, p);
}
extern "C" __global__ void w2v_flash_attn_relpos_halves(
    const __half* QKV, const float* rb, const __half* x, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<true, false, 2>(QKV, nullptr, rb, x, g, vl, Out, p);
}
// Blocks of 16 and of 32 queries whose keys are in four pieces. Grid: ((T + rows - 1) / rows, H, B), Block: (rows * 8, 1, 1)
#if defined(W2V_DEEP_TILES) && W2V_HEAD_DIM % 16 == 0
#define W2V_ATTN_PIECES(ROWS) \
extern "C" __global__ void w2v_flash_attn_pieces_##ROWS( \
    const __half* QKV, const float* rb, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) { \
    w2v_flash_attn_impl<false, false, 4, ROWS, 16>(QKV, nullptr, rb, nullptr, g, vl, Out, p); } \
extern "C" __global__ void w2v_flash_attn_relpos_pieces_##ROWS( \
    const __half* QKV, const float* rb, const __half* x, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) { \
    w2v_flash_attn_impl<true, false, 4, ROWS, 16>(QKV, nullptr, rb, x, g, vl, Out, p); }
W2V_ATTN_PIECES(16)
W2V_ATTN_PIECES(32)
#undef W2V_ATTN_PIECES
#endif
// The last layer: FP32 queries, keys and values. Grid and block as above.
extern "C" __global__ void w2v_flash_attn_fp32_in(
    const float* QKV, const float* qkv_bias, const float* rb, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<false, true>(QKV, qkv_bias, rb, nullptr, g, vl, Out, p);
}
extern "C" __global__ void w2v_flash_attn_fp32_in_halves(
    const float* QKV, const float* qkv_bias, const float* rb, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<false, true, 2>(QKV, qkv_bias, rb, nullptr, g, vl, Out, p);
}
extern "C" __global__ void w2v_flash_attn_fp32_in_relpos(
    const float* QKV, const float* qkv_bias, const float* rb, const __half* x, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<true, true>(QKV, qkv_bias, rb, x, g, vl, Out, p);
}
extern "C" __global__ void w2v_flash_attn_fp32_in_relpos_halves(
    const float* QKV, const float* qkv_bias, const float* rb, const __half* x, const float* g, const int32_t* vl, __half* Out, W2VAttnParams p) {
    w2v_flash_attn_impl<true, true, 2>(QKV, qkv_bias, rb, x, g, vl, Out, p);
}
#endif

// SMEM-Tiled FP32-QKV FlashAttention for Dh == 64 (final encoder layer where Q/K outliers reach >150)
// Br = 64 query rows per block (256 threads = 4 threads/row), Bc = 32 K/V rows in SMEM (16.5 KB).
// Reduces global K/V traffic 64x vs un-tiled warp kernel while keeping full 24-bit FP32 accuracy.
// Grid: ((T + 63) / 64, H, B), Block: (256, 1, 1)
extern "C" __global__ void w2v_flash_attn_f32_dh64(
    const float* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const float* __restrict__ rel_bias_1d,
    const float* __restrict__ gate,
    const int32_t* __restrict__ valid_len,
    __half* __restrict__ Out,
    W2VAttnParams p)
{
    int tid = (int)threadIdx.x;
    int r_loc = tid >> 2;        // 0..63
    int g = tid & 3;             // 0..3 -> 4 float4 chunks = 16 floats per thread
    int d0 = g * 16;
    int q_row = (int)blockIdx.x * 64 + r_loc;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (b >= p.B || h >= p.H) return;

    int D = p.H * 64, stride = 3 * D, h_off = h * 64;
    int T_valid = valid_len ? valid_len[b] : p.T;
    size_t base = (size_t)b * p.T * stride + h_off;

    __shared__ float4 sK[32][16];
    __shared__ float4 sV[32][16];
    __shared__ float4 sKb[16];
    __shared__ float4 sVb[16];

    if (tid < 16) {
        sKb[tid] = qkv_bias ? *reinterpret_cast<const float4*>(qkv_bias + D + h_off + tid * 4)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sVb[tid] = qkv_bias ? *reinterpret_cast<const float4*>(qkv_bias + 2 * D + h_off + tid * 4)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    float4 qv[4] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f)
    };
    float4 acc[4] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f)
    };
    const float log2e = 1.4426950408889634f;
    const float q_sc = p.scale * log2e;
    if (q_row < p.T) {
        const float4* q_src = reinterpret_cast<const float4*>(QKV + base + (size_t)q_row * stride + d0);
        const float4* qb_src = qkv_bias ? reinterpret_cast<const float4*>(qkv_bias + h_off + d0) : nullptr;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 x = q_src[i];
            if (qb_src) {
                float4 bv = qb_src[i];
                x.x += bv.x; x.y += bv.y; x.z += bv.z; x.w += bv.w;
            }
            qv[i] = make_float4(x.x * q_sc, x.y * q_sc, x.z * q_sc, x.w * q_sc);
        }
    }
    float g_val = (gate && q_row < p.T) ? gate[((size_t)b * p.H + h) * p.T + q_row] * log2e : 0.0f;
    const float* rb_h = rel_bias_1d ? (rel_bias_1d + (size_t)h * (2 * p.T - 1)) : nullptr;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int k0 = 0; k0 < T_valid; k0 += 32) {
        int count = min(32, T_valid - k0);
        // 256 threads load 32 * 16 = 512 float4s -> 2 loads/thread for K and 2 for V
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int r = idx >> 4;   // 0..31
            int c4 = idx & 15;  // 0..15
            if (r < count) {
                size_t ro = base + (size_t)(k0 + r) * stride;
                float4 kv = *reinterpret_cast<const float4*>(QKV + ro + D + c4 * 4);
                float4 kb = sKb[c4];
                sK[r][c4] = make_float4(kv.x + kb.x, kv.y + kb.y, kv.z + kb.z, kv.w + kb.w);
                float4 vv = *reinterpret_cast<const float4*>(QKV + ro + 2 * D + c4 * 4);
                float4 vb = sVb[c4];
                sV[r][c4] = make_float4(vv.x + vb.x, vv.y + vb.y, vv.z + vb.z, vv.w + vb.w);
            }
        }
        __syncthreads();

        int c4_base = g * 4;
        int q_clamped = (q_row < p.T) ? q_row : (p.T - 1);
        for (int j = 0; j < count; ++j) {
            float dp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 kv = sK[j][c4_base + i];
                dp = fmaf(qv[i].x, kv.x, dp);
                dp = fmaf(qv[i].y, kv.y, dp);
                dp = fmaf(qv[i].z, kv.z, dp);
                dp = fmaf(qv[i].w, kv.w, dp);
            }
            dp += __shfl_xor_sync(0xffffffffu, dp, 1);
            dp += __shfl_xor_sync(0xffffffffu, dp, 2);
            if (rb_h) dp = fmaf(g_val, rb_h[(k0 + j) - q_clamped + (p.T - 1)], dp);
            float m_new = fmaxf(m_i, dp);
            float alpha = (m_i == -INFINITY) ? 0.0f : tf_ex2_ftz(m_i - m_new);
            float w = tf_ex2_ftz(dp - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 vv = sV[j][c4_base + i];
                acc[i].x = fmaf(w, vv.x, acc[i].x * alpha);
                acc[i].y = fmaf(w, vv.y, acc[i].y * alpha);
                acc[i].z = fmaf(w, vv.z, acc[i].z * alpha);
                acc[i].w = fmaf(w, vv.w, acc[i].w * alpha);
            }
        }
        __syncthreads();
    }

    if (q_row < p.T) {
        float inv_l = (T_valid > 0) ? (1.0f / fmaxf(l_i, 1e-20f)) : 0.0f;
        uint2* dst = reinterpret_cast<uint2*>(Out + ((size_t)b * p.T + q_row) * D + h_off + d0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[i] = float4_to_half4_u2(make_float4(
                acc[i].x * inv_l, acc[i].y * inv_l, acc[i].z * inv_l, acc[i].w * inv_l));
        }
    }
}

// High-precision FP32-QKV online FlashAttention fallback for Dh != 64 (Dh <= 256)
// 4 warps per block (1 warp per q_row), register-cached Q & accumulator.
// Grid: ((T + 3) / 4, H, B), Block: (128, 1, 1)
extern "C" __global__ void w2v_flash_attn_f32(
    const float* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const float* __restrict__ rel_bias_1d,
    const float* __restrict__ gate,
    const int32_t* __restrict__ valid_len,
    __half* __restrict__ Out,
    W2VAttnParams p)
{
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int q_row = (int)blockIdx.x * 4 + warp;
    int h = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (b >= p.B || h >= p.H || q_row >= p.T) return;

    int D = p.H * p.Dh, stride = 3 * D, h_off = h * p.Dh;
    int T_valid = valid_len ? valid_len[b] : p.T;
    size_t base = (size_t)b * p.T * stride;

    float q_reg[8] = {};
    float acc[8] = {};
    int nd = (p.Dh + 31) >> 5;
    if (nd > 8) nd = 8;
    for (int i = 0; i < nd; ++i) {
        int d = lane + i * 32;
        if (d < p.Dh) {
            float qv = QKV[base + (size_t)q_row * stride + h_off + d] + (qkv_bias ? qkv_bias[h_off + d] : 0.0f);
            q_reg[i] = qv * p.scale;
        }
    }
    float g_val = gate ? gate[((size_t)b * p.H + h) * p.T + q_row] : 0.0f;
    const float* rb_h = rel_bias_1d ? (rel_bias_1d + (size_t)h * (2 * p.T - 1)) : nullptr;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int j = 0; j < T_valid; ++j) {
        size_t ro = base + (size_t)j * stride + h_off;
        float dp = 0.0f;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) {
                float kv = QKV[ro + D + d] + (qkv_bias ? qkv_bias[D + h_off + d] : 0.0f);
                dp = fmaf(q_reg[i], kv, dp);
            }
        }
        float sc = warp_sum(dp);
        if (rb_h) sc += g_val * rb_h[j - q_row + (p.T - 1)];
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : expf(fmaxf(m_i - m_new, -80.0f));
        float w = expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int i = 0; i < nd; ++i) {
            int d = lane + i * 32;
            if (d < p.Dh) {
                float vv = QKV[ro + 2 * D + d] + (qkv_bias ? qkv_bias[2 * D + h_off + d] : 0.0f);
                acc[i] = fmaf(w, vv, acc[i] * alpha);
            }
        }
    }
    float inv_l = (T_valid > 0) ? (1.0f / fmaxf(l_i, 1e-20f)) : 0.0f;
    for (int i = 0; i < nd; ++i) {
        int d = lane + i * 32;
        if (d < p.Dh) {
            Out[((size_t)b * p.T + q_row) * D + h_off + d] = __float2half(acc[i] * inv_l);
        }
    }
}

// Generic fallback for SM < 75 or unusual Dh
extern "C" __global__ void w2v_flash_attn_generic(
    const __half* __restrict__ QKV,
    const float* __restrict__ qkv_bias,
    const float* __restrict__ rel_bias_1d,
    const float* __restrict__ gate,
    const int32_t* __restrict__ valid_len,
    __half* __restrict__ Out,
    W2VAttnParams p)
{
    int b = (int)blockIdx.z, h = (int)blockIdx.y, q_row = (int)blockIdx.x;
    if (b >= p.B || h >= p.H || q_row >= p.T) return;
    int lane = (int)threadIdx.x;
    int D = p.H * p.Dh, stride = 3 * D, h_off = h * p.Dh;
    int T_valid = valid_len ? valid_len[b] : p.T;
    size_t base = (size_t)b * p.T * stride;

    __shared__ float s_q[256], s_acc[256];
    for (int d = lane; d < p.Dh; d += 32) {
        s_q[d] = (__half2float(QKV[base + (size_t)q_row * stride + h_off + d]) + (qkv_bias ? qkv_bias[h_off + d] : 0.0f)) * p.scale;
        s_acc[d] = 0.0f;
    }
    float g_val = gate ? gate[((size_t)b * p.H + h) * p.T + q_row] : 0.0f;
    const float* rb_h = rel_bias_1d ? (rel_bias_1d + (size_t)h * (2 * p.T - 1)) : nullptr;

    float m_i = -INFINITY, l_i = 0.0f;
    for (int j = 0; j < T_valid; ++j) {
        size_t ro = base + (size_t)j * stride + h_off;
        float dp = 0.0f;
        for (int d = lane; d < p.Dh; d += 32) {
            float kv = __half2float(QKV[ro + D + d]) + (qkv_bias ? qkv_bias[D + h_off + d] : 0.0f);
            dp += s_q[d] * kv;
        }
        float sc = warp_sum(dp);
        if (rb_h) sc += g_val * rb_h[j - q_row + (p.T - 1)];
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : __expf(fmaxf(m_i - m_new, -80.0f));
        float w = __expf(fmaxf(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int d = lane; d < p.Dh; d += 32) {
            float vv = __half2float(QKV[ro + 2 * D + d]) + (qkv_bias ? qkv_bias[2 * D + h_off + d] : 0.0f);
            s_acc[d] = s_acc[d] * alpha + w * vv;
        }
    }
    float inv_l = (T_valid > 0) ? (1.0f / fmaxf(l_i, 1e-20f)) : 0.0f;
    for (int d = lane; d < p.Dh; d += 32) {
        Out[((size_t)b * p.T + q_row) * D + h_off + d] = __float2half(s_acc[d] * inv_l);
    }
}

// =========================================================================
// 5. Residual + Bias + LayerNorm (Post-LN & Pre-LN) + FFN GELU + Head Slice
// =========================================================================

// Four values of the product whose sums over parts of K lie one after the other, see w2v_fine_impl.
__device__ __forceinline__ float4 w2v_sum_of_parts(const void* sums, size_t index4, const W2VResLnParams& p) {
    const float4* from = reinterpret_cast<const float4*>(sums) + index4;
    float4 v = *from;
    for (int s = 1; s < p.parts; ++s) {
        const float4 u = from[(size_t)s * p.M * (p.D >> 2)];
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    return v;
}

// Post-LN: res = LN(res + delta_f16 + bias), write both res (FP32) and xnorm (FP16). With PARTS, delta holds partial sums.
template <bool PARTS>
__device__ __forceinline__ void w2v_res_bias_post_ln_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    W2VResLnParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const uint2* d4 = delta && !PARTS ? (reinterpret_cast<const uint2*>(delta) + base4) : nullptr;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4 = reinterpret_cast<const float4*>(ln_b);
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;

    float4 loc[4];
    float sum = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i], bv = b4[i];
        float4 dv = d4 ? half4_u2_to_float4(d4[i]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (PARTS) dv = w2v_sum_of_parts(delta, base4 + i, p);
        float4 v = make_float4(rv.x + dv.x + bv.x, rv.y + dv.y + bv.y, rv.z + dv.z + bv.z, rv.w + dv.w + bv.w);
        if (cnt < 4) loc[cnt] = v;
        else r4[i] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
    }
    __shared__ float s_buf[32], s_mean, s_inv;
    sum = warp_sum(sum);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < nw; ++j) ts += s_buf[j];
        s_mean = ts / (float)p.D;
    }
    __syncthreads();
    float mean = s_mean;
    float var_sum = 0.0f;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
        var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    var_sum = warp_sum(var_sum);
    if ((tid & 31) == 0) s_buf[wid] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nw; ++j) tv += s_buf[j];
        s_inv = rsqrtf(tv / (float)p.D + p.eps);
    }
    __syncthreads();
    float inv = s_inv;
    idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 ww = w4[i], lb = lb4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x + lb.x,
            (v.y - mean) * inv * ww.y + lb.y,
            (v.z - mean) * inv * ww.z + lb.z,
            (v.w - mean) * inv * ww.w + lb.w);
        r4[i] = o;
        if (p.do_ln) y4[i] = float4_to_half4_u2(o);
    }
}

extern "C" __global__ void w2v_res_bias_post_ln(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) {
    w2v_res_bias_post_ln_impl<false>(res, delta, bias, ln_w, ln_b, xnorm, p);
}
extern "C" __global__ void w2v_res_bias_post_ln_parts(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) {
    w2v_res_bias_post_ln_impl<true>(res, delta, bias, ln_w, ln_b, xnorm, p);
}

// Pre-LN: res += delta_f16 + bias; if (do_ln) xnorm = LN(res) (res stays un-normalized!)
extern "C" __global__ void w2v_res_bias_pre_ln(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    W2VResLnParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x, tpg = (int)blockDim.x;
    int D4 = p.D >> 2;
    size_t base4 = ((size_t)row * p.D) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const uint2* d4 = delta ? (reinterpret_cast<const uint2*>(delta) + base4) : nullptr;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    float4 loc[4];
    float sum = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i], bv = b4[i];
        float4 dv = d4 ? half4_u2_to_float4(d4[i]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v = make_float4(rv.x + dv.x + bv.x, rv.y + dv.y + bv.y, rv.z + dv.z + bv.z, rv.w + dv.w + bv.w);
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        if (p.do_ln) sum += v.x + v.y + v.z + v.w;
    }
    if (!p.do_ln) return;
    __shared__ float s_buf[32], s_mean, s_inv;
    sum = warp_sum(sum);
    int wid = tid >> 5, nw = tpg >> 5;
    if ((tid & 31) == 0) s_buf[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f;
        for (int j = 0; j < nw; ++j) ts += s_buf[j];
        s_mean = ts / (float)p.D;
    }
    __syncthreads();
    float mean = s_mean;
    float var_sum = 0.0f;
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
        var_sum += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    var_sum = warp_sum(var_sum);
    if ((tid & 31) == 0) s_buf[wid] = var_sum;
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nw; ++j) tv += s_buf[j];
        s_inv = rsqrtf(tv / (float)p.D + p.eps);
    }
    __syncthreads();
    float inv = s_inv;
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4 = reinterpret_cast<const float4*>(ln_b);
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 ww = w4[i], lb = lb4[i];
        float4 o = make_float4(
            (v.x - mean) * inv * ww.x + lb.x,
            (v.y - mean) * inv * ww.y + lb.y,
            (v.z - mean) * inv * ww.z + lb.z,
            (v.w - mean) * inv * ww.w + lb.w);
        y4[i] = float4_to_half4_u2(o);
    }
}

extern "C" __global__ void w2v_bias_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ b,
    __half* __restrict__ y,
    BiasActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    float4 bv = b ? *reinterpret_cast<const float4*>(b + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        float4 v = *reinterpret_cast<const float4*>(x + (size_t)m * p.N + c4);
        *reinterpret_cast<uint2*>(y + (size_t)m * p.N + c4) = float4_to_half4_u2(make_float4(
            v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w));
    }
}

extern "C" __global__ void w2v_bias_gelu_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ b,
    __half* __restrict__ y,
    BiasActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    float4 bv = b ? *reinterpret_cast<const float4*>(b + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        float4 v = *reinterpret_cast<const float4*>(x + (size_t)m * p.N + c4);
        *reinterpret_cast<uint2*>(y + (size_t)m * p.N + c4) = float4_to_half4_u2(make_float4(
            tf_geluf(v.x + bv.x), tf_geluf(v.y + bv.y), tf_geluf(v.z + bv.z), tf_geluf(v.w + bv.w)));
    }
}

extern "C" __global__ void w2v_bias_gelu_f16(__half* __restrict__ x, const float* __restrict__ b, BiasActParams p) {
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    float4 bv = b ? *reinterpret_cast<const float4*>(b + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * p.N + c4);
        float4 v = half4_u2_to_float4(*ptr);
        *ptr = float4_to_half4_u2(make_float4(
            tf_geluf(v.x + bv.x), tf_geluf(v.y + bv.y), tf_geluf(v.z + bv.z), tf_geluf(v.w + bv.w)));
    }
}

// Fast 2-pass exact FP32 Residual + Bias + LayerNorm (NW warps/row, 2 float4/thread, 0 idle threads, 0 spills)
// D=768 -> NW=3 (96 threads, 0 idle); D=1024 -> NW=4 (128 threads, 0 idle).
template <int D_FIXED, int NW, bool IS_PRE_LN, int PARTS = 0>
__device__ __forceinline__ void w2v_res_bias_ln_fast_impl(
    float* __restrict__ res,
    const __half* __restrict__ delta,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ xnorm,
    W2VResLnParams p)
{
    const int row = (int)blockIdx.x;
    if (row >= p.M) return;
    constexpr int TPG = NW * 32;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t base4 = ((size_t)row * D_FIXED) >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + base4;
    const uint2* d4 = delta && !p.parts ? (reinterpret_cast<const uint2*>(delta) + base4) : nullptr;
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    const int i0 = tid;
    const int i1 = tid + TPG;
    float4 rv0 = r4[i0], bv0 = b4[i0];
    float4 rv1 = r4[i1], bv1 = b4[i1];
    // Read with the row, though they are needed after its variance: a row takes little longer than one trip to L2.
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* lb4 = reinterpret_cast<const float4*>(ln_b);
    const float4 ww0 = w4[i0], lb0 = lb4[i0];
    const float4 ww1 = w4[i1], lb1 = lb4[i1];
    float4 dv0 = d4 ? half4_u2_to_float4(d4[i0]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 dv1 = d4 ? half4_u2_to_float4(d4[i1]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (PARTS > 0) {
        // All parts are asked for before the first is added, so the row waits for L2 once.
        const float4* const from = reinterpret_cast<const float4*>(delta) + base4;
        const size_t step4 = (size_t)p.M * (D_FIXED >> 2);
        float4 u0[PARTS], u1[PARTS];
        #pragma unroll
        for (int s = 0; s < PARTS; ++s) { u0[s] = from[i0 + s * step4]; u1[s] = from[i1 + s * step4]; }
        dv0 = u0[0];
        dv1 = u1[0];
        #pragma unroll
        for (int s = 1; s < PARTS; ++s) {
            dv0.x += u0[s].x; dv0.y += u0[s].y; dv0.z += u0[s].z; dv0.w += u0[s].w;
            dv1.x += u1[s].x; dv1.y += u1[s].y; dv1.z += u1[s].z; dv1.w += u1[s].w;
        }
    } else if (p.parts) {
        dv0 = w2v_sum_of_parts(delta, base4 + i0, p);
        dv1 = w2v_sum_of_parts(delta, base4 + i1, p);
    }
    float4 v0 = make_float4(rv0.x + dv0.x + bv0.x, rv0.y + dv0.y + bv0.y, rv0.z + dv0.z + bv0.z, rv0.w + dv0.w + bv0.w);
    float4 v1 = make_float4(rv1.x + dv1.x + bv1.x, rv1.y + dv1.y + bv1.y, rv1.z + dv1.z + bv1.z, rv1.w + dv1.w + bv1.w);
    if constexpr (IS_PRE_LN) {
        r4[i0] = v0;
        r4[i1] = v1;
        if (!p.do_ln) return;
    }

    __shared__ float s_buf[NW];
    float sum = warp_sum((v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w));
    if (lane == 0) s_buf[wid] = sum;
    __syncthreads();
    float ts = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) ts += s_buf[w];
    const float mean = ts * (1.0f / (float)D_FIXED);

    float dx0 = v0.x - mean, dy0 = v0.y - mean, dz0 = v0.z - mean, dw0 = v0.w - mean;
    float dx1 = v1.x - mean, dy1 = v1.y - mean, dz1 = v1.z - mean, dw1 = v1.w - mean;
    float var_sum = warp_sum((dx0 * dx0 + dy0 * dy0 + dz0 * dz0 + dw0 * dw0)
                           + (dx1 * dx1 + dy1 * dy1 + dz1 * dz1 + dw1 * dw1));
    __syncthreads();
    if (lane == 0) s_buf[wid] = var_sum;
    __syncthreads();
    float tv = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) tv += s_buf[w];
    const float inv = rsqrtf(tv * (1.0f / (float)D_FIXED) + p.eps);

    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + base4;
    float4 o0 = make_float4(
        dx0 * inv * ww0.x + lb0.x,
        dy0 * inv * ww0.y + lb0.y,
        dz0 * inv * ww0.z + lb0.z,
        dw0 * inv * ww0.w + lb0.w);
    float4 o1 = make_float4(
        dx1 * inv * ww1.x + lb1.x,
        dy1 * inv * ww1.y + lb1.y,
        dz1 * inv * ww1.z + lb1.z,
        dw1 * inv * ww1.w + lb1.w);
    if constexpr (!IS_PRE_LN) {
        r4[i0] = o0;
        r4[i1] = o1;
    }
    if (IS_PRE_LN || p.do_ln) {
        y4[i0] = float4_to_half4_u2(o0);
        y4[i1] = float4_to_half4_u2(o1);
    }
}

extern "C" __global__ void w2v_res_bias_pre_ln_d768(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) {
    w2v_res_bias_ln_fast_impl<768, 3, true>(res, delta, bias, ln_w, ln_b, xnorm, p);
}
extern "C" __global__ void w2v_res_bias_pre_ln_d1024(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) {
    w2v_res_bias_ln_fast_impl<1024, 4, true>(res, delta, bias, ln_w, ln_b, xnorm, p);
}
extern "C" __global__ void w2v_res_bias_post_ln_d768(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) {
    w2v_res_bias_ln_fast_impl<768, 3, false>(res, delta, bias, ln_w, ln_b, xnorm, p);
}
extern "C" __global__ void w2v_res_bias_post_ln_d1024(
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) {
    w2v_res_bias_ln_fast_impl<1024, 4, false>(res, delta, bias, ln_w, ln_b, xnorm, p);
}

// The same with the number of parts known to the compiler: up to a quarter less time, and the same bits.
#ifdef W2V_PARTS_DIM
#define W2V_RES_PARTS(PARTS) \
extern "C" __global__ void w2v_res_bias_ln_parts_##PARTS( \
    float* res, const __half* delta, const float* bias, const float* ln_w, const float* ln_b, __half* xnorm, W2VResLnParams p) { \
    w2v_res_bias_ln_fast_impl<W2V_PARTS_DIM, W2V_PARTS_DIM / 256, W2V_PARTS_PRE_LN, PARTS>(res, delta, bias, ln_w, ln_b, xnorm, p); }
W2V_RES_PARTS(1)
W2V_RES_PARTS(2)
W2V_RES_PARTS(3)
W2V_RES_PARTS(4)
W2V_RES_PARTS(5)
W2V_RES_PARTS(6)
W2V_RES_PARTS(7)
W2V_RES_PARTS(8)
#undef W2V_RES_PARTS
#endif

// Fast 2D vectorized (8 halfs = 16B per thread, zero integer division) in-place FP32-bias + exact erf-GELU (N % 8 == 0)
extern "C" __global__ void w2v_bias_gelu_f16_v8(
    __half* __restrict__ x, const float* __restrict__ b, BiasActParams p)
{
    int c8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n8 = p.N >> 3;
    if (c8 >= n8) return;
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4 bv0 = b4[c8 * 2];
    float4 bv1 = b4[c8 * 2 + 1];
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int m = (int)blockIdx.y; m < p.M; m += (int)gridDim.y) {
        size_t idx = (size_t)m * n8 + c8;
        uint4 u = x8[idx];
        float4 a = half4_u2_to_float4(make_uint2(u.x, u.y));
        float4 d = half4_u2_to_float4(make_uint2(u.z, u.w));
        uint2 oa = float4_to_half4_u2(make_float4(
            w2v_geluf(a.x + bv0.x), w2v_geluf(a.y + bv0.y), w2v_geluf(a.z + bv0.z), w2v_geluf(a.w + bv0.w)));
        uint2 ob = float4_to_half4_u2(make_float4(
            w2v_geluf(d.x + bv1.x), w2v_geluf(d.y + bv1.y), w2v_geluf(d.z + bv1.z), w2v_geluf(d.w + bv1.w)));
        x8[idx] = make_uint4(oa.x, oa.y, ob.x, ob.y);
    }
}

// Fast 1D vectorized (8 halfs = 16B per thread) in-place exact erf-GELU on FP16 tensor (N % 8 == 0)
extern "C" __global__ void w2v_gelu_inplace_f16(__half* __restrict__ x, BiasActParams p) {
    size_t total8 = ((size_t)p.M * (size_t)p.N) >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total8;
         idx += (size_t)gridDim.x * blockDim.x) {
        uint4 u = x8[idx];
        float4 a = half4_u2_to_float4(make_uint2(u.x, u.y));
        float4 b = half4_u2_to_float4(make_uint2(u.z, u.w));
        uint2 oa = float4_to_half4_u2(make_float4(w2v_geluf(a.x), w2v_geluf(a.y), w2v_geluf(a.z), w2v_geluf(a.w)));
        uint2 ob = float4_to_half4_u2(make_float4(w2v_geluf(b.x), w2v_geluf(b.y), w2v_geluf(b.z), w2v_geluf(b.w)));
        x8[idx] = make_uint4(oa.x, oa.y, ob.x, ob.y);
    }
}

extern "C" __global__ void w2v_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, BiasActParams p) {
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= p.N) return;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        float4 v = *reinterpret_cast<const float4*>(src + (size_t)m * p.N + c4);
        *reinterpret_cast<uint2*>(dst + (size_t)m * p.N + c4) = float4_to_half4_u2(v);
    }
}

extern "C" __global__ void w2v_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, BiasActParams p) {
    size_t total = (size_t)p.M * (size_t)p.N;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        dst[idx] = __half2float(src[idx]);
    }
}

// The input of a model in FP16 was rounded from FP32 values, which `full` may hold. A row counts only if every one of
// its samples rounds to the caller's: `other` gets the number of this call for a row with another sample.
// Grid: ((B * L + 2047) / 2048, 1, 1) or less, Block: (256, 1, 1)
extern "C" __global__ void w2v_input_compare(const __half* __restrict__ x, const float* __restrict__ full, int* __restrict__ other,
                                             int B, int L, int call) {
    const uint16_t* bits = reinterpret_cast<const uint16_t*>(x);
    const int64_t total = (int64_t)B * L;
    for (int64_t first = ((int64_t)blockIdx.x * 256 + threadIdx.x) * 8; first < total; first += (int64_t)gridDim.x * 2048) {
        const int64_t end = min(first + 8, total);
        for (int64_t i = first; i < end; ++i)
            if (__half_as_ushort(__float2half_rn(full[i])) != bits[i]) other[i / L] = call;
    }
}

// The FP32 input of the first convolution: the values of `full` in the rows that passed, the caller's in the others.
// `to` may be `full`.
extern "C" __global__ void w2v_input_widen(const __half* __restrict__ x, const float* full, const int* __restrict__ other,
                                           int B, int L, int call, float* to) {
    const int64_t total = (int64_t)B * L;
    for (int64_t first = ((int64_t)blockIdx.x * 256 + threadIdx.x) * 8; first < total; first += (int64_t)gridDim.x * 2048) {
        const int64_t end = min(first + 8, total);
        int64_t row_end = first / L * L + L;
        bool same = other[first / L] != call;
        for (int64_t i = first; i < end; ++i) {
            if (i == row_end) {
                same = other[i / L] != call;
                row_end += L;
            }
            to[i] = same ? full[i] : __half2float(x[i]);
        }
    }
}

// (x - mean) / divisor for each wave, with the bits of the same steps on the host: both operations round to the nearest.
// Grid: ((B * L + 2047) / 2048, 1, 1) or less, Block: (256, 1, 1)
struct W2VWaveScales { float mean[64], divisor[64]; };
extern "C" __global__ void w2v_scale_waves(const float* __restrict__ x, float* __restrict__ to, int B, int L, W2VWaveScales scales) {
    const int64_t total = (int64_t)B * L;
    for (int64_t first = ((int64_t)blockIdx.x * 256 + threadIdx.x) * 8; first < total; first += (int64_t)gridDim.x * 2048) {
        const int64_t end = min(first + 8, total);
        for (int64_t i = first; i < end; ++i) {
            const int row = (int)(i / L);
            to[i] = __fdiv_rn(__fsub_rn(x[i], scales.mean[row]), scales.divisor[row]);
        }
    }
}

// The mean and the divisor of a wave on the card, with the bits of NumPy on the host. Its sum of many values is a binary tree of blocks of up to
// 128 values, each with eight running sums. `leaves` holds the start and the size of the blocks at the places of a full tree. A place without a
// block adds -0, which changes no sum. A block of threads adds up 64 places, one thread for a running sum, and writes a part of the sum.
// The parts are the next levels of the tree, or `in_order` those pieces of a long wave that some versions of NumPy add one after the other.
struct W2VWaveSums { int B, L, parts, in_order; };

// The sum over the 512 threads of a block in the order of the tree, with groups of `known` threads that have their sum already.
__device__ __forceinline__ float w2v_tree_sum(float v, int known) {
    __shared__ float sWarp[16];
    if (known <= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if (known <= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    if (known <= 4) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sWarp[threadIdx.x >> 5] = v;
    __syncthreads();
    float a[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = sWarp[i];
    #pragma unroll
    for (int n = 8; n > 0; n >>= 1)
        #pragma unroll
        for (int i = 0; i < n; ++i) a[i] = __fadd_rn(a[2 * i], a[2 * i + 1]);
    return a[0];
}

__device__ __forceinline__ float w2v_sum_of_wave(const float* __restrict__ sums, const W2VWaveSums& p) {
    if (!p.in_order) return w2v_tree_sum((int)threadIdx.x < p.parts ? sums[threadIdx.x] : -0.0f, 1);
    float sum = sums[0];
    for (int i = 1; i < p.parts; ++i) sum = __fadd_rn(sum, sums[i]);
    return sum;
}

template <bool SQUARES>
__device__ __forceinline__ void w2v_wave_sums_impl(const float* __restrict__ x, const int2* __restrict__ leaves, float* __restrict__ sums, const W2VWaveSums& p) {
    const int part = blockIdx.x, wave = blockIdx.y, lane = threadIdx.x & 7;
    float* const plain = sums + (size_t)wave * p.parts;
    const float mean = SQUARES ? (float)((double)w2v_sum_of_wave(plain, p) / (double)p.L) : 0.0f;
    const int2 leaf = leaves[part * 64 + (threadIdx.x >> 3)];
    const float* const from = x + (size_t)wave * p.L + leaf.x;
    const auto value = [&](int i) {
        const float v = from[i];
        if (!SQUARES) return v;
        const float d = __fsub_rn(v, mean);
        return __fmul_rn(d, d);
    };
    float sum = -0.0f;
    for (int i = 0; i + 8 <= leaf.y; i += 8) sum = __fadd_rn(sum, value(i + lane));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
    if (leaf.y > 0 && leaf.y < 8) sum = 0.0f;
    for (int i = leaf.y & ~7; i < leaf.y; ++i) sum = __fadd_rn(sum, value(i));
    sum = w2v_tree_sum(sum, 8);
    if (threadIdx.x == 0) (SQUARES ? plain + (size_t)p.B * p.parts : plain)[part] = sum;
}

// Grid: (parts, B, 1), Block: (512, 1, 1). sums [2, B, parts]: those of the values, and those of the squares of the values less their mean.
extern "C" __global__ void w2v_wave_sums(const float* x, const int2* leaves, float* sums, W2VWaveSums p) { w2v_wave_sums_impl<false>(x, leaves, sums, p); }
extern "C" __global__ void w2v_wave_squares(const float* x, const int2* leaves, float* sums, W2VWaveSums p) { w2v_wave_sums_impl<true>(x, leaves, sums, p); }

// w2v_scale_waves with those sums. Grid: ((L + 4095) / 4096, B, 1), Block: (512, 1, 1)
extern "C" __global__ void w2v_scale_summed_waves(const float* __restrict__ x, const float* __restrict__ sums, float* __restrict__ to, W2VWaveSums p) {
    const float* const plain = sums + (size_t)blockIdx.y * p.parts;
    const float mean = (float)((double)w2v_sum_of_wave(plain, p) / (double)p.L);
    const float squares = w2v_sum_of_wave(plain + (size_t)p.B * p.parts, p);
    const float divisor = __fsqrt_rn(__fadd_rn((float)((double)squares / (double)p.L), 1e-7f));
    const size_t at = (size_t)blockIdx.y * p.L;
    const int first = (int)(blockIdx.x * 512 + threadIdx.x) * 8, end = min(first + 8, p.L);
    for (int i = first; i < end; ++i) to[at + i] = __fdiv_rn(__fsub_rn(x[at + i], mean), divisor);
}

__device__ __forceinline__ float w2v_sum_of_scores(const float* src, int m, int n, const SliceBiasParams& p) {
    float v = src[(size_t)m * p.N_pad + n];
    for (int s = 1; s < p.parts; ++s) v += src[((size_t)s * p.M + m) * p.N_pad + n];
    return v;
}

extern "C" __global__ void w2v_slice_bias_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    SliceBiasParams p)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= p.N) return;
    float bval = p.has_bias ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        float v = w2v_sum_of_scores(src, m, n, p) + bval;
        dst[(size_t)m * p.N + n] = v;
    }
}

extern "C" __global__ void w2v_slice_bias_f32_to_f16(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    __half* __restrict__ dst,
    SliceBiasParams p)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= p.N) return;
    float bval = p.has_bias ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        float v = w2v_sum_of_scores(src, m, n, p) + bval;
        dst[(size_t)m * p.N + n] = __float2half(v);
    }
}

// The mean of every column of x [M, D] goes to `mean`, and what a norm with the bias ln_b has to add so that its columns
// have no mean goes to `moved`. Grid: (ceil(D / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void w2v_centre_mean(const __half* __restrict__ x, const float* __restrict__ ln_b, float* __restrict__ mean, float* __restrict__ moved, int M, int D) {
    for (int d = (int)(blockIdx.x * blockDim.x + threadIdx.x); d < D; d += (int)(gridDim.x * blockDim.x)) {
        double sum = 0.0;
        for (int r = 0; r < M; ++r) sum += (double)__half2float(x[(size_t)r * D + d]);
        mean[d] = (float)(sum / M);
        moved[d] = (float)((double)ln_b[d] - (double)mean[d]);
    }
}
// The bias [3 * D] of queries, keys and values, one third each, whose keys have no mean. With `whole` the product W [3 * D, D] reads x - mean
// and the bias gives W mean back, but not to the keys. Grid: (ceil(3 * D / 256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ void w2v_centre_bias(const __half* __restrict__ W, const float* __restrict__ mean, const float* __restrict__ b, float* __restrict__ out, int D, int whole) {
    for (int n = (int)(blockIdx.x * blockDim.x + threadIdx.x); n < 3 * D; n += (int)(gridDim.x * blockDim.x)) {
        double sum = 0.0;
        for (int k = 0; k < D; ++k) sum += (double)__half2float(W[(size_t)n * D + k]) * (double)mean[k];
        const bool key = n >= D && n < 2 * D;
        out[n] = whole ? (key ? 0.0f : (float)((double)b[n] + sum)) : key ? (float)-sum : b[n];
    }
}

// =========================================================================
// Products of 129 to 256 rows, with their bias and GELU, whose blocks fill the cores in one round
//    A 128-row tile times a width that the engine picks by the number of cores: 4096 columns in tiles of 144 are 58 blocks, one for each
//    core of an L4, where the 128 blocks of the library need three rounds. The bias is added in FP32; inside a library
//    product it costs a third of the time of the product. Four warps share a tile in 2 x 2; 64 steps of K are read at a time.
//    Shared memory is given at launch: w2v_tile_bytes in the engine must match STAGE and the sums below.
//    Grid: (rows / 128, N / BN, 1), Block: (128, 1, 1)
// =========================================================================
#if TF_HAS_MMA_SM80
template <int BN, bool GELU>
__device__ __forceinline__ void w2v_tile_impl(const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias,
                                              __half* __restrict__ C, int M, int N, int K)
{
    constexpr int BM = 128, BK = 64, ST = BN <= 80 ? 3 : 2, WN = BN / 16, MI = 4, STAGE = (BM + BN) * BK;
    static_assert(BN % 16 == 0 && BN <= 144, "tile width");
    extern __shared__ __align__(16) __half sT[];
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, steps = K / BK;
    const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN, wm = (wid >> 1) * 64, wn = (wid & 1) * WN * 8;
    const int lr = tid >> 3, lc = tid & 7;
    const auto load = [&](int s) {
        if (s < steps) {
            __half* d = sT + (s % ST) * STAGE;
            #pragma unroll
            for (int p = 0; p < BM / 16; ++p) {
                const int r = lr + p * 16;
                const bool ok = m0 + r < M;
                tf_cp_async_16_zero(d + r * BK + ((lc ^ (r & 7)) << 3), A + (size_t)(ok ? m0 + r : 0) * K + s * BK + (lc << 3), ok);
            }
            #pragma unroll
            for (int p = 0; p < BN / 16; ++p) {
                const int r = lr + p * 16;
                const bool ok = n0 + r < N;
                tf_cp_async_16_zero(d + BM * BK + r * BK + ((lc ^ (r & 7)) << 3), W + (size_t)(ok ? n0 + r : 0) * K + s * BK + (lc << 3), ok);
            }
        }
        tf_cp_async_commit();
    };
    float acc[MI][WN][4] = {};
    const int ar = lane & 15, ah = lane >> 4, br = lane & 7, bh = (lane >> 3) & 1;
    #pragma unroll
    for (int s = 0; s < ST - 1; ++s) load(s);
    for (int s = 0; s < steps; ++s) {
        // The stage read below is complete, and every warp has left the stage that the next load fills.
        tf_cp_async_wait_group<ST - 2>();
        __syncthreads();
        load(s + ST - 1);
        const __half* pA = sT + (s % ST) * STAGE;
        const __half* pB = pA + BM * BK;
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            uint32_t a[MI][4];
            #pragma unroll
            for (int i = 0; i < MI; ++i) {
                const int r = wm + i * 16 + ar;
                tf_ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3], pA + r * BK + (((k * 2 + ah) ^ (r & 7)) << 3));
            }
            #pragma unroll
            for (int j = 0; j < WN; ++j) {
                const int r = wn + j * 8 + br;
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, pB + r * BK + (((k * 2 + bh) ^ (r & 7)) << 3));
                #pragma unroll
                for (int i = 0; i < MI; ++i)
                    mma_m16n8k16_f32_f16(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3], a[i][0], a[i][1], a[i][2], a[i][3],
                                         b0, b1, acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
            }
        }
    }
    __syncthreads();
    // The sums go through shared memory, so that one short loop finishes the tile and writes whole rows.
    float* sums = reinterpret_cast<float*>(sT);
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int j = 0; j < WN; ++j)
        #pragma unroll
        for (int i = 0; i < MI * 2; ++i)
            *reinterpret_cast<float2*>(sums + (wm + i * 8 + g) * BN + wn + j * 8 + t * 2) =
                make_float2(acc[i >> 1][j][(i & 1) * 2], acc[i >> 1][j][(i & 1) * 2 + 1]);
    __syncthreads();
    for (int e = tid; e < BM * BN / 4; e += 128) {
        const int r = m0 + e / (BN / 4), c = n0 + (e % (BN / 4)) * 4;
        if (r >= M || c >= N) continue;
        float4 v = reinterpret_cast<const float4*>(sums)[e];
        const float4 b = *reinterpret_cast<const float4*>(bias + c);
        v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
        if constexpr (GELU) { v.x = w2v_geluf(v.x); v.y = w2v_geluf(v.y); v.z = w2v_geluf(v.z); v.w = w2v_geluf(v.w); }
        *reinterpret_cast<uint2*>(C + (size_t)r * N + c) = float4_to_half4_u2(v);
    }
}
#define W2V_TILE(BN) \
extern "C" __global__ __launch_bounds__(128, 1) void w2v_tile_bias_##BN(const __half* __restrict__ A, const __half* __restrict__ W, \
    const float* __restrict__ bias, __half* __restrict__ C, int M, int N, int K) { w2v_tile_impl<BN, false>(A, W, bias, C, M, N, K); } \
extern "C" __global__ __launch_bounds__(128, 1) void w2v_tile_bias_gelu_##BN(const __half* __restrict__ A, const __half* __restrict__ W, \
    const float* __restrict__ bias, __half* __restrict__ C, int M, int N, int K) { w2v_tile_impl<BN, true>(A, W, bias, C, M, N, K); }
W2V_TILE(64)
W2V_TILE(80)
W2V_TILE(112)
W2V_TILE(144)
#undef W2V_TILE

// Small tiles for cards whose tensor cores run at half rate, so that they are the limit and not the loads. A tile of
// 64 rows reads K in stages of 32 steps, which leaves room for three blocks on a core: while the warps of one wait for
// memory, others have work. K may be cut into S parts where a product has fewer tiles than the card has cores.
//    A: [M, K] whose rows start `pitch` values apart, so the windows of a convolution can overlap.
//    OUT 0, 1: C = A * W + bias in FP16, 1 with GELU. OUT 2: the sums of each part in FP32, C [S, M, N], without the
//    bias. OUT 3: C += A * W in FP32.
//    Grid: (rows of a band / BM, N / BN, bands * S), see launch_fine. Block: (128, 1, 1)
template <int BN, int OUT, int BM, int ST>
__device__ __forceinline__ void w2v_fine_impl(__half* sT, const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias,
                                              void* __restrict__ C, int M, int N, int K, int pitch, int S)
{
    constexpr int BK = 32, RN = BM / 32, WN = BN / 16, STAGE = (BM + BN) * BK, LOADS = 32;
    static_assert(BN % 16 == 0 && (BM == 32 || BM == 64) && BM * BN * sizeof(float) <= ST * STAGE * sizeof(__half), "tile");
    __shared__ __align__(16) float sBias[BN];
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int part = (int)blockIdx.z % S, band = (int)blockIdx.z / S;
    const int m0 = (band * (int)gridDim.x + (int)blockIdx.x) * BM, n0 = (int)blockIdx.y * BN;
    if (m0 >= M) return;
    const int total = K / BK, first = total * part / S, steps = total * (part + 1) / S - first;
    // Tiles next to each other start at different steps, so that they do not all read the same activations at once.
    const int wm = (wid >> 1) * (BM / 2), wn = (wid & 1) * WN * 8, turn = (int)blockIdx.y % steps;
    A += first * BK;
    W += first * BK;
    if (OUT <= 1) {
        if (bias != nullptr) {
            if (tid < BN / 4) tf_cp_async_16_zero(reinterpret_cast<__half*>(sBias + tid * 4), reinterpret_cast<const __half*>(bias + (n0 + tid * 4 < N ? n0 + tid * 4 : 0)), n0 + tid * 4 < N);
        } else if (tid < BN) {
            sBias[tid] = 0.0f;
        }
    }
    const int lr = tid / 4, lc = tid % 4;  // a thread loads 8 values of every 32nd row
    const auto bank = [](int r) { return (r >> 1) & 3; };
    const auto load = [&](int s) {
        if (s < steps) {
            __half* d = sT + (s % ST) * STAGE;
            const int q = s + turn < steps ? s + turn : s + turn - steps;
            #pragma unroll
            for (int p = 0; p < BM / LOADS; ++p) {
                const int r = lr + p * LOADS;
                const bool ok = m0 + r < M;
                tf_cp_async_16_zero(d + r * BK + ((lc ^ bank(r)) << 3), A + (size_t)(ok ? m0 + r : 0) * pitch + q * BK + (lc << 3), ok);
            }
            #pragma unroll
            for (int p = 0; p < (BN + LOADS - 1) / LOADS; ++p) {
                const int r = lr + p * LOADS;
                if (r >= BN) break;
                const bool ok = n0 + r < N;
                tf_cp_async_16_zero(d + BM * BK + r * BK + ((lc ^ bank(r)) << 3), W + (size_t)(ok ? n0 + r : 0) * K + q * BK + (lc << 3), ok);
            }
        }
        tf_cp_async_commit();
    };
    float acc[RN][WN][4] = {};
    const auto mma = [&](int i, int j, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
        float (&c)[4] = acc[i][j];
        mma_m16n8k16_f32_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]);
    };
    const int ar = lane & 15, ah = lane >> 4, br = lane & 7, bh = (lane >> 3) & 1;
    #pragma unroll 1
    for (int s = 0; s < ST - 1; ++s) load(s);
    #pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_group<ST - 2>();
        __syncthreads();
        load(s + ST - 1);
        const __half* pA = sT + (s % ST) * STAGE;
        const __half* pB = pA + BM * BK;
        #pragma unroll
        for (int k = 0; k < BK / 16; ++k) {
            uint32_t a[RN][4], b[4];
            #pragma unroll
            for (int i = 0; i < RN; ++i) {
                const int r = wm + i * 16 + ar;
                tf_ldmatrix_x4(a[i][0], a[i][1], a[i][2], a[i][3], pA + r * BK + (((k * 2 + ah) ^ bank(r)) << 3));
            }
            #pragma unroll
            for (int j = 0; j + 1 < WN; j += 2) {  // one wide load for 16 columns
                const int r = wn + (j + ah) * 8 + br;
                tf_ldmatrix_x4(b[0], b[1], b[2], b[3], pB + r * BK + (((k * 2 + bh) ^ bank(r)) << 3));
                #pragma unroll
                for (int i = 0; i < RN; ++i) mma(i, j, a[i], b[0], b[1]);
                #pragma unroll
                for (int i = 0; i < RN; ++i) mma(i, j + 1, a[i], b[2], b[3]);
            }
            if constexpr (WN & 1) {
                const int r = wn + (WN - 1) * 8 + br;
                tf_ldmatrix_x2(b[0], b[1], pB + r * BK + (((k * 2 + bh) ^ bank(r)) << 3));
                #pragma unroll
                for (int i = 0; i < RN; ++i) mma(i, WN - 1, a[i], b[0], b[1]);
            }
        }
    }
    tf_cp_async_wait_group<0>();
    __syncthreads();
    // The sums go through shared memory, so that one short loop finishes the tile and writes whole rows.
    float* sums = reinterpret_cast<float*>(sT);
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int j = 0; j < WN; ++j)
        #pragma unroll
        for (int i = 0; i < 2 * RN; ++i)
            *reinterpret_cast<float2*>(sums + (wm + i * 8 + g) * BN + wn + j * 8 + t * 2) =
                make_float2(acc[i >> 1][j][(i & 1) * 2], acc[i >> 1][j][(i & 1) * 2 + 1]);
    __syncthreads();
    for (int e = tid; e < BM * BN / 4; e += 128) {
        const int r = m0 + e / (BN / 4), c = n0 + (e % (BN / 4)) * 4;
        if (r >= M || c >= N) continue;
        float4 v = reinterpret_cast<const float4*>(sums)[e];
        if constexpr (OUT == 2) {
            *reinterpret_cast<float4*>((float*)C + ((size_t)part * M + r) * N + c) = v;
        } else if constexpr (OUT == 3) {
            float4* to = reinterpret_cast<float4*>((float*)C + (size_t)r * N + c);
            const float4 old = *to;
            *to = make_float4(old.x + v.x, old.y + v.y, old.z + v.z, old.w + v.w);
        } else {
            const float4 b = reinterpret_cast<const float4*>(sBias)[e % (BN / 4)];
            v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
            if constexpr (OUT == 1) { v.x = w2v_geluf(v.x); v.y = w2v_geluf(v.y); v.z = w2v_geluf(v.z); v.w = w2v_geluf(v.w); }
            *reinterpret_cast<uint2*>((__half*)C + (size_t)r * N + c) = float4_to_half4_u2(v);
        }
    }
}
#define W2V_FINE(NAME, BN, OUT, BM) \
extern "C" __global__ __launch_bounds__(128, 3) void NAME(const __half* __restrict__ A, const __half* __restrict__ W, \
    const float* __restrict__ bias, void* __restrict__ C, int M, int N, int K, int pitch, int S) { \
    __shared__ __align__(16) __half sT[3 * (BM + BN) * 32]; \
    w2v_fine_impl<BN, OUT, BM, 3>(sT, A, W, bias, C, M, N, K, pitch, S); }
W2V_FINE(w2v_fine_bias_64, 64, 0, 64)
W2V_FINE(w2v_fine_bias_80, 80, 0, 64)
W2V_FINE(w2v_fine_gelu_64, 64, 1, 64)
W2V_FINE(w2v_fine_gelu_64_half, 64, 1, 32)
W2V_FINE(w2v_fine_gelu_80, 80, 1, 64)
W2V_FINE(w2v_fine_gelu_128, 128, 1, 64)
W2V_FINE(w2v_fine_sums_64, 64, 2, 64)
W2V_FINE(w2v_fine_sums_64_half, 64, 2, 32)
W2V_FINE(w2v_fine_sums_80, 80, 2, 64)
W2V_FINE(w2v_fine_sums_128, 128, 2, 64)
W2V_FINE(w2v_fine_add_64, 64, 3, 64)
W2V_FINE(w2v_fine_add_80, 80, 3, 64)
#undef W2V_FINE
// The same tile with ST stages, for products with one tile for a core or less. Such a tile waits for DRAM at every step if the next ST - 1
// steps are not already on their way. A thread works out its addresses once and asks for the pieces of a later step between the products of this
// one, so that the products do not wait for the requests: 0 to 9% less time than with all requests first.
// OUT 0, 1 and 2 only. Grid and block as above.
template <int BN, int OUT, int BM, int ST>
__device__ __forceinline__ void w2v_deep_impl(__half* sT, const __half* __restrict__ A, const __half* __restrict__ W, const float* __restrict__ bias,
                                              void* __restrict__ C, int M, int N, int K, int pitch, int S)
{
    // Four warps share a tile as two by two, or, if BN is no multiple of 16, each has a quarter of the rows and all columns.
    constexpr bool FLAT = BN % 16 != 0;
    constexpr int BK = 32, KS = BK / 16, RN = BM / (FLAT ? 64 : 32), WN = BN / (FLAT ? 8 : 16), STAGE = (BM + BN) * BK, LOADS = 32;
    constexpr int PA = BM / LOADS, PIECES = PA + (BN + LOADS - 1) / LOADS;
    static_assert(BN % 8 == 0 && (BM == 32 || BM == 64) && (!FLAT || BM == 64) && BM * BN * sizeof(float) <= ST * STAGE * sizeof(__half), "tile");
    static_assert(OUT <= 2 && PIECES < KS * WN * RN, "a product for every piece, and one for the commit");
    __shared__ __align__(16) float sBias[BN];
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int part = (int)blockIdx.z % S, band = (int)blockIdx.z / S;
    const int m0 = (band * (int)gridDim.x + (int)blockIdx.x) * BM, n0 = (int)blockIdx.y * BN;
    if (m0 >= M) return;
    const int total = K / BK, first = total * part / S, steps = total * (part + 1) / S - first;
    // Tiles next to each other start at different steps, so that they do not all read the same activations at once.
    const int wm = FLAT ? wid * (BM / 4) : (wid >> 1) * (BM / 2), wn = FLAT ? 0 : (wid & 1) * WN * 8, turn = (int)blockIdx.y % steps;
    if (OUT <= 1) {
        if (bias != nullptr) {
            if (tid < BN / 4) tf_cp_async_16_zero(reinterpret_cast<__half*>(sBias + tid * 4), reinterpret_cast<const __half*>(bias + (n0 + tid * 4 < N ? n0 + tid * 4 : 0)), n0 + tid * 4 < N);
        } else if (tid < BN) {
            sBias[tid] = 0.0f;
        }
    }
    const int lr = tid / 4, lc = tid % 4;  // a thread loads 8 values of every 32nd row
    const auto bank = [](int r) { return (r >> 1) & 3; };
    const __half* from[PIECES];
    int to[PIECES];
    bool mine[PIECES], ok[PIECES];
    #pragma unroll
    for (int p = 0; p < PIECES; ++p) {
        const bool a = p < PA;
        const int r = lr + (a ? p : p - PA) * LOADS;
        mine[p] = a || r < BN;
        ok[p] = a ? m0 + r < M : n0 + r < N;
        from[p] = (a ? A + (size_t)(ok[p] ? m0 + r : 0) * pitch : W + (size_t)(ok[p] ? n0 + r : 0) * K) + first * BK + (lc << 3);
        to[p] = (a ? r : BM + r) * BK + ((lc ^ bank(r)) << 3);
    }
    const auto load = [&](int p, int s) {
        if (s >= steps || !mine[p]) return;
        const int q = s + turn < steps ? s + turn : s + turn - steps;
        tf_cp_async_16_zero(sT + (s % ST) * STAGE + to[p], from[p] + q * BK, ok[p]);
    };
    float acc[RN][WN][4] = {};
    const int ar = lane & 15, ah = lane >> 4, br = lane & 7, bh = (lane >> 3) & 1;
    #pragma unroll 1
    for (int s = 0; s < ST - 1; ++s) {
        #pragma unroll
        for (int p = 0; p < PIECES; ++p) load(p, s);
        tf_cp_async_commit();
    }
    #pragma unroll 1
    for (int s = 0; s < steps; ++s) {
        tf_cp_async_wait_group<ST - 2>();
        __syncthreads();
        const __half* pA = sT + (s % ST) * STAGE;
        const __half* pB = pA + BM * BK;
        uint32_t a[KS][RN][4], b[KS][(WN + 1) / 2][4];
        #pragma unroll
        for (int k = 0; k < KS; ++k) {
            #pragma unroll
            for (int i = 0; i < RN; ++i) {
                const int r = wm + i * 16 + ar;
                tf_ldmatrix_x4(a[k][i][0], a[k][i][1], a[k][i][2], a[k][i][3], pA + r * BK + (((k * 2 + ah) ^ bank(r)) << 3));
            }
            #pragma unroll
            for (int j = 0; j + 1 < WN; j += 2) {  // one wide load for 16 columns
                const int r = wn + (j + ah) * 8 + br;
                uint32_t (&v)[4] = b[k][j / 2];
                tf_ldmatrix_x4(v[0], v[1], v[2], v[3], pB + r * BK + (((k * 2 + bh) ^ bank(r)) << 3));
            }
            if constexpr (WN & 1) {
                const int r = wn + (WN - 1) * 8 + br;
                tf_ldmatrix_x2(b[k][WN / 2][0], b[k][WN / 2][1], pB + r * BK + (((k * 2 + bh) ^ bank(r)) << 3));
            }
        }
        #pragma unroll
        for (int k = 0; k < KS; ++k)
            #pragma unroll
            for (int j = 0; j < WN; ++j)
                #pragma unroll
                for (int i = 0; i < RN; ++i) {
                    float (&c)[4] = acc[i][j];
                    const uint32_t (&u)[4] = a[k][i];
                    const uint32_t* v = b[k][j / 2] + (j & 1) * 2;
                    mma_m16n8k16_f32_f16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], v[0], v[1], c[0], c[1], c[2], c[3]);
                    const int n = (k * WN + j) * RN + i;
                    if (n < PIECES) load(n, s + ST - 1);
                    if (n == PIECES) tf_cp_async_commit();
                }
    }
    tf_cp_async_wait_group<0>();
    __syncthreads();
    // The sums go through shared memory, so that one short loop finishes the tile and writes whole rows.
    float* sums = reinterpret_cast<float*>(sT);
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int j = 0; j < WN; ++j)
        #pragma unroll
        for (int i = 0; i < 2 * RN; ++i)
            *reinterpret_cast<float2*>(sums + (wm + i * 8 + g) * BN + wn + j * 8 + t * 2) =
                make_float2(acc[i >> 1][j][(i & 1) * 2], acc[i >> 1][j][(i & 1) * 2 + 1]);
    __syncthreads();
    for (int e = tid; e < BM * BN / 4; e += 128) {
        const int r = m0 + e / (BN / 4), c = n0 + (e % (BN / 4)) * 4;
        if (r >= M || c >= N) continue;
        float4 v = reinterpret_cast<const float4*>(sums)[e];
        if constexpr (OUT == 2) {
            *reinterpret_cast<float4*>((float*)C + ((size_t)part * M + r) * N + c) = v;
        } else {
            const float4 b = reinterpret_cast<const float4*>(sBias)[e % (BN / 4)];
            v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
            if constexpr (OUT == 1) { v.x = w2v_geluf(v.x); v.y = w2v_geluf(v.y); v.z = w2v_geluf(v.z); v.w = w2v_geluf(v.w); }
            *reinterpret_cast<uint2*>((__half*)C + (size_t)r * N + c) = float4_to_half4_u2(v);
        }
    }
}
// The stages are in dynamic shared memory: ST * (BM + BN) * 64 bytes.
#define W2V_DEEP(NAME, BN, OUT, BM, ST) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME(const __half* __restrict__ A, const __half* __restrict__ W, \
    const float* __restrict__ bias, void* __restrict__ C, int M, int N, int K, int pitch, int S) { \
    extern __shared__ __align__(16) char sStages[]; \
    w2v_deep_impl<BN, OUT, BM, ST>(reinterpret_cast<__half*>(sStages), A, W, bias, C, M, N, K, pitch, S); }
#ifdef W2V_DEEP_TILES
W2V_DEEP(w2v_deep_bias_32, 32, 0, 64, 8)
W2V_DEEP(w2v_deep_bias_40, 40, 0, 64, 8)
W2V_DEEP(w2v_deep_bias_48, 48, 0, 64, 8)
W2V_DEEP(w2v_deep_bias_64, 64, 0, 64, 8)
W2V_DEEP(w2v_deep_bias_80, 80, 0, 64, 8)
W2V_DEEP(w2v_deep_bias_96, 96, 0, 64, 8)
W2V_DEEP(w2v_deep_bias_128, 128, 0, 64, 8)
W2V_DEEP(w2v_deep_gelu_32, 32, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_40, 40, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_48, 48, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_56, 56, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_64, 64, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_80, 80, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_96, 96, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_112, 112, 1, 64, 8)
W2V_DEEP(w2v_deep_gelu_128, 128, 1, 64, 8)
W2V_DEEP(w2v_deep_sums_32, 32, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_40, 40, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_48, 48, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_56, 56, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_64, 64, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_80, 80, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_96, 96, 2, 64, 8)
W2V_DEEP(w2v_deep_sums_128, 128, 2, 64, 8)
W2V_DEEP(w2v_deep_gelu_32_low, 32, 1, 32, 8)
W2V_DEEP(w2v_deep_gelu_64_low, 64, 1, 32, 8)
W2V_DEEP(w2v_deep_sums_32_low, 32, 2, 32, 8)
W2V_DEEP(w2v_deep_sums_64_low, 64, 2, 32, 8)
#endif
#undef W2V_DEEP
// With four stages two blocks fit on a core, see W2VCudaEngine::pair_conv.
#ifdef W2V_DEEP_TILES
extern "C" __global__ __launch_bounds__(128, 2) void w2v_pair_sums_96(const __half* __restrict__ A, const __half* __restrict__ W,
    const float* __restrict__ bias, void* __restrict__ C, int M, int N, int K, int pitch, int S) {
    __shared__ __align__(16) __half sT[4 * (64 + 96) * 32];
    w2v_fine_impl<96, 2, 64, 4>(sT, A, W, bias, C, M, N, K, pitch, S); }
#endif
#endif
