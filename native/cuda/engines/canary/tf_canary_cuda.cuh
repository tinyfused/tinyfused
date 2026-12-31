// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Canary NVRTC kernels (tf_canary_cuda.cuh)
// Compiled in ONE NVRTC module appended after tf_transformer_dec_cuda.cuh, so the canary decoder
// kernels share the core DecState / GEMV / log_softmax-top-k / beam-commit kernels byte-for-byte.
//
//   1. Exact ParakeetFeatureExtractor mel (n_fft 512, symmetric Hann, per-feature T-1 normalisation)
//   2. 8x dw_striding subsampling (conv0+ReLU, dw3x3, pw1x1+ReLU, dw3x3, pw1x1+ReLU, transpose)
//   3. 32L RelPos FastConformer helpers (D=1024): register-resident fused bias+LayerNorm,
//      bias+SiLU, bias+GLU, BN-folded depthwise k=9 + SiLU, Tensor Core RelPos FlashAttention-2
//      (Dh=128, mma.sync m16n8k16) with the q bias folded into bias_u / bias_v at load time, the
//      k bias dropped (a per-query constant, exactly softmax-invariant) and the v bias added once
//      on the normalised output.
//   4. Cross-KV split (FP16 or Q8_g32 per-head-row scales) into head-major [H, T, 128].
//   5. 8L Pre-LN ReLU decoder Dh=128 attention: KV-map self-attention and split-K=8 cross-attention
//      (enc_len read from DecState so ONE captured decode graph serves every audio length).

#include "tf_cuda_common.cuh"

#define CN_NEG_LARGE (-1e30f)
#define CN_LOG2E 1.4426950408889634f
#define CN_XATTN_PART 130  // 128 dims + running max + running sum

// =========================================================================
// 1. Mel spectrogram (exact ParakeetFeatureExtractor, n_fft = 512)
// =========================================================================
struct CnMelParams {
    int n_samples;
    int n_frames;
    int win_len;
    int hop_len;
    int n_mels;
    float preemph;
};

extern "C" __global__ void __launch_bounds__(256) cn_mel_stft(
    const float* __restrict__ audio,
    const float* __restrict__ mel_fb,  // [n_mels, 257]
    float* __restrict__ mel_raw,       // [n_frames, n_mels]
    CnMelParams p)
{
    int frame = (int)blockIdx.x;
    if (frame >= p.n_frames) return;
    int tid = (int)threadIdx.x;
    __shared__ float re[512];
    __shared__ float im[512];

    int w_off = (512 - p.win_len) >> 1;
    int base_idx = frame * p.hop_len - 256;
    float denom = (float)(p.win_len - 1);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int k = tid + pass * 256;
        float val = 0.0f;
        if (k >= w_off && k < w_off + p.win_len) {
            int idx = base_idx + k;
            if (idx >= 0 && idx < p.n_samples) {
                float v = audio[idx];
                if (idx > 0) v -= p.preemph * audio[idx - 1];
                float hw = 0.5f * (1.0f - cospif(2.0f * (float)(k - w_off) / denom));
                val = v * hw;
            }
        }
        unsigned int rev = __brev((unsigned int)k) >> 23;
        re[rev] = val;
        im[rev] = 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half_len = 1 << stage;
        int full_len = half_len << 1;
        int group = tid >> stage;
        int j = tid & (half_len - 1);
        int i0 = group * full_len + j;
        int i1 = i0 + half_len;
        float wi, wr;
        sincospif(-2.0f * (float)j / (float)full_len, &wi, &wr);
        float re0 = re[i0], im0 = im[i0];
        float re1 = re[i1], im1 = im[i1];
        float tr = wr * re1 - wi * im1;
        float ti = wr * im1 + wi * re1;
        re[i0] = re0 + tr; im[i0] = im0 + ti;
        re[i1] = re0 - tr; im[i1] = im0 - ti;
        __syncthreads();
    }

    {
        float r = re[tid], m = im[tid];
        im[tid] = fmaf(r, r, m * m);
        if (tid == 0) {
            float re_nyq = re[256], im_nyq = im[256];
            im[256] = fmaf(re_nyq, re_nyq, im_nyq * im_nyq);
        }
    }
    __syncthreads();

    for (int m = tid; m < p.n_mels; m += 256) {
        const float* fb = mel_fb + (size_t)m * 257;
        float acc = 0.0f;
        for (int k = 0; k < 257; ++k) acc = fmaf(fb[k], im[k], acc);
        mel_raw[(size_t)frame * p.n_mels + m] = logf(acc + 5.960464477539063e-8f);
    }
}

extern "C" __global__ void __launch_bounds__(256) cn_mel_norm(
    const float* __restrict__ mel_raw,
    float* __restrict__ mel_norm,
    CnMelParams p)
{
    int m = (int)blockIdx.x;
    if (m >= p.n_mels) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int T = p.n_frames;
    int M = p.n_mels;
    __shared__ float s_mean[32], s_sq[32];

    float sum = 0.0f;
    for (int t = tid; t < T; t += tpg) sum += mel_raw[(size_t)t * M + m];
    float mean = tf_block_sum(sum, s_mean) / (float)max(T, 1);
    float sq = 0.0f;
    for (int t = tid; t < T; t += tpg) {
        float d = mel_raw[(size_t)t * M + m] - mean;
        sq = fmaf(d, d, sq);
    }
    float var = tf_block_sum(sq, s_sq) / (float)max(T - 1, 1);
    float inv_std = 1.0f / (sqrtf(fmaxf(var, 0.0f)) + 1e-5f);
    for (int t = tid; t < T; t += tpg) {
        mel_norm[(size_t)t * M + m] = (mel_raw[(size_t)t * M + m] - mean) * inv_std;
    }
}

// =========================================================================
// 2. 8x dw_striding subsampling
// =========================================================================
struct CnSubConvParams {
    int T_in, F_in;
    int T_out, F_out;
    int C;
};

extern "C" __global__ void cn_sub_conv0_relu(
    const float* __restrict__ x,  // [T_in, F_in]
    const float* __restrict__ w,  // [C, 9]
    const float* __restrict__ b,  // [C]
    __half* __restrict__ y,       // [T_out, F_out, C]
    CnSubConvParams p)
{
    int c  = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int fo = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int to = (int)blockIdx.z;
    if (c >= p.C || fo >= p.F_out || to >= p.T_out) return;
    float acc = b[c];
    const float* wc = w + c * 9;
    int t_base = to * 2 - 1;
    int f_base = fo * 2 - 1;
#pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t_base + kt;
        if (ti >= 0 && ti < p.T_in) {
            const float* xr = x + (size_t)ti * p.F_in;
#pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int fi = f_base + kf;
                if (fi >= 0 && fi < p.F_in) acc = fmaf(xr[fi], wc[kt * 3 + kf], acc);
            }
        }
    }
    y[((size_t)to * p.F_out + fo) * p.C + c] = __float2half(fmaxf(acc, 0.0f));
}

extern "C" __global__ void cn_sub_dw(
    const __half* __restrict__ x,  // [T_in, F_in, C]
    const float* __restrict__ w,   // [C, 9]
    const float* __restrict__ b,   // [C]
    __half* __restrict__ y,        // [T_out, F_out, C]
    CnSubConvParams p)
{
    int c  = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int fo = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int to = (int)blockIdx.z;
    if (c >= p.C || fo >= p.F_out || to >= p.T_out) return;
    float acc = b[c];
    const float* wc = w + c * 9;
    int t_base = to * 2 - 1;
    int f_base = fo * 2 - 1;
#pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        int ti = t_base + kt;
        if (ti >= 0 && ti < p.T_in) {
#pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                int fi = f_base + kf;
                if (fi >= 0 && fi < p.F_in) {
                    acc = fmaf(__half2float(x[((size_t)ti * p.F_in + fi) * p.C + c]), wc[kt * 3 + kf], acc);
                }
            }
        }
    }
    y[((size_t)to * p.F_out + fo) * p.C + c] = __float2half(acc);
}

// x[M, C] (f16, in place) = relu(x + b)
extern "C" __global__ void cn_add_bias_relu_f16(
    __half* __restrict__ x,
    const float* __restrict__ b,
    int M, int C)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= C || r >= M) return;
    __half* px = x + (size_t)r * C + c4;
    float4 v = tf_load_half4_as_float4(px);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    tf_store_float4_as_half4(px, make_float4(
        fmaxf(v.x + bv.x, 0.0f), fmaxf(v.y + bv.y, 0.0f),
        fmaxf(v.z + bv.z, 0.0f), fmaxf(v.w + bv.w, 0.0f)));
}

// [T, F, C] -> [T, C * F] (NeMo flattens (channel, freq) per frame)
extern "C" __global__ void cn_sub_transpose(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    CnSubConvParams p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int f = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int t = (int)blockIdx.z;
    if (c >= p.C || f >= p.F_out || t >= p.T_out) return;
    dst[((size_t)t * p.C + c) * p.F_out + f] = src[((size_t)t * p.F_out + f) * p.C + c];
}

// =========================================================================
// 3. FastConformer helpers (D = 1024, 128 threads, 2 float4 per thread, 1 global read)
// =========================================================================
__device__ __forceinline__ void cn_row_stats_1024(
    float4 lo4, float4 hi4, float* s_sum, float* s_sum2, float eps, float& mean, float& inv)
{
    int tid = (int)threadIdx.x;
    float sum  = tf_warp_sum((lo4.x + lo4.y + lo4.z + lo4.w) + (hi4.x + hi4.y + hi4.z + hi4.w));
    float sum2 = tf_warp_sum((lo4.x * lo4.x + lo4.y * lo4.y + lo4.z * lo4.z + lo4.w * lo4.w)
                           + (hi4.x * hi4.x + hi4.y * hi4.y + hi4.z * hi4.z + hi4.w * hi4.w));
    __syncthreads();
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 1024.0f);
    float var = (s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) * (1.0f / 1024.0f) - mean * mean;
    inv = rsqrtf(fmaxf(var, 0.0f) + eps);
}

__device__ __forceinline__ float4 cn_ln4(float4 v, float mean, float inv, float4 w, float4 b) {
    return make_float4(fmaf((v.x - mean) * inv, w.x, b.x), fmaf((v.y - mean) * inv, w.y, b.y),
                       fmaf((v.z - mean) * inv, w.z, b.z), fmaf((v.w - mean) * inv, w.w, b.w));
}

__device__ __forceinline__ float4 cn_axpy4(float4 x, float s, float4 b) {
    return make_float4(fmaf(s, b.x, x.x), fmaf(s, b.y, x.y), fmaf(s, b.z, x.z), fmaf(s, b.w, x.w));
}

// res[row] += bias_scale * res_bias; y[row] = f16(LN(res[row]))
extern "C" __global__ void __launch_bounds__(128) cn_add_bias_ln_f16(
    float* __restrict__ res,
    const float* __restrict__ res_bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __half* __restrict__ y,
    int T, float bias_scale, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x;
    __shared__ float s_sum[4], s_sum2[4];
    float4* x4 = reinterpret_cast<float4*>(res + (size_t)row * 1024);
    const float4* rb4 = reinterpret_cast<const float4*>(res_bias);
    float4 lo4 = cn_axpy4(x4[tid], bias_scale, rb4[tid]);
    float4 hi4 = cn_axpy4(x4[tid + 128], bias_scale, rb4[tid + 128]);
    x4[tid] = lo4;
    x4[tid + 128] = hi4;
    float mean, inv;
    cn_row_stats_1024(lo4, hi4, s_sum, s_sum2, eps, mean, inv);
    const float4* w4 = reinterpret_cast<const float4*>(ln_w);
    const float4* b4 = reinterpret_cast<const float4*>(ln_b);
    __half* yh = y + (size_t)row * 1024;
    tf_store_float4_as_half4(yh + tid * 4, cn_ln4(lo4, mean, inv, w4[tid], b4[tid]));
    tf_store_float4_as_half4(yh + (tid + 128) * 4, cn_ln4(hi4, mean, inv, w4[tid + 128], b4[tid + 128]));
}

// res[row] = LN_out(res[row] + bias_scale * res_bias) (in place, FP32 encoder output), then
// y[row] = f16(LN_next(res[row])) when w_next != nullptr, else y[row] = f16(res[row]); skip when y == nullptr.
extern "C" __global__ void __launch_bounds__(128) cn_add_bias_ln_out_fused(
    float* __restrict__ res,
    const float* __restrict__ res_bias,
    const float* __restrict__ w_out,
    const float* __restrict__ b_out,
    const float* __restrict__ w_next,
    const float* __restrict__ b_next,
    __half* __restrict__ y,
    int T, float bias_scale, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x;
    __shared__ float s_sum[4], s_sum2[4];
    float4* x4 = reinterpret_cast<float4*>(res + (size_t)row * 1024);
    const float4* rb4 = reinterpret_cast<const float4*>(res_bias);
    float4 lo4 = cn_axpy4(x4[tid], bias_scale, rb4[tid]);
    float4 hi4 = cn_axpy4(x4[tid + 128], bias_scale, rb4[tid + 128]);
    float mean, inv;
    cn_row_stats_1024(lo4, hi4, s_sum, s_sum2, eps, mean, inv);
    const float4* wo4 = reinterpret_cast<const float4*>(w_out);
    const float4* bo4 = reinterpret_cast<const float4*>(b_out);
    lo4 = cn_ln4(lo4, mean, inv, wo4[tid], bo4[tid]);
    hi4 = cn_ln4(hi4, mean, inv, wo4[tid + 128], bo4[tid + 128]);
    x4[tid] = lo4;
    x4[tid + 128] = hi4;
    if (!y) return;
    __half* yh = y + (size_t)row * 1024;
    if (!w_next) {
        tf_store_float4_as_half4(yh + tid * 4, lo4);
        tf_store_float4_as_half4(yh + (tid + 128) * 4, hi4);
        return;
    }
    cn_row_stats_1024(lo4, hi4, s_sum, s_sum2, eps, mean, inv);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    const float4* bn4 = reinterpret_cast<const float4*>(b_next);
    tf_store_float4_as_half4(yh + tid * 4, cn_ln4(lo4, mean, inv, wn4[tid], bn4[tid]));
    tf_store_float4_as_half4(yh + (tid + 128) * 4, cn_ln4(hi4, mean, inv, wn4[tid + 128], bn4[tid + 128]));
}

// x[T, F] (f16, in place) = silu(x + b)
extern "C" __global__ void cn_bias_silu_f16(
    __half* __restrict__ x,
    const float* __restrict__ b,
    int T, int F)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= F || t >= T) return;
    __half* px = x + (size_t)t * F + c4;
    float4 v = tf_load_half4_as_float4(px);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    tf_store_float4_as_half4(px, make_float4(
        tf_siluf(v.x + bv.x), tf_siluf(v.y + bv.y), tf_siluf(v.z + bv.z), tf_siluf(v.w + bv.w)));
}

// dst[T, D] = (src[:, :D] + b[:D]) * sigmoid(src[:, D:] + b[D:])
extern "C" __global__ void cn_bias_glu_f16(
    const __half* __restrict__ src,
    const float* __restrict__ b,
    __half* __restrict__ dst,
    int T, int D)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= D || t >= T) return;
    size_t row2 = (size_t)t * (2 * D);
    float4 a = tf_load_half4_as_float4(src + row2 + c4);
    float4 g = tf_load_half4_as_float4(src + row2 + D + c4);
    float4 ba = *reinterpret_cast<const float4*>(b + c4);
    float4 bg = *reinterpret_cast<const float4*>(b + D + c4);
    tf_store_float4_as_half4(dst + (size_t)t * D + c4, make_float4(
        (a.x + ba.x) * tf_sigmoidf(g.x + bg.x), (a.y + ba.y) * tf_sigmoidf(g.y + bg.y),
        (a.z + ba.z) * tf_sigmoidf(g.z + bg.z), (a.w + ba.w) * tf_sigmoidf(g.w + bg.w)));
}

// Depthwise conv1d k=9 (BatchNorm + depthwise bias folded at pack time) + SiLU
extern "C" __global__ void cn_dwconv1d_k9_silu(
    const __half* __restrict__ x,
    const float* __restrict__ dw_w,  // [D, 9]
    const float* __restrict__ dw_b,  // [D]
    __half* __restrict__ y,
    int T, int D)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= D || t >= T) return;
    const float* wc = dw_w + (size_t)c * 9;
    float acc = dw_b[c];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < T) acc = fmaf(__half2float(x[(size_t)ti * D + c]), wc[k], acc);
    }
    y[(size_t)t * D + c] = __float2half(tf_siluf(acc));
}

// =========================================================================
// 4. RelPositionalEncoding + Tensor Core RelPos FlashAttention-2 (Dh = 128, H = 8, D = 1024)
// =========================================================================
// pos_emb[row, 2i] = sin(p * div_i), pos_emb[row, 2i+1] = cos(p * div_i), p = (T-1) - row
extern "C" __global__ void cn_rel_pos_emb(__half* __restrict__ pos_emb, int T, int D) {
    int pair = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (pair >= D / 2 || row >= 2 * T - 1) return;
    float pos = (float)((T - 1) - row);
    float div = expf((float)(2 * pair) * (-9.210340371976184f / (float)D));
    // sin/cos of the fp32 product (as the reference computes it), reduced exactly in double to
    // [-1, 1] half-turns so sincospif needs no slow-path range reduction (no local memory).
    double t = (double)(pos * div) * 0.31830988618379067154;
    t -= 2.0 * rint(0.5 * t);
    float s, c;
    sincospif((float)t, &s, &c);
    pos_emb[(size_t)row * D + 2 * pair]     = __float2half(s);
    pos_emb[(size_t)row * D + 2 * pair + 1] = __float2half(c);
}

// P[Lpos, 1024] -> Ph[8, Lpos, 128] (head-major positional cache)
extern "C" __global__ void cn_pos_to_heads(
    const __half* __restrict__ P,
    __half* __restrict__ Ph,
    int Lpos)
{
    int d4  = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int h   = (int)blockIdx.z;
    if (d4 >= 128 || row >= Lpos || h >= 8) return;
    *reinterpret_cast<uint2*>(Ph + ((size_t)h * Lpos + row) * 128 + d4) =
        *reinterpret_cast<const uint2*>(P + (size_t)row * 1024 + h * 128 + d4);
}

__device__ __forceinline__ int cn_swz128(int r, int c8) { return (r << 4) + (c8 ^ (r & 7)); }
__device__ __forceinline__ int cn_swz32(int r, int c8)  { return (r << 2) + (c8 ^ (r & 3)); }

// Grid ((T + 63) / 64, 8), block 128 (4 warps x 16 query rows; key tiles of 32).
// Static smem 48 KB (XOR-swizzled); scores never touch DRAM, so memory is O(T).
//   bias_u / bias_v : [1024] pos_bias_u + q_bias, pos_bias_v + q_bias (folded on the host)
//   bias_vout       : [1024] v_bias, added to the normalised output (softmax rows sum to 1)
extern "C" __global__ void __launch_bounds__(128, 2) cn_relpos_flash_attn_128(
    const __half* __restrict__ QKV,     // [T, 3072] (no bias)
    const __half* __restrict__ P_head,  // P_cache [8, p_total_rows, 128] or P_dyn [Lpos, 1024]
    const float* __restrict__ bias_u,
    const float* __restrict__ bias_v,
    const float* __restrict__ bias_vout,
    __half* __restrict__ Out,           // [T, 1024]
    int T,
    int p_stride,      // 128 (head-major cache) or 1024 (dynamic)
    int p_row_base,    // kPrePosMaxT - T for the cache, else 0
    int p_total_rows,  // rows per head in the cache, else 2T - 1
    float scale)
{
#if TF_HAS_MMA_SM75
    int i0 = (int)blockIdx.x * 64;
    int h  = (int)blockIdx.y;
    if (i0 >= T || h >= 8) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int h_off = h * 128;
    const __half* P_base = (p_stride == 128) ? (P_head + (size_t)h * p_total_rows * 128) : (P_head + h_off);

    __shared__ uint4 sQu[64 * 16];
    __shared__ uint4 sQv[64 * 16];
    __shared__ uint4 sTile[32 * 16];
    __shared__ float sS[4 * 16 * 32];

#pragma unroll
    for (int it = 0; it < 8; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4;
        int c8 = idx & 15;
        int c = c8 << 3;
        int gi = i0 + r;
        uint4 qu_v = make_uint4(0u, 0u, 0u, 0u);
        uint4 qv_v = make_uint4(0u, 0u, 0u, 0u);
        if (gi < T) {
            uint4 qr = *reinterpret_cast<const uint4*>(QKV + (size_t)gi * 3072 + h_off + c);
            float4 q0 = tf_half4_u2_to_float4(make_uint2(qr.x, qr.y));
            float4 q1 = tf_half4_u2_to_float4(make_uint2(qr.z, qr.w));
            float4 bu0 = *reinterpret_cast<const float4*>(bias_u + h_off + c);
            float4 bu1 = *reinterpret_cast<const float4*>(bias_u + h_off + c + 4);
            float4 bv0 = *reinterpret_cast<const float4*>(bias_v + h_off + c);
            float4 bv1 = *reinterpret_cast<const float4*>(bias_v + h_off + c + 4);
            qu_v = make_uint4(tf_pack_f32x2_to_f16x2(q0.x + bu0.x, q0.y + bu0.y),
                              tf_pack_f32x2_to_f16x2(q0.z + bu0.z, q0.w + bu0.w),
                              tf_pack_f32x2_to_f16x2(q1.x + bu1.x, q1.y + bu1.y),
                              tf_pack_f32x2_to_f16x2(q1.z + bu1.z, q1.w + bu1.w));
            qv_v = make_uint4(tf_pack_f32x2_to_f16x2(q0.x + bv0.x, q0.y + bv0.y),
                              tf_pack_f32x2_to_f16x2(q0.z + bv0.z, q0.w + bv0.w),
                              tf_pack_f32x2_to_f16x2(q1.x + bv1.x, q1.y + bv1.y),
                              tf_pack_f32x2_to_f16x2(q1.z + bv1.z, q1.w + bv1.w));
        }
        int sw = cn_swz128(r, c8);
        sQu[sw] = qu_v;
        sQv[sw] = qv_v;
    }
    __syncthreads();

    float O[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) { O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f; }
    float m0 = CN_NEG_LARGE, m1 = CN_NEG_LARGE;
    float l0 = 0.0f, l1 = 0.0f;

    int group = lane >> 2;
    int t4    = lane & 3;
    int row0  = group;
    int row1  = group + 8;
    int q_r   = wid * 16 + (lane & 15);
    int q_c8  = lane >> 4;
    int k_r   = (lane & 7) + ((lane >> 4) * 8);
    int k_c8  = (lane >> 3) & 1;
    int v_r   = lane & 15;
    int v_c8  = lane >> 4;
    int Lpos  = 2 * T - 1;
    int p_warp_off = (3 - wid) * 16;
    float* myS = sS + wid * (16 * 32);
    const __half* K_base = QKV + 1024 + h_off;
    const __half* V_base = QKV + 2048 + h_off;

    for (int j0 = 0; j0 < T; j0 += 32) {
        // Stage 1: K tile -> AC[16, 32] = Qu @ K^T
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 4;
            int c8 = idx & 15;
            int gj = j0 + r;
            sTile[cn_swz128(r, c8)] = (gj < T)
                ? *reinterpret_cast<const uint4*>(K_base + (size_t)gj * 3072 + (c8 << 3))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        {
            float AC[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) { AC[nt][0] = 0.0f; AC[nt][1] = 0.0f; AC[nt][2] = 0.0f; AC[nt][3] = 0.0f; }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned int a0, a1, a2, a3;
                tf_ldmatrix_x4(a0, a1, a2, a3, &sQu[cn_swz128(q_r, ks * 2 + q_c8)]);
#pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    unsigned int b0, b1, b2, b3;
                    tf_ldmatrix_x4(b0, b1, b2, b3, &sTile[cn_swz128(nt * 8 + k_r, ks * 2 + k_c8)]);
                    tf_mma_m16n8k16_f16_f32_compat(AC[nt][0], AC[nt][1], AC[nt][2], AC[nt][3],
                                            a0, a1, a2, a3, b0, b1,
                                            AC[nt][0], AC[nt][1], AC[nt][2], AC[nt][3]);
                    tf_mma_m16n8k16_f16_f32_compat(AC[nt + 1][0], AC[nt + 1][1], AC[nt + 1][2], AC[nt + 1][3],
                                            a0, a1, a2, a3, b2, b3,
                                            AC[nt + 1][0], AC[nt + 1][1], AC[nt + 1][2], AC[nt + 1][3]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + t4 * 2;
                myS[row0 * 32 + c0]     = AC[nt][0];
                myS[row0 * 32 + c0 + 1] = AC[nt][1];
                myS[row1 * 32 + c0]     = AC[nt][2];
                myS[row1 * 32 + c0 + 1] = AC[nt][3];
            }
        }
        __syncthreads();

        // Stage 2: BD[16, 48] = Qv @ P[p_lo .. p_lo + 95]^T in 4 x 32-dim chunks, then the
        // relative shift bd[i, j] = bd_full[i, T - 1 - i + j] as a bijective scatter-add.
        {
            float BD[6][4];
#pragma unroll
            for (int nt = 0; nt < 6; ++nt) { BD[nt][0] = 0.0f; BD[nt][1] = 0.0f; BD[nt][2] = 0.0f; BD[nt][3] = 0.0f; }
            int p_lo_blk = j0 + (T - 1) - (i0 + 63);
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                int d_off = ch * 32;
#pragma unroll
                for (int it = 0; it < 3; ++it) {
                    int idx = tid + it * 128;
                    int pr = idx >> 2;
                    int c8 = idx & 3;
                    int gp = p_lo_blk + pr;
                    uint4 pv = make_uint4(0u, 0u, 0u, 0u);
                    if (gp >= 0 && gp < Lpos) {
                        pv = *reinterpret_cast<const uint4*>(P_base + (size_t)(p_row_base + gp) * p_stride + d_off + (c8 << 3));
                    }
                    sTile[cn_swz32(pr, c8)] = pv;
                }
                __syncthreads();
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    unsigned int a0, a1, a2, a3;
                    tf_ldmatrix_x4(a0, a1, a2, a3, &sQv[cn_swz128(q_r, ch * 4 + sub * 2 + q_c8)]);
#pragma unroll
                    for (int nt = 0; nt < 6; nt += 2) {
                        unsigned int b0, b1, b2, b3;
                        tf_ldmatrix_x4(b0, b1, b2, b3, &sTile[cn_swz32(p_warp_off + nt * 8 + k_r, sub * 2 + k_c8)]);
                        tf_mma_m16n8k16_f16_f32_compat(BD[nt][0], BD[nt][1], BD[nt][2], BD[nt][3],
                                                a0, a1, a2, a3, b0, b1,
                                                BD[nt][0], BD[nt][1], BD[nt][2], BD[nt][3]);
                        tf_mma_m16n8k16_f16_f32_compat(BD[nt + 1][0], BD[nt + 1][1], BD[nt + 1][2], BD[nt + 1][3],
                                                a0, a1, a2, a3, b2, b3,
                                                BD[nt + 1][0], BD[nt + 1][1], BD[nt + 1][2], BD[nt + 1][3]);
                    }
                }
                __syncthreads();
            }
            int sh0 = 15 - row0;
            int sh1 = 15 - row1;
#pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                int cp0 = nt * 8 + t4 * 2;
                int cp1 = cp0 + 1;
                int j00 = cp0 - sh0; if ((unsigned)j00 < 32u) myS[row0 * 32 + j00] += BD[nt][0];
                int j01 = cp1 - sh0; if ((unsigned)j01 < 32u) myS[row0 * 32 + j01] += BD[nt][1];
                int j10 = cp0 - sh1; if ((unsigned)j10 < 32u) myS[row1 * 32 + j10] += BD[nt][2];
                int j11 = cp1 - sh1; if ((unsigned)j11 < 32u) myS[row1 * 32 + j11] += BD[nt][3];
            }
            __syncwarp();
        }

        // Stage 3: V tile + online softmax (exp2 domain)
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 4;
            int c8 = idx & 15;
            int gj = j0 + r;
            sTile[cn_swz128(r, c8)] = (gj < T)
                ? *reinterpret_cast<const uint4*>(V_base + (size_t)gj * 3072 + (c8 << 3))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        float scale_l2 = scale * CN_LOG2E;
        float Pr[4][4];
        float tm0 = CN_NEG_LARGE, tm1 = CN_NEG_LARGE;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + t4 * 2;
            int g0 = j0 + c0, g1 = g0 + 1;
            float s0 = (g0 < T) ? (myS[row0 * 32 + c0] * scale_l2) : CN_NEG_LARGE;
            float s1 = (g1 < T) ? (myS[row0 * 32 + c0 + 1] * scale_l2) : CN_NEG_LARGE;
            float s2 = (g0 < T) ? (myS[row1 * 32 + c0] * scale_l2) : CN_NEG_LARGE;
            float s3 = (g1 < T) ? (myS[row1 * 32 + c0 + 1] * scale_l2) : CN_NEG_LARGE;
            Pr[nt][0] = s0; Pr[nt][1] = s1; Pr[nt][2] = s2; Pr[nt][3] = s3;
            tm0 = fmaxf(tm0, fmaxf(s0, s1));
            tm1 = fmaxf(tm1, fmaxf(s2, s3));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        float m0_new = fmaxf(m0, tm0);
        float m1_new = fmaxf(m1, tm1);
        float alpha0 = (m0 <= -1e29f) ? 0.0f : tf_exp2f(m0 - m0_new);
        float alpha1 = (m1 <= -1e29f) ? 0.0f : tf_exp2f(m1 - m1_new);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            O[dt][0] *= alpha0; O[dt][1] *= alpha0;
            O[dt][2] *= alpha1; O[dt][3] *= alpha1;
        }
        float tl0 = 0.0f, tl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int g0 = j0 + nt * 8 + t4 * 2, g1 = g0 + 1;
            float p0 = (g0 < T) ? tf_exp2f(Pr[nt][0] - m0_new) : 0.0f;
            float p1 = (g1 < T) ? tf_exp2f(Pr[nt][1] - m0_new) : 0.0f;
            float p2 = (g0 < T) ? tf_exp2f(Pr[nt][2] - m1_new) : 0.0f;
            float p3 = (g1 < T) ? tf_exp2f(Pr[nt][3] - m1_new) : 0.0f;
            Pr[nt][0] = p0; Pr[nt][1] = p1; Pr[nt][2] = p2; Pr[nt][3] = p3;
            tl0 += p0 + p1;
            tl1 += p2 + p3;
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 = fmaf(l0, alpha0, tl0);
        l1 = fmaf(l1, alpha1, tl1);
        m0 = m0_new;
        m1 = m1_new;
        __syncthreads();

        // Stage 4: O[16, 128] += P[16, 32] @ V[32, 128]
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned int a0 = tf_pack_f32x2_to_f16x2(Pr[2 * ks][0], Pr[2 * ks][1]);
            unsigned int a1 = tf_pack_f32x2_to_f16x2(Pr[2 * ks][2], Pr[2 * ks][3]);
            unsigned int a2 = tf_pack_f32x2_to_f16x2(Pr[2 * ks + 1][0], Pr[2 * ks + 1][1]);
            unsigned int a3 = tf_pack_f32x2_to_f16x2(Pr[2 * ks + 1][2], Pr[2 * ks + 1][3]);
            int kk = ks * 16;
#pragma unroll
            for (int dt = 0; dt < 16; dt += 2) {
                unsigned int b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, &sTile[cn_swz128(kk + v_r, dt + v_c8)]);
                tf_mma_m16n8k16_f16_f32_compat(O[dt][0], O[dt][1], O[dt][2], O[dt][3],
                                        a0, a1, a2, a3, b0, b1,
                                        O[dt][0], O[dt][1], O[dt][2], O[dt][3]);
                tf_mma_m16n8k16_f16_f32_compat(O[dt + 1][0], O[dt + 1][1], O[dt + 1][2], O[dt + 1][3],
                                        a0, a1, a2, a3, b2, b3,
                                        O[dt + 1][0], O[dt + 1][1], O[dt + 1][2], O[dt + 1][3]);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    int out_row_a = i0 + wid * 16 + row0;
    int out_row_b = i0 + wid * 16 + row1;
    int c_off = h_off + t4 * 2;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        float2 bo = *reinterpret_cast<const float2*>(bias_vout + c_off + dt * 8);
        if (out_row_a < T) {
            *reinterpret_cast<__half2*>(Out + (size_t)out_row_a * 1024 + c_off + dt * 8) =
                __floats2half2_rn(fmaf(O[dt][0], inv_l0, bo.x), fmaf(O[dt][1], inv_l0, bo.y));
        }
        if (out_row_b < T) {
            *reinterpret_cast<__half2*>(Out + (size_t)out_row_b * 1024 + c_off + dt * 8) =
                __floats2half2_rn(fmaf(O[dt][2], inv_l1, bo.x), fmaf(O[dt][3], inv_l1, bo.y));
        }
    }
#endif
}

// =========================================================================
// 5. Cross-KV split: xkv[T, 2D] (+ bias) -> head-major xK / xV [H, T, 128]
// =========================================================================
// block (32, 4): x = 4-dim group (32 x 4 = 128 dims), y = frame; grid (1, ceil(T/4), H)
extern "C" __global__ void cn_xkv_split_f16(
    const __half* __restrict__ xkv,
    const float* __restrict__ bias,
    __half* __restrict__ xK,
    __half* __restrict__ xV,
    int T, int D)
{
    int d4 = (int)threadIdx.x * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int h  = (int)blockIdx.z;
    if (t >= T) return;
    int h_off = h * 128 + d4;
    size_t src_row = (size_t)t * (size_t)(2 * D);
    size_t dst_off = ((size_t)h * T + t) * 128 + d4;
    float4 kv = tf_load_half4_as_float4(xkv + src_row + h_off);
    float4 vv = tf_load_half4_as_float4(xkv + src_row + D + h_off);
    float4 bk = *reinterpret_cast<const float4*>(bias + h_off);
    float4 bv = *reinterpret_cast<const float4*>(bias + D + h_off);
    tf_store_float4_as_half4(xK + dst_off, make_float4(kv.x + bk.x, kv.y + bk.y, kv.z + bk.z, kv.w + bk.w));
    tf_store_float4_as_half4(xV + dst_off, make_float4(vv.x + bv.x, vv.y + bv.y, vv.z + bv.z, vv.w + bv.w));
}

// grid (T, H), block 128: one warp per 32-dim group -> int8 + f16 absmax/127 scale [H, T, 4]
extern "C" __global__ void __launch_bounds__(128) cn_xkv_split_q8(
    const __half* __restrict__ xkv,
    const float* __restrict__ bias,
    int8_t* __restrict__ xK_q8,
    __half* __restrict__ xK_s8,
    int8_t* __restrict__ xV_q8,
    __half* __restrict__ xV_s8,
    int T, int D)
{
    int t = (int)blockIdx.x, h = (int)blockIdx.y, d = (int)threadIdx.x;
    if (t >= T) return;
    size_t src_row = (size_t)t * (size_t)(2 * D);
    int h_off = h * 128 + d;
    float kv = __half2float(xkv[src_row + h_off]) + bias[h_off];
    float vv = __half2float(xkv[src_row + D + h_off]) + bias[D + h_off];
    float amax_k = tf_warp_max(fabsf(kv));
    float amax_v = tf_warp_max(fabsf(vv));
    float sk = (amax_k > 0.0f) ? (amax_k / 127.0f) : 1.0f;
    float sv = (amax_v > 0.0f) ? (amax_v / 127.0f) : 1.0f;
    size_t dst_off = ((size_t)h * T + t) * 128 + d;
    xK_q8[dst_off] = (int8_t)__float2int_rn(fminf(fmaxf(kv / sk, -127.0f), 127.0f));
    xV_q8[dst_off] = (int8_t)__float2int_rn(fminf(fmaxf(vv / sv, -127.0f), 127.0f));
    if ((d & 31) == 0) {
        size_t soff = ((size_t)h * T + t) * 4 + (d >> 5);
        xK_s8[soff] = __float2half(sk);
        xV_s8[soff] = __float2half(sv);
    }
}

// =========================================================================
// 6. Decoder Dh = 128 attention (4 warps; each lane owns 4 contiguous dims) + ReLU
// =========================================================================
struct CnSelfAttnParams { int D, H, max_ctx, is_prefill, M; float scale; };
struct CnCrossAttnParams { int D, H, is_prefill, M, xkv_q8; float scale; };

// Online softmax update in the exp2 domain.
__device__ __forceinline__ void cn_online_update(float score, float4 v, float& m, float& l, float4& o) {
    float m_new = fmaxf(m, score);
    float alpha = (m <= CN_NEG_LARGE) ? 0.0f : tf_exp2f(m - m_new);
    float w = tf_exp2f(score - m_new);
    l = fmaf(l, alpha, w);
    o = make_float4(fmaf(o.x, alpha, w * v.x), fmaf(o.y, alpha, w * v.y),
                    fmaf(o.z, alpha, w * v.z), fmaf(o.w, alpha, w * v.w));
    m = m_new;
}

// Merge the 4 per-warp partial (m, l, o) states through shared memory; warp 0 lanes return the
// merged state for their 4 dims. All threads of the block must call it (it synchronises).
__device__ __forceinline__ void cn_merge_4warps(
    float m, float l, float4 o, float* s_m, float* s_l, float4* s_o,
    float& mg, float& lg, float4& og)
{
    int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __syncthreads();
    if (lane == 0) { s_m[wid] = m; s_l[wid] = l; }
    s_o[wid * 32 + lane] = o;
    __syncthreads();
    mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    lg = 0.0f;
    og = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (s_l[s] > 0.0f) {
            float w = tf_exp2f(s_m[s] - mg);
            lg = fmaf(s_l[s], w, lg);
            float4 so = s_o[s * 32 + lane];
            og = make_float4(fmaf(so.x, w, og.x), fmaf(so.y, w, og.y), fmaf(so.z, w, og.z), fmaf(so.w, w, og.w));
        }
    }
}

// grid (H, M), block 128
extern "C" __global__ void __launch_bounds__(128) cn_dec_self_attn_d128(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,        // [M, D]
    const __half* __restrict__ self_K,  // [MAX_BEAMS][H][max_ctx][128]
    const __half* __restrict__ self_V,
    float* __restrict__ Out,            // [M, D]
    CnSelfAttnParams p)
{
    if (!p.is_prefill && st->done) return;
    int h = (int)blockIdx.x, b = (int)blockIdx.y;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M) return;
    int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int cur_pos = p.is_prefill ? b : st->pos;
    int ping = st->ping;

    float sl2 = p.scale * CN_LOG2E;
    float4 q = *reinterpret_cast<const float4*>(Q + (size_t)b * p.D + h * 128 + lane * 4);
    q = make_float4(q.x * sl2, q.y * sl2, q.z * sl2, q.w * sl2);

    float m = CN_NEG_LARGE, l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = wid; t <= cur_pos; t += 4) {
        int src_b = p.is_prefill ? 0 : ((t == cur_pos) ? b : (int)st->kv_map[ping][b][t]);
        size_t kv_off = (((size_t)src_b * p.H + h) * p.max_ctx + t) * 128 + lane * 4;
        float4 k = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(self_K + kv_off));
        float4 v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(self_V + kv_off));
        float score = tf_warp_sum(tf_dot4(q, k));
        cn_online_update(score, v, m, l, o);
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float4 s_o[4 * 32];
    float mg, lg;
    float4 og;
    cn_merge_4warps(m, l, o, s_m, s_l, s_o, mg, lg, og);
    if (wid == 0) {
        float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        *reinterpret_cast<float4*>(Out + (size_t)b * p.D + h * 128 + lane * 4) =
            make_float4(og.x * inv, og.y * inv, og.z * inv, og.w * inv);
    }
}

// Split-K = XATTN_SPLIT multi-beam cross-attention. grid (XATTN_SPLIT, H, ceil(M / CAP)), block 128.
// partials[b][h][split][130] = (o[128], running max, running sum) for the reduce kernel.
template <int CAP>
__device__ __forceinline__ void cn_dec_cross_attn_split_impl(
    const DecState* __restrict__ st,
    const float* __restrict__ Q,
    const void* __restrict__ xK,
    const __half* __restrict__ xK_s,
    const void* __restrict__ xV,
    const __half* __restrict__ xV_s,
    float* __restrict__ partials,
    CnCrossAttnParams p)
{
    if (!p.is_prefill && st->done) return;
    int split = (int)blockIdx.x, h = (int)blockIdx.y, b0 = (int)blockIdx.z * CAP;
    int M = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, M - b0);
    if (h >= p.H || B <= 0) return;
    int enc_len = st->enc_len;
    int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int chunk = (enc_len + XATTN_SPLIT - 1) / XATTN_SPLIT;
    int t_start = split * chunk;
    int t_end = min(t_start + chunk, enc_len);

    float sl2 = p.scale * CN_LOG2E;
    float4 q[CAP], o[CAP];
    float m[CAP], l[CAP];
#pragma unroll
    for (int b = 0; b < CAP; ++b) {
        q[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b < B) {
            float4 qq = *reinterpret_cast<const float4*>(Q + (size_t)(b0 + b) * p.D + h * 128 + lane * 4);
            q[b] = make_float4(qq.x * sl2, qq.y * sl2, qq.z * sl2, qq.w * sl2);
        }
        o[b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m[b] = CN_NEG_LARGE;
        l[b] = 0.0f;
    }

    size_t h_base = (size_t)h * enc_len;
    for (int t = t_start + wid; t < t_end; t += 4) {
        size_t off = (h_base + t) * 128 + lane * 4;
        float4 k, v;
        if (p.xkv_q8 == 0) {
            k = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(xK) + off));
            v = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(xV) + off));
        } else {
            size_t soff = (h_base + t) * 4 + (lane >> 3);
            float ks = __half2float(xK_s[soff]);
            float vs = __half2float(xV_s[soff]);
            float4 kq = tf_q8x4_to_float4(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(xK) + off));
            float4 vq = tf_q8x4_to_float4(*reinterpret_cast<const uint32_t*>(reinterpret_cast<const int8_t*>(xV) + off));
            k = make_float4(kq.x * ks, kq.y * ks, kq.z * ks, kq.w * ks);
            v = make_float4(vq.x * vs, vq.y * vs, vq.z * vs, vq.w * vs);
        }
#pragma unroll
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                float score = tf_warp_sum(tf_dot4(q[b], k));
                cn_online_update(score, v, m[b], l[b], o[b]);
            }
        }
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float4 s_o[4 * 32];
#pragma unroll
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float mg, lg;
            float4 og;
            cn_merge_4warps(m[b], l[b], o[b], s_m, s_l, s_o, mg, lg, og);
            if (wid == 0) {
                size_t po = (((size_t)(b0 + b) * p.H + h) * XATTN_SPLIT + split) * CN_XATTN_PART;
                partials[po + lane * 4 + 0] = og.x;
                partials[po + lane * 4 + 1] = og.y;
                partials[po + lane * 4 + 2] = og.z;
                partials[po + lane * 4 + 3] = og.w;
                if (lane == 0) { partials[po + 128] = mg; partials[po + 129] = lg; }
            }
        }
    }
}

// minBlocks = 1: without it ptxas caps CAP=3 at 64 registers and puts 8 bytes on the stack.
#define CN_DEF_XATTN_SPLIT(CAP) \
extern "C" __global__ void __launch_bounds__(128, 1) cn_dec_cross_attn_split_d128_b##CAP( \
    const DecState* st, const float* Q, const void* xK, const __half* xKs, const void* xV, \
    const __half* xVs, float* pt, CnCrossAttnParams p) { \
    cn_dec_cross_attn_split_impl<CAP>(st, Q, xK, xKs, xV, xVs, pt, p); \
}
CN_DEF_XATTN_SPLIT(1)
CN_DEF_XATTN_SPLIT(3)
CN_DEF_XATTN_SPLIT(5)
CN_DEF_XATTN_SPLIT(8)

// grid (H, M), block 128 (one thread per dim)
extern "C" __global__ void __launch_bounds__(128) cn_dec_cross_attn_reduce_d128(
    const DecState* __restrict__ st,
    const float* __restrict__ partials,
    float* __restrict__ Out,
    CnCrossAttnParams p)
{
    if (!p.is_prefill && st->done) return;
    int h = (int)blockIdx.x, b = (int)blockIdx.y, d = (int)threadIdx.x;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M) return;
    size_t base = ((size_t)b * p.H + h) * XATTN_SPLIT * CN_XATTN_PART;
    float mg = CN_NEG_LARGE;
#pragma unroll
    for (int s = 0; s < XATTN_SPLIT; ++s) {
        if (partials[base + s * CN_XATTN_PART + 129] > 0.0f) mg = fmaxf(mg, partials[base + s * CN_XATTN_PART + 128]);
    }
    float lg = 0.0f, og = 0.0f;
#pragma unroll
    for (int s = 0; s < XATTN_SPLIT; ++s) {
        float ls = partials[base + s * CN_XATTN_PART + 129];
        if (ls > 0.0f) {
            float w = tf_exp2f(partials[base + s * CN_XATTN_PART + 128] - mg);
            lg = fmaf(ls, w, lg);
            og = fmaf(partials[base + s * CN_XATTN_PART + d], w, og);
        }
    }
    Out[(size_t)b * p.D + h * 128 + d] = (lg > 0.0f) ? (og / lg) : 0.0f;
}

// x[M, N] (f32, in place) = max(x, 0); grid ceil(MAX_BEAMS or M * N / 4 / 256), block 256
extern "C" __global__ void cn_dec_relu_f32(
    const DecState* __restrict__ st,
    float* __restrict__ x,
    int N, int M, int is_prefill)
{
    if (!is_prefill && st->done) return;
    int B = is_prefill ? M : st->active_beams;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= (B * N) >> 2) return;
    float4* x4 = reinterpret_cast<float4*>(x);
    float4 v = x4[i];
    x4[i] = make_float4(fmaxf(v.x, 0.0f), fmaxf(v.y, 0.0f), fmaxf(v.z, 0.0f), fmaxf(v.w, 0.0f));
}
