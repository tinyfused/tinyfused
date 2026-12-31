// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Cohere Transcribe 2.0 Nano NVRTC Kernels (tf_cohere2_cuda.cuh)
// Runtime-compiled via NVRTC -> native sm_XX CUBIN (ZERO PyTorch / ONNX / cuDNN!).
//
// Features:
//   1. GPU Mel Spectrogram (exact CohereAsrFeatureExtractor parity: preemph 0.97,
//      center-padded symmetric Hann(400), 512-pt FFT, L2 power, Slaney mel,
//      log(x + 2^-24), Bessel-corrected T-1 normalization)
//   2. GPU 8x DwStridingSubsampling (conv0+SiLU, dw3x3 x2, add_bias_silu, transpose)
//   3. 24-layer Macaron Conformer Encoder (D=768, H=8, Dh=96, SwiGLU=2304):
//      - Register-resident float4 fused AddBias + RMSNorm (64 threads, single read!)
//      - Fused SwiGLU+bias, GLU+bias, BN-folded DWConv1d k=9 + SiLU
//      - Fused QK-Norm + RoPE + split QKV
//      - O(T)-memory Ampere/Ada Tensor Core (`mma.sync.m16n8k16`) FlashAttention-2 (Dh=96,
//        26 KB smem, 2 blocks/SM, ZERO T*T DRAM, ZERO register spills!)
//   4. 4-layer GQA Zero-Sync Autoregressive Decoder (D=1024, NH=8, NKV=4, Dh=128, FFN=3072, V=16384):
//      - FP16 products on tensor cores, with the whole prompt in one pass
//      - Q8_g32 and BF12 2-plane (1.5 B/w) + CSR exact-FP32 escape list, a token at a time,
//        with the RMSNorms fused into the products
//      - 100% CUDA-Graph capturable

#include "tf_cuda_common.cuh"

#define C2_NEG_LARGE (-1e30f)

// =========================================================================
// 1. GPU Mel Spectrogram (exact CohereAsrFeatureExtractor parity)
// =========================================================================
struct C2MelParams {
    int n_samples;
    int n_frames;   // n_samples / hop_len
    int win_len;    // 400
    int hop_len;    // 160
    int n_mels;     // 128
    float preemph;  // 0.97
};

extern "C" __global__ void c2_mel_stft(
    const float* __restrict__ audio,
    const float* __restrict__ hann,    // [400] symmetric Hann (periodic=False)
    const float* __restrict__ mel_fb,  // [128, 257]
    float* __restrict__ mel_raw,       // [n_frames, 128]
    C2MelParams p)
{
    int frame = (int)blockIdx.x;
    if (frame >= p.n_frames) return;
    int tid = (int)threadIdx.x; // 0..255

    __shared__ float re[512];
    __shared__ float im[512];

    int base_idx = frame * p.hop_len - 256;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int k = tid + pass * 256;
        float val = 0.0f;
        if (k >= 56 && k < 456) {
            int idx = base_idx + k;
            if (idx >= 0 && idx < p.n_samples) {
                float v = audio[idx];
                if (idx > 0) v -= p.preemph * audio[idx - 1];
                val = v * hann[k - 56];
            }
        }
        unsigned int rev = __brev((unsigned int)k) >> 23;
        re[rev] = val;
        im[rev] = 0.0f;
    }
    __syncthreads();

    // 9 radix-2 stages (256 butterflies/stage)
    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        int half_len = 1 << stage;
        int full_len = half_len << 1;
        int group = tid >> stage;
        int j = tid & (half_len - 1);
        int i0 = group * full_len + j;
        int i1 = i0 + half_len;

        float angle = -6.2831853071795864769f * (float)j / (float)full_len;
        float wi, wr;
        sincosf(angle, &wi, &wr);

        float r0 = re[i0], m0 = im[i0];
        float r1 = re[i1], m1 = im[i1];
        float tr = wr * r1 - wi * m1;
        float ti = wr * m1 + wi * r1;

        re[i0] = r0 + tr;
        im[i0] = m0 + ti;
        re[i1] = r0 - tr;
        im[i1] = m0 - ti;
        __syncthreads();
    }

    // Power spectrum re^2 + im^2 stored into im[0..256]
    {
        float r = re[tid], m = im[tid];
        im[tid] = fmaf(r, r, m * m);
        if (tid == 0) {
            float r256 = re[256], m256 = im[256];
            im[256] = fmaf(r256, r256, m256 * m256);
        }
    }
    __syncthreads();

    if (tid < p.n_mels) {
        const float* fb = mel_fb + (size_t)tid * 257;
        float acc = 0.0f;
        for (int k = 0; k < 257; ++k) {
            acc = fmaf(fb[k], im[k], acc);
        }
        mel_raw[(size_t)frame * p.n_mels + tid] = logf(acc + 5.960464477539063e-8f);
    }
}

extern "C" __global__ void c2_mel_norm(
    const float* __restrict__ mel_raw,
    float* __restrict__ mel_norm,
    C2MelParams p)
{
    int m = (int)blockIdx.x;
    if (m >= p.n_mels) return;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    int T = p.n_frames;
    int M = p.n_mels;

    float sum = 0.0f;
    for (int t = tid; t < T; t += tpg) sum += mel_raw[(size_t)t * M + m];
    __shared__ float s_mean[32], s_sq[32];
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
// 2. GPU 8x DwStridingSubsampling (SiLU activation)
// =========================================================================
struct C2SubConvParams {
    int T_in, F_in;
    int T_out, F_out;
    int C;
};

extern "C" __global__ void c2_sub_conv0_silu(
    const float* __restrict__ x,
    const float* __restrict__ w, // [256, 9]
    const float* __restrict__ b, // [256]
    __half* __restrict__ y,      // [T_out, F_out, 256]
    C2SubConvParams p)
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
                if (fi >= 0 && fi < p.F_in) {
                    acc = fmaf(xr[fi], wc[kt * 3 + kf], acc);
                }
            }
        }
    }
    y[((size_t)to * p.F_out + fo) * p.C + c] = __float2half(tf_siluf(acc));
}

extern "C" __global__ void c2_sub_dw(
    const __half* __restrict__ x,
    const float* __restrict__ w, // [256, 9]
    const float* __restrict__ b, // [256]
    __half* __restrict__ y,
    C2SubConvParams p)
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

extern "C" __global__ void c2_add_bias_silu_f16(
    __half* __restrict__ x,      // [M, C]
    const float* __restrict__ b, // [C]
    int M, int C)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= C || r >= M) return;
    __half* p = x + (size_t)r * C + c4;
    float4 v = tf_load_half4_as_float4(p);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    float4 out = make_float4(
        tf_siluf(v.x + bv.x),
        tf_siluf(v.y + bv.y),
        tf_siluf(v.z + bv.z),
        tf_siluf(v.w + bv.w));
    tf_store_float4_as_half4(p, out);
}

extern "C" __global__ void c2_sub_transpose(
    const __half* __restrict__ src, // [T, F=16, C=256]
    __half* __restrict__ dst,       // [T, C=256, F=16]
    C2SubConvParams p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int f = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int t = (int)blockIdx.z;
    if (c >= p.C || f >= p.F_out || t >= p.T_out) return;
    dst[((size_t)t * p.C + c) * p.F_out + f] = src[((size_t)t * p.F_out + f) * p.C + c];
}

extern "C" __global__ void c2_add_bias_f32(
    float* __restrict__ x,       // [M, D]
    const float* __restrict__ b, // [D]
    int M, int D)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= D || r >= M) return;
    float4* xp = reinterpret_cast<float4*>(x + (size_t)r * D + c4);
    float4 v = *xp;
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    *xp = make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w);
}

// =========================================================================
// 3. Register-Resident Float4 Encoder Fused AddBias + RMSNorm (D=768, 64t)
//    Single global read of x, 2-warp shuffle, fused write to x + y_f16 (+ y_f32)!
// =========================================================================
extern "C" __global__ void c2_add_bias_rmsnorm_768(
    float* __restrict__ x,          // [T, 768] in-place residual += bias
    const float* __restrict__ bias, // [768] (nullptr -> skip add)
    const float* __restrict__ w,    // [768]
    __half* __restrict__ y_f16,     // [T, 768]
    float* __restrict__ y_f32,      // [T, 768] (optional, nullptr to skip)
    int T, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x; // 0..63 (2 warps, 3 float4s/thread = 192 float4s = 768!)

    float4* xr4 = reinterpret_cast<float4*>(x + (size_t)row * 768);
    const float4* w4 = reinterpret_cast<const float4*>(w);

    float4 v0 = xr4[tid];
    float4 v1 = xr4[tid + 64];
    float4 v2 = xr4[tid + 128];

    if (bias != nullptr) {
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4 b0 = b4[tid], b1 = b4[tid + 64], b2 = b4[tid + 128];
        v0 = make_float4(v0.x + b0.x, v0.y + b0.y, v0.z + b0.z, v0.w + b0.w);
        v1 = make_float4(v1.x + b1.x, v1.y + b1.y, v1.z + b1.z, v1.w + b1.w);
        v2 = make_float4(v2.x + b2.x, v2.y + b2.y, v2.z + b2.z, v2.w + b2.w);
        xr4[tid]       = v0;
        xr4[tid + 64]  = v1;
        xr4[tid + 128] = v2;
    }

    float sq = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
             + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w)
             + (v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w);

    __shared__ float s_sq[2];
    sq = tf_warp_sum(sq);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1]) * (1.0f / 768.0f) + eps);

    __half* yh = y_f16 + (size_t)row * 768;
    float4* yf4 = y_f32 ? reinterpret_cast<float4*>(y_f32 + (size_t)row * 768) : nullptr;

    #define STORE_RMS4(v, idx) do { \
        float4 ww = w4[idx]; \
        float4 o = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w); \
        tf_store_float4_as_half4(yh + (idx) * 4, o); \
        if (yf4) yf4[idx] = o; \
    } while (0)

    STORE_RMS4(v0, tid);
    STORE_RMS4(v1, tid + 64);
    STORE_RMS4(v2, tid + 128);
    #undef STORE_RMS4
}

// =========================================================================
// 4. Encoder SwiGLU+Bias, Conv GLU+Bias, DWConv1d k=9 + Folded BN + SiLU
// =========================================================================
extern "C" __global__ void c2_swiglu_bias_f16(
    const __half* __restrict__ src,  // [T, 2*D]
    const float* __restrict__ bias,  // [2*D]
    __half* __restrict__ dst,        // [T, D]
    int T, int D)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= D || t >= T) return;
    size_t row2 = (size_t)t * (2 * D);
    float4 g = tf_load_half4_as_float4(src + row2 + c4);
    float4 u = tf_load_half4_as_float4(src + row2 + D + c4);
    float4 gb = *reinterpret_cast<const float4*>(bias + c4);
    float4 ub = *reinterpret_cast<const float4*>(bias + D + c4);
    float4 o = make_float4(
        tf_siluf(g.x + gb.x) * (u.x + ub.x),
        tf_siluf(g.y + gb.y) * (u.y + ub.y),
        tf_siluf(g.z + gb.z) * (u.z + ub.z),
        tf_siluf(g.w + gb.w) * (u.w + ub.w));
    tf_store_float4_as_half4(dst + (size_t)t * D + c4, o);
}

extern "C" __global__ void c2_glu_bias_f16(
    const __half* __restrict__ src,  // [T, 2*D]
    const float* __restrict__ bias,  // [2*D]
    __half* __restrict__ dst,        // [T, D]
    int T, int D)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= D || t >= T) return;
    size_t row2 = (size_t)t * (2 * D);
    float4 a = tf_load_half4_as_float4(src + row2 + c4);
    float4 b = tf_load_half4_as_float4(src + row2 + D + c4);
    float4 ab = *reinterpret_cast<const float4*>(bias + c4);
    float4 bb = *reinterpret_cast<const float4*>(bias + D + c4);
    float4 o = make_float4(
        (a.x + ab.x) * tf_sigmoidf(b.x + bb.x),
        (a.y + ab.y) * tf_sigmoidf(b.y + bb.y),
        (a.z + ab.z) * tf_sigmoidf(b.z + bb.z),
        (a.w + ab.w) * tf_sigmoidf(b.w + bb.w));
    tf_store_float4_as_half4(dst + (size_t)t * D + c4, o);
}

extern "C" __global__ void c2_dwconv1d_k9_silu(
    const __half* __restrict__ x,    // [T, D=768]
    const float* __restrict__ dw_w,  // [D, 9]
    const float* __restrict__ dw_b,  // [D]
    __half* __restrict__ y,          // [T, D]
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
        if (ti >= 0 && ti < T) {
            acc = fmaf(__half2float(x[(size_t)ti * D + c]), wc[k], acc);
        }
    }
    y[(size_t)t * D + c] = __float2half(tf_siluf(acc));
}

// =========================================================================
// 5. Encoder Self-Attention (H=8, Dh=96): QK-Norm + RoPE + Tensor Core O(T) FlashAttn-2
// =========================================================================
extern "C" __global__ void c2_enc_qkv_qknorm_rope(
    const __half* __restrict__ QKV,     // [T, 2304]
    const float* __restrict__ qn_w,     // [96]
    const float* __restrict__ kn_w,     // [96]
    const float* __restrict__ inv_freq, // [48]
    __half* __restrict__ Qh,            // [8, T, 96]
    __half* __restrict__ Kh,            // [8, T, 96]
    __half* __restrict__ Vh,            // [8, T, 96]
    int T, float eps)
{
    int t = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (t >= T || h >= 8) return;
    int d = (int)threadIdx.x; // 0..95 (3 warps)
    int wid = d >> 5;
    int lane = d & 31;

    size_t src_base = (size_t)t * 2304 + (size_t)h * 96 + d;
    size_t dst_off  = ((size_t)h * T + t) * 96 + d;

    float qv = __half2float(QKV[src_base]);
    float kv = __half2float(QKV[src_base + 768]);
    Vh[dst_off] = QKV[src_base + 1536];

    __shared__ float s_q[3], s_k[3];
    float sq = tf_warp_sum(qv * qv);
    float sk = tf_warp_sum(kv * kv);
    if (lane == 0) { s_q[wid] = sq; s_k[wid] = sk; }
    __syncthreads();

    float tot_q = s_q[0] + s_q[1] + s_q[2];
    float tot_k = s_k[0] + s_k[1] + s_k[2];
    float qn = qv * rsqrtf(tot_q * (1.0f / 96.0f) + eps) * qn_w[d];
    float kn = kv * rsqrtf(tot_k * (1.0f / 96.0f) + eps) * kn_w[d];

    __shared__ float tq[96], tk[96];
    tq[d] = qn;
    tk[d] = kn;
    __syncthreads();

    int pair = (d < 48) ? d : (d - 48);
    float ang = (float)t * inv_freq[pair];
    float s, c;
    sincosf(ang, &s, &c);
    float qrot = (d < 48) ? -tq[d + 48] : tq[d - 48];
    float krot = (d < 48) ? -tk[d + 48] : tk[d - 48];

    Qh[dst_off] = __float2half(fmaf(qn, c, qrot * s));
    Kh[dst_off] = __float2half(fmaf(kn, c, krot * s));
}

// O(T)-memory Ampere/Ada Tensor Core (`mma.sync.m16n8k16`) FlashAttention-2 (Dh=96)!
// Grid: ((T+63)/64, 8, 1), Block: 128 threads (4 warps x 16 Q rows = 64 Q rows, BN=64 K rows).
// Shared memory: sQ[64*104] + sKV[64*104] = 26 KB -> 2 blocks/SM, ZERO T*T DRAM, ZERO spills!
extern "C" __global__ void __launch_bounds__(128, 2) c2_enc_flash_attn_96(
    const __half* __restrict__ Qh, // [8, T, 96]
    const __half* __restrict__ Kh, // [8, T, 96]
    const __half* __restrict__ Vh, // [8, T, 96]
    __half* __restrict__ Out,      // [T, 768]
    int T, float scale)
{
    int i0 = (int)blockIdx.x * 64;
    int h  = (int)blockIdx.y;
    if (i0 >= T || h >= 8) return;

    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    const __half* Q_base = Qh + (size_t)h * T * 96;
    const __half* K_base = Kh + (size_t)h * T * 96;
    const __half* V_base = Vh + (size_t)h * T * 96;

#if TF_HAS_MMA_SM75
    constexpr int SD = 104; // 96 + 8 padding (16B aligned, bank-conflict-free)
    __shared__ __half sQ[64 * SD];
    __shared__ __half sKV[64 * SD];

    // Load Q tile [64, 96] -> 768 uint4s across 128 threads = 6 iterations
    #pragma unroll
    for (int it = 0; it < 6; ++it) {
        int idx = tid + it * 128;
        int r = idx / 12;
        int c8 = (idx - r * 12) * 8;
        int gi = i0 + r;
        uint4 v = (gi < T)
            ? *reinterpret_cast<const uint4*>(Q_base + (size_t)gi * 96 + c8)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sQ + r * SD + c8) = v;
    }
    __syncthreads();

    float O[12][4];
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }
    float m0 = C2_NEG_LARGE, m1 = C2_NEG_LARGE;
    float l0 = 0.0f, l1 = 0.0f;

    int group = lane >> 2;
    int t4    = lane & 3;
    int q_row_ld = wid * 16 + (lane & 15);
    int q_col_ld = (lane >> 4) * 8;
    int k_row_ld = (lane & 7) + ((lane >> 4) * 8);
    int k_col_ld = ((lane >> 3) & 1) * 8;
    int v_row_ld = lane & 15;
    int v_col_ld = (lane >> 4) * 8;

    for (int j0 = 0; j0 < T; j0 += 64) {
        // 1. Load K tile [64, 96] into sKV
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int idx = tid + it * 128;
            int r = idx / 12;
            int c8 = (idx - r * 12) * 8;
            int gj = j0 + r;
            uint4 v = (gj < T)
                ? *reinterpret_cast<const uint4*>(K_base + (size_t)gj * 96 + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sKV + r * SD + c8) = v;
        }
        __syncthreads();

        // 2. S[16, 64] = Q_warp[16, 96] @ sKV[64, 96]^T via Tensor Cores
        float S[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            S[nt][0] = 0.0f; S[nt][1] = 0.0f; S[nt][2] = 0.0f; S[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int kk = 0; kk < 96; kk += 16) {
            unsigned int a0, a1, a2, a3;
            tf_ldmatrix_x4(a0, a1, a2, a3, sQ + q_row_ld * SD + kk + q_col_ld);
            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                unsigned int b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sKV + (nt * 8 + k_row_ld) * SD + kk + k_col_ld);
                tf_mma_m16n8k16_f16_f32_compat(
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    S[nt+1][0], S[nt+1][1], S[nt+1][2], S[nt+1][3],
                    a0, a1, a2, a3, b2, b3,
                    S[nt+1][0], S[nt+1][1], S[nt+1][2], S[nt+1][3]);
            }
        }

        // 3. Scale, mask out-of-bounds keys, and online softmax in registers
        float tm0 = C2_NEG_LARGE, tm1 = C2_NEG_LARGE;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = j0 + nt * 8 + t4 * 2;
            int c1 = c0 + 1;
            float s0 = (c0 < T) ? (S[nt][0] * scale) : C2_NEG_LARGE;
            float s1 = (c1 < T) ? (S[nt][1] * scale) : C2_NEG_LARGE;
            float s2 = (c0 < T) ? (S[nt][2] * scale) : C2_NEG_LARGE;
            float s3 = (c1 < T) ? (S[nt][3] * scale) : C2_NEG_LARGE;
            S[nt][0] = s0; S[nt][1] = s1; S[nt][2] = s2; S[nt][3] = s3;
            tm0 = fmaxf(tm0, fmaxf(s0, s1));
            tm1 = fmaxf(tm1, fmaxf(s2, s3));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        float m0_new = fmaxf(m0, tm0);
        float m1_new = fmaxf(m1, tm1);
        float alpha0 = (m0 <= -1e29f) ? 0.0f : tf_expf(m0 - m0_new);
        float alpha1 = (m1 <= -1e29f) ? 0.0f : tf_expf(m1 - m1_new);

        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            O[dt][0] *= alpha0; O[dt][1] *= alpha0;
            O[dt][2] *= alpha1; O[dt][3] *= alpha1;
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = j0 + nt * 8 + t4 * 2;
            int c1 = c0 + 1;
            float p0 = (c0 < T) ? tf_expf(S[nt][0] - m0_new) : 0.0f;
            float p1 = (c1 < T) ? tf_expf(S[nt][1] - m0_new) : 0.0f;
            float p2 = (c0 < T) ? tf_expf(S[nt][2] - m1_new) : 0.0f;
            float p3 = (c1 < T) ? tf_expf(S[nt][3] - m1_new) : 0.0f;
            S[nt][0] = p0; S[nt][1] = p1; S[nt][2] = p2; S[nt][3] = p3;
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

        // 4. Load V tile [64, 96] into sKV
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            int idx = tid + it * 128;
            int r = idx / 12;
            int c8 = (idx - r * 12) * 8;
            int gj = j0 + r;
            uint4 v = (gj < T)
                ? *reinterpret_cast<const uint4*>(V_base + (size_t)gj * 96 + c8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sKV + r * SD + c8) = v;
        }
        __syncthreads();

        // 5. O[16, 96] += P[16, 64] @ sKV[64, 96] via register-packed A & ldmatrix.x4.trans!
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned int a0 = tf_pack_f32x2_to_f16x2(S[2*ks][0],   S[2*ks][1]);
            unsigned int a1 = tf_pack_f32x2_to_f16x2(S[2*ks][2],   S[2*ks][3]);
            unsigned int a2 = tf_pack_f32x2_to_f16x2(S[2*ks+1][0], S[2*ks+1][1]);
            unsigned int a3 = tf_pack_f32x2_to_f16x2(S[2*ks+1][2], S[2*ks+1][3]);
            int kk = ks * 16;
            #pragma unroll
            for (int dt = 0; dt < 12; dt += 2) {
                unsigned int b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, sKV + (kk + v_row_ld) * SD + dt * 8 + v_col_ld);
                tf_mma_m16n8k16_f16_f32_compat(
                    O[dt][0], O[dt][1], O[dt][2], O[dt][3],
                    a0, a1, a2, a3, b0, b1,
                    O[dt][0], O[dt][1], O[dt][2], O[dt][3]);
                tf_mma_m16n8k16_f16_f32_compat(
                    O[dt+1][0], O[dt+1][1], O[dt+1][2], O[dt+1][3],
                    a0, a1, a2, a3, b2, b3,
                    O[dt+1][0], O[dt+1][1], O[dt+1][2], O[dt+1][3]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize & store directly as __half2 to flat Out[T, 768]
    float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    int r0 = i0 + wid * 16 + group;
    int r1 = r0 + 8;
    int c_off = h * 96 + t4 * 2;
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        if (r0 < T) {
            *reinterpret_cast<__half2*>(Out + (size_t)r0 * 768 + c_off + dt * 8) =
                __floats2half2_rn(O[dt][0] * inv_l0, O[dt][1] * inv_l0);
        }
        if (r1 < T) {
            *reinterpret_cast<__half2*>(Out + (size_t)r1 * 768 + c_off + dt * 8) =
                __floats2half2_rn(O[dt][2] * inv_l1, O[dt][3] * inv_l1);
        }
    }
#else
    // Portable fallback for SM < 80
    for (int q_step = 0; q_step < 16; ++q_step) {
        int i = i0 + wid * 16 + q_step;
        if (i >= T) continue;
        bool active = (lane < 24);
        int d4 = lane * 4;
        float4 q4 = active ? tf_load_half4_as_float4(Q_base + (size_t)i * 96 + d4) : make_float4(0,0,0,0);
        q4.x *= scale; q4.y *= scale; q4.z *= scale; q4.w *= scale;
        float m_i = C2_NEG_LARGE, l_i = 0.0f;
        float4 acc = make_float4(0,0,0,0);
        for (int j = 0; j < T; ++j) {
            float4 kj = active ? tf_load_half4_as_float4(K_base + (size_t)j * 96 + d4) : make_float4(0,0,0,0);
            float score = tf_warp_sum(tf_dot4(q4, kj));
            float mn = fmaxf(m_i, score);
            float al = (m_i <= -1e29f) ? 0.0f : tf_expf(m_i - mn);
            float w  = tf_expf(score - mn);
            l_i = fmaf(l_i, al, w);
            float4 vj = active ? tf_load_half4_as_float4(V_base + (size_t)j * 96 + d4) : make_float4(0,0,0,0);
            acc = make_float4(fmaf(acc.x, al, w*vj.x), fmaf(acc.y, al, w*vj.y), fmaf(acc.z, al, w*vj.z), fmaf(acc.w, al, w*vj.w));
            m_i = mn;
        }
        if (active) {
            float inv = 1.0f / fmaxf(l_i, 1e-30f);
            tf_store_float4_as_half4(Out + (size_t)i * 768 + h * 96 + d4,
                make_float4(acc.x*inv, acc.y*inv, acc.z*inv, acc.w*inv));
        }
    }
#endif
}

// =========================================================================
// 6. Decoder Cross-KV Precomputation (from folded bridge @ enc_out)
// =========================================================================
extern "C" __global__ void c2_cross_kv_prep(
    const __half* __restrict__ XKV, // [S, 2048]
    const float* __restrict__ xkn,  // [128]
    __half* __restrict__ XK,        // [4, 8, S, 128]
    __half* __restrict__ XV,        // [4, 8, S, 128]
    int S, int layer_idx, float eps)
{
    int s = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    if (s >= S || h >= 8) return;
    int d = (int)threadIdx.x; // 0..127 (4 warps)
    int wid = d >> 5;
    int lane = d & 31;

    float kv = __half2float(XKV[(size_t)s * 2048 + h * 128 + d]);
    __half vv = XKV[(size_t)s * 2048 + 1024 + h * 128 + d];

    __shared__ float s_k[4];
    float sk = tf_warp_sum(kv * kv);
    if (lane == 0) s_k[wid] = sk;
    __syncthreads();
    float tot_k = s_k[0] + s_k[1] + s_k[2] + s_k[3];
    float kn = kv * rsqrtf(tot_k * (1.0f / 128.0f) + eps) * xkn[d];

    size_t out_off = (((size_t)layer_idx * 8 + h) * S + s) * 128 + d;
    XK[out_off] = __float2half(kn);
    XV[out_off] = vv;
}

// =========================================================================
// 7. Zero-Sync CUDA-Graph-Capturable 4L GQA Autoregressive Decoder
//    quant_mode: 0 = FP16 (tf_project_tiles), 1 = Q8_g32 (zero-I2F __half2),
//                2 = BF12 2-plane + CSR exact-FP32 escape list!
// =========================================================================
struct C2DecState {
    int pos;
    int n_prefix;
    int max_pos;
    int enc_len;
    int cur_token;
    int eos_id;
    int n_emitted;
    int done;                   // 0 running, 1 finished, -1 invalid decoder token
    int quant_mode;             // 0=fp16, 1=q8_g32, 2=bf12
    int max_cache_len;
    int stop_after_first_logits;
    float eps;
};

struct BF12Ptrs {
    const uint8_t* p0;
    const uint8_t* p1;
    const uint8_t* ebase;
    const int32_t* esc_ptr;
    const int32_t* esc_col;
    const float*   esc_val;
};

// Dot-product helpers for K multiple of 256 (1024 -> 4 iters, 3072 -> 12 iters):
// 32 lanes x 8 elems/iter = 256 elems/iter!
__device__ __forceinline__ float c2_dot_q8_k256(const int8_t* w_row, const __half* s_row, const float* x_vec, int K, int lane) {
    float acc = 0.0f;
    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        float sc = __half2float(s_row[gk >> 5]);
        uint2 w8 = tf_ld_cs_u2(w_row + gk);
        float4 w0 = tf_q8x4_to_float4(w8.x);
        float4 w1 = tf_q8x4_to_float4(w8.y);
        float4 x0 = *reinterpret_cast<const float4*>(x_vec + gk);
        float4 x1 = *reinterpret_cast<const float4*>(x_vec + gk + 4);
        acc = fmaf(sc, tf_dot4(w0, x0) + tf_dot4(w1, x1), acc);
    }
    return acc;
}

__device__ __forceinline__ float c2_dot_bf12_k256(BF12Ptrs bf, int row, const float* x_vec, int K, int lane) {
    const uint8_t* p0_row = bf.p0 + (size_t)row * K;
    const uint8_t* p1_row = bf.p1 + (size_t)row * (K >> 1);
    uint32_t eb_m1 = (uint32_t)bf.ebase[row];
    float acc = 0.0f;
    int lane8 = lane << 3;
    for (int base = 0; base < K; base += 256) {
        int gk = base + lane8;
        uint2 p0_8 = tf_ld_cs_u2(p0_row + gk);
        uint32_t p1_8 = tf_ld_cs_u32(p1_row + (gk >> 1));
        float4 w0 = tf_bf12x4_to_float4(p0_8.x, p1_8 & 0xFFFFu, eb_m1);
        float4 w1 = tf_bf12x4_to_float4(p0_8.y, p1_8 >> 16, eb_m1);
        float4 x0 = *reinterpret_cast<const float4*>(x_vec + gk);
        float4 x1 = *reinterpret_cast<const float4*>(x_vec + gk + 4);
        acc += tf_dot4(w0, x0) + tf_dot4(w1, x1);
    }
    int es0 = bf.esc_ptr[row];
    int es1 = bf.esc_ptr[row + 1];
    for (int idx = es0 + lane; idx < es1; idx += 32) {
        acc = fmaf(bf.esc_val[idx], x_vec[bf.esc_col[idx]], acc);
    }
    return acc;
}

// The rows a kernel works on: `count` prompt tokens from position `first`, or the current token if first is -1.
struct C2Rows { int count, first; };
__device__ __forceinline__ bool c2_idle(const C2DecState* st, C2Rows r) { return r.first < 0 && st->done; }

// An FP16 matrix laid out for tf_project_tiles. scale: of tf_pack12, or 0 for weights of 16 bits.
struct C2Tiles { const void* w; float scale; };
extern "C" __global__ void c2_dec_survey12(const unsigned* src, int pairs, unsigned* top, unsigned* finer) { tf_survey12(src, pairs, top, finer); }
extern "C" __global__ void c2_dec_pack12(const __half* src, uint4* dst, int N, int K, float power, int order) {
    tf_pack12(src, dst, N, K, power, [&](int n) { return order == 2 ? tf_swiglu_row(n, N) : n; });
}

// Lays an FP16 matrix out for tf_project_tiles or back. order 2: from rows, in the order of tf_swiglu_row.
extern "C" __global__ void c2_dec_retile(const unsigned* src, unsigned* dst, unsigned* tail, int N, int K, int order) {
    if (order < 2) { tf_retile(src, dst, tail, N, K, order); return; }
    const int at = (int)(blockIdx.x * blockDim.x + threadIdx.x), row = at / (K / 2), col = at % (K / 2);
    if (row < N) *const_cast<unsigned*>(tf_tile_at(dst, tail, N, K, row, col * 2)) = src[(size_t)tf_swiglu_row(row, N) * (K / 2) + col];
}

// The embedding of a token, two values per thread of 512
__device__ __forceinline__ void c2_embed(C2Tiles embed, int token, float* x) {
    const int col = (int)threadIdx.x * 2;
    reinterpret_cast<float2*>(x)[threadIdx.x] = embed.scale != 0.0f ? tf_pair12(embed.w, 1024, token, col, embed.scale)
        : __half22float2(*reinterpret_cast<const __half2*>(tf_tile_at(embed.w, nullptr, 16384, 1024, token, col)));
}

// grid (rows), block 512
extern "C" __global__ void c2_dec_init_embed(const int* __restrict__ prefix_ids, C2Tiles embed, float* __restrict__ dec_x, C2Rows r) {
    c2_embed(embed, prefix_ids[r.first + blockIdx.x], dec_x + (size_t)blockIdx.x * 1024);
}

// FP16 RMSNorm. Grid (rows), block 128
extern "C" __global__ void c2_dec_rms(const C2DecState* __restrict__ st, const float* __restrict__ x, const float4* __restrict__ w, float* __restrict__ y, C2Rows r) {
    const int tid = (int)threadIdx.x;
    __shared__ float sums[4];
    const float4* at = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * 1024) + tid;
    const float4 v[2] = { at[0], at[128] }, wv[2] = { w[tid], w[tid + 128] };
    if (c2_idle(st, r)) return;
    const float sum = tf_warp_sum(tf_dot4(v[0], v[0]) + tf_dot4(v[1], v[1]));
    if ((tid & 31) == 0) sums[tid >> 5] = sum;
    __syncthreads();
    const float inv = rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) * (1.0f / 1024.0f) + st->eps);
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        reinterpret_cast<float4*>(y + (size_t)blockIdx.x * 1024)[tid + 128 * i] =
            make_float4(v[i].x * inv * wv[i].x, v[i].y * inv * wv[i].y, v[i].z * inv * wv[i].z, v[i].w * inv * wv[i].w);
}

// Products with FP16 matrices of N = 16 * gridDim.x rows. Grid (N / 16, rows / 8), 32 threads for every 256 of K.
// epi: 0 store, 1 add to Y, 2 SwiGLU (see order 2 of c2_dec_retile)
template <int BITS>
__device__ __forceinline__ void c2_project(const C2DecState* st, const float* X, C2Tiles W, float* Y, int K, int epi, C2Rows r) {
    const int N = (int)gridDim.x * 16, b0 = (int)blockIdx.y * 8, rows = min(8, r.count - b0);
    float gate[2] = {};
    tf_project_tiles<16, BITS>(X + (size_t)b0 * K, reinterpret_cast<const uint4*>(W.w), nullptr, nullptr, epi == 1 ? Y + (size_t)b0 * N : nullptr, N, K, rows,
        [&] { return c2_idle(st, r) ? 0 : rows; },
        [&](int n, int b, float y) {
            if (epi != 2) Y[(size_t)(b0 + b) * N + n] = y;
            else if ((n & 8) == 0) gate[b & 1] = tf_siluf(y);
            else Y[(size_t)(b0 + b) * (N / 2) + (n >> 4) * 8 + (n & 7)] = gate[b & 1] * y;
        }, BITS == 12 ? W.scale : 1.0f);
}
extern "C" __global__ void c2_dec_project(const C2DecState* __restrict__ st, const float* __restrict__ X, C2Tiles W, float* __restrict__ Y, int K, int epi, C2Rows r) {
    c2_project<16>(st, X, W, Y, K, epi, r);
}
extern "C" __global__ void c2_dec_project12(const C2DecState* __restrict__ st, const float* __restrict__ X, C2Tiles W, float* __restrict__ Y, int K, int epi, C2Rows r) {
    c2_project<12>(st, X, W, Y, K, epi, r);
}

// Logits of one row, the largest of each block and its token. Grid (1024), block 128
template <int BITS>
__device__ __forceinline__ void c2_head(const C2DecState* st, const float* X, C2Tiles W, float* tg_max_val, int* tg_max_idx, float* logits) {
    float top = -INFINITY;
    int token = 0x7FFFFFFF;
    tf_project_tiles<16, BITS>(X, reinterpret_cast<const uint4*>(W.w), nullptr, nullptr, nullptr, 16384, 1024, 1, [&] { return st->done ? 0 : 1; },
        [&](int n, int, float y) {
            if (st->stop_after_first_logits) logits[n] = y;
            if (y > top) { top = y; token = n; }
        }, BITS == 12 ? W.scale : 1.0f);
    if (threadIdx.x >= 32 || st->done) return;
    const float best = tf_warp_max(top);
    token = tf_warp_min_i(top == best ? token : 0x7FFFFFFF);
    if (threadIdx.x == 0) { tg_max_val[blockIdx.x] = best; tg_max_idx[blockIdx.x] = token; }
}
extern "C" __global__ void c2_dec_head(const C2DecState* __restrict__ st, const float* __restrict__ X, C2Tiles W, float* __restrict__ tg_max_val, int* __restrict__ tg_max_idx, float* __restrict__ logits) {
    c2_head<16>(st, X, W, tg_max_val, tg_max_idx, logits);
}
extern "C" __global__ void c2_dec_head12(const C2DecState* __restrict__ st, const float* __restrict__ X, C2Tiles W, float* __restrict__ tg_max_val, int* __restrict__ tg_max_idx, float* __restrict__ logits) {
    c2_head<12>(st, X, W, tg_max_val, tg_max_idx, logits);
}

// QK-norm of heads of 128 and, for self-attention (cache != nullptr), the rotation by the position. Grid (12 or 8, rows),
// block 128: blocks 0 to 7 have the queries, 8 to 11 the keys and values, which go to the cache.
extern "C" __global__ void c2_dec_heads(const C2DecState* __restrict__ st, const float* __restrict__ X, const float* __restrict__ qn, const float* __restrict__ kn,
                                        const float* __restrict__ inv_freq, float* __restrict__ Q, __half* __restrict__ K_cache, __half* __restrict__ V_cache,
                                        int layer, C2Rows r) {
    const int h = (int)blockIdx.x, b = (int)blockIdx.y, t = (int)threadIdx.x;
    const bool key = h >= 8;
    __shared__ float sums[4], held[128];
    const float* x = X + (size_t)b * (K_cache ? 2048 : 1024) + h * 128 + t;
    const float v = *x, w = key ? kn[t] : qn[t], value = key ? x[512] : 0.0f, freq = K_cache ? inv_freq[t & 63] : 0.0f;
    if (c2_idle(st, r)) return;
    const float sum = tf_warp_sum(v * v);
    if ((t & 31) == 0) sums[t >> 5] = sum;
    __syncthreads();
    const float y = v * rsqrtf((sums[0] + sums[1] + sums[2] + sums[3]) * (1.0f / 128.0f) + st->eps) * w;
    if (!K_cache) { Q[(size_t)b * 1024 + h * 128 + t] = y; return; }
    held[t] = y;
    __syncthreads();
    const int pos = r.first < 0 ? st->pos : r.first + b;
    float s, c;
    sincosf((float)pos * freq, &s, &c);
    const float turned = fmaf(y, c, (t < 64 ? -held[t + 64] : held[t - 64]) * s);
    if (!key) { Q[(size_t)b * 1024 + h * 128 + t] = turned; return; }
    const size_t at = (((size_t)layer * 4 + h - 8) * st->max_cache_len + pos) * 128 + t;
    K_cache[at] = __float2half(turned);
    V_cache[at] = __float2half(value);
}

// High-occupancy 1-row/warp x 4-warps (128t = 4 rows/block -> 256..512 blocks on L4!)
// Fused RMSNorm(dec_x, norm_w) -> smem xs[1024] + GEMV [N, 1024]
extern "C" __global__ void __launch_bounds__(128) c2_dec_gemv_rms_k1024(
    const C2DecState* __restrict__ st,
    const float* __restrict__ dec_x,
    const float* __restrict__ norm_w,
    const void* __restrict__ W_raw,
    const __half* __restrict__ S_raw,
    BF12Ptrs bf,
    float* __restrict__ y_out,
    int N)
{
    if (st->done) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_sq[4];
    __shared__ float xs[1024];

    // Vectorized float4 RMSNorm: 128 threads x 2 float4s = 1024 floats!
    const float4* x4 = reinterpret_cast<const float4*>(dec_x);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 128];
    float sq = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
             + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
    sq = tf_warp_sum(sq);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1024.0f) + st->eps);

    float4 nw0 = w4[tid], nw1 = w4[tid + 128];
    xs4[tid]       = make_float4(v0.x*inv*nw0.x, v0.y*inv*nw0.y, v0.z*inv*nw0.z, v0.w*inv*nw0.w);
    xs4[tid + 128] = make_float4(v1.x*inv*nw1.x, v1.y*inv*nw1.y, v1.z*inv*nw1.z, v1.w*inv*nw1.w);
    __syncthreads();

    int row = (int)blockIdx.x * 4 + wid;
    if (row >= N) return;

    int qm = st->quant_mode;
    float acc = 0.0f;
    if (qm == 1) {
        acc = c2_dot_q8_k256(reinterpret_cast<const int8_t*>(W_raw) + (size_t)row * 1024, S_raw + (size_t)row * 32, xs, 1024, lane);
    } else {
        acc = c2_dot_bf12_k256(bf, row, xs, 1024, lane);
    }
    acc = tf_warp_sum(acc);
    if (lane == 0) y_out[row] = acc;
}

// Residual GEMV (K=1024 or K=3072 -> N=1024): 1 row/warp x 4 warps = 256 blocks!
extern "C" __global__ void __launch_bounds__(128) c2_dec_gemv_res(
    const C2DecState* __restrict__ st,
    const float* __restrict__ x_in,
    const void* __restrict__ W_raw,
    const __half* __restrict__ S_raw,
    BF12Ptrs bf,
    float* __restrict__ dec_x,
    int K)
{
    if (st->done) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int row  = (int)blockIdx.x * 4 + wid;
    if (row >= 1024) return;

    int qm = st->quant_mode;
    float acc = 0.0f;
    if (qm == 1) {
        acc = c2_dot_q8_k256(reinterpret_cast<const int8_t*>(W_raw) + (size_t)row * K, S_raw + (size_t)row * (K >> 5), x_in, K, lane);
    } else {
        acc = c2_dot_bf12_k256(bf, row, x_in, K, lane);
    }
    acc = tf_warp_sum(acc);
    if (lane == 0) dec_x[row] += acc;
}

// Fused RMSNorm + FFN Gate+Up + SwiGLU [3072, 1024]: 1 output row/warp = 4 rows/block -> 768 blocks!
extern "C" __global__ void __launch_bounds__(128) c2_dec_gemv_rms_swiglu(
    const C2DecState* __restrict__ st,
    const float* __restrict__ dec_x,
    const float* __restrict__ norm_w,
    const void* __restrict__ W_raw,
    const __half* __restrict__ S_raw,
    BF12Ptrs bf,
    float* __restrict__ y_out)
{
    if (st->done) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_sq[4];
    __shared__ float xs[1024];
    const float4* x4 = reinterpret_cast<const float4*>(dec_x);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    float4 v0 = x4[tid], v1 = x4[tid + 128];
    float sq = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
             + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);
    sq = tf_warp_sum(sq);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) * (1.0f / 1024.0f) + st->eps);

    float4 nw0 = w4[tid], nw1 = w4[tid + 128];
    xs4[tid]       = make_float4(v0.x*inv*nw0.x, v0.y*inv*nw0.y, v0.z*inv*nw0.z, v0.w*inv*nw0.w);
    xs4[tid + 128] = make_float4(v1.x*inv*nw1.x, v1.y*inv*nw1.y, v1.z*inv*nw1.z, v1.w*inv*nw1.w);
    __syncthreads();

    int row = (int)blockIdx.x * 4 + wid;
    if (row >= 3072) return;

    int qm = st->quant_mode;
    float g = 0.0f, u = 0.0f;
    if (qm == 1) {
        const int8_t* W = reinterpret_cast<const int8_t*>(W_raw);
        int lane8 = lane << 3;
        #pragma unroll
        for (int base = 0; base < 1024; base += 256) {
            int gk = base + lane8;
            int grp = gk >> 5;
            float4 x0 = *reinterpret_cast<const float4*>(xs + gk);
            float4 x1 = *reinterpret_cast<const float4*>(xs + gk + 4);
            uint2 wg = tf_ld_cs_u2(W + (size_t)row * 1024 + gk);
            uint2 wu = tf_ld_cs_u2(W + (size_t)(row + 3072) * 1024 + gk);
            float scg = __half2float(S_raw[(size_t)row * 32 + grp]);
            float scu = __half2float(S_raw[(size_t)(row + 3072) * 32 + grp]);
            g = fmaf(scg, tf_dot4(tf_q8x4_to_float4(wg.x), x0) + tf_dot4(tf_q8x4_to_float4(wg.y), x1), g);
            u = fmaf(scu, tf_dot4(tf_q8x4_to_float4(wu.x), x0) + tf_dot4(tf_q8x4_to_float4(wu.y), x1), u);
        }
    } else {
        g = c2_dot_bf12_k256(bf, row, xs, 1024, lane);
        u = c2_dot_bf12_k256(bf, row + 3072, xs, 1024, lane);
    }
    g = tf_warp_sum(g);
    u = tf_warp_sum(u);
    if (lane == 0) y_out[row] = tf_siluf(g) * u;
}

// Fused Final RMSNorm + Tied LM Head [16384, 1024] + Per-Block Argmax!
// 1024 blocks x 256 threads (8 warps x 2 rows/warp = 16 rows/block) -> full L4 BW saturation!
extern "C" __global__ void __launch_bounds__(256) c2_dec_lm_head_max(
    const C2DecState* __restrict__ st,
    const float* __restrict__ dec_x,
    const float* __restrict__ norm_w,
    const void* __restrict__ W_raw,
    const __half* __restrict__ S_raw,
    BF12Ptrs bf,
    float* __restrict__ tg_max_val, // [1024]
    int* __restrict__ tg_max_idx,   // [1024]
    float* __restrict__ logits_opt) // [16384] written only if st->stop_after_first_logits
{
    if (st->done || st->pos < st->n_prefix - 1) return;
    int tid  = (int)threadIdx.x; // 0..255
    int wid  = tid >> 5;         // 0..7
    int lane = tid & 31;

    __shared__ float s_sq[8];
    __shared__ float xs[1024];

    const float4* x4 = reinterpret_cast<const float4*>(dec_x);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w);
    float4* xs4 = reinterpret_cast<float4*>(xs);
    float4 v = x4[tid];
    float sq = tf_warp_sum(v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
    float inv = rsqrtf(tot * (1.0f / 1024.0f) + st->eps);

    float4 nw = w4[tid];
    xs4[tid] = make_float4(v.x*inv*nw.x, v.y*inv*nw.y, v.z*inv*nw.z, v.w*inv*nw.w);
    __syncthreads();

    int r0 = (int)blockIdx.x * 16 + wid * 2;
    int qm = st->quant_mode;
    float a0 = 0.0f, a1 = 0.0f;

    if (qm == 1) {
        const int8_t* W = reinterpret_cast<const int8_t*>(W_raw);
        int lane8 = lane << 3;
        #pragma unroll
        for (int base = 0; base < 1024; base += 256) {
            int gk = base + lane8;
            int grp = gk >> 5;
            float4 x0 = *reinterpret_cast<const float4*>(xs + gk);
            float4 x1 = *reinterpret_cast<const float4*>(xs + gk + 4);
            uint2 w0 = tf_ld_cs_u2(W + (size_t)r0 * 1024 + gk);
            uint2 w1 = tf_ld_cs_u2(W + (size_t)(r0 + 1) * 1024 + gk);
            float s0 = __half2float(S_raw[(size_t)r0 * 32 + grp]);
            float s1 = __half2float(S_raw[(size_t)(r0 + 1) * 32 + grp]);
            a0 = fmaf(s0, tf_dot4(tf_q8x4_to_float4(w0.x), x0) + tf_dot4(tf_q8x4_to_float4(w0.y), x1), a0);
            a1 = fmaf(s1, tf_dot4(tf_q8x4_to_float4(w1.x), x0) + tf_dot4(tf_q8x4_to_float4(w1.y), x1), a1);
        }
    } else {
        a0 = c2_dot_bf12_k256(bf, r0, xs, 1024, lane);
        a1 = c2_dot_bf12_k256(bf, r0 + 1, xs, 1024, lane);
    }

    a0 = tf_warp_sum(a0);
    a1 = tf_warp_sum(a1);

    __shared__ float s_mval[8];
    __shared__ int s_midx[8];
    if (lane == 0) {
        if (st->stop_after_first_logits && logits_opt) {
            logits_opt[r0]     = a0;
            logits_opt[r0 + 1] = a1;
        }
        float bv = a0; int bi = r0;
        if (a1 > bv) { bv = a1; bi = r0 + 1; }
        s_mval[wid] = bv;
        s_midx[wid] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = s_mval[0]; int bi = s_midx[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (s_mval[i] > bv || (s_mval[i] == bv && s_midx[i] < bi)) {
                bv = s_mval[i]; bi = s_midx[i];
            }
        }
        tg_max_val[blockIdx.x] = bv;
        tg_max_idx[blockIdx.x] = bi;
    }
}

#define C2_ATTN_SCALE 0.08838834764831845f // 1 / sqrt(128)

// Grid (8 heads, rows, blocks of 256 keys), block 256, see tf_attend
extern "C" __global__ void __launch_bounds__(256) c2_dec_self_attn(
    const C2DecState* __restrict__ st, const float* __restrict__ Q, const __half* __restrict__ K_cache, const __half* __restrict__ V_cache,
    float* partials, unsigned* arrivals, float* __restrict__ attn_out, int layer, C2Rows r)
{
    const int h = (int)blockIdx.x, b = (int)blockIdx.y, split = (int)blockIdx.z, last = r.first < 0 ? st->pos : r.first + b;
    if (c2_idle(st, r) || split * 256 > last) return;
    const size_t head = (size_t)b * 8 + h, base = (((size_t)layer * 4 + h / 2) * st->max_cache_len + split * 256) * 128;
    tf_attend<1, 128>(Q + head * 128, 1024, K_cache, V_cache, [&](int t) { return base + (size_t)t * 128; }, min(256, last + 1 - split * 256),
        split, last / 256 + 1, partials + head * 16 * 130, arrivals + head, 1, [] { return 1; }, C2_ATTN_SCALE,
        [&](int, int d, float y) { attn_out[head * 128 + d] = y; });
}

// Grid (blocks of 256 frames, 8 heads, ceil(rows / CAP)), block 256
template <int CAP>
__device__ __forceinline__ void c2_cross_attn(const C2DecState* st, const float* Q, const __half* XK, const __half* XV,
                                              float* partials, unsigned* arrivals, float* attn_out, int layer, C2Rows r) {
    const int split = (int)blockIdx.x, splits = (int)gridDim.x, h = (int)blockIdx.y, b0 = (int)blockIdx.z * CAP, S = st->enc_len;
    const int chunk = (S + splits - 1) / splits, begin = split * chunk, rows = min(CAP, r.count - b0);
    if (c2_idle(st, r)) return;
    const size_t head = (size_t)blockIdx.z * 8 + h, base = (((size_t)layer * 8 + h) * S + begin) * 128;
    tf_attend<CAP, 128>(Q + (size_t)b0 * 1024 + h * 128, 1024, XK, XV, [&](int t) { return base + (size_t)t * 128; }, min(chunk, S - begin),
        split, splits, partials + head * CAP * splits * 130, arrivals + head, rows, [&] { return rows; }, C2_ATTN_SCALE,
        [&](int b, int d, float y) { attn_out[(size_t)(b0 + b) * 1024 + h * 128 + d] = y; });
}
extern "C" __global__ void __launch_bounds__(256) c2_dec_cross_attn_b1(const C2DecState* st, const float* Q, const __half* XK, const __half* XV,
        float* partials, unsigned* arrivals, float* attn_out, int layer, C2Rows r) {
    c2_cross_attn<1>(st, Q, XK, XV, partials, arrivals, attn_out, layer, r);
}
extern "C" __global__ void __launch_bounds__(256) c2_dec_cross_attn_b8(const C2DecState* st, const float* Q, const __half* XK, const __half* XV,
        float* partials, unsigned* arrivals, float* attn_out, int layer, C2Rows r) {
    c2_cross_attn<8>(st, Q, XK, XV, partials, arrivals, attn_out, layer, r);
}

// Single-Block 1024-element Argmax + State Update + Fused Next-Token Embedding Lookup (1 block x 512t)
extern "C" __global__ void __launch_bounds__(512) c2_dec_argmax_embed_step(
    C2DecState* __restrict__ st,
    const float* __restrict__ tg_max_val, // [1024]
    const int* __restrict__ tg_max_idx,   // [1024]
    const int* __restrict__ prefix_ids,
    C2Tiles embed,                        // [16384, 1024]
    float* __restrict__ dec_x,            // [1024]
    int* __restrict__ out_tokens)
{
    int tid  = (int)threadIdx.x; // 0..511
    int wid  = tid >> 5;         // 0..15
    int lane = tid & 31;

    float v0 = tg_max_val[tid], v1 = tg_max_val[tid + 512];
    int i0 = tg_max_idx[tid], i1 = tg_max_idx[tid + 512];
    if (st->done) return;

    __shared__ int s_next_tok;
    if (st->pos < st->n_prefix - 1) {
        if (tid == 0) {
            st->pos += 1;
            s_next_tok = prefix_ids[st->pos];
        }
        __syncthreads();
        c2_embed(embed, s_next_tok, dec_x);
        return;
    }

    float v = v0; int ix = i0;
    if (v1 > v || (v1 == v && i1 < ix)) { v = v1; ix = i1; }

    __shared__ float s_max[16];
    __shared__ int s_idx[16];
    float sg_max = tf_warp_max(v);
    int sg_idx = tf_warp_min_i((v == sg_max) ? ix : 0x7FFFFFFF);
    if (lane == 0) { s_max[wid] = sg_max; s_idx[wid] = sg_idx; }
    __syncthreads();

    if (tid == 0) {
        float bv = s_max[0]; int bi = s_idx[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (s_max[i] > bv || (s_max[i] == bv && s_idx[i] < bi)) {
                bv = s_max[i]; bi = s_idx[i];
            }
        }
        st->pos += 1;
        // A reduction with no winner can return INT_MAX. Stop the entire
        // queued batch before writing a token or indexing the embedding.
        bool finite_max = (__float_as_uint(bv) & 0x7f800000u) != 0x7f800000u;
        if (bi < 0 || bi >= 16384 || !finite_max) {
            st->done = -1;
            s_next_tok = -1;
        } else if (st->stop_after_first_logits) {
            st->cur_token = bi;
            st->done = 1;
            s_next_tok = -1;
        } else if (bi == st->eos_id) {
            st->done = 1;
            s_next_tok = -1;
        } else {
            out_tokens[st->n_emitted] = bi;
            st->n_emitted += 1;
            st->cur_token = bi;
            if (st->pos >= st->max_pos) {
                st->done = 1;
                s_next_tok = -1;
            } else {
                s_next_tok = bi;
            }
        }
    }
    __syncthreads();

    if (s_next_tok >= 0) c2_embed(embed, s_next_tok, dec_x);
}
