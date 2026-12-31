// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Neural Vocoder Kernels (tf_vocoder_cuda.cuh)
// Covers Package 10:
//   - Vocos: ConvNeXt-1D (DWConv1d k=7 + LN + Tensor-Core MLP + LayerScale) + Fused GPU ISTFT
//   - BigVGAN: ConvTranspose1d upsampling + Anti-Aliased Snake/SnakeBeta AMP ResBlocks

#include "tf_cnn_core.cuh"

struct VocConv1dParams {
    int B, T_in, T_out, C_in, C_out, K, stride, pad, dil, groups, has_bias;
};

// Transpose NCL [B, C, T] (FP32 or FP16) -> NLC [B, T, C] FP32
extern "C" __global__ void voc_ncl_to_nlc_f32(
    const void* __restrict__ src,
    float* __restrict__ dst,
    int B, int C, int T, int src_is_f16)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int b = (int)blockIdx.z;
    if (t >= T || c >= C || b >= B) return;
    size_t s_idx = ((size_t)b * C + c) * T + t;
    size_t d_idx = ((size_t)b * T + t) * C + c;
    float v = src_is_f16 ? __half2float(reinterpret_cast<const __half*>(src)[s_idx])
                         : reinterpret_cast<const float*>(src)[s_idx];
    dst[d_idx] = v;
}

extern "C" __global__ void voc_f16_to_f32(
    const __half* __restrict__ src, float* __restrict__ dst, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __half2float(src[i]);
}

extern "C" __global__ void voc_f32_to_f16(
    const float* __restrict__ src, __half* __restrict__ dst, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __float2half(src[i]);
}

// General 1D Conv (standard, dilated, or depthwise) on NTC [B, T_in, C_in] FP32 -> [B, T_out, C_out] FP32
extern "C" __global__ void voc_conv1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w, // [C_out, C_in/groups, K]
    const float* __restrict__ b,
    float* __restrict__ out,
    VocConv1dParams p)
{
    int co = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (co >= p.C_out) return;
    int cin_g = p.C_in / p.groups;
    int g = co / (p.C_out / p.groups);
    int c0 = g * cin_g;
    const float* wr = w + (size_t)co * cin_g * p.K;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < p.B * p.T_out; bt += (int)(gridDim.y * blockDim.y)) {
        int bn = bt / p.T_out;
        int t = bt - bn * p.T_out;
        float acc = (p.has_bias && b) ? b[co] : 0.0f;
        for (int k = 0; k < p.K; ++k) {
            int ti = t * p.stride - p.pad + k * p.dil;
            if (ti < 0 || ti >= p.T_in) continue;
            const float* xr = x + ((size_t)bn * p.T_in + ti) * p.C_in + c0;
            for (int ci = 0; ci < cin_g; ++ci) {
                acc = fmaf(xr[ci], wr[(size_t)ci * p.K + k], acc);
            }
        }
        out[(size_t)bt * p.C_out + co] = acc;
    }
}

// Vectorized 4-channel Depthwise Conv1d (NTC [B, T, C] -> [B, T, C], groups == C, stride == 1, dil == 1)
extern "C" __global__ void voc_dwconv1d_vec4_f32(
    const float* __restrict__ x,
    const float* __restrict__ w, // [C, K]
    const float* __restrict__ b,
    float* __restrict__ out,
    int B, int T, int C, int K, int pad, int has_bias)
{
    int C4 = C >> 2;
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C4) return;
    int M = B * T;
    int c0 = c4 << 2;
    float4 bv = (has_bias && b) ? reinterpret_cast<const float4*>(b)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* w0 = w + (size_t)(c0 + 0) * K;
    const float* w1 = w + (size_t)(c0 + 1) * K;
    const float* w2 = w + (size_t)(c0 + 2) * K;
    const float* w3 = w + (size_t)(c0 + 3) * K;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* o4 = reinterpret_cast<float4*>(out);

    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < M; bt += (int)(gridDim.y * blockDim.y)) {
        int bn = bt / T, t = bt - bn * T;
        float a0 = bv.x, a1 = bv.y, a2 = bv.z, a3 = bv.w;
        size_t b_off = (size_t)bn * T;
        #pragma unroll 4
        for (int k = 0; k < K; ++k) {
            int ti = t - pad + k;
            if ((unsigned)ti < (unsigned)T) {
                float4 xv = x4[(b_off + (size_t)ti) * C4 + c4];
                a0 = fmaf(xv.x, w0[k], a0);
                a1 = fmaf(xv.y, w1[k], a1);
                a2 = fmaf(xv.z, w2[k], a2);
                a3 = fmaf(xv.w, w3[k], a3);
            }
        }
        o4[(size_t)bt * C4 + c4] = make_float4(a0, a1, a2, a3);
    }
}

// x = gelu(x + b), exact erf form, in place on an [M, N] matrix (N % 8 == 0), 8 values per thread.
extern "C" __global__ void voc_bias_gelu_f16(__half* __restrict__ x, const float* __restrict__ b, int M, int N) {
    const size_t row8 = N >> 3, total8 = (size_t)M * row8, stride = (size_t)gridDim.x * blockDim.x;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += stride) {
        const uint32_t c = (i >> 32) ? (uint32_t)(i % row8) : (uint32_t)i % (uint32_t)row8;
        const uint4 u = x8[i];
        const float4 p = tf_unpack_half4_u2(make_uint2(u.x, u.y)), q = tf_unpack_half4_u2(make_uint2(u.z, u.w));
        const float4 e = b4[2 * c], f = b4[2 * c + 1];
        const uint2 lo = tf_pack_float4_u2(make_float4(tf_geluf(p.x + e.x), tf_geluf(p.y + e.y), tf_geluf(p.z + e.z), tf_geluf(p.w + e.w)));
        const uint2 hi = tf_pack_float4_u2(make_float4(tf_geluf(q.x + f.x), tf_geluf(q.y + f.y), tf_geluf(q.z + f.z), tf_geluf(q.w + f.w)));
        x8[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

// End of a ConvNeXt block: x += (y + b) * gamma for [M, C] matrices, C % 4 == 0.
extern "C" __global__ void voc_layer_scale_add_f32(
    const __half* __restrict__ y, const float* __restrict__ b, const float* __restrict__ gamma, float* __restrict__ x, int M, int C)
{
    const size_t row4 = C >> 2, total4 = (size_t)M * row4, stride = (size_t)gridDim.x * blockDim.x;
    const uint2* y4 = reinterpret_cast<const uint2*>(y);
    float4* x4 = reinterpret_cast<float4*>(x);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += stride) {
        const uint32_t c = (i >> 32) ? (uint32_t)(i % row4) : (uint32_t)i % (uint32_t)row4;
        const float4 v = tf_unpack_half4_u2(y4[i]), e = reinterpret_cast<const float4*>(b)[c], g = reinterpret_cast<const float4*>(gamma)[c];
        const float4 r = x4[i];
        x4[i] = make_float4(r.x + (v.x + e.x) * g.x, r.y + (v.y + e.y) * g.y, r.z + (v.z + e.z) * g.z, r.w + (v.w + e.w) * g.w);
    }
}

// Exact FP32 in-place bias + erf GELU for [M, N] (N % 4 == 0)
extern "C" __global__ void voc_bias_gelu_f32(float* __restrict__ x, const float* __restrict__ b, int M, int N) {
    const size_t row4 = N >> 2, total4 = (size_t)M * row4, stride = (size_t)gridDim.x * blockDim.x;
    float4* x4 = reinterpret_cast<float4*>(x);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += stride) {
        const uint32_t c = (i >> 32) ? (uint32_t)(i % row4) : (uint32_t)i % (uint32_t)row4;
        const float4 v = x4[i], e = b4[c];
        x4[i] = make_float4(tf_geluf(v.x + e.x), tf_geluf(v.y + e.y), tf_geluf(v.z + e.z), tf_geluf(v.w + e.w));
    }
}

// Exact FP32 layer scale add: x += (y + b) * gamma for [M, C] (C % 4 == 0)
extern "C" __global__ void voc_layer_scale_add_f32_in(
    const float* __restrict__ y, const float* __restrict__ b, const float* __restrict__ gamma, float* __restrict__ x, int M, int C)
{
    const size_t row4 = C >> 2, total4 = (size_t)M * row4, stride = (size_t)gridDim.x * blockDim.x;
    const float4* y4 = reinterpret_cast<const float4*>(y);
    float4* x4 = reinterpret_cast<float4*>(x);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += stride) {
        const uint32_t c = (i >> 32) ? (uint32_t)(i % row4) : (uint32_t)i % (uint32_t)row4;
        const float4 v = y4[i], e = reinterpret_cast<const float4*>(b)[c], g = reinterpret_cast<const float4*>(gamma)[c];
        const float4 r = x4[i];
        x4[i] = make_float4(r.x + (v.x + e.x) * g.x, r.y + (v.y + e.y) * g.y, r.z + (v.z + e.z) * g.z, r.w + (v.w + e.w) * g.w);
    }
}

// Direct NTC ConvTranspose1d: x [B, T_in, C_in], w [C_in, C_out, K] -> out [B, T_out, C_out]
// Fast strided-phase loop (only visits valid k where (to + pad - k) % stride == 0!)
extern "C" __global__ void voc_conv_transpose1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ w, // [C_in, C_out, K] (PyTorch ConvTranspose1d layout!)
    const float* __restrict__ b,
    float* __restrict__ out,
    int B, int T_in, int T_out, int C_in, int C_out, int K, int stride, int pad)
{
    int co = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (co >= C_out) return;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < B * T_out; bt += (int)(gridDim.y * blockDim.y)) {
        int bn = bt / T_out;
        int to = bt - bn * T_out;
        float acc = b ? b[co] : 0.0f;
        int rem = (to + pad) % stride;
        if (rem < 0) rem += stride;
        for (int k = rem; k < K; k += stride) {
            int num = to + pad - k;
            if (num < 0) continue;
            int ti = num / stride;
            if (ti >= T_in) continue;
            const float* xr = x + ((size_t)bn * T_in + ti) * C_in;
            for (int ci = 0; ci < C_in; ++ci) {
                acc = fmaf(xr[ci], w[((size_t)ci * C_out + co) * K + k], acc);
            }
        }
        out[(size_t)bt * C_out + co] = acc;
    }
}

// Convert Conv1d weight [C_out, C_in, K] FP32 -> [C_out, K * C_in] FP16 (for Tensor Core GEMM!)
extern "C" __global__ void voc_pack_conv1d_w_f32_to_f16(
    const float* __restrict__ src, // [C_out, C_in, K]
    __half* __restrict__ dst,      // [C_out, K, C_in]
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

// Convert Conv1d weight [C_out, C_in, K] FP32 -> [C_out, K * C_in] FP32 (for exact FP32 SGEMM!)
extern "C" __global__ void voc_pack_conv1d_w_f32(
    const float* __restrict__ src, // [C_out, C_in, K]
    float* __restrict__ dst,       // [C_out, K, C_in]
    int C_out, int C_in, int K)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = C_out * C_in * K;
    if (idx >= total) return;
    int k = idx % K;
    int tmp = idx / K;
    int ci = tmp % C_in;
    int co = tmp / C_in;
    dst[((size_t)co * K + k) * C_in + ci] = src[idx];
}

// Vectorized 1D im2col for dilated Conv1d: x [B, T, C_in] FP32 -> col [B*T, K * C_in] FP16 (4 ch/thread)
extern "C" __global__ void voc_im2col1d_vec4_f32_to_f16(
    const float* __restrict__ x,
    __half* __restrict__ col,
    int B, int T, int C_in, int K, int pad, int dil)
{
    int C4 = C_in >> 2;
    int K4 = K * C4;
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k4 >= K4) return;
    int k = k4 / C4, c4 = k4 - k * C4;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < B * T; bt += (int)(gridDim.y * blockDim.y)) {
        int bn = bt / T, t = bt - bn * T;
        int ti = t - pad + k * dil;
        uint2 u = make_uint2(0u, 0u);
        if ((unsigned)ti < (unsigned)T) {
            const float4* xr4 = reinterpret_cast<const float4*>(x + ((size_t)bn * T + ti) * C_in);
            u = tf_pack_float4_u2(xr4[c4]);
        }
        reinterpret_cast<uint2*>(col)[(size_t)bt * K4 + k4] = u;
    }
}

// Vectorized 1D im2col for exact FP32 Conv1d: x [B, T, C_in] FP32 -> col [B*T, K * C_in] FP32 (4 ch/thread)
extern "C" __global__ void voc_im2col1d_vec4_f32(
    const float* __restrict__ x,
    float* __restrict__ col,
    int B, int T, int C_in, int K, int pad, int dil)
{
    int C4 = C_in >> 2;
    int K4 = K * C4;
    int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k4 >= K4) return;
    int k = k4 / C4, c4 = k4 - k * C4;
    for (int bt = (int)(blockIdx.y * blockDim.y + threadIdx.y); bt < B * T; bt += (int)(gridDim.y * blockDim.y)) {
        int bn = bt / T, t = bt - bn * T;
        int ti = t - pad + k * dil;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if ((unsigned)ti < (unsigned)T) {
            const float4* xr4 = reinterpret_cast<const float4*>(x + ((size_t)bn * T + ti) * C_in);
            v = xr4[c4];
        }
        reinterpret_cast<float4*>(col)[(size_t)bt * K4 + k4] = v;
    }
}

// BigVGAN Snake / SnakeBeta activation: x + sin^2(alpha * x) / (beta + 1e-9)
extern "C" __global__ void voc_snake_f32(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int M, int C, int log_scale, int has_beta)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    float a = log_scale ? __expf(alpha[c]) : alpha[c];
    float bv = has_beta ? (log_scale ? __expf(beta[c]) : beta[c]) : a;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx = (size_t)m * C + c;
        float v = x[idx];
        float s = __sinf(a * v);
        out[idx] = fmaf(s * s, 1.0f / (bv + 1e-9f), v);
    }
}

// Add + average helper for MRF blocks: dst[i] = dst[i] * w_dst + src[i] * w_src
extern "C" __global__ void voc_axpby_f32(
    float* __restrict__ dst, const float* __restrict__ src, float wd, float ws, int n)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = dst[i] * wd + src[i] * ws;
}

extern "C" __global__ void voc_tanh_f32(float* __restrict__ x, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) x[i] = tanhf(x[i]);
}

// Vocos Fused GPU ISTFT:
// head_out [B, T, n_fft + 2] (first F=n_fft/2+1 are log_mag, next F are phase)
// -> audio [B, L_out] where L_out = (T - 1) * hop + n_fft (or centered trim on host/GPU)
extern "C" __global__ void voc_istft_f32(
    const float* __restrict__ head_out, // [B, T, 2*F]
    const float* __restrict__ window,   // [n_fft]
    float* __restrict__ wav_out,        // [B, L_out]
    int B, int T, int n_fft, int hop, int L_out, int trim_pad)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= L_out) return;
    for (int bn = (int)blockIdx.y; bn < B; bn += (int)gridDim.y) {
        int pos = n + trim_pad; // full un-trimmed index in [0 .. (T-1)*hop + n_fft)
        int F = (n_fft >> 1) + 1;
        int t_min = max(0, (pos - n_fft + hop) / hop);
        int t_max = min(T - 1, pos / hop);
        float num = 0.0f, den = 0.0f;
        const float two_pi_over_N = 6.2831853071795864769f / (float)n_fft;
        for (int t = t_min; t <= t_max; ++t) {
            int j = pos - t * hop;
            if (j < 0 || j >= n_fft) continue;
            float w = window[j];
            const float* row = head_out + ((size_t)bn * T + t) * (2 * F);
            // Real IRFFT at sample j: (1/N) * [Re(X_0) + (-1)^j Re(X_{N/2}) + 2 * sum_{k=1}^{F-2} Re(X_k * e^{i 2pi k j / N})]
            float mag0 = fminf(expf(row[0]), 100.0f);
            float re0 = mag0 * cosf(row[F]);
            float magN = fminf(expf(row[F - 1]), 100.0f);
            float reN = magN * cosf(row[2 * F - 1]);
            float sum = re0 + ((j & 1) ? -reN : reN);
            float base_ang = two_pi_over_N * (float)j;
            for (int k = 1; k < F - 1; ++k) {
                float mag = fminf(expf(row[k]), 100.0f);
                float ph = row[F + k];
                float ang = base_ang * (float)k + ph;
                sum = fmaf(2.0f * mag, __cosf(ang), sum);
            }
            float frame_val = sum / (float)n_fft;
            num = fmaf(frame_val, w, num);
            den = fmaf(w, w, den);
        }
        wav_out[(size_t)bn * L_out + n] = num / fmaxf(den, 1e-8f);
    }
}

// Fast O(N log N) Shared-Memory Cooley-Tukey Radix-2 IRFFT per frame (power-of-2 n_fft <= 2048!)
// Stage 1: Grid (B * T, 1, 1), Block (256, 1, 1) -> frames_out [B * T, n_fft] windowed real samples.
extern "C" __global__ void voc_istft_frames_fft_f32(
    const float* __restrict__ head_out, // [B, T, n_fft + 2] (log_mag || phase)
    const float* __restrict__ window,   // [n_fft]
    float* __restrict__ frames_out,     // [B * T, n_fft]
    int B, int T, int n_fft, int log2n)
{
    int bt = (int)blockIdx.x;
    if (bt >= B * T) return;
    int tid = (int)threadIdx.x;
    int F = n_fft / 2 + 1;
    const float* row = head_out + (size_t)bt * (n_fft + 2);
    __shared__ float s_re[2048];
    __shared__ float s_im[2048];

    // Bit-reversed load of full Hermitian-symmetric spectrum X[0..N-1]
    for (int k = tid; k < n_fft; k += blockDim.x) {
        int rev = __brev(k) >> (32 - log2n);
        float re, im;
        if (k == 0) {
            re = fminf(expf(row[0]), 100.0f) * cosf(row[F]);
            im = 0.0f;
        } else if (k == F - 1) {
            re = fminf(expf(row[F - 1]), 100.0f) * cosf(row[F + F - 1]);
            im = 0.0f;
        } else if (k < F - 1) {
            float mag = fminf(expf(row[k]), 100.0f);
            float ph = row[F + k];
            sincosf(ph, &im, &re);
            re *= mag; im *= mag;
        } else {
            int mk = n_fft - k;
            float mag = fminf(expf(row[mk]), 100.0f);
            float ph = row[F + mk];
            sincosf(ph, &im, &re);
            re *= mag; im = -im * mag;
        }
        s_re[rev] = re;
        s_im[rev] = im;
    }
    __syncthreads();

    // Radix-2 DIT IFFT butterflies (+2*pi*j/m twiddle)
    const float TWO_PI = 6.28318530717958647692f;
    int half_n = n_fft >> 1;
    for (int stage = 0; stage < log2n; ++stage) {
        int half_m = 1 << stage;
        int m = half_m << 1;
        float ang_step = TWO_PI / (float)m;
        for (int b = tid; b < half_n; b += blockDim.x) {
            int grp = b >> stage;
            int j = b & (half_m - 1);
            int i0 = grp * m + j;
            int i1 = i0 + half_m;
            float ws, wc;
            sincosf(ang_step * (float)j, &ws, &wc);
            float r1 = s_re[i1], im1 = s_im[i1];
            float tr = r1 * wc - im1 * ws;
            float ti = r1 * ws + im1 * wc;
            float r0 = s_re[i0], im0 = s_im[i0];
            s_re[i0] = r0 + tr;
            s_im[i0] = im0 + ti;
            s_re[i1] = r0 - tr;
            s_im[i1] = im0 - ti;
        }
        __syncthreads();
    }

    float inv_n = 1.0f / (float)n_fft;
    float* dst = frames_out + (size_t)bt * n_fft;
    for (int j = tid; j < n_fft; j += blockDim.x) {
        dst[j] = (s_re[j] * inv_n) * window[j];
    }
}

// Stage 2: Overlap-add windowed frames (ZERO cosf/sinf — only n_fft/hop = 4 reads per output sample!)
extern "C" __global__ void voc_istft_ola_f32(
    const float* __restrict__ frames_in, // [B, T, n_fft]
    const float* __restrict__ window,    // [n_fft]
    float* __restrict__ wav_out,         // [B, L_out]
    int B, int T, int n_fft, int hop, int L_out, int trim_pad)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= L_out) return;
    for (int bn = (int)blockIdx.y; bn < B; bn += (int)gridDim.y) {
        int p = n + trim_pad;
        int t_min = (p - n_fft + hop) / hop;
        if (t_min < 0) t_min = 0;
        int t_max = p / hop;
        if (t_max >= T) t_max = T - 1;
        float num = 0.0f, den = 0.0f;
        const float* fb = frames_in + (size_t)bn * T * n_fft;
        for (int t = t_min; t <= t_max; ++t) {
            int j = p - t * hop;
            if ((unsigned)j >= (unsigned)n_fft) continue;
            float w = window[j];
            num += fb[(size_t)t * n_fft + j];
            den = fmaf(w, w, den);
        }
        wav_out[(size_t)bn * L_out + n] = num / fmaxf(den, 1e-8f);
    }
}

// ---------------------------------------------------------------------------
// Vocos in FP32 accuracy on Tensor Cores
//
// A value v is kept as two FP16 halves, high = round(v) and mix = round((high + 65 * r) / 8) with the rest r = v - high. For x and
// w with the rests r and q,
//   high * high = x * w - (x * q + r * w) + r * q
//   mix * mix   = x * w / 64 + (x * q + r * w) + 64 * r * q + (rounding of mix) / 64
// so 64 / 65 of their sum is x * w without the rests of first order. The error is 1/50 of the one of a single FP16 product.
// Rows hold pairs of values: {high[2j], high[2j + 1], mix[2j], mix[2j + 1]} in one uint2.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint2 voc_split2(float a, float b) {
    const unsigned high = tf_pack_f32x2_to_f16x2(a, b);
    const float2 r = __half22float2(*reinterpret_cast<const __half2*>(&high));
    return make_uint2(high, tf_pack_f32x2_to_f16x2(0.125f * r.x + 8.125f * (a - r.x), 0.125f * r.y + 8.125f * (b - r.y)));
}

__device__ __forceinline__ uint4 voc_split4(float a, float b, float c, float d) {
    const uint2 u = voc_split2(a, b), v = voc_split2(c, d);
    return make_uint4(u.x, u.y, v.x, v.y);
}

// Weights [rows, cols] FP32 -> split pairs [rows, pairs], zero beyond cols.
extern "C" __global__ void voc_split_weights(const float* __restrict__ src, uint2* __restrict__ dst, int rows, int cols, int pairs) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * pairs) return;
    const size_t r = i / pairs;
    const int c = (int)(i - r * pairs) * 2;
    const float* row = src + r * cols;
    dst[i] = voc_split2(c < cols ? row[c] : 0.0f, c + 1 < cols ? row[c + 1] : 0.0f);
}

extern "C" __global__ void voc_transpose_f32(const float* __restrict__ src, float* __restrict__ dst, int rows, int cols) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < rows * cols) dst[(size_t)(i % cols) * rows + i / cols] = src[i];
}

// Seven frames around every frame of a [B, C, T] spectrogram as rows [B * T, 7 * C]. 8 rows per block of 256 threads, C <= 128.
extern "C" __global__ void voc_stem_rows_f32(const float* __restrict__ x, float4* __restrict__ out, int B, int T, int C) {
    constexpr int R = 8, H = R + 6;
    __shared__ float s[128 * H];
    const int first = (int)blockIdx.x * R, M = B * T, tid = (int)threadIdx.x;
    for (int j = tid; j < C * H; j += 256) {
        const int c = j / H, r = first + (j - c * H) - 3;
        if (r < 0 || r >= M) continue;
        const int bn = r / T;
        s[j] = x[((size_t)bn * C + c) * T + (r - bn * T)];
    }
    __syncthreads();
    const int row4 = 7 * C >> 2;
    for (int j = tid; j < R * row4; j += 256) {
        const int q = j / row4, r = first + q, v = (j - q * row4) * 4;
        if (r >= M) break;
        const int k = v / C, c = v - k * C, t = r % T + k - 3;
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t >= 0 && t < T) {
            const float* p = s + c * H + q + k;
            f = make_float4(p[0], p[H], p[2 * H], p[3 * H]);
        }
        out[(size_t)r * row4 + (j - q * row4)] = f;
    }
}

// Beginning of a ConvNeXt block: a depthwise convolution over 7 frames, layer norm, split. Without dw only the norm.
// R rows per block of 256 threads. 512 channels.
template <int R>
__device__ __forceinline__ void voc_block_split(
    const float4* __restrict__ x, const float4* __restrict__ dw, const float4* __restrict__ db, const float4* __restrict__ lw,
    const float4* __restrict__ lb, uint4* __restrict__ out, int B, int T, float eps)
{
    constexpr int C4 = 128;
    __shared__ float4 s[(R + 6) * C4];
    __shared__ float part[8][2], norm[2][2];
    const int tid = (int)threadIdx.x, first = (int)blockIdx.x * R, M = B * T, halo = dw ? 3 : 0;
    for (int j = tid; j < (R + 2 * halo) * C4; j += 256) {
        const int i = j / C4, c = j % C4, r = first + i - halo;
        if (r < 0 || r >= M) continue;
        s[j] = x[(size_t)r * C4 + c];
    }
    __syncthreads();
    const int c = tid % C4, slot = tid / C4;
    float4 taps[7], bias = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (dw) {
        #pragma unroll
        for (int k = 0; k < 7; ++k) taps[k] = dw[k * C4 + c];
        bias = db[c];
    }
    const float4 w = lw[c], b = lb[c];
    #pragma unroll 1
    for (int q = slot; q < R; q += 2) {
        const int r = first + q;
        float4 v = bias;
        if (r < M) {
            if (dw) {
                const int t = r % T;
                #pragma unroll
                for (int k = 0; k < 7; ++k) {
                    if ((unsigned)(t - 3 + k) < (unsigned)T) {
                        const float4 a = s[(q + k) * C4 + c];
                        v = make_float4(fmaf(a.x, taps[k].x, v.x), fmaf(a.y, taps[k].y, v.y), fmaf(a.z, taps[k].z, v.z), fmaf(a.w, taps[k].w, v.w));
                    }
                }
            } else {
                v = s[q * C4 + c];
            }
        }
        const float s1 = tf_warp_sum(v.x + v.y + v.z + v.w), s2 = tf_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        if (!(tid & 31)) part[tid >> 5][0] = s1, part[tid >> 5][1] = s2;
        __syncthreads();
        if (!c) {
            const float (*p)[2] = part + 4 * slot;
            const float mean = (p[0][0] + p[1][0] + p[2][0] + p[3][0]) / 512.0f, square = (p[0][1] + p[1][1] + p[2][1] + p[3][1]) / 512.0f;
            norm[slot][0] = mean;
            norm[slot][1] = rsqrtf(fmaxf(square - mean * mean, 0.0f) + eps);
        }
        __syncthreads();
        const float mean = norm[slot][0], inv = norm[slot][1];
        if (r < M)
            out[(size_t)r * C4 + c] = voc_split4((v.x - mean) * inv * w.x + b.x, (v.y - mean) * inv * w.y + b.y,
                                                 (v.z - mean) * inv * w.z + b.z, (v.w - mean) * inv * w.w + b.w);
    }
}

#define VOC_BLOCK_SPLIT(R)                                                                                                        \
    extern "C" __global__ void voc_block_split_r##R(                                                                              \
        const float4* x, const float4* dw, const float4* db, const float4* lw, const float4* lb, uint4* out, int B, int T,        \
        float eps) {                                                                                                              \
        voc_block_split<R>(x, dw, db, lw, lb, out, B, T, eps);                                                                    \
    }
VOC_BLOCK_SPLIT(4)
VOC_BLOCK_SPLIT(8)

#if __CUDA_ARCH__ >= 750  // Tensor Cores for FP16 with sums in FP32
// y = x @ w^T + b for split x [M, K] and w [N, K], K % 32 == 0, N % BN == 0. With GELU out = split(gelu(y)), otherwise out = y in
// FP32, or out += y * gamma, the end of a ConvNeXt block. Grid (N / BN, ceil(M / BM)), one warp per tile of WM x WN.
template <int BM, int BN, int WM, int WN, bool GELU>
__device__ __forceinline__ void voc_product_split(
    const uint4* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ b, const float* __restrict__ gamma,
    void* __restrict__ out, int M, int N, int K)
{
    constexpr int CW = BN / WN, THREADS = 32 * (BM / WM) * CW, LOADS = (BM + BN) * 8 / THREADS, TM = WM / 16, TN = WN / 8;
    static_assert((BM + BN) * 8 % THREADS == 0 && WM % 16 == 0 && WN % 8 == 0, "tile");
    __shared__ uint4 s[(BM + BN) * 8];
    const int tid = (int)threadIdx.x, warp = tid >> 5, g = (tid & 31) >> 2, t = tid & 3;
    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN, wm = warp / CW * WM, wn = warp % CW * WN, K4 = K >> 2;
    // A fragment reads half a row of 32 columns from eight rows, and a row fills all 32 banks of shared memory. Odd rows keep their
    // halves swapped, so that two rows fill the banks once.
    const int store = tid ^ (((tid >> 3) & 1) << 2);
    const uint4* p[LOADS];
    uint4 next[LOADS];
    #pragma unroll
    for (int i = 0; i < LOADS; ++i) {
        const int j = tid + THREADS * i, row = j >> 3;
        p[i] = (row < BM ? x + (size_t)min(m0 + row, M - 1) * K4 : w + (size_t)(n0 + row - BM) * K4) + (j & 7);
        next[i] = *p[i];
    }
    float acc[TM][TN][4] = {};
    #pragma unroll 1
    for (int k4 = 0; k4 < K4; k4 += 8) {
        if (k4) __syncthreads();
        #pragma unroll
        for (int i = 0; i < LOADS; ++i) s[store + THREADS * i] = next[i];
        __syncthreads();
        if (k4 + 8 < K4) {
            #pragma unroll
            for (int i = 0; i < LOADS; ++i) next[i] = p[i][k4 + 8];
        }
        // The sum over k may take its columns in any order: a lane gets four neighbours, {high, mix} of two pairs.
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int at = ((half ^ (g & 1)) << 2) + t;
            uint4 xs[TM][2], ws[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                xs[i][0] = s[(wm + 16 * i + g) * 8 + at];
                xs[i][1] = s[(wm + 16 * i + 8 + g) * 8 + at];
            }
            #pragma unroll
            for (int n = 0; n < TN; ++n) ws[n] = s[(BM + wn + 8 * n + g) * 8 + at];
            #pragma unroll
            for (int term = 0; term < 2; ++term) {  // high * high, mix * mix
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (int n = 0; n < TN; ++n) {
                        float* c = acc[i][n];
                        const uint4 a = xs[i][0], b = xs[i][1], v = ws[n];
                        if (term)
                            tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], a.y, b.y, a.w, b.w, v.y, v.w, c[0], c[1], c[2], c[3]);
                        else
                            tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], a.x, b.x, a.z, b.z, v.x, v.z, c[0], c[1], c[2], c[3]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < TN; ++n) {
        const int column = n0 + wn + 8 * n + 2 * t;
        const float2 bias = *reinterpret_cast<const float2*>(b + column);
        const float2 scale = !GELU && gamma ? *reinterpret_cast<const float2*>(gamma + column) : make_float2(1.0f, 1.0f);
        #pragma unroll
        for (int i = 0; i < 2 * TM; ++i) {
            const int row = m0 + wm + 8 * i + g;
            if (row >= M) continue;
            const float* sum = acc[i >> 1][n] + 2 * (i & 1);
            const float u = fmaf(sum[0], 64.0f / 65.0f, bias.x), v = fmaf(sum[1], 64.0f / 65.0f, bias.y);
            const size_t at = (size_t)row * (N >> 1) + (column >> 1);
            if (GELU) {
                reinterpret_cast<uint2*>(out)[at] = voc_split2(tf_geluf(u), tf_geluf(v));
            } else {
                float2* to = reinterpret_cast<float2*>(out) + at;
                const float2 old = gamma ? *to : make_float2(0.0f, 0.0f);
                *to = make_float2(old.x + u * scale.x, old.y + v * scale.y);
            }
        }
    }
}

#define VOC_PRODUCT_KERNEL extern "C" __global__ void
#define VOC_PRODUCT_ARGS const uint4 *x, const uint4 *w, const float *b, const float *gamma, void *out, int M, int N, int K
VOC_PRODUCT_KERNEL voc_product_gelu_32x64(VOC_PRODUCT_ARGS) { voc_product_split<32, 64, 32, 16, true>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_gelu_64x64(VOC_PRODUCT_ARGS) { voc_product_split<64, 64, 32, 32, true>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_gelu_96x64(VOC_PRODUCT_ARGS) { voc_product_split<96, 64, 48, 32, true>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_gelu_96x96(VOC_PRODUCT_ARGS) { voc_product_split<96, 96, 48, 32, true>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_gelu_96x128(VOC_PRODUCT_ARGS) { voc_product_split<96, 128, 48, 32, true>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_gelu_128x128(VOC_PRODUCT_ARGS) { voc_product_split<128, 128, 64, 32, true>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_32x32(VOC_PRODUCT_ARGS) { voc_product_split<32, 32, 16, 16, false>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_96x32(VOC_PRODUCT_ARGS) { voc_product_split<96, 32, 48, 16, false>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_32x64(VOC_PRODUCT_ARGS) { voc_product_split<32, 64, 32, 16, false>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_64x64(VOC_PRODUCT_ARGS) { voc_product_split<64, 64, 32, 32, false>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_96x64(VOC_PRODUCT_ARGS) { voc_product_split<96, 64, 48, 32, false>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_96x128(VOC_PRODUCT_ARGS) { voc_product_split<96, 128, 48, 32, false>(x, w, b, gamma, out, M, N, K); }
VOC_PRODUCT_KERNEL voc_product_128x128(VOC_PRODUCT_ARGS) { voc_product_split<128, 128, 64, 32, false>(x, w, b, gamma, out, M, N, K); }
#endif

// Eight-point inverse transform, sum over j of v[j] * exp(2 pi i j n / 8)
__device__ __forceinline__ void voc_ifft8(float2* v) {
    const float h = 0.70710678118654752440f;
    auto add = [](float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); };
    auto sub = [](float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); };
    auto turn = [](float2 a) { return make_float2(-a.y, a.x); };
    const float2 a0 = add(v[0], v[4]), a1 = add(v[1], v[5]), a2 = add(v[2], v[6]), a3 = add(v[3], v[7]);
    const float2 d1 = sub(v[1], v[5]), d3 = sub(v[3], v[7]);
    const float2 a4 = sub(v[0], v[4]), a5 = make_float2(h * (d1.x - d1.y), h * (d1.x + d1.y));
    const float2 a6 = turn(sub(v[2], v[6])), a7 = make_float2(h * (-d3.x - d3.y), h * (d3.x - d3.y));
    const float2 b0 = add(a0, a2), b1 = sub(a0, a2), b2 = add(a1, a3), b3 = turn(sub(a1, a3));
    const float2 c0 = add(a4, a6), c1 = sub(a4, a6), c2 = add(a5, a7), c3 = turn(sub(a5, a7));
    v[0] = add(b0, b2), v[2] = add(b1, b3), v[4] = sub(b0, b2), v[6] = sub(b1, b3);
    v[1] = add(c0, c2), v[3] = add(c1, c3), v[5] = sub(c0, c2), v[7] = sub(c1, c3);
}

__device__ __forceinline__ float2 voc_cmul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}

// Windowed frames of 1024 samples from log magnitude and phase [M, stride]: a real inverse transform as one complex transform of
// 512 points with three radix-8 passes. Two frames per block of 128 threads. turns[k] = exp(2 pi i k / 1024).
extern "C" __global__ void voc_istft_frames_1024_f32(
    const float* __restrict__ head, const float* __restrict__ window, const float2* __restrict__ turns, float2* __restrict__ frames, int M, int stride)
{
    __shared__ float2 s[2][513];
    const int tid = (int)threadIdx.x, r = tid & 63, slot = tid >> 6, row = (int)blockIdx.x * 2 + slot;
    float2* z = s[slot];
    const bool live = row < M;
    if (live) {
        const float* magnitude = head + (size_t)row * stride;
        for (int k = r; k < 513; k += 64) {
            const float m = fminf(expf(magnitude[k]), 100.0f);
            float re, im;
            sincosf(magnitude[513 + k], &im, &re);
            z[k] = make_float2(m * re, (k & 511) ? m * im : 0.0f);
        }
    }
    __syncthreads();
    float2 v[8];
    if (live) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = r + 64 * j;
            const float2 p = z[k], q = z[512 - k], w = turns[k];
            const float2 d = voc_cmul(make_float2(p.x - q.x, p.y + q.y), w);
            v[j] = make_float2(p.x + q.x - d.y, p.y - q.y + d.x);
        }
        voc_ifft8(v);
    }
    __syncthreads();
    if (live) {
        z[r] = v[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) z[64 * j + r] = voc_cmul(v[j], turns[2 * r * j]);
    }
    __syncthreads();
    const int high = r >> 3, low = r & 7;
    if (live) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = z[64 * high + low + 8 * j];
        voc_ifft8(v);
        z[64 * high + low] = v[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) z[64 * high + low + 8 * j] = voc_cmul(v[j], turns[16 * low * j]);
    }
    __syncthreads();
    if (live) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = z[64 * high + 8 * low + j];
        voc_ifft8(v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = high + 8 * low + 64 * j;
            const float2 w = reinterpret_cast<const float2*>(window)[n];
            frames[(size_t)row * 512 + n] = make_float2(v[j].x * w.x * (1.0f / 1024.0f), v[j].y * w.y * (1.0f / 1024.0f));
        }
    }
}
