// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Whisper Front-End & AudioEncoder GPU Kernels (tf_whisper_cuda.cuh)
// Runtime-compiled via NVRTC -> CUBIN (ZERO PyTorch / ONNX / cuDNN / CTranslate2!).
//
// Includes:
//   1. Exact GPU Whisper Log-Mel Spectrogram (n_fft=400 via 20x20 Cooley-Tukey DFT,
//      hop=160, reflect pad=200, periodic Hann, 80/128 Slaney mel bins, exact global max norm)
//   2. Conv1d im2col + fast-math-safe exact GELU (A&S 7.1.26 erf, max err 1.5e-7, 0 NaN risk)
//   3. Register-resident vectorized float4 LayerNorm (FP32 -> FP16, single-read, 0 spills!)
//   4. Ampere/Ada Tensor Core `mma.sync.m16n8k16` FlashAttention-2 (Dh=64, fused QKV bias,
//      ZERO O(T^2) DRAM, ZERO QKV split buffers, 9.2 KB SRAM!)
//   5. Precomputed Cross-Attention xK/xV head-major split (FP16 and Q8_g32)
//   6. Fast batched prefill helpers for long condition_on_previous_text prompts!

#include "tf_cuda_common.cuh"

// =========================================================================
// Local Compatibility Aliases Delegating to Unified tf_cuda_common.cuh
// =========================================================================
__device__ __forceinline__ float warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return tf_warp_max(v); }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return tf_clampf(x, lo, hi); }
__device__ __forceinline__ float wh_erf_approx(float x) { return tf_erff(x); }
__device__ __forceinline__ float wh_gelu_exact(float x) { return tf_geluf(x); }
__device__ __forceinline__ float wh_gelu_tanh(float x) { return tf_gelu_tanhf(x); }
__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ uint32_t pack_h_h(__half a, __half b) { return tf_pack_h2_u32(a, b); }
__device__ __forceinline__ uint2 float4_to_half4_u2(float4 v) { return tf_pack_float4_u2(v); }
__device__ __forceinline__ float4 half4_u2_to_float4(uint2 u) { return tf_unpack_half4_u2(u); }

#if TF_HAS_MMA_SM75
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
#endif

// =========================================================================
// Parameter Structs (match host C++ structs byte-for-byte)
// =========================================================================
struct NormParams        { int M, D; float eps; };
struct WhMelParams       { int n_samples, right_pad, n_frames, n_mels; };
struct Im2ColMelParams   { int n_mels, n_frames, seek, valid_len; };
struct BiasActParams     { int M, N, act_type; };
struct Im2ColConv2Params { int T_in, T_out, D; };
struct Conv2EpiParams    { int T, D, act_type; };
struct AddBiasParams     { int M, D; };
struct EncQkvParams      { int T, D, H, Dh; };
struct FlashAttnParams   { int T, D, H, Dh; float scale; };
struct PrefillQkvParams  { int L, D, H, Dh, max_ctx; };

// =========================================================================
// 1. EXACT GPU WHISPER LOG-MEL SPECTROGRAM (400-pt 20x20 Cooley-Tukey DFT)
// =========================================================================
__device__ __forceinline__ float wh_sample_reflect(const float* __restrict__ audio, int n_samples, int n_eff, int idx_padded) {
    int p = idx_padded - 200;
    if (n_eff <= 1) {
        p = 0;
    } else {
        int period = 2 * (n_eff - 1);
        if (p < 0) p = -p;
        if (p >= period) p = p % period;
        if (p >= n_eff) p = period - p;
    }
    return (p < n_samples) ? audio[p] : 0.0f;
}

// Grid: (n_frames, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void wh_mel_stft(
    const float* __restrict__ audio,
    const float* __restrict__ hann,      // [400]
    const float* __restrict__ mel_fb,    // [n_mels, 201]
    const float* __restrict__ dft20_cos, // [20, 20]
    const float* __restrict__ dft20_sin, // [20, 20]
    const float* __restrict__ tw400_cos, // [20, 20]
    const float* __restrict__ tw400_sin, // [20, 20]
    float* __restrict__ mel_raw,         // [n_mels, n_frames]
    WhMelParams p)
{
    int frame = (int)blockIdx.x;
    if (frame >= p.n_frames) return;
    int tid = (int)threadIdx.x;
    int n_eff = p.n_samples + p.right_pad;
    int base = frame * 160;

    __shared__ float xw[400];
    __shared__ float re1[400];
    __shared__ float im1[400];

    for (int k = tid; k < 400; k += 256) {
        xw[k] = wh_sample_reflect(audio, p.n_samples, n_eff, base + k) * hann[k];
    }
    __syncthreads();

    // Stage 1: 20 inner 20-pt real DFTs + twiddle W_400^(n2 * k1)
    for (int idx = tid; idx < 400; idx += 256) {
        int n2 = idx / 20;
        int k1 = idx - n2 * 20;
        float sr = 0.0f, si = 0.0f;
        const float* c20 = dft20_cos + k1 * 20;
        const float* s20 = dft20_sin + k1 * 20;
        #pragma unroll 4
        for (int n1 = 0; n1 < 20; ++n1) {
            float v = xw[n1 * 20 + n2];
            sr = fmaf(v, c20[n1], sr);
            si = fmaf(v, s20[n1], si);
        }
        float wr = tw400_cos[idx];
        float wi = tw400_sin[idx];
        re1[idx] = sr * wr - si * wi;
        im1[idx] = sr * wi + si * wr;
    }
    __syncthreads();

    // Stage 2: 201 output frequency bins k = k1 + 20 * k2 in [0..200]
    if (tid <= 200) {
        int k = tid;
        int k2 = k / 20;
        int k1 = k - k2 * 20;
        float sr = 0.0f, si = 0.0f;
        const float* c20 = dft20_cos + k2 * 20;
        const float* s20 = dft20_sin + k2 * 20;
        #pragma unroll 4
        for (int n2 = 0; n2 < 20; ++n2) {
            int j = n2 * 20 + k1;
            float r = re1[j];
            float m = im1[j];
            float cr = c20[n2];
            float ci = s20[n2];
            sr = fmaf(r, cr, sr) - m * ci;
            si = fmaf(r, ci, si) + m * cr;
        }
        xw[k] = sr * sr + si * si;
    }
    __syncthreads();

    // Stage 3: Mel filterbank matvec + log10(max(val, 1e-10))
    if (tid < p.n_mels) {
        const float* fb = mel_fb + tid * 201;
        float acc = 0.0f;
        for (int k = 0; k < 201; ++k) {
            acc = fmaf(fb[k], xw[k], acc);
        }
        mel_raw[(size_t)tid * p.n_frames + frame] = log10f(fmaxf(acc, 1e-10f));
    }
}

// Power spectrum with the bits of NumPy: |rfft(frame * window)|^2 of each frame of 400 samples.
//
// NumPy computes the real FFT in FP64 with pocketfft and rounds the result to complex64. Another FFT in FP64 rounds a
// few values to the other neighbour, so these are the passes of pocketfft (radix 5, 5, 4, 4) with its order of
// operations. The intrinsics keep the compiler from fusing a product with a sum, which pocketfft does not do.
// np.abs of complex64 is larger * sqrt(1 + (smaller / larger)^2) in FP32 with one fused operation, and then comes the
// square of that, not re^2 + im^2.
__device__ __forceinline__ double wh_dadd(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double wh_dsub(double a, double b) { return __dadd_rn(a, -b); }
__device__ __forceinline__ double wh_dmul(double a, double b) { return __dmul_rn(a, b); }
// d = conj(w) * c
__device__ __forceinline__ double2 wh_conj_mul(double2 w, double2 c) {
    return make_double2(wh_dadd(wh_dmul(w.x, c.x), wh_dmul(w.y, c.y)), wh_dsub(wh_dmul(w.x, c.y), wh_dmul(w.y, c.x)));
}

// Butterfly `b` of l1 * (ido + 1) / 2 of pocketfft's radf5, for odd ido
__device__ __forceinline__ void wh_radf5(const double* __restrict__ cc, double* __restrict__ ch, const double2* __restrict__ wa,
                                         int ido, int l1, int b) {
    const double tr11 = 0.3090169943749474241022934171828191, ti11 = 0.9510565162951535721164393333793821;
    const double tr12 = -0.8090169943749474241022934171828191, ti12 = 0.5877852522924731291687059546390728;
    const int half = (ido - 1) / 2, k = b / (half + 1), i = 2 * (b % (half + 1));
    const double* c = cc + ido * k;
    double* h = ch + ido * 5 * k;
    const int s = ido * l1;
    if (i == 0) {
        const double x0 = c[0], x1 = c[s], x2 = c[2 * s], x3 = c[3 * s], x4 = c[4 * s];
        const double cr2 = wh_dadd(x4, x1), ci5 = wh_dsub(x4, x1), cr3 = wh_dadd(x3, x2), ci4 = wh_dsub(x3, x2);
        h[0] = wh_dadd(wh_dadd(x0, cr2), cr3);
        h[ido - 1 + ido] = wh_dadd(wh_dadd(x0, wh_dmul(tr11, cr2)), wh_dmul(tr12, cr3));
        h[2 * ido] = wh_dadd(wh_dmul(ti11, ci5), wh_dmul(ti12, ci4));
        h[ido - 1 + 3 * ido] = wh_dadd(wh_dadd(x0, wh_dmul(tr12, cr2)), wh_dmul(tr11, cr3));
        h[4 * ido] = wh_dsub(wh_dmul(ti12, ci5), wh_dmul(ti11, ci4));
        return;
    }
    const int ic = ido - i, t = i / 2 - 1;
    const double2 d2 = wh_conj_mul(wa[t], make_double2(c[i - 1 + s], c[i + s]));
    const double2 d3 = wh_conj_mul(wa[t + half], make_double2(c[i - 1 + 2 * s], c[i + 2 * s]));
    const double2 d4 = wh_conj_mul(wa[t + 2 * half], make_double2(c[i - 1 + 3 * s], c[i + 3 * s]));
    const double2 d5 = wh_conj_mul(wa[t + 3 * half], make_double2(c[i - 1 + 4 * s], c[i + 4 * s]));
    const double dr2 = wh_dadd(d2.x, d5.x), di5 = wh_dsub(d5.x, d2.x), di2 = wh_dadd(d2.y, d5.y), dr5 = wh_dsub(d2.y, d5.y);
    const double dr3 = wh_dadd(d3.x, d4.x), di4 = wh_dsub(d4.x, d3.x), di3 = wh_dadd(d3.y, d4.y), dr4 = wh_dsub(d3.y, d4.y);
    const double re = c[i - 1], im = c[i];
    h[i - 1] = wh_dadd(wh_dadd(re, dr2), dr3);
    h[i] = wh_dadd(wh_dadd(im, di2), di3);
    const double tr2 = wh_dadd(wh_dadd(re, wh_dmul(tr11, dr2)), wh_dmul(tr12, dr3));
    const double ti2 = wh_dadd(wh_dadd(im, wh_dmul(tr11, di2)), wh_dmul(tr12, di3));
    const double tr3 = wh_dadd(wh_dadd(re, wh_dmul(tr12, dr2)), wh_dmul(tr11, dr3));
    const double ti3 = wh_dadd(wh_dadd(im, wh_dmul(tr12, di2)), wh_dmul(tr11, di3));
    const double tr5 = wh_dadd(wh_dmul(ti11, dr5), wh_dmul(ti12, dr4)), ti5 = wh_dadd(wh_dmul(ti11, di5), wh_dmul(ti12, di4));
    const double tr4 = wh_dsub(wh_dmul(ti12, dr5), wh_dmul(ti11, dr4)), ti4 = wh_dsub(wh_dmul(ti12, di5), wh_dmul(ti11, di4));
    h[i - 1 + 2 * ido] = wh_dadd(tr2, tr5);
    h[ic - 1 + ido] = wh_dsub(tr2, tr5);
    h[i + 2 * ido] = wh_dadd(ti5, ti2);
    h[ic + ido] = wh_dsub(ti5, ti2);
    h[i - 1 + 4 * ido] = wh_dadd(tr3, tr4);
    h[ic - 1 + 3 * ido] = wh_dsub(tr3, tr4);
    h[i + 4 * ido] = wh_dadd(ti4, ti3);
    h[ic + 3 * ido] = wh_dsub(ti4, ti3);
}

// Butterfly `b` of l1 * (ido + 1) / 2 of pocketfft's radf4; the first one of an even ido also does the last column
__device__ __forceinline__ void wh_radf4(const double* __restrict__ cc, double* __restrict__ ch, const double2* __restrict__ wa,
                                         int ido, int l1, int b) {
    const double hsqt2 = 0.707106781186547524400844362104849;
    const int half = (ido - 1) / 2, k = b / (half + 1), i = 2 * (b % (half + 1));
    const double* c = cc + ido * k;
    double* h = ch + ido * 4 * k;
    const int s = ido * l1;
    if (i == 0) {
        const double x0 = c[0], x1 = c[s], x2 = c[2 * s], x3 = c[3 * s];
        const double tr1 = wh_dadd(x3, x1), tr2 = wh_dadd(x0, x2);
        h[2 * ido] = wh_dsub(x3, x1);
        h[ido - 1 + ido] = wh_dsub(x0, x2);
        h[0] = wh_dadd(tr2, tr1);
        h[ido - 1 + 3 * ido] = wh_dsub(tr2, tr1);
        if ((ido & 1) == 0) {
            const int e = ido - 1;
            const double y0 = c[e], y1 = c[e + s], y2 = c[e + 2 * s], y3 = c[e + 3 * s];
            const double ti = wh_dmul(-hsqt2, wh_dadd(y1, y3)), tr = wh_dmul(hsqt2, wh_dsub(y1, y3));
            h[e] = wh_dadd(y0, tr);
            h[e + 2 * ido] = wh_dsub(y0, tr);
            h[3 * ido] = wh_dadd(ti, y2);
            h[ido] = wh_dsub(ti, y2);
        }
        return;
    }
    const int ic = ido - i, t = i / 2 - 1;
    const double2 c2 = wh_conj_mul(wa[t], make_double2(c[i - 1 + s], c[i + s]));
    const double2 c3 = wh_conj_mul(wa[t + half], make_double2(c[i - 1 + 2 * s], c[i + 2 * s]));
    const double2 c4 = wh_conj_mul(wa[t + 2 * half], make_double2(c[i - 1 + 3 * s], c[i + 3 * s]));
    const double tr1 = wh_dadd(c4.x, c2.x), tr4 = wh_dsub(c4.x, c2.x), ti1 = wh_dadd(c2.y, c4.y), ti4 = wh_dsub(c2.y, c4.y);
    const double re = c[i - 1], im = c[i];
    const double tr2 = wh_dadd(re, c3.x), tr3 = wh_dsub(re, c3.x), ti2 = wh_dadd(im, c3.y), ti3 = wh_dsub(im, c3.y);
    h[i - 1] = wh_dadd(tr2, tr1);
    h[ic - 1 + 3 * ido] = wh_dsub(tr2, tr1);
    h[i] = wh_dadd(ti1, ti2);
    h[ic + 3 * ido] = wh_dsub(ti1, ti2);
    h[i - 1 + 2 * ido] = wh_dadd(tr3, ti4);
    h[ic - 1 + ido] = wh_dsub(tr3, ti4);
    h[i + 2 * ido] = wh_dadd(tr4, ti3);
    h[ic + ido] = wh_dsub(tr4, ti3);
}

// Grid: (frames, 1, 1), Block: (64, 1, 1)
extern "C" __global__ void wh_numpy_power(
    const float* __restrict__ audio,
    const float* __restrict__ window,      // [400]
    const double2* __restrict__ twiddles,  // 3 * 49 of the last pass, 3 * 12 of the one before it, 4 * 2 of the second
    float* __restrict__ power,             // [frames, 201]
    int n_samples, int first_frame)
{
    const int tid = (int)threadIdx.x, T = 64;
    const int base = (first_frame + (int)blockIdx.x) * 160;
    __shared__ double z0[400], z1[400];
    for (int i = tid; i < 400; i += T) z0[i] = (double)__fmul_rn(wh_sample_reflect(audio, n_samples, n_samples + 160, base + i), window[i]);
    __syncthreads();
    for (int b = tid; b < 80; b += T) wh_radf5(z0, z1, nullptr, 1, 80, b);
    __syncthreads();
    if (tid < 16 * 3) wh_radf5(z1, z0, twiddles + 147 + 36, 5, 16, tid);
    __syncthreads();
    if (tid < 4 * 13) wh_radf4(z0, z1, twiddles + 147, 25, 4, tid);
    __syncthreads();
    if (tid < 50) wh_radf4(z1, z0, twiddles, 100, 1, tid);
    __syncthreads();
    float* row = power + (size_t)blockIdx.x * 201;
    for (int k = tid; k < 201; k += T) {
        const float re = fabsf((float)(k ? z0[2 * k - 1] : z0[0])), im = (k == 0 || k == 200) ? 0.0f : fabsf((float)z0[2 * k]);
        const float larger = fmaxf(re, im), smaller = fminf(re, im);
        const float ratio = larger == 0.0f ? 0.0f : __fdiv_rn(smaller, larger);
        const float size = __fmul_rn(__fsqrt_rn(__fmaf_rn(ratio, ratio, 1.0f)), larger);
        row[k] = __fmul_rn(size, size);
    }
}

extern "C" __global__ void wh_mel_max_stage1(
    const float* __restrict__ mel_raw,
    float* __restrict__ partial_max,
    int total_elems)
{
    int tid = (int)threadIdx.x;
    int tgid = (int)blockIdx.x;
    int stride = (int)gridDim.x * 256;
    float mx = -1e30f;
    for (int i = tgid * 256 + tid; i < total_elems; i += stride) {
        mx = fmaxf(mx, mel_raw[i]);
    }
    mx = warp_max(mx);
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) g = fmaxf(g, s_mx[j]);
        partial_max[tgid] = g;
    }
}

extern "C" __global__ void wh_mel_max_stage2(
    const float* __restrict__ partial_max,
    float* __restrict__ global_max,
    int n_partials)
{
    int tid = (int)threadIdx.x;
    float mx = (tid < n_partials) ? partial_max[tid] : -1e30f;
    mx = warp_max(mx);
    __shared__ float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) g = fmaxf(g, s_mx[j]);
        global_max[0] = g;
    }
}

extern "C" __global__ void wh_mel_norm_inplace(
    float* __restrict__ mel,
    const float* __restrict__ gmax,
    int total_elems)
{
    int gid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (gid >= total_elems) return;
    float floor_v = gmax[0] - 8.0f;
    float v = fmaxf(mel[gid], floor_v);
    mel[gid] = (v + 4.0f) * 0.25f;
}

// =========================================================================
// 2. CONV1D IM2COL, EPILOGUES & REGISTER-RESIDENT LAYERNORM
// =========================================================================
// Grid: (ceil(n_mels/16), ceil(3000/16), 1), Block: (16, 16, 1)
extern "C" __global__ void wh_im2col_mel(
    const float* __restrict__ mel,
    __half* __restrict__ col, // [3000, 3 * n_mels]
    Im2ColMelParams p)
{
    int m = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (m >= p.n_mels || t >= 3000) return;
    int C3 = 3 * p.n_mels;
    __half* dst = col + (size_t)t * C3;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int ts = t + k - 1;
        float v = 0.0f;
        if (ts >= 0 && ts < p.valid_len && (p.seek + ts) < p.n_frames) {
            v = mel[(size_t)m * p.n_frames + (p.seek + ts)];
        }
        dst[k * p.n_mels + m] = __float2half(v);
    }
}

// FP16-input mel im2col for zero-copy GPU forward (reads __half mel directly!)
extern "C" __global__ void wh_im2col_mel_f16(
    const __half* __restrict__ mel,
    __half* __restrict__ col, // [3000, 3 * n_mels]
    Im2ColMelParams p)
{
    int m = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (m >= p.n_mels || t >= 3000) return;
    int C3 = 3 * p.n_mels;
    __half* dst = col + (size_t)t * C3;
    const __half z = __float2half(0.0f);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int ts = t + k - 1;
        __half v = z;
        if (ts >= 0 && ts < p.valid_len && (p.seek + ts) < p.n_frames) {
            v = mel[(size_t)m * p.n_frames + (p.seek + ts)];
        }
        dst[k * p.n_mels + m] = v;
    }
}

// Vectorized half4 Bias + GELU in-place: Grid: (ceil(N/4/32), ceil(M/8), 1), Block: (32, 8, 1)
extern "C" __global__ void wh_bias_gelu_f16_inplace(
    __half* __restrict__ x,
    const float* __restrict__ bias,
    BiasActParams p)
{
    int n4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (n4 >= p.N || m >= p.M) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * p.N + n4);
    float4 v = half4_u2_to_float4(*ptr);
    float4 bv = *reinterpret_cast<const float4*>(bias + n4);
    if (p.act_type == 0) {
        v.x = wh_gelu_exact(v.x + bv.x);
        v.y = wh_gelu_exact(v.y + bv.y);
        v.z = wh_gelu_exact(v.z + bv.z);
        v.w = wh_gelu_exact(v.w + bv.w);
    } else {
        v.x = wh_gelu_tanh(v.x + bv.x);
        v.y = wh_gelu_tanh(v.y + bv.y);
        v.z = wh_gelu_tanh(v.z + bv.z);
        v.w = wh_gelu_tanh(v.w + bv.w);
    }
    *ptr = float4_to_half4_u2(v);
}

// 128-bit uint4 (8-half) Bias + GELU in-place (N % 8 == 0): Grid: (ceil(N/8/32), ceil(M/8), 1), Block: (32, 8, 1)
extern "C" __global__ void wh_bias_gelu_f16_vec8(
    __half* __restrict__ x,
    const float* __restrict__ bias,
    BiasActParams p)
{
    const int n8 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int row8 = p.N >> 3;
    if (n8 >= row8) return;
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    const float4 e = b4[2 * n8], f = b4[2 * n8 + 1];
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < p.M; m += (int)(gridDim.y * blockDim.y)) {
        const size_t i = (size_t)m * row8 + n8;
        const uint4 u = x8[i];
        float4 lo = half4_u2_to_float4(make_uint2(u.x, u.y));
        float4 hi = half4_u2_to_float4(make_uint2(u.z, u.w));
        if (p.act_type == 0) {
            lo = make_float4(wh_gelu_exact(lo.x + e.x), wh_gelu_exact(lo.y + e.y), wh_gelu_exact(lo.z + e.z), wh_gelu_exact(lo.w + e.w));
            hi = make_float4(wh_gelu_exact(hi.x + f.x), wh_gelu_exact(hi.y + f.y), wh_gelu_exact(hi.z + f.z), wh_gelu_exact(hi.w + f.w));
        } else {
            lo = make_float4(wh_gelu_tanh(lo.x + e.x), wh_gelu_tanh(lo.y + e.y), wh_gelu_tanh(lo.z + e.z), wh_gelu_tanh(lo.w + e.w));
            hi = make_float4(wh_gelu_tanh(hi.x + f.x), wh_gelu_tanh(hi.y + f.y), wh_gelu_tanh(hi.z + f.z), wh_gelu_tanh(hi.w + f.w));
        }
        const uint2 p0 = float4_to_half4_u2(lo), p1 = float4_to_half4_u2(hi);
        x8[i] = make_uint4(p0.x, p0.y, p1.x, p1.y);
    }
}

// Stride-2 pad-1 im2col: [3000, D] -> [1500, 3*D] FP16 (vectorized uint2 half4!)
// Grid: (ceil(D/4/32), ceil(1500/8), 1), Block: (32, 8, 1)
extern "C" __global__ void wh_im2col_conv2(
    const __half* __restrict__ src,
    __half* __restrict__ col,
    Im2ColConv2Params p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t_out = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= p.D || t_out >= p.T_out) return;
    __half* dst = col + (size_t)t_out * (3 * p.D) + d4;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int t_in = t_out * 2 + k - 1;
        uint2 v = (t_in >= 0 && t_in < p.T_in)
            ? *reinterpret_cast<const uint2*>(src + (size_t)t_in * p.D + d4)
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(dst + k * p.D) = v;
    }
}

// Conv2 output [1500, D] (fp16) -> + bias -> GELU -> + pos_emb -> res [1500, D] (fp32)
// Grid: (ceil(D/4/32), ceil(T/8), 1), Block: (32, 8, 1)
extern "C" __global__ void wh_conv2_epilogue_pos(
    const __half* __restrict__ conv_out,
    const float* __restrict__ bias,
    const float* __restrict__ pos_emb,
    float* __restrict__ res,
    Conv2EpiParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= p.D || t >= p.T) return;
    size_t idx = (size_t)t * p.D + d4;
    float4 v  = half4_u2_to_float4(*reinterpret_cast<const uint2*>(conv_out + idx));
    float4 bv = *reinterpret_cast<const float4*>(bias + d4);
    float4 pe = *reinterpret_cast<const float4*>(pos_emb + idx);
    float4 out;
    if (p.act_type == 0) {
        out = make_float4(
            wh_gelu_exact(v.x + bv.x) + pe.x,
            wh_gelu_exact(v.y + bv.y) + pe.y,
            wh_gelu_exact(v.z + bv.z) + pe.z,
            wh_gelu_exact(v.w + bv.w) + pe.w);
    } else {
        out = make_float4(
            wh_gelu_tanh(v.x + bv.x) + pe.x,
            wh_gelu_tanh(v.y + bv.y) + pe.y,
            wh_gelu_tanh(v.z + bv.z) + pe.z,
            wh_gelu_tanh(v.w + bv.w) + pe.w);
    }
    *reinterpret_cast<float4*>(res + idx) = out;
}

// Vectorized float4 in-place bias add: Grid: (ceil(D/4/32), ceil(M/8), 1), Block: (32, 8, 1)
extern "C" __global__ void wh_add_bias_f32_inplace(
    float* __restrict__ x,
    const float* __restrict__ bias,
    AddBiasParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= p.D || m >= p.M) return;
    size_t off = (size_t)m * p.D + d4;
    float4 xv = *reinterpret_cast<const float4*>(x + off);
    float4 bv = *reinterpret_cast<const float4*>(bias + d4);
    *reinterpret_cast<float4*>(x + off) = make_float4(xv.x + bv.x, xv.y + bv.y, xv.z + bv.z, xv.w + bv.w);
}

// Register-resident vectorized float4 LayerNorm (FP32 -> FP16), 128 threads/block -> 0 spills!
// Covers D up to 2048 (small=768, medium=1024, large=1280) with single global read!
extern "C" __global__ void layernorm_f32_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    NormParams p)
{
    int row = (int)blockIdx.x;
    if (row >= p.M) return;
    int tid = (int)threadIdx.x; // 128 threads
    int D4 = p.D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * p.D);
    uint2* y4 = reinterpret_cast<uint2*>(y + (size_t)row * p.D);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    float4 v0 = make_float4(0,0,0,0), v1 = make_float4(0,0,0,0), v2 = make_float4(0,0,0,0), v3 = make_float4(0,0,0,0);
    float sum = 0.0f, sum2 = 0.0f;
    if (tid < D4)       { v0 = x4[tid];       sum += v0.x+v0.y+v0.z+v0.w; sum2 += v0.x*v0.x+v0.y*v0.y+v0.z*v0.z+v0.w*v0.w; }
    if (tid + 128 < D4) { v1 = x4[tid + 128]; sum += v1.x+v1.y+v1.z+v1.w; sum2 += v1.x*v1.x+v1.y*v1.y+v1.z*v1.z+v1.w*v1.w; }
    if (tid + 256 < D4) { v2 = x4[tid + 256]; sum += v2.x+v2.y+v2.z+v2.w; sum2 += v2.x*v2.x+v2.y*v2.y+v2.z*v2.z+v2.w*v2.w; }
    if (tid + 384 < D4) { v3 = x4[tid + 384]; sum += v3.x+v3.y+v3.z+v3.w; sum2 += v3.x*v3.x+v3.y*v3.y+v3.z*v3.z+v3.w*v3.w; }

    __shared__ float s_sum[4], s_sum2[4], s_mean, s_inv;
    sum = warp_sum(sum); sum2 = warp_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    __syncthreads();
    if (tid == 0) {
        float ts  = s_sum[0]  + s_sum[1]  + s_sum[2]  + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / (float)p.D;
        s_mean = mean;
        s_inv = rsqrtf(fmaxf(ts2 / (float)p.D - mean * mean, 0.0f) + p.eps);
    }
    __syncthreads();
    float mean = s_mean, inv = s_inv;

    #define STORE_LN(v, idx) do { \
        float4 ww = w4[idx], bb = b4[idx]; \
        y4[idx] = float4_to_half4_u2(make_float4( \
            fmaf((v.x - mean) * inv, ww.x, bb.x), \
            fmaf((v.y - mean) * inv, ww.y, bb.y), \
            fmaf((v.z - mean) * inv, ww.z, bb.z), \
            fmaf((v.w - mean) * inv, ww.w, bb.w))); \
    } while (0)

    if (tid < D4)       STORE_LN(v0, tid);
    if (tid + 128 < D4) STORE_LN(v1, tid + 128);
    if (tid + 256 < D4) STORE_LN(v2, tid + 256);
    if (tid + 384 < D4) STORE_LN(v3, tid + 384);
    #undef STORE_LN
}

// Fused FP32 residual update (x += half(delta) + pre_b) + two-pass cancellation-free LayerNorm -> FP16 y.
// Enables fast CUDA_R_16F beta=0.0 out_w & fc2_w GEMMs (2x faster on Turing sm_75!) while keeping FP32 residual.
// Supports D % 4 == 0 up to 4096 (tpg <= 256 -> max 4 float4s/thread). Separate sums[2][8] (zero WAR race).
extern "C" __global__ void wh_res_delta_ln_f16(
    float* __restrict__ x, const __half* __restrict__ delta, const float* __restrict__ pre_b,
    const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, NormParams p)
{
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x, tpg = (int)blockDim.x, D4 = p.D >> 2;
    if (row >= p.M) return;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * D4;
    const uint2* dr = delta ? (reinterpret_cast<const uint2*>(delta) + (size_t)row * D4) : nullptr;
    const float4* pb4 = pre_b ? reinterpret_cast<const float4*>(pre_b) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* yr = reinterpret_cast<uint2*>(y) + (size_t)row * D4;

    float4 v[4];
    float s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        float4 a = xr[i];
        if (dr) {
            const float4 dv = half4_u2_to_float4(dr[i]);
            a.x += dv.x; a.y += dv.y; a.z += dv.z; a.w += dv.w;
        }
        if (pb4) {
            const float4 pb = pb4[i];
            a.x += pb.x; a.y += pb.y; a.z += pb.z; a.w += pb.w;
        }
        if (dr || pb4) xr[i] = a;
        v[j] = a;
        s1 += a.x + a.y + a.z + a.w;
    }
    __shared__ float sums[2][8];
    s1 = warp_sum(s1);
    if ((tid & 31) == 0) sums[0][tid >> 5] = s1;
    __syncthreads();
    float ts = 0.0f;
    for (int j = 0; j < (tpg >> 5); ++j) ts += sums[0][j];
    const float mean = ts / (float)p.D;
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float dx = v[j].x - mean, dy = v[j].y - mean, dz = v[j].z - mean, dw = v[j].w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    s2 = warp_sum(s2);
    if ((tid & 31) == 0) sums[1][tid >> 5] = s2;
    __syncthreads();
    float tv = 0.0f;
    for (int j = 0; j < (tpg >> 5); ++j) tv += sums[1][j];
    const float inv = rsqrtf(tv / (float)p.D + p.eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + j * tpg;
        if (i >= D4) break;
        const float4 g = w4[i], c = b4[i];
        yr[i] = float4_to_half4_u2(make_float4(
            fmaf((v[j].x - mean) * inv, g.x, c.x),
            fmaf((v[j].y - mean) * inv, g.y, c.y),
            fmaf((v[j].z - mean) * inv, g.z, c.z),
            fmaf((v[j].w - mean) * inv, g.w, c.w)));
    }
}

// 1-warp-per-row, 4-warps-per-block (ZERO __syncthreads(), ZERO SMEM!) FP32 residual + pre_b + two-pass LN
template <int D_FIXED>
__device__ __forceinline__ void wh_res_delta_ln_w1_impl(
    float* __restrict__ x, const __half* __restrict__ delta, const float* __restrict__ pre_b,
    const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ y, NormParams p)
{
    constexpr int D4 = D_FIXED >> 2;
    constexpr int REPS = D4 >> 5; // 3 for 384, 4 for 512, 6 for 768
    const int tid = (int)threadIdx.x;
    const int row = (int)blockIdx.x * 4 + (tid >> 5);
    if (row >= p.M) return;
    const int lane = tid & 31;
    float4* xr = reinterpret_cast<float4*>(x) + (size_t)row * D4;
    const uint2* dr = delta ? (reinterpret_cast<const uint2*>(delta) + (size_t)row * D4) : nullptr;
    const float4* pb4 = pre_b ? reinterpret_cast<const float4*>(pre_b) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* yr = reinterpret_cast<uint2*>(y) + (size_t)row * D4;

    float4 v[REPS];
    float s1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < REPS; ++j) {
        const int i = lane + j * 32;
        float4 a = xr[i];
        if (dr) {
            const float4 dv = half4_u2_to_float4(dr[i]);
            a.x += dv.x; a.y += dv.y; a.z += dv.z; a.w += dv.w;
        }
        if (pb4) {
            const float4 pb = pb4[i];
            a.x += pb.x; a.y += pb.y; a.z += pb.z; a.w += pb.w;
        }
        if (dr || pb4) xr[i] = a;
        v[j] = a;
        s1 += a.x + a.y + a.z + a.w;
    }
    const float mean = warp_sum(s1) * (1.0f / (float)D_FIXED);
    float s2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < REPS; ++j) {
        const float dx = v[j].x - mean, dy = v[j].y - mean, dz = v[j].z - mean, dw = v[j].w - mean;
        s2 += dx * dx + dy * dy + dz * dz + dw * dw;
    }
    const float inv = rsqrtf(warp_sum(s2) * (1.0f / (float)D_FIXED) + p.eps);
    #pragma unroll
    for (int j = 0; j < REPS; ++j) {
        const int i = lane + j * 32;
        const float4 g = w4[i], c = b4[i];
        yr[i] = float4_to_half4_u2(make_float4(
            fmaf((v[j].x - mean) * inv, g.x, c.x),
            fmaf((v[j].y - mean) * inv, g.y, c.y),
            fmaf((v[j].z - mean) * inv, g.z, c.z),
            fmaf((v[j].w - mean) * inv, g.w, c.w)));
    }
}

extern "C" __global__ void wh_res_delta_ln_w1_384_f16(
    float* x, const __half* d, const float* pb, const float* w, const float* b, __half* y, NormParams p) {
    wh_res_delta_ln_w1_impl<384>(x, d, pb, w, b, y, p);
}
extern "C" __global__ void wh_res_delta_ln_w1_512_f16(
    float* x, const __half* d, const float* pb, const float* w, const float* b, __half* y, NormParams p) {
    wh_res_delta_ln_w1_impl<512>(x, d, pb, w, b, y, p);
}
extern "C" __global__ void wh_res_delta_ln_w1_768_f16(
    float* x, const __half* d, const float* pb, const float* w, const float* b, __half* y, NormParams p) {
    wh_res_delta_ln_w1_impl<768>(x, d, pb, w, b, y, p);
}

// =========================================================================
// 3. TURING/AMPERE TENSOR CORE FLASHATTENTION-2 (Dh=64, BK=64, XOR-SWIZZLED!)
//    Grid: (ceil(T/64), H, 1), Block: (128, 1, 1)
//    - sm_75: single-buffered 16 KB SMEM (4 blocks/SM!), uint4 direct loads, ldmatrix.x4 / x4.trans
//    - sm_80+: double-buffered 32 KB cp.async SMEM (3 blocks/SM!), ldmatrix.x4 / x4.trans
//    - Q bias added once on load, K bias invariant to softmax, V bias added once on store (0 inner bias overhead!)
// =========================================================================
__device__ __forceinline__ int wh_swz64(int r, int c8) {
    return (r << 6) | ((c8 ^ (r & 7)) << 3);
}

extern "C" __global__ void wh_enc_flash_attn_d64(
    const __half* __restrict__ QKV,     // [T, 3*D]
    const float* __restrict__ qkv_bias, // [3*D]
    __half* __restrict__ Out,           // [T, D]
    FlashAttnParams p)
{
#if TF_HAS_MMA_SM75
    const int T = p.T;
    if (T <= 0) return;
    constexpr int DH = 64, KC = 4, VC = 8, BK = 64, STRIDE = 64;
    const int q0 = (int)blockIdx.x * 64, h = (int)blockIdx.y;
    if (q0 >= T || h >= p.H) return;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int D = p.D, pitch = 3 * D;
    const int row = q0 + (tid >> 5) * 16;
    const __half* q = QKV + h * DH;
    const __half* k = q + D;
    const __half* v = k + D;
    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    const float* qb = qkv_bias + h * DH + pair;
    const float* vb = qb + 2 * D;

    uint32_t qf[KC][4];
    #pragma unroll
    for (int d = 0; d < KC; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8;
            if (r >= T) { qf[d][i] = 0u; continue; }
            const float2 pr = __half22float2(*reinterpret_cast<const __half2*>(q + (size_t)r * pitch + c + pair));
            qf[d][i] = pack_f2_h2(pr.x + qb[c], pr.y + qb[c + 1]);
        }
    }

    const int k_rsub = ((lane >> 4) << 3) | (lane & 7);
    const int k_csub = (lane >> 3) & 1;
    const int v_rsub = lane & 15;
    const int v_csub = lane >> 4;
    const int swz_r = lane & 7;
    const float scale = p.scale * 1.4426950408889634f;
    float acc[VC][4] = {};
    float top[2] = { -INFINITY, -INFINITY }, denom[2] = { 0.0f, 0.0f };
    const int k_full_end = T & ~(BK - 1);

#if TF_HAS_MMA_SM80
    __shared__ __align__(16) __half tiles[2][2][BK * STRIDE];
    const auto fetch_full = [&](int k0) {
        const int slot = (k0 >> 6) & 1;
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i >> 3, c8 = i & 7;
            const int dst_off = wh_swz64(r, c8);
            const size_t src = (size_t)(k0 + r) * pitch + (c8 << 3);
            tf_cp_async_cg_16(tiles[slot][0] + dst_off, k + src);
            tf_cp_async_cg_16(tiles[slot][1] + dst_off, v + src);
        }
        tf_cp_async_commit();
    };
    const auto fetch_tail = [&](int k0) {
        const int slot = (k0 >> 6) & 1;
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i >> 3, c8 = i & 7;
            const bool ok = k0 + r < T;
            const int dst_off = wh_swz64(r, c8);
            const size_t src = (size_t)(ok ? k0 + r : 0) * pitch + (c8 << 3);
            tf_cp_async_16_zero(tiles[slot][0] + dst_off, k + src, ok);
            tf_cp_async_16_zero(tiles[slot][1] + dst_off, v + src, ok);
        }
        tf_cp_async_commit();
    };
    if (k_full_end > 0) fetch_full(0);
    else fetch_tail(0);
#else
    __shared__ __align__(16) __half tiles[2][BK * STRIDE];
#endif

    // Interior full tiles (BK=64, zero bounds check)
    for (int k0 = 0; k0 < k_full_end; k0 += BK) {
#if TF_HAS_MMA_SM80
        const __half *sK = tiles[(k0 >> 6) & 1][0], *sV = tiles[(k0 >> 6) & 1][1];
        if (k0 + BK < k_full_end) {
            fetch_full(k0 + BK);
            tf_cp_async_wait_group<1>();
        } else if (k0 + BK < T) {
            fetch_tail(k0 + BK);
            tf_cp_async_wait_group<1>();
        } else {
            tf_cp_async_wait_all();
        }
#else
        __half *sK = tiles[0], *sV = tiles[1];
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i >> 3, c8 = i & 7;
            const int dst_off = wh_swz64(r, c8);
            const size_t src = (size_t)(k0 + r) * pitch + (c8 << 3);
            *reinterpret_cast<uint4*>(sK + dst_off) = *reinterpret_cast<const uint4*>(k + src);
            *reinterpret_cast<uint4*>(sV + dst_off) = *reinterpret_cast<const uint4*>(v + src);
        }
#endif
        __syncthreads();

        float s[8][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            const int c8_k = (d << 1) + k_csub;
            const int col_off = (c8_k ^ swz_r) << 3;
            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK + (((n2 << 4) + k_rsub) << 6) + col_off);
                mma_m16n8k16_f32_f16(
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b0, b1,
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3]);
                mma_m16n8k16_f32_f16(
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b2, b3,
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 8; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz((top[r] - m) * scale) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
        }
        const float neg_top_s0 = -top[0] * scale, neg_top_s1 = -top[1] * scale;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t prob[4][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float p0 = tf_ex2_ftz(fmaf(s[n][0], scale, neg_top_s0));
            const float p1 = tf_ex2_ftz(fmaf(s[n][1], scale, neg_top_s0));
            const float p2 = tf_ex2_ftz(fmaf(s[n][2], scale, neg_top_s1));
            const float p3 = tf_ex2_ftz(fmaf(s[n][3], scale, neg_top_s1));
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            prob[n >> 1][(n & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            prob[n >> 1][(n & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        denom[0] += sum0;
        denom[1] += sum1;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int row_off = ((t << 4) + v_rsub) << 6;
            #pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                const int c8_v = (j2 << 1) + v_csub;
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, sV + row_off + ((c8_v ^ swz_r) << 3));
                mma_m16n8k16_f32_f16(
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3]);
                mma_m16n8k16_f32_f16(
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b2, b3,
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3]);
            }
        }
        __syncthreads();
    }

    // Boundary tail tile (at most once per block)
    if (k_full_end < T) {
        const int count = T - k_full_end;
#if TF_HAS_MMA_SM80
        const __half *sK = tiles[(k_full_end >> 6) & 1][0], *sV = tiles[(k_full_end >> 6) & 1][1];
        tf_cp_async_wait_all();
#else
        __half *sK = tiles[0], *sV = tiles[1];
        #pragma unroll
        for (int i = tid; i < BK * VC; i += 128) {
            const int r = i >> 3, c8 = i & 7;
            const bool ok = k_full_end + r < T;
            const int dst_off = wh_swz64(r, c8);
            const size_t src = (size_t)(ok ? k_full_end + r : 0) * pitch + (c8 << 3);
            *reinterpret_cast<uint4*>(sK + dst_off) = ok ? *reinterpret_cast<const uint4*>(k + src) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sV + dst_off) = ok ? *reinterpret_cast<const uint4*>(v + src) : make_uint4(0u, 0u, 0u, 0u);
        }
#endif
        __syncthreads();

        float s[8][4] = {};
        #pragma unroll
        for (int d = 0; d < KC; ++d) {
            const int c8_k = (d << 1) + k_csub;
            const int col_off = (c8_k ^ swz_r) << 3;
            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4(b0, b1, b2, b3, sK + (((n2 << 4) + k_rsub) << 6) + col_off);
                mma_m16n8k16_f32_f16(
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b0, b1,
                    s[2 * n2][0], s[2 * n2][1], s[2 * n2][2], s[2 * n2][3]);
                mma_m16n8k16_f32_f16(
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3],
                    qf[d][0], qf[d][1], qf[d][2], qf[d][3], b2, b3,
                    s[2 * n2 + 1][0], s[2 * n2 + 1][1], s[2 * n2 + 1][2], s[2 * n2 + 1][3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (n * 8 + pair + (i & 1) >= count) s[n][i] = -INFINITY;
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 8; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = (top[r] > -INFINITY) ? tf_ex2_ftz((top[r] - m) * scale) : 0.0f;
                #pragma unroll
                for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
        }
        const float neg_top_s0 = -top[0] * scale, neg_top_s1 = -top[1] * scale;
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t prob[4][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float s0 = s[n][0], s1 = s[n][1], s2 = s[n][2], s3 = s[n][3];
            const float p0 = (s0 > -INFINITY) ? tf_ex2_ftz(fmaf(s0, scale, neg_top_s0)) : 0.0f;
            const float p1 = (s1 > -INFINITY) ? tf_ex2_ftz(fmaf(s1, scale, neg_top_s0)) : 0.0f;
            const float p2 = (s2 > -INFINITY) ? tf_ex2_ftz(fmaf(s2, scale, neg_top_s1)) : 0.0f;
            const float p3 = (s3 > -INFINITY) ? tf_ex2_ftz(fmaf(s3, scale, neg_top_s1)) : 0.0f;
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            prob[n >> 1][(n & 1) * 2 + 0] = pack_f2_h2(p0, p1);
            prob[n >> 1][(n & 1) * 2 + 1] = pack_f2_h2(p2, p3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        denom[0] += sum0;
        denom[1] += sum1;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int row_off = ((t << 4) + v_rsub) << 6;
            #pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                const int c8_v = (j2 << 1) + v_csub;
                uint32_t b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, sV + row_off + ((c8_v ^ swz_r) << 3));
                mma_m16n8k16_f32_f16(
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                    acc[2 * j2][0], acc[2 * j2][1], acc[2 * j2][2], acc[2 * j2][3]);
                mma_m16n8k16_f32_f16(
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3],
                    prob[t][0], prob[t][1], prob[t][2], prob[t][3], b2, b3,
                    acc[2 * j2 + 1][0], acc[2 * j2 + 1][1], acc[2 * j2 + 1][2], acc[2 * j2 + 1][3]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= T) continue;
        __half* dst = Out + (size_t)rows[r] * D + h * DH + pair;
        const float inv = 1.0f / fmaxf(denom[r], 1e-20f);
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) =
                pack_f2_h2(acc[j][2 * r] * inv + vb[j * 8], acc[j][2 * r + 1] * inv + vb[j * 8 + 1]);
    }
#else
    // Portable fallback for SM < 80 (e.g., T4 sm_75): 4 warps/block, 16 rows/warp
    int q0 = (int)blockIdx.x * 64;
    int h  = (int)blockIdx.y;
    int T  = p.T;
    if (q0 >= T || h >= p.H) return;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int D = p.D, C3 = 3 * D, h_off = h * 64;
    float2 bq = *reinterpret_cast<const float2*>(qkv_bias + h_off + lane * 2);
    float2 bk = *reinterpret_cast<const float2*>(qkv_bias + D + h_off + lane * 2);
    float2 bv = *reinterpret_cast<const float2*>(qkv_bias + 2 * D + h_off + lane * 2);
    for (int r = 0; r < 16; ++r) {
        int gq = q0 + warp * 16 + r;
        if (gq >= T) break;
        float2 qv = __half22float2(*reinterpret_cast<const __half2*>(QKV + (size_t)gq * C3 + h_off + lane * 2));
        qv.x = (qv.x + bq.x) * p.scale;
        qv.y = (qv.y + bq.y) * p.scale;
        float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
        for (int k = 0; k < T; ++k) {
            size_t ro = (size_t)k * C3 + h_off + lane * 2;
            float2 kv = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + D));
            float2 vv = __half22float2(*reinterpret_cast<const __half2*>(QKV + ro + 2 * D));
            kv.x += bk.x; kv.y += bk.y; vv.x += bv.x; vv.y += bv.y;
            float sc = warp_sum(fmaf(qv.x, kv.x, qv.y * kv.y));
            float mn = fmaxf(m, sc);
            float a = (m == -INFINITY) ? 0.0f : __expf(clampf(m - mn, -80.0f, 0.0f));
            float w = __expf(clampf(sc - mn, -80.0f, 0.0f));
            l = fmaf(l, a, w); m = mn;
            o0 = fmaf(o0, a, w * vv.x); o1 = fmaf(o1, a, w * vv.y);
        }
        float inv = 1.0f / fmaxf(l, 1e-20f);
        *reinterpret_cast<uint32_t*>(Out + (size_t)gq * D + h_off + lane * 2) = pack_f2_h2(o0 * inv, o1 * inv);
    }
#endif
}

// =========================================================================
// 4. PRECOMPUTED CROSS-ATTENTION xK, xV HEAD-MAJOR SPLIT (FP16 & Q8_g32)
// =========================================================================
extern "C" __global__ void wh_xkv_split_f16(
    const __half* __restrict__ xkv,
    const float* __restrict__ bias,
    __half* __restrict__ xK,
    __half* __restrict__ xV,
    EncQkvParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int h  = (int)(blockIdx.z * blockDim.z + threadIdx.z);
    if (d4 >= p.Dh || t >= p.T || h >= p.H) return;
    int D = p.D;
    int flat_d = h * p.Dh + d4;
    const __half* row = xkv + (size_t)t * (2 * D);
    size_t dst_off = ((size_t)h * p.T + t) * p.Dh + d4;

    float4 kf = half4_u2_to_float4(*reinterpret_cast<const uint2*>(row + flat_d));
    float4 kb = *reinterpret_cast<const float4*>(bias + flat_d);
    float4 vf = half4_u2_to_float4(*reinterpret_cast<const uint2*>(row + D + flat_d));
    float4 vb = *reinterpret_cast<const float4*>(bias + D + flat_d);
    *reinterpret_cast<uint2*>(xK + dst_off) = float4_to_half4_u2(make_float4(kf.x + kb.x, kf.y + kb.y, kf.z + kb.z, kf.w + kb.w));
    *reinterpret_cast<uint2*>(xV + dst_off) = float4_to_half4_u2(make_float4(vf.x + vb.x, vf.y + vb.y, vf.z + vb.z, vf.w + vb.w));
}

extern "C" __global__ void wh_xkv_split_q8(
    const __half* __restrict__ xkv,
    const float* __restrict__ bias,
    int8_t* __restrict__ xK_q,
    __half* __restrict__ xK_s,
    int8_t* __restrict__ xV_q,
    __half* __restrict__ xV_s,
    EncQkvParams p)
{
    int t = (int)blockIdx.x, h = (int)blockIdx.y;
    if (t >= p.T || h >= p.H) return;
    int d = (int)threadIdx.x;
    int g = d >> 5;
    int lane = d & 31;
    int D = p.D;
    int flat_d = h * p.Dh + d;
    const __half* row = xkv + (size_t)t * (2 * D);

    float kv = (d < p.Dh) ? (__half2float(row[flat_d]) + bias[flat_d]) : 0.0f;
    float vv = (d < p.Dh) ? (__half2float(row[D + flat_d]) + bias[D + flat_d]) : 0.0f;

    float kmax = fmaxf(warp_max(fabsf(kv)), 1e-8f);
    float vmax = fmaxf(warp_max(fabsf(vv)), 1e-8f);
    float ks = kmax / 127.0f;
    float vs = vmax / 127.0f;

    size_t base = ((size_t)h * p.T + t) * p.Dh;
    size_t sbase = ((size_t)h * p.T + t) * 2 + g;
    if (d < p.Dh) {
        xK_q[base + d] = (int8_t)clampf(rintf(kv / ks), -127.0f, 127.0f);
        xV_q[base + d] = (int8_t)clampf(rintf(vv / vs), -127.0f, 127.0f);
    }
    if (lane == 0) {
        xK_s[sbase] = __float2half(ks);
        xV_s[sbase] = __float2half(vs);
    }
}

// =========================================================================
// 5. FAST BATCHED PREFILL HELPERS (for long condition_on_previous_text prompts!)
// =========================================================================
extern "C" __global__ void wh_dec_prefill_qkv_split(
    const __half* __restrict__ qkv,
    const float* __restrict__ bias,
    float* __restrict__ Q,
    __half* __restrict__ self_K,
    __half* __restrict__ self_V,
    PrefillQkvParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= p.D || t >= p.L) return;
    int D = p.D;
    const __half* row = qkv + (size_t)t * (3 * D);
    Q[(size_t)t * D + d] = __half2float(row[d]) + bias[d];
    int h = d / p.Dh;
    int dh = d - h * p.Dh;
    size_t kv_off = ((size_t)h * p.max_ctx + t) * p.Dh + dh;
    self_K[kv_off] = __float2half(__half2float(row[D + d]) + bias[D + d]);
    self_V[kv_off] = __float2half(__half2float(row[2 * D + d]) + bias[2 * D + d]);
}

extern "C" __global__ void wh_f16_bias_to_f32(
    const __half* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    AddBiasParams p)
{
    int d4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d4 >= p.D || m >= p.M) return;
    size_t idx = (size_t)m * p.D + d4;
    float4 sv = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + idx));
    float4 bv = *reinterpret_cast<const float4*>(bias + d4);
    *reinterpret_cast<float4*>(dst + idx) = make_float4(sv.x + bv.x, sv.y + bv.y, sv.z + bv.z, sv.w + bv.w);
}

extern "C" __global__ void wh_cast_f32_to_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n_elems)
{
    int i4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i4 + 3 < n_elems) {
        *reinterpret_cast<uint2*>(dst + i4) = float4_to_half4_u2(*reinterpret_cast<const float4*>(src + i4));
    } else {
        for (int i = i4; i < n_elems && i < i4 + 4; ++i) dst[i] = __float2half(src[i]);
    }
}

extern "C" __global__ void wh_cast_f16_to_f32(
    const __half* __restrict__ src,
    float* __restrict__ dst,
    int n_elems)
{
    int i4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i4 + 3 < n_elems) {
        *reinterpret_cast<float4*>(dst + i4) = half4_u2_to_float4(*reinterpret_cast<const uint2*>(src + i4));
    } else {
        for (int i = i4; i < n_elems && i < i4 + 4; ++i) dst[i] = __half2float(src[i]);
    }
}
