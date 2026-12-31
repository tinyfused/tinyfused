// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Parakeet (TDT 0.6B v3 & Ultra) NVRTC Kernels (tf_parakeet_cuda.cuh)
// Runtime-compiled via NVRTC -> native sm_XX CUBIN (ZERO PyTorch / NeMo / ONNX!).
//
// Features:
//   1. GPU Mel Spectrogram supporting BOTH exact NeMo/HF ParakeetFeatureExtractor (mel_mode=0)
//      AND exact parakeet-mlx (mel_mode=1) parity!
//   2. GPU 8x DwStridingSubsampling (conv0+ReLU, dw3x3 x2, add_bias_relu, transpose)
//   3. 24-layer FastConformer Encoder (D=1024, H=8, Dh=128, FFN=4096):
//      - Register-resident float4 LayerNorm (D=1024, 128 threads -> 2 float4s/thread, 1 read!)
//      - O(T)-memory Ampere/Ada Tensor Core (`mma.sync.m16n8k16`) RelPos FlashAttention-2:
//        BM=64, BN=32, Dh=128, 48 KB exact smem (XOR-swizzled, zero bank conflicts,
//        zero T*T DRAM -> 305s+ unchunked with ZERO OOM, ZERO register spills!)
//      - Fused GLU, BN-folded DWConv1d k=9 + SiLU, vectorized SiLU
//   4. Zero-Sync Blank-Skipping GPU TDT Decoder (2L LSTM 640 + Joint 8198):
//      - Supports FP16 (uint4 128-bit), Zero-I2F __half2 Q8_g32 (PRMT+HSUB2), AND
//        BF12 2-plane (1.5 B/w) + CSR exact-FP32 escape list!
//      - 100% CUDA-Graph capturable (32-step zero-sync batches!)

#include "tf_cuda_common.cuh"
#include "tf_cuda_wmma.cuh"

#define PK_NEG_LARGE (-1e30f)

// =========================================================================
// 1. GPU Mel Spectrogram (mel_mode=0: exact NeMo/HF; mel_mode=1: exact parakeet-mlx)
// =========================================================================
struct PkMelParams {
    int n_samples;
    int n_frames;
    int win_len;    // 400
    int hop_len;    // 160
    int n_mels;     // 128
    float preemph;  // 0.97
    int mel_mode;   // 0 = NeMo/HF exact, 1 = parakeet-mlx exact
};

__device__ __forceinline__ float pk_sample_preemph_reflect(const float* x, int n_samples, float preemph, int idx_padded) {
    int p = idx_padded - 256;
    if (p < 0) p = -p;
    else if (p >= n_samples) p = 2 * (n_samples - 1) - p;
    p = max(0, min(p, n_samples - 1));
    float v = x[p];
    if (p > 0) v -= preemph * x[p - 1];
    return v;
}

extern "C" __global__ void pk_mel_stft(
    const float* __restrict__ audio,
    const float* __restrict__ hann_periodic, // [400] (used when mel_mode==1)
    const float* __restrict__ mel_fb,        // [128, 257]
    float* __restrict__ mel_raw,             // [n_frames, 128]
    PkMelParams p)
{
    int frame = (int)blockIdx.x;
    if (frame >= p.n_frames) return;
    int tid = (int)threadIdx.x; // 0..255

    __shared__ float re[512];
    __shared__ float im[512];

    if (p.mel_mode == 0) {
        // Exact NeMo / HF ParakeetFeatureExtractor: center=True constant-zero pad, symmetric Hann(400) at k in [56..455]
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
                    // Exact symmetric Hann(400): 0.5 * (1 - cos(2*pi*n / 399))
                    int n = k - 56;
                    float hw = 0.5f * (1.0f - cosf(6.2831853071795864769f * (float)n / 399.0f));
                    val = v * hw;
                }
            }
            unsigned int rev = __brev((unsigned int)k) >> 23;
            re[rev] = val;
            im[rev] = 0.0f;
        }
    } else {
        // Exact parakeet-mlx: reflect pad, periodic Hann(400) at k in [0..399]
        int base = frame * p.hop_len;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int k = tid + pass * 256;
            float val = 0.0f;
            if (k < p.win_len) {
                val = pk_sample_preemph_reflect(audio, p.n_samples, p.preemph, base + k) * hann_periodic[k];
            }
            unsigned int rev = __brev((unsigned int)k) >> 23;
            re[rev] = val;
            im[rev] = 0.0f;
        }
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

    if (p.mel_mode == 0) {
        float r = re[tid], m = im[tid];
        im[tid] = fmaf(r, r, m * m);
        if (tid == 0) {
            float r256 = re[256], m256 = im[256];
            im[256] = fmaf(r256, r256, m256 * m256);
        }
    } else {
        float a = fabsf(re[tid]) + fabsf(im[tid]);
        im[tid] = a * a;
        if (tid == 0) {
            float a256 = fabsf(re[256]) + fabsf(im[256]);
            im[256] = a256 * a256;
        }
    }
    __syncthreads();

    if (tid < p.n_mels) {
        const float* fb = mel_fb + (size_t)tid * 257;
        float acc = 0.0f;
        for (int k = 0; k < 257; ++k) acc = fmaf(fb[k], im[k], acc);
        float guard = (p.mel_mode == 0) ? 5.960464477539063e-8f : 1e-5f;
        mel_raw[(size_t)frame * p.n_mels + tid] = logf(acc + guard);
    }
}

extern "C" __global__ void pk_mel_norm(
    const float* __restrict__ mel_raw,
    float* __restrict__ mel_norm,
    PkMelParams p)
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
    float denom = (p.mel_mode == 0) ? (float)max(T - 1, 1) : (float)max(T, 1);
    float var = tf_block_sum(sq, s_sq) / denom;
    float inv_std = 1.0f / (sqrtf(fmaxf(var, 0.0f)) + 1e-5f);
    for (int t = tid; t < T; t += tpg) {
        mel_norm[(size_t)t * M + m] = (mel_raw[(size_t)t * M + m] - mean) * inv_std;
    }
}

// =========================================================================
// 2. GPU 8x DwStridingSubsampling (ReLU activation)
// =========================================================================
struct PkSubConvParams {
    int T_in, F_in;
    int T_out, F_out;
    int C;
};

// The three subsampling kernels count time along x and channels along z: only x has room for a long recording.
extern "C" __global__ void pk_sub_conv0_relu(
    const float* __restrict__ x,
    const float* __restrict__ w, // [256, 9]
    const float* __restrict__ b, // [256]
    __half* __restrict__ y,
    PkSubConvParams p)
{
    int c  = (int)(blockIdx.z * blockDim.x + threadIdx.x);
    int fo = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int to = (int)blockIdx.x;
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

extern "C" __global__ void pk_sub_dw(
    const __half* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    PkSubConvParams p)
{
    int c  = (int)(blockIdx.z * blockDim.x + threadIdx.x);
    int fo = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int to = (int)blockIdx.x;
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

extern "C" __global__ void pk_add_bias_relu_f16(
    __half* __restrict__ x,
    const float* __restrict__ b,
    int M, int C)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int r  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= C || r >= M) return;
    __half* p = x + (size_t)r * C + c4;
    float4 v = tf_load_half4_as_float4(p);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    tf_store_float4_as_half4(p, make_float4(
        fmaxf(v.x + bv.x, 0.0f), fmaxf(v.y + bv.y, 0.0f),
        fmaxf(v.z + bv.z, 0.0f), fmaxf(v.w + bv.w, 0.0f)));
}

extern "C" __global__ void pk_sub_transpose(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    PkSubConvParams p)
{
    int c = (int)(blockIdx.z * blockDim.x + threadIdx.x);
    int f = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int t = (int)blockIdx.x;
    if (c >= p.C || f >= p.F_out || t >= p.T_out) return;
    dst[((size_t)t * p.C + c) * p.F_out + f] = src[((size_t)t * p.F_out + f) * p.C + c];
}

extern "C" __global__ void pk_add_bias_f32(
    float* __restrict__ x,
    const float* __restrict__ b,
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
// 3. FastConformer Encoder Helpers (Register-Resident LayerNorm, SiLU, GLU, DWConv1d)
// =========================================================================
// Register-resident float4 LayerNorm for D=1024 (128 threads x 2 float4s -> 1 global read!)
extern "C" __global__ void __launch_bounds__(128) pk_layernorm_1024_to_f16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __half* __restrict__ y,
    int T, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * 1024);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);

    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 128];

    float sum  = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
    float sum2 = (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
               + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w);

    __shared__ float s_sum[4], s_sum2[4];
    sum  = tf_warp_sum(sum);
    sum2 = tf_warp_sum(sum2);
    if (lane == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();

    float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 1024.0f);
    float var  = (s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) * (1.0f / 1024.0f) - mean * mean;
    float inv  = rsqrtf(fmaxf(var, 0.0f) + eps);

    __half* yh = y + (size_t)row * 1024;
    float4 ww0 = w4[tid], bb0 = b4[tid];
    tf_store_float4_as_half4(yh + tid * 4, make_float4(
        fmaf((v0.x - mean)*inv, ww0.x, bb0.x),
        fmaf((v0.y - mean)*inv, ww0.y, bb0.y),
        fmaf((v0.z - mean)*inv, ww0.z, bb0.z),
        fmaf((v0.w - mean)*inv, ww0.w, bb0.w)));
    float4 ww1 = w4[tid + 128], bb1 = b4[tid + 128];
    tf_store_float4_as_half4(yh + (tid + 128) * 4, make_float4(
        fmaf((v1.x - mean)*inv, ww1.x, bb1.x),
        fmaf((v1.y - mean)*inv, ww1.y, bb1.y),
        fmaf((v1.z - mean)*inv, ww1.z, bb1.z),
        fmaf((v1.w - mean)*inv, ww1.w, bb1.w)));
}

// Fused norm_out (in-place on b_res) + optional next layer norm_ff1 (-> b_xnorm f16) OR cast to f16!
extern "C" __global__ void __launch_bounds__(128) pk_layernorm_1024_inplace_fused(
    float* __restrict__ x,
    const float* __restrict__ w_out,
    const float* __restrict__ b_out,
    const float* __restrict__ w_next, // optional: next layer norm_ff1.w (nullptr -> just cast to f16!)
    const float* __restrict__ b_next,
    __half* __restrict__ y_next,      // optional: output f16 buffer (nullptr -> skip)
    int T, float eps)
{
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float4* x4 = reinterpret_cast<float4*>(x + (size_t)row * 1024);
    const float4* wo4 = reinterpret_cast<const float4*>(w_out);
    const float4* bo4 = reinterpret_cast<const float4*>(b_out);

    float4 v0 = x4[tid];
    float4 v1 = x4[tid + 128];

    __shared__ float s_sum[4], s_sum2[4];
    float sum  = tf_warp_sum((v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w));
    float sum2 = tf_warp_sum((v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
                           + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w));
    if (lane == 0) { s_sum[wid] = sum; s_sum2[wid] = sum2; }
    __syncthreads();

    float mean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 1024.0f);
    float inv  = rsqrtf(fmaxf((s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) * (1.0f / 1024.0f) - mean * mean, 0.0f) + eps);

    float4 ww0 = wo4[tid], bb0 = bo4[tid];
    v0 = make_float4(fmaf((v0.x - mean)*inv, ww0.x, bb0.x), fmaf((v0.y - mean)*inv, ww0.y, bb0.y),
                     fmaf((v0.z - mean)*inv, ww0.z, bb0.z), fmaf((v0.w - mean)*inv, ww0.w, bb0.w));
    float4 ww1 = wo4[tid + 128], bb1 = bo4[tid + 128];
    v1 = make_float4(fmaf((v1.x - mean)*inv, ww1.x, bb1.x), fmaf((v1.y - mean)*inv, ww1.y, bb1.y),
                     fmaf((v1.z - mean)*inv, ww1.z, bb1.z), fmaf((v1.w - mean)*inv, ww1.w, bb1.w));
    x4[tid]       = v0;
    x4[tid + 128] = v1;

    if (!y_next) return;
    __half* yh = y_next + (size_t)row * 1024;
    if (!w_next) {
        tf_store_float4_as_half4(yh + tid * 4, v0);
        tf_store_float4_as_half4(yh + (tid + 128) * 4, v1);
        return;
    }

    // Fuse next layer's norm_ff1 right in registers (eliminates extra global read of b_res!)
    float nsum  = tf_warp_sum((v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w));
    float nsum2 = tf_warp_sum((v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w)
                            + (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w));
    __syncthreads();
    if (lane == 0) { s_sum[wid] = nsum; s_sum2[wid] = nsum2; }
    __syncthreads();
    float nmean = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 1024.0f);
    float ninv  = rsqrtf(fmaxf((s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3]) * (1.0f / 1024.0f) - nmean * nmean, 0.0f) + eps);

    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    const float4* bn4 = reinterpret_cast<const float4*>(b_next);
    float4 nw0 = wn4[tid], nb0 = bn4[tid];
    tf_store_float4_as_half4(yh + tid * 4, make_float4(
        fmaf((v0.x - nmean)*ninv, nw0.x, nb0.x), fmaf((v0.y - nmean)*ninv, nw0.y, nb0.y),
        fmaf((v0.z - nmean)*ninv, nw0.z, nb0.z), fmaf((v0.w - nmean)*ninv, nw0.w, nb0.w)));
    float4 nw1 = wn4[tid + 128], nb1 = bn4[tid + 128];
    tf_store_float4_as_half4(yh + (tid + 128) * 4, make_float4(
        fmaf((v1.x - nmean)*ninv, nw1.x, nb1.x), fmaf((v1.y - nmean)*ninv, nw1.y, nb1.y),
        fmaf((v1.z - nmean)*ninv, nw1.z, nb1.z), fmaf((v1.w - nmean)*ninv, nw1.w, nb1.w)));
}

extern "C" __global__ void pk_silu_inplace_f16(__half* __restrict__ x, int n4) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n4) return;
    __half* p = x + (size_t)idx * 4;
    float4 v = tf_load_half4_as_float4(p);
    tf_store_float4_as_half4(p, make_float4(tf_siluf(v.x), tf_siluf(v.y), tf_siluf(v.z), tf_siluf(v.w)));
}

extern "C" __global__ void pk_glu_f16(
    const __half* __restrict__ src, // [T, 2048]
    __half* __restrict__ dst,       // [T, 1024]
    int T, int D)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int t  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= D || t >= T) return;
    size_t row2 = (size_t)t * (2 * D);
    float4 a = tf_load_half4_as_float4(src + row2 + c4);
    float4 b = tf_load_half4_as_float4(src + row2 + D + c4);
    tf_store_float4_as_half4(dst + (size_t)t * D + c4, make_float4(
        a.x * tf_sigmoidf(b.x), a.y * tf_sigmoidf(b.y),
        a.z * tf_sigmoidf(b.z), a.w * tf_sigmoidf(b.w)));
}

extern "C" __global__ void pk_dwconv1d_k9_silu(
    const __half* __restrict__ x,
    const float* __restrict__ dw_w, // [1024, 9]
    const float* __restrict__ dw_b, // [1024]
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
// 4. RelPositionalEncoding + O(T) Tensor Core RelPos FlashAttention-2 (Dh=128)
// =========================================================================
extern "C" __global__ void pk_rel_pos_emb(__half* __restrict__ pos_emb, int T, int D) {
    int pair = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row  = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int L = 2 * T - 1;
    if (pair >= D / 2 || row >= L) return;
    float pos = (float)((T - 1) - row);
    float div = __expf((float)(2 * pair) * (-9.210340371976184f / (float)D));
    float s, c;
    sincosf(pos * div, &s, &c);
    pos_emb[(size_t)row * D + 2 * pair]     = __float2half(s);
    pos_emb[(size_t)row * D + 2 * pair + 1] = __float2half(c);
}

// Transpose P[Lpos, 1024] -> Ph[8, Lpos, 128] (used once at init for P_cache[24][8, 1023, 128])
extern "C" __global__ void pk_pos_to_heads(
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

// O(T)-memory Ampere/Ada Tensor Core (`mma.sync.m16n8k16`) RelPos FlashAttention-2 (Dh=128)!
//   - Grid: ((T+63)/64, 8, 1), Block: 128 threads (4 warps x 16 Q rows = 64 Q rows, BN=32 K rows)
//   - Static smem = 48.0 KB EXACT (XOR-swizzled -> 0 bank conflicts, 2 blocks/SM, ZERO T*T DRAM!)
//   - Reads QKV[T, 3072] directly (fuses +bias_u/+bias_v) AND P from either P_cache (p_stride=128)
//     or dynamic P[Lpos, 1024] (p_stride=1024) with ZERO intermediate head-transpose buffers!
__device__ __forceinline__ int swz128(int r, int c8) { return (r << 4) + (c8 ^ (r & 7)); }
__device__ __forceinline__ int swz32(int r, int c8)  { return (r << 2) + (c8 ^ (r & 3)); }

__device__ __forceinline__ void pk_relpos_flash_attn(
    const __half* __restrict__ QKV,    // [T, 3072]
    const __half* __restrict__ P_head, // head-specific base ptr (P_cache[h] or P_dyn + h*128)
    const float* __restrict__ bias_u,  // [1024]
    const float* __restrict__ bias_v,  // [1024]
    __half* __restrict__ Out,          // [T, 1024]
    int T,
    int p_stride,       // 128 (if P_cache head-major) or 1024 (if P_dyn [Lpos, 1024])
    int p_row_base,     // (kPrePosMaxT - T) if P_cache, else 0
    int p_total_rows,   // kPrePosLen if P_cache, else (2*T - 1)
    float scale)        // 1 / sqrt(128)
{
    int i0 = (int)blockIdx.x * 64;
    int h  = (int)blockIdx.y;
    if (i0 >= T || h >= 8) return;

    int tid  = (int)threadIdx.x; // 0..127
    int wid  = tid >> 5;         // 0..3
    int lane = tid & 31;
    int h_off = h * 128;

    // Select head pointer inside P_head:
    // If p_stride == 128 -> P_head is [8, p_total_rows, 128]; else P_head is [p_total_rows, 1024].
    const __half* P_base = (p_stride == 128)
        ? (P_head + (size_t)h * p_total_rows * 128)
        : (P_head + h_off);

#if TF_HAS_MMA_SM75
    __shared__ uint4 sQu[64 * 16];   // 16,384 B (64 x 128 halfs, XOR-swizzled)
    __shared__ uint4 sQv[64 * 16];   // 16,384 B
    __shared__ uint4 sTile[32 * 16]; //  8,192 B (reused: sK[32*128], sP[96*32]=6KB, sV[32*128])
    __shared__ float sS[4 * 16 * 32];//  8,192 B (per-warp AC+BD score staging)

    // 1. Load Q[i0..i0+63, 0..127] + bias_u / bias_v into sQu & sQv (1024 uint4s / 128t = 8 iters)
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
            __half2 hu0 = __floats2half2_rn(q0.x + bu0.x, q0.y + bu0.y);
            __half2 hu1 = __floats2half2_rn(q0.z + bu0.z, q0.w + bu0.w);
            __half2 hu2 = __floats2half2_rn(q1.x + bu1.x, q1.y + bu1.y);
            __half2 hu3 = __floats2half2_rn(q1.z + bu1.z, q1.w + bu1.w);
            qu_v = make_uint4(*reinterpret_cast<const unsigned*>(&hu0), *reinterpret_cast<const unsigned*>(&hu1),
                              *reinterpret_cast<const unsigned*>(&hu2), *reinterpret_cast<const unsigned*>(&hu3));
            __half2 hv0 = __floats2half2_rn(q0.x + bv0.x, q0.y + bv0.y);
            __half2 hv1 = __floats2half2_rn(q0.z + bv0.z, q0.w + bv0.w);
            __half2 hv2 = __floats2half2_rn(q1.x + bv1.x, q1.y + bv1.y);
            __half2 hv3 = __floats2half2_rn(q1.z + bv1.z, q1.w + bv1.w);
            qv_v = make_uint4(*reinterpret_cast<const unsigned*>(&hv0), *reinterpret_cast<const unsigned*>(&hv1),
                              *reinterpret_cast<const unsigned*>(&hv2), *reinterpret_cast<const unsigned*>(&hv3));
        }
        int sw = swz128(r, c8);
        sQu[sw] = qu_v;
        sQv[sw] = qv_v;
    }
    __syncthreads();

    float O[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }
    float m0 = PK_NEG_LARGE, m1 = PK_NEG_LARGE;
    float l0 = 0.0f, l1 = 0.0f;

    int group = lane >> 2;
    int t4    = lane & 3;
    int row0  = group;
    int row1  = group + 8;
    int q_r   = wid * 16 + (lane & 15);
    int q_c8  = (lane >> 4); // 0 or 1 (in units of 8 halfs)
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
        // --- Stage 1: Load K[j0..j0+31, 0..127] into sTile (512 uint4s / 128t = 4 iters) ---
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 4;
            int c8 = idx & 15;
            int gj = j0 + r;
            uint4 v = (gj < T)
                ? *reinterpret_cast<const uint4*>(K_base + (size_t)gj * 3072 + (c8 << 3))
                : make_uint4(0u, 0u, 0u, 0u);
            sTile[swz128(r, c8)] = v;
        }
        __syncthreads();

        // Compute AC[16, 32] = Qu_warp[16, 128] @ K[32, 128]^T -> store into myS[16][32]
        {
            float AC[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                AC[nt][0] = 0.0f; AC[nt][1] = 0.0f; AC[nt][2] = 0.0f; AC[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned int a0, a1, a2, a3;
                tf_ldmatrix_x4(a0, a1, a2, a3, &sQu[swz128(q_r, ks * 2 + q_c8)]);
                #pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    unsigned int b0, b1, b2, b3;
                    tf_ldmatrix_x4(b0, b1, b2, b3, &sTile[swz128(nt * 8 + k_r, ks * 2 + k_c8)]);
                    tf_mma_m16n8k16_f16_f32_compat(AC[nt][0], AC[nt][1], AC[nt][2], AC[nt][3],
                                            a0, a1, a2, a3, b0, b1,
                                            AC[nt][0], AC[nt][1], AC[nt][2], AC[nt][3]);
                    tf_mma_m16n8k16_f16_f32_compat(AC[nt+1][0], AC[nt+1][1], AC[nt+1][2], AC[nt+1][3],
                                            a0, a1, a2, a3, b2, b3,
                                            AC[nt+1][0], AC[nt+1][1], AC[nt+1][2], AC[nt+1][3]);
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

        // --- Stage 2: BD[16, 48] = Qv_warp[16, 128] @ P[p_lo..p_lo+95, 128]^T in 4 x 32-dim chunks! ---
        {
            float BD[6][4];
            #pragma unroll
            for (int nt = 0; nt < 6; ++nt) {
                BD[nt][0] = 0.0f; BD[nt][1] = 0.0f; BD[nt][2] = 0.0f; BD[nt][3] = 0.0f;
            }
            int p_lo_blk = j0 + (T - 1) - (i0 + 63);
            #pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                // Load P[p_lo_blk..p_lo_blk+95, ch*32 .. ch*32+31]: 96 * 4 = 384 uint4s = 3 iters/thread!
                int d_off = ch * 32;
                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    int idx = tid + it * 128;
                    int pr = idx >> 2;
                    int c8 = idx & 3;
                    int gp = p_lo_blk + pr;
                    uint4 pv = make_uint4(0u, 0u, 0u, 0u);
                    if (gp >= 0 && gp < Lpos) {
                        int row_in_p = p_row_base + gp;
                        pv = *reinterpret_cast<const uint4*>(P_base + (size_t)row_in_p * p_stride + d_off + (c8 << 3));
                    }
                    sTile[swz32(pr, c8)] = pv;
                }
                __syncthreads();

                // 2 K-steps (k=0, 16) inside this 32-dim chunk
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    unsigned int a0, a1, a2, a3;
                    tf_ldmatrix_x4(a0, a1, a2, a3, &sQv[swz128(q_r, ch * 4 + sub * 2 + q_c8)]);
                    #pragma unroll
                    for (int nt = 0; nt < 6; nt += 2) {
                        unsigned int b0, b1, b2, b3;
                        tf_ldmatrix_x4(b0, b1, b2, b3, &sTile[swz32(p_warp_off + nt * 8 + k_r, sub * 2 + k_c8)]);
                        tf_mma_m16n8k16_f16_f32_compat(BD[nt][0], BD[nt][1], BD[nt][2], BD[nt][3],
                                                a0, a1, a2, a3, b0, b1,
                                                BD[nt][0], BD[nt][1], BD[nt][2], BD[nt][3]);
                        tf_mma_m16n8k16_f16_f32_compat(BD[nt+1][0], BD[nt+1][1], BD[nt+1][2], BD[nt+1][3],
                                                a0, a1, a2, a3, b2, b3,
                                                BD[nt+1][0], BD[nt+1][1], BD[nt+1][2], BD[nt+1][3]);
                    }
                }
                __syncthreads();
            }

            // Scatter-add valid Toeplitz entries BD[row, cp] -> myS[row, cp - (15 - row)] (bijection!)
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

        // --- Stage 3: Load V[j0..j0+31, 0..127] into sTile + Online Softmax in registers ---
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = tid + it * 128;
            int r = idx >> 4;
            int c8 = idx & 15;
            int gj = j0 + r;
            uint4 v = (gj < T)
                ? *reinterpret_cast<const uint4*>(V_base + (size_t)gj * 3072 + (c8 << 3))
                : make_uint4(0u, 0u, 0u, 0u);
            sTile[swz128(r, c8)] = v;
        }

        float P[4][4];
        float tm0 = PK_NEG_LARGE, tm1 = PK_NEG_LARGE;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = nt * 8 + t4 * 2;
            int g0 = j0 + c0, g1 = g0 + 1;
            float s0 = (g0 < T) ? (myS[row0 * 32 + c0]     * scale) : PK_NEG_LARGE;
            float s1 = (g1 < T) ? (myS[row0 * 32 + c0 + 1] * scale) : PK_NEG_LARGE;
            float s2 = (g0 < T) ? (myS[row1 * 32 + c0]     * scale) : PK_NEG_LARGE;
            float s3 = (g1 < T) ? (myS[row1 * 32 + c0 + 1] * scale) : PK_NEG_LARGE;
            P[nt][0] = s0; P[nt][1] = s1; P[nt][2] = s2; P[nt][3] = s3;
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
        for (int dt = 0; dt < 16; ++dt) {
            O[dt][0] *= alpha0; O[dt][1] *= alpha0;
            O[dt][2] *= alpha1; O[dt][3] *= alpha1;
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int g0 = j0 + nt * 8 + t4 * 2, g1 = g0 + 1;
            float p0 = (g0 < T) ? tf_expf(P[nt][0] - m0_new) : 0.0f;
            float p1 = (g1 < T) ? tf_expf(P[nt][1] - m0_new) : 0.0f;
            float p2 = (g0 < T) ? tf_expf(P[nt][2] - m1_new) : 0.0f;
            float p3 = (g1 < T) ? tf_expf(P[nt][3] - m1_new) : 0.0f;
            P[nt][0] = p0; P[nt][1] = p1; P[nt][2] = p2; P[nt][3] = p3;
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

        // --- Stage 4: O[16, 128] += P[16, 32] @ sTile[32, 128] via Tensor Cores! ---
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned int a0 = tf_pack_f32x2_to_f16x2(P[2*ks][0],   P[2*ks][1]);
            unsigned int a1 = tf_pack_f32x2_to_f16x2(P[2*ks][2],   P[2*ks][3]);
            unsigned int a2 = tf_pack_f32x2_to_f16x2(P[2*ks+1][0], P[2*ks+1][1]);
            unsigned int a3 = tf_pack_f32x2_to_f16x2(P[2*ks+1][2], P[2*ks+1][3]);
            int kk = ks * 16;
            #pragma unroll
            for (int dt = 0; dt < 16; dt += 2) {
                unsigned int b0, b1, b2, b3;
                tf_ldmatrix_x4_trans(b0, b1, b2, b3, &sTile[swz128(kk + v_r, dt + v_c8)]);
                tf_mma_m16n8k16_f16_f32_compat(O[dt][0], O[dt][1], O[dt][2], O[dt][3],
                                        a0, a1, a2, a3, b0, b1,
                                        O[dt][0], O[dt][1], O[dt][2], O[dt][3]);
                tf_mma_m16n8k16_f16_f32_compat(O[dt+1][0], O[dt+1][1], O[dt+1][2], O[dt+1][3],
                                        a0, a1, a2, a3, b2, b3,
                                        O[dt+1][0], O[dt+1][1], O[dt+1][2], O[dt+1][3]);
            }
        }
        __syncthreads();
    }

    // 5. Normalize & write directly to flat Out[T, 1024]
    float inv_l0 = 1.0f / fmaxf(l0, 1e-30f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-30f);
    int r0 = i0 + wid * 16 + row0;
    int r1 = i0 + wid * 16 + row1;
    int c_off = h_off + t4 * 2;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        if (r0 < T) {
            *reinterpret_cast<__half2*>(Out + (size_t)r0 * 1024 + c_off + dt * 8) =
                __floats2half2_rn(O[dt][0] * inv_l0, O[dt][1] * inv_l0);
        }
        if (r1 < T) {
            *reinterpret_cast<__half2*>(Out + (size_t)r1 * 1024 + c_off + dt * 8) =
                __floats2half2_rn(O[dt][2] * inv_l1, O[dt][3] * inv_l1);
        }
    }
#else
    // Portable fallback for SM < 80
    int Lpos = 2 * T - 1;
    int d4 = lane * 4;
    for (int q_step = 0; q_step < 16; ++q_step) {
        int i = i0 + wid * 16 + q_step;
        if (i >= T) continue;
        float4 qr = tf_load_half4_as_float4(QKV + (size_t)i * 3072 + h_off + d4);
        float4 bu = *reinterpret_cast<const float4*>(bias_u + h_off + d4);
        float4 bv = *reinterpret_cast<const float4*>(bias_v + h_off + d4);
        float4 qu = make_float4(qr.x+bu.x, qr.y+bu.y, qr.z+bu.z, qr.w+bu.w);
        float4 qv = make_float4(qr.x+bv.x, qr.y+bv.y, qr.z+bv.z, qr.w+bv.w);
        float m_i = PK_NEG_LARGE, l_i = 0.0f;
        float4 acc = make_float4(0,0,0,0);
        for (int j = 0; j < T; ++j) {
            float4 kj = tf_load_half4_as_float4(QKV + (size_t)j * 3072 + 1024 + h_off + d4);
            int gp = j + (T - 1) - i;
            float4 pj = tf_load_half4_as_float4(P_base + (size_t)(p_row_base + gp) * p_stride + d4);
            float score = tf_warp_sum(tf_dot4(qu, kj) + tf_dot4(qv, pj)) * scale;
            float mn = fmaxf(m_i, score);
            float al = (m_i <= -1e29f) ? 0.0f : tf_expf(m_i - mn);
            float w  = tf_expf(score - mn);
            l_i = fmaf(l_i, al, w);
            float4 vj = tf_load_half4_as_float4(QKV + (size_t)j * 3072 + 2048 + h_off + d4);
            acc = make_float4(fmaf(acc.x, al, w*vj.x), fmaf(acc.y, al, w*vj.y), fmaf(acc.z, al, w*vj.z), fmaf(acc.w, al, w*vj.w));
            m_i = mn;
        }
        float inv = 1.0f / fmaxf(l_i, 1e-30f);
        tf_store_float4_as_half4(Out + (size_t)i * 1024 + h_off + d4,
            make_float4(acc.x*inv, acc.y*inv, acc.z*inv, acc.w*inv));
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) pk_relpos_flash_attn_128(
    const __half* __restrict__ QKV, const __half* __restrict__ P_head, const float* __restrict__ bias_u, const float* __restrict__ bias_v,
    __half* __restrict__ Out, int T, int p_stride, int p_row_base, int p_total_rows, float scale)
{
    pk_relpos_flash_attn(QKV, P_head, bias_u, bias_v, Out, T, p_stride, p_row_base, p_total_rows, scale);
}

// =========================================================================
// 5. Zero-Sync CUDA-Graph-Capturable GPU TDT Decoder (FP16 / Zero-I2F Q8 / BF12)
// =========================================================================
struct TdtState {
    int t;
    int T;
    int last_token;   // -1 initially (zero embed), else [0..8191]
    int new_symbols;
    int max_symbols;  // 10
    int need_lstm;    // 1 when LSTM+pred must run, 0 on blank-skip!
    int n_emitted;
    int max_out;
    int done;
    int quant_mode;   // 0 = fp16, 1 = q8_g32, 2 = bf12
    int full_alignment;
};

struct BF12Ptrs {
    const uint8_t* p0;
    const uint8_t* p1;
    const uint8_t* ebase;
    const int32_t* esc_ptr;
    const int32_t* esc_col;
    const float*   esc_val;
};

// Dot helpers for K=1280 (5 x 256) and K=640 (5 x 128)
__device__ __forceinline__ float pk_dot_f16_k1280(const __half* w_row, const float* x_s, int lane) {
    float acc = 0.0f;
    int lane8 = lane << 3;
    #pragma unroll
    for (int base = 0; base < 1280; base += 256) {
        int gk = base + lane8;
        uint4 u = tf_ld_cs_u4(w_row + gk);
        float4 x0 = *reinterpret_cast<const float4*>(x_s + gk);
        float4 x1 = *reinterpret_cast<const float4*>(x_s + gk + 4);
        acc += tf_dot4(tf_half4_u2_to_float4(make_uint2(u.x, u.y)), x0)
             + tf_dot4(tf_half4_u2_to_float4(make_uint2(u.z, u.w)), x1);
    }
    return tf_warp_sum(acc);
}

__device__ __forceinline__ float pk_dot_q8_k1280(const int8_t* w_row, const __half* s_row, const float* x_s, int lane) {
    float acc = 0.0f;
    int lane8 = lane << 3;
    #pragma unroll
    for (int base = 0; base < 1280; base += 256) {
        int gk = base + lane8;
        float sc = __half2float(s_row[gk >> 5]);
        uint2 w8 = tf_ld_cs_u2(w_row + gk);
        float4 x0 = *reinterpret_cast<const float4*>(x_s + gk);
        float4 x1 = *reinterpret_cast<const float4*>(x_s + gk + 4);
        acc = fmaf(sc, tf_dot4(tf_q8x4_to_float4(w8.x), x0) + tf_dot4(tf_q8x4_to_float4(w8.y), x1), acc);
    }
    return tf_warp_sum(acc);
}

__device__ __forceinline__ float pk_dot_bf12_k1280(BF12Ptrs bf, int row, const float* x_s, int lane) {
    const uint8_t* p0_row = bf.p0 + (size_t)row * 1280;
    const uint8_t* p1_row = bf.p1 + (size_t)row * 640;
    uint32_t eb_m1 = (uint32_t)bf.ebase[row];
    float acc = 0.0f;
    int lane8 = lane << 3;
    #pragma unroll
    for (int base = 0; base < 1280; base += 256) {
        int gk = base + lane8;
        uint2 p0_8 = tf_ld_cs_u2(p0_row + gk);
        uint32_t p1_8 = tf_ld_cs_u32(p1_row + (gk >> 1));
        float4 x0 = *reinterpret_cast<const float4*>(x_s + gk);
        float4 x1 = *reinterpret_cast<const float4*>(x_s + gk + 4);
        acc += tf_dot4(tf_bf12x4_to_float4(p0_8.x, p1_8 & 0xFFFFu, eb_m1), x0)
             + tf_dot4(tf_bf12x4_to_float4(p0_8.y, p1_8 >> 16, eb_m1), x1);
    }
    int es0 = bf.esc_ptr[row], es1 = bf.esc_ptr[row + 1];
    for (int idx = es0 + lane; idx < es1; idx += 32) acc = fmaf(bf.esc_val[idx], x_s[bf.esc_col[idx]], acc);
    return tf_warp_sum(acc);
}

__device__ __forceinline__ float pk_dot_f16_k640(const __half* w_row, const float* x_s, int lane) {
    float acc = 0.0f;
    int lane4 = lane << 2;
    #pragma unroll
    for (int base = 0; base < 640; base += 128) {
        int gk = base + lane4;
        float4 wv = tf_unpack_half4_u2(tf_ld_cs_u2(w_row + gk));
        float4 xv = *reinterpret_cast<const float4*>(x_s + gk);
        acc += tf_dot4(wv, xv);
    }
    return tf_warp_sum(acc);
}

__device__ __forceinline__ float pk_dot_q8_k640(const int8_t* w_row, const __half* s_row, const float* x_s, int lane) {
    float acc = 0.0f;
    int lane4 = lane << 2;
    #pragma unroll
    for (int base = 0; base < 640; base += 128) {
        int gk = base + lane4;
        float sc = __half2float(s_row[gk >> 5]);
        uint32_t w4 = tf_ld_cs_u32(w_row + gk);
        float4 xv = *reinterpret_cast<const float4*>(x_s + gk);
        acc = fmaf(sc, tf_dot4(tf_q8x4_to_float4(w4), xv), acc);
    }
    return tf_warp_sum(acc);
}

__device__ __forceinline__ float pk_dot_bf12_k640(BF12Ptrs bf, int row, const float* x_s, int lane) {
    const uint8_t* p0_row = bf.p0 + (size_t)row * 640;
    const uint8_t* p1_row = bf.p1 + (size_t)row * 320;
    uint32_t eb_m1 = (uint32_t)bf.ebase[row];
    float acc = 0.0f;
    int lane4 = lane << 2;
    #pragma unroll
    for (int base = 0; base < 640; base += 128) {
        int gk = base + lane4;
        uint32_t p0_4 = tf_ld_cs_u32(p0_row + gk);
        uint32_t p1_16 = (uint32_t)tf_ld_cs_u16(p1_row + (gk >> 1));
        float4 xv = *reinterpret_cast<const float4*>(x_s + gk);
        acc += tf_dot4(tf_bf12x4_to_float4(p0_4, p1_16, eb_m1), xv);
    }
    int es0 = bf.esc_ptr[row], es1 = bf.esc_ptr[row + 1];
    for (int idx = es0 + lane; idx < es1; idx += 32) acc = fmaf(bf.esc_val[idx], x_s[bf.esc_col[idx]], acc);
    return tf_warp_sum(acc);
}

// 160 blocks x 128 threads (4 units/block, 4 warps = 4 gates i,f,g,o)
extern "C" __global__ void __launch_bounds__(128) pk_tdt_lstm_fused(
    const TdtState* __restrict__ st,
    const __half* __restrict__ embed,
    const float* __restrict__ x_in,
    const float* __restrict__ h_prev,
    const float* __restrict__ c_prev,
    const void* __restrict__ Wxh,
    const __half* __restrict__ Sxh,
    BF12Ptrs bf,
    const float* __restrict__ bias,
    float* __restrict__ h_cand,
    float* __restrict__ c_cand,
    int layer_idx)
{
    if (st->done || !st->need_lstm) return;
    int u0 = (int)blockIdx.x * 4;
    if (u0 >= 640) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ float xh[1280];
    int tok = st->last_token;
    for (int k = tid; k < 640; k += 128) {
        xh[k]       = (layer_idx == 0) ? ((tok < 0) ? 0.0f : __half2float(embed[(size_t)tok * 640 + k])) : x_in[k];
        xh[640 + k] = h_prev[k];
    }
    __syncthreads();

    float acc[4];
    int qm = st->quant_mode;
    #pragma unroll
    for (int du = 0; du < 4; ++du) {
        int row = wid * 640 + (u0 + du);
        float v = bias[row];
        if (qm == 0)      v += pk_dot_f16_k1280(reinterpret_cast<const __half*>(Wxh) + (size_t)row * 1280, xh, lane);
        else if (qm == 1) v += pk_dot_q8_k1280(reinterpret_cast<const int8_t*>(Wxh) + (size_t)row * 1280, Sxh + (size_t)row * 40, xh, lane);
        else              v += pk_dot_bf12_k1280(bf, row, xh, lane);
        acc[du] = v;
    }

    __shared__ float gates[4][4];
    if (lane == 0) {
        #pragma unroll
        for (int du = 0; du < 4; ++du) gates[du][wid] = acc[du];
    }
    __syncthreads();

    if (tid < 4) {
        int u = u0 + tid;
        float gi = tf_sigmoidf(gates[tid][0]);
        float gf = tf_sigmoidf(gates[tid][1]);
        float gg = tf_tanhf(gates[tid][2]);
        float go = tf_sigmoidf(gates[tid][3]);
        float c_new = fmaf(gf, c_prev[u], gi * gg);
        c_cand[u] = c_new;
        h_cand[u] = go * tf_tanhf(c_new);
    }
}

// 160 blocks x 128 threads (1 row/warp = 4 rows/block -> 640 rows!)
extern "C" __global__ void __launch_bounds__(128) pk_tdt_pred_proj(
    const TdtState* __restrict__ st,
    const float* __restrict__ h1_cand,
    const void* __restrict__ Wp,
    const __half* __restrict__ Sp,
    BF12Ptrs bf,
    const float* __restrict__ bp,
    float* __restrict__ pred_proj)
{
    if (st->done || !st->need_lstm) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int row  = (int)blockIdx.x * 4 + wid;
    if (row >= 640) return;

    __shared__ float hs[640];
    for (int k = tid; k < 640; k += 128) hs[k] = h1_cand[k];
    __syncthreads();

    int qm = st->quant_mode;
    float v = bp[row];
    if (qm == 0)      v += pk_dot_f16_k640(reinterpret_cast<const __half*>(Wp) + (size_t)row * 640, hs, lane);
    else if (qm == 1) v += pk_dot_q8_k640(reinterpret_cast<const int8_t*>(Wp) + (size_t)row * 640, Sp + (size_t)row * 20, hs, lane);
    else              v += pk_dot_bf12_k640(bf, row, hs, lane);
    if (lane == 0) pred_proj[row] = v;
}

// Joint Output [8198, 640]: 513 blocks x 256 threads (8 warps x 2 rows/warp = 16 rows/block!)
extern "C" __global__ void __launch_bounds__(256) pk_tdt_joint_logits(
    const TdtState* __restrict__ st,
    const float* __restrict__ enc_proj,  // [T, 640]
    const float* __restrict__ pred_proj, // [640]
    const void* __restrict__ Wo,
    const __half* __restrict__ So,
    BF12Ptrs bf,
    const float* __restrict__ bo,
    float* __restrict__ logits)          // [8198]
{
    if (st->done) return;
    int tid  = (int)threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    __shared__ float hj[640];
    int t = min(st->t, st->T - 1);
    const float* ep = enc_proj + (size_t)t * 640;
    for (int k = tid; k < 640; k += 256) hj[k] = fmaxf(0.0f, ep[k] + pred_proj[k]);
    __syncthreads();

    int r0 = (int)blockIdx.x * 16 + wid * 2;
    if (r0 >= 8198) return;
    bool has1 = (r0 + 1 < 8198);
    int qm = st->quant_mode;
    float a0 = 0.0f, a1 = 0.0f;

    if (qm == 0) {
        const __half* W = reinterpret_cast<const __half*>(Wo);
        int lane4 = lane << 2;
        #pragma unroll
        for (int base = 0; base < 640; base += 128) {
            int gk = base + lane4;
            float4 xv = *reinterpret_cast<const float4*>(hj + gk);
            a0 += tf_dot4(tf_unpack_half4_u2(tf_ld_cs_u2(W + (size_t)r0 * 640 + gk)), xv);
            if (has1) a1 += tf_dot4(tf_unpack_half4_u2(tf_ld_cs_u2(W + (size_t)(r0 + 1) * 640 + gk)), xv);
        }
        a0 = tf_warp_sum(a0);
        if (has1) a1 = tf_warp_sum(a1);
    } else if (qm == 1) {
        const int8_t* W = reinterpret_cast<const int8_t*>(Wo);
        int lane4 = lane << 2;
        #pragma unroll
        for (int base = 0; base < 640; base += 128) {
            int gk = base + lane4;
            int g = gk >> 5;
            float4 xv = *reinterpret_cast<const float4*>(hj + gk);
            uint32_t w0 = tf_ld_cs_u32(W + (size_t)r0 * 640 + gk);
            a0 = fmaf(__half2float(So[(size_t)r0 * 20 + g]), tf_dot4(tf_q8x4_to_float4(w0), xv), a0);
            if (has1) {
                uint32_t w1 = tf_ld_cs_u32(W + (size_t)(r0 + 1) * 640 + gk);
                a1 = fmaf(__half2float(So[(size_t)(r0 + 1) * 20 + g]), tf_dot4(tf_q8x4_to_float4(w1), xv), a1);
            }
        }
        a0 = tf_warp_sum(a0);
        if (has1) a1 = tf_warp_sum(a1);
    } else {
        a0 = pk_dot_bf12_k640(bf, r0, hj, lane);
        if (has1) a1 = pk_dot_bf12_k640(bf, r0 + 1, hj, lane);
    }

    if (lane == 0) {
        logits[r0] = a0 + bo[r0];
        if (has1) logits[r0 + 1] = a1 + bo[r0 + 1];
    }
}

// Single-Block Argmax + Softmax Entropy Confidence + TDT State Update (1 block x 1024 threads)
extern "C" __global__ void __launch_bounds__(1024) pk_tdt_step_select(
    TdtState* __restrict__ st,
    const float* __restrict__ logits, // [8198]
    float* __restrict__ h0,
    float* __restrict__ c0,
    float* __restrict__ h1,
    float* __restrict__ c1,
    const float* __restrict__ h0_cand,
    const float* __restrict__ c0_cand,
    const float* __restrict__ h1_cand,
    const float* __restrict__ c1_cand,
    int* __restrict__ out_tokens,
    int* __restrict__ out_frames,
    int* __restrict__ out_durs,
    float* __restrict__ out_confs)
{
    if (st->done) return;
    int tid  = (int)threadIdx.x; // 0..1023
    int wid  = tid >> 5;         // 0..31
    int lane = tid & 31;

    constexpr int V = 8193;
    float best_v = PK_NEG_LARGE;
    int best_i = 0;
    for (int i = tid; i < V; i += 1024) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    __shared__ float s_max[32];
    __shared__ int s_idx[32];
    float sg_max = tf_warp_max(best_v);
    int sg_idx = tf_warp_min_i((best_v == sg_max) ? best_i : 0x7FFFFFFF);
    if (lane == 0) { s_max[wid] = sg_max; s_idx[wid] = sg_idx; }
    __syncthreads();

    if (wid == 0) {
        float v = s_max[lane];
        int ix = s_idx[lane];
        float gmax = tf_warp_max(v);
        int gidx = tf_warp_min_i((v == gmax) ? ix : 0x7FFFFFFF);
        if (lane == 0) { s_max[0] = gmax; s_idx[0] = gidx; }
    }
    __syncthreads();

    float max_logit = s_max[0];
    int pred_token = s_idx[0];

    if (pred_token != 8192 && tid < 640) {
        h0[tid] = h0_cand[tid];
        c0[tid] = c0_cand[tid];
        h1[tid] = h1_cand[tid];
        c1[tid] = c1_cand[tid];
    }

    float conf = 1.0f;
    __shared__ float s_z[32], s_ent[32];
    if (pred_token != 8192) {
        // Cache all 8+1 expf values in scalar registers (V=8193, 0B stack): halves global reads & expf calls!
        float e0 = tf_expf(logits[tid + 0 * 1024] - max_logit);
        float e1 = tf_expf(logits[tid + 1 * 1024] - max_logit);
        float e2 = tf_expf(logits[tid + 2 * 1024] - max_logit);
        float e3 = tf_expf(logits[tid + 3 * 1024] - max_logit);
        float e4 = tf_expf(logits[tid + 4 * 1024] - max_logit);
        float e5 = tf_expf(logits[tid + 5 * 1024] - max_logit);
        float e6 = tf_expf(logits[tid + 6 * 1024] - max_logit);
        float e7 = tf_expf(logits[tid + 7 * 1024] - max_logit);
        float e8 = (tid == 0) ? tf_expf(logits[8192] - max_logit) : 0.0f;
        float sum_exp = ((e0 + e1) + (e2 + e3)) + ((e4 + e5) + (e6 + e7)) + e8;
        sum_exp = tf_warp_sum(sum_exp);
        if (lane == 0) s_z[wid] = sum_exp;
        __syncthreads();
        if (wid == 0) {
            float tot = tf_warp_sum(s_z[lane]);
            if (lane == 0) s_z[0] = tot;
        }
        __syncthreads();
        float inv_z = 1.0f / fmaxf(s_z[0], 1e-30f);

        float ent = 0.0f;
        { float p = e0 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e1 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e2 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e3 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e4 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e5 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e6 * inv_z; ent -= p * logf(p + 1e-10f); }
        { float p = e7 * inv_z; ent -= p * logf(p + 1e-10f); }
        if (tid == 0) { float p = e8 * inv_z; ent -= p * logf(p + 1e-10f); }
        ent = tf_warp_sum(ent);
        if (lane == 0) s_ent[wid] = ent;
        __syncthreads();
        if (wid == 0) {
            float tot_ent = tf_warp_sum(s_ent[lane]);
            if (lane == 0) s_ent[0] = tot_ent;
        }
        __syncthreads();
        conf = 1.0f - (s_ent[0] / 9.011035680770874f);
    }

    if (tid == 0) {
        int best_d = 0;
        float best_dv = logits[8193];
        #pragma unroll
        for (int d = 1; d < 5; ++d) {
            if (logits[8193 + d] > best_dv) { best_dv = logits[8193 + d]; best_d = d; }
        }
        // Transformers exposes every step, including blanks, and the actual
        // frame advance. The direct PCM API emits non-blank tokens only.
        if (st->full_alignment && pred_token == 8192 && best_d == 0) best_d = 1;
        if (st->full_alignment || pred_token != 8192) {
            int pos = st->n_emitted;
            if (pos < st->max_out) {
                out_tokens[pos] = pred_token;
                out_frames[pos] = st->t;
                out_durs[pos]   = best_d;
                out_confs[pos]  = conf;
                st->n_emitted = pos + 1;
            }
        }
        if (pred_token != 8192) {
            st->last_token = pred_token;
            st->need_lstm = 1;
        } else {
            st->need_lstm = 0;
        }
        st->t += best_d;
        st->new_symbols += 1;
        if (best_d != 0) {
            st->new_symbols = 0;
        } else if (st->max_symbols > 0 && st->new_symbols >= st->max_symbols) {
            st->t += 1;
            st->new_symbols = 0;
        }
        if (st->t >= st->T || (st->full_alignment &&
            (pred_token == 3 || st->n_emitted >= st->max_out))) st->done = 1;
    }
}

// =========================================================================
// 6. Several clips together
// =========================================================================
// The frames of the clips of a group lie one after another without padding, so a product, a norm or an activation takes them for one long
// clip. Only the kernels here look at neighbouring frames, and they stop at the ends of a clip. In the encoder blockIdx.z is the clip.
#define PK_MAX_CLIPS 32

struct PkClip {
    int from, frames;  // the first of its rows among the features, and how many it has
    int t1, t2, t3;    // its frames after each halving
    int r2, r3;        // the first of its rows in the group after the second and the third halving
};

// The first convolution with its ReLU and the depthwise one behind it. What lies between them, 16 MB for 10 s, stays in registers.
// Grid (ceil(most t2 / 4), 2, clips), block 128: one channel per thread.
extern "C" __global__ void __launch_bounds__(128) pk_clips_sub0(
    const PkClip* __restrict__ clips,
    const float* __restrict__ x,   // [rows, 128]
    const float* __restrict__ w0,  // [256, 9]
    const float* __restrict__ b0,
    const float* __restrict__ w1,  // [256, 9]
    const float* __restrict__ b1,
    __half* __restrict__ y)        // [rows of t2, 32, 256]
{
    constexpr int OUT = 4, MID = 2 * OUT + 1, IN = 2 * MID + 1;
    const PkClip clip = clips[blockIdx.z];
    const int tid = (int)threadIdx.x, at = (int)blockIdx.x * OUT, c = (int)blockIdx.y * 128 + tid;
    if (at >= clip.t2) return;
    __shared__ __align__(16) float in[IN][132]; // feature f at 4 + f, behind a column of zeros
    for (int i = tid; i < IN * 32; i += 128) {
        const int row = i >> 5, q = (i & 31) * 4, t = 4 * at - 3 + row;
        *reinterpret_cast<float4*>(&in[row][4 + q]) = t >= 0 && t < clip.frames
            ? *reinterpret_cast<const float4*>(x + (size_t)(clip.from + t) * 128 + q) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < IN) in[tid][3] = 0.0f;
    float k0[9], k1[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) { k0[i] = w0[c * 9 + i]; k1[i] = w1[c * 9 + i]; }
    const float bias0 = b0[c], bias1 = b1[c];
    __syncthreads();
    float mid[MID][3];
    #pragma unroll
    for (int m = 0; m < MID; ++m) mid[m][2] = 0.0f;
    #pragma unroll 1
    for (int f = 0; f < 32; ++f) {
        #pragma unroll
        for (int m = 0; m < MID; ++m) {
            const int t1 = 2 * at - 1 + m;
            const bool inside = t1 >= 0 && t1 < clip.t1;
            mid[m][0] = mid[m][2];
            #pragma unroll
            for (int j = 1; j < 3; ++j) {
                float v = bias0;
                #pragma unroll
                for (int k = 0; k < 9; ++k) v = fmaf(in[2 * m + k / 3][4 * f + 2 * j + 1 + k % 3], k0[k], v);
                mid[m][j] = inside ? fmaxf(v, 0.0f) : 0.0f;
            }
        }
        #pragma unroll
        for (int o = 0; o < OUT; ++o) {
            if (at + o >= clip.t2) continue;
            float v = bias1;
            #pragma unroll
            for (int k = 0; k < 9; ++k) v = fmaf(mid[2 * o + k / 3][k % 3], k1[k], v);
            y[((size_t)(clip.r2 + at + o) * 32 + f) * 256 + c] = __float2half(v);
        }
    }
}

// Bias and ReLU of a pointwise product [rows of t2, 32, 256], and the depthwise convolution behind them.
// Grid (ceil(most t3 / 4), 4, clips), block (64, 4): four channels of one feature per thread.
extern "C" __global__ void pk_clips_sub1(
    const PkClip* __restrict__ clips, const __half* __restrict__ x, const float* __restrict__ bx,
    const float* __restrict__ w,   // [256, 9]
    const float* __restrict__ b,
    __half* __restrict__ y)        // [rows of t3, 16, 256]
{
    constexpr int OUT = 4;
    const PkClip clip = clips[blockIdx.z];
    const int at = (int)blockIdx.x * OUT, f = (int)(blockIdx.y * 4 + threadIdx.y), c = (int)threadIdx.x * 4;
    if (at >= clip.t3) return;
    const float4 bias0 = *reinterpret_cast<const float4*>(bx + c), bias1 = *reinterpret_cast<const float4*>(b + c);
    float4 k[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) k[i] = make_float4(w[c * 9 + i], w[c * 9 + 9 + i], w[c * 9 + 18 + i], w[c * 9 + 27 + i]);
    const auto seen = [&](int t2, int j) {
        const int f2 = 2 * f - 1 + j;
        if (t2 < 0 || t2 >= clip.t2 || f2 < 0 || f2 >= 32) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v = tf_load_half4_as_float4(x + ((size_t)(clip.r2 + t2) * 32 + f2) * 256 + c);
        return make_float4(fmaxf(v.x + bias0.x, 0.0f), fmaxf(v.y + bias0.y, 0.0f), fmaxf(v.z + bias0.z, 0.0f), fmaxf(v.w + bias0.w, 0.0f));
    };
    float4 mid[3][3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) mid[2][j] = seen(2 * at - 1, j);
    #pragma unroll 1
    for (int t = at; t < min(at + OUT, clip.t3); ++t) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            mid[0][j] = mid[2][j];
            mid[1][j] = seen(2 * t, j);
            mid[2][j] = seen(2 * t + 1, j);
        }
        float4 v = bias1;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const float4 m = mid[i / 3][i % 3];
            v = make_float4(fmaf(m.x, k[i].x, v.x), fmaf(m.y, k[i].y, v.y), fmaf(m.z, k[i].z, v.z), fmaf(m.w, k[i].w, v.w));
        }
        tf_store_float4_as_half4(y + ((size_t)(clip.r3 + t) * 16 + f) * 256 + c, v);
    }
}

// Half of n FP16 values. Block 256.
extern "C" __global__ void pk_halves(const __half* __restrict__ x, __half* __restrict__ y, int n)
{
    for (int i = (int)(blockIdx.x * 256 + threadIdx.x); i < n; i += (int)gridDim.x * 256) y[i] = __float2half(0.5f * __half2float(x[i]));
}

// Bias and ReLU of the last pointwise product [rows, 16, 256], which is turned to [rows, 256, 16]. Grid rows, block 256.
extern "C" __global__ void pk_clips_sub2(const __half* __restrict__ x, const float* __restrict__ b, __half* __restrict__ y)
{
    const int c = (int)threadIdx.x;
    const float bias = b[c];
    x += (size_t)blockIdx.x * 4096 + c;
    __half2* to = reinterpret_cast<__half2*>(y + (size_t)blockIdx.x * 4096 + c * 16);
    #pragma unroll
    for (int f = 0; f < 8; ++f)
        to[f] = __floats2half2_rn(fmaxf(__half2float(x[2 * f * 256]) + bias, 0.0f), fmaxf(__half2float(x[(2 * f + 1) * 256]) + bias, 0.0f));
}

// c(d) = (bias_v - bias_u) P(d) for the positions of a layer, which pk_clips_attn adds to its scores. Grid (ceil(positions / 4), 8), block 128.
extern "C" __global__ void pk_pos_bias(
    const __half* __restrict__ P,  // [8, positions, 128]
    const float* __restrict__ bias_u, const float* __restrict__ bias_v,
    float* __restrict__ out,       // [8, positions + 1]
    int positions)
{
    const int lane = (int)threadIdx.x & 31, at = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5), k = (int)blockIdx.y * 128 + lane * 4;
    if (at >= positions) return;
    const float4 p = tf_load_half4_as_float4(P + ((size_t)blockIdx.y * positions + at) * 128 + lane * 4);
    const float4 u = *reinterpret_cast<const float4*>(bias_u + k), v = *reinterpret_cast<const float4*>(bias_v + k);
    const float sum = tf_warp_sum(tf_dot4(p, make_float4(v.x - u.x, v.y - u.y, v.z - u.z, v.w - u.w)));
    if (lane == 0) out[(size_t)blockIdx.y * (positions + 1) + at] = sum;
}

#if TF_HAS_MMA_SM75
// s += a b for tiles of 16 x 16 and 16 x 8. Turing has no instruction for k = 16, only for its two halves, of which the second waits for
// the first. So half 0 of several products comes before half 1 of the first one. Elsewhere half 0 is all.
template <int HALF>
__device__ __forceinline__ void pk_mma(float* s, const unsigned* a, const unsigned* b) {
#if TF_HAS_MMA_SM80
    if constexpr (HALF == 0) tf_mma_m16n8k16_f16_f32(s[0], s[1], s[2], s[3], a[0], a[1], a[2], a[3], b[0], b[1], s[0], s[1], s[2], s[3]);
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]) : "r"(a[2 * HALF]), "r"(a[2 * HALF + 1]), "r"(b[HALF]));
#endif
}
#endif

// Attention with relative positions inside each clip. With u = q + bias_u the score of rows i and j is u(i) (K(j) + P(j - i)) + c(j - i).
// Grid (ceil(most t3 / 64), 8, clips), block 128: 64 rows i of a head, 16 for each warp, and 32 rows j per turn. 32 KB of shared
// memory, so that two blocks fit on a core that has 64 KB: a tile for K and then V, and a ring of 96 rows of P. A turn needs 32 new
// rows of P, and 32 others are used up, whose place the scores take on their way from one lane to another.
extern "C" __global__ void __launch_bounds__(128, 2) pk_clips_attn(
    const PkClip* __restrict__ clips, const __half* __restrict__ QKV, const __half* __restrict__ P_head,
    const float* __restrict__ bias_u, const float* __restrict__ bias_v,
    const float* __restrict__ c,  // [8, positions + 1]
    __half* __restrict__ Out, int positions, float scale)
{
    const PkClip clip = clips[blockIdx.z];
    const int T = clip.t3, i0 = (int)blockIdx.x * 64, h = (int)blockIdx.y;
    if (i0 >= T) return;
#if TF_HAS_MMA_SM75
    __shared__ uint4 tile[32 * 16], ring[96 * 16];
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const __half* q = QKV + (size_t)clip.r3 * 3072 + h * 128;
    // The rows of P for j - i = -(i0 + 63) and up. Row (positions - 1) / 2 belongs to j = i.
    const int lowest = (positions - 1) / 2 - (i0 + 63);
    const __half* p = P_head + ((size_t)h * positions + lowest) * 128;
    c += (size_t)h * (positions + 1) + lowest;

    // u goes through the ring to registers, where it stays.
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r = (tid + it * 128) >> 4, c8 = tid & 15;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (i0 + r < T) {
            const uint4 x = *reinterpret_cast<const uint4*>(q + (size_t)(i0 + r) * 3072 + c8 * 8);
            const float4 a = tf_half4_u2_to_float4(make_uint2(x.x, x.y)), b = tf_half4_u2_to_float4(make_uint2(x.z, x.w));
            const float4 ba = *reinterpret_cast<const float4*>(bias_u + h * 128 + c8 * 8), bb = *reinterpret_cast<const float4*>(bias_u + h * 128 + c8 * 8 + 4);
            v = make_uint4(tf_pack_f32x2_to_f16x2(a.x + ba.x, a.y + ba.y), tf_pack_f32x2_to_f16x2(a.z + ba.z, a.w + ba.w),
                           tf_pack_f32x2_to_f16x2(b.x + bb.x, b.y + bb.y), tf_pack_f32x2_to_f16x2(b.z + bb.z, b.w + bb.w));
        }
        ring[swz128(r, c8)] = v;
    }
    __syncthreads();
    unsigned u[8][4];
    #pragma unroll
    for (int k = 0; k < 8; ++k) tf_ldmatrix_x4(u[k][0], u[k][1], u[k][2], u[k][3], &ring[swz128(wid * 16 + (lane & 15), k * 2 + (lane >> 4))]);
    __syncthreads();

    // Loads go to registers a stage before their place in shared memory is free.
    uint4 k_next[4], v_next[4], p_next[4];
    const auto ask = [&](uint4* to, const __half* from, int first, int stride, int rows) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = first + ((tid + it * 128) >> 4);
            to[it] = r < rows ? *reinterpret_cast<const uint4*>(from + (size_t)r * stride + (tid & 15) * 8) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    const auto put = [&](uint4* to, const uint4* v) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) to[swz128((tid + it * 128) >> 4, tid & 15)] = v[it];
    };
    const __half *K = q + 1024, *V = q + 2048;
    #pragma unroll
    for (int band = 0; band < 2; ++band) {
        ask(p_next, p, band * 32, 128, 96);
        put(ring + band * 512, p_next);
    }
    ask(k_next, K, 0, 3072, T);
    ask(p_next, p, 64, 128, 96);

    const int row0 = lane >> 2, row1 = row0 + 8, pair = (lane & 3) * 2, first = (3 - wid) * 16;
    const int k_r = (lane & 7) + (lane >> 4) * 8, k_c8 = (lane >> 3) & 1;
    // Where value j of a row lies: neighbouring rows start seven banks apart, which leaves at most two lanes for one bank.
    const auto at = [](int row, int j) { return row * 32 + ((j + 7 * row) & 31); };
    float O[16][4] = {};
    float m0 = PK_NEG_LARGE, m1 = PK_NEG_LARGE, l0 = 0.0f, l1 = 0.0f;
    for (int j0 = 0, turn = 0; j0 < T; j0 += 32, turn = turn == 2 ? 0 : turn + 1) {
        put(tile, k_next);
        put(ring + (turn == 0 ? 2 : turn - 1) * 512, p_next);
        ask(v_next, V, j0, 3072, T);
        __syncthreads();
        float a[4][4] = {}, b[6][4] = {};
        int band[3];
        #pragma unroll
        for (int n = 0; n < 3; ++n) {
            const int row = first + n * 16, r = (row >> 5) + turn;
            band[n] = ((r >= 3 ? r - 3 : r) * 32 + (row & 31)) * 16;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int from = swz128(k_r, k * 2 + k_c8);
            unsigned x[10][2];
            #pragma unroll
            for (int n = 0; n < 10; n += 2)
                tf_ldmatrix_x4(x[n][0], x[n][1], x[n + 1][0], x[n + 1][1], n < 4 ? &tile[n * 128 + from] : &ring[band[n / 2 - 2] + from]);
            #pragma unroll
            for (int n = 0; n < 10; ++n) pk_mma<0>(n < 4 ? a[n] : b[n - 4], u[k], x[n]);
            #pragma unroll
            for (int n = 0; n < 10; ++n) pk_mma<1>(n < 4 ? a[n] : b[n - 4], u[k], x[n]);
        }
        __syncthreads();
        put(tile, v_next);
        if (j0 + 32 < T) {
            ask(k_next, K, j0 + 32, 3072, T);
            ask(p_next, p, j0 + 96, 128, j0 + 128);
        }
        // Row r of b starts 15 - r values before the first j of this turn.
        float* s = reinterpret_cast<float*>(ring + turn * 512) + wid * 512;
        #pragma unroll
        for (int n = 0; n < 6; ++n) {
            const float2 bias = *reinterpret_cast<const float2*>(c + j0 + first + n * 8 + pair);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e < 2 ? row0 : row1, j = n * 8 + pair + (e & 1) - (15 - row);
                if ((unsigned)j < 32u) s[at(row, j)] = b[n][e] + ((e & 1) ? bias.y : bias.x);
            }
        }
        __syncwarp();
        float t0 = PK_NEG_LARGE, t1 = PK_NEG_LARGE;
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = e < 2 ? row0 : row1, j = n * 8 + pair + (e & 1);
                a[n][e] = j0 + j < T ? (a[n][e] + s[at(row, j)]) * scale : PK_NEG_LARGE;
                (e < 2 ? t0 : t1) = fmaxf(e < 2 ? t0 : t1, a[n][e]);
            }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, off));
            t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, off));
        }
        t0 = fmaxf(t0, m0), t1 = fmaxf(t1, m1);
        const float keep0 = j0 ? tf_expf(m0 - t0) : 0.0f, keep1 = j0 ? tf_expf(m1 - t1) : 0.0f;
        m0 = t0, m1 = t1;
        t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                a[n][e] = j0 + n * 8 + pair + (e & 1) < T ? tf_expf(a[n][e] - (e < 2 ? m0 : m1)) : 0.0f;
                (e < 2 ? t0 : t1) += a[n][e];
            }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        l0 = fmaf(l0, keep0, t0), l1 = fmaf(l1, keep1, t1);
        #pragma unroll
        for (int d = 0; d < 16; ++d) O[d][0] *= keep0, O[d][1] *= keep0, O[d][2] *= keep1, O[d][3] *= keep1;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const unsigned w[4] = {tf_pack_f32x2_to_f16x2(a[2 * k][0], a[2 * k][1]), tf_pack_f32x2_to_f16x2(a[2 * k][2], a[2 * k][3]),
                                   tf_pack_f32x2_to_f16x2(a[2 * k + 1][0], a[2 * k + 1][1]), tf_pack_f32x2_to_f16x2(a[2 * k + 1][2], a[2 * k + 1][3])};
            #pragma unroll
            for (int d = 0; d < 16; d += 8) {
                unsigned x[8][2];
                #pragma unroll
                for (int e = 0; e < 8; e += 2)
                    tf_ldmatrix_x4_trans(x[e][0], x[e][1], x[e + 1][0], x[e + 1][1], &tile[swz128(k * 16 + (lane & 15), d + e + (lane >> 4))]);
                #pragma unroll
                for (int e = 0; e < 8; ++e) pk_mma<0>(O[d + e], w, x[e]);
                #pragma unroll
                for (int e = 0; e < 8; ++e) pk_mma<1>(O[d + e], w, x[e]);
            }
        }
        __syncthreads();
    }
    l0 = 1.0f / l0, l1 = 1.0f / l1;
    const int r0 = i0 + wid * 16 + row0, r1 = r0 + 8;
    Out += (size_t)clip.r3 * 1024 + h * 128 + pair;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        if (r0 < T) *reinterpret_cast<__half2*>(Out + (size_t)r0 * 1024 + d * 8) = __floats2half2_rn(O[d][0] * l0, O[d][1] * l0);
        if (r1 < T) *reinterpret_cast<__half2*>(Out + (size_t)r1 * 1024 + d * 8) = __floats2half2_rn(O[d][2] * l1, O[d][3] * l1);
    }
#else
    pk_relpos_flash_attn(QKV + (size_t)clip.r3 * 3072, P_head, bias_u, bias_v, Out + (size_t)clip.r3 * 1024, T, 128, (positions + 1) / 2 - T, positions, scale);
#endif
}

// GLU, depthwise convolution over nine frames and SiLU. Grid (ceil(most t3 / 16), 16, clips), block 128: 16 frames of 64 channels.
extern "C" __global__ void __launch_bounds__(128) pk_clips_conv(
    const PkClip* __restrict__ clips,
    const __half* __restrict__ x,  // [rows, 2048]
    const float* __restrict__ w,   // [1024, 9]
    const float* __restrict__ b,
    __half* __restrict__ y)        // [rows, 1024]
{
    constexpr int ROWS = 16, COLS = 64;
    const PkClip clip = clips[blockIdx.z];
    const int tid = (int)threadIdx.x, at = (int)blockIdx.x * ROWS, first = (int)blockIdx.y * COLS, col = tid & 63, c = first + col;
    if (at >= clip.t3) return;
    __shared__ __align__(16) float s[ROWS + 8][COLS];
    x += (size_t)clip.r3 * 2048 + first;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int q = tid + 128 * i, row = q >> 4, k = (q & 15) * 4, t = at - 4 + row;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t >= 0 && t < clip.t3) {
            const float4 a = tf_load_half4_as_float4(x + (size_t)t * 2048 + k), g = tf_load_half4_as_float4(x + (size_t)t * 2048 + 1024 + k);
            v = make_float4(a.x * tf_sigmoidf(g.x), a.y * tf_sigmoidf(g.y), a.z * tf_sigmoidf(g.z), a.w * tf_sigmoidf(g.w));
        }
        *reinterpret_cast<float4*>(&s[row][k]) = v;
    }
    float k9[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) k9[i] = w[c * 9 + i];
    const float bias = b[c];
    __syncthreads();
    y += (size_t)clip.r3 * 1024 + c;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = (tid >> 6) * 8 + i;
        float v = bias;
        #pragma unroll
        for (int j = 0; j < 9; ++j) v = fmaf(s[row + j][col], k9[j], v);
        if (at + row < clip.t3) y[(size_t)(at + row) * 1024] = __float2half(tf_siluf(v));
    }
}

// Greedy TDT decoding. All clips take their steps together, and each step gives one output, blank or not, per clip. The clips that still
// run fill the first `count` places, so a clip that has ended costs nothing more.
struct PkClips {
    int count, fresh;          // the clips that run, and those of them that have a new token for the prediction network
    int step, capacity;        // the outputs of each running clip so far, and the most
    int row[PK_MAX_CLIPS];     // the clips that run
    int renew[PK_MAX_CLIPS];   // the clips with a new token
    int at[PK_MAX_CLIPS];      // of each clip: its next row of the encoder's output,
    int end[PK_MAX_CLIPS];     // the one behind its last,
    int token[PK_MAX_CLIPS];   // its last token that was no blank, or -1,
    int side[PK_MAX_CLIPS];    // the half of h that holds its state,
    int length[PK_MAX_CLIPS];  // and the number of its outputs
};

// Adds up N values over the lanes of a warp. For N <= 32 lane l returns the sum of value l * N / 32, and for more values also leaves
// those of the next ones in v.
template <int N, int OFF>
struct PkSums {
    __device__ __forceinline__ static float of(float* v) {
        const bool upper = threadIdx.x & OFF;
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float keep = upper ? v[N / 2 + i] : v[i], give = upper ? v[i] : v[N / 2 + i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, OFF);
        }
        return PkSums<N / 2, OFF / 2>::of(v);
    }
};
template <int OFF>
struct PkSums<1, OFF> {
    __device__ __forceinline__ static float of(float* v) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], OFF);
        return PkSums<1, OFF / 2>::of(v);
    }
};
template <int N>
struct PkSums<N, 0> {
    __device__ __forceinline__ static float of(float* v) { return v[0]; }
};
template <>
struct PkSums<1, 0> {
    __device__ __forceinline__ static float of(float* v) { return v[0]; }
};

// The clips of the G places of a block, and for each the half of h with its old state and its last token.
template <int G>
struct PkPlaces {
    int *clip, *side, *token;
    __device__ __forceinline__ bool load(const PkClips* st) {
        __shared__ int s[3][G];
        const int tid = (int)threadIdx.x, first = (int)blockIdx.x * G, fresh = st->fresh;
        clip = s[0], side = s[1], token = s[2];
        if (first >= fresh) return false;
        if (tid < G) {
            const int mine = first + tid < fresh ? st->renew[first + tid] : -1;
            clip[tid] = mine;
            side[tid] = mine < 0 ? 0 : st->side[mine];
            token[tid] = mine < 0 ? -1 : st->token[mine];
        }
        __syncthreads();
        return true;
    }
    __device__ __forceinline__ size_t old_state(int g) const { return ((size_t)side[g] * PK_MAX_CLIPS + clip[g]) * 640; }
    __device__ __forceinline__ size_t new_state(int g) const { return ((size_t)(1 - side[g]) * PK_MAX_CLIPS + clip[g]) * 640; }
};

// The products of a warp's two rows of weights [2, K] with the inputs of G places. Lane l returns sum l * G / 16, and sum 2 g + n belongs
// to place g and row n. input(g, k) gives four values of place g from column k on.
template <int G, class Input>
__device__ __forceinline__ float pk_clips_rows(const __half* __restrict__ w, int K, Input input)
{
    constexpr int QUADS = (G + 1) / 2;  // a block has threads for the inputs of two places at once
    __shared__ __align__(16) float xs[G * 256];
    const int tid = (int)threadIdx.x, lane = tid & 31;
    uint4 w_next[2];
    float4 x_next[QUADS];
    const auto ask = [&](int base) {
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            w_next[n] = base + lane * 8 < K ? *reinterpret_cast<const uint4*>(w + (size_t)n * K + base + lane * 8) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < QUADS; ++i) {
            const int q = tid + 128 * i, k = base + (q & 63) * 4;
            x_next[i] = q < G * 64 && k < K ? input(q >> 6, k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    float v[2 * G] = {};
    ask(0);
    for (int base = 0; base < K; base += 256) {
        const uint4 w0 = w_next[0], w1 = w_next[1];
        #pragma unroll
        for (int i = 0; i < QUADS; ++i)
            if (tid + 128 * i < G * 64) reinterpret_cast<float4*>(xs)[tid + 128 * i] = x_next[i];
        __syncthreads();
        if (base + 256 < K) ask(base + 256);
        const float4 a0 = tf_unpack_half4_u2(make_uint2(w0.x, w0.y)), a1 = tf_unpack_half4_u2(make_uint2(w0.z, w0.w));
        const float4 b0 = tf_unpack_half4_u2(make_uint2(w1.x, w1.y)), b1 = tf_unpack_half4_u2(make_uint2(w1.z, w1.w));
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4* x = reinterpret_cast<const float4*>(xs + g * 256 + lane * 8);
            const float4 x0 = x[0], x1 = x[1];
            v[2 * g] += tf_dot4(a0, x0) + tf_dot4(a1, x1);
            v[2 * g + 1] += tf_dot4(b0, x0) + tf_dot4(b1, x1);
        }
        __syncthreads();
    }
    return PkSums<2 * G, 16>::of(v);
}

// One LSTM layer of the prediction network. `below` is null in the first layer, which reads the token's embedding.
// Grid (ceil(places / G), 320), block 128: a warp per gate, for two units.
template <int G>
__device__ __forceinline__ void pk_clips_lstm(
    const PkClips* __restrict__ st, const __half* __restrict__ embed, const float* __restrict__ below,
    float* h,                    // [2, PK_MAX_CLIPS, 640]
    float* __restrict__ c,       // [PK_MAX_CLIPS, 640]
    const __half* __restrict__ W, const float* __restrict__ bias)
{
    constexpr int EACH = 16 / G;
    __shared__ float gates[4][2 * G];
    const int tid = (int)threadIdx.x, lane = tid & 31, unit = (int)blockIdx.y * 2, row = (tid >> 5) * 640 + unit;
    PkPlaces<G> places;
    if (!places.load(st)) return;
    const float sum = pk_clips_rows<G>(W + (size_t)row * 1280, 1280, [&](int g, int k) {
        if (places.clip[g] < 0) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (k >= 640) return *reinterpret_cast<const float4*>(h + places.old_state(g) + k - 640);
        if (below) return *reinterpret_cast<const float4*>(below + places.new_state(g) + k);
        return places.token[g] < 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : tf_load_half4_as_float4(embed + (size_t)places.token[g] * 640 + k);
    });
    if (lane % EACH == 0) gates[tid >> 5][lane / EACH] = sum + bias[row + (lane / EACH & 1)];
    __syncthreads();
    const int g = tid >> 1, u = unit + (tid & 1);
    if (g >= G || places.clip[g] < 0) return;
    float* cell = c + (size_t)places.clip[g] * 640 + u;
    const float value = fmaf(tf_sigmoidf(gates[1][tid]), *cell, tf_sigmoidf(gates[0][tid]) * tf_tanhf(gates[2][tid]));
    *cell = value;
    h[places.new_state(g) + u] = tf_sigmoidf(gates[3][tid]) * tf_tanhf(value);
}

// The prediction network's part of the joint network. Grid (ceil(places / G), 80), block 128.
template <int G>
__device__ __forceinline__ void pk_clips_pred(
    const PkClips* __restrict__ st, const float* __restrict__ h, const __half* __restrict__ W, const float* __restrict__ bias, float* __restrict__ pred)
{
    constexpr int EACH = 16 / G;
    const int tid = (int)threadIdx.x, lane = tid & 31, i = lane / EACH, row = (int)blockIdx.y * 8 + (tid >> 5) * 2;
    PkPlaces<G> places;
    if (!places.load(st)) return;
    const float sum = pk_clips_rows<G>(W + (size_t)row * 640, 640, [&](int g, int k) {
        return places.clip[g] < 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4*>(h + places.new_state(g) + k);
    });
    const int clip = places.clip[i >> 1];
    if (lane % EACH == 0 && clip >= 0) pred[(size_t)clip * 640 + row + (i & 1)] = sum + bias[row + (i & 1)];
}

struct PkPick {
    float value;
    int index;
};

// Of equal values the first one counts, as in torch.argmax.
__device__ __forceinline__ PkPick pk_better(PkPick a, PkPick b) {
    return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

// The same order as one number.
__device__ __forceinline__ unsigned long long pk_rank(PkPick p) {
    const unsigned bits = __float_as_uint(p.value + 0.0f);
    return (unsigned long long)(bits >> 31 ? ~bits : bits | 0x80000000u) << 32 | ~(unsigned)p.index;
}

constexpr int PK_TOKENS = 8193, PK_JOINT_ROWS = PK_TOKENS + 5;  // the scores of the joint network: tokens, then durations

// The step of every clip, by the last block of the joint network to come here. best: [2, PK_MAX_CLIPS], tokens, then durations.
__device__ __forceinline__ void pk_clips_step(
    PkClips* __restrict__ st, unsigned long long* best, unsigned* arrivals, int* __restrict__ tokens, int* __restrict__ durations)
{
    constexpr int BLANK = 8192, END = 3;
    __shared__ unsigned arrival;
    __shared__ int clip[PK_MAX_CLIPS], goes[PK_MAX_CLIPS], renews[PK_MAX_CLIPS];
    const int tid = (int)threadIdx.x;
    const unsigned last = gridDim.x * gridDim.y - 1;
    __threadfence();
    __syncthreads();
    if (tid == 0) arrival = atomicInc(arrivals, last);
    __syncthreads();
    if (arrival != last) return;
    __threadfence();

    const int count = st->count, step = st->step, fresh = st->fresh, capacity = st->capacity;
    if (tid < fresh) st->side[st->renew[tid]] ^= 1; // a new state is the old one of the next step
    if (tid < count) {
        const int c = st->row[tid];
        const int token = (int)~(unsigned)atomicExch(best + tid, 0ull);
        int duration = (int)~(unsigned)atomicExch(best + PK_MAX_CLIPS + tid, 0ull) - PK_TOKENS;
        if (token == BLANK && duration == 0) duration = 1; // as in Transformers, which also returns every step
        const int next = st->at[c] + duration;
        tokens[(size_t)step * PK_MAX_CLIPS + c] = token;
        durations[(size_t)step * PK_MAX_CLIPS + c] = duration;
        st->at[c] = next;
        st->length[c] = step + 1;
        if (token != BLANK) st->token[c] = token;
        const bool on = next < st->end[c] && token != END && step + 1 < capacity;
        clip[tid] = c;
        goes[tid] = on;
        renews[tid] = on && token != BLANK;
    }
    __syncthreads();
    if (tid < count) {
        int left = 0, again = 0;
        for (int i = 0; i < tid; ++i) { left += goes[i]; again += renews[i]; }
        if (goes[tid]) st->row[left] = clip[tid];
        if (renews[tid]) st->renew[again] = clip[tid];
        if (tid == count - 1) {
            st->count = left + goes[tid];
            st->fresh = again + renews[tid];
            st->step = step + 1;
        }
    }
}

// The joint network and the choice of a token and a duration: ROWS rows for G places. Grid (ceil(places / G), ceil(8198 / ROWS)), block 128.
template <int G, int ROWS>
__device__ __forceinline__ void pk_clips_joint(
    PkClips* __restrict__ st,
    const float* __restrict__ enc,      // [rows of the encoder's output, 640]
    const float* __restrict__ pred,     // [PK_MAX_CLIPS, 640]
    const __half* __restrict__ W, const float* __restrict__ bias,
    unsigned long long* best, unsigned* arrivals,
    int* __restrict__ tokens,           // [steps, PK_MAX_CLIPS]
    int* __restrict__ durations)
{
    constexpr int K = 640, N = PK_JOINT_ROWS;
    __shared__ __align__(16) float xs[G * K];
    __shared__ PkPick of_warp[2][4][G];
    __shared__ int clip[G], at[G];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, first = (int)blockIdx.x * G, count = st->count;
    const int start = (int)blockIdx.y * ROWS + warp * 4;
    if (!count) return;
    if (first < count) {
        if (tid < G) {
            const int c = first + tid < count ? st->row[first + tid] : -1;
            clip[tid] = c;
            at[tid] = c < 0 ? 0 : st->at[c];
        }
        __syncthreads();
        for (int q = tid; q < G * K / 4; q += 128) {
            const int g = q / (K / 4), k = q % (K / 4) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (clip[g] >= 0) {
                const float4 e = *reinterpret_cast<const float4*>(enc + (size_t)at[g] * K + k);
                const float4 p = *reinterpret_cast<const float4*>(pred + (size_t)clip[g] * K + k);
                v = make_float4(fmaxf(e.x + p.x, 0.0f), fmaxf(e.y + p.y, 0.0f), fmaxf(e.z + p.z, 0.0f), fmaxf(e.w + p.w, 0.0f));
            }
            reinterpret_cast<float4*>(xs)[q] = v;
        }
        __syncthreads();
        PkPick pick[2] = {{PK_NEG_LARGE, 0}, {PK_NEG_LARGE, 0}};
        #pragma unroll 1
        for (int r = start; r < start + ROWS && r < N; r += 16) {
            uint4 w[3][4];
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    w[i][n] = r + n < N && lane * 8 + 256 * i < K ? *reinterpret_cast<const uint4*>(W + (size_t)(r + n) * K + lane * 8 + 256 * i)
                                                                 : make_uint4(0u, 0u, 0u, 0u);
            float v[4 * G] = {};
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                if (lane * 8 + 256 * i >= K) continue;
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float4* x = reinterpret_cast<const float4*>(xs + g * K + lane * 8 + 256 * i);
                    const float4 x0 = x[0], x1 = x[1];
                    #pragma unroll
                    for (int n = 0; n < 4; ++n)
                        v[4 * g + n] += tf_dot4(tf_unpack_half4_u2(make_uint2(w[i][n].x, w[i][n].y)), x0) +
                                        tf_dot4(tf_unpack_half4_u2(make_uint2(w[i][n].z, w[i][n].w)), x1);
                }
            }
            // Lane l holds sum l G / 8, which belongs to place l G / 32 and row l G / 8 % 4.
            const float sum = PkSums<4 * G, 16>::of(v);
            const int row = r + lane * G / 8 % 4, h = row >= PK_TOKENS;
            if (row < N) pick[h] = pk_better(pick[h], {sum + bias[row], row});
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int off = 16 / G; off > 0; off >>= 1)
                pick[h] = pk_better(pick[h], {__shfl_xor_sync(0xffffffffu, pick[h].value, off), __shfl_xor_sync(0xffffffffu, pick[h].index, off)});
            if (lane % (32 / G) == 0) of_warp[h][warp][lane * G / 32] = pick[h];
        }
        __syncthreads();
        if (tid < G && first + tid < count) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const PkPick p = pk_better(pk_better(of_warp[h][0][tid], of_warp[h][1][tid]), pk_better(of_warp[h][2][tid], of_warp[h][3][tid]));
                if (p.value > PK_NEG_LARGE) atomicMax(best + h * PK_MAX_CLIPS + first + tid, pk_rank(p));
            }
        }
    }
    pk_clips_step(st, best, arrivals, tokens, durations);
}

#define PK_CLIPS_KERNELS(G, ROWS)                                                                                                         \
extern "C" __global__ void __launch_bounds__(128) pk_clips_lstm_##G(const PkClips* __restrict__ st, const __half* __restrict__ embed,     \
    const float* __restrict__ below, float* h, float* __restrict__ c, const __half* __restrict__ W, const float* __restrict__ bias)       \
{                                                                                                                                         \
    pk_clips_lstm<G>(st, embed, below, h, c, W, bias);                                                                                    \
}                                                                                                                                         \
extern "C" __global__ void __launch_bounds__(128) pk_clips_pred_##G(const PkClips* __restrict__ st, const float* __restrict__ h,          \
    const __half* __restrict__ W, const float* __restrict__ bias, float* __restrict__ pred)                                               \
{                                                                                                                                         \
    pk_clips_pred<G>(st, h, W, bias, pred);                                                                                               \
}                                                                                                                                         \
extern "C" __global__ void __launch_bounds__(128) pk_clips_joint_##G(PkClips* __restrict__ st, const float* __restrict__ enc,             \
    const float* __restrict__ pred, const __half* __restrict__ W, const float* __restrict__ bias, unsigned long long* best,               \
    unsigned* arrivals, int* __restrict__ tokens, int* __restrict__ durations)                                                            \
{                                                                                                                                         \
    pk_clips_joint<G, ROWS>(st, enc, pred, W, bias, best, arrivals, tokens, durations);                                                   \
}
PK_CLIPS_KERNELS(1, 16)
PK_CLIPS_KERNELS(2, 16)
PK_CLIPS_KERNELS(4, 32)
#undef PK_CLIPS_KERNELS

// The same three kernels for sixteen places on the tensor cores: FP16 inputs and weights, FP32 sums. The weights of a step are more than
// most caches hold, and a block of these reads them once for all its places, from tiles that lie in memory as a warp takes them.

// Weights [n, K] in tiles of 16 rows x 16 columns: lane l finds its registers of matrix_b at [row / 16][k / 16][l]. The rows behind the
// last are zero. Grid ceil(n / 16), block 256.
extern "C" __global__ void pk_clips_pack(const __half* __restrict__ w, int n, int K, uint4* __restrict__ out)
{
    const int tid = (int)threadIdx.x, lane = tid & 31, g = lane >> 2, k0 = (lane & 3) * 2, row = (int)blockIdx.x * 16;
    for (int c = tid >> 5; c < K / 16; c += 8) {
        __half v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = row + g + (j & 4) * 2, k = c * 16 + k0 + (j & 1) + (j & 2) * 4;
            v[j] = r < n ? w[(size_t)r * K + k] : __float2half(0.0f);
        }
        out[((size_t)(row / 16) * (K / 16) + c) * 32 + lane] = *reinterpret_cast<const uint4*>(v);
    }
}

// Sixteen rows of packed weights per warp, K of their columns, times the inputs of 16 places. The weights are asked for before the inputs
// are known, and 2 COUNT tiles are on their way at once.
template <int K, int COUNT>
struct PkTiles {
    static_assert(K % (32 * COUNT) == 0, "an even number of rounds");
    const uint4* w;
    tfwmma::fragment<tfwmma::matrix_b, 16, 16, 16, __half, tfwmma::col_major> b[2][COUNT];
    tfwmma::fragment<tfwmma::accumulator, 16, 16, 16, float> c;

    __device__ __forceinline__ explicit PkTiles(const __half* tiles) : w(reinterpret_cast<const uint4*>(tiles) + (threadIdx.x & 31)) {
        ask(0, 0);
        ask(1, COUNT);
    }
    __device__ __forceinline__ void ask(int half, int tile) {
        #pragma unroll
        for (int i = 0; i < COUNT; ++i) {
            const uint4 v = w[(tile + i) * 32];
            const unsigned u[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 h = *reinterpret_cast<const __half2*>(&u[j]);
                b[half][i].x[2 * j] = __low2half(h);
                b[half][i].x[2 * j + 1] = __high2half(h);
            }
        }
    }
    __device__ __forceinline__ void add(int half, const __half* xs, int width) {
        #pragma unroll
        for (int i = 0; i < COUNT; ++i) {
            tfwmma::fragment<tfwmma::matrix_a, 16, 16, 16, __half, tfwmma::row_major> a;
            tfwmma::load_matrix_sync(a, xs + 16 * i, width);
            tfwmma::mma_sync(c, a, b[half][i], c);
        }
    }
    // xs: 16 rows of the shared memory of the block, `mine` the first column of this warp. The sums [warps, 16 places, 16 rows] take their place.
    __device__ __forceinline__ float* sums(__half* xs, int width, int mine) {
        float* out = reinterpret_cast<float*>(xs);
        tfwmma::fill_fragment(c, 0.0f);
        __syncthreads();
        #pragma unroll 1
        for (int k = 0; k < K; k += 32 * COUNT) {
            const bool more = k + 32 * COUNT < K;
            add(0, xs + mine + k, width);
            if (more) ask(0, k / 16 + 2 * COUNT);
            add(1, xs + mine + k + 16 * COUNT, width);
            if (more) ask(1, k / 16 + 3 * COUNT);
        }
        __syncthreads();
        tfwmma::store_matrix_sync(out + ((int)threadIdx.x >> 5) * 256, c, 16, tfwmma::mem_row_major);
        __syncthreads();
        return out;
    }
};

// Ten times four inputs of a thread from input(k): thread 16 g + i takes the columns 4 i + 64 n of place g.
template <class Input>
__device__ __forceinline__ void pk_clips_inputs(__half* xs, Input input)
{
    const int k = ((int)threadIdx.x & 15) * 4;
    float4 v[10];
    #pragma unroll
    for (int n = 0; n < 10; ++n) v[n] = input(k + 64 * n);
    #pragma unroll
    for (int n = 0; n < 10; ++n) tf_store_float4_as_half4(xs + k + 64 * n, v[n]);
}

// Grid (ceil(places / 16), 40), block 256: a warp per gate and half of the inputs, for 16 units.
extern "C" __global__ void __launch_bounds__(256) pk_clips_lstm_mma(
    const PkClips* __restrict__ st, const __half* __restrict__ embed, const float* __restrict__ below, float* h, float* __restrict__ c,
    const __half* __restrict__ W, const float* __restrict__ bias)
{
    constexpr int G = 16, K = 1280, UNITS = 16;
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __shared__ __align__(16) __half xs[G][K + 8];  // the eight keep the rows of a tile in different banks
    const int tid = (int)threadIdx.x, gate = tid >> 5 & 3, part = tid >> 7, unit = (int)blockIdx.y * UNITS, g = tid >> 4, u = unit + (tid & 15);
    if ((int)blockIdx.x * G >= st->fresh) return;
    PkTiles<640, 5> tiles(W + (size_t)(gate * 640 + unit) * K + part * 640 * 16);
    PkPlaces<G> places;
    places.load(st);
    const int clip = places.clip[g], token = places.token[g];
    const float* old = h + (clip < 0 ? 0 : places.old_state(g));
    if (below) {
        const float* from = below + (clip < 0 ? 0 : places.new_state(g));
        pk_clips_inputs(xs[g], [&](int k) { return clip < 0 ? zero : *reinterpret_cast<const float4*>(from + k); });
    } else {
        const __half* from = embed + (size_t)max(token, 0) * 640;
        pk_clips_inputs(xs[g], [&](int k) { return token < 0 ? zero : tf_load_half4_as_float4(from + k); });
    }
    pk_clips_inputs(xs[g] + 640, [&](int k) { return clip < 0 ? zero : *reinterpret_cast<const float4*>(old + k); });
    const float* sums = tiles.sums(xs[0], K + 8, part * 640) + tid;
    if (clip < 0) return;
    float v[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) v[n] = sums[n * 256] + sums[(4 + n) * 256] + bias[n * 640 + u];
    float* cell = c + (size_t)clip * 640 + u;
    const float value = fmaf(tf_sigmoidf(v[1]), *cell, tf_sigmoidf(v[0]) * tf_tanhf(v[2]));
    *cell = value;
    h[places.new_state(g) + u] = tf_sigmoidf(v[3]) * tf_tanhf(value);
}

// Grid (ceil(places / 16), 5), block 256.
extern "C" __global__ void __launch_bounds__(256) pk_clips_pred_mma(
    const PkClips* __restrict__ st, const float* __restrict__ h, const __half* __restrict__ W, const float* __restrict__ bias, float* __restrict__ pred)
{
    constexpr int G = 16, K = 640;
    __shared__ __align__(16) __half xs[G][K + 8];  // the eight keep the rows of a tile in different banks
    const int tid = (int)threadIdx.x, g = tid >> 4, start = (int)blockIdx.y * 128;
    if ((int)blockIdx.x * G >= st->fresh) return;
    PkTiles<K, 5> tiles(W + (size_t)(start + (tid >> 5) * 16) * K);
    PkPlaces<G> places;
    places.load(st);
    const int clip = places.clip[g];
    const float* from = h + (clip < 0 ? 0 : places.new_state(g));
    pk_clips_inputs(xs[g], [&](int k) { return clip < 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4*>(from + k); });
    const float* sums = tiles.sums(xs[0], K + 8, 0) + tid;
    if (clip < 0) return;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int row = start + n * 16 + (tid & 15);
        pred[(size_t)clip * K + row] = sums[n * 256] + bias[row];
    }
}

// Grid (ceil(places / 16), 65), block 256.
extern "C" __global__ void __launch_bounds__(256) pk_clips_joint_mma(
    PkClips* __restrict__ st, const float* __restrict__ enc, const float* __restrict__ pred, const __half* __restrict__ W, const float* __restrict__ bias,
    unsigned long long* best, unsigned* arrivals, int* __restrict__ tokens, int* __restrict__ durations)
{
    constexpr int G = 16, K = 640, N = PK_JOINT_ROWS;
    __shared__ __align__(16) __half xs[G][K + 8];  // the eight keep the rows of a tile in different banks
    const int tid = (int)threadIdx.x, g = tid >> 4, i = tid & 15, place = (int)blockIdx.x * G + g, count = st->count;
    const auto start = [](int n) { return min((int)blockIdx.y * 128 + n * 16, (N - 1) / 16 * 16); };  // the last rows may come more than once
    if (!count) return;
    if (place - g < count) {
        PkTiles<K, 5> tiles(W + (size_t)start(tid >> 5) * K);
        const int clip = place < count ? st->row[place] : -1, at = clip < 0 ? 0 : st->at[clip];
        const float *e = enc + (size_t)at * K, *p = pred + (size_t)max(clip, 0) * K;
        float4 v[10];
        #pragma unroll
        for (int n = 0; n < 10; ++n) v[n] = clip < 0 ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : *reinterpret_cast<const float4*>(e + i * 4 + 64 * n);
        pk_clips_inputs(xs[g], [&](int k) {
            const float4 a = v[k >> 6], b = clip < 0 ? a : *reinterpret_cast<const float4*>(p + k);
            return make_float4(fmaxf(a.x + b.x, 0.0f), fmaxf(a.y + b.y, 0.0f), fmaxf(a.z + b.z, 0.0f), fmaxf(a.w + b.w, 0.0f));
        });
        const float* sums = tiles.sums(xs[0], K + 8, 0) + tid;
        PkPick pick[2] = {{PK_NEG_LARGE, 0}, {PK_NEG_LARGE, 0}};
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int r = start(n) + i;
            if (r < N) pick[r >= PK_TOKENS] = pk_better(pick[r >= PK_TOKENS], {sums[n * 256] + bias[r], r});
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                pick[h] = pk_better(pick[h], {__shfl_xor_sync(0xffffffffu, pick[h].value, off), __shfl_xor_sync(0xffffffffu, pick[h].index, off)});
            if (i == 0 && clip >= 0 && pick[h].value > PK_NEG_LARGE) atomicMax(best + h * PK_MAX_CLIPS + place, pk_rank(pick[h]));
        }
    }
    pk_clips_step(st, best, arrivals, tokens, durations);
}

// =========================================================================
// 7. The spectrogram of several clips
// =========================================================================
// The features of ParakeetFeatureExtractor in Transformers: first differences with the factor 0.97, the power spectrum of 512 samples
// around every 160th one under a window of 400, the logarithm of 128 mel bands, and each band of a clip to mean 0 and deviation 1.
__device__ __forceinline__ void pk_dft4(float2& a, float2& b, float2& c, float2& d) {
    const float2 s = make_float2(a.x + c.x, a.y + c.y), t = make_float2(a.x - c.x, a.y - c.y);
    const float2 u = make_float2(b.x + d.x, b.y + d.y), v = make_float2(b.x - d.x, b.y - d.y);
    a = make_float2(s.x + u.x, s.y + u.y);
    b = make_float2(t.x + v.y, t.y - v.x);
    c = make_float2(s.x - u.x, s.y - u.y);
    d = make_float2(t.x - v.y, t.y + v.x);
}

__device__ __forceinline__ float2 pk_turned(float2 a, float2 w) {
    return make_float2(fmaf(a.x, w.x, -a.y * w.y), fmaf(a.x, w.y, a.y * w.x));
}

// Fourier transform of 16 values. Value 4 k + j of the result is number k + 4 j.
__device__ __forceinline__ void pk_dft16(float2* v) {
    constexpr float C = 0.92387953251128674f, S = 0.38268343236508977f, R = 0.70710678118654752f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) pk_dft4(v[b], v[b + 4], v[b + 8], v[b + 12]);
    v[5] = pk_turned(v[5], make_float2(C, -S));
    v[6] = pk_turned(v[6], make_float2(R, -R));
    v[7] = pk_turned(v[7], make_float2(S, -C));
    v[9] = pk_turned(v[9], make_float2(R, -R));
    v[10] = make_float2(v[10].y, -v[10].x);
    v[11] = pk_turned(v[11], make_float2(-R, -R));
    v[13] = pk_turned(v[13], make_float2(S, -C));
    v[14] = pk_turned(v[14], make_float2(-R, -R));
    v[15] = pk_turned(v[15], make_float2(-C, S));
    #pragma unroll
    for (int k = 0; k < 4; ++k) pk_dft4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
}

// The logarithm of the bands. A frame is transformed as 256 complex numbers in two steps of 16.
// Grid (ceil(frames / 8), clips), block 128: 16 threads per frame, then one per band.
extern "C" __global__ void __launch_bounds__(128) pk_clips_mel(
    const float* __restrict__ x,        // [clips, pitch]
    const int* __restrict__ samples,    // of each clip
    const float* __restrict__ window,   // [400]
    const float2* __restrict__ turns,   // [512]: exp(-2 pi i k / 512)
    const int* __restrict__ first,      // the first bin of each band
    const float* __restrict__ weights,  // [128, width], for the bins from there on
    float* __restrict__ y,              // [clips, frames, 128]
    int pitch, int frames, int width)
{
    constexpr int EACH = 8;
    const int tid = (int)threadIdx.x, f = tid >> 4, t = tid & 15, start = (int)blockIdx.x * EACH;
    const int n = samples[blockIdx.y], whole = n / 160, at = (start + f) * 160 - 256;
    if (start >= whole) return;
    __shared__ float2 z[EACH][256];
    __shared__ float power[EACH][260];
    x += (size_t)blockIdx.y * pitch;
    const auto sample = [&](int k) {
        const int i = at + k;
        if (k < 56 || k >= 456 || i < 0 || i >= n) return 0.0f;
        return (i > 0 ? fmaf(-0.97f, x[i - 1], x[i]) : x[0]) * window[k - 56];
    };
    float2 v[16];
    #pragma unroll
    for (int a = 0; a < 16; ++a) v[a] = make_float2(sample(32 * a + 2 * t), sample(32 * a + 2 * t + 1));
    pk_dft16(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q = (i >> 2) + 4 * (i & 3);
        z[f][16 * q + t] = pk_turned(v[i], turns[2 * t * q]);
    }
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < 16; ++b) v[b] = z[f][16 * t + b];
    __syncthreads();
    pk_dft16(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) z[f][t + 16 * ((i >> 2) + 4 * (i & 3))] = v[i];
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        // The even samples are the real parts and the odd ones the imaginary parts.
        const int k = t + 16 * j;
        const float2 a = z[f][k], b = z[f][(256 - k) & 255], w = turns[k];
        const float2 even = make_float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y)), odd = make_float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));
        const float2 o = pk_turned(odd, w);
        const float re = even.x + o.x, im = even.y + o.y;
        power[f][k] = fmaf(re, re, im * im);
    }
    if (t == 0) {
        const float re = z[f][0].x - z[f][0].y;
        power[f][256] = re * re;
    }
    __syncthreads();
    float sum[EACH] = {};
    const int from = first[tid];
    for (int j = 0; j < width; ++j) {
        const float w = weights[tid * width + j];
        #pragma unroll
        for (int g = 0; g < EACH; ++g) sum[g] = fmaf(w, power[g][from + j], sum[g]);
    }
    y += ((size_t)blockIdx.y * frames + start) * 128 + tid;
    #pragma unroll
    for (int g = 0; g < EACH; ++g)
        if (start + g < whole) y[g * 128] = logf(sum[g] + 5.9604644775390625e-8f);
}

// Each band of a clip to mean 0 and deviation 1 over its whole frames, and zeros behind them. Grid clips, block 256: a warp has every
// eighth frame. *strange is set if a clip has a value that is not finite.
extern "C" __global__ void __launch_bounds__(256) pk_clips_norm(float* __restrict__ y, const int* __restrict__ samples, int* __restrict__ strange, int frames)
{
    constexpr int WARPS = 8;
    __shared__ float4 part[WARPS][32];
    const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5, whole = samples[blockIdx.x] / 160;
    float4* at = reinterpret_cast<float4*>(y + (size_t)blockIdx.x * frames * 128) + lane;
    const auto total = [&](float4 v) {
        part[warp][lane] = v;
        __syncthreads();
        v = part[0][lane];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            const float4 p = part[w][lane];
            v = make_float4(v.x + p.x, v.y + p.y, v.z + p.z, v.w + p.w);
        }
        __syncthreads();
        return v;
    };
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = warp; t < whole; t += WARPS) {
        const float4 v = at[t * 32];
        sum = make_float4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w);
    }
    const float4 all = total(sum), mean = make_float4(all.x / whole, all.y / whole, all.z / whole, all.w / whole);
    sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int t = warp; t < whole; t += WARPS) {
        const float4 v = at[t * 32], d = make_float4(v.x - mean.x, v.y - mean.y, v.z - mean.z, v.w - mean.w);
        sum = make_float4(fmaf(d.x, d.x, sum.x), fmaf(d.y, d.y, sum.y), fmaf(d.z, d.z, sum.z), fmaf(d.w, d.w, sum.w));
    }
    const float4 sq = total(sum);
    const auto scale = [&](float v) { return 1.0f / (sqrtf(v / (whole - 1)) + 1e-5f); };
    const float4 by = make_float4(scale(sq.x), scale(sq.y), scale(sq.z), scale(sq.w));
    const auto odd = [](float v) { return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u; };
    if (odd(sq.x) || odd(sq.y) || odd(sq.z) || odd(sq.w)) *strange = 1;
    for (int t = warp; t < frames; t += WARPS) {
        const float4 v = at[t * 32];
        at[t * 32] = t < whole ? make_float4((v.x - mean.x) * by.x, (v.y - mean.y) * by.y, (v.z - mean.z) * by.z, (v.w - mean.w) * by.w)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
