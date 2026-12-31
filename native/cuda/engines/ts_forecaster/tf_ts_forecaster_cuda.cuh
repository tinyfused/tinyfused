// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Time-Series Forecaster Kernel Suite (tf_ts_forecaster_cuda.cuh)
// Covers both Chronos-Bolt (T5 6L Enc + 1-Step 6L Dec) and PatchTST (Folded-BN 3L Enc).
// Zero PyTorch / ONNX / TensorRT dependencies — NVRTC SM 8.0+ Ampere CUDA only.

#include "tf_cuda_common.cuh"

// Compatibility aliases to unified tf_cuda_common.cuh
__device__ __forceinline__ float tsf_warp_sum(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ unsigned int tsf_warp_sum_u32(unsigned int v) { return tf_warp_sum_u32(v); }
__device__ __forceinline__ uint32_t tsf_pack_f2_h2(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ float4 tsf_unpack_h4(uint2 raw) { return tf_unpack_half4_u2(raw); }
__device__ __forceinline__ uint2 tsf_pack_h4(float4 v) { return tf_pack_float4_u2(v); }

#if TF_HAS_MMA_SM75
__device__ __forceinline__ void tsf_mma_m16n8k16_f32(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1)
{
    tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3]);
}
#endif

// A module with the resident decoder (section 8b) or with the whole PatchTST (section 14) has nothing else.
#if !defined(TSF_DEC_B) && !defined(PTW_D)
// Dynamic per-call metadata in device memory for zero-recapture CUDA Graph replay
struct TsChronosBoltDynParams {
    int B_actual;
    int L_ctx;
    int H_out;
    int _pad;
};

struct TsPatchTstDynParams {
    int B_actual;
    int has_obs_mask;
    int _pad0;
    int _pad1;
};

// =========================================================================
// 1. Chronos-Bolt: Fused NaN-aware Linear InstanceNorm + Left-Pad Patchify
//    Outputs [scaled_patch(P), mask(P)] fp16, attn_mask u8, loc_scale float2
//    Grid: (B_bucket, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void ts_cb_instance_norm_patch_f16(
    const float* __restrict__ ctx_in,        // [B_actual, L_ctx] fp32 (may contain NaN)
    __half* __restrict__ patches_out,        // [B_bucket * N_patch, 2 * P] fp16
    unsigned char* __restrict__ attn_mask,   // [B_bucket, S_enc] u8
    float2* __restrict__ loc_scale_out,      // [B_bucket] (loc, scale)
    const TsChronosBoltDynParams* __restrict__ dyn,
    int B_bucket, int N_patch, int P, int P_stride, int S_enc,
    int use_reg, float norm_eps)
{
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (b >= B_bucket) return;

    int stride_p = 2 * P;
    __half* p_dst = patches_out + (size_t)b * (size_t)N_patch * (size_t)stride_p;
    unsigned char* m_dst = attn_mask + (size_t)b * (size_t)S_enc;

    // Padded dummy series (b >= B_actual): clean zeros + single valid last key
    if (b >= dyn->B_actual) {
        int tot_h = N_patch * stride_p;
        for (int i = tid; i < tot_h; i += tpg) p_dst[i] = __float2half_rn(0.0f);
        for (int i = tid; i < S_enc; i += tpg) m_dst[i] = (i == S_enc - 1) ? 1 : 0;
        if (tid == 0) loc_scale_out[b] = make_float2(0.0f, 1.0f);
        return;
    }

    int L_ctx = dyn->L_ctx;
    const float* x = ctx_in + (size_t)b * (size_t)L_ctx;

    // Pass 1: nanmean (loc)
    float l_sum = 0.0f;
    unsigned int l_cnt = 0;
    for (int i = tid; i < L_ctx; i += tpg) {
        float v = x[i];
        if (!isnan(v)) {
            l_sum += v;
            l_cnt += 1;
        }
    }

    __shared__ float s_sum1[16];
    __shared__ unsigned int s_cnt1[16];
    __shared__ float s_loc;
    __shared__ float s_var[16];
    __shared__ unsigned int s_cnt2[16];
    __shared__ float s_scale;

    l_sum = tsf_warp_sum(l_sum);
    l_cnt = tsf_warp_sum_u32(l_cnt);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        s_sum1[wid] = l_sum;
        s_cnt1[wid] = l_cnt;
    }
    __syncthreads();

    int nwarps = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        unsigned int tc = 0;
        for (int j = 0; j < nwarps; ++j) {
            ts += s_sum1[j];
            tc += s_cnt1[j];
        }
        s_loc = (tc > 0) ? (ts / (float)tc) : 0.0f;
    }
    __syncthreads();
    float loc = s_loc;

    // Pass 2: nanmean((x - loc)^2) -> scale (with exact zero -> norm_eps floor)
    float v_sum = 0.0f;
    unsigned int v_cnt = 0;
    for (int i = tid; i < L_ctx; i += tpg) {
        float v = x[i];
        if (!isnan(v)) {
            float d = v - loc;
            v_sum += d * d;
            v_cnt += 1;
        }
    }
    v_sum = tsf_warp_sum(v_sum);
    v_cnt = tsf_warp_sum_u32(v_cnt);
    if (lane == 0) {
        s_var[wid] = v_sum;
        s_cnt2[wid] = v_cnt;
    }
    __syncthreads();

    if (tid == 0) {
        float tv = 0.0f;
        unsigned int tc = 0;
        for (int j = 0; j < nwarps; ++j) {
            tv += s_var[j];
            tc += s_cnt2[j];
        }
        float sc = (tc > 0) ? sqrtf(tv / (float)tc) : 1.0f;
        if (sc == 0.0f) sc = norm_eps;
        s_scale = sc;
        loc_scale_out[b] = make_float2(loc, sc);
    }
    __syncthreads();

    float inv_scale = 1.0f / s_scale;
    int rem = L_ctx % P;
    int pad_left = (rem != 0) ? (P - rem) : 0;

    // Pass 3: Left-pad patchify into [scaled_patch(P), mask(P)]
    for (int n = tid; n < N_patch; n += tpg) {
        __half* row = p_dst + (size_t)n * (size_t)stride_p;
        int any_valid = 0;
        int base_pos = n * P_stride - pad_left;
        for (int k = 0; k < P; ++k) {
            int src_idx = base_pos + k;
            float val = 0.0f;
            float msk = 0.0f;
            if (src_idx >= 0 && src_idx < L_ctx) {
                float raw = x[src_idx];
                if (!isnan(raw)) {
                    val = (raw - loc) * inv_scale;
                    msk = 1.0f;
                    any_valid = 1;
                }
            }
            row[k]     = __float2half_rn(val);
            row[P + k] = __float2half_rn(msk);
        }
        m_dst[n] = (unsigned char)any_valid;
    }

    if (use_reg && tid == 0) {
        m_dst[N_patch] = 1;
    }
}

// =========================================================================
// 2. Vectorized Elementwise Activations (half4, N % 4 == 0)
// =========================================================================
extern "C" __global__ void ts_bias_relu_f16(
    __half* __restrict__ x,
    const float* __restrict__ b,
    int M, int N)
{
    int c4 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    int m = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (c4 >= N || m >= M) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * (size_t)N + c4);
    float4 v = tsf_unpack_h4(*ptr);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    v.x = fmaxf(v.x + bv.x, 0.0f);
    v.y = fmaxf(v.y + bv.y, 0.0f);
    v.z = fmaxf(v.z + bv.z, 0.0f);
    v.w = fmaxf(v.w + bv.w, 0.0f);
    *ptr = tsf_pack_h4(v);
}

extern "C" __global__ void ts_relu_f16(
    __half* __restrict__ x,
    int M, int N)
{
    int c4 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    int m = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (c4 >= N || m >= M) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * (size_t)N + c4);
    uint2 raw = *ptr;
    __half2 zero = __float2half2_rn(0.0f);
    __half2 h0 = *reinterpret_cast<__half2*>(&raw.x);
    __half2 h1 = *reinterpret_cast<__half2*>(&raw.y);
    h0 = __hmax2(h0, zero);
    h1 = __hmax2(h1, zero);
    raw.x = *reinterpret_cast<uint32_t*>(&h0);
    raw.y = *reinterpret_cast<uint32_t*>(&h1);
    *ptr = raw;
}

// The projection type is fixed when compiling a PatchTST checkpoint.
// Vector loads cover four aligned elements in either format.
#ifdef TF_PATCHTST_FP32
using PtScalar = float;
using PtVector = float4;
__device__ inline float pt_load(float x) { return x; }
__device__ inline float pt_store(float x) { return x; }
__device__ inline float4 pt_load4(float4 x) { return x; }
__device__ inline float4 pt_store4(float4 x) { return x; }
#else
using PtScalar = __half;
using PtVector = uint2;
__device__ inline float pt_load(__half x) { return __half2float(x); }
__device__ inline __half pt_store(float x) { return __float2half_rn(x); }
__device__ inline float4 pt_load4(uint2 x) { return tsf_unpack_h4(x); }
__device__ inline uint2 pt_store4(float4 x) { return tsf_pack_h4(x); }
#endif

extern "C" __global__ void ts_pt_bias_gelu(
    PtScalar* __restrict__ x,
    const float* __restrict__ b,
    int M, int N)
{
    int c4 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    int m = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (c4 >= N || m >= M) return;
    PtVector* ptr = reinterpret_cast<PtVector*>(x + (size_t)m * (size_t)N + c4);
    float4 v = pt_load4(*ptr);
    float4 bv = *reinterpret_cast<const float4*>(b + c4);
    v.x = tf_geluf(v.x + bv.x);
    v.y = tf_geluf(v.y + bv.y);
    v.z = tf_geluf(v.z + bv.z);
    v.w = tf_geluf(v.w + bv.w);
    *ptr = pt_store4(v);
}

// Vectorized 128-bit (8x FP16) in-place exact erf-GELU (used when ff0 bias is fused into GEMM epilogue).
extern "C" __global__ void ts_pt_gelu_inplace_vec8_f16(__half* __restrict__ x, size_t total8) {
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

extern "C" __global__ void ts_pt_f32_to_f16_flat(
    const float* __restrict__ src, __half* __restrict__ dst, size_t total)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2half_rn(src[i]);
    }
}

// =========================================================================
// 3. Chronos-Bolt: Assemble Sequence ([patch_emb + in_comb_b, reg_token])
//    + Layer-0 Pre-RMSNorm -> res_out (fp32) & xnorm_out (fp16)
//    Grid: (B_bucket * S_enc, 1, 1), Block: (rms_tpg, 1, 1)
// =========================================================================
extern "C" __global__ void ts_cb_assemble_seq_rmsnorm_f16(
    const float* __restrict__ patch_emb, // [B_bucket * N_patch, D] fp32
    const float* __restrict__ in_comb_b, // [D] fp32
    const float* __restrict__ reg_token, // [D] fp32
    const float* __restrict__ ln0_w,     // [D] fp32
    float* __restrict__ res_out,         // [B_bucket * S_enc, D] fp32
    __half* __restrict__ xnorm_out,      // [B_bucket * S_enc, D] fp16
    int B_bucket, int N_patch, int S_enc, int D, int use_reg, float eps)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (row >= B_bucket * S_enc) return;

    int b = row / S_enc;
    int s = row - b * S_enc;
    int D4 = D >> 2;

    bool is_reg = (use_reg != 0 && s == N_patch);
    int patch_row = b * N_patch + s;

    const float4* src4 = is_reg
        ? reinterpret_cast<const float4*>(reg_token)
        : (reinterpret_cast<const float4*>(patch_emb) + (size_t)patch_row * (size_t)D4);
    const float4* bias4 = reinterpret_cast<const float4*>(in_comb_b);
    float4* r4 = reinterpret_cast<float4*>(res_out) + (size_t)row * (size_t)D4;

    float4 loc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum2 = 0.0f;
    for (int i = tid; i < D4; i += tpg) {
        float4 sv = src4[i];
        float4 v;
        if (is_reg) {
            v = sv;
        } else {
            float4 bv = bias4[i];
            v = make_float4(sv.x + bv.x, sv.y + bv.y, sv.z + bv.z, sv.w + bv.w);
        }
        r4[i] = v;
        if (i == tid) loc0 = v;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_sum2[16];
    __shared__ float s_inv;
    sum2 = tsf_warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum2[wid] = sum2;
    __syncthreads();

    if (tid == 0) {
        int nwarps = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nwarps; ++j) t += s_sum2[j];
        s_inv = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();

    float inv = s_inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm_out) + (size_t)row * (size_t)D4;
    const float4* w4 = reinterpret_cast<const float4*>(ln0_w);
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (i == tid) ? loc0 : r4[i];
        float4 wv = w4[i];
        float4 y = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        y4[i] = tsf_pack_h4(y);
    }
}

// =========================================================================
// 4. Fused Residual Add (fp32 += fp16) + RMSNorm (fp32 -> fp16)
//    Grid: (M, 1, 1), Block: (rms_tpg, 1, 1)
// =========================================================================
template <bool Two>
__device__ __forceinline__ void tsf_res_add_rmsnorm(
    float* __restrict__ res,          // [M, D] fp32
    const __half* __restrict__ delt,  // [M, D] fp16
    const __half* __restrict__ more,  // [M, D] fp16, a second summand if Two
    const float* __restrict__ w,      // [D] fp32
    __half* __restrict__ xnorm,       // [M, D] fp16
    int M, int D, float eps, float (&s_sum2)[16], float& s_inv)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (row >= M) return;

    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * (size_t)D4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delt) + (size_t)row * (size_t)D4;

    float4 loc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum2 = 0.0f;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i];
        float4 dv = tsf_unpack_h4(d4[i]);
        float4 v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
        if (Two) {
            const float4 ev = tsf_unpack_h4(reinterpret_cast<const uint2*>(more)[(size_t)row * (size_t)D4 + i]);
            v = make_float4(v.x + ev.x, v.y + ev.y, v.z + ev.z, v.w + ev.w);
        }
        r4[i] = v;
        if (i == tid) loc0 = v;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    sum2 = tsf_warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum2[wid] = sum2;
    __syncthreads();

    if (tid == 0) {
        int nwarps = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nwarps; ++j) t += s_sum2[j];
        s_inv = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();

    float inv = s_inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * (size_t)D4;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (i == tid) ? loc0 : r4[i];
        float4 wv = w4[i];
        float4 y = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        y4[i] = tsf_pack_h4(y);
    }
}

extern "C" __global__ void ts_res_add_rmsnorm_f16(
    float* __restrict__ res, const __half* __restrict__ delt, const float* __restrict__ w, __half* __restrict__ xnorm,
    int M, int D, float eps)
{
    __shared__ float s_sum2[16];
    __shared__ float s_inv;
    tsf_res_add_rmsnorm<false>(res, delt, nullptr, w, xnorm, M, D, eps, s_sum2, s_inv);
}

extern "C" __global__ void ts_res_add2_rmsnorm_f16(
    float* __restrict__ res, const __half* __restrict__ delt, const __half* __restrict__ more,
    const float* __restrict__ w, __half* __restrict__ xnorm, int M, int D, float eps)
{
    __shared__ float s_sum2[16];
    __shared__ float s_inv;
    tsf_res_add_rmsnorm<true>(res, delt, more, w, xnorm, M, D, eps, s_sum2, s_inv);
}

// =========================================================================
// 5. Chronos-Bolt: Init Decoder Start Embedding (res_dec) + Layer-0 RMSNorm
//    Grid: (B_bucket, 1, 1), Block: (rms_tpg, 1, 1)
// =========================================================================
extern "C" __global__ void ts_cb_init_dec_rmsnorm_f16(
    const float* __restrict__ start_emb, // [D] fp32
    const float* __restrict__ ln0_w,     // [D] fp32
    float* __restrict__ res_dec,         // [B_bucket, D] fp32
    __half* __restrict__ xnorm_dec,      // [B_bucket, D] fp16
    int B_bucket, int D, float eps)
{
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (b >= B_bucket) return;

    int D4 = D >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(start_emb);
    float4* r4 = reinterpret_cast<float4*>(res_dec) + (size_t)b * (size_t)D4;

    float4 loc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum2 = 0.0f;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = s4[i];
        r4[i] = v;
        if (i == tid) loc0 = v;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_sum2[16];
    __shared__ float s_inv;
    sum2 = tsf_warp_sum(sum2);
    int wid = tid >> 5;
    if ((tid & 31) == 0) s_sum2[wid] = sum2;
    __syncthreads();

    if (tid == 0) {
        int nwarps = tpg >> 5;
        float t = 0.0f;
        for (int j = 0; j < nwarps; ++j) t += s_sum2[j];
        s_inv = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();

    float inv = s_inv;
    uint2* y4 = reinterpret_cast<uint2*>(xnorm_dec) + (size_t)b * (size_t)D4;
    const float4* w4 = reinterpret_cast<const float4*>(ln0_w);
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (i == tid) ? loc0 : r4[i];
        float4 wv = w4[i];
        float4 y = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        y4[i] = tsf_pack_h4(y);
    }
}

// =========================================================================
// 6. Chronos-Bolt Encoder: Tensor-Core FlashAttention-2 (Dh=64)
//    Exact T5 scale=1.0, 32-bucket bidirectional relative position bias + mask
//    Grid: (ceil(S_enc/32), H, B_bucket), Block: (64, 1, 1) -> 2 warps
// =========================================================================
extern "C" __global__ void ts_cb_enc_flash_attn2_relpos_hd64(
    const __half* __restrict__ QKV,         // [B_bucket * S_enc, 3 * D] fp16
    const unsigned char* __restrict__ mask, // [B_bucket, S_enc] u8
    const float* __restrict__ rel_bias,     // [H, num_buckets] fp32
    const unsigned char* __restrict__ rel_lut, // [2 * max_dist + 1] u8
    __half* __restrict__ Out,               // [B_bucket * S_enc, D] fp16
    int B_bucket, int S_enc, int H, int num_buckets, int max_dist)
{
#if TF_HAS_MMA_SM75
    int b = (int)blockIdx.z;
    int h = (int)blockIdx.y;
    int q0 = (int)blockIdx.x * 32;
    if (b >= B_bucket || h >= H || q0 >= S_enc) return;

    int tid = (int)threadIdx.x; // 0..63
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2; // 0..7
    int t = lane & 3;  // 0..3

    int D = H * 64;
    int stride_qkv = 3 * D;
    int h_off = h * 64;
    size_t b_qkv_base = (size_t)b * (size_t)S_enc * (size_t)stride_qkv;
    size_t b_out_base = (size_t)b * (size_t)S_enc * (size_t)D;
    const unsigned char* b_mask = mask + (size_t)b * (size_t)S_enc;

    constexpr int K_STRIDE = 72; // 144 bytes -> 16B aligned & bank-conflict-free
    __shared__ __align__(16) __half sK[32 * K_STRIDE];
    __shared__ __align__(16) __half sV[32 * K_STRIDE];
    __shared__ unsigned char sMask[32];
    __shared__ float sRel[64];
    __shared__ unsigned char sLut[516];
    __shared__ int sAllValid;

    constexpr float LOG2E = 1.4426950408889634f; // T5 scale = 1.0

    if (tid < num_buckets) {
        sRel[tid] = rel_bias[h * num_buckets + tid] * LOG2E;
    }
    int lut_len = 2 * max_dist + 1;
    for (int i = tid; i < lut_len; i += 64) {
        sLut[i] = rel_lut[i];
    }

    int my_c8 = (tid & 7) << 3;
    int my_r0 = tid >> 3; // 0..7

    // Load Q[q0..q0+31] into sK (scaled by LOG2E) -> q_reg[4][4] via ldmatrix.x4
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int r = my_r0 + step * 8;
        int gq = q0 + r;
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (gq < S_enc) {
            qv = *reinterpret_cast<const uint4*>(
                QKV + b_qkv_base + (size_t)gq * (size_t)stride_qkv + h_off + my_c8);
            __half2* ph = reinterpret_cast<__half2*>(&qv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(ph[k]);
                ph[k] = __floats2half2_rn(f.x * LOG2E, f.y * LOG2E);
            }
        }
        *reinterpret_cast<uint4*>(sK + r * K_STRIDE + my_c8) = qv;
    }
    __syncthreads();

    uint32_t q_reg[4][4];
    int wr = warp_id * 16;
    int a_ld_row = lane & 15;
    int a_ld_col = (lane >> 4) * 8;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        tf_ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                       sK + (wr + a_ld_row) * K_STRIDE + kk * 16 + a_ld_col);
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[j][0] = o_acc[j][1] = o_acc[j][2] = o_acc[j][3] = 0.0f;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;

    int qr0 = q0 + wr + g;
    int qr1 = qr0 + 8;
    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;

    for (int k0 = 0; k0 < S_enc; k0 += 32) {
        if (tid < 32) {
            int gk = k0 + tid;
            unsigned char mv = (gk < S_enc) ? b_mask[gk] : 0;
            sMask[tid] = mv;
            unsigned int bm = __ballot_sync(0xffffffffu, mv != 0);
            if (tid == 0) sAllValid = (bm == 0xffffffffu) ? 1 : 0;
        }
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r = my_r0 + step * 8;
            int gk = k0 + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (gk < S_enc && b_mask[gk] != 0) {
                size_t row_off = b_qkv_base + (size_t)gk * (size_t)stride_qkv + h_off + my_c8;
                kv = tf_ld_cs_u4(QKV + row_off + D);
                vv = tf_ld_cs_u4(QKV + row_off + 2 * D);
            }
            *reinterpret_cast<uint4*>(sK + r * K_STRIDE + my_c8) = kv;
            *reinterpret_cast<uint4*>(sV + r * K_STRIDE + my_c8) = vv;
        }
        __syncthreads();

        bool all_valid = (sAllValid != 0);

        float s_acc[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) s_acc[n][0] = s_acc[n][1] = s_acc[n][2] = s_acc[n][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + (n * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                tsf_mma_m16n8k16_f32(s_acc[n], q_reg[kk], b0, b1);
            }
        }

        // Add exact T5 bidirectional relative position bias (rel_pos = k_pos - q_pos) + mask
        float m_blk0 = -INFINITY, m_blk1 = -INFINITY;
        if (all_valid) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                int d00 = kp0 - qr0; d00 = d00 < -max_dist ? -max_dist : (d00 > max_dist ? max_dist : d00);
                int d10 = kp1 - qr0; d10 = d10 < -max_dist ? -max_dist : (d10 > max_dist ? max_dist : d10);
                int d01 = kp0 - qr1; d01 = d01 < -max_dist ? -max_dist : (d01 > max_dist ? max_dist : d01);
                int d11 = kp1 - qr1; d11 = d11 < -max_dist ? -max_dist : (d11 > max_dist ? max_dist : d11);
                s_acc[n][0] += sRel[sLut[d00 + max_dist]];
                s_acc[n][1] += sRel[sLut[d10 + max_dist]];
                s_acc[n][2] += sRel[sLut[d01 + max_dist]];
                s_acc[n][3] += sRel[sLut[d11 + max_dist]];
            }
            m_blk0 = fmaxf(fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1])),
                           fmaxf(fmaxf(s_acc[2][0], s_acc[2][1]), fmaxf(s_acc[3][0], s_acc[3][1])));
            m_blk1 = fmaxf(fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3])),
                           fmaxf(fmaxf(s_acc[2][2], s_acc[2][3]), fmaxf(s_acc[3][2], s_acc[3][3])));
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int kp0 = k0 + n * 8 + 2 * t;
                int kp1 = kp0 + 1;
                bool v0 = (sMask[n * 8 + 2 * t] != 0);
                bool v1 = (sMask[n * 8 + 2 * t + 1] != 0);
                if (v0) {
                    int d00 = kp0 - qr0; d00 = d00 < -max_dist ? -max_dist : (d00 > max_dist ? max_dist : d00);
                    int d01 = kp0 - qr1; d01 = d01 < -max_dist ? -max_dist : (d01 > max_dist ? max_dist : d01);
                    s_acc[n][0] += sRel[sLut[d00 + max_dist]];
                    s_acc[n][2] += sRel[sLut[d01 + max_dist]];
                } else {
                    s_acc[n][0] = -INFINITY;
                    s_acc[n][2] = -INFINITY;
                }
                if (v1) {
                    int d10 = kp1 - qr0; d10 = d10 < -max_dist ? -max_dist : (d10 > max_dist ? max_dist : d10);
                    int d11 = kp1 - qr1; d11 = d11 < -max_dist ? -max_dist : (d11 > max_dist ? max_dist : d11);
                    s_acc[n][1] += sRel[sLut[d10 + max_dist]];
                    s_acc[n][3] += sRel[sLut[d11 + max_dist]];
                } else {
                    s_acc[n][1] = -INFINITY;
                    s_acc[n][3] = -INFINITY;
                }
                m_blk0 = fmaxf(m_blk0, fmaxf(s_acc[n][0], s_acc[n][1]));
                m_blk1 = fmaxf(m_blk1, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
        }
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 1));
        m_blk0 = fmaxf(m_blk0, __shfl_xor_sync(0xffffffffu, m_blk0, 2));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 1));
        m_blk1 = fmaxf(m_blk1, __shfl_xor_sync(0xffffffffu, m_blk1, 2));

        if (m_i0 == -INFINITY) {
            m_i0 = m_blk0;
            l_i0 = 0.0f;
        } else if (m_blk0 > m_i0) {
            float a0 = tf_ex2_ftz(fmaxf(m_i0 - m_blk0, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
            l_i0 *= a0;
            m_i0 = m_blk0;
        }
        if (m_i1 == -INFINITY) {
            m_i1 = m_blk1;
            l_i1 = 0.0f;
        } else if (m_blk1 > m_i1) {
            float a1 = tf_ex2_ftz(fmaxf(m_i1 - m_blk1, -115.0f));
            #pragma unroll
            for (int j = 0; j < 8; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
            l_i1 *= a1;
            m_i1 = m_blk1;
        }

        float l_blk0 = 0.0f, l_blk1 = 0.0f;
        uint32_t p_reg[2][4];
        if (all_valid) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float p0 = tf_ex2_ftz(fmaxf(s_acc[n][0] - m_i0, -115.0f));
                float p1 = tf_ex2_ftz(fmaxf(s_acc[n][1] - m_i0, -115.0f));
                float p2 = tf_ex2_ftz(fmaxf(s_acc[n][2] - m_i1, -115.0f));
                float p3 = tf_ex2_ftz(fmaxf(s_acc[n][3] - m_i1, -115.0f));
                l_blk0 += p0 + p1;
                l_blk1 += p2 + p3;
                p_reg[n >> 1][(n & 1) * 2 + 0] = tsf_pack_f2_h2(p0, p1);
                p_reg[n >> 1][(n & 1) * 2 + 1] = tsf_pack_f2_h2(p2, p3);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                bool v0 = (sMask[n * 8 + 2 * t] != 0);
                bool v1 = (sMask[n * 8 + 2 * t + 1] != 0);
                float p0 = (v0 && m_i0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[n][0] - m_i0, -115.0f)) : 0.0f;
                float p1 = (v1 && m_i0 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[n][1] - m_i0, -115.0f)) : 0.0f;
                float p2 = (v0 && m_i1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[n][2] - m_i1, -115.0f)) : 0.0f;
                float p3 = (v1 && m_i1 > -INFINITY) ? tf_ex2_ftz(fmaxf(s_acc[n][3] - m_i1, -115.0f)) : 0.0f;
                l_blk0 += p0 + p1;
                l_blk1 += p2 + p3;
                p_reg[n >> 1][(n & 1) * 2 + 0] = tsf_pack_f2_h2(p0, p1);
                p_reg[n >> 1][(n & 1) * 2 + 1] = tsf_pack_f2_h2(p2, p3);
            }
        }
        l_blk0 += __shfl_xor_sync(0xffffffffu, l_blk0, 1);
        l_blk0 += __shfl_xor_sync(0xffffffffu, l_blk0, 2);
        l_blk1 += __shfl_xor_sync(0xffffffffu, l_blk1, 1);
        l_blk1 += __shfl_xor_sync(0xffffffffu, l_blk1, 2);
        l_i0 += l_blk0;
        l_i1 += l_blk1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + (kk * 16 + v_ld_row) * K_STRIDE + j * 8);
                tsf_mma_m16n8k16_f32(o_acc[j], p_reg[kk], b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int oc = j * 8 + t * 2;
        if (qr0 < S_enc) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr0 * (size_t)D + h_off + oc) =
                tsf_pack_f2_h2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
        if (qr1 < S_enc) {
            *reinterpret_cast<uint32_t*>(Out + b_out_base + (size_t)qr1 * (size_t)D + h_off + oc) =
                tsf_pack_f2_h2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
#else
    (void)QKV; (void)mask; (void)rel_bias; (void)rel_lut; (void)Out;
    (void)B_bucket; (void)S_enc; (void)H; (void)num_buckets; (void)max_dist;
#endif
}

// =========================================================================
// 7. Chronos-Bolt Decoder: Single-Step (T_dec=1) Cross-Attention (Dh=64)
//    Exact T5 scale=1.0, mask-aware, 4-warp split over S_enc + SMEM LSE merge
//    Grid: (H, B_bucket, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void ts_cb_dec_cross_attn_hd64(
    const __half* __restrict__ Q_dec,       // [B_bucket, D] fp16
    const __half* __restrict__ KV_enc,      // [B_bucket * S_enc, stride] fp16, K then V at the start
    const unsigned char* __restrict__ mask, // [B_bucket, S_enc] u8
    __half* __restrict__ Out,               // [B_bucket, D] fp16
    int B_bucket, int S_enc, int H, int stride)
{
    int h = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (h >= H || b >= B_bucket) return;

    int tid = (int)threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 2; // covers all 64 dims across 32 lanes

    int D = H * 64;
    int h_off = h * 64;
    const unsigned char* b_mask = mask + (size_t)b * (size_t)S_enc;
    const __half* kv_base = KV_enc + (size_t)b * (size_t)S_enc * (size_t)stride;

    float2 qv = __half22float2(
        *reinterpret_cast<const __half2*>(Q_dec + (size_t)b * (size_t)D + h_off + d0));

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float2 acc_w = make_float2(0.0f, 0.0f);

    for (int s = wid; s < S_enc; s += 4) {
        if (b_mask[s] == 0) continue;
        const __half* row = kv_base + (size_t)s * (size_t)stride + h_off + d0;
        float2 kv = __half22float2(*reinterpret_cast<const __half2*>(row));
        float2 vv = __half22float2(*reinterpret_cast<const __half2*>(row + D));

        float score = tsf_warp_sum(fmaf(qv.x, kv.x, qv.y * kv.y)); // T5 scale = 1.0
        if (m_w == -INFINITY) {
            m_w = score;
            l_w = 1.0f;
            acc_w = vv;
        } else if (score > m_w) {
            float alpha = tf_expf(m_w - score);
            l_w = fmaf(l_w, alpha, 1.0f);
            acc_w.x = fmaf(acc_w.x, alpha, vv.x);
            acc_w.y = fmaf(acc_w.y, alpha, vv.y);
            m_w = score;
        } else {
            float w = tf_expf(score - m_w);
            l_w += w;
            acc_w.x = fmaf(w, vv.x, acc_w.x);
            acc_w.y = fmaf(w, vv.y, acc_w.y);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float2 s_acc[4][32];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    s_acc[wid][lane] = acc_w;
    __syncthreads();

    if (wid == 0) {
        float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float l_tot = 0.0f;
        float2 acc_tot = make_float2(0.0f, 0.0f);
        if (m_all > -INFINITY) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float lw = s_l[w];
                if (lw > 0.0f) {
                    float sc = tf_expf(s_m[w] - m_all);
                    l_tot += lw * sc;
                    float2 aw = s_acc[w][lane];
                    acc_tot.x = fmaf(aw.x, sc, acc_tot.x);
                    acc_tot.y = fmaf(aw.y, sc, acc_tot.y);
                }
            }
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        *reinterpret_cast<__half2*>(Out + (size_t)b * (size_t)D + h_off + d0) =
            __floats2half2_rn(acc_tot.x * inv_l, acc_tot.y * inv_l);
    }
}

// =========================================================================
// 7b. The decoder's step from its self attention to the output of its cross attention, without keys and
//     values of the encoder rows. The decoder has one position, so q . (K e) = (K^T q) . e needs one
//     product with K for a head instead of one for every encoder row, and sum p (V e) = V (sum p e)
//     saves the same for V. For 129 rows of width 512 that is about 60 times less arithmetic, and
//     nothing passes through FP16 in between. Every head adds, normalizes and projects its own query:
//     that costs less than two more launches. The residual stream itself is updated by the next kernel.
//     A block reads three matrices of a head, 64 rows each, so for larger batches it takes N series.
//     Grid: (H, B_bucket / N, 1), Block: (256, 1, 1). The engine defines the width, a multiple of 256.
// =========================================================================
#ifdef TSF_CROSS_D
struct TsCrossArgs {
    const float* res;           // [B_bucket, D]
    const __half* delta;        // [B_bucket, D], what the self attention adds to res
    const float* ln;            // [D]
    const __half *q_w, *kv_w;   // [D, D] and [2 * D, D], K before V
    const __half* enc;          // [B_bucket * S, D]
    const unsigned char* mask;  // [B_bucket, S]
    __half* out;                // [B_bucket, D]
    int S;
    float eps;
};

__device__ __forceinline__ float4 tsf_mad4(float a, float4 b, float4 c) {
    return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
}

template <int N>
struct TsCrossAttn {
    static constexpr int D = TSF_CROSS_D, WARPS = 8, C = D / 128;  // a lane holds columns c * 128 + lane * 4 to + 3
    const TsCrossArgs& a;
    float4 (&part)[WARPS][D / 4];
    float4 (&u)[N][D / 4];
    float (&top)[WARPS];
    float (&mass)[WARPS];
    float (&q)[N][64];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Calls use(row, weights) for the rows of this warp out of 64. All of them are loaded at once.
    template <typename Use>
    __device__ __forceinline__ void rows(const __half* W, Use use) const {
        constexpr int R = 64 / WARPS;
        const uint2* from = reinterpret_cast<const uint2*>(W) + lane;
        uint2 w[R][C];
        #pragma unroll
        for (int n = 0; n < R; ++n)
            #pragma unroll
            for (int c = 0; c < C; ++c) w[n][c] = from[(warp + n * WARPS) * (D / 4) + c * 32];
        #pragma unroll
        for (int n = 0; n < R; ++n) use(warp + n * WARPS, w[n]);
    }

    __device__ __forceinline__ float dot(const uint2 (&w)[C], const float4 (&x)[C]) const {
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < C; ++c) sum += tf_dot4(tsf_unpack_h4(w[c]), x[c]);
        return tsf_warp_sum(sum);
    }

    // x = RMSNorm(res + delta)
    __device__ __forceinline__ void input(int b, float4 (&x)[C]) const {
        const float4* res = reinterpret_cast<const float4*>(a.res + (size_t)b * D) + lane;
        const uint2* delta = reinterpret_cast<const uint2*>(a.delta + (size_t)b * D) + lane;
        const float4* ln = reinterpret_cast<const float4*>(a.ln) + lane;
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            x[c] = tsf_mad4(1.0f, tsf_unpack_h4(delta[c * 32]), res[c * 32]);
            sum += tf_dot4(x[c], x[c]);
        }
        const float inv = rsqrtf(tsf_warp_sum(sum) / (float)D + a.eps);
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const float4 w = ln[c * 32];
            x[c] = make_float4(x[c].x * inv * w.x, x[c].y * inv * w.y, x[c].z * inv * w.z, x[c].w * inv * w.w);
        }
    }

    // u = K^T q. A warp takes D / 8 columns, eight lanes of it a quarter of the rows.
    __device__ __forceinline__ void score_vector(const __half* K) const {
        constexpr int COLS = D / WARPS / 32;
        const int col = warp * COLS * 8 + (lane & 7);
        const uint2* from = reinterpret_cast<const uint2*>(K);
        #pragma unroll
        for (int c = 0; c < COLS; ++c) {
            uint2 w[16];
            #pragma unroll
            for (int n = 0; n < 16; ++n) w[n] = from[((lane >> 3) + n * 4) * (D / 4) + col + c * 8];
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int n = 0; n < 16; ++n) v = tsf_mad4(q[i][(lane >> 3) + n * 4], tsf_unpack_h4(w[n]), v);
                #pragma unroll
                for (int step = 8; step < 32; step *= 2) {
                    v.x += __shfl_xor_sync(0xffffffffu, v.x, step);
                    v.y += __shfl_xor_sync(0xffffffffu, v.y, step);
                    v.z += __shfl_xor_sync(0xffffffffu, v.z, step);
                    v.w += __shfl_xor_sync(0xffffffffu, v.w, step);
                }
                if (lane < 8) u[i][col + c * 8] = v;
            }
        }
    }

    // Scores and the weighted sum of the encoder rows in one pass, by two, four or eight warps for a series.
    // The weights are relative to the highest score so far, and the sum is scaled when a higher one comes.
    __device__ __forceinline__ void scan(int b, int series) const {
        constexpr int TOKENS = 4, TEAM = WARPS / N;
        const uint2* enc = reinterpret_cast<const uint2*>(a.enc + (size_t)b * a.S * D) + lane;
        const unsigned char* mask = a.mask + (size_t)b * a.S;
        float high = -INFINITY, total = 0.0f;
        float4 by[C], v[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            by[c] = u[series][c * 32 + lane];
            v[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        for (int first = warp % TEAM; first < a.S; first += TEAM * TOKENS) {
            uint2 row[TOKENS][C];
            float score[TOKENS];
            #pragma unroll
            for (int n = 0; n < TOKENS; ++n) {
                const int s = first + n * TEAM;
                const bool used = s < a.S && mask[s];
                score[n] = used ? 0.0f : -INFINITY;
                #pragma unroll
                for (int c = 0; c < C; ++c)
                    row[n][c] = used ? tf_ld_cs_u2(enc + (size_t)s * (D / 4) + c * 32) : make_uint2(0u, 0u);
            }
            float peak = high;
            #pragma unroll
            for (int n = 0; n < TOKENS; ++n) {
                score[n] += dot(row[n], by);
                peak = fmaxf(peak, score[n]);
            }
            if (peak == -INFINITY) continue;
            const float kept = high == -INFINITY ? 0.0f : tf_expf(high - peak);
            high = peak;
            total *= kept;
            #pragma unroll
            for (int c = 0; c < C; ++c)
                v[c] = make_float4(v[c].x * kept, v[c].y * kept, v[c].z * kept, v[c].w * kept);
            #pragma unroll
            for (int n = 0; n < TOKENS; ++n) {
                const float p = score[n] == -INFINITY ? 0.0f : tf_expf(score[n] - peak);
                total += p;
                #pragma unroll
                for (int c = 0; c < C; ++c) v[c] = tsf_mad4(p, tsf_unpack_h4(row[n][c]), v[c]);
            }
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) part[warp][c * 32 + lane] = v[c];
        if (lane == 0) {
            top[warp] = high;
            mass[warp] = total;
        }
    }

    // v = the mean of the encoder rows from the parts of the warps that scanned them
    __device__ __forceinline__ void merge(int series, float4 (&v)[C]) const {
        constexpr int TEAM = WARPS / N;
        const int first = series * TEAM;
        float high = -INFINITY, total = 0.0f, scale[TEAM];
        #pragma unroll
        for (int w = 0; w < TEAM; ++w) high = fmaxf(high, top[first + w]);
        #pragma unroll
        for (int w = 0; w < TEAM; ++w) {
            scale[w] = top[first + w] == -INFINITY ? 0.0f : tf_expf(top[first + w] - high);
            total += mass[first + w] * scale[w];
        }
        const float inv = total > 0.0f ? 1.0f / total : 0.0f;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            v[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int w = 0; w < TEAM; ++w) v[c] = tsf_mad4(scale[w] * inv, part[first + w][c * 32 + lane], v[c]);
        }
    }

    __device__ __forceinline__ void run() const {
        const int h = (int)blockIdx.x, b = (int)blockIdx.y * N;
        const size_t head = (size_t)h * 64 * D;
        float4 v[N][C];
        #pragma unroll
        for (int i = 0; i < N; ++i) input(b + i, v[i]);
        rows(a.q_w + head, [&](int row, const uint2 (&w)[C]) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                const float value = dot(w, v[i]);
                if (lane == 0) q[i][row] = value;
            }
        });
        __syncthreads();
        score_vector(a.kv_w + head);
        __syncthreads();
        const int series = warp / (WARPS / N);
        scan(b + series, series);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < N; ++i) merge(i, v[i]);
        rows(a.kv_w + (size_t)D * D + head, [&](int row, const uint2 (&w)[C]) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                const float value = dot(w, v[i]);
                if (lane == 0) a.out[(size_t)(b + i) * D + h * 64 + row] = __float2half_rn(value);
            }
        });
    }
};

#define TSF_CROSS_ATTN(N) \
extern "C" __global__ __launch_bounds__(256) void ts_cb_dec_cross_attn_direct_##N(TsCrossArgs args) { \
    __shared__ float4 part[8][TSF_CROSS_D / 4], u[N][TSF_CROSS_D / 4]; \
    __shared__ float top[8], mass[8], q[N][64]; \
    TsCrossAttn<N>{args, part, u, top, mass, q}.run(); \
}
TSF_CROSS_ATTN(1)
TSF_CROSS_ATTN(2)
TSF_CROSS_ATTN(4)
#endif

// =========================================================================
// 8. High-Bandwidth M=1 FP16 Warp-GEMV (4 warps/CTA = 4 output rows, K % 8 == 0)
//    Used for B=1 Chronos-Bolt single-step Decoder + Output Head!
//    Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void ts_gemv_fp16_nt(
    const __half* __restrict__ X,     // [K] fp16
    const __half* __restrict__ W,     // [N, K] fp16
    const float* __restrict__ bias,   // optional [N] fp32 (or nullptr)
    void* __restrict__ Y,             // [N] fp16 (out_f32==0) or fp32 (out_f32==1)
    int N, int K, int apply_relu, int out_f32, int accumulate)
{
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= N) return;

    const __half* w_row = W + (size_t)row * (size_t)K;
    float acc = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 xv = *reinterpret_cast<const uint4*>(X + k);
        uint4 wv = tf_ld_cs_u4(w_row + k);
        float4 x0 = tsf_unpack_h4(make_uint2(xv.x, xv.y));
        float4 x1 = tsf_unpack_h4(make_uint2(xv.z, xv.w));
        float4 w0 = tsf_unpack_h4(make_uint2(wv.x, wv.y));
        float4 w1 = tsf_unpack_h4(make_uint2(wv.z, wv.w));
        acc += tf_dot4(x0, w0) + tf_dot4(x1, w1);
    }
    acc = tsf_warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) acc += bias[row];
        if (apply_relu) acc = fmaxf(acc, 0.0f);
        if (out_f32) {
            float* yf = reinterpret_cast<float*>(Y);
            yf[row] = accumulate ? (yf[row] + acc) : acc;
        } else {
            __half* yh = reinterpret_cast<__half*>(Y);
            yh[row] = __float2half_rn(acc);
        }
    }
}

// =========================================================================
// 8b. The whole decoder and output head for a small batch in one resident kernel. Compiling it takes
//     seconds, so each batch size TSF_DEC_B is a module of its own, made on first use.
//     The decoder has one position, so every layer is a chain of matrix-vector products that take a
//     few microseconds each. Launched one by one, most of the time goes to starting kernels. Here the
//     blocks stay on the device and each computes some rows of every product.
//     There is no barrier between the steps. A result travels in one 64-bit word with the number of
//     its step, and a reader loads the word until that number arrives. While a block waits, the
//     weights of its next product are already on the way.
//     Grid: (blocks, 1, 1), all resident at once, at most D. Block: (256, 1, 1).
//     The engine defines the widths when the model fits: multiples of 256.
// =========================================================================
#elif defined(TSF_DEC_B)
struct TsDecoderLayer {
    const __half *vo_w, *q_w, *o_w, *wi_w, *wo_w;
    const float *ca_ln, *ff_ln, *next_ln;
};

struct TsDecoderArgs {
    const TsDecoderLayer* layers;
    const float *start, *first_ln, *hid_b;
    const __half *hid_w, *res_w, *out_w;
    const __half* kv;             // [B * S, layers * 2 * D], K then V of each layer
    const unsigned char* mask;    // [B, S]
    unsigned long long* scratch;  // [2, B, FF] of step << 32 | value
    unsigned int* counter;        // the last step number in use, then the blocks that have finished
    float* out;                   // [B, OUT]
    int count, S;
    float eps;
};

constexpr int TSF_DEC_ROWS = 512;  // the longest encoder output that fits the shared scores

template <int B>
struct TsDecoder {
    static constexpr int D = TSF_DEC_D, FF = TSF_DEC_FF, OUT = TSF_DEC_OUT, H = D / 64, WARPS = 8, T = WARPS * 32;
    const TsDecoderArgs& a;
    float (&x)[B][FF];     // the input of the next product
    float (&res)[B][D];    // the residual stream. Every block holds the same copy.
    float (&part)[B][WARPS];
    float (&score)[TSF_DEC_ROWS];
    float (&sum)[WARPS][64];
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int block = (int)blockIdx.x, blocks = (int)gridDim.x;
    const unsigned int before = *(volatile unsigned int*)a.counter;
    unsigned int step = before;

    // Two buffers in turn: writing step n + 1 overwrites step n - 1. A block may do that only when no block still
    // reads step n - 1. So every block that reads a step writes a part of the next one afterwards, and a block
    // writes step n + 1 only after it has read all of step n, also when it needs less.
    __device__ unsigned long long* buffer(unsigned int number) const { return a.scratch + (number & 1) * B * FF; }

    __device__ void put(int item, float value) const {
        *(volatile unsigned long long*)(buffer(step) + item) = (unsigned long long)step << 32 | __float_as_uint(value);
    }

    // Loads C pairs of values of the last step, the first at pair index, the next T further on.
    template <int C>
    __device__ void get(float2 (&v)[C], int index, int end) const {
        const unsigned long long* from = buffer(step) + index * 2;
        unsigned long long w[C][2];
        bool ready;
        do {
            #pragma unroll
            for (int c = 0; c < C; ++c)
                if (index + c * T < end)
                    asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];"
                                 : "=l"(w[c][0]), "=l"(w[c][1]) : "l"(from + c * T * 2));
            ready = true;
            #pragma unroll
            for (int c = 0; c < C; ++c)
                if (index + c * T < end)
                    ready = ready && (unsigned int)(w[c][0] >> 32) == step && (unsigned int)(w[c][1] >> 32) == step;
        } while (!ready);
        #pragma unroll
        for (int c = 0; c < C; ++c)
            v[c] = make_float2(__uint_as_float((unsigned int)w[c][0]), __uint_as_float((unsigned int)w[c][1]));
    }

    // Row r of y[b] = W . x[b] for the rows of this warp. Rows go round the blocks first, then round the
    // warps of a block. input() fills x. It runs after the loads of the first rows have started.
    template <int N, int K, typename Input, typename Store>
    __device__ void rows(const __half* W, Input input, Store store) {
        constexpr int C = K / 256, R = K >= 2048 ? 2 : K >= 1024 ? 4 : 5;
        const int units = blocks * WARPS;
        for (int first = warp * blocks + block, round = 0; round == 0 || first < N; first += R * units, ++round) {
            uint4 w[R][C];
            #pragma unroll
            for (int n = 0; n < R; ++n) {
                const int row = first + n * units;
                if (row < N) {
                    #pragma unroll
                    for (int c = 0; c < C; ++c) w[n][c] = tf_ld_cs_u4(W + (size_t)row * K + c * 256 + lane * 8);
                }
            }
            if (round == 0) input();
            #pragma unroll
            for (int n = 0; n < R; ++n) {
                const int row = first + n * units;
                if (row >= N) break;
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < C; ++c) {
                        const float4* from = reinterpret_cast<const float4*>(x[b] + c * 256 + lane * 8);
                        v += tf_dot4(tsf_unpack_h4(make_uint2(w[n][c].x, w[n][c].y)), from[0]) +
                             tf_dot4(tsf_unpack_h4(make_uint2(w[n][c].z, w[n][c].w)), from[1]);
                    }
                    v = tsf_warp_sum(v);
                    if (lane == 0) store(b, row, v);
                }
            }
        }
        __syncthreads();  // x may change from here on
    }

    // One step: a product whose result goes to every block.
    template <int N, int K, bool Relu, typename Input>
    __device__ void product(const __half* W, const float* bias, Input input) {
        rows<N, K>(W, [&]() { input(); ++step; }, [&](int b, int row, float v) {
            if (bias) v += bias[row];
            put(b * N + row, Relu ? fmaxf(v, 0.0f) : v);
        });
    }

    // x = the last result
    template <int N>
    __device__ void take() {
        constexpr int C = (N / 2 + T - 1) / T;
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float2 v[C];
            get(v, b * (N / 2) + tid, (b + 1) * (N / 2));
            #pragma unroll
            for (int c = 0; c < C; ++c)
                if (tid + c * T < N / 2) reinterpret_cast<float2*>(x[b])[tid + c * T] = v[c];
        }
        __syncthreads();
    }

    // res += the last result and x = RMSNorm(res). At the start, res is the start embedding.
    __device__ void add_norm(const float* ln, bool start = false) {
        constexpr int C = (D / 2 + T - 1) / T;
        float2 scale[C], v[B][C];
        #pragma unroll
        for (int c = 0; c < C; ++c)
            if (tid + c * T < D / 2) scale[c] = reinterpret_cast<const float2*>(ln)[tid + c * T];
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            if (!start) get(v[b], b * (D / 2) + tid, (b + 1) * (D / 2));
            float total = 0.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                const int i = tid + c * T;
                if (i >= D / 2) break;
                float2& kept = reinterpret_cast<float2*>(res[b])[i];
                v[b][c] = start ? reinterpret_cast<const float2*>(a.start)[i]
                                : make_float2(kept.x + v[b][c].x, kept.y + v[b][c].y);
                kept = v[b][c];
                total += v[b][c].x * v[b][c].x + v[b][c].y * v[b][c].y;
            }
            total = tsf_warp_sum(total);
            if (lane == 0) part[b][warp] = total;
        }
        __syncthreads();
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) total += part[b][w];
            const float inv = rsqrtf(total / (float)D + a.eps);
            #pragma unroll
            for (int c = 0; c < C; ++c)
                if (tid + c * T < D / 2)
                    reinterpret_cast<float2*>(x[b])[tid + c * T] =
                        make_float2(v[b][c].x * inv * scale[c].x, v[b][c].y * inv * scale[c].y);
        }
        __syncthreads();
    }

    // One step: one block per head and series. A lane holds eight columns, a warp four encoder rows.
    __device__ void attention(int layer) {
        // Loads all heads of q, see buffer(). A block without a head writes nothing here, so it must not read q.
        if (block < B * H) take<D>();
        const int col = (lane & 7) * 8, stride = a.count * 2 * D;
        for (int item = block; item < B * H; item += blocks) {
            const int b = item / H, h = item % H;
            const __half* k = a.kv + (size_t)b * a.S * stride + layer * 2 * D + h * 64 + col;
            const unsigned char* mask = a.mask + (size_t)b * a.S;
            const float4* q = reinterpret_cast<const float4*>(x[b] + h * 64 + col);
            const float4 q0 = q[0], q1 = q[1];
            const int s0 = warp * 4 + (lane >> 3);
            for (int s = s0; s < a.S; s += WARPS * 4) {
                const uint4 v = tf_ld_cs_u4(k + (size_t)s * stride);
                float dot = tf_dot4(tsf_unpack_h4(make_uint2(v.x, v.y)), q0) +
                            tf_dot4(tsf_unpack_h4(make_uint2(v.z, v.w)), q1);
                // Rows past the end drop out of the loop, so only the lanes of one row add up.
                const unsigned int group = 0xffu << (lane & 24);
                dot += __shfl_xor_sync(group, dot, 1);
                dot += __shfl_xor_sync(group, dot, 2);
                dot += __shfl_xor_sync(group, dot, 4);
                if ((lane & 7) == 0) score[s] = mask[s] ? dot : -INFINITY;
            }
            __syncthreads();
            float high = -INFINITY;
            for (int s = tid; s < a.S; s += T) high = fmaxf(high, score[s]);
            high = tf_warp_max(high);
            if (lane == 0) part[0][warp] = high;
            __syncthreads();
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) high = fmaxf(high, part[0][w]);
            __syncthreads();
            float total = 0.0f;
            for (int s = tid; s < a.S; s += T) {
                const float p = score[s] == -INFINITY ? 0.0f : tf_expf(score[s] - high);
                score[s] = p;
                total += p;
            }
            total = tsf_warp_sum(total);
            if (lane == 0) part[0][warp] = total;
            __syncthreads();
            float acc[8] = {};
            for (int s = s0; s < a.S; s += WARPS * 4) {
                const uint4 v = tf_ld_cs_u4(k + (size_t)s * stride + D);
                const float4 lo = tsf_unpack_h4(make_uint2(v.x, v.y)), hi = tsf_unpack_h4(make_uint2(v.z, v.w));
                const float p = score[s];
                acc[0] = fmaf(p, lo.x, acc[0]); acc[1] = fmaf(p, lo.y, acc[1]);
                acc[2] = fmaf(p, lo.z, acc[2]); acc[3] = fmaf(p, lo.w, acc[3]);
                acc[4] = fmaf(p, hi.x, acc[4]); acc[5] = fmaf(p, hi.y, acc[5]);
                acc[6] = fmaf(p, hi.z, acc[6]); acc[7] = fmaf(p, hi.w, acc[7]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
                acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 16);
                if (lane < 8) sum[warp][col + i] = acc[i];
            }
            __syncthreads();
            if (tid < 64) {
                float v = 0.0f, all = 0.0f;
                #pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    v += sum[w][tid];
                    all += part[0][w];
                }
                ++step;
                put(item * 64 + tid, all > 0.0f ? v / all : 0.0f);
                --step;
            }
            __syncthreads();
        }
        ++step;
    }

    __device__ void run() {
        const float* ln = a.first_ln;
        for (int l = 0; l < a.count; ++l) {
            const TsDecoderLayer layer = a.layers[l];
            product<D, D, false>(layer.vo_w, nullptr, [&]() { add_norm(ln, l == 0); });
            product<D, D, false>(layer.q_w, nullptr, [&]() { add_norm(layer.ca_ln); });
            attention(l);
            product<D, D, false>(layer.o_w, nullptr, [&]() { take<D>(); });
            product<FF, D, true>(layer.wi_w, nullptr, [&]() { add_norm(layer.ff_ln); });
            product<D, FF, false>(layer.wo_w, nullptr, [&]() { take<FF>(); });
            ln = layer.next_ln;
        }
        // out = res_w . x + out_w . relu(hid_w . x + hid_b)
        product<FF, D, true>(a.hid_w, a.hid_b, [&]() { add_norm(ln); });
        float* out = a.out;
        rows<OUT, D>(a.res_w, []() {}, [=](int b, int row, float v) { out[b * OUT + row] = v; });
        rows<OUT, FF>(a.out_w, [&]() { take<FF>(); }, [=](int b, int row, float v) { out[b * OUT + row] += v; });
        // The last block to finish moves the counter on. No block of this run reads it any more.
        if (tid == 0 && atomicAdd(a.counter + 1, 1u) == (unsigned int)blocks - 1) {
            a.counter[0] = step;
            a.counter[1] = 0;
        }
    }
};

#define TSF_DECODER_OF(n) TSF_DECODER(n)
#define TSF_DECODER(n) \
extern "C" __global__ __launch_bounds__(256) void ts_cb_decoder_##n(TsDecoderArgs args) { \
    __shared__ __align__(16) float x[n][TSF_DEC_FF], res[n][TSF_DEC_D]; \
    __shared__ float part[n][8], score[TSF_DEC_ROWS], sum[8][64]; \
    TsDecoder<n>{args, x, res, part, score, sum}.run(); \
}
TSF_DECODER_OF(TSF_DEC_B)
#endif

#if !defined(TSF_DEC_B) && !defined(PTW_D)

// =========================================================================
// 9. Chronos-Bolt: Output Bias + Linear Inverse InstanceNorm -> [B, Q, H_out]
//    Grid: (ceil(pred_len / 32), ceil(Q / 8), B_bucket), Block: (32, 8, 1)
// =========================================================================
extern "C" __global__ void ts_cb_unscale_f32(
    const float* __restrict__ q_raw,      // [B_bucket, Q * pred_len] fp32
    const float* __restrict__ out_comb_b, // [Q * pred_len] fp32
    const float2* __restrict__ loc_scale, // [B_bucket]
    float* __restrict__ out_quantiles,    // [B_actual, Q, H_out] fp32
    const TsChronosBoltDynParams* __restrict__ dyn,
    int Q, int pred_len)
{
    int h = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int q = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int b = (int)blockIdx.z;
    int H_out = dyn->H_out;
    if (h >= H_out || q >= Q || b >= dyn->B_actual) return;

    int idx = q * pred_len + h;
    float v = q_raw[(size_t)b * (size_t)(Q * pred_len) + (size_t)idx] + out_comb_b[idx];
    float2 ls = loc_scale[b];
    out_quantiles[((size_t)b * (size_t)Q + (size_t)q) * (size_t)H_out + (size_t)h] = v * ls.y + ls.x;
}

// =========================================================================
// 10. PatchTST: Exact Std-Scaler (RevIN) + NaN/Mask Guard + [B,L,C]->[B*C,L]
//     Grid: (B_bucket * C, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void ts_pt_revin_stats_f32(
    const float* __restrict__ past_values,       // [B_actual, L, C] fp32
    const unsigned char* __restrict__ obs_mask,  // optional [B_actual, L, C] u8
    float* __restrict__ scaled_bc,               // [B_bucket * C, L] fp32
    float2* __restrict__ loc_scale_out,          // [B_bucket * C] (loc, scale)
    const TsPatchTstDynParams* __restrict__ dyn,
    int B_bucket, int L, int C, float min_scale)
{
    int bc = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (bc >= B_bucket * C) return;

    int b = bc / C;
    int c = bc - b * C;
    float* dst = scaled_bc + (size_t)bc * (size_t)L;

    if (b >= dyn->B_actual) {
        for (int t = tid; t < L; t += tpg) dst[t] = 0.0f;
        if (tid == 0) loc_scale_out[bc] = make_float2(0.0f, 1.0f);
        return;
    }

    int has_mask = dyn->has_obs_mask;
    size_t b_off = (size_t)b * (size_t)L * (size_t)C + (size_t)c;

    // Pass 1: masked mean (loc)
    float l_sum = 0.0f;
    unsigned int l_cnt = 0;
    for (int t = tid; t < L; t += tpg) {
        size_t off = b_off + (size_t)t * (size_t)C;
        float raw = past_values[off];
        bool obs = !isnan(raw) && (!has_mask || obs_mask[off] != 0);
        if (obs) {
            l_sum += raw;
            l_cnt += 1;
        }
    }

    __shared__ float s_sum1[16];
    __shared__ unsigned int s_cnt1[16];
    __shared__ float s_var[16];
    __shared__ float s_loc;
    __shared__ float s_scale;

    l_sum = tsf_warp_sum(l_sum);
    l_cnt = tsf_warp_sum_u32(l_cnt);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        s_sum1[wid] = l_sum;
        s_cnt1[wid] = l_cnt;
    }
    __syncthreads();

    int nwarps = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        unsigned int tc = 0;
        for (int j = 0; j < nwarps; ++j) {
            ts += s_sum1[j];
            tc += s_cnt1[j];
        }
        float denom = (tc > 0) ? (float)tc : 1.0f;
        s_loc = ts / denom;
        s_cnt1[0] = tc;
    }
    __syncthreads();

    float loc = s_loc;
    float v_sum = 0.0f;
    for (int t = tid; t < L; t += tpg) {
        size_t off = b_off + (size_t)t * (size_t)C;
        float raw = past_values[off];
        bool obs = !isnan(raw) && (!has_mask || obs_mask[off] != 0);
        if (obs) {
            float d = raw - loc;
            v_sum += d * d;
        }
    }
    v_sum = tsf_warp_sum(v_sum);
    if (lane == 0) s_var[wid] = v_sum;
    __syncthreads();

    if (tid == 0) {
        float tv = 0.0f;
        for (int j = 0; j < nwarps; ++j) tv += s_var[j];
        float denom = (s_cnt1[0] > 0) ? (float)s_cnt1[0] : 1.0f;
        float sc = sqrtf(tv / denom + min_scale);
        s_scale = sc;
        loc_scale_out[bc] = make_float2(loc, sc);
    }
    __syncthreads();

    float inv_scale = 1.0f / s_scale;
    for (int t = tid; t < L; t += tpg) {
        size_t off = b_off + (size_t)t * (size_t)C;
        float raw = past_values[off];
        float val = isnan(raw) ? 0.0f : raw;
        dst[t] = (val - loc) * inv_scale;
    }
}

// =========================================================================
// 11. PatchTST: Fused Patchify (seq_start) + Linear(P->D) + CLS + PosEnc
//     + Optional Layer-0 Pre-BN1 affine (applied in FP32 before FP16 round!)
//     Grid: (S_seq, B_bucket * C, 1), Block: (128, 1, 1)
// =========================================================================
extern "C" __global__ void ts_pt_patch_embed_pos(
    const float* __restrict__ scaled_bc, // [B_bucket * C, L] fp32
    const float* __restrict__ embed_w,   // [D, P_len] fp32
    const float* __restrict__ pos_table, // [S_seq, D] fp32 (row0=cls+pos0, row>=1=emb_b+pos)
    const float* __restrict__ bn_scale,  // optional [D] fp32 (L0 norm1_scale)
    const float* __restrict__ bn_shift,  // optional [D] fp32 (L0 norm1_shift)
    float* __restrict__ res_out,         // [B_bucket * C * S_seq, D] fp32
    PtScalar* __restrict__ x_h_out,      // [B_bucket * C * S_seq, D] projection
    int BC, int L, int P_len, int P_stride, int seq_start, int S_seq, int D, int use_cls)
{
    int s = (int)blockIdx.x;
    int bc = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    int tpg = (int)blockDim.x;
    if (s >= S_seq || bc >= BC) return;

    size_t out_row = (size_t)bc * (size_t)S_seq + (size_t)s;
    float* r_dst = res_out + out_row * (size_t)D;
    PtScalar* h_dst = x_h_out + out_row * (size_t)D;
    const float* p_row = pos_table + (size_t)s * (size_t)D;

    if (use_cls != 0 && s == 0) {
        for (int d = tid; d < D; d += tpg) {
            float v = p_row[d];
            r_dst[d] = v;
            float vh = bn_scale ? fmaf(v, bn_scale[d], bn_shift[d]) : v;
            h_dst[d] = pt_store(vh);
        }
        return;
    }

    __shared__ float s_patch[64];
    int p_idx = s - (use_cls != 0 ? 1 : 0);
    int t0 = seq_start + p_idx * P_stride;
    const float* src = scaled_bc + (size_t)bc * (size_t)L + t0;
    for (int k = tid; k < P_len; k += tpg) {
        s_patch[k] = src[k];
    }
    __syncthreads();

    for (int d = tid; d < D; d += tpg) {
        const float* w_row = embed_w + (size_t)d * (size_t)P_len;
        float acc = p_row[d];
        for (int k = 0; k < P_len; ++k) {
            acc = fmaf(s_patch[k], w_row[k], acc);
        }
        r_dst[d] = acc;
        float vh = bn_scale ? fmaf(acc, bn_scale[d], bn_shift[d]) : acc;
        h_dst[d] = pt_store(vh);
    }
}

// =========================================================================
// 12a. PatchTST: Dedicated Dh=8 Fused MHA (scalar fallback for sm < 75)
//      Supports optional qkv_b (nullptr when bias already fused in QKV GEMM)
//      Grid: (ceil(S_q / 64), H, BC), Block: (64, 1, 1)
// =========================================================================
extern "C" __global__ void ts_pt_mha_hd8_f16(
    const __half* __restrict__ QKV,   // [BC * S_kv, 3 * D] fp16
    const float* __restrict__ qkv_b,  // optional [3 * D] fp32
    __half* __restrict__ Out,         // [BC * S_q, D] fp16
    int BC, int S_q, int S_kv, int H)
{
    int q0 = (int)blockIdx.x * 64;
    int h = (int)blockIdx.y;
    int bc = (int)blockIdx.z;
    if (bc >= BC || h >= H || q0 >= S_q) return;

    int tid = (int)threadIdx.x; // 0..63
    int D = H * 8;
    int stride_qkv = 3 * D;
    int h_off = h * 8;

    __shared__ float sK[64][9];
    __shared__ float sV[64][9];
    __shared__ float sBq[8];
    __shared__ float sBk[8];
    __shared__ float sBv[8];

    if (tid < 8) {
        sBq[tid] = qkv_b ? qkv_b[h_off + tid] : 0.0f;
        sBk[tid] = qkv_b ? qkv_b[D + h_off + tid] : 0.0f;
        sBv[tid] = qkv_b ? qkv_b[2 * D + h_off + tid] : 0.0f;
    }
    __syncthreads();

    // 1/sqrt(8) * log2(e)
    constexpr float SCALE_LOG2E = 0.5100697254068757f;

    int qr = q0 + tid;
    size_t bc_qkv_base = (size_t)bc * (size_t)S_kv * (size_t)stride_qkv;
    float qv0 = 0.0f, qv1 = 0.0f, qv2 = 0.0f, qv3 = 0.0f;
    float qv4 = 0.0f, qv5 = 0.0f, qv6 = 0.0f, qv7 = 0.0f;
    if (qr < S_q) {
        uint4 raw_q = *reinterpret_cast<const uint4*>(
            QKV + bc_qkv_base + (size_t)qr * (size_t)stride_qkv + h_off);
        float4 qa = tsf_unpack_h4(make_uint2(raw_q.x, raw_q.y));
        float4 qb = tsf_unpack_h4(make_uint2(raw_q.z, raw_q.w));
        qv0 = (qa.x + sBq[0]) * SCALE_LOG2E;
        qv1 = (qa.y + sBq[1]) * SCALE_LOG2E;
        qv2 = (qa.z + sBq[2]) * SCALE_LOG2E;
        qv3 = (qa.w + sBq[3]) * SCALE_LOG2E;
        qv4 = (qb.x + sBq[4]) * SCALE_LOG2E;
        qv5 = (qb.y + sBq[5]) * SCALE_LOG2E;
        qv6 = (qb.z + sBq[6]) * SCALE_LOG2E;
        qv7 = (qb.w + sBq[7]) * SCALE_LOG2E;
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int k0 = 0; k0 < S_kv; k0 += 64) {
        int k_cnt = min(64, S_kv - k0);
        if (tid < k_cnt) {
            size_t row_off = bc_qkv_base + (size_t)(k0 + tid) * (size_t)stride_qkv + h_off;
            uint4 rk = *reinterpret_cast<const uint4*>(QKV + row_off + D);
            uint4 rv = *reinterpret_cast<const uint4*>(QKV + row_off + 2 * D);
            float4 ka = tsf_unpack_h4(make_uint2(rk.x, rk.y));
            float4 kb = tsf_unpack_h4(make_uint2(rk.z, rk.w));
            float4 va = tsf_unpack_h4(make_uint2(rv.x, rv.y));
            float4 vb = tsf_unpack_h4(make_uint2(rv.z, rv.w));
            sK[tid][0] = ka.x + sBk[0]; sK[tid][1] = ka.y + sBk[1];
            sK[tid][2] = ka.z + sBk[2]; sK[tid][3] = ka.w + sBk[3];
            sK[tid][4] = kb.x + sBk[4]; sK[tid][5] = kb.y + sBk[5];
            sK[tid][6] = kb.z + sBk[6]; sK[tid][7] = kb.w + sBk[7];
            sV[tid][0] = va.x + sBv[0]; sV[tid][1] = va.y + sBv[1];
            sV[tid][2] = va.z + sBv[2]; sV[tid][3] = va.w + sBv[3];
            sV[tid][4] = vb.x + sBv[4]; sV[tid][5] = vb.y + sBv[5];
            sV[tid][6] = vb.z + sBv[6]; sV[tid][7] = vb.w + sBv[7];
        }
        __syncthreads();

        if (qr < S_q) {
            for (int k = 0; k < k_cnt; ++k) {
                float dot = qv0 * sK[k][0] + qv1 * sK[k][1] + qv2 * sK[k][2] + qv3 * sK[k][3]
                          + qv4 * sK[k][4] + qv5 * sK[k][5] + qv6 * sK[k][6] + qv7 * sK[k][7];
                if (m_i == -INFINITY) {
                    m_i = dot;
                    l_i = 1.0f;
                    o0 = sV[k][0]; o1 = sV[k][1]; o2 = sV[k][2]; o3 = sV[k][3];
                    o4 = sV[k][4]; o5 = sV[k][5]; o6 = sV[k][6]; o7 = sV[k][7];
                } else if (dot > m_i) {
                    float a = tf_ex2_ftz(fmaxf(m_i - dot, -115.0f));
                    l_i = fmaf(l_i, a, 1.0f);
                    o0 = fmaf(o0, a, sV[k][0]); o1 = fmaf(o1, a, sV[k][1]);
                    o2 = fmaf(o2, a, sV[k][2]); o3 = fmaf(o3, a, sV[k][3]);
                    o4 = fmaf(o4, a, sV[k][4]); o5 = fmaf(o5, a, sV[k][5]);
                    o6 = fmaf(o6, a, sV[k][6]); o7 = fmaf(o7, a, sV[k][7]);
                    m_i = dot;
                } else {
                    float w = tf_ex2_ftz(fmaxf(dot - m_i, -115.0f));
                    l_i += w;
                    o0 = fmaf(w, sV[k][0], o0); o1 = fmaf(w, sV[k][1], o1);
                    o2 = fmaf(w, sV[k][2], o2); o3 = fmaf(w, sV[k][3], o3);
                    o4 = fmaf(w, sV[k][4], o4); o5 = fmaf(w, sV[k][5], o5);
                    o6 = fmaf(w, sV[k][6], o6); o7 = fmaf(w, sV[k][7], o7);
                }
            }
        }
        __syncthreads();
    }

    if (qr < S_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        uint4 out_v;
        out_v.x = tsf_pack_f2_h2(o0 * inv_l, o1 * inv_l);
        out_v.y = tsf_pack_f2_h2(o2 * inv_l, o3 * inv_l);
        out_v.z = tsf_pack_f2_h2(o4 * inv_l, o5 * inv_l);
        out_v.w = tsf_pack_f2_h2(o6 * inv_l, o7 * inv_l);
        *reinterpret_cast<uint4*>(
            Out + ((size_t)bc * (size_t)S_q + (size_t)qr) * (size_t)D + h_off) = out_v;
    }
}

// =========================================================================
// 12a-mma. PatchTST: Tensor Core Dh=8 FlashAttention-2 (sm_75+ Turing/Ampere+)
//          Native mma.sync.m16n8k8 (exact K=8 == Dh!) for Q@K^T and
//          ldmatrix.x2.trans + m16n8k16_compat for P@V. 2 KB SMEM, 0 bank conflicts,
//          tile-wise exact softmax (zero per-key branch divergence / rescaling).
//          Grid: (ceil(S_q / 64), H, BC), Block: (128, 1, 1) -> 4 warps = 64 queries
// =========================================================================
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
__device__ __forceinline__ void tsf_mma_m16n8k8_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

extern "C" __global__ void ts_pt_mha_hd8_mma_f16(
    const __half* __restrict__ QKV,   // [BC * S_kv, 3 * D] fp16
    const float* __restrict__ qkv_b,  // optional [3 * D] fp32 (nullptr when fused in QKV GEMM)
    __half* __restrict__ Out,         // [BC * S_q, D] fp16
    int BC, int S_q, int S_kv, int H)
{
    const int q0 = (int)blockIdx.x * 64;
    const int h  = (int)blockIdx.y;
    const int bc = (int)blockIdx.z;
    if (bc >= BC || h >= H || q0 >= S_q) return;

    const int tid   = (int)threadIdx.x; // 0..127
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane >> 2;        // 0..7
    const int t_grp = lane & 3;         // 0..3
    const int c2    = t_grp << 1;       // 0, 2, 4, 6
    const int D = H * 8;
    const int stride_qkv = 3 * D;
    const int h_off = h * 8;
    const size_t bc_qkv_base = (size_t)bc * (size_t)S_kv * (size_t)stride_qkv;

    __shared__ __align__(16) __half sK[64 * 8];
    __shared__ __align__(16) __half sV[64 * 8];
    __shared__ float sBk[8];
    __shared__ float sBv[8];

    if (qkv_b && tid < 8) {
        sBk[tid] = qkv_b[D + h_off + tid];
        sBv[tid] = qkv_b[2 * D + h_off + tid];
    }
    if (qkv_b) __syncthreads();

    const int gq0 = q0 + warp * 16 + grp;
    const int gq1 = gq0 + 8;
    uint32_t q_reg0 = 0u, q_reg1 = 0u;
    if (gq0 < S_q) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(
            QKV + bc_qkv_base + (size_t)gq0 * (size_t)stride_qkv + h_off + c2);
        if (qkv_b) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
            raw = tf_pack_f32x2_to_f16x2(f.x + qkv_b[h_off + c2], f.y + qkv_b[h_off + c2 + 1]);
        }
        q_reg0 = raw;
    }
    if (gq1 < S_q) {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(
            QKV + bc_qkv_base + (size_t)gq1 * (size_t)stride_qkv + h_off + c2);
        if (qkv_b) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
            raw = tf_pack_f32x2_to_f16x2(f.x + qkv_b[h_off + c2], f.y + qkv_b[h_off + c2 + 1]);
        }
        q_reg1 = raw;
    }

    constexpr float SCALE_LOG2E = 0.5100697254068757f; // rsqrt(8) * log2(e)
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    const int is_v = tid >> 6;
    const int kv_r = tid & 63;
    const int v_ld_row = lane & 15;

    for (int k0 = 0; k0 < S_kv; k0 += 64) {
        const int gk = k0 + kv_r;
        uint4* kv_dst = reinterpret_cast<uint4*>((is_v ? sV : sK) + kv_r * 8);
        if (gk < S_kv) {
            uint4 raw = *reinterpret_cast<const uint4*>(
                QKV + bc_qkv_base + (size_t)gk * (size_t)stride_qkv + (is_v ? (2 * D) : D) + h_off);
            if (qkv_b) {
                const float* sb = is_v ? sBv : sBk;
                float4 a = tsf_unpack_h4(make_uint2(raw.x, raw.y));
                float4 b = tsf_unpack_h4(make_uint2(raw.z, raw.w));
                raw.x = tf_pack_f32x2_to_f16x2(a.x + sb[0], a.y + sb[1]);
                raw.y = tf_pack_f32x2_to_f16x2(a.z + sb[2], a.w + sb[3]);
                raw.z = tf_pack_f32x2_to_f16x2(b.x + sb[4], b.y + sb[5]);
                raw.w = tf_pack_f32x2_to_f16x2(b.z + sb[6], b.w + sb[7]);
            }
            *kv_dst = raw;
        } else {
            *kv_dst = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s_acc[8][4];
        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(sK + (nt * 8 + grp) * 8 + c2);
            tsf_mma_m16n8k8_f16_f32(
                s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                q_reg0, q_reg1, kb0, 0.0f, 0.0f, 0.0f, 0.0f);
            const int gk0 = k0 + nt * 8 + c2;
            const int gk1 = gk0 + 1;
            if (gk0 >= S_kv) { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (gk1 >= S_kv) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (m0 == -INFINITY) {
            m0 = mb0; l0 = 0.0f;
        } else if (mb0 > m0) {
            const float a0 = tf_ex2_ftz(fmaxf((m0 - mb0) * SCALE_LOG2E, -115.0f));
            o0 *= a0; o1 *= a0; l0 *= a0; m0 = mb0;
        }
        if (m1 == -INFINITY) {
            m1 = mb1; l1 = 0.0f;
        } else if (mb1 > m1) {
            const float a1 = tf_ex2_ftz(fmaxf((m1 - mb1) * SCALE_LOG2E, -115.0f));
            o2 *= a1; o3 *= a1; l1 *= a1; m1 = mb1;
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[4][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int gk0 = k0 + nt * 8 + c2;
            const int gk1 = gk0 + 1;
            const float p0 = (gk0 < S_kv && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf((s_acc[nt][0] - m0) * SCALE_LOG2E, -115.0f)) : 0.0f;
            const float p1 = (gk1 < S_kv && m0 > -INFINITY) ? tf_ex2_ftz(fmaxf((s_acc[nt][1] - m0) * SCALE_LOG2E, -115.0f)) : 0.0f;
            const float p2 = (gk0 < S_kv && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf((s_acc[nt][2] - m1) * SCALE_LOG2E, -115.0f)) : 0.0f;
            const float p3 = (gk1 < S_kv && m1 > -INFINITY) ? tf_ex2_ftz(fmaxf((s_acc[nt][3] - m1) * SCALE_LOG2E, -115.0f)) : 0.0f;
            lb0 += p0 + p1;
            lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t vb0, vb1;
            tf_ldmatrix_x2_trans(vb0, vb1, sV + (kk * 16 + v_ld_row) * 8);
            tf_mma_m16n8k16_f16_f32_compat(
                o0, o1, o2, o3,
                p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                vb0, vb1,
                o0, o1, o2, o3);
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (gq0 < S_q) {
        *reinterpret_cast<uint32_t*>(
            Out + ((size_t)bc * (size_t)S_q + (size_t)gq0) * (size_t)D + h_off + c2)
            = tf_pack_f32x2_to_f16x2(o0 * inv0, o1 * inv0);
    }
    if (gq1 < S_q) {
        *reinterpret_cast<uint32_t*>(
            Out + ((size_t)bc * (size_t)S_q + (size_t)gq1) * (size_t)D + h_off + c2)
            = tf_pack_f32x2_to_f16x2(o2 * inv1, o3 * inv1);
    }
}
#endif

// =========================================================================
// 12b. PatchTST: General Warp-Per-Query MHA Fallback (any Dh <= 64)
//      Grid: (ceil(S_q / 4), H, BC), Block: (128, 1, 1) -> 4 warps = 4 queries
// =========================================================================
extern "C" __global__ void ts_pt_mha_warp(
    const PtScalar* __restrict__ QKV,   // [BC * S_kv, 3 * D] projection
    const float* __restrict__ qkv_b,  // [3 * D] fp32
    PtScalar* __restrict__ Out,         // [BC * S_q, D] projection
    int BC, int S_q, int S_kv, int H, int Dh)
{
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int qr = (int)blockIdx.x * 4 + wid;
    int h = (int)blockIdx.y;
    int bc = (int)blockIdx.z;
    if (bc >= BC || h >= H || qr >= S_q) return;

    int D = H * Dh;
    int stride_qkv = 3 * D;
    int h_off = h * Dh;
    size_t bc_qkv_base = (size_t)bc * (size_t)S_kv * (size_t)stride_qkv;
    float scale = rsqrtf((float)Dh);

    int d0 = lane;
    int d1 = lane + 32;
    bool ok0 = (d0 < Dh);
    bool ok1 = (d1 < Dh);

    size_t q_row = bc_qkv_base + (size_t)qr * (size_t)stride_qkv + h_off;
    float q0 = ok0 ? ((pt_load(QKV[q_row + d0]) + (qkv_b ? qkv_b[h_off + d0] : 0.0f)) * scale) : 0.0f;
    float q1 = ok1 ? ((pt_load(QKV[q_row + d1]) + (qkv_b ? qkv_b[h_off + d1] : 0.0f)) * scale) : 0.0f;

    float bk0 = (ok0 && qkv_b) ? qkv_b[D + h_off + d0] : 0.0f;
    float bk1 = (ok1 && qkv_b) ? qkv_b[D + h_off + d1] : 0.0f;
    float bv0 = (ok0 && qkv_b) ? qkv_b[2 * D + h_off + d0] : 0.0f;
    float bv1 = (ok1 && qkv_b) ? qkv_b[2 * D + h_off + d1] : 0.0f;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int k = 0; k < S_kv; ++k) {
        size_t k_row = bc_qkv_base + (size_t)k * (size_t)stride_qkv + h_off;
        float k0 = ok0 ? (pt_load(QKV[k_row + D + d0]) + bk0) : 0.0f;
        float k1 = ok1 ? (pt_load(QKV[k_row + D + d1]) + bk1) : 0.0f;
        float v0 = ok0 ? (pt_load(QKV[k_row + 2 * D + d0]) + bv0) : 0.0f;
        float v1 = ok1 ? (pt_load(QKV[k_row + 2 * D + d1]) + bv1) : 0.0f;

        float score = tsf_warp_sum(fmaf(q0, k0, q1 * k1));
        if (m_i == -INFINITY) {
            m_i = score;
            l_i = 1.0f;
            o0 = v0; o1 = v1;
        } else if (score > m_i) {
            float a = tf_expf(m_i - score);
            l_i = fmaf(l_i, a, 1.0f);
            o0 = fmaf(o0, a, v0);
            o1 = fmaf(o1, a, v1);
            m_i = score;
        } else {
            float w = tf_expf(score - m_i);
            l_i += w;
            o0 = fmaf(w, v0, o0);
            o1 = fmaf(w, v1, o1);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t out_row = ((size_t)bc * (size_t)S_q + (size_t)qr) * (size_t)D + h_off;
    if (ok0) Out[out_row + d0] = pt_store(o0 * inv_l);
    if (ok1) Out[out_row + d1] = pt_store(o1 * inv_l);
}

// =========================================================================
// 13. PatchTST: Residual Add + Bias (fp32 += projection + fp32) -> res_out &
//     optional fused Pre-BN affine (x_h = pt_store(res * bn_scale + bn_shift))
//     Supports strided CLS slice via res_row_step (1 normally, S_seq for CLS)
//     Grid: (((D/4) + 63)/64, (M_out + 3)/4, 1), Block: (64, 4, 1)
// =========================================================================
extern "C" __global__ void ts_pt_res_add_bias(
    const float* __restrict__ res_in,    // [M_in, D] fp32
    const PtScalar* __restrict__ delt,   // [M_out, D] projection
    const float* __restrict__ bias,      // [D] fp32
    const float* __restrict__ bn_scale,  // optional [D] fp32 (next norm_scale)
    const float* __restrict__ bn_shift,  // optional [D] fp32 (next norm_shift)
    float* __restrict__ res_out,         // [M_out, D] fp32 (may alias res_in when step==1)
    PtScalar* __restrict__ x_h_out,      // [M_out, D] projection
    int M_out, int D, int res_row_step)
{
    int c4 = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 4;
    int m = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (c4 >= D || m >= M_out) return;

    int D4 = D >> 2;
    int col4 = c4 >> 2;
    size_t src_row = (size_t)m * (size_t)res_row_step;
    float4 rv = (reinterpret_cast<const float4*>(res_in) + src_row * (size_t)D4)[col4];
    float4 dv = pt_load4((reinterpret_cast<const PtVector*>(delt) + (size_t)m * (size_t)D4)[col4]);
    float4 bv = reinterpret_cast<const float4*>(bias)[col4];
    float4 v = make_float4(rv.x + dv.x + bv.x, rv.y + dv.y + bv.y, rv.z + dv.z + bv.z, rv.w + dv.w + bv.w);
    (reinterpret_cast<float4*>(res_out) + (size_t)m * (size_t)D4)[col4] = v;
    float4 vh = v;
    if (bn_scale) {
        float4 sv = reinterpret_cast<const float4*>(bn_scale)[col4];
        float4 hv = reinterpret_cast<const float4*>(bn_shift)[col4];
        vh = make_float4(fmaf(v.x, sv.x, hv.x), fmaf(v.y, sv.y, hv.y), fmaf(v.z, sv.z, hv.z), fmaf(v.w, sv.w, hv.w));
    }
    (reinterpret_cast<PtVector*>(x_h_out) + (size_t)m * (size_t)D4)[col4] = pt_store4(vh);
}

// =========================================================================
// 14. PatchTST: Output Bias + Inverse RevIN + Transpose [B*C, H] -> [B, H, C]
//     Grid: (ceil(pred_len / 32), C, B_bucket), Block: (32, 1, 1)
// =========================================================================
extern "C" __global__ void ts_pt_unscale_transpose_f32(
    const float* __restrict__ y_raw,      // [B_bucket * C, pred_len] fp32
    const float* __restrict__ head_b,     // [pred_len] fp32
    const float2* __restrict__ loc_scale, // [B_bucket * C]
    float* __restrict__ out_pred,         // [B_actual, pred_len, C] fp32
    const TsPatchTstDynParams* __restrict__ dyn,
    int C, int pred_len)
{
    int t = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int c = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (b >= dyn->B_actual || c >= C || t >= pred_len) return;

    int bc = b * C + c;
    float v = y_raw[(size_t)bc * (size_t)pred_len + (size_t)t] + head_b[t];
    float2 ls = loc_scale[bc];
    out_pred[((size_t)b * (size_t)pred_len + (size_t)t) * (size_t)C + (size_t)c] = v * ls.y + ls.x;
}

// =========================================================================
// 15. PatchTST Init Helpers (executed once during engine create)
//     a) Fold emb_b + cls_token + pos_enc -> pos_table [seq_len, D]
//     b) Fold static affine (scale, shift) from BatchNorm1d into Linear(W, b)
// =========================================================================
extern "C" __global__ void ts_pt_build_pos_table_f32(
    const float* __restrict__ emb_b,     // [D] fp32
    const float* __restrict__ cls_token, // [D] fp32
    const float* __restrict__ pos_enc,   // [S_seq, D] fp32
    float* __restrict__ pos_table,       // [S_seq, D] fp32
    int S_seq, int D, int use_cls)
{
    int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int s = (int)blockIdx.y;
    if (d >= D || s >= S_seq) return;
    float base = (use_cls != 0 && s == 0) ? cls_token[d] : emb_b[d];
    pos_table[(size_t)s * (size_t)D + (size_t)d] = base + pos_enc[(size_t)s * (size_t)D + (size_t)d];
}

extern "C" __global__ void ts_pt_fold_affine_linear(
    const PtScalar* __restrict__ W_in,  // [N, K] projection
    const float* __restrict__ b_in,   // optional [N] fp32 (or nullptr)
    const float* __restrict__ scale,  // [K] fp32
    const float* __restrict__ shift,  // [K] fp32
    PtScalar* __restrict__ W_out,       // [N, K] projection
    float* __restrict__ b_out,        // [N] fp32
    int N, int K)
{
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= N) return;

    const PtScalar* w_src = W_in + (size_t)row * (size_t)K;
    PtScalar* w_dst = W_out + (size_t)row * (size_t)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        float w = pt_load(w_src[k]);
        acc = fmaf(w, shift[k], acc);
        w_dst[k] = pt_store(w * scale[k]);
    }
    acc = tsf_warp_sum(acc);
    if (lane == 0) {
        b_out[row] = (b_in != nullptr ? b_in[row] : 0.0f) + acc;
    }
}

// =========================================================================
// 16. PatchTST Exact FP32 Dh=8 SMEM-Tiled MHA + Loc/Scale Unpack
//     64 threads/block, 100% thread utilization, SMEM-cached K/V, exact expf!
//     Grid: (ceil(S_q / 64), H, BC), Block: (64, 1, 1)
// =========================================================================
extern "C" __global__ void ts_pt_mha_hd8_f32(
    const float* __restrict__ QKV,    // [BC * S_kv, 3 * D] fp32
    const float* __restrict__ qkv_b,  // optional [3 * D] fp32
    float* __restrict__ Out,          // [BC * S_q, D] fp32
    int BC, int S_q, int S_kv, int H)
{
    int q0 = (int)blockIdx.x * 64;
    int h = (int)blockIdx.y;
    int bc = (int)blockIdx.z;
    if (bc >= BC || h >= H || q0 >= S_q) return;

    int tid = (int)threadIdx.x; // 0..63
    int D = H * 8;
    int stride_qkv = 3 * D;
    int h_off = h * 8;

    __shared__ float sK[64][9];
    __shared__ float sV[64][9];
    __shared__ float sBq[8];
    __shared__ float sBk[8];
    __shared__ float sBv[8];

    if (tid < 8) {
        sBq[tid] = qkv_b ? qkv_b[h_off + tid] : 0.0f;
        sBk[tid] = qkv_b ? qkv_b[D + h_off + tid] : 0.0f;
        sBv[tid] = qkv_b ? qkv_b[2 * D + h_off + tid] : 0.0f;
    }
    __syncthreads();

    constexpr float SCALE = 0.35355339059327373f; // 1 / sqrt(8)
    int qr = q0 + tid;
    size_t bc_qkv_base = (size_t)bc * (size_t)S_kv * (size_t)stride_qkv;
    float qv0 = 0.0f, qv1 = 0.0f, qv2 = 0.0f, qv3 = 0.0f;
    float qv4 = 0.0f, qv5 = 0.0f, qv6 = 0.0f, qv7 = 0.0f;
    if (qr < S_q) {
        const float* qp = QKV + bc_qkv_base + (size_t)qr * (size_t)stride_qkv + h_off;
        float4 qa = *reinterpret_cast<const float4*>(qp);
        float4 qb = *reinterpret_cast<const float4*>(qp + 4);
        qv0 = (qa.x + sBq[0]) * SCALE; qv1 = (qa.y + sBq[1]) * SCALE;
        qv2 = (qa.z + sBq[2]) * SCALE; qv3 = (qa.w + sBq[3]) * SCALE;
        qv4 = (qb.x + sBq[4]) * SCALE; qv5 = (qb.y + sBq[5]) * SCALE;
        qv6 = (qb.z + sBq[6]) * SCALE; qv7 = (qb.w + sBq[7]) * SCALE;
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int k0 = 0; k0 < S_kv; k0 += 64) {
        int k_cnt = min(64, S_kv - k0);
        if (tid < k_cnt) {
            size_t row_off = bc_qkv_base + (size_t)(k0 + tid) * (size_t)stride_qkv + h_off;
            float4 ka = *reinterpret_cast<const float4*>(QKV + row_off + D);
            float4 kb = *reinterpret_cast<const float4*>(QKV + row_off + D + 4);
            float4 va = *reinterpret_cast<const float4*>(QKV + row_off + 2 * D);
            float4 vb = *reinterpret_cast<const float4*>(QKV + row_off + 2 * D + 4);
            sK[tid][0] = ka.x + sBk[0]; sK[tid][1] = ka.y + sBk[1];
            sK[tid][2] = ka.z + sBk[2]; sK[tid][3] = ka.w + sBk[3];
            sK[tid][4] = kb.x + sBk[4]; sK[tid][5] = kb.y + sBk[5];
            sK[tid][6] = kb.z + sBk[6]; sK[tid][7] = kb.w + sBk[7];
            sV[tid][0] = va.x + sBv[0]; sV[tid][1] = va.y + sBv[1];
            sV[tid][2] = va.z + sBv[2]; sV[tid][3] = va.w + sBv[3];
            sV[tid][4] = vb.x + sBv[4]; sV[tid][5] = vb.y + sBv[5];
            sV[tid][6] = vb.z + sBv[6]; sV[tid][7] = vb.w + sBv[7];
        }
        __syncthreads();

        if (qr < S_q) {
            for (int k = 0; k < k_cnt; ++k) {
                float dot = qv0 * sK[k][0] + qv1 * sK[k][1] + qv2 * sK[k][2] + qv3 * sK[k][3]
                          + qv4 * sK[k][4] + qv5 * sK[k][5] + qv6 * sK[k][6] + qv7 * sK[k][7];
                if (m_i == -INFINITY) {
                    m_i = dot;
                    l_i = 1.0f;
                    o0 = sV[k][0]; o1 = sV[k][1]; o2 = sV[k][2]; o3 = sV[k][3];
                    o4 = sV[k][4]; o5 = sV[k][5]; o6 = sV[k][6]; o7 = sV[k][7];
                } else if (dot > m_i) {
                    float a = expf(m_i - dot);
                    l_i = fmaf(l_i, a, 1.0f);
                    o0 = fmaf(o0, a, sV[k][0]); o1 = fmaf(o1, a, sV[k][1]);
                    o2 = fmaf(o2, a, sV[k][2]); o3 = fmaf(o3, a, sV[k][3]);
                    o4 = fmaf(o4, a, sV[k][4]); o5 = fmaf(o5, a, sV[k][5]);
                    o6 = fmaf(o6, a, sV[k][6]); o7 = fmaf(o7, a, sV[k][7]);
                    m_i = dot;
                } else {
                    float w = expf(dot - m_i);
                    l_i += w;
                    o0 = fmaf(w, sV[k][0], o0); o1 = fmaf(w, sV[k][1], o1);
                    o2 = fmaf(w, sV[k][2], o2); o3 = fmaf(w, sV[k][3], o3);
                    o4 = fmaf(w, sV[k][4], o4); o5 = fmaf(w, sV[k][5], o5);
                    o6 = fmaf(w, sV[k][6], o6); o7 = fmaf(w, sV[k][7], o7);
                }
            }
        }
        __syncthreads();
    }

    if (qr < S_q) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float* op = Out + ((size_t)bc * (size_t)S_q + (size_t)qr) * (size_t)D + h_off;
        *reinterpret_cast<float4*>(op)     = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
        *reinterpret_cast<float4*>(op + 4) = make_float4(o4 * inv_l, o5 * inv_l, o6 * inv_l, o7 * inv_l);
    }
}

// Unpack [B * C] float2 (loc, scale) into separate [B, 1, C] GPU tensors (N4 grid-stride safe)
extern "C" __global__ void ts_pt_split_loc_scale_f32(
    const float2* __restrict__ loc_scale,
    float* __restrict__ out_loc,
    float* __restrict__ out_scale,
    int n)
{
    int i0 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);
    for (int i = i0; i < n; i += stride) {
        float2 ls = loc_scale[i];
        out_loc[i] = ls.x;
        out_scale[i] = ls.y;
    }
}
#endif  // TSF_DEC_B, PTW_D

#ifdef PTW_D
// =========================================================================
// 14. PatchTST in one launch: a block takes one channel of one series from the values of the caller to its forecast.
//     Grid: (B * C, 1, 1), Block: (256, 1, 1)
//
//     The network is a chain of 27 small steps. Launched one by one, starting them takes longer than their arithmetic. No
//     channel needs a value of another one, so the blocks never wait for each other and all values stay in shared memory.
//
//     Tensor cores compute every product twice, because the error of factors in FP16 is 4e-4 to 1e-3 of the forecast. The first
//     time each factor f is cut off to an FP16 number g. The second time it is g + 32 (f - g), also rounded to FP16. This one is
//     off by 31 times as much and to the other side. The error of a product is linear in those of its factors, except for terms
//     below 2^-17, so the line through both results leads to the product in FP32: first + (second - first) / 32.
//
//     All factors in shared memory have one form: groups of eight rows, tiles of sixteen columns, and in a tile sixteen bytes for
//     each lane of a warp, which are what the lane needs in a product. The normalizations are part of the weights. A warp computes
//     sixteen columns of all rows, so it needs each tile of weights once and only one warp asks L2 for it.
//
//     Calls with a mask need the separate kernels, which compute in FP32. Values that a mask hides do not count for the deviation,
//     so they can be very large after the scaler, and then the softmax asks for more digits than these products have. Without a mask
//     no value is above the square root of PTW_L.
//
//     The engine sets the sizes: PTW_D values in a row, heads of 8 values, PTW_FF, PTW_LAYERS, PTW_S rows (the class token, then the
//     patches), PTW_P values in a patch, PTW_STRIDE, PTW_START, PTW_L, PTW_OUT. PTW_PASS and PTW_CHUNK are the tiles of queries and
//     of hidden values that shared memory holds at a time.
// =========================================================================
constexpr int PTW_WARPS = 8, PTW_TILE = 768;
constexpr int PTW_K = PTW_D / 16, PTW_UP = PTW_FF / 16, PTW_GROUPS = (PTW_S + 15) / 16 * 2;
constexpr int PTW_AHEAD = 2;      // tiles of weights on their way from L2 to a warp. Even, and it divides all counts of tiles.
constexpr float PTW_FAR = 32.0f;  // how far the second value of a factor goes from the first one, in steps from there to the factor

// tf_ts_forecaster_engine.cpp writes the same fields in the same order.
struct PtwLayer {
    const char *qkv, *out, *up, *down;  // from ts_pt_split: [3 D, D], [D, D], [FF, D] and [D, FF]
    const float *qkv_b, *out_b, *up_b, *down_b;
};
struct PtwNet {
    PtwLayer layers[PTW_LAYERS];
    const char* head;                          // from ts_pt_split: [OUT, D]
    const float *head_b, *patch_w;             // [OUT], [D, P]
    const float4* position;                    // [K, GROUPS, 32]: the class token, the positions and the bias of the patches, in the order of a product
    float min_scale;
};
__constant__ PtwNet ts_ptw_net;

// Weights are in tiles of 16 x 16. A tile has 16 bytes of first values for each lane. After those, in the same order, one byte tells
// how many FP16 numbers later the second value is.
struct PtwWeights { uint4 first; uint2 steps; };

__device__ __forceinline__ PtwWeights ptw_weights(const char* w, int tile) {
    const char* at = w + tile * PTW_TILE;
    const int lane = threadIdx.x & 31;
    return { *reinterpret_cast<const uint4*>(at + lane * 16), *reinterpret_cast<const uint2*>(at + 512 + lane * 8) };
}

// FP32 [N, K] -> tiles. dst holds zeros where 16 does not divide N.
extern "C" __global__ void ts_pt_split(const float* __restrict__ src, unsigned char* __restrict__ dst, int N, int K) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N * K) return;
    const int n = i / K, k = i % K, lane = (n & 7) * 4 + ((k & 7) >> 1), place = ((n >> 3) & 1) * 2 + ((k >> 3) & 1) * 4 + (k & 1);
    unsigned char* at = dst + ((n >> 4) * ((K + 15) / 16) + (k >> 4)) * PTW_TILE;
    const __half first = __float2half_rz(src[i]), second = __float2half_rn(__half2float(first) + (src[i] - __half2float(first)) * PTW_FAR);
    reinterpret_cast<__half*>(at + lane * 16)[place] = first;
    at[512 + lane * 8 + place] = (unsigned char)(reinterpret_cast<const unsigned short&>(second) - reinterpret_cast<const unsigned short&>(first));
}

// Only two warps share a scheduler, so a chain of dependent instructions would leave it idle. All arithmetic below goes through
// its values stage by stage: the instructions of a stage do not wait for each other.
#define PTW_EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); ++i)

// Turns N values into factors: v[2 i] and v[2 i + 1] together make first[i] and second[i]. The first values of the weights are cut
// off. Here they have to be rounded: the term that is left out is a product of both errors, and it would add up over the network if
// both had one direction.
template <int N> __device__ __forceinline__ void ptw_factors(const float* v, unsigned* first, unsigned* second) {
    float near[N], far[N];
    PTW_EACH(i, N) near[i] = __uint_as_float((__float_as_uint(v[i]) + 0x1000u) & 0xffffe000u);
    PTW_EACH(i, N) far[i] = v[i] - near[i];
    PTW_EACH(i, N) far[i] = fmaf(far[i], PTW_FAR, near[i]);
    PTW_EACH(i, N / 2) {
        const __half2 a = __floats2half2_rn(near[2 * i], near[2 * i + 1]), b = __floats2half2_rn(far[2 * i], far[2 * i + 1]);
        first[i] = reinterpret_cast<const unsigned&>(a); second[i] = reinterpret_cast<const unsigned&>(b);
    }
}

// The products in FP32 from both results
template <int N> __device__ __forceinline__ void ptw_line(float* first, const float* second) {
    PTW_EACH(i, N) first[i] *= 1.0f - 1.0f / PTW_FAR;
    PTW_EACH(i, N) first[i] = fmaf(second[i], 1.0f / PTW_FAR, first[i]);
}

// Stores G groups of values in the order of a product, stride tiles apart. In the products that use them the rows are the inner
// dimension.
template <int G> __device__ __forceinline__ void ptw_keep(uint4* tile, int stride, const float* v) {
    unsigned a[2 * G], b[2 * G];
    ptw_factors<4 * G>(v, a, b);
    PTW_EACH(g, G) tile[g * stride * 32 + (threadIdx.x & 31)] = make_uint4(a[2 * g], a[2 * g + 1], b[2 * g], b[2 * g + 1]);
}

// Stores them in the form of a factor. A lane has the columns n and n + 8 of two rows. It hands one row to the lane that has the other
// column of n and n ^ 1, and gets its own row from there. So it has four columns of one row, as a lane of a tile.
template <int G> __device__ __forceinline__ void ptw_put(uint4* tile, int stride, const float* v) {
    const int lane = threadIdx.x & 31, odd = (lane >> 2) & 1;
    float w[4 * G];
    unsigned a[2 * G], b[2 * G], c[2 * G], d[2 * G];
    PTW_EACH(i, 2 * G) { w[2 * i] = v[(i >> 1) * 4 + (i & 1)]; w[2 * i + 1] = v[(i >> 1) * 4 + (i & 1) + 2]; }  // by rows
    ptw_factors<4 * G>(w, a, b);
    PTW_EACH(g, G) { c[2 * g] = __shfl_xor_sync(0xffffffffu, odd ? a[2 * g] : a[2 * g + 1], 4); d[2 * g] = __shfl_xor_sync(0xffffffffu, odd ? b[2 * g] : b[2 * g + 1], 4); }
    PTW_EACH(g, G) { c[2 * g + 1] = odd ? a[2 * g + 1] : a[2 * g]; d[2 * g + 1] = odd ? b[2 * g + 1] : b[2 * g]; }  // what stays here
    tile += ((lane & 3) * 2 + odd) * 4 + (lane >> 3);
    const unsigned low = odd ? 0x5410 : 0x1054, high = odd ? 0x7632 : 0x3276;  // the even column comes first
    PTW_EACH(g, G) tile[g * stride * 32] = make_uint4(__byte_perm(c[2 * g], c[2 * g + 1], low), __byte_perm(c[2 * g], c[2 * g + 1], high),
                                                      __byte_perm(d[2 * g], d[2 * g + 1], low), __byte_perm(d[2 * g], d[2 * g + 1], high));
}

// Asks for the first tiles of a product.
__device__ __forceinline__ void ptw_fetch(PtwWeights* ahead, const char* w) {
    PTW_EACH(i, PTW_AHEAD) ahead[i] = ptw_weights(w, i);
}

// Sixteen columns of G groups of eight rows, for count tiles of the sum over k. The next group is stride tiles further. ahead has the
// first weights from ptw_fetch, and at the end it has those of the product after this one, unless that is null.
template <int G> __device__ __forceinline__ void ptw_product(float* c, PtwWeights* ahead, const char* w, const char* after, const uint4* x, int stride, int count) {
    x += threadIdx.x & 31;
    float e[4 * G];
    PTW_EACH(i, 4 * G) c[i] = e[i] = 0.0f;
    uint4 v[2][G];  // the values of this step and of the next one
    PTW_EACH(g, G) v[0][g] = x[g * stride * 32];
    for (int k = 0; k < count; k += PTW_AHEAD) PTW_EACH(i, PTW_AHEAD) {
        const uint4 *const now = v[i & 1], a = ahead[i].first;
        const uint2 steps = ahead[i].steps;
        // Steps go away from zero, so two of them never carry into each other.
        const unsigned b0 = a.x + __byte_perm(steps.x, 0, 0x4140), b1 = a.y + __byte_perm(steps.x, 0, 0x4342), b2 = a.z + __byte_perm(steps.y, 0, 0x4140), b3 = a.w + __byte_perm(steps.y, 0, 0x4342);
        if (k + i + 1 < count) PTW_EACH(g, G) v[(i + 1) & 1][g] = x[(g * stride + k + i + 1) * 32];
        PTW_EACH(g, G) {
            float *const p = c + 4 * g, *const q = e + 4 * g;
            tf_mma_m16n8k16_f16_f32_compat(p[0], p[1], p[2], p[3], a.x, a.y, a.z, a.w, now[g].x, now[g].y, p[0], p[1], p[2], p[3]);
            tf_mma_m16n8k16_f16_f32_compat(q[0], q[1], q[2], q[3], b0, b1, b2, b3, now[g].z, now[g].w, q[0], q[1], q[2], q[3]);
        }
        const int later = k + i + PTW_AHEAD;
        if (later < count) ahead[i] = ptw_weights(w, later);
        else if (after) ahead[i] = ptw_weights(after, later - count);
    }
    ptw_line<4 * G>(c, e);
}

// Sixteen rows of a head times eight: d += a b for eight values of k
__device__ __forceinline__ void ptw_eight(float* d, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b));
}

// 1 / v to the last bit but one. The exactly rounded one is a routine of its own.
__device__ __forceinline__ float ptw_inverse(float v) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// tf_geluf as max(x, 0) - |x| / 2 erfc(|x| / sqrt 2), without its branch. Far from zero the exponential vanishes by itself.
template <int N> __device__ __forceinline__ void ptw_gelu(float* v) {
    float a[N], t[N], p[N], q[N];
    PTW_EACH(i, N) a[i] = fabsf(v[i]) * 0.7071067811865475244f;
    PTW_EACH(i, N) t[i] = fmaf(a[i], 0.3275911f, 1.0f);
    PTW_EACH(i, N) q[i] = a[i] * a[i];
    PTW_EACH(i, N) t[i] = ptw_inverse(t[i]);
    PTW_EACH(i, N) q[i] = __expf(-q[i]);
    PTW_EACH(i, N) p[i] = fmaf(t[i], 1.061405429f, -1.453152027f);
    PTW_EACH(i, N) p[i] = fmaf(t[i], p[i], 1.421413741f);
    PTW_EACH(i, N) p[i] = fmaf(t[i], p[i], -0.284496736f);
    PTW_EACH(i, N) p[i] = fmaf(t[i], p[i], 0.254829592f);
    PTW_EACH(i, N) t[i] *= a[i] * 0.7071067811865475244f;
    PTW_EACH(i, N) p[i] *= q[i];
    PTW_EACH(i, N) v[i] = fmaf(-t[i], p[i], fmaxf(v[i], 0.0f));
}

// One head for sixteen rows of queries, one warp. The result takes the place of the queries.
__device__ __forceinline__ void ptw_attend(uint4* query, const uint4* key, const uint4* value, int tiles, int side, float factor) {
    const int lane = threadIdx.x & 31;
    unsigned *q0 = reinterpret_cast<unsigned*>(query + lane) + side, *q1 = q0 + tiles * 128;
    const unsigned a0 = q0[0], a1 = q1[0], b0 = q0[2], b1 = q1[2];
    float s[PTW_GROUPS][4], most[2] = {-INFINITY, -INFINITY}, total[2] = {0.0f, 0.0f};
    PTW_EACH(j, PTW_GROUPS) {
        const unsigned* k = reinterpret_cast<const unsigned*>(key + j * tiles * 32 + lane) + side;
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ptw_eight(c, a0, a1, k[0]);
        ptw_eight(e, b0, b1, k[2]);
        PTW_EACH(i, 4) {
            s[j][i] = fmaf(e[i], factor * (1.0f / PTW_FAR), c[i] * (factor * (1.0f - 1.0f / PTW_FAR)));  // ptw_line times factor
            if (j * 8 + 8 > PTW_S && j * 8 + (lane & 3) * 2 + (i & 1) >= PTW_S) s[j][i] = -INFINITY;
            most[i >> 1] = fmaxf(most[i >> 1], s[j][i]);
        }
    }
    // The four lanes with the same rows have all keys.
    PTW_EACH(o, 2) {
        most[0] = fmaxf(most[0], __shfl_xor_sync(0xffffffffu, most[0], 1 << o));
        most[1] = fmaxf(most[1], __shfl_xor_sync(0xffffffffu, most[1], 1 << o));
    }
    PTW_EACH(j, PTW_GROUPS) PTW_EACH(i, 4) {
        s[j][i] = __expf(s[j][i] - most[i >> 1]);
        total[i >> 1] += s[j][i];
    }
    PTW_EACH(o, 2) {
        total[0] += __shfl_xor_sync(0xffffffffu, total[0], 1 << o);
        total[1] += __shfl_xor_sync(0xffffffffu, total[1], 1 << o);
    }
    total[0] = ptw_inverse(total[0]); total[1] = ptw_inverse(total[1]);
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    PTW_EACH(h, PTW_GROUPS / 2) {
        const int j = 2 * h;
        unsigned a[4], b[4];
        PTW_EACH(i, 8) s[j + (i >> 2)][i & 3] *= total[(i >> 1) & 1];
        ptw_factors<8>(s[j], a, b);
        const unsigned *v0 = reinterpret_cast<const unsigned*>(value + j * tiles * 32 + lane) + side, *v1 = v0 + tiles * 128;
        tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], v0[0], v1[0], c[0], c[1], c[2], c[3]);
        tf_mma_m16n8k16_f16_f32_compat(e[0], e[1], e[2], e[3], b[0], b[1], b[2], b[3], v0[2], v1[2], e[0], e[1], e[2], e[3]);
    }
    ptw_line<4>(c, e);
    unsigned first[2], second[2];
    ptw_factors<4>(c, first, second);
    q0[0] = first[0]; q0[2] = second[0];
    q1[0] = first[1]; q1[2] = second[1];
}

// What a warp does for one item of the products that make new values: keys, values, queries or, with hidden, the hidden layer. Then
// it asks for the first weights at back, if there are any.
template <int G> __device__ __forceinline__ void ptw_make(PtwWeights* ahead, const char* w, const char* after, PtwWeights* ahead_back, const char* back, const uint4* res,
                                                          const float* bias, uint4* to, int stride, bool hidden, bool value, float unit) {
    bias += (threadIdx.x & 31) >> 2;
    const float add[2] = {bias[0], bias[8]};
    float v[4 * G];
    ptw_product<G>(v, ahead, w, after, res, PTW_K, PTW_K);
    if (back) ptw_fetch(ahead_back, back);
    PTW_EACH(i, 4 * G) v[i] = fmaf(v[i], unit, add[(i >> 1) & 1]);
    if (hidden) ptw_gelu<4 * G>(v);
    const float shrink = 1.0f / unit;
    PTW_EACH(i, 4 * G) v[i] *= shrink;
    if (value) ptw_keep<G>(to, stride, v);
    else ptw_put<G>(to, stride, v);
}

// Looks at the values of a call before its forecast starts. It refuses NaN, Inf and values from 2^56 on: below that the squares
// of a series have a finite sum. Each value is tested alone, so no sum can overflow here. Grid: (blocks, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void ts_pt_look(
    const float* __restrict__ values, size_t count,
    unsigned* __restrict__ reports,  // [blocks] in memory of the host: number * 2, plus 1 for a refusal
    unsigned number)
{
    const size_t share = (count + gridDim.x - 1) / gridDim.x, end = min(count, (blockIdx.x + 1) * share);
    int bad = 0;
    for (size_t i = blockIdx.x * share + threadIdx.x; i < end; i += blockDim.x) bad |= !(fabsf(values[i]) < 72057594037927936.0f);
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) *const_cast<volatile unsigned*>(reports + blockIdx.x) = number * 2u + (bad ? 1u : 0u);
}

extern "C" __global__ void __launch_bounds__(PTW_WARPS * 32) ts_pt_whole(
    const float* __restrict__ past,  // [B, L, C]
    float* __restrict__ pred,        // [B, OUT, C]
    float* __restrict__ out_loc, float* __restrict__ out_scale,  // [B, C]
    int C)
{
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ float part[PTW_WARPS], moment[2];
    const PtwNet& net = ts_ptw_net;
    uint4 *const res = reinterpret_cast<uint4*>(shared), *const room = res + PTW_GROUPS * PTW_K * 32;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, threads = PTW_WARPS * 32;
    const int index = blockIdx.x, series = index / C, channel = index - series * C;

    // Weights of the product with number id that makes new values, for the part of the columns that starts at first. The keys and values
    // of all rows come before the queries.
    const auto making = [&](int half, int first, int id) {
        const PtwLayer& layer = net.layers[half >> 1];
        if (half & 1) return layer.up + (first + id) * PTW_K * PTW_TILE;
        return layer.qkv + (first + (id < PTW_PASS ? PTW_K + id : id < 2 * PTW_PASS ? 2 * PTW_K + id - PTW_PASS : id - 2 * PTW_PASS)) * PTW_K * PTW_TILE;
    };
    // The way from L2 takes a thousand cycles, so a warp asks for the weights of the next product while it still works on something else.
    PtwWeights ahead[PTW_AHEAD], ahead_back[PTW_AHEAD];
    ptw_fetch(ahead, making(0, 0, warp));

    // Values are stored divided by unit. It is 1 unless one of them is too large for FP16. Such a value is infinite in the products, and
    // so the forecast is not finite. Then the block starts again.
    for (float unit = 1.0f; unit < 1e12f; unit *= 256.0f) {
        const float shrink = 1.0f / unit;

        // Mean and deviation. The threads and the order of the sums are those of ts_pt_revin_stats_f32.
        constexpr int MINE = (PTW_L + PTW_WARPS * 32 - 1) / (PTW_WARPS * 32);
        float value[MINE], sum = 0.0f;
#pragma unroll
        for (int i = 0; i < MINE; ++i) value[i] = tid + i * threads < PTW_L ? past[((size_t)series * PTW_L + tid + i * threads) * C + channel] : 0.0f;
#pragma unroll
        for (int i = 0; i < MINE; ++i) sum += value[i];
        sum = tf_warp_sum(sum);
        if (lane == 0) part[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float all = 0.0f;
            for (int i = 0; i < PTW_WARPS; ++i) all += part[i];
            moment[0] = all / PTW_L;
        }
        __syncthreads();
        const float loc = moment[0];
        sum = 0.0f;
#pragma unroll
        for (int i = 0; i < MINE; ++i) if (tid + i * threads < PTW_L) { const float d = value[i] - loc; sum += d * d; }
        sum = tf_warp_sum(sum);
        if (lane == 0) part[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float all = 0.0f;
            for (int i = 0; i < PTW_WARPS; ++i) all += part[i];
            moment[1] = sqrtf(all / PTW_L + net.min_scale);
            out_loc[index] = loc;
            out_scale[index] = moment[1];
        }
        __syncthreads();
        const float scale = moment[1], inverse = 1.0f / scale;
        float* const y = reinterpret_cast<float*>(room);
#pragma unroll
        for (int i = 0; i < MINE; ++i) if (tid + i * threads < PTW_L) y[tid + i * threads] = (value[i] - loc) * inverse;
        __syncthreads();

        // The residual: a warp keeps its sixteen columns in registers, in the order of a product. The others read them in shared
        // memory. It starts with the class token and the patches.
        const bool owner = warp < PTW_K;
        const int own_n = warp * 16 + (lane >> 2);
        float own[PTW_GROUPS * 4];
        if (owner) {
            PTW_EACH(g, PTW_GROUPS) {
                const float4 v = net.position[(warp * PTW_GROUPS + g) * 32 + lane];
                own[4 * g] = v.x; own[4 * g + 1] = v.y; own[4 * g + 2] = v.z; own[4 * g + 3] = v.w;
            }
            PTW_EACH(p, PTW_P / 4) {
                const float4 w0 = reinterpret_cast<const float4*>(net.patch_w + own_n * PTW_P)[p], w1 = reinterpret_cast<const float4*>(net.patch_w + (own_n + 8) * PTW_P)[p];
                PTW_EACH(r, PTW_GROUPS * 2) {
                    const int row = (r >> 1) * 8 + (lane & 3) * 2 + (r & 1), at = (r >> 1) * 4 + (r & 1);
                    if (row > 0 && row < PTW_S) {
                        const float4 v = reinterpret_cast<const float4*>(y + PTW_START + (row - 1) * PTW_STRIDE)[p];
                        own[at] += tf_dot4(v, w0);
                        own[at + 2] += tf_dot4(v, w1);
                    }
                }
            }
            PTW_EACH(i, PTW_GROUPS * 4) own[i] *= shrink;
            ptw_put<PTW_GROUPS>(res + warp * 32, PTW_K, own);
        }
        __syncthreads();

        // Attention and the hidden layer have the same form: products that make new values from the residual, a part of the columns at
        // a time, and one that adds them to the residual. One loop for both keeps the code short: the instructions of a longer kernel would
        // come from L2 again in every layer. The forecast needs only the class token, so the last layer computes only the first rows.
        for (int half = 0; half < 2 * PTW_LAYERS; ++half) {
            const PtwLayer& layer = net.layers[half >> 1];
            const bool attention = !(half & 1), last = half >= 2 * PTW_LAYERS - 2;
            const int all = attention ? PTW_K : PTW_UP, tiles = attention ? PTW_PASS : last ? PTW_UP : PTW_CHUNK;
            const float *into_b = attention ? layer.qkv_b : layer.up_b, *back_b = attention ? layer.out_b : layer.down_b;
            for (int first = 0; first < all; first += tiles) {
                // Keys and values of all rows come first, then the queries or the hidden values.
                const int before = attention ? 2 * tiles : 0, items = before + tiles;
                const char* const from = (attention ? layer.out : layer.down) + (warp * all + first) * PTW_TILE;
                for (int id = warp; id < items; id += PTW_WARPS) {
                    const bool key = id < before, value = key && id >= tiles, more = id + PTW_WARPS < items;
                    const int here = key ? value ? id - tiles : id : id - before, column = first + here + (key ? value ? 2 * PTW_K : PTW_K : 0);
                    uint4* const to = room + ((key ? value ? 2 : 1 : 0) * PTW_GROUPS * tiles + here) * 32;
                    const char *const w = making(half, first, id), *const after = more ? making(half, first, id + PTW_WARPS) : nullptr, *const then = more || !owner ? nullptr : from;
                    if (last && !key) ptw_make<1>(ahead, w, after, ahead_back, then, res, into_b + column * 16, to, tiles, !attention, value, unit);
                    else ptw_make<PTW_GROUPS>(ahead, w, after, ahead_back, then, res, into_b + column * 16, to, tiles, !attention, value, unit);
                }
                __syncthreads();
                if (attention) {
                    const int pairs = last ? 1 : PTW_GROUPS / 2;
                    for (int id = warp; id < 2 * tiles * pairs; id += PTW_WARPS) {
                        const int head = id / pairs, at = (id % pairs * 2 * tiles + (head >> 1)) * 32;
                        ptw_attend(room + at, room + (PTW_GROUPS * tiles + (head >> 1)) * 32, room + (2 * PTW_GROUPS * tiles + (head >> 1)) * 32, tiles, head & 1, unit * unit * 0.35355339059327378f);
                    }
                    __syncthreads();
                }
                const char* const next = first + tiles < all ? making(half, first + tiles, warp) : half + 1 < 2 * PTW_LAYERS ? making(half + 1, 0, warp) : net.head + warp % ((PTW_OUT + 15) / 16) * PTW_K * PTW_TILE;
                float c[PTW_GROUPS * 4];
                if (owner && last) ptw_product<1>(c, ahead_back, from, nullptr, room, tiles, tiles);
                else if (owner) ptw_product<PTW_GROUPS>(c, ahead_back, from, nullptr, room, tiles, tiles);
                ptw_fetch(ahead, next);
                if (owner) PTW_EACH(i, PTW_GROUPS * 4) if (i < 4 || !last) own[i] += c[i];
                __syncthreads();
            }
            if (owner) {
                const float add[2] = {back_b[own_n] * shrink, back_b[own_n + 8] * shrink};
                PTW_EACH(i, PTW_GROUPS * 4) own[i] += add[(i >> 1) & 1];
                if (last) ptw_put<1>(res + warp * 32, PTW_K, own);
                else ptw_put<PTW_GROUPS>(res + warp * 32, PTW_K, own);
            }
            __syncthreads();
        }

        // Forecast
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool writes = warp < (PTW_OUT + 15) / 16;
        if (writes) ptw_product<1>(c, ahead, net.head + warp * PTW_K * PTW_TILE, nullptr, res, 0, PTW_K);
        if (__syncthreads_or(!(fabsf(c[0]) + fabsf(c[2]) < INFINITY)) && unit < 1e10f) continue;
        if (writes && (lane & 3) == 0) PTW_EACH(j, 2) {
            const int h = own_n + j * 8;
            if (h < PTW_OUT) pred[((size_t)series * PTW_OUT + h) * C + channel] = fmaf(fmaf(c[2 * j], unit, net.head_b[h]), scale, loc);
        }
        return;
    }
}
#endif  // PTW_D
