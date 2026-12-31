// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Time-Series Foundation Model Kernels (tf_ts_fm_cuda.cuh)
// Covers Package 6: TimesFM 2.5, Kronos, TTM (TinyTimeMixer), and PatchTST-FM.
// Reuses shared tf_causal_lm_core.cuh for causal RoPE GQA SwiGLU/GELU blocks!

#include "tf_causal_lm_core.cuh"

struct TsResActParams   { int M, N, act_type, has_bias; };
struct TsAddParams      { int M, N, has_bias; };
struct TsTransposeParams{ int B, R, C; };
struct TsEmbedParams    { int B, S, D, V; };
struct TsRevInParams    { int B, C, L; float eps; };

// Residual MLP hidden activation: out = act(x + b), FP16 -> FP16
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75
// TimesFM 2.5 has heads of 80 channels, small PatchTST models heads of 32.
extern "C" __global__ void __launch_bounds__(128) ts_fa2_gqa_hd80_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ Out, ClmAttnParams p) {
    clm_fa2_gqa_mma_impl<80>(QKV, k_cache, v_cache, Out, p);
}

extern "C" __global__ void __launch_bounds__(128) ts_fa2_gqa_hd32_f16(
    const __half* __restrict__ QKV, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, __half* __restrict__ Out, ClmAttnParams p) {
    clm_fa2_gqa_mma_impl<32>(QKV, k_cache, v_cache, Out, p);
}
#endif // TF_HAS_MMA_SM75

extern "C" __global__ void ts_bias_act_f16(
    __half* __restrict__ x,
    const float* __restrict__ bias,
    TsResActParams p)
{
    int c4 = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c4 >= p.N || m >= p.M) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * p.N + c4);
    float4 v = tf_unpack_half4_u2(*ptr);
    if (p.has_bias && bias) {
        float4 bv = *reinterpret_cast<const float4*>(bias + c4);
        v.x += bv.x; v.y += bv.y; v.z += bv.z; v.w += bv.w;
    }
    v.x = clm_act_fn(v.x, p.act_type);
    v.y = clm_act_fn(v.y, p.act_type);
    v.z = clm_act_fn(v.z, p.act_type);
    v.w = clm_act_fn(v.w, p.act_type);
    *ptr = tf_pack_float4_u2(v);
}

// Add residual branch + bias: out_f32[m, n] = main_f32[m, n] + skip_f32[m, n] + bias[n]
extern "C" __global__ void ts_res_block_merge_f32(
    const float* __restrict__ main_br,
    const float* __restrict__ skip_br,
    const float* __restrict__ bias,
    float* __restrict__ out_f32,
    TsAddParams p)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (n >= p.N || m >= p.M) return;
    size_t idx = (size_t)m * p.N + n;
    float v = main_br[idx] + skip_br[idx];
    if (p.has_bias && bias) v += bias[n];
    out_f32[idx] = v;
}

// Convert FP32 -> FP16
extern "C" __global__ void ts_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < total) dst[i] = __float2half(src[i]);
}

// Token embedding lookup [B, S] -> FP32 [B*S, D] (for Kronos BSQ tokens)
extern "C" __global__ void ts_tok_embed_f32(
    const int* __restrict__ ids,
    const __half* __restrict__ table,
    float* __restrict__ out_res,
    TsEmbedParams p)
{
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int row = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (d >= p.D || row >= p.B * p.S) return;
    int tid = ids[row];
    if (tid < 0) tid = 0;
    if (tid >= p.V) tid = p.V - 1;
    out_res[(size_t)row * p.D + d] = __half2float(table[(size_t)tid * p.D + d]);
}

// Batched 2D matrix transpose for TTM (TinyTimeMixer) patch-mixing: [B, R, C] FP32 -> [B, C, R] FP16/FP32
extern "C" __global__ void ts_transpose_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    TsTransposeParams p)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int r = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    int b = (int)blockIdx.z;
    if (c >= p.C || r >= p.R || b >= p.B) return;
    dst[((size_t)b * p.C + c) * p.R + r] = src[((size_t)b * p.R + r) * p.C + c];
}

// Add bias + add residual in-place on FP32 [M, N] (for TTM mixer blocks & linear heads)
extern "C" __global__ void ts_add_bias_res_f32(
    float* __restrict__ dst,
    const float* __restrict__ delta,
    const float* __restrict__ bias,
    int M, int N, int has_bias, int add_res)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = has_bias && bias ? bias[n] : 0.0f;
    // A launch has at most 65,535 groups in y, so a group takes several rows of a large batch.
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx = (size_t)m * N + n;
        float v = delta[idx] + bv;
        dst[idx] = add_res ? (dst[idx] + v) : v;
    }
}

// Slice [M, N_pad] -> [M, N] + optional bias (arbitrary horizon/vocab output)
extern "C" __global__ void ts_slice_bias_f32(
    const float* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int M, int N, int N_pad, int has_bias)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int m = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    if (n >= N || m >= M) return;
    float v = src[(size_t)m * N_pad + n];
    if (has_bias && bias) v += bias[n];
    dst[(size_t)m * N + n] = v;
}

// =========================================================================
// TTM-R2 (TinyTimeMixerForPrediction) Fused FP32 Kernels (MODE_TTM_R2 = 4)
// =========================================================================

// Fused StdScaler + Patchify: past_values [B, L_in, C] -> patches [B*C, N_p, P], loc [B*C], scale [B*C]
extern "C" __global__ void ts_ttm_scale_patch_f32(
    const void* __restrict__ past_vals,
    const uint8_t* __restrict__ mask,
    float* __restrict__ out_patches,
    float* __restrict__ out_loc,
    float* __restrict__ out_scale,
    int B, int L_in, int C, int L_ctx, int N_p, int P, int stride, int seq_start,
    float min_scale, int in_is_f16)
{
    int c = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    if (c >= C || b >= B) return;
    int tid = (int)threadIdx.x;
    int pad_left = (L_in < L_ctx) ? (L_ctx - L_in) : 0;
    int src_off = (L_in > L_ctx) ? (L_in - L_ctx) : 0;

    auto read_val_mask = [&](int t_ctx, float& val, float& m) {
        if (t_ctx < pad_left) {
            val = 0.0f; m = mask ? 0.0f : 1.0f;
            return;
        }
        int ti = src_off + (t_ctx - pad_left);
        size_t idx = ((size_t)b * L_in + ti) * C + c;
        val = in_is_f16 ? __half2float(reinterpret_cast<const __half*>(past_vals)[idx])
                        : reinterpret_cast<const float*>(past_vals)[idx];
        m = mask ? (mask[idx] ? 1.0f : 0.0f) : 1.0f;
    };

    float sum_v = 0.0f, sum_m = 0.0f;
    for (int t = tid; t < L_ctx; t += blockDim.x) {
        float v, m;
        read_val_mask(t, v, m);
        sum_v += v * m;
        sum_m += m;
    }
    __shared__ float s_a[8], s_b[8];
    for (int o = 16; o > 0; o >>= 1) {
        sum_v += __shfl_down_sync(0xffffffff, sum_v, o);
        sum_m += __shfl_down_sync(0xffffffff, sum_m, o);
    }
    if ((tid & 31) == 0) { s_a[tid >> 5] = sum_v; s_b[tid >> 5] = sum_m; }
    __syncthreads();
    if (tid == 0) {
        float tv = 0.0f, tm = 0.0f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) { tv += s_a[w]; tm += s_b[w]; }
        float denom = fmaxf(tm, 1.0f);
        s_a[0] = tv / denom;
        s_b[0] = denom;
    }
    __syncthreads();
    float loc = s_a[0];
    float denom = s_b[0];

    float sum_sq = 0.0f;
    for (int t = tid; t < L_ctx; t += blockDim.x) {
        float v, m;
        read_val_mask(t, v, m);
        float d = (v - loc) * m;
        sum_sq = fmaf(d, d, sum_sq);
    }
    for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, o);
    if ((tid & 31) == 0) s_a[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tsq = 0.0f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) tsq += s_a[w];
        float sc = sqrtf(tsq / denom + min_scale);
        s_a[0] = sc;
        out_loc[(size_t)b * C + c] = loc;
        out_scale[(size_t)b * C + c] = sc;
    }
    __syncthreads();
    float inv_sc = 1.0f / s_a[0];

    int total_p = N_p * P;
    float* dst = out_patches + (size_t)(b * C + c) * total_p;
    for (int idx = tid; idx < total_p; idx += blockDim.x) {
        int p = idx / P;
        int j = idx - p * P;
        int t_ctx = seq_start + p * stride + j;
        float v, m;
        read_val_mask(t_ctx, v, m);
        dst[idx] = (v - loc) * inv_sc;
    }
}

// Fused LayerNorm(D) + optional Transpose [BC, S, D] -> [BC, D, S] (or [BC, S, D] if !do_transpose)
extern "C" __global__ void ts_ttm_ln_f32(
    const float* __restrict__ src,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ dst,
    int BC, int S, int D, float eps, int do_transpose)
{
    int s = (int)blockIdx.x;
    if (s >= S) return;
    int tid = (int)threadIdx.x;
    __shared__ float sm[4];
    for (int bc = (int)blockIdx.y; bc < BC; bc += (int)gridDim.y) {
        const float* row = src + ((size_t)bc * S + s) * D;
        float sum = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) sum += row[d];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
        if ((tid & 31) == 0) sm[tid >> 5] = sum;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) t += sm[i];
            sm[0] = t / (float)D;
        }
        __syncthreads();
        float mean = sm[0];

        float var = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float diff = row[d] - mean;
            var = fmaf(diff, diff, var);
        }
        for (int o = 16; o > 0; o >>= 1) var += __shfl_down_sync(0xffffffff, var, o);
        if ((tid & 31) == 0) sm[tid >> 5] = var;
        __syncthreads();
        if (tid == 0) {
            float t = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) t += sm[i];
            sm[0] = rsqrtf(t / (float)D + eps);
        }
        __syncthreads();
        float inv_std = sm[0];

        for (int d = tid; d < D; d += blockDim.x) {
            float val = (row[d] - mean) * inv_std * w[d] + b[d];
            if (do_transpose) {
                dst[((size_t)bc * D + d) * S + s] = val;
            } else {
                dst[((size_t)bc * S + s) * D + d] = val;
            }
        }
        __syncthreads();
    }
}

// Exact erf GELU + bias in-place on FP32 [M, N]
extern "C" __global__ void ts_ttm_bias_gelu_f32(
    float* __restrict__ x, const float* __restrict__ bias, int M, int N)
{
    int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= N) return;
    float bv = bias ? bias[n] : 0.0f;
    for (int m = (int)(blockIdx.y * blockDim.y + threadIdx.y); m < M; m += (int)(gridDim.y * blockDim.y)) {
        size_t idx = (size_t)m * N + n;
        float v = x[idx] + bv;
        x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    }
}

// Fused GatedAttention (softmax/sigmoid/none) * y + optional Transpose + Residual Add into res!
// y and g_logits: [BC, R, K]. res: [BC, K, R] if do_transpose else [BC, R, K].
extern "C" __global__ void ts_ttm_gate_add_f32(
    const float* __restrict__ y,
    const float* __restrict__ g_logits,
    const float* __restrict__ g_bias,
    float* __restrict__ res,
    int BC, int R, int K, int do_transpose, int gate_mode)
{
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x;
    __shared__ float sm[4];
    for (int bc = (int)blockIdx.y; bc < BC; bc += (int)gridDim.y) {
        size_t row_off = ((size_t)bc * R + r) * K;
        const float* yr = y + row_off;

        if (gate_mode == 0 && g_logits) {
            const float* gr = g_logits + row_off;
            float mv = -1e30f;
            for (int k = tid; k < K; k += blockDim.x) mv = fmaxf(mv, gr[k] + (g_bias ? g_bias[k] : 0.0f));
            for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xffffffff, mv, o));
            if ((tid & 31) == 0) sm[tid >> 5] = mv;
            __syncthreads();
            if (tid == 0) {
                float m = -1e30f;
                for (int i = 0; i < (blockDim.x >> 5); ++i) m = fmaxf(m, sm[i]);
                sm[0] = m;
            }
            __syncthreads();
            float gmax = sm[0];
            float se = 0.0f;
            for (int k = tid; k < K; k += blockDim.x) {
                se += expf(gr[k] + (g_bias ? g_bias[k] : 0.0f) - gmax);
            }
            for (int o = 16; o > 0; o >>= 1) se += __shfl_down_sync(0xffffffff, se, o);
            if ((tid & 31) == 0) sm[tid >> 5] = se;
            __syncthreads();
            if (tid == 0) {
                float t = 0.0f;
                for (int i = 0; i < (blockDim.x >> 5); ++i) t += sm[i];
                sm[0] = 1.0f / fmaxf(t, 1e-30f);
            }
            __syncthreads();
            float inv_s = sm[0];
            for (int k = tid; k < K; k += blockDim.x) {
                float val = yr[k] * (expf(gr[k] + (g_bias ? g_bias[k] : 0.0f) - gmax) * inv_s);
                size_t dst_idx = do_transpose ? (((size_t)bc * K + k) * R + r) : (row_off + k);
                res[dst_idx] += val;
            }
            __syncthreads();
        } else if (gate_mode == 1 && g_logits) {
            const float* gr = g_logits + row_off;
            for (int k = tid; k < K; k += blockDim.x) {
                float gl = gr[k] + (g_bias ? g_bias[k] : 0.0f);
                float val = yr[k] / (1.0f + expf(-gl));
                size_t dst_idx = do_transpose ? (((size_t)bc * K + k) * R + r) : (row_off + k);
                res[dst_idx] += val;
            }
        } else {
            for (int k = tid; k < K; k += blockDim.x) {
                float val = yr[k];
                size_t dst_idx = do_transpose ? (((size_t)bc * K + k) * R + r) : (row_off + k);
                res[dst_idx] += val;
            }
        }
    }
}

// Fused Unscale + Transpose [B, C, H] -> [B, H, C] (FP32 or FP16)
extern "C" __global__ void ts_ttm_unscale_out_f32(
    const float* __restrict__ head_bc_h,
    const float* __restrict__ loc_bc,
    const float* __restrict__ scale_bc,
    void* __restrict__ pred_out,
    int B, int C, int H, int out_is_f16)
{
    int h = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int c = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    if (h >= H || c >= C || b >= B) return;
    size_t bc = (size_t)b * C + c;
    float v = head_bc_h[bc * H + h] * scale_bc[bc] + loc_bc[bc];
    size_t dst = ((size_t)b * H + h) * C + c;
    if (out_is_f16) reinterpret_cast<__half*>(pred_out)[dst] = __float2half(v);
    else reinterpret_cast<float*>(pred_out)[dst] = v;
}

extern "C" __global__ void ts_copy_f32_to_out(
    const float* __restrict__ src, void* __restrict__ dst, int n, int out_is_f16)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    if (out_is_f16) reinterpret_cast<__half*>(dst)[i] = __float2half(src[i]);
    else reinterpret_cast<float*>(dst)[i] = src[i];
}

// =========================================================================
// TTM-R2 in one launch: a block computes one channel of one series, from the past values to the forecast
// =========================================================================
// The network is a chain of about fifty small products, where separate launches cost several times more than the
// arithmetic. No block needs a value of another one, so the blocks never wait for each other and all intermediate values
// stay in shared memory.
//
// Tensor cores compute the mixers. Every FP32 factor is a sum of two FP16 numbers, w = wh + wl and x = xh + xl, and the
// product is wh xh + wl xh + wh xl in FP32. The term left out is below 2^-22 of the result. Of wl only eight bits are there: the
// weights come from L2, which is what the large products wait for, and a weight is within 2^-14 of its value even so.
//
// What limits the kernel: the weights that come from L2 for the large products, and the number of instructions elsewhere, since
// six warps share a scheduler. So warps without work fetch small weights ahead of time, and the passes over rows are few.
constexpr int TTM_MAX_WARPS = 24, TTM_MAX_LAYERS = 16, TTM_MAX_D = 384;

// Rows of FP32 values in shared memory have this many unused values after them. The rows of the model have multiples of 16
// values, so without these the lanes that read a column would all want one or two of the 32 banks, one after the other.
constexpr int TTM_GAP = 5;
constexpr int TTM_SHARED_D = 96;  // the products of shorter rows take less time than an exchange

// tf_ts_fm_engine.cpp declares the same fields in the same order.
struct TtmHalfLayer {
    const uint4 *fc1, *fc2, *gate;  // from ts_ttm_split. The gate is folded into fc2, so that both read the hidden values.
                                    // In a feature mixer it follows fc2, and gate_b follows fc2_b, as if they were more rows.
    const float *ln_w, *ln_b, *fc1_b, *fc2_b, *gate_b;
};
struct TtmLayer {
    TtmHalfLayer patch, feature;
    const char* small;  // everything except the products over the features, in one piece
    int small_bytes, S, D;
};
struct TtmNet {
    TtmLayer layers[TTM_MAX_LAYERS];  // the encoder, then the decoder
    const uint4 *patch_w, *adapter_w;  // from ts_ttm_split
    const float *patch_b, *adapter_b, *head_w, *head_b;
    int encoder_layers, all_layers, expansion, gate_mode;
    int context, patches, patch_length, stride, start, D, decoder_D, horizon;
    int x_at, hidden_at, y_at, gate_at, row_at, part_at;  // bytes in shared memory
    int board_size;  // the most values of one exchange
    float eps, min_scale;
};
__constant__ TtmNet ts_ttm_net;

// Weights are in tiles of 16 x 16. A tile has 16 bytes of high halves for each lane of a warp, in the order in which the product
// takes them, and after those, in the same order, one byte for each low half: its sign, its exponent and two bits.
constexpr int TTM_TILE = 768;
constexpr float TTM_LOW = 2048.0f;  // low halves are multiplied by this, so that they do not leave the range of FP16
struct TtmWeights { uint4 high; uint2 low; };

__device__ __forceinline__ TtmWeights ttm_weights(const uint4* w, int tile) {
    const char* at = reinterpret_cast<const char*>(w) + tile * TTM_TILE;
    const int lane = threadIdx.x & 31;
    return { *reinterpret_cast<const uint4*>(at + lane * 16), *reinterpret_cast<const uint2*>(at + 512 + lane * 8) };
}

// FP32 [N, K] -> tiles. dst holds zeros where 16 does not divide N or K.
extern "C" __global__ void ts_ttm_split(const float* __restrict__ src, unsigned char* __restrict__ dst, int N, int K) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N * K) return;
    const int n = i / K, k = i % K, lane = (n & 7) * 4 + ((k & 7) >> 1), place = ((n >> 3) & 1) * 2 + ((k >> 3) & 1) * 4 + (k & 1);
    unsigned char* at = dst + ((n >> 4) * ((K + 15) / 16) + (k >> 4)) * TTM_TILE;
    const __half high = __float2half_rn(src[i]), low = __float2half_rn((src[i] - __half2float(high)) * TTM_LOW);
    const unsigned bits = reinterpret_cast<const unsigned short&>(low);
    reinterpret_cast<__half*>(at + lane * 16)[place] = high;
    at[512 + lane * 8 + place] = (unsigned char)((bits + 127 + ((bits >> 8) & 1)) >> 8);
}

// The other factor has groups of eight rows, and in a group sixteen bytes for each lane and 16 columns. This writes one tile from
// the lanes that computed it: a lane has two rows next to each other, and the columns n and n + 8 of both.
__device__ __forceinline__ void ttm_put(uint4* x, int k_tiles, int group, int tile, const float* v) {
    const int lane = threadIdx.x & 31, n = lane >> 2;
    __half* at = reinterpret_cast<__half*>(x + (group * k_tiles + tile) * 32 + (lane & 3) * 8 + (n >> 1)) + (n & 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half high = __float2half_rn(v[i]);
        __half* to = at + (i & 1) * 32 + (i >> 1) * 2;
        to[0] = high;
        to[4] = __float2half_rn((v[i] - __half2float(high)) * TTM_LOW);
    }
}

// Four values as the lanes of a product hold them: the high halves in x and y, the low ones in z and w
__device__ __forceinline__ uint4 ttm_pairs(const float* v) {
    const __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    const __half2 c = __floats2half2_rn((v[0] - __low2float(a)) * TTM_LOW, (v[1] - __high2float(a)) * TTM_LOW);
    const __half2 d = __floats2half2_rn((v[2] - __low2float(b)) * TTM_LOW, (v[3] - __high2float(b)) * TTM_LOW);
    return make_uint4(reinterpret_cast<const unsigned&>(a), reinterpret_cast<const unsigned&>(b), reinterpret_cast<const unsigned&>(c), reinterpret_cast<const unsigned&>(d));
}

// A launch has blocks of 24 warps, or of 12 when it has more series than the card has SMs: an SM holds two of those.
__device__ __forceinline__ int ttm_warps() { return blockDim.x >> 5; }

// 1 / v to the last bit but one. The exactly rounded one is a routine of its own.
__device__ __forceinline__ float ttm_inverse(float v) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// id / n for small numbers, without the slow division of integers
__device__ __forceinline__ int ttm_quotient(int id, int n) { return (int)(((float)id + 0.5f) * ttm_inverse((float)n)); }

// tf_geluf without its branch and its division: far from zero the exponential vanishes by itself.
__device__ __forceinline__ float ttm_gelu(float x) {
    const float a = fabsf(x) * 0.7071067811865475244f, t = ttm_inverse(1.0f + 0.3275911f * a);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return 0.5f * (x + fabsf(x) * (1.0f - poly * __expf(-a * a)));
}

// A read whose value only the end of the kernel looks at. The compiler would drop it, and only real reads fill L1.
__device__ __forceinline__ unsigned ttm_touch(const void* from) {
    unsigned v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(from));
    return v;
}

// Runs step(id) for all ids below n, one warp for each. Then all wait.
template <typename F>
__device__ __forceinline__ void ttm_items(int n, F&& step) {
    for (int id = threadIdx.x >> 5; id < n; id += ttm_warps()) step(id);
    __syncthreads();
}

// Sixteen columns of eight rows, sixteen values of k: adds wh xh to c, and the two small products to e
__device__ __forceinline__ void ttm_multiply(float* c, float* e, const TtmWeights& w, const uint4& v) {
    const uint4& h = w.high;
    const unsigned l0 = __byte_perm(w.low.x, 0, 0x1404), l1 = __byte_perm(w.low.x, 0, 0x3424), l2 = __byte_perm(w.low.y, 0, 0x1404), l3 = __byte_perm(w.low.y, 0, 0x3424);
    tf_mma_m16n8k16_f16_f32_compat(c[0], c[1], c[2], c[3], h.x, h.y, h.z, h.w, v.x, v.y, c[0], c[1], c[2], c[3]);
    tf_mma_m16n8k16_f16_f32_compat(e[0], e[1], e[2], e[3], l0, l1, l2, l3, v.x, v.y, e[0], e[1], e[2], e[3]);
    tf_mma_m16n8k16_f16_f32_compat(e[0], e[1], e[2], e[3], h.x, h.y, h.z, h.w, v.z, v.w, e[0], e[1], e[2], e[3]);
}

// x W^T for x of so many rows and K columns, and W of N rows. A warp computes eight rows and sixteen columns. Where that leaves
// warps without work, up to four of them share the sum over k. From one tile of W to the one below it are stride tiles.
//
// store(group, tile, sums, biases) gets the four values that a lane has.
template <typename F>
__device__ __forceinline__ void ttm_product(const uint4* w, int stride, const float* bias, const uint4* x, int rows, int N, int K, float4* partial, F&& store) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = ttm_warps();
    const int groups = (rows + 7) >> 3, k_tiles = (K + 15) >> 4, items = groups * ((N + 15) >> 4);
    int parts = 1;
#pragma unroll
    for (int p = 2; p <= 4; ++p) if (items * p <= warps && p <= k_tiles) parts = p;
    const int per_part = parts == 1 ? k_tiles : ttm_quotient(k_tiles + parts - 1, parts), all = items * parts;
    for (int id = warp; id < all; id += warps) {
        const int part = parts == 1 ? 0 : ttm_quotient(id, items), item = id - part * items;
        const int tile = ttm_quotient(item, groups), group = item - tile * groups, n = tile * 16 + (lane >> 2);
        const int first = part * per_part, count = min(per_part, k_tiles - first), from = tile * stride + first;
        const uint4* xt = x + (group * k_tiles + first) * 32 + lane;
        const float add[2] = {bias[min(n, N - 1)], bias[min(n + 8, N - 1)]};
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // The next weights are always on their way. More of them at a time do not come sooner: an SM gets about 30 bytes per cycle.
        TtmWeights next = {};
        if (count > 0) next = ttm_weights(w, from);
        for (int k = 0; k < count; ++k) {
            const TtmWeights now = next;
            if (k + 1 < count) next = ttm_weights(w, from + k + 1);
            ttm_multiply(c, e, now, xt[k * 32]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = fmaf(e[i], 1.0f / TTM_LOW, c[i]);
        if (parts > 1) {  // here every warp has one part at most
            float4* at = partial + (part - 1) * items * 32 + item * 32 + lane;
            if (part > 0) at[0] = make_float4(c[0], c[1], c[2], c[3]);
            __syncthreads();
            if (part > 0) break;
            for (int p = 1; p < parts; ++p) {
                at += items * 32;
                c[0] += at[0].x; c[1] += at[0].y; c[2] += at[0].z; c[3] += at[0].w;
            }
        }
        store(group, tile, c, add);
    }
    if (parts > 1 && warp >= all) __syncthreads();
    __syncthreads();
}

// Runs step(i, column) for the columns first, first + width, ... of a row of D values. The loop is unrolled, so what step keeps
// in arrays stays in registers.
template <typename F>
__device__ __forceinline__ void ttm_row(int D, int first, int width, F&& step) {
#pragma unroll
    for (int i = 0; i < TTM_MAX_D / 32; ++i) {
        if (first + i * width >= D) break;
        step(i, first + i * width);
    }
}

// S rows of D values, one warp for a row or for two short ones, so all values of a row stay in registers. With y, first ends the
// mixer over the features: res += y * weight, where the weights of a row are the softmax (mode 0) or the sigmoid (mode 1) of its
// logits. stat gets (mean, 1 / deviation) of every row of res.
//
// That leaves warps without work. They bring what the next steps read into L1, every sector once: from L2 it would come again
// for each warp that reads it, and an SM gets only about 27 bytes per cycle from there.
__device__ __forceinline__ unsigned ttm_rows(const float* y, const float* logits, int mode, float* res, float2* stat, int S, int D, float eps, const char* next, int bytes) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, bits = D <= 64 ? 4 : 5, width = 1 << bits, first = lane & (width - 1);
    const int busy = (S + (32 >> bits) - 1) >> (5 - bits);
    const float share = ttm_inverse((float)D);
    unsigned fetched = 0u;
    for (int at = ((warp - busy) * 32 + lane) * 32, all = (ttm_warps() - busy) * 1024; warp >= busy && at < bytes; at += 4 * all) {
        unsigned v[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int i = 0; i < 4; ++i) if (at + i * all < bytes) v[i] = ttm_touch(next + at + i * all);
        fetched ^= v[0] ^ v[1] ^ v[2] ^ v[3];
    }
    for (int id = warp; id < busy; id += ttm_warps()) {
        const int row = (id << (5 - bits)) + (lane >> bits);
        const bool here = row < S;
        const int N = here ? D : 0;
        float* own = res + row * (D + TTM_GAP);
        const auto over = [&](float v) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) { const float r = __shfl_xor_sync(0xffffffffu, v, o); if (o < width) v += r; }
            return v;
        };
        float v[TTM_MAX_D / 32] = {}, sum = 0.0f, square = 0.0f;
        ttm_row(N, first, width, [&](int i, int d) { v[i] = own[d]; });
        if (y) {
            const float *from = y + row * (D + TTM_GAP), *logit = logits + row * (D + TTM_GAP);
            float g[TTM_MAX_D / 32] = {}, top = -INFINITY, total = 0.0f;
            if (mode == 0) {
                ttm_row(N, first, width, [&](int i, int d) { g[i] = logit[d]; top = fmaxf(top, g[i]); });
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) { const float r = __shfl_xor_sync(0xffffffffu, top, o); if (o < width) top = fmaxf(top, r); }
                ttm_row(N, first, width, [&](int i, int) { g[i] = __expf(g[i] - top); total += g[i]; });
                total = ttm_inverse(over(total));
            }
            ttm_row(N, first, width, [&](int i, int d) {
                const float weight = mode == 0 ? g[i] * total : mode == 1 ? ttm_inverse(1.0f + expf(-logit[d])) : 1.0f;
                own[d] = v[i] = fmaf(from[d], weight, v[i]);
            });
        }
        ttm_row(N, first, width, [&](int i, int) { sum += v[i]; });
        const float mean = over(sum) * share;
        ttm_row(N, first, width, [&](int i, int) { const float r = v[i] - mean; square = fmaf(r, r, square); });
        const float inverse = rsqrtf(fmaf(over(square), share, eps));
        if (here && first == 0) stat[row] = make_float2(mean, inverse);
    }
    __syncthreads();
    return fetched;
}

// Four values of a factor, as a lane keeps them: eight rows of the group, sixteen columns of the tile
template <typename F>
__device__ __forceinline__ uint4 ttm_four(int group, int tile, F&& value) {
    const int lane = threadIdx.x & 31;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = value(group * 8 + (lane >> 2), tile * 16 + (lane & 3) * 2 + (j & 1) + (j >> 1) * 8);
    return ttm_pairs(v);
}

// A factor of R rows and K columns from value(row, column)
template <typename F>
__device__ __forceinline__ void ttm_factor(uint4* x, int R, int K, F&& value) {
    const int groups = (R + 7) >> 3, tiles = (K + 15) >> 4;
    ttm_items(groups * tiles, [&](int id) {
        const int tile = ttm_quotient(id, groups), group = id - tile * groups;
        x[(group * tiles + tile) * 32 + (threadIdx.x & 31)] = ttm_four(group, tile, [&](int row, int k) { return row < R && k < K ? value(row, k) : 0.0f; });
    });
}

// Nothing limits the size of these rows, so each is multiplied by a power of two that puts its largest value below 2^14.
// stat gets that power and its inverse.
__device__ __forceinline__ void ttm_scale(const float* from, int S, int K, float2* stat) {
    const int lane = threadIdx.x & 31;
    ttm_items(S, [&](int s) {
        float top = 0.0f;
        for (int k = lane; k < K; k += 32) top = fmaxf(top, fabsf(from[s * (K + TTM_GAP) + k]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        const int e = max((int)(__float_as_uint(top) >> 23) - 127, -100);
        if (lane == 0) stat[s] = make_float2(__uint_as_float((unsigned)(127 + 13 - e) << 23), __uint_as_float((unsigned)(127 - 13 + e) << 23));
    });
}

// The mixer over the S patches, from the residual to the residual. Its rows are the features, eight for a warp at a time.
__device__ __forceinline__ void ttm_patch_mix(const TtmHalfLayer& m, int expansion, int mode, const float2* stat, float* res, uint4* hidden, float* y, float* logits, int S, int D) {
    const int lane = threadIdx.x & 31, H = S * expansion, groups = (D + 7) >> 3, s_tiles = (S + 15) >> 4, h_tiles = (H + 15) >> 4;
    ttm_items(groups * h_tiles, [&](int id) {
        const int tile = ttm_quotient(id, groups), group = id - tile * groups, n = tile * 16 + (lane >> 2);
        const int d = min(group * 8 + (lane >> 2), D - 1);
        const float add[2] = {m.fc1_b[min(n, H - 1)], m.fc1_b[min(n + 8, H - 1)]}, ln_w = m.ln_w[d], ln_b = m.ln_b[d];
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < s_tiles; ++k) {
            const TtmWeights w = ttm_weights(m.fc1, tile * s_tiles + k);
            ttm_multiply(c, e, w, ttm_four(group, k, [&](int, int s) { return s < S ? fmaf((res[s * (D + TTM_GAP) + d] - stat[s].x) * stat[s].y, ln_w, ln_b) : 0.0f; }));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) c[i] = ttm_gelu(fmaf(e[i], 1.0f / TTM_LOW, c[i]) + add[i >> 1]);
        ttm_put(hidden, h_tiles, group, tile, c);
    });
    // The values and their logits
    const int items = groups * s_tiles;
    ttm_items(mode == 2 ? items : items * 2, [&](int id) {
        const bool gate = id >= items;
        const int item = gate ? id - items : id, tile = ttm_quotient(item, groups), group = item - tile * groups, n = tile * 16 + (lane >> 2);
        const uint4 *w = gate ? m.gate : m.fc2, *own = hidden + group * h_tiles * 32 + lane;
        const float* bias = gate ? m.gate_b : m.fc2_b;
        const float add[2] = {bias[min(n, S - 1)], bias[min(n + 8, S - 1)]};
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < h_tiles; ++k) ttm_multiply(c, e, ttm_weights(w, tile * h_tiles + k), own[k * 32]);
        float* to = gate ? logits : y;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int s = n + (i >> 1) * 8, d = group * 8 + (lane & 3) * 2 + (i & 1);
            if (s < S && d < D) to[s * (D + TTM_GAP) + d] = fmaf(e[i], 1.0f / TTM_LOW, c[i]) + add[i >> 1];
        }
    });
    // 8, 16 or 32 lanes share a feature, and every lane has two features at a time, to use the time that it waits.
    const int bits = S <= 8 ? 3 : S <= 16 ? 4 : 5, width = 1 << bits, per_warp = 32 >> bits, first = lane & (width - 1);
    const auto place = [&](int s, int d) { return s < S && d < D ? s * (D + TTM_GAP) + d : -1; };
    ttm_items((D + 2 * per_warp - 1) >> (6 - bits), [&](int id) {
        const int feature = id * 2 * per_warp + (lane >> bits);
        const int at[4] = {place(first, feature), place(first, feature + per_warp), place(first + width, feature), place(first + width, feature + per_warp)};
        float g[4] = {0.0f, 0.0f, 0.0f, 0.0f}, share[2] = {1.0f, 1.0f};
        if (mode == 0) {
            float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int j = 0; j < 4; ++j) if (at[j] >= 0) { g[j] = logits[at[j]]; top[j & 1] = fmaxf(top[j & 1], g[j]); }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float r0 = __shfl_xor_sync(0xffffffffu, top[0], o), r1 = __shfl_xor_sync(0xffffffffu, top[1], o);
                if (o < width) { top[0] = fmaxf(top[0], r0); top[1] = fmaxf(top[1], r1); }
            }
            share[0] = share[1] = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) if (at[j] >= 0) { g[j] = __expf(g[j] - top[j & 1]); share[j & 1] += g[j]; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float r0 = __shfl_xor_sync(0xffffffffu, share[0], o), r1 = __shfl_xor_sync(0xffffffffu, share[1], o);
                if (o < width) { share[0] = share[0] + r0; share[1] = share[1] + r1; }
            }
            share[0] = ttm_inverse(share[0]); share[1] = ttm_inverse(share[1]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) if (at[j] >= 0) {
            const float weight = mode == 0 ? g[j] * share[j & 1] : mode == 1 ? ttm_inverse(1.0f + expf(-logits[at[j]])) : 1.0f;
            res[at[j]] += y[at[j]] * weight;
        }
    });
}

// While most SMs have no series, two blocks share the wide products of a series, since most of their time goes to weights from L2.
// Each of the two has all other values of the series and computes them again.
//
// There is no barrier between them. A result travels in one 64-bit word with the number of its exchange, and the reader loads the
// word until that number arrives. A block writes exchange n over its exchange n - 2. By then it has read exchange n - 1 of the
// other block, which writes that only after it has read all of exchange n - 2.
struct TtmBoard {
    unsigned long long* words;  // of the first block of the two
    int size;                   // of the part of one block in one exchange
    unsigned number;            // of the exchange

    __device__ __forceinline__ unsigned long long* at(int member, int item) const {
        return words + (size_t)(member * 2 + (number & 1)) * size + item * 128 + (threadIdx.x & 31) * 4;
    }
    __device__ __forceinline__ void put(int member, int item, const float* v) const {
        volatile unsigned long long* to = at(member, item);
#pragma unroll
        for (int i = 0; i < 4; ++i) to[i] = (unsigned long long)number << 32 | __float_as_uint(v[i]);
    }
    __device__ __forceinline__ void get(int member, int item, float* v) const {
        const unsigned long long* from = at(member, item);
        unsigned long long w[4];
        do {
            asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(w[0]), "=l"(w[1]) : "l"(from));
            asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(w[2]), "=l"(w[3]) : "l"(from + 2));
        } while ((unsigned)(w[0] >> 32) != number || (unsigned)(w[1] >> 32) != number || (unsigned)(w[2] >> 32) != number || (unsigned)(w[3] >> 32) != number);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __uint_as_float((unsigned)w[i]);
    }
};

extern "C" __global__ void __launch_bounds__(TTM_MAX_WARPS * 32) ts_ttm_whole(
    const float* __restrict__ past, const uint8_t* __restrict__ mask, float* __restrict__ pred, float* __restrict__ out_loc,
    float* __restrict__ out_scale, float* __restrict__ encoded, float* __restrict__ decoded, int L, int C, unsigned long long* words, int blocks, unsigned number)
{
    extern __shared__ __align__(16) unsigned char shared[];
    __shared__ float part[2][TTM_MAX_WARPS];
    const TtmNet& m = ts_ttm_net;
    float *res = reinterpret_cast<float*>(shared), *y = reinterpret_cast<float*>(shared + m.y_at);
    float* logits = reinterpret_cast<float*>(shared + m.gate_at);
    float4* partial = reinterpret_cast<float4*>(shared + m.part_at);
    uint4 *x = reinterpret_cast<uint4*>(shared + m.x_at), *hidden = reinterpret_cast<uint4*>(shared + m.hidden_at);
    float2* stat = reinterpret_cast<float2*>(shared + m.row_at);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, threads = blockDim.x;
    const int shift = blocks >> 1, member = blockIdx.x & shift, index = blockIdx.x >> shift, series = index / C, channel = index % C;  // blocks is 1 or 2
    TtmBoard board = { words + (size_t)index * 4 * m.board_size, m.board_size, number };

    unsigned fetched = 0u;

    // Mean and deviation of the values that were observed
    const int missing = max(m.context - L, 0), skipped = max(L - m.context, 0);
    auto value = [&](int t, float& seen) {
        if (t < missing) { seen = mask ? 0.0f : 1.0f; return 0.0f; }
        const size_t at = ((size_t)series * L + skipped + t - missing) * C + channel;
        seen = !mask || mask[at] ? 1.0f : 0.0f;
        return past[at];
    };
    auto block_sum = [&](float v, int k) {
        v = tf_warp_sum(v);
        if (lane == 0) part[k][warp] = v;
        __syncthreads();
        v = warp == 0 && lane < ttm_warps() ? part[k][lane] : 0.0f;
        if (warp == 0) {
            v = tf_warp_sum(v);
            if (lane == 0) part[k][0] = v;
        }
        __syncthreads();
        return part[k][0];
    };
    float sum = 0.0f, count = 0.0f;
    for (int t = tid; t < m.context; t += threads) {
        float seen; const float v = value(t, seen);
        sum += v * seen;
        count += seen;
    }
    count = mask ? fmaxf(block_sum(count, 1), 1.0f) : (float)m.context;
    const float loc = block_sum(sum, 0) / count;
    __syncthreads();
    sum = 0.0f;
    for (int t = tid; t < m.context; t += threads) {
        float seen; const float v = (value(t, seen) - loc) * seen;
        sum = fmaf(v, v, sum);
    }
    const float scale = sqrtf(block_sum(sum, 0) / count + m.min_scale), inverse = 1.0f / scale;
    if (tid == 0 && member == 0) {
        out_loc[index] = loc;
        out_scale[index] = scale;
    }
    // The values of the patches, side by side
    for (int i = tid; i < m.patches * m.patch_length; i += threads) {
        const int p = ttm_quotient(i, m.patch_length);
        float seen;
        y[i + p * TTM_GAP] = (value(m.start + p * (m.stride - m.patch_length) + i, seen) - loc) * inverse;
    }
    __syncthreads();

    int length = m.D;  // of the rows that res has now
    auto give = [&](float* to, int D) {
        const int n = m.patches * D;
        if (to && member == 0) for (int i = tid; i < n; i += threads) to[(size_t)index * n + i] = res[i + ttm_quotient(i, length) * TTM_GAP];
    };
    // One loop over all products, so that the code of a product is there once: the instructions of a longer kernel would come from
    // L2 again in every layer, and that takes longer than the arithmetic.
    enum { EMBED, ADAPT, PATCHES, FC1, FC2 };
    bool ready = false;  // stat belongs to res
    for (int l = 0, step = EMBED; l < m.all_layers;) {
        const TtmLayer& layer = m.layers[l];
        const TtmHalfLayer& f = layer.feature;
        const bool scaled = step <= ADAPT;
        const int S = scaled ? m.patches : layer.S, D = step == EMBED ? m.D : step == ADAPT ? m.decoder_D : layer.D, H = D * m.expansion;
        // The layers cut the same values into rows of different lengths.
        const int wanted = step == ADAPT ? m.D : step == PATCHES || step == FC1 ? D : length;
        if (wanted != length) {
            for (int i = tid; i < S * wanted; i += threads) y[i + ttm_quotient(i, wanted) * TTM_GAP] = res[i + ttm_quotient(i, length) * TTM_GAP];
            __syncthreads();
            float* const other = res;
            res = y; y = other;
            length = wanted;
        }
        if ((step == PATCHES || step == FC1) && !ready) {
            fetched ^= ttm_rows(nullptr, nullptr, 2, res, stat, S, D, m.eps, step == PATCHES ? layer.small : (const char*)f.fc1, step == PATCHES ? layer.small_bytes : D <= 64 ? ((D + 15) >> 4) * ((H + 15) >> 4) * TTM_TILE : 0);
        }
        ready = false;
        if (step == PATCHES) {
            ttm_patch_mix(layer.patch, m.expansion, m.gate_mode, stat, res, hidden, y, logits, S, D);
            step = FC1;
            continue;
        }
        const int d_tiles = (D + 15) >> 4, all_tiles = step == FC2 && m.gate_mode != 2 ? 2 * d_tiles : d_tiles;  // fc2, then its gate
        const int N = step == FC1 ? H : step == FC2 ? all_tiles * 16 : D, K = step == EMBED ? m.patch_length : step == ADAPT ? m.D : step == FC2 ? H : D;
        if (scaled) ttm_scale(step == EMBED ? y : res, S, K, stat);
        if (step < FC2) {
            const float* from = step == EMBED ? y : res;
            ttm_factor(x, S, K, [&](int s, int k) {
                const float v = from[s * (K + TTM_GAP) + k];
                return scaled ? v * stat[s].x : fmaf((v - stat[s].x) * stat[s].y, f.ln_w[k], f.ln_b[k]);
            });
        }
        const uint4* w = step == EMBED ? m.patch_w : step == ADAPT ? m.adapter_w : step == FC1 ? f.fc1 : f.fc2;
        const float* bias = step == EMBED ? m.patch_b : step == ADAPT ? m.adapter_b : step == FC1 ? f.fc1_b : f.fc2_b;
        // One of two blocks has half of the hidden values: it computes these rows of fc1, and a part of every sum of fc2.
        const bool shared_work = blocks == 2 && !scaled && D >= TTM_SHARED_D;
        const int stride = (K + 15) >> 4, h_tiles = (H + 15) >> 4, own = shared_work ? (h_tiles + 1) >> 1 : h_tiles;
        const int start = shared_work ? member * own : 0, own_H = max(min(own * 16, H - start * 16), 0);
        const float with_bias = step == FC2 && start > 0 ? 0.0f : 1.0f;
        w = reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(w) + (step == FC1 ? start * stride : step == FC2 ? start : 0) * TTM_TILE);
        const int groups = (S + 7) >> 3;
        // Where the values of a lane go, for eight rows and sixteen columns of a warp
        const auto keep = [&](int group, int tile, const float* v) {
            const bool gate = step == FC2 && tile >= d_tiles;
            const int row = group * 8 + (lane & 3) * 2, n = (gate ? tile - d_tiles : tile) * 16 + (lane >> 2);
            float* to = (step != FC2 ? res : gate ? logits : y) + row * (D + TTM_GAP) + n;
#pragma unroll
            for (int i = 0; i < 4; ++i) if (row + (i & 1) < S && n + (i >> 1) * 8 < D) to[(i & 1) * (D + TTM_GAP) + (i >> 1) * 8] = v[i];
        };
        ttm_product(w, stride, step == FC1 ? bias + start * 16 : bias, step == FC2 ? hidden : x, S, step == FC1 ? own_H : N, step == FC2 ? own_H : K, partial, [&](int group, int tile, float* v, const float* add) {
            const int row = group * 8 + (lane & 3) * 2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = fmaf(v[i], scaled && row + (i & 1) < S ? stat[row + (i & 1)].y : 1.0f, add[i >> 1] * with_bias);
                if (step == FC1) v[i] = ttm_gelu(v[i]);
            }
            if (step == FC1) ttm_put(hidden, (own_H + 15) >> 4, group, tile, v);
            else keep(group, tile, v);
            if (step == FC2 && shared_work) board.put(member, tile * groups + group, v);
        });
        if (step == FC2 && shared_work) {
            ttm_items(all_tiles * groups, [&](int id) {
                const int tile = ttm_quotient(id, groups), group = id - tile * groups;
                const bool gate = tile >= d_tiles;
                const int row = group * 8 + (lane & 3) * 2, n = (gate ? tile - d_tiles : tile) * 16 + (lane >> 2);
                const float* from = (gate ? logits : y) + row * (D + TTM_GAP) + n;
                float v[4];
                board.get(1 - member, id, v);
#pragma unroll
                for (int i = 0; i < 4; ++i) if (row + (i & 1) < S && n + (i >> 1) * 8 < D) v[i] += from[(i & 1) * (D + TTM_GAP) + (i >> 1) * 8];
                keep(group, tile, v);
            });
            ++board.number;
        }
        if (step == ADAPT) length = D;
        if (step == FC1) { step = FC2; continue; }
        if (step == FC2) {
            ++l;
            ready = l < m.all_layers && l != m.encoder_layers && m.layers[l].S == S && m.layers[l].D == D;
            fetched ^= ttm_rows(y, logits, m.gate_mode, res, stat, S, D, m.eps, l < m.all_layers ? m.layers[l].small : nullptr, l < m.all_layers ? m.layers[l].small_bytes : 0);
            if (l == m.encoder_layers) {
                give(encoded, m.D);
                if (m.adapter_w) { step = ADAPT; continue; }
            }
        }
        step = l < m.all_layers && m.layers[l].S > 1 ? PATCHES : FC1;
    }
    const int flat = m.patches * m.decoder_D;
    give(decoded, m.decoder_D);
    for (int i = tid; i < flat; i += threads) y[i] = res[i + ttm_quotient(i, length) * TTM_GAP];
    __syncthreads();

    // Forecast: a warp computes four of its values together, two groups of 128 inputs at a time
    constexpr int TOGETHER = 4;
    const int half = (m.horizon / TOGETHER + 1) / 2 * TOGETHER, begin = member * half, end = blocks == 2 && member == 0 ? half : m.horizon;
    for (int first = begin + warp * TOGETHER; first < end; first += ttm_warps() * TOGETHER) {
        float v[TOGETHER];
#pragma unroll
        for (int i = 0; i < TOGETHER; ++i) v[i] = 0.0f;
        for (int k = lane * 4; k < flat; k += 256) {
            float4 w[2][TOGETHER] = {};
#pragma unroll
            for (int j = 0; j < 2; ++j) if (k + j * 128 < flat)
#pragma unroll
                for (int i = 0; i < TOGETHER; ++i)
                    w[j][i] = *reinterpret_cast<const float4*>(m.head_w + (size_t)min(first + i, m.horizon - 1) * flat + k + j * 128);
#pragma unroll
            for (int j = 0; j < 2; ++j) if (k + j * 128 < flat) {
                const float4 in = *reinterpret_cast<const float4*>(y + k + j * 128);
#pragma unroll
                for (int i = 0; i < TOGETHER; ++i) v[i] += tf_dot4(in, w[j][i]);
            }
        }
#pragma unroll
        for (int i = 0; i < TOGETHER; ++i) {
            v[i] = tf_warp_sum(v[i]);
            const int h = first + i;
            if (lane == i && h < end) pred[((size_t)series * m.horizon + h) * C + channel] = fmaf(v[i] + m.head_b[h], scale, loc);
        }
    }
    if (fetched == 0x9e3779b9u && m.all_layers == 0) out_loc[index] = 0.0f;  // never true, but the compiler keeps the loads for it
}

#ifdef TTS_D
// =========================================================================
// TTM-R2 for more series than the card has SMs: a block computes G series together
// =========================================================================
// In ts_ttm_whole every block loads all weights for one series, and an SM gets only about 30 bytes per cycle from L2. Here each tile of
// weights meets the values of all series of the block, so the tensor cores have work while the next tile is on its way.
//
// Tensor cores compute every product twice. The first time each factor f is an FP16 number g close to it. The second time it is
// g + 32 (f - g), also rounded to FP16. This one is off by 31 times as much and to the other side. The error of a product is linear in
// those of its factors, except for terms below 2^-17, so the line through both results leads to the product in FP32:
// first + (second - first) / 32.
//
// The 192 values of a patch are twelve pieces of 16, one for each warp, and a warp has its piece of all patches of all series. A
// layer cuts each patch into 4, 2 or 1 rows, so a row is 3, 6 or 12 pieces. All values are always in the same place, whatever the
// length of the rows: piece q K + c belongs to row q of its patch, where it is number c of K.
//
// The engine sets the sizes: TTS_D and TTS_DEC values of a patch in the encoder and the decoder, TTS_LEN, TTS_STRIDE, TTS_START and
// TTS_L for the input, TTS_OUT, TTS_LAYERS with TTS_ENCODER of them before the decoder. There are 8 patches, and both mixers have
// hidden layers of twice the size.
constexpr int TTS_WARPS = 12, TTS_TILE = 768, TTS_PIECES = TTS_D / 16, TTS_DEC_PIECES = TTS_DEC / 16;
constexpr float TTS_FAR = 32.0f;  // how far the second value of a factor goes from the first one, in steps from there to the factor

// tf_ts_fm_engine.cpp writes the same fields in the same order.
struct TtsLayer {
    const char *mix_up, *mix_down, *mix_gate;  // over the rows of a series, from ts_tts_split: [16 Q, 8 Q], [8 Q, 16 Q] twice. Row q of patch p is number 8 q + p.
    const char *up, *down, *gate;              // over the features: [2 D, D], [D, 2 D] twice. The normalization is a part of up.
    const float *ln_w, *ln_b, *mix_up_b, *mix_down_b, *mix_gate_b, *up_b, *down_b, *gate_b;
    long long cuts, pieces;                    // Q and K
};
struct TtsNet {
    TtsLayer layers[TTS_LAYERS];
    const char *patch_w, *adapter_w, *head_w;  // [D, LEN], [DEC, D], [OUT, 8 DEC]
    const float *patch_b, *adapter_b, *head_b;
    float eps, min_scale;
    float encoded_unit, decoded_unit;          // powers of two that bring the residual into the range of FP16
};
__constant__ TtsNet ts_tts_net;

// Weights are in tiles of 16 x 16. A tile has 16 bytes of first values for each lane. After those, in the same order, one byte tells
// how many FP16 numbers later the second value is.
struct TtsWeights { uint4 first; uint2 steps; };

__device__ __forceinline__ TtsWeights tts_weights(const char* w, int tile) {
    const char* at = w + tile * TTS_TILE;
    const int lane = threadIdx.x & 31;
    return { *reinterpret_cast<const uint4*>(at + lane * 16), *reinterpret_cast<const uint2*>(at + 512 + lane * 8) };
}

// The second values. Steps go away from zero, so two of them never carry into each other.
__device__ __forceinline__ uint4 tts_second(const TtsWeights& w) {
    return make_uint4(w.first.x + __byte_perm(w.steps.x, 0, 0x4140), w.first.y + __byte_perm(w.steps.x, 0, 0x4342),
                      w.first.z + __byte_perm(w.steps.y, 0, 0x4140), w.first.w + __byte_perm(w.steps.y, 0, 0x4342));
}

// FP32 [N, K] -> tiles. dst holds zeros where 16 does not divide N or K.
extern "C" __global__ void ts_tts_split(const float* __restrict__ src, unsigned char* __restrict__ dst, int N, int K) {
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N * K) return;
    const int n = i / K, k = i % K, lane = (n & 7) * 4 + ((k & 7) >> 1), place = ((n >> 3) & 1) * 2 + ((k >> 3) & 1) * 4 + (k & 1);
    unsigned char* at = dst + ((n >> 4) * ((K + 15) / 16) + (k >> 4)) * TTS_TILE;
    const __half first = __float2half_rz(src[i]), second = __float2half_rn(__half2float(first) + (src[i] - __half2float(first)) * TTS_FAR);
    reinterpret_cast<__half*>(at + lane * 16)[place] = first;
    at[512 + lane * 8 + place] = (unsigned char)(reinterpret_cast<const unsigned short&>(second) - reinterpret_cast<const unsigned short&>(first));
}

// Few warps share a scheduler, so a chain of dependent instructions would leave it idle. All arithmetic below goes through its values
// stage by stage: the instructions of a stage do not wait for each other.
#define TTS_EACH(i, n) _Pragma("unroll") for (int i = 0; i < (n); ++i)

// Turns N values into factors: v[2 i] and v[2 i + 1] together make first[i] and second[i]. The first values of the weights are cut
// off. Here they have to be rounded: the term that is left out is a product of both errors, and it would add up over the network if
// both had one direction.
template <int N> __device__ __forceinline__ void tts_factors(const float* v, unsigned* first, unsigned* second) {
    float near[N], far[N];
    TTS_EACH(i, N) near[i] = __uint_as_float((__float_as_uint(v[i]) + 0x1000u) & 0xffffe000u);
    TTS_EACH(i, N) far[i] = v[i] - near[i];
    TTS_EACH(i, N) far[i] = fmaf(far[i], TTS_FAR, near[i]);
    TTS_EACH(i, N / 2) {
        const __half2 a = __floats2half2_rn(near[2 * i], near[2 * i + 1]), b = __floats2half2_rn(far[2 * i], far[2 * i + 1]);
        first[i] = reinterpret_cast<const unsigned&>(a); second[i] = reinterpret_cast<const unsigned&>(b);
    }
}

// The products in FP32 from both results
template <int N> __device__ __forceinline__ void tts_line(float* first, const float* second) {
    TTS_EACH(i, N) first[i] *= 1.0f - 1.0f / TTS_FAR;
    TTS_EACH(i, N) first[i] = fmaf(second[i], 1.0f / TTS_FAR, first[i]);
}

// A product gives a lane the columns n and n + 8 of two rows, for each of G groups of eight rows. This stores them in that order, for
// products where the rows are the inner dimension.
template <int G> __device__ __forceinline__ void tts_keep(uint4* tile, int stride, const float* v) {
    unsigned a[2 * G], b[2 * G];
    tts_factors<4 * G>(v, a, b);
    TTS_EACH(g, G) tile[g * stride * 32 + (threadIdx.x & 31)] = make_uint4(a[2 * g], a[2 * g + 1], b[2 * g], b[2 * g + 1]);
}

// Stores them for products over the columns. A lane hands one row to the lane that has the other column of n and n ^ 1, and gets its
// own row from there. So it has four columns of one row, as a lane of a tile.
template <int G, typename At> __device__ __forceinline__ void tts_put_at(At tile, const float* v) {
    const int lane = threadIdx.x & 31, odd = (lane >> 2) & 1;
    float w[4 * G];
    unsigned a[2 * G], b[2 * G], c[2 * G], d[2 * G];
    TTS_EACH(i, 2 * G) { w[2 * i] = v[(i >> 1) * 4 + (i & 1)]; w[2 * i + 1] = v[(i >> 1) * 4 + (i & 1) + 2]; }  // by rows
    tts_factors<4 * G>(w, a, b);
    TTS_EACH(g, G) { c[2 * g] = __shfl_xor_sync(0xffffffffu, odd ? a[2 * g] : a[2 * g + 1], 4); d[2 * g] = __shfl_xor_sync(0xffffffffu, odd ? b[2 * g] : b[2 * g + 1], 4); }
    TTS_EACH(g, G) { c[2 * g + 1] = odd ? a[2 * g + 1] : a[2 * g]; d[2 * g + 1] = odd ? b[2 * g + 1] : b[2 * g]; }  // what stays here
    const int to = ((lane & 3) * 2 + odd) * 4 + (lane >> 3);
    const unsigned low = odd ? 0x5410 : 0x1054, high = odd ? 0x7632 : 0x3276;  // the even column comes first
    TTS_EACH(g, G) tile(g)[to] = make_uint4(__byte_perm(c[2 * g], c[2 * g + 1], low), __byte_perm(c[2 * g], c[2 * g + 1], high),
                                            __byte_perm(d[2 * g], d[2 * g + 1], low), __byte_perm(d[2 * g], d[2 * g + 1], high));
}
template <int G> __device__ __forceinline__ void tts_put(uint4* tile, int stride, const float* v) {
    tts_put_at<G>([=](int g) { return tile + g * stride * 32; }, v);
}

// Two tiles of weights are always on their way from L2 to a warp.
__device__ __forceinline__ void tts_fetch(TtsWeights* ahead, const char* w) { TTS_EACH(i, 2) ahead[i] = tts_weights(w, i); }

// Sixteen columns of G groups of eight rows, for M matrices with the same other factor and count tiles of the sum over k. The next
// group is stride tiles further. ahead has the first weights of each matrix from tts_fetch.
template <int G, int M> __device__ __forceinline__ void tts_product(float* c, TtsWeights (*ahead)[2], const char* const* w, const uint4* x, int stride, int count) {
    x += threadIdx.x & 31;
    float e[4 * G * M];
    TTS_EACH(i, 4 * G * M) c[i] = e[i] = 0.0f;
    uint4 v[2][G];  // the values of this step and of the next one
    TTS_EACH(g, G) v[0][g] = x[g * stride * 32];
    for (int k = 0; k < count; k += 2) TTS_EACH(i, 2) if (k + i < count) {
        const uint4* const now = v[i];
        if (k + i + 1 < count) TTS_EACH(g, G) v[1 - i][g] = x[(g * stride + k + i + 1) * 32];
        TTS_EACH(m, M) {
            const uint4 a = ahead[m][i].first, b = tts_second(ahead[m][i]);
            TTS_EACH(g, G) {
                float *const p = c + 4 * (m * G + g), *const q = e + 4 * (m * G + g);
                tf_mma_m16n8k16_f16_f32_compat(p[0], p[1], p[2], p[3], a.x, a.y, a.z, a.w, now[g].x, now[g].y, p[0], p[1], p[2], p[3]);
                tf_mma_m16n8k16_f16_f32_compat(q[0], q[1], q[2], q[3], b.x, b.y, b.z, b.w, now[g].z, now[g].w, q[0], q[1], q[2], q[3]);
            }
            if (k + i + 2 < count) ahead[m][i] = tts_weights(w[m], k + i + 2);
        }
    }
    tts_line<4 * G * M>(c, e);
}

// 1 / v to the last bit but one. The exactly rounded one is a routine of its own.
__device__ __forceinline__ float tts_inverse(float v) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// tf_geluf as max(x, 0) - |x| / 2 erfc(|x| / sqrt 2), without its branch. Far from zero the exponential vanishes by itself.
template <int N> __device__ __forceinline__ void tts_gelu(float* v) {
    float a[N], t[N], p[N], q[N];
    TTS_EACH(i, N) a[i] = fabsf(v[i]) * 0.7071067811865475244f;
    TTS_EACH(i, N) t[i] = fmaf(a[i], 0.3275911f, 1.0f);
    TTS_EACH(i, N) q[i] = a[i] * a[i];
    TTS_EACH(i, N) t[i] = tts_inverse(t[i]);
    TTS_EACH(i, N) q[i] = __expf(-q[i]);
    TTS_EACH(i, N) p[i] = fmaf(t[i], 1.061405429f, -1.453152027f);
    TTS_EACH(i, N) p[i] = fmaf(t[i], p[i], 1.421413741f);
    TTS_EACH(i, N) p[i] = fmaf(t[i], p[i], -0.284496736f);
    TTS_EACH(i, N) p[i] = fmaf(t[i], p[i], 0.254829592f);
    TTS_EACH(i, N) t[i] *= a[i] * 0.7071067811865475244f;
    TTS_EACH(i, N) p[i] *= q[i];
    TTS_EACH(i, N) v[i] = fmaf(-t[i], p[i], fmaxf(v[i], 0.0f));
}

// Joins a value of each row over the eight lanes that have the row. a[g][r] is for row 2 (lane & 3) + r of group g. The lanes
// split the groups among them: with j = lane >> 2 a lane gets the results of group j & 3 (or j & 1 with two groups).
template <int G, typename F> __device__ __forceinline__ void tts_join(const float (*a)[2], float* out, F both) {
    const int j = threadIdx.x >> 2 & 7;
    const auto other = [](float v, int lanes) { return __shfl_xor_sync(0xffffffffu, v, lanes); };
    float h[G / 2][2];
    TTS_EACH(i, G / 2) TTS_EACH(r, 2) h[i][r] = both(j & 1 ? a[2 * i + 1][r] : a[2 * i][r], other(j & 1 ? a[2 * i][r] : a[2 * i + 1][r], 4));
    TTS_EACH(r, 2) out[r] = G == 4 ? both(j & 2 ? h[G / 2 - 1][r] : h[0][r], other(j & 2 ? h[0][r] : h[G / 2 - 1][r], 8)) : both(h[0][r], other(h[0][r], 8));
    TTS_EACH(r, 2) out[r] = both(out[r], other(out[r], 16));
}

// Each piece writes two numbers for every row to the board, first and second of a row next to each other.
template <int G> __device__ __forceinline__ void tts_post(float2* board, int piece, const float* first, const float* second) {
    const int lane = threadIdx.x & 31, j = lane >> 2;
    if (j < G) *reinterpret_cast<float4*>(board + piece * 32 + j * 8 + (lane & 3) * 2) = make_float4(first[0], second[0], first[1], second[1]);
}

// Reads the two numbers of each row of a warp: a[g][r]
template <int G> __device__ __forceinline__ void tts_read(const float2* board, int piece, float (*first)[2], float (*second)[2]) {
    float4 v[G];
    TTS_EACH(g, G) v[g] = *reinterpret_cast<const float4*>(board + piece * 32 + g * 8 + (threadIdx.x & 3) * 2);
    TTS_EACH(g, G) { first[g][0] = v[g].x; second[g][0] = v[g].y; first[g][1] = v[g].z; second[g][1] = v[g].w; }
}

struct TtsSum { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };

// The values of own, normalized over each row, in v. Piece c of rows of K pieces. A warp without a piece has c = K and only takes part
// in the barriers. There is none at the beginning.
template <int G> __device__ __forceinline__ void tts_normalize(float* v, const float* own, float2* board, int c, int K, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, first = warp - c;  // the first piece of the rows
    float a[G][2], b[G][2], one[2], two[2];
    TTS_EACH(g, G) TTS_EACH(r, 2) { a[g][r] = own[4 * g + r] + own[4 * g + r + 2]; b[g][r] = fmaf(own[4 * g + r], own[4 * g + r], own[4 * g + r + 2] * own[4 * g + r + 2]); }
    tts_join<G>(a, one, TtsSum()); tts_join<G>(b, two, TtsSum());
    const bool owner = c < K;
    if (owner) tts_post<G>(board, warp, one, two);
    __syncthreads();
    if (c == 0 && lane < 8 * G) {  // a lane for each row
        float2 sum = board[first * 32 + lane];
        for (int k = 1; k < K; ++k) { const float2 more = board[(first + k) * 32 + lane]; sum.x += more.x; sum.y += more.y; }
        const float share = tts_inverse(16.0f * K), mean = sum.x * share;
        board[first * 32 + lane] = make_float2(mean, rsqrtf(fmaf(sum.y, share, eps - mean * mean)));
    }
    __syncthreads();
    if (owner) {
        tts_read<G>(board, first, a, b);
        TTS_EACH(i, 4 * G) v[i] = own[i] - a[i >> 2][i & 1];
        TTS_EACH(i, 4 * G) v[i] *= b[i >> 2][i & 1];
    }
}

// Weights [16 R, 16 S] times E matrices of eight columns. x[e S + k] has the values k of the sum for matrix e, first and second ones.
template <int E, int R, int S> __device__ __forceinline__ void tts_small(float* c, const char* w, const uint4* x) {
    float d[4 * E * R];
    TTS_EACH(i, 4 * E * R) c[i] = d[i] = 0.0f;
    TtsWeights next = tts_weights(w, 0);
    TTS_EACH(i, R * S) {
        const uint4 a = next.first, b = tts_second(next);
        if (i + 1 < R * S) next = tts_weights(w, i + 1);
        TTS_EACH(e, E) {
            const uint4& now = x[e * S + i % S];
            float *const p = c + 4 * (e * R + i / S), *const q = d + 4 * (e * R + i / S);
            tf_mma_m16n8k16_f16_f32_compat(p[0], p[1], p[2], p[3], a.x, a.y, a.z, a.w, now.x, now.y, p[0], p[1], p[2], p[3]);
            tf_mma_m16n8k16_f16_f32_compat(q[0], q[1], q[2], q[3], b.x, b.y, b.z, b.w, now.z, now.w, q[0], q[1], q[2], q[3]);
        }
    }
    tts_line<4 * E * R>(c, d);
}

// The mixer over the rows of N series, for sixteen of their features (H = 2) or one half of those (H = 1): piece c of K. All warps with
// a piece call it together. It replaces what tts_keep wrote by what the residual gets.
template <int Q, int N, int H> __device__ __forceinline__ void tts_mix_rows(const TtsLayer& f, uint4* res, uint4* temp, int c, int K, int half) {
    // E matrices of eight features each. The hidden values need E Q tiles: four of temp, and then the tiles of the rows themselves.
    constexpr int KT = (Q + 1) / 2, E = N * H, U = 4 * E * Q, Y = 4 * E * KT;
    const int lane = threadIdx.x & 31, n = lane >> 2;
    const auto rows = [=](int s, int q) { return res + (s * TTS_PIECES + q * K + c) * 32; };
    const auto place = [=](int i) { return i < 4 ? temp + i * 32 : rows((i - 4) / Q, (i - 4) % Q); };
    uint4 x[N * Q], in[E * KT];
    float add_up[2 * Q], add[2 * KT], add_gate[2 * KT];
    TTS_EACH(i, N * Q) x[i] = rows(i / Q, i % Q)[lane];
    TTS_EACH(j, 2 * Q) add_up[j] = f.mix_up_b[j * 8 + n];
    TTS_EACH(j, 2 * KT) { add[j] = f.mix_down_b[j * 8 + n]; add_gate[j] = f.mix_gate_b[j * 8 + n]; }
    TTS_EACH(i, E * KT) {
        const int s = i / KT / H, q = i % KT * 2;
        const bool high = H == 2 ? i / KT % 2 : half;
        const uint4 even = x[s * Q + q], odd = q + 1 < Q ? x[s * Q + (q + 1 < Q ? q + 1 : 0)] : make_uint4(0, 0, 0, 0);
        in[i] = make_uint4(high ? even.y : even.x, high ? odd.y : odd.x, high ? even.w : even.z, high ? odd.w : odd.z);
    }
    if (H == 1) __syncthreads();  // another warp writes the other half of these tiles
    else __syncwarp();
    float v[U], y[Y], l[Y];
    tts_small<E, Q, KT>(v, f.mix_up, in);
    TTS_EACH(i, U) v[i] += add_up[(i >> 2) % Q * 2 + ((i >> 1) & 1)];
    tts_gelu<U>(v);
    tts_put_at<E * Q>(place, v);
    __syncwarp();
    uint4 u[E * Q];
    TTS_EACH(i, E * Q) u[i] = place(i)[lane];
    tts_small<E, KT, Q>(y, f.mix_down, u);
    tts_small<E, KT, Q>(l, f.mix_gate, u);
    // Softmax over the rows, for the features 2 (lane & 3) + r of each matrix
    const auto exists = [](int i) { return (i >> 2) % KT * 2 + ((i >> 1) & 1) < Q; };
    TTS_EACH(i, Y) l[i] += add_gate[(i >> 2) % KT * 2 + ((i >> 1) & 1)];
    float top[E][2], total[E][2];
    TTS_EACH(e, E) TTS_EACH(r, 2) { top[e][r] = -INFINITY; total[e][r] = 0.0f; }
    TTS_EACH(i, Y) if (exists(i)) top[(i >> 2) / KT][i & 1] = fmaxf(top[(i >> 2) / KT][i & 1], l[i]);
    TTS_EACH(o, 3) TTS_EACH(e, E) TTS_EACH(r, 2) { const float t = __shfl_xor_sync(0xffffffffu, top[e][r], 4 << o); top[e][r] = fmaxf(top[e][r], t); }
    TTS_EACH(i, Y) l[i] = __expf(l[i] - top[(i >> 2) / KT][i & 1]);
    TTS_EACH(i, Y) if (exists(i)) total[(i >> 2) / KT][i & 1] += l[i];
    TTS_EACH(o, 3) TTS_EACH(e, E) TTS_EACH(r, 2) { const float t = __shfl_xor_sync(0xffffffffu, total[e][r], 4 << o); total[e][r] += t; }
    TTS_EACH(e, E) TTS_EACH(r, 2) total[e][r] = tts_inverse(total[e][r]);
    TTS_EACH(i, Y) y[i] += add[(i >> 2) % KT * 2 + ((i >> 1) & 1)];
    TTS_EACH(i, Y) y[i] *= l[i] * total[(i >> 2) / KT][i & 1];
    __syncwarp();
    // Row q of patch p = n, feature 2 (lane & 3) + r of a matrix, to where the lane that owns it reads four values
    TTS_EACH(i, Y) {
        const int e = (i >> 2) / KT, q = (i >> 2) % KT * 2 + ((i >> 1) & 1), column = (lane & 3) * 2 + (i & 1);
        if (q < Q) reinterpret_cast<float*>(rows(e / H, q))[(column * 4 + (n >> 1)) * 4 + (n & 1) + 2 * (H == 2 ? e & 1 : half)] = y[i];
    }
}

template <int G> __device__ __forceinline__ void tts_many(const float* __restrict__ past, float* __restrict__ pred, float* __restrict__ out_loc, float* __restrict__ out_scale,
                                                           float* __restrict__ encoded, float* __restrict__ decoded, int from, int all, int C, unsigned char* shared) {
    const TtsNet& net = ts_tts_net;
    constexpr int T = TTS_PIECES, V = 4 * G;
    uint4 *const res = reinterpret_cast<uint4*>(shared), *const hidden = res + G * T * 32;
    float2* const board = reinterpret_cast<float2*>(hidden + 4 * TTS_WARPS * 32);  // a warp needs four tiles in tts_mix
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = lane >> 2, pair = (lane & 3) * 2;
    const int base = from + blockIdx.x * G;  // the number of the first series, one channel each
    TtsWeights early[2];
    tts_fetch(early, net.patch_w + warp * (TTS_LEN / 16) * TTS_TILE);

    // Mean and deviation. 2 G warps have half of a series each. board[g] and board[G + g] get their sums.
    const auto value = [&](int g, int t) { const int i = base + g; return i < all ? past[((size_t)(i / C) * TTS_L + t) * C + i % C] : 0.0f; };
    float loc[G], scale[G];
    {
        constexpr int MINE = TTS_L / 2 / 32;
        const int g = warp % G, part = warp / G;  // 0 or 1 for the halves
        float v[MINE], sum = 0.0f;
        const bool here = part < 2;
        TTS_EACH(i, MINE) v[i] = here ? value(g, part * (TTS_L / 2) + i * 32 + lane) : 0.0f;
        TTS_EACH(i, MINE) sum += v[i];
        sum = tf_warp_sum(sum);
        if (here && lane == 0) board[part * G + g].x = sum;
        __syncthreads();
        const float mean = (board[g].x + board[G + g].x) / TTS_L;
        sum = 0.0f;
        TTS_EACH(i, MINE) { const float d = v[i] - mean; sum += d * d; }
        sum = tf_warp_sum(sum);
        if (here && lane == 0) board[part * G + g].y = sum;
        __syncthreads();
        TTS_EACH(i, G) {
            loc[i] = (board[i].x + board[G + i].x) / TTS_L;
            scale[i] = sqrtf((board[i].y + board[G + i].y) / TTS_L + net.min_scale);
            if (tid == i && base + i < all) { out_loc[base + i] = loc[i]; out_scale[base + i] = scale[i]; }
        }
    }
    // The patches as factors: rows are the patches of a series, and a tile has sixteen of their values.
    for (int id = warp; id < G * (TTS_LEN / 16); id += TTS_WARPS) {
        const int g = id / (TTS_LEN / 16), k = id % (TTS_LEN / 16);
        const float inverse = 1.0f / scale[g];
        float v[4];
        unsigned a[2], b[2];
        TTS_EACH(i, 4) v[i] = (value(g, TTS_START + n * TTS_STRIDE + k * 16 + pair + (i & 1) + (i >> 1) * 8) - loc[g]) * inverse;
        tts_factors<4>(v, a, b);
        res[(g * T + k) * 32 + lane] = make_uint4(a[0], a[1], b[0], b[1]);
    }
    __syncthreads();

    // The residual: a warp keeps its piece of all patches in registers, in the order of a product.
    float own[V];
    {
        const char* const w[1] = { net.patch_w + warp * (TTS_LEN / 16) * TTS_TILE };
        tts_product<G, 1>(own, &early, w, res, T, TTS_LEN / 16);
        const float add[2] = { net.patch_b[warp * 16 + n], net.patch_b[warp * 16 + n + 8] };
        TTS_EACH(i, V) own[i] += add[(i >> 1) & 1];
    }
    __syncthreads();

    for (int l = 0; l < TTS_LAYERS; ++l) {
        const TtsLayer& f = net.layers[l];
        const int Q = (int)f.cuts, K = (int)f.pieces, q = warp / K, c = warp - q * K, first = q * K;  // q is not a row for warps without a piece
        const bool owner = warp < Q * K;
        // What only some warps set starts as zero. Otherwise it would keep its registers from one layer to the next.
        float v[V] = {};
        TtsWeights ahead[2][2] = {};
        // Over the rows of each series
        tts_normalize<G>(v, own, board, owner ? c : K, K, net.eps);
        if (owner) {
            const float w[2] = { f.ln_w[c * 16 + n], f.ln_w[c * 16 + n + 8] }, b[2] = { f.ln_b[c * 16 + n], f.ln_b[c * 16 + n + 8] };
            TTS_EACH(i, V) v[i] = fmaf(v[i], w[(i >> 1) & 1], b[(i >> 1) & 1]);
            tts_keep<G>(res + warp * 32, T, v);
        }
        __syncthreads();
        if (owner) {  // Q K warps share the series: each has one piece of G / Q series, or half of one
            uint4* const temp = hidden + warp * 4 * 32;
            if (Q == 4) tts_mix_rows<4, 1, G == 4 ? 2 : 1>(f, res + q % G * T * 32, temp, c, K, q / G);
            else if (Q == 2) tts_mix_rows<2, G / 2, 2>(f, res + q * (G / 2) * T * 32, temp, c, K, 0);
            else tts_mix_rows<1, G, 2>(f, res, temp, c, K, 0);
        }
        if (owner) tts_fetch(ahead[0], f.up + c * K * TTS_TILE);
        __syncthreads();
        if (owner) TTS_EACH(g, G) {
            const float4 d = reinterpret_cast<const float4*>(res)[(g * T + warp) * 32 + lane];
            own[4 * g] += d.x; own[4 * g + 1] += d.y; own[4 * g + 2] += d.z; own[4 * g + 3] += d.w;
        }

        // Over the features: half of the hidden values at a time
        tts_normalize<G>(v, own, board, owner ? c : K, K, net.eps);
        if (owner) tts_put<G>(res + warp * 32, T, v);
        __syncthreads();
        float y[2 * V];
        TTS_EACH(i, 2 * V) y[i] = 0.0f;
        TTS_EACH(pass, 2) {
            const char* const down[2] = { f.down + (c * 2 + pass) * K * TTS_TILE, f.gate + (c * 2 + pass) * K * TTS_TILE };
            if (owner) {
                const int column = (pass * K + c) * 16 + n;
                const float add[2] = { f.up_b[column], f.up_b[column + 8] };
                const char* const up[1] = { f.up + (pass * K + c) * K * TTS_TILE };
                tts_product<G, 1>(v, ahead, up, res + first * 32, T, K);
                tts_fetch(ahead[0], down[0]); tts_fetch(ahead[1], down[1]);
                TTS_EACH(i, V) v[i] += add[(i >> 1) & 1];
                tts_gelu<V>(v);
                tts_put<G>(hidden + warp * 32, T, v);
            }
            __syncthreads();
            if (owner) {
                if (G == 2) {  // both matrices at once where there are registers for their sums
                    float part[2 * V];
                    tts_product<G, 2>(part, ahead, down, hidden + first * 32, T, K);
                    TTS_EACH(i, 2 * V) y[i] += part[i];
                } else TTS_EACH(m, 2) {
                    float part[V];
                    tts_product<G, 1>(part, ahead + m, down + m, hidden + first * 32, T, K);
                    TTS_EACH(i, V) y[m * V + i] += part[i];
                }
                if (pass == 0) tts_fetch(ahead[0], f.up + (K + c) * K * TTS_TILE);
            }
            __syncthreads();
        }
        // The gate: y times the softmax over the row
        float* const g = y + V;
        float top[G][2], total[G][2], one[2], two[2];
        if (owner) {
            const float add[4] = { f.down_b[c * 16 + n], f.down_b[c * 16 + n + 8], f.gate_b[c * 16 + n], f.gate_b[c * 16 + n + 8] };
            TTS_EACH(i, 2 * V) y[i] += add[i / V * 2 + ((i >> 1) & 1)];
        }
        TTS_EACH(i, G) TTS_EACH(r, 2) top[i][r] = fmaxf(g[4 * i + r], g[4 * i + r + 2]);
        TTS_EACH(o, 3) TTS_EACH(i, G) TTS_EACH(r, 2) { const float t = __shfl_xor_sync(0xffffffffu, top[i][r], 4 << o); top[i][r] = fmaxf(top[i][r], t); }
        TTS_EACH(i, V) g[i] = __expf(g[i] - top[i >> 2][i & 1]);
        TTS_EACH(i, G) TTS_EACH(r, 2) total[i][r] = g[4 * i + r] + g[4 * i + r + 2];
        tts_join<G>(total, two, TtsSum());
        TTS_EACH(r, 2) one[r] = G == 4 ? (n & 2 ? n & 1 ? top[G - 1][r] : top[G - 2][r] : n & 1 ? top[1][r] : top[0][r]) : (n & 1 ? top[1][r] : top[0][r]);
        if (owner) tts_post<G>(board, warp, one, two);
        __syncthreads();
        if (owner && c == 0 && lane < 8 * G) {
            float2 have[T];
            float most = -INFINITY, sum = 0.0f;
            TTS_EACH(k, T) if (k < K) { have[k] = board[(first + k) * 32 + lane]; most = fmaxf(most, have[k].x); }
            TTS_EACH(k, T) if (k < K) sum = fmaf(have[k].y, __expf(have[k].x - most), sum);
            board[first * 32 + lane] = make_float2(most, tts_inverse(sum));
        }
        __syncthreads();
        if (owner) {
            float most[G][2], share[G][2];
            tts_read<G>(board, first, most, share);
            TTS_EACH(i, G) TTS_EACH(r, 2) share[i][r] *= __expf(top[i][r] - most[i][r]);
            TTS_EACH(i, V) own[i] = fmaf(y[i] * g[i], share[i >> 2][i & 1], own[i]);
        }

        if (l == TTS_ENCODER - 1) {
            if (encoded) TTS_EACH(i, V) if (base + (i >> 2) < all) encoded[((size_t)(base + (i >> 2)) * 8 + pair + (i & 1)) * TTS_D + warp * 16 + n + ((i >> 1) & 1) * 8] = own[i];
            __syncthreads();
            TTS_EACH(i, V) own[i] *= net.encoded_unit;
            tts_put<G>(res + warp * 32, T, own);
            const char* const w[1] = { net.adapter_w + warp * T * TTS_TILE };
            TtsWeights next[2] = {};
            if (warp < TTS_DEC_PIECES) tts_fetch(next, w[0]);
            __syncthreads();
            if (warp < TTS_DEC_PIECES) {
                const float add[2] = { net.adapter_b[warp * 16 + n], net.adapter_b[warp * 16 + n + 8] };
                tts_product<G, 1>(own, &next, w, res, T, T);
                const float back = 1.0f / net.encoded_unit;
                TTS_EACH(i, V) own[i] = fmaf(own[i], back, add[(i >> 1) & 1]);
            }
        }
        __syncthreads();
    }

    // Forecast: the values of all patches of a series are one row, and the eight rows of a tile are series.
    constexpr int OUTS = (TTS_OUT + 15) / 16, PARTS = TTS_WARPS / OUTS, FLAT = 8 * TTS_DEC_PIECES, SHARE = FLAT / PARTS;
    if (warp < TTS_DEC_PIECES) {
        TTS_EACH(i, V) {
            const int p = pair + (i & 1), at = (i >> 1) & 1, g = i >> 2;
            if (decoded && base + g < all) decoded[((size_t)(base + g) * 8 + p) * TTS_DEC + warp * 16 + n + at * 8] = own[i];
            const float v = own[i] * net.decoded_unit, near = __uint_as_float((__float_as_uint(v) + 0x1000u) & 0xffffe000u), far = fmaf(v - near, TTS_FAR, near);
            __half* const to = reinterpret_cast<__half*>(res + (p * TTS_DEC_PIECES + warp) * 32 + g * 4 + (n >> 1)) + (n & 1) + at * 2;
            to[0] = __float2half_rn(near);
            to[4] = __float2half_rn(far);
        }
    }
    const int line = warp % OUTS, part = warp / OUTS;
    const char* const w[1] = { net.head_w + (line * FLAT + part * SHARE) * TTS_TILE };
    TtsWeights ahead[2];
    tts_fetch(ahead, w[0]);
    __syncthreads();
    float4* const parts = reinterpret_cast<float4*>(res + FLAT * 32);
    float h[4];
    tts_product<1, 1>(h, &ahead, w, res + part * SHARE * 32, 0, SHARE);
    if (part > 0) parts[((part - 1) * OUTS + line) * 32 + lane] = make_float4(h[0], h[1], h[2], h[3]);
    __syncthreads();
    if (part == 0) {
        TTS_EACH(i, PARTS - 1) { const float4 more = parts[(i * OUTS + line) * 32 + lane]; h[0] += more.x; h[1] += more.y; h[2] += more.z; h[3] += more.w; }
        TTS_EACH(i, 4) {
            const int g = pair + (i & 1), t = line * 16 + n + (i >> 1) * 8, s = base + g;
            if (g < G && s < all && t < TTS_OUT) pred[((size_t)(s / C) * TTS_OUT + t) * C + s % C] = fmaf(fmaf(h[i], 1.0f / net.decoded_unit, net.head_b[t]), scale[g], loc[g]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(TTS_WARPS * 32) ts_ttm_two(
    const float* __restrict__ past, float* __restrict__ pred, float* __restrict__ out_loc, float* __restrict__ out_scale, float* __restrict__ encoded, float* __restrict__ decoded, int from, int all, int C) {
    extern __shared__ __align__(16) unsigned char shared[];
    tts_many<2>(past, pred, out_loc, out_scale, encoded, decoded, from, all, C, shared);
}
extern "C" __global__ void __launch_bounds__(TTS_WARPS * 32) ts_ttm_four(
    const float* __restrict__ past, float* __restrict__ pred, float* __restrict__ out_loc, float* __restrict__ out_scale, float* __restrict__ encoded, float* __restrict__ decoded, int from, int all, int C) {
    extern __shared__ __align__(16) unsigned char shared[];
    tts_many<4>(past, pred, out_loc, out_scale, encoded, decoded, from, all, C, shared);
}
#endif  // TTS_D
