// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Chronos-2 Kernel Suite (tf_chronos2_kernels.cuh)
// Zero PyTorch / ONNX / TensorRT dependencies. Compute capability 7.5 and later.

#include "tf_cuda_common.cuh"

// Compatibility aliases to unified tf_cuda_common.cuh
__device__ __forceinline__ float warp_sum_f32(float v) { return tf_warp_sum(v); }
__device__ __forceinline__ unsigned int warp_sum_u32(unsigned int v) { return tf_warp_sum_u32(v); }
__device__ __forceinline__ uint32_t pack_h2_u32(__half lo, __half hi) { return tf_pack_h2_u32(lo, hi); }
__device__ __forceinline__ uint32_t pack_f2_to_h2_u32(float a, float b) { return tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ void unpack_h4_to_f4(uint2 raw, float4& out) { out = tf_unpack_half4_u2(raw); }
__device__ __forceinline__ uint2 pack_f4_to_h4(float4 v) { return tf_pack_float4_u2(v); }

// Two products of eight channels where the tensor cores have no single one for sixteen.
__device__ __forceinline__ void mma_m16n8k16_f32(
    float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1)
{
    tf_mma_m16n8k16_f16_f32_compat(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1, d[0], d[1], d[2], d[3]);
}

// Dynamic per-call metadata stored in device memory so CUDA Graphs never need re-capture
// when B_actual <= B_bucket or L_ctx / H vary inside the same (N_ctx, N_fut) bucket!
struct ChronosDynParams {
    int B_actual;
    int L_ctx;
    int L_fut;
    int H;
    int has_fut_cov;
    int _pad[3];
};

// =========================================================================
// 1. Fused InstanceNorm + arcsinh + Left-Pad Patchify + Future Covariates + Time Enc
//    Grid: (B_bucket, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void chronos_instance_norm_patch_f16(
    const float* __restrict__ ctx_in,        // [B_actual, L_ctx] fp32 (may contain NaN)
    const float* __restrict__ fut_in,        // [B_actual, L_fut] fp32
    __half* __restrict__ patches_out,        // [B_bucket * (N_ctx + N_fut), 4 * P] fp16: times, values, mask, what FP16 lacks of the values
    unsigned char* __restrict__ attn_mask,   // [B_bucket, S] u8
    float2* __restrict__ loc_scale_out,      // [B_bucket] (loc, scale)
    const ChronosDynParams* __restrict__ dyn,
    int B_bucket, int N_ctx, int N_fut, int P, int S,
    int use_arcsinh, int use_reg, float time_scale, float norm_eps)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int tpg = blockDim.x;
    if (b >= B_bucket) return;

    int stride_p = 4 * P;
    int total_patches = N_ctx + N_fut;
    __half* p_dst = patches_out + (size_t)b * (size_t)total_patches * (size_t)stride_p;
    unsigned char* m_dst = attn_mask + (size_t)b * (size_t)S;

    // Padded dummy series (b >= B_actual): zero cleanly so no NaNs ever enter GEMMs/attn
    if (b >= dyn->B_actual) {
        int tot_h = total_patches * stride_p;
        for (int i = tid; i < tot_h; i += tpg) p_dst[i] = __float2half(0.0f);
        for (int i = tid; i < S; i += tpg) m_dst[i] = 0;
        if (tid == 0) loc_scale_out[b] = make_float2(0.0f, 1.0f);
        return;
    }

    int L_ctx = dyn->L_ctx;
    int L_fut = dyn->L_fut;
    int has_fut = dyn->has_fut_cov;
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

    l_sum = warp_sum_f32(l_sum);
    l_cnt = warp_sum_u32(l_cnt);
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
        for (int j = 0; j < nwarps; ++j) { ts += s_sum1[j]; tc += s_cnt1[j]; }
        s_loc = (tc > 0) ? (ts / (float)tc) : 0.0f;
    }
    __syncthreads();
    float loc = s_loc;

    // Pass 2: nanmean((x - loc)^2) -> scale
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
    v_sum = warp_sum_f32(v_sum);
    v_cnt = warp_sum_u32(v_cnt);
    if (lane == 0) {
        s_var[wid] = v_sum;
        s_cnt2[wid] = v_cnt;
    }
    __syncthreads();

    if (tid == 0) {
        float tv = 0.0f;
        unsigned int tc = 0;
        for (int j = 0; j < nwarps; ++j) { tv += s_var[j]; tc += s_cnt2[j]; }
        float sc = (tc > 0) ? sqrtf(tv / (float)tc) : 1.0f;
        if (sc == 0.0f) sc = norm_eps;
        s_scale = sc;
        loc_scale_out[b] = make_float2(loc, sc);
    }
    __syncthreads();

    float scale = s_scale;
    float inv_scale = 1.0f / scale;
    float inv_tscale = 1.0f / time_scale;
    int pad_left = N_ctx * P - L_ctx;
    int ctx_total_len = N_ctx * P;

    // Pass 3: Context patches
    for (int n = tid; n < N_ctx; n += tpg) {
        __half* row = p_dst + (size_t)n * (size_t)stride_p;
        int any_valid = 0;
        for (int k = 0; k < P; ++k) {
            int pos = n * P + k;
            float t_enc = (float)(pos - ctx_total_len) * inv_tscale;
            int src_idx = pos - pad_left;
            float val = 0.0f;
            float msk = 0.0f;
            if (src_idx >= 0 && src_idx < L_ctx) {
                float raw = x[src_idx];
                if (!isnan(raw)) {
                    float sc_v = (raw - loc) * inv_scale;
                    if (use_arcsinh) sc_v = asinhf(sc_v);
                    val = sc_v;
                    msk = 1.0f;
                    any_valid = 1;
                }
            }
            row[k]         = __float2half_rn(t_enc);
            row[P + k]     = __float2half_rn(val);
            row[2 * P + k] = __float2half_rn(msk);
            row[3 * P + k] = __float2half_rn(val - __half2float(row[P + k]));
        }
        m_dst[n] = (unsigned char)any_valid;
    }

    if (use_reg && tid == 0) {
        m_dst[N_ctx] = 1;
    }

    // Pass 4: Future patches
    const float* xf = has_fut ? (fut_in + (size_t)b * (size_t)L_fut) : nullptr;
    for (int n = tid; n < N_fut; n += tpg) {
        __half* row = p_dst + (size_t)(N_ctx + n) * (size_t)stride_p;
        for (int k = 0; k < P; ++k) {
            int pos = n * P + k;
            float t_enc = (float)pos * inv_tscale;
            float val = 0.0f;
            float msk = 0.0f;
            if (has_fut && pos < L_fut) {
                float raw = xf[pos];
                if (!isnan(raw)) {
                    float sc_v = (raw - loc) * inv_scale;
                    if (use_arcsinh) sc_v = asinhf(sc_v);
                    val = sc_v;
                    msk = 1.0f;
                }
            }
            row[k]         = __float2half_rn(t_enc);
            row[P + k]     = __float2half_rn(val);
            row[2 * P + k] = __float2half_rn(msk);
            row[3 * P + k] = __float2half_rn(val - __half2float(row[P + k]));
        }
        m_dst[N_ctx + use_reg + n] = 1;
    }
}

// =========================================================================
// 2. ReLU on half4 [M, N]
// =========================================================================
extern "C" __global__ void chronos_relu_f16(
    __half* __restrict__ x,
    int M, int N)
{
    int c4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (c4 >= N || m >= M) return;
    uint2* ptr = reinterpret_cast<uint2*>(x + (size_t)m * N + c4);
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

// =========================================================================
// 3. Assemble Sequence ([ctx_emb, reg_token, fut_emb] + bias) + Layer 0 RMSNorm
// =========================================================================
extern "C" __global__ void chronos_assemble_seq_rmsnorm_f16(
    const float* __restrict__ patch_emb, // [B*(N_ctx+N_fut), D] fp32
    const float* __restrict__ in_comb_b, // [D] fp32
    const float* __restrict__ reg_token, // [D] fp32
    const float* __restrict__ ln0_w,     // [D] fp32
    float* __restrict__ res_out,         // [B*S, D] fp32
    __half* __restrict__ xnorm_out,      // [B*S, D] fp16
    int B, int N_ctx, int N_fut, int S, int D, int use_reg, float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int tpg = blockDim.x;
    if (row >= B * S) return;

    int b = row / S;
    int s = row - b * S;
    int D4 = D >> 2;
    int total_patches = N_ctx + N_fut;

    bool is_reg = (use_reg != 0 && s == N_ctx);
    int patch_row = b * total_patches + (s < N_ctx ? s : (s - use_reg));

    const float4* src4 = is_reg
        ? reinterpret_cast<const float4*>(reg_token)
        : (reinterpret_cast<const float4*>(patch_emb) + (size_t)patch_row * D4);
    const float4* bias4 = reinterpret_cast<const float4*>(in_comb_b);
    float4* r4 = reinterpret_cast<float4*>(res_out) + (size_t)row * D4;

    float4 loc[4];
    float sum2 = 0.0f;
    int cnt = 0;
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
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_sum2[16];
    __shared__ float s_inv;
    sum2 = warp_sum_f32(sum2);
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
    uint2* y4 = reinterpret_cast<uint2*>(xnorm_out) + (size_t)row * D4;
    const float4* w4 = reinterpret_cast<const float4*>(ln0_w);
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 wv = w4[i];
        float4 y = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        y4[i] = pack_f4_to_h4(y);
    }
}

// =========================================================================
// 4. Fused Residual Add (fp32 += fp16) + Register-Cached RMSNorm (fp32 -> fp16)
// =========================================================================
extern "C" __global__ void chronos_res_add_rmsnorm_f16(
    float* __restrict__ res,          // [M, D] fp32
    const __half* __restrict__ delt,  // [M, D] fp16
    const float* __restrict__ w,      // [D] fp32
    __half* __restrict__ xnorm,       // [M, D] fp16
    int M, int D, float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int tpg = blockDim.x;
    if (row >= M) return;

    int D4 = D >> 2;
    float4* r4 = reinterpret_cast<float4*>(res) + (size_t)row * D4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delt) + (size_t)row * D4;

    float4 loc[4];
    float sum2 = 0.0f;
    int cnt = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 rv = r4[i];
        float4 dv;
        unpack_h4_to_f4(d4[i], dv);
        float4 v = make_float4(rv.x + dv.x, rv.y + dv.y, rv.z + dv.z, rv.w + dv.w);
        r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum2 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    __shared__ float s_sum2[16];
    __shared__ float s_inv;
    sum2 = warp_sum_f32(sum2);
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
    uint2* y4 = reinterpret_cast<uint2*>(xnorm) + (size_t)row * D4;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    int idx = 0;
    for (int i = tid; i < D4; i += tpg) {
        float4 v = (idx < 4) ? loc[idx] : r4[i];
        idx++;
        float4 wv = w4[i];
        float4 y = make_float4(v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w);
        y4[i] = pack_f4_to_h4(y);
    }
}

// The same norm of a stream to which the product before has added its sums itself. One thread takes four channels.
extern "C" __global__ void chronos_rmsnorm_f16(
    const float* __restrict__ res,    // [M, D] fp32
    const float* __restrict__ w,      // [D] fp32
    __half* __restrict__ xnorm,       // [M, D] fp16
    int D, float eps)
{
    const int tid = threadIdx.x, warps = blockDim.x >> 5;
    const size_t at = (size_t)blockIdx.x * (D >> 2) + tid;
    const float4 g = reinterpret_cast<const float4*>(w)[tid];
    const float4 v = reinterpret_cast<const float4*>(res)[at];
    __shared__ float part[16];
    float sum = warp_sum_f32(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < warps; ++i) sum += part[i];
    const float inv = rsqrtf(sum / (float)D + eps);
    reinterpret_cast<uint2*>(xnorm)[at] = pack_f4_to_h4(make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w));
}

// =========================================================================
// 5. Time attention with rotary positions: tensor cores, 64-wide heads, scale 1, key mask
//    Queries and keys are rotated as they are read, so no kernel has to rewrite them first.
//    Every warp keeps 16 queries in registers and all warps of a block share a tile of 32 keys.
//    The queries are rows first .. S - 1 of each series, and only they are written.
//    Grid: (ceil((S - first) / (16 * warps)), H, B), Block: (32 * warps, 1, 1), up to 4 warps
// =========================================================================
extern "C" __global__ void chronos_time_flash_attn_hd64(
    const __half* __restrict__ QKV,         // [B*S, 3*D]
    const unsigned char* __restrict__ mask, // [B, S]
    const float2* __restrict__ turns,       // [S, 32] cosine and sine of every angle
    __half* __restrict__ Out,               // [B*(S - first), D]
    int S, int H, int first)
{
    constexpr int KEYS = 32, STRIDE = 72;  // eight spare values per row avoid ldmatrix bank conflicts
    constexpr float LOG2E = 1.4426950408889634f;  // the softmax works in base two
    const int b = (int)blockIdx.z, h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, lane = tid & 31, threads = (int)blockDim.x;
    const int D = H * 64, pitch = 3 * D;
    const int row = first + ((int)blockIdx.x * (threads >> 5) + (tid >> 5)) * 16;
    const __half* q = QKV + (size_t)b * S * pitch + h * 64;
    const __half* k = q + D;
    const __half* v = k + D;
    mask += (size_t)b * S;

    __shared__ __align__(16) __half sK[KEYS * STRIDE];
    __shared__ __align__(16) __half sV[KEYS * STRIDE];
    __shared__ float sHide[KEYS];  // minus infinity for keys that nobody may see

    // One A fragment covers rows r and r + 8 and two channels per thread. Channel c turns together with
    // channel c + 32, which the same thread holds two MMA steps later.
    const int rows[2] = { row + (lane >> 2), row + (lane >> 2) + 8 };
    const int pair = (lane & 3) * 2;
    uint32_t qf[4][4] = {};
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int at = rows[i & 1], c = d * 16 + (i >> 1) * 8 + pair;
            if (at >= S) continue;
            const __half2* from = reinterpret_cast<const __half2*>(q + (size_t)at * pitch + c);
            const float2 lo = __half22float2(from[0]), hi = __half22float2(from[16]);
            const float4 turn = *reinterpret_cast<const float4*>(turns + at * 32 + c);
            qf[d][i] = pack_f2_to_h2_u32(lo.x * turn.x - hi.x * turn.y, lo.y * turn.z - hi.y * turn.w);
            qf[d + 2][i] = pack_f2_to_h2_u32(hi.x * turn.x + lo.x * turn.y, hi.y * turn.z + lo.y * turn.w);
        }
    }

    const int k_at = (lane & 7) * STRIDE + ((lane >> 3) & 1) * 8, v_at = (lane & 15) * STRIDE;
    float acc[8][4] = {};
    // Finite, so that a tile without a visible key gives zero weights and not NaN.
    float top[2] = { -3.0e38f, -3.0e38f }, denom[2] = { 0.0f, 0.0f };

    for (int k0 = 0; k0 < S; k0 += KEYS) {
        const int count = min(KEYS, S - k0);
        for (int i = tid; i < KEYS * 8; i += threads) {
            const int r = i >> 3, c = (i & 7) * 8;
            tf_cp_async_16_zero(sV + r * STRIDE + c, v + (size_t)(k0 + r) * pitch + c, r < count);
        }
        tf_cp_async_commit();
        for (int i = tid; i < KEYS * 8; i += threads) {
            const int r = i >> 3, c = (i & 7) * 4;
            uint2 lo = make_uint2(0u, 0u), hi = lo;
            if (r < count) {
                const uint2* from = reinterpret_cast<const uint2*>(k + (size_t)(k0 + r) * pitch + c);
                const float4* turn = reinterpret_cast<const float4*>(turns + (k0 + r) * 32 + c);
                const uint2 raw_a = tf_ld_cs_u2(from), raw_b = tf_ld_cs_u2(from + 8);
                const float4 t0 = turn[0], t1 = turn[1];
                float4 a, z;
                unpack_h4_to_f4(raw_a, a);
                unpack_h4_to_f4(raw_b, z);
                lo = pack_f4_to_h4(make_float4(a.x * t0.x - z.x * t0.y, a.y * t0.z - z.y * t0.w,
                                               a.z * t1.x - z.z * t1.y, a.w * t1.z - z.w * t1.w));
                hi = pack_f4_to_h4(make_float4(z.x * t0.x + a.x * t0.y, z.y * t0.z + a.y * t0.w,
                                               z.z * t1.x + a.z * t1.y, z.w * t1.z + a.w * t1.w));
            }
            *reinterpret_cast<uint2*>(sK + r * STRIDE + c) = lo;
            *reinterpret_cast<uint2*>(sK + r * STRIDE + c + 32) = hi;
        }
        if (tid < KEYS) sHide[tid] = tid < count && mask[k0 + tid] != 0 ? 0.0f : -INFINITY;
        tf_cp_async_wait_all();
        __syncthreads();

        float s[4][4] = {};
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK + n * 8 * STRIDE + d * 16 + k_at);
                mma_m16n8k16_f32(s[n], qf[d], b0, b1);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = fmaf(s[n][i], LOG2E, sHide[n * 8 + pair + (i & 1)]);
        }

        uint32_t prob[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = -INFINITY;
            #pragma unroll
            for (int n = 0; n < 4; ++n) m = fmaxf(m, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            if (m > top[r]) {
                const float shrink = tf_ex2_ftz(top[r] - m);  // zero for the first visible key
                #pragma unroll
                for (int j = 0; j < 8; ++j) { acc[j][2 * r] *= shrink; acc[j][2 * r + 1] *= shrink; }
                denom[r] *= shrink;
                top[r] = m;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float p0 = tf_ex2_ftz(s[n][2 * r] - top[r]), p1 = tf_ex2_ftz(s[n][2 * r + 1] - top[r]);
                sum += p0 + p1;
                prob[n >> 1][(n & 1) * 2 + r] = pack_f2_to_h2_u32(p0, p1);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            denom[r] += sum;
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sV + t * 16 * STRIDE + j * 8 + v_at);
                mma_m16n8k16_f32(acc[j], prob[t], b0, b1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= S) continue;
        __half* dst = Out + ((size_t)b * (S - first) + rows[r] - first) * D + h * 64 + pair;
        const float inv = denom[r] > 0.0f ? 1.0f / denom[r] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<uint32_t*>(dst + j * 8) = pack_f2_to_h2_u32(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}

// =========================================================================
// 7. Zero-Transpose GroupSelfAttention along Batch Axis ([B, S, 3*D])
//    Grid: (ceil(S/4), H, B_bucket), Block: (128, 1, 1) -> 4 warps = 4 time steps
// =========================================================================
extern "C" __global__ void chronos_group_attn_hd64(
    const __half* __restrict__ QKV,
    const unsigned char* __restrict__ attn_mask,
    const int* __restrict__ grp_start,
    const int* __restrict__ grp_len,
    const int* __restrict__ grp_members,
    __half* __restrict__ Out,
    int B, int S, int H,
    int mask_stride, // positions per series in attn_mask. The S rows of QKV are its last ones.
    const int* __restrict__ row_end, // for tables of different lengths: where every series ends in QKV and in attn_mask. Else null
    int first)       // the first of the B series
{
    int q_b = first + blockIdx.z;
    int h = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 4 + wid;
    if (blockIdx.z >= B || h >= H || t >= S) return;
    int back = S - t;  // from the end of a series. All of them end at the same time.

    int D = H * 64;
    int stride_qkv = 3 * D;
    int h_off = h * 64;
    int d0 = lane * 2; // covers all 64 dims across 32 lanes!

    int q_at = row_end ? row_end[q_b] - back : q_b * S + t;
    size_t q_row = (size_t)q_at * stride_qkv + h_off + d0;
    float2 q_val = __half22float2(*reinterpret_cast<const __half2*>(QKV + q_row));

    int gs = grp_start[q_b];
    int gl = grp_len[q_b];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float2 acc = make_float2(0.0f, 0.0f);

    for (int j = 0; j < gl; ++j) {
        int k_b = grp_members[gs + j];
        int k_at = k_b * S + t;
        if (row_end) {
            k_at = row_end[k_b] - back;
            if (k_at < (k_b ? row_end[k_b - 1] : 0) || attn_mask[k_at] == 0) continue;  // a shorter series has not begun there
        } else if (attn_mask && attn_mask[k_b * mask_stride + mask_stride - back] == 0) {
            continue;
        }
        size_t k_row = (size_t)k_at * stride_qkv + h_off + d0;
        float2 k_val = __half22float2(*reinterpret_cast<const __half2*>(QKV + k_row + D));
        float2 v_val = __half22float2(*reinterpret_cast<const __half2*>(QKV + k_row + 2 * D));

        float dot_p = fmaf(q_val.x, k_val.x, q_val.y * k_val.y);
        float score = warp_sum_f32(dot_p); // Chronos-2 scale = 1.0!
        if (m_i == -INFINITY) {
            m_i = score; l_i = 1.0f; acc = v_val;
        } else if (score > m_i) {
            float alpha = __expf(fmaxf(m_i - score, -80.0f));
            l_i = fmaf(l_i, alpha, 1.0f);
            acc.x = fmaf(acc.x, alpha, v_val.x);
            acc.y = fmaf(acc.y, alpha, v_val.y);
            m_i = score;
        } else {
            float w = __expf(fmaxf(score - m_i, -80.0f));
            l_i += w;
            acc.x = fmaf(w, v_val.x, acc.x);
            acc.y = fmaf(w, v_val.y, acc.y);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t o_row = (size_t)q_at * D + h_off + d0;
    *reinterpret_cast<__half2*>(Out + o_row) = __floats2half2_rn(acc.x * inv_l, acc.y * inv_l);
}

// =========================================================================
// 8. Residual Add + RMSNorm for the last N_fut positions of every series
//    Reads them out of the full residual stream and starts a compact one.
// =========================================================================
extern "C" __global__ void chronos_last_rows_add_rmsnorm_f16(
    const float* __restrict__ res,    // [B * S, D] fp32
    const __half* __restrict__ delt,  // [B * N_fut, D] fp16
    const float* __restrict__ w,      // [D] fp32
    float* __restrict__ res_out,      // [B * N_fut, D] fp32
    __half* __restrict__ xnorm,       // [B * N_fut, D] fp16
    int S, int N_fut, int D, float eps)
{
    const int row = blockIdx.x, tid = threadIdx.x, threads = blockDim.x, D4 = D >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(res) + ((size_t)(row / N_fut + 1) * S - N_fut + row % N_fut) * D4;
    const uint2* d4 = reinterpret_cast<const uint2*>(delt) + (size_t)row * D4;
    float4* o4 = reinterpret_cast<float4*>(res_out) + (size_t)row * D4;
    __shared__ float part[8];

    float sum = 0.0f;
    for (int i = tid; i < D4; i += threads) {
        float4 d;
        unpack_h4_to_f4(d4[i], d);
        const float4 v = make_float4(r4[i].x + d.x, r4[i].y + d.y, r4[i].z + d.z, r4[i].w + d.w);
        o4[i] = v;
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = warp_sum_f32(sum);
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < threads >> 5; ++i) sum += part[i];
    const float inv = rsqrtf(sum / (float)D + eps);
    for (int i = tid; i < D4; i += threads) {
        const float4 v = o4[i], g = reinterpret_cast<const float4*>(w)[i];
        reinterpret_cast<uint2*>(xnorm)[(size_t)row * D4 + i] =
            pack_f4_to_h4(make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w));
    }
}

// =========================================================================
// 9. Output Bias + Rearrange [B, N_fut, Q, P] -> [B, Q, H] + Inverse InstanceNorm
//    Grid: (ceil(N_fut*P / 32), ceil(Q / 8), B_bucket), Block: (32, 8, 1)
// =========================================================================
extern "C" __global__ void chronos_unscale_rearrange_f32(
    const float* __restrict__ q_raw,      // [B_bucket * N_fut, Q * P] fp32
    const float* __restrict__ out_comb_b, // [Q * P] fp32
    const float2* __restrict__ loc_scale, // [B_bucket]
    float* __restrict__ out_quantiles,    // [B_actual, Q, H] fp32
    const ChronosDynParams* __restrict__ dyn,
    int N_fut, int Q, int P, int use_arcsinh)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    int H = dyn->H;
    if (h >= H || q >= Q || b >= dyn->B_actual) return;

    int n = h / P;
    int k = h - n * P;
    int col = q * P + k;
    int row = b * N_fut + n;

    float v = q_raw[(size_t)row * (size_t)(Q * P) + (size_t)col] + out_comb_b[col];
    if (use_arcsinh) {
        float vc = fminf(fmaxf(v, -80.0f), 80.0f);
        v = sinhf(vc);
    }
    float2 ls = loc_scale[b];
    out_quantiles[((size_t)b * (size_t)Q + (size_t)q) * (size_t)H + (size_t)h] = v * ls.y + ls.x;
}
