// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Apple Silicon Time-Series Forecaster Kernels (tf_ts_forecaster.metal)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — Metal 3 / Metal 4 MSL only.
//
// Supports two Apache-2.0 time-series architectures in one bare-Metal shader library:
//   1. Chronos-Bolt (amazon/chronos-bolt-small):
//      - Exact NaN-aware linear InstanceNorm + left-pad patching ([scaled, mask])
//      - Input / Output ResidualBlock (ReLU)
//      - 6-layer T5 Pre-RMSNorm Encoder (scale=1.0 FlashAttention-2 Dh=64 + 32-bucket rel-pos LUT in SRAM)
//      - 6-layer 1-step non-autoregressive T5 Decoder (T_dec=1 trivial V+O self-attn + single-token cross-attn)
//   2. PatchTST (ibm-granite/granite-timeseries-patchtst):
//      - Exact PatchTSTStdScaler / RevIN + sequence_start patchify + fused patch linear embedding + CLS + pos_enc
//      - Folded BatchNorm1d (Pre-Norm & Post-Norm) and LayerNorm support
//      - Dedicated register/SRAM Dh=8 multi-head attention (+ generic fallback)
//      - Single-encoder SIMD GEMM with fused bias + exact erf-GELU / ReLU / FP32 accum
//      - CLS / mean / max / flatten pooling + linear forecast head + transpose & inverse scaling

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant int  TSF_EPI      [[function_constant(0)]]; // 0=F16, 1=F32, 2=RELU_F16, 3=GELU_F16, 4=ACCUM_F32
constant bool TSF_HAS_BIAS [[function_constant(1)]];

constant int EPI_STORE_F16 = 0;
constant int EPI_STORE_F32 = 1;
constant int EPI_RELU_F16  = 2;
constant int EPI_GELU_F16  = 3;
constant int EPI_ACCUM_F32 = 4;

// =========================================================================
// Fast-Math-Safe Exact GELU (Abramowitz & Stegun 7.1.26, max err 1.5e-7)
// =========================================================================
inline float tsf_erf_as(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(clamp(-ax * ax, -80.0f, 0.0f));
    return s * y;
}

inline float tsf_gelu_exact(float x) {
    return 0.5f * x * (1.0f + tsf_erf_as(x * 0.7071067811865475f));
}

// =========================================================================
// The host selects the projection format once per model. Bolt and legacy
// PatchTST manifests keep their original packed half layout.
#ifdef TF_TSF_PATCHTST_FP32
using Storage = float;
using Storage4 = float4;
using StorageTile = simdgroup_float8x8;
#else
using Storage = half;
using Storage4 = half4;
using StorageTile = simdgroup_half8x8;
#endif

// 1. High-Efficiency Tiled GEMM (StorageTile, FP32 Accum)
//    C[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) with fused epilogue
// =========================================================================
struct GemmParams {
    int M, N, K;
};

inline void tsf_store_tile_8x8(
    threadgroup float* myOut,
    device const float* bias,
    device void* out,
    int rm, int cn, int M, int N, uint lane)
{
    _Pragma("unroll")
    for (int e = 0; e < 2; ++e) {
        int p64 = int(lane) * 2 + e;
        int r = p64 >> 3;
        int c = p64 & 7;
        int gm = rm + r;
        int gn = cn + c;
        if (gm >= M || gn >= N) continue;
        float y = myOut[p64];
        if (TSF_HAS_BIAS) y += bias[gn];
        size_t idx = (size_t)gm * (size_t)N + (size_t)gn;
        if (TSF_EPI == EPI_STORE_F32) {
            ((device float*)out)[idx] = y;
        } else if (TSF_EPI == EPI_ACCUM_F32) {
            ((device float*)out)[idx] += y;
        } else if (TSF_EPI == EPI_RELU_F16) {
            ((device Storage*)out)[idx] = Storage(max(y, 0.0f));
        } else if (TSF_EPI == EPI_GELU_F16) {
            ((device Storage*)out)[idx] = Storage(tsf_gelu_exact(y));
        } else {
            ((device Storage*)out)[idx] = Storage(y);
        }
    }
}

template <int BM, int BN, int BK, int SG_M, int SG_N>
kernel void tsf_gemm_sg_f16(
    device const Storage* X     [[buffer(0)]],
    device const Storage* W     [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out         [[buffer(3)]],
    constant GemmParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int TPG = SG_M * SG_N * 32;
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;
#ifdef TF_TSF_PATCHTST_FP32
    constexpr int STRIDE = BK + 4;
#else
    constexpr int STRIDE = BK + 8;
#endif
    constexpr int BK4 = BK / 4;

    threadgroup Storage sA[BM * STRIDE];
    threadgroup Storage sB[BN * STRIDE];

    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    if (m0 >= p.M || n0 >= p.N) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;
    int K = p.K;

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im) {
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    constexpr int A_VECS = BM * (BK / 4);
    constexpr int B_VECS = BN * (BK / 4);
    bool full_m = (m0 + BM <= p.M);
    bool full_n = (n0 + BN <= p.N);
    bool aligned_k = ((K & 3) == 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        bool full_k = aligned_k && (k0 + BK <= K);
        if (full_m && full_k) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < A_VECS; idx += TPG) {
                int r = idx / BK4;
                int c4 = (idx % BK4) << 2;
                *(threadgroup Storage4*)(sA + r * STRIDE + c4) =
                    *(device const Storage4*)(X + (size_t)(m0 + r) * K + k0 + c4);
            }
        } else {
            for (int idx = int(tid); idx < A_VECS; idx += TPG) {
                int r = idx / BK4;
                int c4 = (idx % BK4) << 2;
                int gm = m0 + r;
                Storage4 v = Storage4(0.0f);
                if (gm < p.M) {
                    int gk = k0 + c4;
                    if (gk + 4 <= K) {
                        v = *(device const Storage4*)(X + (size_t)gm * K + gk);
                    } else if (gk < K) {
                        device const Storage* xp = X + (size_t)gm * K + gk;
                        v.x = xp[0];
                        if (gk + 1 < K) v.y = xp[1];
                        if (gk + 2 < K) v.z = xp[2];
                    }
                }
                *(threadgroup Storage4*)(sA + r * STRIDE + c4) = v;
            }
        }
        if (full_n && full_k) {
            _Pragma("unroll")
            for (int idx = int(tid); idx < B_VECS; idx += TPG) {
                int r = idx / BK4;
                int c4 = (idx % BK4) << 2;
                *(threadgroup Storage4*)(sB + r * STRIDE + c4) =
                    *(device const Storage4*)(W + (size_t)(n0 + r) * K + k0 + c4);
            }
        } else {
            for (int idx = int(tid); idx < B_VECS; idx += TPG) {
                int r = idx / BK4;
                int c4 = (idx % BK4) << 2;
                int gn = n0 + r;
                Storage4 v = Storage4(0.0f);
                if (gn < p.N) {
                    int gk = k0 + c4;
                    if (gk + 4 <= K) {
                        v = *(device const Storage4*)(W + (size_t)gn * K + gk);
                    } else if (gk < K) {
                        device const Storage* wp = W + (size_t)gn * K + gk;
                        v.x = wp[0];
                        if (gk + 1 < K) v.y = wp[1];
                        if (gk + 2 < K) v.z = wp[2];
                    }
                }
                *(threadgroup Storage4*)(sB + r * STRIDE + c4) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        _Pragma("unroll")
        for (int kk = 0; kk < BK; kk += 8) {
            StorageTile a[TM];
            StorageTile b[TN];
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                simdgroup_load(a[im], sA + ((sg_m * TM + im) * 8) * STRIDE + kk, STRIDE);
            }
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in) {
                simdgroup_load(b[in], sB + ((sg_n * TN + in) * 8) * STRIDE + kk, STRIDE, 0, true);
            }
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im) {
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in) {
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[SG_M * SG_N * TN * 64];
    threadgroup float* myOut = sOut + sgid * (TN * 64);
    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            simdgroup_store(acc[im][in], myOut + in * 64, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            tsf_store_tile_8x8(myOut + in * 64, bias, out, rm, cn, p.M, p.N, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifdef TF_TSF_PATCHTST_FP32
template [[host_name("tsf_gemm_32x32_f16")]]
kernel void tsf_gemm_sg_f16<32, 32, 16, 2, 2>(
    device const Storage*, device const Storage*, device const float*, device void*,
    constant GemmParams&, uint2, uint, uint);

template [[host_name("tsf_gemm_32x64_f16")]]
kernel void tsf_gemm_sg_f16<32, 64, 16, 2, 2>(
    device const Storage*, device const Storage*, device const float*, device void*,
    constant GemmParams&, uint2, uint, uint);

template [[host_name("tsf_gemm_64x64_f16")]]
kernel void tsf_gemm_sg_f16<64, 64, 16, 2, 2>(
    device const Storage*, device const Storage*, device const float*, device void*,
    constant GemmParams&, uint2, uint, uint);
#else
template [[host_name("tsf_gemm_32x32_f16")]]
kernel void tsf_gemm_sg_f16<32, 32, 32, 2, 2>(
    device const Storage*, device const Storage*, device const float*, device void*,
    constant GemmParams&, uint2, uint, uint);

template [[host_name("tsf_gemm_32x64_f16")]]
kernel void tsf_gemm_sg_f16<32, 64, 32, 2, 2>(
    device const Storage*, device const Storage*, device const float*, device void*,
    constant GemmParams&, uint2, uint, uint);

template [[host_name("tsf_gemm_64x64_f16")]]
kernel void tsf_gemm_sg_f16<64, 64, 32, 2, 2>(
    device const Storage*, device const Storage*, device const float*, device void*,
    constant GemmParams&, uint2, uint, uint);
#endif

// =========================================================================
// 2. Vectorized GEMV (for small M <= 8: 1-step decoder & small batches)
//    4 simdgroups (128 threads) per TG -> 4 output rows per TG, grid=(ceil(N/4), M, 1)
// =========================================================================
kernel void tsf_gemv_f16(
    device const Storage* X     [[buffer(0)]], // [M, K] storage
    device const Storage* W     [[buffer(1)]], // [N, K] storage
    device const float* bias [[buffer(2)]], // [N] fp32 (if TSF_HAS_BIAS)
    device void* out         [[buffer(3)]], // [M, N] storage or fp32
    constant GemmParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int n = int(tgid.x) * 4 + int(sgid);
    int m = int(tgid.y);
    if (n >= p.N || m >= p.M) return;

    device const Storage* xr = X + (size_t)m * (size_t)p.K;
    device const Storage* wr = W + (size_t)n * (size_t)p.K;
    int K4 = p.K >> 2;
    device const Storage4* x4 = (device const Storage4*)xr;
    device const Storage4* w4 = (device const Storage4*)wr;

    float4 acc4 = float4(0.0f);
    for (int i = int(lane); i < K4; i += 32) {
        acc4 = fma(float4(x4[i]), float4(w4[i]), acc4);
    }
    float acc = acc4.x + acc4.y + acc4.z + acc4.w;

    int tail = K4 << 2;
    for (int k = tail + int(lane); k < p.K; k += 32) {
        acc = fma(float(xr[k]), float(wr[k]), acc);
    }

    float y = simd_sum(acc);
    if (lane == 0) {
        if (TSF_HAS_BIAS) y += bias[n];
        size_t idx = (size_t)m * (size_t)p.N + (size_t)n;
        if (TSF_EPI == EPI_STORE_F32) {
            ((device float*)out)[idx] = y;
        } else if (TSF_EPI == EPI_ACCUM_F32) {
            ((device float*)out)[idx] += y;
        } else if (TSF_EPI == EPI_RELU_F16) {
            ((device Storage*)out)[idx] = Storage(max(y, 0.0f));
        } else if (TSF_EPI == EPI_GELU_F16) {
            ((device Storage*)out)[idx] = Storage(tsf_gelu_exact(y));
        } else {
            ((device Storage*)out)[idx] = Storage(y);
        }
    }
}

// =========================================================================
// 3. Vectorized Elementwise Bias+ReLU / ReLU / RMSNorm Helpers
// =========================================================================
struct ElemParams {
    int M, N;
};

kernel void tsf_bias_relu_f16(
    device half* x        [[buffer(0)]],
    device const float* b [[buffer(1)]],
    constant ElemParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device half4* ptr = (device half4*)(x + (size_t)m * p.N + c4);
    float4 v = float4(*ptr) + *(device const float4*)(b + c4);
    *ptr = half4(max(v, float4(0.0f)));
}

kernel void tsf_relu_f16(
    device half* x [[buffer(0)]],
    constant ElemParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) * 4;
    int m = int(gid.y);
    if (c4 >= p.N || m >= p.M) return;
    device half4* ptr = (device half4*)(x + (size_t)m * p.N + c4);
    *ptr = max(*ptr, half4(0.0h));
}

struct RmsNormParams {
    int M, D;
    float eps;
};

// xnorm = row / rms(row) * w for a row of D4 * 4 values, of which a thread holds number tid, tid + tpg, ... of the fours: `kept` is
// its first, `squares` the sum of their squares.
inline void tsf_rmsnorm(device const float4* row, float4 kept, float squares, device const float4* w, device half4* xnorm, int D4, float eps,
                        threadgroup float* part, uint tid, uint tpg)
{
    squares = simd_sum(squares);
    if ((tid & 31) == 0) part[tid >> 5] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    squares = 0.0f;
    for (uint j = 0; j < (tpg >> 5); ++j) squares += part[j];
    const float inv = rsqrt(squares / float(4 * D4) + eps);
    for (int i = int(tid); i < D4; i += int(tpg)) xnorm[i] = half4((i < int(tpg) ? kept : row[i]) * inv * w[i]);
}

kernel void tsf_res_add_rmsnorm_f16(
    device float* res         [[buffer(0)]], // [M, D] fp32 residual (in/out)
    device const half* delt   [[buffer(1)]], // [M, D] fp16 delta
    device const float* w     [[buffer(2)]], // [D] fp32 next RMSNorm weight
    device half* xnorm        [[buffer(3)]], // [M, D] fp16 next RMSNorm output
    constant RmsNormParams& p [[buffer(4)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;
    int D4 = p.D >> 2;
    device float4* r4 = (device float4*)res + (size_t)row * D4;
    device const half4* d4 = (device const half4*)delt + (size_t)row * D4;

    float4 kept = float4(0.0f);
    float sum2 = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = r4[i] + float4(d4[i]);
        r4[i] = v;
        if (i < int(tpg)) kept = v;
        sum2 += dot(v, v);
    }

    threadgroup float part[32];
    tsf_rmsnorm(r4, kept, sum2, (device const float4*)w, (device half4*)xnorm + (size_t)row * D4, D4, p.eps, part, tid, tpg);
}

// =========================================================================
// 4. Chronos-Bolt Kernels
// =========================================================================
struct CbPrepParams {
    int B;
    int L_ctx;
    int N_patch;
    int P;
    int stride;
    int S_enc;
    int use_reg;
    int has_mask;
    float norm_eps;
};

// One threadgroup (256 threads) per series b in [0..B).
// Exact match to chronos-forecasting InstanceNorm + Patch(left-pad NaN) + concat([scaled, mask]).
kernel void tsf_cb_instnorm_patch_f16(
    device const float* ctx_in   [[buffer(0)]], // [B, L_ctx] fp32 (may contain NaN)
    device const float* mask_in  [[buffer(1)]], // [B, L_ctx] fp32 (or dummy if !has_mask)
    device half* patches_out     [[buffer(2)]], // [B * N_patch, 2 * P] fp16
    device int* attn_mask_out    [[buffer(3)]], // [B, S_enc], 0 hides a patch without a value
    device float2* loc_scale_out [[buffer(4)]], // [B] (loc, scale)
    constant CbPrepParams& p     [[buffer(5)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(b_u);
    if (b >= p.B) return;

    device const float* x = ctx_in + (size_t)b * (size_t)p.L_ctx;
    device const float* m_in = p.has_mask ? (mask_in + (size_t)b * (size_t)p.L_ctx) : nullptr;

    // Pass 1: nanmean (loc)
    float l_sum = 0.0f;
    uint l_cnt = 0;
    for (int i = int(tid); i < p.L_ctx; i += int(tpg)) {
        float v = x[i];
        if (!isnan(v)) {
            l_sum += v;
            l_cnt += 1;
        }
    }

    threadgroup float s_sum1[32];
    threadgroup uint  s_cnt1[32];
    threadgroup float s_loc;
    threadgroup float s_var[32];
    threadgroup uint  s_cnt2[32];
    threadgroup float s_scale;

    l_sum = simd_sum(l_sum);
    l_cnt = simd_sum(l_cnt);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) {
        s_sum1[sg] = l_sum;
        s_cnt1[sg] = l_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f;
        uint tc = 0;
        for (uint j = 0; j < nsg; ++j) {
            ts += s_sum1[j];
            tc += s_cnt1[j];
        }
        s_loc = (tc > 0) ? (ts / float(tc)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float loc = s_loc;

    // Pass 2: nanstd (scale)
    float v_sum = 0.0f;
    uint v_cnt = 0;
    for (int i = int(tid); i < p.L_ctx; i += int(tpg)) {
        float v = x[i];
        if (!isnan(v)) {
            float d = v - loc;
            v_sum += d * d;
            v_cnt += 1;
        }
    }
    v_sum = simd_sum(v_sum);
    v_cnt = simd_sum(v_cnt);
    if ((tid & 31) == 0) {
        s_var[sg] = v_sum;
        s_cnt2[sg] = v_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tv = 0.0f;
        uint tc = 0;
        for (uint j = 0; j < nsg; ++j) {
            tv += s_var[j];
            tc += s_cnt2[j];
        }
        float sc = (tc > 0) ? sqrt(tv / float(tc)) : 1.0f;
        if (sc == 0.0f) sc = p.norm_eps;
        s_scale = sc;
        loc_scale_out[b] = float2(loc, sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = s_scale;
    float inv_scale = 1.0f / scale;
    int P = p.P;
    int stride_p = 2 * P;
    int rem = p.L_ctx % P;
    int pad_left = (rem == 0) ? 0 : (P - rem);

    device half* p_dst = patches_out + (size_t)b * (size_t)p.N_patch * (size_t)stride_p;
    device int* m_dst = attn_mask_out + (size_t)b * (size_t)p.S_enc;

    // Pass 3: Build [scaled_patch, mask_patch]
    for (int n = int(tid); n < p.N_patch; n += int(tpg)) {
        device half* row = p_dst + (size_t)n * stride_p;
        int any_valid = 0;
        for (int k = 0; k < P; ++k) {
            int pos = n * p.stride + k;
            int src_idx = pos - pad_left;
            float val = 0.0f;
            float msk = 0.0f;
            if (src_idx >= 0 && src_idx < p.L_ctx) {
                float raw = x[src_idx];
                bool observed = p.has_mask ? (m_in[src_idx] > 0.0f) : (!isnan(raw));
                if (observed) {
                    msk = 1.0f;
                    any_valid = 1;
                    if (!isnan(raw)) {
                        val = (raw - loc) * inv_scale;
                    }
                }
            }
            row[k]     = half(val);
            row[P + k] = half(msk);
        }
        m_dst[n] = any_valid;
    }

    if (p.use_reg != 0 && tid == 0) {
        m_dst[p.N_patch] = 1;
    }
}

struct CbSeqAsmParams {
    int B, N_patch, S_enc, D, use_reg;
    float eps;
};

// Assemble [patch_emb + in_comb_b, reg_token] -> b_res (fp32) & Encoder L0 RMSNorm -> b_xnorm (fp16)
kernel void tsf_cb_seq_asm_rmsnorm_f16(
    device const float* patch_emb [[buffer(0)]], // [B * N_patch, D] fp32
    device const float* in_comb_b [[buffer(1)]], // [D] fp32
    device const float* reg_token [[buffer(2)]], // [D] fp32
    device const float* ln0_w     [[buffer(3)]], // [D] fp32
    device float* res_out         [[buffer(4)]], // [B * S_enc, D] fp32
    device half* xnorm_out        [[buffer(5)]], // [B * S_enc, D] fp16
    constant CbSeqAsmParams& p    [[buffer(6)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.B * p.S_enc) return;

    int b = row / p.S_enc;
    int s = row - b * p.S_enc;
    int D4 = p.D >> 2;

    bool is_reg = (p.use_reg != 0 && s == p.N_patch);
    int patch_row = b * p.N_patch + s;

    device const float4* src4 = is_reg
        ? (device const float4*)reg_token
        : ((device const float4*)patch_emb + (size_t)patch_row * D4);
    device const float4* bias4 = (device const float4*)in_comb_b;
    device float4* r4 = (device float4*)res_out + (size_t)row * D4;

    float4 kept = float4(0.0f);
    float sum2 = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = is_reg ? src4[i] : (src4[i] + bias4[i]);
        r4[i] = v;
        if (i < int(tpg)) kept = v;
        sum2 += dot(v, v);
    }

    threadgroup float part[32];
    tsf_rmsnorm(r4, kept, sum2, (device const float4*)ln0_w, (device half4*)xnorm_out + (size_t)row * D4, D4, p.eps, part, tid, tpg);
}

// Broadcast decoder start embedding [D] -> b_dec_res [B, D] (fp32) & Decoder L0 RMSNorm -> b_dec_xnorm [B, D] (fp16)
kernel void tsf_cb_dec_init_rmsnorm_f16(
    device const float* start_emb [[buffer(0)]], // [D] fp32
    device const float* ln0_w     [[buffer(1)]], // [D] fp32
    device float* dec_res_out     [[buffer(2)]], // [B, D] fp32
    device half* dec_xnorm_out    [[buffer(3)]], // [B, D] fp16
    constant RmsNormParams& p     [[buffer(4)]], // M = B, D = d_model, eps = ln_eps
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(row_u);
    if (b >= p.M) return;

    int D4 = p.D >> 2;
    device const float4* src4 = (device const float4*)start_emb;
    device float4* r4 = (device float4*)dec_res_out + (size_t)b * D4;

    float4 kept = float4(0.0f);
    float sum2 = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = src4[i];
        r4[i] = v;
        if (i < int(tpg)) kept = v;
        sum2 += dot(v, v);
    }

    threadgroup float part[32];
    tsf_rmsnorm(r4, kept, sum2, (device const float4*)ln0_w, (device half4*)dec_xnorm_out + (size_t)b * D4, D4, p.eps, part, tid, tpg);
}

// =========================================================================
// 4d. Chronos-Bolt Output Bias + Linear Inverse InstanceNorm
//     Reads qraw [B, Q * H_model] fp32, outputs [B, Q, H_out] fp32
// =========================================================================
struct CbUnscaleParams {
    int B, Q, H_model, H_out;
};

kernel void tsf_cb_unscale_f32(
    device const float* qraw      [[buffer(0)]], // [B, Q * H_model] fp32
    device const float* out_comb  [[buffer(1)]], // [Q * H_model] fp32
    device const float2* loc_sc   [[buffer(2)]], // [B] (loc, scale)
    device float* out             [[buffer(3)]], // [B, Q, H_out] fp32
    constant CbUnscaleParams& p   [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])       // x = h [0..H_out), y = q [0..Q), z = b [0..B)
{
    int h = int(gid.x);
    int q = int(gid.y);
    int b = int(gid.z);
    if (h >= p.H_out || q >= p.Q || b >= p.B) return;

    int out_dim = p.Q * p.H_model;
    int col = q * p.H_model + h;
    float v = qraw[(size_t)b * out_dim + col] + out_comb[col];
    float2 ls = loc_sc[b];
    out[((size_t)b * p.Q + q) * p.H_out + h] = fma(v, ls.y, ls.x);
}

// =========================================================================
// 5. PatchTST Kernels
// =========================================================================
struct PtPrepParams {
    int B, L, C;
    int P, stride, seq_start, N_patch, S, D;
    int use_cls;
    int pre_norm;
    int norm_type;      // 0 = folded BatchNorm1d affine, 1 = LayerNorm
    int scaling_mode;   // 0 = none, 1 = std, 2 = mean
    int has_mask;
    int has_revin_aff;
    float min_scale;
};

// One threadgroup (128 threads) per (b, c) series channel.
// Fuses: PatchTSTStdScaler (RevIN) + sequence_start patchify + Linear(P->D) + CLS + pos_enc + L0 Pre-BN!
kernel void tsf_pt_scale_embed_f16(
    device const float* past_vals [[buffer(0)]], // [B, L, C] fp32
    device const float* mask_in   [[buffer(1)]], // [B, L, C] fp32 (or dummy)
    device const float* emb_w     [[buffer(2)]], // [D, P] fp32
    device const float* emb_b     [[buffer(3)]], // [D] fp32
    device const float* cls_tok   [[buffer(4)]], // [D] fp32
    device const float* pos_enc   [[buffer(5)]], // [S, D] fp32
    device const float* revin_w   [[buffer(6)]], // [C] fp32 (or dummy)
    device const float* revin_b   [[buffer(7)]], // [C] fp32 (or dummy)
    device const float* l0_bn_s   [[buffer(8)]], // [D] fp32 (folded L0 BN1 scale)
    device const float* l0_bn_b   [[buffer(9)]], // [D] fp32 (folded L0 BN1 shift)
    device float2* loc_scale_out  [[buffer(10)]],// [B * C] (loc, scale)
    device float* res_out         [[buffer(11)]],// [B * C * S, D] fp32
    device Storage* xnorm_out        [[buffer(12)]],// [B * C * S, D] storage
    constant PtPrepParams& p      [[buffer(13)]],
    uint bc_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int bc = int(bc_u);
    if (bc >= p.B * p.C) return;

    int b = bc / p.C;
    int c = bc - b * p.C;
    size_t b_base = (size_t)b * (size_t)p.L * (size_t)p.C + (size_t)c;

    threadgroup float s_red1[32];
    threadgroup float s_red2[32];
    threadgroup float s_loc;
    threadgroup float s_scale;
    threadgroup float sPatch[128];

    uint sg = tid >> 5;
    uint nsg = tpg >> 5;

    if (p.scaling_mode == 1) {
        // PatchTSTStdScaler: denom = max(sum(m), 1.0), loc = sum(x*m)/denom, scale = sqrt(sum(((x-loc)*m)^2)/denom + min_scale)
        float sum_x = 0.0f;
        float sum_m = 0.0f;
        for (int t = int(tid); t < p.L; t += int(tpg)) {
            size_t idx = b_base + (size_t)t * (size_t)p.C;
            float m = p.has_mask ? ((mask_in[idx] > 0.0f) ? 1.0f : 0.0f) : 1.0f;
            float xv = past_vals[idx];
            if (isnan(xv)) { xv = 0.0f; m = 0.0f; }
            sum_x += xv * m;
            sum_m += m;
        }
        sum_x = simd_sum(sum_x);
        sum_m = simd_sum(sum_m);
        if ((tid & 31) == 0) {
            s_red1[sg] = sum_x;
            s_red2[sg] = sum_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tx = 0.0f, tm = 0.0f;
            for (uint j = 0; j < nsg; ++j) { tx += s_red1[j]; tm += s_red2[j]; }
            float denom = max(tm, 1.0f);
            s_loc = tx / denom;
            s_red2[0] = denom;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float loc = s_loc;
        float denom = s_red2[0];

        float sum_v = 0.0f;
        for (int t = int(tid); t < p.L; t += int(tpg)) {
            size_t idx = b_base + (size_t)t * (size_t)p.C;
            float m = p.has_mask ? ((mask_in[idx] > 0.0f) ? 1.0f : 0.0f) : 1.0f;
            float xv = past_vals[idx];
            if (isnan(xv)) { xv = 0.0f; m = 0.0f; }
            float d = (xv - loc) * m;
            sum_v += d * d;
        }
        sum_v = simd_sum(sum_v);
        if ((tid & 31) == 0) s_red1[sg] = sum_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tv = 0.0f;
            for (uint j = 0; j < nsg; ++j) tv += s_red1[j];
            float sc = sqrt(tv / denom + p.min_scale);
            s_scale = sc;
            loc_scale_out[bc] = float2(loc, sc);
        }
    } else if (p.scaling_mode == 2) {
        // PatchTSTMeanScaler (per-channel)
        float sum_ax = 0.0f;
        float sum_m = 0.0f;
        for (int t = int(tid); t < p.L; t += int(tpg)) {
            size_t idx = b_base + (size_t)t * (size_t)p.C;
            float m = p.has_mask ? ((mask_in[idx] > 0.0f) ? 1.0f : 0.0f) : 1.0f;
            float xv = past_vals[idx];
            if (isnan(xv)) { xv = 0.0f; m = 0.0f; }
            sum_ax += fabs(xv) * m;
            sum_m += m;
        }
        sum_ax = simd_sum(sum_ax);
        sum_m = simd_sum(sum_m);
        if ((tid & 31) == 0) {
            s_red1[sg] = sum_ax;
            s_red2[sg] = sum_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tx = 0.0f, tm = 0.0f;
            for (uint j = 0; j < nsg; ++j) { tx += s_red1[j]; tm += s_red2[j]; }
            float sc = max(tx / max(tm, 1.0f), p.min_scale);
            s_loc = 0.0f;
            s_scale = sc;
            loc_scale_out[bc] = float2(0.0f, sc);
        }
    } else {
        if (tid == 0) {
            s_loc = 0.0f;
            s_scale = 1.0f;
            loc_scale_out[bc] = float2(0.0f, 1.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float loc = s_loc;
    float inv_scale = 1.0f / s_scale;
    float rw = p.has_revin_aff ? revin_w[c] : 1.0f;
    float rb = p.has_revin_aff ? revin_b[c] : 0.0f;
    bool fuse_bn0 = (p.pre_norm != 0 && p.norm_type == 0);
    bool write_raw_xnorm = (p.pre_norm == 0);

    size_t seq_base = (size_t)bc * (size_t)p.S;

    // Emit CLS token at s = 0
    if (p.use_cls != 0) {
        device float* r_dst = res_out + seq_base * (size_t)p.D;
        device Storage* x_dst = xnorm_out + seq_base * (size_t)p.D;
        for (int d = int(tid); d < p.D; d += int(tpg)) {
            float v = cls_tok[d] + pos_enc[d];
            r_dst[d] = v;
            if (fuse_bn0) {
                x_dst[d] = Storage(fma(v, l0_bn_s[d], l0_bn_b[d]));
            } else if (write_raw_xnorm) {
                x_dst[d] = Storage(v);
            }
        }
    }

    // Patchify (from sequence_start) + Linear(P -> D) + pos_enc + optional L0 Pre-BN
    for (int n = 0; n < p.N_patch; ++n) {
        int t0 = p.seq_start + n * p.stride;
        for (int k = int(tid); k < p.P; k += int(tpg)) {
            size_t idx = b_base + (size_t)(t0 + k) * (size_t)p.C;
            float raw = past_vals[idx];
            if (isnan(raw)) raw = 0.0f;
            float sv = (raw - loc) * inv_scale;
            if (p.has_revin_aff) sv = fma(sv, rw, rb);
            sPatch[k] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int s_idx = n + p.use_cls;
        device float* r_dst = res_out + (seq_base + (size_t)s_idx) * (size_t)p.D;
        device Storage* x_dst = xnorm_out + (seq_base + (size_t)s_idx) * (size_t)p.D;
        device const float* pe_row = pos_enc + (size_t)s_idx * (size_t)p.D;

        for (int d = int(tid); d < p.D; d += int(tpg)) {
            device const float* wr = emb_w + (size_t)d * (size_t)p.P;
            float acc = emb_b[d] + pe_row[d];
            for (int k = 0; k < p.P; ++k) {
                acc = fma(sPatch[k], wr[k], acc);
            }
            r_dst[d] = acc;
            if (fuse_bn0) {
                x_dst[d] = Storage(fma(acc, l0_bn_s[d], l0_bn_b[d]));
            } else if (write_raw_xnorm) {
                x_dst[d] = Storage(acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =========================================================================
// 5b. Dedicated Register/SRAM Dh=8 Multi-Head Attention for PatchTST (S <= 128)
//     4 simdgroups (128 threads) per TG -> 4 heads per TG, grid=(ceil(H/4), B*C, 1)
// =========================================================================
struct PtAttnParams {
    int BC, S, H, Dh;
    float scale;
};

template <int MAX_S>
kernel void tsf_pt_attn_hd8_impl(
    device const Storage* QKV [[buffer(0)]], // [BC * S, 3 * D] storage (already includes bias!)
    device Storage* Out       [[buffer(1)]], // [BC * S, D] storage
    constant PtAttnParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = ceil(H/4), y = bc [0..BC)
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.x) * 4 + int(sgid);
    int bc = int(tgid.y);
    if (bc >= p.BC) return;
    const bool used = h < p.H; // An idle SIMD group must still reach the barrier.

    int S = p.S;
    int D = p.H * 8;
    int stride_qkv = 3 * D;
    int h_off = h * 8;
    size_t qkv_base = (size_t)bc * (size_t)S * (size_t)stride_qkv + (size_t)h_off;
    size_t out_base = (size_t)bc * (size_t)S * (size_t)D + (size_t)h_off;

    threadgroup Storage sK_all[4 * MAX_S * 8];
    threadgroup Storage sV_all[4 * MAX_S * 8];
    threadgroup Storage* sK = sK_all + sgid * (MAX_S * 8);
    threadgroup Storage* sV = sV_all + sgid * (MAX_S * 8);

    // Collaboratively load K and V for all S tokens into SRAM
    for (int k = int(lane); used && k < S; k += 32) {
        size_t row_off = qkv_base + (size_t)k * (size_t)stride_qkv;
        *(threadgroup Storage4*)(sK + k * 8 + 0) = *(device const Storage4*)(QKV + row_off + D + 0);
        *(threadgroup Storage4*)(sK + k * 8 + 4) = *(device const Storage4*)(QKV + row_off + D + 4);
        *(threadgroup Storage4*)(sV + k * 8 + 0) = *(device const Storage4*)(QKV + row_off + 2 * D + 0);
        *(threadgroup Storage4*)(sV + k * 8 + 4) = *(device const Storage4*)(QKV + row_off + 2 * D + 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!used) return;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;

    // Each lane handles query tokens q = lane, lane + 32, ...
    for (int q = int(lane); q < S; q += 32) {
        size_t q_off = qkv_base + (size_t)q * (size_t)stride_qkv;
        float4 q0 = float4(*(device const Storage4*)(QKV + q_off + 0)) * q_scale;
        float4 q1 = float4(*(device const Storage4*)(QKV + q_off + 4)) * q_scale;

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);

        for (int k = 0; k < S; ++k) {
            float4 k0 = float4(*(threadgroup const Storage4*)(sK + k * 8 + 0));
            float4 k1 = float4(*(threadgroup const Storage4*)(sK + k * 8 + 4));
            float score = dot(q0, k0) + dot(q1, k1);

            float m_new = max(m_i, score);
            float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(clamp(m_i - m_new, -115.0f, 0.0f));
            float w = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
            l_i = fma(l_i, alpha, w);
            m_i = m_new;

            float4 v0 = float4(*(threadgroup const Storage4*)(sV + k * 8 + 0));
            float4 v1 = float4(*(threadgroup const Storage4*)(sV + k * 8 + 4));
            acc0 = fma(acc0, alpha, w * v0);
            acc1 = fma(acc1, alpha, w * v1);
        }

        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        size_t dst_off = out_base + (size_t)q * (size_t)D;
        *(device Storage4*)(Out + dst_off + 0) = Storage4(acc0 * inv_l);
        *(device Storage4*)(Out + dst_off + 4) = Storage4(acc1 * inv_l);
    }
}

template [[host_name("tsf_pt_attn_hd8_s64")]]
kernel void tsf_pt_attn_hd8_impl<64>(
    device const Storage*, device Storage*, constant PtAttnParams&, uint2, uint, uint);

template [[host_name("tsf_pt_attn_hd8")]]
kernel void tsf_pt_attn_hd8_impl<128>(
    device const Storage*, device Storage*, constant PtAttnParams&, uint2, uint, uint);

// Fast CLS-only (q = 0) attention for the final PatchTST encoder layer (Dh <= 64):
// 1 simdgroup (32 lanes) per (h, bc), cooperating over all S keys with zero barriers!
kernel void tsf_pt_attn_cls_q0(
    device const Storage* QKV [[buffer(0)]], // [BC * S, 3 * D] storage
    device Storage* Out       [[buffer(1)]], // [BC, D] storage
    constant PtAttnParams& p  [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]], // x = h, y = bc
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.x);
    int bc = int(tgid.y);
    if (h >= p.H || bc >= p.BC) return;

    int S = p.S;
    int Dh = p.Dh;
    int D = p.H * Dh;
    int stride_qkv = 3 * D;
    size_t qkv_base = (size_t)bc * (size_t)S * (size_t)stride_qkv + (size_t)(h * Dh);

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;

    if (Dh == 8) {
        float4 q0 = float4(*(device const Storage4*)(QKV + qkv_base + 0)) * q_scale;
        float4 q1 = float4(*(device const Storage4*)(QKV + qkv_base + 4)) * q_scale;
        float m_loc = -INFINITY;
        for (int k = int(lane); k < S; k += 32) {
            size_t ro = qkv_base + (size_t)k * (size_t)stride_qkv + (size_t)D;
            float4 k0 = float4(*(device const Storage4*)(QKV + ro + 0));
            float4 k1 = float4(*(device const Storage4*)(QKV + ro + 4));
            m_loc = max(m_loc, dot(q0, k0) + dot(q1, k1));
        }
        float m_max = simd_max(m_loc);
        float l_loc = 0.0f;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (int k = int(lane); k < S; k += 32) {
            size_t ro = qkv_base + (size_t)k * (size_t)stride_qkv;
            float4 k0 = float4(*(device const Storage4*)(QKV + ro + (size_t)D + 0));
            float4 k1 = float4(*(device const Storage4*)(QKV + ro + (size_t)D + 4));
            float sc = dot(q0, k0) + dot(q1, k1);
            float w = fast::exp2(clamp(sc - m_max, -115.0f, 0.0f));
            l_loc += w;
            float4 v0 = float4(*(device const Storage4*)(QKV + ro + (size_t)(2 * D) + 0));
            float4 v1 = float4(*(device const Storage4*)(QKV + ro + (size_t)(2 * D) + 4));
            acc0 = fma(w, v0, acc0);
            acc1 = fma(w, v1, acc1);
        }
        float l_sum = simd_sum(l_loc);
        float4 o0 = float4(simd_sum(acc0.x), simd_sum(acc0.y), simd_sum(acc0.z), simd_sum(acc0.w));
        float4 o1 = float4(simd_sum(acc1.x), simd_sum(acc1.y), simd_sum(acc1.z), simd_sum(acc1.w));
        if (lane == 0) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            size_t dst = (size_t)bc * (size_t)D + (size_t)(h * 8);
            *(device Storage4*)(Out + dst + 0) = Storage4(o0 * inv_l);
            *(device Storage4*)(Out + dst + 4) = Storage4(o1 * inv_l);
        }
        return;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float q_reg[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = (Dh + 31) / 32;
    for (int e = 0; e < n_el; ++e) {
        int d = int(lane) + e * 32;
        q_reg[e] = (d < Dh) ? (float(QKV[qkv_base + d]) * q_scale) : 0.0f;
    }
    for (int k = 0; k < S; ++k) {
        size_t ro = qkv_base + (size_t)k * (size_t)stride_qkv;
        float partial = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = int(lane) + e * 32;
            if (d < Dh) partial = fma(q_reg[e], float(QKV[ro + D + d]), partial);
        }
        float score = simd_sum(partial);
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(clamp(m_i - m_new, -115.0f, 0.0f));
        float w = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
        l_i = fma(l_i, alpha, w);
        m_i = m_new;
        for (int e = 0; e < n_el; ++e) {
            int d = int(lane) + e * 32;
            if (d < Dh) acc[e] = fma(acc[e], alpha, w * float(QKV[ro + 2 * D + d]));
        }
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t dst = (size_t)bc * (size_t)D + (size_t)(h * Dh);
    for (int e = 0; e < n_el; ++e) {
        int d = int(lane) + e * 32;
        if (d < Dh) Out[dst + d] = Storage(acc[e] * inv_l);
    }
}

struct PtGatherClsParams {
    int BC, S, D;
};

kernel void tsf_pt_gather_cls_f32(
    device const float* res_in  [[buffer(0)]], // [BC * S, D] fp32
    device float* cls_out       [[buffer(1)]], // [BC, D] fp32
    constant PtGatherClsParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d4 = int(gid.x);
    int bc = int(gid.y);
    if (d4 * 4 >= p.D || bc >= p.BC) return;
    size_t src_off = (size_t)bc * (size_t)p.S * (size_t)p.D + (size_t)(d4 * 4);
    size_t dst_off = (size_t)bc * (size_t)p.D + (size_t)(d4 * 4);
    *(device float4*)(cls_out + dst_off) = *(device const float4*)(res_in + src_off);
}

// Generic PatchTST attention fallback for arbitrary Dh <= 128 or S > 128
// 1 simdgroup (32 lanes) per (bc, h, q): grid=(S, H, BC), tpg=(32, 1, 1)
kernel void tsf_pt_attn_generic(
    device const Storage* QKV [[buffer(0)]],
    device Storage* Out       [[buffer(1)]],
    constant PtAttnParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q, y = h, z = bc
    uint lane [[thread_index_in_simdgroup]])
{
    int q = int(tgid.x);
    int h = int(tgid.y);
    int bc = int(tgid.z);
    if (q >= p.S || h >= p.H || bc >= p.BC) return;

    int D = p.H * p.Dh;
    int stride_qkv = 3 * D;
    int h_off = h * p.Dh;
    size_t qkv_base = (size_t)bc * (size_t)p.S * (size_t)stride_qkv + (size_t)h_off;
    size_t out_base = (size_t)bc * (size_t)p.S * (size_t)D + (size_t)h_off;

    constexpr float LOG2E = 1.4426950408889634f;
    float q_scale = p.scale * LOG2E;

    float q_reg[4];
    float acc[4];
    int n_it = 0;
    for (int d = int(lane); d < p.Dh; d += 32) {
        q_reg[n_it] = float(QKV[qkv_base + (size_t)q * stride_qkv + d]) * q_scale;
        acc[n_it] = 0.0f;
        ++n_it;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    for (int k = 0; k < p.S; ++k) {
        size_t k_off = qkv_base + (size_t)k * stride_qkv + (size_t)D;
        float dot_part = 0.0f;
        int it = 0;
        for (int d = int(lane); d < p.Dh; d += 32) {
            dot_part = fma(q_reg[it], float(QKV[k_off + d]), dot_part);
            ++it;
        }
        float score = simd_sum(dot_part);
        float m_new = max(m_i, score);
        float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(clamp(m_i - m_new, -115.0f, 0.0f));
        float w = fast::exp2(clamp(score - m_new, -115.0f, 0.0f));
        l_i = fma(l_i, alpha, w);
        m_i = m_new;

        size_t v_off = k_off + (size_t)D;
        it = 0;
        for (int d = int(lane); d < p.Dh; d += 32) {
            acc[it] = fma(acc[it], alpha, w * float(QKV[v_off + d]));
            ++it;
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    int it = 0;
    for (int d = int(lane); d < p.Dh; d += 32) {
        Out[out_base + (size_t)q * D + d] = Storage(acc[it] * inv_l);
        ++it;
    }
}

// =========================================================================
// 5c. PatchTST Fused Residual Add + Folded BatchNorm1d / LayerNorm
// =========================================================================
struct PtNormParams {
    int M, D;
    int mode; // 0=PreBN (res+=d; x=res*s+b), 1=PostBN (res=(res+d)*s+b; x=res), 2=ResOnly (res+=d)
    float eps;
};

kernel void tsf_pt_res_bn_f16(
    device float* res          [[buffer(0)]], // [M, D] fp32
    device const Storage* delt    [[buffer(1)]], // [M, D] storage (already includes linear bias)
    device const float* scale  [[buffer(2)]], // [D] fp32
    device const float* shift  [[buffer(3)]], // [D] fp32
    device Storage* xnorm         [[buffer(4)]], // [M, D] storage
    constant PtNormParams& p   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])    // x = d4 [0..D/4), y = m [0..M)
{
    int d4 = int(gid.x);
    int m = int(gid.y);
    int D4 = p.D >> 2;
    if (d4 >= D4 || m >= p.M) return;

    size_t idx = (size_t)m * (size_t)D4 + (size_t)d4;
    device float4* r4 = (device float4*)res;
    device const Storage4* del4 = (device const Storage4*)delt;

    float4 v = r4[idx] + float4(del4[idx]);
    if (p.mode == 2) {
        r4[idx] = v;
        return;
    }
    float4 s4 = ((device const float4*)scale)[d4];
    float4 b4 = ((device const float4*)shift)[d4];
    if (p.mode == 0) {
        // Pre-BatchNorm: residual stays unnormalized, xnorm gets folded BN
        r4[idx] = v;
        ((device Storage4*)xnorm)[idx] = Storage4(fma(v, s4, b4));
    } else {
        // Post-BatchNorm: residual becomes normalized, xnorm = Storage(res)
        float4 y = fma(v, s4, b4);
        r4[idx] = y;
        ((device Storage4*)xnorm)[idx] = Storage4(y);
    }
}

// Standalone LayerNorm or Fused Residual Add + LayerNorm for PatchTST checkpoints with norm_type="layernorm"
// mode: 0=PreLN (res+=d; x=LN(res)), 1=PostLN (res=LN(res+d); x=res), 3=StandaloneLN (x=LN(res))
kernel void tsf_pt_res_ln_f16(
    device float* res          [[buffer(0)]], // [M, D] fp32
    device const Storage* delt    [[buffer(1)]], // [M, D] storage
    device const float* ln_w   [[buffer(2)]], // [D] fp32
    device const float* ln_b   [[buffer(3)]], // [D] fp32
    device Storage* xnorm         [[buffer(4)]], // [M, D] storage
    constant PtNormParams& p   [[buffer(5)]],
    uint row_u [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int row = int(row_u);
    if (row >= p.M) return;
    int D4 = p.D >> 2;
    device float4* r4 = (device float4*)res + (size_t)row * D4;
    device const Storage4* d4 = (device const Storage4*)delt + (size_t)row * D4;

    float4 loc[4];
    float sum = 0.0f, sum2 = 0.0f;
    int cnt = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (p.mode == 3) ? r4[i] : (r4[i] + float4(d4[i]));
        if (p.mode == 0) r4[i] = v;
        if (cnt < 4) loc[cnt] = v;
        cnt++;
        sum += v.x + v.y + v.z + v.w;
        sum2 += dot(v, v);
    }

    threadgroup float s_sum[32];
    threadgroup float s_sum2[32];
    threadgroup float s_mean;
    threadgroup float s_inv;
    sum = simd_sum(sum);
    sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint nsg = tpg >> 5;
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.D);
        float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
        s_mean = mean;
        s_inv = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = s_mean, inv = s_inv;
    device const float4* w4 = (device const float4*)ln_w;
    device const float4* b4 = (device const float4*)ln_b;
    device Storage4* y4 = (device Storage4*)xnorm + (size_t)row * D4;

    int idx = 0;
    for (int i = int(tid); i < D4; i += int(tpg)) {
        float4 v = (idx < 4) ? loc[idx] : ((p.mode == 1) ? (r4[i] + float4(d4[i])) : r4[i]);
        idx++;
        float4 y = fma((v - mean) * inv, w4[i], b4[i]);
        if (p.mode == 1) r4[i] = y;
        y4[i] = Storage4(y);
    }
}

// =========================================================================
// 5d. PatchTST Pooling (CLS / mean / max / flatten) -> [B * C, head_in_dim] storage
// =========================================================================
struct PtPoolParams {
    int BC, S, D;
    int pooling_type; // 0=cls, 1=mean, 2=max, 3=flatten
    int use_cls;
};

kernel void tsf_pt_pool_f16(
    device const float* res [[buffer(0)]], // [BC * S, D] fp32
    device Storage* pooled     [[buffer(1)]], // [BC, head_in_dim] storage
    constant PtPoolParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) // x = col [0..head_in_dim), y = bc [0..BC)
{
    int col = int(gid.x);
    int bc = int(gid.y);
    if (bc >= p.BC) return;

    size_t seq_base = (size_t)bc * (size_t)p.S;
    if (p.pooling_type == 0) {
        if (col >= p.D) return;
        pooled[(size_t)bc * p.D + col] = Storage(res[seq_base * p.D + col]);
    } else if (p.pooling_type == 1) {
        if (col >= p.D) return;
        float acc = 0.0f;
        for (int s = 0; s < p.S; ++s) {
            acc += res[(seq_base + (size_t)s) * p.D + col];
        }
        pooled[(size_t)bc * p.D + col] = Storage(acc / float(p.S));
    } else if (p.pooling_type == 2) {
        if (col >= p.D) return;
        float best = -INFINITY;
        for (int s = 0; s < p.S; ++s) {
            best = max(best, res[(seq_base + (size_t)s) * p.D + col]);
        }
        pooled[(size_t)bc * p.D + col] = Storage(best);
    } else {
        int n_tok = p.S - p.use_cls;
        int head_dim = n_tok * p.D;
        if (col >= head_dim) return;
        int s = col / p.D + p.use_cls;
        int d = col % p.D;
        pooled[(size_t)bc * head_dim + col] = Storage(res[(seq_base + (size_t)s) * p.D + d]);
    }
}

// =========================================================================
// 5e. PatchTST Inverse Scale + Transpose [B, C, H_pred] -> [B, H_pred, C] fp32
// =========================================================================
struct PtUnscaleParams {
    int B, C, H_pred;
    int has_revin_aff;
};

kernel void tsf_pt_unscale_transpose_f32(
    device const float* head_raw [[buffer(0)]], // [B * C, H_pred] fp32
    device const float2* loc_sc  [[buffer(1)]], // [B * C] (loc, scale)
    device const float* revin_w  [[buffer(2)]], // [C] fp32 (or dummy)
    device const float* revin_b  [[buffer(3)]], // [C] fp32 (or dummy)
    device float* out            [[buffer(4)]], // [B, H_pred, C] fp32
    constant PtUnscaleParams& p  [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])      // x = t [0..H_pred), y = c [0..C), z = b [0..B)
{
    int t = int(gid.x);
    int c = int(gid.y);
    int b = int(gid.z);
    if (t >= p.H_pred || c >= p.C || b >= p.B) return;

    int bc = b * p.C + c;
    float v = head_raw[(size_t)bc * (size_t)p.H_pred + (size_t)t];
    if (p.has_revin_aff) {
        float w = revin_w[c];
        v = (v - revin_b[c]) / ((fabs(w) > 1e-12f) ? w : 1e-12f);
    }
    float2 ls = loc_sc[bc];
    out[((size_t)b * p.H_pred + t) * p.C + c] = fma(v, ls.y, ls.x);
}
