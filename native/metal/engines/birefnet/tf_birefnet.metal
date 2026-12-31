// SPDX-License-Identifier: MIT
// tinyfused bare-Metal BiRefNet-general (Swin-L + 20 DCNv2 + Decoder) Metal Kernels (v2 Optimized)
// Supports:
//   - FP16-mixed + MPSMatrixMultiplication (default: ALL Apple Silicon M1-M4, max|d| <= 9, IoU 0.9999+)
//   - Native Metal bfloat16 (simdgroup_bfloat8x8) on Apple9 / M3+ (TF_HAS_BF16=1)
//
// Zero cols buffer in DRAM for DCNv2, zero im2col buffer for Conv2d,
// zero N x N attention matrix in DRAM for ws=12 Window FlashAttention-2,
// zero concat copies in decoder via strided epilogue writes,
// 8-row threadgroup L2 swizzle, 64x64 precomputed-bilinear DCNv2, tiled SRAM ipt_blk1.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef TF_HAS_BF16
#define TF_HAS_BF16 0
#endif

constant int BF_EPI [[function_constant(10)]];
constant bool BF_HAS_BIAS [[function_constant(11)]];
constant bool BF_ADD_QKV_BIAS [[function_constant(12)]];
constant bool BF_ADD_PROJ_FC2_BIAS [[function_constant(13)]];
constant bool BF_RESIZE_ADD_BIAS [[function_constant(14)]];

// Convert the packer's contiguous [K, N] FP16 matrices to [N, K].
kernel void bf_transpose_gemm_weights(
    device const ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant int2& dims [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= uint(dims.x) || gid.y >= uint(dims.y)) return;
    dst[size_t(gid.x) * dims.y + gid.y] = src[size_t(gid.y) * dims.x + gid.x];
}

constant int BF_EPI_STORE_T      = 0;
constant int BF_EPI_GELU_T       = 1;
constant int BF_EPI_RELU_T       = 2;
constant int BF_EPI_RESIDUAL_F32 = 3;
constant int BF_EPI_STORE_F32    = 4;
constant int BF_EPI_ADD_T        = 5;
constant int BF_EPI_OFF_MOD      = 7;

inline float bf_sigmoid(float x) {
    return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

// Exact A&S 7.1.26 erf approximation (max err 1.5e-7, 0 NaNs under fast-math)
inline float bf_erff(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t
                     * exp(clamp(-a * a, -80.0f, 0.0f));
    return s * y;
}

inline float bf_gelu(float x) {
    return 0.5f * x * (1.0f + bf_erff(x * 0.7071067811865475f));
}

// 8-row tile swizzle for L2 weight reuse across large M
inline int2 swizzle_tile(uint2 tgid_raw, int tiles_x, int tiles_y) {
    int lin = int(tgid_raw.y) * tiles_x + int(tgid_raw.x);
    constexpr int GRP = 8;
    int grp_size = GRP * tiles_x;
    int g = lin / grp_size;
    int rem = lin - g * grp_size;
    int gy0 = g * GRP;
    int gh = min(GRP, tiles_y - gy0);
    return int2(rem / gh, gy0 + (rem % gh));
}

// =========================================================================
// Parameter Structs (must match tf_birefnet_engine.mm exactly)
// =========================================================================
struct BfGemmParams {
    int M, N, K;
    int out_stride, out_col_off;
    int m_off, m_end;
};

struct BfConvParams {
    int H, W, C_in, C_out;
    int kh, kw, pad;
    int out_stride, out_col_off;
    int n_off_ch;
    int m_off, m_end;
};

struct BfDcnParams {
    int H, W, k, pad;
    int out_stride, out_col_off;
    int m_off, m_end;
};

struct BfSwinLnParams {
    int H, W, Hp, Wp, C, shift;
};

struct BfWinAttnParams {
    int nW, nW_x, Hp, Wp, heads, C, shift;
};

struct BfPatchMergeParams {
    int H, W, C;
};

struct BfResizeParams {
    int H, W, OH, OW, C;
    int in_stride, in_col_off;
    int out_stride, out_col_off;
};

struct BfToPatchesParams {
    int H, W, h, w, hg, wg;
};

struct BfNormOutParams {
    int M, C, out_stride, out_col_off;
};

struct BfGapParams {
    int M, out_stride, out_col_off;
};

struct BfGateParams {
    int M, C;
};

struct BfPreParams {
    int H, W;
    float inv_max;
};

struct BfBiasActParams {
    int M, N, m_off, m_end;
};

// =========================================================================
// 1. ZERO-LOOP 128-BIT DOUBLE-BUFFERED NN SIMDGROUP GEMM (64x64x16 & 32x64x16)
//    C[M, N] = A[M, K] @ B[K, N] (+ bias), 100% TRUE FP32 ACCUMULATION!
//    10.75 KB SRAM (3x core occupancy!), non-transposed loads on BOTH A & B!
//    Fuses bias + GELU / ReLU / RESIDUAL_F32 / ADD_T in registers (0 extra passes!)
// =========================================================================
template <typename T, typename SG_T, int BM, int SG_M, int SG_N>
kernel void bf_gemm_nn_v8(
    device const T* A [[buffer(0)]],
    device const T* B [[buffer(1)]],   // [K, N] NN layout!
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant BfGemmParams& p [[buffer(4)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BN = 64, BK = 16;
    constexpr int SA = 24; // 16 + 8 (16-byte aligned!)
    constexpr int SB = 72; // 64 + 8 (16-byte aligned!)
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;

    int M_lim = p.m_end;
    int m_span = M_lim - p.m_off;
    int tiles_x = (p.N + 63) >> 6;
    int tiles_y = (m_span + BM - 1) / BM;
    int2 tg = swizzle_tile(tgid_raw, tiles_x, tiles_y);

    int m0 = p.m_off + tg.y * BM;
    int n0 = tg.x * 64;
    if (m0 >= M_lim || n0 >= p.N) return;

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;
    int K = p.K, N = p.N;

    threadgroup T sA[2][BM * SA];
    threadgroup T sB[2][BK * SB];

    int ar = int(tid >> 1);       // 0..63 (for BM=32 only tid < 64 loads A)
    int ac8 = int(tid & 1) << 3;  // 0 or 8
    int br = int(tid >> 3);       // 0..15
    int bc8 = int(tid & 7) << 3;  // 0, 8, ..., 56
    int gm_a = m0 + ar;
    int gn_b = n0 + bc8;
    bool a_ok = (ar < BM) && (gm_a < M_lim);
    bool b_ok = (gn_b < N);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Prefetch k0 = 0 (ONE 128-bit load of A + ONE 128-bit load of B per thread!)
    if (ar < BM) {
        *(threadgroup uint4*)(sA[0] + ar * SA + ac8) =
            a_ok ? *(device const uint4*)(A + (size_t)gm_a * K + ac8) : uint4(0);
    }
    *(threadgroup uint4*)(sB[0] + br * SB + bc8) =
        b_ok ? *(device const uint4*)(B + (size_t)br * N + gn_b) : uint4(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += 16) {
        int nxt = 1 - cur;
        int kn = k0 + 16;
        uint4 nextA = uint4(0), nextB = uint4(0);
        if (kn < K) {
            if (a_ok) nextA = *(device const uint4*)(A + (size_t)gm_a * K + kn + ac8);
            if (b_ok) nextB = *(device const uint4*)(B + (size_t)(kn + br) * N + gn_b);
        }

        _Pragma("unroll")
        for (int kk = 0; kk < 16; kk += 8) {
            SG_T a[TM], b[TN];
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                simdgroup_load(a[im], sA[cur] + ((sg_m * TM + im) * 8) * SA + kk, SA);
            _Pragma("unroll")
            for (int in = 0; in < TN; ++in)
                simdgroup_load(b[in], sB[cur] + kk * SB + (sg_n * TN + in) * 8, SB);
            _Pragma("unroll")
            for (int im = 0; im < TM; ++im)
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
        }

        if (kn < K) {
            if (ar < BM) *(threadgroup uint4*)(sA[nxt] + ar * SA + ac8) = nextA;
            *(threadgroup uint4*)(sB[nxt] + br * SB + bc8) = nextB;
        }
        cur = nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sOut[SG_M * SG_N * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    int ostr = p.out_stride;
    int ooff = p.out_col_off;

    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3);
                int gn = cn + (p64 & 7);
                if (gm >= M_lim || gn >= N) continue;
                float y = myOut[p64];
                if (BF_HAS_BIAS) y += bias[gn];
                size_t dst_idx = (size_t)gm * ostr + ooff + gn;
                if (BF_EPI == BF_EPI_RESIDUAL_F32) {
                    ((device float*)out)[dst_idx] += y;
                } else if (BF_EPI == BF_EPI_STORE_F32) {
                    ((device float*)out)[dst_idx] = y;
                } else if (BF_EPI == BF_EPI_GELU_T) {
                    ((device T*)out)[dst_idx] = T(bf_gelu(y));
                } else if (BF_EPI == BF_EPI_RELU_T) {
                    ((device T*)out)[dst_idx] = T(max(y, 0.0f));
                } else if (BF_EPI == BF_EPI_ADD_T) {
                    ((device T*)out)[dst_idx] = T(float(((device T*)out)[dst_idx]) + y);
                } else {
                    ((device T*)out)[dst_idx] = T(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Vectorized f32 -> half4 Bias + Exact erf GELU (for MPS NN f32 fc1 epilogue!)
kernel void bf_bias_gelu_f32_to_f16(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant BfBiasActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) << 2;
    int lr = int(gid.y);
    int gm = p.m_off + lr;
    if (c4 >= p.N || gm >= p.m_end) return;
    float4 v = *(device const float4*)(src + (size_t)lr * p.N + c4) + *(device const float4*)(bias + c4);
    float4 y = float4(bf_gelu(v.x), bf_gelu(v.y), bf_gelu(v.z), bf_gelu(v.w));
    *(device half4*)(dst + (size_t)gm * p.N + c4) = half4(y);
}

// Vectorized f32 -> half4 Bias + ReLU (for MPS NN f32 dec_att.conv1 epilogue!)
kernel void bf_bias_relu_f32_to_f16(
    device const float* src [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant BfBiasActParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) << 2;
    int lr = int(gid.y);
    int gm = p.m_off + lr;
    if (c4 >= p.N || gm >= p.m_end) return;
    float4 v = *(device const float4*)(src + (size_t)lr * p.N + c4) + *(device const float4*)(bias + c4);
    *(device half4*)(dst + (size_t)gm * p.N + c4) = half4(max(v, float4(0.0f)));
}

// Fused resize_ac(p_half) + lat_f32 + lat_b -> dst_half (strided!) for MPS NN f32 lateral blocks!
kernel void bf_resize_add_f32_to_f16(
    device const half* src [[buffer(0)]],
    device const float* lat_f32 [[buffer(1)]],
    device const float* lat_b [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant BfResizeParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), ox = int(gid.y), oy = int(gid.z);
    if (c >= p.C || ox >= p.OW || oy >= p.OH) return;
    float sy = (p.OH > 1 && p.H > 1)
        ? min(float(oy) * (float(p.H - 1) / float(p.OH - 1)), float(p.H - 1)) : 0.0f;
    float sx = (p.OW > 1 && p.W > 1)
        ? min(float(ox) * (float(p.W - 1) / float(p.OW - 1)), float(p.W - 1)) : 0.0f;
    int y0 = clamp(int(floor(sy)), 0, p.H - 1);
    int x0 = clamp(int(floor(sx)), 0, p.W - 1);
    int y1 = min(y0 + 1, p.H - 1);
    int x1 = min(x0 + 1, p.W - 1);
    float fy = sy - float(y0), fx = sx - float(x0);
    float hy = 1.0f - fy, hx = 1.0f - fx;
    size_t r0 = (size_t)y0 * p.W, r1 = (size_t)y1 * p.W;
    float v00 = float(src[(r0 + x0) * p.in_stride + p.in_col_off + c]);
    float v01 = float(src[(r0 + x1) * p.in_stride + p.in_col_off + c]);
    float v10 = float(src[(r1 + x0) * p.in_stride + p.in_col_off + c]);
    float v11 = float(src[(r1 + x1) * p.in_stride + p.in_col_off + c]);
    float up = (v00 * hx + v01 * fx) * hy + (v10 * hx + v11 * fx) * fy;
    size_t pix = (size_t)oy * p.OW + ox;
    float v = up + lat_f32[pix * p.C + c] + lat_b[c];
    dst[pix * p.out_stride + p.out_col_off + c] = half(v);
}

// =========================================================================
// 2. ZERO-LOOP 128-BIT SWIZZLED NN IMPLICIT-GEMM 2D CONV (ZERO im2col DRAM!)
//    Weight layout: tap-major NN [kh*kw, C_in, C_out_pad8] (100% 16-byte aligned!)
//    Non-transposed simdgroup_load on BOTH A & B, 6.4 KB SRAM!
// =========================================================================
template <typename T, typename SG_T, int BM, int SG_M, int SG_N>
kernel void bf_conv2d_sg(
    device const T* X [[buffer(0)]],
    device const T* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    device void* out2 [[buffer(4)]],
    constant BfConvParams& p [[buffer(5)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BN = 64, BK = 16;
    constexpr int SA = 24; // 16 + 8
    constexpr int SB = 72; // 64 + 8
    constexpr int TM = (BM / SG_M) / 8;
    constexpr int TN = (BN / SG_N) / 8;

    int M = p.m_end;
    int m_span = M - p.m_off;
    int tiles_x = (p.C_out + 63) >> 6;
    int tiles_y = (m_span + BM - 1) / BM;
    int2 tg = swizzle_tile(tgid_raw, tiles_x, tiles_y);

    int m0 = p.m_off + tg.y * BM;
    int n0 = tg.x * 64;
    if (m0 >= M || n0 >= p.C_out) return;

    threadgroup T sA[BM * SA];
    threadgroup T sB[BK * SB];
    threadgroup int s_oy[BM];
    threadgroup int s_ox[BM];

    if (int(tid) < BM) {
        int gm = m0 + int(tid);
        s_oy[tid] = gm / p.W;
        s_ox[tid] = gm % p.W;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg_m = int(sgid) / SG_N;
    int sg_n = int(sgid) % SG_N;
    uint lane = tid & 31;

    int ar = int(tid >> 1);       // 0..63
    int ac8 = int(tid & 1) << 3;  // 0 or 8
    int br = int(tid >> 3);       // 0..15
    int bc8 = int(tid & 7) << 3;  // 0, 8, ..., 56

    int Cin = p.C_in;
    int Cout = p.C_out;
    int Cout_pad = (Cout + 7) & ~7;
    int gn_b = n0 + bc8;
    bool b_ok = (gn_b < Cout_pad);
    bool a_row_ok = (ar < BM) && (m0 + ar < M);

    simdgroup_float8x8 acc[TM][TN];
    _Pragma("unroll")
    for (int im = 0; im < TM; ++im)
        _Pragma("unroll")
        for (int in = 0; in < TN; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int n_taps = p.kh * p.kw;
    size_t tap_stride = (size_t)Cin * Cout_pad;

    for (int tap = 0; tap < n_taps; ++tap) {
        int dy = tap / p.kw - p.pad;
        int dx = tap % p.kw - p.pad;
        device const T* w_tap = W + (size_t)tap * tap_stride;

        int iy = a_row_ok ? (s_oy[ar] + dy) : -1;
        int ix = a_row_ok ? (s_ox[ar] + dx) : -1;
        bool pix_in = a_row_ok && (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W);
        device const T* x_pix = pix_in ? (X + ((size_t)iy * p.W + ix) * Cin) : nullptr;

        for (int ci0 = 0; ci0 < Cin; ci0 += 16) {
            if (ar < BM) {
                *(threadgroup uint4*)(sA + ar * SA + ac8) =
                    pix_in ? *(device const uint4*)(x_pix + ci0 + ac8) : uint4(0);
            }
            *(threadgroup uint4*)(sB + br * SB + bc8) =
                b_ok ? *(device const uint4*)(w_tap + (size_t)(ci0 + br) * Cout_pad + gn_b) : uint4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            _Pragma("unroll")
            for (int kk = 0; kk < 16; kk += 8) {
                SG_T a[TM], b[TN];
                _Pragma("unroll")
                for (int im = 0; im < TM; ++im)
                    simdgroup_load(a[im], sA + ((sg_m * TM + im) * 8) * SA + kk, SA);
                _Pragma("unroll")
                for (int in = 0; in < TN; ++in)
                    simdgroup_load(b[in], sB + kk * SB + (sg_n * TN + in) * 8, SB);
                _Pragma("unroll")
                for (int im = 0; im < TM; ++im)
                    _Pragma("unroll")
                    for (int in = 0; in < TN; ++in)
                        simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float sOut[SG_M * SG_N * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    int ostr = p.out_stride;
    int ooff = p.out_col_off;
    int n_mod_ch = Cout - p.n_off_ch;

    for (int im = 0; im < TM; ++im) {
        int rm = m0 + (sg_m * TM + im) * 8;
        for (int in = 0; in < TN; ++in) {
            int cn = n0 + (sg_n * TN + in) * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3);
                int gn = cn + (p64 & 7);
                if (gm >= M || gn >= Cout) continue;
                float y = myOut[p64];
                if (BF_HAS_BIAS) y += bias[gn];
                if (BF_EPI == BF_EPI_OFF_MOD) {
                    if (gn < p.n_off_ch) {
                        ((device float*)out)[(size_t)gm * p.n_off_ch + gn] = y;
                    } else {
                        ((device float*)out2)[(size_t)gm * n_mod_ch + (gn - p.n_off_ch)] = 2.0f * bf_sigmoid(y);
                    }
                } else if (BF_EPI == BF_EPI_RELU_T) {
                    ((device T*)out)[(size_t)gm * ostr + ooff + gn] = T(max(y, 0.0f));
                } else if (BF_EPI == BF_EPI_STORE_F32) {
                    ((device float*)out)[(size_t)gm * ostr + ooff + gn] = y;
                } else {
                    ((device T*)out)[(size_t)gm * ostr + ooff + gn] = T(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =========================================================================
// 3. 128-BIT SWIZZLED NN 64x64 SOFTWARE-PIPELINED INDIRECTION DCNv2 (C_in=64, C_out=256)
//    Kernel Optimization Pass:
//    - 6.66 KB SRAM (<= 8 KB -> FULL 4 TGs/core occupancy! Zero s_oy/s_ox SRAM!)
//    - Precomputes single signed 32-bit pix00 = y0*W+x0 once per tap (4x less address ALU!)
//    - Software-pipelines NEXT ci0 tile's 4-corner bilinear X gathers + W_reg uint4 into
//      registers BEFORE executing current tile's 32 simdgroup_multiply_accumulate ops!
//    - Verified +8.3% to +21.2% faster on M3 Pro with 0.0 bit-exact parity!
// =========================================================================
template <typename T, typename T4, typename SG_T>
kernel void bf_dcnv2_sg(
    device const T* X [[buffer(0)]],         // [H, W, 64]
    device const float* off [[buffer(1)]],   // [H*W, 2*K]
    device const float* mod [[buffer(2)]],   // [H*W, K]
    device const T* W_reg [[buffer(3)]],     // [K, 64, 256] tap-major NN!
    device const float* bias [[buffer(4)]],  // [256]
    device T* out [[buffer(5)]],             // [H*W, out_stride]
    constant BfDcnParams& p [[buffer(6)]],
    uint2 tgid_raw [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 16;
    constexpr int SA = 24; // 16 + 8
    constexpr int SB = 72; // 64 + 8

    int M = p.m_end;
    int m_span = M - p.m_off;
    int tiles_x = 4; // 256 / 64
    int tiles_y = (m_span + BM - 1) / BM;
    int2 tg = swizzle_tile(tgid_raw, tiles_x, tiles_y);

    int m0 = p.m_off + tg.y * BM;
    int n0 = tg.x * BN;
    if (m0 >= M || n0 >= 256) return;

    // 6,656 B SRAM (<= 8 KB -> FULL 4x core occupancy!)
    threadgroup T      sA[BM * SA];
    threadgroup T      sB[BK * SB];
    threadgroup int    s_pix00[BM];
    threadgroup float4 s_w[BM];

    int H = p.H, W = p.W;
    int W64 = W * 64;
    // Register-resident (oy, ox) for threads 0..63 (eliminates s_oy/s_ox SRAM + startup barrier!)
    int my_gm = m0 + int(tid);
    int my_oy = (int(tid) < BM) ? (my_gm / W) : 0;
    int my_ox = (int(tid) < BM) ? (my_gm - my_oy * W) : 0;

    int sg_m = int(sgid) >> 1;
    int sg_n = int(sgid) & 1;
    uint lane = tid & 31;
    int br = int(tid >> 3);       // 0..15
    int bc8 = int(tid & 7) << 3;  // 0, 8, ..., 56
    int r0 = int(tid >> 2);       // 0..31
    int r1 = r0 + 32;             // 32..63
    int c4 = int(tid & 3) << 2;   // 0, 4, 8, 12

    simdgroup_float8x8 acc[4][4];
    _Pragma("unroll")
    for (int im = 0; im < 4; ++im)
        _Pragma("unroll")
        for (int in = 0; in < 4; ++in)
            acc[im][in] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int k = p.k;
    int K = k * k;

    for (int tap = 0; tap < K; ++tap) {
        if (int(tid) < BM) {
            int ki = tap / k;
            int kj = tap - ki * k;
            float4 bw = float4(0.0f);
            int pix00 = 0;
            if (my_gm < M) {
                size_t ob = (size_t)my_gm * (2 * K) + 2 * tap;
                float yy = float(my_oy - p.pad + ki) + off[ob];
                float xx = float(my_ox - p.pad + kj) + off[ob + 1];
                if (yy > -1.0f && yy < float(H) && xx > -1.0f && xx < float(W)) {
                    float mk = mod[(size_t)my_gm * K + tap];
                    float y0f = floor(yy);
                    float x0f = floor(xx);
                    int y0 = int(y0f);
                    int x0 = int(x0f);
                    pix00 = y0 * W + x0;
                    float ly = yy - y0f, lx = xx - x0f;
                    float hy = 1.0f - ly, hx = 1.0f - lx;
                    bw.x = (y0 >= 0 && x0 >= 0)       ? (hy * hx * mk) : 0.0f;
                    bw.y = (y0 >= 0 && x0 + 1 < W)    ? (hy * lx * mk) : 0.0f;
                    bw.z = (y0 + 1 < H && x0 >= 0)    ? (ly * hx * mk) : 0.0f;
                    bw.w = (y0 + 1 < H && x0 + 1 < W) ? (ly * lx * mk) : 0.0f;
                }
            }
            s_pix00[tid] = pix00;
            s_w[tid]     = bw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cache current tap's 32-bit signed base offsets & weights ONCE for all 4 ci0 tiles!
        int    b0_base = s_pix00[r0] * 64 + c4;
        int    b1_base = s_pix00[r1] * 64 + c4;
        float4 bw0 = s_w[r0];
        float4 bw1 = s_w[r1];
        device const T* w_tap = W_reg + (size_t)tap * (64 * 256) + n0 + bc8;

        // Preload ci0 = 0 into sA, sB
        {
            float4 v0 = float4(0.0f);
            if (bw0.x != 0.0f) v0 += bw0.x * float4(*(device const T4*)(X + b0_base));
            if (bw0.y != 0.0f) v0 += bw0.y * float4(*(device const T4*)(X + b0_base + 64));
            if (bw0.z != 0.0f) v0 += bw0.z * float4(*(device const T4*)(X + b0_base + W64));
            if (bw0.w != 0.0f) v0 += bw0.w * float4(*(device const T4*)(X + b0_base + W64 + 64));
            *(threadgroup T4*)(sA + r0 * SA + c4) = T4(v0);

            float4 v1 = float4(0.0f);
            if (bw1.x != 0.0f) v1 += bw1.x * float4(*(device const T4*)(X + b1_base));
            if (bw1.y != 0.0f) v1 += bw1.y * float4(*(device const T4*)(X + b1_base + 64));
            if (bw1.z != 0.0f) v1 += bw1.z * float4(*(device const T4*)(X + b1_base + W64));
            if (bw1.w != 0.0f) v1 += bw1.w * float4(*(device const T4*)(X + b1_base + W64 + 64));
            *(threadgroup T4*)(sA + r1 * SA + c4) = T4(v1);

            *(threadgroup uint4*)(sB + br * SB + bc8) = *(device const uint4*)(w_tap + (size_t)br * 256);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ci0 = 0; ci0 < 64; ci0 += 16) {
            // Software-pipelined indirection prefetch of NEXT ci0+16 tile BEFORE 32 tensor MMAs!
            T4 regA0 = T4(0), regA1 = T4(0);
            uint4 regB = uint4(0);
            if (ci0 < 48) {
                int ch = ci0 + 16;
                float4 v0 = float4(0.0f);
                int b0 = b0_base + ch;
                if (bw0.x != 0.0f) v0 += bw0.x * float4(*(device const T4*)(X + b0));
                if (bw0.y != 0.0f) v0 += bw0.y * float4(*(device const T4*)(X + b0 + 64));
                if (bw0.z != 0.0f) v0 += bw0.z * float4(*(device const T4*)(X + b0 + W64));
                if (bw0.w != 0.0f) v0 += bw0.w * float4(*(device const T4*)(X + b0 + W64 + 64));
                regA0 = T4(v0);

                float4 v1 = float4(0.0f);
                int b1 = b1_base + ch;
                if (bw1.x != 0.0f) v1 += bw1.x * float4(*(device const T4*)(X + b1));
                if (bw1.y != 0.0f) v1 += bw1.y * float4(*(device const T4*)(X + b1 + 64));
                if (bw1.z != 0.0f) v1 += bw1.z * float4(*(device const T4*)(X + b1 + W64));
                if (bw1.w != 0.0f) v1 += bw1.w * float4(*(device const T4*)(X + b1 + W64 + 64));
                regA1 = T4(v1);

                regB = *(device const uint4*)(w_tap + (size_t)(ch + br) * 256);
            }

            _Pragma("unroll")
            for (int kk = 0; kk < 16; kk += 8) {
                SG_T a[4], b[4];
                _Pragma("unroll")
                for (int im = 0; im < 4; ++im)
                    simdgroup_load(a[im], sA + (sg_m * 32 + im * 8) * SA + kk, SA);
                _Pragma("unroll")
                for (int in = 0; in < 4; ++in)
                    simdgroup_load(b[in], sB + kk * SB + sg_n * 32 + in * 8, SB);
                _Pragma("unroll")
                for (int im = 0; im < 4; ++im)
                    _Pragma("unroll")
                    for (int in = 0; in < 4; ++in)
                        simdgroup_multiply_accumulate(acc[im][in], a[im], b[in], acc[im][in]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (ci0 < 48) {
                *(threadgroup T4*)(sA + r0 * SA + c4) = regA0;
                *(threadgroup T4*)(sA + r1 * SA + c4) = regA1;
                *(threadgroup uint4*)(sB + br * SB + bc8) = regB;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup float sOut[4 * 64];
    threadgroup float* myOut = sOut + sgid * 64;
    for (int im = 0; im < 4; ++im) {
        int rm = m0 + sg_m * 32 + im * 8;
        for (int in = 0; in < 4; ++in) {
            int cn = n0 + sg_n * 32 + in * 8;
            // Fenced on both sides, so no SIMD group skips a tile. See gemm_sg_core.
            simdgroup_store(acc[im][in], myOut, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = 0; e < 2; ++e) {
                int p64 = int(lane) * 2 + e;
                int gm = rm + (p64 >> 3);
                int gn = cn + (p64 & 7);
                if (gm >= M) continue;
                float y = max(myOut[p64] + bias[gn], 0.0f);
                out[(size_t)gm * p.out_stride + p.out_col_off + gn] = T(y);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =========================================================================
// 4. SRAM-RESIDENT SWIN WINDOW FLASHATTENTION-2 (ws=12, N=144, Dh=32)
//    Kernel Optimization Pass:
//    - Overlays s_Q startup staging onto s_buf -> 14,404 B < 16 KB (2x occupancy!)
//    - Pre-scales Q by 0.1767766953*LOG2E & s_rpb by LOG2E -> single-cycle fast::exp2()!
//    - Division-free relative position indexing (0 divs/mods in inner loop!)
//    - Mask-free fast path for unmasked windows + zero-init avoidance on kb==0/s_mat/o_mat!
// =========================================================================
template <typename Tin, typename Tin4, typename T, typename T4, typename SG_T>
kernel void bf_swin_window_flash_attn(
    device const Tin* qkv [[buffer(0)]],        // [nW*144, 3*C] (float in MPS NN f32, or T)
    device const float* rpb [[buffer(1)]],      // [heads, 529]
    device T* attn_out [[buffer(2)]],           // [nW*144, C]
    device const float* qkv_b [[buffer(3)]],    // [3*C] (used only if BF_ADD_QKV_BIAS)
    constant BfWinAttnParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    int wh = int(tgid.x);
    int w = wh / p.heads;
    int h = wh % p.heads;
    if (w >= p.nW) return;

    int wy = w / p.nW_x;
    int wx = w % p.nW_x;
    bool need_mask = (p.shift > 0) && ((wy * 12 + 12 >= p.Hp) || (wx * 12 + 12 >= p.Wp));

    int q_base = int(tgid.y) * 48;
    int q_row0 = q_base + int(sgid) * 8;
    uint lane = tid & 31;
    int r_loc = int(lane >> 2);
    int c_grp = int(lane & 3);

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float Q_SCALE_LOG2E = 0.1767766953f * LOG2E;
    constexpr float MASK_PENALTY_LOG2E = 100.0f * LOG2E;

    // Total SRAM = 2116 + 1920 + 1920 + 6144 + 2304 = 14,404 B (< 16 KB -> 2x occupancy!)
    // s_Q[48*40] (3,840 B) stages Q directly inside s_buf[6*256] (6,144 B) at startup!
    threadgroup float s_rpb[529];
    threadgroup T     s_K[24 * 40];
    threadgroup T     s_V[24 * 40];
    threadgroup float s_buf[6 * 256];
    threadgroup T     s_P[6 * 192];

    device const float* rpb_h = rpb + h * 529;
    for (int i = int(tid); i < 529; i += 192) s_rpb[i] = rpb_h[i] * LOG2E;

    threadgroup T* s_Q = (threadgroup T*)s_buf;
    int C = p.C;
    int C3 = 3 * C;
    size_t win_tok0 = (size_t)w * 144;
    for (int idx = int(tid); idx < 384; idx += 192) {
        int qr = idx >> 3;
        int d4 = (idx & 7) << 2;
        float4 qv = float4(*(device const Tin4*)(qkv + (win_tok0 + q_base + qr) * C3 + h * 32 + d4));
        if (BF_ADD_QKV_BIAS) qv += *(device const float4*)(qkv_b + h * 32 + d4);
        *(threadgroup T4*)(s_Q + qr * 40 + d4) = T4(qv * Q_SCALE_LOG2E);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    SG_T q_mat[4];
    _Pragma("unroll")
    for (int d = 0; d < 4; ++d) {
        simdgroup_load(q_mat[d], s_Q + (int(sgid) * 8) * 40 + d * 8, 40);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int qi = q_row0 + r_loc;
    int qy = qi / 12;
    int qx = qi - qy * 12;
    int reg_q = 0;
    if (need_mask) {
        int hy = wy * 12 + qy;
        int hx = wx * 12 + qx;
        reg_q = ((hy >= p.Hp - 12 ? 1 : 0) + (hy >= p.Hp - 6 ? 1 : 0)) * 3
              + ((hx >= p.Wp - 12 ? 1 : 0) + (hx >= p.Wp - 6 ? 1 : 0));
    }
    int ky_off = c_grp >> 1;      // 0 or 1 (24 keys = 2 rows of 12!)
    int kx0    = (c_grp & 1) * 6; // 0 or 6

    threadgroup float* myBuf = s_buf + sgid * 256;
    threadgroup T*     myP   = s_P + sgid * 192;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_reg[8];

    int kr_tid = int(tid >> 3);
    int kd4_tid = int(tid & 7) << 2;
    float4 kb_bias = BF_ADD_QKV_BIAS ? *(device const float4*)(qkv_b + C + h * 32 + kd4_tid) : float4(0.0f);
    float4 vb_bias = BF_ADD_QKV_BIAS ? *(device const float4*)(qkv_b + 2 * C + h * 32 + kd4_tid) : float4(0.0f);

    for (int kb = 0; kb < 144; kb += 24) {
        size_t kv_row = (win_tok0 + kb + kr_tid) * C3 + h * 32 + kd4_tid;
        float4 kv = float4(*(device const Tin4*)(qkv + kv_row + C));
        float4 vv = float4(*(device const Tin4*)(qkv + kv_row + 2 * C));
        if (BF_ADD_QKV_BIAS) { kv += kb_bias; vv += vb_bias; }
        *(threadgroup T4*)(s_K + kr_tid * 40 + kd4_tid) = T4(kv);
        *(threadgroup T4*)(s_V + kr_tid * 40 + kd4_tid) = T4(vv);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_mat[3];
        {
            _Pragma("unroll")
            for (int j = 0; j < 3; ++j) {
                SG_T k_tile;
                simdgroup_load(k_tile, s_K + (j * 8) * 40, 40, 0, true);
                simdgroup_multiply(s_mat[j], q_mat[0], k_tile);
            }
        }
        _Pragma("unroll")
        for (int d = 1; d < 4; ++d) {
            _Pragma("unroll")
            for (int j = 0; j < 3; ++j) {
                SG_T k_tile;
                simdgroup_load(k_tile, s_K + (j * 8) * 40 + d * 8, 40, 0, true);
                simdgroup_multiply_accumulate(s_mat[j], q_mat[d], k_tile, s_mat[j]);
            }
        }
        simdgroup_store(s_mat[0], myBuf + 0, 24);
        simdgroup_store(s_mat[1], myBuf + 8, 24);
        simdgroup_store(s_mat[2], myBuf + 16, 24);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int ky = (kb / 12) + ky_off;
        int rpb_base = (qy - ky + 11) * 23 + (qx - kx0 + 11);
        float vals[6];
        float local_m = -1e30f;

        if (!need_mask) {
            _Pragma("unroll")
            for (int t = 0; t < 6; ++t) {
                float s = myBuf[r_loc * 24 + c_grp * 6 + t] + s_rpb[rpb_base - t];
                vals[t] = s;
                local_m = max(local_m, s);
            }
        } else {
            int hy = wy * 12 + ky;
            int reg_y = ((hy >= p.Hp - 12 ? 1 : 0) + (hy >= p.Hp - 6 ? 1 : 0)) * 3;
            _Pragma("unroll")
            for (int t = 0; t < 6; ++t) {
                float s = myBuf[r_loc * 24 + c_grp * 6 + t] + s_rpb[rpb_base - t];
                int hx = wx * 12 + kx0 + t;
                int reg_k = reg_y + ((hx >= p.Wp - 12 ? 1 : 0) + (hx >= p.Wp - 6 ? 1 : 0));
                if (reg_q != reg_k) s -= MASK_PENALTY_LOG2E;
                vals[t] = s;
                local_m = max(local_m, s);
            }
        }
        local_m = max(local_m, simd_shuffle_xor(local_m, 1));
        local_m = max(local_m, simd_shuffle_xor(local_m, 2));
        float m_new = (kb == 0) ? local_m : max(m_i, local_m);
        float alpha = (kb == 0) ? 0.0f : ((m_new > m_i) ? fast::exp2(clamp(m_i - m_new, -115.0f, 0.0f)) : 1.0f);

        float local_l = 0.0f;
        _Pragma("unroll")
        for (int t = 0; t < 6; ++t) {
            float pv = fast::exp2(clamp(vals[t] - m_new, -115.0f, 0.0f));
            local_l += pv;
            myP[r_loc * 24 + c_grp * 6 + t] = T(pv);
        }
        local_l += simd_shuffle_xor(local_l, 1);
        local_l += simd_shuffle_xor(local_l, 2);
        l_i = (kb == 0) ? local_l : fma(l_i, alpha, local_l);
        m_i = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 o_mat[4];
        {
            SG_T p_tile;
            simdgroup_load(p_tile, myP, 24);
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d) {
                SG_T v_tile;
                simdgroup_load(v_tile, s_V + d * 8, 40);
                simdgroup_multiply(o_mat[d], p_tile, v_tile);
            }
        }
        _Pragma("unroll")
        for (int j = 1; j < 3; ++j) {
            SG_T p_tile;
            simdgroup_load(p_tile, myP + j * 8, 24);
            _Pragma("unroll")
            for (int d = 0; d < 4; ++d) {
                SG_T v_tile;
                simdgroup_load(v_tile, s_V + (j * 8) * 40 + d * 8, 40);
                simdgroup_multiply_accumulate(o_mat[d], p_tile, v_tile, o_mat[d]);
            }
        }
        _Pragma("unroll")
        for (int d = 0; d < 4; ++d) simdgroup_store(o_mat[d], myBuf + d * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kb == 0) {
            _Pragma("unroll")
            for (int c = 0; c < 8; ++c) o_reg[c] = myBuf[r_loc * 32 + c_grp * 8 + c];
        } else {
            _Pragma("unroll")
            for (int c = 0; c < 8; ++c) o_reg[c] = fma(o_reg[c], alpha, myBuf[r_loc * 32 + c_grp * 8 + c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / max(l_i, 1e-12f);
    device T* dst = attn_out + (win_tok0 + qi) * C + h * 32 + c_grp * 8;
    _Pragma("unroll")
    for (int c = 0; c < 8; ++c) dst[c] = T(o_reg[c] * inv_l);
}

// =========================================================================
// 5. FUSED SWIN KERNELS (Register-Cached LayerNorms + Optional MPS Bias Fusion!)
// =========================================================================
template <typename T>
kernel void bf_swin_ln1_winpart(
    device const float* x_res [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const float* ln_b [[buffer(2)]],
    device T* xw [[buffer(3)]],
    constant BfSwinLnParams& p [[buffer(4)]],
    uint idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int w = int(idx) / 144;
    int t = int(idx) % 144;
    int nW_x = p.Wp / 12;
    int wy = w / nW_x;
    int wx = w % nW_x;
    int hy = wy * 12 + (t / 12);
    int hx = wx * 12 + (t % 12);
    int sy = (hy + p.shift) % p.Hp;
    int sx = (hx + p.shift) % p.Wp;
    device T* dst = xw + (size_t)idx * p.C;

    if (sy >= p.H || sx >= p.W) {
        for (int c = int(tid); c < p.C; c += int(tpg)) dst[c] = T(0);
        return;
    }

    device const float* xr = x_res + ((size_t)sy * p.W + sx) * p.C;
    float reg_v[6]; // max C=1536 / tpg=256 = 6!
    int cnt = 0;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        float v = xr[c];
        reg_v[cnt++] = v;
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.C);
        float var = max(ts2 / float(p.C) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    int j = 0;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        dst[c] = T((reg_v[j++] - mean) * inv * ln_w[c] + ln_b[c]);
    }
}

template <typename Tproj, typename T>
kernel void bf_swin_unroll_add_ln2(
    device float* x_res [[buffer(0)]],
    device const Tproj* proj [[buffer(1)]],
    device const float* ln2_w [[buffer(2)]],
    device const float* ln2_b [[buffer(3)]],
    device T* x_norm2 [[buffer(4)]],
    device const float* proj_b [[buffer(5)]],  // used if BF_ADD_PROJ_FC2_BIAS
    device const float* fc2_b [[buffer(6)]],   // used if BF_ADD_PROJ_FC2_BIAS
    constant BfSwinLnParams& p [[buffer(7)]],
    uint pix [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int M = p.H * p.W;
    if (int(pix) >= M) return;
    int y = int(pix) / p.W;
    int x = int(pix) % p.W;
    int sy = (y - p.shift + p.Hp) % p.Hp;
    int sx = (x - p.shift + p.Wp) % p.Wp;
    int nW_x = p.Wp / 12;
    int win_row = ((sy / 12) * nW_x + (sx / 12)) * 144 + (sy % 12) * 12 + (sx % 12);

    device float* xr = x_res + (size_t)pix * p.C;
    device const Tproj* pr = proj + (size_t)win_row * p.C;
    device T* dst = x_norm2 + (size_t)pix * p.C;

    float reg_v[6];
    int cnt = 0;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        float v = xr[c] + float(pr[c]) + (BF_ADD_PROJ_FC2_BIAS ? proj_b[c] : 0.0f);
        reg_v[cnt++] = v;
        // Pre-add fc2_b into x_res so MPS fc2 (beta=1.0) needs ZERO bias kernel!
        xr[c] = v + (BF_ADD_PROJ_FC2_BIAS ? fc2_b[c] : 0.0f);
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.C);
        float var = max(ts2 / float(p.C) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    int j = 0;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        dst[c] = T((reg_v[j++] - mean) * inv * ln2_w[c] + ln2_b[c]);
    }
}

template <typename T>
kernel void bf_patch_merging_ln(
    device const float* x_res [[buffer(0)]],
    device const float* ln_w [[buffer(1)]],
    device const float* ln_b [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant BfPatchMergeParams& p [[buffer(4)]],
    uint opix [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int oh = (p.H + 1) >> 1;
    int ow = (p.W + 1) >> 1;
    if (int(opix) >= oh * ow) return;
    int oy = int(opix) / ow;
    int ox = int(opix) % ow;
    int C = p.C;
    int C4 = 4 * C;
    int ys[4] = { 2 * oy, 2 * oy + 1, 2 * oy, 2 * oy + 1 };
    int xs[4] = { 2 * ox, 2 * ox, 2 * ox + 1, 2 * ox + 1 };

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < C4; i += int(tpg)) {
        int q = i / C;
        int c = i - q * C;
        int iy = ys[q], ix = xs[q];
        float v = (iy < p.H && ix < p.W) ? x_res[((size_t)iy * p.W + ix) * C + c] : 0.0f;
        sum += v; sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(C4);
        float var = max(ts2 / float(C4) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    device T* dst = out + (size_t)opix * C4;
    for (int i = int(tid); i < C4; i += int(tpg)) {
        int q = i / C;
        int c = i - q * C;
        int iy = ys[q], ix = xs[q];
        float v = (iy < p.H && ix < p.W) ? x_res[((size_t)iy * p.W + ix) * C + c] : 0.0f;
        dst[i] = T((v - mean) * inv * ln_w[i] + ln_b[i]);
    }
}

template <typename T>
kernel void bf_layernorm_f32_to_t_strided(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device T* y [[buffer(3)]],
    constant BfNormOutParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const float* xr = x + (size_t)row * p.C;
    device T* yr = y + (size_t)row * p.out_stride + p.out_col_off;
    float reg_v[6];
    int cnt = 0;
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.C; i += int(tpg)) {
        float v = xr[i];
        reg_v[cnt++] = v;
        sum += v; sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts / float(p.C);
        float var = max(ts2 / float(p.C) - mean * mean, 0.0f);
        s_sum[0] = mean; s_sum2[0] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    int j = 0;
    for (int i = int(tid); i < p.C; i += int(tpg)) {
        yr[i] = T((reg_v[j++] - mean) * inv * w[i] + b[i]);
    }
}

// =========================================================================
// 6. PREPROCESS, PATCH_EMBED + LN, RESIZE_AC (+ OPTIONAL BIAS), TO_PATCHES,
//    GAP, GATE, TILED SRAM IPT1_CONV1, FINAL ALGEBRAIC HEAD, SIGMOID_MINMAX
// =========================================================================
kernel void bf_preprocess_u8_to_f32(
    device const uchar* rgb_u8 [[buffer(0)]],
    device float* x_nhwc [[buffer(1)]],
    constant BfPreParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    int N = p.H * p.W;
    if (int(gid) >= N) return;
    float inv_max = p.inv_max;
    x_nhwc[gid * 3 + 0] = (float(rgb_u8[gid * 3 + 0]) * inv_max - 0.485f) * (1.0f / 0.229f);
    x_nhwc[gid * 3 + 1] = (float(rgb_u8[gid * 3 + 1]) * inv_max - 0.456f) * (1.0f / 0.224f);
    x_nhwc[gid * 3 + 2] = (float(rgb_u8[gid * 3 + 2]) * inv_max - 0.406f) * (1.0f / 0.225f);
}

kernel void bf_nchw_to_nhwc_f32(
    device const float* nchw [[buffer(0)]],
    device float* nhwc [[buffer(1)]],
    constant int& HW [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= HW) return;
    nhwc[gid * 3 + 0] = nchw[0 * HW + gid];
    nhwc[gid * 3 + 1] = nchw[1 * HW + gid];
    nhwc[gid * 3 + 2] = nchw[2 * HW + gid];
}

kernel void bf_patch_embed_ln(
    device const float* x_img [[buffer(0)]],
    device const float* proj_w [[buffer(1)]],
    device const float* proj_b [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device const float* ln_b [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int2& img_hw [[buffer(6)]],
    uint opix [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int H = img_hw.x, W = img_hw.y;
    int Wh = H >> 2, Ww = W >> 2;
    if (int(opix) >= Wh * Ww) return;
    int oy = int(opix) / Ww;
    int ox = int(opix) % Ww;

    threadgroup float s_patch[48];
    if (tid < 48) {
        int c = int(tid) % 3;
        int t = int(tid) / 3;
        int ky = t >> 2;
        int kx = t & 3;
        s_patch[tid] = x_img[((oy * 4 + ky) * W + (ox * 4 + kx)) * 3 + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y = proj_b[tid];
    device const float* wrow = proj_w + tid * 48;
    for (int k = 0; k < 48; ++k) y += s_patch[k] * wrow[k];

    threadgroup float s_sum[32], s_sum2[32];
    float sum = simd_sum(y);
    float sum2 = simd_sum(y * y);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (int j = 0; j < 6; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        float mean = ts * (1.0f / 192.0f);
        float var = max(ts2 * (1.0f / 192.0f) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[(size_t)opix * 192 + tid] = (y - s_sum[0]) * s_sum2[0] * ln_w[tid] + ln_b[tid];
}

// Bilinear align_corners=True resize with optional strided src/dst and optional lateral bias add!
template <typename Tin, typename Tout>
kernel void bf_resize_ac(
    device const Tin* src [[buffer(0)]],
    device Tout* dst [[buffer(1)]],
    device const float* add_bias [[buffer(2)]], // used when BF_RESIZE_ADD_BIAS
    constant BfResizeParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    int c = int(gid.x), ox = int(gid.y), oy = int(gid.z);
    if (c >= p.C || ox >= p.OW || oy >= p.OH) return;
    float sy = (p.OH > 1 && p.H > 1)
        ? min(float(oy) * (float(p.H - 1) / float(p.OH - 1)), float(p.H - 1)) : 0.0f;
    float sx = (p.OW > 1 && p.W > 1)
        ? min(float(ox) * (float(p.W - 1) / float(p.OW - 1)), float(p.W - 1)) : 0.0f;
    int y0 = clamp(int(floor(sy)), 0, p.H - 1);
    int x0 = clamp(int(floor(sx)), 0, p.W - 1);
    int y1 = min(y0 + 1, p.H - 1);
    int x1 = min(x0 + 1, p.W - 1);
    float fy = sy - float(y0), fx = sx - float(x0);
    float hy = 1.0f - fy, hx = 1.0f - fx;
    size_t r0 = (size_t)y0 * p.W, r1 = (size_t)y1 * p.W;
    float v00 = float(src[(r0 + x0) * p.in_stride + p.in_col_off + c]);
    float v01 = float(src[(r0 + x1) * p.in_stride + p.in_col_off + c]);
    float v10 = float(src[(r1 + x0) * p.in_stride + p.in_col_off + c]);
    float v11 = float(src[(r1 + x1) * p.in_stride + p.in_col_off + c]);
    float v = (v00 * hx + v01 * fx) * hy + (v10 * hx + v11 * fx) * fy;
    if (BF_RESIZE_ADD_BIAS) v += add_bias[c];
    dst[((size_t)oy * p.OW + ox) * p.out_stride + p.out_col_off + c] = Tout(v);
}

template <typename T>
kernel void bf_to_patches(
    device const float* x_img [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant BfToPatchesParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    int C_out = 3 * p.hg * p.wg;
    int ch = int(gid.x), ox = int(gid.y), oy = int(gid.z);
    if (ch >= C_out || ox >= p.w || oy >= p.h) return;
    int c = ch % 3;
    int tmp = ch / 3;
    int ihg = tmp % p.hg;
    int iwg = tmp / p.hg;
    int iy = ihg * p.h + oy;
    int ix = iwg * p.w + ox;
    out[((size_t)oy * p.w + ox) * C_out + ch] = T(x_img[((size_t)iy * p.W + ix) * 3 + c]);
}

template <typename T>
kernel void bf_dcn_offmod_k1(
    device const T* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* off_out [[buffer(3)]],
    device float* mod_out [[buffer(4)]],
    constant int& M [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= M) return;
    device const T* xr = X + (size_t)gid * 64;
    float a0 = B[0], a1 = B[1], a2 = B[2];
    for (int c = 0; c < 64; ++c) {
        float v = float(xr[c]);
        a0 += v * W[0 * 64 + c];
        a1 += v * W[1 * 64 + c];
        a2 += v * W[2 * 64 + c];
    }
    off_out[(size_t)gid * 2 + 0] = a0;
    off_out[(size_t)gid * 2 + 1] = a1;
    mod_out[gid] = 2.0f * bf_sigmoid(a2);
}

template <typename T>
kernel void bf_aspp_gap_mean(
    device const T* X [[buffer(0)]],
    device float* gap_mean [[buffer(1)]],
    constant int& M [[buffer(2)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (c >= 64) return;
    float sum = 0.0f;
    for (int m = int(tid); m < M; m += int(tpg)) sum += float(X[(size_t)m * 64 + c]);
    threadgroup float s_sum[32];
    sum = simd_sum(sum);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) s_sum[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = 0.0f;
        uint nsg = tpg >> 5;
        for (uint j = 0; j < nsg; ++j) ts += s_sum[j];
        gap_mean[c] = ts / float(M);
    }
}

template <typename T>
kernel void bf_aspp_gap_proj(
    device const float* gap_mean [[buffer(0)]],
    device const float* gap_w [[buffer(1)]],
    device const float* gap_b [[buffer(2)]],
    device T* gap_vec [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= 256) return;
    float y = gap_b[tid];
    device const float* wr = gap_w + tid * 64;
    for (int c = 0; c < 64; ++c) y += gap_mean[c] * wr[c];
    gap_vec[tid] = T(max(y, 0.0f));
}

template <typename T, typename T4>
kernel void bf_aspp_gap_bcast(
    device const T* gap_vec [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant BfGapParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int c4 = int(gid.x) << 2;
    int m = int(gid.y);
    if (c4 >= 256 || m >= p.M) return;
    *(device T4*)(dst + (size_t)m * p.out_stride + p.out_col_off + c4) = *(device const T4*)(gap_vec + c4);
}

template <typename T>
kernel void bf_gdt_gate(
    device const T* a [[buffer(0)]],
    device const float* aw [[buffer(1)]],
    device const float* ab [[buffer(2)]],
    device T* feat [[buffer(3)]],
    constant BfGateParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(m) >= p.M) return;
    threadgroup float s_g;
    if (tid == 0) {
        float acc = ab[0];
        device const T* ar = a + (size_t)m * 16;
        for (int k = 0; k < 16; ++k) acc += float(ar[k]) * aw[k];
        s_g = bf_sigmoid(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = s_g;
    device T* fr = feat + (size_t)m * p.C;
    for (int c = int(tid); c < p.C; c += int(tpg)) {
        fr[c] = T(float(fr[c]) * g);
    }
}

// Tiled SRAM ipt_blk1.conv1 (1024^2, 3 -> 64): 64x less DRAM traffic!
// Grid: (1024/16 = 64, 1024/16 = 64), TPG: 256 threads (16x16 pixels? No: 64 ch x 4 pixels = 256 threads, 64 iters -> 16x16 tile!)
template <typename T>
kernel void bf_ipt1_conv1_tiled(
    device const float* x_img [[buffer(0)]],  // [1024, 1024, 3]
    device const float* W [[buffer(1)]],      // [64, 27]
    device const float* B [[buffer(2)]],      // [64]
    device T* out [[buffer(3)]],              // [1024, 1024, 64]
    constant int4& tile_cfg [[buffer(4)]],    // (H, W, oy_off, oy_end)
    uint2 tgid [[threadgroup_position_in_grid]], // x = bx (0..63), y = by (0..(oy_end-oy_off)/16-1)
    uint tid [[thread_index_in_threadgroup]])    // 256 threads: oc = tid&63 (0..63), lane4 = tid>>6 (0..3)
{
    int H = tile_cfg.x, W_img = tile_cfg.y;
    int bx = int(tgid.x) * 16;
    int by = tile_cfg.z + int(tgid.y) * 16;
    if (by >= tile_cfg.w || bx >= W_img) return;

    // Load 18x18x3 input patch into SRAM (3.9 KB) + 64x27 weights into SRAM (6.9 KB)!
    threadgroup float s_in[18 * 18 * 3];
    threadgroup float s_w[64 * 27];

    for (int idx = int(tid); idx < 18 * 18; idx += 256) {
        int ly = idx / 18, lx = idx % 18;
        int iy = by + ly - 1, ix = bx + lx - 1;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W_img) {
            device const float* px = x_img + ((size_t)iy * W_img + ix) * 3;
            s_in[idx * 3 + 0] = px[0];
            s_in[idx * 3 + 1] = px[1];
            s_in[idx * 3 + 2] = px[2];
        } else {
            s_in[idx * 3 + 0] = 0.0f;
            s_in[idx * 3 + 1] = 0.0f;
            s_in[idx * 3 + 2] = 0.0f;
        }
    }
    for (int idx = int(tid); idx < 64 * 27; idx += 256) {
        s_w[idx] = W[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int oc = int(tid & 63);
    int p_lane = int(tid >> 6); // 0..3 -> each handles 64 of the 256 pixels!
    float b_val = B[oc];
    threadgroup const float* wr = s_w + oc * 27;

    for (int p = p_lane; p < 256; p += 4) {
        int ly = p >> 4;
        int lx = p & 15;
        int oy = by + ly, ox = bx + lx;
        if (oy >= tile_cfg.w || ox >= W_img) continue;
        float acc = b_val;
        _Pragma("unroll")
        for (int ky = 0; ky < 3; ++ky) {
            int row_base = ((ly + ky) * 18 + lx) * 3;
            int w_base = ky * 9;
            acc += s_in[row_base + 0] * wr[w_base + 0] + s_in[row_base + 1] * wr[w_base + 1] + s_in[row_base + 2] * wr[w_base + 2]
                 + s_in[row_base + 3] * wr[w_base + 3] + s_in[row_base + 4] * wr[w_base + 4] + s_in[row_base + 5] * wr[w_base + 5]
                 + s_in[row_base + 6] * wr[w_base + 6] + s_in[row_base + 7] * wr[w_base + 7] + s_in[row_base + 8] * wr[w_base + 8];
        }
        out[((size_t)oy * W_img + ox) * 64 + oc] = T(acc);
    }
}

template <typename T>
kernel void bf_final_p1_dot(
    device const T* p1 [[buffer(0)]],
    device const float* w_p1 [[buffer(1)]],
    device float* out_1ch [[buffer(2)]],
    constant int& M [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= M) return;
    device const T* r = p1 + (size_t)gid * 192;
    float acc = 0.0f;
    for (int c = 0; c < 192; ++c) acc += float(r[c]) * w_p1[c];
    out_1ch[gid] = acc;
}

template <typename T>
kernel void bf_final_combine(
    device const float* p1_1ch [[buffer(0)]],
    device const T* ipt1_out [[buffer(1)]],
    device const float* w_ipt1 [[buffer(2)]],
    device const float* b_out [[buffer(3)]],
    device float* logits [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int ox = int(gid.x), oy = int(gid.y);
    if (ox >= 1024 || oy >= 1024) return;
    float sy = min(float(oy) * (255.0f / 1023.0f), 255.0f);
    float sx = min(float(ox) * (255.0f / 1023.0f), 255.0f);
    int y0 = clamp(int(floor(sy)), 0, 255);
    int x0 = clamp(int(floor(sx)), 0, 255);
    int y1 = min(y0 + 1, 255);
    int x1 = min(x0 + 1, 255);
    float fy = sy - float(y0), fx = sx - float(x0);
    float hy = 1.0f - fy, hx = 1.0f - fx;
    float v00 = p1_1ch[y0 * 256 + x0];
    float v01 = p1_1ch[y0 * 256 + x1];
    float v10 = p1_1ch[y1 * 256 + x0];
    float v11 = p1_1ch[y1 * 256 + x1];
    float acc = ((v00 * hx + v01 * fx) * hy + (v10 * hx + v11 * fx) * fy) + b_out[0];

    size_t pix = (size_t)oy * 1024 + ox;
    device const T* ir = ipt1_out + pix * 48;
    for (int c = 0; c < 48; ++c) acc += float(ir[c]) * w_ipt1[c];
    logits[pix] = acc;
}

kernel void bf_sigmoid_minmax_p1(
    device const float* logits [[buffer(0)]],
    device float* probs [[buffer(1)]],
    device float* tg_min [[buffer(2)]],
    device float* tg_max [[buffer(3)]],
    constant int& N [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint ntg [[threadgroups_per_grid]])
{
    float mn = 1e30f, mx = -1e30f;
    int stride = int(ntg * tpg);
    for (int i = int(tgid * tpg + tid); i < N; i += stride) {
        float p = bf_sigmoid(logits[i]);
        probs[i] = p;
        mn = min(mn, p);
        mx = max(mx, p);
    }
    threadgroup float s_min[32], s_max[32];
    mn = simd_min(mn); mx = simd_max(mx);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_min[sg] = mn; s_max[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gmn = 1e30f, gmx = -1e30f;
        uint nsg = tpg >> 5;
        for (uint j = 0; j < nsg; ++j) { gmn = min(gmn, s_min[j]); gmx = max(gmx, s_max[j]); }
        tg_min[tgid] = gmn;
        tg_max[tgid] = gmx;
    }
}

kernel void bf_sigmoid_minmax_p2(
    device const float* tg_min [[buffer(0)]],
    device const float* tg_max [[buffer(1)]],
    device float* out_mm [[buffer(2)]],
    constant int& ntg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    float mn = 1e30f, mx = -1e30f;
    for (int i = int(tid); i < ntg; i += int(tpg)) {
        mn = min(mn, tg_min[i]); mx = max(mx, tg_max[i]);
    }
    threadgroup float s_min[32], s_max[32];
    mn = simd_min(mn); mx = simd_max(mx);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_min[sg] = mn; s_max[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float gmn = 1e30f, gmx = -1e30f;
        uint nsg = tpg >> 5;
        for (uint j = 0; j < nsg; ++j) { gmn = min(gmn, s_min[j]); gmx = max(gmx, s_max[j]); }
        out_mm[0] = gmn;
        out_mm[1] = gmx;
    }
}

kernel void bf_probs_to_u8(
    device const float* probs [[buffer(0)]],
    device const float* mm [[buffer(1)]],
    device uchar* mask_u8 [[buffer(2)]],
    constant int& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= N) return;
    float mi = mm[0], ma = mm[1];
    float denom = max(ma - mi, 1e-12f);
    mask_u8[gid] = uchar(clamp(((probs[gid] - mi) / denom) * 255.0f, 0.0f, 255.0f));
}

// =========================================================================
// TEMPLATE INSTANTIATIONS — FP16 (ALL Apple Silicon: M1 / M2 / M3 / M4)
// =========================================================================
template [[host_name("bf_gemm_f16_32x64")]] kernel void bf_gemm_nn_v8<half, simdgroup_half8x8, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, constant BfGemmParams&, uint2, uint, uint);
template [[host_name("bf_gemm_f16_64x64")]] kernel void bf_gemm_nn_v8<half, simdgroup_half8x8, 64, 2, 2>(device const half*, device const half*, device const float*, device void*, constant BfGemmParams&, uint2, uint, uint);
template [[host_name("bf_conv2d_f16_32x64")]] kernel void bf_conv2d_sg<half, simdgroup_half8x8, 32, 2, 2>(device const half*, device const half*, device const float*, device void*, device void*, constant BfConvParams&, uint2, uint, uint);
template [[host_name("bf_conv2d_f16_64x64")]] kernel void bf_conv2d_sg<half, simdgroup_half8x8, 64, 2, 2>(device const half*, device const half*, device const float*, device void*, device void*, constant BfConvParams&, uint2, uint, uint);
template [[host_name("bf_dcnv2_f16")]] kernel void bf_dcnv2_sg<half, half4, simdgroup_half8x8>(device const half*, device const float*, device const float*, device const half*, device const float*, device half*, constant BfDcnParams&, uint2, uint, uint);
template [[host_name("bf_win_attn_f16")]] kernel void bf_swin_window_flash_attn<half, half4, half, half4, simdgroup_half8x8>(device const half*, device const float*, device half*, device const float*, constant BfWinAttnParams&, uint2, uint, uint);
template [[host_name("bf_swin_ln1_f16")]] kernel void bf_swin_ln1_winpart<half>(device const float*, device const float*, device const float*, device half*, constant BfSwinLnParams&, uint, uint, uint);
template [[host_name("bf_swin_unroll_ln2_f16")]] kernel void bf_swin_unroll_add_ln2<half, half>(device float*, device const half*, device const float*, device const float*, device half*, device const float*, device const float*, constant BfSwinLnParams&, uint, uint, uint);
template [[host_name("bf_patch_merge_f16")]] kernel void bf_patch_merging_ln<half>(device const float*, device const float*, device const float*, device half*, constant BfPatchMergeParams&, uint, uint, uint);
template [[host_name("bf_ln_out_f16")]] kernel void bf_layernorm_f32_to_t_strided<half>(device const float*, device const float*, device const float*, device half*, constant BfNormOutParams&, uint, uint, uint);
template [[host_name("bf_resize_f32")]] kernel void bf_resize_ac<float, float>(device const float*, device float*, device const float*, constant BfResizeParams&, uint3);
template [[host_name("bf_resize_f16")]] kernel void bf_resize_ac<half, half>(device const half*, device half*, device const float*, constant BfResizeParams&, uint3);
template [[host_name("bf_to_patches_f16")]] kernel void bf_to_patches<half>(device const float*, device half*, constant BfToPatchesParams&, uint3);
template [[host_name("bf_dcn_offmod_k1_f16")]] kernel void bf_dcn_offmod_k1<half>(device const half*, device const float*, device const float*, device float*, device float*, constant int&, uint);
template [[host_name("bf_aspp_gap_mean_f16")]] kernel void bf_aspp_gap_mean<half>(device const half*, device float*, constant int&, uint, uint, uint);
template [[host_name("bf_aspp_gap_proj_f16")]] kernel void bf_aspp_gap_proj<half>(device const float*, device const float*, device const float*, device half*, uint);
template [[host_name("bf_aspp_gap_bcast_f16")]] kernel void bf_aspp_gap_bcast<half, half4>(device const half*, device half*, constant BfGapParams&, uint2);
template [[host_name("bf_gdt_gate_f16")]] kernel void bf_gdt_gate<half>(device const half*, device const float*, device const float*, device half*, constant BfGateParams&, uint, uint, uint);
template [[host_name("bf_ipt1_conv1_f16")]] kernel void bf_ipt1_conv1_tiled<half>(device const float*, device const float*, device const float*, device half*, constant int4&, uint2, uint);
template [[host_name("bf_final_p1_dot_f16")]] kernel void bf_final_p1_dot<half>(device const half*, device const float*, device float*, constant int&, uint);
template [[host_name("bf_final_combine_f16")]] kernel void bf_final_combine<half>(device const float*, device const half*, device const float*, device const float*, device float*, uint2);

// =========================================================================
// TEMPLATE INSTANTIATIONS — BF16 (Apple9 / M3+ native simdgroup_bfloat8x8!)
// =========================================================================
#if TF_HAS_BF16
template [[host_name("bf_gemm_bf16_32x64")]] kernel void bf_gemm_nn_v8<bfloat, simdgroup_bfloat8x8, 32, 2, 2>(device const bfloat*, device const bfloat*, device const float*, device void*, constant BfGemmParams&, uint2, uint, uint);
template [[host_name("bf_gemm_bf16_64x64")]] kernel void bf_gemm_nn_v8<bfloat, simdgroup_bfloat8x8, 64, 2, 2>(device const bfloat*, device const bfloat*, device const float*, device void*, constant BfGemmParams&, uint2, uint, uint);
template [[host_name("bf_conv2d_bf16_32x64")]] kernel void bf_conv2d_sg<bfloat, simdgroup_bfloat8x8, 32, 2, 2>(device const bfloat*, device const bfloat*, device const float*, device void*, device void*, constant BfConvParams&, uint2, uint, uint);
template [[host_name("bf_conv2d_bf16_64x64")]] kernel void bf_conv2d_sg<bfloat, simdgroup_bfloat8x8, 64, 2, 2>(device const bfloat*, device const bfloat*, device const float*, device void*, device void*, constant BfConvParams&, uint2, uint, uint);
template [[host_name("bf_dcnv2_bf16")]] kernel void bf_dcnv2_sg<bfloat, bfloat4, simdgroup_bfloat8x8>(device const bfloat*, device const float*, device const float*, device const bfloat*, device const float*, device bfloat*, constant BfDcnParams&, uint2, uint, uint);
template [[host_name("bf_win_attn_bf16")]] kernel void bf_swin_window_flash_attn<bfloat, bfloat4, bfloat, bfloat4, simdgroup_bfloat8x8>(device const bfloat*, device const float*, device bfloat*, device const float*, constant BfWinAttnParams&, uint2, uint, uint);
template [[host_name("bf_swin_ln1_bf16")]] kernel void bf_swin_ln1_winpart<bfloat>(device const float*, device const float*, device const float*, device bfloat*, constant BfSwinLnParams&, uint, uint, uint);
template [[host_name("bf_swin_unroll_ln2_bf16")]] kernel void bf_swin_unroll_add_ln2<bfloat, bfloat>(device float*, device const bfloat*, device const float*, device const float*, device bfloat*, device const float*, device const float*, constant BfSwinLnParams&, uint, uint, uint);
template [[host_name("bf_patch_merge_bf16")]] kernel void bf_patch_merging_ln<bfloat>(device const float*, device const float*, device const float*, device bfloat*, constant BfPatchMergeParams&, uint, uint, uint);
template [[host_name("bf_ln_out_bf16")]] kernel void bf_layernorm_f32_to_t_strided<bfloat>(device const float*, device const float*, device const float*, device bfloat*, constant BfNormOutParams&, uint, uint, uint);
template [[host_name("bf_resize_bf16")]] kernel void bf_resize_ac<bfloat, bfloat>(device const bfloat*, device bfloat*, device const float*, constant BfResizeParams&, uint3);
template [[host_name("bf_to_patches_bf16")]] kernel void bf_to_patches<bfloat>(device const float*, device bfloat*, constant BfToPatchesParams&, uint3);
template [[host_name("bf_dcn_offmod_k1_bf16")]] kernel void bf_dcn_offmod_k1<bfloat>(device const bfloat*, device const float*, device const float*, device float*, device float*, constant int&, uint);
template [[host_name("bf_aspp_gap_mean_bf16")]] kernel void bf_aspp_gap_mean<bfloat>(device const bfloat*, device float*, constant int&, uint, uint, uint);
template [[host_name("bf_aspp_gap_proj_bf16")]] kernel void bf_aspp_gap_proj<bfloat>(device const float*, device const float*, device const float*, device bfloat*, uint);
template [[host_name("bf_aspp_gap_bcast_bf16")]] kernel void bf_aspp_gap_bcast<bfloat, bfloat4>(device const bfloat*, device bfloat*, constant BfGapParams&, uint2);
template [[host_name("bf_gdt_gate_bf16")]] kernel void bf_gdt_gate<bfloat>(device const bfloat*, device const float*, device const float*, device bfloat*, constant BfGateParams&, uint, uint, uint);
template [[host_name("bf_ipt1_conv1_bf16")]] kernel void bf_ipt1_conv1_tiled<bfloat>(device const float*, device const float*, device const float*, device bfloat*, constant int4&, uint2, uint);
template [[host_name("bf_final_p1_dot_bf16")]] kernel void bf_final_p1_dot<bfloat>(device const bfloat*, device const float*, device float*, constant int&, uint);
template [[host_name("bf_final_combine_bf16")]] kernel void bf_final_combine<bfloat>(device const float*, device const bfloat*, device const float*, device const float*, device float*, uint2);
#endif
