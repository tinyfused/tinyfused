// SPDX-License-Identifier: MIT
// tinyfused Shared Metal 4 Matrix-Multiply Primitive (mpp::tensor_ops::matmul2d)
// Standalone MTLLibrary compiled only on macOS 26+ (Metal 4.0) with automatic Metal 3 fallback.
// It is compiled behind tf_metal_blocks.metal.
//
// Computes Y[M, N] = X[M, K] * W[N, K]^T with in-register fused epilogues and optional Split-K:
//   M4_EPI_STORE        (0)  : half(acc + b)                           -> half[M, N]
//   M4_EPI_SILU         (1)  : half(silu(acc + b))                     -> half[M, N]
//   M4_EPI_GLU          (2)  : half((a + b_a) * sigmoid(b + b_b))      -> half[M, N]  (W: [2N, K])
//   M4_EPI_SWIGLU       (3)  : half(silu(a + b_a) * (b + b_b))         -> half[M, N]  (W: [2N, K])
//   M4_EPI_RESIDUAL     (4)  : R[m, n] += scale * (acc + b)            -> float[M, N]
//   M4_EPI_FLOAT        (5)  : acc + b                                 -> float[M, N]
//   M4_EPI_RELU         (6)  : half(max(acc + b, 0))                   -> half[M, N]
//   M4_EPI_GELU_EXACT   (7)  : half(gelu_erf(acc + b))                 -> half[M, N]
//   M4_EPI_GELU_TANH    (8)  : half(gelu_tanh(acc + b))                -> half[M, N]
//   M4_EPI_GEGLU_TANH   (9)  : half(gelu_tanh(a + b_a) * (b + b_b))    -> half[M, N]  (W: [2N, K])
//   M4_EPI_GEGLU_EXACT  (10) : half(gelu_erf(a + b_a) * (b + b_b))     -> half[M, N]  (W: [2N, K])
//   M4_EPI_RESIDUAL_F16 (11) : R[m, n] = half(R[m, n] + scale*(acc+b)) -> half[M, N]
//   M4_EPI_QUICK_GELU   (12) : half(y * sigmoid(1.702 * y))            -> half[M, N]

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant int  M4_EPI      [[function_constant(0)]];
constant bool M4_HAS_BIAS [[function_constant(1)]];
constant bool M4_BIAS_F16 [[function_constant(2)]];
constant int  M4_ROWS     [[function_constant(3)]]; // m4_gemm_rows: M, at most 8
constant int  M4_LOADS    [[function_constant(4)]]; // m4_gemm_rows: loads of each row of W that are on their way together
constant bool M4_DOWN     [[function_constant(5)]]; // m4_gemm_blocks: all rows of X for some outputs first, where W is larger than the caches
constant bool M4_TWO      [[function_constant(6)]]; // m4_gemm_blocks: N is even and out lies so that two neighbours can be stored at once

constant int M4_EPI_STORE        = 0;
constant int M4_EPI_SILU         = 1;
constant int M4_EPI_GLU          = 2;
constant int M4_EPI_SWIGLU       = 3;
constant int M4_EPI_RESIDUAL     = 4;
constant int M4_EPI_FLOAT        = 5;
constant int M4_EPI_RELU         = 6;
constant int M4_EPI_GELU_EXACT   = 7;
constant int M4_EPI_GELU_TANH    = 8;
constant int M4_EPI_GEGLU_TANH   = 9;
constant int M4_EPI_GEGLU_EXACT  = 10;
constant int M4_EPI_RESIDUAL_F16 = 11;
constant int M4_EPI_QUICK_GELU   = 12;

struct M4GemmParams {
    int M, N, K;
    float scale;
};

inline float m4_silu(float x) {
    return x / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

inline float m4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(clamp(-x, -80.0f, 80.0f)));
}

inline float m4_erf_approx(float x) {
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = abs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t) * exp(-ax * ax);
    return s * y;
}

inline float m4_gelu_exact(float x) {
    return 0.5f * x * (1.0f + m4_erf_approx(x * 0.7071067811865475f));
}

inline float m4_gelu_tanh(float x) {
    float c = clamp(0.7978845608028654f * (x + 0.044715f * x * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(c));
}

inline float m4_load_bias(device const void* bias, int idx) {
    if (M4_BIAS_F16) return float(((device const half*)bias)[idx]);
    return ((device const float*)bias)[idx];
}

inline bool m4_is_paired() {
    return M4_EPI == M4_EPI_GLU || M4_EPI == M4_EPI_SWIGLU ||
           M4_EPI == M4_EPI_GEGLU_TANH || M4_EPI == M4_EPI_GEGLU_EXACT;
}

inline float m4_apply_paired(float a, float b) {
    if (M4_EPI == M4_EPI_GLU) return a * m4_sigmoid(b);
    if (M4_EPI == M4_EPI_SWIGLU) return m4_silu(a) * b;
    if (M4_EPI == M4_EPI_GEGLU_TANH) return m4_gelu_tanh(a) * b;
    return m4_gelu_exact(a) * b;
}

inline float m4_apply_unary(float y) {
    if (M4_EPI == M4_EPI_SILU) return m4_silu(y);
    if (M4_EPI == M4_EPI_RELU) return max(y, 0.0f);
    if (M4_EPI == M4_EPI_GELU_EXACT) return m4_gelu_exact(y);
    if (M4_EPI == M4_EPI_GELU_TANH) return m4_gelu_tanh(y);
    if (M4_EPI == M4_EPI_QUICK_GELU) return y * m4_sigmoid(1.702f * y);
    return y;
}

// y has its bias. The epilogues with pairs do not come here.
inline void m4_end(device void* out, size_t at, float y, float scale) {
    if (M4_EPI == M4_EPI_RESIDUAL) {
        ((device float*)out)[at] += scale * y;
    } else if (M4_EPI == M4_EPI_RESIDUAL_F16) {
        device half* R = (device half*)out;
        R[at] = half(float(R[at]) + scale * y);
    } else if (M4_EPI == M4_EPI_FLOAT) {
        ((device float*)out)[at] = y;
    } else {
        ((device half*)out)[at] = half(m4_apply_unary(y));
    }
}

template <int TM, int TN, int NSG>
kernel void m4_gemm(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const void* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant M4GemmParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    const bool paired = m4_is_paired();
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)X, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)W, dextents<int32_t, 2>(p.K, paired ? 2 * p.N : p.N));
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        op.run(mX, mW2, acc2);
        device half* Y = (device half*)out;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int n = n0 + idx[0];
            int m = m0 + idx[1];
            if (!inside && (n >= p.N || m >= p.M)) continue;
            float a = acc[i];
            float b = acc2[i];
            if (M4_HAS_BIAS) {
                a += m4_load_bias(bias, n);
                b += m4_load_bias(bias, n + p.N);
            }
            Y[size_t(m) * size_t(p.N) + size_t(n)] = half(m4_apply_paired(a, b));
        }
        return;
    }

    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int n = n0 + idx[0];
        int m = m0 + idx[1];
        if (!inside && (n >= p.N || m >= p.M)) continue;
        float y = acc[i];
        if (M4_HAS_BIAS) y += m4_load_bias(bias, n);
        m4_end(out, size_t(m) * size_t(p.N) + size_t(n), y, p.scale);
    }
}

// A few rows, as in the steps of a decoder. Nothing but the reads of W takes time then, so two rows of W lie across the lanes
// of a SIMD group, which is whole cache lines for each load, and M4_LOADS loads of both are on their way together.
// K is a multiple of 128 * M4_LOADS. Grid: one SIMD group for each output of a pair, otherwise for two outputs.
kernel void m4_gemm_rows(
    device const half4* X [[buffer(0)]],
    device const half4* W [[buffer(1)]],
    device const void* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant M4GemmParams& p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const bool paired = m4_is_paired();
    const int K4 = p.K >> 2, n = paired ? int(group) : int(group) * 2;
    device const half4* w[2] = { W + size_t(n) * K4 + lane, W + size_t(paired ? n + p.N : min(n + 1, p.N - 1)) * K4 + lane };
    float acc[16];
    BLOCK_EACH(i, 2 * M4_ROWS) acc[i] = 0.0f;
    for (int k = 0; k < K4; k += 32 * M4_LOADS) {
        half4 a[8], x[32];
        BLOCK_EACH(l, M4_LOADS) { a[l] = w[0][k + 32 * l]; a[4 + l] = w[1][k + 32 * l]; }
        BLOCK_EACH(m, M4_ROWS) BLOCK_EACH(l, M4_LOADS) x[m * 4 + l] = X[size_t(m) * K4 + k + 32 * l + lane];
        BLOCK_EACH(m, M4_ROWS) BLOCK_EACH(j, 2) {
            float s = 0.0f;
            BLOCK_EACH(l, M4_LOADS) s += dot(float4(a[j * 4 + l]), float4(x[m * 4 + l]));
            acc[m * 2 + j] += s;
        }
    }
    // Each lane takes one of the sums to its end.
    float y = 0.0f;
    BLOCK_EACH(i, 2 * M4_ROWS) { const float s = simd_sum(acc[i]); y = int(lane) == i ? s : y; }
    const int m = int(lane) >> 1, j = int(lane) & 1;
    const float b = simd_shuffle(y, ushort(lane ^ 1));
    if (m >= M4_ROWS || (paired ? j != 0 : n + j >= p.N)) return;
    const size_t row = size_t(m) * size_t(p.N);
    if (paired) {
        const float c = M4_HAS_BIAS ? m4_load_bias(bias, n) : 0.0f, d = M4_HAS_BIAS ? m4_load_bias(bias, n + p.N) : 0.0f;
        ((device half*)out)[row + n] = half(m4_apply_paired(y + c, b + d));
    } else {
        if (M4_HAS_BIAS) y += m4_load_bias(bias, n + j);
        m4_end(out, row + n + j, y, p.scale);
    }
}

// Tiles in registers (tf_metal_blocks.metal). With a gate, the first of two blocks of outputs is what it opens and the second the gate.
template <typename T> // of X and W. Where they are in FP32, every epilogue ends in FP32.
inline void m4_store(device void* out, size_t at, float2 y, float scale, bool both) {
    const bool wide = sizeof(T) == 4 || M4_EPI == M4_EPI_RESIDUAL || M4_EPI == M4_EPI_FLOAT, adds = M4_EPI == M4_EPI_RESIDUAL || M4_EPI == M4_EPI_RESIDUAL_F16;
    if (M4_TWO && wide) {
        device float2* to = (device float2*)((device float*)out + at);
        *to = adds ? *to + scale * y : y;
    } else if (M4_TWO) {
        device half2* to = (device half2*)((device half*)out + at);
        *to = half2(adds ? float2(*to) + scale * y : y);
    } else BLOCK_EACH(j, 2) {
        if (j && !both) continue;
        if (wide) {
            device float* to = (device float*)out + at + j;
            *to = adds ? *to + scale * y[j] : y[j];
        } else {
            device half* to = (device half*)out + at + j;
            *to = half(adds ? float(*to) + scale * y[j] : y[j]);
        }
    }
}
template <typename T, int RM, int RN, int U, int P>
kernel void m4_gemm_blocks(
    device const T* X [[buffer(0)]],
    device const T* W [[buffer(1)]],
    device const void* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant M4GemmParams& p [[buffer(4)]],
    threadgroup float2* part [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const bool paired = m4_is_paired();
    const int m0 = int(M4_DOWN ? tg.x : tg.y) * RM * 8, n0 = int(M4_DOWN ? tg.y : tg.x) * (paired ? 8 : RN * 8);
    float2 sum[RM][RN];
    block_sums<RM, RN, U, P>(sum, X, W, p.M, p.N, p.K, m0, n0, paired, part, lane, sg);
    BLOCK_EACH(r, RM) {
        const int m = m0 + r * 8 + block_row(lane);
        if ((P > 1 && r % P != int(sg)) || m >= p.M) continue;
        BLOCK_EACH(n, paired ? 1 : RN) {
            const int c = n0 + n * 8 + block_col(lane);
            if (c >= p.N) continue;
            const bool both = M4_TWO || c + 1 < p.N;
            float2 value = sum[r][n], gate = sum[r][1];
            if (M4_HAS_BIAS) value += float2(m4_load_bias(bias, c), both ? m4_load_bias(bias, c + 1) : 0.0f);
            if (paired) {
                if (M4_HAS_BIAS) gate += float2(m4_load_bias(bias, c + p.N), both ? m4_load_bias(bias, c + 1 + p.N) : 0.0f);
                value = float2(m4_apply_paired(value.x, gate.x), m4_apply_paired(value.y, gate.y));
            } else {
                value = float2(m4_apply_unary(value.x), m4_apply_unary(value.y));
            }
            m4_store<T>(out, size_t(m) * size_t(p.N) + size_t(c), value, p.scale, both);
        }
    }
}

// Columns of each part, a multiple of 16. SK parts always cover all K columns.
template <int SK>
inline int split_columns(int K) {
    return (K + 16 * SK - 1) / (16 * SK) * 16;
}

template <int TM, int TN, int NSG, int SK>
kernel void m4_gemm_splitk(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device float* part [[buffer(2)]],
    constant M4GemmParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const bool paired = m4_is_paired();
    const int m0 = int(tg.y) * TM;
    const int n0 = int(tg.x) * TN;
    const int sk = int(tg.z);
    if (m0 >= p.M || n0 >= p.N) return;

    const int kChunk = split_columns<SK>(p.K);
    const int k0 = sk * kChunk;
    const int kLen = min(kChunk, p.K - k0);
    if (kLen <= 0) return;

    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)X + k0, dextents<int32_t, 2>(kLen, p.M), array<int32_t, 2>{1, p.K});
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)W + k0, dextents<int32_t, 2>(kLen, paired ? 2 * p.N : p.N), array<int32_t, 2>{1, p.K});
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mX = tX.slice(0, m0);
    auto mW = tW.slice(0, n0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
    op.run(mX, mW, acc);

    const size_t plane = size_t(p.M) * size_t(p.N);
    device float* out = part + size_t(sk) * plane;
    const bool inside = (m0 + TM <= p.M) && (n0 + TN <= p.N);
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int n = n0 + idx[0];
        int m = m0 + idx[1];
        if (inside || (n < p.N && m < p.M)) {
            out[size_t(m) * size_t(p.N) + size_t(n)] = acc[i];
        }
    }

    if (paired) {
        auto mW2 = tW.slice(0, n0 + p.N);
        auto acc2 = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();
        op.run(mX, mW2, acc2);
        device float* out2 = part + size_t(SK + sk) * plane;
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc2.get_capacity(); ++i) {
            if (!acc2.is_valid_element(i)) continue;
            auto idx = acc2.get_multidimensional_index(i);
            int n = n0 + idx[0];
            int m = m0 + idx[1];
            if (inside || (n < p.N && m < p.M)) {
                out2[size_t(m) * size_t(p.N) + size_t(n)] = acc2[i];
            }
        }
    }
}

template <int SK>
kernel void m4_gemm_splitk_reduce(
    device const float* part [[buffer(0)]],
    device const void* bias [[buffer(1)]],
    device void* out [[buffer(2)]],
    constant M4GemmParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int n = int(gid.x);
    const int m = int(gid.y);
    if (n >= p.N || m >= p.M) return;

    const size_t stride = size_t(p.M) * size_t(p.N);
    const size_t idx = size_t(m) * size_t(p.N) + size_t(n);
    const int kChunk = split_columns<SK>(p.K);

    if (m4_is_paired()) {
        float a = 0.0f;
        float b = 0.0f;
        _Pragma("unroll")
        for (int s = 0; s < SK; ++s) {
            if (s * kChunk < p.K) {
                a += part[size_t(s) * stride + idx];
                b += part[size_t(SK + s) * stride + idx];
            }
        }
        if (M4_HAS_BIAS) {
            a += m4_load_bias(bias, n);
            b += m4_load_bias(bias, n + p.N);
        }
        ((device half*)out)[idx] = half(m4_apply_paired(a, b));
        return;
    }

    float y = 0.0f;
    _Pragma("unroll")
    for (int s = 0; s < SK; ++s) {
        if (s * kChunk < p.K) y += part[size_t(s) * stride + idx];
    }
    if (M4_HAS_BIAS) y += m4_load_bias(bias, n);
    m4_end(out, idx, y, p.scale);
}

// The tiles m4_tile() in tf_metal_core.mm chooses from.
// NOTE: Tiles with TM*TN / (32*NSG) == 4 (e.g., 8x32_2, 8x64_4, 16x32_4) are intentionally
// omitted to avoid an Apple Metal 4.0 matmul2d cooperative_tensor codegen bug on 4-elem/thread tiles.
template [[host_name("m4_gemm_8x32_1")]] kernel void m4_gemm<8, 32, 1>(device const half*, device const half*, device const void*, device void*, constant M4GemmParams&, uint2);
template [[host_name("m4_gemm_16x16_1")]] kernel void m4_gemm<16, 16, 1>(device const half*, device const half*, device const void*, device void*, constant M4GemmParams&, uint2);
template [[host_name("m4_gemm_24x16_1")]] kernel void m4_gemm<24, 16, 1>(device const half*, device const half*, device const void*, device void*, constant M4GemmParams&, uint2);
template [[host_name("m4_gemm_32x16_1")]] kernel void m4_gemm<32, 16, 1>(device const half*, device const half*, device const void*, device void*, constant M4GemmParams&, uint2);
template [[host_name("m4_gemm_32x32_4")]] kernel void m4_gemm<32, 32, 4>(device const half*, device const half*, device const void*, device void*, constant M4GemmParams&, uint2);
template [[host_name("m4_gemm_64x16_2")]] kernel void m4_gemm<64, 16, 2>(device const half*, device const half*, device const void*, device void*, constant M4GemmParams&, uint2);
#define M4_BLOCKS(T, RM, RN, U, P) template [[host_name("m4_gemm_blocks_" #T "_" #RM "x" #RN "x" #U "_" #P)]] kernel void m4_gemm_blocks<T, RM, RN, U, P>( \
    device const T*, device const T*, device const void*, device void*, constant M4GemmParams&, threadgroup float2*, uint2, uint, uint);
M4_BLOCKS(half, 2, 2, 4, 1) M4_BLOCKS(half, 2, 2, 4, 4) M4_BLOCKS(half, 3, 2, 4, 1) M4_BLOCKS(half, 2, 3, 4, 1) M4_BLOCKS(half, 4, 2, 2, 1)
M4_BLOCKS(half, 4, 2, 2, 4) M4_BLOCKS(half, 4, 2, 4, 1) M4_BLOCKS(float, 3, 2, 4, 1) M4_BLOCKS(float, 3, 4, 2, 1) M4_BLOCKS(float, 3, 2, 2, 1)
template [[host_name("m4_gemm_splitk4_8x32_1")]] kernel void m4_gemm_splitk<8, 32, 1, 4>(device const half*, device const half*, device float*, constant M4GemmParams&, uint3);
template [[host_name("m4_gemm_splitk4_16x16_1")]] kernel void m4_gemm_splitk<16, 16, 1, 4>(device const half*, device const half*, device float*, constant M4GemmParams&, uint3);
template [[host_name("m4_gemm_splitk4_reduce")]] kernel void m4_gemm_splitk_reduce<4>(device const float*, device const void*, device void*, constant M4GemmParams&, uint2);

#else
// Metal < 4.0 stub so standalone compilation probes succeed on macOS 13-15.
kernel void m4_gemm_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) x[0] = x[0];
}
#endif
