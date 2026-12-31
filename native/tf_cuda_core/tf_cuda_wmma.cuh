// SPDX-License-Identifier: MIT
// tfwmma: the subset of nvcuda::wmma the engines use, built on mma.sync PTX instead of <mma.h>.
//
// The cuda_runtime wheel's mma.h only wraps crt/mma.h, which ships in nvidia-cuda-nvcc, a package a
// `pip install tinyfused-cuda` does not pull in. NVRTC then cannot compile a kernel that includes <mma.h>.
// This header needs nothing beyond cuda_fp16.h, so it compiles wherever the engines' other kernels do.
//
// Supported: half inputs, float accumulators, K = 16, M a multiple of 16, N a multiple of 8
// (m16n16k16 and m32n8k16 in WMMA terms). A fragment is a grid of mma.sync m16n8k16 register tiles,
// so `x[]` and `num_elements` behave as in WMMA: elementwise work between two fragments of one type
// is well defined, the element-to-matrix mapping is not part of the contract.
//   SM >= 80: mma.sync.aligned.m16n8k16          (tf_mma_m16n8k16_f16_f32_compat)
//   SM 75   : two mma.sync.aligned.m16n8k8        (tf_mma_m16n8k16_f16_f32_compat)
//   SM < 75 : warp-shuffle SIMT product with the same register layout, FP32 sums
//             (-DTF_WMMA_FORCE_SIMT=1 selects it on any GPU)
#pragma once
#ifndef TF_CUDA_WMMA_CUH
#define TF_CUDA_WMMA_CUH

#include "tf_cuda_common.cuh"

namespace tfwmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };

// Per m16n8k16 tile, lane (g = lane / 4, t = lane % 4) holds:
//   A (16 x 16): j -> row g + 8 * (j / 2 % 2), col 2t + j % 2 + 8 * (j / 4)          8 halves
//   B (16 x 8) : j -> k 2t + j % 2 + 8 * (j / 2),  col g                              4 halves
//   C (16 x 8) : j -> row g + 8 * (j / 2),         col 2t + j % 2                     4 floats
template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment;

template <int M, int N, int K, class Layout>
struct fragment<matrix_a, M, N, K, half, Layout> {
    static_assert(M % 16 == 0 && K == 16, "tfwmma: matrix_a needs M % 16 == 0 and K == 16");
    static constexpr int tiles = M / 16;
    static constexpr int num_elements = 8 * tiles;
    half x[num_elements];
};

template <int M, int N, int K, class Layout>
struct fragment<matrix_b, M, N, K, half, Layout> {
    static_assert(N % 8 == 0 && K == 16, "tfwmma: matrix_b needs N % 8 == 0 and K == 16");
    static constexpr int tiles = N / 8;
    static constexpr int num_elements = 4 * tiles;
    half x[num_elements];
};

template <int M, int N, int K>
struct fragment<accumulator, M, N, K, float, void> {
    static_assert(M % 16 == 0 && N % 8 == 0, "tfwmma: accumulator needs M % 16 == 0 and N % 8 == 0");
    static constexpr int row_tiles = M / 16;
    static constexpr int col_tiles = N / 8;
    static constexpr int num_elements = 4 * row_tiles * col_tiles;
    float x[num_elements];
};

namespace detail {

template <class A, class B> struct is_same { static constexpr bool value = false; };
template <class A> struct is_same<A, A> { static constexpr bool value = true; };
template <class T> struct identity { using type = T; };

__device__ __forceinline__ int group() { return int(threadIdx.x & 31) >> 2; }
__device__ __forceinline__ int pair() { return int(threadIdx.x & 3) * 2; }

__device__ __forceinline__ unsigned pack(half lo, half hi) {
    return unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
}

// Two consecutive elements of a row (or column) that is contiguous in memory.
template <class T>
__device__ __forceinline__ void load_pair(T& lo, T& hi, const T* p) {
    lo = p[0];
    hi = p[1];
}
__device__ __forceinline__ void load_pair(half& lo, half& hi, const half* p) {
    const half2 v = *reinterpret_cast<const half2*>(p);
    lo = __low2half(v);
    hi = __high2half(v);
}
__device__ __forceinline__ void load_pair(float& lo, float& hi, const float* p) {
    const float2 v = *reinterpret_cast<const float2*>(p);
    lo = v.x;
    hi = v.y;
}

template <class Frag>
__device__ __forceinline__ void mma_tile(float* d, const Frag& a, int a0, const half* b, const float* c) {
#if defined(TF_HAS_MMA_SM75) && TF_HAS_MMA_SM75 && !(defined(TF_WMMA_FORCE_SIMT) && TF_WMMA_FORCE_SIMT)
    tf_mma_m16n8k16_f16_f32_compat(
        d[0], d[1], d[2], d[3],
        pack(a.x[a0 + 0], a.x[a0 + 1]), pack(a.x[a0 + 2], a.x[a0 + 3]),
        pack(a.x[a0 + 4], a.x[a0 + 5]), pack(a.x[a0 + 6], a.x[a0 + 7]),
        pack(b[0], b[1]), pack(b[2], b[3]),
        c[0], c[1], c[2], c[3]);
#else
    // Lane (g, t) owns C rows g and g + 8, columns 2t and 2t + 1. A row r = g (+8), column k sits in lane
    // 4g + (k % 8) / 2; B column n, row k sits in lane 4n + (k % 8) / 2. The register index is uniform per k.
    const int g = group(), t = pair() / 2;
    float acc[4] = {c[0], c[1], c[2], c[3]};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int ja = a0 + (k & 1) + 4 * (k >> 3), jb = (k & 1) + 2 * (k >> 3), sub = (k & 7) >> 1;
        const float top = __shfl_sync(0xffffffffu, __half2float(a.x[ja]), 4 * g + sub);
        const float bottom = __shfl_sync(0xffffffffu, __half2float(a.x[ja + 2]), 4 * g + sub);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float v = __shfl_sync(0xffffffffu, __half2float(b[jb]), 4 * (2 * t + h) + sub);
            acc[h] = fmaf(top, v, acc[h]);
            acc[2 + h] = fmaf(bottom, v, acc[2 + h]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) d[j] = acc[j];
#endif
}

}  // namespace detail

// The value converts to the element type, as in WMMA (fill_fragment(acc, 0) is valid).
template <class Use, int M, int N, int K, class T, class Layout>
__device__ __forceinline__ void fill_fragment(
    fragment<Use, M, N, K, T, Layout>& f, typename detail::identity<T>::type value) {
#pragma unroll
    for (int i = 0; i < f.num_elements; ++i) f.x[i] = value;
}

template <int M, int N, int K, class Layout>
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, M, N, K, half, Layout>& f, const half* p, unsigned ldm) {
    const int g = detail::group(), c = detail::pair();
#pragma unroll
    for (int i = 0; i < f.tiles; ++i) {
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const int row = 16 * i + g + 8 * ((j >> 1) & 1), col = c + 8 * (j >> 2);
            if constexpr (detail::is_same<Layout, row_major>::value) {
                detail::load_pair(f.x[8 * i + j], f.x[8 * i + j + 1], p + row * ldm + col);
            } else {
                f.x[8 * i + j] = p[row + col * ldm];
                f.x[8 * i + j + 1] = p[row + (col + 1) * ldm];
            }
        }
    }
}

template <int M, int N, int K, class Layout>
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, M, N, K, half, Layout>& f, const half* p, unsigned ldm) {
    const int g = detail::group(), k0 = detail::pair();
#pragma unroll
    for (int i = 0; i < f.tiles; ++i) {
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int k = k0 + 8 * (j >> 1), col = 8 * i + g;
            if constexpr (detail::is_same<Layout, col_major>::value) {
                detail::load_pair(f.x[4 * i + j], f.x[4 * i + j + 1], p + k + col * ldm);
            } else {
                f.x[4 * i + j] = p[k * ldm + col];
                f.x[4 * i + j + 1] = p[(k + 1) * ldm + col];
            }
        }
    }
}

template <int M, int N, int K>
__device__ __forceinline__ void load_matrix_sync(
    fragment<accumulator, M, N, K, float>& f, const float* p, unsigned ldm, layout_t layout) {
    const int g = detail::group(), c = detail::pair();
#pragma unroll
    for (int i = 0; i < f.row_tiles; ++i) {
#pragma unroll
        for (int n = 0; n < f.col_tiles; ++n) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int e = 4 * (i * f.col_tiles + n) + 2 * h, row = 16 * i + g + 8 * h, col = 8 * n + c;
                if (layout == mem_row_major) {
                    detail::load_pair(f.x[e], f.x[e + 1], p + row * ldm + col);
                } else {
                    f.x[e] = p[row + col * ldm];
                    f.x[e + 1] = p[row + (col + 1) * ldm];
                }
            }
        }
    }
}

template <int M, int N, int K>
__device__ __forceinline__ void store_matrix_sync(
    float* p, const fragment<accumulator, M, N, K, float>& f, unsigned ldm, layout_t layout) {
    const int g = detail::group(), c = detail::pair();
#pragma unroll
    for (int i = 0; i < f.row_tiles; ++i) {
#pragma unroll
        for (int n = 0; n < f.col_tiles; ++n) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int e = 4 * (i * f.col_tiles + n) + 2 * h, row = 16 * i + g + 8 * h, col = 8 * n + c;
                if (layout == mem_row_major) {
                    *reinterpret_cast<float2*>(p + row * ldm + col) = make_float2(f.x[e], f.x[e + 1]);
                } else {
                    p[row + col * ldm] = f.x[e];
                    p[row + (col + 1) * ldm] = f.x[e + 1];
                }
            }
        }
    }
}

// d = a * b + c; d may alias c.
template <int M, int N, int K, class LA, class LB>
__device__ __forceinline__ void mma_sync(
    fragment<accumulator, M, N, K, float>& d,
    const fragment<matrix_a, M, N, K, half, LA>& a,
    const fragment<matrix_b, M, N, K, half, LB>& b,
    const fragment<accumulator, M, N, K, float>& c) {
#pragma unroll
    for (int i = 0; i < d.row_tiles; ++i) {
#pragma unroll
        for (int n = 0; n < d.col_tiles; ++n) {
            const int e = 4 * (i * d.col_tiles + n);
            detail::mma_tile(d.x + e, a, 8 * i, b.x + 4 * n, c.x + e);
        }
    }
}

}  // namespace tfwmma

#endif  // TF_CUDA_WMMA_CUH
