// SPDX-License-Identifier: MIT
// The blocks of EfficientNetV2 as single kernels: FP16 activations as NHWC, FP32 sums, FP32 BatchNorm and SiLU.
//
//   MB_STEM     3x3 convolution of the image with stride 2
//   MB_FUSED    Fused-MBConv: 3x3 convolution and the 1x1 projection of the same tile of pixels. The wide result between them never leaves
//               shared memory. With MB_CO = 0 there is no projection (ConvBnAct). With MB_RELU it is the second half of a ResNet bottleneck:
//               ReLU for SiLU, and one more behind the sum with the residual.
//   MB_EXPAND   MBConv up to the squeeze: 1x1 expansion of one image for MB_N channels, 3x3 depthwise convolution, mean over the image.
//               The last block of an image to finish makes the gates of squeeze-and-excite, so they need no kernel of their own.
//   MB_PROJECT  the gates times the wide activation times the 1x1 projection, plus the residual
//   MB_HEAD     1x1 convolution and the mean over the image
//
// Every compilation has one of these macros and the sizes of one kernel, see Net in tf_mbconv_plan.h.
#include "tf_cuda_common.cuh"

#ifndef MB_RELU
#define MB_RELU 0
#endif
#if defined(MB_STEM) || defined(MB_FUSED) || defined(MB_EXPAND) || defined(MB_PROJECT) || defined(MB_HEAD)

extern __shared__ __align__(128) char mb_smem[];

__device__ __forceinline__ float mb_silu(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + tf_ex2_ftz(x * -1.4426950408889634f)));
    return x * r;
}
__device__ __forceinline__ float mb_sigmoid(float x) { return 1.0f / (1.0f + tf_ex2_ftz(x * -1.4426950408889634f)); }
__device__ __forceinline__ float4 mb_fresh(const float* p) {  // what another block of this launch wrote, from L2
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ float2 mb_half2(const void* p) { return __half22float2(*static_cast<const __half2*>(p)); }

// The scale and shift of a BatchNorm on N fragments of 8 channels, v(n) being the PAIRS pairs of sums of one, with the reads for eight fragments
// at once: a thread that needs one value waits for the L2 cache, and it may as well wait for all of them.
template <int N, int PAIRS, class Sums>
__device__ __forceinline__ void mb_shift(const float* __restrict__ scale, const float* __restrict__ shift, Sums v) {
    #pragma unroll
    for (int g = 0; g < N; g += 8) {
        float2 a[8], b[8];
        #pragma unroll
        for (int n = 0; n < 8; ++n) if (g + n < N) {
            a[n] = *reinterpret_cast<const float2*>(scale + (g + n) * 8);
            b[n] = *reinterpret_cast<const float2*>(shift + (g + n) * 8);
        }
        #pragma unroll
        for (int n = 0; n < 8; ++n) if (g + n < N) {
            float* const x = v(g + n);
            #pragma unroll
            for (int i = 0; i < PAIRS; ++i) { x[i * 2] = fmaf(x[i * 2], a[n].x, b[n].x); x[i * 2 + 1] = fmaf(x[i * 2 + 1], a[n].y, b[n].y); }
        }
    }
}

// put(i, residual) for i = 0 .. COUNT - 1, where from(i) is the address of two values of the residual or null for zeros. Up to 16 reads go
// before the first write: the results may lie in the same buffer, so the compiler would let every read wait for the write before it.
template <int COUNT, class From, class Put>
__device__ __forceinline__ void mb_with_residual(From from, Put put) {
    #pragma unroll
    for (int g = 0; g < COUNT; g += 16) {
        unsigned r[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const void* const p = g + i < COUNT ? from(g + i) : nullptr;
            r[i] = p ? *static_cast<const unsigned*>(p) : 0u;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) if (g + i < COUNT) put(g + i, mb_half2(&r[i]));
    }
}

// Matrices for ldmatrix lie in shared memory as chunks of 8 * U columns, U units of 16 bytes per row. The units change places from row to
// row, so that eight rows read eight banks. A chunk of 64 columns is a whole line of the L2 cache.
template <int U>
__device__ __forceinline__ int mb_unit(int row, int unit) {
    static_assert(U == 4 || U == 8, "32 or 64 columns");
    return (row * U + (unit ^ ((U == 8 ? row : row >> 1) & (U - 1)))) * 16;
}

// The sums of one thread: MW fragments of 16 rows times NW fragments of 8 columns. Two sets of them let the steps of a small tile overlap.
template <int MW, int NW>
struct MbSums {
    static constexpr int SETS = MW * NW <= 8 ? 2 : 1;
    float v[SETS][MW][NW][4];
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (int i = 0; i < SETS * MW * NW * 4; ++i) reinterpret_cast<float*>(v)[i] = 0.0f;
    }
    __device__ __forceinline__ void finish() {
        if (SETS == 1) return;
        #pragma unroll
        for (int i = 0; i < MW * NW * 4; ++i) reinterpret_cast<float*>(v)[i] += reinterpret_cast<float*>(v)[i + (SETS - 1) * MW * NW * 4];
    }
};

// UNITS units of 16 bytes: unit i goes from from(i) to to(i), and it is zeros when from(i) is null. The copy may still run when this returns.
template <int UNITS, int THREADS, class To, class From>
__device__ __forceinline__ void mb_bring(To to, From from) {
#if TF_HAS_MMA_SM80
    for (int i = threadIdx.x; i < UNITS; i += THREADS) {
        const void* const p = from(i);
        tf_cp_async_16_zero(to(i), p, p != nullptr);
    }
#else
    constexpr int COUNT = (UNITS + THREADS - 1) / THREADS;
    uint4 v[COUNT];
    #pragma unroll
    for (int n = 0; n < COUNT; ++n) {
        const int i = threadIdx.x + n * THREADS;
        const void* const p = i < UNITS ? from(i) : nullptr;
        v[n] = p ? *static_cast<const uint4*>(p) : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int n = 0; n < COUNT; ++n) {
        const int i = threadIdx.x + n * THREADS;
        if (i < UNITS) *reinterpret_cast<uint4*>(to(i)) = v[n];
    }
#endif
}

// Rows [0, ROWS) of the columns k .. k + 8 * U * Q - 1 of a matrix with `stride` halves per row, zeros behind column `stride`. row(r) gives the
// index of the row, or -1 for a row of zeros. bring() starts the copy to shared memory and land() ends it. A card without asynchronous copies
// keeps the rows in registers between the two, so that its threads do not wait for the memory either.
template <int U, int Q, int ROWS, int THREADS>
struct MbRows {
#if TF_HAS_MMA_SM80
    template <class Row>
    __device__ __forceinline__ void bring(char* to, const __half* from, int stride, int k, Row row) {
        for (int i = threadIdx.x; i < ROWS * U * Q; i += THREADS) {
            const int q = i / (ROWS * U), j = i - q * ROWS * U, r = j / U, u = j % U, g = row(r), c = k + (q * U + u) * 8;
            const bool good = g >= 0 && c < stride;
            tf_cp_async_16_zero(to + q * ROWS * U * 16 + mb_unit<U>(r, u), from + (good ? (size_t)g * stride + c : (size_t)0), good);
        }
    }
    __device__ __forceinline__ void land(char*) const {}
#else
    static constexpr int COUNT = (ROWS * U * Q + THREADS - 1) / THREADS;
    uint4 v[COUNT];
    template <class Row>
    __device__ __forceinline__ void bring(char*, const __half* from, int stride, int k, Row row) {
        #pragma unroll
        for (int n = 0; n < COUNT; ++n) {
            const int i = threadIdx.x + n * THREADS, q = i / (ROWS * U), j = i - q * ROWS * U, r = j / U, u = j % U, c = k + (q * U + u) * 8;
            const int g = i < ROWS * U * Q ? row(r) : -1;
            v[n] = g >= 0 && c < stride ? *reinterpret_cast<const uint4*>(from + (size_t)g * stride + c) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __device__ __forceinline__ void land(char* to) const {
        #pragma unroll
        for (int n = 0; n < COUNT; ++n) {
            const int i = threadIdx.x + n * THREADS, q = i / (ROWS * U), j = i - q * ROWS * U;
            if (i < ROWS * U * Q) *reinterpret_cast<uint4*>(to + q * ROWS * U * 16 + mb_unit<U>(j / U, j % U)) = v[n];
        }
    }
#endif
};

// 8 * U * Q more columns of K, of which `left` exist, for MW x NW fragments. gate(step, part) scales the columns of A.
template <int U, int Q, int MW, int NW, class Gate>
__device__ __forceinline__ void mb_multiply(MbSums<MW, NW>& s, const char* a, const char* b, int rows_a, int rows_b, int a0, int b0, int left, Gate gate) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int step = 0; step < U * Q / 2; ++step) {
        if (step * 16 >= left) break;
        const int q = step / (U / 2), u = step % (U / 2) * 2;
        unsigned x[MW][4];
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            tf_ldmatrix_x4(x[m][0], x[m][1], x[m][2], x[m][3], a + q * rows_a * U * 16 + mb_unit<U>(a0 + m * 16 + (lane & 15), u + (lane >> 4)));
            gate(step, x[m]);
        }
        #pragma unroll
        for (int n = 0; n < NW; ++n) {
            unsigned y0, y1;
            tf_ldmatrix_x2(y0, y1, b + q * rows_b * U * 16 + mb_unit<U>(b0 + n * 8 + (lane & 7), u + ((lane >> 3) & 1)));
            #pragma unroll
            for (int m = 0; m < MW; ++m) {
                float* v = s.v[step % MbSums<MW, NW>::SETS][m][n];
                tf_mma_m16n8k16_f16_f32_compat(v[0], v[1], v[2], v[3], x[m][0], x[m][1], x[m][2], x[m][3], y0, y1, v[0], v[1], v[2], v[3]);
            }
        }
    }
}
struct MbNoGate { __device__ __forceinline__ void operator()(int, int, unsigned*) const {} };

// How chunks of operands wait for their turn: in a ring of STAGES in shared memory, or in as many sets of registers without asynchronous copies.
template <int STAGES>
struct MbDepth {
    static constexpr int RING = TF_HAS_MMA_SM80 ? STAGES : 1, HOLD = TF_HAS_MMA_SM80 ? 1 : STAGES, AHEAD = TF_HAS_MMA_SM80 ? STAGES - 1 : STAGES;
};

// work(chunk) for every chunk, AHEAD steps after bring(set, chunk) and right after land(set, chunk).
template <int STAGES, class Bring, class Land, class Work>
__device__ __forceinline__ void mb_pipeline(int chunks, Bring bring, Land land, Work work) {
    using D = MbDepth<STAGES>;
    #pragma unroll
    for (int s = 0; s < D::AHEAD; ++s) {
        if (s < chunks) bring(s % D::HOLD, s);
        tf_cp_async_commit();
    }
    for (int from = 0; from < chunks; from += D::HOLD) {
        #pragma unroll
        for (int h = 0; h < D::HOLD; ++h) {
            const int chunk = from + h;
            if (chunk >= chunks) break;
            land(h, chunk);
            if (chunk + D::AHEAD < chunks) bring(h, chunk + D::AHEAD);
            tf_cp_async_commit();
            tf_cp_async_wait_group<D::AHEAD>();
            __syncthreads();
            work(chunk);
            __syncthreads();
        }
    }
}

// The product of the rows row_a(0 .. M - 1) of `a` and row_b(0 .. N - 1) of `b`, both with K columns: the sums of this thread's fragments from row a0
// and column b0 on.
template <int U, int Q, int M, int N, int THREADS, int STAGES, int MW, int NW, class RowA, class RowB, class Gate>
__device__ __forceinline__ void mb_product(MbSums<MW, NW>& sum, const __half* a, const __half* b, int K, int a0, int b0, RowA row_a, RowB row_b, Gate gate) {
    using D = MbDepth<STAGES>;
    constexpr int COLUMNS = 8 * U * Q, STAGE = (M + N) * COLUMNS * 2;
    MbRows<U, Q, M, THREADS> x[D::HOLD];
    MbRows<U, Q, N, THREADS> y[D::HOLD];
    sum.clear();
    mb_pipeline<STAGES>((K + COLUMNS - 1) / COLUMNS, [&](int h, int chunk) {
        char* const to = mb_smem + chunk % D::RING * STAGE;
        x[h].bring(to, a, K, chunk * COLUMNS, row_a);
        y[h].bring(to + M * COLUMNS * 2, b, K, chunk * COLUMNS, row_b);
    }, [&](int h, int chunk) {
        char* const to = mb_smem + chunk % D::RING * STAGE;
        x[h].land(to);
        y[h].land(to + M * COLUMNS * 2);
    }, [&](int chunk) {
        const char* const at = mb_smem + chunk % D::RING * STAGE;
        mb_multiply<U, Q>(sum, at, at + M * COLUMNS * 2, M, N, a0, b0, K - chunk * COLUMNS, [&](int step, unsigned* v) { gate(chunk, step, v); });
    });
    sum.finish();
}
#endif

#if defined(MB_STEM)
// Both tables as constants, so that the 648 multiplications of a pixel read them in place.
__constant__ float mb_stem_w[24][27];  // already times the scale of the BatchNorm; row, column, channel of the image
__constant__ float mb_stem_b[24];

// One thread makes one pixel of the result.
extern "C" __global__ void mb_stem(const void* __restrict__ image, __half* __restrict__ out, int B, int H, int W, int Ho, int Wo, int ph, int pw, int is_f16) {
    for (int at = blockIdx.x * blockDim.x + threadIdx.x, all = B * Ho * Wo; at < all; at += gridDim.x * blockDim.x) {
        const int b = at / (Ho * Wo), p = at - b * Ho * Wo, y = p / Wo, x = p - y * Wo;
        float v[27];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const int iy = y * 2 - ph + k / 3, ix = x * 2 - pw + k % 3;
            const bool in = (unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                if (!in) { v[k * 3 + c] = 0.0f; continue; }
                const size_t i = (((size_t)b * 3 + c) * H + iy) * W + ix;
                v[k * 3 + c] = is_f16 ? __half2float(static_cast<const __half*>(image)[i]) : static_cast<const float*>(image)[i];
            }
        }
        uint4* to = reinterpret_cast<uint4*>(out + (size_t)at * 24);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float s[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float a = mb_stem_b[g * 8 + j];
                #pragma unroll
                for (int k = 0; k < 27; ++k) a = fmaf(v[k], mb_stem_w[g * 8 + j][k], a);
                s[j] = mb_silu(a);
            }
            to[g] = make_uint4(tf_pack_f32x2_to_f16x2(s[0], s[1]), tf_pack_f32x2_to_f16x2(s[2], s[3]),
                               tf_pack_f32x2_to_f16x2(s[4], s[5]), tf_pack_f32x2_to_f16x2(s[6], s[7]));
        }
    }
}

#elif defined(MB_FUSED)
// MB_CI channels in, MB_CM after the 3x3 convolution with stride MB_S, MB_CO after the projection. A block makes MB_TH x MB_TW pixels
// with one row of MB_WN warps for every 16 of them.
struct MbFused {
    int B, H, W, Ho, Wo, ph, pw, residual;
};

extern "C" __global__ __launch_bounds__(MB_TH * MB_TW / 16 * MB_WN * 32, MB_PER_SM) void mb_fused(
    const __half* __restrict__ in, const __half* __restrict__ w3, const float* __restrict__ s3, const float* __restrict__ b3,
    const __half* __restrict__ w1, const float* __restrict__ s1, const float* __restrict__ b1, const __half* before, __half* out, MbFused p)
{
    constexpr int CI = MB_CI, CM = MB_CM, CO = MB_CO, S = MB_S, TH = MB_TH, TW = MB_TW, WN = MB_WN, THREADS = TH * TW / 16 * WN * 32;
    constexpr int HI = (TH - 1) * S + 3, WI = (TW - 1) * S + 3, CU = CI / 8;
    constexpr int AU = CU | 1, XU = CM / 8 | 1;  // rows of an odd number of 16 byte units: eight neighbours lie in eight banks
    constexpr int U = MB_U, UNITS = 9 * CU, CHUNKS = (UNITS + U - 1) / U, NW = CM / 8 / WN, STAGES = MB_STAGES, SLAB = CM * U * 16;
    constexpr int ZERO = HI * WI * AU * 16, ZONE = (ZERO + 16 + 127) & ~127;
    static_assert(TH * TW % 16 == 0 && CM % (8 * WN) == 0 && CI % 8 == 0, "a tile of whole fragments");
    char* const tile = mb_smem;
    char* const zone = mb_smem + ZONE;
    using D = MbDepth<STAGES>;
    constexpr int MID = CO ? TH * TW * XU * 16 : 0, BEHIND = ZONE + (D::RING * SLAB > MID ? D::RING * SLAB : MID) - MID;
    char* const mid = mb_smem + BEHIND;  // [pixel, channel] between the two convolutions, at the end, when the tile and its weights are done
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wn = warp % WN, wm = warp / WN;
    const int tiles_x = (p.Wo + TW - 1) / TW, oy = (int)blockIdx.x / tiles_x * TH, ox = (int)blockIdx.x % tiles_x * TW, b = blockIdx.y;

    mb_bring<HI * WI * CU, THREADS>([&](int i) { return tile + (i / CU * AU + i % CU) * 16; }, [&](int i) {
        const int at = i / CU, y = oy * S - p.ph + at / WI, x = ox * S - p.pw + at % WI;
        const bool good = (unsigned)y < (unsigned)p.H && (unsigned)x < (unsigned)p.W;
        return good ? in + (((size_t)b * p.H + y) * p.W + x) * CI + i % CU * 8 : nullptr;
    });
    if (tid == 0) tf_cp_async_16_zero(tile + ZERO, in, false);
    MbRows<U, 1, CM, THREADS> w[D::HOLD];
    MbSums<1, NW> sum;
    sum.clear();
    const int row = wm * 16 + (lane & 15), base = ((row / TW * S) * WI + row % TW * S) * AU * 16;
    mb_pipeline<STAGES>(CHUNKS, [&](int h, int chunk) {
        w[h].bring(zone + chunk % D::RING * SLAB, w3, 9 * CI, chunk * U * 8, [](int r) { return r; });
    }, [&](int h, int chunk) {
        w[h].land(zone + chunk % D::RING * SLAB);
    }, [&](int chunk) {
        #pragma unroll
        for (int step = 0; step < U / 2; ++step) {
            if (chunk * U + step * 2 >= UNITS) break;
            const int unit = chunk * U + step * 2 + (lane >> 4), k = unit / CU;  // a unit is 8 channels of one of the 9 pixels
            unsigned x0, x1, x2, x3;
            tf_ldmatrix_x4(x0, x1, x2, x3, tile + (unit < UNITS ? base + ((k / 3 * WI + k % 3) * AU + unit % CU) * 16 : ZERO));
            #pragma unroll
            for (int n = 0; n < NW; ++n) {
                unsigned y0, y1;
                float* v = sum.v[step % MbSums<1, NW>::SETS][0][n];
                tf_ldmatrix_x2(y0, y1, zone + chunk % D::RING * SLAB + mb_unit<U>((wn * NW + n) * 8 + (lane & 7), step * 2 + ((lane >> 3) & 1)));
                tf_mma_m16n8k16_f16_f32_compat(v[0], v[1], v[2], v[3], x0, x1, x2, x3, y0, y1, v[0], v[1], v[2], v[3]);
            }
        }
    });

    sum.finish();
    const int r0 = wm * 16 + (lane >> 2), c0 = wn * NW * 8 + (lane & 3) * 2;
    const int y0 = oy + r0 / TW, x0 = ox + r0 % TW, y1 = oy + (r0 + 8) / TW, x1 = ox + (r0 + 8) % TW;
    const bool good0 = y0 < p.Ho && x0 < p.Wo, good1 = y1 < p.Ho && x1 < p.Wo;
    const size_t to0 = good0 ? ((size_t)b * p.Ho + y0) * p.Wo + x0 : 0, to1 = good1 ? ((size_t)b * p.Ho + y1) * p.Wo + x1 : 0;
    // Writes the fragments v, whose first value belongs to channel c. In place when before == out: only this thread reads and writes these values.
    const auto store = [&](const float (*v)[4], int c) {
        constexpr int C = CO ? CO : CM;
        mb_with_residual<C / 8 / WN * 2>([&](int i) {
            return p.residual && (i & 1 ? good1 : good0) ? before + (i & 1 ? to1 : to0) * C + c + (i >> 1) * 8 : nullptr;
        }, [&](int i, float2 r) {
            if (!(i & 1 ? good1 : good0)) return;
            r.x += v[i >> 1][(i & 1) * 2]; r.y += v[i >> 1][(i & 1) * 2 + 1];
            if (MB_RELU) { r.x = fmaxf(r.x, 0.0f); r.y = fmaxf(r.y, 0.0f); }
            *reinterpret_cast<unsigned*>(out + (i & 1 ? to1 : to0) * C + c + (i >> 1) * 8) = tf_pack_f32x2_to_f16x2(r.x, r.y);
        });
    };
    mb_shift<NW, 2>(s3 + c0, b3 + c0, [&](int n) { return sum.v[0][0][n]; });
    #pragma unroll
    for (int n = 0; n < NW; ++n) {
        const int c = c0 + n * 8;
        float* v = sum.v[0][0][n];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = MB_RELU ? fmaxf(v[i], 0.0f) : mb_silu(v[i]);
        if (CO) {
            *reinterpret_cast<unsigned*>(mid + r0 * XU * 16 + c * 2) = tf_pack_f32x2_to_f16x2(v[0], v[1]);
            *reinterpret_cast<unsigned*>(mid + (r0 + 8) * XU * 16 + c * 2) = tf_pack_f32x2_to_f16x2(v[2], v[3]);
        }
    }
    if (!CO) store(sum.v[0][0], c0);
#if MB_CO
    // The projection. Its weights take the place of the tile of pixels.
    constexpr int SHEET = CO * U * 16, FIT = BEHIND / SHEET, DEPTH = TF_HAS_MMA_SM80 ? (FIT < 4 ? FIT : 4) : STAGES, NP = CO / 8 / WN;
    using E = MbDepth<DEPTH>;
    static_assert(FIT >= (TF_HAS_MMA_SM80 ? 2 : 1) && CO % (8 * WN) == 0 && CM % 16 == 0, "room for the weights of the projection");
    MbRows<U, 1, CO, THREADS> q[E::HOLD];
    MbSums<1, NP> top;
    top.clear();
    mb_pipeline<DEPTH>((CM / 8 + U - 1) / U, [&](int h, int chunk) {
        q[h].bring(tile + chunk % E::RING * SHEET, w1, CM, chunk * U * 8, [](int r) { return r; });
    }, [&](int h, int chunk) {
        q[h].land(tile + chunk % E::RING * SHEET);
    }, [&](int chunk) {
        #pragma unroll
        for (int step = 0; step < U / 2; ++step) {
            const int unit = chunk * U + step * 2;
            if (unit * 8 >= CM) break;
            unsigned a0, a1, a2, a3;
            tf_ldmatrix_x4(a0, a1, a2, a3, mid + (row * XU + unit + (lane >> 4)) * 16);
            #pragma unroll
            for (int n = 0; n < NP; ++n) {
                unsigned q0, q1;
                float* v = top.v[step % MbSums<1, NP>::SETS][0][n];
                tf_ldmatrix_x2(q0, q1, tile + chunk % E::RING * SHEET + mb_unit<U>((wn * NP + n) * 8 + (lane & 7), step * 2 + ((lane >> 3) & 1)));
                tf_mma_m16n8k16_f16_f32_compat(v[0], v[1], v[2], v[3], a0, a1, a2, a3, q0, q1, v[0], v[1], v[2], v[3]);
            }
        }
    });
    top.finish();
    const int c1 = wn * NP * 8 + (lane & 3) * 2;
    mb_shift<NP, 2>(s1 + c1, b1 + c1, [&](int n) { return top.v[0][0][n]; });
    store(top.v[0][0], c1);
#endif
}

#elif defined(MB_EXPAND)
// A block takes MB_N channels of the expansion for `rows` rows of one image: at most MB_WARPS * MB_MW * 16 pixels of its input.
struct MbExpand {
    int B, H, W, Ho, Wo, ph, pw, Ci, Cm, Cr, rows, parts;
};

extern "C" __global__ __launch_bounds__(MB_WARPS * 32, MB_PER_SM) void mb_expand(
    const __half* __restrict__ in, const __half* __restrict__ w1, const float* __restrict__ s1, const float* __restrict__ b1,
    const float* __restrict__ wd, const float* __restrict__ bd,  // depthwise weights [Cm, 9] with their BatchNorm
    const __half* __restrict__ wr, const float* __restrict__ br, const __half* __restrict__ we, const float* __restrict__ be,  // reduce, expand
    __half* __restrict__ out, __half* __restrict__ gates, float* __restrict__ squeezed, unsigned* __restrict__ done, MbExpand p)
{
    constexpr int N = MB_N, WARPS = MB_WARPS, MW = MB_MW, S = MB_S, U = MB_U, Q = MB_Q, ROWS = WARPS * MW * 16, NW = N / 8, STAGES = MB_STAGES;
    constexpr int MAX_UNITS = 8;  // p.Cr is at most 64
    constexpr int CHUNKS = MbDepth<STAGES>::RING * (ROWS + N) * U * Q * 16, WIDE = ROWS * N * 2, PAIRS = N / 2, WORKERS = WARPS * 32 / PAIRS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n0 = blockIdx.x * N, part = blockIdx.y, b = blockIdx.z;
    const int oy0 = part * p.rows, oy1 = oy0 + p.rows < p.Ho ? oy0 + p.rows : p.Ho;
    const int iy0 = oy0 * S - p.ph > 0 ? oy0 * S - p.ph : 0, iy1 = (oy1 - 1) * S - p.ph + 3 < p.H ? (oy1 - 1) * S - p.ph + 3 : p.H;
    const int pixels = (iy1 - iy0) * p.W, first = (b * p.H + iy0) * p.W;

    // What the later steps need comes along with the first chunk, so that nobody waits for it then: the depthwise weights and the slice of
    // the first matrix of squeeze-and-excite. The slice of the second one only has to be in L2 for the last block.
    float* const later = reinterpret_cast<float*>(mb_smem + (CHUNKS > WIDE ? CHUNKS : WIDE));  // [N, 9], [N], [Cr, N] halves, 16 bytes for nobody
    char* const reduce = reinterpret_cast<char*>(later + N * 10);
    const auto bring = [&](char* to, const void* from, int bytes) {
        for (int i = tid; i < bytes / 16; i += blockDim.x) tf_cp_async_16_zero(to + i * 16, static_cast<const char*>(from) + i * 16, true);
    };
    bring(reinterpret_cast<char*>(later), wd + n0 * 9, N * 36);
    bring(reinterpret_cast<char*>(later + N * 9), bd + n0, N * 4);
    for (int i = tid; i < p.Cr * N / 8; i += blockDim.x) {
        const int r = i / (N / 8), u = i % (N / 8);
        tf_cp_async_16_zero(reduce + i * 16, wr + (size_t)r * p.Cm + n0 + u * 8, true);
        tf_cp_async_16_zero(reduce + p.Cr * N * 2, we + (size_t)n0 * p.Cr + i * 8, true);
    }
    MbSums<MW, NW> sum;
    mb_product<U, Q, ROWS, N, WARPS * 32, STAGES>(sum, in, w1, p.Ci, warp * MW * 16, 0, [&](int r) { return r < pixels ? first + r : -1; },
                                                  [&](int r) { return n0 + r; }, MbNoGate());
    // The expanded pixels as [pixel, channel] in place of the operands.
    __half* const wide = reinterpret_cast<__half*>(mb_smem);
    #pragma unroll
    for (int n = 0; n < NW; ++n) {
        const int c = n * 8 + (lane & 3) * 2;
        const float2 s = *reinterpret_cast<const float2*>(s1 + n0 + c), o = *reinterpret_cast<const float2*>(b1 + n0 + c);
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            const int r = (warp * MW + m) * 16 + (lane >> 2);
            const float* v = sum.v[0][m][n];
            *reinterpret_cast<unsigned*>(wide + r * N + c) = tf_pack_f32x2_to_f16x2(mb_silu(fmaf(v[0], s.x, o.x)), mb_silu(fmaf(v[1], s.y, o.y)));
            *reinterpret_cast<unsigned*>(wide + (r + 8) * N + c) = tf_pack_f32x2_to_f16x2(mb_silu(fmaf(v[2], s.x, o.x)), mb_silu(fmaf(v[3], s.y, o.y)));
        }
    }
    float2 k[9];
    const int pair = tid % PAIRS, worker = tid / PAIRS;
    #pragma unroll
    for (int i = 0; i < 9; ++i) k[i] = make_float2(later[pair * 18 + i], later[pair * 18 + 9 + i]);
    const float2 shift = *reinterpret_cast<const float2*>(later + N * 9 + pair * 2);
    __syncthreads();

    // The depthwise convolution: a worker is PAIRS threads and walks along the rows, so two of three columns stay in registers.
    const auto column = [&](int y, int x, float2* v) {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int iy = y * S - p.ph + i;
            v[i] = (unsigned)iy < (unsigned)p.H && (unsigned)x < (unsigned)p.W ? mb_half2(wide + ((iy - iy0) * p.W + x) * N + pair * 2) : make_float2(0.0f, 0.0f);
        }
    };
    const int all = (oy1 - oy0) * p.Wo, begin = (int)((long long)all * worker / WORKERS), end = (int)((long long)all * (worker + 1) / WORKERS);
    float2 total = make_float2(0.0f, 0.0f), v[3][3];
    for (int i = begin; i < end; ++i) {
        const int y = oy0 + i / p.Wo, x = i % p.Wo;
        if (i == begin || x == 0) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) column(y, x * S - p.pw + j, v[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (j + S < 3) { v[j][0] = v[j + S][0]; v[j][1] = v[j + S][1]; v[j][2] = v[j + S][2]; }
                else column(y, x * S - p.pw + j, v[j]);
            }
        }
        float2 a = shift;
        #pragma unroll
        for (int j = 0; j < 9; ++j) { a.x = fmaf(v[j % 3][j / 3].x, k[j].x, a.x); a.y = fmaf(v[j % 3][j / 3].y, k[j].y, a.y); }
        a.x = mb_silu(a.x); a.y = mb_silu(a.y);
        total.x += a.x; total.y += a.y;
        *reinterpret_cast<unsigned*>(out + (((size_t)b * p.Ho + y) * p.Wo + x) * p.Cm + n0 + pair * 2) = tf_pack_f32x2_to_f16x2(a.x, a.y);
    }
    __syncthreads();

    // Squeeze: the sums of these channels, times their columns of the first matrix.
    float* const f = reinterpret_cast<float*>(mb_smem);
    reinterpret_cast<float2*>(f)[tid] = total;  // [worker, channel]
    __syncthreads();
    float* const mean = f + 1024;  // behind the 2 * 32 * MB_WARPS sums and the Cr * N / 8 products
    if (tid < N) {
        float a = 0.0f;
        #pragma unroll
        for (int i = 0; i < WORKERS; ++i) a += f[i * N + tid];
        mean[tid] = a / (float)(p.Ho * p.Wo);
    }
    __syncthreads();
    for (int i = tid; i < p.Cr * NW; i += blockDim.x) {
        const int r = i / NW, u = i % NW;
        const uint4 w = *reinterpret_cast<const uint4*>(reduce + i * 16);
        const float2 a = mb_half2(&w.x), c = mb_half2(&w.y), d = mb_half2(&w.z), e = mb_half2(&w.w);
        const float* m = mean + u * 8;
        f[i] = a.x * m[0] + a.y * m[1] + c.x * m[2] + c.y * m[3] + d.x * m[4] + d.y * m[5] + e.x * m[6] + e.y * m[7];
    }
    __syncthreads();
    const int groups = p.Cm / N * p.parts;
    float* const mine = squeezed + (size_t)b * groups * p.Cr;
    if (tid < p.Cr) {
        float a = 0.0f;
        #pragma unroll
        for (int i = 0; i < NW; ++i) a += f[tid * NW + i];
        mine[(part * (p.Cm / N) + blockIdx.x) * p.Cr + tid] = a;
    }
    int* const last = reinterpret_cast<int*>(mb_smem);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        *last = atomicAdd(done + b, 1u) + 1 == (unsigned)groups;
        if (*last) done[b] = 0;
        __threadfence();
    }
    __syncthreads();
    if (!*last) return;
    __syncthreads();

    // The last block of the image: the sums of all blocks, SiLU, the second matrix, sigmoid.
    const int quads = p.Cr / 4, copies = WARPS * 32 / quads;  // each of the `quads` groups of four sums has this many threads
    if (tid < copies * quads) {
        const int r = tid % quads;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid / quads; i < groups; i += copies * 4) {
            float4 v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = i + j * copies < groups ? mb_fresh(mine + (i + j * copies) * p.Cr + r * 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { a.x += v[j].x; a.y += v[j].y; a.z += v[j].z; a.w += v[j].w; }
        }
        reinterpret_cast<float4*>(f)[tid] = a;
    }
    __syncthreads();
    float* const hidden = f + WARPS * 32 * 4;
    if (tid < p.Cr) {
        float a = br[tid];
        for (int i = 0; i < copies; ++i) a += f[i * quads * 4 + tid];
        hidden[tid] = mb_silu(a);
    }
    __syncthreads();
    // Two channels at once, since most of the time goes into waiting for the matrix.
    const int units = p.Cr / 8;
    for (int c = tid; c < p.Cm; c += blockDim.x * 2) {
        const bool both = c + (int)blockDim.x < p.Cm;
        uint4 w[2][MAX_UNITS];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < MAX_UNITS; ++i)
                w[j][i] = i < units && (!j || both) ? reinterpret_cast<const uint4*>(we + (size_t)(c + j * blockDim.x) * p.Cr)[i] : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (j && !both) break;
            float a = be[c + j * blockDim.x];
            #pragma unroll
            for (int i = 0; i < MAX_UNITS; ++i) {
                if (i >= units) break;
                const float* h = hidden + i * 8;
                const float2 q0 = mb_half2(&w[j][i].x), q1 = mb_half2(&w[j][i].y), q2 = mb_half2(&w[j][i].z), q3 = mb_half2(&w[j][i].w);
                a += q0.x * h[0] + q0.y * h[1] + q1.x * h[2] + q1.y * h[3] + q2.x * h[4] + q2.y * h[5] + q3.x * h[6] + q3.y * h[7];
            }
            gates[(size_t)b * p.Cm + c + j * blockDim.x] = __float2half(mb_sigmoid(a));
        }
    }
}

#elif defined(MB_PROJECT)
// A block makes MB_M16 * 16 pixels of one image times MB_N8 * 8 channels.
struct MbProject {
    int B, HW, Cm, Co, residual;
};

extern "C" __global__ __launch_bounds__(MB_WM * MB_WN * 32, MB_PER_SM) void mb_project(
    const __half* __restrict__ in, const __half* __restrict__ gates, const __half* __restrict__ w, const float* __restrict__ s1,
    const float* __restrict__ b1, const __half* before, __half* out, MbProject p)
{
    constexpr int M = MB_M16 * 16, N = MB_N8 * 8, WM = MB_WM, WN = MB_WN, MW = MB_M16 / WM, NW = MB_N8 / WN, STAGES = MB_STAGES, U = MB_U, Q = MB_Q;
    constexpr int STAGE = (M + N) * U * Q * 16;
    static_assert(MB_M16 % WM == 0 && MB_N8 % WN == 0, "whole fragments for every warp");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wn = warp % WN, wm = warp / WN;
    const int n0 = blockIdx.x * N, m0 = blockIdx.y * M, b = blockIdx.z;
    const size_t image = (size_t)b * p.HW;
    char* const gate = mb_smem + MbDepth<STAGES>::RING * STAGE;

    for (int i = tid; i < p.Cm / 8; i += blockDim.x) tf_cp_async_16_zero(gate + i * 16, gates + (size_t)b * p.Cm + i * 8, true);
    MbSums<MW, NW> sum;
    mb_product<U, Q, M, N, WM * WN * 32, STAGES>(sum, in + image * p.Cm, w, p.Cm, wm * MW * 16, wn * NW * 8, [&](int r) { return m0 + r < p.HW ? m0 + r : -1; },
                                                 [&](int r) { return n0 + r < p.Co ? n0 + r : -1; }, [&](int chunk, int step, unsigned* x) {
        const unsigned* const g = reinterpret_cast<const unsigned*>(gate) + chunk * 4 * U * Q + (lane & 3) + step * 8;
        const unsigned g0 = g[0], g1 = g[4];
        const auto times = [](unsigned& a, unsigned c) {
            const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&c));
            a = *reinterpret_cast<const unsigned*>(&r);
        };
        times(x[0], g0); times(x[1], g0); times(x[2], g1); times(x[3], g1);
    });
    const int c = n0 + wn * NW * 8 + (lane & 3) * 2, r = m0 + wm * MW * 16 + (lane >> 2);
    #pragma unroll
    for (int m = 0; m < MW; ++m) mb_shift<NW, 2>(s1 + c, b1 + c, [&](int n) { return sum.v[0][m][n]; });
    const auto at = [&](int i) { return (image + r + i % (MW * 2) * 8) * p.Co + c + i / (MW * 2) * 8; };
    mb_with_residual<NW * MW * 2>([&](int i) { return p.residual && r + i % (MW * 2) * 8 < p.HW ? before + at(i) : nullptr; }, [&](int i, float2 q) {
        const int m = i % (MW * 2);
        if (r + m * 8 >= p.HW) return;
        const float* const v = sum.v[0][m >> 1][i / (MW * 2)] + (m & 1) * 2;
        *reinterpret_cast<unsigned*>(out + at(i)) = tf_pack_f32x2_to_f16x2(v[0] + q.x, v[1] + q.y);
    });
}

#elif defined(MB_HEAD)
// A block makes MB_N channels of one image, at most MB_WARPS * MB_MW * 16 pixels, and writes their mean.
struct MbHead {
    int B, HW, Ci, Co;
};

extern "C" __global__ __launch_bounds__(MB_WARPS * 32, MB_PER_SM) void mb_head(
    const __half* __restrict__ in, const __half* __restrict__ w, const float* __restrict__ s1, const float* __restrict__ b1,
    __half* __restrict__ out, MbHead p)
{
    constexpr int N = MB_N, WARPS = MB_WARPS, MW = MB_MW, ROWS = WARPS * MW * 16, NW = N / 8, STAGES = MB_STAGES, U = MB_U, Q = MB_Q;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n0 = blockIdx.x * N, b = blockIdx.y;
    MbSums<MW, NW> sum;
    mb_product<U, Q, ROWS, N, WARPS * 32, STAGES>(sum, in + (size_t)b * p.HW * p.Ci, w, p.Ci, warp * MW * 16, 0, [&](int r) { return r < p.HW ? r : -1; },
                                                  [&](int r) { return n0 + r; }, MbNoGate());
    float* const f = reinterpret_cast<float*>(mb_smem);  // [warp, channel]
    #pragma unroll
    for (int n = 0; n < NW; ++n) {
        const int c = n * 8 + (lane & 3) * 2;
        const float2 s = *reinterpret_cast<const float2*>(s1 + n0 + c), o = *reinterpret_cast<const float2*>(b1 + n0 + c);
        float x = 0.0f, y = 0.0f;
        #pragma unroll
        for (int i = 0; i < MW * 2; ++i) {
            if ((warp * MW * 2 + i) * 8 + (lane >> 2) >= p.HW) continue;
            const float* v = sum.v[0][i >> 1][n] + (i & 1) * 2;
            x += mb_silu(fmaf(v[0], s.x, o.x)); y += mb_silu(fmaf(v[1], s.y, o.y));
        }
        #pragma unroll
        for (int j = 16; j >= 4; j >>= 1) { x += __shfl_down_sync(0xffffffffu, x, j); y += __shfl_down_sync(0xffffffffu, y, j); }
        if (lane < 4) { f[warp * N + c] = x; f[warp * N + c + 1] = y; }
    }
    __syncthreads();
    if (tid < N) {
        float a = 0.0f;
        #pragma unroll
        for (int i = 0; i < WARPS; ++i) a += f[i * N + tid];
        out[(size_t)b * p.Co + n0 + tid] = __float2half(a / (float)p.HW);
    }
}
#endif
