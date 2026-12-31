// SPDX-License-Identifier: MIT
// C[M, N] = A[M, K] * W[N, K]^T with FP16 operands and FP32 sums, written for few joules per operation on Turing (sm_75).
//
// A Tesla T4 runs a large product at its power limit, far below its top clock. There the product that needs less energy is the
// faster one, and most of the energy that can be saved goes into DRAM:
//   - A matrix that one product writes and the next one reads may use the blocked layout below. A block then takes whole pieces
//     of 4 KB from DRAM and not 64 bytes from each of 256 rows.
//   - W is read tile after tile by all rows. A large W runs in parts that fit in L2 (Args::group), and neighbouring tiles of rows
//     start their walk over K at different places (Args::turn), so that every piece of W is used again before it leaves L2.
//   - Every sum stays in a register. A warp owns 64 x 64 values of C, a block 256 rows x 128 columns, one block per core.
//   - Operands go from the L1 cache straight into the registers that mma reads: no shared memory, no barrier, no move. W is the
//     16-row operand of mma and is packed ahead of time: one load of 16 bytes holds the register pairs of two steps. A lane loads
//     8 neighbours of a row of A and uses two of them per step. The k of one step are therefore not neighbours. Both operands
//     agree on them, so the sum is the same.
//   - The packing also permutes the columns inside a warp tile, so that a lane ends up with 8 neighbours of a row of C.
//
// Blocked layout of a matrix [M, K], M padded to a multiple of 256: tiles of 64 rows, in them chunks of 32 columns, in them the
// rows one after the other. Byte of (m, k) = (m / 64) * 128 K + (k / 32) * 4096 + (m % 64) * 64 + (k % 32) * 2.
//
// tf_cuda_lean_gemm.h compiles one module per K (TF_LEAN_K), and another one per K for the kernels with a row count (TF_LEAN_CUT).
#pragma once
#ifndef TF_CUDA_LEAN_GEMM_CUH
#define TF_CUDA_LEAN_GEMM_CUH

#include <cuda_fp16.h>

#ifndef TF_LEAN_K
#error "TF_LEAN_K is the K of the product"
#endif
#ifndef TF_LEAN_ACT
#define TF_LEAN_ACT 0  // the activation of the kernels named gelu: 0 exact GELU, 1 x * sigmoid(1.702 x) as in CLIP
#endif

namespace tflean {

constexpr int K = TF_LEAN_K, CHUNKS = K / 32;
constexpr int WJ = 8, WI = 4;          // mma tiles of a warp: 8 of 8 rows, 4 of 16 columns
constexpr int BMW = 4, BNW = 2;        // warps of a block
constexpr int BM = 64 * BMW, BN = 64 * BNW;
static_assert(K % 32 == 0, "tflean: K is a multiple of 32");

struct Args {
    const char* A;
    const char* W;      // packed by tf_lean_pack
    char* C;
    const float* bias;  // [N], or null in the kernels without activation
    int M, N;
    int group;          // tiles of N that run through all rows before the next ones
    int turn;           // tile r of the rows starts at chunk (r % turn) / turn of K and wraps around
};

__device__ __forceinline__ void mma(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
}

#if __CUDA_ARCH__ >= 800
// The steps s and s + 1 of the chunk that v and a hold, in one instruction
__device__ __forceinline__ void mma_two(float* d, uint4 v, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(b0), "r"(b1));
}
#endif

// One chunk of K: W tiles b times the row groups a
template <int GROUPS>
__device__ __forceinline__ void multiply(float (&acc)[WI][WJ][4], const uint4 (&a)[GROUPS], const uint4 (&b)[WI][2]) {
#if __CUDA_ARCH__ >= 800
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int i = 0; i < WI; ++i)
#pragma unroll
            for (int j = 0; j < GROUPS; ++j) mma_two(acc[i][j], b[i][s], s ? a[j].z : a[j].x, s ? a[j].w : a[j].y);
#else
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < WI; ++i) {
            const uint4 v = b[i][s >> 1];
#pragma unroll
            for (int j = 0; j < GROUPS; ++j)
                mma(acc[i][j], (s & 1) ? v.z : v.x, (s & 1) ? v.w : v.y, s == 0 ? a[j].x : s == 1 ? a[j].y : s == 2 ? a[j].z : a[j].w);
        }
#endif
}

// Exact GELU through the erf approximation 7.1.26 of Abramowitz and Stegun, as in the engines' own GELU kernels.
__device__ __forceinline__ float gelu(float x) {
    float r, e;
#if TF_LEAN_ACT == 1
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-2.4554669595930157f * x));  // 1.702 / ln 2
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return x * r;
#else
    const float a = fabsf(x * 0.7071067811865475244f);
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaf(a, 0.3275911f, 1.0f)));
    const float p = r * fmaf(r, fmaf(r, fmaf(r, fmaf(r, 1.061405429f, -1.453152027f), 1.421413741f), -0.284496736f), 0.254829592f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * a * a));
    const float q = p * e;
    return 0.5f * x * (x < 0.0f ? q : 2.0f - q);
#endif
}

__device__ __forceinline__ float silu(float x) {
    float r, e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * x));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return x * r;
}

enum { TO_F16, TO_F16_GELU, ADD_F32, TO_F16_RELU, TO_F16_SILU };

template <int OUT, bool BLOCKED_A, bool BLOCKED_C>
__device__ __forceinline__ void product(const Args& p) {
    static_assert(!(OUT == ADD_F32 && BLOCKED_C), "tflean: only FP16 results are blocked");
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, w = threadIdx.x >> 5, wn = w % BNW, wm = w / BNW;
    const int rows = (p.M + BM - 1) / BM, cols = p.N / BN;
    const int part = blockIdx.x / (rows * p.group), at = blockIdx.x - part * rows * p.group;
    const int wide = min(p.group, cols - part * p.group), tm = at / wide, tn = part * p.group + at % wide;
    // A blocked matrix has room for whole tiles. Without one, the last tile ends at row M and repeats rows of the tile before it.
    const int row = ((BLOCKED_A || BLOCKED_C) ? tm * BM : min(tm * BM, p.M - BM)) + wm * 64;
    constexpr int NEXT_ROWS = BLOCKED_A ? 512 : 16 * K, NEXT_CHUNK = BLOCKED_A ? 4096 : 64;
    const char* pa = BLOCKED_A ? p.A + (size_t)(row >> 6) * 128 * K + lane * 16 : p.A + ((size_t)(row + g) * K + t * 8) * 2;
    const char* pw = p.W + (size_t)(tn * BNW + wn) * CHUNKS * 4096 + lane * 16;
    const int start = (tm % p.turn) * CHUNKS / p.turn;
    pa += start * NEXT_CHUNK;
    pw += start * 4096;
    float acc[WI][WJ][4];
#pragma unroll
    for (int i = 0; i < WI; ++i)
#pragma unroll
        for (int j = 0; j < WJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll 1
    for (int side = 0; side < 2; ++side) {
#pragma unroll 1
        for (int c = side ? start : CHUNKS - start; c > 0; --c) {
            uint4 a[WJ], b[WI][2];
#pragma unroll
            for (int i = 0; i < 2 * WI; ++i) b[i >> 1][i & 1] = *reinterpret_cast<const uint4*>(pw + i * 512);
#pragma unroll
            for (int j = 0; j < WJ; ++j) a[j] = *reinterpret_cast<const uint4*>(pa + j * NEXT_ROWS);
            pa += NEXT_CHUNK;
            pw += 4096;
            multiply<WJ>(acc, a, b);
        }
        pa -= CHUNKS * NEXT_CHUNK;
        pw -= CHUNKS * 4096;
    }
    // A lane holds the rows 8j + 2t + e (e = 0, 1) and the columns 8g + 2i + h of its warp tile: acc[i][j][2h + e].
    const int c0 = (tn * BNW + wn) * 64 + g * 8;
    float bias[8];
    if constexpr (OUT != ADD_F32) {
#pragma unroll
        for (int x = 0; x < 8; x += 4) {
            const float4 v = p.bias ? *reinterpret_cast<const float4*>(p.bias + c0 + x) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            bias[x] = v.x; bias[x + 1] = v.y; bias[x + 2] = v.z; bias[x + 3] = v.w;
        }
    }
#pragma unroll
    for (int j = 0; j < WJ; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int m = row + 8 * j + 2 * t + e;
            float v[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                v[x] = acc[x >> 1][j][2 * (x & 1) + e];
                if constexpr (OUT != ADD_F32) v[x] += bias[x];
                if constexpr (OUT == TO_F16_GELU) v[x] = gelu(v[x]);
            }
            if (!BLOCKED_C && (m >= p.M || m < tm * BM)) continue;  // the tile before this one has written the rows below tm * BM
            if constexpr (OUT == ADD_F32) {
                float4* o = reinterpret_cast<float4*>(reinterpret_cast<float*>(p.C) + (size_t)m * p.N + c0);
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const float4 u = o[x];
                    o[x] = make_float4(u.x + v[4 * x], u.y + v[4 * x + 1], u.z + v[4 * x + 2], u.w + v[4 * x + 3]);
                }
            } else {
                unsigned h[4];
#pragma unroll
                for (int y = 0; y < 4; ++y) {
                    const half2 z = __floats2half2_rn(v[2 * y], v[2 * y + 1]);
                    h[y] = *reinterpret_cast<const unsigned*>(&z);
                }
                char* o = BLOCKED_C ? p.C + (size_t)(row >> 6) * 128 * p.N + (c0 >> 5) * 4096 + j * 512 + ((2 * t + e) * 4 + (g & 3)) * 16
                                    : p.C + ((size_t)m * p.N + c0) * 2;
                *reinterpret_cast<uint4*>(o) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
}

// The same product for a few to some thousand rows, where all blocks run at once and none has a second one to follow:
//   - Only the rows up to *rows are computed, in tiles of 64. A captured graph can then serve every M up to the one it was
//     captured for, without the products of the rows that are not there.
//   - Warp tiles are dealt to blocks one after the other, from the row count that is there, so that every block but the last is full:
//     in bands of `band` tiles of rows, in them `side` tiles of columns next to each other, in those row after row.
//   - A tile may be shared by `parts` warps that take a part of K each. That evens out the work of the cores when there are few
//     tiles. At the end these warps fold their sums through shared memory: in each of log2(parts) rounds two warps swap halves
//     of what they hold, so that each ends up with its share of finished sums.
//   - The last tile of rows goes on in steps of 16 rows and not of 64: a short input has few tiles, and that one is often half empty.
// Blocked matrices are padded to 64 rows here, and a matrix A in rows has room for as many.
struct CutArgs {
    const char* A;
    const char* W;
    char* C;
    const float* bias;  // [N] or null
    const int* rows;    // M, read on the card. Null: M
    int M, N;
    int band, side, parts;
};

// Two warps of a tile swap halves of their sums. Both halves end up in the places [0, HALF) of j, `base` counts the first row.
template <int HALF>
__device__ __forceinline__ void fold(float (&acc)[WI][WJ][4], float* shared, int bit, int& base) {
    constexpr int STEP = HALF < 2 ? HALF : 2, VALUES = STEP * WI * 4;  // at most 32 values of a lane at a time: 4 KB for a warp
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool upper = (w >> bit) & 1;
    float *mine = shared + w * 1024 + lane, *other = shared + (w ^ (1 << bit)) * 1024 + lane;
#pragma unroll
    for (int from = 0; from < HALF; from += STEP) {
#pragma unroll
        for (int y = 0; y < VALUES; ++y) {
            const int j = from + y / (WI * 4), i = y / 4 % WI, x = y & 3;
            const float low = acc[i][j][x], high = acc[i][j + HALF][x];
            mine[y * 32] = upper ? low : high;
            acc[i][j][x] = upper ? high : low;
        }
        __syncthreads();
#pragma unroll
        for (int y = 0; y < VALUES; ++y) acc[y / 4 % WI][from + y / (WI * 4)][y & 3] += other[y * 32];
        __syncthreads();
    }
    if (upper) base += HALF;
}

// Chunks [first, last) of K for the first 8 * GROUPS rows of a warp tile.
template <int GROUPS, bool BLOCKED_A>
__device__ __forceinline__ void walk(float (&acc)[WI][WJ][4], const char* chunk_a, const char* chunk_w, int first, int last) {
    constexpr int NEXT_ROWS = BLOCKED_A ? 512 : 16 * K, NEXT_CHUNK = BLOCKED_A ? 4096 : 64;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int c = first; c < last; ++c) {
        const char *pa = chunk_a + (BLOCKED_A ? lane * 16 : (g * K + t * 8) * 2), *pw = chunk_w + lane * 16;
        uint4 a[GROUPS], b[WI][2];
#pragma unroll
        for (int i = 0; i < 2 * WI; ++i) b[i >> 1][i & 1] = *reinterpret_cast<const uint4*>(pw + i * 512);
#pragma unroll
        for (int j = 0; j < GROUPS; ++j) a[j] = *reinterpret_cast<const uint4*>(pa + j * NEXT_ROWS);
        chunk_a += NEXT_CHUNK;
        chunk_w += 4096;
        multiply<GROUPS>(acc, a, b);
    }
}

template <int OUT, bool BLOCKED_A, bool BLOCKED_C>
__device__ __forceinline__ void cut_product(const CutArgs& p) {
    extern __shared__ float shared[];
    const int M = p.rows ? *p.rows : p.M;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, w = threadIdx.x >> 5, part = w % p.parts;
    const int high = (M + 63) / 64, cols = p.N / 64;
    const int tile = blockIdx.x * (blockDim.x / 32 / p.parts) + w / p.parts;
    if ((int)(blockIdx.x * (blockDim.x / 32 / p.parts)) >= high * cols) return;
    const bool there = tile < high * cols;
    const int safe_tile = there ? tile : 0;
    const int above = safe_tile / (p.band * cols) * p.band, inside = safe_tile - above * cols, strip = min(p.band, high - above) * p.side;
    const int tm = above + inside % strip / p.side, tn = inside / strip * p.side + inside % strip % p.side, row = tm * 64;
    float acc[WI][WJ][4];
#pragma unroll
    for (int i = 0; i < WI; ++i)
#pragma unroll
        for (int j = 0; j < WJ; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    if (there) {
        const int first = CHUNKS * part / p.parts, last = CHUNKS * (part + 1) / p.parts, left = M - row;
        const char* chunk_a = p.A + (BLOCKED_A ? (size_t)tm * 128 * K + first * 4096 : ((size_t)row * K + first * 32) * 2);
        const char* chunk_w = p.W + ((size_t)tn * CHUNKS + first) * 4096;
        if (left > 48) walk<8, BLOCKED_A>(acc, chunk_a, chunk_w, first, last);
        else if (left > 32) walk<6, BLOCKED_A>(acc, chunk_a, chunk_w, first, last);
        else if (left > 16) walk<4, BLOCKED_A>(acc, chunk_a, chunk_w, first, last);
        else walk<2, BLOCKED_A>(acc, chunk_a, chunk_w, first, last);
    }
    int base = 0;  // the first of the eight groups of 8 rows whose sums this warp holds
    if (p.parts > 1) fold<4>(acc, shared, 0, base);
    if (p.parts > 2) fold<2>(acc, shared, 1, base);
    if (p.parts > 4) fold<1>(acc, shared, 2, base);
    if (!there) return;
    // As in product(): a lane holds the rows 8j + 2t + e and the columns 8g + 2i + h of the warp tile.
    const int c0 = tn * 64 + g * 8;
    float bias[8];
#pragma unroll
    for (int x = 0; x < 8; x += 4) {
        const float4 v = p.bias ? *reinterpret_cast<const float4*>(p.bias + c0 + x) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bias[x] = v.x; bias[x + 1] = v.y; bias[x + 2] = v.z; bias[x + 3] = v.w;
    }
#pragma unroll
    for (int held = 0; held < WJ; ++held) {
        if (held >= WJ / p.parts) break;
        const int j = base + held;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int m = row + 8 * j + 2 * t + e;
            if (m >= M) continue;
            float v[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                v[x] = acc[x >> 1][held][2 * (x & 1) + e] + bias[x];
                if constexpr (OUT == TO_F16_GELU) v[x] = gelu(v[x]);
                if constexpr (OUT == TO_F16_RELU) v[x] = fmaxf(v[x], 0.0f);
                if constexpr (OUT == TO_F16_SILU) v[x] = silu(v[x]);
            }
            if constexpr (OUT == ADD_F32) {
                float4* o = reinterpret_cast<float4*>(reinterpret_cast<float*>(p.C) + (size_t)m * p.N + c0);
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const float4 u = o[x];
                    o[x] = make_float4(u.x + v[4 * x], u.y + v[4 * x + 1], u.z + v[4 * x + 2], u.w + v[4 * x + 3]);
                }
            } else {
                unsigned h[4];
#pragma unroll
                for (int y = 0; y < 4; ++y) {
                    const half2 z = __floats2half2_rn(v[2 * y], v[2 * y + 1]);
                    h[y] = *reinterpret_cast<const unsigned*>(&z);
                }
                char* o = BLOCKED_C ? p.C + (size_t)tm * 128 * p.N + (c0 >> 5) * 4096 + j * 512 + ((2 * t + e) * 4 + (g & 3)) * 16
                                    : p.C + ((size_t)m * p.N + c0) * 2;
                *reinterpret_cast<uint4*>(o) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
    }
}

#if __CUDA_ARCH__ >= 800
// The same product for cards from Ampere on, where L2 holds the matrices of a layer and the time of a product at the power limit is lost in two
// places: in cores that wait for the slowest one, and in the way from L2 to the cores. One block runs per core and takes the same
// share of the work, whatever M and N are:
//   - C is cut into strips of 64 * wide columns, and the strips are laid one after the other into one long ribbon of rows. Each team of
//     `wide` warps gets an equal piece of the ribbon, in steps of 8 rows. The teams of a block follow each other, so they read the same W.
//     `wide` makes the part of C that a core holds as square as it can be, which is when it reads least from L2 for each sum.
//   - A team walks over K with up to EVEN_GROUPS * 8 rows at a time. All sums stay in registers and fill them: the more of C a core
//     holds, the less often it reads A and W.
// A blocked matrix has tiles of 8 rows here: byte of (m, k) = (m / 8) * 16 K + (k / 32) * 512 + (m % 8) * 64 + (k % 32) * 2.
constexpr int EVEN_GROUPS = 10;

struct EvenArgs {
    const char* A;
    const char* W;
    char* C;
    const float* bias;  // [N] or null
    const int* rows;    // rows of the whole matrix, read on the card. Null: M more than `skip`
    int M, N;
    int skip;           // rows of the whole matrix before the first one here
};

// Rows [8 first, 8 (first + GROUPS)) and the 64 columns of tile tn.
template <int GROUPS, int OUT, bool BLOCKED_A, bool BLOCKED_C>
__device__ __forceinline__ void even_piece(const EvenArgs& p, int M, int first, int tn) {
    constexpr int NEXT_CHUNK = BLOCKED_A ? 512 : 64;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const char* pa = p.A + (size_t)first * 16 * K + (BLOCKED_A ? lane * 16 : (g * K + t * 8) * 2);
    const char* pw = p.W + (size_t)tn * CHUNKS * 4096 + lane * 16;
    float acc[WI][GROUPS][4];
#pragma unroll
    for (int i = 0; i < WI; ++i)
#pragma unroll
        for (int j = 0; j < GROUPS; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    // While few sums leave registers free, the operands of the next chunks are on their way during the products of this one.
    constexpr int WISH = GROUPS <= 2 ? 2 : 1, DEEP = CHUNKS % WISH == 0 ? WISH : 1;
    uint4 a[DEEP][GROUPS], b[DEEP][WI][2];
    const auto load = [&](int d) {
#pragma unroll
        for (int i = 0; i < 2 * WI; ++i) b[d][i >> 1][i & 1] = *reinterpret_cast<const uint4*>(pw + d * 4096 + i * 512);
#pragma unroll
        for (int j = 0; j < GROUPS; ++j) a[d][j] = *reinterpret_cast<const uint4*>(pa + d * NEXT_CHUNK + j * 16 * K);
    };
    if (DEEP > 1)
#pragma unroll
        for (int d = 0; d < DEEP; ++d) load(d);
#pragma unroll 1
    for (int c = 0; c < CHUNKS; c += DEEP) {
        if (DEEP == 1) load(0);
        pa += DEEP * NEXT_CHUNK;
        pw += DEEP * 4096;
#pragma unroll
        for (int d = 0; d < DEEP; ++d) {
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < WI; ++i)
#pragma unroll
                    for (int j = 0; j < GROUPS; ++j) mma_two(acc[i][j], b[d][i][s], s ? a[d][j].z : a[d][j].x, s ? a[d][j].w : a[d][j].y);
            if (DEEP > 1 && c + DEEP < CHUNKS) load(d);
        }
    }
    // As in product(): a lane holds the rows 8j + 2t + e and the columns 8g + 2i + h of the warp tile.
    const int c0 = tn * 64 + g * 8;
    float bias[8];
#pragma unroll
    for (int x = 0; x < 8; x += 4) {
        const float4 v = p.bias ? *reinterpret_cast<const float4*>(p.bias + c0 + x) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bias[x] = v.x; bias[x + 1] = v.y; bias[x + 2] = v.z; bias[x + 3] = v.w;
    }
#pragma unroll
    for (int j = 0; j < GROUPS; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int m = 8 * (first + j) + 2 * t + e;
            if (m >= M) continue;
            float v[8];
#pragma unroll
            for (int x = 0; x < 8; ++x) {
                v[x] = acc[x >> 1][j][2 * (x & 1) + e] + bias[x];
                if constexpr (OUT == TO_F16_GELU) v[x] = gelu(v[x]);
                if constexpr (OUT == TO_F16_RELU) v[x] = fmaxf(v[x], 0.0f);
                if constexpr (OUT == TO_F16_SILU) v[x] = silu(v[x]);
            }
            if constexpr (OUT == ADD_F32) {
                float4* o = reinterpret_cast<float4*>(reinterpret_cast<float*>(p.C) + (size_t)m * p.N + c0);
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    const float4 u = o[x];
                    o[x] = make_float4(u.x + v[4 * x], u.y + v[4 * x + 1], u.z + v[4 * x + 2], u.w + v[4 * x + 3]);
                }
            } else {
                unsigned h[4];
#pragma unroll
                for (int y = 0; y < 4; ++y) {
                    const half2 z = __floats2half2_rn(v[2 * y], v[2 * y + 1]);
                    h[y] = *reinterpret_cast<const unsigned*>(&z);
                }
                char* o = BLOCKED_C ? p.C + (size_t)(first + j) * 16 * p.N + (c0 >> 5) * 512 + ((2 * t + e) * 4 + (g & 3)) * 16
                                    : p.C + ((size_t)m * p.N + c0) * 2;
                *reinterpret_cast<uint4*>(o) = make_uint4(h[0], h[1], h[2], h[3]);
            }
        }
}

template <int OUT, bool BLOCKED_A, bool BLOCKED_C>
__device__ __forceinline__ void even_product(const EvenArgs& p) {
    constexpr int WARPS = 8, MOST = WARPS * 64 * 8 * EVEN_GROUPS;
    const int M = p.rows ? min(max(*p.rows - p.skip, 0), p.M) : p.M, groups = (M + 7) / 8;
    int held = (int)((long long)groups * 8 * p.N / gridDim.x);  // values of C for each core, and then for a walk over K
    held /= max((held + MOST - 1) / MOST, 1);
    const int wide = held > 32768 && p.N % 256 == 0 ? 4 : held > 8192 && p.N % 128 == 0 ? 2 : 1;
    const int w = threadIdx.x >> 5, team = blockIdx.x * (WARPS / wide) + w / wide, wn = w % wide, teams = gridDim.x * (WARPS / wide);
    const long long all = (long long)groups * (p.N / 64 / wide);
    int at = (int)(all * team / teams);
    const int end = (int)(all * (team + 1) / teams);
#pragma unroll 1
    while (at < end) {
        const int strip = at / groups, first = at - strip * groups, left = min(end - at, groups - first);
        const int rounds = (left + EVEN_GROUPS - 1) / EVEN_GROUPS, take = (left + rounds - 1) / rounds, tn = strip * wide + wn;
        switch (take) {
#define TF_LEAN_PIECE(n) case n: even_piece<n, OUT, BLOCKED_A, BLOCKED_C>(p, M, first, tn); break;
            TF_LEAN_PIECE(1) TF_LEAN_PIECE(2) TF_LEAN_PIECE(3) TF_LEAN_PIECE(4) TF_LEAN_PIECE(5)
            TF_LEAN_PIECE(6) TF_LEAN_PIECE(7) TF_LEAN_PIECE(8) TF_LEAN_PIECE(9) TF_LEAN_PIECE(10)
#undef TF_LEAN_PIECE
        }
        at += take;
    }
}
#endif

}  // namespace tflean

// Column n = 64 it + 8g + 2i + h of W and k = 32c + 8t + 2s + e go to
//   [warp tile it][chunk c][i][s / 2][lane 4g + t][word 2 * (s % 2) + h][e].
extern "C" __global__ void tf_lean_pack(const unsigned short* W, unsigned* packed, int N) {
    using namespace tflean;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, all = N / 64 * CHUNKS;
    for (int x = blockIdx.x; x < all; x += gridDim.x) {
        const int it = x / CHUNKS, c = x % CHUNKS;
        for (int iq = 0; iq < 2 * WI; ++iq) {
            unsigned* o = packed + ((size_t)x * 2 * WI + iq) * 128 + lane * 4;
            for (int z = 0; z < 4; ++z) {
                const unsigned short* w = W + (size_t)(it * 64 + g * 8 + 2 * (iq >> 1) + (z & 1)) * K + c * 32 + t * 8 + 2 * (2 * (iq & 1) + (z >> 1));
                o[z] = w[0] | ((unsigned)w[1] << 16);
            }
        }
    }
}

// The last letters say which matrix is blocked: r for rows (not blocked) or b, first A, then C.
#ifdef TF_LEAN_CUT  // the kernels of cut_product instead of those of product
#define TF_LEAN_CUT_KERNEL(name, OUT, A, C) \
    extern "C" __global__ void __launch_bounds__(256) name(tflean::CutArgs p) { tflean::cut_product<tflean::OUT, A, C>(p); }
TF_LEAN_CUT_KERNEL(tf_lean_cut_f16_rr, TO_F16, false, false)
TF_LEAN_CUT_KERNEL(tf_lean_cut_f16_br, TO_F16, true, false)
TF_LEAN_CUT_KERNEL(tf_lean_cut_gelu_f16_rb, TO_F16_GELU, false, true)
TF_LEAN_CUT_KERNEL(tf_lean_cut_relu_f16_rb, TO_F16_RELU, false, true)
TF_LEAN_CUT_KERNEL(tf_lean_cut_silu_f16_rb, TO_F16_SILU, false, true)
TF_LEAN_CUT_KERNEL(tf_lean_cut_add_f32_rr, ADD_F32, false, false)
TF_LEAN_CUT_KERNEL(tf_lean_cut_add_f32_br, ADD_F32, true, false)
#elif defined(TF_LEAN_EVEN)  // the kernels of even_product
#define TF_LEAN_EVEN_KERNEL(name, OUT, A, C) \
    extern "C" __global__ void __launch_bounds__(256, 1) name(tflean::EvenArgs p) { tflean::even_product<tflean::OUT, A, C>(p); }
TF_LEAN_EVEN_KERNEL(tf_lean_even_f16_rr, TO_F16, false, false)
TF_LEAN_EVEN_KERNEL(tf_lean_even_f16_br, TO_F16, true, false)
TF_LEAN_EVEN_KERNEL(tf_lean_even_gelu_f16_rr, TO_F16_GELU, false, false)
TF_LEAN_EVEN_KERNEL(tf_lean_even_gelu_f16_rb, TO_F16_GELU, false, true)
TF_LEAN_EVEN_KERNEL(tf_lean_even_add_f32_rr, ADD_F32, false, false)
TF_LEAN_EVEN_KERNEL(tf_lean_even_add_f32_br, ADD_F32, true, false)
#else
#define TF_LEAN_KERNEL(name, OUT, A, C) \
    extern "C" __global__ void __launch_bounds__(32 * tflean::BMW * tflean::BNW) name(tflean::Args p) { tflean::product<tflean::OUT, A, C>(p); }
TF_LEAN_KERNEL(tf_lean_f16_rr, TO_F16, false, false)
TF_LEAN_KERNEL(tf_lean_f16_br, TO_F16, true, false)
TF_LEAN_KERNEL(tf_lean_f16_bb, TO_F16, true, true)
TF_LEAN_KERNEL(tf_lean_gelu_f16_rb, TO_F16_GELU, false, true)
TF_LEAN_KERNEL(tf_lean_gelu_f16_bb, TO_F16_GELU, true, true)
TF_LEAN_KERNEL(tf_lean_add_f32_br, ADD_F32, true, false)
#endif

#endif  // TF_CUDA_LEAN_GEMM_CUH
