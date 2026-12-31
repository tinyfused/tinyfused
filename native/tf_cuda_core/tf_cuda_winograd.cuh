// SPDX-License-Identifier: MIT
// 3x3 FP32 convolution of stride 1 and padding 1 with Winograd F(4x4, 3x3), in one kernel.
//
// The usual form writes the transformed input and output to device memory, 4.5 times the size
// of the activation, and reads them back. This one keeps them inside the block. A block computes
// 32 output channels of T neighbouring 4x4 tiles. Its product threads hold the 36 x T x 32 sums
// in registers. Its transform threads bring in four input channels at a time through shared
// memory, while the product threads fetch the weights for the next four.
#pragma once

// Tiles count along W, then H, then B. Cin % 4 == 0 and Cout % 32 == 0. Launch
// ceil(tiles / T) * Cout / 32 blocks of TfWinoBlock::THREADS threads.
struct TfWinograd { int B, H, W, Cin, Cout; };

// T tiles per block. A product thread computes TM tiles of TN outputs. The output transform
// runs in ROUNDS rounds, so that the sums fit into shared memory.
template <int T, int TM, int TN, int ROUNDS>
struct TfWinoBlock {
    static constexpr int CIN = 4, COUT = 32, PLANES = 36;
    static constexpr int DOWN = T / TM, ACROSS = COUT / TN, PRODUCT = PLANES * DOWN * ACROSS;
    static constexpr int FIRST = (PRODUCT + 31) / 32 * 32;  // the first transform thread
    static constexpr int THREADS = FIRST + T * CIN;
    static constexpr int WEIGHTS = CIN * PLANES * COUT, INPUT = CIN * PLANES * T;
    static constexpr int COLS = COUT / ROUNDS, STEP = TN / ROUNDS, TASKS = T * COLS;
    static constexpr int SHARED = WEIGHTS + INPUT > PLANES * TASKS ? WEIGHTS + INPUT : PLANES * TASKS;
    static_assert(T % TM == 0 && TM % 4 == 0 && TN % 4 == 0 && TN % ROUNDS == 0, "tile shape");
    static_assert(THREADS <= 1024 && TASKS <= FIRST && SHARED <= 12288, "block size");
};

// A barrier that the threads of a block may reach at different instructions. __syncthreads()
// wants them at the same one, but the two kinds of threads run different loops.
__device__ __forceinline__ void tf_wino_sync() { asm volatile("barrier.sync 0;" ::: "memory"); }

// B^T with the rows scaled by 1/4, 1/4, 1/4, 1/2, 1/2, 1/4. tf_winograd_weights scales G back.
__device__ __forceinline__ void tf_wino_bt(const float (&d)[6], float (&v)[6]) {
    const float even = d[4] - d[2], odd = d[3] - d[1];
    v[0] = fmaf(0.25f, even, d[0] - d[2]);
    v[1] = fmaf(0.25f, d[4] + d[3], -(d[1] + d[2]));
    v[2] = fmaf(0.25f, d[4] - d[3], d[1] - d[2]);
    v[3] = fmaf(0.5f, even, odd);
    v[4] = fmaf(0.5f, even, -odd);
    v[5] = fmaf(0.25f, d[5] - d[3], -odd);
}

__device__ __forceinline__ void tf_wino_at(const float (&m)[6], float (&y)[4]) {
    const float sum12 = m[1] + m[2], sum34 = m[3] + m[4], diff12 = m[1] - m[2], diff34 = m[3] - m[4];
    y[0] = m[0] + sum12 + sum34;
    y[1] = fmaf(2.0f, diff34, diff12);
    y[2] = fmaf(4.0f, sum34, sum12);
    y[3] = fmaf(8.0f, diff34, diff12) + m[5];
}

// Batch item and top left output pixel of a tile.
struct TfWinoTile { int b, y, x; };
__device__ __forceinline__ TfWinoTile tf_wino_tile(int tile, const TfWinograd& p) {
    const int across = (p.W + 3) / 4, tiles = (p.H + 3) / 4 * across, in = tile % tiles;
    return {tile / tiles, in / across * 4, in % across * 4};
}

template <class Block, int T, int ROUNDS, class Load>
__device__ __forceinline__ void tf_wino_transform(float* shared, const TfWinograd& p, int first, Load& load) {
    const int id = threadIdx.x - Block::FIRST, lane = id % Block::CIN;
    const TfWinoTile at = tf_wino_tile(first + id / Block::CIN, p);
    shared += lane * Block::PLANES * T + id / Block::CIN;
    for (int k = lane; k < p.Cin; k += Block::CIN) {
        float v[6][6], u[6][6];
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            const int y = at.y + j - 1;
            float d[6];
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int x = at.x + i - 1;
                d[i] = at.b < p.B && y >= 0 && y < p.H && x >= 0 && x < p.W ? load(at.b, y, x, k) : 0.0f;
            }
            tf_wino_bt(d, v[j]);
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float d[6] = {v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]};
            tf_wino_bt(d, u[i]);
        }
        tf_wino_sync();
#pragma unroll
        for (int plane = 0; plane < Block::PLANES; ++plane) shared[plane * T] = u[plane % 6][plane / 6];
        tf_wino_sync();
    }
    // The barriers of the output transform wait for every thread of the block.
#pragma unroll
    for (int i = 0; i < 2 * ROUNDS; ++i) tf_wino_sync();
}

template <class Block, int T, int TM, int TN, int ROUNDS, class Store>
__device__ __forceinline__ void tf_wino_product(
    const float* G, float* shared, const TfWinograd& p, int first, int group, Store& store) {
    constexpr int VECTORS = Block::WEIGHTS / 4, FETCH = (VECTORS + Block::PRODUCT - 1) / Block::PRODUCT;
    constexpr bool full = Block::PRODUCT == Block::FIRST, even = full && FETCH * Block::PRODUCT == VECTORS;
    const int tid = threadIdx.x;
    const bool active = full || tid < Block::PRODUCT;
    const int plane = tid / (Block::DOWN * Block::ACROSS);
    const int down = tid / Block::ACROSS % Block::DOWN * TM, right = tid % Block::ACROSS;
    const float* a = shared + Block::WEIGHTS + plane * T + down;
    const float* b = shared + plane * Block::COUT + right * TN;
    const float4* weights = reinterpret_cast<const float4*>(G) + (size_t)group * p.Cin * (VECTORS / Block::CIN) + tid;
    float4 next[FETCH];
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < FETCH; ++i)
            if (even || (active && tid + i * Block::PRODUCT < VECTORS))
                next[i] = weights[(size_t)k * (VECTORS / Block::CIN) + i * Block::PRODUCT];
    };
    float sum[TM][TN];
#pragma unroll
    for (int i = 0; i < TM * TN; ++i) sum[i / TN][i % TN] = 0.0f;
    fetch(0);
    for (int k = 0; k < p.Cin; k += Block::CIN) {
        tf_wino_sync();
#pragma unroll
        for (int i = 0; i < FETCH; ++i)
            if (even || (active && tid + i * Block::PRODUCT < VECTORS))
                reinterpret_cast<float4*>(shared)[tid + i * Block::PRODUCT] = next[i];
        tf_wino_sync();
        if (k + Block::CIN < p.Cin) fetch(k + Block::CIN);
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < Block::CIN; ++q) {
            float x[TM], w[TN];
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                const float4 v = *reinterpret_cast<const float4*>(a + q * Block::PLANES * T + i);
                x[i] = v.x; x[i + 1] = v.y; x[i + 2] = v.z; x[i + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                const float4 v = *reinterpret_cast<const float4*>(b + q * Block::PLANES * Block::COUT + j);
                w[j] = v.x; w[j + 1] = v.y; w[j + 2] = v.z; w[j + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) sum[i][j] = fmaf(x[i], w[j], sum[i][j]);
        }
    }

    // In each round, one thread transforms one output channel of one tile.
    const int col = tid % Block::COLS;
    const TfWinoTile at = tf_wino_tile(first + tid / Block::COLS, p);
#pragma unroll
    for (int round = 0; round < ROUNDS; ++round) {
        tf_wino_sync();
        if (active) {
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < Block::STEP; ++j)
                    shared[plane * Block::TASKS + (down + i) * Block::COLS + right * Block::STEP + j] =
                        sum[i][round * Block::STEP + j];
        }
        tf_wino_sync();
        if (tid >= Block::TASKS || at.b >= p.B) continue;
        const int n = group * Block::COUT + col / Block::STEP * TN + round * Block::STEP + col % Block::STEP;
        float half[4][6];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            float m[6], y[4];
#pragma unroll
            for (int j = 0; j < 6; ++j) m[j] = shared[(6 * j + i) * Block::TASKS + tid];
            tf_wino_at(m, y);
#pragma unroll
            for (int j = 0; j < 4; ++j) half[j][i] = y[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y[4];
            tf_wino_at(half[j], y);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (at.y + j < p.H && at.x + i < p.W) store(at.b, at.y + j, at.x + i, n, y[i]);
        }
    }
}

// load(b, y, x, k) returns an input inside the image. store(b, y, x, n, v) receives the
// convolution without its bias. G comes from tf_winograd_weights.
template <int T, int TM, int TN, int ROUNDS, class Load, class Store>
__device__ __forceinline__ void tf_winograd(const float* G, const TfWinograd& p, Load load, Store store) {
    using Block = TfWinoBlock<T, TM, TN, ROUNDS>;
    __shared__ __align__(16) float shared[Block::SHARED];
    const int groups = p.Cout / Block::COUT, first = blockIdx.x / groups * T;
    if (threadIdx.x >= Block::FIRST) tf_wino_transform<Block, T, ROUNDS>(shared + Block::WEIGHTS, p, first, load);
    else tf_wino_product<Block, T, TM, TN, ROUNDS>(G, shared, p, first, blockIdx.x % groups, store);
}

// Writes G as [Cout / 32, Cin, 36, 32], one thread per pair of channels, so that a block of
// tf_winograd reads one contiguous run. load(tap, k, n) returns a weight; taps count along W.
template <class Load>
__device__ __forceinline__ void tf_winograd_weights(float* g, int Cin, int Cout, Load load) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x, k = pair / Cout, n = pair % Cout;
    if (pair >= Cin * Cout) return;
    auto transform = [](double a, double b, double c, double (&v)[6]) {
        v[0] = a;
        v[1] = (a + b + c) * (-2.0 / 3);
        v[2] = (a - b + c) * (-2.0 / 3);
        v[3] = (a + 2 * b + 4 * c) * (1.0 / 12);
        v[4] = (a - 2 * b + 4 * c) * (1.0 / 12);
        v[5] = 4 * c;
    };
    double half[3][6];
#pragma unroll
    for (int y = 0; y < 3; ++y)
        transform(load(3 * y, k, n), load(3 * y + 1, k, n), load(3 * y + 2, k, n), half[y]);
    g += ((size_t)(n / 32) * Cin + k) * 36 * 32 + n % 32;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        double v[6];
        transform(half[0][i], half[1][i], half[2][i], v);
#pragma unroll
        for (int j = 0; j < 6; ++j) g[(6 * j + i) * 32] = (float)v[j];
    }
}
