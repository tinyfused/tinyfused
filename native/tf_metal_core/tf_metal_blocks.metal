// SPDX-License-Identifier: MIT
// Y[M, N] = X[M, K] * W[N, K]^T in the registers of a SIMD group, in FP16 or FP32 with sums in FP32, for kernels that end the
// sums each in its own way: tf_metal4_gemm.metal and engines whose epilogues need more than its bias. tfmetal::block_tile picks
// the size of the tile, tfmetal::dispatch_blocks starts the threadgroups.
#include <metal_stdlib>
using namespace metal;

#define BLOCK_EACH(i, n) _Pragma("clang loop unroll(full)") for (int i = 0; i < (n); ++i)

// The 64 values of an 8 x 8 matrix lie across the 32 lanes, two neighbours of a row in each.
inline int block_row(uint lane) { return int((lane >> 1) & 3) | int((lane >> 2) & 4); }
inline int block_col(uint lane) { return int((lane & 1) << 1) | int((lane >> 1) & 4); }
template <typename T>
inline thread vec<T, 2>& block_pair(thread simdgroup_matrix<T, 8, 8>& m) { return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements()); }

// What a kernel makes of two values of X on their way to the product, from channel k + block_col(lane) on in block r of rows: nothing.
template <typename T>
struct BlockAsItIs { vec<T, 2> operator()(vec<T, 2> v, int, int) const thread { return v; } };

template <int R, int U, int RM, int RN, typename T, typename S, typename Change = BlockAsItIs<T>>
inline void block_channels(thread simdgroup_matrix<float, 8, 8> (&y)[RM][RN], thread device const T* (&x)[RM],
                           thread device const S* (&w)[RN], thread device const S* (&next)[RN], int from, int to, Change change = Change())
{
    for (int k = from; k < to; k += 8 * U) {
        simdgroup_matrix<T, 8, 8> a[U][R], b[U][RN];
        BLOCK_EACH(u, U) {
            BLOCK_EACH(r, R) block_pair(a[u][r]) = change(*(device const vec<T, 2>*)(x[r] + k + u * 8), r, k + u * 8);
            BLOCK_EACH(n, RN) block_pair(b[u][n]) = vec<T, 2>(w[n][k + u * 8], next[n][k + u * 8]);
        }
        BLOCK_EACH(u, U) BLOCK_EACH(r, R) BLOCK_EACH(n, RN) simdgroup_multiply_accumulate(y[r][n], a[u][r], b[u][n], y[r][n]);
    }
}

// The rows of W for the outputs of a lane in each of RN blocks from n0 on: w[n] for block_col(lane) and next[n] for the one after it. With
// `gate`, the first of two blocks comes from the rows n0 of W on and the second from the rows N + n0 on.
template <int RN, typename T>
inline void block_weights(thread device const T* (&w)[RN], thread device const T* (&next)[RN], device const T* W, int N, int K, int n0, bool gate, uint lane)
{
    const int row = block_row(lane), col = block_col(lane);
    BLOCK_EACH(n, RN) {
        const int half_way = gate ? n * N : 0, c = n0 + (gate ? 0 : n * 8) + col;
        w[n] = W + size_t(half_way + min(c, N - 1)) * K + row;
        next[n] = W + size_t(half_way + min(c + 1, N - 1)) * K + row;
    }
}

// The channels that SIMD group sg of P adds up: whole steps of `step` channels.
inline int2 block_share(int K, int step, int P, uint sg)
{
    const int share = (K / step + P - 1) / P * step, from = min(int(sg) * share, K);
    return int2(from, min(from + share, K));
}

// block_channels for the last tile of rows too: only the blocks of rows that exist are computed.
template <int U, int RM, int RN, typename T, typename S, typename Change = BlockAsItIs<T>>
inline void block_rows(thread simdgroup_matrix<float, 8, 8> (&y)[RM][RN], thread device const T* (&x)[RM], thread device const S* (&w)[RN],
                       thread device const S* (&next)[RN], int from, int to, int rows, Change change = Change())
{
    if (rows >= RM) block_channels<RM, U>(y, x, w, next, from, to, change);
    else if (RM > 3 && rows == 3) block_channels<(RM > 3 ? 3 : 1), U>(y, x, w, next, from, to, change);
    else if (RM > 2 && rows == 2) block_channels<(RM > 2 ? 2 : 1), U>(y, x, w, next, from, to, change);
    else block_channels<1, U>(y, x, w, next, from, to, change);
}

// The sums of the P SIMD groups together. Of these, group r % P gets the blocks of rows r. All have written to `part` when the first one
// reads it, but some may read it still when the first one returns: the next call in a kernel needs another `part`.
template <int P, int RM, int RN>
inline void block_total(thread float2 (&sum)[RM][RN], thread simdgroup_matrix<float, 8, 8> (&y)[RM][RN], threadgroup float2* part, uint lane, uint sg)
{
    if (P == 1) {
        BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) sum[r][n] = block_pair(y[r][n]);
        return;
    }
    BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) part[((int(sg) * RM + r) * RN + n) * 32 + lane] = block_pair(y[r][n]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    BLOCK_EACH(r, RM) BLOCK_EACH(n, RN) {
        sum[r][n] = float2(0.0f);
        if (r % P == int(sg)) BLOCK_EACH(i, P) sum[r][n] += part[((i * RM + r) * RN + n) * 32 + lane];
    }
}

// The sums of a tile of RM blocks of 8 rows from m0 on by RN blocks of 8 outputs from n0 on. sum[r][n] of a lane belongs to the row
// m0 + 8 * r + block_row(lane) and to the outputs n0 + 8 * n + block_col(lane) and the one after it. Those past M or N mean nothing.
// A lane reads two values of a row of X and one of each of two rows of W, and U blocks of 8 channels are on their way together. For
// products that leave the GPU short of work, P SIMD groups share the channels of a tile and add up in `part`, P * RM * RN * 32 pairs.
// K is a multiple of 8 * U. FP32 values of X may meet FP16 ones of W.
template <int RM, int RN, int U, int P, typename T, typename S, typename Change = BlockAsItIs<T>>
inline void block_sums(thread float2 (&sum)[RM][RN], device const T* X, device const S* W, int M, int N, int K, int m0, int n0, bool gate,
                       threadgroup float2* part, uint lane, uint sg, Change change = Change())
{
    simdgroup_matrix<float, 8, 8> y[RM][RN];
    device const T* x[RM];
    device const S *w[RN], *next[RN];
    BLOCK_EACH(r, RM) {
        x[r] = X + size_t(min(m0 + r * 8 + block_row(lane), M - 1)) * K + block_col(lane);
        BLOCK_EACH(n, RN) block_pair(y[r][n]) = float2(0.0f);
    }
    block_weights(w, next, W, N, K, n0, gate, lane);
    const int2 share = block_share(K, 8 * U, P, sg);
    block_rows<U>(y, x, w, next, share.x, share.y, (M - m0 + 7) >> 3, change);
    block_total<P>(sum, y, part, lane, sg);
}
