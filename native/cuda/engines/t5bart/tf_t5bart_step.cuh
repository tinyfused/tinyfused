// SPDX-License-Identifier: MIT
// The decoder steps of greedy search over 1 to 32 texts as one persistent kernel (T5, mT5, UMT5 and BART).
//
// A block of eight warps stays on every processor for many tokens. There are no launches between the products, the first weights
// of the next product come into L2 while the present one ends, and a token never waits for the host. Blocks meet at a barrier
// after each phase. A layer has eleven: three rounds of (product, attention or activation, product, residual and norm), where
// the first two rounds have an attention.
//
// Few rows make a product that is all reading: a t5-base step takes 250 MB of weights and only 4 G multiply-adds for 32 texts. So
//   - the vocabulary, 262 of the 350 MB of a umt5-small step, is read in six bits with a bound of the error; the few rows that may
//     be the best then get their exact scores, see screen(),
//   - FP32 weights are read in three bytes (T5S_F32, for mT5 and UMT5, whose sums are FP32), see load3(),
//   - every block reads the same number of bytes, its own rows of W, once and in order,
//   - a warp takes pieces of 128 channels and 8 rows, or 16 rows where a block has many, so that all warps have work. Warps that
//     share a tile of rows add their sums in shared memory. A channel of X that is read serves all rows of the piece: on a card
//     at its power limit the reads of X cost more than the arithmetic,
//   - texts are the 16-row side of the tensor cores, rows of W the 8-row side,
//   - X is read through L1, because 32 rows of the MLP do not fit in shared memory. The second product of the MLP is cut into
//     parts of its channels for the same reason: a block needs the channels of its part only.
//
// A text that ended leaves the batch: the others move together into the first rows, so that a step costs what the texts still in
// work need. Only the caches, the tokens and the masks stay in the order of the caller.
//
// tf_t5bart_engine.cpp compiles this file for the sizes of one model (T5S_*).

#include "tf_cuda_common.cuh"

namespace t5s {

constexpr int D = T5S_D, H = T5S_H, ID = H * 64, F = T5S_F, ACT = T5S_ACT, PARTS = T5S_PARTS;
constexpr bool PRE = T5S_PRE, RMS = T5S_RMS, GATED = ACT == 3;
constexpr int WARPS = 8, MAX_ROWS = 32, PART_FLOATS = 96;  // of the attention of one warp: whole cache lines
constexpr float LOG2E = 1.4426950408889634f;
static_assert(D % 128 == 0 && ID % 128 == 0 && F % PARTS == 0 && F / PARTS % 128 == 0, "t5s: pieces have 128 channels");

// What the layers compute with: FP16, or FP32 for a checkpoint whose logits FP16 cannot keep (compute_f32 of the pack). The weights
// of the vocabulary are FP16 in both. Those of the FP32 layers come without their last eight bits, which is 32 times finer than FP16
// and a quarter less to read: 128 channels are 256 bytes with the upper halves of the numbers, then 128 bytes.
constexpr bool F32 = T5S_F32;
constexpr int SCREEN = T5S_SCREEN;  // the kernels for up to so many texts can read the vocabulary in six bits, see screen()
#if T5S_F32
typedef float Real;
#else
typedef __half Real;
#endif
struct Eight { float4 a, b; };
__device__ __forceinline__ uint2 load4(const __half* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ uint4 load8(const __half* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ Eight load8(const float* p) { return { load4(p), load4(p + 4) }; }
__device__ __forceinline__ float4 wide(uint2 v) { return tf_unpack_half4_u2(v); }
__device__ __forceinline__ float4 wide(float4 v) { return v; }
__device__ __forceinline__ Eight wide(uint4 v) { return { wide(make_uint2(v.x, v.y)), wide(make_uint2(v.z, v.w)) }; }
__device__ __forceinline__ Eight wide(Eight v) { return v; }
struct Three { uint2 upper; unsigned lower; };  // four numbers of three bytes
__device__ __forceinline__ Three load3(const char* piece) {
    const int lane = (int)threadIdx.x & 31;
    return { tf_ld_cs_u2(piece + lane * 8), tf_ld_cs_u32(piece + 256 + lane * 4) };
}
__device__ __forceinline__ float4 wide(Three v) {
    constexpr unsigned KEEP = 0xffffff00u;
    return make_float4(__uint_as_float(__byte_perm(v.upper.x, v.lower, 0x1040u) & KEEP), __uint_as_float(__byte_perm(v.upper.x, v.lower, 0x3250u) & KEEP),
                       __uint_as_float(__byte_perm(v.upper.y, v.lower, 0x1060u) & KEEP), __uint_as_float(__byte_perm(v.upper.y, v.lower, 0x3270u) & KEEP));
}
typedef decltype(load4(static_cast<const Real*>(nullptr))) Raw4;  // as they are in memory
typedef decltype(load8(static_cast<const Real*>(nullptr))) Raw8;
__device__ __forceinline__ void store1(__half* to, float a) { *to = __float2half(a); }
__device__ __forceinline__ void store1(float* to, float a) { *to = a; }
__device__ __forceinline__ void store2(__half* to, float a, float b) { *reinterpret_cast<uint32_t*>(to) = tf_pack_f32x2_to_f16x2(a, b); }
__device__ __forceinline__ void store2(float* to, float a, float b) { *reinterpret_cast<float2*>(to) = make_float2(a, b); }
__device__ __forceinline__ void store4(__half* to, float4 a) { *reinterpret_cast<uint2*>(to) = tf_pack_float4_u2(a); }
__device__ __forceinline__ void store4(float* to, float4 a) { *reinterpret_cast<float4*>(to) = a; }
__device__ __forceinline__ void store8(__half* to, float4 a, float4 b) {
    const uint2 lo = tf_pack_float4_u2(a), hi = tf_pack_float4_u2(b);
    *reinterpret_cast<uint4*>(to) = make_uint4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ void store8(float* to, float4 a, float4 b) { store4(to, a); store4(to + 4, b); }

// As in tf_t5bart_engine.cpp.
struct Layer {
    const void* w[6];       // self qkv, self out, cross q, cross out, fc1, fc2
    const float* bias[6];   // null without
    const float *norm_w[3], *norm_b[3];
    const float* rel;       // relative bias of the self-attention or null
};
struct Params {
    Layer layer[T5S_LAYERS];  // in the parameters, because constant memory can be indexed
    const Real* embed;
    const __half* head;
    const unsigned char* head6;  // the vocabulary in six bits or null, see screen()
    const float2* head6_rows;    // for each row its scale, and the length of what the rounding left
    const float* columns;        // what the channels of x are multiplied by, and those of head6 were divided by
    const float *head_bias, *place, *first_w, *first_b, *last_w, *last_b;
    Real *self_k, *self_v;
    const Real *cross_k, *cross_v;
    const int *mask, *lens;
    // Between the phases: residual, sums of a product, attention of a warp, best tokens of a block, then what products read
    float *x, *sum, *part;
    float2* best;
    Real *xn, *q, *a, *act;
    int *arrivals, *bans;
    int* low;                // of screen(): the best lower bound of all blocks as ordered() has it,
    float4* x8_text;         // scale, length and error of a row of x8,
    signed char* x8;         // and the rows that the vocabulary meets, as two planes of eight bits
    int *tokens, *out, *finished, *step, *all_done, *done_len;
    unsigned* arrived;
    int B, S, self_cap, cross_cap, rel_center, V, V_pad, max_pos, pos_offset, run, lead;
    int total_steps, max_new, pad, eos, forced_bos, forced_eos, min_length, ngram;
    float head_scale, embed_scale, eps, scale;
};
static_assert(sizeof(Params) <= 4096, "t5s: too many layers for kernel parameters");

// The texts still in work: row r of the step is text[r] of the batch.
struct Live {
    int rows;
    unsigned mask;               // a bit for each text of the batch
    const int *text, *keys;      // for each row; keys: of the encoder
};

enum { QKV, SELF_OUT, CROSS_Q, CROSS_OUT, FC1, FC2, HEAD, HEAD6 };
constexpr int ROW6 = D / 4 * 3;  // bytes of a row of head6

__device__ __forceinline__ void grid_sync(unsigned* arrived, unsigned& target) {
    __syncthreads();
    target += gridDim.x;
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(arrived, 1u);
        while (*static_cast<volatile unsigned*>(arrived) < target) {}
        __threadfence();
    }
    __syncthreads();
}

// ---------------------------------------------------------------- products
constexpr int TALL = T5S_TALL;  // tiles of eight rows in a piece of a large product
__device__ __forceinline__ constexpr bool large(int kind) { return kind == 0 || kind >= 4; }

struct Matrix {
    const void* w;
    const Real* x;
    const float* bias;
    int kind, K, pitch, lo, hi, last;  // rows [lo, hi) are this block's, `last` is the last one in memory
};

template <bool SIX>  // whether this kernel can read the vocabulary in six bits
__device__ __forceinline__ Matrix matrix(const Params& p, int l, int kind) {
    Matrix m;
    m.kind = kind;
    int n = D, grain = 2;
    m.K = m.pitch = D;
    m.x = p.xn;
    if (SIX && kind == HEAD6) {  // for ask(): a tile of screen() is a row
        const int tiles = (p.V + 15) / 16, blocks = (int)gridDim.x, block = (int)blockIdx.x;
        m.w = p.head6;
        m.K = 16 * ROW6;
        m.lo = 0;
        m.hi = max(tiles - block + blocks - 1, 0) / blocks;
        m.last = m.hi - 1;
        return m;
    }
    if (kind == HEAD) {
        m.w = p.head;
        m.bias = p.head_bias;
        n = (p.V + 1) & ~1;
    } else {
        m.w = p.layer[l].w[kind];
        m.bias = kind & 1 ? nullptr : p.layer[l].bias[kind];
        if (kind == QKV) n = 3 * ID;
        else if (kind == CROSS_Q) n = ID;
        else if (kind == FC1) n = GATED ? 2 * F : F;
        else if (kind == FC2) { n = D * PARTS; m.K = F / PARTS; m.pitch = F; m.x = p.act; grain = PARTS > 1 ? 8 * TALL : 2; }
        else { m.K = m.pitch = ID; m.x = p.a; }
    }
    const int blocks = (int)gridDim.x, block = (int)blockIdx.x;
    m.lo = n / grain * block / blocks * grain;
    m.hi = n / grain * (block + 1) / blocks * grain;
    m.last = (kind == HEAD ? min(m.hi, p.V_pad) : m.hi) - 1;
    return m;
}

// Channel c of row r of a product whose weights have `size` bytes, a constant wherever time counts. The rows of fc2 come once for each
// part of its channels, those of a gated fc1 in pairs of gate and value.
__device__ __forceinline__ const char* weight_at(const Matrix& m, int size, int r, int c) {
    size_t at = (size_t)r * m.K;
    if (m.kind == FC2) at = (size_t)(r % D) * F + r / D * m.K;
    else if (GATED && m.kind == FC1) at = ((size_t)(r >> 1) + (r & 1) * F) * D;
    return static_cast<const char*>(m.w) + at * size + c * size;  // in this order the offset in the row takes one instruction
}

// Asks for the first p.lead KB of this block's weights in L2, without waiting. Compute capability 7.5 has only loads for that, and
// they cost more than they save.
template <bool SIX>
__device__ __forceinline__ void ask(const Params& p, const Matrix& m) {
#if __CUDA_ARCH__ >= 800
    const bool six = SIX && m.kind == HEAD6;
    const int size = six ? 1 : F32 && m.kind != HEAD ? 3 : 2;
    const int row = m.K * size / 128, all = min((m.hi - m.lo) * row, p.lead * 8);  // cache lines
    for (int i = (int)threadIdx.x; i < all; i += 32 * WARPS) {
        const int r = six ? i / row * (int)gridDim.x + (int)blockIdx.x : min(m.lo + i / row, m.last);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(weight_at(m, size, r, 0) + i % row * 128));
    }
#endif
}

struct Best { float value; int token; };
__device__ __forceinline__ bool before(Best a, Best b) { return a.value > b.value || (a.value == b.value && a.token < b.token); }

// Tokens that text b may not take at this position.
__device__ __forceinline__ bool banned(const Params& p, int b, int token, int pos) {
    if (token == p.eos && pos + 1 < p.min_length) return true;
    if (p.ngram <= 0) return false;
    const int* list = p.bans + (size_t)b * (p.total_steps + 1);
    const int n = list[0];
    for (int i = 1; i <= n; ++i) if (list[i] == token) return true;
    return false;
}

// Where the products of rows r and r + 1 of W with row b of X go. r is even.
__device__ __forceinline__ void put(const Params& p, const Live& live, const Matrix& m, int l, int pos, int b, int r, float v0, float v1, Best& best) {
    if (m.kind == QKV && r >= ID) {
        const int c = (r - ID) % ID;
        Real* cache = (r < 2 * ID ? p.self_k : p.self_v) + (((size_t)l * p.B + live.text[b]) * H + c / 64) * p.self_cap * 64;
        store2(cache + (size_t)pos * 64 + c % 64, v0, v1);
    } else if (m.kind == QKV || m.kind == CROSS_Q) {
        store2(p.q + (size_t)b * ID + r, v0, v1);
    } else if (m.kind == FC1) {
        if constexpr (GATED) store1(p.act + (size_t)b * F + r / 2, tf_gelu_tanhf(v0) * v1);
        else if constexpr (ACT == 0) store2(p.act + (size_t)b * F + r, fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
        else if constexpr (ACT == 1) store2(p.act + (size_t)b * F + r, tf_geluf(v0), tf_geluf(v1));
        else store2(p.act + (size_t)b * F + r, tf_gelu_tanhf(v0), tf_gelu_tanhf(v1));
    } else if (m.kind != HEAD) {
        *reinterpret_cast<float2*>(p.sum + (size_t)(r / D * p.B + b) * D + r % D) = make_float2(v0, v1);
    } else {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const Best c = { e ? v1 : v0, r + e };
            if (c.token < p.V && before(c, best) && !banned(p, live.text[b], c.token, pos)) best = c;
        }
    }
}

#if !T5S_F32
// This block's rows of W times all texts, G groups of eight. Pieces have TALL * 8 rows.
template <int G, int TALL>
__device__ __forceinline__ void product(const Params& p, const Live& live, const Matrix& m, int l, int pos, Best* best, float* shared) {
    constexpr int A = (G + 1) / 2, SUMS = TALL * A * 4, TILE = TALL * 8, NJ = 4, WIDE = NJ * 32;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int T = m.K / WIDE, all = (m.hi - m.lo + TILE - 1) / TILE * T, end = all * (warp + 1) / WARPS;
    int u = all * warp / WARPS;
    const auto weights = [&](int u, uint4 (&w)[TALL * NJ]) {
#pragma unroll
        for (int k = 0; k < TALL; ++k) {
            const __half* from = reinterpret_cast<const __half*>(weight_at(m, 2, min(m.lo + u / T * TILE + k * 8 + g, m.last), u % T * WIDE + t * 8));
#pragma unroll
            for (int j = 0; j < NJ; ++j) w[k * NJ + j] = tf_ld_cs_u4(from + j * 32);
        }
    };
    uint4 next[TALL * NJ];
#pragma unroll
    for (int j = 0; j < TALL * NJ; ++j) next[j] = make_uint4(0u, 0u, 0u, 0u);
    if (u < end) weights(u, next);
    float acc[TALL][A][4], *mine = shared + warp * (SUMS * 32) + lane;
    const auto sum_of = [&](int y) -> float& { return acc[y / (A * 4)][y / 4 % A][y % 4]; };
    int tile = 0;
    bool tail = false;  // the last tile goes on in the next warp
#pragma unroll 1
    for (;;) {
        const bool over = u >= end;
        if (over) {
            __syncthreads();
            if (!tail) break;
#pragma unroll 1
            for (int o = warp + 1; o < WARPS && all * o / WARPS < (tile + 1) * T; ++o) {
                if (all * o / WARPS == all * (o + 1) / WARPS) continue;
#pragma unroll
                for (int y = 0; y < SUMS; ++y) sum_of(y) += shared[o * (SUMS * 32) + y * 32 + lane];
            }
        } else {
            tile = u / T;
            const int stop = min(end, (tile + 1) * T);
            const bool first = u == tile * T;
            const __half* x = m.x + (m.kind == FC2 ? (m.lo + tile * TILE) / D * m.K : 0) + t * 8;
#pragma unroll
            for (int y = 0; y < SUMS; ++y) sum_of(y) = 0.0f;
#pragma unroll 1
            for (; u < stop; ++u) {
                uint4 w[TALL * NJ], v[G][NJ];
#pragma unroll
                for (int j = 0; j < TALL * NJ; ++j) w[j] = next[j];
                if (u + 1 < end) weights(u + 1, next);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const int b = g + 8 * h;
                    const unsigned real = b < live.rows ? 0xffffffffu : 0u;
                    const __half* from = x + (size_t)(b < live.rows ? b : 0) * m.pitch + u % T * WIDE;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        const uint4 z = *reinterpret_cast<const uint4*>(from + j * 32);
                        v[h][j] = make_uint4(z.x & real, z.y & real, z.z & real, z.w & real);
                    }
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int k = 0; k < TALL; ++k)
#pragma unroll
                        for (int a = 0; a < A; ++a) {
                            const uint4 hi = v[2 * a][j], lo = 2 * a + 1 < G ? v[(2 * a + 1) % G][j] : make_uint4(0u, 0u, 0u, 0u);
                            const uint4 q = w[k * NJ + j];
                            float* s = acc[k][a];
                            tf_mma_m16n8k16_f16_f32_compat(s[0], s[1], s[2], s[3], hi.x, lo.x, hi.y, lo.y, q.x, q.y, s[0], s[1], s[2], s[3]);
                            tf_mma_m16n8k16_f16_f32_compat(s[0], s[1], s[2], s[3], hi.z, lo.z, hi.w, lo.w, q.z, q.w, s[0], s[1], s[2], s[3]);
                        }
            }
            if (!first) {  // the warp with the first piece of the tile adds these
#pragma unroll
                for (int y = 0; y < SUMS; ++y) mine[y * 32] = sum_of(y);
                continue;
            }
            if (u < (tile + 1) * T) { tail = true; continue; }
        }
        const float scale = m.kind == HEAD ? p.head_scale : 1.0f;
#pragma unroll
        for (int k = 0; k < TALL; ++k) {
            const int r = m.lo + tile * TILE + k * 8 + 2 * t;
            if (r >= m.hi) continue;
            float2 offset = make_float2(0.0f, 0.0f);
            if (m.bias) {
                if (GATED && m.kind == FC1) offset = make_float2(m.bias[r >> 1], m.bias[(r >> 1) + F]);
                else offset = *reinterpret_cast<const float2*>(m.bias + r);
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const int b = g + 8 * h;
                const float* s = acc[k][h / 2] + h % 2 * 2;
                if (b < live.rows) put(p, live, m, l, pos, b, r, s[0] * scale + offset.x, s[1] * scale + offset.y, best[h]);
            }
        }
        if (over) break;
    }
}

// With as many groups as the texts still in work need, and pieces of 16 rows only where the reads of X weigh most.
template <int G>
__device__ __forceinline__ void multiply(const Params& p, const Live& live, const Matrix& m, int l, int pos, Best* best, float* shared) {
    if constexpr (G > 1) {
        if (live.rows <= G * 4) return multiply<G / 2>(p, live, m, l, pos, best, shared);
    }
    if constexpr (G == 4 && TALL > 1) {
        if (large(m.kind)) return product<G, TALL>(p, live, m, l, pos, best, shared);
    }
    product<G, 1>(p, live, m, l, pos, best, shared);
}
#else
// Adds N sums over the lanes of the warp, which leaves N / 32 of them to each lane, in their order.
template <int N, int APART = 16>
__device__ __forceinline__ void fold(float* v) {
    const bool upper = threadIdx.x & APART;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        const float keep = upper ? v[N / 2 + i] : v[i], give = upper ? v[i] : v[N / 2 + i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, give, APART);
    }
    if constexpr (APART > 1) fold<N / 2, APART / 2>(v);
}

// The same without tensor cores: a lane has four channels, and the sums of a piece meet at its end. T texts, pieces of R rows.
template <int G, bool HALF>  // HALF: weights in FP16
__device__ __forceinline__ void product(const Params& p, const Live& live, const Matrix& m, int l, int pos, Best* best, float* shared) {
    constexpr int T = 8 * G, R = G == 1 ? 8 : 4, SUMS = T * R, LEFT = SUMS / 32, WIDE = 128;
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int pieces = m.K / WIDE, all = (m.hi - m.lo + R - 1) / R * pieces, end = all * (warp + 1) / WARPS;
    int u = all * warp / WARPS;
    Three next[R] = {};
    const auto weights = [&](int u) {
#pragma unroll
        for (int k = 0; k < R; ++k) {
            const char* from = weight_at(m, HALF ? 2 : 3, min(m.lo + u / pieces * R + k, m.last), u % pieces * WIDE);
            if constexpr (HALF) next[k].upper = tf_ld_cs_u2(from + lane * 8);
            else next[k] = load3(from);
        }
    };
    const auto part = [&](int u) { return m.x + (m.kind == FC2 ? (m.lo + u / pieces * R) / D * m.K : 0) + u % pieces * WIDE; };  // of X
    if (u < end) weights(u);
    // Four texts at a time would wait for L2 up to eight times in a row, so the block brings every line of X into L1 before: a load
    // whose value nobody needs lets the warp go on.
    if (live.rows > 4) {
        const int from = m.kind == FC2 ? m.lo / D * m.K / 32 : 0, lines = (m.kind == FC2 ? ((m.hi - 1) / D + 1) * m.K / 32 : m.K / 32) - from;
#pragma unroll 1
        for (int i = tid; i < live.rows * lines; i += 32 * WARPS) {
            unsigned none;
            asm volatile("ld.global.b32 %0, [%1];" : "=r"(none) : "l"(m.x + (size_t)(i / lines) * m.pitch + (from + i % lines) * 32));
        }
    }
    float acc[SUMS], *mine = shared + warp * (LEFT * 32) + lane;
    int tile = 0;
    bool tail = false;  // the last tile goes on in the next warp
#pragma unroll 1
    for (;;) {
        const bool over = u >= end;
        if (over) {
            __syncthreads();
            if (!tail) break;
#pragma unroll 1
            for (int o = warp + 1; o < WARPS && all * o / WARPS < (tile + 1) * pieces; ++o) {
                if (all * o / WARPS == all * (o + 1) / WARPS) continue;
#pragma unroll
                for (int i = 0; i < LEFT; ++i) acc[i] += shared[o * (LEFT * 32) + i * 32 + lane];
            }
        } else {
            tile = u / pieces;
            const int stop = min(end, (tile + 1) * pieces);
            const bool first = u == tile * pieces;
#pragma unroll
            for (int y = 0; y < SUMS; ++y) acc[y] = 0.0f;
#pragma unroll 1
            for (; u < stop; ++u) {
                float4 w[R];
#pragma unroll
                for (int k = 0; k < R; ++k) {
                    if constexpr (HALF) w[k] = wide(next[k].upper);
                    else w[k] = wide(next[k]);
                }
                if (u + 1 < end) weights(u + 1);
                const Real* x = part(u) + lane * 4;
#pragma unroll
                for (int four = 0; four < T; four += 4) {
                    if (four >= live.rows) break;
                    float4 z[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) z[i] = load4(x + (size_t)(four + i < live.rows ? four + i : 0) * m.pitch);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int k = 0; k < R; ++k) {
                            float& a = acc[(four + i) * R + k];
                            a = fmaf(w[k].x, z[i].x, fmaf(w[k].y, z[i].y, fmaf(w[k].z, z[i].z, fmaf(w[k].w, z[i].w, a))));
                        }
                }
            }
            fold<SUMS>(acc);
            if (!first) {  // the warp with the first piece of the tile adds these
#pragma unroll
                for (int i = 0; i < LEFT; ++i) mine[i * 32] = acc[i];
                continue;
            }
            if (u < (tile + 1) * pieces) { tail = true; continue; }
        }
        const float scale = m.kind == HEAD ? p.head_scale : 1.0f;
#pragma unroll
        for (int i = 0; i < LEFT; i += 2) {
            const int at = lane * LEFT + i, b = at / R, r = m.lo + tile * R + at % R;
            if (b >= live.rows || r >= m.hi) continue;
            float2 offset = make_float2(0.0f, 0.0f);
            if (m.bias) {
                if (GATED && m.kind == FC1) offset = make_float2(m.bias[r >> 1], m.bias[(r >> 1) + F]);
                else offset = *reinterpret_cast<const float2*>(m.bias + r);
            }
            put(p, live, m, l, pos, b, r, acc[i] * scale + offset.x, acc[i + 1] * scale + offset.y, *best);  // a lane has one text
        }
        if (over) break;
    }
}

template <int G>
__device__ __forceinline__ void multiply(const Params& p, const Live& live, const Matrix& m, int l, int pos, Best* best, float* shared) {
    if (m.kind == HEAD) product<G, true>(p, live, m, l, pos, best, shared);
    else product<G, false>(p, live, m, l, pos, best, shared);
}
#endif

// The best token of this block's rows for each text. SHARE lanes in a row have the same text: four, with G texts each, after the
// tensor cores, and as many as the texts leave after fold().
template <int G, int SHARE>
__device__ __forceinline__ void block_best(const Live& live, const Best* best, Best* all, float2* to) {
    const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        Best a = best[h];
#pragma unroll
        for (int s = 1; s < SHARE; s <<= 1) {
            const Best o = { __shfl_xor_sync(0xffffffffu, a.value, s), __shfl_xor_sync(0xffffffffu, a.token, s) };
            if (before(o, a)) a = o;
        }
        if (lane % SHARE == 0) all[warp * MAX_ROWS + lane / SHARE + 8 * h] = a;
    }
    __syncthreads();
    if (tid < live.rows) {
        Best c = all[tid];
#pragma unroll
        for (int w = 1; w < WARPS; ++w) if (before(all[w * MAX_ROWS + tid], c)) c = all[w * MAX_ROWS + tid];
        to[(size_t)tid * gridDim.x + blockIdx.x] = make_float2(c.value, __int_as_float(c.token));
    }
}

// ---------------------------------------------------------------- the vocabulary in six bits
// The vocabulary is up to three quarters of what a step reads. In six bits it is three eighths of that, and it leaves some ten rows
// that can have the best score. |x.w - x'.w'| <= |x| |w - w'| + |x - x'| |w'| for the rounded x' and w', so a row whose score cannot
// reach the best lower bound is out for certain. The rows that stay get their scores from the FP16 weights: the token is that of the
// whole product. x' has fifteen bits, in two planes of eight, because eight would leave thousands of rows.
// Before the rounding the channels of w are divided, and those of x multiplied, by rms(w) ^ 0.7 / gain ^ 0.35 with the gain of the
// last norm. That is near the best balance of the two errors, and it needs no data (rows left on the average, without and with it:
// umt5-small 147 and 34, bart-base 253 and 1, t5-base 807 and 31).

// 128 channels of a row take 96 bytes: 16 and then 8 for each of the four lanes that share it. A number is the upper six bits of a
// byte. The bytes of three words are used as they are, and their lower two bits are the fourth: t5b_screen_pack rounds with that.
struct Six { uint4 a; uint2 b; };
__device__ __forceinline__ Six load6(const unsigned char* piece, int t) { return { tf_ld_cs_u4(piece + t * 16), tf_ld_cs_u2(piece + 64 + t * 8) }; }
__device__ __forceinline__ unsigned fourth(unsigned a, unsigned b, unsigned c) {
    return (a << 2 & 0x0c0c0c0cu) | (b << 4 & 0x30303030u) | (c << 6 & 0xc0c0c0c0u);
}
__device__ __forceinline__ uint4 first_half(const Six& v) { return make_uint4(v.a.x, v.a.y, v.a.z, fourth(v.a.x, v.a.y, v.a.z)); }
__device__ __forceinline__ uint4 second_half(const Six& v) { return make_uint4(v.a.w, v.b.x, v.b.y, fourth(v.a.w, v.b.x, v.b.y)); }

// 16 rows of eight bits times 8, in sums of 32 bits. The lanes are those of tf_mma_m16n8k16_f16_f32_compat, a register has 4 values.
__device__ __forceinline__ void mma8(int (&s)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+r"(s[0]), "+r"(s[1]), "+r"(s[2]), "+r"(s[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    const unsigned a[4] = { a0, a1, a2, a3 }, b[2] = { b0, b1 };
#pragma unroll
    for (int i = 0; i < 4; ++i)
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
                     : "+r"(s[i % 2 * 2]), "+r"(s[i % 2 * 2 + 1]) : "r"(a[i]), "r"(b[i / 2]));
#endif
}

// A float as an integer with the same order, and back
__device__ __forceinline__ int ordered(float v) { const int i = __float_as_int(v); return i ^ (i >> 31 & 0x7fffffff); }
__device__ __forceinline__ float bound_of(int i) { return __int_as_float(i ^ (i >> 31 & 0x7fffffff)); }

// What a lane keeps of one text: the best lower bound that it knows and two rows that may be above the best of all. The block keeps
// the rows that no lane had a place for.
struct Found { float low, up[2]; int row[2]; };
struct Chance { float up; unsigned at; };  // the upper bound of a score, and text << 27 | row
constexpr int CHANCES = 1024;
struct Others { unsigned count; Chance row[CHANCES]; };

__device__ __forceinline__ void consider(Found& f, float up, int row, int b, const int* lows, Others& others) {
    const int at = f.up[0] < f.up[1] ? 0 : 1;
    if (f.up[at] >= f.low) {
        const bool better = up > f.up[at];
        const Chance out = { better ? f.up[at] : up, (unsigned)b << 27 | (unsigned)(better ? f.row[at] : row) };
        if (out.up >= bound_of(lows[b])) {  // the other warps may know a better one by now
            const unsigned i = atomicAdd(&others.count, 1u);
            if (i < CHANCES) others.row[i] = out;
        }
        if (!better) return;
    }
    f.up[at] = up;
    f.row[at] = row;
}

// The score of row r of the vocabulary for row b, by one warp
__device__ __forceinline__ float score_of(const Params& p, int b, int r) {
    constexpr int FOURS = D / 128;
    const int lane = (int)threadIdx.x & 31;
    uint2 w[FOURS];
    Raw4 x[FOURS];
#pragma unroll
    for (int i = 0; i < FOURS; ++i) {
        w[i] = load4(p.head + (size_t)r * D + lane * 4 + 128 * i);
        x[i] = load4(p.xn + (size_t)b * D + lane * 4 + 128 * i);
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < FOURS; ++i) sum += tf_dot4(wide(w[i]), wide(x[i]));
    return tf_warp_sum(sum) * p.head_scale + (p.head_bias ? p.head_bias[r] : 0.0f);
}

// The rows that lanes ask for with `mine`, one after the other: text (lane >> 2) + 8 * h has its best token in that lane's `best`.
__device__ __forceinline__ void settle_rows(const Params& p, bool mine, int h, int row, Best& best) {
    unsigned stay = __ballot_sync(0xffffffffu, mine);
#pragma unroll 1
    while (stay) {
        const int from = __ffs(stay) - 1, r = __shfl_sync(0xffffffffu, row, from);
        const Best c = { score_of(p, (from >> 2) + 8 * h, r), r };
        if (((int)threadIdx.x & 31) == from && before(c, best)) best = c;
        stay &= stay - 1;
    }
}

// The bounds of all rows. Tiles of 16 rows go to the blocks in turn and then to their warps: frequent tokens are often neighbours, and
// so all blocks start with some of them. `lows` has the best lower bounds that the block knows and p.low those of all blocks. Whoever
// sees an old one only keeps more rows. FINAL: found[h].low is the best bound of all blocks, and every row that reaches it gets its
// score at once.
template <int G, bool FINAL>
__device__ __forceinline__ void screen(const Params& p, const Live& live, int pos, Found* found, Best* best, int* lows, Others& others) {
    constexpr int PIECES = D / 128;
    const int tid = (int)threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int tiles = (p.V + 15) / 16, each = WARPS * (int)gridDim.x, first = (tid >> 5) * (int)gridDim.x + (int)blockIdx.x;
    float scale[G], length[G], rest[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float4 z = p.x8_text[g + 8 * h < live.rows ? g + 8 * h : 0];
        scale[h] = z.x * p.head_scale;
        length[h] = z.y * fabsf(p.head_scale);
        rest[h] = z.z * fabsf(p.head_scale);
    }
    Six next[2] = {};
    float4 next_about[2] = {};
    const auto weights = [&](int tile, int piece) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            next[k] = load6(p.head6 + (size_t)min(tile * 16 + k * 8 + g, p.V - 1) * ROW6 + piece * 96, t);
            if (piece == 0) next_about[k] = tf_ld_cs_f4(p.head6_rows + tile * 16 + k * 8 + 2 * t);
        }
    };
    if (first < tiles) weights(first, 0);
#pragma unroll 1
    for (int tile = first; tile < tiles; tile += each) {
        float now[G];
        if (!FINAL) {
#pragma unroll
            for (int h = 0; h < G; ++h) now[h] = g + 8 * h < live.rows ? bound_of(*static_cast<volatile int*>(p.low + g + 8 * h)) : INFINITY;
        }
        int sum[2][G][4] = {};
        const float4 about[2] = { next_about[0], next_about[1] };
#pragma unroll 1
        for (int piece = 0; piece < PIECES; ++piece) {
            const uint4 w[2][2] = { { first_half(next[0]), second_half(next[0]) }, { first_half(next[1]), second_half(next[1]) } };
            if (piece + 1 < PIECES) weights(tile, piece + 1);
            else if (tile + each < tiles) weights(tile + each, 0);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                if (8 * h >= live.rows) break;
                const signed char* x = p.x8 + (size_t)(g + 8 * h < live.rows ? g + 8 * h : 0) * 2 * D + piece * 128 + t * 16;
                uint4 hi[2], lo[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    hi[j] = *reinterpret_cast<const uint4*>(x + j * 64);
                    lo[j] = *reinterpret_cast<const uint4*>(x + D + j * 64);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        mma8(sum[k][h], hi[j].x, lo[j].x, hi[j].y, lo[j].y, w[k][j].x, w[k][j].y);
                        mma8(sum[k][h], hi[j].z, lo[j].z, hi[j].w, lo[j].w, w[k][j].z, w[k][j].w);
                    }
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int b = g + 8 * h;
            const bool text = b < live.rows;
            if (8 * h >= live.rows) break;
            float score[4], slack[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = i >> 1, e = i & 1, r = tile * 16 + k * 8 + 2 * t + e;
                const float size = e ? about[k].z : about[k].x, error = e ? about[k].w : about[k].y;
                const float offset = text && r < p.V && p.head_bias ? p.head_bias[r] : 0.0f;
                score[i] = text && r < p.V ? scale[h] * size * (float)(128 * sum[k][h][e] + sum[k][h][2 + e]) + offset : -INFINITY;
                slack[i] = length[h] * error + rest[h] * size + 1e-6f * fabsf(offset);
            }
            if constexpr (!FINAL) {  // the best bound that these 16 rows and all others so far give
                const float known = text ? fmaxf(found[h].low, fmaxf(now[h], bound_of(lows[b]))) : INFINITY;
                float low = known;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (score[i] - slack[i] > low && !banned(p, live.text[b], tile * 16 + (i >> 1) * 8 + 2 * t + (i & 1), pos)) low = score[i] - slack[i];
                }
                low = fmaxf(low, __shfl_xor_sync(0xffffffffu, low, 1));
                low = fmaxf(low, __shfl_xor_sync(0xffffffffu, low, 2));
                if (t == 0 && low > known) atomicMax(lows + b, ordered(low));
                found[h].low = low;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = tile * 16 + (i >> 1) * 8 + 2 * t + (i & 1);
                const bool stays = score[i] > -INFINITY && score[i] + slack[i] >= found[h].low && !banned(p, live.text[b], r, pos);
                if constexpr (FINAL) {
                    settle_rows(p, stays, h, r, best[h]);
                } else if (stays) {
                    consider(found[h], score[i] + slack[i], r, b, lows, others);
                }
            }
        }
        if (!FINAL && tid < 32 && t == 0) {  // one warp tells the other blocks
#pragma unroll
            for (int h = 0; h < G; ++h) {
                if (g + 8 * h < live.rows && bound_of(lows[g + 8 * h]) > now[h]) atomicMax(p.low + g + 8 * h, lows[g + 8 * h]);
            }
        }
    }
}

// After a barrier: the scores of the rows that reach the best lower bound of all blocks. A block that had no room for one goes over
// all its rows again.
template <int G>
__device__ __forceinline__ void pick(const Params& p, const Live& live, int pos, Found* found, Best* best, int* lows, Others& others) {
    const int tid = (int)threadIdx.x, lane = tid & 31;
    if (tid < live.rows) lows[tid] = *static_cast<volatile int*>(p.low + tid);
    const unsigned count = others.count;
    __syncthreads();
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int b = (lane >> 2) + 8 * h;
        best[h] = { -INFINITY, 0 };
        const float low = b < live.rows ? bound_of(lows[b]) : INFINITY;
        found[h].low = low > -INFINITY ? low : INFINITY;  // no token that the text may take
    }
    if (count > CHANCES) {
        screen<G, true>(p, live, pos, found, best, nullptr, others);
    } else {
#pragma unroll
        for (int h = 0; h < G; ++h) {
            if (8 * h >= live.rows) break;
#pragma unroll
            for (int i = 0; i < 2; ++i) settle_rows(p, found[h].up[i] >= found[h].low, h, found[h].row[i], best[h]);
        }
#pragma unroll 1
        for (unsigned i = (unsigned)tid >> 5; i < count; i += WARPS) {
            const Chance c = others.row[i];
            const int b = (int)(c.at >> 27), r = (int)(c.at & 0x7ffffffu);
            if (!(c.up >= bound_of(lows[b]))) continue;
            const Best o = { score_of(p, b, r), r };
#pragma unroll
            for (int h = 0; h < G; ++h) if (b == (lane >> 2) + 8 * h && before(o, best[h])) best[h] = o;
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------- attention
// The keys of all heads of all texts, four at a time, are one long row of units, and every warp takes a part of it.
struct Walk { int from, count, b, h, u, total; };  // first unit, how many, where the first is, and the length of the long row

// Equal parts, or whole heads while that costs no more units than the merge of the parts of a head.
template <class Units>
__device__ __forceinline__ Walk share(int rows, int total, int most, const Units& units) {
    constexpr int MERGE = 12;
    const int warps = (int)gridDim.x * WARPS, own = (int)blockIdx.x * WARPS + ((int)threadIdx.x >> 5), heads = rows * H;
    Walk at;
    at.total = total;
    if ((heads + warps - 1) / warps * most <= total / warps + MERGE) {
        const int first = heads * own / warps, last = heads * (own + 1) / warps;
        at.from = at.count = at.u = 0;
        at.b = first / H;
        at.h = first % H;
        for (int i = first; i < last; ++i) at.count += units(i / H);
        return at;
    }
    at.from = total * own / warps;
    at.count = total * (own + 1) / warps - at.from;
    int rest = at.from;
    at.b = 0;
    while (at.b + 1 < rows && rest >= units(at.b) * H) rest -= units(at.b++) * H;
    at.h = rest / units(at.b);
    at.u = rest % units(at.b);
    return at;
}

// A warp that has only a part of a head leaves sums, maximum and mass, and the last one to come merges them.
__device__ __forceinline__ void attend(const Params& p, const Live& live, int l, int pos, bool self, Walk at) {
    const int lane = (int)threadIdx.x & 31, c = (lane & 7) * 8, stream = lane >> 3;
    const int warps = (int)gridDim.x * WARPS, own = (int)blockIdx.x * WARPS + ((int)threadIdx.x >> 5), cap = self ? p.self_cap : p.cross_cap;
    const float scale = p.scale * LOG2E;
#pragma unroll 1
    while (at.count > 0) {
        const int keys = self ? pos + 1 : live.keys[at.b], units = (keys + 3) / 4, n = min(at.count, units - at.u), end = at.u + n;
        const int head = at.b * H + at.h, text = live.text[at.b], total = at.total;
        const size_t base = ((((size_t)l * p.B + text) * H + at.h) * cap) * 64 + c;
        const Real *K = (self ? p.self_k : p.cross_k) + base, *V = (self ? p.self_v : p.cross_v) + base;
        const float* rel = self && p.layer[l].rel ? p.layer[l].rel + (size_t)at.h * (2 * p.rel_center + 1) + p.rel_center - pos : nullptr;
        const int* mask = !self && p.mask ? p.mask + (size_t)text * p.S : nullptr;
        const Eight query = wide(load8(p.q + (size_t)head * 64 + c));
        const float4 q0 = make_float4(query.a.x * scale, query.a.y * scale, query.a.z * scale, query.a.w * scale);
        const float4 q1 = make_float4(query.b.x * scale, query.b.y * scale, query.b.z * scale, query.b.w * scale);
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), a1 = a0;
        float top = -INFINITY, mass = 0.0f;
#pragma unroll 1
        for (int from = at.u; from < end; from += 4) {
            Raw8 ku[4], vu[4];
            float extra[4];
            int on[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = min((from + j) * 4 + stream, keys - 1);
                ku[j] = load8(K + (size_t)key * 64);
                vu[j] = load8(V + (size_t)key * 64);
                extra[j] = rel ? rel[key] : 0.0f;
                on[j] = mask ? mask[key] : 1;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const Eight k = wide(ku[j]), v = wide(vu[j]);
                const float4 v0 = v.a, v1 = v.b;
                float s = tf_dot4(q0, k.a) + tf_dot4(q1, k.b);
                s += __shfl_xor_sync(0xffffffffu, s, 1);
                s += __shfl_xor_sync(0xffffffffu, s, 2);
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                const bool counts = from + j < end && (from + j) * 4 + stream < keys && on[j] != 0;
                s = counts ? fmaf(extra[j], LOG2E, s) : -INFINITY;
                const float peak = fmaxf(top, s), decay = top == peak ? 1.0f : tf_ex2_ftz(top - peak);
                const float w = s == -INFINITY ? 0.0f : tf_ex2_ftz(s - peak);
                top = peak;
                mass = mass * decay + w;
                a0 = make_float4(a0.x * decay + w * v0.x, a0.y * decay + w * v0.y, a0.z * decay + w * v0.z, a0.w * decay + w * v0.w);
                a1 = make_float4(a1.x * decay + w * v1.x, a1.y * decay + w * v1.y, a1.z * decay + w * v1.z, a1.w * decay + w * v1.w);
            }
        }
        // The four keys of the warp
        float peak = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 8));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 16));
        const float w = top == -INFINITY ? 0.0f : tf_ex2_ftz(top - peak);
        float a[9] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, mass };
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            a[i] *= w;
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 8);
            a[i] += __shfl_xor_sync(0xffffffffu, a[i], 16);
        }
        Real* out = p.a + (size_t)head * 64;
        if (n == units) {
            const float inv = 1.0f / fmaxf(a[8], 1e-20f);
            if (lane < 8) {
                store8(out + c, make_float4(a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv),
                       make_float4(a[4] * inv, a[5] * inv, a[6] * inv, a[7] * inv));
            }
        } else {
            float* mine = p.part + (size_t)(own * 2 + (at.u == 0)) * PART_FLOATS;
            if (lane < 8) {
                reinterpret_cast<float4*>(mine + c)[0] = make_float4(a[0], a[1], a[2], a[3]);
                reinterpret_cast<float4*>(mine + c)[1] = make_float4(a[4], a[5], a[6], a[7]);
            }
            if (lane == 0) *reinterpret_cast<float2*>(mine + 64) = make_float2(peak, a[8]);
            __threadfence();
            __syncwarp();
            const int start = at.from - at.u;  // unit 0 of this head in the long row
            const auto warp_of = [&](int unit) { return ((unit + 1) * warps + total - 1) / total - 1; };
            const int first = warp_of(start), parts = total >= warps ? warp_of(start + units - 1) - first + 1 : units;
            int came = 0;
            if (lane == 0) came = atomicAdd(p.arrivals + head, 1);
            came = __shfl_sync(0xffffffffu, came, 0);
            if (came == parts - 1) {
                if (lane == 0) p.arrivals[head] = 0;
                __threadfence();
                float2 sum = make_float2(0.0f, 0.0f);
                top = -INFINITY;
                mass = 0.0f;
#pragma unroll 1
                for (int from = 0; from < parts; from += 8) {
                    float2 v[8], m[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int i = min(from + j, parts - 1), who = total >= warps ? first + i : warp_of(start + i);
                        const float* src = p.part + (size_t)(who * 2 + (i == 0)) * PART_FLOATS;
                        v[j] = reinterpret_cast<const float2*>(src)[lane];
                        m[j] = *reinterpret_cast<const float2*>(src + 64);
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (from + j >= parts || m[j].x == -INFINITY) continue;
                        const float most = fmaxf(top, m[j].x), decay = top == most ? 1.0f : tf_ex2_ftz(top - most), f = tf_ex2_ftz(m[j].x - most);
                        top = most;
                        mass = mass * decay + f * m[j].y;
                        sum = make_float2(sum.x * decay + f * v[j].x, sum.y * decay + f * v[j].y);
                    }
                }
                const float inv = 1.0f / fmaxf(mass, 1e-20f);
                store2(out + lane * 2, sum.x * inv, sum.y * inv);
            }
        }
        at.from += n;
        at.count -= n;
        at.u = end;
        if (end == units) {
            at.u = 0;
            if (++at.h == H) { at.h = 0; ++at.b; }
        }
    }
}

// ---------------------------------------------------------------- one text, one warp
constexpr int N4 = D / 128;  // float4 of a row for each lane

__device__ __forceinline__ void normalize(float4 (&v)[N4], const float* gain, const float* shift, float eps) {
    const int lane = (int)threadIdx.x & 31;
    float4 g[N4], o[N4];
    float sum = 0.0f, square = 0.0f;
#pragma unroll
    for (int i = 0; i < N4; ++i) {
        g[i] = reinterpret_cast<const float4*>(gain)[lane + 32 * i];
        if constexpr (!RMS) o[i] = reinterpret_cast<const float4*>(shift)[lane + 32 * i];
        else o[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sum += v[i].x + v[i].y + v[i].z + v[i].w;
        square += tf_dot4(v[i], v[i]);
    }
    const float mean = RMS ? 0.0f : tf_warp_sum(sum) / D;
    square = tf_warp_sum(square) / D;
    const float inv = rsqrtf((RMS ? square : fmaxf(square - mean * mean, 0.0f)) + eps);
#pragma unroll
    for (int i = 0; i < N4; ++i)
        v[i] = make_float4((v[i].x - mean) * inv * g[i].x + o[i].x, (v[i].y - mean) * inv * g[i].y + o[i].y,
                           (v[i].z - mean) * inv * g[i].z + o[i].z, (v[i].w - mean) * inv * g[i].w + o[i].w);
}

// Row b for screen(): x = scale * (128 * high + low) but for a rest whose length is measured.
__device__ __forceinline__ void slice(const Params& p, int b, float4 (&v)[N4]) {
    const int lane = (int)threadIdx.x & 31;
    float top = 0.0f, square = 0.0f, rest = 0.0f;
#pragma unroll
    for (int i = 0; i < N4; ++i) {
        const float4 c = load4(p.columns + lane * 4 + 128 * i);
        v[i] = make_float4(v[i].x * c.x, v[i].y * c.y, v[i].z * c.z, v[i].w * c.w);
    }
#pragma unroll
    for (int i = 0; i < N4; ++i) top = fmaxf(top, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    const float scale = fmaxf(tf_warp_max(top), 1e-20f) / (127.0f * 128.0f);
#pragma unroll
    for (int i = 0; i < N4; ++i) {
        const float x[4] = { v[i].x, v[i].y, v[i].z, v[i].w };
        unsigned high = 0u, low = 0u;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int q = max(-127 * 128, min(127 * 128, (int)rintf(x[c] / scale))), l = ((q + 64) & 127) - 64;
            const float left = fmaf(-scale, (float)q, x[c]);
            high |= ((unsigned)((q - l) >> 7) & 255u) << (8 * c);
            low |= ((unsigned)l & 255u) << (8 * c);
            square += x[c] * x[c];
            rest += left * left;
        }
        reinterpret_cast<unsigned*>(p.x8 + (size_t)b * 2 * D)[lane + 32 * i] = high;
        reinterpret_cast<unsigned*>(p.x8 + ((size_t)b * 2 + 1) * D)[lane + 32 * i] = low;
    }
    square = sqrtf(tf_warp_sum(square));
    rest = sqrtf(tf_warp_sum(rest));
    // No row of head6 is longer than sqrt(D) * 128 of its scale. 1e-5 is for the rounding of all sums.
    if (lane == 0) p.x8_text[b] = make_float4(scale, square, (rest + 1e-5f * square) * sqrtf((float)D) * 128.5f, 0.0f);
}

// Row b of the residual after the `before` norm, and what the next product reads: the same after the `after` norm.
template <bool SIX>
__device__ __forceinline__ void leave(const Params& p, int b, float4 (&v)[N4], const float* before_w, const float* before_b,
                                      const float* after_w, const float* after_b, bool last = false) {
    const int lane = (int)threadIdx.x & 31;
    if (before_w) normalize(v, before_w, before_b, p.eps);
#pragma unroll
    for (int i = 0; i < N4; ++i) reinterpret_cast<float4*>(p.x + (size_t)b * D)[lane + 32 * i] = v[i];
    if (after_w) normalize(v, after_w, after_b, p.eps);
#pragma unroll
    for (int i = 0; i < N4; ++i) store4(p.xn + (size_t)b * D + lane * 4 + 128 * i, v[i]);
    if constexpr (SIX) {
        if (!last || !p.head6) return;
#pragma unroll
        for (int i = 0; i < N4; ++i) if constexpr (!F32) v[i] = wide(tf_pack_float4_u2(v[i]));
        slice(p, b, v);
    }
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

// Adds a product to the residual of row b, with its bias and the norm that follows.
template <bool SIX>
__device__ __forceinline__ void settle(const Params& p, int l, int kind, int b) {
    const int lane = (int)threadIdx.x & 31, parts = kind == FC2 ? PARTS : 1, j = kind / 2;
    const float4* bias = reinterpret_cast<const float4*>(p.layer[l].bias[kind]);
    float4 v[N4];
#pragma unroll
    for (int i = 0; i < N4; ++i) v[i] = reinterpret_cast<const float4*>(p.x + (size_t)b * D)[lane + 32 * i];
#pragma unroll 1
    for (int q = 0; q < parts; q += 2) {
        float4 s[2][N4];
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < N4; ++i)
                s[e][i] = q + e < parts ? reinterpret_cast<const float4*>(p.sum + (size_t)((q + e) * p.B + b) * D)[lane + 32 * i]
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int i = 0; i < N4; ++i) v[i] = add4(v[i], add4(s[0][i], s[1][i]));
    }
    if (bias) {
        float4 o[N4];
#pragma unroll
        for (int i = 0; i < N4; ++i) o[i] = bias[lane + 32 * i];
#pragma unroll
        for (int i = 0; i < N4; ++i) v[i] = add4(v[i], o[i]);
    }
    const bool last = kind == FC2 && l + 1 == T5S_LAYERS;
    const float *w, *s;
    if (!PRE) { w = p.layer[l].norm_w[j]; s = p.layer[l].norm_b[j]; }
    else if (last) { w = p.last_w; s = p.last_b; }
    else { const Layer& n = p.layer[kind == FC2 ? l + 1 : l]; w = n.norm_w[kind == FC2 ? 0 : j + 1]; s = n.norm_b[kind == FC2 ? 0 : j + 1]; }
    leave<SIX>(p, b, v, PRE ? nullptr : w, s, PRE ? w : nullptr, s, last);
}

// The token of text b at this position goes into row `row` of the decoder. `out` has the tokens of the text up to there.
__device__ __forceinline__ void enter(const Params& p, int row, int b, int pos) {
    const int lane = (int)threadIdx.x & 31, token = p.tokens[b];
    if (p.ngram > 0) {  // tokens that would repeat an n-gram, as NoRepeatNGramLogitsProcessor finds them
        const int *seen = p.out + (size_t)b * p.total_steps, len = pos + 1, n = p.ngram;
        int *list = p.bans + (size_t)b * (p.total_steps + 1), count = 0;
#pragma unroll 1
        for (int from = 0; from + n <= len; from += 32) {
            const int i = from + lane;
            bool same = i + n <= len;
            for (int k = 0; same && k < n - 1; ++k) same = seen[i + k] == seen[len - (n - 1) + k];
            const unsigned who = __ballot_sync(0xffffffffu, same);
            if (same) list[1 + count + __popc(who & ((1u << lane) - 1u))] = seen[i + n - 1];
            count += __popc(who);
        }
        if (lane == 0) list[0] = count;
    }
    const Real* e = p.embed + (size_t)min(max(token, 0), p.V - 1) * D;
    const float* place = p.place ? p.place + (size_t)min(max(pos + p.pos_offset, 0), p.max_pos - 1) * D : nullptr;
    float4 v[N4];
#pragma unroll
    for (int i = 0; i < N4; ++i) {
        const float4 z = wide(load4(e + lane * 4 + 128 * i));
        const float4 o = place ? reinterpret_cast<const float4*>(place)[lane + 32 * i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v[i] = make_float4(z.x * p.embed_scale + o.x, z.y * p.embed_scale + o.y, z.z * p.embed_scale + o.z, z.w * p.embed_scale + o.w);
    }
    leave<false>(p, row, v, p.first_w, p.first_b, PRE ? p.layer[0].norm_w[0] : nullptr, p.layer[0].norm_b[0]);
}

// ForcedEOS runs after ForcedBOS in Transformers, so it wins where both apply.
__device__ __forceinline__ int forced_token(const Params& p, int pos) {
    if (p.forced_eos >= 0 && pos + 1 == p.max_new) return p.forced_eos;
    return pos == 0 ? p.forced_bos : -1;
}

// The token of text b, which is in row `row`, after position pos
__device__ __forceinline__ void choose(const Params& p, int row, int b, int pos) {
    const int lane = (int)threadIdx.x & 31, blocks = (int)gridDim.x;
    int token = forced_token(p, pos);
    if (token < 0) {
        Best best = { -INFINITY, 0 };
        for (int i = lane; i < blocks; i += 32) {
            const float2 z = p.best[(size_t)row * blocks + i];
            const Best c = { z.x, __float_as_int(z.y) };
            if (before(c, best)) best = c;
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const Best o = { __shfl_xor_sync(0xffffffffu, best.value, s), __shfl_xor_sync(0xffffffffu, best.token, s) };
            if (before(o, best)) best = o;
        }
        token = best.token;
    }
    if (lane == 0) {
        p.tokens[b] = token;
        p.out[(size_t)b * p.total_steps + pos + 1] = token;
        if (token == p.eos) p.finished[b] = 1;
    }
}

template <int G>
__device__ __forceinline__ void steps(const Params& p) {
    __shared__ __align__(16) float shared[WARPS * (F32 ? 8 * G < 32 ? 64 : 128 : 128 * (G == 4 ? TALL : 1) * ((G + 1) / 2))];
    __shared__ int text_of[MAX_ROWS], keys_of[MAX_ROWS];
    __shared__ Best tops[WARPS * MAX_ROWS];
    constexpr bool SIX = 8 * G <= SCREEN;
    if (*p.done_len > 0) return;
    const int tid = (int)threadIdx.x, lane = tid & 31, warps = (int)gridDim.x * WARPS, own = (int)blockIdx.x * WARPS + (tid >> 5);
    int pos = *p.step, row = -1;  // the row that this warp has: they are spread over the warps of all blocks
    unsigned target = 0;
    Live live = { 0, 0u, text_of, keys_of };
    Walk cross = {};
    const auto units = [&](int b) { return (keys_of[b] + 3) / 4; };
    const auto gather = [&] {  // after a barrier: which texts are still in work
        const unsigned now = __ballot_sync(0xffffffffu, lane < p.B && p.finished[lane < p.B ? lane : 0] == 0);
        if (now == live.mask) return;
        __syncthreads();
        live.mask = now;
        live.rows = __popc(now);
        if (tid < 32 && (now >> lane & 1u)) {
            const int r = __popc(now & ((1u << lane) - 1u));
            text_of[r] = lane;
            keys_of[r] = max(p.lens[lane], 1);  // a text without any attended key keeps one, which the mask leaves out
        }
        __syncthreads();
        if (now == 0u) return;
        row = (own * live.rows + warps - 1) / warps;
        if (row >= live.rows || row * warps / live.rows != own) row = -1;
        int total = 0, most = 0;
        for (int b = 0; b < live.rows; ++b) {
            total += units(b) * H;
            most = max(most, units(b));
        }
        cross = share(live.rows, total, most, units);
    };
    gather();
    bool done = live.rows == 0;
#pragma unroll 1
    for (int t = 0; t < p.run && !done; ++t) {
        if (row >= 0) enter(p, row, text_of[row], pos);
        if (SIX && blockIdx.x == 0 && tid < MAX_ROWS) p.low[tid] = ordered(-INFINITY);
        grid_sync(p.arrived, target);
        const bool forced = forced_token(p, pos) >= 0;  // then nobody looks at the scores
        int l = 0, kind = QKV;
#pragma unroll 1
        for (;;) {
            if (kind == SELF_OUT || kind == CROSS_OUT) {
                const bool self = kind == SELF_OUT;
                const int n = pos / 4 + 1;
                attend(p, live, l, pos, self, self ? share(live.rows, live.rows * H * n, n, [n](int) { return n; }) : cross);
                grid_sync(p.arrived, target);
            }
            Best best[G];
            if constexpr (SIX) {
                if (kind == HEAD && p.head6) {
                    __shared__ Others others;
                    Found found[G];
#pragma unroll
                    for (int h = 0; h < G; ++h) found[h] = { -INFINITY, { -INFINITY, -INFINITY }, { 0, 0 } };
                    int* lows = reinterpret_cast<int*>(shared);
                    if (tid < MAX_ROWS) lows[tid] = ordered(-INFINITY);
                    if (tid == 0) others.count = 0u;
                    __syncthreads();
                    screen<G, false>(p, live, pos, found, best, lows, others);
                    ask<SIX>(p, matrix<SIX>(p, 0, QKV));
                    __syncthreads();
                    if (tid < live.rows) atomicMax(p.low + tid, lows[tid]);
                    grid_sync(p.arrived, target);
                    pick<G>(p, live, pos, found, best, lows, others);
                    block_best<G, 4>(live, best, tops, p.best);
                    grid_sync(p.arrived, target);
                    break;
                }
            }
            const Matrix m = matrix<SIX>(p, l, kind);
#pragma unroll
            for (int h = 0; h < G; ++h) best[h] = { -INFINITY, 0 };
            multiply<G>(p, live, m, l, pos, best, shared);
            const bool end = kind == FC2 && l + 1 == T5S_LAYERS;
            // The weights of the next product come into L2 during the barrier and what is before them.
            if (kind == HEAD || (end && forced)) ask<SIX>(p, matrix<SIX>(p, 0, QKV));
            else if (end) ask<SIX>(p, matrix<SIX>(p, l, SIX && p.head6 ? HEAD6 : HEAD));
            else ask<SIX>(p, kind == FC2 ? matrix<SIX>(p, l + 1, QKV) : matrix<SIX>(p, l, kind + 1));
            if (kind == HEAD) block_best<F32 ? 1 : G, F32 ? 4 / G : 4>(live, best, tops, p.best);
            grid_sync(p.arrived, target);
            if (kind == HEAD || (end && forced)) break;
            if (kind & 1) {
                if (row >= 0) settle<SIX>(p, l, kind, row);
                grid_sync(p.arrived, target);
            }
            if (++kind == HEAD && !end) { kind = QKV; ++l; }
        }
        if (row >= 0) choose(p, row, text_of[row], pos);
        if (blockIdx.x == 0 && tid < p.B && !(live.mask >> lane & 1u)) p.out[(size_t)tid * p.total_steps + pos + 1] = p.pad;
        grid_sync(p.arrived, target);
        ++pos;
        gather();
        done = pos >= p.max_new || live.rows == 0;
    }
    __syncthreads();
    if (tid != 0) return;
    if (blockIdx.x == 0) {
        *p.step = pos;
        if (done) {
            *p.all_done = 1;
            *p.done_len = pos + 1;
        }
        __threadfence();
    }
    atomicInc(p.arrived, target + gridDim.x - 1);  // the last one leaves zero for the next launch
}

}  // namespace t5s

// 128 channels of FP32 weights without their last eight bits, a warp for each, as load3() reads them.
extern "C" __global__ void t5b_steps_pack(const float* __restrict__ from, char* __restrict__ to, int pieces) {
    const int lane = (int)threadIdx.x & 31, piece = (int)(blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5));
    if (piece >= pieces) return;
    const uint4 v = reinterpret_cast<const uint4*>(from + (size_t)piece * 128)[lane];
    const unsigned w[4] = { v.x + 128u, v.y + 128u, v.z + 128u, v.w + 128u };  // to the nearest
    to += (size_t)piece * 384;
    reinterpret_cast<uint2*>(to)[lane] = make_uint2(w[0] >> 16 | (w[1] & 0xffff0000u), w[2] >> 16 | (w[3] & 0xffff0000u));
    reinterpret_cast<unsigned*>(to + 256)[lane] = (w[0] >> 8 & 0xffu) | (w[1] & 0xff00u) | (w[2] << 8 & 0xff0000u) | (w[3] << 16 & 0xff000000u);
}

// Params::columns from up to 4096 rows of the vocabulary and the gain of the last norm, a thread for each channel
extern "C" __global__ void t5b_screen_columns(const __half* __restrict__ head, const float* __restrict__ gain, float* __restrict__ to, int V) {
    using namespace t5s;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x), step = max(1, V / 4096), rows = min(V, 4096);
    if (c >= D) return;
    float square = 0.0f;
#pragma unroll 8
    for (int i = 0; i < rows; ++i) {
        const float v = __half2float(head[(size_t)i * step * D + c]);
        square += v * v;
    }
    to[c] = powf(fmaxf(square / rows, 1e-12f), 0.35f) / powf(fmaxf(gain ? fabsf(gain[c]) : 1.0f, 1e-6f), 0.35f);
}

// The rows of the vocabulary in six bits as load6() reads them, a warp for each. Of seven sizes of a step it takes the one that leaves
// least: large values are cut off where that helps the others.
extern "C" __global__ void t5b_screen_pack(const __half* __restrict__ head, const float* __restrict__ columns, unsigned char* __restrict__ to,
                                           float2* __restrict__ rows, int V) {
    using namespace t5s;
    const int lane = (int)threadIdx.x & 31, r = (int)(blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5)), t = lane & 3, eighth = lane >> 2;
    constexpr int PIECES = D / 128;
    if (r >= V) return;
    // Eight lanes would do for a piece of 128 channels with 16 each: lanes 0 to 7 have words 0 to 7 of the first piece, and so on.
    const auto nearest = [](float v, unsigned lower) {  // a byte with these lower two bits
        const int q = (int)rintf((v - (float)lower) * 0.25f) * 4 + (int)lower;
        return max(-128 + (int)lower, min(124 + (int)lower, q));
    };
    // A lane has a group of 16 channels of each piece in turn: four numbers of each of the words that belong together.
    float top = 0.0f;
#pragma unroll
    for (int i = 0; i < D / 128; ++i) {
        const float4 h = wide(load4(head + (size_t)r * D + lane * 4 + 128 * i)), c = load4(columns + lane * 4 + 128 * i);
        top = fmaxf(top, fmaxf(fmaxf(fabsf(h.x / c.x), fabsf(h.y / c.y)), fmaxf(fabsf(h.z / c.z), fabsf(h.w / c.w))));
    }
    top = fmaxf(tf_warp_max(top), 1e-20f);
    float best = INFINITY, scale = 0.0f;
#pragma unroll 1
    for (int turn = 0; turn <= 7; ++turn) {  // the last one writes
        const float size = turn < 7 ? top * (1.0f - 0.1f * turn) / 124.0f : scale;
        float rest = 0.0f;
#pragma unroll 1
        for (int piece = 0; piece < PIECES; ++piece) {
            // Group `eighth` of 16 channels, byte lane % 4 of its four words
            const int at = piece * 128 + eighth * 16 + t;
            float v[4];
            int q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __half2float(head[(size_t)r * D + at + 4 * i]) / columns[at + 4 * i] / size;
            q[3] = nearest(v[3], 0u);
            const unsigned last = (unsigned)q[3] >> 2 & 63u;
#pragma unroll
            for (int i = 0; i < 3; ++i) q[i] = nearest(v[i], last >> 2 * i & 3u);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float left = (v[i] - (float)q[i]) * size; rest += left * left; }
            if (turn == 7) {
                // Words of groups 0 to 3 are the first three of lanes 0 to 3, those of groups 4 to 7 the other three
                unsigned char* out = to + (size_t)r * ROW6 + piece * 96;
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int word = eighth < 4 ? eighth * 4 + i : i == 0 ? (eighth - 4) * 4 + 3 : 16 + (eighth - 4) * 2 + i - 1;
                    out[word * 4 + t] = (unsigned char)q[i];
                }
            }
        }
        rest = tf_warp_sum(rest);
        if (turn < 7 && rest < best) { best = rest; scale = size; }
    }
    if (lane == 0) rows[r] = make_float2(scale, sqrtf(best) * 1.00001f);
}

extern "C" __global__ void __launch_bounds__(256) t5b_steps_8(__grid_constant__ const t5s::Params p) { t5s::steps<1>(p); }
extern "C" __global__ void __launch_bounds__(256) t5b_steps_16(__grid_constant__ const t5s::Params p) { t5s::steps<2>(p); }
extern "C" __global__ void __launch_bounds__(256) t5b_steps_32(__grid_constant__ const t5s::Params p) { t5s::steps<4>(p); }
