// SPDX-License-Identifier: MIT
// Multi-head attention of many queries, shared by the Metal engines: attn_pairs is the loop, tiled_attn the kernel of
// TiledAttention (tf_metal_attn.h). An engine whose keys and values lie differently writes its own struct for attn_pairs.
#include <metal_stdlib>
using namespace metal;

#define ATTN_EACH(i, n) _Pragma("clang loop unroll(full)") for (int i = 0; i < (n); ++i)
constant float ATTN_LOG2E = 1.4426950408889634f;
constant float ATTN_NEVER = -1e30f; // the score of a key that a query must not see

// The two elements that a lane holds of an 8x8 SIMD-group matrix: columns col and col + 1 of one row. Apple's MLX relies on
// the same places (steel/attn/mma.h); test_tiled_attn.mm compares the results on the GPU it runs on.
inline int attn_row(uint lane) { return int((lane >> 1) & 3) | int((lane >> 2) & 4); }
inline int attn_col(uint lane) { return int((lane & 1) << 1) | int((lane >> 1) & 4); }
template <typename T> inline thread vec<T, 2>& attn_pair(thread simdgroup_matrix<T, 8, 8>& m) { return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements()); }
// Over the four lanes of a row.
inline float attn_row_max(float x, uint lane) { x = max(x, simd_shuffle(x, ushort(lane ^ 1))); return max(x, simd_shuffle(x, ushort(lane ^ 8))); }
inline float attn_row_sum(float x, uint lane) { x += simd_shuffle(x, ushort(lane ^ 1)); return x + simd_shuffle(x, ushort(lane ^ 8)); }

// One SIMD group: queries q0 ... q0 + QB * 8 - 1 of S_q against keys k_lo ... k_hi - 1 for a head of D channels. Scores, weights
// and sums stay in registers as SIMD-group matrices, so there is no threadgroup memory and no barrier. Every query reads all
// keys, which costs little: the GPU's cache serves them, and 16 queries share each read.
//
// The softmax is a running one with powers of two. A row's weights are exp2(score - base), where base is some earlier score of
// the row, not its largest: weights may grow up to 2^60, and only then does the base move. FP32 sums hold that range.
//
// Head: pair query(i, c), number key(i, c) and pair value(i, c) read channels c (and c + 1) of a row, where number is half or
// float and pair a vector of two; float2 scores(s, i, a, b)
// turns two products into scores in powers of two (ATTN_NEVER hides a key); write(i, c, y) takes channels c and c + 1.
template <int D, int QB, int KB, typename Head>
inline void attn_pairs(thread const Head& head, int q0, int S_q, int k_lo, int k_hi, uint lane)
{
    static_assert(D % 8 == 0, "whole matrices only");
    using T = typename Head::number;
    using T2 = vec<T, 2>;
    using M = simdgroup_matrix<T, 8, 8>;
    constexpr int D8 = D / 8;
    const int row = attn_row(lane), col = attn_col(lane), last = k_hi - 1;
    M q[QB][D8];
    simdgroup_float8x8 y[QB][D8];
    float base[QB], total[QB];
    ATTN_EACH(r, QB) {
        const int i = min(q0 + r * 8 + row, S_q - 1);
        ATTN_EACH(d, D8) { attn_pair(q[r][d]) = head.query(i, d * 8 + col); attn_pair(y[r][d]) = float2(0.0f); }
        base[r] = ATTN_NEVER; total[r] = 0.0f;
    }
    for (int k0 = k_lo; k0 < k_hi; k0 += KB * 8) {
        simdgroup_float8x8 s[QB][KB];
        ATTN_EACH(r, QB) ATTN_EACH(n, KB) attn_pair(s[r][n]) = float2(0.0f);
        ATTN_EACH(n, KB) {
            const int a = min(k0 + n * 8 + col, last), b = min(k0 + n * 8 + col + 1, last);
            ATTN_EACH(d, D8) {
                M k;
                attn_pair(k) = T2(head.key(a, d * 8 + row), head.key(b, d * 8 + row));
                ATTN_EACH(r, QB) simdgroup_multiply_accumulate(s[r][n], q[r][d], k, s[r][n]);
            }
        }
        float high = 0.0f;
        ATTN_EACH(r, QB) ATTN_EACH(n, KB) {
            const int key = k0 + n * 8 + col;
            float2 e = head.scores(attn_pair(s[r][n]), min(q0 + r * 8 + row, S_q - 1), min(key, last), min(key + 1, last));
            e = select(e, float2(ATTN_NEVER), int2(key, key + 1) > last);
            attn_pair(s[r][n]) = e;
            high = max(high, max(e.x, e.y) - base[r]);
        }
        if (simd_max(high) > 60.0f) {
            ATTN_EACH(r, QB) {
                float top = base[r];
                ATTN_EACH(n, KB) top = max(top, max(attn_pair(s[r][n]).x, attn_pair(s[r][n]).y));
                top = attn_row_max(top, lane);
                const float shrink = fast::exp2(max(base[r] - top, -200.0f));
                ATTN_EACH(d, D8) attn_pair(y[r][d]) *= shrink;
                total[r] *= shrink; base[r] = top;
            }
        }
        ATTN_EACH(r, QB) ATTN_EACH(n, KB) {
            const float2 e = attn_pair(s[r][n]);
            // A score that is no number stays one: a model with broken weights must not get a plausible answer.
            const float2 w = select(fast::exp2(e - base[r]), float2(0.0f), e < 0.5f * ATTN_NEVER);
            attn_pair(s[r][n]) = w;
            total[r] += w.x + w.y;
        }
        ATTN_EACH(n, KB) {
            const int i = min(k0 + n * 8 + row, last);
            ATTN_EACH(d, D8) {
                M v;
                attn_pair(v) = head.value(i, d * 8 + col);
                ATTN_EACH(r, QB) simdgroup_multiply_accumulate(y[r][d], s[r][n], v, y[r][d]);
            }
        }
    }
    ATTN_EACH(r, QB) {
        const int i = q0 + r * 8 + row;
        const float all = max(attn_row_sum(total[r], lane), 1e-20f);
        if (i < S_q) ATTN_EACH(d, D8) head.write(i, d * 8 + col, attn_pair(y[r][d]) / all);
    }
}

// Strides count values. Q: [b][query][head], K and V: [b][head / kv_share][key], Out: [b][query][head]. q_pos is the
// position of the first query among the keys. The constants say which of the options hold.
struct TiledAttnParams {
    int B, S_q, S_k, H, kv_share, q_row, q_head, q_batch, kv_row, kv_head, kv_batch, q_pos, is_causal, rel_row, rel_zero, has_gate, has_bias, has_table, masks, hide_row;
    float scale;
};
constant bool ATTN_CAUSAL [[function_constant(60)]]; // is_causal: a query sees the keys up to its own position
constant bool ATTN_REL [[function_constant(61)]];    // rel_row > 0: adds rel[head][rel_zero + key - query] to the scores
constant bool ATTN_GATE [[function_constant(62)]];   // has_gate: times gate[b][head][query]
constant bool ATTN_BIAS [[function_constant(63)]];   // has_bias: adds bias[Q, K, V][head] to the inputs
constant bool ATTN_TABLE [[function_constant(64)]];  // has_table: adds rel[head][query][key] to the scores
constant bool ATTN_MASKS [[function_constant(65)]];  // masks > 0: and gate[b % masks][query][key] (Swin windows)
constant bool ATTN_HIDE [[function_constant(66)]];   // hide_row > 0: leaves out the keys with mask[b][key] = 0; those from hide_row on are all wanted

template <typename T>
struct AttnRows {
    using number = T;
    using pair = vec<T, 2>;
    device const T *q, *k, *v;
    device T* out;
    device const float *rel, *gate, *bias_q, *bias_v;
    device const int* mask;
    int q_row, kv_row, out_row, q_pos, S_k, hide_row;
    float scale;

    pair query(int i, int c) const {
        const pair x = *(device const pair*)(q + size_t(i) * q_row + c);
        return ATTN_BIAS ? pair(float2(x) + *(device const packed_float2*)(bias_q + c)) : x;
    }
    // The bias of K adds the same number to all scores of a query, which the softmax takes out again.
    T key(int i, int c) const { return k[size_t(i) * kv_row + c]; }
    // What stands behind a hidden key may be anything.
    pair value(int i, int c) const { const pair x = *(device const pair*)(v + size_t(i) * kv_row + c); return seen(i) ? x : pair(0); }
    bool seen(int i) const { return !ATTN_HIDE || i >= hide_row || mask[min(i, hide_row - 1)] != 0; }
    float2 scores(float2 s, int i, int a, int b) const {
        s *= scale;
        if (ATTN_REL) {
            device const float* at = rel - (q_pos + i);
            s += ATTN_LOG2E * (ATTN_GATE ? gate[i] : 1.0f) * float2(at[a], at[b]);
        }
        if (ATTN_TABLE) s += ATTN_LOG2E * float2(rel[size_t(i) * S_k + a], rel[size_t(i) * S_k + b]);
        if (ATTN_MASKS) s += ATTN_LOG2E * float2(gate[size_t(i) * S_k + a], gate[size_t(i) * S_k + b]);
        if (ATTN_HIDE) s = select(float2(ATTN_NEVER), s, bool2(seen(a), seen(b)));
        return ATTN_CAUSAL ? select(s, float2(ATTN_NEVER), int2(a, b) > q_pos + i) : s;
    }
    // The weights add up to one, so the bias of V may come last.
    void write(int i, int c, float2 y) const {
        *(device pair*)(out + size_t(i) * out_row + c) = pair(ATTN_BIAS ? y + *(device const packed_float2*)(bias_v + c) : y);
    }
};

// Grid: [(S_q + QB * 8 - 1) / (QB * 8), H, B], 32 threads.
template <typename T, int D, int QB, int KB>
kernel void tiled_attn(
    device const T* Q [[buffer(0)]],
    device const T* K [[buffer(1)]],
    device const T* V [[buffer(2)]],
    device T* Out [[buffer(3)]],
    constant TiledAttnParams& p [[buffer(4)]],
    device const float* rel [[buffer(5)]],
    device const float* gate [[buffer(6)]],
    device const float* bias [[buffer(7)]],
    device const int* mask [[buffer(8)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int q0 = int(at.x) * QB * 8, h = int(at.y), b = int(at.z), wide = p.H * D;
    const size_t kv = size_t(b) * p.kv_batch + size_t(h / p.kv_share) * p.kv_head;
    AttnRows<T> head;
    head.q = Q + size_t(b) * p.q_batch + size_t(h) * p.q_head; head.k = K + kv; head.v = V + kv;
    head.out = Out + size_t(b) * p.S_q * wide + h * D;
    head.rel = rel + (ATTN_TABLE ? size_t(h) * p.S_q * p.S_k : size_t(h) * p.rel_row + p.rel_zero);
    head.gate = gate + (ATTN_MASKS ? size_t(b % max(p.masks, 1)) * p.S_q * p.S_k : (size_t(b) * p.H + h) * p.S_q);
    head.mask = mask + (ATTN_HIDE ? size_t(b) * p.hide_row : 0); head.hide_row = p.hide_row;
    head.bias_q = bias + h * D; head.bias_v = bias + 2 * wide + h * D;
    head.q_row = p.q_row; head.kv_row = p.kv_row; head.out_row = wide; head.q_pos = p.q_pos; head.S_k = p.S_k;
    head.scale = p.scale * ATTN_LOG2E;
    attn_pairs<D, QB, KB>(head, q0, p.S_q, 0, ATTN_CAUSAL ? min(p.S_k, p.q_pos + q0 + QB * 8) : p.S_k, lane);
}

#define TILED_ATTN(D, QB, KB, T, NAME) \
template [[host_name("tiled_attn_hd" #D "_" #NAME)]] kernel decltype(tiled_attn<T, D, QB, KB>) tiled_attn<T, D, QB, KB>;
TILED_ATTN(24, 2, 4, half, f16)
TILED_ATTN(32, 2, 4, half, f16)
TILED_ATTN(40, 2, 2, half, f16)
TILED_ATTN(64, 2, 2, half, f16)
TILED_ATTN(64, 2, 2, float, f32)
TILED_ATTN(80, 1, 4, half, f16)
TILED_ATTN(128, 1, 2, half, f16)
TILED_ATTN(160, 1, 2, half, f16)
#undef TILED_ATTN
