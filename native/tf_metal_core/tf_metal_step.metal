// SPDX-License-Identifier: MIT
// tinyfused shared kernels of a decoder step: the attention of single queries to a cache and the choice of the next token.
#include <metal_stdlib>
using namespace metal;

// Attention of single queries, as in a decoder step. The caches are laid out as [b][head / kv_share][position].
// Two positions of a cache lie across the lanes of a SIMD group, so its 32 keys are 16 loads of whole cache lines, and all
// of them are on their way together. No load stands behind a condition: the GPU would wait for each one before the next.
// T is the type of the queries and answers, C the one of the caches. WHOLE heads have 64 channels, the others p.head (a multiple of 4, at
// most 64), one after another in Q and Out, and their keys lie p.kv_row values apart.
// rel_row > 0 adds rel[head][rel_zero + key - query] to the scores. mask_row > 0 leaves out the keys with mask[b][key] = 0;
// keys from mask_row on are all wanted. Rows with done[b] != 0 need no answer. q_pos is the position of the first query among
// the keys.
struct StepAttnParams { int B, S_q, S_k, H, kv_share, kv_max, q_row, parts, q_pos, is_causal, rel_row, rel_zero, mask_row, has_done; float scale; int head, kv_row; };

// Grid: [parts, S_q * H, B]. A part is 32 keys for each SIMD group of the thread group, which has at most 4.
// A single part writes Out. More of them write part_o and part_ml for step_attn_merge.
template <typename T, typename C, bool WHOLE>
kernel void step_attn(
    device const T* Q [[buffer(0)]],
    device const C* K [[buffer(1)]],
    device const C* V [[buffer(2)]],
    device T* Out [[buffer(3)]],
    constant StepAttnParams& p [[buffer(4)]],
    device const float* rel [[buffer(5)]],
    device const int* mask [[buffer(6)]],
    device const int* done [[buffer(7)]],
    device float4* part_o [[buffer(8)]],
    device float2* part_ml [[buffer(9)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int part = int(bid.x), sq = int(bid.y) / p.H, h = int(bid.y) - sq * p.H, b = int(bid.z);
    if (p.has_done && done[b] != 0) return;
    const int abs_q = p.q_pos + sq, k_end = p.is_causal ? min(p.S_k, abs_q + 1) : p.S_k;
    const int k0 = (part * int(nsg) + int(sg)) * 32, upper = int(lane) >> 4, key = k0 + int(lane), last = p.kv_max - 1;
    const int width = WHOLE ? 64 : p.head, apart = WHOLE ? 16 : p.kv_row >> 2, four = min(int(lane & 15), WHOLE ? 15 : (width >> 2) - 1);
    const bool in = WHOLE || int(lane & 15) == four;  // the other lanes have no channel
    const size_t head = (size_t(b) * (p.H / p.kv_share) + h / p.kv_share) * p.kv_max * apart + four;
    device const vec<C, 4>* kr = (device const vec<C, 4>*)K + head;
    device const vec<C, 4>* vr = (device const vec<C, 4>*)V + head;
    float4 q = float4(((device const vec<T, 4>*)(Q + (size_t(b) * p.S_q + sq) * p.q_row + h * width))[four]);
    if (!WHOLE) q = select(float4(0.0f), q, in);
    const int kept = mask[p.mask_row > 0 ? size_t(b) * p.mask_row + min(key, p.mask_row - 1) : 0];
    const float shift = rel[p.rel_row > 0 ? size_t(h) * p.rel_row + clamp(p.rel_zero + key - abs_q, 0, p.rel_row - 1) : 0];
    vec<C, 4> row[16];
    _Pragma("unroll")
    for (int i = 0; i < 16; ++i) row[i] = kr[min(k0 + 2 * i + upper, last) * apart];

    float s = 0.0f;
    _Pragma("unroll")
    for (int i = 0; i < 16; ++i) {
        const float d = dot(q, float4(row[i]));
        const float2 two = simd_sum(upper == 0 ? float2(d, 0.0f) : float2(0.0f, d));
        if (int(lane) >> 1 == i) s = (lane & 1) ? two.y : two.x;
    }
    s = s * p.scale + (p.rel_row > 0 ? shift : 0.0f);
    const bool ok = key < k_end && (key >= p.mask_row || kept != 0);
    s = ok ? s : -INFINITY;

    threadgroup float tops[4], sums[4];
    threadgroup float4 rows[4][16];
    float top = simd_max(s);
    if (nsg > 1) {
        if (lane == 0) tops[sg] = top;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        top = tops[0];
        for (uint i = 1; i < nsg; ++i) top = max(top, tops[i]);
    }
    const float w = ok ? exp(max(s - top, -80.0f)) : 0.0f;
    float total = simd_sum(w);
    _Pragma("unroll")
    for (int i = 0; i < 16; ++i) row[i] = vr[min(k0 + 2 * i + upper, last) * apart];
    float4 y = float4(0.0f);
    _Pragma("unroll")
    for (int i = 0; i < 16; ++i) {
        const float share = simd_shuffle(w, ushort(2 * i + upper));
        y += share * float4(share > 0.0f ? row[i] : vec<C, 4>(0));  // what stands behind the last key or under the mask may be anything
    }
    y += simd_shuffle(y, ushort(lane ^ 16));
    if (nsg > 1) {
        if (lane < 16) rows[sg][lane] = y;
        if (lane == 0) sums[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        y = float4(0.0f);
        total = 0.0f;
        for (uint i = 0; i < nsg; ++i) { y += rows[i][lane & 15]; total += sums[i]; }
    }
    if (lane >= 16) return;
    const size_t at = (size_t(b) * p.S_q + sq) * p.H + h;
    if (p.parts == 1) {
        if (in) ((device vec<T, 4>*)Out)[at * (width >> 2) + lane] = vec<T, 4>(total > 0.0f ? y / total : float4(0.0f));
    } else {
        part_o[(at * p.parts + part) * 16 + lane] = y;
        if (lane == 0) part_ml[at * p.parts + part] = float2(top, total);
    }
}

// Grid: [S_q * H, B], 32 threads. Every lane takes a part; there are at most 32.
template <typename T, bool WHOLE>
kernel void step_attn_merge(
    device T* Out [[buffer(3)]],
    constant StepAttnParams& p [[buffer(4)]],
    device const int* done [[buffer(7)]],
    device const float4* part_o [[buffer(8)]],
    device const float2* part_ml [[buffer(9)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (p.has_done && done[bid.y] != 0) return;
    const size_t at = size_t(bid.y) * p.S_q * p.H + bid.x, mine = at * p.parts + min(int(lane), p.parts - 1);
    const float2 ml = part_ml[mine];
    const bool ok = int(lane) < p.parts && ml.y > 0.0f;  // a part whose keys are all left out has no top
    const float top = simd_max(ok ? ml.x : -INFINITY), w = ok ? exp(max(ml.x - top, -80.0f)) : 0.0f, total = simd_sum(w * ml.y);
    float4 y = float4(0.0f);
    _Pragma("unroll")
    for (int i = 0; i < 16; ++i) {
        const float4 sum = simd_sum(w * part_o[mine * 16 + i]);
        if (int(lane) == i) y = sum;
    }
    const int fours = WHOLE ? 16 : p.head >> 2;
    if (int(lane) < fours) ((device vec<T, 4>*)Out)[at * fours + lane] = vec<T, 4>(total > 0.0f ? y / total : float4(0.0f));
}

template [[host_name("step_attn_hd64_f16")]] kernel decltype(step_attn<half, half, true>) step_attn<half, half, true>;
template [[host_name("step_attn_merge_f16")]] kernel decltype(step_attn_merge<half, true>) step_attn_merge<half, true>;
template [[host_name("step_attn_f32")]] kernel decltype(step_attn<float, float, false>) step_attn<float, float, false>;
template [[host_name("step_attn_f32_f16")]] kernel decltype(step_attn<float, half, false>) step_attn<float, half, false>;
template [[host_name("step_attn_merge_f32")]] kernel decltype(step_attn_merge<float, false>) step_attn_merge<float, false>;

// The next token of a greedy search, the argmax over n of scale * (x . W[n]) + bias[n] with W[N, K] in FP16.
// A small model spends most of its reads on this layer. pick_scan_f16 reads a copy with 8 bits a weight instead, and it knows for
// every token how long the difference e to the FP16 weights is. |x . e| <= |x| |e| bounds the true logit from both sides, so
// only tokens whose upper bound reaches the best lower bound can still win, usually one or two. pick_exact_f16 computes those
// from the FP16 weights. The answer is the one of the full product, of equal logits the lowest token wins.
//
// The copy is in blocks of 32 tokens, one for each lane: Q[block][k / 4][lane], in units of the largest weight of its token.
// unit[n] = (that weight, a little more than |e|).
struct PickParams { int N, K, M, blocks, has_bias, skips; float scale; };
constant int PICK_M [[function_constant(40)]]; // texts for pick_scan_f16, 1 or 2
#define PICK_EACH(i, n) _Pragma("clang loop unroll(full)") for (int i = 0; i < (n); ++i)
#define PICK_NONE -3e38f

// Grid: one SIMD group for each block.
kernel void pick_pack_f16(
    device const half4* W [[buffer(0)]],
    device char4* Q [[buffer(1)]],
    device float2* unit [[buffer(2)]],
    constant PickParams& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(block * 32 + lane), K4 = p.K >> 2;
    device const half4* w = W + size_t(min(n, p.N - 1)) * K4;
    float top = 0.0f;
    for (int k = 0; k < K4; ++k) {
        const float4 v = fabs(float4(w[k]));
        top = max(top, max(max(v.x, v.y), max(v.z, v.w)));
    }
    const float to_int = top > 0.0f ? 127.0f / top : 0.0f;
    for (int k = 0; k < K4; ++k)
        Q[(size_t(block) * K4 + k) * 32 + lane] = char4(clamp(rint(float4(w[k]) * to_int), -127.0f, 127.0f));
    unit[n] = float2(top, 0.0f);
}

// Reads the copy the way pick_scan_f16 does. The second term is for the rounding of the sums themselves.
kernel void pick_error_f16(
    device const half4* W [[buffer(0)]],
    device const rgba8snorm<half4>* Q [[buffer(1)]],
    device float2* unit [[buffer(2)]],
    constant PickParams& p [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int n = int(block * 32 + lane), K4 = p.K >> 2;
    device const half4* w = W + size_t(min(n, p.N - 1)) * K4;
    const float top = unit[n].x;
    float error = 0.0f, length = 0.0f;
    for (int k = 0; k < K4; ++k) {
        const float4 v = float4(w[k]), e = v - float4(half4(Q[(size_t(block) * K4 + k) * 32 + lane])) * top;
        error += dot(e, e);
        length += dot(v, v);
    }
    unit[n].y = 1.001f * sqrt(error) + float(4 * p.K) * 0x1p-24f * sqrt(length);
}

struct PickToken { float scale, error, bias; bool out; };
inline PickToken pick_token(int n, constant PickParams& p, device const float2* unit, device const float* bias, device const uchar* skip_a, device const uchar* skip_b) {
    const int token = min(n, p.N - 1);
    const float2 t = unit[token] * p.scale;
    return { t.x, t.y, p.has_bias ? bias[token] : 0.0f, n >= p.N || ((p.skips & 1) && skip_a[token]) || ((p.skips & 2) && skip_b[token]) };
}

// The lower and the upper bound of a logit from its sum over the copy, for an x of this length.
inline float2 pick_bounds(PickToken t, float sum, float size) {
    const float mid = sum * t.scale + t.bias, r = size * t.error + 1e-6f * fabs(mid);
    return t.out ? float2(PICK_NONE) : float2(mid - r, mid + r);
}

// Leaves the upper bound of every token and, for each block, the largest of them and the best lower bound.
// Grid: one SIMD group for each block.
kernel void pick_scan_f16(
    device const half4* X [[buffer(0)]],
    device const rgba8snorm<half4>* Q [[buffer(1)]],
    device const float2* unit [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const uchar* skip_a [[buffer(4)]], // tokens that must not win, with bit 0 of p.skips
    device const uchar* skip_b [[buffer(5)]], // with bit 1
    device float* upper [[buffer(6)]],        // [M][blocks][32]
    device float* block_upper [[buffer(7)]],  // [M][blocks]
    device float* lower [[buffer(8)]],        // [M][blocks]
    constant PickParams& p [[buffer(9)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int K4 = p.K >> 2, U = 8; // loads that are on their way together
    float sum[2] = {0.0f, 0.0f};
    Q += size_t(block) * K4 * 32 + lane;
    for (int k = 0; k < K4; k += U) {
        half4 w[U];
        PICK_EACH(u, U) w[u] = half4(Q[(k + u) * 32]);
        PICK_EACH(m, PICK_M) {
            half4 x[U];
            float s = 0.0f;
            PICK_EACH(u, U) x[u] = X[m * K4 + k + u];
            PICK_EACH(u, U) s += dot(float4(w[u]), float4(x[u]));
            sum[m] += s;
        }
    }
    const PickToken token = pick_token(int(block * 32 + lane), p, unit, bias, skip_a, skip_b);
    PICK_EACH(m, PICK_M) {
        float s = 0.0f;
        for (int k = int(lane); k < K4; k += 32) { const float4 v = float4(X[m * K4 + k]); s += dot(v, v); }
        const float2 bounds = pick_bounds(token, sum[m], sqrt(simd_sum(s)) * 1.0001f), best = float2(simd_max(bounds.x), simd_max(bounds.y));
        const size_t at = size_t(m) * p.blocks + block;
        upper[at * 32 + lane] = bounds.y;
        if (lane == 0) { lower[at] = best.x; block_upper[at] = best.y; }
    }
}

// The same for up to 8 * RM texts with the sums in matrices of 8 tokens x 8 texts.
template <int RM>
kernel void pick_scan_texts(
    device const half* X [[buffer(0)]],
    device const rg8snorm<half2>* Q [[buffer(1)]],
    device const float2* unit [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const uchar* skip_a [[buffer(4)]],
    device const uchar* skip_b [[buffer(5)]],
    device float* upper [[buffer(6)]],
    device float* block_upper [[buffer(7)]],
    device float* lower [[buffer(8)]],
    constant PickParams& p [[buffer(9)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int K4 = p.K >> 2, U = 4, row = block_row(lane), col = block_col(lane);
    simdgroup_matrix<float, 8, 8> sum[4][RM];
    float2 size[RM]; // of the texts 8 * r + col and the next
    PICK_EACH(r, RM) { size[r] = 0.0f; PICK_EACH(n, 4) sum[n][r] = simdgroup_matrix<float, 8, 8>(0.0f); }
    Q += size_t(block) * K4 * 64 + (row + (col >> 2) * 32) * 2 + ((col >> 1) & 1);
    for (int k = 0; k < p.K; k += 8 * U) {
        simdgroup_matrix<half, 8, 8> w[U][4], x[U][RM];
        PICK_EACH(u, U) {
            PICK_EACH(n, 4) block_pair(w[u][n]) = half2(Q[(k + 8 * u + n) * 16]);
            PICK_EACH(r, RM) {
                const int m = 8 * r + col, from = k + 8 * u + row;
                block_pair(x[u][r]) = half2(X[min(m, p.M - 1) * p.K + from], X[min(m + 1, p.M - 1) * p.K + from]);
            }
        }
        PICK_EACH(u, U) PICK_EACH(r, RM) {
            const float2 v = float2(block_pair(x[u][r]));
            size[r] += v * v;
            PICK_EACH(n, 4) simdgroup_multiply_accumulate(sum[n][r], w[u][n], x[u][r], sum[n][r]);
        }
    }
    PickToken token[4];
    PICK_EACH(n, 4) token[n] = pick_token(int(block * 32) + n * 8 + row, p, unit, bias, skip_a, skip_b);
    PICK_EACH(m, 8 * RM) {
        const int r = m >> 3, j = m & 1;
        const bool mine = col == (m & 6); // a lane has the sums of two texts
        const float length = sqrt(simd_sum(mine ? size[r][j] : 0.0f)) * 1.0001f;
        const size_t at = size_t(m) * p.blocks + block;
        float2 best = PICK_NONE;
        PICK_EACH(n, 4) if (mine && m < p.M) {
            const float2 bounds = pick_bounds(token[n], block_pair(sum[n][r])[j], length);
            upper[at * 32 + n * 8 + row] = bounds.y;
            best = max(best, bounds);
        }
        best = float2(simd_max(best.x), simd_max(best.y));
        if (lane == 0 && m < p.M) { lower[at] = best.x; block_upper[at] = best.y; }
    }
}
template [[host_name("pick_scan_texts_1")]] kernel decltype(pick_scan_texts<1>) pick_scan_texts<1>;
template [[host_name("pick_scan_texts_2")]] kernel decltype(pick_scan_texts<2>) pick_scan_texts<2>;

// Grid: [M], at most 32 SIMD groups each.
kernel void pick_exact_f16(
    device const half4* X [[buffer(0)]],
    device const half4* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* upper [[buffer(3)]],
    device const float* block_upper [[buffer(4)]],
    device const float* lower [[buffer(5)]],
    device int* ids [[buffer(6)]],
    constant PickParams& p [[buffer(7)]],
    uint text [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int K4 = p.K >> 2, threads = int(nsg) * 32;
    threadgroup float part[32];
    threadgroup int part_id[32];
    float low = PICK_NONE;
    for (int i = int(tid); i < p.blocks; i += threads) low = max(low, lower[size_t(text) * p.blocks + i]);
    low = simd_max(low);
    if (lane == 0) part[sg] = low;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    low = simd_max(lane < nsg ? part[lane] : PICK_NONE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half4* x = X + size_t(text) * K4;
    device const float* text_upper = upper + size_t(text) * p.blocks * 32;
    float best = PICK_NONE;
    int id = INT_MAX;
    for (int from = int(sg) * 32; from < p.blocks; from += threads) {
        const int mine = from + int(lane);
        const bool look = mine < p.blocks && block_upper[size_t(text) * p.blocks + min(mine, p.blocks - 1)] >= low;
        for (uint blocks = simd_or(look ? 1u << lane : 0u); blocks != 0; blocks &= blocks - 1) {
            const int block = from + int(ctz(blocks));
            const float up = text_upper[block * 32 + int(lane)];
            for (uint tokens = simd_or(up > PICK_NONE && up >= low ? 1u << lane : 0u); tokens != 0; tokens &= tokens - 1) {
                const int n = block * 32 + int(ctz(tokens));
                device const half4* w = W + size_t(n) * K4;
                float s = 0.0f;
                for (int k = int(lane); k < K4; k += 32) s += dot(float4(x[k]), float4(w[k]));
                const float v = simd_sum(s) * p.scale + (p.has_bias ? bias[n] : 0.0f);
                if (v > best || (v == best && n < id)) { best = v; id = n; }
            }
        }
    }
    if (lane == 0) { part[sg] = best; part_id[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    for (uint i = 0; i < nsg; ++i)
        if (part[i] > best || (part[i] == best && part_id[i] < id)) { best = part[i]; id = part_id[i]; }
    ids[text] = id == INT_MAX ? 0 : id;
}
