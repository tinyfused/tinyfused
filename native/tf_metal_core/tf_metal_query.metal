// SPDX-License-Identifier: MIT
// Attention of a few queries q[r][h] to rows E whose keys Wk e and values Wv e nobody else needs. The same sums in another order
// leave out both products over all rows of E:
//   q . (Wk e) = (q Wk) . e          sum over k of a[k] (Wv e[k]) = Wv (sum over k of a[k] e[k])
//   query_turn    U[r][h] = q[r][h] Wk[h]
//   query_mix     a = softmax over k of scale U[r][h] . E[k], X[r][h] = sum of a[k] E[k]
//   query_values  out[r][h] = Wv[h] X[r][h] + bias
// A bias of the keys adds the same number to all scores of a query, which the softmax takes out again.
// Needs tf_metal_blocks.metal before it.

struct QueryParams { int R, H, Dh, D; float scale; }; // queries, heads, channels of a head, channels of a row of E
constant bool QUERY_HIDE [[function_constant(46)]];   // the rows of E with mask = 0 are not seen
constant bool QUERY_BIAS [[function_constant(47)]];   // of the values
constant float QUERY_NEVER = -1e30f;

// to[r] = from[rows[r]] for rows of `width` times 16 bytes. Threads: [width, rows].
kernel void query_rows(
    device const uint4* from [[buffer(0)]],
    device const int* rows [[buffer(1)]],
    device uint4* to [[buffer(2)]],
    constant int& width [[buffer(3)]],
    uint2 at [[thread_position_in_grid]])
{
    to[size_t(at.y) * width + at.x] = from[size_t(rows[at.y]) * width + at.x];
}

// Grid: [blocks of 32 channels, heads, blocks of 8 queries], one SIMD group each. Matrices of 8 queries x 8 channels of the head and
// 8 channels of the head x 8 channels.
kernel void query_turn(
    device const half* Q [[buffer(0)]],  // [R, H * Dh]
    device const half* Wk [[buffer(1)]], // [H * Dh, D]
    device float* U [[buffer(2)]],       // [R, H, D]
    constant QueryParams& p [[buffer(3)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int row = block_row(lane), col = block_col(lane), r = int(at.z) * 8 + row, h = int(at.y), d0 = int(at.x) * 32 + col;
    device const half* q = Q + (size_t(min(r, p.R - 1)) * p.H + h) * p.Dh + col;
    device const half* w = Wk + size_t(h * p.Dh + row) * p.D + d0;
    simdgroup_matrix<float, 8, 8> sum[4];
    BLOCK_EACH(n, 4) sum[n] = simdgroup_matrix<float, 8, 8>(0.0f);
    for (int c = 0; c < p.Dh; c += 16) {
        simdgroup_matrix<half, 8, 8> a[2], b[2][4];
        BLOCK_EACH(u, 2) {
            block_pair(a[u]) = *reinterpret_cast<device const half2*>(q + c + u * 8);
            BLOCK_EACH(n, 4) block_pair(b[u][n]) = *reinterpret_cast<device const half2*>(w + size_t(c + u * 8) * p.D + n * 8);
        }
        BLOCK_EACH(u, 2) BLOCK_EACH(n, 4) simdgroup_multiply_accumulate(sum[n], a[u], b[u][n], sum[n]);
    }
    if (r >= p.R) return;
    BLOCK_EACH(n, 4) *reinterpret_cast<device packed_float2*>(U + (size_t(r) * p.H + h) * p.D + d0 + n * 8) = block_pair(sum[n]);
}

// Grid: [blocks of 8 heads, queries], any number of SIMD groups. Threadgroup memory: 8 floats for each key, their number a multiple of 8.
kernel void query_mix(
    device const float* U [[buffer(0)]],
    device const half* E [[buffer(1)]],     // [rows, D]
    device const int2* keys [[buffer(2)]],  // for each query the first of its rows and how many there are
    device const int* mask [[buffer(3)]],   // [rows]
    device float* X [[buffer(4)]],          // [R, H, D]
    constant QueryParams& p [[buffer(5)]],
    threadgroup float* score [[threadgroup(0)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const int row = block_row(lane), col = block_col(lane), h = int(at.x) * 8 + row, count = keys[at.y].y, all = (count + 7) & ~7;
    const size_t own = (size_t(at.y) * p.H + min(h, p.H - 1)) * p.D;
    device const half* e = E + size_t(keys[at.y].x) * p.D;
    if (QUERY_HIDE) mask += keys[at.y].x;

    // Each SIMD group takes every groups-th block of 16 keys.
    for (int k0 = int(sg) * 16; k0 < all; k0 += int(groups) * 16) {
        simdgroup_matrix<float, 8, 8> y[1][2];
        device const float* u[1] = {U + own + col};
        device const half *w[2], *next[2];
        BLOCK_EACH(n, 2) block_pair(y[0][n]) = float2(0.0f);
        block_weights(w, next, e, count, p.D, k0, false, lane);
        block_channels<1, 4>(y, u, w, next, 0, p.D);
        BLOCK_EACH(n, 2) if (k0 + n * 8 < all) *reinterpret_cast<threadgroup packed_float2*>(score + row * all + k0 + n * 8 + col) = block_pair(y[0][n]) * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(sg); i < 8; i += int(groups)) {
        threadgroup float* s = score + i * all;
        float top = QUERY_NEVER, total = 0.0f;
        for (int k = int(lane); k < count; k += 32) {
            if (QUERY_HIDE && mask[k] == 0) s[k] = QUERY_NEVER;
            top = max(top, s[k]);
        }
        top = simd_max(top);
        for (int k = int(lane); k < count; k += 32) total += s[k] = exp(s[k] - top);
        total = 1.0f / simd_sum(total);
        for (int k = int(lane); k < all; k += 32) s[k] = k < count ? s[k] * total : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group takes every groups-th block of 32 channels. Matrices of 8 heads x 8 keys and 8 keys x 8 channels.
    for (int d0 = int(sg) * 32; d0 < p.D; d0 += int(groups) * 32) {
        simdgroup_matrix<float, 8, 8> y[4];
        BLOCK_EACH(n, 4) y[n] = simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k = 0; k < all; k += 8) {
            const int key = min(k + row, count - 1);
            const bool seen = !QUERY_HIDE || mask[key] != 0; // what stands in a hidden row may be anything
            simdgroup_matrix<float, 8, 8> a, x[4];
            block_pair(a) = *reinterpret_cast<threadgroup const packed_float2*>(score + row * all + k + col);
            BLOCK_EACH(n, 4) {
                const float2 v = float2(*reinterpret_cast<device const half2*>(e + size_t(key) * p.D + d0 + n * 8 + col));
                block_pair(x[n]) = select(float2(0.0f), v, seen);
            }
            BLOCK_EACH(n, 4) simdgroup_multiply_accumulate(y[n], a, x[n], y[n]);
        }
        if (h < p.H) BLOCK_EACH(n, 4) *reinterpret_cast<device packed_float2*>(X + own + d0 + n * 8 + col) = block_pair(y[n]);
    }
}

// Grid: [blocks of 32 channels of a head, heads, blocks of 8 queries], QUERY_SHARE SIMD groups each, which share the channels of X.
constexpr constant int QUERY_SHARE = 4;
kernel void query_values(
    device const float* X [[buffer(0)]],
    device const half* Wv [[buffer(1)]],   // [H * Dh, D]
    device const float* bias [[buffer(2)]], // [H * Dh]
    device half* out [[buffer(3)]],        // [R, H * Dh]
    constant QueryParams& p [[buffer(4)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[QUERY_SHARE * 4 * 32];
    const int r = int(at.z) * 8 + block_row(lane), first = int(at.y) * p.Dh, c0 = int(at.x) * 32;
    simdgroup_matrix<float, 8, 8> y[4][1];
    device const float* x[1] = {X + (size_t(min(r, p.R - 1)) * p.H + at.y) * p.D + block_col(lane)};
    device const half *w[4], *next[4];
    block_weights(w, next, Wv + size_t(first) * p.D, p.Dh, p.D, c0, false, lane);
    const int2 share = block_share(p.D, 32, QUERY_SHARE, sg);
    simdgroup_matrix<float, 8, 8> sums[1][4];
    BLOCK_EACH(n, 4) block_pair(sums[0][n]) = float2(0.0f);
    block_channels<1, 4>(sums, x, w, next, share.x, share.y);
    BLOCK_EACH(n, 4) y[n][0] = sums[0][n];
    float2 v[4][1];
    block_total<QUERY_SHARE>(v, y, part, lane, sg); // SIMD group n gets the 8 outputs of block n
    const int c = first + c0 + int(sg) * 8 + block_col(lane);
    if (r >= p.R) return;
    if (QUERY_BIAS) v[sg][0] += *reinterpret_cast<device const packed_float2*>(bias + c);
    *reinterpret_cast<device half2*>(out + size_t(r) * p.H * p.Dh + c) = half2(v[sg][0]);
}
