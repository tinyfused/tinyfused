// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    int rows, d, n, k, heads, capacity;
    int mode, epi, quant, pad, base, parts, escapes;
    float scale, eps;
    int step, layer, keep;
};
struct State { int step, count, done, source_len, prefix_len, limit, forced_bos, capture; };
struct SourceToken { int id, pos; };
struct Candidate { float value; int token; };
struct BeamRow { int source_off, source_len, cross_off, unused; };

inline float epilogue(float x, int epi) {
    if (epi == 1) return x / (1.0f + exp(-x));
    if (epi == 2) {
        float a = x * 0.7071067811865475f;
        float z = fabs(a), t = 1.0f / (1.0f + 0.3275911f * z);
        float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t;
        return 0.5f * x * (1.0f + copysign(1.0f - poly * exp(-z * z), a));
    }
    return epi == 3 ? max(x, 0.0f) : x;
}

kernel void mt_embed(
    device const half* table [[buffer(0)]], device const float* positions [[buffer(1)]],
    device const SourceToken* source [[buffer(2)]], device const int* tokens [[buffer(3)]],
    device const State& s [[buffer(4)]], device half* out [[buffer(5)]],
    constant Params& p [[buffer(11)]], uint index [[thread_position_in_grid]]) {
    int i = int(index) + p.base * 128;
    if (i >= p.rows * p.d || (p.mode && s.done)) return;
    int row = i / p.d, c = i % p.d;
    int token = p.mode ? tokens[s.step] : source[row].id;
    int pos = p.mode ? s.step : source[row].pos;
    if (p.mode == 2) pos = token == p.pad ? p.pad : s.step + p.pad + 1;
    out[i] = half(float(table[size_t(token) * p.d + c]) * p.scale + positions[pos * p.d + c]);
}

inline float group_sum(float x, uint tid, threadgroup float* scratch) {
    x = simd_sum(x);
    if ((tid & 31) == 0) scratch[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

kernel void mt_norm(
    device const half* in [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    device const State& s [[buffer(4)]], constant Params& p [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (p.mode && s.done) return;
    int row = (int(group) + p.base) * p.d;
    threadgroup float scratch[4];
    float sum = 0;
    for (int c = tid; c < p.d; c += 128) sum += float(in[row + c]);
    float mean = group_sum(sum, tid, scratch) / p.d;
    float square = 0;
    for (int c = tid; c < p.d; c += 128) {
        float v = float(in[row + c]) - mean;
        square = fma(v, v, square);
    }
    float inv = rsqrt(group_sum(square, tid, scratch) / p.d + p.eps);
    for (int c = tid; c < p.d; c += 128)
        out[row + c] = half(fma((float(in[row + c]) - mean) * inv, weight[c], bias[c]));
}

// Four SIMD groups scan independent key stripes and merge their online softmax
// summaries. No score matrix or softmax probabilities are materialized in memory.
// Key row `row` starts `layout(row)` elements into keys and values.
struct Strided {
    int stride;
    int operator()(int row) const { return row * stride; }
};

template<typename Layout>
inline void attention(
    device const half* query, device const half* keys, device const half* values,
    device const SourceToken* source, device half* out,
    int width, int length, Layout layout, int pad, bool mask, float scale, uint tid,
    threadgroup float* partial, threadgroup float* peaks, threadgroup float* sums) {
    uint warp = tid / 32, lane = tid & 31;
    float q[8] = {}, acc[8] = {};
    for (int c = lane, j = 0; c < width; c += 32, ++j) q[j] = float(query[c]);
    float peak = -INFINITY, sum = 0;
    for (int row = warp; row < length; row += 4) {
        if (mask && source[row].id == pad) continue;
        int offset = layout(row);
        float dot = 0;
        for (int c = lane, j = 0; c < width; c += 32, ++j)
            dot = fma(q[j], float(keys[offset + c]), dot);
        float score = simd_sum(dot) * scale;
        float next = max(peak, score);
        float before = exp(peak - next), now = exp(score - next);
        for (int c = lane, j = 0; c < width; c += 32, ++j)
            acc[j] = fma(now, float(values[offset + c]), before * acc[j]);
        sum = fma(before, sum, now);
        peak = next;
    }
    for (int c = lane, j = 0; c < width; c += 32, ++j)
        partial[warp * 256 + c] = acc[j];
    if (!lane) {
        peaks[warp] = peak;
        sums[warp] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp != 0) return;
    float largest = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    float f[4], denom = 0;
    for (int i = 0; i < 4; ++i) {
        f[i] = exp(peaks[i] - largest);
        denom = fma(f[i], sums[i], denom);
    }
    for (int c = lane; c < width; c += 32) {
        float result = 0;
        for (int i = 0; i < 4; ++i) result = fma(f[i], partial[i * 256 + c], result);
        out[c] = half(result / denom);
    }
}

kernel void mt_encoder_attention(
    device const half* qkv [[buffer(0)]], device const SourceToken* source [[buffer(1)]],
    device half* out [[buffer(2)]], constant Params& p [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    int index = int(group) + p.base, width = p.d / p.heads;
    int row = index / p.heads, col = (index % p.heads) * width;
    threadgroup float partial[4 * 256], peaks[4], sums[4];
    attention(qkv + row * 3 * p.d + col, qkv + p.d + col, qkv + 2 * p.d + col,
              source, out + row * p.d + col, width, p.rows, Strided{3 * p.d}, p.pad, true,
              p.scale, tid, partial, peaks, sums);
}

kernel void mt_save_cross(
    device const half* kv [[buffer(0)]], device half* cache [[buffer(1)]],
    constant Params& p [[buffer(11)]], uint index [[thread_position_in_grid]]) {
    int i = int(index) + p.base * 128;
    if (i >= p.rows * p.d) return;
    int row = i / p.d, c = i % p.d, width = p.d / p.heads;
    int dst = (c / width * p.rows + row) * width + c % width;
    cache[dst] = kv[row * 2 * p.d + c];
    cache[p.rows * p.d + dst] = kv[row * 2 * p.d + p.d + c];
}

kernel void mt_save_self(
    device const half* qkv [[buffer(0)]], device half* cache [[buffer(1)]],
    device const State& s [[buffer(2)]], constant Params& p [[buffer(11)]],
    uint index [[thread_position_in_grid]]) {
    int c = int(index) + p.base * 128;
    if (c >= p.d || s.done) return;
    int width = p.d / p.heads;
    int dst = (c / width * p.capacity + s.step) * width + c % width;
    cache[dst] = qkv[p.d + c];
    cache[p.capacity * p.d + dst] = qkv[2 * p.d + c];
}

kernel void mt_decoder_attention(
    device const half* q [[buffer(0)]], device const half* cache [[buffer(1)]],
    device const SourceToken* source [[buffer(2)]], device const State& s [[buffer(3)]],
    device half* out [[buffer(4)]], constant Params& p [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (s.done) return;
    int head = int(group) + p.base, width = p.d / p.heads;
    int col = head * width, offset = col * p.capacity;
    int length = p.mode ? s.source_len : s.step + 1;
    threadgroup float partial[4 * 256], peaks[4], sums[4];
    attention(q + col, cache + offset, cache + p.capacity * p.d + offset, source, out + col,
              width, length, Strided{width}, p.pad, p.mode != 0, p.scale, tid, partial, peaks, sums);
}

inline ushort bf12_bits(uchar hi, ushort lo) {
    return ((ushort(hi) & 128u) << 8) | ((ushort(hi) & 127u) << 7) | (lo << 3);
}

inline ushort escape_bits(device const int* offsets, device const ushort* cols,
                          device const ushort* values, int row, int col) {
    int first = offsets[row], last = offsets[row + 1];
    while (first < last) {
        const int mid = first + (last - first) / 2;
        if (cols[mid] < col) first = mid + 1;
        else last = mid;
    }
    return values[first];
}

template<int Quant, typename Input>
inline float dot_and_bias(Input x, device const uchar* weights,
                      device const uchar* aux, device const float* bias, constant Params& p,
                      int row, uint lane, device const int* offsets, device const ushort* cols,
                      device const ushort* values) {
    const auto scales = reinterpret_cast<device const float*>(aux);
    float4 acc = 0;
    for (int i = 4 * lane; i < p.k; i += 128) {
        const size_t index = size_t(row) * p.k + i;
        float4 w;
        if constexpr (Quant == 1) {
            w = float4(reinterpret_cast<device const char4*>(weights)[index / 4]);
        } else if constexpr (Quant == 2) {
            const ushort packed = reinterpret_cast<device const ushort*>(weights)[index / 4];
            w = float4(packed & 15, (packed >> 4) & 15, (packed >> 8) & 15, packed >> 12) - 8.f;
            w *= scales[size_t(row) * ((p.k + 31) / 32) + i / 32];
        } else if constexpr (Quant == 3) {
            const uchar4 hi = reinterpret_cast<device const uchar4*>(weights)[index / 4];
            const ushort lo = reinterpret_cast<device const ushort*>(aux)[index / 4];
            ushort4 bits;
            for (int j = 0; j < 4; ++j) {
                bits[j] = bf12_bits(hi[j], (lo >> (4 * j)) & 15);
                if (p.escapes && bits[j] == 0x8000u)
                    bits[j] = escape_bits(offsets, cols, values, row, i + j);
            }
            w = float4(as_type<half4>(bits));
        } else {
            w = float4(reinterpret_cast<device const half4*>(weights)[index / 4]);
        }
        acc = fma(float4(x[i / 4]), w, acc);
    }
    const float dot = simd_sum(acc.x + acc.y + acc.z + acc.w);
    return Quant == 1 ? fma(dot, scales[row], bias[row]) : dot + bias[row];
}

template<typename Input>
inline float gemv_row(Input x, device const uchar* weights,
                      device const uchar* aux, device const float* bias, constant Params& p,
                      int row, uint lane, device const int* offsets, device const ushort* cols,
                      device const ushort* values) {
    if (p.quant == 0) return dot_and_bias<0>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
    if (p.quant == 1) return dot_and_bias<1>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
    if (p.quant == 2) return dot_and_bias<2>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
    return dot_and_bias<3>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
}

kernel void mt_gemv(
    device const half* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device const uchar* aux [[buffer(2)]], device const float* bias [[buffer(3)]],
    device const State& s [[buffer(4)]], device half* out [[buffer(5)]],
    device const int* offsets [[buffer(7)]], device const ushort* cols [[buffer(8)]],
    device const ushort* values [[buffer(9)]], threadgroup half4* cache [[threadgroup(0)]],
    constant Params& p [[buffer(11)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    int row = (int(group) + p.base) * 4 + tid / 32;
    if (s.done) return;
    const auto input = reinterpret_cast<device const half4*>(x);
    const bool cached = p.k >= 512;
    if (cached) {
        for (int i = tid; i < p.k / 4; i += 128) cache[i] = input[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row >= p.n) return;
    const float value = cached ? gemv_row(cache, weights, aux, bias, p, row, tid & 31, offsets, cols, values)
                               : gemv_row(input, weights, aux, bias, p, row, tid & 31, offsets, cols, values);
    if ((tid & 31) == 0)
        out[row] = half(p.epi == 4 ? float(out[row]) + value : epilogue(value, p.epi));
}

inline Candidate better(Candidate a, Candidate b) {
    return (b.value > a.value || (b.value == a.value && b.token < a.token)) ? b : a;
}

kernel void mt_head(
    device const half* x [[buffer(0)]], device const uchar* weights [[buffer(1)]],
    device const uchar* aux [[buffer(2)]], device const float* bias [[buffer(3)]],
    device const State& s [[buffer(4)]], device Candidate* candidates [[buffer(5)]],
    device float* logits [[buffer(6)]], device const int* offsets [[buffer(7)]],
    device const ushort* cols [[buffer(8)]], device const ushort* values [[buffer(9)]],
    threadgroup half4* cache [[threadgroup(0)]], constant Params& p [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (s.done || (!s.capture && !s.count && s.forced_bos >= 0)) return;
    const auto input = reinterpret_cast<device const half4*>(x);
    const bool cached = p.k >= 512;
    if (cached) {
        for (int i = tid; i < p.k / 4; i += 128) cache[i] = input[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int part = int(group) + p.base;
    uint lane = tid & 31, warp = tid / 32;
    Candidate best{-INFINITY, p.n};
    for (int i = 0; i < p.rows; i += 4) {
        int row = p.rows * part + i + warp;
        if (row >= p.n) continue;
        const float v = cached ? gemv_row(cache, weights, aux, bias, p, row, lane, offsets, cols, values)
                               : gemv_row(input, weights, aux, bias, p, row, lane, offsets, cols, values);
        if (!lane && s.capture) logits[size_t(s.count) * p.n + row] = v;
        if (row != p.pad) best = better(best, {v, row});
    }
    threadgroup Candidate scratch[4];
    if (!lane) scratch[warp] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) candidates[part] = better(better(scratch[0], scratch[1]), better(scratch[2], scratch[3]));
}

kernel void mt_select(
    device const Candidate* candidates [[buffer(0)]], device State& s [[buffer(1)]],
    device int* tokens [[buffer(2)]], constant Params& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (s.done) return;
    int forced = s.count == 0 ? s.forced_bos : -1;
    Candidate best{-INFINITY, p.n};
    if (forced < 0) {
        for (int i = tid; i < p.parts; i += 128) best = better(best, candidates[i]);
        for (uint shift = 16; shift > 0; shift /= 2)
            best = better(best, {simd_shuffle_xor(best.value, shift), simd_shuffle_xor(best.token, shift)});
    }
    threadgroup Candidate scratch[4];
    if ((tid & 31) == 0) scratch[tid / 32] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        int choice = forced >= 0 ? forced
            : better(better(scratch[0], scratch[1]), better(scratch[2], scratch[3])).token;
        // A non-finite checkpoint can leave no ranked candidate.
        if (choice >= p.n) choice = p.mode;
        tokens[s.prefix_len + s.count++] = choice;
        s.done = choice == p.mode || s.count == s.limit;
        if (!s.done) ++s.step;
    }
}

kernel void mt_advance(device State& s [[buffer(0)]]) { ++s.step; }

// Metal 3 tiled matrix multiplication with FP32 accumulation and fused epilogue.
kernel void mt_gemm_fallback(
    device const half* x [[buffer(0)]], device const half* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]], device half* out [[buffer(3)]],
    constant Params& p [[buffer(11)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    int nc = (p.n + 31) / 32;
    int tile = int(group) + p.base, row = tile / nc * 16, col = tile % nc * 32;
    int warp = tid / 32;
    threadgroup half a[16 * 32], b[32 * 32];
    threadgroup float result[16 * 32];
    auto left = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    auto right = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k = 0; k < p.k; k += 32) {
        for (int i = tid; i < 16 * 32; i += 128) {
            int m = row + i / 32, j = k + i % 32;
            a[i] = m < p.rows && j < p.k ? x[m * p.k + j] : half(0);
        }
        for (int i = tid; i < 32 * 32; i += 128) {
            int n = col + i / 32, j = k + i % 32;
            b[i] = n < p.n && j < p.k ? weights[n * p.k + j] : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int sub = 0; sub < 32; sub += 8) {
            simdgroup_half8x8 ax, bw0, bw1;
            simdgroup_load(ax, a + (warp / 2) * 8 * 32 + sub, 32);
            simdgroup_load(bw0, b + (warp % 2) * 16 * 32 + sub, 32, 0, true);
            simdgroup_load(bw1, b + ((warp % 2) * 16 + 8) * 32 + sub, 32, 0, true);
            simdgroup_multiply_accumulate(left, ax, bw0, left);
            simdgroup_multiply_accumulate(right, ax, bw1, right);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    int start = (warp / 2) * 8 * 32 + (warp % 2) * 16;
    simdgroup_store(left, result + start, 32);
    simdgroup_store(right, result + start + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 16 * 32; i += 128) {
        int m = row + i / 32, n = col + i % 32;
        if (m >= p.rows || n >= p.n) continue;
        int j = m * p.n + n;
        float v = result[i] + bias[n];
        if (p.epi == 5) reinterpret_cast<device float*>(out)[j] = v; // FP32 logits
        else out[j] = half(p.epi == 4 ? float(out[j]) + v : epilogue(v, p.epi));
    }
}

struct Bf12PackParams { int n, k, escape_cap, reserved; };
struct Bf12RawEscape { int row; ushort col, bits; };

kernel void mt_pack_bf12(
    device const ushort2* source [[buffer(0)]], device uchar2* hi [[buffer(1)]],
    device uchar* lo [[buffer(2)]], device atomic_uint* count [[buffer(3)]],
    device Bf12RawEscape* escapes [[buffer(4)]],
    constant Bf12PackParams& p [[buffer(5)]], uint pair [[thread_position_in_grid]]) {
    const uint columns = uint(p.k) / 2;
    if (pair >= uint(p.n) * columns) return;
    const int row = int(pair / columns), col = int(pair % columns) * 2;
    ushort2 bits = source[pair];
    for (int j = 0; j < 2; ++j) {
        if ((bits[j] & 0x4007u) == 0 && bits[j] != 0x8000u) continue;
        const uint slot = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
        if (slot < uint(p.escape_cap)) escapes[slot] = {row, ushort(col + j), bits[j]};
        bits[j] = 0x8000u;
    }
    hi[pair] = uchar2(((bits & 0x8000u) >> 8) | ((bits >> 7) & 127u));
    lo[pair] = uchar(((bits.x >> 3) & 15u) | ((bits.y >> 3) & 15u) << 4);
}

// ---------------------------------------------------------------- beam search
// All rows of all beams advance one position together. Row r's self-attention
// keys for position j live in cache slot BeamTable[r][j], the row whose
// hypothesis wrote that position, so reordering beams never copies the cache.

constant int kBeamChunk = 4096;
constant int kBeamPartStride = 34;

kernel void mt_beam_embed(
    device const half* table [[buffer(0)]], device const float* positions [[buffer(1)]],
    device const int* tokens [[buffer(2)]], device half* out [[buffer(3)]],
    constant Params& p [[buffer(11)]], uint index [[thread_position_in_grid]]) {
    int i = int(index) + p.base * 128;
    if (i >= p.rows * p.d) return;
    int row = i / p.d, c = i % p.d, token = tokens[row];
    int pos = p.mode == 2 ? (token == p.pad ? p.pad : p.step + p.pad + 1) : p.step;
    out[i] = half(float(table[size_t(token) * p.d + c]) * p.scale + positions[pos * p.d + c]);
}

// Cache layout per layer: [slot][key, value][head][capacity][width].
kernel void mt_beam_save_self(
    device const half* qkv [[buffer(0)]], device half* cache [[buffer(1)]],
    constant Params& p [[buffer(11)]], uint index [[thread_position_in_grid]]) {
    int i = int(index) + p.base * 128;
    if (i >= p.rows * p.d) return;
    int row = i / p.d, c = i % p.d, width = p.d / p.heads;
    size_t dst = size_t(row) * 2 * p.d * p.capacity + (c / width * p.capacity + p.step) * width + c % width;
    cache[dst] = qkv[row * 3 * p.d + p.d + c];
    cache[dst + size_t(p.d) * p.capacity] = qkv[row * 3 * p.d + 2 * p.d + c];
}

struct Slotted {
    device const int* slots;
    int slot_stride, width;
    int operator()(int row) const { return slots[row] * slot_stride + row * width; }
};

// mode 0: causal self-attention through the slot table; mode 1: cross-attention
// to the row's own sentence, whose cache is [layer][key, value][head][source][width].
kernel void mt_beam_attention(
    device const half* qkv [[buffer(0)]], device const half* cache [[buffer(1)]],
    device const int* table [[buffer(2)]], device const BeamRow* rows [[buffer(3)]],
    device const SourceToken* source [[buffer(4)]], device half* out [[buffer(5)]],
    constant Params& p [[buffer(11)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    int index = int(group) + p.base, width = p.d / p.heads;
    int row = index / p.heads, col = index % p.heads * width;
    threadgroup float partial[4 * 256], peaks[4], sums[4];
    if (p.mode == 0) {
        device const half* keys = cache + col * p.capacity;
        attention(qkv + row * 3 * p.d + col, keys, keys + p.d * p.capacity, source,
                  out + row * p.d + col, width, p.step + 1,
                  Slotted{table + row * p.capacity, 2 * p.d * p.capacity, width},
                  p.pad, false, p.scale, tid, partial, peaks, sums);
        return;
    }
    BeamRow info = rows[row];
    device const half* keys = cache + info.cross_off + size_t(p.layer) * 2 * p.d * info.source_len
        + col * info.source_len;
    attention(qkv + row * p.d + col, keys, keys + p.d * info.source_len, source + info.source_off,
              out + row * p.d + col, width, info.source_len, Strided{width}, p.pad, true,
              p.scale, tid, partial, peaks, sums);
}

// (value desc, token asc) is a strict total order; `after` walks it from `prev`.
inline bool ranks_after(Candidate prev, Candidate c) {
    return c.value < prev.value || (c.value == prev.value && c.token > prev.token);
}

inline Candidate group_best(Candidate c, uint tid, threadgroup Candidate* scratch) {
    for (uint shift = 16; shift > 0; shift /= 2)
        c = better(c, {simd_shuffle_xor(c.value, shift), simd_shuffle_xor(c.token, shift)});
    if ((tid & 31) == 0) scratch[tid / 32] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Candidate best = scratch[0];
    for (int i = 1; i < 8; ++i) best = better(best, scratch[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return best;
}

inline float group_reduce(float x, bool maximum, uint tid, threadgroup float* scratch) {
    x = maximum ? simd_max(x) : simd_sum(x);
    if ((tid & 31) == 0) scratch[tid / 32] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = scratch[0];
    for (int i = 1; i < 8; ++i) r = maximum ? max(r, scratch[i]) : r + scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// One workgroup per (row, vocabulary chunk): the chunk's max, sum of exp and
// top `keep` logits. p.pad is the suppressed token (-1 for none); p.mode set
// renormalises, excluding it from the sum as well.
kernel void mt_beam_scores(
    device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
    device float* parts [[buffer(2)]], constant Params& p [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    int index = int(group) + p.base, row = index / p.parts, part = index % p.parts;
    int begin = part * kBeamChunk, count = min(p.n - begin, kBeamChunk);
    threadgroup float values[kBeamChunk];
    threadgroup float scratch[8];
    threadgroup Candidate best_scratch[8];
    float peak = -INFINITY;
    for (int i = int(tid); i < count; i += 256) {
        float v = logits[size_t(row) * p.n + begin + i] + (p.epi ? bias[begin + i] : 0.0f);
        values[i] = v;
        if (!(p.mode && begin + i == p.pad)) peak = max(peak, v);
    }
    peak = group_reduce(peak, true, tid, scratch);
    float sum = 0;
    for (int i = int(tid); i < count; i += 256)
        if (!(p.mode && begin + i == p.pad)) sum += exp(values[i] - peak);
    sum = group_reduce(sum, false, tid, scratch);
    device float* out = parts + size_t(index) * kBeamPartStride;
    if (tid == 0) {
        out[0] = peak;
        out[1] = sum;
    }
    Candidate prev{INFINITY, -1};
    for (int k = 0; k < p.keep; ++k) {
        Candidate best{-INFINITY, p.n};
        for (int i = int(tid); i < count; i += 256) {
            Candidate c{values[i], begin + i};
            if (c.token != p.pad && ranks_after(prev, c)) best = better(best, c);
        }
        best = group_best(best, tid, best_scratch);
        if (tid == 0) {
            out[2 + 2 * k] = best.value;
            out[3 + 2 * k] = as_type<float>(best.token);
        }
        prev = best;
    }
}

// One workgroup per row: merge the chunks into log-probabilities
// logit - logsumexp and the row's top `keep` (log-probability, token) pairs.
kernel void mt_beam_select(
    device const float* parts [[buffer(0)]], device Candidate* out [[buffer(1)]],
    constant Params& p [[buffer(11)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    int row = int(group) + p.base;
    device const float* first = parts + size_t(row) * p.parts * kBeamPartStride;
    threadgroup float scratch[8];
    threadgroup Candidate best_scratch[8];
    float peak = -INFINITY;
    for (int i = int(tid); i < p.parts; i += 256) peak = max(peak, first[i * kBeamPartStride]);
    peak = group_reduce(peak, true, tid, scratch);
    float sum = 0;
    for (int i = int(tid); i < p.parts; i += 256) {
        device const float* part = first + i * kBeamPartStride;
        sum += part[1] * exp(part[0] - peak);
    }
    float total = peak + log(group_reduce(sum, false, tid, scratch));
    Candidate prev{INFINITY, -1};
    for (int k = 0; k < p.keep; ++k) {
        Candidate best{-INFINITY, p.n};
        for (int i = int(tid); i < p.parts * p.keep; i += 256) {
            device const float* part = first + (i / p.keep) * kBeamPartStride + 2 + 2 * (i % p.keep);
            Candidate c{part[0], as_type<int>(part[1])};
            if (c.token < p.n && ranks_after(prev, c)) best = better(best, c);
        }
        best = group_best(best, tid, best_scratch);
        if (tid == 0) out[row * p.keep + k] = {best.value - total, best.token};
        prev = best;
    }
}
