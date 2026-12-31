// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include "tf_cuda_wmma.cuh"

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

__device__ __forceinline__ float simd_sum(float x) {
    for (unsigned shift = 16; shift > 0; shift /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, shift);
    return x;
}

__device__ __forceinline__ float epilogue(float x, int epi) {
    if (epi == 1) return x / (1.0f + expf(-x));
    if (epi == 2) return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    return epi == 3 ? fmaxf(x, 0.0f) : x;
}

extern "C" __global__ void mt_embed(
    const half* table, const float* positions,
    const SourceToken* source, const int* tokens,
    const State* state, half* out,
    Params p) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const State& s = *state;
    int i = int(index) + p.base * 128;
    if (i >= p.rows * p.d || (p.mode && s.done)) return;
    int row = i / p.d, c = i % p.d;
    int token = p.mode ? tokens[s.step] : source[row].id;
    int pos = p.mode ? s.step : source[row].pos;
    if (p.mode == 2) pos = token == p.pad ? p.pad : s.step + p.pad + 1;
    out[i] = half(float(table[size_t(token) * p.d + c]) * p.scale + positions[pos * p.d + c]);
}

__device__ __forceinline__ float group_sum(float x, unsigned tid, float* scratch) {
    x = simd_sum(x);
    if ((tid & 31) == 0) scratch[tid / 32] = x;
    __syncthreads();
    float sum = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    __syncthreads();
    return sum;
}

extern "C" __global__ void mt_norm(
    const half* in, const float* weight,
    const float* bias, half* out,
    const State* state, Params p) {
    unsigned group = blockIdx.x;
    unsigned tid = threadIdx.x;
    const State& s = *state;
    if (p.mode && s.done) return;
    int row = (int(group) + p.base) * p.d;
    __shared__ float scratch[4];
    float sum = 0;
    for (int c = tid; c < p.d; c += 128) sum += float(in[row + c]);
    float mean = group_sum(sum, tid, scratch) / p.d;
    float square = 0;
    for (int c = tid; c < p.d; c += 128) {
        float v = float(in[row + c]) - mean;
        square = fmaf(v, v, square);
    }
    float inv = rsqrtf(group_sum(square, tid, scratch) / p.d + p.eps);
    for (int c = tid; c < p.d; c += 128)
        out[row + c] = half(fmaf((float(in[row + c]) - mean) * inv, weight[c], bias[c]));
}

// Four SIMD groups scan independent key stripes and merge their online softmax
// summaries. No score matrix or softmax probabilities are materialized in memory.
// Key row `row` starts `layout(row)` elements into keys and values.
struct Strided {
    int stride;
    __device__ int operator()(int row) const { return row * stride; }
};

template<typename Layout>
__device__ __forceinline__ void attention(
    const half* query, const half* keys, const half* values,
    const SourceToken* source, half* out,
    int width, int length, Layout layout, int pad, bool mask, float scale, unsigned tid,
    float* partial, float* peaks, float* sums) {
    unsigned warp = tid / 32, lane = tid & 31;
    float q[8] = {}, acc[8] = {};
    for (int c = lane, j = 0; c < width; c += 32, ++j) q[j] = float(query[c]);
    float peak = -__int_as_float(0x7f800000), sum = 0;
    for (int row = warp; row < length; row += 4) {
        if (mask && source[row].id == pad) continue;
        int offset = layout(row);
        float dot = 0;
        for (int c = lane, j = 0; c < width; c += 32, ++j)
            dot = fmaf(q[j], float(keys[offset + c]), dot);
        float score = simd_sum(dot) * scale;
        float next = fmaxf(peak, score);
        float before = expf(peak - next), now = expf(score - next);
        for (int c = lane, j = 0; c < width; c += 32, ++j)
            acc[j] = fmaf(now, float(values[offset + c]), before * acc[j]);
        sum = fmaf(before, sum, now);
        peak = next;
    }
    for (int c = lane, j = 0; c < width; c += 32, ++j)
        partial[warp * 256 + c] = acc[j];
    if (!lane) {
        peaks[warp] = peak;
        sums[warp] = sum;
    }
    __syncthreads();
    if (warp != 0) return;
    float largest = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    float f[4], denom = 0;
    for (int i = 0; i < 4; ++i) {
        f[i] = sums[i] > 0 ? expf(peaks[i] - largest) : 0;
        denom = fmaf(f[i], sums[i], denom);
    }
    for (int c = lane; c < width; c += 32) {
        float result = 0;
        for (int i = 0; i < 4; ++i) result = fmaf(f[i], partial[i * 256 + c], result);
        out[c] = half(result / denom);
    }
}

extern "C" __global__ void mt_encoder_attention(
    const half* qkv, const SourceToken* source,
    half* out, Params p) {
    unsigned group = blockIdx.x;
    unsigned tid = threadIdx.x;
    int index = int(group) + p.base, width = p.d / p.heads;
    int row = index / p.heads, col = (index % p.heads) * width;
    __shared__ float partial[4 * 256], peaks[4], sums[4];
    attention(qkv + row * 3 * p.d + col, qkv + p.d + col, qkv + 2 * p.d + col,
              source, out + row * p.d + col, width, p.rows, Strided{3 * p.d}, p.pad, true,
              p.scale, tid, partial, peaks, sums);
}

extern "C" __global__ void mt_encoder_flash(
    const half* qkv, const SourceToken* tokens, half* out, Params p) {
#if TF_SM_ARCH >= 70
    // A warp owns 16 queries and streams K/V tiles through shared memory.
    // Tensor cores handle QK and PV. Split probabilities carry their FP32
    // residual into the second PV multiply before the online update.
    using namespace tfwmma;
    constexpr int tile = 16;
    extern __shared__ __align__(32) unsigned char storage[];
    const int lane = threadIdx.x, block = int(blockIdx.x) + p.base;
    const int seq = p.rows, tiles = (seq + tile - 1) / tile;
    const int batch = 0, head = block / tiles % p.heads;
    const int query = block % tiles * tile;
    const int width = p.d / p.heads, pitch = (width + tile - 1) / tile * tile;
    const int stride = 3 * p.d;
    const half* input = qkv + size_t(batch * seq) * stride + head * width;
    half* sq = reinterpret_cast<half*>(storage);
    half* sk = sq + tile * pitch;
    half* sv = sk + tile * pitch;
    float* scores = reinterpret_cast<float*>(sv + tile * pitch);
    float* output = scores + tile * tile;
    float* product = output + tile * pitch;
    half* probs = reinterpret_cast<half*>(product + tile * tile);
    half* error = probs + tile * tile;

    for (int i = lane; i < tile * pitch; i += 32) {
        const int row = i / pitch, c = i % pitch;
        sq[i] = query + row < seq && c < width ? input[(query + row) * stride + c] : half(0);
        output[i] = 0;
    }
    const int row = lane / 2, part = lane % 2;
    const float scale = p.scale;
    const float minus_inf = -__int_as_float(0x7f800000);
    float peak = minus_inf, total = 0;
    for (int start = 0; start < seq; start += tile) {
        const int length = min(tile, seq - start);
        const unsigned visible = __ballot_sync(0xffffffffu, lane < length &&
            tokens[start + lane].id != p.pad);
        if (!visible) continue;
        for (int i = lane; i < tile * pitch; i += 32) {
            const int key = i / pitch, c = i % pitch;
            const bool valid = (visible & (1u << key)) && c < width;
            sk[i] = valid ? input[(start + key) * stride + p.d + c] : half(0);
            sv[i] = valid ? input[(start + key) * stride + 2 * p.d + c] : half(0);
        }
        __syncwarp();
        fragment<accumulator, tile, tile, tile, float> qk;
        fill_fragment(qk, 0.f);
        for (int c = 0; c < pitch; c += tile) {
            fragment<matrix_a, tile, tile, tile, half, row_major> q;
            fragment<matrix_b, tile, tile, tile, half, col_major> k;
            load_matrix_sync(q, sq + c, pitch);
            load_matrix_sync(k, sk + c, pitch);
            mma_sync(qk, q, k, qk);
        }
        store_matrix_sync(scores, qk, tile, mem_row_major);
        __syncwarp();
        float next = peak;
        for (int j = part; j < tile; j += 2)
            if (visible & (1u << j)) next = fmaxf(next, scores[row * tile + j] * scale);
        next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, 1));
        const float carry = expf(peak - next);
        float sum = 0;
        for (int j = part; j < tile; j += 2) {
            const float weight = visible & (1u << j) ? expf(scores[row * tile + j] * scale - next) : 0.f;
            const int index = row * tile + j;
            probs[index] = half(weight);
            error[index] = half(weight - float(probs[index]));
            sum += weight;
        }
        total = fmaf(total, carry, sum + __shfl_xor_sync(0xffffffffu, sum, 1));
        peak = next;
        __syncwarp();
        fragment<matrix_a, tile, tile, tile, half, row_major> p0, p1;
        load_matrix_sync(p0, probs, tile);
        load_matrix_sync(p1, error, tile);
        for (int c = 0; c < pitch; c += tile) {
            fragment<matrix_b, tile, tile, tile, half, row_major> v;
            fragment<accumulator, tile, tile, tile, float> pv;
            load_matrix_sync(v, sv + c, pitch);
            fill_fragment(pv, 0.f);
            mma_sync(pv, p0, v, pv);
            mma_sync(pv, p1, v, pv);
            store_matrix_sync(product, pv, tile, mem_row_major);
            __syncwarp();
            for (int j = part; j < tile; j += 2) {
                const int index = row * pitch + c + j;
                output[index] = fmaf(output[index], carry, product[row * tile + j]);
            }
            __syncwarp();
        }
    }
    if (query + row < seq) {
        const int target = (batch * seq + query + row) * p.d + head * width;
        for (int c = part; c < width; c += 2) out[target + c] = half(output[row * pitch + c] / total);
    }
#endif
}

extern "C" __global__ void mt_save_cross(
    const half* kv, half* cache,
    Params p) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    int i = int(index) + p.base * 128;
    if (i >= p.rows * p.d) return;
    int row = i / p.d, c = i % p.d, width = p.d / p.heads;
    int dst = (c / width * p.rows + row) * width + c % width;
    cache[dst] = kv[row * 2 * p.d + c];
    cache[p.rows * p.d + dst] = kv[row * 2 * p.d + p.d + c];
}

extern "C" __global__ void mt_save_self(
    const half* qkv, half* cache,
    const State* state, Params p) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const State& s = *state;
    int c = int(index) + p.base * 128;
    if (c >= p.d || s.done) return;
    int width = p.d / p.heads;
    int dst = (c / width * p.capacity + s.step) * width + c % width;
    cache[dst] = qkv[p.d + c];
    cache[p.capacity * p.d + dst] = qkv[2 * p.d + c];
}

// Merges the online softmax summaries of the block's eight warps. Every thread leaves with the
// block's peak and sum; warp 0 leaves with the values weighted against that peak.
template<int Columns>
__device__ __forceinline__ void merge_warps(float (&acc)[Columns], float& peak, float& sum,
                                            float* partial, float* peaks, float* sums) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    for (int j = 0; j < Columns; ++j) partial[(warp * Columns + j) * 32 + lane] = acc[j];
    if (!lane) {
        peaks[warp] = peak;
        sums[warp] = sum;
    }
    __syncthreads();
    peak = peaks[0];
    for (int i = 1; i < 8; ++i) peak = fmaxf(peak, peaks[i]);
    sum = 0;
    for (int j = 0; j < Columns; ++j) acc[j] = 0;
    for (int i = 0; i < 8; ++i) {
        const float weight = sums[i] > 0 ? expf(peaks[i] - peak) : 0;
        sum = fmaf(weight, sums[i], sum);
        for (int j = 0; j < Columns; ++j)
            acc[j] = fmaf(weight, partial[(i * Columns + j) * 32 + lane], acc[j]);
    }
    __syncthreads();
}

// One block owns 64 keys of one head: eight warps with up to eight keys each. A warp loads every key
// and value the cache has room for before it looks at the state, so the block waits for memory once.
constexpr int kAttendKeys = 64;
template<int Columns>
__device__ __forceinline__ void attend(
    const half* q, const half* cache, const SourceToken* source, const State* state,
    half* out, float* summaries, unsigned* arrivals, const Params& p) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, width = p.d / p.heads;
    const int head = blockIdx.x / p.parts, part = blockIdx.x % p.parts, col = head * width;
    const int begin = part * kAttendKeys;
    const float infinity = __int_as_float(0x7f800000);
    __shared__ float partial[8 * Columns * 32], peaks[8], sums[8];
    __shared__ unsigned arrival;

    half query[Columns], keys[8][Columns], values[8][Columns];
    int ids[8];
    const half* first = cache + size_t(col) * p.capacity + size_t(begin + warp) * width + lane;
    const size_t to_values = size_t(p.capacity) * p.d;
    #pragma unroll
    for (int j = 0; j < Columns; ++j) query[j] = lane + 32 * j < width ? q[col + lane + 32 * j] : half(0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (begin + warp + 8 * i >= p.capacity) continue;
        #pragma unroll
        for (int j = 0; j < Columns; ++j) {
            const bool inside = lane + 32 * j < width;
            const half* key = first + 8 * i * width + 32 * j;
            keys[i][j] = inside ? key[0] : half(0);
            values[i][j] = inside ? key[to_values] : half(0);
        }
        ids[i] = p.mode ? source[begin + warp + 8 * i].id : -1;
    }
    const State s = *state;
    if (s.done) return;
    const int length = p.mode ? s.source_len : s.step + 1;
    const int active = (length + kAttendKeys - 1) / kAttendKeys;
    if (part >= active) return;
    bool visible[8];
    float score[8], peak = -infinity, sum = 0, acc[Columns] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        visible[i] = begin + warp + 8 * i < length && (!p.mode || ids[i] != p.pad);
        if (!visible[i]) continue;
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < Columns; ++j) dot = fmaf(float(query[j]), float(keys[i][j]), dot);
        score[i] = simd_sum(dot) * p.scale;
        peak = fmaxf(peak, score[i]);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!visible[i]) continue;
        const float weight = expf(score[i] - peak);
        sum += weight;
        #pragma unroll
        for (int j = 0; j < Columns; ++j) acc[j] = fmaf(weight, float(values[i][j]), acc[j]);
    }
    merge_warps(acc, peak, sum, partial, peaks, sums);
    if (active > 1) {
        // The last block of a head to finish merges the summaries of all of them.
        const int stride = Columns * 32 + 32;
        volatile float* mine = summaries + size_t(head * p.parts + part) * stride;
        if (!warp) {
            #pragma unroll
            for (int j = 0; j < Columns; ++j) mine[32 * j + lane] = acc[j];
            if (!lane) {
                mine[32 * Columns] = peak;
                mine[32 * Columns + 1] = sum;
            }
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) arrival = atomicInc(arrivals + head, active - 1);
        __syncthreads();
        if (arrival != unsigned(active - 1)) return;
        __threadfence();
        peak = -infinity;
        sum = 0;
        for (int j = 0; j < Columns; ++j) acc[j] = 0;
        for (int i = warp; i < active; i += 8) {
            const volatile float* other = summaries + size_t(head * p.parts + i) * stride;
            const float other_peak = other[32 * Columns], other_sum = other[32 * Columns + 1];
            const float next = fmaxf(peak, other_peak);
            const float before = sum > 0 ? expf(peak - next) : 0, now = other_sum > 0 ? expf(other_peak - next) : 0;
            sum = fmaf(now, other_sum, before * sum);
            for (int j = 0; j < Columns; ++j) acc[j] = fmaf(now, other[32 * j + lane], before * acc[j]);
            peak = next;
        }
        merge_warps(acc, peak, sum, partial, peaks, sums);
    }
    if (!warp)
        for (int j = 0; j < Columns; ++j)
            if (lane + 32 * j < width) out[col + lane + 32 * j] = half(acc[j] / sum);
}

#define MT_ATTEND(Columns) \
    extern "C" __global__ void mt_attend_##Columns( \
        const half* q, const half* cache, const SourceToken* source, const State* state, \
        half* out, float* summaries, unsigned* arrivals, Params p) { \
        attend<Columns>(q, cache, source, state, out, summaries, arrivals, p); \
    }
MT_ATTEND(1)
MT_ATTEND(2)
MT_ATTEND(4)
MT_ATTEND(8)

__device__ __forceinline__ unsigned short escape_bits(
    const int* offsets, const unsigned short* cols, const unsigned short* values, int row, int col) {
    int first = offsets[row], last = offsets[row + 1];
    while (first < last) {
        const int mid = first + (last - first) / 2;
        if (cols[mid] < col) first = mid + 1;
        else last = mid;
    }
    return values[first];
}

template<int Quant>
__device__ __forceinline__ float dot_and_bias(
    const half2* x, const unsigned char* weights, const unsigned char* aux, const float* bias,
    Params p, int row, unsigned lane, const int* offsets, const unsigned short* cols,
    const unsigned short* values) {
    const float* scales = reinterpret_cast<const float*>(aux);
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int i = 4 * lane; i < p.k; i += 128) {
        const size_t index = size_t(row) * p.k + i;
        const float2 v0 = __half22float2(x[i / 2]), v1 = __half22float2(x[i / 2 + 1]);
        float4 w;
        if constexpr (Quant == 1) {
            const char4 q = reinterpret_cast<const char4*>(weights)[index / 4];
            w = make_float4(q.x, q.y, q.z, q.w);
        } else if constexpr (Quant == 2) {
            const auto code = reinterpret_cast<const unsigned short*>(weights)[index / 4];
            const float scale = scales[size_t(row) * ((p.k + 31) / 32) + i / 32];
            w = make_float4((int(code & 15) - 8) * scale, (int((code >> 4) & 15) - 8) * scale,
                            (int((code >> 8) & 15) - 8) * scale, (int(code >> 12) - 8) * scale);
        } else if constexpr (Quant == 3) {
            const unsigned hi = reinterpret_cast<const unsigned*>(weights)[index / 4];
            const auto lo = reinterpret_cast<const unsigned short*>(aux)[index / 4];
            float u[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned h = hi >> (8 * j);
                unsigned short bits = ((h & 128u) << 8) | ((h & 127u) << 7) | (((lo >> (4 * j)) & 15u) << 3);
                if (p.escapes && bits == 0x8000u) bits = escape_bits(offsets, cols, values, row, i + j);
                u[j] = __half2float(__ushort_as_half(bits));
            }
            w = make_float4(u[0], u[1], u[2], u[3]);
        } else {
            const auto* w2 = reinterpret_cast<const half2*>(weights) + index / 2;
            const float2 w0 = __half22float2(w2[0]), w1 = __half22float2(w2[1]);
            w = make_float4(w0.x, w0.y, w1.x, w1.y);
        }
        a0 = fmaf(v0.x, w.x, a0);
        a1 = fmaf(v0.y, w.y, a1);
        a2 = fmaf(v1.x, w.z, a2);
        a3 = fmaf(v1.y, w.w, a3);
    }
    const float dot = simd_sum((a0 + a1) + (a2 + a3));
    return Quant == 1 ? fmaf(dot, scales[row], bias[row]) : dot + bias[row];
}

__device__ __forceinline__ float gemv_row(
    const half2* x, const unsigned char* weights, const unsigned char* aux, const float* bias,
    Params p, int row, unsigned lane, const int* offsets, const unsigned short* cols,
    const unsigned short* values) {
    if (p.quant == 0) return dot_and_bias<0>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
    if (p.quant == 1) return dot_and_bias<1>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
    if (p.quant == 2) return dot_and_bias<2>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
    return dot_and_bias<3>(x, weights, aux, bias, p, row, lane, offsets, cols, values);
}

extern "C" __global__ void mt_gemv(
    const half* x, const unsigned char* weights,
    const unsigned char* aux, const float* bias,
    const State* state, half* out, float*, const int* offsets,
    const unsigned short* cols, const unsigned short* values, Params p) {
    unsigned group = blockIdx.x;
    unsigned tid = threadIdx.x;
    const State& s = *state;
    int row = (int(group) + p.base) * 4 + tid / 32;
    if (s.done) return;
    extern __shared__ half2 cache[];
    const half2* input = reinterpret_cast<const half2*>(x);
    if (p.k >= 512) {
        for (int i = tid; i < p.k / 2; i += 128) cache[i] = input[i];
        __syncthreads();
        input = cache;
    }
    if (row >= p.n) return;
    float value = gemv_row(input, weights, aux, bias, p, row, tid & 31, offsets, cols, values);
    if ((tid & 31) == 0)
        out[row] = half(p.epi == 4 ? float(out[row]) + value : epilogue(value, p.epi));
}

__device__ __forceinline__ Candidate better(Candidate a, Candidate b) {
    return (b.value > a.value || (b.value == a.value && b.token < a.token)) ? b : a;
}

extern "C" __global__ void mt_head(
    const half* x, const unsigned char* weights,
    const unsigned char* aux, const float* bias,
    const State* state, Candidate* candidates, float* logits, const int* offsets,
    const unsigned short* cols, const unsigned short* values, Params p) {
    unsigned group = blockIdx.x;
    unsigned tid = threadIdx.x;
    const State& s = *state;
    if (s.done || (!s.capture && !s.count && s.forced_bos >= 0)) return;
    extern __shared__ half2 cache[];
    const half2* input = reinterpret_cast<const half2*>(x);
    if (p.k >= 512) {
        for (int i = tid; i < p.k / 2; i += 128) cache[i] = input[i];
        __syncthreads();
        input = cache;
    }
    int part = int(group) + p.base;
    unsigned lane = tid & 31, warp = tid / 32;
    Candidate best{-__int_as_float(0x7f800000), p.n};
    for (int i = 0; i < p.rows; i += 4) {
        int row = p.rows * part + i + warp;
        if (row >= p.n) continue;
        float v = gemv_row(input, weights, aux, bias, p, row, lane, offsets, cols, values);
        if (!lane && s.capture) logits[size_t(s.count) * p.n + row] = v;
        if (row != p.pad) best = better(best, {v, row});
    }
    __shared__ Candidate scratch[4];
    if (!lane) scratch[warp] = best;
    __syncthreads();
    if (!tid) candidates[part] = better(better(scratch[0], scratch[1]), better(scratch[2], scratch[3]));
}

extern "C" __global__ void mt_select(
    const Candidate* candidates, State* state,
    int* tokens, Params p) {
    unsigned tid = threadIdx.x;
    State& s = *state;
    if (s.done) return;
    int forced = s.count == 0 ? s.forced_bos : -1;
    Candidate best{-__int_as_float(0x7f800000), p.n};
    if (forced < 0) {
        for (int i = tid; i < p.parts; i += 128) best = better(best, candidates[i]);
        for (unsigned shift = 16; shift > 0; shift /= 2)
            best = better(best, {__shfl_xor_sync(0xffffffffu, best.value, shift), __shfl_xor_sync(0xffffffffu, best.token, shift)});
    }
    __shared__ Candidate scratch[4];
    if ((tid & 31) == 0) scratch[tid / 32] = best;
    __syncthreads();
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

// ------------------------------------------------------- fused FP16 decoder step
// The kernels above are one operation each. These fold what surrounds a matrix-vector product
// into it: the layer norm of its input, the residual, and the cache write of keys and values.
// A row's weights are requested before anything else, so the norm runs while they travel.

__device__ __forceinline__ float2 to_floats(unsigned bits) {
    half2 h;
    *reinterpret_cast<unsigned*>(&h) = bits;
    return __half22float2(h);
}

// Loads (L * 128) weights of a row per warp, eight bytes per lane and load.
template<int L>
struct RowPart {
    uint2 bits[L];
    __device__ __forceinline__ void load(const half* weights) {
        const uint2* first = reinterpret_cast<const uint2*>(weights) + (threadIdx.x & 31);
        #pragma unroll
        for (int i = 0; i < L; ++i) bits[i] = first[32 * i];
    }
    __device__ __forceinline__ void accumulate(const half* x, float (&a)[4]) const {
        const uint2* first = reinterpret_cast<const uint2*>(x) + (threadIdx.x & 31);
        #pragma unroll
        for (int i = 0; i < L; ++i) {
            const uint2 v = first[32 * i];
            const float2 v0 = to_floats(v.x), v1 = to_floats(v.y);
            const float2 w0 = to_floats(bits[i].x), w1 = to_floats(bits[i].y);
            a[0] = fmaf(v0.x, w0.x, a[0]);
            a[1] = fmaf(v0.y, w0.y, a[1]);
            a[2] = fmaf(v1.x, w1.x, a[2]);
            a[3] = fmaf(v1.y, w1.y, a[3]);
        }
    }
};

// The input of a product, copied to shared memory and normalized in the order of mt_norm if the
// norm has weights. request() only issues the loads, so they travel together with the row's.
template<int L>
struct Input {
    uint2 bits;
    float scale[L], shift[L];
    __device__ __forceinline__ void request(const half* x, const float* scales, const float* shifts, int count) {
        const int tid = threadIdx.x;
        if (tid < count / 4) bits = reinterpret_cast<const uint2*>(x)[tid];
        if (!scales) return;
        #pragma unroll
        for (int i = 0; i < L; ++i) {
            scale[i] = scales[tid + 128 * i];
            shift[i] = shifts[tid + 128 * i];
        }
    }
    __device__ __forceinline__ void take(const half* x, const float* scales, const float* shifts,
                                         half* shared, float* scratch, int count, float eps) const {
        const int tid = threadIdx.x;
        if (tid < count / 4) reinterpret_cast<uint2*>(shared)[tid] = bits;
        for (int i = tid + 128; i < count / 4; i += 128)
            reinterpret_cast<uint2*>(shared)[i] = reinterpret_cast<const uint2*>(x)[i];
        __syncthreads();
        if (!scales) return;
        float sum = 0;
        for (int c = tid; c < count; c += 128) sum += float(shared[c]);
        const float mean = group_sum(sum, tid, scratch) / count;
        float square = 0;
        for (int c = tid; c < count; c += 128) {
            const float v = float(shared[c]) - mean;
            square = fmaf(v, v, square);
        }
        const float inv = rsqrtf(group_sum(square, tid, scratch) / count + eps);
        for (int c = tid, i = 0; c < count; c += 128, ++i) {
            const float gain = i < L ? scale[i] : scales[c], offset = i < L ? shift[i] : shifts[c];
            shared[c] = half(fmaf((float(shared[c]) - mean) * inv, gain, offset));
        }
        __syncthreads();
    }
};

// p.k must be a multiple of L * 128. `scale` null: x is used as it is. `normalized`: where to keep
// the normalized input for a later residual. `cache`: rows d..3d are this step's key and value.
template<int L>
__device__ __forceinline__ void project(
    const half* x, const half* weights, const float* bias, const float* scale, const float* shift,
    const half* residual, half* normalized, half* cache, const State* state, half* out, const Params& p) {
    extern __shared__ __align__(16) half input[];
    __shared__ float scratch[4];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + threadIdx.x / 32;
    const half* own = weights + size_t(row) * p.k;
    RowPart<L> part;
    part.load(own);
    Input<L> source;
    source.request(x, scale, shift, p.k);
    const float offset = bias[row], base = p.epi == 4 ? float(residual[row]) : 0.0f;
    const int done = state->done, step = state->step;
    if (done) return;
    source.take(x, scale, shift, input, scratch, p.k, p.eps);
    float a[4] = {};
    part.accumulate(input, a);
    for (int k = L * 128; k < p.k; k += L * 128) {
        part.load(own + k);
        part.accumulate(input + k, a);
    }
    const float value = simd_sum((a[0] + a[1]) + (a[2] + a[3])) + offset;
    if (!lane) {
        const half result = half(p.epi == 4 ? base + value : epilogue(value, p.epi));
        out[row] = result;
        if (cache && row >= p.d) {
            const int c = (row - p.d) % p.d, width = p.d / p.heads;
            const size_t values = row >= 2 * p.d ? size_t(p.capacity) * p.d : 0;
            cache[values + (c / width * p.capacity + step) * width + c % width] = result;
        }
    }
    if (normalized && blockIdx.x == 0)
        for (int c = threadIdx.x; c < p.k; c += 128) normalized[c] = input[c];
}

// Scores the vocabulary in blocks of p.rows entries. The last block to finish picks the token.
template<int L>
__device__ __forceinline__ void pick(
    const half* x, const half* weights, const float* bias, const float* scale, const float* shift,
    State* state, Candidate* candidates, int* tokens, float* logits, unsigned* arrivals, const Params& p) {
    extern __shared__ __align__(16) half input[];
    __shared__ float scratch[4];
    __shared__ Candidate best_of[4];
    __shared__ unsigned arrival;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, first = blockIdx.x * p.rows + warp;
    RowPart<L> ready, next;
    if (first < p.n) next.load(weights + size_t(first) * p.k);
    Input<L> source;
    source.request(x, scale, shift, p.k);
    const State s = *state;
    if (s.done) return;
    const int forced = s.count == 0 ? s.forced_bos : -1;
    Candidate best{-__int_as_float(0x7f800000), p.n};
    if (forced < 0 || s.capture) {
        source.take(x, scale, shift, input, scratch, p.k, p.eps);
        for (int i = 0; i < p.rows; i += 4) {
            const int row = first + i;
            if (row >= p.n) break;
            ready = next;
            if (i + 4 < p.rows && row + 4 < p.n) next.load(weights + size_t(row + 4) * p.k);
            float a[4] = {};
            ready.accumulate(input, a);
            const float value = simd_sum((a[0] + a[1]) + (a[2] + a[3])) + bias[row];
            if (!lane && s.capture) logits[size_t(s.count) * p.n + row] = value;
            if (row != p.pad) best = better(best, {value, row});
        }
    }
    if (!lane) best_of[warp] = best;
    __syncthreads();
    if (!tid) {
        candidates[blockIdx.x] = better(better(best_of[0], best_of[1]), better(best_of[2], best_of[3]));
        __threadfence();
        arrival = atomicInc(arrivals, p.parts - 1);
    }
    __syncthreads();
    if (arrival != unsigned(p.parts - 1)) return;
    __threadfence();
    best = {-__int_as_float(0x7f800000), p.n};
    for (int i = tid; i < p.parts; i += 128) {
        const volatile Candidate& other = candidates[i];
        best = better(best, {other.value, other.token});
    }
    for (unsigned shift_by = 16; shift_by > 0; shift_by /= 2)
        best = better(best, {__shfl_xor_sync(0xffffffffu, best.value, shift_by),
                             __shfl_xor_sync(0xffffffffu, best.token, shift_by)});
    if (!lane) best_of[warp] = best;
    __syncthreads();
    if (!tid) {
        int choice = forced >= 0 ? forced
            : better(better(best_of[0], best_of[1]), better(best_of[2], best_of[3])).token;
        // A non-finite checkpoint can leave no ranked candidate.
        if (choice >= p.n) choice = p.mode;
        tokens[s.prefix_len + s.count] = choice;
        state->count = s.count + 1;
        state->done = choice == p.mode || s.count + 1 == s.limit;
        if (choice != p.mode && s.count + 1 != s.limit) state->step = s.step + 1;
    }
}

#define MT_FUSED(L) \
    extern "C" __global__ void mt_project_##L( \
        const half* x, const half* weights, const float* bias, const float* scale, const float* shift, \
        const half* residual, half* normalized, half* cache, const State* state, half* out, Params p) { \
        project<L>(x, weights, bias, scale, shift, residual, normalized, cache, state, out, p); \
    } \
    extern "C" __global__ void mt_pick_##L( \
        const half* x, const half* weights, const float* bias, const float* scale, const float* shift, \
        State* state, Candidate* candidates, int* tokens, float* logits, unsigned* arrivals, Params p) { \
        pick<L>(x, weights, bias, scale, shift, state, candidates, tokens, logits, arrivals, p); \
    }
MT_FUSED(4)
MT_FUSED(8)
MT_FUSED(16)

extern "C" __global__ void mt_advance(State* state, Params) {
    ++state->step;
}

// Bias, activation and the residual add stay in FP32 before storing FP16.
extern "C" __global__ void mt_apply_epi(
    const float* products, const float* bias, half* output, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.rows * p.n) return;
    float value = products[i] + bias[i % p.n];
    output[i] = __float2half_rn(p.epi == 4 ? float(output[i]) + value : epilogue(value, p.epi));
}

// ---------------------------------------------------------------- beam search
// All rows of all beams advance one position together. Row r's self-attention
// keys for position j live in cache slot BeamTable[r][j], the row whose
// hypothesis wrote that position, so reordering beams never copies the cache.

constexpr int kBeamChunk = 4096;
constexpr int kBeamPartStride = 34;

extern "C" __global__ void mt_beam_embed(
    const half* table, const float* positions, const int* tokens, half* out, Params p) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x) + p.base * 128;
    if (i >= p.rows * p.d) return;
    int row = i / p.d, c = i % p.d, token = tokens[row];
    int pos = p.mode == 2 ? (token == p.pad ? p.pad : p.step + p.pad + 1) : p.step;
    out[i] = half(float(table[size_t(token) * p.d + c]) * p.scale + positions[pos * p.d + c]);
}

// Cache layout per layer: [slot][key, value][head][capacity][width].
extern "C" __global__ void mt_beam_save_self(const half* qkv, half* cache, Params p) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x) + p.base * 128;
    if (i >= p.rows * p.d) return;
    int row = i / p.d, c = i % p.d, width = p.d / p.heads;
    size_t dst = size_t(row) * 2 * p.d * p.capacity + (c / width * p.capacity + p.step) * width + c % width;
    cache[dst] = qkv[row * 3 * p.d + p.d + c];
    cache[dst + size_t(p.d) * p.capacity] = qkv[row * 3 * p.d + 2 * p.d + c];
}

struct Slotted {
    const int* slots;
    int slot_stride, width;
    __device__ int operator()(int row) const { return slots[row] * slot_stride + row * width; }
};

// mode 0: causal self-attention through the slot table; mode 1: cross-attention
// to the row's own sentence, whose cache is [layer][key, value][head][source][width].
extern "C" __global__ void mt_beam_attention(
    const half* qkv, const half* cache, const int* table, const BeamRow* rows,
    const SourceToken* source, half* out, Params p) {
    int index = int(blockIdx.x) + p.base, width = p.d / p.heads;
    int row = index / p.heads, col = index % p.heads * width;
    __shared__ float partial[4 * 256], peaks[4], sums[4];
    if (p.mode == 0) {
        const half* keys = cache + col * p.capacity;
        attention(qkv + row * 3 * p.d + col, keys, keys + p.d * p.capacity, source,
                  out + row * p.d + col, width, p.step + 1,
                  Slotted{table + row * p.capacity, 2 * p.d * p.capacity, width},
                  p.pad, false, p.scale, threadIdx.x, partial, peaks, sums);
        return;
    }
    BeamRow info = rows[row];
    const half* keys = cache + info.cross_off + size_t(p.layer) * 2 * p.d * info.source_len
        + col * info.source_len;
    attention(qkv + row * p.d + col, keys, keys + p.d * info.source_len, source + info.source_off,
              out + row * p.d + col, width, info.source_len, Strided{width}, p.pad, true,
              p.scale, threadIdx.x, partial, peaks, sums);
}

// (value desc, token asc) is a strict total order; ranks_after walks it from `prev`.
__device__ __forceinline__ bool ranks_after(Candidate prev, Candidate c) {
    return c.value < prev.value || (c.value == prev.value && c.token > prev.token);
}

__device__ __forceinline__ Candidate group_best(Candidate c, unsigned tid, Candidate* scratch) {
    for (unsigned shift = 16; shift > 0; shift /= 2)
        c = better(c, {__shfl_xor_sync(0xffffffffu, c.value, shift),
                       __shfl_xor_sync(0xffffffffu, c.token, shift)});
    if ((tid & 31) == 0) scratch[tid / 32] = c;
    __syncthreads();
    Candidate best = scratch[0];
    for (int i = 1; i < 8; ++i) best = better(best, scratch[i]);
    __syncthreads();
    return best;
}

__device__ __forceinline__ float group_reduce(float x, bool maximum, unsigned tid, float* scratch) {
    for (unsigned shift = 16; shift > 0; shift /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, x, shift);
        x = maximum ? fmaxf(x, other) : x + other;
    }
    if ((tid & 31) == 0) scratch[tid / 32] = x;
    __syncthreads();
    float r = scratch[0];
    for (int i = 1; i < 8; ++i) r = maximum ? fmaxf(r, scratch[i]) : r + scratch[i];
    __syncthreads();
    return r;
}

// One block per (row, vocabulary chunk): the chunk's max, sum of exp and top
// `keep` logits. p.pad is the suppressed token (-1 for none); p.mode set
// renormalises, excluding it from the sum as well. p.epi adds the bias.
extern "C" __global__ void mt_beam_scores(
    const float* logits, const float* bias, float* parts, Params p) {
    const unsigned tid = threadIdx.x;
    int index = int(blockIdx.x) + p.base, row = index / p.parts, part = index % p.parts;
    int begin = part * kBeamChunk, count = min(p.n - begin, kBeamChunk);
    __shared__ float values[kBeamChunk];
    __shared__ float scratch[8];
    __shared__ Candidate best_scratch[8];
    const float infinity = __int_as_float(0x7f800000);
    float peak = -infinity;
    for (int i = int(tid); i < count; i += 256) {
        float v = logits[size_t(row) * p.n + begin + i] + (p.epi ? bias[begin + i] : 0.0f);
        values[i] = v;
        if (!(p.mode && begin + i == p.pad)) peak = fmaxf(peak, v);
    }
    peak = group_reduce(peak, true, tid, scratch);
    float sum = 0;
    for (int i = int(tid); i < count; i += 256)
        if (!(p.mode && begin + i == p.pad)) sum += expf(values[i] - peak);
    sum = group_reduce(sum, false, tid, scratch);
    float* out = parts + size_t(index) * kBeamPartStride;
    if (tid == 0) {
        out[0] = peak;
        out[1] = sum;
    }
    Candidate prev{infinity, -1};
    for (int k = 0; k < p.keep; ++k) {
        Candidate best{-infinity, p.n};
        for (int i = int(tid); i < count; i += 256) {
            Candidate c{values[i], begin + i};
            if (c.token != p.pad && ranks_after(prev, c)) best = better(best, c);
        }
        best = group_best(best, tid, best_scratch);
        if (tid == 0) {
            out[2 + 2 * k] = best.value;
            out[3 + 2 * k] = __int_as_float(best.token);
        }
        prev = best;
    }
}

// One block per row: merge the chunks into log-probabilities
// logit - logsumexp and the row's top `keep` (log-probability, token) pairs.
extern "C" __global__ void mt_beam_select(const float* parts, Candidate* out, Params p) {
    const unsigned tid = threadIdx.x;
    int row = int(blockIdx.x) + p.base;
    const float* first = parts + size_t(row) * p.parts * kBeamPartStride;
    __shared__ float scratch[8];
    __shared__ Candidate best_scratch[8];
    const float infinity = __int_as_float(0x7f800000);
    float peak = -infinity;
    for (int i = int(tid); i < p.parts; i += 256) peak = fmaxf(peak, first[i * kBeamPartStride]);
    peak = group_reduce(peak, true, tid, scratch);
    float sum = 0;
    for (int i = int(tid); i < p.parts; i += 256) {
        const float* part = first + i * kBeamPartStride;
        sum += part[1] * expf(part[0] - peak);
    }
    const float total = peak + logf(group_reduce(sum, false, tid, scratch));
    Candidate prev{infinity, -1};
    for (int k = 0; k < p.keep; ++k) {
        Candidate best{-infinity, p.n};
        for (int i = int(tid); i < p.parts * p.keep; i += 256) {
            const float* part = first + (i / p.keep) * kBeamPartStride + 2 + 2 * (i % p.keep);
            Candidate c{part[0], __float_as_int(part[1])};
            if (c.token < p.n && ranks_after(prev, c)) best = better(best, c);
        }
        best = group_best(best, tid, best_scratch);
        if (tid == 0) out[row * p.keep + k] = {best.value - total, best.token};
        prev = best;
    }
}
