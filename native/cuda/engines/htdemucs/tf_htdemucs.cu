// SPDX-License-Identifier: MIT
#include "tf_cuda_common.cuh"

// Not <mma.h>: an ordinary installation lacks half of it.
#include "tf_cuda_wmma.cuh"

__device__ inline float warp_sum(float x) {
    for (int delta = 16; delta; delta /= 2) x += __shfl_xor_sync(0xffffffff, x, delta);
    return x;
}

struct Params {
    int m, n, k, f, t, c, of, ot, sf, st, kf, kt, pf, pt, dilation, mode, fp32, base;
};

__device__ inline float gelu(float x) {
    float z = x * 0.7071067811865475f;
    float a = fabsf(z);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float error_fn = 1.0f - (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                         - 0.284496736f) * t + 0.254829592f) * t) * expf(-a * a);
    return 0.5f * x * (1.0f + (z < 0.0f ? -error_fn : error_fn));
}

__device__ inline float glu(float a, float b) { return a / (1.0f + expf(-b)); }

#if HT_FLOAT_ACTIVATIONS
using HTValue = float;

// Promote the active matrix into a single reusable workspace. No second
// checkpoint or expanded copy of all projection weights is needed.
extern "C" __global__ void ht_promote(const half* w, float* out, int count) {
    int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i < count) out[i] = float(w[i]);
}
// FP32 attention with 64 channels per head. A block computes 64 queries of one head and reads
// 64 keys at a time. A thread holds the scores of 4 queries against 8 keys in registers, then
// 8 channels of the output for the same queries. Every shared load brings four values that
// all of its products use, and neighbouring lanes read neighbouring addresses.
constexpr int att_rows = 64, att_keys = 64, att_width = 64;
constexpr int att_r = 4, att_k = 8, att_down = att_rows / att_r, att_across = att_keys / att_k;
constexpr int att_threads = att_down * att_across, att_d = att_width / att_across;

extern "C" __global__ void __launch_bounds__(att_threads, 2) ht_attention_64(
    const float* q, const float* kv, float* out, Params p) {
    constexpr int vectors = att_width / 4, fetch = vectors * att_keys / att_threads, tiles = att_keys / 4;
    constexpr float log2e = 1.4426950408889634f, lowest = -3.402823466e38f;
    // `held` has the keys as [channels / 4][key], then the values as [key / 4][channel].
    __shared__ __align__(16) float4 query[vectors * att_rows], held[vectors * att_keys], prob[tiles * att_rows];
    const int tid = threadIdx.x, down = tid / att_across, right = tid % att_across;
    const int group = blockIdx.x + p.base, head = group % p.k, start = group / p.k * att_rows;
    const int qstride = p.mode ? p.c : 3 * p.c, stride = p.mode ? 2 * p.c : 3 * p.c;
    const float4 none = make_float4(0, 0, 0, 0);
    q += head * att_width;
    kv += head * att_width + (p.mode ? 0 : p.c);
    for (int i = tid; i < vectors * att_rows; i += att_threads) {
        const int c = i % 4 + i / (4 * att_rows) * 4, row = i / 4 % att_rows;
        query[c * att_rows + row] = start + row < p.m
            ? reinterpret_cast<const float4*>(q + (start + row) * qstride)[c] : none;
    }
    float4 next[fetch];
    auto load_keys = [&](int begin) {
        #pragma unroll
        for (int j = 0; j < fetch; ++j) {
            const int i = j * att_threads + tid, c = i % 4 + i / (4 * att_keys) * 4, key = begin + i / 4 % att_keys;
            next[j] = key < p.n ? reinterpret_cast<const float4*>(kv + key * stride)[c] : none;
        }
    };
    float peak[att_r], total[att_r] = {}, sum[att_r][att_d] = {};
    #pragma unroll
    for (int r = 0; r < att_r; ++r) peak[r] = lowest;
    load_keys(0);
    for (int begin = 0; begin < p.n; begin += att_keys) {
        #pragma unroll
        for (int j = 0; j < fetch; ++j) {
            const int i = j * att_threads + tid;
            held[(i % 4 + i / (4 * att_keys) * 4) * att_keys + i / 4 % att_keys] = next[j];
        }
        // Fetch the values while the scores are computed, and the next keys during the sums.
        #pragma unroll
        for (int j = 0; j < fetch; ++j) {
            const int i = j / 4 * att_threads + tid, key = begin + i / 4 % tiles * 4 + j % 4;
            next[j] = key < p.n
                ? reinterpret_cast<const float4*>(kv + p.c + key * stride)[i % 4 + i / att_keys * 4] : none;
        }
        __syncthreads();
        float score[att_r][att_k] = {};
        #pragma unroll 8
        for (int c = 0; c < vectors; ++c) {
            float4 a[att_r], b[att_k];
            #pragma unroll
            for (int r = 0; r < att_r; ++r) a[r] = query[c * att_rows + down + r * att_down];
            #pragma unroll
            for (int k = 0; k < att_k; ++k) b[k] = held[c * att_keys + right + k * att_across];
            #pragma unroll
            for (int r = 0; r < att_r; ++r)
                #pragma unroll
                for (int k = 0; k < att_k; ++k)
                    score[r][k] = fmaf(a[r].w, b[k].w, fmaf(a[r].z, b[k].z,
                                  fmaf(a[r].y, b[k].y, fmaf(a[r].x, b[k].x, score[r][k]))));
        }
        #pragma unroll
        for (int r = 0; r < att_r; ++r) {
            float high = peak[r];
            #pragma unroll
            for (int k = 0; k < att_k; ++k) {
                score[r][k] = begin + right + k * att_across < p.n ? score[r][k] * (0.125f * log2e) : lowest;
                high = fmaxf(high, score[r][k]);
            }
            #pragma unroll
            for (int lane = 1; lane < att_across; lane *= 2)
                high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, lane));
            const float past = tf_ex2_ftz(peak[r] - high);
            peak[r] = high;
            total[r] *= past;
            #pragma unroll
            for (int d = 0; d < att_d; ++d) sum[r][d] *= past;
            #pragma unroll
            for (int k = 0; k < att_k; ++k) {
                const int key = right + k * att_across, tile = key / 4;
                const float weight = tf_ex2_ftz(score[r][k] - high);
                total[r] += weight;
                reinterpret_cast<float*>(prob + tile * att_rows + (down + r * att_down + 4 * tile) % att_rows)[key % 4] = weight;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < fetch; j += 4) {
            const int i = j / 4 * att_threads + tid;
            float4* to = held + i / 4 % tiles * att_width + (i % 4 + i / att_keys * 4) * 4;
            to[0] = make_float4(next[j].x, next[j + 1].x, next[j + 2].x, next[j + 3].x);
            to[1] = make_float4(next[j].y, next[j + 1].y, next[j + 2].y, next[j + 3].y);
            to[2] = make_float4(next[j].z, next[j + 1].z, next[j + 2].z, next[j + 3].z);
            to[3] = make_float4(next[j].w, next[j + 1].w, next[j + 2].w, next[j + 3].w);
        }
        load_keys(begin + att_keys);
        __syncthreads();
        #pragma unroll 8
        for (int tile = 0; tile < tiles; ++tile) {
            float4 a[att_r], b[att_d];
            #pragma unroll
            for (int r = 0; r < att_r; ++r) a[r] = prob[tile * att_rows + (down + r * att_down + 4 * tile) % att_rows];
            #pragma unroll
            for (int d = 0; d < att_d; ++d) b[d] = held[tile * att_width + right + d * att_across];
            #pragma unroll
            for (int r = 0; r < att_r; ++r)
                #pragma unroll
                for (int d = 0; d < att_d; ++d)
                    sum[r][d] = fmaf(a[r].w, b[d].w, fmaf(a[r].z, b[d].z,
                                fmaf(a[r].y, b[d].y, fmaf(a[r].x, b[d].x, sum[r][d]))));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < att_r; ++r) {
        // Each lane added up the weights of its own keys.
        #pragma unroll
        for (int lane = 1; lane < att_across; lane *= 2) total[r] += __shfl_xor_sync(0xffffffff, total[r], lane);
        const int row = start + down + r * att_down;
        if (row >= p.m) continue;
        const float inverse = 1.0f / total[r];
        #pragma unroll
        for (int d = 0; d < att_d; ++d) out[row * p.c + head * att_width + right + d * att_across] = sum[r][d] * inverse;
    }
}

// Fuse the 3-tap gather and projection. An eight-lane group owns one
// time-frequency token. Share unshuffled FP32 weights across 32 tokens
// instead of materializing [frames * bins, 3 * C] in global memory.
template<int C>
__device__ void dconv_input_float(const float* x, const half* w, const float* b,
                                   float* y, Params p) {
    constexpr int hidden = C / 8;
    __shared__ float weight[hidden][3][C];
    const int tid = threadIdx.x, lane = tid % 8;
    const int token = (int(blockIdx.x) + p.base) * 32 + tid / 8;
    const int rows = p.f * p.t;
    for (int i = tid; i < hidden * C * 3; i += 256) {
        const int h = i / (3 * C), c = i / 3 % C, tap = i % 3;
        weight[h][tap][c] = float(w[i]);
    }
    __syncthreads();
    float acc[hidden] = {};
    #pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int src = token + (tap - 1) * p.dilation * p.f;
        if (src >= 0 && src < rows) {
            #pragma unroll
            for (int i = 0; i < C; i += 8) {
                const float val = x[src * C + i + lane];
                #pragma unroll
                for (int h = 0; h < hidden; ++h)
                    acc[h] += weight[h][tap][i + lane] * val;
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < hidden; ++h) {
        #pragma unroll
        for (int delta = 4; delta; delta /= 2)
            acc[h] += __shfl_xor_sync(0xffffffff, acc[h], delta);
        if (!lane && token < rows) y[token * hidden + h] = acc[h] + b[h];
    }
}
extern "C" __global__ void ht_dconv_float_48(
    const float* x, const half* w, const float* b, float* y, Params p) {
    dconv_input_float<48>(x, w, b, y, p);
}
extern "C" __global__ void ht_dconv_float_96(
    const float* x, const half* w, const float* b, float* y, Params p) {
    dconv_input_float<96>(x, w, b, y, p);
}

__device__ inline float4 half4_load(const float* x) {
    return *reinterpret_cast<const float4*>(x);
}
__device__ inline void half4_store(float* x, float4 f) {
    *reinterpret_cast<float4*>(x) = f;
}
#else
using HTValue = half;
#endif

__device__ inline float sample(const HTValue* half_src, int i, int fp32) {
    return fp32 ? ((const float*)half_src)[i] : float(half_src[i]);
}

__device__ inline float4 half4_load(const half* x) {
    const auto* v = reinterpret_cast<const half2*>(x);
    const float2 a = __half22float2(v[0]), b = __half22float2(v[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ inline void half4_store(half* x, float4 f) {
    auto* out = reinterpret_cast<half2*>(x);
    out[0] = __floats2half2_rn(f.x, f.y);
    out[1] = __floats2half2_rn(f.z, f.w);
}

// Each row holds one time/frequency token with its channels contiguous.
extern "C" __global__ void ht_tables(
    float* table,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    if (i >= p.m) return;
    float angle = 6.283185307179586f * float(i) / float(p.m);
    table[3 * i] = cosf(angle);
    table[3 * i + 1] = sinf(angle);
    table[3 * i + 2] = 0.5f - 0.5f * table[3 * i];
}

__device__ inline void fft(float2* data, const float* table, int n, int lane, bool inverse) {
    __syncthreads();
    for (int step = 1; step < n; step *= 2) {
        for (int pair = lane; pair < n / 2; pair += 256) {
            int phase = pair % step;
            int left = (pair / step) * (2 * step) + phase;
            int w = 3 * phase * (n / (2 * step));
            float c = table[w], s = inverse ? table[w + 1] : -table[w + 1];
            float2 a = data[left], b = data[left + step];
            float2 z = make_float2(b.x * c - b.y * s, b.x * s + b.y * c);
            data[left] = make_float2(a.x + z.x, a.y + z.y);
            data[left + step] = make_float2(a.x - z.x, a.y - z.y);
        }
        __syncthreads();
    }
}

extern "C" __global__ void ht_stft(
    const float* audio,
    const float* table,
    float* spectrum,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    __shared__ float2 data[4096];
    int frame = (group + p.base) % p.t, channel = (group + p.base) / p.t;
    int pad = 3 * (p.n / 2), right = pad + p.t * p.n - p.k;
    int extra = max(0, right - p.k + 1);
    // For very short clips, extend with zeros before reflecting.
    int extended = p.k + extra;
    int start = frame * p.n - pad;
    int shift = 32 - ((31 - __clz(p.m)));
    if (start >= 0 && start <= p.k - p.m && (channel * p.k + start) % 4 == 0) {
        for (int i = lane * 4; i < p.m; i += 256 * 4) {
            const float4 x = *reinterpret_cast<const float4*>(audio + channel * p.k + start + i);
            data[__brev(unsigned(i)) >> shift] = make_float2(x.x * table[3 * i + 2], 0);
            data[__brev(unsigned(i + 1)) >> shift] = make_float2(x.y * table[3 * i + 5], 0);
            data[__brev(unsigned(i + 2)) >> shift] = make_float2(x.z * table[3 * i + 8], 0);
            data[__brev(unsigned(i + 3)) >> shift] = make_float2(x.w * table[3 * i + 11], 0);
        }
    } else {
        for (int i = lane; i < p.m; i += 256) {
            int loc = start + i;
            loc = loc < 0 ? -loc : (loc >= extended ? 2 * extended - 2 - loc : loc);
            float x = loc >= 0 && loc < p.k ? audio[channel * p.k + loc] : 0.0f;
            data[__brev(unsigned(i)) >> shift] = make_float2(x * table[3 * i + 2], 0);
        }
    }
    fft(data, table, p.m, lane, false);
    float scale = rsqrtf(float(p.m));
    for (int i = lane; i < p.m / 2; i += 256) {
        int offset = (frame * (p.m / 2) + i) * 4 + 2 * channel;
        *reinterpret_cast<float2*>(spectrum + offset) =
            make_float2(data[i].x * scale, data[i].y * scale);
    }
}

struct Moments { float mean, m2, count; };

__device__ inline Moments merge(Moments a, Moments b) {
    if (b.count == 0) return a;
    float count = a.count + b.count;
    float delta = b.mean - a.mean;
    float w = b.count / count;
    return {a.mean + delta * w, a.m2 + b.m2 + delta * delta * a.count * w, count};
}

__device__ inline Moments reduce_moments(Moments value, Moments* scratch, int lane) {
    scratch[lane] = value;
    __syncthreads();
    if (lane < 32) {
        // Preserve the workgroup reduction tree, then exchange the final
        // five levels in registers within the first warp or SIMD group.
        const Moments a = merge(merge(scratch[lane], scratch[lane + 128]),
                                merge(scratch[lane + 64], scratch[lane + 192]));
        const Moments b = merge(merge(scratch[lane + 32], scratch[lane + 160]),
                                merge(scratch[lane + 96], scratch[lane + 224]));
        value = merge(a, b);
        for (int stride = 16; stride; stride /= 2) {
            const Moments other{__shfl_down_sync(0xffffffff, value.mean, stride),
                                __shfl_down_sync(0xffffffff, value.m2, stride),
                                __shfl_down_sync(0xffffffff, value.count, stride)};
            if (lane < stride) value = merge(value, other);
        }
    }
    __syncthreads();
    if (lane == 0) scratch[0] = value;
    __syncthreads();
    return scratch[0];
}

extern "C" __global__ void ht_stats(
    const float* input,
    Moments* partial,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    __shared__ Moments scratch[256];
    int block = group + p.base;
    int end = min((block + 1) * 4096, p.m);
    Moments value{0, 0, 0};
    for (int i = block * 4096 + lane; i < end; i += 256)
        value = merge(value, {input[i], 0, 1});
    value = reduce_moments(value, scratch, lane);
    if (lane == 0) partial[block] = value;
}

extern "C" __global__ void ht_stats_end(
    const Moments* partial,
    float* result,
    Params p) {
    int lane = threadIdx.x;
    __shared__ Moments scratch[256];
    Moments value{0, 0, 0};
    for (int i = lane; i < p.n; i += 256) value = merge(value, partial[i]);
    value = reduce_moments(value, scratch, lane);
    if (lane == 0) {
        result[0] = value.mean;
        result[1] = sqrtf(max(0.0f, value.m2 / max(1.0f, value.count - 1.0f)));
    }
}

extern "C" __global__ void ht_standardize(
    const float* x,
    const float* stats,
    HTValue* y,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    if (i >= p.m) return;
    int source = p.mode ? (i % p.c) * p.t + i / p.c : i;
    y[i] = HTValue((x[source] - stats[0]) / (stats[1] + 1e-5f));
}

extern "C" __global__ void ht_unfold(
    const HTValue* input,
    HTValue* output,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    int patch = p.c * p.kf * p.kt;
    if (p.mode) {
        if (i >= p.of * p.ot * (p.c / 4)) return;
        const int row = i / (p.c / 4), c = i % (p.c / 4) * 4;
        const int f = row % p.of, t = row / p.of - p.pt;
        float4 taps[3];
        for (int k = 0; k < 3; ++k) {
            const int at = t + k * p.dilation;
            taps[k] = at >= 0 && at < p.t ? half4_load(input + (at * p.f + f) * p.c + c)
                                         : make_float4(0, 0, 0, 0);
        }
        HTValue* dst = output + row * patch + c * 3;
        half4_store(dst, make_float4(taps[0].x, taps[1].x, taps[2].x, taps[0].y));
        half4_store(dst + 4, make_float4(taps[1].y, taps[2].y, taps[0].z, taps[1].z));
        half4_store(dst + 8, make_float4(taps[2].z, taps[0].w, taps[1].w, taps[2].w));
        return;
    }
    if (i >= p.of * p.ot * patch) return;
    int col = i % patch;
    int c = col / (p.kf * p.kt), kf = (col / p.kt) % p.kf, kt = col % p.kt;
    int pos = i / patch;
    int f = (pos % p.of) * p.sf + kf - p.pf;
    int t = (pos / p.of) * p.st + kt * p.dilation - p.pt;
    output[i] = f >= 0 && f < p.f && t >= 0 && t < p.t
        ? input[(t * p.f + f) * p.c + c] : HTValue(0);
}

template<int C>
__device__ void dconv_input(const half* x, const half* w, const float* b, half* y, Params p) {
    constexpr int hidden = C / 8, width = 3 * C, rows_per_block = 32;
    const int first = (int(blockIdx.x) + p.base) * rows_per_block;
    const int rows = p.f * p.t, tid = int(threadIdx.x);
#if TF_HAS_MMA_SM80
    namespace wmma = tfwmma;
    __shared__ __align__(32) half patch[rows_per_block][width];
    __shared__ __align__(32) half weights[16][width];
    __shared__ __align__(32) float result[rows_per_block][16];
    for (int i = tid; i < rows_per_block * C / 4; i += 64) {
        const int row = i / (C / 4), col = i % (C / 4) * 4;
        const int token = first + row;
        float4 taps[3];
        #pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const int source = token + (tap - 1) * p.dilation * p.f;
            taps[tap] = token < rows && source >= 0 && source < rows
                ? half4_load(x + source * C + col) : make_float4(0, 0, 0, 0);
        }
        auto* dst = &patch[row][3 * col];
        half4_store(dst, make_float4(taps[0].x, taps[1].x, taps[2].x, taps[0].y));
        half4_store(dst + 4, make_float4(taps[1].y, taps[2].y, taps[0].z, taps[1].z));
        half4_store(dst + 8, make_float4(taps[2].z, taps[0].w, taps[1].w, taps[2].w));
    }
    for (int i = tid; i < 16 * width / 4; i += 64) {
        auto* dst = reinterpret_cast<uint2*>(&weights[0][0]);
        dst[i] = i < hidden * width / 4
            ? reinterpret_cast<const uint2*>(w)[i] : make_uint2(0, 0);
    }
    __syncthreads();
    const int local_row = tid / 32 * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> lhs;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> rhs;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int k = 0; k < width; k += 16) {
        wmma::load_matrix_sync(lhs, &patch[local_row][k], width);
        wmma::load_matrix_sync(rhs, &weights[0][k], width);
        wmma::mma_sync(acc, lhs, rhs, acc);
    }
    wmma::store_matrix_sync(&result[local_row][0], acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = tid % 32; i < 16 * hidden; i += 32) {
        const int row = local_row + i / hidden, col = i % hidden;
        if (first + row < rows)
            y[(first + row) * hidden + col] = half(result[row][col] + b[col]);
    }
#else
    for (int i = tid; i < rows_per_block * hidden; i += 64) {
        const int token = first + i / hidden, col = i % hidden;
        if (token >= rows) continue;
        float value = 0.0f;
        for (int tap = 0; tap < 3; ++tap) {
            const int source = token + (tap - 1) * p.dilation * p.f;
            if (source < 0 || source >= rows) continue;
            for (int c = 0; c < C; ++c)
                value = fmaf(float(x[source * C + c]), float(w[col * width + c * 3 + tap]), value);
        }
        y[token * hidden + col] = half(value + b[col]);
    }
#endif
}

#define HT_DCONV(C) \
extern "C" __global__ void ht_dconv_##C( \
    const half* x, const half* w, const float* b, half* y, Params p) { \
    dconv_input<C>(x, w, b, y, p); \
}
HT_DCONV(48)
HT_DCONV(96)
#undef HT_DCONV

constexpr int norm_chunk = 2048;

struct NormSpan { int first, stride, rows, width, channel; };

__device__ inline NormSpan norm_span(Params p, int block) {
    const int width = p.c / p.n, channel = block % p.n * width;
    if (p.k == 1) return {block / p.n * p.c, p.f * p.c, p.t, width, channel};
    if (p.k == 2) return {block * p.c, p.c, 1, width, channel};
    return {0, p.c, p.f * p.t, width, channel};
}

__device__ inline Moments norm_moments(const HTValue* x, NormSpan span, int fp32,
                                      int lane, int begin, int end) {
    Moments value{0, 0, 0};
    for (int i = begin + lane; i < end; i += 256) {
        const int at = span.first + i / span.width * span.stride + span.channel + i % span.width;
        value = merge(value, {sample(x, at, fp32), 0, 1});
    }
    return value;
}

extern "C" __global__ void ht_norm_partials(
    const HTValue* x,
    Moments* partials,
    Params p) {
    const int group = blockIdx.x, lane = threadIdx.x;
    __shared__ Moments scratch[256];
    const int group_id = group + p.base;
    const auto span = norm_span(p, group_id / p.m);
    const int begin = group_id % p.m * norm_chunk;
    auto value = norm_moments(x, span, p.fp32, lane, begin,
                              min(begin + norm_chunk, span.rows * span.width));
    value = reduce_moments(value, scratch, lane);
    if (lane == 0) partials[group_id] = value;
}

extern "C" __global__ void ht_norm(
    const HTValue* x,
    const float* w,
    const float* b,
    HTValue* y,
    HTValue* residual,
    const float* scale,
    const Moments* partials,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    __shared__ Moments scratch[256];
    const int group_id = group + p.base;
    const int block = p.m ? group_id / p.of : group_id;
    const auto span = norm_span(p, block);
    const int c0 = span.channel, base = span.first, step = span.stride;
    Moments value{0, 0, 0};
    if (p.m) {
        for (int i = lane; i < p.m; i += 256)
            value = merge(value, partials[block * p.m + i]);
    } else {
        value = norm_moments(x, span, p.fp32, lane, 0, span.rows * span.width);
    }
    value = reduce_moments(value, scratch, lane);
    float inv = rsqrtf(max(0.0f, value.m2 / value.count) + 1e-5f);
    const bool gated = p.mode == 2 || p.mode == 3;
    const bool save_residual = p.mode == 4;
    const int out_width = gated ? span.width / 2 : span.width;
    const int begin = p.m ? group_id % p.of * norm_chunk : 0;
    const int end = p.m ? min(begin + norm_chunk, span.rows * out_width) : span.rows * out_width;
    if (out_width % 4 == 0 && (!gated || step % 8 == 0)) {
        for (int i = begin + lane * 4; i < end; i += 256 * 4) {
            const int c = c0 + i % out_width;
            const int offset = base + (i / out_width) * step;
            const int at = offset + c;
            float4 a = p.fp32 ? *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(x) + at) : half4_load(x + at);
            if (save_residual)
                reinterpret_cast<float4*>(residual)[at / 4] = a;
            const float4 aw = *reinterpret_cast<const float4*>(w + c);
            const float4 ab = *reinterpret_cast<const float4*>(b + c);
            a = make_float4((a.x - value.mean) * inv * aw.x + ab.x,
                     (a.y - value.mean) * inv * aw.y + ab.y,
                     (a.z - value.mean) * inv * aw.z + ab.z,
                     (a.w - value.mean) * inv * aw.w + ab.w);
            if (p.mode == 1) a = make_float4(gelu(a.x), gelu(a.y), gelu(a.z), gelu(a.w));
            if (gated) {
                const int gate = c + out_width;
                const int gate_at = offset + gate;
                float4 g = p.fp32 ? *reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(x) + gate_at) : half4_load(x + gate_at);
                const float4 gw = *reinterpret_cast<const float4*>(w + gate);
                const float4 gb = *reinterpret_cast<const float4*>(b + gate);
                g = make_float4((g.x - value.mean) * inv * gw.x + gb.x,
                         (g.y - value.mean) * inv * gw.y + gb.y,
                         (g.z - value.mean) * inv * gw.z + gb.z,
                         (g.w - value.mean) * inv * gw.w + gb.w);
                a = make_float4(glu(a.x, g.x), glu(a.y, g.y), glu(a.z, g.z), glu(a.w, g.w));
                const int dst = offset / 2 + c;
                if (p.mode == 3) {
                    const float4 skip = half4_load(residual + dst);
                    const float4 s = *reinterpret_cast<const float4*>(scale + c);
                    a = make_float4(skip.x + s.x * a.x, skip.y + s.y * a.y,
                             skip.z + s.z * a.z, skip.w + s.w * a.w);
                }
                half4_store(y + dst, a);
            } else {
                half4_store(y + at, a);
            }
        }
        return;
    }
    for (int i = begin + lane; i < end; i += 256) {
        int c = c0 + i % out_width;
        int offset = base + (i / out_width) * step;
        const float input = sample(x, offset + c, p.fp32);
        if (save_residual) reinterpret_cast<float*>(residual)[offset + c] = input;
        float z = (input - value.mean) * inv * w[c] + b[c];
        if (p.mode == 1) z = gelu(z);
        if (gated) {
            int gate = c + out_width;
            float v = (sample(x, offset + gate, p.fp32) - value.mean) * inv * w[gate] + b[gate];
            z = glu(z, v);
            if (p.mode == 3) z = float(residual[offset / 2 + c]) + scale[c] * z;
            y[offset / 2 + c] = HTValue(z);
        } else {
            y[offset + c] = HTValue(z);
        }
    }
}

extern "C" __global__ void ht_point(
    const HTValue* x,
    const void* extra,
    void* y,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    if (i >= p.f * p.t * p.c) return;
    int c = i % p.c, row = i / p.c;
    float z = float(x[i]);
    if (p.mode == 1) z += float(((const HTValue*)extra)[i]);
    if (p.mode == 2) z = gelu(z);
    if (p.mode == 3) z = glu(float(x[2 * row * p.c + c]), float(x[(2 * row + 1) * p.c + c]));
    if (p.mode == 4) z += ((const float*)extra)[(row % p.f) * p.c + c];
    if (p.mode == 5) {
        int axis = c < p.c / 2 ? row / p.f : row % p.f;
        float exponent = float((c % (p.c / 2)) / 2) / float(p.c / 4);
        float phase = float(axis) * expf(-9.210340371976184f * exponent);
        z += c % 2 ? cosf(phase) : sinf(phase);
    }
    if (p.mode == 6) {
        float exponent = float(c % (p.c / 2)) / float(p.c / 2 - 1);
        float phase = float(row) * expf(-9.210340371976184f * exponent);
        z += c < p.c / 2 ? cosf(phase) : sinf(phase);
    }
    ((HTValue*)y)[i] = HTValue(z);
}

extern "C" __global__ void ht_transpose(
    const HTValue* x,
    const float* bias,
    HTValue* y,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    if (i >= p.of * p.ot * p.c) return;
    int c = i % p.c, f = (i / p.c) % p.of, t = i / (p.c * p.of);
    int target = (p.mode ? f : t) + p.pf;
    int limit = p.mode ? p.f : p.t;
    float total = bias[c];
    for (int tap = target % p.n; tap < p.k; tap += p.n) {
        int at = (target - tap) / p.n;
        if (at >= 0 && at < limit) {
            int row = p.mode ? t * p.f + at : at * p.f + f;
            total += float(x[(row * p.k + tap) * p.c + c]);
        }
    }
    y[i] = HTValue(p.fp32 ? gelu(total) : total);
}

extern "C" __global__ void ht_crop(
    const HTValue* x,
    HTValue* y,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    if (i >= p.of * p.ot * p.c) return;
    int c = i % p.c, f = (i / p.c) % p.of + p.pf, t = i / (p.c * p.of) + p.pt;
    float z = float(x[(t * p.f + f) * p.c + c]);
    y[i] = HTValue(p.mode ? gelu(z) : z);
}

#if __CUDA_ARCH__ >= 800 && !HT_FLOAT_ACTIVATIONS

#if TF_HAS_MMA_SM80
namespace wmma = tfwmma;

template<int D>
struct __align__(32) WmmaTile {
    half q[16 * D], k[32 * D], v[32 * D], probability[16 * 32];
    float score[16 * 32], values[16 * 16];
};

// One warp reuses each 16-query tile across all keys. Accumulator fragments
// spill only to warp-private shared memory for the row-wise softmax.
template<int D>
__device__ void attention_wmma(const half* q, const half* kv, half* out, Params p) {
    __shared__ WmmaTile<D> tile;
    const int block = int(blockIdx.x) + p.base;
    const int lane = threadIdx.x, row = lane / 2, side = lane % 2;
    const int head = block % p.k, dim = p.c / p.k, query_start = block / p.k * 16;
    const int qstride = p.mode ? p.c : 3 * p.c, stride = p.mode ? 2 * p.c : 3 * p.c;
    const int kbase = head * dim + (p.mode ? 0 : p.c);
    const bool vector = dim % 8 == 0;
    const uint4 zero = make_uint4(0, 0, 0, 0);
    if (vector) {
        for (int i = lane * 8; i < 16 * D; i += 32 * 8) {
            const int t = query_start + i / D, c = i % D;
            const int at = t * qstride + head * dim + c;
            *reinterpret_cast<uint4*>(tile.q + i) =
                t < p.m && c < dim ? *reinterpret_cast<const uint4*>(q + at) : zero;
        }
    } else {
        for (int i = lane; i < 16 * D; i += 32) {
            const int t = query_start + i / D, c = i % D;
            tile.q[i] = t < p.m && c < dim ? q[t * qstride + head * dim + c] : half(0);
        }
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> queries[D / 16];
    #pragma unroll
    for (int c = 0; c < D / 16; ++c) wmma::load_matrix_sync(queries[c], tile.q + 16 * c, D);

    float result[D / 2] = {};
    float peak = -3.402823466e38f, den = 0;
    const float scale = rsqrtf(float(dim)) * 1.4426950408889634f;
    for (int begin = 0; begin < p.n; begin += 32) {
        if (vector) {
            for (int i = lane * 8; i < 32 * D; i += 32 * 8) {
                const int t = begin + i / D, c = i % D, at = t * stride + kbase + c;
                const bool valid = t < p.n && c < dim;
                *reinterpret_cast<uint4*>(tile.k + i) = valid ? *reinterpret_cast<const uint4*>(kv + at) : zero;
                *reinterpret_cast<uint4*>(tile.v + i) = valid ? *reinterpret_cast<const uint4*>(kv + at + p.c) : zero;
            }
        } else {
            for (int i = lane; i < 32 * D; i += 32) {
                const int t = begin + i / D, c = i % D, at = t * stride + kbase + c;
                const bool valid = t < p.n && c < dim;
                tile.k[i] = valid ? kv[at] : half(0);
                tile.v[i] = valid ? kv[at + p.c] : half(0);
            }
        }
        __syncwarp();
        for (int key = 0; key < 32; key += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> score;
            wmma::fill_fragment(score, 0.0f);
            #pragma unroll
            for (int c = 0; c < D / 16; ++c) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> keys;
                wmma::load_matrix_sync(keys, tile.k + key * D + 16 * c, D);
                wmma::mma_sync(score, queries[c], keys, score);
            }
            wmma::store_matrix_sync(tile.score + key, score, 32, wmma::mem_row_major);
        }
        __syncwarp();
        float score[16];
        float next = peak;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int key = side * 16 + i;
            score[i] = begin + key < p.n ? tile.score[row * 32 + key] * scale : -3.402823466e38f;
            next = fmaxf(next, score[i]);
        }
        next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1));
        const float carry = tf_ex2_ftz(peak - next);
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float probability = tf_ex2_ftz(score[i] - next);
            sum += probability;
            tile.probability[row * 32 + side * 16 + i] = half(probability);
        }
        den = den * carry + (sum + __shfl_xor_sync(0xffffffff, sum, 1));
        peak = next;
        __syncwarp();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> prob[2];
        wmma::load_matrix_sync(prob[0], tile.probability, 32);
        wmma::load_matrix_sync(prob[1], tile.probability + 16, 32);
        #pragma unroll
        for (int c = 0; c < D / 16; ++c) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < 2; ++k) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> value;
                wmma::load_matrix_sync(value, tile.v + 16 * (k * D + c), D);
                wmma::mma_sync(acc, prob[k], value, acc);
            }
            wmma::store_matrix_sync(tile.values, acc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < 8; i += 4) {
                const float4 v = *reinterpret_cast<const float4*>(tile.values + row * 16 + side * 8 + i);
                float* r = result + 8 * c + i;
                r[0] = r[0] * carry + v.x;
                r[1] = r[1] * carry + v.y;
                r[2] = r[2] * carry + v.z;
                r[3] = r[3] * carry + v.w;
            }
            __syncwarp();
        }
    }
    const int token = query_start + row;
    if (token < p.m) {
        for (int c = 0; c < D / 16; ++c) {
            for (int i = 0; i < 8; ++i) {
                const int column = c * 16 + side * 8 + i;
                if (column < dim) out[token * p.c + head * dim + column] = half(result[8 * c + i] / den);
            }
        }
    }
}
#endif

__device__ inline void attention_mma(float (&out)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    tf_mma_m16n8k16_f16_f32(out[0], out[1], out[2], out[3],
                           a[0], a[1], a[2], a[3], b0, b1, out[0], out[1], out[2], out[3]);
}

// A warp computes a 16-query by 32-key FlashAttention tile. Q, probabilities
// and output fragments stay in registers while the K/V tile is staged in shared memory.
template<int D>
__device__ void attention(
    const half* q, const half* kv, half* out, Params p, half* key_tile, half* value_tile)
{
    constexpr int pitch = D + 8;
    int group = int(blockIdx.x) + p.base;
    int lane = threadIdx.x, qr = lane / 4, kc = (lane % 4) * 2;
    int head = group % p.k, dim = p.c / p.k, query_start = (group / p.k) * 16;
    int qstride = p.mode ? p.c : 3 * p.c, kvstride = p.mode ? 2 * p.c : 3 * p.c;
    int kvbase = head * dim + (p.mode ? 0 : p.c);
    for (int i = lane; i < 16 * D; i += 32) {
        int row = query_start + i / D, col = i % D;
        key_tile[(i / D) * pitch + col] =
            row < p.m && col < dim ? q[row * qstride + head * dim + col] : half(0);
    }
    __syncwarp();
    uint32_t query[D / 16][4];
    #pragma unroll
    for (int col = 0; col < D / 16; ++col) {
        auto& f = query[col];
        tf_ldmatrix_x4(f[0], f[1], f[2], f[3],
                       key_tile + (lane & 15) * pitch + 16 * col + (lane / 16) * 8);
    }
    __syncwarp();

    float result[D / 8][4] = {};
    float peak[2] = {-3.402823466e38f, -3.402823466e38f}, den[2] = {};
    float scale = rsqrtf(float(dim)) * 1.4426950408889634f;
    for (int begin = 0; begin < p.n; begin += 32) {
        for (int i = lane; i < 32 * D; i += 32) {
            int row = begin + i / D, col = i % D, index = (i / D) * pitch + col;
            bool valid = row < p.n && col < dim;
            int at = row * kvstride + kvbase + col;
            key_tile[index] = valid ? kv[at] : half(0);
            value_tile[index] = valid ? kv[at + p.c] : half(0);
        }
        __syncwarp();
        float score[4][4] = {};
        #pragma unroll
        for (int col = 0; col < D / 16; ++col) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a, b;
                tf_ldmatrix_x2(a, b, key_tile + (8 * k + (lane & 7)) * pitch +
                               16 * col + ((lane / 8) & 1) * 8);
                attention_mma(score[k], query[col], a, b);
            }
        }

        uint32_t probs[2][4];
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            float next = peak[row];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 2; ++i) {
                    float& s = score[k][row * 2 + i];
                    s = begin + k * 8 + kc + i < p.n ? s * scale : -3.402823466e38f;
                    next = fmaxf(next, s);
                }
            }
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1));
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2));
            float old = tf_ex2_ftz(peak[row] - next);
            peak[row] = next;
            float sum = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a = tf_ex2_ftz(score[k][row * 2] - next);
                float b = tf_ex2_ftz(score[k][row * 2 + 1] - next);
                probs[k / 2][(k % 2) * 2 + row] = tf_pack_f32x2_to_f16x2(a, b);
                sum += a + b;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            den[row] = den[row] * old + sum;
            #pragma unroll
            for (int c = 0; c < D / 8; ++c) {
                result[c][row * 2] *= old;
                result[c][row * 2 + 1] *= old;
            }
        }

        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            #pragma unroll
            for (int c = 0; c < D / 8; ++c) {
                uint32_t a, b;
                tf_ldmatrix_x2_trans(a, b, value_tile + (k * 16 + (lane & 15)) * pitch + 8 * c);
                attention_mma(result[c], probs[k], a, b);
            }
        }
        __syncwarp();
    }

    for (int row = 0; row < 2; ++row) {
        int token = query_start + qr + 8 * row;
        if (token >= p.m) continue;
        for (int c = 0; c < D / 8; ++c) {
            int col = c * 8 + kc;
            int at = token * p.c + head * dim + col;
            if (col < dim) out[at] = half(result[c][2 * row] / den[row]);
            if (col + 1 < dim) out[at + 1] = half(result[c][2 * row + 1] / den[row]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void ht_attention(
    const half* q, const half* kv, half* out, Params p) {
#if TF_HAS_MMA_SM80 && defined(HT_WMMA_WIDTH)
    attention_wmma<HT_WMMA_WIDTH>(q, kv, out, p);
#else
    __shared__ __align__(16) half key_tile[32 * (128 + 8)], value_tile[32 * (128 + 8)];
    int width = p.c / p.k;
    if (width <= 16) attention<16>(q, kv, out, p, key_tile, value_tile);
    else if (width <= 32) attention<32>(q, kv, out, p, key_tile, value_tile);
    else if (width <= 64) attention<64>(q, kv, out, p, key_tile, value_tile);
    else attention<128>(q, kv, out, p, key_tile, value_tile);
#endif
}

#else

// Tiled SDPA. Each SIMD group owns a query and keeps its output in registers.
// Merge each key tile's maximum and denominator into the online softmax.
extern "C" __global__ void ht_attention(
    const HTValue* q,
    const HTValue* kv,
    HTValue* out,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    constexpr int tile = 16;
    __shared__ HTValue keys[tile * 128], values[tile * 128];
    int block = group + p.base, head = block % p.k, d = p.c / p.k;
    int query = (block / p.k) * 4 + lane / 32, column = lane % 32;
    int qstride = p.mode ? p.c : 3 * p.c, stride = p.mode ? 2 * p.c : 3 * p.c;
    int kbase = head * d + (p.mode ? 0 : p.c);
    float query_value[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    for (int j = 0; j < 4; ++j) {
        int c = j * 32 + column;
        if (query < p.m && c < d) query_value[j] = float(q[query * qstride + head * d + c]);
    }
    float peak = -3.402823466e38f, den = 0, scale = rsqrtf(float(d));
    for (int begin = 0; begin < p.n; begin += tile) {
        int size = min(tile, p.n - begin);
        for (int i = lane; i < size * d; i += 128) {
            int at = (begin + i / d) * stride + kbase + i % d;
            keys[i] = kv[at];
            values[i] = kv[at + p.c];
        }
        __syncthreads();
        float scores[tile], next = peak;
        for (int k = 0; k < size; ++k) {
            float dot = 0;
            for (int j = 0; j < 4; ++j) {
                int c = j * 32 + column;
                if (c < d) dot += query_value[j] * float(keys[k * d + c]);
            }
            scores[k] = warp_sum(dot) * scale;
            next = max(next, scores[k]);
        }
        float old = expf(peak - next);
        den *= old;
        for (int j = 0; j < 4; ++j) acc[j] *= old;
        for (int k = 0; k < size; ++k) {
            float prob = expf(scores[k] - next);
            den += prob;
            for (int j = 0; j < 4; ++j) {
                int c = j * 32 + column;
                if (c < d) acc[j] += prob * float(values[k * d + c]);
            }
        }
        peak = next;
        __syncthreads();
    }
    for (int j = 0; j < 4; ++j) {
        int c = j * 32 + column;
        if (query < p.m && c < d) out[query * p.c + head * d + c] = HTValue(acc[j] / den);
    }
}

#endif

extern "C" __global__ void ht_istft(
    const HTValue* spectrum,
    const float* stats,
    const float* table,
    float* frames,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    __shared__ float2 data[4096];
    int frame = (group + p.base) % p.t, channel = (group + p.base) / p.t;
    int shift = 32 - (31 - __clz(p.m)), bins = p.m / 2;
    for (int i = lane; i < p.m; i += 256) {
        int b = i > bins ? p.m - i : i;
        float2 z = make_float2(0, 0);
        if (b != bins) {
            int at = ((frame * bins + b) * p.c + channel) * 2;
#if HT_FLOAT_ACTIVATIONS
            const float2 v = *reinterpret_cast<const float2*>(spectrum + at);
#else
            const float2 v = __half22float2(*reinterpret_cast<const half2*>(spectrum + at));
#endif
            z.x = v.x * stats[1] + stats[0];
            if (b) z.y = (v.y * stats[1] + stats[0]) * (i > bins ? -1 : 1);
        }
        // At N=4096, some cuFFT plans unpack a complex DC value a+ib
        // as a-b on even samples and a+b on odd samples. Our symmetric
        // complex FFT produces this same alternating term at Nyquist.
        else if (p.mode && p.m == 4096) {
            int dc = (frame * bins * p.c + channel) * 2;
            z.x = -(float(spectrum[dc + 1]) * stats[1] + stats[0]);
        }
        data[__brev(unsigned(i)) >> shift] = z;
    }
    fft(data, table, p.m, lane, true);
    float scale = rsqrtf(float(p.m));
    float* dst = frames + (channel * p.t + frame) * p.m;
    for (int i = lane * 4; i < p.m; i += 256 * 4) {
        *reinterpret_cast<float4*>(dst + i) =
            make_float4(scale * data[i].x * table[3 * i + 2],
                 scale * data[i + 1].x * table[3 * i + 5],
                 scale * data[i + 2].x * table[3 * i + 8],
                 scale * data[i + 3].x * table[3 * i + 11]);
    }
}

extern "C" __global__ void ht_overlap(
    const float* frames,
    const HTValue* waveform,
    const float* stats,
    const float* table,
    float* output,
    Params p) {
    int group = blockIdx.x, lane = threadIdx.x;
    int i = (group + p.base) * 128 + lane;
    if (i >= p.k * p.c) return;
    int s = i % p.k, c = i / p.k;
    int pos = s + 3 * (p.n / 2), top = pos / p.n;
    float value = 0, envelope = 0;
    for (int j = top, tap = pos % p.n; tap < p.m; --j, tap += p.n) {
        if (j >= 0 && j < p.t) value += frames[(c * p.t + j) * p.m + tap];
        float w = table[3 * tap + 2];
        envelope += w * w;
    }
    output[i] = value / envelope + float(waveform[s * p.c + c]) * stats[1] + stats[0];
}

extern "C" __global__ void ht_gemm(
    const float* sums, const float* bias, void* output, Params p) {
    int i = (int(blockIdx.x) + p.base) * 128 + int(threadIdx.x);
    if (i >= p.m * p.n) return;
    if (p.mode == 3) {
        const int c = i % p.n;
        const int src = 2 * (i - c) + c;
        // Match the separate GEMM and GLU path's HTValue rounding.
        const float a = float(HTValue(sums[src] + bias[c]));
        const float b = float(HTValue(sums[src + p.n] + bias[c + p.n]));
        static_cast<HTValue*>(output)[i] = HTValue(glu(a, b));
        return;
    }
    float y = sums[i] + bias[i % p.n];
    if (p.mode == 2) ((float*)output)[i] = y;
    else ((HTValue*)output)[i] = HTValue(p.mode == 1 ? gelu(y) : y);
}

#if HT_FLOAT_ACTIVATIONS
// A 1x1 convolution from K to 2 * C channels in front of a GLU. A thread computes channels c and
// c + C of a row and keeps their weights in registers, so the product is never written to memory:
// the statistics and the output each compute it again. A workgroup covers p.of rows of one of the
// p.f bands, and 48 channels take two sets of threads to fill whole warps.
template<int K, int C>
struct GluProjection {
    static constexpr int sets = C % 32 ? 2 : 1, lanes = sets * C;
    const float* x;
    float2 weight[K], bias;

    __device__ GluProjection(const float* x, const half* w, const float* b, int c) : x(x) {
        #pragma unroll
        for (int k = 0; k < K; ++k) weight[k] = make_float2(float(w[c * K + k]), float(w[(c + C) * K + k]));
        bias = make_float2(b[c], b[c + C]);
    }
    __device__ float2 operator()(int row) const {
        const float2* from = reinterpret_cast<const float2*>(x + row * K);
        float2 sum = bias;
        #pragma unroll
        for (int k = 0; k < K; k += 2) {
            const float2 v = from[k / 2];
            sum.x = fmaf(v.y, weight[k + 1].x, fmaf(v.x, weight[k].x, sum.x));
            sum.y = fmaf(v.y, weight[k + 1].y, fmaf(v.x, weight[k].y, sum.y));
        }
        return sum;
    }
};

// Reduces a value per thread and returns the result to the first thread.
__device__ inline Moments reduce_group(Moments value, Moments* scratch) {
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int stride = 16; stride; stride /= 2) {
        const Moments other{__shfl_down_sync(0xffffffff, value.mean, stride),
                            __shfl_down_sync(0xffffffff, value.m2, stride),
                            __shfl_down_sync(0xffffffff, value.count, stride)};
        if (lane < stride) value = merge(value, other);
    }
    if (lane == 0) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x == 0)
        for (int warp = 1; warp < int(blockDim.x) / 32; ++warp) value = merge(value, scratch[warp]);
    return value;
}

// Moments of the products of one thread, taken around the first one to keep the sums small.
__device__ inline Moments shifted_moments(float shift, float sum, float square, float count) {
    if (count == 0) return {0, 0, 0};
    return {shift + sum / count, max(0.0f, square - sum * sum / count), count};
}

template<int K, int C>
__device__ void glu_statistics(const float* x, const half* w, const float* b, Moments* partials, Params p) {
    using Projection = GluProjection<K, C>;
    __shared__ Moments scratch[Projection::lanes / 32];
    const int group = int(blockIdx.x) + p.base, band = group / p.m, begin = group % p.m * p.of;
    const Projection project(x, w, b, threadIdx.x % C);
    float2 shift{}, sum{}, square{};
    float count = 0;
    for (int t = begin + threadIdx.x / C; t < min(begin + p.of, p.t); t += Projection::sets) {
        const float2 value = project(t * p.f + band);
        if (count == 0) shift = value;
        const float2 d = make_float2(value.x - shift.x, value.y - shift.y);
        sum = make_float2(sum.x + d.x, sum.y + d.y);
        square = make_float2(fmaf(d.x, d.x, square.x), fmaf(d.y, d.y, square.y));
        ++count;
    }
    const Moments all = reduce_group(merge(shifted_moments(shift.x, sum.x, square.x, count),
                                           shifted_moments(shift.y, sum.y, square.y, count)), scratch);
    if (threadIdx.x == 0) partials[group] = all;
}

// Adds scale * GLU(group norm(projection)) to the residual in place.
template<int K, int C>
__device__ void glu_residual(const float* x, const half* w, const float* b, const float* affine,
                             const float* offset, const float* scale, float* residual,
                             const Moments* partials, Params p) {
    using Projection = GluProjection<K, C>;
    __shared__ Moments scratch[Projection::lanes / 32];
    const int group = int(blockIdx.x) + p.base, band = group / p.m, begin = group % p.m * p.of;
    const int c = threadIdx.x % C;
    Moments all{0, 0, 0};
    for (int i = threadIdx.x; i < p.m; i += Projection::lanes) all = merge(all, partials[band * p.m + i]);
    all = reduce_group(all, scratch);
    if (threadIdx.x == 0) scratch[0] = all;
    __syncthreads();
    all = scratch[0];
    const float inverse = rsqrtf(all.m2 / all.count + 1e-5f);
    const float2 slope = make_float2(inverse * affine[c], inverse * affine[c + C]);
    const float2 shift = make_float2(offset[c], offset[c + C]);
    const float gain = scale[c];
    const Projection project(x, w, b, c);
    for (int t = begin + threadIdx.x / C; t < min(begin + p.of, p.t); t += Projection::sets) {
        const int row = t * p.f + band;
        const float2 value = project(row);
        residual[row * C + c] += gain * glu((value.x - all.mean) * slope.x + shift.x,
                                            (value.y - all.mean) * slope.y + shift.y);
    }
}

#define HT_GLU(K, C) \
extern "C" __global__ void __launch_bounds__(GluProjection<K, C>::lanes) ht_glu_statistics_##C( \
    const float* x, const half* w, const float* b, Moments* partials, Params p) { \
    glu_statistics<K, C>(x, w, b, partials, p); \
} \
extern "C" __global__ void __launch_bounds__(GluProjection<K, C>::lanes) ht_glu_residual_##C( \
    const float* x, const half* w, const float* b, const float* affine, const float* offset, \
    const float* scale, float* residual, const Moments* partials, Params p) { \
    glu_residual<K, C>(x, w, b, affine, offset, scale, residual, partials, p); \
}
HT_GLU(6, 48)
HT_GLU(12, 96)
HT_GLU(24, 192)
HT_GLU(48, 384)
#undef HT_GLU

extern "C" __global__ void __launch_bounds__(GluProjection<48, 48>::lanes) ht_glu_rewrite_48(
    const float* x, const half* w, const float* b, float* y, Params p) {
    using Projection = GluProjection<48, 48>;
    const int begin = (int(blockIdx.x) + p.base) * p.of, c = threadIdx.x % 48;
    const Projection project(x, w, b, c);
    for (int row = begin + threadIdx.x / 48; row < min(begin + p.of, p.t); row += Projection::sets) {
        const float2 value = project(row);
        y[row * 48 + c] = glu(value.x, value.y);
    }
}
#endif

// Keep the 1x1 projection in shared memory through group norm and GLU.
template<int C>
__device__ void dconv_output(const half* x, const half* w, const float* b,
                             const float* affine, const float* shift, const float* scale,
                             half* skip, Params p) {
    constexpr int hidden = C / 8, rows = 48, cols = 2 * C;
    const int f = int(blockIdx.x) + p.base, tid = int(threadIdx.x);
    __shared__ half projected[rows][cols];
    __shared__ Moments moments[256];
#if TF_HAS_MMA_SM80
    namespace wmma = tfwmma;
    __shared__ __align__(32) half features[rows][16], weights[cols][16];
    __shared__ __align__(32) float product[3][16][16];
    const int padded_rows = (p.t + 15) / 16 * 16;
    for (int i = tid; i < padded_rows * 16; i += 256) {
        const int row = i / 16, col = i % 16;
        features[row][col] = row < p.t && col < hidden ? x[(row * p.f + f) * hidden + col] : half(0);
    }
    for (int i = tid; i < cols * 16; i += 256) {
        const int row = i / 16, col = i % 16;
        weights[row][col] = col < hidden ? w[row * hidden + col] : half(0);
    }
    __syncthreads();
    const int warp = tid / 32, lane = tid % 32, row = warp * 16;
    if (row < padded_rows) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> lhs;
        wmma::load_matrix_sync(lhs, &features[row][0], 16);
        for (int col = 0; col < cols; col += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> rhs;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::load_matrix_sync(rhs, &weights[col][0], 16);
            wmma::fill_fragment(acc, 0.0f);
            wmma::mma_sync(acc, lhs, rhs, acc);
            wmma::store_matrix_sync(&product[warp][0][0], acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int i = lane; i < 256; i += 32)
                projected[row + i / 16][col + i % 16] =
                    half(product[warp][i / 16][i % 16] + b[col + i % 16]);
            __syncwarp();
        }
    }
#else
    for (int i = tid; i < p.t * cols; i += 256) {
        const int row = i / cols, col = i % cols;
        float value = 0.0f;
        for (int k = 0; k < hidden; ++k)
            value = fmaf(float(x[(row * p.f + f) * hidden + k]), float(w[col * hidden + k]), value);
        projected[row][col] = half(value + b[col]);
    }
#endif
    __syncthreads();
    Moments value{0, 0, 0};
    for (int i = tid; i < p.t * cols; i += 256)
        value = merge(value, {float(projected[i / cols][i % cols]), 0, 1});
    value = reduce_moments(value, moments, tid);
    const float inv = rsqrtf(fmaxf(0.0f, value.m2 / value.count) + 1e-5f);
    for (int i = tid; i < p.t * C; i += 256) {
        const int row = i / C, col = i % C;
        const float a = (float(projected[row][col]) - value.mean) * inv * affine[col] + shift[col];
        const float g = (float(projected[row][col + C]) - value.mean) * inv * affine[col + C] + shift[col + C];
        const int dest = (row * p.f + f) * C + col;
        skip[dest] = half(float(skip[dest]) + scale[col] * glu(a, g));
    }
}

#define HT_DCONV_OUT(C) \
extern "C" __global__ void ht_dconv_out_##C(const half* x, const half* w, const float* b, \
    const float* affine, const float* shift, const float* scale, half* skip, Params p) { \
    dconv_output<C>(x, w, b, affine, shift, scale, skip, p); \
}
HT_DCONV_OUT(48)
HT_DCONV_OUT(96)
#undef HT_DCONV_OUT
