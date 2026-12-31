// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include "tf_cuda_wmma.cuh"
#include <math_constants.h>

namespace wmma = tfwmma;

struct Params {
    int rows, width, inner, heads, stride, other, mode, base;
    float eps, theta, scale;
    int batches;
};
static_assert(sizeof(Params) == 48, "ACE-Step parameter layout");

#define ACE_KERNEL extern "C" __global__ void
#define ACE_ARGS unsigned char* a, unsigned char* b, unsigned char* c, unsigned char* d, Params p
#define READ(T, arg) reinterpret_cast<const T*>(arg)
#define WRITE(T, arg) reinterpret_cast<T*>(arg)
#define HALF(x) __float2half_rn(x)
#define DEVICE __device__ __forceinline__
#define SHARED __shared__
#define SYNC() __syncthreads()
#define WARP_SUM(x) ace_warp_sum(x)
#define ACE_EXP expf
#define ACE_POW powf
#define ACE_COS cosf
#define ACE_SIN sinf
#define ACE_MAX fmaxf
#define ACE_MIN min
#define rsqrt rsqrtf

DEVICE float ace_warp_sum(float x) {
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, delta);
    return x;
}

constexpr int lane_count = 32;

DEVICE float silu(float x) { return x / (1.0f + ACE_EXP(-x)); }


struct __align__(8) Half4 { half2 lo, hi; };

DEVICE float4 load_half4(const half* x, int i) {
    Half4 v = reinterpret_cast<const Half4*>(x)[i / 4];
    float2 lo = __half22float2(v.lo), hi = __half22float2(v.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

DEVICE void store_half4(half* x, int i, float4 v) {
    reinterpret_cast<Half4*>(x)[i / 4] = {
        __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)
    };
}

DEVICE float4 load_float4(const float* x, int i) {
    return reinterpret_cast<const float4*>(x)[i / 4];
}

DEVICE void store_float4(float* x, int i, float4 v) {
    reinterpret_cast<float4*>(x)[i / 4] = v;
}

DEVICE float4 gather_weights(const half* w, int i, int stride) {
    return make_float4(float(__ldg(w + i)), float(__ldg(w + i + stride)), float(__ldg(w + i + 2 * stride)), float(__ldg(w + i + 3 * stride)));
}

DEVICE float4 operator+(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
DEVICE float4 operator-(float4 a, float4 b) {
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}
DEVICE float4 operator*(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
DEVICE float4 operator*(float s, float4 a) {
    return make_float4(s * a.x, s * a.y, s * a.z, s * a.w);
}

DEVICE float4 silu4(float4 a) {
    return make_float4(silu(a.x), silu(a.y), silu(a.z), silu(a.w));
}

ACE_KERNEL ace_convert(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = p.base + int(block) * 128 + int(tid);
    if (i < p.rows * p.width) WRITE(half, b)[i] = HALF(READ(float, a)[i]);
}

ACE_KERNEL ace_time(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(tid);
    i += int(block) * 128;
    if (i >= p.width) return;
    int half_dim = p.width / 2;
    float phase = READ(float, a)[0] * p.scale *
                  ACE_POW(10000.0f, -float(i % half_dim) / float(half_dim));
    WRITE(half, b)[i] = HALF(i < half_dim ? ACE_COS(phase) : ACE_SIN(phase));
}

ACE_KERNEL ace_epilogue(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(block) * 128 + int(tid);
    if (p.mode == 2) {
        i *= 4;
        int total = p.rows * p.width;
        if (i >= total) return;
        if (p.width % 4 == 0) {
            int channel = i % p.width, src = i / p.width * 2 * p.width + channel;
            float4 gate = load_float4(READ(float, a), src) + load_float4(READ(float, b), channel);
            float4 up = load_float4(READ(float, a), src + p.width) +
                        load_float4(READ(float, b), channel + p.width);
            store_half4(WRITE(half, c), i, silu4(gate) * up);
        } else {
            for (int j = i; j - i < 4 && j < total; ++j) {
                int channel = j % p.width, src = j / p.width * 2 * p.width + channel;
                float gate = READ(float, a)[src] + READ(float, b)[channel];
                float up = READ(float, a)[src + p.width] + READ(float, b)[channel + p.width];
                WRITE(half, c)[j] = HALF(silu(gate) * up);
            }
        }
        return;
    }
    if (i >= p.rows * p.width) return;
    if (p.mode == 5) {
        WRITE(half, b)[i] = HALF(silu(float(READ(half, a)[i])));
        return;
    }
    int channel = i % p.width;
    float val = READ(float, a)[i] + READ(float, b)[channel];
    if (p.mode == 1) val = silu(val);
    if (p.mode == 3) WRITE(float, c)[i] += val;
    else if (p.mode == 4) WRITE(float, c)[i] = val;
    else WRITE(half, c)[i] = HALF(val);
}

ACE_KERNEL ace_group_norm(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x, lane = tid % 32;
    int channels = p.width / p.inner;
    int first = int(block) * channels;
    int count = p.rows * channels;
    float sum = 0.0f, square = 0.0f;
    for (int i = int(tid); i < count; i += 128) {
        int idx = i / channels * p.width + first + i % channels;
        float value = READ(float, a)[idx];
        sum += value;
        square += value * value;
    }
    SHARED float sums[4], squares[4];
    sum = WARP_SUM(sum);
    square = WARP_SUM(square);
    if (lane == 0) {
        sums[tid / lane_count] = sum;
        squares[tid / lane_count] = square;
    }
    SYNC();
    float mean = (sums[0] + sums[1] + sums[2] + sums[3]) / float(count);
    float mean_sq = (squares[0] + squares[1] + squares[2] + squares[3]) / float(count);
    float norm = rsqrt(ACE_MAX(0.0f, mean_sq - mean * mean) + p.eps);
    for (int i = int(tid); i < count; i += 128) {
        int ch = first + i % channels;
        int idx = i / channels * p.width + ch;
        float value = READ(float, a)[idx];
        WRITE(half, d)[idx] = HALF((value - mean) * norm * READ(float, b)[ch] + READ(float, c)[ch]);
    }
}

ACE_KERNEL ace_ada(ACE_ARGS) {
    const int block = blockIdx.x, lane = threadIdx.x % 32;
    int row = p.base + int(block), width = p.width;
    if (row >= p.rows * p.batches) return;
    int begin = row * width, part = p.inner * width;
    float square = 0.0f;
    for (int j = int(lane); j < width; j += lane_count) {
        float v = READ(float, a)[begin + j];
        square += v * v;
    }
    float inv = rsqrt(WARP_SUM(square) / float(width) + p.eps);
    for (int j = int(lane); j < width; j += lane_count) {
        float shift = READ(float, b)[part + j] + float(READ(half, c)[part + j]);
        int scale = part + width + j;
        float gain = READ(float, b)[scale] + float(READ(half, c)[scale]);
        WRITE(half, d)[begin + j] = HALF(READ(float, a)[begin + j] * inv * (1.0f + gain) + shift);
    }
}

ACE_KERNEL ace_residual(unsigned char* a, unsigned char* b, unsigned char* c, unsigned char* d,
                             unsigned char* out, unsigned char* table, unsigned char* time, Params p) {
    const int block = blockIdx.x, lane = threadIdx.x % 32;
    int row = p.base + int(block), width = p.width;
    if (row >= p.rows * p.batches) return;
    int start = row * width, part = p.inner * width;
    float square = 0.0f;
    for (int j = int(lane); j < width; j += lane_count) {
        int i = start + j, ch = part + j;
        float gate = READ(float, c)[ch] + float(READ(half, d)[ch]);
        float v = READ(float, a)[i] + gate * READ(float, b)[i];
        WRITE(float, a)[i] = v;
        if (p.mode == 2) WRITE(half, out)[i] = HALF(v);
        else square += v * v;
    }
    if (p.mode == 2) return;
    float inv = rsqrt(WARP_SUM(square) / float(width) + p.eps);
    for (int j = int(lane); j < width; j += lane_count) {
        float shift = READ(float, table)[j] + float(READ(half, time)[j]);
        float gain = READ(float, table)[width + j] + float(READ(half, time)[p.mode ? j : width + j]);
        WRITE(half, out)[start + j] = HALF(READ(float, a)[start + j] * inv * (1.0f + gain) + shift);
    }
}

ACE_KERNEL ace_rope(ACE_ARGS) {
    int i = int(blockIdx.x) * 128 + int(threadIdx.x);
    int pairs = p.width / 2;
    if (i >= p.rows * pairs) return;
    float phase = float(i / pairs) * ACE_POW(p.theta, -float(i % pairs) / float(pairs));
    WRITE(float2, a)[i] = make_float2(ACE_COS(phase), ACE_SIN(phase));
}

ACE_KERNEL ace_copy_hidden(ACE_ARGS) {
    int i = int(blockIdx.x) * 128 + int(threadIdx.x);
    int count = p.rows * p.width;
    if (i < count) WRITE(float, a)[count + i] = READ(float, a)[i];
}

ACE_KERNEL ace_qk(ACE_ARGS) {
    const int block = blockIdx.x, lane = threadIdx.x % 32;
    int index = p.base + int(blockIdx.x), row = index / p.heads, head = index % p.heads;
    int kind = (p.mode & 16) ? int(threadIdx.x) / lane_count : 0;
    int first = row * p.stride + p.inner + kind * (p.stride / 3) + head * p.width;
    int pairs = p.width / 2;
    int position = p.batches == 1 ? row : row % p.rows;
    float inv = 1.0f;
    if (p.mode & 1) {
        float square = 0.0f;
        for (int j = int(lane); j < pairs; j += lane_count) {
            float2 pair = __half22float2(READ(half2, a)[first / 2 + j]);
            square += pair.x * pair.x + pair.y * pair.y;
        }
        inv = rsqrt(WARP_SUM(square) / float(p.width) + p.eps);
    }
    for (int j = int(lane); j < pairs; j += lane_count) {
        int i = 2 * j;
        float2 pair = __half22float2(READ(half2, a)[first / 2 + j]);
        float x = pair.x, y = pair.y;
        if (p.mode & 1) {
            int g = (p.other + kind) * p.width + i;
            x *= inv * READ(float, b)[g];
            y *= inv * READ(float, b)[g + 1];
        }
        if (p.mode & 2) {
            // The upstream v1 checkpoint uses interleaved rotation with a repeated-half frequency table.
            int base = position * pairs;
            bool repeated = p.mode & 8;
            float2 ax = READ(float2, c)[base + (repeated ? i % pairs : j)];
            float2 ay = repeated ? READ(float2, c)[base + (i + 1) % pairs] : ax;
            float rx = x * ax.x - y * ax.y;
            y = y * ay.x + x * ay.y;
            x = rx;
        }
        if (p.mode & 4) {
            x = ACE_MAX(x, 0.0f);
            y = ACE_MAX(y, 0.0f);
        }
        WRITE(half2, a)[first / 2 + j] = __floats2half2_rn(x, y);
    }
}


// One workgroup owns a query tile. Only K/V for the current key tile
// and per-query online softmax state are retained.
template<int Pitch>
__device__ __forceinline__ void attention_tile(
    const half* query, const half* key, const half* value,
    half* output, int width, int queries, int keys, int query_stride,
    int kv_stride, int out_stride, float scale, int lane, half* scratch) {
    constexpr int tile_q = 16, tile_k = 16, matrix = 16;
    auto* qs = scratch;
    auto* ks = qs + tile_q * Pitch;
    auto* vs = ks + tile_k * Pitch;
    auto* weights = vs + tile_k * Pitch;
    auto* scores = reinterpret_cast<float*>(weights + tile_q * tile_k);
    auto* product = reinterpret_cast<float*>(scores + tile_q * tile_k);
    for (int i = lane; i < tile_q * Pitch; i += 32) {
        int row = i / Pitch, col = i % Pitch;
        qs[i] = row < queries && col < width ? query[row * query_stride + col] : half(0.0f);
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[Pitch / matrix];
    #pragma unroll
    for (int i = 0; i < Pitch / matrix; ++i)
        wmma::load_matrix_sync(q_frag[i], qs + i * matrix, Pitch);

    const int row = lane / (32 / tile_q), col = lane % (32 / tile_q);
    float best = -CUDART_INF_F, denom = 0.0f;
    float accum[tile_q * Pitch / 32] = {};
    for (int start = 0; start < keys; start += tile_k) {
        const int count = min(tile_k, keys - start);
        for (int i = lane; i < tile_k * Pitch; i += 32) {
            int token = i / Pitch, ch = i % Pitch;
            if (token < count && ch < width) {
                const int src = (start + token) * kv_stride + ch;
                ks[i] = key[src];
                vs[i] = value[src];
            } else {
                ks[i] = half(0.0f);
                vs[i] = half(0.0f);
            }
        }
        __syncwarp();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot;
        wmma::fill_fragment(dot, 0.0f);
        #pragma unroll
        for (int i = 0; i < Pitch / matrix; ++i) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;
            wmma::load_matrix_sync(k_frag, ks + i * matrix, Pitch);
            wmma::mma_sync(dot, q_frag[i], k_frag, dot);
        }
        wmma::store_matrix_sync(scores, dot, tile_k, wmma::mem_row_major);
        __syncwarp();
        float logits[tile_k / (32 / tile_q)];
        float max_score = -CUDART_INF_F;
        for (int i = 0; i < tile_k / (32 / tile_q); ++i) {
            int token = col + i * (32 / tile_q);
            float score = token < count ? scores[row * tile_k + token] * scale : -CUDART_INF_F;
            logits[i] = score;
            max_score = fmaxf(max_score, score);
        }
        for (int delta = (32 / tile_q) / 2; delta > 0; delta /= 2) {
            float v = max_score;
            max_score = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, delta));
        }
        float next = fmaxf(best, max_score);
        float correction = expf(best - next), sum = 0.0f;
        best = next;
        for (int i = 0; i < tile_k / (32 / tile_q); ++i) {
            float weight = expf(logits[i] - next);
            sum += weight;
            weights[row * tile_k + col + i * (32 / tile_q)] = half(weight);
        }
        for (int delta = (32 / tile_q) / 2; delta > 0; delta /= 2) {
            float v = sum;
            sum = v + __shfl_xor_sync(0xffffffffu, v, delta);
        }
        denom = denom * correction + sum;
        __syncwarp();
        if (col == 0) scores[row] = correction;
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> prob;
        wmma::load_matrix_sync(prob, weights, tile_k);
        #pragma unroll
        for (int ch = 0; ch < Pitch; ch += matrix) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> out;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
            wmma::fill_fragment(out, 0.0f);
            wmma::load_matrix_sync(v_frag, vs + ch, Pitch);
            wmma::mma_sync(out, prob, v_frag, out);
            wmma::store_matrix_sync(product + ch, out, Pitch, wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < tile_q * Pitch / 32; ++i) {
            int index = lane + i * 32;
            accum[i] = accum[i] * scores[index / Pitch] + product[index];
        }
        __syncwarp();
    }
    if (col == 0) scores[row] = 1.0f / denom;
    __syncwarp();
        #pragma unroll
    for (int i = 0; i < tile_q * Pitch / 32; ++i) {
        int index = lane + i * 32, r = index / Pitch, ch = index % Pitch;
        if (r < queries && ch < width) output[r * out_stride + ch] = half(accum[i] * scores[r]);
    }
}

ACE_KERNEL ace_flash(ACE_ARGS) {
    constexpr int tile_q = 16;
    int group = p.base + int(blockIdx.x);
    int width = p.width, offset = group % p.heads * width;
    int row = group / p.heads * tile_q;
    int batch = 0;
    if (p.batches > 1) {
        const int pitch = (p.rows + tile_q - 1) / tile_q * tile_q;
        batch = row / pitch;
        row %= pitch;
    }
    int query_stride = abs(p.stride), kv_stride = p.mode, out_stride = p.heads * width;
    int query_row = p.stride < 0 ? row : batch * p.rows + row;
    auto* query = READ(half, a) + query_row * query_stride + offset;
    auto* key = READ(half, b) + batch * p.other * kv_stride + offset;
    auto* value = key + p.inner;
    auto* output = WRITE(half, c) + (batch * p.rows + row) * out_stride + offset;
    int queries = min(tile_q, p.rows - row), keys = p.other;
    float scale = p.scale;
    int lane = int(threadIdx.x);
    extern __shared__ __align__(32) half scratch[];
    if (width <= 16)
        attention_tile<16>(query, key, value, output, width, queries, keys,
                           query_stride, kv_stride, out_stride, scale, lane, scratch);
    else if (width <= 32)
        attention_tile<32>(query, key, value, output, width, queries, keys,
                           query_stride, kv_stride, out_stride, scale, lane, scratch);
    else if (width <= 64)
        attention_tile<64>(query, key, value, output, width, queries, keys,
                           query_stride, kv_stride, out_stride, scale, lane, scratch);
    else if (width <= 128)
        attention_tile<128>(query, key, value, output, width, queries, keys,
                           query_stride, kv_stride, out_stride, scale, lane, scratch);
    else
        attention_tile<256>(query, key, value, output, width, queries, keys,
                           query_stride, kv_stride, out_stride, scale, lane, scratch);
}

ACE_KERNEL ace_linear_stats(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = (p.base + int(block)) * 128 + int(tid);
    int hd = p.inner, features = hd * (hd + 1);
    if (i >= p.heads * features) return;
    int head = i / features, from = i % hd, to = i % features / hd;
    int channel = head * hd * (p.mode ? 3 : 1);
    int split = p.mode ? hd : p.width;
    float sum = 0.0f;
    for (int row = 0; row < p.rows; ++row) {
        int start = row * p.stride + channel;
        int ki = start + split + from, vi = start + 2 * split + to;
        float k = p.mode ? ACE_MAX(READ(float, a)[ki], 0.0f) : float(READ(half, a)[ki]);
        float v = to == hd ? 1.0f : (p.mode ? READ(float, a)[vi] : float(READ(half, a)[vi]));
        sum += k * v;
    }
    WRITE(float, b)[i] = sum;
}

ACE_KERNEL ace_linear_apply(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = (p.base + int(block)) * 128 + int(tid);
    if (i >= p.rows * p.width) return;
    int hd = p.inner, head = i % p.width / hd, channel = i % hd;
    int row = i / p.width;
    int q = row * p.stride + head * hd * (p.mode ? 3 : 1);
    int stats = head * hd * (hd + 1);
    float num = 0.0f, denom = 0.0f;
    for (int j = 0; j < hd; ++j) {
        float value = p.mode ? ACE_MAX(READ(float, a)[q + j], 0.0f) : float(READ(half, a)[q + j]);
        num += value * READ(float, b)[stats + channel * hd + j];
        denom += value * READ(float, b)[stats + hd * hd + j];
    }
    int out = p.mode ? row * p.other + i % p.width : i;
    WRITE(half, c)[out] = HALF(num / (denom + p.eps));
}

DEVICE void filter_one(const unsigned char* a, const unsigned char* b, const unsigned char* c, unsigned char* d, Params p, int i) {
    int channel = i % p.width, row = i / p.width;
    int batch_start = row / p.rows * p.rows;
    float first = READ(float, c)[channel], second = 0.0f;
    if (p.mode) second = READ(float, c)[channel + p.width];
    else first += float(READ(half, a)[i]);
    for (int tap = 0; tap < p.inner; ++tap) {
        int t = row + tap - p.inner / 2;
        if (t < batch_start || t >= batch_start + p.rows) continue;
        int src = t * p.width * (1 + p.mode) + channel;
        int w = channel * p.inner + tap;
        first += float(READ(half, a)[src]) * float(READ(half, b)[w]);
        if (p.mode)
            second += float(READ(half, a)[src + p.width]) * float(READ(half, b)[w + p.width * p.inner]);
    }
    WRITE(half, d)[i] = HALF(p.mode ? silu(first) * second : first);
}

ACE_KERNEL ace_filter(ACE_ARGS) {
    int i = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 4;
    int total = p.rows * p.width * p.batches;
    if (i >= total) return;
    if (p.width % 4) {
        for (int j = i; j - i < 4 && j < total; ++j) filter_one(a, b, c, d, p, j);
        return;
    }
    int channel = i % p.width, row = i / p.width;
    int batch_start = row / p.rows * p.rows;
    float4 first = load_float4(READ(float, c), channel);
    float4 second = p.mode ? load_float4(READ(float, c), channel + p.width) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!p.mode) first = first + load_half4(READ(half, a), i);
    for (int tap = 0; tap < p.inner; ++tap) {
        int t = row + tap - p.inner / 2;
        if (t < batch_start || t >= batch_start + p.rows) continue;
        int src = t * p.width * (1 + p.mode) + channel;
        int w = channel * p.inner + tap;
        first = first + load_half4(READ(half, a), src) * gather_weights(READ(half, b), w, p.inner);
        if (p.mode) {
            second = second + load_half4(READ(half, a), src + p.width) *
                      gather_weights(READ(half, b), w + p.width * p.inner, p.inner);
        }
    }
    store_half4(WRITE(half, d), i, p.mode ? silu4(first) * second : first);
}
ACE_KERNEL ace_euler(ACE_ARGS) {
    int i = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 4;
    int total = p.rows * p.width;
    if (i >= total) return;
    float dt = READ(float, d)[1], scale = READ(float, d)[2];
    const float* uncond = p.batches == 2 ? READ(float, b) + total : READ(float, c);
    if (i + 3 < total && (p.batches == 1 || total % 4 == 0)) {
        float4 v = load_float4(READ(float, b), i);
        if (p.mode) {
            float4 vu = load_float4(uncond, i);
            v = vu + scale * (v - vu);
        }
        store_float4(WRITE(float, a), i, load_float4(READ(float, a), i) - dt * v);
    } else {
        for (int j = i; j - i < 4 && j < total; ++j) {
            float v = READ(float, b)[j];
            if (p.mode) {
                float vu = uncond[j];
                v = vu + scale * (v - vu);
            }
            WRITE(float, a)[j] -= dt * v;
        }
    }
}

ACE_KERNEL ace_export(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(block) * 128 + int(tid);
    if (i < p.rows * p.width)
        WRITE(float, c)[i] = p.mode ? READ(float, b)[i] : READ(float, a)[i];
}

ACE_KERNEL ace_decode(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(block) * 128 + int(tid);
    if (i >= p.rows * p.width) return;
    int row = i / p.width, channel = i % p.width;
    int padding = (p.heads - p.stride) / 2;
    int start = row + padding;
    float sum = READ(float, c)[channel];
    for (int tap = start % p.stride; tap < p.heads; tap += p.stride) {
        int t = p.stride == 1 ? row + tap - padding : (start - tap) / p.stride;
        if (t < 0 || t >= p.other) continue;
        int w = channel * p.inner * p.heads + tap;
        if (p.inner % 4 == 0) {
            for (int ch = 0; ch < p.inner; ch += 4) {
                float4 x = load_float4(READ(float, a), t * p.inner + ch);
                float4 v = gather_weights(READ(half, b), w + ch * p.heads, p.heads);
                sum += x.x * v.x;
                sum += x.y * v.y;
                sum += x.z * v.z;
                sum += x.w * v.w;
            }
        } else {
            for (int ch = 0; ch < p.inner; ++ch)
                sum += READ(float, a)[t * p.inner + ch] * float(READ(half, b)[w + ch * p.heads]);
        }
    }
    int out = p.mode & 2 ? channel * p.rows + row : i;
    WRITE(float, d)[out] = p.mode & 1 ? silu(sum) : sum;
}

// Gather a bounded spatial tile in Conv2d [channel, ky, kx] tap order.
DEVICE float dcae_column(const unsigned char* a, Params p, int cols, int i) {
    int pos = p.base + i / cols, tap = i % 9, ch = i % cols / 9;
    int y = pos % p.inner + tap / 3 - 1, t = pos / p.inner + tap % 3 - 1;
    float value = 0.0f;
    if (y >= 0 && y < p.inner && t >= 0 && t < p.heads) {
        if (p.mode == 2) {
            value = READ(float, a)[(t * p.width + ch) * p.inner + y] * p.scale + p.theta;
        } else {
            int src = p.mode == 1 ? t / 2 * (p.inner / 2) + y / 2 : t * p.inner + y;
            value = READ(float, a)[src * p.width + ch];
            if (p.mode == 3) value = silu(value);
        }
    }
    return value;
}

ACE_KERNEL ace_dcae_gather(ACE_ARGS) {
    int i = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 4;
    int cols = 9 * p.width, total = p.rows * cols;
    if (i + 3 < total) {
        float x = dcae_column(a, p, cols, i), y = dcae_column(a, p, cols, i + 1);
        float z = dcae_column(a, p, cols, i + 2), w = dcae_column(a, p, cols, i + 3);
        store_half4(WRITE(half, b), i, make_float4(x, y, z, w));
    } else {
        for (; i < total; ++i) WRITE(half, b)[i] = HALF(dcae_column(a, p, cols, i));
    }
}

ACE_KERNEL ace_dcae_shortcut(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(block) * 128 + int(tid);
    if (i >= p.rows * p.width) return;
    int pos = i / p.width, ch = i % p.width;
    int y = pos % p.heads, t = pos / p.heads;
    float value;
    if (p.mode) {
        int subpixel = 2 * (y & 1) + (t & 1);
        int src_channel = (4 * ch + subpixel) / (4 * p.width / p.inner);
        value = READ(float, a)[(t / 2 * (p.heads / 2) + y / 2) * p.inner + src_channel];
    } else {
        int src_channel = ch / (p.width / p.inner);
        value = READ(float, a)[(t * p.inner + src_channel) * p.heads + y] * p.scale + p.theta;
    }
    WRITE(float, b)[i] += value;
}

ACE_KERNEL ace_dcae_norm(ACE_ARGS) {
    const int block = blockIdx.x, lane = threadIdx.x % 32;
    int row = int(block) * p.width;
    float square = 0.0f;
    for (int j = int(lane); j < p.width; j += lane_count) {
        float v = READ(float, a)[row + j];
        square += v * v;
    }
    float inv = rsqrt(WARP_SUM(square) / float(p.width) + p.eps);
    for (int j = int(lane); j < p.width; j += lane_count) {
        float val = READ(float, a)[row + j] * inv * READ(float, b)[j] + READ(float, c)[j];
        if (p.mode & 1) val += READ(float, d)[row + j];
        if (p.mode & 2) val = ACE_MAX(val, 0.0f);
        WRITE(float, d)[row + j] = val;
    }
}

DEVICE void dcae_depth_one(const unsigned char* a, const unsigned char* b, const unsigned char* c, unsigned char* d, Params p, int i) {
    int pos = i / p.width, ch = i % p.width;
    int k = p.stride, first = ch * k * k;
    float sum = (p.mode & 1) ? READ(float, c)[ch] : 0.0f;
    for (int ky = 0; ky < k; ++ky) {
        int y = pos % p.inner + ky - k / 2;
        if (y < 0 || y >= p.inner) continue;
        for (int kx = 0; kx < k; ++kx) {
            int t = pos / p.inner + kx - k / 2;
            if (t >= 0 && t < p.heads) {
                int index = (t * p.inner + y) * p.width + ch;
                float value = (p.mode & 2) ? READ(float, a)[index] : float(READ(half, a)[index]);
                sum += value * float(READ(half, b)[first + ky * k + kx]);
            }
        }
    }
    if (p.mode & 2) WRITE(float, d)[i] = sum;
    else WRITE(half, d)[i] = HALF(sum);
}

ACE_KERNEL ace_dcae_depth(ACE_ARGS) {
    int i = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 4;
    int total = p.rows * p.width;
    if (i >= total) return;
    if (p.width % 4) {
        for (int j = i; j - i < 4 && j < total; ++j) dcae_depth_one(a, b, c, d, p, j);
        return;
    }
    int pos = i / p.width, ch = i % p.width;
    int k = p.stride, first = ch * k * k;
    float4 sum = (p.mode & 1) ? load_float4(READ(float, c), ch) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ky = 0; ky < k; ++ky) {
        int y = pos % p.inner + ky - k / 2;
        if (y < 0 || y >= p.inner) continue;
        for (int kx = 0; kx < k; ++kx) {
            int t = pos / p.inner + kx - k / 2;
            if (t < 0 || t >= p.heads) continue;
            int index = (t * p.inner + y) * p.width + ch;
            float4 v = (p.mode & 2) ? load_float4(READ(float, a), index) : load_half4(READ(half, a), index);
            sum = sum + v * gather_weights(READ(half, b), first + ky * k + kx, k * k);
        }
    }
    if (p.mode & 2) store_float4(WRITE(float, d), i, sum);
    else store_half4(WRITE(half, d), i, sum);
}
ACE_KERNEL ace_dcae_point(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(block) * 128 + int(tid);
    if (i >= p.rows * p.width) return;
    int ch = i % p.width;
    int src = i / p.width * p.width + ch / p.inner * p.inner;
    int w = ch * p.inner;
    float sum = 0.0f;
    for (int j = 0; j < p.inner; ++j) sum += READ(float, a)[src + j] * float(READ(half, b)[w + j]);
    WRITE(float, c)[i] = sum;
}

ACE_KERNEL ace_dcae_gate(ACE_ARGS) {
    int i = (int(blockIdx.x) * 128 + int(threadIdx.x)) * 4;
    if (i >= p.rows * p.width) return;
    int src = i / p.width * 2 * p.width + i % p.width;
    float4 value = load_half4(READ(half, a), src), gate = load_half4(READ(half, a), src + p.width);
    store_half4(WRITE(half, b), i, value * silu4(gate));
}
ACE_KERNEL ace_dcae_output(ACE_ARGS) {
    const int block = blockIdx.x, tid = threadIdx.x;
    int i = int(block) * 128 + int(tid);
    if (i >= p.rows * 2) return;
    int pos = i / 2, ch = i % 2, bin = pos % p.inner, frame = pos / p.inner;
    WRITE(float, b)[ch * p.rows + bin * p.heads + frame] =
        READ(float, a)[i] * p.scale + p.theta;
}

ACE_KERNEL ace_quantize_rows(ACE_ARGS) {
    const int row = int(blockIdx.x), lane = int(threadIdx.x);
    const int width = p.width;
    const half* src = READ(half, a) + row * width;
    signed char* dst = WRITE(signed char, b) + row * width;
    float peak = 0.0f;
    for (int col = lane * 4; col < width; col += 128) {
        const float4 v = load_half4(src, col);
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int delta = 16; delta; delta /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, delta));
    const float scale = peak > 0.0f ? peak / 127.0f : 1.0f;
    if (lane == 0) WRITE(float, c)[row] = scale;
    const float inverse = 1.0f / scale;
    for (int col = lane * 4; col < width; col += 128) {
        const float4 v = load_half4(src, col);
        const auto quantize = [inverse](float x) {
            return static_cast<signed char>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, x * inverse))));
        };
        reinterpret_cast<char4*>(dst)[col / 4] =
            make_char4(quantize(v.x), quantize(v.y), quantize(v.z), quantize(v.w));
    }
}

extern "C" __global__ void ace_int8_epilogue(
    const int* sums, const float* x_scale, const float* w_scale, const float* bias,
    void* out, Params p) {
    int i = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (i >= p.rows * p.width) return;
    int row = i / p.width, col = i % p.width;
    const bool paired = p.mode == 2;
    const int src = row * (paired ? 2 : 1) * p.width + col;
    const float xs = x_scale[row];
    float value = float(sums[src]) * (xs * w_scale[col]) + bias[col];
    if (paired) {
        const float up = float(sums[src + p.width]) * (xs * w_scale[col + p.width]) + bias[col + p.width];
        value = silu(value) * up;
    }
    if (p.mode == 4) static_cast<float*>(out)[i] = value;
    else if (p.mode == 3) static_cast<float*>(out)[i] += value;
    else static_cast<half*>(out)[i] = HALF(p.mode == 1 ? silu(value) : value);
}
