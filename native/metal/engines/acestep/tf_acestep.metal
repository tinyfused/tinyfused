// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Params {
    int rows, width, inner, heads, stride, other, mode, base;
    float eps, theta, scale;
    int batches;
};
static_assert(sizeof(Params) == 48, "ACE-Step parameter layout");

#define ACE_KERNEL kernel void
#define ACE_ARGS \
    device uchar* a [[buffer(0)]], device uchar* b [[buffer(1)]], \
    device uchar* c [[buffer(2)]], device uchar* d [[buffer(3)]], \
    constant Params& p [[buffer(4)]], uint block [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
#define READ(T, arg) reinterpret_cast<device const T*>(arg)
#define WRITE(T, arg) reinterpret_cast<device T*>(arg)
#define HALF(x) half(x)
#define DEVICE inline
#define SHARED threadgroup
#define SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define WARP_SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define WARP_SUM(x) simd_sum(x)
#define ACE_EXP exp
#define ACE_POW pow
#define ACE_COS cos
#define ACE_SIN sin
#define ACE_MAX max
#define ACE_MIN min

enum { lane_count = 32 };

DEVICE float silu(float x) { return x / (1.0f + ACE_EXP(-x)); }


DEVICE float4 load_half4(device const half* x, int i) {
    return float4(reinterpret_cast<device const half4*>(x)[i / 4]);
}

DEVICE void store_half4(device half* x, int i, float4 v) {
    reinterpret_cast<device half4*>(x)[i / 4] = half4(v);
}

DEVICE float4 load_float4(device const float* x, int i) {
    return reinterpret_cast<device const float4*>(x)[i / 4];
}

DEVICE void store_float4(device float* x, int i, float4 v) {
    reinterpret_cast<device float4*>(x)[i / 4] = v;
}

DEVICE float4 gather_weights(device const half* w, int i, int stride) {
    return float4(float(w[i]), float(w[i + stride]), float(w[i + 2 * stride]), float(w[i + 3 * stride]));
}

DEVICE float4 silu4(float4 a) {
    return float4(silu(a.x), silu(a.y), silu(a.z), silu(a.w));
}

ACE_KERNEL ace_convert(ACE_ARGS) {
    int i = p.base + int(block) * 128 + int(tid);
    if (i < p.rows * p.width) WRITE(half, b)[i] = HALF(READ(float, a)[i]);
}

ACE_KERNEL ace_time(ACE_ARGS) {
    int i = int(tid);
    i += int(block) * 128;
    if (i >= p.width) return;
    int half_dim = p.width / 2;
    float phase = READ(float, a)[0] * p.scale *
                  ACE_POW(10000.0f, -float(i % half_dim) / float(half_dim));
    WRITE(half, b)[i] = HALF(i < half_dim ? ACE_COS(phase) : ACE_SIN(phase));
}

ACE_KERNEL ace_epilogue(ACE_ARGS) {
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
    int row = int(block) * 4 + int(tid) / lane_count, width = p.width;
    if (row >= p.rows * p.batches) return;
    int begin = row * width, part = p.inner * width;
    if (width % 4 == 0) {
        float square = 0.0f;
        for (int j = int(lane) * 4; j < width; j += lane_count * 4) {
            float4 v = load_float4(READ(float, a), begin + j);
            square += dot(v, v);
        }
        float inv = rsqrt(WARP_SUM(square) / float(width) + p.eps);
        for (int j = int(lane) * 4; j < width; j += lane_count * 4) {
            int scale = part + width + j;
            float4 shift = load_float4(READ(float, b), part + j) + load_half4(READ(half, c), part + j);
            float4 gain = load_float4(READ(float, b), scale) + load_half4(READ(half, c), scale);
            store_half4(WRITE(half, d), begin + j,
                        load_float4(READ(float, a), begin + j) * inv * (1.0f + gain) + shift);
        }
        return;
    }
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

ACE_KERNEL ace_residual(ACE_ARGS,
                             device uchar* out [[buffer(5)]], device uchar* table [[buffer(6)]],
                             device uchar* time [[buffer(7)]]) {
    int row = int(block) * 4 + int(tid) / lane_count, width = p.width;
    if (row >= p.rows * p.batches) return;
    int start = row * width, part = p.inner * width;
    if (width % 4 == 0 && width <= 256) {
        float4 v[2];
        float square = 0.0f;
        for (int n = 0, j = int(lane) * 4; j < width; ++n, j += lane_count * 4) {
            int i = start + j, ch = part + j;
            float4 gate = load_float4(READ(float, c), ch) + load_half4(READ(half, d), ch);
            v[n] = load_float4(READ(float, a), i) + gate * load_float4(READ(float, b), i);
            store_float4(WRITE(float, a), i, v[n]);
            if (p.mode == 2) store_half4(WRITE(half, out), i, v[n]);
            else square += dot(v[n], v[n]);
        }
        if (p.mode == 2) return;
        float inv = rsqrt(WARP_SUM(square) / float(width) + p.eps);
        for (int n = 0, j = int(lane) * 4; j < width; ++n, j += lane_count * 4) {
            float4 shift = load_float4(READ(float, table), j) + load_half4(READ(half, time), j);
            float4 gain = load_float4(READ(float, table), width + j) +
                          load_half4(READ(half, time), p.mode ? j : width + j);
            store_half4(WRITE(half, out), start + j, v[n] * inv * (1.0f + gain) + shift);
        }
        return;
    }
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
    int i = int(block) * 128 + int(tid);
    int pairs = p.width / 2;
    if (i >= p.rows * pairs) return;
    float phase = float(i / pairs) * ACE_POW(p.theta, -float(i % pairs) / float(pairs));
    WRITE(float2, a)[i] = float2(ACE_COS(phase), ACE_SIN(phase));
}

ACE_KERNEL ace_copy_hidden(ACE_ARGS) {
    int i = int(block) * 128 + int(tid);
    int count = p.rows * p.width;
    if (i < count) WRITE(float, a)[count + i] = READ(float, a)[i];
}

ACE_KERNEL ace_qk(ACE_ARGS) {
    bool paired = p.mode & 16;
    int simd = int(tid) / lane_count;
    int index = paired ? int(block) * 2 + simd / 2 : int(block) * 4 + simd;
    if (index >= p.rows * p.batches * p.heads) return;
    int row = index / p.heads, head = index % p.heads;
    int kind = paired ? simd % 2 : 0;
    int first = row * p.stride + p.inner + kind * (p.stride / 3) + head * p.width;
    int pairs = p.width / 2;
    int position = p.batches == 1 ? row : row % p.rows;
    float inv = 1.0f;
    if (p.mode & 1) {
        float square = 0.0f;
        for (int j = int(lane); j < pairs; j += lane_count) {
            float2 pair = float2(READ(half2, a)[first / 2 + j]);
            square += pair.x * pair.x + pair.y * pair.y;
        }
        inv = rsqrt(WARP_SUM(square) / float(p.width) + p.eps);
    }
    for (int j = int(lane); j < pairs; j += lane_count) {
        int i = 2 * j;
        float2 pair = float2(READ(half2, a)[first / 2 + j]);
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
        WRITE(half2, a)[first / 2 + j] = half2(half(x), half(y));
    }
}


// One workgroup owns a query tile. Only K/V for the current key tile
// and per-query online softmax state are retained.
template<int Pitch>
inline void attention_tile(
    device const half* query, device const half* key, device const half* value,
    device half* output, int width, int queries, int keys, int query_stride,
    int kv_stride, int out_stride, float scale, int lane, threadgroup half* scratch) {
    constexpr int tile_q = 8, tile_k = 16, matrix = 8;
    threadgroup half* qs = scratch;
    threadgroup half* ks = qs + tile_q * Pitch;
    threadgroup half* vs = ks + tile_k * Pitch;
    threadgroup half* weights = vs + tile_k * Pitch;
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(weights + tile_q * tile_k);
    threadgroup float* product = reinterpret_cast<threadgroup float*>(scores + tile_q * tile_k);
    for (int i = lane; i < tile_q * Pitch; i += 32) {
        int row = i / Pitch, col = i % Pitch;
        qs[i] = row < queries && col < width ? query[row * query_stride + col] : half(0.0f);
    }
    WARP_SYNC;
    simdgroup_half8x8 q_frag[Pitch / matrix];
    for (int i = 0; i < Pitch / matrix; ++i)
        simdgroup_load(q_frag[i], qs + i * matrix, Pitch);

    const int row = lane / (32 / tile_q), col = lane % (32 / tile_q);
    float best = -INFINITY, denom = 0.0f;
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
        WARP_SYNC;
        for (int token = 0; token < tile_k; token += matrix) {
            simdgroup_float8x8 dot = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int i = 0; i < Pitch / matrix; ++i) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, ks + token * Pitch + i * matrix, Pitch, 0, true);
                simdgroup_multiply_accumulate(dot, q_frag[i], k_frag, dot);
            }
            simdgroup_store(dot, scores + token, tile_k);
        }
        WARP_SYNC;
        float logits[tile_k / (32 / tile_q)];
        float max_score = -INFINITY;
        for (int i = 0; i < tile_k / (32 / tile_q); ++i) {
            int token = col + i * (32 / tile_q);
            float score = token < count ? scores[row * tile_k + token] * scale : -INFINITY;
            logits[i] = score;
            max_score = max(max_score, score);
        }
        for (int delta = (32 / tile_q) / 2; delta > 0; delta /= 2) {
            float v = max_score;
            max_score = max(v, simd_shuffle_xor(v, delta));
        }
        float next = max(best, max_score);
        float correction = exp(best - next), sum = 0.0f;
        best = next;
        for (int i = 0; i < tile_k / (32 / tile_q); ++i) {
            float weight = exp(logits[i] - next);
            sum += weight;
            weights[row * tile_k + col + i * (32 / tile_q)] = half(weight);
        }
        for (int delta = (32 / tile_q) / 2; delta > 0; delta /= 2) {
            float v = sum;
            sum = v + simd_shuffle_xor(v, delta);
        }
        denom = denom * correction + sum;
        WARP_SYNC;
        if (col == 0) scores[row] = correction;
        WARP_SYNC;
        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, weights, tile_k);
        simdgroup_load(p1, weights + matrix, tile_k);
        for (int ch = 0; ch < Pitch; ch += matrix) {
            simdgroup_float8x8 out = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_half8x8 v_frag;
            simdgroup_load(v_frag, vs + ch, Pitch);
            simdgroup_multiply_accumulate(out, p0, v_frag, out);
            simdgroup_load(v_frag, vs + matrix * Pitch + ch, Pitch);
            simdgroup_multiply_accumulate(out, p1, v_frag, out);
            simdgroup_store(out, product + ch, Pitch);
        }
        WARP_SYNC;
        for (int i = 0; i < tile_q * Pitch / 32; ++i) {
            int index = lane + i * 32;
            accum[i] = accum[i] * scores[index / Pitch] + product[index];
        }
        WARP_SYNC;
    }
    if (col == 0) scores[row] = 1.0f / denom;
    WARP_SYNC;
    for (int i = 0; i < tile_q * Pitch / 32; ++i) {
        int index = lane + i * 32, r = index / Pitch, ch = index % Pitch;
        if (r < queries && ch < width) output[r * out_stride + ch] = half(accum[i] * scores[r]);
    }
}

// An aligned 8x32 query/key tile can load matrix fragments directly from device memory.
inline void short_attention(
    device const half* query, device const half* key, device const half* value,
    device half* output, int query_stride, int kv_stride, int out_stride,
    float scale, uint lane, threadgroup half* scratch) {
    constexpr int Queries = 8, Width = 64, Keys = 32, Matrix = 8, LanesPerRow = 4;
    threadgroup half* probs = scratch;
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(probs + Queries * Keys);
    simdgroup_half8x8 q[Width / Matrix];
    for (int ch = 0; ch < Width / Matrix; ++ch)
        simdgroup_load(q[ch], query + ch * Matrix, query_stride);
    for (int token = 0; token < Keys; token += Matrix) {
        auto dot = make_filled_simdgroup_matrix<float, Matrix, Matrix>(0.0f);
        for (int ch = 0; ch < Width / Matrix; ++ch) {
            simdgroup_half8x8 k;
            simdgroup_load(k, key + token * kv_stride + ch * Matrix, kv_stride, 0, true);
            simdgroup_multiply_accumulate(dot, q[ch], k, dot);
        }
        simdgroup_store(dot, scores + token, Keys);
    }
    WARP_SYNC;

    uint row = lane / LanesPerRow, col = lane % LanesPerRow;
    float largest = -INFINITY, logits[Keys / LanesPerRow];
    for (int i = 0; i < Keys / LanesPerRow; ++i) {
        logits[i] = scores[row * Keys + col + i * LanesPerRow] * scale;
        largest = max(largest, logits[i]);
    }
    largest = max(largest, simd_shuffle_xor(largest, 1));
    largest = max(largest, simd_shuffle_xor(largest, 2));
    float sum = 0.0f;
    for (int i = 0; i < Keys / LanesPerRow; ++i) {
        logits[i] = fast::exp(logits[i] - largest);
        sum += logits[i];
    }
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 2);
    for (int i = 0; i < Keys / LanesPerRow; ++i)
        probs[row * Keys + col + i * LanesPerRow] = half(logits[i] / sum);
    WARP_SYNC;

    simdgroup_half8x8 weights[Keys / Matrix];
    for (int i = 0; i < Keys / Matrix; ++i)
        simdgroup_load(weights[i], probs + i * Matrix, Keys);
    for (int ch = 0; ch < Width; ch += Matrix) {
        auto product = make_filled_simdgroup_matrix<float, Matrix, Matrix>(0.0f);
        for (int i = 0; i < Keys / Matrix; ++i) {
            simdgroup_half8x8 v;
            simdgroup_load(v, value + i * Matrix * kv_stride + ch, kv_stride);
            simdgroup_multiply_accumulate(product, weights[i], v, product);
        }
        simdgroup_store(product, scores + ch, Width);
    }
    WARP_SYNC;
    for (uint i = lane; i < Queries * Width; i += lane_count)
        output[i / Width * out_stride + i % Width] = half(scores[i]);
}

ACE_KERNEL ace_flash(ACE_ARGS, threadgroup half* scratch [[threadgroup(0)]]) {
    constexpr int tile_q = 8;
    int group = p.base + int(block);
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
    device const half* query = READ(half, a) + query_row * query_stride + offset;
    device const half* key = READ(half, b) + batch * p.other * kv_stride + offset;
    device const half* value = key + p.inner;
    device half* output = WRITE(half, c) + (batch * p.rows + row) * out_stride + offset;
    int queries = min(tile_q, p.rows - row), keys = p.other;
    float scale = p.scale;
    if (width == 64 && queries == tile_q && keys == 32)
        short_attention(query, key, value, output, query_stride, kv_stride, out_stride, scale, lane, scratch);
    else if (width <= 16)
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

#if __METAL_VERSION__ >= 400
ACE_KERNEL ace_flash_m4(ACE_ARGS) {
    const int tiles = (p.rows + audio_flash::BM - 1) / audio_flash::BM;
    const int batch = int(block) / (p.heads * tiles);
    const int row = (int(block) / p.heads % tiles) * audio_flash::BM;
    const int channel = int(block) % p.heads * p.width;
    const int query_row = p.stride < 0 ? row : batch * p.rows + row;
    const int out_stride = p.heads * p.width;
    device const half* q = READ(half, a) + query_row * abs(p.stride) + channel;
    device const half* k = READ(half, b) + batch * p.other * p.mode + channel;
    device half* out = WRITE(half, c) + (batch * p.rows + row) * out_stride + channel;
    threadgroup audio_flash::Tile tile;
    audio_flash::run(q, k, k + p.inner, out, p.rows - row, p.other,
                     abs(p.stride), p.mode, out_stride, p.scale, tid, lane, tile);
}
#endif

ACE_KERNEL ace_linear_stats(ACE_ARGS) {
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

DEVICE void filter_one(device const uchar* a, device const uchar* b, device const uchar* c, device uchar* d, constant Params& p, int i) {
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
    int i = (int(block) * 128 + int(tid)) * 4;
    int total = p.rows * p.width * p.batches;
    if (i >= total) return;
    if (p.width % 4) {
        for (int j = i; j - i < 4 && j < total; ++j) filter_one(a, b, c, d, p, j);
        return;
    }
    int channel = i % p.width, row = i / p.width;
    int batch_start = row / p.rows * p.rows;
    float4 first = load_float4(READ(float, c), channel);
    if (!p.mode && p.inner == 3) {
        device const half* x = READ(half, a);
        device const half* weights = READ(half, b);
        float4 center = load_half4(x, i);
        int w = channel * 3;
        first += center;
        if (row > batch_start)
            first += load_half4(x, i - p.width) * gather_weights(weights, w, 3);
        first += center * gather_weights(weights, w + 1, 3);
        if (row + 1 < batch_start + p.rows)
            first += load_half4(x, i + p.width) * gather_weights(weights, w + 2, 3);
        store_half4(WRITE(half, d), i, first);
        return;
    }
    float4 second = p.mode ? load_float4(READ(float, c), channel + p.width) : float4(0.0f, 0.0f, 0.0f, 0.0f);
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
    int i = (int(block) * 128 + int(tid)) * 4;
    int total = p.rows * p.width;
    if (i >= total) return;
    float dt = READ(float, d)[1], scale = READ(float, d)[2];
    device const float* uncond = p.batches == 2 ? READ(float, b) + total : READ(float, c);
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
    int i = int(block) * 128 + int(tid);
    if (i < p.rows * p.width)
        WRITE(float, c)[i] = p.mode ? READ(float, b)[i] : READ(float, a)[i];
}

ACE_KERNEL ace_decode(ACE_ARGS) {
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
DEVICE float dcae_column(device const uchar* a, constant Params& p, int cols, int i) {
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
    int i = (int(block) * 128 + int(tid)) * 4;
    int cols = 9 * p.width, total = p.rows * cols;
    if (i + 3 < total) {
        float x = dcae_column(a, p, cols, i), y = dcae_column(a, p, cols, i + 1);
        float z = dcae_column(a, p, cols, i + 2), w = dcae_column(a, p, cols, i + 3);
        store_half4(WRITE(half, b), i, float4(x, y, z, w));
    } else {
        for (; i < total; ++i) WRITE(half, b)[i] = HALF(dcae_column(a, p, cols, i));
    }
}

ACE_KERNEL ace_dcae_shortcut(ACE_ARGS) {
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

DEVICE void dcae_depth_one(device const uchar* a, device const uchar* b, device const uchar* c, device uchar* d, constant Params& p, int i) {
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
    int i = (int(block) * 128 + int(tid)) * 4;
    int total = p.rows * p.width;
    if (i >= total) return;
    if (p.width % 4) {
        for (int j = i; j - i < 4 && j < total; ++j) dcae_depth_one(a, b, c, d, p, j);
        return;
    }
    int pos = i / p.width, ch = i % p.width;
    int k = p.stride, first = ch * k * k;
    float4 sum = (p.mode & 1) ? load_float4(READ(float, c), ch) : float4(0.0f, 0.0f, 0.0f, 0.0f);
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
    int i = (int(block) * 128 + int(tid)) * 4;
    if (i >= p.rows * p.width) return;
    int src = i / p.width * 2 * p.width + i % p.width;
    float4 value = load_half4(READ(half, a), src), gate = load_half4(READ(half, a), src + p.width);
    store_half4(WRITE(half, b), i, value * silu4(gate));
}
ACE_KERNEL ace_dcae_output(ACE_ARGS) {
    int i = int(block) * 128 + int(tid);
    if (i >= p.rows * 2) return;
    int pos = i / 2, ch = i % 2, bin = pos % p.inner, frame = pos / p.inner;
    WRITE(float, b)[ch * p.rows + bin * p.heads + frame] =
        READ(float, a)[i] * p.scale + p.theta;
}

// Metal 3 matrix fallback. Four SIMD groups own 16x16 output tiles each.
ACE_KERNEL ace_gemm(ACE_ARGS) {
    int tiles_n = (p.width + 31) / 32;
    int row = int(block) / tiles_n * 32, col = int(block) % tiles_n * 32;
    int warp_index = int(tid) / lane_count;
    int row_sub = (warp_index / 2) * 16, col_sub = (warp_index % 2) * 16;
    threadgroup half lhs[32 * 16], rhs[32 * 16];
    threadgroup float tiles[4 * 64];
    simdgroup_float8x8 out[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            out[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int start = 0; start < p.inner; start += 16) {
        for (int i = int(tid); i < 32 * 16; i += 128) {
            int k = start + i % 16;
            int m = row + i / 16, n = col + i / 16;
            lhs[i] = m < p.rows && k < p.inner ? READ(half, a)[m * p.inner + k] : half(0);
            rhs[i] = n < p.width && k < p.inner ? READ(half, b)[n * p.inner + k] : half(0);
        }
        SYNC();
        for (int k = 0; k < 16; k += 8) {
            simdgroup_half8x8 left[2], right[2];
            for (int i = 0; i < 2; ++i) {
                simdgroup_load(left[i], lhs + (row_sub + 8 * i) * 16 + k, 16);
                simdgroup_load(right[i], rhs + (col_sub + 8 * i) * 16 + k, 16, 0, true);
            }
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(out[i][j], left[i], right[j], out[i][j]);
        }
        SYNC();
    }
    threadgroup float* tile = tiles + warp_index * 64;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(out[i][j], tile, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int entry = int(lane); entry < 64; entry += lane_count) {
                int m = row + row_sub + i * 8 + entry / 8;
                int n = col + col_sub + j * 8 + entry % 8;
                if (m < p.rows && n < p.width) WRITE(float, c)[m * p.width + n] = tile[entry];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#if __METAL_VERSION__ >= 400
ACE_KERNEL ace_quantize_rows(ACE_ARGS) {
    const int row = int(block);
    const int width = p.width;
    device const half* src = READ(half, a) + row * width;
    device char* dst = WRITE(char, b) + row * width;
    float peak = 0.0f;
    for (int col = int(lane) * 4; col < width; col += 128) {
        float4 v = abs(load_half4(src, col));
        peak = max(peak, max(max(v.x, v.y), max(v.z, v.w)));
    }
    peak = simd_max(peak);
    const float scale = peak > 0.0f ? peak / 127.0f : 1.0f;
    if (lane == 0) WRITE(float, c)[row] = scale;
    const float inverse = 1.0f / scale;
    for (int col = int(lane) * 4; col < width; col += 128)
        reinterpret_cast<device char4*>(dst)[col / 4] =
            char4(clamp(rint(load_half4(src, col) * inverse), -127.0f, 127.0f));
}

kernel void ace_int8_gemm(
    device int8_t* x [[buffer(0)]], device int8_t* w [[buffer(1)]],
    device const float* x_scale [[buffer(2)]], device const float* w_scale [[buffer(3)]],
    constant Params& p [[buffer(4)]], device const float* bias [[buffer(5)]],
    device uchar* out [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    using Shape = dextents<int32_t, 2>;
    const bool paired = p.mode == 2;
    constexpr int tm = 32, tn = 64;
    const int row = int(group.y) * tm, col = int(group.x) * tn;
    auto lhs = tensor<device int8_t, Shape, tensor_inline>(x, Shape(p.inner, p.rows)).slice(0, row);
    auto rhs = tensor<device int8_t, Shape, tensor_inline>(
        w, Shape(p.inner, p.width * (paired ? 2 : 1)));
    auto gate = rhs.slice(0, col);
    constexpr auto desc = matmul2d_descriptor(tm, tn, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(lhs), decltype(gate), int32_t>();
    op.run(lhs, gate, acc);
    if (paired) {
        auto up = rhs.slice(0, col + p.width);
        auto other = op.get_destination_cooperative_tensor<decltype(lhs), decltype(up), int32_t>();
        op.run(lhs, up, other);
        _Pragma("unroll")
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto idx = acc.get_multidimensional_index(i);
            int r = row + idx[1], c = col + idx[0];
            if (r >= p.rows || c >= p.width) continue;
            const float xs = x_scale[r];
            const float g = float(acc[i]) * (xs * w_scale[c]) + bias[c];
            const float u = float(other[i]) * (xs * w_scale[c + p.width]) + bias[c + p.width];
            WRITE(half, out)[r * p.width + c] = half(silu(g) * u);
        }
        return;
    }
    _Pragma("unroll")
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto idx = acc.get_multidimensional_index(i);
        int r = row + idx[1], c = col + idx[0];
        if (r >= p.rows || c >= p.width) continue;
        int offset = r * p.width + c;
        float value = float(acc[i]) * (x_scale[r] * w_scale[c]) + bias[c];
        if (p.mode == 4) WRITE(float, out)[offset] = value;
        else if (p.mode == 3) WRITE(float, out)[offset] += value;
        else WRITE(half, out)[offset] = half(p.mode == 1 ? silu(value) : value);
    }
}
#endif
