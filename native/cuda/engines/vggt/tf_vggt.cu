// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include "tf_cuda_common.cuh"
#include "tf_cuda_wmma.cuh"
#include <math_constants.h>

#define KERNEL extern "C" __global__ void
#define GPU
#define FN __device__ __forceinline__
#define PARAMS Params p
#define ITEM
#define GROUP
#define gpu_index (blockIdx.x * blockDim.x + threadIdx.x)
#define gpu_group blockIdx.x
#define gpu_thread threadIdx.x

using Byte = unsigned char;

FN float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_xor_sync(0xffffffff, x, offset);
    return x;
}
// Keep the model kernels in sync with the standalone Metal shader.
namespace wmma = tfwmma;

struct Params {
    int work, base, rows, d, k, h, w, oh, ow, stride, pad, seq, heads;
    int special, grid, mode, first;
    float eps;
};

struct __align__(8) Half4 { half2 lo, hi; };

FN float4 load_half4(const half* x, int start) {
    Half4 v = reinterpret_cast<const Half4*>(x)[start / 4];
    float2 lo = __half22float2(v.lo), hi = __half22float2(v.hi);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

FN void store_half4(half* x, int start, float4 v) {
    reinterpret_cast<Half4*>(x)[start / 4] = {
        __floats2half2_rn(v.x, v.y), __floats2half2_rn(v.z, v.w)
    };
}

// F(2x2, 3x3). Each transform plane is laid out as an independent GEMM.
KERNEL vggt_pack_winograd(const half* src, half* out, PARAMS) {
    unsigned i = gpu_index;
    if (i >= unsigned(p.work)) return;
    src += i * 9;
    float u[4][3];
    for (int c = 0; c < 3; ++c) {
        float a = src[c], b = src[3 + c], d = src[6 + c];
        u[0][c] = a;
        u[1][c] = (a + b + d) * 0.5f;
        u[2][c] = (a - b + d) * 0.5f;
        u[3][c] = d;
    }
    for (int row = 0; row < 4; ++row) {
        float a = u[row][0], b = u[row][1], c = u[row][2];
        out[(4 * row + 0) * p.work + i] = half(a);
        out[(4 * row + 1) * p.work + i] = half((a + b + c) * 0.5f);
        out[(4 * row + 2) * p.work + i] = half((a - b + c) * 0.5f);
        out[(4 * row + 3) * p.work + i] = half(c);
    }
}

KERNEL vggt_winograd_input(const half* src, half* out, PARAMS) {
    const int i = gpu_index;
    const int plane = p.work * 4;
    if (i >= plane) return;
    const int tile = p.first + i / p.d, channel = i % p.d;
    const int tile_height = (p.h + 1) / 2;
    const int y = 2 * (tile / p.ow % tile_height) - 1, x = 2 * (tile % p.ow) - 1;
    src += tile / p.ow / tile_height * p.h * p.w * p.d;
    float v[4][4];
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        float d[4];
        #pragma unroll
        for (int row = 0; row < 4; ++row) {
            const int iy = y + row, ix = x + col;
            float a = unsigned(iy) < unsigned(p.h) && unsigned(ix) < unsigned(p.w)
                ? float(src[(iy * p.w + ix) * p.d + channel]) : 0.0f;
            d[row] = p.mode ? fmaxf(a, 0.0f) : a;
        }
        v[0][col] = d[0] - d[2];
        v[1][col] = d[1] + d[2];
        v[2][col] = d[2] - d[1];
        v[3][col] = d[1] - d[3];
    }
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const float a = v[row][0], b = v[row][1], c = v[row][2], d = v[row][3];
        out[(4 * row + 0) * plane + i] = half(a - c);
        out[(4 * row + 1) * plane + i] = half(b + c);
        out[(4 * row + 2) * plane + i] = half(c - b);
        out[(4 * row + 3) * plane + i] = half(b - d);
    }
}

template<typename T>
FN void winograd_output(const T* src, const float* bias, half* out, Params p) {
    const int i = gpu_index;
    const int plane = p.work * 4;
    if (i >= plane) return;
    const int tile = p.first + i / p.heads, channel = i % p.heads;
    const int tile_height = (p.h + 1) / 2;
    const int y = 2 * (tile / p.ow % tile_height), x = 2 * (tile % p.ow);
    out += tile / p.ow / tile_height * p.h * p.w * p.heads;
    float v[2][4];
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        const float a = float(src[col * plane + i]), b = float(src[(col + 4) * plane + i]);
        const float c = float(src[(col + 8) * plane + i]), d = float(src[(col + 12) * plane + i]);
        v[0][col] = a + b + c;
        v[1][col] = b - c - d;
    }
    const float add = p.special ? bias[channel] : 0.0f;
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        if (y + row >= p.h) continue;
        #pragma unroll
        for (int col = 0; col < 2; ++col) {
            if (x + col >= p.w) continue;
            const int dest = ((y + row) * p.w + x + col) * p.heads + channel;
            float value = add + (col ? v[row][1] - v[row][2] - v[row][3] :
                                      v[row][0] + v[row][1] + v[row][2]);
            if (p.mode == 2) value = fmaxf(value, 0.0f);
            // DPT's first ReLU is in-place, so the skip is also rectified.
            if (p.mode == 4) value += fmaxf(float(out[dest]), 0.0f);
            out[dest] = half(value);
        }
    }
}

KERNEL vggt_winograd_output(const void* src, const float* bias, half* out, PARAMS) {
    if (p.grid) winograd_output(static_cast<const half*>(src), bias, out, p);
    else winograd_output(static_cast<const float*>(src), bias, out, p);
}

FN float im2col_value(GPU const Byte* input, Params p, int i) {
    int columns = p.d * p.k * p.k;
    int pixel = p.first + i / columns;
    int channel = (i % columns) / (p.k * p.k);
    int dy = i / p.k % p.k, dx = i % p.k;
    int y = (pixel / p.ow % p.oh) * p.stride + dy - p.pad;
    int x = (pixel % p.ow) * p.stride + dx - p.pad;
    float value = 0.0f;
    if (y >= 0 && y < p.h && x >= 0 && x < p.w) {
        int view = pixel / (p.ow * p.oh);
        int src = ((view * p.h + y) * p.w + x) * p.d + channel;
        if (p.mode < 2) {
            const float mean[3] = {0.485f, 0.456f, 0.406f};
            const float dev[3] = {0.229f, 0.224f, 0.225f};
            value = p.mode ? float(__ldg(input + src)) / 255.0f
                           : __ldg(reinterpret_cast<GPU const float*>(input) + src);
            value = (value - mean[channel]) / dev[channel];
        } else {
            value = float(__ldg(reinterpret_cast<GPU const half*>(input) + src));
            if (p.mode == 3) value = max(value, 0.0f);
        }
    }
    return value;
}

KERNEL vggt_im2col(GPU const Byte* input, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    if (p.mode >= 2 && p.k == 3 && p.d % 4 == 0) {
        // Weights use tap-major order, so four adjacent channels share a vector load.
        const int columns = 9 * p.d;
        const int pixel = p.first + i / columns;
        const int tap = i % columns / p.d, channel = i % p.d;
        const int y = (pixel / p.ow % p.oh) * p.stride + tap / 3 - p.pad;
        const int x = pixel % p.ow * p.stride + tap % 3 - p.pad;
        const Half4 zero = Half4{__float2half2_rn(0.0f), __float2half2_rn(0.0f)};
        Half4 value = zero;
        if (unsigned(y) < unsigned(p.h) && unsigned(x) < unsigned(p.w)) {
            const auto src = reinterpret_cast<GPU const half*>(input);
            const int view = pixel / (p.ow * p.oh);
            value = *reinterpret_cast<GPU const Half4*>(src + ((view * p.h + y) * p.w + x) * p.d + channel);
            if (p.mode == 3) value = {__hmax2(value.lo, zero.lo), __hmax2(value.hi, zero.hi)};
        }
        reinterpret_cast<GPU Half4*>(out)[i / 4] = value;
        return;
    }
    if (i + 3 < p.work) {
        float a = im2col_value(input, p, i), b = im2col_value(input, p, i + 1);
        float c = im2col_value(input, p, i + 2), d = im2col_value(input, p, i + 3);
        store_half4(out, i, make_float4(a, b, c, d));
    } else {
        for (; i < p.work; ++i) out[i] = half(im2col_value(input, p, i));
    }
}

KERNEL vggt_pack_conv(GPU const half* src, GPU half* out, PARAMS ITEM) {
    const unsigned i = unsigned(gpu_index);
    if (i >= unsigned(p.work)) return;
    const int row = i / (9 * p.d), tap = i / p.d % 9, channel = i % p.d;
    out[i] = src[(row * p.d + channel) * 9 + tap];
}

// Separable antialiased bicubic interpolation, with half-pixel sample centers.
FN float cubic(float x) {
    x = fabs(x);
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

KERNEL vggt_resize_position(GPU const float* input, GPU float* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int c = i % p.d, y = i / p.d / p.ow, x = i / p.d % p.ow;
    int old_size = p.mode ? p.h : p.w;
    float scale = float(old_size) / float(p.mode ? p.oh : p.ow);
    float center = (float(p.mode ? y : x) + 0.5f) * scale - 0.5f;
    float support = max(1.0f, scale);
    int lo = max(0, int(floor(center - 2.0f * support)));
    int hi = min(old_size - 1, int(ceil(center + 2.0f * support)));
    float sum = 0.0f, weight = 0.0f;
    for (int j = lo; j <= hi; ++j) {
        float a = cubic((float(j) - center) / support);
        int src = p.mode ? j * p.w + x : y * p.w + j;
        sum += a * input[src * p.d + c];
        weight += a;
    }
    out[i] = sum / weight;
}

KERNEL vggt_tokens(GPU const half* patches, GPU const float* cls,
                   GPU const float* reg, GPU const float* cls_pos,
                   GPU const float* pos, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int c = i % p.d, token = i / p.d % p.seq, view = i / p.d / p.seq;
    int bank = p.mode && view > 0;
    float value;
    if (token == 0) {
        value = cls[bank * p.d + c];
        if (!p.mode) value += cls_pos[c];
    } else if (token < p.special) {
        value = reg[(bank * (p.special - 1) + token - 1) * p.d + c];
    } else if (p.mode) {
        value = float(patches[i]);
    } else {
        int patch = token - p.special;
        value = float(patches[(view * (p.seq - p.special) + patch) * p.d + c]) + pos[patch * p.d + c];
    }
    out[i] = half(value);
}

FN void normalize(GPU const half* x, GPU const float* scale, GPU const float* bias,
                  GPU half* out, GPU half* residual, GPU const half* delta,
                  GPU const float* gamma, int width, float eps, bool affine,
                  int start, int tid) {
    float sum = 0.0f;
    for (int c = tid * 4; c < width; c += 32 * 4) {
        float4 v = load_half4(x, start + c);
        if (residual) {
            float4 g = reinterpret_cast<GPU const float4*>(gamma)[c / 4];
            float4 d = load_half4(delta, start + c);
            v = make_float4(v.x + g.x * d.x, v.y + g.y * d.y,
                            v.z + g.z * d.z, v.w + g.w * d.w);
            // Keep the FP16 residual boundary before computing normalization.
            store_half4(residual, start + c, v);
            v = load_half4(residual, start + c);
        }
        sum += (v.x + v.y) + (v.z + v.w);
    }
    float mean = warp_sum(sum) / float(width);
    float square = 0.0f;
    for (int c = tid * 4; c < width; c += 32 * 4) {
        float4 v = load_half4(x, start + c);
        float a = v.x - mean, b = v.y - mean, d = v.z - mean, e = v.w - mean;
        square += (a * a + b * b) + (d * d + e * e);
    }
    float inv = rsqrt(warp_sum(square) / float(width) + eps);
    for (int c = tid * 4; c < width; c += 32 * 4) {
        float4 v = load_half4(x, start + c);
        v = make_float4((v.x - mean) * inv, (v.y - mean) * inv,
                        (v.z - mean) * inv, (v.w - mean) * inv);
        if (affine) {
            float4 w = reinterpret_cast<GPU const float4*>(scale)[c / 4];
            float4 b = reinterpret_cast<GPU const float4*>(bias)[c / 4];
            v = make_float4(v.x * w.x + b.x, v.y * w.y + b.y,
                            v.z * w.z + b.z, v.w * w.w + b.w);
        }
        store_half4(out, start + c, v);
    }
}

KERNEL vggt_norm(GPU const half* x, GPU const float* scale,
                 GPU const float* bias, GPU half* out, PARAMS GROUP) {
    int row = p.base + int(gpu_group), tid = int(gpu_thread);
    normalize(x, scale, bias, out, nullptr, nullptr, nullptr,
              p.d, p.eps, p.mode, row * p.d, tid);
}

KERNEL vggt_residual_norm(GPU half* x, GPU const half* delta,
                          GPU const float* gamma, GPU const float* scale,
                          GPU const float* bias, GPU half* out, PARAMS GROUP) {
    int row = p.base + int(gpu_group), tid = int(gpu_thread);
    normalize(x, scale, bias, out, x, delta, gamma, p.d, p.eps, true, row * p.d, tid);
}

KERNEL vggt_qkv(GPU const half* x, GPU const float* qs,
                GPU const float* qb, GPU const float* ks,
                GPU const float* kb, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int lane = i & 31, head = (i / 32) % p.heads;
    int kind = i / 32 / p.heads % 3, row = i / 32 / p.heads / 3;
    int dh = p.d / p.heads;
    int src = row * (3 * p.d) + kind * p.d + head * dh;
    int dst = (kind * p.rows * p.heads + (row / p.seq * p.heads + head) * p.seq + row % p.seq) * dh;
    if (kind == 2) {
        for (int c = lane; c < dh; c += 32) out[dst + c] = x[src + c];
        return;
    }

    float sum = 0.0f;
    for (int c = lane; c < dh; c += 32) sum += float(x[src + c]);
    float mean = warp_sum(sum) / float(dh);
    float square = 0.0f;
    for (int c = lane; c < dh; c += 32) {
        float v = float(x[src + c]) - mean;
        square += v * v;
    }
    float inv = rsqrt(warp_sum(square) / float(dh) + p.eps);
    GPU const float* scale = kind == 0 ? qs : ks;
    GPU const float* bias = kind == 0 ? qb : kb;
    int patch = row % p.first - p.special;
    int quarter = dh / 4;
    for (int c = lane; c < dh; c += 32) {
        float v = (float(x[src + c]) - mean) * inv * scale[c] + bias[c];
        if (patch >= 0) {
            int pair = (c / quarter & 1) ? c - quarter : c + quarter;
            float other = (float(x[src + pair]) - mean) * inv * scale[pair] + bias[pair];
            int pos = 1 + (c < dh / 2 ? patch / p.grid : patch % p.grid);
            float theta = float(pos) * pow(100.0f, -float(c % quarter) / float(quarter));
            v = v * cos(theta) + ((c / quarter & 1) ? other : -other) * sin(theta);
        }
        out[dst + c] = half(v);
    }
}


// One workgroup owns a query tile. Only K/V for the current key tile
// and per-query online softmax state are retained.
template<int Pitch>
FN void stage_attention(half* dst, const half* src, int rows, int width, int stride, int lane) {
    if (width == Pitch) {
        for (int i = lane * 8; i < 16 * Pitch; i += 32 * 8) {
            const int row = i / Pitch, col = i % Pitch;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < rows) v = __ldg(reinterpret_cast<const uint4*>(src + row * stride + col));
            *reinterpret_cast<uint4*>(dst + i) = v;
        }
    } else {
        for (int i = lane; i < 16 * Pitch; i += 32) {
            const int row = i / Pitch, col = i % Pitch;
            dst[i] = row < rows && col < width ? src[row * stride + col] : half(0.0f);
        }
    }
}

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
    using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    Acc accum[Pitch / matrix];
    #pragma unroll
    for (int i = 0; i < Pitch / matrix; ++i) wmma::fill_fragment(accum[i], 0.0f);
    stage_attention<Pitch>(qs, query, queries, width, query_stride, lane);
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[Pitch / matrix];
    #pragma unroll
    for (int i = 0; i < Pitch / matrix; ++i)
        wmma::load_matrix_sync(q_frag[i], qs + i * matrix, Pitch);

    const int row = lane / (32 / tile_q), col = lane % (32 / tile_q);
    float best = -CUDART_INF_F, denom = 0.0f;
    for (int start = 0; start < keys; start += tile_k) {
        const int count = min(tile_k, keys - start);
        stage_attention<Pitch>(ks, key + start * kv_stride, count, width, kv_stride, lane);
        stage_attention<Pitch>(vs, value + start * kv_stride, count, width, kv_stride, lane);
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
        // A row-constant fragment uses the same opaque WMMA mapping as the output.
        for (int i = lane; i < tile_q * tile_k; i += 32) {
            scores[i] = __shfl_sync(0xffffffffu, correction, 2 * (i / tile_k));
        }
        __syncwarp();
        Acc alpha;
        wmma::load_matrix_sync(alpha, scores, tile_k, wmma::mem_row_major);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> prob;
        wmma::load_matrix_sync(prob, weights, tile_k);
        #pragma unroll
        for (int i = 0; i < Pitch / matrix; ++i) {
            #pragma unroll
            for (int j = 0; j < Acc::num_elements; ++j) accum[i].x[j] *= alpha.x[j];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
            wmma::load_matrix_sync(v_frag, vs + i * matrix, Pitch);
            wmma::mma_sync(accum[i], prob, v_frag, accum[i]);
        }
        __syncwarp();
    }
    #pragma unroll
    for (int i = 0; i < Pitch / matrix; ++i) {
        wmma::store_matrix_sync(scores, accum[i], tile_k, wmma::mem_row_major);
        __syncwarp();
        for (int j = lane; j < tile_q * matrix; j += 32) {
            int r = j / matrix, ch = i * matrix + j % matrix;
            float norm = __shfl_sync(0xffffffffu, denom, 2 * r);
            if (r < queries && ch < width) output[r * out_stride + ch] = half(scores[j] / norm);
        }
        __syncwarp();
    }
}

KERNEL vggt_attention(GPU const half* qkv, GPU half* out, PARAMS GROUP) {
    constexpr int tile_q = 64;
    int tile = p.base + int(gpu_group), width = p.d / p.heads;
    int tiles = (p.seq + tile_q - 1) / tile_q;
    constexpr int warp_rows = 16;
    int group = tile / tiles, row = tile % tiles * tile_q + int(threadIdx.x / 32) * warp_rows;
    if (row >= p.seq) return;
    int head = group % p.heads, view = group / p.heads;
    int pitch = p.mode ? width : 3 * p.d;
    int start = p.mode ? group * p.seq * width : view * p.seq * pitch + head * width;
    int plane = p.mode ? p.rows * p.d : p.d;
    const half* query = qkv + start + row * pitch;
    const half* key = qkv + start + plane;
    const half* value = key + plane;
    half* output = out + (view * p.seq + row) * p.d + head * width;
    int queries = min(warp_rows, p.seq - row), keys = p.seq;
    float scale = rsqrt(float(width));
    int lane = int(gpu_thread) % 32;
    extern __shared__ __align__(32) half scratch[];
    const int padded = width <= 16 ? 16 : width <= 32 ? 32 : width <= 64 ? 64 : 128;
    half* warp_scratch = scratch + (threadIdx.x / 32) * (48 * padded + 16 * 16 * 3);
    if (width <= 16)
        attention_tile<16>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, warp_scratch);
    else if (width <= 32)
        attention_tile<32>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, warp_scratch);
    else if (width <= 64)
        attention_tile<64>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, warp_scratch);
    else
        attention_tile<128>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, warp_scratch);
}

#if TF_HAS_MMA_SM80
// Heads of 64 channels: every rotary and backbone block of the released model.
// The four warps of a block share one K/V tile, while the queries, the scores
// and the probabilities stay in registers.
KERNEL vggt_attention_64(const half* qkv, half* out, PARAMS) {
    constexpr int width = 64, tile_q = 64, tile_k = 32, warp_rows = 16;
    constexpr int stride = 72; // Eight spare values per row keep ldmatrix free of bank conflicts.
    const int tile = p.base + int(gpu_group), tiles = (p.seq + tile_q - 1) / tile_q;
    const int group = tile / tiles, head = group % p.heads, view = group / p.heads;
    const int tid = threadIdx.x, lane = tid & 31, row = tile % tiles * tile_q + (tid >> 5) * warp_rows;
    const int pitch = p.mode ? width : 3 * p.d;
    const int plane = p.mode ? p.rows * p.d : p.d;
    const half* query = qkv + (p.mode ? group * p.seq * width : view * p.seq * pitch + head * width);
    const half* key = query + plane;
    const half* value = key + plane;

    // One MMA fragment covers two rows, eight apart, and two channels per thread.
    const int rows[2] = {row + (lane >> 2), row + (lane >> 2) + 8};
    const int pair = (lane & 3) * 2;
    unsigned q[4][4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = rows[i & 1], c = d * 16 + (i >> 1) * 8 + pair;
            q[d][i] = r < p.seq ? *reinterpret_cast<const unsigned*>(query + r * pitch + c) : 0u;
        }
    }

    __shared__ __align__(16) half ks[tile_k * stride];
    __shared__ __align__(16) half vs[tile_k * stride];
    const int load_row = tid >> 3, load_col = (tid & 7) * 8;
    const int k_at = (lane & 7) * stride + (lane >> 3 & 1) * 8, v_at = (lane & 15) * stride;
    const float scale = 0.125f * 1.4426950408889634f; // The softmax below works in base two.
    float acc[8][4] = {};
    float best[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {0.0f, 0.0f};

    for (int start = 0; start < p.seq; start += tile_k) {
        const int count = min(tile_k, p.seq - start);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = load_row + i * 16, at = r * stride + load_col;
            const int src = (start + r) * pitch + load_col;
            tf_cp_async_16_zero(ks + at, key + src, r < count);
            tf_cp_async_16_zero(vs + at, value + src, r < count);
        }
        tf_cp_async_commit();
        tf_cp_async_wait_all();
        __syncthreads();

        float s[4][4] = {};
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned b0, b1;
                tf_ldmatrix_x2(b0, b1, ks + n * 8 * stride + d * 16 + k_at);
                tf_mma_m16n8k16_f16_f32(s[n][0], s[n][1], s[n][2], s[n][3], q[d][0], q[d][1], q[d][2], q[d][3],
                                        b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                s[n][i] = n * 8 + pair + (i & 1) < count ? s[n][i] * scale : -CUDART_INF_F;
        }

        unsigned prob[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float top = -CUDART_INF_F;
            #pragma unroll
            for (int n = 0; n < 4; ++n) top = fmaxf(top, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            if (top > best[r]) {
                // The first tile multiplies zeros by exp2(-inf) = 0.
                const float shrink = tf_ex2_ftz(best[r] - top);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[j][2 * r] *= shrink;
                    acc[j][2 * r + 1] *= shrink;
                }
                denom[r] *= shrink;
                best[r] = top;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float a = tf_ex2_ftz(s[n][2 * r] - best[r]), b = tf_ex2_ftz(s[n][2 * r + 1] - best[r]);
                sum += a + b;
                prob[n >> 1][(n & 1) * 2 + r] = tf_pack_f32x2_to_f16x2(a, b);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            denom[r] += sum;
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, vs + k * 16 * stride + j * 8 + v_at);
                tf_mma_m16n8k16_f16_f32(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                        prob[k][0], prob[k][1], prob[k][2], prob[k][3], b0, b1,
                                        acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= p.seq) continue;
        half* dst = out + (view * p.seq + rows[r]) * p.d + head * width + pair;
        const float inv = 1.0f / denom[r];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            *reinterpret_cast<unsigned*>(dst + j * 8) =
                tf_pack_f32x2_to_f16x2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}
#endif

KERNEL vggt_layer_scale(GPU const half* delta, GPU const float* scale,
                        GPU half* residual, PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    float4 v = load_half4(residual, i), d = load_half4(delta, i);
    float4 g = __ldg(reinterpret_cast<const float4*>(scale) + i % p.d / 4);
    store_half4(residual, i, make_float4(v.x + d.x * g.x, v.y + d.y * g.y,
                                       v.z + d.z * g.z, v.w + d.w * g.w));
}

KERNEL vggt_concat(GPU const half* frame, GPU const half* other,
                   GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    if (!p.mode) {
        out[i] = frame[i];
        return;
    }
    int row = i / (2 * p.d), patches = p.seq - p.special;
    int src = p.mode == 1 ? row / patches * p.seq + row % patches + p.special : row * p.seq;
    int c = i % p.d;
    out[i] = (i / p.d & 1) ? other[src * p.d + c] : frame[src * p.d + c];
}

KERNEL vggt_pose_input(GPU const float* empty, GPU const float* raw,
                       GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i < p.work) out[i] = half(p.mode ? raw[i] : empty[i % 9]);
}

KERNEL vggt_silu(GPU half* x, PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    float4 v = load_half4(x, i);
    store_half4(x, i, make_float4(v.x / (1.0f + expf(-v.x)), v.y / (1.0f + expf(-v.y)),
                                v.z / (1.0f + expf(-v.z)), v.w / (1.0f + expf(-v.w))));
}

KERNEL vggt_modulate(GPU const half* base, GPU const half* norm,
                     GPU const half* planes, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    int j = i / p.d * (3 * p.d) + i % p.d;
    float4 b = load_half4(base, i), n = load_half4(norm, i);
    float4 s = load_half4(planes, j), g = load_half4(planes, j + p.d);
    float4 w = load_half4(planes, j + 2 * p.d);
    store_half4(out, i, make_float4(b.x + w.x * (n.x * (1.0f + g.x) + s.x),
                                  b.y + w.y * (n.y * (1.0f + g.y) + s.y),
                                  b.z + w.z * (n.z * (1.0f + g.z) + s.z),
                                  b.w + w.w * (n.w * (1.0f + g.w) + s.w)));
}

KERNEL vggt_pose_output(GPU const float* raw, GPU float* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int c = i % 9;
    if (c < 3) out[i] = raw[i];
    else if (c >= 7) out[i] = max(raw[i], 0.0f);
    else {
        int first = i - c + 3;
        float norm = 0.0f;
        for (int j = 0; j < 4; ++j) norm += raw[first + j] * raw[first + j];
        out[i] = norm > 1e-20f ? raw[i] * rsqrt(norm) : float(c == 6);
    }
}

KERNEL vggt_position(GPU half* x, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int c = i % p.d;
    int band = p.d / 4;
    float aspect = p.eps;
    float inv_diag = rsqrt(1.0f + aspect * aspect);
    int y = i / p.d / p.w % p.h, col = i / p.d % p.w;
    float uv = c < p.d / 2 ? aspect * (float(2 * col + 1) / float(p.w) - 1.0f)
                           : float(2 * y + 1) / float(p.h) - 1.0f;
    float angle = uv * inv_diag * pow(100.0f, -float(c % band) / float(band));
    float value = (c / band & 1) ? cos(angle) : sin(angle);
    x[i] = half(float(x[i]) + 0.1f * value);
}

KERNEL vggt_shuffle(GPU const half* tiles, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int c = i % p.d, y = i / p.d / p.w, x = i / p.d % p.w;
    int root = y / p.stride * p.ow + x / p.stride;
    int sub = y % p.stride * p.stride + x % p.stride;
    out[i] = tiles[(root * p.stride * p.stride + sub) * p.d + c];
}

KERNEL vggt_add(GPU const half* src, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    float4 a = load_half4(src, i), b = load_half4(out, i);
    store_half4(out, i, make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w));
}

FN float bilinear(float ul, float ur, float ll, float lr, float dx, float dy) {
    return (1.0f - dy) * ((1.0f - dx) * ul + dx * ur) + dy * ((1.0f - dx) * ll + dx * lr);
}

KERNEL vggt_resize(GPU const half* src, GPU half* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    int c = i % p.d, y = i / p.d / p.ow % p.oh, x = i / p.d % p.ow;
    src += i / p.d / p.ow / p.oh * p.h * p.w * p.d;
    float py = float(y) * float(p.h - 1) / float(max(1, p.oh - 1));
    float px = float(x) * float(p.w - 1) / float(max(1, p.ow - 1));
    int y0 = min(int(py), p.h - 1), y1 = min(y0 + 1, p.h - 1);
    int x0 = min(int(px), p.w - 1), x1 = min(x0 + 1, p.w - 1);
    float dx = px - float(x0), dy = py - float(y0);
    float4 ul = load_half4(src, (y0 * p.w + x0) * p.d + c);
    float4 ur = load_half4(src, (y0 * p.w + x1) * p.d + c);
    float4 ll = load_half4(src, (y1 * p.w + x0) * p.d + c);
    float4 lr = load_half4(src, (y1 * p.w + x1) * p.d + c);
    float4 v = make_float4(bilinear(ul.x, ur.x, ll.x, lr.x, dx, dy),
                           bilinear(ul.y, ur.y, ll.y, lr.y, dx, dy),
                           bilinear(ul.z, ur.z, ll.z, lr.z, dx, dy),
                           bilinear(ul.w, ur.w, ll.w, lr.w, dx, dy));
    store_half4(out, i, v);
}

KERNEL vggt_dense_output(GPU const float* x, GPU float* pred,
                         GPU float* conf, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    for (int c = 0; c < p.d - 1; ++c) {
        float v = x[i * p.d + c];
        pred[i * (p.d - 1) + c] = p.d == 2 ? exp(v) : copysign(expm1f(fabs(v)), v);
    }
    conf[i] = 1.0f + exp(x[i * p.d + p.d - 1]);
}

FN float gelu(float x) {
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float q = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                - 0.284496736f) * t + 0.254829592f) * t;
    return 0.5f * x * (1.0f + copysign(1.0f - q * exp(-z * z), x));
}

KERNEL vggt_gelu(half* x, PARAMS) {
    const int i = int(gpu_index) * 8;
    if (i >= p.work) return;
    // Buffers are padded to 256 bytes, so the last group of eight may run past the end.
    uint4 v = reinterpret_cast<uint4*>(x)[i / 8];
    unsigned* words = &v.x;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 a = __half22float2(*reinterpret_cast<half2*>(words + j));
        words[j] = tf_pack_f32x2_to_f16x2(gelu(a.x), gelu(a.y));
    }
    reinterpret_cast<uint4*>(x)[i / 8] = v;
}

// Epilogue IDs match tf_vggt_forward.h.
FN void store_result(GPU Byte* out, int i, float y, int mode) {
    if (mode == 3 || mode == 5) {
        GPU float* ptr = reinterpret_cast<GPU float*>(out);
        ptr[i] = mode == 5 ? ptr[i] + y : y;
    } else {
        GPU half* ptr = reinterpret_cast<GPU half*>(out);
        if (mode == 1) y = gelu(y);
        if (mode == 2) y = max(y, 0.0f);
        ptr[i] = half(y);
    }
}

// cuBLASLt produces FP32 accumulators for bias, activation and residual fusion.
KERNEL vggt_epilogue(const void* acc, const float* bias, Byte* out, PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (p.mode == 4) {
        i *= 4;
        if (i >= p.work) return;
        auto* dst = reinterpret_cast<half*>(out);
        float4 a = static_cast<const float4*>(acc)[i / 4];
        float4 b = p.first ? __ldg(reinterpret_cast<const float4*>(bias) + i % p.d / 4)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 r = load_half4(dst, i);
        // ResidualHalf is used only by the second convolution in DPT's
        // ResidualConvUnit. The first ReLU modifies the skip in stock VGGT.
        store_half4(dst, i, make_float4((a.x + b.x) + fmaxf(r.x, 0.0f),
                                       (a.y + b.y) + fmaxf(r.y, 0.0f),
                                       (a.z + b.z) + fmaxf(r.z, 0.0f),
                                       (a.w + b.w) + fmaxf(r.w, 0.0f)));
    } else if (i < p.work) {
        float sum = static_cast<const float*>(acc)[i];
        store_result(out, i, sum + (p.first ? bias[i % p.d] : 0.0f), p.mode);
    }
}
