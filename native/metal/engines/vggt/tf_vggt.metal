// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define KERNEL kernel void
#define GPU device
#define LOCAL threadgroup
#define FN inline
#define ARG(n) [[buffer(n)]]
#define PARAMS constant Params& p [[buffer(7)]]
#define ITEM , uint gpu_index [[thread_position_in_grid]]
#define GROUP , uint gpu_group [[threadgroup_position_in_grid]], uint gpu_thread [[thread_index_in_threadgroup]]
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define WARP_SYNC threadgroup_barrier(mem_flags::mem_threadgroup)

using Byte = uchar;

FN float warp_sum(float x) { return simd_sum(x); }
// Keep the model kernels in sync with the standalone CUDA shader.
struct Params {
    int work, base, rows, d, k, h, w, oh, ow, stride, pad, seq, heads;
    int special, grid, mode, first;
    float eps;
};

FN float4 load_half4(device const half* x, int start) {
    return float4(reinterpret_cast<device const half4*>(x)[start / 4]);
}

FN void store_half4(device half* x, int start, float4 v) {
    reinterpret_cast<device half4*>(x)[start / 4] = half4(v);
}

FN float im2col_value(GPU const Byte* input, constant Params& p, int i) {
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
            value = p.mode ? float(input[src]) / 255.0f
                           : reinterpret_cast<GPU const float*>(input)[src];
            value = (value - mean[channel]) / dev[channel];
        } else {
            value = float(reinterpret_cast<GPU const half*>(input)[src]);
            if (p.mode == 3) value = max(value, 0.0f);
        }
    }
    return value;
}

KERNEL vggt_im2col(GPU const Byte* input ARG(0), GPU half* out ARG(1), PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    if (p.mode >= 2 && p.k == 3 && p.d % 4 == 0) {
        // Weights use tap-major order, so four adjacent channels share a vector load.
        const int columns = 9 * p.d;
        const int pixel = p.first + i / columns;
        const int tap = i % columns / p.d, channel = i % p.d;
        const int y = (pixel / p.ow % p.oh) * p.stride + tap / 3 - p.pad;
        const int x = pixel % p.ow * p.stride + tap % 3 - p.pad;
        const half4 zero = half4(0.0h);
        half4 value = zero;
        if (uint(y) < uint(p.h) && uint(x) < uint(p.w)) {
            const auto src = reinterpret_cast<GPU const half*>(input);
            const int view = pixel / (p.ow * p.oh);
            value = *reinterpret_cast<GPU const half4*>(src + ((view * p.h + y) * p.w + x) * p.d + channel);
            if (p.mode == 3) value = max(value, half4(0.0h));
        }
        reinterpret_cast<GPU half4*>(out)[i / 4] = value;
        return;
    }
    if (i + 3 < p.work) {
        float a = im2col_value(input, p, i), b = im2col_value(input, p, i + 1);
        float c = im2col_value(input, p, i + 2), d = im2col_value(input, p, i + 3);
        store_half4(out, i, float4(a, b, c, d));
    } else {
        for (; i < p.work; ++i) out[i] = half(im2col_value(input, p, i));
    }
}

KERNEL vggt_pack_conv(GPU const half* src ARG(0), GPU half* out ARG(1), PARAMS ITEM) {
    const uint i = uint(gpu_index);
    if (i >= uint(p.work)) return;
    const int row = i / (9 * p.d), tap = i / p.d % 9, channel = i % p.d;
    out[i] = src[(row * p.d + channel) * 9 + tap];
}

// F(2x2, 3x3). Each transform plane is laid out as an independent GEMM.
KERNEL vggt_pack_winograd(device const half* src ARG(0), device half* out ARG(1), PARAMS ITEM) {
    uint i = gpu_index;
    if (i >= uint(p.work)) return;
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

KERNEL vggt_winograd_input(device const half4* src ARG(0), device half4* out ARG(1), PARAMS ITEM) {
    uint i = gpu_index;
    if (i >= uint(p.work)) return;
    int channels = p.d / 4, tile = p.first + int(i) / channels, channel = i % channels;
    int tile_height = (p.h + 1) / 2;
    int y = 2 * (tile / p.ow % tile_height) - 1, x = 2 * (tile % p.ow) - 1;
    src += tile / p.ow / tile_height * p.h * p.w * channels;
    float4 v[4][4];
    for (int col = 0; col < 4; ++col) {
        float4 d[4];
        for (int row = 0; row < 4; ++row) {
            int iy = y + row, ix = x + col;
            half4 a(0.0h);
            if (uint(iy) < uint(p.h) && uint(ix) < uint(p.w))
                a = src[(iy * p.w + ix) * channels + channel];
            d[row] = float4(p.mode ? max(a, half4(0.0h)) : a);
        }
        v[0][col] = d[0] - d[2];
        v[1][col] = d[1] + d[2];
        v[2][col] = d[2] - d[1];
        v[3][col] = d[1] - d[3];
    }
    for (int row = 0; row < 4; ++row) {
        const auto a = v[row][0], b = v[row][1], c = v[row][2], d = v[row][3];
        out[(4 * row + 0) * p.work + i] = half4(a - c);
        out[(4 * row + 1) * p.work + i] = half4(b + c);
        out[(4 * row + 2) * p.work + i] = half4(c - b);
        out[(4 * row + 3) * p.work + i] = half4(b - d);
    }
}

KERNEL vggt_winograd_output(device const float4* src ARG(0), device const float4* bias ARG(1),
                            device half4* out ARG(2), PARAMS ITEM) {
    uint i = gpu_index;
    if (i >= uint(p.work)) return;
    int channels = p.heads / 4, tile = p.first + int(i) / channels, channel = i % channels;
    int tile_height = (p.h + 1) / 2;
    int y = 2 * (tile / p.ow % tile_height), x = 2 * (tile % p.ow);
    out += tile / p.ow / tile_height * p.h * p.w * channels;
    float4 v[2][4];
    for (int col = 0; col < 4; ++col) {
        float4 a = src[col * p.work + i], b = src[(col + 4) * p.work + i];
        float4 c = src[(col + 8) * p.work + i], d = src[(col + 12) * p.work + i];
        v[0][col] = a + b + c;
        v[1][col] = b - c - d;
    }
    float4 add = p.special ? bias[channel] : float4(0.0f);
    for (int row = 0; row < 2; ++row) {
        if (y + row >= p.h) continue;
        for (int col = 0; col < 2; ++col) {
            if (x + col >= p.w) continue;
            float4 value = add + (col ? v[row][1] - v[row][2] - v[row][3] :
                                       v[row][0] + v[row][1] + v[row][2]);
            int dest = ((y + row) * p.w + x + col) * channels + channel;
            if (p.mode == 2) value = max(value, float4(0.0f));
            // DPT's first ReLU is in place, so the skip is rectified too.
            if (p.mode == 4) value += max(float4(out[dest]), float4(0.0f));
            out[dest] = half4(value);
        }
    }
}

// Separable antialiased bicubic interpolation, with half-pixel sample centers.
FN float cubic(float x) {
    x = fabs(x);
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

KERNEL vggt_resize_position(GPU const float* input ARG(0), GPU float* out ARG(1), PARAMS ITEM) {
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

KERNEL vggt_tokens(GPU const half* patches ARG(0), GPU const float* cls ARG(1),
                   GPU const float* reg ARG(2), GPU const float* cls_pos ARG(3),
                   GPU const float* pos ARG(4), GPU half* out ARG(5), PARAMS ITEM) {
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
            v += g * d;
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
        float4 v = (load_half4(x, start + c) - mean) * inv;
        if (affine) {
            float4 w = reinterpret_cast<GPU const float4*>(scale)[c / 4];
            float4 b = reinterpret_cast<GPU const float4*>(bias)[c / 4];
            v = v * w + b;
        }
        store_half4(out, start + c, v);
    }
}

KERNEL vggt_norm(GPU const half* x ARG(0), GPU const float* scale ARG(1),
                 GPU const float* bias ARG(2), GPU half* out ARG(3), PARAMS GROUP) {
    int row = p.base + int(gpu_group), tid = int(gpu_thread);
    normalize(x, scale, bias, out, nullptr, nullptr, nullptr,
              p.d, p.eps, p.mode, row * p.d, tid);
}

KERNEL vggt_residual_norm(GPU half* x ARG(0), GPU const half* delta ARG(1),
                          GPU const float* gamma ARG(2), GPU const float* scale ARG(3),
                          GPU const float* bias ARG(4), GPU half* out ARG(5), PARAMS GROUP) {
    int row = p.base + int(gpu_group), tid = int(gpu_thread);
    normalize(x, scale, bias, out, x, delta, gamma, p.d, p.eps, true, row * p.d, tid);
}

KERNEL vggt_qkv(GPU const half* x ARG(0), GPU const float* qs ARG(1),
                GPU const float* qb ARG(2), GPU const float* ks ARG(3),
                GPU const float* kb ARG(4), GPU half* out ARG(5), PARAMS ITEM) {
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

KERNEL vggt_attention(GPU const half* qkv ARG(0), GPU half* out ARG(1), PARAMS GROUP,
                           threadgroup half* scratch [[threadgroup(0)]]) {
    constexpr int tile_q = 8;
    int tile = p.base + int(gpu_group), width = p.d / p.heads;
    int tiles = (p.seq + tile_q - 1) / tile_q;
    int group = tile / tiles, row = tile % tiles * tile_q;
    int head = group % p.heads, view = group / p.heads;
    int pitch = p.mode ? width : 3 * p.d;
    int start = p.mode ? group * p.seq * width : view * p.seq * pitch + head * width;
    int plane = p.mode ? p.rows * p.d : p.d;
    device const half* query = qkv + start + row * pitch;
    device const half* key = qkv + start + plane;
    device const half* value = key + plane;
    device half* output = out + (view * p.seq + row) * p.d + head * width;
    int queries = min(tile_q, p.seq - row), keys = p.seq;
    float scale = rsqrt(float(width));
    int lane = int(gpu_thread);
    if (width <= 16)
        attention_tile<16>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, scratch);
    else if (width <= 32)
        attention_tile<32>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, scratch);
    else if (width <= 64)
        attention_tile<64>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, scratch);
    else
        attention_tile<128>(query, key, value, output, width, queries, keys,
                           pitch, pitch, p.d, scale, lane, scratch);
}

#if __METAL_VERSION__ >= 400 && !defined(TF_DISABLE_VISION_M4)
#define VGGT_FLASH_M4(depth) \
kernel void vggt_flash_m4_##depth(device const half* qkv ARG(0), device half* out ARG(1), PARAMS, \
                                  uint3 tile [[threadgroup_position_in_grid]], \
                                  uint tid [[thread_index_in_threadgroup]]) { \
    const int row = int(tile.x) * 32, head = int(tile.y), batch = int(tile.z); \
    const int pitch = p.mode ? depth : 3 * p.d; \
    const int start = p.mode ? (batch * p.heads + head) * p.seq * depth \
                             : batch * p.seq * pitch + head * depth; \
    const int plane = p.mode ? p.rows * p.d : p.d; \
    threadgroup VisionFlashScratch<64, false> scratch; \
    vision_flash_m4<depth>(qkv + start + row * pitch, qkv + start + plane, qkv + start + 2 * plane, \
                    out + (batch * p.seq + row) * p.d + head * depth, min(32, p.seq - row), \
                    p.seq, pitch, p.d, tid, scratch); \
}
VGGT_FLASH_M4(16)
VGGT_FLASH_M4(32)
VGGT_FLASH_M4(64)
VGGT_FLASH_M4(96)
VGGT_FLASH_M4(128)
#undef VGGT_FLASH_M4
#endif

KERNEL vggt_layer_scale(GPU const half* delta ARG(0), GPU const float* scale ARG(1),
                        GPU half* residual ARG(2), PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    float4 v = load_half4(residual, i), d = load_half4(delta, i);
    float4 g = reinterpret_cast<device const float4*>(scale)[i % p.d / 4];
    store_half4(residual, i, v + d * g);
}

KERNEL vggt_concat(GPU const half* frame ARG(0), GPU const half* other ARG(1),
                   GPU half* out ARG(2), PARAMS ITEM) {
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

KERNEL vggt_pose_input(GPU const float* empty ARG(0), GPU const float* raw ARG(1),
                       GPU half* out ARG(2), PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i < p.work) out[i] = half(p.mode ? raw[i] : empty[i % 9]);
}

KERNEL vggt_silu(GPU half* x ARG(0), PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    float4 v = load_half4(x, i);
    store_half4(x, i, v / (1.0f + exp(-v)));
}

KERNEL vggt_modulate(GPU const half* base ARG(0), GPU const half* norm ARG(1),
                     GPU const half* planes ARG(2), GPU half* out ARG(3), PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    int j = i / p.d * (3 * p.d) + i % p.d;
    float4 b = load_half4(base, i), n = load_half4(norm, i);
    float4 shift = load_half4(planes, j), gain = load_half4(planes, j + p.d);
    float4 gate = load_half4(planes, j + 2 * p.d);
    store_half4(out, i, b + gate * (n * (1.0f + gain) + shift));
}

KERNEL vggt_pose_output(GPU const float* raw ARG(0), GPU float* out ARG(1), PARAMS ITEM) {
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

KERNEL vggt_position(GPU half* x ARG(0), PARAMS ITEM) {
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

KERNEL vggt_shuffle(GPU const half* tiles ARG(0), GPU half* out ARG(1), PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    int c = i % p.d, y = i / p.d / p.w, x = i / p.d % p.w;
    int root = y / p.stride * p.ow + x / p.stride;
    int sub = y % p.stride * p.stride + x % p.stride;
    out[i] = tiles[(root * p.stride * p.stride + sub) * p.d + c];
}

KERNEL vggt_add(GPU const half* src ARG(0), GPU half* out ARG(1), PARAMS ITEM) {
    int i = p.base + int(gpu_index) * 4;
    if (i >= p.work) return;
    store_half4(out, i, load_half4(src, i) + load_half4(out, i));
}

KERNEL vggt_resize(GPU const half* src ARG(0), GPU half* out ARG(1), PARAMS ITEM) {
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
    float4 v = (1.0f - dy) * ((1.0f - dx) * ul + dx * ur) + dy * ((1.0f - dx) * ll + dx * lr);
    store_half4(out, i, v);
}

FN float positive_expm1(float x) {
    return x < 1e-3f ? x * (1.0f + x * (0.5f + x / 6.0f)) : exp(x) - 1.0f;
}

KERNEL vggt_dense_output(GPU const float* x ARG(0), GPU float* pred ARG(1),
                         GPU float* conf ARG(2), PARAMS ITEM) {
    int i = p.base + int(gpu_index);
    if (i >= p.work) return;
    for (int c = 0; c < p.d - 1; ++c) {
        float v = x[i * p.d + c];
        pred[i * (p.d - 1) + c] = p.d == 2 ? exp(v) : copysign(positive_expm1(fabs(v)), v);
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

// Epilogue IDs match tf_vggt_forward.h.
FN void store_result(GPU Byte* out, int i, float y, int mode) {
    if (mode == 3 || mode == 5) {
        GPU float* ptr = reinterpret_cast<GPU float*>(out);
        ptr[i] = mode == 5 ? ptr[i] + y : y;
    } else {
        GPU half* ptr = reinterpret_cast<GPU half*>(out);
        if (mode == 1) y = gelu(y);
        if (mode == 2) y = max(y, 0.0f);
        // Only the second convolution of a DPT residual unit uses this mode. The unit's
        // first ReLU is in place upstream, so the skip is rectified too.
        if (mode == 4) y += max(float(ptr[i]), 0.0f);
        ptr[i] = half(y);
    }
}

// Metal 3 tiled GEMM with FP32 accumulators and the same epilogues as Metal 4.
KERNEL vggt_gemm(GPU const half* a ARG(0), GPU const half* b ARG(1),
                 GPU const float* bias ARG(2), GPU Byte* out ARG(3), PARAMS GROUP) {
    constexpr int tm = 16, tn = 32, tk = 16, pitch = 24;
    int tiles_n = (p.d + tn - 1) / tn;
    int m = int(gpu_group) / tiles_n * tm, n = int(gpu_group) % tiles_n * tn;
    int simd = int(gpu_thread) / 32, lane = int(gpu_thread) & 31;
    int mi = simd / 2 * 8, ni = (simd & 1) * 16;
    LOCAL half aa[tm * pitch], bb[tn * pitch];
    LOCAL float product[4 * 64];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = acc0;
    for (int k = 0; k < p.k; k += tk) {
        for (int i = int(gpu_thread); i < tm * tk; i += 128) {
            int r = m + i / tk, c = k + i % tk;
            aa[i / tk * pitch + i % tk] = (r < p.rows && c < p.k) ? a[r * p.k + c] : half(0);
        }
        for (int i = int(gpu_thread); i < tn * tk; i += 128) {
            int r = n + i / tk, c = k + i % tk;
            bb[i / tk * pitch + i % tk] = (r < p.d && c < p.k) ? b[r * p.k + c] : half(0);
        }
        SYNC;
        for (int j = 0; j < tk; j += 8) {
            simdgroup_half8x8 lhs, rhs0, rhs1;
            simdgroup_load(lhs, aa + mi * pitch + j, pitch);
            simdgroup_load(rhs0, bb + ni * pitch + j, pitch, 0, true);
            simdgroup_load(rhs1, bb + (ni + 8) * pitch + j, pitch, 0, true);
            simdgroup_multiply_accumulate(acc0, lhs, rhs0, acc0);
            simdgroup_multiply_accumulate(acc1, lhs, rhs1, acc1);
        }
        SYNC;
    }
    LOCAL float* tile = product + simd * 64;
    for (int j = 0; j < 2; ++j) {
        simdgroup_store(j == 0 ? acc0 : acc1, tile, 8);
        WARP_SYNC;
        for (int i = lane; i < 64; i += 32) {
            int r = m + mi + i / 8, c = n + ni + j * 8 + i % 8;
            if (r < p.rows && c < p.d)
                store_result(out, r * p.d + c, tile[i] + (p.first ? bias[c] : 0.0f), p.mode);
        }
        WARP_SYNC;
    }
}

kernel void vggt_winograd_gemm(device const half* a ARG(0), device const half* b ARG(1),
                                device float* out ARG(2), PARAMS,
                                uint3 tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]]) {
    const int row = int(tile.y) * 16 + int(simd / 2) * 8;
    const int col = int(tile.x) * 16 + int(simd % 2) * 8;
    const bool used = row < p.rows && col < p.heads;
    const int point = tile.z, k = p.d, n = p.heads;
    a += point * p.rows * k + row * k;
    b += point * n * k + col * k;
    out += point * p.rows * n + row * n + col;
    threadgroup half tail[4][64];
    threadgroup float result[4][64];
    const int lane = int(tid) % 32;
    const bool full = int(tile.y) * 16 + 16 <= p.rows;
    auto sum = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (int i = 0; i < k; i += 8) {
        simdgroup_half8x8 lhs, rhs;
        if (full) {
            if (!used) continue;
            simdgroup_load(lhs, a + i, k);
        } else {
            for (int j = lane; j < 64; j += 32)
                tail[simd][j] = used && row + j / 8 < p.rows ? a[j / 8 * k + i + j % 8] : half(0);
            WARP_SYNC;
            simdgroup_load(lhs, tail[simd], 8);
            WARP_SYNC;
            if (!used) continue;
        }
        simdgroup_load(rhs, b + i, k, 0, true);
        simdgroup_multiply_accumulate(sum, lhs, rhs, sum);
    }
    if (full) {
        if (used) simdgroup_store(sum, out, n);
    } else {
        simdgroup_store(sum, result[simd], 8);
        WARP_SYNC;
        for (int j = lane; used && j < min(8, p.rows - row) * 8; j += 32)
            out[j / 8 * n + j % 8] = result[simd][j];
    }
}

#if __METAL_VERSION__ >= 400 && !defined(TF_DISABLE_VISION_M4)
kernel void vggt_winograd_gemm_m4(device half* a ARG(0), device half* b ARG(1),
                                   device float* out ARG(2), PARAMS,
                                   uint3 tile [[threadgroup_position_in_grid]]) {
    constexpr int M = 64, N = 64;
    constexpr auto desc = matmul2d_descriptor(M, N, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<8>> op;
    using Input = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    const int point = tile.z, m = p.rows, n = p.heads, k = p.d;
    auto lhs = Input(a + point * m * k, dextents<int32_t, 2>(k, m)).slice(0, tile.y * M);
    auto rhs = Input(b + point * n * k, dextents<int32_t, 2>(k, n)).slice(0, tile.x * N);
    auto dst = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out + point * m * n, dextents<int32_t, 2>(n, m)).slice(tile.x * N, tile.y * M);
    auto acc = op.get_destination_cooperative_tensor<decltype(lhs), decltype(rhs), float>();
    op.run(lhs, rhs, acc);
    acc.store(dst);
}
#endif
