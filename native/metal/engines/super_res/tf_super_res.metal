// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct ConvParams {
    int iw, ih, ic, is, oc, os, oo, ker, up, start, rows, k, n, act;
};
struct PointParams { int rows, channels, stride, mode, offset, a_stride, b_stride; };
struct ImageParams {
    int iw, ih, tx, ty, tw, th, cx, cy, cw, ch, ow, net, unshuffle, scale, is_float;
    float factor, mean_r, mean_g, mean_b;
};

inline float activate(float x, int act) {
    if (act == 1) return x / (1.0f + exp(-x));
    if (act == 2) return x < 0 ? 0.2f * x : x;
    return x;
}

kernel void sr_prepare(device const uchar* raw [[buffer(0)]], device half* out [[buffer(1)]],
                       constant ImageParams& p [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    int u = p.unshuffle;
    int stride = u == 1 ? 8 : 16;
    int c = int(id % stride), row = int(id / stride);
    if (row >= p.tw * p.th) return;
    if (c >= 3 * u * u) {
        out[id] = 0;
        return;
    }
    int x = (p.tx + row % p.tw) * u + c % u;
    int y = (p.ty + row / p.tw) * u + c / u % u;
    if (x >= p.iw) x = max(0, p.iw - 2);
    if (y >= p.ih) y = max(0, p.ih - 2);
    int rgb = c / (u * u);
    int idx = (y * p.iw + x) * 3 + rgb;
    float value = p.is_float ? reinterpret_cast<device const float*>(raw)[idx]
                             : float(raw[idx]) * (1.0f / 255.0f);
    float mean = rgb == 0 ? p.mean_r : (rgb == 1 ? p.mean_g : p.mean_b);
    out[id] = half((value - mean) * p.factor);
}

kernel void sr_pack(device const half* in [[buffer(0)]], device uchar* raw [[buffer(1)]],
                    constant ImageParams& p [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    if (id >= uint(p.cw * p.ch * 3)) return;
    int rgb = int(id % 3);
    int x = p.cx + int(id / 3) % p.cw;
    int y = p.cy + int(id / 3) / p.cw;
    int lx = x - p.tx * p.net, ly = y - p.ty * p.net;
    int source;
    if (p.unshuffle == 0) { // SPAN channels are in RGB-major PixelShuffle order.
        int s = p.scale;
        source = ((ly / s) * p.tw + lx / s) * ((3 * s * s + 7) & ~7)
                 + rgb * s * s + (ly % s) * s + lx % s;
    } else {
        source = (ly * p.tw * p.net + lx) * 8 + rgb;
    }
    float value = float(in[source]);
    if (p.is_float != 2) value = saturate(value);
    int dst = (y * p.ow + x) * 3 + rgb;
    if (p.is_float) reinterpret_cast<device float*>(raw)[dst] = value;
    else raw[dst] = uchar(floor(value * 255.0f + 0.5f));
}

kernel void sr_point(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]],
                     device const half* c [[buffer(2)]], device const half* d [[buffer(3)]],
                     device half* out [[buffer(4)]], constant PointParams& p [[buffer(5)]],
                     uint id [[thread_position_in_grid]]) {
    if (p.mode == 4) {
        int row = int(id / p.offset), col = int(id % p.offset);
        if (row >= p.rows) return;
        if (col >= 4 * p.channels) {
            out[id] = 0;
        } else {
            int idx = row * p.stride + col % p.channels;
            int part = col / p.channels;
            out[id] = part == 0 ? a[idx] : part == 1 ? b[idx] : part == 2 ? c[idx] : d[idx];
        }
        return;
    }
    if (id >= uint(p.rows * (p.stride / 4))) return;
    int row = int(id) / (p.stride / 4), col = int(id) % (p.stride / 4);
    half4 src = reinterpret_cast<device const half4*>(a)[row * (p.a_stride / 4) + col];
    if (p.mode != 0) {
        float4 x = float4(src);
        float4 y = float4(reinterpret_cast<device const half4*>(b)[row * (p.b_stride / 4) + col]);
        src = half4(p.mode == 2 ? fma(float4(0.2f), x, y) : x + y);
    }
    reinterpret_cast<device half4*>(out)[row * (p.offset / 4) + col] = src;
}

kernel void sr_columns(device const half* src [[buffer(0)]], device half* col [[buffer(1)]],
                       constant ConvParams& p [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    int linear = int(id) * 8;
    int r = linear / p.k, k = linear % p.k;
    if (r >= p.rows) return;
    int ow = p.iw * p.up;
    int x = (r + p.start) % ow, y = (r + p.start) / ow;

    if (p.ic % 8 == 0) {
        int sx = x + (k / p.ic) % 3 - 1, sy = y + (k / p.ic) / 3 - 1;
        uint4 samples(0);
        if (sx >= 0 && sx < ow && sy >= 0 && sy < p.ih * p.up) {
            int addr = (p.up == 1 ? sy * p.iw + sx : (sy / 2) * p.iw + sx / 2) * p.is + k % p.ic;
            samples = *reinterpret_cast<device const uint4*>(src + addr);
        }
        *reinterpret_cast<device uint4*>(col + linear) = samples;
        return;
    }

    for (int i = 0; i < 8; ++i) {
        int j = k + i;
        int tap = j / p.ic;
        int sx = x + tap % 3 - 1, sy = y + tap / 3 - 1;
        col[linear + i] = tap < 9 && sx >= 0 && sx < ow && sy >= 0 && sy < p.ih * p.up
            ? src[(p.up == 1 ? sy * p.iw + sx : (sy / 2) * p.iw + sx / 2) * p.is + j % p.ic] : half(0);
    }
}

inline half finish(float x, device const half* skip, int to, int act) {
    if (act >= 3) {
        x = float(half(x));
        const float base = float(skip[to]);
        x = act == 3 ? (x + base) * (1.0f / (1.0f + exp(-x)) - 0.5f)
                     : fma(0.2f, x, base);
    }
    return half(activate(x, act));
}

kernel void sr_epilogue(device const float* accum [[buffer(0)]], device const half* skip [[buffer(1)]],
                        device half* out [[buffer(2)]], constant ConvParams& p [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    const int channels = p.oo || p.os != p.n ? p.oc : p.n;
    if (id >= uint(p.rows * channels)) return;
    int row = int(id) / channels, c = int(id) % channels;
    int to = (p.start + row) * p.os + p.oo + c;
    out[to] = finish(accum[row * p.n + c], skip, to, p.act);
}

// Four SIMD groups own a 32x32 output tile. Direct convolution substitutes
// strided image loads for the GEMM input loads and shares the same epilogue.
template<bool Direct, bool Paired>
void sr_multiply(device const half* a, device const half* b, device const float* bias,
                 device half* out, constant ConvParams& p, device const half* skip,
                 uint2 group, uint tid, uint simd, uint lane,
                 threadgroup half* at, threadgroup half* bt, threadgroup float* tiles) {
    int m = int(group.y) * 32, n = int(group.x) * 32;
    // One 8x8 output matrix per SIMD group in the interior of a row.
    // The branch is uniform over the threadgroup. Border and partial
    // groups take the original masked convolution below.
    const int row0 = p.start + m;
    const int col0 = row0 % p.iw, y0 = row0 / p.iw;
    if (Paired && p.ker == 3 && p.up == 1 && p.ic == 64 && p.is == 64 &&
        p.oc == 3 && p.n == 8 && p.os == 8 && p.oo == 0 && p.act == 0 &&
        m + 32 <= p.rows && col0 > 0 && col0 + 32 < p.iw && y0 > 0 && y0 + 1 < p.ih) {
        const int pix = row0 + int(simd) * 8;

        const int even = y0 & ~1;
        if ((p.iw & 31) == 0 && p.start % (p.iw*2) == 0 &&
            p.rows % (p.iw*2) == 0 && even > 0 && even+2 < p.ih) {
            if (y0 != even) return;
            simdgroup_float8x8 both = make_filled_simdgroup_matrix<float,8,8>(0);
            for (int t = 0; t < 12; ++t) {
                const int src = pix + (t/3 - 1)*p.iw + (t%3 - 1);
                for (int k = 0; k < 64; k += 8) {
                    simdgroup_half8x8 lhs, rhs;
                    simdgroup_load(lhs, a + src*64 + k, 64);
                    simdgroup_load(rhs, b + 8*576 + t*64 + k, 768, 0, true);
                    simdgroup_multiply_accumulate(both, lhs, rhs, both);
                }
            }
            threadgroup float* v = tiles + simd*64;
            simdgroup_store(both, v, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int i = int(lane)*2;
            const int dst = (pix + i/8 + ((i/4)&1)*p.iw)*8 + i%4;
            out[dst] = half(v[i] + bias[i%4]);
            out[dst+1] = half(v[i+1] + bias[i%4+1]);
            return;
        }
        simdgroup_float8x8 rgb = make_filled_simdgroup_matrix<float,8,8>(0);
        for (int tap = 0; tap < 9; ++tap) {
            const int src = pix + (tap / 3 - 1) * p.iw + (tap % 3 - 1);
            for (int k = 0; k < 64; k += 8) {
                simdgroup_half8x8 lhs, rhs;
                simdgroup_load(lhs, a + src * 64 + k, 64);
                simdgroup_load(rhs, b + tap * 64 + k, 576, 0, true);
                simdgroup_multiply_accumulate(rgb, lhs, rhs, rgb);
            }
        }
        threadgroup float* tile = tiles + simd * 64;
        simdgroup_store(rgb, tile, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int i = int(lane) * 2;
        out[pix*8+i] = half(tile[i] + bias[i%8]);
        out[pix*8+i+1] = half(tile[i+1] + bias[(i+1)%8]);
        return;
    }
    int sm = int(simd / 2) * 16, sn = int(simd % 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);

    const int row = p.start + m + int(tid / 2);
    const int ow = p.iw * p.up;
    const int x = row % ow, y = row / ow;
    for (int k = 0; k < p.k; k += 16) {
        if (tid < 64) {
            int r = int(tid / 2), v = int(tid % 2) * 8;
            uint4 av(0), bv(0);
            if (k + v < p.k && m + r < p.rows) {
                if (Direct) {
                    const int tap = k / p.ic;
                    int sx = x + tap % 3 - 1, sy = y + tap / 3 - 1;
                    if (sx >= 0 && sx < ow && sy >= 0 && sy < p.ih * p.up) {
                        const int pix = p.up == 1 ? sy * p.iw + sx : (sy / 2) * p.iw + sx / 2;
                        av = *reinterpret_cast<device const uint4*>(a + pix * p.is + k % p.ic + v);
                    }
                } else {
                    av = *reinterpret_cast<device const uint4*>(a + (m + r) * p.k + k + v);
                }
            }
            if (k + v < p.k && n + r < p.n)
                bv = *reinterpret_cast<device const uint4*>(b + (n + r) * p.k + k + v);
            *reinterpret_cast<threadgroup uint4*>(at + r * 16 + v) = av;
            *reinterpret_cast<threadgroup uint4*>(bt + r * 16 + v) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int z = 0; z < 16; z += 8) {
            simdgroup_half8x8 aa[2], bb[2];
            for (int i = 0; i < 2; ++i) {
                simdgroup_load(aa[i], at + (sm + i * 8) * 16 + z, 16);
                simdgroup_load(bb[i], bt + (sn + i * 8) * 16 + z, 16, 0, true);
            }
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], aa[i], bb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* tile = tiles + simd * 64;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], tile, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int r = m + sm + i * 8 + int(lane / 4);
            int col = n + sn + j * 8 + int(lane % 4) * 2;
            if (r < p.rows && col < p.n) {
                int dst = (p.start + r) * p.os + p.oo + col;
                for (int v = 0; v < 2; ++v) {
                    if (col + v < p.oc || (p.oo == 0 && p.os == p.n))
                        out[dst + v] = finish(tile[lane * 2 + v] + bias[col + v], skip, dst + v, p.act);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define SR_MULTIPLY_KERNEL(name, direct, paired) \
kernel void name(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], \
                 device const float* bias [[buffer(2)]], device half* out [[buffer(3)]], \
                 constant ConvParams& p [[buffer(4)]], device const half* skip [[buffer(5)]], \
                 uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup half at[32 * 16], bt[32 * 16]; \
    threadgroup float tiles[4 * 64]; \
    sr_multiply<direct, paired>(a, b, bias, out, p, skip, group, tid, simd, lane, at, bt, tiles); \
}
SR_MULTIPLY_KERNEL(sr_gemm, false, false)
SR_MULTIPLY_KERNEL(sr_direct, true, false)
SR_MULTIPLY_KERNEL(sr80_rgb, true, true)
#undef SR_MULTIPLY_KERNEL

struct WinogradParams {
    ConvParams conv;
    int start, rows, stride, first, tile;
};

template<int channels>
void winograd_tile(device const half4* src, device half4* transformed,
                   constant WinogradParams& p, uint id) {
    const ConvParams c = p.conv;
    const int vectors = channels ? channels / 4 : (c.ic - p.first) / 4;
    const int tile = int(id) / vectors;
    if (tile >= p.rows) return;
    const int channel = int(id) % vectors + p.first / 4;
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    const int linear = tile + p.start;
    const bool power_of_two = (tiles_w & (tiles_w - 1)) == 0;
    const int x = 2 * (power_of_two ? (linear & (tiles_w - 1)) : linear % tiles_w) - 1;
    const int y = 2 * (power_of_two ? (linear >> ctz(uint(tiles_w))) : linear / tiles_w) - 1;
    const int stride = channels ? channels / 4 : c.is / 4;
    const bool interior = c.up == 1 && x >= 0 && x + 3 < width && y >= 0 && y + 3 < height;

    float4 v[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 d[4];
        if (interior) {
            device const half4* row = src + ((y + j) * c.iw + x) * stride + channel;
            #pragma unroll
            for (int i = 0; i < 4; ++i) d[i] = float4(row[i * stride]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int sx = x + i, sy = y + j;
                d[i] = uint(sx) < uint(width) && uint(sy) < uint(height)
                    ? float4(src[((sy >> (c.up - 1)) * c.iw + (sx >> (c.up - 1))) * stride + channel])
                    : float4(0);
            }
        }
        v[j][0] = d[0] - d[2];
        v[j][1] = d[1] + d[2];
        v[j][2] = d[2] - d[1];
        v[j][3] = d[1] - d[3];
    }
    const int plane = p.rows * (p.stride / 4);
    device half4* dst = transformed + tile * (p.stride / 4) + channel;
    for (int i = 0; i < 4; ++i) {
        dst[(0 + i) * plane] = half4(v[0][i] - v[2][i]);
        dst[(4 + i) * plane] = half4(v[1][i] + v[2][i]);
        dst[(8 + i) * plane] = half4(v[2][i] - v[1][i]);
        dst[(12 + i) * plane] = half4(v[1][i] - v[3][i]);
    }
}

#define SR_WINOGRAD_INPUT(name, channels) \
kernel void name(device const half4* src [[buffer(0)]], device half4* dst [[buffer(1)]], \
                 constant WinogradParams& p [[buffer(2)]], uint id [[thread_position_in_grid]]) { \
    winograd_tile<channels>(src, dst, p, id); \
}
SR_WINOGRAD_INPUT(sr_winograd_input, 0)
SR_WINOGRAD_INPUT(sr_winograd_input48, 48)
#undef SR_WINOGRAD_INPUT

kernel void sr_winograd_matrix(device const half* a [[buffer(0)]],
                               device const half* b [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant WinogradParams& p [[buffer(3)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]]) {
    const int m = int(group.y) * 32 + int(simd) * 8;
    const int n = int(group.x) * 16;
    const int k = p.conv.ic, cols = p.conv.n;
    a += group.z * p.rows * p.stride;
    b += group.z * cols * k;
    out += group.z * p.rows * cols;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0);
    simdgroup_float8x8 acc1 = acc0;
    simdgroup_half8x8 aa, b0, b1;
    if (m >= p.rows) return;
    for (int i = 0; i < k; i += 8) {
        simdgroup_load(aa, a + m * p.stride + i, p.stride);
        simdgroup_load(b0, b + n * k + i, k, 0, true);
        simdgroup_multiply_accumulate(acc0, aa, b0, acc0);
        if (n + 8 < cols) {
            simdgroup_load(b1, b + (n + 8) * k + i, k, 0, true);
            simdgroup_multiply_accumulate(acc1, aa, b1, acc1);
        }
    }
    simdgroup_store(acc0, out + m * cols + n, cols);
    if (n + 8 < cols) simdgroup_store(acc1, out + m * cols + n + 8, cols);
}

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template<int tn>
kernel void sr_winograd_fused_m4(device const half* a [[buffer(0)]],
                                 device const half* b [[buffer(1)]],
                                 device const float* bias [[buffer(2)]],
                                 device half* out [[buffer(3)]],
                                 device const half* skip [[buffer(4)]],
                                 constant WinogradParams& p [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int tm = 32, groups = 4;
    constexpr int elements = tm * ((tn + 31) & ~31) / (32 * groups);
    const int m = int(group.y) * tm, n = int(group.x) * tn;
    const ConvParams c = p.conv;
    const int k = c.ic, cols = c.n;
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    constexpr auto desc = matmul2d_descriptor(tm, tn, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<groups>> op;

    auto input_at = [&](int point) {
        return tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            (device half*)a + point * p.rows * p.stride, dextents<int32_t, 2>(k, p.rows),
            array<int32_t, 2>{1, p.stride}).slice(0, m);
    };
    auto input0 = input_at(0);
    auto weight0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        (device half*)b, dextents<int32_t, 2>(k, cols)).slice(0, n);
    auto acc = op.template get_destination_cooperative_tensor<decltype(input0), decltype(weight0), float>();
    float4 spatial[elements];
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) spatial[i] = 0;

    for (int y = 0; y < 4; ++y) {
        float2 horizontal[elements];
        #pragma unroll
        for (int i = 0; i < acc.get_capacity(); ++i) horizontal[i] = 0;
        #pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int point = 4 * y + x;
            auto input = input_at(point);
            auto weight = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                (device half*)b + point * cols * k, dextents<int32_t, 2>(k, cols)).slice(0, n);
            op.run(input, weight, acc);
            #pragma unroll
            for (int i = 0; i < acc.get_capacity(); ++i) {
                if (x != 3) horizontal[i][0] += acc[i];
                if (x != 0) horizontal[i][1] += x == 1 ? acc[i] : -acc[i];
                acc[i] = 0;
            }
        }
        #pragma unroll
        for (int i = 0; i < acc.get_capacity(); ++i) {
            if (y != 3) spatial[i].xy += horizontal[i];
            if (y != 0) spatial[i].zw += y == 1 ? horizontal[i] : -horizontal[i];
        }
    }

    const int limit = c.oo || c.os != cols ? c.oc : cols;
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto coord = acc.get_multidimensional_index(i);
        const int row = m + coord[1], channel = n + coord[0];
        if (row >= p.rows || channel >= limit) continue;
        const int x = 2 * ((row + p.start) % tiles_w), y = 2 * ((row + p.start) / tiles_w);
        const float h = bias[channel];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (y + j >= height) continue;
            const int dst = ((y + j) * width + x) * c.os + c.oo + channel;
            out[dst] = finish(spatial[i][2 * j] + h, skip, dst, c.act);
            if (x + 1 < width)
                out[dst + c.os] = finish(spatial[i][2 * j + 1] + h, skip, dst + c.os, c.act);
        }
    }
}

#define SR_WINOGRAD_FUSED(name, tn) \
template [[host_name(#name)]] kernel void sr_winograd_fused_m4<tn>( \
    device const half*, device const half*, device const float*, device half*, device const half*, \
    constant WinogradParams&, uint2);
SR_WINOGRAD_FUSED(sr_winograd_fused_m4_32x32, 32)
SR_WINOGRAD_FUSED(sr_winograd_fused_m4_32x48, 48)
#undef SR_WINOGRAD_FUSED

kernel void sr_span_projection_m4(device half* a [[buffer(0)]], device half* b [[buffer(1)]],
                                   device half* c [[buffer(2)]], device half* d [[buffer(3)]],
                                   device half* weights [[buffer(4)]],
                                   device const float* bias [[buffer(5)]],
                                   device half* output [[buffer(6)]],
                                   constant ConvParams& p [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]]) {
    constexpr int tm = 32, tn = 48;
    const int m = int(group) * tm, rows = p.iw * p.ih;
    constexpr auto desc = matmul2d_descriptor(tm, tn, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    using Tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    device half* sources[] = {a, b, c, d};
    auto input0 = Tensor(a, dextents<int32_t, 2>(tn, rows)).slice(0, m);
    auto weight0 = Tensor(weights, dextents<int32_t, 2>(tn, tn), array<int32_t, 2>{1, 4 * tn});
    auto acc = op.get_destination_cooperative_tensor<decltype(input0), decltype(weight0), float>();
    float sum[32];
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) sum[i] = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto input = Tensor(sources[j], dextents<int32_t, 2>(tn, rows)).slice(0, m);
        auto weight = Tensor(weights + j * tn, dextents<int32_t, 2>(tn, tn), array<int32_t, 2>{1, 4 * tn});
        op.run(input, weight, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) sum[i] += acc[i];
    }
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto coord = acc.get_multidimensional_index(i);
        const int row = m + coord[1], channel = coord[0];
        if (row < rows && channel < tn) output[row * tn + channel] = half(sum[i] + bias[channel]);
    }
}
#endif

kernel void sr_winograd_output(device const float* transformed [[buffer(0)]],
                               device const float* bias [[buffer(1)]],
                               device half* out [[buffer(2)]],
                               device const half* skip [[buffer(3)]],
                               constant WinogradParams& p [[buffer(4)]],
                               uint id [[thread_position_in_grid]]) {
    const ConvParams c = p.conv;
    const int channels = c.oo || c.os != c.n ? c.oc : c.n;
    const int tile = int(id) / channels;
    if (tile >= p.rows) return;
    const int channel = int(id) % channels;
    const int plane = p.rows * c.n;
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    const int x = 2 * ((tile + p.start) % tiles_w), y = 2 * ((tile + p.start) / tiles_w);
    device const float* src = transformed + tile * c.n + channel;
    float a[2][4];
    for (int i = 0; i < 4; ++i) {
        float m0 = src[(0 + i) * plane], m1 = src[(4 + i) * plane];
        float m2 = src[(8 + i) * plane], m3 = src[(12 + i) * plane];
        a[0][i] = m0 + m1 + m2;
        a[1][i] = m1 - m2 - m3;
    }
    const float b = bias[channel];
    for (int j = 0; j < 2; ++j) {
        if (y + j >= height) continue;
        const int dst = ((y + j) * width + x) * c.os + c.oo + channel;
        out[dst] = finish(a[j][0] + a[j][1] + a[j][2] + b, skip, dst, c.act);
        if (x + 1 < width)
            out[dst + c.os] = finish(a[j][1] - a[j][2] - a[j][3] + b, skip, dst + c.os, c.act);
    }
}

// Scaled B^T. The reciprocal diagonal is packed into G on the host.
template<typename V>
void winograd4_bt(thread const V (&d)[6], thread V (&v)[6]) {
    const V even = d[4] - d[2], odd = V(2.f) * (d[3] - d[1]);
    v[0] = (d[0] - d[2]) + V(.25f) * even;
    v[1] = V(.25f) * (d[4] + d[3]) - (d[1] + d[2]);
    v[2] = V(.25f) * (d[4] - d[3]) + (d[1] - d[2]);
    v[3] = V(.5f) * (even + odd);
    v[4] = V(.5f) * (even - odd);
    v[5] = (d[1] - d[3]) + V(.25f) * (d[5] - d[3]);
}

template<int fixed_channels, typename V>
kernel void sr_winograd4_input(device const half4* src [[buffer(0)]],
                               device half4* transformed [[buffer(1)]],
                               constant WinogradParams& p [[buffer(2)]],
                               uint id [[thread_position_in_grid]]) {
    const ConvParams c = p.conv;
    const int channels = fixed_channels ? fixed_channels / 4 : (c.ic - p.first) / 4, tile = int(id) / channels;
    if (tile >= p.rows) return;
    const int channel = int(id) % channels + p.first / 4;
    const int width = c.iw * c.up, height = c.ih * c.up, tiles_w = (width + 3) / 4;
    const int x = 4 * ((tile + p.start) % tiles_w) - 1, y = 4 * ((tile + p.start) / tiles_w) - 1;
    const int stride = fixed_channels ? fixed_channels / 4 : c.is / 4;
    const bool interior = c.up == 1 && x >= 0 && x + 5 < width && y >= 0 && y + 5 < height;
    V v[6][6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        V d[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int sx = x + i, sy = y + j;
            d[i] = interior || (uint(sx) < uint(width) && uint(sy) < uint(height))
                ? V(src[((sy >> (c.up - 1)) * c.iw + (sx >> (c.up - 1))) * stride + channel])
                : V(0);
        }
        winograd4_bt(d, v[j]);
    }
    const int plane = p.rows * (p.stride / 4);
    device half4* dst = transformed + tile * (p.stride / 4) + channel;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const V d[6] = {v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]};
        V u[6];
        winograd4_bt(d, u);
        #pragma unroll
        for (int j = 0; j < 6; ++j) dst[(6 * j + i) * plane] = half4(u[j]);
    }
}

#define SR_WINOGRAD4_INPUT(name, channels, V) \
template [[host_name(#name)]] kernel void sr_winograd4_input<channels, V>( \
    device const half4*, device half4*, constant WinogradParams&, uint);
SR_WINOGRAD4_INPUT(sr_winograd4_input, 0, float4)
SR_WINOGRAD4_INPUT(sr_winograd4_input48, 48, float4)
SR_WINOGRAD4_INPUT(sr80_input, 0, half4)
#undef SR_WINOGRAD4_INPUT

template<typename V>
void winograd4_at(thread const V (&m)[6], thread V (&a)[4]) {
    const V sum12 = m[1] + m[2], sum34 = m[3] + m[4];
    const V diff12 = m[1] - m[2], diff34 = m[3] - m[4];
    a[0] = m[0] + sum12 + sum34;
    a[1] = diff12 + V(2.f) * diff34;
    a[2] = sum12 + V(4.f) * sum34;
    a[3] = diff12 + V(8.f) * diff34 + m[5];
}

template<typename T, int fixed_channels, typename V>
kernel void sr_winograd4_output(device const T* products [[buffer(0)]],
                                device const float4* bias [[buffer(1)]],
                                device half4* out [[buffer(2)]],
                                device const half* skip [[buffer(3)]],
                                constant WinogradParams& p [[buffer(4)]],
                                uint id [[thread_position_in_grid]]) {
    const ConvParams c = p.conv;
    const int channels = fixed_channels ? fixed_channels : (c.oo || c.os != c.n ? c.oc : c.n);
    const int tile = int(id) / (channels / 4), channel = int(id) % (channels / 4);
    if (tile >= p.rows) return;
    const int width = c.iw * c.up, height = c.ih * c.up, tiles_w = (width + 3) / 4;
    const int x = 4 * ((tile + p.start) % tiles_w), y = 4 * ((tile + p.start) / tiles_w);
    if (y >= height) return;
    device const T* src = products + tile * (c.n / 4) + channel;
    const int plane = p.rows * (c.n / 4);
    V a[4][6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        V m[6], v[4];
        #pragma unroll
        for (int j = 0; j < 6; ++j) m[j] = V(src[(j * 6 + i) * plane]);
        winograd4_at(m, v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j][i] = v[j];
    }
    const float4 b = bias[channel];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (y + j >= height) break;
        V v[4];
        winograd4_at(a[j], v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (x + i >= width) break;
            const int d = ((y + j) * width + x + i) * c.os + c.oo + channel * 4;
            const float4 z = float4(v[i]) + b;
            out[d / 4] = half4(finish(z[0], skip, d, c.act), finish(z[1], skip, d + 1, c.act),
                              finish(z[2], skip, d + 2, c.act), finish(z[3], skip, d + 3, c.act));
        }
    }
}

#define SR_WINOGRAD4_OUTPUT(name, T, channels, V) \
template [[host_name(#name)]] kernel void sr_winograd4_output<T, channels, V>( \
    device const T*, device const float4*, device half4*, device const half*, constant WinogradParams&, uint);
SR_WINOGRAD4_OUTPUT(sr_winograd4_output_float, float4, 0, float4)
SR_WINOGRAD4_OUTPUT(sr_winograd4_output_half, half4, 0, float4)
SR_WINOGRAD4_OUTPUT(sr_winograd4_output_half48, half4, 48, float4)
SR_WINOGRAD4_OUTPUT(sr80_output, half4, 0, half4)
#undef SR_WINOGRAD4_OUTPUT

#if __METAL_VERSION__ >= 400
template<int tm, int tn, int groups, int k>
inline void rrdb_product(device half* input, device half* weights,
                         device half* products, uint3 group) {
    constexpr int stride = 192, rows = 4096;
    constexpr auto shape = matmul2d_descriptor(tm, tn, k, false, true, false);
    matmul2d<shape, execution_simdgroups<groups>> op;
    using Tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    const int first = int(group.y) * tm;
    const int plane = int(group.z);
    auto a = Tensor(input + (plane * rows + first) * stride,
                    dextents<int32_t, 2>(k, tm), array<int32_t,2>{1, stride});
    auto b = Tensor(weights + plane * tn * k, dextents<int32_t, 2>(k, tn));
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, acc);
    device half* out = products + (plane * rows + first) * tn;
    #pragma unroll
    for (int i=0; i<acc.get_capacity(); ++i) {
        const auto coord = acc.get_multidimensional_index(i);
        out[coord[1]*tn + coord[0]] = half(acc[i]);
    }
}
template<int tm, int tn, int groups, bool StaticBody>
kernel void sr_winograd4_m4(device half* input [[buffer(0)]],
                            device half* weights [[buffer(1)]],
                            device half* products [[buffer(2)]],
                            constant WinogradParams& p [[buffer(3)]],
                            uint3 group [[threadgroup_position_in_grid]]) {
    const int m = int(group.y) * tm, n = int(group.x) * tn;
    const int k = p.conv.ic, cols = p.conv.n;
    if (StaticBody && p.rows == 4096 && p.stride == 192 && cols == tn && p.conv.up == 1) {
        if constexpr (tm == 32 && tn == 32 && groups == 4) {
            switch(k) {
                case 64: return rrdb_product<32,32,4,64>(input,weights,products,group);
                case 96: return rrdb_product<32,32,4,96>(input,weights,products,group);
                case 128: return rrdb_product<32,32,4,128>(input,weights,products,group);
                case 160: return rrdb_product<32,32,4,160>(input,weights,products,group);
            }
        }
        if constexpr (tm == 64 && tn == 64 && groups == 8) {
            if (k == 192) return rrdb_product<64,64,8,192>(input,weights,products,group);
        }
    }

    constexpr auto desc = matmul2d_descriptor(tm, tn, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<groups>> op;
    using Tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto a = Tensor(input + group.z * p.rows * p.stride, dextents<int32_t, 2>(k, p.rows),
                    array<int32_t, 2>{1, p.stride}).slice(0, m);
    auto b = Tensor(weights + group.z * cols * k, dextents<int32_t, 2>(k, cols)).slice(0, n);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, acc);
    device half* dst = products + group.z * p.rows * cols;
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int row = m + coord[1], channel = n + coord[0];
        if (row < p.rows && channel < cols) dst[row * cols + channel] = half(acc[i]);
    }
}

#define SR_WINOGRAD4_M4(name, tm, tn, groups, body) \
template [[host_name(#name)]] kernel void sr_winograd4_m4<tm, tn, groups, body>( \
    device half*, device half*, device half*, constant WinogradParams&, uint3);
SR_WINOGRAD4_M4(sr_winograd4_m4_32x32, 32, 32, 4, false)
SR_WINOGRAD4_M4(sr_winograd4_m4_32x64, 32, 64, 4, false)
SR_WINOGRAD4_M4(sr_winograd4_m4_64x64, 64, 64, 8, false)
SR_WINOGRAD4_M4(sr80_body32, 32, 32, 4, true)
SR_WINOGRAD4_M4(sr80_body64, 64, 64, 8, true)
#undef SR_WINOGRAD4_M4

// A 6-point window after nearest has the form [a,b,b,c,c,d], including
// the two exterior windows with a=0 or d=0. B^T row 2 is identically 0.
// Store original indices [0,1,3,4,5]. Apply the same rule on both axes.
inline void nearest_bt(thread const half4 (&d)[4], thread half4 (&v)[5]) {
    const half4 even = d[2] - d[1], odd = 2.h * even;
    v[0] = (d[0] - d[1]) + .25h * even;
    v[1] = .25h * (d[2] + d[2]) - (d[1] + d[1]);
    v[2] = .5h * (even + odd);
    v[3] = .5h * (even - odd);
    v[4] = (d[1] - d[2]) + .25h * (d[3] - d[2]);
}

kernel void sr_nearest_input(device const half4* src [[buffer(0)]],
                             device half4* dst [[buffer(1)]],
                             constant WinogradParams& p [[buffer(2)]],
                             uint id [[thread_position_in_grid]]) {
    const int tile = (int(id) / 16) + p.start;
    const int w = p.conv.iw;
    const int x = 2 * (tile % (w / 2)) - 1, y = 2 * (tile / (w / 2)) - 1;
    const int ch = int(id) % 16;
    half4 h[4][5];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        half4 row[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sx = x + i, sy = y + j;
            row[i] = uint(sx) < uint(w) && uint(sy) < uint(w)
                       ? src[(sy*w+sx)*16 + ch] : half4(0);
        }
        nearest_bt(row, h[j]);
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const half4 col[4] = {h[0][i], h[1][i], h[2][i], h[3][i]};
        half4 v[5];
        nearest_bt(col, v);
        #pragma unroll
        for (int j = 0; j < 5; ++j)
            dst[(j*5+i)*512*16 + id] = v[j];
    }
}

kernel void sr_nearest_m4(device half* input [[buffer(0)]],
                          device half* weights [[buffer(1)]],
                          device half* products [[buffer(2)]],
                          uint3 group [[threadgroup_position_in_grid]]) {
    const int z = int(group.z), x = z % 5, y = z / 5;
    const int wplane = (y + int(y >= 2))*6 + x + int(x >= 2);
    const int offset = (z * 512 + int(group.y) * 64) * 64;
    constexpr auto shape = matmul2d_descriptor(64, 64, 64, false, true, false);
    matmul2d<shape, execution_simdgroups<8>> op;
    using Tensor = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto a = Tensor(input + offset, dextents<int32_t, 2>(64, 64));
    auto b = Tensor(weights + wplane * 4096, dextents<int32_t, 2>(64, 64));
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, acc);
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        products[offset + coord[1] * 64 + coord[0]] = half(acc[i]);
    }
}

inline void nearest_at(thread const half4 (&m)[5], thread half4 (&a)[4]) {
    const half4 sum34 = m[2] + m[3], diff34 = m[2] - m[3];
    a[0] = m[0] + m[1] + sum34;
    a[1] = m[1] + 2.h * diff34;
    a[2] = m[1] + 4.h * sum34;
    a[3] = m[1] + 8.h * diff34 + m[4];
}

kernel void sr_nearest_output(device const half4* src [[buffer(0)]],
                              device const float4* bias [[buffer(1)]],
                              device half4* dst [[buffer(2)]],
                              constant WinogradParams& p [[buffer(3)]],
                              uint id [[thread_position_in_grid]]) {
    const int tile = (int(id) / 16) + p.start;
    const int w = p.conv.iw * 2;
    const int x = 4 * (tile % (w / 4)), y = 4 * (tile / (w / 4));
    const int ch = int(id) % 16;
    half4 a[4][5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        half4 m[5], v[4];
        #pragma unroll
        for (int j = 0; j < 5; ++j) m[j] = src[(j*5+i)*512*16 + id];
        nearest_at(m, v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j][i] = v[j];
    }
    const float4 b = bias[ch];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        half4 v[4];
        nearest_at(a[j], v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 z = float4(v[i]) + b;
            dst[((y+j)*w+x+i)*16 + ch] = half4(select(z, 0.2f*z, z < 0.f));
        }
    }
}
#endif
