// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include "tf_cuda_wmma.cuh"

struct ConvParams {
    int iw, ih, ic, is, oc, os, oo, ker, up, start, rows, k, n, act;
};
struct PointParams { int rows, channels, stride, mode, offset, a_stride, b_stride; };
struct ImageParams {
    int iw, ih, tx, ty, tw, th, cx, cy, cw, ch, ow, net, unshuffle, scale, is_float;
    float factor, mean_r, mean_g, mean_b;
};

__device__ float activate(float x, int act) {
    if (act == 1) return x / (1.0f + expf(-x));
    if (act == 2) return x < 0 ? 0.2f * x : x;
    return x;
}

extern "C" __global__ void sr_prepare(const unsigned char* raw, half* out,
                       ImageParams p) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    int u = p.unshuffle;
    int stride = u == 1 ? 8 : 16;
    int c = int(id % stride), row = int(id / stride);
    if (row >= p.tw * p.th) return;
    if (c >= 3 * u * u) {
        out[id] = __float2half(0);
        return;
    }
    int x = (p.tx + row % p.tw) * u + c % u;
    int y = (p.ty + row / p.tw) * u + c / u % u;
    if (x >= p.iw) x = p.iw > 1 ? p.iw - 2 : 0;
    if (y >= p.ih) y = p.ih > 1 ? p.ih - 2 : 0;
    int rgb = c / (u * u);
    int idx = (y * p.iw + x) * 3 + rgb;
    float value = p.is_float ? reinterpret_cast<const float*>(raw)[idx]
                             : float(raw[idx]) * (1.0f / 255.0f);
    float mean = rgb == 0 ? p.mean_r : (rgb == 1 ? p.mean_g : p.mean_b);
    out[id] = __float2half((value - mean) * p.factor);
}

extern "C" __global__ void sr_pack(const half* in, unsigned char* raw,
                    ImageParams p) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= unsigned(p.cw * p.ch * 3)) return;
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
    float value = __half2float(in[source]);
    if (p.is_float != 2) value = __saturatef(value);
    int dst = (y * p.ow + x) * 3 + rgb;
    if (p.is_float) reinterpret_cast<float*>(raw)[dst] = value;
    else raw[dst] = static_cast<unsigned char>(floorf(value * 255.0f + 0.5f));
}

extern "C" __global__ void sr_point(const half* a, const half* b,
                     const half* c, const half* d,
                     half* out, PointParams p) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (p.mode == 4) {
        int row = int(id / p.offset), col = int(id % p.offset);
        if (row >= p.rows) return;
        if (col >= 4 * p.channels) {
            out[id] = __float2half(0);
        } else {
            int idx = row * p.stride + col % p.channels;
            int part = col / p.channels;
            out[id] = part == 0 ? a[idx] : part == 1 ? b[idx] : part == 2 ? c[idx] : d[idx];
        }
        return;
    }
    if (id >= unsigned(p.rows * (p.stride / 2))) return;
    int row = int(id) / (p.stride / 2), col = int(id) % (p.stride / 2);
    half2 src = reinterpret_cast<const half2*>(a)[row * (p.a_stride / 2) + col];
    if (p.mode != 0) {
        float2 x = __half22float2(src);
        float2 y = __half22float2(reinterpret_cast<const half2*>(b)[row * (p.b_stride / 2) + col]);
        src = p.mode == 2 ? __floats2half2_rn(fmaf(0.2f, x.x, y.x), fmaf(0.2f, x.y, y.y))
                          : __floats2half2_rn(x.x + y.x, x.y + y.y);
    }
    reinterpret_cast<half2*>(out)[row * (p.offset / 2) + col] = src;
}

extern "C" __global__ void sr_columns(const half* src, half* col,
                       ConvParams p) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    int linear = int(id) * 8;
    int r = linear / p.k, k = linear % p.k;
    if (r >= p.rows) return;
    int ow = p.iw * p.up;
    int x = (r + p.start) % ow, y = (r + p.start) / ow;

    if (p.ic % 8 == 0) {
        int sx = x + (k / p.ic) % 3 - 1, sy = y + (k / p.ic) / 3 - 1;
        uint4 samples = make_uint4(0, 0, 0, 0);
        if (sx >= 0 && sx < ow && sy >= 0 && sy < p.ih * p.up) {
            int addr = (p.up == 1 ? sy * p.iw + sx : (sy / 2) * p.iw + sx / 2) * p.is + k % p.ic;
            samples = __ldg(reinterpret_cast<const uint4*>(src + addr));
        }
        *reinterpret_cast<uint4*>(col + linear) = samples;
        return;
    }

    for (int i = 0; i < 8; ++i) {
        int j = k + i;
        int tap = j / p.ic;
        int sx = x + tap % 3 - 1, sy = y + tap / 3 - 1;
        col[linear + i] = tap < 9 && sx >= 0 && sx < ow && sy >= 0 && sy < p.ih * p.up
            ? src[(p.up == 1 ? sy * p.iw + sx : (sy / 2) * p.iw + sx / 2) * p.is + j % p.ic] : __float2half(0);
    }
}

__device__ half finish(float x, const half* skip, int to, int act) {
    if (act >= 3) {
        x = __half2float(__float2half(x));
        const float base = __half2float(skip[to]);
        x = act == 3 ? (x + base) * (1.0f / (1.0f + expf(-x)) - 0.5f)
                     : fmaf(0.2f, x, base);
    }
    return __float2half(activate(x, act));
}

#if __CUDA_ARCH__ >= 700
template<int K>
__device__ void direct_conv(const half* input, const half* weight, const float* bias,
                            half* out, const half* skip, ConvParams p) {
    namespace wmma = tfwmma;
    constexpr int M = 64, N = 32, T = 16;
    constexpr int lanes_per_row = K / 8, rows_per_load = 128 / lanes_per_row;
    constexpr int registers = M / rows_per_load;
    __shared__ __align__(32) half a[M * K], b[N * K];
    __shared__ __align__(32) float tile[M * N];
    const int tid = threadIdx.x, warp = tid / 32;
    const int m = blockIdx.y * M, n = blockIdx.x * N;
    const int width = p.iw * p.up;
    int x[registers], y[registers];
    #pragma unroll
    for (int i = 0; i < registers; ++i) {
        const int row = p.start + m + tid / lanes_per_row + i * rows_per_load;
        x[i] = row % width;
        y[i] = row / width;
    }

    using A = wmma::fragment<wmma::matrix_a, T, T, T, half, wmma::row_major>;
    using B = wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::col_major>;
    using Acc = wmma::fragment<wmma::accumulator, T, T, T, float>;
    Acc accum[N / T];
    #pragma unroll
    for (int i = 0; i < N / T; ++i) wmma::fill_fragment(accum[i], 0);
    for (int tap = 0; tap < 9; ++tap) {
        int base[registers];
        #pragma unroll
        for (int i = 0; i < registers; ++i) {
            base[i] = -1;
            const int r = tid / lanes_per_row + i * rows_per_load;
            const int sx = x[i] + tap % 3 - 1, sy = y[i] + tap / 3 - 1;
            if (m + r < p.rows && sx >= 0 && sx < width && sy >= 0 && sy < p.ih * p.up)
                base[i] = (p.up == 1 ? sy * p.iw + sx : (sy / 2) * p.iw + sx / 2) * p.is;
        }
        for (int channel = 0; channel < p.ic; channel += K) {
            const int vec = (tid % lanes_per_row) * 8;
            #pragma unroll
            for (int i = 0; i < registers; ++i) {
                uint4 samples = make_uint4(0, 0, 0, 0);
                if (base[i] >= 0)
                    samples = __ldg(reinterpret_cast<const uint4*>(input + base[i] + channel + vec));
                *reinterpret_cast<uint4*>(a + (tid / lanes_per_row + i * rows_per_load) * K + vec) = samples;
            }
            const int wr = tid / lanes_per_row;
            if (wr < N) {
                uint4 coeff = make_uint4(0, 0, 0, 0);
                if (n + wr < p.n) {
                    const int index = (n + wr) * p.k + tap * p.ic + channel + vec;
                    coeff = __ldg(reinterpret_cast<const uint4*>(weight + index));
                }
                *reinterpret_cast<uint4*>(b + wr * K + vec) = coeff;
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < K; k += T) {
                A values;
                wmma::load_matrix_sync(values, a + warp * T * K + k, K);
                #pragma unroll
                for (int i = 0; i < N / T; ++i) {
                    B weights;
                    wmma::load_matrix_sync(weights, b + i * T * K + k, K);
                    wmma::mma_sync(accum[i], values, weights, accum[i]);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i = 0; i < N / T; ++i)
        wmma::store_matrix_sync(tile + warp * T * N + i * T, accum[i], N, wmma::mem_row_major);
    __syncthreads();
    const int channels = p.oo || p.os != p.n ? p.oc : p.n;
    for (int i = tid; i < M * N; i += 128) {
        const int row = m + i / N, col = n + i % N;
        if (row < p.rows && col < channels) {
            const int to = (p.start + row) * p.os + p.oo + col;
            out[to] = finish(tile[i] + __ldg(bias + col), skip, to, p.act);
        }
    }
}
#endif

#if __CUDA_ARCH__ >= 700
#define SR_DIRECT_BODY(k) direct_conv<k>(input, weight, bias, out, skip, p);
#else
#define SR_DIRECT_BODY(k)
#endif
#define SR_DIRECT_KERNEL(k) \
extern "C" __global__ void sr_direct##k(const half* input, const half* weight, const float* bias, \
                                        half* out, const half* skip, ConvParams p) { \
    SR_DIRECT_BODY(k) \
}
SR_DIRECT_KERNEL(16)
SR_DIRECT_KERNEL(32)
#undef SR_DIRECT_KERNEL
#undef SR_DIRECT_BODY

// Merge FP32 GEMM, FP32 biases, activation, and the dense append into one write.
extern "C" __global__ void sr_epilogue(const float* accum, const float* bias, half* dst,
                                       const half* skip, ConvParams p, int fused_bias) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    const bool dense = p.oo != 0 || p.os != p.n;
    int stride = dense ? p.oc : p.n;
    if ((stride | p.oo) % 2 == 0) {
        if (id >= unsigned(p.rows * (stride / 2))) return;
        const int row = int(id) / (stride / 2), c = int(id) % (stride / 2) * 2;
        const int to = (row + p.start) * p.os + p.oo + c;
        float2 x = reinterpret_cast<const float2*>(accum + row * p.n + c)[0];
        if (!fused_bias) {
            const float2 b = __ldg(reinterpret_cast<const float2*>(bias + c));
            x.x += b.x;
            x.y += b.y;
        }
        *reinterpret_cast<half2*>(dst + to) =
            __halves2half2(finish(x.x, skip, to, p.act), finish(x.y, skip, to + 1, p.act));
        return;
    }
    if (id >= unsigned(p.rows * stride)) return;
    int row = int(id / stride), c = int(id % stride);
    const int to = (row + p.start) * p.os + p.oo + c;
    dst[to] = finish(accum[row * p.n + c] + (fused_bias ? 0.0f : bias[c]), skip, to, p.act);
}

struct WinogradParams {
    ConvParams conv;
    int start, rows, stride, first, tile;
};

__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }

__device__ void winograd2_bt(const float2 (&d)[4], float2 (&v)[4]) {
    v[0] = d[0] - d[2];
    v[1] = d[1] + d[2];
    v[2] = d[2] - d[1];
    v[3] = d[1] - d[3];
}

__device__ void winograd2_values(const half2* src, ConvParams c, int linear, int channel,
                                 float2 (&v)[4][4]) {
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    const int x = 2 * (linear % tiles_w) - 1;
    const int y = 2 * (linear / tiles_w) - 1;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 d[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int sx = x + i, sy = y + j;
            d[i] = unsigned(sx) < unsigned(width) && unsigned(sy) < unsigned(height)
                ? __half22float2(src[((sy >> (c.up - 1)) * c.iw + (sx >> (c.up - 1))) * (c.is / 2) + channel])
                : make_float2(0, 0);
        }
        winograd2_bt(d, v[j]);
    }
}

extern "C" __global__ void sr_winograd_input(const half2* src, half2* transformed, WinogradParams p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int channels = (p.conv.ic - p.first) / 2;
    const int tile = id / channels;
    if (tile >= p.rows) return;
    const int channel = id % channels + p.first / 2;
    float2 v[4][4];
    winograd2_values(src, p.conv, tile + p.start, channel, v);
    const int plane = p.rows * (p.stride / 2);
    half2* dst = transformed + tile * (p.stride / 2) + channel;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[(0 + i) * plane] = __float22half2_rn(v[0][i] - v[2][i]);
        dst[(4 + i) * plane] = __float22half2_rn(v[1][i] + v[2][i]);
        dst[(8 + i) * plane] = __float22half2_rn(v[2][i] - v[1][i]);
        dst[(12 + i) * plane] = __float22half2_rn(v[1][i] - v[3][i]);
    }
}


template<class T>
__device__ float2 winograd_load(const T* src);
template<>
__device__ float2 winograd_load(const float2* src) { return *src; }
template<>
__device__ float2 winograd_load(const half2* src) { return __half22float2(*src); }

template<class T>
__device__ void winograd_output_pair(const T* transformed, const float* bias, half2* out,
                                      const half* skip, WinogradParams p) {
    const ConvParams c = p.conv;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int channels = (c.oo || c.os != c.n ? c.oc : c.n) / 2;
    const int tile = id / channels;
    if (tile >= p.rows) return;
    const int channel = id % channels;
    const int plane = p.rows * (c.n / 2);
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    const int x = 2 * ((tile + p.start) % tiles_w), y = 2 * ((tile + p.start) / tiles_w);
    const T* src = transformed + tile * (c.n / 2) + channel;
    float2 a[2][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 m0 = winograd_load(src + (0 + i) * plane);
        const float2 m1 = winograd_load(src + (4 + i) * plane);
        const float2 m2 = winograd_load(src + (8 + i) * plane);
        const float2 m3 = winograd_load(src + (12 + i) * plane);
        a[0][i] = m0 + m1 + m2;
        a[1][i] = m1 - m2 - m3;
    }
    const float2 b = reinterpret_cast<const float2*>(bias)[channel];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (y + j >= height) continue;
        const int to = ((y + j) * width + x) * c.os + c.oo + channel * 2;
        const float2 even = a[j][0] + a[j][1] + a[j][2] + b;
        out[to / 2] = __halves2half2(finish(even.x, skip, to, c.act), finish(even.y, skip, to + 1, c.act));
        if (x + 1 < width) {
            const int odd_to = to + c.os;
            const float2 odd = a[j][1] - a[j][2] - a[j][3] + b;
            out[odd_to / 2] = __halves2half2(finish(odd.x, skip, odd_to, c.act), finish(odd.y, skip, odd_to + 1, c.act));
        }
    }
}

extern "C" __global__ void sr_winograd_output_pair(const float2* transformed, const float* bias,
                                                   half2* out, const half* skip, WinogradParams p) {
    winograd_output_pair(transformed, bias, out, skip, p);
}

extern "C" __global__ void sr_winograd_output_half(const half2* transformed, const float* bias,
                                                   half2* out, const half* skip, WinogradParams p) {
    winograd_output_pair(transformed, bias, out, skip, p);
}

extern "C" __global__ void sr_winograd_output(const float* transformed, const float* bias,
                                                half* out, const half* skip, WinogradParams p) {
    const ConvParams c = p.conv;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int channels = c.oo || c.os != c.n ? c.oc : c.n;
    const int tile = id / channels;
    if (tile >= p.rows) return;
    const int channel = id % channels;
    const int plane = p.rows * c.n;
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    const int x = 2 * ((tile + p.start) % tiles_w), y = 2 * ((tile + p.start) / tiles_w);
    const float* src = transformed + tile * c.n + channel;
    float a[2][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float m0 = src[(0 + i) * plane], m1 = src[(4 + i) * plane];
        float m2 = src[(8 + i) * plane], m3 = src[(12 + i) * plane];
        a[0][i] = m0 + m1 + m2;
        a[1][i] = m1 - m2 - m3;
    }
    const float b = bias[channel];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (y + j >= height) continue;
        const int dst = ((y + j) * width + x) * c.os + c.oo + channel;
        out[dst] = finish(a[j][0] + a[j][1] + a[j][2] + b, skip, dst, c.act);
        if (x + 1 < width)
            out[dst + c.os] = finish(a[j][1] - a[j][2] - a[j][3] + b, skip, dst + c.os, c.act);
    }
}

// Four warps reduce the 16 transform points directly into spatial output.
extern "C" __global__ void sr_winograd_fused48(const half* input, const half* weights,
                                                const float* bias, half* output,
                                                const half* skip, WinogradParams p) {
#if __CUDA_ARCH__ >= 700
    namespace wmma = tfwmma;
    constexpr int M = 16, N = 48, T = 16;
    constexpr int slice = M * N;
    __shared__ __align__(32) float intermediate[8 * slice];
    const ConvParams c = p.conv;
    const int tid = threadIdx.x, y = tid / 32;
    const int m = blockIdx.x * M;
    using A = wmma::fragment<wmma::matrix_a, T, T, T, half, wmma::row_major>;
    using B = wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::col_major>;
    using Acc = wmma::fragment<wmma::accumulator, T, T, T, float>;
    Acc column[2][N / T];
    #pragma unroll
    for (int j = 0; j < N / T; ++j) {
        wmma::fill_fragment(column[0][j], 0);
        wmma::fill_fragment(column[1][j], 0);
    }
    #pragma unroll
    for (int x = 0; x < 4; ++x) {
        const int point = 4 * y + x;
        const half* a = input + (point * p.rows + m) * p.stride;
        const half* b = weights + (point * N) * c.ic;
        Acc acc[N / T];
        #pragma unroll
        for (int j = 0; j < N / T; ++j) wmma::fill_fragment(acc[j], 0);
        for (int k = 0; k < c.ic; k += T) {
            A values;
            wmma::load_matrix_sync(values, a + k, p.stride);
            #pragma unroll
            for (int j = 0; j < N / T; ++j) {
                B coeff;
                wmma::load_matrix_sync(coeff, b + j * T * c.ic + k, c.ic);
                wmma::mma_sync(acc[j], values, coeff, acc[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < N / T; ++j) {
            #pragma unroll
            for (int i = 0; i < Acc::num_elements; ++i) {
                if (x != 3) column[0][j].x[i] += acc[j].x[i];
                if (x != 0) column[1][j].x[i] += x == 1 ? acc[j].x[i] : -acc[j].x[i];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < N / T; ++j) {
        wmma::store_matrix_sync(intermediate + (2 * y + 0) * slice + j * T, column[0][j], N, wmma::mem_row_major);
        wmma::store_matrix_sync(intermediate + (2 * y + 1) * slice + j * T, column[1][j], N, wmma::mem_row_major);
    }
    __syncthreads();
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 1) / 2;
    const int limit = c.oo || c.os != c.n ? c.oc : c.n;
    for (int i = tid; i < slice; i += 128) {
        const int tile = m + i / N, channel = i % N;
        if (channel >= limit) continue;
        const int x = 2 * ((tile + p.start) % tiles_w);
        const int dst_y = 2 * ((tile + p.start) / tiles_w);
        const float h = bias[channel];
        #pragma unroll
        for (int col = 0; col < 2; ++col) {
            if (x + col >= width) continue;
            const float m0 = intermediate[(0 + col) * slice + i];
            const float m1 = intermediate[(2 + col) * slice + i];
            const float m2 = intermediate[(4 + col) * slice + i];
            const float m3 = intermediate[(6 + col) * slice + i];
            const int dst = (dst_y * width + x + col) * c.os + c.oo + channel;
            if (dst_y < height)
                output[dst] = finish(m0 + m1 + m2 + h, skip, dst, c.act);
            if (dst_y + 1 < height) {
                const int next = dst + width * c.os;
                output[next] = finish(m1 - m2 - m3 + h, skip, next, c.act);
            }
        }
    }
#endif
}

extern "C" __global__ void sr_span_projection(const half* a, const half* b, const half* c, const half* d,
                                               const half* weight, const float* bias, half* output) {
#if __CUDA_ARCH__ >= 700
    namespace wmma = tfwmma;
    constexpr int M = 16, N = 48, K = 16;
    constexpr int warp_count = 4;
    __shared__ __align__(32) float tile[warp_count * M * N];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row = (int(blockIdx.x) * warp_count + warp) * M;
    const half* sources[] = {a, b, c, d};
    wmma::fragment<wmma::accumulator, M, K, K, float> result[N / K];
    #pragma unroll
    for (int j = 0; j < N / K; ++j) wmma::fill_fragment(result[j], 0);
    #pragma unroll
    for (int source = 0; source < 4; ++source) {
        #pragma unroll
        for (int k = 0; k < N; k += K) {
            wmma::fragment<wmma::matrix_a, M, K, K, half, wmma::row_major> lhs;
            wmma::load_matrix_sync(lhs, sources[source] + row * N + k, N);
            #pragma unroll
            for (int j = 0; j < N / K; ++j) {
                wmma::fragment<wmma::matrix_b, M, K, K, half, wmma::col_major> rhs;
                wmma::load_matrix_sync(rhs, weight + j * K * (4 * N) + source * N + k, 4 * N);
                wmma::mma_sync(result[j], lhs, rhs, result[j]);
            }
        }
    }
    float* intermediate = tile + warp * M * N;
    #pragma unroll
    for (int j = 0; j < N / K; ++j)
        wmma::store_matrix_sync(intermediate + j * K, result[j], N, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < M * N / 2; i += 32) {
        const float2 value = reinterpret_cast<const float2*>(intermediate)[i];
        const float2 offset = reinterpret_cast<const float2*>(bias)[i % (N / 2)];
        reinterpret_cast<half2*>(output + row * N)[i] =
            __floats2half2_rn(value.x + offset.x, value.y + offset.y);
    }
#endif
}

__device__ float2 operator*(float s, float2 v) { return make_float2(s * v.x, s * v.y); }

// Scaled B^T, applied along one axis. The host applies the reciprocal
// diagonal to G, so the FP32 output transform uses the original A^T.
template<class V>
__device__ void winograd4_bt(const V (&d)[6], V (&v)[6]) {
    const V even = d[4] - d[2], odd = 2.f * (d[3] - d[1]);
    v[0] = (d[0] - d[2]) + .25f * even;
    v[1] = .25f * (d[4] + d[3]) - (d[1] + d[2]);
    v[2] = .25f * (d[4] - d[3]) + (d[1] - d[2]);
    v[3] = .5f * (even + odd);
    v[4] = .5f * (even - odd);
    v[5] = (d[1] - d[3]) + .25f * (d[5] - d[3]);
}

__device__ void winograd4_values(const half2* src, ConvParams c, int linear, int channel,
                                 float2 (&v)[6][6]) {
    const int width = c.iw * c.up, height = c.ih * c.up;
    const int tiles_w = (width + 3) / 4;
    const int x = 4 * (linear % tiles_w) - 1, y = 4 * (linear / tiles_w) - 1;
    const int stride = c.is / 2;
    const bool interior = c.up == 1 && x >= 0 && x + 5 < width && y >= 0 && y + 5 < height;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float2 d[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int sx = x + i, sy = y + j;
            d[i] = interior || (unsigned(sx) < unsigned(width) && unsigned(sy) < unsigned(height))
                ? __half22float2(src[((sy >> (c.up - 1)) * c.iw + (sx >> (c.up - 1))) * stride + channel])
                : make_float2(0, 0);
        }
        winograd4_bt(d, v[j]);
    }
}

extern "C" __global__ void sr_winograd4_input(const half2* src, half2* transformed, WinogradParams p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int channels = (p.conv.ic - p.first) / 2, tile = id / channels;
    if (tile >= p.rows) return;
    const int channel = id % channels + p.first / 2;
    float2 v[6][6];
    winograd4_values(src, p.conv, tile + p.start, channel, v);
    const int stride = p.stride / 2, plane = p.rows * stride;
    half2* dst = transformed + tile * stride + channel;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const float2 d[6] = {v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]};
        float2 u[6];
        winograd4_bt(d, u);
        #pragma unroll
        for (int j = 0; j < 6; ++j) dst[(6 * j + i) * plane] = __float22half2_rn(u[j]);
    }
}

__device__ float quantization_scale(float max_abs) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffff, max_abs, offset));
    return max_abs > 0 ? max_abs * (1.f / 127.f) : 1.f;
}

__device__ char2 quantize_pair(float2 v, float scale) {
    const float inv = 1.f / scale;
    return make_char2(__float2int_rn(v.x * inv), __float2int_rn(v.y * inv));
}

template<int Extent>
__device__ void winograd_quantize_warp(const half2* src, half2* transformed,
                                      signed char* quantized, float* scales, WinogradParams p) {
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (tile >= p.rows) return;
    const int channel = threadIdx.x % 32, channels = p.conv.ic / 2;
    const int stride = p.stride / 2, plane = p.rows * stride;
    const bool active = channel < channels;
    float2 v[Extent][Extent]{};
    if (active) {
        if constexpr (Extent == 6) winograd4_values(src, p.conv, tile + p.start, channel, v);
        else winograd2_values(src, p.conv, tile + p.start, channel, v);
    }
    #pragma unroll
    for (int i = 0; i < Extent; ++i) {
        float2 d[Extent], u[Extent];
        #pragma unroll
        for (int j = 0; j < Extent; ++j) d[j] = v[j][i];
        if constexpr (Extent == 6) winograd4_bt(d, u);
        else winograd2_bt(d, u);
        #pragma unroll
        for (int j = 0; j < Extent; ++j) {
            const int point = Extent * j + i;
            const float scale = quantization_scale(fmaxf(fabsf(u[j].x), fabsf(u[j].y)));
            if (channel == 0) scales[point * p.rows + tile] = scale;
            if (active) {
                if (p.stride > p.conv.ic)
                    transformed[point * plane + tile * stride + channel] = __float22half2_rn(u[j]);
                reinterpret_cast<char2*>(quantized)[(point * p.rows + tile) * channels + channel] =
                    quantize_pair(u[j], scale);
            }
        }
    }
}

// For wider K, share transformed channels between the input threads and
// the warps that reduce individual points. Each tile uses a separate scale.
template<int Extent>
__device__ void winograd_quantize(const half2* src, half2* transformed,
                                  signed char* quantized, float* scales, WinogradParams p) {
    constexpr int points = Extent * Extent;
    extern __shared__ half2 values[];
    const int tile = blockIdx.x, channels = p.conv.ic / 2;
    const int stride = p.stride / 2, plane = p.rows * stride;
    half2* cache = transformed + tile * stride;
    for (int channel = threadIdx.x; channel < channels; channel += blockDim.x) {
        if (channel < p.first / 2) {
            #pragma unroll
            for (int point = 0; point < points; ++point)
                values[point * channels + channel] = cache[point * plane + channel];
        } else {
            float2 v[Extent][Extent];
            if constexpr (Extent == 6) winograd4_values(src, p.conv, tile + p.start, channel, v);
            else winograd2_values(src, p.conv, tile + p.start, channel, v);
            #pragma unroll
            for (int i = 0; i < Extent; ++i) {
                float2 d[Extent], u[Extent];
                #pragma unroll
                for (int j = 0; j < Extent; ++j) d[j] = v[j][i];
                if constexpr (Extent == 6) winograd4_bt(d, u);
                else winograd2_bt(d, u);
                #pragma unroll
                for (int j = 0; j < Extent; ++j) {
                    const int point = Extent * j + i;
                    const half2 h = __float22half2_rn(u[j]);
                    values[point * channels + channel] = h;
                    if (p.stride > p.conv.ic) cache[point * plane + channel] = h;
                }
            }
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int point = threadIdx.x / 32; point < points; point += blockDim.x / 32) {
        const half2* row = values + point * channels;
        float max_abs = 0;
        for (int i = lane; i < channels; i += 32) {
            const float2 v = __half22float2(row[i]);
            max_abs = fmaxf(max_abs, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        const float scale = quantization_scale(max_abs);
        if (lane == 0) scales[point * p.rows + tile] = scale;
        auto* dst = reinterpret_cast<char2*>(quantized) + (point * p.rows + tile) * channels;
        for (int i = lane; i < channels; i += 32)
            dst[i] = quantize_pair(__half22float2(row[i]), scale);
    }
}

#define SR_WINOGRAD_QUANTIZE(name, extent) \
extern "C" __global__ void name(const half2* src, half2* transformed, signed char* quantized, \
                                float* scales, WinogradParams p) { \
    if (p.conv.ic <= 64 && p.first == 0) \
        winograd_quantize_warp<extent>(src, transformed, quantized, scales, p); \
    else \
        winograd_quantize<extent>(src, transformed, quantized, scales, p); \
}
SR_WINOGRAD_QUANTIZE(sr_winograd2_quantize, 4)
SR_WINOGRAD_QUANTIZE(sr_winograd4_quantize, 6)
#undef SR_WINOGRAD_QUANTIZE

template<class V>
__device__ void winograd4_at(const V (&m)[6], V (&a)[4]) {
    const V sum12 = m[1] + m[2], sum34 = m[3] + m[4];
    const V diff12 = m[1] - m[2], diff34 = m[3] - m[4];
    a[0] = m[0] + sum12 + sum34;
    a[1] = diff12 + 2.f * diff34;
    a[2] = sum12 + 4.f * sum34;
    a[3] = diff12 + 8.f * diff34 + m[5];
}

template<int Tile>
__device__ void winograd_at(const float2 (&m)[Tile + 2], float2 (&a)[Tile]) {
    if constexpr (Tile == 4) {
        winograd4_at(m, a);
    } else {
        a[0] = m[0] + m[1] + m[2];
        a[1] = m[1] - m[2] - m[3];
    }
}

template<int Tile, bool Quantized, class T>
__device__ void winograd_output_tile(const T* products, const float* bias, half2* out,
                                 const half* skip, const float* w_scale, const float* x_scale,
                                 WinogradParams p) {
    constexpr int extent = Tile + 2;
    const ConvParams c = p.conv;
    const int channels = c.oo || c.os != c.n ? c.oc : c.n;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = id / (channels / 2), channel = 2 * (id % (channels / 2));
    const int width = c.iw * c.up, height = c.ih * c.up, tiles_w = (width + Tile - 1) / Tile;
    const int y = Tile * ((tile + p.start) / tiles_w), x = Tile * ((tile + p.start) % tiles_w);
    if (tile >= p.rows || y >= height) return;
    const T* src = products + (tile * c.n + channel) / 2;
    const int plane = p.rows * c.n / 2;
    float2 a[Tile][extent];
    #pragma unroll
    for (int i = 0; i < extent; ++i) {
        float2 m[extent], v[Tile];
        #pragma unroll
        for (int j = 0; j < extent; ++j) {
            const int point = j * extent + i;
            if constexpr (Quantized) {
                const int2 z = src[point * plane];
                const float s = x_scale[point * p.rows + tile];
                const float* w = w_scale + point * c.n + channel;
                m[j] = make_float2(float(z.x) * (s * w[0]), float(z.y) * (s * w[1]));
            } else {
                m[j] = winograd_load(src + point * plane);
            }
        }
        winograd_at<Tile>(m, v);
        #pragma unroll
        for (int j = 0; j < Tile; ++j) a[j][i] = v[j];
    }
    const float2 b = make_float2(bias[channel], bias[channel + 1]);
    #pragma unroll
    for (int j = 0; j < Tile; ++j) {
        if (y + j >= height) break;
        float2 v[Tile];
        winograd_at<Tile>(a[j], v);
        #pragma unroll
        for (int i = 0; i < Tile; ++i) {
            if (x + i >= width) break;
            const int d = ((y + j) * width + x + i) * c.os + c.oo + channel;
            out[d / 2] = __halves2half2(finish(v[i].x + b.x, skip, d, c.act),
                                        finish(v[i].y + b.y, skip, d + 1, c.act));
        }
    }
}

#define SR_WINOGRAD4_OUTPUT(name, T) \
extern "C" __global__ void name(const T* products, const float* bias, half2* out, \
                                const half* skip, WinogradParams p) { \
    winograd_output_tile<4, false>(products, bias, out, skip, nullptr, nullptr, p); \
}
SR_WINOGRAD4_OUTPUT(sr_winograd4_output_float, float2)
SR_WINOGRAD4_OUTPUT(sr_winograd4_output_half, half2)
#undef SR_WINOGRAD4_OUTPUT

extern "C" __global__ void sr_winograd_output_int8(const int2* products, const float* bias, half2* out,
                                                  const half* skip, const float* w_scale,
                                                  const float* x_scale, WinogradParams p) {
    if (p.tile == 4) winograd_output_tile<4, true>(products, bias, out, skip, w_scale, x_scale, p);
    else winograd_output_tile<2, true>(products, bias, out, skip, w_scale, x_scale, p);
}

__device__ int clamp(int v, int low, int high) { return max(low, min(v, high)); }

// ---- RRDBNet in cache-sized blocks ----
//
// The host walks the image in blocks of tiles whose transformed features fit
// the L2 cache. A dense block appends its growth channels in block-local
// memory, so only the residual state passes through DRAM.

struct RrdbBlock {
    int w, h;                      // image size
    int tx, ty, iw, ih;            // inner tiles, 4x4 pixels each
    int left, top, right, bottom;  // one more tile where the image continues
    int plane, rows, tiles;        // rows per point in features and products, tiles to run
    int offset;                    // first feature channel to write
};

// Inner tiles come first, so the last convolution of a dense block can leave
// out the border that only the earlier ones need.
__device__ void rrdb_tile(const RrdbBlock& b, int i, int& x, int& y) {
    const int inner = b.iw * b.ih, wide = b.iw + b.left + b.right;
    if (i < inner) {
        x = b.tx + i % b.iw;
        y = b.ty + i / b.iw;
        return;
    }
    i -= inner;
    if (i < (b.top + b.bottom) * wide) {
        x = b.tx - b.left + i % wide;
        y = b.top && i < wide ? b.ty - 1 : b.ty + b.ih;
        return;
    }
    i -= (b.top + b.bottom) * wide;
    x = b.left && i < b.ih ? b.tx - 1 : b.tx + b.iw;
    y = b.ty + i % b.ih;
}

// F(4,3) at the points 0, +-1/sqrt(2), +-sqrt(2) and infinity. Rounding the
// features and weights to FP16 costs half as much accuracy here as at the
// usual points 0, +-1 and +-2. B^T is halved and G doubled to suit FP16.
constexpr float rrdb_a = 0.70710678118654752f, rrdb_b = 1.41421356237309505f;

__device__ void rrdb_bt(const float2 (&d)[6], float2 (&v)[6]) {
    const float2 even_a = d[2] - .5f * d[4], odd_a = rrdb_a * (d[1] - .5f * d[3]);
    const float2 even_b = .5f * d[4] - .25f * d[2], odd_b = rrdb_b * (.5f * d[3] - .25f * d[1]);
    v[0] = .5f * (d[0] + d[4]) - 1.25f * d[2];
    v[1] = even_a + odd_a;
    v[2] = even_a - odd_a;
    v[3] = even_b + odd_b;
    v[4] = even_b - odd_b;
    v[5] = .5f * (d[1] + d[5]) - 1.25f * d[3];
}

__device__ void rrdb_at(const float2 (&m)[6], float2 (&y)[4]) {
    const float2 sum_a = m[1] + m[2], sum_b = m[3] + m[4];
    const float2 diff_a = rrdb_a * (m[1] - m[2]), diff_b = rrdb_b * (m[3] - m[4]);
    y[0] = m[0] + sum_a + sum_b;
    y[1] = diff_a + diff_b;
    y[2] = .5f * sum_a + 2.f * sum_b;
    y[3] = .5f * diff_a + 2.f * diff_b + m[5];
}

// Weights [output, y, x, input] to [point, output, input] with FP64
// intermediates, for F(4,3) at the points above or for F(2,3).
struct WeightParams { int n, inputs, k, tile; };

extern "C" __global__ void sr_rrdb_weights(const half* weight, half* out, WeightParams p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = p.n * p.inputs, output = id / p.inputs, input = id % p.inputs;
    if (id >= plane) return;
    constexpr double a = 0.70710678118654752440, b = 1.41421356237309504880;
    const double g4[6][3] = {{2, 0, 0}, {4. / 3, 4. / 3 * a, 2. / 3}, {4. / 3, -4. / 3 * a, 2. / 3},
                             {1. / 3, b / 3, 2. / 3}, {1. / 3, -b / 3, 2. / 3}, {0, 0, 2}};
    const double g2[4][3] = {{1, 0, 0}, {.5, .5, .5}, {.5, -.5, .5}, {0, 0, 1}};
    const double (*g)[3] = p.tile == 4 ? g4 : g2;
    const int extent = p.tile + 2;
    double w[3][3];
    for (int i = 0; i < 9; ++i) w[i / 3][i % 3] = __half2float(weight[output * p.k + i * p.inputs + input]);
    for (int y = 0; y < extent; ++y) {
        double row[3];
        for (int x = 0; x < 3; ++x) row[x] = g[y][0] * w[0][x] + g[y][1] * w[1][x] + g[y][2] * w[2][x];
        for (int x = 0; x < extent; ++x)
            out[(extent * y + x) * plane + id] =
                __float2half(float(row[0] * g[x][0] + row[1] * g[x][1] + row[2] * g[x][2]));
    }
}

// Local growth channels cover the block with its border, the residual state
// covers the image. Pixels outside read as zero.
template<int Channels, bool Local>
__device__ void rrdb_input(const half2* src, half2* features, const RrdbBlock& b) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = id / (Channels / 2), channel = id % (Channels / 2);
    if (tile >= b.tiles) return;
    int tx, ty;
    rrdb_tile(b, tile, tx, ty);
    const int x0 = Local ? 4 * (b.tx - b.left) : 0, y0 = Local ? 4 * (b.ty - b.top) : 0;
    const int x1 = Local ? min(b.w, 4 * (b.tx + b.iw + b.right)) : b.w;
    const int y1 = Local ? min(b.h, 4 * (b.ty + b.ih + b.bottom)) : b.h;
    const int width = Local ? 4 * (b.iw + b.left + b.right) : b.w;
    const int x = 4 * tx - 1, y = 4 * ty - 1;
    // Load from a clamped position and mask the value. A branch around each
    // load would make the thread wait for 36 loads one after another.
    half2 raw[6][6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const half2* row = src + (clamp(y + j, y0, y1 - 1) - y0) * width * (Channels / 2) + channel;
        #pragma unroll
        for (int i = 0; i < 6; ++i) raw[j][i] = row[(clamp(x + i, x0, x1 - 1) - x0) * (Channels / 2)];
    }
    float2 v[6][6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float2 d[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const bool inside = x + i >= x0 && x + i < x1 && y + j >= y0 && y + j < y1;
            d[i] = __half22float2(raw[j][i]);
            if (!inside) d[i] = make_float2(0, 0);
        }
        rrdb_bt(d, v[j]);
    }
    const int plane = b.plane * 96;
    half2* dst = features + tile * 96 + b.offset / 2 + channel;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        const float2 d[6] = {v[0][i], v[1][i], v[2][i], v[3][i], v[4][i], v[5][i]};
        float2 u[6];
        rrdb_bt(d, u);
        #pragma unroll
        for (int j = 0; j < 6; ++j) dst[(6 * j + i) * plane] = __float22half2_rn(u[j]);
    }
}

extern "C" __global__ void sr_rrdb_input_state(const half2* src, half2* features, RrdbBlock b) {
    rrdb_input<64, false>(src, features, b);
}

extern "C" __global__ void sr_rrdb_input_growth(const half2* src, half2* features, RrdbBlock b) {
    rrdb_input<32, true>(src, features, b);
}

template<int Channels, class T>
__device__ void rrdb_products(const T* products, const float* bias, int rows, int tile,
                              int channel, float2 (&y)[4][4]) {
    const T* src = products + tile * (Channels / 2) + channel;
    const int plane = rows * (Channels / 2);
    float2 a[4][6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float2 m[6], v[4];
        #pragma unroll
        for (int j = 0; j < 6; ++j) m[j] = winograd_load(src + (6 * j + i) * plane);
        rrdb_at(m, v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j][i] = v[j];
    }
    const float2 b = reinterpret_cast<const float2*>(bias)[channel];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        rrdb_at(a[j], y[j]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[j][i] = y[j][i] + b;
    }
}

extern "C" __global__ void sr_rrdb_growth(const half2* products, const float* bias, half2* out, RrdbBlock b) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = id / 16, channel = id % 16;
    if (tile >= b.tiles) return;
    int tx, ty;
    rrdb_tile(b, tile, tx, ty);
    float2 y[4][4];
    rrdb_products<32>(products, bias, b.rows, tile, channel, y);
    const int width = 4 * (b.iw + b.left + b.right);
    half2* dst = out + (4 * (ty - b.ty + b.top) * width + 4 * (tx - b.tx + b.left)) * 16 + channel;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            dst[(j * width + i) * 16] = __floats2half2_rn(activate(y[j][i].x, 2), activate(y[j][i].y, 2));
}

// The residual state keeps the rounding error of its FP16 value in a second
// FP16 plane. Without it the 92 additions of the trunk add up their errors.
enum { RrdbDense, RrdbOuter };

template<int Mode>
__device__ void rrdb_state(const half2* products, const float* bias, const half2* base,
                           const half2* outer, half2* out, const RrdbBlock& b) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = id / 32, channel = id % 32;
    if (tile >= b.tiles) return;
    int tx, ty;
    rrdb_tile(b, tile, tx, ty);
    float2 y[4][4];
    rrdb_products<64>(products, bias, b.rows, tile, channel, y);
    const int image = b.w * b.h * 32;
    int at[4][4];
    half2 state[4][4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = (min(4 * ty + j, b.h - 1) * b.w + min(4 * tx + i, b.w - 1)) * 32 + channel;
            at[j][i] = p;
            state[j][i][0] = base[p];
            state[j][i][1] = base[image + p];
            if (Mode == RrdbOuter) {
                state[j][i][2] = outer[p];
                state[j][i][3] = outer[image + p];
            }
        }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const half2 (&from)[4] = state[j][i];
            float2 v = __half22float2(from[0]) + __half22float2(from[1]) + .2f * y[j][i];
            if (Mode == RrdbOuter) v = __half22float2(from[2]) + __half22float2(from[3]) + .2f * v;
            const half2 high = __float22half2_rn(v);
            if (4 * ty + j < b.h && 4 * tx + i < b.w) {
                out[at[j][i]] = high;
                out[image + at[j][i]] = __float22half2_rn(v - __half22float2(high));
            }
        }
}

#define SR_RRDB_STATE(name, mode) \
extern "C" __global__ void name(const half2* products, const float* bias, const half2* base, \
                                const half2* outer, half2* out, RrdbBlock b) { \
    rrdb_state<mode>(products, bias, base, outer, out, b); \
}
SR_RRDB_STATE(sr_rrdb_dense, RrdbDense)
SR_RRDB_STATE(sr_rrdb_outer, RrdbOuter)
#undef SR_RRDB_STATE

struct FirstParams { int w, h, inputs, stride, k; };

extern "C" __global__ void sr_rrdb_first(const half* src, const half* weight, const float* bias, half* out,
                                         FirstParams p) {
    const int w = p.w, h = p.h;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel = id / 64, channel = id % 64;
    if (pixel >= w * h) return;
    const int x = pixel % w, y = pixel / w;
    float sum = bias[channel];
    for (int tap = 0; tap < 9; ++tap) {
        const int sx = x + tap % 3 - 1, sy = y + tap / 3 - 1;
        if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
        for (int c = 0; c < p.inputs; ++c)
            sum = fmaf(__half2float(src[(sy * w + sx) * p.stride + c]),
                       __half2float(weight[channel * p.k + tap * p.inputs + c]), sum);
    }
    const half high = __float2half(sum);
    out[id] = high;
    out[w * h * 64 + id] = __float2half(sum - __half2float(high));
}

// One 64-channel convolution of the upsampling tail, F(2,3) on a region.
struct TailConv {
    int w, h, up;        // output size, 1 to repeat each source pixel 2x2
    int x, y, tw;        // first output pixel and tiles per row
    int start, tiles, rows;
    int sx, sy, sw;      // source region
    int dx, dy, dw;      // output region
};

extern "C" __global__ void sr_tail_input(const half2* src, half2* features, TailConv p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = id / 32, channel = id % 32;
    if (tile >= p.tiles) return;
    const int x = p.x + 2 * ((tile + p.start) % p.tw) - 1, y = p.y + 2 * ((tile + p.start) / p.tw) - 1;
    half2 raw[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half2* row = src + ((clamp(y + j, 0, p.h - 1) >> p.up) - p.sy) * p.sw * 32 + channel;
        #pragma unroll
        for (int i = 0; i < 4; ++i) raw[j][i] = row[((clamp(x + i, 0, p.w - 1) >> p.up) - p.sx) * 32];
    }
    float2 v[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 d[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool inside = x + i >= 0 && x + i < p.w && y + j >= 0 && y + j < p.h;
            d[i] = __half22float2(raw[j][i]);
            if (!inside) d[i] = make_float2(0, 0);
        }
        winograd2_bt(d, v[j]);
    }
    const int plane = p.rows * 32;
    half2* dst = features + tile * 32 + channel;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 d[4] = {v[0][i], v[1][i], v[2][i], v[3][i]};
        float2 u[4];
        winograd2_bt(d, u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[(4 * j + i) * plane] = __float22half2_rn(u[j]);
    }
}

// The convolution after the trunk adds the first features and has no activation.
template<bool Residual>
__device__ void tail_output(const float2* products, const float* bias, const half2* base, half2* out,
                            const TailConv& p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = id / 32, channel = id % 32;
    if (tile >= p.tiles) return;
    const int x = p.x + 2 * ((tile + p.start) % p.tw), y = p.y + 2 * ((tile + p.start) / p.tw);
    const float2* src = products + tile * 32 + channel;
    const int plane = p.rows * 32;
    float2 a[2][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 m[4] = {src[i * plane], src[(4 + i) * plane], src[(8 + i) * plane], src[(12 + i) * plane]};
        a[0][i] = m[0] + m[1] + m[2];
        a[1][i] = m[1] - m[2] - m[3];
    }
    const float2 b = reinterpret_cast<const float2*>(bias)[channel];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float2 v[2] = {a[j][0] + a[j][1] + a[j][2] + b, a[j][1] - a[j][2] - a[j][3] + b};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (x + i >= p.w || y + j >= p.h) continue;
            const int at = ((y + j - p.dy) * p.dw + x + i - p.dx) * 32 + channel;
            if constexpr (Residual)
                out[at] = __float22half2_rn(__half22float2(base[at]) + __half22float2(base[p.w * p.h * 32 + at]) + v[i]);
            else
                out[at] = __floats2half2_rn(activate(v[i].x, 2), activate(v[i].y, 2));
        }
    }
}

extern "C" __global__ void sr_tail_output(const float2* products, const float* bias, half2* out, TailConv p) {
    tail_output<false>(products, bias, nullptr, out, p);
}

extern "C" __global__ void sr_tail_body(const float2* products, const float* bias, const half2* base,
                                        half2* out, TailConv p) {
    tail_output<true>(products, bias, base, out, p);
}

// The last convolution has three outputs, so it stays spatial and writes RGB.
struct TailRgb {
    int w, h;            // feature image size
    int x, y, rw, rh;    // pixels to write
    int sx, sy, sw;      // source region
    int ox, oy;          // position of this feature image in the result
    int cx, cy, cw, ch;  // part of the result that it may write
    int ow, k, dtype;
};

extern "C" __global__ void sr_tail_rgb(const half* src, const half* weight, const float* bias,
                                       unsigned char* out, TailRgb p) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= p.rw * p.rh) return;
    const int x = p.x + id % p.rw, y = p.y + id / p.rw;
    const int to_x = p.ox + x, to_y = p.oy + y;
    if (to_x < p.cx || to_x >= p.cx + p.cw || to_y < p.cy || to_y >= p.cy + p.ch) return;
    float rgb[3] = {bias[0], bias[1], bias[2]};
    for (int tap = 0; tap < 9; ++tap) {
        const int px = x + tap % 3 - 1, py = y + tap / 3 - 1;
        const bool inside = px >= 0 && px < p.w && py >= 0 && py < p.h;
        const half* from = src + ((clamp(py, 0, p.h - 1) - p.sy) * p.sw + clamp(px, 0, p.w - 1) - p.sx) * 64;
        #pragma unroll
        for (int c = 0; c < 64; c += 4) {
            uint2 packed = *reinterpret_cast<const uint2*>(from + c);
            if (!inside) packed = make_uint2(0, 0);
            const float2 s0 = __half22float2(reinterpret_cast<const half2&>(packed.x));
            const float2 s1 = __half22float2(reinterpret_cast<const half2&>(packed.y));
            #pragma unroll
            for (int o = 0; o < 3; ++o) {
                const uint2 coeff = *reinterpret_cast<const uint2*>(weight + o * p.k + tap * 64 + c);
                const float2 w0 = __half22float2(reinterpret_cast<const half2&>(coeff.x));
                const float2 w1 = __half22float2(reinterpret_cast<const half2&>(coeff.y));
                rgb[o] = fmaf(s0.x, w0.x, fmaf(s0.y, w0.y, fmaf(s1.x, w1.x, fmaf(s1.y, w1.y, rgb[o]))));
            }
        }
    }
    const size_t to = (size_t(to_y) * p.ow + to_x) * 3;
    #pragma unroll
    for (int o = 0; o < 3; ++o) {
        const float value = p.dtype == 2 ? rgb[o] : __saturatef(rgb[o]);
        if (p.dtype) reinterpret_cast<float*>(out)[to + o] = value;
        else out[to + o] = static_cast<unsigned char>(floorf(value * 255.0f + 0.5f));
    }
}
