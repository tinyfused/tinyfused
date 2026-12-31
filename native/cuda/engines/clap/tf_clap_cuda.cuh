// SPDX-License-Identifier: MIT
#include "tf_cuda_wmma.cuh"
using Half = __half;

struct Params {
    int rows, d, k, grid, shift, batch, seq, mode, base;
    float eps;
};

__device__ __forceinline__ float reduce(float x, int tid, int threads, float* scratch) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x += __shfl_xor_sync(0xffffffff, x, offset);
    if (threads == 32) return x;
    if ((tid & 31) == 0) scratch[tid / 32] = x;
    __syncthreads();
    float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    __syncthreads();
    return total;
}

__device__ __forceinline__ int audio_row(int window, int pos, int grid, int shift) {
    int side = grid / 8;
    int sample = window / (side * side);
    int wy = window / side % side;
    int wx = window % side;
    int y = (wy * 8 + pos / 8 + shift) & (grid - 1);
    int x = (wx * 8 + pos % 8 + shift) & (grid - 1);
    return (sample * grid + y) * grid + x;
}

__device__ __forceinline__ float swin_bias( const float* rel, Params p, int window, int q, int k) {
    int idx = (q / 8 - k / 8 + 7) * 15 + q % 8 - k % 8 + 7;
    int side = p.grid / 8;
    bool y_mask = window / side % side == side - 1 && ((q ^ k) & 32);
    bool x_mask = window % side == side - 1 && ((q ^ k) & 4);
    return rel[idx] - ((p.shift && (y_mask || x_mask)) ? 100.0f : 0.0f);
}

__device__ __forceinline__ float cubic(float x) {
    // Keys bicubic interpolation, a = -0.75, matching the audio encoder.
    x = fabsf(x);
    if (x <= 1.0f) return ((1.25f * x - 2.25f) * x * x) + 1.0f;
    return ((-0.75f * x + 3.75f) * x - 6.0f) * x + 3.0f;
}

extern "C" __global__ void clap_patch(
   const float* mel,
   const int* flags,
   const float* scale,
   const float* bias,
    Half* out,
   const void*,
   const void*,
    Params p) {
    int group = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    int index = group * threads + tid + p.base;
    int width = p.d;
    int row = index / (4 * width);
    if (row >= p.rows) return;
    int px = row & 63;
    int py = (row / 64) & 63;
    int sample = row / 4096;
    int c = index % (4 * width);
    int crop = width == 4 ? 0 : 1 + px / 21;
    if (width == 12 && (px == 63 || !flags[sample])) {
        out[index] = __float2half_rn(0.0f);
        return;
    }
    int y = py * 4 + c / width;
    int x = (width == 4 ? px : px % 21) * width + c % width;
    int f = y % 64;
    float t = float(y / 64 * 256 + x) * (1000.0f / 1023.0f);
    int lo = int(t);
    const float* src = mel + (sample * 4 + crop) * 1001 * 64 + f;
    float result = 0.0f;
    _Pragma("unroll")
    for (int j = -1; j <= 2; ++j) {
        float v = src[min(max(lo + j, 0), 1000) * 64];
        result += cubic(t - float(lo + j)) * (v * scale[f] + bias[f]);
    }
    out[index] = __float2half_rn(result);
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float4 load4(const Half* x) {
    return tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(x));
}

__device__ __forceinline__ void store4(Half* x, float4 v) {
    *reinterpret_cast<uint2*>(x) = make_uint2(tf_pack_f32x2_to_f16x2(v.x, v.y), tf_pack_f32x2_to_f16x2(v.z, v.w));
}

__device__ __forceinline__ float activation(float v, int mode) {
    if (mode == 1) return tf_geluf(v);
    if (mode == 2) return fmaxf(0.0f, v);
    if (mode == 3) return tf_tanhf(v);
    return v;
}

// Every width is a multiple of four. A block covers 2048 values.
extern "C" __global__ void clap_bias_act(
    Half* x,
   const float* bias,
   const void*,
   const void*,
   const void*,
   const void*,
   const void*,
    Params p) {
    const int end = p.rows * p.d / 4, width = p.d / 4;
    _Pragma("unroll")
    for (int j = 0; j < 4; ++j) {
        const int i = (int(blockIdx.x) * 4 + j) * 128 + int(threadIdx.x);
        if (i >= end) return;
        const float4 v = add4(load4(x + 4 * i), reinterpret_cast<const float4*>(bias)[i % width]);
        store4(x + 4 * i, make_float4(activation(v.x, p.mode), activation(v.y, p.mode),
                                      activation(v.z, p.mode), activation(v.w, p.mode)));
    }
}

// Row of the finer grid behind quadrant q of a merged row.
__device__ __forceinline__ int merge_source(int row, int q, int grid) {
    const int half_grid = grid / 2, sample = row / (half_grid * half_grid);
    const int y = 2 * (row / half_grid % half_grid) + q % 2, x = 2 * (row % half_grid) + q / 2;
    return (sample * grid + y) * grid + x;
}

// Mode 0 normalizes the input. The others first add its bias and the state: 1 also stores that sum in the
// state, 3 gathers the four rows of a merged patch.
extern "C" __global__ void clap_norm(
   const Half* input,
    Half* output,
   const float* w,
   const float* b,
    Half* state,
   const float* bias,
   const void*,
    Params p) {
    constexpr int most = 3;
    const int row = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x), quads = p.d / 4;
    __shared__ float scratch[4];
    float4 v[most];
    float sum = 0.0f;
    _Pragma("unroll")
    for (int j = 0; j < most; ++j) {
        const int q = tid + j * threads;
        if (q >= quads) break;
        int i = row * p.d + 4 * q, c = q;
        if (p.mode == 3) {
            c = q % (quads / 4);
            i = merge_source(row, q / (quads / 4), p.grid) * (p.d / 4) + 4 * c;
        }
        v[j] = load4(input + i);
        if (p.mode) v[j] = add4(add4(v[j], reinterpret_cast<const float4*>(bias)[c]), load4(state + i));
        if (p.mode == 1) store4(state + i, v[j]);
        sum += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    }
    const float mean = reduce(sum, tid, threads, scratch) / float(p.d);
    float squares = 0.0f;
    _Pragma("unroll")
    for (int j = 0; j < most; ++j) {
        if (tid + j * threads >= quads) break;
        v[j] = make_float4(v[j].x - mean, v[j].y - mean, v[j].z - mean, v[j].w - mean);
        squares += (v[j].x * v[j].x + v[j].y * v[j].y) + (v[j].z * v[j].z + v[j].w * v[j].w);
    }
    const float inv = rsqrtf(reduce(squares, tid, threads, scratch) / float(p.d) + p.eps);
    _Pragma("unroll")
    for (int j = 0; j < most; ++j) {
        const int q = tid + j * threads;
        if (q >= quads) break;
        const float4 g = reinterpret_cast<const float4*>(w)[q];
        store4(output + row * p.d + 4 * q,
               add4(make_float4(v[j].x * inv * g.x, v[j].y * inv * g.y, v[j].z * inv * g.z, v[j].w * inv * g.w),
                    reinterpret_cast<const float4*>(b)[q]));
    }
}

extern "C" __global__ void clap_aff_input(
   const Half* x,
    Half* local,
   const float* bias,
   const int* flags,
    Half* sum,
   const void*,
   const void*,
    Params p) {
    int group = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    int i = group * threads + tid + p.base;
    if (i >= p.rows * p.d) return;
    int row = i / p.d;
    float y = (flags[row / 4096] && (row & 63) != 63)
        ? float(local[i]) + bias[i % p.d] : 0.0f;
    local[i] = __float2half_rn(y);
    sum[i] = __float2half_rn(float(x[i]) + y);
}

extern "C" __global__ void clap_aff_mix(
    Half* x,
   const Half* local,
   const Half* a,
   const Half* b,
   const float* ba,
   const float* bb,
   const int* flags,
    Params p) {
    int group = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    int i = group * threads + tid + p.base;
    if (i >= p.rows * p.d) return;
    int sample = i / (4096 * p.d);
    if (!flags[sample]) return;
    int c = i % p.d;
    float z = float(a[i]) + ba[c] + float(b[sample * p.d + c]) + bb[c];
    float gate = 1.0f / (1.0f + expf(-z));
    x[i] = __float2half_rn(2.0f * (float(x[i]) * gate + float(local[i]) * (1.0f - gate)));
}

extern "C" __global__ void clap_pool(
   const Half* x,
    Half* out,
   const void*,
   const void*,
   const void*,
   const void*,
   const void*,
    Params p) {
    int group = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    __shared__ float partial[128];
    if (p.mode == 1) {
        int i = group * threads + tid + p.base;
        if (i < p.rows * p.d) out[i] = x[(i / p.d * p.k) * p.d + i % p.d];
        return;
    }
    int block = group + p.base;
    int sample = block / (p.d / 32);
    int c = (block % (p.d / 32)) * 32 + (tid & 31);
    float sum = 0.0f;
    for (int j = tid / 32; j < p.k; j += 4) sum += float(x[(sample * p.k + j) * p.d + c]);
    partial[tid] = sum;
    __syncthreads();
    if (tid < 32)
        out[sample * p.d + c] = __float2half_rn((sum + partial[tid + 32] + partial[tid + 64] +
                                    partial[tid + 96]) / float(p.k));
}

__device__ __forceinline__ float embedding( const Half* word, const Half* pos, const Half* type,
                   int wi, int pi, int c, int d) {
    return float(word[wi * d + c]) + float(type[c]) + float(pos[pi * d + c]);
}

__device__ __forceinline__ void put(Half& to, float v) { to = __float2half_rn(v); }
__device__ __forceinline__ void put(float& to, float v) { to = v; }

template <class Out>
__device__ __forceinline__ void embed(
   const int* tokens,
   const Half* word,
   const Half* pos,
   const Half* type,
   const float* w,
   const float* b,
    Out* out,
    Params p) {
    int group = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    __shared__ float scratch[4];
    int row = group + p.base;
    int wi = tokens[3 * row];
    int pi = tokens[3 * row + 1];
    float sum = 0.0f;
    float sq = 0.0f;
    for (int d = tid; d < p.d; d += threads)
        sum += embedding(word, pos, type, wi, pi, d, p.d);
    float mean = reduce(sum, tid, threads, scratch) / float(p.d);
    for (int d = tid; d < p.d; d += threads) {
        float v = embedding(word, pos, type, wi, pi, d, p.d) - mean;
        sq += v * v;
    }
    float inv = rsqrtf(reduce(sq, tid, threads, scratch) / float(p.d) + p.eps);
    for (int d = tid; d < p.d; d += threads) {
        float v = embedding(word, pos, type, wi, pi, d, p.d) - mean;
        put(out[row * p.d + d], v * inv * w[d] + b[d]);
    }
}

extern "C" __global__ void clap_embed(const int* tokens, const Half* word, const Half* pos, const Half* type,
                                      const float* w, const float* b, Half* out, Params p) {
    embed(tokens, word, pos, type, w, b, out, p);
}

template <class In>
__device__ __forceinline__ void normalize(const In* x, const float* bias, float* out, Params p) {
    int group = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    __shared__ float scratch[4];
    int row = group + p.base;
    float sum = 0.0f;
    for (int c = tid; c < p.d; c += threads) {
        float v = float(x[row * p.d + c]) + bias[c];
        sum += v * v;
    }
    float inv = rsqrtf(fmaxf(reduce(sum, tid, threads, scratch), 1e-24f));
    for (int c = tid; c < p.d; c += threads) {
        int i = row * p.d + c;
        out[i] = (float(x[i]) + bias[c]) * inv;
    }
}

extern "C" __global__ void clap_normalize(const Half* x, const float* bias, float* out,
                                          const void*, const void*, const void*, const void*, Params p) {
    normalize(x, bias, out, p);
}

// The text half in FP32, for a few short texts. All five scores of a clip hang on the same few text features, so what
// rounding adds to these does not average out. The weights stay in FP16. The products take their input as the sum of two
// FP16 numbers, which holds 22 bits, and give FP32.
extern "C" __global__ void clap_exact_embed(const int* tokens, const Half* word, const Half* pos, const Half* type,
                                            const float* w, const float* b, float* out, Params p) {
    embed(tokens, word, pos, type, w, b, out, p);
}

extern "C" __global__ void clap_exact_normalize(const float* x, const float* bias, float* out,
                                                const void*, const void*, const void*, const void*, Params p) {
    normalize(x, bias, out, p);
}

// Every p.k-th row of x. A block covers 1024 values.
extern "C" __global__ void clap_exact_split(const float* x, Half* high, Half* low,
                                            const void*, const void*, const void*, const void*, Params p) {
    for (int j = 0; j < 8; ++j) {
        const int i = (int(blockIdx.x) * 8 + j) * 128 + int(threadIdx.x);
        if (i >= p.rows * p.d) return;
        const float v = x[size_t(i / p.d) * p.k * p.d + i % p.d];
        high[i] = __float2half_rn(v);
        low[i] = __float2half_rn(v - float(high[i]));
    }
}

extern "C" __global__ void clap_exact_act(float* x, const float* bias,
                                          const void*, const void*, const void*, const void*, const void*, Params p) {
    for (int j = 0; j < 8; ++j) {
        const int i = (int(blockIdx.x) * 8 + j) * 128 + int(threadIdx.x);
        if (i >= p.rows * p.d) return;
        x[i] = activation(x[i] + bias[i % p.d], p.mode);
    }
}

// state = norm(state + x + bias)
extern "C" __global__ void clap_exact_norm(const float* x, float* state, const float* w, const float* b, const float* bias,
                                           const void*, const void*, Params p) {
    const int row = int(blockIdx.x), tid = int(threadIdx.x), threads = int(blockDim.x);
    __shared__ float scratch[4];
    float v[6], sum = 0.0f, squares = 0.0f;  // 768 values, 128 threads
    for (int j = 0; j < 6; ++j) {
        const int c = tid + j * threads, i = row * p.d + c;
        sum += v[j] = state[i] + x[i] + bias[c];
    }
    const float mean = reduce(sum, tid, threads, scratch) / float(p.d);
    for (int j = 0; j < 6; ++j) {
        v[j] -= mean;
        squares += v[j] * v[j];
    }
    const float inv = rsqrtf(reduce(squares, tid, threads, scratch) / float(p.d) + p.eps);
    for (int j = 0; j < 6; ++j) {
        const int c = tid + j * threads;
        state[row * p.d + c] = v[j] * inv * w[c] + b[c];
    }
}

// One head of one query. The products of QKV come without their bias.
extern "C" __global__ __launch_bounds__(128) void clap_exact_attn(const float* qkv, const Half* bias, const int* mask, float* out,
                                                                  const void*, const void*, const void*, Params p) {
    constexpr int D = 64;
    __shared__ float query[D], score[512];
    const int id = int(threadIdx.x), heads = p.d / D, row = int(blockIdx.x) / heads, head = int(blockIdx.x) % heads;
    const int first = row / p.seq * p.seq;
    const auto part = [&](int r, int which, int c) {
        const int at = which * p.d + head * D + c;
        return qkv[size_t(r) * 3 * p.d + at] + float(bias[at]);
    };
    if (id < D) query[id] = part(row, 0, id);
    __syncthreads();
    for (int k = id; k < p.seq; k += 128) {
        float s = 0.0f;
        for (int c = 0; c < D; ++c) s += query[c] * part(first + k, 1, c);
        score[k] = mask[size_t(first + k) * 3 + 2] ? s * 0.125f : -1e30f;
    }
    __syncthreads();
    if (id >= D) return;
    float peak = -1e30f, total = 0.0f, sum = 0.0f;
    for (int k = 0; k < p.seq; ++k) peak = fmaxf(peak, score[k]);
    for (int k = 0; k < p.seq; ++k) {
        const float weight = expf(score[k] - peak);
        total += weight;
        sum += weight * part(first + k, 2, id);
    }
    out[size_t(row) * p.d + head * D + id] = sum / total;
}

using RowA = tfwmma::fragment<tfwmma::matrix_a, 16, 8, 16, half, tfwmma::row_major>;
using ColB = tfwmma::fragment<tfwmma::matrix_b, 16, 8, 16, half, tfwmma::col_major>;
using Tile = tfwmma::fragment<tfwmma::accumulator, 16, 8, 16, float>;

// Lane l of a warp holds rows l / 4 and l / 4 + 8 of a 16 x 8 accumulator, columns 2 * (l % 4) and one
// more, and two such tiles side by side are laid out like a 16 x 16 A operand (see tf_cuda_wmma.cuh).
// Scores therefore become attention weights in registers, and four lanes share the sums of a row.
__device__ __forceinline__ float row_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float row_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

__device__ __forceinline__ void store_rows(Half* out, const Tile& t, int h, float scale) {
    *reinterpret_cast<uint32_t*>(out + 2 * (threadIdx.x % 4)) =
        tf_pack_f32x2_to_f16x2(t.x[2 * h] * scale, t.x[2 * h + 1] * scale);
}

// One head of one 8 x 8 window, 24 channels, 16 queries per warp.
extern "C" __global__ __launch_bounds__(128) void clap_audio_attn(
    const Half* qkv, const float*, const float* rel, const int*,
    Half* out, const void*, const void*, Params p)
{
    constexpr int D = 24, S = 32;
    __shared__ __align__(16) Half q[64 * S];
    __shared__ __align__(16) Half k[64 * S];
    __shared__ Half v[D * 64];
    __shared__ float position[225];
    const int id = int(threadIdx.x), heads = p.d / D;
    const int window = int(blockIdx.x) / heads, head = int(blockIdx.x) % heads;
    _Pragma("unroll")
    for (int part = 0; part < 3; ++part) {
        _Pragma("unroll")
        for (int e = id; e < 64 * 3; e += 128) {
            const int token = e / 3, c = 8 * (e % 3), shift = part * p.d + head * D + c;
            const uint4 h = *reinterpret_cast<const uint4*>(qkv + audio_row(window, token, p.grid, p.shift) * 3 * p.d + shift);
            if (part < 2) {
                *reinterpret_cast<uint4*>((part ? k : q) + token * S + c) = h;
            } else {
                const unsigned w[4] = {h.x, h.y, h.z, h.w};
                _Pragma("unroll")
                for (int i = 0; i < 8; ++i)
                    reinterpret_cast<unsigned short*>(v)[(c + i) * 64 + token] = (unsigned short)(w[i / 2] >> (16 * (i % 2)));
            }
        }
    }
    // The matmul tiles take 32 channels. The last eight are zero.
    *reinterpret_cast<uint4*>((id < 64 ? q : k) + (id % 64) * S + D) = make_uint4(0, 0, 0, 0);
    if (id < 225) position[id] = rel[head * 225 + id];
    if (id + 128 < 225) position[id + 128] = rel[head * 225 + id + 128];
    __syncthreads();

    const int warp = id / 32, group = id % 32 / 4, pair = 2 * (id % 4);
    const float scale = rsqrtf(float(D));
    RowA qa[2];
    tfwmma::load_matrix_sync(qa[0], q + warp * 16 * S, S);
    tfwmma::load_matrix_sync(qa[1], q + warp * 16 * S + 16, S);
    Tile s[8];
    float peak[2] = {-1e20f, -1e20f}, total[2] = {0.0f, 0.0f};
    _Pragma("unroll")
    for (int n = 0; n < 8; ++n) {
        tfwmma::fill_fragment(s[n], 0.0f);
        _Pragma("unroll")
        for (int f = 0; f < 2; ++f) {
            ColB kb;
            tfwmma::load_matrix_sync(kb, k + n * 8 * S + 16 * f, S);
            tfwmma::mma_sync(s[n], qa[f], kb, s[n]);
        }
        _Pragma("unroll")
        for (int e = 0; e < 4; ++e) {
            s[n].x[e] = s[n].x[e] * scale + swin_bias(position, p, window, 16 * warp + group + 8 * (e / 2), 8 * n + pair + e % 2);
            peak[e / 2] = fmaxf(peak[e / 2], s[n].x[e]);
        }
    }
    peak[0] = row_max(peak[0]);
    peak[1] = row_max(peak[1]);
    _Pragma("unroll")
    for (int n = 0; n < 8; ++n)
        _Pragma("unroll")
        for (int e = 0; e < 4; ++e) total[e / 2] += s[n].x[e] = expf(s[n].x[e] - peak[e / 2]);
    total[0] = 1.0f / row_sum(total[0]);
    total[1] = 1.0f / row_sum(total[1]);
    Tile o[D / 8];
    _Pragma("unroll")
    for (int f = 0; f < D / 8; ++f) tfwmma::fill_fragment(o[f], 0.0f);
    _Pragma("unroll")
    for (int n = 0; n < 4; ++n) {
        RowA weights;
        _Pragma("unroll")
        for (int e = 0; e < 8; ++e) weights.x[e] = __float2half_rn(s[2 * n + e / 4].x[e % 4] * total[e % 4 / 2]);
        _Pragma("unroll")
        for (int f = 0; f < D / 8; ++f) {
            ColB vb;
            tfwmma::load_matrix_sync(vb, v + f * 8 * 64 + 16 * n, 64);
            tfwmma::mma_sync(o[f], weights, vb, o[f]);
        }
    }
    _Pragma("unroll")
    for (int h = 0; h < 2; ++h) {
        const int row = audio_row(window, 16 * warp + group + 8 * h, p.grid, p.shift);
        _Pragma("unroll")
        for (int f = 0; f < D / 8; ++f) store_rows(out + row * p.d + head * D + 8 * f, o[f], h, 1.0f);
    }
}

// 64 queries of one head, 64 channels, 16 queries per warp. The block stages 64 keys and values at a
// time, and weights are kept relative to the largest score so far.
extern "C" __global__ __launch_bounds__(128) void clap_text_attn(
    const Half* qkv, const float*, const float*, const int* mask,
    Half* out, const void*, const void*, Params p)
{
    constexpr int D = 64;
    __shared__ __align__(16) Half q[64 * D];
    __shared__ __align__(16) Half k[64 * D];
    __shared__ __align__(16) Half v[64 * D];
    __shared__ int live[64];
    const int id = int(threadIdx.x), warp = id / 32, group = id % 32 / 4, pair = 2 * (id % 4);
    const int heads = p.d / D, tiles = (p.seq + 63) / 64;
    const int start = int(blockIdx.x) % tiles * 64, first = start + 16 * warp;
    const int head = int(blockIdx.x) / tiles % heads, sample = int(blockIdx.x) / tiles / heads;
    const Half* x = qkv + size_t(sample) * p.seq * 3 * p.d + head * D;
    mask += size_t(sample) * p.seq * 3 + 2;
    _Pragma("unroll")
    for (int e = id; e < 64 * 8; e += 128)
        reinterpret_cast<uint4*>(q)[e] = *reinterpret_cast<const uint4*>(x + min(start + e / 8, p.seq - 1) * 3 * p.d + 8 * (e % 8));

    const float scale = rsqrtf(float(D));
    RowA qa[D / 16];
    Tile o[D / 8];
    _Pragma("unroll")
    for (int f = 0; f < D / 8; ++f) tfwmma::fill_fragment(o[f], 0.0f);
    float peak[2] = {-1e20f, -1e20f}, total[2] = {0.0f, 0.0f};
    for (int base = 0; base < p.seq; base += 64) {
        if (base) __syncthreads();
        _Pragma("unroll")
        for (int e = id; e < 64 * 8; e += 128) {
            // Rows past the end repeat the last one, and their keys are not live.
            const Half* row = x + min(base + e / 8, p.seq - 1) * 3 * p.d + 8 * (e % 8);
            reinterpret_cast<uint4*>(k)[e] = *reinterpret_cast<const uint4*>(row + p.d);
            reinterpret_cast<uint4*>(v)[e] = *reinterpret_cast<const uint4*>(row + 2 * p.d);
        }
        if (id < 64) live[id] = base + id < p.seq && mask[min(base + id, p.seq - 1) * 3];
        __syncthreads();
        if (first >= p.seq) continue;
        if (!base)
            _Pragma("unroll")
            for (int f = 0; f < D / 16; ++f) tfwmma::load_matrix_sync(qa[f], q + 16 * warp * D + 16 * f, D);
        for (int n = 0; n < 64 && base + n < p.seq; n += 16) {
            Tile s[2];
            _Pragma("unroll")
            for (int t = 0; t < 2; ++t) {
                tfwmma::fill_fragment(s[t], 0.0f);
                _Pragma("unroll")
                for (int f = 0; f < D / 16; ++f) {
                    ColB kb;
                    tfwmma::load_matrix_sync(kb, k + (n + 8 * t) * D + 16 * f, D);
                    tfwmma::mma_sync(s[t], qa[f], kb, s[t]);
                }
            }
            float next[2] = {peak[0], peak[1]}, mass[2] = {0.0f, 0.0f}, decay[2];
            _Pragma("unroll")
            for (int e = 0; e < 8; ++e) {
                float& score = s[e / 4].x[e % 4];
                score = live[n + 8 * (e / 4) + pair + e % 2] ? score * scale : -1e30f;
                next[e % 4 / 2] = fmaxf(next[e % 4 / 2], score);
            }
            _Pragma("unroll")
            for (int h = 0; h < 2; ++h) {
                next[h] = row_max(next[h]);
                decay[h] = expf(peak[h] - next[h]);
                peak[h] = next[h];
            }
            RowA weights;
            _Pragma("unroll")
            for (int e = 0; e < 8; ++e) {
                const float m = expf(s[e / 4].x[e % 4] - peak[e % 4 / 2]);
                mass[e % 4 / 2] += m;
                weights.x[e] = __float2half_rn(m);
            }
            _Pragma("unroll")
            for (int h = 0; h < 2; ++h) total[h] = fmaf(total[h], decay[h], row_sum(mass[h]));
            _Pragma("unroll")
            for (int f = 0; f < D / 8; ++f) {
                tfwmma::fragment<tfwmma::matrix_b, 16, 8, 16, half, tfwmma::row_major> vb;
                tfwmma::load_matrix_sync(vb, v + n * D + 8 * f, D);
                _Pragma("unroll")
                for (int e = 0; e < 4; ++e) o[f].x[e] *= decay[e / 2];
                tfwmma::mma_sync(o[f], weights, vb, o[f]);
            }
        }
    }
    _Pragma("unroll")
    for (int h = 0; h < 2; ++h) {
        const int token = first + group + 8 * h;
        if (token >= p.seq) continue;
        const float inv = 1.0f / fmaxf(total[h], 1e-20f);
        _Pragma("unroll")
        for (int f = 0; f < D / 8; ++f)
            store_rows(out + (size_t(sample) * p.seq + token) * p.d + head * D + 8 * f, o[f], h, inv);
    }
}

// GPU-native batched 1024-pt Radix-2 FFT + Hann + 64-bin Log-Mel spectrogram for CLAP short clips.
// Grid: (1001, batch, 1), Block: (256, 1, 1). Writes channel 0 of [batch, 4, 1001, 64] FP32.
extern "C" __global__ __launch_bounds__(256) void clap_pcm_to_mel(
    const float* __restrict__ pcm,
    const int* __restrict__ lengths,
    const float* __restrict__ mel_fb,
    const int* __restrict__ mel_lo,
    const int* __restrict__ mel_hi,
    float* __restrict__ out_mel,
    int max_len)
{
    __shared__ float sr[1024];
    __shared__ float si[1024];
    const int tid = (int)threadIdx.x;
    const int frame = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int L = lengths[b];
    const float* src = pcm + (size_t)b * (size_t)max_len;
    const int valid = (480000 / L) * L;
    const int base = frame * 480 - 512;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int n = tid + p * 256;
        int idx = base + n;
        if (idx < 0) idx = -idx;
        else if (idx >= 480000) idx = 959998 - idx;
        const float s = (idx < valid) ? src[idx % L] : 0.0f;
        const float win = 0.5f * (1.0f - __cosf(6.28318530717958647692f * (float)n * (1.0f / 1024.0f)));
        const int br = (int)(__brev((unsigned int)n) >> 22);
        sr[br] = s * win;
        si[br] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 10; ++s) {
        const int m = 1 << s;
        const int mask = m - 1;
        const float inv_m = -3.14159265358979323846f / (float)m;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int bf = tid + p * 256;
            const int grp = bf >> s;
            const int j = bf & mask;
            const int i0 = (grp << (s + 1)) + j;
            const int i1 = i0 + m;
            float wi, wr;
            __sincosf(inv_m * (float)j, &wi, &wr);
            const float ar = sr[i0], ai = si[i0];
            const float br_v = sr[i1], bi_v = si[i1];
            const float tr = wr * br_v - wi * bi_v;
            const float ti = wr * bi_v + wi * br_v;
            sr[i0] = ar + tr;
            si[i0] = ai + ti;
            sr[i1] = ar - tr;
            si[i1] = ai - ti;
        }
        __syncthreads();
    }

    sr[tid] = sr[tid] * sr[tid] + si[tid] * si[tid];
    sr[tid + 256] = sr[tid + 256] * sr[tid + 256] + si[tid + 256] * si[tid + 256];
    if (tid == 0) sr[512] = sr[512] * sr[512] + si[512] * si[512];
    __syncthreads();

    if (tid < 64) {
        const int lo = mel_lo[tid];
        const int hi = mel_hi[tid];
        const float* row = mel_fb + tid * 513;
        float acc = 0.0f;
        for (int k = lo; k <= hi; ++k) acc += sr[k] * row[k];
        out_mel[((size_t)b * 4 * 1001 + frame) * 64 + tid] = 10.0f * log10f(fmaxf(1e-10f, acc));
    }
}

// Convert GPU input_ids (i32/i64) + optional attention_mask into [B, seq, 3] int32 (id, roberta_pos, mask).
// Grid: (batch, 1, 1), Block: (512, 1, 1).
extern "C" __global__ __launch_bounds__(512) void clap_prep_tokens(
    const void* __restrict__ ids_ptr,
    const void* __restrict__ mask_ptr,
    int* __restrict__ out_tokens,
    int seq,
    int ids_is_i64,
    int mask_elem_bytes)
{
    __shared__ int wsum[16];
    const int tid = (int)threadIdx.x;
    const int b = (int)blockIdx.x;
    const size_t idx = (size_t)b * (size_t)seq + (size_t)tid;
    int id = 1;
    if (tid < seq) {
        id = ids_is_i64
            ? (int)(reinterpret_cast<const long long*>(ids_ptr)[idx])
            : reinterpret_cast<const int*>(ids_ptr)[idx];
        if (id < 0 || id >= 50265) id = 1;
    }
    const int nonpad = (tid < seq && id != 1) ? 1 : 0;
    int v = nonpad;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, v, d);
        if ((tid & 31) >= d) v += n;
    }
    if ((tid & 31) == 31) wsum[tid >> 5] = v;
    __syncthreads();
    if (tid < 16) {
        int wv = wsum[tid];
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int n = __shfl_up_sync(0xffffu, wv, d);
            if (tid >= d) wv += n;
        }
        wsum[tid] = wv;
    }
    __syncthreads();
    if (tid >= seq) return;
    const int prefix = v + ((tid >= 32) ? wsum[(tid >> 5) - 1] : 0);
    const int pos = nonpad ? min(prefix + 1, 513) : 1;
    int m = nonpad;
    if (mask_ptr && mask_elem_bytes == 1) {
        m = reinterpret_cast<const unsigned char*>(mask_ptr)[idx] != 0 ? 1 : 0;
    } else if (mask_ptr && mask_elem_bytes == 4) {
        m = reinterpret_cast<const int*>(mask_ptr)[idx] != 0 ? 1 : 0;
    } else if (mask_ptr && mask_elem_bytes == 8) {
        m = reinterpret_cast<const long long*>(mask_ptr)[idx] != 0 ? 1 : 0;
    }
    out_tokens[3 * idx + 0] = id;
    out_tokens[3 * idx + 1] = pos;
    out_tokens[3 * idx + 2] = m;
}

// Stage GPU mel features (FP16 or FP32) into buffers[Input] FP32 [B, 4, 1001, 64].
// When fusion==0, only crop 0 per batch item is copied (16016 float4s/sample).
extern "C" __global__ __launch_bounds__(256) void clap_prep_audio(
    const void* __restrict__ mel_ptr,
    float* __restrict__ out_mel,
    int batch,
    int mel_crops,
    int mel_is_f16,
    int fusion)
{
    constexpr int kCropVec4 = (1001 * 64) / 4; // 16016
    const int crops_to_copy = fusion ? 4 : 1;
    const int total = batch * crops_to_copy * kCropVec4;
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= total) return;
    const int vec_in_crop = i % kCropVec4;
    const int tmp = i / kCropVec4;
    const int c = tmp % crops_to_copy;
    const int b = tmp / crops_to_copy;
    const size_t src_v = ((size_t)b * (size_t)mel_crops + (size_t)c) * kCropVec4 + (size_t)vec_in_crop;
    const size_t dst_v = ((size_t)b * 4u + (size_t)c) * kCropVec4 + (size_t)vec_in_crop;
    float4 v;
    if (mel_is_f16) {
        v = tf_unpack_half4_u2(reinterpret_cast<const uint2*>(mel_ptr)[src_v]);
    } else {
        v = reinterpret_cast<const float4*>(mel_ptr)[src_v];
    }
    reinterpret_cast<float4*>(out_mel)[dst_v] = v;
}

// Convert GPU flags (null/bool/i32/i64) into int32 buffers[Flags] (Grid 1, Block 32).
extern "C" __global__ __launch_bounds__(32) void clap_prep_flags(
    const void* __restrict__ flags_ptr,
    int* __restrict__ out_flags,
    int batch,
    int elem_bytes)
{
    const int b = (int)threadIdx.x;
    if (b >= batch) return;
    int v = 0;
    if (flags_ptr && elem_bytes == 1) {
        v = reinterpret_cast<const unsigned char*>(flags_ptr)[b] != 0 ? 1 : 0;
    } else if (flags_ptr && elem_bytes == 4) {
        v = reinterpret_cast<const int*>(flags_ptr)[b] != 0 ? 1 : 0;
    } else if (flags_ptr && elem_bytes == 8) {
        v = reinterpret_cast<const long long*>(flags_ptr)[b] != 0 ? 1 : 0;
    }
    out_flags[b] = v;
}

// Vectorized FP32 -> FP16 cast for [N] elements (N % 4 == 0).
extern "C" __global__ __launch_bounds__(256) void clap_cast_f32_to_f16(
    const float* __restrict__ src,
    Half* __restrict__ dst,
    int n_vec4)
{
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    reinterpret_cast<uint2*>(dst)[i] = make_uint2(
        tf_pack_f32x2_to_f16x2(v.x, v.y),
        tf_pack_f32x2_to_f16x2(v.z, v.w));
}

// Vectorized FP16 -> FP32 cast for [N] elements (N % 4 == 0).
extern "C" __global__ __launch_bounds__(256) void clap_cast_f16_to_f32(
    const Half* __restrict__ src,
    float* __restrict__ dst,
    int n_vec4)
{
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= n_vec4) return;
    reinterpret_cast<float4*>(dst)[i] = tf_unpack_half4_u2(reinterpret_cast<const uint2*>(src)[i]);
}

// 1-warp-per-row, 4-warps-per-block zero-barrier zero-SMEM fused residual+bias+PostLN for D=768 (mode==2).
// Grid: ((rows + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void clap_norm_w1_768(
    const Half* __restrict__ input,
    Half* __restrict__ output,
    const float* __restrict__ w,
    const float* __restrict__ b,
    Half* __restrict__ state,
    const float* __restrict__ bias,
    const void*,
    Params p)
{
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= p.rows) return;
    const size_t base = (size_t)row * 768u;
    float4 v[6];
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int q = lane + j * 32;
        const size_t i = base + (size_t)(4 * q);
        v[j] = add4(add4(load4(input + i), reinterpret_cast<const float4*>(bias)[q]), load4(state + i));
        sum += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float mean = sum * (1.0f / 768.0f);
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        v[j] = make_float4(v[j].x - mean, v[j].y - mean, v[j].z - mean, v[j].w - mean);
        sq += (v[j].x * v[j].x + v[j].y * v[j].y) + (v[j].z * v[j].z + v[j].w * v[j].w);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    const float inv = rsqrtf(sq * (1.0f / 768.0f) + p.eps);
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        const int q = lane + j * 32;
        const float4 g = reinterpret_cast<const float4*>(w)[q];
        const float4 bb = reinterpret_cast<const float4*>(b)[q];
        store4(output + base + (size_t)(4 * q),
               make_float4(fmaf(v[j].x * inv, g.x, bb.x),
                           fmaf(v[j].y * inv, g.y, bb.y),
                           fmaf(v[j].z * inv, g.z, bb.z),
                           fmaf(v[j].w * inv, g.w, bb.w)));
    }
}
