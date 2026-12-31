// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include <math_constants.h>
using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
#define KERNEL extern "C" __global__ __launch_bounds__(128)
#define INLINE __device__ __forceinline__
#define GLOBAL
#define B(i)
#define PARAM(T, n, i) T n
#define IDS
#define INDEX int(blockIdx.x * blockDim.x + threadIdx.x)
#define LANE int(threadIdx.x & 31)
#define WARP_SUM(v) vox_warp_sum(v)
#define TO_HALF(v) __float2half_rn(v)
#define TO_FLOAT(v) __half2float(v)
#define FLOAT_BITS(v) __uint_as_float(v)
#define HALF_BITS(v) __ushort_as_half(v)
#define MIN min
#define MAX fmaxf
#define FMA fmaf
#define EXP expf
#define RSQRT rsqrtf
#define SIN sinf
#define COS cosf
#define TANH tanhf
#define RINT rintf
#ifndef INFINITY
#define INFINITY CUDART_INF_F
#endif

INLINE float vox_warp_sum(float v) {
    for (int step = 16; step > 0; step >>= 1) v += __shfl_xor_sync(0xffffffffu, v, step);
    return v;
}

struct Cast { int count; };
KERNEL void vox_cast(GLOBAL const float* src B(0), GLOBAL half* dst B(1),
                     PARAM(Cast, p, 2) IDS) {
    if (INDEX < p.count) dst[INDEX] = TO_HALF(src[INDEX]);
}

struct Matrix { int n, k, format, escapes; };

INLINE float quant_value(GLOBAL const uchar* w, GLOBAL const uchar* low,
                         int i, int format) {
    if (format == 0) return TO_FLOAT(((GLOBAL const half*) w)[i]);
    if (format == 2) {
        uint code = uint(w[i] ^ 128);
        return FLOAT_BITS(0x4b000000u | code) - 8388736.0f;
    }
    uint nibble = (uint((format == 3 ? w : low)[i >> 1]) >> ((i & 1) * 4)) & 15u;
    if (format == 3) return FLOAT_BITS(0x4b000000u | nibble) - 8388616.0f;
    uint hi = w[i];
    return TO_FLOAT(HALF_BITS(ushort(((hi & 128u) << 8) | ((hi & 127u) << 7) | (nibble << 3))));
}

INLINE float vox_dot4_q8(uint bits, float4 x) {
    float d = (FLOAT_BITS(0x4b000000u | ((bits & 255u) ^ 128u)) - 8388736.0f) * x.x;
    d = FMA(FLOAT_BITS(0x4b000000u | (((bits >> 8) & 255u) ^ 128u)) - 8388736.0f, x.y, d);
    d = FMA(FLOAT_BITS(0x4b000000u | (((bits >> 16) & 255u) ^ 128u)) - 8388736.0f, x.z, d);
    return FMA(FLOAT_BITS(0x4b000000u | ((bits >> 24) ^ 128u)) - 8388736.0f, x.w, d);
}

INLINE float vox_dot8_q4(uint bits, float4 x0, float4 x1) {
    float d = (FLOAT_BITS(0x4b000000u | (bits & 15u)) - 8388616.0f) * x0.x;
    d = FMA(FLOAT_BITS(0x4b000000u | ((bits >> 4) & 15u)) - 8388616.0f, x0.y, d);
    d = FMA(FLOAT_BITS(0x4b000000u | ((bits >> 8) & 15u)) - 8388616.0f, x0.z, d);
    d = FMA(FLOAT_BITS(0x4b000000u | ((bits >> 12) & 15u)) - 8388616.0f, x0.w, d);
    d = FMA(FLOAT_BITS(0x4b000000u | ((bits >> 16) & 15u)) - 8388616.0f, x1.x, d);
    d = FMA(FLOAT_BITS(0x4b000000u | ((bits >> 20) & 15u)) - 8388616.0f, x1.y, d);
    d = FMA(FLOAT_BITS(0x4b000000u | ((bits >> 24) & 15u)) - 8388616.0f, x1.z, d);
    return FMA(FLOAT_BITS(0x4b000000u | ((bits >> 28) & 15u)) - 8388616.0f, x1.w, d);
}

INLINE float vox_bf12_val(uint hi, uint nib) {
    return TO_FLOAT(HALF_BITS(ushort(((hi & 128u) << 8) | ((hi & 127u) << 7) | (nib << 3))));
}

INLINE float vox_dot4_bf12(uint hi4, uint lo4, float4 x) {
    float d = vox_bf12_val(hi4 & 255u, lo4 & 15u) * x.x;
    d = FMA(vox_bf12_val((hi4 >> 8) & 255u, (lo4 >> 4) & 15u), x.y, d);
    d = FMA(vox_bf12_val((hi4 >> 16) & 255u, (lo4 >> 8) & 15u), x.z, d);
    return FMA(vox_bf12_val(hi4 >> 24, (lo4 >> 12) & 15u), x.w, d);
}

// A warp loads contiguous vectorized weight and activation lanes for each row.
KERNEL void vox_matvec(
    GLOBAL const float* x B(0), GLOBAL const uchar* w B(1), GLOBAL const uchar* low B(2),
    GLOBAL const half* scale B(3), GLOBAL const uint* rows B(4), GLOBAL const ushort* cols B(5),
    GLOBAL const half* esc B(6), GLOBAL float* y B(7), PARAM(Matrix, p, 8) IDS) {
    int row = INDEX >> 5;
    if (row >= p.n) return;
    float sum = 0.0f;
    size_t offset = size_t(row) * size_t(p.k);
#if __CUDA_ARCH__ >= 700
    if (p.format == 0 && (p.k & 7) == 0) {
        GLOBAL const half* wr = reinterpret_cast<GLOBAL const half*>(w) + offset;
        for (int col = LANE * 8; col < p.k; col += 256) {
            uint4 w4 = *reinterpret_cast<GLOBAL const uint4*>(wr + col);
            float4 x0 = *reinterpret_cast<GLOBAL const float4*>(x + col);
            float4 x1 = *reinterpret_cast<GLOBAL const float4*>(x + col + 4);
            half2 h0 = *reinterpret_cast<const half2*>(&w4.x);
            half2 h1 = *reinterpret_cast<const half2*>(&w4.y);
            half2 h2 = *reinterpret_cast<const half2*>(&w4.z);
            half2 h3 = *reinterpret_cast<const half2*>(&w4.w);
            sum = FMA(__low2float(h0), x0.x, sum);
            sum = FMA(__high2float(h0), x0.y, sum);
            sum = FMA(__low2float(h1), x0.z, sum);
            sum = FMA(__high2float(h1), x0.w, sum);
            sum = FMA(__low2float(h2), x1.x, sum);
            sum = FMA(__high2float(h2), x1.y, sum);
            sum = FMA(__low2float(h3), x1.z, sum);
            sum = FMA(__high2float(h3), x1.w, sum);
        }
    } else
#endif
#if __CUDA_ARCH__ >= 800
    if (p.format == 2 && (p.k & 31) == 0) {
        GLOBAL const uchar* wr = w + offset;
        GLOBAL const half* sr = scale + (offset >> 5);
        for (int col = LANE * 16; col < p.k; col += 512) {
            uint4 w4 = *reinterpret_cast<GLOBAL const uint4*>(wr + col);
            float s = TO_FLOAT(sr[col >> 5]);
            float4 x0 = *reinterpret_cast<GLOBAL const float4*>(x + col);
            float4 x1 = *reinterpret_cast<GLOBAL const float4*>(x + col + 4);
            float4 x2 = *reinterpret_cast<GLOBAL const float4*>(x + col + 8);
            float4 x3 = *reinterpret_cast<GLOBAL const float4*>(x + col + 12);
            float d = vox_dot4_q8(w4.x, x0) + vox_dot4_q8(w4.y, x1)
                    + vox_dot4_q8(w4.z, x2) + vox_dot4_q8(w4.w, x3);
            sum = FMA(s, d, sum);
        }
    } else if (p.format == 3 && (p.k & 31) == 0) {
        GLOBAL const uchar* wr = w + (offset >> 1);
        GLOBAL const half* sr = scale + (offset >> 5);
        for (int col = LANE * 16; col < p.k; col += 512) {
            uint2 w2 = *reinterpret_cast<GLOBAL const uint2*>(wr + (col >> 1));
            float s = TO_FLOAT(sr[col >> 5]);
            float4 x0 = *reinterpret_cast<GLOBAL const float4*>(x + col);
            float4 x1 = *reinterpret_cast<GLOBAL const float4*>(x + col + 4);
            float4 x2 = *reinterpret_cast<GLOBAL const float4*>(x + col + 8);
            float4 x3 = *reinterpret_cast<GLOBAL const float4*>(x + col + 12);
            float d = vox_dot8_q4(w2.x, x0, x1) + vox_dot8_q4(w2.y, x2, x3);
            sum = FMA(s, d, sum);
        }
    } else if (p.format == 1 && (p.k & 7) == 0) {
        GLOBAL const uchar* wr = w + offset;
        GLOBAL const uchar* lr = low + (offset >> 1);
        for (int col = LANE * 8; col < p.k; col += 256) {
            uint2 hi8 = *reinterpret_cast<GLOBAL const uint2*>(wr + col);
            uint lo8 = *reinterpret_cast<GLOBAL const uint*>(lr + (col >> 1));
            float4 x0 = *reinterpret_cast<GLOBAL const float4*>(x + col);
            float4 x1 = *reinterpret_cast<GLOBAL const float4*>(x + col + 4);
            sum += vox_dot4_bf12(hi8.x, lo8 & 65535u, x0)
                 + vox_dot4_bf12(hi8.y, lo8 >> 16, x1);
        }
    } else
#else
    // Compact 4-weight Q8 / 8-weight Q4 vectorized GEMV for 64KB-RF Pascal/Turing (sm_61/75):
    // 4x-8x fewer global loads than scalar with minimal register footprint (zero occupancy cliff).
    if (p.format == 2 && (p.k & 31) == 0) {
        GLOBAL const uint* wr = reinterpret_cast<GLOBAL const uint*>(w + offset);
        GLOBAL const half* sr = scale + (offset >> 5);
        int n4 = p.k >> 2;
        for (int j = LANE; j < n4; j += 32) {
            float s = TO_FLOAT(sr[j >> 3]);
            float4 xv = *reinterpret_cast<GLOBAL const float4*>(x + (j << 2));
            sum = FMA(s, vox_dot4_q8(wr[j], xv), sum);
        }
    } else if (p.format == 3 && (p.k & 31) == 0) {
        GLOBAL const uint* wr = reinterpret_cast<GLOBAL const uint*>(w + (offset >> 1));
        GLOBAL const half* sr = scale + (offset >> 5);
        int n8 = p.k >> 3;
        for (int j = LANE; j < n8; j += 32) {
            float s = TO_FLOAT(sr[j >> 2]);
            int c = j << 3;
            float4 x0 = *reinterpret_cast<GLOBAL const float4*>(x + c);
            float4 x1 = *reinterpret_cast<GLOBAL const float4*>(x + c + 4);
            sum = FMA(s, vox_dot8_q4(wr[j], x0, x1), sum);
        }
    } else
#endif
    {
        for (int col = LANE; col < p.k; col += 32) {
            int i = int(offset) + col;
            float value = quant_value(w, low, i, p.format);
            if (p.format >= 2) value *= TO_FLOAT(scale[i >> 5]);
            sum = FMA(value, x[col], sum);
        }
    }
    if (p.format == 1) {
        uint start = MIN(rows[row], uint(p.escapes)), end = MIN(rows[row + 1], uint(p.escapes));
        for (uint j = start + LANE; j < end; j += 32) {
            uint col = cols[j];
            if (col < uint(p.k)) sum = FMA(TO_FLOAT(esc[j]), x[col], sum);
        }
    }
    sum = WARP_SUM(sum);
    if (LANE == 0) y[row] = sum;
}

KERNEL void vox_unpack(
    GLOBAL const uchar* w B(0), GLOBAL const uchar* low B(1), GLOBAL const half* scale B(2),
    GLOBAL half* dst B(3), PARAM(Matrix, p, 4) IDS) {
    int i = INDEX;
    if (i >= p.n * p.k) return;
    float value = quant_value(w, low, i, p.format);
    if (p.format >= 2) value *= TO_FLOAT(scale[i >> 5]);
    dst[i] = TO_HALF(value);
}

KERNEL void vox_escapes(
    GLOBAL const uint* rows B(0), GLOBAL const ushort* cols B(1), GLOBAL const half* esc B(2),
    GLOBAL half* dst B(3), PARAM(Matrix, p, 4) IDS) {
    int row = INDEX >> 5;
    if (row >= p.n) return;
    uint start = MIN(rows[row], uint(p.escapes)), end = MIN(rows[row + 1], uint(p.escapes));
    for (uint j = start + LANE; j < end; j += 32) {
        uint col = cols[j];
        if (col < uint(p.k)) dst[row * p.k + col] = esc[j];
    }
}

struct Norm { int rows, dim; float eps; };
KERNEL void vox_rms(
    GLOBAL const float* x B(0), GLOBAL const float* weight B(1), GLOBAL float* y B(2),
    PARAM(Norm, p, 3) IDS) {
    int row = INDEX >> 5;
    if (row >= p.rows) return;
    int off = row * p.dim;
    float sum = 0;
    for (int i = LANE; i < p.dim; i += 32) sum = FMA(x[off + i], x[off + i], sum);
    float gain = RSQRT(WARP_SUM(sum) / float(p.dim) + p.eps);
    for (int i = LANE; i < p.dim; i += 32) y[off + i] = x[off + i] * gain * weight[i];
}

INLINE float silu(float v) { return v / (1.0f + EXP(-v)); }

enum MixOp { Copy, Zero, Add, Bias, Silu, Swiglu, Fsq, Snake, FilmSnake, Tanh };
struct Mix { int rows, dim, op; float scale; };
KERNEL void vox_mix(
    GLOBAL const float* a B(0), GLOBAL const float* b B(1), GLOBAL const float* c B(2),
    GLOBAL const float* d B(3), GLOBAL float* y B(4), PARAM(Mix, p, 5) IDS) {
    int i = INDEX;
    if (i >= p.rows * p.dim) return;
    int ch = i % p.dim;
    float v;
    switch (p.op) {
        case Zero: v = 0; break;
        case Add: v = FMA(b[i], p.scale, a[i]); break;
        case Bias: v = a[i] + b[ch]; break;
        case Silu: v = silu(a[i]); break;
        case Swiglu: {
            int offset = (i / p.dim) * (2 * p.dim) + ch;
            v = silu(a[offset]) * a[offset + p.dim]; break;
        }
        case Fsq: v = RINT(TANH(a[i]) * p.scale) / p.scale; break;
        case Snake:
        case FilmSnake: {
            v = p.op == FilmSnake ? FMA(a[i], c[ch], d[ch]) : a[i];
            float alpha = b[ch];
            float s = SIN(alpha * v);
            v += (s * s) / (alpha + 1e-9f);
            break;
        }
        case Tanh: v = TANH(a[i]); break;
        default: v = a[i]; break;
    }
    y[i] = v;
}

struct Position { int value; };
KERNEL void vox_position(GLOBAL int* dst B(0), PARAM(Position, p, 1) IDS) {
    if (INDEX == 0) *dst = p.value;
}

struct Embed { int id, dim; float scale; };
KERNEL void vox_embed(
    GLOBAL const half* weights B(0), GLOBAL float* y B(1), PARAM(Embed, p, 2) IDS) {
    int i = INDEX;
    if (i < p.dim) y[i] = TO_FLOAT(weights[p.id * p.dim + i]) * p.scale;
}

// Q has H heads even when H*128 differs from the residual width. KV stores
// [time, key/value, KV head, 128], so each warp reads contiguous head slices.
struct Project { int rows, heads, kv, rotary, causal, keys; };
KERNEL void vox_project(
    GLOBAL const float* qkv B(0), GLOBAL const float* rope B(1), GLOBAL const int* pos B(2),
    GLOBAL float* q B(3), GLOBAL half* cache B(4), PARAM(Project, p, 5) IDS) {
    int width = (p.heads + 2 * p.kv) * 128;
    int i = INDEX;
    if (i >= p.rows * width) return;
    int row = i / width, feature = i % width, channel = feature & 127;
    int time = p.causal ? *pos + row : row;
    float v = qkv[i];
    if (feature < (p.heads + p.kv) * 128 && p.rotary) {
        int phase = ((p.causal ? time : row % p.keys) * 64 + (channel & 63)) * 2;
        float pair = qkv[i + (channel < 64 ? 64 : -64)];
        v = FMA(channel < 64 ? -pair : pair, rope[phase + 1], v * rope[phase]);
    }
    if (feature < p.heads * 128) {
        q[row * p.heads * 128 + feature] = v;
    } else {
        cache[time * p.kv * 256 + feature - p.heads * 128] = TO_HALF(v);
    }
}

struct Attention { int rows, heads, kv, causal, keys, splits; };
KERNEL void vox_attention(
    GLOBAL const float* q B(0), GLOBAL const half* cache B(1), GLOBAL const int* pos B(2),
    GLOBAL float* partial B(3), GLOBAL float* result B(4), PARAM(Attention, p, 5) IDS) {
    int task = INDEX >> 5;
    if (task >= p.rows * p.heads * p.splits) return;
    int query = task / p.splits, split = task % p.splits;
    int row = query / p.heads, head = query % p.heads;
    int kv_head = head / (p.heads / p.kv);
    int keys = p.causal ? *pos + row + 1 : p.keys;
    int start = (split * keys) / p.splits, end = ((split + 1) * keys) / p.splits;
    int batch_start = p.causal ? 0 : (row / p.keys) * p.keys;
    int lane = LANE;
    GLOBAL const float* qr = q + query * 128 + lane;
    float q0 = qr[0], q1 = qr[32], q2 = qr[64], q3 = qr[96];
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0, den = 0, maximum = -INFINITY;
    for (int i = start; i < end; ++i) {
        GLOBAL const half* k = cache + ((batch_start + i) * p.kv * 2 + kv_head) * 128 + lane;
        float score = q0 * TO_FLOAT(k[0]) + q1 * TO_FLOAT(k[32])
                    + q2 * TO_FLOAT(k[64]) + q3 * TO_FLOAT(k[96]);
        score = WARP_SUM(score) * 0.08838834765f;
        float next = MAX(score, maximum);
        float keep = EXP(maximum - next), add = EXP(score - next);
        GLOBAL const half* v = k + p.kv * 128;
        acc0 = FMA(add, TO_FLOAT(v[0]), acc0 * keep);
        acc1 = FMA(add, TO_FLOAT(v[32]), acc1 * keep);
        acc2 = FMA(add, TO_FLOAT(v[64]), acc2 * keep);
        acc3 = FMA(add, TO_FLOAT(v[96]), acc3 * keep);
        den = den * keep + add;
        maximum = next;
    }
    if (p.splits == 1) {
        GLOBAL float* dst = result + query * 128 + lane;
        dst[0] = acc0 / den; dst[32] = acc1 / den;
        dst[64] = acc2 / den; dst[96] = acc3 / den;
    } else {
        GLOBAL float* dst = partial + task * 130;
        dst[lane] = acc0; dst[lane + 32] = acc1;
        dst[lane + 64] = acc2; dst[lane + 96] = acc3;
        if (lane == 0) { dst[128] = maximum; dst[129] = den; }
    }
}

KERNEL void vox_merge(
    GLOBAL const float* partial B(0), GLOBAL float* result B(1),
    PARAM(Attention, p, 2) IDS) {
    int i = INDEX;
    if (i >= p.rows * p.heads * 128) return;
    int ch = i % 128;
    GLOBAL const float* src = partial + (i / 128) * p.splits * 130;
    float maximum = -INFINITY;
    for (int s = 0; s < p.splits; ++s) maximum = MAX(maximum, src[s * 130 + 128]);
    float out = 0, den = 0;
    for (int s = 0; s < p.splits; ++s) {
        GLOBAL const float* part = src + s * 130;
        float gain = EXP(part[128] - maximum);
        out = FMA(part[ch], gain, out);
        den = FMA(part[129], gain, den);
    }
    result[i] = out / den;
}

struct Time { int dim; float time, delta; };
KERNEL void vox_time(GLOBAL float* time B(0), GLOBAL float* delta B(1),
                    PARAM(Time, p, 2) IDS) {
    int i = INDEX;
    if (i >= p.dim) return;
    int half_dim = p.dim / 2;
    float freq = 1000.0f * EXP(-9.210340372f * float(i % half_dim) / float(half_dim - 1));
    // The Euler schedule keeps the angles small. Use the hardware functions
    // without the general libdevice range-reduction path.
    time[i] = i < half_dim ? __sinf(p.time * freq) : __cosf(p.time * freq);
    delta[i] = i < half_dim ? __sinf(p.delta * freq) : __cosf(p.delta * freq);
}

struct Euler { int count; float delta; };
KERNEL void vox_euler(
    GLOBAL const float* velocity B(0), GLOBAL const float* cfg B(1), GLOBAL float* latent B(2),
    PARAM(Euler, p, 3) IDS) {
    float dot = 0, norm = 0;
    for (int i = LANE; i < p.count; i += 32) {
        float neg = velocity[p.count + i];
        dot = FMA(velocity[i], neg, dot);
        norm = FMA(neg, neg, norm);
    }
    float gain = WARP_SUM(dot) / (WARP_SUM(norm) + 1e-8f);
    for (int i = LANE; i < p.count; i += 32) {
        float uncond = velocity[p.count + i] * gain;
        latent[i] -= p.delta * FMA(*cfg, velocity[i] - uncond, uncond);
    }
}

struct Depth { int rows, dim, dilation, pad; };
KERNEL void vox_depth(
    GLOBAL const float* x B(0), GLOBAL const float* hist B(1), GLOBAL const float* w B(2),
    GLOBAL const float* b B(3), GLOBAL float* y B(4), PARAM(Depth, p, 5) IDS) {
    int i = INDEX;
    if (i >= p.rows * p.dim) return;
    int row = i / p.dim, ch = i % p.dim;
    float value = b[ch];
    for (int tap = 0; tap < 7; ++tap) {
        int src = row - p.pad + tap * p.dilation;
        float v = src < 0 ? hist[(src + p.pad) * p.dim + ch] : x[src * p.dim + ch];
        value = FMA(v, w[ch * 7 + tap], value);
    }
    y[i] = value;
}

KERNEL void vox_history(
    GLOBAL const float* x B(0), GLOBAL float* hist B(1), PARAM(Depth, p, 2) IDS) {
    int ch = INDEX;
    if (ch >= p.dim) return;
    for (int t = 0; t < p.pad; ++t) {
        int src = t + p.rows;
        hist[t * p.dim + ch] = src < p.pad ? hist[src * p.dim + ch] : x[(src - p.pad) * p.dim + ch];
    }
}

struct Up { int rows, dim, stride; };
KERNEL void vox_up(
    GLOBAL const float* projected B(0), GLOBAL const float* hist B(1),
    GLOBAL const float* bias B(2), GLOBAL float* y B(3), PARAM(Up, p, 4) IDS) {
    int i = INDEX;
    int hop = p.stride * p.dim;
    if (i >= p.rows * hop) return;
    int row = i / hop, col = i % hop;
    float past = row > 0 ? projected[(2 * row - 1) * hop + col] : hist[col];
    y[i] = projected[2 * row * hop + col] + past + bias[col % p.dim];
}

KERNEL void vox_audio_out(
    GLOBAL const float* x B(0), GLOBAL const float* hist B(1), GLOBAL const half* w B(2),
    GLOBAL const float* bias B(3), GLOBAL float* y B(4), PARAM(Depth, p, 5) IDS) {
    int row = INDEX >> 5;
    if (row >= p.rows) return;
    float sum = 0;
    for (int i = LANE; i < 7 * p.dim; i += 32) {
        int src = row - p.pad + i / p.dim, ch = i % p.dim;
        float value = src < 0 ? hist[(src + p.pad) * p.dim + ch] : x[src * p.dim + ch];
        sum = FMA(value, TO_FLOAT(w[i]), sum);
    }
    sum = WARP_SUM(sum);
    if (LANE == 0) y[row] = TANH(sum + *bias);
}
