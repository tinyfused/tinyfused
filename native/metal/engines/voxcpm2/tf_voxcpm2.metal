// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;
#define KERNEL kernel
#define INLINE inline
#define GLOBAL device
#define B(i) [[buffer(i)]]
#define PARAM(T, n, i) constant T& n [[buffer(i)]]
#define GRID_ID , uint gid [[thread_position_in_grid]]
#define SIMD_LANE , uint simd_lane [[thread_index_in_simdgroup]]
#define IDS GRID_ID SIMD_LANE
#define INDEX int(gid)
#define LANE int(simd_lane)
#define WARP_SUM(v) simd_sum(v)
#define TO_HALF(v) half(v)
#define TO_FLOAT(v) float(v)
#define FLOAT_BITS(v) as_type<float>(v)
#define HALF_BITS(v) as_type<half>(v)
#define MIN min
#define MAX max
#define FMA fma
#define EXP exp
#define RSQRT rsqrt
#define SIN sin
#define COS cos
#define TANH tanh
#define RINT rint

struct Cast { int count; };
KERNEL void vox_cast(GLOBAL const float* src B(0), GLOBAL half* dst B(1),
                     PARAM(Cast, p, 2) GRID_ID) {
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

// A warp loads contiguous weight and activation lanes for each row.
KERNEL void vox_matvec(
    GLOBAL const float* x B(0), GLOBAL const uchar* w B(1), GLOBAL const uchar* low B(2),
    GLOBAL const half* scale B(3), GLOBAL const uint* rows B(4), GLOBAL const ushort* cols B(5),
    GLOBAL const half* esc B(6), GLOBAL float* y B(7), PARAM(Matrix, p, 8) IDS) {
    int row = INDEX >> 5;
    if (row >= p.n) return;
    float sum = 0.0f;
    int offset = row * p.k;
    for (int col = LANE; col < p.k; col += 32) {
        int i = offset + col;
        float value = quant_value(w, low, i, p.format);
        if (p.format >= 2) value *= TO_FLOAT(scale[i >> 5]);
        sum = FMA(value, x[col], sum);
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
    GLOBAL half* dst B(3), PARAM(Matrix, p, 4) GRID_ID) {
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
    GLOBAL const float* d B(3), GLOBAL float* y B(4), PARAM(Mix, p, 5) GRID_ID) {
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
KERNEL void vox_position(GLOBAL int* dst B(0), PARAM(Position, p, 1) GRID_ID) {
    if (INDEX == 0) *dst = p.value;
}

struct Embed { int id, dim; float scale; };
KERNEL void vox_embed(
    GLOBAL const half* weights B(0), GLOBAL float* y B(1), PARAM(Embed, p, 2) GRID_ID) {
    int i = INDEX;
    if (i < p.dim) y[i] = TO_FLOAT(weights[p.id * p.dim + i]) * p.scale;
}

// Q has H heads even when H*128 differs from the residual width. KV stores
// [time, key/value, KV head, 128], so each warp reads contiguous head slices.
struct Project { int rows, heads, kv, rotary, causal, keys; };
KERNEL void vox_project(
    GLOBAL const float* qkv B(0), GLOBAL const float* rope B(1), GLOBAL const int* pos B(2),
    GLOBAL float* q B(3), GLOBAL half* cache B(4), PARAM(Project, p, 5) GRID_ID) {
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
    PARAM(Attention, p, 2) GRID_ID) {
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
                    PARAM(Time, p, 2) GRID_ID) {
    int i = INDEX;
    if (i >= p.dim) return;
    int half_dim = p.dim / 2;
    float freq = 1000.0f * EXP(-9.210340372f * float(i % half_dim) / float(half_dim - 1));
    time[i] = i < half_dim ? SIN(p.time * freq) : COS(p.time * freq);
    delta[i] = i < half_dim ? SIN(p.delta * freq) : COS(p.delta * freq);
}

struct Euler { int count; float delta; };
KERNEL void vox_euler(
    GLOBAL const float* velocity B(0), GLOBAL const float* cfg B(1), GLOBAL float* latent B(2),
    PARAM(Euler, p, 3) SIMD_LANE) {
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
    GLOBAL const float* b B(3), GLOBAL float* y B(4), PARAM(Depth, p, 5) GRID_ID) {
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
    GLOBAL const float* x B(0), GLOBAL float* hist B(1), PARAM(Depth, p, 2) GRID_ID) {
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
    GLOBAL const float* bias B(2), GLOBAL float* y B(3), PARAM(Up, p, 4) GRID_ID) {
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
