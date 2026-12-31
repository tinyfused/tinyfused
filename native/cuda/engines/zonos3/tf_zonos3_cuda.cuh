// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include <math_constants.h>
using uint = unsigned int;
using uchar = unsigned char;

#define GLOBAL
#define LOCAL __shared__
#define INLINE __device__ __forceinline__
#define KERNEL(name) extern "C" __global__ void zs_##name( \
    const uchar* weights, uchar* work, Params p)
#define group blockIdx.x
#define group_y blockIdx.y
#define tid threadIdx.x
#define warp (threadIdx.x / 32)
#define lane (threadIdx.x % 32)
#define BARRIER __syncthreads()
#define UNROLL _Pragma("unroll")
#define EXP expf
#define FMA fmaf
#define LOG1P log1pf
#define MAX max
#define MIN min
#define ABS fabsf
#define RSQRT rsqrtf
#define COS __cosf
#define SIN __sinf
#define POW powf
#define TANH tanhf
#define ERF erff
#define MAKE4 make_float4
#define FLOAT_BITS __uint_as_float
#define INFINITY CUDART_INF_F
INLINE float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}
INLINE float warp_max(float x) {
    for (int offset = 16; offset > 0; offset /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}
INLINE int warp_min(int x) {
#if __CUDA_ARCH__ >= 800
    int r;
    asm("redux.sync.min.s32 %0, %1, 0xffffffff;" : "=r"(r) : "r"(x));
    return r;
#else
    for (int offset = 16; offset > 0; offset /= 2) x = min(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
#endif
}
INLINE uint4 zs_ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
INLINE uint zs_ld_cs_u32(const void* ptr) {
    uint v;
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}
INLINE unsigned short zs_ld_cs_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return v;
}
INLINE float4 zs_ld_evict_last_f4(const void* ptr) {
#if __CUDA_ARCH__ >= 800
    unsigned long long policy;
    float4 v;
    asm volatile(
        "createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n"
        "ld.global.L2::cache_hint.v4.f32 {%1, %2, %3, %4}, [%5], %0;\n"
        : "=l"(policy), "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}
INLINE float warp_xor(float x, uint mask) { return __shfl_xor_sync(0xffffffffu, x, mask); }
struct Params {
    uint u[20];
    int i[8];
    float f[4];
};

#define W(T, n) ((GLOBAL const T*)(weights + p.u[n]))
#define S(T, n) ((GLOBAL T*)(work + p.u[n]))

INLINE float silu(float x) { return x / (1.0f + EXP(-x)); }
INLINE float logistic(float x) { return 1.0f / (1.0f + EXP(-x)); }
INLINE float gelu(float x) { return 0.5f * x * (1.0f + ERF(x * 0.7071067811865475f)); }

// The kernels of the backbone take several rows of input, one per group_y where nothing else is said.
KERNEL(embed) {
    uint col = tid;
    int row = int(group_y), bucket = row - p.i[1];
    GLOBAL const int* ids = S(int, 14) + row * 11;
    GLOBAL float* out = S(float, 17) + row * 1024;
    for (uint j = col; j < 1024; j += 256) {
        float acc = 0.0f;
        if (row == p.i[0]) {
            acc = S(float, 15)[j] + W(float, 16)[j];
        } else if (bucket >= 0 && bucket < 3) {
            acc = float(W(half, 11 + bucket)[p.i[2 + bucket] * 1024 + j]);
        } else {
            for (int cb = 0; cb < 11; ++cb) acc += float(W(half, cb)[ids[cb] * 1024 + j]);
        }
        out[j] = acc;
    }
}

KERNEL(norm) {
    LOCAL float stats_a[8];
    LOCAL float stats_b[8];
    int dim = p.i[0];
    GLOBAL const float* x = S(float, 0) + group * dim;
    GLOBAL float* out = S(float, 1) + group * dim;
    float sum = 0.0f, sq = 0.0f;
    for (int j = int(tid); j < dim; j += 256) {
        float value = x[j];
        sum += value;
        sq = FMA(value, value, sq);
    }
    float part_a = warp_sum(sum), part_b = warp_sum(sq);
    if (lane == 0) {
        stats_a[warp] = part_a;
        stats_b[warp] = part_b;
    }
    BARRIER;
    sum = 0.0f;
    sq = 0.0f;
    for (int w = 0; w < 8; ++w) {
        sum += stats_a[w];
        sq += stats_b[w];
    }
    float mean = p.i[1] ? sum / float(dim) : 0.0f;
    float inv = RSQRT(MAX(0.0f, sq / float(dim) - mean * mean) + p.f[0]);
    for (int j = int(tid); j < dim; j += 256) {
        float gamma = p.i[2] ? W(float, 2)[j] : 1.0f;
        float beta = p.i[1] ? W(float, 3)[j] : 0.0f;
        out[j] = FMA((x[j] - mean) * inv, gamma, beta);
    }
}

KERNEL(attnres) {
    // One warp per depth slot, followed by a block-wide stable depth softmax.
    LOCAL float scores[32];
    LOCAL float mix[24];
    int count = p.i[0], stride = p.i[1] * 1024;  // the sources of all rows lie `stride` apart
    GLOBAL const float* bank = S(float, 0) + group_y * 1024;
    GLOBAL const half* query = W(half, 1);
    for (int depth = int(warp); depth < count; depth += 8) {
        float dot = 0.0f, sq = 0.0f;
        for (int c = int(lane); c < 1024; c += 32) {
            float value = bank[depth * stride + c];
            dot = FMA(value, float(query[c]), dot);
            sq = FMA(value, value, sq);
        }
        dot = warp_sum(dot);
        sq = warp_sum(sq);
        if (lane == 0) scores[depth] = dot * RSQRT(sq * (1.0f / 1024.0f) + 1e-5f);
    }
    BARRIER;
    if (warp == 0) {
        float score = int(lane) < count ? scores[lane] : -INFINITY;
        float weight = EXP(score - warp_max(score));
        float total = warp_sum(weight);
        if (int(lane) < count) mix[lane] = weight / total;
    }
    BARRIER;
    for (int c = int(tid); c < 1024; c += 256) {
        float value = 0.0f;
        for (int d = 0; d < count; ++d) value = FMA(mix[d], bank[d * stride + c], value);
        S(float, 2)[group_y * 1024 + c] = value;
    }
}

INLINE float zs_dot4_q8(uint bits, float4 v) {
    float dot = float(int(bits << 24) >> 24) * v.x;
    dot = FMA(float(int(bits << 16) >> 24), v.y, dot);
    dot = FMA(float(int(bits << 8) >> 24), v.z, dot);
    return FMA(float(int(bits) >> 24), v.w, dot);
}

KERNEL(gemv_half) {
    int row = int(group * 4 + warp);
    int width = p.i[0];
    if (row >= p.i[1]) return;
    GLOBAL const half* matrix = W(half, 0) + (size_t)row * width;
    GLOBAL const float* x = S(float, 1);
    float a = 0.0f, b = 0.0f;
#if __CUDA_ARCH__ >= 700
    if ((width & 7) == 0) {
        for (int j = int(lane) * 8; j < width; j += 256) {
            uint4 w4 = zs_ld_cs_u4(matrix + j);
            float4 x0 = *reinterpret_cast<GLOBAL const float4*>(x + j);
            float4 x1 = *reinterpret_cast<GLOBAL const float4*>(x + j + 4);
            half2 h0 = *reinterpret_cast<const half2*>(&w4.x);
            half2 h1 = *reinterpret_cast<const half2*>(&w4.y);
            half2 h2 = *reinterpret_cast<const half2*>(&w4.z);
            half2 h3 = *reinterpret_cast<const half2*>(&w4.w);
            a = FMA(__low2float(h0), x0.x, a);
            b = FMA(__high2float(h0), x0.y, b);
            a = FMA(__low2float(h1), x0.z, a);
            b = FMA(__high2float(h1), x0.w, b);
            a = FMA(__low2float(h2), x1.x, a);
            b = FMA(__high2float(h2), x1.y, b);
            a = FMA(__low2float(h3), x1.z, a);
            b = FMA(__high2float(h3), x1.w, b);
        }
    } else
#endif
    {
        for (int j = int(lane) * 2; j < width; j += 64) {
            half2 v = *((GLOBAL const half2*)(matrix + j));
            a = FMA(float(v.x), x[j], a);
            b = FMA(float(v.y), x[j + 1], b);
        }
    }
    float value = warp_sum(a + b);
    if (lane == 0) S(float, 2)[row] = p.i[2] ? 15.0f * TANH(value / 15.0f) : value;
}

// Up to `tile` rows of input share every weight that a warp reads. gemv_half may add in another order.
template <int tile>
INLINE void gemm_half_tile(const uchar* weights, uchar* work, const Params& p, float* xs) {
    const int width = p.i[0], height = p.i[1], first = int(group_y) * tile, rows = MIN(tile, p.i[2] - first);
    GLOBAL const float* x = S(float, 1) + first * width;
    for (int j = int(tid); j < rows * width; j += 256) xs[j] = x[j];
    BARRIER;
    for (int row = int(group * 32 + warp); row < MIN(height, int(group * 32 + 32)); row += 8) {
        GLOBAL const half* matrix = W(half, 0) + row * width;
        float a[tile] = {}, b[tile] = {};
        for (int j = int(lane) * 2; j < width; j += 64) {
            half2 v = *((GLOBAL const half2*)(matrix + j));
            const float va = float(v.x), vb = float(v.y);
            UNROLL
            for (int r = 0; r < tile; ++r) {
                a[r] = FMA(va, xs[r * width + j], a[r]);
                b[r] = FMA(vb, xs[r * width + j + 1], b[r]);
            }
        }
        UNROLL
        for (int r = 0; r < tile; ++r) {
            float value = warp_sum(a[r] + b[r]);
            if (lane == 0 && r < rows) S(float, 2)[(first + r) * height + row] = value;
        }
    }
}

KERNEL(gemm_half) {
    __shared__ __align__(16) float xs[8 * 1024];
    if (p.i[3] == 8) gemm_half_tile<8>(weights, work, p, xs);
    else gemm_half_tile<4>(weights, work, p, xs);
}

// The same for gemv_q8.
KERNEL(gemm_q8) {
    __shared__ __align__(16) float xs[8 * 1024];
    const int width = p.i[0], height = p.i[1], first = int(group_y) * 8, rows = MIN(8, p.i[2] - first);
    GLOBAL const float* x = S(float, 1) + first * width;
    for (int j = int(tid); j < rows * width; j += 256) xs[j] = x[j];
    BARRIER;
    for (int row = int(group * 32 + warp); row < MIN(height, int(group * 32 + 32)); row += 8) {
        GLOBAL const uint* packed = W(uint, 0) + row * (width / 4);
        GLOBAL const half* scale = W(half, 3) + row * (width / 32);
        float value[8] = {};
        for (int j = int(lane); j < width / 4; j += 32) {
            uint bits = packed[j];
            const float s = float(scale[j / 8]), w0 = float(int(bits << 24) >> 24), w1 = float(int(bits << 16) >> 24),
                        w2 = float(int(bits << 8) >> 24), w3 = float(int(bits) >> 24);
            UNROLL
            for (int r = 0; r < 8; ++r) {
                float4 v = reinterpret_cast<const float4*>(xs)[r * (width / 4) + j];
                value[r] = FMA(s, FMA(w3, v.w, FMA(w2, v.z, FMA(w1, v.y, w0 * v.x))), value[r]);
            }
        }
        UNROLL
        for (int r = 0; r < 8; ++r) {
            float sum = warp_sum(value[r]);
            if (lane == 0 && r < rows) S(float, 2)[(first + r) * height + row] = sum;
        }
    }
}

KERNEL(gemv_q8) {
    int row = int(group * 4 + warp);
    int width = p.i[0];
    if (row >= p.i[1]) return;
    GLOBAL const uint* packed = W(uint, 0) + (size_t)row * (width / 4);
    GLOBAL const half* scale = W(half, 3) + (size_t)row * (width / 32);
    GLOBAL const float4* x = S(float4, 1);
    float value = 0.0f;
#if (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    // Wide 16B uint4 Q8 GEMV: optimal on mid-SM GDDR6 Ampere Consumer / Ada (sm_86/sm_89).
    // On 64KB-RF Pascal/Turing (sm_61/75) and high-SM >1 TB/s GPUs (A100 sm_80, Hopper sm_90,
    // Blackwell sm_120), the higher-occupancy 4-weight uint path hides DRAM latency ~7% better.
    if ((width & 31) == 0) {
        GLOBAL const uint4* packed4 = reinterpret_cast<GLOBAL const uint4*>(packed);
        int n16 = width / 16;
        for (int g = int(lane); g < n16; g += 32) {
            uint4 w4 = zs_ld_cs_u4(packed4 + g);
            float s = __half2float(__ushort_as_half(zs_ld_cs_u16(scale + (g >> 1))));
            int x4 = g * 4;
            float dot = zs_dot4_q8(w4.x, x[x4])
                      + zs_dot4_q8(w4.y, x[x4 + 1])
                      + zs_dot4_q8(w4.z, x[x4 + 2])
                      + zs_dot4_q8(w4.w, x[x4 + 3]);
            value = FMA(s, dot, value);
        }
    } else
#endif
    {
        for (int j = int(lane); j < width / 4; j += 32) {
            float s = __half2float(__ushort_as_half(zs_ld_cs_u16(scale + (j / 8))));
            value = FMA(s, zs_dot4_q8(zs_ld_cs_u32(packed + j), x[j]), value);
        }
    }
    value = warp_sum(value);
    if (lane == 0) S(float, 2)[row] = value;
}

INLINE float q4_digit(uint word, uint shift) {
    return FLOAT_BITS(0x4b000000u | ((word >> shift) & 15u)) - 8388616.0f;
}

INLINE float zs_dot8_q4(uint bits, float4 lo, float4 hi) {
    float dot = q4_digit(bits, 0) * lo.x;
    dot = FMA(q4_digit(bits, 8), lo.y, dot);
    dot = FMA(q4_digit(bits, 16), lo.z, dot);
    dot = FMA(q4_digit(bits, 24), lo.w, dot);
    dot = FMA(q4_digit(bits, 4), hi.x, dot);
    dot = FMA(q4_digit(bits, 12), hi.y, dot);
    dot = FMA(q4_digit(bits, 20), hi.z, dot);
    return FMA(q4_digit(bits, 28), hi.w, dot);
}

KERNEL(gemv_q4) {
    int row = int(group * 4 + warp);
    int width = p.i[0], height = p.i[1], rank = int(group_y);  // two experts for each row of input
    if (row >= height) return;
    int expert = S(int, 4)[rank];
    size_t index = size_t(expert) * size_t(height) + size_t(row);
    GLOBAL const uint* packed = W(uint, 0) + index * (width / 8);
    GLOBAL const half* scale = W(half, 3) + index * (width / 32);
    GLOBAL const float4* x = S(float4, 1) + (p.i[2] ? rank : rank / 2) * (width / 4);
    float value = 0.0f;
    for (int j = int(lane); j < width / 8; j += 32) {
        int col = (j & ~3) * 2 + (j & 3);
        float s = __half2float(__ushort_as_half(zs_ld_cs_u16(scale + (j / 4))));
        value = FMA(s, zs_dot8_q4(zs_ld_cs_u32(packed + j), x[col], x[col + 4]), value);
    }
    value = warp_sum(value);
    if (lane == 0) S(float, 2)[rank * height + row] = value;
}

KERNEL(top2) {
    GLOBAL const float* logits = S(float, 0) + group_y * 64;
    GLOBAL const float* bias = W(float, 1);
    float a = logits[lane] - bias[lane];
    float b = logits[lane + 32] - bias[lane + 32];
    float first = warp_max(MAX(a, b));
    int ix = warp_min(a == first ? int(lane) : (b == first ? int(lane + 32) : 64));
    if (int(lane) == ix) a = -INFINITY;
    if (int(lane + 32) == ix) b = -INFINITY;
    float second = warp_max(MAX(a, b));
    int iy = warp_min(a == second ? int(lane) : (b == second ? int(lane + 32) : 64));
    if (lane == 0) {
        S(int, 2)[2 * group_y] = ix;
        S(int, 2)[2 * group_y + 1] = iy;
        float alpha = logistic(logits[ix] - logits[iy]);
        S(float, 3)[2 * group_y] = alpha;
        S(float, 3)[2 * group_y + 1] = logistic(logits[iy] - logits[ix]);
    }
}

KERNEL(elementwise) {
    int j = int(group * 256 + tid);
    if (j >= p.i[0]) return;
    GLOBAL float* out = S(float, 0);
    GLOBAL const float* in = S(float, 1);
    int c = j % p.i[1];
    switch (p.i[2]) {
        case 0: out[j] = silu(in[j]) * S(float, 2)[j]; break;
        case 1: {  // the two experts of a row lie side by side
            int row = j / p.i[1];
            GLOBAL const float* pair = in + 2 * row * p.i[1] + c;
            out[j] = pair[0] * S(float, 2)[2 * row] + pair[p.i[1]] * S(float, 2)[2 * row + 1];
            break;
        }
        case 2: out[j] += in[j] * W(float, 3)[c]; break;
        case 3: out[j] += in[j] + W(float, 3)[c]; break;
        case 4: out[j] = gelu(in[j]); break;
        case 5: out[j] = gelu(in[j] + W(float, 3)[c]); break;
        case 6: out[j] = in[j] + W(float, 3)[c]; break;
        case 7: out[j] += in[c]; break;
    }
}

// Input t of a channel, where the three before the first row come from the last call.
INLINE float gdn_input(const float* proj, const float* hist, uint channel, int t) {
    return t < 0 ? hist[channel * 3 + 3 + t] : proj[t * 2056 + channel];
}

KERNEL(gdn_conv) {
    uint j = group * 256 + tid;
    int row = int(group_y);
    GLOBAL const float* proj = S(float, 0);
    GLOBAL float* hist = S(float, 1);
    GLOBAL const float* w = W(float, 2) + j * 4;
    float a = gdn_input(proj, hist, j, row - 3), b = gdn_input(proj, hist, j, row - 2), c = gdn_input(proj, hist, j, row - 1);
    float current = proj[row * 2056 + j];
    float v = FMA(w[0], a, FMA(w[1], b, FMA(w[2], c, w[3] * current)));
    S(float, 3)[row * 1536 + j] = silu(v);
    if (p.i[0] == 1) {  // else other rows still read them, and gdn_keep follows
        hist[j * 3] = b;
        hist[j * 3 + 1] = c;
        hist[j * 3 + 2] = current;
    }
}

KERNEL(gdn_keep) {
    uint j = group * 256 + tid;
    GLOBAL float* hist = S(float, 1);
    for (int i = 0; i < 3; ++i) hist[j * 3 + i] = gdn_input(S(float, 0), hist, j, p.i[0] - 3 + i);
}

KERNEL(gdn_scan) {
    // Four FP32 state columns per warp. Each lane holds four adjacent key coordinates and keeps them over all rows.
    int head = int(group_y);
    int column = int(group * 16 + warp * 4);
    int hcol = head * 128 + column;
    GLOBAL float4* state = S(float4, 4) + hcol * 32 + lane;
    float4 held[4];
    UNROLL
    for (int c = 0; c < 4; ++c) held[c] = zs_ld_evict_last_f4(state + c * 32);
    for (int row = 0; row < p.i[0]; ++row) {
        GLOBAL const float* values = S(float, 0) + row * 1536;
        GLOBAL const float4* conv = (GLOBAL const float4*)values + head * 32;
        float4 q = conv[lane], k = conv[128 + lane];
        float q2 = FMA(q.x, q.x, FMA(q.y, q.y, FMA(q.z, q.z, q.w * q.w)));
        float k2 = FMA(k.x, k.x, FMA(k.y, k.y, FMA(k.z, k.z, k.w * k.w)));
        float qscale = RSQRT(warp_sum(q2) + 1e-6f) * 0.08838834764831844f;
        float kscale = RSQRT(warp_sum(k2) + 1e-6f);
        q = MAKE4(q.x * qscale, q.y * qscale, q.z * qscale, q.w * qscale);
        k = MAKE4(k.x * kscale, k.y * kscale, k.z * kscale, k.w * kscale);
        float qk = warp_sum(FMA(q.x, k.x, FMA(q.y, k.y, FMA(q.z, k.z, q.w * k.w))));
        GLOBAL const float* proj = S(float, 1) + row * 2056;
        float a = proj[2048 + head] + W(float, 3)[head];
        float softplus = MAX(a, 0.0f) + LOG1P(EXP(-ABS(a)));
        float decay = EXP(-EXP(W(float, 2)[head]) * softplus);
        float beta = logistic(proj[2052 + head]);
        UNROLL
        for (int c = 0; c < 4; ++c) {
            float4 s = held[c];
            s = MAKE4(s.x * decay, s.y * decay, s.z * decay, s.w * decay);
            float mem_part = FMA(s.x, k.x, FMA(s.y, k.y, FMA(s.z, k.z, s.w * k.w)));
            float sq_part = FMA(s.x, q.x, FMA(s.y, q.y, FMA(s.z, q.z, s.w * q.w)));
            float memory = warp_sum(mem_part);
            float sq = warp_sum(sq_part);
            float d = (values[1024 + hcol + c] - memory) * beta;
            float y = FMA(qk, d, sq);
            s = MAKE4(FMA(k.x, d, s.x), FMA(k.y, d, s.y), FMA(k.z, d, s.z), FMA(k.w, d, s.w));
            held[c] = s;
            if (lane == 0) S(float, 5)[row * 512 + hcol + c] = y;
        }
    }
    UNROLL
    for (int c = 0; c < 4; ++c) state[c * 32] = held[c];
}

KERNEL(gdn_gate) {
    uint j = lane * 4 + group * 128;
    float4 y = S(float4, 0)[group_y * 128 + j / 4];
    float sq = FMA(y.x, y.x, FMA(y.y, y.y, FMA(y.z, y.z, y.w * y.w)));
    float inv = RSQRT(warp_sum(sq) * (1.0f / 128.0f) + 1e-5f);
    GLOBAL const float* z = S(float, 1) + group_y * 2056 + 1536 + j;
    float4 w = W(float4, 2)[lane];
    S(float4, 3)[group_y * 128 + j / 4] = MAKE4(y.x * inv * w.x * silu(z[0]), y.y * inv * w.y * silu(z[1]),
                                 y.z * inv * w.z * silu(z[2]), y.w * inv * w.w * silu(z[3]));
}

INLINE float rotate_pair(float value, float peer, uint channel, int dim, int position) {
    float angle = float(position) * POW(10000.0f, -float(channel & ~1u) / float(dim));
    return value * COS(angle) + ((channel & 1u) ? peer : -peer) * SIN(angle);
}

KERNEL(global_rope) {
    int head = int(group), row = int(group_y);
    bool query = head < 16;
    float x = query ? S(float, 0)[row * 512 + head * 32 + lane] : S(float, 1)[row * 128 + (head - 16) * 32 + lane];
    float peer = warp_xor(x, 1);
    float inv = RSQRT(warp_sum(x * x) * (1.0f / 32.0f) + 1e-6f);
    int position = S(int, 4)[0] + row;
    float rotated = rotate_pair(x, peer, lane, 32, position) * inv;
    if (query) S(float, 3)[row * 512 + head * 32 + lane] = rotated * ABS(W(float, 5)[head]);
    else {
        int c = (head - 16) * 32 + int(lane);
        S(float, 6)[position * 128 + c] = rotated;
        S(float, 7)[position * 128 + c] = S(float, 2)[row * 128 + c];
    }
}

KERNEL(attention) {
    // Eight independent online-softmax tiles per query. A final reduction merges the tiles.
    LOCAL float partial[8 * 64];
    LOCAL float maxima[8];
    LOCAL float totals[8];
    int head = int(group), row = int(group_y);
    int dim = p.i[0], qheads = p.i[1], kvheads = p.i[2];
    int pos = p.i[3] ? S(int, 5)[0] + row : row;
    int left = MAX(0, pos + 1 - p.i[4]);
    int h = head / (qheads / kvheads);
    uint ch = lane * uint(dim / 32);
    GLOBAL const float* q = S(float, 0) + row * qheads * dim + head * dim + ch;
    GLOBAL const float* k = S(float, 1) + h * dim + ch;
    GLOBAL const float* v = S(float, 2) + h * dim + ch;
    float qa = q[0], qb = dim == 64 ? q[1] : 0.0f;
    // Finite sentinel (-1e30f) avoids (-inf) - (-inf) = NaN under fast-math when pos + 1 - left < 8.
    float a = 0.0f, b = 0.0f, total = 0.0f, maximum = -1e30f;
    float scale = RSQRT(float(dim));
    for (int j = left + int(warp); j <= pos; j += 8) {
        int offset = j * kvheads * dim;
        float dot = qa * k[offset];
        if (dim == 64) dot = FMA(qb, k[offset + 1], dot);
        float score = warp_sum(dot) * scale;
        float next = MAX(maximum, score);
        float old = EXP(maximum - next), weight = EXP(score - next);
        a = FMA(weight, v[offset], old * a);
        if (dim == 64) b = FMA(weight, v[offset + 1], old * b);
        total = FMA(total, old, weight);
        maximum = next;
    }
    partial[warp * 64 + ch] = a;
    if (dim == 64) partial[warp * 64 + ch + 1] = b;
    if (lane == 0) {
        maxima[warp] = maximum;
        totals[warp] = total;
    }
    BARRIER;
    if (warp == 0) {
        maximum = -1e30f;
        for (int j = 0; j < 8; ++j) if (totals[j] > 0.0f) maximum = MAX(maximum, maxima[j]);
        a = 0.0f; b = 0.0f; total = 0.0f;
        for (int j = 0; j < 8; ++j) {
            if (totals[j] <= 0.0f) continue;
            float weight = EXP(maxima[j] - maximum);
            a = FMA(weight, partial[j * 64 + ch], a);
            if (dim == 64) b = FMA(weight, partial[j * 64 + ch + 1], b);
            total = FMA(weight, totals[j], total);
        }
        float gate = p.i[3] ? logistic(S(float, 4)[row * qheads + head]) : 1.0f;
        GLOBAL float* out = S(float, 3) + row * qheads * dim + head * dim + ch;
        out[0] = a * gate / total;
        if (dim == 64) out[1] = b / total;
    }
}

KERNEL(tick) {
    S(int, 0)[0] += p.i[0];
}

// State of a generation, so that no row waits for the host. tf_zonos3_engine.cpp fills the same fields.
struct Draw {
    double temperature, top_p, min_p, penalty;
    int top_k, greedy, window, penalized, first, min_end, total;
    int row, end, used, done;  // the next row of the stream, the first frame past the audio, draws taken so far
};

// One block samples one codebook. The steps and the FP64 arithmetic are those of _sample in zonos3.py, whose sums run
// over sorted tokens. Here every candidate adds up the ones before it, which needs no sorting.
KERNEL(sample) {
    constexpr int size = 4097, lists = 128;
    LOCAL double value[size];
    LOCAL unsigned short code[size + 1];
    LOCAL uint seen[lists], dropped[lists + 1];
    LOCAL float best[lists];
    LOCAL double part[8];
    LOCAL int count, winner;
    LOCAL float least;
    const Draw& d = *S(const Draw, 2);
    const int cb = int(group), row = d.row, frame = row - cb;
    if (d.done) return;
    if (frame < 0 || frame >= d.end) {
        if (tid == 0) S(int, 4)[cb] = 4097;
        return;
    }
    GLOBAL const float* logits = S(float, 0) + cb * 4098;
    GLOBAL const int* stream = S(int, 1);
    const int n = frame >= d.min_end ? size : size - 1;  // the end token counts from the first frame that may be the last
    if (tid < lists) seen[tid] = 0;
    if (tid <= lists) dropped[tid] = 0;
    if (tid == 0) { count = 0; winner = size; least = -INFINITY; }
    BARRIER;
    if (cb < d.penalized && d.penalty > 1.0)
        for (int i = MAX(d.first, row - d.window) + int(tid); i < row; i += 256) {
            const int token = stream[i * 10 + cb];
            if (token < 4096) atomicOr(seen + token / 32, 1u << token % 32);
        }
    BARRIER;
    const auto score = [&](int token) {
        const double x = logits[token];
        if (token == 4096 || !(seen[token / 32] >> token % 32 & 1u)) return x;
        return x > 0.0 ? x / d.penalty : x * d.penalty;
    };
    // The top k of all scores are not below the k-th of the largest scores of 128 lists.
    const int top = d.greedy ? 1 : d.top_k;
    float* rounded = reinterpret_cast<float*>(value);
    for (int j = int(tid); j < n; j += 256) rounded[j] = float(score(j));
    BARRIER;
    if (top > 0 && top <= lists) {
        for (int list = int(warp); list < lists; list += 8) {
            const float most = warp_max(rounded[list * 32 + lane]);
            if (lane == 0) best[list] = most;
        }
        BARRIER;
        if (tid < lists) {
            int above = 0;
            for (int i = 0; i < lists; ++i) above += best[i] > best[tid] || (best[i] == best[tid] && i < int(tid));
            if (above == top - 1) least = best[tid];
        }
        BARRIER;
    }
    for (int list = int(warp); list <= n / 32; list += 8) {
        const int token = list * 32 + int(lane);
        const uint kept = __ballot_sync(0xffffffffu, token < n && rounded[MIN(token, size - 1)] >= least);
        int to = lane == 0 ? atomicAdd(&count, __popc(kept)) : 0;
        to = __shfl_sync(0xffffffffu, to, 0) + __popc(kept & ((1u << lane) - 1u));
        if (kept >> lane & 1u) code[to] = (unsigned short)token;
    }
    BARRIER;
    const int m = count;
    double peak = -CUDART_INF;
    for (int c = int(tid); c < m; c += 256) {
        value[c] = score(code[c]);
        peak = fmax(peak, value[c]);
    }
    const auto over_block = [&](double x, bool largest) {
        for (int offset = 16; offset > 0; offset /= 2) {
            const double other = __shfl_xor_sync(0xffffffffu, x, offset);
            x = largest ? fmax(x, other) : x + other;
        }
        if (lane == 0) part[warp] = x;
        BARRIER;
        x = part[0];
        for (int w = 1; w < 8; ++w) x = largest ? fmax(x, part[w]) : x + part[w];
        BARRIER;
        return x;
    };
    peak = over_block(peak, true);
    if (d.greedy) {
        for (int c = int(tid); c < m; c += 256)
            if (value[c] == peak) atomicMin(&winner, int(code[c]));
    } else {
        for (int c = int(tid); c < m; c += 256) value[c] = (value[c] - peak) / d.temperature;
        BARRIER;
        // No value is positive, so the bits of a larger one are a smaller integer. FP64 comparisons are slow.
        const unsigned long long* bits = reinterpret_cast<const unsigned long long*>(value);
        const auto drop = [&](int c) { atomicOr(dropped + c / 32, 1u << c % 32); };
        const auto is_dropped = [&](int c) { return dropped[c / 32] >> c % 32 & 1u; };
        if (top > 0 && top < n)
            for (int c = int(tid); c < m; c += 256) {
                int above = 0;
                for (int j = 0; j < m; ++j) above += bits[j] < bits[c];
                if (above >= top) drop(c);
            }
        BARRIER;
        double sum = 0.0;
        for (int c = int(tid); c < m; c += 256) {
            value[c] = is_dropped(c) ? 0.0 : exp(value[c]);
            sum += value[c];
        }
        sum = over_block(sum, false);
        if (d.top_p < 1.0) {
            for (int c = int(tid); c < m; c += 256) {
                double before = 0.0;
                for (int j = 0; j < m; ++j)
                    if (bits[j] > bits[c] || (bits[j] == bits[c] && code[j] < code[c])) before += value[j];
                if (before > d.top_p * sum) drop(c);
            }
            BARRIER;
        }
        sum = 0.0;
        for (int c = int(tid); c < m; c += 256) {
            if (is_dropped(c) || value[c] < d.min_p) value[c] = 0.0;  // the largest probability is 1 before the division
            sum += value[c];
        }
        sum = over_block(sum, false);
        // The first token whose cumulative probability exceeds the draw. Rounding must not leave the last one out.
        const double draw = MIN(S(double, 3)[d.used + cb - MAX(0, row - d.end + 1)], 1.0 - 1e-15) * sum;
        for (int c = int(tid); c < m; c += 256) {
            if (value[c] == 0.0) continue;
            double total = 0.0;
            for (int j = 0; j < m; ++j)
                if (code[j] <= code[c]) total += value[j];
            if (total > draw) atomicMin(&winner, int(code[c]));
        }
    }
    BARRIER;
    if (tid == 0) S(int, 1)[row * 10 + cb] = S(int, 4)[cb] = winner;
}

KERNEL(advance) {
    Draw& d = *S(Draw, 2);
    if (d.done) return;
    const int row = d.row, first = MAX(0, row - d.end + 1), last = MIN(row, 9);
    if (!d.greedy) d.used += last - first + 1;
    for (int cb = first; cb <= last; ++cb)
        if (S(int, 1)[row * 10 + cb] == 4096) d.end = MIN(d.end, row - cb);
    S(int, 4)[10] = 8196;
    d.done = row >= d.end + 8 || row + 1 == d.total;
    d.row = row + 1;
}

KERNEL(to_half) {
    uint j = group * 256 + tid;
    if (j < p.u[2]) S(half, 1)[j] = half(S(float, 0)[j]);
}

KERNEL(semantic_lookup) {
    uint c = group * 256 + tid;
    int code = S(int, 0)[group_y * 10];
    S(float, 3)[group_y * 768 + c] = W(float, 1)[code * 768 + c] + W(float, 2)[c];
}

KERNEL(residual_lookup) {
    uint c = group * 256 + tid;
    GLOBAL const int* codes = S(int, 0) + group_y * 10;
    float sum = W(float, 10)[c];
    for (int j = 1; j <= 9; ++j) sum += W(float, j)[codes[j] * 1024 + c];
    S(float, 11)[group_y * 1024 + c] += sum;
}

KERNEL(depthwise) {
    int c = int(group * 256 + tid), row = int(group_y), dim = p.i[0];
    if (c >= dim) return;
    GLOBAL const float* x = S(float, 0);
    GLOBAL const float* w = W(float, 2) + c * 7;
    float sum = W(float, 3)[c];
    for (int k = MAX(0, 6 - row); k < 7; ++k) sum = FMA(x[(row + k - 6) * dim + c], w[k], sum);
    S(float, 1)[row * dim + c] = sum;
}

KERNEL(codec_rope) {
    int c = int(group * 256 + tid), dim = p.i[0], row = int(group_y);
    if (c >= dim) return;
    GLOBAL const float* qkv = S(float, 0) + row * (3 * dim) + c;
    float angle = float(row) * POW(10000.0f, -float((c % 64) & ~1) * (1.0f / 64.0f));
    float cs = COS(angle), sn = ((c & 1) ? 1.0f : -1.0f) * SIN(angle);
    int peer = (c & 1) ? -1 : 1;
    int idx = row * dim + c;
    S(float, 1)[idx] = FMA(qkv[0], cs, qkv[peer] * sn);
    S(float, 2)[idx] = FMA(qkv[dim], cs, qkv[dim + peer] * sn);
    S(float, 3)[idx] = qkv[2 * dim];
}

KERNEL(unpatch) {
    int c = int(group * 256 + tid), dim = p.i[0], row = int(group_y);
    if (c >= dim) return;
    GLOBAL const float* x = S(float, 0) + row * dim;
    GLOBAL float* out = S(float, 1) + row * dim;
    int channels = dim / 2;
    out[c] = x[2 * (c % channels) + c / channels];
}

KERNEL(fft_polar) {
    int k = int(group * 256 + tid), n = p.i[0], bins = n / 2 + 1;
    if (k >= bins) return;
    GLOBAL const float* features = S(float, 0) + group_y * (n + 2);
    float log_mag = features[k] + W(float, 1)[k];
    float phase = features[bins + k] + W(float, 1)[bins + k];
    float radius = EXP(MIN(log_mag, 4.605170186f));
    float real = radius * COS(phase);
    float imag = k == 0 || k == n / 2 ? 0.0f : radius * SIN(phase);
    GLOBAL float* spectrum = S(float, 2) + group_y * 2 * n;
    spectrum[2 * k] = real;
    spectrum[2 * k + 1] = imag;
    if (k > 0 && k < n / 2) {
        spectrum[2 * (n - k)] = real;
        spectrum[2 * (n - k) + 1] = -imag;
    }
}

KERNEL(fft_inner) {
    uint j = group * 256 + tid, n = uint(p.i[0]);
    if (j >= n) return;
    uint a = n / 23, k = j % a, t = j / a;
    GLOBAL const float* spectrum = S(float, 0) + group_y * 2 * n;
    GLOBAL const float* twiddle = S(float, 2);
    float real = 0.0f, imag = 0.0f;
    for (uint r = 0; r < 23; ++r) {
        uint rot = 2 * ((t * r % 23) * a);
        uint bin = 2 * (r * a + k);
        float c = twiddle[rot], s = twiddle[rot + 1];
        real += FMA(c, spectrum[bin], -s * spectrum[bin + 1]);
        imag += FMA(s, spectrum[bin], c * spectrum[bin + 1]);
    }
    GLOBAL float* out = S(float, 1) + group_y * 2 * n + 2 * j;
    out[0] = real;
    out[1] = imag;
}

KERNEL(fft_outer) {
    uint j = group * 256 + tid, n = uint(p.i[0]);
    if (j >= n) return;
    uint a = n / 23;
    GLOBAL const float* inner = S(float, 0) + (group_y * n + (j % 23) * a) * 2;
    GLOBAL const float* twiddle = S(float, 2);
    float sum = 0.0f;
    for (uint k = 0; k < a; ++k) {
        uint rot = 2 * (j * k % n);
        sum += FMA(twiddle[rot], inner[2 * k], -twiddle[rot + 1] * inner[2 * k + 1]);
    }
    S(float, 1)[group_y * n + j] = sum / float(n);
}

KERNEL(overlap_add) {
    int j = int(group * 256 + tid), n = p.i[0], frames = p.i[1];
    if (j >= frames * 184) return;
    int center = j + n / 2;
    int first = MAX(0, (center - n + 184) / 184);
    int last = MIN(frames - 1, center / 184);
    float total = 0.0f, window_sq = 0.0f;
    for (int row = first; row <= last; ++row) {
        int pos = center - row * 184;
        float w = W(float, 1)[pos];
        total = FMA(w, S(float, 0)[row * n + pos], total);
        window_sq = FMA(w, w, window_sq);
    }
    S(float, 2)[j] = total / window_sq;
}

KERNEL(fir_mix) {
    int j = int(group * 256 + tid), count = p.i[0];
    if (j >= count) return;
    float sum = 0.0f;
    for (int k = MAX(0, 63 - j); k < MIN(127, count - j + 63); ++k) {
        int pos = j + k - 63;
        sum = FMA(S(float, 0)[pos], W(float, 3)[k], sum);
        sum = FMA(S(float, 1)[pos], W(float, 3)[127 + k], sum);
    }
    S(float, 2)[j] = sum;
}

KERNEL(resample) {
    int j = int(group * 4 + warp);
    if (j >= p.i[0]) return;
    int start = (j / 735) * 736 - 17;
    GLOBAL const float* taps = W(float, 1) + (j % 735) * 770;
    float sum = 0.0f;
    // The exported Hann-sinc is exactly zero outside its 34-tap support.
    int center = (j % 735) * 736 / 735 + 17;
    int lo = MAX(0, center - 17), hi = MIN(770, center + 19);
    for (int k = lo + int(lane); k < hi; k += 32) {
        int src = start + k;
        if (src >= 0 && src < p.i[1]) sum = FMA(taps[k], S(float, 0)[src], sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) S(float, 2)[j] = sum;
}
