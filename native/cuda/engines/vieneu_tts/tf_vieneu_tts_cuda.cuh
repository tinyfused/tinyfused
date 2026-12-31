// SPDX-License-Identifier: MIT
#include "tf_cuda_common.cuh"

__device__ __forceinline__ float vt_warp_sum(float x) {
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

struct Rows { int count, width, mode, start; };
struct Norm { int rows, dim, layer_norm, half_output; float eps; };
struct Project { int rows, dim, heads, kv_heads, rope, base, dynamic; };
struct Attend { int rows, heads, kv_heads, dim, window, base, dynamic; };
struct Gemv { int n, k, format, epi; };
struct Sample { int slot, greedy, top_k, teacher; float temperature, top_p; };

extern "C" __global__ void vt_cast(const float* x, half* out, Rows p) {
    unsigned int index = (blockIdx.x * blockDim.x + threadIdx.x);
    if (index < uint32_t(p.count)) out[index] = half(x[index]);
}

extern "C" __global__ void vt_embed(const half* text, const uint8_t* weights,
                     const uint64_t* offsets, const int* ids,
                     const float* speaker, float* out, Rows p) {
    unsigned int index = (blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= uint32_t(p.count * p.width)) return;
    int row = index / p.width, col = index % p.width;
    const int* tokens = ids + row * 17;
    int id = p.mode ? p.start : tokens[0];
    float sum = float(text[id * p.width + col]);
    for (int c = 0; c < 16; ++c) {
        id = p.mode ? ids[c] : tokens[c + 1];
        if (id < 1024) {
            const half* emb = (const half*)(weights + offsets[c]);
            sum += float(emb[id * p.width + col]);
        }
    }
    out[index] = sum + speaker[col];
}

extern "C" __global__ void vt_slot(const float* hidden, const half* embed,
                     const float* positions, const int* previous,
                     const int* text, float* out, Rows p) {
    unsigned int col = (blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= uint32_t(p.width)) return;
    float x = 0;
    if (p.mode == 0) x = hidden[col];
    else if (p.mode == 1) {
        if (*text >= 0) x = float(embed[*text * p.width + col]);
    } else x = float(embed[previous[p.mode - 2] * p.width + col]);
    out[col] = x + positions[p.mode * p.width + col];
}

extern "C" __global__ void vt_norm(const float* x, const float* w,
                     const float* bias, void* out, Norm p) {
    unsigned int tid = threadIdx.x;
    unsigned int lane = (threadIdx.x % 32);
    unsigned int row = blockIdx.x;
    __shared__ float mean[4], square[4];
    x += row * p.dim;
    float m = 0, v = 0;
    for (int i = int(tid); i < p.dim; i += 128) {
        float a = x[i];
        m += a;
        v = fmaf(a, a, v);
    }
    m = vt_warp_sum(m);
    v = vt_warp_sum(v);
    if (!lane) { mean[tid / 32] = m; square[tid / 32] = v; }
    __syncthreads();
    m = p.layer_norm ? (mean[0] + mean[1] + mean[2] + mean[3]) / p.dim : 0.0f;
    v = max((square[0] + square[1] + square[2] + square[3]) / p.dim - m * m, 0.0f);
    float inv = rsqrtf(v + p.eps);
    for (int i = int(tid); i < p.dim; i += 128) {
        float y = (x[i] - m) * inv * w[i] + (p.layer_norm ? bias[i] : 0.0f);
        if (p.half_output) ((half*)out)[row * p.dim + i] = half(y);
        else ((float*)out)[row * p.dim + i] = y;
    }
}

extern "C" __global__ void vt_qkv(const float* x, half* q, half* k, half* v,
                    const float* qnorm, const float* knorm,
                    const float* rope, const int* position, Project p) {
    unsigned int tid = threadIdx.x;
    unsigned int index = blockIdx.x;
    int heads = p.heads + 2 * p.kv_heads;
    int row = index / heads, head = index % heads;
    int pos = row + (p.dynamic ? *position : p.base);
    bool query = head < p.heads, key = head < p.heads + p.kv_heads;
    const float* src = x + index * p.dim;
    half* dst = query ? q + (row * p.heads + head) * p.dim
                     : key ? k + (pos * p.kv_heads + head - p.heads) * p.dim
                           : v + (pos * p.kv_heads + head - p.heads - p.kv_heads) * p.dim;
    float inv = 1.0f;
    if (key && p.rope != 2) {
        float sum = 0.0f;
        for (int i = int(tid); i < p.dim; i += 32) sum = fmaf(src[i], src[i], sum);
        inv = rsqrtf(vt_warp_sum(sum) / p.dim + 1e-6f);
    }
    const float* norm = query ? qnorm : knorm;
    if (key && p.rope) {
        int i = p.rope == 1 ? int(tid) : 2 * int(tid);
        int j = p.rope == 1 ? i + 32 : i + 1;
        float a = src[i], b = src[j];
        if (p.rope == 1) { a *= inv * norm[i]; b *= inv * norm[j]; }
        float c = rope[pos * 64 + tid * 2], s = rope[pos * 64 + tid * 2 + 1];
        dst[i] = half(fmaf(-b, s, a * c));
        dst[j] = half(fmaf(a, s, b * c));
    } else {
        for (int i = int(tid); i < p.dim; i += 32)
            dst[i] = half(key ? src[i] * inv * norm[i] : src[i]);
    }
}

extern "C" __global__ void vt_residual(float* x, const float* add, const float* scale,
                         Rows p) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < uint32_t(p.count * p.width))
        x[i] += p.mode ? add[i] * scale[i % p.width] : add[i];
}

__device__ __forceinline__ float vt_silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float vt_gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f)); }

extern "C" __global__ void vt_act(const float* x, half* y, Rows p) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= uint32_t(p.count * p.width)) return;
    if (p.mode) y[i] = half(vt_gelu(x[i]));
    else {
        int offset = (i / p.width) * p.width + i;
        y[i] = half(vt_silu(x[offset]) * x[offset + p.width]);
    }
}

extern "C" __global__ void vt_dequant(const int* ids, const float* tables,
                         const float* weights, const float* bias,
                         float* out, Rows p) {
    unsigned int index = (blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= uint32_t(p.count * 512)) return;
    int row = index / 512, col = index % 512;
    float acc = 0.0f;
    for (int b = 0; b < 16; ++b) {
        int entry = b * 1024 + ids[row * 16 + b];
        int w = b * 512 + col;
        float x = tf_dot4(*(const float4*)(weights + w * 8), *(const float4*)(tables + entry * 8));
        x += tf_dot4(*(const float4*)(weights + w * 8 + 4), *(const float4*)(tables + entry * 8 + 4));
        acc += x + bias[w];
    }
    out[index] = acc;
}

extern "C" __global__ void vt_patch(const float* x, float* y, Rows p) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= uint32_t(p.count * p.mode * p.width)) return;
    int row = i / p.width, ch = i % p.width;
    y[i] = x[(row / p.mode * p.width + ch) * p.mode + row % p.mode];
}

extern "C" __global__ void vt_mono(const float* x, float* y, Rows p) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < uint32_t(p.count)) y[i] = (x[2 * i] + x[2 * i + 1]) * 0.5f;
}

extern "C" __global__ void vt_bias(float* out, const float* bias, Rows p) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < uint32_t(p.count * p.width)) out[i] += bias[i % p.width];
}

extern "C" __global__ void vt_advance(int* position, Rows) { ++*position; }

// One warp per subset of cache rows. The block reduces the four independently
// normalized partial outputs with their online softmax normalizers.
extern "C" __global__ void vt_attend_decode(const half* q, const half* k, const half* v,
                              half* out, const int* position, Attend p) {
    unsigned int tid = threadIdx.x;
    unsigned int h = blockIdx.x;
    __shared__ float peaks[4], counts[4], values[4 * 96];
    int lane = tid % 32, warp = tid / 32;
    int pos = p.dynamic ? *position : p.base;
    int g = h / (p.heads / p.kv_heads), d = p.dim;
    float a = float(q[h * d + lane]), b = float(q[h * d + lane + 32]);
    float c = d == 96 ? float(q[h * d + lane + 64]) : 0.0f;
    float m = -INFINITY, sum = 0.0f, x = 0.0f, y = 0.0f, z = 0.0f;
    for (int i = warp; i <= pos; i += 4) {
        int j = (i * p.kv_heads + g) * d + lane;
        float dp = a * float(k[j]) + b * float(k[j + 32]);
        if (d == 96) dp += c * float(k[j + 64]);
        dp = vt_warp_sum(dp) * rsqrtf(float(d));
        float next = max(m, dp), u = expf(m - next), w = expf(dp - next);
        m = next;
        sum = fmaf(sum, u, w);
        x = fmaf(x, u, w * float(v[j]));
        y = fmaf(y, u, w * float(v[j + 32]));
        if (d == 96) z = fmaf(z, u, w * float(v[j + 64]));
    }
    if (!lane) { peaks[warp] = m; counts[warp] = sum; }
    values[warp * 96 + lane] = x;
    values[warp * 96 + lane + 32] = y;
    values[warp * 96 + lane + 64] = z;
    __syncthreads();
    if (int(tid) >= d) return;
    m = max(max(peaks[0], peaks[1]), max(peaks[2], peaks[3]));
    x = 0; sum = 0;
    for (int i = 0; i < 4; ++i) {
        float w = expf(peaks[i] - m);
        x = fmaf(w, values[i * 96 + tid], x);
        sum = fmaf(w, counts[i], sum);
    }
    out[h * d + tid] = half(x / sum);
}

extern "C" __global__ void vt_sample(const float* logits, const int* teacher,
                       const float* draws, const Sample* opts,
                       int* out, Rows p) {
    unsigned int tid = threadIdx.x;
    int slot = p.start;
    if (opts->teacher) {
        if (tid == 0) out[slot] = teacher[slot];
        return;
    }
    __shared__ float value[1024];
    __shared__ int id[1024];
    for (uint32_t j = tid; j < 1024; j += 256) {
        value[j] = isfinite(logits[j]) ? logits[j] : -INFINITY;
        id[j] = int(j);
    }
    __syncthreads();
    if (opts->greedy) {
        for (uint32_t stride = 512; stride > 0; stride >>= 1) {
            for (uint32_t j = tid; j < stride; j += 256) {
                if (value[j + stride] > value[j] || (value[j + stride] == value[j] && id[j + stride] < id[j])) {
                    value[j] = value[j + stride];
                    id[j] = id[j + stride];
                }
            }
            __syncthreads();
        }
        if (tid == 0) out[slot] = id[0];
        return;
    }
    for (uint32_t size = 2; size <= 1024; size <<= 1) {
        for (uint32_t stride = size >> 1; stride; stride >>= 1) {
            for (uint32_t j = tid; j < 512; j += 256) {
                uint32_t left = (j / stride) * (2 * stride) + j % stride, right = left + stride;
                float a = value[left], b = value[right];
                int ia = id[left], ib = id[right];
                bool descending = (left & size) == 0;
                bool less = (a < b) || (a == b && ia > ib);
                if (less == descending) {
                    value[left] = b; value[right] = a;
                    id[left] = ib; id[right] = ia;
                }
            }
            __syncthreads();
        }
    }
    int top = opts->top_k ? opts->top_k : 1024;
    float peak = value[0];
    __syncthreads();
    if (!isfinite(peak)) {
        if (tid == 0) out[slot] = 0;
        return;
    }
    int i = int(tid) * 4;
    float a = i < top ? expf((value[i] - peak) / opts->temperature) : 0.0f;
    float b = i + 1 < top ? expf((value[i + 1] - peak) / opts->temperature) : 0.0f;
    float c = i + 2 < top ? expf((value[i + 2] - peak) / opts->temperature) : 0.0f;
    float d = i + 3 < top ? expf((value[i + 3] - peak) / opts->temperature) : 0.0f;
    float subtotal = (a + b) + (c + d);
    int lane = tid % 32, warp = tid / 32;
    float prefix = subtotal;
    for (int step = 1; step < 32; step *= 2) {
        float prior = __shfl_up_sync(0xffffffffu, prefix, step);
        if (lane >= step) prefix += prior;
    }
    __shared__ float totals[8];
    if (lane == 31) totals[warp] = prefix;
    __syncthreads();
    float base = prefix - subtotal;
    for (int j = 0; j < warp; ++j) base += totals[j];
    value[i] = base + a;
    value[i + 1] = base + (a + b);
    value[i + 2] = base + ((a + b) + c);
    value[i + 3] = base + subtotal;
    __syncthreads();
    if (tid == 0) {
        float cutoff = opts->top_p * value[top - 1];
        int low = 0, upper = top - 1;
        if (opts->top_p < 1.0f) {
            while (low < upper) {
                int mid = (low + upper) / 2;
                if (value[mid] >= cutoff) upper = mid;
                else low = mid + 1;
            }
        }
        float threshold = draws[slot] * value[upper];
        low = 0;
        while (low < upper) {
            int mid = (low + upper) / 2;
            if (value[mid] > threshold) upper = mid;
            else low = mid + 1;
        }
        out[slot] = id[low];
    }
}

template <int format>
__device__ __forceinline__ float vt_dot(const half* x, const uint8_t* w, const uint8_t* aux,
                                       int row, int k, int c) {
    size_t i = size_t(row) * k + c;
    float4 a = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(x + c));
    float4 b = tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(x + c + 4));
    if constexpr (format == 0) {
        uint4 w4 = tf_ld_cs_u4(w + i * 2);
        return tf_dot4(a, tf_unpack_half4_u2(make_uint2(w4.x, w4.y))) +
               tf_dot4(b, tf_unpack_half4_u2(make_uint2(w4.z, w4.w)));
    } else {
        uint2 w2 = *reinterpret_cast<const uint2*>(w + i);
        if constexpr (format == 1) {
            float s = __half2float(reinterpret_cast<const half*>(aux)[i / 32]);
            return s * (tf_dot4(a, tf_q8x4_to_float4(w2.x)) + tf_dot4(b, tf_q8x4_to_float4(w2.y)));
        } else {
            uint32_t l = *reinterpret_cast<const uint32_t*>(aux + i / 2);
            return tf_dot4(a, tf_bf12x4_fixed_to_float4(w2.x, l & 65535u)) +
                   tf_dot4(b, tf_bf12x4_fixed_to_float4(w2.y, l >> 16));
        }
    }
}

template <int format, bool swiglu>
__device__ __forceinline__ void vt_gemv_impl(const half* x, const uint8_t* w, const uint8_t* aux,
                                             const int* ep, const uint16_t* ec, const half* ev,
                                             void* out, Gemv p) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= p.n) return;
    float a = 0.0f, b = 0.0f;
    if constexpr (format == 1) {
#if __CUDA_ARCH__ >= 800
        if ((p.k & 31) == 0) {
            for (int c = lane * 16; c < p.k; c += 512) {
                uint4 xh0 = *reinterpret_cast<const uint4*>(x + c);
                uint4 xh1 = *reinterpret_cast<const uint4*>(x + c + 8);
                float4 x0 = tf_unpack_half4_u2(make_uint2(xh0.x, xh0.y));
                float4 x1 = tf_unpack_half4_u2(make_uint2(xh0.z, xh0.w));
                float4 x2 = tf_unpack_half4_u2(make_uint2(xh1.x, xh1.y));
                float4 x3 = tf_unpack_half4_u2(make_uint2(xh1.z, xh1.w));
                a += tf_dot16_q8_g32(w, aux, row, p.k, c, x0, x1, x2, x3);
                if constexpr (swiglu)
                    b += tf_dot16_q8_g32(w, aux, row + p.n, p.k, c, x0, x1, x2, x3);
            }
        } else
#endif
        {
            for (int c = lane * 8; c < p.k; c += 256) {
                a += vt_dot<format>(x, w, aux, row, p.k, c);
                if constexpr (swiglu) b += vt_dot<format>(x, w, aux, row + p.n, p.k, c);
            }
        }
    } else {
        for (int c = lane * 8; c < p.k; c += 256) {
            a += vt_dot<format>(x, w, aux, row, p.k, c);
            if constexpr (swiglu) b += vt_dot<format>(x, w, aux, row + p.n, p.k, c);
        }
    }
    if constexpr (format == 2) {
        for (int e = ep[row] + lane; e < ep[row + 1]; e += 32)
            a = fmaf(float(ev[e]), float(x[ec[e]]), a);
        if constexpr (swiglu)
            for (int e = ep[row + p.n] + lane; e < ep[row + p.n + 1]; e += 32)
                b = fmaf(float(ev[e]), float(x[ec[e]]), b);
    }
    a = vt_warp_sum(a);
    if constexpr (swiglu) b = vt_warp_sum(b);
    if (!lane) {
        if constexpr (swiglu) static_cast<half*>(out)[row] = half(vt_silu(a) * b);
        else static_cast<float*>(out)[row] = a;
    }
}

#define VT_GEMV(name, format, swiglu) \
    extern "C" __global__ void __launch_bounds__(128) name(\
        const half* x, const uint8_t* w, const uint8_t* aux, const int* ep, \
        const uint16_t* ec, const half* ev, void* out, Gemv p) { \
        vt_gemv_impl<format, swiglu>(x, w, aux, ep, ec, ev, out, p); \
    }
VT_GEMV(vt_gemv_half, 0, false)
VT_GEMV(vt_gemv_half_swiglu, 0, true)
VT_GEMV(vt_gemv_q8, 1, false)
VT_GEMV(vt_gemv_q8_swiglu, 1, true)
VT_GEMV(vt_gemv_bf12, 2, false)
VT_GEMV(vt_gemv_bf12_swiglu, 2, true)
#undef VT_GEMV

// MMA causal attention, with 32-key tiles and 9.5 KB of shared memory.
__device__ __forceinline__ uint32_t vt_pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void vt_mma(float& d0, float& d1, float& d2, float& d3,
                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    tf_mma_m16n8k16_f16_f32_compat(d0, d1, d2, d3, a0, a1, a2, a3,
                                  b0, b1, d0, d1, d2, d3);
}

extern "C" __global__ void __launch_bounds__(128) vt_attend_prefill(
    const __half* __restrict__ Q, const __half* __restrict__ Kc, const __half* __restrict__ Vc,
    __half* __restrict__ O, Attend p)
{
    constexpr int LD = 40;  // padded row stride (halves): conflict-free fragment loads
    __shared__ __align__(16) __half sK[32 * 72];
    __shared__ __align__(16) __half sVt[64 * LD];
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = (int)blockIdx.y, g = h / (p.heads / p.kv_heads);
    const int q0 = (int)blockIdx.x * 64, qw = q0 + warp * 16;
    const int gr = lane >> 2, c2 = (lane & 3) * 2;
    const int ldq = p.heads * 64;
    const float sl2 = 0.125f * 1.4426950408889634f;
    const __half* kbase = Kc + g * 64;
    const __half* vbase = Vc + g * 64;

    // Q fragments (A operand, 4 k-steps over Dh), pre-scaled by scale * log2(e)
    uint32_t qa[4][4];
    {
        int ra = qw + gr, rb = qw + gr + 8;
        const __half* qra = Q + (size_t)ra * ldq + h * 64;
        const __half* qrb = Q + (size_t)rb * ldq + h * 64;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                int col = kk * 16 + hi * 8 + c2;
                float2 va = (ra < p.rows) ? __half22float2(*reinterpret_cast<const __half2*>(qra + col)) : make_float2(0.f, 0.f);
                float2 vb = (rb < p.rows) ? __half22float2(*reinterpret_cast<const __half2*>(qrb + col)) : make_float2(0.f, 0.f);
                qa[kk][hi * 2 + 0] = vt_pack_h2(va.x * sl2, va.y * sl2);
                qa[kk][hi * 2 + 1] = vt_pack_h2(vb.x * sl2, vb.y * sl2);
            }
        }
    }
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) { o[j][0] = 0.f; o[j][1] = 0.f; o[j][2] = 0.f; o[j][3] = 0.f; }
    float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.0f, l_b = 0.0f;
    const int qa_abs = p.base + qw + gr, qb_abs = qa_abs + 8;
    const int kv_end = p.base + min(q0 + 64, p.rows);
    const int warp_last = p.base + qw + 15;  // largest position any row of this warp can see

    int first_key = p.window ? max(0, p.base + q0 - p.window + 1) : 0;
    for (int j0 = (first_key / 32) * 32; j0 < kv_end; j0 += 32) {
        __syncthreads();
        {   // K tile row-major, V tile transposed: thread -> (key, 32-dim half)
            int key = tid >> 2, d0 = (tid & 3) * 16;
            bool ok = (j0 + key) < kv_end;
            const uint4* ksrc = reinterpret_cast<const uint4*>(kbase + (size_t)(j0 + key) * p.kv_heads * 64 + d0);
            const uint4* vsrc = reinterpret_cast<const uint4*>(vbase + (size_t)(j0 + key) * p.kv_heads * 64 + d0);
#pragma unroll
            for (int vec = 0; vec < 2; ++vec) {
                uint4 kv = ok ? ksrc[vec] : make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = ok ? vsrc[vec] : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sK + key * 72 + d0 + vec * 8) = kv;
                const __half* vh = reinterpret_cast<const __half*>(&vv);
#pragma unroll
                for (int e = 0; e < 8; ++e) sVt[(d0 + vec * 8 + e) * LD + key] = vh[e];
            }
        }
        __syncthreads();
        if (j0 > warp_last || qw >= p.rows) continue;  // whole tile masked for this warp

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.f; s[nt][1] = 0.f; s[nt][2] = 0.f; s[nt][3] = 0.f;
            const __half* krow = sK + (nt * 8 + gr) * 72 + c2;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + kk * 16);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + kk * 16 + 8);
                vt_mma(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
            }
        }
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int key = j0 + nt * 8 + c2;
            if (key > qa_abs || (p.window && qa_abs - (key) >= p.window))     s[nt][0] = -INFINITY;
            if (key + 1 > qa_abs || (p.window && qa_abs - (key + 1) >= p.window)) s[nt][1] = -INFINITY;
            if (key > qb_abs || (p.window && qb_abs - (key) >= p.window))     s[nt][2] = -INFINITY;
            if (key + 1 > qb_abs || (p.window && qb_abs - (key + 1) >= p.window)) s[nt][3] = -INFINITY;
            mx_a = fmaxf(mx_a, fmaxf(s[nt][0], s[nt][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[nt][2], s[nt][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        // A row whose every key so far is masked keeps m = -inf; use 0 as the exp2 reference.
        float ref_a = (mn_a == -INFINITY) ? 0.0f : mn_a, ref_b = (mn_b == -INFINITY) ? 0.0f : mn_b;
        float al_a = exp2f(m_a - ref_a), al_b = exp2f(m_b - ref_b);
        m_a = mn_a; m_b = mn_b;
        l_a *= al_a; l_b *= al_b;
#pragma unroll
        for (int j = 0; j < 8; ++j) { o[j][0] *= al_a; o[j][1] *= al_a; o[j][2] *= al_b; o[j][3] *= al_b; }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - ref_a); s[nt][1] = exp2f(s[nt][1] - ref_a);
            s[nt][2] = exp2f(s[nt][2] - ref_b); s[nt][3] = exp2f(s[nt][3] - ref_b);
            l_a += s[nt][0] + s[nt][1];
            l_b += s[nt][2] + s[nt][3];
        }
#pragma unroll
        for (int kj = 0; kj < 2; ++kj) {   // 16 keys per k-step: S tiles 2kj, 2kj+1 -> A operand
            uint32_t a0 = vt_pack_h2(s[2 * kj][0], s[2 * kj][1]);
            uint32_t a1 = vt_pack_h2(s[2 * kj][2], s[2 * kj][3]);
            uint32_t a2 = vt_pack_h2(s[2 * kj + 1][0], s[2 * kj + 1][1]);
            uint32_t a3 = vt_pack_h2(s[2 * kj + 1][2], s[2 * kj + 1][3]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const __half* vrow = sVt + (dt * 8 + gr) * LD + kj * 16 + c2;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(vrow);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(vrow + 8);
                vt_mma(o[dt][0], o[dt][1], o[dt][2], o[dt][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    float inv_a = 1.0f / fmaxf(l_a, 1e-20f), inv_b = 1.0f / fmaxf(l_b, 1e-20f);
    int ra = qw + gr, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int col = h * 64 + dt * 8 + c2;
        if (ra < p.rows) *reinterpret_cast<uint32_t*>(O + (size_t)ra * ldq + col) = vt_pack_h2(o[dt][0] * inv_a, o[dt][1] * inv_a);
        if (rb < p.rows) *reinterpret_cast<uint32_t*>(O + (size_t)rb * ldq + col) = vt_pack_h2(o[dt][2] * inv_b, o[dt][3] * inv_b);
    }
}

extern "C" __global__ void vt_codec_qkv(const float* x, float* q, float* k, float* v,
                                           const float* rope, Project p) {
    int heads = 3 * p.heads;
    int row = blockIdx.x / heads, head = blockIdx.x % heads, lane = threadIdx.x;
    const float* src = x + blockIdx.x * 64 + lane * 2;
    float* dst = head < p.heads ? q : head < 2 * p.heads ? k : v;
    dst += (row * p.heads + head % p.heads) * 64 + lane * 2;
    float a = src[0], b = src[1];
    if (head < 2 * p.heads) {
        float c = rope[row * 64 + lane * 2], s = rope[row * 64 + lane * 2 + 1];
        dst[0] = fmaf(-b, s, a * c);
        dst[1] = fmaf(a, s, b * c);
    } else {
        dst[0] = a;
        dst[1] = b;
    }
}

extern "C" __global__ void vt_codec_gelu(const float* x, float* y, Rows p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.count * p.width) y[i] = vt_gelu(x[i]);
}

#if TF_HAS_MMA_SM80
__device__ __forceinline__ uint32_t vt_tf32(float value) {
    uint32_t bits;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
}

struct Tf32Pair {
    uint32_t hi, lo;
    __device__ __forceinline__ explicit Tf32Pair(float value)
        : hi(vt_tf32(value)), lo(vt_tf32(value - __uint_as_float(hi))) {}
};

__device__ __forceinline__ void vt_mma_tf32(float& a, float& b, float& c, float& d,
                                             uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
                                             uint32_t y0, uint32_t y1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(a), "+f"(b), "+f"(c), "+f"(d)
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1));
}

__device__ __forceinline__ void vt_mma_full(float& a, float& b, float& c, float& d,
                                             Tf32Pair x0, Tf32Pair x1, Tf32Pair x2, Tf32Pair x3,
                                             Tf32Pair y0, Tf32Pair y1) {
    // Decompose FP32 operands into high and residual TF32 terms. Accumulate
    // both cross terms before the leading product to preserve precision.
    vt_mma_tf32(a, b, c, d, x0.lo, x1.lo, x2.lo, x3.lo, y0.hi, y1.hi);
    vt_mma_tf32(a, b, c, d, x0.hi, x1.hi, x2.hi, x3.hi, y0.lo, y1.lo);
    vt_mma_tf32(a, b, c, d, x0.hi, x1.hi, x2.hi, x3.hi, y0.hi, y1.hi);
}

__device__ __forceinline__ float vt_mask(float score, int key, int query, int window) {
    return key <= query && query - key < window ? score : -INFINITY;
}

__device__ __forceinline__ float vt_max4(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

__device__ __forceinline__ float vt_sum4(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

// FP32 codec attention. Each warp forms 16-by-16 score tiles, masks each
// query's exact window, and keeps only the normalized value sum across tiles.
extern "C" __global__ void __launch_bounds__(32)
vt_codec_attend(const float* q, const float* k, const float* v, float* out, Attend p) {
    __shared__ float keys[16 * 64], values[16 * 64], probs[16 * 16];
    int h = blockIdx.y, q0 = blockIdx.x * 16, lane = threadIdx.x;
    int row = lane / 4, c = lane % 4;
    int qa = q0 + row, qb = qa + 8;
    int stride = p.heads * 64, begin = max(0, q0 - p.window + 1) & ~15;
    int end = min(p.rows, q0 + 16);
    float oa[8]{}, ob[8]{}, oc[8]{}, od[8]{};
    float ma = -INFINITY, mb = -INFINITY, la = 0.0f, lb = 0.0f;

    for (int k0 = begin; k0 < end; k0 += 16) {
        for (int i = lane; i < 16 * 64; i += 32) {
            int t = k0 + i / 64;
            int idx = t * stride + h * 64 + i % 64;
            keys[i] = t < end ? k[idx] : 0.0f;
            values[i] = t < end ? v[idx] : 0.0f;
        }
        __syncwarp();
        float s0[2]{}, s1[2]{}, s2[2]{}, s3[2]{};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float* kr = keys + (j * 8 + row) * 64 + c;
            const float* ar = q + qa * stride + h * 64 + c;
            const float* br = q + qb * stride + h * 64 + c;
            for (int d = 0; d < 64; d += 8) {
                Tf32Pair a0(qa < end ? ar[d] : 0.0f), a1(qb < end ? br[d] : 0.0f);
                Tf32Pair a2(qa < end ? ar[d + 4] : 0.0f), a3(qb < end ? br[d + 4] : 0.0f);
                vt_mma_full(s0[j], s1[j], s2[j], s3[j], a0, a1, a2, a3,
                            Tf32Pair(kr[d]), Tf32Pair(kr[d + 4]));
            }
            int key = k0 + j * 8 + c * 2;
            s0[j] = vt_mask(s0[j] * 0.125f, key, qa, p.window);
            s1[j] = vt_mask(s1[j] * 0.125f, key + 1, qa, p.window);
            s2[j] = vt_mask(s2[j] * 0.125f, key, qb, p.window);
            s3[j] = vt_mask(s3[j] * 0.125f, key + 1, qb, p.window);
        }
        float xa = vt_max4(fmaxf(fmaxf(s0[0], s1[0]), fmaxf(s0[1], s1[1])));
        float xb = vt_max4(fmaxf(fmaxf(s2[0], s3[0]), fmaxf(s2[1], s3[1])));
        float na = fmaxf(ma, xa), nb = fmaxf(mb, xb);
        float pa = isfinite(na) ? na : 0.0f, pb = isfinite(nb) ? nb : 0.0f;
        float ra = expf(ma - pa), rb = expf(mb - pb);
        ma = na;
        mb = nb;
        la *= ra;
        lb *= rb;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int col = j * 8 + c * 2;
            float p0 = expf(s0[j] - pa), p1 = expf(s1[j] - pa);
            float p2 = expf(s2[j] - pb), p3 = expf(s3[j] - pb);
            probs[row * 16 + col] = p0;
            probs[row * 16 + col + 1] = p1;
            probs[(row + 8) * 16 + col] = p2;
            probs[(row + 8) * 16 + col + 1] = p3;
            la += p0 + p1;
            lb += p2 + p3;
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            oa[j] *= ra; ob[j] *= ra; oc[j] *= rb; od[j] *= rb;
            int col = j * 8 + row;
#pragma unroll
            for (int t = 0; t < 16; t += 8) {
                const float* ar = probs + row * 16 + t + c;
                const float* br = ar + 128;
                vt_mma_full(oa[j], ob[j], oc[j], od[j], Tf32Pair(ar[0]), Tf32Pair(br[0]),
                            Tf32Pair(ar[4]), Tf32Pair(br[4]), Tf32Pair(values[(t + c) * 64 + col]),
                            Tf32Pair(values[(t + c + 4) * 64 + col]));
            }
        }
        __syncwarp();
    }
    float inva = 1.0f / fmaxf(vt_sum4(la), 1e-20f);
    float invb = 1.0f / fmaxf(vt_sum4(lb), 1e-20f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = h * 64 + j * 8 + c * 2;
        if (qa < end) {
            out[qa * stride + col] = oa[j] * inva;
            out[qa * stride + col + 1] = ob[j] * inva;
        }
        if (qb < end) {
            out[qb * stride + col] = oc[j] * invb;
            out[qb * stride + col + 1] = od[j] * invb;
        }
    }
}
#else
// Turing has no TF32 MMA. Match the same 16-query launch layout, using
// both halves of each warp's 64-channel vector for an online FP32 softmax.
__device__ __forceinline__ void vt_codec_query(
    const float* q, const float* k, const float* v, float* out,
    int query, int stride, int window) {
    const int channel = blockIdx.y * 64 + threadIdx.x;
    const int dst = query * stride + channel;
    const float x = q[dst], y = q[dst + 32];
    float peak = -INFINITY, mass = 0.0f, a = 0.0f, b = 0.0f;
    for (int t = max(0, query - window + 1); t <= query; ++t) {
        const int src = t * stride + channel;
        const float dot = fmaf(x, k[src], y * k[src + 32]);
        const float score = vt_warp_sum(dot) * 0.125f;
        const float next = fmaxf(peak, score);
        const float scale = expf(peak - next);
        const float weight = expf(score - next);
        a = fmaf(weight, v[src], a * scale);
        b = fmaf(weight, v[src + 32], b * scale);
        mass = fmaf(mass, scale, weight);
        peak = next;
    }
    out[dst] = a / mass;
    out[dst + 32] = b / mass;
}

extern "C" __global__ void __launch_bounds__(32)
vt_codec_attend(const float* q, const float* k, const float* v, float* out, Attend p) {
    const int first = blockIdx.x * 16;
    for (int i = first; i < min(first + 16, p.rows); ++i) {
        vt_codec_query(q, k, v, out, i, p.heads * 64, p.window);
    }
}
#endif
