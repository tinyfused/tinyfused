// SPDX-License-Identifier: MIT
#pragma once

// CUDA-only kernels for the verified Pipecat v2 schedule. The general
// interpreter still supplies pointwise operations and short attention.
namespace tfturn {
constexpr const char* shader = R"CUDA(
GPU_FN float v02_warp_max(float value) {
    for (int d = 16; d; d >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, d));
    return value;
}


template<bool Max>
GPU_FN float v02_reduce(float value, float* scratch, int tid) {
    float partial = Max ? v02_warp_max(value) : WARP_SUM(value);
    const int lane = tid % 32;
    if (lane == 0) scratch[tid / 32] = partial;
    __syncthreads();
    float v = lane < 8 ? scratch[lane] : (Max ? -3.402823466e38f : 0.0f);
    return Max ? v02_warp_max(v) : WARP_SUM(v);
}

GPU_FN float turn_plus(float a, float b) { return a + b; }

GPU_FN void v02_row(IN float* x, IN float* w, IN float* b, IN float* z, OUT float* out,
                    Step step, float* scratch, int row, int tid) {
    const int m = step.p[0], d = step.p[1];
    if (step.op == 4) {
        const int base = row * d;
        const bool rms = step.p[2], residual = step.p[3];
        const float shift = rms ? 0 : turn_plus(x[base], residual ? z[base] : 0);
        float mean = 0, sq = 0;
        for (int j = tid; j < d; j += 256) {
            const int i = base + j;
            float a = turn_plus(x[i], residual ? z[i] : 0) - shift;
            mean += a;
            sq = fmaf(a, a, sq);
        }
        mean = rms ? 0 : v02_reduce<false>(mean, scratch, tid) / float(d);
        sq = v02_reduce<false>(sq, scratch + 8, tid);
        float rstd = 1.0f / sqrtf(fmaf(-mean, mean, sq / float(d)) + AS_FLOAT(step.p[4]));
        for (int j = tid; j < d; j += 256) {
            const int i = base + j;
            float a = turn_plus(x[i], residual ? z[i] : 0) - shift;
            out[i] = fmaf(a, rstd, -mean * rstd) * w[j] + b[j];
        }
        return;
    }
    // Softmax over the remaining queries.
    const int start = row * m;
    float peak = -3.402823466e38f;
    for (int j = tid; j < m; j += 256) peak = fmaxf(peak, x[start + j]);
    peak = v02_reduce<true>(peak, scratch, tid);
    float den = 0;
    for (int j = tid; j < m; j += 256) den += expf(x[start + j] - peak);
    den = v02_reduce<false>(den, scratch + 8, tid);
    for (int j = tid; j < m; j += 256) out[start + j] = expf(x[start + j] - peak) / den;
}
extern "C" __global__ void v02_rows(const float* x, const float* w, const float* b, const float* z,
                                    float* out, Step step) {
    __shared__ float scratch[16];
    v02_row(x, w, b, z, out, step, scratch, blockIdx.x, threadIdx.x);
}

// Implicit GEMM. One CTA computes 16 rows by 48 output channels. At each
// tap multiply a [16,48] input tile by the transposed [48,48] weight tile.
// Preserve the original bias-first, tap-major, channel-minor FMA sequence.
extern "C" __global__ void v02_turn_pos_implicit(const float* x, const float* w,
                                                  const float* b, float* y, int n) {
    __shared__ float X[16][48];
    __shared__ float W[48][49];
    const int lane = threadIdx.x, group = blockIdx.y;
    const int start = blockIdx.x*16, c = lane%16, r = lane/16;
    float acc[2][3];
    #pragma unroll
    for (int j=0;j<3;j++)
        acc[0][j] = acc[1][j] = b[group*48+c+16*j];
    const int lo = start < 49 ? 49-start : 0;
    const int hi = n+64-start < 128 ? n+64-start : 128;
    for (int tap=lo; tap<hi; ++tap) {
        #pragma unroll
        for (int i=lane;i<16*48;i+=128) {
            const int t=start+i/48+tap-64;
            X[i/48][i%48] = (unsigned)t < (unsigned)n
                ? x[t*768 + group*48 + i%48] : 0.f;
        }
        #pragma unroll
        for (int i=lane;i<48*48;i+=128)
            W[i/48][i%48] = w[((group*48+i/48)*128+tap)*48+i%48];
        __syncthreads();
        #pragma unroll 8
        for (int k=0;k<48;++k) {
            #pragma unroll
            for (int j=0;j<3;j++) {
                const float val = W[c+16*j][k];
                #pragma unroll
                for (int u=0;u<2;++u)
                    acc[u][j] = fmaf(X[r+8*u][k],val,acc[u][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u=0;u<2;++u) {
        int t=start+r+u*8;
        if (t <= n) {
            #pragma unroll
            for (int j=0;j<3;++j) y[t*768 + group*48 + c+16*j] = acc[u][j];
        }
    }
}
// Match the FP32 GroupNorm reduction order observed in PyTorch 2.14.1 on T4.
// Four independent adjacent channels per block for vector reads of the
// time-major arena. Each still has 512 partials over j = tid + 512 * k.
struct TurnMoments { float mean, m2, n; };

__device__ __forceinline__ void turn_sample(TurnMoments& a, float x) {
    const float d = x - a.mean;
    a.n += 1.0f;
    a.mean += __fdiv_rn(d, a.n);
    a.m2 = fmaf(d, x - a.mean, a.m2);
}

__device__ __forceinline__ TurnMoments turn_merge(TurnMoments a, TurnMoments b) {
    if (!b.n) return a;
    if (!a.n) return b;
    const float n = a.n + b.n;
    const float r = __fdiv_rn(b.n, n);
    const float d = b.mean - a.mean;
    return {fmaf(d, r, a.mean), fmaf((d*d)*a.n, r, a.m2+b.m2), n};
}

__device__ __forceinline__ TurnMoments turn_warp(TurnMoments a) {
    #pragma unroll
    for (int s = 16; s; s >>= 1) {
        TurnMoments b{__shfl_down_sync(0xffffffffu, a.mean, s),
                      __shfl_down_sync(0xffffffffu, a.m2, s),
                      __shfl_down_sync(0xffffffffu, a.n, s)};
        a = turn_merge(a, b);
    }
    return a;
}

extern "C" __global__ void v02_time_norm_welford(const float4* x, const float* w,
        const float* b, const float* unused, float* out, Step step) {
    __shared__ TurnMoments partial[4][16];
    __shared__ float mul[4], add[4];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int group = blockIdx.x;
    // A prefix stores p[0] of p[2] frames. The others equal the last stored one.
    const int stored = step.p[0], silent = step.p[2] ? step.p[2] - stored : 0;
    TurnMoments m[4] = {};
    for (int j = t; j < stored; j += 512) {
        const float4 v = x[j * 128 + group];
        turn_sample(m[0], v.x);
        turn_sample(m[1], v.y);
        turn_sample(m[2], v.z);
        turn_sample(m[3], v.w);
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        TurnMoments a = turn_warp(m[c]);
        if (!lane) partial[c][warp] = a;
    }
    __syncthreads();
    if (warp < 4) {
        TurnMoments a = lane < 16 ? partial[warp][lane] : TurnMoments{};
        a = turn_warp(a);
        if (!lane) {
            const int c = group * 4 + warp;
            const float last = reinterpret_cast<const float*>(x)[(stored - 1) * 512 + c];
            a = turn_merge(a, {last, 0.0f, float(silent)});
            const float scale = rsqrtf(__fdiv_rn(a.m2, a.n) + 1.0e-5f) * w[c];
            mul[warp] = scale;
            add[warp] = fmaf(-scale, a.mean, b[c]);
        }
    }
    __syncthreads();
    const int c = t & 3;
    const float* src = reinterpret_cast<const float*>(x);
    for (int j = t >> 2; j < stored; j += 128) {
        const int at = j * 512 + group * 4 + c;
        out[at] = fmaf(src[at], mul[c], add[c]);
    }
}
extern "C" __global__ void v02_turn_pool_index(const float* length, float* out) {
    const int valid = int(length[0]);
    // Binary search the monotonic FP32 indices without allocating a mask.
    // 320.4005126953125f is the exact round-to-nearest FP32 of 256000/799.
    int lo = 0, hi = 799;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        const int index = int(__fmul_rn(float(mid), 320.4005126953125f));
        if (index < valid) lo = mid + 1;
        else hi = mid;
    }
    out[0] = float(lo);
}
// In a matched v2 plan all masked attention steps have 12 heads of width
// 64. One block now visits sixteen consecutive queries of the same head.
// Adjacent warps can reuse cache lines. Each warp loads K,V once per key
// for four independent online softmax recurrences in the original order.
extern "C" __global__ void v02_attention_turn4(const float* q, const float* k,
        const float* v, const float* limit, float* out, Step step) {
    const int lane = threadIdx.x % 32;
    const int first = blockIdx.x * 16 + (threadIdx.x / 32) * 4;
    const int width = step.p[0];
    if (first >= width) return;
    const int base = blockIdx.y * 64 + lane;
    const int end = limit[0] < float(width) ? int(limit[0]) : width;
    float q0[4] = {}, q1[4] = {}, acc0[4] = {}, acc1[4] = {};
    float peak[4], den[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int offset = (first+j) * 768 + base;
        if (first+j < width) {
            q0[j] = q[offset];
            q1[j] = q[offset+32];
        }
        peak[j] = -3.402823466e38f;
    }
    for (int key = 0; key < end; ++key) {
        const int offset = key * 768 + base;
        const float k0 = k[offset], k1 = k[offset+32];
        const float v0 = v[offset], v1 = v[offset+32];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float dot = fmaf(q1[j], k1, fmaf(q0[j], k0, 0.0f));
            const float score = v02_warp_sum(dot) * 0.125f;
            // At least one of exp(previous - max), exp(score - max)
            // equals exp(0) = 1 (both for ties). Keep the other exponent.
            const float scale = expf(-fabsf(peak[j] - score));
            const bool higher = score > peak[j];
            const float past = higher ? scale : 1.0f;
            const float present = higher ? 1.0f : scale;
            acc0[j] = fmaf(past, acc0[j], present * v0);
            acc1[j] = fmaf(past, acc1[j], present * v1);
            den[j] = fmaf(past, den[j], present);
            peak[j] = fmaxf(peak[j], score);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (first+j < width) {
            const int offset = (first+j) * 768 + base;
            out[offset] = acc0[j] / den[j];
            out[offset+32] = acc1[j] / den[j];
        }
    }
}
)CUDA";
} // namespace tfturn
