// SPDX-License-Identifier: MIT
// FP32 Smart Turn v2, adapted from the long74 schedule at 9062f585.
#pragma once
namespace smart_turn {
inline constexpr const char* shaders = R"MSL(
// One 256-thread block per independent reduction. Each warp contributes
// one partial. Every warp reads all eight partials to broadcast the result.
// The two reductions use distinct scratch regions so readers never race.
#ifdef __METAL_VERSION__
#define V02_LOCAL threadgroup
#define V02_SYNC() threadgroup_barrier(mem_flags::mem_threadgroup)
#define V02_MAX(x) simd_max(x)
#else
#define V02_LOCAL
#define V02_SYNC() __syncthreads()
GPU_FN float v02_warp_max(float value) {
    for (int d = 16; d; d >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, d));
    return value;
}
#define V02_MAX(x) v02_warp_max(x)
#endif

template<bool Max>
GPU_FN float v02_reduce(float value, V02_LOCAL float* scratch, int tid) {
    float partial = Max ? V02_MAX(value) : WARP_SUM(value);
    const int lane = tid % 32;
    if (lane == 0) scratch[tid / 32] = partial;
    V02_SYNC();
    float v = lane < 8 ? scratch[lane] : (Max ? -3.402823466e38f : 0.0f);
    return Max ? V02_MAX(v) : WARP_SUM(v);
}

// Round the residual add before centering. Fast math on Metal otherwise
// rewrites (x + z) - shift, changing layer norms with a large DC offset.
GPU_FN float v02_plus(float x, float residual) {
#ifdef __METAL_VERSION__
    volatile float result = x + residual;
    return result;
#else
    return x + residual;
#endif
}

GPU_FN void v02_row(IN float* x, IN float* w, IN float* b, IN float* z, OUT float* out,
                    Step step, V02_LOCAL float* scratch, int row, int tid) {
    const int m = step.p[0], d = step.p[1];
    if (step.op == 0) {
        float total = 0;
        for (int i = tid; i < m * d; i += 256) total = fmaf(x[i], w[i % d], total);
        total = v02_reduce<false>(total, scratch, tid);
        if (!tid) out[0] = 1.0f / (1.0f + expf(-(total / float(m) + b[0])));
        return;
    }
    if (step.op == 4) {
        const int base = row * d;
        const bool rms = step.p[2], residual = step.p[3];
        const float shift = rms ? 0 : v02_plus(x[base], residual ? z[base] : 0);
        float mean = 0, sq = 0;
        for (int j = tid; j < d; j += 256) {
            const int i = base + j;
            float a = v02_plus(x[i], residual ? z[i] : 0) - shift;
            mean += a;
            sq = fmaf(a, a, sq);
        }
        mean = rms ? 0 : v02_reduce<false>(mean, scratch, tid) / float(d);
        sq = v02_reduce<false>(sq, scratch + 8, tid);
        float rstd = 1.0f / sqrtf(fmaf(-mean, mean, sq / float(d)) + AS_FLOAT(step.p[4]));
        for (int j = tid; j < d; j += 256) {
            const int i = base + j;
            float a = v02_plus(x[i], residual ? z[i] : 0) - shift;
            out[i] = fmaf(a, rstd, -mean * rstd) * w[j] + b[j];
        }
        return;
    }
    // Softmax and the probability of one token share the same denominator.
    const int start = row * m;
    float peak = -3.402823466e38f;
    for (int j = tid; j < m; j += 256) peak = fmaxf(peak, x[start + j]);
    peak = v02_reduce<true>(peak, scratch, tid);
    float den = 0;
    for (int j = tid; j < m; j += 256) den += expf(x[start + j] - peak);
    den = v02_reduce<false>(den, scratch + 8, tid);
    if (step.op == 21) {
        if (!tid) out[0] = expf(x[d] - peak) / den;
    } else {
        for (int j = tid; j < m; j += 256) out[start + j] = expf(x[start + j] - peak) / den;
    }
}
#undef V02_LOCAL
#undef V02_SYNC
#undef V02_MAX

// Read eight adjacent channels per time slice. Transpose the partial sums
// in threadgroup memory so each SIMD group can reduce one channel.
inline void time_sum(float value, uint tid, threadgroup float* tile, threadgroup float* totals) {
    tile[(tid % 8) * 32 + tid / 8] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(tile[tid]);
    if (tid % 32 == 0) totals[tid / 32] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Keep the subtraction separate under Metal fast math. Reassociating
// (x - origin) - shifted_mean loses precision on high-offset inputs.
inline float shifted(float value, float origin) {
    volatile float delta = value - origin;
    return delta;
}


inline float td_gn_add(float sum, float term, thread float& error) {
    float adjusted = shifted(term, error);
    volatile float next = sum + adjusted;
    error = shifted(shifted(next, sum), adjusted);
    return next;
}
inline float td_gelu(float x) { return x * (0.5f + 0.5f * erff(x * 0.7071067811865475f)); }
kernel void v02_time_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                          device const float* b [[buffer(2)]], device float* out [[buffer(4)]],
                          constant Step& step [[buffer(5)]], uint block [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint group [[simdgroup_index_in_threadgroup]]) {
    uint tid = group * 32 + lane;
    threadgroup float tile[256], sums[8], squares[8];
    // Frames n..m-1 are not stored. All of them equal frame n-1.
    uint m = step.p[0], d = step.p[1], n = step.p[2], rows = step.p[3], c = block * 8 + tid % 8;
    // Inactive channels still participate in every barrier.
    float sum = 0, sq = 0;
    float origin = c < d ? x[(n - 1) * d + c] : 0;
    float sum_error = 0, sq_error = 0;
    if (c < d)
        for (uint j = tid / 8; j < n; j += 32) sum = td_gn_add(sum, shifted(x[j * d + c], origin), sum_error);
    time_sum(sum, tid, tile, sums);
    float shifted_mean = sums[tid % 8] / float(m);
    if (c < d) {
        for (uint j = tid / 8; j < n; j += 32) {
            float delta = shifted(x[j * d + c], origin) - shifted_mean;
            volatile float term = delta * delta;
            sq = td_gn_add(sq, term, sq_error);
        }
    }
    time_sum(sq, tid, tile, squares);
    if (c >= d) return;
    float total = squares[tid % 8] + float(m - n) * shifted_mean * shifted_mean;
    float denom = sqrt(total / float(m) + 1e-5f);
    for (uint j = tid / 8; j < rows; j += 32) {
        uint at = j * d + c;
        // Round before the activation, as when it reads the value from memory.
        volatile float y = (shifted(x[at], origin) - shifted_mean) / denom * w[c] + b[c];
        out[at] = step.p[15] ? td_gelu(y) : y;
    }
}
kernel void v02_rows(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                     device const float* b [[buffer(2)]], device const float* z [[buffer(3)]],
                     device float* out [[buffer(4)]], constant Step& step [[buffer(5)]],
                     uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                     uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[16];
    v02_row(x, w, b, z, out, step, scratch, row, group * 32 + lane);
}
#include <metal_simdgroup_matrix>
kernel void td_mma(device const float4* x [[buffer(0)]],
                   device const float4* w [[buffer(1)]],
                   device const float* bias [[buffer(2)]],
                   device float* out [[buffer(3)]],
                   constant uint4& dims [[buffer(4)]],
                   constant uint& activated [[buffer(5)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint stride = 20;
    alignas(16) threadgroup float a[32 * stride], b[64 * stride];
    const uint row = group.y * 32, col = group.x * 64;
    const uint sm = (sg >> 1) * 16, sn = (sg & 1) * 32;
    const uint m = dims.x, n = dims.y, k4 = dims.z / 4, ld4 = dims.w / 4;
    const uint r = tid / 4, u = tid % 4;
    simdgroup_float8x8 acc[2][4];
    const float h = bias[col + tid % 64];
    for (uint j = tid; j < 8 * 64; j += 128) b[j] = h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        simdgroup_load(acc[0][j], b + sn + j * 8, 64);
        acc[1][j] = acc[0][j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < k4; t += 4) {
        float4 v(0.0f);
        if (row + r < m) v = x[(row + r) * ld4 + t + u];
        *reinterpret_cast<threadgroup float4*>(a + r * stride + u * 4) = v;
        #pragma unroll
        for (uint off = 0; off < 64; off += 32)
            *reinterpret_cast<threadgroup float4*>(b + (r + off) * stride + u * 4) =
                w[(col + r + off) * k4 + t + u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 16; kk += 8) {
            simdgroup_float8x8 left[2];
            simdgroup_load(left[0], a + sm * stride + kk, stride);
            simdgroup_load(left[1], a + (sm + 8) * stride + kk, stride);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 right;
                simdgroup_load(right, b + (sn + j * 8) * stride + kk, stride, 0, true);
                #pragma unroll
                for (uint i = 0; i < 2; ++i)
                    simdgroup_multiply_accumulate(acc[i][j], left[i], right, acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // b can now hold four independent 8x32 result tiles. Keep the lanes
    // of every SIMD group in both barriers even if no valid rows remain.
    threadgroup float* tile = b + sg * 256;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], tile + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const uint y = row + sm + i * 8 + j;
            const float value = tile[j * 32 + lane];
            if (y < m) out[y * n + col + sn + lane] = activated ? td_gelu(value) : value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// One thread reuses the ten weights across four consecutive windows.
// The final block contains only three windows, so never read its fourth.
kernel void td_stem10(device const float* x [[buffer(0)]],
                      device const float* w [[buffer(1)]],
                      device const float* bias [[buffer(2)]],
                      device float* out [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
    const uint c = id % 512, t = (id / 512) * 4;
    float4 sums(bias[c]);
    #pragma unroll
    for (uint j = 0; j < 10; ++j) {
        const float h = w[c * 10 + j];
        const uint p = t * 5 + j;
        const float4 v(x[p], x[p + 5], x[p + 10], t + 3 < 51199 ? x[p + 15] : 0.0f);
        sums = fma(v, float4(h), sums);
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        if (t + i < 51199) out[(t+i)*512+c] = sums[i];
}


kernel void td_position(device const float4* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device const float* bias [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        constant uint& rows [[buffer(4)]],
                        uint2 tile [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint stride=52;
    alignas(16) threadgroup float panel[143*stride], tmp[2*8*24];
    const uint y=tile.x*16, group=tile.y, c=group*48+sg*24;
    for(uint i=tid;i<143*12;i+=64) {
        const uint row=i/12, vec=i%12;
        const int t=int(y+row)-64;
        float4 v(0.0f);
        if(t>=0 && t<int(rows)) v=x[uint(t)*192+group*12+vec];
        *reinterpret_cast<threadgroup float4*>(panel+row*stride+vec*4)=v;
    }
    threadgroup float* seed=tmp+sg*8*24;
    for(uint i=lane;i<8*24;i+=32) seed[i]=bias[c+i%24];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[2][3];
    #pragma unroll
    for(uint j=0;j<3;++j) {
        simdgroup_load(acc[0][j],seed+j*8,24);
        acc[1][j]=acc[0][j];
    }
    // Skip only taps outside the input for every row of this group.
    const uint begin=y<49u ? 49u-y : 0u, end=min(128u,rows+64u-y);
    for(uint tap=begin;tap<end;++tap) {
        #pragma unroll
        for(uint k=0;k<48;k+=8) {
            simdgroup_float8x8 a0,a1;
            simdgroup_load(a0,panel+tap*stride+k,stride);
            simdgroup_load(a1,panel+(tap+8)*stride+k,stride);
            #pragma unroll
            for(uint j=0;j<3;++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b,w+((c+j*8)*128+tap)*48+k,6144,0,true);
                simdgroup_multiply_accumulate(acc[0][j],a0,b,acc[0][j]);
                simdgroup_multiply_accumulate(acc[1][j],a1,b,acc[1][j]);
            }
        }
    }
    #pragma unroll
    for(uint j=0;j<3;++j) {
        simdgroup_store(acc[0][j],out+y*768+c+j*8,768);
        simdgroup_store(acc[1][j],out+(y+8)*768+c+j*8,768);
    }
}

// Thirty-two queries of one head share every read of keys and values, and 8x8
// matrix products replace the scalar ones. Each block of 32 keys updates a
// running softmax: a higher peak score scales down the sums so far.
kernel void td_attention32(device const float4* q [[buffer(0)]],
                           device const float4* k [[buffer(1)]],
                           device const float4* v [[buffer(2)]],
                           device const float* limit [[buffer(3)]],
                           device float* out [[buffer(4)]],
                           constant Step& step [[buffer(5)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 a[512], b[512];
    threadgroup float weights[4 * 256], scales[4 * 64];
    const uint rows = step.p[0], first = tile.x * 32, base = tile.y * 16;
    const uint end = min(uint(limit[0]), uint(step.p[1]));
    for (uint i = tid; i < 512; i += 128) {
        const uint row = first + i / 16;
        a[i] = row < rows ? q[row * 192 + base + i % 16] : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* left = reinterpret_cast<threadgroup float*>(a);
    threadgroup const float* right = reinterpret_cast<threadgroup const float*>(b);
    threadgroup float* weight = weights + sg * 256;
    threadgroup float* scale = scales + sg * 64;
    simdgroup_float8x8 query[8], acc[8];
    float high[8], den[8];
    #pragma unroll
    for (uint d = 0; d < 8; ++d) {
        simdgroup_load(query[d], left + sg * 512 + d * 8, 64);
        acc[d] = simdgroup_float8x8(0.0f);
        high[d] = -3.402823466e38f;
        den[d] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint key = 0; key < end; key += 32) {
        for (uint i = tid; i < 512; i += 128) {
            const uint row = key + i / 16, at = row * 192 + base + i % 16;
            a[i] = row < end ? k[at] : float4(0.0f);
            b[i] = row < end ? v[at] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 score(0.0f), keys;
            #pragma unroll
            for (uint d = 0; d < 8; ++d) {
                simdgroup_load(keys, left + j * 512 + d * 8, 64, 0, true);
                simdgroup_multiply_accumulate(score, query[d], keys, score);
            }
            simdgroup_store(score, weight + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool valid = key + lane < end;
        float past[8];
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            const float score = valid ? weight[r * 32 + lane] * 0.125f : -3.402823466e38f;
            const float peak = max(high[r], simd_max(score));
            const float present = valid ? exp(score - peak) : 0.0f;
            past[r] = exp(high[r] - peak);
            den[r] = fma(past[r], den[r], simd_sum(present));
            high[r] = peak;
            weight[r * 32 + lane] = present;
        }
        for (uint i = lane; i < 64; i += 32) scale[i] = i / 8 == i % 8 ? past[i / 8] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 decay, share[4];
        simdgroup_load(decay, scale, 8);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) simdgroup_load(share[j], weight + j * 8, 32);
        #pragma unroll
        for (uint d = 0; d < 8; ++d) {
            simdgroup_float8x8 next, values;
            simdgroup_multiply(next, decay, acc[d]);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(values, right + j * 512 + d * 8, 64);
                simdgroup_multiply_accumulate(next, share[j], values, next);
            }
            acc[d] = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint d = 0; d < 8; ++d) simdgroup_store(acc[d], left + sg * 512 + d * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 512; i += 32) {
        const uint row = first + sg * 8 + i / 64;
        if (row < rows) out[(row * 192 + base) * 4 + i % 64] = left[sg * 512 + i] / den[i / 64];
    }
}
)MSL";
} // namespace smart_turn
