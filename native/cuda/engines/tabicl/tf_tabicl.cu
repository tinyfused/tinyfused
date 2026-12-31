// SPDX-License-Identifier: MIT
#include <cuda_fp16.h>
#include "tf_cuda_wmma.cuh"
#ifdef TF_TABICL_FP32
using Projection = float;
#else
using Projection = __half;
#endif

#define DEV
#define SHARED __shared__
#define REF(T) T&
#define ABS fabsf
#define MIN min
#define MAX max
#define POW powf
#define COS cosf
#define SIN sinf
#define EXP __expf
#define RSQRT rsqrtf
#define ISFINITE isfinite
#define ERF erff
#define WARP_SUM warp_sum
#define WARP_MAX warp_max
#define GROUP_BARRIER __syncthreads()

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int i = 16; i; i /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, i));
    return x;
}

struct Params {
    int rows, d, k, seq, keys, heads, q_stride, kv_stride, base, mode;
    int cols, train, cls, normalize;
    float rope_base;
};

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + ERF(x * 0.7071067811865475f));
}

__device__ __forceinline__ float norm_stats(DEV const float* src, int d, int lane, REF(float) mean) {
    float local = 0;
    if (d % 4 == 0) {
        for (int j = lane; j < d / 4; j += 32) {
            const float4 v = reinterpret_cast<const float4*>(src)[j];
            local += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int j = lane; j < d; j += 32) local += src[j];
    }
    mean = WARP_SUM(local) / float(d);
    local = 0;
    if (d % 4 == 0) {
        for (int j = lane; j < d / 4; j += 32) {
            const float4 v = reinterpret_cast<const float4*>(src)[j];
            const float x = v.x - mean, y = v.y - mean, z = v.z - mean, w = v.w - mean;
            local += (x*x + y*y) + (z*z + w*w);
        }
    } else {
        for (int j = lane; j < d; j += 32) {
            const float v = src[j] - mean;
            local += v*v;
        }
    }
    return RSQRT(WARP_SUM(local) / float(d) + 1e-5f);
}

__device__ __forceinline__ void write_norm(DEV const float* src, DEV const float* weight, DEV const float* bias,
                       DEV Projection* dst, int d, int lane, bool cast_only) {
    float mean = 0;
    const float inv = cast_only ? 1.f : norm_stats(src, d, lane, mean);
    if (d % 4 == 0) {
        for (int j = lane; j < d / 4; j += 32) {
            float4 v = reinterpret_cast<const float4*>(src)[j];
            if (!cast_only) {
                const float4 w = __ldg(reinterpret_cast<const float4*>(weight) + j);
                const float4 b = __ldg(reinterpret_cast<const float4*>(bias) + j);
                v = make_float4((v.x-mean)*inv*w.x+b.x, (v.y-mean)*inv*w.y+b.y,
                                (v.z-mean)*inv*w.z+b.z, (v.w-mean)*inv*w.w+b.w);
            }
#ifdef TF_TABICL_FP32
            reinterpret_cast<float4*>(dst)[j] = v;
#else
            reinterpret_cast<half2*>(dst)[2*j] = __floats2half2_rn(v.x, v.y);
            reinterpret_cast<half2*>(dst)[2*j+1] = __floats2half2_rn(v.z, v.w);
#endif
        }
    } else {
        for (int j = lane; j < d; j += 32)
            dst[j] = Projection(cast_only ? src[j] : (src[j]-mean)*inv * weight[j] + bias[j]);
    }
}

#if TF_SM_ARCH < 70 || defined(TF_TABICL_FP32)
__device__ __forceinline__ float rotate(DEV const Projection* vector, DEV const float* angles, int component) {
    float v = float(vector[component]);
    float pair = float(vector[component ^ 1]);
    return v * angles[component & ~1] + ((component & 1) ? pair : -pair) * angles[component | 1];
}

#else
__device__ __forceinline__ half2 rotate2(half2 vector, const float2* angles) {
    const float2 v = __half22float2(vector), a = __ldg(angles);
    return __floats2half2_rn(v.x * a.x - v.y * a.y, v.y * a.x + v.x * a.y);
}
#endif

extern "C" __global__ void tabicl_normalize(
    const float* x,
    Projection* out,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int f = group + p.base;
    float mean = 0, inv_std = 1, prescale = 1;
    if (p.normalize) {
        float largest = 0;
        for (int j = tid; j < p.train; j += 32)
            largest = MAX(largest, ABS(x[j*p.cols + f]));
        largest = WARP_MAX(largest);
        if (largest > 1e10f) prescale = 1.f / largest;
        float sum = 0;
        for (int j = tid; j < p.train; j += 32) sum += x[j*p.cols + f] * prescale;
        mean = WARP_SUM(sum) / float(p.train);
        float sq = 0;
        for (int j = tid; j < p.train; j += 32) {
            float diff = x[j*p.cols + f] * prescale - mean;
            sq += diff * diff;
        }
        const float safe_scale = MAX(prescale, 1e-19f);
        inv_std = RSQRT(WARP_SUM(sq) / float(p.train) + 1e-6f * safe_scale * safe_scale);
        if (!ISFINITE(inv_std)) inv_std = prescale == 1.f ? 1000.f : 0.f;
    }
    for (int j = tid; j < p.rows; j += 32) {
        float value = (x[j*p.cols + f] * prescale - mean) * inv_std;
        out[f*p.rows + j] = Projection(MAX(-65504.f, MIN(value, 65504.f)));
    }
}

extern "C" __global__ void tabicl_repeat(
    const float* points,
    float* out,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int i = group*128 + tid + p.base;
    if (i < p.rows) out[i] = points[i%p.d];
}

extern "C" __global__ void tabicl_norm(
    const float* src,
    const float* weight,
    const float* bias,
    Projection* dst,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int row = group + p.base;
    src += ((row/p.keys)*p.seq + row%p.keys)*p.d;
    dst += row*p.d;
    write_norm(src, weight, bias, dst, p.d, tid, p.mode != 0);
}

template<int Packs>
__device__ __forceinline__ void residual_norm_warp(
    const float4* projection, const float4* projection_bias,
    const float4* weight, const float4* bias, float4* residual, half2* out, int lane) {
    float4 values[Packs];
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int c = i*32 + lane;
        const float4 x = residual[c], v = projection[c], b = __ldg(projection_bias + c);
        const float4 y = make_float4(x.x+(v.x+b.x), x.y+(v.y+b.y), x.z+(v.z+b.z), x.w+(v.w+b.w));
        values[i] = y;
        residual[c] = y;
        sum += (y.x+y.y)+(y.z+y.w);
    }
    constexpr float inv_d = 1.f / (128*Packs);
    const float mean = warp_sum(sum)*inv_d;
    float square = 0.f;
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const float4 y = values[i];
        const float a = y.x-mean, b = y.y-mean, c = y.z-mean, d = y.w-mean;
        values[i] = make_float4(a, b, c, d);
        square += (a*a+b*b)+(c*c+d*d);
    }
    const float inv = rsqrtf(warp_sum(square)*inv_d+1e-5f);
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int c = i*32 + lane;
        const float4 y = values[i], w = __ldg(weight + c), b = __ldg(bias + c);
        out[2*c] = __floats2half2_rn(y.x*inv*w.x+b.x, y.y*inv*w.y+b.y);
        out[2*c+1] = __floats2half2_rn(y.z*inv*w.z+b.z, y.w*inv*w.w+b.w);
    }
}

extern "C" __global__ void tabicl_residual_norm(
    const float* projection, const float* projection_bias,
    const float* weight, const float* bias, float* residual, Projection* out,
    const void*, const void*, const void*, Params p) {
    const int row = (int(blockIdx.x) + p.base) * p.d, tid = threadIdx.x;
    projection += row;
    residual += row;
    out += row;
#ifndef TF_TABICL_FP32
    if (p.d == 128 || p.d == 512) {
        const auto src = reinterpret_cast<const float4*>(projection);
        const auto add = reinterpret_cast<const float4*>(projection_bias);
        const auto w = reinterpret_cast<const float4*>(weight), b = reinterpret_cast<const float4*>(bias);
        auto x = reinterpret_cast<float4*>(residual);
        auto normalized = reinterpret_cast<half2*>(out);
        if (p.d == 128) residual_norm_warp<1>(src, add, w, b, x, normalized, tid);
        else residual_norm_warp<4>(src, add, w, b, x, normalized, tid);
        return;
    }
#endif
    if (p.d % 4 == 0) {
        auto dst = reinterpret_cast<float4*>(residual);
        const auto src = reinterpret_cast<const float4*>(projection);
        for (int j = tid; j < p.d / 4; j += 32) {
            const float4 x = dst[j], v = src[j];
            const float4 b = __ldg(reinterpret_cast<const float4*>(projection_bias) + j);
            dst[j] = make_float4(x.x+(v.x+b.x), x.y+(v.y+b.y), x.z+(v.z+b.z), x.w+(v.w+b.w));
        }
    } else {
        for (int j = tid; j < p.d; j += 32) residual[j] += projection[j] + __ldg(projection_bias + j);
    }
    write_norm(residual, weight, bias, out, p.d, tid, false);
}

extern "C" __global__ void tabicl_angles(
    float* angles,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int i = group*128 + tid + p.base;
    if (i >= p.rows) return;
    const int position = i / (p.d/2), pair = i % (p.d/2);
    const float phase = float(position) * POW(p.rope_base, -2.f * float(pair) / float(p.d));
    angles[2*i] = COS(phase);
    angles[2*i+1] = SIN(phase);
}

extern "C" __global__ void tabicl_softmax(const float* scores, Projection* probabilities, int keys) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    scores += size_t(row) * keys;
    probabilities += size_t(row) * keys;
    float largest = -__int_as_float(0x7f800000);
    for (int k = lane; k < keys; k += 32) largest = fmaxf(largest, scores[k]);
    largest = WARP_MAX(largest);
    float sum = 0;
    for (int k = lane; k < keys; k += 32) sum += __expf(scores[k] - largest);
    const float inv = 1.0f / WARP_SUM(sum);
    for (int k = lane; k < keys; k += 32)
        probabilities[k] = Projection(__expf(scores[k] - largest) * inv);
}

#if TF_SM_ARCH >= 70 && !defined(TF_TABICL_FP32)
extern "C" __global__ void tabicl_row_flash(
    const Projection* q, const Projection* kv, const float* angles, Projection* out,
    const void*, const void*, const void*, const void*, const void*, Params p) {
    using namespace tfwmma;
    constexpr int rows = 32, cols = 16, key_tile = 8;
    __shared__ __align__(32) Projection sq[rows * cols], sk[rows * cols], sv[rows * cols];
    __shared__ __align__(32) float scores[rows * rows], result[rows * cols];
    __shared__ __align__(32) Projection prob[rows * rows];
    const int lane = threadIdx.x, block = int(blockIdx.x) + p.base;
    const int batch = block / p.heads, head = block % p.heads;
    q += batch * p.seq * p.q_stride + head * cols;
    kv += batch * p.keys * p.kv_stride + head * cols;
    for (int i = lane; i < rows * cols / 2; i += 32) {
        const int row = i / (cols / 2), c = i % (cols / 2) * 2;
        const half2 zero = __float2half2_rn(0);
        half2 q2 = zero, k2 = zero, v2 = zero;
        if (row < p.seq) {
            const auto* angle = reinterpret_cast<const float2*>(angles + row * cols + c);
            q2 = rotate2(*reinterpret_cast<const half2*>(q + row * p.q_stride + c), angle);
            const auto* key = kv + row * p.kv_stride + c;
            k2 = rotate2(*reinterpret_cast<const half2*>(key), angle);
            v2 = *reinterpret_cast<const half2*>(key + p.d);
        }
        reinterpret_cast<half2*>(sq)[i] = q2;
        reinterpret_cast<half2*>(sk)[i] = k2;
        reinterpret_cast<half2*>(sv)[i] = v2;
    }
    __syncwarp();

    fragment<matrix_a, rows, key_tile, cols, Projection, row_major> query;
    load_matrix_sync(query, sq, cols);
    for (int j = 0; j < p.keys; j += key_tile) {
        fragment<matrix_b, rows, key_tile, cols, Projection, col_major> key;
        fragment<accumulator, rows, key_tile, cols, float> qk;
        load_matrix_sync(key, sk + j * cols, cols);
        fill_fragment(qk, 0.f);
        mma_sync(qk, query, key, qk);
        store_matrix_sync(scores + j, qk, rows, mem_row_major);
    }
    __syncwarp();

    float peak = -__int_as_float(0x7f800000);
    for (int j = 0; j < p.keys; ++j) peak = fmaxf(peak, scores[lane * rows + j]);
    float total = 0.f;
    for (int j = 0; j < rows; ++j) {
        const float weight = j < p.keys ? __expf((scores[lane * rows + j] - peak) * 0.25f) : 0.f;
        prob[lane * rows + j] = Projection(weight);
        total += weight;
    }
    __syncwarp();

    for (int c = 0; c < cols; c += key_tile) {
        fragment<accumulator, rows, key_tile, cols, float> pv;
        fill_fragment(pv, 0.f);
        for (int j = 0; j < p.keys; j += cols) {
            fragment<matrix_a, rows, key_tile, cols, Projection, row_major> probability;
            fragment<matrix_b, rows, key_tile, cols, Projection, row_major> value;
            load_matrix_sync(probability, prob + j, rows);
            load_matrix_sync(value, sv + j * cols + c, cols);
            mma_sync(pv, probability, value, pv);
        }
        store_matrix_sync(result + c, pv, cols, mem_row_major);
    }
    __syncwarp();
    if (lane < p.seq) {
        Projection* dst = out + (batch * p.seq + lane) * p.d + head * cols;
        const float inv = 1.f / total;
        for (int c = 0; c < cols; ++c) dst[c] = Projection(result[lane * cols + c] * inv);
    }
}

template<bool Rope>
__device__ __forceinline__ void flash(const Projection* q, const Projection* kv, const float* angles,
                                      Projection* out, Params p) {
    // A warp owns a disjoint query tile. K/V tiles stream through shared
    // memory, with tensor core matmuls on either side of the online softmax.
    using namespace tfwmma;
    constexpr int qt = 16, kt = 16;
    extern __shared__ __align__(32) unsigned char storage[];
    const int tid = int(threadIdx.x), block = int(blockIdx.x)+p.base;
    const int q_tiles = (p.seq+qt-1)/qt;
    const int batch = block/(p.heads*q_tiles), head = block/q_tiles%p.heads;
    const int query = block%q_tiles*qt;
    const int hs = p.d/p.heads, hp = (hs+15)/16*16;
    const int q_base = (batch*p.seq+query)*p.q_stride + head*hs;
    const int kv_base = batch*p.keys*p.kv_stride + head*hs;
    Projection* sq = reinterpret_cast<Projection*>(storage);
    Projection* sk = sq+qt*hp;
    Projection* sv = sk+kt*hp;
    float* scores = reinterpret_cast<float*>(sv+kt*hp);
    Projection* probs = reinterpret_cast<Projection*>(scores+qt*kt);
    float* numerator = reinterpret_cast<float*>(probs+qt*kt);
    float* product = numerator+qt*hp;

    if constexpr (Rope) {
        for (int j = tid; j < qt*hp/2; j += 32) {
            const int row = j/(hp/2), c = j%(hp/2)*2;
            half2 value = __float2half2_rn(0);
            if (query+row < p.seq && c < hs) {
                const auto src = reinterpret_cast<const half2*>(q+q_base+row*p.q_stride+c);
                value = rotate2(*src, reinterpret_cast<const float2*>(angles+(query+row)*hs+c));
            }
            reinterpret_cast<half2*>(sq)[j] = value;
        }
        for (int j = tid; j < qt*hp; j += 32) numerator[j] = 0;
    } else {
        for (int j = tid; j < qt*hp; j += 32) {
            const int row = j/hp, c = j%hp;
            float value = 0;
            if (query+row < p.seq && c < hs) {
                const Projection* src = q+q_base+row*p.q_stride;
                value = float(src[c]);
            }
            sq[j] = Projection(value);
            numerator[j] = 0;
        }
    }

    const float scale = rsqrtf(float(hs));
    const int r = tid/2, l = tid%2;
    float row_max = -__int_as_float(0x7f800000), row_sum = 0;
    for (int start = 0; start < p.keys; start += kt) {
        const int length = min(kt,p.keys-start);
        if constexpr (Rope) {
            for (int j = tid; j < kt*hp/2; j += 32) {
                const int row = j/(hp/2), c = j%(hp/2)*2;
                half2 key = __float2half2_rn(0), value = __float2half2_rn(0);
                if (row < length && c < hs) {
                    const Projection* src = kv+kv_base+(start+row)*p.kv_stride+c;
                    key = rotate2(*reinterpret_cast<const half2*>(src),
                                  reinterpret_cast<const float2*>(angles+(start+row)*hs+c));
                    value = *reinterpret_cast<const half2*>(src+p.d);
                }
                reinterpret_cast<half2*>(sk)[j] = key;
                reinterpret_cast<half2*>(sv)[j] = value;
            }
        } else {
            for (int j = tid; j < kt*hp; j += 32) {
                const int row = j/hp, c = j%hp;
                float key = 0, value = 0;
                if (row < length && c < hs) {
                    const Projection* src = kv+kv_base+(start+row)*p.kv_stride;
                    key = float(src[c]);
                    value = float(src[p.d+c]);
                }
                sk[j] = Projection(key);
                sv[j] = Projection(value);
            }
        }
        __syncwarp();
        fragment<accumulator, qt, kt, 16, float> score;
        fill_fragment(score,0.f);
        for (int c = 0; c < hp; c += 16) {
            fragment<matrix_a, qt, kt, 16, Projection, row_major> qa;
            fragment<matrix_b, qt, kt, 16, Projection, col_major> kb;
            load_matrix_sync(qa,sq+c,hp);
            load_matrix_sync(kb,sk+c,hp);
            mma_sync(score,qa,kb,score);
        }
        store_matrix_sync(scores,score,kt,mem_row_major);
        __syncwarp();

        float next = row_max;
        for (int j = l; j < length; j += 2) next = fmaxf(next,scores[r*kt+j]*scale);
        next = fmaxf(next,__shfl_xor_sync(0xffffffff,next,1));
        const float correction = __expf(row_max-next);
        float sum = 0;
        for (int j = l; j < kt; j += 2) {
            float weight = j < length ? __expf(scores[r*kt+j]*scale-next) : 0.f;
            probs[r*kt+j] = Projection(weight);
            sum += weight;
        }
        sum += __shfl_xor_sync(0xffffffff,sum,1);
        row_sum = row_sum*correction+sum;
        row_max = next;
        __syncwarp();
        fragment<matrix_a, qt, 16, kt, Projection, row_major> pa;
        load_matrix_sync(pa,probs,kt);
        for (int c = 0; c < hp; c += 16) {
            fragment<matrix_b, qt, 16, kt, Projection, row_major> vb;
            fragment<accumulator, qt, 16, kt, float> acc;
            load_matrix_sync(vb,sv+c,hp);
            fill_fragment(acc,0.f);
            mma_sync(acc,pa,vb,acc);
            store_matrix_sync(product,acc,16,mem_row_major);
            __syncwarp();
            for (int j = l; j < 16; j += 2) {
                const int idx = r*hp+c+j;
                numerator[idx] = numerator[idx]*correction+product[r*16+j];
            }
            __syncwarp();
        }
    }

    if (query+r < p.seq) {
        const int target = ((batch*p.seq+query+r)*p.d)+head*hs;
        for (int c = l; c < hs; c += 2) out[target+c] = Projection(numerator[r*hp+c]/row_sum);
    }
}
extern "C" __global__ void tabicl_flash(
    const Projection* q,
    const Projection* kv,
    const float* angles,
    Projection* out,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    flash<false>(q, kv, angles, out, p);
}

extern "C" __global__ void tabicl_flash_rope(
    const Projection* q,
    const Projection* kv,
    const float* angles,
    Projection* out,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    flash<true>(q, kv, angles, out, p);
}

#else
extern "C" __global__ void tabicl_flash(
    const Projection* q,
    const Projection* kv,
    const float* angles,
    Projection* out,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    // The full-precision plan also uses this path on newer GPUs.
    // Four query warps share K/V tiles. Merge softmax statistics in FP32
    // and keep the output numerator in registers across the entire key sequence.
    constexpr int tile = 16, max_width = 256;
    SHARED Projection values[tile*max_width];
    SHARED float keys[tile*max_width];
    const int block = group + p.base, lane = tid & 31, warp = tid/32;
    const int q_tiles = (p.seq+3)/4;
    const int batch = block / (p.heads*q_tiles);
    const int head = block / q_tiles % p.heads;
    const int query = (block%q_tiles)*4 + warp;
    const int hs = p.d / p.heads, strips = (hs+31)/32;
    const int head_offset = head*hs;
    const float scale = RSQRT(float(hs));
    const int q_row = batch*p.seq + query;
    const int kv_base = batch*p.keys*p.kv_stride + head_offset;
    float query_values[8] = {}, acc[8] = {};
    if (query < p.seq) {
        for (int j = 0; j < strips; ++j) {
            const int c = lane + 32*j;
            if (c < hs) {
                DEV const Projection* src = q + q_row*p.q_stride + head_offset;
                query_values[j] = (p.mode ? rotate(src, angles + query*hs, c) : float(src[c])) * scale;
            }
        }
    }

    float row_max = -__int_as_float(0x7f800000), row_sum = 0;
    for (int start = 0; start < p.keys; start += tile) {
        const int length = MIN(tile, p.keys - start);
        for (int j = tid; j < length*hs; j += 128) {
            const int key = j/hs, c = j%hs;
            DEV const Projection* src = kv + kv_base + (start+key)*p.kv_stride;
            keys[key*max_width + c] = p.mode ? rotate(src, angles + (start+key)*hs, c)
                                           : float(src[c]);
            values[key*max_width + c] = src[p.d+c];
        }
        GROUP_BARRIER;
        if (query < p.seq) {
            float logits[tile];
            float next_max = row_max;
            for (int key = 0; key < length; ++key) {
                float dot = 0;
                for (int j = 0; j < strips; ++j) {
                    const int c = lane + 32*j;
                    if (c < hs) dot += query_values[j] * keys[key*max_width + c];
                }
                logits[key] = WARP_SUM(dot);
                next_max = MAX(next_max, logits[key]);
            }
            const float correction = EXP(row_max - next_max);
            row_sum *= correction;
            for (int j = 0; j < strips; ++j) acc[j] *= correction;
            for (int key = 0; key < length; ++key) {
                const float weight = EXP(logits[key] - next_max);
                row_sum += weight;
                for (int j = 0; j < strips; ++j) {
                    const int c = lane + 32*j;
                    if (c < hs) acc[j] += weight * float(values[key*max_width + c]);
                }
            }
            row_max = next_max;
        }
        GROUP_BARRIER;
    }
    if (query < p.seq) {
        for (int j = 0; j < strips; ++j) {
            const int c = lane + 32*j;
            if (c < hs) out[q_row*p.d + head_offset+c] = Projection(acc[j]/row_sum);
        }
    }
}

#endif

#ifdef TF_TABICL_FP32
// Each thread owns one query, so a dot product needs no shuffles. Blocks of 16 keys update
// the row softmax online, as in tabicl_flash.
template<int Width>
__device__ __forceinline__ void flash_queries(
    const float* q, const float* kv, const float* angles, float* out, const Params& p) {
    constexpr int queries = 32, tile = 16, pairs = Width / 2, vectors = Width / 4;
    __shared__ __align__(16) float keys[tile * Width], values[tile * Width];
    const int lane = threadIdx.x, block = int(blockIdx.x) + p.base;
    const int q_tiles = (p.seq + queries - 1) / queries;
    const int batch = block / (p.heads * q_tiles), head = block / q_tiles % p.heads;
    const int query = block % q_tiles * queries + lane;
    const bool live = query < p.seq;
    const auto* rope = reinterpret_cast<const float2*>(angles);
    auto rotated = [&](const float* row, int position, int pair) {
        const float2 v = reinterpret_cast<const float2*>(row)[pair];
        if (!p.mode) return v;
        const float2 a = __ldg(rope + position * pairs + pair);
        return make_float2(v.x * a.x - v.y * a.y, v.y * a.x + v.x * a.y);
    };
    q += (batch * p.seq + query) * p.q_stride + head * Width;
    kv += batch * p.keys * p.kv_stride + head * Width;
    const float scale = rsqrtf(float(Width));
    float x[Width], sum[Width];
    #pragma unroll
    for (int pair = 0; pair < pairs; ++pair) {
        const float2 v = live ? rotated(q, query, pair) : make_float2(0, 0);
        x[2 * pair] = v.x * scale;
        x[2 * pair + 1] = v.y * scale;
        sum[2 * pair] = sum[2 * pair + 1] = 0;
    }
    float row_max = -__int_as_float(0x7f800000), row_sum = 0;
    for (int start = 0; start < p.keys; start += tile) {
        #pragma unroll
        for (int j = lane; j < tile * pairs; j += 32) {
            const int key = start + j / pairs, pair = j % pairs;
            float2 k = make_float2(0, 0), v = k;
            if (key < p.keys) {
                const float* row = kv + key * p.kv_stride;
                k = rotated(row, key, pair);
                v = reinterpret_cast<const float2*>(row + p.d)[pair];
            }
            reinterpret_cast<float2*>(keys)[j] = k;
            reinterpret_cast<float2*>(values)[j] = v;
        }
        __syncwarp();
        float logits[tile], next_max = row_max;
        #pragma unroll
        for (int key = 0; key < tile; ++key) {
            float dot = 0;
            #pragma unroll
            for (int j = 0; j < vectors; ++j) {
                const float4 k = reinterpret_cast<const float4*>(keys)[key * vectors + j];
                dot += x[4*j] * k.x + x[4*j+1] * k.y + x[4*j+2] * k.z + x[4*j+3] * k.w;
            }
            logits[key] = start + key < p.keys ? dot : -__int_as_float(0x7f800000);
            next_max = fmaxf(next_max, logits[key]);
        }
        const float correction = __expf(row_max - next_max);
        row_sum *= correction;
        #pragma unroll
        for (int c = 0; c < Width; ++c) sum[c] *= correction;
        #pragma unroll
        for (int key = 0; key < tile; ++key) {
            const float weight = __expf(logits[key] - next_max);
            row_sum += weight;
            #pragma unroll
            for (int j = 0; j < vectors; ++j) {
                const float4 v = reinterpret_cast<const float4*>(values)[key * vectors + j];
                sum[4*j] += weight * v.x;
                sum[4*j+1] += weight * v.y;
                sum[4*j+2] += weight * v.z;
                sum[4*j+3] += weight * v.w;
            }
        }
        row_max = next_max;
        __syncwarp();
    }
    if (!live) return;
    out += (batch * p.seq + query) * p.d + head * Width;
    #pragma unroll
    for (int j = 0; j < vectors; ++j)
        reinterpret_cast<float4*>(out)[j] = make_float4(sum[4*j] / row_sum, sum[4*j+1] / row_sum,
                                                        sum[4*j+2] / row_sum, sum[4*j+3] / row_sum);
}

extern "C" __global__ void tabicl_flash_16(
    const float* q, const float* kv, const float* angles, float* out,
    const void*, const void*, const void*, const void*, const void*, Params p) {
    flash_queries<16>(q, kv, angles, out, p);
}

extern "C" __global__ void tabicl_flash_32(
    const float* q, const float* kv, const float* angles, float* out,
    const void*, const void*, const void*, const void*, const void*, Params p) {
    flash_queries<32>(q, kv, angles, out, p);
}
#endif

extern "C" __global__ void tabicl_assemble(
    const float* scale,
    const float* bias,
    const Projection* scalar,
    const float* cls,
    const float* sw,
    const float* sb,
    const float* bw,
    const float* bb,
    float* out,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int idx = group + p.base;
    const int token = idx % (p.cols+p.cls), row = idx / (p.cols+p.cls);
    out += idx*p.d;
    if (token < p.cls) {
        for (int j = tid; j < p.d; j += 32) out[j] = cls[token*p.d+j];
        return;
    }
    const int source = (token-p.cls)*p.rows + row;
    scale += source*p.d;
    bias += source*p.d;
    float scale_mean, bias_mean;
    const float scale_inv = norm_stats(scale, p.d, tid, scale_mean);
    const float bias_inv = norm_stats(bias, p.d, tid, bias_mean);
    const float x = float(scalar[source]);
    if (p.d % 4 == 0) {
        for (int j = tid; j < p.d / 4; j += 32) {
            const float4 s = reinterpret_cast<const float4*>(scale)[j];
            const float4 v = reinterpret_cast<const float4*>(bias)[j];
            const float4 a = __ldg(reinterpret_cast<const float4*>(sw) + j);
            const float4 b = __ldg(reinterpret_cast<const float4*>(sb) + j);
            const float4 c = __ldg(reinterpret_cast<const float4*>(bw) + j);
            const float4 e = __ldg(reinterpret_cast<const float4*>(bb) + j);
            reinterpret_cast<float4*>(out)[j] = make_float4(
                x*((s.x-scale_mean)*scale_inv*a.x+b.x)+((v.x-bias_mean)*bias_inv*c.x+e.x),
                x*((s.y-scale_mean)*scale_inv*a.y+b.y)+((v.y-bias_mean)*bias_inv*c.y+e.y),
                x*((s.z-scale_mean)*scale_inv*a.z+b.z)+((v.z-bias_mean)*bias_inv*c.z+e.z),
                x*((s.w-scale_mean)*scale_inv*a.w+b.w)+((v.w-bias_mean)*bias_inv*c.w+e.w));
        }
        return;
    }
    for (int j = tid; j < p.d; j += 32) {
        const float w = (scale[j]-scale_mean)*scale_inv * sw[j] + sb[j];
        const float b = (bias[j]-bias_mean)*bias_inv * bw[j] + bb[j];
        out[j] = x*w+b;
    }
}

extern "C" __global__ void tabicl_gather(
    const float* src,
    const float* weight,
    const float* bias,
    const void* labels,
    const float* yw,
    const float* yb,
    float* out,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int idx = group + p.base, row = idx/p.cls, cls = idx%p.cls;
    src += (row*p.seq + cls)*p.d;
    out += idx*p.d;
    float mean;
    const float inv = norm_stats(src, p.d, tid, mean);
    int label = -1;
    if (row < p.train)
        label = p.mode ? int(((DEV const float*)labels)[row]) : ((DEV const int*)labels)[row];
    if (p.d % 4 == 0) {
        for (int j = tid; j < p.d / 4; j += 32) {
            const int channel = cls*p.d+4*j;
            const float4 v = reinterpret_cast<const float4*>(src)[j];
            const float4 w = __ldg(reinterpret_cast<const float4*>(weight) + j);
            const float4 b = __ldg(reinterpret_cast<const float4*>(bias) + j);
            float4 val = make_float4((v.x-mean)*inv*w.x+b.x, (v.y-mean)*inv*w.y+b.y,
                                     (v.z-mean)*inv*w.z+b.z, (v.w-mean)*inv*w.w+b.w);
            if (label >= 0) {
                const int start = channel*p.cols+label;
                const float4 y = __ldg(reinterpret_cast<const float4*>(yb) + channel/4);
                val.x += __ldg(yw+start)+y.x;
                val.y += __ldg(yw+start+p.cols)+y.y;
                val.z += __ldg(yw+start+2*p.cols)+y.z;
                val.w += __ldg(yw+start+3*p.cols)+y.w;
            }
            reinterpret_cast<float4*>(out)[j] = val;
        }
        return;
    }
    for (int j = tid; j < p.d; j += 32) {
        const int channel = cls*p.d+j;
        float val = (src[j]-mean)*inv * weight[j]+bias[j];
        if (label >= 0) val += yw[channel*p.cols + label]+yb[channel];
        out[j] = val;
    }
}

extern "C" __global__ void tabicl_epi(
    const float* src,
    const float* bias,
    void* dst,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    const void*,
    Params p) {
    const int group = int(blockIdx.x), tid = int(threadIdx.x);
    const int i = group*128 + tid + p.base;
    if (i >= p.rows) return;
    float x = src[i] + bias[i%p.d];
    if (p.mode == 2) ((DEV float*)dst)[i] += x;
    else if (p.mode == 3) ((DEV float*)dst)[i] = x;
    else ((DEV Projection*)dst)[i] = Projection(p.mode == 1 ? gelu(x) : x);
}
