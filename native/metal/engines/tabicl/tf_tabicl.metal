// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#ifdef TF_TABICL_FP32
using Projection = float;
using Projection4 = float4;
using ProjectionTile = simdgroup_float8x8;
#else
using Projection = half;
using Projection4 = half4;
using ProjectionTile = simdgroup_half8x8;
#endif

#define DEV device
#define SHARED threadgroup
#define REF(T) thread T&
#define ABS fabs
#define MIN min
#define MAX max
#define POW pow
#define COS cos
#define SIN sin
#define EXP fast::exp
#define RSQRT rsqrt
#define ISFINITE isfinite
#define WARP_SUM simd_sum
#define WARP_MAX simd_max
#define GROUP_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)

inline float metal_erf(float x) {
    const float a = abs(x), t = 1.f/(1.f + 0.3275911f*a);
    const float poly = ((((1.061405429f*t-1.453152027f)*t+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;
    return copysign(1.f-poly*exp(-a*a), x);
}
#define ERF metal_erf

struct Params {
    int rows, d, k, seq, keys, heads, q_stride, kv_stride, base, mode;
    int cols, train, cls, normalize;
    float rope_base;
};

inline float gelu(float x) {
    return 0.5f * x * (1.0f + ERF(x * 0.7071067811865475f));
}

inline float norm_stats(DEV const float* src, int d, int lane, REF(float) mean) {
    float local = 0;
    if (d % 4 == 0) {
        for (int j = lane; j < d / 4; j += 32) {
            const float4 v = reinterpret_cast<device const float4*>(src)[j];
            local += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (int j = lane; j < d; j += 32) local += src[j];
    }
    mean = WARP_SUM(local) / float(d);
    local = 0;
    if (d % 4 == 0) {
        for (int j = lane; j < d / 4; j += 32) {
            const float4 v = reinterpret_cast<device const float4*>(src)[j];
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

inline void write_norm(DEV const float* src, DEV const float* weight, DEV const float* bias,
                       DEV Projection* dst, int d, int lane, bool cast_only) {
    float mean = 0;
    const float inv = cast_only ? 1.f : norm_stats(src, d, lane, mean);
    if (d % 4 == 0) {
        for (int j = lane; j < d / 4; j += 32) {
            float4 v = reinterpret_cast<device const float4*>(src)[j];
            if (!cast_only) {
                v = (v - mean) * inv * reinterpret_cast<device const float4*>(weight)[j]
                    + reinterpret_cast<device const float4*>(bias)[j];
            }
            reinterpret_cast<device Projection4*>(dst)[j] = Projection4(v);
        }
    } else {
        for (int j = lane; j < d; j += 32)
            dst[j] = Projection(cast_only ? src[j] : (src[j]-mean)*inv * weight[j] + bias[j]);
    }
}

inline float rotate(DEV const Projection* vector, DEV const float* angles, int component) {
    float v = float(vector[component]);
    float pair = float(vector[component ^ 1]);
    return v * angles[component & ~1] + ((component & 1) ? pair : -pair) * angles[component | 1];
}

inline Projection4 rotate4(Projection4 vector, device const float4* angles) {
    const float4 v = float4(vector), a = *angles;
    return Projection4(v * a.xxzz + v.yxwz * a.yyww * float4(-1.f, 1.f, -1.f, 1.f));
}

kernel void tabicl_normalize(
    device const float* x [[buffer(0)]],
    device Projection* out [[buffer(1)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    const int group = int(gid), tid = int(local_id);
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

kernel void tabicl_repeat(
    device const float* points [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    const int group = int(gid), tid = int(local_id);
    const int i = group*128 + tid + p.base;
    if (i < p.rows) out[i] = points[i%p.d];
}

kernel void tabicl_norm(
    device const float* src [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device Projection* dst [[buffer(3)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    const int group = int(gid), tid = int(local_id);
    const int row = group + p.base;
    src += ((row/p.keys)*p.seq + row%p.keys)*p.d;
    dst += row*p.d;
    write_norm(src, weight, bias, dst, p.d, tid, p.mode != 0);
}

kernel void tabicl_residual_norm(
    device const float* projection [[buffer(0)]],
    device const float* weight [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* residual [[buffer(4)]],
    device Projection* out [[buffer(5)]],
    constant Params& p [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = (int(group) + p.base) * p.d;
    projection += row;
    residual += row;
    if (p.d % 4 == 0) {
        auto dst = reinterpret_cast<device float4*>(residual);
        const auto src = reinterpret_cast<device const float4*>(projection);
        for (int j = int(tid); j < p.d / 4; j += 32) dst[j] += src[j];
    } else {
        for (int j = int(tid); j < p.d; j += 32) residual[j] += projection[j];
    }
    write_norm(residual, weight, bias, out + row, p.d, int(tid), false);
}

kernel void tabicl_angles(
    device float* angles [[buffer(0)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    const int group = int(gid), tid = int(local_id);
    const int i = group*128 + tid + p.base;
    if (i >= p.rows) return;
    const int position = i / (p.d/2), pair = i % (p.d/2);
    const float phase = float(position) * POW(p.rope_base, -2.f * float(pair) / float(p.d));
    angles[2*i] = COS(phase);
    angles[2*i+1] = SIN(phase);
}

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

kernel void tabicl_flash_m4(device const Projection* q [[buffer(0)]],
                            device const Projection* kv [[buffer(1)]],
                            device const float* angles [[buffer(2)]],
                            device Projection* out [[buffer(3)]],
                            threadgroup Projection* shared [[threadgroup(0)]],
                            constant Params& p [[buffer(9)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    using Tile = tensor<threadgroup Projection, dextents<int, 2>, tensor_inline>;
    constexpr int tile = 32;
    constexpr auto barrier = mem_flags::mem_threadgroup;
    constexpr auto qk_desc = matmul2d_descriptor(tile, tile, int(dynamic_extent), false, true);
    constexpr auto pv_desc = matmul2d_descriptor(tile, tile, tile);
    matmul2d<qk_desc, execution_simdgroups<4>> qk;
    matmul2d<pv_desc, execution_simdgroups<4>> pv;

    const int block = int(gid) + p.base, tiles = (p.seq + tile - 1) / tile;
    const int batch = block / (p.heads * tiles), head = block / tiles % p.heads;
    const int query = block % tiles * tile;
    const int width = p.d / p.heads, pitch = (width + tile - 1) / tile * tile;
    const int q_limit = min(tile, p.seq - query);
    q += (batch * p.seq + query) * p.q_stride + head * width;
    kv += batch * p.keys * p.kv_stride + head * width;
    threadgroup Projection* query_tile = shared;
    threadgroup Projection* key_tile = query_tile + tile * pitch;
    threadgroup Projection* value_tile = key_tile + tile * pitch;
    threadgroup Projection* probs = value_tile + tile * pitch;
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(probs + tile * tile);
    threadgroup float carry[tile], denom[tile];

    auto qt = Tile(query_tile, dextents<int, 2>(pitch, tile));
    auto kt = Tile(key_tile, dextents<int, 2>(pitch, tile));
    auto pt = Tile(probs, dextents<int, 2>(tile, tile));
    auto vt = Tile(value_tile, dextents<int, 2>(tile, tile), array<int, 2>{1, pitch});
    auto logits = qk.get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    auto product = pv.get_destination_cooperative_tensor<decltype(pt), decltype(vt), float>();
    float numerator[4][32] = {};
    for (int i = int(tid); i < tile * pitch; i += 128) {
        const int row = i / pitch, c = i % pitch;
        const device Projection* src = q + row * p.q_stride;
        query_tile[i] = row < q_limit && c < width
            ? (p.mode ? Projection(rotate(src, angles + (query + row) * width, c)) : src[c]) : Projection(0);
    }

    const float scale = rsqrt(float(width));
    const int row = int(tid) / 4, lane = int(tid) % 4;
    float peak = -INFINITY, total = 0;
    for (int start = 0; start < p.keys; start += tile) {
        const int length = min(tile, p.keys - start);
        for (int i = int(tid); i < tile * pitch; i += 128) {
            const int key = i / pitch, c = i % pitch;
            const device Projection* src = kv + (start + key) * p.kv_stride;
            const bool valid = key < length && c < width;
            key_tile[i] = valid
                ? (p.mode ? Projection(rotate(src, angles + (start + key) * width, c)) : src[c]) : Projection(0);
            value_tile[i] = valid ? src[p.d + c] : Projection(0);
        }
        threadgroup_barrier(barrier);
        qk.run(qt, kt, logits);
        #pragma unroll
        for (int i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            const auto coord = logits.get_multidimensional_index(i);
            scores[coord[1] * tile + coord[0]] = logits[i] * scale;
        }
        threadgroup_barrier(barrier);

        float next = peak;
        for (int j = lane; j < length; j += 4) next = max(next, scores[row * tile + j]);
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 2));
        const float correction = fast::exp(peak - next);
        float sum = 0;
        for (int j = lane; j < tile; j += 4) {
            const float weight = j < length ? fast::exp(scores[row * tile + j] - next) : 0.f;
            probs[row * tile + j] = Projection(weight);
            sum += weight;
        }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        total = fma(total, correction, sum);
        peak = next;
        if (lane == 0) {
            carry[row] = correction;
            denom[row] = total;
        }
        threadgroup_barrier(barrier);
        for (int c = 0; c < pitch; c += tile) {
            auto values = Tile(value_tile + c, dextents<int, 2>(tile, tile), array<int, 2>{1, pitch});
            pv.run(pt, values, product);
            #pragma unroll
            for (int i = 0; i < product.get_capacity(); ++i) {
                if (!product.is_valid_element(i)) continue;
                const auto coord = product.get_multidimensional_index(i);
                thread float& acc = numerator[c / tile][i];
                acc = fma(acc, carry[coord[1]], product[i]);
            }
        }
        threadgroup_barrier(barrier);
    }

    out += (batch * p.seq + query) * p.d + head * width;
    for (int c = 0; c < pitch; c += tile) {
        #pragma unroll
        for (int i = 0; i < product.get_capacity(); ++i) {
            if (!product.is_valid_element(i)) continue;
            const auto coord = product.get_multidimensional_index(i);
            if (coord[1] < q_limit && c + coord[0] < width)
                out[coord[1] * p.d + c + coord[0]] =
                    Projection(numerator[c / tile][i] / denom[coord[1]]);
        }
    }
}

template<int width>
inline void tabicl_context_m4(device const Projection* q, device const Projection* kv, device Projection* out,
                              constant Params& p, uint gid, uint tid, threadgroup float* scores,
                              threadgroup float* correction, threadgroup float* denominator,
                              threadgroup Projection* probs) {
    using namespace mpp::tensor_ops;
    constexpr int tile = 32;
    constexpr auto barrier = mem_flags::mem_threadgroup;
    constexpr auto qk_desc = matmul2d_descriptor(tile, tile, width, false, true);
    constexpr auto pv_desc = matmul2d_descriptor(tile, width, int(dynamic_extent));
    matmul2d<qk_desc, execution_simdgroups<4>> qk;
    matmul2d<pv_desc, execution_simdgroups<4>> pv;
    using DeviceTile = tensor<device Projection, dextents<int, 2>, tensor_inline>;
    using LocalTile = tensor<threadgroup Projection, dextents<int, 2>, tensor_inline>;

    const int block = int(gid) + p.base, tiles = (p.seq + tile - 1) / tile;
    const int batch = block / (p.heads * tiles), head = block / tiles % p.heads;
    const int query = block % tiles * tile;
    const int q_limit = min(tile, p.seq - query);
    q += (batch * p.seq + query) * p.q_stride + head * width;
    kv += batch * p.keys * p.kv_stride + head * width;
    out += (batch * p.seq + query) * p.d + head * width;
    auto qt = DeviceTile(const_cast<device Projection*>(q), dextents<int, 2>(width, q_limit),
                         array<int, 2>{1, p.q_stride});
    auto logits = qk.template get_destination_cooperative_tensor<DeviceTile, DeviceTile, float>();
    auto product = pv.template get_destination_cooperative_tensor<LocalTile, DeviceTile, float>();
    auto numerator = pv.template get_destination_cooperative_tensor<LocalTile, DeviceTile, float>();
    #pragma unroll
    for (int i = 0; i < numerator.get_capacity(); ++i)
        if (numerator.is_valid_element(i)) numerator[i] = 0.f;

    const int row = int(tid) / 4, lane = int(tid) % 4;
    const float scale = rsqrt(float(width));
    float peak = -INFINITY, sum = 0.f;
    for (int start = 0; start < p.keys; start += tile) {
        const int length = min(tile, p.keys - start);
        auto kt = DeviceTile(const_cast<device Projection*>(kv) + start * p.kv_stride,
                             dextents<int, 2>(width, length), array<int, 2>{1, p.kv_stride});
        auto vt = DeviceTile(const_cast<device Projection*>(kv) + start * p.kv_stride + p.d,
                             dextents<int, 2>(width, length), array<int, 2>{1, p.kv_stride});
        auto pt = LocalTile(probs, dextents<int, 2>(length, tile), array<int, 2>{1, tile});
        qk.run(qt, kt, logits);
        #pragma unroll
        for (int i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            const auto idx = logits.get_multidimensional_index(i);
            scores[idx[1] * tile + idx[0]] = logits[i] * scale;
        }
        threadgroup_barrier(barrier);

        float next = peak;
        for (int j = lane; j < length; j += 4) next = max(next, scores[row * tile + j]);
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 2));
        const float carry = fast::exp(peak - next);
        float total = 0.f;
        for (int j = lane; j < length; j += 4) {
            const float weight = fast::exp(scores[row * tile + j] - next);
            probs[row * tile + j] = Projection(weight);
            total += weight;
        }
        total += simd_shuffle_xor(total, 1);
        total += simd_shuffle_xor(total, 2);
        sum = fma(sum, carry, total);
        peak = next;
        if (lane == 0) {
            correction[row] = carry;
            denominator[row] = sum;
        }
        threadgroup_barrier(barrier);
        pv.run(pt, vt, product);
        #pragma unroll
        for (int i = 0; i < product.get_capacity(); ++i) {
            if (!product.is_valid_element(i)) continue;
            const auto idx = product.get_multidimensional_index(i);
            numerator[i] = fma(numerator[i], correction[idx[1]], product[i]);
        }
        threadgroup_barrier(barrier);
    }

    #pragma unroll
    for (int i = 0; i < numerator.get_capacity(); ++i) {
        if (!numerator.is_valid_element(i)) continue;
        const auto idx = numerator.get_multidimensional_index(i);
        if (idx[1] < q_limit) out[idx[1] * p.d + idx[0]] = Projection(numerator[i] / denominator[idx[1]]);
    }
}

#define TABICL_CONTEXT_ENTRY(width) \
kernel void tabicl_context_m4_##width(device const Projection* q [[buffer(0)]], \
    device const Projection* kv [[buffer(1)]], device Projection* out [[buffer(3)]], \
    constant Params& p [[buffer(9)]], uint gid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float scores[1024], correction[32], denominator[32]; \
    threadgroup Projection probs[1024]; \
    tabicl_context_m4<width>(q, kv, out, p, gid, tid, scores, correction, denominator, probs); \
}
TABICL_CONTEXT_ENTRY(32)
TABICL_CONTEXT_ENTRY(128)
#undef TABICL_CONTEXT_ENTRY
#endif

kernel void tabicl_flash(
    device const Projection* q [[buffer(0)]],
    device const Projection* kv [[buffer(1)]],
    device const float* angles [[buffer(2)]],
    device Projection* out [[buffer(3)]],
    threadgroup Projection* shared [[threadgroup(0)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    // One SIMD group owns eight queries and streams K/V tiles. Scores and
    // output numerators accumulate in FP32, with one online softmax per row.
    constexpr int qt = 8, kt = 16;
    constexpr auto barrier = mem_flags::mem_threadgroup;
    const int tid = int(local_id), block = int(gid)+p.base, q_tiles = (p.seq+qt-1)/qt;
    const int batch = block/(p.heads*q_tiles), head = block/q_tiles%p.heads;
    const int query = block%q_tiles*qt;
    const int hs = p.d/p.heads, hp = (hs+7)/8*8;
    const int q_base = (batch*p.seq+query)*p.q_stride + head*hs;
    const int kv_base = batch*p.keys*p.kv_stride + head*hs;
    threadgroup Projection* sq = shared;
    threadgroup Projection* sk = sq+qt*hp;
    threadgroup Projection* sv = sk+kt*hp;
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(sv+kt*hp);
    threadgroup Projection* probs = reinterpret_cast<threadgroup Projection*>(scores+qt*kt);
    threadgroup float* numerator = reinterpret_cast<threadgroup float*>(probs+qt*kt);
    threadgroup float* product = numerator+qt*hp;

    if (hs % 4 == 0) {
        for (int j = tid; j < qt*hp/4; j += 32) {
            const int row = j/(hp/4), c = j%(hp/4)*4;
            Projection4 value = Projection4(0);
            if (query+row < p.seq && c < hs) {
                const auto src = reinterpret_cast<device const Projection4*>(q+q_base+row*p.q_stride+c);
                value = *src;
                if (p.mode) value = rotate4(value, reinterpret_cast<device const float4*>(angles+(query+row)*hs+c));
            }
            reinterpret_cast<threadgroup Projection4*>(sq)[j] = value;
        }
        for (int j = tid; j < qt*hp; j += 32) numerator[j] = 0;
    } else {
        for (int j = tid; j < qt*hp; j += 32) {
            const int row = j/hp, c = j%hp;
            float value = 0;
            if (query+row < p.seq && c < hs) {
                device const Projection* src = q+q_base+row*p.q_stride;
                value = p.mode ? rotate(src, angles+(query+row)*hs, c) : float(src[c]);
            }
            sq[j] = Projection(value);
            numerator[j] = 0;
        }
    }

    const float scale = rsqrt(float(hs));
    const int r = tid/4, l = tid%4;
    float row_max = -INFINITY, row_sum = 0;
    for (int start = 0; start < p.keys; start += kt) {
        const int length = min(kt,p.keys-start);
        if (hs % 4 == 0) {
            for (int j = tid; j < kt*hp/4; j += 32) {
                const int row = j/(hp/4), c = j%(hp/4)*4;
                Projection4 key = Projection4(0), value = Projection4(0);
                if (row < length && c < hs) {
                    const device Projection* src = kv+kv_base+(start+row)*p.kv_stride+c;
                    key = *reinterpret_cast<device const Projection4*>(src);
                    value = *reinterpret_cast<device const Projection4*>(src+p.d);
                    if (p.mode) key = rotate4(key, reinterpret_cast<device const float4*>(angles+(start+row)*hs+c));
                }
                reinterpret_cast<threadgroup Projection4*>(sk)[j] = key;
                reinterpret_cast<threadgroup Projection4*>(sv)[j] = value;
            }
        } else {
            for (int j = tid; j < kt*hp; j += 32) {
                const int row = j/hp, c = j%hp;
                float key = 0, value = 0;
                if (row < length && c < hs) {
                    device const Projection* src = kv+kv_base+(start+row)*p.kv_stride;
                    key = p.mode ? rotate(src, angles+(start+row)*hs, c) : float(src[c]);
                    value = float(src[p.d+c]);
                }
                sk[j] = Projection(key);
                sv[j] = Projection(value);
            }
        }
        threadgroup_barrier(barrier);
        simdgroup_float8x8 scores0 = make_filled_simdgroup_matrix<float,8,8>(0.f);
        simdgroup_float8x8 scores1 = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (int c = 0; c < hp; c += 8) {
            ProjectionTile qa, kb0, kb1;
            simdgroup_load(qa,sq+c,hp);
            simdgroup_load(kb0,sk+c,hp,0,true);
            simdgroup_load(kb1,sk+8*hp+c,hp,0,true);
            simdgroup_multiply_accumulate(scores0,qa,kb0,scores0);
            simdgroup_multiply_accumulate(scores1,qa,kb1,scores1);
        }
        simdgroup_store(scores0,scores,kt);
        simdgroup_store(scores1,scores+8,kt);
        threadgroup_barrier(barrier);

        float next = row_max;
        for (int j = l; j < length; j += 4) next = max(next,scores[r*kt+j]*scale);
        next = max(next,simd_shuffle_xor(next,1));
        next = max(next,simd_shuffle_xor(next,2));
        const float correction = fast::exp(row_max-next);
        float sum = 0;
        for (int j = l; j < kt; j += 4) {
            float weight = j < length ? fast::exp(scores[r*kt+j]*scale-next) : 0.f;
            probs[r*kt+j] = Projection(weight);
            sum += weight;
        }
        sum += simd_shuffle_xor(sum,1);
        sum += simd_shuffle_xor(sum,2);
        row_sum = row_sum*correction+sum;
        row_max = next;
        threadgroup_barrier(barrier);
        ProjectionTile pa0, pa1;
        simdgroup_load(pa0,probs,kt);
        simdgroup_load(pa1,probs+8,kt);
        for (int c = 0; c < hp; c += 8) {
            ProjectionTile vb0, vb1;
            simdgroup_load(vb0,sv+c,hp);
            simdgroup_load(vb1,sv+8*hp+c,hp);
            auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
            simdgroup_multiply_accumulate(acc,pa0,vb0,acc);
            simdgroup_multiply_accumulate(acc,pa1,vb1,acc);
            simdgroup_store(acc,product,8);
            threadgroup_barrier(barrier);
            for (int j = 0; j < 2; ++j) {
                const int idx = r*hp+c+2*l+j;
                numerator[idx] = numerator[idx]*correction+product[tid*2+j];
            }
            threadgroup_barrier(barrier);
        }
    }

    if (query+r < p.seq) {
        const int target = ((batch*p.seq+query+r)*p.d)+head*hs;
        for (int c = l; c < hs; c += 4) out[target+c] = Projection(numerator[r*hp+c]/row_sum);
    }
}

kernel void tabicl_assemble(
    device const float* scale [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const Projection* scalar [[buffer(2)]],
    device const float* cls [[buffer(3)]],
    device const float* sw [[buffer(4)]],
    device const float* sb [[buffer(5)]],
    device const float* bw [[buffer(6)]],
    device const float* bb [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    const int group = int(gid), tid = int(local_id);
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
            const float4 w = (reinterpret_cast<device const float4*>(scale)[j]-scale_mean)*scale_inv
                * reinterpret_cast<device const float4*>(sw)[j]+reinterpret_cast<device const float4*>(sb)[j];
            const float4 b = (reinterpret_cast<device const float4*>(bias)[j]-bias_mean)*bias_inv
                * reinterpret_cast<device const float4*>(bw)[j]+reinterpret_cast<device const float4*>(bb)[j];
            reinterpret_cast<device float4*>(out)[j] = x*w+b;
        }
        return;
    }
    for (int j = tid; j < p.d; j += 32) {
        const float w = (scale[j]-scale_mean)*scale_inv * sw[j] + sb[j];
        const float b = (bias[j]-bias_mean)*bias_inv * bw[j] + bb[j];
        out[j] = x*w+b;
    }
}

kernel void tabicl_gather(
    device const float* src [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const void* labels [[buffer(3)]],
    device const float* yw [[buffer(4)]],
    device const float* yb [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant Params& p [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]]) {
    const int group = int(gid), tid = int(local_id);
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
            float4 value = (reinterpret_cast<device const float4*>(src)[j]-mean)*inv
                * reinterpret_cast<device const float4*>(weight)[j]+reinterpret_cast<device const float4*>(bias)[j];
            if (label >= 0) {
                const int start = channel*p.cols+label;
                value += float4(yw[start], yw[start+p.cols], yw[start+2*p.cols], yw[start+3*p.cols])
                    + reinterpret_cast<device const float4*>(yb)[channel/4];
            }
            reinterpret_cast<device float4*>(out)[j] = value;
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

// Metal 3 tiled Projection-input matmul with a float accumulator and the same epilogues
// as the Metal 4 dispatcher. Cooperative loads handle arbitrary tail dimensions.
kernel void tabicl_gemm(
    device const Projection* x [[buffer(0)]],
    device const Projection* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* dst [[buffer(3)]],
    constant Params& p [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr int tile = 32, depth = 16;
    const int tiles_n = (p.d+tile-1)/tile;
    const int block = int(group);
    const int m = block / tiles_n * tile, n = block % tiles_n * tile;
    const int warp = int(tid)/32, lane = int(tid)%32;
    const int mi = warp/2*16, ni = warp%2*16;
    threadgroup Projection ax[tile*depth], bw[tile*depth];
    threadgroup float staging[4*64];
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    for (int k = 0; k < p.k; k += depth) {
        for (int t = int(tid); t < tile*depth; t += 128) {
            const int r = t/depth, c = k+t%depth;
            ax[t] = m+r < p.rows && c < p.k ? x[(m+r)*p.k+c] : Projection(0);
            bw[t] = n+r < p.d && c < p.k ? w[(n+r)*p.k+c] : Projection(0);
        }
        GROUP_BARRIER;
        for (int sub = 0; sub < depth; sub += 8) {
            ProjectionTile a[2], b[2];
            for (int i = 0; i < 2; ++i) {
                simdgroup_load(a[i], ax+(mi+8*i)*depth+sub, depth);
                simdgroup_load(b[i], bw+(ni+8*i)*depth+sub, depth, 0, true);
            }
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        GROUP_BARRIER;
    }
    threadgroup float* scratch = staging+warp*64;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], scratch, 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int t = lane; t < 64; t += 32) {
                const int r = m+mi+8*i+t/8, c = n+ni+8*j+t%8;
                if (r >= p.rows || c >= p.d) continue;
                const int index = r*p.d+c;
                const float value = scratch[t]+bias[c];
                if (p.mode == 2) ((device float*)dst)[index] += value;
                else if (p.mode == 3) ((device float*)dst)[index] = value;
                else ((device Projection*)dst)[index] = Projection(p.mode == 1 ? gelu(value) : value);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#ifdef TF_TABICL_FP32

#if __METAL_VERSION__ >= 400
kernel void tabicl_float_m4(device float* x [[buffer(0)]],
                           device float* w [[buffer(1)]],
                           device const float* bias [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant Params& p [[buffer(9)]],
                           uint block [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    using Tile = tensor<device float, dextents<int, 2>, tensor_inline>;
    constexpr int tm = 64, tn = 64;
    const int across = (p.d + tn-1)/tn;
    const int m = int(block)/across*tm, n = int(block)%across*tn;
    constexpr auto shape = matmul2d_descriptor(tm,tn,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<8>> op;
    auto a = Tile(x,dextents<int,2>(p.k,p.rows)).slice(0,m);
    auto b = Tile(w,dextents<int,2>(p.k,p.d)).slice(0,n);
    auto acc = op.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    op.run(a,b,acc);
    #pragma unroll
    for (int i=0; i<acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int row = m + coord[1], col = n + coord[0];
        if (row >= p.rows || col >= p.d) continue;
        const int index = row*p.d+col;
        const float value = acc[i]+bias[col];
        if (p.mode == 2) out[index] += value;
        else out[index] = p.mode == 1 ? gelu(value) : value;
    }
}
#endif

kernel void tabicl_compact(device const float4* residual [[buffer(0)]],
                           device const float4* attended [[buffer(1)]],
                           device float4* cls [[buffer(2)]],
                           device float4* scores [[buffer(3)]],
                           constant Params& p [[buffer(9)]],
                           uint tid [[thread_position_in_grid]]) {
    const int i = int(tid);
    if (i >= p.rows) return;
    const int stride = p.d / 4;
    const int block = p.cls * stride;
    const int src = (i / block) * (p.seq * stride) + (i % block);
    cls[i] = residual[src];
    scores[i] = attended[src];
}
#endif
