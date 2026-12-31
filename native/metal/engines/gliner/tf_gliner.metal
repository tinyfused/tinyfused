// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifdef TF_GLINER_FP32
using Value = float;
using Value4 = float4;
using Tile8 = simdgroup_float8x8;
#else
using Value = half;
using Value4 = half4;
using Tile8 = simdgroup_half8x8;
#endif

struct Params {
    int rows, d, seq, heads, span, buckets, max_pos;
    int words, classes, width, mode, base;
    float eps;
};

#define GRID constant Params& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]], \
             uint tid [[thread_index_in_threadgroup]]
#define ITEM (int(group) * 128 + int(tid) + p.base)

inline float reduce_sum(float x, uint tid, threadgroup float* scratch) {
    float sum = simd_sum(x);
    if (!(tid % 32)) scratch[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float reduce_max(float x, uint tid, threadgroup float* scratch) {
    float maximum = simd_max(x);
    if (!(tid % 32)) scratch[tid / 32] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float result = max(max(scratch[0], scratch[1]), max(scratch[2], scratch[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

kernel void gliner_embed(device const int* tokens [[buffer(0)]], device const Value* embed [[buffer(1)]],
                         device const Value* pos [[buffer(2)]], device const Value* type [[buffer(3)]],
                         device float* out [[buffer(4)]], GRID) {
    int index = ITEM, row = index / p.d, c = index % p.d;
    if (row >= p.rows) return;
    device const int* t = tokens + row * 4;
    float value = float(embed[size_t(t[0]) * p.d + c]);
    if (p.mode & 1) value += float(pos[t[1] * p.d + c]);
    if (p.mode & 2) value += float(type[t[3] * p.d + c]);
    out[index] = value;
}

kernel void gliner_norm(device float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                        device const float* bias [[buffer(2)]], device Value* out [[buffer(3)]],
                        device const int* tokens [[buffer(4)]], GRID) {
    int row = int(group) + p.base;
    x += row * p.d;
    out += row * p.d;
    const bool active = !(p.mode & 4) || tokens[row * 4 + 2];
    if (p.d % 4 == 0) {
        auto src = reinterpret_cast<device float4*>(x);
        auto dst = reinterpret_cast<device Value4*>(out);
        auto w = reinterpret_cast<device const float4*>(scale);
        auto b = reinterpret_cast<device const float4*>(bias);
        float sum = 0;
        for (int c = int(tid); c < p.d / 4; c += 32) {
            const float4 v = src[c];
            sum += (v.x + v.y) + (v.z + v.w);
        }
        const float mean = simd_sum(sum) / p.d;
        float variance = 0;
        for (int c = int(tid); c < p.d / 4; c += 32) {
            const float4 v = src[c] - mean;
            variance += dot(v, v);
        }
        const float inv = rsqrt(simd_sum(variance) / p.d + p.eps);
        for (int c = int(tid); c < p.d / 4; c += 32) {
            const Value4 normalized = active ? Value4((src[c] - mean) * inv * w[c] + b[c]) : Value4(0);
            dst[c] = normalized;
            if (p.mode & 8) src[c] = float4(normalized);
        }
        return;
    }
    float sum = 0;
    for (int c = int(tid); c < p.d; c += 32) sum += x[c];
    float mean = simd_sum(sum) / p.d;
    float var = 0;
    for (int c = int(tid); c < p.d; c += 32) {
        float centered = x[c] - mean;
        var += centered * centered;
    }
    float inv = rsqrt(simd_sum(var) / p.d + p.eps);
    for (int c = int(tid); c < p.d; c += 32) {
        int i = c;
        Value normalized = active ? Value((x[i] - mean) * inv * scale[c] + bias[c]) : Value(0);
        out[i] = normalized;
        if (p.mode & 8) x[i] = float(normalized);
    }
}

kernel void gliner_widen(device const Value* x [[buffer(0)]], device float* out [[buffer(1)]], GRID) {
    int i = ITEM;
    if (i < p.rows * p.d) out[i] = float(x[i]);
}

inline int relative_index(int delta, Params p) {
    int mid = p.buckets / 2;
    int distance = abs(delta);
    if (mid && distance > mid) {
        // Fast math can make the quotient of two equal logarithms exceed one.
        float ratio = distance == p.max_pos - 1 ? 1.0f :
                      log(float(distance) / mid) / log(float(p.max_pos - 1) / mid);
        int bucket = mid + int(ceil(ratio * (mid - 1)));
        delta = delta < 0 ? -bucket : bucket;
    }
    return clamp(delta + p.span, 0, 2 * p.span - 1);
}

kernel void gliner_attention(device const Value* qkv [[buffer(0)]], device const Value* relative [[buffer(1)]],
                             device const int* tokens [[buffer(2)]], device Value* out [[buffer(3)]], GRID) {
    int index = int(group) + p.base, row = index / p.heads;
    int head = index % p.heads, size = p.d / p.heads;
    int query = row % p.seq, base = row - query, stride = 3 * p.d;
    int lane = int(tid) % 32, simd = int(tid) / 32;
    int component = head * size;
    threadgroup float scratch[4];
    threadgroup float logits[2048];
    float maximum = -INFINITY;
    float scale = rsqrt(float(size * (p.span ? 3 : 1)));
    bool visible = !p.span || tokens[row * 4 + 2];
    for (int key = simd; key < p.seq; key += 4) {
        bool active = visible && tokens[(base + key) * 4 + 2];
        float score = -INFINITY;
        if (active) {
            device const Value* q = qkv + row * stride + component;
            device const Value* k = qkv + (base + key) * stride + component + p.d;
            int rel = p.span ? relative_index(query - key, p) : 0;
            float dot = 0;
#ifndef TF_GLINER_FP32
            if (size % 4 == 0 && p.span) {
                device const Value* rq = relative + rel * stride + component;
                device const Value* rk = rq + p.d;
                for (int c = lane; c < size / 4; c += 32) {
                    const float4 qc = float4(reinterpret_cast<device const Value4*>(q)[c]);
                    const float4 kc = float4(reinterpret_cast<device const Value4*>(k)[c]);
                    const float4 pk = float4(reinterpret_cast<device const Value4*>(rk)[c]);
                    const float4 pq = float4(reinterpret_cast<device const Value4*>(rq)[c]);
                    dot += metal::dot(qc, kc) + metal::dot(qc, pk) + metal::dot(kc, pq);
                }
            } else
#endif
            {
                for (int c = lane; c < size; c += 32) {
                    float qc = float(q[c]), kc = float(k[c]);
                    dot += qc * kc;
                    if (p.span) {
                        int r = rel * stride + component + c;
                        dot += qc * float(relative[r + p.d]) + kc * float(relative[r]);
                    }
                }
            }
            score = simd_sum(dot) * scale;
        }
        if (!lane) {
            logits[key] = score;
            maximum = max(maximum, score);
        }
    }
    maximum = reduce_max(maximum, tid, scratch);
    float sum = 0;
    for (int key = int(tid); key < p.seq; key += 128) {
        float prob = visible ? exp(logits[key] - maximum) : 0;
        logits[key] = prob;
        sum += prob;
    }
    float inv_sum = 1.0f / max(reduce_sum(sum, tid, scratch), 1.0f);
    for (int c = int(tid); c < size; c += 128) {
        float value = 0;
        for (int key = 0; key < p.seq; ++key)
            value += logits[key] * float(qkv[(base + key) * stride + component + c + 2 * p.d]);
        out[row * p.d + component + c] = Value(value * inv_sum);
    }
}

#ifdef TF_GLINER_FP32
// Attention for eight queries of one head. Eight SIMD groups share the keys, then the
// rows of the softmax, then the columns of the values. Rows past the sequence only
// reach scores that nothing reads.
kernel void gliner_heads(device const float* qkv [[buffer(0)]], device const float* relative [[buffer(1)]],
                         device const int* tokens [[buffer(2)]], device float* out [[buffer(3)]],
                         threadgroup float* scores [[threadgroup(0)]], GRID) {
    threadgroup float tile[8 * 256];
    const int index = int(group) + p.base, size = p.d / p.heads, tiles = (p.seq + 7) / 8;
    const int head = index % p.heads, first = index / p.heads % tiles * 8;
    const int base = index / p.heads / tiles * p.seq, stride = 3 * p.d, pitch = tiles * 8;
    const int lane = int(tid) % 32, part = int(tid) / 32;
    tokens += base * 4;
    out += (base + first) * p.d + head * size;
    qkv += base * stride + head * size;
    relative += head * size;
    device const float* query = qkv + first * stride;
    device const float* key = qkv + p.d;
    threadgroup float* near = tile + part * 256;
    for (int start = 0; start < p.seq; start += 64) {
        const int k = start + part * 8;
        const bool used = k < p.seq;
        // These 64 pairs have 15 distances. Unless they share buckets, their position rows
        // are adjacent, and the products with all of them cost less than one per pair.
        const int distance = first - k - 7, mid = p.buckets / 2;
        const bool adjacent = used && p.span && distance + p.span >= 0 && distance + 15 < p.span &&
                              (!mid || (distance >= -mid && distance + 14 <= mid));
        device const float* rows = relative + (distance + p.span) * stride;
        simdgroup_float8x8 a, b, r, sum(0), q0(0), q1(0), k0(0), k1(0);
        for (int i = 0; used && i < size; i += 8) {
            simdgroup_load(a, query + i, stride);
            simdgroup_load(b, key + k * stride + i, stride, 0, true);
            simdgroup_multiply_accumulate(sum, a, b, sum);
            if (!adjacent) continue;
            simdgroup_load(r, rows + p.d + i, stride, 0, true);
            simdgroup_multiply_accumulate(q0, a, r, q0);
            simdgroup_load(r, rows + p.d + 8 * stride + i, stride, 0, true);
            simdgroup_multiply_accumulate(q1, a, r, q1);
            simdgroup_load(r, rows + i, stride);
            simdgroup_multiply_accumulate(k0, r, b, k0);
            simdgroup_load(r, rows + 8 * stride + i, stride);
            simdgroup_multiply_accumulate(k1, r, b, k1);
        }
        if (used) simdgroup_store(sum, scores + k, pitch);
        if (!p.span) continue;
        if (adjacent) {
            simdgroup_store(q0, near, 16);
            simdgroup_store(q1, near + 8, 16);
            simdgroup_store(k0, near + 128, 8);
            simdgroup_store(k1, near + 192, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; used && i < 64; i += 32) {
            const int q = i / 8, at = k + i % 8;
            if (adjacent) {
                const int step = q + 7 - i % 8;
                scores[q * pitch + at] += near[q * 16 + step] + near[128 + step * 8 + i % 8];
                continue;
            }
            if (first + q >= p.seq || at >= p.seq) continue;
            const auto far = reinterpret_cast<device const float4*>(
                relative + relative_index(first + q - at, p) * stride);
            const auto qc = reinterpret_cast<device const float4*>(query + q * stride);
            const auto kc = reinterpret_cast<device const float4*>(key + at * stride);
            float dots = 0;
            for (int c = 0; c < size / 4; ++c) dots += dot(qc[c], far[c + p.d / 4]) + dot(kc[c], far[c]);
            scores[q * pitch + at] += dots;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // The next round stores into near.
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* row = scores + part * pitch;
    const bool visible = first + part < p.seq && (!p.span || tokens[(first + part) * 4 + 2]);
    const float scale = rsqrt(float(size * (p.span ? 3 : 1)));
    float maximum = -INFINITY, sum = 0;
    for (int k = lane; k < p.seq; k += 32) {
        row[k] = visible && tokens[k * 4 + 2] ? row[k] * scale : -INFINITY;
        maximum = max(maximum, row[k]);
    }
    maximum = simd_max(maximum);
    for (int k = lane; k < p.seq; k += 32) {
        row[k] = visible ? exp(row[k] - maximum) : 0;
        sum += row[k];
    }
    const float inv_sum = 1.0f / max(simd_sum(sum), 1.0f);
    for (int k = lane; k < p.seq; k += 32) row[k] *= inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int whole = p.seq & ~7;
    for (int start = 0; start < size; start += 64) {
        const int c = start + part * 8;
        const bool used = c < size;
        device const float* value = qkv + 2 * p.d + c;
        simdgroup_float8x8 a, b, sums(0);
        for (int k = 0; used && k < whole; k += 8) {
            simdgroup_load(a, scores + k, pitch);
            simdgroup_load(b, value + k * stride, stride);
            simdgroup_multiply_accumulate(sums, a, b, sums);
        }
        simdgroup_store(sums, tile + part * 8, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = lane; used && i < 64; i += 32) {
            const int q = i / 8;
            if (first + q >= p.seq) continue;
            float y = tile[q * 64 + part * 8 + i % 8];
            for (int k = whole; k < p.seq; ++k) y = fma(scores[q * pitch + k], value[k * stride + i % 8], y);
            out[q * p.d + c + i % 8] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

#ifndef TF_GLINER_FP32
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

kernel void gliner_flash_m4(device const half* qkv [[buffer(0)]],
                            device const int* tokens [[buffer(1)]],
                            device half* out [[buffer(2)]],
                            device const half* relative [[buffer(3)]],
                            threadgroup half* shared [[threadgroup(0)]], GRID) {
    using namespace mpp::tensor_ops;
    using Tile = tensor<threadgroup half, dextents<int, 2>, tensor_inline>;
    constexpr int tile = 32;
    constexpr auto barrier = mem_flags::mem_threadgroup;
    constexpr auto qk_desc = matmul2d_descriptor(tile, tile, int(dynamic_extent), false, true);
    constexpr auto pv_desc = matmul2d_descriptor(tile, tile, tile);
    matmul2d<qk_desc, execution_simdgroups<4>> qk;
    matmul2d<pv_desc, execution_simdgroups<4>> pv;

    const int block = int(group) + p.base, tiles = (p.seq + tile - 1) / tile;
    const int batch = block / (p.heads * tiles), head = block / tiles % p.heads;
    const int query = block % tiles * tile;
    const int width = p.d / p.heads, pitch = (width + tile - 1) / tile * tile;
    const int q_limit = min(tile, p.seq - query);
    const int stride = 3 * p.d, batch_row = batch * p.seq;
    const device half* q = qkv + (batch_row + query) * stride + head * width;
    const device half* kv = qkv + batch_row * stride + head * width + p.d;
    threadgroup half* query_tile = shared;
    threadgroup half* key_tile = query_tile + tile * pitch;
    threadgroup half* value_tile = key_tile + tile * pitch;
    threadgroup half* probs = value_tile + tile * pitch;
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(probs + tile * tile);
    threadgroup float carry[tile], denom[tile];
    threadgroup bool visible[tile];
    threadgroup int positions[tile];

    auto qt = Tile(query_tile, dextents<int, 2>(pitch, tile));
    auto kt = Tile(key_tile, dextents<int, 2>(pitch, tile));
    auto pt = Tile(probs, dextents<int, 2>(tile, tile));
    auto vt = Tile(value_tile, dextents<int, 2>(tile, tile), array<int, 2>{1, pitch});
    auto logits = qk.get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    auto product = pv.get_destination_cooperative_tensor<decltype(pt), decltype(vt), float>();
    float numerator[4][32] = {};
    for (int i = int(tid); i < tile * pitch; i += 128) {
        const int row = i / pitch, c = i % pitch;
        const device half* src = q + row * stride;
        query_tile[i] = row < q_limit && c < width
            ? src[c] : half(0);
    }

    const float scale = rsqrt(float(width * (p.span ? 3 : 1)));
    const int row = int(tid) / 4, lane = int(tid) % 4;
    const bool query_visible = row < q_limit && (!p.span || tokens[(batch_row + query + row) * 4 + 2]);
    float peak = -INFINITY, total = 0;
    for (int start = 0; start < p.seq; start += tile) {
        const int length = min(tile, p.seq - start);
        if (tid < tile) visible[tid] = int(tid) < length &&
            tokens[(batch_row + start + int(tid)) * 4 + 2];
        threadgroup_barrier(barrier);
        for (int i = int(tid); i < tile * pitch; i += 128) {
            const int key = i / pitch, c = i % pitch;
            const device half* src = kv + (start + key) * stride;
            const bool valid = visible[key] && c < width;
            key_tile[i] = valid ? src[c] : half(0);
        }
        threadgroup_barrier(barrier);
        // This product sets the scores. The position terms below add to them.
        qk.run(qt, kt, logits);
        #pragma unroll
        for (int i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            const auto coord = logits.get_multidimensional_index(i);
            scores[coord[1] * tile + coord[0]] = logits[i];
        }
        threadgroup_barrier(barrier);
        if (p.span) {
            auto rt = Tile(value_tile, dextents<int, 2>(pitch, tile));
            for (int chunk = 0; chunk < 2; ++chunk) {
                if (tid < tile)
                    positions[tid] = relative_index(query - start + int(tid) + chunk * tile - (tile - 1), p);
                threadgroup_barrier(barrier);
                for (int direction = 0; direction < 2; ++direction) {
                    for (int i = int(tid); i < tile * pitch; i += 128) {
                        const int pos = positions[i / pitch], c = i % pitch;
                        const device half* src = relative + pos * stride + head * width;
                        value_tile[i] = c < width ? src[(direction ? 0 : p.d) + c] : half(0);
                    }
                    threadgroup_barrier(barrier);
                    qk.run(direction ? kt : qt, rt, logits);
                    #pragma unroll
                    for (int i = 0; i < logits.get_capacity(); ++i) {
                        if (!logits.is_valid_element(i)) continue;
                        const auto coord = logits.get_multidimensional_index(i);
                        const int delta = coord[0] + chunk * tile - (tile - 1);
                        const int q_row = direction ? coord[1] + delta : coord[1];
                        const int k_row = direction ? coord[1] : coord[1] - delta;
                        if (q_row >= 0 && q_row < tile && k_row >= 0 && k_row < tile)
                            scores[q_row * tile + k_row] += logits[i];
                    }
                    threadgroup_barrier(barrier);
                }
            }
        }

        float next = peak;
        float weights[tile / 4];
        for (int j = lane; j < tile; j += 4) {
            float score = -INFINITY;
            if (query_visible && visible[j]) score = scores[row * tile + j] * scale;
            weights[j / 4] = score;
            next = max(next, score);
        }
        next = max(next, simd_shuffle_xor(next, 1));
        next = max(next, simd_shuffle_xor(next, 2));
        const float correction = isfinite(peak) ? fast::exp(peak - next) : 0.f;
        float sum = 0;
        for (int j = lane; j < tile; j += 4) {
            const float weight = isfinite(weights[j / 4]) ? fast::exp(weights[j / 4] - next) : 0.f;
            probs[row * tile + j] = half(weight);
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
        for (int i = int(tid); i < tile * pitch; i += 128) {
            const int key = i / pitch, c = i % pitch;
            const device half* src = kv + (start + key) * stride;
            value_tile[i] = visible[key] && c < width ? src[p.d + c] : half(0);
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
                    half(numerator[c / tile][i] / max(denom[coord[1]], 1.f));
        }
    }
}
#endif

kernel void gliner_flash(device const half* qkv [[buffer(0)]], device const int* tokens [[buffer(1)]],
                         device half* out [[buffer(2)]], threadgroup half* shared [[threadgroup(0)]], GRID) {
    // One SIMD group owns eight queries and streams K/V tiles. Scores and
    // output numerators accumulate in FP32, with one online softmax per row.
    constexpr int qt = 8, kt = 16;
    constexpr auto barrier = mem_flags::mem_threadgroup;
    const int lane = int(tid), block = int(group)+p.base, q_tiles = (p.seq+qt-1)/qt;
    const int batch = block/(p.heads*q_tiles), head = block/q_tiles%p.heads;
    const int query = block%q_tiles*qt;
    const int hs = p.d/p.heads, hp = (hs+7)/8*8;
    const int stride = 3*p.d, batch_row = batch*p.seq;
    device const half* input = qkv + size_t(batch_row)*stride + head*hs;
    threadgroup bool visible[kt];
    threadgroup half* sq = shared;
    threadgroup half* sk = sq+qt*hp;
    threadgroup half* sv = sk+kt*hp;
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(sv+kt*hp);
    threadgroup half* probs = reinterpret_cast<threadgroup half*>(scores+qt*kt);
    threadgroup half* error = probs+qt*kt;
    threadgroup float* numerator = reinterpret_cast<threadgroup float*>(error+qt*kt);
    threadgroup float* product = numerator+qt*hp;

    for (int j = lane; j < qt*hp/4; j += 32) {
        const int row = j/(hp/4), c = j%(hp/4)*4;
        const half4 vector = query+row < p.seq && c < hs
            ? *reinterpret_cast<device const half4*>(input+(query+row)*stride+c)
            : half4(0);
        reinterpret_cast<threadgroup half4*>(sq)[j] = vector;
    }
    for (int j = lane; j < qt*hp; j += 32) numerator[j] = 0;

    const float scale = rsqrt(float(hs));
    const int r = lane/4, l = lane%4;
    float row_max = -INFINITY, row_sum = 0;
    for (int start = 0; start < p.seq; start += kt) {
        const bool active = lane < kt && start+lane < p.seq && tokens[(batch_row+start+lane)*4+2];
        if (!simd_any(active)) continue;
        if (lane < kt) visible[lane] = active;
        threadgroup_barrier(barrier);
        for (int j = lane; j < kt*hp/4; j += 32) {
            const int row = j/(hp/4), c = j%(hp/4)*4;
            half4 key = half4(0), value = half4(0);
            if (visible[row] && c < hs) {
                device const half* src = input+(start+row)*stride+c+p.d;
                key = *reinterpret_cast<device const half4*>(src);
                value = *reinterpret_cast<device const half4*>(src+p.d);
            }
            reinterpret_cast<threadgroup half4*>(sk)[j] = key;
            reinterpret_cast<threadgroup half4*>(sv)[j] = value;
        }
        threadgroup_barrier(barrier);
        simdgroup_float8x8 scores0 = make_filled_simdgroup_matrix<float,8,8>(0.f);
        simdgroup_float8x8 scores1 = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (int c = 0; c < hp; c += 8) {
            simdgroup_half8x8 qa, kb0, kb1;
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
        for (int j = l; j < kt; j += 4)
            if (visible[j]) next = max(next,scores[r*kt+j]*scale);
        next = max(next,simd_shuffle_xor(next,1));
        next = max(next,simd_shuffle_xor(next,2));
        const float correction = fast::exp(row_max-next);
        float sum = 0;
        for (int j = l; j < kt; j += 4) {
            const float weight = visible[j] ? exp(scores[r*kt+j]*scale-next) : 0.f;
            const int index = r*kt+j;
            probs[index] = half(weight);
            error[index] = half(weight-float(probs[index]));
            sum += weight;
        }
        sum += simd_shuffle_xor(sum,1);
        sum += simd_shuffle_xor(sum,2);
        row_sum = row_sum*correction+sum;
        row_max = next;
        threadgroup_barrier(barrier);
        simdgroup_half8x8 pa0, pa1, err0, err1;
        simdgroup_load(pa0,probs,kt);
        simdgroup_load(pa1,probs+8,kt);
        simdgroup_load(err0,error,kt);
        simdgroup_load(err1,error+8,kt);
        for (int c = 0; c < hp; c += 8) {
            simdgroup_half8x8 vb0, vb1;
            simdgroup_load(vb0,sv+c,hp);
            simdgroup_load(vb1,sv+8*hp+c,hp);
            auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
            simdgroup_multiply_accumulate(acc,pa0,vb0,acc);
            simdgroup_multiply_accumulate(acc,pa1,vb1,acc);
            simdgroup_multiply_accumulate(acc,err0,vb0,acc);
            simdgroup_multiply_accumulate(acc,err1,vb1,acc);
            simdgroup_store(acc,product,8);
            threadgroup_barrier(barrier);
            for (int j = 0; j < 2; ++j) {
                const int idx = r*hp+c+2*l+j;
                numerator[idx] = numerator[idx]*correction+product[lane*2+j];
            }
            threadgroup_barrier(barrier);
        }
    }

    if (query+r < p.seq) {
        const int target = ((batch*p.seq+query+r)*p.d)+head*hs;
        for (int c = l; c < hs; c += 4) out[target+c] = half(numerator[r*hp+c]/row_sum);
    }
}

#endif

kernel void gliner_gather(device const Value* x [[buffer(0)]], device const int* indices [[buffer(1)]],
                          device Value* out [[buffer(2)]], GRID) {
    int i = ITEM, row = i / p.d;
    if (row >= p.rows) return;
    int token = indices[row];
    out[i] = token < 0 ? Value(0) : x[(row / p.words * p.seq + token) * p.d + i % p.d];
}

kernel void gliner_mean(device const Value* x [[buffer(0)]], device const int* tokens [[buffer(1)]],
                        device Value* out [[buffer(2)]], GRID) {
    int i = ITEM, label = i / p.d, c = i % p.d;
    if (label >= p.classes) return;
    float sum = 0;
    int count = 0;
    for (int j = 0; j < p.seq; ++j) {
        int row = label * p.seq + j;
        if (tokens[row * 4 + 2]) {
            sum += float(x[row * p.d + c]);
            ++count;
        }
    }
    out[i] = Value(sum / count);
}

// One word of the LSTM, for 32 units of one direction. Four lanes share a unit and each takes
// a quarter of the state. Every word is a dispatch of its own: with all words in one
// threadgroup a single core would have to read the weights of all units again for each word.
// `state` holds two copies of the hidden state and the cells, for each direction.
kernel void gliner_lstm(device const float* input [[buffer(0)]], device const Value* recurrent [[buffer(1)]],
                        device const Value* words [[buffer(2)]], device const int* indices [[buffer(3)]],
                        device Value* out [[buffer(4)]], device float* state [[buffer(5)]], GRID) {
    const int units = p.d / 2, parts = (units + 31) / 32, index = int(group) + p.base;
    const int side = index / parts, direction = side % 2, part = int(tid) % 4;
    const int unit = index % parts * 32 + int(tid) / 4;
    if (unit >= units) return;
    const int row = side / 2 * p.words + (direction ? p.words - 1 - p.seq : p.seq);
    const int gate = direction * 4 * units + unit;
    state += side * 3 * units;
    device const float* from = state + p.seq % 2 * units;
    float cell = p.seq ? state[2 * units + unit] : 0.f, next = 0.f;
    if (indices[row] >= 0) {
        float4 g = 0;
        for (int j = part; p.seq && j < units; j += 4) {
            device const Value* w = recurrent + j * 4 * p.d + gate;
            g = fma(float4(w[0], w[units], w[2 * units], w[3 * units]), from[j], g);
        }
        g += simd_shuffle_xor(g, 1);
        g += simd_shuffle_xor(g, 2);
        input += row * 4 * p.d + gate;
        g += float4(input[0], input[units], input[2 * units], input[3 * units]);
        const float3 open = 1.0f / (1.0f + exp(-g.xyw));
        cell = open.y * cell + open.x * tanh(g.z);
        next = open.z * tanh(cell);
    }
    if (part) return;
    state[(p.seq + 1) % 2 * units + unit] = next;
    state[2 * units + unit] = cell;
    const int dst = row * p.d + direction * units + unit;
    out[dst] = Value((p.mode ? float(words[dst]) : 0.0f) + next);
}

kernel void gliner_span_sum(device const float* start [[buffer(0)]], device const float* end [[buffer(1)]],
                        device const float* bias [[buffer(2)]], device Value* out [[buffer(3)]], GRID) {
    const int i = ITEM, span = i / p.d, component = i % p.d;
    if (span >= p.rows) return;
    const int first = span / p.width, last = first + span % p.width;
    out[i] = last < p.words ? Value(max(0.f, start[first * p.d + component] +
                                              end[last * p.d + component] + bias[component])) : Value(0);
}

kernel void gliner_mask(device const int* words [[buffer(0)]], device const int* labels [[buffer(1)]],
                        device float* out [[buffer(2)]], GRID) {
    int i = ITEM, span = i / p.classes;
    if (span >= p.rows) return;
    int last = span / p.width + span % p.width;
    if (last >= p.words || words[last] < 0 || (!p.mode && labels[i % p.classes] < 0))
        out[i] = -INFINITY;
}

inline float activate(float value, int mode) {
    if (mode == 6) return max(value, 0.0f);
    if (mode == 8) return 0.5f * value * (1.0f + tanh(0.7978845608f * (value + 0.044715f * value * value * value)));
    if (mode != 7) return value;
    float x = abs(value * 0.7071067812f);
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float polynomial = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                        - 0.284496736f) * t + 0.254829592f) * t;
    return 0.5f * value * (1.0f + copysign(1.0f - polynomial * exp(-x * x), value));
}

#ifndef TF_GLINER_FP32
kernel void gliner_quantize(device const half* src [[buffer(0)]], device char* dst [[buffer(1)]],
                           device float* scales [[buffer(2)]], GRID) {
    const int row = int(group) + p.base;
    src += size_t(row) * p.d;
    dst += size_t(row) * p.d;
    float largest = 0.f;
    for (int c = int(tid); c < p.d; c += 32) largest = max(largest, abs(float(src[c])));
    const float max_value = simd_max(largest);
    const float scale = max_value > 0.f ? max_value / 127.f : 1.f;
    if (tid == 0) scales[row] = scale;
    const float inv = 1.f / scale;
    for (int c = int(tid); c < p.d; c += 32) dst[c] = char(rint(float(src[c]) * inv));
}

#if __METAL_VERSION__ >= 400
kernel void gliner_gemm_i8(device int8_t* x [[buffer(0)]], device int8_t* w [[buffer(1)]],
                           device const float* xscale [[buffer(2)]], device const float* wscale [[buffer(3)]],
                           device const float* bias [[buffer(4)]], device void* dst [[buffer(5)]],
                           constant Params& p [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    using Tile = tensor<device int8_t, dextents<int, 2>, tensor_inline>;
    constexpr int tile = 32;
    constexpr auto desc = matmul2d_descriptor(tile, tile, int(dynamic_extent), false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    const int row = int(group.y) * tile, col = int(group.x) * tile, k = p.seq;
    auto a = Tile(x, dextents<int, 2>(k, p.rows)).slice(0, row);
    auto b = Tile(w, dextents<int, 2>(k, p.d)).slice(0, col);
    auto acc = op.get_destination_cooperative_tensor<decltype(a), decltype(b), int>();
    op.run(a, b, acc);
    #pragma unroll
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto coord = acc.get_multidimensional_index(i);
        const int r = row + coord[1], c = col + coord[0];
        if (r >= p.rows || c >= p.d) continue;
        const float value = float(acc[i]) * (xscale[r] * wscale[c]) + bias[c];
        if (p.mode == 4) ((device float*)dst)[r * p.d + c] += value;
        else ((device half*)dst)[r * p.d + c] = half(activate(value, p.mode));
    }
}
#endif

#endif

inline void store_value(device void* out, int i, float value, int mode) {
    if (mode == 4) ((device float*)out)[i] += value;
    else if (mode == 5) ((device float*)out)[i] = value;
    else ((device Value*)out)[i] = Value(activate(value, mode));
}

// One SIMD group computes up to 32 rows of 16 outputs, in blocks of 8 rows. Separate
// variables keep the matrices in registers.
template <int blocks>
void product(device const Value* a, device const Value* b, int inner, threadgroup float* sums) {
    simdgroup_float8x8 y00(0), y10(0), y20(0), y30(0), y01(0), y11(0), y21(0), y31(0);
    for (int k = 0; k + 8 <= inner; k += 8) {
        Tile8 x, w0, w1;
        simdgroup_load(w0, b + k, inner, 0, true);
        simdgroup_load(w1, b + 8 * inner + k, inner, 0, true);
        simdgroup_load(x, a + k, inner);
        simdgroup_multiply_accumulate(y00, x, w0, y00);
        simdgroup_multiply_accumulate(y01, x, w1, y01);
        if (blocks > 1) {
            simdgroup_load(x, a + 8 * inner + k, inner);
            simdgroup_multiply_accumulate(y10, x, w0, y10);
            simdgroup_multiply_accumulate(y11, x, w1, y11);
        }
        if (blocks > 2) {
            simdgroup_load(x, a + 16 * inner + k, inner);
            simdgroup_multiply_accumulate(y20, x, w0, y20);
            simdgroup_multiply_accumulate(y21, x, w1, y21);
        }
        if (blocks > 3) {
            simdgroup_load(x, a + 24 * inner + k, inner);
            simdgroup_multiply_accumulate(y30, x, w0, y30);
            simdgroup_multiply_accumulate(y31, x, w1, y31);
        }
    }
    simdgroup_store(y00, sums, 16);
    simdgroup_store(y01, sums + 8, 16);
    simdgroup_store(y10, sums + 128, 16);
    simdgroup_store(y11, sums + 136, 16);
    simdgroup_store(y20, sums + 256, 16);
    simdgroup_store(y21, sums + 264, 16);
    simdgroup_store(y30, sums + 384, 16);
    simdgroup_store(y31, sums + 392, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// At least 16 outputs. Input rows past the end only reach output rows that are not stored.
kernel void gliner_gemm(device const Value* a [[buffer(0)]], device const Value* b [[buffer(1)]],
                        device const float* bias [[buffer(2)]], device void* out [[buffer(3)]],
                        constant Params& p [[buffer(7)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    const int row = int(group.y) * 32, col = int(group.x) * 16, inner = p.seq;
    const int from = min(col, p.d - 16); // stay within the weights
    threadgroup float sums[32 * 16];
    a += row * inner;
    b += from * inner;
    switch ((min(32, p.rows - row) - 1) / 8) {
        case 0: product<1>(a, b, inner, sums); break;
        case 1: product<2>(a, b, inner, sums); break;
        case 2: product<3>(a, b, inner, sums); break;
        default: product<4>(a, b, inner, sums);
    }
    for (int i = int(lane); i < 32 * 16; i += 32) {
        const int m = row + i / 16, n = from + i % 16;
        if (m >= p.rows || n < col) continue;
        float y = sums[i];
        for (int k = inner & ~7; k < inner; ++k) y += float(a[i / 16 * inner + k]) * float(b[i % 16 * inner + k]);
        store_value(out, m * p.d + n, y + (p.heads ? bias[n] : 0), p.mode);
    }
}

// The same product with one output per thread, for fewer than 16 outputs.
kernel void gliner_dot(device const Value* a [[buffer(0)]], device const Value* b [[buffer(1)]],
                       device const float* bias [[buffer(2)]], device void* out [[buffer(3)]], GRID) {
    const int i = ITEM, n = i % p.d;
    if (i >= p.rows * p.d) return;
    a += i / p.d * p.seq;
    b += n * p.seq;
    float y = 0;
    for (int k = 0; k < p.seq; ++k) y += float(a[k]) * float(b[k]);
    store_value(out, i, y + (p.heads ? bias[n] : 0), p.mode);
}
