// SPDX-License-Identifier: Apache-2.0
#include "tf_cuda_wmma.cuh"
#include "tf_cuda_common.cuh"

#define RF_ITEM(name, body) \
extern "C" __global__ void rf_##name(void* o, const void* a, const void* b, const void* c, \
                                     const void* d, const void*, Params p) { \
    int i = int(blockIdx.x * blockDim.x + threadIdx.x) + p.base; \
    if (i < p.work) { body; } \
}
RF_ITEMS
#undef RF_ITEM

extern "C" __global__ void rf_norm(half* out, const void* x, const half* w, const half* b,
                                   const half* residual, half* saved, Params p) {
    int row = int(blockIdx.x * 4 + threadIdx.x / 32) + p.base;
    if (row < p.work) norm(row, int(threadIdx.x % 32), p, out, x, w, b, residual, saved);
}

// The same for a width of N * 128. The row stays in registers between the two reductions and the output.
template<int N>
__device__ void norm_wide(half* out, const void* x, const half* w, const half* b,
                          const half* residual, half* saved, Params p) {
    const int row = int(blockIdx.x * 4 + threadIdx.x / 32) + p.base, lane = threadIdx.x % 32;
    if (row >= p.work) return;
    const int at = row * N * 128 + lane * 4;
    float4 a[N];
    float sum = 0.0f, squares = 0.0f;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        a[i] = norm_load4(at + i * 128, p, x, residual);
        sum += a[i].x + a[i].y + a[i].z + a[i].w;
    }
    const float mean = RF_SUM(sum) / float(N * 128);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const float4 c = make_float4(a[i].x - mean, a[i].y - mean, a[i].z - mean, a[i].w - mean);
        squares += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
    }
    const float inv = rsqrt(RF_SUM(squares) / float(N * 128) + p.epsilon);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        const float4 scale = rf_half4(w + lane * 4 + i * 128), bias = rf_half4(b + lane * 4 + i * 128);
        if (p.v[4]) rf_put4(saved + at + i * 128, a[i]);
        rf_put4(out + at + i * 128, make_float4(norm_value(a[i].x, mean, inv, scale.x, bias.x, p.v[1]),
                                                norm_value(a[i].y, mean, inv, scale.y, bias.y, p.v[1]),
                                                norm_value(a[i].z, mean, inv, scale.z, bias.z, p.v[1]),
                                                norm_value(a[i].w, mean, inv, scale.w, bias.w, p.v[1])));
    }
}

#define RF_NORM_WIDE(n) \
extern "C" __global__ void rf_norm_wide_##n(half* out, const void* x, const half* w, const half* b, \
                                            const half* residual, half* saved, Params p) { \
    norm_wide<n>(out, x, w, b, residual, saved, p); \
}
RF_NORM_WIDE(1)
RF_NORM_WIDE(2)
RF_NORM_WIDE(3)
#undef RF_NORM_WIDE

extern "C" __global__ void rf_flash(half* out, const half* q, const half* k, const half* v,
                                    const void*, const void*, Params p) {
    int item = int(blockIdx.x * 4 + threadIdx.x / 32) + p.base;
    if (item < p.work) flash(item, int(threadIdx.x % 32), p, out, q, k, v);
}

// Four queries share a key/value tile and retain the reference FP32 reduction
// order within each query. Transposed keys make the lane loads contiguous.
RF_FN void flash_exact(int tile, int lane, int group_lane, Params p, RF_OUT half* out,
                       RF_IN half* q, RF_IN half* k, RF_IN half* v,
                       RF_LOCAL half* keys, RF_LOCAL half* values, RF_LOCAL half* queries) {
    const int d = p.v[1], heads = p.v[2], seq = p.v[3], stride = p.v[4], depth = d / heads;
    const int start = tile / (heads * p.v[5]) * seq;
    const int first = tile % p.v[5] * 4;
    const int head = tile / p.v[5] % heads * depth;
    const int query = first + group_lane / 32;

    for (int i = group_lane; i < 4 * depth; i += 128) {
        const int row = rf_min(first + i / depth, seq - 1);
        queries[i] = q[(start + row) * stride + head + i % depth];
    }
    RF_BARRIER();

    RF_LOCAL half* qrow = queries + group_lane / 32 * depth;
    const float scale = rsqrt(float(depth));
    float high = -INFINITY, total = 0.0f;
    float accum[4] = {};
    for (int base = 0; base < seq; base += 32) {
        const int count = rf_min(32, seq - base);
        for (int i = group_lane * 4; i < 32 * depth; i += 128 * 4) {
            const int row = i / depth, col = i % depth;
            const int from = (start + base + rf_min(row, count - 1)) * stride + head + col;
            float4 a = rf_half4(k + from);
            keys[col * 32 + row] = half(a.x);
            keys[(col + 1) * 32 + row] = half(a.y);
            keys[(col + 2) * 32 + row] = half(a.z);
            keys[(col + 3) * 32 + row] = half(a.w);
            rf_copy4(values + i, v + from);
        }
        RF_BARRIER();
        float score = 0.0f;
        for (int c = 0; c < depth; ++c) score += float(qrow[c]) * float(keys[c * 32 + lane]);
        score = lane < count ? score * scale : -INFINITY;
        float next = fmax(high, RF_MAX(score));
        float factor = exp(high - next);
        float prob = exp(score - next);
        total = total * factor + RF_SUM(prob);
        for (int c = 0; c < 4; ++c) accum[c] *= factor;
        for (int key = 0; key < count; ++key) {
            float a = RF_SHUFFLE(prob, key);
            for (int c = 0; c < 4; ++c)
                if (lane + 32 * c < depth) accum[c] += a * float(values[key * depth + lane + 32 * c]);
        }
        high = next;
        RF_BARRIER();
    }
    if (query < seq) {
        for (int c = 0; c < 4; ++c)
            if (lane + 32 * c < depth)
                out[(start + query) * d + head + lane + 32 * c] = half(accum[c] / total);
    }
}

extern "C" __global__ void rf_flash_exact(half* out, const half* q, const half* k, const half* v,
                                           const void*, const void*, Params p) {
    __shared__ __align__(16) half keys[32 * 128], values[32 * 128], queries[4 * 128];
    flash_exact(int(blockIdx.x) + p.base, int(threadIdx.x % 32), int(threadIdx.x),
                p, out, q, k, v, keys, values, queries);
}

#if __CUDA_ARCH__ >= 700
namespace wmma = tfwmma;
constexpr int flash_tile = 16;

template<int Depth>
struct alignas(32) FlashScratch {
    half queries[flash_tile * Depth];
    half keys[flash_tile * Depth];
    half values[flash_tile * Depth];
    // The second FP16 tile preserves the low bits of the FP32 softmax weights.
    half prob[flash_tile * flash_tile], correction[flash_tile * flash_tile];
    float tile[flash_tile * flash_tile];
};

template<int Depth>
__device__ void stage_flash(half* dst, const half* src, int rows, int stride, int lane) {
    for (int i = lane * 8; i < flash_tile * Depth; i += 32 * 8) {
        const int row = i / Depth, col = i % Depth;
        uint4 data = make_uint4(0, 0, 0, 0);
        if (row < rows) data = __ldg(reinterpret_cast<const uint4*>(src + row * stride + col));
        *reinterpret_cast<uint4*>(dst + i) = data;
    }
}

template<int Depth>
__device__ void flash_mma(half* out, const half* q, const half* k, const half* v,
                          Params p, FlashScratch<Depth>& sm) {
    constexpr int T = flash_tile;
    constexpr unsigned mask = 0xffffffffu;
    using A = wmma::fragment<wmma::matrix_a, T, T, T, half, wmma::row_major>;
    using KT = wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::col_major>;
    using V = wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::row_major>;
    using Acc = wmma::fragment<wmma::accumulator, T, T, T, float>;

    const int lane = threadIdx.x % 32, seq = p.v[3], stride = p.v[4], heads = p.v[2];
    const int tile = int(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) + p.base;
    if (tile >= p.work) return;
    const int start = tile / (heads * p.v[5]) * seq;
    const int first = tile % p.v[5] * T;
    const int head = tile / p.v[5] % heads * Depth;
    const int q_rows = rf_min(T, seq - first);
    stage_flash<Depth>(sm.queries, q + (start + first) * stride + head, q_rows, stride, lane);
    __syncwarp();

    A queries[Depth / T];
    Acc output[Depth / T];
    #pragma unroll
    for (int i = 0; i < Depth / T; ++i) {
        wmma::load_matrix_sync(queries[i], sm.queries + i * T, Depth);
        wmma::fill_fragment(output[i], 0);
    }
    const float scale = rsqrtf(float(Depth));
    float high[8], total[8] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) high[i] = -INFINITY;

    // Each warp owns 16 queries. Scores and probabilities stay in shared memory,
    // and the unnormalized output stays in accumulator fragments across K/V tiles.
    const int col = lane % T;
    for (int key = 0; key < seq; key += T) {
        const int count = rf_min(T, seq - key);
        stage_flash<Depth>(sm.keys, k + (start + key) * stride + head, count, stride, lane);
        stage_flash<Depth>(sm.values, v + (start + key) * stride + head, count, stride, lane);
        __syncwarp();
        Acc scores;
        wmma::fill_fragment(scores, 0);
        #pragma unroll
        for (int i = 0; i < Depth / T; ++i) {
            KT keys;
            wmma::load_matrix_sync(keys, sm.keys + i * T, Depth);
            wmma::mma_sync(scores, queries[i], keys, scores);
        }
        wmma::store_matrix_sync(sm.tile, scores, T, wmma::mem_row_major);
        __syncwarp();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int index = i * 32 + lane;
            float score = col < count ? sm.tile[index] * scale : -INFINITY;
            float top = score;
            #pragma unroll
            for (int step = 8; step; step /= 2)
                top = fmaxf(top, __shfl_xor_sync(mask, top, step));
            const float next = fmaxf(top, high[i]);
            const float alpha = expf(high[i] - next);
            const float weight = expf(score - next);
            float sum = weight;
            #pragma unroll
            for (int step = 8; step; step /= 2)
                sum += __shfl_xor_sync(mask, sum, step);
            total[i] = fmaf(total[i], alpha, sum);
            high[i] = next;
            const half rounded = __float2half(weight);
            sm.prob[index] = rounded;
            sm.correction[index] = __float2half(weight - __half2float(rounded));
            sm.tile[index] = alpha;
        }
        __syncwarp();
        Acc alpha;
        wmma::load_matrix_sync(alpha, sm.tile, T, wmma::mem_row_major);
        A prob, correction;
        wmma::load_matrix_sync(prob, sm.prob, T);
        wmma::load_matrix_sync(correction, sm.correction, T);
        #pragma unroll
        for (int i = 0; i < Depth / T; ++i) {
            #pragma unroll
            for (int e = 0; e < Acc::num_elements; ++e) output[i].x[e] *= alpha.x[e];
            V values;
            wmma::load_matrix_sync(values, sm.values + i * T, Depth);
            wmma::mma_sync(output[i], prob, values, output[i]);
            wmma::mma_sync(output[i], correction, values, output[i]);
        }
        __syncwarp();
    }

    #pragma unroll
    for (int d = 0; d < Depth / T; ++d) {
        wmma::store_matrix_sync(sm.tile, output[d], T, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + lane / T;
            if (row < q_rows) {
                const int to = (start + first + row) * p.v[1] + head + d * T + col;
                out[to] = __float2half(sm.tile[i * 32 + lane] / total[i]);
            }
        }
        __syncwarp();
    }
}
#endif

#define RF_FLASH_MMA(depth) \
extern "C" __global__ void rf_flash_##depth(half* out, const half* q, const half* k, const half* v, \
                                            const void*, const void*, Params p) { \
    RF_FLASH_BODY(depth) \
}
#if __CUDA_ARCH__ >= 700
#define RF_FLASH_BODY(depth) \
    __shared__ FlashScratch<depth> scratch[depth == 128 ? 2 : 4]; \
    flash_mma(out, q, k, v, p, scratch[threadIdx.x / 32]);
#else
#define RF_FLASH_BODY(depth)
#endif
RF_FLASH_MMA(32)
RF_FLASH_MMA(64)
RF_FLASH_MMA(128)
#undef RF_FLASH_BODY
#undef RF_FLASH_MMA

#if TF_HAS_MMA_SM80
// Four warps take 16 queries each and share one tile of 32 keys and values. The queries, scores,
// probabilities and results stay in registers.
template<int Depth>
__device__ void flash_block(half* out, const half* q, const half* k, const half* v, Params p, half* sk, half* sv) {
    constexpr int KC = Depth / 16;           // MMA steps over the channels of Q and K
    constexpr int VC = Depth / 8;            // result fragments of 16 x 8
    constexpr int T = 32, Pitch = Depth + 8; // eight spare values per row avoid ldmatrix bank conflicts
    const int tile = int(blockIdx.x) + p.base;
    if (tile >= p.work) return;
    const int tid = threadIdx.x, lane = tid % 32;
    const int seq = p.v[3], stride = p.v[4], heads = p.v[2], d = p.v[1];
    const int start = tile / (heads * p.v[5]) * seq, head = tile / p.v[5] % heads * Depth;
    const int first = tile % p.v[5] * 64 + tid / 32 * 16;
    q += size_t(start) * stride + head;
    k += size_t(start) * stride + head;
    v += size_t(start) * stride + head;

    // One A fragment covers rows r and r + 8 and two channels per thread.
    const int rows[2] = {first + lane / 4, first + lane / 4 + 8};
    const int pair = lane % 4 * 2;
    unsigned qf[KC][4];
    #pragma unroll
    for (int c = 0; c < KC; ++c) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            qf[c][i] = rows[i & 1] < seq ? *reinterpret_cast<const unsigned*>(
                q + size_t(rows[i & 1]) * stride + c * 16 + (i >> 1) * 8 + pair) : 0u;
    }
    const int k_at = lane % 8 * Pitch + lane / 8 % 2 * 8, v_at = lane % 16 * Pitch;
    const float scale = rsqrtf(float(Depth)) * 1.4426950408889634f;  // the softmax works in base two
    float acc[VC][4] = {};
    float high[2] = {-INFINITY, -INFINITY}, total[2] = {0.0f, 0.0f};

    for (int base = 0; base < seq; base += T) {
        const int count = rf_min(T, seq - base);
        for (int i = tid; i < T * VC; i += 128) {
            const int r = i / VC, c = i % VC * 8;
            const size_t from = size_t(base + r) * stride + c;
            tf_cp_async_16_zero(sk + r * Pitch + c, k + from, r < count);
            tf_cp_async_16_zero(sv + r * Pitch + c, v + from, r < count);
        }
        tf_cp_async_commit();
        tf_cp_async_wait_all();
        __syncthreads();

        float s[4][4] = {};
        #pragma unroll
        for (int c = 0; c < KC; ++c) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned b0, b1;
                tf_ldmatrix_x2(b0, b1, sk + n * 8 * Pitch + c * 16 + k_at);
                tf_mma_m16n8k16_f16_f32(s[n][0], s[n][1], s[n][2], s[n][3], qf[c][0], qf[c][1], qf[c][2], qf[c][3],
                                        b0, b1, s[n][0], s[n][1], s[n][2], s[n][3]);
            }
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = n * 8 + pair + i % 2 < count ? s[n][i] * scale : -INFINITY;
        }

        unsigned prob[2][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float top = high[r];
            #pragma unroll
            for (int n = 0; n < 4; ++n) top = fmaxf(top, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            const float factor = tf_ex2_ftz(high[r] - top);  // zero for the first tile
            #pragma unroll
            for (int j = 0; j < VC; ++j) { acc[j][2 * r] *= factor; acc[j][2 * r + 1] *= factor; }
            float sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float a = tf_ex2_ftz(s[n][2 * r] - top), b = tf_ex2_ftz(s[n][2 * r + 1] - top);
                sum += a + b;
                prob[n >> 1][(n & 1) * 2 + r] = tf_pack_f32x2_to_f16x2(a, b);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            total[r] = total[r] * factor + sum;
            high[r] = top;
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int j = 0; j < VC; ++j) {
                unsigned b0, b1;
                tf_ldmatrix_x2_trans(b0, b1, sv + t * 16 * Pitch + j * 8 + v_at);
                tf_mma_m16n8k16_f16_f32(acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                        prob[t][0], prob[t][1], prob[t][2], prob[t][3], b0, b1,
                                        acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= seq) continue;
        half* to = out + size_t(start + rows[r]) * d + head + pair;
        const float inv = 1.0f / total[r];
        #pragma unroll
        for (int j = 0; j < VC; ++j)
            *reinterpret_cast<unsigned*>(to + j * 8) = tf_pack_f32x2_to_f16x2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
}

#define RF_FLASH_BLOCK(depth) \
extern "C" __global__ void rf_flash_block_##depth(half* out, const half* q, const half* k, const half* v, \
                                                  const void*, const void*, Params p) { \
    __shared__ __align__(16) half keys[32 * (depth + 8)], values[32 * (depth + 8)]; \
    flash_block<depth>(out, q, k, v, p, keys, values); \
}
RF_FLASH_BLOCK(32)
RF_FLASH_BLOCK(64)
#undef RF_FLASH_BLOCK
#endif

// cuBLASLt has already added the bias.
extern "C" __global__ void rf_gelu(half* x, const void*, const void*, const void*, const void*, const void*, Params p) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x) + p.base;
    if (i >= p.work) return;
    const float4 a = rf_half4(x + i * 4);
    rf_put4(x + i * 4, make_float4(rf_act(a.x, 7), rf_act(a.y, 7), rf_act(a.z, 7), rf_act(a.w, 7)));
}

extern "C" __global__ void rf_widen(float* out, const half* x, const void*, const void*, const void*, const void*, Params p) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x) + p.base;
    if (i < p.work) out[i] = float(x[i]);
}

extern "C" __global__ void rf_topk(int* out, const float* scores, const void*, const void*,
                                   const void*, const void*, Params p) {
    // Every released model has at most 44 x 44 candidates. Repeated selection, the path for more than
    // the sort can hold, reads all scores again for almost every query.
    __shared__ float best[4096];
    __shared__ int indices[4096];
    if (p.v[0] <= 4096) topk_sort(int(threadIdx.x), p, out, scores, best, indices);
    else topk(int(threadIdx.x), p, out, scores, best, indices);
}
