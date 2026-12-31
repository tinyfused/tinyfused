// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Piper TTS (VITS HiFi-GAN) Model-Specific Kernel Suite
// Assumes tf_cuda_common.cuh is available on NVRTC include path or prepended.
//
// The text encoder with the duration predictor, and the flow, are one persistent kernel each. Both are long chains
// of small products, where separate launches cost several times more than the arithmetic.
#pragma once
#ifndef TF_CUDA_STRICT_IEEE
#define TF_CUDA_STRICT_IEEE 1
#endif
#include "tf_cuda_common.cuh"

// The structures below are kernel arguments: tf_piper_engine.cpp declares the same fields in the same order.
struct PpEncLayer {
    const float *qkv_w, *qkv_b, *o_w, *o_b, *rel_k, *rel_v;
    const float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    const float *ffn1_w, *ffn1_b, *ffn2_w, *ffn2_b;
};

struct PpDdsLayer {
    const float *sep_w, *sep_b, *ln1_w, *ln1_b, *c1_w, *c1_b, *ln2_w, *ln2_b;
};

struct PpDurationFlow {
    const float *pre_w, *pre_b, *proj_w, *proj_b;
};

struct PpWaveNetLayer {
    const float *in_w, *in_b, *rs_w, *rs_b;
};

struct PpFlowBlock {
    const float *pre_w, *pre_b, *post_w, *post_b;
};

struct PpFront {
    const PpEncLayer* encoder;
    const PpDdsLayer* separable;  // dds_layers of the predictor, then dds_layers of every flow
    const PpDurationFlow* flows;
    const float *emb, *proj_w, *proj_b, *dp_pre_w, *dp_pre_b, *dp_proj_w, *dp_proj_b, *aff_m, *aff_scale;
    float *x, *qk, *v, *y, *ffn, *stats, *g, *h[2];
    volatile unsigned* arrived;
    int D, layers, heads, window, ffn_ch, dds_layers, n_flows, bins;
    float tail_bound;
};

struct PpFlow {
    const PpFlowBlock* blocks;
    const PpWaveNetLayer* layers;  // wn_layers of every block
    const float *conv_pre_w, *conv_pre_b;
    const float* stats;
    float *x, *h, *skip, *gate;
    volatile unsigned* arrived;
    int D, n_blocks, wn_layers, conv_pre_ch;
    float slope;
};

// =========================================================================
// 1. Building blocks of the persistent kernels: 16 warps per block, one block per SM
// =========================================================================
static constexpr int PP_WARPS = 16;
static constexpr int PP_ROWS = 8;  // rows of one tile
static constexpr int PP_MAX_D = 256;

// The blocks of one launch count their arrivals. The last one to finish the launch resets the count.
struct PpTeam {
    volatile unsigned* arrived;
    unsigned goal;

    __device__ __forceinline__ void meet() {
        __threadfence();  // what this step wrote is visible before the arrival
        __syncthreads();
        goal += gridDim.x;
        if (threadIdx.x == 0) {
            atomicAdd(const_cast<unsigned*>(arrived), 1u);
            while ((int)(*arrived - goal) < 0) {}
        }
        __syncthreads();
        __threadfence();  // the next step reads nothing that was cached before the arrival
    }
    __device__ __forceinline__ void finish() {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0 && atomicAdd(const_cast<unsigned*>(arrived), 1u) + 1 == goal + gridDim.x) *arrived = 0;
    }
};

// Shares `total` pieces of work between all warps of the launch. Neighbours stay on one SM, so its L1 serves them all.
template <typename F>
__device__ __forceinline__ void pp_each(int total, F&& step) {
    const int block = blockIdx.x, blocks = gridDim.x;
    const int end = (int)((long long)total * (block + 1) / blocks);
    for (int id = (int)((long long)total * block / blocks) + (threadIdx.x >> 5); id < end; id += PP_WARPS) step(id);
}

// A tile is one function for all its callers, so the compiler cannot see which memory a pointer refers to. Loads of
// unknown memory take three times as long as these.
struct PpGlobal {
    __device__ __forceinline__ static float4 load(const float* p) {
        float4 v;
        asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
    }
};
struct PpShared {
    __device__ __forceinline__ static float4 load(const float* p) {
        float4 v;
        asm("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "r"((unsigned)__cvta_generic_to_shared(p)));
        return v;
    }
};

// Adds up 2 N values over 2 N lanes by halving both together. Lane i ends with the sum of value i in v[0].
template <int N>
__device__ __forceinline__ void pp_halve(float* v, int lane) {
    const bool high = lane & N;
#pragma unroll
    for (int i = 0; i < N; ++i)
        v[i] = (high ? v[i + N] : v[i]) + __shfl_xor_sync(0xffffffffu, high ? v[i] : v[i + N], N);
    if constexpr (N > 1) pp_halve<N / 2>(v, lane);
}

// Eight rows by four columns of the product x W^T, summed over the taps of a centred convolution, in one warp.
// Lane i reads inputs 4 i to 4 i + 3 of every 128, so all loads are whole cache lines. Halving the lanes and the
// values together then leaves one sum in each lane: row lane / 4, column lane % 4.
template <int TAPS, typename From = PpGlobal, typename W>
__device__ __noinline__ float pp_tile(
    const float* x, int x_stride, int row, int rows, const W* w, int w_stride, int col, int cols, int inputs)
{
    const int lane = threadIdx.x & 31;
    float sum[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sum[i] = 0.0f;
    for (int k = lane * 4; k < inputs; k += 128) {
        float4 in[PP_ROWS + TAPS - 1];
#pragma unroll
        for (int r = 0; r < PP_ROWS + TAPS - 1; ++r) {
            const int t = row + r - TAPS / 2;
            in[r] = t >= 0 && t < rows ? From::load(x + (size_t)t * x_stride + k) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < 4 * TAPS; ++i) {
            const int tap = i / 4, c = i % 4;
            const float4 v = PpGlobal::load(w + ((size_t)tap * cols + min(col + c, cols - 1)) * w_stride + k);
#pragma unroll
            for (int r = 0; r < PP_ROWS; ++r) {
                float& s = sum[r * 4 + c];
                s = fmaf(in[r + tap].x, v.x, s);
                s = fmaf(in[r + tap].y, v.y, s);
                s = fmaf(in[r + tap].z, v.z, s);
                s = fmaf(in[r + tap].w, v.w, s);
            }
        }
    }
    pp_halve<16>(sum, lane);
    return sum[0];
}

// x W^T for all rows. store(row, column, value) runs once per value. `near` tiles of eight rows form a group whose
// inputs fit in the L1 cache together, and a block works on one group for as many columns as it has to compute.
template <int TAPS, typename W, typename F>
__device__ __forceinline__ void pp_product(const float* x, int rows, int inputs, const W* w, int cols, int near, F&& store) {
    const int row_tiles = (rows + PP_ROWS - 1) / PP_ROWS, col_tiles = (cols + 3) / 4;
    pp_each(row_tiles * col_tiles, [&](int id) {
        const int group = min(id / (near * col_tiles), row_tiles / near);
        const int size = min(near, row_tiles - group * near), in_group = id - group * near * col_tiles;
        const int row = (group * near + in_group % size) * PP_ROWS, col = in_group / size * 4;
        const float v = pp_tile<TAPS>(x, inputs, row, rows, w, inputs, col, cols, inputs);
        const int t = row + (threadIdx.x & 31) / 4, c = col + (threadIdx.x & 3);
        if (t < rows && c < cols) store(t, c, v);
    });
}

// A warp holds one row: lane i has the values i, i + 32, ... The loop is unrolled for the widest row, which keeps the
// values in registers. An index known only at run time would move them to memory, and every meeting empties its cache.
template <typename F>
__device__ __forceinline__ void pp_row(int D, F&& step) {
#pragma unroll
    for (int i = 0; i < PP_MAX_D / 32; ++i)
        if (i * 32 < D) step(i, i * 32 + (int)(threadIdx.x & 31));
}

__device__ __forceinline__ void pp_norm(float (&v)[PP_MAX_D / 32], int D, const float* w, const float* b) {
    float sum = 0.0f;
    pp_row(D, [&](int i, int) { sum += v[i]; });
    const float mean = tf_warp_sum(sum) / (float)D;
    sum = 0.0f;
    pp_row(D, [&](int i, int) { sum = fmaf(v[i] - mean, v[i] - mean, sum); });
    const float inverse = rsqrtf(tf_warp_sum(sum) / (float)D + 1e-5f);
    pp_row(D, [&](int i, int c) { v[i] = (v[i] - mean) * inverse * w[c] + b[c]; });
}

__device__ __forceinline__ void pp_norm_rows(float* x, int rows, int D, const float* w, const float* b) {
    pp_each(rows, [&](int t) {
        float v[PP_MAX_D / 32], *row = x + (size_t)t * D;
        pp_row(D, [&](int i, int c) { v[i] = row[c]; });
        pp_norm(v, D, w, b);
        pp_row(D, [&](int i, int c) { row[c] = v[i]; });
    });
}

// =========================================================================
// 2. Text encoder and stochastic duration predictor
// =========================================================================
// Self-attention with relative positions of eight queries of one head. score has 8 x padded floats.
template <typename From>
__device__ __forceinline__ void pp_attend(
    const PpFront& m, const PpEncLayer& layer, int n, int padded, int head, int first, float* score)
{
    __shared__ float part[2][PP_WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, size = m.D / m.heads, reach = 2 * m.window + 1;
    const float* q = m.qk + head * size;
    for (int tile = warp; tile < padded / 4; tile += PP_WARPS) {
        const float v = pp_tile<1>(q, 2 * m.D, first, n, q + m.D, 2 * m.D, tile * 4, n, size);
        const int j = tile * 4 + lane % 4;
        score[lane / 4 * padded + j] = j < n ? v : -1e30f;
    }
    __syncthreads();
    for (int tile = warp; tile < (reach + 3) / 4; tile += PP_WARPS) {
        const float v = pp_tile<1>(q, 2 * m.D, first, n, layer.rel_k, size, tile * 4, reach, size);
        const int near = tile * 4 + lane % 4, j = first + lane / 4 + near - m.window;
        if (near < reach && j >= 0 && j < n) score[lane / 4 * padded + j] += v;
    }
    __syncthreads();
    // Two warps per query.
    float* mine = score + (warp & 7) * padded;
    const float scale = rsqrtf((float)size);
    float top = -1e30f, sum = 0.0f;
    for (int j = lane + 32 * (warp >> 3); j < padded; j += 64) top = fmaxf(top, mine[j]);
    top = tf_warp_max(top);
    if (lane == 0) part[0][warp] = top;
    __syncthreads();
    top = fmaxf(part[0][warp & 7], part[0][(warp & 7) + 8]);
    for (int j = lane + 32 * (warp >> 3); j < padded; j += 64) {
        const float e = expf(fmaxf((mine[j] - top) * scale, -100.0f));
        mine[j] = j < n ? e : 0.0f;
        sum += mine[j];
    }
    sum = tf_warp_sum(sum);
    if (lane == 0) part[1][warp] = sum;
    __syncthreads();
    for (int tile = warp; tile < size / 4; tile += PP_WARPS) {
        float v = pp_tile<1, From>(score, padded, 0, PP_ROWS, m.v + (size_t)head * size * padded, padded, tile * 4, size, padded);
        const int r = lane / 4, d = tile * 4 + lane % 4;
        for (int near = 0; near < reach; ++near) {
            const int j = first + r + near - m.window;
            if (j >= 0 && j < n) v = fmaf(score[r * padded + j], layer.rel_v[near * size + d], v);
        }
        if (first + r < n) m.y[(size_t)(first + r) * m.D + head * size + d] = v / (part[1][r] + part[1][r + 8]);
    }
}

// Inverse rational-quadratic spline of one value. hp holds the widths, heights and slopes of its K bins.
__device__ __forceinline__ float pp_spline_inverse(float y, const float* hp, int K, float tb, float inv_sqrt_D) {
    if (!(y >= -tb && y <= tb)) return y;
    constexpr float min_w = 1e-3f;
    constexpr float min_h = 1e-3f;
    constexpr float min_d = 1e-3f;
    const float left = -tb, right = tb, bottom = -tb, top = tb;

    // Zero-stack streaming RQS inverse spline (0B local memory, strict IEEE expf, 2 softplus calls)
    float max_w = -1e30f, max_h = -1e30f;
    for (int k = 0; k < K; ++k) {
        max_w = fmaxf(max_w, hp[k] * inv_sqrt_D);
        max_h = fmaxf(max_h, hp[K + k] * inv_sqrt_D);
    }
    float sum_w = 0.0f, sum_h = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum_w += expf(tf_clampf(hp[k] * inv_sqrt_D - max_w, -80.0f, 0.0f));
        sum_h += expf(tf_clampf(hp[K + k] * inv_sqrt_D - max_h, -80.0f, 0.0f));
    }

    float scale_w = 1.0f - min_w * (float)K;
    float scale_h = 1.0f - min_h * (float)K;
    float cur_cw = left, cur_ch = bottom;
    float acc_w = 0.0f, acc_h = 0.0f;
    int bin = 0;
    float in_cw = left, in_w = right - left;
    float in_ch = bottom, in_h = top - bottom;
    for (int k = 0; k < K; ++k) {
        float ew = expf(tf_clampf(hp[k] * inv_sqrt_D - max_w, -80.0f, 0.0f));
        float eh = expf(tf_clampf(hp[K + k] * inv_sqrt_D - max_h, -80.0f, 0.0f));
        acc_w += min_w + scale_w * (ew / sum_w);
        acc_h += min_h + scale_h * (eh / sum_h);
        float nxt_cw = (k + 1 == K) ? right : (left + acc_w * (right - left));
        float nxt_ch = (k + 1 == K) ? top   : (bottom + acc_h * (top - bottom));
        if (cur_ch <= y || k == 0) {
            bin = k;
            in_cw = cur_cw; in_w = nxt_cw - cur_cw;
            in_ch = cur_ch; in_h = nxt_ch - cur_ch;
        }
        cur_cw = nxt_cw;
        cur_ch = nxt_ch;
    }

    auto eval_d = [&](int idx) -> float {
        if (idx == 0 || idx == K) return 1.0f;
        float u = hp[2 * K + idx - 1];
        float sp = (u > 20.0f) ? u : logf(1.0f + expf(tf_clampf(u, -80.0f, 20.0f)));
        return min_d + sp;
    };
    float in_d = eval_d(bin), in_dp1 = eval_d(bin + 1);
    float delta = in_h / in_w;
    float dy = y - in_ch;
    float dd = in_d + in_dp1 - 2.0f * delta;

    float a = dy * dd + in_h * (delta - in_d);
    float b = in_h * in_d - dy * dd;
    float c = -delta * dy;
    float disc = fmaxf(b * b - 4.0f * a * c, 0.0f);
    float root = (2.0f * c) / (-b - sqrtf(disc));
    return root * in_w + in_cw;
}

// One layer of a dilated depth-separable stack for eight rows, in one block: x + gelu(ln2(c1 gelu(ln1(dw(x))))).
// The result goes to `to` and stays in kept[row][column].
template <typename F>
__device__ __forceinline__ void pp_separable(
    const PpDdsLayer& layer, F&& from, int dilation, float* to, int n, int D, int first, float* kept, float* mid)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = first + warp;
    float v[PP_MAX_D / 32];
    if (warp < PP_ROWS) {
        pp_row(D, [&](int i, int c) {
            float a = layer.sep_b[c];
            if (t < n) a = fmaf(from(t, c), layer.sep_w[c * 3 + 1], a);
            if (t - dilation >= 0 && t < n) a = fmaf(from(t - dilation, c), layer.sep_w[c * 3], a);
            if (t + dilation < n) a = fmaf(from(t + dilation, c), layer.sep_w[c * 3 + 2], a);
            v[i] = a;
        });
        pp_norm(v, D, layer.ln1_w, layer.ln1_b);
        pp_row(D, [&](int i, int c) { mid[warp * D + c] = tf_geluf(v[i]); });
    }
    __syncthreads();
    for (int tile = warp; tile < D / 4; tile += PP_WARPS) {
        const int c = tile * 4 + lane % 4;
        kept[lane / 4 * D + c] = pp_tile<1, PpShared>(mid, D, 0, PP_ROWS, layer.c1_w, D, tile * 4, D, D) + layer.c1_b[c];
    }
    __syncthreads();
    if (warp < PP_ROWS) {
        pp_row(D, [&](int i, int c) { v[i] = kept[warp * D + c]; });
        pp_norm(v, D, layer.ln2_w, layer.ln2_b);
        if (t < n) pp_row(D, [&](int i, int c) {
            v[i] = from(t, c) + tf_geluf(v[i]);
            kept[warp * D + c] = v[i];
            if (to) to[(size_t)t * D + c] = v[i];
        });
    }
    __syncthreads();
}

// Phoneme ids and the first noise -> m.stats[n, 2 D] and the frames of every phoneme.
extern "C" __global__ void __launch_bounds__(PP_WARPS * 32, 1) pp_front(
    PpFront m, const int* __restrict__ ids, float* z, int* frames, float* scores, int n, float length_scale)
{
    extern __shared__ __align__(16) float shared[];
    PpTeam team{m.arrived, 0};
    const int D = m.D, padded = (n + 3) & ~3, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = (n + PP_ROWS - 1) / PP_ROWS;
    // The scores of a very long text do not fit in shared memory.
    float* score = scores ? scores + (size_t)blockIdx.x * PP_ROWS * padded : shared;
    {
        const float scale = sqrtf((float)D);
        pp_each(n, [&](int t) {
            for (int c = lane; c < D; c += 32) m.x[(size_t)t * D + c] = m.emb[(size_t)ids[t] * D + c] * scale;
        });
        team.meet();
    }
    for (int l = 0; l < m.layers; ++l) {
        const PpEncLayer layer = m.encoder[l];
        // Values lie by dimension: the attention sums them over the phonemes.
        pp_product<1>(m.x, padded, D, layer.qkv_w, 3 * D, 8, [&](int t, int c, float v) {
            v += layer.qkv_b[c];
            if (c >= 2 * D) m.v[(size_t)(c - 2 * D) * padded + t] = t < n ? v : 0.0f;
            else if (t < n) m.qk[(size_t)t * 2 * D + c] = v;
        });
        team.meet();
        for (int id = blockIdx.x; id < groups * m.heads; id += gridDim.x) {
            if (scores) pp_attend<PpGlobal>(m, layer, n, padded, id / groups, id % groups * PP_ROWS, score);
            else pp_attend<PpShared>(m, layer, n, padded, id / groups, id % groups * PP_ROWS, score);
            __syncthreads();
        }
        team.meet();
        pp_product<1>(m.y, n, D, layer.o_w, D, 8, [&](int t, int c, float v) { m.x[(size_t)t * D + c] += v + layer.o_b[c]; });
        team.meet();
        pp_norm_rows(m.x, n, D, layer.ln1_w, layer.ln1_b);
        team.meet();
        pp_product<3>(m.x, n, D, layer.ffn1_w, m.ffn_ch, 8, [&](int t, int c, float v) {
            m.ffn[(size_t)t * m.ffn_ch + c] = fmaxf(v + layer.ffn1_b[c], 0.0f);
        });
        team.meet();
        pp_product<3>(m.ffn, n, m.ffn_ch, layer.ffn2_w, D, 2, [&](int t, int c, float v) {
            m.x[(size_t)t * D + c] += v + layer.ffn2_b[c];
        });
        team.meet();
        pp_norm_rows(m.x, n, D, layer.ln2_w, layer.ln2_b);
        team.meet();
    }
    pp_product<1>(m.x, n, D, m.proj_w, 2 * D, 8, [&](int t, int c, float v) { m.stats[(size_t)t * 2 * D + c] = v + m.proj_b[c]; });
    pp_product<1>(m.x, n, D, m.dp_pre_w, D, 8, [&](int t, int c, float v) { m.h[0][(size_t)t * D + c] = v + m.dp_pre_b[c]; });
    team.meet();

    float *kept = shared, *mid = shared + PP_ROWS * D, *bins = mid;
    for (int l = 0, dilation = 1; l < m.dds_layers; ++l, dilation *= 3) {
        const PpDdsLayer layer = m.separable[l];
        const float* from = m.h[l & 1];
        for (int g = blockIdx.x; g < groups; g += gridDim.x) {
            pp_separable(layer, [&](int t, int c) { return from[(size_t)t * D + c]; }, dilation, m.h[1 - (l & 1)], n, D,
                         g * PP_ROWS, kept, mid);
            if (l + 1 < m.dds_layers) continue;
            for (int tile = warp; tile < D / 4; tile += PP_WARPS) {
                const int t = g * PP_ROWS + lane / 4, c = tile * 4 + lane % 4;
                const float v = pp_tile<1, PpShared>(kept, D, 0, PP_ROWS, m.dp_proj_w, D, tile * 4, D, D);
                if (t < n) m.g[(size_t)t * D + c] = v + m.dp_proj_b[c];
            }
            __syncthreads();
        }
        team.meet();
    }
    const int outputs = 3 * m.bins - 1;
    for (int f = 0; f < m.n_flows; ++f) {
        const PpDurationFlow flow = m.flows[f];
        for (int l = 0, dilation = 1; l < m.dds_layers; ++l, dilation *= 3) {
            const PpDdsLayer layer = m.separable[(f + 1) * m.dds_layers + l];
            const float* from = m.h[l & 1];
            const bool last = l + 1 == m.dds_layers;
            for (int g = blockIdx.x; g < groups; g += gridDim.x) {
                const int first = g * PP_ROWS;
                float* to = last ? nullptr : m.h[1 - (l & 1)];
                auto input = [&](int t, int c) {
                    return l ? from[(size_t)t * D + c] : fmaf(z[t], flow.pre_w[c], flow.pre_b[c]) + m.g[(size_t)t * D + c];
                };
                pp_separable(layer, input, dilation, to, n, D, first, kept, mid);
                if (!last) continue;
                for (int tile = warp; tile < (outputs + 3) / 4; tile += PP_WARPS) {
                    const int c = tile * 4 + lane % 4;
                    const float v = pp_tile<1, PpShared>(kept, D, 0, PP_ROWS, flow.proj_w, D, tile * 4, outputs, D);
                    if (c < outputs) bins[lane / 4 * outputs + c] = v + flow.proj_b[c];
                }
                __syncthreads();
                const int t = first + threadIdx.x;
                if (threadIdx.x < PP_ROWS && t < n) {
                    const float y = pp_spline_inverse(z[n + t], bins + threadIdx.x * outputs, m.bins, m.tail_bound, rsqrtf((float)D));
                    z[n + t] = z[t];
                    z[t] = y;
                    if (f + 1 == m.n_flows) {
                        const float w = ceilf(expf(tf_clampf((y - m.aff_m[0]) * m.aff_scale[0], -20.0f, 10.0f)) * length_scale);
                        frames[t] = w > 0.0f ? (int)w : 0;
                    }
                }
                __syncthreads();
            }
            if (f + 1 < m.n_flows || !last) team.meet();
        }
    }
    team.finish();
}

// =========================================================================
// 3. Alignment, normalizing flow and the first convolution of the generator
// =========================================================================
// Noise arrives as accepted pairs of the polar method. Their logarithm and square root cost the host more than the
// upload, so they are taken here.
__device__ __forceinline__ float pp_normal(const float* noise, size_t at, int pairs) {
    if (!pairs) return noise[at];
    const float2 p = reinterpret_cast<const float2*>(noise)[at >> 1];
    const float square = p.x * p.x + p.y * p.y;
    return (at & 1 ? p.y : p.x) * sqrtf(-2.0f * logf(square) / square);
}

// Durations and noise -> latent z in m.x[T, D], and out[T, conv_pre_ch padded to 32], activated.
extern "C" __global__ void __launch_bounds__(PP_WARPS * 32, 1) pp_flow(
    PpFlow m, const int* __restrict__ phoneme, const float* __restrict__ noise, float* __restrict__ out,
    int T, int pairs, float noise_scale)
{
    __shared__ __align__(16) float rows[PP_ROWS * PP_MAX_D];
    PpTeam team{m.arrived, 0};
    const int D = m.D, half = D / 2, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = (T + PP_ROWS - 1) / PP_ROWS;
    for (int f = 0; f <= m.n_blocks; ++f) {
        // Finish block f - 1, reverse the channels and enter block f.
        for (int g = blockIdx.x; g < groups; g += gridDim.x) {
            const int first = g * PP_ROWS;
            if (f == 0) {
                for (int i = threadIdx.x; i < PP_ROWS * D; i += PP_WARPS * 32) {
                    const int t = first + i / D, c = D - 1 - i % D;
                    if (t >= T) continue;
                    const float* s = m.stats + (size_t)phoneme[t] * 2 * D;
                    float v = s[c];
                    if (noise_scale != 0.0f)
                        v += pp_normal(noise, (size_t)t * D + c, pairs) * expf(tf_clampf(s[D + c], -20.0f, 20.0f)) * noise_scale;
                    rows[i] = v;
                }
            } else {
                const PpFlowBlock before = m.blocks[f - 1];
                for (int tile = warp; tile < half / 4; tile += PP_WARPS) {
                    const int t = first + lane / 4, c = tile * 4 + lane % 4;
                    const float v = pp_tile<1>(m.skip, D, first, T, before.post_w, D, tile * 4, half, D) + before.post_b[c];
                    if (t >= T) continue;
                    const float* x = m.x + (size_t)t * D;
                    float* y = rows + lane / 4 * D;
                    const float kept = x[c], moved = x[half + c] - v;
                    y[f < m.n_blocks ? D - 1 - c : c] = kept;
                    y[f < m.n_blocks ? half - 1 - c : half + c] = moved;
                }
            }
            __syncthreads();
            for (int i = threadIdx.x; i < PP_ROWS * D; i += PP_WARPS * 32)
                if (first + i / D < T) m.x[(size_t)first * D + i] = rows[i];
            if (f == m.n_blocks) continue;
            const PpFlowBlock block = m.blocks[f];
            for (int tile = warp; tile < D / 4; tile += PP_WARPS) {
                const int t = first + lane / 4, c = tile * 4 + lane % 4;
                const float v = pp_tile<1, PpShared>(rows, D, 0, PP_ROWS, block.pre_w, half, tile * 4, D, half) + block.pre_b[c];
                if (t >= T) continue;
                m.h[(size_t)t * D + c] = v;
                m.skip[(size_t)t * D + c] = 0.0f;
            }
            __syncthreads();
        }
        team.meet();
        if (f == m.n_blocks) break;
        for (int l = 0; l < m.wn_layers; ++l) {
            const PpWaveNetLayer layer = m.layers[f * m.wn_layers + l];
            const int row_tiles = groups, col_tiles = D / 4;
            pp_each(row_tiles * col_tiles, [&](int id) {
                const int row = id % row_tiles * PP_ROWS, col = id / row_tiles * 4;
                const float a = pp_tile<5>(m.h, D, row, T, layer.in_w, D, col, 2 * D, D);
                const float b = pp_tile<5>(m.h, D, row, T, layer.in_w, D, D + col, 2 * D, D);
                const int t = row + lane / 4, c = col + lane % 4;
                if (t < T) m.gate[(size_t)t * D + c] = tf_tanhf(a + layer.in_b[c]) * tf_sigmoidf(b + layer.in_b[D + c]);
            });
            team.meet();
            const bool last = l + 1 == m.wn_layers;
            pp_each(row_tiles * col_tiles, [&](int id) {
                const int row = id % row_tiles * PP_ROWS, col = id / row_tiles * 4;
                const int cols = last ? D : 2 * D, t = row + lane / 4, c = col + lane % 4;
                const size_t at = (size_t)t * D + c;
                const float s = pp_tile<1>(m.gate, D, row, T, layer.rs_w, D, cols - D + col, cols, D);
                if (t < T) m.skip[at] += s + layer.rs_b[cols - D + c];
                if (last) return;
                const float r = pp_tile<1>(m.gate, D, row, T, layer.rs_w, D, col, cols, D);
                if (t < T) m.h[at] += r + layer.rs_b[c];
            });
            team.meet();
        }
    }
    const int stride = (m.conv_pre_ch + 31) & ~31;
    pp_product<7>(m.x, T, D, m.conv_pre_w, m.conv_pre_ch, 8, [&](int t, int c, float v) {
        v += m.conv_pre_b[c];
        out[(size_t)t * stride + c] = v < 0.0f ? v * m.slope : v;
    });
    team.finish();
}

// =========================================================================
// 4. HiFi-GAN generator
// =========================================================================
// All values and weights are FP32, here and in the flow. Weights of the flow rounded to FP16 are enough to move the audio
// of some sentences by more than 3e-3, and an FP16 generator adds about 1e-3.
// Rows of plain values have C columns. Rows of activated values are the inputs of a convolution and padded to 32.
__device__ __forceinline__ float pp_leaky(float v, float slope) { return v < 0.0f ? v * slope : v; }

// Packs of earlier versions hold the weights of the flow and the generator in FP16.
extern "C" __global__ void pp_widen(const __half* __restrict__ from, float* __restrict__ to, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[i] = __half2float(from[i]);
}

// Mean of the residual blocks, activated for the next stage.
extern "C" __global__ void pp_activate(const float* __restrict__ from, float* __restrict__ to, int n, float scale, float slope) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) to[i] = pp_leaky(from[i] * scale, slope);
}

// Overlap-add of a transposed convolution. taps[i, k, c] is column c of input row i times the weights of tap k.
extern "C" __global__ void pp_overlap(
    const float* __restrict__ taps, const float* __restrict__ b, float* __restrict__ out, float* __restrict__ active,
    int T_in, int T, int C, int K, int stride, int pad, float slope)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y * blockDim.y + threadIdx.y, padded = (C + 31) & ~31;
    if (t >= T || c >= padded) return;
    float v = 0.0f;
    if (c < C) {
        const int at = t + pad;
        v = b[c];
        for (int i = min(T_in - 1, at / stride); i >= 0 && at - i * stride < K; --i)
            v += taps[((size_t)i * K + (at - i * stride)) * C + c];
        out[(size_t)t * C + c] = v;
    }
    active[(size_t)t * padded + c] = pp_leaky(v, slope);
}

// Four rows by eight columns of a dilated convolution, in one warp. A lane takes four inputs of one tap at a time, and a
// tap has `quads` such groups. Halving the lanes and the values together leaves one sum in each lane: row lane / 8,
// column lane % 8.
__device__ __forceinline__ float pp_conv_tile(
    const float* x, const float* w, int row, int T, int col, int C, int quads, int K, int dilation, int pad)
{
    const int lane = threadIdx.x & 31, padded = quads * 4;
    float sum[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sum[i] = 0.0f;
    for (int tap = 0, quad = lane;; quad += 32) {
        while (quad >= quads) { quad -= quads; ++tap; }
        if (tap >= K) break;
        float4 in[4], v[8];
        const int first = row + tap * dilation - pad;
        const float* from = x + (long long)first * padded + quad * 4;
        const float* weights = w + ((size_t)tap * C + col) * padded + quad * 4;
        if (first >= 0 && first + 4 <= T) {
#pragma unroll
            for (int r = 0; r < 4; ++r) in[r] = PpGlobal::load(from + r * padded);
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                in[r] = first + r >= 0 && first + r < T ? PpGlobal::load(from + r * padded) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) v[c] = PpGlobal::load(weights + min(c, C - 1 - col) * padded);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            sum[i] = fmaf(in[i / 8].x, v[i % 8].x, sum[i]);
            sum[i] = fmaf(in[i / 8].y, v[i % 8].y, sum[i]);
            sum[i] = fmaf(in[i / 8].z, v[i % 8].z, sum[i]);
            sum[i] = fmaf(in[i / 8].w, v[i % 8].w, sum[i]);
        }
    }
    pp_halve<16>(sum, lane);
    return sum[0];
}

// y = conv(x) + b + skip goes to `out` (added to it if `add`), and activated to `active`. skip, out and active may be null.
// out may be skip, but active may not be x: other tiles still read it.
extern "C" __global__ void __launch_bounds__(PP_WARPS * 32) pp_conv(
    const float* x, const float* w, const float* b, const float* skip, float* out, float* active,
    int T, int C, int K, int dilation, int pad, int add, float slope)
{
    const int lane = threadIdx.x & 31, quads = (C + 31) / 32 * 8, padded = quads * 4;
    const int row_tiles = (T + 3) / 4, col_tiles = quads / 2, near = C > 64 ? 16 : 32;
    // The inputs of `near` tiles fit in the L1 cache together. A block works on them for as many columns as it has to compute.
    pp_each(row_tiles * col_tiles, [&](int id) {
        const int group = min(id / (near * col_tiles), row_tiles / near);
        const int size = min(near, row_tiles - group * near), in_group = id - group * near * col_tiles;
        const int row = (group * near + in_group % size) * 4, col = in_group / size * 8;
        float y = pp_conv_tile(x, w, row, T, col, C, quads, K, dilation, pad);
        const int t = row + lane / 8, c = col + lane % 8;
        if (t >= T) return;
        if (c < C) {
            const size_t at = (size_t)t * C + c;
            y += b[c];
            if (skip) y += skip[at];
            if (out) out[at] = add ? out[at] + y : y;
        } else y = 0.0f;
        if (active) active[(size_t)t * padded + c] = pp_leaky(y, slope);
    });
}

// Fused final stage: Scale(1/n_k) + LeakyReLU(post_slope) + Conv1d(C_last->1, k=7, pad=3) + tanh!
extern "C" __global__ void pp_conv_post_tanh_f32(
    const float* __restrict__ src,  // [T, C]
    const float* __restrict__ W,    // [K, C]
    const float* __restrict__ bias, // [1]
    float* __restrict__ audio_out,  // [T]
    int T, int C, int K, int pad, float inv_k, float post_slope)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;

    float acc = bias[0];
    int t_base = t - pad;
    if ((C & 3) == 0) {
        int C4 = C >> 2;
        for (int ki = 0; ki < K; ++ki) {
            int ti = t_base + ki;
            if (ti < 0 || ti >= T) continue;
            const float4* xp = reinterpret_cast<const float4*>(src + (size_t)ti * C);
            const float4* wp = reinterpret_cast<const float4*>(W + (size_t)ki * C);
            for (int c4 = 0; c4 < C4; ++c4) {
                float4 v = xp[c4];
                v.x *= inv_k; v.y *= inv_k; v.z *= inv_k; v.w *= inv_k;
                if (v.x < 0.0f) v.x *= post_slope;
                if (v.y < 0.0f) v.y *= post_slope;
                if (v.z < 0.0f) v.z *= post_slope;
                if (v.w < 0.0f) v.w *= post_slope;
                acc += tf_dot4(v, wp[c4]);
            }
        }
    } else {
        for (int ki = 0; ki < K; ++ki) {
            int ti = t_base + ki;
            if (ti < 0 || ti >= T) continue;
            const float* xp = src + (size_t)ti * C;
            const float* wp = W + (size_t)ki * C;
            for (int c = 0; c < C; ++c) {
                float v = xp[c] * inv_k;
                if (v < 0.0f) v *= post_slope;
                acc = fmaf(v, wp[c], acc);
            }
        }
    }
    audio_out[t] = tf_tanhf(acc);
}
