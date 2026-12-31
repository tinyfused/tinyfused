// SPDX-License-Identifier: MIT
// Fused steps of the REC2 plan. The plan names one operation per kernel, which costs a pass over memory
// each. Here a run of operations becomes one kernel when nothing else reads what lies between them.
#pragma once

#include "tf_surya_rec2.h"

#include <vector>

#define SURYA_REC_FUSED_TYPES \
struct RecNormParams { int cols, width, height, window, shift; float eps; }; \
struct RecSwinParams { int heads, width, height, shift; float scale; }; \
struct RecDenseParams { int rows, heads, kv, keys, cap, row_step, head_step; float scale; };

namespace {
SURYA_REC_FUSED_TYPES
constexpr char kRecFusedTypes[] = SURYA_REC_STRING(SURYA_REC_FUSED_TYPES);

constexpr char kRecFusedKernels[] = R"CUDA(
#include "tf_cuda_wmma.cuh"

// The image row behind a slot of the shifted windows, or -1 where the window pads the image.
SR_FN int sr_window_row(int slot, int width, int height, int side, int shift) {
    const int nw = (width + side - 1) / side, nh = (height + side - 1) / side;
    const int tile = slot / (side * side), t = slot % (side * side);
    const int y = (tile / nw * side + t / side + shift) % (nh * side);
    const int x = (tile % nw * side + t % side + shift) % (nw * side);
    return y < height && x < width ? y * width + x : -1;
}

SR_FN float4 sr_add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

SR_FN float sr_block_sum(float* part, float v) {
    v = sr_warp_sum(v);
    const int warps = blockDim.x / 32;
    if (warps == 1) return v;
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    v = 0.0f;
    for (int i = 0; i < warps; ++i) v += part[i];
    __syncthreads();
    return v;
}

// sum = x + residual + bias, y = norm(sum). A block takes one row of y. With a window, y is in the order
// of the shifted windows and its padding is zero.
template <bool Rms>
SR_FN void sr_add_norm(float* x, const float* residual, const float* bias, const float* gain,
                       const float* offset, half* y, RecNormParams p) {
    constexpr int kMost = 8;
    __shared__ float part[8];
    const int slot = blockIdx.x, quads = p.cols / 4, step = blockDim.x, loops = quads / step;
    const int row = p.window ? sr_window_row(slot, p.width, p.height, p.window, p.shift) : slot;
    uint2* out = reinterpret_cast<uint2*>(y) + size_t(slot) * quads + threadIdx.x;
    if (row < 0) {
        for (int i = 0; i < loops; ++i) out[i * step] = make_uint2(0, 0);
        return;
    }
    float4* in = reinterpret_cast<float4*>(x) + size_t(row) * quads + threadIdx.x;
    const float4* res = reinterpret_cast<const float4*>(residual) + size_t(row) * quads + threadIdx.x;
    float4 v[kMost];
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kMost; ++i) {
        if (i >= loops) break;
        v[i] = in[i * step];
        if (residual) v[i] = sr_add4(v[i], res[i * step]);
        if (bias) v[i] = sr_add4(v[i], reinterpret_cast<const float4*>(bias)[threadIdx.x + i * step]);
        if (residual || bias) in[i * step] = v[i];
        total += (v[i].x + v[i].y) + (v[i].z + v[i].w);
    }
    const float mean = Rms ? 0.0f : sr_block_sum(part, total) / p.cols;
    total = 0.0f;
#pragma unroll
    for (int i = 0; i < kMost; ++i) {
        if (i >= loops) break;
        v[i] = make_float4(v[i].x - mean, v[i].y - mean, v[i].z - mean, v[i].w - mean);
        total += (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
    }
    const float scale = 1.0f / sqrtf(sr_block_sum(part, total) / p.cols + p.eps);
#pragma unroll
    for (int i = 0; i < kMost; ++i) {
        if (i >= loops) break;
        const float4 g = reinterpret_cast<const float4*>(gain)[threadIdx.x + i * step];
        float4 o = make_float4(v[i].x * scale * g.x, v[i].y * scale * g.y, v[i].z * scale * g.z, v[i].w * scale * g.w);
        if (offset) o = sr_add4(o, reinterpret_cast<const float4*>(offset)[threadIdx.x + i * step]);
        out[i * step] = make_uint2(tfwmma::detail::pack(__float2half_rn(o.x), __float2half_rn(o.y)),
                                   tfwmma::detail::pack(__float2half_rn(o.z), __float2half_rn(o.w)));
    }
}

extern "C" __global__ void surya_rec_add_layer_norm(float* x, const float* residual, const float* bias,
        const float* gain, const float* offset, half* y, RecNormParams p) {
    sr_add_norm<false>(x, residual, bias, gain, offset, y, p);
}
extern "C" __global__ void surya_rec_add_rms_norm(float* x, const float* residual, const float* bias,
        const float* gain, const float* offset, half* y, RecNormParams p) {
    sr_add_norm<true>(x, residual, bias, gain, offset, y, p);
}

using SrRowA = tfwmma::fragment<tfwmma::matrix_a, 16, 16, 16, half, tfwmma::row_major>;
using SrColB = tfwmma::fragment<tfwmma::matrix_b, 16, 16, 16, half, tfwmma::col_major>;
using SrAcc = tfwmma::fragment<tfwmma::accumulator, 16, 16, 16, float>;

// Element e of a 16x16 accumulator and of a 16x16 A operand is the same matrix entry: row
// lane / 4 + 8 * (e / 2 % 2), column 2 * (lane % 4) + e % 2 + 8 * (e / 4) (see tf_cuda_wmma.cuh).
// Scores therefore become attention weights in registers. The four lanes of a row share its sums.
SR_FN float sr_row_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
SR_FN float sr_row_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
// The score policy of sr_attention: +inf counts as the largest number, -inf has no weight, NaN spreads.
SR_FN float sr_finite_score(float v) { return v == SR_INF ? 3.402823466e38f : v; }
SR_FN float sr_mass(float v, float peak) { return v == -SR_INF ? 0.0f : expf(v - peak); }

// FP32 weights times FP16 values: the second FP16 tile holds what the first one rounds away.
SR_FN void sr_split_weight(SrRowA& high, SrRowA& low, int e, float v) {
    high.x[e] = __float2half_rn(v);
    low.x[e] = __float2half_rn(v - __half2float(high.x[e]));
}

// Attention of one head inside one 8x8 window, 32 channels per head. It reads the query, key and value
// projection as it leaves the matmul, adds its bias, and writes rows back in image order.
extern "C" __global__ void __launch_bounds__(128) surya_rec_swin(
        const float* qkv, const float* bias, const float* relative, half* out, RecSwinParams p) {
    __shared__ half q[64 * 32], k[64 * 32], v[32 * 64];
    __shared__ float rel[225];
    const int id = threadIdx.x, width = p.heads * 32;
    const int tile = blockIdx.x / p.heads, head = blockIdx.x % p.heads;
#pragma unroll
    for (int part = 0; part < 3; ++part) {
        const int shift = part * width + head * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = id + 128 * j, row = e / 8, c = 4 * (e % 8);
            const float4 f = sr_add4(
                *reinterpret_cast<const float4*>(qkv + size_t(tile * 64 + row) * (3 * width) + shift + c),
                *reinterpret_cast<const float4*>(bias + shift + c));
            const half h[4] = {__float2half_rn(f.x), __float2half_rn(f.y), __float2half_rn(f.z), __float2half_rn(f.w)};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (part == 0) q[row * 32 + c + i] = h[i];
                else if (part == 1) k[row * 32 + c + i] = h[i];
                else v[(c + i) * 64 + row] = h[i];
            }
        }
    }
    if (id < 225) rel[id] = relative[id * p.heads + head];
    if (id + 128 < 225) rel[id + 128] = relative[(id + 128) * p.heads + head];
    __syncthreads();

    const int warp = id / 32, group = id % 32 / 4, pair = 2 * (id % 4);
    const int nw = (p.width + 7) / 8, nh = (p.height + 7) / 8;
    const bool last_x = tile % nw + 1 == nw, last_y = tile / nw + 1 == nh;
    SrRowA qa[2];
    tfwmma::load_matrix_sync(qa[0], q + warp * 16 * 32, 32);
    tfwmma::load_matrix_sync(qa[1], q + warp * 16 * 32 + 16, 32);
    SrAcc s[4];
    float peak[2] = {-SR_INF, -SR_INF}, total[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        tfwmma::fill_fragment(s[n], 0.0f);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            SrColB kb;
            tfwmma::load_matrix_sync(kb, k + n * 16 * 32 + 16 * f, 32);
            tfwmma::mma_sync(s[n], qa[f], kb, s[n]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int h = e / 2 % 2, a = 16 * warp + group + 8 * h, b = 16 * n + pair + e % 2 + 8 * (e / 4);
            const int ax = a % 8, ay = a / 8, bx = b % 8, by = b / 8;
            float score = s[n].x[e] * p.scale + rel[(ay - by + 7) * 15 + ax - bx + 7];
            if (p.shift && (sr_region(ax, 8, p.shift, last_x) != sr_region(bx, 8, p.shift, last_x) ||
                            sr_region(ay, 8, p.shift, last_y) != sr_region(by, 8, p.shift, last_y))) score -= 100.0f;
            s[n].x[e] = score = sr_finite_score(score);
            peak[h] = fmaxf(peak[h], score);
        }
    }
    peak[0] = sr_row_max(peak[0]);
    peak[1] = sr_row_max(peak[1]);
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 8; ++e) total[e / 2 % 2] += s[n].x[e] = sr_mass(s[n].x[e], peak[e / 2 % 2]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        total[h] = sr_row_sum(total[h]);
        total[h] = total[h] == 0.0f ? 0.0f : 1.0f / total[h];
    }
    SrAcc o[2];
    tfwmma::fill_fragment(o[0], 0.0f);
    tfwmma::fill_fragment(o[1], 0.0f);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        SrRowA high, low;
#pragma unroll
        for (int e = 0; e < 8; ++e) sr_split_weight(high, low, e, s[n].x[e] * total[e / 2 % 2]);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            SrColB vb;
            tfwmma::load_matrix_sync(vb, v + f * 16 * 64 + 16 * n, 64);
            tfwmma::mma_sync(o[f], high, vb, o[f]);
            tfwmma::mma_sync(o[f], low, vb, o[f]);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = sr_window_row(tile * 64 + 16 * warp + group + 8 * h, p.width, p.height, 8, p.shift);
        if (row < 0) continue;
        unsigned* y = reinterpret_cast<unsigned*>(out + size_t(row) * width + head * 32 + pair);
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int n = 0; n < 2; ++n)
                y[8 * f + 4 * n] = tfwmma::detail::pack(__float2half_rn(o[f].x[4 * n + 2 * h]),
                                                        __float2half_rn(o[f].x[4 * n + 2 * h + 1]));
    }
}

// Attention of 64 queries of one head over every key, 16 queries per warp. The block stages 64 keys and values at a time in
// shared memory. Weights are kept relative to the largest score so far, so no score matrix is stored.
// Staged rows past the last key repeat it and score -inf. Causal attention keeps sr_attention, which
// never reads a value behind the mask: here a NaN there would spread through its zero weight.
template <int Tiles>
SR_FN void sr_dense(const half* q, const half* k, const half* v, half* out, RecDenseParams p) {
    constexpr int dim = 16 * Tiles, kStage = 64;
    __shared__ __align__(16) half qs[kStage * dim];
    __shared__ __align__(16) half ks[kStage * dim];
    __shared__ __align__(16) half vs[kStage * dim];
    const int id = threadIdx.x, group = id % 32 / 4, pair = 2 * (id % 4);
    const int head = blockIdx.x % p.heads, start = blockIdx.x / p.heads * kStage, first = start + id / 32 * 16;
    q += size_t(head) * p.head_step;
    k += size_t(head / (p.heads / p.kv)) * p.cap * dim;
    v += size_t(head / (p.heads / p.kv)) * p.cap * dim;
    for (int e = id; e < kStage * Tiles * 2; e += 128) {
        const int row = min(start + e / (2 * Tiles), p.rows - 1);
        reinterpret_cast<uint4*>(qs)[e] = reinterpret_cast<const uint4*>(q + size_t(row) * p.row_step)[e % (2 * Tiles)];
    }
    SrAcc o[Tiles];
#pragma unroll
    for (int f = 0; f < Tiles; ++f) tfwmma::fill_fragment(o[f], 0.0f);
    float peak[2] = {-SR_INF, -SR_INF}, total[2] = {0.0f, 0.0f};
    SrRowA qa[Tiles];
    for (int base = 0; base < p.keys; base += kStage) {
        if (base) __syncthreads();
#pragma unroll
        for (int e = id; e < kStage * Tiles * 2; e += 128) {
            const int row = min(base + e / (2 * Tiles), p.keys - 1) * 2 * Tiles + e % (2 * Tiles);
            reinterpret_cast<uint4*>(ks)[e] = reinterpret_cast<const uint4*>(k)[row];
            reinterpret_cast<uint4*>(vs)[e] = reinterpret_cast<const uint4*>(v)[row];
        }
        __syncthreads();
        if (first >= p.rows) continue;
        if (!base)
#pragma unroll
            for (int f = 0; f < Tiles; ++f) tfwmma::load_matrix_sync(qa[f], qs + (first - start) * dim + 16 * f, dim);
        for (int n = 0; n < kStage && base + n < p.keys; n += 16) {
            SrAcc s;
            tfwmma::fill_fragment(s, 0.0f);
#pragma unroll
            for (int f = 0; f < Tiles; ++f) {
                SrColB kb;
                tfwmma::load_matrix_sync(kb, ks + n * dim + 16 * f, dim);
                tfwmma::mma_sync(s, qa[f], kb, s);
            }
            float next[2] = {peak[0], peak[1]}, mass[2] = {0.0f, 0.0f}, decay[2];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int h = e / 2 % 2, key = base + n + pair + e % 2 + 8 * (e / 4);
                s.x[e] = key < p.keys ? sr_finite_score(s.x[e] * p.scale) : -SR_INF;
                next[h] = fmaxf(next[h], s.x[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                next[h] = sr_row_max(next[h]);
                decay[h] = total[h] == 0.0f ? 0.0f : expf(peak[h] - next[h]);
                peak[h] = next[h];
            }
            SrRowA high, low;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float m = sr_mass(s.x[e], peak[e / 2 % 2]);
                mass[e / 2 % 2] += m;
                sr_split_weight(high, low, e, m);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) total[h] = fmaf(total[h], decay[h], sr_row_sum(mass[h]));
#pragma unroll
            for (int f = 0; f < Tiles; ++f) {
                tfwmma::fragment<tfwmma::matrix_b, 16, 16, 16, half, tfwmma::row_major> vb;
                tfwmma::load_matrix_sync(vb, vs + n * dim + 16 * f, dim);
#pragma unroll
                for (int e = 0; e < 8; ++e) o[f].x[e] *= decay[e / 2 % 2];
                tfwmma::mma_sync(o[f], high, vb, o[f]);
                tfwmma::mma_sync(o[f], low, vb, o[f]);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = first + group + 8 * h;
        if (row >= p.rows) continue;
        unsigned* y = reinterpret_cast<unsigned*>(out + size_t(row * p.heads + head) * dim + pair);
        const float scale = total[h] == 0.0f ? 0.0f : 1.0f / total[h];
#pragma unroll
        for (int f = 0; f < Tiles; ++f)
#pragma unroll
            for (int n = 0; n < 2; ++n)
                y[8 * f + 4 * n] = tfwmma::detail::pack(__float2half_rn(o[f].x[4 * n + 2 * h] * scale),
                                                        __float2half_rn(o[f].x[4 * n + 2 * h + 1] * scale));
    }
}

extern "C" __global__ void __launch_bounds__(128) surya_rec_dense_64(const half* q, const half* k, const half* v, half* out, RecDenseParams p) {
    sr_dense<4>(q, k, v, out, p);
}
extern "C" __global__ void __launch_bounds__(128) surya_rec_dense_80(const half* q, const half* k, const half* v, half* out, RecDenseParams p) {
    sr_dense<5>(q, k, v, out, p);
}
)CUDA";

// One launch: a plan operation as it stands, or a fused kernel with the operations it replaces.
struct RecTask {
    enum Kind { Single, AddNorm, Swin, Dense } kind = Single;
    RecOp op{};              // the operation, or the norm / attention of a fused kernel
    int x = -1, out = -1;    // arena offsets
    int residual = -1;       // arena offset
    int bias = -1;           // weight offset
    RecNormParams norm{};
    RecSwinParams swin{};
    RecDenseParams dense{};
};

// Whether an operation after `at` still needs the buffer that a fused kernel no longer writes.
inline bool rec_read_later(const RecOp* plan, int count, int at, int offset) {
    for (int i = at + 1; i < count; ++i) {
        const RecOp& p = plan[i];
        const bool caches = p.code == RecAttention, sum = p.code == RecAdd || p.code == RecHalfAdd;
        if (p.x == offset || ((caches || sum) && p.r == offset) || (caches && p.b == offset)) return true;
        if (p.dst == offset) return false;
    }
    return false;
}

inline std::vector<RecTask> rec_fuse(const RecOp* plan, int count) {
    std::vector<RecTask> tasks;
    for (int i = 0; i < count;) {
        const RecOp& p = plan[i];
        const auto next = [&](int k, int code) { return i + k < count && plan[i + k].code == code; };
        RecTask t;
        t.op = p;
        int used = 1;

        // Fused kernels (AddNorm, Swin, Dense) assume single-line batch == 1; batched lines use encode(RecOp).
        if (p.batch > 1) {
            tasks.push_back(t);
            i += 1;
            continue;
        }

        const bool sum = p.code == RecAdd && p.dst == p.x && p.b < 0;
        const int at = sum ? 1 : 0;
        if (next(at, RecLayerNorm) || next(at, RecRmsNorm)) {
            const RecOp& n = plan[i + at];
            const int quads = n.cols / 4;
            const bool fits = n.batch <= 1 && n.cols % 128 == 0 && quads / (quads % 128 ? 64 : 128) <= 8 && quads % 32 == 0 &&
                              (quads <= 128 || quads % 64 == 0) && (!sum || (n.x == p.dst && n.rows == p.rows && n.cols == p.cols));
            const bool window = next(at + 1, RecPartition) && plan[i + at + 1].batch <= 1 &&
                                plan[i + at + 1].x == n.dst &&
                                plan[i + at + 1].cols == n.cols &&
                                plan[i + at + 1].width * plan[i + at + 1].height == n.rows &&
                                !rec_read_later(plan, count, i + at + 1, n.dst);
            if (fits && (sum || window)) {
                t.kind = RecTask::AddNorm;
                t.op = n;
                t.x = n.x;
                t.out = n.dst;
                if (sum) { t.residual = p.r; t.bias = p.w; }
                t.norm = {n.cols, 0, 0, 0, 0, n.alpha};
                if (window) {
                    const RecOp& w = plan[i + at + 1];
                    t.out = w.dst;
                    t.op.rows = w.rows;
                    t.norm.width = w.width; t.norm.height = w.height; t.norm.window = w.window; t.norm.shift = w.shift;
                }
                used = at + 1 + window;
            }
        } else if (p.code == RecCastBias && !p.flags && p.w >= 0 && next(1, RecSwinAttn) && next(2, RecRestore)) {
            const RecOp& a = plan[i + 1];
            const RecOp& r = plan[i + 2];
            if (a.x == p.dst && r.x == a.dst && a.hq == a.hkv && a.dim == 32 && a.window == 8 && r.window == 8 &&
                a.shift == r.shift && r.cols == a.hq * a.dim && a.width == (r.width + 7) / 8 &&
                a.height == (r.height + 7) / 8 && p.cols == 3 * r.cols && p.rows == a.width * a.height * 64 &&
                !rec_read_later(plan, count, i + 2, p.dst) && !rec_read_later(plan, count, i + 2, a.dst)) {
                t.kind = RecTask::Swin;
                t.op = a;
                t.x = p.x;
                t.out = r.dst;
                t.bias = p.w;
                t.swin = {a.hq, r.width, r.height, a.shift, a.alpha};
                used = 3;
            }
        } else if ((p.code == RecSplitQ && next(1, RecAttention)) || p.code == RecAttention) {
            const bool split = p.code == RecSplitQ;
            const RecOp& a = plan[i + split];
            if (a.rows > 1 && !(a.flags & 1) && (a.dim == 64 || a.dim == 80) &&
                (!split || (a.x == p.dst && !rec_read_later(plan, count, i + 1, p.dst)))) {
                t.kind = RecTask::Dense;
                t.op = a;
                t.x = p.x;
                t.out = a.dst;
                t.dense = {a.rows, a.hq, a.hkv, a.keys, a.cap, split ? a.hq * a.dim : a.dim,
                           split ? a.dim : a.rows * a.dim, a.alpha};
                used = 1 + split;
            }
        }
        // One row of queries is already in the order of its heads.
        if (used == 1 && p.code == RecSplitQ && p.rows == 1 && next(1, RecAttention) && plan[i + 1].x == p.dst &&
            !rec_read_later(plan, count, i + 1, p.dst)) {
            t.op = plan[i + 1];
            t.op.x = p.x;
            used = 2;
        }
        // The fused kernels load and store four values at a time.
        const int caches = t.kind == RecTask::Dense ? t.op.r | t.op.b : 0;
        if (t.kind != RecTask::Single && ((t.x | t.out | caches | (t.residual < 0 ? 0 : t.residual)) & 15)) {
            t = RecTask{};
            t.op = p;
            used = 1;
        }
        tasks.push_back(t);
        i += used;
    }
    return tasks;
}
}
