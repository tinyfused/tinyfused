// SPDX-License-Identifier: MIT
#include "tf_cuda_common.cuh"

struct Patch { int width, height, size, columns; };
struct Assemble { int cls, dim, n; };
struct Norm { int rows, dim, add_bias, out_half; float eps; };
struct Post { int n, dim, op; };
struct VisionAttention { int S, H, q_begin; float scale; };
struct Summary { int n, dim, cls; };
struct State {
    int position, prefix, limit, count, done, eos, force_eos, inspect, token;
    float penalty;
};
struct Embed { int dim; float scale; };
struct Gemv { int n, k, bias, op, head, escapes; };
struct Attention { int dim, heads, capacity, chunks, causal; };
struct Sample { int vocab; };
struct Choice { float value; int token; };
struct Table { int vocab, dim; float scale, eps; };
struct Project { int n, k, op; };
struct Keys { int dim, count, chunk, splits; }; // count 0: up to the position

__device__ __forceinline__ float np_gelu(float x) { return tf_geluf(x); }

extern "C" __global__ void np_patches(const float* image,
    half* out, Patch p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    int area = p.size * p.size, k = 3 * area, row = int(i) / k;
    if (row >= p.columns * (p.height / p.size)) return;
    int j = int(i) % k;
    int x = (row % p.columns) * p.size + j % p.size;
    int y = (row / p.columns) * p.size + (j % area) / p.size;
    out[i] = half(image[((j / area) * p.height + y) * p.width + x]);
}

extern "C" __global__ void np_assemble(const float* patches,
    const float* cls, const float* pos,
    float* out, Assemble p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t skip = uint32_t(p.cls * p.dim);
    if (i < skip) out[i] = cls[i];
    else if (i < uint32_t(p.n * p.dim) + skip) out[i] = patches[i - skip] + pos[i - skip];
}

__device__ __forceinline__ void np_layernorm(const float* x, const float* gamma, const float* beta,
    const float* bias, char* out, Norm p, uint32_t row,
    uint32_t tid, uint32_t lane, uint32_t warp, float* sums)
{
    size_t off = size_t(row) * p.dim;
    float sum = 0.f;
    for (uint32_t j = tid; j < uint32_t(p.dim); j += 128)
        sum += x[off + j] + (p.add_bias ? bias[j] : 0.f);
    sum = tf_warp_sum(sum);
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    float mean = (sums[0] + sums[1] + sums[2] + sums[3]) / float(p.dim);
    float m2 = 0.f;
    for (uint32_t j = tid; j < uint32_t(p.dim); j += 128) {
        float a = x[off + j] + (p.add_bias ? bias[j] : 0.f) - mean;
        m2 = fma(a, a, m2);
    }
    m2 = tf_warp_sum(m2);
    // Keep both reductions live until every thread has consumed the mean.
    if (lane == 0) sums[4 + warp] = m2;
    __syncthreads();
    float inv = rsqrt((sums[4] + sums[5] + sums[6] + sums[7]) / float(p.dim) + p.eps);
    for (uint32_t j = tid; j < uint32_t(p.dim); j += 128) {
        float a = x[off + j] + (p.add_bias ? bias[j] : 0.f) - mean;
        float value = fma(a * inv, gamma[j], beta[j]);
        if (p.out_half) reinterpret_cast<half*>(out)[off + j] = half(value);
        else reinterpret_cast<float*>(out)[off + j] = value;
    }
}

extern "C" __global__ void np_norm(const float* x,
    const float* gamma, const float* beta,
    const float* bias, char* out,
    Norm p)
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = threadIdx.x & 31;
    uint32_t warp = threadIdx.x >> 5;
    __shared__ float s[8];
    np_layernorm(x, gamma, beta, bias, out, p, row, tid, lane, warp, s);
}

extern "C" __global__ void np_post(const char* x, const float* bias,
    char* out, Post p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= uint32_t(p.n)) return;
    float b = bias[i % uint32_t(p.dim)];
    if (p.op == 0) reinterpret_cast<float*>(out)[i] += reinterpret_cast<const float*>(x)[i] + b;
    else reinterpret_cast<half*>(out)[i] = half(np_gelu(float(reinterpret_cast<const half*>(x)[i]) + b));
}

extern "C" __global__ void np_to_half(const float* x, const float* bias,
    half* out, Post p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < uint32_t(p.n)) out[i] = half(x[i] + (p.op == 3 ? bias[i % uint32_t(p.dim)] : 0.f));
}

extern "C" __global__ void np_summary(const float* x, const int* ids,
    half* out, Summary p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < uint32_t(p.n)) out[i] = half(x[max(0, min(p.cls - 1, ids[i / p.dim])) * p.dim + i % p.dim]);
}

extern "C" __global__ void np_embed(const State* st, const int* ids,
    const half* table, int* seen,
    float* out, Embed p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (st->done || i >= uint32_t(p.dim)) return;
    int token = st->position < st->prefix ? ids[st->position] : st->token;
    out[i] = float(table[size_t(token) * p.dim + i]) * p.scale;
    if (i == 0) seen[token] = 1;
}

extern "C" __global__ void np_dec_norm(const State* st, const float* x,
    const float* gamma, const float* beta,
    char* out, Norm p)
{
    uint32_t tid = threadIdx.x;
    uint32_t lane = threadIdx.x & 31;
    uint32_t warp = threadIdx.x >> 5;
    if (st->done) return;
    __shared__ float s[8];
    np_layernorm(x, gamma, beta, beta, out, p, 0, tid, lane, warp, s);
}

extern "C" __global__ void np_write_kv(const State* st,
    const float* qkv, half* kv,
    Embed p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!st->done && i < uint32_t(2 * p.dim))
        kv[size_t(st->position) * (2 * p.dim) + i] = half(qkv[p.dim + i]);
}

extern "C" __global__ void np_split_attention(const State* st,
    const float* q, const half* kv,
    float* partial, Attention p)
{
    uint2 group = make_uint2(blockIdx.x, blockIdx.y);
    uint32_t tid = threadIdx.x;
    if (st->done) return;
    const int n = p.causal ? st->position + 1 : p.capacity;
    int first = int(group.x) * 128;
    if (first >= n) return;
    int valid = min(n - first, 128), h = int(group.y) * 64;
    int j = int(tid) & 7;
    // Eight lanes per key, with each lane loading eight channels.
    float4 qa = *reinterpret_cast<const float4*>(q + h + j * 8);
    float4 qb = *reinterpret_cast<const float4*>(q + h + j * 8 + 4);
    __shared__ float score[128], maxima[4], sums[4];
    for (int k = int(tid) / 8; k < 128; k += 16) {
        float dot_qk = 0.f;
        if (k < valid) {
            const half* key = kv + size_t(first + k) * (2 * p.dim) + h + j * 8;
            dot_qk = 0.125f * (tf_dot4(qa, tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(key)))
                             + tf_dot4(qb, tf_unpack_half4_u2(*reinterpret_cast<const uint2*>(key + 4))));
        }
        dot_qk += __shfl_xor_sync(0xffffffffu, dot_qk, 4);
        dot_qk += __shfl_xor_sync(0xffffffffu, dot_qk, 2);
        dot_qk += __shfl_xor_sync(0xffffffffu, dot_qk, 1);
        if (j == 0 && k < valid) score[k] = dot_qk;
    }
    __syncthreads();
    float s = int(tid) < valid ? score[tid] : -INFINITY;
    float m = tf_warp_max(s);
    if ((tid & 31) == 0) maxima[tid / 32] = m;
    __syncthreads();
    m = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    float w = __expf(s - m);
    score[tid] = w;
    float sum = tf_warp_sum(w);
    if ((tid & 31) == 0) sums[tid / 32] = sum;
    __syncthreads();

    float* out = partial + (size_t(group.y) * p.chunks + group.x) * 66;
    if (tid == 0) {
        out[64] = m;
        out[65] = sums[0] + sums[1] + sums[2] + sums[3];
    }
    // Two groups of 64 channels each sum half the chunk.
    __shared__ float second[64];
    int channel = int(tid) & 63;
    float acc = 0.f;
    int begin = tid < 64 ? 0 : 64;
    for (int k = begin; k < min(begin + 64, valid); ++k) {
        float v = float(kv[size_t(first + k) * (2 * p.dim) + p.dim + h + channel]);
        acc = fma(score[k], v, acc);
    }
    if (tid >= 64) second[channel] = acc;
    __syncthreads();
    if (tid < 64) out[tid] = acc + second[channel];
}

extern "C" __global__ void np_merge_attention(const State* st,
    const float* partial, float* out,
    Attention p)
{
    uint32_t head = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (st->done) return;
    int count = p.causal ? st->position / 128 + 1 : p.chunks;
    const float* start = partial + size_t(head) * p.chunks * 66;
    float max_score = -INFINITY, acc = 0.f, sum = 0.f;
    for (int i = 0; i < count; ++i) {
        const float* row = start + i * 66;
        float m = max(max_score, row[64]);
        float prev = __expf(max_score - m);
        float next = __expf(row[64] - m);
        acc = fma(acc, prev, next * row[tid]);
        sum = fma(sum, prev, next * row[65]);
        max_score = m;
    }
    out[head * 64 + tid] = acc / sum;
}

__device__ __forceinline__ Choice np_best(Choice a, Choice b) {
    return b.value > a.value || (b.value == a.value && b.token < a.token) ? b : a;
}

__device__ __forceinline__ Choice np_reduce(Choice local, uint32_t tid, Choice* winners) {
    float maximum = tf_warp_max(local.value);
    int token = __reduce_min_sync(0xffffffffu, local.value == maximum ? local.token : 0x7fffffff);
    if ((tid & 31) == 0) winners[tid / 32] = {maximum, token};
    __syncthreads();
    return np_best(np_best(winners[0], winners[1]), np_best(winners[2], winners[3]));
}

extern "C" __global__ void np_select(const State* st, const float* logits,
    const int* seen, Choice* out,
    Sample p)
{
    uint32_t group = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (st->done || st->inspect || st->position + 1 < st->prefix) return;
    uint32_t i = group * 128 + tid;
    Choice local{-INFINITY, 0x7fffffff};
    if (i < uint32_t(p.vocab)) {
        float x = logits[i];
        if (seen[i]) x = x < 0.f ? x * st->penalty : x / st->penalty;
        if (!isnan(x)) local = {x, int(i)};
    }
    __shared__ Choice winners[4];
    Choice best = np_reduce(local, tid, winners);
    if (tid == 0) out[group] = best;
}

extern "C" __global__ void np_advance(State* st, const Choice* choices,
    int* out, Sample p)
{
    uint32_t tid = threadIdx.x;
    if (st->done) return;
    if (st->position + 1 < st->prefix) {
        __syncthreads();
        if (tid == 0) ++st->position;
        return;
    }
    if (st->inspect) {
        __syncthreads();
        if (tid == 0) st->done = 1;
        return;
    }
    Choice local{-INFINITY, 0x7fffffff};
    for (int i = int(tid); i < (p.vocab + 127) / 128; i += 128)
        local = np_best(local, choices[i]);
    __shared__ Choice winners[4];
    Choice best = np_reduce(local, tid, winners);
    if (tid == 0) {
        int token = best.token == 0x7fffffff ? st->eos : best.token;
        if (st->force_eos && st->count + 1 == st->limit) token = st->eos;
        out[st->count++] = token;
        st->token = token;
        ++st->position;
        st->done = token == st->eos || st->count == st->limit;
    }
}

extern "C" __global__ void np_vision_prepare(const float4* x, const float4* bias,
    uint2* out, Post p)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t width = 3 * p.dim / 4;
    uint32_t row = i / width;
    if (row >= uint32_t(p.n)) return;
    uint32_t j = i % width, h = j / 20, channel = j % 20;
    float4 a = x[i], b = bias[j];
    out[(h * p.n + row) * 20 + channel] = make_uint2(
        tf_pack_f32x2_to_f16x2(a.x + b.x, a.y + b.y),
        tf_pack_f32x2_to_f16x2(a.z + b.z, a.w + b.w));
}

// The packed projection gives 16-byte aligned, consecutive K/V loads per tile.
__device__ __forceinline__ void np_stage_kv(half* keys, half* values, const half* packed,
    int first, int seq, size_t base, size_t plane)
{
    #pragma unroll
    for (int i = int(threadIdx.x) * 8; i < 32 * 80; i += 256 * 8) {
        int row = i / 80, col = i % 80;
        int idx = first + row;
        int bytes = idx < seq ? 16 : 0;
        size_t src = base + size_t(min(idx, seq - 1)) * 80 + col;
        unsigned dk = static_cast<unsigned>(__cvta_generic_to_shared(keys + row * 88 + col));
        unsigned dv = static_cast<unsigned>(__cvta_generic_to_shared(values + row * 88 + col));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;":
                     : "r"(dk), "l"(packed + src + plane), "r"(bytes));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;":
                     : "r"(dv), "l"(packed + src + 2 * plane), "r"(bytes));
    }
    asm volatile("cp.async.commit_group;");
}

// Each warp owns 16 query rows. Only the current key/value tile uses shared memory.
extern "C" __global__ void __launch_bounds__(256) np_vision_attention(
    const __half* __restrict__ QKV,
    __half* __restrict__ Out,
    VisionAttention p)
{
    int h = int(blockIdx.y);
    int q0 = p.q_begin + int(blockIdx.x) * 128;
    if (h >= p.H || q0 >= p.S) return;

    int tid    = (int)threadIdx.x; // 0..255 (8 warps)
    int warp   = tid >> 5;         // each warp owns 16 query rows
    int lane   = tid & 31;
    int grp    = lane >> 2;        // 0..7
    int t_grp  = lane & 3;         // 0..3

    int S = p.S;
    int D = p.H * 80;
    int h_off = h * 80;
    size_t base = size_t(h) * S * 80;
    size_t plane = size_t(S) * D;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    // Q is directly loaded into the MMA A fragment.
    int gq0 = q0 + warp * 16 + grp;
    int gq1 = gq0 + 8;
    uint32_t q_reg[5][4];
    #pragma unroll
    for (int kk = 0; kk < 5; ++kk) {
        int col = kk * 16 + t_grp * 2;
        const __half* first = QKV + base + size_t(gq0) * 80 + col;
        const __half* second = QKV + base + size_t(gq1) * 80 + col;
        q_reg[kk][0] = gq0 < S ? *reinterpret_cast<const uint32_t*>(first) : 0;
        q_reg[kk][2] = gq0 < S ? *reinterpret_cast<const uint32_t*>(first + 8) : 0;
        q_reg[kk][1] = gq1 < S ? *reinterpret_cast<const uint32_t*>(second) : 0;
        q_reg[kk][3] = gq1 < S ? *reinterpret_cast<const uint32_t*>(second + 8) : 0;
    }

    constexpr int K_STRIDE = 88; // +8 half padding -> 16B aligned & bank-conflict-free!
    __shared__ __align__(16) __half sK[2][32 * K_STRIDE];
    __shared__ __align__(16) __half sV[2][32 * K_STRIDE];

    float o_acc[10][4];
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int k_ld_row = lane & 7;
    int k_ld_col = ((lane >> 3) & 1) * 8;
    int v_ld_row = lane & 15;
    np_stage_kv(sK[0], sV[0], QKV, 0, S, base, plane);
    for (int k0 = 0; k0 < S; k0 += 32) {
        int slot = (k0 >> 5) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k0 + 32 < S)
            np_stage_kv(sK[slot ^ 1], sV[slot ^ 1], QKV, k0 + 32, S, base, plane);

        float s_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f; s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < 5; ++kk) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                uint32_t b0, b1;
                tf_ldmatrix_x2(b0, b1, sK[slot] + (nt * 8 + k_ld_row) * K_STRIDE + kk * 16 + k_ld_col);
                tf_mma_m16n8k16_f16_f32(
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                    q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                    b0, b1,
                    s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3]);
            }
        }

        float mb0 = -INFINITY, mb1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] *= scale_log2;
            s_acc[nt][1] *= scale_log2;
            s_acc[nt][2] *= scale_log2;
            s_acc[nt][3] *= scale_log2;
            int key = k0 + nt * 8 + t_grp * 2;
            if (key >= S) { s_acc[nt][0] = -INFINITY; s_acc[nt][2] = -INFINITY; }
            if (key + 1 >= S) { s_acc[nt][1] = -INFINITY; s_acc[nt][3] = -INFINITY; }
            mb0 = fmaxf(mb0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            mb1 = fmaxf(mb1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 1));
        mb0 = fmaxf(mb0, __shfl_xor_sync(0xffffffffu, mb0, 2));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 1));
        mb1 = fmaxf(mb1, __shfl_xor_sync(0xffffffffu, mb1, 2));

        if (k0 == 0) {
            m0 = mb0; m1 = mb1; l0 = 0.0f; l1 = 0.0f;
        } else {
            if (mb0 > m0) {
                float a0 = tf_ex2_ftz(fmaxf(m0 - mb0, -115.0f));
                #pragma unroll
                for (int j = 0; j < 10; ++j) { o_acc[j][0] *= a0; o_acc[j][1] *= a0; }
                l0 *= a0; m0 = mb0;
            }
            if (mb1 > m1) {
                float a1 = tf_ex2_ftz(fmaxf(m1 - mb1, -115.0f));
                #pragma unroll
                for (int j = 0; j < 10; ++j) { o_acc[j][2] *= a1; o_acc[j][3] *= a1; }
                l1 *= a1; m1 = mb1;
            }
        }

        float lb0 = 0.0f, lb1 = 0.0f;
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = tf_ex2_ftz(s_acc[nt][0] - m0);
            float p1 = tf_ex2_ftz(s_acc[nt][1] - m0);
            float p2 = tf_ex2_ftz(s_acc[nt][2] - m1);
            float p3 = tf_ex2_ftz(s_acc[nt][3] - m1);
            lb0 += p0 + p1; lb1 += p2 + p3;
            p_reg[nt >> 1][(nt & 1) * 2 + 0] = tf_pack_f32x2_to_f16x2(p0, p1);
            p_reg[nt >> 1][(nt & 1) * 2 + 1] = tf_pack_f32x2_to_f16x2(p2, p3);
        }
        lb0 += __shfl_xor_sync(0xffffffffu, lb0, 1); lb0 += __shfl_xor_sync(0xffffffffu, lb0, 2);
        lb1 += __shfl_xor_sync(0xffffffffu, lb1, 1); lb1 += __shfl_xor_sync(0xffffffffu, lb1, 2);
        l0 += lb0; l1 += lb1;

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int row_ld = kk * 16 + v_ld_row;
            #pragma unroll
            for (int j = 0; j < 10; ++j) {
                uint32_t vb0, vb1;
                tf_ldmatrix_x2_trans(vb0, vb1, sV[slot] + row_ld * K_STRIDE + j * 8);
                tf_mma_m16n8k16_f16_f32(
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3],
                    p_reg[kk][0], p_reg[kk][1], p_reg[kk][2], p_reg[kk][3],
                    vb0, vb1,
                    o_acc[j][0], o_acc[j][1], o_acc[j][2], o_acc[j][3]);
            }
        }
        __syncthreads();
    }

    // 3. Final row normalize in registers & direct half2 store to Out (ZERO smem!)
    float inv_l0 = 1.0f / fmaxf(l0, 1e-20f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-20f);
    if (gq0 < S) {
        size_t oo = (size_t)gq0 * D + h_off;
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            *reinterpret_cast<uint32_t*>(Out + oo + j * 8 + t_grp * 2) =
                tf_pack_f32x2_to_f16x2(o_acc[j][0] * inv_l0, o_acc[j][1] * inv_l0);
        }
    }
    if (gq1 < S) {
        size_t oo = (size_t)gq1 * D + h_off;
        #pragma unroll
        for (int j = 0; j < 10; ++j) {
            *reinterpret_cast<uint32_t*>(Out + oo + j * 8 + t_grp * 2) =
                tf_pack_f32x2_to_f16x2(o_acc[j][2] * inv_l1, o_acc[j][3] * inv_l1);
        }
    }
}

template<int Format>
__device__ __forceinline__ float np_dot8(const uint8_t* w, const uint8_t* scales,
    const float* input, size_t row, int k, int width)
{
    float4 a = *reinterpret_cast<const float4*>(input + k);
    float4 b = *reinterpret_cast<const float4*>(input + k + 4);
    size_t i = row * width + k;
    if (Format == 0) {
        auto z = tf_ld_cs_u4(w + i * 2);
        return tf_dot4(a, tf_unpack_half4_u2(make_uint2(z.x, z.y)))
             + tf_dot4(b, tf_unpack_half4_u2(make_uint2(z.z, z.w)));
    }
    auto z = *reinterpret_cast<const uint2*>(w + i);
    if (Format == 1) {
        float s = __half2float(reinterpret_cast<const half*>(scales)[i / 32]);
        return s * (tf_dot4(a, tf_q8x4_to_float4(z.x)) + tf_dot4(b, tf_q8x4_to_float4(z.y)));
    }
    uint32_t low = *reinterpret_cast<const uint32_t*>(scales + i / 2);
    return tf_dot4(a, tf_bf12x4_fixed_to_float4(z.x, low & 65535))
         + tf_dot4(b, tf_bf12x4_fixed_to_float4(z.y, low >> 16));
}

template<int Format>
__device__ __forceinline__ void np_gemv(const State* st, const float* input,
    const uint8_t* w, const uint8_t* scales, const int* ptr,
    const uint16_t* col, const half* val, const float* bias, float* out, Gemv p)
{
    if (st->done || (p.head && st->position + 1 < st->prefix)) return;
    __shared__ __align__(16) float scratch[4096];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid * 4; k < p.k; k += 512)
        *reinterpret_cast<float4*>(scratch + k) = *reinterpret_cast<const float4*>(input + k);
    __syncthreads();
    int first = int(blockIdx.x) * 16 + warp * 4;
    float accum[4] = {0.f, 0.f, 0.f, 0.f};
    if (Format == 1 && (p.k & 15) == 0) {
        for (int k = lane * 16; k < p.k; k += 512) {
            float4 x0 = *reinterpret_cast<const float4*>(scratch + k);
            float4 x1 = *reinterpret_cast<const float4*>(scratch + k + 4);
            float4 x2 = *reinterpret_cast<const float4*>(scratch + k + 8);
            float4 x3 = *reinterpret_cast<const float4*>(scratch + k + 12);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                if (first + r < p.n) accum[r] += tf_dot16_q8_g32(w, scales, first + r, p.k, k, x0, x1, x2, x3);
        }
    } else {
        for (int k = lane * 8; k < p.k; k += 256) {
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                if (first + r < p.n) accum[r] += np_dot8<Format>(w, scales, scratch, first + r, k, p.k);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = first + r;
        if (row < p.n) {
            if (Format == 2 && p.escapes)
                for (int i = ptr[row] + lane; i < ptr[row + 1]; i += 32)
                    accum[r] += __half2float(val[i]) * scratch[col[i]];
            float y = tf_warp_sum(accum[r]);
            if (lane == r) {
                if (p.bias) y += bias[row];
                if (p.op == 1) out[row] += y;
                else out[row] = p.op == 2 ? np_gelu(y) : y;
            }
        }
    }
}

#define NP_GEMV(Name, Format) \
extern "C" __global__ void __launch_bounds__(128) Name(const State* st, const float* x, \
    const uint8_t* w, const uint8_t* s, const int* ptr, const uint16_t* col, \
    const half* val, const float* bias, float* y, Gemv p) \
{ np_gemv<Format>(st, x, w, s, ptr, col, val, bias, y, p); }
NP_GEMV(np_gemv_half, 0)
NP_GEMV(np_gemv_q8, 1)
NP_GEMV(np_gemv_bf12, 2)

// ---------------------------------------------------------------------------
// Decoder steps with FP16 matrices in the layout of tf_project_tiles
// ---------------------------------------------------------------------------
extern "C" __global__ void np_retile(const unsigned* src, unsigned* dst, unsigned* tail, int n, int k, int to_tiles)
{
    tf_retile(src, dst, tail, n, k, to_tiles);
}

// The decoder's vectors are 256 to 1024 values long, by 256: a thread has the fours tid + 128 * i of them.
__device__ __forceinline__ void np_load(const float* x, int dim, float4* v)
{
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int at = int(threadIdx.x) + 128 * i;
        v[i] = at * 4 < dim ? reinterpret_cast<const float4*>(x)[at] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// LayerNorm of v over a block of 128 threads
__device__ __forceinline__ void np_normalize(float4* v, const float4* gamma, const float4* beta, int dim, float eps, float* sums)
{
    const int tid = int(threadIdx.x);
    auto total = [&](float mine, float* of) {
        mine = tf_warp_sum(mine);
        if ((tid & 31) == 0) of[tid >> 5] = mine;
        __syncthreads();
        return of[0] + of[1] + of[2] + of[3];
    };
    const float mean = total(v[0].x + v[0].y + v[0].z + v[0].w + v[1].x + v[1].y + v[1].z + v[1].w, sums) / float(dim);
    float squares = 0.f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if ((tid + 128 * i) * 4 >= dim) continue;
        v[i] = make_float4(v[i].x - mean, v[i].y - mean, v[i].z - mean, v[i].w - mean);
        squares += tf_dot4(v[i], v[i]);
    }
    const float inv = rsqrt(total(squares, sums + 4) / float(dim) + eps);
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        v[i] = make_float4(fmaf(v[i].x * inv, gamma[i].x, beta[i].x), fmaf(v[i].y * inv, gamma[i].y, beta[i].y),
                           fmaf(v[i].z * inv, gamma[i].z, beta[i].z), fmaf(v[i].w * inv, gamma[i].w, beta[i].w));
}

__device__ __forceinline__ void np_store(const float4* v, int dim, float* out)
{
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int at = int(threadIdx.x) + 128 * i;
        if (at * 4 < dim) reinterpret_cast<float4*>(out)[at] = v[i];
    }
}

extern "C" __global__ void np_step_norm(const State* st, const float* x, const float* gamma, const float* beta, float* out, Norm p)
{
    __shared__ float sums[8];
    float4 v[2], g[2], b[2];
    const int done = st->done;
    np_load(x, p.dim, v);
    np_load(gamma, p.dim, g);
    np_load(beta, p.dim, b);
    if (done) return;
    np_normalize(v, g, b, p.dim, p.eps, sums);
    np_store(v, p.dim, out);
}

// The next token's embedding, normalized
extern "C" __global__ void np_step_embed(const State* st, const int* ids, const void* table, const void* tail, const float* gamma,
    const float* beta, int* seen, float* out, Table p)
{
    __shared__ float sums[8];
    float4 v[2], g[2], b[2];
    np_load(gamma, p.dim, g);
    np_load(beta, p.dim, b);
    if (st->done) return;
    const int token = st->position < st->prefix ? ids[st->position] : st->token;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = (int(threadIdx.x) + 128 * i) * 4;
        v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (col >= p.dim) continue;
        v[i] = tf_unpack_half4_u2(make_uint2(*tf_tile_at(table, tail, p.vocab, p.dim, token, col), *tf_tile_at(table, tail, p.vocab, p.dim, token, col + 2)));
        v[i] = make_float4(v[i].x * p.scale, v[i].y * p.scale, v[i].z * p.scale, v[i].w * p.scale);
    }
    if (threadIdx.x == 0) seen[token] = 1;
    np_normalize(v, g, b, p.dim, p.eps, sums);
    np_store(v, p.dim, out);
}

// Grid (n / 16), 32 threads for every 256 of k. op 0: store, 1: add to y, 2: GELU, 3: query to y, key and value to the cache.
extern "C" __global__ void np_project(const State* st, const float* x, const uint4* w, const float* bias, float* y, half* kv, Project p)
{
    const int done = st->done, position = st->position;
    tf_project_tiles<16>(x, w, w, bias, p.op == 1 ? y : nullptr, p.n, p.k, 1, [&] { return done ? 0 : 1; }, [&](int n, int, float v) {
        if (p.op == 3 && n >= p.k) kv[size_t(position) * 2 * p.k + n - p.k] = half(v);
        else y[n] = p.op == 2 ? np_gelu(v) : v;
    });
}

// Grid (splits, heads), see tf_attend
extern "C" __global__ void __launch_bounds__(256) np_attend(const State* st, const float* q, const half* kv, float* partial,
    unsigned* arrivals, float* out, Keys p)
{
    const int split = int(blockIdx.x), head = int(blockIdx.y), begin = split * p.chunk, done = st->done;
    const int count = p.count ? p.count : st->position + 1;
    if (begin >= count) return;
    tf_attend<1, 64>(q + head * 64, p.dim, kv, kv + p.dim, [&](int t) { return size_t(begin + t) * (2 * p.dim) + head * 64; },
        min(p.chunk, count - begin), split, (count + p.chunk - 1) / p.chunk, partial + size_t(head) * p.splits * 66, arrivals + head,
        1, [&] { return done ? 0 : 1; }, 0.125f, [&](int, int d, float v) { out[head * 64 + d] = v; });
}

// Scores of 16 tokens a block, and the best of them after the penalty for tokens already seen
extern "C" __global__ void np_step_head(const State* st, const float* x, const uint4* w, const uint4* tail, const int* seen,
    float* logits, Choice* best, Project p)
{
    const int lane = int(threadIdx.x) & 31, first = int(blockIdx.x) * 16 + (lane >> 2), done = st->done, inspect = st->inspect;
    const float penalty = st->penalty;
    int again[2] = {0, 0};
    if (threadIdx.x < 32) {
        if (first < p.n) again[0] = seen[first];
        if (first + 8 < p.n) again[1] = seen[first + 8];
    }
    Choice mine{-INFINITY, 0x7fffffff};
    tf_project_tiles<16>(x, w, tail, nullptr, nullptr, p.n, p.k, 1, [&] { return done ? 0 : 1; }, [&](int n, int, float v) {
        logits[n] = v;
        if (again[n != first]) v = v < 0.f ? v * penalty : v / penalty;
        if (!isnan(v)) mine = np_best(mine, {v, n});
    });
    if (threadIdx.x >= 32 || done || inspect) return;
    const float most = tf_warp_max(mine.value);
    const int token = int(__reduce_min_sync(0xffffffffu, mine.value == most ? unsigned(mine.token) : 0x7fffffffu));
    if (lane == 0) best[blockIdx.x] = {most, token};
}

// The best of all blocks of np_step_head, block 512
extern "C" __global__ void np_step_advance(State* st, const Choice* choices, int* out, Sample p)
{
    constexpr int MOST = 9; // 72256 tokens
    const int tid = int(threadIdx.x), blocks = (p.vocab + 15) / 16;
    __shared__ Choice winners[16];
    Choice of[MOST];
    #pragma unroll
    for (int i = 0; i < MOST; ++i) of[i] = tid + 512 * i < blocks ? choices[tid + 512 * i] : Choice{-INFINITY, 0x7fffffff};
    const State now = *st;
    if (now.done) return;
    Choice mine = of[0];
    #pragma unroll
    for (int i = 1; i < MOST; ++i) mine = np_best(mine, of[i]);
    const float most = tf_warp_max(mine.value);
    const int token = int(__reduce_min_sync(0xffffffffu, mine.value == most ? unsigned(mine.token) : 0x7fffffffu));
    if ((tid & 31) == 0) winners[tid >> 5] = {most, token};
    __syncthreads();
    if (tid != 0) return;
    Choice best = winners[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) best = np_best(best, winners[i]);
    if (now.position + 1 < now.prefix) st->position = now.position + 1;
    else if (now.inspect) st->done = 1;
    else {
        const bool last = now.count + 1 == now.limit;
        const int chosen = best.token == 0x7fffffff || (now.force_eos && last) ? now.eos : best.token;
        out[now.count] = chosen;
        st->token = chosen;
        st->count = now.count + 1;
        st->position = now.position + 1;
        st->done = chosen == now.eos || last;
    }
}

struct Bf12PackParams { int N, K, esc_cap, pad0; };
struct Bf12RawEsc { int32_t row; uint16_t col, val_bits; };

__device__ __forceinline__ void np_bf12_encode(uint16_t hbits, int row, int col, uint32_t* esc_cnt,
                                               Bf12RawEsc* esc_raw, int esc_cap, uint8_t& hi, uint8_t& lo)
{
    uint32_t h32 = hbits, exp = (h32 >> 10) & 0x1Fu;
    uint32_t hr = (h32 + 3u + ((h32 >> 3) & 1u)) & ~7u;  // round mantissa to 7 bits (ties to even)
    if (exp >= 16u || ((hr >> 10) & 0x1Fu) >= 16u) {
        uint32_t slot = atomicAdd(esc_cnt, 1u);
        if ((int)slot < esc_cap) { Bf12RawEsc e; e.row = row; e.col = (uint16_t)col; e.val_bits = hbits; esc_raw[slot] = e; }
        hi = 0u; lo = 0u;
    } else {
        hi = (uint8_t)(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
        lo = (uint8_t)((hr >> 3) & 0xFu);
    }
}

extern "C" __global__ void np_pack_bf12(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ W_hi8, uint8_t* __restrict__ W_lo4,
    uint32_t* __restrict__ esc_cnt, Bf12RawEsc* __restrict__ esc_raw, Bf12PackParams p)
{
    uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int K2 = p.K >> 1;
    if (gid >= (uint64_t)p.N * (uint64_t)K2) return;
    int row = (int)(gid / (uint64_t)K2), col0 = (int)(gid - (uint64_t)row * K2) << 1;
    uint8_t hi0, lo0, hi1, lo1;
    np_bf12_encode(src[gid * 2], row, col0, esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    np_bf12_encode(src[gid * 2 + 1], row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    W_hi8[gid * 2] = hi0;
    W_hi8[gid * 2 + 1] = hi1;
    W_lo4[gid] = (uint8_t)(lo0 | (lo1 << 4));
}
