// SPDX-License-Identifier: MIT
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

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

inline float np_gelu(float x) {
    // Evaluate the erf form with the same polynomial as the shared decoder.
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float tail = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                     + t * (-1.453152027f + t * 1.061405429f)))) * exp(-z * z);
    return 0.5f * x * (x >= 0.0f ? 2.0f - tail : tail);
}

kernel void np_patches(device const float* image [[buffer(0)]],
    device half* out [[buffer(1)]], constant Patch& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    int area = p.size * p.size, k = 3 * area, row = int(i) / k;
    if (row >= p.columns * (p.height / p.size)) return;
    int j = int(i) % k;
    int x = (row % p.columns) * p.size + j % p.size;
    int y = (row / p.columns) * p.size + (j % area) / p.size;
    out[i] = half(image[((j / area) * p.height + y) * p.width + x]);
}

kernel void np_assemble(device const float* patches [[buffer(0)]],
    device const float* cls [[buffer(1)]], device const float* pos [[buffer(2)]],
    device float* out [[buffer(3)]], constant Assemble& p [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    uint skip = uint(p.cls * p.dim);
    if (i < skip) out[i] = cls[i];
    else if (i < uint(p.n * p.dim) + skip) out[i] = patches[i - skip] + pos[i - skip];
}

inline void np_layernorm(device const float* x, device const float* gamma, device const float* beta,
    device const float* bias, device char* out, constant Norm& p, uint row,
    uint tid, uint lane, uint warp, threadgroup float* sums)
{
    size_t off = size_t(row) * p.dim;
    float sum = 0.f;
    for (uint j = tid; j < uint(p.dim); j += 128)
        sum += x[off + j] + (p.add_bias ? bias[j] : 0.f);
    sum = simd_sum(sum);
    if (lane == 0) sums[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (sums[0] + sums[1] + sums[2] + sums[3]) / float(p.dim);
    float m2 = 0.f;
    for (uint j = tid; j < uint(p.dim); j += 128) {
        float a = x[off + j] + (p.add_bias ? bias[j] : 0.f) - mean;
        m2 = fma(a, a, m2);
    }
    m2 = simd_sum(m2);
    // Keep both reductions live until every thread has consumed the mean.
    if (lane == 0) sums[4 + warp] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    float inv = rsqrt((sums[4] + sums[5] + sums[6] + sums[7]) / float(p.dim) + p.eps);
    for (uint j = tid; j < uint(p.dim); j += 128) {
        float a = x[off + j] + (p.add_bias ? bias[j] : 0.f) - mean;
        float value = fma(a * inv, gamma[j], beta[j]);
        if (p.out_half) reinterpret_cast<device half*>(out)[off + j] = half(value);
        else reinterpret_cast<device float*>(out)[off + j] = value;
    }
}

kernel void np_norm(device const float* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]], device const float* beta [[buffer(2)]],
    device const float* bias [[buffer(3)]], device char* out [[buffer(4)]],
    constant Norm& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s[8];
    np_layernorm(x, gamma, beta, bias, out, p, row, tid, lane, warp, s);
}

kernel void np_post(device const char* x [[buffer(0)]], device const float* bias [[buffer(1)]],
    device char* out [[buffer(2)]], constant Post& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= uint(p.n)) return;
    float b = bias[i % uint(p.dim)];
    if (p.op == 0) reinterpret_cast<device float*>(out)[i] += reinterpret_cast<device const float*>(x)[i] + b;
    else reinterpret_cast<device half*>(out)[i] = half(np_gelu(float(reinterpret_cast<device const half*>(x)[i]) + b));
}

kernel void np_to_half(device const float* x [[buffer(0)]], device const float* bias [[buffer(1)]],
    device half* out [[buffer(2)]], constant Post& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < uint(p.n)) out[i] = half(x[i] + (p.op == 3 ? bias[i % uint(p.dim)] : 0.f));
}

kernel void np_summary(device const float* x [[buffer(0)]], device const int* ids [[buffer(1)]],
    device half* out [[buffer(2)]], constant Summary& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < uint(p.n)) out[i] = half(x[clamp(ids[i / p.dim], 0, p.cls - 1) * p.dim + i % p.dim]);
}

kernel void np_embed(device const State* st [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const half* table [[buffer(2)]], device int* seen [[buffer(3)]],
    device float* out [[buffer(4)]], constant Embed& p [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (st->done || i >= uint(p.dim)) return;
    int token = st->position < st->prefix ? ids[st->position] : st->token;
    out[i] = float(table[size_t(token) * p.dim + i]) * p.scale;
    if (i == 0) seen[token] = 1;
}

kernel void np_dec_norm(device const State* st [[buffer(0)]], device const float* x [[buffer(1)]],
    device const float* gamma [[buffer(2)]], device const float* beta [[buffer(3)]],
    device char* out [[buffer(4)]], constant Norm& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]])
{
    if (st->done) return;
    threadgroup float s[8];
    np_layernorm(x, gamma, beta, beta, out, p, 0, tid, lane, warp, s);
}

kernel void np_write_kv(device const State* st [[buffer(0)]],
    device const float* qkv [[buffer(1)]], device half* kv [[buffer(2)]],
    constant Embed& p [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if (!st->done && i < uint(2 * p.dim))
        kv[size_t(st->position) * (2 * p.dim) + i] = half(qkv[p.dim + i]);
}

kernel void np_split_attention(device const State* st [[buffer(0)]],
    device const float* q [[buffer(1)]], device const half* kv [[buffer(2)]],
    device float* partial [[buffer(3)]], constant Attention& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]])
{
    if (st->done) return;
    const int n = p.causal ? st->position + 1 : p.capacity;
    int first = int(group.x) * 128;
    if (first >= n) return;
    int valid = min(n - first, 128), h = int(group.y) * 64;
    int j = int(tid) & 7;
    // Eight lanes per key, with each lane loading eight channels.
    float4 qa = *reinterpret_cast<device const float4*>(q + h + j * 8) * 0.125f;
    float4 qb = *reinterpret_cast<device const float4*>(q + h + j * 8 + 4) * 0.125f;
    threadgroup float score[128], maxima[4], sums[4];
    for (int k = int(tid) / 8; k < 128; k += 16) {
        float dot_qk = 0.f;
        if (k < valid) {
            device const half* key = kv + size_t(first + k) * (2 * p.dim) + h + j * 8;
            dot_qk = dot(qa, float4(*reinterpret_cast<device const half4*>(key)))
                   + dot(qb, float4(*reinterpret_cast<device const half4*>(key + 4)));
        }
        dot_qk += simd_shuffle_xor(dot_qk, 4);
        dot_qk += simd_shuffle_xor(dot_qk, 2);
        dot_qk += simd_shuffle_xor(dot_qk, 1);
        if (j == 0 && k < valid) score[k] = dot_qk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = int(tid) < valid ? score[tid] : -INFINITY;
    float m = simd_max(s);
    if ((tid & 31) == 0) maxima[tid / 32] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    float w = exp(s - m);
    score[tid] = w;
    float sum = simd_sum(w);
    if ((tid & 31) == 0) sums[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out = partial + (size_t(group.y) * p.chunks + group.x) * 66;
    if (tid == 0) {
        out[64] = m;
        out[65] = sums[0] + sums[1] + sums[2] + sums[3];
    }
    // Two groups of 64 channels each sum half the chunk.
    threadgroup float second[64];
    int channel = int(tid) & 63;
    float acc = 0.f;
    int begin = tid < 64 ? 0 : 64;
    for (int k = begin; k < min(begin + 64, valid); ++k) {
        float v = float(kv[size_t(first + k) * (2 * p.dim) + p.dim + h + channel]);
        acc = fma(score[k], v, acc);
    }
    if (tid >= 64) second[channel] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) out[tid] = acc + second[channel];
}

kernel void np_merge_attention(device const State* st [[buffer(0)]],
    device const float* partial [[buffer(1)]], device float* out [[buffer(2)]],
    constant Attention& p [[buffer(3)]], uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (st->done) return;
    int count = p.causal ? st->position / 128 + 1 : p.chunks;
    device const float* start = partial + size_t(head) * p.chunks * 66;
    float max_score = -INFINITY, acc = 0.f, sum = 0.f;
    for (int i = 0; i < count; ++i) {
        device const float* row = start + i * 66;
        float m = max(max_score, row[64]);
        float prev = exp(max_score - m);
        float next = exp(row[64] - m);
        acc = fma(acc, prev, next * row[tid]);
        sum = fma(sum, prev, next * row[65]);
        max_score = m;
    }
    out[head * 64 + tid] = acc / sum;
}

inline Choice np_best(Choice a, Choice b) {
    return b.value > a.value || (b.value == a.value && b.token < a.token) ? b : a;
}

inline Choice np_reduce(Choice local, uint tid, threadgroup Choice* winners) {
    float maximum = simd_max(local.value);
    int token = simd_min(local.value == maximum ? local.token : INT_MAX);
    if ((tid & 31) == 0) winners[tid / 32] = {maximum, token};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return np_best(np_best(winners[0], winners[1]), np_best(winners[2], winners[3]));
}

kernel void np_select(device const State* st [[buffer(0)]], device const float* logits [[buffer(1)]],
    device const int* seen [[buffer(2)]], device Choice* out [[buffer(3)]],
    constant Sample& p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (st->done || st->inspect || st->position + 1 < st->prefix) return;
    uint i = group * 128 + tid;
    Choice local{-INFINITY, INT_MAX};
    if (i < uint(p.vocab)) {
        float x = logits[i];
        if (seen[i]) x = x < 0.f ? x * st->penalty : x / st->penalty;
        if (!isnan(x)) local = {x, int(i)};
    }
    threadgroup Choice winners[4];
    Choice best = np_reduce(local, tid, winners);
    if (tid == 0) out[group] = best;
}

kernel void np_advance(device State* st [[buffer(0)]], device const Choice* choices [[buffer(1)]],
    device int* out [[buffer(2)]], constant Sample& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (st->done) return;
    if (st->position + 1 < st->prefix) {
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) ++st->position;
        return;
    }
    if (st->inspect) {
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) st->done = 1;
        return;
    }
    Choice local{-INFINITY, INT_MAX};
    for (int i = int(tid); i < (p.vocab + 127) / 128; i += 128)
        local = np_best(local, choices[i]);
    threadgroup Choice winners[4];
    Choice best = np_reduce(local, tid, winners);
    if (tid == 0) {
        int token = best.token == INT_MAX ? st->eos : best.token;
        if (st->force_eos && st->count + 1 == st->limit) token = st->eos;
        out[st->count++] = token;
        st->token = token;
        ++st->position;
        st->done = token == st->eos || st->count == st->limit;
    }
}

inline float4 np_unpack_bf12(uint high, ushort low) {
    ushort4 h = ushort4(as_type<uchar4>(high));
    ushort4 l = ushort4(low & 15, (low >> 4) & 15, (low >> 8) & 15, low >> 12);
    return float4(as_type<half4>(((h & 128u) << 8) | ((h & 127u) << 7) | (l << 3)));
}

template<int Format>
inline float np_dot8(device const uchar* w, device const uchar* scales,
    threadgroup const float* input, size_t row, int k, int width)
{
    float4 a = *reinterpret_cast<threadgroup const float4*>(input + k);
    float4 b = *reinterpret_cast<threadgroup const float4*>(input + k + 4);
    size_t i = row * width + k;
    if (Format == 0) {
        auto z = *reinterpret_cast<device const uint4*>(w + i * 2);
        return dot(a, float4(as_type<half4>(z.xy))) + dot(b, float4(as_type<half4>(z.zw)));
    }
    auto z = *reinterpret_cast<device const uint2*>(w + i);
    if (Format == 1) {
        float s = float(reinterpret_cast<device const half*>(scales)[i / 32]);
        return s * (dot(a, float4(as_type<char4>(z.x))) + dot(b, float4(as_type<char4>(z.y))));
    }
    uint low = *reinterpret_cast<device const uint*>(scales + i / 2);
    return dot(a, np_unpack_bf12(z.x, ushort(low))) + dot(b, np_unpack_bf12(z.y, ushort(low >> 16)));
}

template<int Format>
inline void np_gemv(device const State* st, device const float* input,
    device const uchar* w, device const uchar* scales, device const int* ptr,
    device const ushort* col, device const half* val, device const float* bias,
    device float* out, constant Gemv& p, uint group, uint tid, uint lane, uint warp,
    threadgroup float* scratch)
{
    if (st->done || (p.head && st->position + 1 < st->prefix)) return;
    for (uint k = tid * 4; k < uint(p.k); k += 512)
        *reinterpret_cast<threadgroup float4*>(scratch + k) = *reinterpret_cast<device const float4*>(input + k);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint first = group * 16 + warp * 4;
    float accum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = int(lane) * 8; k < p.k; k += 256) {
        #pragma unroll
        for (uint r = 0; r < 4; ++r)
            if (first + r < uint(p.n)) accum[r] += np_dot8<Format>(w, scales, scratch, first + r, k, p.k);
    }
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        uint row = first + r;
        if (row >= uint(p.n)) break;
        if (Format == 2 && p.escapes)
            for (int i = ptr[row] + int(lane); i < ptr[row + 1]; i += 32)
                accum[r] += float(val[i]) * scratch[col[i]];
        float y = simd_sum(accum[r]);
        if (lane == r) {
            if (p.bias) y += bias[row];
            if (p.op == 1) out[row] += y;
            else out[row] = p.op == 2 ? np_gelu(y) : y;
        }
    }
}

#define NP_GEMV(Name, Format) \
kernel void Name(device const State* st [[buffer(0)]], device const float* x [[buffer(1)]], \
    device const uchar* w [[buffer(2)]], device const uchar* s [[buffer(3)]], \
    device const int* ptr [[buffer(4)]], device const ushort* col [[buffer(5)]], \
    device const half* val [[buffer(6)]], device const float* bias [[buffer(7)]], \
    device float* y [[buffer(8)]], constant Gemv& p [[buffer(9)]], \
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup float scratch[4096]; \
    np_gemv<Format>(st, x, w, s, ptr, col, val, bias, y, p, group, tid, lane, warp, scratch); \
}
NP_GEMV(np_gemv_half, 0)
NP_GEMV(np_gemv_q8, 1)
NP_GEMV(np_gemv_bf12, 2)

// Bias and transpose each projection once. The attention CTAs can then read
// complete key/value tiles as contiguous 16-byte vectors.
kernel void np_vision_prepare(device const float4* x [[buffer(0)]],
    device const float4* bias [[buffer(1)]], device half4* out [[buffer(2)]],
    constant Post& p [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    uint width = uint(3 * p.dim / 4);
    uint row = i / width;
    if (row >= uint(p.n)) return;
    uint j = i % width;
    uint h = j / 20, channel = j % 20;
    out[(h * p.n + row) * 20 + channel] = half4(x[i] + bias[j]);
}

// Dh=80 tiled online softmax, adapted from the shared vision engine.
kernel void np_vision_attention(
    device const half* QKV [[buffer(0)]],       // [3, H, S, 80]
    device half* Out [[buffer(1)]],             // [B * S, D]
    constant VisionAttention& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]], // x = q_blk [0..ceil(S/32)), y = head [0..H), z = batch [0..B)
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int h = int(tgid.y);
    int q0 = p.q_begin + int(tgid.x) * 32;
    if (h >= p.H || q0 >= p.S) return;

    int S = p.S;
    int D = p.H * 80;
    int h_off = h * 80;

    constexpr int K_STRIDE = 80;
    alignas(16) threadgroup half sK[32 * K_STRIDE];      // 5,120 B (also stages Q)
    alignas(16) threadgroup half sV[32 * K_STRIDE];      // 5,120 B
    threadgroup float sS[4 * 8 * 32];         // 4,096 B (myP overlays lower 2,048 B -> 15,360 B < 16 KB!)
    threadgroup float sDiag[4 * 64];          // 1,024 B

    sDiag[tid]       = 0.0f;
    sDiag[tid + 128] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;
    size_t base = size_t(h) * S * 80;
    size_t plane = size_t(S) * D;

    for (int i = int(tid) * 8; i < 32 * 80; i += 128 * 8) {
        int row = q0 + i / 80, col = i % 80;
        uint4 q = row < S ? *(device const uint4*)(QKV + base + size_t(row) * 80 + col) : uint4(0);
        *(threadgroup uint4*)(sK + i) = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 q_reg[10];
    int sg_q_off = int(sgid) * 8;
    _Pragma("unroll")
    for (int kk = 0; kk < 10; ++kk) {
        simdgroup_load(q_reg[kk], sK + sg_q_off * K_STRIDE + kk * 8, K_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* myS    = sS + sgid * 256;
    threadgroup half*  myP    = (threadgroup half*)myS;
    threadgroup float* myDiag = sDiag + sgid * 64;

    simdgroup_float8x8 o_acc[10];
    _Pragma("unroll")
    for (int j = 0; j < 10; ++j) {
        o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_i[8], l_i[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) {
        m_i[r] = -INFINITY;
        l_i[r] = 0.0f;
    }

    // 2. Compact single-loop FlashAttention-2 with mask-free fast-path K/V load,
    //    in-place myP-on-myS (15 KB < 16 KB!), zero-init s_acc, and
    //    compile-time-unrolled conditional myDiag writes (zero spill + zero writes when !any_rescale!)
    for (int k0 = 0; k0 < S; k0 += 32) {
        bool full_tile = k0 + 32 <= S;
        for (int i = int(tid) * 8; i < 32 * 80; i += 128 * 8) {
            int gk = k0 + i / 80, col = i % 80;
            uint4 key(0), value(0);
            if (full_tile || gk < S) {
                size_t off = base + size_t(gk) * 80 + col;
                key = *(device const uint4*)(QKV + off + plane);
                value = *(device const uint4*)(QKV + off + 2 * plane);
            }
            *(threadgroup uint4*)(sK + i) = key;
            *(threadgroup uint4*)(sV + i) = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2a. Score GEMM: [8 x 80] * [80 x 32] -> [8 x 32] (zero-init avoided on kk=0!)
        simdgroup_float8x8 s_acc[4];
        {
            simdgroup_half8x8 kb[4];
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) simdgroup_load(kb[n], sK + (n * 8) * K_STRIDE, K_STRIDE, 0, true);
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) simdgroup_multiply(s_acc[n], q_reg[0], kb[n]);
        }
        _Pragma("unroll")
        for (int kk = 1; kk < 10; ++kk) {
            simdgroup_half8x8 kb[4];
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) simdgroup_load(kb[n], sK + (n * 8) * K_STRIDE + kk * 8, K_STRIDE, 0, true);
            _Pragma("unroll")
            for (int n = 0; n < 4; ++n) simdgroup_multiply_accumulate(s_acc[n], q_reg[kk], kb[n], s_acc[n]);
        }
        _Pragma("unroll")
        for (int n = 0; n < 4; ++n) simdgroup_store(s_acc[n], myS + n * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Online Softmax across 8 query rows using hardware fast::exp2()!
        float rescale_r[8];
        bool valid_k = full_tile || (k0 + int(lane) < S);
        bool any_rescale = false;
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) {
            float val = valid_k ? myS[r * 32 + lane] * scale_log2 : -INFINITY;
            float m_blk = simd_max(val);
            float m_old = m_i[r];
            float m_new = max(m_old, m_blk);
            float alpha = 1.0f;
            if (m_old == -INFINITY) {
                alpha = 0.0f;
            } else if (m_new > m_old) {
                alpha = fast::exp2(clamp(m_old - m_new, -115.0f, 0.0f));
                any_rescale = true;
            }
            float prob = (valid_k && m_new > -INFINITY) ? fast::exp2(clamp(val - m_new, -115.0f, 0.0f)) : 0.0f;
            l_i[r] = fma(l_i[r], alpha, simd_sum(prob));
            m_i[r] = m_new;
            rescale_r[r] = alpha;
            myP[r * 32 + lane] = half(prob);
        }
        if (any_rescale && lane == 0) {
            _Pragma("unroll")
            for (int r = 0; r < 8; ++r) myDiag[r * 9] = rescale_r[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale) {
            simdgroup_float8x8 diag_mat;
            simdgroup_load(diag_mat, myDiag, 8);
            _Pragma("unroll")
            for (int j = 0; j < 10; ++j) simdgroup_multiply(o_acc[j], diag_mat, o_acc[j]);
        }

        // 2d. P * V GEMM directly into register-resident o_acc[0..7]
        simdgroup_half8x8 p_reg[4];
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) simdgroup_load(p_reg[kk], myP + kk * 8, 32);
        _Pragma("unroll")
        for (int kk = 0; kk < 4; ++kk) {
            simdgroup_half8x8 vb[10];
            _Pragma("unroll")
            for (int j = 0; j < 10; ++j) simdgroup_load(vb[j], sV + (kk * 8) * K_STRIDE + j * 8, K_STRIDE);
            _Pragma("unroll")
            for (int j = 0; j < 10; ++j) simdgroup_multiply_accumulate(o_acc[j], p_reg[kk], vb[j], o_acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Final row normalize in registers via diag(1/l_i) and write Out (zero spill!)
    if (lane == 0) {
        _Pragma("unroll")
        for (int r = 0; r < 8; ++r) myDiag[r * 9] = 1.0f / max(l_i[r], 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, myDiag, 8);
    _Pragma("unroll")
    for (int j = 0; j < 10; ++j) {
        simdgroup_multiply(o_acc[j], inv_diag, o_acc[j]);
    }

    for (int half_idx = 0; half_idx < 3; ++half_idx) {
        _Pragma("unroll")
        for (int j = 0; j < 4; ++j) {
            if (half_idx * 4 + j < 10) simdgroup_store(o_acc[half_idx * 4 + j], myS + j * 8, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int q_row = q0 + sg_q_off + r;
            if (q_row >= S || half_idx * 32 + int(lane) >= 80) continue;
            Out[(size_t)q_row * D + h_off + half_idx * 32 + int(lane)] = half(myS[r * 32 + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NPBf12PackParams { int N, K, esc_cap, pad0; };
struct NPBf12RawEsc { int row; ushort col; ushort val_bits; };

inline void np_bf12_encode(ushort hbits, int row, int col, device atomic_uint* esc_cnt,
                           device NPBf12RawEsc* esc_raw, int esc_cap, thread uchar& hi, thread uchar& lo) {
    uint h32 = uint(hbits);
    uint e = (h32 >> 10) & 0x1Fu;
    uint hr = (h32 + 3u + ((h32 >> 3) & 1u)) & ~7u;   // round-to-nearest-even to 7 mantissa bits
    uint hre = (hr >> 10) & 0x1Fu;
    if (e >= 16u || hre >= 16u) {                    // |w| >= 2: exact FP16 escape
        uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
        if (int(slot) < esc_cap) esc_raw[slot] = { row, ushort(col), hbits };
        hi = 0u; lo = 0u;
    } else {
        hi = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
        lo = uchar((hr >> 3) & 0xFu);
    }
}

kernel void np_pack_bf12(
    device const ushort* src [[buffer(0)]],
    device uchar* W_hi8 [[buffer(1)]],
    device uchar* W_lo4 [[buffer(2)]],
    device atomic_uint* esc_cnt [[buffer(3)]],
    device NPBf12RawEsc* esc_raw [[buffer(4)]],
    constant NPBf12PackParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    if (gid >= uint(p.N) * uint(K2)) return;
    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);
    uchar hi0, lo0, hi1, lo1;
    np_bf12_encode(w.x, row, col0, esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    np_bf12_encode(w.y, row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    W_hi8[(size_t)gid * 2 + 0] = hi0;
    W_hi8[(size_t)gid * 2 + 1] = hi1;
    W_lo4[gid] = uchar(lo0 | (lo1 << 4));
}
