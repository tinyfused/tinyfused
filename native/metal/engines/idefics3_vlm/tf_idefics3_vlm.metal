// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Idefics3 VLM kernels (tf_idefics3_vlm.metal)
// Compiled together with tf_metal_common.metal and the vit engine's tf_vit.metal, whose
// SigLIP kernels (patch extraction, FlashAttention-2 Dh=64, fused residual+LN, GELU-tanh)
// run the vision tower unchanged. This file adds the parts Idefics3 needs on top:
//
//   1. 4x4 pixel-shuffle gather feeding the modality projection GEMM.
//   2. Llama text decoder prefill: embedding/image-row gather, RMSNorm -> FP16, NeoX RoPE
//      with in-place KV-cache write, causal GQA FlashAttention-2 (Dh=64, simdgroup_matrix,
//      < 16 KB threadgroup memory, zero-filled tail rows), SwiGLU (stored x1/8 for FP16 range).
//   3. Zero-sync decode step: fused RMSNorm + GEMV (FP16 / Q8_g32 / BF12 2-plane + CSR
//      escapes) with store / residual-add / SwiGLU epilogues, split-K GQA attention over the
//      KV cache + merge, and a single-threadgroup sampler (greedy, temperature, top-k, top-p).
//
// Every kernel takes sizes from its params; all row lengths are multiples of 32 (D=576 is
// 18*32, not a multiple of 128), and every vector loop bounds-checks k < K.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define I3_MAX_K      1536   // largest decode GEMV reduction length (FFN)
#define I3_ATTN_CHUNK 128    // keys per decode-attention threadgroup
#define I3_MAX_EOS    4
#define I3_SAMPLER_TG 1024
#define I3_DONE_NO_TOKEN 2

constant int  I3_FMT  [[function_constant(40)]]; // 0 = FP16, 1 = Q8_g32, 2 = BF12
constant int  I3_EPI  [[function_constant(41)]]; // 0 = store, 1 = add into y, 2 = SwiGLU pair
constant bool I3_NORM [[function_constant(42)]]; // fused RMSNorm prologue on x

// Must match I3State in tf_idefics3_vlm_engine.mm byte-for-byte.
struct I3State {
    int pos;          // position of the last fed token; the sampler advances it
    int step;         // tokens emitted so far
    int max_steps;
    int done;
    int cur_tok;
    int max_pos;      // KV-cache capacity in positions
    int n_eos;
    int eos[I3_MAX_EOS];
    int do_sample;
    int top_k;
    float temperature;
    float top_p;
    uint seed_lo;
    uint seed_hi;
    float rms_eps;
};

inline float i3_silu(float x) {
    float e = exp(-fabs(x));
    return x * ((x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e)));
}

// =========================================================================
// 1. Vision -> text connector: 4x4 pixel shuffle (HF Idefics3Connector.pixel_shuffle)
//    out[t = h2*G2 + w2][(i*s + j)*C + c] = x[(h2*s + i)*G + (w2*s + j)][c]
// =========================================================================
struct I3ShuffleParams { int n_tiles, G, s, C; };

kernel void i3_pixel_shuffle_f16(
    device const half* x [[buffer(0)]],     // [n_tiles * G*G, C]
    device half* out [[buffer(1)]],         // [n_tiles * (G/s)^2, s*s*C]
    constant I3ShuffleParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])  // x = c4 in [0, s*s*C/4), y = out row
{
    int G2 = p.G / p.s;
    int seq = G2 * G2;
    int row = int(gid.y);
    int f = int(gid.x) * 4;
    int F = p.s * p.s * p.C;
    if (row >= p.n_tiles * seq || f >= F) return;
    int tile = row / seq;
    int t = row - tile * seq;
    int h2 = t / G2, w2 = t - h2 * G2;
    int blk = f / p.C, c = f - blk * p.C;
    int i = blk / p.s, j = blk - i * p.s;
    int src = (tile * p.G * p.G) + (h2 * p.s + i) * p.G + (w2 * p.s + j);
    *(device half4*)(out + (size_t)row * F + f) = *(device const half4*)(x + (size_t)src * p.C + c);
}

// Widen FP16 rows to FP32 (vision post-LN readback).
kernel void i3_f16_to_f32(
    device const half* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) < n) y[gid] = float(x[gid]);
}

// =========================================================================
// 2. Text prefill
// =========================================================================
struct I3RowsParams { int T, D, n_img, vocab; };

// res[t] = src[t] >= 0 ? embed[src[t]] : img[-1 - src[t]]   (FP32 residual stream)
kernel void i3_embed_rows(
    device const int* src [[buffer(0)]],
    device const half* embed [[buffer(1)]],   // [V, D]
    device const float* img [[buffer(2)]],    // [n_img, D]
    device float* res [[buffer(3)]],          // [T, D]
    constant I3RowsParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])    // x = d4, y = t
{
    int d = int(gid.x) * 4, t = int(gid.y);
    if (d >= p.D || t >= p.T) return;
    int s = src[t];
    float4 v;
    if (s >= 0) {
        v = (s < p.vocab) ? float4(*(device const half4*)(embed + (size_t)s * p.D + d)) : float4(0.0f);
    } else {
        int r = -1 - s;
        v = (r < p.n_img) ? *(device const float4*)(img + (size_t)r * p.D + d) : float4(0.0f);
    }
    *(device float4*)(res + (size_t)t * p.D + d) = v;
}

struct I3NormParams { int M, D; float eps; };

// y = x * rsqrt(mean(x^2) + eps) * w   (Llama RMSNorm, FP32 in -> FP16 out), 1 TG / row
kernel void i3_rmsnorm_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant I3NormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (int(row) >= p.M) return;
    device const float4* x4 = (device const float4*)(x + (size_t)row * p.D);
    int D4 = p.D >> 2;
    float sq = 0.0f;
    for (int i = int(tid); i < D4; i += int(tpg)) sq += dot(x4[i], x4[i]);
    threadgroup float s_sq[32];
    sq = simd_sum(sq);
    if (lane == 0) s_sq[sgid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint j = 0; j < (tpg + 31) / 32; ++j) tot += s_sq[j];
    float inv = rsqrt(tot / float(p.D) + p.eps);
    device half4* y4 = (device half4*)(y + (size_t)row * p.D);
    device const float4* w4 = (device const float4*)w;
    for (int i = int(tid); i < D4; i += int(tpg)) y4[i] = half4(x4[i] * inv * w4[i]);
}

struct I3RopeParams { int T, pos0, H, KVH, max_pos, layer_off; };

// qkv [T, (H + 2*KVH) * 64] FP16 -> q [T, H*64] FP16 (rotated), K/V cache [KVH][max_pos][64] FP16
kernel void i3_rope_kv_prefill(
    device const half* qkv [[buffer(0)]],
    device const float2* rope [[buffer(1)]],  // [max_rope_pos, 32] (cos, sin)
    device half* q_out [[buffer(2)]],
    device half* kcache [[buffer(3)]],        // layer base already applied via offset
    device half* vcache [[buffer(4)]],
    constant I3RopeParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])    // x = i [0,32), y = head [0, H + 2*KVH), z = t
{
    int i = int(gid.x), hh = int(gid.y), t = int(gid.z);
    int NH = p.H + 2 * p.KVH;
    if (i >= 32 || hh >= NH || t >= p.T) return;
    int pos = p.pos0 + t;
    device const half* src = qkv + (size_t)t * NH * 64 + hh * 64;
    float x1 = float(src[i]), x2 = float(src[i + 32]);
    if (hh >= p.H + p.KVH) {
        int g = hh - p.H - p.KVH;
        device half* dst = vcache + ((size_t)g * p.max_pos + pos) * 64;
        dst[i] = half(x1);
        dst[i + 32] = half(x2);
        return;
    }
    float2 cs = rope[pos * 32 + i];
    float o1 = x1 * cs.x - x2 * cs.y;
    float o2 = x2 * cs.x + x1 * cs.y;
    if (hh < p.H) {
        device half* dst = q_out + (size_t)t * p.H * 64 + hh * 64;
        dst[i] = half(o1);
        dst[i + 32] = half(o2);
    } else {
        int g = hh - p.H;
        device half* dst = kcache + ((size_t)g * p.max_pos + pos) * 64;
        dst[i] = half(o1);
        dst[i + 32] = half(o2);
    }
}

struct I3ActParams { int M, F; float out_scale; };

// act[m, j] = silu(gu[m, j]) * gu[m, F + j] * out_scale   (FP16 in/out, FP32 math)
kernel void i3_swiglu_f16(
    device const half* gu [[buffer(0)]],
    device half* act [[buffer(1)]],
    constant I3ActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])  // x = j4, y = m
{
    int j = int(gid.x) * 4, m = int(gid.y);
    if (j >= p.F || m >= p.M) return;
    device const half* row = gu + (size_t)m * 2 * p.F;
    float4 g = float4(*(device const half4*)(row + j));
    float4 u = float4(*(device const half4*)(row + p.F + j));
    float4 a = float4(i3_silu(g.x), i3_silu(g.y), i3_silu(g.z), i3_silu(g.w)) * u * p.out_scale;
    *(device half4*)(act + (size_t)m * p.F + j) = half4(a);
}

// =========================================================================
// 3. Decode step (one token, all state on the GPU)
// =========================================================================
kernel void i3_dec_embed(
    device const I3State* st [[buffer(0)]],
    device const half* embed [[buffer(1)]],
    device float* res [[buffer(2)]],
    constant int& D [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (st->done || int(gid) >= D) return;
    res[gid] = float(embed[(size_t)st->cur_tok * D + gid]);
}

struct I3GemvParams { int N, K, n_esc, pad; };

inline float4 i3_unpack_bf12_x4(uint hi4, ushort lo16) {
    ushort4 hb = ushort4(as_type<uchar4>(hi4));
    ushort4 nib = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((hb & 0x80u) << 8) | ((hb & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

// Dot of one weight row with xs[k .. k+7] (8 weights / lane / iteration).
inline float i3_row_dot8(device const uchar* W0, device const uchar* W1, int row, int K, int k,
                         threadgroup const float* xs) {
    float4 xlo = *(threadgroup const float4*)(xs + k);
    float4 xhi = *(threadgroup const float4*)(xs + k + 4);
    if (I3_FMT == 0) {
        uint4 u = *(device const uint4*)(W0 + ((size_t)row * K + k) * 2);
        return dot(float4(as_type<half4>(u.xy)), xlo) + dot(float4(as_type<half4>(u.zw)), xhi);
    } else if (I3_FMT == 1) {
        uint2 u = *(device const uint2*)(W0 + (size_t)row * K + k);
        float s = float(*(device const half*)(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        return s * (dot(float4(as_type<char4>(u.x)), xlo) + dot(float4(as_type<char4>(u.y)), xhi));
    } else {
        uint2 hi = *(device const uint2*)(W0 + (size_t)row * K + k);
        uint lo = *(device const uint*)(W1 + (((size_t)row * K + k) >> 1));
        return dot(i3_unpack_bf12_x4(hi.x, ushort(lo & 0xFFFFu)), xlo)
             + dot(i3_unpack_bf12_x4(hi.y, ushort(lo >> 16)), xhi);
    }
}

inline float i3_row_escapes(device const int* ep, device const ushort* ec, device const half* ev,
                            int row, uint lane, threadgroup const float* xs) {
    float acc = 0.0f;
    for (int e = ep[row] + int(lane); e < ep[row + 1]; e += 32) acc += float(ev[e]) * xs[ec[e]];
    return acc;
}

// y[N] (=|+=) W[N(,2N), K] @ norm?(x)[K]. 4 simdgroups x 4 outputs (16 outputs / TG).
// I3_EPI == 2 computes rows j (gate) and N + j (up) and stores silu(gate) * up.
kernel void i3_dec_gemv(
    device const I3State* st [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device const uchar* W0 [[buffer(3)]],
    device const uchar* W1 [[buffer(4)]],
    device const int* esc_ptr [[buffer(5)]],
    device const ushort* esc_col [[buffer(6)]],
    device const half* esc_val [[buffer(7)]],
    device float* y [[buffer(8)]],
    constant I3GemvParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int K = p.K;
    threadgroup float xs[I3_MAX_K];
    threadgroup float s_sq[4];
    float sq = 0.0f;
    for (int k = int(tid) * 4; k < K; k += 512) {
        float4 v = *(device const float4*)(x + k);
        *(threadgroup float4*)(xs + k) = v;
        sq += dot(v, v);
    }
    if (I3_NORM) {
        sq = simd_sum(sq);
        if (lane == 0) s_sq[sgid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / float(K) + st->rms_eps);
        for (int k = int(tid) * 4; k < K; k += 512) {
            *(threadgroup float4*)(xs + k) = *(threadgroup float4*)(xs + k) * inv * *(device const float4*)(norm_w + k);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n0 = int(tgid) * 16 + int(sgid) * 4;
    if (n0 >= p.N) return;
    int nr = min(4, p.N - n0);
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = int(lane) * 8; k < K; k += 256) {
        for (int r = 0; r < 4; ++r) {
            if (r < nr) {
                a[r] += i3_row_dot8(W0, W1, n0 + r, K, k, xs);
                if (I3_EPI == 2) b[r] += i3_row_dot8(W0, W1, p.N + n0 + r, K, k, xs);
            }
        }
    }
    if (I3_FMT == 2 && p.n_esc > 0) {
        for (int r = 0; r < nr; ++r) {
            a[r] += i3_row_escapes(esc_ptr, esc_col, esc_val, n0 + r, lane, xs);
            if (I3_EPI == 2) b[r] += i3_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + r, lane, xs);
        }
    }
    for (int r = 0; r < 4; ++r) {
        float va = simd_sum(a[r]);
        float vb = simd_sum(b[r]);
        if (lane == 0 && r < nr) {
            if (I3_EPI == 0) y[n0 + r] = va;
            else if (I3_EPI == 1) y[n0 + r] += va;
            else y[n0 + r] = i3_silu(va) * vb;
        }
    }
}

struct I3DecRopeParams { int H, KVH, max_pos; };

// qkv [(H + 2*KVH) * 64] FP32 at st->pos -> q [H*64] FP32 (rotated) + K/V cache row (FP16)
kernel void i3_dec_rope_kv(
    device const I3State* st [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float2* rope [[buffer(2)]],
    device float* q_out [[buffer(3)]],
    device half* kcache [[buffer(4)]],
    device half* vcache [[buffer(5)]],
    constant I3DecRopeParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])   // x = i [0,32), y = head
{
    if (st->done) return;
    int i = int(gid.x), hh = int(gid.y);
    if (i >= 32 || hh >= p.H + 2 * p.KVH) return;
    int pos = st->pos;
    device const float* src = qkv + hh * 64;
    float x1 = src[i], x2 = src[i + 32];
    if (hh >= p.H + p.KVH) {
        device half* dst = vcache + ((size_t)(hh - p.H - p.KVH) * p.max_pos + pos) * 64;
        dst[i] = half(x1);
        dst[i + 32] = half(x2);
        return;
    }
    float2 cs = rope[pos * 32 + i];
    float o1 = x1 * cs.x - x2 * cs.y;
    float o2 = x2 * cs.x + x1 * cs.y;
    if (hh < p.H) {
        q_out[hh * 64 + i] = o1;
        q_out[hh * 64 + i + 32] = o2;
    } else {
        device half* dst = kcache + ((size_t)(hh - p.H) * p.max_pos + pos) * 64;
        dst[i] = half(o1);
        dst[i + 32] = half(o2);
    }
}

struct I3DecAttnParams { int H, KVH, max_pos, max_chunks; float scale; };

// Split-K decode attention: TG (chunk c, kv group g) scores 128 keys for the group's
// H/KVH query heads at once (K/V read once per group), then writes per-head partial
// (max, sum, o[64]) for the merge kernel. Keys >= pos + 1 are skipped.
kernel void i3_dec_attn_split(
    device const I3State* st [[buffer(0)]],
    device const float* q [[buffer(1)]],      // [H*64] rotated
    device const half* Kc [[buffer(2)]],
    device const half* Vc [[buffer(3)]],
    device float* part [[buffer(4)]],         // [H][max_chunks][66]
    constant I3DecAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int kv_len = st->pos + 1;
    int c = int(tgid.x), g = int(tgid.y);
    int j0 = c * I3_ATTN_CHUNK;
    if (j0 >= kv_len || g >= p.KVH) return;
    int GQ = p.H / p.KVH;                       // query heads per kv head (<= 4)
    threadgroup float qs[4 * 64];
    threadgroup float ps[4 * I3_ATTN_CHUNK];
    threadgroup float red[4 * 4];
    constexpr float LOG2E = 1.4426950408889634f;
    for (int e = int(tid); e < GQ * 64; e += I3_ATTN_CHUNK) qs[e] = q[g * GQ * 64 + e] * p.scale * LOG2E;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int j = j0 + int(tid);
    bool valid = j < kv_len;
    float s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if (valid) {
        device const half4* kr = (device const half4*)(Kc + ((size_t)g * p.max_pos + j) * 64);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int d4 = 0; d4 < 16; ++d4) {
            float4 kv = float4(kr[d4]);
            for (int hq = 0; hq < 4; ++hq) {
                if (hq < GQ) acc[hq] += dot(kv, *(threadgroup const float4*)(qs + hq * 64 + d4 * 4));
            }
        }
        for (int hq = 0; hq < 4; ++hq) s[hq] = acc[hq];
    }
    float m[4], l[4];
    for (int hq = 0; hq < 4; ++hq) {
        float mx = simd_max(s[hq]);
        if (lane == 0) red[hq * 4 + sgid] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hq = 0; hq < 4; ++hq) {
        m[hq] = max(max(red[hq * 4 + 0], red[hq * 4 + 1]), max(red[hq * 4 + 2], red[hq * 4 + 3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hq = 0; hq < 4; ++hq) {
        float pr = (valid && hq < GQ) ? fast::exp2(clamp(s[hq] - m[hq], -115.0f, 0.0f)) : 0.0f;
        ps[hq * I3_ATTN_CHUNK + tid] = pr;
        float sm = simd_sum(pr);
        if (lane == 0) red[hq * 4 + sgid] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hq = 0; hq < 4; ++hq) l[hq] = red[hq * 4 + 0] + red[hq * 4 + 1] + red[hq * 4 + 2] + red[hq * 4 + 3];

    int n_keys = min(I3_ATTN_CHUNK, kv_len - j0);
    for (int o = int(tid); o < GQ * 64; o += I3_ATTN_CHUNK) {
        int hq = o >> 6, d = o & 63;
        float acc = 0.0f;
        device const half* vcol = Vc + ((size_t)g * p.max_pos + j0) * 64 + d;
        threadgroup const float* pr = ps + hq * I3_ATTN_CHUNK;
        for (int jj = 0; jj < n_keys; ++jj) acc += pr[jj] * float(vcol[(size_t)jj * 64]);
        device float* dst = part + ((size_t)(g * GQ + hq) * p.max_chunks + c) * 66;
        dst[2 + d] = acc;
        if (d == 0) { dst[0] = m[hq]; dst[1] = l[hq]; }
    }
}

// Merge split-K partials: out[h*64 + d] = sum_c 2^(m_c - M) o_c[d] / sum_c 2^(m_c - M) l_c
kernel void i3_dec_attn_merge(
    device const I3State* st [[buffer(0)]],
    device const float* part [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant I3DecAttnParams& p [[buffer(3)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])  // 64 threads
{
    if (st->done || int(h) >= p.H) return;
    int n_chunks = (st->pos + I3_ATTN_CHUNK) / I3_ATTN_CHUNK;
    device const float* base = part + (size_t)h * p.max_chunks * 66;
    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = max(M, base[c * 66]);
    float num = 0.0f, den = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        float w = fast::exp2(clamp(base[c * 66] - M, -115.0f, 0.0f));
        num += w * base[c * 66 + 2 + d];
        den += w * base[c * 66 + 1];
    }
    out[h * 64 + d] = num / max(den, 1e-20f);
}

// =========================================================================
// 4. Sampler: one threadgroup of 1024 threads over the full vocabulary
// =========================================================================
struct I3SampleParams { int vocab; int steps_cap; };

inline uint i3_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float i3_tg_sum(float v, threadgroup float* red, uint tid, uint sgid, uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (tid < 32) ? red[tid] : 0.0f;
    return simd_sum(t);  // valid in simdgroup 0; callers broadcast through red
}

inline float i3_tg_bcast_sum(float v, threadgroup float* red, uint tid, uint sgid, uint lane) {
    float t = i3_tg_sum(v, red, tid, sgid, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) red[32] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[32];
}

inline float i3_tg_bcast_max(float v, threadgroup float* red, uint sgid, uint lane) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float t = simd_max(red[lane]);
        if (lane == 0) red[32] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[32];
}

// Greedy argmax (first index on ties, like torch.argmax) or temperature / top-k / top-p
// sampling with a counter-based hash RNG keyed by (seed, step). Emits the token, advances
// pos/step and raises done on EOS, max_steps or a full KV cache.
kernel void i3_sample(
    device I3State* st [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device int* out_tokens [[buffer(2)]],
    constant I3SampleParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    threadgroup float red[40];
    threadgroup int redi[32];
    int V = p.vocab;

    float best = -INFINITY;
    int besti = 0x7fffffff;
    float lo = INFINITY;
    for (int i = int(tid); i < V; i += I3_SAMPLER_TG) {
        float v = logits[i];
        if (v > best) { best = v; besti = i; }
        lo = min(lo, v);
    }
    // argmax with smallest index on ties
    for (int off = 16; off > 0; off >>= 1) {
        float ob = simd_shuffle_down(best, off);
        int oi = simd_shuffle_down(besti, off);
        if (ob > best || (ob == best && oi < besti)) { best = ob; besti = oi; }
    }
    if (lane == 0) { red[sgid] = best; redi[sgid] = besti; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = red[0]; int bi = redi[0];
        for (int s = 1; s < 32; ++s) {
            if (red[s] > b || (red[s] == b && redi[s] < bi)) { b = red[s]; bi = redi[s]; }
        }
        red[34] = b;
        redi[0] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = red[34];
    int tok = redi[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tok < 0 || tok >= V) {
        if (tid == 0) st->done = I3_DONE_NO_TOKEN;
        return;
    }

    if (st->do_sample) {
        float lo_all = -i3_tg_bcast_max(-lo, red, sgid, lane);
        float inv_t = 1.0f / max(st->temperature, 1e-5f);
        // top-k: largest logit threshold keeping >= k tokens (bisection in logit space)
        float tk = lo_all;
        int k = st->top_k;
        if (k > 0 && k < V) {
            float a = lo_all, b = mx;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b);
                float cnt = 0.0f;
                for (int i = int(tid); i < V; i += I3_SAMPLER_TG) cnt += (logits[i] >= mid) ? 1.0f : 0.0f;
                cnt = i3_tg_bcast_sum(cnt, red, tid, sgid, lane);
                if (cnt >= float(k)) a = mid; else b = mid;
            }
            tk = a;
        }
        float z = 0.0f;
        for (int i = int(tid); i < V; i += I3_SAMPLER_TG) {
            float v = logits[i];
            z += (v >= tk) ? exp((v - mx) * inv_t) : 0.0f;
        }
        z = i3_tg_bcast_sum(z, red, tid, sgid, lane);
        // top-p: largest threshold whose kept mass is >= top_p * z
        float tp = tk;
        float target = st->top_p * z;
        if (st->top_p < 1.0f) {
            float a = tk, b = mx;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b);
                float mass = 0.0f;
                for (int i = int(tid); i < V; i += I3_SAMPLER_TG) {
                    float v = logits[i];
                    mass += (v >= mid) ? exp((v - mx) * inv_t) : 0.0f;
                }
                mass = i3_tg_bcast_sum(mass, red, tid, sgid, lane);
                if (mass >= target) a = mid; else b = mid;
            }
            tp = a;
        }
        // inverse-CDF draw over kept tokens in index order (contiguous slice per thread)
        int per = (V + I3_SAMPLER_TG - 1) / I3_SAMPLER_TG;
        int i0 = int(tid) * per, i1 = min(V, i0 + per);
        float mine = 0.0f;
        for (int i = i0; i < i1; ++i) {
            float v = logits[i];
            mine += (v >= tp) ? exp((v - mx) * inv_t) : 0.0f;
        }
        float incl = simd_prefix_inclusive_sum(mine);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 31) red[sgid] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sg_off = 0.0f;
        for (uint s = 0; s < sgid; ++s) sg_off += red[s];
        float total = 0.0f;
        for (uint s = 0; s < 32; ++s) total += red[s];
        float before = sg_off + incl - mine;
        uint h = i3_hash(st->seed_lo ^ i3_hash(uint(st->step) * 0x9E3779B9u + st->seed_hi));
        float u = (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f) * total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) redi[1] = -1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine > 0.0f && u >= before && u < before + mine) {
            float acc = before;
            int pick = -1;
            for (int i = i0; i < i1; ++i) {
                float v = logits[i];
                if (v >= tp) {
                    pick = i;
                    acc += exp((v - mx) * inv_t);
                    if (u < acc) break;
                }
            }
            redi[1] = pick;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (redi[1] >= 0) tok = redi[1];
    }

    if (tid == 0) {
        int step = st->step;
        if (step < p.steps_cap) out_tokens[step] = tok;
        st->step = step + 1;
        st->cur_tok = tok;
        st->pos = st->pos + 1;
        bool stop = (st->step >= st->max_steps) || (st->pos >= st->max_pos);
        for (int e = 0; e < st->n_eos; ++e) stop = stop || (tok == st->eos[e]);
        st->done = stop ? 1 : 0;
    }
}

// =========================================================================
// 5. BF12 2-plane packer (same layout as tf_transformer_dec.metal; driven by
//    tfmetal::pack_bf12_pool, which builds the FP16 CSR escape list from esc_raw)
// =========================================================================
struct I3Bf12PackParams { int N, K, esc_cap, pad0; };
struct I3Bf12RawEsc { int row; ushort col; ushort val_bits; };

inline void i3_bf12_encode(ushort hbits, int row, int col, device atomic_uint* esc_cnt,
                           device I3Bf12RawEsc* esc_raw, int esc_cap, thread uchar& hi, thread uchar& lo) {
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

kernel void i3_pack_bf12(
    device const ushort* src [[buffer(0)]],
    device uchar* W_hi8 [[buffer(1)]],
    device uchar* W_lo4 [[buffer(2)]],
    device atomic_uint* esc_cnt [[buffer(3)]],
    device I3Bf12RawEsc* esc_raw [[buffer(4)]],
    constant I3Bf12PackParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    if (gid >= uint(p.N) * uint(K2)) return;
    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);
    uchar hi0, lo0, hi1, lo1;
    i3_bf12_encode(w.x, row, col0, esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    i3_bf12_encode(w.y, row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    W_hi8[(size_t)gid * 2 + 0] = hi0;
    W_hi8[(size_t)gid * 2 + 1] = hi1;
    W_lo4[gid] = uchar(lo0 | (lo1 << 4));
}
