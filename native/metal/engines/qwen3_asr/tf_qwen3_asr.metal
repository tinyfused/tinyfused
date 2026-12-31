// SPDX-License-Identifier: MIT
// Qwen3-ASR frontend and windowed audio encoder, QK-normalized GQA decoder.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define Asr_MAX_K      8192   // largest decode GEMV reduction length (FFN)
#define Asr_ATTN_CHUNK 128    // keys per decode-attention threadgroup
#define Asr_MAX_EOS    4
#define Asr_SAMPLER_TG 1024

constant int  Asr_FMT  [[function_constant(40)]]; // 0 = FP16, 1 = Q8_g32, 2 = BF12
constant int  Asr_EPI  [[function_constant(41)]]; // 0 = store, 1 = add into y, 2 = SwiGLU pair
constant bool Asr_NORM [[function_constant(42)]]; // fused RMSNorm prologue on x

// Must match AsrState in tf_qwen3_asr_engine.mm byte-for-byte.
struct AsrState {
    int pos;          // position of the last fed token; the sampler advances it
    int step;         // tokens emitted so far
    int max_steps;
    int done;
    int cur_tok;
    int max_pos;      // KV-cache capacity in positions
    int n_eos;
    int eos[Asr_MAX_EOS];
    int do_sample;
    int top_k;
    float temperature;
    float top_p;
    uint seed_lo;
    uint seed_hi;
    float rms_eps;
};

inline float asr_silu(float x) {
    float e = exp(-fabs(x));
    return x * ((x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e)));
}

struct AsrRowsParams { int T, D, n_audio, vocab; };

// res[t] = src[t] >= 0 ? embed[src[t]] : audio[-1 - src[t]]   (FP32 residual stream)
kernel void asr_embed_rows(
    device const int* src [[buffer(0)]],
    device const half* embed [[buffer(1)]],   // [V, D]
    device const float* audio [[buffer(2)]],    // [n_audio, D]
    device float* res [[buffer(3)]],          // [T, D]
    constant AsrRowsParams& p [[buffer(4)]],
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
        v = (r < p.n_audio) ? *(device const float4*)(audio + (size_t)r * p.D + d) : float4(0.0f);
    }
    *(device float4*)(res + (size_t)t * p.D + d) = v;
}

struct AsrNormParams { int M, D; float eps; };

// y = x * rsqrt(mean(x^2) + eps) * w   (RMSNorm, FP32 in -> FP16 out), 1 TG / row
kernel void asr_rmsnorm_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* y [[buffer(2)]],
    constant AsrNormParams& p [[buffer(3)]],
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

struct AsrActParams { int M, F; float out_scale; };

// act[m, j] = silu(gu[m, j]) * gu[m, F + j] * out_scale   (FP16 in/out, FP32 math)
kernel void asr_swiglu_f16(
    device const half* gu [[buffer(0)]],
    device half* act [[buffer(1)]],
    constant AsrActParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])  // x = j4, y = m
{
    int j = int(gid.x) * 4, m = int(gid.y);
    if (j >= p.F || m >= p.M) return;
    device const half* row = gu + (size_t)m * 2 * p.F;
    float4 g = float4(*(device const half4*)(row + j));
    float4 u = float4(*(device const half4*)(row + p.F + j));
    float4 a = float4(asr_silu(g.x), asr_silu(g.y), asr_silu(g.z), asr_silu(g.w)) * u * p.out_scale;
    *(device half4*)(act + (size_t)m * p.F + j) = half4(a);
}

kernel void asr_dec_embed(
    device const AsrState* st [[buffer(0)]],
    device const half* embed [[buffer(1)]],
    device float* res [[buffer(2)]],
    constant int& D [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (st->done || int(gid) >= D) return;
    res[gid] = float(embed[(size_t)st->cur_tok * D + gid]);
}

struct AsrGemvParams { int N, K, n_esc, pad; };

inline float4 asr_unpack_bf12_x4(uint hi4, ushort lo16) {
    ushort4 hb = ushort4(as_type<uchar4>(hi4));
    ushort4 nib = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((hb & 0x80u) << 8) | ((hb & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

// Dot of one weight row with xs[k .. k+7] (8 weights / lane / iteration).
inline float asr_row_dot8(device const uchar* W0, device const uchar* W1, int row, int K, int k,
                         threadgroup const float* xs, device const float* direct) {
    float4 xlo = (Asr_NORM ? *(threadgroup const float4*)(xs + k) : *(device const float4*)(direct + k));
    float4 xhi = (Asr_NORM ? *(threadgroup const float4*)(xs + k + 4) : *(device const float4*)(direct + k + 4));
    if (Asr_FMT == 0) {
        uint4 u = *(device const uint4*)(W0 + ((size_t)row * K + k) * 2);
        return dot(float4(as_type<half4>(u.xy)), xlo) + dot(float4(as_type<half4>(u.zw)), xhi);
    } else if (Asr_FMT == 1) {
        uint2 u = *(device const uint2*)(W0 + (size_t)row * K + k);
        float s = float(*(device const half*)(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        return s * (dot(float4(as_type<char4>(u.x)), xlo) + dot(float4(as_type<char4>(u.y)), xhi));
    } else if (Asr_FMT == 3) {
        uint q = *(device const uint*)(W0 + (((size_t)row * K + k) >> 1));
        float s = float(*(device const half*)(W1 + ((size_t)row * (K >> 5) + (k >> 5)) * 2));
        uint4 shift = uint4(0, 4, 8, 12);
        float4 lo = float4((uint4(q) >> shift) & 15u) - 8.0f;
        float4 hi = float4((uint4(q >> 16) >> shift) & 15u) - 8.0f;
        return s * (dot(lo, xlo) + dot(hi, xhi));
    } else {
        uint2 hi = *(device const uint2*)(W0 + (size_t)row * K + k);
        uint lo = *(device const uint*)(W1 + (((size_t)row * K + k) >> 1));
        return dot(asr_unpack_bf12_x4(hi.x, ushort(lo & 0xFFFFu)), xlo)
             + dot(asr_unpack_bf12_x4(hi.y, ushort(lo >> 16)), xhi);
    }
}

inline float asr_row_escapes(device const int* ep, device const ushort* ec, device const half* ev,
                            int row, uint lane, threadgroup const float* xs, device const float* direct) {
    float acc = 0.0f;
    for (int e = ep[row] + int(lane); e < ep[row + 1]; e += 32) acc += float(ev[e]) * (Asr_NORM ? xs[ec[e]] : direct[ec[e]]);
    return acc;
}

// y[N] (=|+=) W[N(,2N), K] @ norm?(x)[K]. 4 simdgroups x 4 outputs (16 outputs / TG).
// Asr_EPI == 2 computes rows j (gate) and N + j (up) and stores silu(gate) * up.
kernel void asr_dec_gemv(
    device const AsrState* st [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device const uchar* W0 [[buffer(3)]],
    device const uchar* W1 [[buffer(4)]],
    device const int* esc_ptr [[buffer(5)]],
    device const ushort* esc_col [[buffer(6)]],
    device const half* esc_val [[buffer(7)]],
    device float* y [[buffer(8)]],
    constant AsrGemvParams& p [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int K = p.K;
    threadgroup float xs[Asr_MAX_K / 2];
    threadgroup float s_sq[4];
    float sq = 0.0f;
    if (Asr_NORM) {
    for (int k = int(tid) * 4; k < K; k += 512) {
        float4 v = *(device const float4*)(x + k);
        *(threadgroup float4*)(xs + k) = v;
        sq += dot(v, v);
    }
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
                a[r] += asr_row_dot8(W0, W1, n0 + r, K, k, xs, x);
                if (Asr_EPI == 2) b[r] += asr_row_dot8(W0, W1, p.N + n0 + r, K, k, xs, x);
            }
        }
    }
    if (Asr_FMT == 2 && p.n_esc > 0) {
        for (int r = 0; r < nr; ++r) {
            a[r] += asr_row_escapes(esc_ptr, esc_col, esc_val, n0 + r, lane, xs, x);
            if (Asr_EPI == 2) b[r] += asr_row_escapes(esc_ptr, esc_col, esc_val, p.N + n0 + r, lane, xs, x);
        }
    }
    for (int r = 0; r < 4; ++r) {
        float va = simd_sum(a[r]);
        float vb = simd_sum(b[r]);
        if (lane == 0 && r < nr) {
            if (Asr_EPI == 0) y[n0 + r] = va;
            else if (Asr_EPI == 1) y[n0 + r] += va;
            else y[n0 + r] = asr_silu(va) * vb;
        }
    }
}

struct AsrDecAttnParams { int H, KVH, max_pos, max_chunks; float scale; };

// Split-K decode attention: TG (chunk c, kv group g) scores 128 keys for the group's
// H/KVH query heads at once (K/V read once per group), then writes per-head partial
// (max, sum, o[128]) for the merge kernel. Keys >= pos + 1 are skipped.
kernel void asr_dec_attn_split(
    device const AsrState* st [[buffer(0)]],
    device const float* q [[buffer(1)]],      // [H*128] rotated
    device const half* Kc [[buffer(2)]],
    device const half* Vc [[buffer(3)]],
    device float* part [[buffer(4)]],         // [H][max_chunks][130]
    constant AsrDecAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done) return;
    int kv_len = st->pos + 1;
    int c = int(tgid.x), g = int(tgid.y);
    int j0 = c * Asr_ATTN_CHUNK;
    if (j0 >= kv_len || g >= p.KVH) return;
    int GQ = p.H / p.KVH;                       // query heads per kv head (<= 4)
    threadgroup float qs[4 * 128];
    threadgroup float ps[4 * Asr_ATTN_CHUNK];
    threadgroup float red[4 * 4];
    constexpr float LOG2E = 1.4426950408889634f;
    for (int e = int(tid); e < GQ * 128; e += Asr_ATTN_CHUNK) qs[e] = q[g * GQ * 128 + e] * p.scale * LOG2E;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int j = j0 + int(tid);
    bool valid = j < kv_len;
    float s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if (valid) {
        device const half4* kr = (device const half4*)(Kc + ((size_t)g * p.max_pos + j) * 128);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int d4 = 0; d4 < 32; ++d4) {
            float4 kv = float4(kr[d4]);
            for (int hq = 0; hq < 4; ++hq) {
                if (hq < GQ) acc[hq] += dot(kv, *(threadgroup const float4*)(qs + hq * 128 + d4 * 4));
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
        ps[hq * Asr_ATTN_CHUNK + tid] = pr;
        float sm = simd_sum(pr);
        if (lane == 0) red[hq * 4 + sgid] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hq = 0; hq < 4; ++hq) l[hq] = red[hq * 4 + 0] + red[hq * 4 + 1] + red[hq * 4 + 2] + red[hq * 4 + 3];

    int n_keys = min(Asr_ATTN_CHUNK, kv_len - j0);
    for (int o = int(tid); o < GQ * 128; o += Asr_ATTN_CHUNK) {
        int hq = o >> 7, d = o & 127;
        float acc = 0.0f;
        device const half* vcol = Vc + ((size_t)g * p.max_pos + j0) * 128 + d;
        threadgroup const float* pr = ps + hq * Asr_ATTN_CHUNK;
        for (int jj = 0; jj < n_keys; ++jj) acc += pr[jj] * float(vcol[(size_t)jj * 128]);
        device float* dst = part + ((size_t)(g * GQ + hq) * p.max_chunks + c) * 130;
        dst[2 + d] = acc;
        if (d == 0) { dst[0] = m[hq]; dst[1] = l[hq]; }
    }
}

// Merge split-K partials: out[h*128 + d] = sum_c 2^(m_c - M) o_c[d] / sum_c 2^(m_c - M) l_c
kernel void asr_dec_attn_merge(
    device const AsrState* st [[buffer(0)]],
    device const float* part [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant AsrDecAttnParams& p [[buffer(3)]],
    uint h [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]])  // 128 threads
{
    if (st->done || int(h) >= p.H) return;
    int n_chunks = (st->pos + Asr_ATTN_CHUNK) / Asr_ATTN_CHUNK;
    device const float* base = part + (size_t)h * p.max_chunks * 130;
    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = max(M, base[c * 130]);
    float num = 0.0f, den = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        float w = fast::exp2(clamp(base[c * 130] - M, -115.0f, 0.0f));
        num += w * base[c * 130 + 2 + d];
        den += w * base[c * 130 + 1];
    }
    out[h * 128 + d] = num / max(den, 1e-20f);
}

struct AsrSampleParams { int vocab; int steps_cap; };

inline uint asr_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float asr_tg_sum(float v, threadgroup float* red, uint tid, uint sgid, uint lane) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[sgid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (tid < 32) ? red[tid] : 0.0f;
    return simd_sum(t);  // valid in simdgroup 0; callers broadcast through red
}

inline float asr_tg_bcast_sum(float v, threadgroup float* red, uint tid, uint sgid, uint lane) {
    float t = asr_tg_sum(v, red, tid, sgid, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) red[32] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return red[32];
}

inline float asr_tg_bcast_max(float v, threadgroup float* red, uint sgid, uint lane) {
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
kernel void asr_sample(
    device AsrState* st [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device int* out_tokens [[buffer(2)]],
    constant AsrSampleParams& p [[buffer(3)]],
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
    for (int i = int(tid); i < V; i += Asr_SAMPLER_TG) {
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
    int tok = redi[0] < V ? redi[0] : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup atomic_int sampled;
    if (st->do_sample) {
        float lo_all = -asr_tg_bcast_max(-lo, red, sgid, lane);
        float inv_t = 1.0f / max(st->temperature, 1e-5f);
        // top-k: largest logit threshold keeping >= k tokens (bisection in logit space)
        float tk = lo_all;
        int k = st->top_k;
        if (k > 0 && k < V) {
            float a = lo_all, b = mx;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b);
                float cnt = 0.0f;
                for (int i = int(tid); i < V; i += Asr_SAMPLER_TG) cnt += (logits[i] >= mid) ? 1.0f : 0.0f;
                cnt = asr_tg_bcast_sum(cnt, red, tid, sgid, lane);
                if (cnt >= float(k)) a = mid; else b = mid;
            }
            tk = a;
        }
        float z = 0.0f;
        for (int i = int(tid); i < V; i += Asr_SAMPLER_TG) {
            float v = logits[i];
            z += (v >= tk) ? exp((v - mx) * inv_t) : 0.0f;
        }
        z = asr_tg_bcast_sum(z, red, tid, sgid, lane);
        // top-p: largest threshold whose kept mass is >= top_p * z
        float tp = tk;
        float target = st->top_p * z;
        if (st->top_p < 1.0f) {
            float a = tk, b = mx;
            for (int it = 0; it < 40; ++it) {
                float mid = 0.5f * (a + b);
                float mass = 0.0f;
                for (int i = int(tid); i < V; i += Asr_SAMPLER_TG) {
                    float v = logits[i];
                    mass += (v >= mid) ? exp((v - mx) * inv_t) : 0.0f;
                }
                mass = asr_tg_bcast_sum(mass, red, tid, sgid, lane);
                if (mass >= target) a = mid; else b = mid;
            }
            tp = a;
        }
        // inverse-CDF draw over kept tokens in index order (contiguous slice per thread)
        int per = (V + Asr_SAMPLER_TG - 1) / Asr_SAMPLER_TG;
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
        uint h = asr_hash(st->seed_lo ^ asr_hash(uint(st->step) * 0x9E3779B9u + st->seed_hi));
        float u = (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f) * total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) atomic_store_explicit(&sampled, V, memory_order_relaxed);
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
            if (pick >= 0) atomic_fetch_min_explicit(&sampled, pick, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int chosen = atomic_load_explicit(&sampled, memory_order_relaxed);
        if (chosen < V) tok = chosen;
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
struct AsrBf12PackParams { int N, K, esc_cap, pad0; };
struct AsrBf12RawEsc { int row; ushort col; ushort val_bits; };

inline void asr_bf12_encode(ushort hbits, int row, int col, device atomic_uint* esc_cnt,
                           device AsrBf12RawEsc* esc_raw, int esc_cap, thread uchar& hi, thread uchar& lo) {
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

kernel void asr_pack_bf12(
    device const ushort* src [[buffer(0)]],
    device uchar* W_hi8 [[buffer(1)]],
    device uchar* W_lo4 [[buffer(2)]],
    device atomic_uint* esc_cnt [[buffer(3)]],
    device AsrBf12RawEsc* esc_raw [[buffer(4)]],
    constant AsrBf12PackParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int K2 = p.K >> 1;
    if (gid >= uint(p.N) * uint(K2)) return;
    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);
    uchar hi0, lo0, hi1, lo1;
    asr_bf12_encode(w.x, row, col0, esc_cnt, esc_raw, p.esc_cap, hi0, lo0);
    asr_bf12_encode(w.y, row, col0 + 1, esc_cnt, esc_raw, p.esc_cap, hi1, lo1);
    W_hi8[(size_t)gid * 2 + 0] = hi0;
    W_hi8[(size_t)gid * 2 + 1] = hi1;
    W_lo4[gid] = uchar(lo0 | (lo1 << 4));
}

struct AsrMelParams {
    int n_samples;     // raw audio samples
    int right_pad;     // optional padding for feature extraction
    int n_frames;      // (n_samples + right_pad) / 160
    int n_mels;        // 80 or 128
};

inline float asr_sample_reflect(device const float* audio, int n_samples, int n_eff, int idx_padded) {
    // idx_padded is in [0, n_eff + 400), center reflect pad = 200 on each side of [0, n_eff)
    int p = idx_padded - 200;
    if (n_eff <= 1) {
        p = 0;
    } else {
        // Handle reflect reflection (works even for very short audio < 200 samples!)
        int period = 2 * (n_eff - 1);
        if (p < 0) p = -p;
        if (p >= period) p = p % period;
        if (p >= n_eff) p = period - p;
    }
    return (p < n_samples) ? audio[p] : 0.0f;
}

// 1 threadgroup (256 threads) per frame: exact 400-pt DFT + power + mel_fb + log10
kernel void asr_mel_stft(
    device const float* audio     [[buffer(0)]],
    device const float* hann      [[buffer(1)]],  // [400]
    device const float* mel_fb    [[buffer(2)]],  // [n_mels, 201]
    device const float* dft20_cos [[buffer(3)]],  // [20, 20]
    device const float* dft20_sin [[buffer(4)]],  // [20, 20]
    device const float* tw400_cos [[buffer(5)]],  // [20, 20]
    device const float* tw400_sin [[buffer(6)]],  // [20, 20]
    device float* mel_raw         [[buffer(7)]],  // [n_mels, n_frames]
    constant AsrMelParams& p       [[buffer(8)]],
    uint frame [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (int(frame) >= p.n_frames) return;
    int n_eff = p.n_samples + p.right_pad;
    int base = int(frame) * 160;

    threadgroup float xw[400];
    threadgroup float re1[400];
    threadgroup float im1[400];

    // Load 400 windowed samples
    for (int k = int(tid); k < 400; k += 256) {
        xw[k] = asr_sample_reflect(audio, p.n_samples, n_eff, base + k) * hann[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1: 20 inner 20-pt real DFTs + twiddle W_400^(n2 * k1)
    // Index idx = n2 * 20 + k1 in [0..399]
    for (int idx = int(tid); idx < 400; idx += 256) {
        int n2 = idx / 20;
        int k1 = idx - n2 * 20;
        float sr = 0.0f, si = 0.0f;
        device const float* c20 = dft20_cos + k1 * 20;
        device const float* s20 = dft20_sin + k1 * 20;
        for (int n1 = 0; n1 < 20; ++n1) {
            float v = xw[n1 * 20 + n2];
            sr += v * c20[n1];
            si += v * s20[n1];
        }
        float wr = tw400_cos[idx];
        float wi = tw400_sin[idx];
        re1[idx] = sr * wr - si * wi;
        im1[idx] = sr * wi + si * wr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: 201 output frequency bins k = k1 + 20 * k2 in [0..200]
    // Reuse xw[0..200] to store power spectrum |X[k]|^2
    if (int(tid) <= 200) {
        int k = int(tid);
        int k2 = k / 20;
        int k1 = k - k2 * 20;
        float sr = 0.0f, si = 0.0f;
        device const float* c20 = dft20_cos + k2 * 20;
        device const float* s20 = dft20_sin + k2 * 20;
        for (int n2 = 0; n2 < 20; ++n2) {
            int j = n2 * 20 + k1;
            float r = re1[j];
            float m = im1[j];
            float cr = c20[n2];
            float ci = s20[n2];
            sr += r * cr - m * ci;
            si += r * ci + m * cr;
        }
        xw[k] = sr * sr + si * si;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: Mel filterbank matvec + log10(max(val, 1e-10))
    if (int(tid) < p.n_mels) {
        device const float* fb = mel_fb + int(tid) * 201;
        float acc = 0.0f;
        for (int k = 0; k < 201; ++k) {
            acc += fb[k] * xw[k];
        }
        mel_raw[int(tid) * p.n_frames + int(frame)] = log10(max(acc, 1e-10f));
    }
}

kernel void asr_mel_max_stage1(
    device const float* mel_raw [[buffer(0)]],
    device float* partial_max   [[buffer(1)]],
    constant int& total_elems   [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint ntg  [[threadgroups_per_grid]])
{
    float mx = -1e30f;
    int stride = int(ntg) * 256;
    for (int i = int(tgid) * 256 + int(tid); i < total_elems; i += stride) {
        mx = max(mx, mel_raw[i]);
    }
    mx = simd_max(mx);
    threadgroup float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float g = -1e30f;
        for (int j = 0; j < 8; ++j) g = max(g, s_mx[j]);
        partial_max[tgid] = g;
    }
}

kernel void asr_mel_max_stage2(
    device const float* partial_max [[buffer(0)]],
    device float* global_max        [[buffer(1)]],
    constant int& n_partials        [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    float mx = (int(tid) < n_partials) ? partial_max[tid] : -1e30f;
    mx = simd_max(mx);
    threadgroup float s_mx[8];
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float g = -1e30f;
        for (int j = 0; j < 8; ++j) g = max(g, s_mx[j]);
        global_max[0] = g;
    }
}

kernel void asr_mel_norm_inplace(
    device float* mel           [[buffer(0)]],
    device const float* gmax    [[buffer(1)]],
    constant int& total_elems   [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (int(gid) >= total_elems) return;
    float floor_v = gmax[0] - 8.0f;
    float v = max(mel[gid], floor_v);
    mel[gid] = (v + 4.0f) * 0.25f;
}


struct AsrConv { int height, width, channels, start, frames; };
struct AsrGather { int width, channels, rows; };
struct AsrBias { int rows, dim, gelu; };
struct AsrAttention { int start, length, heads, kv_heads, stride; float scale; };
struct AsrQkv { int rows, heads, kv_heads, stride; float eps; };

kernel void asr_mel_col(
    device const float* mel [[buffer(0)]], device half* out [[buffer(1)]],
    constant AsrConv& p [[buffer(2)]], uint index [[thread_position_in_grid]])
{
    int w = (p.width + 1) / 2, h = (p.height + 1) / 2;
    int row = int(index) / 16, col = int(index) % 16;
    if (row >= h * w) return;
    int y = 2 * (row / w) + col / 3 - 1;
    int x = 2 * (row % w) + col % 3 - 1;
    bool valid = col < 9 && y >= 0 && y < p.height && x >= 0 && x < p.width
              && p.start + x < p.frames;
    out[index] = valid ? half(mel[y * p.frames + p.start + x]) : half(0);
}

kernel void asr_conv_col(
    device const half* in [[buffer(0)]], device half* out [[buffer(1)]],
    constant AsrConv& p [[buffer(2)]], uint index [[thread_position_in_grid]])
{
    int w = (p.width + 1) / 2, h = (p.height + 1) / 2;
    int cols = 9 * p.channels / 4;
    int row = int(index) / cols, col = int(index) % cols;
    if (row >= h * w) return;
    int tap = col / (p.channels / 4), c = col % (p.channels / 4);
    int y = 2 * (row / w) + tap / 3 - 1;
    int x = 2 * (row % w) + tap % 3 - 1;
    device const half4* input = (device const half4*)in;
    device half4* output = (device half4*)out;
    output[index] = y >= 0 && y < p.height && x >= 0 && x < p.width
                  ? input[(y * p.width + x) * (p.channels / 4) + c] : half4(0);
}

kernel void asr_conv_gather(
    device const half* in [[buffer(0)]], device half* out [[buffer(1)]],
    constant AsrGather& p [[buffer(2)]], uint index [[thread_position_in_grid]])
{
    int row = int(index) / (p.channels * 16), col = int(index) % (p.channels * 16);
    if (row >= p.rows) return;
    out[index] = in[((col % 16) * p.width + row) * p.channels + col / 16];
}

inline float asr_gelu(float x) {
    float z = min(fabs(x) * 0.7071067811865475f, 6.0f);
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    return 0.5f * x * (x < 0 ? p * exp(-z * z) : 2.0f - p * exp(-z * z));
}

kernel void asr_bias_half(
    device const float* in [[buffer(0)]], device const float* b [[buffer(1)]],
    device half* out [[buffer(2)]], constant AsrBias& p [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (int(index) >= p.rows * p.dim) return;
    float x = in[index] + b[index % uint(p.dim)];
    out[index] = half(p.gelu ? asr_gelu(x) : x);
}

kernel void asr_bias_float(
    device float* in [[buffer(0)]], device const float* b [[buffer(1)]],
    constant AsrBias& p [[buffer(2)]], uint index [[thread_position_in_grid]])
{
    if (int(index) < p.rows * p.dim) in[index] += b[index % uint(p.dim)];
}

kernel void asr_audio_position(
    device const float* in [[buffer(0)]], device const float* pos [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& count [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (int(index) < count) out[index] = in[index] + pos[index];
}

kernel void asr_layernorm(
    device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]], device half* y [[buffer(3)]],
    constant AsrNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    device const float4* in = (device const float4*)(x + size_t(row) * p.D);
    device half4* out = (device half4*)(y + size_t(row) * p.D);
    int n = p.D / 4;
    threadgroup float partial[4];
    float sum = 0.0f;
    for (int i = int(tid); i < n; i += 128) sum += dot(in[i], float4(1));
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (partial[0] + partial[1] + partial[2] + partial[3]) / p.D;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float square = 0.0f;
    for (int i = int(tid); i < n; i += 128) {
        float4 v = in[i] - mean;
        square += dot(v, v);
    }
    square = simd_sum(square);
    if (lane == 0) partial[sg] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((partial[0] + partial[1] + partial[2] + partial[3]) / p.D + p.eps);
    for (int i = int(tid); i < n; i += 128) {
        out[i] = half4((in[i] - mean) * inv * ((device const float4*)w)[i]
                       + ((device const float4*)b)[i]);
    }
}

kernel void asr_audio_qkv(
    device const float* x [[buffer(0)]], device const float* bias [[buffer(1)]],
    device half* q [[buffer(2)]], device half* k [[buffer(3)]], device half* v [[buffer(4)]],
    constant AsrQkv& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]])
{
    int t = int(gid.y), idx = int(gid.x) * 4, d = p.heads * 64;
    if (t >= p.rows || idx >= 3 * d) return;
    half4 value = half4(*(device const float4*)(x + size_t(t) * 3 * d + idx)
                       + *(device const float4*)(bias + idx));
    if (idx < d) {
        *(device half4*)(q + size_t(t) * d + idx) = value;
    } else {
        int component = idx % d, head = component / 64;
        device half* dst = idx < 2 * d ? k : v;
        *(device half4*)(dst + (size_t(head) * p.stride + t) * 64 + component % 64) = value;
    }
}

inline float4 asr_rotate(
    float4 x, device const float* w, device const float2* rope, int lane, float eps)
{
    int hi = lane + 32;
    x *= rsqrt(simd_sum(dot(x, x)) * (1.0f / 128.0f) + eps);
    x *= float4(w[lane], w[hi], w[lane + 64], w[hi + 64]);
    float2 cs0 = rope[lane], cs1 = rope[hi];
    return float4(x.x * cs0.x - x.z * cs0.y, x.y * cs1.x - x.w * cs1.y,
                  x.z * cs0.x + x.x * cs0.y, x.w * cs1.x + x.y * cs1.y);
}

kernel void asr_prefill_rope(
    device const float* qkv [[buffer(0)]], device const float2* rope [[buffer(1)]],
    device const float* qw [[buffer(2)]], device const float* kw [[buffer(3)]],
    device half* q [[buffer(4)]], device half* k [[buffer(5)]], device half* v [[buffer(6)]],
    constant AsrQkv& p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    int total = p.heads + 2 * p.kv_heads;
    int t = int(group) / total, head = int(group) % total, i = int(lane);
    device const float* src = qkv + (size_t(t) * total + head) * 128;
    float4 x(src[i], src[i + 32], src[i + 64], src[i + 96]);
    device half* dst;
    if (head < p.heads + p.kv_heads) {
        x = asr_rotate(x, head < p.heads ? qw : kw, rope + t * 64, i, p.eps);
    }
    if (head < p.heads) dst = q + (size_t(t) * p.heads + head) * 128;
    else if (head < p.heads + p.kv_heads) dst = k + (size_t(head - p.heads) * p.stride + t) * 128;
    else dst = v + (size_t(head - p.heads - p.kv_heads) * p.stride + t) * 128;
    dst[i] = half(x.x); dst[i + 32] = half(x.y); dst[i + 64] = half(x.z); dst[i + 96] = half(x.w);
}

kernel void asr_decode_rope(
    device const AsrState* state [[buffer(0)]],
    device const float* qkv [[buffer(1)]], device const float2* rope [[buffer(2)]],
    device const float* qw [[buffer(3)]], device const float* kw [[buffer(4)]],
    device float* q [[buffer(5)]], device half* k [[buffer(6)]], device half* v [[buffer(7)]],
    constant AsrQkv& p [[buffer(8)]], uint head_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (state->done) return;
    int t = state->pos, head = int(head_idx), i = int(lane);
    device const float* src = qkv + head * 128;
    float4 x(src[i], src[i + 32], src[i + 64], src[i + 96]);
    if (head < p.heads + p.kv_heads) {
        x = asr_rotate(x, head < p.heads ? qw : kw, rope + t * 64, i, p.eps);
    }
    if (head < p.heads) {
        device float* dst = q + head * 128;
        dst[i] = x.x; dst[i + 32] = x.y; dst[i + 64] = x.z; dst[i + 96] = x.w;
    } else {
        device half* dst = head < p.heads + p.kv_heads
            ? k + (size_t(head - p.heads) * p.stride + t) * 128
            : v + (size_t(head - p.heads - p.kv_heads) * p.stride + t) * 128;
        dst[i] = half(x.x); dst[i + 32] = half(x.y); dst[i + 64] = half(x.z); dst[i + 96] = half(x.w);
    }
}

// Two simdgroups, each with eight queries. A 16-key tile keeps shared memory
// under 12 KB even for 128-wide heads. The two variants differ only in masking.
template <int DH, bool CAUSAL>
kernel void asr_flash(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device half* out [[buffer(3)]],
    constant AsrAttention& p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int tile = 16, ld = DH + 8, matrices = DH / 8;
    threadgroup half keys[tile * ld], vals[tile * ld];
    threadgroup float scores[2 * 8 * tile], diag[2 * 64];
    threadgroup half probs[2 * 8 * tile];
    int h = int(group.y), q0 = int(group.x) * tile, qg = q0 + int(sg) * 8;
    int kh = h / (p.heads / p.kv_heads);
    int row_stride = p.heads * DH;
    device const half* kb = k + (size_t(kh) * p.stride + p.start) * DH;
    device const half* vb = v + (size_t(kh) * p.stride + p.start) * DH;
    threadgroup float* s = scores + sg * 8 * tile;
    threadgroup half* pr = probs + sg * 8 * tile;
    threadgroup float* dg = diag + sg * 64;
    diag[tid] = diag[tid + 64] = 0.0f;

    for (int i = int(tid); i < tile * DH / 4; i += 64) {
        int row = i / (DH / 4), col = i % (DH / 4) * 4;
        int t = q0 + row;
        half4 x = t < p.length
            ? *(device const half4*)(q + size_t(p.start + t) * row_stride + h * DH + col)
            : half4(0);
        *(threadgroup half4*)(keys + row * ld + col) = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 qr[matrices];
    simdgroup_float8x8 accum[matrices];
    for (int j = 0; j < matrices; ++j) {
        simdgroup_load(qr[j], keys + int(sg) * 8 * ld + j * 8, ld);
        accum[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m[8], sum[8];
    for (int r = 0; r < 8; ++r) { m[r] = -INFINITY; sum[r] = 0; }
    float scale = p.scale * 1.4426950408889634f;
    int end = CAUSAL ? min(p.length, q0 + tile) : p.length;
    for (int k0 = 0; k0 < end; k0 += tile) {
        for (int i = int(tid); i < tile * DH / 4; i += 64) {
            int row = i / (DH / 4), col = i % (DH / 4) * 4, t = k0 + row;
            half4 x(0), y(0);
            if (t < end) {
                x = *(device const half4*)(kb + t * DH + col);
                y = *(device const half4*)(vb + t * DH + col);
            }
            *(threadgroup half4*)(keys + row * ld + col) = x;
            *(threadgroup half4*)(vals + row * ld + col) = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int n = 0; n < 2; ++n) {
            auto dot_tile = make_filled_simdgroup_matrix<float, 8, 8>(0);
            for (int j = 0; j < matrices; ++j) {
                simdgroup_half8x8 kt;
                simdgroup_load(kt, keys + n * 8 * ld + j * 8, ld, 0, true);
                simdgroup_multiply_accumulate(dot_tile, qr[j], kt, dot_tile);
            }
            simdgroup_store(dot_tile, s + n * 8, tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < 8; ++r) {
            int key = k0 + int(lane);
            bool valid = lane < tile && key < end && (!CAUSAL || key <= qg + r);
            float score = valid ? s[r * tile + lane] * scale : -INFINITY;
            float latest = max(m[r], simd_max(score));
            float alpha = isfinite(m[r]) ? fast::exp2(m[r] - latest) : 0;
            float prob = valid ? fast::exp2(score - latest) : 0;
            m[r] = latest;
            sum[r] = sum[r] * alpha + simd_sum(prob);
            if (lane == 0) dg[r * 9] = alpha;
            if (lane < tile) pr[r * tile + lane] = half(prob);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 factor;
        simdgroup_load(factor, dg, 8);
        for (int j = 0; j < matrices; ++j) simdgroup_multiply(accum[j], factor, accum[j]);
        for (int n = 0; n < 2; ++n) {
            simdgroup_half8x8 pp;
            simdgroup_load(pp, pr + n * 8, tile);
            for (int j = 0; j < matrices; ++j) {
                simdgroup_half8x8 vv;
                simdgroup_load(vv, vals + n * 8 * ld + j * 8, ld);
                simdgroup_multiply_accumulate(accum[j], pp, vv, accum[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int r = 0; r < 8; ++r) {
        if (lane == 0) dg[r * 9] = 1.0f / max(sum[r], 1e-20f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv;
    simdgroup_load(inv, dg, 8);
    for (int j = 0; j < matrices; j += 2) {
        simdgroup_multiply(accum[j], inv, accum[j]);
        simdgroup_multiply(accum[j + 1], inv, accum[j + 1]);
        simdgroup_store(accum[j], s, tile);
        simdgroup_store(accum[j + 1], s + 8, tile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < tile) {
            for (int r = 0; r < 8; ++r) {
                int t = qg + r;
                if (t < p.length) {
                    out[size_t(p.start + t) * row_stride + h * DH + j * 8 + lane] = half(s[r * tile + lane]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define ASR_FLASH_SIGNATURE device const half*, device const half*, device const half*, device half*, \
    constant AsrAttention&, uint2, uint, uint, uint
template [[host_name("asr_audio_flash")]] kernel void asr_flash<64, false>(ASR_FLASH_SIGNATURE);
template [[host_name("asr_text_flash")]] kernel void asr_flash<128, true>(ASR_FLASH_SIGNATURE);
