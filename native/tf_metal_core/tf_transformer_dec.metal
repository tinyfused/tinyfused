// SPDX-License-Identifier: MIT
// tinyfused Unified Zero-Sync GPU Transformer Decoder Kernels (Metal 3 / Metal 4)
// Single source of truth serving Whisper (small/medium/turbo/distil-large-v3),
// Florence-2 (BART Post-LN), Moonshine, and future encoder-decoder models.
//
// Features:
//   - MAX_DEC_CTX = 1024 (supports both Whisper 448 and Florence-2 1024 contexts)
//   - Specialized CAP = 1 (16 rows/TG), CAP = 3 (8 rows/TG), CAP = 5 & 8 (4 rows/TG)
//   - Fused tok_emb + pos_emb (Whisper/Moonshine) and + layernorm_embedding (Florence-2)
//   - Safe in-place LayerNorm / RMSNorm, RoPE, fused LN+Q8 GEMV, Q8/FP16/Q4 GEMV
//   - Zero-copy indirect beam KV cache + Split-K=8 multi-beam cross-attention (FP16 & Q8)
//   - Zero-CPU-sync GPU Whisper (timestamp/suppression/CT2 beam) and Florence-2
//     (no_repeat_ngram/HF beam) logit filter + beam commit kernels.

#include <metal_stdlib>
using namespace metal;

constant bool DEC_HAS_BIAS [[function_constant(0)]];

#define MAX_BEAMS   8
#define MAX_DEC_CTX 1024
#define MAX_FIN_HYP 16
#define XATTN_SPLIT 8

inline float dec_gelu_exact(float x) {
    float z = x * 0.70710678118654752440f;
    float a = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
               + t * (-1.453152027f + t * 1.061405429f))));
    float erf_a = 1.0f - poly * exp(-a * a);
    float erf_z = (z >= 0.0f) ? erf_a : -erf_a;
    return 0.5f * x * (1.0f + erf_z);
}

inline float dec_gelu_tanh(float x) {
    float t = 0.7978845608f * (x + 0.044715f * x * x * x);
    float e = exp(-2.0f * fabs(t));
    float th = (t >= 0.0f) ? ((1.0f - e) / (1.0f + e)) : ((e - 1.0f) / (1.0f + e));
    return 0.5f * x * (1.0f + th);
}

inline float dec_silu(float x) {
    float e = exp(-fabs(x));
    return x * ((x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e)));
}

// Must match tfmetal::DecState in native/tf_metal_core/tf_transformer_dec_state.h byte-for-byte!
struct DecState {
    int pos;
    int step;
    int max_steps;
    int prompt_len;
    int beam_size;
    int active_beams;
    int done;
    int n_finished;
    // tf_fl_beam_commit: finished texts that end the search (early_stopping=True), 0 for
    // early_stopping=False, -1 for "never".
    int target_finished;
    float length_penalty;
    // Whisper token / timestamp rule parameters
    int eot_id;
    int no_ts_id;
    int ts_begin_id;
    int blank_tok_id;
    int use_ts_rules;
    int suppress_blank;
    int max_init_ts;
    // Generic HuggingFace / Florence-2 decoder rule parameters
    int eos_id;
    int no_repeat_ngram;
    // >= 0: the first new token (HF forced_bos_token_id), else -1. A host may put it at the end of
    // dec_prompt itself. Then nothing is forced, and the length penalty still counts it as new.
    int forced_bos_id;
    int ping;
    int best_fin_idx;
    int forced_eos_at_max;  // 1: only eos_id on the last step
    int eot_ranks;          // Whisper's beam search: how many of the best candidates may end a text

    int   cur_tok[MAX_BEAMS];
    float beam_score[MAX_BEAMS];
    int   seq_len[MAX_BEAMS];

    float fin_score[MAX_FIN_HYP];
    float fin_cum_lp[MAX_FIN_HYP];
    int   fin_len[MAX_FIN_HYP];

    int    out_tokens[2][MAX_BEAMS][MAX_DEC_CTX];
    int    fin_tokens[MAX_FIN_HYP][MAX_DEC_CTX];
    int8_t kv_map[2][MAX_BEAMS][MAX_DEC_CTX];
};

// =========================================================================
// 1. TOKEN + POSITIONAL EMBEDDING (PREFILL & DECODE)

// =========================================================================

struct DecEmbedParams {
    int D;
    int M;           // L_prompt in prefill mode, unused in decode mode
    int pos_offset;  // 0 in prefill mode
    int pos_type;    // 0 = abs_pos (Whisper/Florence-2), 1 = RoPE (Moonshine)
    int is_prefill;  // 1 = prefill prompt_tokens[0..M-1], 0 = decode st->cur_tok[0..active_beams-1]
};

kernel void tf_dec_embed(
    device const DecState* st     [[buffer(0)]],
    device const int* prompt_toks [[buffer(1)]],
    device const half* tok_emb    [[buffer(2)]],  // [V, D] fp16
    device const float* pos_emb   [[buffer(3)]],  // [max_ctx, D] fp32
    device float* h_res           [[buffer(4)]],  // [M, D] fp32
    constant DecEmbedParams& p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])        // x = d [0..D), y = b [0..M)
{
    if (!p.is_prefill && st->done) return;
    int d = int(gid.x);
    int b = int(gid.y);
    int M = p.is_prefill ? p.M : st->active_beams;
    if (d >= p.D || b >= M) return;

    int tok = p.is_prefill ? prompt_toks[b] : st->cur_tok[b];
    int pos = p.is_prefill ? (p.pos_offset + b) : st->pos;
    float v = float(tok_emb[(size_t)tok * p.D + d]);
    if (p.pos_type == 0) {
        v += pos_emb[pos * p.D + d];
    }
    h_res[b * p.D + d] = v;
}

// =========================================================================
// 1. FUSED TOKEN + POSITIONAL EMBEDDING + LAYERNORM_EMBEDDING (BART Post-LN)

// =========================================================================

struct DecEmbedLnParams {
    int D;
    int M;           // prompt_len in prefill mode
    int pos_offset;  // 0 in prefill mode
    int is_prefill;  // 1 = prefill prompt_tokens[0..M-1], 0 = decode st->cur_tok[0..active_beams-1]
    int do_ln;       // 1 = apply layernorm_embedding (Florence-2 BART), 0 = raw sum
    float eps;
};

// Grid: (M_or_active_beams, 1, 1), 128 threads (6 elems/thread for D=768)
kernel void tf_dec_embed_ln(
    device const DecState* st     [[buffer(0)]],
    device const int* prompt_toks [[buffer(1)]],
    device const half* tok_emb    [[buffer(2)]], // [V, D] fp16
    device const float* pos_emb   [[buffer(3)]], // [MAX_DEC_CTX, D] fp32 (offset+2 pre-sliced!)
    device const float* ln_w      [[buffer(4)]], // [D]
    device const float* ln_b      [[buffer(5)]], // [D]
    device float* h_res           [[buffer(6)]], // [M, D] fp32
    constant DecEmbedLnParams& p  [[buffer(7)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) // 0..127
{
    if (!p.is_prefill && st->done) return;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (int(b) >= M) return;

    int D = p.D;
    int tok = p.is_prefill ? prompt_toks[b] : st->cur_tok[b];
    int pos = p.is_prefill ? (p.pos_offset + int(b)) : st->pos;
    int n_iter = (D + 127) >> 7;

    float vals[16];
    float sum = 0.0f, sum2 = 0.0f;
    for (int it = 0; it < n_iter; ++it) {
        int d = it * 128 + int(tid);
        if (d < D) {
            float v = float(tok_emb[(size_t)tok * D + d]) + pos_emb[(size_t)pos * D + d];
            vals[it] = v;
            sum += v;
            sum2 += v * v;
        }
    }

    if (p.do_ln == 0) {
        for (int it = 0; it < n_iter; ++it) {
            int d = it * 128 + int(tid);
            if (d < D) h_res[(size_t)b * D + d] = vals[it];
        }
        return;
    }

    threadgroup float s_sum[4], s_sum2[4];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    if ((tid & 31) == 0) { s_sum[tid >> 5] = sum; s_sum2[tid >> 5] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float ts2 = s_sum2[0] + s_sum2[1] + s_sum2[2] + s_sum2[3];
        float mean = ts / float(D);
        float var = max(ts2 / float(D) - mean * mean, 0.0f);
        s_sum[0] = mean;
        s_sum2[0] = rsqrt(var + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    for (int it = 0; it < n_iter; ++it) {
        int d = it * 128 + int(tid);
        if (d < D) h_res[(size_t)b * D + d] = (vals[it] - mean) * inv * ln_w[d] + ln_b[d];
    }
}

// =========================================================================
// 2. DECODER LAYERNORM (Safe IN-PLACE for Post-LN!)

// =========================================================================

struct DecNormParams {
    int D;
    int M;
    int norm_type; // 0 = LayerNorm, 1 = RMSNorm
    int is_prefill;
    float eps;
};

kernel void tf_dec_norm(
    device const DecState* st [[buffer(0)]],
    device const float* x     [[buffer(1)]],
    device const float* w     [[buffer(2)]],
    device const float* b_vec [[buffer(3)]],
    device float* y           [[buffer(4)]], // may alias x safely!
    constant DecNormParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (!p.is_prefill && st->done) return;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (int(row) >= M) return;

    device const float* xr = x + (size_t)row * p.D;
    device float* yr = y + (size_t)row * p.D;

    float sum = 0.0f, sum2 = 0.0f;
    for (int i = int(tid); i < p.D; i += int(tpg)) {
        float v = xr[i];
        sum += v;
        sum2 += v * v;
    }
    threadgroup float s_sum[32], s_sum2[32];
    sum = simd_sum(sum); sum2 = simd_sum(sum2);
    uint sg = tid >> 5;
    if ((tid & 31) == 0) { s_sum[sg] = sum; s_sum2[sg] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float ts = 0.0f, ts2 = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ts += s_sum[j]; ts2 += s_sum2[j]; }
        if (p.norm_type == 0) {
            float mean = ts / float(p.D);
            float var = max(ts2 / float(p.D) - mean * mean, 0.0f);
            s_sum[0] = mean;
            s_sum2[0] = rsqrt(var + p.eps);
        } else {
            s_sum[0] = 0.0f;
            s_sum2[0] = rsqrt(ts2 / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = s_sum[0], inv = s_sum2[0];
    if (p.norm_type == 0) {
        for (int i = int(tid); i < p.D; i += int(tpg)) {
            yr[i] = (xr[i] - mean) * inv * w[i] + b_vec[i];
        }
    } else {
        for (int i = int(tid); i < p.D; i += int(tpg)) {
            yr[i] = xr[i] * inv * w[i];
        }
    }
}

// =========================================================================
// 3. BATCHED MULTI-BEAM VECTORIZED GEMV (Q8_g32 & FP16; CAP = 1, 3, 5, 8)
//    Reads weights ONCE from DRAM across ALL B active beams simultaneously!

// =========================================================================

struct DecGemvParams {
    int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off;
};

inline void dec_gemv_store_epi(
    int epi, int n, int b, int pos, float val,
    constant DecGemvParams& p,
    device float* Y,
    device half* self_K,
    device half* self_V)
{
    if (epi == 0) {
        Y[(size_t)b * p.N + n] = val;
    } else if (epi == 1) {
        Y[(size_t)b * p.N + n] += val;
    } else if (epi == 2) {
        Y[(size_t)b * p.N + n] = dec_gelu_exact(val);
    } else if (epi == 3) {
        Y[(size_t)b * p.N + n] = dec_gelu_tanh(val);
    } else if (epi == 4) {
        Y[(size_t)b * p.N + n] = dec_silu(val);
    } else if (epi == 5) {
        int D = p.D;
        if (n < D) {
            Y[(size_t)b * D + n] = val;
        } else if (n < 2 * D) {
            int dn = n - D;
            int h = dn / p.Dh;
            int dh = dn - h * p.Dh;
            int kv_b = p.is_prefill ? 0 : b;
            int kv_t = p.is_prefill ? b : pos;
            size_t idx = (((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh + dh;
            self_K[idx] = half(val);
        } else {
            int dn = n - 2 * D;
            int h = dn / p.Dh;
            int dh = dn - h * p.Dh;
            int kv_b = p.is_prefill ? 0 : b;
            int kv_t = p.is_prefill ? b : pos;
            size_t idx = (((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh + dh;
            self_V[idx] = half(val);
        }
    }
}

template <int CAP>
kernel void tf_dec_gemv_q8(
    device const DecState* st [[buffer(0)]],
    device const float* X     [[buffer(1)]],
    device const char* Wq     [[buffer(2)]],
    device const half* Ws     [[buffer(3)]],
    device const float* bias  [[buffer(4)]],
    device float* Y           [[buffer(5)]],
    device half* self_K       [[buffer(6)]],
    device half* self_V       [[buffer(7)]],
    constant DecGemvParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int K = p.K;
    int nGroups = K >> 5;
    int k_end256 = K & ~255;

    if (CAP == 1) {
        // 4 rows/simdgroup (16 rows/TG), 8 weights/lane (uint2 load, 1 scale load per 8 weights!)
        int n0 = int(tgid) * 16 + int(sgid) * 4;
        if (n0 >= p.N) return;
        int nr = min(4, p.N - n0);
        device const float* x0 = X + (size_t)p.b_off * K;
        device const char* w0 = Wq + (size_t)n0 * K;
        device const half* s0 = Ws + (size_t)n0 * nGroups;
        device const char* w1 = (nr > 1) ? (w0 + K) : w0;
        device const half* s1 = (nr > 1) ? (s0 + nGroups) : s0;
        device const char* w2 = (nr > 2) ? (w0 + 2 * K) : w0;
        device const half* s2 = (nr > 2) ? (s0 + 2 * nGroups) : s0;
        device const char* w3 = (nr > 3) ? (w0 + 3 * K) : w0;
        device const half* s3 = (nr > 3) ? (s0 + 3 * nGroups) : s0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (nr == 4) {
            for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
                int g = gk >> 5;
                float4 xlo = *(device const float4*)(x0 + gk);
                float4 xhi = *(device const float4*)(x0 + gk + 4);
                uint2 u0 = *(device const uint2*)(w0 + gk);
                uint2 u1 = *(device const uint2*)(w1 + gk);
                uint2 u2 = *(device const uint2*)(w2 + gk);
                uint2 u3 = *(device const uint2*)(w3 + gk);
                acc0 += float(s0[g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
                acc1 += float(s1[g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi));
                acc2 += float(s2[g]) * (dot(float4(as_type<char4>(u2.x)), xlo) + dot(float4(as_type<char4>(u2.y)), xhi));
                acc3 += float(s3[g]) * (dot(float4(as_type<char4>(u3.x)), xlo) + dot(float4(as_type<char4>(u3.y)), xhi));
            }
            for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
                int g = gk >> 5;
                float4 xv = *(device const float4*)(x0 + gk);
                acc0 += float(s0[g]) * dot(float4(*(device const char4*)(w0 + gk)), xv);
                acc1 += float(s1[g]) * dot(float4(*(device const char4*)(w1 + gk)), xv);
                acc2 += float(s2[g]) * dot(float4(*(device const char4*)(w2 + gk)), xv);
                acc3 += float(s3[g]) * dot(float4(*(device const char4*)(w3 + gk)), xv);
            }
        } else {
            for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
                int g = gk >> 5;
                float4 xlo = *(device const float4*)(x0 + gk);
                float4 xhi = *(device const float4*)(x0 + gk + 4);
                uint2 u0 = *(device const uint2*)(w0 + gk);
                acc0 += float(s0[g]) * (dot(float4(as_type<char4>(u0.x)), xlo) + dot(float4(as_type<char4>(u0.y)), xhi));
                if (nr > 1) {
                    uint2 u1 = *(device const uint2*)(w1 + gk);
                    acc1 += float(s1[g]) * (dot(float4(as_type<char4>(u1.x)), xlo) + dot(float4(as_type<char4>(u1.y)), xhi));
                }
                if (nr > 2) {
                    uint2 u2 = *(device const uint2*)(w2 + gk);
                    acc2 += float(s2[g]) * (dot(float4(as_type<char4>(u2.x)), xlo) + dot(float4(as_type<char4>(u2.y)), xhi));
                }
            }
            for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
                int g = gk >> 5;
                float4 xv = *(device const float4*)(x0 + gk);
                acc0 += float(s0[g]) * dot(float4(*(device const char4*)(w0 + gk)), xv);
                if (nr > 1) acc1 += float(s1[g]) * dot(float4(*(device const char4*)(w1 + gk)), xv);
                if (nr > 2) acc2 += float(s2[g]) * dot(float4(*(device const char4*)(w2 + gk)), xv);
            }
        }
        float v0 = simd_sum(acc0) + (DEC_HAS_BIAS ? bias[n0] : 0.0f);
        float v1 = (nr > 1) ? (simd_sum(acc1) + (DEC_HAS_BIAS ? bias[n0 + 1] : 0.0f)) : 0.0f;
        float v2 = (nr > 2) ? (simd_sum(acc2) + (DEC_HAS_BIAS ? bias[n0 + 2] : 0.0f)) : 0.0f;
        float v3 = (nr > 3) ? (simd_sum(acc3) + (DEC_HAS_BIAS ? bias[n0 + 3] : 0.0f)) : 0.0f;
        if (lane == 0) {
            int pos = st->pos;
            dec_gemv_store_epi(p.epi, n0, p.b_off, pos, v0, p, Y, self_K, self_V);
            if (nr > 1) dec_gemv_store_epi(p.epi, n0 + 1, p.b_off, pos, v1, p, Y, self_K, self_V);
            if (nr > 2) dec_gemv_store_epi(p.epi, n0 + 2, p.b_off, pos, v2, p, Y, self_K, self_V);
            if (nr > 3) dec_gemv_store_epi(p.epi, n0 + 3, p.b_off, pos, v3, p, Y, self_K, self_V);
        }
        return;
    }

    if (CAP == 3 || CAP == 5) {
        // 2 rows/simdgroup (8 rows/TG), 8 weights/lane (uint2 load, 1 scale load per 8 weights!)
        int n0 = int(tgid) * 8 + int(sgid) * 2;
        if (n0 >= p.N) return;
        int n1 = n0 + 1;
        bool has1 = (n1 < p.N);
        device const char* w0 = Wq + (size_t)n0 * K;
        device const half* s0 = Ws + (size_t)n0 * nGroups;
        device const char* w1 = has1 ? (w0 + K) : w0;
        device const half* s1 = has1 ? (s0 + nGroups) : s0;

        float a0[CAP], a1[CAP];
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

        for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
            int g = gk >> 5;
            float4 xlo[CAP], xhi[CAP];
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    device const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    xlo[b] = *(device const float4*)(xb);
                    xhi[b] = *(device const float4*)(xb + 4);
                } else {
                    xlo[b] = float4(0.0f);
                    xhi[b] = float4(0.0f);
                }
            }
            uint2 u0 = *(device const uint2*)(w0 + gk);
            float sc0 = float(s0[g]);
            float4 w0lo = float4(as_type<char4>(u0.x));
            float4 w0hi = float4(as_type<char4>(u0.y));
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) a0[b] += sc0 * (dot(w0lo, xlo[b]) + dot(w0hi, xhi[b]));
            }
            if (has1) {
                uint2 u1 = *(device const uint2*)(w1 + gk);
                float sc1 = float(s1[g]);
                float4 w1lo = float4(as_type<char4>(u1.x));
                float4 w1hi = float4(as_type<char4>(u1.y));
                _Pragma("unroll")
                for (int b = 0; b < CAP; ++b) {
                    if (b < B) a1[b] += sc1 * (dot(w1lo, xlo[b]) + dot(w1hi, xhi[b]));
                }
            }
        }
        for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
            int g = gk >> 5;
            float sc0 = float(s0[g]);
            float4 wv0 = float4(*(device const char4*)(w0 + gk)) * sc0;
            float4 wv1 = has1 ? (float4(*(device const char4*)(w1 + gk)) * float(s1[g])) : float4(0.0f);
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float4 xv = *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk);
                    a0[b] += dot(wv0, xv);
                    if (has1) a1[b] += dot(wv1, xv);
                }
            }
        }
        float b0 = DEC_HAS_BIAS ? bias[n0] : 0.0f;
        float b1 = (has1 && DEC_HAS_BIAS) ? bias[n1] : 0.0f;
        int pos = st->pos;
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                float r0 = simd_sum(a0[b]) + b0;
                float r1 = has1 ? (simd_sum(a1[b]) + b1) : 0.0f;
                if (lane == 0) {
                    dec_gemv_store_epi(p.epi, n0, p.b_off + b, pos, r0, p, Y, self_K, self_V);
                    if (has1) dec_gemv_store_epi(p.epi, n1, p.b_off + b, pos, r1, p, Y, self_K, self_V);
                }
            }
        }
        return;
    }

    int n = int(tgid) * 4 + int(sgid);
    if (n >= p.N) return;

    device const char* w_row = Wq + (size_t)n * K;
    device const half* s_row = Ws + (size_t)n * nGroups;
    float acc[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
        int g = gk >> 5;
        uint2 u0 = *(device const uint2*)(w_row + gk);
        float sc = float(s_row[g]);
        float4 wlo = float4(as_type<char4>(u0.x));
        float4 whi = float4(as_type<char4>(u0.y));
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                device const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                acc[b] += sc * (dot(wlo, *(device const float4*)(xb)) + dot(whi, *(device const float4*)(xb + 4)));
            }
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
        float sc = float(s_row[gk >> 5]);
        float4 wv = float4(*(device const char4*)(w_row + gk)) * sc;
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                acc[b] += dot(wv, *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk));
            }
        }
    }

    float bv = DEC_HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = simd_sum(acc[b]) + bv;
            if (lane == 0) dec_gemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
        }
    }
}

template <int CAP>
kernel void tf_dec_gemv_f16(
    device const DecState* st [[buffer(0)]],
    device const float* X     [[buffer(1)]],
    device const half* W      [[buffer(2)]],
    device const float* bias  [[buffer(3)]],
    device float* Y           [[buffer(4)]],
    device half* self_K       [[buffer(5)]],
    device half* self_V       [[buffer(6)]],
    constant DecGemvParams& p [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int K = p.K;
    int k_end256 = K & ~255;

    if (CAP == 1) {
        int n0 = int(tgid) * 16 + int(sgid) * 4;
        if (n0 >= p.N) return;
        int nr = min(4, p.N - n0);
        device const float* x0 = X + (size_t)p.b_off * K;
        device const half* w0 = W + (size_t)n0 * K;
        device const half* w1 = (nr > 1) ? (w0 + K) : w0;
        device const half* w2 = (nr > 2) ? (w0 + 2 * K) : w0;
        device const half* w3 = (nr > 3) ? (w0 + 3 * K) : w0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (nr == 4) {
            for (int gk = int(lane) * 4; gk < K; gk += 128) {
                float4 xv = *(device const float4*)(x0 + gk);
                acc0 += dot(float4(*(device const half4*)(w0 + gk)), xv);
                acc1 += dot(float4(*(device const half4*)(w1 + gk)), xv);
                acc2 += dot(float4(*(device const half4*)(w2 + gk)), xv);
                acc3 += dot(float4(*(device const half4*)(w3 + gk)), xv);
            }
        } else {
            for (int gk = int(lane) * 4; gk < K; gk += 128) {
                float4 xv = *(device const float4*)(x0 + gk);
                acc0 += dot(float4(*(device const half4*)(w0 + gk)), xv);
                if (nr > 1) acc1 += dot(float4(*(device const half4*)(w1 + gk)), xv);
                if (nr > 2) acc2 += dot(float4(*(device const half4*)(w2 + gk)), xv);
            }
        }
        float v0 = simd_sum(acc0) + (DEC_HAS_BIAS ? bias[n0] : 0.0f);
        float v1 = (nr > 1) ? (simd_sum(acc1) + (DEC_HAS_BIAS ? bias[n0 + 1] : 0.0f)) : 0.0f;
        float v2 = (nr > 2) ? (simd_sum(acc2) + (DEC_HAS_BIAS ? bias[n0 + 2] : 0.0f)) : 0.0f;
        float v3 = (nr > 3) ? (simd_sum(acc3) + (DEC_HAS_BIAS ? bias[n0 + 3] : 0.0f)) : 0.0f;
        if (lane == 0) {
            int pos = st->pos;
            dec_gemv_store_epi(p.epi, n0, p.b_off, pos, v0, p, Y, self_K, self_V);
            if (nr > 1) dec_gemv_store_epi(p.epi, n0 + 1, p.b_off, pos, v1, p, Y, self_K, self_V);
            if (nr > 2) dec_gemv_store_epi(p.epi, n0 + 2, p.b_off, pos, v2, p, Y, self_K, self_V);
            if (nr > 3) dec_gemv_store_epi(p.epi, n0 + 3, p.b_off, pos, v3, p, Y, self_K, self_V);
        }
        return;
    }

    if (CAP == 3 || CAP == 5) {
        // 2 rows/SG (8 rows/TG) with 128-bit half8 loads!
        int n0 = int(tgid) * 8 + int(sgid) * 2;
        if (n0 >= p.N) return;
        int n1 = n0 + 1;
        bool has1 = (n1 < p.N);
        device const half* w0 = W + (size_t)n0 * K;
        device const half* w1 = has1 ? (w0 + K) : w0;

        float a0[CAP], a1[CAP];
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

        for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
            float4 xlo[CAP], xhi[CAP];
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    device const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    xlo[b] = *(device const float4*)(xb);
                    xhi[b] = *(device const float4*)(xb + 4);
                } else {
                    xlo[b] = float4(0.0f);
                    xhi[b] = float4(0.0f);
                }
            }
            uint4 r0 = *(device const uint4*)(w0 + gk);
            float4 w0lo = float4(as_type<half4>(r0.xy));
            float4 w0hi = float4(as_type<half4>(r0.zw));
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) a0[b] += dot(w0lo, xlo[b]) + dot(w0hi, xhi[b]);
            }
            if (has1) {
                uint4 r1 = *(device const uint4*)(w1 + gk);
                float4 w1lo = float4(as_type<half4>(r1.xy));
                float4 w1hi = float4(as_type<half4>(r1.zw));
                _Pragma("unroll")
                for (int b = 0; b < CAP; ++b) {
                    if (b < B) a1[b] += dot(w1lo, xlo[b]) + dot(w1hi, xhi[b]);
                }
            }
        }
        for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
            float4 wv0 = float4(*(device const half4*)(w0 + gk));
            float4 wv1 = has1 ? float4(*(device const half4*)(w1 + gk)) : float4(0.0f);
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float4 xv = *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk);
                    a0[b] += dot(wv0, xv);
                    if (has1) a1[b] += dot(wv1, xv);
                }
            }
        }
        float b0 = DEC_HAS_BIAS ? bias[n0] : 0.0f;
        float b1 = (has1 && DEC_HAS_BIAS) ? bias[n1] : 0.0f;
        int pos = st->pos;
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                float r0 = simd_sum(a0[b]) + b0;
                float r1 = has1 ? (simd_sum(a1[b]) + b1) : 0.0f;
                if (lane == 0) {
                    dec_gemv_store_epi(p.epi, n0, p.b_off + b, pos, r0, p, Y, self_K, self_V);
                    if (has1) dec_gemv_store_epi(p.epi, n1, p.b_off + b, pos, r1, p, Y, self_K, self_V);
                }
            }
        }
        return;
    }

    int n = int(tgid) * 4 + int(sgid);
    if (n >= p.N) return;

    device const half* w_row = W + (size_t)n * K;
    float acc[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
        uint4 raw = *(device const uint4*)(w_row + gk);
        float4 wlo = float4(as_type<half4>(raw.xy));
        float4 whi = float4(as_type<half4>(raw.zw));
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                device const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                acc[b] += dot(wlo, *(device const float4*)(xb)) + dot(whi, *(device const float4*)(xb + 4));
            }
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
        float4 wv = float4(*(device const half4*)(w_row + gk));
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                acc[b] += dot(wv, *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk));
            }
        }
    }

    float bv = DEC_HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = simd_sum(acc[b]) + bv;
            if (lane == 0) dec_gemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
        }
    }
}

// =========================================================================
// 3a. BF12: 12-BIT WEIGHTS + CSR ESCAPE LIST (25% smaller than FP16). tfmetal::Bf12Policy decides
//     whether other mantissas are rounded to 7 bits or become escapes, so that no bit is lost.
//     2-plane compressed BF12 layout adapted to IEEE FP16:
//       - 1s + 4e[0..15] + 7m = 12 bits/weight (2-plane: W_hi8 [N, K] + W_lo4 [N, K/2])
//       - Escapes (|w| >= 2.0 and, if p.exact, every weight that would be rounded) store 0x000 (+0.0h)
//         in the 12-bit stream and exact FP16 in the tiny CSR escape table!
//       - 100% branchless main K-loop, ZERO scale factors, 10x tighter than Q8!
// =========================================================================

struct Bf12PackParams {
    int N, K, esc_cap, exact;
};

struct Bf12RawEsc {
    int row;
    ushort col;
    ushort val_bits;
};

kernel void tf_dec_pack_bf12(
    device const ushort* src      [[buffer(0)]], // [N, K] raw fp16 bits
    device uchar*        W_hi8    [[buffer(1)]], // [N, K]
    device uchar*        W_lo4    [[buffer(2)]], // [N, K/2]
    device atomic_uint*  esc_cnt  [[buffer(3)]], // [1]
    device Bf12RawEsc*   esc_raw  [[buffer(4)]], // [esc_cap]
    constant Bf12PackParams& p    [[buffer(5)]],
    uint gid [[thread_position_in_grid]])        // pair index [0 .. N*(K/2))
{
    int K2 = p.K >> 1;
    uint total = uint(p.N) * uint(K2);
    if (gid >= total) return;

    int row = int(gid) / K2;
    int col0 = (int(gid) - row * K2) << 1;
    ushort2 w = *(device const ushort2*)(src + (size_t)gid * 2);

    uchar hi0, lo0, hi1, lo1;
    {
        uint h32 = uint(w.x);
        uint exp = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u || (p.exact != 0 && hr != h32)) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < p.esc_cap) esc_raw[slot] = { row, ushort(col0), w.x };
            hi0 = 0u; lo0 = 0u;
        } else {
            hi0 = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo0 = uchar((hr >> 3) & 0xFu);
        }
    }
    {
        uint h32 = uint(w.y);
        uint exp = (h32 >> 10) & 0x1Fu;
        uint rb  = 3u + ((h32 >> 3) & 1u);
        uint hr  = (h32 + rb) & ~7u;
        uint hre = (hr >> 10) & 0x1Fu;
        if (exp >= 16u || hre >= 16u || (p.exact != 0 && hr != h32)) {
            uint slot = atomic_fetch_add_explicit(esc_cnt, 1u, memory_order_relaxed);
            if (int(slot) < p.esc_cap) esc_raw[slot] = { row, ushort(col0 + 1), w.y };
            hi1 = 0u; lo1 = 0u;
        } else {
            hi1 = uchar(((hr >> 8) & 0x80u) | ((hr >> 7) & 0x7Fu));
            lo1 = uchar((hr >> 3) & 0xFu);
        }
    }
    W_hi8[(size_t)gid * 2 + 0] = hi0;
    W_hi8[(size_t)gid * 2 + 1] = hi1;
    W_lo4[(size_t)gid]         = uchar(lo0 | (lo1 << 4));
}

inline float4 dec_unpack_bf12_x4(uchar4 hi, ushort lo16) {
    ushort4 h    = ushort4(hi);
    ushort4 nib  = ushort4(lo16 & 0xFu, (lo16 >> 4) & 0xFu, (lo16 >> 8) & 0xFu, (lo16 >> 12) & 0xFu);
    ushort4 bits = ((h & 0x80u) << 8) | ((h & 0x7Fu) << 7) | (nib << 3);
    return float4(as_type<half4>(bits));
}

struct DecBf12Params {
    DecGemvParams base;
    int n_esc;
    int pad0;
};

template <int CAP>
kernel void tf_dec_gemv_bf12(
    device const DecState* st     [[buffer(0)]],
    device const float* X         [[buffer(1)]],
    device const uchar* W_hi8     [[buffer(2)]],
    device const uchar* W_lo4     [[buffer(3)]],
    device const int* esc_ptr     [[buffer(4)]],
    device const ushort* esc_col  [[buffer(5)]],
    device const half* esc_val    [[buffer(6)]],
    device const float* bias      [[buffer(7)]],
    device float* Y               [[buffer(8)]],
    device half* self_K           [[buffer(9)]],
    device half* self_V           [[buffer(10)]],
    constant DecBf12Params& bp    [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constant DecGemvParams& p = bp.base;
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int K = p.K;
    int K2 = K >> 1;
    int k_end512 = K & ~511;
    int k_end256 = K & ~255;

    if (CAP == 1) {
        // 2 rows/SG (8 rows/TG), 16 weights/lane (128-bit uint4 hi8 + 64-bit uint2 lo4!)
        int n0 = int(tgid) * 8 + int(sgid) * 2;
        if (n0 >= p.N) return;
        int n1 = n0 + 1;
        bool has1 = (n1 < p.N);
        device const float* x0  = X + (size_t)p.b_off * K;
        device const uchar* wh0 = W_hi8 + (size_t)n0 * K;
        device const uchar* wl0 = W_lo4 + (size_t)n0 * K2;
        device const uchar* wh1 = has1 ? (wh0 + K)  : wh0;
        device const uchar* wl1 = has1 ? (wl0 + K2) : wl0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int gk = int(lane) * 16; gk < k_end512; gk += 512) {
            device const float* xp = x0 + gk;
            float4 xq0 = *(device const float4*)(xp);
            float4 xq1 = *(device const float4*)(xp + 4);
            float4 xq2 = *(device const float4*)(xp + 8);
            float4 xq3 = *(device const float4*)(xp + 12);
            int gk2 = gk >> 1;
            uint4 h0 = *(device const uint4*)(wh0 + gk);
            uint2 l0 = *(device const uint2*)(wl0 + gk2);
            acc0 += dot(dec_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0.x & 0xFFFFu)), xq0)
                  + dot(dec_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0.x >> 16)),      xq1)
                  + dot(dec_unpack_bf12_x4(as_type<uchar4>(h0.z), ushort(l0.y & 0xFFFFu)), xq2)
                  + dot(dec_unpack_bf12_x4(as_type<uchar4>(h0.w), ushort(l0.y >> 16)),      xq3);
            if (has1) {
                uint4 h1 = *(device const uint4*)(wh1 + gk);
                uint2 l1 = *(device const uint2*)(wl1 + gk2);
                acc1 += dot(dec_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1.x & 0xFFFFu)), xq0)
                      + dot(dec_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1.x >> 16)),      xq1)
                      + dot(dec_unpack_bf12_x4(as_type<uchar4>(h1.z), ushort(l1.y & 0xFFFFu)), xq2)
                      + dot(dec_unpack_bf12_x4(as_type<uchar4>(h1.w), ushort(l1.y >> 16)),      xq3);
            }
        }
        for (int gk = k_end512 + int(lane) * 8; gk < k_end256; gk += 256) {
            float4 xlo = *(device const float4*)(x0 + gk);
            float4 xhi = *(device const float4*)(x0 + gk + 4);
            int gk2 = gk >> 1;
            uint2 h0 = *(device const uint2*)(wh0 + gk);
            uint  l0 = *(device const uint*)(wl0 + gk2);
            acc0 += dot(dec_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0 & 0xFFFFu)), xlo)
                  + dot(dec_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0 >> 16)),     xhi);
            if (has1) {
                uint2 h1 = *(device const uint2*)(wh1 + gk);
                uint  l1 = *(device const uint*)(wl1 + gk2);
                acc1 += dot(dec_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1 & 0xFFFFu)), xlo)
                      + dot(dec_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1 >> 16)),     xhi);
            }
        }
        for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
            float4 xv = *(device const float4*)(x0 + gk);
            int gk2 = gk >> 1;
            uchar4 h0 = *(device const uchar4*)(wh0 + gk);
            ushort l0 = *(device const ushort*)(wl0 + gk2);
            acc0 += dot(dec_unpack_bf12_x4(h0, l0), xv);
            if (has1) {
                uchar4 h1 = *(device const uchar4*)(wh1 + gk);
                ushort l1 = *(device const ushort*)(wl1 + gk2);
                acc1 += dot(dec_unpack_bf12_x4(h1, l1), xv);
            }
        }
        float v0 = simd_sum(acc0) + (DEC_HAS_BIAS ? bias[n0] : 0.0f);
        float v1 = has1 ? (simd_sum(acc1) + (DEC_HAS_BIAS ? bias[n1] : 0.0f)) : 0.0f;
        if (lane == 0) {
            if (bp.n_esc != 0) {
                for (int e = esc_ptr[n0], ee = esc_ptr[n0 + 1]; e < ee; ++e) v0 += float(esc_val[e]) * x0[esc_col[e]];
                if (has1) {
                    for (int e = esc_ptr[n1], ee = esc_ptr[n1 + 1]; e < ee; ++e) v1 += float(esc_val[e]) * x0[esc_col[e]];
                }
            }
            int pos = st->pos;
            dec_gemv_store_epi(p.epi, n0, p.b_off, pos, v0, p, Y, self_K, self_V);
            if (has1) dec_gemv_store_epi(p.epi, n1, p.b_off, pos, v1, p, Y, self_K, self_V);
        }
        return;
    }

    if (CAP == 3 || CAP == 5) {
        // 2 rows/SG (8 rows/TG), 8 weights/lane (uint2 hi8 + uint lo4!)
        int n0 = int(tgid) * 8 + int(sgid) * 2;
        if (n0 >= p.N) return;
        int n1 = n0 + 1;
        bool has1 = (n1 < p.N);
        device const uchar* wh0 = W_hi8 + (size_t)n0 * K;
        device const uchar* wl0 = W_lo4 + (size_t)n0 * K2;
        device const uchar* wh1 = has1 ? (wh0 + K)  : wh0;
        device const uchar* wl1 = has1 ? (wl0 + K2) : wl0;

        float a0[CAP], a1[CAP];
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; }

        for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
            float4 xlo[CAP], xhi[CAP];
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    device const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                    xlo[b] = *(device const float4*)(xb);
                    xhi[b] = *(device const float4*)(xb + 4);
                } else {
                    xlo[b] = float4(0.0f);
                    xhi[b] = float4(0.0f);
                }
            }
            int gk2 = gk >> 1;
            uint2 h0 = *(device const uint2*)(wh0 + gk);
            uint  l0 = *(device const uint*)(wl0 + gk2);
            float4 w0lo = dec_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0 & 0xFFFFu));
            float4 w0hi = dec_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0 >> 16));
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) a0[b] += dot(w0lo, xlo[b]) + dot(w0hi, xhi[b]);
            }
            if (has1) {
                uint2 h1 = *(device const uint2*)(wh1 + gk);
                uint  l1 = *(device const uint*)(wl1 + gk2);
                float4 w1lo = dec_unpack_bf12_x4(as_type<uchar4>(h1.x), ushort(l1 & 0xFFFFu));
                float4 w1hi = dec_unpack_bf12_x4(as_type<uchar4>(h1.y), ushort(l1 >> 16));
                _Pragma("unroll")
                for (int b = 0; b < CAP; ++b) {
                    if (b < B) a1[b] += dot(w1lo, xlo[b]) + dot(w1hi, xhi[b]);
                }
            }
        }
        for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
            int gk2 = gk >> 1;
            float4 wv0 = dec_unpack_bf12_x4(*(device const uchar4*)(wh0 + gk), *(device const ushort*)(wl0 + gk2));
            float4 wv1 = has1 ? dec_unpack_bf12_x4(*(device const uchar4*)(wh1 + gk), *(device const ushort*)(wl1 + gk2)) : float4(0.0f);
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float4 xv = *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk);
                    a0[b] += dot(wv0, xv);
                    if (has1) a1[b] += dot(wv1, xv);
                }
            }
        }
        float b0 = DEC_HAS_BIAS ? bias[n0] : 0.0f;
        float b1 = (has1 && DEC_HAS_BIAS) ? bias[n1] : 0.0f;
        int pos = st->pos;
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                float r0 = simd_sum(a0[b]) + b0;
                float r1 = has1 ? (simd_sum(a1[b]) + b1) : 0.0f;
                if (lane == 0) {
                    if (bp.n_esc != 0) {
                        device const float* xb = X + (size_t)(p.b_off + b) * K;
                        for (int e = esc_ptr[n0], ee = esc_ptr[n0 + 1]; e < ee; ++e) r0 += float(esc_val[e]) * xb[esc_col[e]];
                        if (has1) {
                            for (int e = esc_ptr[n1], ee = esc_ptr[n1 + 1]; e < ee; ++e) r1 += float(esc_val[e]) * xb[esc_col[e]];
                        }
                    }
                    dec_gemv_store_epi(p.epi, n0, p.b_off + b, pos, r0, p, Y, self_K, self_V);
                    if (has1) dec_gemv_store_epi(p.epi, n1, p.b_off + b, pos, r1, p, Y, self_K, self_V);
                }
            }
        }
        return;
    }

    int n = int(tgid) * 4 + int(sgid);
    if (n >= p.N) return;
    device const uchar* wh = W_hi8 + (size_t)n * K;
    device const uchar* wl = W_lo4 + (size_t)n * K2;
    float acc[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    for (int gk = int(lane) * 8; gk < k_end256; gk += 256) {
        int gk2 = gk >> 1;
        uint2 h0 = *(device const uint2*)(wh + gk);
        uint  l0 = *(device const uint*)(wl + gk2);
        float4 wlo = dec_unpack_bf12_x4(as_type<uchar4>(h0.x), ushort(l0 & 0xFFFFu));
        float4 whi = dec_unpack_bf12_x4(as_type<uchar4>(h0.y), ushort(l0 >> 16));
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) {
                device const float* xb = X + (size_t)(p.b_off + b) * K + gk;
                acc[b] += dot(wlo, *(device const float4*)(xb)) + dot(whi, *(device const float4*)(xb + 4));
            }
        }
    }
    for (int gk = k_end256 + int(lane) * 4; gk < K; gk += 128) {
        int gk2 = gk >> 1;
        float4 wv = dec_unpack_bf12_x4(*(device const uchar4*)(wh + gk), *(device const ushort*)(wl + gk2));
        _Pragma("unroll")
        for (int b = 0; b < CAP; ++b) {
            if (b < B) acc[b] += dot(wv, *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk));
        }
    }
    float bv = DEC_HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = simd_sum(acc[b]) + bv;
            if (lane == 0) {
                if (bp.n_esc != 0) {
                    device const float* xb = X + (size_t)(p.b_off + b) * K;
                    for (int e = esc_ptr[n], ee = esc_ptr[n + 1]; e < ee; ++e) v += float(esc_val[e]) * xb[esc_col[e]];
                }
                dec_gemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
            }
        }
    }
}

template [[host_name("tf_dec_gemv_q8_b1")]]  kernel void tf_dec_gemv_q8<1>(device const DecState*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_q8_b3")]]  kernel void tf_dec_gemv_q8<3>(device const DecState*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_q8_b5")]]  kernel void tf_dec_gemv_q8<5>(device const DecState*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_q8_b8")]]  kernel void tf_dec_gemv_q8<8>(device const DecState*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);

template [[host_name("tf_dec_gemv_f16_b1")]] kernel void tf_dec_gemv_f16<1>(device const DecState*, device const float*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_f16_b3")]] kernel void tf_dec_gemv_f16<3>(device const DecState*, device const float*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_f16_b5")]] kernel void tf_dec_gemv_f16<5>(device const DecState*, device const float*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_f16_b8")]] kernel void tf_dec_gemv_f16<8>(device const DecState*, device const float*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);

template [[host_name("tf_dec_gemv_bf12_b1")]] kernel void tf_dec_gemv_bf12<1>(device const DecState*, device const float*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const float*, device float*, device half*, device half*, constant DecBf12Params&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_bf12_b3")]] kernel void tf_dec_gemv_bf12<3>(device const DecState*, device const float*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const float*, device float*, device half*, device half*, constant DecBf12Params&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_bf12_b5")]] kernel void tf_dec_gemv_bf12<5>(device const DecState*, device const float*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const float*, device float*, device half*, device half*, constant DecBf12Params&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_bf12_b8")]] kernel void tf_dec_gemv_bf12<8>(device const DecState*, device const float*, device const uchar*, device const uchar*, device const int*, device const ushort*, device const half*, device const float*, device float*, device half*, device half*, constant DecBf12Params&, uint, uint, uint, uint);

// Q4_g32 Multi-Beam Decoder GEMV (Whisper optional quantization)
template <int CAP>
kernel void tf_dec_gemv_q4(
    device const DecState* st [[buffer(0)]],
    device const float* X     [[buffer(1)]],
    device const uchar* Wq    [[buffer(2)]],  // [N, K/2] packed nibbles (+8)
    device const half* Ws     [[buffer(3)]],  // [N, K/32] fp16 scales
    device const float* bias  [[buffer(4)]],
    device float* Y           [[buffer(5)]],
    device half* self_K       [[buffer(6)]],
    device half* self_V       [[buffer(7)]],
    constant DecGemvParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int K = p.K;
    int nGroups = K >> 5;
    int g_in_chunk = int(lane >> 3);
    int k4_in_g    = int(lane & 7) << 2;
    int nChunks    = (K + 127) >> 7;

    if (CAP == 1) {
        int n0 = int(tgid) * 8 + int(sgid) * 2;
        if (n0 >= p.N) return;
        int n1 = n0 + 1;
        bool has1 = (n1 < p.N);
        device const float* x0 = X + (size_t)p.b_off * K;
        device const uchar* w0 = Wq + (size_t)n0 * (K >> 1);
        device const half*  s0 = Ws + (size_t)n0 * nGroups;
        device const uchar* w1 = has1 ? (Wq + (size_t)n1 * (K >> 1)) : w0;
        device const half*  s1 = has1 ? (Ws + (size_t)n1 * nGroups) : s0;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int ch = 0; ch < nChunks; ++ch) {
            int gk = (ch << 7) + (g_in_chunk << 5) + k4_in_g;
            if (gk < K) {
                int g = gk >> 5;
                float4 xv = *(device const float4*)(x0 + gk);
                uchar2 pb0 = *(device const uchar2*)(w0 + (gk >> 1));
                float4 wv0 = float4(float(int(pb0.x & 15) - 8), float(int(pb0.x >> 4) - 8),
                                    float(int(pb0.y & 15) - 8), float(int(pb0.y >> 4) - 8));
                acc0 += float(s0[g]) * dot(wv0, xv);
                if (has1) {
                    uchar2 pb1 = *(device const uchar2*)(w1 + (gk >> 1));
                    float4 wv1 = float4(float(int(pb1.x & 15) - 8), float(int(pb1.x >> 4) - 8),
                                        float(int(pb1.y & 15) - 8), float(int(pb1.y >> 4) - 8));
                    acc1 += float(s1[g]) * dot(wv1, xv);
                }
            }
        }
        float v0 = simd_sum(acc0) + (DEC_HAS_BIAS ? bias[n0] : 0.0f);
        float v1 = has1 ? (simd_sum(acc1) + (DEC_HAS_BIAS ? bias[n1] : 0.0f)) : 0.0f;
        if (lane == 0) {
            int pos = st->pos;
            dec_gemv_store_epi(p.epi, n0, p.b_off, pos, v0, p, Y, self_K, self_V);
            if (has1) dec_gemv_store_epi(p.epi, n1, p.b_off, pos, v1, p, Y, self_K, self_V);
        }
        return;
    }

    int n = int(tgid) * 4 + int(sgid);
    if (n >= p.N) return;

    device const uchar* w_row = Wq + (size_t)n * (K >> 1);
    device const half*  s_row = Ws + (size_t)n * nGroups;
    float acc[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    for (int ch = 0; ch < nChunks; ++ch) {
        int gk = (ch << 7) + (g_in_chunk << 5) + k4_in_g;
        if (gk < K) {
            float sc = float(s_row[gk >> 5]);
            uchar2 pb = *(device const uchar2*)(w_row + (gk >> 1));
            float4 wv = float4(
                float(int(pb.x & 15) - 8), float(int(pb.x >> 4) - 8),
                float(int(pb.y & 15) - 8), float(int(pb.y >> 4) - 8)) * sc;
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    acc[b] += dot(wv, *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk));
                }
            }
        }
    }

    float bv = DEC_HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = simd_sum(acc[b]) + bv;
            if (lane == 0) {
                dec_gemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
            }
        }
    }
}



template [[host_name("tf_dec_gemv_q4_b1")]]  kernel void tf_dec_gemv_q4<1>(device const DecState*, device const float*, device const uchar*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_q4_b3")]]  kernel void tf_dec_gemv_q4<3>(device const DecState*, device const float*, device const uchar*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_q4_b5")]]  kernel void tf_dec_gemv_q4<5>(device const DecState*, device const float*, device const uchar*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_gemv_q4_b8")]]  kernel void tf_dec_gemv_q4<8>(device const DecState*, device const float*, device const uchar*, device const half*, device const float*, device float*, device half*, device half*, constant DecGemvParams&, uint, uint, uint, uint);

// =========================================================================
// 3b. FUSED LAYERNORM/RMSNORM + Q8_g32 / FP16 GEMV (cuts 36 dispatches/tok on small, 72 on medium!)
//     Computes exact mean/inv_std per beam in registers from L1 cache (~0.05 us),
//     eliminating intermediate b_dec_norm writes and GPU dispatch barriers!

// =========================================================================

struct DecLnGemvParams {
    int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off, norm_type;
    float eps;
};

inline void dec_lngemv_store_epi(
    int epi, int n, int b, int pos, float val,
    constant DecLnGemvParams& p,
    device float* Y,
    device half* self_K,
    device half* self_V)
{
    if (epi == 0) {
        Y[(size_t)b * p.N + n] = val;
    } else if (epi == 1) {
        Y[(size_t)b * p.N + n] += val;
    } else if (epi == 2) {
        Y[(size_t)b * p.N + n] = dec_gelu_exact(val);
    } else if (epi == 3) {
        Y[(size_t)b * p.N + n] = dec_gelu_tanh(val);
    } else if (epi == 4) {
        Y[(size_t)b * p.N + n] = dec_silu(val);
    } else if (epi == 5) {
        int D = p.D;
        if (n < D) {
            Y[(size_t)b * D + n] = val;
        } else if (n < 2 * D) {
            int dn = n - D;
            int h = dn / p.Dh, dh = dn - h * p.Dh;
            int kv_b = p.is_prefill ? 0 : b;
            int kv_t = p.is_prefill ? b : pos;
            self_K[(((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh + dh] = half(val);
        } else {
            int dn = n - 2 * D;
            int h = dn / p.Dh, dh = dn - h * p.Dh;
            int kv_b = p.is_prefill ? 0 : b;
            int kv_t = p.is_prefill ? b : pos;
            self_V[(((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh + dh] = half(val);
        }
    }
}

template <int CAP>
kernel void tf_dec_ln_gemv_q8(
    device const DecState* st  [[buffer(0)]],
    device const float* X      [[buffer(1)]],  // unnormalized h_res [M, K]
    device const float* ln_w   [[buffer(2)]],  // [K]
    device const float* ln_b   [[buffer(3)]],  // [K]
    device const char* Wq      [[buffer(4)]],  // [N, K]
    device const half* Ws      [[buffer(5)]],  // [N, K/32]
    device const float* bias   [[buffer(6)]],  // [N]
    device float* Y            [[buffer(7)]],
    device half* self_K        [[buffer(8)]],
    device half* self_V        [[buffer(9)]],
    constant DecLnGemvParams& p [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int B_total = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, B_total - p.b_off);
    if (B <= 0) return;

    int K = p.K;
    int nGroups = K >> 5;
    int g_in_chunk = int(lane >> 3);
    int k4_in_g    = int(lane & 7) << 2;
    int nChunks    = (K + 127) >> 7;

    // Step 1: Compute per-beam mean & inv_std in registers from L1 cache (~0.05 us!)
    float mean_b[CAP], inv_b[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            device const float* xb = X + (size_t)(p.b_off + b) * K;
            float s1 = 0.0f, s2 = 0.0f;
            for (int gk = int(lane) * 4; gk < K; gk += 128) {
                float4 v = *(device const float4*)(xb + gk);
                s1 += v.x + v.y + v.z + v.w;
                s2 += dot(v, v);
            }
            s1 = simd_sum(s1);
            s2 = simd_sum(s2);
            if (p.norm_type == 0) {
                float m = s1 / float(K);
                float var = max(s2 / float(K) - m * m, 0.0f);
                mean_b[b] = m;
                inv_b[b]  = rsqrt(var + p.eps);
            } else {
                mean_b[b] = 0.0f;
                inv_b[b]  = rsqrt(s2 / float(K) + p.eps);
            }
        } else {
            mean_b[b] = 0.0f; inv_b[b] = 1.0f;
        }
    }

    if (CAP == 1) {
        int n0 = int(tgid) * 8 + int(sgid) * 2;
        if (n0 >= p.N) return;
        int n1 = n0 + 1;
        bool has1 = (n1 < p.N);
        device const float* x0 = X + (size_t)p.b_off * K;
        device const char* w0 = Wq + (size_t)n0 * K;
        device const half* s0 = Ws + (size_t)n0 * nGroups;
        device const char* w1 = has1 ? (Wq + (size_t)n1 * K) : w0;
        device const half* s1 = has1 ? (Ws + (size_t)n1 * nGroups) : s0;

        float acc0 = 0.0f, acc1 = 0.0f;
        float m0 = mean_b[0], inv0 = inv_b[0];
        for (int ch = 0; ch < nChunks; ++ch) {
            int gk = (ch << 7) + (g_in_chunk << 5) + k4_in_g;
            if (gk < K) {
                int g = gk >> 5;
                float4 raw = *(device const float4*)(x0 + gk);
                float4 lw  = *(device const float4*)(ln_w + gk);
                float4 xv  = (p.norm_type == 0)
                    ? ((raw - m0) * inv0 * lw + *(device const float4*)(ln_b + gk))
                    : (raw * inv0 * lw);
                acc0 += float(s0[g]) * dot(float4(*(device const char4*)(w0 + gk)), xv);
                if (has1) {
                    acc1 += float(s1[g]) * dot(float4(*(device const char4*)(w1 + gk)), xv);
                }
            }
        }
        float v0 = simd_sum(acc0) + (DEC_HAS_BIAS ? bias[n0] : 0.0f);
        float v1 = has1 ? (simd_sum(acc1) + (DEC_HAS_BIAS ? bias[n1] : 0.0f)) : 0.0f;
        if (lane == 0) {
            int pos = st->pos;
            dec_lngemv_store_epi(p.epi, n0, p.b_off, pos, v0, p, Y, self_K, self_V);
            if (has1) dec_lngemv_store_epi(p.epi, n1, p.b_off, pos, v1, p, Y, self_K, self_V);
        }
        return;
    }

    int n = int(tgid) * 4 + int(sgid);
    if (n >= p.N) return;
    device const char* w_row = Wq + (size_t)n * K;
    device const half* s_row = Ws + (size_t)n * nGroups;
    float acc[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) acc[b] = 0.0f;

    for (int ch = 0; ch < nChunks; ++ch) {
        int gk = (ch << 7) + (g_in_chunk << 5) + k4_in_g;
        if (gk < K) {
            float sc = float(s_row[gk >> 5]);
            float4 wv = float4(*(device const char4*)(w_row + gk)) * sc;
            float4 lw = *(device const float4*)(ln_w + gk);
            float4 lb = (p.norm_type == 0) ? *(device const float4*)(ln_b + gk) : float4(0.0f);
            float4 w_eff = wv * lw;
            float  b_term = dot(wv, lb);
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float4 raw = *(device const float4*)(X + (size_t)(p.b_off + b) * K + gk);
                    acc[b] += dot(w_eff, (raw - mean_b[b]) * inv_b[b]) + b_term;
                }
            }
        }
    }

    float bv = DEC_HAS_BIAS ? bias[n] : 0.0f;
    int pos = st->pos;
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            float v = simd_sum(acc[b]) + bv;
            if (lane == 0) {
                dec_lngemv_store_epi(p.epi, n, p.b_off + b, pos, v, p, Y, self_K, self_V);
            }
        }
    }
}

template [[host_name("tf_dec_ln_gemv_q8_b1")]] kernel void tf_dec_ln_gemv_q8<1>(device const DecState*, device const float*, device const float*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecLnGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_ln_gemv_q8_b3")]] kernel void tf_dec_ln_gemv_q8<3>(device const DecState*, device const float*, device const float*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecLnGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_ln_gemv_q8_b5")]] kernel void tf_dec_ln_gemv_q8<5>(device const DecState*, device const float*, device const float*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecLnGemvParams&, uint, uint, uint, uint);
template [[host_name("tf_dec_ln_gemv_q8_b8")]] kernel void tf_dec_ln_gemv_q8<8>(device const DecState*, device const float*, device const float*, device const float*, device const char*, device const half*, device const float*, device float*, device half*, device half*, constant DecLnGemvParams&, uint, uint, uint, uint);

// =========================================================================
// 4. OPTIONAL ROPE KERNEL (for Moonshine / Llama-style decoders; pos_type==1)

// =========================================================================

struct RopeParams {
    int D, H, Dh, max_ctx, rope_dims, is_prefill, M;
    float theta;
};

kernel void tf_dec_apply_rope(
    device const DecState* st [[buffer(0)]],
    device float* Q           [[buffer(1)]],
    device half* self_K       [[buffer(2)]],
    constant RopeParams& p    [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) // x = pair [0..rope_dims/2), y = h [0..H), z = b [0..M)
{
    if (!p.is_prefill && st->done) return;
    int pair = int(gid.x), h = int(gid.y), b = int(gid.z);
    int rdim = (p.rope_dims > 0) ? p.rope_dims : p.Dh;
    int M = p.is_prefill ? p.M : st->active_beams;
    if (pair >= (rdim >> 1) || h >= p.H || b >= M) return;

    int pos = p.is_prefill ? b : st->pos;
    float inv_freq = pow(p.theta, -2.0f * float(pair) / float(rdim));
    float ang = float(pos) * inv_freq;
    float c = cos(ang), s = sin(ang);

    int d0 = pair * 2, d1 = pair * 2 + 1;
    int q_off = b * p.D + h * p.Dh;
    float q0 = Q[q_off + d0], q1 = Q[q_off + d1];
    Q[q_off + d0] = q0 * c - q1 * s;
    Q[q_off + d1] = q0 * s + q1 * c;

    int kv_b = p.is_prefill ? 0 : b;
    int kv_t = p.is_prefill ? b : pos;
    size_t k_off = (((size_t)kv_b * p.H + h) * p.max_ctx + kv_t) * p.Dh;
    float k0 = float(self_K[k_off + d0]), k1 = float(self_K[k_off + d1]);
    self_K[k_off + d0] = half(k0 * c - k1 * s);
    self_K[k_off + d1] = half(k0 * s + k1 * c);
}

// =========================================================================
// 4. CAUSAL SELF-ATTENTION (PREFILL & ZERO-COPY INDIRECT-BEAM DECODE)

// =========================================================================

struct SelfAttnParams {
    int D, H, Dh, max_ctx, is_prefill, M;
    float scale;
};

kernel void tf_dec_self_attn(
    device const DecState* st  [[buffer(0)]],
    device const float* Q      [[buffer(1)]],
    device const half* self_K  [[buffer(2)]],
    device const half* self_V  [[buffer(3)]],
    device float* Out          [[buffer(4)]],
    constant SelfAttnParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int h = int(tgid.x), b = int(tgid.y);
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M) return;

    int cur_pos = p.is_prefill ? b : st->pos;
    int ping = st->ping;
    int d0 = int(lane), d1 = int(lane) + 32;
    bool v0 = (d0 < p.Dh), v1 = (d1 < p.Dh);

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2e = p.scale * LOG2E;

    device const float* qb = Q + (size_t)b * p.D + h * p.Dh;
    float q0 = v0 ? (qb[d0] * scale_log2e) : 0.0f;
    float q1 = v1 ? (qb[d1] * scale_log2e) : 0.0f;

    float m_sg = -INFINITY, l_sg = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int t = int(sgid); t <= cur_pos; t += 4) {
        int src_b = p.is_prefill ? 0 : ((t == cur_pos) ? b : int(st->kv_map[ping][b][t]));
        size_t kv_off = (((size_t)src_b * p.H + h) * p.max_ctx + t) * p.Dh;
        float k0 = v0 ? float(self_K[kv_off + d0]) : 0.0f;
        float k1 = v1 ? float(self_K[kv_off + d1]) : 0.0f;
        float score = simd_sum(q0 * k0 + q1 * k1);
        float val0 = v0 ? float(self_V[kv_off + d0]) : 0.0f;
        float val1 = v1 ? float(self_V[kv_off + d1]) : 0.0f;

        if (m_sg == -INFINITY) {
            m_sg = score;
            l_sg = 1.0f;
            o0 = val0;
            o1 = val1;
        } else if (score > m_sg) {
            float alpha = fast::exp2(clamp(m_sg - score, -115.0f, 0.0f));
            l_sg = l_sg * alpha + 1.0f;
            m_sg = score;
            o0 = fma(o0, alpha, val0);
            o1 = fma(o1, alpha, val1);
        } else {
            float w = fast::exp2(clamp(score - m_sg, -115.0f, 0.0f));
            l_sg += w;
            o0 = fma(w, val0, o0);
            o1 = fma(w, val1, o1);
        }
    }

    threadgroup float s_m[4], s_l[4], s_o[4 * 64];
    if (lane == 0) { s_m[sgid] = m_sg; s_l[sgid] = l_sg; }
    if (v0) s_o[sgid * 64 + d0] = o0;
    if (v1) s_o[sgid * 64 + d1] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgid == 0) {
        float mg = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
        float lg = 0.0f, og0 = 0.0f, og1 = 0.0f;
        for (int s = 0; s < 4; ++s) {
            if (s_l[s] > 0.0f) {
                float w = fast::exp2(clamp(s_m[s] - mg, -115.0f, 0.0f));
                lg += s_l[s] * w;
                if (v0) og0 = fma(s_o[s * 64 + d0], w, og0);
                if (v1) og1 = fma(s_o[s * 64 + d1], w, og1);
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        device float* ob = Out + (size_t)b * p.D + h * p.Dh;
        if (v0) ob[d0] = og0 * inv_l;
        if (v1) ob[d1] = og1 * inv_l;
    }
}

// =========================================================================
// 5. SPLIT-K MULTI-BEAM CROSS-ATTENTION (FP16 & Q8_g32 xKV)

// =========================================================================

struct CrossAttnParams {
    int D, H, Dh, enc_len, is_prefill, M, xkv_q8;
    float scale;
};

template <int CAP>
kernel void tf_dec_cross_attn_split(
    device const DecState* st   [[buffer(0)]],
    device const float* Q       [[buffer(1)]],
    device const void* xK       [[buffer(2)]],
    device const half* xK_s     [[buffer(3)]],
    device const void* xV       [[buffer(4)]],
    device const half* xV_s     [[buffer(5)]],
    device float* partials      [[buffer(6)]],
    constant CrossAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (!p.is_prefill && st->done) return;
    int split = int(tgid.x), h = int(tgid.y), b0 = int(tgid.z) * CAP;
    int M = p.is_prefill ? p.M : st->active_beams;
    int B = min(CAP, M - b0);
    if (h >= p.H || B <= 0) return;

    int chunk = (p.enc_len + XATTN_SPLIT - 1) / XATTN_SPLIT;
    int t_start = split * chunk;
    int t_end   = min(t_start + chunk, p.enc_len);

    int d0 = int(lane), d1 = int(lane) + 32;
    bool v0 = (d0 < p.Dh), v1 = (d1 < p.Dh);

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2e = p.scale * LOG2E;

    float q0[CAP], q1[CAP], m_sg[CAP], l_sg[CAP], o0[CAP], o1[CAP];
    _Pragma("unroll")
    for (int b = 0; b < CAP; ++b) {
        if (b < B) {
            device const float* qb = Q + (size_t)(b0 + b) * p.D + h * p.Dh;
            q0[b] = v0 ? (qb[d0] * scale_log2e) : 0.0f;
            q1[b] = v1 ? (qb[d1] * scale_log2e) : 0.0f;
        } else { q0[b] = 0.0f; q1[b] = 0.0f; }
        m_sg[b] = -INFINITY; l_sg[b] = 0.0f; o0[b] = 0.0f; o1[b] = 0.0f;
    }

    size_t h_base = (size_t)h * p.enc_len;
    if (p.xkv_q8 == 0) {
        device const half* xKh = ((device const half*)xK) + h_base * p.Dh;
        device const half* xVh = ((device const half*)xV) + h_base * p.Dh;
        for (int t = t_start + int(sgid); t < t_end; t += 4) {
            size_t off = (size_t)t * p.Dh;
            float k0 = v0 ? float(xKh[off + d0]) : 0.0f;
            float k1 = v1 ? float(xKh[off + d1]) : 0.0f;
            float val0 = v0 ? float(xVh[off + d0]) : 0.0f;
            float val1 = v1 ? float(xVh[off + d1]) : 0.0f;
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = simd_sum(q0[b] * k0 + q1[b] * k1);
                    if (m_sg[b] == -INFINITY) {
                        m_sg[b] = score;
                        l_sg[b] = 1.0f;
                        o0[b] = val0;
                        o1[b] = val1;
                    } else if (score > m_sg[b]) {
                        float alpha = fast::exp2(clamp(m_sg[b] - score, -115.0f, 0.0f));
                        l_sg[b] = l_sg[b] * alpha + 1.0f;
                        m_sg[b] = score;
                        o0[b] = fma(o0[b], alpha, val0);
                        o1[b] = fma(o1[b], alpha, val1);
                    } else {
                        float w = fast::exp2(clamp(score - m_sg[b], -115.0f, 0.0f));
                        l_sg[b] += w;
                        o0[b] = fma(w, val0, o0[b]);
                        o1[b] = fma(w, val1, o1[b]);
                    }
                }
            }
        }
    } else {
        device const char* xKh  = ((device const char*)xK) + h_base * p.Dh;
        device const half* xKsh = xK_s + h_base * 2;
        device const char* xVh  = ((device const char*)xV) + h_base * p.Dh;
        device const half* xVsh = xV_s + h_base * 2;
        for (int t = t_start + int(sgid); t < t_end; t += 4) {
            size_t off = (size_t)t * p.Dh, soff = (size_t)t * 2;
            float ks0 = float(xKsh[soff + 0]), ks1 = float(xKsh[soff + 1]);
            float vs0 = float(xVsh[soff + 0]), vs1 = float(xVsh[soff + 1]);
            float k0 = v0 ? (float(xKh[off + d0]) * ks0) : 0.0f;
            float k1 = v1 ? (float(xKh[off + d1]) * ks1) : 0.0f;
            float val0 = v0 ? (float(xVh[off + d0]) * vs0) : 0.0f;
            float val1 = v1 ? (float(xVh[off + d1]) * vs1) : 0.0f;
            _Pragma("unroll")
            for (int b = 0; b < CAP; ++b) {
                if (b < B) {
                    float score = simd_sum(q0[b] * k0 + q1[b] * k1);
                    if (m_sg[b] == -INFINITY) {
                        m_sg[b] = score;
                        l_sg[b] = 1.0f;
                        o0[b] = val0;
                        o1[b] = val1;
                    } else if (score > m_sg[b]) {
                        float alpha = fast::exp2(clamp(m_sg[b] - score, -115.0f, 0.0f));
                        l_sg[b] = l_sg[b] * alpha + 1.0f;
                        m_sg[b] = score;
                        o0[b] = fma(o0[b], alpha, val0);
                        o1[b] = fma(o1[b], alpha, val1);
                    } else {
                        float w = fast::exp2(clamp(score - m_sg[b], -115.0f, 0.0f));
                        l_sg[b] += w;
                        o0[b] = fma(w, val0, o0[b]);
                        o1[b] = fma(w, val1, o1[b]);
                    }
                }
            }
        }
    }

    threadgroup float s_m[4], s_l[4], s_o[4 * 64];
    for (int b = 0; b < B; ++b) {
        if (lane == 0) { s_m[sgid] = m_sg[b]; s_l[sgid] = l_sg[b]; }
        if (v0) s_o[sgid * 64 + d0] = o0[b];
        if (v1) s_o[sgid * 64 + d1] = o1[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0) {
            float mg = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
            float lg = 0.0f, og0 = 0.0f, og1 = 0.0f;
            for (int s = 0; s < 4; ++s) {
                if (s_l[s] > 0.0f) {
                    float w = fast::exp2(clamp(s_m[s] - mg, -115.0f, 0.0f));
                    lg += s_l[s] * w;
                    if (v0) og0 = fma(s_o[s * 64 + d0], w, og0);
                    if (v1) og1 = fma(s_o[s * 64 + d1], w, og1);
                }
            }
            size_t po = (((size_t)(b0 + b) * p.H + h) * XATTN_SPLIT + split) * 66;
            if (v0) partials[po + d0] = og0;
            if (v1) partials[po + d1] = og1;
            if (lane == 0) { partials[po + 64] = mg; partials[po + 65] = lg; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("tf_dec_cross_attn_split_b1")]] kernel void tf_dec_cross_attn_split<1>(device const DecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CrossAttnParams&, uint3, uint, uint, uint);
template [[host_name("tf_dec_cross_attn_split_b3")]] kernel void tf_dec_cross_attn_split<3>(device const DecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CrossAttnParams&, uint3, uint, uint, uint);
template [[host_name("tf_dec_cross_attn_split_b5")]] kernel void tf_dec_cross_attn_split<5>(device const DecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CrossAttnParams&, uint3, uint, uint, uint);
template [[host_name("tf_dec_cross_attn_split_b8")]] kernel void tf_dec_cross_attn_split<8>(device const DecState*, device const float*, device const void*, device const half*, device const void*, device const half*, device float*, constant CrossAttnParams&, uint3, uint, uint, uint);

kernel void tf_dec_cross_attn_reduce(
    device const DecState* st    [[buffer(0)]],
    device const float* partials [[buffer(1)]],
    device float* Out            [[buffer(2)]],
    constant CrossAttnParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (!p.is_prefill && st->done) return;
    int h = int(tgid.x), b = int(tgid.y), d = int(tid);
    int M = p.is_prefill ? p.M : st->active_beams;
    if (h >= p.H || b >= M || d >= p.Dh) return;

    size_t base = ((size_t)b * p.H + h) * XATTN_SPLIT * 66;
    float mg = -INFINITY;
    for (int s = 0; s < XATTN_SPLIT; ++s) {
        if (partials[base + s * 66 + 65] > 0.0f) mg = max(mg, partials[base + s * 66 + 64]);
    }
    float lg = 0.0f, og = 0.0f;
    for (int s = 0; s < XATTN_SPLIT; ++s) {
        float ls = partials[base + s * 66 + 65];
        if (ls > 0.0f) {
            float w = fast::exp2(clamp(partials[base + s * 66 + 64] - mg, -115.0f, 0.0f));
            lg += ls * w;
            og = fma(partials[base + s * 66 + d], w, og);
        }
    }
    Out[(size_t)b * p.D + h * p.Dh + d] = (lg > 0.0f) ? (og / lg) : 0.0f;
}

// =========================================================================
// 7. WHISPER SOT NO-SPEECH PROBABILITY HELPER

// =========================================================================

struct SotProbParams { int vocab, no_speech_id; };

kernel void tf_wh_sot_no_speech_prob(
    device const float* sot_logits [[buffer(0)]],
    device float* out_prob         [[buffer(1)]],
    constant SotProbParams& p      [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    float mx = -INFINITY;
    for (int v = int(tid); v < p.vocab; v += int(tpg)) {
        mx = max(mx, sot_logits[v]);
    }
    threadgroup float s_mx[32], s_sum[32];
    mx = simd_max(mx);
    if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tpg >> 5;
    if (tid == 0) {
        float g = -INFINITY;
        for (uint j = 0; j < nsg; ++j) g = max(g, s_mx[j]);
        s_mx[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_mx[0];

    float sum = 0.0f;
    for (int v = int(tid); v < p.vocab; v += int(tpg)) {
        sum += exp(clamp(sot_logits[v] - gmax, -80.0f, 0.0f));
    }
    sum = simd_sum(sum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float ts = 0.0f;
        for (uint j = 0; j < nsg; ++j) ts += s_sum[j];
        float ns_val = sot_logits[p.no_speech_id];
        out_prob[0] = (ts > 0.0f) ? (exp(clamp(ns_val - gmax, -80.0f, 0.0f)) / ts) : 0.0f;
    }
}

// =========================================================================
// 8. GPU WHISPER LOGIT SUPPRESSION + TIMESTAMP RULES + EXACT 1-PASS TOP-K

// =========================================================================

struct FilterParams { int vocab; };

// Grid: (active_beams, 1, 1), threadsPerThreadgroup: (512, 1, 1) (16 simdgroups)
// Outputs top K_top = (beam_size == 1 ? 1 : 2*beam_size) candidates per beam!
kernel void tf_wh_logits_filter_topk(
    device const DecState* st        [[buffer(0)]],
    device float* logits             [[buffer(1)]], // [active_beams, vocab]
    device const uint8_t* sup_mask   [[buffer(2)]], // [vocab] 1=suppressed
    device float* cand_lp            [[buffer(3)]], // [MAX_BEAMS * 16]
    device int* cand_tok             [[buffer(4)]], // [MAX_BEAMS * 16]
    constant FilterParams& p         [[buffer(5)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || int(b) >= st->active_beams) return;

    int vocab = p.vocab;
    int step  = st->step;
    int ping  = st->ping;
    int ts_begin = st->ts_begin_id;
    int eot_id   = st->eot_id;
    int no_ts_id = st->no_ts_id;
    int blank_id = st->blank_tok_id;
    bool use_ts  = (st->use_ts_rules != 0);
    bool sup_blk = (st->suppress_blank != 0);
    int max_init = st->max_init_ts;

    // Inspect beam history for timestamp rules
    bool last_was_ts = false;
    bool penult_was_ts = true;
    int last_ts = -1;
    if (use_ts && step >= 1) {
        int lt = st->out_tokens[ping][b][step - 1];
        last_was_ts = (lt >= ts_begin);
        if (step >= 2) {
            penult_was_ts = (st->out_tokens[ping][b][step - 2] >= ts_begin);
        }
        // Find last timestamp token in [0..step-1]
        for (int i = step - 1; i >= 0; --i) {
            int tk = st->out_tokens[ping][b][i];
            if (tk >= ts_begin) { last_ts = tk; break; }
        }
    }
    int ts_min_allowed = -1;
    if (last_ts >= 0) {
        ts_min_allowed = (last_was_ts && !penult_was_ts) ? last_ts : (last_ts + 1);
    }

    device float* row = logits + (size_t)b * vocab;

    // Pass 1: Apply all static & dynamic masks and find global max
    float local_max = -INFINITY;
    for (int v = int(tid); v < vocab; v += 512) {
        float val = row[v];
        if (sup_mask[v] != 0) val = -INFINITY;
        if (step == 0 && sup_blk && (v == blank_id || v == eot_id)) val = -INFINITY;
        if (use_ts) {
            if (v == no_ts_id) val = -INFINITY;
            if (step == 0) {
                if (v < ts_begin) val = -INFINITY;
                if (max_init >= 0 && v > ts_begin + max_init) val = -INFINITY;
            }
            if (last_was_ts) {
                if (penult_was_ts && v >= ts_begin) val = -INFINITY;
                if (!penult_was_ts && v < eot_id) val = -INFINITY;
            }
            if (ts_min_allowed >= 0 && v >= ts_begin && v < ts_min_allowed) val = -INFINITY;
        }
        row[v] = val;
        local_max = max(local_max, val);
    }

    // Separate reduction arrays to avoid WAR races
    threadgroup float s_max1[16];
    threadgroup float s_sum_all[16];
    threadgroup float s_sum_ts[16];
    threadgroup float s_max_txt[16];

    local_max = simd_max(local_max);
    if (lane == 0) s_max1[sgid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float g = -INFINITY;
        for (int j = 0; j < 16; ++j) g = max(g, s_max1[j]);
        s_max1[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_max1[0];

    // Pass 2: sum_all, sum_ts, and max_text_logit (1 pass!)
    constexpr float LOG2E = 1.4426950408889634f;
    float sa = 0.0f, sts = 0.0f, mtxt = -INFINITY;
    for (int v = int(tid); v < vocab; v += 512) {
        float val = row[v];
        if (val > -1e30f) {
            float ev = fast::exp2(clamp((val - gmax) * LOG2E, -115.0f, 0.0f));
            sa += ev;
            if (v >= ts_begin) sts += ev;
            else mtxt = max(mtxt, val);
        }
    }
    sa   = simd_sum(sa);
    sts  = simd_sum(sts);
    mtxt = simd_max(mtxt);
    if (lane == 0) { s_sum_all[sgid] = sa; s_sum_ts[sgid] = sts; s_max_txt[sgid] = mtxt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_logZ[1];
    threadgroup int   s_force_ts[1];
    if (tid == 0) {
        float t_all = 0.0f, t_ts = 0.0f, t_mtxt = -INFINITY;
        for (int j = 0; j < 16; ++j) {
            t_all += s_sum_all[j];
            t_ts  += s_sum_ts[j];
            t_mtxt = max(t_mtxt, s_max_txt[j]);
        }
        bool fts = use_ts && (t_ts > 0.0f) && ((log(t_ts) + gmax) > t_mtxt);
        s_force_ts[0] = fts ? 1 : 0;
        float denom = fts ? t_ts : t_all;
        s_logZ[0] = (denom > 0.0f) ? (log(denom) + gmax) : gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool force_ts = (s_force_ts[0] != 0);
    float logZ = s_logZ[0];

    // Pass 3: Fast greedy argmax (beam_size == 1) vs exact 1-pass Top-K_top (beam_size > 1)
    if (st->beam_size == 1) {
        float bv = -INFINITY;
        int bi = -1;
        for (int v = int(tid); v < vocab; v += 512) {
            float val = row[v];
            if (force_ts && v < ts_begin) continue;
            if (val <= -1e30f) continue;
            float lp = val - logZ;
            if (lp > bv || (lp == bv && (bi < 0 || v < bi))) {
                bv = lp; bi = v;
            }
        }
        float sg_max = simd_max(bv);
        int match_id = (bv == sg_max && bi >= 0) ? bi : 0x7fffffff;
        int sg_win = simd_min(match_id);
        threadgroup float s_gv[16];
        threadgroup int   s_gi[16];
        if (lane == 0) { s_gv[sgid] = sg_max; s_gi[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gbv = -INFINITY;
            int gbi = -1;
            for (int j = 0; j < 16; ++j) {
                if (s_gi[j] >= 0 && (s_gv[j] > gbv || (s_gv[j] == gbv && (gbi < 0 || s_gi[j] < gbi)))) {
                    gbv = s_gv[j]; gbi = s_gi[j];
                }
            }
            cand_lp[b * 16]  = gbv;
            cand_tok[b * 16] = gbi;
        }
        return;
    }

    int K_top = min(16, 2 * st->beam_size);
    float tv[16];
    int   ti[16];
    for (int k = 0; k < K_top; ++k) { tv[k] = -INFINITY; ti[k] = -1; }

    for (int v = int(tid); v < vocab; v += 512) {
        float val = row[v];
        if (force_ts && v < ts_begin) continue;
        if (val <= -1e30f) continue;
        float lp = val - logZ;
        if (lp > tv[K_top - 1]) {
            int pos_ins = K_top - 1;
            while (pos_ins > 0 && lp > tv[pos_ins - 1]) {
                tv[pos_ins] = tv[pos_ins - 1];
                ti[pos_ins] = ti[pos_ins - 1];
                pos_ins--;
            }
            tv[pos_ins] = lp;
            ti[pos_ins] = v;
        }
    }

    // K_top rounds of exact global max across 512 threads (ZERO DRAM reads!)
    threadgroup float s_kv_a[16], s_kv_b[16];
    threadgroup int   s_ki_a[16], s_ki_b[16];
    threadgroup int   s_win_tok[1];

    int ptr = 0;
    for (int k = 0; k < K_top; ++k) {
        float my_v = (ptr < K_top) ? tv[ptr] : -INFINITY;
        int   my_i = (ptr < K_top) ? ti[ptr] : -1;

        // Simdgroup argmax (deterministic tie-break: smallest token id)
        float sg_max = simd_max(my_v);
        int match_id = (my_v == sg_max && my_i >= 0) ? my_i : 0x7fffffff;
        int sg_win = simd_min(match_id);

        bool even = ((k & 1) == 0);
        if (lane == 0) {
            if (even) { s_kv_a[sgid] = sg_max; s_ki_a[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
            else      { s_kv_b[sgid] = sg_max; s_ki_b[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = -INFINITY;
            int bi = -1;
            for (int j = 0; j < 16; ++j) {
                float cv = even ? s_kv_a[j] : s_kv_b[j];
                int   ci = even ? s_ki_a[j] : s_ki_b[j];
                if (ci >= 0 && (cv > bv || (cv == bv && (bi < 0 || ci < bi)))) {
                    bv = cv; bi = ci;
                }
            }
            cand_lp[b * 16 + k]  = bv;
            cand_tok[b * 16 + k] = bi;
            s_win_tok[0] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ptr < K_top && ti[ptr] == s_win_tok[0]) {
            ptr++;
        }
    }
}

// =========================================================================
// 9. ZERO-SYNC GREEDY & BEAM-5 STATE COMMIT (1 TG of 128 threads, < 1 us!)

// =========================================================================

#define WH_FN    inline
#define WH_STATE device
#define WH_CAND  thread
#define WH_NEXT  threadgroup
// [beam rule] The same lines are in tf_transformer_dec.metal and tf_whisper_dec_cuda.cuh; a test compares them.
// One walk for both searches: from the best score down, ties in the order in which the candidates were made, until
// beam_size continuations are found. An end of text finishes if it is among the first eot_ranks candidates: the
// first beam_size for CTranslate2, all for openai-whisper. A used candidate gets the token -1.
WH_FN int wh_select(WH_STATE DecState* st, WH_CAND float* score, WH_CAND int* parent, WH_CAND int* token,
                    int count, WH_NEXT int* next_parent, WH_NEXT int* next_tok, WH_NEXT float* next_score)
{
    int kept = 0;
    for (int rank = 0; kept < st->beam_size; ++rank) {
        int best = -1;
        for (int j = 0; j < count; ++j)
            if (token[j] >= 0 && (best < 0 || score[j] > score[best])) best = j;
        if (best < 0) break;
        const int tok = token[best], from = parent[best], nf = st->n_finished;
        token[best] = -1;
        if (tok != st->eot_id) {
            next_parent[kept] = from;
            next_tok[kept] = tok;
            next_score[kept] = score[best];
            ++kept;
        } else if (rank < st->eot_ranks && nf < MAX_FIN_HYP) {
            st->fin_cum_lp[nf] = score[best];
            st->fin_len[nf] = st->step;
            for (int i = 0; i < st->step; ++i) st->fin_tokens[nf][i] = st->out_tokens[st->ping][from][i];
            st->n_finished = nf + 1;
        }
    }
    return kept;
}
// [end of beam rule]

kernel void tf_wh_beam_commit(
    device DecState* st        [[buffer(0)]],
    device const float* cand_lp [[buffer(1)]], // [MAX_BEAMS * 16]
    device const int* cand_tok  [[buffer(2)]], // [MAX_BEAMS * 16]
    uint tid [[thread_index_in_threadgroup]])
{
    if (st->done) return;

    int beam_size = st->beam_size;
    int active    = st->active_beams;
    int step      = st->step;
    int pos       = st->pos;
    int ping      = st->ping;
    int eot_id    = st->eot_id;
    float lp_exp  = st->length_penalty;

    if (beam_size == 1) {
        // === GREEDY FAST PATH ===
        if (tid == 0) {
            int tok  = cand_tok[0];
            float lp = cand_lp[0];
            st->beam_score[0] += lp;
            if (tok == eot_id || tok < 0) {
                st->fin_len[0]    = step;
                st->fin_cum_lp[0] = st->beam_score[0];
                float denom = (step > 0 && lp_exp != 0.0f) ? pow(float(step), lp_exp) : 1.0f;
                st->fin_score[0]  = st->beam_score[0] / denom;
                for (int i = 0; i < step; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                st->n_finished   = 1;
                st->best_fin_idx = 0;
                st->done         = 1;
            } else {
                st->out_tokens[ping][0][step] = tok;
                st->cur_tok[0] = tok;
                if (step > 0) {
                    st->kv_map[ping][0][pos] = 0;
                }
                st->step = step + 1;
                st->pos  = pos + 1;
                if (st->step >= st->max_steps || st->pos >= MAX_DEC_CTX) {
                    int fl = st->step;
                    st->fin_len[0]    = fl;
                    st->fin_cum_lp[0] = st->beam_score[0];
                    float denom = (fl > 0 && lp_exp != 0.0f) ? pow(float(fl), lp_exp) : 1.0f;
                    st->fin_score[0]  = st->beam_score[0] / denom;
                    for (int i = 0; i < fl; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                    st->n_finished   = 1;
                    st->best_fin_idx = 0;
                    st->done         = 1;
                }
            }
        }
        return;
    }

    threadgroup int   s_next_parent[MAX_BEAMS];
    threadgroup int   s_next_tok[MAX_BEAMS];
    threadgroup float s_next_score[MAX_BEAMS];
    threadgroup int   s_new_active[1];
    threadgroup int   s_should_stop[1];

    if (tid == 0) {
        int K_top = min(16, 2 * beam_size);
        float c_sc[128];
        int   c_pa[128];
        int   c_tk[128];
        int   nc = 0;
        for (int b = 0; b < active; ++b) {
            float base = st->beam_score[b];
            for (int k = 0; k < K_top; ++k) {
                int tk = cand_tok[b * 16 + k];
                if (tk < 0) continue;
                c_sc[nc] = base + cand_lp[b * 16 + k];
                c_pa[nc] = b;
                c_tk[nc] = tk;
                nc++;
            }
        }

        int na = wh_select(st, c_sc, c_pa, c_tk, nc, s_next_parent, s_next_tok, s_next_score);
        s_new_active[0] = na;
        bool stop = (st->n_finished >= st->target_finished) || (step + 1 >= st->max_steps) || (pos + 1 >= MAX_DEC_CTX) || (na == 0);
        s_should_stop[0] = stop ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int na = s_new_active[0];
    int next_ping = 1 - ping;

    // Parallel copy of token sequences and kv_map for each new active beam
    for (int bn = 0; bn < na; ++bn) {
        int pa = s_next_parent[bn];
        for (int i = int(tid); i < step; i += 128) {
            st->out_tokens[next_ping][bn][i] = st->out_tokens[ping][pa][i];
        }
        for (int t = int(tid); t < pos; t += 128) {
            st->kv_map[next_ping][bn][t] = st->kv_map[ping][pa][t];
        }
        if (tid == 0) {
            st->out_tokens[next_ping][bn][step] = s_next_tok[bn];
            st->kv_map[next_ping][bn][pos] = (step == 0) ? int8_t(0) : int8_t(pa);
            st->cur_tok[bn]    = s_next_tok[bn];
            st->beam_score[bn] = s_next_score[bn];
            st->seq_len[bn]    = step + 1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        st->ping         = next_ping;
        st->active_beams = na;
        st->step         = step + 1;
        st->pos          = pos + 1;

        if (s_should_stop[0] != 0) st->done = 1; // the host ranks: tf_whisper_rank.h
    }
}

// =========================================================================
// 6. FLORENCE-2 GPU LOGIT FILTER (NO_REPEAT_NGRAM + FORCED_BOS) + 1-PASS TOP-K

// =========================================================================

kernel void tf_fl_logits_filter_topk(
    device const DecState* st [[buffer(0)]],
    device float* logits      [[buffer(1)]], // [active_beams, vocab]
    device float* cand_lp     [[buffer(2)]], // [MAX_BEAMS * 16]
    device int* cand_tok      [[buffer(3)]], // [MAX_BEAMS * 16]
    constant FilterParams& p  [[buffer(4)]],
    uint b    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (st->done || int(b) >= st->active_beams) return;

    int vocab = p.vocab;
    int step  = st->step;
    int ping  = st->ping;
    int cur_len = st->prompt_len + step; // full token history length in out_tokens[ping][b]
    device float* row = logits + (size_t)b * vocab;

    // Optional forced_eos_token_id on the last step: Transformers' ForcedEOSTokenLogitsProcessor runs after
    // ForcedBOS, so it wins when both apply. EOS scores 0, every other token -inf.
    if (st->forced_eos_at_max != 0 && step == st->max_steps - 1) {
        if (tid == 0) {
            cand_lp[b * 16 + 0]  = 0.0f;
            cand_tok[b * 16 + 0] = st->eos_id;
            for (int k = 1; k < 16; ++k) {
                cand_lp[b * 16 + k]  = -INFINITY;
                cand_tok[b * 16 + k] = -1;
            }
        }
        return;
    }

    // Optional forced_bos_token_id as the first new token, unless the prompt already holds it
    if (cur_len == 1 && st->forced_bos_id >= 0) {
        if (tid == 0) {
            cand_lp[b * 16 + 0]  = 0.0f;
            cand_tok[b * 16 + 0] = st->forced_bos_id;
            for (int k = 1; k < 16; ++k) {
                cand_lp[b * 16 + k]  = -INFINITY;
                cand_tok[b * 16 + k] = -1;
            }
        }
        return;
    }

    // Pass 1: Global max across FULL raw vocab (HF applies log_softmax BEFORE NoRepeatNGramLogitsProcessor!)
    float local_max = -INFINITY;
    for (int v = int(tid); v < vocab; v += 512) {
        local_max = max(local_max, row[v]);
    }
    threadgroup float s_max1[16], s_sum[16];
    local_max = simd_max(local_max);
    if (lane == 0) s_max1[sgid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float g = -INFINITY;
        for (int j = 0; j < 16; ++j) g = max(g, s_max1[j]);
        s_max1[0] = g;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = s_max1[0];

    // Pass 2: log_softmax partition function logZ over FULL raw vocab
    constexpr float LOG2E = 1.4426950408889634f;
    float sa = 0.0f;
    for (int v = int(tid); v < vocab; v += 512) {
        float val = row[v];
        if (val > -1e30f) sa += fast::exp2(clamp((val - gmax) * LOG2E, -115.0f, 0.0f));
    }
    sa = simd_sum(sa);
    if (lane == 0) s_sum[sgid] = sa;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float s_logZ[1];
    if (tid == 0) {
        float tot = 0.0f;
        for (int j = 0; j < 16; ++j) tot += s_sum[j];
        s_logZ[0] = (tot > 0.0f) ? (log(tot) + gmax) : gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float logZ = s_logZ[0];

    // Exact HF NoRepeatNGramLogitsProcessor applied AFTER logZ (no artificial renorm bonus!)
    int ng = st->no_repeat_ngram;
    if (ng >= 2 && cur_len >= ng) {
        int limit = cur_len - ng; // inclusive last start index
        for (int i = int(tid); i <= limit; i += 512) {
            bool match = true;
            for (int k = 0; k < ng - 1; ++k) {
                if (st->out_tokens[ping][b][i + k] != st->out_tokens[ping][b][cur_len - (ng - 1) + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                int banned = st->out_tokens[ping][b][i + ng - 1];
                if (banned >= 0 && banned < vocab) {
                    row[banned] = -INFINITY;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // Pass 3: Greedy fast path vs exact 1-pass Top-K (2*beam_size)
    if (st->beam_size == 1) {
        float bv = -INFINITY;
        int bi = -1;
        for (int v = int(tid); v < vocab; v += 512) {
            float val = row[v];
            if (val <= -1e30f) continue;
            float lp = val - logZ;
            if (lp > bv || (lp == bv && (bi < 0 || v < bi))) { bv = lp; bi = v; }
        }
        float sg_max = simd_max(bv);
        int match_id = (bv == sg_max && bi >= 0) ? bi : 0x7fffffff;
        int sg_win = simd_min(match_id);
        threadgroup float s_gv[16];
        threadgroup int   s_gi[16];
        if (lane == 0) { s_gv[sgid] = sg_max; s_gi[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gbv = -INFINITY; int gbi = -1;
            for (int j = 0; j < 16; ++j) {
                if (s_gi[j] >= 0 && (s_gv[j] > gbv || (s_gv[j] == gbv && (gbi < 0 || s_gi[j] < gbi)))) {
                    gbv = s_gv[j]; gbi = s_gi[j];
                }
            }
            cand_lp[b * 16]  = gbv;
            cand_tok[b * 16] = gbi;
        }
        return;
    }

    // Fast zero-spill register Top-6 path for Florence-2 default beam_size <= 3!
    int K_top = min(16, 2 * st->beam_size);
    threadgroup float s_kv_a[16], s_kv_b[16];
    threadgroup int   s_ki_a[16], s_ki_b[16];
    threadgroup int   s_win_tok[1];

    if (K_top <= 6) {
        float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY, v4 = -INFINITY, v5 = -INFINITY;
        int   i0 = -1,        i1 = -1,        i2 = -1,        i3 = -1,        i4 = -1,        i5 = -1;
        for (int v = int(tid); v < vocab; v += 512) {
            float val = row[v];
            if (val <= -1e30f) continue;
            float lp = val - logZ;
            if (lp > v5) {
                if (lp > v0)      { v5=v4; i5=i4; v4=v3; i4=i3; v3=v2; i3=i2; v2=v1; i2=i1; v1=v0; i1=i0; v0=lp; i0=v; }
                else if (lp > v1) { v5=v4; i5=i4; v4=v3; i4=i3; v3=v2; i3=i2; v2=v1; i2=i1; v1=lp; i1=v; }
                else if (lp > v2) { v5=v4; i5=i4; v4=v3; i4=i3; v3=v2; i3=i2; v2=lp; i2=v; }
                else if (lp > v3) { v5=v4; i5=i4; v4=v3; i4=i3; v3=lp; i3=v; }
                else if (lp > v4) { v5=v4; i5=i4; v4=lp; i4=v; }
                else              { v5=lp; i5=v; }
            }
        }
        int ptr = 0;
        for (int k = 0; k < K_top; ++k) {
            float my_v = (ptr==0)?v0 : (ptr==1)?v1 : (ptr==2)?v2 : (ptr==3)?v3 : (ptr==4)?v4 : (ptr==5)?v5 : -INFINITY;
            int   my_i = (ptr==0)?i0 : (ptr==1)?i1 : (ptr==2)?i2 : (ptr==3)?i3 : (ptr==4)?i4 : (ptr==5)?i5 : -1;
            float sg_max = simd_max(my_v);
            int match_id = (my_v == sg_max && my_i >= 0) ? my_i : 0x7fffffff;
            int sg_win = simd_min(match_id);
            bool even = ((k & 1) == 0);
            if (lane == 0) {
                if (even) { s_kv_a[sgid] = sg_max; s_ki_a[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
                else      { s_kv_b[sgid] = sg_max; s_ki_b[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float bv = -INFINITY; int bi = -1;
                for (int j = 0; j < 16; ++j) {
                    float cv = even ? s_kv_a[j] : s_kv_b[j];
                    int   ci = even ? s_ki_a[j] : s_ki_b[j];
                    if (ci >= 0 && (cv > bv || (cv == bv && (bi < 0 || ci < bi)))) { bv = cv; bi = ci; }
                }
                cand_lp[b * 16 + k]  = bv;
                cand_tok[b * 16 + k] = bi;
                s_win_tok[0] = bi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (my_i == s_win_tok[0]) ptr++;
        }
        return;
    }

    float tv[16];
    int   ti[16];
    for (int k = 0; k < K_top; ++k) { tv[k] = -INFINITY; ti[k] = -1; }

    for (int v = int(tid); v < vocab; v += 512) {
        float val = row[v];
        if (val <= -1e30f) continue;
        float lp = val - logZ;
        if (lp > tv[K_top - 1]) {
            int pos_ins = K_top - 1;
            while (pos_ins > 0 && lp > tv[pos_ins - 1]) {
                tv[pos_ins] = tv[pos_ins - 1];
                ti[pos_ins] = ti[pos_ins - 1];
                pos_ins--;
            }
            tv[pos_ins] = lp;
            ti[pos_ins] = v;
        }
    }

    int ptr = 0;
    for (int k = 0; k < K_top; ++k) {
        float my_v = (ptr < K_top) ? tv[ptr] : -INFINITY;
        int   my_i = (ptr < K_top) ? ti[ptr] : -1;

        float sg_max = simd_max(my_v);
        int match_id = (my_v == sg_max && my_i >= 0) ? my_i : 0x7fffffff;
        int sg_win = simd_min(match_id);

        bool even = ((k & 1) == 0);
        if (lane == 0) {
            if (even) { s_kv_a[sgid] = sg_max; s_ki_a[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
            else      { s_kv_b[sgid] = sg_max; s_ki_b[sgid] = (sg_win == 0x7fffffff ? -1 : sg_win); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float bv = -INFINITY; int bi = -1;
            for (int j = 0; j < 16; ++j) {
                float cv = even ? s_kv_a[j] : s_kv_b[j];
                int   ci = even ? s_ki_a[j] : s_ki_b[j];
                if (ci >= 0 && (cv > bv || (cv == bv && (bi < 0 || ci < bi)))) { bv = cv; bi = ci; }
            }
            cand_lp[b * 16 + k]  = bv;
            cand_tok[b * 16 + k] = bi;
            s_win_tok[0] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < K_top && ti[ptr] == s_win_tok[0]) ptr++;
    }
}

// =========================================================================
// 7. ZERO-SYNC GREEDY & HF BEAM-SEARCH COMMIT (1 TG of 128 threads, < 1 us!)

// =========================================================================

inline float tf_fl_length_norm(int new_tokens, float length_penalty) {
    return (length_penalty != 0.0f) ? pow(float(new_tokens), length_penalty) : 1.0f;
}

kernel void tf_fl_beam_commit(
    device DecState* st         [[buffer(0)]],
    device const float* cand_lp [[buffer(1)]],
    device const int* cand_tok  [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (st->done) return;

    int beam_size  = st->beam_size;
    int active     = st->active_beams;
    int step       = st->step;
    int pos        = st->pos;
    int prompt_len = st->prompt_len;
    int cur_len    = prompt_len + step;
    int ping       = st->ping;
    int eos_id     = st->eos_id;
    float lp_exp   = st->length_penalty;
    // New tokens after this step, EOS included. A forced first token that the host already put at the end
    // of the prompt is one of them.
    int forced     = int(prompt_len > 1 && st->forced_bos_id >= 0 &&
                         st->out_tokens[ping][0][prompt_len - 1] == st->forced_bos_id);
    int new_tokens = step + 1 + forced;

    if (beam_size == 1) {
        if (tid == 0) {
            int tok = cand_tok[0];
            float lp = cand_lp[0];
            st->beam_score[0] += lp;
            if (tok == eos_id || tok < 0) {
                // Include trailing EOS in fin_tokens for exact HF parity!
                int fl = cur_len + 1;
                for (int i = 0; i < cur_len; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                st->fin_tokens[0][cur_len] = eos_id;
                st->fin_len[0]    = fl;
                st->fin_cum_lp[0] = st->beam_score[0];
                st->fin_score[0]  = st->beam_score[0] / tf_fl_length_norm(new_tokens, lp_exp);
                st->n_finished    = 1;
                st->best_fin_idx  = 0;
                st->done          = 1;
            } else {
                st->out_tokens[ping][0][cur_len] = tok;
                st->cur_tok[0] = tok;
                if (step > 0) st->kv_map[ping][0][pos] = 0;
                st->step = step + 1;
                st->pos  = pos + 1;
                if (st->step >= st->max_steps || st->pos >= MAX_DEC_CTX - 1) {
                    int fl = prompt_len + st->step;
                    for (int i = 0; i < fl; ++i) st->fin_tokens[0][i] = st->out_tokens[ping][0][i];
                    st->fin_len[0]    = fl;
                    st->fin_cum_lp[0] = st->beam_score[0];
                    st->fin_score[0]  = st->beam_score[0] / tf_fl_length_norm(new_tokens, lp_exp);
                    st->n_finished    = 1;
                    st->best_fin_idx  = 0;
                    st->done          = 1;
                }
            }
        }
        return;
    }

    // === EXACT HF BEAM-SEARCH SEMANTICS ===
    threadgroup int   s_next_parent[MAX_BEAMS];
    threadgroup int   s_next_tok[MAX_BEAMS];
    threadgroup float s_next_score[MAX_BEAMS];
    threadgroup int   s_new_active[1];
    threadgroup int   s_should_stop[1];

    if (tid == 0) {
        int K_top = min(16, 2 * beam_size);
        float c_sc[128];
        int   c_pa[128];
        int   c_tk[128];
        int   nc = 0;
        for (int b = 0; b < active; ++b) {
            float base = st->beam_score[b];
            for (int k = 0; k < K_top; ++k) {
                int tk = cand_tok[b * 16 + k];
                if (tk < 0) continue;
                c_sc[nc] = base + cand_lp[b * 16 + k];
                c_pa[nc] = b;
                c_tk[nc] = tk;
                nc++;
            }
        }

        int top_n = min(nc, 2 * beam_size);
        for (int i = 0; i < top_n; ++i) {
            int best = i;
            for (int j = i + 1; j < nc; ++j) {
                if (c_sc[j] > c_sc[best]) best = j;
            }
            if (best != i) {
                float ts = c_sc[i]; c_sc[i] = c_sc[best]; c_sc[best] = ts;
                int   tp = c_pa[i]; c_pa[i] = c_pa[best]; c_pa[best] = tp;
                int   tt = c_tk[i]; c_tk[i] = c_tk[best]; c_tk[best] = tt;
            }
        }

        // Transformers' rule: a sequence ends with EOS or at the length limit. Only the first beam_size
        // candidates may end, the others are there to keep the beams filled.
        bool at_limit = (step + 1 >= st->max_steps) || (pos + 1 >= MAX_DEC_CTX - 1);
        // early_stopping=True ends at a count of finished texts. The other two values keep the beam_size
        // best of them and may go on, so a better text takes the place of the worst.
        bool until_count = st->target_finished > 0;
        int best_fin = st->best_fin_idx;
        int na = 0;
        for (int r = 0; r < min(top_n, beam_size); ++r) {
            if (at_limit || c_tk[r] == eos_id) {
                int nf = st->n_finished;
                float clp = c_sc[r];
                float score = clp / tf_fl_length_norm(new_tokens, lp_exp);
                int place = nf;
                if (nf >= (until_count ? MAX_FIN_HYP : beam_size)) {
                    // The worst text below this score. The best one stays: of equal scores the first wins.
                    place = -1;
                    for (int f = 0; f < nf; ++f) {
                        float least = place < 0 ? score : st->fin_score[place];
                        if (f != best_fin && st->fin_score[f] < least) place = f;
                    }
                }
                if (place >= 0) {
                    int pa = c_pa[r];
                    if (nf == 0 || score > st->fin_score[best_fin]) {
                        best_fin = place;
                        st->best_fin_idx = best_fin;
                    }
                    st->fin_cum_lp[place] = clp;
                    st->fin_len[place]    = cur_len + 1;
                    st->fin_score[place]  = score;
                    for (int i = 0; i < cur_len; ++i) st->fin_tokens[place][i] = st->out_tokens[ping][pa][i];
                    st->fin_tokens[place][cur_len] = c_tk[r];
                    if (place == nf) st->n_finished = nf + 1;
                }
            } else {
                s_next_parent[na] = c_pa[r];
                s_next_tok[na]    = c_tk[r];
                s_next_score[na]  = c_sc[r];
                na++;
            }
        }
        for (int r = beam_size; r < top_n && na < beam_size; ++r) {
            if (c_tk[r] != eos_id) {
                s_next_parent[na] = c_pa[r];
                s_next_tok[na]    = c_tk[r];
                s_next_score[na]  = c_sc[r];
                na++;
            }
        }
        s_new_active[0] = na;
        bool stop = at_limit || (na == 0) || (until_count && st->n_finished >= st->target_finished);
        if (!stop && !until_count && st->n_finished >= beam_size) {
            // Go on only while the best open beam beats the worst text kept. "never" with a positive
            // penalty measures the open beam at the longest length allowed.
            bool longest = st->target_finished < 0 && lp_exp > 0.0f;
            float worst = st->fin_score[0];
            for (int f = 1; f < beam_size; ++f) worst = min(worst, st->fin_score[f]);
            float norm = tf_fl_length_norm(longest ? st->max_steps + forced : new_tokens, lp_exp);
            stop = !(s_next_score[0] / norm > worst);
        }
        s_should_stop[0] = stop ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int na = s_new_active[0];
    int next_ping = 1 - ping;

    for (int bn = 0; bn < na; ++bn) {
        int pa = s_next_parent[bn];
        for (int i = int(tid); i < cur_len; i += 128) {
            st->out_tokens[next_ping][bn][i] = st->out_tokens[ping][pa][i];
        }
        for (int t = int(tid); t < pos; t += 128) {
            st->kv_map[next_ping][bn][t] = st->kv_map[ping][pa][t];
        }
        if (tid == 0) {
            st->out_tokens[next_ping][bn][cur_len] = s_next_tok[bn];
            st->kv_map[next_ping][bn][pos] = (step == 0) ? int8_t(0) : int8_t(pa);
            st->cur_tok[bn]    = s_next_tok[bn];
            st->beam_score[bn] = s_next_score[bn];
            st->seq_len[bn]    = cur_len + 1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        st->ping         = next_ping;
        st->active_beams = na;
        st->step         = step + 1;
        st->pos          = pos + 1;

        if (s_should_stop[0] != 0) st->done = 1;
    }
}
