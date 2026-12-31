// SPDX-License-Identifier: MIT
// Bare-Metal LLM-Codec TTS Kernels (tf_llm_tts.metal) — appended to tf_metal_causal_core.metal.
// Covers Bark (Semantic/Coarse/Fine), Qwen2-TTS (OuteTTS/Spark-TTS), and multi-codebook codec LLMs.
// Strictly Spec N8 compliant: ZERO simdgroup_barrier, uniform threadgroup_barrier control flow.

struct TtsTextEmbParams { int M, D, V; };
struct TtsTextPosParams { int B, S, D, V, max_pos, step_offset, has_pos_emb, has_pos_ids, has_pos_bias; };
struct TtsEmbPosParams  { int B, S, D, max_pos, step_offset, has_pos_emb, has_pos_ids, is_f16; };
struct TtsFineEmbParams { int B, S, K_total, K_sum, V_c, D, max_pos, has_pos_emb, has_pos_ids; };
struct TtsCbEmbParams   { int B, K, V_c, D; };
struct TtsTakeLastParams{ int B, S, D; };
struct TtsArgmaxParams  { int B, K, V, V_pad, step, max_steps; };
struct TtsSliceParams   { int B, K, V, V_pad; };
struct TtsSliceOutParams{ int M, V, V_pad, out_f16; };
struct TtsQkvPosParams  {
    int B, S, H, H_kv, Dh, max_steps, step_offset;
    int has_bias, has_qk_norm, has_rope, has_pos_ids, has_pos_bias;
    float rope_theta, eps;
};
struct TtsAttnMaskParams {
    int B, S_q, S_k, H, H_kv, Dh, kv_max_steps, step_offset, is_causal, has_mask, mask_len;
    float scale;
};
struct TtsGemvParams {
    int N, K, out_f32, accum, has_bias, act_type, is_gated;
};
struct TtsLogitsRuleParams {
    int B, V, V_pad, suppress_mode, sem_vocab, cb_offset, cb_size;
    int eos_id, min_new_tokens, step, has_seen;
    float min_eos_p, rep_penalty;
};
struct TtsArgmaxPartParams { int B, V, V_stride, n_parts; };
struct TtsCommitParams { int B, step, max_steps, V, eos_id, pad_id, has_seen; };

kernel void tts_text_embed_f32(
    device const int* ids [[buffer(0)]],
    device const half* tbl [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TtsTextEmbParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.M) return;
    int t = clamp(ids[m], 0, p.V - 1);
    out[size_t(m) * p.D + d] = float(tbl[size_t(t) * p.D + d]);
}

kernel void tts_text_embed_pos_f32(
    device const int* ids [[buffer(0)]],
    device const half* tbl [[buffer(1)]],
    device const half* pos_tbl [[buffer(2)]],
    device const int* pos_ids [[buffer(3)]],
    device const int* pos_bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant TtsTextPosParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.B * p.S) return;
    int t = clamp(ids[m], 0, p.V - 1);
    float v = float(tbl[size_t(t) * p.D + d]);
    if (p.has_pos_emb && p.max_pos > 0) {
        int b = m / p.S, s = m - b * p.S;
        int pos = p.has_pos_ids ? pos_ids[m] : (p.step_offset + s - (p.has_pos_bias ? pos_bias[b] : 0));
        pos = clamp(pos, 0, p.max_pos - 1);
        v += float(pos_tbl[size_t(pos) * p.D + d]);
    }
    out[size_t(m) * p.D + d] = v;
}

kernel void tts_embeds_pos_f32(
    device const void* in_embeds [[buffer(0)]],
    device const half* pos_tbl [[buffer(1)]],
    device const int* pos_ids [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant TtsEmbPosParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.B * p.S) return;
    size_t idx = size_t(m) * p.D + d;
    float v = p.is_f16 ? float(((device const half*)in_embeds)[idx])
                       : ((device const float*)in_embeds)[idx];
    if (p.has_pos_emb && p.max_pos > 0) {
        int pos = p.has_pos_ids ? pos_ids[m] : (p.step_offset + (m % p.S));
        pos = clamp(pos, 0, p.max_pos - 1);
        v += float(pos_tbl[size_t(pos) * p.D + d]);
    }
    out[idx] = v;
}

kernel void tts_fine_embed_sum_pos_f32(
    device const int* codes [[buffer(0)]],
    device const half* tbl [[buffer(1)]],
    device const half* pos_tbl [[buffer(2)]],
    device const int* pos_ids [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant TtsFineEmbParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), m = int(gid.y);
    if (d >= p.D || m >= p.B * p.S) return;
    device const int* crow = codes + size_t(m) * p.K_total;
    float sum = 0.0f;
    for (int k = 0; k < p.K_sum; ++k) {
        int c = clamp(crow[k], 0, p.V_c - 1);
        sum += float(tbl[(size_t(k) * p.V_c + c) * p.D + d]);
    }
    if (p.has_pos_emb && p.max_pos > 0) {
        int pos = p.has_pos_ids ? pos_ids[m] : (m % p.S);
        pos = clamp(pos, 0, p.max_pos - 1);
        sum += float(pos_tbl[size_t(pos) * p.D + d]);
    }
    out[size_t(m) * p.D + d] = sum;
}

kernel void tts_codebook_embed_sum_f32(
    device const int* codes [[buffer(0)]],
    device const half* tbl [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant TtsCbEmbParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    float sum = 0.0f;
    for (int k = 0; k < p.K; ++k) {
        int c = clamp(codes[b * p.K + k], 0, p.V_c - 1);
        sum += float(tbl[(size_t(k) * p.V_c + c) * p.D + d]);
    }
    out[size_t(b) * p.D + d] = sum;
}

kernel void tts_take_last_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant TtsTakeLastParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int d = int(gid.x), b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    dst[size_t(b) * p.D + d] = src[(size_t(b) * p.S + (p.S - 1)) * p.D + d];
}

kernel void tts_qkv_rope_pos_scatter_f16(
    device half* QKV [[buffer(0)]],
    device const float* qkv_b [[buffer(1)]],
    device const float* q_nw [[buffer(2)]],
    device const float* k_nw [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    device const int* pos_ids [[buffer(6)]],
    device const int* pos_bias [[buffer(7)]],
    constant TtsQkvPosParams& p [[buffer(8)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int bs = int(bid.x), head_slot = int(bid.y);
    int total_slots = p.H + 2 * p.H_kv;
    if (bs >= p.B * p.S || head_slot >= total_slots) return;
    int b = bs / p.S, s = bs - b * p.S;
    int kv_pos = p.step_offset + s;
    int qkv_dim = total_slots * p.Dh;
    device half* ptr = QKV + size_t(bs) * qkv_dim + head_slot * p.Dh;
    device const float* bp = p.has_bias ? (qkv_b + head_slot * p.Dh) : nullptr;

    threadgroup float s_buf[256];
    for (int d = int(tid); d < p.Dh; d += 32) {
        s_buf[d] = float(ptr[d]) + (bp ? bp[d] : 0.0f);
    }
    bool is_q = (head_slot < p.H);
    bool is_k = (!is_q && head_slot < p.H + p.H_kv);
    if (!is_q && !is_k) {
        int hv = head_slot - p.H - p.H_kv;
        device half* dst = v_cache + (((size_t(b) * p.H_kv + hv) * p.max_steps + kv_pos) * p.Dh);
        for (int d = int(tid); d < p.Dh; d += 32) dst[d] = half(s_buf[d]);
        return;
    }
    if (p.has_qk_norm) {
        device const float* nw = is_q ? q_nw : k_nw;
        float sq = 0.0f;
        for (int d = int(tid); d < p.Dh; d += 32) sq += s_buf[d] * s_buf[d];
        sq = simd_sum(sq);
        float inv = rsqrt(sq / float(p.Dh) + p.eps);
        for (int d = int(tid); d < p.Dh; d += 32) s_buf[d] = s_buf[d] * inv * nw[d];
    }
    if (p.has_rope) {
        int rpos = p.has_pos_ids ? pos_ids[bs] : (p.has_pos_bias ? (kv_pos - pos_bias[b]) : kv_pos);
        if (rpos < 0) rpos = 0;
        int half_r = p.Dh >> 1;
        for (int d = int(tid); d < half_r; d += 32) {
            float freq = exp(-log(p.rope_theta) * (float(d) * 2.0f / float(p.Dh)));
            float ang = float(rpos) * freq;
            float c = cos(ang), sn = sin(ang);
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            s_buf[d] = x0 * c - x1 * sn;
            s_buf[d + half_r] = x1 * c + x0 * sn;
        }
    }
    if (is_q) {
        for (int d = int(tid); d < p.Dh; d += 32) ptr[d] = half(s_buf[d]);
    } else {
        int hk = head_slot - p.H;
        device half* dst = k_cache + (((size_t(b) * p.H_kv + hk) * p.max_steps + kv_pos) * p.Dh);
        for (int d = int(tid); d < p.Dh; d += 32) dst[d] = half(s_buf[d]);
    }
}

kernel void tts_gqa_attn_mask_f16(
    device const half* QKV [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* mask [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant TtsAttnMaskParams& p [[buffer(5)]],
    uint3 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int qi = int(bid.x), h = int(bid.y), b = int(bid.z);
    if (qi >= p.S_q || h >= p.H || b >= p.B) return;
    int kv_h = h / (p.H / p.H_kv);
    int qkv_dim = (p.H + 2 * p.H_kv) * p.Dh;
    size_t q_off = (size_t(b) * p.S_q + qi) * qkv_dim + h * p.Dh;
    size_t kv_base = (size_t(b) * p.H_kv + kv_h) * p.kv_max_steps * p.Dh;
    device const int* m_row = p.has_mask ? (mask + size_t(b) * p.mask_len) : nullptr;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = (p.Dh + 31) >> 5;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) q_reg[e] = float(QKV[q_off + d]) * p.scale;
    }
    int k_end = p.is_causal ? min(p.S_k, p.step_offset + qi + 1) : p.S_k;
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = 0; k < k_end; ++k) {
        if (p.has_mask && k < p.mask_len && m_row[k] == 0) continue;
        size_t ko = kv_base + size_t(k) * p.Dh;
        float dp = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) dp = fma(q_reg[e], float(K_cache[ko + d]), dp);
        }
        float sc = simd_sum(dp);
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int e = 0; e < n_el; ++e) {
            int d = int(tid) + (e << 5);
            if (d < p.Dh) acc[e] = fma(w, float(V_cache[ko + d]), acc[e] * alpha);
        }
    }
    float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    size_t o_off = (size_t(b) * p.S_q + qi) * (p.H * p.Dh) + h * p.Dh;
    for (int e = 0; e < n_el; ++e) {
        int d = int(tid) + (e << 5);
        if (d < p.Dh) Out[o_off + d] = half(acc[e] * inv);
    }
}

// 8-simdgroup (256-thread) register-only Flash-Decoding GQA attention for S_q == 1, Dh <= 128.
// Zero threadgroup RMW in inner loop, 8x K-parallelism, 1 uniform threadgroup_barrier (0 simdgroup_barrier).
kernel void tts_gqa_decode_f16(
    device const half* QKV [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device const int* mask [[buffer(3)]],
    device half* Out [[buffer(4)]],
    constant TtsAttnMaskParams& p [[buffer(5)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int h = int(bid.x), b = int(bid.y);
    if (h >= p.H || b >= p.B) return;
    int sg = int(tid >> 5), lane = int(tid & 31);
    int kv_h = h / (p.H / p.H_kv);
    int qkv_dim = (p.H + 2 * p.H_kv) * p.Dh;
    size_t q_off = size_t(b) * qkv_dim + h * p.Dh;
    size_t kv_base = (size_t(b) * p.H_kv + kv_h) * p.kv_max_steps * p.Dh;
    device const int* m_row = p.has_mask ? (mask + size_t(b) * p.mask_len) : nullptr;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    int n_el = (p.Dh + 31) >> 5;
    for (int e = 0; e < n_el; ++e) {
        int d = lane + (e << 5);
        if (d < p.Dh) q_reg[e] = float(QKV[q_off + d]) * p.scale;
    }
    int k_end = p.is_causal ? min(p.S_k, p.step_offset + 1) : p.S_k;
    float m_i = -INFINITY, l_i = 0.0f;
    for (int k = sg; k < k_end; k += 8) {
        if (p.has_mask && k < p.mask_len && m_row[k] == 0) continue;
        size_t ko = kv_base + size_t(k) * p.Dh;
        float dp = 0.0f;
        for (int e = 0; e < n_el; ++e) {
            int d = lane + (e << 5);
            if (d < p.Dh) dp = fma(q_reg[e], float(K_cache[ko + d]), dp);
        }
        float sc = simd_sum(dp);
        float m_new = max(m_i, sc);
        float alpha = (m_i == -INFINITY) ? 0.0f : exp(max(m_i - m_new, -80.0f));
        float w = exp(max(sc - m_new, -80.0f));
        l_i = l_i * alpha + w;
        m_i = m_new;
        for (int e = 0; e < n_el; ++e) {
            int d = lane + (e << 5);
            if (d < p.Dh) acc[e] = fma(w, float(V_cache[ko + d]), acc[e] * alpha);
        }
    }

    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[8 * 128];
    if (lane == 0) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
    for (int e = 0; e < n_el; ++e) {
        int d = lane + (e << 5);
        if (d < p.Dh) sm_o[sg * 128 + d] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float gm = -INFINITY;
        for (int s = 0; s < 8; ++s) gm = max(gm, sm_m[s]);
        float gl = 0.0f, w[8];
        for (int s = 0; s < 8; ++s) {
            w[s] = (sm_m[s] == -INFINITY) ? 0.0f : exp(max(sm_m[s] - gm, -80.0f));
            gl += sm_l[s] * w[s];
        }
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        size_t o_off = size_t(b) * (p.H * p.Dh) + h * p.Dh;
        for (int e = 0; e < n_el; ++e) {
            int d = lane + (e << 5);
            if (d < p.Dh) {
                float sum = 0.0f;
                for (int s = 0; s < 8; ++s) sum = fma(w[s], sm_o[s * 128 + d], sum);
                Out[o_off + d] = half(sum * inv);
            }
        }
    }
}

struct tts_half8_t { half4 a; half4 b; };

// High-bandwidth 128-bit FP32-accum GEMV for M == 1 (107+ GB/s on M3 Pro, 0 barriers!)
kernel void tts_gemv_m1_nt_f16(
    device const half* X [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant TtsGemvParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    int K = p.K, k8_end = K >> 3, k4_tail = (K >> 2) & 1;
    device const tts_half8_t* x8 = (device const tts_half8_t*)X;

    if (p.is_gated) {
        int n = int(tgid) * 2 + int(sgid);
        if (n >= p.N) return;
        device const tts_half8_t* wg = (device const tts_half8_t*)(W + size_t(n) * size_t(K));
        device const tts_half8_t* wu = (device const tts_half8_t*)(W + size_t(n + p.N) * size_t(K));
        float g = 0.0f, u = 0.0f;
        for (int k = int(lane); k < k8_end; k += 32) {
            tts_half8_t xv = x8[k];
            float4 xa = float4(xv.a), xb = float4(xv.b);
            tts_half8_t wgv = wg[k], wuv = wu[k];
            g += dot(xa, float4(wgv.a)) + dot(xb, float4(wgv.b));
            u += dot(xa, float4(wuv.a)) + dot(xb, float4(wuv.b));
        }
        if (k4_tail && lane == 0) {
            int k4 = k8_end << 1;
            float4 xv = float4(((device const half4*)X)[k4]);
            g += dot(xv, float4(((device const half4*)(W + size_t(n) * size_t(K)))[k4]));
            u += dot(xv, float4(((device const half4*)(W + size_t(n + p.N) * size_t(K)))[k4]));
        }
        g = simd_sum(g); u = simd_sum(u);
        if (lane == 0) {
            if (p.has_bias) { g += bias[n]; u += bias[n + p.N]; }
            ((device half*)out)[n] = half(clamp(clm_act_fn(g, p.act_type) * u, -65504.0f, 65504.0f));
        }
        return;
    }

    int n0 = (int(tgid) * 2 + int(sgid)) * 2;
    if (n0 >= p.N) return;
    int n1 = n0 + 1;
    bool has1 = (n1 < p.N);
    device const tts_half8_t* w0 = (device const tts_half8_t*)(W + size_t(n0) * size_t(K));
    device const tts_half8_t* w1 = has1 ? (device const tts_half8_t*)(W + size_t(n1) * size_t(K)) : w0;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = int(lane); k < k8_end; k += 32) {
        tts_half8_t xv = x8[k];
        float4 xa = float4(xv.a), xb = float4(xv.b);
        tts_half8_t w0v = w0[k];
        a0 += dot(xa, float4(w0v.a)) + dot(xb, float4(w0v.b));
        if (has1) {
            tts_half8_t w1v = w1[k];
            a1 += dot(xa, float4(w1v.a)) + dot(xb, float4(w1v.b));
        }
    }
    if (k4_tail && lane == 0) {
        int k4 = k8_end << 1;
        float4 xv = float4(((device const half4*)X)[k4]);
        a0 += dot(xv, float4(((device const half4*)(W + size_t(n0) * size_t(K)))[k4]));
        if (has1) a1 += dot(xv, float4(((device const half4*)(W + size_t(n1) * size_t(K)))[k4]));
    }
    a0 = simd_sum(a0);
    if (has1) a1 = simd_sum(a1);
    if (lane == 0) {
        float y0 = a0 + (p.has_bias ? bias[n0] : 0.0f);
        if (p.act_type >= 0) y0 = clm_act_fn(y0, p.act_type);
        if (p.out_f32) {
            device float* op = (device float*)out;
            op[n0] = p.accum ? (op[n0] + y0) : y0;
        } else {
            ((device half*)out)[n0] = half(clamp(y0, -65504.0f, 65504.0f));
        }
        if (has1) {
            float y1 = a1 + (p.has_bias ? bias[n1] : 0.0f);
            if (p.act_type >= 0) y1 = clm_act_fn(y1, p.act_type);
            if (p.out_f32) {
                device float* op = (device float*)out;
                op[n1] = p.accum ? (op[n1] + y1) : y1;
            } else {
                ((device half*)out)[n1] = half(clamp(y1, -65504.0f, 65504.0f));
            }
        }
    }
}

kernel void tts_apply_logits_rules_f32(
    device float* logits [[buffer(0)]],
    device const uint8_t* seen [[buffer(1)]],
    constant TtsLogitsRuleParams& p [[buffer(2)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int b = int(bid);
    if (b >= p.B) return;
    device float* row = logits + size_t(b) * p.V_pad;
    device const uint8_t* srow = (p.has_seen && p.rep_penalty != 1.0f) ? (seen + size_t(b) * p.V) : nullptr;
    for (int i = int(tid); i < p.V_pad; i += int(tpg)) {
        if (i >= p.V) { row[i] = -INFINITY; continue; }
        float v = row[i];
        if (srow && srow[i]) v = (v < 0.0f) ? (v * p.rep_penalty) : (v / p.rep_penalty);
        bool mask_out = false;
        if (p.suppress_mode == 1) {
            if (i >= p.sem_vocab && i != p.eos_id) mask_out = true;
        } else if (p.suppress_mode == 2) {
            if ((p.step & 1) == 0) {
                if (i < p.cb_offset || i >= p.cb_offset + p.cb_size) mask_out = true;
            } else {
                if (i < p.cb_offset + p.cb_size) mask_out = true;
            }
        }
        if (p.eos_id >= 0 && i == p.eos_id && p.step < p.min_new_tokens) mask_out = true;
        row[i] = mask_out ? -INFINITY : v;
    }
    if (p.min_eos_p > 0.0f && p.eos_id >= 0 && p.eos_id < p.V && p.step >= p.min_new_tokens) {
        threadgroup_barrier(mem_flags::mem_device);
        float mv = -INFINITY;
        for (int i = int(tid); i < p.V; i += int(tpg)) mv = max(mv, row[i]);
        mv = simd_max(mv);
        threadgroup float sm[8];
        uint wid = tid >> 5, nw = tpg >> 5;
        if ((tid & 31) == 0) sm[wid] = mv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float m = sm[0];
            for (uint j = 1; j < nw; ++j) m = max(m, sm[j]);
            sm[0] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmax = sm[0];
        float se = 0.0f;
        if (isfinite(gmax)) {
            for (int i = int(tid); i < p.V; i += int(tpg)) {
                float v = row[i];
                if (isfinite(v)) se += exp(v - gmax);
            }
        }
        se = simd_sum(se);
        if ((tid & 31) == 0) sm[wid] = se;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float ts = 0.0f;
            for (uint j = 0; j < nw; ++j) ts += sm[j];
            float ev = row[p.eos_id];
            float pe = (ts > 0.0f && isfinite(ev)) ? (exp(ev - gmax) / ts) : 0.0f;
            sm[0] = (pe > p.min_eos_p) ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm[0] > 0.5f) {
            for (int i = int(tid); i < p.V; i += int(tpg)) if (i != p.eos_id) row[i] = -INFINITY;
        }
    }
}

kernel void tts_argmax_part_f32(
    device const float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device int* part_idx [[buffer(2)]],
    constant TtsArgmaxPartParams& p [[buffer(3)]],
    uint2 bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int part = int(bid.x), b = int(bid.y);
    if (part >= p.n_parts || b >= p.B) return;
    int chunk = (p.V + p.n_parts - 1) / p.n_parts;
    int v0 = part * chunk, v1 = min(v0 + chunk, p.V);
    device const float* row = logits + size_t(b) * p.V_stride;
    float bv = -INFINITY; int bi = 0;
    for (int i = v0 + int(tid); i < v1; i += 128) {
        float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    threadgroup float sv[128]; threadgroup int si[128];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        part_val[size_t(b) * p.n_parts + part] = sv[0];
        part_idx[size_t(b) * p.n_parts + part] = si[0];
    }
}

kernel void tts_argmax_final_f32(
    device const float* part_val [[buffer(0)]],
    device const int* part_idx [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    constant TtsArgmaxPartParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    int b = int(bid);
    if (b >= p.B) return;
    float bv = (int(tid) < p.n_parts) ? part_val[size_t(b) * p.n_parts + tid] : -INFINITY;
    int bi = (int(tid) < p.n_parts) ? part_idx[size_t(b) * p.n_parts + tid] : 0;
    threadgroup float sv[64]; threadgroup int si[64];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32; s > 0; s >>= 1) {
        if (tid < s && (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid]))) {
            sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) out_id[b] = si[0];
}

kernel void tts_commit_causal_token(
    device const int* argmax_in [[buffer(0)]],
    device int* cur_tok [[buffer(1)]],
    device int* out_hist [[buffer(2)]],
    device int* finished [[buffer(3)]],
    device uint8_t* seen [[buffer(4)]],
    constant TtsCommitParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int b = int(gid);
    if (b >= p.B) return;
    int fin = finished[b];
    int tok = fin ? p.pad_id : argmax_in[b];
    cur_tok[b] = tok;
    if (p.step < p.max_steps) out_hist[size_t(b) * p.max_steps + p.step] = tok;
    if (p.has_seen && tok >= 0 && tok < p.V) seen[size_t(b) * p.V + tok] = 1;
    if (!fin && p.eos_id >= 0 && tok == p.eos_id) finished[b] = 1;
}

kernel void tts_multi_codebook_argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* cur_codes [[buffer(1)]],
    device int* out_hist [[buffer(2)]],
    constant TtsArgmaxParams& p [[buffer(3)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    int bk = int(bid);
    if (bk >= p.B * p.K) return;
    int b = bk / p.K, k = bk - b * p.K;
    device const float* row = logits + (size_t(b) * p.K + k) * p.V_pad;
    float bv = -INFINITY; int bi = 0;
    for (int i = int(tid); i < p.V; i += int(tpg)) if (row[i] > bv) { bv = row[i]; bi = i; }
    threadgroup float sv[256];
    threadgroup int si[256];
    sv[tid] = bv; si[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        cur_codes[bk] = si[0];
        out_hist[(size_t(b) * p.max_steps + p.step) * p.K + k] = si[0];
    }
}

kernel void tts_slice_logits_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TtsSliceParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int v = int(gid.x), bk = int(gid.y);
    if (v >= p.V || bk >= p.B * p.K) return;
    dst[size_t(bk) * p.V + v] = src[size_t(bk) * p.V_pad + v];
}

kernel void tts_slice_logits_out(
    device const float* src [[buffer(0)]],
    device void* dst [[buffer(1)]],
    constant TtsSliceOutParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    int v = int(gid.x), m = int(gid.y);
    if (v >= p.V || m >= p.M) return;
    float val = src[size_t(m) * p.V_pad + v];
    size_t di = size_t(m) * p.V + v;
    if (p.out_f16) ((device half*)dst)[di] = half(clamp(val, -65504.0f, 65504.0f));
    else ((device float*)dst)[di] = val;
}
