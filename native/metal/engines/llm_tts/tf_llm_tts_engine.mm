// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal LLM-Codec TTS Engine (tf_llm_tts_engine.mm)
// Covers Bark (Semantic/Coarse/Fine), Qwen2-TTS (OuteTTS/Spark-TTS), and multi-codebook codec LLMs.

#import "tf_metal_p90_rt.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

struct ClmNormParams { int M, D, is_rms, has_bias; float eps; };
struct ClmQkvRopeParams {
    int B, S, H, H_kv, Dh, max_steps, step_offset;
    int has_bias, has_qk_norm, has_rope, rotary_dim;
    float rope_theta, eps;
};
struct ClmAttnParams {
    int B, S_q, S_k, H, H_kv, Dh, kv_max_steps, step_offset, is_causal, window;
    float scale, softcap;
};
struct ClmResNormParams { int M, D, is_rms, has_bias, do_ln; float eps; };
struct ClmActParams     { int M, N, act_type, is_gated, has_bias; };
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

struct LayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, q_nw = 0, k_nw = 0, out_w = 0, out_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

static thread_local std::string g_last_error;

static inline uint32_t xorshift32(uint32_t& s) {
    if (s == 0) s = 2463534242u;
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static int sample_row_cpu(
    const float* row, int V, float temperature, int top_k, float top_p, uint32_t& rng)
{
    if (temperature <= 0.0f) {
        int best_i = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < V; ++i) {
            if (row[i] > best_v) { best_v = row[i]; best_i = i; }
        }
        return best_i;
    }
    std::vector<std::pair<float, int>> items;
    items.reserve((size_t)std::min(V, 4096));
    float max_v = -INFINITY;
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(row[i])) {
            float v = row[i] / temperature;
            if (v > max_v) max_v = v;
        }
    }
    if (!std::isfinite(max_v)) return 0;
    for (int i = 0; i < V; ++i) {
        if (std::isfinite(row[i])) {
            float v = row[i] / temperature;
            if (v >= max_v - 30.0f) items.push_back({v, i});
        }
    }
    if (items.empty()) return 0;
    if (top_k > 0 && top_k < (int)items.size()) {
        std::nth_element(items.begin(), items.begin() + top_k, items.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        items.resize((size_t)top_k);
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    double sum = 0.0;
    std::vector<double> probs(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        probs[i] = std::exp((double)(items[i].first - max_v));
        sum += probs[i];
    }
    if (top_p > 0.0f && top_p < 1.0f && items.size() > 1) {
        double cdf = 0.0;
        size_t keep = items.size();
        for (size_t i = 0; i < items.size(); ++i) {
            cdf += probs[i] / sum;
            if (cdf >= (double)top_p) { keep = i + 1; break; }
        }
        items.resize(keep);
        probs.resize(keep);
        sum = 0.0;
        for (double p : probs) sum += p;
    }
    double u = ((double)(xorshift32(rng) & 0xFFFFFFu) / 16777216.0) * sum;
    double acc = 0.0;
    for (size_t i = 0; i < items.size(); ++i) {
        acc += probs[i];
        if (u <= acc) return items[i].second;
    }
    return items.back().second;
}

struct LlmTtsMetalEngine {
    tfp90::MetalBase mb;
    int arch_mode = 0;
    int d_model = 1024, num_layers = 12, num_heads = 16, num_kv_heads = 8, head_dim = 64, mlp_dim = 2816;
    int is_rms = 1, has_ln_bias = 0, is_gated = 1, act_type = 0;
    int has_bias = 0, has_qkv_bias = 0, has_out_bias = 0, has_mlp_bias = 0;
    int has_qk_norm = 1, has_rope = 1, is_causal = 1, has_pos_emb = 0, max_pos = 0;
    int text_vocab = 32768, num_codebooks = 8, num_heads_out = 8, n_codes_given = 0;
    int codec_vocab = 2048, codec_vocab_pad = 2048;
    float rope_theta = 1000000.0f, ln_eps = 1e-6f;

    NSUInteger text_emb = 0, codec_emb = 0, pos_emb = 0, final_ln_w = 0, final_ln_b = 0, codec_heads_w = 0;
    std::vector<LayerOffs> layers;

    id<MTLComputePipelineState> p_norm, p_qkv_rope, p_gqa_attn, p_res_norm, p_ffn_act;
    id<MTLComputePipelineState> p_text_emb, p_text_pos, p_emb_pos, p_fine_emb, p_cb_emb, p_take_last;
    id<MTLComputePipelineState> p_qkv_pos, p_attn_mask, p_gqa_decode, p_gemv_m1, p_rules;
    id<MTLComputePipelineState> p_am_part, p_am_final, p_commit, p_cb_argmax, p_slice_logits, p_slice_out;

    int cap_B = 0, cap_S = 0, cap_steps = 0;
    size_t cap_log_rows = 0;
    id<MTLBuffer> b_zero_d = nil;
    id<MTLBuffer> b_ids = nil, b_in_emb = nil, b_mask = nil, b_pos_ids = nil, b_pos_bias = nil;
    id<MTLBuffer> b_res = nil, b_xnorm = nil, b_last_h = nil;
    id<MTLBuffer> b_qkv = nil, b_attn = nil, b_mlp_in = nil, b_mlp_out = nil;
    id<MTLBuffer> b_kc = nil, b_vc = nil;
    id<MTLBuffer> b_logits_pad = nil, b_logits = nil, b_logits_f16 = nil;
    id<MTLBuffer> b_cur_codes = nil, b_hist = nil, b_finished = nil, b_seen = nil;
    id<MTLBuffer> b_am_pv = nil, b_am_pi = nil, b_argmax = nil;

    id<MTLBuffer> alloc_priv(size_t bytes) { return mb.alloc_private(bytes); }

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_B = cap_S = cap_steps = 0;
        cap_log_rows = 0;
        mb.drop({ &b_ids, &b_in_emb, &b_mask, &b_pos_ids, &b_pos_bias, &b_res, &b_xnorm, &b_last_h, &b_qkv, &b_attn, &b_mlp_in,
                  &b_mlp_out, &b_kc, &b_vc, &b_logits_pad, &b_logits, &b_logits_f16, &b_cur_codes, &b_hist, &b_finished, &b_seen,
                  &b_am_pv, &b_am_pi, &b_argmax });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int max_S, int max_new, size_t log_rows, bool need_seen = false) {
        if (B > cap_B || max_S > cap_S || max_new > cap_steps) {
            int nB = std::max(B, cap_B);
            int nS = std::max(max_S, std::max(cap_S, 1));
            int nN = std::max(max_new, std::max(cap_steps, 1));
            int qkv_d = (num_heads + 2 * num_kv_heads) * head_dim;
            int mlp_in_d = is_gated ? (2 * mlp_dim) : mlp_dim;
            size_t ids_k = (arch_mode == 2) ? (size_t)num_codebooks : 1;
            b_ids       = mb.alloc((size_t)nB * nS * ids_k * 4);
            b_in_emb    = mb.alloc((size_t)nB * nS * d_model * 4);
            b_mask      = mb.alloc((size_t)nB * nS * 4);
            b_pos_ids   = mb.alloc((size_t)nB * nS * 4);
            b_pos_bias  = mb.alloc((size_t)nB * 4);
            b_res       = alloc_priv((size_t)nB * nS * d_model * 4);
            b_xnorm     = alloc_priv((size_t)nB * nS * d_model * 2);
            b_last_h    = alloc_priv((size_t)nB * d_model * 2);
            b_qkv       = alloc_priv((size_t)nB * nS * qkv_d * 2);
            b_attn      = alloc_priv((size_t)nB * nS * num_heads * head_dim * 2);
            b_mlp_in    = alloc_priv((size_t)nB * nS * mlp_in_d * 2);
            b_mlp_out   = alloc_priv((size_t)nB * nS * mlp_dim * 2);
            size_t kv_sz = (size_t)num_layers * nB * num_kv_heads * nS * head_dim * 2;
            b_kc        = alloc_priv(kv_sz);
            b_vc        = alloc_priv(kv_sz);
            b_cur_codes = mb.alloc((size_t)nB * std::max(num_codebooks, 1) * 4);
            b_hist      = mb.alloc((size_t)nB * nN * std::max(num_codebooks, 1) * 4);
            b_finished  = mb.alloc((size_t)nB * 4);
            b_am_pv     = alloc_priv((size_t)nB * 64 * 4);
            b_am_pi     = alloc_priv((size_t)nB * 64 * 4);
            b_argmax    = mb.alloc((size_t)nB * 4);
            cap_B = nB; cap_S = nS; cap_steps = nN;
        }
        if (log_rows > cap_log_rows) {
            cap_log_rows = log_rows;
            b_logits_pad = mb.alloc(cap_log_rows * (size_t)codec_vocab_pad * 4);
            b_logits     = mb.alloc(cap_log_rows * (size_t)codec_vocab * 4);
            b_logits_f16 = mb.alloc(cap_log_rows * (size_t)codec_vocab * 2);
        }
        if (need_seen && (!b_seen || [b_seen length] < (NSUInteger)((size_t)cap_B * codec_vocab))) {
            b_seen = mb.alloc((size_t)cap_B * codec_vocab);
        }
        return mb.has_room(g_last_error);
    }

    void linear_nt(id<MTLBuffer> A, NSUInteger w_off, id<MTLBuffer> C,
                   int M, int N, int K, bool out_f32, float beta = 0.0f,
                   bool add_bias = false, NSUInteger bias_off = 0, int act = -1, bool gated = false) {
        id<MTLBuffer> W = mb.weights.buf;
        if (M == 1 && (K & 3) == 0) {
            TtsGemvParams gp { N, K, out_f32 ? 1 : 0, (out_f32 && beta != 0.0f) ? 1 : 0, add_bias ? 1 : 0, act, gated ? 1 : 0 };
            auto e = mb.cenc();
            [e setComputePipelineState:p_gemv_m1];
            [e setBuffer:A offset:0 atIndex:0];
            [e setBuffer:W offset:w_off atIndex:1];
            [e setBuffer:(add_bias ? W : mb.dummy) offset:(add_bias ? bias_off : 0) atIndex:2];
            [e setBuffer:C offset:0 atIndex:3];
            [e setBytes:&gp length:sizeof(gp) atIndex:4];
            int cols_per_tg = gated ? 2 : 4;
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + cols_per_tg - 1) / cols_per_tg), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        mb.gemm_nt(A, 0, W, w_off, C, 0, M, N, K, out_f32, beta);
    }

    void run_step(int B, int S_q, int step_offset,
                  bool has_mask = false, int mask_len = 0,
                  bool has_pos_ids = false, bool has_pos_bias = false) {
        int M = B * S_q, D = d_model, S_k = step_offset + S_q;
        int ln_tpg = (D >= 768) ? 256 : 128;
        int qkv_d = (num_heads + 2 * num_kv_heads) * head_dim, q_d = num_heads * head_dim;
        int fc1_n = is_gated ? (2 * mlp_dim) : mlp_dim;
        size_t kv_stride_bytes = (size_t)B * num_kv_heads * cap_S * head_dim * 2;
        id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
        auto ln_b_buf = [&](NSUInteger off) -> id<MTLBuffer> {
            return (!is_rms && has_ln_bias) ? W : b_zero_d;
        };
        auto ln_b_off = [&](NSUInteger off) -> NSUInteger {
            return (!is_rms && has_ln_bias) ? off : 0;
        };
        {
            int wf32 = 0;
            ClmNormParams np { M, D, is_rms, (!is_rms && has_ln_bias) ? 1 : 0, ln_eps };
            auto e = mb.cenc();
            [e setBuffer:b_res offset:0 atIndex:0];
            [e setBuffer:W offset:layers[0].ln1_w atIndex:1];
            [e setBuffer:ln_b_buf(layers[0].ln1_b) offset:ln_b_off(layers[0].ln1_b) atIndex:2];
            [e setBuffer:b_xnorm offset:0 atIndex:3];
            [e setBytes:&wf32 length:4 atIndex:4];
            [e setBytes:&np length:sizeof(np) atIndex:5];
            mb.disp_groups(p_norm, M, 1, 1, ln_tpg);
        }
        bool use_custom_qkv = (has_pos_ids || has_pos_bias);
        for (int l = 0; l < num_layers; ++l) {
            const auto& lo = layers[l];
            NSUInteger kv_off = (NSUInteger)(l * kv_stride_bytes);
            linear_nt(b_xnorm, lo.qkv_w, b_qkv, M, qkv_d, D, false);
            if (use_custom_qkv) {
                TtsQkvPosParams qp { B, S_q, num_heads, num_kv_heads, head_dim, cap_S, step_offset,
                                     has_qkv_bias, has_qk_norm, has_rope,
                                     has_pos_ids ? 1 : 0, has_pos_bias ? 1 : 0, rope_theta, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:has_qkv_bias ? W : Z offset:has_qkv_bias ? lo.qkv_b : 0 atIndex:1];
                [e setBuffer:has_qk_norm ? W : Z offset:has_qk_norm ? lo.q_nw : 0 atIndex:2];
                [e setBuffer:has_qk_norm ? W : Z offset:has_qk_norm ? lo.k_nw : 0 atIndex:3];
                [e setBuffer:b_kc offset:kv_off atIndex:4];
                [e setBuffer:b_vc offset:kv_off atIndex:5];
                [e setBuffer:has_pos_ids ? b_pos_ids : Z offset:0 atIndex:6];
                [e setBuffer:has_pos_bias ? b_pos_bias : Z offset:0 atIndex:7];
                [e setBytes:&qp length:sizeof(qp) atIndex:8];
                mb.disp_groups(p_qkv_pos, M, num_heads + 2 * num_kv_heads, 1, 32);
            } else {
                ClmQkvRopeParams rp { B, S_q, num_heads, num_kv_heads, head_dim, cap_S, step_offset,
                                      has_qkv_bias, has_qk_norm, has_rope, head_dim, rope_theta, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:has_qkv_bias ? W : Z offset:has_qkv_bias ? lo.qkv_b : 0 atIndex:1];
                [e setBuffer:has_qk_norm ? W : Z offset:has_qk_norm ? lo.q_nw : 0 atIndex:2];
                [e setBuffer:has_qk_norm ? W : Z offset:has_qk_norm ? lo.k_nw : 0 atIndex:3];
                [e setBuffer:b_kc offset:kv_off atIndex:4];
                [e setBuffer:b_vc offset:kv_off atIndex:5];
                [e setBytes:&rp length:sizeof(rp) atIndex:6];
                mb.disp_groups(p_qkv_rope, M, num_heads + 2 * num_kv_heads, 1, 32);
            }
            if (S_q == 1 && mb.step_attn(head_dim,
                    { B, 1, S_k, num_heads, num_heads / num_kv_heads, cap_S, qkv_d, 0, step_offset, is_causal, 0, 0, mask_len, 0, 1.0f / std::sqrt((float)head_dim) },
                    {b_qkv}, {b_kc, kv_off}, {b_vc, kv_off}, {b_attn}, {}, {has_mask ? b_mask : nil})) goto attn_done;
            if (S_q == 1 && head_dim <= 128) {
                TtsAttnMaskParams mp { B, 1, S_k, num_heads, num_kv_heads, head_dim, cap_S,
                                       step_offset, is_causal, has_mask ? 1 : 0, mask_len,
                                       1.0f / std::sqrt((float)head_dim) };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:b_kc offset:kv_off atIndex:1];
                [e setBuffer:b_vc offset:kv_off atIndex:2];
                [e setBuffer:has_mask ? b_mask : Z offset:0 atIndex:3];
                [e setBuffer:b_attn offset:0 atIndex:4];
                [e setBytes:&mp length:sizeof(mp) atIndex:5];
                mb.disp_groups(p_gqa_decode, num_heads, B, 1, 256);
                goto attn_done;
            }
            {
                auto ap = tfp90::TiledAttnParams::cached(
                    B, S_q, S_k, num_heads, num_kv_heads, head_dim, cap_S,
                    step_offset, is_causal, 1.0f / std::sqrt((float)head_dim));
                ap.hide_row = has_mask ? mask_len : 0;
                if (mb.tiled_attn(head_dim, ap, {b_qkv}, {b_kc, kv_off}, {b_vc, kv_off}, {b_attn}, {}, {}, {}, {has_mask ? b_mask : nil}))
                    goto attn_done;
            }
            if (has_mask || !is_causal) {
                TtsAttnMaskParams mp { B, S_q, S_k, num_heads, num_kv_heads, head_dim, cap_S,
                                       step_offset, is_causal, has_mask ? 1 : 0, mask_len,
                                       1.0f / std::sqrt((float)head_dim) };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:b_kc offset:kv_off atIndex:1];
                [e setBuffer:b_vc offset:kv_off atIndex:2];
                [e setBuffer:has_mask ? b_mask : Z offset:0 atIndex:3];
                [e setBuffer:b_attn offset:0 atIndex:4];
                [e setBytes:&mp length:sizeof(mp) atIndex:5];
                mb.disp_groups(p_attn_mask, S_q, num_heads, B, 32);
            } else {
                ClmAttnParams ap { B, S_q, S_k, num_heads, num_kv_heads, head_dim, cap_S,
                                   step_offset, is_causal, 0, 1.0f / std::sqrt((float)head_dim), 0.0f };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:b_kc offset:kv_off atIndex:1];
                [e setBuffer:b_vc offset:kv_off atIndex:2];
                [e setBuffer:b_attn offset:0 atIndex:3];
                [e setBytes:&ap length:sizeof(ap) atIndex:4];
                mb.disp_groups(p_gqa_attn, S_q, num_heads, B, 32);
            }
        attn_done:;
            linear_nt(b_attn, lo.out_w, b_res, M, D, q_d, true, 1.0f);
            {
                ClmResNormParams rnp { M, D, is_rms, has_out_bias, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:has_out_bias ? W : Z offset:has_out_bias ? lo.out_b : 0 atIndex:1];
                [e setBuffer:W offset:lo.ln2_w atIndex:2];
                [e setBuffer:ln_b_buf(lo.ln2_b) offset:ln_b_off(lo.ln2_b) atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
            if (M == 1 && (D & 3) == 0) {
                linear_nt(b_xnorm, lo.fc1_w, b_mlp_out, 1, mlp_dim, D, false, 0.0f,
                          has_mlp_bias != 0, lo.fc1_b, act_type, is_gated != 0);
            } else {
                mb.gemm_nt(b_xnorm, 0, W, lo.fc1_w, b_mlp_in, 0, M, fc1_n, D, false);
                ClmActParams acp { M, mlp_dim, act_type, is_gated, has_mlp_bias };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_in offset:0 atIndex:0];
                [e setBuffer:has_mlp_bias ? W : Z offset:has_mlp_bias ? lo.fc1_b : 0 atIndex:1];
                [e setBuffer:b_mlp_out offset:0 atIndex:2];
                [e setBytes:&acp length:sizeof(acp) atIndex:3];
                mb.disp_threads_2d(p_ffn_act, mlp_dim / 4, M);
            }
            linear_nt(b_mlp_out, lo.fc2_w, b_res, M, D, mlp_dim, true, 1.0f);
            bool has_next = (l + 1 < num_layers);
            {
                ClmResNormParams rnp { M, D, is_rms, has_mlp_bias, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:has_mlp_bias ? W : Z offset:has_mlp_bias ? lo.fc2_b : 0 atIndex:1];
                [e setBuffer:W offset:has_next ? layers[l + 1].ln1_w : final_ln_w atIndex:2];
                NSUInteger next_b = has_next ? layers[l + 1].ln1_b : final_ln_b;
                [e setBuffer:ln_b_buf(next_b) offset:ln_b_off(next_b) atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
        }
    }

    int generate_codes(const int* prompt_ids, int B, int S_prompt, int max_new_steps,
                       int* out_codes, float* out_first_logits, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, S_prompt + max_new_steps + 2, max_new_steps, (size_t)B * num_codebooks)) return failed();
            int M_p = B * S_prompt;
            std::memcpy(b_ids.contents, prompt_ids, (size_t)M_p * 4);
            mb.begin_pass();
            id<MTLBuffer> W = mb.weights.buf;
            {
                TtsTextEmbParams ep { M_p, d_model, text_vocab };
                auto e = mb.cenc();
                [e setBuffer:b_ids offset:0 atIndex:0]; [e setBuffer:W offset:text_emb atIndex:1];
                [e setBuffer:b_res offset:0 atIndex:2]; [e setBytes:&ep length:sizeof(ep) atIndex:3];
                mb.disp_threads_2d(p_text_emb, d_model, M_p);
            }
            run_step(B, S_prompt, 0);
            {
                TtsTakeLastParams tp { B, S_prompt, d_model };
                auto e = mb.cenc();
                [e setBuffer:b_xnorm offset:0 atIndex:0]; [e setBuffer:b_last_h offset:0 atIndex:1];
                [e setBytes:&tp length:sizeof(tp) atIndex:2];
                mb.disp_threads_2d(p_take_last, d_model, B, 64, 1);
            }
            int K_Vpad = num_codebooks * codec_vocab_pad;
            mb.gemm_nt(b_last_h, 0, W, codec_heads_w, b_logits_pad, 0, B, K_Vpad, d_model, true);
            if (out_first_logits) {
                TtsSliceParams sp { B, num_codebooks, codec_vocab, codec_vocab_pad };
                auto e = mb.cenc();
                [e setBuffer:b_logits_pad offset:0 atIndex:0]; [e setBuffer:b_logits offset:0 atIndex:1];
                [e setBytes:&sp length:sizeof(sp) atIndex:2];
                mb.disp_threads_2d(p_slice_logits, codec_vocab, B * num_codebooks);
            }
            {
                TtsArgmaxParams ap { B, num_codebooks, codec_vocab, codec_vocab_pad, 0, max_new_steps };
                auto e = mb.cenc();
                [e setBuffer:b_logits_pad offset:0 atIndex:0]; [e setBuffer:b_cur_codes offset:0 atIndex:1];
                [e setBuffer:b_hist offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                mb.disp_groups(p_cb_argmax, B * num_codebooks, 1, 1, 256);
            }
            for (int s = 1; s < max_new_steps; ++s) {
                {
                    TtsCbEmbParams ep { B, num_codebooks, codec_vocab, d_model };
                    auto e = mb.cenc();
                    [e setBuffer:b_cur_codes offset:0 atIndex:0]; [e setBuffer:W offset:codec_emb atIndex:1];
                    [e setBuffer:b_res offset:0 atIndex:2]; [e setBytes:&ep length:sizeof(ep) atIndex:3];
                    mb.disp_threads_2d(p_cb_emb, d_model, B, 64, 1);
                }
                run_step(B, 1, S_prompt + s - 1);
                mb.gemm_nt(b_xnorm, 0, W, codec_heads_w, b_logits_pad, 0, B, K_Vpad, d_model, true);
                {
                    TtsArgmaxParams ap { B, num_codebooks, codec_vocab, codec_vocab_pad, s, max_new_steps };
                    auto e = mb.cenc();
                    [e setBuffer:b_logits_pad offset:0 atIndex:0]; [e setBuffer:b_cur_codes offset:0 atIndex:1];
                    [e setBuffer:b_hist offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    mb.disp_groups(p_cb_argmax, B * num_codebooks, 1, 1, 256);
                }
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            if (out_first_logits) std::memcpy(out_first_logits, b_logits.contents, (size_t)B * num_codebooks * codec_vocab * 4);
            std::memcpy(out_codes, b_hist.contents, (size_t)B * max_new_steps * num_codebooks * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_host(
        const void* ids_in, int ids_bytes,
        const void* embeds_in, int embeds_is_f16,
        const int* mask_in, const int* pos_in,
        int B, int S, int head_idx, int fine_active_k,
        void* out_logits, int out_is_f16, double* out_ms)
    {
        @autoreleasepool {
            if (head_idx < 0 || head_idx >= num_heads_out) {
                g_last_error = "head_idx out of range"; return -1;
            }
            if (arch_mode == 2 && ids_in && (fine_active_k <= 0 || fine_active_k > num_codebooks)) {
                g_last_error = "fine_active_k out of range"; return -1;
            }
            auto t0 = std::chrono::steady_clock::now();
            int M = B * S;
            if (!ensure_bufs(B, S, 1, (size_t)M)) return failed();
            if (embeds_in) {
                std::memcpy(b_in_emb.contents, embeds_in, (size_t)M * d_model * (embeds_is_f16 ? 2 : 4));
            } else if (ids_in) {
                size_t cnt = (size_t)M * ((arch_mode == 2) ? (size_t)num_codebooks : 1);
                if (ids_bytes == 8) {
                    const int64_t* src = static_cast<const int64_t*>(ids_in);
                    int* dst = static_cast<int*>(b_ids.contents);
                    for (size_t i = 0; i < cnt; ++i) dst[i] = (int)src[i];
                } else {
                    std::memcpy(b_ids.contents, ids_in, cnt * 4);
                }
            }
            bool has_m = (mask_in != nullptr), has_p = (pos_in != nullptr);
            if (has_m) std::memcpy(b_mask.contents, mask_in, (size_t)M * 4);
            if (has_p) std::memcpy(b_pos_ids.contents, pos_in, (size_t)M * 4);

            id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
            mb.begin_pass();
            if (embeds_in) {
                TtsEmbPosParams ep { B, S, d_model, max_pos, 0, has_pos_emb, has_p ? 1 : 0, embeds_is_f16 };
                auto e = mb.cenc();
                [e setBuffer:b_in_emb offset:0 atIndex:0];
                [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:1];
                [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:2];
                [e setBuffer:b_res offset:0 atIndex:3];
                [e setBytes:&ep length:sizeof(ep) atIndex:4];
                mb.disp_threads_2d(p_emb_pos, d_model, M);
            } else if (arch_mode == 2) {
                TtsFineEmbParams ep { B, S, num_codebooks, fine_active_k, codec_vocab, d_model, max_pos, has_pos_emb, has_p ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:b_ids offset:0 atIndex:0];
                [e setBuffer:W offset:codec_emb atIndex:1];
                [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:2];
                [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:3];
                [e setBuffer:b_res offset:0 atIndex:4];
                [e setBytes:&ep length:sizeof(ep) atIndex:5];
                mb.disp_threads_2d(p_fine_emb, d_model, M);
            } else {
                TtsTextPosParams ep { B, S, d_model, text_vocab, max_pos, 0, has_pos_emb, has_p ? 1 : 0, 0 };
                auto e = mb.cenc();
                [e setBuffer:b_ids offset:0 atIndex:0];
                [e setBuffer:W offset:text_emb atIndex:1];
                [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:2];
                [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:3];
                [e setBuffer:Z offset:0 atIndex:4];
                [e setBuffer:b_res offset:0 atIndex:5];
                [e setBytes:&ep length:sizeof(ep) atIndex:6];
                mb.disp_threads_2d(p_text_pos, d_model, M);
            }
            run_step(B, S, 0, has_m, S, has_p, false);
            NSUInteger head_off = codec_heads_w + (NSUInteger)((size_t)head_idx * codec_vocab_pad * d_model * 2);
            if (M == 1 && (d_model & 3) == 0) {
                linear_nt(b_xnorm, head_off, out_is_f16 ? b_logits_f16 : b_logits, 1, codec_vocab, d_model, !out_is_f16);
            } else {
                mb.gemm_nt(b_xnorm, 0, W, head_off, b_logits_pad, 0, M, codec_vocab_pad, d_model, true);
                TtsSliceOutParams sp { M, codec_vocab, codec_vocab_pad, out_is_f16 ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:b_logits_pad offset:0 atIndex:0];
                [e setBuffer:out_is_f16 ? b_logits_f16 : b_logits offset:0 atIndex:1];
                [e setBytes:&sp length:sizeof(sp) atIndex:2];
                mb.disp_threads_2d(p_slice_out, codec_vocab, M);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            if (out_is_f16) std::memcpy(out_logits, b_logits_f16.contents, (size_t)M * codec_vocab * 2);
            else std::memcpy(out_logits, b_logits.contents, (size_t)M * codec_vocab * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int generate_causal_host(
        const int* ids_in, const void* embeds_in, int embeds_is_f16,
        const int* mask_in, const int* pos_in, const int* pos_bias_in,
        int B, int S_prompt, int max_new_steps,
        int do_sample, float temperature, int top_k, float top_p, uint32_t seed,
        int eos_id, int pad_id, int min_new_tokens, float min_eos_p, float rep_penalty,
        int suppress_mode, int sem_vocab, int cb_offset, int cb_size,
        int* out_tokens, int* out_actual_steps, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            bool need_seen = (rep_penalty != 1.0f);
            if (!ensure_bufs(B, S_prompt + max_new_steps + 2, max_new_steps, (size_t)B, need_seen)) return failed();
            int M_p = B * S_prompt;
            if (embeds_in) {
                std::memcpy(b_in_emb.contents, embeds_in, (size_t)M_p * d_model * (embeds_is_f16 ? 2 : 4));
            } else if (ids_in) {
                std::memcpy(b_ids.contents, ids_in, (size_t)M_p * 4);
            }
            bool has_m = (mask_in != nullptr), has_p = (pos_in != nullptr), has_pb = (pos_bias_in != nullptr);
            if (has_m) std::memcpy(b_mask.contents, mask_in, (size_t)M_p * 4);
            if (has_p) std::memcpy(b_pos_ids.contents, pos_in, (size_t)M_p * 4);
            if (has_pb) std::memcpy(b_pos_bias.contents, pos_bias_in, (size_t)B * 4);
            int* p_fin = static_cast<int*>(b_finished.contents);
            for (int b = 0; b < B; ++b) p_fin[b] = 0;
            if (need_seen) {
                std::memset(b_seen.contents, 0, (size_t)B * codec_vocab);
                if (ids_in) {
                    uint8_t* ps = static_cast<uint8_t*>(b_seen.contents);
                    for (int b = 0; b < B; ++b)
                        for (int s = 0; s < S_prompt; ++s) {
                            int t = ids_in[b * S_prompt + s];
                            if (t >= 0 && t < codec_vocab) ps[(size_t)b * codec_vocab + t] = 1;
                        }
                }
            }

            id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
            bool need_rules = (suppress_mode != 0 || min_new_tokens > 0 || min_eos_p > 0.0f || rep_penalty != 1.0f);
            bool use_gemv_lm = (B == 1 && (d_model & 3) == 0);
            int l_stride = use_gemv_lm ? codec_vocab : codec_vocab_pad;
            id<MTLBuffer> l_buf = use_gemv_lm ? b_logits : b_logits_pad;

            auto emit_rules_and_argmax = [&](int step) {
                if (need_rules) {
                    TtsLogitsRuleParams rp { B, codec_vocab, l_stride, suppress_mode, sem_vocab,
                                             cb_offset, cb_size, eos_id, min_new_tokens, step,
                                             need_seen ? 1 : 0, min_eos_p, rep_penalty };
                    auto e = mb.cenc();
                    [e setBuffer:l_buf offset:0 atIndex:0];
                    [e setBuffer:need_seen ? b_seen : Z offset:0 atIndex:1];
                    [e setBytes:&rp length:sizeof(rp) atIndex:2];
                    mb.disp_groups(p_rules, B, 1, 1, 256);
                }
                if (!do_sample) {
                    const int n_parts = 64;
                    TtsArgmaxPartParams app { B, codec_vocab, l_stride, n_parts };
                    auto e = mb.cenc();
                    [e setComputePipelineState:p_am_part];
                    [e setBuffer:l_buf offset:0 atIndex:0];
                    [e setBuffer:b_am_pv offset:0 atIndex:1];
                    [e setBuffer:b_am_pi offset:0 atIndex:2];
                    [e setBytes:&app length:sizeof(app) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_parts, (NSUInteger)B, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e setComputePipelineState:p_am_final];
                    [e setBuffer:b_am_pv offset:0 atIndex:0];
                    [e setBuffer:b_am_pi offset:0 atIndex:1];
                    [e setBuffer:b_argmax offset:0 atIndex:2];
                    [e setBytes:&app length:sizeof(app) atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    TtsCommitParams cp { B, step, max_new_steps, codec_vocab, eos_id, pad_id, need_seen ? 1 : 0 };
                    [e setBuffer:b_argmax offset:0 atIndex:0];
                    [e setBuffer:b_cur_codes offset:0 atIndex:1];
                    [e setBuffer:b_hist offset:0 atIndex:2];
                    [e setBuffer:b_finished offset:0 atIndex:3];
                    [e setBuffer:need_seen ? b_seen : Z offset:0 atIndex:4];
                    [e setBytes:&cp length:sizeof(cp) atIndex:5];
                    mb.disp_threads_1d(p_commit, B, 32);
                }
            };

            int done_steps = 0;
            if (!do_sample) {
                // 100% GPU-resident chunked decode (zero per-token CPU roundtrip!)
                const int chunk = (eos_id < 0) ? max_new_steps : 8;
                for (int c0 = 0; c0 < max_new_steps; c0 += chunk) {
                    int c1 = std::min(c0 + chunk, max_new_steps);
                    mb.begin_pass();
                    for (int step = c0; step < c1; ++step) {
                        if (step == 0) {
                            if (embeds_in) {
                                TtsEmbPosParams ep { B, S_prompt, d_model, max_pos, 0, has_pos_emb, has_p ? 1 : 0, embeds_is_f16 };
                                auto e = mb.cenc();
                                [e setBuffer:b_in_emb offset:0 atIndex:0];
                                [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:1];
                                [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:2];
                                [e setBuffer:b_res offset:0 atIndex:3];
                                [e setBytes:&ep length:sizeof(ep) atIndex:4];
                                mb.disp_threads_2d(p_emb_pos, d_model, M_p);
                            } else {
                                TtsTextPosParams ep { B, S_prompt, d_model, text_vocab, max_pos, 0, has_pos_emb, has_p ? 1 : 0, has_pb ? 1 : 0 };
                                auto e = mb.cenc();
                                [e setBuffer:b_ids offset:0 atIndex:0];
                                [e setBuffer:W offset:text_emb atIndex:1];
                                [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:2];
                                [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:3];
                                [e setBuffer:has_pb ? b_pos_bias : Z offset:0 atIndex:4];
                                [e setBuffer:b_res offset:0 atIndex:5];
                                [e setBytes:&ep length:sizeof(ep) atIndex:6];
                                mb.disp_threads_2d(p_text_pos, d_model, M_p);
                            }
                            run_step(B, S_prompt, 0, has_m, S_prompt, has_p, has_pb);
                            {
                                TtsTakeLastParams tp { B, S_prompt, d_model };
                                auto e = mb.cenc();
                                [e setBuffer:b_xnorm offset:0 atIndex:0];
                                [e setBuffer:b_last_h offset:0 atIndex:1];
                                [e setBytes:&tp length:sizeof(tp) atIndex:2];
                                mb.disp_threads_2d(p_take_last, d_model, B, 64, 1);
                            }
                            if (use_gemv_lm) linear_nt(b_last_h, codec_heads_w, b_logits, 1, codec_vocab, d_model, true);
                            else mb.gemm_nt(b_last_h, 0, W, codec_heads_w, b_logits_pad, 0, B, codec_vocab_pad, d_model, true);
                        } else {
                            {
                                TtsTextPosParams ep { B, 1, d_model, text_vocab, max_pos, S_prompt + step - 1, has_pos_emb, 0, has_pb ? 1 : 0 };
                                auto e = mb.cenc();
                                [e setBuffer:b_cur_codes offset:0 atIndex:0];
                                [e setBuffer:W offset:text_emb atIndex:1];
                                [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:2];
                                [e setBuffer:Z offset:0 atIndex:3];
                                [e setBuffer:has_pb ? b_pos_bias : Z offset:0 atIndex:4];
                                [e setBuffer:b_res offset:0 atIndex:5];
                                [e setBytes:&ep length:sizeof(ep) atIndex:6];
                                mb.disp_threads_2d(p_text_pos, d_model, B, 64, 1);
                            }
                            run_step(B, 1, S_prompt + step - 1, has_m, S_prompt, false, has_pb);
                            if (use_gemv_lm) linear_nt(b_xnorm, codec_heads_w, b_logits, 1, codec_vocab, d_model, true);
                            else mb.gemm_nt(b_xnorm, 0, W, codec_heads_w, b_logits_pad, 0, B, codec_vocab_pad, d_model, true);
                        }
                        emit_rules_and_argmax(step);
                    }
                    if (!mb.finish_pass(g_last_error)) return failed();
                    done_steps = c1;
                    if (eos_id >= 0) {
                        bool all_fin = true;
                        for (int b = 0; b < B; ++b) if (!p_fin[b]) { all_fin = false; break; }
                        if (all_fin) break;
                    }
                }
                int actual = done_steps;
                if (eos_id >= 0) {
                    int* p_hist = static_cast<int*>(b_hist.contents);
                    std::vector<int> rfin((size_t)B, 0);
                    for (int step = 0; step < done_steps; ++step) {
                        bool af = true;
                        for (int b = 0; b < B; ++b) {
                            if (p_hist[(size_t)b * max_new_steps + step] == eos_id) rfin[b] = 1;
                            if (!rfin[b]) af = false;
                        }
                        if (af) { actual = step + 1; break; }
                    }
                }
                int* p_hist = static_cast<int*>(b_hist.contents);
                for (int b = 0; b < B; ++b) {
                    std::memcpy(out_tokens + (size_t)b * max_new_steps, p_hist + (size_t)b * max_new_steps, (size_t)actual * 4);
                }
                if (out_actual_steps) *out_actual_steps = actual;
            } else {
                // Exact sampling path (top-k / top-p / temperature)
                uint32_t rng = seed ? seed : 1337u;
                std::vector<int> hist((size_t)B * max_new_steps, pad_id);
                int* p_cur = static_cast<int*>(b_cur_codes.contents);
                int actual = 0;
                for (int step = 0; step < max_new_steps; ++step) {
                    mb.begin_pass();
                    if (step == 0) {
                        if (embeds_in) {
                            TtsEmbPosParams ep { B, S_prompt, d_model, max_pos, 0, has_pos_emb, has_p ? 1 : 0, embeds_is_f16 };
                            auto e = mb.cenc();
                            [e setBuffer:b_in_emb offset:0 atIndex:0];
                            [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:1];
                            [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:2];
                            [e setBuffer:b_res offset:0 atIndex:3];
                            [e setBytes:&ep length:sizeof(ep) atIndex:4];
                            mb.disp_threads_2d(p_emb_pos, d_model, M_p);
                        } else {
                            TtsTextPosParams ep { B, S_prompt, d_model, text_vocab, max_pos, 0, has_pos_emb, has_p ? 1 : 0, has_pb ? 1 : 0 };
                            auto e = mb.cenc();
                            [e setBuffer:b_ids offset:0 atIndex:0];
                            [e setBuffer:W offset:text_emb atIndex:1];
                            [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:2];
                            [e setBuffer:has_p ? b_pos_ids : Z offset:0 atIndex:3];
                            [e setBuffer:has_pb ? b_pos_bias : Z offset:0 atIndex:4];
                            [e setBuffer:b_res offset:0 atIndex:5];
                            [e setBytes:&ep length:sizeof(ep) atIndex:6];
                            mb.disp_threads_2d(p_text_pos, d_model, M_p);
                        }
                        run_step(B, S_prompt, 0, has_m, S_prompt, has_p, has_pb);
                        {
                            TtsTakeLastParams tp { B, S_prompt, d_model };
                            auto e = mb.cenc();
                            [e setBuffer:b_xnorm offset:0 atIndex:0];
                            [e setBuffer:b_last_h offset:0 atIndex:1];
                            [e setBytes:&tp length:sizeof(tp) atIndex:2];
                            mb.disp_threads_2d(p_take_last, d_model, B, 64, 1);
                        }
                        if (use_gemv_lm) linear_nt(b_last_h, codec_heads_w, b_logits, 1, codec_vocab, d_model, true);
                        else mb.gemm_nt(b_last_h, 0, W, codec_heads_w, b_logits_pad, 0, B, codec_vocab_pad, d_model, true);
                    } else {
                        {
                            TtsTextPosParams ep { B, 1, d_model, text_vocab, max_pos, S_prompt + step - 1, has_pos_emb, 0, has_pb ? 1 : 0 };
                            auto e = mb.cenc();
                            [e setBuffer:b_cur_codes offset:0 atIndex:0];
                            [e setBuffer:W offset:text_emb atIndex:1];
                            [e setBuffer:has_pos_emb ? W : Z offset:has_pos_emb ? pos_emb : 0 atIndex:2];
                            [e setBuffer:Z offset:0 atIndex:3];
                            [e setBuffer:has_pb ? b_pos_bias : Z offset:0 atIndex:4];
                            [e setBuffer:b_res offset:0 atIndex:5];
                            [e setBytes:&ep length:sizeof(ep) atIndex:6];
                            mb.disp_threads_2d(p_text_pos, d_model, B, 64, 1);
                        }
                        run_step(B, 1, S_prompt + step - 1, has_m, S_prompt, false, has_pb);
                        if (use_gemv_lm) linear_nt(b_xnorm, codec_heads_w, b_logits, 1, codec_vocab, d_model, true);
                        else mb.gemm_nt(b_xnorm, 0, W, codec_heads_w, b_logits_pad, 0, B, codec_vocab_pad, d_model, true);
                    }
                    emit_rules_and_argmax(step);
                    if (!mb.finish_pass(g_last_error)) return failed();
                    const float* lptr = static_cast<const float*>(l_buf.contents);
                    bool all_fin = (eos_id >= 0);
                    for (int b = 0; b < B; ++b) {
                        int tok = p_fin[b] ? pad_id : sample_row_cpu(lptr + (size_t)b * l_stride, codec_vocab, temperature, top_k, top_p, rng);
                        p_cur[b] = tok;
                        hist[(size_t)b * max_new_steps + step] = tok;
                        if (need_seen && tok >= 0 && tok < codec_vocab) {
                            static_cast<uint8_t*>(b_seen.contents)[(size_t)b * codec_vocab + tok] = 1;
                        }
                        if (!p_fin[b] && eos_id >= 0 && tok == eos_id) p_fin[b] = 1;
                        if (!p_fin[b]) all_fin = false;
                    }
                    actual = step + 1;
                    if (all_fin) break;
                }
                for (int b = 0; b < B; ++b) {
                    std::memcpy(out_tokens + (size_t)b * max_new_steps, hist.data() + (size_t)b * max_new_steps, (size_t)actual * 4);
                }
                if (out_actual_steps) *out_actual_steps = actual;
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_llm_tts_last_error() { return g_last_error.c_str(); }
void tf_llm_tts_destroy(void* h) { if (h) delete static_cast<LlmTtsMetalEngine*>(h); }

void* tf_llm_tts_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new LlmTtsMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_llm_tts.metal", "llm_tts", "tf_llm_tts_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_blocks.metal", "tf_metal_step.metal", "tf_metal_causal_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->arch_mode       = tfp90::j_int(c, "arch_mode", 0);
        eng->d_model         = tfp90::j_int(c, "d_model", 1024);
        eng->num_layers      = tfp90::j_int(c, "num_layers", 12);
        eng->num_heads       = tfp90::j_int(c, "num_heads", 16);
        eng->num_kv_heads    = tfp90::j_int(c, "num_kv_heads", 8);
        eng->head_dim        = tfp90::j_int(c, "head_dim", eng->d_model / std::max(eng->num_heads, 1));
        eng->mlp_dim         = tfp90::j_int(c, "mlp_dim", 2816);
        eng->is_rms          = tfp90::j_int(c, "is_rms", 1);
        eng->has_ln_bias     = tfp90::j_int(c, "has_ln_bias", eng->is_rms ? 0 : 1);
        eng->is_gated        = tfp90::j_int(c, "is_gated", 1);
        eng->act_type        = tfp90::j_int(c, "act_type", 0);
        eng->has_bias        = tfp90::j_int(c, "has_bias", 0);
        eng->has_qkv_bias    = tfp90::j_int(c, "has_qkv_bias", eng->has_bias);
        eng->has_out_bias    = tfp90::j_int(c, "has_out_bias", eng->has_bias);
        eng->has_mlp_bias    = tfp90::j_int(c, "has_mlp_bias", eng->has_bias);
        eng->has_qk_norm     = tfp90::j_int(c, "has_qk_norm", 1);
        eng->has_rope        = tfp90::j_int(c, "has_rope", 1);
        eng->is_causal       = tfp90::j_int(c, "is_causal", 1);
        eng->has_pos_emb     = tfp90::j_int(c, "has_pos_emb", 0);
        eng->max_pos         = tfp90::j_int(c, "max_pos", 0);
        eng->rope_theta      = tfp90::j_float(c, "rope_theta", 1000000.0f);
        eng->ln_eps          = tfp90::j_float(c, "ln_eps", 1e-6f);
        eng->text_vocab      = tfp90::j_int(c, "text_vocab", 32768);
        eng->num_codebooks   = tfp90::j_int(c, "num_codebooks", 8);
        eng->num_heads_out   = tfp90::j_int(c, "num_heads_out", eng->num_codebooks);
        eng->n_codes_given   = tfp90::j_int(c, "n_codes_given", 0);
        eng->codec_vocab     = tfp90::j_int(c, "codec_vocab", 2048);
        eng->codec_vocab_pad = tfp90::j_int(c, "codec_vocab_pad", ((eng->codec_vocab + 7) / 8) * 8);

        auto& m = eng->mb;
        eng->b_zero_d = m.alloc((size_t)eng->d_model * 4);
        if (!m.has_room(g_last_error)) { delete eng; return nullptr; }
        std::memset(eng->b_zero_d.contents, 0, (size_t)eng->d_model * 4);

        auto off_if = [&](int on, const std::string& k) { return on ? m.off(k) : m.off_opt(k); };
        eng->text_emb      = off_if(eng->arch_mode != 2, "text_emb");
        eng->codec_emb     = off_if(eng->arch_mode != 1, "codec_emb");
        eng->pos_emb       = off_if(eng->has_pos_emb, "pos_emb");
        eng->final_ln_w    = m.off("final_ln.w");
        eng->final_ln_b    = off_if(eng->has_ln_bias, "final_ln.b");
        eng->codec_heads_w = m.off("codec_heads.w");
        eng->layers.resize((size_t)eng->num_layers);
        for (int i = 0; i < eng->num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& lo = eng->layers[i];
            lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = off_if(eng->has_ln_bias, p + "ln1.b");
            lo.qkv_w = m.off(p + "qkv.w"); lo.qkv_b = off_if(eng->has_qkv_bias, p + "qkv.b");
            lo.q_nw  = off_if(eng->has_qk_norm, p + "q_nw"); lo.k_nw = off_if(eng->has_qk_norm, p + "k_nw");
            lo.out_w = m.off(p + "out.w"); lo.out_b = off_if(eng->has_out_bias, p + "out.b");
            lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = off_if(eng->has_ln_bias, p + "ln2.b");
            lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = off_if(eng->has_mlp_bias, p + "fc1.b");
            lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = off_if(eng->has_mlp_bias, p + "fc2.b");
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }

        eng->p_norm         = m.pso("clm_norm_f32_to_f16");
        eng->p_qkv_rope     = m.pso("clm_qkv_rope_scatter_f16");
        eng->p_gqa_attn     = m.pso("clm_gqa_attn_f16");
        eng->p_res_norm     = m.pso("clm_res_norm_f32_to_f16");
        eng->p_ffn_act      = m.pso("clm_ffn_act_f16");
        eng->p_text_emb     = m.pso("tts_text_embed_f32");
        eng->p_text_pos     = m.pso("tts_text_embed_pos_f32");
        eng->p_emb_pos      = m.pso("tts_embeds_pos_f32");
        eng->p_fine_emb     = m.pso("tts_fine_embed_sum_pos_f32");
        eng->p_cb_emb       = m.pso("tts_codebook_embed_sum_f32");
        eng->p_take_last    = m.pso("tts_take_last_f16");
        eng->p_qkv_pos      = m.pso("tts_qkv_rope_pos_scatter_f16");
        eng->p_attn_mask    = m.pso("tts_gqa_attn_mask_f16");
        eng->p_gqa_decode   = m.pso("tts_gqa_decode_f16");
        m.init_step_attn();
        eng->p_gemv_m1      = m.pso("tts_gemv_m1_nt_f16");
        eng->p_rules        = m.pso("tts_apply_logits_rules_f32");
        eng->p_am_part      = m.pso("tts_argmax_part_f32");
        eng->p_am_final     = m.pso("tts_argmax_final_f32");
        eng->p_commit       = m.pso("tts_commit_causal_token");
        eng->p_cb_argmax    = m.pso("tts_multi_codebook_argmax_f32");
        eng->p_slice_logits = m.pso("tts_slice_logits_f32");
        eng->p_slice_out    = m.pso("tts_slice_logits_out");
        return (void*)eng;
    }
}

int tf_llm_tts_generate(void* h, const int* prompt_ids, int B, int S_prompt, int max_new,
                        int* out_codes, float* out_logits, double* ms) {
    if (!h || !prompt_ids || !out_codes) return -1;
    return static_cast<LlmTtsMetalEngine*>(h)->generate_codes(prompt_ids, B, S_prompt, max_new, out_codes, out_logits, ms);
}

int tf_llm_tts_forward_host(
    void* h, const void* ids_in, int ids_bytes, const void* embeds_in, int embeds_is_f16,
    const int* mask_in, const int* pos_in, int B, int S, int head_idx, int fine_active_k,
    void* out_logits, int out_is_f16, double* ms) {
    if (!h || !out_logits) return -1;
    return static_cast<LlmTtsMetalEngine*>(h)->forward_host(
        ids_in, ids_bytes, embeds_in, embeds_is_f16, mask_in, pos_in,
        B, S, head_idx, fine_active_k, out_logits, out_is_f16, ms);
}

int tf_llm_tts_generate_causal_host(
    void* h, const int* ids_in, const void* embeds_in, int embeds_is_f16,
    const int* mask_in, const int* pos_in, const int* pos_bias_in,
    int B, int S_prompt, int max_new_steps,
    int do_sample, float temperature, int top_k, float top_p, uint32_t seed,
    int eos_id, int pad_id, int min_new_tokens, float min_eos_p, float rep_penalty,
    int suppress_mode, int sem_vocab, int cb_offset, int cb_size,
    int* out_tokens, int* out_actual_steps, double* ms) {
    if (!h || !out_tokens) return -1;
    return static_cast<LlmTtsMetalEngine*>(h)->generate_causal_host(
        ids_in, embeds_in, embeds_is_f16, mask_in, pos_in, pos_bias_in,
        B, S_prompt, max_new_steps, do_sample, temperature, top_k, top_p, seed,
        eos_id, pad_id, min_new_tokens, min_eos_p, rep_penalty,
        suppress_mode, sem_vocab, cb_offset, cb_size, out_tokens, out_actual_steps, ms);
}
}
