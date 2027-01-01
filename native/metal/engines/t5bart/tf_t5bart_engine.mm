// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal T5 / mT5 / UMT5 / BART / mBART Engine (tf_t5bart_engine.mm)
// Single-encoder GEMV/GEMM dispatch + W4 variable-length masks + W5 generation options.

#import "tf_metal_p90_rt.h"
#import "tf_metal_pick.h"
#import "tf_metal_relu.h"

#include <limits>
#include <unordered_set>

namespace {

struct EmbedParams {
    int B, S, D, vocab_size, max_pos, pos_offset, pos_start;
    int has_pos_emb, has_emb_ln, is_rms, is_pre_ln;
    float emb_scale, eps;
};
struct NormParams      { int M, D, is_rms, has_bias, write_f32, write_f16; float eps; };
struct RelBiasParams   { int S, H, num_buckets, max_distance, bidirectional; };
struct AttnParams      {
    int B, S_q, S_k, H, Dh, is_causal, step_offset, has_rel, q_stride, kv_max, rel_center, has_mask;
    float scale;
};
struct KVScatterParams { int B, S, H, Dh, max_steps, step_offset, src_stride, k_off, v_off; };
struct ResNormParams   { int M, D, is_rms, has_bias, do_ln, is_pre_ln, write_xnorm; float eps; float out_scale; };
struct ActParams       { int M, N, act_type, has_bias; };
struct BiasF16Params   { int M, N; };
struct SliceScaleParams{ int M, N, N_pad, has_bias; float scale; };
struct ArgmaxParams    { int B, V; };
struct ArgmaxPartParams{ int B, V, V_stride, n_parts; };
struct QkvScatterM1Params { int K, H, Dh, max_steps, step_offset, has_bias; };
struct StepUpdateParams{ int B, step, total_steps, pad_id, eos_id; };
struct GemmParams      { int M, N, K, out_f32, accum, has_bias, act_type; float scale; };

struct EncLayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0, rel_bias = 0;
};
struct DecLayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, self_qkv_w = 0, self_qkv_b = 0, self_out_w = 0, self_out_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, cross_q_w = 0, cross_q_b = 0, cross_kv_w = 0, cross_kv_b = 0, cross_out_w = 0, cross_out_b = 0;
    NSUInteger ln3_w = 0, ln3_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0, rel_bias = 0;
};

static thread_local std::string g_last_error;

struct T5BartMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    tfmetal::TokenPicker picker; // greedy searches
    tfmetal::ReluLayers relu;    // the feed-forward layers of the encoder, then of the decoder, when they have a ReLU
    ~T5BartMetalEngine() { m4.destroy(); }
    int d_model = 768, enc_layers_n = 12, dec_layers_n = 0, num_heads = 12, head_dim = 64, inner_dim = 768, mlp_dim = 3072;
    int vocab_size = 32128, vocab_size_pad = 32128;
    int is_rms = 1, is_pre_ln = 1, has_bias = 0, has_pos_emb = 0, max_pos = 1024, pos_offset = 0, has_emb_ln = 0;
    float emb_scale = 1.0f, ln_eps = 1e-6f, attn_scale = 1.0f, lm_head_scale = 1.0f;
    int has_rel_pos = 1, per_layer_rel_bias = 0, num_buckets = 32, max_distance = 128, act_type = 0;
    int has_enc_final_ln = 1, has_dec_final_ln = 1, has_lm_head = 0, has_lm_bias = 0;
    int pad_token_id = 0, decoder_start_token_id = 0, eos_token_id = 1;

    NSUInteger enc_tok_emb = 0, dec_tok_emb = 0, enc_pos_emb = 0, dec_pos_emb = 0;
    NSUInteger enc_emb_ln_w = 0, enc_emb_ln_b = 0, dec_emb_ln_w = 0, dec_emb_ln_b = 0;
    NSUInteger enc_final_ln_w = 0, enc_final_ln_b = 0, dec_final_ln_w = 0, dec_final_ln_b = 0;
    NSUInteger lm_head_w = 0, lm_head_b = 0;
    std::vector<EncLayerOffs> enc_layers;
    std::vector<DecLayerOffs> dec_layers;

    id<MTLComputePipelineState> p_embed, p_norm, p_rel_bias, p_enc_attn, p_enc_attn_64, p_kv_scatter, p_kv_scatter_v4, p_kv_attn;
    id<MTLComputePipelineState> p_res_norm, p_bias_act, p_add_bias_f16, p_scale_slice, p_argmax;
    id<MTLComputePipelineState> p_argmax_part, p_argmax_final, p_f32_to_f16;
    id<MTLComputePipelineState> p_gemv_m1, p_gemv_qkv_m1, p_gemm_8x32, p_step_update;

    int cap_B = 0, cap_S_enc = 0, cap_S_dec = 0, cap_logits = 0, cached_enc_rel_S = -1, cached_dec_rel_S = -1;
    id<MTLBuffer> b_enc_ids = nil, b_dec_ids = nil, b_enc_mask = nil, b_dec_mask = nil;
    id<MTLBuffer> b_res = nil, b_xnorm = nil, b_enc_out_f32 = nil, b_enc_out_f16 = nil;
    id<MTLBuffer> b_qkv = nil, b_attn = nil, b_mlp_in = nil, b_mlp_out = nil;
    id<MTLBuffer> b_logits_pad = nil, b_logits = nil, b_logits_f16 = nil, b_enc_f16_copy = nil;
    id<MTLBuffer> b_argmax = nil, b_argmax_pv = nil, b_argmax_pi = nil, b_finished = nil, b_gen_out = nil;
    id<MTLBuffer> b_self_k = nil, b_self_v = nil, b_cross_k = nil, b_cross_v = nil;
    std::vector<id<MTLBuffer>> b_enc_rel, b_dec_rel;

    id<MTLBuffer> alloc_priv(size_t bytes) { return mb.alloc_private(bytes); }

    // After a call that failed, the next one makes its buffers and tables again.
    int failed() {
        cap_B = cap_S_enc = cap_S_dec = cap_logits = 0;
        cached_enc_rel_S = cached_dec_rel_S = -1;
        mb.drop({ &b_enc_ids, &b_dec_ids, &b_enc_mask, &b_dec_mask, &b_res, &b_xnorm, &b_enc_out_f32, &b_enc_out_f16, &b_qkv, &b_attn,
                  &b_mlp_in, &b_mlp_out, &b_logits_pad, &b_logits, &b_logits_f16, &b_enc_f16_copy, &b_argmax, &b_argmax_pv,
                  &b_argmax_pi, &b_finished, &b_gen_out, &b_self_k, &b_self_v, &b_cross_k, &b_cross_v });
        return -1;
    }

    // `logits`: rows over the whole vocabulary that the call needs at once. A search looks at the last position of each text
    // only. Room for every position would be 10 GB for 32 texts of 128 tokens and the 250112 words of mT5.
    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int S_enc, int S_dec, int logits) {
        if (B <= cap_B && S_enc <= cap_S_enc && S_dec <= cap_S_dec && logits <= cap_logits) return true;
        cap_B = std::max(B, cap_B);
        cap_S_enc = std::max(S_enc, std::max(cap_S_enc, 1));
        cap_S_dec = std::max(S_dec, std::max(cap_S_dec, 1));
        cap_logits = (std::max({logits, cap_logits, 1}) + 7) / 8 * 8;
        int nS = std::max(cap_S_enc, cap_S_dec);
        size_t nM = (size_t)cap_B * nS;
        b_enc_ids = mb.alloc((size_t)cap_B * cap_S_enc * 4);
        b_dec_ids = mb.alloc((size_t)cap_B * cap_S_dec * 4);
        b_enc_mask = mb.alloc((size_t)cap_B * cap_S_enc * 4);
        b_dec_mask = mb.alloc((size_t)cap_B * cap_S_dec * 4);
        b_res = mb.alloc(nM * d_model * 4);
        b_xnorm = alloc_priv(nM * d_model * 2);
        b_enc_out_f32 = mb.alloc((size_t)cap_B * cap_S_enc * d_model * 4);
        b_enc_out_f16 = alloc_priv((size_t)cap_B * cap_S_enc * d_model * 2);
        b_enc_f16_copy = mb.alloc((size_t)cap_B * cap_S_enc * d_model * 2);
        b_qkv = alloc_priv(nM * 3 * inner_dim * 2);
        b_attn = alloc_priv(nM * inner_dim * 2);
        int mlp_in_dim = (act_type == 3) ? (2 * mlp_dim) : mlp_dim;
        b_mlp_in = alloc_priv(nM * mlp_in_dim * 2);
        b_mlp_out = alloc_priv(nM * mlp_dim * 2);
        if (has_lm_head) {
            b_logits_pad = alloc_priv((size_t)cap_logits * vocab_size_pad * 4);
            b_logits = mb.alloc((size_t)cap_logits * vocab_size * 4);
            b_logits_f16 = mb.alloc((size_t)cap_logits * vocab_size * 2);
            b_argmax = mb.alloc((size_t)cap_B * 4);
            b_argmax_pv = alloc_priv((size_t)cap_B * 64 * 4);
            b_argmax_pi = alloc_priv((size_t)cap_B * 64 * 4);
            b_finished = mb.alloc((size_t)cap_B * 4);
            b_gen_out = mb.alloc((size_t)cap_B * cap_S_dec * 4);
        }
        if (dec_layers_n > 0) {
            b_self_k = alloc_priv((size_t)dec_layers_n * cap_B * num_heads * cap_S_dec * head_dim * 2);
            b_self_v = alloc_priv((size_t)dec_layers_n * cap_B * num_heads * cap_S_dec * head_dim * 2);
            b_cross_k = alloc_priv((size_t)dec_layers_n * cap_B * num_heads * cap_S_enc * head_dim * 2);
            b_cross_v = alloc_priv((size_t)dec_layers_n * cap_B * num_heads * cap_S_enc * head_dim * 2);
        }
        return mb.has_room(g_last_error);
    }

    static inline int m4_epi_for(bool out_f32, float beta, int act) {
        if (out_f32) return (beta != 0.0f) ? tfmetal::M4_EPI_RESIDUAL : tfmetal::M4_EPI_FLOAT;
        if (act == 0) return tfmetal::M4_EPI_RELU;
        if (act == 1) return tfmetal::M4_EPI_GELU_EXACT;
        if (act == 2) return tfmetal::M4_EPI_GELU_TANH;
        if (act == 3) return tfmetal::M4_EPI_GEGLU_TANH;
        return tfmetal::M4_EPI_STORE;
    }

    // Returns true if bias (when requested) and activation (when requested) were fused into this call.
    bool linear_nt(id<MTLBuffer> A, NSUInteger w_off, id<MTLBuffer> C,
                   int M, int N, int K, bool out_f32, float beta = 0.0f,
                   bool add_bias = false, NSUInteger bias_off = 0, float scale = 1.0f, int act = -1) {
        id<MTLBuffer> W = mb.weights.buf;
        if (M == 1 && (K & 3) == 0) {
            GemmParams gp { 1, N, K, out_f32 ? 1 : 0, (out_f32 && beta != 0.0f) ? 1 : 0, add_bias ? 1 : 0, act, scale };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setComputePipelineState:p_gemv_m1];
            [e setBuffer:A offset:0 atIndex:0];
            [e setBuffer:W offset:w_off atIndex:1];
            [e setBuffer:(add_bias ? W : mb.dummy) offset:(add_bias ? bias_off : 0) atIndex:2];
            [e setBuffer:C offset:0 atIndex:3];
            [e setBytes:&gp length:sizeof(gp) atIndex:4];
            int cols_per_tg = (act == 3) ? 2 : 4;
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + cols_per_tg - 1) / cols_per_tg), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return true;
        }
        if ((M >= 5 || K % 128 == 0) && m4.ready && scale == 1.0f) {
            int epi = m4_epi_for(out_f32, beta, act);
            id<MTLComputeCommandEncoder> e = mb.cenc();
            if (m4.encode(e, A, 0, W, w_off, add_bias ? W : mb.dummy, add_bias ? bias_off : 0,
                          add_bias, C, 0, M, N, K, epi, 1.0f, false, true)) {
                return true;
            }
        }
        if (M >= 2 && M <= 4 && (K & 3) == 0) {
            GemmParams gp { M, N, K, out_f32 ? 1 : 0, (out_f32 && beta != 0.0f) ? 1 : 0, add_bias ? 1 : 0, act, scale };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setComputePipelineState:p_gemm_8x32];
            [e setBuffer:A offset:0 atIndex:0];
            [e setBuffer:W offset:w_off atIndex:1];
            [e setBuffer:(add_bias ? W : mb.dummy) offset:(add_bias ? bias_off : 0) atIndex:2];
            [e setBuffer:C offset:0 atIndex:3];
            [e setBytes:&gp length:sizeof(gp) atIndex:4];
            int cols_per_tg = (act == 3) ? 2 : 4;
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + cols_per_tg - 1) / cols_per_tg), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return true;
        }
        mb.gemm_nt(A, 0, W, w_off, C, 0, M, N, K, out_f32, beta);
        if (add_bias && !out_f32 && act < 0) {
            add_bias_f16(C, bias_off, M, N);
            return true;
        }
        return false;
    }

    void dispatch_res_norm(id<MTLBuffer> res, NSUInteger bias_off, bool add_bias,
                           NSUInteger ln_w, NSUInteger ln_b, id<MTLBuffer> xnorm,
                           int M, int D, bool do_ln, bool pre_ln, bool write_xn, float out_scale = 1.0f) {
        id<MTLBuffer> W = mb.weights.buf;
        ResNormParams rnp { M, D, is_rms, add_bias ? 1 : 0, do_ln ? 1 : 0, pre_ln ? 1 : 0, write_xn ? 1 : 0, ln_eps, out_scale };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:res offset:0 atIndex:0];
        [e setBuffer:(add_bias ? W : mb.dummy) offset:(add_bias ? bias_off : 0) atIndex:1];
        [e setBuffer:(do_ln ? W : mb.dummy) offset:(do_ln ? ln_w : 0) atIndex:2];
        [e setBuffer:(do_ln && !is_rms ? W : mb.dummy) offset:(do_ln && !is_rms ? ln_b : 0) atIndex:3];
        [e setBuffer:xnorm offset:0 atIndex:4];
        [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
        mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
    }

    void dispatch_kv_scatter(id<MTLBuffer> src, id<MTLBuffer> k_buf, NSUInteger k_boff,
                             id<MTLBuffer> v_buf, NSUInteger v_boff, const KVScatterParams& sp) {
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:src offset:0 atIndex:0];
        [e setBuffer:k_buf offset:k_boff atIndex:1];
        [e setBuffer:v_buf offset:v_boff atIndex:2];
        [e setBytes:&sp length:sizeof(sp) atIndex:3];
        int M = sp.B * sp.S;
        if (p_kv_scatter_v4 && (sp.Dh & 3) == 0) {
            mb.disp_threads_2d(p_kv_scatter_v4, (sp.H * sp.Dh) >> 2, M);
        } else {
            mb.disp_threads_2d(p_kv_scatter, sp.H * sp.Dh, M);
        }
    }

    void dispatch_ffn_fc1(NSUInteger fc1_w, NSUInteger fc1_b, int M, int D) {
        bool fused = (m4.ready && M >= 5) || (M <= 4 && (D & 3) == 0);
        if (fused && linear_nt(b_xnorm, fc1_w, b_mlp_out, M, mlp_dim, D, false, 0.0f,
                               has_bias != 0, fc1_b, 1.0f, act_type)) {
            return;
        }
        int fc1_out = (act_type == 3) ? (2 * mlp_dim) : mlp_dim;
        linear_nt(b_xnorm, fc1_w, b_mlp_in, M, fc1_out, D, false);
        ActParams acp { M, mlp_dim, act_type, has_bias };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:b_mlp_in offset:0 atIndex:0];
        [e setBuffer:has_bias ? mb.weights.buf : mb.dummy offset:has_bias ? fc1_b : 0 atIndex:1];
        [e setBuffer:b_mlp_out offset:0 atIndex:2];
        [e setBytes:&acp length:sizeof(acp) atIndex:3];
        mb.disp_threads_2d(p_bias_act, mlp_dim, M);
    }

    // b_res += the feed-forward layer of b_xnorm. False when the bias of the second product is still missing.
    bool dispatch_ffn(int layer, NSUInteger fc1_w, NSUInteger fc1_b, NSUInteger fc2_w, NSUInteger fc2_b, int M) {
        if (relu.encode(mb.cenc(), m4, layer, b_xnorm, M, b_mlp_out, b_res, true)) return true;
        dispatch_ffn_fc1(fc1_w, fc1_b, M, d_model);
        return linear_nt(b_mlp_out, fc2_w, b_res, M, d_model, mlp_dim, true, 1.0f, has_bias != 0, fc2_b);
    }

    void dispatch_argmax_parallel(int B, id<MTLBuffer> logits_buf, int stride) {
        const int n_parts = 64;
        ArgmaxPartParams app { B, vocab_size, stride, n_parts };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setComputePipelineState:p_argmax_part];
        [e setBuffer:logits_buf offset:0 atIndex:0];
        [e setBuffer:b_argmax_pv offset:0 atIndex:1];
        [e setBuffer:b_argmax_pi offset:0 atIndex:2];
        [e setBytes:&app length:sizeof(app) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_parts, (NSUInteger)B, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setComputePipelineState:p_argmax_final];
        [e setBuffer:b_argmax_pv offset:0 atIndex:0];
        [e setBuffer:b_argmax_pi offset:0 atIndex:1];
        [e setBuffer:b_argmax offset:0 atIndex:2];
        [e setBytes:&app length:sizeof(app) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void add_bias_f16(id<MTLBuffer> buf, NSUInteger bo, int M, int N) {
        BiasF16Params bp { M, N };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:buf offset:0 atIndex:0]; [e setBuffer:mb.weights.buf offset:bo atIndex:1];
        [e setBytes:&bp length:sizeof(bp) atIndex:2];
        mb.disp_threads_2d(p_add_bias_f16, N, M);
    }

    void ensure_rel_tables(int S_enc, int S_dec) {
        if (!has_rel_pos) return;
        id<MTLBuffer> W = mb.weights.buf;
        if (S_enc > 0 && cached_enc_rel_S != S_enc) {
            int nt = per_layer_rel_bias ? enc_layers_n : 1;
            b_enc_rel.resize((size_t)nt);
            size_t bytes = (size_t)num_heads * (2 * S_enc - 1) * 4;
            for (int l = 0; l < nt; ++l) {
                b_enc_rel[l] = mb.alloc(bytes);
                RelBiasParams rp { S_enc, num_heads, num_buckets, max_distance, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:W offset:enc_layers[l].rel_bias atIndex:0];
                [e setBuffer:b_enc_rel[l] offset:0 atIndex:1];
                [e setBytes:&rp length:sizeof(rp) atIndex:2];
                mb.disp_threads_2d(p_rel_bias, 2 * S_enc - 1, num_heads, 64, 1);
            }
            cached_enc_rel_S = S_enc;
        }
        if (dec_layers_n > 0 && S_dec > 0 && S_dec > cached_dec_rel_S) {
            int nt = per_layer_rel_bias ? dec_layers_n : 1;
            b_dec_rel.resize((size_t)nt);
            size_t bytes = (size_t)num_heads * (2 * S_dec - 1) * 4;
            for (int l = 0; l < nt; ++l) {
                b_dec_rel[l] = mb.alloc(bytes);
                RelBiasParams rp { S_dec, num_heads, num_buckets, max_distance, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:W offset:dec_layers[l].rel_bias atIndex:0];
                [e setBuffer:b_dec_rel[l] offset:0 atIndex:1];
                [e setBytes:&rp length:sizeof(rp) atIndex:2];
                mb.disp_threads_2d(p_rel_bias, 2 * S_dec - 1, num_heads, 64, 1);
            }
            cached_dec_rel_S = S_dec;
        }
    }

    void run_encoder_gpu(int B, int S, bool has_enc_mask) {
        int D = d_model, ID = inner_dim, M = B * S;
        int tpg = (D >= 768) ? 256 : 128;
        id<MTLBuffer> W = mb.weights.buf;
        {
            NSUInteger lw = has_emb_ln ? enc_emb_ln_w : (is_pre_ln ? enc_layers[0].ln1_w : 0);
            NSUInteger lb = has_emb_ln ? enc_emb_ln_b : (is_pre_ln && !is_rms ? enc_layers[0].ln1_b : 0);
            bool use_ln = (has_emb_ln || is_pre_ln);
            EmbedParams ep { B, S, D, vocab_size, max_pos, pos_offset, 0,
                             has_pos_emb, has_emb_ln, is_rms, (is_pre_ln && !has_emb_ln) ? 1 : 0, emb_scale, ln_eps };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:b_enc_ids offset:0 atIndex:0]; [e setBuffer:W offset:enc_tok_emb atIndex:1];
            [e setBuffer:has_pos_emb ? W : mb.dummy offset:has_pos_emb ? enc_pos_emb : 0 atIndex:2];
            [e setBuffer:use_ln ? W : mb.dummy offset:use_ln ? lw : 0 atIndex:3];
            [e setBuffer:(use_ln && !is_rms) ? W : mb.dummy offset:(use_ln && !is_rms) ? lb : 0 atIndex:4];
            [e setBuffer:b_res offset:0 atIndex:5]; [e setBuffer:b_xnorm offset:0 atIndex:6];
            [e setBytes:&ep length:sizeof(ep) atIndex:7];
            mb.disp_groups(p_embed, M, 1, 1, tpg);
            if (has_emb_ln && is_pre_ln) {
                NormParams np { M, D, is_rms, !is_rms, 0, 1, ln_eps };
                id<MTLComputeCommandEncoder> e2 = mb.cenc();
                [e2 setBuffer:b_res offset:0 atIndex:0]; [e2 setBuffer:W offset:enc_layers[0].ln1_w atIndex:1];
                [e2 setBuffer:!is_rms ? W : mb.dummy offset:!is_rms ? enc_layers[0].ln1_b : 0 atIndex:2];
                [e2 setBuffer:b_xnorm offset:0 atIndex:3]; [e2 setBytes:&np length:sizeof(np) atIndex:4];
                mb.disp_groups(p_norm, M, 1, 1, tpg);
            }
        }
        for (int l = 0; l < enc_layers_n; ++l) {
            const auto& lo = enc_layers[l];
            linear_nt(b_xnorm, lo.qkv_w, b_qkv, M, 3 * ID, D, false, 0.0f, has_bias != 0, lo.qkv_b);
            {
                id<MTLBuffer> rb = has_rel_pos ? b_enc_rel[per_layer_rel_bias ? l : 0] : mb.dummy;
                auto tp = tfp90::TiledAttnParams::packed(B, S, num_heads, head_dim, attn_scale, false);
                if (has_rel_pos) { tp.rel_row = 2 * S - 1; tp.rel_zero = S - 1; }
                tp.hide_row = has_enc_mask ? S : 0;
                if (!mb.tiled_attn(head_dim, tp, {b_qkv}, {b_qkv, (NSUInteger)ID * 2}, {b_qkv, (NSUInteger)ID * 4}, {b_attn}, {rb}, {}, {}, {has_enc_mask ? b_enc_mask : nil})) {
                    AttnParams ap { B, S, S, num_heads, head_dim, 0, 0, has_rel_pos, 3 * ID, S, S - 1, has_enc_mask ? 1 : 0, attn_scale };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0];
                    [e setBuffer:rb offset:0 atIndex:1];
                    [e setBuffer:(has_enc_mask ? b_enc_mask : mb.dummy) offset:0 atIndex:2];
                    [e setBuffer:b_attn offset:0 atIndex:3];
                    [e setBytes:&ap length:sizeof(ap) atIndex:4];
                    mb.disp_groups((head_dim == 64 && p_enc_attn_64) ? p_enc_attn_64 : p_enc_attn, S, num_heads, B, 32);
                }
            }
            bool out_b_done = linear_nt(b_attn, lo.out_w, b_res, M, D, ID, true, 1.0f, has_bias != 0, lo.out_b);
            dispatch_res_norm(b_res, lo.out_b, has_bias != 0 && !out_b_done,
                              is_pre_ln ? lo.ln2_w : lo.ln1_w, is_pre_ln ? lo.ln2_b : lo.ln1_b,
                              b_xnorm, M, D, true, is_pre_ln != 0, true);
            const bool fc2_b_done = dispatch_ffn(l, lo.fc1_w, lo.fc1_b, lo.fc2_w, lo.fc2_b, M);
            bool has_next = (l + 1 < enc_layers_n);
            if (is_pre_ln && !has_next) {
                if (has_enc_final_ln) {
                    dispatch_res_norm(b_res, lo.fc2_b, has_bias != 0 && !fc2_b_done,
                                      enc_final_ln_w, enc_final_ln_b, b_enc_out_f16, M, D, true, false, true);
                } else if (has_bias && !fc2_b_done) {
                    dispatch_res_norm(b_res, lo.fc2_b, true, 0, 0, b_enc_out_f16, M, D, false, true, false);
                }
            } else {
                id<MTLBuffer> dst_xn = (!is_pre_ln && !has_next) ? b_enc_out_f16 : b_xnorm;
                dispatch_res_norm(b_res, lo.fc2_b, has_bias != 0 && !fc2_b_done,
                                  is_pre_ln ? enc_layers[l + 1].ln1_w : lo.ln2_w,
                                  is_pre_ln ? enc_layers[l + 1].ln1_b : lo.ln2_b,
                                  dst_xn, M, D, true, is_pre_ln != 0, true);
            }
        }
    }

    void precompute_cross_kv(int B, int S_enc) {
        int D = d_model, ID = inner_dim, M_enc = B * S_enc;
        NSUInteger layer_bytes = (NSUInteger)B * num_heads * cap_S_enc * head_dim * 2;
        for (int l = 0; l < dec_layers_n; ++l) {
            const auto& lo = dec_layers[l];
            linear_nt(b_enc_out_f16, lo.cross_kv_w, b_qkv, M_enc, 2 * ID, D, false, 0.0f, has_bias != 0, lo.cross_kv_b);
            KVScatterParams sp { B, S_enc, num_heads, head_dim, cap_S_enc, 0, 2 * ID, 0, ID };
            dispatch_kv_scatter(b_qkv, b_cross_k, (NSUInteger)l * layer_bytes, b_cross_v, (NSUInteger)l * layer_bytes, sp);
        }
    }

    // Queries in b_qkv, answers in b_attn. skip_done: texts that have ended need no answer.
    void cached_attn(const tfp90::StepAttnParams& sp, id<MTLBuffer> k, id<MTLBuffer> v, NSUInteger kv_off, id<MTLBuffer> rel, id<MTLBuffer> mask, bool skip_done) {
        if (mb.step_attn(head_dim, sp, {b_qkv}, {k, kv_off}, {v, kv_off}, {b_attn}, {rel}, {mask}, {skip_done ? b_finished : nil})) return;
        AttnParams ap { sp.B, sp.S_q, sp.S_k, sp.H, head_dim, sp.is_causal, sp.q_pos, sp.rel_row > 0 ? 1 : 0, sp.q_row, sp.kv_max, sp.rel_zero, mask ? 1 : 0, sp.scale };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:b_qkv offset:0 atIndex:0];
        [e setBuffer:k offset:kv_off atIndex:1];
        [e setBuffer:v offset:kv_off atIndex:2];
        [e setBuffer:(rel ? rel : mb.dummy) offset:0 atIndex:3];
        [e setBuffer:(mask ? mask : mb.dummy) offset:0 atIndex:4];
        [e setBuffer:b_attn offset:0 atIndex:5];
        [e setBytes:&ap length:sizeof(ap) atIndex:6];
        mb.disp_groups(p_kv_attn, sp.S_q, sp.H, sp.B, 32);
    }

    void run_decoder_steps_gpu(int B, int S_enc, int S_q, int step_offset, bool has_enc_mask, bool has_dec_mask, bool logits_f16 = false, bool next_token = false, bool skip_done = false) {
        int D = d_model, ID = inner_dim, M = B * S_q;
        int tpg = (D >= 768) ? 256 : 128;
        id<MTLBuffer> W = mb.weights.buf;
        {
            NSUInteger lw = has_emb_ln ? dec_emb_ln_w : (is_pre_ln ? dec_layers[0].ln1_w : 0);
            NSUInteger lb = has_emb_ln ? dec_emb_ln_b : (is_pre_ln && !is_rms ? dec_layers[0].ln1_b : 0);
            bool use_ln = (has_emb_ln || is_pre_ln);
            EmbedParams ep { B, S_q, D, vocab_size, max_pos, pos_offset, step_offset,
                             has_pos_emb, has_emb_ln, is_rms, (is_pre_ln && !has_emb_ln) ? 1 : 0, emb_scale, ln_eps };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:b_dec_ids offset:0 atIndex:0]; [e setBuffer:W offset:dec_tok_emb atIndex:1];
            [e setBuffer:has_pos_emb ? W : mb.dummy offset:has_pos_emb ? dec_pos_emb : 0 atIndex:2];
            [e setBuffer:use_ln ? W : mb.dummy offset:use_ln ? lw : 0 atIndex:3];
            [e setBuffer:(use_ln && !is_rms) ? W : mb.dummy offset:(use_ln && !is_rms) ? lb : 0 atIndex:4];
            [e setBuffer:b_res offset:0 atIndex:5]; [e setBuffer:b_xnorm offset:0 atIndex:6];
            [e setBytes:&ep length:sizeof(ep) atIndex:7];
            mb.disp_groups(p_embed, M, 1, 1, tpg);
            if (has_emb_ln && is_pre_ln) {
                NormParams np { M, D, is_rms, !is_rms, 0, 1, ln_eps };
                id<MTLComputeCommandEncoder> e2 = mb.cenc();
                [e2 setBuffer:b_res offset:0 atIndex:0]; [e2 setBuffer:W offset:dec_layers[0].ln1_w atIndex:1];
                [e2 setBuffer:!is_rms ? W : mb.dummy offset:!is_rms ? dec_layers[0].ln1_b : 0 atIndex:2];
                [e2 setBuffer:b_xnorm offset:0 atIndex:3]; [e2 setBytes:&np length:sizeof(np) atIndex:4];
                mb.disp_groups(p_norm, M, 1, 1, tpg);
            }
        }
        NSUInteger self_bytes  = (NSUInteger)B * num_heads * cap_S_dec * head_dim * 2;
        NSUInteger cross_bytes = (NSUInteger)B * num_heads * cap_S_enc * head_dim * 2;
        int total_k = step_offset + S_q;
        const bool pick = next_token && picker.ready(M, lm_head_scale);

        for (int l = 0; l < dec_layers_n; ++l) {
            const auto& lo = dec_layers[l];
            if (M == 1 && (D & 3) == 0) {
                QkvScatterM1Params qp { D, num_heads, head_dim, cap_S_dec, step_offset, has_bias };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setComputePipelineState:p_gemv_qkv_m1];
                [e setBuffer:b_xnorm offset:0 atIndex:0];
                [e setBuffer:W offset:lo.self_qkv_w atIndex:1];
                [e setBuffer:(has_bias ? W : mb.dummy) offset:(has_bias ? lo.self_qkv_b : 0) atIndex:2];
                [e setBuffer:b_qkv offset:0 atIndex:3];
                [e setBuffer:b_self_k offset:(NSUInteger)l * self_bytes atIndex:4];
                [e setBuffer:b_self_v offset:(NSUInteger)l * self_bytes atIndex:5];
                [e setBytes:&qp length:sizeof(qp) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((3 * ID + 3) / 4), 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                linear_nt(b_xnorm, lo.self_qkv_w, b_qkv, M, 3 * ID, D, false, 0.0f, has_bias != 0, lo.self_qkv_b);
                KVScatterParams sp { B, S_q, num_heads, head_dim, cap_S_dec, step_offset, 3 * ID, ID, 2 * ID };
                dispatch_kv_scatter(b_qkv, b_self_k, (NSUInteger)l * self_bytes, b_self_v, (NSUInteger)l * self_bytes, sp);
            }
            {
                id<MTLBuffer> rb = has_rel_pos ? b_dec_rel[per_layer_rel_bias ? l : 0] : mb.dummy;
                const int zero = cached_dec_rel_S - 1;
                cached_attn({ B, S_q, total_k, num_heads, 1, cap_S_dec, 3 * ID, 0, step_offset, 1, has_rel_pos ? 2 * zero + 1 : 0, zero, 0, 0, attn_scale },
                            b_self_k, b_self_v, (NSUInteger)l * self_bytes, rb, has_dec_mask ? b_dec_mask : nil, skip_done);
            }
            bool so_b_done = linear_nt(b_attn, lo.self_out_w, b_res, M, D, ID, true, 1.0f, has_bias != 0, lo.self_out_b);
            dispatch_res_norm(b_res, lo.self_out_b, has_bias != 0 && !so_b_done,
                              is_pre_ln ? lo.ln2_w : lo.ln1_w, is_pre_ln ? lo.ln2_b : lo.ln1_b,
                              b_xnorm, M, D, true, is_pre_ln != 0, true);
            // Cross-Attention
            linear_nt(b_xnorm, lo.cross_q_w, b_qkv, M, ID, D, false, 0.0f, has_bias != 0, lo.cross_q_b);
            cached_attn({ B, S_q, S_enc, num_heads, 1, cap_S_enc, ID, 0, 0, 0, 0, 0, 0, 0, attn_scale },
                        b_cross_k, b_cross_v, (NSUInteger)l * cross_bytes, nil, has_enc_mask ? b_enc_mask : nil, skip_done);
            bool co_b_done = linear_nt(b_attn, lo.cross_out_w, b_res, M, D, ID, true, 1.0f, has_bias != 0, lo.cross_out_b);
            dispatch_res_norm(b_res, lo.cross_out_b, has_bias != 0 && !co_b_done,
                              is_pre_ln ? lo.ln3_w : lo.ln2_w, is_pre_ln ? lo.ln3_b : lo.ln2_b,
                              b_xnorm, M, D, true, is_pre_ln != 0, true);
            const bool fc2_b_done = dispatch_ffn(enc_layers_n + l, lo.fc1_w, lo.fc1_b, lo.fc2_w, lo.fc2_b, M);
            bool has_next = (l + 1 < dec_layers_n);
            bool use_m4_lm = has_lm_head && m4.ready && (M >= 5) && !pick;
            float lm_in_scale = (!has_next && use_m4_lm) ? lm_head_scale : 1.0f;
            if (is_pre_ln && !has_next) {
                dispatch_res_norm(b_res, lo.fc2_b, has_bias != 0 && !fc2_b_done,
                                  dec_final_ln_w, dec_final_ln_b, b_xnorm, M, D,
                                  has_dec_final_ln != 0, false, true, lm_in_scale);
            } else {
                dispatch_res_norm(b_res, lo.fc2_b, has_bias != 0 && !fc2_b_done,
                                  is_pre_ln ? dec_layers[l + 1].ln1_w : lo.ln3_w,
                                  is_pre_ln ? dec_layers[l + 1].ln1_b : lo.ln3_b,
                                  b_xnorm, M, D, true, is_pre_ln != 0, true, lm_in_scale);
            }
        }
        if (!has_lm_head) return;
        if (pick && picker.encode(mb.cenc(), M, b_xnorm, lm_head_scale, has_lm_bias ? W : nil, lm_head_b, nil, nil, b_argmax)) return;
        id<MTLBuffer> logits = logits_f16 ? b_logits_f16 : b_logits;
        int stride = vocab_size;
        if (m4.ready && M >= 5) {
            // b_xnorm was already scaled by lm_head_scale in the final decoder norm!
            linear_nt(b_xnorm, lm_head_w, logits, M, vocab_size, D, !logits_f16, 0.0f, has_lm_bias != 0, lm_head_b, 1.0f);
        } else if (M <= 4 && (D & 3) == 0) {
            // Directly write [M, vocab_size] FP32 or FP16 with fused lm_head_scale + lm_head_b!
            linear_nt(b_xnorm, lm_head_w, logits, M, vocab_size, D, !logits_f16, 0.0f, has_lm_bias != 0, lm_head_b, lm_head_scale);
        } else {
            mb.gemm_nt(b_xnorm, 0, W, lm_head_w, b_logits_pad, 0, M, vocab_size_pad, D, true);
            if (next_token && !has_lm_bias && lm_head_scale > 0.0f) {
                logits = b_logits_pad; // a positive scale leaves the argmax as it is
                stride = vocab_size_pad;
            } else {
                SliceScaleParams sp { M, vocab_size, vocab_size_pad, has_lm_bias, lm_head_scale };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_logits_pad offset:0 atIndex:0];
                [e setBuffer:has_lm_bias ? W : mb.dummy offset:has_lm_bias ? lm_head_b : 0 atIndex:1];
                [e setBuffer:b_logits offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_threads_2d(p_scale_slice, vocab_size, M);
                if (logits_f16) {
                    int n_el = M * vocab_size;
                    id<MTLComputeCommandEncoder> e2 = mb.cenc();
                    [e2 setBuffer:b_logits offset:0 atIndex:0];
                    [e2 setBuffer:b_logits_f16 offset:0 atIndex:1];
                    [e2 setBytes:&n_el length:sizeof(n_el) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n_el, 256);
                }
            }
        }
        if (next_token) dispatch_argmax_parallel(M, logits, stride);
    }
};

static int pick_constrained_token(
    const float* row, int V, int step, int max_new_tokens,
    int min_new_tokens, int forced_bos_id, int forced_eos_id,
    int no_repeat_ngram, int eos_id,
    const int* history, int hist_len)
{
    // As in Transformers, the last token is the end, also where it is the first one.
    if (forced_eos_id >= 0 && step == max_new_tokens - 1) return forced_eos_id;
    if (forced_bos_id >= 0 && step == 0) return forced_bos_id;

    std::unordered_set<int> banned;
    if (min_new_tokens > 0 && step < min_new_tokens) banned.insert(eos_id);
    if (no_repeat_ngram > 0 && hist_len >= no_repeat_ngram - 1) {
        int pref = no_repeat_ngram - 1;
        if (pref == 0) {
            for (int i = 0; i < hist_len; ++i) banned.insert(history[i]);
        } else {
            for (int i = 0; i + pref < hist_len; ++i) {
                bool match = true;
                for (int j = 0; j < pref; ++j) {
                    if (history[i + j] != history[hist_len - pref + j]) { match = false; break; }
                }
                if (match) banned.insert(history[i + pref]);
            }
        }
    }

    float best_v = -std::numeric_limits<float>::infinity();
    int best_i = 0;
    for (int i = 0; i < V; ++i) {
        if (!banned.empty() && banned.count(i)) continue;
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    return best_i;
}

} // namespace

extern "C" {
const char* tf_t5bart_last_error() { return g_last_error.c_str(); }
void tf_t5bart_destroy(void* h) { if (h) delete static_cast<T5BartMetalEngine*>(h); }

void* tf_t5bart_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new T5BartMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_t5bart.metal", "t5bart", "tf_t5bart_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_blocks.metal", "tf_metal_step.metal", "tf_metal_relu.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->d_model            = tfp90::j_int(c, "d_model", 768);
        eng->enc_layers_n       = tfp90::j_int(c, "enc_layers", 12);
        eng->dec_layers_n       = tfp90::j_int(c, "dec_layers", 0);
        eng->num_heads          = tfp90::j_int(c, "num_heads", 12);
        eng->head_dim           = tfp90::j_int(c, "head_dim", 64);
        eng->inner_dim          = eng->num_heads * eng->head_dim;
        eng->mlp_dim            = tfp90::j_int(c, "mlp_dim", eng->d_model * 4);
        eng->vocab_size         = tfp90::j_int(c, "vocab_size", 32128);
        eng->vocab_size_pad     = tfp90::j_int(c, "vocab_size_pad", eng->vocab_size);
        eng->is_rms             = tfp90::j_int(c, "is_rms", 1);
        eng->is_pre_ln          = tfp90::j_int(c, "is_pre_ln", 1);
        eng->has_bias           = tfp90::j_int(c, "has_bias", 0);
        eng->has_pos_emb        = tfp90::j_int(c, "has_pos_emb", 0);
        eng->max_pos            = tfp90::j_int(c, "max_pos", 1024);
        eng->pos_offset         = tfp90::j_int(c, "pos_offset", 0);
        eng->has_emb_ln         = tfp90::j_int(c, "has_emb_ln", 0);
        eng->emb_scale          = tfp90::j_float(c, "emb_scale", 1.0f);
        eng->ln_eps             = tfp90::j_float(c, "ln_eps", 1e-6f);
        eng->has_rel_pos        = tfp90::j_int(c, "has_rel_pos", 1);
        eng->per_layer_rel_bias = tfp90::j_int(c, "per_layer_rel_bias", 0);
        eng->num_buckets        = tfp90::j_int(c, "num_buckets", 32);
        eng->max_distance       = tfp90::j_int(c, "max_distance", 128);
        eng->attn_scale         = tfp90::j_float(c, "attn_scale", 1.0f);
        eng->act_type           = tfp90::j_int(c, "act_type", 0);
        eng->has_enc_final_ln   = tfp90::j_int(c, "has_enc_final_ln", 1);
        eng->has_dec_final_ln   = tfp90::j_int(c, "has_dec_final_ln", 1);
        eng->has_lm_head        = tfp90::j_int(c, "has_lm_head", 0);
        eng->has_lm_bias        = tfp90::j_int(c, "has_lm_bias", 0);
        eng->lm_head_scale      = tfp90::j_float(c, "lm_head_scale", 1.0f);
        eng->pad_token_id       = tfp90::j_int(c, "pad_token_id", 0);
        eng->decoder_start_token_id = tfp90::j_int(c, "decoder_start_token_id", 0);
        eng->eos_token_id       = tfp90::j_int(c, "eos_token_id", 1);

        auto& m = eng->mb;
        auto off_if = [&](int on, const std::string& k) { return on ? m.off(k) : m.off_opt(k); };
        eng->enc_tok_emb    = m.off("enc.tok_emb");
        eng->enc_pos_emb    = off_if(eng->has_pos_emb, "enc.pos_emb");
        eng->enc_emb_ln_w   = off_if(eng->has_emb_ln, "enc.emb_ln.w");
        eng->enc_emb_ln_b   = off_if(eng->has_emb_ln && !eng->is_rms, "enc.emb_ln.b");
        eng->enc_final_ln_w = off_if(eng->has_enc_final_ln, "enc.final_ln.w");
        eng->enc_final_ln_b = off_if(eng->has_enc_final_ln && !eng->is_rms, "enc.final_ln.b");
        eng->enc_layers.resize((size_t)eng->enc_layers_n);
        for (int i = 0; i < eng->enc_layers_n; ++i) {
            std::string p = "enc.L" + std::to_string(i) + ".";
            auto& lo = eng->enc_layers[i];
            lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = off_if(!eng->is_rms, p + "ln1.b");
            lo.qkv_w = m.off(p + "qkv.w"); lo.qkv_b = off_if(eng->has_bias, p + "qkv.b");
            lo.out_w = m.off(p + "out.w"); lo.out_b = off_if(eng->has_bias, p + "out.b");
            lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = off_if(!eng->is_rms, p + "ln2.b");
            lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = off_if(eng->has_bias, p + "fc1.b");
            lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = off_if(eng->has_bias, p + "fc2.b");
            if (eng->has_rel_pos && (i == 0 || eng->per_layer_rel_bias)) lo.rel_bias = m.off(p + "rel_bias");
        }
        if (eng->dec_layers_n > 0) {
            eng->dec_tok_emb    = m.off("dec.tok_emb");
            eng->dec_pos_emb    = off_if(eng->has_pos_emb, "dec.pos_emb");
            eng->dec_emb_ln_w   = off_if(eng->has_emb_ln, "dec.emb_ln.w");
            eng->dec_emb_ln_b   = off_if(eng->has_emb_ln && !eng->is_rms, "dec.emb_ln.b");
            eng->dec_final_ln_w = off_if(eng->has_dec_final_ln, "dec.final_ln.w");
            eng->dec_final_ln_b = off_if(eng->has_dec_final_ln && !eng->is_rms, "dec.final_ln.b");
            eng->dec_layers.resize((size_t)eng->dec_layers_n);
            for (int i = 0; i < eng->dec_layers_n; ++i) {
                std::string p = "dec.L" + std::to_string(i) + ".";
                auto& lo = eng->dec_layers[i];
                lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = off_if(!eng->is_rms, p + "ln1.b");
                lo.self_qkv_w = m.off(p + "self_qkv.w"); lo.self_qkv_b = off_if(eng->has_bias, p + "self_qkv.b");
                lo.self_out_w = m.off(p + "self_out.w"); lo.self_out_b = off_if(eng->has_bias, p + "self_out.b");
                lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = off_if(!eng->is_rms, p + "ln2.b");
                lo.cross_q_w = m.off(p + "cross_q.w"); lo.cross_q_b = off_if(eng->has_bias, p + "cross_q.b");
                lo.cross_kv_w = m.off(p + "cross_kv.w"); lo.cross_kv_b = off_if(eng->has_bias, p + "cross_kv.b");
                lo.cross_out_w = m.off(p + "cross_out.w"); lo.cross_out_b = off_if(eng->has_bias, p + "cross_out.b");
                lo.ln3_w = m.off(p + "ln3.w"); lo.ln3_b = off_if(!eng->is_rms, p + "ln3.b");
                lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = off_if(eng->has_bias, p + "fc1.b");
                lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = off_if(eng->has_bias, p + "fc2.b");
                if (eng->has_rel_pos && (i == 0 || eng->per_layer_rel_bias)) lo.rel_bias = m.off(p + "rel_bias");
            }
        }
        if (eng->has_lm_head) {
            eng->lm_head_w = m.off("lm_head.w"); eng->lm_head_b = off_if(eng->has_lm_bias, "lm_head.b");
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        eng->m4.init(m.ctx);
        if (eng->act_type == 0 && !eng->has_bias) {
            std::vector<tfmetal::ReluLayers::Layer> ffn; // few rows at a time in a decoder
            for (const auto& lo : eng->enc_layers) ffn.push_back({ lo.fc1_w, lo.fc2_w, false });
            for (const auto& lo : eng->dec_layers) ffn.push_back({ lo.fc1_w, lo.fc2_w, true });
            eng->relu.init(m.ctx, m.weights.buf, ffn, eng->mlp_dim, eng->d_model);
        }
        if (eng->has_lm_head && eng->dec_layers_n > 0) eng->picker.init(m.ctx, m.weights.buf, eng->lm_head_w, eng->vocab_size, eng->d_model);
        eng->p_embed        = m.pso("t5b_embed_f32");
        eng->p_norm         = m.pso("t5b_norm_f32_to_f16");
        eng->p_rel_bias     = m.pso("t5b_rel_bias_1d");
        eng->p_enc_attn     = m.pso("t5b_enc_attn_f16");
        eng->p_enc_attn_64  = m.pso("t5b_enc_attn_dh64_f16");
        eng->p_kv_scatter   = m.pso("t5b_kv_scatter");
        eng->p_kv_scatter_v4= m.pso("t5b_kv_scatter_v4");
        eng->p_kv_attn      = m.pso("t5b_kv_attn_f16");
        m.init_step_attn();
        eng->p_res_norm     = m.pso("t5b_res_norm");
        eng->p_bias_act     = m.pso("t5b_bias_act_f16");
        eng->p_add_bias_f16 = m.pso("t5b_add_bias_f16");
        eng->p_scale_slice  = m.pso("t5b_scale_bias_slice_f32");
        eng->p_argmax       = m.pso("t5b_argmax_f32");
        eng->p_argmax_part  = m.pso("t5b_argmax_part_f32");
        eng->p_argmax_final = m.pso("t5b_argmax_final_f32");
        eng->p_f32_to_f16   = m.pso("t5b_f32_to_f16");
        eng->p_gemv_m1      = m.pso("t5b_gemv_m1_nt_f16");
        eng->p_gemv_qkv_m1  = m.pso("t5b_gemv_qkv_scatter_m1");
        eng->p_gemm_8x32    = m.pso("t5b_gemm_8x32_nt_f16");
        eng->p_step_update  = m.pso("t5b_step_update");
        if (!eng->p_embed || !eng->p_norm || !eng->p_rel_bias || !eng->p_enc_attn ||
            !eng->p_enc_attn_64 || !eng->p_kv_scatter || !eng->p_kv_scatter_v4 ||
            !eng->p_kv_attn || !eng->p_res_norm ||
            !eng->p_bias_act || !eng->p_add_bias_f16 || !eng->p_scale_slice || !eng->p_argmax ||
            !eng->p_argmax_part || !eng->p_argmax_final || !eng->p_f32_to_f16 ||
            !eng->p_gemv_m1 || !eng->p_gemv_qkv_m1 || !eng->p_gemm_8x32 || !eng->p_step_update) {
            g_last_error = "Failed to compile one or more t5bart Metal pipelines";
            delete eng;
            return nullptr;
        }
        return (void*)eng;
    }
}

static inline bool mask_has_zeros(const int* mask, int count) {
    if (!mask) return false;
    for (int i = 0; i < count; ++i) {
        if (mask[i] == 0) return true;
    }
    return false;
}

int tf_t5bart_encode_masked(
    void* h, const int* enc_ids, const int* enc_mask,
    int B, int S_enc, float* out_hidden, double* out_ms)
{
    if (!h || !enc_ids || !out_hidden || B <= 0 || S_enc <= 0) return -1;
    @autoreleasepool {
        auto* eng = static_cast<T5BartMetalEngine*>(h);
        auto t0 = std::chrono::steady_clock::now();
        if (!eng->ensure_bufs(B, S_enc, 1, 1)) return eng->failed();
        std::memcpy([eng->b_enc_ids contents], enc_ids, (size_t)B * S_enc * 4);
        bool has_m = mask_has_zeros(enc_mask, B * S_enc);
        if (has_m) std::memcpy([eng->b_enc_mask contents], enc_mask, (size_t)B * S_enc * 4);
        eng->mb.begin_pass();
        eng->ensure_rel_tables(S_enc, 0);
        eng->run_encoder_gpu(B, S_enc, has_m);
        if (!eng->mb.finish_pass(g_last_error)) return eng->failed();
        std::memcpy(out_hidden, [eng->b_res contents], (size_t)B * S_enc * eng->d_model * 4);
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }
}

int tf_t5bart_encode(void* h, const int* enc_ids, int B, int S_enc, float* out_hidden, double* out_ms) {
    return tf_t5bart_encode_masked(h, enc_ids, nullptr, B, S_enc, out_hidden, out_ms);
}

int tf_t5bart_decode_logits_masked(
    void* h, const int* enc_ids, const int* enc_mask, int B, int S_enc,
    const int* dec_ids, const int* dec_mask, int S_dec,
    float* out_logits, float* out_enc_hidden, double* out_ms)
{
    if (!h || !enc_ids || !dec_ids || !out_logits || B <= 0 || S_enc <= 0 || S_dec <= 0) return -1;
    @autoreleasepool {
        auto* eng = static_cast<T5BartMetalEngine*>(h);
        auto t0 = std::chrono::steady_clock::now();
        if (!eng->ensure_bufs(B, S_enc, S_dec, B * S_dec)) return eng->failed();
        std::memcpy([eng->b_enc_ids contents], enc_ids, (size_t)B * S_enc * 4);
        std::memcpy([eng->b_dec_ids contents], dec_ids, (size_t)B * S_dec * 4);
        bool has_em = mask_has_zeros(enc_mask, B * S_enc);
        bool has_dm = mask_has_zeros(dec_mask, B * S_dec);
        if (has_em) std::memcpy([eng->b_enc_mask contents], enc_mask, (size_t)B * S_enc * 4);
        if (has_dm) std::memcpy([eng->b_dec_mask contents], dec_mask, (size_t)B * S_dec * 4);
        eng->mb.begin_pass();
        eng->ensure_rel_tables(S_enc, S_dec);
        eng->run_encoder_gpu(B, S_enc, has_em);
        if (out_enc_hidden) {
            // Preserve encoder output before decoder overwrites b_res!
            eng->mb.end_cenc();
            id<MTLBlitCommandEncoder> blit = [eng->mb.cb blitCommandEncoder];
            [blit copyFromBuffer:eng->b_res sourceOffset:0
                        toBuffer:eng->b_enc_out_f32 destinationOffset:0
                            size:(NSUInteger)((size_t)B * S_enc * eng->d_model * 4)];
            [blit endEncoding];
        }
        eng->precompute_cross_kv(B, S_enc);
        eng->run_decoder_steps_gpu(B, S_enc, S_dec, 0, has_em, has_dm);
        if (!eng->mb.finish_pass(g_last_error)) return eng->failed();
        std::memcpy(out_logits, [eng->b_logits contents], (size_t)B * S_dec * eng->vocab_size * 4);
        if (out_enc_hidden) {
            std::memcpy(out_enc_hidden, [eng->b_enc_out_f32 contents], (size_t)B * S_enc * eng->d_model * 4);
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }
}

int tf_t5bart_decode_logits_masked_f16(
    void* h, const int* enc_ids, const int* enc_mask, int B, int S_enc,
    const int* dec_ids, const int* dec_mask, int S_dec,
    uint16_t* out_logits_f16, uint16_t* out_enc_hidden_f16, double* out_ms)
{
    if (!h || !enc_ids || !dec_ids || !out_logits_f16 || B <= 0 || S_enc <= 0 || S_dec <= 0) return -1;
    @autoreleasepool {
        auto* eng = static_cast<T5BartMetalEngine*>(h);
        auto t0 = std::chrono::steady_clock::now();
        if (!eng->ensure_bufs(B, S_enc, S_dec, B * S_dec)) return eng->failed();
        std::memcpy([eng->b_enc_ids contents], enc_ids, (size_t)B * S_enc * 4);
        std::memcpy([eng->b_dec_ids contents], dec_ids, (size_t)B * S_dec * 4);
        bool has_em = mask_has_zeros(enc_mask, B * S_enc);
        bool has_dm = mask_has_zeros(dec_mask, B * S_dec);
        if (has_em) std::memcpy([eng->b_enc_mask contents], enc_mask, (size_t)B * S_enc * 4);
        if (has_dm) std::memcpy([eng->b_dec_mask contents], dec_mask, (size_t)B * S_dec * 4);
        eng->mb.begin_pass();
        eng->ensure_rel_tables(S_enc, S_dec);
        eng->run_encoder_gpu(B, S_enc, has_em);
        if (out_enc_hidden_f16) {
            int n_enc = B * S_enc * eng->d_model;
            id<MTLComputeCommandEncoder> e = eng->mb.cenc();
            [e setBuffer:eng->b_res offset:0 atIndex:0];
            [e setBuffer:eng->b_enc_f16_copy offset:0 atIndex:1];
            [e setBytes:&n_enc length:sizeof(n_enc) atIndex:2];
            eng->mb.disp_threads_1d(eng->p_f32_to_f16, n_enc, 256);
        }
        eng->precompute_cross_kv(B, S_enc);
        eng->run_decoder_steps_gpu(B, S_enc, S_dec, 0, has_em, has_dm, true);
        if (!eng->mb.finish_pass(g_last_error)) return eng->failed();
        std::memcpy(out_logits_f16, [eng->b_logits_f16 contents], (size_t)B * S_dec * eng->vocab_size * 2);
        if (out_enc_hidden_f16) {
            std::memcpy(out_enc_hidden_f16, [eng->b_enc_f16_copy contents], (size_t)B * S_enc * eng->d_model * 2);
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }
}

int tf_t5bart_decode_logits(void* h, const int* enc_ids, int B, int S_enc, const int* dec_ids, int S_dec, float* out_logits, double* out_ms) {
    return tf_t5bart_decode_logits_masked(h, enc_ids, nullptr, B, S_enc, dec_ids, nullptr, S_dec, out_logits, nullptr, out_ms);
}

int tf_t5bart_generate_greedy_opts(
    void* h, const int* enc_ids, const int* enc_mask, int B, int S_enc,
    int max_new_tokens, int min_new_tokens,
    int forced_bos_id, int forced_eos_id, int no_repeat_ngram,
    int* out_ids, int* out_len, double* out_ms)
{
    if (!h || !enc_ids || !out_ids || B <= 0 || S_enc <= 0 || max_new_tokens <= 0) return -1;
    @autoreleasepool {
        auto* eng = static_cast<T5BartMetalEngine*>(h);
        auto t0 = std::chrono::steady_clock::now();
        int total_steps = max_new_tokens + 1;
        if (!eng->ensure_bufs(B, S_enc, total_steps, B)) return eng->failed();
        std::memcpy([eng->b_enc_ids contents], enc_ids, (size_t)B * S_enc * 4);
        bool has_em = mask_has_zeros(enc_mask, B * S_enc);
        if (has_em) std::memcpy([eng->b_enc_mask contents], enc_mask, (size_t)B * S_enc * 4);

        const bool use_host_proc = (min_new_tokens > 0 || forced_bos_id >= 0 ||
                                    forced_eos_id >= 0 || no_repeat_ngram > 0);
        std::vector<int> cur((size_t)B, eng->decoder_start_token_id), finished((size_t)B, 0);
        for (int b = 0; b < B; ++b) out_ids[b * total_steps] = cur[b];

        // GPU-resident batched decode path (zero CPU roundtrips between steps!)
        if (!use_host_proc) {
            int* p_dec = static_cast<int*>([eng->b_dec_ids contents]);
            int* p_fin = static_cast<int*>([eng->b_finished contents]);
            int* p_gen = static_cast<int*>([eng->b_gen_out contents]);
            for (int b = 0; b < B; ++b) {
                p_dec[b] = eng->decoder_start_token_id;
                p_fin[b] = 0;
                p_gen[b * total_steps] = eng->decoder_start_token_id;
            }
            const int done_steps = eng->mb.run_steps(max_new_tokens, [&](int step) {
                if (step == 0) {
                    eng->ensure_rel_tables(S_enc, total_steps);
                    eng->run_encoder_gpu(B, S_enc, has_em);
                    eng->precompute_cross_kv(B, S_enc);
                }
                eng->run_decoder_steps_gpu(B, S_enc, 1, step, has_em, false, false, true, B > 1);
                StepUpdateParams sup { B, step, total_steps, eng->pad_token_id, eng->eos_token_id };
                id<MTLComputeCommandEncoder> e = eng->mb.cenc();
                [e setBuffer:eng->b_argmax offset:0 atIndex:0];
                [e setBuffer:eng->b_dec_ids offset:0 atIndex:1];
                [e setBuffer:eng->b_finished offset:0 atIndex:2];
                [e setBuffer:eng->b_gen_out offset:0 atIndex:3];
                [e setBytes:&sup length:sizeof(sup) atIndex:4];
                eng->mb.disp_threads_1d(eng->p_step_update, B, 32);
            }, [&] { return std::all_of(p_fin, p_fin + B, [](int f) { return f != 0; }); }, g_last_error);
            if (done_steps < 0) return eng->failed();
            // Trim generated length to exact first step where every row reached EOS
            int generated = done_steps + 1;
            std::vector<int> row_fin((size_t)B, 0);
            for (int step = 0; step < done_steps; ++step) {
                bool all_done = true;
                for (int b = 0; b < B; ++b) {
                    int tok = p_gen[b * total_steps + step + 1];
                    out_ids[b * total_steps + step + 1] = tok;
                    if (tok == eng->eos_token_id) row_fin[b] = 1;
                    if (!row_fin[b]) all_done = false;
                }
                if (all_done) { generated = step + 2; break; }
            }
            if (out_len) *out_len = generated;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }

        // Constrained host logits-processor path (min_new_tokens / forced_bos / forced_eos / no_repeat_ngram)
        std::memcpy([eng->b_dec_ids contents], cur.data(), (size_t)B * 4);
        eng->mb.begin_pass();
        eng->ensure_rel_tables(S_enc, total_steps);
        eng->run_encoder_gpu(B, S_enc, has_em);
        eng->precompute_cross_kv(B, S_enc);
        eng->run_decoder_steps_gpu(B, S_enc, 1, 0, has_em, false);
        if (!eng->mb.finish_pass(g_last_error)) return eng->failed();

        int generated = 1;
        for (int step = 0; step < max_new_tokens; ++step) {
            if (step > 0) {
                std::memcpy([eng->b_dec_ids contents], cur.data(), (size_t)B * 4);
                eng->mb.begin_pass();
                eng->run_decoder_steps_gpu(B, S_enc, 1, step, has_em, false);
                if (!eng->mb.finish_pass(g_last_error)) return eng->failed();
            }

            const float* logits = static_cast<const float*>([eng->b_logits contents]);
            for (int b = 0; b < B; ++b) {
                if (finished[b]) {
                    cur[b] = eng->pad_token_id;
                } else {
                    cur[b] = pick_constrained_token(
                        logits + (size_t)b * eng->vocab_size, eng->vocab_size,
                        step, max_new_tokens, min_new_tokens,
                        forced_bos_id, forced_eos_id, no_repeat_ngram,
                        eng->eos_token_id, out_ids + b * total_steps, step + 1);
                }
            }

            bool all_done = true;
            for (int b = 0; b < B; ++b) {
                if (finished[b]) cur[b] = eng->pad_token_id;
                out_ids[b * total_steps + step + 1] = cur[b];
                if (cur[b] == eng->eos_token_id) finished[b] = 1;
                if (!finished[b]) all_done = false;
            }
            generated = step + 2;
            if (all_done) break;
        }
        if (out_len) *out_len = generated;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }
}

int tf_t5bart_generate_greedy(void* h, const int* enc_ids, int B, int S_enc, int max_new_tokens, int* out_ids, int* out_len, double* out_ms) {
    return tf_t5bart_generate_greedy_opts(h, enc_ids, nullptr, B, S_enc, max_new_tokens, 0, -1, -1, 0, out_ids, out_len, out_ms);
}
}
