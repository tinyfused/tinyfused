// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Extended ASR Engine (tf_asr_ext_engine.mm)
// Covers Package 5: Parakeet CTC/Unified FastConformer, Cohere 2.0 dynamic, and Voxtral Audio-LLM!

#import "tf_metal_p90_rt.h"
#import "tf_metal_pick.h"

namespace {

struct ClmNormParams { int M, D, is_rms, has_bias; float eps; };
struct ClmQkvRopeParams { int B, S, H, H_kv, Dh, max_steps, step_offset, has_bias, has_qk_norm, has_rope, rotary_dim; float rope_theta, eps; };
struct ClmAttnParams { int B, S_q, S_k, H, H_kv, Dh, kv_max_steps, step_offset, is_causal, window; float scale, softcap; };
struct ClmResNormParams { int M, D, is_rms, has_bias, do_ln; float eps; };
struct ClmActParams { int M, N, act_type, is_gated, has_bias; };
struct AsrConv1dParams { int B, T_in, T_out, C_in, C_out, K, stride, pad, groups, has_bias, act_type; };
struct AsrGluParams { int M, D, has_bias; };
struct AsrStackParams { int B, T_in, T_out, D_in, k; };
struct AsrResAddParams { int M, D; float scale; int has_bias; };
struct AsrPosParams { int B, T, D, max_pos; };
struct AsrCtcParams { int B, T, V; };
struct AsrSliceParams { int M, N, N_pad, has_bias; };
struct AsrMelInParams { int B, C, T, in_is_f16; };
struct AsrDecEmbParams { int B, S, D, V, max_pos, step_offset; float emb_scale; };
struct AsrCrossKvParams { int B, S, H, Dh, max_S, has_bias; };
struct AsrBiasF16Params { int M, D; };
struct AsrAttnParams { int B, S_q, S_k, H, Dh, kv_max, step_offset, is_causal, q_stride, has_mask; float scale; };
struct AsrGemvParams { int N, K, out_f32, accum, has_bias, act_type; };
struct AsrArgmaxPartParams { int B, V, V_stride, n_parts, use_begin; };
struct AsrStepUpdParams { int B, step, prompt_len, total_steps, eos_id, pad_id; };
struct AsrMeanPoolParams { int B, T, D; };
struct AsrSliceOutParams { int M, N, N_pad, has_bias, out_f16; };
struct AsrGatherLastParams { int B, S, D; };
struct AsrIm2Col1dParams { int B, T_in, T_out, C_in, stride, pad, src_is_f16; };
struct AsrStemActParams { int B, T, D, max_pos, add_pos; };

constexpr int MODE_CONFORMER_CTC = 0, MODE_VOXTRAL = 1, MODE_WHISPER = 2;

struct WhisperDecLayerOffs {
    NSUInteger self_ln_w = 0, self_ln_b = 0, self_qkv_w = 0, self_qkv_b = 0, self_out_w = 0, self_out_b = 0;
    NSUInteger cross_ln_w = 0, cross_ln_b = 0, cross_q_w = 0, cross_q_b = 0, cross_kv_w = 0, cross_kv_b = 0, cross_out_w = 0, cross_out_b = 0;
    NSUInteger ffn_ln_w = 0, ffn_ln_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

struct ConformerLayerOffs {
    NSUInteger ff1_ln_w = 0, ff1_ln_b = 0, ff1_w1 = 0, ff1_b1 = 0, ff1_w2 = 0, ff1_b2 = 0;
    NSUInteger attn_ln_w = 0, attn_ln_b = 0, qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
    NSUInteger conv_ln_w = 0, conv_ln_b = 0, pw1_w = 0, pw1_b = 0, dw_w = 0, dw_b = 0, pw2_w = 0, pw2_b = 0;
    NSUInteger ff2_ln_w = 0, ff2_ln_b = 0, ff2_w1 = 0, ff2_b1 = 0, ff2_w2 = 0, ff2_b2 = 0;
    NSUInteger final_ln_w = 0, final_ln_b = 0;
};
struct DecLayerOffs { NSUInteger ln1_w = 0, qkv_w = 0, out_w = 0, ln2_w = 0, fc1_w = 0, fc2_w = 0; };
static thread_local std::string g_last_error;

struct AsrExtMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    tfmetal::TokenPicker picker; // greedy searches of Whisper
    ~AsrExtMetalEngine() { m4.destroy(); }
    int mode = 0, n_mels = 128, enc_d = 512, enc_layers_n = 6, enc_heads = 8, enc_head_dim = 64, enc_mlp_dim = 2048;
    int conv_kernel = 9, enc_max_pos = 1500, enc_has_pos = 0, vocab_size = 1025, vocab_size_pad = 1032;
    int stack_k = 4, dec_d = 1024, dec_layers_n = 4, dec_heads = 8, dec_kv_heads = 4, dec_head_dim = 128, dec_mlp_dim = 2816;
    int dec_vocab_size = 32768, dec_vocab_pad = 32768;
    int dec_max_pos = 448, scale_embedding = 0, has_decoder = 0, has_lm_head = 0, has_cls_head = 0;
    int cls_proj_dim = 256, num_labels = 0, num_labels_pad = 0, eos_token_id = 50257, pad_token_id = 50257;
    float ln_eps = 1e-5f, dec_rope_theta = 1000000.0f, dec_rms_eps = 1e-5f;

    NSUInteger stem1_w = 0, stem1_b = 0, stem2_w = 0, stem2_b = 0, enc_pos = 0, enc_ln_w = 0, enc_ln_b = 0;
    NSUInteger ctc_w = 0, ctc_b = 0, proj1_w = 0, proj1_b = 0, proj2_w = 0, proj2_b = 0, dec_final_ln = 0, dec_lm_w = 0;
    NSUInteger dec_tok_emb = 0, dec_pos_emb = 0, dec_final_ln_b = 0;
    NSUInteger cls_proj_w = 0, cls_proj_b = 0, cls_head_w = 0, cls_head_b = 0;
    std::vector<ConformerLayerOffs> enc_layers;
    std::vector<DecLayerOffs> dec_layers;
    std::vector<WhisperDecLayerOffs> wdec_layers;

    id<MTLComputePipelineState> p_norm, p_qkv_rope, p_gqa_attn, p_res_norm, p_ffn_act;
    id<MTLComputePipelineState> p_conv1d, p_glu, p_scaled_res, p_stack, p_add_pos, p_ctc_argmax, p_f32_to_f16, p_slice_bias;
    id<MTLComputePipelineState> p_f16_to_f32, p_mel_ncl, p_dec_emb, p_cross_kv, p_add_bias_f16, p_w_attn;
    id<MTLComputePipelineState> p_gemv_m1, p_am_part, p_am_final, p_step_upd, p_mean_pool, p_slice_out, p_gather_last;
    id<MTLComputePipelineState> p_im2col1d, p_stem_act;

    int cap_B = 0, cap_T = 0, cap_Sd = 0;
    id<MTLBuffer> b_mel = nil, b_stem = nil, b_res = nil, b_xnorm = nil, b_delta = nil;
    id<MTLBuffer> b_qkv = nil, b_attn = nil, b_mlp_in = nil, b_mlp_out = nil, b_glu = nil, b_dw = nil;
    id<MTLBuffer> b_ek = nil, b_ev = nil, b_dk = nil, b_dv = nil, b_out_pad = nil, b_out = nil, b_argmax = nil;
    id<MTLBuffer> b_mel_raw = nil, b_enc_f16 = nil, b_ck = nil, b_cv = nil;
    id<MTLBuffer> b_dec_ids = nil, b_dec_mask = nil, b_out_f16 = nil;
    id<MTLBuffer> b_sup_mask = nil, b_bsup_mask = nil, b_am_pv = nil, b_am_pi = nil, b_finished = nil, b_gen_out = nil;
    id<MTLBuffer> b_stem1_w16 = nil, b_stem2_w16 = nil, b_im2col = nil, b_stem_f16 = nil;
    int cap_w_B = 0, cap_w_T = 0, cap_w_Sd = 0, cap_w_logits = 0;

    id<MTLBuffer> alloc_priv(size_t bytes) { return mb.alloc_private(bytes); }

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_B = cap_T = cap_Sd = cap_w_B = cap_w_T = cap_w_Sd = cap_w_logits = 0;
        mb.drop({ &b_mel, &b_stem, &b_res, &b_xnorm, &b_delta, &b_qkv, &b_attn, &b_mlp_in, &b_mlp_out, &b_glu, &b_dw, &b_ek, &b_ev,
                  &b_dk, &b_dv, &b_out_pad, &b_out, &b_argmax, &b_mel_raw, &b_enc_f16, &b_ck, &b_cv, &b_dec_ids, &b_dec_mask, &b_out_f16,
                  &b_sup_mask, &b_bsup_mask, &b_am_pv, &b_am_pi, &b_finished, &b_gen_out, &b_im2col,
                  &b_stem_f16 });
        return -1;
    }

    // `logits`: rows over the whole vocabulary that the call needs at once. A search looks at the last position of each text
    // only. Room for every position of a text would be 232 MB for each window.
    // false: no memory, see g_last_error.
    bool ensure_whisper_bufs(int B, int T_in, int S_dec, int logits) {
        int T_enc = (T_in + 2 - 3) / 2 + 1;
        if (B <= cap_w_B && T_in <= cap_w_T && S_dec <= cap_w_Sd && logits <= cap_w_logits) return true;
        int nB = std::max(B, cap_w_B);
        int nT = std::max(T_in, std::max(cap_w_T, 2));
        int nTe = (nT + 2 - 3) / 2 + 1;
        int nSd = std::max(S_dec, std::max(cap_w_Sd, 1));
        const int nL = (std::max({logits, cap_w_logits, 1}) + 7) / 8 * 8;
        int D = enc_d;
        int max_M = nB * std::max(nTe, nSd);
        int max_mlp = std::max(enc_mlp_dim, dec_mlp_dim);
        b_mel_raw  = mb.alloc((size_t)nB * n_mels * nT * 4);
        b_mel      = alloc_priv((size_t)nB * nT * n_mels * 4);
        b_stem     = alloc_priv((size_t)nB * nT * D * 4);
        b_stem_f16 = alloc_priv((size_t)nB * nT * D * 2);
        b_im2col   = alloc_priv((size_t)nB * std::max((size_t)nT * 3 * n_mels, (size_t)nTe * 3 * D) * 2);
        b_res      = mb.alloc((size_t)max_M * D * 4);
        b_xnorm    = mb.alloc((size_t)max_M * D * 2);
        b_enc_f16  = mb.alloc((size_t)nB * nTe * D * 2);
        b_delta    = alloc_priv((size_t)max_M * D * 4);
        b_qkv      = alloc_priv((size_t)max_M * 3 * D * 2);
        b_attn     = alloc_priv((size_t)max_M * D * 2);
        b_mlp_in   = alloc_priv((size_t)max_M * max_mlp * 2);
        b_mlp_out  = alloc_priv((size_t)max_M * max_mlp * 2);
        b_ek       = alloc_priv((size_t)nB * enc_heads * nTe * enc_head_dim * 2);
        b_ev       = alloc_priv((size_t)nB * enc_heads * nTe * enc_head_dim * 2);
        if (has_decoder) {
            size_t skv = (size_t)dec_layers_n * nB * dec_heads * nSd * dec_head_dim * 2;
            size_t ckv = (size_t)dec_layers_n * nB * dec_heads * nTe * dec_head_dim * 2;
            b_dk = alloc_priv(skv); b_dv = alloc_priv(skv);
            b_ck = alloc_priv(ckv); b_cv = alloc_priv(ckv);
            b_dec_ids  = mb.alloc((size_t)nB * nSd * 4);
            b_dec_mask = mb.alloc((size_t)nB * nSd * 4);
            b_out_pad  = alloc_priv((size_t)nL * dec_vocab_pad * 4);
            b_out      = mb.alloc((size_t)nL * dec_vocab_size * 4);
            b_out_f16  = mb.alloc((size_t)nL * dec_vocab_size * 2);
            b_sup_mask = mb.alloc((size_t)std::max(dec_vocab_size, 16));
            b_bsup_mask = mb.alloc((size_t)std::max(dec_vocab_size, 16));
            b_am_pv    = alloc_priv((size_t)nB * 64 * 4);
            b_am_pi    = alloc_priv((size_t)nB * 64 * 4);
            b_argmax   = mb.alloc((size_t)nB * 4);
            b_finished = mb.alloc((size_t)nB * 4);
            b_gen_out  = mb.alloc((size_t)nB * nSd * 4);
        } else {
            b_out_pad  = alloc_priv((size_t)nB * std::max({num_labels_pad, cls_proj_dim, 16}) * 4);
            b_out      = mb.alloc((size_t)nB * std::max({num_labels, 16}) * 4);
            b_out_f16  = mb.alloc((size_t)nB * std::max({num_labels, 16}) * 2);
        }
        cap_w_B = nB; cap_w_T = nT; cap_w_Sd = nSd; cap_w_logits = nL;
        (void)T_enc;
        return mb.has_room(g_last_error);
    }

    void w_linear_nt(id<MTLBuffer> A, NSUInteger w_off, id<MTLBuffer> C,
                     int M, int N, int K, bool out_f32, float beta = 0.0f,
                     bool add_bias = false, NSUInteger bias_off = 0, int act = -1) {
        id<MTLBuffer> W = mb.weights.buf;
        if (M == 1 && (K & 3) == 0) {
            AsrGemvParams gp { N, K, out_f32 ? 1 : 0, (out_f32 && beta != 0.0f) ? 1 : 0, add_bias ? 1 : 0, act };
            auto e = mb.cenc();
            [e setComputePipelineState:p_gemv_m1];
            [e setBuffer:A offset:0 atIndex:0];
            [e setBuffer:W offset:w_off atIndex:1];
            [e setBuffer:(add_bias ? W : mb.dummy) offset:(add_bias ? bias_off : 0) atIndex:2];
            [e setBuffer:C offset:0 atIndex:3];
            [e setBytes:&gp length:sizeof(gp) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 3) / 4), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }
        if (m4.ready) {
            const int epi = out_f32
                ? (beta == 1.0f ? tfmetal::M4_EPI_RESIDUAL : tfmetal::M4_EPI_FLOAT)
                : tfmetal::M4_EPI_STORE;
            if (m4.encode(mb.cenc(), A, 0, W, w_off, add_bias ? W : nil, add_bias ? bias_off : 0,
                          add_bias, C, 0, M, N, K, epi)) {
                return;
            }
        }
        mb.gemm_nt(A, 0, W, w_off, C, 0, M, N, K, out_f32, beta);
        if (add_bias && !out_f32) {
            AsrBiasF16Params bp { M, N };
            auto e = mb.cenc();
            [e setBuffer:C offset:0 atIndex:0];
            [e setBuffer:W offset:bias_off atIndex:1];
            [e setBytes:&bp length:sizeof(bp) atIndex:2];
            mb.disp_threads_2d(p_add_bias_f16, N, M);
        }
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int T_in, int S_dec) {
        if (B <= cap_B && T_in <= cap_T && S_dec <= cap_Sd) return true;
        int nB = std::max(B, cap_B), nT = std::max(T_in, cap_T), nSd = std::max(S_dec, std::max(cap_Sd, 1));
        int max_D = std::max(enc_d, dec_d), max_M = nB * std::max(nT, nSd);
        int max_qkv = std::max(3 * enc_d, (dec_heads + 2 * dec_kv_heads) * dec_head_dim);
        int max_mlp = std::max({2 * enc_d, enc_mlp_dim, 2 * dec_mlp_dim, stack_k * enc_d});
        int max_V = std::max(vocab_size_pad, dec_vocab_pad);
        b_mel     = mb.alloc((size_t)nB * nT * n_mels * 4);
        b_stem    = mb.alloc((size_t)nB * nT * enc_d * 4);
        b_res     = mb.alloc((size_t)max_M * max_D * 4);
        b_xnorm   = mb.alloc((size_t)max_M * max_D * 2);
        b_delta   = mb.alloc((size_t)max_M * max_D * 4);
        b_qkv     = mb.alloc((size_t)max_M * max_qkv * 2);
        b_attn    = mb.alloc((size_t)max_M * max_D * 2);
        b_mlp_in  = mb.alloc((size_t)max_M * max_mlp * 2);
        b_mlp_out = mb.alloc((size_t)max_M * max_mlp * 2);
        b_glu     = mb.alloc((size_t)nB * nT * enc_d * 4);
        b_dw      = mb.alloc((size_t)nB * nT * enc_d * 4);
        b_ek      = mb.alloc((size_t)nB * enc_heads * nT * enc_head_dim * 2);
        b_ev      = mb.alloc((size_t)nB * enc_heads * nT * enc_head_dim * 2);
        if (mode == MODE_VOXTRAL) {
            size_t kv = (size_t)dec_layers_n * nB * dec_kv_heads * nSd * dec_head_dim * 2;
            b_dk = mb.alloc(kv); b_dv = mb.alloc(kv);
        }
        b_out_pad = mb.alloc((size_t)max_M * max_V * 4);
        b_out     = mb.alloc((size_t)max_M * max_V * 4);
        b_argmax  = mb.alloc((size_t)max_M * 4);
        cap_B = nB; cap_T = nT; cap_Sd = nSd;
        return mb.has_room(g_last_error);
    }

    // Self-attention of an encoder layer, from b_qkv to b_attn. add_bias: the product left out the bias of Q, K and V.
    void encoder_attn(int B, int T, bool add_bias, NSUInteger qkv_b) {
        id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
        const int D = enc_d;
        const float scale = 1.0f / std::sqrt((float)enc_head_dim);
        const auto tp = tfp90::TiledAttnParams::packed(B, T, enc_heads, enc_head_dim, scale, add_bias);
        if (mb.tiled_attn(enc_head_dim, tp, {b_qkv}, {b_qkv, (NSUInteger)D * 2}, {b_qkv, (NSUInteger)D * 4}, {b_attn}, {}, {}, {W, qkv_b})) return;
        ClmQkvRopeParams rp { B, T, enc_heads, enc_heads, enc_head_dim, T, 0, add_bias, 0, 0, enc_head_dim, 10000.0f, ln_eps };
        auto e = mb.cenc();
        [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:W offset:qkv_b atIndex:1];
        [e setBuffer:Z offset:0 atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
        [e setBuffer:b_ek offset:0 atIndex:4]; [e setBuffer:b_ev offset:0 atIndex:5];
        [e setBytes:&rp length:sizeof(rp) atIndex:6];
        mb.disp_groups(p_qkv_rope, B * T, 3 * enc_heads, 1, 32);
        ClmAttnParams ap { B, T, T, enc_heads, enc_heads, enc_head_dim, T, 0, 0, 0, scale, 0.0f };
        [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_ek offset:0 atIndex:1];
        [e setBuffer:b_ev offset:0 atIndex:2]; [e setBuffer:b_attn offset:0 atIndex:3];
        [e setBytes:&ap length:sizeof(ap) atIndex:4];
        mb.disp_groups(p_gqa_attn, T, enc_heads, B, 32);
    }

    int run_audio_encoder(int B, int T_in) {
        int D = enc_d, ln_tpg = (D >= 768) ? 256 : 128;
        int act_stem = (mode == MODE_VOXTRAL || mode == MODE_WHISPER) ? 1 : 0;
        id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
        int T = (T_in + 2 - 3) / 2 + 1, M = B * T;
        if (mode == MODE_WHISPER && b_stem1_w16 && b_stem2_w16) {
            // Fast GEMM-based Conv1d stem (~50x faster than scalar conv1d on M3 Pro!)
            {
                AsrIm2Col1dParams ip { B, T_in, T_in, n_mels, 1, 1, 0 };
                auto e = mb.cenc();
                [e setBuffer:b_mel offset:0 atIndex:0];
                [e setBuffer:b_im2col offset:0 atIndex:1];
                [e setBytes:&ip length:sizeof(ip) atIndex:2];
                mb.disp_threads_2d(p_im2col1d, 3 * n_mels, B * T_in);
            }
            if (m4.ready && m4.encode(mb.cenc(), b_im2col, 0, b_stem1_w16, 0, W, stem1_b, true, b_stem_f16, 0, B * T_in, D, 3 * n_mels, tfmetal::M4_EPI_GELU_EXACT)) {
                // Fused stem1 GEMM + bias + GELU directly to b_stem_f16 (skips b_stem + p_stem_act).
            } else {
                mb.gemm_nt(b_im2col, 0, b_stem1_w16, 0, b_stem, 0, B * T_in, D, 3 * n_mels, true);
                AsrStemActParams sp { B, T_in, D, enc_max_pos, 0 };
                auto e = mb.cenc();
                [e setBuffer:b_stem offset:0 atIndex:0];
                [e setBuffer:W offset:stem1_b atIndex:1];
                [e setBuffer:Z offset:0 atIndex:2];
                [e setBuffer:b_stem_f16 offset:0 atIndex:3];
                [e setBytes:&sp length:sizeof(sp) atIndex:4];
                mb.disp_threads_2d(p_stem_act, D, B * T_in);
            }
            {
                AsrIm2Col1dParams ip { B, T_in, T, D, 2, 1, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_stem_f16 offset:0 atIndex:0];
                [e setBuffer:b_im2col offset:0 atIndex:1];
                [e setBytes:&ip length:sizeof(ip) atIndex:2];
                mb.disp_threads_2d(p_im2col1d, 3 * D, M);
            }
            if (!m4.ready || !m4.encode(mb.cenc(), b_im2col, 0, b_stem2_w16, 0, nil, 0, false, b_res, 0, M, D, 3 * D, tfmetal::M4_EPI_FLOAT)) {
                mb.gemm_nt(b_im2col, 0, b_stem2_w16, 0, b_res, 0, M, D, 3 * D, true);
            }
            {
                AsrStemActParams sp { B, T, D, enc_max_pos, enc_has_pos };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:W offset:stem2_b atIndex:1];
                [e setBuffer:(enc_has_pos ? W : Z) offset:(enc_has_pos ? enc_pos : 0) atIndex:2];
                [e setBuffer:b_stem_f16 offset:0 atIndex:3];
                [e setBytes:&sp length:sizeof(sp) atIndex:4];
                mb.disp_threads_2d(p_stem_act, D, M);
            }
        } else {
            {
                AsrConv1dParams cp { B, T_in, T_in, n_mels, D, 3, 1, 1, 1, 1, act_stem };
                auto e = mb.cenc();
                [e setBuffer:b_mel offset:0 atIndex:0]; [e setBuffer:W offset:stem1_w atIndex:1];
                [e setBuffer:W offset:stem1_b atIndex:2]; [e setBuffer:b_stem offset:0 atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                mb.disp_threads_2d(p_conv1d, D, B * T_in);
            }
            {
                AsrConv1dParams cp { B, T_in, T, D, D, 3, 2, 1, 1, 1, act_stem };
                auto e = mb.cenc();
                [e setBuffer:b_stem offset:0 atIndex:0]; [e setBuffer:W offset:stem2_w atIndex:1];
                [e setBuffer:W offset:stem2_b atIndex:2]; [e setBuffer:b_res offset:0 atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                mb.disp_threads_2d(p_conv1d, D, M);
            }
            if (enc_has_pos) {
                AsrPosParams pp { B, T, D, enc_max_pos };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:enc_pos atIndex:1];
                [e setBytes:&pp length:sizeof(pp) atIndex:2];
                mb.disp_threads_2d(p_add_pos, D, M);
            }
        }

        auto do_ln = [&](NSUInteger lw, NSUInteger lb, int wf32) {
            ClmNormParams np { M, D, 0, 1, ln_eps };
            auto e = mb.cenc();
            [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:lw atIndex:1];
            [e setBuffer:W offset:lb atIndex:2]; [e setBuffer:b_xnorm offset:0 atIndex:3];
            [e setBytes:&wf32 length:4 atIndex:4]; [e setBytes:&np length:sizeof(np) atIndex:5];
            mb.disp_groups(p_norm, M, 1, 1, ln_tpg);
        };
        auto do_res = [&](NSUInteger bo, float scale) {
            AsrResAddParams rp { M, D, scale, 1 };
            auto e = mb.cenc();
            [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_delta offset:0 atIndex:1];
            [e setBuffer:W offset:bo atIndex:2]; [e setBytes:&rp length:sizeof(rp) atIndex:3];
            mb.disp_threads_2d(p_scaled_res, D, M);
        };

        if (mode == MODE_WHISPER) {
            do_ln(enc_layers[0].attn_ln_w, enc_layers[0].attn_ln_b, 0);
            for (int l = 0; l < enc_layers_n; ++l) {
                const auto& lo = enc_layers[l];
                const bool biased = m4.ready && m4.encode(mb.cenc(), b_xnorm, 0, W, lo.qkv_w, W, lo.qkv_b, true, b_qkv, 0, M, 3 * D, D, tfmetal::M4_EPI_STORE);
                if (!biased) mb.gemm_nt(b_xnorm, 0, W, lo.qkv_w, b_qkv, 0, M, 3 * D, D, false);
                encoder_attn(B, T, !biased, lo.qkv_b);
                if (!m4.ready || !m4.encode(mb.cenc(), b_attn, 0, W, lo.out_w, nil, 0, false, b_res, 0, M, D, D, tfmetal::M4_EPI_RESIDUAL)) {
                    mb.gemm_nt(b_attn, 0, W, lo.out_w, b_res, 0, M, D, D, true, 1.0f);
                }
                {
                    ClmResNormParams rnp { M, D, 0, 1, 1, ln_eps };
                    auto e = mb.cenc();
                    [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:lo.out_b atIndex:1];
                    [e setBuffer:W offset:lo.ff2_ln_w atIndex:2]; [e setBuffer:W offset:lo.ff2_ln_b atIndex:3];
                    [e setBuffer:b_xnorm offset:0 atIndex:4]; [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                    mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
                }
                if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.ff2_w1, W, lo.ff2_b1, true, b_mlp_out, 0, M, enc_mlp_dim, D, tfmetal::M4_EPI_GELU_EXACT)) {
                    mb.gemm_nt(b_xnorm, 0, W, lo.ff2_w1, b_mlp_in, 0, M, enc_mlp_dim, D, false);
                    ClmActParams ap { M, enc_mlp_dim, 1, 0, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:W offset:lo.ff2_b1 atIndex:1];
                    [e setBuffer:b_mlp_out offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    mb.disp_threads_2d(p_ffn_act, enc_mlp_dim / 4, M);
                }
                bool has_next = (l + 1 < enc_layers_n);
                if (!has_next && m4.ready && m4.encode(mb.cenc(), b_mlp_out, 0, W, lo.ff2_w2, W, lo.ff2_b2, true, b_res, 0, M, D, enc_mlp_dim, tfmetal::M4_EPI_RESIDUAL)) {
                    do_ln(enc_ln_w, enc_ln_b, 1);
                } else {
                    if (!m4.ready || !m4.encode(mb.cenc(), b_mlp_out, 0, W, lo.ff2_w2, nil, 0, false, b_res, 0, M, D, enc_mlp_dim, tfmetal::M4_EPI_RESIDUAL)) {
                        mb.gemm_nt(b_mlp_out, 0, W, lo.ff2_w2, b_res, 0, M, D, enc_mlp_dim, true, 1.0f);
                    }
                    if (has_next) {
                        ClmResNormParams rnp { M, D, 0, 1, 1, ln_eps };
                        auto e = mb.cenc();
                        [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:lo.ff2_b2 atIndex:1];
                        [e setBuffer:W offset:enc_layers[l + 1].attn_ln_w atIndex:2];
                        [e setBuffer:W offset:enc_layers[l + 1].attn_ln_b atIndex:3];
                        [e setBuffer:b_xnorm offset:0 atIndex:4]; [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                        mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
                    } else {
                        ClmResNormParams rnp { M, D, 0, 1, 0, ln_eps };
                        auto e = mb.cenc();
                        [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:lo.ff2_b2 atIndex:1];
                        [e setBuffer:Z offset:0 atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
                        [e setBuffer:b_xnorm offset:0 atIndex:4]; [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                        mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
                        do_ln(enc_ln_w, enc_ln_b, 1);
                    }
                }
            }
            return T;
        }

        for (int l = 0; l < enc_layers_n; ++l) {
            const auto& lo = enc_layers[l];
            if (mode == MODE_CONFORMER_CTC) {
                do_ln(lo.ff1_ln_w, lo.ff1_ln_b, 0);
                mb.gemm_nt(b_xnorm, 0, W, lo.ff1_w1, b_mlp_in, 0, M, enc_mlp_dim, D, false);
                {
                    ClmActParams ap { M, enc_mlp_dim, 0, 0, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:W offset:lo.ff1_b1 atIndex:1];
                    [e setBuffer:b_mlp_out offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    mb.disp_threads_2d(p_ffn_act, enc_mlp_dim / 4, M);
                }
                mb.gemm_nt(b_mlp_out, 0, W, lo.ff1_w2, b_delta, 0, M, D, enc_mlp_dim, true);
                do_res(lo.ff1_b2, 0.5f);
            }
            do_ln(lo.attn_ln_w, lo.attn_ln_b, 0);
            mb.gemm_nt(b_xnorm, 0, W, lo.qkv_w, b_qkv, 0, M, 3 * D, D, false);
            encoder_attn(B, T, true, lo.qkv_b);
            mb.gemm_nt(b_attn, 0, W, lo.out_w, b_delta, 0, M, D, D, true);
            do_res(lo.out_b, 1.0f);

            if (mode == MODE_CONFORMER_CTC) {
                do_ln(lo.conv_ln_w, lo.conv_ln_b, 0);
                mb.gemm_nt(b_xnorm, 0, W, lo.pw1_w, b_mlp_in, 0, M, 2 * D, D, false);
                {
                    AsrGluParams gp { M, D, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:W offset:lo.pw1_b atIndex:1];
                    [e setBuffer:b_glu offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
                    mb.disp_threads_2d(p_glu, D, M);
                }
                {
                    AsrConv1dParams cp { B, T, T, D, D, conv_kernel, 1, conv_kernel / 2, D, 1, 0 };
                    auto e = mb.cenc();
                    [e setBuffer:b_glu offset:0 atIndex:0]; [e setBuffer:W offset:lo.dw_w atIndex:1];
                    [e setBuffer:W offset:lo.dw_b atIndex:2]; [e setBuffer:b_dw offset:0 atIndex:3];
                    [e setBytes:&cp length:sizeof(cp) atIndex:4];
                    mb.disp_threads_2d(p_conv1d, D, M);
                }
                {
                    int n = M * D;
                    auto e = mb.cenc();
                    [e setBuffer:b_dw offset:0 atIndex:0]; [e setBuffer:b_xnorm offset:0 atIndex:1];
                    [e setBytes:&n length:4 atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n);
                }
                mb.gemm_nt(b_xnorm, 0, W, lo.pw2_w, b_delta, 0, M, D, D, true);
                do_res(lo.pw2_b, 1.0f);
            }
            do_ln(lo.ff2_ln_w, lo.ff2_ln_b, 0);
            mb.gemm_nt(b_xnorm, 0, W, lo.ff2_w1, b_mlp_in, 0, M, enc_mlp_dim, D, false);
            {
                ClmActParams ap { M, enc_mlp_dim, (mode == MODE_VOXTRAL || mode == MODE_WHISPER) ? 1 : 0, 0, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:W offset:lo.ff2_b1 atIndex:1];
                [e setBuffer:b_mlp_out offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                mb.disp_threads_2d(p_ffn_act, enc_mlp_dim / 4, M);
            }
            mb.gemm_nt(b_mlp_out, 0, W, lo.ff2_w2, b_delta, 0, M, D, enc_mlp_dim, true);
            do_res(lo.ff2_b2, (mode == MODE_CONFORMER_CTC) ? 0.5f : 1.0f);
            if (mode == MODE_CONFORMER_CTC) do_ln(lo.final_ln_w, lo.final_ln_b, 1);
        }
        if (mode == MODE_VOXTRAL || mode == MODE_WHISPER) do_ln(enc_ln_w, enc_ln_b, 1);
        return T;
    }

    int forward_ctc(const float* mel, int B, int T_in, float* logits, int* ids, int* out_T, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, T_in, 1)) return failed();
            std::memcpy(b_mel.contents, mel, (size_t)B * T_in * n_mels * 4);
            mb.begin_pass();
            int T = run_audio_encoder(B, T_in), M = B * T;
            id<MTLBuffer> W = mb.weights.buf;
            mb.gemm_nt(b_xnorm, 0, W, ctc_w, b_out_pad, 0, M, vocab_size_pad, enc_d, true);
            {
                AsrSliceParams sp { M, vocab_size, vocab_size_pad, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_out_pad offset:0 atIndex:0]; [e setBuffer:W offset:ctc_b atIndex:1];
                [e setBuffer:b_out offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_threads_2d(p_slice_bias, vocab_size, M);
            }
            if (ids) {
                AsrCtcParams cp { B, T, vocab_size };
                auto e = mb.cenc();
                [e setBuffer:b_out offset:0 atIndex:0]; [e setBuffer:b_argmax offset:0 atIndex:1];
                [e setBytes:&cp length:sizeof(cp) atIndex:2];
                mb.disp_groups(p_ctc_argmax, M, 1, 1, 256);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            if (logits) std::memcpy(logits, b_out.contents, (size_t)M * vocab_size * 4);
            if (ids) std::memcpy(ids, b_argmax.contents, (size_t)M * 4);
            if (out_T) *out_T = T;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_voxtral(const float* mel, int B, int T_in, float* logits, int* out_S, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int T_enc = (T_in + 2 - 3) / 2 + 1;
            int S_aud = (T_enc + stack_k - 1) / stack_k;
            if (!ensure_bufs(B, T_in, S_aud + 4)) return failed();
            std::memcpy(b_mel.contents, mel, (size_t)B * T_in * n_mels * 4);
            mb.begin_pass();
            int T = run_audio_encoder(B, T_in);
            int M = B * S_aud, D_stack = stack_k * enc_d, D = dec_d;
            id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
            {
                AsrStackParams sp { B, T, S_aud, enc_d, stack_k };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_mlp_in offset:0 atIndex:1];
                [e setBytes:&sp length:sizeof(sp) atIndex:2];
                mb.disp_threads_2d(p_stack, D_stack, M);
            }
            mb.gemm_nt(b_mlp_in, 0, W, proj1_w, b_mlp_out, 0, M, D, D_stack, false);
            {
                ClmActParams ap { M, D, 1, 0, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_out offset:0 atIndex:0]; [e setBuffer:W offset:proj1_b atIndex:1];
                [e setBuffer:b_mlp_out offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                mb.disp_threads_2d(p_ffn_act, D / 4, M);
            }
            mb.gemm_nt(b_mlp_out, 0, W, proj2_w, b_res, 0, M, D, D, true);
            {
                ClmResNormParams rnp { M, D, 1, 1, 1, dec_rms_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:proj2_b atIndex:1];
                [e setBuffer:W offset:dec_layers[0].ln1_w atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4]; [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
            int qkv_d = (dec_heads + 2 * dec_kv_heads) * dec_head_dim, q_d = dec_heads * dec_head_dim;
            size_t kv_stride = (size_t)B * dec_kv_heads * cap_Sd * dec_head_dim * 2;
            for (int l = 0; l < dec_layers_n; ++l) {
                const auto& lo = dec_layers[l];
                NSUInteger kv_off = (NSUInteger)(l * kv_stride);
                mb.gemm_nt(b_xnorm, 0, W, lo.qkv_w, b_qkv, 0, M, qkv_d, D, false);
                {
                    ClmQkvRopeParams rp { B, S_aud, dec_heads, dec_kv_heads, dec_head_dim, cap_Sd, 0, 0, 0, 1, dec_head_dim, dec_rope_theta, dec_rms_eps };
                    auto e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1];
                    [e setBuffer:Z offset:0 atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
                    [e setBuffer:b_dk offset:kv_off atIndex:4]; [e setBuffer:b_dv offset:kv_off atIndex:5];
                    [e setBytes:&rp length:sizeof(rp) atIndex:6];
                    mb.disp_groups(p_qkv_rope, M, dec_heads + 2 * dec_kv_heads, 1, 32);
                }
                {
                    const auto tp = tfp90::TiledAttnParams::cached(B, S_aud, S_aud, dec_heads, dec_kv_heads, dec_head_dim, cap_Sd, 0, 1, 1.0f / std::sqrt((float)dec_head_dim));
                    if (!mb.tiled_attn(dec_head_dim, tp, {b_qkv}, {b_dk, kv_off}, {b_dv, kv_off}, {b_attn})) {
                        ClmAttnParams ap { B, S_aud, S_aud, dec_heads, dec_kv_heads, dec_head_dim, cap_Sd, 0, 1, 0, 1.0f / std::sqrt((float)dec_head_dim), 0.0f };
                        auto e = mb.cenc();
                        [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:b_dk offset:kv_off atIndex:1];
                        [e setBuffer:b_dv offset:kv_off atIndex:2]; [e setBuffer:b_attn offset:0 atIndex:3];
                        [e setBytes:&ap length:sizeof(ap) atIndex:4];
                        mb.disp_groups(p_gqa_attn, S_aud, dec_heads, B, 32);
                    }
                }
                mb.gemm_nt(b_attn, 0, W, lo.out_w, b_res, 0, M, D, q_d, true, 1.0f);
                {
                    ClmResNormParams rnp { M, D, 1, 0, 1, dec_rms_eps };
                    auto e = mb.cenc();
                    [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1];
                    [e setBuffer:W offset:lo.ln2_w atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
                    [e setBuffer:b_xnorm offset:0 atIndex:4]; [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                    mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
                }
                mb.gemm_nt(b_xnorm, 0, W, lo.fc1_w, b_mlp_in, 0, M, 2 * dec_mlp_dim, D, false);
                {
                    ClmActParams ap { M, dec_mlp_dim, 0, 1, 0 };
                    auto e = mb.cenc();
                    [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1];
                    [e setBuffer:b_mlp_out offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    mb.disp_threads_2d(p_ffn_act, dec_mlp_dim / 4, M);
                }
                mb.gemm_nt(b_mlp_out, 0, W, lo.fc2_w, b_res, 0, M, D, dec_mlp_dim, true, 1.0f);
                bool has_next = (l + 1 < dec_layers_n);
                {
                    ClmResNormParams rnp { M, D, 1, 0, 1, dec_rms_eps };
                    auto e = mb.cenc();
                    [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1];
                    [e setBuffer:W offset:has_next ? dec_layers[l + 1].ln1_w : dec_final_ln atIndex:2];
                    [e setBuffer:Z offset:0 atIndex:3]; [e setBuffer:b_xnorm offset:0 atIndex:4];
                    [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                    mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
                }
            }
            mb.gemm_nt(b_xnorm, 0, W, dec_lm_w, b_out_pad, 0, M, dec_vocab_pad, D, true);
            {
                AsrSliceParams sp { M, dec_vocab_size, dec_vocab_pad, 0 };
                auto e = mb.cenc();
                [e setBuffer:b_out_pad offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1];
                [e setBuffer:b_out offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_threads_2d(p_slice_bias, dec_vocab_size, M);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(logits, b_out.contents, (size_t)M * dec_vocab_size * 4);
            if (out_S) *out_S = S_aud;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    void precompute_whisper_cross_kv(int B, int T_enc) {
        int D = dec_d, M_enc = B * T_enc;
        id<MTLBuffer> W = mb.weights.buf;
        int cap_Te = (cap_w_T + 2 - 3) / 2 + 1;
        NSUInteger layer_bytes = (NSUInteger)B * dec_heads * cap_Te * dec_head_dim * 2;
        for (int l = 0; l < dec_layers_n; ++l) {
            const auto& lo = wdec_layers[l];
            if (!m4.ready || !m4.encode(mb.cenc(), b_enc_f16, 0, W, lo.cross_kv_w, nil, 0, false, b_qkv, 0, M_enc, 2 * D, D, tfmetal::M4_EPI_STORE)) {
                mb.gemm_nt(b_enc_f16, 0, W, lo.cross_kv_w, b_qkv, 0, M_enc, 2 * D, D, false);
            }
            AsrCrossKvParams cp { B, T_enc, dec_heads, dec_head_dim, cap_Te, 1 };
            auto e = mb.cenc();
            [e setBuffer:b_qkv offset:0 atIndex:0];
            [e setBuffer:W offset:lo.cross_kv_b atIndex:1];
            [e setBuffer:b_ck offset:(NSUInteger)l * layer_bytes atIndex:2];
            [e setBuffer:b_cv offset:(NSUInteger)l * layer_bytes atIndex:3];
            [e setBytes:&cp length:sizeof(cp) atIndex:4];
            mb.disp_threads_2d(p_cross_kv, D, M_enc);
        }
    }

    // Queries in b_qkv, answers in b_attn. skip_done: texts that have ended need no answer.
    void whisper_attn(const tfp90::StepAttnParams& sp, id<MTLBuffer> k, id<MTLBuffer> v, NSUInteger kv_off, id<MTLBuffer> mask, bool skip_done) {
        if (mb.step_attn(dec_head_dim, sp, {b_qkv}, {k, kv_off}, {v, kv_off}, {b_attn}, {}, {mask}, {skip_done ? b_finished : nil})) return;
        AsrAttnParams ap { sp.B, sp.S_q, sp.S_k, sp.H, dec_head_dim, sp.kv_max, sp.q_pos, sp.is_causal, sp.q_row, mask ? 1 : 0, sp.scale };
        auto e = mb.cenc();
        [e setBuffer:b_qkv offset:0 atIndex:0];
        [e setBuffer:k offset:kv_off atIndex:1];
        [e setBuffer:v offset:kv_off atIndex:2];
        [e setBuffer:(mask ? mask : mb.dummy) offset:0 atIndex:3];
        [e setBuffer:b_attn offset:0 atIndex:4];
        [e setBytes:&ap length:sizeof(ap) atIndex:5];
        mb.disp_groups(p_w_attn, sp.S_q, sp.H, sp.B, 32);
    }

    void run_whisper_decoder_steps(
        int B, int T_enc, int S_q, int step_offset,
        bool has_dec_mask, bool want_logits, bool out_f16, bool skip_done = false)
    {
        int D = dec_d, M = B * S_q, tpg = (D >= 768) ? 256 : 128;
        int cap_Te = (cap_w_T + 2 - 3) / 2 + 1;
        float sc = 1.0f / std::sqrt((float)dec_head_dim);
        float emb_sc = scale_embedding ? std::sqrt((float)D) : 1.0f;
        id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
        {
            AsrDecEmbParams ep { B, S_q, D, dec_vocab_size, dec_max_pos, step_offset, emb_sc };
            auto e = mb.cenc();
            [e setBuffer:b_dec_ids offset:0 atIndex:0];
            [e setBuffer:W offset:dec_tok_emb atIndex:1];
            [e setBuffer:W offset:dec_pos_emb atIndex:2];
            [e setBuffer:b_res offset:0 atIndex:3];
            [e setBytes:&ep length:sizeof(ep) atIndex:4];
            mb.disp_threads_2d(p_dec_emb, D, M);
            ClmNormParams np { M, D, 0, 1, ln_eps };
            int wf32 = 0;
            [e setBuffer:b_res offset:0 atIndex:0];
            [e setBuffer:W offset:wdec_layers[0].self_ln_w atIndex:1];
            [e setBuffer:W offset:wdec_layers[0].self_ln_b atIndex:2];
            [e setBuffer:b_xnorm offset:0 atIndex:3];
            [e setBytes:&wf32 length:4 atIndex:4];
            [e setBytes:&np length:sizeof(np) atIndex:5];
            mb.disp_groups(p_norm, M, 1, 1, tpg);
        }
        NSUInteger skv_stride = (NSUInteger)B * dec_heads * cap_w_Sd * dec_head_dim * 2;
        NSUInteger ckv_stride = (NSUInteger)B * dec_heads * cap_Te * dec_head_dim * 2;
        int total_k = step_offset + S_q;

        for (int l = 0; l < dec_layers_n; ++l) {
            const auto& lo = wdec_layers[l];
            NSUInteger skv_off = (NSUInteger)l * skv_stride;
            NSUInteger ckv_off = (NSUInteger)l * ckv_stride;
            w_linear_nt(b_xnorm, lo.self_qkv_w, b_qkv, M, 3 * D, D, false);
            {
                ClmQkvRopeParams rp { B, S_q, dec_heads, dec_heads, dec_head_dim, cap_w_Sd, step_offset, 1, 0, 0, dec_head_dim, 10000.0f, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:W offset:lo.self_qkv_b atIndex:1];
                [e setBuffer:Z offset:0 atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
                [e setBuffer:b_dk offset:skv_off atIndex:4];
                [e setBuffer:b_dv offset:skv_off atIndex:5];
                [e setBytes:&rp length:sizeof(rp) atIndex:6];
                mb.disp_groups(p_qkv_rope, M, 3 * dec_heads, 1, 32);
            }
            whisper_attn(
                { B, S_q, total_k, dec_heads, 1, cap_w_Sd, 3 * D, 0, step_offset, 1, 0, 0, 0, 0, sc },
                b_dk, b_dv, skv_off, has_dec_mask ? b_dec_mask : nil, skip_done);
            w_linear_nt(b_attn, lo.self_out_w, b_res, M, D, D, true, 1.0f);
            {
                ClmResNormParams rnp { M, D, 0, 1, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:W offset:lo.self_out_b atIndex:1];
                [e setBuffer:W offset:lo.cross_ln_w atIndex:2];
                [e setBuffer:W offset:lo.cross_ln_b atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
            w_linear_nt(b_xnorm, lo.cross_q_w, b_qkv, M, D, D, false, 0.0f, true, lo.cross_q_b);
            whisper_attn(
                { B, S_q, T_enc, dec_heads, 1, cap_Te, D, 0, 0, 0, 0, 0, 0, 0, sc },
                b_ck, b_cv, ckv_off, nil, skip_done);
            w_linear_nt(b_attn, lo.cross_out_w, b_res, M, D, D, true, 1.0f);
            {
                ClmResNormParams rnp { M, D, 0, 1, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:W offset:lo.cross_out_b atIndex:1];
                [e setBuffer:W offset:lo.ffn_ln_w atIndex:2];
                [e setBuffer:W offset:lo.ffn_ln_b atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
            if (M == 1 && (D & 3) == 0) {
                w_linear_nt(b_xnorm, lo.fc1_w, b_mlp_out, 1, dec_mlp_dim, D, false, 0.0f, true, lo.fc1_b, 1);
            } else if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.fc1_w, W, lo.fc1_b, true, b_mlp_out, 0, M, dec_mlp_dim, D, tfmetal::M4_EPI_GELU_EXACT)) {
                mb.gemm_nt(b_xnorm, 0, W, lo.fc1_w, b_mlp_in, 0, M, dec_mlp_dim, D, false);
                ClmActParams ap { M, dec_mlp_dim, 1, 0, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_in offset:0 atIndex:0];
                [e setBuffer:W offset:lo.fc1_b atIndex:1];
                [e setBuffer:b_mlp_out offset:0 atIndex:2];
                [e setBytes:&ap length:sizeof(ap) atIndex:3];
                mb.disp_threads_2d(p_ffn_act, dec_mlp_dim / 4, M);
            }
            w_linear_nt(b_mlp_out, lo.fc2_w, b_res, M, D, dec_mlp_dim, true, 1.0f);
            bool has_next = (l + 1 < dec_layers_n);
            if (!has_next && !want_logits && !out_f16) {
                // Need FP32 final hidden state in b_res!
                ClmResNormParams rnp { M, D, 0, 1, 0, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:W offset:lo.fc2_b atIndex:1];
                [e setBuffer:Z offset:0 atIndex:2]; [e setBuffer:Z offset:0 atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
                ClmNormParams np { M, D, 0, 1, ln_eps };
                int wf32 = 1;
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:W offset:dec_final_ln atIndex:1];
                [e setBuffer:W offset:dec_final_ln_b atIndex:2];
                [e setBuffer:b_xnorm offset:0 atIndex:3];
                [e setBytes:&wf32 length:4 atIndex:4];
                [e setBytes:&np length:sizeof(np) atIndex:5];
                mb.disp_groups(p_norm, M, 1, 1, tpg);
            } else {
                ClmResNormParams rnp { M, D, 0, 1, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:W offset:lo.fc2_b atIndex:1];
                [e setBuffer:W offset:(has_next ? wdec_layers[l + 1].self_ln_w : dec_final_ln) atIndex:2];
                [e setBuffer:W offset:(has_next ? wdec_layers[l + 1].self_ln_b : dec_final_ln_b) atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
        }
        if (want_logits) {
            if (M == 1 && (D & 3) == 0) {
                w_linear_nt(b_xnorm, dec_lm_w, out_f16 ? b_out_f16 : b_out, 1, dec_vocab_size, D, !out_f16);
            } else {
                if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, dec_lm_w, nil, 0, false, b_out_pad, 0, M, dec_vocab_pad, D, tfmetal::M4_EPI_FLOAT)) {
                    mb.gemm_nt(b_xnorm, 0, W, dec_lm_w, b_out_pad, 0, M, dec_vocab_pad, D, true);
                }
                AsrSliceOutParams sp { M, dec_vocab_size, dec_vocab_pad, 0, out_f16 ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:b_out_pad offset:0 atIndex:0];
                [e setBuffer:Z offset:0 atIndex:1];
                [e setBuffer:(out_f16 ? b_out_f16 : b_out) offset:0 atIndex:2];
                [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_threads_2d(p_slice_out, dec_vocab_size, M);
            }
        }
    }

    void dispatch_whisper_argmax(int B, id<MTLBuffer> logits_buf, int stride, int use_begin) {
        const int n_parts = 64;
        AsrArgmaxPartParams app { B, dec_vocab_size, stride, n_parts, use_begin };
        auto e = mb.cenc();
        [e setComputePipelineState:p_am_part];
        [e setBuffer:logits_buf offset:0 atIndex:0];
        [e setBuffer:b_sup_mask offset:0 atIndex:1];
        [e setBuffer:b_bsup_mask offset:0 atIndex:2];
        [e setBuffer:b_am_pv offset:0 atIndex:3];
        [e setBuffer:b_am_pi offset:0 atIndex:4];
        [e setBytes:&app length:sizeof(app) atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)n_parts, (NSUInteger)B, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e setComputePipelineState:p_am_final];
        [e setBuffer:b_am_pv offset:0 atIndex:0];
        [e setBuffer:b_am_pi offset:0 atIndex:1];
        [e setBuffer:b_argmax offset:0 atIndex:2];
        [e setBytes:&app length:sizeof(app) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // The next token of each text into b_argmax, from the last of its S_q hidden states in b_xnorm.
    void whisper_next_tokens(int B, int S_q, bool begin) {
        const int D = dec_d;
        id<MTLBuffer> W = mb.weights.buf, last = b_xnorm;
        if (S_q > 1) {
            AsrGatherLastParams gp { B, S_q, D };
            auto e = mb.cenc();
            [e setBuffer:b_xnorm offset:0 atIndex:0];
            [e setBuffer:b_mlp_in offset:0 atIndex:1];
            [e setBytes:&gp length:sizeof(gp) atIndex:2];
            mb.disp_threads_2d(p_gather_last, D, B);
            last = b_mlp_in;
        }
        if (picker.encode(mb.cenc(), B, last, 1.0f, nil, 0, b_sup_mask, begin ? b_bsup_mask : nil, b_argmax)) return;
        const bool one = B == 1 && (D & 3) == 0;
        if (one) {
            w_linear_nt(last, dec_lm_w, b_out, 1, dec_vocab_size, D, true);
        } else if (!m4.ready || !m4.encode(mb.cenc(), last, 0, W, dec_lm_w, nil, 0, false, b_out_pad, 0, B, dec_vocab_pad, D, tfmetal::M4_EPI_FLOAT)) {
            mb.gemm_nt(last, 0, W, dec_lm_w, b_out_pad, 0, B, dec_vocab_pad, D, true);
        }
        dispatch_whisper_argmax(B, one ? b_out : b_out_pad, one ? dec_vocab_size : dec_vocab_pad, begin ? 1 : 0);
    }

    int whisper_encode_host(const void* mel_ncl, int mel_is_f16, int B, int T_in,
                            void* out_enc, int out_is_f16, int* out_T, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_whisper_bufs(B, T_in, 1, B)) return failed();
            std::memcpy(b_mel_raw.contents, mel_ncl, (size_t)B * n_mels * T_in * (mel_is_f16 ? 2 : 4));
            mb.begin_pass();
            {
                AsrMelInParams mp { B, n_mels, T_in, mel_is_f16 };
                auto e = mb.cenc();
                [e setBuffer:b_mel_raw offset:0 atIndex:0];
                [e setBuffer:b_mel offset:0 atIndex:1];
                [e setBytes:&mp length:sizeof(mp) atIndex:2];
                mb.disp_threads_2d(p_mel_ncl, n_mels, B * T_in);
            }
            int T = run_audio_encoder(B, T_in);
            if (!mb.finish_pass(g_last_error)) return failed();
            if (out_is_f16) std::memcpy(out_enc, b_xnorm.contents, (size_t)B * T * enc_d * 2);
            else std::memcpy(out_enc, b_res.contents, (size_t)B * T * enc_d * 4);
            if (out_T) *out_T = T;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int whisper_forward_host(
        const void* mel_ncl, int mel_is_f16,
        const void* enc_in, int enc_in_is_f16,
        int B, int T_in, const int* dec_ids, const int* dec_mask, int S_dec,
        void* out_main, void* out_enc, int out_is_f16, int want_logits, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int T_enc = enc_in ? T_in : ((T_in + 2 - 3) / 2 + 1);
            int cap_T_arg = enc_in ? (T_in * 2) : T_in;
            if (!ensure_whisper_bufs(B, cap_T_arg, S_dec, want_logits ? B * S_dec : 1)) return failed();
            if (enc_in) {
                if (enc_in_is_f16) {
                    std::memcpy(b_enc_f16.contents, enc_in, (size_t)B * T_enc * enc_d * 2);
                } else {
                    std::memcpy(b_res.contents, enc_in, (size_t)B * T_enc * enc_d * 4);
                }
            } else {
                std::memcpy(b_mel_raw.contents, mel_ncl, (size_t)B * n_mels * T_in * (mel_is_f16 ? 2 : 4));
            }
            std::memcpy(b_dec_ids.contents, dec_ids, (size_t)B * S_dec * 4);
            bool has_dm = (dec_mask != nullptr);
            if (has_dm) std::memcpy(b_dec_mask.contents, dec_mask, (size_t)B * S_dec * 4);

            mb.begin_pass();
            if (enc_in) {
                if (!enc_in_is_f16) {
                    int n = B * T_enc * enc_d;
                    auto e = mb.cenc();
                    [e setBuffer:b_res offset:0 atIndex:0];
                    [e setBuffer:b_enc_f16 offset:0 atIndex:1];
                    [e setBytes:&n length:4 atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n);
                }
            } else {
                {
                    AsrMelInParams mp { B, n_mels, T_in, mel_is_f16 };
                    auto e = mb.cenc();
                    [e setBuffer:b_mel_raw offset:0 atIndex:0];
                    [e setBuffer:b_mel offset:0 atIndex:1];
                    [e setBytes:&mp length:sizeof(mp) atIndex:2];
                    mb.disp_threads_2d(p_mel_ncl, n_mels, B * T_in);
                }
                T_enc = run_audio_encoder(B, T_in);
                mb.end_cenc();
                id<MTLBlitCommandEncoder> blit = [mb.cb blitCommandEncoder];
                [blit copyFromBuffer:b_xnorm sourceOffset:0 toBuffer:b_enc_f16 destinationOffset:0
                                size:(NSUInteger)((size_t)B * T_enc * enc_d * 2)];
                [blit endEncoding];
            }
            precompute_whisper_cross_kv(B, T_enc);
            run_whisper_decoder_steps(B, T_enc, S_dec, 0, has_dm, want_logits != 0, out_is_f16 != 0);
            if (!mb.finish_pass(g_last_error)) return failed();

            if (want_logits) {
                if (out_is_f16) std::memcpy(out_main, b_out_f16.contents, (size_t)B * S_dec * dec_vocab_size * 2);
                else std::memcpy(out_main, b_out.contents, (size_t)B * S_dec * dec_vocab_size * 4);
            } else {
                if (out_is_f16) std::memcpy(out_main, b_xnorm.contents, (size_t)B * S_dec * dec_d * 2);
                else std::memcpy(out_main, b_res.contents, (size_t)B * S_dec * dec_d * 4);
            }
            if (out_enc && !enc_in) {
                if (out_is_f16) std::memcpy(out_enc, b_enc_f16.contents, (size_t)B * T_enc * enc_d * 2);
                else {
                    const uint16_t* s = static_cast<const uint16_t*>(b_enc_f16.contents);
                    float* d = static_cast<float*>(out_enc);
                    size_t n = (size_t)B * T_enc * enc_d;
                    for (size_t i = 0; i < n; ++i) { __fp16 h; std::memcpy(&h, s + i, 2); d[i] = (float)h; }
                }
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int whisper_generate_greedy_host(
        const void* mel_ncl, int mel_is_f16, int B, int T_in,
        const int* prompt_ids, int prompt_len, int max_new_tokens,
        int eos_id, int pad_id,
        const int* sup_ids, int n_sup,
        const int* bsup_ids, int n_bsup,
        int* out_ids, int* out_len, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int total_steps = prompt_len + max_new_tokens;
            if (!ensure_whisper_bufs(B, T_in, total_steps, B)) return failed();
            std::memcpy(b_mel_raw.contents, mel_ncl, (size_t)B * n_mels * T_in * (mel_is_f16 ? 2 : 4));
            std::memset(b_sup_mask.contents, 0, (size_t)dec_vocab_size);
            std::memset(b_bsup_mask.contents, 0, (size_t)dec_vocab_size);
            uint8_t* p_sup = static_cast<uint8_t*>(b_sup_mask.contents);
            uint8_t* p_bsup = static_cast<uint8_t*>(b_bsup_mask.contents);
            for (int i = 0; i < n_sup; ++i) if (sup_ids[i] >= 0 && sup_ids[i] < dec_vocab_size) p_sup[sup_ids[i]] = 1;
            for (int i = 0; i < n_bsup; ++i) if (bsup_ids[i] >= 0 && bsup_ids[i] < dec_vocab_size) p_bsup[bsup_ids[i]] = 1;

            int* p_dec = static_cast<int*>(b_dec_ids.contents);
            int* p_fin = static_cast<int*>(b_finished.contents);
            int* p_gen = static_cast<int*>(b_gen_out.contents);
            std::memcpy(p_dec, prompt_ids, (size_t)B * prompt_len * 4);
            for (int b = 0; b < B; ++b) {
                p_fin[b] = 0;
                for (int s = 0; s < prompt_len; ++s) {
                    p_gen[b * total_steps + s] = prompt_ids[b * prompt_len + s];
                }
            }

            // The first pass has the encoder, the prompt and the first token.
            int T_enc = (T_in + 2 - 3) / 2 + 1;
            const int done_steps = mb.run_steps(max_new_tokens, [&](int step) {
                if (step == 0) {
                    {
                        AsrMelInParams mp { B, n_mels, T_in, mel_is_f16 };
                        auto e = mb.cenc();
                        [e setBuffer:b_mel_raw offset:0 atIndex:0];
                        [e setBuffer:b_mel offset:0 atIndex:1];
                        [e setBytes:&mp length:sizeof(mp) atIndex:2];
                        mb.disp_threads_2d(p_mel_ncl, n_mels, B * T_in);
                    }
                    T_enc = run_audio_encoder(B, T_in);
                    mb.end_cenc();
                    id<MTLBlitCommandEncoder> blit = [mb.cb blitCommandEncoder];
                    [blit copyFromBuffer:b_xnorm sourceOffset:0 toBuffer:b_enc_f16 destinationOffset:0
                                    size:(NSUInteger)((size_t)B * T_enc * enc_d * 2)];
                    [blit endEncoding];
                    precompute_whisper_cross_kv(B, T_enc);
                }
                int s_q = (step == 0) ? prompt_len : 1;
                int s_off = (step == 0) ? 0 : (prompt_len + step - 1);
                run_whisper_decoder_steps(B, T_enc, s_q, s_off, false, false, true, B > 1);
                whisper_next_tokens(B, s_q, step == 0);
                AsrStepUpdParams sup { B, step, prompt_len, total_steps, eos_id, pad_id };
                auto e = mb.cenc();
                [e setBuffer:b_argmax offset:0 atIndex:0];
                [e setBuffer:b_dec_ids offset:0 atIndex:1];
                [e setBuffer:b_finished offset:0 atIndex:2];
                [e setBuffer:b_gen_out offset:0 atIndex:3];
                [e setBytes:&sup length:sizeof(sup) atIndex:4];
                mb.disp_threads_1d(p_step_upd, B, 32);
            }, [&] { return std::all_of(p_fin, p_fin + B, [](int f) { return f != 0; }); }, g_last_error);
            if (done_steps < 0) return failed();
            int gen_len = prompt_len + done_steps;
            std::vector<int> row_fin((size_t)B, 0);
            for (int step = 0; step < done_steps; ++step) {
                bool all_fin = true;
                for (int b = 0; b < B; ++b) {
                    if (p_gen[b * total_steps + prompt_len + step] == eos_id) row_fin[b] = 1;
                    if (!row_fin[b]) all_fin = false;
                }
                if (all_fin) { gen_len = prompt_len + step + 1; break; }
            }
            for (int b = 0; b < B; ++b) {
                std::memcpy(out_ids + b * total_steps, p_gen + b * total_steps, (size_t)gen_len * 4); // the caller's rows have room for all steps
            }
            if (out_len) *out_len = gen_len;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int whisper_classify_host(const void* mel_ncl, int mel_is_f16, int B, int T_in,
                              void* out_logits, int out_is_f16, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_whisper_bufs(B, T_in, 1, B)) return failed();
            std::memcpy(b_mel_raw.contents, mel_ncl, (size_t)B * n_mels * T_in * (mel_is_f16 ? 2 : 4));
            mb.begin_pass();
            {
                AsrMelInParams mp { B, n_mels, T_in, mel_is_f16 };
                auto e = mb.cenc();
                [e setBuffer:b_mel_raw offset:0 atIndex:0];
                [e setBuffer:b_mel offset:0 atIndex:1];
                [e setBytes:&mp length:sizeof(mp) atIndex:2];
                mb.disp_threads_2d(p_mel_ncl, n_mels, B * T_in);
            }
            int T = run_audio_encoder(B, T_in);
            id<MTLBuffer> W = mb.weights.buf;
            {
                AsrMeanPoolParams pp { B, T, enc_d };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:b_mlp_in offset:0 atIndex:1];
                [e setBytes:&pp length:sizeof(pp) atIndex:2];
                mb.disp_threads_2d(p_mean_pool, enc_d, B);
            }
            w_linear_nt(b_mlp_in, cls_proj_w, b_mlp_out, B, cls_proj_dim, enc_d, false, 0.0f, true, cls_proj_b);
            mb.gemm_nt(b_mlp_out, 0, W, cls_head_w, b_out_pad, 0, B, num_labels_pad, cls_proj_dim, true);
            {
                AsrSliceOutParams sp { B, num_labels, num_labels_pad, 1, out_is_f16 ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:b_out_pad offset:0 atIndex:0];
                [e setBuffer:W offset:cls_head_b atIndex:1];
                [e setBuffer:(out_is_f16 ? b_out_f16 : b_out) offset:0 atIndex:2];
                [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_threads_2d(p_slice_out, num_labels, B);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            if (out_is_f16) std::memcpy(out_logits, b_out_f16.contents, (size_t)B * num_labels * 2);
            else std::memcpy(out_logits, b_out.contents, (size_t)B * num_labels * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_asr_ext_last_error() { return g_last_error.c_str(); }
void tf_asr_ext_destroy(void* h) { if (h) delete static_cast<AsrExtMetalEngine*>(h); }

void* tf_asr_ext_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new AsrExtMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_asr_ext.metal", "asr_ext", "tf_asr_ext_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_blocks.metal", "tf_metal_step.metal", "tf_metal_causal_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->mode           = tfp90::j_int(c, "mode", 0);
        eng->n_mels         = tfp90::j_int(c, "n_mels", 128);
        eng->enc_d          = tfp90::j_int(c, "enc_d", 512);
        eng->enc_layers_n   = tfp90::j_int(c, "enc_layers", 6);
        eng->enc_heads      = tfp90::j_int(c, "enc_heads", 8);
        eng->enc_head_dim   = tfp90::j_int(c, "enc_head_dim", eng->enc_d / std::max(eng->enc_heads, 1));
        eng->enc_mlp_dim    = tfp90::j_int(c, "enc_mlp_dim", eng->enc_d * 4);
        eng->conv_kernel    = tfp90::j_int(c, "conv_kernel", 9);
        eng->enc_max_pos    = tfp90::j_int(c, "enc_max_pos", 1500);
        eng->enc_has_pos    = tfp90::j_int(c, "enc_has_pos", 0);
        eng->ln_eps         = tfp90::j_float(c, "ln_eps", 1e-5f);
        eng->vocab_size     = tfp90::j_int(c, "vocab_size", 1025);
        eng->vocab_size_pad = tfp90::j_int(c, "vocab_size_pad", eng->vocab_size);
        eng->stack_k        = tfp90::j_int(c, "stack_k", 4);
        eng->dec_d          = tfp90::j_int(c, "dec_d", 1024);
        eng->dec_layers_n   = tfp90::j_int(c, "dec_layers", 4);
        eng->dec_heads      = tfp90::j_int(c, "dec_heads", 8);
        eng->dec_kv_heads   = tfp90::j_int(c, "dec_kv_heads", 4);
        eng->dec_head_dim   = tfp90::j_int(c, "dec_head_dim", 128);
        eng->dec_mlp_dim    = tfp90::j_int(c, "dec_mlp_dim", 2816);
        eng->dec_rope_theta = tfp90::j_float(c, "dec_rope_theta", 1000000.0f);
        eng->dec_rms_eps    = tfp90::j_float(c, "dec_rms_eps", 1e-5f);
        eng->dec_vocab_size = tfp90::j_int(c, "dec_vocab_size", 32768);
        eng->dec_vocab_pad  = tfp90::j_int(c, "dec_vocab_pad", eng->dec_vocab_size);
        eng->dec_max_pos    = tfp90::j_int(c, "dec_max_pos", 448);
        eng->scale_embedding= tfp90::j_int(c, "scale_embedding", 0);
        eng->has_decoder    = tfp90::j_int(c, "has_decoder", 0);
        eng->has_lm_head    = tfp90::j_int(c, "has_lm_head", 0);
        eng->has_cls_head   = tfp90::j_int(c, "has_cls_head", 0);
        eng->cls_proj_dim   = tfp90::j_int(c, "cls_proj_dim", 256);
        eng->num_labels     = tfp90::j_int(c, "num_labels", 0);
        eng->num_labels_pad = tfp90::j_int(c, "num_labels_pad", eng->num_labels);
        eng->eos_token_id   = tfp90::j_int(c, "eos_token_id", 50257);
        eng->pad_token_id   = tfp90::j_int(c, "pad_token_id", eng->eos_token_id);

        auto& m = eng->mb;
        eng->stem1_w = m.off("stem1.w"); eng->stem1_b = m.off("stem1.b");
        eng->stem2_w = m.off("stem2.w"); eng->stem2_b = m.off("stem2.b");
        if (eng->enc_has_pos) eng->enc_pos = m.off("enc.pos");
        eng->enc_layers.resize((size_t)eng->enc_layers_n);
        for (int i = 0; i < eng->enc_layers_n; ++i) {
            std::string p = "enc.L" + std::to_string(i) + ".";
            auto& lo = eng->enc_layers[i];
            lo.attn_ln_w = m.off(p + "attn_ln.w"); lo.attn_ln_b = m.off(p + "attn_ln.b");
            lo.qkv_w = m.off(p + "qkv.w"); lo.qkv_b = m.off(p + "qkv.b");
            lo.out_w = m.off(p + "out.w"); lo.out_b = m.off(p + "out.b");
            lo.ff2_ln_w = m.off(p + "ff2_ln.w"); lo.ff2_ln_b = m.off(p + "ff2_ln.b");
            lo.ff2_w1 = m.off(p + "ff2.w1"); lo.ff2_b1 = m.off(p + "ff2.b1");
            lo.ff2_w2 = m.off(p + "ff2.w2"); lo.ff2_b2 = m.off(p + "ff2.b2");
            if (eng->mode == MODE_CONFORMER_CTC) {
                lo.ff1_ln_w = m.off(p + "ff1_ln.w"); lo.ff1_ln_b = m.off(p + "ff1_ln.b");
                lo.ff1_w1 = m.off(p + "ff1.w1"); lo.ff1_b1 = m.off(p + "ff1.b1");
                lo.ff1_w2 = m.off(p + "ff1.w2"); lo.ff1_b2 = m.off(p + "ff1.b2");
                lo.conv_ln_w = m.off(p + "conv_ln.w"); lo.conv_ln_b = m.off(p + "conv_ln.b");
                lo.pw1_w = m.off(p + "pw1.w"); lo.pw1_b = m.off(p + "pw1.b");
                lo.dw_w = m.off(p + "dw.w"); lo.dw_b = m.off(p + "dw.b");
                lo.pw2_w = m.off(p + "pw2.w"); lo.pw2_b = m.off(p + "pw2.b");
                lo.final_ln_w = m.off(p + "final_ln.w"); lo.final_ln_b = m.off(p + "final_ln.b");
            }
        }
        if (eng->mode == MODE_CONFORMER_CTC) {
            eng->ctc_w = m.off("ctc.w"); eng->ctc_b = m.off("ctc.b");
        } else if (eng->mode == MODE_VOXTRAL) {
            eng->enc_ln_w = m.off("enc.ln.w"); eng->enc_ln_b = m.off("enc.ln.b");
            eng->proj1_w = m.off("proj1.w"); eng->proj1_b = m.off("proj1.b");
            eng->proj2_w = m.off("proj2.w"); eng->proj2_b = m.off("proj2.b");
            eng->dec_layers.resize((size_t)eng->dec_layers_n);
            for (int i = 0; i < eng->dec_layers_n; ++i) {
                std::string p = "dec.L" + std::to_string(i) + ".";
                auto& lo = eng->dec_layers[i];
                lo.ln1_w = m.off(p + "ln1.w"); lo.qkv_w = m.off(p + "qkv.w"); lo.out_w = m.off(p + "out.w");
                lo.ln2_w = m.off(p + "ln2.w"); lo.fc1_w = m.off(p + "fc1.w"); lo.fc2_w = m.off(p + "fc2.w");
            }
            eng->dec_final_ln = m.off("dec.final_ln.w");
            eng->dec_lm_w = m.off("dec.lm_head.w");
        } else if (eng->mode == MODE_WHISPER) {
            eng->enc_ln_w = m.off("enc.ln.w"); eng->enc_ln_b = m.off("enc.ln.b");
            if (eng->has_decoder) {
                eng->dec_tok_emb = m.off("dec.tok_emb");
                eng->dec_pos_emb = m.off("dec.pos_emb");
                eng->wdec_layers.resize((size_t)eng->dec_layers_n);
                for (int i = 0; i < eng->dec_layers_n; ++i) {
                    std::string p = "dec.L" + std::to_string(i) + ".";
                    auto& lo = eng->wdec_layers[i];
                    lo.self_ln_w = m.off(p + "self_ln.w"); lo.self_ln_b = m.off(p + "self_ln.b");
                    lo.self_qkv_w = m.off(p + "self_qkv.w"); lo.self_qkv_b = m.off(p + "self_qkv.b");
                    lo.self_out_w = m.off(p + "self_out.w"); lo.self_out_b = m.off(p + "self_out.b");
                    lo.cross_ln_w = m.off(p + "cross_ln.w"); lo.cross_ln_b = m.off(p + "cross_ln.b");
                    lo.cross_q_w = m.off(p + "cross_q.w"); lo.cross_q_b = m.off(p + "cross_q.b");
                    lo.cross_kv_w = m.off(p + "cross_kv.w"); lo.cross_kv_b = m.off(p + "cross_kv.b");
                    lo.cross_out_w = m.off(p + "cross_out.w"); lo.cross_out_b = m.off(p + "cross_out.b");
                    lo.ffn_ln_w = m.off(p + "ffn_ln.w"); lo.ffn_ln_b = m.off(p + "ffn_ln.b");
                    lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = m.off(p + "fc1.b");
                    lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = m.off(p + "fc2.b");
                }
                eng->dec_final_ln = m.off("dec.final_ln.w");
                eng->dec_final_ln_b = m.off("dec.final_ln.b");
                if (eng->has_lm_head) eng->dec_lm_w = m.off("dec.lm_head.w");
            }
            if (eng->has_cls_head) {
                eng->cls_proj_w = m.off("cls.proj.w"); eng->cls_proj_b = m.off("cls.proj.b");
                eng->cls_head_w = m.off("cls.head.w"); eng->cls_head_b = m.off("cls.head.b");
            }
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }

        eng->p_norm       = m.pso("clm_norm_f32_to_f16");
        eng->p_qkv_rope   = m.pso("clm_qkv_rope_scatter_f16");
        eng->p_gqa_attn   = m.pso("clm_gqa_attn_f16");
        eng->p_res_norm   = m.pso("clm_res_norm_f32_to_f16");
        eng->p_ffn_act    = m.pso("clm_ffn_act_f16");
        eng->p_conv1d     = m.pso("asr_conv1d_f32");
        eng->p_glu        = m.pso("asr_glu_f16_to_f32");
        eng->p_scaled_res = m.pso("asr_scaled_res_f32");
        eng->p_stack      = m.pso("asr_stack_frames_f32_to_f16");
        eng->p_add_pos    = m.pso("asr_add_pos_f32");
        eng->p_ctc_argmax = m.pso("asr_ctc_argmax_f32");
        eng->p_f32_to_f16 = m.pso("asr_f32_to_f16");
        eng->p_slice_bias = m.pso("asr_slice_bias_f32");
        eng->p_f16_to_f32 = m.pso("asr_f16_to_f32");
        eng->p_mel_ncl    = m.pso("asr_mel_ncl_to_ntc");
        eng->p_dec_emb    = m.pso("asr_whisper_dec_embed");
        eng->p_cross_kv   = m.pso("asr_whisper_cross_kv_scatter");
        eng->p_add_bias_f16 = m.pso("asr_add_bias_f16");
        eng->p_w_attn     = m.pso("asr_whisper_attn_f16");
        m.init_step_attn();
        eng->p_gemv_m1    = m.pso("asr_gemv_m1_nt_f16");
        eng->p_am_part    = m.pso("asr_argmax_part_f32");
        eng->p_am_final   = m.pso("asr_argmax_final_f32");
        eng->p_step_upd   = m.pso("asr_whisper_step_update");
        eng->p_mean_pool  = m.pso("asr_mean_pool_f32_to_f16");
        eng->p_slice_out  = m.pso("asr_slice_out");
        eng->p_gather_last= m.pso("asr_gather_last_f16");
        eng->p_im2col1d   = m.pso("asr_conv1d_im2col_f16");
        eng->p_stem_act   = m.pso("asr_stem_bias_gelu_f32");
        eng->m4.init(eng->mb.ctx);
        if (eng->mode == MODE_WHISPER) {
            if (eng->has_decoder && eng->has_lm_head) eng->picker.init(m.ctx, m.weights.buf, eng->dec_lm_w, eng->dec_vocab_size, eng->dec_d);
            // Repack stem1.w [D, C_in, 3] and stem2.w [D, D, 3] -> [D, 3 * C_in] FP16 for GEMM stem!
            auto pack_conv_w = [&](NSUInteger w_off, int C_out, int C_in) -> id<MTLBuffer> {
                const float* src = reinterpret_cast<const float*>(
                    static_cast<const uint8_t*>(m.weights.buf.contents) + w_off);
                id<MTLBuffer> buf = m.alloc((size_t)C_out * 3 * C_in * 2);
                if (!buf) return nil;
                uint16_t* dst = static_cast<uint16_t*>(buf.contents);
                for (int co = 0; co < C_out; ++co) {
                    for (int k = 0; k < 3; ++k) {
                        for (int ci = 0; ci < C_in; ++ci) {
                            __fp16 h = (__fp16)src[((size_t)co * C_in + ci) * 3 + k];
                            std::memcpy(dst + ((size_t)co * 3 + k) * C_in + ci, &h, 2);
                        }
                    }
                }
                return buf;
            };
            eng->b_stem1_w16 = pack_conv_w(eng->stem1_w, eng->enc_d, eng->n_mels);
            eng->b_stem2_w16 = pack_conv_w(eng->stem2_w, eng->enc_d, eng->enc_d);
            if (!m.has_room(g_last_error)) { delete eng; return nullptr; }
        }
        return (void*)eng;
    }
}

int tf_asr_ext_forward_ctc(void* h, const float* mel, int B, int T_in, float* logits, int* ids, int* out_T, double* ms) {
    if (!h || !mel) return -1;
    return static_cast<AsrExtMetalEngine*>(h)->forward_ctc(mel, B, T_in, logits, ids, out_T, ms);
}
int tf_asr_ext_forward_voxtral(void* h, const float* mel, int B, int T_in, float* logits, int* out_S, double* ms) {
    if (!h || !mel || !logits) return -1;
    return static_cast<AsrExtMetalEngine*>(h)->forward_voxtral(mel, B, T_in, logits, out_S, ms);
}
int tf_asr_ext_whisper_encode_host(void* h, const void* mel_ncl, int mel_is_f16, int B, int T_in,
                                   void* out_enc, int out_is_f16, int* out_T, double* ms) {
    if (!h || !mel_ncl || !out_enc) return -1;
    return static_cast<AsrExtMetalEngine*>(h)->whisper_encode_host(mel_ncl, mel_is_f16, B, T_in, out_enc, out_is_f16, out_T, ms);
}
int tf_asr_ext_whisper_forward_host(void* h, const void* mel_ncl, int mel_is_f16,
                                    const void* enc_in, int enc_in_is_f16,
                                    int B, int T_in, const int* dec_ids, const int* dec_mask, int S_dec,
                                    void* out_main, void* out_enc, int out_is_f16, int want_logits, double* ms) {
    if (!h || (!mel_ncl && !enc_in) || !dec_ids || !out_main) return -1;
    return static_cast<AsrExtMetalEngine*>(h)->whisper_forward_host(
        mel_ncl, mel_is_f16, enc_in, enc_in_is_f16, B, T_in, dec_ids, dec_mask, S_dec,
        out_main, out_enc, out_is_f16, want_logits, ms);
}
int tf_asr_ext_whisper_generate_greedy_host(
    void* h, const void* mel_ncl, int mel_is_f16, int B, int T_in,
    const int* prompt_ids, int prompt_len, int max_new_tokens, int eos_id, int pad_id,
    const int* sup_ids, int n_sup, const int* bsup_ids, int n_bsup,
    int* out_ids, int* out_len, double* ms) {
    if (!h || !mel_ncl || !prompt_ids || !out_ids) return -1;
    return static_cast<AsrExtMetalEngine*>(h)->whisper_generate_greedy_host(
        mel_ncl, mel_is_f16, B, T_in, prompt_ids, prompt_len, max_new_tokens, eos_id, pad_id,
        sup_ids, n_sup, bsup_ids, n_bsup, out_ids, out_len, ms);
}
int tf_asr_ext_whisper_classify_host(void* h, const void* mel_ncl, int mel_is_f16, int B, int T_in,
                                     void* out_logits, int out_is_f16, double* ms) {
    if (!h || !mel_ncl || !out_logits) return -1;
    return static_cast<AsrExtMetalEngine*>(h)->whisper_classify_host(mel_ncl, mel_is_f16, B, T_in, out_logits, out_is_f16, ms);
}
}
