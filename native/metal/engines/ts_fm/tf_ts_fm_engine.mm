// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Time-Series Foundation Engine (tf_ts_fm_engine.mm)
// Covers Package 6: TimesFM 2.5, Kronos, TTM (TinyTimeMixer), PatchTST-FM.
// Consumes the EXACT same `.tfw` + `.tfw.json` files as Bare-CUDA `libtf_ts_fm_cuda.so`!

#import "tf_metal_p90_rt.h"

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
struct TsResActParams    { int M, N, act_type, has_bias; };
struct TsAddParams       { int M, N, has_bias; };
struct TsTransposeParams { int B, R, C; };
struct TsEmbedParams     { int B, S, D, V; };
struct TsBiasResParams   { int M, N, has_bias, add_res; };
struct TsSliceBiasParams { int M, N, N_pad, has_bias; };

constexpr int MODE_TIMESFM = 0, MODE_KRONOS = 1, MODE_TTM = 2;

struct BlockOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, q_nw = 0, k_nw = 0, out_w = 0, out_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    NSUInteger pm_ln_w = 0, pm_ln_b = 0, pm_fc1_w = 0, pm_fc1_b = 0, pm_fc2_w = 0, pm_fc2_b = 0;
};

static thread_local std::string g_last_error;

struct TsFmMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    ~TsFmMetalEngine() { m4.destroy(); }
    int mode = 0, d_model = 512, num_layers = 8, num_heads = 8, num_kv_heads = 8, head_dim = 64, mlp_dim = 2048;
    int is_rms = 1, is_gated = 1, act_type = 0, has_bias = 0, has_qk_norm = 0, has_rope = 1, is_causal = 1;
    int in_dim = 64, in_hidden_dim = 512, out_hidden_dim = 512, out_dim = 128, out_dim_pad = 128;
    int vocab_size = 0, patch_mlp_dim = 128, has_final_norm = 1;
    bool has_out_b = false;
    float rope_theta = 10000.0f, ln_eps = 1e-6f;

    NSUInteger tok_emb = 0, in_h_w = 0, in_h_b = 0, in_o_w = 0, in_o_b = 0, in_r_w = 0;
    NSUInteger out_h_w = 0, out_h_b = 0, out_o_w = 0, out_o_b = 0, out_r_w = 0, final_ln_w = 0, final_ln_b = 0;
    std::vector<BlockOffs> layers;

    id<MTLComputePipelineState> p_norm, p_qkv_rope, p_gqa_attn, p_res_norm, p_ffn_act;
    id<MTLComputePipelineState> p_bias_act, p_res_merge, p_f32_to_f16, p_tok_emb, p_transpose, p_add_bias_res, p_slice_bias;

    int cap_B = 0, cap_S = 0;
    id<MTLBuffer> b_in_f32 = nil, b_in_f16 = nil, b_in_ids = nil;
    id<MTLBuffer> b_res = nil, b_xnorm = nil, b_tmp_a = nil, b_tmp_b = nil;
    id<MTLBuffer> b_qkv = nil, b_attn = nil, b_mlp_in = nil, b_mlp_out = nil;
    id<MTLBuffer> b_kc = nil, b_vc = nil, b_out_pad = nil, b_out = nil;

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_B = cap_S = 0;
        mb.drop({ &b_in_f32, &b_in_f16, &b_in_ids, &b_res, &b_xnorm, &b_tmp_a, &b_tmp_b, &b_qkv, &b_attn, &b_mlp_in, &b_mlp_out, &b_kc,
                  &b_vc, &b_out_pad, &b_out });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int S) {
        if (B <= cap_B && S <= cap_S) return true;
        int nB = std::max(B, cap_B), nS = std::max(S, cap_S);
        size_t nM = (size_t)nB * nS;
        int qkv_d = (num_heads + 2 * num_kv_heads) * head_dim;
        int mlp_in_d = is_gated ? (2 * mlp_dim) : mlp_dim;
        int max_mid = std::max({in_hidden_dim, out_hidden_dim, out_dim_pad, d_model, patch_mlp_dim, nS});
        b_in_f32  = mb.alloc(nM * std::max(in_dim, 8) * 4);
        b_in_f16  = mb.alloc(nM * std::max(in_dim, 8) * 2);
        b_in_ids  = mb.alloc(nM * 4);
        b_res     = mb.alloc(nM * d_model * 4);
        b_xnorm   = mb.alloc(nM * std::max(d_model, nS) * 2);
        b_tmp_a   = mb.alloc(nM * max_mid * 4);
        b_tmp_b   = mb.alloc(nM * max_mid * 4);
        b_qkv     = mb.alloc(nM * std::max(qkv_d, 8) * 2);
        b_attn    = mb.alloc(nM * std::max(num_heads * head_dim, 8) * 2);
        b_mlp_in  = mb.alloc(nM * std::max(mlp_in_d, patch_mlp_dim) * 2);
        b_mlp_out = mb.alloc(nM * std::max(mlp_dim, nS) * 2);
        b_kc      = mb.alloc((size_t)nB * std::max(num_kv_heads, 1) * nS * std::max(head_dim, 1) * 2);
        b_vc      = mb.alloc((size_t)nB * std::max(num_kv_heads, 1) * nS * std::max(head_dim, 1) * 2);
        b_out_pad = mb.alloc(nM * std::max(out_dim_pad, 8) * 4);
        b_out     = mb.alloc(nM * std::max(out_dim, 8) * 4);
        cap_B = nB; cap_S = nS;
        return mb.has_room(g_last_error);
    }

    int m4_act_epi(bool gated) const {
        if (gated) {
            if (act_type == 0) return tfmetal::M4_EPI_SWIGLU;
            if (act_type == 1) return tfmetal::M4_EPI_GEGLU_EXACT;
            if (act_type == 2) return tfmetal::M4_EPI_GEGLU_TANH;
            return -1;
        }
        if (act_type == 0) return tfmetal::M4_EPI_SILU;
        if (act_type == 1) return tfmetal::M4_EPI_GELU_EXACT;
        if (act_type == 2) return tfmetal::M4_EPI_GELU_TANH;
        if (act_type == 3) return tfmetal::M4_EPI_RELU;
        return -1;
    }

    void run_transformer_stack(int B, int S) {
        int M = B * S, D = d_model, qkv_d = (num_heads + 2 * num_kv_heads) * head_dim, q_d = num_heads * head_dim;
        int ln_tpg = (D >= 768) ? 256 : 128;
        int ffn_epi = m4_act_epi(is_gated != 0);
        id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
        {
            int wf32 = 0;
            ClmNormParams np { M, D, is_rms, !is_rms, ln_eps };
            auto e = mb.cenc();
            [e setBuffer:b_res offset:0 atIndex:0];
            [e setBuffer:W offset:layers[0].ln1_w atIndex:1];
            [e setBuffer:(!is_rms) ? W : Z offset:(!is_rms) ? layers[0].ln1_b : 0 atIndex:2];
            [e setBuffer:b_xnorm offset:0 atIndex:3];
            [e setBytes:&wf32 length:4 atIndex:4];
            [e setBytes:&np length:sizeof(np) atIndex:5];
            mb.disp_groups(p_norm, M, 1, 1, ln_tpg);
        }
        for (int l = 0; l < num_layers; ++l) {
            const auto& lo = layers[l];
            if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.qkv_w, nil, 0, false, b_qkv, 0, M, qkv_d, D, tfmetal::M4_EPI_STORE)) {
                mb.gemm_nt(b_xnorm, 0, W, lo.qkv_w, b_qkv, 0, M, qkv_d, D, false);
            }
            {
                ClmQkvRopeParams rp { B, S, num_heads, num_kv_heads, head_dim, S, 0, has_bias, has_qk_norm, has_rope, head_dim, rope_theta, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_qkv offset:0 atIndex:0];
                [e setBuffer:has_bias ? W : Z offset:has_bias ? lo.qkv_b : 0 atIndex:1];
                [e setBuffer:has_qk_norm ? W : Z offset:has_qk_norm ? lo.q_nw : 0 atIndex:2];
                [e setBuffer:has_qk_norm ? W : Z offset:has_qk_norm ? lo.k_nw : 0 atIndex:3];
                [e setBuffer:b_kc offset:0 atIndex:4]; [e setBuffer:b_vc offset:0 atIndex:5];
                [e setBytes:&rp length:sizeof(rp) atIndex:6];
                mb.disp_groups(p_qkv_rope, M, num_heads + 2 * num_kv_heads, 1, 32);
            }
            {
                const auto tp = tfp90::TiledAttnParams::cached(B, S, S, num_heads, num_kv_heads, head_dim, S, 0, is_causal, 1.0f / std::sqrt((float)head_dim));
                if (!mb.tiled_attn(head_dim, tp, {b_qkv}, {b_kc}, {b_vc}, {b_attn})) {
                    ClmAttnParams ap { B, S, S, num_heads, num_kv_heads, head_dim, S, 0, is_causal, 0, 1.0f / std::sqrt((float)head_dim), 0.0f };
                    auto e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0];
                    [e setBuffer:b_kc offset:0 atIndex:1]; [e setBuffer:b_vc offset:0 atIndex:2];
                    [e setBuffer:b_attn offset:0 atIndex:3];
                    [e setBytes:&ap length:sizeof(ap) atIndex:4];
                    mb.disp_groups(p_gqa_attn, S, num_heads, B, 32);
                }
            }
            if (!m4.ready || !m4.encode(mb.cenc(), b_attn, 0, W, lo.out_w, nil, 0, false, b_res, 0, M, D, q_d, tfmetal::M4_EPI_RESIDUAL)) {
                mb.gemm_nt(b_attn, 0, W, lo.out_w, b_res, 0, M, D, q_d, true, 1.0f);
            }
            {
                ClmResNormParams rnp { M, D, is_rms, has_bias, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:has_bias ? W : Z offset:has_bias ? lo.out_b : 0 atIndex:1];
                [e setBuffer:W offset:lo.ln2_w atIndex:2];
                [e setBuffer:(!is_rms) ? W : Z offset:(!is_rms) ? lo.ln2_b : 0 atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
            if (!m4.ready || ffn_epi < 0 || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.fc1_w, has_bias ? W : nil, has_bias ? lo.fc1_b : 0, has_bias != 0, b_mlp_out, 0, M, mlp_dim, D, ffn_epi)) {
                int fc1_n = is_gated ? (2 * mlp_dim) : mlp_dim;
                mb.gemm_nt(b_xnorm, 0, W, lo.fc1_w, b_mlp_in, 0, M, fc1_n, D, false);
                ClmActParams acp { M, mlp_dim, act_type, is_gated, has_bias };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_in offset:0 atIndex:0];
                [e setBuffer:has_bias ? W : Z offset:has_bias ? lo.fc1_b : 0 atIndex:1];
                [e setBuffer:b_mlp_out offset:0 atIndex:2];
                [e setBytes:&acp length:sizeof(acp) atIndex:3];
                mb.disp_threads_2d(p_ffn_act, mlp_dim / 4, M);
            }
            if (!m4.ready || !m4.encode(mb.cenc(), b_mlp_out, 0, W, lo.fc2_w, nil, 0, false, b_res, 0, M, D, mlp_dim, tfmetal::M4_EPI_RESIDUAL)) {
                mb.gemm_nt(b_mlp_out, 0, W, lo.fc2_w, b_res, 0, M, D, mlp_dim, true, 1.0f);
            }
            bool has_next = (l + 1 < num_layers);
            {
                int do_ln = (has_next || has_final_norm) ? 1 : 0;
                ClmResNormParams rnp { M, D, is_rms, has_bias, do_ln, ln_eps };
                NSUInteger lw = has_next ? layers[l + 1].ln1_w : final_ln_w;
                NSUInteger lb = has_next ? layers[l + 1].ln1_b : final_ln_b;
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0];
                [e setBuffer:has_bias ? W : Z offset:has_bias ? lo.fc2_b : 0 atIndex:1];
                [e setBuffer:do_ln ? W : Z offset:do_ln ? lw : 0 atIndex:2];
                [e setBuffer:(do_ln && !is_rms) ? W : Z offset:(do_ln && !is_rms) ? lb : 0 atIndex:3];
                [e setBuffer:b_xnorm offset:0 atIndex:4];
                [e setBytes:&rnp length:sizeof(rnp) atIndex:5];
                mb.disp_groups(p_res_norm, M, 1, 1, tfmetal::norm_threads(M, D));
            }
        }
    }

    void run_ttm_stack(int B, int S) {
        int M = B * S, D = d_model, tpg_d = (D >= 768) ? 256 : 128, tpg_s = (S >= 256) ? 256 : 64;
        int epi = m4_act_epi(false);
        id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
        for (int l = 0; l < num_layers; ++l) {
            const auto& lo = layers[l];
            {
                TsTransposeParams tp { B, S, D };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_tmp_a offset:0 atIndex:1];
                [e setBytes:&tp length:sizeof(tp) atIndex:2];
                [e setComputePipelineState:p_transpose];
                [e dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)S, (NSUInteger)B) threadsPerThreadgroup:MTLSizeMake(std::min(D, 16), std::min(S, 16), 1)];
            }
            {
                int wf32 = 0;
                ClmNormParams np { B * D, S, 0, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_tmp_a offset:0 atIndex:0]; [e setBuffer:W offset:lo.pm_ln_w atIndex:1];
                [e setBuffer:W offset:lo.pm_ln_b atIndex:2]; [e setBuffer:b_xnorm offset:0 atIndex:3];
                [e setBytes:&wf32 length:4 atIndex:4]; [e setBytes:&np length:sizeof(np) atIndex:5];
                mb.disp_groups(p_norm, B * D, 1, 1, tpg_s);
            }
            if (!m4.ready || epi < 0 || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.pm_fc1_w, W, lo.pm_fc1_b, true, b_mlp_in, 0, B * D, patch_mlp_dim, S, epi)) {
                mb.gemm_nt(b_xnorm, 0, W, lo.pm_fc1_w, b_mlp_in, 0, B * D, patch_mlp_dim, S, false);
                TsResActParams ap { B * D, patch_mlp_dim, act_type, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:W offset:lo.pm_fc1_b atIndex:1];
                [e setBytes:&ap length:sizeof(ap) atIndex:2];
                mb.disp_threads_2d(p_bias_act, patch_mlp_dim / 4, B * D);
            }
            if (!m4.ready || !m4.encode(mb.cenc(), b_mlp_in, 0, W, lo.pm_fc2_w, W, lo.pm_fc2_b, true, b_tmp_b, 0, B * D, S, patch_mlp_dim, tfmetal::M4_EPI_FLOAT)) {
                mb.gemm_nt(b_mlp_in, 0, W, lo.pm_fc2_w, b_tmp_b, 0, B * D, S, patch_mlp_dim, true);
                TsBiasResParams bp { B * D, S, 1, 0 };
                auto e = mb.cenc();
                [e setBuffer:b_tmp_b offset:0 atIndex:0]; [e setBuffer:b_tmp_b offset:0 atIndex:1];
                [e setBuffer:W offset:lo.pm_fc2_b atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                mb.disp_threads_2d(p_add_bias_res, S, B * D);
            }
            {
                TsTransposeParams tp { B, D, S };
                auto e = mb.cenc();
                [e setBuffer:b_tmp_b offset:0 atIndex:0]; [e setBuffer:b_tmp_a offset:0 atIndex:1];
                [e setBytes:&tp length:sizeof(tp) atIndex:2];
                [e setComputePipelineState:p_transpose];
                [e dispatchThreads:MTLSizeMake((NSUInteger)S, (NSUInteger)D, (NSUInteger)B) threadsPerThreadgroup:MTLSizeMake(std::min(S, 16), std::min(D, 16), 1)];
            }
            {
                TsBiasResParams bp { M, D, 0, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_tmp_a offset:0 atIndex:1];
                [e setBuffer:Z offset:0 atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                mb.disp_threads_2d(p_add_bias_res, D, M);
            }
            {
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, ln_eps };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:lo.ln2_w atIndex:1];
                [e setBuffer:W offset:lo.ln2_b atIndex:2]; [e setBuffer:b_xnorm offset:0 atIndex:3];
                [e setBytes:&wf32 length:4 atIndex:4]; [e setBytes:&np length:sizeof(np) atIndex:5];
                mb.disp_groups(p_norm, M, 1, 1, tpg_d);
            }
            if (!m4.ready || epi < 0 || !m4.encode(mb.cenc(), b_xnorm, 0, W, lo.fc1_w, W, lo.fc1_b, true, b_mlp_in, 0, M, mlp_dim, D, epi)) {
                mb.gemm_nt(b_xnorm, 0, W, lo.fc1_w, b_mlp_in, 0, M, mlp_dim, D, false);
                TsResActParams ap { M, mlp_dim, act_type, 1 };
                auto e = mb.cenc();
                [e setBuffer:b_mlp_in offset:0 atIndex:0]; [e setBuffer:W offset:lo.fc1_b atIndex:1];
                [e setBytes:&ap length:sizeof(ap) atIndex:2];
                mb.disp_threads_2d(p_bias_act, mlp_dim / 4, M);
            }
            if (!m4.ready || !m4.encode(mb.cenc(), b_mlp_in, 0, W, lo.fc2_w, W, lo.fc2_b, true, b_res, 0, M, D, mlp_dim, tfmetal::M4_EPI_RESIDUAL)) {
                mb.gemm_nt(b_mlp_in, 0, W, lo.fc2_w, b_res, 0, M, D, mlp_dim, true, 1.0f);
                TsBiasResParams bp { M, D, 1, 0 };
                auto e = mb.cenc();
                [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_res offset:0 atIndex:1];
                [e setBuffer:W offset:lo.fc2_b atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                mb.disp_threads_2d(p_add_bias_res, D, M);
            }
        }
        if (has_final_norm) {
            int wf32 = 1;
            ClmNormParams np { M, D, 0, 1, ln_eps };
            auto e = mb.cenc();
            [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:W offset:final_ln_w atIndex:1];
            [e setBuffer:W offset:final_ln_b atIndex:2]; [e setBuffer:b_xnorm offset:0 atIndex:3];
            [e setBytes:&wf32 length:4 atIndex:4]; [e setBytes:&np length:sizeof(np) atIndex:5];
            mb.disp_groups(p_norm, M, 1, 1, tpg_d);
        }
    }

    int forward_f32(const float* in_ptr, int B, int S, float* out_ptr, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, S)) return failed();
            int M = B * S, D = d_model;
            std::memcpy(b_in_f32.contents, in_ptr, (size_t)M * in_dim * 4);
            mb.begin_pass();
            id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
            {
                int tot = M * in_dim;
                auto e = mb.cenc();
                [e setBuffer:b_in_f32 offset:0 atIndex:0]; [e setBuffer:b_in_f16 offset:0 atIndex:1];
                [e setBytes:&tot length:4 atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, tot);
            }
            size_t out_bytes = 0;
            if (mode == MODE_TIMESFM) {
                if (!m4.ready || !m4.encode(mb.cenc(), b_in_f16, 0, W, in_h_w, W, in_h_b, true, b_tmp_a, 0, M, in_hidden_dim, in_dim, tfmetal::M4_EPI_SILU)) {
                    mb.gemm_nt(b_in_f16, 0, W, in_h_w, b_tmp_a, 0, M, in_hidden_dim, in_dim, false);
                    TsResActParams ap { M, in_hidden_dim, 0, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_tmp_a offset:0 atIndex:0]; [e setBuffer:W offset:in_h_b atIndex:1];
                    [e setBytes:&ap length:sizeof(ap) atIndex:2];
                    mb.disp_threads_2d(p_bias_act, in_hidden_dim / 4, M);
                }
                if (m4.ready &&
                    m4.encode(mb.cenc(), b_in_f16, 0, W, in_r_w, W, in_o_b, true, b_res, 0, M, D, in_dim, tfmetal::M4_EPI_FLOAT) &&
                    m4.encode(mb.cenc(), b_tmp_a, 0, W, in_o_w, nil, 0, false, b_res, 0, M, D, in_hidden_dim, tfmetal::M4_EPI_RESIDUAL)) {
                    // Fused in_r + in_o + in_o_b directly into b_res!
                } else {
                    mb.gemm_nt(b_tmp_a, 0, W, in_o_w, b_tmp_b, 0, M, D, in_hidden_dim, true);
                    mb.gemm_nt(b_in_f16, 0, W, in_r_w, b_res, 0, M, D, in_dim, true);
                    TsAddParams adp { M, D, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_tmp_b offset:0 atIndex:0]; [e setBuffer:b_res offset:0 atIndex:1];
                    [e setBuffer:W offset:in_o_b atIndex:2]; [e setBuffer:b_res offset:0 atIndex:3];
                    [e setBytes:&adp length:sizeof(adp) atIndex:4];
                    mb.disp_threads_2d(p_res_merge, D, M);
                }
                run_transformer_stack(B, S);
                if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, out_h_w, W, out_h_b, true, b_tmp_a, 0, M, out_hidden_dim, D, tfmetal::M4_EPI_SILU)) {
                    mb.gemm_nt(b_xnorm, 0, W, out_h_w, b_tmp_a, 0, M, out_hidden_dim, D, false);
                    TsResActParams ap { M, out_hidden_dim, 0, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_tmp_a offset:0 atIndex:0]; [e setBuffer:W offset:out_h_b atIndex:1];
                    [e setBytes:&ap length:sizeof(ap) atIndex:2];
                    mb.disp_threads_2d(p_bias_act, out_hidden_dim / 4, M);
                }
                if (m4.ready &&
                    m4.encode(mb.cenc(), b_xnorm, 0, W, out_r_w, W, out_o_b, true, b_out_pad, 0, M, out_dim_pad, D, tfmetal::M4_EPI_FLOAT) &&
                    m4.encode(mb.cenc(), b_tmp_a, 0, W, out_o_w, nil, 0, false, b_out_pad, 0, M, out_dim_pad, out_hidden_dim, tfmetal::M4_EPI_RESIDUAL)) {
                    // Fused out_r + out_o + out_o_b directly into b_out_pad!
                } else {
                    mb.gemm_nt(b_tmp_a, 0, W, out_o_w, b_tmp_b, 0, M, out_dim_pad, out_hidden_dim, true);
                    mb.gemm_nt(b_xnorm, 0, W, out_r_w, b_out_pad, 0, M, out_dim_pad, D, true);
                    TsAddParams adp { M, out_dim_pad, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_tmp_b offset:0 atIndex:0]; [e setBuffer:b_out_pad offset:0 atIndex:1];
                    [e setBuffer:W offset:out_o_b atIndex:2]; [e setBuffer:b_out_pad offset:0 atIndex:3];
                    [e setBytes:&adp length:sizeof(adp) atIndex:4];
                    mb.disp_threads_2d(p_res_merge, out_dim_pad, M);
                }
                {
                    TsSliceBiasParams sp { M, out_dim, out_dim_pad, 0 };
                    auto e = mb.cenc();
                    [e setBuffer:b_out_pad offset:0 atIndex:0]; [e setBuffer:Z offset:0 atIndex:1];
                    [e setBuffer:b_out offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                    mb.disp_threads_2d(p_slice_bias, out_dim, M);
                }
                out_bytes = (size_t)M * out_dim * 4;
            } else {
                if (!m4.ready || !m4.encode(mb.cenc(), b_in_f16, 0, W, in_o_w, W, in_o_b, true, b_res, 0, M, D, in_dim, tfmetal::M4_EPI_FLOAT)) {
                    mb.gemm_nt(b_in_f16, 0, W, in_o_w, b_res, 0, M, D, in_dim, true);
                    TsBiasResParams bp { M, D, 1, 0 };
                    auto e = mb.cenc();
                    [e setBuffer:b_res offset:0 atIndex:0]; [e setBuffer:b_res offset:0 atIndex:1];
                    [e setBuffer:W offset:in_o_b atIndex:2]; [e setBytes:&bp length:sizeof(bp) atIndex:3];
                    mb.disp_threads_2d(p_add_bias_res, D, M);
                }
                if (mode == MODE_TTM) run_ttm_stack(B, S);
                else run_transformer_stack(B, S);
                if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, out_o_w, nil, 0, false, b_out_pad, 0, B, out_dim_pad, S * D, tfmetal::M4_EPI_FLOAT)) {
                    mb.gemm_nt(b_xnorm, 0, W, out_o_w, b_out_pad, 0, B, out_dim_pad, S * D, true);
                }
                {
                    TsSliceBiasParams sp { B, out_dim, out_dim_pad, 1 };
                    auto e = mb.cenc();
                    [e setBuffer:b_out_pad offset:0 atIndex:0]; [e setBuffer:W offset:out_o_b atIndex:1];
                    [e setBuffer:b_out offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                    mb.disp_threads_2d(p_slice_bias, out_dim, B, 64, 1);
                }
                out_bytes = (size_t)B * out_dim * 4;
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_ptr, b_out.contents, out_bytes);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_tokens_i32(const int* ids, int B, int S, float* out_ptr, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, S)) return failed();
            int M = B * S, D = d_model;
            std::memcpy(b_in_ids.contents, ids, (size_t)M * 4);
            mb.begin_pass();
            id<MTLBuffer> W = mb.weights.buf, Z = mb.dummy;
            {
                TsEmbedParams ep { B, S, D, vocab_size };
                auto e = mb.cenc();
                [e setBuffer:b_in_ids offset:0 atIndex:0]; [e setBuffer:W offset:tok_emb atIndex:1];
                [e setBuffer:b_res offset:0 atIndex:2]; [e setBytes:&ep length:sizeof(ep) atIndex:3];
                mb.disp_threads_2d(p_tok_emb, D, M);
            }
            run_transformer_stack(B, S);
            if (!m4.ready || !m4.encode(mb.cenc(), b_xnorm, 0, W, out_o_w, nil, 0, false, b_out_pad, 0, M, out_dim_pad, D, tfmetal::M4_EPI_FLOAT)) {
                mb.gemm_nt(b_xnorm, 0, W, out_o_w, b_out_pad, 0, M, out_dim_pad, D, true);
            }
            {
                TsSliceBiasParams sp { M, out_dim, out_dim_pad, has_out_b ? 1 : 0 };
                auto e = mb.cenc();
                [e setBuffer:b_out_pad offset:0 atIndex:0];
                [e setBuffer:has_out_b ? W : Z offset:has_out_b ? out_o_b : 0 atIndex:1];
                [e setBuffer:b_out offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_threads_2d(p_slice_bias, out_dim, M);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_ptr, b_out.contents, (size_t)M * out_dim * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_ts_fm_last_error() { return g_last_error.c_str(); }
void tf_ts_fm_destroy(void* h) { if (h) delete static_cast<TsFmMetalEngine*>(h); }

void* tf_ts_fm_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new TsFmMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_ts_fm.metal", "ts_fm", "tf_ts_fm_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_causal_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->mode           = tfp90::j_int(c, "mode", 0);
        eng->d_model        = tfp90::j_int(c, "d_model", 512);
        eng->num_layers     = tfp90::j_int(c, "num_layers", 8);
        eng->num_heads      = tfp90::j_int(c, "num_heads", 8);
        eng->num_kv_heads   = tfp90::j_int(c, "num_kv_heads", eng->num_heads);
        eng->head_dim       = tfp90::j_int(c, "head_dim", eng->d_model / std::max(eng->num_heads, 1));
        eng->mlp_dim        = tfp90::j_int(c, "mlp_dim", eng->d_model * 4);
        eng->is_rms         = tfp90::j_int(c, "is_rms", 1);
        eng->is_gated       = tfp90::j_int(c, "is_gated", 1);
        eng->act_type       = tfp90::j_int(c, "act_type", 0);
        eng->has_bias       = tfp90::j_int(c, "has_bias", 0);
        eng->has_qk_norm    = tfp90::j_int(c, "has_qk_norm", 0);
        eng->has_rope       = tfp90::j_int(c, "has_rope", 1);
        eng->rope_theta     = tfp90::j_float(c, "rope_theta", 10000.0f);
        eng->ln_eps         = tfp90::j_float(c, "ln_eps", 1e-6f);
        eng->is_causal      = tfp90::j_int(c, "is_causal", 1);
        eng->in_dim         = tfp90::j_int(c, "in_dim", 64);
        eng->in_hidden_dim  = tfp90::j_int(c, "in_hidden_dim", eng->d_model);
        eng->out_hidden_dim = tfp90::j_int(c, "out_hidden_dim", eng->d_model);
        eng->out_dim        = tfp90::j_int(c, "out_dim", 128);
        eng->out_dim_pad    = tfp90::j_int(c, "out_dim_pad", eng->out_dim);
        eng->vocab_size     = tfp90::j_int(c, "vocab_size", 0);
        eng->patch_mlp_dim  = tfp90::j_int(c, "patch_mlp_dim", 128);
        eng->has_final_norm = tfp90::j_int(c, "has_final_norm", 1);

        auto& m = eng->mb;
        auto off_if = [&](int on, const std::string& k) { return on ? m.off(k) : m.off_opt(k); };
        if (eng->mode == MODE_KRONOS) {
            eng->tok_emb = m.off("tok_emb"); eng->out_o_w = m.off("out.o.w");
            eng->has_out_b = m.has_key("out.o.b"); eng->out_o_b = m.off_opt("out.o.b");
        } else if (eng->mode == MODE_TIMESFM) {
            eng->in_h_w = m.off("in.h.w"); eng->in_h_b = m.off("in.h.b");
            eng->in_o_w = m.off("in.o.w"); eng->in_o_b = m.off("in.o.b"); eng->in_r_w = m.off("in.r.w");
            eng->out_h_w = m.off("out.h.w"); eng->out_h_b = m.off("out.h.b");
            eng->out_o_w = m.off("out.o.w"); eng->out_o_b = m.off("out.o.b"); eng->out_r_w = m.off("out.r.w");
        } else {
            eng->in_o_w = m.off("in.o.w"); eng->in_o_b = m.off("in.o.b");
            eng->out_o_w = m.off("out.o.w"); eng->out_o_b = m.off("out.o.b");
        }
        eng->final_ln_w = off_if(eng->has_final_norm, "final_ln.w");
        eng->final_ln_b = off_if(eng->has_final_norm && !eng->is_rms, "final_ln.b");
        eng->layers.resize((size_t)eng->num_layers);
        for (int i = 0; i < eng->num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& lo = eng->layers[i];
            if (eng->mode == MODE_TTM) {
                lo.pm_ln_w = m.off(p + "pm.ln.w"); lo.pm_ln_b = m.off(p + "pm.ln.b");
                lo.pm_fc1_w = m.off(p + "pm.fc1.w"); lo.pm_fc1_b = m.off(p + "pm.fc1.b");
                lo.pm_fc2_w = m.off(p + "pm.fc2.w"); lo.pm_fc2_b = m.off(p + "pm.fc2.b");
                lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = m.off(p + "ln2.b");
                lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = m.off(p + "fc1.b");
                lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = m.off(p + "fc2.b");
            } else {
                lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = off_if(!eng->is_rms, p + "ln1.b");
                lo.qkv_w = m.off(p + "qkv.w"); lo.qkv_b = off_if(eng->has_bias, p + "qkv.b");
                lo.q_nw  = off_if(eng->has_qk_norm, p + "q_nw"); lo.k_nw = off_if(eng->has_qk_norm, p + "k_nw");
                lo.out_w = m.off(p + "out.w"); lo.out_b = off_if(eng->has_bias, p + "out.b");
                lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = off_if(!eng->is_rms, p + "ln2.b");
                lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = off_if(eng->has_bias, p + "fc1.b");
                lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = off_if(eng->has_bias, p + "fc2.b");
            }
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }

        eng->p_norm         = m.pso("clm_norm_f32_to_f16");
        eng->p_qkv_rope     = m.pso("clm_qkv_rope_scatter_f16");
        eng->p_gqa_attn     = m.pso("clm_gqa_attn_f16");
        eng->p_res_norm     = m.pso("clm_res_norm_f32_to_f16");
        eng->p_ffn_act      = m.pso("clm_ffn_act_f16");
        eng->p_bias_act     = m.pso("ts_bias_act_f16");
        eng->p_res_merge    = m.pso("ts_res_block_merge_f32");
        eng->p_f32_to_f16   = m.pso("ts_f32_to_f16");
        eng->p_tok_emb      = m.pso("ts_tok_embed_f32");
        eng->p_transpose    = m.pso("ts_transpose_f32");
        eng->p_add_bias_res = m.pso("ts_add_bias_res_f32");
        eng->p_slice_bias   = m.pso("ts_slice_bias_f32");
        eng->m4.init(eng->mb.ctx);
        return (void*)eng;
    }
}

int tf_ts_fm_forward_f32(void* h, const float* x, int B, int S, float* out, double* ms) {
    if (!h || !x || !out) return -1;
    return static_cast<TsFmMetalEngine*>(h)->forward_f32(x, B, S, out, ms);
}
int tf_ts_fm_forward_tokens_i32(void* h, const int* ids, int B, int S, float* out, double* ms) {
    if (!h || !ids || !out) return -1;
    return static_cast<TsFmMetalEngine*>(h)->forward_tokens_i32(ids, B, S, out, ms);
}
}
