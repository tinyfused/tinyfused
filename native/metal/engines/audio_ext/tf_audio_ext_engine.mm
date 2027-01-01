// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Extended Audio Engine (tf_audio_ext_engine.mm)
// Covers Package 13: ECAPA-TDNN, AST, MusicGen.

#import "tf_metal_p90_rt.h"

namespace {

struct CnnIm2ColParams  { int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct CnnLnParams      { int M, C, write_f32, write_f16; float eps; };
struct CnnGapParams     { int B, HW, C, write_f32, write_f16; };
struct CnnSeParams      { int B, HW, C, has_bias, gate_act, write_f32, write_f16; };
struct AudConv1dParams  { int B, T, C_in, C_out, K, pad, dil, act, has_bias; };
struct AudAspParams     { int B, T, C; };
struct AudSliceParams   { int M, C_src, off_src, C_dst, off_dst, C_sub, add_to_dst; };
struct AudAstPrepParams { int B, N_p, D, has_bias; };
struct AudAstPoolParams { int B, S, D; };
struct AudMgEmbParams   { int B, K, V, D, step, has_pos; };
struct AudQkvParams     { int B, S, H, Dh, max_S, step_off, has_bias; };
struct AudMhaParams     { int B, Sq, Sk, max_Sk, step_off, H, Dh, is_causal; float scale; };
struct AudArgmaxParams  { int B, K, V, V_pad, step, max_steps; };
struct AudBiasLnParams  { int M, D, write_f32, write_f16; float eps; };
struct AudBiasGeluParams{ int M, N, stride, do_gelu; };
struct AudAstInParams   { int B, H, W, in_is_f16, transpose_tf; };

constexpr int MODE_ECAPA = 0, MODE_AST = 1;

struct EcapaBlockOffs {
    int dil = 2;
    NSUInteger t1_w = 0, t1_b = 0, t2_w = 0, t2_b = 0, se1_w = 0, se1_b = 0, se2_w = 0, se2_b = 0;
    std::vector<NSUInteger> r2_w, r2_b;
};
struct AudTfLayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
    NSUInteger ln_xa_w = 0, ln_xa_b = 0, xa_q = 0, xa_k = 0, xa_v = 0, xa_o = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

static thread_local std::string g_last_error;

struct AudioExtMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    ~AudioExtMetalEngine() { m4.destroy(); }
    int mode = MODE_ECAPA, n_mels = 80, channels = 512, scale = 8, se_channels = 128;
    int mfa_channels = 1536, asp_channels = 128, emb_dim = 192, emb_dim_pad = 192;
    std::vector<int> block_dils;
    int d_model = 768, num_layers = 12, num_heads = 12, mlp_dim = 3072;
    float ln_eps = 1e-6f;
    int patch_h = 16, patch_w = 16, stride_h = 10, stride_w = 10, num_classes = 527, num_classes_pad = 528;
    int has_head = 1, has_head_ln = 0;
    int num_codebooks = 4, codec_vocab = 2048, codec_vocab_pad = 2048, ctx_dim = 768;

    NSUInteger stem_w = 0, stem_b = 0, mfa_w = 0, mfa_b = 0, asp1_w = 0, asp1_b = 0, asp2_w = 0, asp2_b = 0, fc_w = 0, fc_b = 0;
    std::vector<EcapaBlockOffs> ecapa_blocks;
    NSUInteger patch_w_off = 0, patch_b = 0, cls_tok = 0, dist_tok = 0, pos_emb = 0;
    NSUInteger mg_emb = 0, mg_pos = 0, mg_heads = 0, fin_ln_w = 0, fin_ln_b = 0;
    NSUInteger head_ln_w = 0, head_ln_b = 0, head_w = 0, head_b = 0;
    std::vector<AudTfLayerOffs> tf_layers;

    id<MTLComputePipelineState> p_bias_act_res, p_f32_to_f16, p_ln, p_gap, p_se_scale;
    id<MTLComputePipelineState> p_conv1d, p_asp, p_slice, p_ast_prep, p_ast_pool, p_ast_pool_f32, p_ast_in;
    id<MTLComputePipelineState> p_mg_emb, p_split_qkv, p_mha, p_mg_argmax;
    id<MTLComputePipelineState> p_res_bias_ln, p_bias_gelu_f16;

    id<MTLBuffer> b_in = nil, b_a = nil, b_b = nil, b_c = nil, b_mfa = nil;
    id<MTLBuffer> b_r2_in = nil, b_r2_out = nil, b_col = nil, b_tmp = nil, b_se_a = nil, b_se_b = nil;
    id<MTLBuffer> b_qkv = nil, b_q = nil, b_k = nil, b_v = nil, b_ao = nil, b_ctx = nil, b_ctx_f32 = nil;
    id<MTLBuffer> b_xk = nil, b_xv = nil, b_codes = nil, b_hist = nil, b_out = nil;
    id<MTLBuffer> b_ast_raw = nil, b_ast_pool = nil, b_ast_out_f16 = nil;
    size_t cap_act = 0, cap_kv = 0, cap_codes = 0, cap_hist = 0;
    int cap_ast_B = 0, cap_ast_HW = 0, cap_ast_Mpad = 0;

    id<MTLBuffer> alloc_priv(size_t bytes) { return mb.alloc_private(bytes); }

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_act = cap_kv = cap_codes = cap_hist = 0;
        cap_ast_B = cap_ast_HW = cap_ast_Mpad = 0;
        mb.drop({ &b_in, &b_a, &b_b, &b_c, &b_mfa, &b_r2_in, &b_r2_out, &b_col, &b_tmp, &b_se_a, &b_se_b, &b_qkv, &b_q, &b_k, &b_v,
                  &b_ao, &b_ctx, &b_ctx_f32, &b_xk, &b_xv, &b_codes, &b_hist, &b_out, &b_ast_raw, &b_ast_pool, &b_ast_out_f16 });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_ast_bufs(int B, int H, int W, int Np, int M_pad, bool need_qkv_split) {
        int D = d_model;
        int HW = H * W;
        if (cap_ast_B < B || cap_ast_HW < HW || cap_ast_Mpad < M_pad) {
            cap_ast_B = std::max(cap_ast_B, B);
            cap_ast_HW = std::max(cap_ast_HW, HW);
            cap_ast_Mpad = std::max(cap_ast_Mpad, M_pad);
            size_t in_bytes = (size_t)cap_ast_B * cap_ast_HW * 4;
            size_t md_f32 = (size_t)cap_ast_Mpad * D * 4;
            size_t md_f16 = (size_t)cap_ast_Mpad * D * 2;
            size_t col_bytes = std::max(
                (size_t)cap_ast_B * std::max(Np, 1) * patch_h * patch_w * 2,
                md_f16);
            size_t tmp_bytes = std::max(
                (size_t)cap_ast_Mpad * std::max(D * 4, mlp_dim * 2),
                (size_t)cap_ast_B * std::max(num_classes_pad, D) * 4);
            b_ast_raw = mb.alloc(in_bytes);
            b_in = alloc_priv(in_bytes);
            b_a = alloc_priv(md_f16);
            b_b = alloc_priv(md_f32);
            b_c = mb.alloc(md_f32);
            b_col = alloc_priv(col_bytes);
            b_tmp = alloc_priv(tmp_bytes);
            b_qkv = alloc_priv((size_t)cap_ast_Mpad * 3 * D * 2);
            b_ao = alloc_priv(md_f16);
            b_ast_pool = mb.alloc((size_t)cap_ast_B * D * 4);
            b_out = mb.alloc((size_t)cap_ast_B * std::max(num_classes, D) * 4);
            b_ast_out_f16 = mb.alloc(std::max((size_t)cap_ast_Mpad * D * 2,
                                              (size_t)cap_ast_B * std::max(num_classes, D) * 2));
        }
        if (need_qkv_split && cap_kv < (size_t)M_pad * D * 2) {
            cap_kv = (size_t)M_pad * D * 2;
            b_q = alloc_priv(cap_kv);
            b_k = alloc_priv(cap_kv);
            b_v = alloc_priv(cap_kv);
        }
        return mb.has_room(g_last_error);
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(size_t act_bytes, size_t kv_bytes, size_t code_bytes = 65536, size_t hist_bytes = 262144) {
        if (cap_act < act_bytes) {
            cap_act = act_bytes;
            b_in = mb.alloc(act_bytes); b_a = mb.alloc(act_bytes); b_b = mb.alloc(act_bytes);
            b_c = mb.alloc(act_bytes); b_mfa = mb.alloc(act_bytes * 4);
            b_r2_in = mb.alloc(act_bytes); b_r2_out = mb.alloc(act_bytes);
            b_col = mb.alloc(act_bytes * 4); b_tmp = mb.alloc(act_bytes * 4);
            b_se_a = mb.alloc(act_bytes); b_se_b = mb.alloc(act_bytes);
            b_qkv = mb.alloc(act_bytes * 3); b_q = mb.alloc(act_bytes); b_ao = mb.alloc(act_bytes);
            b_ctx = mb.alloc(act_bytes); b_ctx_f32 = mb.alloc(act_bytes * 2);
            b_out = mb.alloc(act_bytes * 2);
        }
        mb.ensure_buf(b_codes, cap_codes, code_bytes);
        mb.ensure_buf(b_hist, cap_hist, hist_bytes);
        if (cap_kv < kv_bytes) {
            cap_kv = kv_bytes;
            b_k = mb.alloc(kv_bytes); b_v = mb.alloc(kv_bytes);
            b_xk = mb.alloc(kv_bytes); b_xv = mb.alloc(kv_bytes);
        }
        return mb.has_room(g_last_error);
    }

    int forward_ecapa(const float* mel_ntc, int B, int T, float* out_emb, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int C = channels, M = B * T, S_r2 = scale, C_sub = C / S_r2;
            size_t need = (size_t)M * std::max({C, mfa_channels, 2 * mfa_channels}) * 4;
            if (!ensure_bufs(need, 4096)) return failed();
            id<MTLBuffer> Wt = mb.weights.buf;
            std::memcpy([b_in contents], mel_ntc, (size_t)M * n_mels * 4);

            mb.begin_pass();
            {
                AudConv1dParams cp { B, T, n_mels, C, 5, 2, 1, 1, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_in offset:0 atIndex:0]; [e setBuffer:Wt offset:stem_w atIndex:1];
                [e setBuffer:Wt offset:stem_b atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                [e setBytes:&cp length:sizeof(cp) atIndex:4];
                mb.disp_threads_2d(p_conv1d, C, M);
            }
            int n_blks = (int)ecapa_blocks.size(), mfa_in_c = n_blks * C;
            for (int bi = 0; bi < n_blks; ++bi) {
                const auto& blk = ecapa_blocks[bi];
                int n_el = M * C;
                {
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                    [e setBytes:&n_el length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n_el);
                }
                mb.gemm_nt(b_col, 0, Wt, blk.t1_w, b_tmp, 0, M, C, C, true);
                {
                    CnnBiasActParams bp { M, C, C, 1, 0, 0, 1, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.t1_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_b offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, C, M);
                    AudSliceParams s0 { M, C, 0, C, 0, C_sub, 0 };
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:b_c offset:0 atIndex:1];
                    [e setBytes:&s0 length:sizeof(s0) atIndex:2];
                    mb.disp_threads_2d(p_slice, C_sub, M);
                    for (int si = 1; si < S_r2; ++si) {
                        int off_c = si * C_sub;
                        AudSliceParams sc1 { M, C, off_c, C_sub, 0, C_sub, 0 };
                        [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:b_r2_in offset:0 atIndex:1];
                        [e setBytes:&sc1 length:sizeof(sc1) atIndex:2];
                        mb.disp_threads_2d(p_slice, C_sub, M);
                        if (si > 1) {
                            AudSliceParams sc2 { M, C_sub, 0, C_sub, 0, C_sub, 1 };
                            [e setBuffer:b_r2_out offset:0 atIndex:0]; [e setBuffer:b_r2_in offset:0 atIndex:1];
                            [e setBytes:&sc2 length:sizeof(sc2) atIndex:2];
                            mb.disp_threads_2d(p_slice, C_sub, M);
                        }
                        AudConv1dParams cp { B, T, C_sub, C_sub, 3, blk.dil, blk.dil, 1, 1 };
                        [e setBuffer:b_r2_in offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.r2_w[si - 1] atIndex:1];
                        [e setBuffer:Wt offset:blk.r2_b[si - 1] atIndex:2]; [e setBuffer:b_r2_out offset:0 atIndex:3];
                        [e setBytes:&cp length:sizeof(cp) atIndex:4];
                        mb.disp_threads_2d(p_conv1d, C_sub, M);
                        AudSliceParams sc3 { M, C_sub, 0, C, off_c, C_sub, 0 };
                        [e setBuffer:b_r2_out offset:0 atIndex:0]; [e setBuffer:b_c offset:0 atIndex:1];
                        [e setBytes:&sc3 length:sizeof(sc3) atIndex:2];
                        mb.disp_threads_2d(p_slice, C_sub, M);
                    }
                    [e setBuffer:b_c offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                    [e setBytes:&n_el length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n_el);
                }
                mb.gemm_nt(b_col, 0, Wt, blk.t2_w, b_tmp, 0, M, C, C, true);
                {
                    CnnBiasActParams bp { M, C, C, 1, 0, 0, 1, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.t2_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_b offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, C, M);
                    CnnGapParams gp { B, T, C, 0, 1 };
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                    [e setBuffer:b_se_a offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
                    mb.disp_threads_2d(p_gap, C, B, 64, 1);
                }
                mb.gemm_nt(b_se_a, 0, Wt, blk.se1_w, b_se_b, 0, B, se_channels, C, true);
                {
                    CnnBiasActParams bp { B, se_channels, se_channels, 1, 0, 0, 1, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_se_b offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.se1_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_se_a offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, se_channels, B);
                }
                mb.gemm_nt(b_se_a, 0, Wt, blk.se2_w, b_se_b, 0, B, C, se_channels, true);
                {
                    CnnSeParams sp { B, T, C, 1, 7, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:b_se_b offset:0 atIndex:1];
                    [e setBuffer:Wt offset:blk.se2_b atIndex:2]; [e setBuffer:b_c offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&sp length:sizeof(sp) atIndex:5];
                    mb.disp_threads_2d(p_se_scale, C, M);
                    CnnBiasActParams rp { M, C, C, 0, 0, 1, 0, 1, 0 };
                    [e setBuffer:b_c offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                    [e setBuffer:b_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&rp length:sizeof(rp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, C, M);
                    AudSliceParams ms { M, C, 0, mfa_in_c, bi * C, C, 0 };
                    [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:b_mfa offset:0 atIndex:1];
                    [e setBytes:&ms length:sizeof(ms) atIndex:2];
                    mb.disp_threads_2d(p_slice, C, M);
                }
            }
            int MC = mfa_channels;
            {
                int n = M * mfa_in_c;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_mfa offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&n length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, n);
            }
            mb.gemm_nt(b_col, 0, Wt, mfa_w, b_tmp, 0, M, MC, mfa_in_c, true);
            {
                CnnBiasActParams bp { M, MC, MC, 1, 0, 0, 1, 1, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:mfa_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_a offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, MC, M);
            }
            mb.gemm_nt(b_col, 0, Wt, asp1_w, b_tmp, 0, M, asp_channels, MC, true);
            {
                CnnBiasActParams bp { M, asp_channels, asp_channels, 1, 0, 0, 1, 0, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:asp1_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, asp_channels, M);
            }
            mb.gemm_nt(b_col, 0, Wt, asp2_w, b_tmp, 0, M, MC, asp_channels, true);
            {
                CnnBiasActParams bp { M, MC, MC, 1, 0, 0, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:asp2_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_b offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, MC, M);
                AudAspParams ap { B, T, MC };
                [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:b_b offset:0 atIndex:1];
                [e setBuffer:b_c offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                mb.disp_threads_2d(p_asp, MC, B, 64, 1);
                int n2 = B * 2 * MC;
                [e setBuffer:b_c offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&n2 length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, n2);
            }
            mb.gemm_nt(b_col, 0, Wt, fc_w, b_tmp, 0, B, emb_dim_pad, 2 * MC, true);
            {
                CnnBiasActParams bp { B, emb_dim, emb_dim_pad, 1, 0, 0, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:fc_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_out offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, emb_dim, B);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_emb, [b_out contents], (size_t)B * emb_dim * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_ast_ex(
        const void* spec_in, int B, int H, int W,
        int in_is_f16, int transpose_tf, int return_backbone, int out_is_f16,
        void* out_main, void* out_pool, double* out_ms)
    {
        @autoreleasepool {
            if (!return_backbone && !has_head) {
                g_last_error = "AST checkpoint has no classification head";
                return -1;
            }
            auto t0 = std::chrono::steady_clock::now();
            int Ho = (H - patch_h) / stride_h + 1, Wo = (W - patch_w) / stride_w + 1;
            int Np = Ho * Wo, S = Np + 2, M = B * S, M_pad = ((M + 15) / 16) * 16, D = d_model, Hd = D / num_heads;
            float sc = 1.0f / std::sqrt((float)Hd);
            int tpg = (D >= 512) ? 256 : 128;
            const auto tp = tfp90::TiledAttnParams::packed(B, S, num_heads, Hd, sc, true);
            const bool need_qkv_split = !mb.takes_attn(Hd, tp);
            if (!ensure_ast_bufs(B, H, W, Np, M_pad, need_qkv_split)) return failed();
            id<MTLBuffer> Wt = mb.weights.buf;
            size_t in_bytes = (size_t)B * H * W * (in_is_f16 ? 2 : 4);
            std::memcpy([b_ast_raw contents], spec_in, in_bytes);
            bool use_res_f16 = false;
            id<MTLBuffer> res_buf = b_b;
            id<MTLComputePipelineState> p_ln_res = p_res_bias_ln;

            mb.begin_pass();
            {
                id<MTLComputeCommandEncoder> e = mb.cenc();
                AudAstInParams inp { B, H, W, in_is_f16, transpose_tf };
                [e setBuffer:b_ast_raw offset:0 atIndex:0];
                [e setBuffer:b_in offset:0 atIndex:1];
                [e setBytes:&inp length:sizeof(inp) atIndex:2];
                mb.disp_threads_2d(p_ast_in, W, B * H);

                int K = patch_h * patch_w, Mp = B * Np;
                CnnIm2ColParams ip { B, H, W, 1, Ho, Wo, patch_h, patch_w, stride_h, stride_w, 0, 0, 1, 1 };
                [e setBuffer:b_in offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&ip length:sizeof(ip) atIndex:2];
                mb.disp_im2col(K, Mp, 1);
                if (!m4.ready || !m4.encode(mb.cenc(), b_col, 0, Wt, patch_w_off, nil, 0, false, b_tmp, 0, Mp, D, K, tfmetal::M4_EPI_FLOAT)) {
                    mb.gemm_nt(b_col, 0, Wt, patch_w_off, b_tmp, 0, Mp, D, K, true);
                }
                e = mb.cenc();
                AudAstPrepParams pp { B, Np, D, 1 };
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:patch_b atIndex:1];
                [e setBuffer:Wt offset:cls_tok atIndex:2]; [e setBuffer:Wt offset:dist_tok atIndex:3];
                [e setBuffer:Wt offset:pos_emb atIndex:4]; [e setBuffer:b_b offset:0 atIndex:5];
                [e setBuffer:b_a offset:0 atIndex:6]; [e setBytes:&pp length:sizeof(pp) atIndex:7];
                mb.disp_threads_2d(p_ast_prep, D, M);
                if (num_layers > 0) {
                    CnnLnParams lp { M, D, 0, 1, ln_eps };
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:Wt offset:tf_layers[0].ln1_w atIndex:1];
                    [e setBuffer:Wt offset:tf_layers[0].ln1_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M, 1, 1, tpg);
                }
            }
            for (int l = 0; l < num_layers; ++l) {
                const auto& lo = tf_layers[l];
                if (!m4.ready || !m4.encode(mb.cenc(), b_col, 0, Wt, lo.qkv_w, nil, 0, false, b_qkv, 0, M, 3 * D, D, tfmetal::M4_EPI_STORE)) {
                    mb.gemm_nt(b_col, 0, Wt, lo.qkv_w, b_qkv, 0, M_pad, 3 * D, D, false);
                }
                if (!mb.tiled_attn(Hd, tp, {b_qkv}, {b_qkv, (NSUInteger)D * 2}, {b_qkv, (NSUInteger)D * 4}, {b_ao}, {}, {}, {Wt, lo.qkv_b})) {
                    AudQkvParams qp { B, S, num_heads, Hd, S, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.qkv_b atIndex:1];
                    [e setBuffer:b_q offset:0 atIndex:2]; [e setBuffer:b_k offset:0 atIndex:3];
                    [e setBuffer:b_v offset:0 atIndex:4]; [e setBytes:&qp length:sizeof(qp) atIndex:5];
                    mb.disp_threads_2d(p_split_qkv, D, M);
                    AudMhaParams mp { B, S, S, S, 0, num_heads, Hd, 0, sc };
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                    [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&mp length:sizeof(mp) atIndex:4];
                    mb.disp_groups(p_mha, S, num_heads, B, 32);
                }
                const int res_epi = use_res_f16 ? tfmetal::M4_EPI_RESIDUAL_F16 : tfmetal::M4_EPI_RESIDUAL;
                if (!m4.ready || !m4.encode(mb.cenc(), b_ao, 0, Wt, lo.out_w, nil, 0, false, res_buf, 0, M, D, D, res_epi)) {
                    mb.gemm_nt(b_ao, 0, Wt, lo.out_w, res_buf, 0, M_pad, D, D, !use_res_f16, 1.0f);
                }
                {
                    AudBiasLnParams blp { M, D, 0, 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:res_buf offset:0 atIndex:0];
                    [e setBuffer:Wt offset:lo.out_b atIndex:1];
                    [e setBuffer:Wt offset:lo.ln2_w atIndex:2]; [e setBuffer:Wt offset:lo.ln2_b atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                    [e setBytes:&blp length:sizeof(blp) atIndex:6];
                    mb.disp_groups(p_ln_res, M, 1, 1, tpg);
                }
                if (!m4.ready || !m4.encode(mb.cenc(), b_col, 0, Wt, lo.fc1_w, Wt, lo.fc1_b, true, b_tmp, 0, M, mlp_dim, D, tfmetal::M4_EPI_GELU_EXACT)) {
                    mb.gemm_nt(b_col, 0, Wt, lo.fc1_w, b_tmp, 0, M_pad, mlp_dim, D, false);
                    AudBiasGeluParams gp { M, mlp_dim, mlp_dim, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.fc1_b atIndex:1];
                    [e setBytes:&gp length:sizeof(gp) atIndex:2];
                    int gx = ((mlp_dim & 3) == 0) ? (mlp_dim >> 2) : mlp_dim;
                    mb.disp_threads_2d(p_bias_gelu_f16, gx, M);
                }
                if (!m4.ready || !m4.encode(mb.cenc(), b_tmp, 0, Wt, lo.fc2_w, nil, 0, false, res_buf, 0, M, D, mlp_dim, res_epi)) {
                    mb.gemm_nt(b_tmp, 0, Wt, lo.fc2_w, res_buf, 0, M_pad, D, mlp_dim, !use_res_f16, 1.0f);
                }
                {
                    bool last = (l + 1 == num_layers);
                    AudBiasLnParams blp { M, D, last ? 1 : 0, last ? 0 : 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:res_buf offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.fc2_b atIndex:1];
                    [e setBuffer:Wt offset:(last ? fin_ln_w : tf_layers[l + 1].ln1_w) atIndex:2];
                    [e setBuffer:Wt offset:(last ? fin_ln_b : tf_layers[l + 1].ln1_b) atIndex:3];
                    [e setBuffer:(last ? b_c : mb.dummy) offset:0 atIndex:4];
                    [e setBuffer:(last ? mb.dummy : b_col) offset:0 atIndex:5];
                    [e setBytes:&blp length:sizeof(blp) atIndex:6];
                    mb.disp_groups(p_ln_res, M, 1, 1, tpg);
                }
            }
            {
                id<MTLComputeCommandEncoder> e = mb.cenc();
                if (num_layers == 0) {
                    CnnLnParams lp { M, D, 1, 0, ln_eps };
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:Wt offset:fin_ln_w atIndex:1];
                    [e setBuffer:Wt offset:fin_ln_b atIndex:2]; [e setBuffer:b_c offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M, 1, 1, tpg);
                }
                AudAstPoolParams pp { B, S, D };
                [e setBuffer:b_c offset:0 atIndex:0];
                [e setBuffer:b_ast_pool offset:0 atIndex:1];
                [e setBuffer:b_col offset:0 atIndex:2];
                [e setBytes:&pp length:sizeof(pp) atIndex:3];
                mb.disp_threads_2d(p_ast_pool_f32, D, B, 64, 1);
            }
            if (return_backbone) {
                if (out_is_f16) {
                    int n_lhs = M * D;
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_c offset:0 atIndex:0];
                    [e setBuffer:b_ast_out_f16 offset:0 atIndex:1];
                    [e setBytes:&n_lhs length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n_lhs);
                }
                if (!mb.finish_pass(g_last_error)) return failed();
                if (out_is_f16) {
                    std::memcpy(out_main, [b_ast_out_f16 contents], (size_t)M * D * 2);
                    if (out_pool) {
                        const float* pf = static_cast<const float*>([b_ast_pool contents]);
                        uint16_t* pd = static_cast<uint16_t*>(out_pool);
                        for (int i = 0; i < B * D; ++i) {
                            __fp16 h = (__fp16)pf[i];
                            std::memcpy(pd + i, &h, 2);
                        }
                    }
                } else {
                    std::memcpy(out_main, [b_c contents], (size_t)M * D * 4);
                    if (out_pool) std::memcpy(out_pool, [b_ast_pool contents], (size_t)B * D * 4);
                }
            } else {
                if (has_head_ln) {
                    CnnLnParams lp { B, D, 0, 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_ast_pool offset:0 atIndex:0];
                    [e setBuffer:Wt offset:head_ln_w atIndex:1];
                    [e setBuffer:Wt offset:head_ln_b atIndex:2];
                    [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4];
                    [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, B, 1, 1, tpg);
                }
                mb.gemm_nt(b_col, 0, Wt, head_w, b_tmp, 0, B, num_classes_pad, D, true);
                {
                    CnnBiasActParams bp { B, num_classes, num_classes_pad, 1, 0, 0, 0, out_is_f16 ? 0 : 1, out_is_f16 ? 1 : 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:head_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_out offset:0 atIndex:4]; [e setBuffer:b_ast_out_f16 offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, num_classes, B);
                }
                if (!mb.finish_pass(g_last_error)) return failed();
                if (out_is_f16) {
                    std::memcpy(out_main, [b_ast_out_f16 contents], (size_t)B * num_classes * 2);
                } else {
                    std::memcpy(out_main, [b_out contents], (size_t)B * num_classes * 4);
                }
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_ast(const float* spec_hw1, int B, int H, int W, float* out_logits, double* out_ms) {
        return forward_ast_ex(spec_hw1, B, H, W, 0, 0, 0, 0, out_logits, nullptr, out_ms);
    }

    int generate_musicgen(const int* init_codes, const float* text_ctx, int B, int S_ctx, int max_steps,
                          int* out_codes, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int D = d_model, K = num_codebooks, Hd = D / num_heads;
            float sc = 1.0f / std::sqrt((float)Hd);
            int tpg = (D >= 512) ? 256 : 128;
            int max_S = max_steps + 2;
            size_t act_b = (size_t)B * std::max({S_ctx * ctx_dim, mlp_dim, K * codec_vocab_pad, D}) * 4;
            size_t kv_b = (size_t)num_layers * B * std::max(max_S, S_ctx) * D * 2;
            if (!ensure_bufs(act_b, kv_b, std::max<size_t>(65536, (size_t)B * K * 4), std::max<size_t>(262144, (size_t)B * max_steps * K * 4))) return failed();
            id<MTLBuffer> Wt = mb.weights.buf;
            std::memcpy([b_codes contents], init_codes, (size_t)B * K * 4);
            int nt = B * S_ctx * ctx_dim;
            std::memcpy([b_ctx_f32 contents], text_ctx, (size_t)nt * 4);

            mb.begin_pass();
            {
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_ctx_f32 offset:0 atIndex:0]; [e setBuffer:b_ctx offset:0 atIndex:1];
                [e setBytes:&nt length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, nt);
            }
            NSUInteger xkv_bytes = (NSUInteger)B * S_ctx * D * 2;
            for (int l = 0; l < num_layers; ++l) {
                mb.gemm_nt(b_ctx, 0, Wt, tf_layers[l].xa_k, b_xk, (NSUInteger)l * xkv_bytes, B * S_ctx, D, ctx_dim, false);
                mb.gemm_nt(b_ctx, 0, Wt, tf_layers[l].xa_v, b_xv, (NSUInteger)l * xkv_bytes, B * S_ctx, D, ctx_dim, false);
            }
            NSUInteger skv_bytes = (NSUInteger)B * max_S * D * 2;
            int K_Vpad = K * codec_vocab_pad;
            for (int step = 0; step < max_steps; ++step) {
                {
                    AudMgEmbParams ep { B, K, codec_vocab, D, step, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_codes offset:0 atIndex:0]; [e setBuffer:Wt offset:mg_emb atIndex:1];
                    [e setBuffer:Wt offset:mg_pos atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                    [e setBytes:&ep length:sizeof(ep) atIndex:4];
                    mb.disp_threads_2d(p_mg_emb, D, B, 64, 1);
                }
                for (int l = 0; l < num_layers; ++l) {
                    const auto& lo = tf_layers[l];
                    auto do_ln = [&](NSUInteger lw, NSUInteger lb) {
                        CnnLnParams lp { B, D, 0, 1, ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:lw atIndex:1];
                        [e setBuffer:Wt offset:lb atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, B, 1, 1, tpg);
                    };
                    auto add_res = [&]() {
                        CnnBiasActParams rp { B, D, D, 0, 0, 1, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                        [e setBuffer:b_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&rp length:sizeof(rp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, D, B);
                    };
                    do_ln(lo.ln1_w, lo.ln1_b);
                    mb.gemm_nt(b_col, 0, Wt, lo.qkv_w, b_qkv, 0, B, 3 * D, D, false);
                    {
                        AudQkvParams qp { B, 1, num_heads, Hd, max_S, step, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                        [e setBuffer:b_q offset:0 atIndex:2];
                        [e setBuffer:b_k offset:(NSUInteger)l * skv_bytes atIndex:3];
                        [e setBuffer:b_v offset:(NSUInteger)l * skv_bytes atIndex:4];
                        [e setBytes:&qp length:sizeof(qp) atIndex:5];
                        mb.disp_threads_2d(p_split_qkv, D, B);
                        AudMhaParams mp { B, 1, step + 1, max_S, step, num_heads, Hd, 1, sc };
                        [e setBuffer:b_q offset:0 atIndex:0];
                        [e setBuffer:b_k offset:(NSUInteger)l * skv_bytes atIndex:1];
                        [e setBuffer:b_v offset:(NSUInteger)l * skv_bytes atIndex:2];
                        [e setBuffer:b_ao offset:0 atIndex:3]; [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, 1, num_heads, B, 32);
                    }
                    mb.gemm_nt(b_ao, 0, Wt, lo.out_w, b_tmp, 0, B, D, D, true);
                    add_res();
                    // Cross-Attention
                    do_ln(lo.ln_xa_w, lo.ln_xa_b);
                    mb.gemm_nt(b_col, 0, Wt, lo.xa_q, b_q, 0, B, D, D, false);
                    {
                        AudMhaParams mp { B, 1, S_ctx, S_ctx, 0, num_heads, Hd, 0, sc };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_q offset:0 atIndex:0];
                        [e setBuffer:b_xk offset:(NSUInteger)l * xkv_bytes atIndex:1];
                        [e setBuffer:b_xv offset:(NSUInteger)l * xkv_bytes atIndex:2];
                        [e setBuffer:b_ao offset:0 atIndex:3]; [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, 1, num_heads, B, 32);
                    }
                    mb.gemm_nt(b_ao, 0, Wt, lo.xa_o, b_tmp, 0, B, D, D, true);
                    add_res();
                    // GELU FFN
                    do_ln(lo.ln2_w, lo.ln2_b);
                    mb.gemm_nt(b_col, 0, Wt, lo.fc1_w, b_tmp, 0, B, mlp_dim, D, true);
                    {
                        CnnBiasActParams bp { B, mlp_dim, mlp_dim, 0, 0, 0, 3, 0, 1 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, mlp_dim, B);
                    }
                    mb.gemm_nt(b_col, 0, Wt, lo.fc2_w, b_tmp, 0, B, D, mlp_dim, true);
                    add_res();
                }
                {
                    CnnLnParams lp { B, D, 0, 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:fin_ln_w atIndex:1];
                    [e setBuffer:Wt offset:fin_ln_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, B, 1, 1, tpg);
                }
                mb.gemm_nt(b_col, 0, Wt, mg_heads, b_tmp, 0, B, K_Vpad, D, true);
                {
                    AudArgmaxParams ap { B, K, codec_vocab, codec_vocab_pad, step, max_steps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:b_codes offset:0 atIndex:1];
                    [e setBuffer:b_hist offset:0 atIndex:2]; [e setBytes:&ap length:sizeof(ap) atIndex:3];
                    mb.disp_groups(p_mg_argmax, B * K, 1, 1, 256);
                }
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_codes, [b_hist contents], (size_t)B * max_steps * K * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_audio_ext_last_error() { return g_last_error.c_str(); }
void tf_audio_ext_destroy(void* h) { if (h) delete static_cast<AudioExtMetalEngine*>(h); }

void* tf_audio_ext_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new AudioExtMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_audio_ext.metal", "audio_ext", "tf_audio_ext_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_cnn_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->mode            = tfp90::j_int(c, "mode", 0);
        eng->n_mels          = tfp90::j_int(c, "n_mels", 80);
        eng->channels        = tfp90::j_int(c, "channels", 512);
        eng->scale           = tfp90::j_int(c, "scale", 8);
        eng->se_channels     = tfp90::j_int(c, "se_channels", 128);
        eng->mfa_channels    = tfp90::j_int(c, "mfa_channels", 1536);
        eng->asp_channels    = tfp90::j_int(c, "asp_channels", 128);
        eng->emb_dim         = tfp90::j_int(c, "emb_dim", 192);
        eng->emb_dim_pad     = tfp90::j_int(c, "emb_dim_pad", ((eng->emb_dim + 7) / 8) * 8);
        eng->d_model         = tfp90::j_int(c, "d_model", 768);
        eng->num_layers      = tfp90::j_int(c, "num_layers", 12);
        eng->num_heads       = tfp90::j_int(c, "num_heads", 12);
        eng->mlp_dim         = tfp90::j_int(c, "mlp_dim", eng->d_model * 4);
        eng->ln_eps          = tfp90::j_float(c, "ln_eps", 1e-6f);
        eng->patch_h         = tfp90::j_int(c, "patch_h", 16);
        eng->patch_w         = tfp90::j_int(c, "patch_w", 16);
        eng->stride_h        = tfp90::j_int(c, "stride_h", 10);
        eng->stride_w        = tfp90::j_int(c, "stride_w", 10);
        eng->num_classes     = tfp90::j_int(c, "num_classes", 527);
        eng->num_classes_pad = tfp90::j_int(c, "num_classes_pad", ((eng->num_classes + 7) / 8) * 8);
        eng->has_head        = tfp90::j_int(c, "has_head", eng->num_classes > 0 ? 1 : 0);
        eng->has_head_ln     = tfp90::j_int(c, "has_head_ln", 0);
        eng->num_codebooks   = tfp90::j_int(c, "num_codebooks", 4);
        eng->codec_vocab     = tfp90::j_int(c, "codec_vocab", 2048);
        eng->codec_vocab_pad = tfp90::j_int(c, "codec_vocab_pad", ((eng->codec_vocab + 7) / 8) * 8);
        eng->ctx_dim         = tfp90::j_int(c, "ctx_dim", eng->d_model);
        id dils = c[@"block_dils"];
        if ([dils isKindOfClass:[NSArray class]]) for (NSNumber* n in (NSArray*)dils) eng->block_dils.push_back([n intValue]);

        auto& m = eng->mb;
        if (eng->mode == MODE_ECAPA) {
            eng->stem_w = m.off("stem.w"); eng->stem_b = m.off("stem.b");
            eng->ecapa_blocks.resize(eng->block_dils.size());
            for (size_t i = 0; i < eng->block_dils.size(); ++i) {
                auto& b = eng->ecapa_blocks[i]; b.dil = eng->block_dils[i];
                std::string p = "B" + std::to_string(i) + ".";
                b.t1_w = m.off(p + "t1.w"); b.t1_b = m.off(p + "t1.b");
                for (int s = 0; s < eng->scale - 1; ++s) {
                    b.r2_w.push_back(m.off(p + "r" + std::to_string(s) + ".w"));
                    b.r2_b.push_back(m.off(p + "r" + std::to_string(s) + ".b"));
                }
                b.t2_w = m.off(p + "t2.w"); b.t2_b = m.off(p + "t2.b");
                b.se1_w = m.off(p + "se1.w"); b.se1_b = m.off(p + "se1.b");
                b.se2_w = m.off(p + "se2.w"); b.se2_b = m.off(p + "se2.b");
            }
            eng->mfa_w = m.off("mfa.w"); eng->mfa_b = m.off("mfa.b");
            eng->asp1_w = m.off("asp1.w"); eng->asp1_b = m.off("asp1.b");
            eng->asp2_w = m.off("asp2.w"); eng->asp2_b = m.off("asp2.b");
            eng->fc_w = m.off("fc.w"); eng->fc_b = m.off("fc.b");
        } else if (eng->mode == MODE_AST) {
            eng->patch_w_off = m.off("patch.w"); eng->patch_b = m.off("patch.b");
            eng->cls_tok = m.off("cls_tok"); eng->dist_tok = m.off("dist_tok"); eng->pos_emb = m.off("pos_emb");
            eng->fin_ln_w = m.off("fin_ln.w"); eng->fin_ln_b = m.off("fin_ln.b");
            if (eng->has_head_ln) {
                eng->head_ln_w = m.off("head_ln.w"); eng->head_ln_b = m.off("head_ln.b");
            }
            if (eng->has_head) {
                eng->head_w = m.off("head.w"); eng->head_b = m.off("head.b");
            }
            eng->tf_layers.resize((size_t)eng->num_layers);
            for (int i = 0; i < eng->num_layers; ++i) {
                std::string p = "L" + std::to_string(i) + "."; auto& lo = eng->tf_layers[i];
                lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = m.off(p + "ln1.b");
                lo.qkv_w = m.off(p + "qkv.w"); lo.qkv_b = m.off(p + "qkv.b");
                lo.out_w = m.off(p + "out.w"); lo.out_b = m.off(p + "out.b");
                lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = m.off(p + "ln2.b");
                lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = m.off(p + "fc1.b");
                lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = m.off(p + "fc2.b");
            }
        } else {
            eng->mg_emb = m.off("mg.emb"); eng->mg_pos = m.off("mg.pos");
            eng->fin_ln_w = m.off("fin_ln.w"); eng->fin_ln_b = m.off("fin_ln.b");
            eng->mg_heads = m.off("mg.heads");
            eng->tf_layers.resize((size_t)eng->num_layers);
            for (int i = 0; i < eng->num_layers; ++i) {
                std::string p = "L" + std::to_string(i) + "."; auto& lo = eng->tf_layers[i];
                lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = m.off(p + "ln1.b");
                lo.qkv_w = m.off(p + "qkv.w"); lo.out_w = m.off(p + "out.w");
                lo.ln_xa_w = m.off(p + "lnxa.w"); lo.ln_xa_b = m.off(p + "lnxa.b");
                lo.xa_q = m.off(p + "xa.q"); lo.xa_k = m.off(p + "xa.k");
                lo.xa_v = m.off(p + "xa.v"); lo.xa_o = m.off(p + "xa.o");
                lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = m.off(p + "ln2.b");
                lo.fc1_w = m.off(p + "fc1.w"); lo.fc2_w = m.off(p + "fc2.w");
            }
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        m.init_im2col();
        eng->p_bias_act_res = m.pso_by4("cnn_bias_act_res_f32");
        eng->p_f32_to_f16   = m.pso_by4("cnn_f32_to_f16");
        eng->p_ln           = m.pso("cnn_layernorm_f32");
        eng->p_gap          = m.pso_by4("cnn_global_avg_pool_f32");
        eng->p_se_scale     = m.pso_by4("cnn_se_scale_f32");
        eng->p_conv1d       = m.pso("aud_conv1d_f32");
        eng->p_asp          = m.pso("aud_asp_pool_f32");
        eng->p_slice        = m.pso("aud_copy_slice_f32");
        eng->p_ast_prep     = m.pso("aud_ast_prep_f32");
        eng->p_ast_pool     = m.pso("aud_ast_pool_f32_to_f16");
        eng->p_ast_pool_f32 = m.pso("aud_ast_pool_f32");
        eng->p_ast_in       = m.pso("aud_ast_in_f32");
        eng->p_mg_emb       = m.pso("aud_mg_embed_step_f32");
        eng->p_split_qkv    = m.pso("aud_split_qkv_cache_f16");
        eng->p_mha          = m.pso("aud_mha_f16");
        eng->p_mg_argmax    = m.pso("aud_mg_argmax_f32");
        eng->p_res_bias_ln   = m.pso("aud_res_bias_ln_f32_to_f16");
        eng->p_bias_gelu_f16 = m.pso("aud_bias_gelu_f16_inplace");
        eng->m4.init(eng->mb.ctx);
        return (void*)eng;
    }
}

int tf_audio_ext_ecapa(void* h, const float* mel, int B, int T, float* out, double* ms) {
    return (h && mel && out) ? static_cast<AudioExtMetalEngine*>(h)->forward_ecapa(mel, B, T, out, ms) : -1;
}
int tf_audio_ext_ast(void* h, const float* spec, int B, int H, int W, float* out, double* ms) {
    return (h && spec && out) ? static_cast<AudioExtMetalEngine*>(h)->forward_ast(spec, B, H, W, out, ms) : -1;
}
int tf_audio_ext_ast_ex(
    void* h, const void* in_ptr, int B, int H, int W,
    int in_is_f16, int transpose_tf, int return_backbone, int out_is_f16,
    void* out_main, void* out_pool, double* ms)
{
    return (h && in_ptr && out_main)
        ? static_cast<AudioExtMetalEngine*>(h)->forward_ast_ex(
              in_ptr, B, H, W, in_is_f16, transpose_tf, return_backbone, out_is_f16, out_main, out_pool, ms)
        : -1;
}
int tf_audio_ext_musicgen(void* h, const int* init_codes, const float* ctx, int B, int S_ctx, int max_steps, int* out_codes, double* ms) {
    return (h && init_codes && ctx && out_codes) ? static_cast<AudioExtMetalEngine*>(h)->generate_musicgen(init_codes, ctx, B, S_ctx, max_steps, out_codes, ms) : -1;
}
}
