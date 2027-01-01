// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal UNet (SD 1.5, SDXL, ControlNet) & VAE Decoder Engine (tf_unet_sd_engine.mm)
// Covers Package 8 — consumes the EXACT same `.tfw` + `.tfw.json` files as Bare-CUDA `libtf_unet_sd_cuda.so`!

#import "tf_metal_p90_rt.h"

namespace {

struct CnnIm2ColParams  { int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct CnnLnParams      { int M, C, write_f32, write_f16; float eps; };
struct CnnGnParams      { int B, HW, C, G, act, write_f32, write_f16; float eps; };
struct CnnUpParams      { int B, H_in, W_in, C, H_out, W_out, mode; };
struct CnnConcatParams  { int M, C1, C2; };
struct UnetSinParams     { int B, D; float max_period; };
struct UnetAddTembParams { int B, HW, C, has_bias; };
struct UnetGegluParams   { int M, N, has_bias; };
struct UnetAttnParams    { int B, Sq, Sk, H, Dh; float scale; };
struct UnetWideParams    { int rows, n; float scale; };
struct UnetAddBiasParams { int M, D; };

constexpr int MODE_UNET = 0, MODE_VAE = 1;

struct ResBlockOffs {
    int c_in = 0, c_out = 0, has_skip = 0, has_temb = 0;
    NSUInteger gn1_w = 0, gn1_b = 0, c1_w = 0, c1_b = 0;
    NSUInteger t_w = 0, t_b = 0;
    NSUInteger gn2_w = 0, gn2_b = 0, c2_w = 0, c2_b = 0;
    NSUInteger sk_w = 0, sk_b = 0;
};
struct TfBlockOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, sa_q = 0, sa_k = 0, sa_v = 0, sa_o = 0, sa_ob = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, xa_q = 0, xa_k = 0, xa_v = 0, xa_o = 0, xa_ob = 0;
    NSUInteger ln3_w = 0, ln3_b = 0, ff1_w = 0, ff1_b = 0, ff2_w = 0, ff2_b = 0;
};
struct SpatialTfOffs {
    int c = 0, heads = 8, head_dim = 64, ff_dim = 0, depth = 1;
    NSUInteger gn_w = 0, gn_b = 0, pin_w = 0, pin_b = 0, pout_w = 0, pout_b = 0;
    std::vector<TfBlockOffs> blocks;
};
struct StageCfg { int c = 320, num_res = 2, has_attn = 0, attn_depth = 1, attn_heads = 8, has_down = 0, has_up = 0; };

static thread_local std::string g_last_error;

struct UnetSdMetalEngine {
    tfp90::MetalBase mb;
    int mode = MODE_UNET, in_c = 4, out_c = 4, out_c_pad = 8;
    int ctx_dim = 768, temb_in_dim = 320, temb_dim = 1280, add_emb_in_dim = 0;
    int gn_groups = 32, mid_attn_heads = 8, mid_attn_depth = 1;
    float gn_eps = 1e-5f;
    std::vector<StageCfg> stages;

    bool has_pq = false;
    NSUInteger pq_w = 0, pq_b = 0, cin_w = 0, cin_b = 0;
    NSUInteger te1_w = 0, te1_b = 0, te2_w = 0, te2_b = 0;
    NSUInteger ae1_w = 0, ae1_b = 0, ae2_w = 0, ae2_b = 0;
    std::vector<std::vector<ResBlockOffs>> down_res;
    std::vector<std::vector<SpatialTfOffs>> down_tf;
    std::vector<NSUInteger> down_w, down_b;
    ResBlockOffs mid_r1, mid_r2;
    SpatialTfOffs mid_tf;
    NSUInteger va_gn_w = 0, va_gn_b = 0, va_q = 0, va_qb = 0, va_k = 0, va_kb = 0, va_v = 0, va_vb = 0, va_o = 0, va_ob = 0;
    std::vector<std::vector<ResBlockOffs>> up_res;
    std::vector<std::vector<SpatialTfOffs>> up_tf;
    std::vector<NSUInteger> up_w, up_b;
    NSUInteger cout_gn_w = 0, cout_gn_b = 0, cout_w = 0, cout_b = 0;

    id<MTLComputePipelineState> p_bias_act_res, p_f32_to_f16, p_ln, p_up, p_concat2;
    id<MTLComputePipelineState> p_sin, p_add_temb, p_geglu, p_attn, p_wide_softmax, p_wide_out, p_add_bias16, p_add_vec, p_copy;

    id<MTLBuffer> b_a = nil, b_b = nil, b_c = nil, b_d = nil, b_tmp = nil;
    id<MTLBuffer> b_col = nil, b_q = nil, b_k = nil, b_v = nil, b_ao = nil, b_ctx = nil;
    id<MTLBuffer> b_ts = nil, b_temb = nil, b_temb_silu = nil, b_tproj = nil, b_aemb = nil, b_ctrl = nil;
    std::vector<id<MTLBuffer>> b_skips;
    std::vector<size_t> cap_skips;
    id<MTLBuffer> b_ws = nil, b_wp = nil, b_wt = nil; // scores, weights and their sums in run_wide_attn
    size_t cap_ws = 0, cap_wp = 0, cap_wt = 0;
    size_t cap_act = 0, cap_col = 0, cap_qkv = 0, cap_ctx = 0, cap_ctrl = 0;
    int cap_rows = 0;

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_act = cap_qkv = cap_rows = 0;
        b_skips.clear(); cap_skips.clear();
        mb.drop({ &b_a, &b_b, &b_c, &b_d, &b_tmp, &b_col, &b_q, &b_k, &b_v, &b_ao, &b_ctx, &b_ts, &b_temb, &b_temb_silu, &b_tproj, &b_aemb,
                  &b_ctrl, &b_ws, &b_wp, &b_wt });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int H, int W, int S_ctx) {
        int max_c = 32;
        for (const auto& s : stages) max_c = std::max(max_c, s.c);
        int max_hw = H * W;
        size_t need_act = (size_t)B * max_hw * (2 * max_c) * 4;
        size_t need_col = (size_t)B * max_hw * (18 * max_c) * 2;
        size_t need_qkv = (size_t)B * std::max(max_hw, std::max(S_ctx, 1)) * (8 * max_c) * 2;
        if (mode == MODE_VAE) {
            // The wide stages run at low resolution, so the largest feature map comes from walking the decoder.
            size_t hw = (size_t)H * W, act = 0;
            int c = stages[0].c;
            auto conv = [&](int ci, int co) { act = std::max(act, hw * std::max(ci, co)); };
            conv(in_c, c);
            for (const auto& st : stages) {
                conv(c, st.c); c = st.c;
                if (st.has_up) { hw *= 4; conv(c, c); }
            }
            conv(c, out_c_pad);
            need_act = act * B * 4;
            need_col = act * B * 9 * 2;
            need_qkv = (size_t)B * H * W * stages[0].c * 2;
        }
        size_t need_ctx = (size_t)B * std::max(S_ctx, 1) * std::max(ctx_dim, 8) * 2;
        need_act = std::max(need_act, need_ctx * 2); // the context in FP32 passes through b_tmp
        if (cap_act < need_act) {
            cap_act = need_act;
            b_a = mb.alloc(need_act); b_b = mb.alloc(need_act); b_c = mb.alloc(need_act);
            b_d = mb.alloc(need_act); b_tmp = mb.alloc(need_act);
        }
        mb.ensure_buf(b_col, cap_col, need_col);
        if (cap_qkv < need_qkv) {
            cap_qkv = need_qkv;
            b_q = mb.alloc(need_qkv); b_k = mb.alloc(need_qkv); b_v = mb.alloc(need_qkv); b_ao = mb.alloc(need_qkv);
        }
        mb.ensure_buf(b_ctx, cap_ctx, need_ctx);
        if (!b_ts || cap_rows < B) {
            const size_t rows = cap_rows = std::max(B, 64);
            int td = std::max({temb_dim, temb_in_dim, add_emb_in_dim, max_c, 64});
            b_ts = mb.alloc(rows * 4); b_temb = mb.alloc(rows * td * 4);
            b_temb_silu = mb.alloc(rows * td * 2);
            b_tproj = mb.alloc(rows * td * 4); b_aemb = mb.alloc(rows * td * 4);
        }
        return mb.has_room(g_last_error);
    }

    // Attention with one head of C channels over HW positions, as matrix products over strips of queries.
    void run_wide_attn(int B, int HW, int C) {
        const int strip = std::min(HW, std::max(1, (16 << 20) / HW));
        mb.ensure_buf(b_ws, cap_ws, (size_t)strip * std::max(HW, C) * 4);
        mb.ensure_buf(b_wp, cap_wp, (size_t)strip * HW * 2);
        mb.ensure_buf(b_wt, cap_wt, (size_t)strip * 4);
        if (mb.refused) return; // the pass will not run
        for (int b = 0; b < B; ++b) {
            const NSUInteger image = (NSUInteger)b * HW * C * 2;
            for (int q0 = 0; q0 < HW; q0 += strip) {
                const int rows = std::min(strip, HW - q0);
                const NSUInteger at = image + (NSUInteger)q0 * C * 2;
                mb.gemm_nt(b_q, at, b_k, image, b_ws, 0, rows, HW, C, true);
                UnetWideParams sp { rows, HW, 1.0f / std::sqrt((float)C) };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_ws offset:0 atIndex:0]; [e setBuffer:b_wp offset:0 atIndex:1];
                [e setBuffer:b_wt offset:0 atIndex:2]; [e setBytes:&sp length:sizeof(sp) atIndex:3];
                mb.disp_groups(p_wide_softmax, rows, 1, 1, 256);
                mb.gemm_nn(b_wp, 0, b_v, image, b_ws, 0, rows, C, HW, true);
                UnetWideParams op { rows, C, 1.0f };
                e = mb.cenc();
                [e setBuffer:b_ws offset:0 atIndex:0]; [e setBuffer:b_ao offset:at atIndex:1];
                [e setBuffer:b_wt offset:0 atIndex:2]; [e setBytes:&op length:sizeof(op) atIndex:3];
                mb.disp_threads_2d(p_wide_out, C, rows);
            }
        }
    }

    void save_skip(int idx, id<MTLBuffer> src, int n_floats) {
        if ((int)b_skips.size() <= idx) { b_skips.resize(idx + 1, nil); cap_skips.resize(idx + 1, 0); }
        mb.ensure_buf(b_skips[idx], cap_skips[idx], (size_t)n_floats * 4);
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:src offset:0 atIndex:0];
        [e setBuffer:b_skips[idx] offset:0 atIndex:1];
        [e setBytes:&n_floats length:sizeof(int) atIndex:2];
        mb.disp_threads_1d(p_copy, n_floats);
    }

    void conv2d_nhwc(id<MTLBuffer> src_f32, id<MTLBuffer> dst_f32, NSUInteger w_off, NSUInteger b_off, bool has_b,
                     int B, int H, int W, int Ci, int Co, int Co_pad, int k, int s, int p,
                     int act = 0, id<MTLBuffer> res = nil)
    {
        int Ho = (H + 2 * p - k) / s + 1, Wo = (W + 2 * p - k) / s + 1;
        int M = B * Ho * Wo, K = k * k * Ci;
        id<MTLBuffer> Wt = mb.weights.buf;
        if (k == 1 && s == 1 && p == 0) {
            int n = M * Ci;
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:src_f32 offset:0 atIndex:0];
            [e setBuffer:b_col offset:0 atIndex:1];
            [e setBytes:&n length:sizeof(int) atIndex:2];
            mb.disp_threads_1d(p_f32_to_f16, n);
        } else {
            CnnIm2ColParams ip { B, H, W, Ci, Ho, Wo, k, k, s, s, p, p, 1, 1 };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:src_f32 offset:0 atIndex:0];
            [e setBuffer:b_col offset:0 atIndex:1];
            [e setBytes:&ip length:sizeof(ip) atIndex:2];
            mb.disp_im2col(K, M, Ci);
        }
        mb.gemm_nt(b_col, 0, Wt, w_off, b_tmp, 0, M, Co_pad, K, true);
        CnnBiasActParams bp { M, Co, Co_pad, has_b ? 1 : 0, 0, res != nil ? 1 : 0, act, 1, 0 };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:b_tmp offset:0 atIndex:0];
        [e setBuffer:has_b ? Wt : mb.dummy offset:has_b ? b_off : 0 atIndex:1];
        [e setBuffer:mb.dummy offset:0 atIndex:2];
        [e setBuffer:res ? res : mb.dummy offset:0 atIndex:3];
        [e setBuffer:dst_f32 offset:0 atIndex:4];
        [e setBuffer:mb.dummy offset:0 atIndex:5];
        [e setBytes:&bp length:sizeof(bp) atIndex:6];
        mb.disp_threads_2d(p_bias_act_res, Co, M);
    }

    void run_resblock(const ResBlockOffs& rb, id<MTLBuffer> x_in, id<MTLBuffer> x_out, int B, int H, int W) {
        int HW = H * W;
        id<MTLBuffer> Wt = mb.weights.buf;
        {
            CnnGnParams gp { B, HW, rb.c_in, gn_groups, 2, 1, 0, gn_eps };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:x_in offset:0 atIndex:0]; [e setBuffer:Wt offset:rb.gn1_w atIndex:1];
            [e setBuffer:Wt offset:rb.gn1_b atIndex:2]; [e setBuffer:b_c offset:0 atIndex:3];
            [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
            mb.disp_groupnorm(B, rb.c_in, gn_groups);
        }
        conv2d_nhwc(b_c, b_d, rb.c1_w, rb.c1_b, true, B, H, W, rb.c_in, rb.c_out, rb.c_out, 3, 1, 1);
        if (rb.has_temb) {
            mb.gemm_nt(b_temb_silu, 0, Wt, rb.t_w, b_tproj, 0, B, rb.c_out, temb_dim, true);
            UnetAddTembParams tp { B, HW, rb.c_out, 1 };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:b_d offset:0 atIndex:0]; [e setBuffer:b_tproj offset:0 atIndex:1];
            [e setBuffer:Wt offset:rb.t_b atIndex:2]; [e setBytes:&tp length:sizeof(tp) atIndex:3];
            mb.disp_threads_2d(p_add_temb, rb.c_out, B * HW);
        }
        {
            CnnGnParams gp { B, HW, rb.c_out, gn_groups, 2, 1, 0, gn_eps };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:b_d offset:0 atIndex:0]; [e setBuffer:Wt offset:rb.gn2_w atIndex:1];
            [e setBuffer:Wt offset:rb.gn2_b atIndex:2]; [e setBuffer:b_c offset:0 atIndex:3];
            [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
            mb.disp_groupnorm(B, rb.c_out, gn_groups);
        }
        id<MTLBuffer> skip = x_in;
        if (rb.has_skip) {
            conv2d_nhwc(x_in, b_d, rb.sk_w, rb.sk_b, true, B, H, W, rb.c_in, rb.c_out, rb.c_out, 1, 1, 0);
            skip = b_d;
        }
        conv2d_nhwc(b_c, x_out, rb.c2_w, rb.c2_b, true, B, H, W, rb.c_out, rb.c_out, rb.c_out, 3, 1, 1, 0, skip);
    }

    void run_spatial_tf(const SpatialTfOffs& tf, id<MTLBuffer> x_in, id<MTLBuffer> x_out, int B, int H, int W, int S_ctx) {
        int HW = H * W, M = B * HW, C = tf.c;
        int tpg = (C >= 512) ? 256 : 128;
        id<MTLBuffer> Wt = mb.weights.buf;
        {
            CnnGnParams gp { B, HW, C, gn_groups, 0, 1, 1, gn_eps };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:x_in offset:0 atIndex:0]; [e setBuffer:Wt offset:tf.gn_w atIndex:1];
            [e setBuffer:Wt offset:tf.gn_b atIndex:2]; [e setBuffer:b_c offset:0 atIndex:3];
            [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
            mb.disp_groupnorm(B, C, gn_groups);
        }
        mb.gemm_nt(b_col, 0, Wt, tf.pin_w, b_tmp, 0, M, C, C, true);
        {
            CnnBiasActParams bp { M, C, C, 1, 0, 0, 0, 1, 0 };
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:tf.pin_b atIndex:1];
            [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
            [e setBuffer:b_d offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
            [e setBytes:&bp length:sizeof(bp) atIndex:6];
            mb.disp_threads_2d(p_bias_act_res, C, M);
        }
        float scale = 1.0f / std::sqrt((float)tf.head_dim);
        for (int i = 0; i < tf.depth; ++i) {
            const auto& blk = tf.blocks[i];
            auto do_ln = [&](NSUInteger lw, NSUInteger lb) {
                CnnLnParams lp { M, C, 0, 1, 1e-5f };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_d offset:0 atIndex:0]; [e setBuffer:Wt offset:lw atIndex:1];
                [e setBuffer:Wt offset:lb atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                mb.disp_groups(p_ln, M, 1, 1, tpg);
            };
            auto add_res = [&](NSUInteger bo) {
                CnnBiasActParams bp { M, C, C, 1, 0, 1, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:b_d offset:0 atIndex:3];
                [e setBuffer:b_d offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, C, M);
            };
            // 1. Self-Attention
            do_ln(blk.ln1_w, blk.ln1_b);
            mb.gemm_nt(b_col, 0, Wt, blk.sa_q, b_q, 0, M, C, C, false);
            mb.gemm_nt(b_col, 0, Wt, blk.sa_k, b_k, 0, M, C, C, false);
            mb.gemm_nt(b_col, 0, Wt, blk.sa_v, b_v, 0, M, C, C, false);
            {
                if (!mb.tiled_attn(tf.head_dim, tfp90::TiledAttnParams::rows(B, HW, HW, tf.heads, tf.head_dim, scale), {b_q}, {b_k}, {b_v}, {b_ao})) {
                    UnetAttnParams ap { B, HW, HW, tf.heads, tf.head_dim, scale };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                    [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&ap length:sizeof(ap) atIndex:4];
                    mb.disp_groups(p_attn, HW, tf.heads, B, 32);
                }
            }
            mb.gemm_nt(b_ao, 0, Wt, blk.sa_o, b_tmp, 0, M, C, C, true);
            add_res(blk.sa_ob);
            // 2. Cross-Attention
            do_ln(blk.ln2_w, blk.ln2_b);
            mb.gemm_nt(b_col, 0, Wt, blk.xa_q, b_q, 0, M, C, C, false);
            mb.gemm_nt(b_ctx, 0, Wt, blk.xa_k, b_k, 0, B * S_ctx, C, ctx_dim, false);
            mb.gemm_nt(b_ctx, 0, Wt, blk.xa_v, b_v, 0, B * S_ctx, C, ctx_dim, false);
            {
                if (!mb.tiled_attn(tf.head_dim, tfp90::TiledAttnParams::rows(B, HW, S_ctx, tf.heads, tf.head_dim, scale), {b_q}, {b_k}, {b_v}, {b_ao})) {
                    UnetAttnParams ap { B, HW, S_ctx, tf.heads, tf.head_dim, scale };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                    [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&ap length:sizeof(ap) atIndex:4];
                    mb.disp_groups(p_attn, HW, tf.heads, B, 32);
                }
            }
            mb.gemm_nt(b_ao, 0, Wt, blk.xa_o, b_tmp, 0, M, C, C, true);
            add_res(blk.xa_ob);
            // 3. GEGLU FFN
            do_ln(blk.ln3_w, blk.ln3_b);
            mb.gemm_nt(b_col, 0, Wt, blk.ff1_w, b_q, 0, M, 2 * tf.ff_dim, C, false);
            {
                UnetGegluParams gp { M, tf.ff_dim, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ff1_b atIndex:1];
                [e setBuffer:b_ao offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
                mb.disp_threads_2d(p_geglu, tf.ff_dim, M);
            }
            mb.gemm_nt(b_ao, 0, Wt, blk.ff2_w, b_tmp, 0, M, C, tf.ff_dim, true);
            add_res(blk.ff2_b);
        }
        int n = M * C;
        {
            id<MTLComputeCommandEncoder> e = mb.cenc();
            [e setBuffer:b_d offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
            [e setBytes:&n length:sizeof(int) atIndex:2];
            mb.disp_threads_1d(p_f32_to_f16, n);
        }
        mb.gemm_nt(b_col, 0, Wt, tf.pout_w, b_tmp, 0, M, C, C, true);
        CnnBiasActParams bp { M, C, C, 1, 0, 1, 0, 1, 0 };
        id<MTLComputeCommandEncoder> e = mb.cenc();
        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:tf.pout_b atIndex:1];
        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:x_in offset:0 atIndex:3];
        [e setBuffer:x_out offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
        [e setBytes:&bp length:sizeof(bp) atIndex:6];
        mb.disp_threads_2d(p_bias_act_res, C, M);
    }

    int forward_unet(const float* x_nhwc, const float* timesteps, const float* ctx_f32, const float* add_emb_f32,
                     const float* ctrl_mid_f32, int B, int H, int W, int S_ctx, float* out_nhwc, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, H, W, S_ctx)) return failed();
            id<MTLBuffer> Wt = mb.weights.buf;
            std::memcpy([b_a contents], x_nhwc, (size_t)B * H * W * in_c * 4);
            std::memcpy([b_ts contents], timesteps, (size_t)B * 4);
            size_t n_ctx = (size_t)B * S_ctx * ctx_dim;
            std::memcpy([b_tmp contents], ctx_f32, n_ctx * 4);
            if (add_emb_in_dim > 0 && add_emb_f32)
                std::memcpy([b_aemb contents], add_emb_f32, (size_t)B * add_emb_in_dim * 4);

            mb.begin_pass();
            {
                int ni = (int)n_ctx;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:b_ctx offset:0 atIndex:1];
                [e setBytes:&ni length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, ni);
            }
            // Timestep embedding
            {
                UnetSinParams sp { B, temb_in_dim, 10000.0f };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_ts offset:0 atIndex:0]; [e setBuffer:b_tproj offset:0 atIndex:1];
                [e setBytes:&sp length:sizeof(sp) atIndex:2];
                mb.disp_threads_2d(p_sin, temb_in_dim >> 1, B, 64, 1);
            }
            {
                int n = B * temb_in_dim;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tproj offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&n length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, n);
            }
            mb.gemm_nt(b_col, 0, Wt, te1_w, b_tmp, 0, B, temb_dim, temb_in_dim, true);
            {
                CnnBiasActParams bp { B, temb_dim, temb_dim, 1, 0, 0, 2, 0, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:te1_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, temb_dim, B);
            }
            mb.gemm_nt(b_col, 0, Wt, te2_w, b_tmp, 0, B, temb_dim, temb_dim, true);
            {
                CnnBiasActParams bp { B, temb_dim, temb_dim, 1, 0, 0, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:te2_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_temb offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, temb_dim, B);
            }
            if (add_emb_in_dim > 0 && add_emb_f32) {
                int n = B * add_emb_in_dim;
                {
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_aemb offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                    [e setBytes:&n length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n);
                }
                mb.gemm_nt(b_col, 0, Wt, ae1_w, b_tmp, 0, B, temb_dim, add_emb_in_dim, true);
                {
                    CnnBiasActParams bp { B, temb_dim, temb_dim, 1, 0, 0, 2, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:ae1_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, temb_dim, B);
                }
                mb.gemm_nt(b_col, 0, Wt, ae2_w, b_tmp, 0, B, temb_dim, temb_dim, true);
                {
                    CnnBiasActParams bp { B, temb_dim, temb_dim, 1, 0, 1, 0, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:ae2_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:b_temb offset:0 atIndex:3];
                    [e setBuffer:b_temb offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, temb_dim, B);
                }
            }
            {
                CnnBiasActParams bp { B, temb_dim, temb_dim, 0, 0, 0, 2, 0, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_temb offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_temb_silu offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, temb_dim, B);
            }

            // conv_in
            int cur_h = H, cur_w = W, cur_c = stages[0].c;
            conv2d_nhwc(b_a, b_b, cin_w, cin_b, true, B, cur_h, cur_w, in_c, cur_c, cur_c, 3, 1, 1);
            id<MTLBuffer> cur = b_b, alt = b_a;
            int skip_idx = 0;
            std::vector<int> skip_c;
            save_skip(skip_idx++, cur, B * cur_h * cur_w * cur_c);
            skip_c.push_back(cur_c);

            int n_stages = (int)stages.size();
            for (int s = 0; s < n_stages; ++s) {
                const auto& st = stages[s];
                for (int r = 0; r < st.num_res; ++r) {
                    run_resblock(down_res[s][r], cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
                    cur_c = st.c;
                    if (st.has_attn) { run_spatial_tf(down_tf[s][r], cur, alt, B, cur_h, cur_w, S_ctx); std::swap(cur, alt); }
                    save_skip(skip_idx++, cur, B * cur_h * cur_w * cur_c);
                    skip_c.push_back(cur_c);
                }
                if (st.has_down) {
                    conv2d_nhwc(cur, alt, down_w[s], down_b[s], true, B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 2, 1);
                    std::swap(cur, alt);
                    cur_h = (cur_h + 2 - 3) / 2 + 1; cur_w = (cur_w + 2 - 3) / 2 + 1;
                    save_skip(skip_idx++, cur, B * cur_h * cur_w * cur_c);
                    skip_c.push_back(cur_c);
                }
            }
            // Mid block
            run_resblock(mid_r1, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
            run_spatial_tf(mid_tf, cur, alt, B, cur_h, cur_w, S_ctx); std::swap(cur, alt);
            run_resblock(mid_r2, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
            if (ctrl_mid_f32) {
                int n = B * cur_h * cur_w * cur_c;
                mb.ensure_buf(b_ctrl, cap_ctrl, (size_t)n * 4);
                if (b_ctrl) std::memcpy([b_ctrl contents], ctrl_mid_f32, (size_t)n * 4);
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:b_ctrl offset:0 atIndex:1];
                [e setBytes:&n length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_add_vec, n);
            }
            // Up stages
            for (int s = 0; s < n_stages; ++s) {
                const auto& st = stages[n_stages - 1 - s];
                for (int r = 0; r < st.num_res + 1; ++r) {
                    --skip_idx;
                    int sc = skip_c[skip_idx], M = B * cur_h * cur_w;
                    {
                        CnnConcatParams cp { M, cur_c, sc };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:b_skips[skip_idx] offset:0 atIndex:1];
                        [e setBuffer:alt offset:0 atIndex:2]; [e setBytes:&cp length:sizeof(cp) atIndex:3];
                        mb.disp_threads_2d(p_concat2, cur_c + sc, M);
                    }
                    std::swap(cur, alt);
                    run_resblock(up_res[s][r], cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
                    cur_c = st.c;
                    if (st.has_attn) { run_spatial_tf(up_tf[s][r], cur, alt, B, cur_h, cur_w, S_ctx); std::swap(cur, alt); }
                }
                if (s < n_stages - 1) {
                    int nh = cur_h * 2, nw = cur_w * 2, M = B * nh * nw;
                    {
                        CnnUpParams up { B, cur_h, cur_w, cur_c, nh, nw, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:alt offset:0 atIndex:1];
                        [e setBytes:&up length:sizeof(up) atIndex:2];
                        mb.disp_threads_2d(p_up, cur_c, M);
                    }
                    std::swap(cur, alt); cur_h = nh; cur_w = nw;
                    conv2d_nhwc(cur, alt, up_w[s], up_b[s], true, B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 1, 1);
                    std::swap(cur, alt);
                }
            }
            {
                CnnGnParams gp { B, cur_h * cur_w, cur_c, gn_groups, 2, 1, 0, gn_eps };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:Wt offset:cout_gn_w atIndex:1];
                [e setBuffer:Wt offset:cout_gn_b atIndex:2]; [e setBuffer:alt offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                mb.disp_groupnorm(B, cur_c, gn_groups);
            }
            conv2d_nhwc(alt, cur, cout_w, cout_b, true, B, cur_h, cur_w, cur_c, out_c, out_c_pad, 3, 1, 1);
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_nhwc, [cur contents], (size_t)B * cur_h * cur_w * out_c * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_vae_decode(const float* z_nhwc, int B, int H, int W, float* out_nhwc, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, H, W, 1)) return failed();
            id<MTLBuffer> Wt = mb.weights.buf;
            std::memcpy([b_a contents], z_nhwc, (size_t)B * H * W * in_c * 4);

            mb.begin_pass();
            id<MTLBuffer> cur = b_a, alt = b_b;
            int cur_h = H, cur_w = W, cur_c = in_c;
            if (has_pq) {
                conv2d_nhwc(cur, alt, pq_w, pq_b, true, B, cur_h, cur_w, cur_c, cur_c, ((cur_c + 7) / 8) * 8, 1, 1, 0);
                std::swap(cur, alt);
            }
            conv2d_nhwc(cur, alt, cin_w, cin_b, true, B, cur_h, cur_w, cur_c, stages[0].c, stages[0].c, 3, 1, 1);
            std::swap(cur, alt); cur_c = stages[0].c;

            run_resblock(mid_r1, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
            {
                int HW = cur_h * cur_w, M = B * HW;
                {
                    CnnGnParams gp { B, HW, cur_c, gn_groups, 0, 1, 1, gn_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:Wt offset:va_gn_w atIndex:1];
                    [e setBuffer:Wt offset:va_gn_b atIndex:2]; [e setBuffer:b_c offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                    mb.disp_groupnorm(B, cur_c, gn_groups);
                }
                mb.gemm_nt(b_col, 0, Wt, va_q, b_q, 0, M, cur_c, cur_c, false);
                mb.gemm_nt(b_col, 0, Wt, va_k, b_k, 0, M, cur_c, cur_c, false);
                mb.gemm_nt(b_col, 0, Wt, va_v, b_v, 0, M, cur_c, cur_c, false);
                auto addb = [&](id<MTLBuffer> buf, NSUInteger bo) {
                    UnetAddBiasParams bp { M, cur_c };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:buf offset:0 atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                    [e setBytes:&bp length:sizeof(bp) atIndex:2];
                    mb.disp_threads_2d(p_add_bias16, cur_c, M);
                };
                addb(b_q, va_qb); addb(b_k, va_kb); addb(b_v, va_vb);
                run_wide_attn(B, HW, cur_c);
                mb.gemm_nt(b_ao, 0, Wt, va_o, b_tmp, 0, M, cur_c, cur_c, true);
                CnnBiasActParams bp { M, cur_c, cur_c, 1, 0, 1, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:va_ob atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:cur offset:0 atIndex:3];
                [e setBuffer:alt offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, cur_c, M);
                std::swap(cur, alt);
            }
            run_resblock(mid_r2, cur, alt, B, cur_h, cur_w); std::swap(cur, alt);

            for (size_t s = 0; s < stages.size(); ++s) {
                const auto& st = stages[s];
                for (int r = 0; r < st.num_res; ++r) {
                    run_resblock(up_res[s][r], cur, alt, B, cur_h, cur_w); std::swap(cur, alt);
                    cur_c = st.c;
                }
                if (st.has_up) {
                    int nh = cur_h * 2, nw = cur_w * 2, M = B * nh * nw;
                    {
                        CnnUpParams up { B, cur_h, cur_w, cur_c, nh, nw, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:alt offset:0 atIndex:1];
                        [e setBytes:&up length:sizeof(up) atIndex:2];
                        mb.disp_threads_2d(p_up, cur_c, M);
                    }
                    std::swap(cur, alt); cur_h = nh; cur_w = nw;
                    conv2d_nhwc(cur, alt, up_w[s], up_b[s], true, B, cur_h, cur_w, cur_c, cur_c, cur_c, 3, 1, 1);
                    std::swap(cur, alt);
                }
            }
            {
                CnnGnParams gp { B, cur_h * cur_w, cur_c, gn_groups, 2, 1, 0, gn_eps };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:cur offset:0 atIndex:0]; [e setBuffer:Wt offset:cout_gn_w atIndex:1];
                [e setBuffer:Wt offset:cout_gn_b atIndex:2]; [e setBuffer:alt offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&gp length:sizeof(gp) atIndex:5];
                mb.disp_groupnorm(B, cur_c, gn_groups);
            }
            conv2d_nhwc(alt, cur, cout_w, cout_b, true, B, cur_h, cur_w, cur_c, out_c, out_c_pad, 3, 1, 1);
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_nhwc, [cur contents], (size_t)B * cur_h * cur_w * out_c * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

static ResBlockOffs load_res(tfp90::MetalBase& m, const std::string& p, int ci, int co, bool has_temb) {
    ResBlockOffs r; r.c_in = ci; r.c_out = co; r.has_skip = (ci != co) ? 1 : 0; r.has_temb = has_temb ? 1 : 0;
    r.gn1_w = m.off(p + "gn1.w"); r.gn1_b = m.off(p + "gn1.b");
    r.c1_w  = m.off(p + "c1.w");  r.c1_b  = m.off(p + "c1.b");
    if (has_temb) { r.t_w = m.off(p + "t.w"); r.t_b = m.off(p + "t.b"); }
    r.gn2_w = m.off(p + "gn2.w"); r.gn2_b = m.off(p + "gn2.b");
    r.c2_w  = m.off(p + "c2.w");  r.c2_b  = m.off(p + "c2.b");
    if (r.has_skip) { r.sk_w = m.off(p + "sk.w"); r.sk_b = m.off(p + "sk.b"); }
    return r;
}

static SpatialTfOffs load_stf(tfp90::MetalBase& m, const std::string& p, int c, int heads, int depth) {
    SpatialTfOffs tf; tf.c = c; tf.heads = heads; tf.head_dim = c / heads; tf.ff_dim = c * 4; tf.depth = depth;
    tf.gn_w = m.off(p + "gn.w"); tf.gn_b = m.off(p + "gn.b");
    tf.pin_w = m.off(p + "pin.w"); tf.pin_b = m.off(p + "pin.b");
    tf.pout_w = m.off(p + "pout.w"); tf.pout_b = m.off(p + "pout.b");
    tf.blocks.resize((size_t)depth);
    for (int i = 0; i < depth; ++i) {
        std::string bp = p + "B" + std::to_string(i) + ".";
        auto& b = tf.blocks[i];
        b.ln1_w = m.off(bp + "ln1.w"); b.ln1_b = m.off(bp + "ln1.b");
        b.sa_q = m.off(bp + "sa.q"); b.sa_k = m.off(bp + "sa.k"); b.sa_v = m.off(bp + "sa.v");
        b.sa_o = m.off(bp + "sa.o"); b.sa_ob = m.off(bp + "sa.ob");
        b.ln2_w = m.off(bp + "ln2.w"); b.ln2_b = m.off(bp + "ln2.b");
        b.xa_q = m.off(bp + "xa.q"); b.xa_k = m.off(bp + "xa.k"); b.xa_v = m.off(bp + "xa.v");
        b.xa_o = m.off(bp + "xa.o"); b.xa_ob = m.off(bp + "xa.ob");
        b.ln3_w = m.off(bp + "ln3.w"); b.ln3_b = m.off(bp + "ln3.b");
        b.ff1_w = m.off(bp + "ff1.w"); b.ff1_b = m.off(bp + "ff1.b");
        b.ff2_w = m.off(bp + "ff2.w"); b.ff2_b = m.off(bp + "ff2.b");
    }
    return tf;
}

} // namespace

extern "C" {
const char* tf_unet_sd_last_error() { return g_last_error.c_str(); }
void tf_unet_sd_destroy(void* h) { if (h) delete static_cast<UnetSdMetalEngine*>(h); }

void* tf_unet_sd_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new UnetSdMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_unet_sd.metal", "unet_sd", "tf_unet_sd_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_cnn_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->mode           = tfp90::j_int(c, "mode", 0);
        eng->in_c           = tfp90::j_int(c, "in_c", 4);
        eng->out_c          = tfp90::j_int(c, "out_c", 4);
        eng->out_c_pad      = tfp90::j_int(c, "out_c_pad", ((eng->out_c + 7) / 8) * 8);
        eng->ctx_dim        = tfp90::j_int(c, "ctx_dim", 768);
        eng->temb_in_dim    = tfp90::j_int(c, "temb_in_dim", 320);
        eng->temb_dim       = tfp90::j_int(c, "temb_dim", 1280);
        eng->add_emb_in_dim = tfp90::j_int(c, "add_emb_in_dim", 0);
        eng->gn_groups      = tfp90::j_int(c, "gn_groups", 32);
        eng->gn_eps         = tfp90::j_float(c, "gn_eps", 1e-5f);
        eng->mid_attn_heads = tfp90::j_int(c, "mid_attn_heads", 8);
        eng->mid_attn_depth = tfp90::j_int(c, "mid_attn_depth", 1);

        NSArray* sj = c[@"stages"];
        if (![sj isKindOfClass:[NSArray class]]) { g_last_error = "Missing stages"; delete eng; return nullptr; }
        for (NSDictionary* it in sj) {
            StageCfg s;
            s.c = tfp90::j_int(it, "c", 320); s.num_res = tfp90::j_int(it, "num_res", 2);
            s.has_attn = tfp90::j_int(it, "has_attn", 0); s.attn_depth = tfp90::j_int(it, "attn_depth", 1);
            s.attn_heads = tfp90::j_int(it, "attn_heads", 8);
            s.has_down = tfp90::j_int(it, "has_down", 0); s.has_up = tfp90::j_int(it, "has_up", 0);
            eng->stages.push_back(s);
        }

        auto& m = eng->mb;
        eng->cin_w = m.off("cin.w"); eng->cin_b = m.off("cin.b");
        eng->cout_gn_w = m.off("cout.gn.w"); eng->cout_gn_b = m.off("cout.gn.b");
        eng->cout_w = m.off("cout.w"); eng->cout_b = m.off("cout.b");
        int ns = (int)eng->stages.size();

        if (eng->mode == MODE_UNET) {
            eng->te1_w = m.off("te1.w"); eng->te1_b = m.off("te1.b");
            eng->te2_w = m.off("te2.w"); eng->te2_b = m.off("te2.b");
            if (eng->add_emb_in_dim > 0) {
                eng->ae1_w = m.off("ae1.w"); eng->ae1_b = m.off("ae1.b");
                eng->ae2_w = m.off("ae2.w"); eng->ae2_b = m.off("ae2.b");
            }
            eng->down_res.resize(ns); eng->down_tf.resize(ns); eng->down_w.resize(ns, 0); eng->down_b.resize(ns, 0);
            int cur_c = eng->stages[0].c;
            std::vector<int> skip_cs = { cur_c };
            for (int s = 0; s < ns; ++s) {
                const auto& st = eng->stages[s];
                for (int r = 0; r < st.num_res; ++r) {
                    std::string p = "D" + std::to_string(s) + ".R" + std::to_string(r) + ".";
                    eng->down_res[s].push_back(load_res(m, p, cur_c, st.c, true)); cur_c = st.c;
                    if (st.has_attn) {
                        std::string tp = "D" + std::to_string(s) + ".A" + std::to_string(r) + ".";
                        eng->down_tf[s].push_back(load_stf(m, tp, cur_c, st.attn_heads, st.attn_depth));
                    }
                    skip_cs.push_back(cur_c);
                }
                if (st.has_down) {
                    std::string dp = "D" + std::to_string(s) + ".dn.";
                    eng->down_w[s] = m.off(dp + "w"); eng->down_b[s] = m.off(dp + "b");
                    skip_cs.push_back(cur_c);
                }
            }
            eng->mid_r1 = load_res(m, "M.R0.", cur_c, cur_c, true);
            eng->mid_tf = load_stf(m, "M.A0.", cur_c, eng->mid_attn_heads, eng->mid_attn_depth);
            eng->mid_r2 = load_res(m, "M.R1.", cur_c, cur_c, true);
            eng->up_res.resize(ns); eng->up_tf.resize(ns); eng->up_w.resize(ns, 0); eng->up_b.resize(ns, 0);
            int sk = (int)skip_cs.size();
            for (int s = 0; s < ns; ++s) {
                const auto& st = eng->stages[ns - 1 - s];
                for (int r = 0; r < st.num_res + 1; ++r) {
                    int sc = skip_cs[--sk];
                    std::string p = "U" + std::to_string(s) + ".R" + std::to_string(r) + ".";
                    eng->up_res[s].push_back(load_res(m, p, cur_c + sc, st.c, true)); cur_c = st.c;
                    if (st.has_attn) {
                        std::string tp = "U" + std::to_string(s) + ".A" + std::to_string(r) + ".";
                        eng->up_tf[s].push_back(load_stf(m, tp, cur_c, st.attn_heads, st.attn_depth));
                    }
                }
                if (s < ns - 1) {
                    std::string up = "U" + std::to_string(s) + ".up.";
                    eng->up_w[s] = m.off_opt(up + "w"); eng->up_b[s] = m.off_opt(up + "b");
                }
            }
        } else {
            eng->has_pq = m.has_key("pq.w");
            eng->pq_w = m.off_opt("pq.w"); eng->pq_b = m.off_opt("pq.b");
            int cur_c = eng->stages[0].c;
            eng->mid_r1 = load_res(m, "M.R0.", cur_c, cur_c, false);
            eng->va_gn_w = m.off("M.A.gn.w"); eng->va_gn_b = m.off("M.A.gn.b");
            eng->va_q = m.off("M.A.q"); eng->va_qb = m.off("M.A.qb");
            eng->va_k = m.off("M.A.k"); eng->va_kb = m.off("M.A.kb");
            eng->va_v = m.off("M.A.v"); eng->va_vb = m.off("M.A.vb");
            eng->va_o = m.off("M.A.o"); eng->va_ob = m.off("M.A.ob");
            eng->mid_r2 = load_res(m, "M.R1.", cur_c, cur_c, false);
            eng->up_res.resize(ns); eng->up_w.resize(ns, 0); eng->up_b.resize(ns, 0);
            for (int s = 0; s < ns; ++s) {
                const auto& st = eng->stages[s];
                for (int r = 0; r < st.num_res; ++r) {
                    std::string p = "U" + std::to_string(s) + ".R" + std::to_string(r) + ".";
                    eng->up_res[s].push_back(load_res(m, p, cur_c, st.c, false)); cur_c = st.c;
                }
                if (st.has_up) {
                    std::string up = "U" + std::to_string(s) + ".up.";
                    eng->up_w[s] = m.off(up + "w"); eng->up_b[s] = m.off(up + "b");
                }
            }
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        m.init_im2col();
        eng->p_bias_act_res = m.pso_by4("cnn_bias_act_res_f32");
        eng->p_f32_to_f16   = m.pso_by4("cnn_f32_to_f16");
        eng->p_ln           = m.pso("cnn_layernorm_f32");
        m.init_groupnorm();
        eng->p_up           = m.pso_by4("cnn_upsample2d_f32");
        eng->p_concat2      = m.pso("cnn_concat2_f32");
        eng->p_sin          = m.pso("unet_sin_embed_f32");
        eng->p_add_temb     = m.pso("unet_add_temb_f32");
        eng->p_geglu        = m.pso("unet_geglu_f16");
        eng->p_attn         = m.pso("unet_mh_attn_f16");
        eng->p_wide_softmax = m.pso("unet_wide_softmax_f32_to_f16");
        eng->p_wide_out     = m.pso("unet_wide_out_f32_to_f16");
        eng->p_add_bias16   = m.pso("unet_add_bias_f16");
        eng->p_add_vec      = m.pso("unet_add_vec_f32");
        eng->p_copy         = m.pso("unet_copy_f32");
        return (void*)eng;
    }
}

int tf_unet_sd_forward(
    void* h, const float* x, const float* ts, const float* ctx, const float* add_emb,
    const float* ctrl_mid, int B, int H, int W, int S_ctx, float* out, double* ms)
{
    if (!h || !x || !ts || !ctx || !out) return -1;
    return static_cast<UnetSdMetalEngine*>(h)->forward_unet(x, ts, ctx, add_emb, ctrl_mid, B, H, W, S_ctx, out, ms);
}

int tf_unet_sd_vae_decode(
    void* h, const float* z, int B, int H, int W, float* out, double* ms)
{
    if (!h || !z || !out) return -1;
    return static_cast<UnetSdMetalEngine*>(h)->forward_vae_decode(z, B, H, W, out, ms);
}
}
