// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Swin Transformer & SegFormer Engine (tf_swin_segformer_engine.mm)
// Covers Package 14: Swin-T/S/B/L & SegFormer B0-B5.

#import "tf_metal_p90_rt.h"
#include "tf_segment.h"

namespace {

struct CnnIm2ColParams  { int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw; };
struct CnnDwConvParams  { int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, has_bias, act, write_f32, write_f16; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct CnnLnParams      { int M, C, write_f32, write_f16; float eps; };
struct CnnGapParams     { int B, HW, C, write_f32, write_f16; };
struct CnnUpParams      { int B, H_in, W_in, C, H_out, W_out, mode; };
struct CnnConcatParams  { int M, C1, C2; };
struct SwinRollParams    { int B, H, W, C, ws, shift; };
struct SwinRollPadParams { int B, H, W, Hp, Wp, C, ws, shift; };
struct SwinMdParams      { int M, D; };
struct SwinMhaParams     { int B_win, nW, Sq, Sk, H, Dh, has_rpb, has_mask; float scale; };
struct SwinMergeParams   { int B, H, W, C; };
struct SegFoldParams     { int B, H, W, C, h[4], w[4]; };
struct SwinLayoutParams  { int B, C, H, W, is_f16; };
struct SwinGemmParams    { int M, N, K, has_bias, has_res, act, write_f32, write_f16; };

constexpr int MODE_SWIN = 0;

struct SwinBlockOffs {
    int shift = 0; bool has_mask = false;
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, rpb = 0, mask = 0, proj_w = 0, proj_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};
struct SwinStageCfg {
    int dim = 96, depth = 2, heads = 3, mlp_dim = 384, win_size = 7, has_merge = 1;
    std::vector<SwinBlockOffs> blocks;
    NSUInteger m_ln_w = 0, m_ln_b = 0, m_fc_w = 0;
};
struct SegBlockOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, q_w = 0, q_b = 0, k_w = 0, k_b = 0, v_w = 0, v_b = 0, o_w = 0, o_b = 0;
    NSUInteger sr_w = 0, sr_b = 0, sr_ln_w = 0, sr_ln_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, dw_w = 0, dw_b = 0, fc2_w = 0, fc2_b = 0;
};
struct SegStageCfg {
    int c_in = 3, dim = 64, depth = 2, heads = 1, mlp_dim = 256, sr_ratio = 8, pk = 7, ps = 4, pp = 3;
    NSUInteger pe_w = 0, pe_b = 0, pe_ln_w = 0, pe_ln_b = 0, fin_ln_w = 0, fin_ln_b = 0, fold_w = 0;
    std::vector<SegBlockOffs> blocks;
};
// Why the kernels cannot run a model, nullptr for one that they take. The hook lets photos from 32 x 32 pixels on through.
static const char* unfit(const std::vector<SwinStageCfg>& swin, const std::vector<SegStageCfg>& seg) {
    auto heads_fit = [](int dim, int heads) { return heads > 0 && dim % heads == 0 && dim / heads <= 128; };
    for (const auto& s : swin)
        if (!heads_fit(s.dim, s.heads)) return "attention heads of more than 128 channels";
    int side = 32;
    for (const auto& s : seg) {
        if (!heads_fit(s.dim, s.heads)) return "attention heads of more than 128 channels";
        if (s.sr_ratio < 1 || s.pk < 1 || s.ps < 1 || s.pp < 0) return "a reduction, patch or stride below 1";
        side = (side + 2 * s.pp - s.pk) / s.ps + 1;
        if (side < s.sr_ratio) return "a reduction of the keys that is larger than the map of a small photo";
    }
    return nullptr;
}

static thread_local std::string g_last_error;

struct SwinSegMetalEngine {
    tfp90::MetalBase mb;
    tfmetal::M4Gemm m4;
    int mode = MODE_SWIN, in_c = 3, patch_size = 4, is_classifier = 1;

    ~SwinSegMetalEngine() { m4.destroy(); }
    int num_classes = 1000, num_classes_pad = 1000, dec_dim = 256;
    float ln_eps = 1e-5f, pe_ln_eps = 1e-5f, blk_ln_eps = 1e-5f, fin_ln_eps = 1e-5f;
    std::vector<SwinStageCfg> swin_stages;
    std::vector<SegStageCfg> seg_stages;
    std::unordered_map<uint64_t, id<MTLBuffer>> mask_cache;

    NSUInteger stem_w = 0, stem_b = 0, stem_ln_w = 0, stem_ln_b = 0;
    NSUInteger fin_ln_w = 0, fin_ln_b = 0, head_w = 0, head_b = 0, fold_scale = 0, fold_b = 0;

    id<MTLComputePipelineState> p_dwconv, p_bias_act_res, p_f32_to_f16, p_ln, p_gap, p_fold_head;
    id<MTLComputePipelineState> p_roll_part, p_unpart_unroll, p_roll_part_pad, p_unpart_unroll_pad;
    id<MTLComputePipelineState> p_split_qkv, p_add_b16, p_win_mha, p_patch_merge, p_gemm_epi, p_gemm_epi_32;
    id<MTLComputePipelineState> p_nchw_to_nhwc, p_nhwc_to_nchw, p_seg_dw3x3;

    static inline int ln_tpg(int C) {
        if ((C & 3) == 0 && C <= 256) return 32;
        return (C >= 512) ? 256 : 128;
    }

    void gemm_epi(id<MTLBuffer> A, NSUInteger a_off, id<MTLBuffer> W, NSUInteger w_off,
                  id<MTLBuffer> bias_b, NSUInteger b_off, bool has_bias,
                  id<MTLBuffer> res_b, bool has_res,
                  id<MTLBuffer> dst32, id<MTLBuffer> dst16,
                  int M, int N, int K, int act, bool w32, bool w16) {
        id<MTLComputeCommandEncoder> e = mb.cenc();
        if (m4.ready) {
            if (w16 && !w32 && !has_res && (act == 0 || act == 3)) {
                const int epi = (act == 3) ? tfmetal::M4_EPI_GELU_EXACT : tfmetal::M4_EPI_STORE;
                if (m4.encode(e, A, a_off, W, w_off, has_bias ? bias_b : mb.dummy, has_bias ? b_off : 0, has_bias,
                              dst16, 0, M, N, K, epi, 1.0f, false, true)) return;
            } else if (w32 && !w16 && !has_res && act == 0) {
                if (m4.encode(e, A, a_off, W, w_off, has_bias ? bias_b : mb.dummy, has_bias ? b_off : 0, has_bias,
                              dst32, 0, M, N, K, tfmetal::M4_EPI_FLOAT, 1.0f, false, true)) return;
            } else if (w32 && !w16 && has_res && res_b == dst32 && act == 0) {
                if (m4.encode(e, A, a_off, W, w_off, has_bias ? bias_b : mb.dummy, has_bias ? b_off : 0, has_bias,
                              dst32, 0, M, N, K, tfmetal::M4_EPI_RESIDUAL, 1.0f, false, true)) return;
            }
        }
        SwinGemmParams gp { M, N, K, has_bias ? 1 : 0, has_res ? 1 : 0, act, w32 ? 1 : 0, w16 ? 1 : 0 };
        [e setBuffer:A offset:a_off atIndex:0];
        [e setBuffer:W offset:w_off atIndex:1];
        [e setBuffer:has_bias ? bias_b : mb.dummy offset:has_bias ? b_off : 0 atIndex:2];
        [e setBuffer:has_res ? res_b : mb.dummy offset:0 atIndex:3];
        [e setBuffer:w32 ? dst32 : mb.dummy offset:0 atIndex:4];
        [e setBuffer:w16 ? dst16 : mb.dummy offset:0 atIndex:5];
        [e setBytes:&gp length:sizeof(gp) atIndex:6];
        if (M <= 64) {
            mb.disp_groups(p_gemm_epi_32, (N + 63) / 64, (M + 31) / 32, 1, 128);
        } else {
            mb.disp_groups(p_gemm_epi, (N + 63) / 64, (M + 63) / 64, 1, 128);
        }
    }

    id<MTLBuffer> b_in = nil, b_a = nil, b_b = nil, b_c = nil, b_col = nil, b_tmp = nil;
    id<MTLBuffer> b_qkv = nil, b_q = nil, b_k = nil, b_v = nil, b_ao = nil;
    id<MTLBuffer> b_seg_f[4] = {nil, nil, nil, nil};
    id<MTLBuffer> b_io_in = nil, b_io_out = nil;
    size_t cap_act = 0, cap_io_in = 0, cap_io_out = 0;

    id<MTLBuffer> alloc_private(size_t bytes) { return mb.alloc_private(bytes); }

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_act = 0;
        mb.drop({ &b_in, &b_a, &b_b, &b_c, &b_col, &b_tmp, &b_qkv, &b_q, &b_k, &b_v, &b_ao, &b_seg_f[0], &b_seg_f[1], &b_seg_f[2], &b_seg_f[3],
                  &b_io_in, &b_io_out });
        return -1;
    }

    void ensure_bufs(size_t act_bytes) {
        if (cap_act >= act_bytes) return;
        cap_act = act_bytes;
        b_in = mb.alloc(act_bytes);
        b_a = mb.alloc(act_bytes);
        b_b = mb.alloc(act_bytes);
        b_c = alloc_private(act_bytes);
        b_col = alloc_private(act_bytes * 4);
        b_tmp = alloc_private(act_bytes * 4);
        b_qkv = alloc_private(act_bytes * 3);
        b_q = alloc_private(act_bytes);
        b_k = alloc_private(act_bytes);
        b_v = alloc_private(act_bytes);
        b_ao = alloc_private(act_bytes);
        for (int i = 0; i < 4; ++i) b_seg_f[i] = alloc_private(act_bytes);
    }

    // The buffers of a SegFormer call, with those of the input and the output where they are turned. false: the GPU has no room.
    bool reserve_segformer(int B, int H, int W, size_t in_bytes, size_t out_bytes) {
        int h = H, w = W, from = in_c;
        size_t cells = 0, f[4] = {};
        size_t a = (size_t)B * H * W * in_c * 4, b = 0, sr = 0, col = 0, q = 0, kv = 0;
        for (size_t s = 0; s < 4; ++s) {
            const auto& st = seg_stages[s];
            h = (h + 2 * st.pp - st.pk) / st.ps + 1;
            w = (w + 2 * st.pp - st.pk) / st.ps + 1;
            const size_t M = (size_t)B * h * w, D = (size_t)st.dim, keys = (size_t)B * (h / st.sr_ratio) * (w / st.sr_ratio), mlp = (size_t)st.mlp_dim;
            if (s == 0) cells = M;
            a = std::max(a, M * D * 4);
            b = std::max({b, M * D * 4, M * mlp * 4});
            sr = std::max(sr, keys * D * 4);
            col = std::max({col, M * st.pk * st.pk * from * 2, M * D * 2, M * mlp * 2});
            q = std::max(q, M * D * 2);
            kv = std::max(kv, keys * D * 2);
            f[s] = M * dec_dim * 4;
            from = st.dim;
        }
        a = std::max(a, cells * num_classes * 4);
        col = std::max(col, cells * dec_dim * 2);
        return mb.reserve({{&b_a, a, true}, {&b_b, b}, {&b_c, sr}, {&b_col, col}, {&b_q, q}, {&b_ao, q}, {&b_k, kv}, {&b_v, kv}, {&b_seg_f[0], f[0]},
                           {&b_seg_f[1], f[1]}, {&b_seg_f[2], f[2]}, {&b_seg_f[3], f[3]}, {&b_io_in, in_bytes, true}, {&b_io_out, out_bytes, true}});
    }
    size_t segformer_outputs(int B, int H, int W) const {
        const auto& st = seg_stages[0];
        return (size_t)B * ((H + 2 * st.pp - st.pk) / st.ps + 1) * ((W + 2 * st.pp - st.pk) / st.ps + 1) * num_classes;
    }

    id<MTLBuffer> get_or_build_mask(int Hp, int Wp, int ws, int shift) {
        if (shift <= 0) return nil;
        uint64_t k = ((uint64_t)(uint16_t)Hp << 48) | ((uint64_t)(uint16_t)Wp << 32)
                   | ((uint64_t)(uint16_t)ws << 16) | (uint64_t)(uint16_t)shift;
        auto it = mask_cache.find(k);
        if (it != mask_cache.end()) return it->second;
        int nw_h = Hp / ws, nw_w = Wp / ws, nW = nw_h * nw_w, Sw = ws * ws;
        size_t total = (size_t)nW * Sw * Sw;
        id<MTLBuffer> buf = mb.alloc(total * sizeof(float));
        if (!buf) return nil; // and the pass will not run
        float* h_mask = static_cast<float*>([buf contents]);
        std::vector<int> reg((size_t)Sw);
        for (int wy = 0; wy < nw_h; ++wy) {
            for (int wx = 0; wx < nw_w; ++wx) {
                for (int ly = 0; ly < ws; ++ly) {
                    int y = wy * ws + ly;
                    int hr = (y < Hp - ws) ? 0 : ((y < Hp - shift) ? 1 : 2);
                    for (int lx = 0; lx < ws; ++lx) {
                        int x = wx * ws + lx;
                        int wr = (x < Wp - ws) ? 0 : ((x < Wp - shift) ? 1 : 2);
                        reg[(size_t)(ly * ws + lx)] = hr * 3 + wr;
                    }
                }
                size_t wbase = (size_t)(wy * nw_w + wx) * Sw * Sw;
                for (int i = 0; i < Sw; ++i) {
                    int ri = reg[(size_t)i];
                    float* row = h_mask + wbase + (size_t)i * Sw;
                    for (int j = 0; j < Sw; ++j) row[j] = (ri != reg[(size_t)j]) ? -100.0f : 0.0f;
                }
            }
        }
        if (mask_cache.size() >= 64) mask_cache.clear();
        mask_cache[k] = buf;
        return buf;
    }

    int forward_swin_impl(const void* img_ptr, bool x_is_nchw, bool x_is_f16,
                          int B, int H, int W, void* out_ptr, bool out_is_f16,
                          int* out_tokens, int* out_dim, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (H <= 0 || W <= 0 || (H % patch_size) != 0 || (W % patch_size) != 0) {
                g_last_error = "swin H/W must be positive multiples of patch_size";
                return -1;
            }
            int H0 = H / patch_size, W0 = W / patch_size;
            size_t max_act = (size_t)H * W * std::max(in_c, 4);
            int sh_chk = H0, sw_chk = W0;
            for (const auto& s : swin_stages) {
                int ws = s.win_size;
                int hp = ((sh_chk + ws - 1) / ws) * ws;
                int wp = ((sw_chk + ws - 1) / ws) * ws;
                max_act = std::max(max_act, (size_t)hp * wp * std::max({s.dim, s.mlp_dim, 16}));
                if (s.has_merge) { sh_chk = (sh_chk + 1) >> 1; sw_chk = (sw_chk + 1) >> 1; }
            }
            max_act = std::max(max_act, (size_t)num_classes_pad);
            ensure_bufs((size_t)B * max_act * 4);
            id<MTLBuffer> Wt = mb.weights.buf;
            size_t in_bytes = (size_t)B * H * W * in_c * (x_is_f16 ? 2 : 4);
            if (x_is_nchw) mb.ensure_buf(b_io_in, cap_io_in, in_bytes);
            if (!mb.has_room(g_last_error)) return failed();
            if (x_is_nchw) {
                std::memcpy([b_io_in contents], img_ptr, in_bytes);
            } else {
                std::memcpy([b_in contents], img_ptr, in_bytes);
            }

            mb.begin_pass();
            if (x_is_nchw) {
                SwinLayoutParams lp { B, in_c, H, W, x_is_f16 ? 1 : 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_io_in offset:0 atIndex:0];
                [e setBuffer:b_in offset:0 atIndex:1];
                [e setBytes:&lp length:sizeof(lp) atIndex:2];
                mb.disp_threads_1d(p_nchw_to_nhwc, (in_c == 3) ? (B * H * W) : (B * in_c * H * W));
            }
            int cur_h = H0, cur_w = W0, cur_c = swin_stages[0].dim, M0 = B * cur_h * cur_w;
            {
                int K = patch_size * patch_size * in_c;
                CnnIm2ColParams ip { B, H, W, in_c, cur_h, cur_w, patch_size, patch_size, patch_size, patch_size, 0, 0, 1, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_in offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&ip length:sizeof(ip) atIndex:2];
                mb.disp_im2col(K, M0, in_c);
                gemm_epi(b_col, 0, Wt, stem_w, Wt, stem_b, true, mb.dummy, false, b_b, mb.dummy, M0, cur_c, K, 0, true, false);
                CnnLnParams lp { M0, cur_c, 1, 0, ln_eps };
                e = mb.cenc();
                [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:Wt offset:stem_ln_w atIndex:1];
                [e setBuffer:Wt offset:stem_ln_b atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                mb.disp_groups(p_ln, M0, 1, 1, ln_tpg(cur_c));
            }
            for (size_t s = 0; s < swin_stages.size(); ++s) {
                const auto& st = swin_stages[s];
                int D = st.dim, Hh = st.heads, Dh = D / Hh, ws = st.win_size;
                float sc = 1.0f / std::sqrt((float)Dh);
                int tpg = ln_tpg(D);
                int Hp = ((cur_h + ws - 1) / ws) * ws;
                int Wp = ((cur_w + ws - 1) / ws) * ws;
                bool padded = (Hp != cur_h || Wp != cur_w);
                int M_s = B * cur_h * cur_w, M_p = B * Hp * Wp;
                int nW = (Hp / ws) * (Wp / ws), B_win = B * nW, Sw = ws * ws;
                for (int b = 0; b < st.depth; ++b) {
                    const auto& blk = st.blocks[b];
                    int eff_shift = (blk.has_mask && !padded) ? blk.shift : ((std::min(cur_h, cur_w) > ws) ? blk.shift : 0);
                    {
                        CnnLnParams lp { M_s, D, 0, 1, ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ln1_w atIndex:1];
                        [e setBuffer:Wt offset:blk.ln1_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, M_s, 1, 1, tpg);
                        if (padded) {
                            SwinRollPadParams rp { B, cur_h, cur_w, Hp, Wp, D, ws, eff_shift };
                            [e setBuffer:b_col offset:0 atIndex:0]; [e setBuffer:b_ao offset:0 atIndex:1];
                            [e setBytes:&rp length:sizeof(rp) atIndex:2];
                            mb.disp_threads_2d(p_roll_part_pad, D, M_p);
                        } else {
                            SwinRollParams rp { B, cur_h, cur_w, D, ws, eff_shift };
                            [e setBuffer:b_col offset:0 atIndex:0]; [e setBuffer:b_ao offset:0 atIndex:1];
                            [e setBytes:&rp length:sizeof(rp) atIndex:2];
                            mb.disp_threads_2d(p_roll_part, D, M_s);
                        }
                    }
                    gemm_epi(b_ao, 0, Wt, blk.qkv_w, Wt, blk.qkv_b, true, mb.dummy, false, mb.dummy, b_qkv, M_p, 3 * D, D, 0, false, true);
                    {
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        bool use_m = (eff_shift > 0);
                        id<MTLBuffer> mask_buf = nil;
                        NSUInteger mask_off = 0;
                        if (use_m) {
                            if (blk.has_mask && !padded) {
                                mask_buf = Wt;
                                mask_off = blk.mask;
                            } else {
                                mask_buf = get_or_build_mask(Hp, Wp, ws, eff_shift);
                                mask_off = 0;
                            }
                        }
                        auto ap = tfp90::TiledAttnParams::packed(B_win, Sw, Hh, Dh, sc, false);
                        ap.has_table = 1; ap.masks = use_m ? nW : 0;
                        if (!mb.tiled_attn(Dh, ap, {b_qkv}, {b_qkv, (NSUInteger)D * 2}, {b_qkv, (NSUInteger)D * 4}, {b_ao},
                                           {Wt, blk.rpb}, use_m ? tfp90::Slice{mask_buf, mask_off} : tfp90::Slice{})) {
                            SwinMdParams sp { M_p, D };
                            [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                            [e setBuffer:b_q offset:0 atIndex:2]; [e setBuffer:b_k offset:0 atIndex:3];
                            [e setBuffer:b_v offset:0 atIndex:4]; [e setBytes:&sp length:sizeof(sp) atIndex:5];
                            mb.disp_threads_2d(p_split_qkv, D, M_p);
                            SwinMhaParams mp { B_win, nW, Sw, Sw, Hh, Dh, 1, use_m ? 1 : 0, sc };
                            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                            [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:Wt offset:blk.rpb atIndex:3];
                            [e setBuffer:use_m ? mask_buf : mb.dummy offset:use_m ? mask_off : 0 atIndex:4];
                            [e setBuffer:b_ao offset:0 atIndex:5]; [e setBytes:&mp length:sizeof(mp) atIndex:6];
                            mb.disp_groups(p_win_mha, (Sw + 3) / 4, Hh, B_win, 128);
                        }
                        if (padded) {
                            SwinRollPadParams rp { B, cur_h, cur_w, Hp, Wp, D, ws, eff_shift };
                            [e setBuffer:b_ao offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                            [e setBytes:&rp length:sizeof(rp) atIndex:2];
                            mb.disp_threads_2d(p_unpart_unroll_pad, D, M_s);
                        } else {
                            SwinRollParams rp { B, cur_h, cur_w, D, ws, eff_shift };
                            [e setBuffer:b_ao offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                            [e setBytes:&rp length:sizeof(rp) atIndex:2];
                            mb.disp_threads_2d(p_unpart_unroll, D, M_s);
                        }
                    }
                    gemm_epi(b_col, 0, Wt, blk.proj_w, Wt, blk.proj_b, true, b_a, true, b_a, mb.dummy, M_s, D, D, 0, true, false);
                    {
                        CnnLnParams lp { M_s, D, 0, 1, ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ln2_w atIndex:1];
                        [e setBuffer:Wt offset:blk.ln2_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, M_s, 1, 1, tpg);
                    }
                    gemm_epi(b_col, 0, Wt, blk.fc1_w, Wt, blk.fc1_b, true, mb.dummy, false, mb.dummy, b_tmp, M_s, st.mlp_dim, D, 3, false, true);
                    gemm_epi(b_tmp, 0, Wt, blk.fc2_w, Wt, blk.fc2_b, true, b_a, true, b_a, mb.dummy, M_s, D, st.mlp_dim, 0, true, false);
                }
                if (st.has_merge) {
                    int nh = (cur_h + 1) >> 1, nw = (cur_w + 1) >> 1, Mm = B * nh * nw, D4 = 4 * D, D2 = 2 * D;
                    {
                        SwinMergeParams mp { B, cur_h, cur_w, D };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:b_b offset:0 atIndex:1];
                        [e setBytes:&mp length:sizeof(mp) atIndex:2];
                        mb.disp_threads_2d(p_patch_merge, D, Mm);
                        CnnLnParams lp { Mm, D4, 0, 1, ln_eps };
                        [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:Wt offset:st.m_ln_w atIndex:1];
                        [e setBuffer:Wt offset:st.m_ln_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, Mm, 1, 1, 256);
                    }
                    gemm_epi(b_col, 0, Wt, st.m_fc_w, mb.dummy, 0, false, mb.dummy, false, b_a, mb.dummy, Mm, D2, D4, 0, true, false);
                    cur_h = nh; cur_w = nw; cur_c = D2;
                }
            }
            int HW = cur_h * cur_w, Mf = B * HW;
            int res_tokens = is_classifier ? 1 : HW;
            int res_dim = is_classifier ? num_classes : cur_c;
            size_t out_elems = (size_t)B * res_tokens * res_dim;
            {
                CnnLnParams lp { Mf, cur_c, 1, 0, ln_eps };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:fin_ln_w atIndex:1];
                [e setBuffer:Wt offset:fin_ln_b atIndex:2]; [e setBuffer:b_b offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                mb.disp_groups(p_ln, Mf, 1, 1, 256);
            }
            if (is_classifier) {
                {
                    CnnGapParams gp { B, HW, cur_c, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:mb.dummy offset:0 atIndex:1];
                    [e setBuffer:b_col offset:0 atIndex:2]; [e setBytes:&gp length:sizeof(gp) atIndex:3];
                    mb.disp_threads_2d(p_gap, cur_c, B, 64, 1);
                }
                if (m4.ready && num_classes == num_classes_pad &&
                    m4.encode(mb.cenc(), b_col, 0, Wt, head_w, Wt, head_b, true,
                              b_b, 0, B, num_classes, cur_c, tfmetal::M4_EPI_FLOAT, 1.0f, false, true)) {
                    // fused directly into b_b with zero encoder split
                } else {
                    if (!m4.ready || !m4.encode(mb.cenc(), b_col, 0, Wt, head_w, mb.dummy, 0, false,
                                                b_tmp, 0, B, num_classes_pad, cur_c, tfmetal::M4_EPI_FLOAT, 1.0f, false, true)) {
                        mb.gemm_nt(b_col, 0, Wt, head_w, b_tmp, 0, B, num_classes_pad, cur_c, true);
                    }
                    CnnBiasActParams bp { B, num_classes, num_classes_pad, 1, 0, 0, 0, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:head_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_b offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, num_classes, B);
                }
            }
            if (out_is_f16) {
                mb.ensure_buf(b_io_out, cap_io_out, out_elems * 2);
                int tot = (int)out_elems;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_b offset:0 atIndex:0];
                [e setBuffer:b_io_out offset:0 atIndex:1];
                [e setBytes:&tot length:4 atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, tot);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            const void* src_out = out_is_f16 ? [b_io_out contents] : [b_b contents];
            std::memcpy(out_ptr, src_out, out_elems * (out_is_f16 ? 2 : 4));
            if (out_tokens) *out_tokens = res_tokens;
            if (out_dim) *out_dim = res_dim;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_swin(const float* img_nhwc, int B, int H, int W, float* out_logits, double* out_ms) {
        return forward_swin_impl(img_nhwc, false, false, B, H, W, out_logits, false, nullptr, nullptr, out_ms);
    }

    int forward_segformer_impl(const void* img_ptr, bool x_is_nchw, bool x_is_f16,
                               int B, int H, int W, void* out_seg, bool out_is_nchw, bool out_is_f16,
                               int* out_h, int* out_w, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int H4 = (H + 2 * seg_stages[0].pp - seg_stages[0].pk) / seg_stages[0].ps + 1;
            int W4 = (W + 2 * seg_stages[0].pp - seg_stages[0].pk) / seg_stages[0].ps + 1;
            id<MTLBuffer> Wt = mb.weights.buf;
            const size_t in_bytes = (size_t)B * H * W * in_c * (x_is_f16 ? 2 : 4), out_elems = segformer_outputs(B, H, W);
            if (!reserve_segformer(B, H, W, x_is_nchw ? in_bytes : 0, out_is_nchw || out_is_f16 ? out_elems * (out_is_f16 ? 2 : 4) : 0)) {
                g_last_error = "No memory on the GPU for this batch";
                return failed();
            }
            std::memcpy([(x_is_nchw ? b_io_in : b_a) contents], img_ptr, in_bytes);

            mb.begin_pass();
            if (x_is_nchw) {
                SwinLayoutParams lp { B, in_c, H, W, x_is_f16 ? 1 : 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_io_in offset:0 atIndex:0];
                [e setBuffer:b_a offset:0 atIndex:1];
                [e setBytes:&lp length:sizeof(lp) atIndex:2];
                mb.disp_threads_1d(p_nchw_to_nhwc, (in_c == 3) ? (B * H * W) : (B * in_c * H * W));
            }
            int cur_h = H, cur_w = W, cur_c = in_c, ns = (int)seg_stages.size();
            SegFoldParams fold { B, H4, W4, dec_dim, {}, {} };
            for (int s = 0; s < ns; ++s) {
                const auto& st = seg_stages[s];
                int nh = (cur_h + 2 * st.pp - st.pk) / st.ps + 1;
                int nw = (cur_w + 2 * st.pp - st.pk) / st.ps + 1;
                int M = B * nh * nw, D = st.dim, K_pe = st.pk * st.pk * cur_c;
                int tpg = ln_tpg(D);
                {
                    CnnIm2ColParams ip { B, cur_h, cur_w, cur_c, nh, nw, st.pk, st.pk, st.ps, st.ps, st.pp, st.pp, 1, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                    [e setBytes:&ip length:sizeof(ip) atIndex:2];
                    mb.disp_im2col(K_pe, M, cur_c);
                    gemm_epi(b_col, 0, Wt, st.pe_w, Wt, st.pe_b, true, mb.dummy, false, b_b, mb.dummy, M, D, K_pe, 0, true, false);
                    CnnLnParams lp { M, D, 1, 0, pe_ln_eps };
                    e = mb.cenc();
                    [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:Wt offset:st.pe_ln_w atIndex:1];
                    [e setBuffer:Wt offset:st.pe_ln_b atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M, 1, 1, tpg);
                }
                cur_h = nh; cur_w = nw; cur_c = D;
                int HW = cur_h * cur_w, Hh = st.heads, Dh = D / Hh;
                float sc = 1.0f / std::sqrt((float)Dh);

                for (int b = 0; b < st.depth; ++b) {
                    const auto& blk = st.blocks[b];
                    {
                        CnnLnParams lp { M, D, 1, 1, blk_ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ln1_w atIndex:1];
                        [e setBuffer:Wt offset:blk.ln1_b atIndex:2]; [e setBuffer:b_b offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, M, 1, 1, tpg);
                    }
                    gemm_epi(b_col, 0, Wt, blk.q_w, Wt, blk.q_b, true, mb.dummy, false, mb.dummy, b_q, M, D, D, 0, false, true);
                    int Sk = HW, Mk = M;
                    if (st.sr_ratio > 1) {
                        int sr = st.sr_ratio, sh = cur_h / sr, sw = cur_w / sr;
                        Sk = sh * sw; Mk = B * Sk; int Ksr = sr * sr * D;
                        CnnIm2ColParams ip { B, cur_h, cur_w, D, sh, sw, sr, sr, sr, sr, 0, 0, 1, 1 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_b offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                        [e setBytes:&ip length:sizeof(ip) atIndex:2];
                        mb.disp_im2col(Ksr, Mk, D);
                        gemm_epi(b_col, 0, Wt, blk.sr_w, Wt, blk.sr_b, true, mb.dummy, false, b_c, mb.dummy, Mk, D, Ksr, 0, true, false);
                        CnnLnParams lp { Mk, D, 0, 1, blk_ln_eps };
                        e = mb.cenc();
                        [e setBuffer:b_c offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.sr_ln_w atIndex:1];
                        [e setBuffer:Wt offset:blk.sr_ln_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, Mk, 1, 1, tpg);
                    }
                    gemm_epi(b_col, 0, Wt, blk.k_w, Wt, blk.k_b, true, mb.dummy, false, mb.dummy, b_k, Mk, D, D, 0, false, true);
                    gemm_epi(b_col, 0, Wt, blk.v_w, Wt, blk.v_b, true, mb.dummy, false, mb.dummy, b_v, Mk, D, D, 0, false, true);
                    {
                        if (!mb.tiled_attn(Dh, tfp90::TiledAttnParams::rows(B, HW, Sk, Hh, Dh, sc), {b_q}, {b_k}, {b_v}, {b_ao})) {
                            SwinMhaParams mp { B, 0, HW, Sk, Hh, Dh, 0, 0, sc };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                            [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                            [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_ao offset:0 atIndex:5];
                            [e setBytes:&mp length:sizeof(mp) atIndex:6];
                            mb.disp_groups(p_win_mha, (HW + 3) / 4, Hh, B, 128);
                        }
                    }
                    gemm_epi(b_ao, 0, Wt, blk.o_w, Wt, blk.o_b, true, b_a, true, b_a, mb.dummy, M, D, D, 0, true, false);
                    {
                        CnnLnParams lp { M, D, 0, 1, blk_ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ln2_w atIndex:1];
                        [e setBuffer:Wt offset:blk.ln2_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, M, 1, 1, tpg);
                    }
                    // FP32 as far as the GELU, which is one rounding to FP16 less.
                    gemm_epi(b_col, 0, Wt, blk.fc1_w, Wt, blk.fc1_b, true, mb.dummy, false, b_b, mb.dummy, M, st.mlp_dim, D, 0, true, false);
                    {
                        const bool by4 = (st.mlp_dim & 3) == 0;
                        CnnDwConvParams dp { B, cur_h, cur_w, st.mlp_dim, cur_h, cur_w, 3, 3, 1, 1, 1, 1, 1, 3, 0, 1 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_b offset:0 atIndex:0];
                        [e setBuffer:Wt offset:blk.dw_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&dp length:sizeof(dp) atIndex:5];
                        mb.disp_dwconv(by4 ? p_seg_dw3x3 : p_dwconv, blk.dw_w, st.mlp_dim, 9, M);
                    }
                    gemm_epi(b_col, 0, Wt, blk.fc2_w, Wt, blk.fc2_b, true, b_a, true, b_a, mb.dummy, M, D, st.mlp_dim, 0, true, false);
                }
                {
                    CnnLnParams lp { M, D, 1, 1, fin_ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_a offset:0 atIndex:0]; [e setBuffer:Wt offset:st.fin_ln_w atIndex:1];
                    [e setBuffer:Wt offset:st.fin_ln_b atIndex:2]; [e setBuffer:b_a offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M, 1, 1, tpg);
                }
                gemm_epi(b_col, 0, Wt, st.fold_w, mb.dummy, 0, false, mb.dummy, false, b_seg_f[s], mb.dummy, M, dec_dim, D, 0, true, false);
                fold.h[s] = cur_h; fold.w[s] = cur_w;
            }
            int M4 = B * H4 * W4, dd = dec_dim;
            {
                id<MTLComputeCommandEncoder> e = mb.cenc();
                for (NSUInteger k = 0; k < 4; ++k) [e setBuffer:b_seg_f[k] offset:0 atIndex:k];
                [e setBuffer:Wt offset:fold_scale atIndex:4]; [e setBuffer:Wt offset:fold_b atIndex:5];
                [e setBuffer:b_col offset:0 atIndex:6]; [e setBytes:&fold length:sizeof(fold) atIndex:7];
                mb.disp_threads_2d(p_fold_head, dd / 4, M4);
            }
            gemm_epi(b_col, 0, Wt, head_w, Wt, head_b, true, mb.dummy, false, b_a, mb.dummy, M4, num_classes, dd, 0, true, false);
            if (out_is_nchw) {
                SwinLayoutParams lp { B, num_classes, H4, W4, out_is_f16 ? 1 : 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_a offset:0 atIndex:0];
                [e setBuffer:b_io_out offset:0 atIndex:1];
                [e setBytes:&lp length:sizeof(lp) atIndex:2];
                mb.disp_threads_1d(p_nhwc_to_nchw, (int)out_elems);
            } else if (out_is_f16) {
                int tot = (int)out_elems;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_a offset:0 atIndex:0];
                [e setBuffer:b_io_out offset:0 atIndex:1];
                [e setBytes:&tot length:4 atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, tot);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            const void* src_out = (out_is_nchw || out_is_f16) ? [b_io_out contents] : [b_a contents];
            std::memcpy(out_seg, src_out, out_elems * (out_is_f16 ? 2 : 4));
            if (out_h) *out_h = H4;
            if (out_w) *out_w = W4;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    int forward_segformer(const float* img_nhwc, int B, int H, int W, float* out_seg, int* out_h, int* out_w, double* out_ms) {
        return forward_segformer_impl(img_nhwc, false, false, B, H, W, out_seg, false, false, out_h, out_w, out_ms);
    }
};

} // namespace

extern "C" {
const char* tf_swin_segformer_last_error() { return g_last_error.c_str(); }
void tf_swin_segformer_destroy(void* h) { if (h) delete static_cast<SwinSegMetalEngine*>(h); }

void* tf_swin_segformer_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new SwinSegMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_swin_segformer.metal", "swin_segformer", "tf_swin_segformer_metal.metallib",
                          {"tf_metal_cnn_core.metal", "tf_metal_attn.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->mode            = tfp90::j_int(c, "mode", 0);
        eng->in_c            = tfp90::j_int(c, "in_c", 3);
        eng->patch_size      = tfp90::j_int(c, "patch_size", 4);
        eng->is_classifier   = tfp90::j_int(c, "is_classifier", 1);
        eng->num_classes     = tfp90::j_int(c, "num_classes", 1000);
        eng->num_classes_pad = tfp90::j_int(c, "num_classes_pad", ((eng->num_classes + 7) / 8) * 8);
        eng->dec_dim         = tfp90::j_int(c, "dec_dim", 256);
        eng->ln_eps          = tfp90::j_float(c, "ln_eps", 1e-5f);
        eng->pe_ln_eps       = tfp90::j_float(c, "pe_ln_eps", eng->ln_eps);
        eng->blk_ln_eps      = tfp90::j_float(c, "blk_ln_eps", eng->ln_eps);
        eng->fin_ln_eps      = tfp90::j_float(c, "fin_ln_eps", eng->ln_eps);
        NSArray* sj = c[@"stages"];
        if (![sj isKindOfClass:[NSArray class]]) { g_last_error = "Missing stages"; delete eng; return nullptr; }
        auto& m = eng->mb;
        if (eng->mode == MODE_SWIN) {
            for (NSDictionary* it in sj) {
                SwinStageCfg s;
                s.dim = tfp90::j_int(it, "dim", 96); s.depth = tfp90::j_int(it, "depth", 2);
                s.heads = tfp90::j_int(it, "heads", 3); s.mlp_dim = tfp90::j_int(it, "mlp_dim", s.dim * 4);
                s.win_size = tfp90::j_int(it, "win_size", 7); s.has_merge = tfp90::j_int(it, "has_merge", 0);
                eng->swin_stages.push_back(s);
            }
            eng->stem_w = m.off("stem.w"); eng->stem_b = m.off("stem.b");
            eng->stem_ln_w = m.off("stem.ln.w"); eng->stem_ln_b = m.off("stem.ln.b");
            for (size_t s = 0; s < eng->swin_stages.size(); ++s) {
                auto& st = eng->swin_stages[s]; st.blocks.resize((size_t)st.depth);
                for (int b = 0; b < st.depth; ++b) {
                    auto& blk = st.blocks[b]; blk.shift = (b % 2 == 1) ? (st.win_size / 2) : 0;
                    std::string p = "S" + std::to_string(s) + ".B" + std::to_string(b) + ".";
                    blk.ln1_w = m.off(p + "ln1.w"); blk.ln1_b = m.off(p + "ln1.b");
                    blk.qkv_w = m.off(p + "qkv.w"); blk.qkv_b = m.off(p + "qkv.b");
                    blk.rpb = m.off(p + "rpb");
                    blk.has_mask = m.has_key(p + "mask"); blk.mask = m.off_opt(p + "mask");
                    blk.proj_w = m.off(p + "proj.w"); blk.proj_b = m.off(p + "proj.b");
                    blk.ln2_w = m.off(p + "ln2.w"); blk.ln2_b = m.off(p + "ln2.b");
                    blk.fc1_w = m.off(p + "fc1.w"); blk.fc1_b = m.off(p + "fc1.b");
                    blk.fc2_w = m.off(p + "fc2.w"); blk.fc2_b = m.off(p + "fc2.b");
                }
                if (st.has_merge) {
                    std::string mp = "S" + std::to_string(s) + ".M.";
                    st.m_ln_w = m.off(mp + "ln.w"); st.m_ln_b = m.off(mp + "ln.b"); st.m_fc_w = m.off(mp + "fc.w");
                }
            }
            eng->fin_ln_w = m.off("fin.ln.w"); eng->fin_ln_b = m.off("fin.ln.b");
            if (eng->is_classifier) {
                eng->head_w = m.off("head.w"); eng->head_b = m.off("head.b");
            }
        } else {
            for (NSDictionary* it in sj) {
                SegStageCfg s;
                s.c_in = tfp90::j_int(it, "c_in", 3); s.dim = tfp90::j_int(it, "dim", 64);
                s.depth = tfp90::j_int(it, "depth", 2); s.heads = tfp90::j_int(it, "heads", 1);
                s.mlp_dim = tfp90::j_int(it, "mlp_dim", s.dim * 4); s.sr_ratio = tfp90::j_int(it, "sr_ratio", 1);
                s.pk = tfp90::j_int(it, "pk", 3); s.ps = tfp90::j_int(it, "ps", 2); s.pp = tfp90::j_int(it, "pp", 1);
                eng->seg_stages.push_back(s);
            }
            for (size_t s = 0; s < eng->seg_stages.size(); ++s) {
                auto& st = eng->seg_stages[s]; std::string sp = "S" + std::to_string(s) + ".";
                st.pe_w = m.off(sp + "pe.w"); st.pe_b = m.off(sp + "pe.b");
                st.pe_ln_w = m.off(sp + "peln.w"); st.pe_ln_b = m.off(sp + "peln.b");
                st.blocks.resize((size_t)st.depth);
                for (int b = 0; b < st.depth; ++b) {
                    auto& blk = st.blocks[b]; std::string p = sp + "B" + std::to_string(b) + ".";
                    blk.ln1_w = m.off(p + "ln1.w"); blk.ln1_b = m.off(p + "ln1.b");
                    blk.q_w = m.off(p + "q.w"); blk.q_b = m.off(p + "q.b");
                    blk.k_w = m.off(p + "k.w"); blk.k_b = m.off(p + "k.b");
                    blk.v_w = m.off(p + "v.w"); blk.v_b = m.off(p + "v.b");
                    blk.o_w = m.off(p + "o.w"); blk.o_b = m.off(p + "o.b");
                    if (st.sr_ratio > 1) {
                        blk.sr_w = m.off(p + "sr.w"); blk.sr_b = m.off(p + "sr.b");
                        blk.sr_ln_w = m.off(p + "srln.w"); blk.sr_ln_b = m.off(p + "srln.b");
                    }
                    blk.ln2_w = m.off(p + "ln2.w"); blk.ln2_b = m.off(p + "ln2.b");
                    blk.fc1_w = m.off(p + "fc1.w"); blk.fc1_b = m.off(p + "fc1.b");
                    blk.dw_w = m.off(p + "dw.w"); blk.dw_b = m.off(p + "dw.b");
                    blk.fc2_w = m.off(p + "fc2.w"); blk.fc2_b = m.off(p + "fc2.b");
                }
                st.fin_ln_w = m.off(sp + "fln.w"); st.fin_ln_b = m.off(sp + "fln.b");
                st.fold_w = m.off(sp + "fold.w");
            }
            eng->fold_scale = m.off("fold.scale"); eng->fold_b = m.off("fold.b");
            if (eng->seg_stages.size() != 4 || eng->dec_dim % 4 != 0) {
                g_last_error = "SegFormer needs four stages and a decoder width divisible by four"; delete eng; return nullptr;
            }
            eng->head_w = m.off("head.w"); eng->head_b = m.off("head.b");
        }
        if (const char* why = unfit(eng->swin_stages, eng->seg_stages)) { g_last_error = std::string("No kernels for ") + why; delete eng; return nullptr; }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        m.init_im2col();
        eng->p_dwconv        = m.pso_by4("cnn_dwconv2d_f32");
        eng->p_bias_act_res  = m.pso_by4("cnn_bias_act_res_f32");
        eng->p_f32_to_f16    = m.pso_by4("cnn_f32_to_f16");
        eng->p_ln            = m.pso("swin_layernorm_f32");
        eng->p_gap           = m.pso_by4("cnn_global_avg_pool_f32");
        eng->p_fold_head     = m.pso("seg_fold_head_f16");
        eng->p_roll_part         = m.pso_by4("swin_roll_win_part_f16");
        eng->p_unpart_unroll     = m.pso_by4("swin_win_unpart_unroll_f16");
        eng->p_roll_part_pad     = m.pso_by4("swin_roll_win_part_pad_f16");
        eng->p_unpart_unroll_pad = m.pso_by4("swin_win_unpart_unroll_pad_f16");
        eng->p_split_qkv         = m.pso("swin_split_qkv_f16");
        eng->p_add_b16           = m.pso_by4("swin_add_bias_f16");
        eng->p_win_mha           = m.pso("swin_win_mha_f16");
        eng->p_patch_merge       = m.pso("swin_patch_merge_f32");
        eng->p_gemm_epi          = m.pso("swin_gemm_epilogue_f16");
        eng->p_gemm_epi_32       = m.pso("swin_gemm_epilogue_32x64_f16");
        eng->p_nchw_to_nhwc      = m.pso("swin_nchw_to_nhwc_f32");
        eng->p_nhwc_to_nchw      = m.pso("swin_nhwc_f32_to_nchw");
        eng->p_seg_dw3x3         = m.pso("seg_dwconv3x3_gelu");
        if (eng->p_seg_dw3x3) m.by4[(__bridge void*)eng->p_seg_dw3x3] = eng->p_seg_dw3x3;
        eng->m4.init(m.ctx);
        return (void*)eng;
    }
}

int tf_swin_forward_f32(void* h, const float* img, int B, int H, int W, float* out, double* ms) {
    return (h && img && out) ? static_cast<SwinSegMetalEngine*>(h)->forward_swin(img, B, H, W, out, ms) : -1;
}
int tf_segformer_forward_f32(void* h, const float* img, int B, int H, int W, float* out, int* oh, int* ow, double* ms) {
    return (h && img && out) ? static_cast<SwinSegMetalEngine*>(h)->forward_segformer(img, B, H, W, out, oh, ow, ms) : -1;
}
// 1 where the GPU has room for this batch, which is then held for it.
int tf_segformer_has_room(void* h, int is_f16, int B, int H, int W) {
    if (!h || B < 1 || H < 1 || W < 1) return 0;
    @autoreleasepool {
        auto* eng = static_cast<SwinSegMetalEngine*>(h);
        const size_t size = is_f16 ? 2 : 4;
        return eng->reserve_segformer(B, H, W, (size_t)B * H * W * eng->in_c * size, eng->segformer_outputs(B, H, W) * size) ? 1 : 0;
    }
}
// The classes of the pixels of a photo from FP16 scores, see tf_segment.h. 1: not a job for these kernels, and nothing is written.
int tf_segment_classes(const void* scores, int64_t classes, int64_t h, int64_t w, int64_t out_h, int64_t out_w, uint8_t* seen, uint8_t* map) {
    return tfseg::classes({static_cast<const __fp16*>(scores), classes, h, w, out_h, out_w, seen, map}) ? 0 : 1;
}
void tf_segment_masks(const uint8_t* map, const uint8_t* labels, uint8_t* masks, int64_t area, int64_t count) {
    tfseg::masks(map, labels, masks, area, count);
}
int tf_swin_forward_nchw(void* h, const void* img_nchw, int is_f16, int B, int H, int W,
                         void* out_buf, int out_is_f16, int* out_tokens, int* out_dim, double* ms) {
    return (h && img_nchw && out_buf)
        ? static_cast<SwinSegMetalEngine*>(h)->forward_swin_impl(
            img_nchw, true, is_f16 != 0, B, H, W, out_buf, out_is_f16 != 0, out_tokens, out_dim, ms)
        : -1;
}
int tf_segformer_forward_nchw(void* h, const void* img_nchw, int is_f16, int B, int H, int W,
                              void* out_nchw, int out_is_f16, int* oh, int* ow, double* ms) {
    return (h && img_nchw && out_nchw)
        ? static_cast<SwinSegMetalEngine*>(h)->forward_segformer_impl(
            img_nchw, true, is_f16 != 0, B, H, W, out_nchw, true, out_is_f16 != 0, oh, ow, ms)
        : -1;
}
}
