// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal SAM 2.1 (Hiera + Memory Attention) & SAM 3 Engine (tf_sam23_engine.mm)
// Covers Package 11 — consumes the EXACT same `.tfw` + `.tfw.json` files as Bare-CUDA `libtf_sam23_cuda.so`!

#import "tf_metal_p90_rt.h"

namespace {

struct CnnIm2ColParams  { int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct CnnLnParams      { int M, C, write_f32, write_f16; float eps; };
struct CnnPoolParams    { int B, H_in, W_in, C, H_out, W_out, Kh, Kw, sh, sw, ph, pw, mode; };
struct Sam23PosParams   { int B, HW, C; };
struct Sam23WinParams   { int B, H, W, C, ws; };
struct Sam23QkvParams   { int M, D, has_bias; };
struct Sam23PoolParams  { int B, H, W, C; };
struct Sam23Rope2Params { int B, H_sp, W_sp, num_heads, Dh; float theta; };
struct Sam23MhaParams   { int B, Sq, Sk, H, Dh, Dv; float scale; };
struct Sam23BiasParams  { int M, D; };

struct HieraBlockCfg {
    int dim_in = 144, dim_out = 144, heads = 2, win_size = 8, q_pool = 0, mlp_dim = 576;
    NSUInteger ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, proj_w = 0, proj_b = 0;
    NSUInteger skip_w = 0, skip_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};
struct MemLayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0, sa_qkv_w = 0, sa_qkv_b = 0, sa_o_w = 0, sa_o_b = 0;
    NSUInteger ln2_w = 0, ln2_b = 0, xa_q_w = 0, xa_q_b = 0, xa_k_w = 0, xa_k_b = 0, xa_v_w = 0, xa_v_b = 0, xa_o_w = 0, xa_o_b = 0;
    NSUInteger ln3_w = 0, ln3_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

static thread_local std::string g_last_error;

struct Sam23MetalEngine {
    tfp90::MetalBase mb;
    int in_c = 3, stem_dim = 144, fpn_dim = 256, mem_dim = 64, mem_layers_n = 4, mem_heads = 8, mem_mlp_dim = 1024;
    float rope_theta = 10000.0f, ln_eps = 1e-6f;
    std::vector<HieraBlockCfg> blocks;
    NSUInteger stem_w = 0, stem_b = 0, pos2d = 0, neck_w = 0, neck_b = 0, mem_fin_ln_w = 0, mem_fin_ln_b = 0;
    std::vector<MemLayerOffs> mem_layers;

    id<MTLComputePipelineState> p_bias_act_res, p_f32_to_f16, p_ln, p_pool2d, p_add_pos;
    id<MTLComputePipelineState> p_win_part, p_win_unpart, p_split_qkv, p_mp16, p_rope2d, p_mha, p_add_b16, p_copy;

    id<MTLBuffer> b_in = nil, b_a = nil, b_b = nil, b_col = nil, b_tmp = nil;
    id<MTLBuffer> b_qkv = nil, b_q = nil, b_k = nil, b_v = nil, b_q2 = nil, b_ao = nil, b_mem = nil, b_mem_f32 = nil;
    size_t cap_act = 0, cap_col = 0, cap_qkv = 0, cap_mem = 0;

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_act = cap_col = cap_qkv = cap_mem = 0;
        mb.drop({ &b_in, &b_a, &b_b, &b_col, &b_tmp, &b_qkv, &b_q, &b_k, &b_v, &b_q2, &b_ao, &b_mem, &b_mem_f32 });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int H, int W, int M_mem) {
        int H0 = (H + 6 - 7) / 4 + 1, W0 = (W + 6 - 7) / 4 + 1;
        int max_d = fpn_dim, max_mlp = mem_mlp_dim;
        for (const auto& b : blocks) { max_d = std::max(max_d, b.dim_out); max_mlp = std::max(max_mlp, b.mlp_dim); }
        size_t need_act = std::max((size_t)B * H * W * std::max(in_c, 4) * 4, (size_t)B * H0 * W0 * max_d * 4);
        size_t need_col = std::max((size_t)B * H0 * W0 * (49 * in_c) * 2, (size_t)B * H0 * W0 * max_mlp * 4);
        size_t need_qkv = (size_t)B * std::max(H0 * W0, std::max(M_mem, 1)) * (3 * max_d) * 2;
        size_t need_mem = (size_t)B * std::max(M_mem, 1) * std::max(mem_dim, 8) * 4;
        if (cap_act < need_act) { cap_act = need_act; b_in = mb.alloc(need_act); b_a = mb.alloc(need_act); b_b = mb.alloc(need_act); }
        if (cap_col < need_col) { cap_col = need_col; b_col = mb.alloc(need_col); b_tmp = mb.alloc(need_col); }
        if (cap_qkv < need_qkv) {
            cap_qkv = need_qkv;
            b_qkv = mb.alloc(need_qkv); b_q = mb.alloc(need_qkv); b_k = mb.alloc(need_qkv);
            b_v = mb.alloc(need_qkv); b_q2 = mb.alloc(need_qkv); b_ao = mb.alloc(need_qkv);
        }
        if (cap_mem < need_mem) { cap_mem = need_mem; b_mem = mb.alloc(need_mem); b_mem_f32 = mb.alloc(need_mem); }
        return mb.has_room(g_last_error);
    }

    int forward(const float* img_nhwc, const float* mem_f32, int B, int H, int W, int M_mem,
                float* out_feat, int* out_h, int* out_w, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, H, W, M_mem)) return failed();
            id<MTLBuffer> Wt = mb.weights.buf;
            std::memcpy([b_in contents], img_nhwc, (size_t)B * H * W * in_c * 4);
            if (mem_layers_n > 0 && mem_f32 && M_mem > 0)
                std::memcpy([b_mem_f32 contents], mem_f32, (size_t)B * M_mem * mem_dim * 4);

            mb.begin_pass();
            id<MTLBuffer> cur_a = b_a, cur_b = b_b;
            int cur_h = (H + 6 - 7) / 4 + 1, cur_w = (W + 6 - 7) / 4 + 1, cur_c = stem_dim;
            {
                int M = B * cur_h * cur_w, K = 49 * in_c;
                CnnIm2ColParams ip { B, H, W, in_c, cur_h, cur_w, 7, 7, 4, 4, 3, 3, 1, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_in offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&ip length:sizeof(ip) atIndex:2];
                mb.disp_im2col(K, M, in_c);
                mb.gemm_nt(b_col, 0, Wt, stem_w, b_tmp, 0, M, cur_c, K, true);
                CnnBiasActParams bp { M, cur_c, cur_c, 1, 0, 0, 0, 1, 0 };
                e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:stem_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:cur_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, cur_c, M);
                Sam23PosParams pp { B, cur_h * cur_w, cur_c };
                [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:Wt offset:pos2d atIndex:1];
                [e setBytes:&pp length:sizeof(pp) atIndex:2];
                mb.disp_threads_2d(p_add_pos, cur_c, M);
            }

            // 2. Hiera Multi-Scale Blocks
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto& blk = blocks[i];
                int M_in = B * cur_h * cur_w, Di = blk.dim_in, Do = blk.dim_out;
                int tpg_i = (Di >= 512) ? 256 : 128;
                {
                    CnnLnParams lp { M_in, Di, 0, 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ln1_w atIndex:1];
                    [e setBuffer:Wt offset:blk.ln1_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M_in, 1, 1, tpg_i);
                }
                id<MTLBuffer> skip_src = cur_a;
                int next_h = blk.q_pool ? (cur_h >> 1) : cur_h, next_w = blk.q_pool ? (cur_w >> 1) : cur_w;
                int M_out = B * next_h * next_w;
                if (blk.q_pool || Di != Do) {
                    if (Di != Do) {
                        mb.gemm_nt(b_col, 0, Wt, blk.skip_w, b_tmp, 0, M_in, Do, Di, true);
                        CnnBiasActParams bp { M_in, Do, Do, 1, 0, 0, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.skip_b atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:cur_b offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, Do, M_in);
                        if (blk.q_pool) {
                            CnnPoolParams pp { B, cur_h, cur_w, Do, next_h, next_w, 2, 2, 2, 2, 0, 0, 0 };
                            [e setBuffer:cur_b offset:0 atIndex:0]; [e setBuffer:b_tmp offset:0 atIndex:1];
                            [e setBytes:&pp length:sizeof(pp) atIndex:2];
                            mb.disp_threads_2d(p_pool2d, Do, M_out);
                            int ncp = M_out * Do;
                            [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:cur_b offset:0 atIndex:1];
                            [e setBytes:&ncp length:sizeof(int) atIndex:2];
                            mb.disp_threads_1d(p_copy, ncp);
                        }
                    } else {
                        CnnPoolParams pp { B, cur_h, cur_w, Do, next_h, next_w, 2, 2, 2, 2, 0, 0, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:cur_b offset:0 atIndex:1];
                        [e setBytes:&pp length:sizeof(pp) atIndex:2];
                        mb.disp_threads_2d(p_pool2d, Do, M_out);
                    }
                    skip_src = cur_b;
                }
                mb.gemm_nt(b_col, 0, Wt, blk.qkv_w, b_qkv, 0, M_in, 3 * Do, Di, false);
                {
                    Sam23QkvParams qp { M_in, Do, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.qkv_b atIndex:1];
                    [e setBuffer:b_q offset:0 atIndex:2]; [e setBuffer:b_k offset:0 atIndex:3];
                    [e setBuffer:b_v offset:0 atIndex:4]; [e setBytes:&qp length:sizeof(qp) atIndex:5];
                    mb.disp_threads_2d(p_split_qkv, Do, M_in);
                }
                int hd = Do / blk.heads; float sc = 1.0f / std::sqrt((float)hd);
                if (blk.win_size > 0 && blk.win_size < cur_h && !blk.q_pool) {
                    int ws = blk.win_size, B_win = B * (cur_h / ws) * (cur_w / ws), Sw = ws * ws;
                    Sam23WinParams wp { B, cur_h, cur_w, Do, ws };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_q2 offset:0 atIndex:1]; [e setBytes:&wp length:sizeof(wp) atIndex:2];
                    mb.disp_threads_2d(p_win_part, Do, M_in);
                    [e setBuffer:b_k offset:0 atIndex:0]; [e setBuffer:b_qkv offset:0 atIndex:1]; [e setBytes:&wp length:sizeof(wp) atIndex:2];
                    mb.disp_threads_2d(p_win_part, Do, M_in);
                    [e setBuffer:b_v offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1]; [e setBytes:&wp length:sizeof(wp) atIndex:2];
                    mb.disp_threads_2d(p_win_part, Do, M_in);
                    Sam23MhaParams mp { B_win, Sw, Sw, blk.heads, hd, hd, sc };
                    [e setBuffer:b_q2 offset:0 atIndex:0]; [e setBuffer:b_qkv offset:0 atIndex:1];
                    [e setBuffer:b_col offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&mp length:sizeof(mp) atIndex:4];
                    mb.disp_groups(p_mha, (Sw + 3) / 4, blk.heads, B_win, 128);
                    [e setBuffer:b_ao offset:0 atIndex:0]; [e setBuffer:b_q offset:0 atIndex:1]; [e setBytes:&wp length:sizeof(wp) atIndex:2];
                    mb.disp_threads_2d(p_win_unpart, Do, M_in);
                } else {
                    id<MTLBuffer> q_use = b_q;
                    if (blk.q_pool) {
                        Sam23PoolParams pp { B, cur_h, cur_w, Do };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_q2 offset:0 atIndex:1];
                        [e setBytes:&pp length:sizeof(pp) atIndex:2];
                        mb.disp_threads_2d(p_mp16, Do, M_out);
                        q_use = b_q2;
                    }
                    int Sq = next_h * next_w, Sk = cur_h * cur_w;
                    Sam23MhaParams mp { B, Sq, Sk, blk.heads, hd, hd, sc };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:q_use offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                    [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_q offset:0 atIndex:3];
                    [e setBytes:&mp length:sizeof(mp) atIndex:4];
                    mb.disp_groups(p_mha, (Sq + 3) / 4, blk.heads, B, 128);
                }
                mb.gemm_nt(b_q, 0, Wt, blk.proj_w, b_tmp, 0, M_out, Do, Do, true);
                {
                    CnnBiasActParams bp { M_out, Do, Do, 1, 0, 1, 0, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.proj_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:skip_src offset:0 atIndex:3];
                    [e setBuffer:cur_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, Do, M_out);
                }
                cur_h = next_h; cur_w = next_w; cur_c = Do;
                int tpg_o = (Do >= 512) ? 256 : 128;
                {
                    CnnLnParams lp { M_out, Do, 0, 1, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.ln2_w atIndex:1];
                    [e setBuffer:Wt offset:blk.ln2_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M_out, 1, 1, tpg_o);
                }
                mb.gemm_nt(b_col, 0, Wt, blk.fc1_w, b_tmp, 0, M_out, blk.mlp_dim, Do, true);
                {
                    CnnBiasActParams bp { M_out, blk.mlp_dim, blk.mlp_dim, 1, 0, 0, 3, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.fc1_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, blk.mlp_dim, M_out);
                }
                mb.gemm_nt(b_col, 0, Wt, blk.fc2_w, b_tmp, 0, M_out, Do, blk.mlp_dim, true);
                {
                    CnnBiasActParams bp { M_out, Do, Do, 1, 0, 1, 0, 1, 0 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:blk.fc2_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:cur_a offset:0 atIndex:3];
                    [e setBuffer:cur_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, Do, M_out);
                }
            }

            // 3. FPN Neck
            int HW = cur_h * cur_w, M = B * HW, D = fpn_dim;
            {
                int n = M * cur_c;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                [e setBytes:&n length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, n);
                mb.gemm_nt(b_col, 0, Wt, neck_w, b_tmp, 0, M, D, cur_c, true);
                CnnBiasActParams bp { M, D, D, 1, 0, 0, 0, 1, 0 };
                e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:neck_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:cur_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, D, M);
            }

            // 4. Memory Attention with 2D RoPE
            if (mem_layers_n > 0 && mem_f32 && M_mem > 0) {
                int n_mem = B * M_mem * mem_dim;
                {
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_mem_f32 offset:0 atIndex:0]; [e setBuffer:b_mem offset:0 atIndex:1];
                    [e setBytes:&n_mem length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, n_mem);
                }
                int hd = D / mem_heads; float sc = 1.0f / std::sqrt((float)hd);
                int tpg = (D >= 512) ? 256 : 128;
                for (int l = 0; l < mem_layers_n; ++l) {
                    const auto& ml = mem_layers[l];
                    auto do_ln = [&](NSUInteger lw, NSUInteger lb) {
                        CnnLnParams lp { M, D, 0, 1, ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:Wt offset:lw atIndex:1];
                        [e setBuffer:Wt offset:lb atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_col offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, M, 1, 1, tpg);
                    };
                    auto add_res = [&](NSUInteger bo) {
                        CnnBiasActParams bp { M, D, D, 1, 0, 1, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:cur_a offset:0 atIndex:3];
                        [e setBuffer:cur_a offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, D, M);
                    };
                    do_ln(ml.ln1_w, ml.ln1_b);
                    mb.gemm_nt(b_col, 0, Wt, ml.sa_qkv_w, b_qkv, 0, M, 3 * D, D, false);
                    {
                        Sam23QkvParams qp { M, D, 1 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:Wt offset:ml.sa_qkv_b atIndex:1];
                        [e setBuffer:b_q offset:0 atIndex:2]; [e setBuffer:b_k offset:0 atIndex:3];
                        [e setBuffer:b_v offset:0 atIndex:4]; [e setBytes:&qp length:sizeof(qp) atIndex:5];
                        mb.disp_threads_2d(p_split_qkv, D, M);
                        Sam23Rope2Params rp { B, cur_h, cur_w, mem_heads, hd, rope_theta };
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBytes:&rp length:sizeof(rp) atIndex:1];
                        mb.disp_groups(p_rope2d, M, mem_heads, 1, 32);
                        [e setBuffer:b_k offset:0 atIndex:0]; [e setBytes:&rp length:sizeof(rp) atIndex:1];
                        mb.disp_groups(p_rope2d, M, mem_heads, 1, 32);
                        Sam23MhaParams mp { B, HW, HW, mem_heads, hd, hd, sc };
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                        [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                        [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, (HW + 3) / 4, mem_heads, B, 128);
                    }
                    mb.gemm_nt(b_ao, 0, Wt, ml.sa_o_w, b_tmp, 0, M, D, D, true);
                    add_res(ml.sa_o_b);

                    // Cross-Attention
                    do_ln(ml.ln2_w, ml.ln2_b);
                    int BM = B * M_mem;
                    mb.gemm_nt(b_col, 0, Wt, ml.xa_q_w, b_q, 0, M, D, D, false);
                    mb.gemm_nt(b_mem, 0, Wt, ml.xa_k_w, b_k, 0, BM, D, mem_dim, false);
                    mb.gemm_nt(b_mem, 0, Wt, ml.xa_v_w, b_v, 0, BM, D, mem_dim, false);
                    auto addb = [&](id<MTLBuffer> buf, NSUInteger bo, int rows) {
                        Sam23BiasParams bp { rows, D };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:buf offset:0 atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                        [e setBytes:&bp length:sizeof(bp) atIndex:2];
                        mb.disp_threads_2d(p_add_b16, D, rows);
                    };
                    addb(b_q, ml.xa_q_b, M); addb(b_k, ml.xa_k_b, BM); addb(b_v, ml.xa_v_b, BM);
                    {
                        Sam23Rope2Params rp { B, cur_h, cur_w, mem_heads, hd, rope_theta };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBytes:&rp length:sizeof(rp) atIndex:1];
                        mb.disp_groups(p_rope2d, M, mem_heads, 1, 32);
                        Sam23MhaParams mp { B, HW, M_mem, mem_heads, hd, hd, sc };
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                        [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                        [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, (HW + 3) / 4, mem_heads, B, 128);
                    }
                    mb.gemm_nt(b_ao, 0, Wt, ml.xa_o_w, b_tmp, 0, M, D, D, true);
                    add_res(ml.xa_o_b);

                    // FFN (ReLU)
                    do_ln(ml.ln3_w, ml.ln3_b);
                    mb.gemm_nt(b_col, 0, Wt, ml.fc1_w, b_tmp, 0, M, mem_mlp_dim, D, true);
                    {
                        CnnBiasActParams bp { M, mem_mlp_dim, mem_mlp_dim, 1, 0, 0, 1, 0, 1 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:ml.fc1_b atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_col offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, mem_mlp_dim, M);
                    }
                    mb.gemm_nt(b_col, 0, Wt, ml.fc2_w, b_tmp, 0, M, D, mem_mlp_dim, true);
                    add_res(ml.fc2_b);
                }
                {
                    CnnLnParams lp { M, D, 1, 0, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:cur_a offset:0 atIndex:0]; [e setBuffer:Wt offset:mem_fin_ln_w atIndex:1];
                    [e setBuffer:Wt offset:mem_fin_ln_b atIndex:2]; [e setBuffer:cur_b offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                    mb.disp_groups(p_ln, M, 1, 1, tpg);
                    std::swap(cur_a, cur_b);
                }
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_feat, [cur_a contents], (size_t)M * D * 4);
            if (out_h) *out_h = cur_h;
            if (out_w) *out_w = cur_w;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_sam23_last_error() { return g_last_error.c_str(); }
void tf_sam23_destroy(void* h) { if (h) delete static_cast<Sam23MetalEngine*>(h); }

void* tf_sam23_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new Sam23MetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_sam23.metal", "sam23", "tf_sam23_metal.metallib",
                          {"tf_metal_cnn_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->in_c         = tfp90::j_int(c, "in_c", 3);
        eng->stem_dim     = tfp90::j_int(c, "stem_dim", 144);
        eng->fpn_dim      = tfp90::j_int(c, "fpn_dim", 256);
        eng->mem_dim      = tfp90::j_int(c, "mem_dim", 64);
        eng->mem_layers_n = tfp90::j_int(c, "mem_layers", 4);
        eng->mem_heads    = tfp90::j_int(c, "mem_heads", 8);
        eng->mem_mlp_dim  = tfp90::j_int(c, "mem_mlp_dim", 1024);
        eng->rope_theta   = tfp90::j_float(c, "rope_theta", 10000.0f);
        eng->ln_eps       = tfp90::j_float(c, "ln_eps", 1e-6f);
        NSArray* bj = c[@"blocks"];
        if (![bj isKindOfClass:[NSArray class]]) { g_last_error = "Missing blocks"; delete eng; return nullptr; }
        for (NSDictionary* it in bj) {
            HieraBlockCfg b;
            b.dim_in = tfp90::j_int(it, "dim_in", 144); b.dim_out = tfp90::j_int(it, "dim_out", b.dim_in);
            b.heads = tfp90::j_int(it, "heads", 2); b.win_size = tfp90::j_int(it, "win_size", 8);
            b.q_pool = tfp90::j_int(it, "q_pool", 0); b.mlp_dim = tfp90::j_int(it, "mlp_dim", b.dim_out * 4);
            eng->blocks.push_back(b);
        }
        auto& m = eng->mb;
        eng->stem_w = m.off("stem.w"); eng->stem_b = m.off("stem.b");
        eng->pos2d = m.off("pos2d"); eng->neck_w = m.off("neck.w"); eng->neck_b = m.off("neck.b");
        for (size_t i = 0; i < eng->blocks.size(); ++i) {
            auto& b = eng->blocks[i]; std::string p = "B" + std::to_string(i) + ".";
            b.ln1_w = m.off(p + "ln1.w"); b.ln1_b = m.off(p + "ln1.b");
            b.qkv_w = m.off(p + "qkv.w"); b.qkv_b = m.off(p + "qkv.b");
            b.proj_w = m.off(p + "proj.w"); b.proj_b = m.off(p + "proj.b");
            if (b.dim_in != b.dim_out) { b.skip_w = m.off(p + "skip.w"); b.skip_b = m.off(p + "skip.b"); }
            b.ln2_w = m.off(p + "ln2.w"); b.ln2_b = m.off(p + "ln2.b");
            b.fc1_w = m.off(p + "fc1.w"); b.fc1_b = m.off(p + "fc1.b");
            b.fc2_w = m.off(p + "fc2.w"); b.fc2_b = m.off(p + "fc2.b");
        }
        eng->mem_layers.resize((size_t)eng->mem_layers_n);
        for (int l = 0; l < eng->mem_layers_n; ++l) {
            std::string p = "M" + std::to_string(l) + "."; auto& ml = eng->mem_layers[l];
            ml.ln1_w = m.off(p + "ln1.w"); ml.ln1_b = m.off(p + "ln1.b");
            ml.sa_qkv_w = m.off(p + "sa.qkv.w"); ml.sa_qkv_b = m.off(p + "sa.qkv.b");
            ml.sa_o_w = m.off(p + "sa.o.w"); ml.sa_o_b = m.off(p + "sa.o.b");
            ml.ln2_w = m.off(p + "ln2.w"); ml.ln2_b = m.off(p + "ln2.b");
            ml.xa_q_w = m.off(p + "xa.q.w"); ml.xa_q_b = m.off(p + "xa.q.b");
            ml.xa_k_w = m.off(p + "xa.k.w"); ml.xa_k_b = m.off(p + "xa.k.b");
            ml.xa_v_w = m.off(p + "xa.v.w"); ml.xa_v_b = m.off(p + "xa.v.b");
            ml.xa_o_w = m.off(p + "xa.o.w"); ml.xa_o_b = m.off(p + "xa.o.b");
            ml.ln3_w = m.off(p + "ln3.w"); ml.ln3_b = m.off(p + "ln3.b");
            ml.fc1_w = m.off(p + "fc1.w"); ml.fc1_b = m.off(p + "fc1.b");
            ml.fc2_w = m.off(p + "fc2.w"); ml.fc2_b = m.off(p + "fc2.b");
        }
        if (eng->mem_layers_n > 0) { eng->mem_fin_ln_w = m.off("mem.ln.w"); eng->mem_fin_ln_b = m.off("mem.ln.b"); }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        m.init_im2col();
        eng->p_bias_act_res = m.pso_by4("cnn_bias_act_res_f32");
        eng->p_f32_to_f16   = m.pso_by4("cnn_f32_to_f16");
        eng->p_ln           = m.pso("cnn_layernorm_f32");
        eng->p_pool2d       = m.pso("cnn_pool2d_f32");
        eng->p_add_pos      = m.pso("sam23_add_pos2d_f32");
        eng->p_win_part     = m.pso("sam23_win_part_f16");
        eng->p_win_unpart   = m.pso("sam23_win_unpart_f16");
        eng->p_split_qkv    = m.pso("sam23_split_qkv_f16");
        eng->p_mp16         = m.pso("sam23_maxpool2x2_f16");
        eng->p_rope2d       = m.pso("sam23_rope2d_f16");
        eng->p_mha          = m.pso("sam23_mha_f16");
        eng->p_add_b16      = m.pso("sam23_add_bias_f16");
        eng->p_copy         = m.pso("sam23_copy_f32");
        return (void*)eng;
    }
}

int tf_sam23_forward_f32(void* h, const float* img, const float* mem, int B, int H, int W, int M_mem,
                         float* out, int* oh, int* ow, double* ms) {
    if (!h || !img || !out) return -1;
    return static_cast<Sam23MetalEngine*>(h)->forward(img, mem, B, H, W, M_mem, out, oh, ow, ms);
}
}
