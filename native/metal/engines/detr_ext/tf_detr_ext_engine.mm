// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal DETR Family Engine (tf_detr_ext_engine.mm)
// Covers Package 12: RT-DETR v2, Table Transformer, Grounding DINO.

#import "tf_metal_p90_rt.h"

namespace {

struct CnnLnParams      { int M, C, write_f32, write_f16; float eps; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct DetrMdParams     { int M, D; };
struct DetrMhaParams    { int B, Sq, Sk, H, Dh; float scale; };
struct DeformAttnParams { int B, Q, S_val, H, Dh, L, P, h0, w0, h1, w1, h2, w2, h3, w3; };

struct DetrLayerOffs {
    NSUInteger sa_qkv_w = 0, sa_qkv_b = 0, sa_o_w = 0, sa_o_b = 0, ln1_w = 0, ln1_b = 0;
    NSUInteger ta_q_w = 0, ta_q_b = 0, ta_k_w = 0, ta_k_b = 0, ta_v_w = 0, ta_v_b = 0, ta_o_w = 0, ta_o_b = 0, ln_t_w = 0, ln_t_b = 0;
    NSUInteger ca_q_w = 0, ca_q_b = 0, ca_k_w = 0, ca_k_b = 0, ca_v_w = 0, ca_v_b = 0;
    NSUInteger off_w = 0, off_b = 0, aw_w = 0, aw_b = 0, val_w = 0, val_b = 0;
    NSUInteger ca_o_w = 0, ca_o_b = 0, ln2_w = 0, ln2_b = 0;
    NSUInteger fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0, ln3_w = 0, ln3_b = 0;
};

static thread_local std::string g_last_error;

struct DetrExtMetalEngine {
    tfp90::MetalBase mb;
    int use_deform = 1, has_text_ca = 0, d_model = 256, num_layers = 6, num_heads = 8, mlp_dim = 1024;
    int num_levels = 4, num_points = 4, num_classes = 80, num_classes_pad = 80, act_type = 1;
    float ln_eps = 1e-5f;

    std::vector<DetrLayerOffs> layers;
    NSUInteger cls_w = 0, cls_b = 0, box1_w = 0, box1_b = 0, box2_w = 0, box2_b = 0, box3_w = 0, box3_b = 0;

    id<MTLComputePipelineState> p_ln, p_bias_act_res, p_f32_to_f16, p_split_qkv, p_add_b16, p_mha, p_deform;

    id<MTLBuffer> b_q_state = nil, b_mem = nil, b_mem_f16 = nil, b_txt_f32 = nil, b_txt_f16 = nil;
    id<MTLBuffer> b_ref_pts = nil, b_val_proj = nil, b_x16 = nil, b_tmp = nil;
    id<MTLBuffer> b_qkv = nil, b_q = nil, b_k = nil, b_v = nil, b_ao = nil;
    id<MTLBuffer> b_offs = nil, b_aw = nil, b_cls = nil, b_box = nil;
    size_t cap_q = 0, cap_m = 0, cap_t = 0;

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_q = cap_m = cap_t = 0;
        mb.drop({ &b_q_state, &b_mem, &b_mem_f16, &b_txt_f32, &b_txt_f16, &b_ref_pts, &b_val_proj, &b_x16, &b_tmp, &b_qkv, &b_q, &b_k,
                  &b_v, &b_ao, &b_offs, &b_aw, &b_cls, &b_box });
        return -1;
    }

    // false: no memory, see g_last_error.
    bool ensure_bufs(int B, int Q, int S_mem, int S_txt) {
        int D = d_model, LP = num_levels * num_points;
        int off_pad = ((num_heads * LP * 2 + 7) / 8) * 8, aw_pad = ((num_heads * LP + 7) / 8) * 8;
        size_t nq = (size_t)B * Q, nm = (size_t)B * std::max(S_mem, 1), nt = (size_t)B * std::max(S_txt, 1);
        if (cap_q < nq) {
            cap_q = nq;
            b_q_state = mb.alloc(nq * D * 4); b_ref_pts = mb.alloc(nq * num_levels * 2 * 4);
            b_x16 = mb.alloc(nq * std::max(D, mlp_dim) * 2);
            b_tmp = mb.alloc(nq * std::max({D, mlp_dim, off_pad, aw_pad, num_classes_pad, 8}) * 4);
            b_qkv = mb.alloc(nq * 3 * D * 2); b_q = mb.alloc(nq * D * 2); b_ao = mb.alloc(nq * D * 2);
            b_offs = mb.alloc(nq * off_pad * 4); b_aw = mb.alloc(nq * aw_pad * 4);
            b_cls = mb.alloc(nq * num_classes * 4); b_box = mb.alloc(nq * 4 * 4);
        }
        size_t mk = std::max({nm, nq, nt});
        if (cap_m < mk) {
            cap_m = mk;
            b_mem = mb.alloc(mk * D * 4); b_mem_f16 = mb.alloc(mk * D * 2); b_val_proj = mb.alloc(mk * D * 4);
            b_k = mb.alloc(mk * D * 2); b_v = mb.alloc(mk * D * 2);
        }
        if (cap_t < nt) { cap_t = nt; b_txt_f32 = mb.alloc(nt * D * 4); b_txt_f16 = mb.alloc(nt * D * 2); }
        return mb.has_room(g_last_error);
    }

    int forward(const float* queries, const float* memory, const float* ref_pts, const float* text_feat,
                int B, int Q, int S_mem, int S_txt, const int* lvl_hw,
                float* out_cls, float* out_box, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            if (!ensure_bufs(B, Q, S_mem, S_txt)) return failed();
            int D = d_model, Mq = B * Q, Mm = B * S_mem, H = num_heads, Dh = D / H;
            float sc = 1.0f / std::sqrt((float)Dh);
            int tpg = (D >= 512) ? 256 : 128;
            id<MTLBuffer> Wt = mb.weights.buf;

            std::memcpy([b_q_state contents], queries, (size_t)Mq * D * 4);
            std::memcpy([b_mem contents], memory, (size_t)Mm * D * 4);
            if (use_deform && ref_pts) std::memcpy([b_ref_pts contents], ref_pts, (size_t)Mq * num_levels * 2 * 4);
            if (has_text_ca && text_feat && S_txt > 0) std::memcpy([b_txt_f32 contents], text_feat, (size_t)B * S_txt * D * 4);

            mb.begin_pass();
            {
                int nm = Mm * D;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_mem offset:0 atIndex:0]; [e setBuffer:b_mem_f16 offset:0 atIndex:1];
                [e setBytes:&nm length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, nm);
                if (has_text_ca && text_feat && S_txt > 0) {
                    int nt = B * S_txt * D;
                    [e setBuffer:b_txt_f32 offset:0 atIndex:0]; [e setBuffer:b_txt_f16 offset:0 atIndex:1];
                    [e setBytes:&nt length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, nt);
                }
                int nq = Mq * D;
                [e setBuffer:b_q_state offset:0 atIndex:0]; [e setBuffer:b_x16 offset:0 atIndex:1];
                [e setBytes:&nq length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, nq);
            }
            int LP = num_levels * num_points, off_dim = H * LP * 2, off_pad = ((off_dim + 7) / 8) * 8;
            int aw_dim = H * LP, aw_pad = ((aw_dim + 7) / 8) * 8;

            auto add_res_ln = [&](id<MTLBuffer> delta, NSUInteger bo, NSUInteger lnw, NSUInteger lnb) {
                CnnBiasActParams bp { Mq, D, D, 1, 0, 1, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:delta offset:0 atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:b_q_state offset:0 atIndex:3];
                [e setBuffer:b_q_state offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, D, Mq);
                CnnLnParams lp { Mq, D, 1, 1, ln_eps };
                [e setBuffer:b_q_state offset:0 atIndex:0]; [e setBuffer:Wt offset:lnw atIndex:1];
                [e setBuffer:Wt offset:lnb atIndex:2]; [e setBuffer:b_q_state offset:0 atIndex:3];
                [e setBuffer:b_x16 offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                mb.disp_groups(p_ln, Mq, 1, 1, tpg);
            };
            auto addb = [&](id<MTLBuffer> buf, NSUInteger bo, int rows) {
                DetrMdParams bp { rows, D };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:buf offset:0 atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                [e setBytes:&bp length:sizeof(bp) atIndex:2];
                mb.disp_threads_2d(p_add_b16, D, rows);
            };

            for (int l = 0; l < num_layers; ++l) {
                const auto& lo = layers[l];
                // 1. Self-Attention
                mb.gemm_nt(b_x16, 0, Wt, lo.sa_qkv_w, b_qkv, 0, Mq, 3 * D, D, false);
                {
                    DetrMdParams sp { Mq, D };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.sa_qkv_b atIndex:1];
                    [e setBuffer:b_q offset:0 atIndex:2]; [e setBuffer:b_k offset:0 atIndex:3];
                    [e setBuffer:b_v offset:0 atIndex:4]; [e setBytes:&sp length:sizeof(sp) atIndex:5];
                    mb.disp_threads_2d(p_split_qkv, D, Mq);
                    if (!mb.tiled_attn(Dh, tfp90::TiledAttnParams::rows(B, Q, Q, H, Dh, sc), {b_q}, {b_k}, {b_v}, {b_ao})) {
                        DetrMhaParams mp { B, Q, Q, H, Dh, sc };
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                        [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                        [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, (Q + 3) / 4, H, B, 128);
                    }
                }
                mb.gemm_nt(b_ao, 0, Wt, lo.sa_o_w, b_tmp, 0, Mq, D, D, true);
                add_res_ln(b_tmp, lo.sa_o_b, lo.ln1_w, lo.ln1_b);

                // 2. Optional Text Cross-Attention (Grounding DINO)
                if (has_text_ca && S_txt > 0) {
                    int Mt = B * S_txt;
                    mb.gemm_nt(b_x16, 0, Wt, lo.ta_q_w, b_q, 0, Mq, D, D, false);
                    mb.gemm_nt(b_txt_f16, 0, Wt, lo.ta_k_w, b_k, 0, Mt, D, D, false);
                    mb.gemm_nt(b_txt_f16, 0, Wt, lo.ta_v_w, b_v, 0, Mt, D, D, false);
                    addb(b_q, lo.ta_q_b, Mq); addb(b_k, lo.ta_k_b, Mt); addb(b_v, lo.ta_v_b, Mt);
                    {
                        if (!mb.tiled_attn(Dh, tfp90::TiledAttnParams::rows(B, Q, S_txt, H, Dh, sc), {b_q}, {b_k}, {b_v}, {b_ao})) {
                            DetrMhaParams mp { B, Q, S_txt, H, Dh, sc };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                            [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                            [e setBytes:&mp length:sizeof(mp) atIndex:4];
                            mb.disp_groups(p_mha, (Q + 3) / 4, H, B, 128);
                        }
                    }
                    mb.gemm_nt(b_ao, 0, Wt, lo.ta_o_w, b_tmp, 0, Mq, D, D, true);
                    add_res_ln(b_tmp, lo.ta_o_b, lo.ln_t_w, lo.ln_t_b);
                }

                // 3. Deformable OR Standard Cross-Attention
                if (use_deform) {
                    mb.gemm_nt(b_mem_f16, 0, Wt, lo.val_w, b_val_proj, 0, Mm, D, D, true);
                    {
                        CnnBiasActParams bp { Mm, D, D, 1, 0, 0, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_val_proj offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.val_b atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_val_proj offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, D, Mm);
                    }
                    mb.gemm_nt(b_x16, 0, Wt, lo.off_w, b_tmp, 0, Mq, off_pad, D, true);
                    {
                        CnnBiasActParams bp { Mq, off_dim, off_pad, 1, 0, 0, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.off_b atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_offs offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, off_dim, Mq);
                    }
                    mb.gemm_nt(b_x16, 0, Wt, lo.aw_w, b_tmp, 0, Mq, aw_pad, D, true);
                    {
                        CnnBiasActParams bp { Mq, aw_dim, aw_pad, 1, 0, 0, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.aw_b atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_aw offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, aw_dim, Mq);
                    }
                    DeformAttnParams dp {
                        B, Q, S_mem, H, Dh, num_levels, num_points,
                        lvl_hw[0], lvl_hw[1],
                        (num_levels > 1) ? lvl_hw[2] : 1, (num_levels > 1) ? lvl_hw[3] : 1,
                        (num_levels > 2) ? lvl_hw[4] : 1, (num_levels > 2) ? lvl_hw[5] : 1,
                        (num_levels > 3) ? lvl_hw[6] : 1, (num_levels > 3) ? lvl_hw[7] : 1
                    };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_val_proj offset:0 atIndex:0]; [e setBuffer:b_ref_pts offset:0 atIndex:1];
                    [e setBuffer:b_offs offset:0 atIndex:2]; [e setBuffer:b_aw offset:0 atIndex:3];
                    [e setBuffer:b_ao offset:0 atIndex:4]; [e setBytes:&dp length:sizeof(dp) atIndex:5];
                    mb.disp_groups(p_deform, Mq, H, 1, Dh);
                } else {
                    mb.gemm_nt(b_x16, 0, Wt, lo.ca_q_w, b_q, 0, Mq, D, D, false);
                    mb.gemm_nt(b_mem_f16, 0, Wt, lo.ca_k_w, b_k, 0, Mm, D, D, false);
                    mb.gemm_nt(b_mem_f16, 0, Wt, lo.ca_v_w, b_v, 0, Mm, D, D, false);
                    addb(b_q, lo.ca_q_b, Mq); addb(b_k, lo.ca_k_b, Mm); addb(b_v, lo.ca_v_b, Mm);
                    if (!mb.tiled_attn(Dh, tfp90::TiledAttnParams::rows(B, Q, S_mem, H, Dh, sc), {b_q}, {b_k}, {b_v}, {b_ao})) {
                        DetrMhaParams mp { B, Q, S_mem, H, Dh, sc };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                        [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                        [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, (Q + 3) / 4, H, B, 128);
                    }
                }
                mb.gemm_nt(b_ao, 0, Wt, lo.ca_o_w, b_tmp, 0, Mq, D, D, true);
                add_res_ln(b_tmp, lo.ca_o_b, lo.ln2_w, lo.ln2_b);

                // 4. FFN
                mb.gemm_nt(b_x16, 0, Wt, lo.fc1_w, b_tmp, 0, Mq, mlp_dim, D, true);
                {
                    CnnBiasActParams bp { Mq, mlp_dim, mlp_dim, 1, 0, 0, act_type, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.fc1_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_x16 offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, mlp_dim, Mq);
                }
                mb.gemm_nt(b_x16, 0, Wt, lo.fc2_w, b_tmp, 0, Mq, D, mlp_dim, true);
                add_res_ln(b_tmp, lo.fc2_b, lo.ln3_w, lo.ln3_b);
            }

            // 5. Class Head + 3-Layer Box MLP
            mb.gemm_nt(b_x16, 0, Wt, cls_w, b_tmp, 0, Mq, num_classes_pad, D, true);
            {
                CnnBiasActParams bp { Mq, num_classes, num_classes_pad, 1, 0, 0, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:cls_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_cls offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, num_classes, Mq);
            }
            mb.gemm_nt(b_x16, 0, Wt, box1_w, b_tmp, 0, Mq, D, D, true);
            {
                CnnBiasActParams bp { Mq, D, D, 1, 0, 0, 1, 0, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:box1_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_ao offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, D, Mq);
            }
            mb.gemm_nt(b_ao, 0, Wt, box2_w, b_tmp, 0, Mq, D, D, true);
            {
                CnnBiasActParams bp { Mq, D, D, 1, 0, 0, 1, 0, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:box2_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_ao offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, D, Mq);
            }
            mb.gemm_nt(b_ao, 0, Wt, box3_w, b_tmp, 0, Mq, 8, D, true);
            {
                CnnBiasActParams bp { Mq, 4, 8, 1, 0, 0, 7, 1, 0 }; // Sigmoid
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:box3_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_box offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, 4, Mq);
            }

            if (!mb.finish_pass(g_last_error)) return failed();
            std::memcpy(out_cls, [b_cls contents], (size_t)Mq * num_classes * 4);
            std::memcpy(out_box, [b_box contents], (size_t)Mq * 4 * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_detr_ext_last_error() { return g_last_error.c_str(); }
void tf_detr_ext_destroy(void* h) { if (h) delete static_cast<DetrExtMetalEngine*>(h); }

void* tf_detr_ext_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new DetrExtMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_detr_ext.metal", "detr_ext", "tf_detr_ext_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_cnn_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->use_deform      = tfp90::j_int(c, "use_deform", 1);
        eng->has_text_ca     = tfp90::j_int(c, "has_text_ca", 0);
        eng->d_model         = tfp90::j_int(c, "d_model", 256);
        eng->num_layers      = tfp90::j_int(c, "num_layers", 6);
        eng->num_heads       = tfp90::j_int(c, "num_heads", 8);
        eng->mlp_dim         = tfp90::j_int(c, "mlp_dim", 1024);
        eng->num_levels      = tfp90::j_int(c, "num_levels", 4);
        eng->num_points      = tfp90::j_int(c, "num_points", 4);
        eng->num_classes     = tfp90::j_int(c, "num_classes", 80);
        eng->num_classes_pad = tfp90::j_int(c, "num_classes_pad", ((eng->num_classes + 7) / 8) * 8);
        eng->act_type        = tfp90::j_int(c, "act_type", 1);
        eng->ln_eps          = tfp90::j_float(c, "ln_eps", 1e-5f);

        auto& m = eng->mb;
        eng->layers.resize((size_t)eng->num_layers);
        for (int i = 0; i < eng->num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + "."; auto& lo = eng->layers[i];
            lo.sa_qkv_w = m.off(p + "sa.qkv.w"); lo.sa_qkv_b = m.off(p + "sa.qkv.b");
            lo.sa_o_w = m.off(p + "sa.o.w"); lo.sa_o_b = m.off(p + "sa.o.b");
            lo.ln1_w = m.off(p + "ln1.w"); lo.ln1_b = m.off(p + "ln1.b");
            if (eng->has_text_ca) {
                lo.ta_q_w = m.off(p + "ta.q.w"); lo.ta_q_b = m.off(p + "ta.q.b");
                lo.ta_k_w = m.off(p + "ta.k.w"); lo.ta_k_b = m.off(p + "ta.k.b");
                lo.ta_v_w = m.off(p + "ta.v.w"); lo.ta_v_b = m.off(p + "ta.v.b");
                lo.ta_o_w = m.off(p + "ta.o.w"); lo.ta_o_b = m.off(p + "ta.o.b");
                lo.ln_t_w = m.off(p + "lnt.w"); lo.ln_t_b = m.off(p + "lnt.b");
            }
            if (eng->use_deform) {
                lo.val_w = m.off(p + "val.w"); lo.val_b = m.off(p + "val.b");
                lo.off_w = m.off(p + "off.w"); lo.off_b = m.off(p + "off.b");
                lo.aw_w = m.off(p + "aw.w"); lo.aw_b = m.off(p + "aw.b");
            } else {
                lo.ca_q_w = m.off(p + "ca.q.w"); lo.ca_q_b = m.off(p + "ca.q.b");
                lo.ca_k_w = m.off(p + "ca.k.w"); lo.ca_k_b = m.off(p + "ca.k.b");
                lo.ca_v_w = m.off(p + "ca.v.w"); lo.ca_v_b = m.off(p + "ca.v.b");
            }
            lo.ca_o_w = m.off(p + "ca.o.w"); lo.ca_o_b = m.off(p + "ca.o.b");
            lo.ln2_w = m.off(p + "ln2.w"); lo.ln2_b = m.off(p + "ln2.b");
            lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = m.off(p + "fc1.b");
            lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = m.off(p + "fc2.b");
            lo.ln3_w = m.off(p + "ln3.w"); lo.ln3_b = m.off(p + "ln3.b");
        }
        eng->cls_w = m.off("cls.w"); eng->cls_b = m.off("cls.b");
        eng->box1_w = m.off("box1.w"); eng->box1_b = m.off("box1.b");
        eng->box2_w = m.off("box2.w"); eng->box2_b = m.off("box2.b");
        eng->box3_w = m.off("box3.w"); eng->box3_b = m.off("box3.b");
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        eng->p_ln           = m.pso("cnn_layernorm_f32");
        eng->p_bias_act_res = m.pso_by4("cnn_bias_act_res_f32");
        eng->p_f32_to_f16   = m.pso_by4("cnn_f32_to_f16");
        eng->p_split_qkv    = m.pso("detr_split_qkv_f16");
        eng->p_add_b16      = m.pso("detr_add_bias_f16");
        eng->p_mha          = m.pso("detr_mha_f16");
        eng->p_deform       = m.pso("detr_ms_deform_attn_f32_to_f16");
        return (void*)eng;
    }
}

int tf_detr_ext_forward_f32(void* h, const float* q, const float* mem, const float* ref_pts, const float* txt,
                            int B, int Q, int S_mem, int S_txt, const int* lvl_hw,
                            float* out_cls, float* out_box, double* ms) {
    if (!h || !q || !mem || !out_cls || !out_box) return -1;
    return static_cast<DetrExtMetalEngine*>(h)->forward(q, mem, ref_pts, txt, B, Q, S_mem, S_txt, lvl_hw, out_cls, out_box, ms);
}
}
