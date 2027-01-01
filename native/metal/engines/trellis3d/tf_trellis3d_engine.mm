// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal 3D Generation Engine (tf_trellis3d_engine.mm)
// Covers Package 15: TRELLIS / TRELLIS.2 Sparse Structure Flow Transformer & SF3D.

#import "tf_metal_p90_rt.h"

namespace {

struct CnnLnParams      { int M, C, write_f32, write_f16; float eps; };
struct CnnBiasActParams { int M, C, C_src_stride, has_bias, has_gamma, has_res, act, write_f32, write_f16; };
struct T3dAdalnParams   { int B, S, D; float eps; };
struct T3dGateParams    { int B, S, D, has_bias; };
struct T3dModParams     { int B, K, D, has_bias; };
struct T3dQkvParams     { int B, S, H, Dh, has_bias, has_qk_norm, has_rope3d; float theta, eps; };
struct T3dBiasParams    { int M, D; };
struct T3dMhaParams     { int B, Sq, Sk, H, Dh; float scale; };

struct T3dLayerOffs {
    NSUInteger mod_w = 0, mod_b = 0;
    NSUInteger sa_qkv_w = 0, sa_qkv_b = 0, q_nw = 0, k_nw = 0, sa_o_w = 0, sa_o_b = 0;
    NSUInteger ln_xa_w = 0, ln_xa_b = 0, xa_q_w = 0, xa_q_b = 0, xa_k_w = 0, xa_k_b = 0, xa_v_w = 0, xa_v_b = 0, xa_o_w = 0, xa_o_b = 0;
    NSUInteger fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

// One image condition and its cross-attention keys and values for every layer. A sampler sends the same condition at every
// denoising step. With guidance it alternates between two, so the engine keeps the last two.
struct T3dCondition {
    int B = 0, S_ctx = 0;
    bool ready = false;          // kv belongs to f32
    uint64_t used = 0;
    size_t cap = 0;              // rows
    id<MTLBuffer> f32 = nil;     // the caller's values, compared byte by byte
    id<MTLBuffer> kv = nil;      // per layer: keys, then values
};

static thread_local std::string g_last_error;

struct Trellis3dMetalEngine {
    tfp90::MetalBase mb;
    int in_dim = 8, out_dim = 8, out_dim_pad = 8, d_model = 1024, ctx_dim = 1024;
    int num_layers = 12, num_heads = 16, mlp_dim = 4096;
    int has_qk_norm = 1, has_rope3d = 1, has_xattn = 1;
    float rope_theta = 10000.0f, ln_eps = 1e-6f;

    NSUInteger in_w = 0, in_b = 0, fin_mod_w = 0, fin_mod_b = 0, out_w = 0, out_b = 0;
    std::vector<T3dLayerOffs> layers;

    id<MTLComputePipelineState> p_ln, p_bias_act_res, p_f32_to_f16;
    id<MTLComputePipelineState> p_adaln, p_gate_res, p_split_mod, p_qkv_rope3d, p_add_b16, p_mha;

    id<MTLBuffer> b_in = nil, b_x = nil, b_x16 = nil, b_tmp = nil, b_coords = nil;
    id<MTLBuffer> b_temb_f32 = nil, b_temb = nil, b_mod = nil, b_ctx = nil;
    id<MTLBuffer> b_qkv = nil, b_q = nil, b_k = nil, b_v = nil, b_ao = nil, b_out = nil;
    size_t cap_m = 0, cap_b = 0, cap_ctx = 0;
    T3dCondition conditions[2];
    uint64_t calls = 0;

    // After a call that failed, the next one makes its buffers again.
    int failed() {
        cap_m = cap_b = cap_ctx = 0;
        for (auto& c : conditions) c = {};
        mb.drop({ &b_in, &b_x, &b_x16, &b_tmp, &b_coords, &b_temb_f32, &b_temb, &b_mod, &b_ctx, &b_qkv, &b_q, &b_k, &b_v, &b_ao,
                  &b_out });
        return -1;
    }

    // The slot of this condition. Its keys and values still have to be computed when `ready` is false.
    T3dCondition& condition(const float* ctx_img, int B, int S_ctx) {
        size_t rows = (size_t)B * S_ctx, bytes = rows * ctx_dim * 4;
        T3dCondition* c = nullptr;
        for (auto& k : conditions)
            if (k.ready && k.B == B && k.S_ctx == S_ctx && std::memcmp([k.f32 contents], ctx_img, bytes) == 0) c = &k;
        if (!c) {
            c = conditions[0].used <= conditions[1].used ? &conditions[0] : &conditions[1];
            c->ready = false;
            if (c->cap < rows) {
                c->cap = rows;
                c->f32 = mb.alloc(bytes);
                c->kv = mb.alloc(rows * d_model * 2 * 2 * num_layers);
            }
            if (cap_ctx < rows) { cap_ctx = rows; b_ctx = mb.alloc(rows * ctx_dim * 2); }
            c->B = B; c->S_ctx = S_ctx;
            if (!mb.refused) std::memcpy([c->f32 contents], ctx_img, bytes);
        }
        c->used = ++calls;
        return *c;
    }

    void ensure_bufs(int B, int S) {
        size_t M = (size_t)B * S;
        int D = d_model;
        if (cap_b < (size_t)B) {
            cap_b = B;
            b_temb_f32 = mb.alloc((size_t)B * D * 4); b_temb = mb.alloc((size_t)B * D * 2);
            b_mod = mb.alloc((size_t)B * 6 * D * 4);
        }
        if (cap_m < M) {
            cap_m = M;
            b_in = mb.alloc(M * std::max(in_dim, 8) * 4);
            b_x = mb.alloc(M * D * 4); b_x16 = mb.alloc(M * std::max(D, mlp_dim) * 2);
            b_tmp = mb.alloc(M * std::max({D, mlp_dim, out_dim_pad, 6 * D}) * 4);
            b_coords = mb.alloc(M * 3 * 4);
            b_qkv = mb.alloc(M * 3 * D * 2); b_q = mb.alloc(M * D * 2);
            b_k = mb.alloc(M * D * 2); b_v = mb.alloc(M * D * 2);
            b_ao = mb.alloc(M * D * 2); b_out = mb.alloc(M * out_dim * 4);
        }
    }

    int forward(const float* x_in, const float* coords, const float* temb_silu, const float* ctx_img,
                int B, int S, int S_ctx, float* out, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            ensure_bufs(B, S);
            T3dCondition* cond = (has_xattn && ctx_img && S_ctx > 0) ? &condition(ctx_img, B, S_ctx) : nullptr;
            if (!mb.has_room(g_last_error)) return failed();
            int M = B * S, D = d_model, H = num_heads, Dh = D / H;
            float sc = 1.0f / std::sqrt((float)Dh);
            int tpg = (D >= 512) ? 256 : 128;
            id<MTLBuffer> Wt = mb.weights.buf;

            std::memcpy([b_in contents], x_in, (size_t)M * in_dim * 4);
            if (has_rope3d && coords) std::memcpy([b_coords contents], coords, (size_t)M * 3 * 4);
            std::memcpy([b_temb_f32 contents], temb_silu, (size_t)B * D * 4);

            mb.begin_pass();
            {
                int nt = B * D;
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_temb_f32 offset:0 atIndex:0]; [e setBuffer:b_temb offset:0 atIndex:1];
                [e setBytes:&nt length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, nt);
                if (cond && !cond->ready) {
                    int nc = B * S_ctx * ctx_dim;
                    [e setBuffer:cond->f32 offset:0 atIndex:0]; [e setBuffer:b_ctx offset:0 atIndex:1];
                    [e setBytes:&nc length:sizeof(int) atIndex:2];
                    mb.disp_threads_1d(p_f32_to_f16, nc);
                }
                int ni = M * in_dim;
                [e setBuffer:b_in offset:0 atIndex:0]; [e setBuffer:b_x16 offset:0 atIndex:1];
                [e setBytes:&ni length:sizeof(int) atIndex:2];
                mb.disp_threads_1d(p_f32_to_f16, ni);
            }
            mb.gemm_nt(b_x16, 0, Wt, in_w, b_tmp, 0, M, D, in_dim, true);
            {
                CnnBiasActParams bp { M, D, D, 1, 0, 0, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:in_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_x offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, D, M);
            }

            NSUInteger slot_bytes = (NSUInteger)B * D * 4;
            for (int l = 0; l < num_layers; ++l) {
                const auto& lo = layers[l];
                mb.gemm_nt(b_temb, 0, Wt, lo.mod_w, b_tmp, 0, B, 6 * D, D, true);
                {
                    T3dModParams mp { B, 6, D, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.mod_b atIndex:1];
                    [e setBuffer:b_mod offset:0 atIndex:2]; [e setBytes:&mp length:sizeof(mp) atIndex:3];
                    mb.disp_threads_2d(p_split_mod, 6 * D, B, 64, 1);
                }
                // 1. AdaLN + Self-Attention (QK-Norm + 3D RoPE) + Gate Residual
                {
                    T3dAdalnParams ap { B, S, D, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_x offset:0 atIndex:0];
                    [e setBuffer:b_mod offset:0 * slot_bytes atIndex:1];
                    [e setBuffer:b_mod offset:1 * slot_bytes atIndex:2];
                    [e setBuffer:b_x16 offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                    mb.disp_groups(p_adaln, M, 1, 1, tpg);
                }
                mb.gemm_nt(b_x16, 0, Wt, lo.sa_qkv_w, b_qkv, 0, M, 3 * D, D, false);
                {
                    T3dQkvParams qp { B, S, H, Dh, 1, has_qk_norm, (has_rope3d && coords) ? 1 : 0, rope_theta, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_qkv offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.sa_qkv_b atIndex:1];
                    [e setBuffer:has_qk_norm ? Wt : mb.dummy offset:has_qk_norm ? lo.q_nw : 0 atIndex:2];
                    [e setBuffer:has_qk_norm ? Wt : mb.dummy offset:has_qk_norm ? lo.k_nw : 0 atIndex:3];
                    [e setBuffer:(has_rope3d && coords) ? b_coords : mb.dummy offset:0 atIndex:4];
                    [e setBuffer:b_q offset:0 atIndex:5]; [e setBuffer:b_k offset:0 atIndex:6]; [e setBuffer:b_v offset:0 atIndex:7];
                    [e setBytes:&qp length:sizeof(qp) atIndex:8];
                    mb.disp_groups(p_qkv_rope3d, M, H, 1, 32);
                    if (!mb.tiled_attn(Dh, tfp90::TiledAttnParams::rows(B, S, S, H, Dh, sc), {b_q}, {b_k}, {b_v}, {b_ao})) {
                        T3dMhaParams mp { B, S, S, H, Dh, sc };
                        [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1];
                        [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                        [e setBytes:&mp length:sizeof(mp) atIndex:4];
                        mb.disp_groups(p_mha, (S + 3) / 4, H, B, 128);
                    }
                }
                mb.gemm_nt(b_ao, 0, Wt, lo.sa_o_w, b_tmp, 0, M, D, D, true);
                {
                    T3dGateParams gp { B, S, D, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_tmp offset:0 atIndex:1];
                    [e setBuffer:Wt offset:lo.sa_o_b atIndex:2]; [e setBuffer:b_mod offset:2 * slot_bytes atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    mb.disp_threads_2d(p_gate_res, D, M);
                }
                // 2. DINOv2 Image Cross-Attention
                if (cond) {
                    int Mc = B * S_ctx;
                    NSUInteger part = (NSUInteger)Mc * D * 2, k_off = part * 2 * l, v_off = k_off + part;
                    {
                        CnnLnParams lp { M, D, 0, 1, ln_eps };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.ln_xa_w atIndex:1];
                        [e setBuffer:Wt offset:lo.ln_xa_b atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                        [e setBuffer:b_x16 offset:0 atIndex:4]; [e setBytes:&lp length:sizeof(lp) atIndex:5];
                        mb.disp_groups(p_ln, M, 1, 1, tpg);
                    }
                    mb.gemm_nt(b_x16, 0, Wt, lo.xa_q_w, b_q, 0, M, D, D, false);
                    auto addb = [&](id<MTLBuffer> buf, NSUInteger off, NSUInteger bo, int rows) {
                        T3dBiasParams bp { rows, D };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:buf offset:off atIndex:0]; [e setBuffer:Wt offset:bo atIndex:1];
                        [e setBytes:&bp length:sizeof(bp) atIndex:2];
                        mb.disp_threads_2d(p_add_b16, D, rows);
                    };
                    addb(b_q, 0, lo.xa_q_b, M);
                    if (!cond->ready) {
                        mb.gemm_nt(b_ctx, 0, Wt, lo.xa_k_w, cond->kv, k_off, Mc, D, ctx_dim, false);
                        mb.gemm_nt(b_ctx, 0, Wt, lo.xa_v_w, cond->kv, v_off, Mc, D, ctx_dim, false);
                        addb(cond->kv, k_off, lo.xa_k_b, Mc); addb(cond->kv, v_off, lo.xa_v_b, Mc);
                    }
                    {
                        if (!mb.tiled_attn(Dh, tfp90::TiledAttnParams::rows(B, S, S_ctx, H, Dh, sc), {b_q}, {cond->kv, k_off}, {cond->kv, v_off}, {b_ao})) {
                            T3dMhaParams mp { B, S, S_ctx, H, Dh, sc };
                            id<MTLComputeCommandEncoder> e = mb.cenc();
                            [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:cond->kv offset:k_off atIndex:1];
                            [e setBuffer:cond->kv offset:v_off atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                            [e setBytes:&mp length:sizeof(mp) atIndex:4];
                            mb.disp_groups(p_mha, (S + 3) / 4, H, B, 128);
                        }
                    }
                    mb.gemm_nt(b_ao, 0, Wt, lo.xa_o_w, b_tmp, 0, M, D, D, true);
                    {
                        CnnBiasActParams bp { M, D, D, 1, 0, 1, 0, 1, 0 };
                        id<MTLComputeCommandEncoder> e = mb.cenc();
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.xa_o_b atIndex:1];
                        [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:b_x offset:0 atIndex:3];
                        [e setBuffer:b_x offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                        [e setBytes:&bp length:sizeof(bp) atIndex:6];
                        mb.disp_threads_2d(p_bias_act_res, D, M);
                    }
                }
                // 3. AdaLN + GELU FFN + Gate Residual
                {
                    T3dAdalnParams ap { B, S, D, ln_eps };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_x offset:0 atIndex:0];
                    [e setBuffer:b_mod offset:3 * slot_bytes atIndex:1];
                    [e setBuffer:b_mod offset:4 * slot_bytes atIndex:2];
                    [e setBuffer:b_x16 offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                    mb.disp_groups(p_adaln, M, 1, 1, tpg);
                }
                mb.gemm_nt(b_x16, 0, Wt, lo.fc1_w, b_tmp, 0, M, mlp_dim, D, true);
                {
                    CnnBiasActParams bp { M, mlp_dim, mlp_dim, 1, 0, 0, 3, 0, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:lo.fc1_b atIndex:1];
                    [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                    [e setBuffer:mb.dummy offset:0 atIndex:4]; [e setBuffer:b_x16 offset:0 atIndex:5];
                    [e setBytes:&bp length:sizeof(bp) atIndex:6];
                    mb.disp_threads_2d(p_bias_act_res, mlp_dim, M);
                }
                mb.gemm_nt(b_x16, 0, Wt, lo.fc2_w, b_tmp, 0, M, D, mlp_dim, true);
                {
                    T3dGateParams gp { B, S, D, 1 };
                    id<MTLComputeCommandEncoder> e = mb.cenc();
                    [e setBuffer:b_x offset:0 atIndex:0]; [e setBuffer:b_tmp offset:0 atIndex:1];
                    [e setBuffer:Wt offset:lo.fc2_b atIndex:2]; [e setBuffer:b_mod offset:5 * slot_bytes atIndex:3];
                    [e setBytes:&gp length:sizeof(gp) atIndex:4];
                    mb.disp_threads_2d(p_gate_res, D, M);
                }
            }
            // Final AdaLN + Out proj
            mb.gemm_nt(b_temb, 0, Wt, fin_mod_w, b_tmp, 0, B, 2 * D, D, true);
            {
                T3dModParams mp { B, 2, D, 1 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:fin_mod_b atIndex:1];
                [e setBuffer:b_mod offset:0 atIndex:2]; [e setBytes:&mp length:sizeof(mp) atIndex:3];
                mb.disp_threads_2d(p_split_mod, 2 * D, B, 64, 1);
                T3dAdalnParams ap { B, S, D, ln_eps };
                [e setBuffer:b_x offset:0 atIndex:0];
                [e setBuffer:b_mod offset:0 * slot_bytes atIndex:1];
                [e setBuffer:b_mod offset:1 * slot_bytes atIndex:2];
                [e setBuffer:b_x16 offset:0 atIndex:3]; [e setBytes:&ap length:sizeof(ap) atIndex:4];
                mb.disp_groups(p_adaln, M, 1, 1, tpg);
            }
            mb.gemm_nt(b_x16, 0, Wt, out_w, b_tmp, 0, M, out_dim_pad, D, true);
            {
                CnnBiasActParams bp { M, out_dim, out_dim_pad, 1, 0, 0, 0, 1, 0 };
                id<MTLComputeCommandEncoder> e = mb.cenc();
                [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:Wt offset:out_b atIndex:1];
                [e setBuffer:mb.dummy offset:0 atIndex:2]; [e setBuffer:mb.dummy offset:0 atIndex:3];
                [e setBuffer:b_out offset:0 atIndex:4]; [e setBuffer:mb.dummy offset:0 atIndex:5];
                [e setBytes:&bp length:sizeof(bp) atIndex:6];
                mb.disp_threads_2d(p_bias_act_res, out_dim, M);
            }
            if (!mb.finish_pass(g_last_error)) return failed();
            if (cond) cond->ready = true;
            std::memcpy(out, [b_out contents], (size_t)M * out_dim * 4);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }
};

} // namespace

extern "C" {
const char* tf_trellis3d_last_error() { return g_last_error.c_str(); }
void tf_trellis3d_destroy(void* h) { if (h) delete static_cast<Trellis3dMetalEngine*>(h); }

void* tf_trellis3d_create(const char* shader_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        auto* eng = new Trellis3dMetalEngine();
        tfp90::JsonMeta meta;
        if (!eng->mb.init(shader_path, "tf_trellis3d.metal", "trellis3d", "tf_trellis3d_metal.metallib",
                          {"tf_metal_attn.metal", "tf_metal_cnn_core.metal"}, tfw_path, meta, g_last_error)) {
            delete eng; return nullptr;
        }
        NSDictionary* c = meta.cfg;
        eng->in_dim      = tfp90::j_int(c, "in_dim", 8);
        eng->out_dim     = tfp90::j_int(c, "out_dim", 8);
        eng->out_dim_pad = tfp90::j_int(c, "out_dim_pad", ((eng->out_dim + 7) / 8) * 8);
        eng->d_model     = tfp90::j_int(c, "d_model", 1024);
        eng->ctx_dim     = tfp90::j_int(c, "ctx_dim", eng->d_model);
        eng->num_layers  = tfp90::j_int(c, "num_layers", 12);
        eng->num_heads   = tfp90::j_int(c, "num_heads", 16);
        eng->mlp_dim     = tfp90::j_int(c, "mlp_dim", eng->d_model * 4);
        eng->has_qk_norm = tfp90::j_int(c, "has_qk_norm", 1);
        eng->has_rope3d  = tfp90::j_int(c, "has_rope3d", 1);
        eng->has_xattn   = tfp90::j_int(c, "has_xattn", 1);
        eng->rope_theta  = tfp90::j_float(c, "rope_theta", 10000.0f);
        eng->ln_eps      = tfp90::j_float(c, "ln_eps", 1e-6f);

        auto& m = eng->mb;
        eng->in_w = m.off("in.w"); eng->in_b = m.off("in.b");
        eng->fin_mod_w = m.off("fin.mod.w"); eng->fin_mod_b = m.off("fin.mod.b");
        eng->out_w = m.off("out.w"); eng->out_b = m.off("out.b");
        eng->layers.resize((size_t)eng->num_layers);
        for (int i = 0; i < eng->num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + "."; auto& lo = eng->layers[i];
            lo.mod_w = m.off(p + "mod.w"); lo.mod_b = m.off(p + "mod.b");
            lo.sa_qkv_w = m.off(p + "sa.qkv.w"); lo.sa_qkv_b = m.off(p + "sa.qkv.b");
            if (eng->has_qk_norm) { lo.q_nw = m.off(p + "q_nw"); lo.k_nw = m.off(p + "k_nw"); }
            lo.sa_o_w = m.off(p + "sa.o.w"); lo.sa_o_b = m.off(p + "sa.o.b");
            if (eng->has_xattn) {
                lo.ln_xa_w = m.off(p + "lnxa.w"); lo.ln_xa_b = m.off(p + "lnxa.b");
                lo.xa_q_w = m.off(p + "xa.q.w"); lo.xa_q_b = m.off(p + "xa.q.b");
                lo.xa_k_w = m.off(p + "xa.k.w"); lo.xa_k_b = m.off(p + "xa.k.b");
                lo.xa_v_w = m.off(p + "xa.v.w"); lo.xa_v_b = m.off(p + "xa.v.b");
                lo.xa_o_w = m.off(p + "xa.o.w"); lo.xa_o_b = m.off(p + "xa.o.b");
            }
            lo.fc1_w = m.off(p + "fc1.w"); lo.fc1_b = m.off(p + "fc1.b");
            lo.fc2_w = m.off(p + "fc2.w"); lo.fc2_b = m.off(p + "fc2.b");
        }
        if (!m.missing_key.empty()) { g_last_error = "Missing tensor: " + m.missing_key; delete eng; return nullptr; }
        eng->p_ln           = m.pso("cnn_layernorm_f32");
        eng->p_bias_act_res = m.pso_by4("cnn_bias_act_res_f32");
        eng->p_f32_to_f16   = m.pso_by4("cnn_f32_to_f16");
        eng->p_adaln        = m.pso("t3d_adaln_f32_to_f16");
        eng->p_gate_res     = m.pso("t3d_gate_res_f32");
        eng->p_split_mod    = m.pso("t3d_split_mod6_f32");
        eng->p_qkv_rope3d   = m.pso("t3d_qkv_qknorm_rope3d_f16");
        eng->p_add_b16      = m.pso("t3d_add_bias_f16");
        eng->p_mha          = m.pso("t3d_mha_f16");
        return (void*)eng;
    }
}

int tf_trellis3d_forward_f32(void* h, const float* x, const float* coords, const float* temb_silu,
                             const float* ctx_img, int B, int S, int S_ctx, float* out, double* ms) {
    if (!h || !x || !temb_silu || !out) return -1;
    return static_cast<Trellis3dMetalEngine*>(h)->forward(x, coords, temb_silu, ctx_img, B, S, S_ctx, out, ms);
}
}
