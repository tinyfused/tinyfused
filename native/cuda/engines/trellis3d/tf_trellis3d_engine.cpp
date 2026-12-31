// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA 3D Generation Engine (tf_trellis3d_engine.cpp)
// Covers Package 15: TRELLIS / TRELLIS.2 Sparse Structure Flow Transformer
//   (AdaLN-Zero + QK-RMSNorm + 3D RoPE + DINOv2 Image Cross-Attention + GELU FFN)
//   and Stable Fast 3D Triplane Transformer!

#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct T3dLayerOffs {
    uint64_t mod_w = 0, mod_b = 0;
    uint64_t sa_qkv_w = 0, sa_qkv_b = 0, q_nw = 0, k_nw = 0, sa_o_w = 0, sa_o_b = 0;
    uint64_t ln_xa_w = 0, ln_xa_b = 0, xa_q_w = 0, xa_q_b = 0, xa_k_w = 0, xa_k_b = 0, xa_v_w = 0, xa_v_b = 0, xa_o_w = 0, xa_o_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    // Pre-converted FP16 biases for cuBLASLt fused BIAS / GELU_BIAS epilogues!
    void *xa_q_b16 = nullptr, *xa_k_b16 = nullptr, *xa_v_b16 = nullptr, *fc1_b16 = nullptr;
};

struct T3dConfig {
    int in_dim = 8, out_dim = 8, out_dim_pad = 8;
    int d_model = 1024, ctx_dim = 1024;
    int num_layers = 12, num_heads = 16, mlp_dim = 4096;
    int has_qk_norm = 1, has_rope3d = 1, has_xattn = 1;
    int gelu_tanh = 1;  // the MLP's GELU: the tanh approximation, as in TRELLIS, or the exact form
    float rope_theta = 10000.0f, ln_eps = 1e-6f;
};

// The cross-attention keys and values of one image condition, for every layer. The caller names it by `id`. Ids are never
// used twice, so a condition that was released cannot be mistaken for a later one in the same slot. A released slot keeps
// its memory for the next condition, and with it the graphs that read it.
struct T3dCondition {
    uint64_t id = 0;     // 0: the slot is free
    int B = 0, S_ctx = 0;
    void* kv = nullptr;
    size_t bytes = 0;
};
constexpr size_t kMaxConditions = 4095;  // the slot takes 12 bits of the graph key

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_t3d_json(
    const std::string& path, T3dConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    c.in_dim      = cfg->get_int("in_dim", 8);
    c.out_dim     = cfg->get_int("out_dim", 8);
    c.out_dim_pad = cfg->get_int("out_dim_pad", ((c.out_dim + 7) / 8) * 8);
    c.d_model     = cfg->get_int("d_model", 1024);
    c.ctx_dim     = cfg->get_int("ctx_dim", c.d_model);
    c.num_layers  = cfg->get_int("num_layers", 12);
    c.num_heads   = cfg->get_int("num_heads", 16);
    c.mlp_dim     = cfg->get_int("mlp_dim", c.d_model * 4);
    c.has_qk_norm = cfg->get_int("has_qk_norm", 1);
    c.has_rope3d  = cfg->get_int("has_rope3d", 1);
    c.has_xattn   = cfg->get_int("has_xattn", 1);
    c.gelu_tanh   = cfg->get_int("gelu_tanh", 1);
    c.rope_theta  = cfg->get_float("rope_theta", 10000.0f);
    c.ln_eps      = cfg->get_float("ln_eps", 1e-6f);
    return true;
}

struct Trellis3dCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    T3dConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    uint64_t in_w = 0, in_b = 0, fin_mod_w = 0, fin_mod_b = 0, out_w = 0, out_b = 0;
    std::vector<T3dLayerOffs> layers;

    CUfunction fn_ln = nullptr, fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_gemv_f32 = nullptr, fn_adaln = nullptr, fn_gate_res = nullptr, fn_gate_res_v4 = nullptr;
    CUfunction fn_split_mod = nullptr, fn_qkv_rope3d = nullptr, fn_add_b16 = nullptr, fn_gelu_tanh = nullptr, fn_gate_norm = nullptr;
    tfcuda::CnnFa2 fa2;
    std::unordered_map<uint64_t, bool> warmed_graphs;

    void *d_in = nullptr, *d_x = nullptr, *d_x16 = nullptr, *d_tmp = nullptr;
    void *d_coords = nullptr, *d_temb_f32 = nullptr, *d_temb = nullptr, *d_mod = nullptr;
    void *d_ctx_f32 = nullptr, *d_ctx = nullptr;
    void *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr, *d_out = nullptr;
    size_t cap_m = 0, cap_c = 0, cap_b = 0, cap_mc = 0;
    std::vector<T3dCondition> conditions;
    uint64_t next_condition = 1;
    // Cache the last temb_silu so CFG cond/uncond passes at the same timestep reuse d_mod (cuts 151 MB GEMVs at B=1).
    std::vector<float> cached_temb;
    int cached_mod_B = 0;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void launch_gate_res(void* res, const void* delta, const void* bias, const void* gate, int B, int S, int D) {
        int M = B * S;
        void* ga[] = { &res, &delta, &bias, &gate, &B, &S, &D };
        if (fn_gate_res_v4 && (D & 3) == 0) {
            int D4 = D >> 2;
            launch(fn_gate_res_v4, (uint32_t)((D4 + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ga);
        } else {
            launch(fn_gate_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ga);
        }
    }

    void launch_f32_to_f16(const void* src, void* dst, int n) {
        int nt = ((n & 3) == 0) ? (n >> 2) : n;
        void* a[] = { &src, &dst, &n };
        launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, a);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    bool ensure_ctx_bufs(size_t Mc) {
        if (cap_mc >= Mc) return true;
        cap_mc = 0;
        tfcuda::graph_clear(ctx); warmed_graphs.clear();
        free_dev(d_ctx_f32); free_dev(d_ctx);
        if (cudaMalloc(&d_ctx_f32, std::max<size_t>(Mc * cfg.ctx_dim * 4, 256)) != cudaSuccess) { d_ctx_f32 = nullptr; return false; }
        if (cudaMalloc(&d_ctx, std::max<size_t>(Mc * cfg.ctx_dim * 2, 256)) != cudaSuccess) { d_ctx = nullptr; return false; }
        cap_mc = Mc;
        return true;
    }

    // Keys and values of the image condition in d_ctx for one layer: Mc rows each.
    void condition_kv(const T3dLayerOffs& lo, int Mc, void* k, void* v) {
        int D = cfg.d_model;
        if (lo.xa_k_b16 && lo.xa_v_b16) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, Mc, D, cfg.ctx_dim, CUDA_R_16F, d_ctx, CUDA_R_16F, wptr(lo.xa_k_w),
                                             CUDA_R_16F, k, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, lo.xa_k_b16, CUDA_R_16F);
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, Mc, D, cfg.ctx_dim, CUDA_R_16F, d_ctx, CUDA_R_16F, wptr(lo.xa_v_w),
                                             CUDA_R_16F, v, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, lo.xa_v_b16, CUDA_R_16F);
        } else {
            gemm(d_ctx, wptr(lo.xa_k_w), k, Mc, D, cfg.ctx_dim, false);
            gemm(d_ctx, wptr(lo.xa_v_w), v, Mc, D, cfg.ctx_dim, false);
            launch_add_bias(k, lo.xa_k_b, Mc);
            launch_add_bias(v, lo.xa_v_b, Mc);
        }
    }

    void launch_add_bias(void* buf, uint64_t bias, int rows) {
        const void* bp = wptr(bias);
        int D = cfg.d_model;
        void* a[] = { &buf, &bp, &rows, &D };
        launch(fn_add_b16, (uint32_t)((D + 63) / 64), (uint32_t)((rows + 3) / 4), 1, 64, 4, 1, a);
    }

    // Bytes of the keys (or values) of one layer. Every part starts at an aligned address, which the attention needs.
    size_t condition_part(int B, int S_ctx) const { return ((size_t)B * S_ctx * cfg.d_model * 2 + 255) & ~(size_t)255; }

    int create_condition(const float* ctx_img, int B, int S_ctx, uint64_t* id) {
        if (!cfg.has_xattn) { g_last_error = "trellis3d: this model takes no image condition"; return -1; }
        if (B <= 0 || S_ctx <= 0) { g_last_error = "trellis3d: invalid shape of the image condition"; return -1; }
        const size_t part = condition_part(B, S_ctx), need = part * 2 * layers.size();
        size_t slot = conditions.size();
        for (size_t i = 0; i < conditions.size(); ++i) {
            if (conditions[i].id) continue;
            // A slot that is large enough, or else any free one.
            if (slot == conditions.size() || (conditions[slot].bytes < need && conditions[i].bytes >= need)) slot = i;
        }
        if (slot == kMaxConditions) { g_last_error = "trellis3d: too many image conditions, release some"; return -1; }
        if (slot == conditions.size()) conditions.emplace_back();
        T3dCondition& c = conditions[slot];
        if (c.bytes < need) {
            tfcuda::graph_clear(ctx); warmed_graphs.clear();  // they hold the address
            free_dev(c.kv); c.bytes = 0;
            if (cudaMalloc(&c.kv, std::max<size_t>(need, 256)) != cudaSuccess) {
                c.kv = nullptr; g_last_error = "trellis3d cudaMalloc OOM"; return -1;
            }
            c.bytes = need;
        }
        const int Mc = B * S_ctx;
        if (!ensure_ctx_bufs((size_t)Mc)) { g_last_error = "trellis3d cudaMalloc OOM"; return -1; }
        cudaMemcpyAsync(d_ctx_f32, ctx_img, (size_t)Mc * cfg.ctx_dim * 4, cudaMemcpyHostToDevice, ctx.stream);
        launch_f32_to_f16(d_ctx_f32, d_ctx, Mc * cfg.ctx_dim);
        for (size_t l = 0; l < layers.size(); ++l) {
            char* k = static_cast<char*>(c.kv) + part * 2 * l;
            condition_kv(layers[l], Mc, k, k + part);
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "trellis3d: the image condition failed"; return -1;
        }
        c.B = B; c.S_ctx = S_ctx; c.id = next_condition++;
        *id = c.id;
        return 0;
    }

    int release_condition(uint64_t id) {
        for (auto& c : conditions) if (id && c.id == id) { c.id = 0; return 0; }
        g_last_error = "trellis3d: unknown or released image condition";
        return -1;
    }

    bool ensure_bufs(int B, int S, int S_ctx) {
        size_t M = (size_t)B * S, Mc = (size_t)B * std::max(S_ctx, 1);
        int D = cfg.d_model;
        bool realloced = false;
        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        if (cap_m < M) {
            realloced = true; cap_m = 0;
            free_dev(d_in); free_dev(d_x); free_dev(d_x16); free_dev(d_tmp);
            free_dev(d_coords); free_dev(d_qkv); free_dev(d_q); free_dev(d_ao); free_dev(d_out);
            cm(&d_in,     M * std::max(cfg.in_dim, 8) * 4);
            cm(&d_x,      M * D * 4);
            cm(&d_x16,    M * std::max(D, cfg.mlp_dim) * 2);
            cm(&d_tmp,    M * std::max({D, cfg.mlp_dim, cfg.out_dim_pad}) * 4);
            cm(&d_coords, M * 3 * 4);
            cm(&d_qkv,    M * (3 * D) * 2);
            cm(&d_q,      M * D * 2);
            cm(&d_ao,     M * D * 2);
            cm(&d_out,    M * cfg.out_dim * 4);
            if (ok) cap_m = M;
        }
        if (ok && cap_b < (size_t)B) {
            realloced = true; cap_b = 0;
            cached_mod_B = 0; cached_temb.clear();
            free_dev(d_temb_f32); free_dev(d_temb); free_dev(d_mod);
            cm(&d_temb_f32, (size_t)B * D * 4);
            cm(&d_temb,     (size_t)B * D * 2);
            cm(&d_mod,      (size_t)B * (6 * cfg.num_layers + 2) * D * 4);  // every layer, then the output
            if (ok) cap_b = (size_t)B;
        }
        ok = ok && ensure_ctx_bufs(Mc);
        size_t mk = std::max(M, Mc);
        if (ok && cap_c < mk) {
            realloced = true; cap_c = 0;
            free_dev(d_k); free_dev(d_v);
            cm(&d_k, mk * D * 2);
            cm(&d_v, mk * D * 2);
            if (ok) cap_c = mk;
        }
        if (realloced) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
        return ok;
    }

    // The image condition comes as an array (ctx_img, S_ctx) or as the id of create_condition.
    int forward(const float* x_in, const float* coords, const float* temb_silu, const float* ctx_img, uint64_t condition,
                int B, int S, int S_ctx, float* out, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        size_t slot = 0;
        if (condition) {
            while (slot < conditions.size() && conditions[slot].id != condition) ++slot;
            if (slot == conditions.size()) { g_last_error = "trellis3d: unknown or released image condition"; return -1; }
            if (conditions[slot].B != B) {
                g_last_error = "trellis3d: the image condition has " + std::to_string(conditions[slot].B) +
                               " batch items, the input has " + std::to_string(B);
                return -1;
            }
            S_ctx = conditions[slot].S_ctx;
        }
        char* kept = condition ? static_cast<char*>(conditions[slot].kv) : nullptr;
        const size_t kept_part = condition ? condition_part(B, S_ctx) : 0;
        if (!ensure_bufs(B, S, condition ? 0 : S_ctx)) { g_last_error = "trellis3d cudaMalloc OOM"; return -1; }
        int M = B * S, D = cfg.d_model, H = cfg.num_heads, Dh = D / H;
        float sc = 1.0f / std::sqrt((float)Dh);
        uint32_t tpg = (D >= 512) ? 256 : 128;
        bool use_rope = (cfg.has_rope3d && coords != nullptr);
        bool use_xattn = (cfg.has_xattn && (ctx_img != nullptr || kept) && S_ctx > 0);

        const size_t temb_elems = (size_t)B * D;
        const bool reuse_mod = (cached_mod_B == B && cached_temb.size() == temb_elems &&
                                std::memcmp(temb_silu, cached_temb.data(), temb_elems * sizeof(float)) == 0);

        cudaMemcpyAsync(d_in, x_in, (size_t)M * cfg.in_dim * 4, cudaMemcpyHostToDevice, ctx.stream);
        if (use_rope) {
            cudaMemcpyAsync(d_coords, coords, (size_t)M * 3 * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (use_xattn && !kept) {
            cudaMemcpyAsync(d_ctx_f32, ctx_img, (size_t)B * S_ctx * cfg.ctx_dim * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        if (!reuse_mod) {
            cudaMemcpyAsync(d_temb_f32, temb_silu, temb_elems * sizeof(float), cudaMemcpyHostToDevice, ctx.stream);
            launch_f32_to_f16(d_temb_f32, d_temb, B * D);
            // [B, K * D] -> [K, B, D] for every layer and the output, which has a shift and a scale only
            for (int l = 0; l <= cfg.num_layers; ++l) {
                const bool last = l == cfg.num_layers;
                int K = last ? 2 : 6, KD = K * D;
                const void* mw = wptr(last ? fin_mod_w : layers[l].mod_w), *mb = wptr(last ? fin_mod_b : layers[l].mod_b);
                float* to = static_cast<float*>(d_mod) + (size_t)l * 6 * B * D;
                if (B == 1) {
                    int hb0 = 0, act0 = 0;
                    void* ga[] = { &d_temb, &mw, &mb, &to, &B, &KD, &D, &hb0, &act0 };
                    launch(fn_gemv_f32, (uint32_t)((KD + 3) / 4), 1, 1, 128, 1, 1, ga);
                } else {
                    gemm(d_temb, mw, d_tmp, B, KD, D, true);
                    void* ma[] = { &d_tmp, &mb, &to, &B, &K, &D };
                    launch(fn_split_mod, (uint32_t)((KD + 63) / 64), (uint32_t)B, 1, 64, 1, 1, ma);
                }
            }
        }

        auto run_compute = [&]() {
            if (use_xattn && !kept) launch_f32_to_f16(d_ctx_f32, d_ctx, B * S_ctx * cfg.ctx_dim);

            // Input projection [B*S, in_dim] -> [B*S, D]
            {
                launch_f32_to_f16(d_in, d_x16, M * cfg.in_dim);
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, cfg.in_dim, CUDA_R_16F, d_x16, CUDA_R_16F, wptr(in_w),
                                                 CUDA_R_32F, d_x, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(in_b), CUDA_R_32F);
            }

            const auto adaln = [&](const float* sh, const float* sc_) {
                void* a[] = { &d_x, &sh, &sc_, &d_x16, &B, &S, &D, &cfg.ln_eps };
                launch(fn_adaln, (uint32_t)M, 1, 1, tpg, 1, 1, a);
            };
            // x += gate * (delta + bias), then d_x16 = the normalised x: adaptive with [B, D] shift and scale, or a plain norm.
            const auto gate_norm = [&](const void* delta, uint64_t bias, const float* gate, const void* sh, const void* sc_, int adaptive) {
                const void* bp = wptr(bias);
                if ((D & 3) == 0 && D <= (int)tpg * 16) {
                    void* a[] = { &d_x, &delta, &bp, &gate, &sh, &sc_, &adaptive, &d_x16, &B, &S, &D, &cfg.ln_eps };
                    launch(fn_gate_norm, (uint32_t)M, 1, 1, tpg, 1, 1, a);
                    return;
                }
                launch_gate_res(d_x, delta, bp, gate, B, S, D);
                if (adaptive) {
                    adaln(static_cast<const float*>(sh), static_cast<const float*>(sc_));
                } else {
                    void* null32 = nullptr;
                    void* a[] = { &d_x, &sc_, &sh, &null32, &d_x16, &M, &D, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, a);
                }
            };
            {
                const float* first = static_cast<const float*>(d_mod);
                adaln(first, first + (size_t)B * D);
            }
            int has_r3d = use_rope ? 1 : 0;
            void* coords_p = use_rope ? d_coords : nullptr;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const auto& lo = layers[l];
                const float* mod = static_cast<const float*>(d_mod) + (size_t)l * 6 * B * D;
                const float* gt1 = mod + (size_t)2 * B * D;
                const float *sh2 = mod + (size_t)3 * B * D, *sc2 = mod + (size_t)4 * B * D, *gt2 = mod + (size_t)5 * B * D;
                const float* next = mod + (size_t)6 * B * D;  // of the next layer, or of the output

                // 1. Self-attention (QK-norm + 3D RoPE), gated residual and the next normalisation
                gemm(d_x16, wptr(lo.sa_qkv_w), d_qkv, M, 3 * D, D, false);
                {
                    const void* qb = wptr(lo.sa_qkv_b);
                    const void* qn = wptr(cfg.has_qk_norm ? lo.q_nw : 0);
                    const void* kn = wptr(cfg.has_qk_norm ? lo.k_nw : 0);
                    void* qa[] = { &d_qkv, &qb, &qn, &kn, &coords_p, &d_q, &d_k, &d_v, &B, &S, &H, &Dh, &cfg.has_qk_norm, &has_r3d, &cfg.rope_theta, &cfg.ln_eps };
                    launch(fn_qkv_rope3d, (uint32_t)M, (uint32_t)H, 1, 32, 1, 1, qa);
                    fa2.run(ctx, d_q, d_k, d_v, d_ao, B, S, S, H, H, Dh, 0, sc);
                }
                gemm(d_ao, wptr(lo.sa_o_w), d_tmp, M, D, D, true);
                if (use_xattn) gate_norm(d_tmp, lo.sa_o_b, gt1, wptr(lo.ln_xa_b), wptr(lo.ln_xa_w), 0);
                else gate_norm(d_tmp, lo.sa_o_b, gt1, sh2, sc2, 1);

                // 2. DINOv2 Image Conditioning Cross-Attention (Fused BIAS epilogues + beta=1 residual!)
                if (use_xattn) {
                    if (lo.xa_q_b16) {
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, D, CUDA_R_16F, d_x16, CUDA_R_16F, wptr(lo.xa_q_w),
                                                         CUDA_R_16F, d_q, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, lo.xa_q_b16, CUDA_R_16F);
                    } else {
                        gemm(d_x16, wptr(lo.xa_q_w), d_q, M, D, D, false);
                        launch_add_bias(d_q, lo.xa_q_b, M);
                    }
                    void* k = kept ? kept + kept_part * 2 * (size_t)l : d_k;
                    void* v = kept ? static_cast<char*>(k) + kept_part : d_v;
                    if (!kept) condition_kv(lo, B * S_ctx, k, v);
                    fa2.run(ctx, d_q, k, v, d_ao, B, S, S_ctx, H, H, Dh, 0, sc);
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(lo.xa_o_w),
                                                     CUDA_R_32F, d_x, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(lo.xa_o_b), CUDA_R_32F);
                    adaln(sh2, sc2);
                }

                // 3. FFN + gated residual. cuBLASLt's GELU epilogue is the tanh approximation (measured), so the
                // exact form needs its own pass.
                if (cfg.gelu_tanh && lo.fc1_b16 && tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, cfg.mlp_dim, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_GELU_BIAS)) {
                    // d_tmp has M*mlp_dim*4 bytes (>= M*mlp_dim*2); d_qkv has M*3*D*2 = M*6*D bytes (>= M*D*4 for fc2!)
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, cfg.mlp_dim, D, CUDA_R_16F, d_x16, CUDA_R_16F, wptr(lo.fc1_w),
                                                     CUDA_R_16F, d_tmp, 1.0f, 0.0f, CUBLASLT_EPILOGUE_GELU_BIAS, lo.fc1_b16, CUDA_R_16F);
                    gemm(d_tmp, wptr(lo.fc2_w), d_qkv, M, D, cfg.mlp_dim, true);
                    gate_norm(d_qkv, lo.fc2_b, gt2, next, next + (size_t)B * D, 1);
                } else {
                    gemm(d_x16, wptr(lo.fc1_w), d_tmp, M, cfg.mlp_dim, D, true);
                    const void* bp = wptr(lo.fc1_b), *z = nullptr;
                    void* null32 = nullptr;
                    int hb = 1, hg = 0, hr = 0, act = 3; // exact GELU
                    void* fa[] = { &d_tmp, &bp, &z, &z, &null32, &d_x16, &M, &cfg.mlp_dim, &cfg.mlp_dim, &hb, &hg, &hr, &act };
                    const uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
                    if (cfg.gelu_tanh) {
                        void* ta[] = { &d_tmp, &bp, &d_x16, &M, &cfg.mlp_dim };
                        launch(fn_gelu_tanh, (uint32_t)((cfg.mlp_dim + 63) / 64), gy, 1, 64, 4, 1, ta);
                    } else if (fn_bias_act_res_v4 && (cfg.mlp_dim & 3) == 0) {
                        int M4 = cfg.mlp_dim >> 2;
                        launch(fn_bias_act_res_v4, (uint32_t)((M4 + 63) / 64), gy, 1, 64, 4, 1, fa);
                    } else {
                        launch(fn_bias_act_res, (uint32_t)((cfg.mlp_dim + 63) / 64), gy, 1, 64, 4, 1, fa);
                    }
                    gemm(d_x16, wptr(lo.fc2_w), d_tmp, M, D, cfg.mlp_dim, true);
                    gate_norm(d_tmp, lo.fc2_b, gt2, next, next + (size_t)B * D, 1);
                }
            }

            // Output projection -> [B, S, out_dim]
            gemm(d_x16, wptr(out_w), d_tmp, M, cfg.out_dim_pad, D, true);
            {
                const void* ob = wptr(out_b), *z = nullptr;
                void* null16 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 0;
                void* oa[] = { &d_tmp, &ob, &z, &z, &d_out, &null16, &M, &cfg.out_dim, &cfg.out_dim_pad, &hb, &hg, &hr, &act };
                launch(fn_bias_act_res, (uint32_t)((cfg.out_dim + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, oa);
            }
        };

        uint64_t gkey = ((uint64_t)B << 40) ^ ((uint64_t)S << 20) ^ ((uint64_t)S_ctx << 2) ^
                        ((uint64_t)use_rope << 1) ^ (uint64_t)use_xattn ^ ((uint64_t)(kept ? slot + 1 : 0) << 52);
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs[gkey]) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_compute();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    run_compute();
                }
            } else {
                run_compute();
            }
        } else {
            run_compute();
            warmed_graphs[gkey] = true;
        }

        cudaMemcpyAsync(out, d_out, (size_t)M * cfg.out_dim * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            cached_mod_B = 0; cached_temb.clear();
            lt_failed = false; g_last_error = "trellis3d forward failed"; return -1;
        }
        if (!reuse_mod) {
            cached_mod_B = B;
            cached_temb.assign(temb_silu, temb_silu + temb_elems);
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~Trellis3dCudaEngine() {
        for (auto& lo : layers) {
            free_dev(lo.xa_q_b16); free_dev(lo.xa_k_b16); free_dev(lo.xa_v_b16); free_dev(lo.fc1_b16);
        }
        free_dev(d_in); free_dev(d_x); free_dev(d_x16); free_dev(d_tmp);
        free_dev(d_coords); free_dev(d_temb_f32); free_dev(d_temb); free_dev(d_mod);
        free_dev(d_ctx_f32); free_dev(d_ctx);
        for (auto& c : conditions) free_dev(c.kv);
        free_dev(d_qkv); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_ao); free_dev(d_out);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_trellis3d_last_error() { return g_last_error.c_str(); }
void tf_trellis3d_destroy(void* h) { if (h) delete static_cast<Trellis3dCudaEngine*>(h); }

void* tf_trellis3d_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_trellis3d_cuda.cuh", "trellis3d");
    if (resolved.empty()) { g_last_error = "Cannot find tf_trellis3d_cuda.cuh"; return nullptr; }
    auto* eng = new Trellis3dCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string tfw_s(tfw_path);
    if (!parse_t3d_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_trellis3d_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_ln              = gf("cnn_layernorm_f32");
    eng->fn_bias_act_res    = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4 = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_f32_to_f16      = gf("cnn_f32_to_f16");
    eng->fn_gemv_f32        = gf("cnn_gemv_f16_f32");
    eng->fn_adaln           = gf("t3d_adaln_f32_to_f16");
    eng->fn_gate_res        = gf("t3d_gate_res_f32");
    eng->fn_gate_res_v4     = gf("t3d_gate_res_vec4_f32");
    eng->fn_split_mod       = gf("t3d_split_mod6_f32");
    eng->fn_qkv_rope3d      = gf("t3d_qkv_qknorm_rope3d_f16");
    eng->fn_add_b16         = gf("t3d_add_bias_f16");
    eng->fn_gate_norm       = gf("t3d_gate_norm_f32_to_f16");
    eng->fn_gelu_tanh       = gf("t3d_bias_gelu_tanh_f32_to_f16");
    eng->fa2.load(eng->mod);

    const auto& c = eng->cfg;
    // The kernel that normalises and rotates the queries and keys has room for 128 channels per head.
    if (c.num_layers < 1 || c.num_heads < 1 || c.d_model % c.num_heads || c.d_model / c.num_heads > 128) {
        g_last_error = "trellis3d: unsupported layers or heads";
        tf_trellis3d_destroy(eng);
        return nullptr;
    }
    eng->in_w = eng->off("in.w"); eng->in_b = eng->off("in.b");
    eng->fin_mod_w = eng->off("fin.mod.w"); eng->fin_mod_b = eng->off("fin.mod.b");
    eng->out_w = eng->off("out.w"); eng->out_b = eng->off("out.b");
    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        auto& lo = eng->layers[i];
        lo.mod_w = eng->off(p + "mod.w"); lo.mod_b = eng->off(p + "mod.b");
        lo.sa_qkv_w = eng->off(p + "sa.qkv.w"); lo.sa_qkv_b = eng->off(p + "sa.qkv.b");
        if (c.has_qk_norm) { lo.q_nw = eng->off(p + "q_nw"); lo.k_nw = eng->off(p + "k_nw"); }
        lo.sa_o_w = eng->off(p + "sa.o.w"); lo.sa_o_b = eng->off(p + "sa.o.b");
        if (c.has_xattn) {
            lo.ln_xa_w = eng->off(p + "lnxa.w"); lo.ln_xa_b = eng->off(p + "lnxa.b");
            lo.xa_q_w = eng->off(p + "xa.q.w"); lo.xa_q_b = eng->off(p + "xa.q.b");
            lo.xa_k_w = eng->off(p + "xa.k.w"); lo.xa_k_b = eng->off(p + "xa.k.b");
            lo.xa_v_w = eng->off(p + "xa.v.w"); lo.xa_v_b = eng->off(p + "xa.v.b");
            lo.xa_o_w = eng->off(p + "xa.o.w"); lo.xa_o_b = eng->off(p + "xa.o.b");
            if (eng->missing_key.empty()) {
                lo.xa_q_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(lo.xa_q_b), (size_t)c.d_model);
                lo.xa_k_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(lo.xa_k_b), (size_t)c.d_model);
                lo.xa_v_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(lo.xa_v_b), (size_t)c.d_model);
            }
        }
        lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = eng->off(p + "fc1.b");
        lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = eng->off(p + "fc2.b");
        if (eng->missing_key.empty()) {
            lo.fc1_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(lo.fc1_b), (size_t)c.mlp_dim);
        }
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_trellis3d_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_trellis3d_forward_f32(void* h, const float* x, const float* coords, const float* temb_silu,
                             const float* ctx_img, int B, int S, int S_ctx, float* out, double* ms) {
    if (!h || !x || !temb_silu || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<Trellis3dCudaEngine*>(h), g_last_error, -1)
    return static_cast<Trellis3dCudaEngine*>(h)->forward(x, coords, temb_silu, ctx_img, 0, B, S, S_ctx, out, ms);
}

// Projects the image condition [B, S_ctx, ctx_dim] to the keys and values of every layer and keeps them on the GPU. The
// array may change or go away afterwards. Every denoising step of the same image can then name the id.
int tf_trellis3d_condition_create_f32(void* h, const float* ctx_img, int B, int S_ctx, unsigned long long* id) {
    if (!h || !ctx_img || !id) return -1;
    TFCUDA_GUARD_CALL(static_cast<Trellis3dCudaEngine*>(h), g_last_error, -1)
    uint64_t made = 0;
    const int rc = static_cast<Trellis3dCudaEngine*>(h)->create_condition(ctx_img, B, S_ctx, &made);
    *id = made;
    return rc;
}

int tf_trellis3d_condition_release(void* h, unsigned long long id) {
    if (!h) return -1;
    TFCUDA_GUARD_CALL(static_cast<Trellis3dCudaEngine*>(h), g_last_error, -1)
    return static_cast<Trellis3dCudaEngine*>(h)->release_condition(id);
}

int tf_trellis3d_forward_condition_f32(void* h, const float* x, const float* coords, const float* temb_silu,
                                       unsigned long long condition, int B, int S, float* out, double* ms) {
    if (!h || !x || !temb_silu || !out || !condition) return -1;
    TFCUDA_GUARD_CALL(static_cast<Trellis3dCudaEngine*>(h), g_last_error, -1)
    return static_cast<Trellis3dCudaEngine*>(h)->forward(x, coords, temb_silu, nullptr, condition, B, S, 0, out, ms);
}

} // extern "C"
