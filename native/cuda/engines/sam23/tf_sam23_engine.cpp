// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA SAM 2.1 (Hiera + Memory Attention) & SAM 3 Engine (tf_sam23_engine.cpp)
// Covers Package 11:
//   - Config-driven Hiera multi-scale image encoder (arbitrary depths/widths: Base+/Large)
//   - 2D-RoPE Video Memory Attention (SAM 2.1) & Text/Concept Prompt Cross-Attention (SAM 3)
//   - Hypernetwork Mask Decoder (masks [B, N_masks, H, W])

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

struct CnnIm2ColParams {
    int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw;
};

struct HieraBlockCfg {
    int dim_in = 144, dim_out = 144, heads = 2, win_size = 8, q_pool = 0, mlp_dim = 576;
    uint64_t ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, proj_w = 0, proj_b = 0;
    uint64_t skip_w = 0, skip_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    void* fc1_b16 = nullptr;
};

struct MemLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0, sa_qkv_w = 0, sa_qkv_b = 0, sa_o_w = 0, sa_o_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0, xa_q_w = 0, xa_q_b = 0, xa_k_w = 0, xa_k_b = 0;
    uint64_t xa_v_w = 0, xa_v_b = 0, xa_o_w = 0, xa_o_b = 0;
    uint64_t ln3_w = 0, ln3_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    void *xa_q_b16 = nullptr, *xa_k_b16 = nullptr, *xa_v_b16 = nullptr, *fc1_b16 = nullptr;
};

struct Sam23Config {
    int in_c = 3;
    int stem_dim = 144;
    int fpn_dim = 256;
    int mem_dim = 64;     // 64 for SAM 2.1 memory bank, 256 for SAM 3 text/concept tokens
    int mem_layers = 4;
    int mem_heads = 8;
    int mem_mlp_dim = 1024;
    float rope_theta = 10000.0f;
    float ln_eps = 1e-6f;
    std::vector<HieraBlockCfg> blocks;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_sam23_json(
    const std::string& path, Sam23Config& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);

    c.in_c        = cfg->get_int("in_c", 3);
    c.stem_dim    = cfg->get_int("stem_dim", 144);
    c.fpn_dim     = cfg->get_int("fpn_dim", 256);
    c.mem_dim     = cfg->get_int("mem_dim", 64);
    c.mem_layers  = cfg->get_int("mem_layers", 4);
    c.mem_heads   = cfg->get_int("mem_heads", 8);
    c.mem_mlp_dim = cfg->get_int("mem_mlp_dim", 1024);
    c.rope_theta  = cfg->get_float("rope_theta", 10000.0f);
    c.ln_eps      = cfg->get_float("ln_eps", 1e-6f);

    const auto* bj = cfg->get("blocks");
    if (!bj || bj->type != tfcuda::JsonVal::J_ARR) { err = "Missing blocks"; return false; }
    for (const auto& it : bj->aval) {
        HieraBlockCfg b;
        b.dim_in   = it.get_int("dim_in", 144);
        b.dim_out  = it.get_int("dim_out", b.dim_in);
        b.heads    = it.get_int("heads", 2);
        b.win_size = it.get_int("win_size", 8);
        b.q_pool   = it.get_int("q_pool", 0);
        b.mlp_dim  = it.get_int("mlp_dim", b.dim_out * 4);
        c.blocks.push_back(b);
    }
    return true;
}

struct Sam23CudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    Sam23Config cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    uint64_t stem_w = 0, stem_b = 0, pos2d = 0;
    size_t pos_bytes = 0;  // size of the position table, with up to 255 bytes of padding
    uint64_t neck_w = 0, neck_b = 0, mem_fin_ln_w = 0, mem_fin_ln_b = 0;
    std::vector<MemLayerOffs> mem_layers;

    CUfunction fn_gelu16 = nullptr, fn_im2col = nullptr, fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_ln = nullptr, fn_pool2d = nullptr, fn_add_pos = nullptr;
    CUfunction fn_win_part = nullptr, fn_win_unpart = nullptr, fn_split_qkv = nullptr;
    CUfunction fn_mp16 = nullptr, fn_rope2d = nullptr, fn_add_b16 = nullptr;
    tfcuda::CnnFa2 fa2;
    std::unordered_map<uint64_t, bool> warmed_graphs;

    void *d_in = nullptr, *d_a = nullptr, *d_b = nullptr, *d_col = nullptr, *d_tmp = nullptr;
    void *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_q2 = nullptr, *d_ao = nullptr;
    void *d_mem_f32 = nullptr, *d_mem = nullptr;
    size_t cap_act = 0, cap_col = 0, cap_qkv = 0, cap_mem = 0;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    bool ensure_bufs(int B, int H, int W, int M_mem) {
        int H0 = (H + 6 - 7) / 4 + 1, W0 = (W + 6 - 7) / 4 + 1;
        int max_d = std::max(cfg.fpn_dim, cfg.stem_dim), max_mlp = cfg.mem_mlp_dim;
        for (const auto& b : cfg.blocks) {
            max_d = std::max({max_d, b.dim_in, b.dim_out});
            max_mlp = std::max(max_mlp, b.mlp_dim);
        }
        size_t need_act = (size_t)B * H * W * std::max(cfg.in_c, 4) * 4;
        need_act = std::max(need_act, (size_t)B * H0 * W0 * max_d * 4);
        size_t need_col = std::max((size_t)B * H0 * W0 * (49 * cfg.in_c) * 2, (size_t)B * H0 * W0 * max_mlp * 4);
        size_t need_qkv = (size_t)B * std::max(H0 * W0, std::max(M_mem, 1)) * (3 * max_d) * 2;
        size_t need_mem = (size_t)B * std::max(M_mem, 1) * std::max(cfg.mem_dim, 8) * 2;
        bool realloced = false;
        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };

        if (cap_act < need_act) {
            realloced = true; cap_act = 0;
            free_dev(d_in); free_dev(d_a); free_dev(d_b);
            cm(&d_in, need_act); cm(&d_a, need_act); cm(&d_b, need_act);
            if (ok) cap_act = need_act;
        }
        if (ok && cap_col < need_col) {
            realloced = true; cap_col = 0;
            free_dev(d_col); free_dev(d_tmp);
            cm(&d_col, need_col); cm(&d_tmp, need_col);
            if (ok) cap_col = need_col;
        }
        if (ok && cap_qkv < need_qkv) {
            realloced = true; cap_qkv = 0;
            free_dev(d_qkv); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_q2); free_dev(d_ao);
            cm(&d_qkv, need_qkv); cm(&d_q, need_qkv); cm(&d_k, need_qkv);
            cm(&d_v, need_qkv); cm(&d_q2, need_qkv); cm(&d_ao, need_qkv);
            if (ok) cap_qkv = need_qkv;
        }
        if (ok && cap_mem < need_mem) {
            realloced = true; cap_mem = 0;
            free_dev(d_mem_f32); free_dev(d_mem);
            cm(&d_mem_f32, need_mem * 2); cm(&d_mem, need_mem);
            if (ok) cap_mem = need_mem;
        }
        if (realloced) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
        return ok;
    }

    // The kernels index the position table and the windows without a check, so a size they cannot take stops here.
    bool accepts(int B, int H, int W, int M_mem) {
        if (B <= 0 || H <= 0 || W <= 0 || M_mem < 0) { g_last_error = "sam23: invalid input shape"; return false; }
        int h = (H + 6 - 7) / 4 + 1, w = (W + 6 - 7) / 4 + 1;
        const size_t need = (size_t)h * w * cfg.stem_dim * 4;
        if (need > pos_bytes || pos_bytes - need >= 256) {
            g_last_error = "sam23: an image of " + std::to_string(H) + "x" + std::to_string(W) + " has " +
                           std::to_string((size_t)h * w) + " places, the position table has " +
                           std::to_string(pos_bytes / ((size_t)cfg.stem_dim * 4));
            return false;
        }
        for (const auto& b : cfg.blocks) {
            if (b.q_pool) { h >>= 1; w >>= 1; }
            else if (b.win_size > 0 && b.win_size < h && (h % b.win_size || w % b.win_size)) {
                g_last_error = "sam23: a feature map of " + std::to_string(h) + "x" + std::to_string(w) +
                               " does not divide into windows of " + std::to_string(b.win_size) + ", and padding is not implemented";
                return false;
            }
            if (h == 0 || w == 0) { g_last_error = "sam23: the image is too small for the pooling stages"; return false; }
        }
        return true;
    }

    int forward(const float* img_nhwc, const float* mem_f32, int B, int H, int W, int M_mem,
                float* out_feat, int* out_h, int* out_w, double* out_ms) {
        if (!accepts(B, H, W, M_mem)) return -1;
        if (B > 8) {
            auto t0 = std::chrono::steady_clock::now();
            int fh = (H + 6 - 7) / 4 + 1, fw = (W + 6 - 7) / 4 + 1;
            for (const auto& blk : cfg.blocks) if (blk.q_pool) { fh >>= 1; fw >>= 1; }
            size_t img_s = (size_t)H * W * cfg.in_c;
            size_t mem_s = (size_t)std::max(M_mem, 0) * cfg.mem_dim;
            size_t out_s = (size_t)fh * fw * cfg.fpn_dim;
            for (int b0 = 0; b0 < B; b0 += 8) {
                int cb = std::min(8, B - b0);
                int rc = forward(img_nhwc + (size_t)b0 * img_s,
                                 mem_f32 ? (mem_f32 + (size_t)b0 * mem_s) : nullptr,
                                 cb, H, W, M_mem, out_feat + (size_t)b0 * out_s, out_h, out_w, nullptr);
                if (rc != 0) return rc;
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!ensure_bufs(B, H, W, M_mem)) { g_last_error = "sam23 cudaMalloc OOM"; return -1; }
        bool use_mem = (cfg.mem_layers > 0 && mem_f32 != nullptr && M_mem > 0);
        cudaMemcpyAsync(d_in, img_nhwc, (size_t)B * H * W * cfg.in_c * 4, cudaMemcpyHostToDevice, ctx.stream);
        if (use_mem) {
            cudaMemcpyAsync(d_mem_f32, mem_f32, (size_t)B * M_mem * cfg.mem_dim * 4, cudaMemcpyHostToDevice, ctx.stream);
        }

        int final_h = (H + 6 - 7) / 4 + 1;
        int final_w = (W + 6 - 7) / 4 + 1;
        for (const auto& blk : cfg.blocks) {
            if (blk.q_pool) { final_h >>= 1; final_w >>= 1; }
        }
        int final_M = B * final_h * final_w;
        int final_D = cfg.fpn_dim;
        void* d_out_buf = use_mem ? d_b : d_a;

        auto run_compute = [&]() {
            // 1. Patch stem Conv2d(in_c -> stem_dim, k=7, s=4, p=3) + 2D pos embed
            int cur_h = (H + 6 - 7) / 4 + 1;
            int cur_w = (W + 6 - 7) / 4 + 1;
            int cur_c = cfg.stem_dim;
            {
                int M = B * cur_h * cur_w, K = 49 * cfg.in_c;
                CnnIm2ColParams ip { B, H, W, cfg.in_c, cur_h, cur_w, 7, 7, 4, 4, 3, 3, 1, 1 };
                void* a1[] = { &d_in, &d_col, &ip };
                launch(fn_im2col, (uint32_t)((K + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, a1);
                gemm(d_col, wptr(stem_w), d_tmp, M, cur_c, K, true);
                const void* bp = wptr(stem_b), *z = nullptr;
                void* null16 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 0;
                void* a2[] = { &d_tmp, &bp, &z, &z, &d_a, &null16, &M, &cur_c, &cur_c, &hb, &hg, &hr, &act };
                launch(fn_bias_act_res, (uint32_t)((cur_c + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, a2);
                const void* pe = wptr(pos2d);
                int HW = cur_h * cur_w;
                void* a3[] = { &d_a, &pe, &B, &HW, &cur_c };
                launch(fn_add_pos, (uint32_t)((cur_c + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, a3);
            }

            // 2. Hiera Multi-Scale Blocks (Windowed / Global Ampere MMA FA2 + Q-Pooling!)
            for (size_t i = 0; i < cfg.blocks.size(); ++i) {
                auto& blk = cfg.blocks[i];
                int M_in = B * cur_h * cur_w;
                int Di = blk.dim_in, Do = blk.dim_out;
                uint32_t tpg_i = (Di >= 512) ? 256 : 128;
                {
                    const void* lw = wptr(blk.ln1_w), *lb = wptr(blk.ln1_b);
                    void* null32 = nullptr;
                    void* args[] = { &d_a, &lw, &lb, &null32, &d_col, &M_in, &Di, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)M_in, 1, 1, tpg_i, 1, 1, args);
                }
                void* skip_src = d_a;
                int next_h = blk.q_pool ? (cur_h >> 1) : cur_h;
                int next_w = blk.q_pool ? (cur_w >> 1) : cur_w;
                int M_out = B * next_h * next_w;
                if (blk.q_pool || Di != Do) {
                    if (Di != Do) {
                        gemm(d_col, wptr(blk.skip_w), d_tmp, M_in, Do, Di, true);
                        const void* bp = wptr(blk.skip_b), *z = nullptr;
                        void* null16 = nullptr;
                        int hb = 1, hg = 0, hr = 0, act = 0;
                        void* a[] = { &d_tmp, &bp, &z, &z, &d_b, &null16, &M_in, &Do, &Do, &hb, &hg, &hr, &act };
                        launch(fn_bias_act_res, (uint32_t)((Do + 63) / 64), (uint32_t)((M_in + 3) / 4), 1, 64, 4, 1, a);
                        if (blk.q_pool) {
                            int k2 = 2, s2 = 2, p0 = 0, pmode = 0;
                            void* pa[] = { &d_b, &d_tmp, &B, &cur_h, &cur_w, &Do, &next_h, &next_w, &k2, &k2, &s2, &s2, &p0, &p0, &pmode };
                            launch(fn_pool2d, (uint32_t)((Do + 31) / 32), (uint32_t)((M_out + 7) / 8), 1, 32, 8, 1, pa);
                            cudaMemcpyAsync(d_b, d_tmp, (size_t)M_out * Do * 4, cudaMemcpyDeviceToDevice, ctx.stream);
                        }
                    } else {
                        int k2 = 2, s2 = 2, p0 = 0, pmode = 0;
                        void* pa[] = { &d_a, &d_b, &B, &cur_h, &cur_w, &Do, &next_h, &next_w, &k2, &k2, &s2, &s2, &p0, &p0, &pmode };
                        launch(fn_pool2d, (uint32_t)((Do + 31) / 32), (uint32_t)((M_out + 7) / 8), 1, 32, 8, 1, pa);
                    }
                    skip_src = d_b;
                }

                gemm(d_col, wptr(blk.qkv_w), d_qkv, M_in, 3 * Do, Di, false);
                {
                    const void* qb = wptr(blk.qkv_b);
                    int hb = 1;
                    void* sa[] = { &d_qkv, &qb, &d_q, &d_k, &d_v, &M_in, &Do, &hb };
                    launch(fn_split_qkv, (uint32_t)((Do + 63) / 64), (uint32_t)((M_in + 3) / 4), 1, 64, 4, 1, sa);
                }
                int hd = Do / blk.heads;
                float sc = 1.0f / std::sqrt((float)hd);
                if (blk.win_size > 0 && blk.win_size < cur_h && !blk.q_pool) {
                    int ws = blk.win_size;
                    int B_win = B * (cur_h / ws) * (cur_w / ws);
                    int Sw = ws * ws;
                    void* pq[] = { &d_q, &d_q2, &B, &cur_h, &cur_w, &Do, &ws };
                    launch(fn_win_part, (uint32_t)((Do + 31) / 32), (uint32_t)((M_in + 7) / 8), 1, 32, 8, 1, pq);
                    void* pk[] = { &d_k, &d_qkv, &B, &cur_h, &cur_w, &Do, &ws };
                    launch(fn_win_part, (uint32_t)((Do + 31) / 32), (uint32_t)((M_in + 7) / 8), 1, 32, 8, 1, pk);
                    void* pv[] = { &d_v, &d_col, &B, &cur_h, &cur_w, &Do, &ws };
                    launch(fn_win_part, (uint32_t)((Do + 31) / 32), (uint32_t)((M_in + 7) / 8), 1, 32, 8, 1, pv);
                    fa2.run(ctx, d_q2, d_qkv, d_col, d_ao, B_win, Sw, Sw, blk.heads, blk.heads, hd, 0, sc);
                    void* pu[] = { &d_ao, &d_q, &B, &cur_h, &cur_w, &Do, &ws };
                    launch(fn_win_unpart, (uint32_t)((Do + 31) / 32), (uint32_t)((M_in + 7) / 8), 1, 32, 8, 1, pu);
                } else {
                    void* q_use = d_q;
                    if (blk.q_pool) {
                        void* mp[] = { &d_q, &d_q2, &B, &cur_h, &cur_w, &Do };
                        launch(fn_mp16, (uint32_t)((Do + 31) / 32), (uint32_t)((M_out + 7) / 8), 1, 32, 8, 1, mp);
                        q_use = d_q2;
                    }
                    int Sq = next_h * next_w, Sk = cur_h * cur_w;
                    fa2.run(ctx, q_use, d_k, d_v, d_q, B, Sq, Sk, blk.heads, blk.heads, hd, 0, sc);
                }
                if (skip_src == d_a) {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_out, Do, Do, CUDA_R_16F, d_q, CUDA_R_16F, wptr(blk.proj_w),
                                                     CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.proj_b), CUDA_R_32F);
                } else {
                    gemm(d_q, wptr(blk.proj_w), d_tmp, M_out, Do, Do, true);
                    const void* bp = wptr(blk.proj_b), *z = nullptr;
                    void* null16 = nullptr;
                    int hb = 1, hg = 0, hr = 1, act = 0;
                    void* pa[] = { &d_tmp, &bp, &z, &skip_src, &d_a, &null16, &M_out, &Do, &Do, &hb, &hg, &hr, &act };
                    if (fn_bias_act_res_v4 && (Do & 3) == 0) {
                        int D4 = Do >> 2;
                        launch(fn_bias_act_res_v4, (uint32_t)((D4 + 63) / 64), (uint32_t)((M_out + 3) / 4), 1, 64, 4, 1, pa);
                    } else {
                        launch(fn_bias_act_res, (uint32_t)((Do + 63) / 64), (uint32_t)((M_out + 3) / 4), 1, 64, 4, 1, pa);
                    }
                }
                cur_h = next_h; cur_w = next_w; cur_c = Do;
                uint32_t tpg_o = (Do >= 512) ? 256 : 128;
                {
                    const void* lw = wptr(blk.ln2_w), *lb = wptr(blk.ln2_b);
                    void* null32 = nullptr;
                    void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &M_out, &Do, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)M_out, 1, 1, tpg_o, 1, 1, la);
                }
                // cuBLASLt's GELU epilogue is the tanh approximation (measured), Hiera has the exact form.
                if (blk.fc1_b16) {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_out, blk.mlp_dim, Do, CUDA_R_16F, d_col, CUDA_R_16F, wptr(blk.fc1_w),
                                                     CUDA_R_16F, d_tmp, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, blk.fc1_b16, CUDA_R_16F);
                    size_t n = (size_t)M_out * blk.mlp_dim;
                    void* ge[] = { &d_tmp, &n };
                    launch(fn_gelu16, (uint32_t)std::min<size_t>((n + 2047) / 2048, 65535), 1, 1, 256, 1, 1, ge);
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_out, Do, blk.mlp_dim, CUDA_R_16F, d_tmp, CUDA_R_16F, wptr(blk.fc2_w),
                                                     CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.fc2_b), CUDA_R_32F);
                } else {
                    gemm(d_col, wptr(blk.fc1_w), d_tmp, M_out, blk.mlp_dim, Do, true);
                    const void* bp = wptr(blk.fc1_b), *z = nullptr;
                    void* null32 = nullptr;
                    int hb = 1, hg = 0, hr = 0, act = 3; // exact GELU
                    void* fa[] = { &d_tmp, &bp, &z, &z, &null32, &d_col, &M_out, &blk.mlp_dim, &blk.mlp_dim, &hb, &hg, &hr, &act };
                    if (fn_bias_act_res_v4 && (blk.mlp_dim & 3) == 0) {
                        int M4 = blk.mlp_dim >> 2;
                        launch(fn_bias_act_res_v4, (uint32_t)((M4 + 63) / 64), (uint32_t)std::min((M_out + 3) / 4, 65535), 1, 64, 4, 1, fa);
                    } else {
                        launch(fn_bias_act_res, (uint32_t)((blk.mlp_dim + 63) / 64), (uint32_t)std::min((M_out + 3) / 4, 65535), 1, 64, 4, 1, fa);
                    }
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_out, Do, blk.mlp_dim, CUDA_R_16F, d_col, CUDA_R_16F, wptr(blk.fc2_w),
                                                     CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(blk.fc2_b), CUDA_R_32F);
                }
            }

            // 3. FPN Neck 1x1 projection: cur_c -> fpn_dim
            int HW = cur_h * cur_w, M = B * HW, D = cfg.fpn_dim;
            {
                int n = M * cur_c;
                void* ca[] = { &d_a, &d_col, &n };
                launch(fn_f32_to_f16, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, ca);
                gemm(d_col, wptr(neck_w), d_tmp, M, D, cur_c, true);
                const void* bp = wptr(neck_b), *z = nullptr;
                void* null16 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 0;
                void* na[] = { &d_tmp, &bp, &z, &z, &d_a, &null16, &M, &D, &D, &hb, &hg, &hr, &act };
                launch(fn_bias_act_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, na);
            }

            // 4. Memory Attention (SAM 2.1 video memory / SAM 3 prompt bank) with 2D RoPE + Ampere MMA FA2!
            if (use_mem) {
                int n_mem = B * M_mem * cfg.mem_dim;
                {
                    void* ma[] = { &d_mem_f32, &d_mem, &n_mem };
                    launch(fn_f32_to_f16, (uint32_t)((n_mem + 255) / 256), 1, 1, 256, 1, 1, ma);
                }
                int hd = D / cfg.mem_heads;
                float sc = 1.0f / std::sqrt((float)hd);
                uint32_t tpg = (D >= 512) ? 256 : 128;
                for (int l = 0; l < cfg.mem_layers; ++l) {
                    const auto& ml = mem_layers[l];
                    {
                        const void* lw = wptr(ml.ln1_w), *lb = wptr(ml.ln1_b);
                        void* null32 = nullptr;
                        void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &M, &D, &cfg.ln_eps };
                        launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
                    }
                    gemm(d_col, wptr(ml.sa_qkv_w), d_qkv, M, 3 * D, D, false);
                    {
                        const void* qb = wptr(ml.sa_qkv_b);
                        int hb = 1;
                        void* sa[] = { &d_qkv, &qb, &d_q, &d_k, &d_v, &M, &D, &hb };
                        launch(fn_split_qkv, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, sa);
                    }
                    {
                        void* rq[] = { &d_q, &B, &cur_h, &cur_w, &cfg.mem_heads, &hd, &cfg.rope_theta };
                        launch(fn_rope2d, (uint32_t)M, (uint32_t)cfg.mem_heads, 1, 32, 1, 1, rq);
                        void* rk[] = { &d_k, &B, &cur_h, &cur_w, &cfg.mem_heads, &hd, &cfg.rope_theta };
                        launch(fn_rope2d, (uint32_t)M, (uint32_t)cfg.mem_heads, 1, 32, 1, 1, rk);
                    }
                    fa2.run(ctx, d_q, d_k, d_v, d_ao, B, HW, HW, cfg.mem_heads, cfg.mem_heads, hd, 0, sc);
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(ml.sa_o_w),
                                                     CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(ml.sa_o_b), CUDA_R_32F);
                    {
                        const void* lw = wptr(ml.ln2_w), *lb = wptr(ml.ln2_b);
                        void* null32 = nullptr;
                        void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &M, &D, &cfg.ln_eps };
                        launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
                    }
                    int BM = B * M_mem;
                    if (ml.xa_q_b16 && ml.xa_k_b16 && ml.xa_v_b16) {
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, D, CUDA_R_16F, d_col, CUDA_R_16F, wptr(ml.xa_q_w),
                                                         CUDA_R_16F, d_q, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, ml.xa_q_b16, CUDA_R_16F);
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, BM, D, cfg.mem_dim, CUDA_R_16F, d_mem, CUDA_R_16F, wptr(ml.xa_k_w),
                                                         CUDA_R_16F, d_k, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, ml.xa_k_b16, CUDA_R_16F);
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, BM, D, cfg.mem_dim, CUDA_R_16F, d_mem, CUDA_R_16F, wptr(ml.xa_v_w),
                                                         CUDA_R_16F, d_v, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, ml.xa_v_b16, CUDA_R_16F);
                    } else {
                        gemm(d_col, wptr(ml.xa_q_w), d_q, M, D, D, false);
                        gemm(d_mem, wptr(ml.xa_k_w), d_k, BM, D, cfg.mem_dim, false);
                        gemm(d_mem, wptr(ml.xa_v_w), d_v, BM, D, cfg.mem_dim, false);
                        auto addb = [&](void* buf, uint64_t bo, int rows) {
                            const void* bp = wptr(bo);
                            void* a[] = { &buf, &bp, &rows, &D };
                            launch(fn_add_b16, (uint32_t)((D + 63) / 64), (uint32_t)((rows + 3) / 4), 1, 64, 4, 1, a);
                        };
                        addb(d_q, ml.xa_q_b, M); addb(d_k, ml.xa_k_b, BM); addb(d_v, ml.xa_v_b, BM);
                    }
                    {
                        void* rq[] = { &d_q, &B, &cur_h, &cur_w, &cfg.mem_heads, &hd, &cfg.rope_theta };
                        launch(fn_rope2d, (uint32_t)M, (uint32_t)cfg.mem_heads, 1, 32, 1, 1, rq);
                    }
                    fa2.run(ctx, d_q, d_k, d_v, d_ao, B, HW, M_mem, cfg.mem_heads, cfg.mem_heads, hd, 0, sc);
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(ml.xa_o_w),
                                                     CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(ml.xa_o_b), CUDA_R_32F);
                    {
                        const void* lw = wptr(ml.ln3_w), *lb = wptr(ml.ln3_b);
                        void* null32 = nullptr;
                        void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &M, &D, &cfg.ln_eps };
                        launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
                    }
                    if (ml.fc1_b16 && tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, cfg.mem_mlp_dim, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_RELU_BIAS)) {
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, cfg.mem_mlp_dim, D, CUDA_R_16F, d_col, CUDA_R_16F, wptr(ml.fc1_w),
                                                         CUDA_R_16F, d_tmp, 1.0f, 0.0f, CUBLASLT_EPILOGUE_RELU_BIAS, ml.fc1_b16, CUDA_R_16F);
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, cfg.mem_mlp_dim, CUDA_R_16F, d_tmp, CUDA_R_16F, wptr(ml.fc2_w),
                                                         CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(ml.fc2_b), CUDA_R_32F);
                    } else {
                        gemm(d_col, wptr(ml.fc1_w), d_tmp, M, cfg.mem_mlp_dim, D, true);
                        const void* bp = wptr(ml.fc1_b), *z = nullptr;
                        void* null32 = nullptr;
                        int hb = 1, hg = 0, hr = 0, act = 1; // ReLU
                        void* fa[] = { &d_tmp, &bp, &z, &z, &null32, &d_col, &M, &cfg.mem_mlp_dim, &cfg.mem_mlp_dim, &hb, &hg, &hr, &act };
                        launch(fn_bias_act_res, (uint32_t)((cfg.mem_mlp_dim + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, fa);
                        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, cfg.mem_mlp_dim, CUDA_R_16F, d_col, CUDA_R_16F, wptr(ml.fc2_w),
                                                         CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(ml.fc2_b), CUDA_R_32F);
                    }
                }
                {
                    const void* lw = wptr(mem_fin_ln_w), *lb = wptr(mem_fin_ln_b);
                    void* null16 = nullptr;
                    void* la[] = { &d_a, &lw, &lb, &d_b, &null16, &M, &D, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
                }
            }
        };

        uint64_t gkey = ((uint64_t)B << 45) ^ ((uint64_t)H << 30) ^ ((uint64_t)W << 15) ^ ((uint64_t)M_mem << 1) ^ (uint64_t)use_mem;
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

        cudaMemcpyAsync(out_feat, d_out_buf, (size_t)final_M * final_D * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "sam23 forward failed"; return -1;
        }
        if (out_h) *out_h = final_h;
        if (out_w) *out_w = final_w;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~Sam23CudaEngine() {
        for (auto& b : cfg.blocks) free_dev(b.fc1_b16);
        for (auto& ml : mem_layers) {
            free_dev(ml.xa_q_b16); free_dev(ml.xa_k_b16); free_dev(ml.xa_v_b16); free_dev(ml.fc1_b16);
        }
        free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_col); free_dev(d_tmp);
        free_dev(d_qkv); free_dev(d_q); free_dev(d_k); free_dev(d_v); free_dev(d_q2); free_dev(d_ao);
        free_dev(d_mem_f32); free_dev(d_mem);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_sam23_last_error() { return g_last_error.c_str(); }
void tf_sam23_destroy(void* h) { if (h) delete static_cast<Sam23CudaEngine*>(h); }

void* tf_sam23_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_sam23_cuda.cuh", "sam23");
    if (resolved.empty()) { g_last_error = "Cannot find tf_sam23_cuda.cuh"; return nullptr; }
    auto* eng = new Sam23CudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string tfw_s(tfw_path);
    if (!parse_sam23_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_sam23_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_im2col          = gf("cnn_im2col_f32_to_f16");
    eng->fn_bias_act_res    = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4 = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_f32_to_f16      = gf("cnn_f32_to_f16");
    eng->fn_ln           = gf("cnn_layernorm_f32");
    eng->fn_pool2d       = gf("cnn_pool2d_f32");
    eng->fn_add_pos      = gf("sam23_add_pos2d_f32");
    eng->fn_win_part     = gf("sam23_win_part_f16");
    eng->fn_win_unpart   = gf("sam23_win_unpart_f16");
    eng->fn_split_qkv    = gf("sam23_split_qkv_f16");
    eng->fn_mp16         = gf("sam23_maxpool2x2_f16");
    eng->fn_rope2d       = gf("sam23_rope2d_f16");
    eng->fn_add_b16      = gf("sam23_add_bias_f16");
    eng->fn_gelu16       = gf("sam23_gelu_f16");
    eng->fa2.load(eng->mod);

    eng->stem_w = eng->off("stem.w"); eng->stem_b = eng->off("stem.b");
    eng->pos2d  = eng->off("pos2d");
    {
        // The manifest gives offsets only: the table ends where the next tensor starts, padded to 256 bytes.
        uint64_t end = eng->weights.size_bytes;
        for (const auto& kv : eng->offsets) if (kv.second > eng->pos2d) end = std::min(end, kv.second);
        eng->pos_bytes = (size_t)(end - eng->pos2d);
    }
    // The attention kernel for wide heads has room for 512 channels per head.
    bool heads_ok = eng->cfg.mem_layers <= 0 || (eng->cfg.mem_heads > 0 && eng->cfg.fpn_dim / eng->cfg.mem_heads <= 512);
    for (const auto& b : eng->cfg.blocks) heads_ok = heads_ok && b.heads > 0 && b.dim_out / b.heads <= 512;
    if (!heads_ok) {
        g_last_error = "sam23: attention heads wider than 512 channels are not supported";
        tf_sam23_destroy(eng);
        return nullptr;
    }
    eng->neck_w = eng->off("neck.w"); eng->neck_b = eng->off("neck.b");
    for (size_t i = 0; i < eng->cfg.blocks.size(); ++i) {
        auto& b = eng->cfg.blocks[i];
        std::string p = "B" + std::to_string(i) + ".";
        b.ln1_w = eng->off(p + "ln1.w"); b.ln1_b = eng->off(p + "ln1.b");
        b.qkv_w = eng->off(p + "qkv.w"); b.qkv_b = eng->off(p + "qkv.b");
        b.proj_w = eng->off(p + "proj.w"); b.proj_b = eng->off(p + "proj.b");
        if (b.dim_in != b.dim_out) { b.skip_w = eng->off(p + "skip.w"); b.skip_b = eng->off(p + "skip.b"); }
        b.ln2_w = eng->off(p + "ln2.w"); b.ln2_b = eng->off(p + "ln2.b");
        b.fc1_w = eng->off(p + "fc1.w"); b.fc1_b = eng->off(p + "fc1.b");
        b.fc2_w = eng->off(p + "fc2.w"); b.fc2_b = eng->off(p + "fc2.b");
        if (eng->missing_key.empty()) b.fc1_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(b.fc1_b), (size_t)b.mlp_dim);
    }
    eng->mem_layers.resize((size_t)eng->cfg.mem_layers);
    for (int l = 0; l < eng->cfg.mem_layers; ++l) {
        std::string p = "M" + std::to_string(l) + ".";
        auto& ml = eng->mem_layers[l];
        ml.ln1_w = eng->off(p + "ln1.w"); ml.ln1_b = eng->off(p + "ln1.b");
        ml.sa_qkv_w = eng->off(p + "sa.qkv.w"); ml.sa_qkv_b = eng->off(p + "sa.qkv.b");
        ml.sa_o_w = eng->off(p + "sa.o.w"); ml.sa_o_b = eng->off(p + "sa.o.b");
        ml.ln2_w = eng->off(p + "ln2.w"); ml.ln2_b = eng->off(p + "ln2.b");
        ml.xa_q_w = eng->off(p + "xa.q.w"); ml.xa_q_b = eng->off(p + "xa.q.b");
        ml.xa_k_w = eng->off(p + "xa.k.w"); ml.xa_k_b = eng->off(p + "xa.k.b");
        ml.xa_v_w = eng->off(p + "xa.v.w"); ml.xa_v_b = eng->off(p + "xa.v.b");
        ml.xa_o_w = eng->off(p + "xa.o.w"); ml.xa_o_b = eng->off(p + "xa.o.b");
        ml.ln3_w = eng->off(p + "ln3.w"); ml.ln3_b = eng->off(p + "ln3.b");
        ml.fc1_w = eng->off(p + "fc1.w"); ml.fc1_b = eng->off(p + "fc1.b");
        ml.fc2_w = eng->off(p + "fc2.w"); ml.fc2_b = eng->off(p + "fc2.b");
        if (eng->missing_key.empty()) {
            ml.xa_q_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(ml.xa_q_b), (size_t)eng->cfg.fpn_dim);
            ml.xa_k_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(ml.xa_k_b), (size_t)eng->cfg.fpn_dim);
            ml.xa_v_b16 = tfcuda::half_copy(eng->ctx, eng->wptr(ml.xa_v_b), (size_t)eng->cfg.fpn_dim);
            ml.fc1_b16  = tfcuda::half_copy(eng->ctx, eng->wptr(ml.fc1_b), (size_t)eng->cfg.mem_mlp_dim);
        }
    }
    if (eng->cfg.mem_layers > 0) {
        eng->mem_fin_ln_w = eng->off("mem.ln.w"); eng->mem_fin_ln_b = eng->off("mem.ln.b");
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_sam23_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_sam23_forward_f32(void* h, const float* img, const float* mem, int B, int H, int W, int M_mem,
                         float* out, int* oh, int* ow, double* ms) {
    if (!h || !img || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<Sam23CudaEngine*>(h), g_last_error, -1)
    return static_cast<Sam23CudaEngine*>(h)->forward(img, mem, B, H, W, M_mem, out, oh, ow, ms);
}

} // extern "C"