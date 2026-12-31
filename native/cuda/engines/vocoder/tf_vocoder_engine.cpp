// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Vocoder Engine (tf_vocoder_engine.cpp)
// Covers Package 10:
//   - mode 0 (VOCOS):   Conv1d stem + ConvNeXt-1D Tensor-Core backbone + Fused GPU ISTFT
//   - mode 1 (BIGVGAN): ConvTranspose1d upsampling + SnakeBeta MRF ResBlocks + tanh

#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct VocConv1dParams {
    int B, T_in, T_out, C_in, C_out, K, stride, pad, dil, groups, has_bias;
};

constexpr int MODE_VOCOS   = 0;
constexpr int MODE_BIGVGAN = 1;

struct VocosLayerOffs {
    uint64_t dw_w = 0, dw_b = 0, ln_w = 0, ln_b = 0;
    uint64_t pw1_w = 0, pw1_b = 0, pw2_w = 0, pw2_b = 0, gamma = 0;
    uint64_t pw1_w32 = 0, pw2_w32 = 0;
};

// Weights of the path that keeps every value as two FP16 halves, derived from the FP32 ones.
struct VocosSplitLayer {
    void *up = nullptr, *down = nullptr, *taps = nullptr;
};

struct BgvResBlockOffs {
    int k = 3;
    std::vector<int> dils;
    std::vector<uint64_t> a1, b1, c1_w, c1_b, a2, b2, c2_w, c2_b;
    std::vector<void*> c1_w16, c2_w16;
};

struct BgvUpStageOffs {
    int c_in = 0, c_out = 0, k = 8, stride = 4;
    uint64_t a = 0, b = 0, up_w = 0, up_b = 0;
    std::vector<BgvResBlockOffs> resblocks;
};

struct VocoderConfig {
    int mode = MODE_VOCOS;
    int in_c = 100;
    // Vocos
    int dim = 512;
    int mid_dim = 1536;
    int num_layers = 8;
    int dw_kernel = 7;
    int n_fft = 1024;
    int hop = 256;
    int pad_mode = 0; // 0 = center, 1 = same
    int has_f32_w = 0;
    int head_out = 1026;
    int head_out_pad = 1032;
    float ln_eps = 1e-6f;
    // BigVGAN
    int up_init_c = 512;
    int log_scale = 1;
    int has_beta = 1;
    std::vector<int> up_rates;
    std::vector<int> up_kernels;
    std::vector<int> res_kernels;
    std::vector<int> res_dils;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_voc_json(
    const std::string& path, VocoderConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);

    c.mode         = cfg->get_int("mode", 0);
    c.in_c         = cfg->get_int("in_c", 100);
    c.dim          = cfg->get_int("dim", 512);
    c.mid_dim      = cfg->get_int("mid_dim", 1536);
    c.num_layers   = cfg->get_int("num_layers", 8);
    c.dw_kernel    = cfg->get_int("dw_kernel", 7);
    c.n_fft        = cfg->get_int("n_fft", 1024);
    c.hop          = cfg->get_int("hop", 256);
    c.pad_mode     = cfg->get_int("pad_mode", 0);
    c.has_f32_w    = cfg->get_int("has_f32_w", 0);
    c.head_out     = cfg->get_int("head_out", c.n_fft + 2);
    c.head_out_pad = cfg->get_int("head_out_pad", ((c.head_out + 7) / 8) * 8);
    c.ln_eps       = cfg->get_float("ln_eps", 1e-6f);
    c.up_init_c    = cfg->get_int("up_init_c", 512);
    c.log_scale    = cfg->get_int("log_scale", 1);
    c.has_beta     = cfg->get_int("has_beta", 1);

    auto read_arr = [&](const char* k, std::vector<int>& dst) {
        if (const auto* a = cfg->get(k); a && a->type == tfcuda::JsonVal::J_ARR) {
            for (const auto& v : a->aval) dst.push_back((int)v.as_u64(0));
        }
    };
    read_arr("up_rates", c.up_rates);
    read_arr("up_kernels", c.up_kernels);
    read_arr("res_kernels", c.res_kernels);
    read_arr("res_dils", c.res_dils);
    return true;
}

struct VocoderCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    VocoderConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    // Vocos weights
    uint64_t emb_w = 0, emb_b = 0, emb_ln_w = 0, emb_ln_b = 0;
    uint64_t fin_ln_w = 0, fin_ln_b = 0, head_w = 0, head_w32 = 0, head_b = 0, win_off = 0;
    std::vector<VocosLayerOffs> v_layers;

    // BigVGAN weights
    uint64_t pre_w = 0, pre_b = 0, post_a = 0, post_b = 0, post_w = 0, post_b_conv = 0;
    std::vector<BgvUpStageOffs> bgv_stages;

    // Kernels
    CUfunction fn_conv1d = nullptr, fn_dwconv1d_v4 = nullptr, fn_conv_t1d = nullptr, fn_snake = nullptr;
    CUfunction fn_ncl_to_nlc = nullptr, fn_f16_to_f32 = nullptr, fn_voc_f32_to_f16 = nullptr;
    CUfunction fn_ln = nullptr, fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_pack_c1d = nullptr, fn_im2col1d_v4 = nullptr;
    CUfunction fn_pack_c1d_f32 = nullptr, fn_im2col1d_v4_f32 = nullptr;
    CUfunction fn_bias_gelu = nullptr, fn_layer_scale = nullptr;
    CUfunction fn_bias_gelu_f32 = nullptr, fn_layer_scale_f32 = nullptr;
    CUfunction fn_axpby = nullptr, fn_tanh = nullptr, fn_istft = nullptr, fn_istft_fft = nullptr, fn_istft_ola = nullptr;
    std::unordered_set<uint64_t> warmed_graphs;
    cudaStream_t last_exec_stream = nullptr;
    cudaEvent_t ev_in = nullptr, ev_out = nullptr;
    void* d_emb_w16 = nullptr;
    void* d_emb_w32 = nullptr;

    // Vocos on Tensor Cores with the accuracy of FP32
    CUfunction fn_stem_rows = nullptr, fn_block_r4 = nullptr, fn_block_r8 = nullptr, fn_frames = nullptr;
    static constexpr int SIZES = 8;
    struct ProductTile { int rows, cols, threads; };
    static constexpr ProductTile split_tiles[SIZES] = {{32, 32, 128}, {96, 32, 128}, {32, 64, 128}, {64, 64, 128},
                                                        {96, 64, 128}, {96, 96, 192}, {96, 128, 256}, {128, 128, 256}};
    CUfunction fn_up[SIZES] = {}, fn_down[SIZES] = {};  // products with and without GELU, by size of the block
    std::vector<VocosSplitLayer> split_layers;
    void *d_head_split = nullptr, *d_head_bias = nullptr, *d_turns = nullptr;
    int head_rows = 0;  // rows of the head's weights with zero rows behind them, a multiple of 64
    bool split_ready = false;

    void *d_in = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_d = nullptr;
    void *d_mrf = nullptr, *d_f16 = nullptr, *d_tmp = nullptr, *d_wav = nullptr;
    size_t cap_in = 0, cap_act = 0, cap_tmp = 0, cap_wav = 0;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void gemm_f32(const void* A, const void* B, void* C, int M, int N, int K) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_32F, A, CUDA_R_32F, B, CUDA_R_32F, C, 1.0f, 0.0f);
    }

    // CUDA allows at most 65,535 blocks along y. Every kernel here that uses y steps over the whole
    // grid (`+= gridDim.y * blockDim.y`), so longer audio takes more steps in the same blocks.
    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        gy = std::min(gy, 65535u);
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    bool ensure_bufs(int B, int T_in, int T_wav) {
        size_t need_in = (size_t)B * T_in * cfg.in_c * 4;
        size_t max_t = T_in;
        int max_c = std::max(cfg.dim, cfg.head_out_pad);
        int max_k = 7;
        if (cfg.mode == MODE_BIGVGAN) {
            max_c = std::max(cfg.up_init_c, cfg.dim);
            size_t t = T_in;
            for (size_t i = 0; i < cfg.up_rates.size(); ++i) t *= (size_t)cfg.up_rates[i];
            max_t = t;
            for (int k : cfg.res_kernels) max_k = std::max(max_k, k);
        }
        size_t rows = (size_t)B * max_t + 7; // matrix products take a multiple of 8 rows
        size_t need_act = rows * max_c * 4;
        size_t need_tmp = std::max({
            ((size_t)B * T_in + 7) * std::max({cfg.mid_dim, cfg.head_out_pad, cfg.n_fft, cfg.in_c * 7}) * 4,
            rows * (size_t)max_c * (size_t)max_k * 2,
            rows * (size_t)max_c * 4
        });
        size_t need_wav = (size_t)B * std::max(T_wav, 1) * 4;
        bool grew = false;
        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        if (cap_in < need_in) { free_dev(d_in); cap_in = 0; cm(&d_in, need_in); if (ok) cap_in = need_in; grew = true; }
        if (ok && cap_act < need_act) {
            free_dev(d_a); free_dev(d_b); free_dev(d_c); free_dev(d_d); free_dev(d_mrf); cap_act = 0;
            cm(&d_a, need_act); cm(&d_b, need_act); cm(&d_c, need_act); cm(&d_d, need_act); cm(&d_mrf, need_act);
            if (ok) cap_act = need_act;
            grew = true;
        }
        if (ok && cap_tmp < need_tmp) {
            free_dev(d_tmp); free_dev(d_f16); cap_tmp = 0;
            cm(&d_tmp, need_tmp); cm(&d_f16, need_tmp);
            if (ok) cap_tmp = need_tmp;
            grew = true;
        }
        if (ok && cap_wav < need_wav) { free_dev(d_wav); cap_wav = 0; cm(&d_wav, need_wav); if (ok) cap_wav = need_wav; grew = true; }
        if (grew) { tfcuda::graph_clear(ctx); warmed_graphs.clear(); }
        return ok;
    }

    void run_vocos_body(int B, int T, int L_out, int trim_pad, bool use_f32 = false) {
        int M = B * T, D = cfg.dim;
        int M_pad = ((M + 7) / 8) * 8; // cuBLASLt has no fast kernel for other row counts
        uint32_t tpg = (D >= 512) ? 256 : 128;
        bool exact_f32 = use_f32 && cfg.has_f32_w && head_w32;
        // 1. Stem Conv1d(in_c -> D, k=7, pad=3) -> LayerNorm
        if (exact_f32 && d_emb_w32 && fn_im2col1d_v4_f32 && (cfg.in_c & 3) == 0) {
            int k7 = 7, p3 = 3, d1 = 1;
            int K4 = 7 * (cfg.in_c >> 2);
            void* a1[] = { &d_in, &d_tmp, &B, &T, &cfg.in_c, &k7, &p3, &d1 };
            launch(fn_im2col1d_v4_f32, (uint32_t)((K4 + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, a1);
            gemm_f32(d_tmp, d_emb_w32, d_c, M, D, 7 * cfg.in_c);
            const void* bp = wptr(emb_b), *z = nullptr;
            void* null16 = nullptr;
            int hb = 1, hg = 0, hr = 0, act = 0;
            void* ba[] = { &d_c, &bp, &z, &z, &d_b, &null16, &M, &D, &D, &hb, &hg, &hr, &act };
            if (fn_bias_act_res_v4 && (D & 3) == 0) {
                launch(fn_bias_act_res_v4, (uint32_t)(((D >> 2) + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ba);
            } else {
                launch(fn_bias_act_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ba);
            }
        } else if (!exact_f32 && d_emb_w16 && fn_im2col1d_v4 && (cfg.in_c & 3) == 0) {
            int k7 = 7, p3 = 3, d1 = 1;
            int K4 = 7 * (cfg.in_c >> 2);
            void* a1[] = { &d_in, &d_f16, &B, &T, &cfg.in_c, &k7, &p3, &d1 };
            launch(fn_im2col1d_v4, (uint32_t)((K4 + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, a1);
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, 7 * cfg.in_c, CUDA_R_16F, d_f16, CUDA_R_16F, d_emb_w16,
                                             CUDA_R_32F, d_b, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(emb_b), CUDA_R_32F);
        } else {
            const void* ew = wptr(emb_w), *eb = wptr(emb_b);
            VocConv1dParams cp { B, T, T, cfg.in_c, D, 7, 1, 3, 1, 1, 1 };
            void* args[] = { &d_in, &ew, &eb, &d_b, &cp };
            launch(fn_conv1d, (uint32_t)((D + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, args);
        }
        {
            const void* lw = wptr(emb_ln_w), *lb = wptr(emb_ln_b);
            void* null16 = nullptr;
            void* args[] = { &d_b, &lw, &lb, &d_a, &null16, &M, &D, &cfg.ln_eps };
            launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
        }

        // 2. ConvNeXt-1D blocks
        for (int i = 0; i < cfg.num_layers; ++i) {
            const auto& lo = v_layers[i];
            if (fn_dwconv1d_v4 && (D & 3) == 0) {
                const void* dw = wptr(lo.dw_w), *db = wptr(lo.dw_b);
                int pad = cfg.dw_kernel / 2, hb = 1;
                int D4 = D >> 2;
                void* args[] = { &d_a, &dw, &db, &d_b, &B, &T, &D, &cfg.dw_kernel, &pad, &hb };
                launch(fn_dwconv1d_v4, (uint32_t)((D4 + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, args);
            } else {
                const void* dw = wptr(lo.dw_w), *db = wptr(lo.dw_b);
                VocConv1dParams cp { B, T, T, D, D, cfg.dw_kernel, 1, cfg.dw_kernel / 2, 1, D, 1 };
                void* args[] = { &d_a, &dw, &db, &d_b, &cp };
                launch(fn_conv1d, (uint32_t)((D + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, args);
            }
            if (exact_f32 && (cfg.mid_dim & 3) == 0 && (D & 3) == 0) {
                const void* lw = wptr(lo.ln_w), *lb = wptr(lo.ln_b);
                void* null16 = nullptr;
                void* args[] = { &d_b, &lw, &lb, &d_c, &null16, &M, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
                const void *b1 = wptr(lo.pw1_b), *b2 = wptr(lo.pw2_b), *gp = wptr(lo.gamma);
                auto blocks = [](uint64_t n) { return (uint32_t)std::min<uint64_t>((n + 255) / 256, 65535ULL); };
                gemm_f32(d_c, wptr(lo.pw1_w32), d_tmp, M, cfg.mid_dim, D);
                void* ga[] = { &d_tmp, &b1, &M, &cfg.mid_dim };
                launch(fn_bias_gelu_f32, blocks((uint64_t)M * (cfg.mid_dim >> 2)), 1, 1, 256, 1, 1, ga);
                gemm_f32(d_tmp, wptr(lo.pw2_w32), d_c, M, D, cfg.mid_dim);
                void* sa[] = { &d_c, &b2, &gp, &d_a, &M, &D };
                launch(fn_layer_scale_f32, blocks((uint64_t)M * (D >> 2)), 1, 1, 256, 1, 1, sa);
                continue;
            }
            {
                const void* lw = wptr(lo.ln_w), *lb = wptr(lo.ln_b);
                void* null32 = nullptr;
                void* args[] = { &d_b, &lw, &lb, &null32, &d_f16, &M, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            if ((cfg.mid_dim & 7) == 0 && (D & 3) == 0) {
                const void *b1 = wptr(lo.pw1_b), *b2 = wptr(lo.pw2_b), *gp = wptr(lo.gamma);
                auto blocks = [](uint64_t n) { return (uint32_t)std::min<uint64_t>((n + 255) / 256, 65535ULL); };
                gemm(d_f16, wptr(lo.pw1_w), d_tmp, M_pad, cfg.mid_dim, D, false);
                void* ga[] = { &d_tmp, &b1, &M, &cfg.mid_dim };
                launch(fn_bias_gelu, blocks((uint64_t)M * (cfg.mid_dim >> 3)), 1, 1, 256, 1, 1, ga);
                gemm(d_tmp, wptr(lo.pw2_w), d_f16, M_pad, D, cfg.mid_dim, false);
                void* sa[] = { &d_f16, &b2, &gp, &d_a, &M, &D };
                launch(fn_layer_scale, blocks((uint64_t)M * (D >> 2)), 1, 1, 256, 1, 1, sa);
                continue;
            }
            gemm(d_f16, wptr(lo.pw1_w), d_tmp, M_pad, cfg.mid_dim, D, true);
            {
                const void* bp = wptr(lo.pw1_b), *z = nullptr;
                void* null32 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 3; // GELU
                void* args[] = { &d_tmp, &bp, &z, &z, &null32, &d_f16, &M, &cfg.mid_dim, &cfg.mid_dim, &hb, &hg, &hr, &act };
                if (fn_bias_act_res_v4 && (cfg.mid_dim & 3) == 0) {
                    launch(fn_bias_act_res_v4, (uint32_t)(((cfg.mid_dim >> 2) + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
                } else {
                    launch(fn_bias_act_res, (uint32_t)((cfg.mid_dim + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
                }
            }
            gemm(d_f16, wptr(lo.pw2_w), d_tmp, M_pad, D, cfg.mid_dim, true);
            {
                const void* bp = wptr(lo.pw2_b), *gp = wptr(lo.gamma);
                void* null16 = nullptr;
                int hb = 1, hg = 1, hr = 1, act = 0;
                void* args[] = { &d_tmp, &bp, &gp, &d_a, &d_a, &null16, &M, &D, &D, &hb, &hg, &hr, &act };
                if (fn_bias_act_res_v4 && (D & 3) == 0) {
                    launch(fn_bias_act_res_v4, (uint32_t)(((D >> 2) + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
                } else {
                    launch(fn_bias_act_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
                }
            }
        }

        // 3. Final LN -> Linear head -> Fused GPU ISTFT!
        if (exact_f32) {
            const void* lw = wptr(fin_ln_w), *lb = wptr(fin_ln_b);
            void* null16 = nullptr;
            void* args[] = { &d_a, &lw, &lb, &d_c, &null16, &M, &D, &cfg.ln_eps };
            launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            gemm_f32(d_c, wptr(head_w32), d_tmp, M, cfg.head_out, D);
            const void* bp = wptr(head_b), *z = nullptr;
            int hb = 1, hg = 0, hr = 0, act = 0;
            void* ha[] = { &d_tmp, &bp, &z, &z, &d_b, &null16, &M, &cfg.head_out, &cfg.head_out, &hb, &hg, &hr, &act };
            launch(fn_bias_act_res, (uint32_t)((cfg.head_out + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ha);
        } else {
            {
                const void* lw = wptr(fin_ln_w), *lb = wptr(fin_ln_b);
                void* null32 = nullptr;
                void* args[] = { &d_a, &lw, &lb, &null32, &d_f16, &M, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, args);
            }
            gemm(d_f16, wptr(head_w), d_tmp, M_pad, cfg.head_out_pad, D, true);
            {
                const void* bp = wptr(head_b), *z = nullptr;
                void* null16 = nullptr;
                int hb = 1, hg = 0, hr = 0, act = 0;
                void* args[] = { &d_tmp, &bp, &z, &z, &d_b, &null16, &M, &cfg.head_out, &cfg.head_out_pad, &hb, &hg, &hr, &act };
                launch(fn_bias_act_res, (uint32_t)((cfg.head_out + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
        }
        {
            const void* wp = wptr(win_off);
            int is_pow2 = (cfg.n_fft > 0 && (cfg.n_fft & (cfg.n_fft - 1)) == 0 && cfg.n_fft <= 2048);
            if (is_pow2 && fn_istft_fft && fn_istft_ola) {
                int log2n = 0;
                for (int v = cfg.n_fft; v > 1; v >>= 1) ++log2n;
                void* fa[] = { &d_b, &wp, &d_tmp, &B, &T, &cfg.n_fft, &log2n };
                launch(fn_istft_fft, (uint32_t)(B * T), 1, 1, 256, 1, 1, fa);
                void* oa[] = { &d_tmp, &wp, &d_wav, &B, &T, &cfg.n_fft, &cfg.hop, &L_out, &trim_pad };
                launch(fn_istft_ola, (uint32_t)((L_out + 127) / 128), (uint32_t)B, 1, 128, 1, 1, oa);
            } else {
                void* args[] = { &d_b, &wp, &d_wav, &B, &T, &cfg.n_fft, &cfg.hop, &L_out, &trim_pad };
                launch(fn_istft, (uint32_t)((L_out + 127) / 128), (uint32_t)B, 1, 128, 1, 1, args);
            }
        }
    }

    // One FP32 weight matrix [rows, cols] as split pairs. Its columns get zeros up to a multiple of 32, its rows up to rows_to.
    bool split_weights(CUfunction fn, const void* src, int rows, int cols, int rows_to, void** dst) {
        int pairs = (cols + 31) / 32 * 16;
        const size_t bytes = (size_t)rows_to * pairs * 8;
        if (cudaMalloc(dst, bytes) != cudaSuccess) { *dst = nullptr; return false; }
        if (cudaMemsetAsync(*dst, 0, bytes, ctx.stream) != cudaSuccess) return false;
        void* args[] = { &src, dst, &rows, &cols, &pairs };
        launch(fn, (uint32_t)(((size_t)rows * pairs + 255) / 256), 1, 1, 256, 1, 1, args);
        return true;
    }

    // FP16 halves hold a value up to 65504 and lose digits below 6e-5. The norm bounds the first product's input, and the rows of the
    // weights bound the second one's. A checkpoint beyond that, or with only tiny weights in a product, stays with FP32 products.
    bool split_fits() {
        const int D = cfg.dim, N = cfg.mid_dim;
        auto host = [&](uint64_t offset, size_t n) {
            std::vector<float> v(n);
            if (cudaMemcpy(v.data(), wptr(offset), n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) v.assign(n, INFINITY);
            return v;
        };
        auto usable = [](const std::vector<float>& v) {
            double most = 0;
            for (float x : v) most = std::max(most, std::fabs((double)x));
            return most > 0.004 && most < 63000.0;
        };
        auto length = [](const float* v, int n) { double sum = 0; for (int i = 0; i < n; ++i) sum += (double)v[i] * v[i]; return std::sqrt(sum); };
        auto after_norm = [&](uint64_t w, uint64_t b) {
            const auto scale = host(w, D), shift = host(b, D);
            double most = 0;
            for (float v : scale) most = std::max(most, std::fabs((double)v));
            return std::sqrt((double)D) * most + length(shift.data(), D);
        };
        if (!(after_norm(fin_ln_w, fin_ln_b) < 65504.0) || !usable(host(head_w32, (size_t)cfg.head_out * D))) return false;
        for (const auto& lo : v_layers) {
            const double in = after_norm(lo.ln_w, lo.ln_b);
            const auto w = host(lo.pw1_w32, (size_t)N * D), b = host(lo.pw1_b, N);
            if (!(in < 65504.0) || !usable(w) || !usable(host(lo.pw2_w32, (size_t)N * D))) return false;
            for (int n = 0; n < N; ++n)
                if (!(length(w.data() + (size_t)n * D, D) * in + std::fabs((double)b[n]) < 65504.0)) return false;
        }
        return true;
    }

    void prepare_split() {
        const auto& c = cfg;
        if (ctx.sm_arch < 75 || c.dim != 512 || c.mid_dim % 64 || c.dw_kernel != 7 || (c.in_c & 3) || c.in_c > 128 ||
            c.n_fft != 1024 || c.head_out != 1026 || !c.has_f32_w || !d_emb_w32) return;
        auto gf = [&](const char* n) { return tfcuda::get_kernel(ctx, mod, n); };
        fn_stem_rows = gf("voc_stem_rows_f32");
        fn_block_r4 = gf("voc_block_split_r4");
        fn_block_r8 = gf("voc_block_split_r8");
        fn_frames = gf("voc_istft_frames_1024_f32");
        bool found = true;
        for (int i = 0; i < SIZES; ++i) {
            const auto& t = split_tiles[i];
            const std::string size = std::to_string(t.rows) + "x" + std::to_string(t.cols);
            // Blocks of 32 columns are too small for the 1536 behind GELU, and 96 do not divide the 512 of the others.
            const bool up = t.cols > 32, down = t.cols != 96;
            if (up) fn_up[i] = gf(("voc_product_gelu_" + size).c_str());
            if (down) fn_down[i] = gf(("voc_product_" + size).c_str());
            found = found && (!up || fn_up[i]) && (!down || fn_down[i]);
        }
        CUfunction pack = gf("voc_split_weights"), turn = gf("voc_transpose_f32");
        if (!found || !fn_stem_rows || !fn_block_r4 || !fn_block_r8 || !fn_frames || !pack || !turn || !split_fits()) return;
        bool ok = true;
        split_layers.resize(v_layers.size());
        for (size_t i = 0; ok && i < v_layers.size(); ++i) {
            const auto& lo = v_layers[i];
            auto& at = split_layers[i];
            ok = split_weights(pack, wptr(lo.pw1_w32), c.mid_dim, c.dim, c.mid_dim, &at.up) &&
                 split_weights(pack, wptr(lo.pw2_w32), c.dim, c.mid_dim, c.dim, &at.down) &&
                 cudaMalloc(&at.taps, (size_t)c.dim * 7 * 4) == cudaSuccess;
            if (!ok) break;
            const void* taps = wptr(lo.dw_w);
            int rows = c.dim, cols = 7;
            void* args[] = { &taps, &at.taps, &rows, &cols };
            launch(turn, (uint32_t)((rows * cols + 255) / 256), 1, 1, 256, 1, 1, args);
        }
        head_rows = (c.head_out + 63) / 64 * 64;
        std::vector<float> turns(2 * 1024);
        for (int k = 0; k < 1024; ++k) {
            const double angle = 2.0 * 3.14159265358979323846 * k / 1024.0;
            turns[2 * k] = (float)std::cos(angle);
            turns[2 * k + 1] = (float)std::sin(angle);
        }
        ok = ok && split_weights(pack, wptr(head_w32), c.head_out, c.dim, head_rows, &d_head_split) &&
             cudaMalloc(&d_head_bias, (size_t)head_rows * 4) == cudaSuccess &&
             cudaMemsetAsync(d_head_bias, 0, (size_t)head_rows * 4, ctx.stream) == cudaSuccess &&
             cudaMemcpyAsync(d_head_bias, wptr(head_b), (size_t)c.head_out * 4, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess &&
             cudaMalloc(&d_turns, turns.size() * 4) == cudaSuccess &&
             tfcuda::upload(ctx, d_turns, turns.data(), turns.size() * 4) == cudaSuccess;
        split_ready = tfcuda::synchronize(ctx) == cudaSuccess && ok;
    }

    // A product is done when the core with the most blocks is. A block computes rows * cols values and reads rows + cols rows of its
    // factors; one row takes the time of about 32 values, measured on cards at their power limit. So many rows want large blocks,
    // and few rows a size whose number of blocks fits the number of cores.
    int product_tile(const CUfunction* fn, int rows, int cols) const {
        int best = 0;
        uint64_t least = 0;
        for (int i = 0; i < SIZES; ++i) {
            const auto& t = split_tiles[i];
            if (!fn[i] || cols % t.cols) continue;
            const uint64_t blocks = (uint64_t)((rows + t.rows - 1) / t.rows) * (cols / t.cols);
            const uint64_t time = (blocks + ctx.sm_count - 1) / ctx.sm_count * (t.rows * t.cols + 32 * (t.rows + t.cols));
            if (!least || time <= least) best = i, least = time;
        }
        return best;
    }

    // out = x @ w^T + b on split halves, with GELU in split halves again, with gamma added to out.
    void product_split(const CUfunction* fn, const void* x, const void* w, const void* b, const void* gamma, void* out, int M, int N, int K) {
        const int i = product_tile(fn, M, N);
        const auto& t = split_tiles[i];
        void* args[] = { &x, &w, &b, &gamma, &out, &M, &N, &K };
        launch(fn[i], (uint32_t)(N / t.cols), (uint32_t)((M + t.rows - 1) / t.rows), 1, t.threads, 1, 1, args);
    }

    // Everything between the stem's input rows in d_tmp and the windowed frames in d_f16.
    void run_vocos_split(int B, int T) {
        const int M = B * T, D = cfg.dim, N = cfg.mid_dim;
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, D, 7 * cfg.in_c, CUDA_R_32F, d_tmp, CUDA_R_32F, d_emb_w32, CUDA_R_32F, d_b, 1.0f, 0.0f,
                                         CUBLASLT_EPILOGUE_BIAS, wptr(emb_b), CUDA_R_32F);
        {
            const void *lw = wptr(emb_ln_w), *lb = wptr(emb_ln_b);
            void* null16 = nullptr;
            int rows = M, cols = D;
            void* args[] = { &d_b, &lw, &lb, &d_a, &null16, &rows, &cols, &cfg.ln_eps };
            launch(fn_ln, (uint32_t)M, 1, 1, 256, 1, 1, args);
        }
        const int R = (M + 7) / 8 >= 2 * ctx.sm_count ? 8 : 4;
        for (int i = 0; i <= cfg.num_layers; ++i) {
            const bool last = i == cfg.num_layers;
            const void* taps = last ? nullptr : split_layers[i].taps;
            const void* bias = last ? nullptr : wptr(v_layers[i].dw_b);
            const void* lw = wptr(last ? fin_ln_w : v_layers[i].ln_w);
            const void* lb = wptr(last ? fin_ln_b : v_layers[i].ln_b);
            void* args[] = { &d_a, &taps, &bias, &lw, &lb, &d_d, &B, &T, &cfg.ln_eps };
            launch(R == 8 ? fn_block_r8 : fn_block_r4, (uint32_t)((M + R - 1) / R), 1, 1, 256, 1, 1, args);
            if (last) break;
            product_split(fn_up, d_d, split_layers[i].up, wptr(v_layers[i].pw1_b), nullptr, d_f16, M, N, D);
            product_split(fn_down, d_f16, split_layers[i].down, wptr(v_layers[i].pw2_b), wptr(v_layers[i].gamma), d_a, M, D, N);
        }
        product_split(fn_down, d_d, d_head_split, d_head_bias, nullptr, d_tmp, M, head_rows, D);
        const void* window = wptr(win_off);
        void* args[] = { &d_tmp, &window, &d_turns, &d_f16, (void*)&M, &head_rows };
        launch(fn_frames, (uint32_t)((M + 1) / 2), 1, 1, 128, 1, 1, args);
    }

    int vocos_out_len(int T) const {
        return (cfg.pad_mode == 1) ? (T * cfg.hop) : ((T - 1) * cfg.hop);
    }
    int vocos_trim_pad() const {
        return (cfg.pad_mode == 1) ? ((cfg.n_fft - cfg.hop) / 2) : (cfg.n_fft / 2);
    }

    int forward_vocos(const float* mel_ntc, int B, int T, float* wav_out, int* out_len, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        int L_out = vocos_out_len(T);
        int trim_pad = vocos_trim_pad();
        if (L_out <= 0) { g_last_error = "vocos invalid T"; return -1; }
        if (!ensure_bufs(B, T, L_out)) { g_last_error = "vocos cudaMalloc OOM"; return -1; }
        if (last_exec_stream && last_exec_stream != ctx.stream) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
        }
        last_exec_stream = ctx.stream;
        int M = B * T;
        cudaMemcpyAsync(d_in, mel_ntc, (size_t)M * cfg.in_c * 4, cudaMemcpyHostToDevice, ctx.stream);

        uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)T;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_vocos_body(B, T, L_out, trim_pad);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_vocos_body(B, T, L_out, trim_pad);
            } else {
                run_vocos_body(B, T, L_out, trim_pad);
            }
        } else {
            run_vocos_body(B, T, L_out, trim_pad);
            warmed_graphs.insert(gkey);
        }

        cudaMemcpyAsync(wav_out, d_wav, (size_t)B * L_out * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "vocos forward failed"; return -1;
        }
        if (out_len) *out_len = L_out;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_vocos_device(
        const void* d_mel_in, int B, int T, int in_is_ncl, int in_is_f16,
        void* d_wav_out, int out_is_f16, int* out_len, void* stream_ptr, double* out_ms)
    {
        if (cfg.mode != MODE_VOCOS) { g_last_error = "device forward only supports Vocos"; return -1; }
        int L_out = vocos_out_len(T);
        int trim_pad = vocos_trim_pad();
        if (B <= 0 || T <= 0 || L_out <= 0) { g_last_error = "vocos invalid B/T"; return -1; }
        if (!ensure_bufs(B, T, L_out)) { g_last_error = "vocos cudaMalloc OOM"; return -1; }

        cudaStream_t saved_stream = ctx.stream;
        cudaStream_t caller_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
        bool bridge_default = (caller_stream == nullptr);
        cudaStream_t exec_stream = bridge_default ? ctx.stream : caller_stream;
        if (last_exec_stream && last_exec_stream != exec_stream) {
            cudaStreamSynchronize(last_exec_stream);
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
        }
        last_exec_stream = exec_stream;
        ctx.stream = exec_stream;
        if (bridge_default) {
            cudaEventRecord(ev_in, (cudaStream_t)0);
            cudaStreamWaitEvent(exec_stream, ev_in, 0);
        }

        auto t0 = out_ms ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // The first and the last kernel use the caller's memory, so they stay outside the graph.
        const bool split = split_ready && in_is_ncl && !in_is_f16 && !out_is_f16;
        if (split) {
            void* ca[] = { &d_mel_in, &d_tmp, &B, &T, &cfg.in_c };
            launch(fn_stem_rows, (uint32_t)((B * T + 7) / 8), 1, 1, 256, 1, 1, ca);
        } else if (in_is_ncl) {
            int f16 = in_is_f16 ? 1 : 0;
            void* ca[] = { &d_mel_in, &d_in, &B, &cfg.in_c, &T, &f16 };
            launch(fn_ncl_to_nlc, (uint32_t)((T + 31) / 32), (uint32_t)((cfg.in_c + 7) / 8), (uint32_t)B, 32, 8, 1, ca);
        } else if (in_is_f16) {
            int n = B * T * cfg.in_c;
            void* ca[] = { &d_mel_in, &d_in, &n };
            launch(fn_f16_to_f32, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, ca);
        } else {
            cudaMemcpyAsync(d_in, d_mel_in, (size_t)B * T * cfg.in_c * 4, cudaMemcpyDeviceToDevice, exec_stream);
        }

        bool use_f32 = (!in_is_f16) && cfg.has_f32_w && head_w32;
        uint64_t gkey = ((uint64_t)(split ? 5 : use_f32 ? 4 : 3) << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)T;
        auto body = [&] {
            if (split) run_vocos_split(B, T);
            else run_vocos_body(B, T, L_out, trim_pad, use_f32);
        };
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                body();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else body();
            } else {
                body();
            }
        } else {
            body();
            warmed_graphs.insert(gkey);
        }

        int n_wav = B * L_out;
        if (split) {
            const void* wp = wptr(win_off);
            void* oa[] = { &d_f16, &wp, &d_wav_out, &B, &T, &cfg.n_fft, &cfg.hop, &L_out, &trim_pad };
            launch(fn_istft_ola, (uint32_t)((L_out + 127) / 128), (uint32_t)B, 1, 128, 1, 1, oa);
        } else if (out_is_f16) {
            void* oa[] = { &d_wav, &d_wav_out, &n_wav };
            launch(fn_voc_f32_to_f16, (uint32_t)((n_wav + 255) / 256), 1, 1, 256, 1, 1, oa);
        } else {
            cudaMemcpyAsync(d_wav_out, d_wav, (size_t)n_wav * 4, cudaMemcpyDeviceToDevice, exec_stream);
        }

        if (bridge_default) {
            cudaEventRecord(ev_out, exec_stream);
            cudaStreamWaitEvent((cudaStream_t)0, ev_out, 0);
        }
        ctx.stream = saved_stream;
        if (lt_failed) { lt_failed = false; g_last_error = "vocos device forward failed"; return -1; }
        if (out_len) *out_len = L_out;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    void run_bgv_conv1d_tc(void* src_f32, void* w16, uint64_t w32_off, uint64_t b_off, void* dst_f32,
                           int B, int T, int C, int K, int pad, int dil)
    {
        int M = B * T;
        if (w16 && fn_im2col1d_v4 && (C & 3) == 0 && C >= 32) {
            int K4 = K * (C >> 2);
            void* ia[] = { &src_f32, &d_f16, &B, &T, &C, &K, &pad, &dil };
            launch(fn_im2col1d_v4, (uint32_t)((K4 + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, ia);
            gemm(d_f16, w16, d_tmp, M, C, K * C, true);
            const void* bp = wptr(b_off), *z = nullptr;
            void* null16 = nullptr;
            int hb = 1, hg = 0, hr = 0, act = 0;
            void* ba[] = { &d_tmp, &bp, &z, &z, &dst_f32, &null16, &M, &C, &C, &hb, &hg, &hr, &act };
            if (fn_bias_act_res_v4) {
                launch(fn_bias_act_res_v4, (uint32_t)(((C >> 2) + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ba);
            } else {
                launch(fn_bias_act_res, (uint32_t)((C + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, ba);
            }
        } else {
            const void* cw = wptr(w32_off), *cb = wptr(b_off);
            VocConv1dParams cp { B, T, T, C, C, K, 1, pad, dil, 1, 1 };
            void* ca[] = { &src_f32, &cw, &cb, &dst_f32, &cp };
            launch(fn_conv1d, (uint32_t)((C + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, ca);
        }
    }

    int run_bigvgan_body(int B, int T_in) {
        int cur_T = T_in, cur_C = cfg.up_init_c;
        void* cur_a = d_a;
        void* cur_mrf = d_mrf;
        {
            const void* pw = wptr(pre_w), *pb = wptr(pre_b);
            VocConv1dParams cp { B, T_in, T_in, cfg.in_c, cur_C, 7, 1, 3, 1, 1, 1 };
            void* args[] = { &d_in, &pw, &pb, &cur_a, &cp };
            launch(fn_conv1d, (uint32_t)((cur_C + 31) / 32), (uint32_t)((B * cur_T + 7) / 8), 1, 32, 8, 1, args);
        }

        for (size_t s = 0; s < bgv_stages.size(); ++s) {
            auto& st = bgv_stages[s];
            int M = B * cur_T;
            {
                const void* ap = wptr(st.a), *bp = wptr(st.b);
                void* args[] = { &cur_a, &ap, &bp, &d_b, &M, &cur_C, &cfg.log_scale, &cfg.has_beta };
                launch(fn_snake, (uint32_t)((cur_C + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, args);
            }
            int next_T = cur_T * st.stride;
            int next_C = st.c_out;
            int pad = (st.k - st.stride) / 2;
            {
                const void* uw = wptr(st.up_w), *ub = wptr(st.up_b);
                int M2 = B * next_T;
                void* args[] = { &d_b, &uw, &ub, &cur_a, &B, &cur_T, &next_T, &cur_C, &next_C, &st.k, &st.stride, &pad };
                launch(fn_conv_t1d, (uint32_t)((next_C + 31) / 32), (uint32_t)((M2 + 7) / 8), 1, 32, 8, 1, args);
            }
            cur_T = next_T; cur_C = next_C;
            int M_cur = B * cur_T, n_el = M_cur * cur_C;
            int n_rb = (int)st.resblocks.size();
            float inv_rb = 1.0f / (float)n_rb;
            for (int r = 0; r < n_rb; ++r) {
                const auto& rb = st.resblocks[r];
                cudaMemcpyAsync(d_c, cur_a, (size_t)n_el * 4, cudaMemcpyDeviceToDevice, ctx.stream);
                for (size_t di = 0; di < rb.dils.size(); ++di) {
                    int dil = rb.dils[di];
                    int rpad1 = (rb.k * dil - dil) / 2;
                    int rpad2 = (rb.k - 1) / 2;
                    const void* a1 = wptr(rb.a1[di]), *b1 = wptr(rb.b1[di]);
                    void* sa1[] = { &d_c, &a1, &b1, &d_b, &M_cur, &cur_C, &cfg.log_scale, &cfg.has_beta };
                    launch(fn_snake, (uint32_t)((cur_C + 31) / 32), (uint32_t)((M_cur + 7) / 8), 1, 32, 8, 1, sa1);
                    run_bgv_conv1d_tc(d_b, rb.c1_w16[di], rb.c1_w[di], rb.c1_b[di], d_d, B, cur_T, cur_C, rb.k, rpad1, dil);
                    const void* a2 = wptr(rb.a2[di]), *b2 = wptr(rb.b2[di]);
                    void* sa2[] = { &d_d, &a2, &b2, &d_b, &M_cur, &cur_C, &cfg.log_scale, &cfg.has_beta };
                    launch(fn_snake, (uint32_t)((cur_C + 31) / 32), (uint32_t)((M_cur + 7) / 8), 1, 32, 8, 1, sa2);
                    run_bgv_conv1d_tc(d_b, rb.c2_w16[di], rb.c2_w[di], rb.c2_b[di], d_d, B, cur_T, cur_C, rb.k, rpad2, 1);
                    float wd = 1.0f, ws = 1.0f;
                    void* aa[] = { &d_c, &d_d, &wd, &ws, &n_el };
                    launch(fn_axpby, (uint32_t)((n_el + 255) / 256), 1, 1, 256, 1, 1, aa);
                }
                float wd = (r == 0) ? 0.0f : 1.0f;
                void* ma[] = { &cur_mrf, &d_c, &wd, &inv_rb, &n_el };
                launch(fn_axpby, (uint32_t)((n_el + 255) / 256), 1, 1, 256, 1, 1, ma);
            }
            std::swap(cur_a, cur_mrf);
        }

        int M_fin = B * cur_T;
        {
            const void* ap = wptr(post_a), *bp = wptr(post_b);
            void* args[] = { &cur_a, &ap, &bp, &d_b, &M_fin, &cur_C, &cfg.log_scale, &cfg.has_beta };
            launch(fn_snake, (uint32_t)((cur_C + 31) / 32), (uint32_t)((M_fin + 7) / 8), 1, 32, 8, 1, args);
        }
        {
            const void* pw = wptr(post_w), *pb = wptr(post_b_conv);
            VocConv1dParams cp { B, cur_T, cur_T, cur_C, 1, 7, 1, 3, 1, 1, 1 };
            void* args[] = { &d_b, &pw, &pb, &d_wav, &cp };
            launch(fn_conv1d, 1, (uint32_t)((M_fin + 7) / 8), 1, 32, 8, 1, args);
        }
        {
            void* args[] = { &d_wav, &M_fin };
            launch(fn_tanh, (uint32_t)((M_fin + 255) / 256), 1, 1, 256, 1, 1, args);
        }
        return cur_T;
    }

    int forward_bigvgan(const float* mel_ntc, int B, int T_in, float* wav_out, int* out_len, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        int T_wav = T_in;
        for (int u : cfg.up_rates) T_wav *= u;
        if (!ensure_bufs(B, T_in, T_wav)) { g_last_error = "bigvgan cudaMalloc OOM"; return -1; }

        cudaMemcpyAsync(d_in, mel_ntc, (size_t)B * T_in * cfg.in_c * 4, cudaMemcpyHostToDevice, ctx.stream);

        uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)T_in;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_bigvgan_body(B, T_in);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_bigvgan_body(B, T_in);
            } else {
                run_bigvgan_body(B, T_in);
            }
        } else {
            run_bigvgan_body(B, T_in);
            warmed_graphs.insert(gkey);
        }

        int M_fin = B * T_wav;
        cudaMemcpyAsync(wav_out, d_wav, (size_t)M_fin * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "bigvgan forward failed"; return -1;
        }
        if (out_len) *out_len = T_wav;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~VocoderCudaEngine() {
        if (ev_in) cudaEventDestroy(ev_in);
        if (ev_out) cudaEventDestroy(ev_out);
        free_dev(d_emb_w16);
        free_dev(d_emb_w32);
        for (auto& at : split_layers) { free_dev(at.up); free_dev(at.down); free_dev(at.taps); }
        free_dev(d_head_split); free_dev(d_head_bias); free_dev(d_turns);
        for (auto& st : bgv_stages) {
            for (auto& rb : st.resblocks) {
                for (void*& p : rb.c1_w16) free_dev(p);
                for (void*& p : rb.c2_w16) free_dev(p);
            }
        }
        free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c); free_dev(d_d);
        free_dev(d_mrf); free_dev(d_f16); free_dev(d_tmp); free_dev(d_wav);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_vocoder_last_error() { return g_last_error.c_str(); }
void tf_vocoder_destroy(void* h) { if (h) delete static_cast<VocoderCudaEngine*>(h); }

void* tf_vocoder_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_vocoder_cuda.cuh", "vocoder");
    if (resolved.empty()) { g_last_error = "Cannot find tf_vocoder_cuda.cuh"; return nullptr; }
    auto* eng = new VocoderCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    cudaEventCreateWithFlags(&eng->ev_in, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&eng->ev_out, cudaEventDisableTiming);
    std::string tfw_s(tfw_path);
    if (!parse_voc_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_vocoder_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_conv1d          = gf("voc_conv1d_f32");
    eng->fn_ncl_to_nlc      = gf("voc_ncl_to_nlc_f32");
    eng->fn_f16_to_f32      = gf("voc_f16_to_f32");
    eng->fn_voc_f32_to_f16  = gf("voc_f32_to_f16");
    eng->fn_dwconv1d_v4     = gf("voc_dwconv1d_vec4_f32");
    eng->fn_conv_t1d        = gf("voc_conv_transpose1d_f32");
    eng->fn_snake           = gf("voc_snake_f32");
    eng->fn_ln              = gf("cnn_layernorm_f32");
    eng->fn_bias_act_res    = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4 = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_f32_to_f16      = gf("cnn_f32_to_f16");
    eng->fn_pack_c1d        = gf("voc_pack_conv1d_w_f32_to_f16");
    eng->fn_im2col1d_v4     = gf("voc_im2col1d_vec4_f32_to_f16");
    eng->fn_pack_c1d_f32    = gf("voc_pack_conv1d_w_f32");
    eng->fn_im2col1d_v4_f32 = gf("voc_im2col1d_vec4_f32");
    eng->fn_axpby           = gf("voc_axpby_f32");
    eng->fn_bias_gelu       = gf("voc_bias_gelu_f16");
    eng->fn_layer_scale     = gf("voc_layer_scale_add_f32");
    eng->fn_bias_gelu_f32   = gf("voc_bias_gelu_f32");
    eng->fn_layer_scale_f32 = gf("voc_layer_scale_add_f32_in");
    eng->fn_tanh            = gf("voc_tanh_f32");
    eng->fn_istft           = gf("voc_istft_f32");
    eng->fn_istft_fft       = gf("voc_istft_frames_fft_f32");
    eng->fn_istft_ola       = gf("voc_istft_ola_f32");

    const auto& c = eng->cfg;
    if (c.mode == MODE_VOCOS) {
        eng->emb_w = eng->off("emb.w"); eng->emb_b = eng->off("emb.b");
        if ((c.in_c & 3) == 0 && eng->fn_pack_c1d && eng->missing_key.empty()) {
            size_t n = (size_t)c.dim * c.in_c * 7;
            const void* src_w = eng->wptr(eng->emb_w);
            int k7 = 7;
            if (cudaMalloc(&eng->d_emb_w16, n * 2) == cudaSuccess) {
                void* pa[] = { &src_w, &eng->d_emb_w16, &eng->cfg.dim, &eng->cfg.in_c, &k7 };
                eng->launch(eng->fn_pack_c1d, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, pa);
            }
            if (eng->fn_pack_c1d_f32 && cudaMalloc(&eng->d_emb_w32, n * 4) == cudaSuccess) {
                void* pa32[] = { &src_w, &eng->d_emb_w32, &eng->cfg.dim, &eng->cfg.in_c, &k7 };
                eng->launch(eng->fn_pack_c1d_f32, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, pa32);
            }
            if (tfcuda::synchronize(eng->ctx) != cudaSuccess) {
                g_last_error = "Failed to pre-pack Vocos Conv1d weights";
                tf_vocoder_destroy(eng);
                return nullptr;
            }
        }
        eng->emb_ln_w = eng->off("emb_ln.w"); eng->emb_ln_b = eng->off("emb_ln.b");
        eng->fin_ln_w = eng->off("fin_ln.w"); eng->fin_ln_b = eng->off("fin_ln.b");
        eng->head_w = eng->off("head.w"); eng->head_b = eng->off("head.b");
        eng->head_w32 = c.has_f32_w ? eng->off("head.w32") : eng->off_opt("head.w32");
        eng->win_off = eng->off("istft_window");
        eng->v_layers.resize((size_t)c.num_layers);
        for (int i = 0; i < c.num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& lo = eng->v_layers[i];
            lo.dw_w = eng->off(p + "dw.w"); lo.dw_b = eng->off(p + "dw.b");
            lo.ln_w = eng->off(p + "ln.w"); lo.ln_b = eng->off(p + "ln.b");
            lo.pw1_w = eng->off(p + "pw1.w"); lo.pw1_b = eng->off(p + "pw1.b");
            lo.pw2_w = eng->off(p + "pw2.w"); lo.pw2_b = eng->off(p + "pw2.b");
            lo.gamma = eng->off(p + "gamma");
            if (c.has_f32_w) {
                lo.pw1_w32 = eng->off(p + "pw1.w32");
                lo.pw2_w32 = eng->off(p + "pw2.w32");
            }
        }
    } else {
        eng->pre_w = eng->off("pre.w"); eng->pre_b = eng->off("pre.b");
        eng->post_a = eng->off("post.a"); eng->post_b = c.has_beta ? eng->off("post.b") : eng->off_opt("post.b");
        eng->post_w = eng->off("post.w"); eng->post_b_conv = eng->off("post.bc");
        int ch = c.up_init_c;
        eng->bgv_stages.resize(c.up_rates.size());
        for (size_t s = 0; s < c.up_rates.size(); ++s) {
            auto& st = eng->bgv_stages[s];
            st.c_in = ch; st.c_out = ch / 2; st.stride = c.up_rates[s]; st.k = c.up_kernels[s];
            std::string sp = "U" + std::to_string(s) + ".";
            st.a = eng->off(sp + "a"); st.b = c.has_beta ? eng->off(sp + "b") : eng->off_opt(sp + "b");
            st.up_w = eng->off(sp + "w"); st.up_b = eng->off(sp + "bc");
            st.resblocks.resize(c.res_kernels.size());
            for (size_t r = 0; r < c.res_kernels.size(); ++r) {
                auto& rb = st.resblocks[r];
                rb.k = c.res_kernels[r];
                rb.dils = c.res_dils;
                std::string rp = sp + "R" + std::to_string(r) + ".";
                for (size_t d = 0; d < rb.dils.size(); ++d) {
                    std::string dp = rp + "D" + std::to_string(d) + ".";
                    rb.a1.push_back(eng->off(dp + "a1"));
                    rb.b1.push_back(c.has_beta ? eng->off(dp + "b1") : eng->off_opt(dp + "b1"));
                    rb.c1_w.push_back(eng->off(dp + "c1.w")); rb.c1_b.push_back(eng->off(dp + "c1.b"));
                    rb.a2.push_back(eng->off(dp + "a2"));
                    rb.b2.push_back(c.has_beta ? eng->off(dp + "b2") : eng->off_opt(dp + "b2"));
                    rb.c2_w.push_back(eng->off(dp + "c2.w")); rb.c2_b.push_back(eng->off(dp + "c2.b"));
                    // Pre-pack Conv1d weights to FP16 [C_out, K * C_in] on GPU for Tensor Core GEMM!
                    auto pack_w16 = [&](uint64_t w_off) -> void* {
                        if ((st.c_out & 3) != 0 || st.c_out < 32 || !eng->fn_pack_c1d) return nullptr;
                        size_t n = (size_t)st.c_out * st.c_out * rb.k;
                        void* dst = nullptr;
                        if (cudaMalloc(&dst, n * 2) != cudaSuccess) return nullptr;
                        const void* src = eng->wptr(w_off);
                        void* args[] = { &src, &dst, &st.c_out, &st.c_out, &rb.k };
                        eng->launch(eng->fn_pack_c1d, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, args);
                        return dst;
                    };
                    rb.c1_w16.push_back(pack_w16(rb.c1_w.back()));
                    rb.c2_w16.push_back(pack_w16(rb.c2_w.back()));
                }
            }
            ch = st.c_out;
        }
        if (tfcuda::synchronize(eng->ctx) != cudaSuccess) {
            g_last_error = "Failed to pre-pack BigVGAN Conv1d weights";
            tf_vocoder_destroy(eng);
            return nullptr;
        }
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_vocoder_destroy(eng);
        return nullptr;
    }
    if (c.mode == MODE_VOCOS) eng->prepare_split();
    return (void*)eng;
}

int tf_vocoder_forward_f32(void* h, const float* mel, int B, int T, float* wav, int* out_len, double* ms) {
    if (!h || !mel || !wav) return -1;
    auto* eng = static_cast<VocoderCudaEngine*>(h);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    if (eng->cfg.mode == MODE_VOCOS) return eng->forward_vocos(mel, B, T, wav, out_len, ms);
    return eng->forward_bigvgan(mel, B, T, wav, out_len, ms);
}

int tf_vocoder_forward_device(
    void* h, const void* d_mel_in, int B, int T, int in_is_ncl, int in_is_f16,
    void* d_wav_out, int out_is_f16, int* out_len, void* stream_ptr, double* ms)
{
    if (!h || !d_mel_in || !d_wav_out) return -1;
    auto* eng = static_cast<VocoderCudaEngine*>(h);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->forward_vocos_device(d_mel_in, B, T, in_is_ncl, in_is_f16, d_wav_out, out_is_f16, out_len, stream_ptr, ms);
}

} // extern "C"