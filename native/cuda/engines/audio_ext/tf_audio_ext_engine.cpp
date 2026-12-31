// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Extended Audio Engine (tf_audio_ext_engine.cpp)
// Covers Package 13:
//   - mode 0 (ECAPA_TDNN): TDNN + SE-Res2Blocks + MFA + Attentive Statistics Pooling (ASP) -> Speaker Embedding
//   - mode 1 (AST):        Audio Spectrogram Transformer (2D patch + CLS/DIST + ViT + AudioSet classifier)
//   - mode 2 (MUSICGEN):   4-Codebook Causal Transformer + Text Cross-Attention + Zero-Sync GPU Decode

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

struct CnnIm2ColParams {
    int B, H_in, W_in, C_in, H_out, W_out, Kh, Kw, sh, sw, ph, pw, dh, dw;
};

constexpr int MODE_ECAPA    = 0;
constexpr int MODE_AST      = 1;
constexpr int MODE_MUSICGEN = 2;

struct AudBankParams { int pitch, bands, frames, width; float mean, divisor; };

struct EcapaBlockOffs {
    int dil = 2;
    uint64_t t1_w = 0, t1_b = 0;
    std::vector<uint64_t> r2_w, r2_b;
    uint64_t t2_w = 0, t2_b = 0;
    uint64_t se1_w = 0, se1_b = 0, se2_w = 0, se2_b = 0;
};

struct AudTfLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0, qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
    uint64_t ln_xa_w = 0, ln_xa_b = 0, xa_q = 0, xa_k = 0, xa_v = 0, xa_o = 0;
    uint64_t ln2_w = 0, ln2_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

struct AudioExtConfig {
    int mode = MODE_ECAPA;
    // ECAPA-TDNN
    int n_mels = 80;
    int channels = 512;
    int scale = 8;
    int se_channels = 128;
    int mfa_channels = 1536;
    int asp_channels = 128;
    int emb_dim = 192;
    int emb_dim_pad = 192;
    std::vector<int> block_dils;
    // AST & MusicGen
    int d_model = 768;
    int num_layers = 12;
    int num_heads = 12;
    int mlp_dim = 3072;
    float ln_eps = 1e-6f;
    int max_pos = 0;
    // AST specific
    int patch_h = 16, patch_w = 16, stride_h = 10, stride_w = 10;
    int num_classes = 527, num_classes_pad = 528;
    // MusicGen specific
    int num_codebooks = 4;
    int codec_vocab = 2048, codec_vocab_pad = 2048;
    int ctx_dim = 768;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static bool parse_aud_json(
    const std::string& path, AudioExtConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    c.mode            = cfg->get_int("mode", 0);
    c.n_mels          = cfg->get_int("n_mels", 80);
    c.channels        = cfg->get_int("channels", 512);
    c.scale           = cfg->get_int("scale", 8);
    c.se_channels     = cfg->get_int("se_channels", 128);
    c.mfa_channels    = cfg->get_int("mfa_channels", 1536);
    c.asp_channels    = cfg->get_int("asp_channels", 128);
    c.emb_dim         = cfg->get_int("emb_dim", 192);
    c.emb_dim_pad     = cfg->get_int("emb_dim_pad", ((c.emb_dim + 7) / 8) * 8);
    c.d_model         = cfg->get_int("d_model", 768);
    c.num_layers      = cfg->get_int("num_layers", 12);
    c.num_heads       = cfg->get_int("num_heads", 12);
    c.mlp_dim         = cfg->get_int("mlp_dim", c.d_model * 4);
    c.ln_eps          = cfg->get_float("ln_eps", 1e-6f);
    c.max_pos         = cfg->get_int("max_pos", 0);
    c.patch_h         = cfg->get_int("patch_h", 16);
    c.patch_w         = cfg->get_int("patch_w", 16);
    c.stride_h        = cfg->get_int("stride_h", 10);
    c.stride_w        = cfg->get_int("stride_w", 10);
    c.num_classes     = cfg->get_int("num_classes", 527);
    c.num_classes_pad = cfg->get_int("num_classes_pad", ((c.num_classes + 7) / 8) * 8);
    c.num_codebooks   = cfg->get_int("num_codebooks", 4);
    c.codec_vocab     = cfg->get_int("codec_vocab", 2048);
    c.codec_vocab_pad = cfg->get_int("codec_vocab_pad", ((c.codec_vocab + 7) / 8) * 8);
    c.ctx_dim         = cfg->get_int("ctx_dim", c.d_model);
    if (const auto* dils = cfg->get("block_dils"); dils && dils->type == tfcuda::JsonVal::J_ARR) {
        for (const auto& v : dils->aval) c.block_dils.push_back((int)v.as_u64(2));
    }
    return true;
}

struct AudioExtCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    AudioExtConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    // ECAPA weights
    uint64_t stem_w = 0, stem_b = 0;
    std::vector<EcapaBlockOffs> ecapa_blocks;
    uint64_t mfa_w = 0, mfa_b = 0;
    uint64_t asp1_w = 0, asp1_b = 0, asp2_w = 0, asp2_b = 0, fc_w = 0, fc_b = 0;

    // AST / MusicGen weights
    uint64_t patch_w = 0, patch_b = 0, cls_tok = 0, dist_tok = 0, pos_emb = 0;
    uint64_t mg_emb = 0, mg_pos = 0, mg_heads = 0;
    uint64_t fin_ln_w = 0, fin_ln_b = 0, head_ln_w = 0, head_ln_b = 0, head_w = 0, head_b = 0;
    std::vector<AudTfLayerOffs> tf_layers;

    // Kernels
    CUfunction fn_im2col = nullptr, fn_im2col_v4 = nullptr;
    CUfunction fn_bias_act_res = nullptr, fn_bias_act_res_v4 = nullptr, fn_bias_act_res_flat4 = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_gemv_f16 = nullptr, fn_gemv_f32 = nullptr;
    CUfunction fn_ln = nullptr, fn_gap = nullptr, fn_se_scale = nullptr;
    CUfunction fn_conv1d = nullptr, fn_pack_c1d = nullptr, fn_im2col1d_v4 = nullptr;
    CUfunction fn_asp = nullptr, fn_slice = nullptr;
    CUfunction fn_ast_im2col = nullptr, fn_ast_im2col_16 = nullptr, fn_ast_prep = nullptr, fn_ast_prep_ln_w1_768 = nullptr;
    CUfunction fn_ast_gather_cls2 = nullptr, fn_qkv_attn_cls2 = nullptr, fn_qkv_attn_cls2_wide = nullptr;
    CUfunction fn_ast_pool = nullptr, fn_ast_pool_out = nullptr, fn_ast_pool_ln = nullptr;
    CUfunction fn_qkv_attn = nullptr, fn_bias_gelu = nullptr, fn_gelu_inplace = nullptr, fn_shifted_norm = nullptr;
    CUfunction fn_res_delta_ln = nullptr, fn_res_delta_ln_w1_768 = nullptr;
    CUfunction fn_mg_emb = nullptr, fn_mg_emb_step = nullptr;
    CUfunction fn_split_qkv = nullptr, fn_split_qkv_step = nullptr;
    CUfunction fn_mha = nullptr, fn_mha_decode = nullptr;
    CUfunction fn_mg_argmax = nullptr, fn_mg_argmax_step = nullptr;
    CUfunction fn_set_step = nullptr, fn_inc_step = nullptr;
    tfcuda::CnnFa2 fa2;
    cudaEvent_t ev_caller = nullptr, ev_done = nullptr;
    cudaStream_t last_ast_stream = nullptr;  // of the last pass, if there was one: 0 is the default stream, which PyTorch uses
    bool has_last_pass = false;
    std::unordered_set<uint64_t> warmed_graphs;
    std::unordered_map<uint64_t, void*> conv1d_w16;
    size_t cap_hist = 0;

    // The filter bank of the feature extractor, and the values of its last call for the model call that follows.
    static constexpr int kBankClips = 64, kStartMisses = 2;
    static constexpr int kFrameSize = 400, kFrameHop = 160, kBins = 257;
    CUfunction fn_bank = nullptr, fn_input_compare = nullptr, fn_input_widen = nullptr;
    AudBankParams bank{};
    void *d_window = nullptr, *d_first = nullptr, *d_weights = nullptr;
    void *d_waves = nullptr, *d_counts = nullptr, *d_bank = nullptr, *d_other = nullptr;
    void *h_waves = nullptr, *h_bank = nullptr;
    int* h_flags = nullptr;                // [kBankClips] numbers of checks, then one flag of the filter bank
    size_t cap_waves = 0, cap_bank = 0;
    cudaStream_t side_stream = nullptr;    // of high priority: copies and checks beside a pass
    cudaEvent_t ev_sent = nullptr, ev_bank = nullptr, ev_side = nullptr, ev_pass = nullptr;
    int bank_B = 0;                        // clips in d_bank, 0: none
    int checks = 0;
    // A pass may start while the extractor still works, see start_pass.
    struct PassKind { int B, out_mode, out_is_f16; cudaStream_t caller; } hot{};
    bool may_start = false, started = false;
    int start_misses = 0;

    void *d_in = nullptr, *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_mfa = nullptr;
    void *d_r2_in = nullptr, *d_r2_out = nullptr, *d_col = nullptr, *d_tmp = nullptr;
    void *d_se_a = nullptr, *d_se_b = nullptr;
    void *d_qkv = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_ao = nullptr;
    void *d_ast_shift = nullptr;
    std::vector<void*> d_ast_fc1_b16;
    bool ast_fast_ready = false;
    bool ast_fc1_bias_ok = false;
    int ast_fc1_bias_m = -1;
    void *d_ctx = nullptr, *d_xk = nullptr, *d_xv = nullptr;
    void *d_codes = nullptr, *d_hist = nullptr, *d_out = nullptr, *d_step = nullptr;
    size_t cap_act = 0, cap_kv = 0;
    size_t cap_ast_in = 0, cap_ast_rows = 0, cap_ast_batch = 0;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        if (M <= 4 && ((out_f32 && fn_gemv_f32) || (!out_f32 && fn_gemv_f16)) && (beta == 0.0f || beta == 1.0f)) {
            const void* bias = nullptr;
            int has_beta = (beta == 1.0f) ? 1 : 0;
            int act = 0;
            void* args[] = { &A, &B, &bias, &C, &M, &N, &K, &has_beta, &act };
            launch(out_f32 ? fn_gemv_f32 : fn_gemv_f16, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, args);
            return;
        }
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void gemv_fused(const void* A, const void* B, const void* bias, void* C,
                    int M, int N, int K, bool out_f32, int has_beta, int act) {
        void* args[] = { &A, &B, &bias, &C, &M, &N, &K, &has_beta, &act };
        launch(out_f32 ? fn_gemv_f32 : fn_gemv_f16, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, args);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    void launch_bias_act_res(
        const void* in_f32, const void* bias, const void* gamma, const void* res_f32,
        void* out_f32, void* out_f16, int M, int C, int C_pad,
        int has_bias, int has_gamma, int has_res, int act)
    {
        if (fn_bias_act_res_flat4 && (C & 3) == 0 && C == C_pad) {
            size_t total4 = (size_t)M * (C >> 2);
            uint32_t gx = (uint32_t)std::min<size_t>((total4 + 255) / 256, 65535);
            void* a[] = { &in_f32, &bias, &gamma, &res_f32, &out_f32, &out_f16,
                          &M, &C, &has_bias, &has_gamma, &has_res, &act };
            launch(fn_bias_act_res_flat4, gx, 1, 1, 256, 1, 1, a);
        } else if (fn_bias_act_res_v4 && (C & 3) == 0 && (C_pad & 3) == 0) {
            int C4 = C >> 2;
            void* a[] = { &in_f32, &bias, &gamma, &res_f32, &out_f32, &out_f16,
                          &M, &C, &C_pad, &has_bias, &has_gamma, &has_res, &act };
            launch(fn_bias_act_res_v4, (uint32_t)((C4 + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, a);
        } else {
            void* a[] = { &in_f32, &bias, &gamma, &res_f32, &out_f32, &out_f16,
                          &M, &C, &C_pad, &has_bias, &has_gamma, &has_res, &act };
            launch(fn_bias_act_res, (uint32_t)((C + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, a);
        }
    }

    void pack_conv1d_w16(uint64_t w_off, int Co, int Ci, int K) {
        if (!fn_pack_c1d || (Ci & 3) != 0 || conv1d_w16.count(w_off)) return;
        size_t n = (size_t)Co * Ci * K;
        void* dst = nullptr;
        if (cudaMalloc(&dst, n * 2) != cudaSuccess) return;
        const void* src = wptr(w_off);
        void* pa[] = { &src, &dst, &Co, &Ci, &K };
        launch(fn_pack_c1d, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, pa);
        conv1d_w16[w_off] = dst;
    }

    void run_conv1d_tc(const void* x_f32, uint64_t w_off, uint64_t b_off, void* out_f32,
                       int B, int T, int Ci, int Co, int K, int pad, int dil, int act) {
        int M = B * T;
        auto it = conv1d_w16.find(w_off);
        if (it != conv1d_w16.end() && fn_im2col1d_v4 && (Ci & 3) == 0) {
            int s1 = 1;
            int K4 = K * (Ci >> 2);
            void* a1[] = { &x_f32, &d_col, &B, &T, &T, &Ci, &K, &s1, &pad, &dil };
            launch(fn_im2col1d_v4, (uint32_t)((K4 + 31) / 32), (uint32_t)std::min((M + 7) / 8, 65535), 1, 32, 8, 1, a1);
            if (act == 0 && b_off != 0) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, Co, K * Ci, CUDA_R_16F, d_col, CUDA_R_16F, it->second,
                                                 CUDA_R_32F, out_f32, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, wptr(b_off), CUDA_R_32F);
            } else {
                gemm(d_col, it->second, d_tmp, M, Co, K * Ci, true);
                launch_bias_act_res(d_tmp, wptr(b_off), nullptr, nullptr, out_f32, nullptr, M, Co, Co, (b_off != 0), 0, 0, act);
            }
            return;
        }
        const void* wp = wptr(w_off), *bp = wptr(b_off);
        void* a[] = { &x_f32, &wp, &bp, &out_f32, &B, &T, &Ci, &Co, &K, &pad, &dil, &act };
        launch(fn_conv1d, (uint32_t)((Co + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, a);
    }

    bool ensure_bufs(size_t act_bytes, size_t kv_bytes, size_t hist_bytes = 262144) {
        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        if (cap_act < act_bytes) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c); free_dev(d_mfa);
            free_dev(d_r2_in); free_dev(d_r2_out); free_dev(d_col); free_dev(d_tmp);
            free_dev(d_se_a); free_dev(d_se_b); free_dev(d_qkv); free_dev(d_q); free_dev(d_ao);
            free_dev(d_ctx); free_dev(d_codes); free_dev(d_out); free_dev(d_step);
            cap_act = 0;
            cm(&d_in, act_bytes); cm(&d_a, act_bytes); cm(&d_b, act_bytes);
            cm(&d_c, act_bytes); cm(&d_mfa, act_bytes * 4);
            cm(&d_r2_in, act_bytes); cm(&d_r2_out, act_bytes);
            cm(&d_col, act_bytes * 5); cm(&d_tmp, act_bytes * 4);
            cm(&d_se_a, act_bytes); cm(&d_se_b, act_bytes);
            cm(&d_qkv, act_bytes * 3); cm(&d_q, act_bytes); cm(&d_ao, act_bytes);
            cm(&d_ctx, act_bytes); cm(&d_codes, 65536);
            cm(&d_out, act_bytes * 2); cm(&d_step, sizeof(int));
            if (ok) {
                cudaMemsetAsync(d_col, 0, act_bytes * 5, ctx.stream);
                cudaMemsetAsync(d_ao, 0, act_bytes, ctx.stream);
                cap_act = act_bytes;
            }
        }
        if (ok && cap_hist < hist_bytes) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            free_dev(d_hist); cap_hist = 0;
            cm(&d_hist, hist_bytes);
            if (ok) cap_hist = hist_bytes;
        }
        if (ok && cap_kv < kv_bytes) {
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            free_dev(d_k); free_dev(d_v); free_dev(d_xk); free_dev(d_xv); cap_kv = 0;
            cm(&d_k, kv_bytes); cm(&d_v, kv_bytes); cm(&d_xk, kv_bytes); cm(&d_xv, kv_bytes);
            if (ok) cap_kv = kv_bytes;
        }
        return ok;
    }

    // AST uses a small part of what ensure_bufs gives the other models, which grows to 14 GB for 32 clips of 10 s.
    bool ensure_ast_bufs(size_t in_bytes, size_t rows, size_t batch) {
        if (in_bytes <= cap_ast_in && rows <= cap_ast_rows && batch <= cap_ast_batch) return true;
        in_bytes = std::max(in_bytes, cap_ast_in);
        rows = std::max(rows, cap_ast_rows);
        batch = std::max(batch, cap_ast_batch);
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        last_ast_stream = nullptr;
        has_last_pass = false;
        cap_ast_in = cap_ast_rows = cap_ast_batch = 0;
        size_t D = cfg.d_model, wide = std::max({ cfg.d_model, cfg.mlp_dim, cfg.patch_h * cfg.patch_w });
        size_t out_dim = std::max<size_t>(std::max(cfg.num_classes, cfg.d_model), 8);
        size_t tmp_elems = std::max(rows * wide, batch * (size_t)std::max(cfg.num_classes_pad, 8));
        bool fast_ast = (d_ast_shift != nullptr);
        const std::pair<void**, size_t> bufs[] = {
            { &d_in, std::max<size_t>(in_bytes, 256) },
            { &d_a, rows * D * 4 },
            { &d_b, fast_ast ? (size_t)256 : rows * D * 4 },
            { &d_col, rows * wide * 2 },
            { &d_tmp, tmp_elems * 4 },
            { &d_qkv, rows * D * 6 },
            { &d_q, fast_ast ? (size_t)256 : rows * D * 2 },
            { &d_k, fast_ast ? (size_t)256 : rows * D * 2 },
            { &d_v, fast_ast ? (size_t)256 : rows * D * 2 },
            { &d_ao, rows * D * 2 },
            { &d_out, std::max<size_t>(batch * out_dim * 4, 256) },
        };
        for (const auto& b : bufs) free_dev(*b.first);
        for (const auto& b : bufs) {
            if (cudaMalloc(b.first, b.second) != cudaSuccess) { *b.first = nullptr; return false; }
        }
        cudaMemsetAsync(d_col, 0, rows * wide * 2, ctx.stream);
        cudaMemsetAsync(d_ao, 0, rows * D * 2, ctx.stream);
        cap_ast_in = in_bytes; cap_ast_rows = rows; cap_ast_batch = batch;
        return true;
    }

    void run_ecapa_body(int B, int T) {
        int C = cfg.channels, M = B * T, S_r2 = cfg.scale, C_sub = C / S_r2;
        int M_pad = ((M + 7) / 8) * 8;

        // 1. Stem TDNN Conv1d(n_mels -> C, k=5, pad=2, ReLU) via Tensor Cores!
        run_conv1d_tc(d_in, stem_w, stem_b, d_a, B, T, cfg.n_mels, C, 5, 2, 1, 1);

        // 2. SE-Res2Blocks (accumulate each block output into d_mfa [M, num_blocks*C]!)
        int n_blks = (int)ecapa_blocks.size();
        int mfa_in_c = n_blks * C;
        for (int bi = 0; bi < n_blks; ++bi) {
            const auto& blk = ecapa_blocks[bi];
            int n_el = M * C;
            {
                int grid_c = ((n_el & 3) == 0) ? (((n_el >> 2) + 255) / 256) : ((n_el + 255) / 256);
                void* ca[] = { &d_a, &d_col, &n_el };
                launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, ca);
            }
            gemm(d_col, wptr(blk.t1_w), d_tmp, M_pad, C, C, true);
            launch_bias_act_res(d_tmp, wptr(blk.t1_b), nullptr, nullptr, d_b, nullptr, M, C, C, 1, 0, 0, 1);

            // Res2Net scale=S_r2: chunk 0 copied directly, chunks 1..S-1 cascade Conv1d(C_sub, k=3, dil) + ReLU
            {
                int z0 = 0;
                void* s0[] = { &d_b, &d_c, &M, &C, &z0, &C, &z0, &C_sub, &z0 };
                launch(fn_slice, (uint32_t)((C_sub + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, s0);
            }
            for (int si = 1; si < S_r2; ++si) {
                int off_c = si * C_sub, z0 = 0, add1 = 1;
                void* sc1[] = { &d_b, &d_r2_in, &M, &C, &off_c, &C_sub, &z0, &C_sub, &z0 };
                launch(fn_slice, (uint32_t)((C_sub + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, sc1);
                if (si > 1) {
                    void* sc2[] = { &d_r2_out, &d_r2_in, &M, &C_sub, &z0, &C_sub, &z0, &C_sub, &add1 };
                    launch(fn_slice, (uint32_t)((C_sub + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, sc2);
                }
                run_conv1d_tc(d_r2_in, blk.r2_w[si - 1], blk.r2_b[si - 1], d_r2_out, B, T, C_sub, C_sub, 3, blk.dil, blk.dil, 1);
                void* sc3[] = { &d_r2_out, &d_c, &M, &C_sub, &z0, &C, &off_c, &C_sub, &z0 };
                launch(fn_slice, (uint32_t)((C_sub + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, sc3);
            }
            // TDNN2: 1x1 C->C + ReLU -> d_b
            {
                int grid_c = ((n_el & 3) == 0) ? (((n_el >> 2) + 255) / 256) : ((n_el + 255) / 256);
                void* ca[] = { &d_c, &d_col, &n_el };
                launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, ca);
            }
            gemm(d_col, wptr(blk.t2_w), d_tmp, M_pad, C, C, true);
            launch_bias_act_res(d_tmp, wptr(blk.t2_b), nullptr, nullptr, d_b, nullptr, M, C, C, 1, 0, 0, 1);

            // SE-1D: GlobalAvgPool(T) -> FC1(ReLU) -> FC2(Sigmoid) -> scale + residual d_a
            void* null32 = nullptr;
            {
                void* ga[] = { &d_b, &null32, &d_se_a, &B, &T, &C };
                launch(fn_gap, (uint32_t)((C + 63) / 64), (uint32_t)B, 1, 64, 1, 1, ga);
            }
            gemm(d_se_a, wptr(blk.se1_w), d_se_b, B, cfg.se_channels, C, true);
            launch_bias_act_res(d_se_b, wptr(blk.se1_b), nullptr, nullptr, nullptr, d_se_a,
                                B, cfg.se_channels, cfg.se_channels, 1, 0, 0, 1);
            gemm(d_se_a, wptr(blk.se2_w), d_se_b, B, C, cfg.se_channels, true);
            {
                const void* bp = wptr(blk.se2_b);
                void* null16 = nullptr;
                int hb = 1, gact = 7; // Sigmoid
                void* sa[] = { &d_b, &d_se_b, &bp, &d_c, &null16, &B, &T, &C, &hb, &gact };
                launch(fn_se_scale, (uint32_t)((C + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, sa);
            }
            launch_bias_act_res(d_c, nullptr, nullptr, d_a, d_a, nullptr, M, C, C, 0, 0, 1, 0);
            {
                int z0 = 0, dst_off = bi * C;
                void* ma[] = { &d_a, &d_mfa, &M, &C, &z0, &mfa_in_c, &dst_off, &C, &z0 };
                launch(fn_slice, (uint32_t)((C + 31) / 32), (uint32_t)((M + 7) / 8), 1, 32, 8, 1, ma);
            }
        }

        // 3. MFA 1x1 Conv(mfa_in_c -> mfa_channels) + ReLU -> d_a
        int MC = cfg.mfa_channels;
        {
            int n = M * mfa_in_c;
            int grid_c = ((n & 3) == 0) ? (((n >> 2) + 255) / 256) : ((n + 255) / 256);
            void* ca[] = { &d_mfa, &d_col, &n };
            launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, ca);
        }
        gemm(d_col, wptr(mfa_w), d_tmp, M_pad, MC, mfa_in_c, true);
        launch_bias_act_res(d_tmp, wptr(mfa_b), nullptr, nullptr, d_a, d_col, M, MC, MC, 1, 0, 0, 1);

        // 4. Attentive Statistics Pooling (ASP)
        gemm(d_col, wptr(asp1_w), d_tmp, M_pad, cfg.asp_channels, MC, true);
        launch_bias_act_res(d_tmp, wptr(asp1_b), nullptr, nullptr, nullptr, d_col,
                            M, cfg.asp_channels, cfg.asp_channels, 1, 0, 0, 1);
        gemm(d_col, wptr(asp2_w), d_tmp, M_pad, MC, cfg.asp_channels, true);
        launch_bias_act_res(d_tmp, wptr(asp2_b), nullptr, nullptr, d_b, nullptr, M, MC, MC, 1, 0, 0, 0);
        {
            void* pa[] = { &d_a, &d_b, &d_c, &B, &T, &MC };
            launch(fn_asp, (uint32_t)((MC + 63) / 64), (uint32_t)B, 1, 64, 1, 1, pa);
        }
        // 5. Final FC(2*MC -> emb_dim)
        {
            int n = B * 2 * MC;
            int grid_c = ((n & 3) == 0) ? (((n >> 2) + 255) / 256) : ((n + 255) / 256);
            void* ca[] = { &d_c, &d_col, &n };
            launch(fn_f32_to_f16, (uint32_t)grid_c, 1, 1, 256, 1, 1, ca);
        }
        gemm(d_col, wptr(fc_w), d_tmp, B, cfg.emb_dim_pad, 2 * MC, true);
        launch_bias_act_res(d_tmp, wptr(fc_b), nullptr, nullptr, d_out, nullptr,
                            B, cfg.emb_dim, cfg.emb_dim_pad, 1, 0, 0, 0);
    }

    int forward_ecapa(const float* mel_ntc, int B, int T, float* out_emb, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        int C = cfg.channels, M = B * T, M_pad = ((M + 7) / 8) * 8;
        size_t need = (size_t)M_pad * std::max({C, cfg.mfa_channels, 2 * cfg.mfa_channels}) * 4;
        if (!ensure_bufs(need, 4096)) { g_last_error = "ecapa cudaMalloc OOM"; return -1; }
        cudaMemcpyAsync(d_in, mel_ntc, (size_t)M * cfg.n_mels * 4, cudaMemcpyHostToDevice, ctx.stream);

        uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)T;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_ecapa_body(B, T);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_ecapa_body(B, T);
            } else {
                run_ecapa_body(B, T);
            }
        } else {
            run_ecapa_body(B, T);
            warmed_graphs.insert(gkey);
        }

        cudaMemcpyAsync(out_emb, d_out, (size_t)B * cfg.emb_dim * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "ecapa forward failed"; return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    bool ensure_ast_shifts() {
        if (ast_fast_ready) return d_ast_shift != nullptr;
        ast_fast_ready = true;
        int D = cfg.d_model;
        if (!fn_qkv_attn || !fn_res_delta_ln || D != 64 * cfg.num_heads || (cfg.mlp_dim & 7) != 0 || D > 2048) return false;
        d_ast_fc1_b16.resize((size_t)cfg.num_layers, nullptr);
        for (int l = 0; l < cfg.num_layers; ++l) {
            d_ast_fc1_b16[l] = tfcuda::half_copy(ctx, wptr(tf_layers[l].fc1_b), (size_t)cfg.mlp_dim);
        }
        // Non-null sentinel (d_ast_shift reused as fast-path flag; zero extra shift memory needed!)
        d_ast_shift = this;
        return true;
    }

    // The encoder layers and the final LayerNorm, in place on FP32 d_a.
    // All 48 GEMMs (QKV, Out, FC1, FC2) run fast FP16 beta=0 Tensor Cores; residuals stay FP32 inside aud_res_delta_ln_f16!
    void run_ast_layers(int B, int S, bool use_fc1_bias_epi, bool skip_ln0 = false, bool cls_only = false) {
        int D = cfg.d_model, F = cfg.mlp_dim, M = B * S, M_pad = ((M + 7) / 8) * 8;
        float scale = 1.0f / std::sqrt((float)(D / cfg.num_heads));
        uint32_t ln_tpg = (D == 768) ? 192u : ((D >= 512) ? 256u : 128u);
        uint32_t gelu_gx = (uint32_t)(((F >> 3) + 31) / 32);
        uint32_t gelu_gy = clamp_gy(((int64_t)M + 7) / 8);
        uint32_t gelu_1d_gx = (uint32_t)std::min<uint64_t>((((uint64_t)M * (uint64_t)F) >> 3) / 256 + 1, 65535ULL);
        auto res_ln_on = [&](void* x_buf, const void* delta, const void* pre_b, uint64_t w, uint64_t b, void* y_out, int write_f32, int rows) {
            const void *lw = wptr(w), *lb = wptr(b);
            void* args[] = { &x_buf, &delta, &pre_b, &lw, &lb, &y_out, &write_f32, &rows, &D, &cfg.ln_eps };
            if (D == 768 && fn_res_delta_ln_w1_768) {
                launch(fn_res_delta_ln_w1_768, (uint32_t)((rows + 3) / 4), 1, 1, 128, 1, 1, args);
            } else {
                launch(fn_res_delta_ln, (uint32_t)rows, 1, 1, ln_tpg, 1, 1, args);
            }
        };
        auto res_ln = [&](const void* delta, const void* pre_b, uint64_t w, uint64_t b, void* y_out, int write_f32) {
            res_ln_on(d_a, delta, pre_b, w, b, y_out, write_f32, M);
        };
        const bool use_attn_w8 = ((int64_t)B * cfg.num_heads * ((S + 127) / 128) >= 164);
        if (cfg.num_layers == 0) {
            res_ln(nullptr, nullptr, fin_ln_w, fin_ln_b, d_col, 1);
            return;
        }
        // Layer 0 pre-LN1 (no delta yet) -> d_col FP16 (skipped when fused into aud_ast_prep_ln_w1_768_f16!)
        if (!skip_ln0) {
            res_ln(nullptr, nullptr, tf_layers[0].ln1_w, tf_layers[0].ln1_b, d_col, 0);
        }
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lo = tf_layers[l];
            bool last = (l + 1 == cfg.num_layers);
            gemm(d_col, wptr(lo.qkv_w), d_qkv, M_pad, 3 * D, D, false);
            const void* qkv_b = wptr(lo.qkv_b);
            if (last && cls_only && fn_qkv_attn_cls2 && fn_ast_gather_cls2 && S >= 2) {
                // Classification head only consumes CLS (s=0) & DIST (s=1): run exact Layer L-1 on 2*B rows only!
                void* aa[] = { &d_qkv, &qkv_b, &d_ao, &S, &cfg.num_heads, &scale };
                const bool wide = S <= 2048 && fn_qkv_attn_cls2_wide;
                launch(wide ? fn_qkv_attn_cls2_wide : fn_qkv_attn_cls2, (uint32_t)cfg.num_heads, (uint32_t)B, 1, wide ? 256 : 128, 1, 1, aa);
                int M2 = 2 * B;
                int M2_gemm = (M2 <= 4) ? M2 : ((M2 + 7) / 8) * 8;
                uint32_t g2_gx = (uint32_t)std::min<uint64_t>((((uint64_t)M2 * (uint64_t)(D >> 2)) + 255ULL) / 256ULL, 65535ULL);
                void* ga2[] = { &d_a, &d_qkv, &B, &S, &D };
                launch(fn_ast_gather_cls2, g2_gx, 1, 1, 256, 1, 1, ga2);
                gemm(d_ao, wptr(lo.out_w), d_col, M2_gemm, D, D, false, 0.0f);
                res_ln_on(d_qkv, d_col, wptr(lo.out_b), lo.ln2_w, lo.ln2_b, d_ao, 0, M2);
                gemm(d_ao, wptr(lo.fc1_w), d_tmp, M2_gemm, F, D, false);
                const void* fb = wptr(lo.fc1_b);
                void* gfa[] = { &d_tmp, &fb, &M2, &F };
                launch(fn_bias_gelu, gelu_gx, clamp_gy(((int64_t)M2 + 7) / 8), 1, 32, 8, 1, gfa);
                gemm(d_tmp, wptr(lo.fc2_w), d_ao, M2_gemm, D, F, false, 0.0f);
                res_ln_on(d_qkv, d_ao, wptr(lo.fc2_b), fin_ln_w, fin_ln_b, d_col, 1, M2);
                return;
            }
            void* aa[] = { &d_qkv, &qkv_b, &d_ao, &S, &cfg.num_heads, &scale };
            if (use_attn_w8) {
                launch(fn_qkv_attn, (uint32_t)((S + 127) / 128), (uint32_t)cfg.num_heads, (uint32_t)B, 256, 1, 1, aa);
            } else {
                launch(fn_qkv_attn, (uint32_t)((S + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, aa);
            }
            // Out proj: fast FP16 beta=0 -> d_col, fused FP32 residual+out_b+LN2 -> d_ao
            gemm(d_ao, wptr(lo.out_w), d_col, M_pad, D, D, false, 0.0f);
            res_ln(d_col, wptr(lo.out_b), lo.ln2_w, lo.ln2_b, d_ao, 0);

            // FC1: fused cuBLASLt FP16 BIAS epilogue + 1D uint4 exact erf-GELU (zero modulo, zero bias load!)
            if (use_fc1_bias_epi && fn_gelu_inplace && l < (int)d_ast_fc1_b16.size() && d_ast_fc1_b16[l]) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, F, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(lo.fc1_w),
                                                 CUDA_R_16F, d_tmp, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, d_ast_fc1_b16[l], CUDA_R_16F);
                void* ga[] = { &d_tmp, &M, &F };
                launch(fn_gelu_inplace, gelu_1d_gx, 1, 1, 256, 1, 1, ga);
            } else {
                gemm(d_ao, wptr(lo.fc1_w), d_tmp, M_pad, F, D, false);
                const void* fb = wptr(lo.fc1_b);
                void* ga[] = { &d_tmp, &fb, &M, &F };
                launch(fn_bias_gelu, gelu_gx, gelu_gy, 1, 32, 8, 1, ga);
            }
            // FC2: fast FP16 beta=0 -> d_ao, fused FP32 residual+fc2_b+(next LN1 or fin_ln) -> d_col
            gemm(d_tmp, wptr(lo.fc2_w), d_ao, M_pad, D, F, false, 0.0f);
            res_ln(d_ao, wptr(lo.fc2_b),
                   last ? fin_ln_w : tf_layers[l + 1].ln1_w,
                   last ? fin_ln_b : tf_layers[l + 1].ln1_b,
                   d_col, last ? 1 : 0);
        }
    }

    static inline uint32_t clamp_gy(int64_t gy) {
        return (uint32_t)std::max<int64_t>(1, std::min<int64_t>(gy, 65535));
    }

    void run_ast_body(int B, int H, int W, int in_is_f16, int transpose_tf, int out_mode, int out_is_f16) {
        int Ho = (H - cfg.patch_h) / cfg.stride_h + 1;
        int Wo = (W - cfg.patch_w) / cfg.stride_w + 1;
        int Np = Ho * Wo, S = Np + 2, M = B * S, D = cfg.d_model, Hd = D / cfg.num_heads;
        // Pad M to multiple of 8 so cuBLASLt always hits Ampere Tensor Core fast path (avoids 17x unaligned-M cliff!)
        int M_pad = ((M + 7) / 8) * 8;
        int Mp = B * Np, Mp_pad = ((Mp + 7) / 8) * 8;
        float sc = 1.0f / std::sqrt((float)Hd);
        uint32_t tpg = (D >= 512) ? 256 : 128;

        // 2D Patch Embed -> [B*Np, D] + fused patch_b + CLS/DIST + pos_emb -> d_a (and fused L0.ln1 -> d_col for D==768!)
        bool fused_ln0 = false;
        {
            int K = cfg.patch_h * cfg.patch_w;
            if (transpose_tf && cfg.patch_h == 16 && cfg.patch_w == 16 && fn_ast_im2col_16) {
                void* a1[] = { &d_in, &d_col, &B, &H, &W, &Ho, &Wo, &cfg.stride_h, &cfg.stride_w, &in_is_f16 };
                launch(fn_ast_im2col_16, (uint32_t)std::min(Mp, 65535), 1, 1, 256, 1, 1, a1);
            } else {
                void* a1[] = { &d_in, &d_col, &B, &H, &W, &Ho, &Wo, &cfg.patch_h, &cfg.patch_w,
                               &cfg.stride_h, &cfg.stride_w, &in_is_f16, &transpose_tf };
                launch(fn_ast_im2col, (uint32_t)((K + 31) / 32), clamp_gy(((int64_t)Mp + 7) / 8), 1, 32, 8, 1, a1);
            }
            gemm(d_col, wptr(patch_w), d_tmp, Mp_pad, D, K, true);
            const void* pb = wptr(patch_b), *ct = wptr(cls_tok), *dt = wptr(dist_tok), *pe = wptr(pos_emb);
            if (d_ast_shift && D == 768 && cfg.num_layers > 0 && fn_ast_prep_ln_w1_768) {
                const void* lw0 = wptr(tf_layers[0].ln1_w), *lb0 = wptr(tf_layers[0].ln1_b);
                void* a3[] = { &d_tmp, &pb, &ct, &dt, &pe, &lw0, &lb0, &d_a, &d_col, &B, &Np, &cfg.ln_eps };
                launch(fn_ast_prep_ln_w1_768, (uint32_t)((M + 3) / 4), 1, 1, 128, 1, 1, a3);
                fused_ln0 = true;
            } else {
                void* a3[] = { &d_tmp, &pb, &ct, &dt, &pe, &d_a, &B, &Np, &D };
                launch(fn_ast_prep, (uint32_t)((D + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, a3);
            }
        }

        // Pre-LN ViT Encoder layers (Ampere Tensor Core FA2 + M_pad-aligned GEMMs!)
        const bool cls_only = (d_ast_shift != nullptr) && (out_mode == 0) && (cfg.num_layers > 0) &&
                              (S >= 2) && (fn_qkv_attn_cls2 != nullptr) && (fn_ast_gather_cls2 != nullptr);
        if (d_ast_shift) run_ast_layers(B, S, ast_fc1_bias_ok && (ast_fc1_bias_m == M_pad), fused_ln0, cls_only);
        else for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lo = tf_layers[l];
            {
                const void* lw = wptr(lo.ln1_w), *lb = wptr(lo.ln1_b);
                void* null32 = nullptr;
                void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &M, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
            }
            gemm(d_col, wptr(lo.qkv_w), d_qkv, M_pad, 3 * D, D, false);
            {
                const void* qb = wptr(lo.qkv_b);
                int z0 = 0, hb = 1;
                void* sa[] = { &d_qkv, &qb, &d_q, &d_k, &d_v, &B, &S, &cfg.num_heads, &Hd, &S, &z0, &hb };
                launch(fn_split_qkv, (uint32_t)((D + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, sa);
                fa2.run(ctx, d_q, d_k, d_v, d_ao, B, S, S, cfg.num_heads, cfg.num_heads, Hd, 0, sc);
            }
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, D, CUDA_R_16F, d_ao, CUDA_R_16F, wptr(lo.out_w),
                                             CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(lo.out_b), CUDA_R_32F);
            {
                const void* lw = wptr(lo.ln2_w), *lb = wptr(lo.ln2_b);
                void* null32 = nullptr;
                void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &M, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
            }
            // Exact (erf) GELU, as in the model. The GELU epilogue of cuBLASLt is the tanh form.
            gemm(d_col, wptr(lo.fc1_w), d_tmp, M_pad, cfg.mlp_dim, D, true);
            launch_bias_act_res(d_tmp, wptr(lo.fc1_b), nullptr, nullptr, nullptr, d_col,
                                M, cfg.mlp_dim, cfg.mlp_dim, 1, 0, 0, 3);
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, cfg.mlp_dim, CUDA_R_16F, d_col, CUDA_R_16F, wptr(lo.fc2_w),
                                             CUDA_R_32F, d_a, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(lo.fc2_b), CUDA_R_32F);
        }
        // Final LN -> both FP32 (lhs_f32) and FP16 (d_col)
        void* lhs_f32 = d_ast_shift ? d_a : d_b;
        if (!d_ast_shift) {
            const void* lw = wptr(fin_ln_w), *lb = wptr(fin_ln_b);
            void* la[] = { &d_a, &lw, &lb, &d_b, &d_col, &M, &D, &cfg.ln_eps };
            launch(fn_ln, (uint32_t)M, 1, 1, tpg, 1, 1, la);
        }
        if (out_mode == 1) {
            // ASTModel backbone: pooler_output -> d_out (FP16 or FP32); last_hidden_state is in d_col (FP16) / lhs_f32 (FP32)
            void* po32 = out_is_f16 ? nullptr : d_out;
            void* po16 = out_is_f16 ? d_out : nullptr;
            void* pa[] = { &lhs_f32, &po32, &po16, &B, &S, &D };
            launch(fn_ast_pool_out, (uint32_t)((D + 63) / 64), (uint32_t)B, 1, 64, 1, 1, pa);
            return;
        }
        // Classifier head: mean(CLS, DIST) -> optional head_ln -> dense + bias -> d_out (FP16 or FP32)
        void* head_lhs = cls_only ? d_qkv : lhs_f32;
        int head_S = cls_only ? 2 : S;
        if (head_ln_w && head_ln_b) {
            const void* hlw = wptr(head_ln_w), *hlb = wptr(head_ln_b);
            void* pa[] = { &head_lhs, &hlw, &hlb, &d_col, &B, &head_S, &D, &cfg.ln_eps };
            launch(fn_ast_pool_ln, (uint32_t)B, 1, 1, tpg, 1, 1, pa);
        } else {
            void* pa[] = { &head_lhs, &d_col, &B, &head_S, &D };
            launch(fn_ast_pool, (uint32_t)((D + 63) / 64), (uint32_t)B, 1, 64, 1, 1, pa);
        }
        gemm(d_col, wptr(head_w), d_tmp, B, cfg.num_classes_pad, D, true);
        launch_bias_act_res(d_tmp, wptr(head_b), nullptr, nullptr,
                            out_is_f16 ? nullptr : d_out, out_is_f16 ? d_out : nullptr,
                            B, cfg.num_classes, cfg.num_classes_pad, 1, 0, 0, 0);
    }

    void run_ast_graphed(int B, int H, int W, int in_is_f16, int transpose_tf, int out_mode, int out_is_f16) {
        const uint64_t gkey = ast_graph_key(B, H, W, in_is_f16, transpose_tf, out_mode, out_is_f16);
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_ast_body(B, H, W, in_is_f16, transpose_tf, out_mode, out_is_f16);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_ast_body(B, H, W, in_is_f16, transpose_tf, out_mode, out_is_f16);
            } else {
                run_ast_body(B, H, W, in_is_f16, transpose_tf, out_mode, out_is_f16);
            }
        } else {
            run_ast_body(B, H, W, in_is_f16, transpose_tf, out_mode, out_is_f16);
            warmed_graphs.insert(gkey);
        }
    }

    static uint64_t ast_graph_key(int B, int H, int W, int in_is_f16, int transpose_tf, int out_mode, int out_is_f16) {
        const uint64_t flags = (uint64_t)((in_is_f16 & 1) | ((transpose_tf & 1) << 1) | ((out_mode & 1) << 2) | ((out_is_f16 & 1) << 3));
        return ((uint64_t)2 << 60) ^ (flags << 52) ^ ((uint64_t)B << 32) ^ ((uint64_t)H << 16) ^ (uint64_t)W;
    }

    void last_pass_on(cudaStream_t stream) {
        last_ast_stream = stream;
        has_last_pass = true;
    }

    // `next` waits for what the last pass still does on another stream.
    bool after_last_pass(cudaStream_t next) {
        return !has_last_pass || last_ast_stream == next ||
            (cudaEventRecord(ev_done, last_ast_stream) == cudaSuccess && cudaStreamWaitEvent(next, ev_done, 0) == cudaSuccess);
    }

    bool ensure_ast_events() {
        for (cudaEvent_t* e : { &ev_caller, &ev_done })
            if (!*e && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) { g_last_error = "cudaEventCreate failed"; return false; }
        return true;
    }

    // Window, bands and scale of the extractor. `matrix` is [bands, kBins].
    bool set_bank(const float* window, const float* matrix, int bands, int frames, float mean, float divisor) {
        std::vector<int> first((size_t)bands);
        int width = 1;
        for (int f = 0; f < bands; ++f) {
            const float* row = matrix + (size_t)f * kBins;
            int lo = 0, hi = kBins - 1;
            while (lo < hi && row[lo] == 0.0f) ++lo;
            while (hi > lo && row[hi] == 0.0f) --hi;
            first[f] = lo;
            width = std::max(width, hi - lo + 1);
        }
        std::vector<float> weights((size_t)bands * width);
        for (int f = 0; f < bands; ++f) {
            first[f] = std::min(first[f], kBins - width);
            std::copy_n(matrix + (size_t)f * kBins + first[f], width, weights.data() + (size_t)f * width);
        }
        bank_B = 0;
        bank = AudBankParams{};
        if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) return false;
        free_dev(d_window); free_dev(d_first); free_dev(d_weights);
        if (cudaMalloc(&d_window, kFrameSize * 4) != cudaSuccess || cudaMalloc(&d_first, first.size() * 4) != cudaSuccess ||
            cudaMalloc(&d_weights, weights.size() * 4) != cudaSuccess ||
            tfcuda::upload(ctx, d_window, window, kFrameSize * 4) != cudaSuccess ||
            tfcuda::upload(ctx, d_first, first.data(), first.size() * 4) != cudaSuccess ||
            tfcuda::upload(ctx, d_weights, weights.data(), weights.size() * 4) != cudaSuccess)
            return false;
        bank = AudBankParams{ (frames - 1) * kFrameHop + kFrameSize, bands, frames, width, mean, divisor };
        return true;
    }

    bool ensure_bank_room(int B) {
        if (!side_stream) {
            int least = 0, greatest = 0;
            void* flags = nullptr;
            if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
                cudaHostAlloc(&flags, (kBankClips + 1) * sizeof(int), cudaHostAllocDefault) != cudaSuccess)
                return false;
            h_flags = static_cast<int*>(flags);
            std::fill_n(h_flags, kBankClips + 1, 0);
            if (cudaMalloc(&d_counts, kBankClips * sizeof(int)) != cudaSuccess || cudaMalloc(&d_other, kBankClips * sizeof(int)) != cudaSuccess ||
                cudaMemsetAsync(d_other, 0, kBankClips * sizeof(int), ctx.stream) != cudaSuccess)
                return false;
            for (cudaEvent_t* e : { &ev_sent, &ev_bank, &ev_side, &ev_pass })
                if (!*e && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaStreamCreateWithPriority(&side_stream, cudaStreamNonBlocking, greatest) != cudaSuccess) { side_stream = nullptr; return false; }
        }
        // The counts of the clips travel behind the samples.
        const size_t waves = (size_t)B * bank.pitch * 4, values = (size_t)B * bank.frames * bank.bands * 4;
        if (waves > cap_waves) {
            if (cudaEventSynchronize(ev_sent) != cudaSuccess || cudaStreamSynchronize(ctx.stream) != cudaSuccess) return false;
            if (h_waves) cudaFreeHost(h_waves);
            h_waves = nullptr; cap_waves = 0;
            free_dev(d_waves);
            if (cudaHostAlloc(&h_waves, waves + kBankClips * sizeof(int), cudaHostAllocDefault) != cudaSuccess) { h_waves = nullptr; return false; }
            if (cudaMalloc(&d_waves, waves) != cudaSuccess) { d_waves = nullptr; return false; }
            cap_waves = waves;
        }
        if (values > cap_bank) {
            if (!after_last_pass(ctx.stream) || cudaStreamSynchronize(ctx.stream) != cudaSuccess) return false;
            if (h_bank) cudaFreeHost(h_bank);
            h_bank = nullptr; cap_bank = 0;
            free_dev(d_bank);
            if (cudaHostAlloc(&h_bank, values, cudaHostAllocDefault) != cudaSuccess) { h_bank = nullptr; return false; }
            if (cudaMalloc(&d_bank, values) != cudaSuccess) { d_bank = nullptr; return false; }
            cap_bank = values;
        }
        return true;
    }

    // The network on the values in d_bank, before the model is called with them. The card is idle until then otherwise.
    // Nothing depends on the guess: the model call takes the result only if its own input is these values. Every model
    // call on values of the extractor allows one start in the same shape, and after two starts in a row that were not
    // used the engine makes no more.
    bool start_pass(int B, cudaStream_t caller) {
        const int H = bank.bands, W = bank.frames;
        const uint64_t key = ast_graph_key(B, H, W, 0, 1, hot.out_mode, hot.out_is_f16);
        const size_t bytes = (size_t)B * H * W * 4;
        if (!may_start || start_misses >= kStartMisses || hot.B != B || hot.caller != caller || bytes > cap_ast_in || !tfcuda::graph_has(ctx, key))
            return false;
        may_start = false;
        started = cudaMemcpyAsync(d_in, d_bank, bytes, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess &&
            tfcuda::graph_launch(ctx, key) && cudaEventRecord(ev_pass, ctx.stream) == cudaSuccess;
        return started;
    }

    // The extractor's values of B clips of at least one frame, in FP32 to `out`. 1: done, 2: done and a pass on them is
    // under way, 0: the original has to do it.
    int extract(const float* const* rows, const int64_t* sizes, int B, float* out, cudaStream_t caller) {
        if (!fn_bank || !fn_input_compare || !fn_input_widen || bank.frames <= 0 || B <= 0 || B > kBankClips) return 0;
        if (!ensure_ast_events()) return -1;
        if (started) { started = false; ++start_misses; }
        bank_B = 0;
        if (!ensure_bank_room(B)) {
            cudaGetLastError();  // or the next call of the program finds this error and takes it for its own
            g_last_error = "no memory for the filter bank";
            return -1;
        }
        if (cudaEventSynchronize(ev_sent) != cudaSuccess || !after_last_pass(ctx.stream)) { g_last_error = "stream ordering failed"; return -1; }
        last_pass_on(ctx.stream);
        h_flags[kBankClips] = 0;
        int* counts = reinterpret_cast<int*>(static_cast<char*>(h_waves) + cap_waves);
        for (int b = 0; b < B; ++b) {
            const size_t used = (size_t)std::min<int64_t>(sizes[b], bank.pitch), at = (size_t)b * bank.pitch;
            if (used < (size_t)kFrameSize) return 0;
            counts[b] = (int)((used - kFrameSize) / kFrameHop) + 1;
            std::memcpy(static_cast<float*>(h_waves) + at, rows[b], used * 4);
            cudaMemcpyAsync(static_cast<float*>(d_waves) + at, static_cast<float*>(h_waves) + at, used * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        cudaMemcpyAsync(d_counts, counts, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
        cudaEventRecord(ev_sent, ctx.stream);
        int* odd = h_flags + kBankClips;
        void* args[] = { &d_waves, &d_counts, &d_window, &d_first, &d_weights, &d_bank, &odd, &bank };
        launch(fn_bank, (uint32_t)bank.frames, (uint32_t)B, 1, 64, 1, 1, args);
        cudaEventRecord(ev_bank, ctx.stream);
        const bool under_way = start_pass(B, caller);
        // The copy to the host goes beside the pass.
        const size_t bytes = (size_t)B * bank.frames * bank.bands * 4;
        if (ctx.call_error != cudaSuccess || cudaStreamWaitEvent(side_stream, ev_bank, 0) != cudaSuccess ||
            cudaMemcpyAsync(h_bank, d_bank, bytes, cudaMemcpyDeviceToHost, side_stream) != cudaSuccess ||
            cudaEventRecord(ev_side, side_stream) != cudaSuccess || cudaEventSynchronize(ev_side) != cudaSuccess) {
            g_last_error = "the filter bank failed";
            ctx.call_error = cudaSuccess;
            return -1;
        }
        if (h_flags[kBankClips]) return 0;
        std::memcpy(out, h_bank, bytes);
        bank_B = B;
        return under_way ? 2 : 1;
    }

    // Whether the caller's input is what the pass that was started works on. Waits for the check, which is short unless
    // the caller's stream still has other work: then the wait ends with the pass.
    bool started_on(const void* x, int B, int L, int is_f16, cudaStream_t caller) {
        const int check = ++checks;
        void* args[] = { &x, &d_bank, &h_flags, &B, &L, const_cast<int*>(&check), &is_f16 };
        if (cudaEventRecord(ev_caller, caller) != cudaSuccess || cudaStreamWaitEvent(side_stream, ev_caller, 0) != cudaSuccess ||
            cuLaunchKernel(fn_input_compare, check_blocks(B, L), 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(side_stream), args, nullptr) != CUDA_SUCCESS ||
            cudaEventRecord(ev_side, side_stream) != cudaSuccess)
            return false;
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
        cudaError_t state;
        while ((state = cudaEventQuery(ev_side)) == cudaErrorNotReady &&
               (cudaEventQuery(ev_pass) == cudaErrorNotReady || std::chrono::steady_clock::now() < limit)) {}
        if (state != cudaSuccess) {
            // The caller may free its input after this call, so its stream has to wait for the check.
            cudaStreamWaitEvent(caller, ev_side, 0);
            return false;
        }
        return std::find(h_flags, h_flags + B, check) == h_flags + B;
    }

    static unsigned check_blocks(int B, int L) { return (unsigned)(((int64_t)B * L + 2047) / 2048); }

    // d_in = the extractor's FP32 values for the clips of the FP16 input `x` that were rounded from them, `x` for the others.
    bool widen_input(const void* x, int B, int L) {
        const int check = ++checks, is_f16 = 1;
        void* cargs[] = { &x, &d_bank, &d_other, &B, &L, const_cast<int*>(&check), const_cast<int*>(&is_f16) };
        void* wargs[] = { &x, &d_bank, &d_other, &d_in, &B, &L, const_cast<int*>(&check) };
        launch(fn_input_compare, check_blocks(B, L), 1, 1, 256, 1, 1, cargs);
        launch(fn_input_widen, check_blocks(B, L), 1, 1, 256, 1, 1, wargs);
        return ctx.call_error == cudaSuccess;
    }

    // The results of a pass to the caller's memory.
    bool copy_ast_out(int B, int S, int out_mode, int out_is_f16, void* out_main, void* out_pool, cudaStream_t stream) {
        const size_t elem_sz = out_is_f16 ? 2 : 4;
        if (out_mode != 1)
            return cudaMemcpyAsync(out_main, d_out, (size_t)B * cfg.num_classes * elem_sz, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
        void* lhs_src = out_is_f16 ? d_col : (d_ast_shift ? d_a : d_b);
        return cudaMemcpyAsync(out_main, lhs_src, (size_t)B * S * cfg.d_model * elem_sz, cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(out_pool, d_out, (size_t)B * cfg.d_model * elem_sz, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    }

    int forward_ast(const float* spec_hw1, int B, int H, int W, float* out_logits, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || H < cfg.patch_h || W < cfg.patch_w) { g_last_error = "ast invalid dims"; return -1; }
        if (!head_w || !head_b) { g_last_error = "ast checkpoint has no classifier head"; return -1; }
        int Ho = (H - cfg.patch_h) / cfg.stride_h + 1;
        int Wo = (W - cfg.patch_w) / cfg.stride_w + 1;
        int Np = Ho * Wo, S = Np + 2, M_pad = ((B * S + 7) / 8) * 8;
        if (cfg.max_pos > 0 && S > cfg.max_pos) {
            g_last_error = "ast sequence length " + std::to_string(S) + " exceeds packed max_pos " + std::to_string(cfg.max_pos);
            return -1;
        }
        ensure_ast_shifts();
        if (d_ast_shift && ast_fc1_bias_m != M_pad) {
            ast_fc1_bias_ok = tfcuda::lt_gemm_nt_supports_epilogue(
                ctx, M_pad, cfg.mlp_dim, cfg.d_model, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_BIAS);
            ast_fc1_bias_m = M_pad;
        }
        if (!ensure_ast_bufs((size_t)B * H * W * 4, M_pad, B)) {
            g_last_error = "ast cudaMalloc OOM"; return -1;
        }

        started = may_start = false;
        if (!ensure_ast_events() || !after_last_pass(ctx.stream)) { g_last_error = "stream ordering failed"; return -1; }
        last_pass_on(ctx.stream);
        cudaMemcpyAsync(d_in, spec_hw1, (size_t)B * H * W * 4, cudaMemcpyHostToDevice, ctx.stream);
        run_ast_graphed(B, H, W, 0, 0, 0, 0);

        cudaMemcpyAsync(out_logits, d_out, (size_t)B * cfg.num_classes * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "ast forward failed"; return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // 1: the result comes from a pass that the extractor had started, 0: from one of this call.
    int forward_ast_device(const void* in_ptr, int B, int H, int W,
                           int in_is_f16, int transpose_tf, int out_mode, int out_is_f16,
                           void* out_main, void* out_pool, cudaStream_t caller, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || H < cfg.patch_h || W < cfg.patch_w) { g_last_error = "ast invalid dims"; return -1; }
        if (out_mode == 0 && (!head_w || !head_b)) { g_last_error = "ast checkpoint has no classifier head"; return -1; }
        if (out_mode == 1 && (!out_main || !out_pool)) { g_last_error = "ast backbone requires out_main and out_pool"; return -1; }
        int Ho = (H - cfg.patch_h) / cfg.stride_h + 1;
        int Wo = (W - cfg.patch_w) / cfg.stride_w + 1;
        int Np = Ho * Wo, S = Np + 2, M_pad = ((B * S + 7) / 8) * 8;
        if (cfg.max_pos > 0 && S > cfg.max_pos) {
            g_last_error = "ast sequence length " + std::to_string(S) + " exceeds packed max_pos " + std::to_string(cfg.max_pos);
            return -1;
        }
        ensure_ast_shifts();
        if (d_ast_shift && ast_fc1_bias_m != M_pad) {
            ast_fc1_bias_ok = tfcuda::lt_gemm_nt_supports_epilogue(
                ctx, M_pad, cfg.mlp_dim, cfg.d_model, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLASLT_EPILOGUE_BIAS);
            ast_fc1_bias_m = M_pad;
        }
        if (!ensure_ast_events()) return -1;
        const bool same_shape = bank_B == B && transpose_tf && H == bank.bands && W == bank.frames;
        if (started) {
            // The buffers hold that pass, so take it before anything else touches them.
            started = false;
            const bool use = same_shape && hot.out_mode == out_mode && hot.out_is_f16 == out_is_f16 && hot.caller == caller &&
                started_on(in_ptr, B, H * W, in_is_f16, caller);
            start_misses = use ? 0 : start_misses + 1;
            if (use) {
                if (cudaStreamWaitEvent(caller, ev_pass, 0) != cudaSuccess || !copy_ast_out(B, S, out_mode, out_is_f16, out_main, out_pool, caller)) {
                    g_last_error = "the copy of the results failed"; return -1;
                }
                last_pass_on(caller);
                may_start = true;
                if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return 1;
            }
        }
        // An FP16 input that follows the extractor is computed from the FP32 values that it was rounded from.
        const bool widen = same_shape && in_is_f16;
        may_start = same_shape;
        hot = { B, out_mode, out_is_f16, caller };
        const size_t in_bytes = (size_t)B * H * W * (in_is_f16 ? 2 : 4);
        if (!ensure_ast_bufs(widen ? 2 * in_bytes : in_bytes, M_pad, B)) {
            g_last_error = "ast cudaMalloc OOM"; return -1;
        }
        const int run_f16 = widen ? 0 : in_is_f16;
        const uint64_t gkey = ast_graph_key(B, H, W, run_f16, transpose_tf, out_mode, out_is_f16);
        bool graphed = tfcuda::graph_has(ctx, gkey);
        cudaStream_t saved_stream = ctx.stream;
        cudaStream_t run_stream = graphed ? caller : ctx.stream;
        if (!after_last_pass(run_stream)) { g_last_error = "cross-stream ordering failed"; return -1; }
        if (!graphed && caller != ctx.stream) {
            if (cudaEventRecord(ev_caller, caller) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                g_last_error = "stream ordering failed"; return -1;
            }
        }
        ctx.stream = run_stream;
        if (widen ? !widen_input(in_ptr, B, H * W)
                  : cudaMemcpyAsync(d_in, in_ptr, in_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            ctx.stream = saved_stream;
            g_last_error = "the copy of the input failed"; return -1;
        }
        if (graphed) {
            tfcuda::graph_launch(ctx, gkey);
        } else {
            run_ast_graphed(B, H, W, run_f16, transpose_tf, out_mode, out_is_f16);
        }
        if (!copy_ast_out(B, S, out_mode, out_is_f16, out_main, out_pool, ctx.stream)) {
            ctx.stream = saved_stream;
            g_last_error = "the copy of the results failed"; return -1;
        }
        ctx.stream = saved_stream;
        last_pass_on(run_stream);
        if (!graphed && caller != ctx.stream) {
            if (cudaEventRecord(ev_done, ctx.stream) != cudaSuccess ||
                cudaStreamWaitEvent(caller, ev_done, 0) != cudaSuccess) {
                g_last_error = "stream handback failed"; return -1;
            }
        }
        if (ctx.call_error != cudaSuccess || lt_failed) {
            g_last_error = (ctx.call_error != cudaSuccess)
                ? std::string(cudaGetErrorString(ctx.call_error))
                : std::string("ast device forward failed");
            ctx.call_error = cudaSuccess;
            lt_failed = false;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int generate_musicgen(const int* init_codes, const float* text_ctx, int B, int S_ctx, int max_steps,
                          int* out_codes, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || S_ctx <= 0 || max_steps <= 0) { g_last_error = "musicgen invalid dims"; return -1; }
        if (cfg.max_pos > 0 && max_steps > cfg.max_pos) {
            g_last_error = "musicgen max_steps " + std::to_string(max_steps) + " exceeds packed max_pos " + std::to_string(cfg.max_pos);
            return -1;
        }
        int D = cfg.d_model, K = cfg.num_codebooks, Hd = D / cfg.num_heads;
        float sc = 1.0f / std::sqrt((float)Hd);
        uint32_t tpg = (D >= 512) ? 256 : 128;
        int max_S = max_steps + 2;
        size_t act_b = (size_t)B * std::max({S_ctx * cfg.ctx_dim, cfg.mlp_dim, K * cfg.codec_vocab_pad, D}) * 4;
        size_t kv_b = (size_t)cfg.num_layers * B * std::max(max_S, S_ctx) * D * 2;
        size_t hist_b = (size_t)B * max_steps * K * sizeof(int);
        if (!ensure_bufs(act_b, kv_b, hist_b)) { g_last_error = "musicgen cudaMalloc OOM"; return -1; }

        cudaMemcpyAsync(d_codes, init_codes, (size_t)B * K * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
        // Precompute cross-attention K/V for all layers once!
        {
            int nt = B * S_ctx * cfg.ctx_dim;
            cudaMemcpyAsync(d_tmp, text_ctx, (size_t)nt * 4, cudaMemcpyHostToDevice, ctx.stream);
            void* a[] = { &d_tmp, &d_ctx, &nt };
            launch(fn_f32_to_f16, (uint32_t)((nt + 255) / 256), 1, 1, 256, 1, 1, a);
        }
        size_t xkv_stride = (size_t)B * S_ctx * D;
        for (int l = 0; l < cfg.num_layers; ++l) {
            __half* lk = static_cast<__half*>(d_xk) + l * xkv_stride;
            __half* lv = static_cast<__half*>(d_xv) + l * xkv_stride;
            gemm(d_ctx, wptr(tf_layers[l].xa_k), lk, B * S_ctx, D, cfg.ctx_dim, false);
            gemm(d_ctx, wptr(tf_layers[l].xa_v), lv, B * S_ctx, D, cfg.ctx_dim, false);
        }

        size_t skv_stride = (size_t)B * max_S * D;
        int K_Vpad = K * cfg.codec_vocab_pad;
        int zero0 = 0;
        {
            void* sa[] = { &d_step, &zero0 };
            launch(fn_set_step, 1, 1, 1, 1, 1, 1, sa);
        }

        auto run_mg_step = [&]() {
            const void* emb = wptr(mg_emb), *pe = wptr(mg_pos), *sp = d_step;
            void* ea[] = { &d_codes, &emb, &pe, &d_a, &B, &K, &cfg.codec_vocab, &D, &sp };
            launch(fn_mg_emb_step, (uint32_t)((D + 63) / 64), (uint32_t)B, 1, 64, 1, 1, ea);

            int one = 1, causal = 1, nocausal = 0, zero = 0;
            const void* null_step = nullptr;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const auto& lo = tf_layers[l];
                // 1. Causal Self-Attn (KV-cached, 4-warp register-resident decode!)
                {
                    const void* lw = wptr(lo.ln1_w), *lb = wptr(lo.ln1_b);
                    void* null32 = nullptr;
                    void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &B, &D, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)B, 1, 1, tpg, 1, 1, la);
                }
                gemm(d_col, wptr(lo.qkv_w), d_qkv, B, 3 * D, D, false);
                __half* lk = static_cast<__half*>(d_k) + l * skv_stride;
                __half* lv = static_cast<__half*>(d_v) + l * skv_stride;
                {
                    const void* z = nullptr;
                    void* sa[] = { &d_qkv, &z, &d_q, &lk, &lv, &B, &one, &cfg.num_heads, &Hd, &max_S, &sp, &zero };
                    launch(fn_split_qkv_step, (uint32_t)((D + 63) / 64), (uint32_t)((B + 3) / 4), 1, 64, 4, 1, sa);
                    void* ma[] = { &d_q, &lk, &lv, &d_ao, &B, &one, &max_S, &max_S, &sp, &cfg.num_heads, &Hd, &causal, &sc };
                    launch(fn_mha_decode, 1, (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, ma);
                }
                // Fused residual-add directly into d_a (zero d_tmp round-trip, zero extra kernel!)
                gemm(d_ao, wptr(lo.out_w), d_a, B, D, D, true, 1.0f);

                // 2. Text Cross-Attention (precomputed K/V, 4-warp register-resident!)
                {
                    const void* lw = wptr(lo.ln_xa_w), *lb = wptr(lo.ln_xa_b);
                    void* null32 = nullptr;
                    void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &B, &D, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)B, 1, 1, tpg, 1, 1, la);
                }
                gemm(d_col, wptr(lo.xa_q), d_q, B, D, D, false);
                __half* xk = static_cast<__half*>(d_xk) + l * xkv_stride;
                __half* xv = static_cast<__half*>(d_xv) + l * xkv_stride;
                {
                    void* ma[] = { &d_q, &xk, &xv, &d_ao, &B, &one, &S_ctx, &S_ctx, &null_step, &cfg.num_heads, &Hd, &nocausal, &sc };
                    launch(fn_mha_decode, 1, (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, ma);
                }
                gemm(d_ao, wptr(lo.xa_o), d_a, B, D, D, true, 1.0f);

                // 3. GELU FFN (fused GEMV+GELU for B<=4, fused residual-add into d_a!)
                {
                    const void* lw = wptr(lo.ln2_w), *lb = wptr(lo.ln2_b);
                    void* null32 = nullptr;
                    void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &B, &D, &cfg.ln_eps };
                    launch(fn_ln, (uint32_t)B, 1, 1, tpg, 1, 1, la);
                }
                if (B <= 4 && fn_gemv_f16) {
                    gemv_fused(d_col, wptr(lo.fc1_w), nullptr, d_b, B, cfg.mlp_dim, D, false, 0, 3); // GELU -> FP16 d_b
                    gemm(d_b, wptr(lo.fc2_w), d_a, B, D, cfg.mlp_dim, true, 1.0f);
                } else {
                    gemm(d_col, wptr(lo.fc1_w), d_tmp, B, cfg.mlp_dim, D, true);
                    const void* z = nullptr;
                    void* null32 = nullptr;
                    int hb = 0, hg = 0, hr = 0, act = 3;
                    void* fa[] = { &d_tmp, &z, &z, &z, &null32, &d_col, &B, &cfg.mlp_dim, &cfg.mlp_dim, &hb, &hg, &hr, &act };
                    launch(fn_bias_act_res, (uint32_t)((cfg.mlp_dim + 63) / 64), (uint32_t)((B + 3) / 4), 1, 64, 4, 1, fa);
                    gemm(d_col, wptr(lo.fc2_w), d_a, B, D, cfg.mlp_dim, true, 1.0f);
                }
            }
            {
                const void* lw = wptr(fin_ln_w), *lb = wptr(fin_ln_b);
                void* null32 = nullptr;
                void* la[] = { &d_a, &lw, &lb, &null32, &d_col, &B, &D, &cfg.ln_eps };
                launch(fn_ln, (uint32_t)B, 1, 1, tpg, 1, 1, la);
            }
            gemm(d_col, wptr(mg_heads), d_tmp, B, K_Vpad, D, true);
            {
                void* aa[] = { &d_tmp, &d_codes, &d_hist, &B, &K, &cfg.codec_vocab, &cfg.codec_vocab_pad, &sp, &max_steps };
                launch(fn_mg_argmax_step, (uint32_t)(B * K), 1, 1, 256, 1, 1, aa);
            }
            {
                void* ia[] = { &d_step };
                launch(fn_inc_step, 1, 1, 1, 1, 1, 1, ia);
            }
        };

        uint64_t gkey = ((uint64_t)3 << 60) ^ ((uint64_t)B << 36) ^ ((uint64_t)S_ctx << 18) ^ (uint64_t)max_steps;
        for (int step = 0; step < max_steps; ++step) {
            if (tfcuda::graph_has(ctx, gkey)) {
                tfcuda::graph_launch(ctx, gkey);
            } else if (step >= 1) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (cap.begin()) {
                    run_mg_step();
                    if (cap.end(gkey)) {
                        tfcuda::graph_evict_if_over(ctx, 8);
                        tfcuda::graph_launch(ctx, gkey);
                    } else {
                        run_mg_step();
                    }
                } else {
                    run_mg_step();
                }
            } else {
                run_mg_step();
            }
        }
        cudaMemcpyAsync(out_codes, d_hist, (size_t)B * max_steps * K * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "musicgen generate failed"; return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~AudioExtCudaEngine() {
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
        if (side_stream) { cudaStreamSynchronize(side_stream); cudaStreamDestroy(side_stream); }
        for (cudaEvent_t e : { ev_sent, ev_bank, ev_side, ev_pass }) if (e) cudaEventDestroy(e);
        free_dev(d_window); free_dev(d_first); free_dev(d_weights);
        free_dev(d_waves); free_dev(d_counts); free_dev(d_bank); free_dev(d_other);
        if (h_waves) cudaFreeHost(h_waves);
        if (h_bank) cudaFreeHost(h_bank);
        if (h_flags) cudaFreeHost(h_flags);
        for (auto& kv : conv1d_w16) free_dev(kv.second);
        free_dev(d_in); free_dev(d_a); free_dev(d_b); free_dev(d_c); free_dev(d_mfa);
        free_dev(d_r2_in); free_dev(d_r2_out); free_dev(d_col); free_dev(d_tmp);
        free_dev(d_se_a); free_dev(d_se_b); free_dev(d_qkv); free_dev(d_q); free_dev(d_ao);
        free_dev(d_ctx); free_dev(d_codes); free_dev(d_hist); free_dev(d_out); free_dev(d_step);
        free_dev(d_k); free_dev(d_v); free_dev(d_xk); free_dev(d_xv);
        for (void*& p : d_ast_fc1_b16) free_dev(p);
        d_ast_shift = nullptr;
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_audio_ext_last_error() { return g_last_error.c_str(); }
void tf_audio_ext_destroy(void* h) { if (h) delete static_cast<AudioExtCudaEngine*>(h); }

void* tf_audio_ext_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_audio_ext_cuda.cuh", "audio_ext");
    if (resolved.empty()) { g_last_error = "Cannot find tf_audio_ext_cuda.cuh"; return nullptr; }
    auto* eng = new AudioExtCudaEngine();
    std::string tfw_s(tfw_path);
    if (!parse_aud_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    // AST has one input length, so its few products are timed once. On an RTX 3090 the first choice of the library cuts the
    // steps of FC2 in two for a batch of 2, which costs 9% of the pass. As in the ViT engine, not on Ada.
    int cc_arch = 0;
    if (cudaDeviceProp card{}; cudaGetDeviceProperties(&card, 0) == cudaSuccess) cc_arch = card.major * 10 + card.minor;
    eng->ctx.autotune_default = eng->cfg.mode == MODE_AST && cc_arch >= 80 && (cc_arch < 89 || cc_arch >= 100);
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_audio_ext_cuda", src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_im2col             = gf("cnn_im2col_f32_to_f16");
    eng->fn_im2col_v4          = gf("cnn_im2col_vec4_f32_to_f16");
    eng->fn_bias_act_res       = gf("cnn_bias_act_res_f32");
    eng->fn_bias_act_res_v4    = gf("cnn_bias_act_res_vec4_f32");
    eng->fn_bias_act_res_flat4 = gf("cnn_bias_act_res_flat4_f32");
    eng->fn_f32_to_f16         = gf("cnn_f32_to_f16");
    eng->fn_gemv_f16        = gf("cnn_gemv_f16_f16");
    eng->fn_gemv_f32        = gf("cnn_gemv_f16_f32");
    eng->fn_ln              = gf("cnn_layernorm_f32");
    eng->fn_gap             = gf("cnn_global_avg_pool_f32");
    eng->fn_se_scale        = gf("cnn_se_scale_f32");
    eng->fn_conv1d          = gf("aud_conv1d_f32");
    eng->fn_pack_c1d        = gf("cnn_pack_conv1d_w_f32_to_f16");
    eng->fn_im2col1d_v4     = gf("cnn_im2col1d_vec4_f32_to_f16");
    eng->fn_asp             = gf("aud_asp_pool_f32");
    eng->fn_slice           = gf("aud_copy_slice_f32");
    eng->fn_bank            = gf("aud_bank_f32");
    eng->fn_input_compare   = gf("aud_input_compare");
    eng->fn_input_widen     = gf("aud_input_widen");
    eng->fn_ast_im2col      = gf("aud_ast_im2col_tf");
    eng->fn_ast_im2col_16   = gf("aud_ast_im2col_16x16_tf");
    eng->fn_ast_prep        = gf("aud_ast_prep_f32");
    eng->fn_ast_prep_ln_w1_768 = gf("aud_ast_prep_ln_w1_768_f16");
    eng->fn_ast_gather_cls2 = gf("aud_ast_gather_cls2_f32");
    eng->fn_qkv_attn_cls2   = gf("aud_qkv_attn_cls2_hd64_f16");
    eng->fn_qkv_attn_cls2_wide = gf("aud_qkv_attn_cls2_wide_hd64_f16");
    eng->fn_ast_pool        = gf("aud_ast_pool_f32_to_f16");
    eng->fn_ast_pool_out    = gf("aud_ast_pool_out_f32");
    eng->fn_ast_pool_ln     = gf("aud_ast_pool_ln_f32_to_f16");
    if (cuModuleGetFunction(&eng->fn_qkv_attn, eng->mod, "aud_qkv_attn_hd64_f16") != CUDA_SUCCESS) eng->fn_qkv_attn = nullptr;
    eng->fn_bias_gelu       = gf("aud_bias_gelu_f16");
    eng->fn_gelu_inplace    = gf("aud_gelu_inplace_f16");
    eng->fn_shifted_norm    = gf("aud_shifted_norm_f16");
    eng->fn_res_delta_ln    = gf("aud_res_delta_ln_f16");
    eng->fn_res_delta_ln_w1_768 = gf("aud_res_delta_ln_w1_768_f16");
    eng->fn_mg_emb          = gf("aud_mg_embed_step_f32");
    eng->fn_mg_emb_step     = gf("aud_mg_embed_step_ptr_f32");
    eng->fn_split_qkv       = gf("aud_split_qkv_cache_f16");
    eng->fn_split_qkv_step  = gf("aud_split_qkv_cache_step_f16");
    eng->fn_mha             = gf("aud_mha_f16");
    eng->fn_mha_decode      = gf("aud_mha_decode_f16");
    eng->fn_mg_argmax       = gf("aud_mg_argmax_f32");
    eng->fn_mg_argmax_step  = gf("aud_mg_argmax_step_f32");
    eng->fn_set_step        = gf("aud_set_step_i32");
    eng->fn_inc_step        = gf("aud_inc_step_i32");
    eng->fa2.load(eng->mod);

    const auto& c = eng->cfg;
    if (c.mode == MODE_ECAPA) {
        eng->stem_w = eng->off("stem.w"); eng->stem_b = eng->off("stem.b");
        if (eng->missing_key.empty()) eng->pack_conv1d_w16(eng->stem_w, c.channels, c.n_mels, 5);
        int c_sub = c.channels / std::max(c.scale, 1);
        eng->ecapa_blocks.resize(c.block_dils.size());
        for (size_t i = 0; i < c.block_dils.size(); ++i) {
            auto& b = eng->ecapa_blocks[i];
            b.dil = c.block_dils[i];
            std::string p = "B" + std::to_string(i) + ".";
            b.t1_w = eng->off(p + "t1.w"); b.t1_b = eng->off(p + "t1.b");
            for (int s = 0; s < c.scale - 1; ++s) {
                uint64_t rw = eng->off(p + "r" + std::to_string(s) + ".w");
                b.r2_w.push_back(rw);
                b.r2_b.push_back(eng->off(p + "r" + std::to_string(s) + ".b"));
                if (eng->missing_key.empty()) eng->pack_conv1d_w16(rw, c_sub, c_sub, 3);
            }
            b.t2_w = eng->off(p + "t2.w"); b.t2_b = eng->off(p + "t2.b");
            b.se1_w = eng->off(p + "se1.w"); b.se1_b = eng->off(p + "se1.b");
            b.se2_w = eng->off(p + "se2.w"); b.se2_b = eng->off(p + "se2.b");
        }
        eng->mfa_w = eng->off("mfa.w"); eng->mfa_b = eng->off("mfa.b");
        eng->asp1_w = eng->off("asp1.w"); eng->asp1_b = eng->off("asp1.b");
        eng->asp2_w = eng->off("asp2.w"); eng->asp2_b = eng->off("asp2.b");
        eng->fc_w = eng->off("fc.w"); eng->fc_b = eng->off("fc.b");
        if (eng->missing_key.empty() && tfcuda::synchronize(eng->ctx) != cudaSuccess) {
            g_last_error = "Failed to pre-pack ECAPA Conv1d weights";
            tf_audio_ext_destroy(eng);
            return nullptr;
        }
    } else if (c.mode == MODE_AST) {
        eng->patch_w = eng->off("patch.w"); eng->patch_b = eng->off("patch.b");
        eng->cls_tok = eng->off("cls_tok"); eng->dist_tok = eng->off("dist_tok");
        eng->pos_emb = eng->off("pos_emb");
        eng->fin_ln_w = eng->off("fin_ln.w"); eng->fin_ln_b = eng->off("fin_ln.b");
        eng->head_ln_w = eng->off_opt("head_ln.w"); eng->head_ln_b = eng->off_opt("head_ln.b");
        eng->head_w = eng->off_opt("head.w"); eng->head_b = eng->off_opt("head.b");
        eng->tf_layers.resize((size_t)c.num_layers);
        for (int i = 0; i < c.num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& lo = eng->tf_layers[i];
            lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = eng->off(p + "ln1.b");
            lo.qkv_w = eng->off(p + "qkv.w"); lo.qkv_b = eng->off(p + "qkv.b");
            lo.out_w = eng->off(p + "out.w"); lo.out_b = eng->off(p + "out.b");
            lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = eng->off(p + "ln2.b");
            lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = eng->off(p + "fc1.b");
            lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = eng->off(p + "fc2.b");
        }
    } else {
        eng->mg_emb = eng->off("mg.emb"); eng->mg_pos = eng->off("mg.pos");
        eng->fin_ln_w = eng->off("fin_ln.w"); eng->fin_ln_b = eng->off("fin_ln.b");
        eng->mg_heads = eng->off("mg.heads");
        eng->tf_layers.resize((size_t)c.num_layers);
        for (int i = 0; i < c.num_layers; ++i) {
            std::string p = "L" + std::to_string(i) + ".";
            auto& lo = eng->tf_layers[i];
            lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = eng->off(p + "ln1.b");
            lo.qkv_w = eng->off(p + "qkv.w"); lo.out_w = eng->off(p + "out.w");
            lo.ln_xa_w = eng->off(p + "lnxa.w"); lo.ln_xa_b = eng->off(p + "lnxa.b");
            lo.xa_q = eng->off(p + "xa.q"); lo.xa_k = eng->off(p + "xa.k");
            lo.xa_v = eng->off(p + "xa.v"); lo.xa_o = eng->off(p + "xa.o");
            lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = eng->off(p + "ln2.b");
            lo.fc1_w = eng->off(p + "fc1.w"); lo.fc2_w = eng->off(p + "fc2.w");
        }
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_audio_ext_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_audio_ext_ecapa(void* h, const float* mel, int B, int T, float* out, double* ms) {
    if (!h || !mel || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<AudioExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AudioExtCudaEngine*>(h)->forward_ecapa(mel, B, T, out, ms);
}

int tf_audio_ext_ast(void* h, const float* spec, int B, int H, int W, float* out, double* ms) {
    if (!h || !spec || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<AudioExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AudioExtCudaEngine*>(h)->forward_ast(spec, B, H, W, out, ms);
}

int tf_audio_ext_ast_device(void* h, const void* in_ptr, int B, int H, int W,
                            int in_is_f16, int transpose_tf, int out_mode, int out_is_f16,
                            void* out_main, void* out_pool, uint64_t caller_stream, double* ms) {
    if (!h || !in_ptr || !out_main) return -1;
    TFCUDA_GUARD_CALL(static_cast<AudioExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AudioExtCudaEngine*>(h)->forward_ast_device(
        in_ptr, B, H, W, in_is_f16, transpose_tf, out_mode, out_is_f16,
        out_main, out_pool, reinterpret_cast<cudaStream_t>(caller_stream), ms);
}

// The filter bank of the feature extractor: a window of 400 values and a matrix of [bands, 257] weights.
int tf_audio_ext_ast_set_bank(void* h, const float* window, const float* matrix, int bands, int frames, float mean, float divisor) {
    if (!h || !window || !matrix || bands <= 0 || frames <= 0 || !(divisor != 0.0f)) return -1;
    TFCUDA_GUARD_CALL(static_cast<AudioExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AudioExtCudaEngine*>(h)->set_bank(window, matrix, bands, frames, mean, divisor) ? 0 : -1;
}

int tf_audio_ext_ast_extract(void* h, const float* const* rows, const int64_t* sizes, int B, float* out, uint64_t caller_stream) {
    if (!h || !rows || !sizes || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<AudioExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AudioExtCudaEngine*>(h)->extract(rows, sizes, B, out, reinterpret_cast<cudaStream_t>(caller_stream));
}

int tf_audio_ext_musicgen(void* h, const int* init_codes, const float* ctx, int B, int S_ctx, int max_steps,
                          int* out_codes, double* ms) {
    if (!h || !init_codes || !ctx || !out_codes) return -1;
    TFCUDA_GUARD_CALL(static_cast<AudioExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AudioExtCudaEngine*>(h)->generate_musicgen(init_codes, ctx, B, S_ctx, max_steps, out_codes, ms);
}

} // extern "C"