// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Time-Series Foundation Engine (tf_ts_fm_engine.cpp)
// Covers Package 6:
//   - mode 0 (TIMESFM): Residual patch input MLP -> Causal RoPE GQA/MHA Transformer -> Residual horizon MLP
//   - mode 1 (KRONOS):  BSQ token embedding -> Causal RoPE GQA SwiGLU Transformer -> dual/single LM head
//   - mode 2 (TTM):     TinyTimeMixer pure MLP-Mixer (patch-mixing + feature-mixing + forecast head)
//   - mode 3 (PATCHTST_FM): Dynamic PatchTST (arbitrary patch/layers/heads, bidirectional Transformer + head)

#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct ClmNormParams { int M, D, is_rms, has_bias; float eps; };
struct ClmQkvRopeParams {
    int B, S, H, H_kv, Dh, max_steps, step_offset;
    int has_bias, has_qk_norm, has_rope, rotary_dim;
    float rope_theta, eps;
};
struct ClmAttnParams {
    int B, S_q, S_k, H, H_kv, Dh, kv_max_steps, step_offset, is_causal, window;
    float scale, softcap;
};
struct ClmResNormParams { int M, D, is_rms, has_bias, do_ln; float eps; };
struct ClmActParams     { int M, N, act_type, is_gated, has_bias; };
struct TsResActParams   { int M, N, act_type, has_bias; };
struct TsAddParams      { int M, N, has_bias; };
struct TsTransposeParams{ int B, R, C; };
struct TsEmbedParams    { int B, S, D, V; };

constexpr int MODE_TIMESFM  = 0;
constexpr int MODE_KRONOS   = 1;
constexpr int MODE_TTM      = 2;
constexpr int MODE_PATCHTST = 3;
constexpr int MODE_TTM_R2   = 4;

struct TtmR2LayerOffs {
    int S = 8, D = 192, mlp_s = 16, mlp_d = 384;
    uint64_t pm_ln_w = 0, pm_ln_b = 0, pm_fc1_w = 0, pm_fc1_b = 0, pm_fc2_w = 0, pm_fc2_b = 0;
    uint64_t pm_gate_w = 0, pm_gate_b = 0;
    uint64_t fm_ln_w = 0, fm_ln_b = 0, fm_fc1_w = 0, fm_fc1_b = 0, fm_fc2_w = 0, fm_fc2_b = 0;
    uint64_t fm_gate_w = 0, fm_gate_b = 0;
};

// The network as ts_ttm_whole reads it: the same fields in the same order as in tf_ts_fm_cuda.cuh.
constexpr int TTM_THREADS = 768, TTM_NARROW_THREADS = 384, TTM_MAX_LAYERS = 16, TTM_MAX_D = 384, TTM_MAX_S = 64, TTM_GAP = 5;
struct TtmHalfLayer {
    const void *fc1 = nullptr, *fc2 = nullptr, *gate = nullptr;
    const void *ln_w = nullptr, *ln_b = nullptr, *fc1_b = nullptr, *fc2_b = nullptr, *gate_b = nullptr;
};
struct TtmLayer {
    TtmHalfLayer patch, feature;
    const void* small = nullptr;
    int small_bytes = 0, S = 0, D = 0;
};
struct TtmNet {
    TtmLayer layers[TTM_MAX_LAYERS];
    const void *patch_w = nullptr, *adapter_w = nullptr;
    const void *patch_b = nullptr, *adapter_b = nullptr, *head_w = nullptr, *head_b = nullptr;
    int encoder_layers = 0, all_layers = 0, expansion = 0, gate_mode = 0;
    int context = 0, patches = 0, patch_length = 0, stride = 0, start = 0, D = 0, decoder_D = 0, horizon = 0;
    int x_at = 0, hidden_at = 0, y_at = 0, gate_at = 0, row_at = 0, part_at = 0;
    int board_size = 0;
    float eps = 0.0f, min_scale = 0.0f;
};

struct TsFmConfig {
    int mode = MODE_TIMESFM;
    int d_model = 512;
    int num_layers = 8;
    int num_heads = 8;
    int num_kv_heads = 8;
    int head_dim = 64;
    int mlp_dim = 2048;
    int is_rms = 1;
    int is_gated = 1;
    int act_type = 0; // 0=SiLU, 1=GELU, 2=GELU_tanh, 3=ReLU
    int has_bias = 0;
    int has_qk_norm = 0;
    int has_rope = 1;
    float rope_theta = 10000.0f;
    float ln_eps = 1e-6f;
    int is_causal = 1;
    // Patch / ResBlock / TTM / Kronos fields
    int in_dim = 64;
    int in_hidden_dim = 512;
    int out_hidden_dim = 512;
    int out_dim = 128;
    int out_dim_pad = 128;
    int vocab_size = 0;
    int num_patches = 64;     // for TTM
    int patch_mlp_dim = 128;  // for TTM patch-mixing
    int has_final_norm = 1;
    // TTM-R2 specific
    int context_length = 512;
    int patch_length = 64;
    int patch_stride = 64;
    int sequence_start = 0;
    int prediction_length = 96;
    int decoder_d_model = 128;
    int decoder_num_layers = 2;
    int adaptive_patching_levels = 3;
    int expansion_factor = 2;
    int gated_attn = 1;
    int gate_mode = 0; // 0=softmax, 1=sigmoid, 2=none
    int use_decoder = 1;
    int has_adapter = 1;
    float minimum_scale = 1e-5f;
};

struct BlockOffs {
    // Transformer block
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t qkv_w = 0, qkv_b = 0, q_nw = 0, k_nw = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
    // TTM patch-mixing weights
    uint64_t pm_ln_w = 0, pm_ln_b = 0;
    uint64_t pm_fc1_w = 0, pm_fc1_b = 0;
    uint64_t pm_fc2_w = 0, pm_fc2_b = 0;
};

static thread_local std::string g_last_error;

static bool parse_tsfm_json(
    const std::string& path, TsFmConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* c = root.get("config");
    const auto* t = root.get("tensors");
    if (!c || !t) { err = "Missing config/tensors"; return false; }
    cfg.mode           = c->get_int("mode", 0);
    cfg.d_model        = c->get_int("d_model", 512);
    cfg.num_layers     = c->get_int("num_layers", 8);
    cfg.num_heads      = c->get_int("num_heads", 8);
    cfg.num_kv_heads   = c->get_int("num_kv_heads", cfg.num_heads);
    cfg.head_dim       = c->get_int("head_dim", cfg.d_model / std::max(cfg.num_heads, 1));
    cfg.mlp_dim        = c->get_int("mlp_dim", cfg.d_model * 4);
    cfg.is_rms         = c->get_int("is_rms", 1);
    cfg.is_gated       = c->get_int("is_gated", 1);
    cfg.act_type       = c->get_int("act_type", 0);
    cfg.has_bias       = c->get_int("has_bias", 0);
    cfg.has_qk_norm    = c->get_int("has_qk_norm", 0);
    cfg.has_rope       = c->get_int("has_rope", 1);
    cfg.rope_theta     = c->get_float("rope_theta", 10000.0f);
    cfg.ln_eps         = c->get_float("ln_eps", 1e-6f);
    cfg.is_causal      = c->get_int("is_causal", 1);
    cfg.in_dim         = c->get_int("in_dim", 64);
    cfg.in_hidden_dim  = c->get_int("in_hidden_dim", cfg.d_model);
    cfg.out_hidden_dim = c->get_int("out_hidden_dim", cfg.d_model);
    cfg.out_dim        = c->get_int("out_dim", 128);
    cfg.out_dim_pad    = c->get_int("out_dim_pad", cfg.out_dim);
    cfg.vocab_size     = c->get_int("vocab_size", 0);
    cfg.num_patches    = c->get_int("num_patches", 64);
    cfg.patch_mlp_dim  = c->get_int("patch_mlp_dim", 128);
    cfg.has_final_norm = c->get_int("has_final_norm", 1);
    cfg.context_length = c->get_int("context_length", 512);
    cfg.patch_length   = c->get_int("patch_length", 64);
    cfg.patch_stride   = c->get_int("patch_stride", cfg.patch_length);
    cfg.sequence_start = c->get_int("sequence_start", 0);
    cfg.prediction_length = c->get_int("prediction_length", cfg.out_dim);
    cfg.decoder_d_model = c->get_int("decoder_d_model", cfg.d_model);
    cfg.decoder_num_layers = c->get_int("decoder_num_layers", 2);
    cfg.adaptive_patching_levels = c->get_int("adaptive_patching_levels", 3);
    cfg.expansion_factor = c->get_int("expansion_factor", 2);
    cfg.gated_attn     = c->get_int("gated_attn", 1);
    cfg.gate_mode      = c->get_int("gate_mode", 0);
    cfg.use_decoder    = c->get_int("use_decoder", 1);
    cfg.has_adapter    = c->get_int("has_adapter", cfg.decoder_d_model != cfg.d_model ? 1 : 0);
    cfg.minimum_scale  = c->get_float("minimum_scale", 1e-5f);
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    return true;
}

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

struct TsFmCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    TsFmConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    // Input / Output layer weights
    uint64_t tok_emb = 0;
    uint64_t in_h_w = 0, in_h_b = 0, in_o_w = 0, in_o_b = 0, in_r_w = 0, in_r_b = 0;
    uint64_t out_h_w = 0, out_h_b = 0, out_o_w = 0, out_o_b = 0, out_r_w = 0, out_r_b = 0;
    uint64_t final_ln_w = 0, final_ln_b = 0;
    uint64_t dec_adp_w = 0, dec_adp_b = 0;
    std::vector<BlockOffs> layers;
    std::vector<TtmR2LayerOffs> ttm_enc_layers;
    std::vector<TtmR2LayerOffs> ttm_dec_layers;

    // Kernels
    CUfunction fn_norm = nullptr, fn_qkv_rope = nullptr, fn_gqa_attn = nullptr;
    CUfunction fn_fa2_hd32 = nullptr, fn_fa2_hd64 = nullptr, fn_fa2_hd80 = nullptr, fn_fa2_hd128 = nullptr;
    CUfunction fn_res_norm = nullptr, fn_ffn_act = nullptr;
    CUfunction fn_bias_act = nullptr, fn_res_merge = nullptr, fn_f32_to_f16 = nullptr;
    CUfunction fn_tok_embed = nullptr, fn_transpose = nullptr, fn_add_bias_res = nullptr, fn_slice_bias = nullptr;
    CUfunction fn_ttm_scale_patch = nullptr, fn_ttm_ln = nullptr, fn_ttm_bias_gelu = nullptr;
    CUfunction fn_ttm_gate_add = nullptr, fn_ttm_unscale_out = nullptr, fn_copy_f32_out = nullptr;
    CUfunction fn_ttm_whole = nullptr;  // stays empty when the network does not fit it
    void* d_ttm_board = nullptr;        // where the blocks of a series exchange values, for one stream at a time
    size_t ttm_board_bytes = 0;
    bool ttm_board_taken = false;
    unsigned long long ttm_board_stream = 0;  // its id, which no other stream ever gets, as may happen to its address
    uint32_t ttm_exchanges = 0;
    std::mutex ttm_board_lock;
    void* d_ttm_weights = nullptr;      // weights of ts_ttm_whole, those of the products as sums of two FP16 numbers
    int ttm_shared_bytes = 0;  // without the part for sums, 16 bytes per thread
    bool ttm_two_per_sm = false;
    CUfunction fn_ttm_two = nullptr, fn_ttm_four = nullptr;  // blocks that compute two or four series together, or empty
    void* d_ttm_many = nullptr;  // their weights
    int ttm_two_bytes = 0, ttm_four_bytes = 0;  // their shared memory
    std::unordered_set<uint64_t> warmed_graphs;
    cudaStream_t last_exec_stream = nullptr;
    cudaEvent_t ev_in = nullptr, ev_out = nullptr;

    // Buffers
    int cap_B = 0, cap_S = 0, cap_ttm_bc = 0;
    void *d_in_f32 = nullptr, *d_in_f16 = nullptr, *d_in_ids = nullptr;
    void *d_res = nullptr, *d_xnorm = nullptr, *d_tmp_a = nullptr, *d_tmp_b = nullptr;
    void *d_qkv = nullptr, *d_attn = nullptr, *d_mlp_in = nullptr, *d_mlp_out = nullptr;
    void *d_k_cache = nullptr, *d_v_cache = nullptr;
    void *d_out_pad = nullptr, *d_out = nullptr;
    void *d_ttm_patches = nullptr, *d_ttm_loc = nullptr, *d_ttm_scale = nullptr;
    void *d_ttm_enc_out = nullptr, *d_ttm_a = nullptr, *d_ttm_b = nullptr, *d_ttm_head = nullptr;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                         out_f32 ? CUDA_R_32F : CUDA_R_16F, C, 1.0f, beta);
    }

    void gemm_f32(const void* A, const void* B, void* C, int M, int N, int K, float beta = 0.0f) {
        lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, K, CUDA_R_32F, A, CUDA_R_32F, B, CUDA_R_32F, C, 1.0f, beta);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    bool ensure_buffers(int B, int S) {
        if (B <= cap_B && S <= cap_S) return true;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        int nB = std::max(B, cap_B), nS = std::max(S, cap_S);
        size_t nM = (size_t)nB * nS;
        int D = cfg.d_model;
        int qkv_dim = (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim;
        int mlp_in_d = cfg.is_gated ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
        int max_mid = std::max({cfg.in_hidden_dim, cfg.out_hidden_dim, cfg.out_dim_pad, D, cfg.patch_mlp_dim, nS});

        free_dev(d_in_f32); free_dev(d_in_f16); free_dev(d_in_ids);
        free_dev(d_res); free_dev(d_xnorm); free_dev(d_tmp_a); free_dev(d_tmp_b);
        free_dev(d_qkv); free_dev(d_attn); free_dev(d_mlp_in); free_dev(d_mlp_out);
        free_dev(d_k_cache); free_dev(d_v_cache); free_dev(d_out_pad); free_dev(d_out);
        cap_B = 0; cap_S = 0;

        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        cm(&d_in_f32, nM * std::max(cfg.in_dim, 8) * 4);
        cm(&d_in_f16, nM * std::max(cfg.in_dim, 8) * 2);
        cm(&d_in_ids, nM * sizeof(int));
        cm(&d_res,    nM * D * 4);
        cm(&d_xnorm,  nM * std::max(D, nS) * 2);
        cm(&d_tmp_a,  nM * max_mid * 4);
        cm(&d_tmp_b,  nM * max_mid * 4);
        if (cfg.mode != MODE_TTM) {
            cm(&d_qkv,     nM * qkv_dim * 2);
            cm(&d_attn,    nM * cfg.num_heads * cfg.head_dim * 2);
            cm(&d_k_cache, (size_t)nB * cfg.num_kv_heads * nS * cfg.head_dim * 2);
            cm(&d_v_cache, (size_t)nB * cfg.num_kv_heads * nS * cfg.head_dim * 2);
        }
        cm(&d_mlp_in,  nM * std::max(mlp_in_d, cfg.patch_mlp_dim) * 2);
        cm(&d_mlp_out, nM * std::max(cfg.mlp_dim, nS) * 2);
        cm(&d_out_pad, nM * std::max(cfg.out_dim_pad, 8) * 4);
        cm(&d_out,     nM * std::max(cfg.out_dim, 8) * 4);
        if (!ok) return false;
        cap_B = nB; cap_S = nS;
        return true;
    }

    void run_transformer_stack(int B, int S) {
        int D = cfg.d_model, M = B * S;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;
        int qkv_dim = (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim;
        int q_dim = cfg.num_heads * cfg.head_dim;

        // Layer 0 input norm
        {
            const void* lw = wptr(layers[0].ln1_w);
            const void* lb = wptr(!cfg.is_rms ? layers[0].ln1_b : 0);
            int wf32 = 0;
            ClmNormParams np { M, D, cfg.is_rms, !cfg.is_rms, cfg.ln_eps };
            void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
            launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
        }

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lo = layers[l];
            gemm(d_xnorm, wptr(lo.qkv_w), d_qkv, M, qkv_dim, D, false);
            {
                const void* qb = wptr(cfg.has_bias ? lo.qkv_b : 0);
                const void* qn = wptr(cfg.has_qk_norm ? lo.q_nw : 0);
                const void* kn = wptr(cfg.has_qk_norm ? lo.k_nw : 0);
                ClmQkvRopeParams rp {
                    B, S, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, S, 0,
                    cfg.has_bias, cfg.has_qk_norm, cfg.has_rope, cfg.head_dim, cfg.rope_theta, cfg.ln_eps
                };
                void* args[] = { &d_qkv, &qb, &qn, &kn, &d_k_cache, &d_v_cache, &rp };
                launch(fn_qkv_rope, (uint32_t)M, (uint32_t)(cfg.num_heads + 2 * cfg.num_kv_heads), 1, 32, 1, 1, args);
            }
            {
                ClmAttnParams ap {
                    B, S, S, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, S, 0,
                    cfg.is_causal, 0, 1.0f / std::sqrt((float)cfg.head_dim), 0.0f
                };
                CUfunction fa = nullptr;
                if (S >= 8) {
                    if (cfg.head_dim == 64) fa = fn_fa2_hd64;
                    else if (cfg.head_dim == 80) fa = fn_fa2_hd80;
                    else if (cfg.head_dim == 128) fa = fn_fa2_hd128;
                    else if (cfg.head_dim == 32) fa = fn_fa2_hd32;
                }
                void* args[] = { &d_qkv, &d_k_cache, &d_v_cache, &d_attn, &ap };
                if (fa) {
                    launch(fa, (uint32_t)((S + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                } else {
                    launch(fn_gqa_attn, (uint32_t)S, (uint32_t)cfg.num_heads, (uint32_t)B, 32, 1, 1, args);
                }
            }
            gemm(d_attn, wptr(lo.out_w), d_res, M, D, q_dim, true, 1.0f);
            {
                const void* ob = wptr(cfg.has_bias ? lo.out_b : 0);
                const void* lw = wptr(lo.ln2_w);
                const void* lb = wptr(!cfg.is_rms ? lo.ln2_b : 0);
                ClmResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, cfg.ln_eps };
                void* args[] = { &d_res, &ob, &lw, &lb, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            int fc1_n = cfg.is_gated ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
            gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_n, D, false);
            {
                const void* fb1 = wptr(cfg.has_bias ? lo.fc1_b : 0);
                ClmActParams acp { M, cfg.mlp_dim, cfg.act_type, cfg.is_gated, cfg.has_bias };
                void* args[] = { &d_mlp_in, &fb1, &d_mlp_out, &acp };
                launch(fn_ffn_act, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), (uint32_t)std::min((M + 3) / 4, 65535), 1, 64, 4, 1, args);
            }
            gemm(d_mlp_out, wptr(lo.fc2_w), d_res, M, D, cfg.mlp_dim, true, 1.0f);
            bool has_next = (l + 1 < cfg.num_layers);
            {
                const void* fb2 = wptr(cfg.has_bias ? lo.fc2_b : 0);
                const void* lw = wptr(has_next ? layers[l + 1].ln1_w : (cfg.has_final_norm ? final_ln_w : 0));
                const void* lb = wptr(!cfg.is_rms ? (has_next ? layers[l + 1].ln1_b : (cfg.has_final_norm ? final_ln_b : 0)) : 0);
                int do_ln = (has_next || cfg.has_final_norm) ? 1 : 0;
                ClmResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, do_ln, cfg.ln_eps };
                void* args[] = { &d_res, &fb2, &lw, &lb, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
        }
    }

    void run_ttm_stack(int B, int S) {
        int D = cfg.d_model, M = B * S;
        uint32_t ln_tpg_d = (D >= 768) ? 256 : 128;
        uint32_t ln_tpg_s = (S >= 256) ? 256 : 64;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lo = layers[l];
            // 1. Patch-Mixing MLP across S: transpose [B, S, D] -> [B, D, S], LN(S), MLP(S -> M_p -> S), transpose back + res
            {
                TsTransposeParams tp { B, S, D };
                void* args[] = { &d_res, &d_tmp_a, &tp };
                launch(fn_transpose, (uint32_t)((D + 15) / 16), (uint32_t)((S + 15) / 16), (uint32_t)B, 16, 16, 1, args);
            }
            {
                const void* lw = wptr(lo.pm_ln_w);
                const void* lb = wptr(lo.pm_ln_b);
                int wf32 = 0;
                ClmNormParams np { B * D, S, 0, 1, cfg.ln_eps };
                void* args[] = { &d_tmp_a, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)(B * D), 1, 1, ln_tpg_s, 1, 1, args);
            }
            gemm(d_xnorm, wptr(lo.pm_fc1_w), d_mlp_in, B * D, cfg.patch_mlp_dim, S, false);
            {
                const void* fb = wptr(lo.pm_fc1_b);
                TsResActParams ap { B * D, cfg.patch_mlp_dim, cfg.act_type, 1 };
                void* args[] = { &d_mlp_in, &fb, &ap };
                launch(fn_bias_act, (uint32_t)((cfg.patch_mlp_dim / 4 + 63) / 64), (uint32_t)((B * D + 3) / 4), 1, 64, 4, 1, args);
            }
            gemm(d_mlp_in, wptr(lo.pm_fc2_w), d_tmp_b, B * D, S, cfg.patch_mlp_dim, true);
            {
                const void* fb2 = wptr(lo.pm_fc2_b);
                int m_bd = B * D, hb = 1, ar = 0;
                void* args[] = { &d_tmp_b, &d_tmp_b, &fb2, &m_bd, &S, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((S + 63) / 64), (uint32_t)((m_bd + 3) / 4), 1, 64, 4, 1, args);
            }
            {
                TsTransposeParams tp { B, D, S };
                void* args[] = { &d_tmp_b, &d_tmp_a, &tp };
                launch(fn_transpose, (uint32_t)((S + 15) / 16), (uint32_t)((D + 15) / 16), (uint32_t)B, 16, 16, 1, args);
            }
            {
                const void* zb = nullptr;
                int hb = 0, ar = 1;
                void* args[] = { &d_res, &d_tmp_a, &zb, &M, &D, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }

            // 2. Feature-Mixing MLP across D: LN(D) -> Linear(D -> mlp_dim) -> GELU -> Linear(mlp_dim -> D) + res
            {
                const void* lw = wptr(lo.ln2_w);
                const void* lb = wptr(lo.ln2_b);
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg_d, 1, 1, args);
            }
            gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, cfg.mlp_dim, D, false);
            {
                const void* fb1 = wptr(lo.fc1_b);
                TsResActParams ap { M, cfg.mlp_dim, cfg.act_type, 1 };
                void* args[] = { &d_mlp_in, &fb1, &ap };
                launch(fn_bias_act, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
            gemm(d_mlp_in, wptr(lo.fc2_w), d_res, M, D, cfg.mlp_dim, true, 1.0f);
            {
                const void* fb2 = wptr(lo.fc2_b);
                int hb = 1, ar = 0;
                void* args[] = { &d_res, &d_res, &fb2, &M, &D, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
        }
        if (cfg.has_final_norm) {
            const void* lw = wptr(final_ln_w);
            const void* lb = wptr(final_ln_b);
            int wf32 = 1;
            ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
            void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
            launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg_d, 1, 1, args);
        }
    }

    void run_forward_f32_body(int B, int S) {
        int M = B * S, D = cfg.d_model;
        int total_in = M * cfg.in_dim;
        {
            void* args[] = { &d_in_f32, &d_in_f16, &total_in };
            launch(fn_f32_to_f16, (uint32_t)((total_in + 255) / 256), 1, 1, 256, 1, 1, args);
        }

        if (cfg.mode == MODE_TIMESFM) {
            gemm(d_in_f16, wptr(in_h_w), d_tmp_a, M, cfg.in_hidden_dim, cfg.in_dim, false);
            {
                const void* b = wptr(in_h_b);
                TsResActParams ap { M, cfg.in_hidden_dim, 0, 1 };
                void* args[] = { &d_tmp_a, &b, &ap };
                launch(fn_bias_act, (uint32_t)((cfg.in_hidden_dim / 4 + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
            gemm(d_tmp_a, wptr(in_o_w), d_tmp_b, M, D, cfg.in_hidden_dim, true);
            gemm(d_in_f16, wptr(in_r_w), d_res, M, D, cfg.in_dim, true);
            {
                const void* ob = wptr(in_o_b);
                TsAddParams adp { M, D, 1 };
                void* args[] = { &d_tmp_b, &d_res, &ob, &d_res, &adp };
                launch(fn_res_merge, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
            run_transformer_stack(B, S);
            gemm(d_xnorm, wptr(out_h_w), d_tmp_a, M, cfg.out_hidden_dim, D, false);
            {
                const void* b = wptr(out_h_b);
                TsResActParams ap { M, cfg.out_hidden_dim, 0, 1 };
                void* args[] = { &d_tmp_a, &b, &ap };
                launch(fn_bias_act, (uint32_t)((cfg.out_hidden_dim / 4 + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
            gemm(d_tmp_a, wptr(out_o_w), d_tmp_b, M, cfg.out_dim_pad, cfg.out_hidden_dim, true);
            gemm(d_xnorm, wptr(out_r_w), d_out_pad, M, cfg.out_dim_pad, D, true);
            {
                const void* ob = wptr(out_o_b);
                TsAddParams adp { M, cfg.out_dim_pad, 1 };
                void* args[] = { &d_tmp_b, &d_out_pad, &ob, &d_out_pad, &adp };
                launch(fn_res_merge, (uint32_t)((cfg.out_dim_pad + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
            {
                const void* zb = nullptr;
                int hb = 0;
                void* args[] = { &d_out_pad, &zb, &d_out, &M, &cfg.out_dim, &cfg.out_dim_pad, &hb };
                launch(fn_slice_bias, (uint32_t)((cfg.out_dim + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
        } else {
            gemm(d_in_f16, wptr(in_o_w), d_res, M, D, cfg.in_dim, true);
            {
                const void* ib = wptr(in_o_b);
                int hb = 1, ar = 0;
                void* args[] = { &d_res, &d_res, &ib, &M, &D, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
            }
            if (cfg.mode == MODE_TTM) run_ttm_stack(B, S);
            else run_transformer_stack(B, S);
            gemm(d_xnorm, wptr(out_o_w), d_out_pad, B, cfg.out_dim_pad, S * D, true);
            {
                const void* ob = wptr(out_o_b);
                int hb = 1;
                void* args[] = { &d_out_pad, &ob, &d_out, &B, &cfg.out_dim, &cfg.out_dim_pad, &hb };
                launch(fn_slice_bias, (uint32_t)((cfg.out_dim + 63) / 64), (uint32_t)((B + 3) / 4), 1, 64, 4, 1, args);
            }
        }
    }

    int forward_f32(const float* in_ptr, int B, int S, float* out_ptr, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || S <= 0) { g_last_error = "ts_fm invalid B/S"; return -1; }
        if ((cfg.mode == MODE_TTM || cfg.mode == MODE_PATCHTST) && cfg.num_patches > 0 && S != cfg.num_patches) {
            g_last_error = "ts_fm sequence length S=" + std::to_string(S) + " does not match packed num_patches=" + std::to_string(cfg.num_patches);
            return -1;
        }
        if (!ensure_buffers(B, S)) { g_last_error = "ts_fm cudaMalloc OOM"; return -1; }
        int M = B * S;
        cudaMemcpyAsync(d_in_f32, in_ptr, (size_t)M * cfg.in_dim * sizeof(float), cudaMemcpyHostToDevice, ctx.stream);

        uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)S;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_forward_f32_body(B, S);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_forward_f32_body(B, S);
            } else {
                run_forward_f32_body(B, S);
            }
        } else {
            run_forward_f32_body(B, S);
            warmed_graphs.insert(gkey);
        }

        size_t out_els = (cfg.mode == MODE_TIMESFM) ? ((size_t)M * cfg.out_dim) : ((size_t)B * cfg.out_dim);
        cudaMemcpyAsync(out_ptr, d_out, out_els * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "ts_fm forward failed"; return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    void run_tokens_i32_body(int B, int S) {
        int M = B * S, D = cfg.d_model;
        {
            const void* te = wptr(tok_emb);
            TsEmbedParams ep { B, S, D, cfg.vocab_size };
            void* args[] = { &d_in_ids, &te, &d_res, &ep };
            launch(fn_tok_embed, (uint32_t)((D + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
        }
        run_transformer_stack(B, S);
        gemm(d_xnorm, wptr(out_o_w), d_out_pad, M, cfg.out_dim_pad, D, true);
        {
            const void* ob = wptr(out_o_b ? out_o_b : 0);
            int hb = out_o_b ? 1 : 0;
            void* args[] = { &d_out_pad, &ob, &d_out, &M, &cfg.out_dim, &cfg.out_dim_pad, &hb };
            launch(fn_slice_bias, (uint32_t)((cfg.out_dim + 63) / 64), (uint32_t)((M + 3) / 4), 1, 64, 4, 1, args);
        }
    }

    int forward_tokens_i32(const int* ids, int B, int S, float* out_ptr, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || S <= 0) { g_last_error = "ts_fm invalid B/S"; return -1; }
        if (!ensure_buffers(B, S)) { g_last_error = "ts_fm cudaMalloc OOM"; return -1; }
        int M = B * S;
        cudaMemcpyAsync(d_in_ids, ids, (size_t)M * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);

        uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)S;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_tokens_i32_body(B, S);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_tokens_i32_body(B, S);
            } else {
                run_tokens_i32_body(B, S);
            }
        } else {
            run_tokens_i32_body(B, S);
            warmed_graphs.insert(gkey);
        }

        cudaMemcpyAsync(out_ptr, d_out, (size_t)M * cfg.out_dim * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream);
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "ts_fm token forward failed"; return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    bool ensure_ttm_r2_buffers(int BC) {
        if (BC <= cap_ttm_bc) return true;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        int nBC = std::max(BC, cap_ttm_bc);
        int max_d = std::max(cfg.d_model, cfg.decoder_d_model);
        int exp_f = std::max(cfg.expansion_factor, 2);
        size_t base_els = (size_t)nBC * cfg.num_patches * max_d;
        free_dev(d_ttm_patches); free_dev(d_ttm_loc); free_dev(d_ttm_scale);
        free_dev(d_res); free_dev(d_ttm_enc_out); free_dev(d_ttm_a); free_dev(d_ttm_b);
        free_dev(d_ttm_head);
        cap_ttm_bc = 0;

        bool ok = true;
        auto cm = [&](void** p, size_t sz) {
            if (!ok) return;
            if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; ok = false; }
        };
        size_t patch_els = (size_t)nBC * cfg.num_patches * cfg.patch_length;
        cm(&d_ttm_patches, patch_els * 4);
        cm(&d_ttm_loc,     (size_t)nBC * 4);
        cm(&d_ttm_scale,   (size_t)nBC * 4);
        cm(&d_res,         base_els * 4);
        cm(&d_ttm_enc_out, (size_t)nBC * cfg.num_patches * cfg.d_model * 4);
        cm(&d_ttm_a,       base_els * exp_f * 4);
        cm(&d_ttm_b,       base_els * exp_f * 4);
        cm(&d_ttm_head,    (size_t)nBC * cfg.prediction_length * 4);
        if (!ok) return false;
        cap_ttm_bc = nBC;
        return true;
    }

    void run_ttm_r2_mixer_layer(const TtmR2LayerOffs& lo, int BC) {
        int S = lo.S, D = lo.D, mlp_s = lo.mlp_s, mlp_d = lo.mlp_d;
        uint32_t gy = (uint32_t)std::min(BC, 65535);
        int gm = cfg.gated_attn ? cfg.gate_mode : 2;
        if (S > 1) {
            int M_pm = BC * D;
            int dt1 = 1;
            const void *lw = wptr(lo.pm_ln_w), *lb = wptr(lo.pm_ln_b);
            void* la[] = { &d_res, &lw, &lb, &d_ttm_a, &BC, &S, &D, &cfg.ln_eps, &dt1 };
            launch(fn_ttm_ln, (uint32_t)S, gy, 1, 64, 1, 1, la);

            gemm_f32(d_ttm_a, wptr(lo.pm_fc1_w), d_ttm_b, M_pm, mlp_s, S);
            {
                const void* b1 = wptr(lo.pm_fc1_b);
                void* ga[] = { &d_ttm_b, &b1, &M_pm, &mlp_s };
                launch(fn_ttm_bias_gelu, (uint32_t)((mlp_s + 31) / 32), (uint32_t)std::min((M_pm + 7) / 8, 65535), 1, 32, 8, 1, ga);
            }
            gemm_f32(d_ttm_b, wptr(lo.pm_fc2_w), d_ttm_a, M_pm, S, mlp_s);
            {
                const void* b2 = wptr(lo.pm_fc2_b);
                int hb = 1, ar = 0;
                void* ba[] = { &d_ttm_a, &d_ttm_a, &b2, &M_pm, &S, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((S + 31) / 32), (uint32_t)std::min((M_pm + 7) / 8, 65535), 1, 32, 8, 1, ba);
            }
            const void* gb = cfg.gated_attn ? wptr(lo.pm_gate_b) : nullptr;
            void* gptr = cfg.gated_attn ? d_ttm_b : nullptr;
            if (cfg.gated_attn) gemm_f32(d_ttm_a, wptr(lo.pm_gate_w), d_ttm_b, M_pm, S, S);
            void* gaa[] = { &d_ttm_a, &gptr, &gb, &d_res, &BC, &D, &S, &dt1, &gm };
            launch(fn_ttm_gate_add, (uint32_t)D, gy, 1, 64, 1, 1, gaa);
        }
        {
            int M_fm = BC * S;
            int dt0 = 0;
            const void *lw = wptr(lo.fm_ln_w), *lb = wptr(lo.fm_ln_b);
            void* la[] = { &d_res, &lw, &lb, &d_ttm_a, &BC, &S, &D, &cfg.ln_eps, &dt0 };
            launch(fn_ttm_ln, (uint32_t)S, gy, 1, 64, 1, 1, la);

            gemm_f32(d_ttm_a, wptr(lo.fm_fc1_w), d_ttm_b, M_fm, mlp_d, D);
            {
                const void* b1 = wptr(lo.fm_fc1_b);
                void* ga[] = { &d_ttm_b, &b1, &M_fm, &mlp_d };
                launch(fn_ttm_bias_gelu, (uint32_t)((mlp_d + 31) / 32), (uint32_t)std::min((M_fm + 7) / 8, 65535), 1, 32, 8, 1, ga);
            }
            gemm_f32(d_ttm_b, wptr(lo.fm_fc2_w), d_ttm_a, M_fm, D, mlp_d);
            {
                const void* b2 = wptr(lo.fm_fc2_b);
                int hb = 1, ar = 0;
                void* ba[] = { &d_ttm_a, &d_ttm_a, &b2, &M_fm, &D, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((D + 31) / 32), (uint32_t)std::min((M_fm + 7) / 8, 65535), 1, 32, 8, 1, ba);
            }
            const void* gb = cfg.gated_attn ? wptr(lo.fm_gate_b) : nullptr;
            void* gptr = cfg.gated_attn ? d_ttm_b : nullptr;
            if (cfg.gated_attn) gemm_f32(d_ttm_a, wptr(lo.fm_gate_w), d_ttm_b, M_fm, D, D);
            void* gaa[] = { &d_ttm_a, &gptr, &gb, &d_res, &BC, &S, &D, &dt0, &gm };
            launch(fn_ttm_gate_add, (uint32_t)S, gy, 1, 64, 1, 1, gaa);
        }
    }

    void run_ttm_r2_graph_body(int BC) {
        int M_p = BC * cfg.num_patches;
        // 1. Patcher: [BC*N_p, P] -> [BC*N_p, d_model]
        gemm_f32(d_ttm_patches, wptr(in_o_w), d_res, M_p, cfg.d_model, cfg.patch_length);
        {
            const void* ib = wptr(in_o_b);
            int hb = 1, ar = 0;
            void* ba[] = { &d_res, &d_res, &ib, &M_p, &cfg.d_model, &hb, &ar };
            launch(fn_add_bias_res, (uint32_t)((cfg.d_model + 31) / 32), (uint32_t)std::min((M_p + 7) / 8, 65535), 1, 32, 8, 1, ba);
        }
        // 2. Multi-resolution adaptive-patching encoder layers
        for (const auto& lo : ttm_enc_layers) run_ttm_r2_mixer_layer(lo, BC);
        cudaMemcpyAsync(d_ttm_enc_out, d_res, (size_t)M_p * cfg.d_model * 4, cudaMemcpyDeviceToDevice, ctx.stream);

        // 3. Decoder (optional adapter + mixer layers)
        int head_d = cfg.d_model;
        if (cfg.use_decoder) {
            head_d = cfg.decoder_d_model;
            if (cfg.has_adapter) {
                gemm_f32(d_ttm_enc_out, wptr(dec_adp_w), d_res, M_p, cfg.decoder_d_model, cfg.d_model);
                const void* ab = wptr(dec_adp_b);
                int hb = 1, ar = 0;
                void* ba[] = { &d_res, &d_res, &ab, &M_p, &cfg.decoder_d_model, &hb, &ar };
                launch(fn_add_bias_res, (uint32_t)((cfg.decoder_d_model + 31) / 32), (uint32_t)std::min((M_p + 7) / 8, 65535), 1, 32, 8, 1, ba);
            }
            for (const auto& lo : ttm_dec_layers) run_ttm_r2_mixer_layer(lo, BC);
        }
        // 4. Head linear: [BC, N_p * head_d] -> [BC, pred_len]
        int flat_d = cfg.num_patches * head_d;
        gemm_f32(d_res, wptr(out_o_w), d_ttm_head, BC, cfg.prediction_length, flat_d);
        {
            const void* ob = wptr(out_o_b);
            int hb = 1, ar = 0;
            void* ba[] = { &d_ttm_head, &d_ttm_head, &ob, &BC, &cfg.prediction_length, &hb, &ar };
            launch(fn_add_bias_res, (uint32_t)((cfg.prediction_length + 31) / 32), (uint32_t)std::min((BC + 7) / 8, 65535), 1, 32, 8, 1, ba);
        }
    }

    // Prepares ts_ttm_whole. Leaves it off for networks that it cannot hold or whose values could leave the range of FP16.
    bool prepare_ttm_whole() {
        const std::vector<TtmR2LayerOffs>* stacks[2] = { &ttm_enc_layers, &ttm_dec_layers };
        TtmNet net;
        net.encoder_layers = (int)ttm_enc_layers.size();
        net.all_layers = net.encoder_layers + (int)ttm_dec_layers.size();
        net.expansion = cfg.expansion_factor;
        net.gate_mode = cfg.gated_attn ? cfg.gate_mode : 2;
        net.context = cfg.context_length; net.patches = cfg.num_patches; net.patch_length = cfg.patch_length;
        net.stride = cfg.patch_stride; net.start = cfg.sequence_start; net.D = cfg.d_model;
        net.decoder_D = cfg.use_decoder ? cfg.decoder_d_model : cfg.d_model;
        net.horizon = cfg.prediction_length; net.eps = cfg.ln_eps; net.min_scale = cfg.minimum_scale;
        // Without tensor cores the split products cost more than the graph.
        if (ctx.sm_arch < 75 || net.all_layers > TTM_MAX_LAYERS || cfg.patch_length % 4 || cfg.patch_length > TTM_MAX_D || net.patches > TTM_MAX_S || net.D % 4 || net.decoder_D % 4) return true;

        std::vector<float> host(weights.size_bytes / sizeof(float));
        if (cudaMemcpy(host.data(), weights.d_ptr, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        auto norm = [&](uint64_t at, int n) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += (double)host[at / 4 + i] * host[at / 4 + i];
            return std::sqrt(sum);
        };
        auto largest = [&](uint64_t at, int n) {
            double top = 0.0;
            for (int i = 0; i < n; ++i) top = std::max(top, std::fabs((double)host[at / 4 + i]));
            return top;
        };

        const auto up = [](int n, int to) { return (n + to - 1) / to * to; };
        // The kernel brings all small weights of a layer into L1 together, so they come first, layer by layer.
        size_t bytes = 0;
        int x_bytes = 0, hidden_bytes = 0, most_rows = net.patches;
        struct Matrix { const float* from; const void** to; int N, K; size_t at; };
        struct Vector { const float* from; const void** to; int N; size_t at; };
        std::vector<Matrix> matrices, large;
        std::vector<Vector> vectors;
        std::vector<std::vector<float>> folded;
        auto place = [&](Matrix m) { m.at = bytes; bytes += (size_t)up(m.N, 16) * up(m.K, 16) * 3; matrices.push_back(m); };
        auto add = [&](uint64_t from, const void** to, int n) {
            vectors.push_back({ &host[from / 4], to, n, bytes });
            bytes += up(n, 16) * 4;
        };
        // rows of width N go through the products. What one of them can hold is bounded by the norms of the weights.
        auto half = [&](TtmHalfLayer& h, uint64_t ln_w, uint64_t ln_b, uint64_t fc1_w, uint64_t fc1_b, uint64_t fc2_w, uint64_t fc2_b,
                        uint64_t gate_w, uint64_t gate_b, bool patch, int rows, int N, int D) {
            const int H = N * cfg.expansion_factor;
            const Matrix up_to_hidden = { &host[fc1_w / 4], &h.fc1, H, N, 0 }, back = { &host[fc2_w / 4], &h.fc2, N, H, 0 };
            double top_gate = 0.0;
            const auto put = [&](const Matrix& matrix) { if (patch) place(matrix); else large.push_back(matrix); };
            put(up_to_hidden); put(back);
            add(ln_w, &h.ln_w, D); add(ln_b, &h.ln_b, D); add(fc1_b, &h.fc1_b, H); add(fc2_b, &h.fc2_b, N);
            if (cfg.gated_attn) {  // logits = gate (fc2 hidden + fc2_b) + gate_b
                const float* g = &host[gate_w / 4];
                folded.emplace_back((size_t)N * H + N);
                std::vector<float>& to = folded.back();
                std::vector<double> row(H);
                for (int n = 0; n < N; ++n) {
                    double sum = host[gate_b / 4 + n];
                    std::fill(row.begin(), row.end(), 0.0);
                    for (int i = 0; i < N; ++i) {
                        const double factor = g[n * N + i];
                        const float* from = back.from + (size_t)i * H;
                        for (int k = 0; k < H; ++k) row[k] += factor * from[k];
                        sum += factor * host[fc2_b / 4 + i];
                    }
                    for (int k = 0; k < H; ++k) {
                        to[(size_t)n * H + k] = (float)row[k];
                        top_gate = std::max(top_gate, std::fabs(row[k]));
                    }
                    to[(size_t)N * H + n] = (float)sum;
                }
                put({ to.data(), &h.gate, N, H, 0 });
                vectors.push_back({ to.data() + (size_t)N * H, &h.gate_b, N, bytes });
                bytes += up(N, 16) * 4;
            }
            if (!patch) x_bytes = std::max(x_bytes, up(rows, 8) * up(N, 16) * 4);
            hidden_bytes = std::max(hidden_bytes, up(rows, 8) * up(H, 16) * 4);
            const double value = std::sqrt((double)D) * largest(ln_w, D) + largest(ln_b, D);
            const double in = patch ? std::sqrt((double)N) * value : std::sqrt((double)D) * largest(ln_w, D) + norm(ln_b, D);
            const double mid = norm(fc1_w, H * N) * in + norm(fc1_b, H);
            const double out = norm(fc2_w, H * N) * mid + norm(fc2_b, N);
            return std::max({ value, mid, out, largest(fc1_w, H * N), largest(fc2_w, H * N), top_gate }) < 60000.0;
        };
        int l = 0;
        std::vector<size_t> starts;
        for (const auto* stack : stacks) for (const auto& lo : *stack) {
            TtmLayer& to = net.layers[l++];
            to.S = lo.S; to.D = lo.D;
            most_rows = std::max(most_rows, lo.S);
            if (lo.S > TTM_MAX_S || lo.D > TTM_MAX_D || lo.S * lo.D > net.patches * std::max(net.D, net.decoder_D)) return true;
            const size_t from = bytes = (bytes + 127) / 128 * 128;
            starts.push_back(from);
            if (lo.S > 1 && !half(to.patch, lo.pm_ln_w, lo.pm_ln_b, lo.pm_fc1_w, lo.pm_fc1_b, lo.pm_fc2_w, lo.pm_fc2_b,
                                  lo.pm_gate_w, lo.pm_gate_b, true, lo.D, lo.S, lo.D)) return true;
            if (!half(to.feature, lo.fm_ln_w, lo.fm_ln_b, lo.fm_fc1_w, lo.fm_fc1_b, lo.fm_fc2_w, lo.fm_fc2_b,
                      lo.fm_gate_w, lo.fm_gate_b, false, lo.S, lo.D, lo.D)) return true;
            to.small_bytes = (int)(bytes - from);
        }
        if (largest(in_o_w, net.D * net.patch_length) > 60000.0) return true;
        for (const Matrix& m : large) place(m);
        place({ &host[in_o_w / 4], &net.patch_w, net.D, net.patch_length, 0 });
        if (cfg.use_decoder && cfg.has_adapter) {
            if (largest(dec_adp_w, net.decoder_D * net.D) > 60000.0) return true;
            place({ &host[dec_adp_w / 4], &net.adapter_w, net.decoder_D, net.D, 0 });
        }
        x_bytes = std::max(x_bytes, up(net.patches, 8) * up(std::max(net.patch_length, net.D), 16) * 4);
        // The residual, a mixer's values and their logits: rows with TTM_GAP unused values after each
        int values = net.patches * (std::max({ net.D, net.decoder_D, net.patch_length }) + TTM_GAP);
        for (int i = 0; i < net.all_layers; ++i) values = std::max(values, net.layers[i].S * (net.layers[i].D + TTM_GAP));
        const int y_bytes = up(values * 4, 16);
        net.x_at = y_bytes;
        net.hidden_at = net.x_at + x_bytes;
        net.y_at = net.hidden_at + hidden_bytes;
        net.gate_at = net.y_at + y_bytes;
        net.row_at = net.gate_at + y_bytes;
        net.part_at = net.row_at + up(most_rows * 8, 16);
        ttm_shared_bytes = net.part_at;
        for (int i = 0; i < net.all_layers; ++i) net.board_size = std::max(net.board_size, up(net.layers[i].S, 8) * up(net.layers[i].D, 16) * 2);

        CUfunction whole = tfcuda::get_kernel(ctx, mod, "ts_ttm_whole"), split = tfcuda::get_kernel(ctx, mod, "ts_ttm_split");
        CUdeviceptr constants = 0;
        size_t constant_bytes = 0;
        int fixed = 0;
        if (!whole || !split || cuModuleGetGlobal(&constants, &constant_bytes, mod, "ts_ttm_net") != CUDA_SUCCESS
            || constant_bytes != sizeof(net) || cuFuncGetAttribute(&fixed, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, whole) != CUDA_SUCCESS) return false;
        if (fixed + ttm_shared_bytes + TTM_THREADS * 16 > ctx.max_smem_optin) return true;
        if (!tfcuda::set_kernel_max_smem(ctx, whole, ttm_shared_bytes + TTM_THREADS * 16)) return false;
        ttm_two_per_sm = 2 * (fixed + ttm_shared_bytes + TTM_NARROW_THREADS * 16) <= ctx.max_smem_optin;
        if (cudaMalloc(&d_ttm_weights, bytes) != cudaSuccess || cudaMemsetAsync(d_ttm_weights, 0, bytes, ctx.stream) != cudaSuccess) return false;
        uint8_t* const to = static_cast<uint8_t*>(d_ttm_weights);
        size_t largest_matrix = 0;
        for (const Matrix& m : matrices) largest_matrix = std::max(largest_matrix, (size_t)m.N * m.K);
        void* d_plain = nullptr;
        if (cudaMalloc(&d_plain, largest_matrix * 4) != cudaSuccess) return false;
        bool ok = true;
        for (Matrix& m : matrices) {
            void* at = to + m.at;
            *m.to = at;
            void* a[] = { &d_plain, &at, &m.N, &m.K };
            ok = ok && cudaMemcpyAsync(d_plain, m.from, (size_t)m.N * m.K * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess
                && tfcuda::launch_kernel(ctx, split, (unsigned)((m.N * m.K + 255) / 256), 1, 1, 256, 1, 1, 0, a) && tfcuda::synchronize(ctx) == cudaSuccess;
        }
        for (const Vector& v : vectors) {
            *v.to = to + v.at;
            ok = ok && cudaMemcpyAsync(to + v.at, v.from, (size_t)v.N * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        }
        cudaFree(d_plain);
        if (!ok) return false;
        // The two blocks of a series exchange values here, two exchanges in turn. The number of an exchange is
        // never zero, so an empty board has none.
        int cooperative = 0;
        ttm_board_bytes = (size_t)(ctx.sm_count / 4) * 4 * net.board_size * 8;
        if (cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id) == cudaSuccess && cooperative && ttm_board_bytes) {
            if (cudaMalloc(&d_ttm_board, ttm_board_bytes) != cudaSuccess) d_ttm_board = nullptr;
            else if (cudaMemsetAsync(d_ttm_board, 0, ttm_board_bytes, ctx.stream) != cudaSuccess) return false;
        }
        for (int i = 0; i < net.all_layers; ++i) net.layers[i].small = to + starts[i];
        net.patch_b = wptr(in_o_b);
        net.head_w = wptr(out_o_w); net.head_b = wptr(out_o_b);
        if (cfg.use_decoder && cfg.has_adapter) net.adapter_b = wptr(dec_adp_b);
        if (cuMemcpyHtoD(constants, &net, sizeof(net)) != CUDA_SUCCESS || tfcuda::synchronize(ctx) != cudaSuccess) return false;
        fn_ttm_whole = whole;
        return true;
    }

    // The sizes for ts_ttm_two and ts_ttm_four as a head for the source, or nothing for a network of another shape.
    std::string ttm_many_sizes() const {
        const int D = cfg.d_model, E = cfg.decoder_d_model, warps = TTM_NARROW_THREADS / 32, outs = (cfg.prediction_length + 15) / 16;
        const int layers = std::max(cfg.adaptive_patching_levels, 1) * cfg.num_layers;
        if (cfg.mode != MODE_TTM_R2 || ctx.sm_arch < 75 || D != warps * 16 || E % 16 || E > D || !cfg.use_decoder || !cfg.has_adapter ||
            !cfg.gated_attn || cfg.gate_mode != 0 || cfg.num_patches != 8 || cfg.expansion_factor != 2 || cfg.adaptive_patching_levels > 3 ||
            cfg.patch_length % 16 || cfg.patch_length > D || cfg.context_length % 64 || cfg.context_length > 1024 ||
            cfg.sequence_start + 7 * cfg.patch_stride + cfg.patch_length > cfg.context_length || warps % outs || E / 2 % (warps / outs)) return "";
        std::string head;
        const auto define = [&](const char* name, int value) { head += "#define TTS_" + std::string(name) + " " + std::to_string(value) + "\n"; };
        define("D", D); define("DEC", E); define("LEN", cfg.patch_length); define("STRIDE", cfg.patch_stride); define("START", cfg.sequence_start);
        define("L", cfg.context_length); define("OUT", cfg.prediction_length); define("LAYERS", layers + cfg.decoder_num_layers); define("ENCODER", layers);
        return head;
    }

    // Prepares ts_ttm_two and ts_ttm_four. Leaves them off for networks whose values could leave the range of FP16.
    bool prepare_ttm_many() {
        if (!fn_ttm_whole || ttm_many_sizes().empty()) return true;
        std::vector<float> host(weights.size_bytes / sizeof(float));
        if (cudaMemcpy(host.data(), weights.d_ptr, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        struct Matrix { std::vector<float> values; int N, K; size_t at; };
        struct Vector { std::vector<float> values; size_t at; };
        std::vector<Matrix> matrices;
        std::vector<Vector> vectors;
        std::vector<uint64_t> table, places;  // the fields of TtsNet, and which of them are offsets
        size_t bytes = 0;
        double largest = 0.0;
        const auto matrix = [&](std::vector<float> values, int N, int K) {
            for (float v : values) largest = std::max(largest, std::fabs((double)v));
            places.push_back(table.size()); table.push_back(bytes);
            matrices.push_back({ std::move(values), N, K, bytes });
            bytes += (size_t)((N + 15) / 16) * ((K + 15) / 16) * 768;
        };
        const auto vector = [&](std::vector<float> values) {
            places.push_back(table.size()); table.push_back(bytes);
            values.resize((values.size() + 15) / 16 * 16, 0.0f);
            vectors.push_back({ std::move(values), bytes });
            bytes += vectors.back().values.size() * 4;
        };
        const auto read = [&](uint64_t from, int n) { return std::vector<float>(host.begin() + from / 4, host.begin() + from / 4 + n); };
        const auto norm = [](const std::vector<float>& v) { double sum = 0.0; for (float x : v) sum += (double)x * x; return std::sqrt(sum); };
        // left [N, H] times right [H, K]
        const auto times = [](const std::vector<float>& left, const std::vector<float>& right, int N, int H, int K) {
            std::vector<float> out((size_t)N * K);
            std::vector<double> row(K);
            for (int n = 0; n < N; ++n) {
                std::fill(row.begin(), row.end(), 0.0);
                for (int h = 0; h < H; ++h) for (int k = 0; k < K; ++k) row[k] += (double)left[(size_t)n * H + h] * right[(size_t)h * K + k];
                for (int k = 0; k < K; ++k) out[(size_t)n * K + k] = (float)row[k];
            }
            return out;
        };
        const auto plus = [](std::vector<float> a, const std::vector<float>& b) { for (size_t i = 0; i < a.size(); ++i) a[i] += b[i]; return a; };

        // How long a patch of the residual can get
        double length = norm(read(in_o_w, cfg.d_model * cfg.patch_length)) * std::sqrt((double)cfg.context_length) + norm(read(in_o_b, cfg.d_model));
        double encoded = 0.0;
        const std::vector<TtmR2LayerOffs>* stacks[2] = { &ttm_enc_layers, &ttm_dec_layers };
        for (const auto* stack : stacks) {
            for (const TtmR2LayerOffs& lo : *stack) {
                const int S = lo.S, D = lo.D, Q = S / 8;
                if (S != 8 * Q || (Q != 1 && Q != 2 && Q != 4) || D % 16) return true;
                // Over the rows. The kernel numbers row q of patch p as 8 q + p.
                const auto place = [&](int row) { return row % Q * 8 + row / Q; };
                std::vector<float> fc1 = read(lo.pm_fc1_w, 2 * S * S), fc2 = read(lo.pm_fc2_w, 2 * S * S), gate = read(lo.pm_gate_w, S * S);
                std::vector<float> fc1_b = read(lo.pm_fc1_b, 2 * S), fc2_b = read(lo.pm_fc2_b, S), gate_b = read(lo.pm_gate_b, S);
                const std::vector<float> ln_w = read(lo.pm_ln_w, D), ln_b = read(lo.pm_ln_b, D);
                std::vector<float> folded = times(gate, fc2, S, S, 2 * S), folded_b = plus(times(gate, fc2_b, S, S, 1), gate_b);
                std::vector<float> up(fc1.size()), down(fc2.size()), logits(fc2.size()), down_b(S), logits_b(S);
                for (int s = 0; s < S; ++s) {
                    for (int h = 0; h < 2 * S; ++h) {
                        up[(size_t)h * S + place(s)] = fc1[(size_t)h * S + s];
                        down[(size_t)place(s) * 2 * S + h] = fc2[(size_t)s * 2 * S + h];
                        logits[(size_t)place(s) * 2 * S + h] = folded[(size_t)s * 2 * S + h];
                    }
                    down_b[place(s)] = fc2_b[s]; logits_b[place(s)] = folded_b[s];
                }
                double top_w = 0.0, top_b = 0.0;
                for (int d = 0; d < D; ++d) { top_w = std::max(top_w, std::fabs((double)ln_w[d])); top_b = std::max(top_b, std::fabs((double)ln_b[d])); }
                length += std::sqrt((double)D * Q) * (norm(fc2) * (norm(fc1) * std::sqrt((double)S) * (std::sqrt((double)D) * top_w + top_b) + norm(fc1_b)) + norm(fc2_b));
                matrix(up, 2 * S, S); matrix(down, S, 2 * S); matrix(logits, S, 2 * S);
                // Over the features, with the factors and offsets of the normalization in the first product
                fc1 = read(lo.fm_fc1_w, 2 * D * D); fc2 = read(lo.fm_fc2_w, 2 * D * D); gate = read(lo.fm_gate_w, D * D);
                fc1_b = read(lo.fm_fc1_b, 2 * D); fc2_b = read(lo.fm_fc2_b, D); gate_b = read(lo.fm_gate_b, D);
                const std::vector<float> scale = read(lo.fm_ln_w, D), offset = read(lo.fm_ln_b, D);
                fc1_b = plus(times(fc1, offset, 2 * D, D, 1), fc1_b);
                for (int h = 0; h < 2 * D; ++h) for (int d = 0; d < D; ++d) fc1[(size_t)h * D + d] *= scale[d];
                length += std::sqrt((double)Q) * (norm(fc2) * (norm(fc1) * std::sqrt((double)D) + norm(fc1_b)) + norm(fc2_b));
                matrix(fc1, 2 * D, D); matrix(fc2, D, 2 * D); matrix(times(gate, fc2, D, D, 2 * D), D, 2 * D);
                vector(ln_w); vector(ln_b); vector(read(lo.pm_fc1_b, 2 * S)); vector(down_b); vector(logits_b);
                vector(fc1_b); vector(fc2_b); vector(plus(times(gate, fc2_b, D, D, 1), gate_b));
                table.push_back((uint64_t)Q); table.push_back((uint64_t)(D / 16));
            }
            if (stack == stacks[0]) {
                encoded = length;
                length = length * norm(read(dec_adp_w, cfg.decoder_d_model * cfg.d_model)) + norm(read(dec_adp_b, cfg.decoder_d_model));
            }
        }
        matrix(read(in_o_w, cfg.d_model * cfg.patch_length), cfg.d_model, cfg.patch_length);
        matrix(read(dec_adp_w, cfg.decoder_d_model * cfg.d_model), cfg.decoder_d_model, cfg.d_model);
        matrix(read(out_o_w, cfg.prediction_length * 8 * cfg.decoder_d_model), cfg.prediction_length, 8 * cfg.decoder_d_model);
        vector(read(in_o_b, cfg.d_model)); vector(read(dec_adp_b, cfg.decoder_d_model)); vector(read(out_o_b, cfg.prediction_length));
        // Powers of two that bring the residual into the range of FP16
        const auto unit = [](double top) { float u = 1.0f; while (top * u > 60000.0) u *= 0.5f; return u; };
        const float numbers[4] = { cfg.ln_eps, cfg.minimum_scale, unit(encoded), unit(length) };
        if (!(largest < 60000.0) || !(numbers[2] > 1e-4f) || !(numbers[3] > 1e-4f)) return true;
        table.resize(table.size() + 2);
        std::memcpy(&table[table.size() - 2], numbers, sizeof(numbers));

        CUfunction two = tfcuda::get_kernel(ctx, mod, "ts_ttm_two"), four = tfcuda::get_kernel(ctx, mod, "ts_ttm_four"), split = tfcuda::get_kernel(ctx, mod, "ts_tts_split");
        CUdeviceptr constants = 0;
        size_t constant_bytes = 0, most = 0;
        if (!two || !four || !split || cuModuleGetGlobal(&constants, &constant_bytes, mod, "ts_tts_net") != CUDA_SUCCESS || constant_bytes != table.size() * 8) return false;
        // The residual of G series as factors, hidden values or four tiles for each warp, and two numbers for each row and piece
        const int pieces = cfg.d_model / 16, fixed = 256;
        ttm_two_bytes = (2 * pieces + 4 * pieces) * 512 + pieces * 256;
        ttm_four_bytes = (4 * pieces + 4 * pieces) * 512 + pieces * 256;
        if (ttm_four_bytes + fixed > ctx.max_smem_optin) return true;
        if (!tfcuda::set_kernel_max_smem(ctx, two, ttm_two_bytes) || !tfcuda::set_kernel_max_smem(ctx, four, ttm_four_bytes)) return false;
        for (const Matrix& m : matrices) most = std::max(most, m.values.size());
        void* d_plain = nullptr;
        bool ok = cudaMalloc(&d_ttm_many, bytes) == cudaSuccess && cudaMalloc(&d_plain, most * 4) == cudaSuccess &&
                  cudaMemsetAsync(d_ttm_many, 0, bytes, ctx.stream) == cudaSuccess;
        uint8_t* const to = static_cast<uint8_t*>(d_ttm_many);
        for (Matrix& m : matrices) {
            void* at = to + m.at;
            void* args[] = { &d_plain, &at, &m.N, &m.K };
            ok = ok && cudaMemcpyAsync(d_plain, m.values.data(), m.values.size() * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess &&
                 tfcuda::launch_kernel(ctx, split, (unsigned)((m.values.size() + 255) / 256), 1, 1, 256, 1, 1, 0, args) && tfcuda::synchronize(ctx) == cudaSuccess;
        }
        for (const Vector& v : vectors) ok = ok && cudaMemcpyAsync(to + v.at, v.values.data(), v.values.size() * 4, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        if (d_plain) cudaFree(d_plain);
        for (uint64_t i : places) table[i] += reinterpret_cast<uint64_t>(to);
        if (!ok || cuMemcpyHtoD(constants, table.data(), table.size() * 8) != CUDA_SUCCESS || tfcuda::synchronize(ctx) != cudaSuccess) return false;
        fn_ttm_two = two; fn_ttm_four = four;
        return true;
    }

    // Which kernels compute a call: the first series go to blocks of four, the others to blocks of two.
    struct TtmTurns { int four, two; };

    // Blocks take turns on the SMs, and a turn takes about one and a half times as long with four series in every block as with two.
    // So there are as many full turns with four as possible, and the rest is computed by twos where that takes one turn. With no more
    // series than SMs each one has a block of ts_ttm_whole.
    TtmTurns ttm_turns(int series) const {
        if (!fn_ttm_two || series <= ctx.sm_count) return { 0, 0 };
        const int rest = series % (4 * ctx.sm_count);
        if (rest > 2 * ctx.sm_count) return { series, 0 };
        return { series - rest, rest };
    }

    // Threads of the block that computes one series in a plain call, or 0 when TTM-R2 runs as a graph
    int ttm_call_threads(int series) const {
        const TtmTurns turns = ttm_turns(series);
        return turns.four || turns.two ? TTM_NARROW_THREADS : ttm_threads(series);
    }

    // Threads of one block of ts_ttm_whole, or 0 when TTM-R2 runs as a graph. One wide block fills an SM. With more series
    // than SMs those would run in turns, so two narrow ones share an SM: most of the time a block waits, not computes.
    int ttm_threads(int series) const {
        return !fn_ttm_whole ? 0 : series > ctx.sm_count && ttm_two_per_sm ? TTM_NARROW_THREADS : TTM_THREADS;
    }

    int forward_ttm_r2_device(
        const void* d_past, const void* d_mask, int B, int L_in, int C, int in_is_f16,
        void* d_pred_out, void* d_loc_out, void* d_scale_out, void* d_enc_out, void* d_dec_out,
        int out_is_f16, void* stream_ptr, double* out_ms)
    {
        if (cfg.mode != MODE_TTM_R2) { g_last_error = "engine is not MODE_TTM_R2"; return -1; }
        if (B <= 0 || L_in <= 0 || C <= 0) { g_last_error = "ttm_r2 invalid shape"; return -1; }
        int BC = B * C;
        const int threads = ttm_threads(BC);
        if (threads && !in_is_f16 && !out_is_f16 && d_loc_out && d_scale_out) {
            // The kernel runs on the stream of the caller, also on the default one: no events, no copies.
            // Two blocks for a series need the board. Runs on one stream never overlap, so only the first stream has it. With more
            // blocks than half of the SMs, two were slower.
            const CUstream on = reinterpret_cast<CUstream>(stream_ptr);
            const TtmTurns turns = d_mask || L_in != cfg.context_length ? TtmTurns{ 0, 0 } : ttm_turns(BC);
            if (turns.four || turns.two) {
                int from = 0;
                for (int each : { 4, 2 }) {
                    const int series = each == 4 ? turns.four : turns.two;
                    if (!series) continue;
                    void* args[] = { &d_past, &d_pred_out, &d_loc_out, &d_scale_out, &d_enc_out, &d_dec_out, &from, &BC, &C };
                    if (cuLaunchKernel(each == 4 ? fn_ttm_four : fn_ttm_two, (unsigned)((series + each - 1) / each), 1, 1, TTM_NARROW_THREADS, 1, 1,
                                       (unsigned)(each == 4 ? ttm_four_bytes : ttm_two_bytes), on, args, nullptr) != CUDA_SUCCESS) {
                        g_last_error = "ttm_r2 launch failed";
                        return -1;
                    }
                    from += series;
                }
                return 0;
            }
            unsigned long long stream_id = 0;
            int blocks = d_ttm_board && BC * 4 <= ctx.sm_count && cuStreamGetId(on, &stream_id) == CUDA_SUCCESS ? 2 : 1;
            uint32_t number = 0;
            if (blocks == 2) {
                std::lock_guard<std::mutex> hold(ttm_board_lock);
                if (!ttm_board_taken) { ttm_board_taken = true; ttm_board_stream = stream_id; }
                if (ttm_board_stream != stream_id) blocks = 1;
                else if ((number = ttm_exchanges += 2 * TTM_MAX_LAYERS) == 0) {  // all numbers were in use once
                    if (cudaMemsetAsync(d_ttm_board, 0, ttm_board_bytes, reinterpret_cast<cudaStream_t>(stream_ptr)) != cudaSuccess) blocks = 1;
                    number = ttm_exchanges += 2 * TTM_MAX_LAYERS;
                }
            }
            void* args[] = { &d_past, &d_mask, &d_pred_out, &d_loc_out, &d_scale_out, &d_enc_out, &d_dec_out, &L_in, &C, &d_ttm_board, &blocks, &number };
            const unsigned grid = (unsigned)(BC * blocks), shared = (unsigned)(ttm_shared_bytes + threads * 16);
            if ((blocks == 2 ? cuLaunchCooperativeKernel(fn_ttm_whole, grid, 1, 1, (unsigned)threads, 1, 1, shared, on, args)
                             : cuLaunchKernel(fn_ttm_whole, grid, 1, 1, (unsigned)threads, 1, 1, shared, on, args, nullptr)) != CUDA_SUCCESS) {
                g_last_error = "ttm_r2 launch failed";
                return -1;
            }
            return 0;
        }
        if (!ensure_ttm_r2_buffers(BC)) { g_last_error = "ttm_r2 cudaMalloc OOM"; return -1; }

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
        {
            void* sa[] = {
                &d_past, &d_mask, &d_ttm_patches, &d_ttm_loc, &d_ttm_scale,
                &B, &L_in, &C, &cfg.context_length, &cfg.num_patches,
                &cfg.patch_length, &cfg.patch_stride, &cfg.sequence_start,
                &cfg.minimum_scale, &in_is_f16
            };
            launch(fn_ttm_scale_patch, (uint32_t)C, (uint32_t)B, 1, 256, 1, 1, sa);
        }

        uint64_t gkey = ((uint64_t)4 << 60) ^ (uint64_t)BC;
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                run_ttm_r2_graph_body(BC);
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 8);
                    tfcuda::graph_launch(ctx, gkey);
                } else run_ttm_r2_graph_body(BC);
            } else {
                run_ttm_r2_graph_body(BC);
            }
        } else {
            run_ttm_r2_graph_body(BC);
            warmed_graphs.insert(gkey);
        }

        {
            void* ua[] = { &d_ttm_head, &d_ttm_loc, &d_ttm_scale, &d_pred_out, &B, &C, &cfg.prediction_length, &out_is_f16 };
            launch(fn_ttm_unscale_out, (uint32_t)((cfg.prediction_length + 31) / 32), (uint32_t)C, (uint32_t)B, 32, 1, 1, ua);
        }
        auto copy_opt = [&](void* src, void* dst, int n) {
            if (!dst) return;
            if (!out_is_f16) {
                cudaMemcpyAsync(dst, src, (size_t)n * 4, cudaMemcpyDeviceToDevice, exec_stream);
            } else {
                void* ca[] = { &src, &dst, &n, &out_is_f16 };
                launch(fn_copy_f32_out, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, ca);
            }
        };
        copy_opt(d_ttm_loc, d_loc_out, BC);
        copy_opt(d_ttm_scale, d_scale_out, BC);
        copy_opt(d_ttm_enc_out, d_enc_out, BC * cfg.num_patches * cfg.d_model);
        int dec_d = cfg.use_decoder ? cfg.decoder_d_model : cfg.d_model;
        copy_opt(d_res, d_dec_out, BC * cfg.num_patches * dec_d);

        if (bridge_default) {
            cudaEventRecord(ev_out, exec_stream);
            cudaStreamWaitEvent((cudaStream_t)0, ev_out, 0);
        }
        ctx.stream = saved_stream;
        if (lt_failed) { lt_failed = false; g_last_error = "ttm_r2 forward failed"; return -1; }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~TsFmCudaEngine() {
        if (ev_in) cudaEventDestroy(ev_in);
        if (ev_out) cudaEventDestroy(ev_out);
        free_dev(d_in_f32); free_dev(d_in_f16); free_dev(d_in_ids);
        free_dev(d_res); free_dev(d_xnorm); free_dev(d_tmp_a); free_dev(d_tmp_b);
        free_dev(d_qkv); free_dev(d_attn); free_dev(d_mlp_in); free_dev(d_mlp_out);
        free_dev(d_k_cache); free_dev(d_v_cache); free_dev(d_out_pad); free_dev(d_out);
        free_dev(d_ttm_patches); free_dev(d_ttm_loc); free_dev(d_ttm_scale);
        free_dev(d_ttm_enc_out); free_dev(d_ttm_a); free_dev(d_ttm_b); free_dev(d_ttm_head);
        free_dev(d_ttm_weights);
        free_dev(d_ttm_board);
        free_dev(d_ttm_many);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_ts_fm_last_error() { return g_last_error.c_str(); }
void tf_ts_fm_destroy(void* h) { if (h) delete static_cast<TsFmCudaEngine*>(h); }

void* tf_ts_fm_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_ts_fm_cuda.cuh", "ts_fm");
    if (resolved.empty()) { g_last_error = "Cannot find tf_ts_fm_cuda.cuh"; return nullptr; }
    auto* eng = new TsFmCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    cudaEventCreateWithFlags(&eng->ev_in, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&eng->ev_out, cudaEventDisableTiming);
    std::string tfw_s(tfw_path);
    if (!parse_tsfm_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_ts_fm_cuda", eng->ttm_many_sizes() + src, {}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_norm         = gf("clm_norm_f32_to_f16");
    eng->fn_qkv_rope     = gf("clm_qkv_rope_scatter_f16");
    eng->fn_gqa_attn     = gf("clm_gqa_attn_f16");
    if (cuModuleGetFunction(&eng->fn_fa2_hd64, eng->mod, "clm_fa2_gqa_hd64_f16") != CUDA_SUCCESS) eng->fn_fa2_hd64 = nullptr;
    if (cuModuleGetFunction(&eng->fn_fa2_hd128, eng->mod, "clm_fa2_gqa_hd128_f16") != CUDA_SUCCESS) eng->fn_fa2_hd128 = nullptr;
    if (cuModuleGetFunction(&eng->fn_fa2_hd80, eng->mod, "ts_fa2_gqa_hd80_f16") != CUDA_SUCCESS) eng->fn_fa2_hd80 = nullptr;
    if (cuModuleGetFunction(&eng->fn_fa2_hd32, eng->mod, "ts_fa2_gqa_hd32_f16") != CUDA_SUCCESS) eng->fn_fa2_hd32 = nullptr;
    eng->fn_res_norm     = gf("clm_res_norm_f32_to_f16");
    eng->fn_ffn_act      = gf("clm_ffn_act_f16");
    eng->fn_bias_act     = gf("ts_bias_act_f16");
    eng->fn_res_merge    = gf("ts_res_block_merge_f32");
    eng->fn_f32_to_f16   = gf("ts_f32_to_f16");
    eng->fn_tok_embed    = gf("ts_tok_embed_f32");
    eng->fn_transpose    = gf("ts_transpose_f32");
    eng->fn_add_bias_res    = gf("ts_add_bias_res_f32");
    eng->fn_slice_bias      = gf("ts_slice_bias_f32");
    eng->fn_ttm_scale_patch = gf("ts_ttm_scale_patch_f32");
    eng->fn_ttm_ln          = gf("ts_ttm_ln_f32");
    eng->fn_ttm_bias_gelu   = gf("ts_ttm_bias_gelu_f32");
    eng->fn_ttm_gate_add    = gf("ts_ttm_gate_add_f32");
    eng->fn_ttm_unscale_out = gf("ts_ttm_unscale_out_f32");
    eng->fn_copy_f32_out    = gf("ts_copy_f32_to_out");

    const auto& c = eng->cfg;
    auto off_if = [eng](int on, const std::string& k) { return on ? eng->off(k) : eng->off_opt(k); };
    if (c.mode == MODE_TTM_R2) {
        eng->in_o_w  = eng->off("patcher.w"); eng->in_o_b  = eng->off("patcher.b");
        eng->out_o_w = eng->off("head.w");    eng->out_o_b = eng->off("head.b");
        if (c.use_decoder && c.has_adapter) {
            eng->dec_adp_w = eng->off("dec.adp.w"); eng->dec_adp_b = eng->off("dec.adp.b");
        }
        auto load_ttm_layer = [&](const std::string& p, int S, int D) {
            TtmR2LayerOffs lo;
            lo.S = S; lo.D = D; lo.mlp_s = S * c.expansion_factor; lo.mlp_d = D * c.expansion_factor;
            if (S > 1) {
                lo.pm_ln_w = eng->off(p + "pm.ln.w"); lo.pm_ln_b = eng->off(p + "pm.ln.b");
                lo.pm_fc1_w = eng->off(p + "pm.fc1.w"); lo.pm_fc1_b = eng->off(p + "pm.fc1.b");
                lo.pm_fc2_w = eng->off(p + "pm.fc2.w"); lo.pm_fc2_b = eng->off(p + "pm.fc2.b");
                lo.pm_gate_w = off_if(c.gated_attn, p + "pm.g.w");
                lo.pm_gate_b = off_if(c.gated_attn, p + "pm.g.b");
            }
            lo.fm_ln_w = eng->off(p + "fm.ln.w"); lo.fm_ln_b = eng->off(p + "fm.ln.b");
            lo.fm_fc1_w = eng->off(p + "fm.fc1.w"); lo.fm_fc1_b = eng->off(p + "fm.fc1.b");
            lo.fm_fc2_w = eng->off(p + "fm.fc2.w"); lo.fm_fc2_b = eng->off(p + "fm.fc2.b");
            lo.fm_gate_w = off_if(c.gated_attn, p + "fm.g.w");
            lo.fm_gate_b = off_if(c.gated_attn, p + "fm.g.b");
            return lo;
        };
        if (c.adaptive_patching_levels > 0) {
            for (int st = 0; st < c.adaptive_patching_levels; ++st) {
                int level = c.adaptive_patching_levels - 1 - st;
                int ap = 1 << level;
                if (c.d_model / ap <= 4) ap = 1;
                int S_s = c.num_patches * ap;
                int D_s = c.d_model / ap;
                for (int l = 0; l < c.num_layers; ++l) {
                    std::string p = "E" + std::to_string(st) + "." + std::to_string(l) + ".";
                    eng->ttm_enc_layers.push_back(load_ttm_layer(p, S_s, D_s));
                }
            }
        } else {
            for (int l = 0; l < c.num_layers; ++l) {
                std::string p = "E0." + std::to_string(l) + ".";
                eng->ttm_enc_layers.push_back(load_ttm_layer(p, c.num_patches, c.d_model));
            }
        }
        if (c.use_decoder) {
            for (int l = 0; l < c.decoder_num_layers; ++l) {
                std::string p = "D" + std::to_string(l) + ".";
                eng->ttm_dec_layers.push_back(load_ttm_layer(p, c.num_patches, c.decoder_d_model));
            }
        }
        if (!eng->missing_key.empty()) {
            g_last_error = "Missing tensor: " + eng->missing_key;
            tf_ts_fm_destroy(eng);
            return nullptr;
        }
        if (!eng->prepare_ttm_whole() || !eng->prepare_ttm_many()) {
            g_last_error = "ttm_r2: preparing the kernel failed: " + eng->ctx.last_error;
            tf_ts_fm_destroy(eng);
            return nullptr;
        }
        return (void*)eng;
    }
    if (c.mode == MODE_KRONOS) {
        eng->tok_emb = eng->off("tok_emb");
        eng->out_o_w = eng->off("out.o.w");
        eng->out_o_b = eng->off_opt("out.o.b");
    } else if (c.mode == MODE_TIMESFM) {
        eng->in_h_w = eng->off("in.h.w"); eng->in_h_b = eng->off("in.h.b");
        eng->in_o_w = eng->off("in.o.w"); eng->in_o_b = eng->off("in.o.b");
        eng->in_r_w = eng->off("in.r.w");
        eng->out_h_w = eng->off("out.h.w"); eng->out_h_b = eng->off("out.h.b");
        eng->out_o_w = eng->off("out.o.w"); eng->out_o_b = eng->off("out.o.b");
        eng->out_r_w = eng->off("out.r.w");
    } else {
        eng->in_o_w = eng->off("in.o.w"); eng->in_o_b = eng->off("in.o.b");
        eng->out_o_w = eng->off("out.o.w"); eng->out_o_b = eng->off("out.o.b");
    }
    eng->final_ln_w = off_if(c.has_final_norm, "final_ln.w");
    eng->final_ln_b = off_if(c.has_final_norm && !c.is_rms, "final_ln.b");

    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        auto& lo = eng->layers[i];
        if (c.mode == MODE_TTM) {
            lo.pm_ln_w = eng->off(p + "pm.ln.w"); lo.pm_ln_b = eng->off(p + "pm.ln.b");
            lo.pm_fc1_w = eng->off(p + "pm.fc1.w"); lo.pm_fc1_b = eng->off(p + "pm.fc1.b");
            lo.pm_fc2_w = eng->off(p + "pm.fc2.w"); lo.pm_fc2_b = eng->off(p + "pm.fc2.b");
            lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = eng->off(p + "ln2.b");
            lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = eng->off(p + "fc1.b");
            lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = eng->off(p + "fc2.b");
        } else {
            lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = off_if(!c.is_rms, p + "ln1.b");
            lo.qkv_w = eng->off(p + "qkv.w"); lo.qkv_b = off_if(c.has_bias, p + "qkv.b");
            lo.q_nw  = off_if(c.has_qk_norm, p + "q_nw");
            lo.k_nw  = off_if(c.has_qk_norm, p + "k_nw");
            lo.out_w = eng->off(p + "out.w"); lo.out_b = off_if(c.has_bias, p + "out.b");
            lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = off_if(!c.is_rms, p + "ln2.b");
            lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = off_if(c.has_bias, p + "fc1.b");
            lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = off_if(c.has_bias, p + "fc2.b");
        }
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_ts_fm_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_ts_fm_forward_f32(void* h, const float* x, int B, int S, float* out, double* ms) {
    if (!h || !x || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<TsFmCudaEngine*>(h), g_last_error, -1)
    return static_cast<TsFmCudaEngine*>(h)->forward_f32(x, B, S, out, ms);
}

int tf_ts_fm_forward_tokens_i32(void* h, const int* ids, int B, int S, float* out, double* ms) {
    if (!h || !ids || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<TsFmCudaEngine*>(h), g_last_error, -1)
    return static_cast<TsFmCudaEngine*>(h)->forward_tokens_i32(ids, B, S, out, ms);
}

int tf_ts_fm_ttm_r2_forward_device(
    void* h, const void* d_past, const void* d_mask, int B, int L_in, int C, int in_is_f16,
    void* d_pred_out, void* d_loc_out, void* d_scale_out, void* d_enc_out, void* d_dec_out,
    int out_is_f16, void* stream_ptr, double* ms)
{
    if (!h || !d_past || !d_pred_out) return -1;
    TFCUDA_GUARD_CALL(static_cast<TsFmCudaEngine*>(h), g_last_error, -1)
    return static_cast<TsFmCudaEngine*>(h)->forward_ttm_r2_device(
        d_past, d_mask, B, L_in, C, in_is_f16,
        d_pred_out, d_loc_out, d_scale_out, d_enc_out, d_dec_out,
        out_is_f16, stream_ptr, ms);
}

// Threads of the block that computes one series in a call with this many (batch x channels), 0 when it runs as a graph.
int tf_ts_fm_ttm_threads(void* h, int series) { return h ? static_cast<TsFmCudaEngine*>(h)->ttm_call_threads(series) : 0; }

// How many series of such a call are computed four or two in a block. The others have one block each.
void tf_ts_fm_ttm_turns(void* h, int series, int* four, int* two) {
    const auto turns = h ? static_cast<TsFmCudaEngine*>(h)->ttm_turns(series) : TsFmCudaEngine::TtmTurns{ 0, 0 };
    *four = turns.four;
    *two = turns.two;
}

} // extern "C"
