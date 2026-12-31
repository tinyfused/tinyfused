// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Text Encoder & Reranker Engine (tf_text_enc_engine.cpp)
// Zero PyTorch / Transformers / ONNX / TensorRT — CUDA + NVRTC + cuBLASLt + CUDA Graphs only.
//
// Features:
//   - True unpadded sequence packing (`cu_seqlens`) + Flat Q-Tile Worklist end-to-end
//   - Sparse Power-of-Two CUDA Graph Bucket Ladder (16..8192 tokens) -> <15 us launch overhead
//   - Ampere SM 8.0+ Tensor-Core FlashAttention-2 (Dh=32, 64, 128, 256, 512) + GQA + Sliding Window
//   - Post-LN (BERT, RoBERTa, MPNet, Nomic, GTE) + Pre-Norm (ModernBERT, PLaMoBi, EmbeddingGemma-2)
//   - ONE config-driven .so covering all 14 embedding & reranker models!

#include <array>
#include <fstream>
#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"
#include "tf_packed_seq.h"
#define TF_WORDPIECE_API __attribute__((visibility("default")))
#include "tf_wordpiece.h"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr int POS_ABS   = 0;
constexpr int POS_MPNET = 1;
constexpr int POS_ROPE  = 2;

constexpr int POOL_CLS    = 0;
constexpr int POOL_MEAN   = 1;
constexpr int HEAD_RERANK = 2;
constexpr int HEAD_TOKEN = 3;
constexpr int POS_DISENTANGLED = 3;
constexpr int kTwoQkv = 1, kTwoRest = 2, kFineWeights = 4;  // bits of two_inputs

constexpr int NORM_LAYERNORM = 0;
constexpr int NORM_RMSNORM   = 1;

constexpr int HEAD_STANDARD       = 0;
constexpr int HEAD_MODERNBERT_CLS = 1;
constexpr int HEAD_DENSE_PROJ     = 2;
constexpr int HEAD_LINEAR         = 3;
constexpr int HEAD_DEBERTA_CLS    = 4;

struct TextEncDynParams {
    int M_active;
    int B;
    int total_q_tiles;
    int l2_norm;
};

struct TFTextEncConfig {
    int hidden_dim = 768;
    int output_dim = 768;
    int num_layers = 12;
    int num_heads = 12;
    int n_kv_heads = 12;
    int head_dim = 64;
    int global_head_dim = 64;
    int global_n_kv_heads = 12;
    int mlp_dim = 3072;
    float ln_eps = 1e-5f;
    int vocab_size = 30522;
    int max_pos = 512;
    int relative_span = 0;
    std::unordered_map<std::string, size_t> relative_tensor_bytes;
    int type_vocab_size = 2;
    int pos_offset = 0;
    int pos_mode = POS_ABS;
    int mask_token_id = -1;
    int is_gated = 0;
    int act_type = 0;
    int has_qkv_bias = 1;
    int has_o_bias = 1;
    int has_fc1_bias = 1;
    int has_fc2_bias = 1;
    int has_pos_emb = 1;
    int has_tt_emb = 1;
    int pool_mode = POOL_CLS;
    int head_mode = HEAD_STANDARD;
    int head_pool = POOL_CLS;
    int head_act_type = 0;
    int has_cls_dense_bias = 1;
    int dense1_dim = 0;
    int dense2_dim = 0;
    int default_l2_norm = 1;
    int num_labels = 0;
    int max_seq_len = 512;

    // Optional fields (all default to existing Post-LN BERT/RoBERTa behavior)
    int pre_norm = 0;
    int norm_type = NORM_LAYERNORM;
    int has_norm_bias = 1;
    int rmsnorm_add_one = 0;
    int emb_norm = 1;
    int emb_dim = 0;
    int has_emb_proj = 0;
    float emb_scale = 1.0f;
    int layer0_skip_attn_norm = 0;
    int has_final_norm = 0;
    int post_attn_norm = 0;
    int post_ffn_norm = 0;
    int qk_norm = 0;
    int v_norm = 0;
    float attn_scale = 0.0f;
    float attn_logit_softcap = 0.0f;
    int local_attn_window = 0;
    int global_attn_every_n_layers = 1;
    int global_attn_offset = 0;
    int has_ple = 0;
    int ple_dim = 0;
    float ple_norm_eps = 1e-6f;
    int has_layer_scalar = 0;

    std::vector<int> layer_is_global;
    // Which products of a layer read their activations as two FP16 halves. kTwoQkv: queries, keys and values. With
    // kTwoRest also the attention and the other three products. kFineWeights: these four products also add
    // what FP16 lost of their weights, which comes right after the weights in the same tensor. Empty: none.
    std::vector<int> two_inputs;
    std::vector<float> layer_scalars;
};

struct LayerOffs {
    uint64_t qkv_w = 0, qkv_b = 0, relative_qk = 0, relative_rest = 0, relative_shift = 0;
    uint64_t q_norm_w = 0, k_norm_w = 0;
    uint64_t o_w = 0, o_b = 0;
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t post_attn_norm_w = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t post_ffn_norm_w = 0;
    uint64_t ple_gate_w = 0, ple_out_w = 0, ple_norm_w = 0;
};

struct TeGraphKey {
    int M_bucket, tiles_bucket, B_bucket, mode_flags;
    bool operator==(const TeGraphKey& o) const {
        return M_bucket == o.M_bucket && tiles_bucket == o.tiles_bucket &&
               B_bucket == o.B_bucket && mode_flags == o.mode_flags;
    }
};
struct TeGraphKeyHash {
    size_t operator()(const TeGraphKey& k) const {
        return ((size_t)k.M_bucket * 1315423911u) ^ ((size_t)k.tiles_bucket * 2654435761u) ^
               ((size_t)k.B_bucket * 97531u) ^ ((size_t)k.mode_flags * 19349663u);
    }
};

static thread_local std::string g_last_error;

static int next_pow2_min(int v, int min_v) {
    // Smooth ~1.25x semi-log bucket ladder (cuts bucket padding waste from 50% down to <=20%!)
    static constexpr int kLadder[] = {
        1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384,
        512, 640, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096, 5120, 6144,
        8192, 10240, 12288, 16384, 20480, 24576, 32768, 40960, 49152, 65536
    };
    int target = std::max(v, min_v);
    for (int b : kLadder) {
        if (b >= target) return b;
    }
    return target;
}

static bool online_attention(int dh, int pos_mode) {
    return pos_mode == POS_DISENTANGLED || (dh != 32 && dh != 64 && dh != 128 && dh != 256 && dh != 512);
}

// Legacy manifests store integer offsets. Every DeBERTa tensor starts at a
// 256-byte boundary, so the successor offset bounds the payload and its padding.
static bool validate_relative_tensors(
    const char* path, const TFTextEncConfig& c,
    const std::unordered_map<std::string, uint64_t>& offsets)
{
    if (c.pos_mode != POS_DISENTANGLED || c.num_layers == 0) return true;
    if (c.relative_span <= 0 || c.relative_span > 2048 || c.max_pos <= 0 || c.max_pos > 262144) {
        g_last_error = "Invalid DeBERTa relative tensor geometry";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length <= 0) {
        g_last_error = "Cannot read DeBERTa relative tensors";
        return false;
    }
    const size_t file_size = static_cast<size_t>(length);
    auto check_extent = [&](const std::string& name, size_t bytes) {
        if (!c.relative_tensor_bytes.empty()) {
            const auto declared = c.relative_tensor_bytes.find(name);
            if (declared == c.relative_tensor_bytes.end() || declared->second != bytes) {
                g_last_error = "Invalid DeBERTa relative tensor byte size: " + name;
                return false;
            }
        }
        const auto it = offsets.find(name);
        if (it == offsets.end() || it->second % 256 || it->second >= file_size ||
            bytes > file_size - it->second) {
            g_last_error = "Invalid DeBERTa relative tensor extent: " + name;
            return false;
        }
        size_t next = file_size;
        for (const auto& entry : offsets) {
            if (entry.first == name) continue;
            if (entry.second == it->second) next = it->second;
            else if (entry.second > it->second) next = std::min(next, size_t(entry.second));
        }
        const size_t alignment = next == file_size ? 16384 : 256;
        const size_t end = it->second + bytes;
        if (next != (end + alignment - 1) / alignment * alignment) {
            g_last_error = "Invalid DeBERTa relative tensor extent: " + name;
            return false;
        }
        return true;
    };
    const size_t buckets = size_t(2) * c.relative_span;
    const size_t lut_size = size_t(2) * c.max_pos - 1;
    const std::string lut = "disentangled_lut";
    if (!check_extent(lut, lut_size * sizeof(int32_t))) return false;
    for (int i = 0; i < c.num_layers; ++i) {
        const size_t head_dim = (c.layer_is_global[i] ? c.global_head_dim : c.head_dim);
        const size_t bytes = buckets * 2 * c.num_heads * head_dim * sizeof(uint16_t);
        if (!check_extent("l" + std::to_string(i) + ".relative_qk", bytes)) return false;
    }
    file.seekg(static_cast<std::streamoff>(offsets.at(lut)));
    std::vector<int32_t> entries(lut_size);
    if (!file.read(reinterpret_cast<char*>(entries.data()), lut_size * sizeof(int32_t))) {
        g_last_error = "Cannot read DeBERTa relative tensor: " + lut;
        return false;
    }
    for (int32_t bucket : entries) {
        if (bucket < 0 || size_t(bucket) >= buckets) {
            g_last_error = "Invalid DeBERTa relative bucket in " + lut;
            return false;
        }
    }
    return true;
}

static bool parse_tfw_json(
    const std::string& json_path,
    TFTextEncConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets,
    std::string& err_out)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err_out)) return false;
    if (!root.has("config") || !root.has("tensors")) {
        err_out = "Manifest missing config/tensors: " + json_path;
        return false;
    }
    const auto& c = root.at("config");
    const auto& t = root.at("tensors");

    cfg.hidden_dim      = c.get_int("hidden_dim", 768);
    cfg.output_dim      = c.get_int("output_dim", cfg.hidden_dim);
    cfg.num_layers      = c.get_int("num_layers", 12);
    cfg.num_heads       = c.get_int("num_heads", 12);
    cfg.n_kv_heads      = c.get_int("n_kv_heads", cfg.num_heads);
    cfg.head_dim        = c.get_int("head_dim", cfg.hidden_dim / std::max(cfg.num_heads, 1));
    cfg.global_head_dim = c.get_int("global_head_dim", cfg.head_dim);
    cfg.global_n_kv_heads = c.get_int("global_n_kv_heads", cfg.n_kv_heads);
    cfg.mlp_dim         = c.get_int("mlp_dim", cfg.hidden_dim * 4);
    cfg.ln_eps          = c.get_float("ln_eps", 1e-5f);
    cfg.vocab_size      = c.get_int("vocab_size", 30522);
    cfg.max_pos         = c.get_int("max_pos", 512);
    cfg.relative_span  = c.get_int("relative_span", 0);
    cfg.type_vocab_size = c.get_int("type_vocab_size", 2);
    cfg.pos_offset      = c.get_int("pos_offset", 0);
    cfg.pos_mode        = c.get_int("pos_mode", POS_ABS);
    cfg.mask_token_id   = c.get_int("mask_token_id", -1);
    cfg.is_gated        = c.get_int("is_gated", 0);
    cfg.act_type        = c.has("act_type") ? c.get_int("act_type", 0) : c.get_int("act_mode", 0);
    cfg.has_qkv_bias    = c.get_int("has_qkv_bias", 1);
    cfg.has_o_bias      = c.get_int("has_o_bias", 1);
    cfg.has_fc1_bias    = c.get_int("has_fc1_bias", 1);
    cfg.has_fc2_bias    = c.get_int("has_fc2_bias", 1);
    cfg.has_pos_emb     = c.get_int("has_pos_emb", 1);
    cfg.has_tt_emb      = c.get_int("has_tt_emb", 1);
    cfg.pool_mode       = c.get_int("pool_mode", POOL_CLS);
    cfg.head_mode       = c.get_int("head_mode", HEAD_STANDARD);
    cfg.head_pool       = c.get_int("head_pool", POOL_CLS);
    cfg.head_act_type   = c.get_int("head_act_type", cfg.act_type);
    cfg.has_cls_dense_bias = c.get_int("has_cls_dense_bias", 1);
    cfg.dense1_dim      = c.get_int("dense1_dim", 0);
    cfg.dense2_dim      = c.get_int("dense2_dim", 0);
    cfg.default_l2_norm = c.get_int("default_l2_norm", 1);
    cfg.num_labels      = c.get_int("num_labels", 0);
    cfg.max_seq_len     = c.get_int("max_seq_len", 512);

    cfg.pre_norm        = c.get_int("pre_norm", 0);
    cfg.norm_type       = c.get_int("norm_type", NORM_LAYERNORM);
    cfg.has_norm_bias   = c.get_int("has_norm_bias", (cfg.norm_type == NORM_LAYERNORM) ? 1 : 0);
    cfg.rmsnorm_add_one = c.get_int("rmsnorm_add_one", 0);
    cfg.emb_norm        = c.get_int("emb_norm", 1);
    cfg.emb_dim         = c.get_int("emb_dim", cfg.hidden_dim);
    cfg.has_emb_proj    = c.get_int("has_emb_proj", 0);
    cfg.emb_scale       = c.get_float("emb_scale", 1.0f);
    cfg.layer0_skip_attn_norm = c.get_int("layer0_skip_attn_norm", 0);
    cfg.has_final_norm  = c.get_int("has_final_norm", 0);
    cfg.post_attn_norm  = c.get_int("post_attn_norm", 0);
    cfg.post_ffn_norm   = c.get_int("post_ffn_norm", 0);
    cfg.qk_norm         = c.get_int("qk_norm", 0);
    cfg.v_norm          = c.get_int("v_norm", 0);
    cfg.attn_scale      = c.get_float("attn_scale", 0.0f);
    cfg.attn_logit_softcap = c.get_float("attn_logit_softcap", 0.0f);
    cfg.local_attn_window = c.get_int("local_attn_window", 0);
    cfg.global_attn_every_n_layers = std::max(1, c.get_int("global_attn_every_n_layers", 1));
    cfg.global_attn_offset = c.get_int("global_attn_offset", 0);
    cfg.has_ple         = c.get_int("has_ple", 0);
    cfg.ple_dim         = c.get_int("ple_dim", cfg.hidden_dim);
    cfg.ple_norm_eps    = c.get_float("ple_norm_eps", cfg.ln_eps);
    cfg.has_layer_scalar = c.get_int("has_layer_scalar", 0);

    // Infer pre_norm automatically if modernbert/rms fields were passed without explicit pre_norm
    if (!c.has("pre_norm") && (cfg.has_final_norm || cfg.layer0_skip_attn_norm || cfg.norm_type == NORM_RMSNORM)) {
        cfg.pre_norm = 1;
    }

    if (const auto* two = c.get("two_inputs"))
        for (size_t i = 0; i < two->aval.size() && i < (size_t)std::max(cfg.num_layers, 0); ++i) cfg.two_inputs.push_back(two->aval[i].as_int(0));
    cfg.layer_is_global.assign((size_t)cfg.num_layers, 1);
    if (cfg.local_attn_window > 0) {
        const auto* lig = c.get("layer_is_global");
        if (lig && lig->type == tfcuda::JsonVal::J_ARR && (int)lig->aval.size() == cfg.num_layers) {
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_is_global[i] = lig->aval[i].as_int(1) ? 1 : 0;
            }
        } else {
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_is_global[i] = (((i + cfg.global_attn_offset) % cfg.global_attn_every_n_layers) == 0) ? 1 : 0;
            }
        }
    }

    cfg.layer_scalars.assign((size_t)cfg.num_layers, 1.0f);
    if (cfg.has_layer_scalar) {
        const auto* lsc = c.get("layer_scalars");
        if (lsc && lsc->type == tfcuda::JsonVal::J_ARR && (int)lsc->aval.size() == cfg.num_layers) {
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_scalars[i] = lsc->aval[i].as_float(1.0f);
            }
        }
    }

    if (const auto* sizes = root.get("relative_tensor_bytes")) {
        for (const auto& entry : sizes->oval)
            cfg.relative_tensor_bytes.emplace(entry.first, entry.second->as_u64(0));
    }
    for (const auto& kv : t.oval) {
        offsets[kv.first] = kv.second->as_u64(0);
    }
    return true;
}

struct LtSmallPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct LtSmallKey {
    int M, N, K, dtC, epi;
    bool operator==(const LtSmallKey& o) const {
        return M == o.M && N == o.N && K == o.K && dtC == o.dtC && epi == o.epi;
    }
};
struct LtSmallKeyHash {
    size_t operator()(const LtSmallKey& k) const {
        return ((size_t)k.M * 2654435761u) ^ ((size_t)k.N * 1315423911u) ^
               ((size_t)k.K * 97531u) ^ ((size_t)(k.dtC * 17 + k.epi) * 19349663u);
    }
};

struct LtCacheAdapter {
    std::unordered_map<LtSmallKey, LtSmallPlan, LtSmallKeyHash> tuned;

    static void destroy_plan(LtSmallPlan& p) {
        if (p.layA) cublasLtMatrixLayoutDestroy(p.layA);
        if (p.layB) cublasLtMatrixLayoutDestroy(p.layB);
        if (p.layC) cublasLtMatrixLayoutDestroy(p.layC);
        if (p.desc) cublasLtMatmulDescDestroy(p.desc);
        p = {};
    }

    // For a wide product of 512 to 1023 rows the library's first choice is an old kernel with tiles of 128 x 128. Tiles of 256
    // columns and 128 rows load less for each multiplication. On an L4 they win as soon as they go round the cores one and a
    // half times (by 2 to 16%), and lose below that. From 1024 rows on tf_cuda_core asks for a newer kernel itself.
    bool wide_tiles = false;  // set for cards where that was measured
    bool wide_tiles_pay(const tfcuda::Context& ctx, int M, int N) const {
        return wide_tiles && M > 512 && M < 1024 && 2 * ((M + 127) / 128) * ((N + 255) / 256) >= 3 * ctx.sm_count;
    }
    // The first algorithm with such tiles in the library's own list for this product. Nothing is timed.
    static bool pick_wide_tiles(tfcuda::Context& ctx, LtSmallPlan& p) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
        const uint32_t whole = CUBLASLT_REDUCTION_SCHEME_NONE;  // partial sums would be FP16 values
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.lt_workspace_bytes, sizeof(ctx.lt_workspace_bytes));
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &whole, sizeof(whole));
        cublasLtMatmulHeuristicResult_t found[32];
        int n = 0;
        if (cublasLtMatmulAlgoGetHeuristic(ctx.lt_handle, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 32, found, &n) != CUBLAS_STATUS_SUCCESS) n = 0;
        cublasLtMatmulPreferenceDestroy(pref);
        for (int i = 0; i < n; ++i) {
            int id = 0, tile = 0;
            size_t got = 0;
            if (found[i].state != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigGetAttribute(&found[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &got) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigGetAttribute(&found[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &got) != CUBLAS_STATUS_SUCCESS) continue;
            if (id != 21 || tile != CUBLASLT_MATMUL_TILE_256x128) continue;
            p.algo = found[i].algo;
            return true;
        }
        return false;
    }

    bool matmul_nt(
        tfcuda::Context& ctx,
        const void* dA, int M, int K, cudaDataType_t dtA,
        const void* dB, int N, cudaDataType_t dtB,
        void* dC, cudaDataType_t dtC,
        float alpha = 1.0f, float beta = 0.0f,
        cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT,
        const void* bias = nullptr,
        cudaDataType_t bias_dtype = CUDA_R_16F)
    {
        if (muted) return true;
        const bool want_local_tune =
            ctx.autotune_enabled && ctx.sm_arch >= 80 &&
            dtA == CUDA_R_16F && dtB == CUDA_R_16F && dtC == CUDA_R_16F &&
            alpha == 1.0f && beta == 0.0f &&
            (epilogue == CUBLASLT_EPILOGUE_DEFAULT ||
             (epilogue == CUBLASLT_EPILOGUE_BIAS && bias != nullptr && bias_dtype == CUDA_R_16F)) &&
            ((M <= 256 && M >= 16) || (M >= 1024 && N <= 1536 && K <= 1536));
        const bool wide = dtA == CUDA_R_16F && dtB == CUDA_R_16F && dtC == CUDA_R_16F && alpha == 1.0f && beta == 0.0f &&
                          (bias == nullptr || bias_dtype == CUDA_R_16F) && wide_tiles_pay(ctx, M, N);
        if (!want_local_tune && !wide) {
            return tfcuda::lt_gemm_nt(ctx, M, N, K, dtA, dA, dtB, dB, dtC, dC, alpha, beta, epilogue, bias, bias_dtype);
        }

        LtSmallKey key{M, N, K, (int)dtC, (int)epilogue};
        auto it = tuned.find(key);
        if (it == tuned.end()) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (!wide && (cudaStreamIsCapturing(ctx.stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone)) {
                return tfcuda::lt_gemm_nt(ctx, M, N, K, dtA, dA, dtB, dB, dtC, dC, alpha, beta, epilogue, bias, bias_dtype);
            }
            LtSmallPlan p{};
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            bool ok = cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
                      cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
                      cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS &&
                      cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16F, (uint64_t)K, (uint64_t)N, K) == CUBLAS_STATUS_SUCCESS &&
                      cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16F, (uint64_t)K, (uint64_t)M, K) == CUBLAS_STATUS_SUCCESS &&
                      cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16F, (uint64_t)N, (uint64_t)M, N) == CUBLAS_STATUS_SUCCESS;
            if (ok && epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
                ok = cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) == CUBLAS_STATUS_SUCCESS &&
                     cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dtype, sizeof(bias_dtype)) == CUBLAS_STATUS_SUCCESS &&
                     cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) == CUBLAS_STATUS_SUCCESS;
            }
            if (ok && wide) {
                p.valid = pick_wide_tiles(ctx, p);
            } else if (ok) {
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &ctx.lt_workspace_bytes, sizeof(ctx.lt_workspace_bytes));
                uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                     &red_mask, sizeof(red_mask));
                cublasLtMatmulHeuristicResult_t hres[32];
                int nres = 0;
                cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
                    ctx.lt_handle, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 32, hres, &nres);
                cublasLtMatmulPreferenceDestroy(pref);
                if (hs == CUBLAS_STATUS_SUCCESS && nres > 0) {
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    float best_ms = 1e9f;
                    const int iters = (M <= 256) ? 12 : 4;
                    for (int i = 0; i < nres; ++i) {
                        if (hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > ctx.lt_workspace_bytes) continue;
                        if (cublasLtMatmul(ctx.lt_handle, p.desc, &alpha, dB, p.layA, dA, p.layB, &beta,
                                           dC, p.layC, dC, p.layC, &hres[i].algo,
                                           ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream) != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) continue;
                        cudaEventRecord(e0, ctx.stream);
                        for (int it = 0; it < iters; ++it) {
                            cublasLtMatmul(ctx.lt_handle, p.desc, &alpha, dB, p.layA, dA, p.layB, &beta,
                                           dC, p.layC, dC, p.layC, &hres[i].algo,
                                           ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream);
                        }
                        cudaEventRecord(e1, ctx.stream);
                        if (cudaEventSynchronize(e1) != cudaSuccess) continue;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            p.algo = hres[i].algo;
                            p.valid = true;
                        }
                    }
                    if (e0) cudaEventDestroy(e0);
                    if (e1) cudaEventDestroy(e1);
                }
            }
            if (!p.valid) destroy_plan(p);
            it = tuned.emplace(key, p).first;
        }
        if (!it->second.valid) {
            return tfcuda::lt_gemm_nt(ctx, M, N, K, dtA, dA, dtB, dB, dtC, dC, alpha, beta, epilogue, bias, bias_dtype);
        }
        if (epilogue != CUBLASLT_EPILOGUE_DEFAULT) {
            cublasLtMatmulDescSetAttribute(it->second.desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        }
        cublasStatus_t st = cublasLtMatmul(
            ctx.lt_handle, it->second.desc, &alpha, dB, it->second.layA, dA, it->second.layB, &beta,
            dC, it->second.layC, dC, it->second.layC, &it->second.algo,
            ctx.lt_workspace, ctx.lt_workspace_bytes, ctx.stream);
        if (st != CUBLAS_STATUS_SUCCESS) {
            ctx.last_error = "cublasLtMatmul(tuned) failed";
            return false;
        }
        return true;
    }

    void clear() {
        for (auto& kv : tuned) destroy_plan(kv.second);
        tuned.clear();
    }
    bool muted = false;  // see TextEncCudaEngine::Muted

    ~LtCacheAdapter() { clear(); }
};

// Mirrors TeIoPtrs in tf_text_enc_cuda.cuh.
struct TeIoPtrs {
    const void* ids;
    const void* types;
    const void* mask;
    void* out;
    const void* pool_w;
    const void* pool_b;
    void* pool_out;
    int64_t* facts;
    uint64_t mask_one;
    int32_t B, S, stride, n_out, l2, ticket;
    int32_t ids_i64, types_i64, mask_bytes;
};

// One pass on tensors of the caller, in the order of the caller's stream.
struct DeviceCall {
    const void* ids = nullptr;    // [B, stride]
    const void* types = nullptr;  // [B, stride] or null
    int B = 0, S = 0, stride = 0;
    bool ids_i64 = false, types_i64 = false, out_f16 = false, hidden = false;
    int l2 = 0;
    void* out = nullptr;
    const void* pool_w = nullptr;
    const void* pool_b = nullptr;
    void* pool_out = nullptr;
    cudaStream_t stream = nullptr;
    // An attention mask [B, stride] that must be all ones, if there is one: element size and bit pattern of a one.
    const void* mask = nullptr;
    int mask_bytes = 0;
    uint64_t mask_one = 0;
    bool has_pool() const { return hidden && out_f16 && pool_w && pool_out; }
};

struct TeGraphEntry {
    // The driver writes the commands of a whole graph before its first kernel starts, about 1 us per kernel. So a pass is
    // cut into a short graph that starts at once and longer ones that are launched while the card is already busy.
    std::vector<cudaGraphExec_t> parts;
    ~TeGraphEntry() {
        for (cudaGraphExec_t e : parts) cudaGraphExecDestroy(e);
    }
    cudaError_t launch(cudaStream_t stream) const {
        for (cudaGraphExec_t e : parts) {
            const cudaError_t err = cudaGraphLaunch(e, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }
};

struct TextEncCudaEngine {
    tfcuda::Context ctx;
    CUmodule mod = nullptr;
    tfcuda::DeviceWeights weights;
    LtCacheAdapter lt_cache;
    tfcuda::LeanGemm lean;    // on Turing and on a card like an L4, where the power limit sets the speed of the products
    bool lean_ready = false;  // it holds the weights of all four products of every layer
    bool lean_even = false;   // for its kernels that give every core the same share, on a newer card than Turing
    TFTextEncConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;

    int q_tile_size = 32;
    int max_q_dim = 768;
    int max_qkv_dim = 2304;
    bool has_local_rope = false;
    bool use_fp8_gemm = false;
    bool use_qkv_prep = false;
    bool qkv_bias_in_gemm = false;
    bool allow_smallm_fc1 = true;
    bool allow_smallm_qkv = true;
    int smallm_out_mode = 1; // 0: 128x64_sk, 1: 128x32x64_sk for D>=768, 2: 128x32x64_sk all D

    // Static weight offsets
    uint64_t word_emb = 0, pos_emb = 0, tt_emb = 0, emb_ln_w = 0, emb_ln_b = 0;
    uint64_t emb_proj_w = 0, emb_proj_b = 0;
    uint64_t rel_pos_bias = 0, rel_bucket_lut = 0, disentangled_lut = 0;
    uint64_t rope_inv_freq = 0, rope_inv_freq_local = 0;
    uint64_t final_norm_w = 0, final_norm_b = 0;
    uint64_t ple_proj_w = 0, ple_proj_norm_w = 0;
    uint64_t cls_dense_w = 0, cls_dense_b = 0, cls_norm_w = 0, cls_norm_b = 0;
    uint64_t cls_out_w = 0, cls_out_b = 0;
    uint64_t dense1_w = 0, dense2_w = 0;
    std::vector<LayerOffs> layers;

    // Specialized CUDA kernels
    CUfunction fn_embed_ln = nullptr;
    CUfunction fn_emb_proj_bias = nullptr;
    CUfunction fn_token_dropout = nullptr;
    CUfunction fn_qkv_rope = nullptr;
    CUfunction fn_qkv_prep = nullptr;
    CUfunction fn_flash_attn_local = nullptr;
    CUfunction fn_flash_attn_global = nullptr;
    CUfunction fn_flash_attn_hd64_bq16 = nullptr;
    CUfunction fn_flash_attn_hd32_bq16 = nullptr;
    CUfunction fn_attention_online = nullptr;
    CUfunction fn_attention_relative = nullptr;  // DeBERTa on tensor cores; null: fn_attention_online does it
    CUfunction fn_post_ln_attn = nullptr;
    CUfunction fn_post_ln_ffn_mid = nullptr;
    CUfunction fn_post_ln_ffn_last = nullptr;
    CUfunction fn_post_ln_attn_w1 = nullptr;
    CUfunction fn_post_ln_ffn_mid_w1 = nullptr;
    CUfunction fn_post_ln_ffn_both_w1 = nullptr;
    CUfunction fn_post_ln_ffn_last_w1 = nullptr;
    CUfunction fn_post_ln_attn_w1_768 = nullptr;
    CUfunction fn_post_ln_ffn_mid_w1_768 = nullptr;
    CUfunction fn_post_ln_ffn_both_w1_768 = nullptr;
    CUfunction fn_post_ln_ffn_last_w1_768 = nullptr;
    CUfunction fn_post_ln_attn_w2_1024 = nullptr;
    CUfunction fn_post_ln_ffn_mid_w2_1024 = nullptr;
    CUfunction fn_post_ln_ffn_last_w2_1024 = nullptr;
    CUfunction fn_post_ln_attn_inplace = nullptr;
    CUfunction fn_post_ln_ffn_mid_inplace = nullptr;
    CUfunction fn_post_ln_ffn_last_inplace = nullptr;
    CUfunction fn_norm_f32_to_f16 = nullptr;
    CUfunction fn_norm_final = nullptr;  // for the lean products of a pre-norm model
    CUfunction fn_prenorm_res_attn = nullptr;
    CUfunction fn_prenorm_res_ffn_mid = nullptr;
    CUfunction fn_prenorm_res_ffn_final = nullptr;
    CUfunction fn_post_rms_res_prenorm = nullptr;
    CUfunction fn_post_rms_res_tof16 = nullptr;
    CUfunction fn_post_rms_res_final = nullptr;
    CUfunction fn_ple_proj_norm = nullptr;
    CUfunction fn_ple_gate_mul = nullptr;
    CUfunction fn_bias_act = nullptr;
    CUfunction fn_gated_act = nullptr, fn_gated_act_blocked = nullptr;  // the second one for the lean FC2
    CUfunction fn_f32_to_f16 = nullptr;
    CUfunction fn_f32_to_f16_io = nullptr;
    CUfunction fn_i64_to_i32 = nullptr;
    CUfunction fn_inputs_io = nullptr;
    CUfunction fn_gather_rows = nullptr;
    CUfunction fn_copy_f32 = nullptr;
    CUfunction fn_copy_f32_io = nullptr;
    CUfunction fn_pooler_gemv_tanh_f16 = nullptr;
    CUfunction fn_pooler_gemv_tanh_f16_io = nullptr;
    CUfunction fn_pool_cls = nullptr;
    CUfunction fn_pool_mean = nullptr;
    CUfunction fn_l2_norm = nullptr;
    CUfunction fn_rerank_proj = nullptr;
    CUfunction fn_modernbert_head_norm = nullptr;
    CUfunction fn_head_linear_proj = nullptr;
    // One product compiled for two tile widths; `wide` stays empty where both widths are the same.
    struct TileKernel {
        CUfunction fn = nullptr, wide = nullptr, fine = nullptr;  // `fine`: small tiles for many rows, no parts
        CUfunction teams = nullptr;                               // one tall tile for each core, see team_tiles
        int width = 64, wide_width = 64, max_parts = 1;
    };
    TileKernel tile_qkv, tile_fc1, tile_out, tile_fc2;
    CUfunction fn_attn_k4_hd64 = nullptr, fn_attn_k4_hd32 = nullptr;
    // Products of activations in two halves, and the norms that write both halves. Null where no layer asks for them.
    CUfunction fn_two_qkv = nullptr, fn_two_qkv_rest = nullptr, fn_two_attention = nullptr, fn_two_fc1 = nullptr;
    CUfunction fn_two_sum = nullptr, fn_two_add = nullptr, fn_two_ln_attn = nullptr, fn_two_ln_ffn = nullptr, fn_two_rope = nullptr;
    CUfunction fn_fine_qkv = nullptr, fn_fine_fc1 = nullptr, fn_fine_sum = nullptr, fn_fine_add = nullptr;
    int two_bits(int l) const { return fn_two_qkv != nullptr && l < (int)cfg.two_inputs.size() ? cfg.two_inputs[l] : 0; }
    bool allow_tiles = true;
    bool slow_tensor_cores = false;  // 32 clocks per m16n8k16 instead of 16, so loads are less often the limit
    CUfunction fn_smallm_gemm_128x64_sk = nullptr;
    CUfunction fn_smallm_gemm_128x32x64_sk = nullptr;
    CUfunction fn_smallm_gemm_64x64_bias_act = nullptr;
    CUfunction fn_smallm_gemm_128x32x64_bias = nullptr;
    CUfunction fn_post_ln_attn_w1_f32 = nullptr;
    CUfunction fn_post_ln_ffn_mid_w1_f32 = nullptr;
    CUfunction fn_post_ln_ffn_last_w1_f32 = nullptr;
    CUfunction fn_splitk_post_ln_attn_w1 = nullptr;
    CUfunction fn_splitk_prenorm_attn_w1 = nullptr;
    CUfunction fn_tile_out_f16 = nullptr, fn_tile_fine_f16 = nullptr, fn_tile_fine_f32 = nullptr, fn_tile_fine_add = nullptr;
    CUfunction fn_teams_f16 = nullptr, fn_teams_f32 = nullptr, fn_teams_add = nullptr;
    bool team_tiles_on = false;  // te_tile_teams: an option until whole passes were timed on a card with half-rate tensor cores
    CUfunction fn_splitk_prenorm_ffn_mid_w1 = nullptr;
    CUfunction fn_splitk_prenorm_ffn_last_w1 = nullptr;
    CUfunction fn_splitk_post_ln_ffn_mid_w1 = nullptr;
    CUfunction fn_splitk_post_ln_ffn_last_w1 = nullptr;

    // Pinned Host + Device I/O buffers
    TextEncDynParams* h_dyn = nullptr;
    TextEncDynParams* d_dyn = nullptr;
    TeIoPtrs* d_io_ptrs = nullptr;  // the running pass, written by its first kernel for the last ones
    // The first kernel of a pass writes what it found in the attention mask here (see te_inputs_io).
    int64_t* h_facts = nullptr;
    size_t cap_facts = 0;
    int32_t ticket = 0;
    bool expect_ones = true;  // what the last mask was

    size_t cap_tok_bytes = 0, cap_cu_bytes = 0, cap_tiles_bytes = 0, cap_out_bytes = 0;
    int32_t* h_input_ids = nullptr;
    int32_t* h_tok_pos = nullptr;
    int32_t* h_tok_tt = nullptr;
    int32_t* d_input_ids = nullptr;
    int32_t* d_tok_pos = nullptr;
    int32_t* d_tok_tt = nullptr;

    int32_t* h_cu_seqlens = nullptr;
    int32_t* d_cu_seqlens = nullptr;
    int32_t* h_k_lens = nullptr;
    int32_t* d_k_lens = nullptr;

    uint32_t* h_q_tile_desc = nullptr;
    uint32_t* d_q_tile_desc = nullptr;
    // For the last layer of a CLS model: residual rows, first tile and row number of each sequence.
    void* d_res_cls = nullptr;
    void* d_cls_tiles = nullptr;
    void* d_cls_rows = nullptr;

    float* h_out = nullptr;
    float* d_out = nullptr;

    cudaEvent_t ev_caller = nullptr, ev_h2d = nullptr, ev_done = nullptr;
    cudaStream_t last_exec_stream = nullptr;  // null: no pass is under way

    // The default stream has the handle null, which would read as "no pass".
    static cudaStream_t named(cudaStream_t stream) { return stream ? stream : cudaStreamLegacy; }

    bool h2d_pending = false;
    bool meta_cache_valid = false;
    int meta_cache_B = 0, meta_cache_S = 0, meta_cache_do_l2 = -1;
    int tok_tt_zeroed_M = 0;

    // Device scratch workspace
    int cap_M = 0, cap_B = 0;
    size_t workspace_bytes = 0;
    void* d_res = nullptr;       // fp32 [M, D]
    void* d_xnorm = nullptr;     // fp16 [M, D]
    void* d_qkv = nullptr;       // fp16 [M, max_qkv_dim]
    void* d_attn = nullptr;      // fp16 [M, max_q_dim]
    void* d_delta = nullptr;     // fp16 [M, D]
    void* d_mlp = nullptr;       // fp16 [M, F]
    void* d_mlp2 = nullptr;      // fp16 [M, 2*F] (if is_gated)
    void* d_ple_all = nullptr;   // fp16 [M, L * ple_dim] (if has_ple)
    void* d_ple_tmp = nullptr;   // fp16 [M, ple_dim] (if has_ple)
    void* d_cls_f32 = nullptr;   // fp32 [B, D]
    void* d_dense_f32 = nullptr; // fp32 [B, max(D, dense1_dim, dense2_dim, output_dim)]
    void* d_smallm_sk = nullptr; // fp32 [kTileSumRows, D]: partial sums [parts, M, D] that stay in L2

    // CUDA Graph bucket cache
    std::unordered_set<TeGraphKey, TeGraphKeyHash> warmed_keys;
    std::unordered_map<TeGraphKey, std::unique_ptr<TeGraphEntry>, TeGraphKeyHash> graph_cache;
    std::list<TeGraphKey> graph_lru;
    std::unordered_map<TeGraphKey, std::list<TeGraphKey>::iterator, TeGraphKeyHash> graph_lru_pos;
    static constexpr size_t kMaxGraphEntries = 64;
    std::vector<void*> d_fc1_b_f16;
    bool fc1_b_f16_ready = false;
    std::vector<void*> d_qkv_b_f16;
    bool qkv_b_f16_ready = false;
    std::unordered_map<int, bool> gelu_bias_epi_ok;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }

    void* wptr(uint64_t byte_off) const {
        return weights.ptr_at(byte_off);
    }

    int out_cols() const {
        return (cfg.pool_mode >= HEAD_RERANK) ? cfg.num_labels : cfg.output_dim;
    }

    void clear_graphs() {
        if (last_exec_stream) {
            cudaStreamSynchronize(last_exec_stream);
            last_exec_stream = nullptr;
        }
        graph_cache.clear();
        graph_lru.clear();
        graph_lru_pos.clear();
        warmed_keys.clear();
    }

    void free_io() {
        if (h_dyn) { cudaFreeHost(h_dyn); h_dyn = nullptr; }
        if (d_dyn) { cudaFree(d_dyn); d_dyn = nullptr; }
        if (d_io_ptrs) { cudaFree(d_io_ptrs); d_io_ptrs = nullptr; }
        if (h_facts) { cudaFreeHost(h_facts); h_facts = nullptr; }
        if (h_input_ids) { cudaFreeHost(h_input_ids); h_input_ids = nullptr; }
        if (h_tok_pos) { cudaFreeHost(h_tok_pos); h_tok_pos = nullptr; }
        if (h_tok_tt) { cudaFreeHost(h_tok_tt); h_tok_tt = nullptr; }
        if (d_input_ids) { cudaFree(d_input_ids); d_input_ids = nullptr; }
        if (d_tok_pos) { cudaFree(d_tok_pos); d_tok_pos = nullptr; }
        if (d_tok_tt) { cudaFree(d_tok_tt); d_tok_tt = nullptr; }
        if (h_cu_seqlens) { cudaFreeHost(h_cu_seqlens); h_cu_seqlens = nullptr; }
        if (d_cu_seqlens) { cudaFree(d_cu_seqlens); d_cu_seqlens = nullptr; }
        if (h_k_lens) { cudaFreeHost(h_k_lens); h_k_lens = nullptr; }
        if (d_k_lens) { cudaFree(d_k_lens); d_k_lens = nullptr; }
        if (h_q_tile_desc) { cudaFreeHost(h_q_tile_desc); h_q_tile_desc = nullptr; }
        if (d_q_tile_desc) { cudaFree(d_q_tile_desc); d_q_tile_desc = nullptr; }
        if (h_out) { cudaFreeHost(h_out); h_out = nullptr; }
        if (d_out) { cudaFree(d_out); d_out = nullptr; }
        cap_tok_bytes = cap_cu_bytes = cap_tiles_bytes = cap_out_bytes = 0;
        meta_cache_valid = false;
        tok_tt_zeroed_M = 0;
    }

    void free_workspace() {
        auto cf = [](void*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_res); cf(d_xnorm); cf(d_qkv); cf(d_attn); cf(d_delta);
        cf(d_mlp); cf(d_mlp2); cf(d_ple_all); cf(d_ple_tmp);
        cf(d_cls_f32); cf(d_dense_f32); cf(d_smallm_sk);
        cf(d_res_cls); cf(d_cls_tiles); cf(d_cls_rows);
        cap_M = cap_B = 0;
        workspace_bytes = 0;
    }

    ~TextEncCudaEngine() {
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_h2d) cudaEventDestroy(ev_h2d);
        if (ev_done) cudaEventDestroy(ev_done);
        clear_graphs();
        lt_cache.clear();
        for (void* p : d_fc1_b_f16) if (p) cudaFree(p);
        d_fc1_b_f16.clear();
        for (void* p : d_qkv_b_f16) if (p) cudaFree(p);
        d_qkv_b_f16.clear();
        free_workspace();
        lean.release();
        free_io();
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }

    bool check_packed(const int32_t* cu, int B) const {
        if (!tfcommon::check_cu_seqlens(cu, B, cfg.max_seq_len, g_last_error)) return false;
        if (cfg.pool_mode == POOL_CLS ||
            (cfg.pool_mode == HEAD_RERANK &&
             (cfg.head_mode == HEAD_STANDARD || cfg.head_mode == HEAD_DEBERTA_CLS ||
              cfg.head_pool == POOL_CLS))) {
            for (int b = 0; b < B; ++b) {
                if (cu[b] == cu[b + 1]) {
                    g_last_error = "Packed input contains an empty CLS segment";
                    return false;
                }
            }
        }
        return true;
    }

    template<class T, size_t N>
    bool grow_io_group(size_t bytes, size_t& capacity, const char* label,
                       std::array<T**, N> host, std::array<T**, N> device) {
        if (bytes <= capacity) return true;
        const size_t size = std::max(bytes, capacity * 2);
        std::array<T*, N> staged_host{}, staged_device{};
        bool ok = true;
        for (size_t i = 0; i < N && ok; ++i) {
            ok = cudaMallocHost(&staged_host[i], size) == cudaSuccess &&
                 cudaMalloc(&staged_device[i], size) == cudaSuccess;
        }
        if (ok) {
            clear_graphs();
            meta_cache_valid = false;
            tok_tt_zeroed_M = 0;
            for (size_t i = 0; i < N; ++i) {
                std::swap(*host[i], staged_host[i]);
                std::swap(*device[i], staged_device[i]);
            }
            capacity = size;
        }
        for (T* ptr : staged_host) if (ptr) cudaFreeHost(ptr);
        for (T* ptr : staged_device) if (ptr) cudaFree(ptr);
        if (!ok) g_last_error = std::string("Failed to allocate ") + label + " buffers";
        return ok;
    }

    bool ensure_io_bufs(int M_need, int B_need, int tiles_need, size_t output_floats) {
        const size_t tbytes = std::max<size_t>(size_t(M_need) * sizeof(int32_t), 4096);
        const size_t cbytes = std::max<size_t>(size_t(B_need + 1) * sizeof(int32_t), 4096);
        const size_t qbytes = std::max<size_t>(size_t(tiles_need) * sizeof(uint32_t), 4096);
        const size_t obytes = std::max<size_t>(output_floats * sizeof(float), 4096);
        return grow_io_group(tbytes, cap_tok_bytes, "token I/O",
                             std::array{&h_input_ids, &h_tok_pos, &h_tok_tt},
                             std::array{&d_input_ids, &d_tok_pos, &d_tok_tt}) &&
               grow_io_group(cbytes, cap_cu_bytes, "cu_seqlens",
                             std::array{&h_cu_seqlens, &h_k_lens}, std::array{&d_cu_seqlens, &d_k_lens}) &&
               grow_io_group(qbytes, cap_tiles_bytes, "q_tile_desc",
                             std::array{&h_q_tile_desc}, std::array{&d_q_tile_desc}) &&
               grow_io_group(obytes, cap_out_bytes, "output",
                             std::array{&h_out}, std::array{&d_out});
    }

    bool ensure_workspace(int M_bucket, int B_bucket) {
        if (M_bucket <= cap_M && B_bucket <= cap_B) return true;
        // Before the release, which forgets both. Otherwise two shapes that each need more of one would rebuild every call.
        const int asked = std::max(M_bucket, cap_M), nB = std::max(B_bucket, cap_B);
        const int nM = lean_ready ? (asked + 63) / 64 * 64 : asked;  // its kernels work on whole tiles of 64 rows
        clear_graphs();
        free_workspace();

        int D = cfg.hidden_dim;
        int F = cfg.mlp_dim;

        const size_t halves = fn_two_qkv != nullptr ? 2 : 1;
        size_t tot = 0;
        auto alloc_zero = [&](void*& ptr, size_t bytes) -> bool {
            size_t b = std::max<size_t>(bytes, 4096);
            if (cudaMalloc(&ptr, b) != cudaSuccess) return false;
            // On the engine's own stream: a fill on the default stream could land after the first kernels.
            if (cudaMemsetAsync(ptr, 0, b, ctx.stream) != cudaSuccess) return false;
            tot += b;
            return true;
        };

        bool ok =
            alloc_zero(d_res,   (size_t)nM * D * 4) &&
            alloc_zero(d_xnorm, (size_t)nM * D * 2 * halves) &&
            alloc_zero(d_qkv,   (size_t)nM * max_qkv_dim * 2 * halves) &&
            alloc_zero(d_attn,  (size_t)nM * max_q_dim * 2 * halves) &&
            alloc_zero(d_delta, (size_t)nM * D * (cfg.pre_norm ? 4 : 2)) &&
            alloc_zero(d_mlp,   (size_t)nM * F * 2 * halves);
        if (ok && cfg.is_gated) {
            ok = alloc_zero(d_mlp2, (size_t)nM * (2 * F) * 2);
        }
        if (ok && cfg.has_ple) {
            ok = alloc_zero(d_ple_all, (size_t)nM * (size_t)cfg.num_layers * cfg.ple_dim * 2) &&
                 alloc_zero(d_ple_tmp, (size_t)nM * cfg.ple_dim * 2);
        }
        if (ok && (cfg.pool_mode == HEAD_RERANK || cfg.head_mode == HEAD_DENSE_PROJ))
            ok = alloc_zero(d_cls_f32, size_t(nB) * D * 4);
        if (ok && cfg.head_mode != HEAD_LINEAR && (cfg.pool_mode >= HEAD_RERANK || cfg.head_mode == HEAD_DENSE_PROJ)) {
            int max_hd = std::max({D, cfg.dense1_dim, cfg.dense2_dim, cfg.output_dim});
            ok = alloc_zero(d_dense_f32, size_t(cfg.pool_mode == HEAD_TOKEN ? nM : nB) * max_hd * 4);
        }
        if (ok && (ctx.cc_major >= 8 || fn_two_sum != nullptr) && (!cfg.pre_norm || fn_splitk_prenorm_attn_w1 != nullptr)) {
            ok = alloc_zero(d_smallm_sk, (size_t)TextEncCudaEngine::kTileSumRows * D * 4);
        }
        if (ok && reads_only_cls()) {
            std::vector<uint32_t> tiles(nB), first(nB);
            for (int b = 0; b < nB; ++b) { tiles[b] = (uint32_t)b << 16; first[b] = (uint32_t)b; }
            ok = alloc_zero(d_res_cls, size_t(nB) * D * 4) && alloc_zero(d_cls_tiles, size_t(nB) * 4) &&
                 alloc_zero(d_cls_rows, size_t(nB) * 4) &&
                 tfcuda::upload(ctx, d_cls_tiles, tiles.data(), size_t(nB) * 4) == cudaSuccess &&
                 tfcuda::upload(ctx, d_cls_rows, first.data(), size_t(nB) * 4) == cudaSuccess;
        }
        if (!ok) {
            free_workspace();
            // With nothing kept from earlier shapes, this one may still fit.
            if (asked != M_bucket || nB != B_bucket) return ensure_workspace(M_bucket, B_bucket);
            g_last_error = "cudaMalloc workspace failed";
            return false;
        }
        cap_M = nM; cap_B = nB;
        workspace_bytes = tot;
        return true;
    }

    bool launch_kernel_on(
        CUfunction fn,
        unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz,
        void** args, cudaStream_t stream, unsigned shared = 0)
    {
        CUresult r = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared, (CUstream)stream, args, nullptr);
        if (r != CUDA_SUCCESS) {
            const char* s = nullptr;
            cuGetErrorString(r, &s);
            g_last_error = std::string("cuLaunchKernel failed: ") + (s ? s : "unknown");
            return false;
        }
        return true;
    }

    bool launch_kernel(
        CUfunction fn,
        unsigned gx, unsigned gy, unsigned gz,
        unsigned bx, unsigned by, unsigned bz,
        void** args, unsigned shared = 0)
    {
        if (muted) return true;
        if (!tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, shared, args)) {
            g_last_error = ctx.last_error;
            return false;
        }
        return true;
    }

    // For the kernels that take four columns in a thread and find their row through blockDim.
    bool launch_rows(CUfunction fn, int width, int rows, void** args) {
        const tfcuda::BlockShape b = tfcuda::block_for_rows(rows, {64, 4});
        return launch_kernel(fn, ((unsigned)(width + 3) / 4 + b.x - 1) / b.x, ((unsigned)rows + b.y - 1) / b.y, 1, b.x, b.y, 1, args);
    }

    // The dense products of one layer at M rows, in FP8 where TF_TEXT_ENC_FP8 asks for it.
    bool layer_gemm(const void* A, int M, int K, const void* W, int N, void* C, cudaDataType_t dtC) {
        if (muted) return true;
        const bool ok = uses_fp8(M) ? tfcuda::lt_gemm_nt_fp8(ctx, M, N, K, A, W, dtC, C)
                                    : lt_cache.matmul_nt(ctx, A, M, K, CUDA_R_16F, W, N, CUDA_R_16F, C, dtC);
        if (!ok) g_last_error = ctx.last_error;
        return ok;
    }

    // Packs the weights of all layers for the products of tf_cuda_lean_gemm.h, or of none.
    void prepare_lean() {
        lean_even = !use_fp8_gemm && tfcuda::LeanGemm::even_pays(ctx);
        if ((cfg.is_gated ? !lean_even && fn_gated_act_blocked == nullptr : cfg.act_type != 0) || fn_two_qkv != nullptr) return;
        // A pre-norm layer without biases on its outputs: the products add to the FP32 state, and a norm reads it.
        if (cfg.pre_norm && (lean_even || fn_norm_final == nullptr || cfg.has_o_bias || cfg.has_fc2_bias)) return;
        const auto prepare = [&](const void* W, int N, int K) { return lean_even ? lean.prepare_even(ctx, W, N, K) : lean.prepare_cut(ctx, W, N, K); };
        lean_ready = true;
        for (int l = 0; l < cfg.num_layers && lean_ready; ++l) {
            const bool global = cfg.layer_is_global[l] != 0;
            const int dh = global ? cfg.global_head_dim : cfg.head_dim, q = cfg.num_heads * dh;
            const int kv = (global ? cfg.global_n_kv_heads : cfg.n_kv_heads) * dh, D = cfg.hidden_dim, F = cfg.mlp_dim;
            lean_ready = prepare(wptr(layers[l].qkv_w), q + 2 * kv, D) && prepare(wptr(layers[l].o_w), D, q) &&
                         prepare(wptr(layers[l].fc1_w), cfg.is_gated ? 2 * F : F, D) && prepare(wptr(layers[l].fc2_w), D, F);
        }
        if (!lean_ready) lean.release();
    }

    // Whether a pass of M rows takes them. The feed-forward of GTE, a GELU gate in a post-norm layer, stays with cuBLASLt for 193 to 256
    // and for 385 to 512 rows: there a text of the accuracy set came out further from FP32 than with the library in FP16
    // (gte-multilingual-base on a T4). Both kinds of products sum in FP32, so their errors differ only by the order of the sums. The
    // gates of ModernBERT and of nomic-embed-text-v1.5 (SiLU) take them for every row count: no text came out further than there.
    // Equal shares pay from some rows for each core on, and not where the tiles for few rows do.
    bool lean_takes(int M) const {
        if (lean_even) return lean_ready && !tiles_pay(M) && tfcuda::LeanGemm::even_fills(ctx, M, cfg.hidden_dim, cfg.hidden_dim);
        return lean_ready && !(cfg.is_gated && !cfg.pre_norm && cfg.act_type == 0 && ((M > 192 && M <= 256) || (M > 384 && M <= 512)));
    }

    // One of those products for the rows of this pass. Between the two of a feed-forward the activations are in blocked layout.
    bool launch_lean(tfcuda::LeanGemm::Out out, int M_bucket, tfcuda::LeanGemm::Matrix A, const void* W, tfcuda::LeanGemm::Matrix C, const void* bias = nullptr) {
        const int* rows = &((const TextEncDynParams*)d_dyn)->M_active;
        // By the tiles of 64 x 64 in the attention output, the smallest of the products. Up to 32 of them the passes are 2 % faster if eight
        // warps share every tile, and from there on the shapes for the number of cores are (models with 384, 768 and 1024 columns on a T4).
        // A gated feed-forward of a post-norm model has not been timed with them.
        lean.by_cores = (!cfg.is_gated || cfg.pre_norm) && (M_bucket + 63) / 64 * (cfg.hidden_dim / 64) > 32;
        if (muted || (lean_even ? lean.run_even(ctx, out, M_bucket, A, W, C, bias, rows) : lean.run_cut(ctx, out, M_bucket, rows, A, W, C, bias))) return true;
        g_last_error = "a product of tf_cuda_lean_gemm did not start: " + ctx.last_error;
        return false;
    }

    bool clear_rest(void* halves, int M, int D) {
        if (muted) return true;
        const size_t bytes = (size_t)M * D * 2;
        if (cudaMemsetAsync((char*)halves + bytes, 0, bytes, ctx.stream) == cudaSuccess) return true;
        g_last_error = "cudaMemsetAsync of the second halves failed";
        return false;
    }

    bool uses_fp8(int M) const { return use_fp8_gemm && M >= 2048 && (M & 15) == 0; }

    struct TilePlan { int width; int parts; double cost; };

    static constexpr int kTileRows = 512;  // rows up to which the tile products can replace cuBLASLt
    static constexpr int kTileSumRows = 8 * 256;  // rows of partial sums that d_smallm_sk holds

    // Up to 64 cores a few hundred rows already go round all cores several times, and time follows the rows and the size of the
    // tiles. This was measured with 40 and 58 cores. With more of them such products are short, and what they gain is not known.
    static constexpr int kFewCores = 64;

    // Rows of a pass. The products compute all rows of the bucket, so from 512 rows on, where they take most of the time, an octave
    // has eight steps on cards with few cores. Three are enough elsewhere: every step is a graph of its own. The step of 576 rows is
    // left out: with it a text of the accuracy set came out further from FP32 on an L4 (multilingual-e5-large, 3.0e-3, 1.7e-3 at 640).
    int row_bucket(int rows) const {
        if (rows <= 576 || ctx.sm_count > kFewCores) return next_pow2_min(rows, 16);
        int step = 64;
        while (rows > 16 * step) step *= 2;
        return (rows + step - 1) / step * step;
    }

    // Tile width and number of K parts for a product of a few hundred rows, chosen so that the blocks fill the cores.
    // The time of a core grows with its K steps times the edge of the tile, because loading limits a tile more than
    // arithmetic does. Three steps stand for the start of a block, and blocks that share a core overlap a little. The
    // constants come from all widths and parts of ten shapes of 128 rows on cards of 58 and 80 cores: the choice is the
    // best one for 11 of 20 cases and within 9% for the others.
    static TilePlan plan_tiles(int cores, int M, int N, int K, int max_parts, int fixed_width = 0) {
        TilePlan best{64, 1, 1e30};
        for (int width = 32; width <= 96; width += 16) {
            if (fixed_width && width != fixed_width) continue;
            for (int parts = 1; parts <= max_parts && parts * 64 <= K; ++parts) {
                const int blocks = ((M + 63) / 64) * ((N + width - 1) / width) * parts;
                const int waves = (blocks + cores - 1) / cores;
                const int steps = (K / 64 + parts - 1) / parts;
                const double cost = (waves > 1 ? 0.95 * waves : 1.0) * (steps + 3) * (width + 16);
                if (cost < best.cost) best = {width, parts, cost};
            }
        }
        return best;
    }

    static void plan_widths(TileKernel& k, int cores, int N, int K, int max_parts) {
        k.max_parts = max_parts;
        k.width = plan_tiles(cores, 128, N, K, max_parts).width;
        k.wide_width = plan_tiles(cores, kTileRows, N, K, std::min(max_parts, kTileSumRows / kTileRows)).width;
    }

    // Above 128 rows, only narrow products gain. A tile of 64 rows loads more bytes per multiplication than the larger
    // blocks of cuBLASLt, which fill the cores as well once the product is wide. At 768 columns, 256 and 512 rows, the
    // tiles win on a card with half-rate tensor cores (by 13% and 6% of the pass) and lose at full rate (13% and 23%).
    // At half rate they win up to 1024 rows (2 to 12%); at 2048 a model of 768 columns loses 6%.
    bool tiles_pay(int M) const { return tile_qkv.fn != nullptr && (M <= 128 || (M <= kTileRows && (cfg.hidden_dim < 768 || slow_tensor_cores)) || (slow_tensor_cores && M <= 1024)); }

    // The fused activation saves writing and reading the FC1 output once, which pays for a smaller tile longer. Measured
    // for 256 to 4096 rows: at 384 columns it wins on both kinds of card, at 768 only up to 256 rows at full rate.
    bool fused_fc1_pays(int M) const {
        return tile_fc1.fn != nullptr && M <= 4096 && (slow_tensor_cores || cfg.hidden_dim < 768 || M <= 256);
    }
    // Tiles without partial sums for the other products of large batches, where only slow tensor cores gain.
    bool whole_tiles_pay(int M) const { return slow_tensor_cores && allow_tiles && fn_tile_out_f16 != nullptr && M <= 4096; }

    // FP32 results have no kernel for wider tiles, so they need the rows that make launch_tiles take the small ones.
    bool whole_f32_pays(int M, int N) const {
        return fn_tile_fine_f32 != nullptr && ((M + 63) / 64) * ((N + 63) / 64) >= 2 * ctx.sm_count;
    }

    static constexpr int kTeamRows = 22 * 8;  // te_tile_teams: rows of its highest tile
    static constexpr unsigned kTeamShared = 2 * (kTeamRows + 8 + 64) * 32 * 3 * 2 + 64 * 4;  // bytes: stages of two teams, bias

    // Number of row tiles for te_tile_teams: the rounds over the cores times the height of a tile should be least. Two units
    // of eight rows stand for the start of a block. 0: too few rows, or widths that the kernel does not take.
    static int team_tiles(int cores, int M, int N, int K) {
        if (M < 512 || (N % 64) != 0 || (K % 64) != 0) return 0;
        const int units = (M + 7) / 8, columns = N / 64;
        int best = 0, least = INT_MAX;
        for (int tiles = (units + kTeamRows / 8 - 1) / (kTeamRows / 8); tiles <= units / 8; ++tiles) {
            const int cost = (tiles * columns + cores - 1) / cores * ((units + tiles - 1) / tiles + 2);
            if (cost < least) { best = tiles; least = cost; }
        }
        return best;
    }

    // C += A * W with FP32 values in C.
    bool add_product(const void* A, int M, int K, const void* W, int N, void* C, const TextEncDynParams* dyn = nullptr) {
        if (whole_tiles_pay(M) && whole_f32_pays(M, N) && fn_tile_fine_add != nullptr && (K % 64) == 0 && !uses_fp8(M)) {
            TileKernel k; k.fn = k.fine = fn_tile_fine_add; k.teams = fn_teams_add;
            int parts = 1;
            return launch_tiles(k, A, W, nullptr, C, M, N, K, parts, dyn);
        }
        const bool ok = lt_cache.matmul_nt(ctx, A, M, K, CUDA_R_16F, W, N, CUDA_R_16F, C, CUDA_R_32F, 1.0f, 1.0f);
        if (!ok) g_last_error = ctx.last_error;
        return ok;
    }

    // `dyn` holds the rows of the call. Without it the product takes no tiles that are cut on the card.
    bool launch_tiles(const TileKernel& k, const void* A, const void* W, const void* bias, void* C,
                      int M, int N, int K, int& parts, const TextEncDynParams* dyn = nullptr) {
        const int teams = k.teams != nullptr && dyn != nullptr ? team_tiles(ctx.sm_count, M, N, K) : 0;
        if (teams > 0) {
            parts = 1;
            void* targs[] = { &A, &W, &bias, &C, &N, &K, &dyn };
            return launch_kernel(k.teams, (unsigned)teams, (unsigned)N / 64u, 1, 256u, 1, 1, targs, kTeamShared);
        }
        const int max_parts = k.max_parts == 1 ? 1 : std::min(k.max_parts, kTileSumRows / M);
        TilePlan plan = plan_tiles(ctx.sm_count, M, N, K, max_parts, k.width);
        CUfunction fn = k.fn;
        if (k.wide != nullptr) {
            const TilePlan wide = plan_tiles(ctx.sm_count, M, N, K, max_parts, k.wide_width);
            if (wide.cost < plan.cost) { plan = wide; fn = k.wide; }
        }
        // Small tiles need two blocks for each core, or a core waits at the end of the product.
        if (k.fine != nullptr && (int64_t)((M + 63) / 64) * ((N + 63) / 64) >= 2 * (int64_t)ctx.sm_count) { plan = {64, 1, 0.0}; fn = k.fine; }
        parts = plan.parts;
        // Blocks start with x running fastest, so a group of columns takes all rows before the next group starts. Once
        // the activations are larger than L2, every group reads them from DRAM again. Bands of rows that fit prevent it
        // (BERT base with 32 texts on an A10G: 14.3 instead of 17.0 ms).
        const int tiles = (M + 63) / 64;
        const int fit = std::max(1, ctx.l2_bytes / 2 / (64 * K * 2));
        const int bands = ctx.l2_bytes > 0 ? (tiles + fit - 1) / fit : 1;
        const int band = (tiles + bands - 1) / bands;
        void* args[] = { &A, &W, &bias, &C, &M, &N, &K, &parts };
        return launch_kernel(fn, (unsigned)band, (unsigned)((N + plan.width - 1) / plan.width), (unsigned)(bands * parts), 128u, 1, 1, args);
    }

    // A product of activations in two halves. `sum` is its form that writes partial sums to `sums`, or null.
    bool launch_two(CUfunction fn, CUfunction sum, const void* A, const void* W, const void* bias, void* sums, void* C,
                    int M, int N, int K, int& parts) {
        const int tiles = (M + 63) / 64, columns = (N + 63) / 64;
        const int fit = std::max(1, ctx.l2_bytes / 2 / (64 * K * 4));  // see launch_tiles
        parts = 1;
        if (sum != nullptr && M <= kTileSumRows / 2) {
            parts = plan_tiles(ctx.sm_count, M, N, K, std::min(8, kTileSumRows / M), 64).parts;
            if (parts > 1) { fn = sum; C = sums; }
        }
        const int bands = ctx.l2_bytes > 0 ? (tiles + fit - 1) / fit : 1, band = (tiles + bands - 1) / bands;
        int at_once = tiles * columns * parts <= 4 * ctx.sm_count;  // about as many as the cores hold together
        void* args[] = { &A, &W, &bias, &C, &M, &N, &K, &parts, &d_dyn, &at_once };  // only the kernels with finer weights take the last two
        return launch_kernel(fn, (unsigned)band, (unsigned)columns, (unsigned)(bands * parts), 128u, 1, 1, args);
    }

    // res = norm(res + A * W + bias), with both halves of the result in d_xnorm. `two`: A has two halves as well.
    bool launch_two_norm(CUfunction norm, bool two, bool finer, const void* A, int M, int K, const void* W, const void* bias,
                         const void* ln_w, const void* ln_b, void* res, const TextEncDynParams* dyn) {
        int D = cfg.hidden_dim, parts = 1, none = 0;
        CUfunction add = finer ? fn_fine_add : fn_two_add, sum = finer ? fn_fine_sum : fn_two_sum;
        if (two ? !launch_two(add, sum, A, W, nullptr, d_smallm_sk, res, M, D, K, parts)
                : !add_product(A, M, K, W, D, res)) return false;
        int sums = parts > 1 ? parts : 0;
        const void* dead = nullptr;
        void* args[] = { &res, &d_smallm_sk, &bias, &ln_w, &ln_b, &d_xnorm, &dyn, &M, &sums, &cfg.ln_eps, &dead, &none, &dead, &none };
        return launch_kernel(norm, (unsigned)M, 1, 1, (unsigned)(D >> 2), 1, 1, args);
    }

    int smallm_out_splitk(int D, int K, bool use32) const {
        if (use32) {
            if (D == 384 && K == 384) return 6;
            if (D == 384 && K == 1536) return 6;
            if (D == 768 && K == 768) return 3;
            if (D == 768 && K == 3072) return 4;
            if (D == 1024 && K == 1024) return 4;
            if (D == 1024 && K == 4096) return 4;
            return 0;
        }
        if (D == 384 && K == 384) return 6;
        if (D == 384 && K == 1536) return 8;
        if (D == 768 && K == 768) return 4;
        if (D == 768 && K == 3072) return 6;
        if (D == 1024 && K == 1024) return 4;
        return 0;
    }

    bool launch_smallm_sk(const void* A, const void* W, void* C, int M, int N, int K, int split_k, bool use32) {
        void* args[] = { &A, &W, &C, &M, &N, &K, &split_k };
        if (use32) {
            return launch_kernel(fn_smallm_gemm_128x32x64_sk, (unsigned)(N / 32), (unsigned)split_k, 1, 128u, 1, 1, args);
        }
        return launch_kernel(fn_smallm_gemm_128x64_sk, (unsigned)(N / 64), (unsigned)split_k, 1, 256u, 1, 1, args);
    }

    bool launch_smallm_fc1(const void* A, const void* W, const void* bias, void* C, int M, int N, int K) {
        void* args[] = { &A, &W, &bias, &C, &M, &N, &K };
        return launch_kernel(fn_smallm_gemm_64x64_bias_act, (unsigned)(N / 32), 1, 1, 128u, 1, 1, args);
    }

    bool launch_smallm_qkv(const void* A, const void* W, const void* bias, void* C, int M, int N, int K) {
        void* args[] = { &A, &W, &bias, &C, &M, &N, &K };
        return launch_kernel(fn_smallm_gemm_128x32x64_bias, (unsigned)(N / 32), 1, 1, 128u, 1, 1, args);
    }

    int output_rows(const DeviceCall& c) const { return c.hidden || cfg.pool_mode == HEAD_TOKEN ? c.B * c.S : c.B; }

    TeIoPtrs io_of(const DeviceCall& c) const {
        TeIoPtrs io{};
        io.ids = c.ids;
        io.types = c.types;
        io.mask = c.mask;
        io.out = c.out;
        if (c.has_pool()) {
            io.pool_w = c.pool_w;
            io.pool_b = c.pool_b;
            io.pool_out = c.pool_out;
        }
        io.facts = h_facts;
        io.mask_one = c.mask_one;
        io.B = c.B;
        io.S = c.S;
        io.stride = c.stride;
        io.n_out = output_rows(c) * (c.hidden ? cfg.hidden_dim : out_cols());
        io.l2 = c.l2;
        io.ticket = ticket;
        io.ids_i64 = c.ids_i64;
        io.types_i64 = c.types_i64;
        io.mask_bytes = c.mask_bytes;
        return io;
    }

    bool launch_inputs(TeIoPtrs io, int B_bucket, int M_bucket) {
        const unsigned threads = M_bucket / B_bucket >= 2048 ? 1024u : 256u;
        void* args[] = { &io, &d_io_ptrs, &d_input_ids, &d_tok_tt, &d_tok_pos, &d_cu_seqlens, &d_q_tile_desc, &d_dyn,
                         &q_tile_size };
        return launch_kernel(fn_inputs_io, (unsigned)B_bucket, 1, 1, threads, 1, 1, args);
    }

    // Sends the launches of the engine to the stream of a caller for a while.
    struct OnStream {
        tfcuda::Context& ctx;
        cudaStream_t own;
        OnStream(tfcuda::Context& c, cudaStream_t stream) : ctx(c), own(c.stream) { ctx.stream = stream; }
        ~OnStream() { ctx.stream = own; }
    };

    // The kernels between the inputs and the first feed-forward, one launch each. A captured graph reaches the card only
    // some 10 us after its launch, so these start at once and keep the card busy until then.
    bool launch_start(const DeviceCall& c, const TeGraphKey& key) {
        return record_forward_ops(key.M_bucket, key.tiles_bucket, key.B_bucket, d_input_ids, d_tok_tt, nullptr, false,
                                  c.hidden, false, PassPart::Start);
    }

    // The scratch memory of the engine belongs to one pass at a time, also when callers use several streams.
    bool follow_last_pass(cudaStream_t stream) {
        if (last_exec_stream == nullptr || last_exec_stream == named(stream)) return true;
        if ((!ev_caller && cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming) != cudaSuccess) ||
            cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
            cudaStreamWaitEvent(stream, ev_caller, 0) != cudaSuccess) {
            g_last_error = "cannot order the caller stream after the previous pass";
            return false;
        }
        return true;
    }

    bool new_ticket(int B) {
        const size_t need = size_t(B) * sizeof(int64_t);
        if (need > cap_facts) {
            if (h_facts && last_exec_stream) cudaStreamSynchronize(last_exec_stream);  // a failed call may have left a check behind
            int64_t* mem = nullptr;
            const size_t size = std::max<size_t>(need, 4096);
            if (cudaMallocHost(&mem, size) != cudaSuccess) {
                g_last_error = "Failed to allocate the mask report";
                return false;
            }
            std::memset(mem, 0, size);
            if (h_facts) cudaFreeHost(h_facts);
            h_facts = mem;
            cap_facts = size;
        }
        // Zero stands for a refused mask, so nothing of an earlier mask can pass for this one.
        std::memset(h_facts, 0, need);
        ticket = ticket == INT32_MAX ? 1 : ticket + 1;
        return true;
    }

    int fact(int b) const { return int32_t(uint64_t(h_facts[b]) & 0xffffffffu); }

    // Waits for the facts of the running check. The card writes them early in a pass, so the pass goes on meanwhile.
    bool wait_facts(int B, cudaStream_t stream) {
        const volatile int64_t* seen = h_facts;
        uint32_t spins = 0;
        for (int b = 0; b < B; ) {
            if ((seen[b] >> 32) == ticket) { ++b; continue; }
            if (++spins % 65536u != 0) continue;
            const cudaError_t state = cudaStreamQuery(stream);
            if (state == cudaErrorNotReady) { cudaGetLastError(); continue; }
            if (state == cudaSuccess && (seen[b] >> 32) == ticket) continue;
            g_last_error = std::string("the attention mask was not reported: ") + cudaGetErrorString(state);
            return false;
        }
        return true;
    }

    bool facts_all_ones(int B, int S) {
        expect_ones = true;
        for (int b = 0; b < B; ++b) expect_ones = expect_ones && fact(b) == S;
        return expect_ones;
    }

    // Reads the mask alone, for a pass that has no captured graph yet. The rows are in h_facts afterwards.
    bool read_mask(const DeviceCall& c) {
        if (!new_ticket(c.B) || !follow_last_pass(c.stream)) return false;
        TeIoPtrs io = io_of(c);
        io.ids = nullptr;
        const OnStream on(ctx, c.stream);
        if (!launch_inputs(io, c.B, c.B * c.S)) return false;
        last_exec_stream = named(c.stream);
        return wait_facts(c.B, c.stream);
    }

    static constexpr int kModeHidden = 1, kModeKLens = 2, kModeIoInside = 4, kModeF16 = 16, kModePool = 32;

    static bool graph_sized(int M, int B) { return M <= 65536 && B <= 512; }

    // Whether a pass over B texts of S tokens gets faster when only `tokens` of them are computed. The products compute all rows
    // of a bucket, and up to 128 rows take about the same time, which is less than the gathering of the texts costs.
    bool pays_to_join(int tokens, int B, int S, int use_graph_flag) const {
        const int cells = B * S;
        if (use_graph_flag < 0 || !graph_sized(cells, B)) return cells > 128 && tokens < cells;
        return cells > 128 && row_bucket(tokens) < row_bucket(cells);
    }

    // Runs a captured pass on the caller's stream: one small copy and the graph launches.
    // Returns 0 when done, 1 when there is no such graph, 2 when the mask is not all ones (rows in h_facts), < 0 on failure.
    // A pass with a mask starts before the mask is known, and goes no further than its start unless all of it is ones.
    // After a mask with padding only its first kernel does.
    // `outputs_ok` looks at the output tensors. No kernel of the start touches them, so the card need not wait for that.
    template <class Check>
    int replay(const DeviceCall& c, Check&& outputs_ok) {
        const int M = c.B * c.S, tiles = c.B * ((c.S + q_tile_size - 1) / q_tile_size);
        if (fn_token_dropout || !graph_sized(M, c.B)) return 1;
        const int mode = kModeIoInside | (c.hidden ? kModeHidden : 0) | (c.out_f16 ? kModeF16 : 0) | (c.has_pool() ? kModePool : 0);
        const TeGraphKey key{ row_bucket(M), next_pow2_min(tiles, 1), next_pow2_min(c.B, 1), mode };
        auto it = graph_cache.find(key);
        if (it == graph_cache.end()) return 1;
        if (c.mask && !new_ticket(c.B)) return -1;
        if (!follow_last_pass(c.stream)) return -2;
        last_exec_stream = named(c.stream);
        graph_lru.splice(graph_lru.begin(), graph_lru, graph_lru_pos.find(key)->second);
        const OnStream on(ctx, c.stream);
        const bool started = launch_inputs(io_of(c), key.B_bucket, key.M_bucket);
        // This kernel leaves the layout of this [B, S] on the card, whatever the mask says.
        meta_cache_valid = started;
        meta_cache_B = c.B;
        meta_cache_S = c.S;
        meta_cache_do_l2 = c.l2;
        if (c.types || !started) tok_tt_zeroed_M = 0;
        if (!started) return -2;
        const bool ahead = !c.mask || expect_ones;
        if (ahead && !launch_start(c, key)) return -2;
        if (c.mask) {
            if (!wait_facts(c.B, c.stream)) return -2;
            if (!facts_all_ones(c.B, c.S)) return 2;
        }
        if (!ahead && !launch_start(c, key)) return -2;
        if (!outputs_ok()) return -1;
        const cudaError_t err = it->second->launch(c.stream);
        if (err != cudaSuccess) {
            g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
            return -2;
        }
        return 0;
    }

    // A graph capture can neither pack weights nor grow scratch.
    void prepare_fp8(int M) {
        if (!uses_fp8(M)) return;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerOffs& lo = layers[l];
            const bool global = cfg.layer_is_global[l] != 0;
            const int head = global ? cfg.global_head_dim : cfg.head_dim, kv_heads = global ? cfg.global_n_kv_heads : cfg.n_kv_heads;
            const int q = cfg.num_heads * head, D = cfg.hidden_dim, F = cfg.mlp_dim;
            tfcuda::prepare_fp8(ctx, M, q + 2 * kv_heads * head, D, wptr(lo.qkv_w));
            tfcuda::prepare_fp8(ctx, M, D, q, wptr(lo.o_w));
            tfcuda::prepare_fp8(ctx, M, F, D, wptr(lo.fc1_w));
            tfcuda::prepare_fp8(ctx, M, D, F, wptr(lo.fc2_w));
        }
    }

    std::vector<cudaGraph_t>* capture_parts = nullptr;  // set while a pass is captured: receives the finished parts

    bool cut_capture() {
        if (!capture_parts) return true;
        cudaGraph_t graph = nullptr;
        cudaError_t err = tfcuda::end_capture(ctx, &graph);
        if (graph) capture_parts->push_back(graph);
        if (err == cudaSuccess) err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) g_last_error = std::string("graph cut failed: ") + cudaGetErrorString(err);
        return err == cudaSuccess;
    }

    bool reads_only_cls() const {
        if (cfg.has_ple || !fn_pool_cls || cfg.pool_mode == HEAD_TOKEN) return false;
        // Finer weights are stored in the order of kernels that take all rows of a layer.
        if (cfg.num_layers > 0 && (two_bits(cfg.num_layers - 1) & kFineWeights)) return false;
        if (cfg.head_mode == HEAD_MODERNBERT_CLS || cfg.head_mode == HEAD_LINEAR) return cfg.head_pool != POOL_MEAN;
        return cfg.pool_mode != POOL_MEAN;
    }

    // While set, the launches of record_forward_ops do nothing.
    bool muted = false;
    struct Muted {
        TextEncCudaEngine& eng;
        Muted(TextEncCudaEngine& e, bool on) : eng(e) { eng.muted = eng.lt_cache.muted = on; }
        ~Muted() { eng.muted = eng.lt_cache.muted = false; }
    };

    enum class PassPart { All, Start, Rest };  // Start ends before the feed-forward of the first layer

    bool record_forward_ops(int M_bucket, int tiles_bucket, int B_bucket,
                            const void* ids, const void* types, void* output,
                            bool positioned, bool hidden_output = false, bool has_k_lens = false,
                            PassPart part = PassPart::All) {
        const Muted quiet(*this, part == PassPart::Rest);  // until the kernels that the start has launched are behind
        int D = cfg.hidden_dim;
        int F = cfg.mlp_dim;
        int H = cfg.num_heads;
        float ln_eps = cfg.ln_eps;
        float emb_scale = cfg.emb_scale;
        float softcap = cfg.attn_logit_softcap;
        unsigned ln_tpg = (D >= 1024) ? 256u : ((D >= 512) ? 128u : 64u);

        if (fn_token_dropout) {
            void* args[] = { &ids, &d_cu_seqlens, &d_tok_tt, &d_dyn, &cfg.mask_token_id };
            if (!launch_kernel(fn_token_dropout, (unsigned)B_bucket, 1, 1, 32, 1, 1, args)) return false;
            types = d_tok_tt;
        }

        // Stage 1: Unpadded Embedding Lookup (+ optional scale + optional Norm + optional emb_proj)
        {
            int E = cfg.has_emb_proj ? cfg.emb_dim : D;
            unsigned emb_tpg = (E >= 1024) ? 256u : ((E >= 512) ? 128u : 64u);
            void* p_we  = wptr(word_emb);
            void* p_pe  = wptr(cfg.has_pos_emb ? pos_emb : 0);
            void* p_te  = wptr(cfg.has_tt_emb ? tt_emb : 0);
            void* p_lw  = wptr(cfg.emb_norm ? emb_ln_w : 0);
            void* p_lb  = wptr((cfg.emb_norm && cfg.has_norm_bias) ? emb_ln_b : 0);
            int vs = cfg.vocab_size, mp = cfg.max_pos, tvs = cfg.type_vocab_size, po = cfg.pos_offset;
            void* args[] = {
                &ids, &d_tok_pos, &types,
                &p_we, &p_pe, &p_te, &p_lw, &p_lb,
                &d_res, &d_xnorm, &d_dyn,
                &M_bucket, &E, &vs, &mp, &tvs, &po, &ln_eps, &emb_scale
            };
            if (!launch_kernel(fn_embed_ln, (unsigned)M_bucket, 1, 1, emb_tpg, 1, 1, args)) return false;
            if (cfg.has_emb_proj) {
                if (!lt_cache.matmul_nt(ctx, d_xnorm, M_bucket, E, CUDA_R_16F,
                                        wptr(emb_proj_w), D, CUDA_R_16F,
                                        d_res, CUDA_R_32F, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                void* p_epb = wptr(emb_proj_b);
                void* bargs[] = { &d_res, &p_epb, &d_xnorm, &d_dyn, &D };
                if (!launch_kernel(fn_emb_proj_bias, (unsigned)M_bucket, 1, 1, ln_tpg, 1, 1, bargs)) return false;
            }
        }

        // Stage 1b: Optional EmbeddingGemma-2 PLE Precomputation (1 GEMM + 1 RMSNorm)
        if (cfg.has_ple) {
            int L = cfg.num_layers;
            int P = cfg.ple_dim;
            if (!lt_cache.matmul_nt(ctx, d_xnorm, M_bucket, D, CUDA_R_16F,
                                    wptr(ple_proj_w), L * P, CUDA_R_16F,
                                    d_ple_all, CUDA_R_16F, 1.0f, 0.0f)) {
                g_last_error = ctx.last_error; return false;
            }
            void* p_nw = wptr(ple_proj_norm_w);
            float ple_eps = cfg.ple_norm_eps;
            unsigned p_tpg = (P >= 1024) ? 256u : ((P >= 512) ? 128u : 64u);
            void* args[] = { &d_ple_all, &p_nw, &d_dyn, &L, &P, &ple_eps };
            if (!launch_kernel(fn_ple_proj_norm, (unsigned)M_bucket, (unsigned)L, 1, p_tpg, 1, 1, args)) return false;
        }

        // Stage 1c: Pre-Norm Layer 0 input norm (unless skipped, e.g. ModernBERT!)
        if (cfg.pre_norm && !cfg.layer0_skip_attn_norm) {
            void* p_lw = wptr(layers[0].ln1_w);
            void* p_lb = wptr(cfg.has_norm_bias ? layers[0].ln1_b : 0);
            void* args[] = { &d_res, &p_lw, &p_lb, &d_xnorm, &d_dyn, &D, &ln_eps };
            if (!launch_kernel(fn_norm_f32_to_f16, (unsigned)M_bucket, 1, 1, ln_tpg, 1, 1, args)) return false;
        }

        // Stage 2: L Transformer Encoder Layers
        // Where only the CLS rows are read, the last layer computes queries and FFN for those rows alone. After its
        // attention, `rows`, `res`, `attn` and `dyn` describe one row per sequence.
        const bool cls_only = !hidden_output && reads_only_cls();
        const bool rows_w1_f32_ln =
            (!cfg.pre_norm && !cfg.has_ple &&
             (M_bucket <= 256 || tiles_pay(M_bucket)) && fn_post_ln_attn_w1_f32 != nullptr &&
             (D == 384 || D == 768 || D == 1024));
        const bool use_smallm_out_32 =
            (smallm_out_mode >= 2 || (smallm_out_mode == 1 && D >= 768)) &&
            fn_smallm_gemm_128x32x64_sk != nullptr;
        const bool rows_smallm_out =
            (ctx.cc_major >= 8 && rows_w1_f32_ln &&
             (use_smallm_out_32 ? (fn_smallm_gemm_128x32x64_sk != nullptr) : (fn_smallm_gemm_128x64_sk != nullptr)) &&
             fn_splitk_post_ln_attn_w1 != nullptr && d_smallm_sk != nullptr &&
             (M_bucket <= 128 || tiles_pay(M_bucket)) && M_bucket >= 16 && !uses_fp8(M_bucket));
        const bool rows_smallm_fc1 =
            (ctx.cc_major >= 8 && allow_smallm_fc1 && (tile_fc1.fn != nullptr || fn_smallm_gemm_64x64_bias_act != nullptr) &&
             (!cfg.is_gated || (tile_fc1.fn != nullptr && (F % 4) == 0)) && (M_bucket <= 128 || tiles_pay(M_bucket) || fused_fc1_pays(M_bucket)) && M_bucket >= 16 &&
             !uses_fp8(M_bucket) && (F % 32) == 0 && (D % 64) == 0);
        const bool use_smallm_qkv_base =
            (ctx.cc_major >= 8 && allow_smallm_qkv && fn_smallm_gemm_128x32x64_bias != nullptr &&
             (M_bucket <= 128 || tiles_pay(M_bucket) || (tile_qkv.fn != nullptr && whole_tiles_pay(M_bucket))) && M_bucket >= 16 && !uses_fp8(M_bucket) && (D % 64) == 0);
        const bool rows_prenorm_sk =
            (fn_splitk_prenorm_attn_w1 != nullptr && tile_out.fn != nullptr && tile_fc2.fn != nullptr && d_smallm_sk != nullptr &&
             (M_bucket <= 128 || tiles_pay(M_bucket)) && M_bucket >= 16 && !uses_fp8(M_bucket) && (F % 64) == 0);
        const unsigned w1_f32_bx = (unsigned)(D >> 2);
        int rows = M_bucket;
        void* res = d_res;
        void* attn = d_attn;
        const TextEncDynParams* dyn = d_dyn;
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (l == 2 && !cut_capture()) return false;
            const LayerOffs& lo = layers[l];
            const bool cls_layer = cls_only && l + 1 == cfg.num_layers;
            // The kernels for a few hundred rows do not fit the one row per sequence that a CLS layer is left with.
            const bool use_w1_f32_ln = rows_w1_f32_ln && !cls_layer, use_smallm_out = rows_smallm_out && !cls_layer,
                       use_smallm_fc1 = rows_smallm_fc1 && !cls_layer;
            bool is_glob = (cfg.layer_is_global[l] != 0);
            int Dh_l = is_glob ? cfg.global_head_dim : cfg.head_dim;
            int H_kv_l = is_glob ? cfg.global_n_kv_heads : cfg.n_kv_heads;
            int q_dim_l = H * Dh_l;
            const bool use_prenorm_sk = rows_prenorm_sk && !cls_layer && (q_dim_l % 64) == 0;
            int kv_dim_l = H_kv_l * Dh_l;
            int qkv_dim_l = q_dim_l + 2 * kv_dim_l;
            float attn_scale_l = (cfg.attn_scale > 0.0f) ? cfg.attn_scale : (1.0f / std::sqrt((float)Dh_l));
            int half_win_l = (!is_glob && cfg.local_attn_window > 0) ? (cfg.local_attn_window / 2) : 0;

            const int two = two_bits(l);
            const bool two_rest = (two & kTwoRest) != 0 && !cls_layer;  // the attention gets its halves from the QKV product
            const bool finer = two_rest && (two & kFineWeights) != 0;
            const bool two_next = l + 1 < cfg.num_layers && (two_bits(l + 1) & kTwoQkv) != 0;

            using Lean = tfcuda::LeanGemm;
            const bool lean_pass = lean_takes(M_bucket);
            const bool lean_rows = lean_pass && !cls_layer;  // a CLS layer has one row per sequence after its attention
            const bool lean_fc2 = lean_rows && (!lean_even || Lean::even_fills(ctx, M_bucket, D, F));
            const bool lean_pair = lean_even && lean_fc2 && !cfg.is_gated;  // both feed-forward products in one call, band by band
            // Where they have added to the state of a pre-norm layer, only its norm is left.
            const auto norm_of_state = [&](CUfunction fn, uint64_t w, uint64_t b) {
                void* p_lw = wptr(w);
                void* p_lb = wptr(cfg.has_norm_bias ? b : 0);
                void* args[] = { &res, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                return launch_kernel(fn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args);
            };

            // 2.1 QKV GEMM
            if (lean_pass) {
                if (!launch_lean(Lean::TO_F16, M_bucket, {d_xnorm}, wptr(lo.qkv_w), {d_qkv}, qkv_bias_in_gemm && lo.qkv_b != 0 ? wptr(lo.qkv_b) : nullptr)) return false;
            } else if (two & kTwoQkv) {
                int parts = 1;
                const void* qb = (qkv_bias_in_gemm && lo.qkv_b != 0) ? wptr(lo.qkv_b) : nullptr;
                if (!launch_two(finer ? fn_fine_qkv : (two_rest ? fn_two_qkv_rest : fn_two_qkv), nullptr, d_xnorm, wptr(lo.qkv_w), qb, nullptr, d_qkv, M_bucket, qkv_dim_l, D, parts)) return false;
            } else if (use_smallm_qkv_base && (qkv_dim_l % 32) == 0) {
                const void* qb = (qkv_bias_in_gemm && lo.qkv_b != 0) ? wptr(lo.qkv_b) : nullptr;
                int parts = 1;
                if (tile_qkv.fn ? !launch_tiles(tile_qkv, d_xnorm, wptr(lo.qkv_w), qb, d_qkv, M_bucket, qkv_dim_l, D, parts, dyn)
                                : !launch_smallm_qkv(d_xnorm, wptr(lo.qkv_w), qb, d_qkv, M_bucket, qkv_dim_l, D)) return false;
            } else if (qkv_bias_in_gemm && !uses_fp8(M_bucket) &&
                (size_t)l < d_qkv_b_f16.size() && d_qkv_b_f16[l] != nullptr) {
                if (!lt_cache.matmul_nt(ctx, d_xnorm, M_bucket, D, CUDA_R_16F,
                                        wptr(lo.qkv_w), qkv_dim_l, CUDA_R_16F,
                                        d_qkv, CUDA_R_16F, 1.0f, 0.0f,
                                        CUBLASLT_EPILOGUE_BIAS, d_qkv_b_f16[l], CUDA_R_16F)) {
                    g_last_error = ctx.last_error; return false;
                }
            } else {
                if (!layer_gemm(d_xnorm, M_bucket, D, wptr(lo.qkv_w), qkv_dim_l, d_qkv, CUDA_R_16F)) return false;
            }

            if (l == 0 && part == PassPart::All && !cut_capture()) return false;

            // 2.2 Optional QKV Prep (Bias + QK/V RMSNorm + RoPE)
            if (use_qkv_prep) {
                void* p_qb  = wptr(cfg.has_qkv_bias ? lo.qkv_b : 0);
                void* p_qn  = wptr(cfg.qk_norm ? lo.q_norm_w : 0);
                void* p_kn  = wptr(cfg.qk_norm ? lo.k_norm_w : 0);
                void* p_inv = wptr((!is_glob && has_local_rope) ? rope_inv_freq_local : rope_inv_freq);
                void* args[] = { &d_qkv, &p_qb, &p_qn, &p_kn, &d_tok_pos, &p_inv, &d_dyn, &H, &H_kv_l, &Dh_l, &ln_eps };
                unsigned gy = (unsigned)((cfg.v_norm || cfg.has_qkv_bias) ? (H + 2 * H_kv_l) : (H + H_kv_l));
                unsigned bx = (unsigned)std::max(32, Dh_l / 2);
                if (!launch_kernel(fn_qkv_prep, (unsigned)M_bucket, gy, 1, bx, 1, 1, args)) return false;
            } else if (cfg.pos_mode == POS_ROPE && two_rest) {
                void* p_qb = wptr(cfg.has_qkv_bias ? lo.qkv_b : 0);
                void* p_inv = wptr((!is_glob && has_local_rope) ? rope_inv_freq_local : rope_inv_freq);
                void* args[] = { &d_qkv, &p_qb, &d_tok_pos, &p_inv, &d_dyn, &H, &Dh_l, &M_bucket };
                const unsigned by = (unsigned)std::min(4, H);
                if (!launch_kernel(fn_two_rope, (unsigned)M_bucket, ((unsigned)H + by - 1) / by, 1, (unsigned)(Dh_l / 2), by, 1, args)) return false;
            } else if (cfg.pos_mode == POS_ROPE) {
                void* p_qb  = wptr(cfg.has_qkv_bias ? lo.qkv_b : 0);
                void* p_inv = wptr((!is_glob && has_local_rope) ? rope_inv_freq_local : rope_inv_freq);
                void* args[] = { &d_qkv, &p_qb, &d_tok_pos, &p_inv, &d_dyn, &H, &Dh_l };
                unsigned by = (unsigned)std::min(4, H);
                unsigned gy = (unsigned)((H + (int)by - 1) / (int)by);
                if (!launch_kernel(fn_qkv_rope, (unsigned)M_bucket, gy, 1, (unsigned)(Dh_l / 2), by, 1, args)) return false;
            }

            // 2.3 Unpadded Tensor-Core FlashAttention-2 (Flat Q-Tile Worklist!)
            {
                void* p_qb  = wptr((cfg.has_qkv_bias && !qkv_bias_in_gemm) ? lo.qkv_b : 0);
                void* p_rb  = wptr(cfg.pos_mode == POS_MPNET ? rel_pos_bias : 0);
                void* p_lut = wptr(cfg.pos_mode == POS_MPNET ? rel_bucket_lut : 0);
                void* p_klens = has_k_lens ? (void*)d_k_lens : nullptr;
                void* tile_desc = cls_layer ? d_cls_tiles : (void*)d_q_tile_desc;
                const TextEncDynParams* tile_dyn = cls_layer ? d_dyn + 1 : d_dyn;
                const int n_tiles = cls_layer ? B_bucket : tiles_bucket;
                CUfunction fa_fn = is_glob ? fn_flash_attn_global : fn_flash_attn_local;
                if (online_attention(Dh_l, cfg.pos_mode) || (positioned && half_win_l > 0)) {
                    int center = cfg.pos_mode == POS_DISENTANGLED ? cfg.max_pos - 1 : -1;
                    void* relative = wptr(lo.relative_qk);
                    void* lut = wptr(disentangled_lut);
                    void* shift = lo.relative_shift != 0 ? wptr(lo.relative_shift) : nullptr;  // offset 0 is the start of the weights
                    if (fn_attention_relative != nullptr && !positioned && half_win_l == 0) {
                        int lo_rows = two_rest ? M_bucket : 0;
                        void* rest = wptr(lo.relative_rest);
                        void* rargs[] = { &d_qkv, &p_qb, &d_cu_seqlens, &tile_desc, &relative, &rest, &lut, &shift, &d_attn, &tile_dyn,
                                          &H, &attn_scale_l, &center, &p_klens, &lo_rows };
                        if (!launch_kernel(two_rest ? fn_two_attention : fn_attention_relative, (unsigned)n_tiles, (unsigned)H, 1, 128, 1, 1, rargs)) return false;
                    } else {
                        void* args[] = { &d_qkv, &p_qb, &d_cu_seqlens, &tile_desc, &relative, &lut,
                                         &d_attn, &tile_dyn, &H, &H_kv_l, &Dh_l, &attn_scale_l, &half_win_l,
                                         &softcap, &center, &q_tile_size, &d_tok_pos, &p_klens, &shift };
                        if (!launch_kernel(fn_attention_online, (unsigned)n_tiles, (unsigned)H, 1, 128, 1, 1, args, 32u * Dh_l)) return false;
                        // This one writes no second half, and an old one must not be added.
                        if (two_rest && !clear_rest(d_attn, M_bucket, q_dim_l)) return false;
                    }
                } else if (two_rest) {
                    void* args[] = { &d_qkv, &p_qb, &d_cu_seqlens, &tile_desc, &d_attn, &tile_dyn, &H, &attn_scale_l, &p_klens, &M_bucket };
                    if (!launch_kernel(fn_two_attention, (unsigned)(n_tiles * 2), (unsigned)H, 1, 128, 1, 1, args)) return false;
                } else {
                    void* packed_positions = positioned ? d_tok_pos : nullptr;
                    void* args[] = {
                        &d_qkv, &p_qb, &d_cu_seqlens, &tile_desc, &p_rb, &p_lut,
                        &d_attn, &tile_dyn, &H, &H_kv_l, &attn_scale_l, &half_win_l, &softcap, &packed_positions, &p_klens
                    };
                    const bool use_bq16 =
                        (!cls_layer && q_tile_size == 64 && M_bucket <= 256 && n_tiles * 4 <= 65535 &&
                         ((Dh_l == 64 && fn_flash_attn_hd64_bq16 != nullptr) ||
                          (Dh_l == 32 && fn_flash_attn_hd32_bq16 != nullptr)));
                    if (use_bq16) {
                        CUfunction k4_fn = half_win_l > 0 ? nullptr : (Dh_l == 64 ? fn_attn_k4_hd64 : fn_attn_k4_hd32);
                        CUfunction bq16_fn = (Dh_l == 64) ? fn_flash_attn_hd64_bq16 : fn_flash_attn_hd32_bq16;
                        if (!launch_kernel(k4_fn ? k4_fn : bq16_fn, (unsigned)(n_tiles * 4), (unsigned)H, 1, k4_fn ? 128u : 32u, 1, 1, args)) return false;
                    } else {
                        unsigned fa_bx = (Dh_l == 512) ? 256u : ((Dh_l >= 128 || q_tile_size == 64) ? 128u : 64u);
                        if (!launch_kernel(fa_fn, (unsigned)n_tiles, (unsigned)H, 1, fa_bx, 1, 1, args)) return false;
                    }
                }
            }

            if (cls_layer) {  // the attention has read d_qkv, so the CLS rows of its output fit there
                int q_floats = q_dim_l / 2, no_l2 = 1;
                void* attn_args[] = { &d_attn, &d_cu_seqlens, &d_qkv, &d_dyn, &q_floats, &no_l2 };
                void* res_args[] = { &d_res, &d_cu_seqlens, &d_res_cls, &d_dyn, &D, &no_l2 };
                rows = B_bucket;
                if (B_bucket > 1) {  // the row of a single sequence is the first one already
                    if (!launch_kernel(fn_pool_cls, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, attn_args) ||
                        !launch_kernel(fn_pool_cls, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, res_args)) return false;
                    res = d_res_cls;
                    attn = d_qkv;
                }
                dyn = d_dyn + 1;
            }

            // 2.4 Output Projection GEMM & 2.5 Attention Residual + Norm
            const int out_sk = (use_smallm_out && q_dim_l == D) ? smallm_out_splitk(D, q_dim_l, use_smallm_out_32) : 0;
            const bool post_ln_inplace =
                (!cfg.pre_norm && !uses_fp8(rows) && !use_w1_f32_ln &&
                 (!cfg.has_tt_emb || fn_two_qkv != nullptr ||  // the finer layers need the FP32 residual
                  (!cfg.has_emb_proj && cfg.pos_offset == 0 && cfg.hidden_dim == 768 && l < 2) ||
                  ((cfg.hidden_dim >= 1024 || cfg.num_layers >= 24) && l < 2)));
            const bool norm_of_two_rows =
                (!cfg.pre_norm && !post_ln_inplace && !use_w1_f32_ln && !cls_layer &&
                 D == 1024 && !cfg.has_emb_proj);
            const bool fp16_post_res =
                (!cfg.pre_norm && !post_ln_inplace && !use_w1_f32_ln && !cls_layer &&
                 (D <= 512 || (D == 768 && rows > kTileRows && l >= 2)) && (D & 3) == 0 && cfg.num_layers <= 12 && !cfg.has_emb_proj);
            const bool fp16_post_res_wide = fp16_post_res && D > 512;
            cudaDataType_t delta_dt = cfg.pre_norm ? CUDA_R_32F : CUDA_R_16F;
            if (two_rest) {
                if (!launch_two_norm(fn_two_ln_attn, true, finer, attn, rows, q_dim_l, wptr(lo.o_w), wptr(cfg.has_o_bias ? lo.o_b : 0),
                                     wptr(lo.ln1_w), wptr(lo.ln1_b), res, dyn)) return false;
            } else if (out_sk > 0) {
                int sk = out_sk;
                if (tile_out.fn ? !launch_tiles(tile_out, attn, wptr(lo.o_w), nullptr, d_smallm_sk, rows, D, q_dim_l, sk)
                                : !launch_smallm_sk(attn, wptr(lo.o_w), d_smallm_sk, rows, D, q_dim_l, sk, use_smallm_out_32)) return false;
                void* p_ob = wptr(cfg.has_o_bias ? lo.o_b : 0);
                void* p_lw = wptr(lo.ln1_w);
                void* p_lb = wptr(lo.ln1_b);
                // Whole lines of 128 bytes only: the norm drops them row by row.
                int qkv_row = (qkv_dim_l % 64) == 0 ? qkv_dim_l * 2 : 0, attn_row = (q_dim_l % 64) == 0 ? q_dim_l * 2 : 0;
                void* args[] = { &res, &d_smallm_sk, &p_ob, &p_lw, &p_lb, &d_xnorm, &dyn, &rows, &sk, &ln_eps,
                                 &d_qkv, &qkv_row, &attn, &attn_row };
                if (!launch_kernel(fn_splitk_post_ln_attn_w1, (unsigned)rows, 1, 1, w1_f32_bx, 1, 1, args)) return false;
            } else if (use_prenorm_sk) {
                int sk = 1;
                if (!launch_tiles(tile_out, attn, wptr(lo.o_w), nullptr, d_smallm_sk, rows, D, q_dim_l, sk)) return false;
                void* p_ob = wptr(cfg.has_o_bias ? lo.o_b : 0);
                void* p_lw = wptr(lo.ln2_w);
                void* p_lb = wptr(cfg.has_norm_bias ? lo.ln2_b : 0);
                int qkv_row = (qkv_dim_l % 64) == 0 ? qkv_dim_l * 2 : 0, attn_row = q_dim_l * 2;
                void* args[] = { &res, &d_smallm_sk, &p_ob, &p_lw, &p_lb, &d_xnorm, &dyn, &rows, &sk, &ln_eps,
                                 &d_qkv, &qkv_row, &attn, &attn_row };
                if (!launch_kernel(fn_splitk_prenorm_attn_w1, (unsigned)rows, 1, 1, w1_f32_bx, 1, 1, args)) return false;
            } else if (post_ln_inplace) {
                if (!(lean_rows ? launch_lean(Lean::ADD_F32, rows, {attn}, wptr(lo.o_w), {res}) : add_product(attn, rows, q_dim_l, wptr(lo.o_w), D, res, dyn))) return false;
                void* p_ob = wptr(cfg.has_o_bias ? lo.o_b : 0);
                void* p_lw = wptr(lo.ln1_w);
                void* p_lb = wptr(lo.ln1_b);
                void* args[] = { &res, &p_ob, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                if (!launch_kernel(fn_post_ln_attn_inplace, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
            } else if (cfg.pre_norm && lean_rows) {
                if (!launch_lean(Lean::ADD_F32, rows, {attn}, wptr(lo.o_w), {res}) || !norm_of_state(fn_norm_f32_to_f16, lo.ln2_w, lo.ln2_b)) return false;
            } else {
                int whole = 1;
                if (lean_rows) {
                    if (!launch_lean(Lean::TO_F16, rows, {attn}, wptr(lo.o_w), {d_delta})) return false;
                } else if (whole_tiles_pay(rows) && rows >= 256 && !uses_fp8(rows) && !cls_layer && (q_dim_l % 64) == 0 &&
                    (delta_dt == CUDA_R_16F || whole_f32_pays(rows, D))) {
                    TileKernel k; k.fn = fn_tile_out_f16; k.width = 96;
                    k.fine = delta_dt == CUDA_R_16F ? fn_tile_fine_f16 : fn_tile_fine_f32;
                    k.teams = delta_dt == CUDA_R_16F ? fn_teams_f16 : fn_teams_f32;
                    if (!launch_tiles(k, attn, wptr(lo.o_w), nullptr, d_delta, rows, D, q_dim_l, whole, dyn)) return false;
                } else if (!layer_gemm(attn, rows, q_dim_l, wptr(lo.o_w), D, d_delta, delta_dt)) return false;
                if (!cfg.pre_norm) {
                    void* p_ob  = wptr(cfg.has_o_bias ? lo.o_b : 0);
                    void* p_lw  = wptr(lo.ln1_w);
                    void* p_lb  = wptr(lo.ln1_b);
                    if (use_w1_f32_ln) {
                        int sk1 = 1;
                        void* wargs[] = { &res, &d_delta, &p_ob, &p_lw, &p_lb, &d_xnorm, &dyn, &rows, &sk1, &ln_eps };
                        if (!launch_kernel(fn_post_ln_attn_w1_f32, (unsigned)rows, 1, 1, w1_f32_bx, 1, 1, wargs)) return false;
                    } else {
                        void* args[] = { &res, &d_delta, &p_ob, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                        if (norm_of_two_rows) {
                            if (!launch_kernel(fn_post_ln_attn_w2_1024, ((unsigned)rows + 1u) / 2u, 1, 1, 128u, 1, 1, args)) return false;
                        } else if (fp16_post_res) {
                            CUfunction fn = fp16_post_res_wide ? fn_post_ln_attn_w1_768 : fn_post_ln_attn_w1;
                            if (!launch_kernel(fn, ((unsigned)rows + 3u) / 4u, 1, 1, 128u, 1, 1, args)) return false;
                        } else {
                            if (!launch_kernel(fn_post_ln_attn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                        }
                    }
                } else if (cfg.post_attn_norm) {
                    void* p_pw = wptr(lo.post_attn_norm_w);
                    void* p_nw = wptr(lo.ln2_w);
                    float one = 1.0f;
                    void* args[] = { &res, &d_delta, &p_pw, &p_nw, &d_xnorm, &dyn, &D, &ln_eps, &one };
                    if (!launch_kernel(fn_post_rms_res_prenorm, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                } else {
                    void* p_ob  = wptr(cfg.has_o_bias ? lo.o_b : 0);
                    void* p_lw  = wptr(lo.ln2_w);
                    void* p_lb  = wptr(cfg.has_norm_bias ? lo.ln2_b : 0);
                    void* args[] = { &res, &d_delta, &p_ob, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                    if (!launch_kernel(fn_prenorm_res_attn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                }
            }

            if (l == 0 && part == PassPart::Start) return true;
            muted = lt_cache.muted = false;

            // 2.6 FFN Sublayer (Standard vs Gated SwiGLU / GEGLU / GEGLU_TANH)
            if (two_rest) {
                int parts = 1;
                const void* fb = (cfg.has_fc1_bias && lo.fc1_b != 0) ? wptr(lo.fc1_b) : nullptr;
                if (!launch_two(finer ? fn_fine_fc1 : fn_two_fc1, nullptr, d_xnorm, wptr(lo.fc1_w), fb, nullptr, d_mlp, rows, cfg.is_gated ? 2 * F : F, D, parts)) return false;
            } else if (lean_pair) {
                if (!muted && !lean.run_even_pair(ctx, post_ln_inplace ? Lean::ADD_F32 : Lean::TO_F16, rows, d_xnorm, wptr(lo.fc1_w), cfg.has_fc1_bias ? wptr(lo.fc1_b) : nullptr,
                                                  d_mlp, wptr(lo.fc2_w), post_ln_inplace ? res : d_delta, &((const TextEncDynParams*)d_dyn)->M_active)) {
                    g_last_error = "the feed-forward products of tf_cuda_lean_gemm did not start: " + ctx.last_error;
                    return false;
                }
            } else if (lean_rows && !cfg.is_gated) {
                if (!launch_lean(Lean::TO_F16_GELU, rows, {d_xnorm}, wptr(lo.fc1_w), {d_mlp, !lean_even}, cfg.has_fc1_bias ? wptr(lo.fc1_b) : nullptr)) return false;
            } else if (cfg.is_gated && (lean_rows || !use_smallm_fc1)) {
                if (lean_rows) {
                    if (!launch_lean(Lean::TO_F16, rows, {d_xnorm}, wptr(lo.fc1_w), {d_mlp2})) return false;
                } else if (!lt_cache.matmul_nt(ctx, d_xnorm, rows, D, CUDA_R_16F,
                                               wptr(lo.fc1_w), 2 * F, CUDA_R_16F,
                                               d_mlp2, CUDA_R_16F, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                void* p_fb = wptr(cfg.has_fc1_bias ? lo.fc1_b : 0);
                void* args[] = { &d_mlp2, &p_fb, &d_mlp, &dyn, &F };
                if (!launch_rows(lean_rows && !lean_even ? fn_gated_act_blocked : fn_gated_act, F, rows, args)) return false;
            } else if (use_smallm_fc1) {
                const void* fb = (cfg.has_fc1_bias && lo.fc1_b != 0) ? wptr(lo.fc1_b) : nullptr;
                int parts = 1;
                if (tile_fc1.fn ? !launch_tiles(tile_fc1, d_xnorm, wptr(lo.fc1_w), fb, d_mlp, rows, cfg.is_gated ? 2 * F : F, D, parts, dyn)
                                : !launch_smallm_fc1(d_xnorm, wptr(lo.fc1_w), fb, d_mlp, rows, F, D)) return false;
            } else {
                bool use_gelu_epi = false;
                if (rows >= 512 && (size_t)l < d_fc1_b_f16.size() && d_fc1_b_f16[l] != nullptr) {
                    auto eit = gelu_bias_epi_ok.find(rows);
                    if (eit == gelu_bias_epi_ok.end()) {
                        bool sup = tfcuda::lt_gemm_nt_supports_epilogue(
                            ctx, rows, F, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F,
                            CUBLASLT_EPILOGUE_GELU_BIAS);
                        gelu_bias_epi_ok[rows] = sup;
                        use_gelu_epi = sup;
                    } else {
                        use_gelu_epi = eit->second;
                    }
                }
                if (use_gelu_epi && !uses_fp8(rows)) {
                    if (!lt_cache.matmul_nt(ctx, d_xnorm, rows, D, CUDA_R_16F,
                                            wptr(lo.fc1_w), F, CUDA_R_16F,
                                            d_mlp, CUDA_R_16F, 1.0f, 0.0f,
                                            CUBLASLT_EPILOGUE_GELU_BIAS, d_fc1_b_f16[l], CUDA_R_16F)) {
                        g_last_error = ctx.last_error; return false;
                    }
                } else {
                    if (!layer_gemm(d_xnorm, rows, D, wptr(lo.fc1_w), F, d_mlp, CUDA_R_16F)) return false;
                    void* p_fb = wptr(cfg.has_fc1_bias ? lo.fc1_b : 0);
                    void* args[] = { &d_mlp, &p_fb, &dyn, &F };
                    if (!launch_rows(fn_bias_act, ((F & 7) == 0) ? (F / 2) : F, rows, args)) return false;
                }
            }

            // 2.7 FFN Residual + Norm (+ optional PLE + LayerScalar)
            bool has_next = (l + 1 < cfg.num_layers);
            const int fc2_sk = use_smallm_out ? smallm_out_splitk(D, F, use_smallm_out_32) : 0;
            if (two_rest || (two_next && fc2_sk == 0)) {
                CUfunction norm = two_next ? fn_two_ln_ffn : (has_next ? fn_splitk_post_ln_ffn_mid_w1 : fn_splitk_post_ln_ffn_last_w1);
                if (!launch_two_norm(norm, two_rest, finer, d_mlp, rows, F, wptr(lo.fc2_w), wptr(cfg.has_fc2_bias ? lo.fc2_b : 0),
                                     wptr(lo.ln2_w), wptr(lo.ln2_b), res, dyn)) return false;
            } else if (fc2_sk > 0) {
                int sk = fc2_sk;
                if (tile_fc2.fn ? !launch_tiles(tile_fc2, d_mlp, wptr(lo.fc2_w), nullptr, d_smallm_sk, rows, D, F, sk)
                                : !launch_smallm_sk(d_mlp, wptr(lo.fc2_w), d_smallm_sk, rows, D, F, sk, use_smallm_out_32)) return false;
                void* p_f2b = wptr(cfg.has_fc2_bias ? lo.fc2_b : 0);
                void* p_lw  = wptr(lo.ln2_w);
                void* p_lb  = wptr(lo.ln2_b);
                int mlp_row = (F % 64) == 0 ? F * 2 : 0, none = 0;
                void* args[] = { &res, &d_smallm_sk, &p_f2b, &p_lw, &p_lb, &d_xnorm, &dyn, &rows, &sk, &ln_eps,
                                 &d_mlp, &mlp_row, &d_mlp, &none };
                CUfunction fn = two_next ? fn_two_ln_ffn : (has_next ? fn_splitk_post_ln_ffn_mid_w1 : fn_splitk_post_ln_ffn_last_w1);
                if (!launch_kernel(fn, (unsigned)rows, 1, 1, w1_f32_bx, 1, 1, args)) return false;
            } else if (use_prenorm_sk) {
                int sk = 1;
                if (!launch_tiles(tile_fc2, d_mlp, wptr(lo.fc2_w), nullptr, d_smallm_sk, rows, D, F, sk)) return false;
                void* p_f2b = wptr(cfg.has_fc2_bias ? lo.fc2_b : 0);
                void* p_lw  = wptr(has_next ? layers[l + 1].ln1_w : final_norm_w);
                void* p_lb  = wptr(cfg.has_norm_bias ? (has_next ? layers[l + 1].ln1_b : final_norm_b) : 0);
                int mlp_row = F * 2, none = 0;
                void* args[] = { &res, &d_smallm_sk, &p_f2b, &p_lw, &p_lb, &d_xnorm, &dyn, &rows, &sk, &ln_eps,
                                 &d_mlp, &mlp_row, &d_mlp, &none };
                if (!launch_kernel(has_next ? fn_splitk_prenorm_ffn_mid_w1 : fn_splitk_prenorm_ffn_last_w1, (unsigned)rows, 1, 1,
                                   w1_f32_bx, 1, 1, args)) return false;
            } else if (post_ln_inplace) {
                if (!(lean_pair || (lean_fc2 ? launch_lean(Lean::ADD_F32, rows, {d_mlp, !lean_even}, wptr(lo.fc2_w), {res})
                                             : add_product(d_mlp, rows, F, wptr(lo.fc2_w), D, res, dyn)))) return false;
                void* p_f2b = wptr(cfg.has_fc2_bias ? lo.fc2_b : 0);
                void* p_lw  = wptr(lo.ln2_w);
                void* p_lb  = wptr(lo.ln2_b);
                void* args[] = { &res, &p_f2b, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                CUfunction fn = has_next ? fn_post_ln_ffn_mid_inplace : fn_post_ln_ffn_last_inplace;
                if (!launch_kernel(fn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
            } else if (cfg.pre_norm && lean_fc2) {
                if (!launch_lean(Lean::ADD_F32, rows, {d_mlp, true}, wptr(lo.fc2_w), {res}) ||
                    !(has_next ? norm_of_state(fn_norm_f32_to_f16, layers[l + 1].ln1_w, layers[l + 1].ln1_b)
                               : norm_of_state(fn_norm_final, final_norm_w, final_norm_b))) return false;
            } else {
                int whole = 1;
                if (lean_pair) {
                    // done with FC1
                } else if (lean_fc2) {
                    if (!launch_lean(Lean::TO_F16, rows, {d_mlp, !lean_even}, wptr(lo.fc2_w), {d_delta})) return false;
                } else if (whole_tiles_pay(rows) && rows >= 256 && !uses_fp8(rows) && !cls_layer && (F % 64) == 0 &&
                    (delta_dt == CUDA_R_16F || whole_f32_pays(rows, D))) {
                    TileKernel k; k.fn = fn_tile_out_f16; k.width = 96;
                    k.fine = delta_dt == CUDA_R_16F ? fn_tile_fine_f16 : fn_tile_fine_f32;
                    k.teams = delta_dt == CUDA_R_16F ? fn_teams_f16 : fn_teams_f32;
                    if (!launch_tiles(k, d_mlp, wptr(lo.fc2_w), nullptr, d_delta, rows, D, F, whole, dyn)) return false;
                } else if (!layer_gemm(d_mlp, rows, F, wptr(lo.fc2_w), D, d_delta, delta_dt)) return false;
                if (!cfg.pre_norm) {
                    void* p_f2b = wptr(cfg.has_fc2_bias ? lo.fc2_b : 0);
                    void* p_lw  = wptr(lo.ln2_w);
                    void* p_lb  = wptr(lo.ln2_b);
                    if (use_w1_f32_ln) {
                        int sk1 = 1;
                        void* wargs[] = { &res, &d_delta, &p_f2b, &p_lw, &p_lb, &d_xnorm, &dyn, &rows, &sk1, &ln_eps };
                        CUfunction fn = has_next ? fn_post_ln_ffn_mid_w1_f32 : fn_post_ln_ffn_last_w1_f32;
                        if (!launch_kernel(fn, (unsigned)rows, 1, 1, w1_f32_bx, 1, 1, wargs)) return false;
                    } else {
                        void* args[] = { &res, &d_delta, &p_f2b, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                        if (norm_of_two_rows) {
                            CUfunction fn = has_next ? fn_post_ln_ffn_mid_w2_1024 : fn_post_ln_ffn_last_w2_1024;
                            if (!launch_kernel(fn, ((unsigned)rows + 1u) / 2u, 1, 1, 128u, 1, 1, args)) return false;
                        } else if (fp16_post_res) {
                            const bool need_f32_for_cls = cls_only && (l + 2 == cfg.num_layers);
                            CUfunction fn = fp16_post_res_wide
                                ? (!has_next ? fn_post_ln_ffn_last_w1_768
                                             : (need_f32_for_cls ? fn_post_ln_ffn_both_w1_768 : fn_post_ln_ffn_mid_w1_768))
                                : (!has_next ? fn_post_ln_ffn_last_w1
                                             : (need_f32_for_cls ? fn_post_ln_ffn_both_w1 : fn_post_ln_ffn_mid_w1));
                            if (!launch_kernel(fn, ((unsigned)rows + 3u) / 4u, 1, 1, 128u, 1, 1, args)) return false;
                        } else {
                            CUfunction fn = has_next ? fn_post_ln_ffn_mid : fn_post_ln_ffn_last;
                            if (!launch_kernel(fn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                        }
                    }
                } else if (cfg.has_ple) {
                    // EmbeddingGemma-2: post_ffn_norm + res -> xnorm -> PLE gate/mul/proj -> post_ple_norm + res * scalar + next ln1/final_norm
                    {
                        void* p_pw = wptr(lo.post_ffn_norm_w);
                        void* p_nw = wptr(0);
                        float one = 1.0f;
                        void* args[] = { &res, &d_delta, &p_pw, &p_nw, &d_xnorm, &dyn, &D, &ln_eps, &one };
                        if (!launch_kernel(fn_post_rms_res_tof16, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                    }
                    int P = cfg.ple_dim;
                    int L = cfg.num_layers;
                    if (!lt_cache.matmul_nt(ctx, d_xnorm, rows, D, CUDA_R_16F,
                                            wptr(lo.ple_gate_w), P, CUDA_R_16F,
                                            d_ple_tmp, CUDA_R_16F, 1.0f, 0.0f)) {
                        g_last_error = ctx.last_error; return false;
                    }
                    {
                        int li = l;
                        void* args[] = { &d_ple_tmp, &d_ple_all, &dyn, &li, &L, &P };
                        if (!launch_rows(fn_ple_gate_mul, P, rows, args)) return false;
                    }
                    if (!lt_cache.matmul_nt(ctx, d_ple_tmp, rows, P, CUDA_R_16F,
                                            wptr(lo.ple_out_w), D, CUDA_R_16F,
                                            d_delta, delta_dt, 1.0f, 0.0f)) {
                        g_last_error = ctx.last_error; return false;
                    }
                    {
                        void* p_pw = wptr(lo.ple_norm_w);
                        void* p_nw = wptr(has_next ? layers[l + 1].ln1_w : final_norm_w);
                        float lsc = cfg.has_layer_scalar ? cfg.layer_scalars[l] : 1.0f;
                        void* args[] = { &res, &d_delta, &p_pw, &p_nw, &d_xnorm, &dyn, &D, &ln_eps, &lsc };
                        CUfunction fn = has_next ? fn_post_rms_res_prenorm : fn_post_rms_res_final;
                        if (!launch_kernel(fn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                    }
                } else if (cfg.post_ffn_norm) {
                    void* p_pw = wptr(lo.post_ffn_norm_w);
                    void* p_nw = wptr(has_next ? layers[l + 1].ln1_w : final_norm_w);
                    float lsc = cfg.has_layer_scalar ? cfg.layer_scalars[l] : 1.0f;
                    void* args[] = { &res, &d_delta, &p_pw, &p_nw, &d_xnorm, &dyn, &D, &ln_eps, &lsc };
                    CUfunction fn = has_next ? fn_post_rms_res_prenorm : fn_post_rms_res_final;
                    if (!launch_kernel(fn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                } else {
                    void* p_f2b = wptr(cfg.has_fc2_bias ? lo.fc2_b : 0);
                    void* p_lw  = wptr(has_next ? layers[l + 1].ln1_w : final_norm_w);
                    void* p_lb  = wptr(cfg.has_norm_bias ? (has_next ? layers[l + 1].ln1_b : final_norm_b) : 0);
                    void* args[] = { &res, &d_delta, &p_f2b, &p_lw, &p_lb, &d_xnorm, &dyn, &D, &ln_eps };
                    CUfunction fn = has_next ? fn_prenorm_res_ffn_mid : fn_prenorm_res_ffn_final;
                    if (!launch_kernel(fn, (unsigned)rows, 1, 1, ln_tpg, 1, 1, args)) return false;
                }
            }
        }

        if (hidden_output) {
            return true;
        }

        void* cls_index = cls_only ? d_cls_rows : (void*)d_cu_seqlens;

        // Stage 3: Pooling / Classification / Dense Projection Head
        if (cfg.head_mode == HEAD_MODERNBERT_CLS || cfg.head_mode == HEAD_LINEAR) {
            const bool token = cfg.pool_mode == HEAD_TOKEN;
            const int n_rows = token ? M_bucket : B_bucket;
            void* values = token || cls_only ? res : d_cls_f32;
            int force_no_l2 = 1;
            if (!token && !cls_only) {
                void* args[] = { &res, &cls_index, &d_cls_f32, &d_dyn, &D, &force_no_l2 };
                CUfunction pfn = (cfg.head_pool == POOL_MEAN) ? fn_pool_mean : fn_pool_cls;
                if (!launch_kernel(pfn, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, args)) return false;
            }
            if (cfg.head_mode == HEAD_MODERNBERT_CLS) {
                if (!lt_cache.matmul_nt(ctx, values, n_rows, D, CUDA_R_32F,
                                    wptr(cls_dense_w), D, CUDA_R_32F,
                                    d_dense_f32, CUDA_R_32F, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                values = d_dense_f32;
                void* p_db = wptr(cfg.has_cls_dense_bias ? cls_dense_b : 0);
                void* p_nw = wptr(cls_norm_w);
                void* p_nb = wptr(cfg.has_norm_bias ? cls_norm_b : 0);
                void* args[] = { &d_dense_f32, &p_db, &p_nw, &p_nb, &d_dyn, &D, &ln_eps };
                if (!launch_kernel(fn_modernbert_head_norm, (unsigned)n_rows, 1, 1, ln_tpg, 1, 1, args)) return false;
            }
            {
                void* p_ow = wptr(cls_out_w);
                void* p_ob = wptr(cls_out_b);
                int nlab = cfg.num_labels;
                void* args[] = { &values, &p_ow, &p_ob, &output, &d_dyn, &D, &nlab };
                if (!launch_kernel(fn_head_linear_proj, ((unsigned)n_rows + 3u) / 4u, 1, 1, 128u, 1, 1, args)) return false;
            }
        } else if (cfg.head_mode == HEAD_DENSE_PROJ) {
            int force_no_l2 = 1;
            {
                void* args[] = { &res, &cls_index, &d_cls_f32, &d_dyn, &D, &force_no_l2 };
                CUfunction pfn = (cfg.pool_mode == POOL_MEAN) ? fn_pool_mean : fn_pool_cls;
                if (!launch_kernel(pfn, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, args)) return false;
            }
            if (cfg.dense2_dim > 0) {
                if (!lt_cache.matmul_nt(ctx, d_cls_f32, B_bucket, D, CUDA_R_32F,
                                        wptr(dense1_w), cfg.dense1_dim, CUDA_R_32F,
                                        d_dense_f32, CUDA_R_32F, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
                if (!lt_cache.matmul_nt(ctx, d_dense_f32, B_bucket, cfg.dense1_dim, CUDA_R_32F,
                                        wptr(dense2_w), cfg.dense2_dim, CUDA_R_32F,
                                        output, CUDA_R_32F, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
            } else {
                if (!lt_cache.matmul_nt(ctx, d_cls_f32, B_bucket, D, CUDA_R_32F,
                                        wptr(dense1_w), cfg.dense1_dim, CUDA_R_32F,
                                        output, CUDA_R_32F, 1.0f, 0.0f)) {
                    g_last_error = ctx.last_error; return false;
                }
            }
            {
                int odim = cfg.output_dim;
                unsigned l2_tpg = (odim >= 1024) ? 256u : ((odim >= 512) ? 128u : 64u);
                void* args[] = { &output, &d_dyn, &odim };
                if (!launch_kernel(fn_l2_norm, (unsigned)B_bucket, 1, 1, l2_tpg, 1, 1, args)) return false;
            }
        } else if (cfg.pool_mode == POOL_CLS) {
            int force_no_l2 = 0;
            void* args[] = { &res, &cls_index, &output, &d_dyn, &D, &force_no_l2 };
            if (!launch_kernel(fn_pool_cls, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, args)) return false;
        } else if (cfg.pool_mode == POOL_MEAN) {
            int force_no_l2 = 0;
            void* args[] = { &res, &cls_index, &output, &d_dyn, &D, &force_no_l2 };
            if (!launch_kernel(fn_pool_mean, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, args)) return false;
        } else {
            // Standard RoBERTa HEAD_RERANK: gather CLS -> FP32 dense GEMM -> tanh + out_proj + bias
            int force_no_l2 = 1;
            void* values = cls_only ? res : d_cls_f32;
            if (!cls_only) {
                void* args[] = { &res, &cls_index, &d_cls_f32, &d_dyn, &D, &force_no_l2 };
                if (!launch_kernel(fn_pool_cls, (unsigned)B_bucket, 1, 1, ln_tpg, 1, 1, args)) return false;
            }
            if (!lt_cache.matmul_nt(ctx, values, B_bucket, D, CUDA_R_32F,
                                    wptr(cls_dense_w), D, CUDA_R_32F,
                                    d_dense_f32, CUDA_R_32F, 1.0f, 0.0f)) {
                g_last_error = ctx.last_error; return false;
            }
            {
                void* p_db = wptr(cls_dense_b);
                void* p_ow = wptr(cls_out_w);
                void* p_ob = wptr(cls_out_b);
                int nlab = cfg.num_labels;
                void* args[] = { &d_dense_f32, &p_db, &p_ow, &p_ob, &output, &d_dyn, &D, &nlab };
                if (!launch_kernel(fn_rerank_proj, (unsigned)nlab, (unsigned)B_bucket, 1, ln_tpg, 1, 1, args)) return false;
            }
        }
        return true;
    }

    int run_forward(
        const void* input_ids,
        const void* token_type_ids,
        const int32_t* cu_seqlens,
        int B,
        int l2_normalize,
        int use_graph_flag,
        void* out_ptr,
        double* out_ms_total,
        const int32_t* positions = nullptr,
        bool borrowed = false,
        cudaStream_t caller_stream = nullptr,
        const int32_t* k_lens = nullptr,
        bool hidden_output = false,
        bool out_f16 = false,
        bool ids_i64 = false,
        bool types_i64 = false,
        const void* pool_w = nullptr,
        const void* pool_b = nullptr,
        void* pool_out = nullptr,
        int row_stride = 0,  // ids and types are rows of this length, of which cu_seqlens takes the start
        void (*meanwhile)() = nullptr)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (B <= 0 || !input_ids || !cu_seqlens || !out_ptr) {
            g_last_error = "Invalid arguments to tf_te_forward_packed";
            return -1;
        }
        // Every host write below indexes by cu_seqlens; check them first.
        if (!check_packed(cu_seqlens, B)) {
            return -1;
        }
        if (k_lens) {
            for (int b = 0; b < B; ++b) {
                int slen = cu_seqlens[b + 1] - cu_seqlens[b];
                if (k_lens[b] <= 0 || k_lens[b] > slen) {
                    g_last_error = "Invalid k_lens entry (must be in 1..seq_len)";
                    return -1;
                }
            }
        }
        if (positions) {
            const int limit = cfg.pos_mode == POS_DISENTANGLED
                ? std::min(cfg.max_seq_len, cfg.max_pos) : cfg.max_seq_len;
            for (int b = 0; b < B; ++b) {
                int prev = -1;
                for (int t = cu_seqlens[b]; t < cu_seqlens[b + 1]; ++t) {
                    if (positions[t] <= prev || positions[t] >= limit) {
                        g_last_error = "Expected increasing packed positions within the sequence limit";
                        return -1;
                    }
                    prev = positions[t];
                }
            }
        }
        if (B > 65536 || int64_t(cfg.max_seq_len) > int64_t(q_tile_size) * 65536) {
            g_last_error = "Packed attention worklist exceeds its index range";
            return -1;
        }
        int M_active = cu_seqlens[B];

        bool is_uniform = (positions == nullptr && k_lens == nullptr && B > 0);
        int uni_S = is_uniform ? (cu_seqlens[1] - cu_seqlens[0]) : 0;
        for (int b = 0; is_uniform && b < B; ++b)
            is_uniform = cu_seqlens[b] == b * uni_S && cu_seqlens[b + 1] == (b + 1) * uni_S;
        int do_l2 = (l2_normalize < 0) ? cfg.default_l2_norm : (l2_normalize ? 1 : 0);
        DeviceCall call;
        if (borrowed && is_uniform) {
            call.ids = input_ids;
            call.types = token_type_ids;
            call.B = B;
            call.S = uni_S;
            call.stride = row_stride ? row_stride : uni_S;
            call.ids_i64 = ids_i64;
            call.types_i64 = types_i64;
            call.out_f16 = out_f16;
            call.hidden = hidden_output;
            call.l2 = do_l2;
            call.out = out_ptr;
            call.pool_w = pool_w;
            call.pool_b = pool_b;
            call.pool_out = pool_out;
            call.stream = caller_stream;
            if (use_graph_flag >= 0) {
                const int done = replay(call, [] { return true; });
                if (done == 0 && out_ms_total)
                    *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
                if (done <= 0) return done;
            }
        }

        // Count active Q-tiles across all sequences
        int total_q_tiles = 0;
        for (int b = 0; b < B; ++b) {
            int slen = cu_seqlens[b + 1] - cu_seqlens[b];
            total_q_tiles += (slen + q_tile_size - 1) / q_tile_size;
        }

        bool use_graph = !positions && (use_graph_flag >= 0) && graph_sized(M_active, B);
        int M_bucket = use_graph ? row_bucket(M_active) : M_active;
        int tiles_bucket = use_graph ? next_pow2_min(total_q_tiles, 1) : total_q_tiles;
        int B_bucket = use_graph ? next_pow2_min(B, 1) : B;

        // The dense GEMM writes every bucket row. Host readback still copies only active rows.
        // Buffers hold the whole bucket, because a captured pass serves every shape in it.
        const int B_room = std::max(B, B_bucket), M_room = std::max(M_active, M_bucket);
        const size_t output_floats = (borrowed && hidden_output)
            ? 1u
            : (hidden_output
                ? (size_t(M_active) * cfg.hidden_dim)
                : (size_t(cfg.pool_mode == HEAD_TOKEN ? M_room : B_room) * out_cols()));
        if (!ensure_io_bufs(M_room, B_room, std::max(tiles_bucket, 1), output_floats)) return -1;
        if (!ensure_workspace(M_bucket, B_bucket)) return -1;
        prepare_fp8(M_bucket);
        if (!qkv_b_f16_ready) {
            qkv_b_f16_ready = true;
            if (qkv_bias_in_gemm) {
                d_qkv_b_f16.assign((size_t)cfg.num_layers, nullptr);
                for (int l = 0; l < cfg.num_layers; ++l) {
                    bool is_glob = (cfg.layer_is_global[l] != 0);
                    int Dh_l = is_glob ? cfg.global_head_dim : cfg.head_dim;
                    int H_kv_l = is_glob ? cfg.global_n_kv_heads : cfg.n_kv_heads;
                    int qkv_dim_l = cfg.num_heads * Dh_l + 2 * H_kv_l * Dh_l;
                    if (layers[l].qkv_b) d_qkv_b_f16[l] = tfcuda::half_copy(ctx, wptr(layers[l].qkv_b), qkv_dim_l);
                }
            }
        }
        if (!fc1_b_f16_ready) {
            fc1_b_f16_ready = true;
            // cuBLASLt computes the tanh approximation (act_type 1), which is another function than the exact GELU.
            if (!cfg.is_gated && cfg.has_fc1_bias && cfg.act_type == 1) {
                d_fc1_b_f16.assign((size_t)cfg.num_layers, nullptr);
                for (int l = 0; l < cfg.num_layers; ++l)  // a layer without a copy takes the separate GELU kernel
                    if (layers[l].fc1_b) d_fc1_b_f16[l] = tfcuda::half_copy(ctx, wptr(layers[l].fc1_b), cfg.mlp_dim);
            }
        }

        const size_t token_bytes = size_t(M_active) * sizeof(int32_t);
        const size_t out_elems = hidden_output
            ? (size_t(M_active) * cfg.hidden_dim)
            : (size_t(cfg.pool_mode == HEAD_TOKEN ? M_active : B) * out_cols());
        const size_t out_bytes = out_elems * sizeof(float);

        const bool meta_hit =
            borrowed && is_uniform && meta_cache_valid &&
            meta_cache_B == B && meta_cache_S == uni_S && meta_cache_do_l2 == do_l2;
        const bool has_kl = (k_lens != nullptr);
        const bool has_pool = (borrowed && out_f16 && hidden_output && pool_w != nullptr && pool_out != nullptr);
        const bool want_io_inside = borrowed && use_graph && is_uniform && !fn_token_dropout;
        const int mode_flags =
            (hidden_output ? kModeHidden : 0) | (has_kl ? kModeKLens : 0) | (want_io_inside ? kModeIoInside : 0) |
            ((want_io_inside && out_f16) ? kModeF16 : 0) | ((want_io_inside && has_pool) ? kModePool : 0);
        TeGraphKey gkey { M_bucket, tiles_bucket, B_bucket, mode_flags };
        auto existing_git = use_graph ? graph_cache.find(gkey) : graph_cache.end();
        const bool has_cached_graph = (existing_git != graph_cache.end());
        const bool direct_graph = (borrowed && meta_hit && has_cached_graph);
        // A captured pass with its inputs inside was replayed above, so here it is captured or still runs kernel by kernel.
        const bool io_will_run_inside = want_io_inside && warmed_keys.count(gkey) > 0;
        cudaStream_t run_stream = direct_graph ? caller_stream : ctx.stream;

        // Wait for any previous async device call's pinned metadata DMA to finish before overwriting h_*!
        if (!meta_hit && h2d_pending) {
            cudaEventSynchronize(ev_h2d);
            h2d_pending = false;
        }

        // Keep uploads alive on error. Direct replay launches straight onto caller_stream
        // with zero cross-stream events once last_exec_stream == caller_stream.
        struct ForwardGuard {
            tfcuda::Context& context;
            bool sync_on_exit = false;
            ~ForwardGuard() {
                if (sync_on_exit) cudaStreamSynchronize(context.stream);
            }
        } guard{ctx, false};

        if (borrowed) {
            for (cudaEvent_t* ev : {&ev_caller, &ev_h2d, &ev_done}) {
                if (!*ev && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
                    g_last_error = "cudaEventCreate failed";
                    return -2;
                }
            }
            if (direct_graph) {
                if (last_exec_stream != nullptr && last_exec_stream != named(run_stream)) {
                    if (cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
                        cudaStreamWaitEvent(run_stream, ev_caller, 0) != cudaSuccess) {
                        g_last_error = "cannot order caller stream after previous engine stream";
                        return -2;
                    }
                }
            } else {
                if (cudaEventRecord(ev_caller, caller_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                    g_last_error = "cannot order text_enc engine stream after caller stream";
                    return -2;
                }
                if (last_exec_stream != nullptr && last_exec_stream != ctx.stream && last_exec_stream != named(caller_stream)) {
                    if (cudaEventRecord(ev_done, last_exec_stream) != cudaSuccess ||
                        cudaStreamWaitEvent(ctx.stream, ev_done, 0) != cudaSuccess) {
                        g_last_error = "cannot order text_enc engine stream after previous stream";
                        return -2;
                    }
                }
            }
            if (!io_will_run_inside && !row_stride) {
                if (ids_i64) {
                    int n = M_active;
                    void* cargs[] = { &input_ids, &d_input_ids, &n };
                    if (!launch_kernel_on(fn_i64_to_i32, ((unsigned)n + 255u) / 256u, 1, 1, 256, 1, 1, cargs, run_stream)) {
                        return -2;
                    }
                } else if (cudaMemcpyAsync(d_input_ids, input_ids, token_bytes, cudaMemcpyDeviceToDevice, run_stream) != cudaSuccess) {
                    g_last_error = "cudaMemcpyAsync D2D input_ids failed";
                    return -2;
                }
            }
            if (row_stride) {
                tok_tt_zeroed_M = 0;  // the rows are gathered below, once the layout is on the card
            } else if (!fn_token_dropout) {
                if (token_type_ids) {
                    tok_tt_zeroed_M = 0;
                    if (types_i64) {
                        int n = M_active;
                        void* cargs[] = { &token_type_ids, &d_tok_tt, &n };
                        if (!launch_kernel_on(fn_i64_to_i32, ((unsigned)n + 255u) / 256u, 1, 1, 256, 1, 1, cargs, run_stream)) {
                            return -2;
                        }
                    } else if (cudaMemcpyAsync(d_tok_tt, token_type_ids, token_bytes, cudaMemcpyDeviceToDevice, run_stream) != cudaSuccess) {
                        g_last_error = "cudaMemcpyAsync D2D token_type_ids failed";
                        return -2;
                    }
                } else if (tok_tt_zeroed_M < M_active) {
                    if (cudaMemsetAsync(d_tok_tt, 0, token_bytes, run_stream) != cudaSuccess) {
                        g_last_error = "cudaMemsetAsync D2D token_type_ids failed";
                        return -2;
                    }
                    tok_tt_zeroed_M = M_active;
                }
            }
        } else {
            if (last_exec_stream != nullptr && last_exec_stream != ctx.stream) {
                if (!ev_caller && cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming) != cudaSuccess) {
                    g_last_error = "cudaEventCreate failed";
                    return -2;
                }
                if (cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                    g_last_error = "cannot order text_enc engine stream after previous stream";
                    return -2;
                }
            }
            std::memcpy(h_input_ids, input_ids, token_bytes);
            if (!fn_token_dropout) {
                if (token_type_ids) {
                    tok_tt_zeroed_M = 0;
                    std::memcpy(h_tok_tt, token_type_ids, token_bytes);
                } else {
                    std::memset(h_tok_tt, 0, token_bytes);
                }
            }
        }

        if (!meta_hit) {
            meta_cache_valid = false;
            std::memcpy(h_cu_seqlens, cu_seqlens, size_t(B + 1) * sizeof(int32_t));
            if (k_lens) std::memcpy(h_k_lens, k_lens, size_t(B) * sizeof(int32_t));

            int q_cursor = 0;
            for (int b = 0; b < B; ++b) {
                int s0 = cu_seqlens[b];
                int s1 = cu_seqlens[b + 1];
                int slen = s1 - s0;
                for (int p = 0; p < slen; ++p) {
                    h_tok_pos[s0 + p] = positions ? positions[s0 + p]
                                                  : ((k_lens && cfg.pos_offset > 0 && p >= k_lens[b]) ? -1 : p);
                }
                int ntiles = (slen + q_tile_size - 1) / q_tile_size;
                for (int qt = 0; qt < ntiles; ++qt) {
                    h_q_tile_desc[q_cursor++] = (((uint32_t)b) << 16) | ((uint32_t)qt & 0xFFFFu);
                }
            }

            h_dyn->M_active = M_active;
            h_dyn->B = B;
            h_dyn->total_q_tiles = total_q_tiles;
            h_dyn->l2_norm = do_l2;
            h_dyn[1] = { B, B, B, do_l2 };  // one row and one tile per sequence

            auto upload = [&](void* dst, const void* src, size_t bytes) {
                cudaError_t error = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx.stream);
                if (error == cudaSuccess) {
                    guard.sync_on_exit = true;
                    return true;
                }
                g_last_error = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(error);
                return false;
            };
            if ((!borrowed && !upload(d_input_ids, h_input_ids, token_bytes)) ||
                (!borrowed && !fn_token_dropout && !upload(d_tok_tt, h_tok_tt, token_bytes)) ||
                !upload(d_tok_pos, h_tok_pos, token_bytes) ||
                !upload(d_cu_seqlens, h_cu_seqlens, size_t(B + 1) * sizeof(int32_t)) ||
                (k_lens && !upload(d_k_lens, h_k_lens, size_t(B) * sizeof(int32_t))) ||
                !upload(d_q_tile_desc, h_q_tile_desc, size_t(total_q_tiles) * sizeof(uint32_t)) ||
                !upload(d_dyn, h_dyn, 2 * sizeof(TextEncDynParams))) return -2;

            if (!borrowed && !fn_token_dropout && !token_type_ids && tok_tt_zeroed_M < M_active) {
                tok_tt_zeroed_M = M_active;
            }
            if (is_uniform) {
                meta_cache_valid = true;
                meta_cache_B = B;
                meta_cache_S = uni_S;
                meta_cache_do_l2 = do_l2;
            }
            if (borrowed) {
                if (cudaEventRecord(ev_h2d, ctx.stream) != cudaSuccess) {
                    g_last_error = "cudaEventRecord(ev_h2d) failed";
                    return -2;
                }
                h2d_pending = true;
            }
        }

        if (row_stride && !io_will_run_inside) {
            const int ids64 = ids_i64, types64 = types_i64;
            void* gargs[] = { &input_ids, &token_type_ids, &d_cu_seqlens, &d_input_ids, &d_tok_tt, &row_stride, (void*)&ids64, (void*)&types64 };
            if (!launch_kernel_on(fn_gather_rows, (unsigned)B, 1, 1, 256, 1, 1, gargs, run_stream)) return -2;
        }

        const void* ids = d_input_ids;
        const void* types = d_tok_tt;
        void* output = d_out;
        const void* src_out = hidden_output ? (const void*)d_res : (const void*)d_out;
        bool io_done_in_graph = false;

        // Execute via Power-of-Two CUDA Graph Bucket Ladder
        if (direct_graph) {
            auto lit = graph_lru_pos.find(gkey);
            if (lit != graph_lru_pos.end()) graph_lru.splice(graph_lru.begin(), graph_lru, lit->second);
            TeGraphEntry& ge = *existing_git->second;
            cudaError_t err = ge.launch(run_stream);
            if (err != cudaSuccess) {
                g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
                return -2;
            }
        } else if (use_graph) {
            if (has_cached_graph) {
                auto lit = graph_lru_pos.find(gkey);
                if (lit != graph_lru_pos.end()) graph_lru.splice(graph_lru.begin(), graph_lru, lit->second);
                TeGraphEntry& ge = *existing_git->second;
                cudaError_t err = ge.launch(ctx.stream);
                if (err != cudaSuccess) {
                    g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
                    return -2;
                }
            } else if (warmed_keys.count(gkey) > 0) {
                if (io_will_run_inside && !(launch_inputs(io_of(call), B_bucket, M_bucket) && launch_start(call, gkey))) return -2;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (err != cudaSuccess) {
                    g_last_error = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(err);
                    return -2;
                }
                std::vector<cudaGraph_t> graphs;
                struct EndParts {
                    TextEncCudaEngine* eng;
                    std::vector<cudaGraph_t>& graphs;
                    ~EndParts() {
                        eng->capture_parts = nullptr;
                        for (cudaGraph_t g : graphs) cudaGraphDestroy(g);
                    }
                } end_parts{this, graphs};
                capture_parts = &graphs;
                CUfunction out_fn = out_f16 ? fn_f32_to_f16_io : fn_copy_f32_io;
                bool ok = record_forward_ops(M_bucket, tiles_bucket, B_bucket, ids, types, output, positions != nullptr, hidden_output,
                                             has_kl, io_will_run_inside ? PassPart::Rest : PassPart::All);
                if (ok && io_will_run_inside) {
                    // Sized for the bucket: the kernels take the real count from the call.
                    const int rows_max = hidden_output || cfg.pool_mode == HEAD_TOKEN ? M_bucket : B_bucket;
                    const int threads = rows_max * (hidden_output ? cfg.hidden_dim : out_cols()) / 4 + 3;
                    void* cargs[] = { &src_out, &d_io_ptrs };
                    ok = launch_kernel(out_fn, ((unsigned)threads + 255u) / 256u, 1, 1, 256, 1, 1, cargs);
                    if (ok && has_pool) {
                        int D_p = cfg.hidden_dim;
                        void* pargs[] = { &d_res, &d_cu_seqlens, &d_io_ptrs, &D_p };
                        ok = launch_kernel(fn_pooler_gemv_tanh_f16_io, ((unsigned)D_p + 3u) / 4u, (unsigned)B_bucket, 1, 128, 1, 1, pargs);
                    }
                }
                cudaGraph_t graph = nullptr;
                cudaError_t end_err = tfcuda::end_capture(ctx, &graph);
                if (graph) graphs.push_back(graph);
                if (!ok || end_err != cudaSuccess || !graph) {
                    if (ok) g_last_error = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(end_err);
                    return -2;
                }
                auto ge = std::make_unique<TeGraphEntry>();
                for (cudaGraph_t g : graphs) {
                    cudaGraphExec_t exec = nullptr;
                    err = cudaGraphInstantiateWithFlags(&exec, g, 0);
                    if (exec) ge->parts.push_back(exec);
                    if (err != cudaSuccess || !exec) {
                        g_last_error = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(err);
                        return -2;
                    }
                }
                const TeGraphEntry* launch_entry = ge.get();
                io_done_in_graph = io_will_run_inside;
                if (io_will_run_inside && token_type_ids) tok_tt_zeroed_M = 0;
                graph_cache[gkey] = std::move(ge);
                graph_lru.push_front(gkey);
                graph_lru_pos[gkey] = graph_lru.begin();
                while (graph_cache.size() > kMaxGraphEntries && graph_lru.size() > 1) {
                    TeGraphKey old_k = graph_lru.back();
                    if (old_k == gkey) break;
                    graph_cache.erase(old_k);
                    graph_lru_pos.erase(old_k);
                    graph_lru.pop_back();
                }
                err = launch_entry->launch(ctx.stream);
                if (err != cudaSuccess) {
                    g_last_error = std::string("cudaGraphLaunch(new) failed: ") + cudaGetErrorString(err);
                    return -2;
                }
            } else {
                if (!record_forward_ops(M_bucket, tiles_bucket, B_bucket, ids, types, output, positions != nullptr, hidden_output, has_kl)) return -2;
                warmed_keys.insert(gkey);
            }
        } else {
            if (!record_forward_ops(M_bucket, tiles_bucket, B_bucket, ids, types, output, positions != nullptr, hidden_output, has_kl)) return -2;
        }

        if (borrowed) {
            cudaError_t err = cudaSuccess;
            if (!io_done_in_graph) {
                if (out_f16) {
                    int n = (int)out_elems;
                    int threads = (n >> 2) + (n & 3);
                    void* cargs[] = { &src_out, &out_ptr, &n };
                    if (!launch_kernel_on(fn_f32_to_f16, ((unsigned)threads + 255u) / 256u, 1, 1, 256, 1, 1, cargs, run_stream)) {
                        return -2;
                    }
                    if (hidden_output && pool_w && pool_out) {
                        int D_p = cfg.hidden_dim;
                        int B_p = B;
                        void* pargs[] = { &d_res, &d_cu_seqlens, &pool_w, &pool_b, &pool_out, &B_p, &D_p };
                        if (!launch_kernel_on(fn_pooler_gemv_tanh_f16, ((unsigned)D_p + 3u) / 4u, (unsigned)B_p, 1, 128, 1, 1, pargs, run_stream)) {
                            return -2;
                        }
                    }
                } else {
                    err = cudaMemcpyAsync(out_ptr, src_out, out_bytes, cudaMemcpyDeviceToDevice, run_stream);
                }
            }
            if (!direct_graph) {
                if (err == cudaSuccess) err = cudaEventRecord(ev_done, ctx.stream);
                if (err == cudaSuccess) err = cudaStreamWaitEvent(caller_stream, ev_done, 0);
            }
            if (err == cudaSuccess) err = cudaGetLastError();
            if (err == cudaSuccess) err = ctx.call_error;
            if (err != cudaSuccess) {
                g_last_error = std::string("device forward enqueue failed: ") + cudaGetErrorString(err);
                return -2;
            }
            last_exec_stream = named(run_stream);
            guard.sync_on_exit = false;
            if (out_ms_total) {
                *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
            }
            return 0;
        }

        cudaError_t copy = cudaMemcpyAsync(h_out, src_out, out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        if (copy != cudaSuccess) {
            g_last_error = std::string("cudaMemcpyAsync D2H failed: ") + cudaGetErrorString(copy);
            return -2;
        }
        if (meanwhile) meanwhile();
        cudaError_t serr = cudaStreamSynchronize(ctx.stream);
        guard.sync_on_exit = false;
        h2d_pending = false;
        last_exec_stream = nullptr;
        if (serr != cudaSuccess) {
            g_last_error = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(serr);
            return -2;
        }
        std::memcpy(out_ptr, h_out, out_bytes);
        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
        }
        return 0;
    }
};

static const char* fa_kernel_name_for_dh(int dh) {
    switch (dh) {
        case 32:  return "te_flash_attn2_hd32";
        case 64:  return "te_flash_attn2_hd64";
        case 128: return "te_flash_attn2_hd128";
        case 256: return "te_flash_attn2_hd256";
        case 512: return "te_flash_attn2_hd512";
        default:  return nullptr;
    }
}

} // namespace

extern "C" {

const char* tf_te_last_error() {
    return g_last_error.c_str();
}

void tf_te_destroy(void* handle);
void* tf_te_create(const char* common_path, const char* kernels_cuh_path, const char* tfw_path) {
    (void)common_path;
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path passed to tf_te_create";
        return nullptr;
    }
    std::string resolved_cuh = (kernels_cuh_path && kernels_cuh_path[0])
        ? std::string(kernels_cuh_path)
        : tfcuda::resolve_shader_path("tf_text_enc_cuda.cuh", "text_enc");
    if (resolved_cuh.empty()) {
        g_last_error = "Failed to resolve tf_text_enc_cuda.cuh";
        return nullptr;
    }
    std::string cu_src = tfcuda::read_text_file_str(resolved_cuh);
    if (cu_src.empty()) {
        g_last_error = "Failed to read CUDA kernel file: " + resolved_cuh;
        return nullptr;
    }

    auto* eng = new TextEncCudaEngine();
    std::string json_path = std::string(tfw_path) + ".json";
    if (!parse_tfw_json(json_path, eng->cfg, eng->offsets, g_last_error)) {
        delete eng;
        return nullptr;
    }
    const auto& c = eng->cfg;
    if (c.hidden_dim <= 0 || c.hidden_dim % 4 || c.num_heads <= 0 ||
        (c.pool_mode >= HEAD_RERANK && c.num_labels <= 0) ||
        (c.pos_mode == POS_DISENTANGLED && c.max_seq_len > c.max_pos)) {
        g_last_error = "Unsupported text encoder geometry";
        delete eng;
        return nullptr;
    }
    if (std::min(c.head_dim, c.global_head_dim) < 2 || std::max(c.head_dim, c.global_head_dim) > 512 ||
        ((c.qk_norm || c.v_norm) && ((c.head_dim % 2) || (c.global_head_dim % 2)))) {
        g_last_error = "Unsupported head dimension for this attention configuration";
        delete eng;
        return nullptr;
    }
    if ((c.head_dim >= 256) != (c.global_head_dim >= 256)) {
        g_last_error = "Incompatible mixed Q-tile head_dim pair (cannot mix <256 and >=256)";
        delete eng;
        return nullptr;
    }
    if (c.n_kv_heads <= 0 || c.global_n_kv_heads <= 0 ||
        (c.num_heads % c.n_kv_heads) != 0 || (c.num_heads % c.global_n_kv_heads) != 0) {
        g_last_error = "Invalid GQA head configuration (num_heads must be divisible by n_kv_heads)";
        delete eng;
        return nullptr;
    }
    if (!validate_relative_tensors(tfw_path, c, eng->offsets)) {
        delete eng;
        return nullptr;
    }
    if (!tfcuda::init_context(eng->ctx, 0, 16)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    // Kernels use ldmatrix + mma.sync (Turing sm_75+ via compat dual-m16n8k8, Ampere sm_80+ native m16n8k16):
    // fail closed with a clear error below sm_75 (Pascal/Volta).
    if (eng->ctx.sm_arch < 75) {
        g_last_error = "TextEnc CUDA engine requires compute capability >= 7.5 (Turing+); found sm_" +
                       std::to_string(eng->ctx.sm_arch) + " (" + eng->ctx.device_name + ")";
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }
    const bool needs_two_halves = std::any_of(c.two_inputs.begin(), c.two_inputs.end(), [](int bits) { return bits != 0; });

    const bool relative_tiles = c.pos_mode == POS_DISENTANGLED && c.head_dim == 64 && c.global_head_dim == 64 &&
                                c.n_kv_heads == c.num_heads && c.global_n_kv_heads == c.num_heads &&
                                c.attn_logit_softcap <= 0.0f && !c.qk_norm && !c.v_norm;
    const bool all_online = !relative_tiles && online_attention(c.head_dim, c.pos_mode) && online_attention(c.global_head_dim, c.pos_mode);
    const bool fast_bq64 = !all_online && !relative_tiles &&
                           (c.head_dim == 32 || c.head_dim == 64) &&
                           (c.global_head_dim == 32 || c.global_head_dim == 64);
    eng->q_tile_size = all_online ? 4 : (fast_bq64 ? 64 : ((std::max(c.head_dim, c.global_head_dim) >= 256) ? 16 : 32));
    eng->max_q_dim = std::max(c.num_heads * c.head_dim, c.num_heads * c.global_head_dim);
    eng->max_qkv_dim = std::max(
        c.num_heads * c.head_dim + 2 * c.n_kv_heads * c.head_dim,
        c.num_heads * c.global_head_dim + 2 * c.global_n_kv_heads * c.global_head_dim);

    eng->use_fp8_gemm = !c.is_gated && tfcuda::precision_opt_in(eng->ctx, "TF_TEXT_ENC_FP8", 89);
    if (const char* ev = std::getenv("TF_TEXT_ENC_SMALLM_FC1")) {
        eng->allow_smallm_fc1 = (ev[0] != '0');
    }
    if (const char* ev = std::getenv("TF_TEXT_ENC_SMALLM_QKV")) {
        eng->allow_smallm_qkv = (ev[0] != '0');
    }
    if (const char* ev = std::getenv("TF_TEXT_ENC_SMALLM_OUT_MODE")) {
        eng->smallm_out_mode = std::atoi(ev);
    }
    if (const char* ev = std::getenv("TF_TEXT_ENC_TILES")) {
        eng->allow_tiles = (ev[0] != '0');
    }
    if (eng->ctx.cc_major >= 8) {
        const int cores = eng->ctx.sm_count, D = c.hidden_dim, F = c.mlp_dim;
        cudaDeviceProp card{};
        // No attribute tells the rate. The A10G is the one card of its generation that was measured at half of it.
        if (cudaGetDeviceProperties(&card, eng->ctx.device_id) == cudaSuccess)
            eng->slow_tensor_cores = std::strstr(card.name, "A10G") != nullptr;
        if (const char* ev = std::getenv("TF_TEXT_ENC_TEAM_TILES")) eng->team_tiles_on = ev[0] == '1';
        if (eng->team_tiles_on) eng->slow_tensor_cores = true;  // so that every card with these tensor cores can test them
        eng->lt_cache.wide_tiles = !eng->slow_tensor_cores && cores <= TextEncCudaEngine::kFewCores;
        const int q = c.num_heads * c.head_dim, qkv = q + 2 * c.n_kv_heads * c.head_dim;
        TextEncCudaEngine::plan_widths(eng->tile_qkv, cores, qkv, D, 1);
        TextEncCudaEngine::plan_widths(eng->tile_fc1, cores, c.is_gated ? 2 * F : F, D, 1);
        TextEncCudaEngine::plan_widths(eng->tile_out, cores, D, q, 8);
        TextEncCudaEngine::plan_widths(eng->tile_fc2, cores, D, F, 8);
    }

    eng->qkv_bias_in_gemm = (!all_online && !eng->use_fp8_gemm && c.pos_mode != POS_ROPE &&
                             c.has_qkv_bias != 0 && !c.qk_norm && !c.v_norm &&
                             c.n_kv_heads == c.num_heads && c.global_n_kv_heads == c.num_heads &&
                             (c.head_dim == 32 || c.head_dim == 64) &&
                             (c.global_head_dim == 32 || c.global_head_dim == 64));
    int attn_fuses_qkv_bias = (!eng->qkv_bias_in_gemm && c.pos_mode != POS_ROPE && c.has_qkv_bias != 0 &&
                               !c.qk_norm && !c.v_norm &&
                               c.head_dim <= 64 && c.global_head_dim <= 64) ? 1 : 0;
    eng->use_qkv_prep = ((c.pos_mode == POS_ROPE && ((c.head_dim % 2) || (c.global_head_dim % 2))) || c.qk_norm != 0 || c.v_norm != 0 ||
                         c.n_kv_heads != c.num_heads || c.global_n_kv_heads != c.num_heads ||
                         c.head_dim > 64 || c.global_head_dim > 64 ||
                         (c.has_qkv_bias != 0 && !attn_fuses_qkv_bias && !eng->qkv_bias_in_gemm && c.pos_mode != POS_ROPE));

    const bool two_rope = c.pos_mode == POS_ROPE && fast_bq64 && c.head_dim == 64 && c.global_head_dim == 64 && !eng->use_qkv_prep &&
                          c.attn_logit_softcap <= 0.0f && c.local_attn_window <= 0;
    const bool two_inputs = ((relative_tiles && !c.is_gated) || two_rope) && !c.pre_norm && !c.has_emb_proj && !c.has_ple && !eng->use_fp8_gemm &&
                            needs_two_halves &&
                            (c.hidden_dim == 384 || c.hidden_dim == 768 || c.hidden_dim == 1024) &&
                            c.num_heads * c.head_dim == c.hidden_dim && c.mlp_dim % 64 == 0;
    if (needs_two_halves && !two_inputs && !eng->use_fp8_gemm) {  // FP8 products are asked for, and known to be coarser
        g_last_error = "FP16 alone is not accurate enough for this model, and there are no finer products for its shape";
        tfcuda::destroy_context(eng->ctx);
        delete eng;
        return nullptr;
    }
    const bool fine_weights = two_inputs && std::any_of(c.two_inputs.begin(), c.two_inputs.end(), [](int bits) { return (bits & kFineWeights) != 0; });
    std::vector<std::string> defs = {
        "-DTF_CUDA_CORE_FUSED_NORM=1",
        "-DTE_FA_BQ=" + std::to_string(fast_bq64 ? 64 : 32),
        "-DTE_TWO_INPUTS=" + std::to_string(two_inputs ? 1 : 0),
        "-DTE_FINE_WEIGHTS=" + std::to_string(fine_weights ? 1 : 0),
        "-DTE_TOKEN_OUTPUT=" + std::to_string(c.pool_mode == HEAD_TOKEN),
        "-DTE_DEBERTA_HEAD=" + std::to_string(c.head_mode == HEAD_DEBERTA_CLS),
        "-DTE_EMBED_TOKEN_DROPOUT=" + std::to_string(c.mask_token_id >= 0),
        "-DTE_POS_MODE=" + std::to_string(c.pos_mode),
        "-DTE_HAS_QKV_BIAS=" + std::to_string(c.has_qkv_bias ? 1 : 0),
        "-DTE_ATTN_FUSES_QKV_BIAS=" + std::to_string(attn_fuses_qkv_bias),
        "-DTE_ACT_TYPE=" + std::to_string(c.act_type),
        "-DTE_TILE_BN_QKV=" + std::to_string(eng->tile_qkv.width),
        "-DTE_TILE_WIDE_QKV=" + std::to_string(eng->tile_qkv.wide_width),
        "-DTE_TILE_ACT_FC1=" + std::to_string(c.is_gated ? 2 : 1),
        "-DTE_TILE_FINE=" + std::to_string(eng->slow_tensor_cores ? 1 : 0),
        "-DTE_TILE_TEAMS=" + std::to_string(eng->team_tiles_on ? 1 : 0),
        "-DTE_TILE_BN_FC1=" + std::to_string(eng->tile_fc1.width),
        "-DTE_TILE_WIDE_FC1=" + std::to_string(eng->tile_fc1.wide_width),
        "-DTE_TILE_BN_OUT=" + std::to_string(eng->tile_out.width),
        "-DTE_TILE_WIDE_OUT=" + std::to_string(eng->tile_out.wide_width),
        "-DTE_TILE_BN_FC2=" + std::to_string(eng->tile_fc2.width),
        "-DTE_TILE_WIDE_FC2=" + std::to_string(eng->tile_fc2.wide_width),
        "-DTE_HEAD_ACT_TYPE=" + std::to_string(c.head_act_type),
        "-DTE_HAS_O_BIAS=" + std::to_string(c.has_o_bias ? 1 : 0),
        "-DTE_HAS_FC1_BIAS=" + std::to_string(c.has_fc1_bias ? 1 : 0),
        "-DTE_HAS_FC2_BIAS=" + std::to_string(c.has_fc2_bias ? 1 : 0),
        "-DTE_HAS_POS_EMB=" + std::to_string(c.has_pos_emb ? 1 : 0),
        "-DTE_HAS_TT_EMB=" + std::to_string(c.has_tt_emb ? 1 : 0),
        "-DTE_NORM_TYPE=" + std::to_string(c.norm_type),
        "-DTE_HAS_NORM_BIAS=" + std::to_string(c.has_norm_bias ? 1 : 0),
        "-DTE_RMSNORM_ADD_ONE=" + std::to_string(c.rmsnorm_add_one ? 1 : 0),
        "-DTE_EMB_NORM=" + std::to_string(c.emb_norm ? 1 : 0),
        "-DTE_QK_NORM=" + std::to_string(c.qk_norm ? 1 : 0),
        "-DTE_V_NORM=" + std::to_string(c.v_norm ? 1 : 0),
        "-DTE_HAS_SOFTCAP=" + std::to_string(c.attn_logit_softcap > 0.0f ? 1 : 0),
        "-DTE_HAS_CLS_DENSE_BIAS=" + std::to_string(c.has_cls_dense_bias ? 1 : 0),
    };
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "text_enc_cuda", cu_src, defs, false, nullptr, tfcuda::kProgramParts);
    if (!eng->mod) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_path, eng->weights)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    // Resolve specialized kernels
    auto gk = [&](const char* name) { return tfcuda::get_kernel(eng->ctx, eng->mod, name); };
    eng->fn_embed_ln = gk("te_embed_ln_f16");
    if (c.has_emb_proj) eng->fn_emb_proj_bias = gk("te_emb_proj_bias_f32_to_f16");
    if (c.mask_token_id >= 0) eng->fn_token_dropout = gk("te_token_dropout_scales");
    if (eng->use_qkv_prep) {
        eng->fn_qkv_prep      = gk("te_qkv_prep_f16");
    } else if (c.pos_mode == POS_ROPE) {
        eng->fn_qkv_rope      = gk("te_qkv_bias_rope_f16");
    }
    eng->fn_attention_online = gk("te_attention_online");
    if (relative_tiles) eng->fn_attention_relative = gk("te_attn_relative_hd64");
    if (two_inputs) {
        const std::string dim = "_" + std::to_string(c.hidden_dim);
        eng->fn_two_qkv = gk("te_tile_two_qkv");
        eng->fn_two_qkv_rest = gk("te_tile_two_qkv_rest");
        eng->fn_two_attention = gk(two_rope ? "te_attn_two_hd64" : "te_attn_relative_two_hd64");
        if (two_rope) eng->fn_two_rope = gk("te_qkv_bias_rope_two_f16");
        eng->fn_two_fc1 = gk("te_tile_two_fc1");
        eng->fn_two_sum = gk("te_tile_two_sum");
        eng->fn_two_add = gk("te_tile_two_add");
        eng->fn_two_ln_attn = gk(("te_two_post_ln_attn" + dim).c_str());
        eng->fn_two_ln_ffn = gk(("te_two_post_ln_ffn" + dim).c_str());
    }
    if (fine_weights) {
        eng->fn_fine_qkv = gk("te_tile_fine_w_qkv");
        eng->fn_fine_fc1 = gk("te_tile_fine_w_fc1");
        eng->fn_fine_sum = gk("te_tile_fine_w_sum");
        eng->fn_fine_add = gk("te_tile_fine_w_add");
    }
    for (CUfunction fn : {eng->fn_attention_relative, eng->fn_two_attention, eng->fn_two_qkv, eng->fn_two_qkv_rest, eng->fn_two_fc1, eng->fn_two_sum, eng->fn_two_add,
                          eng->fn_fine_qkv, eng->fn_fine_fc1, eng->fn_fine_sum, eng->fn_fine_add})
        if (fn) cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
    eng->fn_flash_attn_local = gk(online_attention(c.head_dim, c.pos_mode) ? "te_attention_online" : fa_kernel_name_for_dh(c.head_dim));
    eng->fn_flash_attn_global = gk(online_attention(c.global_head_dim, c.pos_mode) ? "te_attention_online" : fa_kernel_name_for_dh(c.global_head_dim));
    if (fast_bq64) {
        if (c.head_dim == 64 || c.global_head_dim == 64) {
            eng->fn_flash_attn_hd64_bq16 = gk("te_flash_attn2_hd64_bq16");
            if (eng->fn_flash_attn_hd64_bq16) {
                cuFuncSetAttribute(eng->fn_flash_attn_hd64_bq16, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                   CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
            }
        }
        if (c.head_dim == 32 || c.global_head_dim == 32) {
            eng->fn_flash_attn_hd32_bq16 = gk("te_flash_attn2_hd32_bq16");
            if (eng->fn_flash_attn_hd32_bq16) {
                cuFuncSetAttribute(eng->fn_flash_attn_hd32_bq16, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                   CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
            }
        }
    }
    if (!c.pre_norm) {
        eng->fn_post_ln_attn             = gk("te_post_ln_attn_f16");
        eng->fn_post_ln_ffn_mid          = gk("te_post_ln_ffn_mid_f16");
        eng->fn_post_ln_ffn_last         = gk("te_post_ln_ffn_last_f16");
        eng->fn_post_ln_attn_w1          = gk("te_post_ln_attn_w1_f16");
        eng->fn_post_ln_ffn_mid_w1       = gk("te_post_ln_ffn_mid_w1_f16");
        eng->fn_post_ln_ffn_both_w1      = gk("te_post_ln_ffn_both_w1_f16");
        eng->fn_post_ln_ffn_last_w1      = gk("te_post_ln_ffn_last_w1_f16");
        eng->fn_post_ln_attn_w1_768      = gk("te_post_ln_attn_w1_768_f16");
        eng->fn_post_ln_ffn_mid_w1_768   = gk("te_post_ln_ffn_mid_w1_768_f16");
        eng->fn_post_ln_ffn_both_w1_768  = gk("te_post_ln_ffn_both_w1_768_f16");
        eng->fn_post_ln_ffn_last_w1_768  = gk("te_post_ln_ffn_last_w1_768_f16");
        eng->fn_post_ln_attn_w2_1024     = gk("te_post_ln_attn_w2_1024_f16");
        eng->fn_post_ln_ffn_mid_w2_1024  = gk("te_post_ln_ffn_mid_w2_1024_f16");
        eng->fn_post_ln_ffn_last_w2_1024 = gk("te_post_ln_ffn_last_w2_1024_f16");
        eng->fn_post_ln_attn_inplace     = gk("te_post_ln_attn_inplace_f16");
        eng->fn_post_ln_ffn_mid_inplace  = gk("te_post_ln_ffn_mid_inplace_f16");
        eng->fn_post_ln_ffn_last_inplace = gk("te_post_ln_ffn_last_inplace_f16");
        if (c.hidden_dim == 384) {
            eng->fn_post_ln_attn_w1_f32       = gk("te_post_ln_attn_w1_f32_384");
            eng->fn_post_ln_ffn_mid_w1_f32    = gk("te_post_ln_ffn_mid_w1_f32_384");
            eng->fn_post_ln_ffn_last_w1_f32   = gk("te_post_ln_ffn_last_w1_f32_384");
            eng->fn_splitk_post_ln_attn_w1    = gk("te_splitk_post_ln_attn_w1_384");
            eng->fn_splitk_post_ln_ffn_mid_w1 = gk("te_splitk_post_ln_ffn_mid_w1_384");
            eng->fn_splitk_post_ln_ffn_last_w1 = gk("te_splitk_post_ln_ffn_last_w1_384");
        } else if (c.hidden_dim == 768) {
            eng->fn_post_ln_attn_w1_f32       = gk("te_post_ln_attn_w1_f32_768");
            eng->fn_post_ln_ffn_mid_w1_f32    = gk("te_post_ln_ffn_mid_w1_f32_768");
            eng->fn_post_ln_ffn_last_w1_f32   = gk("te_post_ln_ffn_last_w1_f32_768");
            eng->fn_splitk_post_ln_attn_w1    = gk("te_splitk_post_ln_attn_w1_768");
            eng->fn_splitk_post_ln_ffn_mid_w1 = gk("te_splitk_post_ln_ffn_mid_w1_768");
            eng->fn_splitk_post_ln_ffn_last_w1 = gk("te_splitk_post_ln_ffn_last_w1_768");
        } else if (c.hidden_dim == 1024) {
            eng->fn_post_ln_attn_w1_f32       = gk("te_post_ln_attn_w1_f32_1024");
            eng->fn_post_ln_ffn_mid_w1_f32    = gk("te_post_ln_ffn_mid_w1_f32_1024");
            eng->fn_post_ln_ffn_last_w1_f32   = gk("te_post_ln_ffn_last_w1_f32_1024");
            eng->fn_splitk_post_ln_attn_w1    = gk("te_splitk_post_ln_attn_w1_1024");
            eng->fn_splitk_post_ln_ffn_mid_w1 = gk("te_splitk_post_ln_ffn_mid_w1_1024");
            eng->fn_splitk_post_ln_ffn_last_w1 = gk("te_splitk_post_ln_ffn_last_w1_1024");
        }
        if (eng->ctx.cc_major >= 8) {
            eng->fn_smallm_gemm_128x64_sk     = gk("te_smallm_gemm_128x64_sk_f32");
            eng->fn_smallm_gemm_128x32x64_sk  = gk("te_smallm_gemm_128x32x64_sk_f32");
            eng->fn_smallm_gemm_64x64_bias_act = gk("te_smallm_gemm_128x32x64_bias_act_f16");
            eng->fn_smallm_gemm_128x32x64_bias = gk("te_smallm_gemm_128x32x64_bias_f16");
            for (CUfunction fn : {eng->fn_smallm_gemm_128x64_sk, eng->fn_smallm_gemm_128x32x64_sk,
                                  eng->fn_smallm_gemm_64x64_bias_act, eng->fn_smallm_gemm_128x32x64_bias}) {
                if (fn) {
                    cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                       CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
                }
            }
        }
    } else {
        eng->fn_norm_f32_to_f16       = gk("te_norm_f32_to_f16");
        if (c.norm_type == NORM_LAYERNORM && !c.post_attn_norm && !c.post_ffn_norm && !c.has_ple) eng->fn_norm_final = gk("te_norm_final_f32");
        eng->fn_prenorm_res_attn      = gk("te_prenorm_res_attn_f16");
        eng->fn_prenorm_res_ffn_mid   = gk("te_prenorm_res_ffn_mid_f16");
        eng->fn_prenorm_res_ffn_final = gk("te_prenorm_res_ffn_final_f32");
        if (eng->ctx.cc_major >= 8 && eng->allow_tiles && c.norm_type == NORM_LAYERNORM && !c.post_attn_norm && !c.post_ffn_norm &&
            !c.has_ple && (c.hidden_dim == 384 || c.hidden_dim == 768 || c.hidden_dim == 1024)) {
            const std::string dim = "_" + std::to_string(c.hidden_dim);
            eng->fn_splitk_prenorm_ffn_mid_w1 = gk(("te_splitk_prenorm_ffn_mid_w1" + dim).c_str());
            eng->fn_splitk_prenorm_ffn_last_w1 = gk(("te_splitk_prenorm_ffn_last_w1" + dim).c_str());
            if (eng->fn_splitk_prenorm_ffn_mid_w1 && eng->fn_splitk_prenorm_ffn_last_w1)
                eng->fn_splitk_prenorm_attn_w1 = gk(("te_splitk_prenorm_attn_w1" + dim).c_str());
        }
        if (c.post_attn_norm || c.post_ffn_norm || c.has_ple) {
            eng->fn_post_rms_res_prenorm = gk("te_post_rms_res_prenorm_f16");
            eng->fn_post_rms_res_tof16   = gk("te_post_rms_res_tof16");
            eng->fn_post_rms_res_final   = gk("te_post_rms_res_final_f32");
        }
        if (c.has_ple) {
            eng->fn_ple_proj_norm = gk("te_ple_proj_norm_f16");
            eng->fn_ple_gate_mul  = gk("te_ple_gate_mul_f16");
        }
    }
    if (c.is_gated) {
        eng->fn_gated_act = gk("te_gated_act_f16");
        if (eng->ctx.cc_major < 8) eng->fn_gated_act_blocked = gk("te_gated_act_blocked_f16");
    } else {
        eng->fn_bias_act  = gk("te_bias_act_f16");
    }
    if (eng->ctx.cc_major >= 8 && !eng->fn_smallm_gemm_128x32x64_bias) {
        eng->fn_smallm_gemm_128x32x64_bias = gk("te_smallm_gemm_128x32x64_bias_f16");
        if (eng->fn_smallm_gemm_128x32x64_bias) {
            cuFuncSetAttribute(eng->fn_smallm_gemm_128x32x64_bias, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                               CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
        }
    }
    if (eng->ctx.cc_major >= 8 && eng->allow_tiles) {
        auto tile_kernel = [&](TextEncCudaEngine::TileKernel& k, const char* name) {
            k.fn = gk(name);
            if (k.fn && k.wide_width != k.width) k.wide = gk((std::string(name) + "_wide").c_str());
        };
        tile_kernel(eng->tile_qkv, "te_tile_gemm_qkv");
        tile_kernel(eng->tile_fc1, "te_tile_gemm_fc1");
        tile_kernel(eng->tile_out, "te_tile_gemm_out");
        tile_kernel(eng->tile_fc2, "te_tile_gemm_fc2");
        eng->fn_tile_out_f16 = gk("te_tile_gemm_out_f16");
        if (eng->slow_tensor_cores) {
            eng->fn_tile_fine_f16 = eng->tile_qkv.fine = gk("te_tile_gemm_fine");
            eng->tile_fc1.fine = gk("te_tile_gemm_fine_fc1");
            eng->fn_tile_fine_f32 = gk("te_tile_gemm_fine_f32");
            eng->fn_tile_fine_add = gk("te_tile_gemm_fine_add");
        }
        if (eng->team_tiles_on) {
            eng->fn_teams_f16 = eng->tile_qkv.teams = gk("te_tile_teams");
            if (!c.is_gated) eng->tile_fc1.teams = gk("te_tile_teams_fc1");
            eng->fn_teams_f32 = gk("te_tile_teams_f32");
            eng->fn_teams_add = gk("te_tile_teams_add");
            for (CUfunction fn : {eng->fn_teams_f16, eng->tile_fc1.teams, eng->fn_teams_f32, eng->fn_teams_add})
                if (fn) cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)TextEncCudaEngine::kTeamShared);
        }
        if (fast_bq64) {
            eng->fn_attn_k4_hd64 = gk("te_attn_bq16_k4_hd64");
            eng->fn_attn_k4_hd32 = gk("te_attn_bq16_k4_hd32");
        }
    }
    eng->fn_f32_to_f16 = gk("te_f32_to_f16");
    eng->fn_f32_to_f16_io = gk("te_f32_to_f16_io");
    eng->fn_i64_to_i32 = gk("te_i64_to_i32");
    eng->fn_inputs_io  = gk("te_inputs_io");
    eng->fn_gather_rows = gk("te_gather_rows");
    eng->fn_copy_f32   = gk("te_copy_f32");
    eng->fn_copy_f32_io = gk("te_copy_f32_io");
    eng->fn_pooler_gemv_tanh_f16 = gk("te_pooler_gemv_tanh_f16");
    eng->fn_pooler_gemv_tanh_f16_io = gk("te_pooler_gemv_tanh_f16_io");
    eng->fn_pool_cls  = gk("te_pool_cls_f32");
    eng->fn_pool_mean = gk("te_pool_mean_f32");
    if (c.head_mode == HEAD_MODERNBERT_CLS) {
        eng->fn_modernbert_head_norm = gk("te_modernbert_head_norm_f32");
        eng->fn_head_linear_proj     = gk("te_head_linear_proj_f32");
    } else if (c.head_mode == HEAD_LINEAR) {
        eng->fn_head_linear_proj = gk("te_head_linear_proj_f32");
    } else if (c.head_mode == HEAD_DENSE_PROJ) {
        eng->fn_l2_norm = gk("te_l2_norm_f32");
    } else if (c.pool_mode == HEAD_RERANK) {
        eng->fn_rerank_proj = gk("te_rerank_tanh_proj_f32");
    }

    const bool has_w1_dim = (c.hidden_dim == 384 || c.hidden_dim == 768 || c.hidden_dim == 1024);
    bool ok = eng->fn_embed_ln && (!c.has_emb_proj || eng->fn_emb_proj_bias) && (c.mask_token_id < 0 || eng->fn_token_dropout) && eng->fn_flash_attn_local && eng->fn_flash_attn_global && eng->fn_attention_online &&
              (!relative_tiles || eng->fn_attention_relative) &&
              (!two_inputs || (eng->fn_two_qkv && eng->fn_two_qkv_rest && eng->fn_two_attention && eng->fn_two_fc1 && eng->fn_two_sum && eng->fn_two_add && eng->fn_two_ln_attn && eng->fn_two_ln_ffn && (!two_rope || eng->fn_two_rope))) &&
              (!fine_weights || (eng->fn_fine_qkv && eng->fn_fine_fc1 && eng->fn_fine_sum && eng->fn_fine_add)) &&
              (!fast_bq64 || ((c.head_dim != 64 && c.global_head_dim != 64) || eng->fn_flash_attn_hd64_bq16)) &&
              (!fast_bq64 || ((c.head_dim != 32 && c.global_head_dim != 32) || eng->fn_flash_attn_hd32_bq16)) &&
              eng->fn_f32_to_f16 && eng->fn_f32_to_f16_io && eng->fn_i64_to_i32 && eng->fn_inputs_io &&
              eng->fn_gather_rows && eng->fn_copy_f32 && eng->fn_copy_f32_io &&
              eng->fn_pooler_gemv_tanh_f16 && eng->fn_pooler_gemv_tanh_f16_io && eng->fn_pool_cls && eng->fn_pool_mean &&
              (!eng->use_qkv_prep || eng->fn_qkv_prep) &&
              ((eng->use_qkv_prep || c.pos_mode != POS_ROPE) || eng->fn_qkv_rope) &&
              (c.pre_norm
                   ? (eng->fn_norm_f32_to_f16 && eng->fn_prenorm_res_attn &&
                      eng->fn_prenorm_res_ffn_mid && eng->fn_prenorm_res_ffn_final)
                   : (eng->fn_post_ln_attn && eng->fn_post_ln_ffn_mid && eng->fn_post_ln_ffn_last &&
                      eng->fn_post_ln_attn_w1 && eng->fn_post_ln_ffn_mid_w1 &&
                      eng->fn_post_ln_ffn_both_w1 && eng->fn_post_ln_ffn_last_w1 &&
                      eng->fn_post_ln_attn_w1_768 && eng->fn_post_ln_ffn_mid_w1_768 &&
                      eng->fn_post_ln_ffn_both_w1_768 && eng->fn_post_ln_ffn_last_w1_768 &&
                      eng->fn_post_ln_attn_w2_1024 && eng->fn_post_ln_ffn_mid_w2_1024 &&
                      eng->fn_post_ln_ffn_last_w2_1024 &&
                      eng->fn_post_ln_attn_inplace && eng->fn_post_ln_ffn_mid_inplace && eng->fn_post_ln_ffn_last_inplace &&
                      (!has_w1_dim ||
                       (eng->fn_post_ln_attn_w1_f32 && eng->fn_post_ln_ffn_mid_w1_f32 && eng->fn_post_ln_ffn_last_w1_f32 &&
                        eng->fn_splitk_post_ln_attn_w1 && eng->fn_splitk_post_ln_ffn_mid_w1 && eng->fn_splitk_post_ln_ffn_last_w1)) &&
                      (eng->ctx.cc_major < 8 ||
                       (eng->fn_smallm_gemm_128x64_sk && eng->fn_smallm_gemm_128x32x64_sk &&
                        eng->fn_smallm_gemm_64x64_bias_act && eng->fn_smallm_gemm_128x32x64_bias)))) &&
              (!(c.post_attn_norm || c.post_ffn_norm || c.has_ple) ||
               (eng->fn_post_rms_res_prenorm && eng->fn_post_rms_res_tof16 && eng->fn_post_rms_res_final)) &&
              (!c.has_ple || (eng->fn_ple_proj_norm && eng->fn_ple_gate_mul)) &&
              (c.is_gated ? (eng->fn_gated_act != nullptr) : (eng->fn_bias_act != nullptr)) &&
              (c.head_mode != HEAD_MODERNBERT_CLS || (eng->fn_modernbert_head_norm && eng->fn_head_linear_proj)) &&
              (c.head_mode != HEAD_DENSE_PROJ || eng->fn_l2_norm) &&
              (c.head_mode != HEAD_LINEAR || eng->fn_head_linear_proj) &&
              (c.pool_mode != HEAD_RERANK || c.head_mode == HEAD_MODERNBERT_CLS || eng->fn_rerank_proj);
    if (!ok) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    if (cudaMallocHost(&eng->h_dyn, 2 * sizeof(TextEncDynParams)) != cudaSuccess ||
        cudaMalloc(&eng->d_dyn, 2 * sizeof(TextEncDynParams)) != cudaSuccess ||
        cudaMalloc(&eng->d_io_ptrs, sizeof(TeIoPtrs)) != cudaSuccess) {
        g_last_error = "Failed to allocate TextEncDynParams / TeIoPtrs";
        delete eng;
        return nullptr;
    }

    // Bind static weight offsets
    eng->word_emb       = eng->off("word_emb");
    eng->pos_emb        = c.has_pos_emb ? eng->off("pos_emb") : eng->off_opt("pos_emb");
    eng->tt_emb         = c.has_tt_emb ? eng->off("tt_emb") : eng->off_opt("tt_emb");
    eng->emb_ln_w       = c.emb_norm ? eng->off("emb_ln_w") : eng->off_opt("emb_ln_w");
    eng->emb_ln_b       = (c.emb_norm && c.has_norm_bias) ? eng->off("emb_ln_b") : eng->off_opt("emb_ln_b");
    if (c.has_emb_proj) {
        eng->emb_proj_w = eng->off("emb_proj_w");
        eng->emb_proj_b = eng->off("emb_proj_b");
    }
    eng->rel_pos_bias   = c.pos_mode == POS_MPNET ? eng->off("rel_pos_bias") : eng->off_opt("rel_pos_bias");
    if (c.pos_mode == POS_DISENTANGLED) eng->disentangled_lut = eng->off("disentangled_lut");
    eng->rel_bucket_lut = c.pos_mode == POS_MPNET ? eng->off("rel_bucket_lut") : eng->off_opt("rel_bucket_lut");
    eng->rope_inv_freq  = c.pos_mode == POS_ROPE ? eng->off("rope_inv_freq") : eng->off_opt("rope_inv_freq");
    eng->has_local_rope = (eng->offsets.find("rope_inv_freq_local") != eng->offsets.end());
    eng->rope_inv_freq_local = eng->has_local_rope ? eng->off("rope_inv_freq_local") : eng->rope_inv_freq;

    if (c.has_final_norm) {
        eng->final_norm_w = eng->off("final_norm.w");
        eng->final_norm_b = c.has_norm_bias ? eng->off("final_norm.b") : eng->off_opt("final_norm.b");
    }
    if (c.has_ple) {
        eng->ple_proj_w      = eng->off("ple_proj_w");
        eng->ple_proj_norm_w = eng->off("ple_proj_norm_w");
    }

    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string p = "l" + std::to_string(i) + ".";
        LayerOffs& lo = eng->layers[i];
        lo.qkv_w = eng->off(p + "qkv_w");
        if (c.pos_mode == POS_DISENTANGLED) lo.relative_qk = eng->off(p + "relative_qk");
        if (c.pos_mode == POS_DISENTANGLED) lo.relative_shift = eng->off_opt(p + "relative_shift");
        if (c.pos_mode == POS_DISENTANGLED && (eng->two_bits(i) & kTwoRest)) lo.relative_rest = eng->off(p + "relative_rest");
        lo.qkv_b = c.has_qkv_bias ? eng->off(p + "qkv_b") : eng->off_opt(p + "qkv_b");
        if (c.qk_norm) {
            lo.q_norm_w = eng->off(p + "q_norm_w");
            lo.k_norm_w = eng->off(p + "k_norm_w");
        }
        lo.o_w   = eng->off(p + "o_w");
        lo.o_b   = c.has_o_bias ? eng->off(p + "o_b") : eng->off_opt(p + "o_b");
        if (!(i == 0 && c.layer0_skip_attn_norm)) {
            lo.ln1_w = eng->off(p + "ln1_w");
            lo.ln1_b = c.has_norm_bias ? eng->off(p + "ln1_b") : eng->off_opt(p + "ln1_b");
        }
        if (c.post_attn_norm) lo.post_attn_norm_w = eng->off(p + "post_attn_norm_w");
        lo.fc1_w = eng->off(p + "fc1_w");
        lo.fc1_b = c.has_fc1_bias ? eng->off(p + "fc1_b") : eng->off_opt(p + "fc1_b");
        lo.fc2_w = eng->off(p + "fc2_w");
        lo.fc2_b = c.has_fc2_bias ? eng->off(p + "fc2_b") : eng->off_opt(p + "fc2_b");
        lo.ln2_w = eng->off(p + "ln2_w");
        lo.ln2_b = c.has_norm_bias ? eng->off(p + "ln2_b") : eng->off_opt(p + "ln2_b");
        if (c.post_ffn_norm) lo.post_ffn_norm_w = eng->off(p + "post_ffn_norm_w");
        if (c.has_ple) {
            lo.ple_gate_w = eng->off(p + "ple_gate_w");
            lo.ple_out_w  = eng->off(p + "ple_out_w");
            lo.ple_norm_w = eng->off(p + "ple_norm_w");
        }
    }

    if (c.head_mode == HEAD_MODERNBERT_CLS) {
        eng->cls_dense_w = eng->off("cls_head.dense_w");
        eng->cls_dense_b = c.has_cls_dense_bias ? eng->off("cls_head.dense_b") : eng->off_opt("cls_head.dense_b");
        eng->cls_norm_w  = eng->off("cls_head.norm_w");
        eng->cls_norm_b  = c.has_norm_bias ? eng->off("cls_head.norm_b") : eng->off_opt("cls_head.norm_b");
        eng->cls_out_w   = eng->off("cls_head.out_w");
        eng->cls_out_b   = eng->off("cls_head.out_b");
    } else if (c.head_mode == HEAD_DENSE_PROJ) {
        eng->dense1_w = eng->off("dense1_w");
        if (c.dense2_dim > 0) eng->dense2_w = eng->off("dense2_w");
    } else if (c.pool_mode >= HEAD_RERANK) {
        if (c.head_mode != HEAD_LINEAR) {
            eng->cls_dense_w = eng->off("cls_dense_w");
            eng->cls_dense_b = eng->off("cls_dense_b");
        }
        eng->cls_out_w   = eng->off("cls_out_w");
        eng->cls_out_b   = eng->off("cls_out_b");
    }

    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_te_destroy(eng);
        return nullptr;
    }
    eng->prepare_lean();

    return eng;
}

void tf_te_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<TextEncCudaEngine*>(handle);
}

int tf_te_get_info(
    void* handle,
    int* hidden_dim, int* num_layers, int* num_heads, int* head_dim,
    int* pool_mode, int* num_labels, int* default_l2_norm, int* max_seq_len)
{
    if (!handle) return -1;
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    if (hidden_dim)      *hidden_dim      = eng->cfg.hidden_dim;
    if (num_layers)      *num_layers      = eng->cfg.num_layers;
    if (num_heads)       *num_heads       = eng->cfg.num_heads;
    if (head_dim)        *head_dim        = eng->cfg.head_dim;
    if (pool_mode)       *pool_mode       = eng->cfg.pool_mode;
    if (num_labels)      *num_labels      = eng->cfg.num_labels;
    if (default_l2_norm) *default_l2_norm = eng->cfg.default_l2_norm;
    if (max_seq_len)     *max_seq_len     = eng->cfg.max_seq_len;
    return 0;
}

uint64_t tf_te_get_vram_bytes(void* handle) {
    if (!handle) return 0;
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    return (uint64_t)(eng->weights.size_bytes + eng->lean.bytes() + eng->workspace_bytes + eng->ctx.lt_workspace_bytes +
                      eng->cap_tok_bytes * 3 + eng->cap_cu_bytes * 2 + eng->cap_tiles_bytes + eng->cap_out_bytes);
}

static int forward_with_layout(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    int l2_normalize,
    int use_graph_flag,
    float* out_f32,
    double* out_ms_total, bool token_output, const int32_t* positions = nullptr, void (*meanwhile)() = nullptr)
{
    if (!handle) {
        g_last_error = "Null handle passed to tf_te_forward_packed";
        return -1;
    }
    TFCUDA_GUARD_CALL(static_cast<TextEncCudaEngine*>(handle), g_last_error, -1)
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    if ((eng->cfg.pool_mode == HEAD_TOKEN) != token_output) {
        g_last_error = "Use the forward entry point matching the model output layout";
        return -1;
    }
    return eng->run_forward(input_ids, token_type_ids, cu_seqlens, B,
                            l2_normalize, use_graph_flag, out_f32, out_ms_total, positions, false, nullptr, nullptr, false, false,
                            false, false, nullptr, nullptr, nullptr, 0, meanwhile);
}

// Additive ABI for compact tokens with original, strictly increasing positions.
int tf_te_forward_positioned(
    void* handle, const int32_t* ids, const int32_t* types, const int32_t* cu,
    int B, int l2, int execution_mode, float* out, double* ms, const int32_t* positions)
{
    const bool token_output = handle && static_cast<TextEncCudaEngine*>(handle)->cfg.pool_mode == HEAD_TOKEN;
    return forward_with_layout(handle, ids, types, cu, B, l2, execution_mode, out, ms,
                               token_output, positions);
}

// Additive ABI: ``meanwhile`` runs once on this thread, after the pass was handed to the card and before the wait for it.
// A call that fails before that point does not run it.
int tf_te_forward_meanwhile(
    void* handle, const int32_t* ids, const int32_t* types, const int32_t* cu,
    int B, int l2, int execution_mode, float* out, double* ms, const int32_t* positions, void (*meanwhile)())
{
    const bool token_output = handle && static_cast<TextEncCudaEngine*>(handle)->cfg.pool_mode == HEAD_TOKEN;
    return forward_with_layout(handle, ids, types, cu, B, l2, execution_mode, out, ms,
                               token_output, positions, meanwhile);
}

int tf_te_forward_packed(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    int l2_normalize,
    int use_graph_flag,
    float* out_f32,
    double* out_ms_total)
{
    return forward_with_layout(handle, input_ids, token_type_ids, cu_seqlens, B,
                              l2_normalize, use_graph_flag, out_f32, out_ms_total, false);
}

int tf_te_forward_tokens(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    int l2_normalize,
    int use_graph_flag,
    float* out_f32,
    double* out_ms_total)
{
    return forward_with_layout(handle, input_ids, token_type_ids, cu_seqlens, B,
                              l2_normalize, use_graph_flag, out_f32, out_ms_total, true);
}

// Caller-provided GPU tensors use the caller's stream. Host cu_seqlens
// remains the validated shape descriptor; no IDs, type IDs or logits copy.
int tf_te_forward_device_ex(
    void* handle, uintptr_t ids, uintptr_t types, const int32_t* cu, int B, int tokens,
    int l2_normalize, int flags, uintptr_t out, uintptr_t stream, double* out_ms_total)
{
    if (!handle || !cu || B <= 0 || B > 65536 || tokens <= 0 || tokens != cu[B]) {
        g_last_error = "Invalid text_enc device forward shape";
        return -1;
    }
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const auto status = cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture);
    if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = status == cudaSuccess
            ? "text_enc device forward cannot run during CUDA graph capture"
            : std::string("Cannot query CUDA stream capture state: ") + cudaGetErrorString(status);
        return -1;
    }
    if (!eng->check_packed(cu, B)) return -1;
    const bool out_f16 = (flags & 1) != 0;
    const bool ids_i64 = (flags & 2) != 0;
    const bool types_i64 = (flags & 4) != 0;
    const int device = eng->ctx.device_id;
    const size_t rows = eng->cfg.pool_mode == HEAD_TOKEN ? tokens : B;
    const void* in_ids = nullptr;
    const void* in_tt = nullptr;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (ids_i64) {
        tfcuda::DeviceSpanT<int64_t> s;
        if (!tfcuda::make_device_span_t(ids, tokens, stream, device, s, g_last_error)) return -1;
        in_ids = s.data;
        st = s.stream;
    } else {
        tfcuda::DeviceSpanT<int32_t> s;
        if (!tfcuda::make_device_span_t(ids, tokens, stream, device, s, g_last_error)) return -1;
        in_ids = s.data;
        st = s.stream;
    }
    if (types) {
        if (types_i64) {
            tfcuda::DeviceSpanT<int64_t> s;
            if (!tfcuda::make_device_span_t(types, tokens, stream, device, s, g_last_error)) return -1;
            in_tt = s.data;
        } else {
            tfcuda::DeviceSpanT<int32_t> s;
            if (!tfcuda::make_device_span_t(types, tokens, stream, device, s, g_last_error)) return -1;
            in_tt = s.data;
        }
    }
    void* out_data = nullptr;
    if (out_f16) {
        tfcuda::DeviceSpanT<uint16_t> output;
        if (!tfcuda::make_device_span_t(out, rows * eng->out_cols(), stream, device, output, g_last_error)) return -1;
        out_data = output.data;
    } else {
        tfcuda::DeviceSpanT<float> output;
        if (!tfcuda::make_device_span_t(out, rows * eng->out_cols(), stream, device, output, g_last_error)) return -1;
        out_data = output.data;
    }
    return eng->run_forward(in_ids, in_tt, cu, B, l2_normalize, 1,
                            out_data, out_ms_total, nullptr, true, st, nullptr, false, out_f16, ids_i64, types_i64);
}

int tf_te_forward_device(
    void* handle, uintptr_t ids, uintptr_t types, const int32_t* cu, int B, int tokens,
    int l2_normalize, uintptr_t out, uintptr_t stream, double* out_ms_total)
{
    return tf_te_forward_device_ex(handle, ids, types, cu, B, tokens, l2_normalize, 0, out, stream, out_ms_total);
}

int tf_te_forward_hidden(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    const int32_t* k_lens,
    int B,
    int use_graph_flag,
    float* out_f32,
    double* out_ms_total)
{
    if (!handle) {
        g_last_error = "Null handle passed to tf_te_forward_hidden";
        return -1;
    }
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->run_forward(input_ids, token_type_ids, cu_seqlens, B, 0, use_graph_flag,
                            out_f32, out_ms_total, nullptr, false, nullptr, k_lens, true);
}

int tf_te_forward_hidden_pooled_device(
    void* handle, uintptr_t ids, uintptr_t types, const int32_t* cu, const int32_t* k_lens,
    int B, int tokens, int use_graph_flag, int flags, uintptr_t out,
    uintptr_t pool_w, uintptr_t pool_b, uintptr_t pool_out,
    uintptr_t stream, double* out_ms_total)
{
    if (!handle || !cu || B <= 0 || B > 65536 || tokens <= 0 || tokens != cu[B]) {
        g_last_error = "Invalid text_enc hidden device forward shape";
        return -1;
    }
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const auto status = cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &capture);
    if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = status == cudaSuccess
            ? "text_enc hidden device forward cannot run during CUDA graph capture"
            : std::string("Cannot query CUDA stream capture state: ") + cudaGetErrorString(status);
        return -1;
    }
    if (!eng->check_packed(cu, B)) return -1;
    const bool out_f16 = (flags & 1) != 0;
    const bool ids_i64 = (flags & 2) != 0;
    const bool types_i64 = (flags & 4) != 0;
    const int device = eng->ctx.device_id;
    const void* in_ids = nullptr;
    const void* in_tt = nullptr;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (ids_i64) {
        tfcuda::DeviceSpanT<int64_t> s;
        if (!tfcuda::make_device_span_t(ids, tokens, stream, device, s, g_last_error)) return -1;
        in_ids = s.data;
        st = s.stream;
    } else {
        tfcuda::DeviceSpanT<int32_t> s;
        if (!tfcuda::make_device_span_t(ids, tokens, stream, device, s, g_last_error)) return -1;
        in_ids = s.data;
        st = s.stream;
    }
    if (types) {
        if (types_i64) {
            tfcuda::DeviceSpanT<int64_t> s;
            if (!tfcuda::make_device_span_t(types, tokens, stream, device, s, g_last_error)) return -1;
            in_tt = s.data;
        } else {
            tfcuda::DeviceSpanT<int32_t> s;
            if (!tfcuda::make_device_span_t(types, tokens, stream, device, s, g_last_error)) return -1;
            in_tt = s.data;
        }
    }
    void* out_data = nullptr;
    if (out_f16) {
        tfcuda::DeviceSpanT<uint16_t> output;
        if (!tfcuda::make_device_span_t(out, size_t(tokens) * eng->cfg.hidden_dim, stream, device, output, g_last_error))
            return -1;
        out_data = output.data;
    } else {
        tfcuda::DeviceSpanT<float> output;
        if (!tfcuda::make_device_span_t(out, size_t(tokens) * eng->cfg.hidden_dim, stream, device, output, g_last_error))
            return -1;
        out_data = output.data;
    }
    const void* pw_data = nullptr;
    const void* pb_data = nullptr;
    void* po_data = nullptr;
    if (out_f16 && pool_w && pool_out) {
        const size_t D = (size_t)eng->cfg.hidden_dim;
        tfcuda::DeviceSpanT<uint16_t> sw, sb, so;
        if (!tfcuda::make_device_span_t(pool_w, D * D, stream, device, sw, g_last_error) ||
            (pool_b && !tfcuda::make_device_span_t(pool_b, D, stream, device, sb, g_last_error)) ||
            !tfcuda::make_device_span_t(pool_out, size_t(B) * D, stream, device, so, g_last_error))
            return -1;
        pw_data = sw.data;
        pb_data = pool_b ? sb.data : nullptr;
        po_data = so.data;
    }
    return eng->run_forward(in_ids, in_tt, cu, B, 0, use_graph_flag,
                            out_data, out_ms_total, nullptr, true, st, k_lens, true, out_f16, ids_i64, types_i64,
                            pw_data, pb_data, po_data);
}

// A pass over the padded rows [B, S] of a caller, with their attention mask (0 where there is none).
// `mask_bytes` and `mask_one` give the size of a mask element and the bits of a one; all other bits but zero count as
// "not a mask of zeros and ones". flags: 1 half output, 2 int64 ids, 4 int64 types, 8 hidden states instead of the head,
// 16 the hidden states may come without the padding. The output holds B * S rows for hidden states and token heads, else B rows.
// `joined` is an output: 0, or the number of tokens where only their hidden states were written, one row after another.
struct TeRowsCall {
    uint64_t ids, types, mask, mask_one, out, pool_w, pool_b, pool_out, stream;
    int32_t mask_bytes, B, S, flags, use_graph, joined;
};
static_assert(sizeof(TeRowsCall) == 96, "TeRowsCall must match the layout in text_enc.py");

// Returns 0 when the pass is queued on `stream`, and 1, with nothing to use in the outputs, when the mask is not made of
// ones followed by zeros with at least one one per row. The host learns that from the card before this call returns.
int tf_te_forward_rows(void* handle, TeRowsCall* call, double* out_ms_total)
{
    auto* eng = static_cast<TextEncCudaEngine*>(handle);
    if (!handle || !call || call->B <= 0 || call->B > 65536 || call->S <= 0 || call->S > eng->cfg.max_seq_len ||
        int64_t(call->B) * call->S > INT32_MAX) {
        g_last_error = "Invalid text_enc row forward shape";
        return -1;
    }
    call->joined = 0;
    const auto start = std::chrono::steady_clock::now();
    const int B = call->B, S = call->S, mask_bytes = call->mask_bytes;
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    DeviceCall c;
    c.stream = reinterpret_cast<cudaStream_t>(call->stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const auto status = cudaStreamIsCapturing(c.stream, &capture);
    if (status != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = status == cudaSuccess
            ? "text_enc row forward cannot run during CUDA graph capture"
            : std::string("Cannot query CUDA stream capture state: ") + cudaGetErrorString(status);
        return -1;
    }
    if (call->mask && mask_bytes != 1 && mask_bytes != 2 && mask_bytes != 4 && mask_bytes != 8) {
        g_last_error = "Unsupported attention mask element size";
        return -1;
    }
    c.B = B;
    c.S = c.stride = S;
    c.out_f16 = (call->flags & 1) != 0;
    c.ids_i64 = (call->flags & 2) != 0;
    c.types_i64 = (call->flags & 4) != 0;
    c.hidden = (call->flags & 8) != 0;
    c.ids = reinterpret_cast<const void*>(call->ids);
    c.types = reinterpret_cast<const void*>(call->types);
    c.mask = reinterpret_cast<const void*>(call->mask);
    c.mask_bytes = mask_bytes;
    c.mask_one = call->mask_one;
    c.out = reinterpret_cast<void*>(call->out);
    c.pool_w = reinterpret_cast<const void*>(call->pool_w);
    c.pool_b = reinterpret_cast<const void*>(call->pool_b);
    c.pool_out = reinterpret_cast<void*>(call->pool_out);
    const size_t tokens = size_t(B) * S, D = size_t(eng->cfg.hidden_dim), half = 2;
    auto lies_on_card = [&](uint64_t ptr, size_t count, size_t size) {
        tfcuda::DeviceSpan span;
        return tfcuda::make_device_span(ptr, count * size, size, call->stream, eng->ctx.device_id, span, g_last_error);
    };
    auto outputs_ok = [&] {
        const size_t cells = size_t(eng->output_rows(c)) * (c.hidden ? D : size_t(eng->out_cols()));
        return lies_on_card(call->out, cells, c.out_f16 ? half : sizeof(float)) &&
               (!c.has_pool() || (lies_on_card(call->pool_w, D * D, half) &&
                                  (!call->pool_b || lies_on_card(call->pool_b, D, half)) &&
                                  lies_on_card(call->pool_out, size_t(B) * D, half)));
    };
    if (!lies_on_card(call->ids, tokens, c.ids_i64 ? 8 : 4) ||
        (call->types && !lies_on_card(call->types, tokens, c.types_i64 ? 8 : 4)) ||
        (call->mask && !lies_on_card(call->mask, tokens, size_t(mask_bytes)))) return -1;

    const int state = call->use_graph >= 0 ? eng->replay(c, outputs_ok) : 1;
    if (state <= 0) {
        if (out_ms_total)
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return state;
    }
    if (!outputs_ok()) return -1;  // the replay of a refused mask has not looked at them
    if (state == 1 && c.mask && !eng->read_mask(c)) return -2;
    std::vector<int32_t> cu(size_t(B) + 1, 0), lens;
    int joined = 0;  // tokens without the padding
    if (c.mask && !eng->facts_all_ones(B, S)) {
        lens.resize(size_t(B));
        for (int b = 0; b < B; joined += lens[b++]) if ((lens[b] = eng->fact(b)) <= 0) return 1;
    }
    // With one output per sequence the padding is left out of the pass. With hidden states only where the caller takes them like
    // that and it pays.
    const bool pack = !lens.empty() && (c.hidden ? (call->flags & 16) != 0 && eng->pays_to_join(joined, B, S, call->use_graph)
                                                 : eng->cfg.pool_mode != HEAD_TOKEN);
    if (c.hidden && pack) call->joined = joined;
    for (int b = 0; b < B; ++b) cu[b + 1] = cu[b] + (pack ? lens[b] : S);
    if (!eng->check_packed(cu.data(), B)) return -1;
    return eng->run_forward(c.ids, c.types, cu.data(), B, 0, call->use_graph, c.out, out_ms_total, nullptr, true, c.stream,
                            !lens.empty() && !pack ? lens.data() : nullptr, c.hidden, c.out_f16, c.ids_i64, c.types_i64,
                            c.pool_w, c.pool_b, c.pool_out, pack ? S : 0);
}

int tf_te_forward_hidden_device_ex(
    void* handle, uintptr_t ids, uintptr_t types, const int32_t* cu, const int32_t* k_lens,
    int B, int tokens, int use_graph_flag, int flags, uintptr_t out, uintptr_t stream, double* out_ms_total)
{
    return tf_te_forward_hidden_pooled_device(
        handle, ids, types, cu, k_lens, B, tokens, use_graph_flag, flags, out, 0, 0, 0, stream, out_ms_total);
}

int tf_te_forward_hidden_device(
    void* handle, uintptr_t ids, uintptr_t types, const int32_t* cu, const int32_t* k_lens,
    int B, int tokens, int use_graph_flag, uintptr_t out, uintptr_t stream, double* out_ms_total)
{
    return tf_te_forward_hidden_device_ex(
        handle, ids, types, cu, k_lens, B, tokens, use_graph_flag, 0, out, stream, out_ms_total);
}

} // extern "C"
