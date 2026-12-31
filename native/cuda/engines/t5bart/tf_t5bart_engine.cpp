// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA T5 / mT5 / UMT5 / BART Engine (tf_t5bart_engine.cpp)
// Zero PyTorch / ONNX / TensorRT / cuDNN — libcuda + libcudart + libnvrtc + libcublasLt only!
//
// Dynamic config-driven support for ALL sizes (small / base / large / xl / xxl):
//   - T5 / T5-v1.1 / Flan-T5 / mT5 / UMT5 (RMSNorm, GeGLU or ReLU, shared or per-layer rel bias,
//     arbitrary inner_dim = H * Dh != d_model, encoder-only AND full seq2seq KV-cached decode)
//   - BART / mBART / BART-large-CNN (LayerNorm, Post-LN or Pre-LN, learned pos_embed + offset, GELU)
//   - Checked cudaMalloc (N2), bounded CUDA Graph cache (N5), encoder/decoder padding masks (W4),
//     GPU-side CUDA-graphed greedy generation with forced_bos/forced_eos/min_length/no_repeat_ngram (W5),
//     and zero-copy caller-stream device entry points for high-throughput runtime hooks.

#include "tf_beam_search.h"
#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr size_t kMaxCachedGraphs = 24;
constexpr size_t kMaxWarmedKeys = 64;
constexpr int kMaxBeams = 8;           // 2 * beams candidates per row, at most 16
constexpr int kMaxBeamRows = 256;      // sentences * beams decoded together
constexpr int kBeamChunk = 4096;       // as in tf_t5bart_cuda.cuh
constexpr int kBeamPartStride = 34;

struct EmbedParams {
    int B, S, D, vocab_size, max_pos, pos_offset, pos_start;
    int has_pos_emb, has_emb_ln, is_rms, is_pre_ln;
    float emb_scale, eps;
};
struct NormParams      { int M, D, is_rms, has_bias; float eps; };
struct RelBiasParams   { int S, H, num_buckets, max_distance, bidirectional; };
struct AttnParams      { int B, S_q, S_k, H, Dh, is_causal, step_offset; float scale; };
struct KVScatterParams { int B, S, H, Dh, max_steps, step_offset; };
struct ResNormParams   { int M, D, is_rms, has_bias, do_ln, is_pre_ln; float eps; };
struct ActParams       { int M, N, act_type, has_bias; };
struct ArgmaxParams    { int B, V; };
struct GreedyStepParams {
    int B, V, total_steps, max_new_tokens;
    int pad_id, eos_id, forced_bos_id, forced_eos_id;
    int min_length, no_repeat_ngram_size;
};

// The parameters of tf_t5bart_step.cuh: StepLayer for each layer of the decoder, then StepParams
struct StepLayer { const void *w[6], *bias[6], *norm_w[3], *norm_b[3], *rel; };
struct StepParams {
    const void *embed, *head, *head6, *head6_rows, *columns, *head_bias, *place, *first_w, *first_b, *last_w, *last_b;
    void *self_k, *self_v, *cross_k, *cross_v;
    const void *mask, *lens;
    void *x, *sum, *part, *best, *xn, *q, *a, *act, *arrivals, *bans, *low, *x8_text, *x8;
    void *tokens, *out, *finished, *step, *all_done, *done_len, *arrived;
    int B, S, self_cap, cross_cap, rel_center, V, V_pad, max_pos, pos_offset, run, lead;
    int total_steps, max_new, pad, eos, forced_bos, forced_eos, min_length, ngram;
    float head_scale, embed_scale, eps, scale;
};
constexpr int kStepRows = 32, kStepThreads = 256;  // the most texts, and the threads of a block
constexpr int kStepTokens = 16;                    // of one launch
constexpr size_t kStepParamBytes = 4096;

struct TFT5BartConfig {
    int d_model = 768;
    int enc_layers = 12;
    int dec_layers = 12;
    int num_heads = 12;
    int head_dim = 64;
    int inner_dim = 768;
    int mlp_dim = 3072;
    int vocab_size = 32128;
    int vocab_size_pad = 32128;
    int is_rms = 1;
    int is_pre_ln = 1;
    int has_bias = 0;
    int has_pos_emb = 0;
    int max_pos = 1024;
    int pos_offset = 0;
    int has_emb_ln = 0;
    float emb_scale = 1.0f;
    float ln_eps = 1e-6f;
    int has_rel_pos = 1;
    int per_layer_rel_bias = 0;
    int num_buckets = 32;
    int max_distance = 128;
    float attn_scale = 1.0f;
    int act_type = 0; // 0=ReLU, 1=GELU_exact, 2=GELU_tanh, 3=GeGLU_tanh
    int has_enc_final_ln = 1;
    int has_dec_final_ln = 1;
    int has_lm_head = 1;
    int has_lm_bias = 0;
    float lm_head_scale = 1.0f;
    int pad_token_id = 0;
    int decoder_start_token_id = 0;
    int eos_token_id = 1;
    // Activations, weights and caches in FP32, all but the weights of lm_head (-DT5B_FP32 in the kernels)
    int compute_f32 = 0;
};

struct EncLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t qkv_w = 0, qkv_b = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
    uint64_t rel_bias = 0;
};

struct DecLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t self_qkv_w = 0, self_qkv_b = 0;
    uint64_t self_out_w = 0, self_out_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t cross_q_w = 0, cross_q_b = 0;
    uint64_t cross_kv_w = 0, cross_kv_b = 0;
    uint64_t cross_out_w = 0, cross_out_b = 0;
    uint64_t ln3_w = 0, ln3_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
    uint64_t rel_bias = 0;
};

static thread_local std::string g_last_error;

static inline void free_dev(void*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

static inline bool alloc_dev(void*& p, size_t bytes, std::string& err, const char* name) {
    p = nullptr;
    if (bytes == 0) return true;
    cudaError_t ce = cudaMalloc(&p, bytes);
    if (ce != cudaSuccess) {
        p = nullptr;
        err = std::string("cudaMalloc(") + name + ", " + std::to_string(bytes) +
              " B) failed: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

static inline uint32_t clamp_gy(uint32_t gy) {
    return (gy > tfcuda::kMaxGridYZ) ? tfcuda::kMaxGridYZ : gy;
}

static uint64_t hash_key(uint64_t tag, uint64_t a, uint64_t b, uint64_t c = 0, uint64_t d = 0) {
    uint64_t h = tag * 0x9e3779b97f4a7c15ULL;
    h ^= a + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= b + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= c + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= d + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

static bool parse_t5b_json(
    const std::string& json_path,
    TFT5BartConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets,
    std::string& err_out)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err_out) || root.type != tfcuda::JsonVal::J_OBJ) {
        if (err_out.empty()) err_out = "Invalid JSON: " + json_path;
        return false;
    }
    const auto* c = root.get("config");
    const auto* t = root.get("tensors");
    if (!c || !t || c->type != tfcuda::JsonVal::J_OBJ || t->type != tfcuda::JsonVal::J_OBJ) {
        err_out = "Missing config/tensors";
        return false;
    }
    cfg.d_model            = c->get_int("d_model", 768);
    cfg.enc_layers         = c->get_int("enc_layers", 12);
    cfg.dec_layers         = c->get_int("dec_layers", 0);
    cfg.num_heads          = c->get_int("num_heads", 12);
    cfg.head_dim           = c->get_int("head_dim", 64);
    cfg.inner_dim          = cfg.num_heads * cfg.head_dim;
    cfg.mlp_dim            = c->get_int("mlp_dim", cfg.d_model * 4);
    cfg.vocab_size         = c->get_int("vocab_size", 32128);
    cfg.vocab_size_pad     = c->get_int("vocab_size_pad", cfg.vocab_size);
    cfg.is_rms             = c->get_int("is_rms", 1);
    cfg.is_pre_ln          = c->get_int("is_pre_ln", 1);
    cfg.has_bias           = c->get_int("has_bias", 0);
    cfg.has_pos_emb        = c->get_int("has_pos_emb", 0);
    cfg.max_pos            = c->get_int("max_pos", 1024);
    cfg.pos_offset         = c->get_int("pos_offset", 0);
    cfg.has_emb_ln         = c->get_int("has_emb_ln", 0);
    cfg.emb_scale          = c->get_float("emb_scale", 1.0f);
    cfg.ln_eps             = c->get_float("ln_eps", 1e-6f);
    cfg.has_rel_pos        = c->get_int("has_rel_pos", 1);
    cfg.per_layer_rel_bias = c->get_int("per_layer_rel_bias", 0);
    cfg.num_buckets        = c->get_int("num_buckets", 32);
    cfg.max_distance       = c->get_int("max_distance", 128);
    cfg.attn_scale         = c->get_float("attn_scale", 1.0f);
    cfg.act_type           = c->get_int("act_type", 0);
    cfg.has_enc_final_ln   = c->get_int("has_enc_final_ln", 1);
    cfg.has_dec_final_ln   = c->get_int("has_dec_final_ln", 1);
    cfg.has_lm_head        = c->get_int("has_lm_head", 0);
    cfg.has_lm_bias        = c->get_int("has_lm_bias", 0);
    cfg.lm_head_scale      = c->get_float("lm_head_scale", 1.0f);
    cfg.pad_token_id       = c->get_int("pad_token_id", 0);
    cfg.decoder_start_token_id = c->get_int("decoder_start_token_id", 0);
    cfg.eos_token_id       = c->get_int("eos_token_id", 1);
    cfg.compute_f32        = c->get_int("compute_f32", 0);

    if (cfg.d_model <= 0 || (cfg.d_model & 3) != 0) { err_out = "d_model must be positive multiple of 4"; return false; }
    if (cfg.mlp_dim <= 0 || (cfg.mlp_dim & 3) != 0) { err_out = "mlp_dim must be positive multiple of 4"; return false; }
    if (cfg.enc_layers <= 0 || cfg.dec_layers < 0) { err_out = "Invalid layer count"; return false; }
    if (cfg.num_heads <= 0 || cfg.head_dim < 8 || cfg.head_dim > 128 || (cfg.head_dim & 7) != 0) {
        err_out = "head_dim must be multiple of 8 in [8, 128]";
        return false;
    }
    if (cfg.vocab_size <= 0 || cfg.vocab_size_pad < cfg.vocab_size) { err_out = "Invalid vocab_size"; return false; }
    if (cfg.act_type < 0 || cfg.act_type > 3) { err_out = "Unsupported act_type"; return false; }
    if (cfg.compute_f32 && (cfg.head_dim != 64 || (cfg.d_model & 7) != 0 || (cfg.mlp_dim & 7) != 0 || cfg.has_bias)) {
        err_out = "compute_f32 needs heads of 64 channels, sizes that are multiples of 8 and products without a bias";
        return false;
    }

    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    return true;
}

struct LtAdapter {
    tfcuda::Context* ctx = nullptr;
    CUfunction fn_gemv_f16 = nullptr;
    CUfunction fn_gemv_f32 = nullptr;
    CUfunction fn_gemv_geglu = nullptr;
    CUfunction fn_gemv_lm = nullptr;
    bool f32 = false;  // operands and results are FP32, see compute_f32
    int few_rows = 4;  // products of at most this many rows run kernels of this engine, not cuBLASLt
    bool failed = false;
    tfcuda::LeanGemm lean;  // on Turing, where the power limit sets the speed of the products
    int lean_rows = 1 << 30;  // it runs products of at least this many rows, with the weights that it holds

    bool to_lean(int M, const void* dW) const { return M >= lean_rows && lean.holds(dW); }

    // C = A W^T + bias or its GELU, or C += A W^T in FP32. False: cuBLASLt has to run it.
    bool lean_nt(tfcuda::LeanGemm::Out out, int M, tfcuda::LeanGemm::Matrix A, const void* dW, tfcuda::LeanGemm::Matrix C,
                 const void* bias = nullptr) {
        return to_lean(M, dW) && lean.run_cut(*ctx, out, M, nullptr, A, dW, C, bias);
    }

    void gemm_nt(const void* dX, const void* dW, void* dY,
                 int M, int N, int K, bool out_f32, float alpha = 1.0f, float beta = 0.0f,
                 const void* bias = nullptr, int act = 0) {
        if (M <= few_rows && alpha == 1.0f && (beta == 0.0f || beta == 1.0f) &&
            ((out_f32 && fn_gemv_f32) || (!out_f32 && fn_gemv_f16))) {
            int has_beta = (beta == 1.0f) ? 1 : 0;
            void* args[] = { &dX, &dW, &bias, &dY, &M, &N, &K, &has_beta, &act };
            failed |= !tfcuda::launch_kernel(*ctx, out_f32 ? fn_gemv_f32 : fn_gemv_f16,
                                             (uint32_t)(f32 ? (N + 7) / 8 : (N + 3) / 4), 1, 1, 128, 1, 1, 0, args);
            return;
        }
        if (alpha == 1.0f && beta == (out_f32 ? 1.0f : 0.0f) &&
            lean_nt(out_f32 ? tfcuda::LeanGemm::ADD_F32 : tfcuda::LeanGemm::TO_F16, M, {dX}, dW, {dY})) return;
        const cudaDataType_t in = f32 ? CUDA_R_32F : CUDA_R_16F;
        failed |= !tfcuda::lt_gemm_nt(*ctx, M, N, K, in, dX, in, dW, out_f32 ? CUDA_R_32F : in, dY, alpha, beta);
    }

    // The weights of lm_head are FP16 in every pack, and cuBLASLt wants its input in the same type.
    void lm_head_nt(const void* dX_f16, const void* dW, void* dY, int M, int N, int K, bool out_f32, float alpha) {
        failed |= !tfcuda::lt_gemm_nt(*ctx, M, N, K, CUDA_R_16F, dX_f16, CUDA_R_16F, dW,
                                      out_f32 ? CUDA_R_32F : CUDA_R_16F, dY, alpha, 0.0f);
    }

    void gemm_nt_epi(const void* dX, const void* dW, void* dY,
                     int M, int N, int K, cublasLtEpilogue_t epi, const void* bias_f16) {
        failed |= !tfcuda::lt_gemm_nt(*ctx, M, N, K,
                                      CUDA_R_16F, dX, CUDA_R_16F, dW, CUDA_R_16F, dY,
                                      1.0f, 0.0f, epi, bias_f16, CUDA_R_16F);
    }

    bool gemv_geglu(const void* dX, const void* dW, const void* bias, void* dY, int M, int N, int K) {
        if (M > few_rows || !fn_gemv_geglu) return false;
        void* args[] = { &dX, &dW, &bias, &dY, &M, &N, &K };
        failed |= !tfcuda::launch_kernel(*ctx, fn_gemv_geglu,
                                         (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, 0, args);
        return true;
    }

    bool gemv_lm_head(const void* dX, const void* dW, const void* bias, void* dY,
                      int M, int V, int K, float scale) {
        if (M > 4 || !fn_gemv_lm) return false;
        void* args[] = { &dX, &dW, &bias, &dY, &M, &V, &K, &scale };
        failed |= !tfcuda::launch_kernel(*ctx, fn_gemv_lm,
                                         (uint32_t)(f32 ? (V + 7) / 8 : (V + 3) / 4), 1, 1, 128, 1, 1, 0, args);
        return true;
    }
};

struct T5BartCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    LtAdapter lt;
    TFT5BartConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;

    uint64_t enc_tok_emb = 0, dec_tok_emb = 0;
    uint64_t enc_pos_emb = 0, dec_pos_emb = 0;
    uint64_t enc_emb_ln_w = 0, enc_emb_ln_b = 0;
    uint64_t dec_emb_ln_w = 0, dec_emb_ln_b = 0;
    uint64_t enc_final_ln_w = 0, enc_final_ln_b = 0;
    uint64_t dec_final_ln_w = 0, dec_final_ln_b = 0;
    uint64_t lm_head_w = 0, lm_head_b = 0;
    std::vector<EncLayerOffs> enc_layers;
    std::vector<DecLayerOffs> dec_layers;

    // Kernels
    CUfunction fn_embed = nullptr, fn_norm = nullptr, fn_rel_bias = nullptr;
    CUfunction fn_fa_enc = nullptr, fn_fa_enc_rel = nullptr;
    CUfunction fn_fa_enc_mask = nullptr, fn_fa_enc_rel_mask = nullptr;
    CUfunction fn_fa_cross = nullptr, fn_fa_cross_mask = nullptr;
    CUfunction fn_kv_scatter = nullptr, fn_kv_attn = nullptr;
    CUfunction fn_res_norm = nullptr, fn_bias_act = nullptr, fn_add_bias_f16 = nullptr;
    CUfunction fn_scale_slice_f32 = nullptr, fn_scale_slice_f16 = nullptr;
    CUfunction fn_scale_slice_f16_f16 = nullptr, fn_cast_f16 = nullptr;
    CUfunction fn_greedy_init = nullptr, fn_greedy_select = nullptr, fn_greedy_advance = nullptr;
    CUfunction fn_copy_i64_i32 = nullptr, fn_copy_u8_i32 = nullptr, fn_copy_i32_i64 = nullptr;
    CUfunction fn_beam_self = nullptr, fn_beam_cross = nullptr, fn_beam_lens = nullptr, fn_greedy_cross = nullptr;
    CUfunction fn_beam_score = nullptr, fn_beam_merge = nullptr;

    // Greedy steps as one persistent kernel, for up to 8, 16 and 32 texts. Null where the card or the model does not allow it.
    CUfunction fn_steps[3] = {};
    int step_lead_kb = 0;                      // of the next product that each block asks for ahead of time
    int step_min_rows = 1;                     // fewer texts than this stay with the graph
    int screen_rows = 32;                      // more texts than this meet the whole vocabulary, not the one in six bits
    void *d_step_work = nullptr, *d_step_arrived = nullptr;
    void *d_head6 = nullptr, *d_head6_rows = nullptr, *d_columns = nullptr;  // the vocabulary in six bits for the persistent kernel
    void* d_step_weights = nullptr;                    // and FP32 weights of the decoder in three bytes, in the order of step_weight()
    size_t cap_step_work = 0;
    int *h_step_done[2] = {};
    cudaEvent_t ev_step[2] = {};

    // FP16 bias copies for fused cuBLASLt epilogues (BART / mBART)
    bool f16_biases_ready = false;
    std::vector<void*> d_enc_qkv_b16, d_enc_fc1_b16;
    std::vector<void*> d_dec_qkv_b16, d_dec_cq_b16, d_dec_ckv_b16, d_dec_fc1_b16;
    std::unordered_map<uint64_t, bool> epi_ok_cache;

    // Caller-stream sync events for zero-copy device entrypoints
    cudaEvent_t ev_caller = nullptr, ev_done = nullptr;

    // Workspace buffers (all allocated via checked alloc_dev; cap_* advances ONLY on full success)
    int cap_B = 0, cap_S_enc = 0, cap_S_dec = 0;
    int cap_logits = 0;  // rows over the whole vocabulary, see ensure_buffers
    int cap_rows = 0;    // decoder rows: a beam search has several for each text
    void *d_enc_ids = nullptr, *d_enc_mask = nullptr;
    void *d_dec_ids = nullptr, *d_dec_mask = nullptr;
    void *d_res = nullptr, *d_xnorm = nullptr, *d_enc_out = nullptr;
    void *d_head_in = nullptr;  // FP16 input of lm_head, with compute_f32 only
    void *d_qkv = nullptr, *d_attn = nullptr, *d_mlp_in = nullptr, *d_mlp_out = nullptr;
    void *d_logits_pad = nullptr, *d_logits = nullptr;
    void *d_self_k = nullptr, *d_self_v = nullptr;
    void *d_cross_k = nullptr, *d_cross_v = nullptr;
    // GPU-side greedy decode buffers
    void *d_out_ids = nullptr, *d_finished = nullptr;
    void *d_step = nullptr, *d_all_done = nullptr, *d_done_len = nullptr;
    int *h_poll_done = nullptr; // pinned 2-int host buffer for async early-stop polling
    // Beam search. head: position, encoder length, a token per row, then the banned tokens (row offsets, tokens)
    int cap_beam_rows = 0, cap_beam_steps = 0;
    void *d_beam_head = nullptr, *d_beam_slots = nullptr, *d_beam_lens = nullptr;
    void *d_beam_parts = nullptr, *d_beam_best = nullptr;
    int *h_beam_head = nullptr;
    uint16_t *h_beam_slots = nullptr;
    float *h_beam_best = nullptr;

    // Relative bias 1D tables
    int cached_enc_rel_S = -1, cached_dec_rel_S = -1;
    std::vector<void*> d_enc_rel_1d;
    std::vector<void*> d_dec_rel_1d;
    std::unordered_set<uint64_t> warmed_graphs;
    std::unordered_map<uint64_t, int> capture_fails;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }
    size_t real_bytes() const { return cfg.compute_f32 ? 4 : 2; }
    void* real_at(void* base, size_t index) const { return static_cast<char*>(base) + index * real_bytes(); }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        lt.failed |= !tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    void add_bias_f16(void* dX, uint64_t b_off, int M, int N) {
        const void* bp = wptr(b_off);
        void* args[] = { &dX, &bp, &M, &N };
        launch(fn_add_bias_f16, (uint32_t)((N / 4 + 63) / 64), clamp_gy((uint32_t)((M + 3) / 4)), 1, 64, 4, 1, args);
    }

    void cast_f16(const void* src, void* dst, size_t count) {
        void* args[] = { &src, &dst, &count };
        launch(fn_cast_f16, (uint32_t)(((count >> 2) + 1 + 255) / 256), 1, 1, 256, 1, 1, args);
    }

    // The last hidden state of the encoder, right after run_encoder_gpu: d_res holds it in FP32 in every build.
    bool copy_encoder_out(uintptr_t dst_dev, bool f16, size_t count) {
        void* dst = reinterpret_cast<void*>(dst_dev);
        if (f16 && cfg.compute_f32) {
            cast_f16(d_res, dst, count);
            return !lt.failed;
        }
        return cudaMemcpyAsync(dst, f16 ? d_enc_out : d_res, count * (f16 ? 2 : 4), cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
    }

    bool copy_dev_ints(void* dst_i32, uintptr_t src_dev, int elem_bytes, int n, std::string& err, const char* label) {
        if (elem_bytes == 4) {
            if (cudaMemcpyAsync(dst_i32, reinterpret_cast<const void*>(src_dev),
                                (size_t)n * sizeof(int), cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                err = std::string("D2D copy ") + label + " failed";
                return false;
            }
            return true;
        }
        const void* src = reinterpret_cast<const void*>(src_dev);
        uint32_t gx = (uint32_t)std::min((n + 255) / 256, 65535);
        void* args[] = { &src, &dst_i32, &n };
        if (elem_bytes == 8) {
            launch(fn_copy_i64_i32, gx, 1, 1, 256, 1, 1, args);
            return !lt.failed;
        }
        if (elem_bytes == 1) {
            launch(fn_copy_u8_i32, gx, 1, 1, 256, 1, 1, args);
            return !lt.failed;
        }
        err = std::string("Unsupported element byte width ") + std::to_string(elem_bytes) + " for " + label;
        return false;
    }

    void ensure_f16_biases() {
        if (f16_biases_ready || !cfg.has_bias) return;
        f16_biases_ready = true;
        int ID = cfg.inner_dim;
        int fc1_out = (cfg.act_type == 3) ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
        d_enc_qkv_b16.resize((size_t)cfg.enc_layers, nullptr);
        d_enc_fc1_b16.resize((size_t)cfg.enc_layers, nullptr);
        for (int l = 0; l < cfg.enc_layers; ++l) {
            d_enc_qkv_b16[l] = tfcuda::half_copy(ctx, wptr(enc_layers[l].qkv_b), (size_t)3 * ID);
            d_enc_fc1_b16[l] = tfcuda::half_copy(ctx, wptr(enc_layers[l].fc1_b), (size_t)fc1_out);
        }
        d_dec_qkv_b16.resize((size_t)cfg.dec_layers, nullptr);
        d_dec_cq_b16.resize((size_t)cfg.dec_layers, nullptr);
        d_dec_ckv_b16.resize((size_t)cfg.dec_layers, nullptr);
        d_dec_fc1_b16.resize((size_t)cfg.dec_layers, nullptr);
        for (int l = 0; l < cfg.dec_layers; ++l) {
            d_dec_qkv_b16[l] = tfcuda::half_copy(ctx, wptr(dec_layers[l].self_qkv_b), (size_t)3 * ID);
            d_dec_cq_b16[l]  = tfcuda::half_copy(ctx, wptr(dec_layers[l].cross_q_b), (size_t)ID);
            d_dec_ckv_b16[l] = tfcuda::half_copy(ctx, wptr(dec_layers[l].cross_kv_b), (size_t)2 * ID);
            d_dec_fc1_b16[l] = tfcuda::half_copy(ctx, wptr(dec_layers[l].fc1_b), (size_t)fc1_out);
        }
    }

    bool supports_epi(int M, int N, int K, cublasLtEpilogue_t epi) {
        if (cfg.compute_f32) return false;
        uint64_t key = hash_key((uint64_t)epi, (uint64_t)M, (uint64_t)N, (uint64_t)K);
        auto it = epi_ok_cache.find(key);
        if (it != epi_ok_cache.end()) return it->second;
        bool ok = tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, N, K, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, epi);
        epi_ok_cache[key] = ok;
        return ok;
    }

    void prewarm_epi_queries(int M_enc, int M_dec) {
        ensure_f16_biases();
        int D = cfg.d_model, ID = cfg.inner_dim;
        auto warm = [&](int M) {
            if (M <= 4) return;
            if (cfg.has_bias) {
                supports_epi(M, 3 * ID, D, CUBLASLT_EPILOGUE_BIAS);
                supports_epi(M, 2 * ID, D, CUBLASLT_EPILOGUE_BIAS);
                supports_epi(M, ID, D, CUBLASLT_EPILOGUE_BIAS);
            }
            if (cfg.act_type == 0) {
                supports_epi(M, cfg.mlp_dim, D, cfg.has_bias ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU);
            } else if (cfg.act_type == 2) {
                supports_epi(M, cfg.mlp_dim, D, cfg.has_bias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU);
            }
        };
        warm(M_enc);
        if (M_dec > 0) warm(M_dec);
    }

    void free_workspace() {
        free_dev(d_enc_ids); free_dev(d_enc_mask);
        free_dev(d_dec_ids); free_dev(d_dec_mask);
        free_dev(d_res); free_dev(d_xnorm); free_dev(d_enc_out); free_dev(d_head_in);
        free_dev(d_qkv); free_dev(d_attn); free_dev(d_mlp_in); free_dev(d_mlp_out);
        free_dev(d_logits_pad); free_dev(d_logits);
        free_dev(d_self_k); free_dev(d_self_v); free_dev(d_cross_k); free_dev(d_cross_v); free_dev(d_beam_lens);
        free_dev(d_out_ids); free_dev(d_finished);
        free_dev(d_step); free_dev(d_all_done); free_dev(d_done_len);
        cap_B = 0; cap_S_enc = 0; cap_S_dec = 0; cap_logits = 0; cap_rows = 0;
    }

    void free_beam_buffers() {
        for (void** p : { &d_beam_head, &d_beam_slots, &d_beam_parts, &d_beam_best }) free_dev(*p);
        if (h_beam_head) { cudaFreeHost(h_beam_head); h_beam_head = nullptr; }
        if (h_beam_slots) { cudaFreeHost(h_beam_slots); h_beam_slots = nullptr; }
        if (h_beam_best) { cudaFreeHost(h_beam_best); h_beam_best = nullptr; }
        cap_beam_rows = 0; cap_beam_steps = 0;
    }

    bool ensure_beam_buffers(int rows, int steps, std::string& err) {
        if (rows <= cap_beam_rows && steps <= cap_beam_steps) return true;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        capture_fails.clear();
        const size_t R = (size_t)std::max(rows, cap_beam_rows), S = (size_t)std::max(steps, cap_beam_steps);
        free_beam_buffers();
        const size_t head = (2 + R + R + 1 + R * (S + 1)) * sizeof(int), slots = R * S * sizeof(uint16_t);
        const size_t parts = R * (size_t)((cfg.vocab_size + kBeamChunk - 1) / kBeamChunk) * kBeamPartStride * sizeof(float);
        const size_t best = R * 2 * kMaxBeams * 2 * sizeof(float);
        bool ok = alloc_dev(d_beam_head, head, err, "d_beam_head") && alloc_dev(d_beam_slots, slots, err, "d_beam_slots") &&
                  alloc_dev(d_beam_parts, parts, err, "d_beam_parts") &&
                  alloc_dev(d_beam_best, best, err, "d_beam_best");
        const auto host = [&](void** p, size_t bytes) {
            if (!ok) return;
            const cudaError_t ce = cudaHostAlloc(p, bytes, cudaHostAllocDefault);
            if (ce != cudaSuccess) { *p = nullptr; ok = false; err = std::string("cudaHostAlloc(beam) failed: ") + cudaGetErrorString(ce); }
        };
        host((void**)&h_beam_head, head); host((void**)&h_beam_slots, slots); host((void**)&h_beam_best, best);
        if (!ok) { free_beam_buffers(); return false; }
        cap_beam_rows = (int)R; cap_beam_steps = (int)S;
        return true;
    }

    // N2: Checked cudaMalloc — on OOM, frees all workspace buffers and leaves cap_* == 0!
    // `logits`: rows over the whole vocabulary that the call needs at once. A search looks at the last position of each text
    // only. Room for every position would be 4 GB for 32 texts of 128 tokens and the 250112 words of mT5.
    bool ensure_buffers(int B, int S_enc, int S_dec, int logits, std::string& err, int rows = 0) {
        if (rows < B) rows = B;
        if (B <= cap_B && S_enc <= cap_S_enc && S_dec <= cap_S_dec && logits <= cap_logits && rows <= cap_rows) return true;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        capture_fails.clear();

        int nB  = std::max(B, cap_B);
        int nSe = std::max(S_enc, std::max(cap_S_enc, 1));
        int nSd = std::max(S_dec, std::max(cap_S_dec, 1));
        int nS  = std::max(nSe, nSd);
        const int nR = std::max(rows, cap_rows);
        const auto tiles = [](size_t rows) { return (rows + 63) / 64 * 64; };  // tf_cuda_lean_gemm.h reads whole tiles
        size_t nM = tiles(std::max((size_t)nB * (size_t)nS, (size_t)nR));
        const int nL = std::max(std::max(logits, cap_logits), 1);
        const size_t D = (size_t)cfg.d_model, ID = (size_t)cfg.inner_dim, real = real_bytes();
        int mlp_in_dim = (cfg.act_type == 3) ? (2 * cfg.mlp_dim) : cfg.mlp_dim;

        free_workspace();

        bool ok = true;
        ok = ok && alloc_dev(d_enc_ids,     (size_t)nB * nSe * sizeof(int), err, "d_enc_ids");
        ok = ok && alloc_dev(d_enc_mask,    (size_t)nB * nSe * sizeof(int), err, "d_enc_mask");
        ok = ok && alloc_dev(d_dec_ids,     (size_t)nB * nSd * sizeof(int), err, "d_dec_ids");
        ok = ok && alloc_dev(d_dec_mask,    (size_t)nB * nSd * sizeof(int), err, "d_dec_mask");
        ok = ok && alloc_dev(d_res,         nM * D * 4, err, "d_res");
        ok = ok && alloc_dev(d_xnorm,       nM * D * real, err, "d_xnorm");
        ok = ok && alloc_dev(d_enc_out,     tiles((size_t)nB * nSe) * D * real, err, "d_enc_out");
        ok = ok && alloc_dev(d_qkv,         nM * 3 * ID * real, err, "d_qkv");
        ok = ok && alloc_dev(d_attn,        nM * ID * real, err, "d_attn");
        ok = ok && alloc_dev(d_mlp_in,      nM * (size_t)mlp_in_dim * real, err, "d_mlp_in");
        ok = ok && alloc_dev(d_mlp_out,     nM * (size_t)cfg.mlp_dim * real, err, "d_mlp_out");
        if (cfg.compute_f32 && cfg.has_lm_head) ok = ok && alloc_dev(d_head_in, (size_t)nL * D * 2, err, "d_head_in");
        if (ok && cfg.has_lm_head) {
            bool need_pad = (cfg.vocab_size_pad != cfg.vocab_size) || cfg.has_lm_bias;
            if (need_pad) {
                ok = ok && alloc_dev(d_logits_pad, (size_t)nL * (size_t)cfg.vocab_size_pad * 4, err, "d_logits_pad");
            }
            ok = ok && alloc_dev(d_logits,   (size_t)nL * (size_t)cfg.vocab_size * 4, err, "d_logits");
            ok = ok && alloc_dev(d_out_ids,  (size_t)nB * (size_t)(nSd + 1) * sizeof(int), err, "d_out_ids");
            ok = ok && alloc_dev(d_finished, (size_t)nB * sizeof(int), err, "d_finished");
            ok = ok && alloc_dev(d_step,     sizeof(int), err, "d_step");
            ok = ok && alloc_dev(d_all_done, sizeof(int), err, "d_all_done");
            ok = ok && alloc_dev(d_done_len, sizeof(int), err, "d_done_len");
        }
        if (ok && cfg.dec_layers > 0) {
            size_t self_sz  = (size_t)cfg.dec_layers * nR * cfg.num_heads * nSd * cfg.head_dim * real;
            size_t cross_sz = (size_t)cfg.dec_layers * nB * cfg.num_heads * nSe * cfg.head_dim * real;
            ok = ok && alloc_dev(d_self_k,  self_sz,  err, "d_self_k");
            ok = ok && alloc_dev(d_self_v,  self_sz,  err, "d_self_v");
            ok = ok && alloc_dev(d_cross_k, cross_sz, err, "d_cross_k");
            ok = ok && alloc_dev(d_cross_v, cross_sz, err, "d_cross_v");
            ok = ok && alloc_dev(d_beam_lens, (size_t)nB * sizeof(int), err, "d_beam_lens");
        }
        if (!ok) {
            free_workspace();
            return false;
        }
        if (!h_poll_done) {
            cudaError_t ce = cudaHostAlloc((void**)&h_poll_done, 2 * sizeof(int), cudaHostAllocDefault);
            if (ce != cudaSuccess) {
                h_poll_done = nullptr;
                free_workspace();
                err = std::string("cudaHostAlloc(h_poll_done) failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        cap_B = nB; cap_S_enc = nSe; cap_S_dec = nSd; cap_logits = nL; cap_rows = nR;
        return true;
    }

    // Longest sequence a new relative bias table covers. The attention kernels read a table from its centre, so one
    // table serves every shorter sequence. Growing in powers of two keeps captured graphs, which hold the table's
    // address, valid when lengths change from call to call.
    static int rel_table_len(int S) {
        int len = 256;
        while (len < S) len *= 2;
        return len;
    }

    // N2: Checked cudaMalloc for relative bias 1D tables
    bool ensure_rel_tables(int S_enc, int S_dec, std::string& err) {
        if (!cfg.has_rel_pos) return true;
        int n_enc_tbl = cfg.per_layer_rel_bias ? cfg.enc_layers : 1;
        if (S_enc > cached_enc_rel_S) {
            S_enc = rel_table_len(S_enc);
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            for (void*& p : d_enc_rel_1d) free_dev(p);
            d_enc_rel_1d.assign((size_t)n_enc_tbl, nullptr);
            cached_enc_rel_S = -1;
            size_t bytes = (size_t)cfg.num_heads * (size_t)(2 * S_enc - 1) * sizeof(float);
            for (int l = 0; l < n_enc_tbl; ++l) {
                if (!alloc_dev(d_enc_rel_1d[l], bytes, err, "d_enc_rel_1d")) {
                    for (void*& p : d_enc_rel_1d) free_dev(p);
                    d_enc_rel_1d.clear();
                    return false;
                }
                const void* re = wptr(enc_layers[l].rel_bias);
                RelBiasParams rp { S_enc, cfg.num_heads, cfg.num_buckets, cfg.max_distance, 1 };
                void* args[] = { &re, &d_enc_rel_1d[l], &rp };
                launch(fn_rel_bias, (uint32_t)((2 * S_enc - 1 + 255) / 256), (uint32_t)cfg.num_heads, 1, 256, 1, 1, args);
            }
            cached_enc_rel_S = S_enc;
        }
        if (cfg.dec_layers > 0 && S_dec > 0 && S_dec > cached_dec_rel_S) {
            S_dec = rel_table_len(S_dec);
            tfcuda::graph_clear(ctx);
            warmed_graphs.clear();
            int n_dec_tbl = cfg.per_layer_rel_bias ? cfg.dec_layers : 1;
            for (void*& p : d_dec_rel_1d) free_dev(p);
            d_dec_rel_1d.assign((size_t)n_dec_tbl, nullptr);
            cached_dec_rel_S = -1;
            size_t bytes = (size_t)cfg.num_heads * (size_t)(2 * S_dec - 1) * sizeof(float);
            for (int l = 0; l < n_dec_tbl; ++l) {
                if (!alloc_dev(d_dec_rel_1d[l], bytes, err, "d_dec_rel_1d")) {
                    for (void*& p : d_dec_rel_1d) free_dev(p);
                    d_dec_rel_1d.clear();
                    return false;
                }
                const void* re = wptr(dec_layers[l].rel_bias);
                RelBiasParams rp { S_dec, cfg.num_heads, cfg.num_buckets, cfg.max_distance, 0 };
                void* args[] = { &re, &d_dec_rel_1d[l], &rp };
                launch(fn_rel_bias, (uint32_t)((2 * S_dec - 1 + 255) / 256), (uint32_t)cfg.num_heads, 1, 256, 1, 1, args);
            }
            cached_dec_rel_S = S_dec;
        }
        return !lt.failed;
    }

    template <class Fn>
    void run_or_graph(uint64_t gkey, Fn&& body) {
        if (tfcuda::graph_has(ctx, gkey)) {
            lt.failed |= !tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey) && capture_fails[gkey] < tfcuda::kCaptureTries) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                body();
                if (!lt.failed && cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, kMaxCachedGraphs);
                    lt.failed |= !tfcuda::graph_launch(ctx, gkey);
                } else {
                    lt.failed = false;
                    capture_fails[gkey]++;
                    body();
                }
            } else {
                capture_fails[gkey]++;
                body();
            }
        } else {
            body();
            if (!lt.failed) {
                if (warmed_graphs.size() >= kMaxWarmedKeys) {
                    warmed_graphs.clear();
                    capture_fails.clear();
                }
                warmed_graphs.insert(gkey);
            }
        }
    }

    // Blocks for S rows of one head: 64 rows each with tensor cores, 8 in FP32
    uint32_t rows_grid(int S) const { return (uint32_t)(cfg.compute_f32 ? (S + 7) / 8 : (S + 63) / 64); }

    // Packs the weights of the products that run over whole texts for tf_cuda_lean_gemm.h.
    void prepare_lean() {
        if (cfg.compute_f32) return;
        const int D = cfg.d_model, ID = cfg.inner_dim, F = cfg.mlp_dim, F1 = cfg.act_type == 3 ? 2 * F : F;
        const auto pack = [&](uint64_t w, int N, int K) { return lt.lean.prepare_cut(ctx, wptr(w), N, K); };
        bool ok = true;
        for (const EncLayerOffs& lo : enc_layers)
            ok = ok && pack(lo.qkv_w, 3 * ID, D) && pack(lo.out_w, D, ID) && pack(lo.fc1_w, F1, D) && pack(lo.fc2_w, D, F);
        for (const DecLayerOffs& lo : dec_layers) ok = ok && pack(lo.cross_kv_w, 2 * ID, D);
        if (ok) lt.lean_rows = 64;  // one tile. For the 1 to 32 rows of a decoder step cuBLASLt is faster
        else lt.lean.release();
    }

    // Compiles tf_t5bart_step.cuh for this model. Without it the captured graph of separate kernels runs the steps.
    void prepare_steps() {
        const char* env = std::getenv("TF_T5BART_STEPS");
        const int D = cfg.d_model, ID = cfg.inner_dim, F = cfg.mlp_dim, L = cfg.dec_layers;
        if ((env && env[0] == '0') || L < 1 || !cfg.has_lm_head || cfg.head_dim != 64 || ctx.sm_arch < 75) return;
        if (D % 128 || ID % 128 || F % 128 || D > 1024 || ID > 1024 || L * sizeof(StepLayer) + sizeof(StepParams) > kStepParamBytes) return;
        if (cfg.has_rel_pos && cfg.has_pos_emb) return;
        int cooperative = 0;
        if (cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id) != cudaSuccess || !cooperative) return;
        int parts = std::max(1, (F + D / 2) / D);  // of the channels of the second MLP product: about as wide as the other products
        while (F % (parts * 128)) --parts;
        const std::string path = tfcuda::resolve_shader_path("tf_t5bart_step.cuh", "t5bart");
        const std::string src = path.empty() ? std::string() : tfcuda::read_text_file_str(path);
        if (src.empty()) return;
        const auto def = [](const char* name, int v) { return std::string("-DT5S_") + name + "=" + std::to_string(v); };
        // Weights and a vocabulary of fewer bytes help where memory holds the processors back. An L4 gives each of them 2.5 bytes in a
        // clock, an A10G 4.4, a T4 5. An A100 gives 10: there few texts in FP32 are faster with the graph (umt5-small: 40.1 ms against
        // 36.5 ms with one text, 43.0 ms against 53.1 ms with eight), and FP16 models with the whole vocabulary (t5-small, 32 texts:
        // 22.2 ms against 20.2 ms). Between them many texts need a large vocabulary for a gain (32 texts on a T4, whole and in six bits:
        // t5-base 92.5 ms and 94.9 ms, bart-base 41.3 ms and 38.2 ms). A kernel that cannot read six bits is compiled without a trace of
        // that: its products get more registers.
        const double memory = memory_per_clock();
        const bool plenty = memory > 8.0, screen = cfg.compute_f32 || !plenty;
        if (!cfg.compute_f32 && memory > 4.0 && (size_t)cfg.vocab_size * D < (size_t)32 << 20) screen_rows = 16;
        std::vector<std::string> options = {
            def("D", D), def("H", cfg.num_heads), def("F", F), def("ACT", cfg.act_type), def("LAYERS", L), def("PARTS", parts),
            def("TALL", ctx.sm_arch < 80 ? 2 : 1),  // the cards of compute capability 7.5 are held back by their power limit
            def("PRE", cfg.is_pre_ln ? 1 : 0), def("RMS", cfg.is_rms ? 1 : 0),
            def("F32", cfg.compute_f32 ? 1 : 0), def("SCREEN", screen ? screen_rows : 0) };
        if (cfg.compute_f32) options.push_back("-DTF_CUDA_STRICT_IEEE=1");
        const CUmodule m = tfcuda::compile_or_load_module(ctx, "tf_t5bart_step", src, options, false, nullptr, tfcuda::kProgramParts);
        if (!m) { if (env) std::fprintf(stderr, "t5bart steps: %s\n", ctx.last_error.c_str()); return; }
        CUfunction fn[3] = {};
        const char* names[3] = { "t5b_steps_8", "t5b_steps_16", "t5b_steps_32" };
        for (int i = 0; i < 3; ++i) {
            int resident = 0;
            if (!(fn[i] = tfcuda::find_kernel(ctx, m, names[i])) ||
                cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, fn[i], kStepThreads, 0) != CUDA_SUCCESS || resident < 1) return;
        }
        if (cudaMalloc(&d_step_arrived, sizeof(unsigned)) != cudaSuccess) { d_step_arrived = nullptr; return; }
        cudaMemsetAsync(d_step_arrived, 0, sizeof(unsigned), ctx.stream);
        for (int i = 0; i < 2; ++i)
            if (cudaHostAlloc((void**)&h_step_done[i], sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_step[i], cudaEventDisableTiming) != cudaSuccess) return;
        const char* lead = std::getenv("TF_T5BART_LEAD");
        step_lead_kb = lead ? std::atoi(lead) : 16;
        // On compute capability 7.5 memory rests at a barrier. With one or two texts and matrices this large that costs more than the
        // launches of the graph do (bart-large-cnn on a T4: 155 ms against 141 ms with one text, 157 ms against 170 ms with four).
        step_min_rows = ctx.sm_arch < 80 && D >= 1024 ? 3 : 1;
        if (cfg.compute_f32 && plenty) step_min_rows = 5;
        if (cfg.compute_f32 && !prepare_step_weights(m)) return;
        if (screen) prepare_screen(m);
        for (int i = 0; i < 3; ++i) fn_steps[i] = fn[i];
    }

    // Bytes that the memory of the card can give to each of its processors in a clock
    double memory_per_clock() const {
        int bits = 0, memory = 0, clock = 0;
        if (cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, ctx.device_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&memory, cudaDevAttrMemoryClockRate, ctx.device_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, ctx.device_id) != cudaSuccess || clock <= 0) return 0.0;
        return bits / 8.0 * 2.0 * memory / ((double)clock * ctx.sm_count);
    }

    // The six matrices of a layer for the persistent kernel, and how many weights each has
    std::array<std::pair<uint64_t, size_t>, 6> step_weights(int l) const {
        const DecLayerOffs& o = dec_layers[l];
        const size_t D = (size_t)cfg.d_model, ID = (size_t)cfg.inner_dim, F = (size_t)cfg.mlp_dim;
        return { { { o.self_qkv_w, 3 * ID * D }, { o.self_out_w, ID * D }, { o.cross_q_w, ID * D }, { o.cross_out_w, ID * D },
                   { o.fc1_w, (cfg.act_type == 3 ? 2 : 1) * F * D }, { o.fc2_w, F * D } } };
    }

    bool prepare_step_weights(CUmodule m) {
        const CUfunction pack = tfcuda::find_kernel(ctx, m, "t5b_steps_pack");
        std::string err;
        size_t count = 0, at = 0;
        for (int l = 0; l < cfg.dec_layers; ++l) for (const auto& w : step_weights(l)) count += w.second;
        if (!pack || !alloc_dev(d_step_weights, count * 3, err, "d_step_weights")) return false;
        for (int l = 0; l < cfg.dec_layers; ++l) {
            for (const auto& w : step_weights(l)) {
                const void* from = wptr(w.first);
                void* to = static_cast<char*>(d_step_weights) + at * 3;
                int pieces = (int)(w.second / 128);
                void* args[] = { &from, &to, &pieces };
                launch(pack, (uint32_t)((pieces + 7) / 8), 1, 1, 256, 1, 1, args);
                at += w.second;
            }
        }
        return true;
    }

    // The vocabulary in six bits. Without room for it the steps read the FP16 weights.
    void prepare_screen(CUmodule m) {
        const size_t V = (size_t)cfg.vocab_size, D = (size_t)cfg.d_model, rows = (V + 15) / 16 * 16;
        const CUfunction columns = tfcuda::find_kernel(ctx, m, "t5b_screen_columns"), pack = tfcuda::find_kernel(ctx, m, "t5b_screen_pack");
        std::string err;
        if (!columns || !pack) return;
        if (!alloc_dev(d_head6, rows * D / 4 * 3, err, "d_head6") || !alloc_dev(d_head6_rows, rows * 8, err, "d_head6_rows") ||
            !alloc_dev(d_columns, D * 4, err, "d_columns")) {
            free_dev(d_head6); free_dev(d_head6_rows); free_dev(d_columns);
            return;
        }
        const void* head = wptr(lm_head_w);
        const void* gain = cfg.has_dec_final_ln ? wptr(dec_final_ln_w) : cfg.is_pre_ln ? nullptr : wptr(dec_layers[cfg.dec_layers - 1].ln3_w);
        void* cargs[] = { &head, &gain, &d_columns, &cfg.vocab_size };
        launch(columns, (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1, cargs);
        cudaMemsetAsync(d_head6_rows, 0, rows * 8, ctx.stream);
        void* pargs[] = { &head, &d_columns, &d_head6, &d_head6_rows, &cfg.vocab_size };
        launch(pack, (uint32_t)((V + 7) / 8), 1, 1, 256, 1, 1, pargs);
    }

    void free_steps() {
        free_dev(d_step_work); free_dev(d_step_arrived); free_dev(d_head6); free_dev(d_head6_rows); free_dev(d_columns); free_dev(d_step_weights);
        cap_step_work = 0;
        for (int i = 0; i < 2; ++i) {
            if (h_step_done[i]) { cudaFreeHost(h_step_done[i]); h_step_done[i] = nullptr; }
            if (ev_step[i]) { cudaEventDestroy(ev_step[i]); ev_step[i] = nullptr; }
        }
        for (CUfunction& f : fn_steps) f = nullptr;
    }

    // All steps of a greedy search, after encoder_lens(), the encoder and t5b_greedy_init. Two launches are under way at a time:
    // when the texts end in the first one, the second one returns at once. fn_steps is null afterwards when the card refused.
    bool run_steps(int B, int S_enc, bool has_mask, int total_steps, const GreedyStepParams& g, std::string& err) {
        const CUfunction fn = fn_steps[B <= 8 ? 0 : B <= 16 ? 1 : 2];
        const size_t D = (size_t)cfg.d_model, ID = (size_t)cfg.inner_dim, F = (size_t)cfg.mlp_dim, R = (size_t)B, blocks = (size_t)ctx.sm_count;
        const size_t parts = F / D + 1, real = real_bytes();
        constexpr int kWork = 13, kArrivals = 8;  // which of them starts with zeros
        const size_t sizes[kWork] = { R * D * 4, parts * R * D * 4, blocks * (kStepThreads / 32) * 2 * 96 * 4, R * blocks * 8,
                                      R * D * real, R * ID * real, R * ID * real, R * F * real, R * cfg.num_heads * 4,
                                      R * (size_t)(total_steps + 1) * 4, 32 * 4, R * 16, R * 2 * D };
        size_t need = 0, arrivals = 0;
        for (int i = 0; i < kWork; ++i) {
            if (i == kArrivals) arrivals = need;
            need += (sizes[i] + 255) / 256 * 256;
        }
        if (need > cap_step_work) {
            if (tfcuda::synchronize(ctx) != cudaSuccess) { err = "sync failed"; return false; }
            free_dev(d_step_work);
            cap_step_work = 0;
            if (!alloc_dev(d_step_work, need, err, "d_step_work")) return false;
            cap_step_work = need;
        }
        if (cudaMemsetAsync(static_cast<char*>(d_step_work) + arrivals, 0, sizes[kArrivals], ctx.stream) != cudaSuccess ||
            cudaMemsetAsync(d_step_arrived, 0, sizeof(unsigned), ctx.stream) != cudaSuccess) { err = "memset failed"; return false; }

        alignas(16) char bytes[kStepParamBytes] = {};
        StepLayer* layers = reinterpret_cast<StepLayer*>(bytes);
        size_t weights = 0;  // before this one
        for (int l = 0; l < cfg.dec_layers; ++l) {
            const DecLayerOffs& o = dec_layers[l];
            const auto w = step_weights(l);
            const uint64_t b[6] = { o.self_qkv_b, o.self_out_b, o.cross_q_b, o.cross_out_b, o.fc1_b, o.fc2_b };
            const uint64_t nw[3] = { o.ln1_w, o.ln2_w, o.ln3_w }, nb[3] = { o.ln1_b, o.ln2_b, o.ln3_b };
            for (int i = 0; i < 6; ++i) {
                layers[l].w[i] = d_step_weights ? static_cast<const char*>(d_step_weights) + weights * 3 : wptr(w[i].first);
                layers[l].bias[i] = cfg.has_bias ? wptr(b[i]) : nullptr;
                weights += w[i].second;
            }
            for (int i = 0; i < 3; ++i) { layers[l].norm_w[i] = wptr(nw[i]); layers[l].norm_b[i] = cfg.is_rms ? nullptr : wptr(nb[i]); }
            layers[l].rel = cfg.has_rel_pos ? d_dec_rel_1d[cfg.per_layer_rel_bias ? l : 0] : nullptr;
        }
        StepParams& p = *reinterpret_cast<StepParams*>(layers + cfg.dec_layers);
        p.embed = wptr(dec_tok_emb); p.head = wptr(lm_head_w); p.head_bias = cfg.has_lm_bias ? wptr(lm_head_b) : nullptr;
        p.head6 = B <= screen_rows ? d_head6 : nullptr; p.head6_rows = d_head6_rows; p.columns = d_columns;
        p.place = cfg.has_pos_emb ? wptr(dec_pos_emb) : nullptr;
        p.first_w = cfg.has_emb_ln ? wptr(dec_emb_ln_w) : nullptr; p.first_b = cfg.has_emb_ln && !cfg.is_rms ? wptr(dec_emb_ln_b) : nullptr;
        p.last_w = cfg.has_dec_final_ln ? wptr(dec_final_ln_w) : nullptr; p.last_b = cfg.has_dec_final_ln && !cfg.is_rms ? wptr(dec_final_ln_b) : nullptr;
        p.self_k = d_self_k; p.self_v = d_self_v; p.cross_k = d_cross_k; p.cross_v = d_cross_v;
        p.mask = has_mask ? d_enc_mask : nullptr; p.lens = d_beam_lens;
        void** work[kWork] = { &p.x, &p.sum, &p.part, &p.best, &p.xn, &p.q, &p.a, &p.act, &p.arrivals, &p.bans, &p.low, &p.x8_text, &p.x8 };
        char* at = static_cast<char*>(d_step_work);
        for (int i = 0; i < kWork; ++i) { *work[i] = at; at += (sizes[i] + 255) / 256 * 256; }
        p.tokens = d_dec_ids; p.out = d_out_ids; p.finished = d_finished;
        p.step = d_step; p.all_done = d_all_done; p.done_len = d_done_len; p.arrived = d_step_arrived;
        p.B = B; p.S = S_enc; p.self_cap = cap_S_dec; p.cross_cap = cap_S_enc; p.rel_center = cached_dec_rel_S - 1;
        p.V = cfg.vocab_size; p.V_pad = cfg.vocab_size_pad; p.max_pos = cfg.max_pos; p.pos_offset = cfg.pos_offset;
        p.run = kStepTokens; p.lead = step_lead_kb;
        p.total_steps = total_steps; p.max_new = g.max_new_tokens; p.pad = g.pad_id; p.eos = g.eos_id;
        p.forced_bos = g.forced_bos_id; p.forced_eos = g.forced_eos_id; p.min_length = g.min_length; p.ngram = g.no_repeat_ngram_size;
        p.head_scale = cfg.lm_head_scale; p.embed_scale = cfg.emb_scale; p.eps = cfg.ln_eps; p.scale = cfg.attn_scale;

        void* args[] = { bytes };
        for (int k = 0; k * kStepTokens < g.max_new_tokens; ++k) {
            const CUresult cr = cuLaunchCooperativeKernel(fn, (unsigned)ctx.sm_count, 1, 1, kStepThreads, 1, 1, 0, (CUstream)ctx.stream, args);
            if (cr != CUDA_SUCCESS && k == 0) {  // nothing has run yet: the graph takes over, for this search and later ones
                for (CUfunction& f : fn_steps) f = nullptr;
                return true;
            }
            if (cr != CUDA_SUCCESS) { err = "t5b_steps launch failed with CUDA error " + std::to_string((int)cr); return false; }
            if ((k + 1) * kStepTokens >= g.max_new_tokens) break;
            if (cudaMemcpyAsync(h_step_done[k & 1], d_all_done, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess ||
                cudaEventRecord(ev_step[k & 1], ctx.stream) != cudaSuccess ||
                (k > 0 && cudaEventSynchronize(ev_step[~k & 1]) != cudaSuccess)) { err = "decode step sync failed"; return false; }
            if (k > 0 && *h_step_done[~k & 1]) break;
        }
        return true;
    }

    void run_encoder_gpu(int B, int S, bool has_mask) {
        int D = cfg.d_model, ID = cfg.inner_dim, M = B * S;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;

        // 1. Embeddings (+ optional emb_ln or L0 pre-norm)
        {
            const void* te = wptr(enc_tok_emb);
            const void* pe = wptr(cfg.has_pos_emb ? enc_pos_emb : 0);
            const void* lw = wptr(cfg.has_emb_ln ? enc_emb_ln_w : (cfg.is_pre_ln ? enc_layers[0].ln1_w : 0));
            const void* lb = wptr(cfg.has_emb_ln ? enc_emb_ln_b : (cfg.is_pre_ln && !cfg.is_rms ? enc_layers[0].ln1_b : 0));
            const int* no_step = nullptr;
            EmbedParams ep { B, S, D, cfg.vocab_size, cfg.max_pos, cfg.pos_offset, 0,
                             cfg.has_pos_emb, cfg.has_emb_ln, cfg.is_rms,
                             (cfg.is_pre_ln && !cfg.has_emb_ln) ? 1 : 0, cfg.emb_scale, cfg.ln_eps };
            void* args[] = { &d_enc_ids, &te, &pe, &lw, &lb, &no_step, &d_res, &d_xnorm, &ep };
            launch(fn_embed, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            if (cfg.has_emb_ln && cfg.is_pre_ln) {
                const void* l0w = wptr(enc_layers[0].ln1_w);
                const void* l0b = wptr(!cfg.is_rms ? enc_layers[0].ln1_b : 0);
                int wf32 = 0;
                NormParams np { M, D, cfg.is_rms, !cfg.is_rms, cfg.ln_eps };
                void* nargs[] = { &d_res, &l0w, &l0b, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, nargs);
            }
        }

        // 2. Encoder Layers
        void* mask_ptr = has_mask ? d_enc_mask : nullptr;
        CUfunction fa = cfg.has_rel_pos
            ? (has_mask ? fn_fa_enc_rel_mask : fn_fa_enc_rel)
            : (has_mask ? fn_fa_enc_mask : fn_fa_enc);
        if (!fa) {
            ctx.last_error = "Encoder requires SM >= 75 with head_dim multiple of 8 <= 128";
            lt.failed = true;
            return;
        }

        for (int l = 0; l < cfg.enc_layers; ++l) {
            const EncLayerOffs& lo = enc_layers[l];
            if (cfg.has_bias && lt.lean_nt(tfcuda::LeanGemm::TO_F16, M, {d_xnorm}, wptr(lo.qkv_w), {d_qkv}, wptr(lo.qkv_b))) {
            } else if (M <= 4 && cfg.has_bias) {
                lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M, 3 * ID, D, false, 1.0f, 0.0f, wptr(lo.qkv_b), 0);
            } else if (M > 4 && cfg.has_bias && d_enc_qkv_b16[l] && supports_epi(M, 3 * ID, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.qkv_w), d_qkv, M, 3 * ID, D, CUBLASLT_EPILOGUE_BIAS, d_enc_qkv_b16[l]);
            } else {
                lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M, 3 * ID, D, false, 1.0f, 0.0f);
                if (cfg.has_bias) add_bias_f16(d_qkv, lo.qkv_b, M, 3 * ID);
            }

            void* rb = cfg.has_rel_pos ? d_enc_rel_1d[cfg.per_layer_rel_bias ? l : 0] : nullptr;
            int rel_center = cached_enc_rel_S - 1;
            AttnParams ap { B, S, S, cfg.num_heads, cfg.head_dim, 0, 0, cfg.attn_scale };
            void* aargs[] = { &d_qkv, &rb, &mask_ptr, &d_attn, &rel_center, &ap };
            launch(fa, rows_grid(S), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, aargs);

            lt.gemm_nt(d_attn, wptr(lo.out_w), d_res, M, D, ID, true, 1.0f, 1.0f);
            {
                const void* ob = wptr(cfg.has_bias ? lo.out_b : 0);
                const void* lw = wptr(cfg.is_pre_ln ? lo.ln2_w : lo.ln1_w);
                const void* lb = wptr(!cfg.is_rms ? (cfg.is_pre_ln ? lo.ln2_b : lo.ln1_b) : 0);
                ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, cfg.is_pre_ln, cfg.ln_eps };
                void* args[] = { &d_res, &ob, &lw, &lb, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }

            // FFN. With the GELU in the product the activations stay in its blocked layout.
            using Lean = tfcuda::LeanGemm;
            const bool blocked = cfg.act_type == 1 && lt.to_lean(M, wptr(lo.fc2_w)) &&
                                 lt.lean_nt(Lean::TO_F16_GELU, M, {d_xnorm}, wptr(lo.fc1_w), {d_mlp_out, true}, wptr(cfg.has_bias ? lo.fc1_b : 0));
            if (blocked) {
            } else if (cfg.act_type == 3 && M <= lt.few_rows &&
                lt.gemv_geglu(d_xnorm, wptr(lo.fc1_w), cfg.has_bias ? wptr(lo.fc1_b) : nullptr, d_mlp_out, M, cfg.mlp_dim, D)) {
                // Fused GeGLU GEMV completed directly into d_mlp_out!
            } else if (M <= lt.few_rows && (cfg.act_type == 0 || cfg.act_type == 1)) {
                int gemv_act = (cfg.act_type == 0) ? 1 : 3; // 1=ReLU, 3=GELU_exact
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp_out, M, cfg.mlp_dim, D, false, 1.0f, 0.0f,
                           cfg.has_bias ? wptr(lo.fc1_b) : nullptr, gemv_act);
            } else if (M > 4 && cfg.act_type == 0 && !lt.to_lean(M, wptr(lo.fc1_w)) && (!cfg.has_bias || d_enc_fc1_b16[l]) &&
                       supports_epi(M, cfg.mlp_dim, D, cfg.has_bias ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.fc1_w), d_mlp_out, M, cfg.mlp_dim, D,
                               cfg.has_bias ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU,
                               cfg.has_bias ? d_enc_fc1_b16[l] : nullptr);
            } else if (M > 4 && cfg.act_type == 2 && (!cfg.has_bias || d_enc_fc1_b16[l]) &&
                       supports_epi(M, cfg.mlp_dim, D, cfg.has_bias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.fc1_w), d_mlp_out, M, cfg.mlp_dim, D,
                               cfg.has_bias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU,
                               cfg.has_bias ? d_enc_fc1_b16[l] : nullptr);
            } else {
                int fc1_out = (cfg.act_type == 3) ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_out, D, false, 1.0f, 0.0f);
                const void* fb1 = wptr(cfg.has_bias ? lo.fc1_b : 0);
                ActParams acp { M, cfg.mlp_dim, cfg.act_type, cfg.has_bias };
                void* args[] = { &d_mlp_in, &fb1, &d_mlp_out, &acp };
                launch(fn_bias_act, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), clamp_gy((uint32_t)((M + 3) / 4)), 1, 64, 4, 1, args);
            }
            if (blocked) lt.failed |= !lt.lean_nt(Lean::ADD_F32, M, {d_mlp_out, true}, wptr(lo.fc2_w), {d_res});
            else lt.gemm_nt(d_mlp_out, wptr(lo.fc2_w), d_res, M, D, cfg.mlp_dim, true, 1.0f, 1.0f);
            bool has_next = (l + 1 < cfg.enc_layers);
            {
                const void* fb2 = wptr(cfg.has_bias ? lo.fc2_b : 0);
                if (cfg.is_pre_ln && !has_next) {
                    if (cfg.has_enc_final_ln) {
                        const void* lw = wptr(enc_final_ln_w);
                        const void* lb = wptr(!cfg.is_rms ? enc_final_ln_b : 0);
                        ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, 0, cfg.ln_eps };
                        void* args[] = { &d_res, &fb2, &lw, &lb, &d_enc_out, &rnp };
                        launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                    } else {
                        const void* zw = nullptr;
                        ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 0, 1, cfg.ln_eps };
                        void* args[] = { &d_res, &fb2, &zw, &zw, &d_enc_out, &rnp };
                        launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                    }
                } else {
                    const void* lw = wptr(cfg.is_pre_ln ? enc_layers[l + 1].ln1_w : lo.ln2_w);
                    const void* lb = wptr(!cfg.is_rms ? (cfg.is_pre_ln ? enc_layers[l + 1].ln1_b : lo.ln2_b) : 0);
                    void* dst_xn = (!cfg.is_pre_ln && !has_next) ? d_enc_out : d_xnorm;
                    ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, cfg.is_pre_ln, cfg.ln_eps };
                    void* args[] = { &d_res, &fb2, &lw, &lb, &dst_xn, &rnp };
                    launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
            }
        }
    }

    void precompute_cross_kv(int B, int S_enc) {
        int D = cfg.d_model, ID = cfg.inner_dim, M_enc = B * S_enc;
        size_t layer_stride = (size_t)B * cfg.num_heads * cap_S_enc * cfg.head_dim;
        const int* no_step = nullptr;
        for (int l = 0; l < cfg.dec_layers; ++l) {
            const DecLayerOffs& lo = dec_layers[l];
            if (cfg.has_bias && lt.lean_nt(tfcuda::LeanGemm::TO_F16, M_enc, {d_enc_out}, wptr(lo.cross_kv_w), {d_qkv}, wptr(lo.cross_kv_b))) {
            } else if (M_enc <= 4 && cfg.has_bias) {
                lt.gemm_nt(d_enc_out, wptr(lo.cross_kv_w), d_qkv, M_enc, 2 * ID, D, false, 1.0f, 0.0f, wptr(lo.cross_kv_b), 0);
            } else if (M_enc > 4 && cfg.has_bias && d_dec_ckv_b16[l] && supports_epi(M_enc, 2 * ID, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt.gemm_nt_epi(d_enc_out, wptr(lo.cross_kv_w), d_qkv, M_enc, 2 * ID, D, CUBLASLT_EPILOGUE_BIAS, d_dec_ckv_b16[l]);
            } else {
                lt.gemm_nt(d_enc_out, wptr(lo.cross_kv_w), d_qkv, M_enc, 2 * ID, D, false, 1.0f, 0.0f);
                if (cfg.has_bias) add_bias_f16(d_qkv, lo.cross_kv_b, M_enc, 2 * ID);
            }
            void *ck = real_at(d_cross_k, l * layer_stride), *cv = real_at(d_cross_v, l * layer_stride);
            int src_stride = 2 * ID, k_off = 0, v_off = ID;
            KVScatterParams sp { B, S_enc, cfg.num_heads, cfg.head_dim, cap_S_enc, 0 };
            void* args[] = { &d_qkv, &ck, &cv, &no_step, &src_stride, &k_off, &v_off, &sp };
            launch(fn_kv_scatter, (uint32_t)((ID + 63) / 64), clamp_gy((uint32_t)((M_enc + 3) / 4)), 1, 64, 4, 1, args);
        }
    }

    void run_decoder_steps_gpu(
        int B, int S_enc, int S_q, int step_offset,
        bool has_enc_mask, bool has_dec_mask, const int* d_step_ptr,
        bool logits_f16_out = false, int beams = 0)
    {
        // With `beams`, B counts rows (texts * beams), S_q is 1, the state is in d_beam_head and the logits
        // are left as the last product wrote them, see beam_logits().
        int D = cfg.d_model, ID = cfg.inner_dim, M = B * S_q;
        const void* step_ids = beams ? static_cast<int*>(d_beam_head) + 2 : d_dec_ids;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;

        // 1. Decoder Embeddings
        {
            const void* te = wptr(dec_tok_emb);
            const void* pe = wptr(cfg.has_pos_emb ? dec_pos_emb : 0);
            const void* lw = wptr(cfg.has_emb_ln ? dec_emb_ln_w : (cfg.is_pre_ln ? dec_layers[0].ln1_w : 0));
            const void* lb = wptr(cfg.has_emb_ln ? dec_emb_ln_b : (cfg.is_pre_ln && !cfg.is_rms ? dec_layers[0].ln1_b : 0));
            EmbedParams ep { B, S_q, D, cfg.vocab_size, cfg.max_pos, cfg.pos_offset, step_offset,
                             cfg.has_pos_emb, cfg.has_emb_ln, cfg.is_rms,
                             (cfg.is_pre_ln && !cfg.has_emb_ln) ? 1 : 0, cfg.emb_scale, cfg.ln_eps };
            void* args[] = { &step_ids, &te, &pe, &lw, &lb, &d_step_ptr, &d_res, &d_xnorm, &ep };
            launch(fn_embed, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            if (cfg.has_emb_ln && cfg.is_pre_ln) {
                const void* l0w = wptr(dec_layers[0].ln1_w);
                const void* l0b = wptr(!cfg.is_rms ? dec_layers[0].ln1_b : 0);
                int wf32 = 0;
                NormParams np { M, D, cfg.is_rms, !cfg.is_rms, cfg.ln_eps };
                void* nargs[] = { &d_res, &l0w, &l0b, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, nargs);
            }
        }

        size_t self_stride  = (size_t)B * cfg.num_heads * cap_S_dec * cfg.head_dim;
        size_t cross_stride = (size_t)(beams ? B / beams : B) * cfg.num_heads * cap_S_enc * cfg.head_dim;
        int total_k = step_offset + S_q;
        void* enc_m = has_enc_mask ? d_enc_mask : nullptr;
        void* dec_m = has_dec_mask ? d_dec_mask : nullptr;
        const int* no_step = nullptr;
        // One position at a time, with d_beam_lens set by encoder_lens()
        const bool one_step = beams || (S_q == 1 && d_step_ptr && cfg.head_dim == 64);
        const bool use_fa_prefill = (S_q > 1 && d_step_ptr == nullptr && step_offset == 0 && fn_fa_enc && fn_fa_cross);
        CUfunction fa_self = cfg.has_rel_pos
            ? (has_dec_mask ? fn_fa_enc_rel_mask : fn_fa_enc_rel)
            : (has_dec_mask ? fn_fa_enc_mask : fn_fa_enc);
        CUfunction fa_cross = has_enc_mask ? fn_fa_cross_mask : fn_fa_cross;

        for (int l = 0; l < cfg.dec_layers; ++l) {
            const DecLayerOffs& lo = dec_layers[l];
            // Self-Attention QKV
            if (M <= 4 && cfg.has_bias) {
                lt.gemm_nt(d_xnorm, wptr(lo.self_qkv_w), d_qkv, M, 3 * ID, D, false, 1.0f, 0.0f, wptr(lo.self_qkv_b), 0);
            } else if (M > 4 && cfg.has_bias && d_dec_qkv_b16[l] && supports_epi(M, 3 * ID, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.self_qkv_w), d_qkv, M, 3 * ID, D, CUBLASLT_EPILOGUE_BIAS, d_dec_qkv_b16[l]);
            } else {
                lt.gemm_nt(d_xnorm, wptr(lo.self_qkv_w), d_qkv, M, 3 * ID, D, false, 1.0f, 0.0f);
                if (cfg.has_bias) add_bias_f16(d_qkv, lo.self_qkv_b, M, 3 * ID);
            }

            if (one_step) {
                void *sk = real_at(d_self_k, l * self_stride), *sv = real_at(d_self_v, l * self_stride);
                void* rb = cfg.has_rel_pos ? d_dec_rel_1d[cfg.per_layer_rel_bias ? l : 0] : nullptr;
                int kv_max = cap_S_dec, rel_center = cached_dec_rel_S - 1;
                const void* slots = beams ? d_beam_slots : nullptr;
                void* args[] = { &d_qkv, &sk, &sv, &rb, &d_step_ptr, &slots, &d_attn, &B, &cfg.num_heads, &kv_max, &rel_center, &cfg.attn_scale };
                launch(fn_beam_self, (uint32_t)cfg.num_heads, (uint32_t)B, 1, 128, 1, 1, args);
            } else if (use_fa_prefill) {
                void* rb = cfg.has_rel_pos ? d_dec_rel_1d[cfg.per_layer_rel_bias ? l : 0] : nullptr;
                int rel_center = cached_dec_rel_S - 1;
                AttnParams ap { B, S_q, S_q, cfg.num_heads, cfg.head_dim, 1, 0, cfg.attn_scale };
                void* aargs[] = { &d_qkv, &rb, &dec_m, &d_attn, &rel_center, &ap };
                launch(fa_self, rows_grid(S_q), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, aargs);
            } else {
                void *sk = real_at(d_self_k, l * self_stride), *sv = real_at(d_self_v, l * self_stride);
                {
                    int src_stride = 3 * ID, k_off = ID, v_off = 2 * ID;
                    KVScatterParams sp { B, S_q, cfg.num_heads, cfg.head_dim, cap_S_dec, step_offset };
                    void* args[] = { &d_qkv, &sk, &sv, &d_step_ptr, &src_stride, &k_off, &v_off, &sp };
                    launch(fn_kv_scatter, (uint32_t)((ID + 63) / 64), clamp_gy((uint32_t)((M + 3) / 4)), 1, 64, 4, 1, args);
                }
                {
                    void* rb = cfg.has_rel_pos ? d_dec_rel_1d[cfg.per_layer_rel_bias ? l : 0] : nullptr;
                    int q_stride = 3 * ID, kv_max = cap_S_dec, rel_center = cached_dec_rel_S - 1;
                    AttnParams ap { B, S_q, total_k, cfg.num_heads, cfg.head_dim, 1, step_offset, cfg.attn_scale };
                    void* args[] = { &d_qkv, &sk, &sv, &rb, &dec_m, &d_step_ptr, &d_attn, &q_stride, &kv_max, &rel_center, &ap };
                    launch(fn_kv_attn, (uint32_t)S_q, (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                }
            }
            lt.gemm_nt(d_attn, wptr(lo.self_out_w), d_res, M, D, ID, true, 1.0f, 1.0f);
            {
                const void* ob = wptr(cfg.has_bias ? lo.self_out_b : 0);
                const void* lw = wptr(cfg.is_pre_ln ? lo.ln2_w : lo.ln1_w);
                const void* lb = wptr(!cfg.is_rms ? (cfg.is_pre_ln ? lo.ln2_b : lo.ln1_b) : 0);
                ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, cfg.is_pre_ln, cfg.ln_eps };
                void* args[] = { &d_res, &ob, &lw, &lb, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }

            // Cross-Attention (reads precomputed K_cross, V_cross, masked by enc_m!)
            if (M <= 4 && cfg.has_bias) {
                lt.gemm_nt(d_xnorm, wptr(lo.cross_q_w), d_qkv, M, ID, D, false, 1.0f, 0.0f, wptr(lo.cross_q_b), 0);
            } else if (M > 4 && cfg.has_bias && d_dec_cq_b16[l] && supports_epi(M, ID, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.cross_q_w), d_qkv, M, ID, D, CUBLASLT_EPILOGUE_BIAS, d_dec_cq_b16[l]);
            } else {
                lt.gemm_nt(d_xnorm, wptr(lo.cross_q_w), d_qkv, M, ID, D, false, 1.0f, 0.0f);
                if (cfg.has_bias) add_bias_f16(d_qkv, lo.cross_q_b, M, ID);
            }
            {
                void *ck = real_at(d_cross_k, l * cross_stride), *cv = real_at(d_cross_v, l * cross_stride);
                int kv_max = cap_S_enc;
                AttnParams ap { B, S_q, S_enc, cfg.num_heads, cfg.head_dim, 0, 0, cfg.attn_scale };
                if (beams) {
                    void* args[] = { &d_qkv, &ck, &cv, &enc_m, &d_beam_head, &d_beam_lens, &d_attn, &beams, &cfg.num_heads, &kv_max, &cfg.attn_scale };
                    launch(fn_beam_cross, (uint32_t)cfg.num_heads, (uint32_t)((beams + 3) / 4), (uint32_t)(B / beams), 256, 1, 1, args);
                } else if (one_step) {
                    void* args[] = { &d_qkv, &ck, &cv, &enc_m, &d_beam_lens, &d_attn, &S_enc, &cfg.num_heads, &kv_max, &cfg.attn_scale };
                    launch(fn_greedy_cross, (uint32_t)cfg.num_heads, 1, (uint32_t)B, 256, 1, 1, args);
                } else if (use_fa_prefill) {
                    void* args[] = { &d_qkv, &ck, &cv, &enc_m, &d_attn, &kv_max, &ap };
                    launch(fa_cross, rows_grid(S_q), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                } else {
                    void* rb = nullptr;
                    int q_stride = ID, rel_center = 0;
                    void* args[] = { &d_qkv, &ck, &cv, &rb, &enc_m, &no_step, &d_attn, &q_stride, &kv_max, &rel_center, &ap };
                    launch(fn_kv_attn, (uint32_t)S_q, (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                }
            }
            lt.gemm_nt(d_attn, wptr(lo.cross_out_w), d_res, M, D, ID, true, 1.0f, 1.0f);
            {
                const void* ob = wptr(cfg.has_bias ? lo.cross_out_b : 0);
                const void* lw = wptr(cfg.is_pre_ln ? lo.ln3_w : lo.ln2_w);
                const void* lb = wptr(!cfg.is_rms ? (cfg.is_pre_ln ? lo.ln3_b : lo.ln2_b) : 0);
                ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, cfg.is_pre_ln, cfg.ln_eps };
                void* args[] = { &d_res, &ob, &lw, &lb, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }

            // FFN
            if (cfg.act_type == 3 && M <= lt.few_rows &&
                lt.gemv_geglu(d_xnorm, wptr(lo.fc1_w), cfg.has_bias ? wptr(lo.fc1_b) : nullptr, d_mlp_out, M, cfg.mlp_dim, D)) {
                // Fused GeGLU GEMV completed directly into d_mlp_out!
            } else if (M <= lt.few_rows && (cfg.act_type == 0 || cfg.act_type == 1)) {
                int gemv_act = (cfg.act_type == 0) ? 1 : 3;
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp_out, M, cfg.mlp_dim, D, false, 1.0f, 0.0f,
                           cfg.has_bias ? wptr(lo.fc1_b) : nullptr, gemv_act);
            } else if (M > 4 && cfg.act_type == 0 && (!cfg.has_bias || d_dec_fc1_b16[l]) &&
                       supports_epi(M, cfg.mlp_dim, D, cfg.has_bias ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.fc1_w), d_mlp_out, M, cfg.mlp_dim, D,
                               cfg.has_bias ? CUBLASLT_EPILOGUE_RELU_BIAS : CUBLASLT_EPILOGUE_RELU,
                               cfg.has_bias ? d_dec_fc1_b16[l] : nullptr);
            } else if (M > 4 && cfg.act_type == 2 && (!cfg.has_bias || d_dec_fc1_b16[l]) &&
                       supports_epi(M, cfg.mlp_dim, D, cfg.has_bias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU)) {
                lt.gemm_nt_epi(d_xnorm, wptr(lo.fc1_w), d_mlp_out, M, cfg.mlp_dim, D,
                               cfg.has_bias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU,
                               cfg.has_bias ? d_dec_fc1_b16[l] : nullptr);
            } else {
                int fc1_out = (cfg.act_type == 3) ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_out, D, false, 1.0f, 0.0f);
                const void* fb1 = wptr(cfg.has_bias ? lo.fc1_b : 0);
                ActParams acp { M, cfg.mlp_dim, cfg.act_type, cfg.has_bias };
                void* args[] = { &d_mlp_in, &fb1, &d_mlp_out, &acp };
                launch(fn_bias_act, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), clamp_gy((uint32_t)((M + 3) / 4)), 1, 64, 4, 1, args);
            }
            lt.gemm_nt(d_mlp_out, wptr(lo.fc2_w), d_res, M, D, cfg.mlp_dim, true, 1.0f, 1.0f);
            bool has_next = (l + 1 < cfg.dec_layers);
            {
                const void* fb2 = wptr(cfg.has_bias ? lo.fc2_b : 0);
                if (cfg.is_pre_ln && !has_next) {
                    const void* lw = wptr(cfg.has_dec_final_ln ? dec_final_ln_w : 0);
                    const void* lb = wptr((cfg.has_dec_final_ln && !cfg.is_rms) ? dec_final_ln_b : 0);
                    ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, cfg.has_dec_final_ln, 0, cfg.ln_eps };
                    void* args[] = { &d_res, &fb2, &lw, &lb, &d_xnorm, &rnp };
                    launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                } else {
                    const void* lw = wptr(cfg.is_pre_ln ? dec_layers[l + 1].ln1_w : lo.ln3_w);
                    const void* lb = wptr(!cfg.is_rms ? (cfg.is_pre_ln ? dec_layers[l + 1].ln1_b : lo.ln3_b) : 0);
                    ResNormParams rnp { M, D, cfg.is_rms, cfg.has_bias, 1, cfg.is_pre_ln, cfg.ln_eps };
                    void* args[] = { &d_res, &fb2, &lw, &lb, &d_xnorm, &rnp };
                    launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
            }
        }

        // LM Head (supports direct FP16 output path for decode_logits_device to cut DRAM by 3x-4x!)
        // When logits_f16_out && (vocab_size != vocab_size_pad || has_lm_bias), writes FP16 into d_logits_pad
        // and caller slices+biases directly into out_logits_dev (eliminates 206 MB intermediate d_logits copy!).
        if (cfg.has_lm_head) {
            const void* lb = cfg.has_lm_bias ? wptr(lm_head_b) : nullptr;
            const void* head_in = d_xnorm;
            if (cfg.compute_f32 && M > 4) {
                cast_f16(d_xnorm, d_head_in, (size_t)M * D);
                head_in = d_head_in;
            }
            if (logits_f16_out && M > 4) {
                if (cfg.vocab_size == cfg.vocab_size_pad && !cfg.has_lm_bias) {
                    lt.lm_head_nt(head_in, wptr(lm_head_w), d_logits, M, cfg.vocab_size, D, false, cfg.lm_head_scale);
                } else {
                    lt.lm_head_nt(head_in, wptr(lm_head_w), d_logits_pad, M, cfg.vocab_size_pad, D, false, 1.0f);
                }
            } else if (M <= 4 && lt.gemv_lm_head(d_xnorm, wptr(lm_head_w), lb, d_logits, M, cfg.vocab_size, D, cfg.lm_head_scale)) {
                // Fused GEMV wrote scaled + biased logits directly into d_logits!
            } else if (beams) {
                lt.lm_head_nt(head_in, wptr(lm_head_w), d_logits_pad ? d_logits_pad : d_logits, M, cfg.vocab_size_pad, D, true, 1.0f);
            } else if (cfg.vocab_size == cfg.vocab_size_pad && !cfg.has_lm_bias) {
                lt.lm_head_nt(head_in, wptr(lm_head_w), d_logits, M, cfg.vocab_size, D, true, cfg.lm_head_scale);
            } else {
                lt.lm_head_nt(head_in, wptr(lm_head_w), d_logits_pad, M, cfg.vocab_size_pad, D, true, 1.0f);
                int N = cfg.vocab_size, Np = cfg.vocab_size_pad, hb = cfg.has_lm_bias;
                float sc = cfg.lm_head_scale;
                void* args[] = { &d_logits_pad, &lb, &d_logits, &M, &N, &Np, &hb, &sc };
                launch(fn_scale_slice_f32, (uint32_t)((N + 63) / 64), clamp_gy((uint32_t)((M + 3) / 4)), 1, 64, 4, 1, args);
            }
        }
    }

    bool ensure_sync_events(std::string& err) {
        for (cudaEvent_t* ev : { &ev_caller, &ev_done }) {
            if (!*ev) {
                cudaError_t ce = cudaEventCreateWithFlags(ev, cudaEventDisableTiming);
                if (ce != cudaSuccess) {
                    err = std::string("cudaEventCreate failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        return true;
    }

    int generate_greedy_impl(
        bool ids_on_device,
        const void* enc_ids_ptr,
        int enc_ids_bytes,
        const void* enc_mask_ptr,
        int enc_mask_bytes,
        int B, int S_enc,
        int max_new_tokens,
        int start_id, int eos_id, int pad_id,
        int forced_bos_id, int forced_eos_id,
        int min_length, int no_repeat_ngram_size,
        int* out_ids_host, uintptr_t out_ids_dev_i64, int* out_len,
        cudaStream_t caller_stream,
        double* out_ms)
    {
        if (!enc_ids_ptr || (!out_ids_host && !out_ids_dev_i64) || B <= 0 || S_enc <= 0 || max_new_tokens <= 0) {
            g_last_error = "Invalid generate_greedy arguments";
            return -1;
        }
        if (cfg.dec_layers <= 0 || !cfg.has_lm_head) {
            g_last_error = "Model has no decoder / lm_head";
            return -1;
        }
        int total_steps = max_new_tokens + 1;
        if (cfg.has_pos_emb && (S_enc + cfg.pos_offset > cfg.max_pos || total_steps + cfg.pos_offset > cfg.max_pos)) {
            g_last_error = "Sequence length exceeds max_pos";
            return -1;
        }
        auto t0 = std::chrono::steady_clock::now();
        bool has_mask = (enc_mask_ptr != nullptr);
        // Reserve total_steps + 1 for safe pipelined execution
        if (!ensure_buffers(B, S_enc, total_steps, B, g_last_error)) return -1;
        if (!ensure_rel_tables(S_enc, total_steps, g_last_error)) return -1;
        prewarm_epi_queries(B * S_enc, B);

        if (ids_on_device) {
            if (!ensure_sync_events(g_last_error)) return -1;
            if (cudaEventRecord(ev_caller, caller_stream) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                g_last_error = "Failed to order caller stream";
                return -1;
            }
            if (!copy_dev_ints(d_enc_ids, reinterpret_cast<uintptr_t>(enc_ids_ptr), enc_ids_bytes, B * S_enc, g_last_error, "enc_ids"))
                return -1;
            if (has_mask && !copy_dev_ints(d_enc_mask, reinterpret_cast<uintptr_t>(enc_mask_ptr), enc_mask_bytes, B * S_enc, g_last_error, "enc_mask"))
                return -1;
        } else {
            if (cudaMemcpyAsync(d_enc_ids, enc_ids_ptr, (size_t)B * S_enc * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "cudaMemcpyAsync(d_enc_ids) failed";
                return -1;
            }
            if (has_mask && cudaMemcpyAsync(d_enc_mask, enc_mask_ptr, (size_t)B * S_enc * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "cudaMemcpyAsync(d_enc_mask) failed";
                return -1;
            }
        }

        // 1. Encode + Precompute Cross-KV (CUDA-Graphed!)
        encoder_lens(B, S_enc, has_mask);
        uint64_t enc_gkey = hash_key(2ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_mask);
        run_or_graph(enc_gkey, [&]() {
            run_encoder_gpu(B, S_enc, has_mask);
            precompute_cross_kv(B, S_enc);
        });
        if (lt.failed) { lt.failed = false; g_last_error = ctx.last_error; return -1; }

        // 2. Init GPU decode state (zero H2D copies!)
        {
            void* args[] = { &d_dec_ids, &d_out_ids, &d_finished, &d_step, &d_all_done, &d_done_len,
                             &B, &total_steps, &start_id };
            launch(fn_greedy_init, (uint32_t)((B + 63) / 64), 1, 1, 64, 1, 1, args);
        }

        // 3. CUDA-Graphed single-step autoregressive decode loop!
        // Key includes all greedy parameters captured by value inside GreedyStepParams.
        uint64_t opt_pack = hash_key(
            (uint64_t)(uint32_t)max_new_tokens,
            ((uint64_t)(uint32_t)eos_id << 32) | (uint64_t)(uint32_t)pad_id,
            ((uint64_t)(uint32_t)forced_bos_id << 32) | (uint64_t)(uint32_t)forced_eos_id,
            ((uint64_t)(uint32_t)min_length << 32) | (uint64_t)(uint32_t)no_repeat_ngram_size);
        uint64_t step_gkey = hash_key(3ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_mask, opt_pack);

        const int* d_step_const = static_cast<const int*>(d_step);
        GreedyStepParams gsp {
            B, cfg.vocab_size, total_steps, max_new_tokens,
            pad_id, eos_id, forced_bos_id, forced_eos_id,
            min_length, no_repeat_ngram_size
        };
        auto launch_one_step = [&]() {
            run_decoder_steps_gpu(B, S_enc, 1, 0, has_mask, false, d_step_const);
            void* sargs[] = { &d_logits, &d_dec_ids, &d_out_ids, &d_finished, &d_step, &d_done_len, &gsp };
            launch(fn_greedy_select, (uint32_t)B, 1, 1, 256, 1, 1, sargs);
            void* aargs[] = { &d_finished, &d_step, &d_all_done, &d_done_len, &B, &max_new_tokens };
            launch(fn_greedy_advance, 1, 1, 1, 1, 1, 1, aargs);
        };

        // The host looks whether all texts have ended after each of the first four steps, then after every fourth: an answer
        // of two or three tokens (mt5) would otherwise pay for steps that nobody needs. Up to eight tokens run without a look.
        const int poll_stride = (max_new_tokens <= 8) ? max_new_tokens : 4;
        h_poll_done[0] = 0;
        h_poll_done[1] = 0;
        int launched = 0;
        if (fn_steps[0] && B >= step_min_rows && B <= kStepRows) {
            if (!run_steps(B, S_enc, has_mask, total_steps, gsp, g_last_error)) return -1;
            if (fn_steps[0]) launched = max_new_tokens;
        }
        while (launched < max_new_tokens) {
            int chunk = std::min(launched < 4 && max_new_tokens > 8 ? 1 : poll_stride, max_new_tokens - launched);
            for (int k = 0; k < chunk; ++k) {
                run_or_graph(step_gkey, launch_one_step);
                if (lt.failed) { lt.failed = false; g_last_error = ctx.last_error; return -1; }
            }
            launched += chunk;
            if (launched < max_new_tokens) {
                if (cudaMemcpyAsync(&h_poll_done[0], d_all_done, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
                    g_last_error = "cudaMemcpyAsync(d_all_done) failed";
                    return -1;
                }
                if (tfcuda::synchronize(ctx) != cudaSuccess) {
                    g_last_error = "decode step sync failed";
                    return -1;
                }
                if (h_poll_done[0] != 0) break;
            }
        }

        if (cudaMemcpyAsync(&h_poll_done[1], d_done_len, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(d_done_len) failed";
            return -1;
        }
        if (out_ids_host &&
            cudaMemcpyAsync(out_ids_host, d_out_ids, (size_t)B * total_steps * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(out_ids) failed";
            return -1;
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt.failed) {
            lt.failed = false;
            g_last_error = "decode final sync failed";
            return -1;
        }
        int generated = (h_poll_done[1] > 0 && h_poll_done[1] <= total_steps) ? h_poll_done[1] : total_steps;
        if (out_ids_dev_i64 != 0) {
            void* dst_i64 = reinterpret_cast<void*>(out_ids_dev_i64);
            int total_copy = B * generated;
            uint32_t gx = (uint32_t)std::min((total_copy + 255) / 256, 65535);
            void* cargs[] = { &d_out_ids, &dst_i64, &B, &total_steps, &generated };
            launch(fn_copy_i32_i64, gx, 1, 1, 256, 1, 1, cargs);
            if (lt.failed || ctx.call_error != cudaSuccess) {
                lt.failed = false;
                g_last_error = "t5b_copy_i32_to_i64 failed";
                return -1;
            }
            if (cudaEventRecord(ev_done, ctx.stream) != cudaSuccess ||
                cudaStreamWaitEvent(caller_stream, ev_done, 0) != cudaSuccess) {
                g_last_error = "Failed to signal caller stream";
                return -1;
            }
        }
        if (out_len) *out_len = generated;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // d_beam_lens: the keys of each text up to its last attended one
    void encoder_lens(int B, int S_enc, bool has_mask) {
        const void* mask = has_mask ? d_enc_mask : nullptr;
        void* args[] = { &mask, &d_beam_lens, &S_enc };
        launch(fn_beam_lens, (uint32_t)B, 1, 1, 256, 1, 1, args);
    }

    // The best 2 * beams candidates of every row, from the logits of run_decoder_steps_gpu
    void beam_candidates(int rows, int beams) {
        const bool done = rows <= 4 && lt.fn_gemv_lm;  // that kernel has scaled and biased them
        const void* logits = done || !d_logits_pad ? d_logits : d_logits_pad;
        const void* bias = !done && cfg.has_lm_bias ? wptr(lm_head_b) : nullptr;
        const int* bans = static_cast<const int*>(d_beam_head) + 2 + rows;
        int V = cfg.vocab_size, stride = done ? cfg.vocab_size : cfg.vocab_size_pad, keep = 2 * beams;
        int parts = (V + kBeamChunk - 1) / kBeamChunk;
        float scale = done ? 1.0f : cfg.lm_head_scale;
        void* sargs[] = { &logits, &bias, &bans, &d_beam_parts, &rows, &V, &stride, &parts, &keep, &scale };
        launch(fn_beam_score, (uint32_t)parts, (uint32_t)rows, 1, 256, 1, 1, sargs);
        void* margs[] = { &d_beam_parts, &d_beam_best, &rows, &V, &parts, &keep };
        launch(fn_beam_merge, (uint32_t)rows, 1, 1, 256, 1, 1, margs);
    }

    // Beam search as Transformers' vectorised _beam_search. The card gives each row's best candidates after log_softmax,
    // without the tokens that the processors ban; tfbeam::Search chooses the beams, stops, and keeps the hypotheses.
    // out_ids: B rows of total_steps tokens, the start token first and `fill` behind the end.
    int generate_beam_impl(
        const void* enc_ids_ptr, int enc_ids_bytes, const void* enc_mask_ptr, int enc_mask_bytes, int B, int S_enc,
        int beams, int max_new_tokens, int start_id, int eos_id, int fill_id, int forced_bos_id, bool forced_eos,
        int min_length, int ngram, double length_penalty, int early, int* out_ids, int* out_len,
        cudaStream_t caller_stream, double* out_ms)
    {
        const int total_steps = max_new_tokens + 1;
        if (!enc_ids_ptr || !out_ids || !out_len || B <= 0 || S_enc <= 0 || max_new_tokens <= 0 || beams < 2 || beams > kMaxBeams ||
            (size_t)B * beams > (size_t)kMaxBeamRows || early < 0 || early > 2 || eos_id < 0 || eos_id >= cfg.vocab_size ||
            start_id < 0 || start_id >= cfg.vocab_size || forced_bos_id >= cfg.vocab_size) {
            g_last_error = "Invalid generate_beam arguments";
            return -1;
        }
        if (cfg.dec_layers <= 0 || !cfg.has_lm_head || cfg.head_dim != 64 || cfg.vocab_size < 2 * beams + 1) {
            g_last_error = "Beam search needs a decoder with heads of 64 channels";
            return -1;
        }
        if (cfg.has_pos_emb && (S_enc + cfg.pos_offset > cfg.max_pos || total_steps + cfg.pos_offset > cfg.max_pos)) {
            g_last_error = "Sequence length exceeds max_pos";
            return -1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int rows = B * beams, keep = 2 * beams;
        const bool has_mask = enc_mask_ptr != nullptr;
        if (!ensure_buffers(B, S_enc, total_steps, rows, g_last_error, rows)) return -1;
        if (!ensure_beam_buffers(rows, total_steps, g_last_error)) return -1;
        if (!ensure_rel_tables(S_enc, total_steps, g_last_error)) return -1;
        prewarm_epi_queries(B * S_enc, rows);
        if (!ensure_sync_events(g_last_error)) return -1;
        if (cudaEventRecord(ev_caller, caller_stream) != cudaSuccess || cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
            g_last_error = "Failed to order caller stream";
            return -1;
        }
        if (!copy_dev_ints(d_enc_ids, reinterpret_cast<uintptr_t>(enc_ids_ptr), enc_ids_bytes, B * S_enc, g_last_error, "enc_ids")) return -1;
        if (has_mask && !copy_dev_ints(d_enc_mask, reinterpret_cast<uintptr_t>(enc_mask_ptr), enc_mask_bytes, B * S_enc, g_last_error, "enc_mask")) return -1;
        encoder_lens(B, S_enc, has_mask);
        run_or_graph(hash_key(2ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_mask), [&]() {
            run_encoder_gpu(B, S_enc, has_mask);
            precompute_cross_kv(B, S_enc);
        });
        if (lt.failed) { lt.failed = false; g_last_error = ctx.last_error; return -1; }

        tfbeam::Config config;
        config.batch = B;
        config.beams = beams;
        config.eos = eos_id;
        config.prompt_len = 1;
        config.max_length = total_steps;
        config.length_penalty = length_penalty;
        config.early = tfbeam::EarlyStop(early);
        config.forced_eos = forced_eos;
        tfbeam::Search search(config);
        const size_t R = (size_t)rows, width = (size_t)total_steps;
        std::vector<int> tokens(R, start_id), history(R * width), old(R * width);
        std::vector<uint16_t> moved(R);
        for (size_t r = 0; r < R; ++r) history[r * width] = start_id;
        const int* step_ptr = static_cast<const int*>(d_beam_head);
        // The kernels read the encoder length from the head, so one graph serves every length.
        const uint64_t gkey = hash_key(6ULL, (uint64_t)B, (uint64_t)beams, (uint64_t)has_mask);
        const size_t best_bytes = R * keep * 2 * sizeof(float);
        for (bool more = true; more;) {
            const int pos = search.generated(), length = pos + 1;  // tokens in every row
            if (!search.forcing_eos()) {  // otherwise the logits decide nothing
                int* head = h_beam_head;
                head[0] = pos;
                head[1] = S_enc;
                std::copy(tokens.begin(), tokens.end(), head + 2);
                int *offsets = head + 2 + rows, *bans = offsets + rows + 1, count = 0;
                for (int r = 0; r < rows; ++r) {
                    offsets[r] = count;
                    const int* row = history.data() + (size_t)r * width;
                    if (ngram > 0)
                        for (int i = 0; i + ngram <= length; ++i)
                            if (std::equal(row + i, row + i + ngram - 1, row + length - ngram + 1)) bans[count++] = row[i + ngram - 1];
                    if (length < min_length) bans[count++] = eos_id;
                }
                offsets[rows] = count;
                if (cudaMemcpyAsync(d_beam_head, head, (size_t)(3 + 2 * rows + count) * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
                    (pos > 0 && cudaMemcpyAsync(d_beam_slots, h_beam_slots, R * pos * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess)) {
                    g_last_error = "Upload of the beam state failed";
                    return -1;
                }
                run_or_graph(gkey, [&]() {
                    run_decoder_steps_gpu(rows, S_enc, 1, 0, has_mask, false, step_ptr, false, beams);
                    beam_candidates(rows, beams);
                });
                if (lt.failed) { lt.failed = false; g_last_error = ctx.last_error; return -1; }
                if (cudaMemcpyAsync(h_beam_best, d_beam_best, best_bytes, cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess ||
                    tfcuda::synchronize(ctx) != cudaSuccess) {
                    g_last_error = "Beam search step failed";
                    return -1;
                }
                if (length == 1 && forced_bos_id >= 0)
                    for (size_t r = 0; r < R; ++r)
                        for (int k = 0; k < keep; ++k) {
                            h_beam_best[r * keep + k] = k ? -INFINITY : 0.0f;
                            reinterpret_cast<int*>(h_beam_best)[(R + r) * keep + k] = k ? -1 : forced_bos_id;
                        }
            }
            more = search.step(h_beam_best, reinterpret_cast<const int*>(h_beam_best) + R * keep);
            if (!more) break;
            tokens = search.tokens();
            const std::vector<int>& parents = search.parents();
            bool same = true;
            for (int r = 0; r < rows; ++r) same = same && parents[r] == r;
            if (!same) {
                for (int t = 0; t < pos; ++t) {
                    uint16_t* at = h_beam_slots + (size_t)t * R;
                    std::copy(at, at + R, moved.begin());
                    for (size_t r = 0; r < R; ++r) at[r] = moved[parents[r]];
                }
                old.swap(history);
                for (size_t r = 0; r < R; ++r) std::copy_n(old.begin() + parents[r] * width, length, history.begin() + r * width);
            }
            for (size_t r = 0; r < R; ++r) {
                h_beam_slots[(size_t)pos * R + r] = (uint16_t)parents[r];
                history[r * width + length] = tokens[r];
            }
        }
        int longest = 0;
        for (int b = 0; b < B; ++b) {
            const std::vector<int> best = search.best(b);
            int* row = out_ids + (size_t)b * width;
            std::fill(row, row + width, fill_id);
            row[0] = start_id;
            std::copy(best.begin(), best.end(), row + 1);
            longest = std::max(longest, (int)best.size());
        }
        *out_len = longest + 1;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~T5BartCudaEngine() {
        for (void*& p : d_enc_rel_1d) free_dev(p);
        for (void*& p : d_dec_rel_1d) free_dev(p);
        for (void*& p : d_enc_qkv_b16) free_dev(p);
        for (void*& p : d_enc_fc1_b16) free_dev(p);
        for (void*& p : d_dec_qkv_b16) free_dev(p);
        for (void*& p : d_dec_cq_b16) free_dev(p);
        for (void*& p : d_dec_ckv_b16) free_dev(p);
        for (void*& p : d_dec_fc1_b16) free_dev(p);
        free_workspace();
        free_beam_buffers();
        free_steps();
        lt.lean.release();
        if (h_poll_done) { cudaFreeHost(h_poll_done); h_poll_done = nullptr; }
        if (ev_caller) { cudaEventDestroy(ev_caller); ev_caller = nullptr; }
        if (ev_done) { cudaEventDestroy(ev_done); ev_done = nullptr; }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

const char* tf_t5bart_last_error() { return g_last_error.c_str(); }
void tf_t5bart_destroy(void* handle) { if (handle) delete static_cast<T5BartCudaEngine*>(handle); }

void* tf_t5bart_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0])
        ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_t5bart_cuda.cuh", "t5bart");
    if (resolved.empty()) { g_last_error = "Failed to locate tf_t5bart_cuda.cuh"; return nullptr; }

    auto* eng = new T5BartCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    eng->lt.ctx = &eng->ctx;

    std::string tfw_s(tfw_path);
    if (!parse_t5b_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }

    std::string src = tfcuda::read_text_file_str(resolved);
    if (src.empty()) { g_last_error = "Failed to read " + resolved; delete eng; return nullptr; }
    const int dh = eng->cfg.head_dim;
    const bool f32 = eng->cfg.compute_f32 != 0;
    const bool mma = !f32 && eng->ctx.sm_arch >= 75 && dh >= 8 && dh <= 128 && dh % 8 == 0;
    std::vector<std::string> opts;
    // The strict switch takes tanh and exp from the library: their fast forms are good for FP16 results only.
    if (f32) opts = { "-DT5B_FP32=1", "-DTF_CUDA_STRICT_IEEE=1" };
    if (mma) opts.push_back("-DT5B_HEAD_DIM=" + std::to_string(dh));
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_t5bart_cuda_v3", src, opts, false, nullptr, tfcuda::kProgramParts);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_embed        = gf("t5b_embed_f32");
    eng->fn_norm         = gf("t5b_norm_f32_to_f16");
    eng->fn_rel_bias     = gf("t5b_rel_bias_1d");
    if (mma) {
        eng->fn_fa_enc          = gf("t5b_flash_attn_enc");
        eng->fn_fa_enc_rel      = gf("t5b_flash_attn_enc_rel");
        eng->fn_fa_enc_mask     = gf("t5b_flash_attn_enc_mask");
        eng->fn_fa_enc_rel_mask = gf("t5b_flash_attn_enc_rel_mask");
        eng->fn_fa_cross        = gf("t5b_flash_attn_cross");
        eng->fn_fa_cross_mask   = gf("t5b_flash_attn_cross_mask");
    }
    if (f32) {  // one kernel each: a missing mask or bias table is a null argument
        eng->fn_fa_enc = eng->fn_fa_enc_rel = eng->fn_fa_enc_mask = eng->fn_fa_enc_rel_mask = gf("t5b_attn_self_rows");
        eng->fn_fa_cross = eng->fn_fa_cross_mask = gf("t5b_attn_cross_rows");
    }
    eng->lt.f32 = f32;
    if (f32) eng->lt.few_rows = 8;  // at eight rows 17% less time per step than cuBLASLt, at 32 rows twice as much
    eng->fn_kv_scatter       = gf("t5b_kv_scatter");
    eng->fn_kv_attn          = gf("t5b_kv_attn_f16");
    eng->lt.fn_gemv_f16      = gf(f32 ? "t5b_gemv" : "t5b_gemv_f16_f16");
    eng->lt.fn_gemv_f32      = gf(f32 ? "t5b_gemv" : "t5b_gemv_f16_f32");
    eng->lt.fn_gemv_geglu    = gf(f32 ? "t5b_gemv_geglu" : "t5b_gemv_geglu_f16");
    eng->lt.fn_gemv_lm       = gf(f32 ? "t5b_gemv_lm_head" : "t5b_gemv_lm_head_f32");
    eng->fn_res_norm         = gf("t5b_res_norm");
    eng->fn_bias_act         = gf("t5b_bias_act_f16");
    eng->fn_add_bias_f16     = gf("t5b_add_bias_f16");
    eng->fn_scale_slice_f32  = gf("t5b_scale_bias_slice_f32");
    eng->fn_scale_slice_f16  = gf("t5b_scale_bias_slice_f16");
    eng->fn_scale_slice_f16_f16 = gf("t5b_scale_bias_slice_f16_from_f16");
    eng->fn_cast_f16         = gf("t5b_cast_f32_to_f16");
    eng->fn_greedy_init      = gf("t5b_greedy_init");
    eng->fn_greedy_select    = gf("t5b_greedy_step_select");
    eng->fn_greedy_advance   = gf("t5b_greedy_step_advance");
    eng->fn_copy_i64_i32     = gf("t5b_copy_i64_to_i32");
    eng->fn_copy_u8_i32      = gf("t5b_copy_u8_to_i32");
    eng->fn_copy_i32_i64     = gf("t5b_copy_i32_to_i64");
    eng->fn_beam_self        = gf("t5b_beam_self");
    eng->fn_beam_cross       = gf("t5b_beam_cross");
    eng->fn_beam_lens        = gf("t5b_beam_lens");
    eng->fn_greedy_cross     = gf("t5b_greedy_cross");
    eng->fn_beam_score       = gf("t5b_beam_score");
    eng->fn_beam_merge       = gf("t5b_beam_merge");

    if (!eng->fn_embed || !eng->fn_norm || !eng->fn_rel_bias || !eng->fn_kv_scatter ||
        !eng->fn_kv_attn || !eng->fn_res_norm || !eng->fn_bias_act || !eng->fn_add_bias_f16 ||
        !eng->fn_scale_slice_f32 || !eng->fn_scale_slice_f16 || !eng->fn_scale_slice_f16_f16 ||
        !eng->fn_cast_f16 || !eng->fn_greedy_init || !eng->fn_greedy_select || !eng->fn_greedy_advance ||
        !eng->fn_copy_i64_i32 || !eng->fn_copy_u8_i32 || !eng->fn_copy_i32_i64 ||
        !eng->fn_beam_self || !eng->fn_beam_cross || !eng->fn_beam_lens || !eng->fn_greedy_cross || !eng->fn_beam_score || !eng->fn_beam_merge) {
        g_last_error = "Missing required CUDA kernel in tf_t5bart_cuda.cuh";
        tf_t5bart_destroy(eng);
        return nullptr;
    }

    const TFT5BartConfig& c = eng->cfg;
    auto off_if = [eng](int on, const std::string& k) { return on ? eng->off(k) : eng->off_opt(k); };
    eng->enc_tok_emb    = eng->off("enc.tok_emb");
    eng->enc_pos_emb    = off_if(c.has_pos_emb, "enc.pos_emb");
    eng->enc_emb_ln_w   = off_if(c.has_emb_ln, "enc.emb_ln.w");
    eng->enc_emb_ln_b   = off_if(c.has_emb_ln && !c.is_rms, "enc.emb_ln.b");
    eng->enc_final_ln_w = off_if(c.has_enc_final_ln, "enc.final_ln.w");
    eng->enc_final_ln_b = off_if(c.has_enc_final_ln && !c.is_rms, "enc.final_ln.b");

    eng->enc_layers.resize((size_t)c.enc_layers);
    for (int i = 0; i < c.enc_layers; ++i) {
        std::string p = "enc.L" + std::to_string(i) + ".";
        auto& lo = eng->enc_layers[i];
        lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = off_if(!c.is_rms, p + "ln1.b");
        lo.qkv_w = eng->off(p + "qkv.w"); lo.qkv_b = off_if(c.has_bias, p + "qkv.b");
        lo.out_w = eng->off(p + "out.w"); lo.out_b = off_if(c.has_bias, p + "out.b");
        lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = off_if(!c.is_rms, p + "ln2.b");
        lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = off_if(c.has_bias, p + "fc1.b");
        lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = off_if(c.has_bias, p + "fc2.b");
        if (c.has_rel_pos && (i == 0 || c.per_layer_rel_bias))
            lo.rel_bias = eng->off(p + "rel_bias");
    }

    if (c.dec_layers > 0) {
        eng->dec_tok_emb    = eng->off("dec.tok_emb");
        eng->dec_pos_emb    = off_if(c.has_pos_emb, "dec.pos_emb");
        eng->dec_emb_ln_w   = off_if(c.has_emb_ln, "dec.emb_ln.w");
        eng->dec_emb_ln_b   = off_if(c.has_emb_ln && !c.is_rms, "dec.emb_ln.b");
        eng->dec_final_ln_w = off_if(c.has_dec_final_ln, "dec.final_ln.w");
        eng->dec_final_ln_b = off_if(c.has_dec_final_ln && !c.is_rms, "dec.final_ln.b");
        eng->dec_layers.resize((size_t)c.dec_layers);
        for (int i = 0; i < c.dec_layers; ++i) {
            std::string p = "dec.L" + std::to_string(i) + ".";
            auto& lo = eng->dec_layers[i];
            lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = off_if(!c.is_rms, p + "ln1.b");
            lo.self_qkv_w = eng->off(p + "self_qkv.w"); lo.self_qkv_b = off_if(c.has_bias, p + "self_qkv.b");
            lo.self_out_w = eng->off(p + "self_out.w"); lo.self_out_b = off_if(c.has_bias, p + "self_out.b");
            lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = off_if(!c.is_rms, p + "ln2.b");
            lo.cross_q_w  = eng->off(p + "cross_q.w");  lo.cross_q_b  = off_if(c.has_bias, p + "cross_q.b");
            lo.cross_kv_w = eng->off(p + "cross_kv.w"); lo.cross_kv_b = off_if(c.has_bias, p + "cross_kv.b");
            lo.cross_out_w = eng->off(p + "cross_out.w"); lo.cross_out_b = off_if(c.has_bias, p + "cross_out.b");
            lo.ln3_w = eng->off(p + "ln3.w"); lo.ln3_b = off_if(!c.is_rms, p + "ln3.b");
            lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = off_if(c.has_bias, p + "fc1.b");
            lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = off_if(c.has_bias, p + "fc2.b");
            if (c.has_rel_pos && (i == 0 || c.per_layer_rel_bias))
                lo.rel_bias = eng->off(p + "rel_bias");
        }
    }
    if (c.has_lm_head) {
        eng->lm_head_w = eng->off("lm_head.w");
        eng->lm_head_b = off_if(c.has_lm_bias, "lm_head.b");
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor: " + eng->missing_key;
        tf_t5bart_destroy(eng);
        return nullptr;
    }
    eng->prepare_lean();
    eng->prepare_steps();
    return (void*)eng;
}

int tf_t5bart_encode_masked(
    void* handle, const int* enc_ids, const int* enc_mask,
    int B, int S_enc, float* out_hidden, double* out_ms)
{
    if (!handle || !enc_ids || !out_hidden || B <= 0 || S_enc <= 0) {
        g_last_error = "Invalid encode arguments";
        return -1;
    }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    if (eng->cfg.has_pos_emb && S_enc + eng->cfg.pos_offset > eng->cfg.max_pos) {
        g_last_error = "Encoder sequence length exceeds max_pos";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool has_mask = (enc_mask != nullptr);
    if (!eng->ensure_buffers(B, S_enc, 1, 1, g_last_error)) return -1;
    if (!eng->ensure_rel_tables(S_enc, 0, g_last_error)) return -1;
    eng->prewarm_epi_queries(B * S_enc, 0);
    if (cudaMemcpyAsync(eng->d_enc_ids, enc_ids, (size_t)B * S_enc * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(d_enc_ids) failed";
        return -1;
    }
    if (has_mask && cudaMemcpyAsync(eng->d_enc_mask, enc_mask, (size_t)B * S_enc * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(d_enc_mask) failed";
        return -1;
    }
    uint64_t gkey = hash_key(1ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_mask);
    eng->run_or_graph(gkey, [&]() { eng->run_encoder_gpu(B, S_enc, has_mask); });
    if (eng->lt.failed) { eng->lt.failed = false; g_last_error = eng->ctx.last_error; return -1; }
    if (cudaMemcpyAsync(out_hidden, eng->d_res, (size_t)B * S_enc * eng->cfg.d_model * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(out_hidden) failed";
        return -1;
    }
    if (tfcuda::synchronize(eng->ctx) != cudaSuccess) { g_last_error = "sync failed"; return -1; }
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int tf_t5bart_encode(void* handle, const int* enc_ids, int B, int S_enc, float* out_hidden, double* out_ms) {
    return tf_t5bart_encode_masked(handle, enc_ids, nullptr, B, S_enc, out_hidden, out_ms);
}

int tf_t5bart_encode_device_typed(
    void* handle,
    uintptr_t enc_ids_dev, int enc_ids_bytes,
    uintptr_t enc_mask_dev, int enc_mask_bytes,
    int B, int S_enc, uintptr_t out_hidden_dev, int out_is_f16,
    uintptr_t stream, double* out_ms)
{
    if (!handle || !enc_ids_dev || !out_hidden_dev || B <= 0 || S_enc <= 0) {
        g_last_error = "Invalid encode_device arguments";
        return -1;
    }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t cs = cudaStreamIsCapturing(caller, &capture);
    if (cs != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = "t5bart encode_device cannot run during external CUDA graph capture";
        return -1;
    }
    if (eng->cfg.has_pos_emb && S_enc + eng->cfg.pos_offset > eng->cfg.max_pos) {
        g_last_error = "Encoder sequence length exceeds max_pos";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool has_mask = (enc_mask_dev != 0);
    if (!eng->ensure_buffers(B, S_enc, 1, 1, g_last_error)) return -1;
    if (!eng->ensure_rel_tables(S_enc, 0, g_last_error)) return -1;
    eng->prewarm_epi_queries(B * S_enc, 0);
    if (!eng->ensure_sync_events(g_last_error)) return -1;

    if (cudaEventRecord(eng->ev_caller, caller) != cudaSuccess ||
        cudaStreamWaitEvent(eng->ctx.stream, eng->ev_caller, 0) != cudaSuccess) {
        g_last_error = "Failed to wait on caller stream";
        return -1;
    }
    if (!eng->copy_dev_ints(eng->d_enc_ids, enc_ids_dev, enc_ids_bytes, B * S_enc, g_last_error, "enc_ids"))
        return -1;
    if (has_mask && !eng->copy_dev_ints(eng->d_enc_mask, enc_mask_dev, enc_mask_bytes, B * S_enc, g_last_error, "enc_mask"))
        return -1;
    uint64_t gkey = hash_key(1ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_mask);
    eng->run_or_graph(gkey, [&]() { eng->run_encoder_gpu(B, S_enc, has_mask); });
    if (eng->lt.failed) { eng->lt.failed = false; g_last_error = eng->ctx.last_error; return -1; }

    size_t elems = (size_t)B * S_enc * eng->cfg.d_model;
    if (!eng->copy_encoder_out(out_hidden_dev, out_is_f16 != 0, elems)) {
        eng->lt.failed = false;
        g_last_error = "D2D copy out_hidden failed";
        return -1;
    }
    if (eng->ctx.call_error != cudaSuccess) {
        g_last_error = std::string("CUDA stream error: ") + cudaGetErrorString(eng->ctx.call_error);
        return -1;
    }
    if (cudaEventRecord(eng->ev_done, eng->ctx.stream) != cudaSuccess ||
        cudaStreamWaitEvent(caller, eng->ev_done, 0) != cudaSuccess) {
        g_last_error = "Failed to signal caller stream";
        return -1;
    }
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int tf_t5bart_encode_device(
    void* handle, uintptr_t enc_ids_dev, uintptr_t enc_mask_dev,
    int B, int S_enc, uintptr_t out_hidden_dev, int out_is_f16,
    uintptr_t stream, double* out_ms)
{
    return tf_t5bart_encode_device_typed(
        handle, enc_ids_dev, 4, enc_mask_dev, 4, B, S_enc, out_hidden_dev, out_is_f16, stream, out_ms);
}

int tf_t5bart_decode_logits_masked(
    void* handle, const int* enc_ids, const int* enc_mask, int B, int S_enc,
    const int* dec_ids, const int* dec_mask, int S_dec,
    float* out_logits, float* out_enc_hidden, double* out_ms)
{
    if (!handle || !enc_ids || !dec_ids || !out_logits || B <= 0 || S_enc <= 0 || S_dec <= 0) {
        g_last_error = "Invalid decode_logits arguments";
        return -1;
    }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    if (eng->cfg.dec_layers <= 0 || !eng->cfg.has_lm_head) {
        g_last_error = "Model has no decoder / lm_head";
        return -1;
    }
    if (eng->cfg.has_pos_emb &&
        (S_enc + eng->cfg.pos_offset > eng->cfg.max_pos || S_dec + eng->cfg.pos_offset > eng->cfg.max_pos)) {
        g_last_error = "Sequence length exceeds max_pos";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool has_em = (enc_mask != nullptr);
    bool has_dm = (dec_mask != nullptr);
    if (!eng->ensure_buffers(B, S_enc, S_dec, B * S_dec, g_last_error)) return -1;
    if (!eng->ensure_rel_tables(S_enc, S_dec, g_last_error)) return -1;
    eng->prewarm_epi_queries(B * S_enc, B * S_dec);
    if (cudaMemcpyAsync(eng->d_enc_ids, enc_ids, (size_t)B * S_enc * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_dec_ids, dec_ids, (size_t)B * S_dec * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(ids) failed";
        return -1;
    }
    if (has_em && cudaMemcpyAsync(eng->d_enc_mask, enc_mask, (size_t)B * S_enc * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(d_enc_mask) failed";
        return -1;
    }
    if (has_dm && cudaMemcpyAsync(eng->d_dec_mask, dec_mask, (size_t)B * S_dec * sizeof(int), cudaMemcpyHostToDevice, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(d_dec_mask) failed";
        return -1;
    }

    if (out_enc_hidden) {
        uint64_t egkey = hash_key(1ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_em);
        eng->run_or_graph(egkey, [&]() { eng->run_encoder_gpu(B, S_enc, has_em); });
        if (eng->lt.failed) { eng->lt.failed = false; g_last_error = eng->ctx.last_error; return -1; }
        if (cudaMemcpyAsync(out_enc_hidden, eng->d_res, (size_t)B * S_enc * eng->cfg.d_model * sizeof(float),
                            cudaMemcpyDeviceToHost, eng->ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(out_enc_hidden) failed";
            return -1;
        }
        uint64_t dgkey = hash_key(4ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)S_dec, ((uint64_t)has_em << 1) | (uint64_t)has_dm);
        eng->run_or_graph(dgkey, [&]() {
            eng->precompute_cross_kv(B, S_enc);
            eng->run_decoder_steps_gpu(B, S_enc, S_dec, 0, has_em, has_dm, nullptr);
        });
    } else {
        uint64_t gkey = hash_key(5ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)S_dec, ((uint64_t)has_em << 1) | (uint64_t)has_dm);
        eng->run_or_graph(gkey, [&]() {
            eng->run_encoder_gpu(B, S_enc, has_em);
            eng->precompute_cross_kv(B, S_enc);
            eng->run_decoder_steps_gpu(B, S_enc, S_dec, 0, has_em, has_dm, nullptr);
        });
    }
    if (eng->lt.failed) { eng->lt.failed = false; g_last_error = eng->ctx.last_error; return -1; }
    if (cudaMemcpyAsync(out_logits, eng->d_logits, (size_t)B * S_dec * eng->cfg.vocab_size * sizeof(float),
                        cudaMemcpyDeviceToHost, eng->ctx.stream) != cudaSuccess) {
        g_last_error = "cudaMemcpyAsync(out_logits) failed";
        return -1;
    }
    if (tfcuda::synchronize(eng->ctx) != cudaSuccess) { g_last_error = "sync failed"; return -1; }
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int tf_t5bart_decode_logits(
    void* handle, const int* enc_ids, int B, int S_enc,
    const int* dec_ids, int S_dec, float* out_logits, double* out_ms)
{
    return tf_t5bart_decode_logits_masked(handle, enc_ids, nullptr, B, S_enc, dec_ids, nullptr, S_dec, out_logits, nullptr, out_ms);
}

int tf_t5bart_decode_logits_device_typed(
    void* handle,
    uintptr_t enc_ids_dev, int enc_ids_bytes,
    uintptr_t enc_mask_dev, int enc_mask_bytes, int B, int S_enc,
    uintptr_t dec_ids_dev, int dec_ids_bytes,
    uintptr_t dec_mask_dev, int dec_mask_bytes, int S_dec,
    uintptr_t out_logits_dev, uintptr_t out_enc_hidden_dev,
    int out_is_f16, uintptr_t stream, double* out_ms)
{
    if (!handle || !enc_ids_dev || !dec_ids_dev || !out_logits_dev || B <= 0 || S_enc <= 0 || S_dec <= 0) {
        g_last_error = "Invalid decode_logits_device arguments";
        return -1;
    }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t cs = cudaStreamIsCapturing(caller, &capture);
    if (cs != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = "t5bart decode_logits_device cannot run during external CUDA graph capture";
        return -1;
    }
    if (eng->cfg.dec_layers <= 0 || !eng->cfg.has_lm_head) {
        g_last_error = "Model has no decoder / lm_head";
        return -1;
    }
    if (eng->cfg.has_pos_emb &&
        (S_enc + eng->cfg.pos_offset > eng->cfg.max_pos || S_dec + eng->cfg.pos_offset > eng->cfg.max_pos)) {
        g_last_error = "Sequence length exceeds max_pos";
        return -1;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool has_em = (enc_mask_dev != 0);
    bool has_dm = (dec_mask_dev != 0);
    if (!eng->ensure_buffers(B, S_enc, S_dec, B * S_dec, g_last_error)) return -1;
    if (!eng->ensure_rel_tables(S_enc, S_dec, g_last_error)) return -1;
    eng->prewarm_epi_queries(B * S_enc, B * S_dec);
    if (!eng->ensure_sync_events(g_last_error)) return -1;

    if (cudaEventRecord(eng->ev_caller, caller) != cudaSuccess ||
        cudaStreamWaitEvent(eng->ctx.stream, eng->ev_caller, 0) != cudaSuccess) {
        g_last_error = "Failed to wait on caller stream";
        return -1;
    }
    if (!eng->copy_dev_ints(eng->d_enc_ids, enc_ids_dev, enc_ids_bytes, B * S_enc, g_last_error, "enc_ids") ||
        !eng->copy_dev_ints(eng->d_dec_ids, dec_ids_dev, dec_ids_bytes, B * S_dec, g_last_error, "dec_ids"))
        return -1;
    if (has_em && !eng->copy_dev_ints(eng->d_enc_mask, enc_mask_dev, enc_mask_bytes, B * S_enc, g_last_error, "enc_mask"))
        return -1;
    if (has_dm && !eng->copy_dev_ints(eng->d_dec_mask, dec_mask_dev, dec_mask_bytes, B * S_dec, g_last_error, "dec_mask"))
        return -1;

    bool direct_f16_logits = (out_is_f16 != 0 && B * S_dec > 4);
    uint64_t mode_bits = ((uint64_t)has_em << 2) | ((uint64_t)has_dm << 1) | (uint64_t)direct_f16_logits;
    if (out_enc_hidden_dev != 0) {
        uint64_t egkey = hash_key(1ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)has_em);
        eng->run_or_graph(egkey, [&]() { eng->run_encoder_gpu(B, S_enc, has_em); });
        if (eng->lt.failed) { eng->lt.failed = false; g_last_error = eng->ctx.last_error; return -1; }
        size_t enc_elems = (size_t)B * S_enc * eng->cfg.d_model;
        if (!eng->copy_encoder_out(out_enc_hidden_dev, out_is_f16 != 0, enc_elems)) {
            eng->lt.failed = false;
            g_last_error = "D2D copy enc_hidden failed";
            return -1;
        }
        uint64_t dgkey = hash_key(4ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)S_dec, mode_bits);
        eng->run_or_graph(dgkey, [&]() {
            eng->precompute_cross_kv(B, S_enc);
            eng->run_decoder_steps_gpu(B, S_enc, S_dec, 0, has_em, has_dm, nullptr, direct_f16_logits);
        });
    } else {
        uint64_t gkey = hash_key(5ULL, (uint64_t)B, (uint64_t)S_enc, (uint64_t)S_dec, mode_bits);
        eng->run_or_graph(gkey, [&]() {
            eng->run_encoder_gpu(B, S_enc, has_em);
            eng->precompute_cross_kv(B, S_enc);
            eng->run_decoder_steps_gpu(B, S_enc, S_dec, 0, has_em, has_dm, nullptr, direct_f16_logits);
        });
    }
    if (eng->lt.failed) { eng->lt.failed = false; g_last_error = eng->ctx.last_error; return -1; }

    size_t log_elems = (size_t)B * S_dec * eng->cfg.vocab_size;
    if (direct_f16_logits) {
        if (eng->cfg.vocab_size == eng->cfg.vocab_size_pad && !eng->cfg.has_lm_bias) {
            if (cudaMemcpyAsync(reinterpret_cast<void*>(out_logits_dev), eng->d_logits,
                                log_elems * 2, cudaMemcpyDeviceToDevice, eng->ctx.stream) != cudaSuccess) {
                g_last_error = "D2D copy logits_f16 failed";
                return -1;
            }
        } else {
            const void* lb = eng->cfg.has_lm_bias ? eng->wptr(eng->lm_head_b) : nullptr;
            void* dst = reinterpret_cast<void*>(out_logits_dev);
            int M = B * S_dec, N = eng->cfg.vocab_size, Np = eng->cfg.vocab_size_pad, hb = eng->cfg.has_lm_bias;
            float sc = eng->cfg.lm_head_scale;
            void* args[] = { &eng->d_logits_pad, &lb, &dst, &M, &N, &Np, &hb, &sc };
            eng->launch(eng->fn_scale_slice_f16_f16, (uint32_t)((N + 63) / 64), clamp_gy((uint32_t)((M + 3) / 4)), 1, 64, 4, 1, args);
        }
    } else if (out_is_f16) {
        const void* src = eng->d_logits;
        void* dst = reinterpret_cast<void*>(out_logits_dev);
        void* args[] = { &src, &dst, &log_elems };
        size_t n4 = (log_elems >> 2) + 1;
        eng->launch(eng->fn_cast_f16, (uint32_t)((n4 + 255) / 256), 1, 1, 256, 1, 1, args);
    } else {
        if (cudaMemcpyAsync(reinterpret_cast<void*>(out_logits_dev), eng->d_logits,
                            log_elems * 4, cudaMemcpyDeviceToDevice, eng->ctx.stream) != cudaSuccess) {
            g_last_error = "D2D copy logits_f32 failed";
            return -1;
        }
    }
    if (eng->lt.failed || eng->ctx.call_error != cudaSuccess) {
        eng->lt.failed = false;
        g_last_error = !eng->ctx.last_error.empty()
            ? eng->ctx.last_error
            : std::string("CUDA stream error: ") + cudaGetErrorString(eng->ctx.call_error);
        return -1;
    }
    if (cudaEventRecord(eng->ev_done, eng->ctx.stream) != cudaSuccess ||
        cudaStreamWaitEvent(caller, eng->ev_done, 0) != cudaSuccess) {
        g_last_error = "Failed to signal caller stream";
        return -1;
    }
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

int tf_t5bart_decode_logits_device(
    void* handle,
    uintptr_t enc_ids_dev, uintptr_t enc_mask_dev, int B, int S_enc,
    uintptr_t dec_ids_dev, uintptr_t dec_mask_dev, int S_dec,
    uintptr_t out_logits_dev, uintptr_t out_enc_hidden_dev,
    int out_is_f16, uintptr_t stream, double* out_ms)
{
    return tf_t5bart_decode_logits_device_typed(
        handle, enc_ids_dev, 4, enc_mask_dev, 4, B, S_enc,
        dec_ids_dev, 4, dec_mask_dev, 4, S_dec,
        out_logits_dev, out_enc_hidden_dev, out_is_f16, stream, out_ms);
}

int tf_t5bart_generate_greedy_ex(
    void* handle, const int* enc_ids, const int* enc_mask, int B, int S_enc,
    int max_new_tokens, int decoder_start_token_id, int eos_token_id, int pad_token_id,
    int forced_bos_token_id, int forced_eos_token_id,
    int min_length, int no_repeat_ngram_size,
    int* out_ids, int* out_len, double* out_ms)
{
    if (!handle) { g_last_error = "Null handle"; return -1; }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    int start_id = (decoder_start_token_id >= 0) ? decoder_start_token_id : eng->cfg.decoder_start_token_id;
    int eos_id   = (eos_token_id >= 0) ? eos_token_id : eng->cfg.eos_token_id;
    int pad_id   = (pad_token_id >= 0) ? pad_token_id : eng->cfg.pad_token_id;
    return eng->generate_greedy_impl(
        false, enc_ids, 4, enc_mask, 4, B, S_enc, max_new_tokens,
        start_id, eos_id, pad_id, forced_bos_token_id, forced_eos_token_id,
        min_length, no_repeat_ngram_size, out_ids, 0, out_len, nullptr, out_ms);
}

int tf_t5bart_generate_greedy_device_typed(
    void* handle,
    uintptr_t enc_ids_dev, int enc_ids_bytes,
    uintptr_t enc_mask_dev, int enc_mask_bytes, int B, int S_enc,
    int max_new_tokens, int decoder_start_token_id, int eos_token_id, int pad_token_id,
    int forced_bos_token_id, int forced_eos_token_id,
    int min_length, int no_repeat_ngram_size,
    int* out_ids_host, uintptr_t out_ids_dev_i64, int* out_len,
    uintptr_t stream, double* out_ms)
{
    if (!handle) { g_last_error = "Null handle"; return -1; }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t cs = cudaStreamIsCapturing(caller, &capture);
    if (cs != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = "t5bart generate_greedy_device cannot run during external CUDA graph capture";
        return -1;
    }
    int start_id = (decoder_start_token_id >= 0) ? decoder_start_token_id : eng->cfg.decoder_start_token_id;
    int eos_id   = (eos_token_id >= 0) ? eos_token_id : eng->cfg.eos_token_id;
    int pad_id   = (pad_token_id >= 0) ? pad_token_id : eng->cfg.pad_token_id;
    return eng->generate_greedy_impl(
        true, reinterpret_cast<const void*>(enc_ids_dev), enc_ids_bytes,
        reinterpret_cast<const void*>(enc_mask_dev), enc_mask_bytes,
        B, S_enc, max_new_tokens,
        start_id, eos_id, pad_id, forced_bos_token_id, forced_eos_token_id,
        min_length, no_repeat_ngram_size, out_ids_host, out_ids_dev_i64, out_len, caller, out_ms);
}

// The largest num_beams (0: this model has none) and texts * num_beams that tf_t5bart_generate_beam_device accepts
int tf_t5bart_max_beams(void* handle) {
    if (!handle) return 0;
    const TFT5BartConfig& c = static_cast<T5BartCudaEngine*>(handle)->cfg;
    return c.dec_layers > 0 && c.has_lm_head && c.head_dim == 64 ? kMaxBeams : 0;
}
int tf_t5bart_max_beam_rows() { return kMaxBeamRows; }
int tf_t5bart_steps_in_one_kernel(void* handle) { return handle && static_cast<T5BartCudaEngine*>(handle)->fn_steps[0] ? 1 : 0; }

// out_ids: host memory for B * (max_new_tokens + 1) tokens. early_stopping: 0 False, 1 True, 2 "never".
int tf_t5bart_generate_beam_device(
    void* handle, uintptr_t enc_ids_dev, int enc_ids_bytes, uintptr_t enc_mask_dev, int enc_mask_bytes, int B, int S_enc,
    int beams, int max_new_tokens, int start_id, int eos_id, int fill_id, int forced_bos_id, int forced_eos,
    int min_length, int no_repeat_ngram_size, double length_penalty, int early_stopping,
    int* out_ids, int* out_len, uintptr_t stream, double* out_ms)
{
    if (!handle) { g_last_error = "Null handle"; return -1; }
    auto* eng = static_cast<T5BartCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t cs = cudaStreamIsCapturing(caller, &capture);
    if (cs != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = "t5bart generate_beam_device cannot run during external CUDA graph capture";
        return -1;
    }
    try {
        return eng->generate_beam_impl(
            reinterpret_cast<const void*>(enc_ids_dev), enc_ids_bytes, reinterpret_cast<const void*>(enc_mask_dev), enc_mask_bytes,
            B, S_enc, beams, max_new_tokens, start_id, eos_id, fill_id, forced_bos_id, forced_eos != 0,
            min_length, no_repeat_ngram_size, length_penalty, early_stopping, out_ids, out_len, caller, out_ms);
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return -1;
    }
}

int tf_t5bart_generate_greedy_device(
    void* handle, uintptr_t enc_ids_dev, uintptr_t enc_mask_dev, int B, int S_enc,
    int max_new_tokens, int decoder_start_token_id, int eos_token_id, int pad_token_id,
    int forced_bos_token_id, int forced_eos_token_id,
    int min_length, int no_repeat_ngram_size,
    int* out_ids_host, int* out_len, uintptr_t stream, double* out_ms)
{
    return tf_t5bart_generate_greedy_device_typed(
        handle, enc_ids_dev, 4, enc_mask_dev, 4, B, S_enc,
        max_new_tokens, decoder_start_token_id, eos_token_id, pad_token_id,
        forced_bos_token_id, forced_eos_token_id,
        min_length, no_repeat_ngram_size, out_ids_host, 0, out_len, stream, out_ms);
}

int tf_t5bart_generate_greedy(
    void* handle, const int* enc_ids, int B, int S_enc,
    int max_new_tokens, int* out_ids, int* out_len, double* out_ms)
{
    return tf_t5bart_generate_greedy_ex(
        handle, enc_ids, nullptr, B, S_enc, max_new_tokens,
        -1, -1, -1, -1, -1, 0, 0, out_ids, out_len, out_ms);
}

} // extern "C"
