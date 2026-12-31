// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA LLM-Codec TTS Engine (tf_llm_tts_engine.cpp)
// Covers Package 3: Bark (Semantic/Coarse/Fine), Qwen2-TTS (OuteTTS/Spark-TTS), Qwen3-TTS, multi-codebook codec LLMs.
// Bark decodes up to eight texts in one persistent kernel, a Qwen2 of the shape of OuteTTS up to 32. Everything else replays one
// CUDA graph per token. The rules for the next token and its choice run on the card, with the random numbers that
// torch.multinomial would draw.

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

constexpr size_t kMaxCachedGraphs = 16;
constexpr size_t kMaxWarmedKeys   = 64;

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
struct ClmSampleParams  { int B, V, top_k; float temperature, top_p; uint32_t seed; };

// As in tf_llm_tts_cuda.cuh.
constexpr int kMaxRows = 1024;
struct TtsState {
    int pos, step, done;
    unsigned int arrived;
    int cur[kMaxRows], ended[kMaxRows];
};
struct TtsChoice {
    int rows, V, stride, mode, sem_vocab, cb_offset, cb_size, eos, pad, min_new, max_steps;
    int sample, top_k, draw_rows;
    float inv_t, top_p, min_eos_p, penalty;
};
struct TtsStepLayer { const void *qkv, *out, *fc1, *fc2, *ln1, *ln2; void *k, *v; };
struct TtsStepParams {
    const void *embed, *place, *head, *norm;
    void *x, *q, *part, *logits, *act, *hist;
    const void* draws;
    int layers, cap, tokens, ahead;
    TtsChoice c;
};

struct TtsQwenLayer { const void *qkv, *out, *fc1, *fc2, *bias, *ln1, *ln2; void *k, *v; };
struct TtsQwenTable { TtsQwenLayer layers[32]; float turn[32]; };
struct TtsQwenParams {
    const void *embed, *head, *norm;
    void *x, *q, *part, *logits, *att, *act, *ready, *squares, *rest, *best, *met, *hist;
    const void* draws;
    void *seen, *tops;
    const void *mask, *left;
    int mask_len, layers, cap, tokens, ahead, greedy, few, write, groups;
    float eps;
    TtsChoice c;
};

// As _Request in tinyfused_cuda/engines/llm_tts.py. All pointers but `draw` and `stream` are on the card.
struct TtsRequest {
    const void *ids, *embeds, *mask, *pos_ids, *pos_bias;
    void* out;                          // int32 [rows][max_new]
    const void* draws;                  // FP32 [draw_rows][rows][vocab]: exponential numbers, token i in row i % draw_rows
    int (*draw)(int first, int count);  // queues them on `stream`
    void* stream;
    const void* forced;                 // int32 [rows][max_new]: goes on with these tokens instead of its own
    void* logits;                       // FP32 [max_new][rows][vocab]: the logits behind every token
    int embeds_is_f16, rows, prompt, max_new;
    int sample, top_k, draw_rows, eos, pad, min_new, mode, sem_vocab, cb_offset, cb_size;
    float temperature, top_p, min_eos_p, penalty;
};

constexpr int kStepSizes = 6;         // tts_steps_1 to _32 and tts_qwen_steps_1 to _32
constexpr int kStepThreads = 288;     // eight warps that compute and one that asks for weights
constexpr int kQwenAhead = 40 << 10;  // bytes per block. All blocks together must stay below the size of L2
constexpr int kTokensPerLaunch = 16;  // of the persistent kernel
constexpr int kTokensPerCheck = 4;    // of the graph

struct LlmTtsConfig {
    int arch_mode = 0; // 0=multi_codebook, 1=causal_tts (Bark/Qwen2), 2=fine_noncausal (BarkFine)
    int d_model = 1024;
    int num_layers = 12;
    int num_heads = 16;
    int num_kv_heads = 8;
    int head_dim = 64;
    int mlp_dim = 2816;
    int is_rms = 1;
    int has_ln_bias = 0;
    int is_gated = 1;
    int act_type = 0; // 0=SiLU, 1=GELU_exact, 2=GELU_tanh, 3=ReLU
    int has_bias = 0;
    int has_qkv_bias = 0;
    int has_out_bias = 0;
    int has_mlp_bias = 0;
    int has_qk_norm = 1;
    int has_rope = 1;
    int is_causal = 1;
    int has_pos_emb = 0;
    int max_pos = 0;
    float rope_theta = 1000000.0f;
    float ln_eps = 1e-6f;
    int text_vocab = 32768;
    int num_codebooks = 8;
    int num_heads_out = 8;
    int n_codes_given = 0;
    int codec_vocab = 2048;
    int codec_vocab_pad = 2048;
};

struct LayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t qkv_w = 0, qkv_b = 0, q_nw = 0, k_nw = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
};

static thread_local std::string g_last_error;
static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }
static inline void free_host(int*& p) { if (p) { cudaFreeHost(p); p = nullptr; } }

static bool parse_tts_json(
    const std::string& path, LlmTtsConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t || cfg->type != tfcuda::JsonVal::J_OBJ || t->type != tfcuda::JsonVal::J_OBJ) {
        err = "Missing or malformed config/tensors";
        return false;
    }
    c.arch_mode       = cfg->get_int("arch_mode", 0);
    c.d_model         = cfg->get_int("d_model", 1024);
    c.num_layers      = cfg->get_int("num_layers", 12);
    c.num_heads       = cfg->get_int("num_heads", 16);
    c.num_kv_heads    = cfg->get_int("num_kv_heads", 8);
    c.head_dim        = cfg->get_int("head_dim", c.d_model / std::max(c.num_heads, 1));
    c.mlp_dim         = cfg->get_int("mlp_dim", 2816);
    c.is_rms          = cfg->get_int("is_rms", 1);
    c.has_ln_bias     = cfg->get_int("has_ln_bias", c.is_rms ? 0 : 1);
    c.is_gated        = cfg->get_int("is_gated", 1);
    c.act_type        = cfg->get_int("act_type", 0);
    c.has_bias        = cfg->get_int("has_bias", 0);
    c.has_qkv_bias    = cfg->get_int("has_qkv_bias", c.has_bias);
    c.has_out_bias    = cfg->get_int("has_out_bias", c.has_bias);
    c.has_mlp_bias    = cfg->get_int("has_mlp_bias", c.has_bias);
    c.has_qk_norm     = cfg->get_int("has_qk_norm", 1);
    c.has_rope        = cfg->get_int("has_rope", 1);
    c.is_causal       = cfg->get_int("is_causal", c.arch_mode == 2 ? 0 : 1);
    c.has_pos_emb     = cfg->get_int("has_pos_emb", 0);
    c.max_pos         = cfg->get_int("max_pos", 0);
    c.rope_theta      = cfg->get_float("rope_theta", 1000000.0f);
    c.ln_eps          = cfg->get_float("ln_eps", 1e-6f);
    c.text_vocab      = cfg->get_int("text_vocab", 32768);
    c.num_codebooks   = cfg->get_int("num_codebooks", 8);
    c.num_heads_out   = cfg->get_int("num_heads_out", c.num_codebooks);
    c.n_codes_given   = cfg->get_int("n_codes_given", 0);
    c.codec_vocab     = cfg->get_int("codec_vocab", 2048);
    c.codec_vocab_pad = cfg->get_int("codec_vocab_pad", ((c.codec_vocab + 7) / 8) * 8);

    // W6 strict config validation
    if (c.arch_mode < 0 || c.arch_mode > 2 || c.d_model <= 0 || c.num_layers <= 0 ||
        c.num_heads <= 0 || c.num_kv_heads <= 0 || (c.num_heads % c.num_kv_heads) != 0 ||
        c.head_dim <= 0 || c.head_dim > 256 || c.mlp_dim <= 0 || (c.mlp_dim & 3) != 0 ||
        c.act_type < 0 || c.act_type > 3 || c.num_codebooks <= 0 || c.num_heads_out <= 0 ||
        c.codec_vocab <= 0 || c.codec_vocab_pad < c.codec_vocab || (c.codec_vocab_pad & 7) != 0 ||
        (c.has_pos_emb && c.max_pos <= 0) || (c.has_rope && (c.head_dim & 1) != 0) ||
        (c.arch_mode != 2 && c.text_vocab <= 0)) {
        err = "Invalid llm_tts config geometry";
        return false;
    }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    return true;
}

struct LlmTtsCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    LlmTtsConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    uint64_t text_emb = 0, pos_emb = 0, codec_emb = 0, final_ln_w = 0, final_ln_b = 0, codec_heads_w = 0;
    std::vector<LayerOffs> layers;

    CUfunction fn_norm = nullptr, fn_qkv_rope = nullptr, fn_qkv_rope_step = nullptr, fn_qkv_rope_pos = nullptr;
    CUfunction fn_qkv_f32_rope_pos = nullptr, fn_qkv_f32_rope_fast = nullptr, fn_qkv_f32_rope64_fast = nullptr;
    CUfunction fn_gqa_attn = nullptr, fn_gqa_decode = nullptr, fn_gqa_mask = nullptr;
    CUfunction fn_gemv_f16 = nullptr, fn_gemv_f32 = nullptr, fn_gemv_swiglu = nullptr;
    CUfunction fn_fa2_hd64 = nullptr, fn_fa2_hd128 = nullptr;
    CUfunction fn_tts_fa2_hd64 = nullptr, fn_tts_fa2_hd64_mask = nullptr;
    CUfunction fn_tts_fa2_hd128 = nullptr, fn_tts_fa2_hd128_mask = nullptr;
    CUfunction fn_tts_fa2_direct_hd64 = nullptr, fn_tts_fa2_direct_hd64_mask = nullptr;
    CUfunction fn_tts_fa2_direct_hd64_bq32 = nullptr, fn_tts_fa2_direct_hd64_bq32_mask = nullptr;
    CUfunction fn_res_norm = nullptr, fn_res_delta_norm = nullptr;
    CUfunction fn_res_ln_w1_768 = nullptr, fn_res_delta_ln_w1_768 = nullptr;
    CUfunction fn_ffn_act = nullptr, fn_ffn_act_f32 = nullptr, fn_sample = nullptr;
    CUfunction fn_swiglu_vec8 = nullptr, fn_gelu_vec8 = nullptr, fn_copy_i64_i32 = nullptr;
    CUfunction fn_text_emb = nullptr, fn_text_emb_pos = nullptr, fn_embeds_pos = nullptr;
    CUfunction fn_fine_emb_pos = nullptr, fn_cb_emb = nullptr, fn_take_last = nullptr;
    CUfunction fn_mark_prompt = nullptr, fn_choose = nullptr, fn_tops = nullptr, fn_choose_few = nullptr;
    CUfunction fn_steps[kStepSizes] = {}, fn_qwen[kStepSizes] = {};
    CUfunction fn_cb_argmax = nullptr, fn_cb_argmax_step = nullptr, fn_cb_scatter_hist = nullptr;
    CUfunction fn_slice_logits_f32 = nullptr, fn_slice_logits_f16 = nullptr;
    CUfunction fn_set_step = nullptr, fn_inc_step = nullptr;

    int cap_B = 0, cap_S = 0, cap_steps = 0, cap_seen_B = 0, cap_fwd_M = 0;
    size_t cap_tops = 0, cap_embeds_bytes = 0, cap_samp_elems = 0;
    void *d_ids = nullptr, *d_mask = nullptr, *d_pos_ids = nullptr, *d_pos_bias = nullptr;
    void *d_embeds_in = nullptr;
    void *d_res = nullptr, *d_xnorm = nullptr, *d_last_h = nullptr;
    void *d_qkv = nullptr, *d_qkv_f32 = nullptr, *d_attn = nullptr, *d_mlp_in = nullptr, *d_mlp_out = nullptr;
    void *d_k_cache = nullptr, *d_v_cache = nullptr;
    void *d_logits_pad = nullptr, *d_logits = nullptr, *d_fwd_logits_pad = nullptr;
    void *d_cur_codes = nullptr, *d_hist = nullptr;
    void *d_step = nullptr;
    void *d_state = nullptr, *d_step_layers = nullptr, *d_step_q = nullptr, *d_step_part = nullptr;
    void *d_step_best = nullptr, *d_step_met = nullptr, *d_step_ready = nullptr, *d_step_squares = nullptr, *d_step_rest = nullptr;
    int step_launches = 0;   // of the persistent kernels
    void *d_seen = nullptr, *d_tops = nullptr;
    void *d_samp_logits = nullptr, *d_samp_out = nullptr;
    int* h_state = nullptr;  // the first four fields of TtsState
    int kv_rows = 0;         // rows of the caches when they are more than the texts
    cudaEvent_t ev_in = nullptr, ev_out = nullptr;

    std::unordered_set<uint64_t> warmed_graphs;
    std::unordered_map<uint64_t, int> capture_fails;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }
    const void* wptr_opt(bool on, uint64_t o) const { return on ? weights.at(o) : nullptr; }

    void reset_graphs() {
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        capture_fails.clear();
    }

    void free_workspace() {
        free_dev(d_ids); free_dev(d_mask); free_dev(d_pos_ids); free_dev(d_pos_bias);
        free_dev(d_embeds_in);
        free_dev(d_res); free_dev(d_xnorm); free_dev(d_last_h);
        free_dev(d_qkv); free_dev(d_qkv_f32); free_dev(d_attn); free_dev(d_mlp_in); free_dev(d_mlp_out);
        free_dev(d_k_cache); free_dev(d_v_cache);
        free_dev(d_logits_pad); free_dev(d_logits); free_dev(d_fwd_logits_pad);
        free_dev(d_cur_codes); free_dev(d_hist);
        free_dev(d_step);
        free_dev(d_seen); free_dev(d_tops);
        cap_B = 0; cap_S = 0; cap_steps = 0; cap_seen_B = 0; cap_tops = 0; cap_fwd_M = 0; cap_embeds_bytes = 0;
    }

    bool use_fp16_swiglu_layer(int l) const {
        if (!cfg.is_gated || cfg.has_mlp_bias || cfg.act_type != 0 || (cfg.mlp_dim & 7) != 0 || !fn_swiglu_vec8) {
            return false;
        }
        // Keep early (L0..L3) and late (last 3) layers in FP32 fc1 to eliminate Qwen2 massive-activation
        // outlier drift under strict D2 while accelerating all middle layers (17/24 = 71% on OuteTTS).
        return cfg.num_layers > 8 && l >= 4 && (l + 3) < cfg.num_layers;
    }

    bool use_fp16_oproj_layer(int l, int M) const {
        if (M <= 4 || !fn_res_delta_norm) return false;
        // Bark (no RoPE, non-gated, no bias): all 12 layers safe & faster.
        if (!cfg.has_rope && !cfg.is_gated && !cfg.has_bias) return true;
        // Qwen2-TTS / OuteTTS (24L): middle layers L6..L18 preserve strict D2 while skipping beta=1.0 FP32 reads.
        return cfg.is_gated && cfg.num_layers >= 16 && l >= 6 && (l + 5) < cfg.num_layers;
    }

    bool use_fp16_fc2_layer(int l, int M) const {
        if (M <= 4 || !fn_res_delta_norm) return false;
        // Bark (12L, no RoPE, non-gated, no bias): middle layers L3..L8 safe & faster (CPU verified).
        if (!cfg.has_rope && !cfg.is_gated && !cfg.has_bias) {
            return cfg.num_layers >= 10 && l >= 3 && (l + 3) < cfg.num_layers;
        }
        return cfg.is_gated && cfg.num_layers >= 16 && l >= 6 && (l + 5) < cfg.num_layers;
    }

    bool copy_dev_ids(void* dst, const void* src, int elem_bytes, int n) {
        if (elem_bytes == 4) {
            return cudaMemcpyAsync(dst, src, (size_t)n * sizeof(int), cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
        }
        if (elem_bytes == 8 && fn_copy_i64_i32) {
            uint32_t gx = (uint32_t)std::min((n + 255) / 256, 65535);
            void* args[] = { &src, &dst, &n };
            launch(fn_copy_i64_i32, gx, 1, 1, 256, 1, 1, args);
            return ctx.call_error == cudaSuccess;
        }
        return false;
    }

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

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    static bool alloc_dev(void** p, size_t sz) {
        *p = nullptr;
        if (cudaMalloc(p, std::max<size_t>(sz, 256)) != cudaSuccess) { *p = nullptr; return false; }
        return true;
    }

    bool ensure_bufs(int B, int max_S, int max_new) {
        if (B <= cap_B && max_S <= cap_S && max_new <= cap_steps) return true;
        reset_graphs();
        int nB = std::max(B, cap_B);
        int nS = std::max(max_S, cap_S);
        int nN = std::max(max_new, std::max(cap_steps, 1));
        int D = cfg.d_model;
        int qkv_d = (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim;
        int mlp_in_d = cfg.is_gated ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
        int ids_mult = (cfg.arch_mode == 2) ? cfg.num_codebooks : 1;
        int gen_heads = (cfg.arch_mode == 0) ? cfg.num_codebooks : 1;

        free_workspace();

        bool ok = true;
        auto cm = [&](void** p, size_t sz) { if (ok && !alloc_dev(p, sz)) ok = false; };
        cm(&d_ids,        (size_t)nB * nS * ids_mult * sizeof(int));
        cm(&d_mask,       (size_t)nB * nS * sizeof(int));
        cm(&d_pos_ids,    (size_t)nB * nS * sizeof(int));
        cm(&d_pos_bias,   (size_t)nB * sizeof(int));
        cm(&d_res,        (size_t)nB * nS * D * 4);
        cm(&d_xnorm,      (size_t)nB * nS * D * 2);
        cm(&d_last_h,     (size_t)nB * D * 2);
        cm(&d_qkv,        (size_t)nB * nS * qkv_d * 2);
        if (cfg.has_qkv_bias) cm(&d_qkv_f32, (size_t)nB * nS * qkv_d * 4);
        cm(&d_attn,       (size_t)nB * nS * cfg.num_heads * cfg.head_dim * 2);
        cm(&d_mlp_in,     (size_t)nB * nS * mlp_in_d * (cfg.is_gated ? 4 : 2));
        cm(&d_mlp_out,    (size_t)nB * nS * cfg.mlp_dim * 2);
        size_t kv_sz = (size_t)cfg.num_layers * nB * cfg.num_kv_heads * nS * cfg.head_dim * 2;
        cm(&d_k_cache,    kv_sz);
        cm(&d_v_cache,    kv_sz);
        cm(&d_logits_pad, (size_t)nB * gen_heads * cfg.codec_vocab_pad * 4);
        cm(&d_logits,     (size_t)nB * gen_heads * cfg.codec_vocab * 4);
        cm(&d_cur_codes,  (size_t)nB * gen_heads * sizeof(int));
        cm(&d_hist,       (size_t)nB * nN * gen_heads * sizeof(int));
        cm(&d_step,       2 * sizeof(int));
        if (!ok) { free_workspace(); return false; }
        cap_B = nB; cap_S = nS; cap_steps = nN;
        return true;
    }

    bool ensure_embeds_in(size_t bytes) {
        if (bytes <= cap_embeds_bytes && d_embeds_in) return true;
        reset_graphs();
        free_dev(d_embeds_in);
        cap_embeds_bytes = 0;
        if (!alloc_dev(&d_embeds_in, bytes)) return false;
        cap_embeds_bytes = bytes;
        return true;
    }

    // One bit per token, as TTS_MARKS in tf_llm_tts_cuda.cuh.
    static size_t marks_bytes(int V) { return (size_t)((V + 31) / 32) * 4; }
    bool ensure_seen(int B) {
        if (B <= cap_seen_B && d_seen) return true;
        free_dev(d_seen);
        cap_seen_B = 0;
        if (!alloc_dev(&d_seen, B * marks_bytes(cfg.codec_vocab))) return false;
        cap_seen_B = B;
        return true;
    }

    // Whether a sample needs only the tops of the groups of sixteen tokens and a few logits, as in tf_llm_tts_cuda.cuh.
    static bool tts_few_tokens(const TtsChoice& c) {
        return c.sample && c.mode == 0 && c.top_k > 0 && c.top_k <= 128 && !(c.min_eos_p > 0.0f) && c.V <= 16 * 10240;
    }
    bool ensure_tops(const TtsChoice& c) {
        const size_t need = (size_t)c.rows * ((c.V + 15) / 16);
        if (!tts_few_tokens(c) || (need <= cap_tops && d_tops)) return true;
        free_dev(d_tops);
        cap_tops = 0;
        if (!alloc_dev(&d_tops, need * 4)) return false;
        cap_tops = need;
        return true;
    }

    bool ensure_fwd_logits_pad(int M, bool out_is_f16) {
        int elem = out_is_f16 ? 2 : 4;
        size_t need = (size_t)M * cfg.codec_vocab_pad * elem;
        size_t have = (size_t)cap_fwd_M * cfg.codec_vocab_pad * 4;
        if (d_fwd_logits_pad && need <= have) return true;
        reset_graphs();
        free_dev(d_fwd_logits_pad);
        cap_fwd_M = 0;
        if (!alloc_dev(&d_fwd_logits_pad, (size_t)M * cfg.codec_vocab_pad * 4)) return false;
        cap_fwd_M = M;
        return true;
    }

    bool sync_caller_before(cudaStream_t caller_stream) {
        if (caller_stream == ctx.stream) return true;
        if (cudaEventRecord(ev_in, caller_stream) != cudaSuccess) return false;
        return cudaStreamWaitEvent(ctx.stream, ev_in, 0) == cudaSuccess;
    }

    bool sync_caller_after(cudaStream_t caller_stream) {
        if (caller_stream == ctx.stream) return true;
        if (cudaEventRecord(ev_out, ctx.stream) != cudaSuccess) return false;
        return cudaStreamWaitEvent(caller_stream, ev_out, 0) == cudaSuccess;
    }

    void run_step(int B, int S_q, int step_offset,
                  const void* step_ptr = nullptr,
                  const void* mask_ptr = nullptr, int mask_len = 0,
                  const void* pos_ids_ptr = nullptr,
                  const void* pos_bias_ptr = nullptr,
                  bool skip_kv_cache = false)
    {
        int M = B * S_q, D = cfg.d_model;
        int S_k = step_offset + S_q;
        uint32_t ln_tpg = (D == 768) ? 192 : ((D == 896) ? 224 : ((D >= 1024) ? 256 : 128));
        int qkv_d = (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim;
        int q_d = cfg.num_heads * cfg.head_dim;
        int fc1_n = cfg.is_gated ? (2 * cfg.mlp_dim) : cfg.mlp_dim;
        size_t kv_stride = (size_t)std::max(B, kv_rows) * cfg.num_kv_heads * cap_S * cfg.head_dim;
        bool use_custom_pos = (pos_ids_ptr != nullptr || pos_bias_ptr != nullptr);
        bool has_mask = (mask_ptr != nullptr && mask_len > 0);
        bool direct_qkv = skip_kv_cache && !cfg.has_rope && !cfg.has_qk_norm && !cfg.has_qkv_bias &&
                          S_q >= 32 && !step_ptr && cfg.head_dim == 64 &&
                          (has_mask ? fn_tts_fa2_direct_hd64_mask != nullptr : fn_tts_fa2_direct_hd64 != nullptr);

        bool use_w1_768 = (D == 768 && !cfg.is_rms && fn_res_ln_w1_768 != nullptr);
        uint32_t gx_w1 = (uint32_t)std::min((M + 3) / 4, 65535);
        {
            const void* lw = wptr(layers[0].ln1_w);
            const void* lb = wptr_opt(cfg.has_ln_bias != 0, layers[0].ln1_b);
            if (use_w1_768) {
                const void* null_b = nullptr;
                ClmResNormParams rnp { M, D, 0, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &null_b, &lw, &lb, &d_xnorm, &rnp };
                launch(fn_res_ln_w1_768, gx_w1, 1, 1, 128, 1, 1, args);
            } else {
                int wf32 = 0;
                ClmNormParams np { M, D, cfg.is_rms, cfg.has_ln_bias, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
        }
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lo = layers[l];
            if (cfg.has_qkv_bias && d_qkv_f32 && (fn_qkv_f32_rope_fast || fn_qkv_f32_rope_pos)) {
                gemm(d_xnorm, wptr(lo.qkv_w), d_qkv_f32, M, qkv_d, D, true);
            } else {
                gemm(d_xnorm, wptr(lo.qkv_w), d_qkv, M, qkv_d, D, false);
            }
            __half* lk = static_cast<__half*>(d_k_cache) + l * kv_stride;
            __half* lv = static_cast<__half*>(d_v_cache) + l * kv_stride;
            if (!direct_qkv) {
                const void* qb = wptr_opt(cfg.has_qkv_bias != 0, lo.qkv_b);
                const void* qn = wptr_opt(cfg.has_qk_norm != 0, lo.q_nw);
                const void* kn = wptr_opt(cfg.has_qk_norm != 0, lo.k_nw);
                ClmQkvRopeParams rp {
                    B, S_q, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cap_S, step_offset,
                    cfg.has_qkv_bias, cfg.has_qk_norm, cfg.has_rope, cfg.head_dim, cfg.rope_theta, cfg.ln_eps
                };
                if (cfg.has_qkv_bias && d_qkv_f32 && cfg.head_dim == 64 && fn_qkv_f32_rope64_fast) {
                    int total_slots = cfg.num_heads + 2 * cfg.num_kv_heads;
                    uint32_t gx = (uint32_t)std::min((M * total_slots + 3) / 4, 512);
                    void* args[] = { &d_qkv_f32, &d_qkv, &qb, &qn, &kn, &lk, &lv, &pos_ids_ptr, &pos_bias_ptr, &step_ptr, &rp };
                    launch(fn_qkv_f32_rope64_fast, gx, 1, 1, 128, 1, 1, args);
                } else if (cfg.has_qkv_bias && d_qkv_f32 && fn_qkv_f32_rope_fast) {
                    int total_slots = cfg.num_heads + 2 * cfg.num_kv_heads;
                    uint32_t gx = (uint32_t)std::min((M * total_slots + 3) / 4, 512);
                    void* args[] = { &d_qkv_f32, &d_qkv, &qb, &qn, &kn, &lk, &lv, &pos_ids_ptr, &pos_bias_ptr, &step_ptr, &rp };
                    launch(fn_qkv_f32_rope_fast, gx, 1, 1, 128, 1, 1, args);
                } else if (cfg.has_qkv_bias && d_qkv_f32 && fn_qkv_f32_rope_pos) {
                    void* args[] = { &d_qkv_f32, &d_qkv, &qb, &qn, &kn, &lk, &lv, &pos_ids_ptr, &pos_bias_ptr, &step_ptr, &rp };
                    launch(fn_qkv_f32_rope_pos, (uint32_t)M, (uint32_t)(cfg.num_heads + 2 * cfg.num_kv_heads), 1, 32, 1, 1, args);
                } else if (use_custom_pos && fn_qkv_rope_pos) {
                    void* args[] = { &d_qkv, &qb, &qn, &kn, &lk, &lv, &pos_ids_ptr, &pos_bias_ptr, &step_ptr, &rp };
                    launch(fn_qkv_rope_pos, (uint32_t)M, (uint32_t)(cfg.num_heads + 2 * cfg.num_kv_heads), 1, 32, 1, 1, args);
                } else if (step_ptr && fn_qkv_rope_step) {
                    void* args[] = { &d_qkv, &qb, &qn, &kn, &lk, &lv, &step_ptr, &rp };
                    launch(fn_qkv_rope_step, (uint32_t)M, (uint32_t)(cfg.num_heads + 2 * cfg.num_kv_heads), 1, 32, 1, 1, args);
                } else {
                    void* args[] = { &d_qkv, &qb, &qn, &kn, &lk, &lv, &rp };
                    launch(fn_qkv_rope, (uint32_t)M, (uint32_t)(cfg.num_heads + 2 * cfg.num_kv_heads), 1, 32, 1, 1, args);
                }
            }
            {
                ClmAttnParams ap {
                    B, S_q, S_k, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cap_S, step_offset,
                    cfg.is_causal, 0, 1.0f / std::sqrt((float)cfg.head_dim), 0.0f
                };
                if (direct_qkv) {
                    CUfunction fa_bq32 = has_mask ? fn_tts_fa2_direct_hd64_bq32_mask : fn_tts_fa2_direct_hd64_bq32;
                    if (B * cfg.num_heads < 48 && fa_bq32) {
                        void* args[] = { &d_qkv, &lk, &lv, &mask_ptr, &mask_len, &d_attn, &ap };
                        launch(fa_bq32, (uint32_t)((S_q + 31) / 32), (uint32_t)cfg.num_heads, (uint32_t)B, 64, 1, 1, args);
                    } else {
                        CUfunction fa = has_mask ? fn_tts_fa2_direct_hd64_mask : fn_tts_fa2_direct_hd64;
                        void* args[] = { &d_qkv, &lk, &lv, &mask_ptr, &mask_len, &d_attn, &ap };
                        launch(fa, (uint32_t)((S_q + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                    }
                } else if (S_q >= 32 && !step_ptr && cfg.is_causal && !has_mask &&
                    ((cfg.head_dim == 64 && fn_fa2_hd64) || (cfg.head_dim == 128 && fn_fa2_hd128))) {
                    CUfunction fa = (cfg.head_dim == 64) ? fn_fa2_hd64 : fn_fa2_hd128;
                    void* args[] = { &d_qkv, &lk, &lv, &d_attn, &ap };
                    launch(fa, (uint32_t)((S_q + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                } else if (S_q >= 32 && !step_ptr &&
                           ((cfg.head_dim == 64 && (has_mask ? fn_tts_fa2_hd64_mask : fn_tts_fa2_hd64)) ||
                            (cfg.head_dim == 128 && (has_mask ? fn_tts_fa2_hd128_mask : fn_tts_fa2_hd128)))) {
                    CUfunction fa = (cfg.head_dim == 64)
                        ? (has_mask ? fn_tts_fa2_hd64_mask : fn_tts_fa2_hd64)
                        : (has_mask ? fn_tts_fa2_hd128_mask : fn_tts_fa2_hd128);
                    void* args[] = { &d_qkv, &lk, &lv, &mask_ptr, &mask_len, &d_attn, &ap };
                    launch(fa, (uint32_t)((S_q + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                } else if (!has_mask && cfg.is_causal && fn_gqa_decode) {
                    void* args[] = { &d_qkv, &lk, &lv, &d_attn, &step_ptr, &ap };
                    launch(fn_gqa_decode, (uint32_t)S_q, (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                } else {
                    void* args[] = { &d_qkv, &lk, &lv, &mask_ptr, &mask_len, &d_attn, &step_ptr, &ap };
                    launch(fn_gqa_mask, (uint32_t)S_q, (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                }
            }
            if (use_fp16_oproj_layer(l, M)) {
                gemm(d_attn, wptr(lo.out_w), d_qkv, M, D, q_d, false, 0.0f);
                const void* ob = wptr_opt(cfg.has_out_bias != 0, lo.out_b);
                const void* lw = wptr(lo.ln2_w);
                const void* lb = wptr_opt(cfg.has_ln_bias != 0, lo.ln2_b);
                ClmResNormParams rnp { M, D, cfg.is_rms, cfg.has_out_bias, 1, cfg.ln_eps };
                void* args[] = { &d_res, &d_qkv, &ob, &lw, &lb, &d_xnorm, &rnp };
                if (use_w1_768 && fn_res_delta_ln_w1_768) {
                    launch(fn_res_delta_ln_w1_768, gx_w1, 1, 1, 128, 1, 1, args);
                } else {
                    launch(fn_res_delta_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
            } else {
                gemm(d_attn, wptr(lo.out_w), d_res, M, D, q_d, true, 1.0f);
                const void* ob = wptr_opt(cfg.has_out_bias != 0, lo.out_b);
                const void* lw = wptr(lo.ln2_w);
                const void* lb = wptr_opt(cfg.has_ln_bias != 0, lo.ln2_b);
                ClmResNormParams rnp { M, D, cfg.is_rms, cfg.has_out_bias, 1, cfg.ln_eps };
                void* args[] = { &d_res, &ob, &lw, &lb, &d_xnorm, &rnp };
                if (use_w1_768) {
                    launch(fn_res_ln_w1_768, gx_w1, 1, 1, 128, 1, 1, args);
                } else {
                    launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
            }
            if (M <= 4 && cfg.is_gated && !cfg.has_mlp_bias && cfg.act_type == 0 && fn_gemv_swiglu) {
                const void* fw = wptr(lo.fc1_w);
                void* args[] = { &d_xnorm, &fw, &d_mlp_out, &M, &cfg.mlp_dim, &D };
                launch(fn_gemv_swiglu, (uint32_t)((cfg.mlp_dim + 3) / 4), 1, 1, 128, 1, 1, args);
            } else if (use_fp16_swiglu_layer(l)) {
                gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_n, D, false);
                uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
                void* args[] = { &d_mlp_in, &d_mlp_out, &M, &cfg.mlp_dim };
                launch(fn_swiglu_vec8, (uint32_t)((cfg.mlp_dim / 8 + 63) / 64), gy, 1, 64, 4, 1, args);
            } else if (cfg.is_gated && fn_ffn_act_f32) {
                gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_n, D, true);
                const void* fb = wptr_opt(cfg.has_mlp_bias != 0, lo.fc1_b);
                ClmActParams acp { M, cfg.mlp_dim, cfg.act_type, cfg.is_gated, cfg.has_mlp_bias };
                void* args[] = { &d_mlp_in, &fb, &d_mlp_out, &acp };
                uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
                launch(fn_ffn_act_f32, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), gy, 1, 64, 4, 1, args);
            } else if (!cfg.is_gated && !cfg.has_mlp_bias && cfg.act_type == 1 && (cfg.mlp_dim & 7) == 0 && fn_gelu_vec8) {
                gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_n, D, false);
                uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
                void* args[] = { &d_mlp_in, &d_mlp_out, &M, &cfg.mlp_dim };
                launch(fn_gelu_vec8, (uint32_t)((cfg.mlp_dim / 8 + 63) / 64), gy, 1, 64, 4, 1, args);
            } else {
                gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, fc1_n, D, false);
                const void* fb = wptr_opt(cfg.has_mlp_bias != 0, lo.fc1_b);
                ClmActParams acp { M, cfg.mlp_dim, cfg.act_type, cfg.is_gated, cfg.has_mlp_bias };
                void* args[] = { &d_mlp_in, &fb, &d_mlp_out, &acp };
                launch(fn_ffn_act, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), (uint32_t)std::min((M + 3) / 4, 65535), 1, 64, 4, 1, args);
            }
            bool has_next = (l + 1 < cfg.num_layers);
            if (use_fp16_fc2_layer(l, M)) {
                gemm(d_mlp_out, wptr(lo.fc2_w), d_qkv, M, D, cfg.mlp_dim, false, 0.0f);
                const void* fb2 = wptr_opt(cfg.has_mlp_bias != 0, lo.fc2_b);
                const void* lw = wptr(has_next ? layers[l + 1].ln1_w : final_ln_w);
                const void* lb = wptr_opt(cfg.has_ln_bias != 0, has_next ? layers[l + 1].ln1_b : final_ln_b);
                ClmResNormParams rnp { M, D, cfg.is_rms, cfg.has_mlp_bias, 1, cfg.ln_eps };
                void* args[] = { &d_res, &d_qkv, &fb2, &lw, &lb, &d_xnorm, &rnp };
                if (use_w1_768 && fn_res_delta_ln_w1_768) {
                    launch(fn_res_delta_ln_w1_768, gx_w1, 1, 1, 128, 1, 1, args);
                } else {
                    launch(fn_res_delta_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
            } else {
                gemm(d_mlp_out, wptr(lo.fc2_w), d_res, M, D, cfg.mlp_dim, true, 1.0f);
                const void* fb2 = wptr_opt(cfg.has_mlp_bias != 0, lo.fc2_b);
                const void* lw = wptr(has_next ? layers[l + 1].ln1_w : final_ln_w);
                const void* lb = wptr_opt(cfg.has_ln_bias != 0, has_next ? layers[l + 1].ln1_b : final_ln_b);
                ClmResNormParams rnp { M, D, cfg.is_rms, cfg.has_mlp_bias, 1, cfg.ln_eps };
                void* args[] = { &d_res, &fb2, &lw, &lb, &d_xnorm, &rnp };
                if (use_w1_768) {
                    launch(fn_res_ln_w1_768, gx_w1, 1, 1, 128, 1, 1, args);
                } else {
                    launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
            }
        }
    }

    template <typename Fn>
    void run_graphed(uint64_t gkey, Fn&& body) {
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
            return;
        }
        if (warmed_graphs.count(gkey) && capture_fails[gkey] < tfcuda::kCaptureTries) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                body();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, kMaxCachedGraphs);
                    tfcuda::graph_launch(ctx, gkey);
                    return;
                }
            }
            capture_fails[gkey] += 1;
        }
        body();
        if (warmed_graphs.size() >= kMaxWarmedKeys) warmed_graphs.clear();
        warmed_graphs.insert(gkey);
    }

    int generate_codes_ex(const int* prompt_ids, const int* attn_mask,
                          int B, int S_prompt, int max_new_steps,
                          float temperature, int top_k, float top_p, uint32_t seed,
                          int* out_codes, float* out_first_logits, double* out_ms)
    {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || S_prompt <= 0 || max_new_steps <= 0) {
            g_last_error = "llm_tts requires B > 0, S_prompt > 0, max_new_steps > 0";
            return -1;
        }
        if (cfg.arch_mode != 0) {
            g_last_error = "tf_llm_tts_generate requires arch_mode=0 (multi_codebook)";
            return -1;
        }
        if (cfg.max_pos > 0 && S_prompt + max_new_steps > cfg.max_pos) {
            g_last_error = "Sequence length exceeds max_pos";
            return -1;
        }
        int total_S = S_prompt + max_new_steps + 2;
        if (!ensure_bufs(B, total_S, max_new_steps)) { g_last_error = "llm_tts cudaMalloc OOM"; return -1; }
        ctx.call_error = cudaSuccess;
        lt_failed = false;

        int M_p = B * S_prompt;
        if (cudaMemcpyAsync(d_ids, prompt_ids, (size_t)M_p * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "H2D prompt_ids failed"; return -1;
        }
        const void* mask_ptr = nullptr;
        int mask_len = 0;
        if (attn_mask) {
            if (cudaMemcpyAsync(d_mask, attn_mask, (size_t)M_p * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "H2D attn_mask failed"; return -1;
            }
            mask_ptr = d_mask;
            mask_len = S_prompt;
        }
        {
            const void* te = wptr(text_emb);
            uint32_t gy = (uint32_t)std::min((M_p + 3) / 4, 65535);
            void* args[] = { &d_ids, &te, &d_res, &M_p, &cfg.d_model, &cfg.text_vocab };
            launch(fn_text_emb, (uint32_t)((cfg.d_model + 63) / 64), gy, 1, 64, 4, 1, args);
        }
        run_step(B, S_prompt, 0, nullptr, mask_ptr, mask_len);

        {
            uint32_t gy = (uint32_t)std::min(B, 65535);
            void* args[] = { &d_xnorm, &d_last_h, &B, &S_prompt, &cfg.d_model };
            launch(fn_take_last, (uint32_t)((cfg.d_model + 63) / 64), gy, 1, 64, 1, 1, args);
        }
        int K_Vpad = cfg.num_codebooks * cfg.codec_vocab_pad;
        int BK = B * cfg.num_codebooks;
        bool use_sampling = (temperature > 1e-6f && top_k != 1);

        gemm(d_last_h, wptr(codec_heads_w), d_logits_pad, B, K_Vpad, cfg.d_model, true);
        if (out_first_logits || (use_sampling && cfg.codec_vocab != cfg.codec_vocab_pad)) {
            uint32_t gy = (uint32_t)std::min((BK + 3) / 4, 65535);
            void* args[] = { &d_logits_pad, &d_logits, &BK, &cfg.codec_vocab, &cfg.codec_vocab_pad };
            launch(fn_slice_logits_f32, (uint32_t)((cfg.codec_vocab + 63) / 64), gy, 1, 64, 4, 1, args);
            if (out_first_logits) {
                cudaMemcpyAsync(out_first_logits, d_logits, (size_t)BK * cfg.codec_vocab * 4, cudaMemcpyDeviceToHost, ctx.stream);
            }
        }
        if (use_sampling) {
            const void* src_l = (cfg.codec_vocab == cfg.codec_vocab_pad) ? d_logits_pad : d_logits;
            ClmSampleParams sp { BK, cfg.codec_vocab, top_k, temperature, top_p, seed };
            void* sa[] = { &src_l, &d_cur_codes, &sp };
            launch(fn_sample, (uint32_t)BK, 1, 1, 256, 1, 1, sa);
            int step0 = 0;
            void* ha[] = { &d_cur_codes, &d_hist, &B, &cfg.num_codebooks, &step0, &max_new_steps };
            launch(fn_cb_scatter_hist, (uint32_t)((BK + 127) / 128), 1, 1, 128, 1, 1, ha);
        } else {
            int step0 = 0;
            void* args[] = { &d_logits_pad, &d_cur_codes, &d_hist, &B, &cfg.num_codebooks, &cfg.codec_vocab, &cfg.codec_vocab_pad, &step0, &max_new_steps };
            launch(fn_cb_argmax, (uint32_t)BK, 1, 1, 256, 1, 1, args);
        }

        if (max_new_steps > 1) {
            int kv_pos0 = S_prompt, hist1 = 1;
            void* sa[] = { &d_step, &kv_pos0, &hist1 };
            launch(fn_set_step, 1, 1, 1, 1, 1, 1, sa);

            auto run_one_transformer_step = [&]() {
                const void* ce = wptr(codec_emb);
                uint32_t gy = (uint32_t)std::min(B, 65535);
                void* ea[] = { &d_cur_codes, &ce, &d_res, &B, &cfg.num_codebooks, &cfg.codec_vocab, &cfg.d_model };
                launch(fn_cb_emb, (uint32_t)((cfg.d_model + 63) / 64), gy, 1, 64, 1, 1, ea);
                run_step(B, 1, 0, d_step, mask_ptr, mask_len);
                gemm(d_xnorm, wptr(codec_heads_w), d_logits_pad, B, K_Vpad, cfg.d_model, true);
                if (!use_sampling) {
                    const void* sp = d_step;
                    void* aa[] = { &d_logits_pad, &d_cur_codes, &d_hist, &B, &cfg.num_codebooks, &cfg.codec_vocab, &cfg.codec_vocab_pad, &sp, &max_new_steps };
                    launch(fn_cb_argmax_step, (uint32_t)BK, 1, 1, 256, 1, 1, aa);
                    void* ia[] = { &d_step };
                    launch(fn_inc_step, 1, 1, 1, 1, 1, 1, ia);
                }
            };

            uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)B << 36) ^ ((uint64_t)cap_S << 18) ^
                            ((uint64_t)(mask_len > 0 ? 1 : 0) << 16) ^ ((uint64_t)mask_len << 4) ^
                            ((uint64_t)(use_sampling ? 1 : 0));
            if (!use_sampling) gkey ^= ((uint64_t)max_new_steps << 48);

            for (int s = 1; s < max_new_steps; ++s) {
                run_graphed(gkey, run_one_transformer_step);
                if (use_sampling) {
                    const void* src_l = d_logits_pad;
                    if (cfg.codec_vocab != cfg.codec_vocab_pad) {
                        uint32_t gy = (uint32_t)std::min((BK + 3) / 4, 65535);
                        void* sl[] = { &d_logits_pad, &d_logits, &BK, &cfg.codec_vocab, &cfg.codec_vocab_pad };
                        launch(fn_slice_logits_f32, (uint32_t)((cfg.codec_vocab + 63) / 64), gy, 1, 64, 4, 1, sl);
                        src_l = d_logits;
                    }
                    uint32_t step_seed = seed ^ ((uint32_t)s * 2654435761u);
                    ClmSampleParams sp { BK, cfg.codec_vocab, top_k, temperature, top_p, step_seed };
                    void* sm[] = { &src_l, &d_cur_codes, &sp };
                    launch(fn_sample, (uint32_t)BK, 1, 1, 256, 1, 1, sm);
                    void* ha[] = { &d_cur_codes, &d_hist, &B, &cfg.num_codebooks, &s, &max_new_steps };
                    launch(fn_cb_scatter_hist, (uint32_t)((BK + 127) / 128), 1, 1, 128, 1, 1, ha);
                    void* ia[] = { &d_step };
                    launch(fn_inc_step, 1, 1, 1, 1, 1, 1, ia);
                }
            }
        }

        if (cudaMemcpyAsync(out_codes, d_hist, (size_t)B * max_new_steps * cfg.num_codebooks * sizeof(int),
                            cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "D2H out_codes failed"; return -1;
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed || ctx.call_error != cudaSuccess) {
            g_last_error = !ctx.last_error.empty() ? ctx.last_error : "llm_tts generate failed";
            ctx.call_error = cudaSuccess; lt_failed = false;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // How many texts Bark's fine model takes at a time. The texts do not depend on each other, so a batch may go in passes small
    // enough for L2 to hold what a layer writes. A pass with fewer than 32 positions per core would leave cores idle.
    int fine_rows(int B, int S) const {
        if (cfg.arch_mode != 2 || S <= 0) return B;
        const long long qkv = (cfg.num_heads + 2 * cfg.num_kv_heads) * cfg.head_dim;
        const long long text = S * (2 * qkv + 4LL * cfg.mlp_dim + 8LL * cfg.d_model), fit = ctx.l2_bytes / text;
        return fit * S >= 32LL * ctx.sm_count ? (int)std::min<long long>(B, fit) : B;
    }

    int forward_device(const void* d_ids_in, int ids_bytes, const void* d_embeds_in_dev, int embeds_is_f16,
                       const void* d_mask_in, const void* d_pos_in,
                       int B, int S, int head_idx, int fine_active_k,
                       void* out_logits_dev, int out_is_f16,
                       cudaStream_t caller_stream, double* out_ms)
    {
        auto t0 = std::chrono::steady_clock::now();
        const int rows = fine_rows(B, S);
        for (int first = 0; first == 0 || first < B; first += rows) {
            const auto at = [&](const void* p, size_t bytes) { return p ? static_cast<const uint8_t*>(p) + bytes * S * first : nullptr; };
            const int rc = forward_rows(at(d_ids_in, (size_t)cfg.num_codebooks * ids_bytes), ids_bytes,
                                        at(d_embeds_in_dev, (size_t)cfg.d_model * (embeds_is_f16 ? 2 : 4)), embeds_is_f16,
                                        at(d_mask_in, 4), at(d_pos_in, 4), std::min(rows, B - first), S, head_idx, fine_active_k,
                                        const_cast<uint8_t*>(at(out_logits_dev, (size_t)cfg.codec_vocab * (out_is_f16 ? 2 : 4))), out_is_f16, caller_stream);
            if (rc != 0) return rc;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int forward_rows(const void* d_ids_in, int ids_bytes, const void* d_embeds_in_dev, int embeds_is_f16,
                     const void* d_mask_in, const void* d_pos_in,
                     int B, int S, int head_idx, int fine_active_k,
                     void* out_logits_dev, int out_is_f16, cudaStream_t caller_stream)
    {
        if (B <= 0 || S <= 0 || !out_logits_dev) {
            g_last_error = "forward_device requires B > 0, S > 0, non-null output";
            return -1;
        }
        if (!d_ids_in && !d_embeds_in_dev) {
            g_last_error = "forward_device requires d_ids or d_embeds";
            return -1;
        }
        if (cfg.max_pos > 0 && S > cfg.max_pos) {
            g_last_error = "Sequence length S exceeds max_pos";
            return -1;
        }
        if (head_idx < 0 || head_idx >= cfg.num_heads_out) {
            g_last_error = "head_idx out of range";
            return -1;
        }
        if (cfg.arch_mode == 2 && d_ids_in && (fine_active_k <= 0 || fine_active_k > cfg.num_codebooks)) {
            g_last_error = "fine_active_k out of range";
            return -1;
        }
        if (!ensure_bufs(B, S, 1)) { g_last_error = "llm_tts cudaMalloc OOM"; return -1; }
        int M = B * S;
        if (d_embeds_in_dev) {
            size_t eb = (size_t)M * cfg.d_model * (embeds_is_f16 ? 2 : 4);
            if (!ensure_embeds_in(eb)) { g_last_error = "llm_tts cudaMalloc OOM (embeds)"; return -1; }
        }
        bool need_pad_slice = (cfg.codec_vocab != cfg.codec_vocab_pad);
        size_t out_elem = out_is_f16 ? 2 : 4;
        size_t logits_pad_bytes = (size_t)M * cfg.codec_vocab_pad * out_elem;
        bool graph_lm_head = (logits_pad_bytes <= 32ULL * 1024 * 1024);
        if ((need_pad_slice || graph_lm_head) && !ensure_fwd_logits_pad(M, out_is_f16 != 0)) {
            g_last_error = "llm_tts cudaMalloc OOM (fwd logits)"; return -1;
        }
        uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)B << 40) ^ ((uint64_t)S << 20) ^
                        ((uint64_t)(d_embeds_in_dev ? 1 : 0) << 18) ^
                        ((uint64_t)(embeds_is_f16 ? 1 : 0) << 17) ^
                        ((uint64_t)(d_mask_in ? 1 : 0) << 16) ^
                        ((uint64_t)(d_pos_in ? 1 : 0) << 15) ^
                        ((uint64_t)(graph_lm_head ? 1 : 0) << 14) ^
                        ((uint64_t)(out_is_f16 ? 1 : 0) << 13) ^
                        ((uint64_t)(graph_lm_head ? head_idx : 0) << 9) ^
                        ((uint64_t)fine_active_k << 4) ^
                        ((uint64_t)cap_S);

        // Steady-state graphed replay directly on caller_stream: zero cross-stream cudaEventRecord/Wait bubbles!
        bool direct_replay = (caller_stream != nullptr && caller_stream != ctx.stream &&
                              graph_lm_head && tfcuda::graph_has(ctx, gkey));
        cudaStream_t saved_stream = ctx.stream;
        if (direct_replay) {
            ctx.stream = caller_stream;
        } else {
            if (!sync_caller_before(caller_stream)) { g_last_error = "caller stream sync failed"; return -1; }
        }
        auto restore_stream = [&]() { ctx.stream = saved_stream; };
        ctx.call_error = cudaSuccess;
        lt_failed = false;

        // Copy lightweight caller inputs into fixed engine addresses for CUDA Graph stability!
        int ids_mult = (cfg.arch_mode == 2) ? cfg.num_codebooks : 1;
        if (d_ids_in) {
            if (!copy_dev_ids(d_ids, d_ids_in, ids_bytes, M * ids_mult)) {
                restore_stream(); g_last_error = "D2D ids copy failed"; return -1;
            }
        } else {
            size_t eb = (size_t)M * cfg.d_model * (embeds_is_f16 ? 2 : 4);
            if (cudaMemcpyAsync(d_embeds_in, d_embeds_in_dev, eb, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                restore_stream(); g_last_error = "D2D embeds copy failed"; return -1;
            }
        }
        const void* mask_ptr = nullptr;
        int mask_len = 0;
        if (d_mask_in) {
            if (cudaMemcpyAsync(d_mask, d_mask_in, (size_t)M * sizeof(int), cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                restore_stream(); g_last_error = "D2D mask copy failed"; return -1;
            }
            mask_ptr = d_mask;
            mask_len = S;
        }
        const void* pos_ptr = nullptr;
        if (d_pos_in) {
            if (cudaMemcpyAsync(d_pos_ids, d_pos_in, (size_t)M * sizeof(int), cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                restore_stream(); g_last_error = "D2D pos_ids copy failed"; return -1;
            }
            pos_ptr = d_pos_ids;
        }

        size_t head_byte_off = (size_t)head_idx * cfg.codec_vocab_pad * cfg.d_model * 2;
        const void* hw = static_cast<const char*>(wptr(codec_heads_w)) + head_byte_off;

        if (direct_replay) {
            tfcuda::graph_launch(ctx, gkey);
        } else {
            // Capture/replay embedding + 12..24 transformer layers (+ LM-head when <= 32 MiB) in ONE CUDA Graph!
            auto run_body = [&]() {
                const void* pe = wptr_opt(cfg.has_pos_emb != 0, pos_emb);
                uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
                if (d_embeds_in_dev) {
                    int step0 = 0;
                    void* ea[] = { &d_embeds_in, &pe, &pos_ptr, &d_res, &B, &S, &cfg.d_model, &cfg.max_pos, &step0, &embeds_is_f16 };
                    launch(fn_embeds_pos, (uint32_t)((cfg.d_model + 63) / 64), gy, 1, 64, 4, 1, ea);
                } else if (cfg.arch_mode == 2) {
                    const void* ce = wptr(codec_emb);
                    void* ea[] = { &d_ids, &ce, &pe, &pos_ptr, &d_res, &B, &S, &cfg.num_codebooks, &fine_active_k, &cfg.codec_vocab, &cfg.d_model, &cfg.max_pos };
                    launch(fn_fine_emb_pos, (uint32_t)((cfg.d_model + 63) / 64), gy, 1, 64, 4, 1, ea);
                } else {
                    const void* te = wptr(text_emb);
                    const void* null_step = nullptr;
                    const void* null_bias = nullptr;
                    int step0 = 0;
                    void* ea[] = { &d_ids, &te, &pe, &pos_ptr, &null_bias, &null_step, &d_res, &B, &S, &cfg.d_model, &cfg.text_vocab, &cfg.max_pos, &step0 };
                    launch(fn_text_emb_pos, (uint32_t)((cfg.d_model + 63) / 64), gy, 1, 64, 4, 1, ea);
                }
                run_step(B, S, 0, nullptr, mask_ptr, mask_len, pos_ptr, nullptr, true);
                if (graph_lm_head) {
                    gemm(d_xnorm, hw, d_fwd_logits_pad, M, cfg.codec_vocab_pad, cfg.d_model, out_is_f16 == 0);
                }
            };
            run_graphed(gkey, run_body);
        }

        if (graph_lm_head) {
            if (!need_pad_slice) {
                if (cudaMemcpyAsync(out_logits_dev, d_fwd_logits_pad, logits_pad_bytes,
                                    cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                    restore_stream(); g_last_error = "D2D out_logits copy failed"; return -1;
                }
            } else {
                uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
                void* sl[] = { &d_fwd_logits_pad, &out_logits_dev, &M, &cfg.codec_vocab, &cfg.codec_vocab_pad };
                launch(out_is_f16 ? fn_slice_logits_f16 : fn_slice_logits_f32,
                       (uint32_t)((cfg.codec_vocab + 63) / 64), gy, 1, 64, 4, 1, sl);
            }
        } else if (!need_pad_slice) {
            gemm(d_xnorm, hw, out_logits_dev, M, cfg.codec_vocab_pad, cfg.d_model, out_is_f16 == 0);
        } else {
            gemm(d_xnorm, hw, d_fwd_logits_pad, M, cfg.codec_vocab_pad, cfg.d_model, out_is_f16 == 0);
            uint32_t gy = (uint32_t)std::min((M + 3) / 4, 65535);
            void* sl[] = { &d_fwd_logits_pad, &out_logits_dev, &M, &cfg.codec_vocab, &cfg.codec_vocab_pad };
            launch(out_is_f16 ? fn_slice_logits_f16 : fn_slice_logits_f32,
                   (uint32_t)((cfg.codec_vocab + 63) / 64), gy, 1, 64, 4, 1, sl);
        }

        restore_stream();
        if ((!direct_replay && !sync_caller_after(caller_stream)) || lt_failed || ctx.call_error != cudaSuccess) {
            g_last_error = !ctx.last_error.empty() ? ctx.last_error : "llm_tts forward_device failed";
            ctx.call_error = cudaSuccess; lt_failed = false;
            return -1;
        }
        return 0;
    }

    // The persistent kernel needs a block on every processor at once, and the shape of Bark. Where one is missing, fn_steps
    // stays empty and the graph decodes.
    bool prepare_steps(const std::string& source) {
        const LlmTtsConfig& c = cfg;
        int cooperative = 0;
        if (c.arch_mode != 1 || c.d_model != 768 || c.num_heads != 12 || c.num_kv_heads != 12 || c.head_dim != 64 || c.mlp_dim != 3072 ||
            c.is_rms || c.has_ln_bias || c.is_gated || c.act_type != 1 || c.has_qkv_bias || c.has_out_bias || c.has_mlp_bias ||
            c.has_qk_norm || c.has_rope || !c.has_pos_emb || !c.is_causal || ctx.sm_arch < 75 || ctx.sm_count < 8 ||
            cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id) != cudaSuccess || !cooperative) return true;
        const CUmodule steps = tfcuda::compile_or_load_module(ctx, "tf_llm_tts_bark", source, {"-DTTS_BARK_ONLY=1"}, false);
        if (!steps) { g_last_error = ctx.last_error; return false; }
        const int blocks = std::min(ctx.sm_count, 84);
        size_t parts = 0;
        for (int i = 0; i < kStepSizes; ++i) parts = std::max(parts, (size_t)blocks * ((c.num_heads * (1 << i) + blocks - 1) / blocks + 1));
        if (!alloc_dev(&d_step_layers, c.num_layers * sizeof(TtsStepLayer)) || !alloc_dev(&d_step_q, ((size_t)c.d_model << (kStepSizes - 1)) * 4) ||
            !alloc_dev(&d_step_part, parts * 66 * 4)) {
            g_last_error = "llm_tts cudaMalloc OOM (decoder step)";
            return false;
        }
        // The kernel returns at once from a finished state, so this only asks whether the device takes the grid.
        TtsState finished{};
        finished.done = 1;
        TtsStepParams nothing{};
        for (int i = 0; i < kStepSizes; ++i) {
            if ((1 << i) > ctx.sm_count) break;  // a block chooses the token of a row
            const std::string name = "tts_steps_" + std::to_string(1 << i);
            CUfunction fn = tfcuda::get_kernel(ctx, steps, name.c_str());
            int resident = 0;
            if (!fn || !tfcuda::set_kernel_max_smem(ctx, fn, step_shared(1 << i)) ||
                cudaMemcpyAsync(d_state, &finished, sizeof(finished), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "Failed to prepare " + name + ": " + ctx.last_error;
                return false;
            }
            if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, fn, step_threads(1 << i), step_shared(1 << i)) != CUDA_SUCCESS || resident < 1 ||
                !launch_steps(fn, 1 << i, nothing) || cudaStreamSynchronize(ctx.stream) != cudaSuccess) continue;
            fn_steps[i] = fn;
        }
        ctx.last_error.clear();
        return true;
    }

    // The same for a Qwen2 with the shape of OuteTTS-0.2-500M. Its kernels are a module of their own.
    bool prepare_qwen(const std::string& source) {
        const LlmTtsConfig& c = cfg;
        int cooperative = 0;
        if (c.arch_mode != 1 || c.d_model != 896 || c.num_heads != 14 || c.num_kv_heads != 2 || c.head_dim != 64 || c.mlp_dim != 4864 ||
            c.num_layers > 32 || !c.is_rms || c.has_ln_bias || !c.is_gated || c.act_type != 0 || c.has_out_bias || c.has_mlp_bias ||
            c.has_qk_norm || !c.has_rope || c.has_pos_emb || !c.is_causal || ctx.sm_arch < 80 || ctx.sm_count < 8 ||
            cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id) != cudaSuccess || !cooperative) return true;
        const CUmodule steps = tfcuda::compile_or_load_module(ctx, "tf_llm_tts_qwen", source, {"-DTTS_QWEN_ONLY=1"}, false);
        if (!steps) { g_last_error = ctx.last_error; return false; }
        const size_t rows = (size_t)1 << (kStepSizes - 1);
        if (!alloc_dev(&d_step_layers, sizeof(TtsQwenTable)) || !alloc_dev(&d_step_q, rows * c.d_model * 4) ||
            !alloc_dev(&d_step_part, std::max((size_t)ctx.sm_count, 2 * rows) * 464 * 4) || !alloc_dev(&d_step_best, rows * ctx.sm_count * 8) ||
            !alloc_dev(&d_step_met, 2 * rows * 4) || !alloc_dev(&d_step_ready, rows * c.d_model * 2) || !alloc_dev(&d_step_rest, 4 * rows * c.d_model * 4) ||
            !alloc_dev(&d_step_squares, rows * (ctx.sm_count + 3) * 4) || cudaMemsetAsync(d_step_squares, 0, rows * (ctx.sm_count + 3) * 4, ctx.stream) != cudaSuccess) {
            g_last_error = "llm_tts cudaMalloc OOM (decoder step)";
            return false;
        }
        TtsState finished{};
        finished.done = 1;
        TtsQwenParams nothing{};
        for (int i = 0; i < kStepSizes; ++i) {
            const std::string name = "tts_qwen_steps_" + std::to_string(1 << i);
            CUfunction fn = tfcuda::get_kernel(ctx, steps, name.c_str());
            int resident = 0;
            if (!fn || !tfcuda::set_kernel_max_smem(ctx, fn, qwen_shared(1 << i)) ||
                cudaMemcpyAsync(d_state, &finished, sizeof(finished), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "Failed to prepare " + name + ": " + ctx.last_error;
                return false;
            }
            if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&resident, fn, kStepThreads, qwen_shared(1 << i)) != CUDA_SUCCESS || resident < 1 ||
                !launch_qwen(fn, 1 << i, nothing) || cudaStreamSynchronize(ctx.stream) != cudaSuccess) continue;
            fn_qwen[i] = fn;
        }
        ctx.last_error.clear();
        step_launches = 0;
        return true;
    }

    // The input of a matrix, a half or a quarter of it for the last one with many rows. Or for an attention 128 keys and values,
    // the queries, the weights and eight parts of the result. Or TTS_ROOM floats for a sample.
    unsigned int qwen_shared(int rows) const {
        return (unsigned int)std::max({std::min(rows, 8) * cfg.mlp_dim * 2, 2 * 128 * 128 + 8 * 128 + 8 * 17 * 32 + 8 * 464 * 4, (10240 + 10240 / 32 + 256) * 4});
    }

    bool launch_qwen(CUfunction fn, int rows, TtsQwenParams& p) {
        void* a[] = { &d_state, &d_step_layers, &p };
        return launch_persistent(fn, kStepThreads, qwen_shared(rows), a);
    }

    // The kernels for 16 and 32 texts take as long for a few texts as for all, and in every phase all blocks wait for the slowest.
    // Where many cores keep the phases short, the launches of the graph cost more than that. Elsewhere only 13 to 16 texts gain.
    bool steps_pay(int texts) const { return texts <= 8 || ctx.sm_count >= 96 || (texts > 12 && texts <= 16); }
    static int step_threads(int rows) { return rows <= 2 ? kStepThreads : 256; }  // as in the kernels
    // How far the ninth warp of a block goes ahead, in bytes. What all blocks have asked for must stay in L2 until its use.
    int step_ahead() const { return (int)std::min<long long>(128 << 10, (long long)ctx.l2_bytes * 7 / 10 / ctx.sm_count); }
    unsigned int step_shared(int rows) const { return (unsigned int)std::max(std::min(rows, 8) * cfg.mlp_dim * 2, rows * cfg.d_model * 2); }

    bool launch_steps(CUfunction fn, int rows, TtsStepParams& p) {
        void* a[] = { &d_state, &d_step_layers, &p };
        return launch_persistent(fn, step_threads(rows), step_shared(rows), a);
    }

    bool launch_persistent(CUfunction fn, unsigned int threads, unsigned int shared, void** a) {
        const CUresult status = cuLaunchCooperativeKernel(fn, (unsigned int)ctx.sm_count, 1, 1, threads, 1, 1, shared, ctx.stream, a);
        ++step_launches;
        if (status == CUDA_SUCCESS) return true;
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        ctx.last_error = std::string("Decoder step: ") + (message ? message : "unknown CUDA error");
        return false;
    }

    static TtsChoice choice_of(const TtsRequest& r, int V, int stride) {
        return {r.rows, V, stride, r.mode, r.sem_vocab, r.cb_offset, r.cb_size, r.eos, r.pad >= 0 ? r.pad : std::max(r.eos, 0), r.min_new,
                r.max_new, r.sample, r.top_k, std::max(r.draw_rows, 1), r.sample ? 1.0f / r.temperature : 1.0f, r.top_p, r.min_eos_p, r.penalty};
    }

    void launch_choice(TtsChoice& choice, const TtsRequest& r, const void* logits, const void* seen, int advance) {
        const void* draws = r.sample ? r.draws : nullptr;
        void* out = r.out;
        void* a[] = { &d_state, &logits, &draws, &seen, &out, &advance, &choice, &d_tops };
        if (tts_few_tokens(choice)) {
            void* t[] = { &d_state, &logits, &seen, &d_tops, &choice };
            launch(fn_tops, (uint32_t)std::min(((size_t)choice.rows * ((choice.V + 15) / 16) + 255) / 256, (size_t)65535), 1, 1, 256, 1, 1, t);
        }
        launch(tts_few_tokens(choice) ? fn_choose_few : fn_choose, (uint32_t)choice.rows, 1, 1, 256, 1, 1, a);
    }

    bool reset_state(int pos, int step) {
        const int start[4] = {pos, step, 0, 0};
        if (cudaMemsetAsync(d_state, 0, sizeof(TtsState), ctx.stream) == cudaSuccess &&
            cudaMemcpyAsync(d_state, start, sizeof(start), cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess) return true;
        g_last_error = "Failed to reset the decoder";
        return false;
    }

    // One choice from FP32 logits [rows][V] on the card, as at token `step` of a request.
    int choose_once(const TtsRequest& r, const void* logits, int V, int step) {
        if (!d_state || r.rows <= 0 || r.rows > kMaxRows || !r.out || step < 0 || step >= r.max_new || (r.sample && (!r.draws || r.draw_rows < 1))) {
            g_last_error = "choose_once requires a causal model, 1 to 1024 rows, an output and a step below max_new";
            return -1;
        }
        const auto caller = static_cast<cudaStream_t>(r.stream);
        void* seen = nullptr;
        ctx.call_error = cudaSuccess;
        if (!sync_caller_before(caller) || !reset_state(0, step)) return -1;
        if (r.penalty != 1.0f) {
            if (V > cfg.codec_vocab || !r.ids || !ensure_seen(r.rows)) { g_last_error = "choose_once: no room for the penalty"; return -1; }
            mark_prompt(r.ids, r.rows, r.prompt, V);
            seen = d_seen;
        }
        TtsChoice choice = choice_of(r, V, V);
        if (!ensure_tops(choice)) { g_last_error = "llm_tts cudaMalloc OOM"; return -1; }
        launch_choice(choice, r, logits, seen, 0);
        if (!sync_caller_after(caller) || ctx.call_error != cudaSuccess) {
            g_last_error = "choose_once failed: " + ctx.last_error;
            ctx.call_error = cudaSuccess;
            return -1;
        }
        return 0;
    }

    void mark_prompt(const void* ids, int rows, int length, int V) {
        cudaMemsetAsync(d_seen, 0, rows * marks_bytes(V), ctx.stream);
        int count = rows * length;
        void* a[] = { &ids, &d_seen, &count, &length, &V };
        launch(fn_mark_prompt, (uint32_t)std::min((count + 127) / 128, 1024), 1, 1, 128, 1, 1, a);
    }

    // Copies an input of the caller to a buffer of the engine, whose address the graphs hold.
    bool take(void* to, const void* from, size_t bytes, const char* what) {
        if (cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess) return true;
        g_last_error = std::string("Copy of the ") + what + " failed";
        return false;
    }

    int generate_causal(const TtsRequest& r, int* out_steps, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        int B = r.rows, S = r.prompt, M = B * S;
        if (B <= 0 || B > kMaxRows || S <= 0 || r.max_new <= 0 || !r.out || (!r.ids && !r.embeds)) {
            g_last_error = "generate_causal requires 1 to 1024 rows, a prompt, max_new > 0 and an output";
            return -1;
        }
        if (cfg.arch_mode != 1) { g_last_error = "generate_causal requires arch_mode=1 (causal_tts)"; return -1; }
        if (cfg.max_pos > 0 && S + r.max_new - 1 > cfg.max_pos) {  // the last token is not fed
            g_last_error = "Prompt + max_new exceeds max_pos";
            return -1;
        }
        if (r.sample && (!r.draws || !r.draw || r.draw_rows < 1 || !(r.temperature > 0.0f))) {
            g_last_error = "Sampling requires a temperature above zero and the random numbers of the caller";
            return -1;
        }
        const bool penalty = r.penalty != 1.0f;
        int size = 0;
        while (size < kStepSizes && (1 << size) < B) ++size;
        const CUfunction bark = size < kStepSizes && steps_pay(B) && !r.mask && !r.pos_bias && !penalty && !r.logits ? fn_steps[size] : nullptr;
        const CUfunction qwen = size < kStepSizes ? fn_qwen[size] : nullptr, steps = bark ? bark : qwen;
        const int cache_rows = steps ? 1 << size : B;
        const size_t embeds_bytes = (size_t)M * cfg.d_model * (r.embeds_is_f16 ? 2 : 4);
        if (!ensure_bufs(cache_rows, (S + r.max_new + 63) / 64 * 64, 1) || (r.embeds && !ensure_embeds_in(embeds_bytes)) ||
            (penalty && !ensure_seen(B))) {
            g_last_error = "llm_tts cudaMalloc OOM";
            return -1;
        }
        struct Rows { int& now; ~Rows() { now = 0; } } rows{kv_rows};
        kv_rows = cache_rows;
        const auto caller = static_cast<cudaStream_t>(r.stream);
        ctx.call_error = cudaSuccess;
        lt_failed = false;
        const auto draw = [&](int first, int count) {
            if (!r.sample) return true;
            return sync_caller_after(caller) && r.draw(first, count) == 0 && sync_caller_before(caller);
        };
        if (!sync_caller_before(caller) || !draw(0, 1)) { g_last_error = "Waiting for the caller failed"; return -1; }

        const void *mask = r.mask ? d_mask : nullptr, *pos_ids = r.pos_ids ? d_pos_ids : nullptr, *pos_bias = r.pos_bias ? d_pos_bias : nullptr;
        const int mask_len = r.mask ? S : 0;
        void* seen = penalty ? d_seen : nullptr;
        if (!(r.embeds ? take(d_embeds_in, r.embeds, embeds_bytes, "embeddings") : take(d_ids, r.ids, (size_t)M * 4, "ids")) ||
            (r.mask && !take(d_mask, r.mask, (size_t)M * 4, "mask")) || (r.pos_ids && !take(d_pos_ids, r.pos_ids, (size_t)M * 4, "positions")) ||
            (r.pos_bias && !take(d_pos_bias, r.pos_bias, (size_t)B * 4, "left padding"))) return -1;
        if (!reset_state(S, 0)) return -1;
        if (penalty) mark_prompt(r.embeds ? nullptr : d_ids, B, S, cfg.codec_vocab);

        const void *text = wptr(text_emb), *place = wptr_opt(cfg.has_pos_emb != 0, pos_emb), *none = nullptr;
        const uint32_t across = (uint32_t)((cfg.d_model + 63) / 64);
        int zero = 0, one = 1;
        if (r.embeds) {
            int half = r.embeds_is_f16;
            void* a[] = { &d_embeds_in, &place, &pos_ids, &d_res, &B, &S, &cfg.d_model, &cfg.max_pos, &zero, &half };
            launch(fn_embeds_pos, across, (uint32_t)std::min((M + 3) / 4, 65535), 1, 64, 4, 1, a);
        } else {
            void* a[] = { &d_ids, &text, &place, &pos_ids, &none, &none, &d_res, &B, &S, &cfg.d_model, &cfg.text_vocab, &cfg.max_pos, &zero };
            launch(fn_text_emb_pos, across, (uint32_t)std::min((M + 3) / 4, 65535), 1, 64, 4, 1, a);
        }
        run_step(B, S, 0, nullptr, mask, mask_len, pos_ids, nullptr);
        {
            void* a[] = { &d_xnorm, &d_last_h, &B, &S, &cfg.d_model };
            launch(fn_take_last, across, (uint32_t)B, 1, 64, 1, 1, a);
        }
        gemm(d_last_h, wptr(codec_heads_w), d_logits_pad, B, cfg.codec_vocab_pad, cfg.d_model, true);

        TtsChoice choice = choice_of(r, cfg.codec_vocab, cfg.codec_vocab_pad);
        if (!ensure_tops(choice)) { g_last_error = "llm_tts cudaMalloc OOM"; return -1; }
        const auto choose = [&](int advance) { launch_choice(choice, r, d_logits_pad, seen, advance); };
        const auto read_state = [&] { return cudaMemcpyAsync(h_state, d_state, 4 * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream); };
        void* cur = static_cast<TtsState*>(d_state)->cur;
        // For a comparison of logits: every token by itself, and all models go on with the same ones.
        const auto keep_logits = [&](int token) {
            const size_t bytes = (size_t)B * cfg.codec_vocab * 4;
            if (r.logits && cudaMemcpy2DAsync(static_cast<uint8_t*>(r.logits) + token * bytes, (size_t)cfg.codec_vocab * 4, d_logits_pad, (size_t)cfg.codec_vocab_pad * 4,
                                              (size_t)cfg.codec_vocab * 4, B, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) return false;
            return !r.forced || cudaMemcpy2DAsync(cur, 4, static_cast<const int*>(r.forced) + token, (size_t)r.max_new * 4, 4, B, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
        };
        choose(0);
        cudaError_t status = keep_logits(0) ? read_state() : cudaErrorInvalidValue;
        const auto one_token = [&] {
            void* a[] = { &cur, &text, &place, &none, &pos_bias, &d_state, &d_res, &B, &one, &cfg.d_model, &cfg.text_vocab, &cfg.max_pos, &zero };
            launch(fn_text_emb_pos, across, (uint32_t)std::min((B + 3) / 4, 65535), 1, 64, 4, 1, a);
            run_step(B, 1, 0, d_state, mask, mask_len, nullptr, pos_bias);
            gemm(d_xnorm, wptr(codec_heads_w), d_logits_pad, B, cfg.codec_vocab_pad, cfg.d_model, true);
        };
        const uint64_t graph = ((uint64_t)3 << 60) ^ ((uint64_t)B << 36) ^ ((uint64_t)cap_S << 18) ^ ((uint64_t)(mask_len > 0) << 16) ^
                               ((uint64_t)mask_len << 4) ^ ((uint64_t)(pos_bias != nullptr) << 2);
        TtsStepParams p{text, place, wptr(codec_heads_w), wptr(final_ln_w), d_res, d_step_q, d_step_part, d_logits_pad, d_mlp_out, r.out, r.sample ? r.draws : nullptr,
                        cfg.num_layers, cap_S, 0, step_ahead(), choice};
        const bool greedy = !choice.sample && choice.mode == 0 && !(choice.min_eos_p > 0.0f);
        TtsQwenParams w{text, wptr(codec_heads_w), wptr(final_ln_w), d_res, d_step_q, d_step_part, d_logits_pad, d_attn, d_mlp_out, d_step_ready, d_step_squares, d_step_rest,
                        d_step_best, d_step_met, r.out,
                        r.sample ? r.draws : nullptr, seen, d_tops, mask, pos_bias, mask_len, cfg.num_layers, cap_S, 0, kQwenAhead, greedy, tts_few_tokens(choice), !greedy || r.logits, (choice.V + 15) / 16, cfg.ln_eps, choice};
        if (qwen && status == cudaSuccess) {
            TtsQwenTable table{};
            for (int i = 0; i < 32; ++i) table.turn[i] = (float)(1.0 / (3.141592653589793 * std::pow((double)cfg.rope_theta, i / 32.0)));
            const size_t layer_kv = (size_t)cache_rows * cfg.num_kv_heads * cap_S * cfg.head_dim * 2;
            for (size_t i = 0; i < layers.size(); ++i) {
                const LayerOffs& l = layers[i];
                table.layers[i] = {wptr(l.qkv_w), wptr(l.out_w), wptr(l.fc1_w), wptr(l.fc2_w), wptr_opt(cfg.has_qkv_bias != 0, l.qkv_b), wptr(l.ln1_w), wptr(l.ln2_w),
                                   static_cast<uint8_t*>(d_k_cache) + layer_kv * i, static_cast<uint8_t*>(d_v_cache) + layer_kv * i};
            }
            status = cudaMemcpyAsync(d_step_layers, &table, sizeof(table), cudaMemcpyHostToDevice, ctx.stream);
            if (status == cudaSuccess) status = cudaMemsetAsync(d_step_met, 0, (size_t)2 * cache_rows * 4, ctx.stream);
        }
        if (bark && status == cudaSuccess) {
            std::vector<TtsStepLayer> table;
            const size_t layer_kv = (size_t)cache_rows * cfg.num_kv_heads * cap_S * cfg.head_dim * 2;
            for (const LayerOffs& l : layers)
                table.push_back({wptr(l.qkv_w), wptr(l.out_w), wptr(l.fc1_w), wptr(l.fc2_w), wptr(l.ln1_w), wptr(l.ln2_w),
                                 static_cast<uint8_t*>(d_k_cache) + layer_kv * table.size(), static_cast<uint8_t*>(d_v_cache) + layer_kv * table.size()});
            status = cudaMemcpyAsync(d_step_layers, table.data(), table.size() * sizeof(TtsStepLayer), cudaMemcpyHostToDevice, ctx.stream);
        }
        int most = steps ? kTokensPerLaunch : kTokensPerCheck, queued = 1;
        if (r.sample) most = std::min(most, r.draw_rows);
        if (r.logits || r.forced) most = 1;
        if (status == cudaSuccess) {
            status = tfcuda::run_batches(ctx, (r.max_new - 1 + most - 1) / most, [&] {
                const int count = std::min(most, r.max_new - queued);
                if (!draw(queued, count)) return cudaErrorLaunchFailure;
                p.tokens = w.tokens = count;
                if (bark && !launch_steps(bark, cache_rows, p)) return cudaErrorLaunchFailure;
                if (qwen && !launch_qwen(qwen, cache_rows, w)) return cudaErrorLaunchFailure;
                for (int i = 0; !steps && i < count; ++i) {
                    run_graphed(graph, one_token);
                    choose(1);
                }
                if (!keep_logits(queued)) return cudaErrorInvalidValue;
                queued += count;
                return read_state();
            }, [&] { return h_state[2] != 0; });
        }
        if (status != cudaSuccess || lt_failed || ctx.call_error != cudaSuccess) {
            g_last_error = !ctx.last_error.empty() ? ctx.last_error : std::string("llm_tts generate_causal failed: ") + cudaGetErrorString(status);
            ctx.call_error = cudaSuccess;
            lt_failed = false;
            return -1;
        }
        if (out_steps) *out_steps = h_state[1];
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int sample_logits_host(const float* logits_host, int B, int V,
                           float temperature, int top_k, float top_p, uint32_t seed,
                           int* out_ids_host)
    {
        if (B <= 0 || V <= 0 || !logits_host || !out_ids_host) {
            g_last_error = "sample_logits requires B > 0, V > 0";
            return -1;
        }
        size_t need = (size_t)B * V;
        if (need > cap_samp_elems || !d_samp_logits || !d_samp_out) {
            free_dev(d_samp_logits); free_dev(d_samp_out);
            cap_samp_elems = 0;
            if (!alloc_dev(&d_samp_logits, need * sizeof(float)) ||
                !alloc_dev(&d_samp_out, (size_t)B * sizeof(int))) {
                free_dev(d_samp_logits); free_dev(d_samp_out);
                g_last_error = "sample_logits cudaMalloc OOM";
                return -1;
            }
            cap_samp_elems = need;
        }
        ctx.call_error = cudaSuccess;
        if (cudaMemcpyAsync(d_samp_logits, logits_host, need * sizeof(float), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "sample_logits H2D failed"; return -1;
        }
        ClmSampleParams sp { B, V, top_k, temperature, top_p, seed };
        void* sa[] = { &d_samp_logits, &d_samp_out, &sp };
        launch(fn_sample, (uint32_t)B, 1, 1, 256, 1, 1, sa);
        if (cudaMemcpyAsync(out_ids_host, d_samp_out, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "sample_logits D2H failed"; return -1;
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || ctx.call_error != cudaSuccess) {
            g_last_error = !ctx.last_error.empty() ? ctx.last_error : "sample_logits failed";
            ctx.call_error = cudaSuccess;
            return -1;
        }
        return 0;
    }

    ~LlmTtsCudaEngine() {
        free_workspace();
        free_dev(d_samp_logits); free_dev(d_samp_out);
        free_dev(d_state); free_dev(d_step_layers); free_dev(d_step_q); free_dev(d_step_part);
        free_dev(d_step_best); free_dev(d_step_met); free_dev(d_step_ready); free_dev(d_step_squares); free_dev(d_step_rest);
        free_host(h_state);
        if (ev_in) { cudaEventDestroy(ev_in); ev_in = nullptr; }
        if (ev_out) { cudaEventDestroy(ev_out); ev_out = nullptr; }
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_llm_tts_last_error() { return g_last_error.c_str(); }
void tf_llm_tts_destroy(void* h) { if (h) delete static_cast<LlmTtsCudaEngine*>(h); }

void* tf_llm_tts_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_llm_tts_cuda.cuh", "llm_tts");
    if (resolved.empty()) { g_last_error = "Cannot find tf_llm_tts_cuda.cuh"; return nullptr; }
    auto* eng = new LlmTtsCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (cudaEventCreateWithFlags(&eng->ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_out, cudaEventDisableTiming) != cudaSuccess) {
        g_last_error = "cudaEventCreateWithFlags failed"; delete eng; return nullptr;
    }
    if (cudaHostAlloc(&eng->h_state, 4 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
        eng->h_state = nullptr;
        g_last_error = "cudaHostAlloc failed"; delete eng; return nullptr;
    }
    std::string tfw_s(tfw_path);
    if (!parse_tts_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_llm_tts_cuda", src, {"-DTTS_WITHOUT_STEPS=1"}, false);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_norm              = gf("clm_norm_f32_to_f16");
    eng->fn_qkv_rope          = gf("clm_qkv_rope_scatter_f16");
    eng->fn_qkv_rope_step     = gf("clm_qkv_rope_scatter_step_f16");
    eng->fn_qkv_rope_pos      = gf("tts_qkv_rope_pos_scatter_f16");
    eng->fn_qkv_f32_rope_pos  = gf("tts_qkv_f32_rope_pos_scatter_f16");
    eng->fn_qkv_f32_rope_fast = gf("tts_qkv_f32_rope_scatter_fast_f16");
    eng->fn_qkv_f32_rope64_fast = gf("tts_qkv_f32_rope64_scatter_f16");
    eng->fn_gqa_attn          = gf("clm_gqa_attn_f16");
    eng->fn_gqa_decode        = gf("clm_gqa_decode_f16");
    eng->fn_gqa_mask          = gf("tts_gqa_attn_mask_f16");
    eng->fn_gemv_f16          = gf("clm_gemv_f16_f16");
    eng->fn_gemv_f32          = gf("clm_gemv_f16_f32");
    eng->fn_gemv_swiglu       = gf("clm_gemv_swiglu_f16");
    if (cuModuleGetFunction(&eng->fn_fa2_hd64, eng->mod, "clm_fa2_gqa_hd64_f16") != CUDA_SUCCESS) eng->fn_fa2_hd64 = nullptr;
    if (cuModuleGetFunction(&eng->fn_fa2_hd128, eng->mod, "clm_fa2_gqa_hd128_f16") != CUDA_SUCCESS) eng->fn_fa2_hd128 = nullptr;
    eng->fn_tts_fa2_hd64      = gf("tts_fa2_hd64_f16");
    eng->fn_tts_fa2_hd64_mask = gf("tts_fa2_hd64_mask_f16");
    eng->fn_tts_fa2_hd128     = gf("tts_fa2_hd128_f16");
    eng->fn_tts_fa2_hd128_mask = gf("tts_fa2_hd128_mask_f16");
    eng->fn_tts_fa2_direct_hd64 = gf("tts_fa2_direct_hd64_f16");
    eng->fn_tts_fa2_direct_hd64_mask = gf("tts_fa2_direct_hd64_mask_f16");
    eng->fn_tts_fa2_direct_hd64_bq32 = gf("tts_fa2_direct_hd64_bq32_f16");
    eng->fn_tts_fa2_direct_hd64_bq32_mask = gf("tts_fa2_direct_hd64_bq32_mask_f16");
    eng->fn_res_norm          = gf("clm_res_norm_f32_to_f16");
    eng->fn_res_delta_norm    = gf("tts_res_delta_norm_f16");
    eng->fn_res_ln_w1_768     = gf("tts_res_ln_w1_768_f16");
    eng->fn_res_delta_ln_w1_768 = gf("tts_res_delta_ln_w1_768_f16");
    eng->fn_ffn_act           = gf("clm_ffn_act_f16");
    eng->fn_ffn_act_f32       = gf("tts_ffn_act_f32_to_f16");
    eng->fn_swiglu_vec8       = gf("tts_swiglu_f16_vec8");
    eng->fn_gelu_vec8         = gf("tts_gelu_exact_f16_vec8");
    eng->fn_copy_i64_i32      = gf("tts_copy_i64_to_i32");
    eng->fn_sample            = gf("clm_sample_f32");
    eng->fn_text_emb          = gf("tts_text_embed_f32");
    eng->fn_text_emb_pos      = gf("tts_text_embed_pos_f32");
    eng->fn_embeds_pos        = gf("tts_embeds_pos_f32");
    eng->fn_fine_emb_pos      = gf("tts_fine_embed_sum_pos_f32");
    eng->fn_cb_emb            = gf("tts_codebook_embed_sum_f32");
    eng->fn_take_last         = gf("tts_take_last_f16");
    eng->fn_mark_prompt       = gf("tts_mark_prompt");
    eng->fn_choose            = gf("tts_choose_token");
    eng->fn_tops              = gf("tts_group_tops");
    eng->fn_choose_few        = gf("tts_choose_among_few");
    eng->fn_cb_argmax         = gf("tts_multi_codebook_argmax_f32");
    eng->fn_cb_argmax_step    = gf("tts_multi_codebook_argmax_step_f32");
    eng->fn_cb_scatter_hist   = gf("tts_multi_codebook_scatter_hist_i32");
    eng->fn_slice_logits_f32  = gf("tts_slice_logits_f32");
    eng->fn_slice_logits_f16  = gf("tts_slice_logits_f16");
    eng->fn_set_step          = gf("tts_set_step_i32");
    eng->fn_inc_step          = gf("tts_inc_step_i32");

    if (!eng->fn_norm || !eng->fn_qkv_rope || !eng->fn_qkv_rope_pos || !eng->fn_gqa_mask ||
        !eng->fn_res_norm || !eng->fn_ffn_act || !eng->fn_sample || !eng->fn_text_emb ||
        !eng->fn_text_emb_pos || !eng->fn_embeds_pos || !eng->fn_fine_emb_pos ||
        !eng->fn_mark_prompt || !eng->fn_choose || !eng->fn_tops || !eng->fn_choose_few) {
        g_last_error = "Missing required CUDA kernel in tf_llm_tts_cuda";
        tf_llm_tts_destroy(eng);
        return nullptr;
    }

    const auto& c = eng->cfg;
    auto off_if = [eng](int on, const std::string& k) { return on ? eng->off(k) : eng->off_opt(k); };
    eng->text_emb      = off_if(c.arch_mode != 2, "text_emb");
    eng->pos_emb       = off_if(c.has_pos_emb, "pos_emb");
    eng->codec_emb     = off_if(c.arch_mode == 0 || c.arch_mode == 2, "codec_emb");
    eng->final_ln_w    = eng->off("final_ln.w");
    eng->final_ln_b    = off_if(c.has_ln_bias, "final_ln.b");
    eng->codec_heads_w = eng->off("codec_heads.w");
    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        auto& lo = eng->layers[i];
        lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = off_if(c.has_ln_bias, p + "ln1.b");
        lo.qkv_w = eng->off(p + "qkv.w"); lo.qkv_b = off_if(c.has_qkv_bias, p + "qkv.b");
        lo.q_nw  = off_if(c.has_qk_norm, p + "q_nw");
        lo.k_nw  = off_if(c.has_qk_norm, p + "k_nw");
        lo.out_w = eng->off(p + "out.w"); lo.out_b = off_if(c.has_out_bias, p + "out.b");
        lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = off_if(c.has_ln_bias, p + "ln2.b");
        lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = off_if(c.has_mlp_bias, p + "fc1.b");
        lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = off_if(c.has_mlp_bias, p + "fc2.b");
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_llm_tts_destroy(eng);
        return nullptr;
    }
    if (c.arch_mode == 1) {
        if (!LlmTtsCudaEngine::alloc_dev(&eng->d_state, sizeof(TtsState))) g_last_error = "llm_tts cudaMalloc OOM (state)";
        if (!eng->d_state || !eng->prepare_steps(src) || !eng->prepare_qwen(src)) {
            tf_llm_tts_destroy(eng);
            return nullptr;
        }
    }
    return (void*)eng;
}

int tf_llm_tts_generate(void* h, const int* prompt_ids, int B, int S_prompt, int max_new_steps,
                        int* out_codes, float* out_first_logits, double* ms) {
    if (!h || !prompt_ids || !out_codes) return -1;
    TFCUDA_GUARD_CALL(static_cast<LlmTtsCudaEngine*>(h), g_last_error, -1)
    return static_cast<LlmTtsCudaEngine*>(h)->generate_codes_ex(
        prompt_ids, nullptr, B, S_prompt, max_new_steps, 0.0f, 1, 1.0f, 0u, out_codes, out_first_logits, ms);
}

int tf_llm_tts_generate_ex(void* h, const int* prompt_ids, const int* attn_mask,
                           int B, int S_prompt, int max_new_steps,
                           float temperature, int top_k, float top_p, uint32_t seed,
                           int* out_codes, float* out_first_logits, double* ms) {
    if (!h || !prompt_ids || !out_codes) return -1;
    TFCUDA_GUARD_CALL(static_cast<LlmTtsCudaEngine*>(h), g_last_error, -1)
    return static_cast<LlmTtsCudaEngine*>(h)->generate_codes_ex(
        prompt_ids, attn_mask, B, S_prompt, max_new_steps, temperature, top_k, top_p, seed, out_codes, out_first_logits, ms);
}

int tf_llm_tts_forward_device_typed(
    void* h, const void* d_ids, int ids_bytes, const void* d_embeds, int embeds_is_f16,
    const void* d_mask, const void* d_pos_ids,
    int B, int S, int head_idx, int fine_active_k,
    void* out_logits_dev, int out_is_f16,
    void* caller_stream, double* ms)
{
    if (!h || !out_logits_dev) return -1;
    TFCUDA_GUARD_CALL(static_cast<LlmTtsCudaEngine*>(h), g_last_error, -1)
    return static_cast<LlmTtsCudaEngine*>(h)->forward_device(
        d_ids, ids_bytes, d_embeds, embeds_is_f16, d_mask, d_pos_ids,
        B, S, head_idx, fine_active_k, out_logits_dev, out_is_f16,
        static_cast<cudaStream_t>(caller_stream), ms);
}

int tf_llm_tts_forward_device(
    void* h, const void* d_ids, const void* d_embeds, int embeds_is_f16,
    const void* d_mask, const void* d_pos_ids,
    int B, int S, int head_idx, int fine_active_k,
    void* out_logits_dev, int out_is_f16,
    void* caller_stream, double* ms)
{
    return tf_llm_tts_forward_device_typed(
        h, d_ids, 4, d_embeds, embeds_is_f16, d_mask, d_pos_ids,
        B, S, head_idx, fine_active_k, out_logits_dev, out_is_f16,
        caller_stream, ms);
}

int tf_llm_tts_generate_causal(void* h, const TtsRequest* request, int* out_steps, double* ms) {
    if (!h || !request) return -1;
    TFCUDA_GUARD_CALL(static_cast<LlmTtsCudaEngine*>(h), g_last_error, -1)
    return static_cast<LlmTtsCudaEngine*>(h)->generate_causal(*request, out_steps, ms);
}

// How many times this engine launched a persistent kernel.
int tf_llm_tts_step_launches(void* h) { return h ? static_cast<LlmTtsCudaEngine*>(h)->step_launches : -1; }

int tf_llm_tts_choose(void* h, const TtsRequest* request, const void* logits, int V, int step) {
    if (!h || !request || !logits) return -1;
    TFCUDA_GUARD_CALL(static_cast<LlmTtsCudaEngine*>(h), g_last_error, -1)
    return static_cast<LlmTtsCudaEngine*>(h)->choose_once(*request, logits, V, step);
}

int tf_llm_tts_sample_logits(
    void* h, const float* logits_host, int B, int V,
    float temperature, int top_k, float top_p, uint32_t seed,
    int* out_ids_host)
{
    if (!h || !logits_host || !out_ids_host) return -1;
    TFCUDA_GUARD_CALL(static_cast<LlmTtsCudaEngine*>(h), g_last_error, -1)
    return static_cast<LlmTtsCudaEngine*>(h)->sample_logits_host(
        logits_host, B, V, temperature, top_k, top_p, seed, out_ids_host);
}

} // extern "C"
