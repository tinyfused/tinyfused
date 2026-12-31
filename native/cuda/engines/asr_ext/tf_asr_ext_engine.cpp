// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Extended ASR Engine (tf_asr_ext_engine.cpp)
// Covers Package (8):
//   - mode 0 (CONFORMER_CTC): FastConformer (Parakeet CTC / Unified, Cohere 2.0 arbitrary dims)
//   - mode 1 (VOXTRAL): Whisper-style Audio Encoder -> Frame-Stacking GELU Projector -> Mistral GQA RoPE Decoder
//   - mode 2 (HF_WHISPER): Real Hugging Face WhisperEncoder / WhisperModel / WhisperForConditionalGeneration /
//       WhisperForAudioClassification with W4 decoder_attention_mask, cached cross-KV, and CUDA-graphed GPU greedy decode!

#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"

#include <algorithm>
#include <array>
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

struct AsrConv1dParams { int B, T_in, T_out, C_in, C_out, K, stride, pad, groups, has_bias, act_type; };
struct AsrGluParams    { int M, D; };
struct AsrStackParams  { int B, T_in, T_out, D_in, k; };
struct AsrResAddParams { int M, D; float scale; int has_bias; };
struct AsrCtcParams    { int B, T, V; };
struct AsrCrossAttnParams { int B, S_q, T_enc, H, Dh; float scale; };
struct AsrCrossAttnSplitParams { int B, S_q, T_enc, H, splits; float scale; };
struct AsrWhisperGreedyParams { int B, V, prompt_len, max_total, eos_id, pad_id; };
struct AsrWhisperTimes { int first, latest; };
constexpr size_t ASR_TIME_STATE_BYTES = 8, ASR_TIME_RULE_BYTES = 16;
constexpr int ASR_BEAMS = 5, ASR_BEAM_KEEP = 2 * ASR_BEAMS, ASR_BEAM_POSITIONS = 448, ASR_TOPK_MAX_V = (1024 / ASR_BEAM_KEEP) * 512;
struct AsrBeamParams { int B, beams, V, prompt_len, max_total, eos_id; };
struct AsrBeamState { float score[ASR_BEAMS], kept[ASR_BEAMS]; int last[ASR_BEAMS], token[ASR_BEAMS], from[ASR_BEAMS]; };
constexpr int ASR_DRAFTS = 7, ASR_CHECKS = ASR_DRAFTS + 1;
struct AsrDraftProduct {
    const void *X, *W, *step, *bias; void* Y;
    const void *ln_w, *ln_b; void *normed, *arrived;
    int M, N, K; float eps;
};
enum { ASR_TO_F32, ASR_TO_GELU, ASR_ADD_NORM, ASR_BEST, ASR_LOGITS_F16, ASR_LOGITS_F32, ASR_NO_HEAD };
struct AsrPassProduct {
    const void *X, *W, *bias; void* Y;
    const void *ln_w, *ln_b; void *normed, *arrived; const void* suppress;
    int N, K, out, keep; float eps;
};

constexpr int MODE_CONFORMER_CTC = 0;
constexpr int MODE_VOXTRAL       = 1;
constexpr int MODE_HF_WHISPER    = 2;

static inline uint32_t clamp_gy(int64_t g) {
    if (g < 1) return 1u;
    if (g > 65535) return 65535u;
    return static_cast<uint32_t>(g);
}

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static inline bool alloc_dev(void*& p, size_t bytes, std::string& err) {
    p = nullptr;
    size_t sz = std::max<size_t>(bytes, 256);
    cudaError_t ce = cudaMalloc(&p, sz);
    if (ce != cudaSuccess) {
        p = nullptr;
        cudaGetLastError();  // or the next call of the program finds this error and takes it for its own
        err = "cudaMalloc(" + std::to_string(sz) + " bytes) failed: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

struct AsrExtConfig {
    int mode = MODE_CONFORMER_CTC;
    int n_mels = 128;
    // Audio Encoder
    int enc_d = 512;
    int enc_layers = 6;
    int enc_heads = 8;
    int enc_head_dim = 64;
    int enc_mlp_dim = 2048;
    int conv_kernel = 9;
    int enc_max_pos = 1500;
    int enc_has_pos = 0;
    float ln_eps = 1e-5f;
    // CTC head (mode 0)
    int vocab_size = 1025;
    int vocab_size_pad = 1032;
    // Voxtral (mode 1) / Whisper Decoder (mode 2)
    int stack_k = 4;
    int has_decoder = 0;
    int has_lm_head = 0;
    int has_cls_head = 0;
    int cls_proj_dim = 256;
    int num_labels = 0;
    int num_labels_pad = 0;
    int scale_embedding = 0;
    int dec_d = 1024;
    int dec_layers = 4;
    int dec_heads = 8;
    int dec_kv_heads = 4;
    int dec_head_dim = 128;
    int dec_mlp_dim = 2816;
    int dec_max_pos = 448;
    float dec_rope_theta = 1000000.0f;
    float dec_rms_eps = 1e-5f;
    int dec_vocab_size = 32768;
    int dec_vocab_pad = 32768;
    int eos_token_id = 2;
    int pad_token_id = 2;
};

struct ConformerLayerOffs {
    uint64_t ff1_ln_w = 0, ff1_ln_b = 0, ff1_w1 = 0, ff1_b1 = 0, ff1_w2 = 0, ff1_b2 = 0;
    uint64_t attn_ln_w = 0, attn_ln_b = 0, qkv_w = 0, qkv_b = 0, out_w = 0, out_b = 0;
    uint64_t conv_ln_w = 0, conv_ln_b = 0, pw1_w = 0, pw1_b = 0, dw_w = 0, dw_b = 0, pw2_w = 0, pw2_b = 0;
    uint64_t ff2_ln_w = 0, ff2_ln_b = 0, ff2_w1 = 0, ff2_b1 = 0, ff2_w2 = 0, ff2_b2 = 0;
    uint64_t final_ln_w = 0, final_ln_b = 0;
};

struct DecLayerOffs {
    uint64_t ln1_w = 0, qkv_w = 0, out_w = 0;
    uint64_t ln2_w = 0, fc1_w = 0, fc2_w = 0;
};

struct WhisperDecLayerOffs {
    uint64_t self_ln_w = 0, self_ln_b = 0, self_qkv_w = 0, self_qkv_b = 0, self_out_w = 0, self_out_b = 0;
    uint64_t cross_ln_w = 0, cross_ln_b = 0, cross_q_w = 0, cross_q_b = 0;
    uint64_t cross_kv_w = 0, cross_kv_b = 0, cross_out_w = 0, cross_out_b = 0;
    uint64_t ffn_ln_w = 0, ffn_ln_b = 0, fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
};

static thread_local std::string g_last_error;

static bool parse_asr_json(
    const std::string& path, AsrExtConfig& c,
    std::unordered_map<std::string, uint64_t>& offsets, std::string& err)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(path, root, err) || root.type != tfcuda::JsonVal::J_OBJ) return false;
    const auto* cfg = root.get("config");
    const auto* t = root.get("tensors");
    if (!cfg || !t) { err = "Missing config/tensors"; return false; }
    c.mode           = cfg->get_int("mode", 0);
    c.n_mels         = cfg->get_int("n_mels", 128);
    c.enc_d          = cfg->get_int("enc_d", 512);
    c.enc_layers     = cfg->get_int("enc_layers", 6);
    c.enc_heads      = cfg->get_int("enc_heads", 8);
    c.enc_head_dim   = cfg->get_int("enc_head_dim", c.enc_d / std::max(c.enc_heads, 1));
    c.enc_mlp_dim    = cfg->get_int("enc_mlp_dim", c.enc_d * 4);
    c.conv_kernel    = cfg->get_int("conv_kernel", 9);
    c.enc_max_pos    = cfg->get_int("enc_max_pos", 1500);
    c.enc_has_pos    = cfg->get_int("enc_has_pos", 0);
    c.ln_eps         = cfg->get_float("ln_eps", 1e-5f);
    c.vocab_size     = cfg->get_int("vocab_size", 1025);
    c.vocab_size_pad = cfg->get_int("vocab_size_pad", c.vocab_size);
    c.stack_k        = cfg->get_int("stack_k", 4);
    c.has_decoder    = cfg->get_int("has_decoder", c.mode == MODE_VOXTRAL ? 1 : 0);
    c.has_lm_head    = cfg->get_int("has_lm_head", c.mode == MODE_VOXTRAL ? 1 : 0);
    c.has_cls_head   = cfg->get_int("has_cls_head", 0);
    c.cls_proj_dim   = cfg->get_int("cls_proj_dim", 256);
    c.num_labels     = cfg->get_int("num_labels", 0);
    c.num_labels_pad = cfg->get_int("num_labels_pad", c.num_labels);
    c.scale_embedding = cfg->get_int("scale_embedding", 0);
    c.dec_d          = cfg->get_int("dec_d", c.enc_d);
    c.dec_layers     = cfg->get_int("dec_layers", 4);
    c.dec_heads      = cfg->get_int("dec_heads", 8);
    c.dec_kv_heads   = cfg->get_int("dec_kv_heads", c.dec_heads);
    c.dec_head_dim   = cfg->get_int("dec_head_dim", c.dec_d / std::max(c.dec_heads, 1));
    c.dec_mlp_dim    = cfg->get_int("dec_mlp_dim", c.dec_d * 4);
    c.dec_max_pos    = cfg->get_int("dec_max_pos", 448);
    c.dec_rope_theta = cfg->get_float("dec_rope_theta", 1000000.0f);
    c.dec_rms_eps    = cfg->get_float("dec_rms_eps", 1e-5f);
    c.dec_vocab_size = cfg->get_int("dec_vocab_size", 32768);
    c.dec_vocab_pad  = cfg->get_int("dec_vocab_pad", c.dec_vocab_size);
    c.eos_token_id   = cfg->get_int("eos_token_id", 2);
    c.pad_token_id   = cfg->get_int("pad_token_id", c.eos_token_id);

    if ((c.mode != MODE_CONFORMER_CTC && c.mode != MODE_VOXTRAL && c.mode != MODE_HF_WHISPER) ||
        c.n_mels <= 0 || c.enc_d <= 0 || (c.enc_d & 3) != 0 ||
        c.enc_layers <= 0 || c.enc_heads <= 0 || c.enc_head_dim <= 0 ||
        c.enc_heads * c.enc_head_dim != c.enc_d || c.enc_mlp_dim <= 0 || (c.enc_mlp_dim & 3) != 0) {
        err = "Unsupported asr_ext encoder config geometry";
        return false;
    }
    if ((c.mode == MODE_VOXTRAL || (c.mode == MODE_HF_WHISPER && c.has_decoder)) &&
        (c.dec_d <= 0 || (c.dec_d & 3) != 0 || c.dec_layers <= 0 || c.dec_heads <= 0 ||
         c.dec_head_dim <= 0 || c.dec_mlp_dim <= 0 || (c.dec_mlp_dim & 3) != 0)) {
        err = "Unsupported asr_ext decoder config geometry";
        return false;
    }
    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    return true;
}

struct AsrExtCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    AsrExtConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    bool lt_failed = false;

    // Weight offsets
    uint64_t stem1_w = 0, stem1_b = 0, stem2_w = 0, stem2_b = 0, enc_pos = 0;
    uint64_t enc_ln_w = 0, enc_ln_b = 0;
    uint64_t ctc_w = 0, ctc_b = 0;
    uint64_t proj1_w = 0, proj1_b = 0, proj2_w = 0, proj2_b = 0;
    uint64_t dec_tok_emb = 0, dec_pos_emb = 0;
    uint64_t dec_final_ln = 0, dec_final_ln_b = 0, dec_lm_w = 0;
    uint64_t cls_proj_w = 0, cls_proj_b = 0, cls_head_w = 0, cls_head_b = 0;
    std::vector<ConformerLayerOffs> enc_layers;
    std::vector<DecLayerOffs> dec_layers;
    std::vector<WhisperDecLayerOffs> wdec_layers;

    // Kernels
    CUfunction fn_norm = nullptr, fn_qkv_rope = nullptr, fn_qkv_rope_step = nullptr;
    CUfunction fn_gqa_attn = nullptr, fn_gqa_decode = nullptr;
    CUfunction fn_gemv_f16 = nullptr, fn_gemv_f32 = nullptr;
    CUfunction fn_fa2_hd64 = nullptr, fn_fa2_hd128 = nullptr;
    CUfunction fn_qkv_attn = nullptr, fn_bias_gelu = nullptr, fn_shifted_norm = nullptr;
    CUfunction fn_res_norm = nullptr, fn_ffn_act = nullptr, fn_sample = nullptr;
    CUfunction fn_conv1d = nullptr, fn_pack_c1d = nullptr, fn_im2col1d_v4 = nullptr;
    CUfunction fn_dwconv1d_v4 = nullptr, fn_bias_act_v4 = nullptr, fn_scale_f32 = nullptr;
    CUfunction fn_glu = nullptr, fn_scaled_res = nullptr;
    CUfunction fn_stack = nullptr, fn_add_pos = nullptr, fn_ctc_argmax = nullptr;
    CUfunction fn_f32_to_f16 = nullptr, fn_f16_to_f32 = nullptr;
    CUfunction fn_slice_bias = nullptr, fn_slice_bias_f16 = nullptr, fn_tok_embed = nullptr;
    // Mode 2 (HF_WHISPER) kernels
    CUfunction fn_ncl_to_ntc_f32 = nullptr, fn_ncl_to_ntc_f16 = nullptr, fn_gelu_inplace_f16 = nullptr;
    CUfunction fn_wdec_embed = nullptr, fn_causal_mask_attn = nullptr;
    CUfunction fn_cross_kv_scatter = nullptr, fn_cross_attn = nullptr, fn_mean_pool = nullptr;
    CUfunction fn_cross_attn_splitk = nullptr, fn_cross_attn_reduce = nullptr;
    CUfunction fn_greedy_init = nullptr;
    CUfunction fn_gather_last_tok = nullptr;
    // Choices that depend on the card. -1 lets the engine decide; the environment can force one to compare them.
    static int env_choice(const char* name) { const char* v = std::getenv(name); return v && *v ? std::atoi(v) : -1; }
    const int env_fused_step = env_choice("TF_ASR_EXT_FUSED_STEP");   // 0: the separate kernels in every decoder step
    const int env_norm_inside = env_choice("TF_ASR_EXT_NORM_INSIDE"); // 0: a separate LayerNorm also for one row
    const int env_stream_kv = env_choice("TF_ASR_EXT_STREAM_KV");     // 0 or 1: evict-first loads of the cross-attention cache
    const int env_greedy_head = env_choice("TF_ASR_EXT_GREEDY_HEAD"); // 0: output head and token choice in separate kernels
    const int env_attn_rows = env_choice("TF_ASR_EXT_ATTN_ROWS");     // 64 or 128 query rows per block of the encoder attention
    const int env_fp16_delta = env_choice("TF_ASR_EXT_FP16_DELTA");   // 0: encoder products add to the FP32 residual themselves
    const int env_pool_head = env_choice("TF_ASR_EXT_POOL_HEAD");     // 0: the classifier head as pool, product and bias kernels
    const int env_step_ahead = env_choice("TF_ASR_EXT_STEP_AHEAD");   // 0: wait for the device at every fourth step
    const int env_graph_parts = env_choice("TF_ASR_EXT_GRAPH_PARTS"); // 1 or 2: the encoder in one graph, or the stem apart
    const int env_drafts = env_choice("TF_ASR_EXT_DRAFTS");           // 0 or 1: one token per pass of the decoder, or drafts that it checks
    CUfunction fn_res_norm_w1 = nullptr, fn_pool_rows = nullptr, fn_pool_head = nullptr;
    CUfunction fn_dec_ln_q = nullptr, fn_dec_ln_qkv = nullptr, fn_dec_ln_fc1 = nullptr, fn_dec_attn = nullptr;
    CUfunction fn_greedy_head = nullptr, fn_greedy_scan = nullptr, fn_time_rules = nullptr, fn_greedy_commit = nullptr;
    CUfunction fn_beam_self_attn = nullptr, fn_beam_cross_attn = nullptr, fn_beam_topk = nullptr, fn_beam_commit = nullptr;
    CUfunction fn_pack4 = nullptr, fn_cross_kv_scatter4 = nullptr, fn_draft_embed = nullptr, fn_draft_self_attn = nullptr, fn_draft_cross_attn = nullptr;
    CUfunction fn_draft_f16 = nullptr, fn_draft_gelu = nullptr, fn_draft_add = nullptr, fn_draft_head = nullptr, fn_draft_begin = nullptr;
    CUfunction fn_draft_commit = nullptr, fn_pass_embed = nullptr, fn_pass_product = nullptr, fn_pass_rows = nullptr;
    CUfunction fn_pass_self_attn_f32 = nullptr, fn_pass_self_attn_f16 = nullptr, fn_pass_cross_attn_f32 = nullptr, fn_pass_cross_attn_f16 = nullptr;

    // Pre-packed weights & FP16 bias cache
    void *d_stem1_w16 = nullptr, *d_stem2_w16 = nullptr;
    std::vector<void*> d_half_ff1_b2, d_half_ff2_b2;
    bool f16_biases_ready = false;
    void* d_enc_shift = nullptr;
    std::vector<void*> d_enc_ff2_b1_16;
    std::vector<void*> d_wdec_fc1_b_16;
    std::vector<void*> d_wdec_self_qkv_b_16;
    std::vector<void*> d_wdec_cross_kv_b_16;
    std::vector<void*> d_wdec_cross_q_b_16;
    std::unordered_map<uint64_t, bool> epi_ok_cache;

    // The 4-bit copy of the Whisper decoder that drafts tokens: the six matrices of each layer in the order of a step, and the head
    struct Packed4 { void *w = nullptr, *step = nullptr; };
    std::vector<std::array<Packed4, 6>> draft_layers;
    Packed4 draft_head;
    bool drafts_asked = false, drafts_ready = false;
    int draft_rounds = 0;  // checks of drafts in the last search, 0 after one with a single token per pass

    // Graph & stream events
    std::unordered_set<uint64_t> warmed_graphs;
    tfcuda::LeanGemm lean;  // the products of the encoder layers where lean_encoder() holds
    bool lean_asked = false, lean_ready = false;
    cudaEvent_t ev_caller = nullptr, ev_done = nullptr, ev_step[2] = {};

    // Workspace buffers (N2: every cudaMalloc checked; cap_* advances ONLY on full success)
    int cap_B = 0, cap_T_in = 0, cap_S_dec = 0;
    size_t cap_mlp_in_bytes = 0;
    void *d_mel = nullptr, *d_col = nullptr, *d_stem_a = nullptr, *d_res = nullptr, *d_xnorm = nullptr, *d_delta = nullptr;
    void *d_qkv = nullptr, *d_attn = nullptr, *d_mlp_in = nullptr, *d_mlp_out = nullptr;
    void *d_conv_glu = nullptr, *d_conv_dw = nullptr;
    void *d_enc_k = nullptr, *d_enc_v = nullptr, *d_enc_out_f16 = nullptr;
    void *d_dec_k = nullptr, *d_dec_v = nullptr, *d_dec_ids = nullptr, *d_dec_mask = nullptr;
    void *d_cross_k = nullptr, *d_cross_v = nullptr;
    void *d_out_pad = nullptr, *d_out = nullptr, *d_argmax = nullptr;
    // GPU-side greedy buffers
    void *d_prompt_ids = nullptr, *d_out_ids = nullptr, *d_cur_tok = nullptr, *d_finished = nullptr;
    void *d_step = nullptr, *d_all_done = nullptr, *d_done_len = nullptr;
    void *d_suppress = nullptr, *d_begin_suppress = nullptr;
    void *d_last_tok = nullptr, *d_best = nullptr, *d_arrived = nullptr;
    // Beam search: scores of each window, which beam's row holds each position, the chosen tokens, and the ten candidates of each row
    void *d_beam_state = nullptr, *d_beam_of = nullptr, *d_history = nullptr, *d_cand_score = nullptr, *d_cand_token = nullptr;
    void *d_divisor = nullptr, *d_beams_arrived = nullptr;
    void *d_time_states = nullptr, *d_time_rules = nullptr; // timestamps: what two steps know of their texts, and what each row may write next
    // Drafts: the cross-attention cache in 4 bits with its steps, and for each window its position, that of the draft, and the drafts
    void *d_cross_k4 = nullptr, *d_cross_v4 = nullptr, *d_cross_ks = nullptr, *d_cross_vs = nullptr;
    void *d_pos = nullptr, *d_at = nullptr, *d_draft = nullptr, *d_rounds = nullptr, *d_drafts_arrived = nullptr;
    bool cap_drafts = false;
    int cap_beams = 1; // rows of a decoder step per window that the buffers have room for
    int cap_logits = 0; // rows over the whole vocabulary, see ensure_buffers
    int *h_poll_done = nullptr; // four ints of pinned host memory where the greedy steps leave their notes

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        lt_failed |= !tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    void gemm(const void* A, const void* B, void* C, int M, int N, int K, bool out_f32,
              float alpha = 1.0f, float beta = 0.0f, const void* bias = nullptr) {
        if (M <= 4 && alpha == 1.0f && (beta == 0.0f || beta == 1.0f) &&
            ((out_f32 && fn_gemv_f32) || (!out_f32 && fn_gemv_f16))) {
            int has_beta = (beta == 1.0f) ? 1 : 0;
            int act = 0;
            void* args[] = { &A, &B, &bias, &C, &M, &N, &K, &has_beta, &act };
            launch(out_f32 ? fn_gemv_f32 : fn_gemv_f16, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, args);
            return;
        }
        int M_pad = (M > 4) ? (((M + 7) / 8) * 8) : M;
        if (bias && out_f32) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                             CUDA_R_32F, C, alpha, beta, CUBLASLT_EPILOGUE_BIAS, bias, CUDA_R_32F);
        } else {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, N, K, CUDA_R_16F, A, CUDA_R_16F, B,
                                             out_f32 ? CUDA_R_32F : CUDA_R_16F, C, alpha, beta);
        }
    }

    static uint64_t epi_key(int M, int N, int K, cublasLtEpilogue_t epi) {
        uint64_t h = (uint64_t)epi * 14695981039346656037ULL;
        h = (h ^ (uint64_t)M) * 1099511628211ULL;
        h = (h ^ (uint64_t)N) * 1099511628211ULL;
        h = (h ^ (uint64_t)K) * 1099511628211ULL;
        return h;
    }

    bool supports_epi(int M, int N, int K, cublasLtEpilogue_t epi) {
        uint64_t k = epi_key(M, N, K, epi);
        auto it = epi_ok_cache.find(k);
        if (it != epi_ok_cache.end()) return it->second;
        bool ok = tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, N, K, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, epi);
        epi_ok_cache[k] = ok;
        return ok;
    }

    void ensure_f16_biases() {
        if (f16_biases_ready || cfg.mode != MODE_HF_WHISPER) return;
        f16_biases_ready = true;
        d_enc_ff2_b1_16.resize((size_t)cfg.enc_layers, nullptr);
        for (int l = 0; l < cfg.enc_layers; ++l) {
            d_enc_ff2_b1_16[l] = tfcuda::half_copy(ctx, wptr(enc_layers[l].ff2_b1), (size_t)cfg.enc_mlp_dim);
        }
        if (cfg.has_decoder) {
            d_wdec_fc1_b_16.resize((size_t)cfg.dec_layers, nullptr);
            d_wdec_self_qkv_b_16.resize((size_t)cfg.dec_layers, nullptr);
            d_wdec_cross_kv_b_16.resize((size_t)cfg.dec_layers, nullptr);
            d_wdec_cross_q_b_16.resize((size_t)cfg.dec_layers, nullptr);
            for (int l = 0; l < cfg.dec_layers; ++l) {
                d_wdec_fc1_b_16[l] = tfcuda::half_copy(ctx, wptr(wdec_layers[l].fc1_b), (size_t)cfg.dec_mlp_dim);
                d_wdec_self_qkv_b_16[l] = tfcuda::half_copy(ctx, wptr(wdec_layers[l].self_qkv_b), (size_t)(3 * cfg.dec_d));
                d_wdec_cross_kv_b_16[l] = tfcuda::half_copy(ctx, wptr(wdec_layers[l].cross_kv_b), (size_t)(2 * cfg.dec_d));
                d_wdec_cross_q_b_16[l] = tfcuda::half_copy(ctx, wptr(wdec_layers[l].cross_q_b), (size_t)cfg.dec_d);
            }
        }
    }

    void prewarm_whisper_epi(int M_enc, int M_dec) {
        if (ensure_encoder_shifts()) prepare_lean();
        ensure_f16_biases();
        int M_enc_pad = ((M_enc + 7) / 8) * 8;
        if (M_enc > 4) supports_epi(M_enc_pad, cfg.enc_mlp_dim, cfg.enc_d, CUBLASLT_EPILOGUE_BIAS);
        if (cfg.has_decoder) {
            if (M_enc > 4) supports_epi(M_enc_pad, 2 * cfg.dec_d, cfg.enc_d, CUBLASLT_EPILOGUE_BIAS);
            if (M_dec > 4) {
                int M_dec_pad = ((M_dec + 7) / 8) * 8;
                supports_epi(M_dec_pad, 3 * cfg.dec_d, cfg.dec_d, CUBLASLT_EPILOGUE_BIAS);
                supports_epi(M_dec_pad, cfg.dec_d, cfg.dec_d, CUBLASLT_EPILOGUE_BIAS);
                supports_epi(M_dec_pad, cfg.dec_mlp_dim, cfg.dec_d, CUBLASLT_EPILOGUE_BIAS);
            }
        }
    }

    void launch_attn(const void* qkv, const void* k, const void* v, void* out, ClmAttnParams& ap,
                     const int* d_step_ptr = nullptr) {
        CUfunction fa = nullptr;
        if (!d_step_ptr && ap.window == 0 && ap.softcap == 0.0f && ap.S_q >= 8) {
            if (ap.Dh == 64) fa = fn_fa2_hd64;
            else if (ap.Dh == 128) fa = fn_fa2_hd128;
        }
        if (fa) {
            void* args[] = { &qkv, &k, &v, &out, &ap };
            launch(fa, (uint32_t)((ap.S_q + 63) / 64), (uint32_t)ap.H, (uint32_t)ap.B, 128, 1, 1, args);
        } else if (fn_gqa_decode) {
            void* args[] = { &qkv, &k, &v, &out, &d_step_ptr, &ap };
            launch(fn_gqa_decode, (uint32_t)ap.S_q, (uint32_t)ap.H, (uint32_t)ap.B, 128, 1, 1, args);
        } else {
            void* args[] = { &qkv, &k, &v, &out, &ap };
            launch(fn_gqa_attn, (uint32_t)ap.S_q, (uint32_t)ap.H, (uint32_t)ap.B, 32, 1, 1, args);
        }
    }

    void free_workspace() {
        free_dev(d_mel); free_dev(d_col); free_dev(d_stem_a); free_dev(d_res); free_dev(d_xnorm); free_dev(d_delta);
        free_dev(d_qkv); free_dev(d_attn); free_dev(d_mlp_in); free_dev(d_mlp_out);
        free_dev(d_conv_glu); free_dev(d_conv_dw);
        free_dev(d_enc_k); free_dev(d_enc_v); free_dev(d_enc_out_f16);
        free_dev(d_dec_k); free_dev(d_dec_v); free_dev(d_dec_ids); free_dev(d_dec_mask);
        free_dev(d_cross_k); free_dev(d_cross_v);
        free_dev(d_out_pad); free_dev(d_out); free_dev(d_argmax);
        free_dev(d_prompt_ids); free_dev(d_out_ids); free_dev(d_cur_tok); free_dev(d_finished);
        free_dev(d_step); free_dev(d_all_done); free_dev(d_done_len);
        free_dev(d_suppress); free_dev(d_begin_suppress); free_dev(d_last_tok);
        free_dev(d_best); free_dev(d_arrived);
        free_dev(d_beam_state); free_dev(d_beam_of); free_dev(d_history); free_dev(d_cand_score); free_dev(d_cand_token);
        free_dev(d_divisor); free_dev(d_beams_arrived); free_dev(d_time_states); free_dev(d_time_rules);
        free_dev(d_cross_k4); free_dev(d_cross_v4); free_dev(d_cross_ks); free_dev(d_cross_vs);
        free_dev(d_pos); free_dev(d_at); free_dev(d_draft); free_dev(d_rounds); free_dev(d_drafts_arrived);
        cap_B = 0; cap_T_in = 0; cap_S_dec = 0; cap_beams = 1; cap_logits = 0; cap_mlp_in_bytes = 0; cap_drafts = false;
    }

    // `logits`: rows over the whole vocabulary that a call of Whisper needs at once. A search looks at the last position of
    // each text only. Room for every position of a text would be 186 MB for each window.
    bool ensure_buffers(int B, int T_in, int S_dec, std::string& err, int beams = 1, int logits = 1, bool drafts = false) {
        if (B <= cap_B && T_in <= cap_T_in && S_dec <= cap_S_dec && beams <= cap_beams && logits <= cap_logits && drafts <= cap_drafts) return true;
        const bool room_for_drafts = drafts || cap_drafts;
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
        int nB = std::max(B, cap_B), nT = std::max(T_in, cap_T_in), nSd = std::max(S_dec, std::max(cap_S_dec, 1));
        const int nK = std::max(beams, cap_beams), rows = nB * nK, nL = std::max(logits, cap_logits);
        int nT_enc = (nT + 2 - 3) / 2 + 1;
        int max_D = std::max({cfg.enc_d, cfg.dec_d, cfg.cls_proj_dim});
        int max_M_stem = ((nB * nT + 7) / 8) * 8;
        // LeanGemm works on tiles of 256 rows.
        const int row_tile = lean_encoder() ? tfcuda::LeanGemm::kRows : 8;
        int max_M = (nB * std::max(nT_enc, nSd) + row_tile - 1) / row_tile * row_tile;
        int max_qkv = std::max(3 * cfg.enc_d, (cfg.dec_heads + 2 * cfg.dec_kv_heads) * cfg.dec_head_dim);
        int max_mlp = std::max({2 * cfg.enc_d, cfg.enc_mlp_dim, 2 * cfg.dec_mlp_dim, cfg.stack_k * cfg.enc_d});
        // A CTC model has no decoder: the default decoder vocabulary would make its logits up to 32 times larger.
        int max_V = (cfg.mode == MODE_CONFORMER_CTC)
            ? std::max(cfg.vocab_size_pad, 8)
            : std::max({cfg.vocab_size_pad, cfg.dec_vocab_pad, cfg.num_labels_pad, 8});
        int max_out_M = (cfg.mode == MODE_HF_WHISPER)
            ? (((nL + 7) / 8) * 8)
            : max_M;
        size_t need_col = std::max((size_t)max_M_stem * cfg.n_mels, (size_t)max_M * cfg.enc_d) * 3 * 2;

        free_workspace();
        bool ok = true;
        ok = ok && alloc_dev(d_mel,      (size_t)nB * nT * cfg.n_mels * 4, err);
        ok = ok && alloc_dev(d_col,      need_col, err);
        ok = ok && alloc_dev(d_stem_a,   (size_t)max_M_stem * cfg.enc_d * 4, err);
        ok = ok && alloc_dev(d_res,      (size_t)max_M * max_D * 4, err);
        ok = ok && alloc_dev(d_xnorm,    (size_t)max_M * max_D * 2, err);
        if (cfg.mode == MODE_CONFORMER_CTC) {
            ok = ok && alloc_dev(d_delta,    (size_t)max_M * max_D * 4, err);
            ok = ok && alloc_dev(d_conv_glu, (size_t)nB * nT_enc * cfg.enc_d * 4, err);
            ok = ok && alloc_dev(d_conv_dw,  (size_t)nB * nT_enc * cfg.enc_d * 4, err);
        }
        ok = ok && alloc_dev(d_qkv,      (size_t)max_M * max_qkv * 2, err);
        ok = ok && alloc_dev(d_attn,     (size_t)max_M * max_D * 2, err);
        ok = ok && alloc_dev(d_mlp_in,   (size_t)max_M * max_mlp * 2, err);
        ok = ok && alloc_dev(d_mlp_out,  (size_t)max_M * max_mlp * 2, err);
        ok = ok && alloc_dev(d_enc_k,    (size_t)nB * cfg.enc_heads * nT_enc * cfg.enc_head_dim * 2, err);
        ok = ok && alloc_dev(d_enc_v,    (size_t)nB * cfg.enc_heads * nT_enc * cfg.enc_head_dim * 2, err);
        if (cfg.mode == MODE_VOXTRAL || (cfg.mode == MODE_HF_WHISPER && cfg.has_decoder)) {
            int kv_h = (cfg.mode == MODE_VOXTRAL) ? cfg.dec_kv_heads : cfg.dec_heads;
            size_t kv_sz = (size_t)cfg.dec_layers * rows * kv_h * nSd * cfg.dec_head_dim * 2;
            ok = ok && alloc_dev(d_dec_k, kv_sz, err);
            ok = ok && alloc_dev(d_dec_v, kv_sz, err);
            ok = ok && alloc_dev(d_dec_ids, (size_t)nB * nSd * sizeof(int), err);
            ok = ok && alloc_dev(d_dec_mask, (size_t)nB * nSd * sizeof(int), err);
        }
        if (cfg.mode == MODE_HF_WHISPER && cfg.has_decoder) {
            size_t ckv_sz = (size_t)cfg.dec_layers * nB * cfg.dec_heads * nT_enc * cfg.dec_head_dim * 2;
            ok = ok && alloc_dev(d_enc_out_f16, (size_t)((nB * nT_enc + 7) / 8) * 8 * cfg.enc_d * 2, err);
            ok = ok && alloc_dev(d_cross_k, ckv_sz, err);
            ok = ok && alloc_dev(d_cross_v, ckv_sz, err);
            ok = ok && alloc_dev(d_prompt_ids, (size_t)nB * nSd * sizeof(int), err);
            ok = ok && alloc_dev(d_out_ids, (size_t)nB * nSd * sizeof(int), err);
            ok = ok && alloc_dev(d_cur_tok, (size_t)rows * sizeof(int), err);
            ok = ok && alloc_dev(d_finished, (size_t)rows * sizeof(int), err);
            ok = ok && alloc_dev(d_step, sizeof(int), err);
            ok = ok && alloc_dev(d_all_done, sizeof(int), err);
            ok = ok && alloc_dev(d_done_len, sizeof(int), err);
            ok = ok && alloc_dev(d_suppress, (size_t)std::max(cfg.dec_vocab_size, 1), err);
            ok = ok && alloc_dev(d_begin_suppress, (size_t)std::max(cfg.dec_vocab_size, 1), err);
            ok = ok && alloc_dev(d_best, (size_t)nB * ASR_CHECKS * sizeof(unsigned long long), err);
            ok = ok && alloc_dev(d_arrived, (size_t)std::max(4, rows) * cfg.dec_heads * sizeof(int), err);
            ok = ok && alloc_dev(d_time_states, (size_t)rows * 2 * ASR_TIME_STATE_BYTES, err) && alloc_dev(d_time_rules, (size_t)rows * ASR_TIME_RULE_BYTES, err);
            if (nK > 1) {
                ok = ok && alloc_dev(d_beam_state, (size_t)nB * sizeof(AsrBeamState), err);
                ok = ok && alloc_dev(d_beam_of, (size_t)rows * ASR_BEAM_POSITIONS, err);
                ok = ok && alloc_dev(d_history, (size_t)rows * nSd * sizeof(int), err);
                ok = ok && alloc_dev(d_cand_score, (size_t)rows * ASR_BEAM_KEEP * sizeof(float), err);
                ok = ok && alloc_dev(d_cand_token, (size_t)rows * ASR_BEAM_KEEP * sizeof(int), err);
                ok = ok && alloc_dev(d_divisor, (size_t)(nSd + 1) * sizeof(float), err);
                ok = ok && alloc_dev(d_beams_arrived, sizeof(int), err);
            }
            if (room_for_drafts) {
                const size_t groups = (size_t)cfg.dec_layers * nB * cfg.dec_heads * ((nT_enc + 15) / 16);
                for (void** p : { &d_cross_k4, &d_cross_v4 }) ok = ok && alloc_dev(*p, groups * 512, err);
                for (void** p : { &d_cross_ks, &d_cross_vs }) ok = ok && alloc_dev(*p, groups * 32, err);
            }
            for (void** p : { &d_pos, &d_at, &d_drafts_arrived }) ok = ok && alloc_dev(*p, (size_t)nB * sizeof(int), err);
            ok = ok && alloc_dev(d_draft, (size_t)nB * ASR_CHECKS * sizeof(int), err) && alloc_dev(d_rounds, sizeof(int), err);
            ok = ok && alloc_dev(d_last_tok, (size_t)((nB + 7) / 8) * 8 * cfg.dec_d * 2, err);
        }
        ok = ok && alloc_dev(d_out_pad, (size_t)max_out_M * max_V * 4, err);
        ok = ok && alloc_dev(d_out,     (size_t)max_out_M * max_V * 4, err);
        ok = ok && alloc_dev(d_argmax,  (size_t)max_M * sizeof(int), err);
        if (!ok) {
            free_workspace();
            if (!drafts_ready) return false;
            // The copy of the decoder took memory that this model needs elsewhere. From now on it does without drafts.
            free_drafts();
            return !drafts && ensure_buffers(B, T_in, S_dec, err, beams, logits);
        }
        if (cudaMemsetAsync(d_xnorm, 0, (size_t)max_M * max_D * 2, ctx.stream) != cudaSuccess ||
            cudaMemsetAsync(d_attn, 0, (size_t)max_M * max_D * 2, ctx.stream) != cudaSuccess ||
            cudaMemsetAsync(d_mlp_out, 0, (size_t)max_M * max_mlp * 2, ctx.stream) != cudaSuccess) {
            free_workspace();
            err = "cudaMemsetAsync failed during workspace init";
            return false;
        }
        cap_B = nB; cap_T_in = nT; cap_S_dec = nSd; cap_beams = nK; cap_logits = nL; cap_drafts = room_for_drafts;
        cap_mlp_in_bytes = (size_t)max_M * max_mlp * 2;
        return true;
    }

    int run_audio_encoder(int B, int T_in, bool stem_only = false) {
        int D = cfg.enc_d;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;
        int act_stem = (cfg.mode == MODE_CONFORMER_CTC) ? 0 : 1; // SiLU for Conformer, GELU for Voxtral/Whisper
        int M_in = B * T_in, M_in_pad = ((M_in + 7) / 8) * 8;
        if (d_stem1_w16 && fn_im2col1d_v4 && fn_bias_act_v4 && (cfg.n_mels & 3) == 0 && (D & 3) == 0) {
            int k3 = 3, s1 = 1, p1 = 1, hb = 1;
            int K4 = 3 * (cfg.n_mels >> 2);
            void* ia[] = { &d_mel, &d_col, &B, &T_in, &T_in, &cfg.n_mels, &k3, &s1, &p1 };
            launch(fn_im2col1d_v4, (uint32_t)((K4 + 31) / 32), clamp_gy((M_in + 7) / 8), 1, 32, 8, 1, ia);
            gemm(d_col, d_stem1_w16, d_stem_a, M_in_pad, D, 3 * cfg.n_mels, true);
            const void* b1 = wptr(stem1_b);
            void* ba[] = { &d_stem_a, &b1, &d_stem_a, &M_in, &D, &hb, &act_stem };
            launch(fn_bias_act_v4, (uint32_t)(((D >> 2) + 63) / 64), clamp_gy((M_in + 3) / 4), 1, 64, 4, 1, ba);
        } else {
            const void* w1 = wptr(stem1_w), *b1 = wptr(stem1_b);
            AsrConv1dParams cp { B, T_in, T_in, cfg.n_mels, D, 3, 1, 1, 1, 1, act_stem };
            void* args[] = { &d_mel, &w1, &b1, &d_stem_a, &cp };
            launch(fn_conv1d, (uint32_t)((D + 31) / 32), clamp_gy(((int64_t)B * T_in + 7) / 8), 1, 32, 8, 1, args);
        }
        int T = (T_in + 2 - 3) / 2 + 1;
        int M = B * T;
        int M_pad = ((M + 7) / 8) * 8;
        if (d_stem2_w16 && fn_im2col1d_v4 && fn_bias_act_v4 && (D & 3) == 0) {
            int k3 = 3, s2 = 2, p1 = 1, hb = 1;
            int K4 = 3 * (D >> 2);
            void* ia[] = { &d_stem_a, &d_col, &B, &T_in, &T, &D, &k3, &s2, &p1 };
            launch(fn_im2col1d_v4, (uint32_t)((K4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, ia);
            gemm(d_col, d_stem2_w16, d_res, M_pad, D, 3 * D, true);
            const void* b2 = wptr(stem2_b);
            void* ba[] = { &d_res, &b2, &d_res, &M, &D, &hb, &act_stem };
            launch(fn_bias_act_v4, (uint32_t)(((D >> 2) + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, ba);
        } else {
            const void* w2 = wptr(stem2_w), *b2 = wptr(stem2_b);
            AsrConv1dParams cp { B, T_in, T, D, D, 3, 2, 1, 1, 1, act_stem };
            void* args[] = { &d_stem_a, &w2, &b2, &d_res, &cp };
            launch(fn_conv1d, (uint32_t)((D + 31) / 32), clamp_gy(((int64_t)B * T + 7) / 8), 1, 32, 8, 1, args);
        }
        if (cfg.enc_has_pos) {
            const void* pe = wptr(enc_pos);
            void* args[] = { &d_res, &pe, &B, &T, &D, &cfg.enc_max_pos };
            launch(fn_add_pos, (uint32_t)((D + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }

        if (stem_only) return T;
        if (d_enc_shift) {
            run_encoder_layers(B, T);
            return T;
        }
        for (int l = 0; l < cfg.enc_layers; ++l) {
            const auto& lo = enc_layers[l];
            if (cfg.mode == MODE_CONFORMER_CTC) {
                {
                    const void* lw = wptr(lo.ff1_ln_w), *lb = wptr(lo.ff1_ln_b);
                    int wf32 = 0;
                    ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                    void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                    launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
                gemm(d_xnorm, wptr(lo.ff1_w1), d_mlp_in, M_pad, cfg.enc_mlp_dim, D, false);
                {
                    const void* fb = wptr(lo.ff1_b1);
                    ClmActParams ap { M, cfg.enc_mlp_dim, 0, 0, 1 };
                    void* args[] = { &d_mlp_in, &fb, &d_mlp_out, &ap };
                    launch(fn_ffn_act, (uint32_t)((cfg.enc_mlp_dim / 4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                }
                if ((size_t)l < d_half_ff1_b2.size() && d_half_ff1_b2[l]) {
                    lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, cfg.enc_mlp_dim, CUDA_R_16F, d_mlp_out, CUDA_R_16F, wptr(lo.ff1_w2),
                                                     CUDA_R_32F, d_res, 0.5f, 1.0f, CUBLASLT_EPILOGUE_BIAS, d_half_ff1_b2[l], CUDA_R_32F);
                } else {
                    gemm(d_mlp_out, wptr(lo.ff1_w2), d_delta, M_pad, D, cfg.enc_mlp_dim, true);
                    const void* fb2 = wptr(lo.ff1_b2);
                    AsrResAddParams rp { M, D, 0.5f, 1 };
                    void* args[] = { &d_res, &d_delta, &fb2, &rp };
                    launch(fn_scaled_res, (uint32_t)((D + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                }
            }

            // 2. MHSA
            {
                const void* lw = wptr(lo.attn_ln_w), *lb = wptr(lo.attn_ln_b);
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            gemm(d_xnorm, wptr(lo.qkv_w), d_qkv, M_pad, 3 * D, D, false);
            {
                const void* qb = wptr(lo.qkv_b), *z = nullptr;
                ClmQkvRopeParams rp {
                    B, T, cfg.enc_heads, cfg.enc_heads, cfg.enc_head_dim, T, 0,
                    1, 0, 0, cfg.enc_head_dim, 10000.0f, cfg.ln_eps
                };
                void* args[] = { &d_qkv, &qb, &z, &z, &d_enc_k, &d_enc_v, &rp };
                launch(fn_qkv_rope, (uint32_t)M, (uint32_t)(3 * cfg.enc_heads), 1, 32, 1, 1, args);
            }
            {
                ClmAttnParams ap {
                    B, T, T, cfg.enc_heads, cfg.enc_heads, cfg.enc_head_dim, T, 0,
                    0, 0, 1.0f / std::sqrt((float)cfg.enc_head_dim), 0.0f
                };
                launch_attn(d_qkv, d_enc_k, d_enc_v, d_attn, ap);
            }
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, D, CUDA_R_16F, d_attn, CUDA_R_16F, wptr(lo.out_w),
                                             CUDA_R_32F, d_res, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(lo.out_b), CUDA_R_32F);

            if (cfg.mode == MODE_CONFORMER_CTC) {
                {
                    const void* lw = wptr(lo.conv_ln_w), *lb = wptr(lo.conv_ln_b);
                    int wf32 = 0;
                    ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                    void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                    launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
                }
                gemm(d_xnorm, wptr(lo.pw1_w), d_mlp_in, M_pad, 2 * D, D, false);
                {
                    const void* pb = wptr(lo.pw1_b);
                    int hb = 1;
                    AsrGluParams gp { M, D };
                    void* args[] = { &d_mlp_in, &pb, &d_conv_glu, &hb, &gp };
                    launch(fn_glu, (uint32_t)((D + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
                }
                if (fn_dwconv1d_v4 && (D & 3) == 0) {
                    const void* dw = wptr(lo.dw_w), *db = wptr(lo.dw_b);
                    int pad = cfg.conv_kernel / 2, hb = 1, act0 = 0;
                    int D4 = D >> 2;
                    void* args[] = { &d_conv_glu, &dw, &db, &d_conv_dw, &B, &T, &D, &cfg.conv_kernel, &pad, &hb, &act0 };
                    launch(fn_dwconv1d_v4, (uint32_t)((D4 + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                } else {
                    const void* dw = wptr(lo.dw_w), *db = wptr(lo.dw_b);
                    int pad = cfg.conv_kernel / 2;
                    AsrConv1dParams cp { B, T, T, D, D, cfg.conv_kernel, 1, pad, D, 1, 0 };
                    void* args[] = { &d_conv_glu, &dw, &db, &d_conv_dw, &cp };
                    launch(fn_conv1d, (uint32_t)((D + 31) / 32), clamp_gy((M + 7) / 8), 1, 32, 8, 1, args);
                }
                int n_el = M * D;
                int nt_el = ((n_el & 3) == 0) ? (n_el >> 2) : n_el;
                {
                    void* args[] = { &d_conv_dw, &d_xnorm, &n_el };
                    launch(fn_f32_to_f16, (uint32_t)std::min<int64_t>((nt_el + 255) / 256, 65535), 1, 1, 256, 1, 1, args);
                }
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, D, CUDA_R_16F, d_xnorm, CUDA_R_16F, wptr(lo.pw2_w),
                                                 CUDA_R_32F, d_res, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(lo.pw2_b), CUDA_R_32F);
            }

            // 4. FFN2 (0.5*Swish for Conformer, 1.0*exact-erf-GELU for Voxtral/Whisper)
            {
                const void* lw = wptr(lo.ff2_ln_w), *lb = wptr(lo.ff2_ln_b);
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            if (cfg.mode == MODE_HF_WHISPER && (cfg.enc_mlp_dim & 7) == 0 && fn_gelu_inplace_f16 &&
                l < (int)d_enc_ff2_b1_16.size() && d_enc_ff2_b1_16[l] &&
                supports_epi(M_pad, cfg.enc_mlp_dim, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, cfg.enc_mlp_dim, D, CUDA_R_16F, d_xnorm, CUDA_R_16F, wptr(lo.ff2_w1),
                                                 CUDA_R_16F, d_mlp_out, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, d_enc_ff2_b1_16[l], CUDA_R_16F);
                uint64_t tot8 = ((uint64_t)M * (uint64_t)cfg.enc_mlp_dim) >> 3;
                void* ga[] = { &d_mlp_out, &M, &cfg.enc_mlp_dim };
                launch(fn_gelu_inplace_f16, (uint32_t)std::min<uint64_t>((tot8 + 255) / 256, 65535ULL), 1, 1, 256, 1, 1, ga);
            } else {
                gemm(d_xnorm, wptr(lo.ff2_w1), d_mlp_in, M_pad, cfg.enc_mlp_dim, D, false);
                const void* fb = wptr(lo.ff2_b1);
                ClmActParams ap { M, cfg.enc_mlp_dim, (cfg.mode == MODE_CONFORMER_CTC) ? 0 : 1, 0, 1 };
                void* args[] = { &d_mlp_in, &fb, &d_mlp_out, &ap };
                launch(fn_ffn_act, (uint32_t)((cfg.enc_mlp_dim / 4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
            }
            if (cfg.mode == MODE_CONFORMER_CTC && (size_t)l < d_half_ff2_b2.size() && d_half_ff2_b2[l]) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, cfg.enc_mlp_dim, CUDA_R_16F, d_mlp_out, CUDA_R_16F, wptr(lo.ff2_w2),
                                                 CUDA_R_32F, d_res, 0.5f, 1.0f, CUBLASLT_EPILOGUE_BIAS, d_half_ff2_b2[l], CUDA_R_32F);
            } else if (cfg.mode != MODE_CONFORMER_CTC) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, cfg.enc_mlp_dim, CUDA_R_16F, d_mlp_out, CUDA_R_16F, wptr(lo.ff2_w2),
                                                 CUDA_R_32F, d_res, 1.0f, 1.0f, CUBLASLT_EPILOGUE_BIAS, wptr(lo.ff2_b2), CUDA_R_32F);
            } else {
                gemm(d_mlp_out, wptr(lo.ff2_w2), d_delta, M_pad, D, cfg.enc_mlp_dim, true);
                const void* fb2 = wptr(lo.ff2_b2);
                AsrResAddParams rp { M, D, 0.5f, 1 };
                void* args[] = { &d_res, &d_delta, &fb2, &rp };
                launch(fn_scaled_res, (uint32_t)((D + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
            }

            if (cfg.mode == MODE_CONFORMER_CTC) {
                const void* lw = wptr(lo.final_ln_w), *lb = wptr(lo.final_ln_b);
                int wf32 = 1;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
        }

        if (cfg.mode == MODE_VOXTRAL || cfg.mode == MODE_HF_WHISPER) {
            const void* lw = wptr(enc_ln_w), *lb = wptr(enc_ln_b);
            int wf32 = 1;
            ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
            void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
            launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
        }
        return T;
    }

    // The matrix products of Whisper and Voxtral encoder layers run without their biases, because the bias of fc2 costs a
    // separate pass of cuBLASLt over the residual (6% of the encoder on an L4). The attention kernel adds the bias of Q
    // and V, the GELU kernel that of fc1. The biases of the products that end in the residual only shift it by a constant,
    // so the next LayerNorm adds the sum of all earlier ones. Row n of d_enc_shift is that sum before LayerNorm n.
    bool ensure_encoder_shifts() {
        if (d_enc_shift) return true;
        int D = cfg.enc_d;
        if (cfg.mode == MODE_CONFORMER_CTC || !fn_qkv_attn || cfg.enc_head_dim != 64 || (cfg.enc_mlp_dim & 7) != 0 || D > 2048) return false;
        std::vector<float> shifts((size_t)(2 * cfg.enc_layers + 1) * D, 0.0f);
        for (int n = 0; n < 2 * cfg.enc_layers; ++n) {
            const auto& lo = enc_layers[n / 2];
            float* now = shifts.data() + (size_t)n * D;
            if (cudaMemcpy(now + D, wptr((n & 1) ? lo.ff2_b2 : lo.out_b), D * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (int d = 0; d < D; ++d) now[D + d] += now[d];
        }
        void* p = nullptr;
        if (cudaMalloc(&p, shifts.size() * sizeof(float)) != cudaSuccess) return false;
        if (tfcuda::upload(ctx, p, shifts.data(), shifts.size() * sizeof(float)) != cudaSuccess) { cudaFree(p); return false; }
        d_enc_shift = p;
        return true;
    }

    // Bytes per second of the card's memory by its data sheet, at two transfers per clock. Infinite if the driver does not say.
    double memory_speed() const {
        int khz = 0, bits = 0;
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, ctx.device_id) != cudaSuccess ||
            cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, ctx.device_id) != cudaSuccess || khz <= 0 || bits <= 0) return HUGE_VAL;
        return 2e3 * khz * (bits / 8);
    }

    // The encoder products of LeanGemm need less energy than those of cuBLASLt. On newer cards that is faster only where the power
    // limit holds the clock down. The limit cannot be read here, but a card built for little power also has slow memory for its
    // number of cores: 5 GB/s each on the L4, 8 on the A10G, 11 on the RTX 3090, 14 on the A100. At 72 W the L4 gains 5% (one
    // window) to 24% (16 windows) with 1280 columns and nothing with 768.
    bool lean_encoder() const {
        return ctx.sm_arch == 75 || (ctx.sm_arch >= 80 && cfg.enc_d >= 1280 && memory_speed() < 6e9 * ctx.sm_count);
    }
    void prepare_lean() {
        if (lean_asked) return;
        lean_asked = true;
        const int D = cfg.enc_d, F = cfg.enc_mlp_dim;
        const bool newer = lean_encoder();
        lean_ready = true;
        for (const auto& lo : enc_layers) {
            lean_ready = lean.prepare(ctx, wptr(lo.ff2_w1), F, D, newer) && lean.prepare(ctx, wptr(lo.ff2_w2), D, F, newer) &&
                         lean.prepare(ctx, wptr(lo.qkv_w), 3 * D, D, newer) && lean.prepare(ctx, wptr(lo.out_w), D, D, newer);
            if (!lean_ready) break;
        }
        if (!lean_ready) lean.release();
    }

    void run_encoder_layers(int B, int T) {
        int D = cfg.enc_d, F = cfg.enc_mlp_dim, M = B * T, M_pad = ((M + 7) / 8) * 8;
        float scale = 1.0f / std::sqrt((float)cfg.enc_head_dim);
        auto norm = [&](int n, uint64_t w, uint64_t b, int write_f32, int blocked) {
            const void *lw = wptr(w), *lb = wptr(b), *shift = static_cast<const float*>(d_enc_shift) + (size_t)n * D;
            void* args[] = { &d_res, &shift, &lw, &lb, &d_xnorm, &write_f32, &M, &D, &cfg.ln_eps, &blocked };
            launch(fn_shifted_norm, (uint32_t)M, 1, 1, (D >= 768) ? 256 : 128, 1, 1, args);
        };
        // Blocks of 128 query rows read keys and values half as often as blocks of 64, but take twice as long. The cores work in
        // rounds of one block each, so the wide form pays only where it does not leave 2% more of them empty at the end.
        const auto rounds = [&](int r) { return ((int64_t)B * cfg.enc_heads * ((T + r - 1) / r) + ctx.sm_count - 1) / ctx.sm_count; };
        const uint32_t rows = (env_attn_rows > 0 ? env_attn_rows >= 128 : 98 * rounds(128) <= 50 * rounds(64)) ? 128 : 64;
        // With the kernels of tf_cuda_lean_gemm.cuh the matrices between them are blocked, all but the input of the attention kernel
        // and the residual.
        using Lean = tfcuda::LeanGemm;
        const bool tiles = lean_ready && lean.takes(M, wptr(enc_layers[0].ff2_w1));
        const auto attention = [&](const void* qkv_b) {
            int blocked = tiles;
            void* aa[] = { &d_qkv, &qkv_b, &d_attn, &T, &cfg.enc_heads, &scale, &blocked };
            launch(fn_qkv_attn, (uint32_t)((T + rows - 1) / rows), (uint32_t)cfg.enc_heads, (uint32_t)B, 2 * rows, 1, 1, aa);
        };
        // C = A W^T in FP16, or C += A W^T in FP32
        const auto product = [&](const void* A, bool blocked_a, uint64_t w, void* C, bool blocked_c, int N, int K, bool add) {
            if (tiles) lt_failed |= !lean.run(ctx, add ? Lean::ADD_F32 : Lean::TO_F16, M, {A, blocked_a}, wptr(w), {C, blocked_c});
            else gemm(A, wptr(w), C, M_pad, N, K, add, 1.0f, add ? 1.0f : 0.0f);
        };
        const auto fc1 = [&](int l, bool blocked_a) {
            const auto& lo = enc_layers[l];
            if (tiles) {
                lt_failed |= !lean.run(ctx, Lean::TO_F16_GELU, M, {d_xnorm, blocked_a}, wptr(lo.ff2_w1), {d_mlp_out, true}, wptr(lo.ff2_b1));
                return;
            }
            if ((size_t)l < d_enc_ff2_b1_16.size() && d_enc_ff2_b1_16[l] && supports_epi(M_pad, F, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, F, D, CUDA_R_16F, d_xnorm, CUDA_R_16F, wptr(lo.ff2_w1), CUDA_R_16F, d_mlp_out,
                                                 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, d_enc_ff2_b1_16[l], CUDA_R_16F);
                void* ga[] = { &d_mlp_out, &M, &F };
                launch(fn_gelu_inplace_f16, (uint32_t)std::min<uint64_t>(((uint64_t)M * (F >> 3) + 255) / 256, 65535ULL), 1, 1, 256, 1, 1, ga);
            } else {
                gemm(d_xnorm, wptr(lo.ff2_w1), d_mlp_out, M_pad, F, D, false);
                const void* fb = wptr(lo.ff2_b1);
                void* ga[] = { &d_mlp_out, &fb, &M, &F };
                launch(fn_bias_gelu, (uint32_t)std::min<uint64_t>(((uint64_t)M * (F >> 3) + 255) / 256, 65535ULL), 1, 1, 256, 1, 1, ga);
            }
        };
        // From 768 channels on the encoders carry values in the residual that are far above the rest. Rounding what a layer adds to
        // them to FP16 makes a quarter (large-v3-turbo) to a half (small) more error, so their products add to the FP32 residual
        // themselves, which takes as long.
        const bool fp16_delta = env_fp16_delta < 0 ? D < 768 : env_fp16_delta != 0;
        if ((D & 127) == 0 && D <= 1536 && fp16_delta) {
            // The two products that end in the residual write FP16 (faster than adding to FP32 inside the product); the next
            // LayerNorm kernel adds them, with their bias, to the FP32 residual.
            const auto res_norm = [&](const void* delta, uint64_t delta_b, uint64_t w, uint64_t b, int write_f32) {
                int blocked = !tiles ? 0 : write_f32 ? 1 : 3;
                const void *db = delta ? wptr(delta_b) : nullptr, *lw = wptr(w), *lb = wptr(b);
                void* args[] = { &d_res, &delta, &db, &lw, &lb, &d_xnorm, &write_f32, &M, &D, &cfg.ln_eps, &blocked };
                launch(fn_res_norm_w1, (uint32_t)((M + 3) / 4), 1, 1, 128, 1, 1, args);
            };
            for (int l = 0; l < cfg.enc_layers; ++l) {
                const auto& lo = enc_layers[l];
                const bool last = l + 1 == cfg.enc_layers;
                if (l == 0) res_norm(nullptr, 0, lo.attn_ln_w, lo.attn_ln_b, 0);
                product(d_xnorm, true, lo.qkv_w, d_qkv, false, 3 * D, D, false);
                attention(wptr(lo.qkv_b));
                product(d_attn, true, lo.out_w, d_qkv, true, D, D, false);
                res_norm(d_qkv, lo.out_b, lo.ff2_ln_w, lo.ff2_ln_b, 0);
                fc1(l, true);
                product(d_mlp_out, true, lo.ff2_w2, d_qkv, true, D, F, false);
                res_norm(d_qkv, lo.ff2_b2, last ? enc_ln_w : enc_layers[l + 1].attn_ln_w, last ? enc_ln_b : enc_layers[l + 1].attn_ln_b, last ? 1 : 0);
            }
            return;
        }
        const bool blocked_norm = tiles && (D & 127) == 0;
        for (int l = 0; l < cfg.enc_layers; ++l) {
            const auto& lo = enc_layers[l];
            norm(2 * l, lo.attn_ln_w, lo.attn_ln_b, 0, blocked_norm);
            product(d_xnorm, blocked_norm, lo.qkv_w, d_qkv, false, 3 * D, D, false);
            attention(wptr(lo.qkv_b));
            product(d_attn, true, lo.out_w, d_res, false, D, D, true);

            norm(2 * l + 1, lo.ff2_ln_w, lo.ff2_ln_b, 0, blocked_norm);
            fc1(l, blocked_norm);
            product(d_mlp_out, true, lo.ff2_w2, d_res, false, D, F, true);
        }
        norm(2 * cfg.enc_layers, enc_ln_w, enc_ln_b, 1, 0);
    }

    // Precompute cached cross-attention K/V for all Whisper decoder layers from d_enc_out_f16 [B*T_enc, enc_d].
    // With `drafts` the copy of the decoder gets its own cache of them in 4 bits.
    void compute_whisper_cross_kv(int B, int T_enc, bool drafts = false) {
        int D = cfg.dec_d;
        int M_enc = B * T_enc;
        int M_enc_pad = ((M_enc + 7) / 8) * 8;
        size_t layer_stride = (size_t)B * cfg.dec_heads * T_enc * cfg.dec_head_dim;
        for (int l = 0; l < cfg.dec_layers; ++l) {
            const auto& lo = wdec_layers[l];
            const void* kvb = wptr(lo.cross_kv_b);
            if (M_enc <= 4 && fn_gemv_f16) {
                gemm(d_enc_out_f16, wptr(lo.cross_kv_w), d_qkv, M_enc, 2 * D, cfg.enc_d, false, 1.0f, 0.0f, kvb);
                kvb = nullptr;
            } else if (M_enc > 4 && l < (int)d_wdec_cross_kv_b_16.size() && d_wdec_cross_kv_b_16[l] &&
                       supports_epi(M_enc_pad, 2 * D, cfg.enc_d, CUBLASLT_EPILOGUE_BIAS)) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_enc_pad, 2 * D, cfg.enc_d, CUDA_R_16F, d_enc_out_f16,
                                                 CUDA_R_16F, wptr(lo.cross_kv_w), CUDA_R_16F, d_qkv, 1.0f, 0.0f,
                                                 CUBLASLT_EPILOGUE_BIAS, d_wdec_cross_kv_b_16[l], CUDA_R_16F);
                kvb = nullptr;
            } else {
                gemm(d_enc_out_f16, wptr(lo.cross_kv_w), d_qkv, M_enc_pad, 2 * D, cfg.enc_d, false);
            }
            __half* ck = static_cast<__half*>(d_cross_k) + l * layer_stride;
            __half* cv = static_cast<__half*>(d_cross_v) + l * layer_stride;
            if (drafts) {
                Cross4 c = cross4(l, B, T_enc);
                void* args[] = { &d_qkv, &kvb, &ck, &cv, &c.k, &c.v, &c.k_step, &c.v_step, &B, &T_enc, &cfg.dec_heads };
                launch(fn_cross_kv_scatter4, (uint32_t)M_enc, (uint32_t)(2 * cfg.dec_heads), 1, 32, 1, 1, args);
                continue;
            }
            void* args[] = { &d_qkv, &kvb, &ck, &cv, &B, &T_enc, &cfg.dec_heads, &cfg.dec_head_dim };
            launch(fn_cross_kv_scatter, (uint32_t)M_enc, (uint32_t)(2 * cfg.dec_heads), 1, 32, 1, 1, args);
        }
    }

    static constexpr int kSelfSplits = 4;
    int cross_splits(int M, int T_enc) const {
        // About four blocks per core, each with at least 16 keys, and at most the 32 splits one warp can add up.
        const int want = (4 * ctx.sm_count + M * cfg.dec_heads - 1) / (M * cfg.dec_heads);
        return std::max(1, std::min({ want, 32, T_enc / 16 }));
    }

    bool can_fuse_step(int M) const {
        const size_t partial = (size_t)M * cfg.dec_heads * 32 * 96 * sizeof(float);
        return cfg.dec_head_dim == 64 && cfg.dec_d == 64 * cfg.dec_heads && cfg.dec_d <= 1536 && partial <= cap_mlp_in_bytes;
    }

    // One decoder layer for one new token per row. The last block of a head adds up its attention splits. With one row, LayerNorm
    // runs inside the product that reads it, and that product writes keys and values straight into the cache: eight kernels.
    // Every block repeats the LayerNorm, so with more rows one separate kernel is cheaper.
    void fused_decoder_layer(int l, int M, int T_enc, const int* d_step_ptr, size_t self_kv_stride, size_t cross_kv_stride, float scale) {
        const auto& lo = wdec_layers[l];
        int D = cfg.dec_d, H = cfg.dec_heads;
        const bool norm_inside = M == 1 && env_norm_inside != 0;
        const void* none = nullptr;
        __half *sk = static_cast<__half*>(d_dec_k) + l * self_kv_stride, *sv = static_cast<__half*>(d_dec_v) + l * self_kv_stride;
        __half *ck = static_cast<__half*>(d_cross_k) + l * cross_kv_stride, *cv = static_cast<__half*>(d_cross_v) + l * cross_kv_stride;
        const auto ln_gemv = [&](CUfunction fn, uint64_t lnw, uint64_t lnb, uint64_t w, uint64_t b, void* y, int N, int act) {
            const void *lw = wptr(lnw), *lb = wptr(lnb), *ww = wptr(w), *bb = wptr(b);
            const uint32_t blocks = (uint32_t)((N + 3) / 4);
            if (norm_inside) {
                void* args[] = { &d_res, &lw, &lb, &ww, &bb, &y, &sk, &sv, &d_step_ptr, &N, &D, &cap_S_dec, &cfg.ln_eps };
                lt_failed |= !tfcuda::launch_kernel(ctx, fn, blocks, 1, 1, 128, 1, 1, (unsigned)(D * sizeof(float)), args);
                return;
            }
            int wf32 = 0, has_beta = 0;
            ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
            void* na[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
            launch(fn_norm, (uint32_t)M, 1, 1, (D >= 768) ? 256 : 128, 1, 1, na);
            void* ga[] = { &d_xnorm, &ww, &bb, &y, &M, &N, &D, &has_beta, &act };
            launch(fn_gemv_f16, blocks, 1, 1, 128, 1, 1, ga);
        };
        const auto attn = [&](__half* k, __half* v, const int* step, int q_stride, int T, int len, int splits, int stream) {
            void* args[] = { &d_qkv, &k, &v, &d_mlp_in, &d_arrived, &d_attn, &step, &d_finished, &q_stride, &H, &T, &len, &splits, &stream, &scale };
            launch(fn_dec_attn, (uint32_t)(M * H), (uint32_t)splits, 1, 128, 1, 1, args);
        };
        ln_gemv(fn_dec_ln_qkv, lo.self_ln_w, lo.self_ln_b, lo.self_qkv_w, lo.self_qkv_b, d_qkv, 3 * D, 0);
        if (!norm_inside) {
            ClmQkvRopeParams rp { M, 1, H, H, cfg.dec_head_dim, cap_S_dec, 0, 0, 0, 0, cfg.dec_head_dim, 10000.0f, cfg.ln_eps };
            void* args[] = { &d_qkv, &none, &none, &none, &sk, &sv, &d_step_ptr, &rp };
            launch(fn_qkv_rope_step, (uint32_t)M, (uint32_t)(3 * H), 1, 32, 1, 1, args);
        }
        attn(sk, sv, d_step_ptr, 3 * D, cap_S_dec, 0, kSelfSplits, 0);
        gemm(d_attn, wptr(lo.self_out_w), d_res, M, D, D, true, 1.0f, 1.0f, wptr(lo.self_out_b));
        ln_gemv(fn_dec_ln_q, lo.cross_ln_w, lo.cross_ln_b, lo.cross_q_w, lo.cross_q_b, d_qkv, D, 0);
        const size_t cross_bytes = (size_t)cfg.dec_layers * 2 * M * T_enc * D * sizeof(__half);
        attn(ck, cv, nullptr, D, T_enc, T_enc, cross_splits(M, T_enc), env_stream_kv >= 0 ? env_stream_kv : cross_bytes > (size_t)ctx.l2_bytes ? 1 : 0);
        gemm(d_attn, wptr(lo.cross_out_w), d_res, M, D, D, true, 1.0f, 1.0f, wptr(lo.cross_out_b));
        ln_gemv(fn_dec_ln_fc1, lo.ffn_ln_w, lo.ffn_ln_b, lo.fc1_w, lo.fc1_b, d_mlp_out, cfg.dec_mlp_dim, 3);
        gemm(d_mlp_out, wptr(lo.fc2_w), d_res, M, D, cfg.dec_mlp_dim, true, 1.0f, 1.0f, wptr(lo.fc2_b));
    }

    void beam_self_attention(const __half* k, const __half* v, int windows, int beams, const int* d_step_ptr, float scale) {
        int H = cfg.dec_heads, q_stride = 3 * cfg.dec_d, len = 0, stream = 0;
        // Each split has to have enough keys to be worth a block: a text has some tens of them.
        int splits = windows * beams * H <= ctx.sm_count ? kSelfSplits : 1;
        void* args[] = { &d_qkv, &k, &v, &d_mlp_in, &d_arrived, &d_attn, &d_step_ptr, &d_finished, &q_stride, &H, &cap_S_dec, &len, &splits,
                         &stream, &scale, &d_beam_of, &windows, &beams };
        launch(fn_beam_self_attn, (uint32_t)(windows * beams * H), (uint32_t)splits, 1, 128, 1, 1, args);
    }

    void beam_cross_attention(int l, const void* q_bias, size_t kv_stride, int windows, int beams, int T_enc, float scale) {
        const __half *k = static_cast<const __half*>(d_cross_k) + l * kv_stride, *v = static_cast<const __half*>(d_cross_v) + l * kv_stride;
        int H = cfg.dec_heads, splits = cross_splits(windows, T_enc);
        int stream = (size_t)cfg.dec_layers * 2 * windows * T_enc * cfg.dec_d * sizeof(__half) > (size_t)ctx.l2_bytes ? 1 : 0;
        void* args[] = { &d_qkv, &q_bias, &k, &v, &d_mlp_in, &d_arrived, &d_attn, &d_finished, &H, &T_enc, &splits, &stream, &scale, &windows, &beams };
        launch(fn_beam_cross_attn, (uint32_t)(windows * H), (uint32_t)splits, 1, 128, 1, 1, args);
    }

    // Whether the kernels of the beam search fit this model and call.
    bool can_search_beams(int B, int beams, int T_enc, int max_total) const {
        const size_t rows = (size_t)B * beams;
        return beams >= 2 && beams <= ASR_BEAMS && cfg.dec_head_dim == 64 && cfg.dec_d == 64 * cfg.dec_heads && max_total <= ASR_BEAM_POSITIONS &&
               cfg.dec_vocab_size <= ASR_TOPK_MAX_V && cfg.dec_vocab_size >= 2 * ASR_BEAM_KEEP && B < 0x8000 && T_enc > 0 &&
               rows * cfg.dec_heads * cross_splits(B, T_enc) * 96 * sizeof(float) <= cap_mlp_in_bytes;
    }

    // What the first `rows` rows may write next in a text with timestamps, from their logits in d_out_pad. Null without timestamps.
    const void* time_rules(int rows, AsrBeamParams p, const void* sup, const void* bsup, AsrWhisperTimes times) {
        if (times.first <= 0) return nullptr;
        void* args[] = { &d_out_pad, &sup, &bsup, &d_step, &d_cur_tok, &d_finished, &d_history, &d_time_states, &d_time_rules, &cfg.dec_vocab_pad, &p, &times };
        launch(fn_time_rules, (uint32_t)rows, 1, 1, 256, 1, 1, args);
        return d_time_rules;
    }

    // The next step of a beam search from the hidden states of its rows: the best tokens of each row, then the choice in each window.
    void choose_beams(const void* hidden, int rows, AsrBeamParams& bp, bool has_sup, bool has_bsup, int is_first, AsrWhisperTimes times) {
        const void *sup = has_sup ? d_suppress : nullptr, *bsup = has_bsup ? d_begin_suppress : nullptr;
        gemm(hidden, wptr(dec_lm_w), d_out_pad, rows, cfg.dec_vocab_pad, cfg.dec_d, true);
        const void* rules = time_rules(rows, bp, sup, bsup, times);
        void* ta[] = { &d_out_pad, &sup, &bsup, &d_step, &d_finished, &d_cand_score, &d_cand_token, &bp.V, &cfg.dec_vocab_pad, &is_first, &bp.prompt_len, &rules };
        launch(fn_beam_topk, (uint32_t)rows, 1, 1, 512, 1, 1, ta);
        void* ca[] = { &d_cand_score, &d_cand_token, &d_divisor, &d_beam_state, &d_beam_of, &d_history, &d_step, &d_cur_tok, &d_finished,
                       &d_beams_arrived, &h_poll_done, &bp };
        launch(fn_beam_commit, (uint32_t)bp.B, 1, 1, 128, 1, 1, ca);
    }

    bool clear_beams(const AsrBeamParams& bp, float length_penalty) {
        const size_t rows = (size_t)bp.B * bp.beams;
        std::vector<AsrBeamState> states((size_t)bp.B);
        for (AsrBeamState& st : states)
            for (int b = 0; b < ASR_BEAMS; ++b) { st.score[b] = 0.0f; st.kept[b] = -1e9f; st.last[b] = -1; st.token[b] = st.from[b] = 0; }
        std::vector<float> divisor((size_t)(bp.max_total - bp.prompt_len) + 1);
        for (size_t n = 0; n < divisor.size(); ++n) divisor[n] = (float)std::pow((double)n, (double)length_penalty);
        const auto up = [&](void* to, const void* from, size_t bytes) {
            return cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        };
        const auto zero = [&](void* to, size_t bytes) { return cudaMemsetAsync(to, 0, bytes, ctx.stream) == cudaSuccess; };
        const int step = bp.prompt_len - 1;
        for (int i = 0; i < 4; ++i) h_poll_done[i] = 0;
        return up(d_beam_state, states.data(), states.size() * sizeof(AsrBeamState)) && up(d_divisor, divisor.data(), divisor.size() * sizeof(float)) &&
               up(d_step, &step, sizeof(int)) && zero(d_finished, rows * sizeof(int)) && zero(d_beam_of, rows * ASR_BEAM_POSITIONS) &&
               zero(d_arrived, std::max<size_t>(4, rows) * cfg.dec_heads * sizeof(int)) && zero(d_beams_arrived, sizeof(int));
    }

    // Reads the best finished text of each window from its last token back. `out` is [B, max_total], filled up with `pad_id`.
    bool read_beams(const AsrBeamParams& bp, const std::vector<int>& prompt, int pad_id, int* out, int& longest) {
        std::vector<AsrBeamState> states((size_t)bp.B);
        const size_t row = (size_t)bp.B * bp.beams;
        if (cudaMemcpyAsync(states.data(), d_beam_state, states.size() * sizeof(AsrBeamState), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess ||
            tfcuda::synchronize(ctx) != cudaSuccess) return false;
        longest = 0;
        for (const AsrBeamState& st : states) longest = std::max(longest, st.last[0] + 1);
        std::vector<int> history(row * std::max(0, longest - bp.prompt_len));
        if (!history.empty() && (cudaMemcpyAsync(history.data(), d_history, history.size() * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess ||
                                 tfcuda::synchronize(ctx) != cudaSuccess)) return false;
        std::fill(out, out + (size_t)bp.B * bp.max_total, pad_id);
        for (int w = 0; w < bp.B; ++w) {
            const AsrBeamState& st = states[w];
            int* text = out + (size_t)w * bp.max_total;
            std::copy_n(prompt.data() + (size_t)w * bp.prompt_len, bp.prompt_len, text);
            if (st.last[0] < bp.prompt_len) return false;
            text[st.last[0]] = st.token[0];
            for (int pos = st.last[0] - 1, beam = st.from[0]; pos >= bp.prompt_len; --pos) {
                const int link = history[(pos - bp.prompt_len) * row + (size_t)w * bp.beams + beam];
                text[pos] = link & 0xffffff;
                beam = link >> 24;
            }
        }
        return true;
    }

    // Logits of the last position of each row, the best allowed token, and the step moved on.
    void choose_token(const void* hidden, int B, AsrWhisperGreedyParams& gp, bool has_sup, bool has_bsup, int is_first, AsrWhisperTimes times = {}) {
        const void *sup = has_sup ? d_suppress : nullptr, *bsup = has_bsup ? d_begin_suppress : nullptr, *w = wptr(dec_lm_w);
        int V = gp.V, D = cfg.dec_d;
        if (times.first <= 0 && B <= 4 && (D & 7) == 0 && env_greedy_head != 0) {
            void* ha[] = { &hidden, &w, &sup, &bsup, &d_step, &d_best, &B, &V, &D, &is_first, &gp.prompt_len };
            launch(fn_greedy_head, (uint32_t)((V + 3) / 4), 1, 1, 128, 1, 1, ha);
        } else {
            gemm(hidden, w, d_out_pad, B, cfg.dec_vocab_pad, D, true);
            const void* rules = time_rules(B, { B, 1, V, gp.prompt_len, gp.max_total, gp.eos_id }, sup, bsup, times);
            const uint32_t parts = (uint32_t)std::max(1, std::min(2 * ctx.sm_count / B, (V + 1023) / 1024));
            void* sa[] = { &d_out_pad, &sup, &bsup, &d_step, &d_best, &V, &cfg.dec_vocab_pad, &is_first, &gp.prompt_len, &rules };
            launch(fn_greedy_scan, parts, (uint32_t)B, 1, 256, 1, 1, sa);
        }
        void* ca[] = { &d_best, &d_step, &d_out_ids, &d_cur_tok, &d_finished, &d_all_done, &d_done_len, &h_poll_done, &gp };
        launch(fn_greedy_commit, 1, 1, 1, 128, 1, 1, ca);
    }

    // ---- Several tokens per pass: a 4-bit copy of the decoder drafts them, the decoder checks them (section 5 of the kernels) ----
    struct Cross4 { void *k, *v, *k_step, *v_step; };
    Cross4 cross4(int l, int B, int T_enc) const {
        const size_t groups = (size_t)l * B * cfg.dec_heads * ((T_enc + 15) / 16);
        return { static_cast<char*>(d_cross_k4) + groups * 512, static_cast<char*>(d_cross_v4) + groups * 512,
                 static_cast<char*>(d_cross_ks) + groups * 32, static_cast<char*>(d_cross_vs) + groups * 32 };
    }

    // Whether a pass over a few tokens per window fits this model and call.
    bool can_pass(int T_enc) const {
        return fn_pass_product && cfg.dec_head_dim == 64 && cfg.dec_d == 64 * cfg.dec_heads && cfg.dec_d <= 1536 && (cfg.dec_mlp_dim & 63) == 0 &&
               (T_enc & 3) == 0 && T_enc >= 16;
    }
    // Drafts save memory traffic and cost launches. They win where the kernels of a decoder step wait long for their bytes: 8 a layer, and
    // what the start and the end of a round take is worth about 18 more. The copy of a large decoder drafts better, so it needs less of
    // it. From these times on drafts gained 1.0 to 1.7x (T4, L4, A100); at half of them they lost up to 1.45x (A100, one window).
    bool drafts_pay(int B, int T_enc) const {
        const double D = cfg.dec_d, L = cfg.dec_layers, least = cfg.dec_d >= 1280 ? 6e-6 : 8.5e-6;
        const double weights = 2.0 * L * D * (6.0 * D + 2.0 * cfg.dec_mlp_dim) + 2.0 * cfg.dec_vocab_size * D, cross = 4.0 * L * B * T_enc * D;
        return weights + cross > least * (8.0 * L + 18.0) * memory_speed();
    }
    bool can_draft(int B, int T_enc) const {
        return env_drafts != 0 && can_pass(T_enc) && fn_draft_head && (env_drafts == 1 || drafts_pay(B, T_enc));
    }

    bool clear_pass(int B) {
        return cudaMemsetAsync(d_arrived, 0, (size_t)std::max(4, B) * cfg.dec_heads * sizeof(int), ctx.stream) == cudaSuccess &&
               cudaMemsetAsync(d_drafts_arrived, 0, (size_t)B * sizeof(int), ctx.stream) == cudaSuccess;
    }

    // One pass of the decoder over ASR_CHECKS tokens `ids` of each window, from position at[b] on (from 0 without `at`). d_xnorm ends
    // with the normalized rows in FP32. `out` says what the output head writes to `y`.
    void run_pass(int B, int T_enc, const void* ids, const void* at, const void* finished, int out, void* y, const void* sup = nullptr, int keep = 0) {
        const int D = cfg.dec_d, F = cfg.dec_mlp_dim, L = cfg.dec_layers;
        pass_embed(B, ids, at, true);
        const auto product = [&](int what, uint64_t w, const void* bias, void* x, void* to, int N, int K, uint64_t lnw = 0, uint64_t lnb = 0) {
            AsrPassProduct p { x, wptr(w), bias, to, wptr(lnw), wptr(lnb), d_xnorm, d_drafts_arrived, sup, N, K, what, keep, cfg.ln_eps };
            void* args[] = { &p };
            launch(fn_pass_product, (uint32_t)B, (uint32_t)((N + 63) / 64), 1, 128, 1, 1, args);
        };
        for (int l = 0; l < L; ++l) {
            const auto& lo = wdec_layers[l];
            const bool last = l + 1 == L;
            product(ASR_TO_F32, lo.self_qkv_w, wptr(lo.self_qkv_b), d_xnorm, d_qkv, 3 * D, D);
            pass_self_attention(l, B, at, finished, true);
            product(ASR_ADD_NORM, lo.self_out_w, wptr(lo.self_out_b), d_attn, d_res, D, D, lo.cross_ln_w, lo.cross_ln_b);
            product(ASR_TO_F32, lo.cross_q_w, wptr(lo.cross_q_b), d_xnorm, d_qkv, D, D);
            pass_cross_attention(l, B, T_enc, finished, true);
            product(ASR_ADD_NORM, lo.cross_out_w, wptr(lo.cross_out_b), d_attn, d_res, D, D, lo.ffn_ln_w, lo.ffn_ln_b);
            product(ASR_TO_GELU, lo.fc1_w, wptr(lo.fc1_b), d_xnorm, d_mlp_out, F, D);
            product(ASR_ADD_NORM, lo.fc2_w, wptr(lo.fc2_b), d_mlp_out, d_res, D, F, last ? dec_final_ln : wdec_layers[l + 1].self_ln_w,
                    last ? dec_final_ln_b : wdec_layers[l + 1].self_ln_b);
        }
        if (out != ASR_NO_HEAD) product(out, dec_lm_w, nullptr, d_xnorm, y, cfg.dec_vocab_size, D);
    }

    void pass_embed(int B, const void* ids, const void* at, bool f32) {
        const void *te = wptr(dec_tok_emb), *pe = wptr(dec_pos_emb), *lw = wptr(wdec_layers[0].self_ln_w), *lb = wptr(wdec_layers[0].self_ln_b);
        float emb_scale = cfg.scale_embedding ? std::sqrt((float)cfg.dec_d) : 1.0f;
        int S = ASR_CHECKS;
        void* args[] = { &ids, &at, &te, &pe, &lw, &lb, &d_res, &d_xnorm, &S, &cfg.dec_d, &cfg.dec_vocab_size, &cfg.dec_max_pos, &emb_scale, &cfg.ln_eps };
        launch(f32 ? fn_pass_embed : fn_draft_embed, (uint32_t)(B * S), 1, 1, 128, 1, 1, args);
    }
    void pass_self_attention(int l, int B, const void* at, const void* finished, bool f32) {
        const size_t stride = (size_t)B * cfg.dec_heads * cap_S_dec * 64;
        __half *k = static_cast<__half*>(d_dec_k) + l * stride, *v = static_cast<__half*>(d_dec_v) + l * stride;
        float scale = 0.125f;
        void* args[] = { &d_qkv, &k, &v, &d_attn, &at, &finished, &cfg.dec_heads, &cap_S_dec, &scale };
        launch(f32 ? fn_pass_self_attn_f32 : fn_pass_self_attn_f16, (uint32_t)(B * cfg.dec_heads), 1, 1, 128, 1, 1, args);
    }
    void pass_cross_attention(int l, int B, int T_enc, const void* finished, bool f32) {
        const size_t stride = (size_t)B * cfg.dec_heads * T_enc * 64;
        __half *k = static_cast<__half*>(d_cross_k) + l * stride, *v = static_cast<__half*>(d_cross_v) + l * stride;
        int splits = cross_splits(B, T_enc), stream = 2 * cfg.dec_layers * stride * sizeof(__half) > (size_t)ctx.l2_bytes ? 1 : 0;
        float scale = 0.125f;
        void* args[] = { &d_qkv, &k, &v, &d_mlp_in, &d_arrived, &d_attn, &finished, &cfg.dec_heads, &T_enc, &splits, &stream, &scale };
        launch(f32 ? fn_pass_cross_attn_f32 : fn_pass_cross_attn_f16, (uint32_t)(B * cfg.dec_heads), (uint32_t)splits, 1, 128, 1, 1, args);
    }

    // Whether a check can use the products of cuBLASLt, with FP16 between the kernels. They are faster than run_pass.
    bool wide_passes(int B) {
        const int M = B * ASR_CHECKS, D = cfg.dec_d;
        return (cfg.dec_mlp_dim & 7) == 0 && supports_epi(M, 3 * D, D, CUBLASLT_EPILOGUE_BIAS) &&
               supports_epi(M, D, D, CUBLASLT_EPILOGUE_BIAS) && supports_epi(M, cfg.dec_mlp_dim, D, CUBLASLT_EPILOGUE_BIAS);
    }

    // The check of drafts for many windows: the best token of each row into d_best.
    void wide_pass(int B, int T_enc, bool has_sup) {
        const int D = cfg.dec_d, L = cfg.dec_layers;
        int M = B * ASR_CHECKS;
        const auto to_f16 = [&](uint64_t w, const void* bias16, void* to, int N) {
            lt_failed |= !tfcuda::lt_gemm_nt(ctx, M, N, D, CUDA_R_16F, d_xnorm, CUDA_R_16F, wptr(w), CUDA_R_16F, to, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, bias16, CUDA_R_16F);
        };
        const auto add = [&](const void* x, uint64_t w, uint64_t bias, int K, uint64_t lnw, uint64_t lnb) {
            gemm(x, wptr(w), d_res, M, D, K, true, 1.0f, 1.0f, wptr(bias));
            const void *lw = wptr(lnw), *lb = wptr(lnb);
            int f32_too = 0;
            ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
            void* args[] = { &d_res, &lw, &lb, &d_xnorm, &f32_too, &np };
            launch(fn_norm, (uint32_t)M, 1, 1, D >= 768 ? 256 : 128, 1, 1, args);
        };
        pass_embed(B, d_draft, d_pos, false);
        for (int l = 0; l < L; ++l) {
            const auto& lo = wdec_layers[l];
            const bool last = l + 1 == L;
            to_f16(lo.self_qkv_w, d_wdec_self_qkv_b_16[l], d_qkv, 3 * D);
            pass_self_attention(l, B, d_pos, d_finished, false);
            add(d_attn, lo.self_out_w, lo.self_out_b, D, lo.cross_ln_w, lo.cross_ln_b);
            to_f16(lo.cross_q_w, d_wdec_cross_q_b_16[l], d_qkv, D);
            pass_cross_attention(l, B, T_enc, d_finished, false);
            add(d_attn, lo.cross_out_w, lo.cross_out_b, D, lo.ffn_ln_w, lo.ffn_ln_b);
            to_f16(lo.fc1_w, d_wdec_fc1_b_16[l], d_mlp_out, cfg.dec_mlp_dim);
            void* ga[] = { &d_mlp_out, &M, &cfg.dec_mlp_dim };
            launch(fn_gelu_inplace_f16, (uint32_t)std::min<uint64_t>(((uint64_t)M * (cfg.dec_mlp_dim >> 3) + 255) / 256, 65535ULL), 1, 1, 256, 1, 1, ga);
            add(d_mlp_out, lo.fc2_w, lo.fc2_b, cfg.dec_mlp_dim, last ? dec_final_ln : wdec_layers[l + 1].self_ln_w, last ? dec_final_ln_b : wdec_layers[l + 1].self_ln_b);
        }
        gemm(d_xnorm, wptr(dec_lm_w), d_out_pad, M, cfg.dec_vocab_pad, D, true);
        const void *sup = has_sup ? d_suppress : nullptr, *none = nullptr;
        const uint32_t parts = (uint32_t)std::max(1, std::min(2 * ctx.sm_count / M, (cfg.dec_vocab_size + 1023) / 1024));
        int first = 0, no_prompt = -1;
        void* sa[] = { &d_out_pad, &sup, &none, &d_step, &d_best, &cfg.dec_vocab_size, &cfg.dec_vocab_pad, &first, &no_prompt, &none };
        launch(fn_greedy_scan, parts, (uint32_t)M, 1, 256, 1, 1, sa);
    }

    // The rows from .. from + keep - 1 of each window after a pass, [B, keep, D]
    void take_rows(int B, int from, int keep, void* to, bool f16) {
        int D = cfg.dec_d, half = f16 ? 1 : 0;
        void* args[] = { &d_xnorm, &to, &from, &keep, &D, &half };
        launch(fn_pass_rows, (uint32_t)((D + 63) / 64), (uint32_t)(B * keep), 1, 64, 1, 1, args);
    }

    // The first `S` tokens of each window [B, S] as the ids of a pass. The places behind them stay as they are: no row looks ahead.
    bool ids_for_pass(const void* ids, int B, int S) {
        return cudaMemcpy2DAsync(d_draft, ASR_CHECKS * sizeof(int), ids, S * sizeof(int), S * sizeof(int), B, cudaMemcpyDeviceToDevice, ctx.stream) == cudaSuccess;
    }

    // The copy of the decoder is made once, at the first call that drafts.
    bool prepare_drafts() {
        if (drafts_asked) return drafts_ready;
        drafts_asked = true;
        std::string err;
        bool ok = true;
        const auto pack = [&](uint64_t w, int there, int rows, int K) {
            Packed4 p;
            const size_t tiles = (size_t)((rows + 15) / 16) * (K / 64);
            ok = ok && alloc_dev(p.w, tiles * 512, err) && alloc_dev(p.step, tiles * 32, err);
            const void* src = wptr(w);
            void* args[] = { &src, &p.w, &p.step, &there, &rows, &K };
            if (ok) launch(fn_pack4, (uint32_t)std::min<size_t>((tiles * 16 + 255) / 256, 4096), 1, 1, 256, 1, 1, args);
            return p;
        };
        const int D = cfg.dec_d, F = cfg.dec_mlp_dim;
        for (const auto& lo : wdec_layers) {
            draft_layers.push_back({ pack(lo.self_qkv_w, 3 * D, 3 * D, D), pack(lo.self_out_w, D, D, D), pack(lo.cross_q_w, D, D, D),
                                     pack(lo.cross_out_w, D, D, D), pack(lo.fc1_w, F, F, D), pack(lo.fc2_w, D, D, F) });
        }
        draft_head = pack(dec_lm_w, cfg.dec_vocab_pad, (cfg.dec_vocab_size + 63) / 64 * 64, D);
        drafts_ready = ok && !lt_failed && tfcuda::synchronize(ctx) == cudaSuccess;
        if (!drafts_ready) free_drafts();
        return drafts_ready;
    }
    void free_drafts() {
        for (auto& layer : draft_layers) for (Packed4& p : layer) { free_dev(p.w); free_dev(p.step); }
        free_dev(draft_head.w); free_dev(draft_head.step);
        draft_layers.clear();
        drafts_ready = false;
    }

    // One step of the copy: the next draft of each window.
    void draft_step(int B, int T_enc, bool has_sup) {
        const int D = cfg.dec_d, H = cfg.dec_heads, F = cfg.dec_mlp_dim, L = cfg.dec_layers;
        const size_t self_stride = (size_t)B * H * cap_S_dec * 64;
        float scale = 0.125f;
        {
            const void *te = wptr(dec_tok_emb), *pe = wptr(dec_pos_emb), *lw = wptr(wdec_layers[0].self_ln_w), *lb = wptr(wdec_layers[0].self_ln_b);
            float emb_scale = cfg.scale_embedding ? std::sqrt((float)D) : 1.0f;
            int one = 1;
            void* args[] = { &d_cur_tok, &d_at, &te, &pe, &lw, &lb, &d_res, &d_xnorm, &one, &cfg.dec_d, &cfg.dec_vocab_size, &cfg.dec_max_pos, &emb_scale, &cfg.ln_eps };
            launch(fn_draft_embed, (uint32_t)B, 1, 1, 128, 1, 1, args);
        }
        const auto product = [&](CUfunction fn, const Packed4& w, uint64_t bias, void* x, void* y, int N, int K, uint64_t lnw = 0, uint64_t lnb = 0) {
            AsrDraftProduct p { x, w.w, w.step, wptr(bias), y, wptr(lnw), wptr(lnb), d_xnorm, d_drafts_arrived, B, N, K, cfg.ln_eps };
            void* args[] = { &p };
            // At least one block for each core: a matrix with few rows is also cut in K, in blocks of 16 rows.
            const int groups = (B + 7) / 8;
            launch(fn, (uint32_t)groups, (uint32_t)(groups * (N / 64) <= ctx.sm_count ? N / 16 : N / 64), 1, 128, 1, 1, args);
        };
        int splits = std::max(1, std::min({ (4 * ctx.sm_count + B * H - 1) / (B * H), 32, T_enc / 64 }));
        int stream = (size_t)L * B * T_enc * D > (size_t)ctx.l2_bytes ? 1 : 0;
        for (int l = 0; l < L; ++l) {
            const auto& lo = wdec_layers[l];
            const auto& w = draft_layers[l];
            __half *sk = static_cast<__half*>(d_dec_k) + l * self_stride, *sv = static_cast<__half*>(d_dec_v) + l * self_stride;
            product(fn_draft_f16, w[0], lo.self_qkv_b, d_xnorm, d_qkv, 3 * D, D);
            void* sa[] = { &d_qkv, &sk, &sv, &d_attn, &d_at, &d_finished, &cfg.dec_heads, &cap_S_dec, &scale };
            launch(fn_draft_self_attn, (uint32_t)(B * H), 1, 1, 128, 1, 1, sa);
            product(fn_draft_add, w[1], lo.self_out_b, d_attn, d_res, D, D, lo.cross_ln_w, lo.cross_ln_b);
            product(fn_draft_f16, w[2], lo.cross_q_b, d_xnorm, d_qkv, D, D);
            Cross4 c = cross4(l, B, T_enc);
            void* ca[] = { &d_qkv, &c.k, &c.v, &c.k_step, &c.v_step, &d_mlp_in, &d_arrived, &d_attn, &d_finished, &cfg.dec_heads, &T_enc, &splits, &stream, &scale };
            launch(fn_draft_cross_attn, (uint32_t)(B * H), (uint32_t)splits, 1, 128, 1, 1, ca);
            product(fn_draft_add, w[3], lo.cross_out_b, d_attn, d_res, D, D, lo.ffn_ln_w, lo.ffn_ln_b);
            product(fn_draft_gelu, w[4], lo.fc1_b, d_xnorm, d_mlp_out, F, D);
            const bool last = l + 1 == L;
            product(fn_draft_add, w[5], lo.fc2_b, d_mlp_out, d_res, D, F, last ? dec_final_ln : wdec_layers[l + 1].self_ln_w, last ? dec_final_ln_b : wdec_layers[l + 1].self_ln_b);
        }
        const void* sup = has_sup ? d_suppress : nullptr;
        void* ha[] = { &d_xnorm, &draft_head.w, &draft_head.step, &sup, &d_best, &d_drafts_arrived, &d_pos, &d_at, &d_cur_tok, &d_draft, &B, &cfg.dec_vocab_size, &cfg.dec_d };
        launch(fn_draft_head, (uint32_t)((B + 7) / 8), (uint32_t)((cfg.dec_vocab_size + 63) / 64), 1, 128, 1, 1, ha);
    }

    // The search after its first token. Returns the length of the longest text, or 0 after an error.
    int search_with_drafts(int B, int T_enc, AsrWhisperGreedyParams& gp, bool has_sup) {
        lt_failed |= cudaMemsetAsync(d_best, 0, (size_t)B * ASR_CHECKS * sizeof(unsigned long long), ctx.stream) != cudaSuccess || !clear_pass(B);
        void* ba[] = { &d_step, &d_cur_tok, &d_pos, &d_at, &d_draft, &d_out_ids, &d_rounds, &gp };
        launch(fn_draft_begin, (uint32_t)((B + 63) / 64), 1, 1, 64, 1, 1, ba);
        uint64_t key = 14695981039346656037ULL;
        for (int v : { B, T_enc, cap_S_dec, gp.prompt_len, gp.max_total, gp.eos_id, gp.pad_id, has_sup ? 1 : 0 }) key = (key ^ (uint32_t)v) * 1099511628211ULL;
        const uint64_t draft_key = ((uint64_t)8 << 60) | (key >> 4), check_key = ((uint64_t)9 << 60) | (key >> 4);
        const bool wide = wide_passes(B);
        const auto draft = [&]() { draft_step(B, T_enc, has_sup); };
        const auto drafts = [&](int n) { for (int i = 0; i < n; ++i) run_graphed(draft_key, draft); };
        // The decoder reads the token that each window has and its drafts, and the commit takes over what holds.
        const auto check = [&]() {
            if (wide) wide_pass(B, T_enc, has_sup);
            else run_pass(B, T_enc, d_draft, d_pos, d_finished, ASR_BEST, d_best, has_sup ? d_suppress : nullptr);
            void* ca[] = { &d_best, &d_pos, &d_at, &d_cur_tok, &d_draft, &d_out_ids, &d_finished, &d_rounds, &h_poll_done, &gp };
            launch(fn_draft_commit, 1, 1, 1, 128, 1, 1, ca);
        };
        // The note of the first token or of a round: the length of the longest text once all have ended, else at most 0, see
        // asr_draft_commit. The next draft is on its way before the host reads it.
        int length = 0;
        const auto read = [&](int note) {
            if (cudaEventRecord(ev_step[0], ctx.stream) != cudaSuccess) return false;
            drafts(1);
            if (cudaEventSynchronize(ev_step[0]) != cudaSuccess) return false;
            length = static_cast<volatile int*>(h_poll_done)[note & 3];
            return true;
        };
        if (!read(gp.prompt_len)) return 0;
        // A copy that guesses badly, as for sound that is not speech, drafts less: two more than twice what held in the last round. The
        // check then reads old drafts behind the new ones, which changes nothing: it takes a draft only where the decoder agrees.
        for (int n = ASR_DRAFTS; length <= 0 && draft_rounds < gp.max_total && !lt_failed; n = std::min(ASR_DRAFTS, 2 - 2 * length)) {
            drafts(n - 1);
            run_graphed(check_key, check);
            if (!read(draft_rounds++)) return 0;
        }
        return std::max(length, 0);
    }

    // Run Whisper Decoder on dec_ids [B, S_dec] (either static step_offset or GPU d_step_ptr for decode loop)
    // Writes normalized hidden states into d_res (FP32) and d_xnorm (FP16).
    // A beam search has B = windows * beams rows in a step. Its prompt has one row per window, in a cache with room for `kv_rows`.
    void run_whisper_decoder(int B, int S_dec, int T_enc, const void* ids_ptr, const void* dec_mask_ptr,
                             int step_offset, const int* d_step_ptr, int beams = 1, int kv_rows = 0) {
        int D = cfg.dec_d;
        int M = B * S_dec;
        int M_pad = (M > 4) ? (((M + 7) / 8) * 8) : M;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;
        float emb_scale = cfg.scale_embedding ? std::sqrt((float)D) : 1.0f;
        {
            const void* te = wptr(dec_tok_emb);
            const void* pe = wptr(dec_pos_emb);
            void* args[] = { &ids_ptr, &te, &pe, &d_step_ptr, &d_res,
                             &B, &S_dec, &D, &cfg.dec_vocab_size, &cfg.dec_max_pos, &step_offset, &emb_scale };
            launch(fn_wdec_embed, (uint32_t)((D + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }

        size_t self_kv_stride = (size_t)std::max(B, kv_rows) * cfg.dec_heads * cap_S_dec * cfg.dec_head_dim;
        size_t cross_kv_stride = (size_t)(B / beams) * cfg.dec_heads * T_enc * cfg.dec_head_dim;
        float scale = 1.0f / std::sqrt((float)cfg.dec_head_dim);

        const bool fused = d_step_ptr && !dec_mask_ptr && beams == 1 && S_dec == 1 && M <= 4 && env_fused_step != 0 && can_fuse_step(M);
        for (int l = 0; fused && l < cfg.dec_layers; ++l) fused_decoder_layer(l, M, T_enc, d_step_ptr, self_kv_stride, cross_kv_stride, scale);
        for (int l = 0; !fused && l < cfg.dec_layers; ++l) {
            const auto& lo = wdec_layers[l];
            // 1. Causal Self-Attention
            {
                const void* lw = wptr(lo.self_ln_w), *lb = wptr(lo.self_ln_b);
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            const void* qb_self = wptr(lo.self_qkv_b);
            int self_has_b = 1;
            if (M <= 4 && fn_gemv_f16) {
                gemm(d_xnorm, wptr(lo.self_qkv_w), d_qkv, M, 3 * D, D, false, 1.0f, 0.0f, qb_self);
                qb_self = nullptr;
                self_has_b = 0;
            } else if (M > 4 && l < (int)d_wdec_self_qkv_b_16.size() && d_wdec_self_qkv_b_16[l] &&
                       supports_epi(M_pad, 3 * D, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, 3 * D, D, CUDA_R_16F, d_xnorm,
                                                 CUDA_R_16F, wptr(lo.self_qkv_w), CUDA_R_16F, d_qkv, 1.0f, 0.0f,
                                                 CUBLASLT_EPILOGUE_BIAS, d_wdec_self_qkv_b_16[l], CUDA_R_16F);
                qb_self = nullptr;
                self_has_b = 0;
            } else {
                gemm(d_xnorm, wptr(lo.self_qkv_w), d_qkv, M, 3 * D, D, false);
            }
            __half* sk = static_cast<__half*>(d_dec_k) + l * self_kv_stride;
            __half* sv = static_cast<__half*>(d_dec_v) + l * self_kv_stride;
            {
                const void* z = nullptr;
                ClmQkvRopeParams rp {
                    B, S_dec, cfg.dec_heads, cfg.dec_heads, cfg.dec_head_dim, cap_S_dec, step_offset,
                    self_has_b, 0, 0, cfg.dec_head_dim, 10000.0f, cfg.ln_eps
                };
                if (d_step_ptr && fn_qkv_rope_step) {
                    void* args[] = { &d_qkv, &qb_self, &z, &z, &sk, &sv, &d_step_ptr, &rp };
                    launch(fn_qkv_rope_step, (uint32_t)M, (uint32_t)(3 * cfg.dec_heads), 1, 32, 1, 1, args);
                } else {
                    void* args[] = { &d_qkv, &qb_self, &z, &z, &sk, &sv, &rp };
                    launch(fn_qkv_rope, (uint32_t)M, (uint32_t)(3 * cfg.dec_heads), 1, 32, 1, 1, args);
                }
            }
            if (beams > 1) {
                beam_self_attention(sk, sv, B / beams, beams, d_step_ptr, scale);
            } else {
                ClmAttnParams ap {
                    B, S_dec, step_offset + S_dec, cfg.dec_heads, cfg.dec_heads, cfg.dec_head_dim,
                    cap_S_dec, step_offset, 1, 0, scale, 0.0f
                };
                if (dec_mask_ptr && !d_step_ptr) {
                    void* args[] = { &d_qkv, &sk, &sv, &dec_mask_ptr, &d_attn, &ap };
                    launch(fn_causal_mask_attn, (uint32_t)S_dec, (uint32_t)cfg.dec_heads, (uint32_t)B, 32, 1, 1, args);
                } else {
                    launch_attn(d_qkv, sk, sv, d_attn, ap, d_step_ptr);
                }
            }
            gemm(d_attn, wptr(lo.self_out_w), d_res, M, D, D, true, 1.0f, 1.0f, wptr(lo.self_out_b));

            // 2. Cross-Attention (Q from decoder, cached K/V from encoder)
            {
                const void* lw = wptr(lo.cross_ln_w), *lb = wptr(lo.cross_ln_b);
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            const void* qb = wptr(lo.cross_q_b);
            if (M <= 4 && fn_gemv_f16) {
                gemm(d_xnorm, wptr(lo.cross_q_w), d_qkv, M, D, D, false, 1.0f, 0.0f, qb);
                qb = nullptr;
            } else if (M > 4 && l < (int)d_wdec_cross_q_b_16.size() && d_wdec_cross_q_b_16[l] &&
                       supports_epi(M_pad, D, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, D, D, CUDA_R_16F, d_xnorm,
                                                 CUDA_R_16F, wptr(lo.cross_q_w), CUDA_R_16F, d_qkv, 1.0f, 0.0f,
                                                 CUBLASLT_EPILOGUE_BIAS, d_wdec_cross_q_b_16[l], CUDA_R_16F);
                qb = nullptr;
            } else {
                gemm(d_xnorm, wptr(lo.cross_q_w), d_qkv, M, D, D, false);
            }
            if (beams > 1) {
                beam_cross_attention(l, qb, cross_kv_stride, B / beams, beams, T_enc, scale);
            } else {
                const __half* ck = static_cast<const __half*>(d_cross_k) + l * cross_kv_stride;
                const __half* cv = static_cast<const __half*>(d_cross_v) + l * cross_kv_stride;
                int qhb = B * S_dec * cfg.dec_heads;
                int splits = (qhb <= 32) ? 32 : ((qhb <= 128) ? 16 : ((qhb <= 256) ? 8 : 4));
                int max_sp = std::max(1, T_enc / 16);
                if (splits > max_sp) splits = max_sp;
                if (splits > 32) splits = 32;
                size_t need_bytes = (size_t)B * S_dec * cfg.dec_heads * splits * 66 * sizeof(float);
                if (cfg.dec_head_dim == 64 && T_enc >= 128 && splits >= 2 &&
                    fn_cross_attn_splitk && fn_cross_attn_reduce && need_bytes <= cap_mlp_in_bytes) {
                    AsrCrossAttnSplitParams sp { B, S_dec, T_enc, cfg.dec_heads, splits, scale };
                    const void* finished = d_step_ptr ? d_finished : nullptr;  // only a step of the search has windows that ended
                    void* sa[] = { &d_qkv, &qb, &ck, &cv, &d_mlp_in, &finished, &sp };
                    launch(fn_cross_attn_splitk, (uint32_t)(B * S_dec), (uint32_t)cfg.dec_heads, (uint32_t)splits, 128, 1, 1, sa);
                    void* ra[] = { &d_mlp_in, &d_attn, &sp };
                    launch(fn_cross_attn_reduce, (uint32_t)(B * S_dec), (uint32_t)cfg.dec_heads, 1, 32, 1, 1, ra);
                } else {
                    AsrCrossAttnParams cap { B, S_dec, T_enc, cfg.dec_heads, cfg.dec_head_dim, scale };
                    void* args[] = { &d_qkv, &qb, &ck, &cv, &d_attn, &cap };
                    launch(fn_cross_attn, (uint32_t)S_dec, (uint32_t)cfg.dec_heads, (uint32_t)B, 128, 1, 1, args);
                }
            }
            gemm(d_attn, wptr(lo.cross_out_w), d_res, M, D, D, true, 1.0f, 1.0f, wptr(lo.cross_out_b));

            // 3. FFN (exact erf-GELU)
            {
                const void* lw = wptr(lo.ffn_ln_w), *lb = wptr(lo.ffn_ln_b);
                int wf32 = 0;
                ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
                launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            if (M > 4 && (cfg.dec_mlp_dim & 7) == 0 && fn_gelu_inplace_f16 &&
                l < (int)d_wdec_fc1_b_16.size() && d_wdec_fc1_b_16[l] &&
                supports_epi(M_pad, cfg.dec_mlp_dim, D, CUBLASLT_EPILOGUE_BIAS)) {
                lt_failed |= !tfcuda::lt_gemm_nt(ctx, M_pad, cfg.dec_mlp_dim, D, CUDA_R_16F, d_xnorm, CUDA_R_16F, wptr(lo.fc1_w),
                                                 CUDA_R_16F, d_mlp_out, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, d_wdec_fc1_b_16[l], CUDA_R_16F);
                uint64_t tot8 = ((uint64_t)M * (uint64_t)cfg.dec_mlp_dim) >> 3;
                void* ga[] = { &d_mlp_out, &M, &cfg.dec_mlp_dim };
                launch(fn_gelu_inplace_f16, (uint32_t)std::min<uint64_t>((tot8 + 255) / 256, 65535ULL), 1, 1, 256, 1, 1, ga);
            } else {
                gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M, cfg.dec_mlp_dim, D, false);
                const void* fb = wptr(lo.fc1_b);
                ClmActParams ap { M, cfg.dec_mlp_dim, 1, 0, 1 };
                void* args[] = { &d_mlp_in, &fb, &d_mlp_out, &ap };
                launch(fn_ffn_act, (uint32_t)((cfg.dec_mlp_dim / 4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
            }
            gemm(d_mlp_out, wptr(lo.fc2_w), d_res, M, D, cfg.dec_mlp_dim, true, 1.0f, 1.0f, wptr(lo.fc2_b));
        }

        // Final Decoder LayerNorm -> d_res (FP32) + d_xnorm (FP16)
        {
            const void* lw = wptr(dec_final_ln), *lb = wptr(dec_final_ln_b);
            int wf32 = 1;
            ClmNormParams np { M, D, 0, 1, cfg.ln_eps };
            void* args[] = { &d_res, &lw, &lb, &d_xnorm, &wf32, &np };
            launch(fn_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
        }
    }

    template <typename Fn>
    void run_graphed(uint64_t gkey, Fn&& body) {
        if (tfcuda::graph_has(ctx, gkey)) {
            tfcuda::graph_launch(ctx, gkey);
        } else if (warmed_graphs.count(gkey)) {
            tfcuda::GraphCaptureGuard cap(ctx);
            if (cap.begin()) {
                body();
                if (cap.end(gkey)) {
                    tfcuda::graph_evict_if_over(ctx, 16);
                    tfcuda::graph_launch(ctx, gkey);
                } else {
                    body();
                }
            } else {
                body();
            }
        } else {
            if (warmed_graphs.size() >= 16) warmed_graphs.clear();
            body();
            warmed_graphs.insert(gkey);
        }
    }

    // The encoder and what follows it. The driver writes the commands of a whole graph before its first kernel starts, about 1 us per
    // kernel. With the stem in a graph of its own, the device works on it while the rest is written. Below six layers there is so
    // little to write that the second launch costs more.
    template <typename Fn>
    void run_encoder_graphed(uint64_t gkey, int B, int T_in, Fn&& rest) {
        if (!d_enc_shift || env_graph_parts == 1 || (env_graph_parts < 0 && cfg.enc_layers < 6)) {
            run_graphed(gkey, [&]() { run_audio_encoder(B, T_in); rest(); });
            return;
        }
        run_graphed(gkey ^ ((uint64_t)1 << 59), [&]() { run_audio_encoder(B, T_in, true); });
        run_graphed(gkey, [&]() { run_encoder_layers(B, (T_in + 2 - 3) / 2 + 1); rest(); });
    }

    bool wait_caller(cudaStream_t caller) {
        return cudaEventRecord(ev_caller, caller) == cudaSuccess &&
               cudaStreamWaitEvent(ctx.stream, ev_caller, 0) == cudaSuccess;
    }

    bool signal_caller(cudaStream_t caller) {
        cudaError_t err = cudaEventRecord(ev_done, ctx.stream);
        if (err == cudaSuccess) err = cudaStreamWaitEvent(caller, ev_done, 0);
        if (err == cudaSuccess) err = cudaGetLastError();
        if (err == cudaSuccess) err = ctx.call_error;
        if (err != cudaSuccess) {
            g_last_error = cudaGetErrorString(err);
            return false;
        }
        return true;
    }

    // ---- Existing Mode 0 (CONFORMER_CTC) & Mode 1 (VOXTRAL) entrypoints ----
    int run_ctc_body(int B, int T_in, bool want_ids) {
        int T = run_audio_encoder(B, T_in);
        int M = B * T, M_pad = ((M + 7) / 8) * 8;
        gemm(d_xnorm, wptr(ctc_w), d_out_pad, M_pad, cfg.vocab_size_pad, cfg.enc_d, true);
        {
            const void* cb = wptr(ctc_b);
            int hb = 1;
            void* args[] = { &d_out_pad, &cb, &d_out, &M, &cfg.vocab_size, &cfg.vocab_size_pad, &hb };
            launch(fn_slice_bias, (uint32_t)((cfg.vocab_size + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
        if (want_ids) {
            AsrCtcParams cp { B, T, cfg.vocab_size };
            void* args[] = { &d_out, &d_argmax, &cp };
            launch(fn_ctc_argmax, (uint32_t)M, 1, 1, 256, 1, 1, args);
        }
        return T;
    }

    int forward_ctc(const float* mel, int B, int T_in, float* out_logits, int* out_ids, int* out_T, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || T_in <= 0) { g_last_error = "Invalid B/T_in"; return -1; }
        std::string aerr;
        if (!ensure_buffers(B, T_in, 1, aerr)) { g_last_error = aerr; return -1; }
        int T = (T_in + 2 - 3) / 2 + 1;
        int M = B * T;
        bool want_ids = (out_ids != nullptr);
        if (cudaMemcpyAsync(d_mel, mel, (size_t)B * T_in * cfg.n_mels * sizeof(float), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(d_mel) failed"; return -1;
        }
        uint64_t gkey = ((uint64_t)1 << 60) ^ ((uint64_t)B << 32) ^ ((uint64_t)T_in << 4) ^ (uint64_t)(want_ids ? 1 : 0);
        run_graphed(gkey, [&]() { run_ctc_body(B, T_in, want_ids); });
        if (out_ids && cudaMemcpyAsync(out_ids, d_argmax, (size_t)M * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(out_ids) failed"; return -1;
        }
        if (out_logits && cudaMemcpyAsync(out_logits, d_out, (size_t)M * cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(out_logits) failed"; return -1;
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "asr_ext ctc failed"; return -1;
        }
        if (out_T) *out_T = T;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    void run_voxtral_body(int B, int T_in, int S_aud) {
        int T = run_audio_encoder(B, T_in);
        int M = B * S_aud, M_pad = ((M + 7) / 8) * 8, D_stack = cfg.stack_k * cfg.enc_d, D = cfg.dec_d;
        {
            AsrStackParams sp { B, T, S_aud, cfg.enc_d, cfg.stack_k };
            void* args[] = { &d_res, &d_mlp_in, &sp };
            launch(fn_stack, (uint32_t)((D_stack + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
        gemm(d_mlp_in, wptr(proj1_w), d_mlp_out, M_pad, D, D_stack, false);
        {
            const void* pb = wptr(proj1_b);
            ClmActParams ap { M, D, 1, 0, 1 };
            void* args[] = { &d_mlp_out, &pb, &d_mlp_out, &ap };
            launch(fn_ffn_act, (uint32_t)((D / 4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
        gemm(d_mlp_out, wptr(proj2_w), d_res, M_pad, D, D, true);
        {
            const void* pb2 = wptr(proj2_b);
            const void* lw = wptr(dec_layers[0].ln1_w), *z = nullptr;
            ClmResNormParams rnp { M, D, 1, 1, 1, cfg.dec_rms_eps };
            void* args[] = { &d_res, &pb2, &lw, &z, &d_xnorm, &rnp };
            launch(fn_res_norm, (uint32_t)M, 1, 1, (D >= 768) ? 256u : 128u, 1, 1, args);
        }
        int qkv_dim = (cfg.dec_heads + 2 * cfg.dec_kv_heads) * cfg.dec_head_dim;
        int q_dim = cfg.dec_heads * cfg.dec_head_dim;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;
        size_t kv_stride = (size_t)B * cfg.dec_kv_heads * cap_S_dec * cfg.dec_head_dim;
        for (int l = 0; l < cfg.dec_layers; ++l) {
            const auto& lo = dec_layers[l];
            gemm(d_xnorm, wptr(lo.qkv_w), d_qkv, M_pad, qkv_dim, D, false);
            __half* lk = static_cast<__half*>(d_dec_k) + l * kv_stride;
            __half* lv = static_cast<__half*>(d_dec_v) + l * kv_stride;
            {
                const void* z = nullptr;
                ClmQkvRopeParams rp {
                    B, S_aud, cfg.dec_heads, cfg.dec_kv_heads, cfg.dec_head_dim, cap_S_dec, 0,
                    0, 0, 1, cfg.dec_head_dim, cfg.dec_rope_theta, cfg.dec_rms_eps
                };
                void* args[] = { &d_qkv, &z, &z, &z, &lk, &lv, &rp };
                launch(fn_qkv_rope, (uint32_t)M, (uint32_t)(cfg.dec_heads + 2 * cfg.dec_kv_heads), 1, 32, 1, 1, args);
            }
            {
                ClmAttnParams ap {
                    B, S_aud, S_aud, cfg.dec_heads, cfg.dec_kv_heads, cfg.dec_head_dim, cap_S_dec, 0,
                    1, 0, 1.0f / std::sqrt((float)cfg.dec_head_dim), 0.0f
                };
                launch_attn(d_qkv, lk, lv, d_attn, ap);
            }
            gemm(d_attn, wptr(lo.out_w), d_res, M_pad, D, q_dim, true, 1.0f, 1.0f);
            {
                const void* z = nullptr, *lw = wptr(lo.ln2_w);
                ClmResNormParams rnp { M, D, 1, 0, 1, cfg.dec_rms_eps };
                void* args[] = { &d_res, &z, &lw, &z, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            gemm(d_xnorm, wptr(lo.fc1_w), d_mlp_in, M_pad, 2 * cfg.dec_mlp_dim, D, false);
            {
                const void* z = nullptr;
                ClmActParams ap { M, cfg.dec_mlp_dim, 0, 1, 0 };
                void* args[] = { &d_mlp_in, &z, &d_mlp_out, &ap };
                launch(fn_ffn_act, (uint32_t)((cfg.dec_mlp_dim / 4 + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
            }
            gemm(d_mlp_out, wptr(lo.fc2_w), d_res, M_pad, D, cfg.dec_mlp_dim, true, 1.0f, 1.0f);
            bool has_next = (l + 1 < cfg.dec_layers);
            {
                const void* z = nullptr, *lw = wptr(has_next ? dec_layers[l + 1].ln1_w : dec_final_ln);
                ClmResNormParams rnp { M, D, 1, 0, 1, cfg.dec_rms_eps };
                void* args[] = { &d_res, &z, &lw, &z, &d_xnorm, &rnp };
                launch(fn_res_norm, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
        }
        gemm(d_xnorm, wptr(dec_lm_w), d_out_pad, M_pad, cfg.dec_vocab_pad, D, true);
        {
            const void* z = nullptr;
            int hb = 0;
            void* args[] = { &d_out_pad, &z, &d_out, &M, &cfg.dec_vocab_size, &cfg.dec_vocab_pad, &hb };
            launch(fn_slice_bias, (uint32_t)((cfg.dec_vocab_size + 63) / 64), clamp_gy((M + 3) / 4), 1, 64, 4, 1, args);
        }
    }

    int forward_voxtral(const float* mel, int B, int T_in, float* out_logits, int* out_S, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || T_in <= 0) { g_last_error = "Invalid B/T_in"; return -1; }
        int T_enc = (T_in + 2 - 3) / 2 + 1;
        int S_aud = (T_enc + cfg.stack_k - 1) / cfg.stack_k;
        int M = B * S_aud;
        std::string aerr;
        if (!ensure_buffers(B, T_in, S_aud + 4, aerr)) { g_last_error = aerr; return -1; }
        if (cudaMemcpyAsync(d_mel, mel, (size_t)B * T_in * cfg.n_mels * sizeof(float), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(d_mel) failed"; return -1;
        }
        if (ensure_encoder_shifts()) prepare_lean();
        uint64_t gkey = ((uint64_t)2 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)T_in;
        run_graphed(gkey, [&]() { run_voxtral_body(B, T_in, S_aud); });
        if (cudaMemcpyAsync(out_logits, d_out, (size_t)M * cfg.dec_vocab_size * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(out_logits) failed"; return -1;
        }
        if (tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false; g_last_error = "voxtral forward failed"; return -1;
        }
        if (out_S) *out_S = S_aud;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---- Mode 2 (HF_WHISPER) Zero-Copy Device Entrypoints ----

    int whisper_encode_device(const void* mel_ncl, int mel_is_f16, int B, int T_in,
                              void* out_enc, int out_is_f16, cudaStream_t caller, int* out_T, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.mode != MODE_HF_WHISPER || B <= 0 || T_in <= 0 || !mel_ncl || !out_enc) {
            g_last_error = "Invalid arguments to whisper_encode_device";
            return -1;
        }
        int T_enc = (T_in + 2 - 3) / 2 + 1;
        if (T_enc <= 0 || T_enc > cfg.enc_max_pos) {
            g_last_error = "T_enc exceeds enc_max_pos";
            return -1;
        }
        prewarm_whisper_epi(B * T_enc, 0);
        std::string aerr;
        if (!ensure_buffers(B, T_in, 1, aerr)) { g_last_error = aerr; return -1; }
        if (!wait_caller(caller)) { g_last_error = "stream ordering failed"; return -1; }

        int total_bt = B * T_in;
        void* ta[] = { &mel_ncl, &d_mel, &B, &cfg.n_mels, &T_in };
        launch(mel_is_f16 ? fn_ncl_to_ntc_f16 : fn_ncl_to_ntc_f32,
               (uint32_t)((cfg.n_mels + 31) / 32), clamp_gy((total_bt + 7) / 8), 1, 32, 8, 1, ta);

        uint64_t gkey = ((uint64_t)3 << 60) ^ ((uint64_t)B << 32) ^ (uint64_t)T_in;
        run_encoder_graphed(gkey, B, T_in, []() {});

        size_t n_el = (size_t)B * T_enc * cfg.enc_d;
        cudaError_t ce = cudaMemcpyAsync(out_enc, out_is_f16 ? d_xnorm : d_res,
                                         n_el * (out_is_f16 ? 2 : 4), cudaMemcpyDeviceToDevice, ctx.stream);
        if (ce != cudaSuccess || lt_failed) {
            lt_failed = false;
            g_last_error = ce != cudaSuccess ? cudaGetErrorString(ce) : "whisper_encode failed";
            return -1;
        }
        if (!signal_caller(caller)) return -1;
        if (out_T) *out_T = T_enc;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int whisper_forward_device(const void* mel_ncl, int mel_is_f16, const void* enc_in, int enc_in_is_f16,
                               int B, int T_in, const void* dec_ids, const void* dec_mask, int S_dec,
                               void* out_main, void* out_enc, int out_is_f16, int want_logits,
                               cudaStream_t caller, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.mode != MODE_HF_WHISPER || !cfg.has_decoder || B <= 0 || S_dec <= 0 || S_dec > cfg.dec_max_pos || !dec_ids || !out_main) {
            g_last_error = "Invalid arguments to whisper_forward_device";
            return -1;
        }
        if (want_logits && !cfg.has_lm_head) {
            g_last_error = "Model has no Whisper lm_head";
            return -1;
        }
        bool run_enc = (enc_in == nullptr);
        int T_enc = run_enc ? ((T_in + 2 - 3) / 2 + 1) : T_in;
        if (T_enc <= 0 || T_enc > cfg.enc_max_pos || (run_enc && !mel_ncl)) {
            g_last_error = "Invalid encoder input or T_enc > enc_max_pos";
            return -1;
        }
        int buf_T_in = run_enc ? T_in : (T_enc * 2);
        prewarm_whisper_epi(B * T_enc, B * S_dec);
        std::string aerr;
        if (!ensure_buffers(B, buf_T_in, S_dec, aerr, 1, want_logits ? B * S_dec : 1)) { g_last_error = aerr; return -1; }
        if (!wait_caller(caller)) { g_last_error = "stream ordering failed"; return -1; }

        if (run_enc) {
            int total_bt = B * T_in;
            void* ta[] = { &mel_ncl, &d_mel, &B, &cfg.n_mels, &T_in };
            launch(mel_is_f16 ? fn_ncl_to_ntc_f16 : fn_ncl_to_ntc_f32,
                   (uint32_t)((cfg.n_mels + 31) / 32), clamp_gy((total_bt + 7) / 8), 1, 32, 8, 1, ta);
        } else {
            size_t enc_el = (size_t)B * T_enc * cfg.enc_d;
            if (enc_in_is_f16) {
                if (cudaMemcpyAsync(d_enc_out_f16, enc_in, enc_el * 2, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                    g_last_error = "cudaMemcpyAsync(enc_in) failed"; return -1;
                }
            } else {
                int n_i = (int)enc_el;
                int nt = ((n_i & 3) == 0) ? (n_i >> 2) : n_i;
                void* ca[] = { &enc_in, &d_enc_out_f16, &n_i };
                launch(fn_f32_to_f16, (uint32_t)std::min<int64_t>((nt + 255) / 256, 65535), 1, 1, 256, 1, 1, ca);
            }
        }
        if (cudaMemcpyAsync(d_dec_ids, dec_ids, (size_t)B * S_dec * sizeof(int), cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(dec_ids) failed"; return -1;
        }
        bool has_mask = (dec_mask != nullptr);
        if (has_mask && cudaMemcpyAsync(d_dec_mask, dec_mask, (size_t)B * S_dec * sizeof(int), cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(dec_mask) failed"; return -1;
        }

        int M_dec = B * S_dec;
        int D = cfg.dec_d;
        const bool pass = !has_mask && S_dec <= ASR_CHECKS && can_pass(T_enc);
        if (pass && !(ids_for_pass(d_dec_ids, B, S_dec) && clear_pass(B))) { g_last_error = "whisper pass setup failed"; return -1; }
        auto body = [&]() {
            if (run_enc) {
                run_audio_encoder(B, T_in);
                lt_failed |= (cudaMemcpyAsync(d_enc_out_f16, d_xnorm, (size_t)B * T_enc * cfg.enc_d * 2,
                                              cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess);
            }
            compute_whisper_cross_kv(B, T_enc);
            if (pass) {
                run_pass(B, T_enc, d_draft, nullptr, nullptr, !want_logits ? ASR_NO_HEAD : out_is_f16 ? ASR_LOGITS_F16 : ASR_LOGITS_F32, d_out, nullptr, S_dec);
                if (!want_logits) take_rows(B, 0, S_dec, d_mlp_out, out_is_f16);
                return;
            }
            run_whisper_decoder(B, S_dec, T_enc, d_dec_ids, has_mask ? d_dec_mask : nullptr, 0, nullptr);
            if (want_logits) {
                gemm(d_xnorm, wptr(dec_lm_w), d_out_pad, M_dec, cfg.dec_vocab_pad, D, true);
                const void* z = nullptr;
                int hb = 0;
                if (out_is_f16) {
                    void* sa[] = { &d_out_pad, &z, &d_out, &M_dec, &cfg.dec_vocab_size, &cfg.dec_vocab_pad, &hb };
                    launch(fn_slice_bias_f16, (uint32_t)((cfg.dec_vocab_size + 63) / 64), clamp_gy((M_dec + 3) / 4), 1, 64, 4, 1, sa);
                } else {
                    void* sa[] = { &d_out_pad, &z, &d_out, &M_dec, &cfg.dec_vocab_size, &cfg.dec_vocab_pad, &hb };
                    launch(fn_slice_bias, (uint32_t)((cfg.dec_vocab_size + 63) / 64), clamp_gy((M_dec + 3) / 4), 1, 64, 4, 1, sa);
                }
            }
        };

        uint64_t gkey = ((uint64_t)4 << 60) ^ ((uint64_t)B << 36) ^ ((uint64_t)T_enc << 20) ^
                        ((uint64_t)S_dec << 6) ^ ((uint64_t)(run_enc ? 1 : 0) << 3) ^
                        ((uint64_t)(has_mask ? 1 : 0) << 2) ^ ((uint64_t)(want_logits ? 1 : 0) << 1) ^
                        (uint64_t)(out_is_f16 ? 1 : 0);
        run_graphed(gkey, body);

        cudaError_t ce = cudaSuccess;
        if (want_logits) {
            size_t out_bytes = (size_t)M_dec * cfg.dec_vocab_size * (out_is_f16 ? 2 : 4);
            ce = cudaMemcpyAsync(out_main, d_out, out_bytes, cudaMemcpyDeviceToDevice, ctx.stream);
        } else {
            size_t out_bytes = (size_t)M_dec * D * (out_is_f16 ? 2 : 4);
            ce = cudaMemcpyAsync(out_main, pass ? d_mlp_out : out_is_f16 ? d_xnorm : d_res, out_bytes, cudaMemcpyDeviceToDevice, ctx.stream);
        }
        if (ce == cudaSuccess && out_enc) {
            size_t enc_el = (size_t)B * T_enc * cfg.enc_d;
            if (out_is_f16) {
                ce = cudaMemcpyAsync(out_enc, d_enc_out_f16, enc_el * 2, cudaMemcpyDeviceToDevice, ctx.stream);
            } else {
                int n_i = (int)enc_el;
                int nt = ((n_i & 3) == 0) ? (n_i >> 2) : n_i;
                void* ca[] = { &d_enc_out_f16, &out_enc, &n_i };
                launch(fn_f16_to_f32, (uint32_t)std::min<int64_t>((nt + 255) / 256, 65535), 1, 1, 256, 1, 1, ca);
            }
        }
        if (ce != cudaSuccess || lt_failed) {
            lt_failed = false;
            g_last_error = ce != cudaSuccess ? cudaGetErrorString(ce) : "whisper_forward failed";
            return -1;
        }
        if (!signal_caller(caller)) return -1;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    bool clear_search(int B) {
        return cudaMemsetAsync(d_best, 0, (size_t)B * sizeof(unsigned long long), ctx.stream) == cudaSuccess &&
               cudaMemsetAsync(d_arrived, 0, (size_t)4 * cfg.dec_heads * sizeof(int), ctx.stream) == cudaSuccess;
    }

    // Greedy search, or with `beams` > 1 the beam search of Transformers. With times.first > 0 the texts get timestamps.
    int whisper_generate_device(const void* mel_ncl, int mel_is_f16, int B, int T_in, int beams, float length_penalty,
                                const int* prompt_ids_host, int prompt_len, int max_new_tokens,
                                int eos_id, int pad_id,
                                const int* suppress_ids, int n_suppress,
                                const int* begin_suppress_ids, int n_begin_suppress,
                                const int* language_ids, int n_languages, AsrWhisperTimes times,
                                int* out_ids_host, int* out_len, cudaStream_t caller, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.mode != MODE_HF_WHISPER || !cfg.has_decoder || !cfg.has_lm_head ||
            (times.first > 0 && (n_languages > 0 || times.first >= cfg.dec_vocab_size || times.latest < times.first)) ||
            B <= 0 || T_in <= 0 || prompt_len <= 0 || max_new_tokens <= 0 || !mel_ncl || !prompt_ids_host || !out_ids_host) {
            g_last_error = "Invalid arguments to whisper_generate_device";
            return -1;
        }
        int T_enc = (T_in + 2 - 3) / 2 + 1;
        int max_total = prompt_len + max_new_tokens;
        if (T_enc <= 0 || T_enc > cfg.enc_max_pos || max_total > cfg.dec_max_pos) {
            g_last_error = "Sequence length exceeds Whisper max_source/max_target positions";
            return -1;
        }
        prewarm_whisper_epi(B * T_enc, B * prompt_len);
        const int rows = B * beams;
        if (prompt_len > 1 || beams > 1) prewarm_whisper_epi(B * T_enc, rows);
        std::string aerr;
        draft_rounds = 0;
        // Without room for the copy and its cache each pass makes one token, see ensure_buffers.
        const bool drafts = beams == 1 && times.first <= 0 && max_new_tokens > 1 && can_draft(B, T_enc) && prepare_drafts() &&
                            ensure_buffers(B, T_in, max_total, aerr, beams, wide_passes(B) ? B * ASR_CHECKS : rows, true);
        if (!drafts && !ensure_buffers(B, T_in, max_total, aerr, beams, rows)) { g_last_error = aerr; return -1; }
        if (beams > 1 && !can_search_beams(B, beams, T_enc, max_total)) { g_last_error = "This beam search does not fit the kernels"; return -1; }
        if (!wait_caller(caller)) { g_last_error = "stream ordering failed"; return -1; }

        // Build compact 1-byte vocab suppress masks on host -> async upload
        int V = cfg.dec_vocab_size;
        std::vector<uint8_t> h_sup((size_t)V, 0), h_bsup((size_t)V, 0);
        if (suppress_ids) {
            for (int i = 0; i < n_suppress; ++i) {
                if (suppress_ids[i] >= 0 && suppress_ids[i] < V) h_sup[suppress_ids[i]] = 1;
            }
        }
        if (begin_suppress_ids) {
            for (int i = 0; i < n_begin_suppress; ++i) {
                if (begin_suppress_ids[i] >= 0 && begin_suppress_ids[i] < V) h_bsup[begin_suppress_ids[i]] = 1;
            }
        }
        if (cudaMemcpyAsync(d_suppress, h_sup.data(), (size_t)V, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
            cudaMemcpyAsync(d_begin_suppress, h_bsup.data(), (size_t)V, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
            cudaMemcpyAsync(d_prompt_ids, prompt_ids_host, (size_t)B * prompt_len * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
            g_last_error = "cudaMemcpyAsync(greedy inputs) failed"; return -1;
        }

        // 1. Transpose input_features + CUDA-graphed Encoder + Cross-KV precomputation
        {
            int total_bt = B * T_in;
            void* ta[] = { &mel_ncl, &d_mel, &B, &cfg.n_mels, &T_in };
            launch(mel_is_f16 ? fn_ncl_to_ntc_f16 : fn_ncl_to_ntc_f32,
                   (uint32_t)((cfg.n_mels + 31) / 32), clamp_gy((total_bt + 7) / 8), 1, 32, 8, 1, ta);
        }
        uint64_t enc_gkey = ((uint64_t)5 << 60) ^ ((uint64_t)(drafts ? 1 : 0) << 58) ^ ((uint64_t)B << 32) ^ (uint64_t)T_in;
        run_encoder_graphed(enc_gkey, B, T_in, [&]() {
            lt_failed |= (cudaMemcpyAsync(d_enc_out_f16, d_xnorm, (size_t)B * T_enc * cfg.enc_d * 2,
                                          cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess);
            compute_whisper_cross_kv(B, T_enc, drafts);
        });

        // The language of each window is the likeliest of `language_ids` after its start token. It becomes the second token of
        // the prompt, and the search below goes on with the same encoding.
        std::vector<int> named(prompt_ids_host, prompt_ids_host + (size_t)B * prompt_len), found((size_t)B);
        if (n_languages > 0) {
            if (!language_ids || prompt_len < 2) { g_last_error = "A language needs a place behind the start token"; return -1; }
            std::vector<uint8_t> h_others((size_t)V, 1);
            for (int i = 0; i < n_languages; ++i) {
                if (language_ids[i] >= 0 && language_ids[i] < V) h_others[language_ids[i]] = 0;
            }
            for (int b = 0; b < B; ++b) found[b] = named[(size_t)b * prompt_len];
            AsrWhisperGreedyParams one { B, V, 1, max_total, -1, pad_id };
            lt_failed |= cudaMemcpyAsync(d_suppress, h_others.data(), (size_t)V, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
                         cudaMemcpyAsync(d_prompt_ids, found.data(), (size_t)B * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
                         !clear_search(B);
            void* ia[] = { &d_prompt_ids, &d_out_ids, &d_cur_tok, &d_finished, &d_step, &d_all_done, &d_done_len, &one };
            launch(fn_greedy_init, (uint32_t)((B + 63) / 64), 1, 1, 64, 1, 1, ia);
            run_whisper_decoder(B, 1, T_enc, d_prompt_ids, nullptr, 0, nullptr);
            choose_token(d_xnorm, B, one, true, false, 1);
            lt_failed |= cudaMemcpyAsync(found.data(), d_cur_tok, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess;
            if (tfcuda::synchronize(ctx) != cudaSuccess) { g_last_error = "whisper language sync failed"; return -1; }
            for (int b = 0; b < B; ++b) named[(size_t)b * prompt_len + 1] = found[b];
            lt_failed |= cudaMemcpyAsync(d_suppress, h_sup.data(), (size_t)V, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
                         cudaMemcpyAsync(d_prompt_ids, named.data(), named.size() * sizeof(int), cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess;
        }

        // 2. Greedy init + prompt prefill -> select gen_0. The counters start at zero even after a call that failed halfway.
        lt_failed |= !clear_search(B);
        AsrWhisperGreedyParams gp { B, V, prompt_len, max_total, eos_id, pad_id };
        {
            void* ia[] = { &d_prompt_ids, &d_out_ids, &d_cur_tok, &d_finished, &d_step, &d_all_done, &d_done_len, &gp };
            launch(fn_greedy_init, (uint32_t)((B + 63) / 64), 1, 1, 64, 1, 1, ia);
        }
        AsrBeamParams bp { B, beams, V, prompt_len, max_total, eos_id };
        if (beams > 1) lt_failed |= !clear_beams(bp, length_penalty);
        const bool pass = beams == 1 && prompt_len <= ASR_CHECKS && can_pass(T_enc);
        if (pass) {
            lt_failed |= !ids_for_pass(d_prompt_ids, B, prompt_len) || !clear_pass(B);
            uint64_t key = ((uint64_t)10 << 60) ^ ((uint64_t)B << 44) ^ ((uint64_t)T_enc << 24) ^ ((uint64_t)cap_S_dec << 8) ^ (uint64_t)prompt_len;
            run_graphed(key, [&]() {
                run_pass(B, T_enc, d_draft, nullptr, nullptr, ASR_NO_HEAD, nullptr);
                take_rows(B, prompt_len - 1, 1, d_last_tok, true);
            });
        } else {
            run_whisper_decoder(B, prompt_len, T_enc, d_prompt_ids, nullptr, 0, nullptr, 1, rows);
        }
        {
            const void* lm_in = pass ? d_last_tok : d_xnorm;
            if (prompt_len > 1 && !pass) {
                void* ga[] = { &d_xnorm, &d_last_tok, &B, &prompt_len, &cfg.dec_d };
                launch(fn_gather_last_tok, (uint32_t)((cfg.dec_d + 63) / 64), (uint32_t)B, 1, 64, 1, 1, ga);
                lm_in = d_last_tok;
            }
            if (beams > 1) choose_beams(lm_in, B, bp, n_suppress > 0, n_begin_suppress > 0, 1, times);
            else choose_token(lm_in, B, gp, n_suppress > 0, n_begin_suppress > 0, 1, times);
        }

        // 3. CUDA-graphed single-step decode loop (batched early-stop polling every 4 steps!)
        // The recorded step also holds the values of `gp`: a call with another length or token must not replay it.
        uint64_t step_gkey = 14695981039346656037ULL;
        for (int v : { B, beams, T_enc, cap_S_dec, prompt_len, max_total, eos_id, pad_id, n_suppress > 0 ? 1 : 0, n_begin_suppress > 0 ? 1 : 0,
                       times.first, times.latest }) {
            step_gkey = (step_gkey ^ (uint32_t)v) * 1099511628211ULL;
        }
        step_gkey = ((uint64_t)6 << 60) | (step_gkey >> 4);
        auto step_body = [&]() {
            run_whisper_decoder(rows, 1, T_enc, d_cur_tok, nullptr, 0, static_cast<const int*>(d_step), beams);
            if (beams > 1) choose_beams(d_xnorm, rows, bp, n_suppress > 0, n_begin_suppress > 0, 0, times);
            else choose_token(d_xnorm, B, gp, n_suppress > 0, n_begin_suppress > 0, 0, times);
        };

        // The commit kernel leaves a note in host memory at every step. The host reads the note of the step before the one it has just
        // submitted, so the device always has work, and at most one step runs in vain after the end of the text.
        int final_len = drafts ? search_with_drafts(B, T_enc, gp, n_suppress > 0) : 0;
        cudaError_t we = cudaEventRecord(ev_step[0], ctx.stream);
        for (int step = 1; step < max_new_tokens && final_len == 0 && we == cudaSuccess; ++step) {
            run_graphed(step_gkey, step_body);
            we = cudaEventRecord(ev_step[step & 1], ctx.stream);
            const int seen = env_step_ahead != 0 ? step - 1 : ((step & 3) == 3 ? step : -1);
            if (seen < 0 || we != cudaSuccess) continue;
            we = cudaEventSynchronize(ev_step[seen & 1]);
            final_len = static_cast<volatile int*>(h_poll_done)[(prompt_len + seen) & 3];
        }
        if (we != cudaSuccess || tfcuda::synchronize(ctx) != cudaSuccess) { g_last_error = "whisper greedy sync failed"; return -1; }
        if (beams > 1) {
            const bool read = read_beams(bp, named, pad_id, out_ids_host, final_len);
            if (!read || lt_failed) { lt_failed = false; g_last_error = "whisper beam search failed"; return -1; }
            if (out_len) *out_len = final_len;
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        if (final_len == 0) final_len = h_poll_done[(max_total - 1) & 3];
        if (final_len == 0) final_len = max_total;
        if (cudaMemcpyAsync(out_ids_host, d_out_ids, (size_t)B * max_total * sizeof(int), cudaMemcpyDeviceToHost, ctx.stream) != cudaSuccess ||
            tfcuda::synchronize(ctx) != cudaSuccess || lt_failed) {
            lt_failed = false;
            g_last_error = "whisper greedy copyout failed";
            return -1;
        }
        if (out_len) *out_len = final_len;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    int whisper_classify_device(const void* mel_ncl, int mel_is_f16, int B, int T_in,
                                void* out_logits, int out_is_f16, cudaStream_t caller, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (cfg.mode != MODE_HF_WHISPER || !cfg.has_cls_head || B <= 0 || T_in <= 0 || !mel_ncl || !out_logits) {
            g_last_error = "Invalid arguments to whisper_classify_device";
            return -1;
        }
        int T_enc = (T_in + 2 - 3) / 2 + 1;
        if (T_enc <= 0 || T_enc > cfg.enc_max_pos) { g_last_error = "T_enc > enc_max_pos"; return -1; }
        prewarm_whisper_epi(B * T_enc, 0);
        std::string aerr;
        if (!ensure_buffers(B, T_in, 1, aerr, 1, B)) { g_last_error = aerr; return -1; }
        if (!wait_caller(caller)) { g_last_error = "stream ordering failed"; return -1; }

        int total_bt = B * T_in;
        void* ta[] = { &mel_ncl, &d_mel, &B, &cfg.n_mels, &T_in };
        launch(mel_is_f16 ? fn_ncl_to_ntc_f16 : fn_ncl_to_ntc_f32,
               (uint32_t)((cfg.n_mels + 31) / 32), clamp_gy((total_bt + 7) / 8), 1, 32, 8, 1, ta);

        uint64_t gkey = ((uint64_t)7 << 60) ^ ((uint64_t)B << 32) ^ ((uint64_t)T_in << 2) ^ (uint64_t)(out_is_f16 ? 1 : 0);
        run_encoder_graphed(gkey, B, T_in, [&]() {
            int M_enc = B * T_enc;
            gemm(d_xnorm, wptr(cls_proj_w), d_res, M_enc, cfg.cls_proj_dim, cfg.enc_d, true, 1.0f, 0.0f, wptr(cls_proj_b));
            int parts = std::min(T_enc, 32), P = cfg.cls_proj_dim;
            if (env_pool_head != 0 && (P & 7) == 0 && P <= 4096 && B <= 65535 && (size_t)B * parts * P * sizeof(float) <= cap_mlp_in_bytes) {
                const void *hw = wptr(cls_head_w), *hb = wptr(cls_head_b);
                void* pa[] = { &d_res, &d_mlp_in, &T_enc, &P, &parts };
                launch(fn_pool_rows, (uint32_t)parts, (uint32_t)B, 1, 64, 1, 1, pa);
                void* ha[] = { &d_mlp_in, &hw, &hb, &d_out, &T_enc, &P, &parts, &cfg.num_labels, &out_is_f16 };
                lt_failed |= !tfcuda::launch_kernel(ctx, fn_pool_head, (uint32_t)((cfg.num_labels + 3) / 4), (uint32_t)B, 1, 128, 1, 1,
                                                    (unsigned)(P * sizeof(float)), ha);
                return;
            }
            void* ma[] = { &d_res, &d_xnorm, &B, &T_enc, &cfg.cls_proj_dim };
            launch(fn_mean_pool, (uint32_t)((cfg.cls_proj_dim + 63) / 64), (uint32_t)B, 1, 64, 1, 1, ma);
            gemm(d_xnorm, wptr(cls_head_w), d_out_pad, B, cfg.num_labels_pad, cfg.cls_proj_dim, true);
            const void* hb_p = wptr(cls_head_b);
            int hb = 1;
            if (out_is_f16) {
                void* sa[] = { &d_out_pad, &hb_p, &d_out, &B, &cfg.num_labels, &cfg.num_labels_pad, &hb };
                launch(fn_slice_bias_f16, (uint32_t)((cfg.num_labels + 63) / 64), clamp_gy((B + 3) / 4), 1, 64, 4, 1, sa);
            } else {
                void* sa[] = { &d_out_pad, &hb_p, &d_out, &B, &cfg.num_labels, &cfg.num_labels_pad, &hb };
                launch(fn_slice_bias, (uint32_t)((cfg.num_labels + 63) / 64), clamp_gy((B + 3) / 4), 1, 64, 4, 1, sa);
            }
        });

        cudaError_t ce = cudaMemcpyAsync(out_logits, d_out, (size_t)B * cfg.num_labels * (out_is_f16 ? 2 : 4),
                                         cudaMemcpyDeviceToDevice, ctx.stream);
        if (ce != cudaSuccess || lt_failed) {
            lt_failed = false;
            g_last_error = ce != cudaSuccess ? cudaGetErrorString(ce) : "whisper_classify failed";
            return -1;
        }
        if (!signal_caller(caller)) return -1;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~AsrExtCudaEngine() {
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        for (cudaEvent_t e : ev_step) if (e) cudaEventDestroy(e);
        if (h_poll_done) cudaFreeHost(h_poll_done);
        for (void*& p : d_half_ff1_b2) free_dev(p);
        for (void*& p : d_half_ff2_b2) free_dev(p);
        free_dev(d_enc_shift);
        lean.release();
        for (void*& p : d_enc_ff2_b1_16) free_dev(p);
        for (void*& p : d_wdec_fc1_b_16) free_dev(p);
        for (void*& p : d_wdec_self_qkv_b_16) free_dev(p);
        for (void*& p : d_wdec_cross_kv_b_16) free_dev(p);
        for (void*& p : d_wdec_cross_q_b_16) free_dev(p);
        free_drafts();
        free_dev(d_stem1_w16); free_dev(d_stem2_w16);
        free_workspace();
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {
const char* tf_asr_ext_last_error() { return g_last_error.c_str(); }
void tf_asr_ext_destroy(void* h) { if (h) delete static_cast<AsrExtCudaEngine*>(h); }

void* tf_asr_ext_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0]) ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_asr_ext_cuda.cuh", "asr_ext");
    if (resolved.empty()) { g_last_error = "Cannot find tf_asr_ext_cuda.cuh"; return nullptr; }
    auto* eng = new AsrExtCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (cudaEventCreateWithFlags(&eng->ev_caller, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_step[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_step[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc(&eng->h_poll_done, 4 * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
        g_last_error = "Failed to create CUDA events or pinned host buffer";
        delete eng;
        return nullptr;
    }
    std::string tfw_s(tfw_path);
    if (!parse_asr_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }
    std::string src = tfcuda::read_text_file_str(resolved);
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_asr_ext_cuda", src, {}, false, nullptr, tfcuda::kProgramParts);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_norm          = gf("clm_norm_f32_to_f16");
    eng->fn_qkv_rope      = gf("clm_qkv_rope_scatter_f16");
    eng->fn_qkv_rope_step = gf("clm_qkv_rope_scatter_step_f16");
    eng->fn_gqa_attn      = gf("clm_gqa_attn_f16");
    eng->fn_gqa_decode    = gf("clm_gqa_decode_f16");
    eng->fn_gemv_f16      = gf("clm_gemv_f16_f16");
    eng->fn_gemv_f32      = gf("clm_gemv_f16_f32");
    eng->fn_fa2_hd64      = tfcuda::find_kernel(eng->ctx, eng->mod, "clm_fa2_gqa_hd64_f16");
    eng->fn_fa2_hd128     = tfcuda::find_kernel(eng->ctx, eng->mod, "clm_fa2_gqa_hd128_f16");
    eng->fn_qkv_attn      = tfcuda::find_kernel(eng->ctx, eng->mod, "asr_qkv_attn_hd64_f16");
    eng->fn_bias_gelu     = gf("asr_bias_gelu_f16");
    eng->fn_shifted_norm  = gf("asr_shifted_norm_f16");
    eng->fn_res_norm      = gf("clm_res_norm_f32_to_f16");
    eng->fn_ffn_act       = gf("clm_ffn_act_f16");
    eng->fn_sample        = gf("clm_sample_f32");
    eng->fn_conv1d        = gf("asr_conv1d_f32");
    eng->fn_pack_c1d      = gf("asr_pack_conv1d_w_f32_to_f16");
    eng->fn_im2col1d_v4   = gf("asr_im2col1d_vec4_f32_to_f16");
    eng->fn_dwconv1d_v4   = gf("asr_dwconv1d_vec4_f32");
    eng->fn_bias_act_v4   = gf("asr_bias_act_vec4_f32");
    eng->fn_scale_f32     = gf("asr_scale_f32");
    eng->fn_glu           = gf("asr_glu_f16_to_f32");
    eng->fn_scaled_res    = gf("asr_scaled_res_f32");
    eng->fn_stack         = gf("asr_stack_frames_f32_to_f16");
    eng->fn_add_pos       = gf("asr_add_pos_f32");
    eng->fn_ctc_argmax    = gf("asr_ctc_argmax_f32");
    eng->fn_f32_to_f16    = gf("asr_f32_to_f16");
    eng->fn_f16_to_f32    = gf("asr_f16_to_f32");
    eng->fn_slice_bias    = gf("asr_slice_bias_f32");
    eng->fn_slice_bias_f16 = gf("asr_slice_bias_f32_to_f16");
    eng->fn_tok_embed     = gf("asr_tok_embed_f32");
    eng->fn_ncl_to_ntc_f32 = gf("asr_ncl_to_ntc_f32");
    eng->fn_ncl_to_ntc_f16 = gf("asr_ncl_to_ntc_f16_to_f32");
    eng->fn_gelu_inplace_f16 = gf("asr_gelu_inplace_f16");
    eng->fn_wdec_embed    = gf("asr_whisper_dec_embed_f32");
    eng->fn_causal_mask_attn = gf("asr_causal_mask_attn_f16");
    eng->fn_cross_kv_scatter = gf("asr_cross_kv_scatter_f16");
    eng->fn_cross_attn    = gf("asr_cross_attn_f16");
    eng->fn_cross_attn_splitk = gf("asr_cross_attn_splitk_dh64_f16");
    eng->fn_cross_attn_reduce = gf("asr_cross_attn_reduce_dh64_f16");
    eng->fn_mean_pool     = gf("asr_mean_pool_f32_to_f16");
    eng->fn_greedy_init   = gf("asr_whisper_greedy_init");
    eng->fn_gather_last_tok = gf("asr_gather_last_tok_f16");
    eng->fn_pool_rows     = gf("asr_pool_rows_f32");
    eng->fn_pool_head     = gf("asr_pool_head");
    eng->fn_res_norm_w1   = gf("asr_res_norm_w1_f16");
    eng->fn_dec_ln_q      = gf("asr_dec_ln_q_f16");
    eng->fn_dec_ln_qkv    = gf("asr_dec_ln_qkv_f16");
    eng->fn_dec_ln_fc1    = gf("asr_dec_ln_fc1_f16");
    eng->fn_dec_attn      = gf("asr_dec_attn_f16");
    eng->fn_greedy_head   = gf("asr_greedy_head_f16");
    eng->fn_greedy_scan   = gf("asr_greedy_scan_f32");
    eng->fn_time_rules    = gf("asr_time_rules_f32");
    eng->fn_greedy_commit = gf("asr_greedy_commit");
    eng->fn_beam_self_attn = gf("asr_beam_self_attn_f16");
    eng->fn_beam_cross_attn = gf("asr_beam_cross_attn_f16");
    eng->fn_beam_topk     = gf("asr_beam_topk_f32");
    eng->fn_beam_commit   = gf("asr_beam_commit");
    eng->fn_pack4         = gf("asr_pack4");
    eng->fn_cross_kv_scatter4 = gf("asr_cross_kv_scatter4_f16");
    eng->fn_draft_embed   = gf("asr_draft_embed");
    eng->fn_draft_begin   = gf("asr_draft_begin");
    eng->fn_draft_self_attn = gf("asr_draft_self_attn");
    eng->fn_draft_cross_attn = gf("asr_draft_cross_attn");
    eng->fn_draft_commit  = gf("asr_draft_commit");
    eng->fn_pass_embed    = gf("asr_pass_embed");
    eng->fn_pass_self_attn_f32 = gf("asr_pass_self_attn_f32");
    eng->fn_pass_self_attn_f16 = gf("asr_pass_self_attn_f16");
    eng->fn_pass_cross_attn_f32 = gf("asr_pass_cross_attn_f32");
    eng->fn_pass_cross_attn_f16 = gf("asr_pass_cross_attn_f16");
    eng->fn_pass_rows     = gf("asr_pass_rows");
    // The products of these passes need the matrix instructions of Turing.
    for (auto [fn, name] : { std::pair<CUfunction*, const char*>{ &eng->fn_draft_f16, "asr_draft_product_f16" }, { &eng->fn_draft_gelu, "asr_draft_product_gelu" },
                             { &eng->fn_draft_add, "asr_draft_product_add" }, { &eng->fn_draft_head, "asr_draft_head" },
                             { &eng->fn_pass_product, "asr_pass_product" } })
        *fn = tfcuda::find_kernel(eng->ctx, eng->mod, name);

    const auto& c = eng->cfg;
    eng->stem1_w = eng->off("stem1.w"); eng->stem1_b = eng->off("stem1.b");
    eng->stem2_w = eng->off("stem2.w"); eng->stem2_b = eng->off("stem2.b");
    if (eng->missing_key.empty() && eng->fn_pack_c1d) {
        auto pack_stem = [&](uint64_t w_off, int Co, int Ci, int K) -> void* {
            if ((Ci & 3) != 0 || (Co & 3) != 0) return nullptr;
            size_t n = (size_t)Co * Ci * K;
            void* dst = nullptr;
            std::string err;
            if (!alloc_dev(dst, n * 2, err)) return nullptr;
            const void* src = eng->wptr(w_off);
            void* pa[] = { &src, &dst, &Co, &Ci, &K };
            eng->launch(eng->fn_pack_c1d, (uint32_t)((n + 255) / 256), 1, 1, 256, 1, 1, pa);
            return dst;
        };
        eng->d_stem1_w16 = pack_stem(eng->stem1_w, c.enc_d, c.n_mels, 3);
        eng->d_stem2_w16 = pack_stem(eng->stem2_w, c.enc_d, c.enc_d, 3);
        if (tfcuda::synchronize(eng->ctx) != cudaSuccess) {
            g_last_error = "Failed to pre-pack asr_ext stem weights";
            tf_asr_ext_destroy(eng);
            return nullptr;
        }
    }
    if (c.enc_has_pos) eng->enc_pos = eng->off("enc.pos");

    eng->enc_layers.resize((size_t)c.enc_layers);
    for (int i = 0; i < c.enc_layers; ++i) {
        std::string p = "enc.L" + std::to_string(i) + ".";
        auto& lo = eng->enc_layers[i];
        lo.attn_ln_w = eng->off(p + "attn_ln.w"); lo.attn_ln_b = eng->off(p + "attn_ln.b");
        lo.qkv_w = eng->off(p + "qkv.w"); lo.qkv_b = eng->off(p + "qkv.b");
        lo.out_w = eng->off(p + "out.w"); lo.out_b = eng->off(p + "out.b");
        lo.ff2_ln_w = eng->off(p + "ff2_ln.w"); lo.ff2_ln_b = eng->off(p + "ff2_ln.b");
        lo.ff2_w1 = eng->off(p + "ff2.w1"); lo.ff2_b1 = eng->off(p + "ff2.b1");
        lo.ff2_w2 = eng->off(p + "ff2.w2"); lo.ff2_b2 = eng->off(p + "ff2.b2");
        if (c.mode == MODE_CONFORMER_CTC) {
            lo.ff1_ln_w = eng->off(p + "ff1_ln.w"); lo.ff1_ln_b = eng->off(p + "ff1_ln.b");
            lo.ff1_w1 = eng->off(p + "ff1.w1"); lo.ff1_b1 = eng->off(p + "ff1.b1");
            lo.ff1_w2 = eng->off(p + "ff1.w2"); lo.ff1_b2 = eng->off(p + "ff1.b2");
            lo.conv_ln_w = eng->off(p + "conv_ln.w"); lo.conv_ln_b = eng->off(p + "conv_ln.b");
            lo.pw1_w = eng->off(p + "pw1.w"); lo.pw1_b = eng->off(p + "pw1.b");
            lo.dw_w  = eng->off(p + "dw.w");  lo.dw_b  = eng->off(p + "dw.b");
            lo.pw2_w = eng->off(p + "pw2.w"); lo.pw2_b = eng->off(p + "pw2.b");
            lo.final_ln_w = eng->off(p + "final_ln.w"); lo.final_ln_b = eng->off(p + "final_ln.b");
            auto make_half_b = [&](uint64_t bo) -> void* {
                if (!eng->missing_key.empty() || !eng->fn_scale_f32) return nullptr;
                void* dst = nullptr;
                std::string err;
                if (!alloc_dev(dst, (size_t)c.enc_d * sizeof(float), err)) return nullptr;
                const void* src = eng->wptr(bo);
                float half_s = 0.5f;
                int nd = c.enc_d;
                void* pa[] = { &src, &dst, &half_s, &nd };
                eng->launch(eng->fn_scale_f32, (uint32_t)((nd + 255) / 256), 1, 1, 256, 1, 1, pa);
                return dst;
            };
            eng->d_half_ff1_b2.push_back(make_half_b(lo.ff1_b2));
            eng->d_half_ff2_b2.push_back(make_half_b(lo.ff2_b2));
        }
    }
    if (eng->missing_key.empty() && c.mode == MODE_CONFORMER_CTC) {
        if (tfcuda::synchronize(eng->ctx) != cudaSuccess) {
            g_last_error = "Failed to pre-scale asr_ext half biases";
            tf_asr_ext_destroy(eng);
            return nullptr;
        }
    }

    if (c.mode == MODE_CONFORMER_CTC) {
        eng->ctc_w = eng->off("ctc.w"); eng->ctc_b = eng->off("ctc.b");
    } else if (c.mode == MODE_VOXTRAL) {
        eng->enc_ln_w = eng->off("enc.ln.w"); eng->enc_ln_b = eng->off("enc.ln.b");
        eng->proj1_w = eng->off("proj1.w"); eng->proj1_b = eng->off("proj1.b");
        eng->proj2_w = eng->off("proj2.w"); eng->proj2_b = eng->off("proj2.b");
        eng->dec_layers.resize((size_t)c.dec_layers);
        for (int i = 0; i < c.dec_layers; ++i) {
            std::string p = "dec.L" + std::to_string(i) + ".";
            auto& lo = eng->dec_layers[i];
            lo.ln1_w = eng->off(p + "ln1.w"); lo.qkv_w = eng->off(p + "qkv.w"); lo.out_w = eng->off(p + "out.w");
            lo.ln2_w = eng->off(p + "ln2.w"); lo.fc1_w = eng->off(p + "fc1.w"); lo.fc2_w = eng->off(p + "fc2.w");
        }
        eng->dec_final_ln = eng->off("dec.final_ln.w");
        eng->dec_lm_w = eng->off("dec.lm_head.w");
    } else if (c.mode == MODE_HF_WHISPER) {
        eng->enc_ln_w = eng->off("enc.ln.w"); eng->enc_ln_b = eng->off("enc.ln.b");
        if (c.has_decoder) {
            eng->dec_tok_emb = eng->off("dec.tok_emb");
            eng->dec_pos_emb = eng->off("dec.pos_emb");
            eng->wdec_layers.resize((size_t)c.dec_layers);
            for (int i = 0; i < c.dec_layers; ++i) {
                std::string p = "dec.L" + std::to_string(i) + ".";
                auto& lo = eng->wdec_layers[i];
                lo.self_ln_w  = eng->off(p + "self_ln.w");  lo.self_ln_b  = eng->off(p + "self_ln.b");
                lo.self_qkv_w = eng->off(p + "self_qkv.w"); lo.self_qkv_b = eng->off(p + "self_qkv.b");
                lo.self_out_w = eng->off(p + "self_out.w"); lo.self_out_b = eng->off(p + "self_out.b");
                lo.cross_ln_w = eng->off(p + "cross_ln.w"); lo.cross_ln_b = eng->off(p + "cross_ln.b");
                lo.cross_q_w  = eng->off(p + "cross_q.w");  lo.cross_q_b  = eng->off(p + "cross_q.b");
                lo.cross_kv_w = eng->off(p + "cross_kv.w"); lo.cross_kv_b = eng->off(p + "cross_kv.b");
                lo.cross_out_w = eng->off(p + "cross_out.w"); lo.cross_out_b = eng->off(p + "cross_out.b");
                lo.ffn_ln_w   = eng->off(p + "ffn_ln.w");   lo.ffn_ln_b   = eng->off(p + "ffn_ln.b");
                lo.fc1_w      = eng->off(p + "fc1.w");      lo.fc1_b      = eng->off(p + "fc1.b");
                lo.fc2_w      = eng->off(p + "fc2.w");      lo.fc2_b      = eng->off(p + "fc2.b");
            }
            eng->dec_final_ln   = eng->off("dec.final_ln.w");
            eng->dec_final_ln_b = eng->off("dec.final_ln.b");
            if (c.has_lm_head) eng->dec_lm_w = eng->off("dec.lm_head.w");
        }
        if (c.has_cls_head) {
            eng->cls_proj_w = eng->off("cls.proj.w"); eng->cls_proj_b = eng->off("cls.proj.b");
            eng->cls_head_w = eng->off("cls.head.w"); eng->cls_head_b = eng->off("cls.head.b");
        }
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing tensor: " + eng->missing_key;
        tf_asr_ext_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

int tf_asr_ext_forward_ctc(void* h, const float* mel, int B, int T_in, float* logits, int* ids, int* out_T, double* ms) {
    if (!h || !mel) return -1;
    TFCUDA_GUARD_CALL(static_cast<AsrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AsrExtCudaEngine*>(h)->forward_ctc(mel, B, T_in, logits, ids, out_T, ms);
}

int tf_asr_ext_forward_voxtral(void* h, const float* mel, int B, int T_in, float* logits, int* out_S, double* ms) {
    if (!h || !mel || !logits) return -1;
    TFCUDA_GUARD_CALL(static_cast<AsrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AsrExtCudaEngine*>(h)->forward_voxtral(mel, B, T_in, logits, out_S, ms);
}

int tf_asr_ext_whisper_encode_device(void* h, const void* mel_ncl, int mel_is_f16, int B, int T_in,
                                     void* out_enc, int out_is_f16, void* stream, int* out_T, double* ms) {
    if (!h || !mel_ncl || !out_enc) return -1;
    TFCUDA_GUARD_CALL(static_cast<AsrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AsrExtCudaEngine*>(h)->whisper_encode_device(
        mel_ncl, mel_is_f16, B, T_in, out_enc, out_is_f16, static_cast<cudaStream_t>(stream), out_T, ms);
}

int tf_asr_ext_whisper_forward_device(void* h, const void* mel_ncl, int mel_is_f16,
                                      const void* enc_in, int enc_in_is_f16,
                                      int B, int T_in, const void* dec_ids, const void* dec_mask, int S_dec,
                                      void* out_main, void* out_enc, int out_is_f16, int want_logits,
                                      void* stream, double* ms) {
    if (!h || !dec_ids || !out_main) return -1;
    TFCUDA_GUARD_CALL(static_cast<AsrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AsrExtCudaEngine*>(h)->whisper_forward_device(
        mel_ncl, mel_is_f16, enc_in, enc_in_is_f16, B, T_in, dec_ids, dec_mask, S_dec,
        out_main, out_enc, out_is_f16, want_logits, static_cast<cudaStream_t>(stream), ms);
}

int tf_asr_ext_whisper_generate_device_ex(void* h, const void* mel_ncl, int mel_is_f16, int B, int T_in, int beams, float length_penalty,
                                       const int* prompt_ids, int prompt_len, int max_new_tokens,
                                       int eos_id, int pad_id,
                                       const int* suppress_ids, int n_suppress,
                                       const int* begin_suppress_ids, int n_begin_suppress,
                                       const int* language_ids, int n_languages, int first_time, int latest_start,
                                       int* out_ids, int* out_len, void* stream, double* ms) {
    if (!h || !mel_ncl || !prompt_ids || !out_ids || beams < 1) return -1;
    TFCUDA_GUARD_CALL(static_cast<AsrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AsrExtCudaEngine*>(h)->whisper_generate_device(
        mel_ncl, mel_is_f16, B, T_in, beams, length_penalty, prompt_ids, prompt_len, max_new_tokens, eos_id, pad_id,
        suppress_ids, n_suppress, begin_suppress_ids, n_begin_suppress, language_ids, n_languages, { first_time, latest_start }, out_ids, out_len,
        static_cast<cudaStream_t>(stream), ms);
}

int tf_asr_ext_whisper_draft_rounds(void* h) { return h ? static_cast<AsrExtCudaEngine*>(h)->draft_rounds : -1; }

int tf_asr_ext_whisper_classify_device(void* h, const void* mel_ncl, int mel_is_f16, int B, int T_in,
                                       void* out_logits, int out_is_f16, void* stream, double* ms) {
    if (!h || !mel_ncl || !out_logits) return -1;
    TFCUDA_GUARD_CALL(static_cast<AsrExtCudaEngine*>(h), g_last_error, -1)
    return static_cast<AsrExtCudaEngine*>(h)->whisper_classify_device(
        mel_ncl, mel_is_f16, B, T_in, out_logits, out_is_f16, static_cast<cudaStream_t>(stream), ms);
}

} // extern "C"
