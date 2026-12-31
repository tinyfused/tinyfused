// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Canary engine (tf_canary_engine.cpp)
// FastConformer encoder + Pre-LN ReLU Transformer decoder ASR / speech translation.
// libcuda + libcudart + libnvrtc + libcublasLt only (no PyTorch / NeMo / ONNX / TensorRT).
//
//   - Consumes the SAME `.tfw` + `.tfw.json` the Metal engine reads (enc_quant = fp16 packs).
//   - Encoder: cuBLASLt GEMMs (pinned per-shape autotuner + disk cache) + fused bias / LayerNorm /
//     SiLU / GLU / depthwise kernels + Tensor Core RelPos FlashAttention-2; the whole encode for a
//     given audio length is captured into ONE CUDA Graph after its first (eager, autotuning) run.
//   - Decoder: core warp-parallel GEMVs (FP16 / zero-I2F Q8_g32 / BF12 2-plane + CSR escapes) +
//     canary Dh = 128 self / split-K cross attention; K decode steps per CUDA Graph replay, the
//     host reads only the 64-byte DecState header between replays.
//   - Hypotheses are ranked on the host with the HF score: sum(log p) / generated_len ** lp.

#include "tf_cuda_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static thread_local std::string g_last_error;

constexpr int kMaxBeams    = 8;
constexpr int kMaxDecCtx   = 1024;
constexpr int kMaxFinHyp   = 16;
constexpr int kXAttnSplit  = 8;
constexpr int kXAttnPart   = 130;
constexpr int kMaxPrompt   = 64;
constexpr int kMaxDecRows  = 64;
constexpr int kPrePosMaxT  = 512;
constexpr int kMaxFeatureFrames = 8 * kPrePosMaxT;
constexpr int kPrePosLen   = 2 * kPrePosMaxT - 1;
constexpr int kD           = 1024;
constexpr int kH           = 8;
constexpr int kDh          = 128;
constexpr size_t kMaxGraphs = 48;

// Must match DecState in tf_transformer_dec_cuda.cuh byte-for-byte.
struct DecState {
    int pos;
    int step;
    int max_steps;
    int prompt_len;
    int beam_size;
    int active_beams;
    int done;
    int n_finished;
    int target_finished;
    float length_penalty;
    int eos_id;
    int no_repeat_ngram;
    int forced_bos_id;
    int ping;
    int best_fin_idx;
    int enc_len;
    int   cur_tok[kMaxBeams];
    float beam_score[kMaxBeams];
    int   seq_len[kMaxBeams];
    float fin_score[kMaxFinHyp];
    float fin_cum_lp[kMaxFinHyp];
    int   fin_len[kMaxFinHyp];
    int    out_tokens[2][kMaxBeams][kMaxDecCtx];
    int    fin_tokens[kMaxFinHyp][kMaxDecCtx];
    int8_t kv_map[2][kMaxBeams][kMaxDecCtx];
};
constexpr size_t kStateHeaderBytes = 16 * sizeof(int);

struct DecEmbedLnParams { int D, M, pos_offset, is_prefill, do_ln; float eps; };
struct DecNormParams { int D, M, norm_type, is_prefill; float eps; };
struct DecGemvParams { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off; };
struct FilterParams { int vocab; int forced_eos_at_max; };  // tf_transformer_dec_cuda.cuh
struct CnMelParams { int n_samples, n_frames, win_len, hop_len, n_mels; float preemph; };
struct CnSubConvParams { int T_in, F_in, T_out, F_out, C; };
struct CnSelfAttnParams { int D, H, max_ctx, is_prefill, M; float scale; };
struct CnCrossAttnParams { int D, H, is_prefill, M, xkv_q8; float scale; };

struct EncLayer {
    uint64_t norm_ff1_w, norm_ff1_b, ff1_w1, ff1_b1, ff1_w2, ff1_b2;
    uint64_t norm_att_w, norm_att_b, attn_qkv, attn_qkv_b, attn_pos, attn_out, attn_out_b, attn_u, attn_v;
    uint64_t norm_conv_w, norm_conv_b, conv_pw1, conv_pw1_b, conv_dw_w, conv_dw_b, conv_pw2, conv_pw2_b;
    uint64_t norm_ff2_w, norm_ff2_b, ff2_w1, ff2_b1, ff2_w2, ff2_b2, norm_out_w, norm_out_b;
};

struct DecMat { uint64_t f16 = 0, q8 = 0, s8 = 0, b = 0; };

struct DecLayer {
    uint64_t sa_ln_w, sa_ln_b, xa_ln_w, xa_ln_b, mlp_ln_w, mlp_ln_b, xa_kv_f16, xa_kv_b;
    DecMat sa_qkv, sa_out, xa_q, xa_out, fc1, fc2;
};

// BF12: sign+7-bit mantissa plane + 4-bit relative exponent plane + CSR FP16 escape list.
struct Bf12Weight {
    int N = 0, K = 0;
    uint32_t exp_base = 0, n_esc = 0;
    void* d_sm = nullptr;
    void* d_ex = nullptr;
    void* d_eoff = nullptr;
    void* d_ekv = nullptr;
    size_t bytes = 0;
};

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }
static inline void free_pin(void*& p) { if (p) { cudaFreeHost(p); p = nullptr; } }

static int cap_idx_for(int m) { return m <= 1 ? 0 : (m <= 3 ? 1 : (m <= 5 ? 2 : 3)); }
static int cap_val_for(int idx) { static const int caps[4] = { 1, 3, 5, 8 }; return caps[idx]; }
static int conv_out(int n) { return (n - 1) / 2 + 1; }  // k = 3, stride 2, pad 1

struct CanaryCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;
    mutable std::string missing_key;
    bool ok = true;  // sticky launch / GEMM status of the current call

    // Config
    int n_fft = 512, win_length = 400, hop_length = 160, n_mels = 128, sub_c = 256;
    int n_enc = 0, d_ff_enc = 0, conv_k = 9, scale_input = 0, has_enc_proj = 0;
    int n_dec = 0, d_ff_dec = 0, vocab = 0, max_pos = 0, eos_id = 3;
    int has_dec_q8 = 0, bf12_ready = 0;
    float preemph = 0.97f, eps = 1e-5f;

    // Weights
    uint64_t o_mel_fb = 0;
    uint64_t o_c0_w = 0, o_c0_b = 0, o_c2_w = 0, o_c2_b = 0, o_c3_w = 0, o_c3_b = 0;
    uint64_t o_c5_w = 0, o_c5_b = 0, o_c6_w = 0, o_c6_b = 0, o_pre_out_w = 0, o_pre_out_b = 0;
    std::vector<EncLayer> enc_L;
    uint64_t o_embed = 0, o_dec_pos = 0, o_emb_ln_w = 0, o_emb_ln_b = 0, o_norm_w = 0, o_norm_b = 0;
    DecMat proj_out;
    std::vector<DecLayer> dec_L;
    std::unordered_map<uint64_t, Bf12Weight> bf12;

    // Kernels: encoder (canary) + decoder (core + canary)
    CUfunction fn_mel_stft = nullptr, fn_mel_norm = nullptr, fn_sub_c0 = nullptr, fn_sub_dw = nullptr;
    CUfunction fn_bias_relu = nullptr, fn_sub_tr = nullptr, fn_add_bias_ln = nullptr, fn_ln_out_fused = nullptr;
    CUfunction fn_bias_silu = nullptr, fn_bias_glu = nullptr, fn_dwconv = nullptr, fn_rel_pos = nullptr;
    CUfunction fn_pos_heads = nullptr, fn_flash = nullptr, fn_xkv_f16 = nullptr, fn_xkv_q8 = nullptr;
    CUfunction fn_self_attn = nullptr, fn_xattn_split[4] = {}, fn_xattn_reduce = nullptr, fn_relu = nullptr;
    CUfunction fn_embed_ln = nullptr, fn_dec_norm = nullptr, fn_topk = nullptr, fn_commit = nullptr;
    CUfunction fn_gemv_f16[4] = {}, fn_gemv_q8[4] = {}, fn_gemv_bf12[4] = {};
    CUfunction fn_bf12_hist = nullptr, fn_bf12_count = nullptr, fn_bf12_pack = nullptr;

    // Persistent device buffers
    void* d_attn_bias = nullptr;  // [n_enc][3][1024]: pos_bias_u + q_b, pos_bias_v + q_b, v_b
    void* d_pos_cache = nullptr;  // [n_enc][8][kPrePosLen][128] f16
    void *d_self_K = nullptr, *d_self_V = nullptr;
    size_t self_kv_layer_bytes = 0;
    void *d_dec_res = nullptr, *d_dec_norm = nullptr, *d_dec_q = nullptr, *d_dec_attn = nullptr, *d_dec_ff = nullptr;
    void *d_xattn_part = nullptr, *d_logits = nullptr, *d_cand_lp = nullptr, *d_cand_tok = nullptr;
    void *d_state = nullptr, *h_state_pin = nullptr, *d_dec_prompt = nullptr, *h_dec_prompt_pin = nullptr;

    // Shape-dependent encoder buffers (grown on demand; growth drops every captured graph)
    size_t cap_input = 0;
    int cap_mel = 0, cap_sub = 0, cap_t3 = 0, cap_lpos = 0;
    void *d_audio = nullptr, *h_input_pin = nullptr, *d_mel_raw = nullptr, *d_mel_norm = nullptr;
    void *d_sub_a = nullptr, *d_sub_b = nullptr, *d_res = nullptr, *d_xnorm = nullptr, *d_ff = nullptr, *d_attn = nullptr;
    void *d_pos_emb = nullptr, *d_pos_p = nullptr;
    void *d_xK = nullptr, *d_xV = nullptr, *d_xKq = nullptr, *d_xVq = nullptr, *d_xKs = nullptr, *d_xVs = nullptr;
    size_t xkv_f16_layer = 0, xkv_q8_layer = 0, xkv_s8_layer = 0;
    int ff_width = 0;
    std::unordered_set<uint64_t> enc_seen;

    int last_enc_len = 0;
    int last_xkv_q8 = 0;

    mutable std::string span_error;

    uint64_t off(const std::string& k, size_t nbytes = 0) const {
        uint64_t o = tfcuda::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        if (!weights.range_ok(o, nbytes)) {
            if (span_error.empty()) {
                span_error = "Tensor '" + k + "' span [" + std::to_string(o) + ", +" +
                             std::to_string(nbytes) + ") exceeds .tfw size (" +
                             std::to_string(weights.size_bytes) + " B)";
            }
            return 0;
        }
        return o;
    }
    uint64_t off_opt(const std::string& k, size_t nbytes = 0) const {
        auto it = offsets.find(k);
        if (it == offsets.end()) return 0;
        uint64_t o = it->second;
        if (!weights.range_ok(o, nbytes)) {
            if (span_error.empty()) {
                span_error = "Tensor '" + k + "' span [" + std::to_string(o) + ", +" +
                             std::to_string(nbytes) + ") exceeds .tfw size (" +
                             std::to_string(weights.size_bytes) + " B)";
            }
            return 0;
        }
        return o;
    }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void fail(const std::string& msg) {
        if (ok) g_last_error = msg;
        ok = false;
    }

    void L(CUfunction fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, void** args) {
        if (!ok) return;
        CUresult r = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, (CUstream)ctx.stream, args, nullptr);
        if (r != CUDA_SUCCESS) {
            const char* s = nullptr;
            cuGetErrorString(r, &s);
            fail(std::string("cuLaunchKernel failed: ") + (s ? s : "unknown"));
        }
    }

    // Row-major C[M, N] = alpha * A[M, K] @ W[N, K]^T + beta * C (FP16 inputs, FP32 accumulation)
    void G(int M, int N, int K, const void* A, const void* W, void* C, bool c_f32, float alpha = 1.0f, float beta = 0.0f) {
        if (!ok) return;
        if (!tfcuda::lt_gemm(ctx, M, N, K, false, true, CUDA_R_16F, A, K, CUDA_R_16F, W, K,
                             c_f32 ? CUDA_R_32F : CUDA_R_16F, C, N, alpha, beta)) {
            fail("cuBLASLt GEMM failed: " + ctx.last_error);
        }
    }

    bool sync_ok(const char* what) {
        cudaError_t ce = cudaStreamSynchronize(ctx.stream);
        if (ce != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(ce));
        return ok;
    }

    // ---------------------------------------------------------------------------------
    // Create
    // ---------------------------------------------------------------------------------
    bool parse_manifest(const std::string& json_path, std::unordered_map<std::string, double>& cfg, std::string& enc_quant) {
        tfcuda::JsonVal root;
        if (!tfcuda::parse_json_file(json_path, root, g_last_error) || root.type != tfcuda::JsonVal::J_OBJ) {
            if (g_last_error.empty()) g_last_error = "Invalid JSON in " + json_path;
            return false;
        }
        const tfcuda::JsonVal* c = root.get("config");
        const tfcuda::JsonVal* o = root.get("offsets");
        if (!c || !o || c->type != tfcuda::JsonVal::J_OBJ || o->type != tfcuda::JsonVal::J_OBJ) {
            g_last_error = "Manifest missing config/offsets";
            return false;
        }
        for (const auto& kv : c->oval) cfg[kv.first] = kv.second->as_double(0.0);
        for (const auto& kv : o->oval) offsets[kv.first] = kv.second->as_u64(0);
        const tfcuda::JsonVal* eq = root.get("enc_quant");
        enc_quant = (eq && eq->type == tfcuda::JsonVal::J_STR) ? eq->sval : "fp16";
        return true;
    }

    bool init(const char* canary_cuh_in, const char* dec_cuh_in, const char* tfw_in) {
        if (!tfw_in || !tfw_in[0]) { g_last_error = "Null or empty tfw_path"; return false; }
        std::string tfw_path(tfw_in);
        std::string canary_cuh = (canary_cuh_in && canary_cuh_in[0]) ? std::string(canary_cuh_in)
                                 : tfcuda::resolve_shader_path("tf_canary_cuda.cuh", "canary");
        std::string dec_cuh = (dec_cuh_in && dec_cuh_in[0]) ? std::string(dec_cuh_in)
                              : tfcuda::resolve_shader_path("tf_transformer_dec_cuda.cuh", "canary");
        if (canary_cuh.empty() || dec_cuh.empty()) { g_last_error = "Failed to resolve Canary CUDA shader files"; return false; }

        std::unordered_map<std::string, double> cfg;
        std::string enc_quant;
        if (!parse_manifest(tfw_path + ".json", cfg, enc_quant)) return false;
        auto gi = [&](const char* k, int def) { auto it = cfg.find(k); return it == cfg.end() ? def : (int)it->second; };
        auto gf = [&](const char* k, double def) { auto it = cfg.find(k); return (float)(it == cfg.end() ? def : it->second); };
        n_fft = gi("n_fft", 512); win_length = gi("win_length", 400); hop_length = gi("hop_length", 160);
        n_mels = gi("n_mels", 128); sub_c = gi("subsampling_channels", 256); preemph = gf("preemph", 0.97);
        n_enc = gi("enc_layers", 0); d_ff_enc = gi("enc_ffn", 0); conv_k = gi("conv_kernel_size", 9);
        scale_input = gi("scale_input", 0); has_enc_proj = gi("has_enc_proj", 0);
        n_dec = gi("dec_layers", 0); d_ff_dec = gi("dec_ffn", 0); vocab = gi("vocab_size", 0);
        max_pos = gi("max_pos", 0); eos_id = gi("eos_token_id", 3); has_dec_q8 = gi("has_dec_q8", 0);
        eps = gf("eps", 1e-5);
        if (enc_quant != "fp16") {
            g_last_error = "CUDA Canary needs an enc_quant=fp16 pack (tensor-core encoder); got enc_quant=" + enc_quant;
            return false;
        }
        if (has_enc_proj != 0) { g_last_error = "CUDA Canary does not support encoder_decoder_proj checkpoints"; return false; }
        if (n_fft != 512 || win_length <= 0 || win_length > 512 || hop_length <= 0 || conv_k != 9 ||
            n_mels <= 0 || (n_mels % 8) != 0 || n_mels > 256 || sub_c <= 0 || (sub_c % 4) != 0 ||
            gi("enc_d_model", 0) != kD || gi("enc_heads", 0) != kH || gi("enc_head_dim", 0) != kDh ||
            gi("dec_d_model", 0) != kD || gi("dec_heads", 0) != kH || gi("dec_head_dim", 0) != kDh ||
            n_enc <= 0 || n_dec <= 0 || d_ff_enc <= 0 || (d_ff_enc % 4) != 0 || d_ff_dec <= 0 || (d_ff_dec % 32) != 0 ||
            vocab <= 0 || max_pos <= 1 || max_pos > kMaxDecCtx) {
            g_last_error = "Unsupported Canary model dimensions for the CUDA engine (needs D=1024, H=8, Dh=128)";
            return false;
        }

        if (!tfcuda::init_context(ctx, 0, 32)) { g_last_error = ctx.last_error; return false; }
        // The RelPos FlashAttention-2 body uses ldmatrix + mma.sync (sm_75+ Turing compat, sm_80+ native).
        if (ctx.sm_arch < 75) {
            g_last_error = "Canary CUDA engine requires compute capability >= 7.5 (Turing+); found sm_" +
                           std::to_string(ctx.sm_arch) + " (" + ctx.device_name + ")";
            return false;
        }

        std::string s_dec = tfcuda::read_text_file_str(dec_cuh);
        std::string s_cn = tfcuda::read_text_file_str(canary_cuh);
        if (s_dec.empty() || s_cn.empty()) { g_last_error = "Failed to read Canary CUDA .cuh sources"; return false; }
        mod = tfcuda::compile_or_load_module(ctx, "tf_canary", s_dec + "\n" + s_cn, {}, false);
        if (!mod) { g_last_error = ctx.last_error; return false; }
        if (!tfcuda::load_tfw_raw(ctx, tfw_path, weights)) { g_last_error = ctx.last_error; return false; }
        if (!bind_kernels() || !bind_weights()) return false;
        if (!alloc_fixed() || !fold_attention_biases() || !build_pos_cache()) return false;
        const char* dis = std::getenv("TF_CUDA_DISABLE_BF12");
        if (!(dis && dis[0] && std::strcmp(dis, "0") != 0)) {
            if (!build_bf12()) return false;
        }
        tfcuda::flush_autotune_cache(ctx);
        return true;
    }

    bool bind_kernels() {
        auto gk = [&](const char* n) { return tfcuda::get_kernel(ctx, mod, n); };
        fn_mel_stft = gk("cn_mel_stft");          fn_mel_norm = gk("cn_mel_norm");
        fn_sub_c0 = gk("cn_sub_conv0_relu");      fn_sub_dw = gk("cn_sub_dw");
        fn_bias_relu = gk("cn_add_bias_relu_f16"); fn_sub_tr = gk("cn_sub_transpose");
        fn_add_bias_ln = gk("cn_add_bias_ln_f16"); fn_ln_out_fused = gk("cn_add_bias_ln_out_fused");
        fn_bias_silu = gk("cn_bias_silu_f16");    fn_bias_glu = gk("cn_bias_glu_f16");
        fn_dwconv = gk("cn_dwconv1d_k9_silu");    fn_rel_pos = gk("cn_rel_pos_emb");
        fn_pos_heads = gk("cn_pos_to_heads");     fn_flash = gk("cn_relpos_flash_attn_128");
        fn_xkv_f16 = gk("cn_xkv_split_f16");      fn_xkv_q8 = gk("cn_xkv_split_q8");
        fn_self_attn = gk("cn_dec_self_attn_d128");
        fn_xattn_reduce = gk("cn_dec_cross_attn_reduce_d128");
        fn_relu = gk("cn_dec_relu_f32");
        fn_embed_ln = gk("tf_dec_embed_ln");      fn_dec_norm = gk("tf_dec_norm");
        fn_topk = gk("tf_fl_logits_filter_topk"); fn_commit = gk("tf_fl_beam_commit");
        fn_bf12_hist = gk("tf_compress_f16_to_bf12_hist");
        fn_bf12_count = gk("tf_compress_f16_to_bf12_count");
        fn_bf12_pack = gk("tf_compress_f16_to_bf12_pack");
        bool all = fn_mel_stft && fn_mel_norm && fn_sub_c0 && fn_sub_dw && fn_bias_relu && fn_sub_tr &&
                   fn_add_bias_ln && fn_ln_out_fused && fn_bias_silu && fn_bias_glu && fn_dwconv && fn_rel_pos &&
                   fn_pos_heads && fn_flash && fn_xkv_f16 && fn_xkv_q8 && fn_self_attn && fn_xattn_reduce &&
                   fn_relu && fn_embed_ln && fn_dec_norm && fn_topk && fn_commit &&
                   fn_bf12_hist && fn_bf12_count && fn_bf12_pack;
        for (int c = 0; c < 4; ++c) {
            char buf[64];
            int cap = cap_val_for(c);
            std::snprintf(buf, sizeof(buf), "cn_dec_cross_attn_split_d128_b%d", cap); fn_xattn_split[c] = gk(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_f16_b%d_b", cap);            fn_gemv_f16[c] = gk(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_q8_b%d_b", cap);             fn_gemv_q8[c] = gk(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_bf12_b%d_b", cap);           fn_gemv_bf12[c] = gk(buf);
            all = all && fn_xattn_split[c] && fn_gemv_f16[c] && fn_gemv_q8[c] && fn_gemv_bf12[c];
        }
        if (!all) { g_last_error = "Missing Canary CUDA kernel: " + ctx.last_error; return false; }
        return true;
    }

    bool bind_weights() {
        const size_t n_freq = (size_t)(n_fft / 2 + 1);
        const size_t sub_flat = (size_t)sub_c * (size_t)(n_mels / 8);
        const size_t D = (size_t)kD, Fe = (size_t)d_ff_enc, Fd = (size_t)d_ff_dec, V = (size_t)vocab;
        o_mel_fb = off("mel_fb", (size_t)n_mels * n_freq * 4u);
        o_c0_w = off("pre.conv0.w", (size_t)sub_c * 9u * 4u); o_c0_b = off("pre.conv0.b", (size_t)sub_c * 4u);
        o_c2_w = off("pre.conv2.w", (size_t)sub_c * 9u * 4u); o_c2_b = off("pre.conv2.b", (size_t)sub_c * 4u);
        o_c3_w = off("pre.conv3.w", (size_t)sub_c * (size_t)sub_c * 2u); o_c3_b = off("pre.conv3.b", (size_t)sub_c * 4u);
        o_c5_w = off("pre.conv5.w", (size_t)sub_c * 9u * 4u); o_c5_b = off("pre.conv5.b", (size_t)sub_c * 4u);
        o_c6_w = off("pre.conv6.w", (size_t)sub_c * (size_t)sub_c * 2u); o_c6_b = off("pre.conv6.b", (size_t)sub_c * 4u);
        o_pre_out_w = off("pre.out.w", D * sub_flat * 2u);    o_pre_out_b = off("pre.out.b", D * 4u);
        enc_L.resize((size_t)n_enc);
        for (int i = 0; i < n_enc; ++i) {
            std::string p = "enc.L" + std::to_string(i) + ".";
            EncLayer& e = enc_L[(size_t)i];
            e.norm_ff1_w = off(p + "norm_ff1.w", D * 4u);       e.norm_ff1_b = off(p + "norm_ff1.b", D * 4u);
            e.ff1_w1 = off(p + "ff1.w1", Fe * D * 2u);          e.ff1_b1 = off(p + "ff1.b1", Fe * 4u);
            e.ff1_w2 = off(p + "ff1.w2", D * Fe * 2u);          e.ff1_b2 = off(p + "ff1.b2", D * 4u);
            e.norm_att_w = off(p + "norm_att.w", D * 4u);       e.norm_att_b = off(p + "norm_att.b", D * 4u);
            e.attn_qkv = off(p + "attn.qkv", 3u * D * D * 2u);  e.attn_qkv_b = off(p + "attn.qkv.b", 3u * D * 4u);
            e.attn_pos = off(p + "attn.pos", D * D * 2u);
            e.attn_out = off(p + "attn.out", D * D * 2u);       e.attn_out_b = off(p + "attn.out.b", D * 4u);
            e.attn_u = off(p + "attn.u", D * 4u);               e.attn_v = off(p + "attn.v", D * 4u);
            e.norm_conv_w = off(p + "norm_conv.w", D * 4u);     e.norm_conv_b = off(p + "norm_conv.b", D * 4u);
            e.conv_pw1 = off(p + "conv.pw1", 2u * D * D * 2u);  e.conv_pw1_b = off(p + "conv.pw1.b", 2u * D * 4u);
            e.conv_dw_w = off(p + "conv.dw_w", D * (size_t)conv_k * 4u); e.conv_dw_b = off(p + "conv.dw_b", D * 4u);
            e.conv_pw2 = off(p + "conv.pw2", D * D * 2u);       e.conv_pw2_b = off(p + "conv.pw2.b", D * 4u);
            e.norm_ff2_w = off(p + "norm_ff2.w", D * 4u);       e.norm_ff2_b = off(p + "norm_ff2.b", D * 4u);
            e.ff2_w1 = off(p + "ff2.w1", Fe * D * 2u);          e.ff2_b1 = off(p + "ff2.b1", Fe * 4u);
            e.ff2_w2 = off(p + "ff2.w2", D * Fe * 2u);          e.ff2_b2 = off(p + "ff2.b2", D * 4u);
            e.norm_out_w = off(p + "norm_out.w", D * 4u);       e.norm_out_b = off(p + "norm_out.b", D * 4u);
        }
        o_embed = off("dec.embed.f16", V * D * 2u); o_dec_pos = off("dec.pos_emb", (size_t)max_pos * D * 4u);
        o_emb_ln_w = off("dec.emb_ln.w", D * 4u);   o_emb_ln_b = off("dec.emb_ln.b", D * 4u);
        o_norm_w = off("dec.norm.w", D * 4u);       o_norm_b = off("dec.norm.b", D * 4u);
        proj_out.f16 = off_opt("dec.proj_out.f16", V * D * 2u);
        if (proj_out.f16 == 0) proj_out.f16 = o_embed;
        proj_out.b = off("dec.proj_out.b", V * 4u);
        auto mat = [&](const std::string& p, size_t rows, size_t cols) {
            DecMat m;
            m.f16 = off(p + ".f16", rows * cols * 2u);
            m.b = off(p + ".b", rows * 4u);
            if (has_dec_q8) {
                m.q8 = off(p + ".q8", rows * cols);
                m.s8 = off(p + ".s8", rows * (cols / 32u) * 2u);
            }
            return m;
        };
        if (has_dec_q8) {
            proj_out.q8 = off("dec.proj_out.q8", V * D);
            proj_out.s8 = off("dec.proj_out.s8", V * (D / 32u) * 2u);
        }
        dec_L.resize((size_t)n_dec);
        for (int l = 0; l < n_dec; ++l) {
            std::string p = "dec.L" + std::to_string(l) + ".";
            DecLayer& d = dec_L[(size_t)l];
            d.sa_ln_w = off(p + "sa_ln.w", D * 4u);   d.sa_ln_b = off(p + "sa_ln.b", D * 4u);
            d.xa_ln_w = off(p + "xa_ln.w", D * 4u);   d.xa_ln_b = off(p + "xa_ln.b", D * 4u);
            d.mlp_ln_w = off(p + "mlp_ln.w", D * 4u); d.mlp_ln_b = off(p + "mlp_ln.b", D * 4u);
            d.xa_kv_f16 = off(p + "xa_kv.f16", 2u * D * D * 2u); d.xa_kv_b = off(p + "xa_kv.b", 2u * D * 4u);
            d.sa_qkv = mat(p + "sa_qkv", 3u * D, D); d.sa_out = mat(p + "sa_out", D, D);
            d.xa_q = mat(p + "xa_q", D, D);          d.xa_out = mat(p + "xa_out", D, D);
            d.fc1 = mat(p + "fc1", Fd, D);           d.fc2 = mat(p + "fc2", D, Fd);
        }
        if (!missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + missing_key;
            return false;
        }
        if (!span_error.empty()) {
            g_last_error = span_error;
            return false;
        }
        return true;
    }

    bool alloc_fixed() {
        self_kv_layer_bytes = (size_t)kMaxBeams * kH * kMaxDecCtx * kDh * 2;
        bool a = cudaMalloc(&d_self_K, (size_t)n_dec * self_kv_layer_bytes) == cudaSuccess &&
                 cudaMalloc(&d_self_V, (size_t)n_dec * self_kv_layer_bytes) == cudaSuccess &&
                 cudaMalloc(&d_dec_res, (size_t)kMaxDecRows * kD * 4) == cudaSuccess &&
                 cudaMalloc(&d_dec_norm, (size_t)kMaxDecRows * kD * 4) == cudaSuccess &&
                 cudaMalloc(&d_dec_q, (size_t)kMaxDecRows * kD * 4) == cudaSuccess &&
                 cudaMalloc(&d_dec_attn, (size_t)kMaxDecRows * kD * 4) == cudaSuccess &&
                 cudaMalloc(&d_dec_ff, (size_t)kMaxDecRows * d_ff_dec * 4) == cudaSuccess &&
                 cudaMalloc(&d_xattn_part, (size_t)kMaxDecRows * kH * kXAttnSplit * kXAttnPart * 4) == cudaSuccess &&
                 cudaMalloc(&d_logits, (size_t)kMaxBeams * vocab * 4) == cudaSuccess &&
                 cudaMalloc(&d_cand_lp, (size_t)kMaxBeams * 16 * 4) == cudaSuccess &&
                 cudaMalloc(&d_cand_tok, (size_t)kMaxBeams * 16 * 4) == cudaSuccess &&
                 cudaMalloc(&d_state, sizeof(DecState)) == cudaSuccess &&
                 cudaMallocHost(&h_state_pin, sizeof(DecState)) == cudaSuccess &&
                 cudaMalloc(&d_dec_prompt, kMaxPrompt * 4) == cudaSuccess &&
                 cudaMallocHost(&h_dec_prompt_pin, kMaxPrompt * 4) == cudaSuccess &&
                 cudaMalloc(&d_attn_bias, (size_t)n_enc * 3 * kD * 4) == cudaSuccess &&
                 cudaMalloc(&d_pos_cache, (size_t)n_enc * kH * kPrePosLen * kDh * 2) == cudaSuccess;
        if (!a) { g_last_error = "cudaMalloc failed for Canary decoder buffers"; return false; }
        return true;
    }

    // q bias -> pos_bias_u / pos_bias_v (score = (q + b_q + u) . k + (q + b_q + v) . p); the k bias is a
    // per-query constant (softmax-invariant) and the v bias is added to the normalised output.
    bool fold_attention_biases() {
        std::vector<float> qkv_b((size_t)3 * kD), u(kD), v(kD), out((size_t)3 * kD);
        for (int i = 0; i < n_enc; ++i) {
            const EncLayer& e = enc_L[(size_t)i];
            if (cudaMemcpy(qkv_b.data(), wptr(e.attn_qkv_b), qkv_b.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(u.data(), wptr(e.attn_u), u.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(v.data(), wptr(e.attn_v), v.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                g_last_error = "Failed to read encoder attention biases";
                return false;
            }
            for (int d = 0; d < kD; ++d) {
                out[(size_t)d] = u[(size_t)d] + qkv_b[(size_t)d];
                out[(size_t)kD + d] = v[(size_t)d] + qkv_b[(size_t)d];
                out[(size_t)2 * kD + d] = qkv_b[(size_t)2 * kD + d];
            }
            void* dst = (uint8_t*)d_attn_bias + (size_t)i * 3 * kD * 4;
            if (tfcuda::upload(ctx, dst, out.data(), out.size() * 4) != cudaSuccess) {
                g_last_error = "Failed to upload folded attention biases";
                return false;
            }
        }
        return true;
    }

    // Head-major projected relative positions for T <= kPrePosMaxT: P_cache[l] = (pe @ W_pos^T) per head.
    bool build_pos_cache() {
        void *pe = nullptr, *pp = nullptr;
        if (cudaMalloc(&pe, (size_t)kPrePosLen * kD * 2) != cudaSuccess ||
            cudaMalloc(&pp, (size_t)kPrePosLen * kD * 2) != cudaSuccess) {
            free_dev(pe); free_dev(pp);
            g_last_error = "cudaMalloc failed for the positional cache";
            return false;
        }
        int t = kPrePosMaxT, d = kD, lp = kPrePosLen;
        void* a0[] = { &pe, &t, &d };
        L(fn_rel_pos, (unsigned)(kD / 2 / 64), (unsigned)((kPrePosLen + 1) / 2), 1, 64, 2, 1, a0);
        size_t layer_bytes = (size_t)kH * kPrePosLen * kDh * 2;
        for (int i = 0; i < n_enc && ok; ++i) {
            G(kPrePosLen, kD, kD, pe, wptr(enc_L[(size_t)i].attn_pos), pp, false);
            void* dst = (uint8_t*)d_pos_cache + (size_t)i * layer_bytes;
            void* a1[] = { &pp, &dst, &lp };
            L(fn_pos_heads, 1, (unsigned)((kPrePosLen + 3) / 4), kH, 32, 4, 1, a1);
        }
        sync_ok("positional cache build");
        free_dev(pe); free_dev(pp);
        return ok;
    }

    bool compress_one(uint64_t f16_off, int N, int K) {
        if ((K & 255) != 0 || bf12.count(f16_off)) return true;
        const void* dW = wptr(f16_off);
        int total = N * K;
        unsigned int* d_hist = nullptr;
        uint32_t* d_rcnt = nullptr;
        if (cudaMalloc(&d_hist, 256 * sizeof(unsigned int)) != cudaSuccess ||
            cudaMalloc(&d_rcnt, (size_t)N * sizeof(uint32_t)) != cudaSuccess) {
            if (d_hist) cudaFree(d_hist);
            g_last_error = "cudaMalloc failed during BF12 build";
            return false;
        }
        cudaMemsetAsync(d_hist, 0, 256 * sizeof(unsigned int), ctx.stream);
        void* ha[] = { &dW, &d_hist, &total };
        L(fn_bf12_hist, 256, 1, 1, 256, 1, 1, ha);
        std::vector<unsigned int> hist(256, 0u);
        cudaMemcpyAsync(hist.data(), d_hist, 256 * sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream);
        sync_ok("BF12 histogram");
        uint32_t best_base = 110u;
        uint64_t best_cov = 0;
        for (int b = 1; b + 15 <= 255; ++b) {
            uint64_t s = 0;
            for (int j = 0; j < 15; ++j) s += hist[(size_t)(b + j)];
            if (s > best_cov) { best_cov = s; best_base = (uint32_t)b; }
        }
        void* ca[] = { &dW, &d_rcnt, &N, &K, &best_base };
        L(fn_bf12_count, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, ca);
        std::vector<uint32_t> cnt((size_t)N, 0u), eoff((size_t)N + 1, 0u);
        cudaMemcpyAsync(cnt.data(), d_rcnt, (size_t)N * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream);
        sync_ok("BF12 escape count");
        cudaFree(d_hist);
        cudaFree(d_rcnt);
        if (!ok) return false;
        for (int i = 0; i < N; ++i) eoff[(size_t)i + 1] = eoff[(size_t)i] + cnt[(size_t)i];
        Bf12Weight w;
        w.N = N; w.K = K; w.exp_base = best_base; w.n_esc = eoff[(size_t)N];
        w.bytes = (size_t)N * K + (size_t)N * (K >> 3) * 4 + ((size_t)N + 1) * 4 + (size_t)std::max(1u, w.n_esc) * 4;
        if (cudaMalloc(&w.d_sm, (size_t)N * K) != cudaSuccess ||
            cudaMalloc(&w.d_ex, (size_t)N * (K >> 3) * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&w.d_eoff, ((size_t)N + 1) * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&w.d_ekv, (size_t)std::max(1u, w.n_esc) * sizeof(uint32_t)) != cudaSuccess) {
            free_dev(w.d_sm); free_dev(w.d_ex); free_dev(w.d_eoff); free_dev(w.d_ekv);
            g_last_error = "cudaMalloc failed for BF12 planes";
            return false;
        }
        cudaMemcpyAsync(w.d_eoff, eoff.data(), ((size_t)N + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx.stream);
        void* pa[] = { &dW, &w.d_sm, &w.d_ex, &w.d_eoff, &w.d_ekv, &N, &K, &best_base };
        L(fn_bf12_pack, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, pa);
        bf12.emplace(f16_off, w);
        return sync_ok("BF12 pack");
    }

    bool build_bf12() {
        bool good = compress_one(proj_out.f16, vocab, kD);
        for (int l = 0; l < n_dec && good; ++l) {
            const DecLayer& d = dec_L[(size_t)l];
            good = compress_one(d.sa_qkv.f16, 3 * kD, kD) && compress_one(d.sa_out.f16, kD, kD) &&
                   compress_one(d.xa_q.f16, kD, kD) && compress_one(d.xa_out.f16, kD, kD) &&
                   compress_one(d.fc1.f16, d_ff_dec, kD) && compress_one(d.fc2.f16, kD, d_ff_dec);
        }
        bf12_ready = good ? 1 : 0;
        return good;
    }

    // ---------------------------------------------------------------------------------
    // Encoder
    // ---------------------------------------------------------------------------------
    bool ensure_capacity(size_t input_floats, int t_mel, int t3) {
        int t1 = conv_out(t_mel), f1 = conv_out(n_mels);
        constexpr size_t max_sub = (size_t)std::numeric_limits<int>::max() * 4 / 5;
        if ((size_t)t1 * f1 > max_sub / sub_c) {
            g_last_error = "Canary subsampling buffer exceeds the index limit";
            return false;
        }
        int sub_elems = t1 * f1 * sub_c;
        int lpos = 2 * t3 - 1;
        int need_ff = std::max(std::max(d_ff_enc, 3 * kD), sub_c * conv_out(conv_out(f1)));
        bool grow = input_floats > cap_input || t_mel > cap_mel || sub_elems > cap_sub || t3 > cap_t3 ||
                    (t3 > kPrePosMaxT && lpos > cap_lpos) || need_ff > ff_width;
        if (!grow) return true;
        tfcuda::graph_clear(ctx);  // captured graphs hold the old pointers
        enc_seen.clear();
        cap_input = std::max(cap_input, input_floats + input_floats / 4);
        cap_mel = std::max(cap_mel, t_mel + t_mel / 4);
        cap_sub = std::max(cap_sub, sub_elems + sub_elems / 4);
        cap_t3 = std::max(cap_t3, t3 + t3 / 4);
        ff_width = need_ff;
        if (t3 > kPrePosMaxT) cap_lpos = std::max(cap_lpos, 2 * cap_t3 - 1);
        void** bufs[] = { &d_audio, &d_mel_raw, &d_mel_norm, &d_sub_a, &d_sub_b, &d_res, &d_xnorm, &d_ff, &d_attn,
                          &d_pos_emb, &d_pos_p, &d_xK, &d_xV, &d_xKq, &d_xVq, &d_xKs, &d_xVs };
        for (void** b : bufs) free_dev(*b);
        free_pin(h_input_pin);
        xkv_f16_layer = (size_t)kH * cap_t3 * kDh * 2;
        xkv_q8_layer = (size_t)kH * cap_t3 * kDh;
        xkv_s8_layer = (size_t)kH * cap_t3 * (kDh / 32) * 2;
        size_t ct3 = (size_t)cap_t3;
        bool a = cudaMalloc(&d_audio, cap_input * 4) == cudaSuccess &&
                 cudaMallocHost(&h_input_pin, cap_input * 4) == cudaSuccess &&
                 cudaMalloc(&d_mel_raw, (size_t)cap_mel * n_mels * 4) == cudaSuccess &&
                 cudaMalloc(&d_mel_norm, (size_t)cap_mel * n_mels * 4) == cudaSuccess &&
                 cudaMalloc(&d_sub_a, (size_t)cap_sub * 2) == cudaSuccess &&
                 cudaMalloc(&d_sub_b, (size_t)cap_sub * 2) == cudaSuccess &&
                 cudaMalloc(&d_res, ct3 * kD * 4) == cudaSuccess &&
                 cudaMalloc(&d_xnorm, ct3 * kD * 2) == cudaSuccess &&
                 cudaMalloc(&d_ff, ct3 * (size_t)ff_width * 2) == cudaSuccess &&
                 cudaMalloc(&d_attn, ct3 * kD * 2) == cudaSuccess &&
                 cudaMalloc(&d_xK, (size_t)n_dec * xkv_f16_layer) == cudaSuccess &&
                 cudaMalloc(&d_xV, (size_t)n_dec * xkv_f16_layer) == cudaSuccess &&
                 cudaMalloc(&d_xKq, (size_t)n_dec * xkv_q8_layer) == cudaSuccess &&
                 cudaMalloc(&d_xVq, (size_t)n_dec * xkv_q8_layer) == cudaSuccess &&
                 cudaMalloc(&d_xKs, (size_t)n_dec * xkv_s8_layer) == cudaSuccess &&
                 cudaMalloc(&d_xVs, (size_t)n_dec * xkv_s8_layer) == cudaSuccess;
        if (a && cap_lpos > 0) {
            a = cudaMalloc(&d_pos_emb, (size_t)cap_lpos * kD * 2) == cudaSuccess &&
                cudaMalloc(&d_pos_p, (size_t)cap_lpos * kD * 2) == cudaSuccess;
        }
        if (!a) {
            cap_input = 0; cap_mel = cap_sub = cap_t3 = cap_lpos = ff_width = 0;
            g_last_error = "cudaMalloc failed for encoder buffers (audio too long for free GPU memory?)";
            return false;
        }
        return true;
    }

    void run_frontend(int n_samples, int t_mel) {
        CnMelParams mp { n_samples, t_mel, win_length, hop_length, n_mels, preemph };
        const void* fb = wptr(o_mel_fb);
        void* m1[] = { &d_audio, &fb, &d_mel_raw, &mp };
        L(fn_mel_stft, (unsigned)t_mel, 1, 1, 256, 1, 1, m1);
        void* m2[] = { &d_mel_raw, &d_mel_norm, &mp };
        L(fn_mel_norm, (unsigned)n_mels, 1, 1, 256, 1, 1, m2);
    }

    // Every launch goes to ctx.stream, so the whole function is CUDA-Graph capturable.
    void run_encoder(int n_samples, int t_mel, int t3, int xkv_q8) {
        int t1 = conv_out(t_mel), t2 = conv_out(t1);
        int f1 = conv_out(n_mels), f2 = conv_out(f1), f3 = conv_out(f2);
        int C = sub_c;
        int D = kD;
        if (n_samples) run_frontend(n_samples, t_mel);

        unsigned gc = (unsigned)((C + 31) / 32);
        CnSubConvParams sp0 { t_mel, n_mels, t1, f1, C };
        const void *c0w = wptr(o_c0_w), *c0b = wptr(o_c0_b);
        void* s0[] = { &d_mel_norm, &c0w, &c0b, &d_sub_a, &sp0 };
        L(fn_sub_c0, gc, (unsigned)((f1 + 3) / 4), (unsigned)t1, 32, 4, 1, s0);
        CnSubConvParams sp1 { t1, f1, t2, f2, C };
        const void *c2w = wptr(o_c2_w), *c2b = wptr(o_c2_b);
        void* s1[] = { &d_sub_a, &c2w, &c2b, &d_sub_b, &sp1 };
        L(fn_sub_dw, gc, (unsigned)((f2 + 3) / 4), (unsigned)t2, 32, 4, 1, s1);
        int rows2 = t2 * f2;
        G(rows2, C, C, d_sub_b, wptr(o_c3_w), d_sub_a, false);
        const void* c3b = wptr(o_c3_b);
        void* relu_args_a[] = { &d_sub_a, &c3b, &rows2, &C };
        L(fn_bias_relu, (unsigned)((C / 4 + 63) / 64), (unsigned)((rows2 + 3) / 4), 1, 64, 4, 1, relu_args_a);
        CnSubConvParams sp2 { t2, f2, t3, f3, C };
        const void *c5w = wptr(o_c5_w), *c5b = wptr(o_c5_b);
        void* s2[] = { &d_sub_a, &c5w, &c5b, &d_sub_b, &sp2 };
        L(fn_sub_dw, gc, (unsigned)((f3 + 3) / 4), (unsigned)t3, 32, 4, 1, s2);
        int rows3 = t3 * f3;
        G(rows3, C, C, d_sub_b, wptr(o_c6_w), d_sub_a, false);
        const void* c6b = wptr(o_c6_b);
        void* relu_args_b[] = { &d_sub_a, &c6b, &rows3, &C };
        L(fn_bias_relu, (unsigned)((C / 4 + 63) / 64), (unsigned)((rows3 + 3) / 4), 1, 64, 4, 1, relu_args_b);
        void* s3[] = { &d_sub_a, &d_ff, &sp2 };
        L(fn_sub_tr, gc, (unsigned)((f3 + 3) / 4), (unsigned)t3, 32, 4, 1, s3);
        float xs = scale_input ? std::sqrt((float)kD) : 1.0f;
        G(t3, kD, C * f3, d_ff, wptr(o_pre_out_w), d_res, true, xs, 0.0f);

        unsigned g_rows = (unsigned)t3;
        auto add_bias_ln = [&](uint64_t rb, float s, uint64_t w, uint64_t b) {
            const void *rbp = wptr(rb), *wp = wptr(w), *bp = wptr(b);
            void* a[] = { &d_res, &rbp, &wp, &bp, &d_xnorm, &t3, &s, &eps };
            L(fn_add_bias_ln, g_rows, 1, 1, 128, 1, 1, a);
        };
        add_bias_ln(o_pre_out_b, xs, enc_L[0].norm_ff1_w, enc_L[0].norm_ff1_b);

        bool use_cache = t3 <= kPrePosMaxT;
        int lpos = 2 * t3 - 1;
        if (!use_cache) {
            void* a[] = { &d_pos_emb, &t3, &D };
            L(fn_rel_pos, (unsigned)(kD / 2 / 64), (unsigned)((lpos + 1) / 2), 1, 64, 2, 1, a);
        }
        float attn_scale = 1.0f / std::sqrt((float)kDh);
        size_t pos_layer_bytes = (size_t)kH * kPrePosLen * kDh * 2;
        int F = d_ff_enc;
        auto ffn = [&](uint64_t w1, uint64_t b1, uint64_t w2) {
            G(t3, F, kD, d_xnorm, wptr(w1), d_ff, false);
            const void* bp = wptr(b1);
            void* a[] = { &d_ff, &bp, &t3, &F };
            L(fn_bias_silu, (unsigned)((F / 4 + 63) / 64), (unsigned)((t3 + 3) / 4), 1, 64, 4, 1, a);
            G(t3, kD, F, d_ff, wptr(w2), d_res, true, 0.5f, 1.0f);
        };

        for (int i = 0; i < n_enc && ok; ++i) {
            const EncLayer& e = enc_L[(size_t)i];
            ffn(e.ff1_w1, e.ff1_b1, e.ff1_w2);
            add_bias_ln(e.ff1_b2, 0.5f, e.norm_att_w, e.norm_att_b);

            G(t3, 3 * kD, kD, d_xnorm, wptr(e.attn_qkv), d_ff, false);
            void* P = nullptr;
            int p_stride = kD, p_row_base = 0, p_rows = lpos;
            if (use_cache) {
                P = (uint8_t*)d_pos_cache + (size_t)i * pos_layer_bytes;
                p_stride = kDh;
                p_row_base = kPrePosMaxT - t3;
                p_rows = kPrePosLen;
            } else {
                G(lpos, kD, kD, d_pos_emb, wptr(e.attn_pos), d_pos_p, false);
                P = d_pos_p;
            }
            float* bias3 = (float*)d_attn_bias + (size_t)i * 3 * kD;
            float *bu = bias3, *bv = bias3 + kD, *bvo = bias3 + 2 * kD;
            void* fa[] = { &d_ff, &P, &bu, &bv, &bvo, &d_attn, &t3, &p_stride, &p_row_base, &p_rows, &attn_scale };
            L(fn_flash, (unsigned)((t3 + 63) / 64), kH, 1, 128, 1, 1, fa);
            G(t3, kD, kD, d_attn, wptr(e.attn_out), d_res, true, 1.0f, 1.0f);
            add_bias_ln(e.attn_out_b, 1.0f, e.norm_conv_w, e.norm_conv_b);

            G(t3, 2 * kD, kD, d_xnorm, wptr(e.conv_pw1), d_ff, false);
            const void* pw1b = wptr(e.conv_pw1_b);
            void* ga[] = { &d_ff, &pw1b, &d_attn, &t3, &D };
            L(fn_bias_glu, (unsigned)((kD / 4 + 63) / 64), (unsigned)((t3 + 3) / 4), 1, 64, 4, 1, ga);
            const void *dww = wptr(e.conv_dw_w), *dwb = wptr(e.conv_dw_b);
            void* da[] = { &d_attn, &dww, &dwb, &d_xnorm, &t3, &D };
            L(fn_dwconv, (unsigned)(kD / 64), (unsigned)((t3 + 1) / 2), 1, 64, 2, 1, da);
            G(t3, kD, kD, d_xnorm, wptr(e.conv_pw2), d_res, true, 1.0f, 1.0f);
            add_bias_ln(e.conv_pw2_b, 1.0f, e.norm_ff2_w, e.norm_ff2_b);

            ffn(e.ff2_w1, e.ff2_b1, e.ff2_w2);
            bool last = (i + 1 == n_enc);
            const void *rb = wptr(e.ff2_b2), *wo = wptr(e.norm_out_w), *bo = wptr(e.norm_out_b);
            const void* wn = last ? nullptr : wptr(enc_L[(size_t)i + 1].norm_ff1_w);
            const void* bn = last ? nullptr : wptr(enc_L[(size_t)i + 1].norm_ff1_b);
            float half = 0.5f;
            void* oa[] = { &d_res, &rb, &wo, &bo, &wn, &bn, &d_xnorm, &t3, &half, &eps };
            L(fn_ln_out_fused, g_rows, 1, 1, 128, 1, 1, oa);
        }

        // Cross-attention K/V for every decoder layer from the FP16 encoder output (d_xnorm)
        for (int l = 0; l < n_dec && ok; ++l) {
            const DecLayer& d = dec_L[(size_t)l];
            G(t3, 2 * kD, kD, d_xnorm, wptr(d.xa_kv_f16), d_ff, false);
            const void* kvb = wptr(d.xa_kv_b);
            if (xkv_q8) {
                void* kq = (uint8_t*)d_xKq + (size_t)l * xkv_q8_layer;
                void* vq = (uint8_t*)d_xVq + (size_t)l * xkv_q8_layer;
                void* ks = (uint8_t*)d_xKs + (size_t)l * xkv_s8_layer;
                void* vs = (uint8_t*)d_xVs + (size_t)l * xkv_s8_layer;
                void* a[] = { &d_ff, &kvb, &kq, &ks, &vq, &vs, &t3, &D };
                L(fn_xkv_q8, (unsigned)t3, kH, 1, 128, 1, 1, a);
            } else {
                void* k = (uint8_t*)d_xK + (size_t)l * xkv_f16_layer;
                void* v = (uint8_t*)d_xV + (size_t)l * xkv_f16_layer;
                void* a[] = { &d_ff, &kvb, &k, &v, &t3, &D };
                L(fn_xkv_f16, 1, (unsigned)((t3 + 3) / 4), kH, 32, 4, 1, a);
            }
        }
    }

    void start_encode() {
        ok = true;
        last_enc_len = 0;  // A failed encode must never expose an earlier utterance to decode.
        g_last_error.clear();
    }

    int encode_audio(const float* audio, int n_samples, int xkv_q8,
                     float* out_mel, int* out_t_mel, float* out_enc, double* out_ms) {
        start_encode();
        if (!audio || n_samples < hop_length) { g_last_error = "Audio must contain at least hop_length samples"; return -1; }
        int t_mel = n_samples / hop_length;
        if (out_t_mel) *out_t_mel = t_mel;
        return encode_input(audio, n_samples, t_mel, xkv_q8 ? 1 : 0, out_mel, out_enc, out_ms);
    }

    int encode_features(const float* features, int t_mel, int bins, double* out_ms) {
        start_encode();
        if (!features || t_mel < 1 || t_mel > kMaxFeatureFrames || bins != 128 || bins != n_mels) {
            g_last_error = "Expected normalized Canary features with shape [1..4096, 128]";
            return -1;
        }
        return encode_input(features, 0, t_mel, 0, nullptr, nullptr, out_ms);
    }

    void transfer(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
        if (!ok) return;
        cudaError_t ce = cudaMemcpyAsync(dst, src, bytes, kind, ctx.stream);
        if (ce != cudaSuccess) fail(std::string("Canary cudaMemcpyAsync: ") + cudaGetErrorString(ce));
    }

    // Only device buffers appear in captures. Refresh the input on every call, including replays.
    int encode_input(const float* input, int n_samples, int t_mel, int xkv_q8,
                     float* out_mel, float* out_enc, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        int t3 = conv_out(conv_out(conv_out(t_mel)));
        size_t count = n_samples ? (size_t)n_samples : (size_t)t_mel * n_mels;
        if (!ensure_capacity(count, t_mel, t3)) return -1;
        auto* host = static_cast<float*>(h_input_pin);
        std::memcpy(host, input, count * sizeof(float));
        if (!n_samples && !std::all_of(host, host + count, [](float x) { return std::isfinite(x); })) {
            g_last_error = "Canary features must be finite";
            return -1;
        }
        transfer(n_samples ? d_audio : d_mel_norm, host, count * sizeof(float), cudaMemcpyHostToDevice);
        if (!ok) return -1;
        execute_encoder(n_samples, t_mel, t3, xkv_q8);
        if (out_mel) transfer(out_mel, d_mel_norm, (size_t)t_mel * n_mels * 4, cudaMemcpyDeviceToHost);
        if (out_enc) transfer(out_enc, d_res, (size_t)t3 * kD * 4, cudaMemcpyDeviceToHost);
        if (!sync_ok("encode")) return -1;
        last_enc_len = t3;
        last_xkv_q8 = xkv_q8;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return t3;
    }

    void execute_encoder(int n_samples, int t_mel, int t3, int xkv_q8) {
        // Decoder graphs use 0xD. The PCM graph includes STFT, the features graph starts at conv0.
        uint64_t key = n_samples ? (0xEULL << 44) | ((uint64_t)xkv_q8 << 40) | (uint64_t)n_samples
                                 : (0xFULL << 44) | (uint64_t)t_mel;
        if (tfcuda::graph_has(ctx, key)) {
            if (!tfcuda::graph_launch(ctx, key)) fail(ctx.last_error);
            return;
        }
        if (!enc_seen.count(key)) {
            // Warm up cuBLASLt before capture, marking the shape only after successful execution.
            run_encoder(n_samples, t_mel, t3, xkv_q8);
            if (sync_ok("encode")) {
                enc_seen.insert(key);
                tfcuda::flush_autotune_cache(ctx);
            }
            return;
        }
        tfcuda::GraphCaptureGuard cap(ctx);
        if (cap.begin()) {
            run_encoder(n_samples, t_mel, t3, xkv_q8);
            if (!ok) return;
            if (cap.end(key)) {
                if (!tfcuda::graph_launch(ctx, key)) fail(ctx.last_error);
                tfcuda::graph_evict_if_over(ctx, kMaxGraphs);
                return;
            }
        }
        run_encoder(n_samples, t_mel, t3, xkv_q8);  // capture refused: run eagerly
    }

    // ---------------------------------------------------------------------------------
    // Decoder
    // ---------------------------------------------------------------------------------
    void dec_gemv(int cap_idx, int qmode, void* x, const DecMat& w, void* y, void* sk, void* sv,
                  int N, int K, int M, int is_prefill, int epi, int b_off) {
        DecGemvParams gp { N, K, M, is_prefill, epi, kD, kH, kDh, kMaxDecCtx, b_off };
        unsigned n_blk = (unsigned)((N + 3) / 4);
        const void* bp = wptr(w.b);
        if (qmode == 1 && w.q8 != 0) {
            const void *wq = wptr(w.q8), *ws = wptr(w.s8);
            void* a[] = { &d_state, &x, &wq, &ws, &bp, &y, &sk, &sv, &gp };
            L(fn_gemv_q8[cap_idx], n_blk, 1, 1, 128, 1, 1, a);
            return;
        }
        if (qmode == 2) {
            auto it = bf12.find(w.f16);
            if (it != bf12.end()) {
                Bf12Weight& c = it->second;
                uint32_t exp_bm1 = c.exp_base - 1u;
                void* a[] = { &d_state, &x, &c.d_sm, &c.d_ex, &c.d_eoff, &c.d_ekv, &bp, &y, &sk, &sv, &gp, &exp_bm1 };
                L(fn_gemv_bf12[cap_idx], n_blk, 1, 1, 128, 1, 1, a);
                return;
            }
        }
        const void* wf = wptr(w.f16);
        void* a[] = { &d_state, &x, &wf, &bp, &y, &sk, &sv, &gp };
        L(fn_gemv_f16[cap_idx], n_blk, 1, 1, 128, 1, 1, a);
    }

    void dec_norm(void* x, uint64_t w, uint64_t b, void* y, int M, int is_prefill) {
        DecNormParams np { kD, M, 0, is_prefill, eps };
        const void *wp = wptr(w), *bp = wptr(b);
        void* a[] = { &d_state, &x, &wp, &bp, &y, &np };
        L(fn_dec_norm, (unsigned)M, 1, 1, 128, 1, 1, a);
    }

    // One full Pre-LN ReLU decoder pass over M rows (prefill) or the active beams (decode step).
    void decoder_forward(int M, int is_prefill, int dec_qmode, int xkv_q8) {
        int cap_idx = cap_idx_for(M);
        int cap = cap_val_for(cap_idx);
        DecEmbedLnParams ep { kD, M, 0, is_prefill, 1, eps };
        const void *te = wptr(o_embed), *pe = wptr(o_dec_pos), *lw = wptr(o_emb_ln_w), *lb = wptr(o_emb_ln_b);
        void* ea[] = { &d_state, &d_dec_prompt, &te, &pe, &lw, &lb, &d_dec_res, &ep };
        L(fn_embed_ln, (unsigned)M, 1, 1, 128, 1, 1, ea);

        float scale = 1.0f / std::sqrt((float)kDh);
        CnSelfAttnParams sap { kD, kH, kMaxDecCtx, is_prefill, M, scale };
        CnCrossAttnParams xap { kD, kH, is_prefill, M, xkv_q8, scale };
        int n_bblk = (M + cap - 1) / cap;
        int F = d_ff_dec;
        for (int l = 0; l < n_dec; ++l) {
            const DecLayer& d = dec_L[(size_t)l];
            void* sk = (uint8_t*)d_self_K + (size_t)l * self_kv_layer_bytes;
            void* sv = (uint8_t*)d_self_V + (size_t)l * self_kv_layer_bytes;

            dec_norm(d_dec_res, d.sa_ln_w, d.sa_ln_b, d_dec_norm, M, is_prefill);
            for (int b = 0; b < M; b += cap) dec_gemv(cap_idx, dec_qmode, d_dec_norm, d.sa_qkv, d_dec_q, sk, sv, 3 * kD, kD, M, is_prefill, 5, b);
            void* sa[] = { &d_state, &d_dec_q, &sk, &sv, &d_dec_attn, &sap };
            L(fn_self_attn, kH, (unsigned)M, 1, 128, 1, 1, sa);
            for (int b = 0; b < M; b += cap) dec_gemv(cap_idx, dec_qmode, d_dec_attn, d.sa_out, d_dec_res, sk, sv, kD, kD, M, is_prefill, 1, b);

            dec_norm(d_dec_res, d.xa_ln_w, d.xa_ln_b, d_dec_norm, M, is_prefill);
            for (int b = 0; b < M; b += cap) dec_gemv(cap_idx, dec_qmode, d_dec_norm, d.xa_q, d_dec_q, sk, sv, kD, kD, M, is_prefill, 0, b);
            void *xk, *xks, *xv, *xvs;
            if (xkv_q8) {
                xk = (uint8_t*)d_xKq + (size_t)l * xkv_q8_layer;  xv = (uint8_t*)d_xVq + (size_t)l * xkv_q8_layer;
                xks = (uint8_t*)d_xKs + (size_t)l * xkv_s8_layer; xvs = (uint8_t*)d_xVs + (size_t)l * xkv_s8_layer;
            } else {
                xk = (uint8_t*)d_xK + (size_t)l * xkv_f16_layer;  xv = (uint8_t*)d_xV + (size_t)l * xkv_f16_layer;
                xks = d_xKs; xvs = d_xVs;
            }
            void* xa1[] = { &d_state, &d_dec_q, &xk, &xks, &xv, &xvs, &d_xattn_part, &xap };
            L(fn_xattn_split[cap_idx], kXAttnSplit, kH, (unsigned)n_bblk, 128, 1, 1, xa1);
            void* xa2[] = { &d_state, &d_xattn_part, &d_dec_attn, &xap };
            L(fn_xattn_reduce, kH, (unsigned)M, 1, 128, 1, 1, xa2);
            for (int b = 0; b < M; b += cap) dec_gemv(cap_idx, dec_qmode, d_dec_attn, d.xa_out, d_dec_res, sk, sv, kD, kD, M, is_prefill, 1, b);

            dec_norm(d_dec_res, d.mlp_ln_w, d.mlp_ln_b, d_dec_norm, M, is_prefill);
            for (int b = 0; b < M; b += cap) dec_gemv(cap_idx, dec_qmode, d_dec_norm, d.fc1, d_dec_ff, sk, sv, F, kD, M, is_prefill, 0, b);
            void* ra[] = { &d_state, &d_dec_ff, &F, &M, &is_prefill };
            L(fn_relu, (unsigned)((M * F / 4 + 255) / 256), 1, 1, 256, 1, 1, ra);
            for (int b = 0; b < M; b += cap) dec_gemv(cap_idx, dec_qmode, d_dec_ff, d.fc2, d_dec_res, sk, sv, kD, F, M, is_prefill, 1, b);
        }
        dec_norm(d_dec_res, o_norm_w, o_norm_b, d_dec_res, M, is_prefill);
    }

    void select_step(int rows) {
        FilterParams fp { vocab, 0 };  // no forced EOS
        void* a1[] = { &d_state, &d_logits, &d_cand_lp, &d_cand_tok, &fp };
        L(fn_topk, (unsigned)rows, 1, 1, 512, 1, 1, a1);
        void* a2[] = { &d_state, &d_cand_lp, &d_cand_tok };
        L(fn_commit, 1, 1, 1, 128, 1, 1, a2);
    }

    void decode_steps(int steps, int beam_size, int dec_qmode, int logits_qmode, int xkv_q8) {
        int cap_idx = cap_idx_for(beam_size);
        for (int k = 0; k < steps && ok; ++k) {
            decoder_forward(beam_size, 0, dec_qmode, xkv_q8);
            dec_gemv(cap_idx, logits_qmode, d_dec_res, proj_out, d_logits, d_self_K, d_self_V, vocab, kD, beam_size, 0, 0, 0);
            select_step(beam_size);
        }
    }

    int decode(const int* prompt, int prompt_len, int beam_size, float length_penalty, int max_new_tokens,
               int eos_override, int no_repeat_ngram, int dec_qmode, int logits_qmode, int xkv_q8,
               int steps_per_batch, int* out_tokens, int max_out_tokens, float* out_score,
               float* out_first_logits, double* out_ms, int early_stopping) {
        ok = true;
        g_last_error.clear();
        if (early_stopping < 0 || early_stopping > 2) { g_last_error = "early_stopping must be 0, 1 or 2"; return -1; }
        if (last_enc_len <= 0) { g_last_error = "decode called before encode_audio"; return -1; }
        if (!prompt || prompt_len <= 0 || prompt_len > kMaxPrompt) { g_last_error = "Invalid dec_prompt_len (must be in [1, 64])"; return -1; }
        if ((dec_qmode == 1 || logits_qmode == 1) && !has_dec_q8) {
            g_last_error = "Q8 decoder requested, but .tfw was packed without Q8 decoder weights";
            return -1;
        }
        if ((xkv_q8 ? 1 : 0) != last_xkv_q8) { g_last_error = "xkv_q8 flag must match the xkv_q8 mode used during encode_audio"; return -1; }
        for (int i = 0; i < prompt_len; ++i) {
            if (prompt[i] < 0 || prompt[i] >= vocab) { g_last_error = "Prompt token ID out of vocabulary range"; return -1; }
        }
        if (!out_tokens || max_out_tokens <= 0) { g_last_error = "out_tokens buffer is null or empty"; return -1; }
        xkv_q8 = last_xkv_q8;
        dec_qmode = std::clamp(dec_qmode, 0, 2);
        logits_qmode = std::clamp(logits_qmode, 0, 2);

        auto t0 = std::chrono::steady_clock::now();
        beam_size = std::clamp(beam_size, 1, kMaxBeams);
        int max_ctx = std::min(max_pos, kMaxDecCtx);
        int cap_steps = std::min(std::max(1, max_new_tokens), max_ctx - prompt_len - 1);
        if (cap_steps <= 0) cap_steps = 1;
        int k_batch = std::clamp(steps_per_batch > 0 ? steps_per_batch : 16, 1, 64);

        std::memcpy(h_dec_prompt_pin, prompt, (size_t)prompt_len * 4);
        transfer(d_dec_prompt, h_dec_prompt_pin, (size_t)prompt_len * 4, cudaMemcpyHostToDevice);
        DecState* st = static_cast<DecState*>(h_state_pin);
        std::memset(st, 0, sizeof(DecState));
        st->pos = prompt_len - 1;
        st->max_steps = cap_steps;
        st->prompt_len = prompt_len;
        st->beam_size = beam_size;
        st->active_beams = 1;
        st->target_finished = early_stopping == 1 ? beam_size : (early_stopping == 2 ? -1 : 0);
        st->length_penalty = length_penalty;
        st->eos_id = (eos_override >= 0) ? eos_override : eos_id;
        st->no_repeat_ngram = no_repeat_ngram;
        st->forced_bos_id = -1;
        st->enc_len = last_enc_len;
        for (int b = 1; b < kMaxBeams; ++b) st->beam_score[b] = -1e30f;
        for (int i = 0; i < prompt_len; ++i) st->out_tokens[0][0][i] = prompt[i];
        transfer(d_state, h_state_pin, sizeof(DecState), cudaMemcpyHostToDevice);

        // Prefill the prompt, then logits of its last row (step 0)
        decoder_forward(prompt_len, 1, dec_qmode, xkv_q8);
        void* last_row = (uint8_t*)d_dec_res + (size_t)(prompt_len - 1) * kD * 4;
        dec_gemv(0, logits_qmode, last_row, proj_out, d_logits, d_self_K, d_self_V, vocab, kD, 1, 1, 0, 0);
        if (ok && out_first_logits) {
            transfer(out_first_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost);
        }
        select_step(1);

        // Every decode kernel reads pos / step / active_beams / done / enc_len from d_state, so one
        // captured K-step graph serves every prompt, audio length and step offset.
        uint64_t key = (0xDULL << 44) | ((uint64_t)beam_size << 24) | ((uint64_t)dec_qmode << 20) |
                       ((uint64_t)logits_qmode << 16) | ((uint64_t)xkv_q8 << 12) | (uint64_t)k_batch;
        auto run_batch = [&]() {
            if (!ok) return;
            if (!tfcuda::graph_has(ctx, key)) {
                tfcuda::GraphCaptureGuard cap(ctx);
                if (cap.begin()) {
                    decode_steps(k_batch, beam_size, dec_qmode, logits_qmode, xkv_q8);
                    if (ok && !cap.end(key)) {
                        decode_steps(k_batch, beam_size, dec_qmode, logits_qmode, xkv_q8);  // capture refused
                        return;
                    }
                } else {
                    decode_steps(k_batch, beam_size, dec_qmode, logits_qmode, xkv_q8);
                    return;
                }
            }
            if (ok && !tfcuda::graph_launch(ctx, key)) fail(ctx.last_error);
        };
        if (cap_steps > 1) run_batch();
        transfer(h_state_pin, d_state, kStateHeaderBytes, cudaMemcpyDeviceToHost);
        if (!sync_ok("decode")) return -1;
        while (ok && !st->done && st->step < cap_steps) {
            run_batch();
            transfer(h_state_pin, d_state, kStateHeaderBytes, cudaMemcpyDeviceToHost);
            if (!sync_ok("decode")) return -1;
        }
        transfer(h_state_pin, d_state, sizeof(DecState), cudaMemcpyDeviceToHost);
        if (!sync_ok("decode")) return -1;

        const int bidx = std::clamp(st->best_fin_idx, 0, kMaxFinHyp - 1);
        int n_out = std::clamp(st->fin_len[bidx], 0, std::min(max_out_tokens, kMaxDecCtx));
        if (n_out > 0) std::memcpy(out_tokens, st->fin_tokens[bidx], (size_t)n_out * 4);
        if (out_score) *out_score = st->fin_score[bidx];
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return n_out;
    }

    std::string audit_json(int* max_local) {
        std::vector<std::pair<const char*, CUfunction>> own = {
            {"cn_mel_stft", fn_mel_stft}, {"cn_mel_norm", fn_mel_norm}, {"cn_sub_conv0_relu", fn_sub_c0},
            {"cn_sub_dw", fn_sub_dw}, {"cn_add_bias_relu_f16", fn_bias_relu}, {"cn_sub_transpose", fn_sub_tr},
            {"cn_add_bias_ln_f16", fn_add_bias_ln}, {"cn_add_bias_ln_out_fused", fn_ln_out_fused},
            {"cn_bias_silu_f16", fn_bias_silu}, {"cn_bias_glu_f16", fn_bias_glu}, {"cn_dwconv1d_k9_silu", fn_dwconv},
            {"cn_rel_pos_emb", fn_rel_pos}, {"cn_pos_to_heads", fn_pos_heads}, {"cn_relpos_flash_attn_128", fn_flash},
            {"cn_xkv_split_f16", fn_xkv_f16}, {"cn_xkv_split_q8", fn_xkv_q8}, {"cn_dec_self_attn_d128", fn_self_attn},
            {"cn_dec_cross_attn_split_d128_b1", fn_xattn_split[0]}, {"cn_dec_cross_attn_split_d128_b3", fn_xattn_split[1]},
            {"cn_dec_cross_attn_split_d128_b5", fn_xattn_split[2]}, {"cn_dec_cross_attn_split_d128_b8", fn_xattn_split[3]},
            {"cn_dec_cross_attn_reduce_d128", fn_xattn_reduce}, {"cn_dec_relu_f32", fn_relu},
        };
        std::ostringstream ss;
        ss << "{";
        *max_local = 0;
        for (size_t i = 0; i < own.size(); ++i) {
            tfcuda::KernelResourceInfo info{};
            tfcuda::audit_kernel(own[i].second, own[i].first, info);
            *max_local = std::max(*max_local, info.local_bytes);
            if (i) ss << ",";
            ss << "\"" << info.name << "\":{\"regs\":" << info.num_regs << ",\"local_bytes\":" << info.local_bytes
               << ",\"shared_bytes\":" << info.shared_bytes << "}";
        }
        ss << "}";
        return ss.str();
    }

    ~CanaryCudaEngine() {
        if (ctx.stream) cudaStreamSynchronize(ctx.stream);
        tfcuda::graph_clear(ctx);
        for (auto& kv : bf12) {
            free_dev(kv.second.d_sm); free_dev(kv.second.d_ex); free_dev(kv.second.d_eoff); free_dev(kv.second.d_ekv);
        }
        void** bufs[] = { &d_attn_bias, &d_pos_cache, &d_self_K, &d_self_V, &d_dec_res, &d_dec_norm, &d_dec_q,
                          &d_dec_attn, &d_dec_ff, &d_xattn_part, &d_logits, &d_cand_lp, &d_cand_tok, &d_state,
                          &d_dec_prompt, &d_audio, &d_mel_raw, &d_mel_norm, &d_sub_a, &d_sub_b, &d_res, &d_xnorm,
                          &d_ff, &d_attn, &d_pos_emb, &d_pos_p, &d_xK, &d_xV, &d_xKq, &d_xVq, &d_xKs, &d_xVs };
        for (void** b : bufs) free_dev(*b);
        free_pin(h_state_pin);
        free_pin(h_dec_prompt_pin);
        free_pin(h_input_pin);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

}  // namespace

extern "C" {

const char* tf_cn_last_error(void) { return g_last_error.c_str(); }

void* tf_cn_create(const char* canary_cuh, const char* dec_cuh, const char* tfw_path) {
    g_last_error.clear();
    auto* e = new (std::nothrow) CanaryCudaEngine();
    if (!e) { g_last_error = "out of host memory"; return nullptr; }
    if (!e->init(canary_cuh, dec_cuh, tfw_path)) {
        std::string err = g_last_error;
        delete e;
        g_last_error = err.empty() ? "tf_cn_create failed" : err;
        return nullptr;
    }
    return e;
}

void tf_cn_destroy(void* handle) { delete static_cast<CanaryCudaEngine*>(handle); }

const char* tf_cn_device_name(void* handle) {
    if (!handle) return "";
    return static_cast<CanaryCudaEngine*>(handle)->ctx.device_name.c_str();
}

int tf_cn_get_config(void* handle, int* out_cfg, int max_ints) {
    if (!handle || !out_cfg || max_ints < 16) return -1;
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    int cfg[16] = { e->n_mels, e->n_enc, kD, kH, kDh, e->d_ff_enc, e->n_dec, kD, kH, kDh, e->d_ff_dec,
                    e->vocab, e->max_pos, e->has_enc_proj, e->has_dec_q8 ? 1 : 0, e->bf12_ready };
    std::memcpy(out_cfg, cfg, sizeof(cfg));
    return 16;
}

// layers_per_commit is accepted for ABI parity with the Metal engine (CUDA needs no UI yielding).
int tf_cn_encode_audio(void* handle, const float* audio, int n_samples, int layers_per_commit, int xkv_q8,
                       float* out_mel_opt, int* out_t_mel_opt, float* out_enc_opt, double* out_ms_opt) {
    (void)layers_per_commit;
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->encode_audio(audio, n_samples, xkv_q8, out_mel_opt, out_t_mel_opt, out_enc_opt, out_ms_opt);
}

int tf_cn_encode_features(void* handle, const float* features, int t_mel, int n_mels,
                          int layers_per_commit, double* out_ms_opt) {
    (void)layers_per_commit;
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->encode_features(features, t_mel, n_mels, out_ms_opt);
}

// early_stopping of a beam search as Transformers names it: 0 for False, 1 for True, 2 for "never".
int tf_cn_decode(void* handle, const int* prompt_ids, int prompt_len, int beam_size, float length_penalty,
                 int max_new_tokens, int eos_override, int no_repeat_ngram, int dec_qmode, int logits_qmode,
                 int xkv_q8, int steps_per_batch, int* out_tokens, int max_out_tokens, float* out_score_opt,
                 float* out_first_logits_opt, double* out_ms_opt, int early_stopping) {
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->decode(prompt_ids, prompt_len, beam_size, length_penalty, max_new_tokens, eos_override,
                     no_repeat_ngram, dec_qmode, logits_qmode, xkv_q8, steps_per_batch, out_tokens,
                     max_out_tokens, out_score_opt, out_first_logits_opt, out_ms_opt, early_stopping);
}

int tf_cn_transcribe(void* handle, const float* audio, int n_samples, const int* prompt_ids, int prompt_len,
                     int beam_size, float length_penalty, int max_new_tokens, int eos_override, int no_repeat_ngram,
                     int layers_per_commit, int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
                     int* out_tokens, int max_out_tokens, float* out_score_opt, double* out_ms_enc_opt,
                     double* out_ms_dec_opt) {
    (void)layers_per_commit;
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    if (e->encode_audio(audio, n_samples, xkv_q8, nullptr, nullptr, nullptr, out_ms_enc_opt) < 0) return -1;
    return e->decode(prompt_ids, prompt_len, beam_size, length_penalty, max_new_tokens, eos_override,
                     no_repeat_ngram, dec_qmode, logits_qmode, xkv_q8, steps_per_batch, out_tokens,
                     max_out_tokens, out_score_opt, nullptr, out_ms_dec_opt, 1);
}

// Returns the largest per-thread local (stack + spill) frame among the engine's own kernels.
int tf_cn_audit_kernels(void* handle, char* out_json, int max_len) {
    if (!handle || !out_json || max_len <= 0) return -1;
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    int max_local = 0;
    std::string s = e->audit_json(&max_local);
    int n = (int)std::min(s.size(), (size_t)max_len - 1);
    std::memcpy(out_json, s.data(), (size_t)n);
    out_json[n] = '\0';
    return max_local;
}

int tf_cn_bf12_stats(void* handle, int* out_matrices, int* out_escapes, long long* out_bytes) {
    if (!handle) return -1;
    auto* e = static_cast<CanaryCudaEngine*>(handle);
    long long bytes = 0, esc = 0;
    for (const auto& kv : e->bf12) { bytes += (long long)kv.second.bytes; esc += kv.second.n_esc; }
    if (out_matrices) *out_matrices = (int)e->bf12.size();
    if (out_escapes) *out_escapes = (int)esc;
    if (out_bytes) *out_bytes = bytes;
    return e->bf12_ready;
}

}  // extern "C"
