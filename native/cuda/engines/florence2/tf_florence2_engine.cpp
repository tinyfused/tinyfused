// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Florence-2 Engine (tf_florence2_cuda_engine.cpp)
// Zero PyTorch / Transformers / ONNX / TensorRT / cuDNN — libcuda + libcudart + libnvrtc + libcublasLt only!
//
// Features:
//   - Consumes the EXACT SAME `.tfw` + `.tfw.json` files produced by `pack_florence2_weights.py`
//   - GPU PIL-exact 2-pass bicubic resize (768x768) + ImageNet normalization
//   - CUDA-Graph-captured 4-stage DaViT vision encoder (cuBLASLt FP16/FP32-accum + fused DWConv3x3+Res+LN
//     + Tensor Core Window Attention & Channel Group Attention + 577-token fusion & projection)
//   - Automatic 577-token GPU vision cache across multiple tasks on the same image
//   - CUDA-Graph-captured 6L Post-LN Multimodal BART Encoder + Tensor Core FlashAttention-2 + Cross-KV split
//   - Zero-Sync CUDA-Graph-captured 16-step Autoregressive BART Decoder (FP16 & Q8_g32, Greedy & Beam=3..8,
//     exact HF log_softmax + NoRepeatNGramLogitsProcessor + early_stopping BeamSearchScorer!)

#include "tf_cuda_core.h"
#include "tf_florence2_rows.h"
#include "tf_florence2_step.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

constexpr int kMaxBeams   = 8;
constexpr int kMaxDecCtx  = 1024;
constexpr int kMaxEncLen  = 1024;
constexpr int kMaxFinHyp  = 16;
constexpr int kXAttnSplit = 8;

// Must match tf_florence2_cuda.cuh & tf_transformer_dec_cuda.cuh byte-for-byte!
struct NormParams       { int M, D; float eps; };
struct ResizeParams     { int src_h, src_w, dst_h, dst_w; };
struct StemIm2ColParams { int H_in, W_in, H_out, W_out, K_pad, y0; };
struct DownIm2ColParams { int H_in, W_in, H_out, W_out, C_in; };
struct ConvPostParams   { int M, D; float eps; };
struct AddBias2DParams  { int M, D; };
struct DwConvLnParams   { int H, W, C, y0, rows; float eps; };
struct WinAttnParams    { int H, W, C, num_heads, ws, n_win_w, n_win; float scale; };
struct ChanAttnParams   { int N, C, G, splits; float scale; };
struct ImgPosParams     { int H, W, C; };
struct MergeEmbedParams { int n_img, n_txt, D; float eps; };
struct EncQkvParams     { int T, D, H, Dh; };
struct FlashAttnParams  { int T, D, H, Dh; float scale; };

struct DecEmbedLnParams { int D, M, pos_offset, is_prefill, do_ln; float eps; };
struct DecNormParams    { int D, M, norm_type, is_prefill; float eps; };
struct DecGemvParams    { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off; };
struct SelfAttnParams   { int D, H, Dh, max_ctx, is_prefill, M; float scale; };
struct CrossAttnParams  { int D, H, Dh, is_prefill, M, xkv_q8; float scale; };
struct FilterParams     { int vocab; int forced_eos_at_max; };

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

struct DaViTSubBlockOff {
    uint64_t dw1_w, dw1_b;
    uint64_t attn_ln_w, attn_ln_b;
    uint64_t attn_qkv_w, attn_qkv_b;
    uint64_t attn_proj_w, attn_proj_b;
    uint64_t dw2_w, dw2_b;
    uint64_t ffn_ln_w, ffn_ln_b;
    uint64_t ffn_fc1_w, ffn_fc1_b;
    uint64_t ffn_fc2_w, ffn_fc2_b;
};

struct DaViTBlockPair {
    DaViTSubBlockOff sp;
    DaViTSubBlockOff ch;
};

struct DaViTStage {
    int dim = 0, depth = 0, heads = 0, groups = 0;
    int H = 0, W = 0, N = 0;
    int prenorm = 0;
    uint64_t conv_proj_w = 0, conv_proj_b = 0;
    uint64_t conv_norm_w = 0, conv_norm_b = 0;
    std::vector<DaViTBlockPair> blocks;
};

struct EncLayerOff {
    uint64_t qkv_w, qkv_b;
    uint64_t out_w, out_b;
    uint64_t attn_ln_w, attn_ln_b;
    uint64_t fc1_w, fc1_b;
    uint64_t fc2_w, fc2_b;
    uint64_t final_ln_w, final_ln_b;
};

struct DecLayerOff {
    uint64_t sa_qkv_f16, sa_qkv_q8, sa_qkv_s8, sa_qkv_b;
    uint64_t sa_out_f16, sa_out_q8, sa_out_s8, sa_out_b;
    uint64_t sa_ln_w, sa_ln_b;
    uint64_t xa_q_f16, xa_q_q8, xa_q_s8, xa_q_b;
    uint64_t xa_kv_f16, xa_kv_b;
    uint64_t xa_out_f16, xa_out_q8, xa_out_s8, xa_out_b;
    uint64_t xa_ln_w, xa_ln_b;
    uint64_t fc1_f16, fc1_q8, fc1_s8, fc1_b;
    uint64_t fc2_f16, fc2_q8, fc2_s8, fc2_b;
    uint64_t final_ln_w, final_ln_b;
};

// On-GPU On-GPU 12-bit BF16-precision (BF12: lossless for BF16, 25% smaller than FP16) or bit-exact 14-bit FP16 (FP14) compressed matrix + CSR escapes
struct CompWeight {
    int mode = 0;            // 1 = FP14 (bit-exact FP16), 2 = BF12 (BF16-precision, lossless for BF16, + FP16 escapes)
    int N = 0, K = 0;
    uint32_t exp_base = 0;
    uint32_t n_esc = 0;
    void* d_plane0 = nullptr; // BF12: sm8 [N*K];        FP14: lo8 [N*K]
    void* d_plane1 = nullptr; // BF12: exp4 [N*(K/8)];   FP14: mid4 [N*(K/8)]
    void* d_plane2 = nullptr; // BF12: nullptr;          FP14: hi2 [N*(K/8)] (uint16)
    void* d_esc_off = nullptr; // uint32 [N+1]
    void* d_esc_kv  = nullptr; // uint32 [max(1, n_esc)]
};

struct EncGraphKey {
    int T, xkv_q8;
    bool operator==(const EncGraphKey& o) const { return T == o.T && xkv_q8 == o.xkv_q8; }
};
struct EncGraphHash {
    size_t operator()(const EncGraphKey& k) const { return (size_t)k.T * 31ULL + (size_t)k.xkv_q8; }
};

struct DecGraphKey {
    int beam_size, dec_q, log_q, xkv_q8, steps, forced_eos;  // forced_eos is a captured filter argument
    bool operator==(const DecGraphKey& o) const {
        return beam_size == o.beam_size && dec_q == o.dec_q && log_q == o.log_q &&
               xkv_q8 == o.xkv_q8 && steps == o.steps && forced_eos == o.forced_eos;
    }
};
struct DecGraphHash {
    size_t operator()(const DecGraphKey& k) const {
        return ((((((size_t)k.beam_size * 17ULL + (size_t)k.dec_q) * 17ULL + (size_t)k.log_q) * 17ULL +
                  (size_t)k.xkv_q8) * 131ULL + (size_t)k.steps) * 2ULL + (size_t)k.forced_eos);
    }
};

struct GraphSlot {
    int seen = 0;
    cudaGraphExec_t exec = nullptr;
};

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }
static inline void free_pin(void*& p) { if (p) { cudaFreeHost(p); p = nullptr; } }

// Allocations that belong together. After the first failure the others are not tried, and their pointers stay null.
struct Room {
    cudaError_t err = cudaSuccess;
    void card(void*& p, size_t bytes)   { if (err == cudaSuccess && (err = cudaMalloc(&p, bytes)) != cudaSuccess) p = nullptr; }
    void pinned(void*& p, size_t bytes) { if (err == cudaSuccess && (err = cudaMallocHost(&p, bytes)) != cudaSuccess) p = nullptr; }
    bool made(const char* what) const {
        if (err != cudaSuccess) g_last_error = std::string("No memory for ") + what + ": " + cudaGetErrorString(err);
        return err == cudaSuccess;
    }
};

static bool parse_fl_json(
    const std::string& json_path,
    std::unordered_map<std::string, int>& cfg_ints,
    double& cfg_eps,
    std::unordered_map<std::string, uint64_t>& offsets)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, g_last_error) || root.type != tfcuda::JsonVal::J_OBJ) {
        if (g_last_error.empty()) g_last_error = "Invalid JSON in " + json_path;
        return false;
    }
    const tfcuda::JsonVal* cfg = root.get("config");
    const tfcuda::JsonVal* offs = root.get("offsets");
    if (!cfg || !offs) { g_last_error = "Manifest missing config/offsets"; return false; }
    for (const auto& kv : cfg->oval) {
        if (kv.first == "eps") cfg_eps = kv.second->as_double(1e-5);
        else cfg_ints[kv.first] = kv.second->as_int(0);
    }
    for (const auto& kv : offs->oval) {
        offsets[kv.first] = kv.second->as_u64(0);
    }
    return true;
}

// An image stage with more than kBandElems residual values runs in bands of kBandRows rows, which is a
// multiple of the attention window. Measured on an L4 with 48 MB of L2.
constexpr int kBandElems = 2000000, kBandRows = 48;
constexpr int kChanSplits[4] = { 64, 32, 16, 6 };  // parts of the image whose channel scores are summed apart

struct LtAdapter {
    tfcuda::Context* ctx = nullptr;
    bool gemm_nt(const void* dX, const void* dW, void* dY,
                 int M, int N, int K, bool out_f32, float alpha = 1.0f, float beta = 0.0f) {
        return tfcuda::lt_gemm_nt(*ctx, M, N, K,
                                  CUDA_R_16F, dX, CUDA_R_16F, dW,
                                  out_f32 ? CUDA_R_32F : CUDA_R_16F, dY,
                                  alpha, beta);
    }
    void destroy() {}
};

struct Florence2CudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    LtAdapter lt;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod_fl = nullptr;
    CUmodule mod_dec = nullptr;

    int image_size = 768;
    int window_size = 12;
    int proj_dim = 768;
    int D = 768, H = 12, Dh = 64, d_ff = 3072;
    int n_enc = 6, n_dec = 6;
    int vocab = 51289, max_pos = 1024;
    float eps = 1e-5f;

    DaViTStage stages[4];
    uint64_t o_pos_col = 0, o_pos_row = 0, o_temp_emb = 0;
    uint64_t o_img_proj_w = 0, o_img_proj_norm_w = 0, o_img_proj_norm_b = 0;
    uint64_t o_shared_f16 = 0, o_shared_q8 = 0, o_shared_s8 = 0;
    uint64_t o_enc_pos = 0, o_enc_ln_emb_w = 0, o_enc_ln_emb_b = 0;
    std::vector<EncLayerOff> enc_L;
    uint64_t o_dec_pos = 0, o_dec_ln_emb_w = 0, o_dec_ln_emb_b = 0;
    std::vector<DecLayerOff> dec_L;

    int last_enc_len = 0;
    bool has_cached_img = false;

    // Kernels (mod_fl)
    CUfunction fn_ln_f16 = nullptr, fn_ln_f32_inplace = nullptr;
    CUfunction fn_resize_h = nullptr, fn_resize_v_norm = nullptr, fn_nchw_to_nhwc = nullptr, fn_nchw_f16_to_nhwc = nullptr;
    CUfunction fn_im2col_stem = nullptr, fn_im2col_3x3_s2 = nullptr;
    CUfunction fn_stem_bias_ln = nullptr;
    CUfunction fn_add_bias_f32 = nullptr, fn_bias_gelu_f16 = nullptr;
    CUfunction fn_dwconv_res_ln = nullptr, fn_dwconv_res_ln_wide = nullptr;
    CUfunction fn_win_attn = nullptr;
    CUfunction fn_chan_qk_split = nullptr, fn_chan_softmax = nullptr, fn_chan_apply = nullptr;
    CUfunction fn_img_add_pos = nullptr, fn_img_mean = nullptr;
    CUfunction fn_enc_merge_embed = nullptr, fn_enc_add_bias_ln = nullptr, fn_enc_flash_attn = nullptr;
    CUfunction fn_xkv_split_f16 = nullptr, fn_xkv_split_q8 = nullptr;

    // Kernels (mod_dec)
    CUfunction fn_dec_embed_ln = nullptr, fn_dec_norm = nullptr;
    CUfunction fn_dec_self_attn = nullptr, fn_dec_xattn_reduce = nullptr;
    CUfunction fn_fl_filter_topk = nullptr, fn_fl_beam_commit = nullptr;
    CUfunction fn_step[2] = {};  // for one beam and for up to three
    CUfunction fn_gemv_q8[4][2] = {};
    CUfunction fn_gemv_f16[4][2] = {};
    CUfunction fn_gemv_q8_lm[4] = {};
    CUfunction fn_gemv_f16_lm[4] = {};
    CUfunction fn_gemv_q8_lm_jit[4] = {};
    CUfunction fn_gemv_f16_lm_jit[4] = {};
    CUfunction fn_gemv_bf12[4][2] = {};
    CUfunction fn_gemv_bf12_lm[4] = {};
    CUfunction fn_gemv_fp14[4][2] = {};
    CUfunction fn_gemv_fp14_lm[4] = {};
    CUfunction fn_xattn_split[4] = {};
    CUfunction fn_xattn_fused[4] = {};
    CUfunction fn_bf12_hist = nullptr, fn_bf12_count = nullptr, fn_bf12_pack = nullptr;
    CUfunction fn_fp14_hist = nullptr, fn_fp14_count = nullptr, fn_fp14_pack = nullptr;

    // Lever 4 runtime knobs (env-configurable for strict A/B benchmarking)
    int fp16_comp_mode = 0;   // TF_FL_FP16_COMP: 0=raw FP16, 1=FP14 (bit-exact), 2=BF12 (7-bit mantissas, 25% BW cut)
    int dec_jit_mode   = 0;   // TF_FL_DEC_JIT: 0=fixed warps, 1=in-CTA JIT tail-stealing + SMEM X
    int xattn_fused    = 0;   // TF_FL_XATTN_FUSED: 0=2-launch (pruned 1: -2% slower inside CUDA Graph)
    std::unordered_map<uint64_t, CompWeight> comp_weights;
    void* d_xattn_arrived = nullptr;

    // The persistent decode step: its blocks (0: the device or the model does not allow it) and buffers
    int step_blocks = 0;
    FlStepParams step_params{};
    void *d_step_arrived = nullptr, *d_step_buf = nullptr;

    // Several texts at once, see tf_florence2_rows.h. Compiled and allocated by the first batch.
    std::string dec_path;
    CUmodule mod_rows = nullptr;
    CUfunction fn_rows_embed = nullptr, fn_rows_split = nullptr, fn_rows_self = nullptr, fn_rows_reduce = nullptr;
    CUfunction fn_rows_filter = nullptr, fn_rows_commit = nullptr, fn_rows_xattn[4] = {}, fn_rows_product[3] = {};
    struct RowBuffers { void *state, *self_K, *self_V, *enc_K, *enc_V, *qkv, *res, *q, *attn, *ff, *parts, *logits, *cand_lp, *cand_tok; } rb{};
    void *d_rows = nullptr, *h_rows = nullptr;  // the memory behind rb, and the states on the host
    int cap_rows = 0, cap_all_beams = 0;
    std::vector<int> rows_enc_len;
    std::map<std::array<int, 4>, GraphSlot> rows_graphs;  // texts, beams, steps, forced EOS

    // Dynamic RGB & Resize buffers
    size_t cap_rgb_bytes = 0, cap_tmp_resize_bytes = 0;
    void *d_rgb_in = nullptr, *h_rgb_pin = nullptr;
    void *d_resize_tmp = nullptr;
    void *d_nchw_in = nullptr, *h_nchw_pin = nullptr;
    cudaEvent_t ev_pixels = nullptr;  // the caller's work that writes a borrowed image
    void *d_img_nhwc = nullptr;

    // DaViT scratch buffers
    void *d_res_a = nullptr, *d_res_b = nullptr;
    void *d_xnorm = nullptr, *d_attn_out = nullptr, *d_vis_ff = nullptr;
    void *d_chan_part = nullptr, *d_chan_attn = nullptr;
    void *d_img_577 = nullptr, *d_img_features = nullptr;

    // BART Encoder scratch buffers
    void *d_enc_prompt = nullptr, *h_enc_prompt_pin = nullptr;
    void *d_enc_res = nullptr, *d_enc_f16 = nullptr, *d_enc_ff = nullptr, *d_enc_attn = nullptr;

    // Cross-KV buffers (6 decoder layers)
    void *d_xK_f16 = nullptr, *d_xV_f16 = nullptr;
    void *d_xK_q8 = nullptr, *d_xK_s8 = nullptr, *d_xV_q8 = nullptr, *d_xV_s8 = nullptr;
    size_t xkv_f16_layer_bytes = 0, xkv_q8_layer_bytes = 0, xkv_s8_layer_bytes = 0;

    // Decoder buffers
    void *d_self_K = nullptr, *d_self_V = nullptr;
    size_t self_kv_layer_bytes = 0;
    void *d_dec_res = nullptr, *d_dec_q = nullptr, *d_dec_attn = nullptr, *d_dec_ff = nullptr;
    void *d_xattn_part = nullptr, *d_logits = nullptr, *d_cand_lp = nullptr, *d_cand_tok = nullptr;
    void *d_state = nullptr, *h_state_pin = nullptr;
    void *d_dec_prompt = nullptr, *h_dec_prompt_pin = nullptr;

    // CUDA Graphs
    GraphSlot davit_graph;
    std::unordered_map<EncGraphKey, GraphSlot, EncGraphHash> enc_graphs;
    std::unordered_map<DecGraphKey, GraphSlot, DecGraphHash> dec_graphs;

    // Required tensor: a missing key is recorded and fails create (never silent offset 0).
    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args)
    {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);  // synchronize() reports a failure
    }

    int cap_idx_for(int beam_size) const {
        if (beam_size <= 1) return 0;
        if (beam_size <= 3) return 1;
        if (beam_size <= 5) return 2;
        return 3;
    }
    int cap_val_for(int cap_idx) const {
        static const int caps[4] = { 1, 3, 5, 8 };
        return caps[cap_idx];
    }

    bool init(const char* fl_cuh_in, const char* dec_cuh_in, const char* tfw_path_in) {
        if (!tfw_path_in || !tfw_path_in[0]) { g_last_error = "Null or empty tfw_path"; return false; }
        std::string tfw_path(tfw_path_in);
        std::string fl_cuh = (fl_cuh_in && fl_cuh_in[0])
            ? std::string(fl_cuh_in)
            : tfcuda::resolve_shader_path("tf_florence2_cuda.cuh", "florence2");
        std::string dec_cuh = (dec_cuh_in && dec_cuh_in[0])
            ? std::string(dec_cuh_in)
            : tfcuda::resolve_shader_path("tf_transformer_dec_cuda.cuh", "florence2");
        if (fl_cuh.empty() || dec_cuh.empty()) {
            g_last_error = "Failed to resolve Florence-2 CUDA shader files";
            return false;
        }
        if (!tfcuda::init_context(ctx, 0, 32)) { g_last_error = ctx.last_error; return false; }
        // The DaViT attentions and the encoder attention compile to EMPTY bodies without FP16 tensor cores
        // (#if TF_HAS_MMA_SM75, no #else): fail closed, never silent garbage.
        if (ctx.sm_arch < 75) {
            g_last_error = "Florence-2 CUDA engine requires compute capability >= 7.5 (Turing+); found sm_" +
                           std::to_string(ctx.sm_arch) + " (" + ctx.device_name + ")";
            return false;
        }
        lt.ctx = &ctx;

        std::unordered_map<std::string, int> ci;
        double ceps = 1e-5;
        if (!parse_fl_json(tfw_path + ".json", ci, ceps, offsets)) return false;

        image_size  = ci["image_size"];
        window_size = ci["window_size"];
        proj_dim    = ci["proj_dim"];
        D           = ci["d_model"];
        H           = ci["enc_heads"];
        Dh          = ci["d_head"];
        d_ff        = ci["enc_ffn"];
        n_enc       = ci["enc_layers"];
        n_dec       = ci["dec_layers"];
        vocab       = ci["vocab_size"];
        max_pos     = ci["max_pos"];
        eps         = (float)ceps;

        int Hs[4] = { image_size / 4, image_size / 8, image_size / 16, image_size / 32 };
        for (int s = 0; s < 4; ++s) {
            stages[s].dim     = ci["dim" + std::to_string(s)];
            stages[s].depth   = ci["depth" + std::to_string(s)];
            stages[s].heads   = ci["heads" + std::to_string(s)];
            stages[s].groups  = ci["groups" + std::to_string(s)];
            stages[s].prenorm = ci["prenorm" + std::to_string(s)];
            stages[s].H       = Hs[s];
            stages[s].W       = Hs[s];
            stages[s].N       = Hs[s] * Hs[s];
            if (stages[s].dim < 8 || stages[s].dim > 2048 || stages[s].dim % 8) {
                g_last_error = "image stage " + std::to_string(s) + " has " + std::to_string(stages[s].dim) + " channels, not a multiple of 8 up to 2048";
                return false;
            }
        }

        std::string s_fl  = tfcuda::read_text_file_str(fl_cuh);
        std::string s_dec = tfcuda::read_text_file_str(dec_cuh);
        dec_path = dec_cuh;
        if (s_fl.empty() || s_dec.empty()) {
            g_last_error = "Failed to read CUDA .cuh source files";
            return false;
        }
        mod_fl = tfcuda::compile_or_load_module(ctx, "tf_fl2_enc", s_fl, {}, false);
        if (!mod_fl) { g_last_error = ctx.last_error; return false; }
        // The persistent step takes 8 s to compile, so only where it can run
        const bool step = step_supported();
        if (step) s_dec += std::string("\n") + kFlStepTypes + kFlStepKernels;
        mod_dec = tfcuda::compile_or_load_module(ctx, "tf_fl2_dec", s_dec, {}, false);
        if (!mod_dec) { g_last_error = ctx.last_error; return false; }
        if (!tfcuda::load_tfw_raw(ctx, tfw_path, weights)) {
            g_last_error = ctx.last_error;
            return false;
        }

        auto gfl  = [&](const char* n) { return tfcuda::get_kernel(ctx, mod_fl, n); };
        auto gdec = [&](const char* n) { return tfcuda::get_kernel(ctx, mod_dec, n); };

        fn_ln_f16           = gfl("layernorm_f32_to_f16");
        fn_ln_f32_inplace   = gfl("layernorm_f32_inplace");
        fn_resize_h         = gfl("fl_resize_bicubic_h");
        fn_resize_v_norm    = gfl("fl_resize_bicubic_v_norm");
        fn_nchw_to_nhwc     = gfl("fl_nchw_to_nhwc_f32");
        fn_nchw_f16_to_nhwc = gfl("fl_nchw_f16_to_nhwc_f32");
        fn_im2col_stem      = gfl("fl_im2col_stem_7x7_s4");
        fn_im2col_3x3_s2    = gfl("fl_im2col_3x3_s2_f16");
        fn_stem_bias_ln     = gfl("fl_stem_bias_ln");
        fn_add_bias_f32     = gfl("fl_add_bias_f32_inplace");
        fn_bias_gelu_f16    = gfl("fl_bias_gelu_f16_inplace");
        fn_dwconv_res_ln    = gfl("fl_dwconv3x3_res_ln_f16");
        fn_dwconv_res_ln_wide = gfl("fl_dwconv3x3_res_ln_f16_wide");
        fn_win_attn         = gfl("fl_davit_window_attn_d32");
        fn_chan_qk_split    = gfl("fl_davit_chan_qk_split");
        fn_chan_softmax     = gfl("fl_davit_chan_softmax");
        fn_chan_apply       = gfl("fl_davit_chan_apply");
        fn_img_add_pos      = gfl("fl_img_add_pos_temp");
        fn_img_mean         = gfl("fl_img_spatial_mean");
        fn_enc_merge_embed  = gfl("fl_enc_merge_embed_ln");
        fn_enc_add_bias_ln  = gfl("fl_enc_add_bias_ln_f32_f16");
        fn_enc_flash_attn   = gfl("fl_enc_flash_attn_d64");
        fn_xkv_split_f16    = gfl("fl_xkv_split_f16");
        fn_xkv_split_q8     = gfl("fl_xkv_split_q8");

        fn_dec_embed_ln     = gdec("tf_dec_embed_ln");
        fn_dec_norm         = gdec("tf_dec_norm");
        fn_dec_self_attn    = gdec("tf_dec_self_attn");
        fn_dec_xattn_reduce = gdec("tf_dec_cross_attn_reduce");
        fn_fl_filter_topk   = gdec("tf_fl_logits_filter_topk");
        fn_fl_beam_commit   = gdec("tf_fl_beam_commit");

        const int caps[4] = { 1, 3, 5, 8 };
        for (int c = 0; c < 4; ++c) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "tf_dec_cross_attn_split_b%d", caps[c]);
            fn_xattn_split[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_cross_attn_fused_b%d", caps[c]);
            fn_xattn_fused[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_q8_b%d_nb", caps[c]);
            fn_gemv_q8[c][0] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_q8_b%d_b", caps[c]);
            fn_gemv_q8[c][1] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_f16_b%d_nb", caps[c]);
            fn_gemv_f16[c][0] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_f16_b%d_b", caps[c]);
            fn_gemv_f16[c][1] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_q8_lm_b%d", caps[c]);
            fn_gemv_q8_lm[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_f16_lm_b%d", caps[c]);
            fn_gemv_f16_lm[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_q8_lm_jit_b%d", caps[c]);
            fn_gemv_q8_lm_jit[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_f16_lm_jit_b%d", caps[c]);
            fn_gemv_f16_lm_jit[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_bf12_b%d_nb", caps[c]);
            fn_gemv_bf12[c][0] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_bf12_b%d_b", caps[c]);
            fn_gemv_bf12[c][1] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_bf12_lm_b%d", caps[c]);
            fn_gemv_bf12_lm[c] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_fp14_b%d_nb", caps[c]);
            fn_gemv_fp14[c][0] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_fp14_b%d_b", caps[c]);
            fn_gemv_fp14[c][1] = gdec(buf);
            std::snprintf(buf, sizeof(buf), "tf_dec_gemv_fp14_lm_b%d", caps[c]);
            fn_gemv_fp14_lm[c] = gdec(buf);
        }
        fn_bf12_hist  = gdec("tf_compress_f16_to_bf12_hist");
        fn_bf12_count = gdec("tf_compress_f16_to_bf12_count");
        fn_bf12_pack  = gdec("tf_compress_f16_to_bf12_pack");
        if (step) {
            fn_step[0] = gdec("fl_step_b1");
            fn_step[1] = gdec("fl_step_b3");
        }
        fn_fp14_hist  = gdec("tf_compress_f16_to_fp14_hist");
        fn_fp14_count = gdec("tf_compress_f16_to_fp14_count");
        fn_fp14_pack  = gdec("tf_compress_f16_to_fp14_pack");

        if (const char* e = std::getenv("TF_FL_FP16_COMP")) fp16_comp_mode = std::atoi(e);
        if (const char* e = std::getenv("TF_FL_DEC_JIT"))   dec_jit_mode   = std::atoi(e);
        if (const char* e = std::getenv("TF_FL_XATTN_FUSED")) xattn_fused  = std::atoi(e);

        if (!fn_win_attn || !fn_enc_flash_attn || !fn_gemv_q8[1][1] || !fn_gemv_q8_lm[1] || !fn_fl_beam_commit) {
            g_last_error = ctx.last_error;
            return false;
        }

        // Resolve all weight offsets
        auto load_sub = [&](const std::string& pfx, DaViTSubBlockOff& sb) {
            sb.dw1_w       = off(pfx + ".dw1.w");       sb.dw1_b       = off(pfx + ".dw1.b");
            sb.attn_ln_w   = off(pfx + ".attn.ln.w");   sb.attn_ln_b   = off(pfx + ".attn.ln.b");
            sb.attn_qkv_w  = off(pfx + ".attn.qkv.w");  sb.attn_qkv_b  = off(pfx + ".attn.qkv.b");
            sb.attn_proj_w = off(pfx + ".attn.proj.w"); sb.attn_proj_b = off(pfx + ".attn.proj.b");
            sb.dw2_w       = off(pfx + ".dw2.w");       sb.dw2_b       = off(pfx + ".dw2.b");
            sb.ffn_ln_w    = off(pfx + ".ffn.ln.w");    sb.ffn_ln_b    = off(pfx + ".ffn.ln.b");
            sb.ffn_fc1_w   = off(pfx + ".ffn.fc1.w");   sb.ffn_fc1_b   = off(pfx + ".ffn.fc1.b");
            sb.ffn_fc2_w   = off(pfx + ".ffn.fc2.w");   sb.ffn_fc2_b   = off(pfx + ".ffn.fc2.b");
        };
        for (int s = 0; s < 4; ++s) {
            DaViTStage& st = stages[s];
            std::string cpfx = "vis.conv." + std::to_string(s);
            st.conv_proj_w = off(cpfx + ".proj.w"); st.conv_proj_b = off(cpfx + ".proj.b");
            st.conv_norm_w = off(cpfx + ".norm.w"); st.conv_norm_b = off(cpfx + ".norm.b");
            st.blocks.resize((size_t)st.depth);
            for (int b = 0; b < st.depth; ++b) {
                std::string bpfx = "vis.s" + std::to_string(s) + ".b" + std::to_string(b);
                load_sub(bpfx + ".sp", st.blocks[b].sp);
                load_sub(bpfx + ".ch", st.blocks[b].ch);
            }
        }
        o_pos_col = off("vis.pos_col"); o_pos_row = off("vis.pos_row"); o_temp_emb = off("vis.temp_emb");
        o_img_proj_w = off("vis.proj.w"); o_img_proj_norm_w = off("vis.proj_norm.w"); o_img_proj_norm_b = off("vis.proj_norm.b");
        o_shared_f16 = off_opt("lm.shared.f16"); o_shared_q8 = off_opt("lm.shared.q8"); o_shared_s8 = off_opt("lm.shared.s8");
        o_enc_pos = off("enc.pos_emb"); o_enc_ln_emb_w = off("enc.ln_emb.w"); o_enc_ln_emb_b = off("enc.ln_emb.b");

        enc_L.resize((size_t)n_enc);
        for (int l = 0; l < n_enc; ++l) {
            std::string p = "enc.L" + std::to_string(l);
            enc_L[l].qkv_w = off(p + ".qkv.w"); enc_L[l].qkv_b = off(p + ".qkv.b");
            enc_L[l].out_w = off(p + ".out.w"); enc_L[l].out_b = off(p + ".out.b");
            enc_L[l].attn_ln_w = off(p + ".attn_ln.w"); enc_L[l].attn_ln_b = off(p + ".attn_ln.b");
            enc_L[l].fc1_w = off(p + ".fc1.w"); enc_L[l].fc1_b = off(p + ".fc1.b");
            enc_L[l].fc2_w = off(p + ".fc2.w"); enc_L[l].fc2_b = off(p + ".fc2.b");
            enc_L[l].final_ln_w = off(p + ".final_ln.w"); enc_L[l].final_ln_b = off(p + ".final_ln.b");
        }
        o_dec_pos = off("dec.pos_emb"); o_dec_ln_emb_w = off("dec.ln_emb.w"); o_dec_ln_emb_b = off("dec.ln_emb.b");
        dec_L.resize((size_t)n_dec);
        for (int l = 0; l < n_dec; ++l) {
            std::string p = "dec.L" + std::to_string(l);
            dec_L[l].sa_qkv_f16 = off_opt(p + ".sa_qkv.f16"); dec_L[l].sa_qkv_q8 = off_opt(p + ".sa_qkv.q8"); dec_L[l].sa_qkv_s8 = off_opt(p + ".sa_qkv.s8"); dec_L[l].sa_qkv_b = off(p + ".sa_qkv.b");
            dec_L[l].sa_out_f16 = off_opt(p + ".sa_out.f16"); dec_L[l].sa_out_q8 = off_opt(p + ".sa_out.q8"); dec_L[l].sa_out_s8 = off_opt(p + ".sa_out.s8"); dec_L[l].sa_out_b = off(p + ".sa_out.b");
            dec_L[l].sa_ln_w = off(p + ".sa_ln.w"); dec_L[l].sa_ln_b = off(p + ".sa_ln.b");
            dec_L[l].xa_q_f16 = off_opt(p + ".xa_q.f16"); dec_L[l].xa_q_q8 = off_opt(p + ".xa_q.q8"); dec_L[l].xa_q_s8 = off_opt(p + ".xa_q.s8"); dec_L[l].xa_q_b = off(p + ".xa_q.b");
            dec_L[l].xa_kv_f16 = off_opt(p + ".xa_kv.f16"); dec_L[l].xa_kv_b = off(p + ".xa_kv.b");
            dec_L[l].xa_out_f16 = off_opt(p + ".xa_out.f16"); dec_L[l].xa_out_q8 = off_opt(p + ".xa_out.q8"); dec_L[l].xa_out_s8 = off_opt(p + ".xa_out.s8"); dec_L[l].xa_out_b = off(p + ".xa_out.b");
            dec_L[l].xa_ln_w = off(p + ".xa_ln.w"); dec_L[l].xa_ln_b = off(p + ".xa_ln.b");
            dec_L[l].fc1_f16 = off_opt(p + ".fc1.f16"); dec_L[l].fc1_q8 = off_opt(p + ".fc1.q8"); dec_L[l].fc1_s8 = off_opt(p + ".fc1.s8"); dec_L[l].fc1_b = off(p + ".fc1.b");
            dec_L[l].fc2_f16 = off_opt(p + ".fc2.f16"); dec_L[l].fc2_q8 = off_opt(p + ".fc2.q8"); dec_L[l].fc2_s8 = off_opt(p + ".fc2.s8"); dec_L[l].fc2_b = off(p + ".fc2.b");
            dec_L[l].final_ln_w = off(p + ".final_ln.w"); dec_L[l].final_ln_b = off(p + ".final_ln.b");
        }

        // Allocate device & pinned buffers
        Room room;
        size_t img_pix = (size_t)image_size * image_size;
        room.card(d_nchw_in,  img_pix * 3 * 4);
        room.pinned(h_nchw_pin, img_pix * 3 * 4);
        room.card(d_img_nhwc, img_pix * 3 * 4);

        size_t max_vis_elems = (size_t)stages[0].N * stages[0].dim;
        room.card(d_res_a,        max_vis_elems * 4);
        room.card(d_res_b,        max_vis_elems * 4);
        room.card(d_xnorm,        max_vis_elems * 2);
        room.card(d_attn_out,     max_vis_elems * 2);
        room.card(d_vis_ff,       max_vis_elems * 4 * 2);
        size_t chan_parts = 0, chan_groups = 0;  // of 32 x 32 scores
        for (int s = 0; s < 4; ++s) {
            chan_parts  = std::max(chan_parts, (size_t)stages[s].groups * kChanSplits[s]);
            chan_groups = std::max(chan_groups, (size_t)stages[s].groups);
        }
        room.card(d_chan_part,    chan_parts * 1024 * 4);
        room.card(d_chan_attn,    chan_groups * 1024 * 2);
        room.card(d_img_577,      577 * stages[3].dim * 2);
        room.card(d_img_features, 577 * proj_dim * 4);

        room.card(d_enc_prompt,   512 * 4);
        room.pinned(h_enc_prompt_pin, 512 * 4);
        room.card(d_enc_res,      (size_t)kMaxEncLen * D * 4);
        room.card(d_enc_f16,      (size_t)kMaxEncLen * D * 2);
        room.card(d_enc_ff,       (size_t)kMaxEncLen * d_ff * 2);
        room.card(d_enc_attn,     (size_t)kMaxEncLen * D * 2);

        xkv_f16_layer_bytes = (size_t)H * kMaxEncLen * Dh * 2;
        xkv_q8_layer_bytes  = (size_t)H * kMaxEncLen * Dh;
        xkv_s8_layer_bytes  = (size_t)H * kMaxEncLen * 2 * 2;
        room.card(d_xK_f16, (size_t)n_dec * xkv_f16_layer_bytes);
        room.card(d_xV_f16, (size_t)n_dec * xkv_f16_layer_bytes);
        room.card(d_xK_q8,  (size_t)n_dec * xkv_q8_layer_bytes);
        room.card(d_xK_s8,  (size_t)n_dec * xkv_s8_layer_bytes);
        room.card(d_xV_q8,  (size_t)n_dec * xkv_q8_layer_bytes);
        room.card(d_xV_s8,  (size_t)n_dec * xkv_s8_layer_bytes);

        self_kv_layer_bytes = (size_t)kMaxBeams * H * kMaxDecCtx * Dh * 2;
        room.card(d_self_K, (size_t)n_dec * self_kv_layer_bytes);
        room.card(d_self_V, (size_t)n_dec * self_kv_layer_bytes);

        int max_dec_rows = 64;
        room.card(d_dec_res,    (size_t)max_dec_rows * D * 4);
        room.card(d_dec_q,      (size_t)max_dec_rows * D * 4);
        room.card(d_dec_attn,   (size_t)max_dec_rows * D * 4);
        room.card(d_dec_ff,     (size_t)max_dec_rows * d_ff * 4);
        room.card(d_xattn_part, (size_t)max_dec_rows * H * kXAttnSplit * 66 * 4);
        room.card(d_logits,     (size_t)kMaxBeams * vocab * 4);
        room.card(d_cand_lp,    (size_t)kMaxBeams * 16 * 4);
        room.card(d_cand_tok,   (size_t)kMaxBeams * 16 * 4);

        room.card(d_state, sizeof(DecState));
        room.pinned(h_state_pin, sizeof(DecState));
        room.card(d_dec_prompt, 64 * 4);
        room.pinned(h_dec_prompt_pin, 64 * 4);
        // Zero-initialized lock-free split-K self-reset arrival counters (n_dec layers * max_bblk * H)
        size_t ctr_count = (size_t)n_dec * 64 * (size_t)H;
        room.card(d_xattn_arrived, ctr_count * sizeof(int));
        if (!room.made("the model's buffers")) return false;
        cudaMemsetAsync(d_xattn_arrived, 0, ctr_count * sizeof(int), ctx.stream);

        // Opt-in: BF12 (rounded) or FP14 (bit-exact) decoder weights, compressed on the GPU at load time
        if (fp16_comp_mode == 1 || fp16_comp_mode == 2) {
            if (!build_compressed_dec_weights(fp16_comp_mode)) return false;
        }
        prepare_step();

        return finished("initialization");
    }

    // Waits for the stream; false with g_last_error set if anything queued in this call failed.
    bool finished(const char* what) {
        const cudaError_t ce = tfcuda::synchronize(ctx);
        if (ce != cudaSuccess) g_last_error = std::string(what) + " failed: " + cudaGetErrorString(ce);
        return ce == cudaSuccess;
    }

    // The persistent step is written for the base model. It needs a block on every processor, and one for
    // every self-attention head of three beams. It asks for the 12 MB of the next layer while it reads the
    // current one, which the L2 cache of Turing and of sm_86 cannot hold. TF_FL_STEP=0 turns it off.
    bool step_supported() const {
        const char* mode = std::getenv("TF_FL_STEP");
        int cooperative = 0;
        return !(mode && std::atoi(mode) == 0) && ctx.cc_major >= 8 && !(ctx.cc_major == 8 && ctx.cc_minor == 6) &&
               D == 768 && d_ff == 3072 && n_dec == 6 && H * Dh == D && Dh == 64 && ctx.sm_count >= 3 * H &&
               cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, ctx.device_id) == cudaSuccess && cooperative;
    }

    // Without the kernels, room for their blocks or BF12 weights the separate kernels decode.
    void prepare_step() {
        for (int i = 0; i < 2; ++i) {
            int per_sm = 0;
            if (!fn_step[i] || cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn_step[i], kFlStepThreads[i], 0) != CUDA_SUCCESS || per_sm < 1) return;
        }
        bool ok = true;
        auto matrix = [&](uint64_t weight, const void* bias) {
            auto it = comp_weights.find(weight);
            if (it == comp_weights.end() || it->second.mode != 2) { ok = false; return FlStepMat{}; }
            const CompWeight& w = it->second;
            return FlStepMat{ (const unsigned char*)w.d_plane0, (const unsigned*)w.d_plane1, (const unsigned*)w.d_esc_off,
                              (const unsigned*)w.d_esc_kv, (const float*)bias, w.exp_base - 1u, (unsigned)w.N };
        };
        FlStepParams& p = step_params;
        for (int l = 0; l < n_dec; ++l) {
            const DecLayerOff& o = dec_L[l];
            p.layer[l] = {
                { matrix(o.sa_qkv_f16, wptr(o.sa_qkv_b)), matrix(o.sa_out_f16, wptr(o.sa_out_b)), matrix(o.xa_q_f16, wptr(o.xa_q_b)),
                  matrix(o.xa_out_f16, wptr(o.xa_out_b)), matrix(o.fc1_f16, wptr(o.fc1_b)), matrix(o.fc2_f16, wptr(o.fc2_b)) },
                { (const float*)wptr(o.sa_ln_w), (const float*)wptr(o.xa_ln_w), (const float*)wptr(o.final_ln_w) },
                { (const float*)wptr(o.sa_ln_b), (const float*)wptr(o.xa_ln_b), (const float*)wptr(o.final_ln_b) },
                (char*)d_self_K + (size_t)l * self_kv_layer_bytes, (char*)d_self_V + (size_t)l * self_kv_layer_bytes,
                (char*)d_xK_f16 + (size_t)l * xkv_f16_layer_bytes, (char*)d_xV_f16 + (size_t)l * xkv_f16_layer_bytes };
        }
        p.lm = matrix(o_shared_f16, nullptr);
        p.tokens = wptr(o_shared_f16);
        p.positions = (const float*)wptr(o_dec_pos);
        p.norm_w = (const float*)wptr(o_dec_ln_emb_w);
        p.norm_b = (const float*)wptr(o_dec_ln_emb_b);
        p.x = (float*)d_dec_res;
        p.q = (float*)d_dec_q;
        p.act = (float*)d_dec_ff;
        p.logits = (float*)d_logits;
        p.layers = n_dec; p.D = D; p.H = H; p.ffn = d_ff; p.max_ctx = kMaxDecCtx;
        p.eps = eps;
        p.scale = 1.4426950408889634f / std::sqrt((float)Dh);
        if (!ok) return;
        // Normalised rows of three beams, then sums and (maximum, mass) of 16 key ranges
        const size_t rows = (size_t)3 * D, part = 16 * rows, moments = (size_t)3 * H * 16 * 2;
        if (cudaMalloc(&d_step_buf, (rows + part + moments) * 4) != cudaSuccess || cudaMalloc(&d_step_arrived, 4) != cudaSuccess ||
            cudaMemsetAsync(d_step_arrived, 0, 4, ctx.stream) != cudaSuccess) return;
        p.xn = (float*)d_step_buf;
        p.part = p.xn + rows;
        p.moments = p.part + part;
        // A finished state makes the kernel return at once, so this only asks whether the device takes the grid.
        std::memset(h_state_pin, 0, sizeof(DecState));
        static_cast<DecState*>(h_state_pin)->done = 1;
        if (tfcuda::upload(ctx, d_state, h_state_pin, sizeof(DecState)) != cudaSuccess) return;
        step_blocks = ctx.sm_count;
        if (launch_step(1)) launch_step(3);
        cudaStreamSynchronize(ctx.stream);
    }

    // False if the device refuses the grid. Nothing has run then.
    bool launch_step(int beam_size) {
        void* args[] = { &d_state, &d_step_arrived, &step_params };
        const int several = beam_size > 1;
        if (cuLaunchCooperativeKernel(fn_step[several], (unsigned)step_blocks, 1, 1, kFlStepThreads[several], 1, 1, 0, (CUstream)ctx.stream, args) == CUDA_SUCCESS) return true;
        step_blocks = 0;
        return false;
    }

    // False if the card has no memory for it.
    bool compress_one_matrix(uint64_t f16_off, int N, int K, int mode) {
        if ((K & 255) != 0 || f16_off == 0) return true;
        if (comp_weights.count(f16_off)) return true;
        const void* dW = wptr(f16_off);
        int total = N * K;
        int nbins = (mode == 2) ? 256 : 32;
        int win   = (mode == 2) ? 15  : 7;

        Room room;
        void* d_hist = nullptr;
        room.card(d_hist, (size_t)nbins * sizeof(unsigned int));
        if (!d_hist) return room.made("compressed weights");
        cudaMemsetAsync(d_hist, 0, (size_t)nbins * sizeof(unsigned int), ctx.stream);
        void* hargs[] = { &dW, &d_hist, &total };
        launch(mode == 2 ? fn_bf12_hist : fn_fp14_hist, 256, 1, 1, 256, 1, 1, hargs);
        std::vector<unsigned int> h_hist((size_t)nbins, 0u);
        cudaMemcpyAsync(h_hist.data(), d_hist, (size_t)nbins * sizeof(unsigned int), cudaMemcpyDeviceToHost, ctx.stream);
        cudaStreamSynchronize(ctx.stream);
        cudaFree(d_hist);

        uint32_t best_base = (mode == 2) ? 110u : 3u;
        uint64_t best_cov = 0;
        for (int b = 1; b + win <= nbins - 1; ++b) {
            uint64_t s = 0;
            for (int j = 0; j < win; ++j) s += h_hist[(size_t)(b + j)];
            if (s > best_cov) { best_cov = s; best_base = (uint32_t)b; }
        }

        void* d_rcnt = nullptr;
        room.card(d_rcnt, (size_t)N * sizeof(uint32_t));
        if (!d_rcnt) return room.made("compressed weights");
        void* cargs[] = { &dW, &d_rcnt, &N, &K, &best_base };
        launch(mode == 2 ? fn_bf12_count : fn_fp14_count, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, cargs);
        std::vector<uint32_t> h_cnt((size_t)N, 0u);
        cudaMemcpyAsync(h_cnt.data(), d_rcnt, (size_t)N * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream);
        cudaStreamSynchronize(ctx.stream);
        cudaFree(d_rcnt);

        std::vector<uint32_t> h_off((size_t)N + 1, 0u);
        for (int i = 0; i < N; ++i) h_off[(size_t)i + 1] = h_off[(size_t)i] + h_cnt[(size_t)i];
        uint32_t n_esc = h_off[(size_t)N];

        CompWeight cw;
        cw.mode = mode; cw.N = N; cw.K = K; cw.exp_base = best_base; cw.n_esc = n_esc;
        room.card(cw.d_plane0, (size_t)N * K);
        room.card(cw.d_plane1, (size_t)N * (K >> 3) * sizeof(uint32_t));
        if (mode == 1) room.card(cw.d_plane2, (size_t)N * (K >> 3) * sizeof(uint16_t));
        room.card(cw.d_esc_off, ((size_t)N + 1) * sizeof(uint32_t));
        room.card(cw.d_esc_kv,  (size_t)std::max(1u, n_esc) * sizeof(uint32_t));
        if (room.err != cudaSuccess) {
            for (void** p : { &cw.d_plane0, &cw.d_plane1, &cw.d_plane2, &cw.d_esc_off, &cw.d_esc_kv }) free_dev(*p);
            return room.made("compressed weights");
        }
        cudaMemcpyAsync(cw.d_esc_off, h_off.data(), ((size_t)N + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx.stream);

        if (mode == 2) {
            void* pargs[] = { &dW, &cw.d_plane0, &cw.d_plane1, &cw.d_esc_off, &cw.d_esc_kv, &N, &K, &best_base };
            launch(fn_bf12_pack, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, pargs);
        } else {
            void* pargs[] = { &dW, &cw.d_plane0, &cw.d_plane1, &cw.d_plane2, &cw.d_esc_off, &cw.d_esc_kv, &N, &K, &best_base };
            launch(fn_fp14_pack, (uint32_t)((N + 3) / 4), 1, 1, 128, 1, 1, pargs);
        }
        cudaStreamSynchronize(ctx.stream);
        comp_weights.emplace(f16_off, cw);
        return true;
    }

    bool build_compressed_dec_weights(int mode) {
        if (!compress_one_matrix(o_shared_f16, vocab, D, mode)) return false;
        for (int l = 0; l < n_dec; ++l) {
            const DecLayerOff& lay = dec_L[l];
            if (!compress_one_matrix(lay.sa_qkv_f16, 3 * D, D, mode) ||
                !compress_one_matrix(lay.sa_out_f16, D, D, mode) ||
                !compress_one_matrix(lay.xa_q_f16,   D, D, mode) ||
                !compress_one_matrix(lay.xa_out_f16, D, D, mode) ||
                !compress_one_matrix(lay.fc1_f16,    d_ff, D, mode) ||
                !compress_one_matrix(lay.fc2_f16,    D, d_ff, mode)) return false;
        }
        return true;
    }

    bool ensure_resize_bufs(int src_h, int src_w) {
        Room room;
        size_t need_rgb = (size_t)src_h * src_w * 3;
        if (need_rgb > cap_rgb_bytes) {
            cap_rgb_bytes = std::max(need_rgb, (size_t)2048 * 2048 * 3);
            free_dev(d_rgb_in); free_pin(h_rgb_pin);
            room.card(d_rgb_in, cap_rgb_bytes);
            room.pinned(h_rgb_pin, cap_rgb_bytes);
            if (!h_rgb_pin) cap_rgb_bytes = 0;
        }
        size_t need_tmp = (size_t)src_h * image_size * 3 * 4;
        if (need_tmp > cap_tmp_resize_bytes) {
            cap_tmp_resize_bytes = std::max(need_tmp, (size_t)2048 * image_size * 3 * 4);
            free_dev(d_resize_tmp);
            room.card(d_resize_tmp, cap_tmp_resize_bytes);
            if (!d_resize_tmp) cap_tmp_resize_bytes = 0;
        }
        return room.made("the photo");
    }

    bool encode_preprocess_rgb(const uint8_t* rgb, int src_h, int src_w) {
        if (!ensure_resize_bufs(src_h, src_w)) return false;
        size_t nbytes = (size_t)src_h * src_w * 3;
        std::memcpy(h_rgb_pin, rgb, nbytes);
        cudaMemcpyAsync(d_rgb_in, h_rgb_pin, nbytes, cudaMemcpyHostToDevice, ctx.stream);

        ResizeParams rp { src_h, src_w, image_size, image_size };
        {
            void* args[] = { &d_rgb_in, &d_resize_tmp, &rp };
            launch(fn_resize_h, ((uint32_t)image_size + 15) / 16, ((uint32_t)src_h + 15) / 16, 1, 16, 16, 1, args);
        }
        {
            void* args[] = { &d_resize_tmp, &d_img_nhwc, &rp };
            launch(fn_resize_v_norm, ((uint32_t)image_size + 15) / 16, ((uint32_t)image_size + 15) / 16, 1, 16, 16, 1, args);
        }
        return true;
    }

    int preprocess_rgb(const uint8_t* rgb, int src_h, int src_w, float* out_nhwc, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        if (!encode_preprocess_rgb(rgb, src_h, src_w)) return -1;
        size_t nbytes = (size_t)image_size * image_size * 3 * 4;
        if (out_nhwc) {
            cudaMemcpyAsync(out_nhwc, d_img_nhwc, nbytes, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (!finished("preprocess")) return -1;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // x[M, width] = gelu(x + bias) in place
    void launch_bias_gelu(void* x, const void* bias, int M, int width) {
        AddBias2DParams p { M, width };
        void* args[] = { &x, &bias, &p };
        launch(fn_bias_gelu_f16, ((uint32_t)width / 8 + 63) / 64, ((uint32_t)M + 1) / 2, 1, 64, 1, 1, args);
    }

    // Pure GPU 4-stage DaViT + 2D pos + temporal + spatial mean + projection (100% CUDA Graph capturable!)
    void encode_davit_body() {
        void* cur_res = d_res_a;
        void* nxt_res = d_res_b;
        auto swap_res = [&]() { std::swap(cur_res, nxt_res); };
        const void* pending = nullptr;  // bias of the last projection, added by the kernel that reads cur_res next

        for (int s = 0; s < 4; ++s) {
            const DaViTStage& st = stages[s];
            int C = st.dim, N = st.N, H_s = st.H, W_s = st.W;

            // Rows are independent up to the 3x3 halo and the windows. Working in bands keeps what one step
            // hands to the next in the L2 cache.
            const int band = N * C > kBandElems ? kBandRows : H_s;

            // 1. ConvEmbed
            if (s == 0) {
                for (int y0 = 0; y0 < H_s; y0 += band) {
                    const int rows = std::min(band, H_s - y0), n = rows * W_s;
                    float* out = static_cast<float*>(cur_res) + (size_t)y0 * W_s * C;
                    StemIm2ColParams sp { image_size, image_size, rows, W_s, 160, y0 };
                    void* a0[] = { &d_img_nhwc, &d_vis_ff, &sp };
                    launch(fn_im2col_stem, ((uint32_t)n * 20 + 255) / 256, 1, 1, 256, 1, 1, a0);
                    lt.gemm_nt(d_vis_ff, wptr(st.conv_proj_w), out, n, C, 160, true, 1.0f, 0.0f);
                    const void *pb = wptr(st.conv_proj_b), *nw = wptr(st.conv_norm_w), *nb = wptr(st.conv_norm_b);
                    if (C == 128) {
                        ConvPostParams cpp { n, C, eps };
                        void* a1[] = { &out, &pb, &nw, &nb, &cpp };
                        launch(fn_stem_bias_ln, ((uint32_t)n + 15) / 16, 1, 1, 128, 1, 1, a1);
                    } else {
                        AddBias2DParams abp { n, C };
                        void* a1[] = { &out, &pb, &abp };
                        launch(fn_add_bias_f32, ((uint32_t)(C / 4) + 31) / 32, ((uint32_t)n + 7) / 8, 1, 32, 8, 1, a1);
                        NormParams np { n, C, eps };
                        void* a2[] = { &out, &nw, &nb, &np };
                        launch(fn_ln_f32_inplace, (uint32_t)n, 1, 1, 128, 1, 1, a2);
                    }
                }
            } else {
                const DaViTStage& prev = stages[s - 1];
                const void *nw = wptr(st.conv_norm_w), *nb = wptr(st.conv_norm_b);
                NormParams np { prev.N, prev.dim, eps };
                void* a0[] = { &cur_res, &pending, &nw, &nb, &d_xnorm, &np };
                launch(fn_ln_f16, (uint32_t)prev.N, 1, 1, 128, 1, 1, a0);

                DownIm2ColParams dp { prev.H, prev.W, H_s, W_s, prev.dim };
                void* a1[] = { &d_xnorm, &d_vis_ff, &dp };
                uint32_t bx = 32, by = 4, bz = 2;
                launch(fn_im2col_3x3_s2, ((uint32_t)(prev.dim / 4) + bx - 1) / bx,
                       ((uint32_t)W_s + by - 1) / by, ((uint32_t)H_s + bz - 1) / bz, bx, by, bz, a1);

                lt.gemm_nt(d_vis_ff, wptr(st.conv_proj_w), cur_res, N, C, 9 * prev.dim, true, 1.0f, 0.0f);
                pending = wptr(st.conv_proj_b);
            }

            const uint32_t dw_tpg = (uint32_t)std::min(C > 1024 ? 256 : 128, (C / 4 + 31) / 32 * 32);
            const int n_win_w = W_s / window_size;
            ChanAttnParams cap { N, C, st.groups, kChanSplits[s], 1.0f / std::sqrt((float)N) };
            // Depthwise 3x3 + residual + norm of rows y0.. : cur_res -> nxt_res and d_xnorm
            auto dw_ln = [&](uint64_t dw_w, uint64_t dw_b, uint64_t ln_w, uint64_t ln_b, int y0, int rows) {
                const void *dww = wptr(dw_w), *dwb = wptr(dw_b), *lnw = wptr(ln_w), *lnb = wptr(ln_b);
                DwConvLnParams dp { H_s, W_s, C, y0, rows, eps };
                void* args[] = { &cur_res, &pending, &dww, &dwb, &lnw, &lnb, &nxt_res, &d_xnorm, &dp };
                launch(C > 512 ? fn_dwconv_res_ln_wide : fn_dwconv_res_ln, ((uint32_t)W_s + 1) / 2, ((uint32_t)rows + 7) / 8, 1, dw_tpg, 1, 1, args);
            };
            auto residual_at = [&](int y0) { return static_cast<float*>(nxt_res) + (size_t)y0 * W_s * C; };

            auto run_ffn = [&](const DaViTSubBlockOff& sb) {
                for (int y0 = 0; y0 < H_s; y0 += band) {
                    const int rows = std::min(band, H_s - y0), n = rows * W_s;
                    dw_ln(sb.dw2_w, sb.dw2_b, sb.ffn_ln_w, sb.ffn_ln_b, y0, rows);
                    lt.gemm_nt(d_xnorm, wptr(sb.ffn_fc1_w), d_vis_ff, n, 4 * C, C, false, 1.0f, 0.0f);
                    launch_bias_gelu(d_vis_ff, wptr(sb.ffn_fc1_b), n, 4 * C);
                    lt.gemm_nt(d_vis_ff, wptr(sb.ffn_fc2_w), residual_at(y0), n, C, 4 * C, true, 1.0f, 1.0f);
                }
                swap_res();
                pending = wptr(sb.ffn_fc2_b);
            };

            for (int b = 0; b < st.depth; ++b) {
                const DaViTSubBlockOff& sp = st.blocks[b].sp;
                const DaViTSubBlockOff& ch = st.blocks[b].ch;

                // (a) Spatial Window Attention block
                for (int y0 = 0; y0 < H_s; y0 += band) {
                    const int rows = std::min(band, H_s - y0), n = rows * W_s, n_win = rows / window_size * n_win_w;
                    dw_ln(sp.dw1_w, sp.dw1_b, sp.attn_ln_w, sp.attn_ln_b, y0, rows);
                    lt.gemm_nt(d_xnorm, wptr(sp.attn_qkv_w), d_vis_ff, n, 3 * C, C, false, 1.0f, 0.0f);
                    {
                        WinAttnParams wap { rows, W_s, C, st.heads, window_size, n_win_w, n_win, 1.0f / std::sqrt(32.0f) };
                        const void* qb = wptr(sp.attn_qkv_b);
                        void* args[] = { &d_vis_ff, &qb, &d_attn_out, &wap };
                        uint32_t n_qtiles = (uint32_t)((window_size * window_size + 63) / 64); // 3
                        launch(fn_win_attn, n_qtiles, (uint32_t)st.heads, (uint32_t)n_win, 128, 1, 1, args);
                    }
                    lt.gemm_nt(d_attn_out, wptr(sp.attn_proj_w), residual_at(y0), n, C, C, true, 1.0f, 1.0f);
                }
                swap_res();
                pending = wptr(sp.attn_proj_b);
                run_ffn(sp);

                // (b) Channel Group Attention block: its scores sum over the whole image, so no bands
                dw_ln(ch.dw1_w, ch.dw1_b, ch.attn_ln_w, ch.attn_ln_b, 0, H_s);
                swap_res();
                lt.gemm_nt(d_xnorm, wptr(ch.attn_qkv_w), d_vis_ff, N, 3 * C, C, false, 1.0f, 0.0f);
                {
                    const void* qb = wptr(ch.attn_qkv_b);
                    void* a1[] = { &d_vis_ff, &qb, &d_chan_part, &cap };
                    launch(fn_chan_qk_split, (uint32_t)cap.splits, (uint32_t)st.groups, 1, 128, 1, 1, a1);
                    void* a2[] = { &d_chan_part, &d_chan_attn, &cap };
                    launch(fn_chan_softmax, (uint32_t)st.groups, 1, 1, 128, 1, 1, a2);
                    void* a3[] = { &d_vis_ff, &qb, &d_chan_attn, &d_attn_out, &cap };
                    launch(fn_chan_apply, (uint32_t)((N + 63) / 64), (uint32_t)st.groups, 1, 128, 1, 1, a3);
                }
                lt.gemm_nt(d_attn_out, wptr(ch.attn_proj_w), cur_res, N, C, C, true, 1.0f, 1.0f);
                pending = wptr(ch.attn_proj_b);
                run_ffn(ch);
            }
        }
        {
            const DaViTStage& st = stages[3];
            AddBias2DParams abp { st.N, st.dim };
            void* args[] = { &cur_res, &pending, &abp };
            launch(fn_add_bias_f32, ((uint32_t)(st.dim / 4) + 31) / 32, ((uint32_t)st.N + 7) / 8, 1, 32, 8, 1, args);
        }

        // Image-Feature Fusion + Projection -> cached d_img_features[577, 768]
        {
            ImgPosParams ipp { stages[3].H, stages[3].W, stages[3].dim };
            const void *pc = wptr(o_pos_col), *pr = wptr(o_pos_row), *pt = wptr(o_temp_emb);
            void* a0[] = { &cur_res, &pc, &pr, &pt, &d_img_577, &ipp };
            launch(fn_img_add_pos, ((uint32_t)stages[3].dim + 31) / 32, ((uint32_t)stages[3].N + 7) / 8, 1, 32, 8, 1, a0);
            void* a1[] = { &cur_res, &d_img_577, &ipp };
            launch(fn_img_mean, (uint32_t)stages[3].dim, 1, 1, 128, 1, 1, a1);

            lt.gemm_nt(d_img_577, wptr(o_img_proj_w), d_img_features, 577, proj_dim, stages[3].dim, true, 1.0f, 0.0f);

            NormParams np { 577, proj_dim, eps };
            const void *nw = wptr(o_img_proj_norm_w), *nb = wptr(o_img_proj_norm_b);
            void* a2[] = { &d_img_features, &nw, &nb, &np };
            launch(fn_ln_f32_inplace, 577, 1, 1, 256, 1, 1, a2);
        }
    }

    int encode_image(
        const uint8_t* rgb, int src_h, int src_w,
        const float* nchw_f32,
        int use_cuda_graph,
        float* out_img_feats,
        double* out_ms,
        const void* borrowed = nullptr, bool borrowed_f16 = false, cudaStream_t caller = nullptr)
    {
        auto t0 = std::chrono::steady_clock::now();
        int hw = image_size * image_size;
        if (borrowed) {
            // Normalized planes of the caller on this device. The call ends with a wait, so they are free again after it.
            if ((!ev_pixels && cudaEventCreateWithFlags(&ev_pixels, cudaEventDisableTiming) != cudaSuccess) ||
                cudaEventRecord(ev_pixels, caller) != cudaSuccess || cudaStreamWaitEvent(ctx.stream, ev_pixels, 0) != cudaSuccess) {
                g_last_error = "encode_image: cannot wait for the image";
                return -1;
            }
            void* args[] = { &borrowed, &d_img_nhwc, &hw };
            launch(borrowed_f16 ? fn_nchw_f16_to_nhwc : fn_nchw_to_nhwc, ((uint32_t)hw + 255) / 256, 1, 1, 256, 1, 1, args);
        } else if (rgb) {
            if (!encode_preprocess_rgb(rgb, src_h, src_w)) return -1;
        } else if (nchw_f32) {
            size_t nb = (size_t)hw * 3 * 4;
            std::memcpy(h_nchw_pin, nchw_f32, nb);
            cudaMemcpyAsync(d_nchw_in, h_nchw_pin, nb, cudaMemcpyHostToDevice, ctx.stream);
            void* args[] = { &d_nchw_in, &d_img_nhwc, &hw };
            launch(fn_nchw_to_nhwc, ((uint32_t)hw + 255) / 256, 1, 1, 256, 1, 1, args);
        }

        if (use_cuda_graph) {
            if (davit_graph.exec) {
                tfcuda::launch_graph(ctx, davit_graph.exec);
            } else if (davit_graph.seen == 0) {
                encode_davit_body();
                davit_graph.seen = 1;
            } else {
                cudaGraph_t g = nullptr;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    encode_davit_body();
                    ce = tfcuda::end_capture(ctx, &g);
                }
                if (ce == cudaSuccess && g) {
                    cudaGraphInstantiate(&davit_graph.exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
                if (davit_graph.exec) tfcuda::launch_graph(ctx, davit_graph.exec);
                else encode_davit_body();
            }
        } else {
            encode_davit_body();
        }

        if (out_img_feats) {
            cudaMemcpyAsync(out_img_feats, d_img_features, (size_t)577 * proj_dim * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (!finished("encode_image")) return -1;
        has_cached_img = true;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 577;
    }

    // Pure GPU 6L BART Encoder + Cross-KV split (100% CUDA Graph capturable per (T, xkv_q8)!)
    void encode_prompt_body(int prompt_len, int T, int xkv_q8) {
        {
            MergeEmbedParams mep { 577, prompt_len, D, eps };
            const void *sh = wptr(o_shared_f16), *ep = wptr(o_enc_pos);
            const void *lw = wptr(o_enc_ln_emb_w), *lb = wptr(o_enc_ln_emb_b);
            void* args[] = { &d_img_features, &d_enc_prompt, &sh, &ep, &lw, &lb, &d_enc_res, &d_enc_f16, &mep };
            launch(fn_enc_merge_embed, (uint32_t)T, 1, 1, 128, 1, 1, args);
        }

        FlashAttnParams fap { T, D, H, Dh, 1.0f / std::sqrt((float)Dh) };
        ConvPostParams cpp { T, D, eps };

        for (int l = 0; l < n_enc; ++l) {
            const EncLayerOff& lay = enc_L[l];
            lt.gemm_nt(d_enc_f16, wptr(lay.qkv_w), d_enc_ff, T, 3 * D, D, false, 1.0f, 0.0f);
            {
                const void* qb = wptr(lay.qkv_b);
                void* args[] = { &d_enc_ff, &qb, &d_enc_attn, &fap };
                launch(fn_enc_flash_attn, (uint32_t)((T + 63) / 64), (uint32_t)H, 1, 128, 1, 1, args);
            }
            lt.gemm_nt(d_enc_attn, wptr(lay.out_w), d_enc_res, T, D, D, true, 1.0f, 1.0f);
            {
                const void *ob = wptr(lay.out_b), *lw = wptr(lay.attn_ln_w), *lb = wptr(lay.attn_ln_b);
                void* args[] = { &d_enc_res, &ob, &lw, &lb, &d_enc_f16, &cpp };
                launch(fn_enc_add_bias_ln, (uint32_t)T, 1, 1, 128, 1, 1, args);
            }
            lt.gemm_nt(d_enc_f16, wptr(lay.fc1_w), d_enc_ff, T, d_ff, D, false, 1.0f, 0.0f);
            launch_bias_gelu(d_enc_ff, wptr(lay.fc1_b), T, d_ff);
            lt.gemm_nt(d_enc_ff, wptr(lay.fc2_w), d_enc_res, T, D, d_ff, true, 1.0f, 1.0f);
            {
                const void *fb2 = wptr(lay.fc2_b), *lw = wptr(lay.final_ln_w), *lb = wptr(lay.final_ln_b);
                void* args[] = { &d_enc_res, &fb2, &lw, &lb, &d_enc_f16, &cpp };
                launch(fn_enc_add_bias_ln, (uint32_t)T, 1, 1, 128, 1, 1, args);
            }
        }

        // Precompute Cross-KV for all 6 decoder layers
        EncQkvParams eqp { T, D, H, Dh };
        for (int l = 0; l < n_dec; ++l) {
            const DecLayerOff& dlay = dec_L[l];
            lt.gemm_nt(d_enc_f16, wptr(dlay.xa_kv_f16), d_enc_ff, T, 2 * D, D, false, 1.0f, 0.0f);
            const void* kb = wptr(dlay.xa_kv_b);
            if (xkv_q8) {
                void* xKq = (uint8_t*)d_xK_q8 + (size_t)l * xkv_q8_layer_bytes;
                void* xKs = (uint8_t*)d_xK_s8 + (size_t)l * xkv_s8_layer_bytes;
                void* xVq = (uint8_t*)d_xV_q8 + (size_t)l * xkv_q8_layer_bytes;
                void* xVs = (uint8_t*)d_xV_s8 + (size_t)l * xkv_s8_layer_bytes;
                void* args[] = { &d_enc_ff, &kb, &xKq, &xKs, &xVq, &xVs, &eqp };
                launch(fn_xkv_split_q8, (uint32_t)T, (uint32_t)H, 1, 64, 1, 1, args);
            } else {
                void* xKf = (uint8_t*)d_xK_f16 + (size_t)l * xkv_f16_layer_bytes;
                void* xVf = (uint8_t*)d_xV_f16 + (size_t)l * xkv_f16_layer_bytes;
                void* args[] = { &d_enc_ff, &kb, &xKf, &xVf, &eqp };
                launch(fn_xkv_split_f16, ((uint32_t)(Dh / 4) + 15) / 16, ((uint32_t)T + 15) / 16, (uint32_t)H, 16, 16, 1, args);
            }
        }
    }

    int encode_prompt(
        const int* prompt_ids, int prompt_len,
        int use_cuda_graph, int xkv_q8,
        float* out_enc,
        double* out_ms)
    {
        if (!has_cached_img) { g_last_error = "encode_prompt called before encode_image"; return -1; }
        int T = 577 + prompt_len;
        if (prompt_len < 0 || T > kMaxEncLen) { g_last_error = "Invalid prompt_len"; return -1; }
        if (prompt_len > 0 && !prompt_ids) { g_last_error = "prompt_ids is null"; return -1; }
        for (int i = 0; i < prompt_len; ++i)
            if (prompt_ids[i] < 0 || prompt_ids[i] >= vocab) { g_last_error = "prompt token id out of range [0, vocab)"; return -1; }
        auto t0 = std::chrono::steady_clock::now();

        if (prompt_len > 0) {
            std::memcpy(h_enc_prompt_pin, prompt_ids, (size_t)prompt_len * 4);
            cudaMemcpyAsync(d_enc_prompt, h_enc_prompt_pin, (size_t)prompt_len * 4, cudaMemcpyHostToDevice, ctx.stream);
        }

        if (use_cuda_graph) {
            EncGraphKey key { T, xkv_q8 ? 1 : 0 };
            GraphSlot& slot = enc_graphs[key];
            if (slot.exec) {
                tfcuda::launch_graph(ctx, slot.exec);
            } else if (slot.seen == 0) {
                encode_prompt_body(prompt_len, T, xkv_q8);
                slot.seen = 1;
            } else {
                cudaGraph_t g = nullptr;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    encode_prompt_body(prompt_len, T, xkv_q8);
                    ce = tfcuda::end_capture(ctx, &g);
                }
                if (ce == cudaSuccess && g) {
                    cudaGraphInstantiate(&slot.exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
                if (slot.exec) tfcuda::launch_graph(ctx, slot.exec);
                else encode_prompt_body(prompt_len, T, xkv_q8);
            }
        } else {
            encode_prompt_body(prompt_len, T, xkv_q8);
        }

        if (out_enc) {
            cudaMemcpyAsync(out_enc, d_enc_res, (size_t)T * D * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (!finished("encode_prompt")) return -1;
        last_enc_len = T;
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return T;
    }

    // Helper: dispatch high-occupancy multi-beam GEMV
    // Layer GEMVs: 1 row/warp (4 rows/block -> saturates all 82 SMs on RTX 3090!)
    // LM-Head GEMV (no bias, epi=0, N>4096): 2 rows/warp (8 rows/block, X reused in registers!)
    void launch_dec_gemv(
        int cap_idx, int qmode, bool has_bias,
        void* x_ptr,
        uint64_t w_f16, uint64_t w_q8, uint64_t w_s8, uint64_t bias_off,
        void* y_ptr, void* sk_ptr, void* sv_ptr,
        int N, int K, int M, int is_prefill, int epi, int b_off)
    {
        DecGemvParams gp { N, K, M, is_prefill, epi, D, H, Dh, kMaxDecCtx, b_off };
        if (!has_bias && epi == 0 && (K & 255) == 0 && N > 4096) {
            if (qmode == 1) {
                const void *wq = wptr(w_q8), *ws = wptr(w_s8);
                void* args[] = { &d_state, &x_ptr, &wq, &ws, &y_ptr, &gp };
                if (dec_jit_mode) {
                    launch(fn_gemv_q8_lm_jit[cap_idx], (uint32_t)((N + 31) / 32), 1, 1, 128, 1, 1, args);
                } else {
                    launch(fn_gemv_q8_lm[cap_idx], (uint32_t)((N + 7) / 8), 1, 1, 128, 1, 1, args);
                }
            } else {
                auto cit = (fp16_comp_mode != 0) ? comp_weights.find(w_f16) : comp_weights.end();
                if (cit != comp_weights.end()) {
                    CompWeight& cw = cit->second;
                    uint32_t exp_bm1 = cw.exp_base - 1u;
                    uint32_t n_blk = (uint32_t)((N + 7) / 8);
                    if (cw.mode == 2) {
                        void* args[] = { &d_state, &x_ptr, &cw.d_plane0, &cw.d_plane1, &cw.d_esc_off, &cw.d_esc_kv, &y_ptr, &gp, &exp_bm1 };
                        launch(fn_gemv_bf12_lm[cap_idx], n_blk, 1, 1, 128, 1, 1, args);
                    } else {
                        void* args[] = { &d_state, &x_ptr, &cw.d_plane0, &cw.d_plane1, &cw.d_plane2, &cw.d_esc_off, &cw.d_esc_kv, &y_ptr, &gp, &exp_bm1 };
                        launch(fn_gemv_fp14_lm[cap_idx], n_blk, 1, 1, 128, 1, 1, args);
                    }
                } else {
                    const void* wf = wptr(w_f16);
                    void* args[] = { &d_state, &x_ptr, &wf, &y_ptr, &gp };
                    if (dec_jit_mode) {
                        launch(fn_gemv_f16_lm_jit[cap_idx], (uint32_t)((N + 31) / 32), 1, 1, 128, 1, 1, args);
                    } else {
                        launch(fn_gemv_f16_lm[cap_idx], (uint32_t)((N + 7) / 8), 1, 1, 128, 1, 1, args);
                    }
                }
            }
            return;
        }
        int hb = has_bias ? 1 : 0;
        uint32_t n_blk = (uint32_t)((N + 3) / 4);
        const void* bp = wptr(bias_off);

        if (qmode == 1) {
            const void *wq = wptr(w_q8), *ws = wptr(w_s8);
            void* args[] = { &d_state, &x_ptr, &wq, &ws, &bp, &y_ptr, &sk_ptr, &sv_ptr, &gp };
            launch(fn_gemv_q8[cap_idx][hb], n_blk, 1, 1, 128, 1, 1, args);
        } else {
            auto cit = (fp16_comp_mode != 0) ? comp_weights.find(w_f16) : comp_weights.end();
            if (cit != comp_weights.end()) {
                CompWeight& cw = cit->second;
                uint32_t exp_bm1 = cw.exp_base - 1u;
                if (cw.mode == 2) {
                    void* args[] = { &d_state, &x_ptr, &cw.d_plane0, &cw.d_plane1, &cw.d_esc_off, &cw.d_esc_kv, &bp, &y_ptr, &sk_ptr, &sv_ptr, &gp, &exp_bm1 };
                    launch(fn_gemv_bf12[cap_idx][hb], n_blk, 1, 1, 128, 1, 1, args);
                } else {
                    void* args[] = { &d_state, &x_ptr, &cw.d_plane0, &cw.d_plane1, &cw.d_plane2, &cw.d_esc_off, &cw.d_esc_kv, &bp, &y_ptr, &sk_ptr, &sv_ptr, &gp, &exp_bm1 };
                    launch(fn_gemv_fp14[cap_idx][hb], n_blk, 1, 1, 128, 1, 1, args);
                }
            } else {
                const void* wf = wptr(w_f16);
                void* args[] = { &d_state, &x_ptr, &wf, &bp, &y_ptr, &sk_ptr, &sv_ptr, &gp };
                launch(fn_gemv_f16[cap_idx][hb], n_blk, 1, 1, 128, 1, 1, args);
            }
        }
    }

    void encode_decoder_forward(int M, int is_prefill, int dec_qmode, int xkv_q8) {
        int cap_idx = cap_idx_for(M);
        int cap = cap_val_for(cap_idx);

        // 1. Embed + pos + layernorm_embedding -> d_dec_res [M, D]
        {
            DecEmbedLnParams ep { D, M, 0, is_prefill, 1, eps };
            const void *sh = wptr(o_shared_f16), *dp = wptr(o_dec_pos);
            const void *lw = wptr(o_dec_ln_emb_w), *lb = wptr(o_dec_ln_emb_b);
            void* args[] = { &d_state, &d_dec_prompt, &sh, &dp, &lw, &lb, &d_dec_res, &ep };
            launch(fn_dec_embed_ln, (uint32_t)M, 1, 1, 128, 1, 1, args);
        }

        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, is_prefill, M, 1.0f / std::sqrt((float)Dh) };
        CrossAttnParams xap { D, H, Dh, is_prefill, M, xkv_q8, 1.0f / std::sqrt((float)Dh) };
        DecNormParams dnp { D, M, 0, is_prefill, eps };
        int n_bblk = (M + cap - 1) / cap;

        for (int l = 0; l < n_dec; ++l) {
            const DecLayerOff& lay = dec_L[l];
            void* sk = (uint8_t*)d_self_K + (size_t)l * self_kv_layer_bytes;
            void* sv = (uint8_t*)d_self_V + (size_t)l * self_kv_layer_bytes;

            // (a) Self-Attention
            for (int b_off = 0; b_off < M; b_off += cap) {
                launch_dec_gemv(cap_idx, dec_qmode, true,
                    d_dec_res, lay.sa_qkv_f16, lay.sa_qkv_q8, lay.sa_qkv_s8, lay.sa_qkv_b,
                    d_dec_q, sk, sv, 3 * D, D, M, is_prefill, 5, b_off);
            }
            {
                void* args[] = { &d_state, &d_dec_q, &sk, &sv, &d_dec_attn, &sap };
                launch(fn_dec_self_attn, (uint32_t)H, (uint32_t)M, 1, 256, 1, 1, args);
            }
            for (int b_off = 0; b_off < M; b_off += cap) {
                launch_dec_gemv(cap_idx, dec_qmode, true,
                    d_dec_attn, lay.sa_out_f16, lay.sa_out_q8, lay.sa_out_s8, lay.sa_out_b,
                    d_dec_res, sk, sv, D, D, M, is_prefill, 1, b_off);
            }
            {
                const void *lw = wptr(lay.sa_ln_w), *lb = wptr(lay.sa_ln_b);
                void* args[] = { &d_state, &d_dec_res, &lw, &lb, &d_dec_res, &dnp };
                launch(fn_dec_norm, (uint32_t)M, 1, 1, (D == 768) ? 64u : 128u, 1, 1, args);
            }

            // (b) Cross-Attention
            for (int b_off = 0; b_off < M; b_off += cap) {
                launch_dec_gemv(cap_idx, dec_qmode, true,
                    d_dec_res, lay.xa_q_f16, lay.xa_q_q8, lay.xa_q_s8, lay.xa_q_b,
                    d_dec_q, sk, sv, D, D, M, is_prefill, 0, b_off);
            }
            {
                void *xk = xkv_q8 ? (void*)((uint8_t*)d_xK_q8 + (size_t)l * xkv_q8_layer_bytes)
                                  : (void*)((uint8_t*)d_xK_f16 + (size_t)l * xkv_f16_layer_bytes);
                void *xks = xkv_q8 ? (void*)((uint8_t*)d_xK_s8 + (size_t)l * xkv_s8_layer_bytes) : d_xK_s8;
                void *xv = xkv_q8 ? (void*)((uint8_t*)d_xV_q8 + (size_t)l * xkv_q8_layer_bytes)
                                  : (void*)((uint8_t*)d_xV_f16 + (size_t)l * xkv_f16_layer_bytes);
                void *xvs = xkv_q8 ? (void*)((uint8_t*)d_xV_s8 + (size_t)l * xkv_s8_layer_bytes) : d_xV_s8;
                if (xattn_fused && fn_xattn_fused[cap_idx]) {
                    int ctr_base = l * 64 * H;
                    void* a1[] = { &d_state, &d_dec_q, &xk, &xks, &xv, &xvs, &d_xattn_part, &d_xattn_arrived, &d_dec_attn, &xap, &ctr_base };
                    launch(fn_xattn_fused[cap_idx], (uint32_t)kXAttnSplit, (uint32_t)H, (uint32_t)n_bblk, 256, 1, 1, a1);
                } else {
                    void* a1[] = { &d_state, &d_dec_q, &xk, &xks, &xv, &xvs, &d_xattn_part, &xap };
                    launch(fn_xattn_split[cap_idx], (uint32_t)kXAttnSplit, (uint32_t)H, (uint32_t)n_bblk, 256, 1, 1, a1);
                    void* a2[] = { &d_state, &d_xattn_part, &d_dec_attn, &xap };
                    launch(fn_dec_xattn_reduce, (uint32_t)H, (uint32_t)M, 1, 64, 1, 1, a2);
                }
            }
            for (int b_off = 0; b_off < M; b_off += cap) {
                launch_dec_gemv(cap_idx, dec_qmode, true,
                    d_dec_attn, lay.xa_out_f16, lay.xa_out_q8, lay.xa_out_s8, lay.xa_out_b,
                    d_dec_res, sk, sv, D, D, M, is_prefill, 1, b_off);
            }
            {
                const void *lw = wptr(lay.xa_ln_w), *lb = wptr(lay.xa_ln_b);
                void* args[] = { &d_state, &d_dec_res, &lw, &lb, &d_dec_res, &dnp };
                launch(fn_dec_norm, (uint32_t)M, 1, 1, (D == 768) ? 64u : 128u, 1, 1, args);
            }

            // (c) FFN (fc1 + exact GELU -> fc2 + residual -> Post-LN 3)
            for (int b_off = 0; b_off < M; b_off += cap) {
                launch_dec_gemv(cap_idx, dec_qmode, true,
                    d_dec_res, lay.fc1_f16, lay.fc1_q8, lay.fc1_s8, lay.fc1_b,
                    d_dec_ff, sk, sv, d_ff, D, M, is_prefill, 2, b_off);
            }
            for (int b_off = 0; b_off < M; b_off += cap) {
                launch_dec_gemv(cap_idx, dec_qmode, true,
                    d_dec_ff, lay.fc2_f16, lay.fc2_q8, lay.fc2_s8, lay.fc2_b,
                    d_dec_res, sk, sv, D, d_ff, M, is_prefill, 1, b_off);
            }
            {
                const void *lw = wptr(lay.final_ln_w), *lb = wptr(lay.final_ln_b);
                void* args[] = { &d_state, &d_dec_res, &lw, &lb, &d_dec_res, &dnp };
                launch(fn_dec_norm, (uint32_t)M, 1, 1, (D == 768) ? 64u : 128u, 1, 1, args);
            }
        }
    }

    void encode_decode_steps(int steps, int beam_size, int dec_qmode, int logits_qmode, int xkv_q8,
                             int forced_eos) {
        int cap_idx = cap_idx_for(beam_size);
        FilterParams fp { vocab, forced_eos };
        for (int k = 0; k < steps; ++k) {
            const bool persistent = step_blocks && beam_size <= 3 && !dec_qmode && !logits_qmode && !xkv_q8;
            if (!persistent || !launch_step(beam_size)) {
                encode_decoder_forward(beam_size, 0, dec_qmode, xkv_q8);
                launch_dec_gemv(cap_idx, logits_qmode, false,
                    d_dec_res, o_shared_f16, o_shared_q8, o_shared_s8, 0,
                    d_logits, d_self_K, d_self_V, vocab, D, beam_size, 0, 0, 0);
            }
            {
                void* a1[] = { &d_state, &d_logits, &d_cand_lp, &d_cand_tok, &fp };
                launch(fn_fl_filter_topk, (uint32_t)beam_size, 1, 1, 512, 1, 1, a1);
                void* a2[] = { &d_state, &d_cand_lp, &d_cand_tok };
                launch(fn_fl_beam_commit, 1, 1, 1, 128, 1, 1, a2);
            }
        }
    }

    bool reached_limit = false;  // the last decode() stopped at its token limit

    static void start_search(DecState& st, const int* prompt, int prompt_len, int beam_size, float length_penalty, int max_steps, int eos_id,
                             int no_repeat_ngram, int forced_bos_id, int early_stopping, int enc_len) {
        std::memset(&st, 0, sizeof(DecState));
        st.pos             = prompt_len - 1;
        st.max_steps       = max_steps;
        st.prompt_len      = prompt_len;
        st.beam_size       = beam_size;
        st.active_beams    = 1;
        st.target_finished = early_stopping == 1 ? beam_size : (early_stopping == 2 ? -1 : 0);
        st.length_penalty  = length_penalty;
        st.eos_id          = eos_id;
        st.no_repeat_ngram = no_repeat_ngram;
        st.forced_bos_id   = forced_bos_id;
        st.enc_len         = enc_len;
        st.cur_tok[0]      = prompt[prompt_len - 1];
        for (int b = 1; b < kMaxBeams; ++b) st.beam_score[b] = -1e30f;
        for (int i = 0; i < prompt_len; ++i) st.out_tokens[0][0][i] = prompt[i];
    }

    void free_rows() {
        for (auto& kv : rows_graphs) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        rows_graphs.clear();
        free_dev(d_rows); free_pin(h_rows);
        cap_rows = cap_all_beams = 0;
    }

    // Makes room for `rows` texts with `beams` beams each.
    bool reserve_rows(int rows, int beams) {
        if (rows < 1 || rows > 64 || beams < 1 || beams > kMaxBeams) { g_last_error = "reserve_rows: 1 to 64 texts of 1 to 8 beams"; return false; }
        if (!mod_rows) {
            const std::string dec = tfcuda::read_text_file_str(dec_path);
            CUmodule mod = dec.empty() ? nullptr : tfcuda::compile_or_load_module(ctx, "tf_fl2_rows", kFlRowsHead + dec + kFlRowsKernels, {}, false);
            if (!mod) { g_last_error = dec.empty() ? "Failed to read " + dec_path : ctx.last_error; return false; }
            fn_rows_embed    = tfcuda::get_kernel(ctx, mod, "fl_rows_embed");
            fn_rows_split    = tfcuda::get_kernel(ctx, mod, "fl_rows_split");
            fn_rows_self     = tfcuda::get_kernel(ctx, mod, "fl_rows_self_attn");
            fn_rows_xattn[0] = tfcuda::get_kernel(ctx, mod, "fl_rows_xattn_b1");
            fn_rows_xattn[1] = tfcuda::get_kernel(ctx, mod, "fl_rows_xattn_b3");
            fn_rows_xattn[2] = tfcuda::get_kernel(ctx, mod, "fl_rows_xattn_b5");
            fn_rows_xattn[3] = tfcuda::get_kernel(ctx, mod, "fl_rows_xattn_b8");
            fn_rows_reduce   = tfcuda::get_kernel(ctx, mod, "fl_rows_xattn_reduce");
            fn_rows_filter   = tfcuda::get_kernel(ctx, mod, "fl_rows_filter");
            fn_rows_commit   = tfcuda::get_kernel(ctx, mod, "fl_rows_commit");
            fn_rows_product[0] = tfcuda::get_kernel(ctx, mod, "fl_rows_product_b8");
            fn_rows_product[1] = tfcuda::get_kernel(ctx, mod, "fl_rows_product_b16");
            fn_rows_product[2] = tfcuda::get_kernel(ctx, mod, "fl_rows_product_b24");
            if (!fn_rows_product[0] || !fn_rows_product[1] || !fn_rows_product[2] ||
                !fn_rows_embed || !fn_rows_split || !fn_rows_self || !fn_rows_reduce || !fn_rows_filter || !fn_rows_commit ||
                !fn_rows_xattn[0] || !fn_rows_xattn[1] || !fn_rows_xattn[2] || !fn_rows_xattn[3]) { g_last_error = ctx.last_error; return false; }
            mod_rows = mod;
        }
        beams *= rows;
        if (rows <= cap_rows && beams <= cap_all_beams) return true;
        if (!finished("reserve_rows")) return false;
        rows = std::max(rows, cap_rows); beams = std::max(beams, cap_all_beams);
        free_rows();
        const size_t R = (size_t)rows, M = (size_t)beams, L = (size_t)n_dec;
        const size_t self_bytes = L * M * H * kMaxDecCtx * Dh * 2, enc_bytes = R * L * xkv_f16_layer_bytes;
        const std::pair<void**, size_t> parts[] = {
            {&rb.state, R * sizeof(DecState)}, {&rb.self_K, self_bytes}, {&rb.self_V, self_bytes}, {&rb.enc_K, enc_bytes}, {&rb.enc_V, enc_bytes},
            {&rb.qkv, M * 3 * D * 4}, {&rb.res, M * D * 4}, {&rb.q, M * D * 4}, {&rb.attn, M * D * 4}, {&rb.ff, M * d_ff * 4},
            {&rb.parts, M * H * kXAttnSplit * 66 * 4}, {&rb.logits, M * vocab * 4}, {&rb.cand_lp, M * 16 * 4}, {&rb.cand_tok, M * 16 * 4}};
        size_t total = 0;
        for (const auto& part : parts) total += (part.second + 255) & ~(size_t)255;
        if (cudaMalloc(&d_rows, total) != cudaSuccess || cudaMallocHost(&h_rows, R * sizeof(DecState)) != cudaSuccess) {
            free_rows();
            g_last_error = "No memory for " + std::to_string(rows) + " texts at once";
            return false;
        }
        size_t at = 0;
        for (const auto& part : parts) { *part.first = static_cast<uint8_t*>(d_rows) + at; at += (part.second + 255) & ~(size_t)255; }
        rows_enc_len.assign(R, 0);
        cap_rows = rows; cap_all_beams = beams;
        return true;
    }

    // Text `row` of the batch gets the keys and values of the last encode_prompt().
    bool put_row(int row) {
        if (row < 0 || row >= cap_rows || last_enc_len <= 0) { g_last_error = "put_row: no such row, or no encoded prompt"; return false; }
        const size_t at = (size_t)row * n_dec * xkv_f16_layer_bytes, width = (size_t)last_enc_len * D * 2;
        for (auto [to, from] : {std::pair<void*, void*>{rb.enc_K, d_xK_f16}, {rb.enc_V, d_xV_f16}})
            if (cudaMemcpy2DAsync(static_cast<uint8_t*>(to) + at, xkv_f16_layer_bytes, from, xkv_f16_layer_bytes, width, (size_t)n_dec,
                                  cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) { g_last_error = "put_row: copy failed"; return false; }
        rows_enc_len[(size_t)row] = last_enc_len;
        return true;
    }

    // One token for every beam of every text: encode_decoder_forward() with the products over all rows. Rows of beams that
    // are not open yet, or of a text that has ended, hold old values that nothing reads.
    void encode_rows_step(int rows, int beams, int forced_eos) {
        const int M = rows * beams, ln_threads = D == 768 ? 64 : 128;
        const float scale = 1.0f / std::sqrt((float)Dh);
        const uint32_t R = (uint32_t)rows, B = (uint32_t)beams;
        auto product = [&](void* x, uint64_t w, uint64_t bias, void* y, int N, int K, int epi) {
            const void *wf = wptr(w), *bp = bias ? wptr(bias) : nullptr;
            for (int at = 0, some = 0; at < M; at += some) {
                const int left = M - at;
                if (left < 4 || (K & 255) != 0) {  // The smallest kernel for a batch works for eight beams in any case
                    some = std::min(left, (int)kMaxBeams);
                    launch_dec_gemv(cap_idx_for(some), 0, bias != 0, x, w, 0, 0, bias, y, d_self_K, d_self_V, N, K, M, 1, epi, at);
                    continue;
                }
                some = std::min(left, 24);
                DecGemvParams p { N, K, M, 1, epi, D, H, Dh, kMaxDecCtx, at };
                void* args[] = { &x, &wf, &bp, &y, &p };
                launch(fn_rows_product[some > 16 ? 2 : some > 8 ? 1 : 0], (uint32_t)((N + 15) / 16), 1, 1, 128, 1, 1, args);
            }
        };
        auto norm = [&](uint64_t w, uint64_t b) {
            DecNormParams p { D, M, 0, 1, eps };
            const void *lw = wptr(w), *lb = wptr(b);
            void* args[] = { &rb.state, &rb.res, &lw, &lb, &rb.res, &p };
            launch(fn_dec_norm, (uint32_t)M, 1, 1, (uint32_t)ln_threads, 1, 1, args);
        };
        {
            DecEmbedLnParams p { D, beams, 0, 0, 1, eps };
            const void *sh = wptr(o_shared_f16), *dp = wptr(o_dec_pos), *lw = wptr(o_dec_ln_emb_w), *lb = wptr(o_dec_ln_emb_b);
            void* args[] = { &rb.state, &sh, &dp, &lw, &lb, &rb.res, &p };
            launch(fn_rows_embed, B, 1, R, 128, 1, 1, args);
        }
        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, 0, beams, scale };
        CrossAttnParams xap { D, H, Dh, 0, beams, 0, scale };
        const size_t self_layer = (size_t)M * H * kMaxDecCtx * Dh * 2, text_kv = (size_t)n_dec * xkv_f16_layer_bytes / 2;
        for (int l = 0; l < n_dec; ++l) {
            const DecLayerOff& lay = dec_L[(size_t)l];
            void *sk = static_cast<uint8_t*>(rb.self_K) + l * self_layer, *sv = static_cast<uint8_t*>(rb.self_V) + l * self_layer;
            void *xk = static_cast<uint8_t*>(rb.enc_K) + l * xkv_f16_layer_bytes, *xv = static_cast<uint8_t*>(rb.enc_V) + l * xkv_f16_layer_bytes;
            product(rb.res, lay.sa_qkv_f16, lay.sa_qkv_b, rb.qkv, 3 * D, D, 0);
            void* a_split[] = { &rb.state, &rb.qkv, &rb.q, &sk, &sv, &sap };
            launch(fn_rows_split, 1, B, R, (uint32_t)D / 4, 1, 1, a_split);
            void* a_self[] = { &rb.state, &rb.q, &sk, &sv, &rb.attn, &sap };
            launch(fn_rows_self, (uint32_t)H, B, R, 256, 1, 1, a_self);
            product(rb.attn, lay.sa_out_f16, lay.sa_out_b, rb.res, D, D, 1);
            norm(lay.sa_ln_w, lay.sa_ln_b);

            product(rb.res, lay.xa_q_f16, lay.xa_q_b, rb.q, D, D, 0);
            void* a_cross[] = { &rb.state, &rb.q, &xk, &xv, &rb.parts, &xap, (void*)&text_kv };
            launch(fn_rows_xattn[cap_idx_for(beams)], (uint32_t)kXAttnSplit, (uint32_t)H, R, 256, 1, 1, a_cross);
            void* a_reduce[] = { &rb.state, &rb.parts, &rb.attn, &xap };
            launch(fn_rows_reduce, (uint32_t)H, B, R, 64, 1, 1, a_reduce);
            product(rb.attn, lay.xa_out_f16, lay.xa_out_b, rb.res, D, D, 1);
            norm(lay.xa_ln_w, lay.xa_ln_b);

            product(rb.res, lay.fc1_f16, lay.fc1_b, rb.ff, d_ff, D, 2);
            product(rb.ff, lay.fc2_f16, lay.fc2_b, rb.res, D, d_ff, 1);
            norm(lay.final_ln_w, lay.final_ln_b);
        }
        product(rb.res, o_shared_f16, 0, rb.logits, vocab, D, 0);
        FilterParams fp { vocab, forced_eos };
        void* a_filter[] = { &rb.state, &rb.logits, &rb.cand_lp, &rb.cand_tok, &fp, &beams };
        launch(fn_rows_filter, B, 1, R, 512, 1, 1, a_filter);
        void* a_commit[] = { &rb.state, &rb.cand_lp, &rb.cand_tok, &beams };
        launch(fn_rows_commit, 1, 1, R, 128, 1, 1, a_commit);
    }

    // The search of decode() for the texts that put_row() left in rows 0 .. rows - 1, in FP16 and from one start token.
    // out_tokens [rows, max_out_tokens], out_lengths [rows].
    int decode_rows(int rows, int start_token, int beam_size, float length_penalty, int max_new_tokens, int eos_id, int no_repeat_ngram,
                    int forced_bos_id, int steps, int* out_tokens, int max_out_tokens, int* out_lengths, double* out_ms, int forced_eos_at_max,
                    int early_stopping) {
        if (early_stopping < 0 || early_stopping > 2) { g_last_error = "early_stopping must be 0, 1 or 2"; return -1; }
        if (rows < 1 || rows > cap_rows || beam_size < 1 || beam_size > kMaxBeams || rows * beam_size > cap_all_beams) { g_last_error = "decode_rows: no room for these rows"; return -1; }
        if (start_token < 0 || start_token >= vocab) { g_last_error = "decoder token id out of range [0, vocab)"; return -1; }
        if (forced_bos_id >= vocab) { g_last_error = "forced_bos_id out of range [0, vocab)"; return -1; }
        for (int r = 0; r < rows; ++r) if (rows_enc_len[(size_t)r] <= 0) { g_last_error = "decode_rows: a row without a prompt"; return -1; }
        auto t0 = std::chrono::steady_clock::now();
        const int cap_steps = std::clamp(max_new_tokens, 1, kMaxDecCtx - 2), forced_eos = forced_eos_at_max ? 1 : 0;
        steps = std::clamp(steps, 1, 64);
        DecState* st = static_cast<DecState*>(h_rows);
        for (int r = 0; r < rows; ++r)
            start_search(st[r], &start_token, 1, beam_size, length_penalty, cap_steps, eos_id, no_repeat_ngram, forced_bos_id, early_stopping,
                         rows_enc_len[(size_t)r]);
        cudaMemcpyAsync(rb.state, h_rows, (size_t)rows * sizeof(DecState), cudaMemcpyHostToDevice, ctx.stream);

        GraphSlot& slot = rows_graphs[{rows, beam_size, steps, forced_eos}];
        auto body = [&]() { for (int k = 0; k < steps; ++k) encode_rows_step(rows, beam_size, forced_eos); };
        for (bool open = true; open;) {
            if (!slot.exec && slot.seen++ > 0) {
                cudaGraph_t g = nullptr;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                if (cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    body();
                    if (tfcuda::end_capture(ctx, &g) == cudaSuccess && g) {
                        cudaGraphInstantiate(&slot.exec, g, nullptr, nullptr, 0);
                        cudaGraphDestroy(g);
                    }
                }
            }
            if (slot.exec) tfcuda::launch_graph(ctx, slot.exec); else body();
            // The head of a state: pos, step, done and so on
            cudaMemcpy2DAsync(h_rows, sizeof(DecState), rb.state, sizeof(DecState), 64, (size_t)rows, cudaMemcpyDeviceToHost, ctx.stream);
            if (!finished("decode_rows")) return -1;
            open = false;
            for (int r = 0; r < rows; ++r) open = open || (!st[r].done && st[r].step < cap_steps);
        }
        cudaMemcpyAsync(h_rows, rb.state, (size_t)rows * sizeof(DecState), cudaMemcpyDeviceToHost, ctx.stream);
        if (!finished("decode_rows")) return -1;
        reached_limit = false;
        for (int r = 0; r < rows; ++r) {
            const int best = st[r].best_fin_idx, n = std::min(st[r].fin_len[best], max_out_tokens);
            reached_limit = reached_limit || st[r].step >= cap_steps;
            out_lengths[r] = n;
            if (n > 0) std::memcpy(out_tokens + (size_t)r * max_out_tokens, st[r].fin_tokens[best], (size_t)n * 4);
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return rows;
    }

    int decode(
        const int* dec_prompt_ids, int dec_prompt_len,
        int beam_size, float length_penalty, int max_new_tokens,
        int eos_id, int no_repeat_ngram, int forced_bos_id,
        int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
        int* out_tokens, int max_out_tokens,
        float* out_score, float* out_first_logits,
        double* out_ms, int forced_eos_at_max, int early_stopping)
    {
        if (early_stopping < 0 || early_stopping > 2) { g_last_error = "early_stopping must be 0, 1 or 2"; return -1; }
        if (last_enc_len <= 0) { g_last_error = "decode called before encode_prompt"; return -1; }
        if (dec_prompt_len <= 0 || dec_prompt_len > 64) { g_last_error = "Invalid dec_prompt_len"; return -1; }
        if (!dec_prompt_ids) { g_last_error = "dec_prompt_ids is null"; return -1; }
        for (int i = 0; i < dec_prompt_len; ++i)
            if (dec_prompt_ids[i] < 0 || dec_prompt_ids[i] >= vocab) { g_last_error = "decoder token id out of range [0, vocab)"; return -1; }
        if (forced_bos_id >= vocab) { g_last_error = "forced_bos_id out of range [0, vocab)"; return -1; }

        auto t0 = std::chrono::steady_clock::now();
        beam_size = std::clamp(beam_size, 1, kMaxBeams);
        int cap_steps = std::min(max_new_tokens, kMaxDecCtx - dec_prompt_len - 1);
        if (cap_steps <= 0) cap_steps = 1;
        int K_batch = (steps_per_batch > 0) ? steps_per_batch : 16;

        std::memcpy(h_dec_prompt_pin, dec_prompt_ids, (size_t)dec_prompt_len * 4);
        cudaMemcpyAsync(d_dec_prompt, h_dec_prompt_pin, (size_t)dec_prompt_len * 4, cudaMemcpyHostToDevice, ctx.stream);

        DecState* st = static_cast<DecState*>(h_state_pin);
        start_search(*st, dec_prompt_ids, dec_prompt_len, beam_size, length_penalty, cap_steps, eos_id, no_repeat_ngram, forced_bos_id,
                     early_stopping, last_enc_len);

        cudaMemcpyAsync(d_state, h_state_pin, sizeof(DecState), cudaMemcpyHostToDevice, ctx.stream);

        const int forced_eos = forced_eos_at_max ? 1 : 0;
        FilterParams fp { vocab, forced_eos };

        // Prefill dec_prompt_ids + step 0
        encode_decoder_forward(dec_prompt_len, 1, dec_qmode, xkv_q8);
        {
            void* last_row = (uint8_t*)d_dec_res + (size_t)(dec_prompt_len - 1) * D * 4;
            launch_dec_gemv(0, logits_qmode, false,
                last_row, o_shared_f16, o_shared_q8, o_shared_s8, 0,
                d_logits, d_self_K, d_self_V, vocab, D, 1, 1, 0, 0);
        }
        if (out_first_logits) {
            cudaMemcpyAsync(out_first_logits, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        {
            void* a1[] = { &d_state, &d_logits, &d_cand_lp, &d_cand_tok, &fp };
            launch(fn_fl_filter_topk, 1, 1, 1, 512, 1, 1, a1);
            void* a2[] = { &d_state, &d_cand_lp, &d_cand_tok };
            launch(fn_fl_beam_commit, 1, 1, 1, 128, 1, 1, a2);
        }

        // Capture / Replay K_batch-step zero-sync decode CUDA Graph!
        // Because every kernel reads dynamic pos/step/active_beams/done/enc_len from d_state,
        // ONE captured K_batch-step graph works for ALL tasks & ALL image prompts!
        DecGraphKey dgk { beam_size, dec_qmode, logits_qmode, xkv_q8 ? 1 : 0, K_batch, forced_eos };
        GraphSlot& dslot = dec_graphs[dgk];

        auto launch_k_steps = [&]() {
            if (dslot.exec) {
                tfcuda::launch_graph(ctx, dslot.exec);
            } else if (dslot.seen == 0) {
                encode_decode_steps(K_batch, beam_size, dec_qmode, logits_qmode, xkv_q8, forced_eos);
                dslot.seen = 1;
            } else {
                cudaGraph_t g = nullptr;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    encode_decode_steps(K_batch, beam_size, dec_qmode, logits_qmode, xkv_q8, forced_eos);
                    ce = tfcuda::end_capture(ctx, &g);
                }
                if (ce == cudaSuccess && g) {
                    cudaGraphInstantiate(&dslot.exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                }
                if (dslot.exec) tfcuda::launch_graph(ctx, dslot.exec);
                else encode_decode_steps(K_batch, beam_size, dec_qmode, logits_qmode, xkv_q8, forced_eos);
            }
        };

        // Run first batch immediately chained after prefill+step0 (zero sync!)
        if (cap_steps > 1) {
            launch_k_steps();
        }
        // Check header (first 64 bytes of DecState: pos, step, ..., done, best_fin_idx)
        cudaMemcpyAsync(h_state_pin, d_state, 64, cudaMemcpyDeviceToHost, ctx.stream);
        if (!finished("decode")) return -1;

        while (!st->done && st->step < cap_steps) {
            launch_k_steps();
            cudaMemcpyAsync(h_state_pin, d_state, 64, cudaMemcpyDeviceToHost, ctx.stream);
            if (!finished("decode")) return -1;  // the state may never reach `done`
        }

        // Copy full finished hypothesis fields back
        cudaMemcpyAsync(h_state_pin, d_state, sizeof(DecState), cudaMemcpyDeviceToHost, ctx.stream);
        if (!finished("decode")) return -1;

        reached_limit = st->step >= cap_steps;
        int bidx = st->best_fin_idx;
        int n_out = std::min(st->fin_len[bidx], max_out_tokens);
        if (out_tokens && n_out > 0) {
            std::memcpy(out_tokens, st->fin_tokens[bidx], (size_t)n_out * 4);
        }
        if (out_score) *out_score = st->fin_score[bidx];
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return n_out;
    }

    ~Florence2CudaEngine() {
        if (davit_graph.exec) cudaGraphExecDestroy(davit_graph.exec);
        for (auto& kv : enc_graphs) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        for (auto& kv : dec_graphs) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        free_rows();
        lt.destroy();
        if (ev_pixels) cudaEventDestroy(ev_pixels);
        free_dev(d_rgb_in); free_pin(h_rgb_pin); free_dev(d_resize_tmp);
        free_dev(d_nchw_in); free_pin(h_nchw_pin); free_dev(d_img_nhwc);
        free_dev(d_res_a); free_dev(d_res_b); free_dev(d_xnorm); free_dev(d_attn_out); free_dev(d_vis_ff);
        free_dev(d_chan_part); free_dev(d_chan_attn); free_dev(d_img_577); free_dev(d_img_features);
        free_dev(d_enc_prompt); free_pin(h_enc_prompt_pin);
        free_dev(d_enc_res); free_dev(d_enc_f16); free_dev(d_enc_ff); free_dev(d_enc_attn);
        free_dev(d_xK_f16); free_dev(d_xV_f16); free_dev(d_xK_q8); free_dev(d_xK_s8); free_dev(d_xV_q8); free_dev(d_xV_s8);
        free_dev(d_self_K); free_dev(d_self_V);
        free_dev(d_dec_res); free_dev(d_dec_q); free_dev(d_dec_attn); free_dev(d_dec_ff);
        free_dev(d_xattn_part); free_dev(d_logits); free_dev(d_cand_lp); free_dev(d_cand_tok);
        for (auto& kv : comp_weights) {
            free_dev(kv.second.d_plane0); free_dev(kv.second.d_plane1); free_dev(kv.second.d_plane2);
            free_dev(kv.second.d_esc_off); free_dev(kv.second.d_esc_kv);
        }
        comp_weights.clear();
        free_dev(d_xattn_arrived);
        free_dev(d_step_arrived); free_dev(d_step_buf);
        free_dev(d_state); free_pin(h_state_pin); free_dev(d_dec_prompt); free_pin(h_dec_prompt_pin);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

void tf_fl_destroy(void* handle);
void* tf_fl_create(const char* fl_cuh, const char* dec_cuh, const char* tfw_path) {
    auto* e = new Florence2CudaEngine();
    if (!e->init(fl_cuh, dec_cuh, tfw_path)) {
        delete e;
        return nullptr;
    }
    if (!e->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + e->missing_key;
        tf_fl_destroy(e);
        return nullptr;
    }
    return (void*)e;
}

void tf_fl_destroy(void* handle) {
    if (handle) delete static_cast<Florence2CudaEngine*>(handle);
}

int tf_fl_reached_limit(void* handle) {
    return handle && static_cast<Florence2CudaEngine*>(handle)->reached_limit ? 1 : 0;
}

const char* tf_fl_last_error() { return g_last_error.c_str(); }

int tf_fl_get_config(void* handle, int* out_cfg, int max_ints) {
    if (!handle || !out_cfg || max_ints < 8) return -1;
    auto* e = static_cast<Florence2CudaEngine*>(handle);
    out_cfg[0] = e->image_size; out_cfg[1] = e->D; out_cfg[2] = e->H; out_cfg[3] = e->Dh;
    out_cfg[4] = e->n_enc; out_cfg[5] = e->n_dec; out_cfg[6] = e->vocab; out_cfg[7] = e->max_pos;
    return 8;
}

int tf_fl_preprocess_rgb(void* handle, const uint8_t* rgb, int src_h, int src_w, float* out_nhwc, double* out_ms) {
    if (!handle || !rgb) return -1;
    TFCUDA_GUARD_CALL(static_cast<Florence2CudaEngine*>(handle), g_last_error, -1)
    return static_cast<Florence2CudaEngine*>(handle)->preprocess_rgb(rgb, src_h, src_w, out_nhwc, out_ms);
}

int tf_fl_encode_image(
    void* handle,
    const uint8_t* rgb_or_null, int src_h, int src_w,
    const float* nchw_f32_or_null,
    int use_cuda_graph,
    float* out_img_feats_opt,
    double* out_ms)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<Florence2CudaEngine*>(handle), g_last_error, -1)
    return static_cast<Florence2CudaEngine*>(handle)->encode_image(
        rgb_or_null, src_h, src_w, nchw_f32_or_null, use_cuda_graph, out_img_feats_opt, out_ms);
}

// The normalized image [3, S, S] in the memory of the card, FP16 or FP32, written by work on the caller's stream.
int tf_fl_encode_image_device(void* handle, uintptr_t pixels, size_t count, int is_f16, uintptr_t stream_handle,
                              int use_cuda_graph, double* out_ms) {
    if (!handle) return -1;
    auto* e = static_cast<Florence2CudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    if (count != (size_t)3 * e->image_size * e->image_size) { g_last_error = "encode_image_device: wrong image size"; return -1; }
    const size_t width = is_f16 ? 2 : 4;
    tfcuda::DeviceSpan span;
    if (!tfcuda::make_device_span(pixels, count * width, width, stream_handle, e->ctx.device_id, span, g_last_error)) return -1;
    return e->encode_image(nullptr, 0, 0, nullptr, use_cuda_graph, nullptr, out_ms, span.ptr, is_f16 != 0, span.stream);
}

int tf_fl_encode_prompt(
    void* handle,
    const int* prompt_ids, int prompt_len,
    int use_cuda_graph, int xkv_q8,
    float* out_enc_opt,
    double* out_ms)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<Florence2CudaEngine*>(handle), g_last_error, -1)
    return static_cast<Florence2CudaEngine*>(handle)->encode_prompt(
        prompt_ids, prompt_len, use_cuda_graph, xkv_q8, out_enc_opt, out_ms);
}

// forced_bos_id >= 0: the first new token (HF forced_bos_token_id), else -1. A caller may put it at the end
// of dec_prompt_ids itself. Then nothing is forced, and the length penalty still counts it as new.
// early_stopping of a beam search as Transformers names it: 0 for False, 1 for True, 2 for "never".
int tf_fl_decode(
    void* handle,
    const int* dec_prompt_ids, int dec_prompt_len,
    int beam_size, float length_penalty, int max_new_tokens,
    int eos_id, int no_repeat_ngram, int forced_bos_id,
    int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
    int* out_tokens, int max_out_tokens,
    float* out_score, float* out_first_logits_opt,
    double* out_ms, int forced_eos_at_max, int early_stopping)
{
    if (!handle || !dec_prompt_ids) return -1;
    TFCUDA_GUARD_CALL(static_cast<Florence2CudaEngine*>(handle), g_last_error, -1)
    return static_cast<Florence2CudaEngine*>(handle)->decode(
        dec_prompt_ids, dec_prompt_len,
        beam_size, length_penalty, max_new_tokens,
        eos_id, no_repeat_ngram, forced_bos_id,
        dec_qmode, logits_qmode, xkv_q8, steps_per_batch,
        out_tokens, max_out_tokens, out_score, out_first_logits_opt, out_ms, forced_eos_at_max, early_stopping);
}

// Several texts at once: make room, encode image and prompt of each row and put it down, then decode all of them.
int tf_fl_rows_reserve(void* handle, int rows, int beams) {
    if (!handle) return -1;
    auto* e = static_cast<Florence2CudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->reserve_rows(rows, beams) ? 0 : -1;
}

int tf_fl_rows_put(void* handle, int row) {
    if (!handle) return -1;
    auto* e = static_cast<Florence2CudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->put_row(row) ? 0 : -1;
}

int tf_fl_rows_decode(void* handle, int rows, int start_token, int beam_size, float length_penalty, int max_new_tokens, int eos_id,
                      int no_repeat_ngram, int forced_bos_id, int steps, int* out_tokens, int max_out_tokens, int* out_lengths, double* out_ms,
                      int forced_eos_at_max, int early_stopping) {
    if (!handle || !out_tokens || !out_lengths || max_out_tokens < 1) return -1;
    auto* e = static_cast<Florence2CudaEngine*>(handle);
    TFCUDA_GUARD_CALL(e, g_last_error, -1)
    return e->decode_rows(rows, start_token, beam_size, length_penalty, max_new_tokens, eos_id, no_repeat_ngram, forced_bos_id, steps, out_tokens,
                          max_out_tokens, out_lengths, out_ms, forced_eos_at_max, early_stopping);
}

} // extern "C"
