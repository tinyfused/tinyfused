// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Whisper C++ Engine & C ABI (libtf_whisper_cuda.so)
// Zero PyTorch / CTranslate2 / Transformers / ONNX / cuDNN / nvcc-CLI at runtime!
// Consumes the EXACT SAME .tfw + .tfw.json weight format as Metal Whisper.
//
// Features:
//   - Config-driven for ALL Whisper models (tiny/base/small/medium/turbo/distil-large-v3/large-v3)
//   - Exact GPU Log-Mel Spectrogram (20x20 Cooley-Tukey 400-pt DFT, 80/128 Slaney bins)
//   - CUDA-Graph-captured FP16/FP32-accum cuBLASLt + Ampere/Ada Tensor Core FlashAttention-2 Encoder
//   - Precomputed per-window Cross-KV (FP16 & Q8_g32)
//   - Zero-sync CUDA-Graph-captured Autoregressive Decoder (Greedy B=1 & CT2 Beam-5 B=5..8):
//       * Mode 0: BF12 2-plane (W_hi8 + W_lo4) + CSR escape list (-25% DRAM BW vs FP16!)
//       * Mode 1: Zero-I2F vectorized __half2 Q8_g32 GEMV (-50% DRAM BW vs FP16!)
//       * Mode 2: Raw 128-bit uint4 FP16 GEMV (for direct ablation)

#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"
#include "tf_whisper_log.h"
#include "tf_whisper_rank.h"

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

static thread_local std::string g_last_error;

constexpr int kMaxBeams   = 8;
constexpr int kMaxDecCtx  = 512;
constexpr int kMaxFinHyp  = 16;
constexpr int kXAttnSplit = 16;
constexpr int kXAttnKeys = 96; // the most of a split, XATTN_KEYS in the kernels
constexpr size_t kStateHead = 80; // bytes of DecState that say how far a search is

// Mirror kernel parameter structs byte-for-byte!
struct NormParams        { int M, D; float eps; };
struct WhMelParams       { int n_samples, right_pad, n_frames, n_mels; };
struct Im2ColMelParams   { int n_mels, n_frames, seek, valid_len; };
struct BiasActParams     { int M, N, act_type; };
struct Im2ColConv2Params { int T_in, T_out, D; };
struct Conv2EpiParams    { int T, D, act_type; };
struct AddBiasParams     { int M, D; };
struct EncQkvParams      { int T, D, H, Dh; };
struct FlashAttnParams   { int T, D, H, Dh; float scale; };
struct PrefillQkvParams  { int L, D, H, Dh, max_ctx; };

struct DecEmbedParams    { int D, M, pos_offset, is_prefill, vocab, beams; };
struct DecNormParams     { int D, M, norm_type, is_prefill; float eps; int beams; };
struct DecGemvParams     { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off, beams; };
struct DecBf12Params     { DecGemvParams base; int n_esc; int pad0; };
struct SelfAttnParams    { int D, H, Dh, max_ctx, is_prefill, M; float scale; int beams; };
struct CrossAttnParams   { int D, H, Dh, enc_len, is_prefill, M; float scale; int beams, window_values; };
struct SotProbParams     { int vocab, no_speech_id; };
struct FilterParams      { int vocab, beams; };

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
    int eot_id;
    int no_ts_id;
    int ts_begin_id;
    int blank_tok_id;
    int use_ts_rules;
    int suppress_blank;
    int max_init_ts;
    int ping;
    int best_fin_idx;
    int enc_len;
    int eot_ranks;  // beam search: how many of the best candidates may end a text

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

struct EncLayerOff {
    uint64_t attn_ln_w, attn_ln_b;
    uint64_t qkv_w, qkv_b;
    uint64_t out_w, out_b;
    uint64_t mlp_ln_w, mlp_ln_b;
    uint64_t fc1_w, fc1_b;
    uint64_t fc2_w, fc2_b;
};

struct DecLayerOff {
    uint64_t sa_ln_w, sa_ln_b;
    uint64_t sa_qkv_f16, sa_qkv_q8, sa_qkv_s8, sa_qkv_b;
    uint64_t sa_out_f16, sa_out_q8, sa_out_s8, sa_out_b;
    uint64_t xa_ln_w, xa_ln_b;
    uint64_t xa_q_f16, xa_q_q8, xa_q_s8, xa_q_b;
    uint64_t xa_kv_f16, xa_kv_b;
    uint64_t xa_out_f16, xa_out_q8, xa_out_s8, xa_out_b;
    uint64_t mlp_ln_w, mlp_ln_b;
    uint64_t fc1_f16, fc1_q8, fc1_s8, fc1_b;
    uint64_t fc2_f16, fc2_q8, fc2_s8, fc2_b;
};

struct GraphSlot {
    cudaGraphExec_t exec = nullptr;
    int seen = 0;
    bool failed = false;
};

struct DecGraphKey {
    int beam_size, dec_qmode, logits_qmode, xkv_q8, k_batch, windows;
    bool operator==(const DecGraphKey& o) const {
        return beam_size == o.beam_size && dec_qmode == o.dec_qmode &&
               logits_qmode == o.logits_qmode && xkv_q8 == o.xkv_q8 && k_batch == o.k_batch &&
               windows == o.windows;
    }
};

struct DecGraphKeyHash {
    size_t operator()(const DecGraphKey& k) const {
        return ((size_t)k.beam_size << 24) ^ ((size_t)k.dec_qmode << 16) ^
               ((size_t)k.logits_qmode << 12) ^ ((size_t)k.xkv_q8 << 8) ^ (size_t)k.k_batch ^ ((size_t)k.windows << 32);
    }
};

static inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            f = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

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

struct WhisperCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    tfcuda::LtAdapter lt;
    std::unordered_map<std::string, uint64_t> offsets;

    std::string cubin_enc_path;
    std::string cubin_dec_path;

    // Model dimensions
    int n_mels = 80;
    int n_audio_ctx = 1500;
    int D = 768;
    int H = 12;
    int Dh = 64;
    int d_ff = 3072;
    int n_enc = 12;
    int n_dec = 12;
    int vocab = 51865;
    int n_text_ctx = 448;
    int act_type = 0;
    int pos_type = 0;
    int norm_type = 0;
    float eps = 1e-5f;
    bool has_q4 = false;

    // Weight offsets
    uint64_t o_hann = 0, o_mel_fb = 0, o_dft20_cos = 0, o_dft20_sin = 0, o_tw400_cos = 0, o_tw400_sin = 0;
    uint64_t o_conv1_w = 0, o_conv1_b = 0, o_conv2_w = 0, o_conv2_b = 0;
    uint64_t o_enc_pos = 0, o_enc_ln_w = 0, o_enc_ln_b = 0;
    std::vector<EncLayerOff> enc_L;
    uint64_t o_tok_f16 = 0, o_tok_q8 = 0, o_tok_s8 = 0, o_dec_pos = 0, o_dec_ln_w = 0, o_dec_ln_b = 0;
    std::vector<DecLayerOff> dec_L;

    // Modules & Kernels
    CUmodule mod_enc = nullptr;
    CUmodule mod_dec = nullptr;

    CUfunction fn_numpy_power = nullptr;
    CUfunction fn_mel_stft = nullptr, fn_mel_max1 = nullptr, fn_mel_max2 = nullptr, fn_mel_norm = nullptr;
    bool use_fp8_enc = false;
    CUfunction fn_im2col_mel = nullptr, fn_im2col_mel_f16 = nullptr, fn_bias_gelu = nullptr, fn_bias_gelu_vec8 = nullptr, fn_im2col_conv2 = nullptr, fn_conv2_epi = nullptr;
    CUfunction fn_add_bias_f32 = nullptr, fn_ln_f16 = nullptr, fn_res_delta_ln = nullptr, fn_res_delta_ln_w1_384 = nullptr, fn_res_delta_ln_w1_512 = nullptr, fn_res_delta_ln_w1_768 = nullptr, fn_enc_flash_attn = nullptr;
    CUfunction fn_xkv_split_f16 = nullptr, fn_xkv_split_q8 = nullptr;
    CUfunction fn_prefill_qkv_split = nullptr, fn_f16_bias_to_f32 = nullptr, fn_cast_f16 = nullptr, fn_cast_f32 = nullptr;

    CUfunction fn_pack_bf12 = nullptr;
    CUfunction fn_dec_embed = nullptr, fn_dec_norm = nullptr;
    CUfunction fn_dec_self_attn = nullptr, fn_dec_xattn_reduce = nullptr;
    CUfunction fn_sot_prob = nullptr, fn_filter_topk = nullptr, fn_beam_commit = nullptr;
    // cap_idx: 0=>CAP=1, 1=>CAP=5, 2=>CAP=8
    CUfunction fn_gemv_q8[3][2]   = {{nullptr}};
    CUfunction fn_gemv_bf12[3][2] = {{nullptr}};
    CUfunction fn_gemv_q8_lm[3]   = {nullptr};
    CUfunction fn_gemv_bf12_lm[3] = {nullptr};
    CUfunction fn_project_f16     = nullptr, fn_retile = nullptr;
    CUfunction fn_project_windows[2] = {nullptr}; // for rows of D values, of 4 * D
    CUfunction fn_xattn_f16[3]    = {nullptr};
    // Five blocks of 128 threads fit a core, and keep the memory of a T4 busy. A card with little memory speed for its cores has it
    // busy with two blocks of 256, and more of them slow it down.
    int xattn_threads = 128;
    CUfunction fn_xattn_split[3]  = {nullptr};

    // BF12 2-plane + CSR pool
    tfcuda::Bf12Pool bf12_pool;
    std::unordered_map<uint64_t, size_t> bf12_index;

    // Audio & Mel GPU buffers (dynamic growth)
    int cap_audio = 0;
    int cap_mel_frames = 0;
    int last_mel_frames = 0;
    void* d_audio = nullptr;
    void* d_mel_full = nullptr;
    void* d_mel_pmax = nullptr;
    void* d_mel_gmax = nullptr;
    void* d_mel_ext = nullptr;

    // Power spectra with the bits of NumPy: two parts of kPowerFrames, one on its way while the host copies the other
    static constexpr int kPowerFrames = 3200;
    void* d_power_const = nullptr; // twiddles, then the window
    void* d_power[2] = {nullptr, nullptr};
    void* h_power[2] = {nullptr, nullptr};
    cudaEvent_t ev_power[2] = {nullptr, nullptr};

    // Encoder GPU workspace
    void* d_col1 = nullptr;
    void* d_conv1_out = nullptr;
    void* d_col2 = nullptr;
    void* d_conv2_out = nullptr;
    void* d_res = nullptr;
    void* d_xnorm = nullptr;
    void* d_enc_ff = nullptr;
    void* d_attn_out = nullptr;
    void* d_enc_out = nullptr;

    // Precomputed Cross-KV
    void *d_xK_f16 = nullptr, *d_xV_f16 = nullptr;
    void *d_xK_q8  = nullptr, *d_xK_s8  = nullptr;
    void *d_xV_q8  = nullptr, *d_xV_s8  = nullptr;
    size_t xkv_f16_layer_bytes = 0;
    size_t xkv_q8_layer_bytes  = 0;
    size_t xkv_s8_layer_bytes  = 0;

    // Decoder GPU workspace
    void *d_self_K = nullptr, *d_self_V = nullptr;
    size_t self_kv_layer_bytes = 0;

    void *d_dec_res = nullptr, *d_dec_norm = nullptr, *d_dec_q = nullptr, *d_dec_attn = nullptr, *d_dec_ff = nullptr;
    void *d_plain = nullptr;          // one decoder matrix in rows
    bool in_tiles = true;             // the decoder matrices have the layout of the kernels
    void *d_tok_tail = nullptr;       // the last vocab % 16 rows of the embedding, see tf_tile_at
    void *d_xattn_arrivals = nullptr; // finished splits of each head in tf_dec_cross_attn_f16
    void *d_xattn_part = nullptr, *d_logits = nullptr, *d_sot_logits = nullptr;
    void *d_cand_lp = nullptr, *d_cand_tok = nullptr;
    void *d_state = nullptr, *d_prompt = nullptr, *d_sup_mask = nullptr, *d_no_speech = nullptr;

    // Several windows decoded together. A step has `beams` rows for each of `windows` windows. The kernels read the
    // buffers above, so a batch puts its own ones in their place, see Together.
    int windows = 1;
    struct Together {
        void *state = nullptr, *prompt = nullptr, *self_K = nullptr, *self_V = nullptr, *xK = nullptr, *xV = nullptr;
        void *logits = nullptr, *cand_lp = nullptr, *cand_tok = nullptr, *no_speech = nullptr;
        size_t self_layer_bytes = 0;
    } many;
    int cap_windows = 0, cap_rows = 0;
    void *h_many_state = nullptr, *h_many_prompt = nullptr, *h_many_no_speech = nullptr;
    void swap_in(Together& t) {
        std::swap(d_state, t.state);       std::swap(d_prompt, t.prompt);
        std::swap(d_self_K, t.self_K);     std::swap(d_self_V, t.self_V);
        std::swap(d_xK_f16, t.xK);         std::swap(d_xV_f16, t.xV);
        std::swap(d_logits, t.logits);     std::swap(d_no_speech, t.no_speech);
        std::swap(d_cand_lp, t.cand_lp);   std::swap(d_cand_tok, t.cand_tok);
        std::swap(self_kv_layer_bytes, t.self_layer_bytes);
    }

    // Pinned host staging for zero-overhead H2D/D2H
    void *h_state_pin = nullptr, *h_prompt_pin = nullptr, *h_sup_pin = nullptr, *h_no_speech_pin = nullptr;

    // CUDA Graph caches & stream handoff state
    GraphSlot enc_graphs[3]; // 0: xkv_f16, 1: xkv_q8, 2: encoder-only (precompute_xkv=0)
    std::unordered_map<DecGraphKey, GraphSlot, DecGraphKeyHash> dec_graphs;
    cudaEvent_t ev_enc_caller = nullptr, ev_enc_done = nullptr;
    cudaStream_t last_enc_stream = nullptr;

    // Required tensor: a missing key is recorded and fails create (never silent offset 0).
    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);  // synchronize() reports a failure
    }

    static int cap_idx_for(int B) { return (B <= 1) ? 0 : ((B <= 5) ? 1 : 2); }
    static int cap_val_for(int idx) { return (idx == 0) ? 1 : ((idx == 1) ? 5 : 8); }

    bool init(const char* wh_cuh_in, const char* dec_cuh_in, const char* tfw_path_in) {
        if (!tfw_path_in || !tfw_path_in[0]) { g_last_error = "Invalid .tfw path"; return false; }
        std::string tfw_path(tfw_path_in);
        std::string wh_cuh_path = (wh_cuh_in && wh_cuh_in[0])
            ? std::string(wh_cuh_in)
            : tfcuda::resolve_shader_path("tf_whisper_cuda.cuh", "whisper");
        std::string dec_cuh_path = (dec_cuh_in && dec_cuh_in[0])
            ? std::string(dec_cuh_in)
            : tfcuda::resolve_shader_path("tf_whisper_dec_cuda.cuh", "whisper");
        if (wh_cuh_path.empty() || dec_cuh_path.empty()) {
            g_last_error = "Failed to resolve Whisper CUDA shader paths";
            return false;
        }

        tfcuda::JsonVal root;
        std::string jerr;
        if (!tfcuda::parse_json_file(tfw_path + ".json", root, jerr)) {
            g_last_error = jerr;
            return false;
        }

        const tfcuda::JsonVal* cfg = root.get("config");
        const tfcuda::JsonVal* offs = root.get("offsets");
        if (!cfg || !offs) { g_last_error = "Missing config or offsets in .tfw.json"; return false; }

        has_q4      = root.get_bool("has_q4", false);
        n_mels      = cfg->get_int("n_mels", 80);
        n_audio_ctx = cfg->get_int("n_audio_ctx", 1500);
        D           = cfg->get_int("n_audio_state", 768);
        H           = cfg->get_int("n_audio_head", 12);
        Dh          = cfg->get_int("d_head", D / H);
        d_ff        = cfg->get_int("d_ff", 4 * D);
        n_enc       = cfg->get_int("n_audio_layer", 12);
        n_dec       = cfg->get_int("n_text_layer", 12);
        vocab       = cfg->get_int("n_vocab", 51865);
        n_text_ctx  = cfg->get_int("n_text_ctx", 448);
        act_type    = cfg->get_int("act_type", 0);
        pos_type    = cfg->get_int("pos_type", 0);
        norm_type   = cfg->get_int("norm_type", 0);
        eps         = cfg->get_float("eps", 1e-5f);

        if (D <= 0 || D % 64 || Dh != 64 || d_ff % D || d_ff > 4 * D || n_audio_ctx > kXAttnKeys * kXAttnSplit) {
            g_last_error = "Whisper sizes this engine does not run: width " + std::to_string(D) + ", heads of " + std::to_string(Dh)
                + ", MLP " + std::to_string(d_ff) + ", " + std::to_string(n_audio_ctx) + " audio positions";
            return false;
        }

        for (const auto& kv : offs->oval) {
            offsets[kv.first] = kv.second->as_u64();
        }

        if (!tfcuda::init_context(ctx, 0, 32)) { g_last_error = ctx.last_error; return false; }
        lt.ctx = &ctx;

        std::string src_enc = tfcuda::read_text_file_str(wh_cuh_path);
        std::string src_dec = tfcuda::read_text_file_str(dec_cuh_path);
        if (src_enc.empty() || src_dec.empty()) {
            g_last_error = "Failed to read .cuh kernel sources";
            return false;
        }
        mod_enc = tfcuda::compile_or_load_module(ctx, "tf_whisper_enc", src_enc, {}, false, &cubin_enc_path, tfcuda::kProgramParts);
        if (!mod_enc) {
            g_last_error = ctx.last_error;
            return false;
        }
        mod_dec = tfcuda::compile_or_load_module(ctx, "tf_whisper_dec", src_dec, {"-DWH_TILES=" + std::to_string(D / 64)}, false, &cubin_dec_path, tfcuda::kProgramParts);
        if (!mod_dec) {
            g_last_error = ctx.last_error;
            return false;
        }

        auto gf_e = [&](const char* n) { return tfcuda::get_kernel(ctx, mod_enc, n); };
        auto gf_d = [&](const char* n) { return tfcuda::get_kernel(ctx, mod_dec, n); };

        fn_numpy_power       = gf_e("wh_numpy_power");
        fn_mel_stft          = gf_e("wh_mel_stft");
        fn_mel_max1          = gf_e("wh_mel_max_stage1");
        fn_mel_max2          = gf_e("wh_mel_max_stage2");
        fn_mel_norm          = gf_e("wh_mel_norm_inplace");
        fn_im2col_mel        = gf_e("wh_im2col_mel");
        fn_im2col_mel_f16    = gf_e("wh_im2col_mel_f16");
        fn_bias_gelu         = gf_e("wh_bias_gelu_f16_inplace");
        fn_bias_gelu_vec8    = gf_e("wh_bias_gelu_f16_vec8");
        fn_im2col_conv2      = gf_e("wh_im2col_conv2");
        fn_conv2_epi         = gf_e("wh_conv2_epilogue_pos");
        fn_add_bias_f32      = gf_e("wh_add_bias_f32_inplace");
        fn_ln_f16            = gf_e("layernorm_f32_to_f16");
        fn_res_delta_ln      = gf_e("wh_res_delta_ln_f16");
        fn_res_delta_ln_w1_384 = gf_e("wh_res_delta_ln_w1_384_f16");
        fn_res_delta_ln_w1_512 = gf_e("wh_res_delta_ln_w1_512_f16");
        fn_res_delta_ln_w1_768 = gf_e("wh_res_delta_ln_w1_768_f16");
        fn_enc_flash_attn    = gf_e("wh_enc_flash_attn_d64");
        fn_xkv_split_f16     = gf_e("wh_xkv_split_f16");
        fn_xkv_split_q8      = gf_e("wh_xkv_split_q8");
        fn_prefill_qkv_split = gf_e("wh_dec_prefill_qkv_split");
        fn_f16_bias_to_f32   = gf_e("wh_f16_bias_to_f32");
        fn_cast_f16          = gf_e("wh_cast_f32_to_f16");
        fn_cast_f32          = gf_e("wh_cast_f16_to_f32");

        fn_pack_bf12         = gf_d("tf_dec_pack_bf12");
        fn_dec_embed         = gf_d("tf_dec_embed");
        fn_dec_norm          = gf_d("tf_dec_norm");
        fn_dec_self_attn     = gf_d("tf_dec_self_attn");
        fn_dec_xattn_reduce  = gf_d("tf_dec_cross_attn_reduce");
        fn_project_f16       = gf_d("tf_dec_project_f16");
        fn_project_windows[0] = gf_d("tf_dec_project_windows_4");
        fn_project_windows[1] = gf_d("tf_dec_project_windows_16");
        fn_retile            = gf_d("tf_dec_retile");
        fn_sot_prob          = gf_d("tf_wh_sot_no_speech_prob");
        fn_filter_topk       = gf_d("tf_wh_logits_filter_topk");
        fn_beam_commit       = gf_d("tf_wh_beam_commit");

        const int caps[3] = {1, 5, 8};
        char kname[96];
        if (tfcuda::LeanGemm::even_pays(ctx)) xattn_threads = 256;
        for (int c = 0; c < 3; ++c) {
            int cap = caps[c];
            std::snprintf(kname, sizeof(kname), "tf_dec_cross_attn_split_b%d", cap);
            fn_xattn_split[c] = gf_d(kname);
            std::snprintf(kname, sizeof(kname), "tf_dec_gemv_q8_lm_b%d", cap);
            fn_gemv_q8_lm[c] = gf_d(kname);
            std::snprintf(kname, sizeof(kname), "tf_dec_gemv_bf12_lm_b%d", cap);
            fn_gemv_bf12_lm[c] = gf_d(kname);
            std::snprintf(kname, sizeof(kname), "tf_dec_cross_attn_f16_%d_b%d", xattn_threads, cap);
            fn_xattn_f16[c] = gf_d(kname);
            for (int hb = 0; hb < 2; ++hb) {
                const char* suf = hb ? "b" : "nb";
                std::snprintf(kname, sizeof(kname), "tf_dec_gemv_q8_b%d_%s", cap, suf);
                fn_gemv_q8[c][hb] = gf_d(kname);
                std::snprintf(kname, sizeof(kname), "tf_dec_gemv_bf12_b%d_%s", cap, suf);
                fn_gemv_bf12[c][hb] = gf_d(kname);
            }
        }
        if (!fn_enc_flash_attn || !fn_pack_bf12 || !fn_gemv_q8_lm[0] || !fn_gemv_bf12_lm[0] || !fn_project_f16 || !fn_retile || !fn_xattn_f16[0] || !fn_filter_topk || !fn_beam_commit) {
            g_last_error = "Kernel lookup failed: " + ctx.last_error;
            return false;
        }

        if (!tfcuda::load_tfw_raw(ctx, tfw_path, weights)) {
            g_last_error = ctx.last_error;
            return false;
        }

        // Resolve weight offsets
        o_hann      = off("audio.hann");
        o_mel_fb    = off("audio.mel_fb");
        o_dft20_cos = off("audio.dft20_cos");
        o_dft20_sin = off("audio.dft20_sin");
        o_tw400_cos = off("audio.tw400_cos");
        o_tw400_sin = off("audio.tw400_sin");

        o_conv1_w  = off("enc.conv1.w");
        o_conv1_b  = off("enc.conv1.b");
        o_conv2_w  = off("enc.conv2.w");
        o_conv2_b  = off("enc.conv2.b");
        o_enc_pos  = off("enc.pos_emb");
        o_enc_ln_w = off("enc.ln_post.w");
        o_enc_ln_b = off("enc.ln_post.b");

        enc_L.resize(n_enc);
        for (int i = 0; i < n_enc; ++i) {
            std::string p = "enc.L" + std::to_string(i) + ".";
            auto& L = enc_L[i];
            L.attn_ln_w = off(p + "attn_ln.w"); L.attn_ln_b = off(p + "attn_ln.b");
            L.qkv_w     = off(p + "qkv.w");     L.qkv_b     = off(p + "qkv.b");
            L.out_w     = off(p + "out.w");     L.out_b     = off(p + "out.b");
            L.mlp_ln_w  = off(p + "mlp_ln.w");  L.mlp_ln_b  = off(p + "mlp_ln.b");
            L.fc1_w     = off(p + "fc1.w");     L.fc1_b     = off(p + "fc1.b");
            L.fc2_w     = off(p + "fc2.w");     L.fc2_b     = off(p + "fc2.b");
        }

        o_tok_f16  = off_opt("dec.tok_emb.f16");
        o_tok_q8   = off_opt("dec.tok_emb.q8");
        o_tok_s8   = off_opt("dec.tok_emb.s8");
        o_dec_pos  = off("dec.pos_emb");
        o_dec_ln_w = off("dec.ln.w");
        o_dec_ln_b = off("dec.ln.b");

        dec_L.resize(n_dec);
        for (int l = 0; l < n_dec; ++l) {
            std::string p = "dec.L" + std::to_string(l) + ".";
            auto& L = dec_L[l];
            L.sa_ln_w    = off(p + "sa_ln.w");    L.sa_ln_b    = off(p + "sa_ln.b");
            L.sa_qkv_f16 = off_opt(p + "sa_qkv.f16"); L.sa_qkv_q8  = off_opt(p + "sa_qkv.q8"); L.sa_qkv_s8 = off_opt(p + "sa_qkv.s8"); L.sa_qkv_b = off(p + "sa_qkv.b");
            L.sa_out_f16 = off_opt(p + "sa_out.f16"); L.sa_out_q8  = off_opt(p + "sa_out.q8"); L.sa_out_s8 = off_opt(p + "sa_out.s8"); L.sa_out_b = off(p + "sa_out.b");
            L.xa_ln_w    = off(p + "xa_ln.w");    L.xa_ln_b    = off(p + "xa_ln.b");
            L.xa_q_f16   = off_opt(p + "xa_q.f16");   L.xa_q_q8    = off_opt(p + "xa_q.q8");   L.xa_q_s8   = off_opt(p + "xa_q.s8");   L.xa_q_b   = off(p + "xa_q.b");
            L.xa_kv_f16  = off_opt(p + "xa_kv.f16");  L.xa_kv_b    = off(p + "xa_kv.b");
            L.xa_out_f16 = off_opt(p + "xa_out.f16"); L.xa_out_q8  = off_opt(p + "xa_out.q8"); L.xa_out_s8 = off_opt(p + "xa_out.s8"); L.xa_out_b = off(p + "xa_out.b");
            L.mlp_ln_w   = off(p + "mlp_ln.w");   L.mlp_ln_b   = off(p + "mlp_ln.b");
            L.fc1_f16    = off_opt(p + "fc1.f16");    L.fc1_q8     = off_opt(p + "fc1.q8");    L.fc1_s8    = off_opt(p + "fc1.s8");    L.fc1_b    = off(p + "fc1.b");
            L.fc2_f16    = off_opt(p + "fc2.f16");    L.fc2_q8     = off_opt(p + "fc2.q8");    L.fc2_s8    = off_opt(p + "fc2.s8");    L.fc2_b    = off(p + "fc2.b");
        }

        // Allocate static GPU buffers
        int T2 = n_audio_ctx * 2; // 3000
        int T  = n_audio_ctx;     // 1500
        auto alloc = [&](void** p, size_t b) -> bool {
            cudaError_t ce = cudaMalloc(p, std::max<size_t>(b, 256));
            if (ce != cudaSuccess) { g_last_error = std::string("cudaMalloc failed: ") + cudaGetErrorString(ce); return false; }
            return true;
        };

        if (!alloc(&d_mel_pmax,  256 * 4)) return false;
        if (!alloc(&d_mel_gmax,  16)) return false;
        if (!alloc(&d_mel_ext,   (size_t)n_mels * T2 * 4)) return false;

        if (!alloc(&d_col1,      (size_t)T2 * (3 * n_mels) * 2)) return false;
        if (!alloc(&d_conv1_out, (size_t)T2 * D * 2)) return false;
        if (!alloc(&d_col2,      (size_t)T  * (3 * D) * 2)) return false;
        if (!alloc(&d_conv2_out, (size_t)T  * D * 2)) return false;
        int T_pad = (T + 15) & ~15;
        if (!alloc(&d_res,       (size_t)T_pad * D * 4)) return false;
        if (!alloc(&d_xnorm,     (size_t)T_pad * D * 2)) return false;
        if (!alloc(&d_enc_ff,    (size_t)T_pad * std::max(3 * D, d_ff) * 2)) return false;
        if (!alloc(&d_attn_out,  (size_t)T_pad * D * 2)) return false;
        if (!alloc(&d_enc_out,   (size_t)T_pad * D * 2)) return false;

        xkv_f16_layer_bytes = (size_t)H * T * Dh * 2;
        xkv_q8_layer_bytes  = (size_t)H * T * Dh;
        xkv_s8_layer_bytes  = (size_t)H * T * 2 * 2;
        if (!alloc(&d_xK_f16, (size_t)n_dec * xkv_f16_layer_bytes)) return false;
        if (!alloc(&d_xV_f16, (size_t)n_dec * xkv_f16_layer_bytes)) return false;
        if (!alloc(&d_xK_q8,  (size_t)n_dec * xkv_q8_layer_bytes)) return false;
        if (!alloc(&d_xK_s8,  (size_t)n_dec * xkv_s8_layer_bytes)) return false;
        if (!alloc(&d_xV_q8,  (size_t)n_dec * xkv_q8_layer_bytes)) return false;
        if (!alloc(&d_xV_s8,  (size_t)n_dec * xkv_s8_layer_bytes)) return false;

        self_kv_layer_bytes = (size_t)kMaxBeams * H * kMaxDecCtx * Dh * 2;
        if (!alloc(&d_self_K, (size_t)n_dec * self_kv_layer_bytes)) return false;
        if (!alloc(&d_self_V, (size_t)n_dec * self_kv_layer_bytes)) return false;

        if (!alloc(&d_dec_res,    (size_t)kMaxDecCtx * D * 4)) return false;
        if (!alloc(&d_dec_norm,   (size_t)kMaxDecCtx * D * 4)) return false;
        if (!alloc(&d_dec_q,      (size_t)kMaxDecCtx * D * 4)) return false;
        if (!alloc(&d_dec_attn,   (size_t)kMaxDecCtx * D * 4)) return false;
        if (!alloc(&d_dec_ff,     (size_t)kMaxDecCtx * d_ff * 4)) return false;
        if (!alloc(&d_xattn_part, (size_t)kMaxDecCtx * H * kXAttnSplit * 66 * 4)) return false;
        if (!alloc(&d_xattn_arrivals, (size_t)kMaxDecCtx * H * 4)) return false;
        if (cudaMemsetAsync(d_xattn_arrivals, 0, (size_t)kMaxDecCtx * H * 4, ctx.stream) != cudaSuccess) {
            g_last_error = "Could not clear the decoder's arrival counters";
            return false;
        }
        if (!alloc(&d_plain,      plain_bytes())) return false;
        if (!alloc(&d_tok_tail,   (size_t)16 * D * 2)) return false;
        if (!retile_decoder(true)) return false;
        if (!alloc(&d_logits,     (size_t)kMaxBeams * vocab * 4)) return false;
        if (!alloc(&d_sot_logits, (size_t)vocab * 4)) return false;
        if (!alloc(&d_cand_lp,    (size_t)kMaxBeams * 16 * 4)) return false;
        if (!alloc(&d_cand_tok,   (size_t)kMaxBeams * 16 * 4)) return false;

        if (!alloc(&d_state,     sizeof(DecState))) return false;
        if (!alloc(&d_prompt,    (size_t)kMaxDecCtx * 4)) return false;
        if (!alloc(&d_sup_mask,  (size_t)vocab)) return false;
        if (!alloc(&d_no_speech, 16)) return false;

        Room room;
        room.pinned(h_state_pin,     sizeof(DecState));
        room.pinned(h_prompt_pin,    (size_t)kMaxDecCtx * 4);
        room.pinned(h_sup_pin,       (size_t)vocab);
        room.pinned(h_no_speech_pin, 16);
        if (!room.made("the decoder's host buffers")) return false;

        // FP8 encoder on request. Everything is packed here: a graph capture cannot do it.
        use_fp8_enc = tfcuda::precision_opt_in(ctx, "TF_WHISPER_FP8_ENC", 89);
        if (use_fp8_enc) {
            for (const auto& L : enc_L) {
                tfcuda::prepare_fp8(ctx, n_audio_ctx, 3 * D, D, wptr(L.qkv_w));
                tfcuda::prepare_fp8(ctx, n_audio_ctx, D, D, wptr(L.out_w));
                tfcuda::prepare_fp8(ctx, n_audio_ctx, d_ff, D, wptr(L.fc1_w));
                tfcuda::prepare_fp8(ctx, n_audio_ctx, D, d_ff, wptr(L.fc2_w));
            }
            for (const auto& L : dec_L) tfcuda::prepare_fp8(ctx, n_audio_ctx, 2 * D, D, wptr(L.xa_kv_f16));
        }
        return true;
    }

    // False with g_last_error set if the card has no memory for it. The next call starts again then.
    bool ensure_mel_capacity(int n_samples, int n_frames) {
        Room room;
        if (n_samples > cap_audio) {
            free_dev(d_audio);
            cap_audio = std::max(n_samples, std::max(480000, cap_audio * 2));
            room.card(d_audio, (size_t)cap_audio * 4);
            if (!d_audio) cap_audio = 0;
        }
        if (n_frames > cap_mel_frames) {
            free_dev(d_mel_full);
            cap_mel_frames = std::max(n_frames, std::max(6000, cap_mel_frames * 2));
            last_mel_frames = 0;
            room.card(d_mel_full, (size_t)n_mels * cap_mel_frames * 4);
            if (!d_mel_full) cap_mel_frames = 0;
        }
        return room.made("the sound and its spectrogram");
    }

    // Twiddle `idx` of `n` as pocketfft's sincos_2pibyn computes it: a product of two table entries. Direct calls of
    // cos and sin differ from it in the last bit.
    static void pocketfft_twiddle(int n, int idx, double* out) {
        const double ang = (double)(0.25L * 3.141592653589793238462643383279502884197L / n);
        auto calc = [&](int x, double& r, double& i) {
            x *= 8; // 0 <= x <= 4 * n: the upper half plane
            if (x < 2 * n) {
                if (x < n) { r = std::cos(x * ang); i = std::sin(x * ang); }
                else { r = std::sin((2 * n - x) * ang); i = std::cos((2 * n - x) * ang); }
            } else {
                x -= 2 * n;
                if (x < n) { r = -std::sin(x * ang); i = std::cos(x * ang); }
                else { r = -std::cos((2 * n - x) * ang); i = std::sin((2 * n - x) * ang); }
            }
        };
        int shift = 1;
        while ((1 << shift) * (1 << shift) < (n + 2) / 2) ++shift;
        const int mask = (1 << shift) - 1;
        const bool conj = 2 * idx > n;
        if (conj) idx = n - idx;
        double r1 = 1, i1 = 0, r2 = 1, i2 = 0;
        if (idx & mask) calc(idx & mask, r1, i1);
        if (idx >> shift) calc((idx >> shift) * (mask + 1), r2, i2);
        out[0] = r1 * r2 - i1 * i2;
        out[1] = r1 * i2 + i1 * r2;
        if (conj) out[1] = -out[1];
    }

    static constexpr int kPowerTwiddles = 3 * 49 + 3 * 12 + 4 * 2;

    bool ensure_power_buffers(const float* window) {
        if (ev_power[1]) return true;
        double host[2 * kPowerTwiddles + 200];
        double* w = host;
        const int passes[3][3] = {{4, 1, 100}, {4, 4, 25}, {5, 16, 5}}; // radix, l1, ido
        for (const auto& p : passes)
            for (int j = 1; j < p[0]; ++j)
                for (int i = 1; i <= (p[2] - 1) / 2; ++i, w += 2) pocketfft_twiddle(400, j * p[1] * i, w);
        std::memcpy(w, window, 400 * sizeof(float));
        const size_t part = (size_t)kPowerFrames * 201 * 4;
        bool ok = cudaMalloc(&d_power_const, sizeof(host)) == cudaSuccess
            && tfcuda::upload(ctx, d_power_const, host, sizeof(host)) == cudaSuccess;
        for (int s = 0; s < 2; ++s)
            ok = ok && cudaMalloc(&d_power[s], part) == cudaSuccess && cudaMallocHost(&h_power[s], part) == cudaSuccess
                && cudaEventCreateWithFlags(&ev_power[s], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) free_power_buffers();
        return ok;
    }

    void free_power_buffers() {
        free_dev(d_power_const);
        for (int s = 0; s < 2; ++s) {
            free_dev(d_power[s]);
            free_pin(h_power[s]);
            if (ev_power[s]) cudaEventDestroy(ev_power[s]);
            ev_power[s] = nullptr;
        }
    }

    // |rfft|^2 of the frames of faster-whisper's feature extractor (160 zeros at the end, both ends reflected) in the
    // bits of NumPy, as [frames, 201]. `window` holds the same 400 values in each call.
    int numpy_power(const float* audio, int n_samples, const float* window, float* out) {
        const int n_frames = (n_samples + 160) / 160;
        if (!fn_numpy_power || n_samples <= 200 || !ensure_power_buffers(window)) {
            g_last_error = "numpy_power: no kernel, no memory, or fewer than 201 samples";
            return -1;
        }
        if (!ensure_mel_capacity(n_samples, 1)) return -1;
        cudaMemcpyAsync(d_audio, audio, (size_t)n_samples * 4, cudaMemcpyHostToDevice, ctx.stream);
        const void* tw = d_power_const;
        const void* win = (const double*)d_power_const + 2 * kPowerTwiddles;
        const int parts = (n_frames + kPowerFrames - 1) / kPowerFrames;
        auto frames_in = [&](int p) { return std::min(kPowerFrames, n_frames - p * kPowerFrames); };
        auto start = [&](int p) {
            int first = p * kPowerFrames, s = p & 1;
            void* a[] = { &d_audio, &win, &tw, &d_power[s], &n_samples, &first };
            launch(fn_numpy_power, (uint32_t)frames_in(p), 1, 1, 64, 1, 1, a);
            cudaMemcpyAsync(h_power[s], d_power[s], (size_t)frames_in(p) * 201 * 4, cudaMemcpyDeviceToHost, ctx.stream);
            cudaEventRecord(ev_power[s], ctx.stream);
        };
        start(0);
        cudaError_t ce = cudaSuccess;
        for (int p = 0; p < parts && ce == cudaSuccess; ++p) {
            if (p + 1 < parts) start(p + 1);
            ce = cudaEventSynchronize(ev_power[p & 1]);
            std::memcpy(out + (size_t)p * kPowerFrames * 201, h_power[p & 1], (size_t)frames_in(p) * 201 * 4);
        }
        if (ce == cudaSuccess) ce = tfcuda::synchronize(ctx); // also reports a launch that failed
        if (ce != cudaSuccess) {
            g_last_error = std::string("numpy_power failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        return n_frames;
    }

    int compute_mel(const float* audio, int n_samples, int pad_mode, float* out_mel_host, double* out_ms) {
        auto t0 = std::chrono::steady_clock::now();
        int right_pad = (pad_mode == 0) ? 480000 : 160;
        int n_frames  = (n_samples + right_pad) / 160;
        if (!ensure_mel_capacity(std::max(1, n_samples), std::max(1, n_frames))) return -1;
        if (n_samples > 0) {
            cudaMemcpyAsync(d_audio, audio, (size_t)n_samples * 4, cudaMemcpyHostToDevice, ctx.stream);
        }
        last_mel_frames = n_frames;

        WhMelParams mp { n_samples, right_pad, n_frames, n_mels };
        const void *p_hann = wptr(o_hann), *p_fb = wptr(o_mel_fb);
        const void *p_dc = wptr(o_dft20_cos), *p_ds = wptr(o_dft20_sin);
        const void *p_tc = wptr(o_tw400_cos), *p_ts = wptr(o_tw400_sin);
        void* a_stft[] = { &d_audio, &p_hann, &p_fb, &p_dc, &p_ds, &p_tc, &p_ts, &d_mel_full, &mp };
        launch(fn_mel_stft, (uint32_t)n_frames, 1, 1, 256, 1, 1, a_stft);

        int total_elems = n_mels * n_frames;
        int n_partials = 128;
        void* a_m1[] = { &d_mel_full, &d_mel_pmax, &total_elems };
        launch(fn_mel_max1, (uint32_t)n_partials, 1, 1, 256, 1, 1, a_m1);

        void* a_m2[] = { &d_mel_pmax, &d_mel_gmax, &n_partials };
        launch(fn_mel_max2, 1, 1, 1, 256, 1, 1, a_m2);

        void* a_nm[] = { &d_mel_full, &d_mel_gmax, &total_elems };
        launch(fn_mel_norm, (uint32_t)((total_elems + 255) / 256), 1, 1, 256, 1, 1, a_nm);

        if (out_mel_host) {
            cudaMemcpyAsync(out_mel_host, d_mel_full, (size_t)total_elems * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        cudaError_t ce = tfcuda::synchronize(ctx);
        if (ce != cudaSuccess) {
            g_last_error = std::string("compute_mel sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return n_frames;
    }

    void wh_enc_gemm(const void* dA_f16, const void* dW_f16, void* dC, int M, int N, int K, bool out_f32,
                     float alpha, float beta) {
        if (use_fp8_enc)
            tfcuda::lt_gemm_nt_fp8(ctx, M, N, K, dA_f16, dW_f16, out_f32 ? CUDA_R_32F : CUDA_R_16F, dC, alpha, beta);
        else
            lt.gemm_nt(dA_f16, dW_f16, dC, M, N, K, out_f32, alpha, beta);
    }

    void encode_body(int xkv_q8, bool precompute_xkv = true) {
        int T2 = n_audio_ctx * 2; // 3000
        int T  = n_audio_ctx;     // 1500
        int D4 = D >> 2;

        auto launch_bias_gelu = [&](void* x_ptr, uint64_t b_off, int M_rows, int N_cols) {
            BiasActParams bap { M_rows, N_cols, act_type };
            const void* bp = wptr(b_off);
            void* a[] = { &x_ptr, &bp, &bap };
            if (fn_bias_gelu_vec8 && (N_cols & 7) == 0) {
                launch(fn_bias_gelu_vec8, (uint32_t)(((N_cols >> 3) + 31) / 32), (uint32_t)((M_rows + 7) / 8), 1, 32, 8, 1, a);
            } else {
                launch(fn_bias_gelu, (uint32_t)(((N_cols >> 2) + 31) / 32), (uint32_t)((M_rows + 7) / 8), 1, 32, 8, 1, a);
            }
        };

        // 1. Conv1 GEMM + bias + GELU
        lt.gemm_nt(d_col1, wptr(o_conv1_w), d_conv1_out, T2, D, 3 * n_mels, false, 1.0f, 0.0f);
        launch_bias_gelu(d_conv1_out, o_conv1_b, T2, D);

        // 2. Conv2 im2col + GEMM + bias + GELU + pos_emb -> d_res (FP32)
        {
            Im2ColConv2Params im2 { T2, T, D };
            void* a[] = { &d_conv1_out, &d_col2, &im2 };
            launch(fn_im2col_conv2, (uint32_t)((D4 + 31) / 32), (uint32_t)((T + 7) / 8), 1, 32, 8, 1, a);
        }
        lt.gemm_nt(d_col2, wptr(o_conv2_w), d_conv2_out, T, D, 3 * D, false, 1.0f, 0.0f);
        {
            Conv2EpiParams cep { T, D, act_type };
            const void *cb2 = wptr(o_conv2_b), *pe = wptr(o_enc_pos);
            void* a[] = { &d_conv2_out, &cb2, &pe, &d_res, &cep };
            launch(fn_conv2_epi, (uint32_t)((D4 + 31) / 32), (uint32_t)((T + 7) / 8), 1, 32, 8, 1, a);
        }

        // 3. Encoder Transformer layers (fast FP16 beta=0 out_w & fc2_w + fused FP32 residual+bias+LN!)
        NormParams np { T, D, eps };
        FlashAttnParams fap { T, D, H, Dh, 1.0f / std::sqrt((float)Dh) };
        uint32_t ln_tpg = (D == 384) ? 96u : (D == 512 ? 128u : (D == 768 ? 192u : 256u));
        CUfunction fn_w1 = (D == 384) ? fn_res_delta_ln_w1_384 : (D == 512 ? fn_res_delta_ln_w1_512 : (D == 768 ? fn_res_delta_ln_w1_768 : nullptr));

        auto res_ln = [&](const void* delta, const void* pre_b, uint64_t w, uint64_t b, void* y_out) {
            const void *lw = wptr(w), *lb = wptr(b);
            void* a[] = { &d_res, &delta, &pre_b, &lw, &lb, &y_out, &np };
            if (fn_w1) {
                launch(fn_w1, (uint32_t)((T + 3) / 4), 1, 1, 128, 1, 1, a);
            } else {
                launch(fn_res_delta_ln, (uint32_t)T, 1, 1, ln_tpg, 1, 1, a);
            }
        };

        if (n_enc == 0) {
            res_ln(nullptr, nullptr, o_enc_ln_w, o_enc_ln_b, d_enc_out);
        } else {
            res_ln(nullptr, nullptr, enc_L[0].attn_ln_w, enc_L[0].attn_ln_b, d_xnorm);
            for (int i = 0; i < n_enc; ++i) {
                const auto& L = enc_L[i];
                wh_enc_gemm(d_xnorm, wptr(L.qkv_w), d_enc_ff, T, 3 * D, D, false, 1.0f, 0.0f);
                {
                    const void* qb = wptr(L.qkv_b);
                    void* a[] = { &d_enc_ff, &qb, &d_attn_out, &fap };
                    launch(fn_enc_flash_attn, (uint32_t)((T + 63) / 64), (uint32_t)H, 1, 128, 1, 1, a);
                }
                wh_enc_gemm(d_attn_out, wptr(L.out_w), d_xnorm, T, D, D, false, 1.0f, 0.0f);
                res_ln(d_xnorm, wptr(L.out_b), L.mlp_ln_w, L.mlp_ln_b, d_attn_out);

                wh_enc_gemm(d_attn_out, wptr(L.fc1_w), d_enc_ff, T, d_ff, D, false, 1.0f, 0.0f);
                launch_bias_gelu(d_enc_ff, L.fc1_b, T, d_ff);
                wh_enc_gemm(d_enc_ff, wptr(L.fc2_w), d_attn_out, T, D, d_ff, false, 1.0f, 0.0f);
                bool last = (i + 1 == n_enc);
                res_ln(d_attn_out, wptr(L.fc2_b),
                       last ? o_enc_ln_w : enc_L[i + 1].attn_ln_w,
                       last ? o_enc_ln_b : enc_L[i + 1].attn_ln_b,
                       last ? d_enc_out : d_xnorm);
            }
        }

        if (!precompute_xkv) return;

        // 5. Precompute Cross-KV for all decoder layers ONCE per 30s window!
        EncQkvParams qp { T, D, H, Dh };
        for (int l = 0; l < n_dec; ++l) {
            wh_enc_gemm(d_enc_out, wptr(dec_L[l].xa_kv_f16), d_enc_ff, T, 2 * D, D, false, 1.0f, 0.0f);
            const void* xb = wptr(dec_L[l].xa_kv_b);
            if (xkv_q8 == 0) {
                void* xk = (uint8_t*)d_xK_f16 + (size_t)l * xkv_f16_layer_bytes;
                void* xv = (uint8_t*)d_xV_f16 + (size_t)l * xkv_f16_layer_bytes;
                void* a[] = { &d_enc_ff, &xb, &xk, &xv, &qp };
                launch(fn_xkv_split_f16, (uint32_t)(((Dh >> 2) + 15) / 16), (uint32_t)((T + 7) / 8), (uint32_t)H, 16, 8, 1, a);
            } else {
                void* xkq = (uint8_t*)d_xK_q8 + (size_t)l * xkv_q8_layer_bytes;
                void* xks = (uint8_t*)d_xK_s8 + (size_t)l * xkv_s8_layer_bytes;
                void* xvq = (uint8_t*)d_xV_q8 + (size_t)l * xkv_q8_layer_bytes;
                void* xvs = (uint8_t*)d_xV_s8 + (size_t)l * xkv_s8_layer_bytes;
                void* a[] = { &d_enc_ff, &xb, &xkq, &xks, &xvq, &xvs, &qp };
                launch(fn_xkv_split_q8, (uint32_t)T, (uint32_t)H, 1, 64, 1, 1, a);
            }
        }
    }

    int encode_device(
        const void* mel_ptr, int mel_is_f16,
        void* out_enc_ptr, int out_is_f16,
        int precompute_xkv, int xkv_q8,
        cudaStream_t caller, double* out_ms)
    {
        auto t0 = std::chrono::steady_clock::now();
        int T2 = n_audio_ctx * 2;
        int T  = n_audio_ctx;
        int xq = xkv_q8 ? 1 : 0;
        int gidx = precompute_xkv ? xq : 2;
        size_t mel_elem = mel_is_f16 ? 2u : 4u;
        size_t mel_bytes = (size_t)n_mels * (size_t)T2 * mel_elem;
        std::string verr;
        tfcuda::DeviceSpan mel_sp;
        if (!tfcuda::make_device_span((uintptr_t)mel_ptr, mel_bytes, mel_elem, (uintptr_t)caller, ctx.device_id, mel_sp, verr)) {
            g_last_error = verr; return -1;
        }
        tfcuda::DeviceSpan out_sp;
        size_t out_elem = out_is_f16 ? 2u : 4u;
        size_t out_bytes = (size_t)T * (size_t)D * out_elem;
        if (out_enc_ptr && !tfcuda::make_device_span((uintptr_t)out_enc_ptr, out_bytes, out_elem, (uintptr_t)caller, ctx.device_id, out_sp, verr)) {
            g_last_error = verr; return -1;
        }
        if (!ev_enc_caller && cudaEventCreateWithFlags(&ev_enc_caller, cudaEventDisableTiming) != cudaSuccess) {
            g_last_error = "cudaEventCreate(ev_enc_caller) failed"; return -1;
        }
        if (!ev_enc_done && cudaEventCreateWithFlags(&ev_enc_done, cudaEventDisableTiming) != cudaSuccess) {
            g_last_error = "cudaEventCreate(ev_enc_done) failed"; return -1;
        }
        GraphSlot& slot = enc_graphs[gidx];
        bool graphed = (slot.exec != nullptr);
        cudaStream_t saved_stream = ctx.stream;
        cudaStream_t run_stream = graphed ? caller : ctx.stream;
        if (last_enc_stream != nullptr && last_enc_stream != run_stream) {
            if (cudaEventRecord(ev_enc_done, last_enc_stream) != cudaSuccess ||
                cudaStreamWaitEvent(run_stream, ev_enc_done, 0) != cudaSuccess) {
                g_last_error = "whisper cross-stream ordering failed"; return -1;
            }
        }
        if (!graphed && caller != ctx.stream) {
            if (cudaEventRecord(ev_enc_caller, caller) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_enc_caller, 0) != cudaSuccess) {
                g_last_error = "whisper stream ordering failed"; return -1;
            }
        }
        ctx.stream = run_stream;
        Im2ColMelParams im1 { n_mels, T2, 0, T2 };
        const void* mel_src = mel_sp.ptr;
        {
            void* a[] = { &mel_src, &d_col1, &im1 };
            launch(mel_is_f16 ? fn_im2col_mel_f16 : fn_im2col_mel,
                   (uint32_t)((n_mels + 15) / 16), (uint32_t)((T2 + 15) / 16), 1, 16, 16, 1, a);
        }
        if (graphed) {
            tfcuda::launch_graph(ctx, slot.exec);
        } else if (slot.failed) {
            encode_body(xq, precompute_xkv != 0);
        } else if (slot.seen == 0) {
            encode_body(xq, precompute_xkv != 0);
            tfcuda::flush_autotune_cache(ctx);
            slot.seen = 1;
        } else {
            cudaGraph_t g = nullptr;
            tfcuda::CaptureAbortOnExit cap_abort(ctx);
            cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                encode_body(xq, precompute_xkv != 0);
                ce = tfcuda::end_capture(ctx, &g);
            }
            if (ce == cudaSuccess && g) {
                cudaGraphInstantiate(&slot.exec, g, 0);
                cudaGraphDestroy(g);
            }
            if (slot.exec) {
                tfcuda::launch_graph(ctx, slot.exec);
            } else {
                slot.failed = true;
                encode_body(xq, precompute_xkv != 0);
            }
        }
        if (out_enc_ptr) {
            void* dst_out = out_sp.ptr;
            if (out_is_f16) {
                if (cudaMemcpyAsync(dst_out, d_enc_out, out_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                    ctx.stream = saved_stream;
                    g_last_error = "whisper encode_device D2D copy failed"; return -1;
                }
            } else {
                int n_elems = T * D;
                void* ca[] = { &d_enc_out, &dst_out, &n_elems };
                launch(fn_cast_f32, (uint32_t)(((n_elems + 3) / 4 + 255) / 256), 1, 1, 256, 1, 1, ca);
            }
        }
        ctx.stream = saved_stream;
        last_enc_stream = run_stream;
        if (!graphed && caller != ctx.stream) {
            if (cudaEventRecord(ev_enc_done, ctx.stream) != cudaSuccess ||
                cudaStreamWaitEvent(caller, ev_enc_done, 0) != cudaSuccess) {
                g_last_error = "whisper stream handback failed"; return -1;
            }
        }
        if (ctx.call_error != cudaSuccess) {
            g_last_error = std::string("encode_device failed: ") + cudaGetErrorString(ctx.call_error);
            ctx.call_error = cudaSuccess;
            return -1;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return T;
    }

    int encode_window(
        const float* mel_3000, int seek, int valid_len,
        int use_cuda_graph, int xkv_q8,
        float* out_enc_host, double* out_ms)
    {
        auto t0 = std::chrono::steady_clock::now();
        int T2 = n_audio_ctx * 2;
        int T  = n_audio_ctx;
        int xq = xkv_q8 ? 1 : 0;
        if (last_enc_stream != nullptr && last_enc_stream != ctx.stream && ev_enc_done != nullptr) {
            cudaEventRecord(ev_enc_done, last_enc_stream);
            cudaStreamWaitEvent(ctx.stream, ev_enc_done, 0);
        }
        last_enc_stream = ctx.stream;

        void* mel_src = d_mel_full;
        Im2ColMelParams im1 {};
        if (mel_3000) {
            cudaMemcpyAsync(d_mel_ext, mel_3000, (size_t)n_mels * T2 * 4, cudaMemcpyHostToDevice, ctx.stream);
            mel_src = d_mel_ext;
            im1 = { n_mels, T2, 0, T2 };
        } else {
            int vlen = (valid_len > 0) ? std::min(valid_len, T2) : std::min(T2, std::max(0, last_mel_frames - seek));
            im1 = { n_mels, last_mel_frames, seek, vlen };
        }
        {
            void* a[] = { &mel_src, &d_col1, &im1 };
            launch(fn_im2col_mel, (uint32_t)((n_mels + 15) / 16), (uint32_t)((T2 + 15) / 16), 1, 16, 16, 1, a);
        }

        if (use_cuda_graph != 0) {
            GraphSlot& slot = enc_graphs[xq];
            if (slot.exec) {
                tfcuda::launch_graph(ctx, slot.exec);
            } else if (slot.seen == 0) {
                encode_body(xq);
                slot.seen = 1;
            } else {
                cudaGraph_t g = nullptr;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    encode_body(xq);
                    ce = tfcuda::end_capture(ctx, &g);
                }
                if (ce == cudaSuccess && g) {
                    cudaGraphInstantiate(&slot.exec, g, 0);
                    cudaGraphDestroy(g);
                }
                if (slot.exec) tfcuda::launch_graph(ctx, slot.exec);
                else encode_body(xq);
            }
        } else {
            encode_body(xq);
        }

        std::vector<uint16_t> h_enc16;
        if (out_enc_host) {
            h_enc16.resize((size_t)T * D);
            cudaMemcpyAsync(h_enc16.data(), d_enc_out, (size_t)T * D * 2, cudaMemcpyDeviceToHost, ctx.stream);
        }
        cudaError_t ce = tfcuda::synchronize(ctx);
        if (ce != cudaSuccess) {
            g_last_error = std::string("encode_window sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        if (out_enc_host) {
            for (size_t i = 0; i < (size_t)T * D; ++i) out_enc_host[i] = fp16_bits_to_f32(h_enc16[i]);
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return T;
    }

    // The output of the last encode, FP16 [n_audio_ctx, D]. Only the encoder writes this buffer.
    int read_encoding(void* out) {
        cudaError_t ce = cudaMemcpyAsync(out, d_enc_out, (size_t)n_audio_ctx * D * 2, cudaMemcpyDeviceToHost, ctx.stream);
        const cudaError_t waited = tfcuda::synchronize(ctx);
        if (ce == cudaSuccess) ce = waited;
        if (ce != cudaSuccess) { g_last_error = std::string("read_encoding failed: ") + cudaGetErrorString(ce); return -1; }
        return 0;
    }

    // The FP16 matrices of the decoder
    std::vector<tfcuda::Bf12Spec> decoder_matrices() const {
        std::vector<tfcuda::Bf12Spec> m { { o_tok_f16, vocab, D } };
        for (const auto& L : dec_L) {
            m.push_back({ L.sa_qkv_f16, 3 * D, D });
            m.push_back({ L.sa_out_f16, D,     D });
            m.push_back({ L.xa_q_f16,   D,     D });
            m.push_back({ L.xa_out_f16, D,     D });
            m.push_back({ L.fc1_f16,    d_ff,  D });
            m.push_back({ L.fc2_f16,    D,     d_ff });
        }
        return m;
    }

    // Lays them out for tf_dec_project_f16, or back in rows, in place
    // The largest decoder matrix but the embeddings: an MLP matrix, or the joined q, k and v
    size_t plain_bytes() const { return (size_t)std::max(d_ff, 3 * D) * D * 2; }

    bool retile_decoder(bool to_tiles) {
        for (const auto& m : decoder_matrices()) {
            cudaError_t err = tfcuda::retile_in_place(ctx, fn_retile, weights.ptr_at(m.src_off), d_tok_tail, m.N, m.K, to_tiles, d_plain, plain_bytes());
            if (err != cudaSuccess) {
                g_last_error = std::string("Could not lay out the decoder weights: ") + cudaGetErrorString(err);
                return false;
            }
        }
        return true;
    }

    // One of them in rows, until the next call
    const void* in_rows(uint64_t w_f16, int N, int K) {
        tfcuda::copy_tiles(ctx, fn_retile, wptr(w_f16), d_plain, d_tok_tail, N, K, 0);
        return d_plain;
    }

    // False once the weights are left in the wrong layout, now and for every later call
    bool ensure_bf12_packed() {
        if (bf12_pool.ready) return in_tiles;
        const auto specs = decoder_matrices();
        for (size_t i = 0; i < specs.size(); ++i) bf12_index[specs[i].src_off] = i;
        in_tiles = retile_decoder(false);
        if (!in_tiles || !bf12_pool.build(ctx, fn_pack_bf12, weights, specs)) {
            bf12_index.clear();
            bf12_pool.ready = true;
        }
        in_tiles = in_tiles && retile_decoder(true);
        return in_tiles;
    }

    // Whether a product with these weights runs on the FP16 kernel
    bool runs_fp16(int qmode, uint64_t w_f16) const {
        if (qmode != 0) return qmode == 2;
        auto it = bf12_index.find(w_f16);
        return it == bf12_index.end() || it->second >= bf12_pool.mats.size() || !bf12_pool.mats[it->second].valid;
    }

    // y = W x for M rows of x. qmode: 0 = BF12 (with FP16 fallback), 1 = Q8_g32 (zero-I2F), 2 = Raw FP16
    // `norm`: the LayerNorm of x_ptr that comes before the product.
    struct Norm { uint64_t w, b; };
    void launch_dec_gemv(
        int qmode, bool has_bias,
        void* x_ptr,
        uint64_t w_f16, uint64_t w_q8, uint64_t w_s8, uint64_t bias_off,
        void* y_ptr, void* sk_ptr, void* sv_ptr,
        int N, int K, int M, int is_prefill, int epi, const Norm* norm = nullptr)
    {
        const bool fp16 = runs_fp16(qmode, w_f16);
        if (norm) {
            DecNormParams np { D, M, norm_type, is_prefill, eps, M / windows };
            const void *lw = wptr(norm->w), *lb = wptr(norm->b);
            void* a[] = { &d_state, &x_ptr, &lw, &lb, &d_dec_norm, &np };
            launch(fn_dec_norm, (uint32_t)M, 1, 1, 128, 1, 1, a);
            x_ptr = d_dec_norm;
        }
        DecGemvParams gp { N, K, M, is_prefill, epi, D, H, Dh, kMaxDecCtx, 0, M / windows };
        if (fp16) {
            const void *wf = wptr(w_f16), *bptr = has_bias ? wptr(bias_off) : nullptr;
            void* args[] = { &d_state, &x_ptr, &wf, &d_tok_tail, &bptr, &y_ptr, &sk_ptr, &sv_ptr, (void*)&gp };
            if (windows > 1) {
                const int warps = K / (16 * (D / 64)); // 4 or 16
                launch(fn_project_windows[warps == 16], (uint32_t)((M + 39) / 40), (uint32_t)((N + 15) / 16), 1, (uint32_t)(32 * warps), 1, 1, args);
                return;
            }
            launch(fn_project_f16, (uint32_t)((N + 15) / 16), (uint32_t)((M + 7) / 8), 1, (uint32_t)(32 * (K / (16 * (D / 64)))), 1, 1, args);
            return;
        }
        const int cap_idx = cap_idx_for(std::min(M, 8)), cap = cap_val_for(cap_idx);
        for (; gp.b_off < M; gp.b_off += cap) launch_quantized_gemv(cap_idx, qmode, has_bias, x_ptr, w_f16, w_q8, w_s8, bias_off, y_ptr, sk_ptr, sv_ptr, gp);
    }

    void launch_quantized_gemv(
        int cap_idx, int qmode, bool has_bias,
        void* x_ptr,
        uint64_t w_f16, uint64_t w_q8, uint64_t w_s8, uint64_t bias_off,
        void* y_ptr, void* sk_ptr, void* sv_ptr, const DecGemvParams& gp)
    {
        const int N = gp.N;
        if (qmode == 0) {
            const auto& bm = bf12_pool.mats[bf12_index.at(w_f16)];
            DecBf12Params bp { gp, bm.n_esc, 0 };
            const void* wh = bf12_pool.d_hi8 + bm.hi8_off;
            const void* wl = bf12_pool.d_lo4 + bm.lo4_off;
            const void* ep = bf12_pool.d_esc_ptr + bm.esc_ptr_off;
            const void* ec = bf12_pool.d_esc_col + bm.esc_col_off;
            const void* ev = bf12_pool.d_esc_val + bm.esc_val_off;
            if (!has_bias) {
                uint32_t n_blk = (uint32_t)((N + 7) / 8);
                void* args[] = { &d_state, &x_ptr, &wh, &wl, &ep, &ec, &ev, &y_ptr, &bp };
                launch(fn_gemv_bf12_lm[cap_idx], n_blk, 1, 1, 128, 1, 1, args);
            } else {
                uint32_t n_blk = (uint32_t)((N + 3) / 4);
                const void* bptr = wptr(bias_off);
                void* args[] = { &d_state, &x_ptr, &wh, &wl, &ep, &ec, &ev, &bptr, &y_ptr, &sk_ptr, &sv_ptr, &bp };
                launch(fn_gemv_bf12[cap_idx][has_bias ? 1 : 0], n_blk, 1, 1, 128, 1, 1, args);
            }
            return;
        }
        const void *wq = wptr(w_q8), *ws = wptr(w_s8);
        if (!has_bias) {
            uint32_t n_blk = (uint32_t)((N + 7) / 8);
            void* args[] = { &d_state, &x_ptr, &wq, &ws, &y_ptr, (void*)&gp };
            launch(fn_gemv_q8_lm[cap_idx], n_blk, 1, 1, 128, 1, 1, args);
        } else {
            uint32_t n_blk = (uint32_t)((N + 3) / 4);
            const void* bptr = wptr(bias_off);
            void* args[] = { &d_state, &x_ptr, &wq, &ws, &bptr, &y_ptr, &sk_ptr, &sv_ptr, (void*)&gp };
            launch(fn_gemv_q8[cap_idx][has_bias ? 1 : 0], n_blk, 1, 1, 128, 1, 1, args);
        }
    }

    // Cross-attention of d_dec_q over the encoder output of one layer, into d_dec_attn
    void encode_cross_attention(size_t l, int cap_idx, int n_chunks, int M, int xkv_q8, const CrossAttnParams& xap) {
        if (!xkv_q8) {
            void *xk = (uint8_t*)d_xK_f16 + l * xkv_f16_layer_bytes, *xv = (uint8_t*)d_xV_f16 + l * xkv_f16_layer_bytes;
            void* a[] = { &d_state, &d_dec_q, &xk, &xv, &d_xattn_part, &d_xattn_arrivals, &d_dec_attn, (void*)&xap };
            launch(fn_xattn_f16[cap_idx], (uint32_t)kXAttnSplit, (uint32_t)H, (uint32_t)n_chunks, (uint32_t)xattn_threads, 1, 1, a);
            return;
        }
        void *xk = (uint8_t*)d_xK_q8 + l * xkv_q8_layer_bytes, *xks = (uint8_t*)d_xK_s8 + l * xkv_s8_layer_bytes;
        void *xv = (uint8_t*)d_xV_q8 + l * xkv_q8_layer_bytes, *xvs = (uint8_t*)d_xV_s8 + l * xkv_s8_layer_bytes;
        void* a1[] = { &d_state, &d_dec_q, &xk, &xks, &xv, &xvs, &d_xattn_part, (void*)&xap };
        launch(fn_xattn_split[cap_idx], (uint32_t)kXAttnSplit, (uint32_t)H, (uint32_t)n_chunks, 256, 1, 1, a1);
        void* a2[] = { &d_state, &d_xattn_part, &d_dec_attn, (void*)&xap };
        launch(fn_dec_xattn_reduce, (uint32_t)H, (uint32_t)M, 1, 64, 1, 1, a2);
    }

    // Leaves the last layer's output, before the decoder's final norm, in d_dec_res.
    void encode_decoder_forward(int M, int is_prefill, int dec_qmode, int xkv_q8) {
        const int beams = M / windows;
        int cap_idx = cap_idx_for(is_prefill ? std::min(M, 8) : beams);
        int cap_b   = cap_val_for(cap_idx);
        int n_chunks = is_prefill ? ((M + cap_b - 1) / cap_b) : windows;
        int act_epi = (act_type == 0) ? 2 : (act_type == 1 ? 3 : 4);
        float attn_scale = 1.0f / std::sqrt((float)Dh);

        {
            DecEmbedParams ep { D, M, 0, is_prefill, vocab, beams };
            const void *te = wptr(o_tok_f16), *pe = wptr(o_dec_pos);
            void* a[] = { &d_state, &d_prompt, &te, &d_tok_tail, &pe, &d_dec_res, &ep };
            launch(fn_dec_embed, (uint32_t)((D + 63) / 64), (uint32_t)M, 1, 64, 1, 1, a);
        }

        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, is_prefill, M, attn_scale, beams };
        CrossAttnParams xap { D, H, Dh, n_audio_ctx, is_prefill, M, attn_scale, beams, (int)(window_bytes() / 2) };

        for (int l = 0; l < n_dec; ++l) {
            const auto& L = dec_L[l];
            void* sk = (uint8_t*)d_self_K + (size_t)l * self_kv_layer_bytes;
            void* sv = (uint8_t*)d_self_V + (size_t)l * self_kv_layer_bytes;

            // --- Self-Attention ---
            const Norm sa_norm { L.sa_ln_w, L.sa_ln_b };
            launch_dec_gemv(dec_qmode, true,
                d_dec_res, L.sa_qkv_f16, L.sa_qkv_q8, L.sa_qkv_s8, L.sa_qkv_b,
                d_dec_q, sk, sv, 3 * D, D, M, is_prefill, 5, &sa_norm);
            {
                void* a[] = { &d_state, &d_dec_q, &sk, &sv, &d_dec_attn, &sap };
                launch(fn_dec_self_attn, (uint32_t)H, (uint32_t)M, 1, 256, 1, 1, a);
            }
            launch_dec_gemv(dec_qmode, true,
                d_dec_attn, L.sa_out_f16, L.sa_out_q8, L.sa_out_s8, L.sa_out_b,
                d_dec_res, sk, sv, D, D, M, is_prefill, 1);

            // --- Cross-Attention ---
            const Norm xa_norm { L.xa_ln_w, L.xa_ln_b };
            launch_dec_gemv(dec_qmode, true,
                d_dec_res, L.xa_q_f16, L.xa_q_q8, L.xa_q_s8, L.xa_q_b,
                d_dec_q, sk, sv, D, D, M, is_prefill, 0, &xa_norm);
            encode_cross_attention(l, cap_idx, n_chunks, M, xkv_q8, xap);
            launch_dec_gemv(dec_qmode, true,
                d_dec_attn, L.xa_out_f16, L.xa_out_q8, L.xa_out_s8, L.xa_out_b,
                d_dec_res, sk, sv, D, D, M, is_prefill, 1);

            // --- MLP ---
            const Norm mlp_norm { L.mlp_ln_w, L.mlp_ln_b };
            launch_dec_gemv(dec_qmode, true,
                d_dec_res, L.fc1_f16, L.fc1_q8, L.fc1_s8, L.fc1_b,
                d_dec_ff, sk, sv, d_ff, D, M, is_prefill, act_epi, &mlp_norm);
            launch_dec_gemv(dec_qmode, true,
                d_dec_ff, L.fc2_f16, L.fc2_q8, L.fc2_s8, L.fc2_b,
                d_dec_res, sk, sv, D, d_ff, M, is_prefill, 1);
        }
    }

    // Fast cuBLASLt batched prefill for long prompts (prompt_len >= 12)
    void encode_decoder_prefill_lt(int L, int xkv_q8) {
        int cap_idx = cap_idx_for(std::min(L, 8));
        int cap_b   = cap_val_for(cap_idx);
        int n_chunks = (L + cap_b - 1) / cap_b;
        float attn_scale = 1.0f / std::sqrt((float)Dh);
        int D4 = D >> 2;
        int dff4 = d_ff >> 2;

        {
            DecEmbedParams ep { D, L, 0, 1, vocab, L };
            const void *te = wptr(o_tok_f16), *pe = wptr(o_dec_pos);
            void* a[] = { &d_state, &d_prompt, &te, &d_tok_tail, &pe, &d_dec_res, &ep };
            launch(fn_dec_embed, (uint32_t)((D + 63) / 64), (uint32_t)L, 1, 64, 1, 1, a);
        }

        NormParams lnp { L, D, eps };
        PrefillQkvParams pqp { L, D, H, Dh, kMaxDecCtx };
        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, 1, L, attn_scale, L };
        CrossAttnParams xap { D, H, Dh, n_audio_ctx, 1, L, attn_scale, L, 0 };
        AddBiasParams abp { L, D };
        BiasActParams bap_ff { L, d_ff, act_type };
        int count = L * D;
        auto attention_as_fp16 = [&] {
            void* a[] = { &d_dec_attn, &d_attn_out, &count };
            launch(fn_cast_f16, (uint32_t)((count / 4 + 255) / 256), 1, 1, 256, 1, 1, a);
        };

        for (int l = 0; l < n_dec; ++l) {
            const auto& lay = dec_L[l];
            void* sk = (uint8_t*)d_self_K + (size_t)l * self_kv_layer_bytes;
            void* sv = (uint8_t*)d_self_V + (size_t)l * self_kv_layer_bytes;

            // Self-Attention
            {
                const void *lw = wptr(lay.sa_ln_w), *lb = wptr(lay.sa_ln_b);
                void* a[] = { &d_dec_res, &lw, &lb, &d_xnorm, &lnp };
                launch(fn_ln_f16, (uint32_t)L, 1, 1, 128, 1, 1, a);
            }
            lt.gemm_nt(d_xnorm, in_rows(lay.sa_qkv_f16, 3 * D, D), d_enc_ff, L, 3 * D, D, false, 1.0f, 0.0f);
            {
                const void* qb = wptr(lay.sa_qkv_b);
                void* a[] = { &d_enc_ff, &qb, &d_dec_q, &sk, &sv, &pqp };
                launch(fn_prefill_qkv_split, (uint32_t)((D + 31) / 32), (uint32_t)((L + 7) / 8), 1, 32, 8, 1, a);
            }
            {
                void* a[] = { &d_state, &d_dec_q, &sk, &sv, &d_dec_attn, &sap };
                launch(fn_dec_self_attn, (uint32_t)H, (uint32_t)L, 1, 256, 1, 1, a);
            }
            attention_as_fp16();
            lt.gemm_nt(d_attn_out, in_rows(lay.sa_out_f16, D, D), d_dec_res, L, D, D, true, 1.0f, 1.0f);
            {
                const void* ob = wptr(lay.sa_out_b);
                void* a[] = { &d_dec_res, &ob, &abp };
                launch(fn_add_bias_f32, (uint32_t)((D4 + 31) / 32), (uint32_t)((L + 7) / 8), 1, 32, 8, 1, a);
            }

            // Cross-Attention
            {
                const void *lw = wptr(lay.xa_ln_w), *lb = wptr(lay.xa_ln_b);
                void* a[] = { &d_dec_res, &lw, &lb, &d_xnorm, &lnp };
                launch(fn_ln_f16, (uint32_t)L, 1, 1, 128, 1, 1, a);
            }
            lt.gemm_nt(d_xnorm, in_rows(lay.xa_q_f16, D, D), d_attn_out, L, D, D, false, 1.0f, 0.0f);
            {
                const void* xqb = wptr(lay.xa_q_b);
                void* a[] = { &d_attn_out, &xqb, &d_dec_q, &abp };
                launch(fn_f16_bias_to_f32, (uint32_t)((D4 + 31) / 32), (uint32_t)((L + 7) / 8), 1, 32, 8, 1, a);
            }
            encode_cross_attention(l, cap_idx, n_chunks, L, xkv_q8, xap);
            attention_as_fp16();
            lt.gemm_nt(d_attn_out, in_rows(lay.xa_out_f16, D, D), d_dec_res, L, D, D, true, 1.0f, 1.0f);
            {
                const void* xob = wptr(lay.xa_out_b);
                void* a[] = { &d_dec_res, &xob, &abp };
                launch(fn_add_bias_f32, (uint32_t)((D4 + 31) / 32), (uint32_t)((L + 7) / 8), 1, 32, 8, 1, a);
            }

            // MLP
            {
                const void *lw = wptr(lay.mlp_ln_w), *lb = wptr(lay.mlp_ln_b);
                void* a[] = { &d_dec_res, &lw, &lb, &d_xnorm, &lnp };
                launch(fn_ln_f16, (uint32_t)L, 1, 1, 128, 1, 1, a);
            }
            lt.gemm_nt(d_xnorm, in_rows(lay.fc1_f16, d_ff, D), d_enc_ff, L, d_ff, D, false, 1.0f, 0.0f);
            {
                const void* fb1 = wptr(lay.fc1_b);
                void* a[] = { &d_enc_ff, &fb1, &bap_ff };
                launch(fn_bias_gelu, (uint32_t)((dff4 + 31) / 32), (uint32_t)((L + 7) / 8), 1, 32, 8, 1, a);
            }
            lt.gemm_nt(d_enc_ff, in_rows(lay.fc2_f16, D, d_ff), d_dec_res, L, D, d_ff, true, 1.0f, 1.0f);
            {
                const void* fb2 = wptr(lay.fc2_b);
                void* a[] = { &d_dec_res, &fb2, &abp };
                launch(fn_add_bias_f32, (uint32_t)((D4 + 31) / 32), (uint32_t)((L + 7) / 8), 1, 32, 8, 1, a);
            }
        }
    }

    // The keys, or the values, that the encoder leaves for one window
    size_t window_bytes() const { return (size_t)n_dec * xkv_f16_layer_bytes; }

    // Logits of M rows of the last layer's output: the decoder's final norm and the tied head
    void encode_head(int qmode, void* rows, void* logits, int M, int is_prefill) {
        const Norm norm { o_dec_ln_w, o_dec_ln_b };
        launch_dec_gemv(qmode, false, rows, o_tok_f16, o_tok_q8, o_tok_s8, 0,
            logits, d_self_K, d_self_V, vocab, D, M, is_prefill, 0, &norm);
    }

    void encode_decode_steps(int steps, int beam_size, int dec_qmode, int logits_qmode, int xkv_q8) {
        FilterParams fp { vocab, beam_size };
        const int rows = windows * beam_size;
        for (int k = 0; k < steps; ++k) {
            encode_decoder_forward(rows, 0, dec_qmode, xkv_q8);
            encode_head(logits_qmode, d_dec_res, d_logits, rows, 0);
            {
                void* a1[] = { &d_state, &d_logits, &d_sup_mask, &d_cand_lp, &d_cand_tok, &fp };
                launch(fn_filter_topk, (uint32_t)rows, 1, 1, 512, 1, 1, a1);
                void* a2[] = { &d_state, &d_cand_lp, &d_cand_tok };
                launch(fn_beam_commit, (uint32_t)windows, 1, 1, 128, 1, 1, a2);
            }
        }
    }

    // What the caller asked for, the same for every window of a call
    struct Search {
        int no_speech_id, beam_size, target, openai, cap_steps, eot_id, no_ts_id, ts_begin_id, blank_tok_id;
        int use_ts_rules, suppress_blank, max_init_ts, dec_qmode, logits_qmode, xkv_q8;
        float length_penalty;
    };

    void start_state(DecState* st, const Search& q, int prompt_len) const {
        std::memset(st, 0, sizeof(DecState));
        st->pos             = prompt_len - 1;
        st->max_steps       = q.cap_steps;
        st->prompt_len      = prompt_len;
        st->beam_size       = q.beam_size;
        st->active_beams    = 1;
        st->eot_ranks       = q.openai ? kMaxBeams * 16 : q.beam_size;
        st->target_finished = q.target;
        st->length_penalty  = q.length_penalty;
        st->eot_id          = q.eot_id;
        st->no_ts_id        = q.no_ts_id;
        st->ts_begin_id     = q.ts_begin_id;
        st->blank_tok_id    = q.blank_tok_id;
        st->use_ts_rules    = q.use_ts_rules;
        st->suppress_blank  = q.suppress_blank;
        st->max_init_ts     = q.max_init_ts;
        st->enc_len         = n_audio_ctx;
        for (int b = 1; b < kMaxBeams; ++b) st->beam_score[b] = -1e30f;
    }

    // The prompt of one window and its first token. Everything the kernels need is on the stream already.
    void encode_first_step(const Search& q, int prompt_len, int sot_index, float* out_first_logits_host) {
        if (prompt_len >= 12 && norm_type == 0) {
            encode_decoder_prefill_lt(prompt_len, q.xkv_q8);
        } else {
            encode_decoder_forward(prompt_len, 1, q.dec_qmode, q.xkv_q8);
        }
        void* last_row = (uint8_t*)d_dec_res + (size_t)(prompt_len - 1) * D * 4;
        encode_head(q.logits_qmode, last_row, d_logits, 1, 1);
        if (q.no_speech_id >= 0 && q.no_speech_id < vocab) {
            int sidx = std::clamp(sot_index, 0, prompt_len - 1);
            void* sot_src = d_logits;
            if (sidx != prompt_len - 1) {
                void* sot_row = (uint8_t*)d_dec_res + (size_t)sidx * D * 4;
                encode_head(q.logits_qmode, sot_row, d_sot_logits, 1, 1);
                sot_src = d_sot_logits;
            }
            SotProbParams spp { vocab, q.no_speech_id };
            void* a[] = { &sot_src, &d_no_speech, &spp };
            launch(fn_sot_prob, 1, 1, 1, 256, 1, 1, a);
        }
        if (out_first_logits_host) {
            cudaMemcpyAsync(out_first_logits_host, d_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, ctx.stream);
        }
        FilterParams fp { vocab, 1 };
        void* a1[] = { &d_state, &d_logits, &d_sup_mask, &d_cand_lp, &d_cand_tok, &fp };
        launch(fn_filter_topk, 1, 1, 1, 512, 1, 1, a1);
        void* a2[] = { &d_state, &d_cand_lp, &d_cand_tok };
        launch(fn_beam_commit, 1, 1, 1, 128, 1, 1, a2);
    }

    // One graph of K_batch steps, captured the first time
    void launch_steps(const Search& q, int K_batch) {
        GraphSlot& dslot = dec_graphs[DecGraphKey { q.beam_size, q.dec_qmode, q.logits_qmode, q.xkv_q8 ? 1 : 0, K_batch, windows }];
        if (!dslot.exec) {
            cudaGraph_t g = nullptr;
            tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
            cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                encode_decode_steps(K_batch, q.beam_size, q.dec_qmode, q.logits_qmode, q.xkv_q8);
                ce = tfcuda::end_capture(ctx, &g);
            }
            if (ce == cudaSuccess && g) {
                cudaGraphInstantiate(&dslot.exec, g, 0);
                cudaGraphDestroy(g);
            }
        }
        if (dslot.exec) tfcuda::launch_graph(ctx, dslot.exec);
        else encode_decode_steps(K_batch, q.beam_size, q.dec_qmode, q.logits_qmode, q.xkv_q8);
    }

    // The best text of a finished search
    int best_text(DecState* st, const Search& q, int* out_tokens, int max_out_tokens, float* out_cum_logprob, float* out_norm_score) const {
        if (q.beam_size > 1) st->best_fin_idx = tfwhisper::rank_beams(*st, q.openai);
        int best_f = std::clamp(st->best_fin_idx, 0, std::max(0, st->n_finished - 1));
        int out_len = std::min(st->fin_len[best_f], max_out_tokens);
        for (int i = 0; i < out_len; ++i) out_tokens[i] = st->fin_tokens[best_f][i];
        if (out_cum_logprob) *out_cum_logprob = st->fin_cum_lp[best_f];
        if (out_norm_score)  *out_norm_score  = st->fin_score[best_f];
        return out_len;
    }

    int detect_language(
        int sot_id, const int* lang_ids, int n_langs,
        int dec_qmode, int logits_qmode, int xkv_q8,
        float* out_lang_probs, float* out_sot_logits_host)
    {
        if ((dec_qmode == 0 || logits_qmode == 0) && !ensure_bf12_packed()) return -1;
        ((int*)h_prompt_pin)[0] = sot_id;
        cudaMemcpyAsync(d_prompt, h_prompt_pin, 4, cudaMemcpyHostToDevice, ctx.stream);

        encode_decoder_forward(1, 1, dec_qmode, xkv_q8);
        encode_head(logits_qmode, d_dec_res, d_sot_logits, 1, 1);

        std::vector<float> logits(vocab);
        cudaMemcpyAsync(logits.data(), d_sot_logits, (size_t)vocab * 4, cudaMemcpyDeviceToHost, ctx.stream);
        if (cudaError_t ce = tfcuda::synchronize(ctx)) {
            g_last_error = std::string("detect_language sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }

        if (out_sot_logits_host) std::memcpy(out_sot_logits_host, logits.data(), (size_t)vocab * 4);
        if (lang_ids && n_langs > 0 && out_lang_probs) {
            float mx = -INFINITY;
            for (int i = 0; i < n_langs; ++i) mx = std::max(mx, logits[lang_ids[i]]);
            double sum = 0.0;
            for (int i = 0; i < n_langs; ++i) {
                out_lang_probs[i] = std::exp(logits[lang_ids[i]] - mx);
                sum += out_lang_probs[i];
            }
            for (int i = 0; i < n_langs; ++i) out_lang_probs[i] = (float)(out_lang_probs[i] / sum);
        }
        return n_langs;
    }

    int decode_ex(
        const int* prompt_tokens, int prompt_len, int sot_index, int no_speech_id,
        const uint8_t* suppress_mask,
        int beam_size, float patience, int openai_candidates, float length_penalty, int max_new_tokens,
        int eot_id, int no_ts_id, int ts_begin_id, int blank_tok_id,
        int use_ts_rules, int suppress_blank, int max_init_ts,
        int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
        int* out_tokens, int max_out_tokens,
        float* out_cum_logprob, float* out_norm_score, float* out_no_speech_prob,
        float* out_first_logits_host,
        double* out_ms_dec)
    {
        if ((dec_qmode == 0 || logits_qmode == 0) && !ensure_bf12_packed()) return -1;
        auto t0 = std::chrono::steady_clock::now();
        // dec.pos_emb has n_text_ctx rows: every decoded position must stay below it.
        const int ctx_lim = std::min(kMaxDecCtx, n_text_ctx);
        if (!prompt_tokens || prompt_len <= 0 || prompt_len >= ctx_lim) {
            g_last_error = "Invalid prompt_len " + std::to_string(prompt_len) +
                           " (must be in [1, " + std::to_string(ctx_lim - 1) + "])";
            return -1;
        }
        for (int i = 0; i < prompt_len; ++i) {
            if (prompt_tokens[i] < 0 || prompt_tokens[i] >= vocab) {
                g_last_error = "Prompt token id " + std::to_string(prompt_tokens[i]) +
                               " out of range [0, " + std::to_string(vocab) + ")";
                return -1;
            }
        }
        beam_size = std::clamp(beam_size, 1, kMaxBeams);
        const int target = tfwhisper::beam_target(beam_size, patience, openai_candidates, kMaxFinHyp);
        if (target < 0) {
            g_last_error = "The kernels hold " + std::to_string(kMaxFinHyp) + " finished texts, too few for this search";
            return -1;
        }
        // The last step reads position ctx_lim - 1; the token it picks needs none.
        int cap_steps = std::min(max_new_tokens, ctx_lim - prompt_len + 1);
        if (cap_steps <= 0) cap_steps = 1;
        int K_batch = (steps_per_batch > 0) ? steps_per_batch : 1;

        const Search q { no_speech_id, beam_size, target, openai_candidates > 0, cap_steps, eot_id, no_ts_id, ts_begin_id, blank_tok_id,
                         use_ts_rules, suppress_blank, max_init_ts, dec_qmode, logits_qmode, xkv_q8, length_penalty };
        std::memcpy(h_prompt_pin, prompt_tokens, (size_t)prompt_len * 4);
        cudaMemcpyAsync(d_prompt, h_prompt_pin, (size_t)prompt_len * 4, cudaMemcpyHostToDevice, ctx.stream);
        upload_mask(suppress_mask);
        *(float*)h_no_speech_pin = 0.0f;
        cudaMemcpyAsync(d_no_speech, h_no_speech_pin, 4, cudaMemcpyHostToDevice, ctx.stream);
        DecState* st = static_cast<DecState*>(h_state_pin);
        start_state(st, q, prompt_len);
        cudaMemcpyAsync(d_state, h_state_pin, sizeof(DecState), cudaMemcpyHostToDevice, ctx.stream);

        encode_first_step(q, prompt_len, sot_index, out_first_logits_host);

        cudaMemcpyAsync(h_state_pin, d_state, kStateHead, cudaMemcpyDeviceToHost, ctx.stream);
        cudaError_t ce = tfcuda::synchronize(ctx);
        const auto finished = [&] { return st->done || st->step >= cap_steps; };
        if (ce == cudaSuccess && !finished()) {
            ce = tfcuda::run_batches(ctx, (cap_steps - st->step + K_batch - 1) / K_batch, [&] {
                launch_steps(q, K_batch);
                return cudaMemcpyAsync(h_state_pin, d_state, kStateHead, cudaMemcpyDeviceToHost, ctx.stream);
            }, finished);
        }
        if (ce != cudaSuccess) {
            g_last_error = std::string("decode_ex failed: ") + cudaGetErrorString(ce);
            return -1;
        }

        cudaMemcpyAsync(h_state_pin, d_state, sizeof(DecState), cudaMemcpyDeviceToHost, ctx.stream);
        cudaMemcpyAsync(h_no_speech_pin, d_no_speech, 4, cudaMemcpyDeviceToHost, ctx.stream);
        ce = tfcuda::synchronize(ctx);
        if (ce != cudaSuccess) {
            g_last_error = std::string("decode_ex readback sync failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        const int out_len = best_text(st, q, out_tokens, max_out_tokens, out_cum_logprob, out_norm_score);
        if (out_no_speech_prob) *out_no_speech_prob = *(const float*)h_no_speech_pin;
        if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return out_len;
    }

    void upload_mask(const uint8_t* suppress_mask) {
        if (suppress_mask) std::memcpy(h_sup_pin, suppress_mask, (size_t)vocab);
        else std::memset(h_sup_pin, 0, (size_t)vocab);
        cudaMemcpyAsync(d_sup_mask, h_sup_pin, (size_t)vocab, cudaMemcpyHostToDevice, ctx.stream);
    }

    void free_many() {
        for (auto it = dec_graphs.begin(); it != dec_graphs.end();) {
            if (it->first.windows == 1) { ++it; continue; }
            if (it->second.exec) cudaGraphExecDestroy(it->second.exec);
            it = dec_graphs.erase(it);
        }
        for (void** p : { &many.state, &many.prompt, &many.self_K, &many.self_V, &many.xK, &many.xV, &many.logits, &many.cand_lp, &many.cand_tok, &many.no_speech })
            free_dev(*p);
        free_pin(h_many_state); free_pin(h_many_prompt); free_pin(h_many_no_speech);
        cap_windows = cap_rows = 0;
    }

    // How many of `wanted` windows one call may decode together: what fits a quarter of the card's memory, and 512 rows.
    // Makes room for them. 1 if the card has no room.
    int reserve_windows(int wanted, int beam_size) {
        beam_size = std::clamp(beam_size, 1, kMaxBeams);
        size_t free_bytes = 0, all_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &all_bytes) != cudaSuccess) return 1;
        const size_t row_layer = (size_t)H * kMaxDecCtx * Dh * 2;
        const size_t row = 2 * (size_t)n_dec * row_layer + (size_t)vocab * 4;
        const int fit = (int)std::min<size_t>(all_bytes / 4 / (2 * window_bytes() + beam_size * row), kMaxDecCtx / beam_size);
        const int w = std::min(wanted, fit), rows = w * beam_size;
        if (w < 2 || (d_ff != D && d_ff != 4 * D)) return 1; // there are product kernels for these widths
        if (w <= cap_windows && rows <= cap_rows) return w;
        if (tfcuda::synchronize(ctx) != cudaSuccess) return 1;
        const int new_windows = std::max(w, cap_windows), new_rows = std::max(rows, cap_rows);
        free_many();
        const auto get = [](void** p, size_t bytes) { return cudaMalloc(p, bytes) == cudaSuccess; };
        const bool ok = get(&many.state, new_windows * sizeof(DecState)) && get(&many.prompt, (size_t)new_windows * kMaxDecCtx * 4) &&
            get(&many.self_K, n_dec * new_rows * row_layer) && get(&many.self_V, n_dec * new_rows * row_layer) &&
            get(&many.xK, new_windows * window_bytes()) && get(&many.xV, new_windows * window_bytes()) &&
            get(&many.logits, (size_t)new_rows * vocab * 4) && get(&many.cand_lp, (size_t)new_rows * 16 * 4) &&
            get(&many.cand_tok, (size_t)new_rows * 16 * 4) && get(&many.no_speech, (size_t)new_windows * 4) &&
            cudaMallocHost(&h_many_state, new_windows * sizeof(DecState)) == cudaSuccess &&
            cudaMallocHost(&h_many_prompt, (size_t)new_windows * kMaxDecCtx * 4) == cudaSuccess &&
            cudaMallocHost(&h_many_no_speech, (size_t)new_windows * 4) == cudaSuccess;
        if (!ok) { free_many(); return 1; }
        many.self_layer_bytes = new_rows * row_layer;
        cap_windows = new_windows;
        cap_rows = new_rows;
        return w;
    }

    // Keeps the FP16 keys and values of the last encode for window w of decode_windows
    int hold_window(int w) {
        if (w < 0 || w >= cap_windows) { g_last_error = "No room for window " + std::to_string(w); return -1; }
        cudaError_t ce = cudaMemcpyAsync((uint8_t*)many.xK + w * window_bytes(), d_xK_f16, window_bytes(), cudaMemcpyDeviceToDevice, ctx.stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync((uint8_t*)many.xV + w * window_bytes(), d_xV_f16, window_bytes(), cudaMemcpyDeviceToDevice, ctx.stream);
        if (ce != cudaSuccess) { g_last_error = std::string("hold_window failed: ") + cudaGetErrorString(ce); return -1; }
        return 0;
    }

    // Decodes n windows at once, each as decode_ex would. The prompts have one length. FP16 only.
    int decode_windows(int n, const int* prompts, int prompt_len, const int* sot_index, const uint8_t* suppress_mask, float patience, int max_new_tokens,
                       Search q, int steps_per_batch, int* out_tokens, int max_out_tokens, int* out_lens, float* out_cum_logprob, float* out_norm_score,
                       float* out_no_speech_prob, double* out_ms_dec) {
        const auto t0 = std::chrono::steady_clock::now();
        const int ctx_lim = std::min(kMaxDecCtx, n_text_ctx), K_batch = std::max(1, steps_per_batch);
        q.target = q.beam_size >= 1 && q.beam_size <= kMaxBeams ? tfwhisper::beam_target(q.beam_size, patience, 0, kMaxFinHyp) : -1;
        if (n < 2 || n > cap_windows || q.target < 0 || n * q.beam_size > cap_rows || prompt_len <= 0 || prompt_len >= ctx_lim) {
            g_last_error = "decode_windows: no room for " + std::to_string(n) + " windows of " + std::to_string(q.beam_size) + " beams, or a wrong prompt";
            return -1;
        }
        for (int i = 0; i < n * prompt_len; ++i)
            if (prompts[i] < 0 || prompts[i] >= vocab) { g_last_error = "Prompt token id " + std::to_string(prompts[i]) + " out of range"; return -1; }
        if (!runs_fp16(q.dec_qmode, dec_L[0].sa_qkv_f16) || !runs_fp16(q.logits_qmode, o_tok_f16) || q.xkv_q8) {
            g_last_error = "decode_windows needs FP16 weights";
            return -1;
        }
        q.cap_steps = std::max(1, std::min(max_new_tokens, ctx_lim - prompt_len + 1));

        DecState* st = static_cast<DecState*>(h_many_state);
        for (int w = 0; w < n; ++w) start_state(st + w, q, prompt_len);
        std::memcpy(h_many_prompt, prompts, (size_t)n * prompt_len * 4);
        std::memset(h_many_no_speech, 0, (size_t)n * 4);
        cudaMemcpyAsync(many.state, h_many_state, n * sizeof(DecState), cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(many.prompt, h_many_prompt, (size_t)n * prompt_len * 4, cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(many.no_speech, h_many_no_speech, (size_t)n * 4, cudaMemcpyHostToDevice, ctx.stream);
        upload_mask(suppress_mask);

        // The prompts one after the other: they are short, and this is the path of a single window.
        const size_t row_layer = (size_t)H * kMaxDecCtx * Dh * 2;
        for (int w = 0; w < n; ++w) {
            Together one = many;
            one.state     = (DecState*)many.state + w;
            one.prompt    = (int*)many.prompt + (size_t)w * prompt_len;
            one.no_speech = (float*)many.no_speech + w;
            one.self_K    = (uint8_t*)many.self_K + (size_t)w * q.beam_size * row_layer;
            one.self_V    = (uint8_t*)many.self_V + (size_t)w * q.beam_size * row_layer;
            one.xK        = (uint8_t*)many.xK + w * window_bytes();
            one.xV        = (uint8_t*)many.xV + w * window_bytes();
            swap_in(one);
            encode_first_step(q, prompt_len, sot_index[w], nullptr);
            swap_in(one);
        }

        const auto read_heads = [&] {
            return cudaMemcpy2DAsync(h_many_state, sizeof(DecState), many.state, sizeof(DecState), kStateHead, n, cudaMemcpyDeviceToHost, ctx.stream);
        };
        cudaError_t ce = read_heads();
        const cudaError_t waited = tfcuda::synchronize(ctx);
        if (ce == cudaSuccess) ce = waited;
        const auto finished = [&] { return std::all_of(st, st + n, [&](const DecState& s) { return s.done || s.step >= q.cap_steps; }); };
        if (ce == cudaSuccess && !finished()) {
            ce = tfcuda::run_batches(ctx, (q.cap_steps - 1 + K_batch - 1) / K_batch, [&] {
                Together all = many;
                swap_in(all);
                windows = n;
                launch_steps(q, K_batch);
                windows = 1;
                swap_in(all);
                return read_heads();
            }, finished);
        }
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_many_state, many.state, n * sizeof(DecState), cudaMemcpyDeviceToHost, ctx.stream);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(h_many_no_speech, many.no_speech, (size_t)n * 4, cudaMemcpyDeviceToHost, ctx.stream);
        const cudaError_t read = tfcuda::synchronize(ctx);
        if (ce == cudaSuccess) ce = read;
        if (ce != cudaSuccess) {
            g_last_error = std::string("decode_windows failed: ") + cudaGetErrorString(ce);
            return -1;
        }
        for (int w = 0; w < n; ++w) {
            out_lens[w] = best_text(st + w, q, out_tokens + (size_t)w * max_out_tokens, max_out_tokens, out_cum_logprob + w, out_norm_score + w);
            out_no_speech_prob[w] = ((const float*)h_many_no_speech)[w];
        }
        if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return n;
    }

    ~WhisperCudaEngine() {
        if (ev_enc_caller) cudaEventDestroy(ev_enc_caller);
        if (ev_enc_done) cudaEventDestroy(ev_enc_done);
        for (int i = 0; i < 3; ++i) if (enc_graphs[i].exec) cudaGraphExecDestroy(enc_graphs[i].exec);
        for (auto& kv : dec_graphs) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        for (auto& kv : dec_graphs) kv.second.exec = nullptr;
        free_many();
        bf12_pool.destroy();
        lt.destroy();
        free_power_buffers();
        free_dev(d_audio); free_dev(d_mel_full); free_dev(d_mel_pmax); free_dev(d_mel_gmax); free_dev(d_mel_ext);
        free_dev(d_col1); free_dev(d_conv1_out); free_dev(d_col2); free_dev(d_conv2_out);
        free_dev(d_res); free_dev(d_xnorm); free_dev(d_enc_ff); free_dev(d_attn_out); free_dev(d_enc_out);
        free_dev(d_xK_f16); free_dev(d_xV_f16); free_dev(d_xK_q8); free_dev(d_xK_s8); free_dev(d_xV_q8); free_dev(d_xV_s8);
        free_dev(d_self_K); free_dev(d_self_V);
        free_dev(d_dec_res); free_dev(d_dec_norm); free_dev(d_dec_q); free_dev(d_xattn_arrivals); free_dev(d_plain); free_dev(d_tok_tail); free_dev(d_dec_attn); free_dev(d_dec_ff);
        free_dev(d_xattn_part); free_dev(d_logits); free_dev(d_sot_logits); free_dev(d_cand_lp); free_dev(d_cand_tok);
        free_dev(d_state); free_dev(d_prompt); free_dev(d_sup_mask); free_dev(d_no_speech);
        free_pin(h_state_pin); free_pin(h_prompt_pin); free_pin(h_sup_pin); free_pin(h_no_speech_pin);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

void tf_wh_destroy(void* handle);
void* tf_wh_create(const char* wh_cuh_path, const char* dec_cuh_path, const char* tfw_path) {
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path passed to tf_wh_create";
        return nullptr;
    }
    auto* eng = new WhisperCudaEngine();
    if (!eng->init(wh_cuh_path, dec_cuh_path, tfw_path)) {
        delete eng;
        return nullptr;
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_wh_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

void tf_wh_destroy(void* handle) {
    delete static_cast<WhisperCudaEngine*>(handle);
}

const char* tf_wh_last_error() { return g_last_error.c_str(); }

int tf_wh_get_config(void* handle, int* out_cfg, int max_ints) {
    if (!handle || !out_cfg || max_ints < 10) return -1;
    auto* e = static_cast<WhisperCudaEngine*>(handle);
    out_cfg[0] = e->n_mels;
    out_cfg[1] = e->n_audio_ctx;
    out_cfg[2] = e->D;
    out_cfg[3] = e->H;
    out_cfg[4] = e->n_enc;
    out_cfg[5] = e->vocab;
    out_cfg[6] = e->n_text_ctx;
    out_cfg[7] = e->n_dec;
    out_cfg[8] = e->d_ff;
    out_cfg[9] = e->has_q4 ? 1 : 0;
    return 10;
}

int tf_wh_last_steps(void* handle) {
    return handle ? tfwhisper::steps_taken(*(const DecState*)((WhisperCudaEngine*)handle)->h_state_pin) : -1;
}

int tf_wh_get_bf12_stats(void* handle, int* out_escapes, int* out_hi8_kb, int* out_lo4_kb) {
    if (!handle) return -1;
    auto* e = static_cast<WhisperCudaEngine*>(handle);
    if (!e->ensure_bf12_packed()) return -1;
    if (out_escapes) *out_escapes = e->bf12_pool.total_escapes;
    if (out_hi8_kb)  *out_hi8_kb  = (int)(e->bf12_pool.total_hi8 / 1024);
    if (out_lo4_kb)  *out_lo4_kb  = (int)(e->bf12_pool.total_lo4 / 1024);
    return (int)e->bf12_pool.mats.size();
}

int tf_wh_get_cubin_paths(void* handle, char* enc_buf, int enc_cap, char* dec_buf, int dec_cap) {
    if (!handle) return -1;
    auto* e = static_cast<WhisperCudaEngine*>(handle);
    if (enc_buf && enc_cap > 0) std::snprintf(enc_buf, (size_t)enc_cap, "%s", e->cubin_enc_path.c_str());
    if (dec_buf && dec_cap > 0) std::snprintf(dec_buf, (size_t)dec_cap, "%s", e->cubin_dec_path.c_str());
    return 0;
}

int tf_wh_compute_mel(
    void* handle, const float* audio, int n_samples, int pad_mode,
    float* out_mel_host, double* out_ms_mel)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->compute_mel(audio, n_samples, pad_mode, out_mel_host, out_ms_mel);
}

int tf_wh_numpy_power(void* handle, const float* audio, int n_samples, const float* window, float* out) {
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->numpy_power(audio, n_samples, window, out);
}

// On `mel` itself and on the processor. 0: nothing was changed.
int tf_wh_log_scale(float* mel, size_t n) { return mel && tfwhisper::log_scale(mel, n); }

int tf_wh_encode(
    void* handle, const float* mel_3000, int seek, int valid_len,
    int use_cuda_graph, int xkv_q8,
    float* out_enc_host, double* out_ms_enc)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->encode_window(mel_3000, seek, valid_len, use_cuda_graph, xkv_q8, out_enc_host, out_ms_enc);
}

int tf_wh_encode_device(
    void* handle, const void* mel_ptr, int mel_is_f16,
    void* out_enc_ptr, int out_is_f16,
    int precompute_xkv, int xkv_q8,
    void* stream_handle, double* out_ms_enc)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->encode_device(
        mel_ptr, mel_is_f16, out_enc_ptr, out_is_f16, precompute_xkv, xkv_q8,
        static_cast<cudaStream_t>(stream_handle), out_ms_enc);
}

int tf_wh_detect_language(
    void* handle, int sot_id, const int* lang_ids, int n_langs,
    int dec_quant_mode, int logits_qmode, int xkv_q8,
    float* out_lang_probs, float* out_sot_logits_host)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->detect_language(
        sot_id, lang_ids, n_langs, dec_quant_mode, logits_qmode, xkv_q8,
        out_lang_probs, out_sot_logits_host);
}

int tf_wh_decode(
    void* handle,
    const int* prompt_tokens, int prompt_len, int sot_index, int no_speech_id,
    const uint8_t* suppress_mask,
    int beam_size, float patience, int openai_candidates, float length_penalty, int max_new_tokens,
    int eot_id, int no_ts_id, int ts_begin_id, int blank_tok_id,
    int use_ts_rules, int suppress_blank, int max_init_ts,
    int dec_quant_mode, int logits_qmode, int xkv_q8, int steps_per_batch,
    int* out_tokens, int max_out_tokens,
    float* out_cum_logprob, float* out_norm_score, float* out_no_speech_prob,
    float* out_first_logits_host,
    double* out_ms_dec)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->decode_ex(
        prompt_tokens, prompt_len, sot_index, no_speech_id,
        suppress_mask, beam_size, patience, openai_candidates, length_penalty, max_new_tokens,
        eot_id, no_ts_id, ts_begin_id, blank_tok_id,
        use_ts_rules, suppress_blank, max_init_ts,
        dec_quant_mode, logits_qmode, xkv_q8, steps_per_batch,
        out_tokens, max_out_tokens,
        out_cum_logprob, out_norm_score, out_no_speech_prob,
        out_first_logits_host, out_ms_dec);
}

int tf_wh_read_encoding(void* handle, void* out) {
    if (!handle || !out) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->read_encoding(out);
}

int tf_wh_reserve_windows(void* handle, int windows, int beam_size) {
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->reserve_windows(windows, beam_size);
}

int tf_wh_hold_window(void* handle, int window) {
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    return static_cast<WhisperCudaEngine*>(handle)->hold_window(window);
}

int tf_wh_decode_windows(
    void* handle, int windows,
    const int* prompts, int prompt_len, const int* sot_index, int no_speech_id,
    const uint8_t* suppress_mask,
    int beam_size, float patience, float length_penalty, int max_new_tokens,
    int eot_id, int no_ts_id, int ts_begin_id, int blank_tok_id,
    int use_ts_rules, int suppress_blank, int max_init_ts,
    int dec_quant_mode, int logits_qmode, int xkv_q8, int steps_per_batch,
    int* out_tokens, int max_out_tokens, int* out_lens,
    float* out_cum_logprob, float* out_norm_score, float* out_no_speech_prob, double* out_ms_dec)
{
    if (!handle) return -1;
    TFCUDA_GUARD_CALL(static_cast<WhisperCudaEngine*>(handle), g_last_error, -1)
    const WhisperCudaEngine::Search q { no_speech_id, beam_size, 0, 0, 0, eot_id, no_ts_id, ts_begin_id, blank_tok_id,
                                        use_ts_rules, suppress_blank, max_init_ts, dec_quant_mode, logits_qmode, xkv_q8, length_penalty };
    return static_cast<WhisperCudaEngine*>(handle)->decode_windows(
        windows, prompts, prompt_len, sot_index, suppress_mask, patience, max_new_tokens, q, steps_per_batch,
        out_tokens, max_out_tokens, out_lens, out_cum_logprob, out_norm_score, out_no_speech_prob, out_ms_dec);
}

} // extern "C"
