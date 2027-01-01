// SPDX-License-Identifier: MIT
// tinyfused Bare-CUDA Moonshine (UsefulSensors/moonshine-base & tiny) C++ Engine & C ABI
// Zero PyTorch / Transformers / ONNX / cuDNN / nvcc-CLI at runtime!
// Consumes the EXACT SAME .tfw + .tfw.json weight format as Metal Moonshine.
//
// Features:
//   - Raw-waveform Conv1d + GroupNorm(1) + cuBLASLt FP16/FP32-accum Conv2/3 + Transformer Encoder
//   - Ampere/Ada Tensor Core `mma.sync.m16n8k16` FlashAttention-2 (Dh<=64 zero-padded)
//   - Precomputed Cross-KV cache per utterance (cacheline-aligned [H, T_enc, 64] FP16)
//   - Zero-sync CUDA-Graph-captured Autoregressive Decoder (16 steps/graph launch!):
//       * Mode 0: BF12 2-plane (W_hi8 + W_lo4) + CSR escape list (-25% DRAM BW vs FP16; opt-in, lossy)
//       * Mode 1: Zero-I2F vectorized __half2 Q8_g32 GEMV (-50% DRAM BW vs FP16; opt-in, lossy)
//       * Mode 2: Raw 128-bit uint4 FP16 GEMV (the lossless default)
//   - Batches of up to 32 clips of one length (FP16 weights): one encoder pass, one graph per decoder step

#include "tf_beam_search.h"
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

static thread_local std::string g_last_error;

constexpr int kMaxCacheLen = 512;
constexpr int kXAttnSplit  = 8;
constexpr int kPickRows    = 64; // tokens that a block of ms_dec_pick_f16 scores
constexpr int kMaxBeams    = 8;
constexpr int kMaxKeep     = 2 * kMaxBeams;
constexpr int kMaxClips    = 32;
constexpr int kTileWidth   = 288; // MS_TILE_D
constexpr int kEncodeFrames = 8192; // encoder frames of a batch that travel together; more of them are no faster per frame

struct Conv1Params     { int N_samples, L1, D; };
struct Gn1Params       { int N, L1, D, n_blocks; float eps; };
struct Im2ColParams    { int L_out, C, K, stride, L_in; };
struct BiasActParams   { int M, N, out_f16; };
struct AddBiasParams   { int M, D; };
struct LnNoBiasParams  { int T, D, write_f32; float eps; };
struct EncAttnParams   { int T, D, n_heads, head_dim, rotary_dim; float inv_sqrt_hd; };

struct MsDecState {
    int pos;
    int cur_token;
    int max_tokens;
    int eos_id;
    int T_enc;
    int D, I, n_heads, head_dim, rotary_dim, vocab_size;
    int quant_mode; // 0=bf12, 1=q8_g32, 2=fp16_raw
    int done;
    int n_out;
    int max_cache_len;
    float inv_sqrt_hd;
};

struct MsDecGemvParams { int N, K, flags, n_esc; };

// A batch of clips under way; see ms_clips_* in the kernels.
struct MsClips {
    MsDecState s;
    int count;
    int row[kMaxClips], token[kMaxClips], length[kMaxClips], own[kMaxClips];
};

struct EncLayerOff {
    uint64_t ln1_w, qkv_w, o_w, ln2_w, fc1_w, fc1_b, fc2_w, fc2_b;
};

struct DecMatOff {
    uint64_t f16 = 0, q8 = 0, q8_s = 0, f32 = 0;
};

struct DecLayerOff {
    uint64_t ln1_w, ln2_w, ln3_w;
    uint64_t cross_kv_w;
    DecMatOff self_qkv, self_o, cross_q, cross_o, fc1, fc2;
    uint64_t fc1_b, fc2_b;
};

struct DecGraphKey {
    int qmode, k_steps, rows, cap;
    bool operator==(const DecGraphKey& o) const {
        return qmode == o.qmode && k_steps == o.k_steps && rows == o.rows && cap == o.cap;
    }
};
struct DecGraphHash {
    size_t operator()(const DecGraphKey& k) const {
        return ((size_t)k.qmode << 48) ^ ((size_t)k.k_steps << 32) ^ ((size_t)k.rows << 16) ^ (size_t)k.cap;
    }
};

// The decoder's working buffers for `rows` sequences decoded together: greedy is one
// row with the per-layer caches; beam search is one row per beam with a slot table.
struct DecRows {
    int rows = 1;
    void *x = nullptr, *qkv = nullptr, *ctx = nullptr, *mlp = nullptr;
    void *xattn_part = nullptr, *logits = nullptr, *slots = nullptr;
    const std::vector<void*>* K = nullptr;
    const std::vector<void*>* V = nullptr;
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

struct MoonshineCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    tfcuda::LtAdapter lt;
    std::unordered_map<std::string, uint64_t> offsets;
    std::string cubin_path;

    // Metadata
    int D = 416;
    int I = 1664;
    int n_enc = 8;
    int n_dec = 8;
    int n_heads = 8;
    int head_dim = 52;
    int rotary_dim = 32;
    int vocab_size = 32768;
    int bos_id = 1;
    int eos_id = 2;
    int max_pos = 194;
    bool has_fp32_dec = false;

    // Offsets
    uint64_t rope_inv_freq = 0;
    uint64_t enc_conv1_w = 0, enc_gn_w = 0, enc_gn_b = 0;
    uint64_t enc_conv2_w = 0, enc_conv2_b = 0;
    uint64_t enc_conv3_w = 0, enc_conv3_b = 0;
    uint64_t enc_ln_f_w = 0;
    std::vector<EncLayerOff> enc_layers;

    DecMatOff dec_embed;
    uint64_t dec_norm_w = 0;
    std::vector<DecLayerOff> dec_layers;

    // Module & Kernels
    CUmodule mod = nullptr;
    CUfunction fn_pack_bf12 = nullptr;
    CUfunction fn_conv1 = nullptr, fn_gn1_part = nullptr, fn_gn1_fin = nullptr, fn_gn1_apply = nullptr;
    CUfunction fn_im2col = nullptr, fn_bias_gelu = nullptr, fn_add_bias = nullptr;
    CUfunction fn_ln_nobias = nullptr, fn_qkv_rope = nullptr, fn_enc_attn = nullptr, fn_scatter_ckv = nullptr;
    CUfunction fn_dec_embed = nullptr;
    CUfunction fn_dec_gemv_q8 = nullptr, fn_dec_gemv_q8_lm = nullptr;
    CUfunction fn_dec_gemv_bf12 = nullptr, fn_dec_gemv_bf12_lm = nullptr;
    CUfunction fn_dec_gemv_f16 = nullptr, fn_dec_gemv_f16_lm = nullptr;
    CUfunction fn_dec_swiglu_q8 = nullptr, fn_dec_swiglu_bf12 = nullptr, fn_dec_swiglu_f16 = nullptr;
    CUfunction fn_dec_self_attn = nullptr, fn_dec_xattn = nullptr;
    CUfunction fn_dec_argmax = nullptr, fn_dec_pick_f16 = nullptr;
    CUfunction fn_beam_embed = nullptr, fn_beam_topk = nullptr;
    CUfunction fn_clips_embed = nullptr, fn_clips_self_attn = nullptr;
    CUfunction fn_clips_normed[4] = {}, fn_clips_plain[4] = {}, fn_clips_pick[4] = {}; // for 2, 4, 8 and 16 places per block
    CUfunction fn_clips_cross[3] = {};                                                 // 2, 4 and 8 blocks per head
    CUfunction fn_clips_pack = nullptr, fn_clips_normed_mma = nullptr, fn_clips_gated_mma = nullptr, fn_clips_plain_mma = nullptr;
    CUfunction fn_clips_down_mma = nullptr, fn_clips_pick_mma[2] = {};                 // heads for 16 and 32 places

    // BF12 pool
    tfcuda::Bf12Pool bf12_pool;
    std::unordered_map<uint64_t, size_t> bf12_index;

    // Dynamic audio / encoder GPU buffers
    int cap_L1 = 0, cap_L2 = 0, cap_T = 0, cap_cross = 0;
    size_t cap_samples = 0;
    void *d_audio = nullptr, *d_c1_out = nullptr, *d_gn_pd = nullptr, *d_gn_pd2 = nullptr, *d_gn_stats = nullptr;
    void *d_gn_f16 = nullptr, *d_im2col = nullptr, *d_c2_f32 = nullptr, *d_c2_f16 = nullptr;
    void *d_enc_x = nullptr, *d_enc_h16 = nullptr, *d_enc_qkv = nullptr;
    void *d_enc_Q = nullptr, *d_enc_K = nullptr, *d_enc_V = nullptr;
    void *d_enc_ctx16 = nullptr, *d_enc_mlp32 = nullptr, *d_enc_mlp16 = nullptr, *d_enc_out_f32 = nullptr;
    std::vector<void*> d_cross_K, d_cross_V;

    // Static decoder GPU buffers
    void *d_dec_state = nullptr, *d_dec_out_tok = nullptr;
    void *d_dec_x = nullptr, *d_dec_qkv = nullptr, *d_dec_ctx = nullptr, *d_dec_mlp = nullptr;
    void *d_dec_xattn_part = nullptr, *d_dec_logits = nullptr, *d_dummy = nullptr;
    std::vector<void*> d_self_K, d_self_V;
    void *d_dec_picks = nullptr;    // the best token of each block of ms_dec_pick_f16
    void *d_dec_arrivals = nullptr; // finished blocks: [kMaxBeams][n_heads] of the cross-attention, then those of ms_dec_pick_f16

    // Beam rows (allocated on the first beam search for kMaxBeams rows x kMaxCacheLen)
    void *d_beam_x = nullptr, *d_beam_qkv = nullptr, *d_beam_ctx = nullptr, *d_beam_mlp = nullptr;
    void *d_beam_part = nullptr, *d_beam_logits = nullptr, *d_beam_tokens = nullptr;
    void *d_beam_slots = nullptr, *d_beam_lp = nullptr, *d_beam_top = nullptr;
    std::vector<void*> d_beam_K, d_beam_V;

    // Batches of clips (allocated by the first of them; the caches grow with the batch)
    void *d_clips = nullptr, *d_clips_x = nullptr, *d_clips_qkv = nullptr, *d_clips_ctx = nullptr, *d_clips_mlp = nullptr;
    void *d_clips_part = nullptr, *d_clips_arrivals = nullptr, *d_clips_best = nullptr, *d_clips_tokens = nullptr;
    void *h_clips = nullptr, *h_clips_tokens = nullptr; // h_clips: the state that goes up, then the one that comes back
    std::vector<void*> d_clips_K, d_clips_V, d_clips_cross_K, d_clips_cross_V;
    void* d_clips_tiles = nullptr;                    // the decoder's FP16 weights again, as the kernels on the tensor cores read them
    std::unordered_map<uint64_t, void*> clips_tiles;  // where each matrix lies in there
    size_t cap_clips_steps = 0, cap_clips_frames = 0; // clips x steps, clips x encoder frames
    std::unordered_map<int, cudaGraphExec_t> clips_graphs; // by the number of places
    std::unordered_set<uint64_t> warmed_graphs;            // encoder passes that ran once, the next one is recorded
    cudaEvent_t ev_caller = nullptr;

    // Pinned host staging
    void *h_state_pin = nullptr, *h_tok_pin = nullptr;
    void *h_beam_tokens = nullptr, *h_beam_slots = nullptr, *h_beam_lp = nullptr, *h_beam_top = nullptr;

    // Decoder CUDA Graph cache (cleared if d_cross_K/V ever reallocates)
    std::unordered_map<DecGraphKey, cudaGraphExec_t, DecGraphHash> dec_graphs;
    // Weight formats (bitmask, 1 << kBf12/kQ8/kFp16) each cached graph dispatches.
    std::unordered_map<DecGraphKey, int, DecGraphHash> graph_formats;
    // Decoder weight formats of the C ABI quant_mode; BF12 and Q8 are opt-in only.
    enum : int { kBf12 = 0, kQ8 = 1, kFp16 = 2 };
    // Bitmask of the weight formats the last transcribe / beam / probe call dispatched.
    int last_formats = 0;

    // Required tensor: a missing key is recorded and fails create (never silent offset 0).
    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    DecMatOff load_dec_mat(const std::string& pfx) const {
        DecMatOff m;
        m.f16  = off_opt(pfx + ".f16");
        m.q8   = off_opt(pfx + ".q8");
        m.q8_s = off_opt(pfx + ".q8_s");
        if (offsets.count(pfx + ".f32")) m.f32 = off(pfx + ".f32");
        return m;
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);  // synchronize() reports a failure
    }

    void clear_dec_graphs() {
        for (auto& kv : dec_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        dec_graphs.clear();
        graph_formats.clear();
    }

    void clear_clips_graphs() {
        for (auto& kv : clips_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        clips_graphs.clear();
    }

    // Recorded encoder passes hold the addresses of the buffers below.
    void clear_encoder_graphs() {
        tfcuda::graph_clear(ctx);
        warmed_graphs.clear();
    }

    bool ensure_audio(size_t samples) {
        if (samples <= cap_samples) return true;
        clear_encoder_graphs();
        free_dev(d_audio);
        cap_samples = std::max((size_t)480000, (samples + 32767) / 32768 * 32768);
        Room room;
        room.card(d_audio, cap_samples * 4);
        if (!d_audio) cap_samples = 0;
        return room.made("the sound");
    }

    bool ensure_encoder_buffers(int L1, int L2, int T_enc) {
        const auto drop = [&] {
            free_dev(d_c1_out); free_dev(d_gn_f16); free_dev(d_im2col);
            free_dev(d_c2_f32); free_dev(d_c2_f16); free_dev(d_enc_x);
            free_dev(d_enc_h16); free_dev(d_enc_qkv);
            free_dev(d_enc_Q); free_dev(d_enc_K); free_dev(d_enc_V);
            free_dev(d_enc_ctx16); free_dev(d_enc_mlp32); free_dev(d_enc_mlp16); free_dev(d_enc_out_f32);
        };
        Room room;
        if (L1 > cap_L1 || L2 > cap_L2 || T_enc > cap_T) {
            clear_encoder_graphs();
            drop();

            cap_L1 = std::max(cap_L1, std::max(8192, ((L1 + 511) / 512) * 512));
            cap_L2 = std::max(cap_L2, std::max(2816, ((L2 + 255) / 256) * 256));
            cap_T  = std::max(cap_T,  std::max(1536, ((T_enc + 255) / 256) * 256));

            room.card(d_c1_out,      (size_t)cap_L1 * D * 4);
            room.card(d_gn_f16,      (size_t)cap_L1 * D * 2);
            size_t im_el = std::max({ (size_t)cap_L1 * 128 * 2, (size_t)cap_L2 * 7 * D, (size_t)cap_T * 6 * D });
            room.card(d_im2col,      im_el * 2);
            room.card(d_c2_f32,      (size_t)cap_L2 * 2 * D * 4);
            room.card(d_c2_f16,      (size_t)cap_L2 * 2 * D * 2);
            room.card(d_enc_x,       (size_t)cap_T * D * 4);
            room.card(d_enc_h16,     (size_t)cap_T * D * 2);
            room.card(d_enc_qkv,     (size_t)cap_T * 3 * D * 4);
            room.card(d_enc_Q,       (size_t)n_heads * cap_T * 64 * 2);
            room.card(d_enc_K,       (size_t)n_heads * cap_T * 64 * 2);
            room.card(d_enc_V,       (size_t)n_heads * cap_T * 64 * 2);
            room.card(d_enc_ctx16,   (size_t)cap_T * D * 2);
            room.card(d_enc_mlp32,   (size_t)cap_T * I * 4);
            room.card(d_enc_mlp16,   (size_t)cap_T * I * 2);
            room.card(d_enc_out_f32, (size_t)cap_T * D * 4);
            if (room.err != cudaSuccess) { drop(); cap_L1 = cap_L2 = cap_T = 0; }
        }
        return room.made("the encoder");
    }

    // The cross-attention's keys and values of one clip
    bool ensure_cross_buffers(int T_enc) {
        if (T_enc <= cap_cross) return true;
        clear_dec_graphs(); // d_cross_K / d_cross_V pointers are about to change!
        for (void*& p : d_cross_K) free_dev(p);
        for (void*& p : d_cross_V) free_dev(p);
        cap_cross = std::max(1536, ((T_enc + 255) / 256) * 256);
        d_cross_K.assign(n_dec, nullptr);
        d_cross_V.assign(n_dec, nullptr);
        const size_t ckv_bytes = (size_t)n_heads * cap_cross * head_dim * 2;
        Room room;
        for (int l = 0; l < n_dec; ++l) {
            room.card(d_cross_K[l], ckv_bytes);
            room.card(d_cross_V[l], ckv_bytes);
        }
        if (room.err != cudaSuccess) {
            for (void*& p : d_cross_K) free_dev(p);
            for (void*& p : d_cross_V) free_dev(p);
            cap_cross = 0;
        }
        return room.made("the cross-attention");
    }

    bool init(const char* ms_cuh_in, const char* tfw_path_in) {
        if (!tfw_path_in || !tfw_path_in[0]) { g_last_error = "Invalid .tfw path"; return false; }
        std::string tfw_path(tfw_path_in);
        std::string ms_cuh_path = (ms_cuh_in && ms_cuh_in[0])
            ? std::string(ms_cuh_in)
            : tfcuda::resolve_shader_path("tf_moonshine_cuda.cuh", "moonshine");
        if (ms_cuh_path.empty()) {
            g_last_error = "Failed to resolve Moonshine CUDA shader path";
            return false;
        }

        tfcuda::JsonVal root;
        std::string jerr;
        if (!tfcuda::parse_json_file(tfw_path + ".json", root, jerr)) {
            g_last_error = jerr;
            return false;
        }

        D            = root.get_int("hidden_size", 416);
        I            = root.get_int("intermediate_size", 1664);
        n_enc        = root.get_int("n_enc_layers", 8);
        n_dec        = root.get_int("n_dec_layers", 8);
        n_heads      = root.get_int("n_heads", 8);
        head_dim     = root.get_int("head_dim", D / n_heads);
        rotary_dim   = root.get_int("rotary_dim", 32);
        vocab_size   = root.get_int("vocab_size", 32768);
        bos_id       = root.get_int("bos_token_id", 1);
        eos_id       = root.get_int("eos_token_id", 2);
        max_pos      = root.get_int("max_position_embeddings", 194);
        has_fp32_dec = root.get_bool("has_fp32_dec", false);

        const tfcuda::JsonVal* offs = root.get("offsets");
        if (!offs) { g_last_error = "Missing offsets in .tfw.json"; return false; }
        for (const auto& kv : offs->oval) offsets[kv.first] = kv.second->as_u64();

        rope_inv_freq = off("rope.inv_freq");
        enc_conv1_w   = off("enc.conv1_w");
        enc_gn_w      = off("enc.gn_w");
        enc_gn_b      = off("enc.gn_b");
        enc_conv2_w   = off("enc.conv2_w");
        enc_conv2_b   = off("enc.conv2_b");
        enc_conv3_w   = off("enc.conv3_w");
        enc_conv3_b   = off("enc.conv3_b");
        enc_ln_f_w    = off("enc.ln_f_w");

        enc_layers.resize(n_enc);
        for (int i = 0; i < n_enc; ++i) {
            std::string p = "enc.l" + std::to_string(i) + ".";
            enc_layers[i] = {
                off(p + "ln1_w"), off(p + "qkv_w"), off(p + "o_w"),
                off(p + "ln2_w"), off(p + "fc1_w"), off(p + "fc1_b"),
                off(p + "fc2_w"), off(p + "fc2_b")
            };
        }

        dec_embed  = load_dec_mat("dec.embed");
        dec_norm_w = off("dec.norm_w");
        dec_layers.resize(n_dec);
        for (int i = 0; i < n_dec; ++i) {
            std::string p = "dec.l" + std::to_string(i) + ".";
            dec_layers[i].ln1_w      = off(p + "ln1_w");
            dec_layers[i].ln2_w      = off(p + "ln2_w");
            dec_layers[i].ln3_w      = off(p + "ln3_w");
            dec_layers[i].cross_kv_w = off(p + "cross_kv_w");
            dec_layers[i].self_qkv   = load_dec_mat(p + "self_qkv");
            dec_layers[i].self_o     = load_dec_mat(p + "self_o");
            dec_layers[i].cross_q    = load_dec_mat(p + "cross_q");
            dec_layers[i].cross_o    = load_dec_mat(p + "cross_o");
            dec_layers[i].fc1        = load_dec_mat(p + "fc1");
            dec_layers[i].fc1_b      = off(p + "fc1_b");
            dec_layers[i].fc2        = load_dec_mat(p + "fc2");
            dec_layers[i].fc2_b      = off(p + "fc2_b");
        }

        if (!tfcuda::init_context(ctx, 0, 32)) { g_last_error = ctx.last_error; return false; }
        lt.ctx = &ctx;

        std::string src = tfcuda::read_text_file_str(ms_cuh_path);
        if (src.empty()) { g_last_error = "Cannot read .cuh: " + ms_cuh_path; return false; }
        mod = tfcuda::compile_or_load_module(ctx, "tf_moonshine", src, {}, false, &cubin_path);
        if (!mod) {
            g_last_error = ctx.last_error;
            return false;
        }

        auto gf = [&](const char* n) { return tfcuda::get_kernel(ctx, mod, n); };
        fn_pack_bf12       = gf("tf_dec_pack_bf12");
        fn_conv1           = gf("ms_conv1_frames_f32");
        fn_gn1_part        = gf("ms_gn1_partial_f32");
        fn_gn1_fin         = gf("ms_gn1_finalize_f32");
        fn_gn1_apply       = gf("ms_gn1_apply_f32_to_f16");
        fn_im2col          = gf("ms_im2col_strided_f16");
        fn_bias_gelu       = gf("ms_bias_gelu");
        fn_add_bias        = gf("ms_add_bias_f32_inplace");
        fn_ln_nobias       = gf("ms_layernorm_nobias");
        fn_qkv_rope        = gf("ms_enc_qkv_rope_split");
        fn_enc_attn        = gf("ms_enc_flash_attn_d64");
        fn_scatter_ckv     = gf("ms_scatter_cross_kv");
        fn_dec_embed       = gf("ms_dec_embed");
        fn_dec_gemv_q8     = gf("ms_dec_gemv_q8");
        fn_dec_gemv_q8_lm  = gf("ms_dec_gemv_q8_lm");
        fn_dec_gemv_bf12   = gf("ms_dec_gemv_bf12");
        fn_dec_gemv_bf12_lm= gf("ms_dec_gemv_bf12_lm");
        fn_dec_gemv_f16    = gf("ms_dec_gemv_f16");
        fn_dec_gemv_f16_lm = gf("ms_dec_gemv_f16_lm");
        fn_dec_swiglu_q8   = gf("ms_dec_ln_swiglu_q8");
        fn_dec_swiglu_bf12 = gf("ms_dec_ln_swiglu_bf12");
        fn_dec_swiglu_f16  = gf("ms_dec_ln_swiglu_f16");
        fn_dec_self_attn   = gf("ms_dec_rope_self_attn");
        fn_dec_xattn       = gf("ms_dec_cross_attn");
        fn_dec_argmax      = gf("ms_dec_argmax_step");
        fn_dec_pick_f16    = gf("ms_dec_pick_f16");
        fn_beam_embed      = gf("ms_beam_embed");
        fn_beam_topk       = gf("ms_beam_logprob_topk");
        fn_clips_embed     = gf("ms_clips_embed");
        fn_clips_self_attn = gf("ms_clips_self_attn");
        bool clips_found = fn_clips_embed && fn_clips_self_attn;
        for (int i = 0; i < 4; ++i) {
            const std::string places = std::to_string(2 << i);
            fn_clips_normed[i] = gf(("ms_clips_normed_" + places).c_str());
            fn_clips_plain[i]  = gf(("ms_clips_plain_" + places).c_str());
            fn_clips_pick[i]   = gf(("ms_clips_pick_" + places).c_str());
            clips_found = clips_found && fn_clips_normed[i] && fn_clips_plain[i] && fn_clips_pick[i];
        }
        for (int i = 0; i < 3; ++i) {
            fn_clips_cross[i] = gf(("ms_clips_cross_" + std::to_string(2 << i)).c_str());
            clips_found = clips_found && fn_clips_cross[i];
        }
        fn_clips_pack        = gf("ms_clips_pack");
        fn_clips_normed_mma  = gf("ms_clips_normed_mma");
        fn_clips_gated_mma   = gf("ms_clips_gated_mma");
        fn_clips_plain_mma   = gf("ms_clips_plain_mma");
        fn_clips_down_mma    = gf("ms_clips_down_mma");
        fn_clips_pick_mma[0] = gf("ms_clips_pick_mma_16");
        fn_clips_pick_mma[1] = gf("ms_clips_pick_mma_32");
        clips_found = clips_found && fn_clips_pack && fn_clips_normed_mma && fn_clips_gated_mma && fn_clips_plain_mma && fn_clips_down_mma &&
                      fn_clips_pick_mma[0] && fn_clips_pick_mma[1];

        if (!fn_enc_attn || !fn_pack_bf12 || !fn_dec_gemv_q8_lm || !fn_dec_gemv_bf12_lm || !fn_dec_argmax
            || !fn_dec_xattn || !fn_dec_pick_f16 || !fn_beam_embed || !fn_beam_topk || !clips_found) {
            g_last_error = "Kernel lookup failed: " + ctx.last_error;
            return false;
        }

        if (!tfcuda::load_tfw_raw(ctx, tfw_path, weights)) {
            g_last_error = ctx.last_error;
            return false;
        }

        // Static decoder buffers
        Room room;
        room.card(d_gn_pd,          kMaxClips * 256 * 4);
        room.card(d_gn_pd2,         kMaxClips * 256 * 4);
        room.card(d_gn_stats,       kMaxClips * 2 * 4);
        room.card(d_dec_state,      sizeof(MsDecState));
        room.card(d_dec_out_tok,    (size_t)kMaxCacheLen * 4);
        room.card(d_dec_x,          (size_t)D * 4);
        room.card(d_dec_qkv,        (size_t)3 * D * 4);
        room.card(d_dec_ctx,        (size_t)D * 4);
        room.card(d_dec_mlp,        (size_t)I * 4);
        room.card(d_dec_xattn_part, (size_t)n_heads * kXAttnSplit * 66 * 4);
        room.card(d_dec_logits,     (size_t)vocab_size * 4);
        room.card(d_dummy,          256);

        d_self_K.resize(n_dec, nullptr);
        d_self_V.resize(n_dec, nullptr);
        size_t skv_bytes = (size_t)n_heads * kMaxCacheLen * head_dim * 4;
        for (int l = 0; l < n_dec; ++l) {
            room.card(d_self_K[l], skv_bytes);
            room.card(d_self_V[l], skv_bytes);
        }

        const size_t arrival_bytes = ((size_t)kMaxBeams * n_heads + 1) * 4;
        if (cudaMalloc(&d_dec_picks, ((size_t)vocab_size + kPickRows - 1) / kPickRows * 8) != cudaSuccess ||
            cudaMalloc(&d_dec_arrivals, arrival_bytes) != cudaSuccess ||
            cudaMemsetAsync(d_dec_arrivals, 0, arrival_bytes, ctx.stream) != cudaSuccess) {
            g_last_error = "Could not allocate the Moonshine decoder's picks and arrival counters";
            return false;
        }

        room.pinned(h_state_pin, sizeof(MsDecState));
        room.pinned(h_tok_pin,   (size_t)kMaxCacheLen * 4);
        if (!room.made("the decoder")) return false;

        // Pre-allocate audio buffers up to ~30s so decoder CUDA Graphs never invalidate!
        return ensure_audio(480000) && ensure_encoder_buffers(8192, 2816, 1536) && ensure_cross_buffers(1536);
    }

    void ensure_bf12_packed() {
        if (bf12_pool.ready) return;
        std::vector<tfcuda::Bf12Spec> specs;
        specs.reserve((size_t)n_dec * 6 + 1);
        auto add = [&](uint64_t src_off, int N, int K) {
            if (bf12_index.count(src_off)) return;
            bf12_index[src_off] = specs.size();
            specs.push_back({ src_off, N, K });
        };
        add(dec_embed.f16, vocab_size, D);
        for (int l = 0; l < n_dec; ++l) {
            const auto& L = dec_layers[l];
            add(L.self_qkv.f16, 3 * D, D);
            add(L.self_o.f16,   D,     D);
            add(L.cross_q.f16,  D,     D);
            add(L.cross_o.f16,  D,     D);
            add(L.fc1.f16,      2 * I, D);
            add(L.fc2.f16,      D,     I);
        }
        if (!bf12_pool.build(ctx, fn_pack_bf12, weights, specs)) {
            bf12_index.clear();
            bf12_pool.ready = true;
        }
    }

    bool has_bf12(const DecMatOff& mat) const {
        auto it = bf12_index.find(mat.f16);
        return it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid;
    }

    void launch_dec_gemv(
        void* x_in, const DecMatOff& mat, uint64_t bias_off, uint64_t ln_w_off,
        void* out, int N, int K, int flags, int qm, int rows, bool is_lm = false)
    {
        const uint32_t gy = (uint32_t)rows;
        const void* bp = bias_off ? wptr(bias_off) : d_dummy;
        const void* lp = ln_w_off ? wptr(ln_w_off) : d_dummy;

        if (qm == 0) {
            auto it = bf12_index.find(mat.f16);
            if (it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid) {
                const auto& bm = bf12_pool.mats[it->second];
                MsDecGemvParams gp { N, K, flags, bm.n_esc };
                const void* wh = bf12_pool.d_hi8 + bm.hi8_off;
                const void* wl = bf12_pool.d_lo4 + bm.lo4_off;
                const void* ep = bf12_pool.d_esc_ptr + bm.esc_ptr_off;
                const void* ec = bf12_pool.d_esc_col + bm.esc_col_off;
                const void* ev = bf12_pool.d_esc_val + bm.esc_val_off;
                last_formats |= 1 << kBf12;
                if (is_lm) {
                    void* a[] = { &d_dec_state, &x_in, &wh, &wl, &ep, &ec, &ev, &lp, &out, &gp };
                    launch(fn_dec_gemv_bf12_lm, (uint32_t)((N + 7) / 8), gy, 1, 128, 1, 1, a);
                } else {
                    void* a[] = { &d_dec_state, &x_in, &wh, &wl, &ep, &ec, &ev, &bp, &lp, &out, &gp };
                    launch(fn_dec_gemv_bf12, (uint32_t)((N + 3) / 4), gy, 1, 128, 1, 1, a);
                }
                return;
            }
            qm = 2;
        }

        MsDecGemvParams gp { N, K, flags, 0 };
        last_formats |= 1 << (qm == kQ8 ? kQ8 : kFp16);
        if (qm == 1) {
            const void *wq = wptr(mat.q8), *ws = wptr(mat.q8_s);
            if (is_lm) {
                void* a[] = { &d_dec_state, &x_in, &wq, &ws, &lp, &out, &gp };
                launch(fn_dec_gemv_q8_lm, (uint32_t)((N + 7) / 8), gy, 1, 128, 1, 1, a);
            } else {
                void* a[] = { &d_dec_state, &x_in, &wq, &ws, &bp, &lp, &out, &gp };
                launch(fn_dec_gemv_q8, (uint32_t)((N + 3) / 4), gy, 1, 128, 1, 1, a);
            }
            return;
        }

        const void* wf = wptr(mat.f16);
        if (is_lm) {
            void* a[] = { &d_dec_state, &x_in, &wf, &lp, &out, &gp };
            launch(fn_dec_gemv_f16_lm, (uint32_t)((N + 7) / 8), gy, 1, 128, 1, 1, a);
        } else {
            void* a[] = { &d_dec_state, &x_in, &wf, &bp, &lp, &out, &gp };
            launch(fn_dec_gemv_f16, (uint32_t)((N + 3) / 4), gy, 1, 128, 1, 1, a);
        }
    }

    DecRows greedy_rows() {
        DecRows d;
        d.x = d_dec_x; d.qkv = d_dec_qkv; d.ctx = d_dec_ctx; d.mlp = d_dec_mlp;
        d.xattn_part = d_dec_xattn_part; d.logits = d_dec_logits;
        d.K = &d_self_K; d.V = &d_self_V;
        return d;
    }

    // Every decoder layer for d.rows rows (x already holds the embeddings).
    void encode_dec_layers(int qm, DecRows& d) {
        const uint32_t R = (uint32_t)d.rows;
        const void* invf = wptr(rope_inv_freq);
        for (int l = 0; l < n_dec; ++l) {
            const auto& ly = dec_layers[l];

            // Self-Attention: Fused(LN1 + QKV) -> RoPE+KV+Attn -> O_proj + res
            launch_dec_gemv(d.x, ly.self_qkv, 0, ly.ln1_w, d.qkv, 3 * D, D, 4, qm, d.rows);
            {
                void *sk = (*d.K)[l], *sv = (*d.V)[l];
                void* a[] = { &d_dec_state, &d.qkv, &invf, &sk, &sv, &d.slots, &d.ctx };
                launch(fn_dec_self_attn, (uint32_t)n_heads, R, 1, 256, 1, 1, a);
            }
            launch_dec_gemv(d.ctx, ly.self_o, 0, 0, d.x, D, D, 2, qm, d.rows);

            // Cross-Attention: Fused(LN2 + Q_cross) -> Split-K=8 CrossAttn -> O_cross + res
            launch_dec_gemv(d.x, ly.cross_q, 0, ly.ln2_w, d.qkv, D, D, 4, qm, d.rows);
            {
                void *ck = d_cross_K[l], *cv = d_cross_V[l];
                void* a[] = { &d_dec_state, &d.qkv, &ck, &cv, &d.xattn_part, &d_dec_arrivals, &d.ctx };
                launch(fn_dec_xattn, (uint32_t)kXAttnSplit, (uint32_t)n_heads, R, 128, 1, 1, a);
            }
            launch_dec_gemv(d.ctx, ly.cross_o, 0, 0, d.x, D, D, 2, qm, d.rows);

            // SwiGLU MLP: Fused(LN3 + fc1 + SwiGLU) -> fc2 + bias + res
            {
                const void *lnw = wptr(ly.ln3_w), *fb = wptr(ly.fc1_b);
                uint32_t gx = (uint32_t)((I + 3) / 4);
                bool did_bf12 = false;
                if (qm == 0) {
                    auto it = bf12_index.find(ly.fc1.f16);
                    if (it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid) {
                        const auto& bm = bf12_pool.mats[it->second];
                        const void* wh = bf12_pool.d_hi8 + bm.hi8_off;
                        const void* wl = bf12_pool.d_lo4 + bm.lo4_off;
                        const void* ep = bf12_pool.d_esc_ptr + bm.esc_ptr_off;
                        const void* ec = bf12_pool.d_esc_col + bm.esc_col_off;
                        const void* ev = bf12_pool.d_esc_val + bm.esc_val_off;
                        int ne = bm.n_esc;
                        void* a[] = { &d_dec_state, &d.x, &lnw, &wh, &wl, &ep, &ec, &ev, &fb, &d.mlp, &ne };
                        launch(fn_dec_swiglu_bf12, gx, R, 1, 128, 1, 1, a);
                        last_formats |= 1 << kBf12;
                        did_bf12 = true;
                    }
                }
                if (!did_bf12) {
                    last_formats |= 1 << (qm == kQ8 ? kQ8 : kFp16);
                    if (qm == 1) {
                        const void *wq = wptr(ly.fc1.q8), *ws = wptr(ly.fc1.q8_s);
                        void* a[] = { &d_dec_state, &d.x, &lnw, &wq, &ws, &fb, &d.mlp };
                        launch(fn_dec_swiglu_q8, gx, R, 1, 128, 1, 1, a);
                    } else {
                        const void* wf = wptr(ly.fc1.f16);
                        MsDecGemvParams p { I, D, 0, 0 };
                        void* a[] = { &d_dec_state, &d.x, &lnw, &wf, &fb, &d.mlp, &p };
                        launch(fn_dec_swiglu_f16, gx, R, 1, 128, 1, 1, a);
                    }
                }
            }
            launch_dec_gemv(d.mlp, ly.fc2, ly.fc2_b, 0, d.x, D, I, 3, qm, d.rows);
        }
    }

    // Fused(dec.norm + tied LM head [vocab, D]) -> logits per row
    void encode_dec_head(int qm, DecRows& d) {
        launch_dec_gemv(d.x, dec_embed, 0, dec_norm_w, d.logits, vocab_size, D, 4, qm, d.rows, true);
    }

    // One greedy step: embedding, all layers, argmax and the GPU state commit.
    void encode_dec_step(int qm) {
        {
            const void* emb = wptr(dec_embed.f32);
            void* a[] = { &d_dec_state, &emb, &d_dec_x };
            launch(fn_dec_embed, (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1, a);
        }
        DecRows d = greedy_rows();
        encode_dec_layers(qm, d);
        if (qm == 2 || (qm == 0 && !has_bf12(dec_embed))) { // the head, the argmax and the commit in one launch
            const void *w = wptr(dec_embed.f16), *norm = wptr(dec_norm_w);
            void* arrivals = (uint32_t*)d_dec_arrivals + kMaxBeams * n_heads;
            MsDecGemvParams p { vocab_size, D, 0, 0 };
            void* a[] = { &d_dec_state, &d.x, &w, &norm, &d.logits, &d_dec_picks, &arrivals, &d_dec_out_tok, &p };
            launch(fn_dec_pick_f16, (uint32_t)((vocab_size + kPickRows - 1) / kPickRows), 1, 1, 128, 1, 1, a);
            last_formats |= 1 << kFp16;
        } else {
            encode_dec_head(qm, d);
            void* a[] = { &d_dec_state, &d_dec_logits, &d_dec_out_tok };
            launch(fn_dec_argmax, 1, 1, 1, 512, 1, 1, a);
        }
    }

    void free_beam_buffers() {
        free_dev(d_beam_x); free_dev(d_beam_qkv); free_dev(d_beam_ctx); free_dev(d_beam_mlp);
        free_dev(d_beam_part); free_dev(d_beam_logits); free_dev(d_beam_tokens);
        free_dev(d_beam_slots); free_dev(d_beam_lp); free_dev(d_beam_top);
        for (void*& p : d_beam_K) free_dev(p);
        for (void*& p : d_beam_V) free_dev(p);
        free_pin(h_beam_tokens); free_pin(h_beam_slots); free_pin(h_beam_lp); free_pin(h_beam_top);
    }

    bool ensure_beam_buffers() {
        if (d_beam_x) return true;
        Room room;
        const size_t R = kMaxBeams;
        room.card(d_beam_x,      R * D * 4);
        room.card(d_beam_qkv,    R * 3 * D * 4);
        room.card(d_beam_ctx,    R * D * 4);
        room.card(d_beam_mlp,    R * I * 4);
        room.card(d_beam_part,   R * n_heads * kXAttnSplit * 66 * 4);
        room.card(d_beam_logits, R * vocab_size * 4);
        room.card(d_beam_tokens, R * 4);
        room.card(d_beam_slots,  R * kMaxCacheLen * 4);
        room.card(d_beam_lp,     R * kMaxKeep * 4);
        room.card(d_beam_top,    R * kMaxKeep * 4);
        const size_t kv_bytes = R * n_heads * kMaxCacheLen * head_dim * 4;
        d_beam_K.assign(n_dec, nullptr);
        d_beam_V.assign(n_dec, nullptr);
        for (int l = 0; l < n_dec; ++l) {
            room.card(d_beam_K[l], kv_bytes);
            room.card(d_beam_V[l], kv_bytes);
        }
        room.pinned(h_beam_tokens, R * 4);
        room.pinned(h_beam_slots,  R * kMaxCacheLen * 4);
        room.pinned(h_beam_lp,     R * kMaxKeep * 4);
        room.pinned(h_beam_top,    R * kMaxKeep * 4);
        if (room.err != cudaSuccess) free_beam_buffers();
        return room.made("the beams");
    }

    // One beam step on `rows` rows: upload the step (state, tokens, slot table), embed,
    // all layers, fp32 log_softmax + top-K per row, and read the candidates back.
    void encode_beam_step(int qm, int rows, int keep, int cap) {
        cudaMemcpyAsync(d_dec_state, h_state_pin, sizeof(MsDecState), cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(d_beam_tokens, h_beam_tokens, (size_t)rows * 4, cudaMemcpyHostToDevice, ctx.stream);
        cudaMemcpyAsync(d_beam_slots, h_beam_slots, (size_t)rows * cap * 4, cudaMemcpyHostToDevice, ctx.stream);
        {
            const void* emb = wptr(dec_embed.f32);
            void* a[] = { &d_dec_state, &emb, &d_beam_tokens, &d_beam_x };
            launch(fn_beam_embed, (uint32_t)((D + 255) / 256), (uint32_t)rows, 1, 256, 1, 1, a);
        }
        DecRows d;
        d.rows = rows;
        d.x = d_beam_x; d.qkv = d_beam_qkv; d.ctx = d_beam_ctx; d.mlp = d_beam_mlp;
        d.xattn_part = d_beam_part; d.logits = d_beam_logits; d.slots = d_beam_slots;
        d.K = &d_beam_K; d.V = &d_beam_V;
        encode_dec_layers(qm, d);
        encode_dec_head(qm, d);
        {
            int V = vocab_size, K = keep;
            void* a[] = { &d_beam_logits, &d_beam_lp, &d_beam_top, &V, &K };
            launch(fn_beam_topk, (uint32_t)rows, 1, 1, 1024, 1, 1, a);
        }
        cudaMemcpyAsync(h_beam_lp, d_beam_lp, (size_t)rows * keep * 4, cudaMemcpyDeviceToHost, ctx.stream);
        cudaMemcpyAsync(h_beam_top, d_beam_top, (size_t)rows * keep * 4, cudaMemcpyDeviceToHost, ctx.stream);
    }

    int transcribe_beam(
        const float* audio, int n_samples, int quant_mode,
        int beams, int max_new_tokens, double length_penalty, int early_stopping,
        int* out_tokens, int max_out, double* out_ms_enc, double* out_ms_dec)
    {
        if (beams < 1 || beams > kMaxBeams) { g_last_error = "num_beams must be 1..8"; return -1; }
        if (max_new_tokens < 1 || max_new_tokens > kMaxCacheLen - 1) {
            g_last_error = "max_new_tokens must be 1..511";
            return -1;
        }
        if (early_stopping < 0 || early_stopping > 2) {
            g_last_error = "early_stopping must be 0, 1 or 2";
            return -1;
        }
        if (!audio || n_samples <= 0) { g_last_error = "empty audio"; return -1; }
        tfbeam::Config cfg;
        cfg.batch = 1;
        cfg.beams = beams;
        cfg.eos = eos_id;
        cfg.prompt_len = 1;
        cfg.max_length = max_new_tokens + 1;
        cfg.length_penalty = length_penalty;
        cfg.early = tfbeam::EarlyStop(early_stopping);
        tfbeam::Search search(cfg);

        if (quant_mode < kBf12 || quant_mode > kFp16) {
            g_last_error = "quant_mode must be 0 (bf12), 1 (q8) or 2 (fp16)";
            return -1;
        }
        if (quant_mode == kBf12) ensure_bf12_packed();
        last_formats = 0;
        const int T_enc = run_encoder(audio, n_samples, false, out_ms_enc);
        if (T_enc < 0) return -1;
        if (!ensure_beam_buffers()) return -1;

        const int rows = beams, keep = search.keep(), cap = max_new_tokens;
        MsDecState* st = static_cast<MsDecState*>(h_state_pin);
        *st = MsDecState{};
        st->cur_token     = bos_id;
        st->max_tokens    = max_new_tokens;
        st->eos_id        = eos_id;
        st->T_enc         = T_enc;
        st->D             = D;
        st->I             = I;
        st->n_heads       = n_heads;
        st->head_dim      = head_dim;
        st->rotary_dim    = rotary_dim;
        st->vocab_size    = vocab_size;
        st->quant_mode    = quant_mode;
        st->max_cache_len = cap;
        st->inv_sqrt_hd   = 1.0f / std::sqrt((float)head_dim);

        // Row r's history position t is in physical row slots[r][t]; a step writes
        // position `step` into each row's own physical row.
        int* next = static_cast<int*>(h_beam_tokens);
        int* slots = static_cast<int*>(h_beam_slots);
        std::vector<int> prior((size_t)rows * cap);
        std::fill_n(slots, (size_t)rows * cap, 0);
        for (int r = 0; r < rows; ++r) next[r] = bos_id;
        const float* lp = static_cast<const float*>(h_beam_lp);
        const int* top = static_cast<const int*>(h_beam_top);

        const DecGraphKey gk { quant_mode, 0, rows, cap };
        auto it = dec_graphs.find(gk);
        cudaGraphExec_t exec = (it != dec_graphs.end()) ? it->second : nullptr;
        if (!exec) {
            cudaGraph_t g = nullptr;
            tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
            cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
            const int outside = last_formats;
            last_formats = 0;
            if (ce == cudaSuccess) {
                encode_beam_step(quant_mode, rows, keep, cap);
                ce = tfcuda::end_capture(ctx, &g);
            }
            const int captured = last_formats;
            last_formats = outside;
            if (ce == cudaSuccess && g) {
                cudaGraphInstantiate(&exec, g, 0);
                cudaGraphDestroy(g);
                if (exec) { dec_graphs[gk] = exec; graph_formats[gk] = captured; }
            }
        }

        auto td0 = std::chrono::steady_clock::now();
        for (int step = 0;; ++step) {
            st->pos = step;
            if (exec) {
                const cudaError_t le = cudaGraphLaunch(exec, ctx.stream);
                if (le != cudaSuccess) {
                    g_last_error = std::string("Moonshine beam graph launch failed: ") + cudaGetErrorString(le);
                    return -1;
                }
                last_formats |= graph_formats[gk];
            } else {
                encode_beam_step(quant_mode, rows, keep, cap);
            }
            const cudaError_t ce = tfcuda::synchronize(ctx);
            if (ce != cudaSuccess) {
                g_last_error = std::string("Moonshine beam step failed: ") + cudaGetErrorString(ce);
                return -1;
            }
            if (!search.step(lp, top)) break;
            std::copy_n(slots, (size_t)rows * cap, prior.begin());
            for (int r = 0; r < rows; ++r) {
                const int parent = search.parents()[r];
                std::copy_n(prior.begin() + (size_t)parent * cap, step, slots + (size_t)r * cap);
                slots[(size_t)r * cap + step] = parent;
                next[r] = search.tokens()[r];
            }
        }
        if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        const std::vector<int> best = search.best(0);
        if (out_tokens && max_out > 0) {
            std::copy_n(best.begin(), std::min((int)best.size(), max_out), out_tokens);
        }
        return (int)best.size();
    }

    struct Frames { int L1, L2, T; };

    // The lengths behind the convolutions, or T < 1 for a clip that is too short for them.
    static Frames frames(int n_samples) {
        Frames f;
        f.L1 = (std::max(n_samples, 512) - 127) / 64 + 1;
        f.L2 = (f.L1 - 7) / 3 + 1;
        f.T  = (f.L2 - 3) / 2 + 1;
        return f;
    }

    int run_encoder(const float* audio, int n_samples, bool save_enc_f32, double* out_ms_enc) {
        auto t0 = std::chrono::steady_clock::now();
        const int n_eff = std::max(n_samples, 512);
        const Frames f = frames(n_samples);
        if (f.T < 1) { g_last_error = "Audio too short for conv stem"; return -1; }

        if (!ensure_audio((size_t)n_eff) || !ensure_encoder_buffers(f.L1, f.L2, f.T) || !ensure_cross_buffers(f.T)) return -1;
        cudaMemcpyAsync(d_audio, audio, (size_t)n_samples * 4, cudaMemcpyHostToDevice, ctx.stream);
        if (n_eff > n_samples) {
            cudaMemsetAsync((uint8_t*)d_audio + (size_t)n_samples * 4, 0, (size_t)(n_eff - n_samples) * 4, ctx.stream);
        }
        encode_audio(d_audio, n_eff, 1, f, nullptr, d_cross_K, d_cross_V, 0, save_enc_f32);

        if (save_enc_f32 || out_ms_enc) {
            cudaError_t ce = tfcuda::synchronize(ctx);
            if (ce != cudaSuccess) {
                g_last_error = std::string("run_encoder sync failed: ") + cudaGetErrorString(ce);
                return -1;
            }
        }
        if (out_ms_enc) *out_ms_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return f.T;
    }

    // Launches the encoder for `clips` clips of n_samples each, one after another in `audio`. The decoder's keys and values go to
    // clip `first` of cross_K / cross_V and those behind it. own: on the card, the frames of each of these clips that its sound begins, null
    // for all of them. The others get answers that no kernel reads.
    void encode_audio(void* audio, int n_samples, int clips, Frames f, void* own, const std::vector<void*>& cross_K, const std::vector<void*>& cross_V,
                      int first, bool save_enc_f32) {
        const int L1 = f.L1, L2 = f.L2, T_enc = f.T;
        const int rows2 = clips * L2, rows = clips * T_enc;
        const uint32_t B = (uint32_t)clips;

        // 1. Conv1 (1 -> D, k=127, s=64) as one FP32 product with all windows; the GroupNorm takes its tanh
        {
            Conv1Params p { n_samples, L1, D };
            void* a[] = { &audio, &d_im2col, &p };
            launch(fn_conv1, (uint32_t)((L1 + 7) / 8), B, 1, 128, 8, 1, a);
            tfcuda::lt_gemm_nt(ctx, clips * L1, D, 128, CUDA_R_32F, d_im2col, CUDA_R_32F, wptr(enc_conv1_w), CUDA_R_32F, d_c1_out);
        }

        // 2. GroupNorm(1, D, eps=1e-5) -> d_gn_f16 -> im2col2 -> Conv2 -> GELU -> im2col3 -> Conv3 -> GELU
        {
            Gn1Params gp { L1 * D, L1, D, 256, 1e-5f };
            void* a1[] = { &d_c1_out, &d_gn_pd, &d_gn_pd2, &gp };
            launch(fn_gn1_part, 256, B, 1, 256, 1, 1, a1);
            void* a2[] = { &d_c1_out, &d_gn_pd, &d_gn_pd2, &d_gn_stats, &gp };
            launch(fn_gn1_fin, B, 1, 1, 256, 1, 1, a2);
            const void *gw = wptr(enc_gn_w), *gb = wptr(enc_gn_b);
            void* a3[] = { &d_c1_out, &d_gn_stats, &gw, &gb, &d_gn_f16, &gp };
            launch(fn_gn1_apply, (uint32_t)(((D >> 2) + 31) / 32), (uint32_t)((L1 + 7) / 8), B, 32, 8, 1, a3);

            Im2ColParams ip2 { L2, D, 7, 3, L1 };
            void* a4[] = { &d_gn_f16, &d_im2col, &ip2 };
            launch(fn_im2col, (uint32_t)((((7 * D) >> 2) + 31) / 32), (uint32_t)((L2 + 7) / 8), B, 32, 8, 1, a4);
        }

        lt.gemm_nt(d_im2col, wptr(enc_conv2_w), d_c2_f32, rows2, 2 * D, 7 * D, true, 1.0f, 0.0f);
        {
            BiasActParams bp2 { rows2, 2 * D, 1 };
            const void* c2b = wptr(enc_conv2_b);
            void* a[] = { &d_c2_f32, &c2b, &d_c2_f16, &bp2 };
            launch(fn_bias_gelu, (uint32_t)((((2 * D) >> 2) + 31) / 32), (uint32_t)((rows2 + 7) / 8), 1, 32, 8, 1, a);

            Im2ColParams ip3 { T_enc, 2 * D, 3, 2, L2 };
            void* a2[] = { &d_c2_f16, &d_im2col, &ip3 };
            launch(fn_im2col, (uint32_t)((((6 * D) >> 2) + 31) / 32), (uint32_t)((T_enc + 7) / 8), B, 32, 8, 1, a2);
        }

        lt.gemm_nt(d_im2col, wptr(enc_conv3_w), d_enc_qkv, rows, D, 6 * D, true, 1.0f, 0.0f);
        {
            BiasActParams bp3 { rows, D, 0 };
            const void* c3b = wptr(enc_conv3_b);
            void* a[] = { &d_enc_qkv, &c3b, &d_enc_x, &bp3 };
            launch(fn_bias_gelu, (uint32_t)(((D >> 2) + 31) / 32), (uint32_t)((rows + 7) / 8), 1, 32, 8, 1, a);
        }

        // 3. Encoder Transformer layers (cuBLASLt FP16/FP32-accum + Tensor Core FlashAttn-2!)
        EncAttnParams ap_enc { T_enc, D, n_heads, head_dim, rotary_dim, 1.0f / std::sqrt((float)head_dim) };
        const void* invf = wptr(rope_inv_freq);
        AddBiasParams abp { rows, D };
        int D4 = D >> 2, I4 = I >> 2;

        for (int l = 0; l < n_enc; ++l) {
            const auto& ly = enc_layers[l];
            {
                LnNoBiasParams lp { rows, D, 0, 1e-5f };
                const void* lw = wptr(ly.ln1_w);
                void* a[] = { &d_enc_x, &lw, &d_enc_h16, &d_dummy, &lp };
                launch(fn_ln_nobias, (uint32_t)rows, 1, 1, 128, 1, 1, a);
            }
            lt.gemm_nt(d_enc_h16, wptr(ly.qkv_w), d_enc_qkv, rows, 3 * D, D, true, 1.0f, 0.0f);
            {
                void* a1[] = { &d_enc_qkv, &invf, &d_enc_Q, &d_enc_K, &d_enc_V, &ap_enc };
                launch(fn_qkv_rope, (uint32_t)n_heads, (uint32_t)T_enc, B, 64, 1, 1, a1);
                void* a2[] = { &d_enc_Q, &d_enc_K, &d_enc_V, &d_enc_ctx16, &own, &ap_enc };
                launch(fn_enc_attn, (uint32_t)((T_enc + 63) / 64), (uint32_t)n_heads, B, 128, 1, 1, a2);
            }
            lt.gemm_nt(d_enc_ctx16, wptr(ly.o_w), d_enc_x, rows, D, D, true, 1.0f, 1.0f);

            {
                LnNoBiasParams lp { rows, D, 0, 1e-5f };
                const void* lw = wptr(ly.ln2_w);
                void* a[] = { &d_enc_x, &lw, &d_enc_h16, &d_dummy, &lp };
                launch(fn_ln_nobias, (uint32_t)rows, 1, 1, 128, 1, 1, a);
            }
            lt.gemm_nt(d_enc_h16, wptr(ly.fc1_w), d_enc_mlp32, rows, I, D, true, 1.0f, 0.0f);
            {
                BiasActParams bpm { rows, I, 1 };
                const void* fb1 = wptr(ly.fc1_b);
                void* a[] = { &d_enc_mlp32, &fb1, &d_enc_mlp16, &bpm };
                launch(fn_bias_gelu, (uint32_t)((I4 + 31) / 32), (uint32_t)((rows + 7) / 8), 1, 32, 8, 1, a);
            }
            lt.gemm_nt(d_enc_mlp16, wptr(ly.fc2_w), d_enc_x, rows, D, I, true, 1.0f, 1.0f);
            {
                const void* fb2 = wptr(ly.fc2_b);
                void* a[] = { &d_enc_x, &fb2, &abp };
                launch(fn_add_bias, (uint32_t)((D4 + 31) / 32), (uint32_t)((rows + 7) / 8), 1, 32, 8, 1, a);
            }
        }

        // 4. Final Encoder LN + Precompute Cross-KV cache for all decoder layers!
        {
            LnNoBiasParams lp { rows, D, save_enc_f32 ? 1 : 0, 1e-5f };
            const void* lw = wptr(enc_ln_f_w);
            void* f32_dst = save_enc_f32 ? d_enc_out_f32 : d_dummy;
            void* a[] = { &d_enc_x, &lw, &d_enc_h16, &f32_dst, &lp };
            launch(fn_ln_nobias, (uint32_t)rows, 1, 1, 128, 1, 1, a);
        }
        for (int l = 0; l < n_dec; ++l) {
            lt.gemm_nt(d_enc_h16, wptr(dec_layers[l].cross_kv_w), d_enc_qkv, rows, 2 * D, D, true, 1.0f, 0.0f);
            const size_t before = (size_t)first * n_heads * T_enc * head_dim * 2;
            void *ck = (uint8_t*)cross_K[l] + before, *cv = (uint8_t*)cross_V[l] + before;
            void* a[] = { &d_enc_qkv, &ck, &cv, &ap_enc };
            launch(fn_scatter_ckv, (uint32_t)n_heads, (uint32_t)T_enc, B, 64, 1, 1, a);
        }
    }

    // Whether a step for that many places runs on the tensor cores. For four places and fewer the FP32 kernels are as fast.
    bool on_tensor_cores(int places) const { return places > 4 && D == kTileWidth && I == 4 * D; }

    // Copies the decoder's FP16 weights into tiles of 16 x 16, 37 MB for Tiny.
    cudaError_t pack_clips() {
        struct Matrix { uint64_t at; int rows, cols; };
        std::vector<Matrix> all{{dec_embed.f16, vocab_size, D}};
        for (const auto& ly : dec_layers)
            all.insert(all.end(), {{ly.self_qkv.f16, 3 * D, D}, {ly.self_o.f16, D, D}, {ly.cross_q.f16, D, D}, {ly.cross_o.f16, D, D},
                                   {ly.fc1.f16, 2 * I, D}, {ly.fc2.f16, D, I}});
        size_t bytes = 0;
        for (const Matrix& m : all) bytes += (size_t)((m.rows + 15) / 16 * 16) * m.cols * 2;
        if (const cudaError_t err = cudaMalloc(&d_clips_tiles, bytes)) return err;
        uint8_t* to = static_cast<uint8_t*>(d_clips_tiles);
        for (Matrix& m : all) {
            const void* w = wptr(m.at);
            void* a[] = { &w, &m.rows, &m.cols, &to };
            launch(fn_clips_pack, (uint32_t)((m.rows + 15) / 16), 1, 1, 256, 1, 1, a);
            clips_tiles[m.at] = to;
            to += (size_t)((m.rows + 15) / 16 * 16) * m.cols * 2;
        }
        if (ctx.call_error != cudaSuccess) free_dev(d_clips_tiles);  // the next batch starts again
        return ctx.call_error;
    }

    // Buffers for a batch of `clips` clips with `steps` tokens and `T_enc` encoder frames each.
    bool ensure_clips_buffers(int clips, int steps, int T_enc) {
        cudaError_t err = cudaSuccess;
        const auto get = [&](void*& p, size_t bytes) { free_dev(p); if (err == cudaSuccess) err = cudaMalloc(&p, bytes); };
        const auto pin = [&](void*& p, size_t bytes) { free_pin(p); if (err == cudaSuccess) err = cudaMallocHost(&p, bytes); };
        const size_t R = kMaxClips, arrival_bytes = (R * n_heads + 1) * 4;
        if (!ev_caller) {
            get(d_clips, sizeof(MsClips));
            get(d_clips_x, R * D * 4);
            get(d_clips_qkv, R * 3 * D * 4);
            get(d_clips_ctx, R * D * 4);
            get(d_clips_mlp, R * I * 4);
            get(d_clips_part, R * n_heads * kXAttnSplit * 66 * 4);
            get(d_clips_arrivals, arrival_bytes);
            get(d_clips_best, R * 8);
            get(d_clips_tokens, R * kMaxCacheLen * 4);
            pin(h_clips, 2 * sizeof(MsClips));
            pin(h_clips_tokens, R * kMaxCacheLen * 4);
            if (err == cudaSuccess) err = cudaMemsetAsync(d_clips_arrivals, 0, arrival_bytes, ctx.stream);
            if (err == cudaSuccess) err = cudaMemsetAsync(d_clips_best, 0, R * 8, ctx.stream);
            if (err == cudaSuccess) err = cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming);
        }
        const auto grow = [&](std::vector<void*>& K, std::vector<void*>& V, size_t& cap, size_t want, size_t bytes_each) {
            if (want <= cap || err != cudaSuccess) return;
            clear_clips_graphs();
            clear_encoder_graphs();
            cap = 0;
            K.resize(n_dec, nullptr);
            V.resize(n_dec, nullptr);
            for (void*& p : K) free_dev(p);
            for (void*& p : V) free_dev(p);
            for (void*& p : K) get(p, want * bytes_each);
            for (void*& p : V) get(p, want * bytes_each);
            if (err == cudaSuccess) cap = want;
        };
        grow(d_clips_K, d_clips_V, cap_clips_steps, (size_t)clips * steps, (size_t)n_heads * head_dim * 4);
        grow(d_clips_cross_K, d_clips_cross_V, cap_clips_frames, (size_t)clips * T_enc, (size_t)n_heads * head_dim * 2);
        if (err == cudaSuccess && on_tensor_cores(clips) && !d_clips_tiles) err = pack_clips();
        if (err != cudaSuccess) g_last_error = std::string("Moonshine batch buffers: ") + cudaGetErrorString(err);
        return err == cudaSuccess;
    }

    // Runs body() directly the first time and as a recorded graph from the second time on.
    template <class Body>
    void run_graphed(uint64_t key, Body body) {
        if (tfcuda::graph_has(ctx, key)) {
            tfcuda::graph_launch(ctx, key);
            return;
        }
        if (warmed_graphs.insert(key).second) {
            if (warmed_graphs.size() > 64) warmed_graphs.clear();
            body();
            return;
        }
        tfcuda::GraphCaptureGuard capture(ctx);
        if (capture.begin()) {
            body();
            if (capture.end(key)) {
                tfcuda::graph_evict_if_over(ctx, 16);
                tfcuda::graph_launch(ctx, key);
                return;
            }
        }
        body();
    }

    // One greedy step of up to `places` clips, 2, 4, 8, 16 or 32.
    void encode_clips_step(int places) {
        const int each = std::min(places, 16), size = each == 16 ? 3 : each == 8 ? 2 : each == 4 ? 1 : 0;
        const uint32_t groups = (uint32_t)(places / each), R = (uint32_t)places;
        const bool tensor = on_tensor_cores(places);
        const auto on_tiles = [&](CUfunction fn, void* x, uint64_t w_off, uint64_t ln_off, uint64_t bias_off, void* out, int N, int rows_of_block) {
            const void *w = clips_tiles.at(w_off), *ln = ln_off ? wptr(ln_off) : nullptr, *bias = bias_off ? wptr(bias_off) : nullptr;
            void* a[] = { &d_clips, &x, &w, &ln, &bias, &out, &N };
            launch(fn, (uint32_t)((places + 15) / 16), (uint32_t)((N + rows_of_block - 1) / rows_of_block), 1, 256, 1, 1, a);
        };
        const auto normed = [&](void* x, uint64_t w_off, uint64_t ln_off, uint64_t bias_off, void* out, int N, bool gated) {
            if (tensor) return on_tiles(gated ? fn_clips_gated_mma : fn_clips_normed_mma, x, w_off, ln_off, gated ? bias_off : 0, out, N, gated ? 32 : 64);
            const void *w = wptr(w_off), *ln = wptr(ln_off), *bias = gated ? wptr(bias_off) : d_dummy;
            MsDecGemvParams p { N, D, gated ? 8 : 0, 0 };
            void* a[] = { &d_clips, &x, &w, &ln, &bias, &out, &p };
            tfcuda::launch_kernel(ctx, fn_clips_normed[size], groups, (uint32_t)(gated ? (N + 7) / 8 : (N + 15) / 16), 1, 128, 1, 1,
                                  (uint32_t)(each * D * 4), a);
        };
        const auto plain = [&](void* x, uint64_t w_off, uint64_t bias_off, void* out, int N, int K) {
            if (tensor) return on_tiles(K == D ? fn_clips_plain_mma : fn_clips_down_mma, x, w_off, 0, bias_off, out, N, K == D ? 64 : 16);
            const void *w = wptr(w_off), *bias = bias_off ? wptr(bias_off) : d_dummy;
            MsDecGemvParams p { N, K, bias_off ? 3 : 2, 0 };
            void* a[] = { &d_clips, &x, &w, &bias, &out, &p };
            launch(fn_clips_plain[size], groups, (uint32_t)((N + 7) / 8), 1, 128, 1, 1, a);
        };
        const int split = places <= 8 ? 8 : places == 16 ? 4 : 2; // enough blocks for the cards at hand, and no more
        const void* invf = wptr(rope_inv_freq);
        {
            const void* emb = wptr(dec_embed.f32);
            void* a[] = { &d_clips, &emb, &d_clips_x };
            launch(fn_clips_embed, (uint32_t)((D + 255) / 256), R, 1, 256, 1, 1, a);
        }
        for (int l = 0; l < n_dec; ++l) {
            const auto& ly = dec_layers[l];
            normed(d_clips_x, ly.self_qkv.f16, ly.ln1_w, 0, d_clips_qkv, 3 * D, false);
            {
                void* a[] = { &d_clips, &d_clips_qkv, &invf, &d_clips_K[l], &d_clips_V[l], &d_clips_ctx };
                launch(fn_clips_self_attn, (uint32_t)n_heads, R, 1, 256, 1, 1, a);
            }
            plain(d_clips_ctx, ly.self_o.f16, 0, d_clips_x, D, D);
            normed(d_clips_x, ly.cross_q.f16, ly.ln2_w, 0, d_clips_qkv, D, false);
            {
                void* a[] = { &d_clips, &d_clips_qkv, &d_clips_cross_K[l], &d_clips_cross_V[l], &d_clips_part, &d_clips_arrivals, &d_clips_ctx };
                launch(fn_clips_cross[split == 8 ? 2 : split == 4 ? 1 : 0], (uint32_t)split, (uint32_t)n_heads, R, 128, 1, 1, a);
            }
            plain(d_clips_ctx, ly.cross_o.f16, 0, d_clips_x, D, D);
            normed(d_clips_x, ly.fc1.f16, ly.ln3_w, ly.fc1_b, d_clips_mlp, I, true);
            plain(d_clips_mlp, ly.fc2.f16, ly.fc2_b, d_clips_x, D, I);
        }
        {
            const void *w = wptr(dec_embed.f16), *norm = wptr(dec_norm_w);
            void* arrivals = (uint32_t*)d_clips_arrivals + kMaxClips * n_heads;
            if (tensor) {
                void* a[] = { &d_clips, &d_clips_x, &clips_tiles.at(dec_embed.f16), &norm, &d_clips_best, &arrivals, &d_clips_tokens, &vocab_size };
                return launch(fn_clips_pick_mma[places > 16], 1, (uint32_t)((vocab_size + 255) / 256), 1, 256, 1, 1, a);
            }
            MsDecGemvParams p { vocab_size, D, 0, 0 };
            void* a[] = { &d_clips, &d_clips_x, &w, &norm, &d_clips_best, &arrivals, &d_clips_tokens, &p };
            tfcuda::launch_kernel(ctx, fn_clips_pick[size], groups, (uint32_t)((vocab_size + kPickRows - 1) / kPickRows), 1, 128, 1, 1,
                                  (uint32_t)(each * D * 4), a);
        }
    }

    // The new tokens that a clip may get when the caller does not say.
    int token_budget(int n_samples, int max_new_tokens) const {
        if (max_new_tokens <= 0) {
            double sec = (double)n_samples / 16000.0;
            max_new_tokens = std::clamp((int)std::ceil(sec * 6.5) + 10, 16, std::min(max_pos, kMaxCacheLen - 1));
        }
        return std::min(max_new_tokens, kMaxCacheLen - 1);
    }

    // The recorded step for that many places, or null if recording failed.
    cudaGraphExec_t clips_graph(int places) {
        cudaGraphExec_t& exec = clips_graphs[places];
        if (exec) return exec;
        cudaGraph_t g = nullptr;
        tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
        cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            encode_clips_step(places);
            ce = tfcuda::end_capture(ctx, &g);
        }
        if (ce == cudaSuccess && g) {
            if (cudaGraphInstantiate(&exec, g, 0) != cudaSuccess) exec = nullptr;
            cudaGraphDestroy(g);
        }
        return exec;
    }

    // Greedy decoding of `clips` clips of n_samples each together, in FP16. `audio` is on the host, or with on_card on this card, where
    // it is complete once the work queued on `caller` is. Clip c gets out_lengths[c] tokens at out_tokens + c * max_out.
    // `frames_of`: the frames of each clip that its sound begins, or null where no clip is filled up with silence. The original leaves the
    // others out of every attention, but counts the silence in the group norm.
    int transcribe_batch(uintptr_t audio, bool on_card, uintptr_t caller, int clips, int n_samples, const int* frames_of, int max_new_tokens,
                         int* out_tokens, int max_out, int* out_lengths, double* out_ms_enc, double* out_ms_dec) {
        auto t0 = std::chrono::steady_clock::now();
        if (!audio || n_samples <= 0) { g_last_error = "empty audio"; return -1; }
        if (clips < 1 || clips > kMaxClips) { g_last_error = "a batch has 1..32 clips"; return -1; }
        const auto failed = [&](const char* what, cudaError_t e) {
            if (e == cudaSuccess) return false;
            g_last_error = std::string("Moonshine batch ") + what + " failed: " + cudaGetErrorString(e);
            return true;
        };
        const Frames f = frames(n_samples);
        if (f.T < 1) { g_last_error = "Audio too short for conv stem"; return -1; }
        if (frames_of && !std::all_of(frames_of, frames_of + clips, [&](int n) { return n >= 1 && n <= f.T; })) {
            g_last_error = "a clip has 1 frame to all frames of the batch";
            return -1;
        }
        const int max_tok = token_budget(n_samples, max_new_tokens);
        if (!out_tokens || !out_lengths || max_out < max_tok) { g_last_error = "no room for the tokens"; return -1; }
        const size_t samples = (size_t)clips * n_samples;
        tfcuda::DeviceSpan span;
        if (on_card && !tfcuda::make_device_span(audio, samples * 4, 4, caller, ctx.device_id, span, g_last_error)) return -1;

        int places = 2;
        while (places < clips) places *= 2;
        const int stride = (max_tok + 63) / 64 * 64;
        last_formats = 0;
        if (!ensure_clips_buffers(places, stride, f.T)) return -1;
        // A layer of Tiny's encoder touches 16 KB per frame. An L2 that is large for the number of cores belongs to slow memory: there a group fits.
        const bool large_l2 = ctx.l2_bytes / std::max(ctx.sm_count, 1) >= (512 << 10);
        const int together = std::min(clips, std::max(1, (large_l2 ? ctx.l2_bytes / (16 << 10) : kEncodeFrames) / f.T));
        if (!ensure_audio(samples) || !ensure_encoder_buffers(together * f.L1, together * f.L2, together * f.T)) return -1;
        if (on_card && (failed("wait for the caller", cudaEventRecord(ev_caller, span.stream)) ||
                        failed("wait for the caller", cudaStreamWaitEvent(ctx.stream, ev_caller, 0)))) return -1;
        if (failed("audio copy", cudaMemcpyAsync(d_audio, (const void*)audio, samples * 4,
                                                 on_card ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, ctx.stream))) return -1;
        MsClips *up = static_cast<MsClips*>(h_clips), *st = up + 1;
        *up = *st = MsClips{};
        up->s.max_tokens    = max_tok;
        up->s.eos_id        = eos_id;
        up->s.T_enc         = f.T;
        up->s.D             = D;
        up->s.I             = I;
        up->s.n_heads       = n_heads;
        up->s.head_dim      = head_dim;
        up->s.rotary_dim    = rotary_dim;
        up->s.vocab_size    = vocab_size;
        up->s.quant_mode    = kFp16;
        up->s.max_cache_len = stride;
        up->s.inv_sqrt_hd   = 1.0f / std::sqrt((float)head_dim);
        up->count = clips;
        for (int c = 0; c < clips; ++c) { up->row[c] = c; up->token[c] = bos_id; up->own[c] = frames_of ? frames_of[c] : f.T; }
        if (failed("state upload", cudaMemcpyAsync(d_clips, h_clips, sizeof(MsClips), cudaMemcpyHostToDevice, ctx.stream))) return -1;

        int* const own = static_cast<MsClips*>(d_clips)->own;  // on the card; the decoder writes other parts of the state
        for (int first = 0; first < clips; first += together) {
            const int now = std::min(together, clips - first);
            const uint64_t key = (uint64_t)n_samples << 16 | (uint64_t)first << 8 | (uint64_t)now;
            run_graphed(key, [&] {
                encode_audio((float*)d_audio + (size_t)first * n_samples, n_samples, now, f, own + first, d_clips_cross_K, d_clips_cross_V, first, false);
            });
        }
        if (out_ms_enc) {
            if (failed("encoder", tfcuda::synchronize(ctx))) return -1;
            *out_ms_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        const auto td0 = std::chrono::steady_clock::now();
        st->count = clips; // until the first state comes back
        last_formats = 1 << kFp16;
        const auto finished = [&] { return st->s.done != 0; };
        const auto step = [&] {
            // The state on the host may be some steps old. Clips only leave, so it never counts too few.
            const int going = static_cast<const volatile MsClips*>(st)->count;
            while (places > 2 && going > 0 && going <= places / 2) places /= 2;
            if (cudaGraphExec_t exec = clips_graph(places)) {
                if (cudaError_t err = cudaGraphLaunch(exec, ctx.stream)) return err;
            } else {
                encode_clips_step(places);
            }
            if (ctx.call_error != cudaSuccess) return ctx.call_error;
            return cudaMemcpyAsync(st, d_clips, sizeof(MsClips), cudaMemcpyDeviceToHost, ctx.stream);
        };
        if (failed("decode", tfcuda::run_batches(ctx, max_tok, step, finished))) return -1;
        if (!finished()) {
            g_last_error = "Moonshine batch decode made no progress (GPU state not advancing)";
            return -1;
        }
        const size_t written = (size_t)clips * stride * 4;
        if (failed("token readback", cudaMemcpyAsync(h_clips_tokens, d_clips_tokens, written, cudaMemcpyDeviceToHost, ctx.stream)) ||
            failed("token readback", tfcuda::synchronize(ctx))) return -1;
        for (int c = 0; c < clips; ++c) {
            const int n = st->length[c];
            if (n < 1 || n > max_tok) {
                g_last_error = "Moonshine batch reported " + std::to_string(n) + " tokens for a budget of " + std::to_string(max_tok);
                return -1;
            }
            std::copy_n(static_cast<const int*>(h_clips_tokens) + (size_t)c * stride, n, out_tokens + (size_t)c * max_out);
            out_lengths[c] = n;
        }
        if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        return clips;
    }

    int transcribe(
        const float* audio, int n_samples,
        int quant_mode, int max_new_tokens, int steps_per_batch,
        int* out_tokens, int max_out,
        double* out_ms_enc, double* out_ms_dec,
        float* probe_enc_out = nullptr, int* probe_T_enc = nullptr,
        float* probe_step0_logits = nullptr)
    {
        if (quant_mode < kBf12 || quant_mode > kFp16) {
            g_last_error = "quant_mode must be 0 (bf12), 1 (q8) or 2 (fp16)";
            return -1;
        }
        if (quant_mode == kBf12) ensure_bf12_packed();
        last_formats = 0;
        bool want_enc_probe = (probe_enc_out != nullptr);
        int T_enc = run_encoder(audio, n_samples, want_enc_probe, out_ms_enc);
        if (T_enc < 0) return -1;

        if (probe_T_enc) *probe_T_enc = T_enc;
        // Every transfer and sync below is checked: on any failure the call returns -1 and
        // never hands back what the pinned buffers held from an earlier call.
        auto failed = [&](const char* what, cudaError_t e) {
            if (e == cudaSuccess) return false;
            g_last_error = std::string("Moonshine ") + what + " failed: " + cudaGetErrorString(e);
            return true;
        };
        if (want_enc_probe &&
            failed("encoder probe readback",
                   cudaMemcpy(probe_enc_out, d_enc_out_f32, (size_t)T_enc * D * 4, cudaMemcpyDeviceToHost))) {
            return -1;
        }

        const int max_tok = token_budget(n_samples, max_new_tokens);

        MsDecState* st = static_cast<MsDecState*>(h_state_pin);
        st->pos           = 0;
        st->cur_token     = bos_id;
        st->max_tokens    = max_tok;
        st->eos_id        = eos_id;
        st->T_enc         = T_enc;
        st->D             = D;
        st->I             = I;
        st->n_heads       = n_heads;
        st->head_dim      = head_dim;
        st->rotary_dim    = rotary_dim;
        st->vocab_size    = vocab_size;
        st->quant_mode    = quant_mode;
        st->done          = 0;
        st->n_out         = 0;
        st->max_cache_len = kMaxCacheLen;
        st->inv_sqrt_hd   = 1.0f / std::sqrt((float)head_dim);

        auto td0 = std::chrono::steady_clock::now();
        if (failed("decoder state upload",
                   cudaMemcpyAsync(d_dec_state, h_state_pin, sizeof(MsDecState), cudaMemcpyHostToDevice, ctx.stream))) {
            return -1;
        }

        // Optional step-0 probe
        if (probe_step0_logits) {
            encode_dec_step(quant_mode);
            if (failed("step-0 logits readback",
                       cudaMemcpyAsync(probe_step0_logits, d_dec_logits, (size_t)vocab_size * 4, cudaMemcpyDeviceToHost, ctx.stream)) ||
                failed("decoder state readback",
                       cudaMemcpyAsync(h_state_pin, d_dec_state, sizeof(MsDecState), cudaMemcpyDeviceToHost, ctx.stream)) ||
                failed("step-0 sync", tfcuda::synchronize(ctx))) {
                return -1;
            }
        }

        int K = (steps_per_batch > 0) ? steps_per_batch : 1;
        DecGraphKey gk { quant_mode, K, 1, 0 };
        auto it = dec_graphs.find(gk);
        cudaGraphExec_t exec = (it != dec_graphs.end()) ? it->second : nullptr;

        if (!exec && !st->done && st->n_out < max_tok) {
            cudaGraph_t g = nullptr;
            tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
            cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
            const int outside = last_formats;
            last_formats = 0;
            if (ce == cudaSuccess) {
                for (int s = 0; s < K; ++s) encode_dec_step(quant_mode);
                ce = tfcuda::end_capture(ctx, &g);
            }
            const int captured = last_formats;
            last_formats = outside;
            if (ce == cudaSuccess && g) {
                cudaGraphInstantiate(&exec, g, 0);
                cudaGraphDestroy(g);
                if (exec) { dec_graphs[gk] = exec; graph_formats[gk] = captured; }
            }
        }

        const auto finished = [&] { return st->done || st->n_out >= max_tok; };
        if (!finished()) {
            const auto batch = [&] {
                if (exec) {
                    if (cudaError_t err = cudaGraphLaunch(exec, ctx.stream)) return err;
                    last_formats |= graph_formats[gk];
                } else {
                    for (int s = 0; s < K; ++s) encode_dec_step(quant_mode);
                }
                if (ctx.call_error != cudaSuccess) return ctx.call_error;
                return cudaMemcpyAsync(h_state_pin, d_dec_state, sizeof(MsDecState), cudaMemcpyDeviceToHost, ctx.stream);
            };
            if (failed("decode", tfcuda::run_batches(ctx, (max_tok - st->n_out + K - 1) / K, batch, finished))) return -1;
            if (!finished()) {
                g_last_error = "Moonshine decode made no progress (GPU state not advancing)";
                return -1;
            }
        }

        int n_gen = st->n_out;
        if (n_gen < 0 || n_gen > max_tok) {
            g_last_error = "Moonshine decoder reported " + std::to_string(n_gen) +
                           " tokens for a budget of " + std::to_string(max_tok);
            return -1;
        }
        if (n_gen > 0 &&
            (failed("token readback",
                    cudaMemcpyAsync(h_tok_pin, d_dec_out_tok, (size_t)n_gen * 4, cudaMemcpyDeviceToHost, ctx.stream)) ||
             failed("token readback sync", tfcuda::synchronize(ctx)))) {
            return -1;
        }
        if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        if (out_tokens && max_out > 0 && n_gen > 0) {
            int n_copy = std::min(n_gen, max_out);
            std::memcpy(out_tokens, h_tok_pin, (size_t)n_copy * 4);
        }
        return n_gen;
    }

    ~MoonshineCudaEngine() {
        clear_dec_graphs();
        clear_clips_graphs();
        bf12_pool.destroy();
        lt.destroy();
        free_dev(d_audio); free_dev(d_c1_out); free_dev(d_gn_pd); free_dev(d_gn_pd2); free_dev(d_gn_stats);
        free_dev(d_gn_f16); free_dev(d_im2col); free_dev(d_c2_f32); free_dev(d_c2_f16);
        free_dev(d_enc_x); free_dev(d_enc_h16); free_dev(d_enc_qkv);
        free_dev(d_enc_Q); free_dev(d_enc_K); free_dev(d_enc_V);
        free_dev(d_enc_ctx16); free_dev(d_enc_mlp32); free_dev(d_enc_mlp16); free_dev(d_enc_out_f32);
        for (void*& p : d_cross_K) free_dev(p);
        for (void*& p : d_cross_V) free_dev(p);
        free_dev(d_dec_state); free_dev(d_dec_out_tok);
        free_dev(d_dec_x); free_dev(d_dec_qkv); free_dev(d_dec_ctx); free_dev(d_dec_mlp);
        free_dev(d_dec_xattn_part); free_dev(d_dec_logits); free_dev(d_dummy);
        for (void*& p : d_self_K) free_dev(p);
        for (void*& p : d_self_V) free_dev(p);
        free_dev(d_dec_picks); free_dev(d_dec_arrivals);
        for (void** p : { &d_clips_tiles, &d_clips, &d_clips_x, &d_clips_qkv, &d_clips_ctx, &d_clips_mlp, &d_clips_part, &d_clips_arrivals, &d_clips_best, &d_clips_tokens })
            free_dev(*p);
        for (auto* of : { &d_clips_K, &d_clips_V, &d_clips_cross_K, &d_clips_cross_V }) for (void*& p : *of) free_dev(p);
        free_pin(h_clips); free_pin(h_clips_tokens);
        if (ev_caller) cudaEventDestroy(ev_caller);
        free_pin(h_state_pin); free_pin(h_tok_pin);
        free_beam_buffers();
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

const char* tf_ms_last_error() { return g_last_error.c_str(); }

void tf_ms_destroy(void* handle);
void* tf_ms_create(const char* ms_cuh_path, const char* tfw_path) {
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path passed to tf_ms_create";
        return nullptr;
    }
    auto* eng = new MoonshineCudaEngine();
    if (!eng->init(ms_cuh_path, tfw_path)) {
        delete eng;
        return nullptr;
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_ms_destroy(eng);
        return nullptr;
    }
    return (void*)eng;
}

void tf_ms_destroy(void* handle) {
    delete static_cast<MoonshineCudaEngine*>(handle);
}

int tf_ms_hidden_size(void* handle) { return handle ? static_cast<MoonshineCudaEngine*>(handle)->D : 0; }
int tf_ms_vocab_size(void* handle)  { return handle ? static_cast<MoonshineCudaEngine*>(handle)->vocab_size : 0; }
int tf_ms_bos_id(void* handle)      { return handle ? static_cast<MoonshineCudaEngine*>(handle)->bos_id : 1; }
int tf_ms_eos_id(void* handle)      { return handle ? static_cast<MoonshineCudaEngine*>(handle)->eos_id : 2; }

// Bitmask (1 << format: 0 bf12, 1 q8, 2 fp16) of the decoder weight formats the last
// transcribe / beam / probe call dispatched.
int tf_ms_last_formats(void* handle) {
    return handle ? static_cast<MoonshineCudaEngine*>(handle)->last_formats : 0;
}

int tf_ms_get_bf12_stats(void* handle, int* out_escapes, int* out_hi8_kb, int* out_lo4_kb) {
    if (!handle) return -1;
    auto* e = static_cast<MoonshineCudaEngine*>(handle);
    e->ensure_bf12_packed();
    if (out_escapes) *out_escapes = e->bf12_pool.total_escapes;
    if (out_hi8_kb)  *out_hi8_kb  = (int)(e->bf12_pool.total_hi8 / 1024);
    if (out_lo4_kb)  *out_lo4_kb  = (int)(e->bf12_pool.total_lo4 / 1024);
    return (int)e->bf12_pool.mats.size();
}

int tf_ms_get_cubin_path(void* handle, char* buf, int cap) {
    if (!handle || !buf || cap <= 0) return -1;
    std::snprintf(buf, (size_t)cap, "%s", static_cast<MoonshineCudaEngine*>(handle)->cubin_path.c_str());
    return 0;
}

int tf_ms_transcribe(
    void* handle,
    const float* audio, int n_samples,
    int quant_mode, int max_new_tokens, int steps_per_batch,
    int* out_tokens, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle || !audio || n_samples <= 0) return -1;
    TFCUDA_GUARD_CALL(static_cast<MoonshineCudaEngine*>(handle), g_last_error, -1)
    return static_cast<MoonshineCudaEngine*>(handle)->transcribe(
        audio, n_samples, quant_mode, max_new_tokens, steps_per_batch,
        out_tokens, max_out, out_ms_enc, out_ms_dec);
}

// Greedy decoding of up to 32 clips of one length together, with the FP16 weights. audio: [clips, n_samples] FP32, on the host, or with
// on_card on the engine's card, complete once the work queued on `stream` is. own: the frames of each clip that its sound begins, null
// where no clip is filled up with silence. out_tokens: [clips, max_out]. Returns `clips` or -1.
int tf_ms_transcribe_clips(
    void* handle,
    unsigned long long audio, int on_card, unsigned long long stream,
    int clips, int n_samples, const int* own, int max_new_tokens,
    int* out_tokens, int max_out, int* out_lengths,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* eng = static_cast<MoonshineCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    try {
        return eng->transcribe_batch((uintptr_t)audio, on_card != 0, (uintptr_t)stream, clips, n_samples, own, max_new_tokens,
                                     out_tokens, max_out, out_lengths, out_ms_enc, out_ms_dec);
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return -1;
    }
}

int tf_ms_transcribe_beam(
    void* handle,
    const float* audio, int n_samples,
    int quant_mode, int num_beams, int max_new_tokens,
    double length_penalty, int early_stopping,
    int* out_tokens, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* eng = static_cast<MoonshineCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    try {
        return eng->transcribe_beam(
            audio, n_samples, quant_mode, num_beams, max_new_tokens, length_penalty,
            early_stopping, out_tokens, max_out, out_ms_enc, out_ms_dec);
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return -1;
    }
}

int tf_ms_probe(
    void* handle,
    const float* audio, int n_samples,
    int quant_mode, int max_new_tokens,
    int* out_tokens, int max_out,
    float* out_enc_f32, int* out_T_enc,
    float* out_step0_logits)
{
    if (!handle || !audio || n_samples <= 0) return -1;
    TFCUDA_GUARD_CALL(static_cast<MoonshineCudaEngine*>(handle), g_last_error, -1)
    return static_cast<MoonshineCudaEngine*>(handle)->transcribe(
        audio, n_samples, quant_mode, max_new_tokens, 16,
        out_tokens, max_out, nullptr, nullptr,
        out_enc_f32, out_T_enc, out_step0_logits);
}

} // extern "C"
