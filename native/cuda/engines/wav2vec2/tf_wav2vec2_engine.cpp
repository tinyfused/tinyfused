// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Wav2Vec2 / HuBERT / WavLM Engine (tf_wav2vec2_engine.cpp)
// Zero PyTorch / ONNX / TensorRT / cuDNN — libcuda + libcudart + libnvrtc + libcublasLt only!
//
// Config-driven support for:
//   - Wav2Vec2 Base & Large (XLSR-53), HuBERT Base & Large, WavLM Base & Large
//   - Arbitrary hidden_size, num_heads, head_dim, num_layers, intermediate_size, vocab_size
//   - Both feat_extract_norm="group" (fused zero-DRAM Conv0+GroupNorm+GELU) and "layer" (fused Conv0+LN+GELU)
//   - Both Post-LN (do_stable_layer_norm=0) and Pre-LN (do_stable_layer_norm=1)
//   - Variable-length batch attention_mask (valid_lengths[B]) with CUDA Graph reuse
//   - Optional extract_features FP32 output (exact Wav2Vec2BaseModelOutput)
//   - WavLM gated relative position bias fused into FlashAttention-2 (zero [B*H, T, T] DRAM)
//   - Checked cudaMalloc (fail-closed OOM without advancing cap_*), bounded CUDA graph cache (<= 8)

#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <climits>
#include <cstring>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// Must match tf_wav2vec2_cuda.cuh byte-for-byte
struct Conv0Params        { int B, L_in, T_out, C_out, K, stride, has_bias; };
struct Conv0GNStatsParams { int B, L_in, T_out, C_out, K, stride, splits; };
struct Conv0GNApplyParams { int B, L_in, T_out, C_out, K, stride, splits; float eps; int rows; }; // rows: per batch item in y
struct Conv0LNParams      { int B, L_in, T_out, C_out, K, stride, has_bias; float eps; int rows; };
struct GroupNormParams    { int B, T, C; float eps; };
struct LayerNormParams    { int M, C; float eps; int has_bias; int do_gelu; int T, rows; }; // T > 0: x has `rows` rows per T outputs
struct Im2Col1DParams     { int B, T_in, T_out, C_in, K, stride; };
struct ProjBiasParams     { int B, T, D, parts; };
struct PosIm2ColParams    { int B, T, D, C_g, K, pad, g; };
struct PosConvMmaParams   { int B, T, D, G, splits; };
struct PosMergeParams     { int M, D; float eps; int is_pre_ln; int pos_splits; };
struct RelBias1DParams    { int T, H, num_buckets, max_distance; };
struct WavLMGateParams    { int B, T, H, Dh; };
struct W2VAttnParams      { int B, T, H, Dh; float scale; };
struct W2VResLnParams     { int M, D; float eps; int do_ln; int parts; }; // parts > 0: the product as FP32 sums [parts, M, D]
struct Conv0MomentsParams { int B, L_in, T_out, C_out, parts; float eps; };
struct BiasActParams      { int M, N; };
struct SliceBiasParams    { int M, N, N_pad, has_bias, parts; };

struct TFW2VConfig {
    int num_conv_layers = 7;
    std::vector<int> conv_dim;
    std::vector<int> conv_kernel;
    std::vector<int> conv_stride;
    int conv_bias = 0;
    int feat_extract_norm = 0; // 0 = group (layer 0 GroupNorm), 1 = layer (all layers LayerNorm)
    float ln_eps = 1e-5f;
    int hidden_dim = 768;
    int num_layers = 12;
    int num_heads = 12;
    int head_dim = 64;
    int mlp_dim = 3072;
    int pos_conv_kernel = 128;
    int pos_conv_groups = 16;
    int do_stable_layer_norm = 0; // 0 = Post-LN, 1 = Pre-LN
    int has_rel_pos = 0;          // 1 = WavLM gated relative position bias
    int num_buckets = 320;
    int max_bucket_distance = 800;
    int has_lm_head = 0;
    int vocab_size = 0;
    int vocab_size_pad = 0;
};

struct ConvLayerOffs {
    uint64_t w = 0, b = 0, ln_w = 0, ln_b = 0;
};

struct EncLayerOffs {
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t qkv_w = 0, qkv_b = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc2_w = 0, fc2_b = 0;
    uint64_t gru_w = 0, gru_b = 0, gru_const = 0;
};

struct GraphKey {
    int B, L_in, want_hidden, want_extract, has_mask, in_f16, out_f16;
    bool operator==(const GraphKey& o) const {
        return B == o.B && L_in == o.L_in && want_hidden == o.want_hidden &&
               want_extract == o.want_extract && has_mask == o.has_mask &&
               in_f16 == o.in_f16 && out_f16 == o.out_f16;
    }
};
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const {
        size_t h = (size_t)k.B * 1315423911ULL;
        h ^= (size_t)k.L_in * 2654435761ULL;
        int flags = (k.want_hidden << 4) | (k.want_extract << 3) | (k.has_mask << 2) | (k.in_f16 << 1) | k.out_f16;
        h ^= (size_t)flags * 97ULL;
        return h;
    }
};

static thread_local std::string g_last_error;

static inline uint32_t clamp_gy(int64_t blocks_y) {
    if (blocks_y <= 1) return 1u;
    return (uint32_t)std::min<int64_t>(blocks_y, 65535);
}

static bool parse_w2v_json(
    const std::string& json_path,
    TFW2VConfig& cfg,
    std::unordered_map<std::string, uint64_t>& offsets,
    std::string& err_out)
{
    tfcuda::JsonVal root;
    if (!tfcuda::parse_json_file(json_path, root, err_out) || root.type != tfcuda::JsonVal::J_OBJ) {
        if (err_out.empty()) err_out = "Invalid JSON in manifest: " + json_path;
        return false;
    }
    const tfcuda::JsonVal* c = root.get("config");
    const tfcuda::JsonVal* t = root.get("tensors");
    if (!c || !t || c->type != tfcuda::JsonVal::J_OBJ || t->type != tfcuda::JsonVal::J_OBJ) {
        err_out = "Manifest missing config/tensors";
        return false;
    }

    auto read_vec = [&](const char* k, std::vector<int>& out) {
        out.clear();
        if (const auto* arr = c->get(k); arr && arr->type == tfcuda::JsonVal::J_ARR) {
            for (const auto& v : arr->aval) out.push_back(v.as_int(0));
        }
    };
    read_vec("conv_dim", cfg.conv_dim);
    read_vec("conv_kernel", cfg.conv_kernel);
    read_vec("conv_stride", cfg.conv_stride);
    cfg.num_conv_layers = (int)cfg.conv_dim.size();
    if (cfg.num_conv_layers <= 0 ||
        (int)cfg.conv_kernel.size() != cfg.num_conv_layers ||
        (int)cfg.conv_stride.size() != cfg.num_conv_layers) {
        err_out = "Invalid conv_dim/conv_kernel/conv_stride arrays";
        return false;
    }
    for (int i = 0; i < cfg.num_conv_layers; ++i) {
        if (cfg.conv_dim[i] <= 0 || (cfg.conv_dim[i] & 3) != 0 ||
            cfg.conv_kernel[i] <= 0 || cfg.conv_stride[i] <= 0) {
            err_out = "Invalid conv layer dimensions in manifest";
            return false;
        }
    }
    cfg.conv_bias            = c->get_int("conv_bias", 0);
    cfg.feat_extract_norm    = c->get_int("feat_extract_norm", 0);
    cfg.ln_eps               = c->get_float("ln_eps", 1e-5f);
    cfg.hidden_dim           = c->get_int("hidden_dim", 768);
    cfg.num_layers           = c->get_int("num_layers", 12);
    cfg.num_heads            = c->get_int("num_heads", 12);
    cfg.head_dim             = c->get_int("head_dim", cfg.num_heads > 0 ? cfg.hidden_dim / cfg.num_heads : 0);
    cfg.mlp_dim              = c->get_int("mlp_dim", cfg.hidden_dim * 4);
    cfg.pos_conv_kernel      = c->get_int("pos_conv_kernel", 128);
    cfg.pos_conv_groups      = c->get_int("pos_conv_groups", 16);
    cfg.do_stable_layer_norm = c->get_int("do_stable_layer_norm", 0);
    cfg.has_rel_pos          = c->get_int("has_rel_pos", 0);
    cfg.num_buckets          = c->get_int("num_buckets", 320);
    cfg.max_bucket_distance  = c->get_int("max_bucket_distance", 800);
    cfg.has_lm_head          = c->get_int("has_lm_head", 0);
    cfg.vocab_size           = c->get_int("vocab_size", 0);
    cfg.vocab_size_pad       = c->get_int("vocab_size_pad", cfg.vocab_size);

    if (cfg.hidden_dim <= 0 || (cfg.hidden_dim & 3) != 0 ||
        cfg.num_layers <= 0 || cfg.num_heads <= 0 ||
        cfg.head_dim <= 0 || cfg.num_heads * cfg.head_dim != cfg.hidden_dim ||
        cfg.mlp_dim <= 0 || (cfg.mlp_dim & 3) != 0 ||
        cfg.pos_conv_kernel < 2 || (cfg.pos_conv_kernel & 1) != 0 ||
        cfg.pos_conv_groups <= 0 || (cfg.hidden_dim % cfg.pos_conv_groups) != 0 ||
        ((cfg.hidden_dim / cfg.pos_conv_groups) & 3) != 0 ||
        (cfg.feat_extract_norm != 0 && cfg.feat_extract_norm != 1)) {
        err_out = "Unsupported Wav2Vec2/HuBERT/WavLM config geometry";
        return false;
    }

    for (const auto& kv : t->oval) offsets[kv.first] = kv.second->as_u64(0);
    return true;
}

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }

static inline bool alloc_dev(void*& p, size_t bytes, std::string& err) {
    p = nullptr;
    if (bytes == 0) return true;
    cudaError_t ce = cudaMalloc(&p, bytes);
    if (ce != cudaSuccess) {
        p = nullptr;
        err = "cudaMalloc(" + std::to_string(bytes) + " bytes) failed: " + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

struct LtAdapter {
    tfcuda::Context* ctx = nullptr;
    bool failed = false;

    void gemm_nt(const void* dX, const void* dW, void* dY,
                 int M, int N, int K, bool out_f32, float alpha = 1.0f, float beta = 0.0f,
                 cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT, const void* bias = nullptr) {
        failed |= !tfcuda::lt_gemm_nt(*ctx, M, N, K,
                                      CUDA_R_16F, dX, CUDA_R_16F, dW,
                                      out_f32 ? CUDA_R_32F : CUDA_R_16F, dY,
                                      alpha, beta, epilogue, bias, CUDA_R_16F);
    }
};

typedef float Eight __attribute__((vector_size(32)));

enum Sum { kPlain, kCopy, kSquares, kSquaresOnly };

// The next values of a sum: x itself, or the square of x - mean. kCopy also writes x to `to`, and kSquares x - mean.
template <Sum kind, class V>
inline __attribute__((always_inline)) void numpy_add(V& sum, const float* x, float mean, float* to) {
    V v;
    std::memcpy(&v, x, sizeof(v));
    if (kind == kCopy) std::memcpy(to, &v, sizeof(v));
    if (kind == kSquares || kind == kSquaresOnly) {
        v = v - mean;
        if (kind == kSquares) std::memcpy(to, &v, sizeof(v));
        v = v * v;
    }
    sum += v;
}

// NumPy's sum of up to 128 FP32 values: eight running sums, added in pairs, and the last few values one by one. The
// first `done` values are in `eight`.
template <Sum kind>
inline __attribute__((always_inline)) float numpy_block(Eight eight, int64_t done, const float* x, int64_t n, float mean, float* to) {
    float sum = 0.0f;
    int64_t i = done;
    if (n >= 8) {
        for (; i + 8 <= n; i += 8) numpy_add<kind>(eight, x + i, mean, to + i);
        sum = ((eight[0] + eight[1]) + (eight[2] + eight[3])) + ((eight[4] + eight[5]) + (eight[6] + eight[7]));
    }
    for (; i < n; ++i) numpy_add<kind>(sum, x + i, mean, to + i);
    return sum;
}

// Its sum of any number of values, with its bits: halves down to such blocks. An addition waits for the one before it in
// its block, so the processor has time for four blocks at once. `to` is not read or written if the kind does not use it.
template <Sum kind>
inline __attribute__((always_inline)) float numpy_sum_4(const float* x, int64_t n, float mean, float* to) {
    const int64_t c2 = n / 2 / 8 * 8, c1 = c2 / 2 / 8 * 8, c3 = c2 + (n - c2) / 2 / 8 * 8;
    const int64_t all = std::min(std::min(c1, c2 - c1), std::min(c3 - c2, n - c3)) / 8 * 8;
    Eight a = -Eight {}, b = a, c = a, d = a;  // -0 leaves the bits of the first value
    for (int64_t i = 0; i < all; i += 8) {
        numpy_add<kind>(a, x + i, mean, to + i);
        numpy_add<kind>(b, x + c1 + i, mean, to + c1 + i);
        numpy_add<kind>(c, x + c2 + i, mean, to + c2 + i);
        numpy_add<kind>(d, x + c3 + i, mean, to + c3 + i);
    }
    return (numpy_block<kind>(a, all, x, c1, mean, to) + numpy_block<kind>(b, all, x + c1, c2 - c1, mean, to + c1)) +
           (numpy_block<kind>(c, all, x + c2, c3 - c2, mean, to + c2) + numpy_block<kind>(d, all, x + c3, n - c3, mean, to + c3));
}

#define W2V_NUMPY_SUM(NAME, HOW)                                                                     \
    template <Sum kind>                                                                              \
    HOW float NAME(const float* x, int64_t n, float mean, float* to) {                               \
        if (n <= 128) return numpy_block<kind>(-Eight {}, 0, x, n, mean, to);                        \
        const int64_t half = n / 2 / 8 * 8;                                                          \
        const int64_t rest = n - half;                                                               \
        if (half > 128 && half - half / 2 / 8 * 8 <= 128 && rest - rest / 2 / 8 * 8 <= 128)          \
            return numpy_sum_4<kind>(x, n, mean, to);                                                \
        const float first = NAME<kind>(x, half, mean, to);                                           \
        return first + NAME<kind>(x + half, rest, mean, to + half);                                  \
    }
W2V_NUMPY_SUM(numpy_sum_any, )
#if defined(__x86_64__)
W2V_NUMPY_SUM(numpy_sum_avx2, __attribute__((target("avx2"))))
#endif
#undef W2V_NUMPY_SUM

template <Sum kind>
float numpy_sum_whole(const float* x, int64_t n, float mean, float* to) {
#if defined(__x86_64__)
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2) return numpy_sum_avx2<kind>(x, n, mean, to);
#endif
    return numpy_sum_any<kind>(x, n, mean, to);
}

// Some versions of NumPy sum a long array in pieces of the size of their buffer, and add the sums one after the other. 0: they
// do not. See tf_wav2vec2_sum_pieces.
std::atomic<int64_t> numpy_piece { 0 };

template <Sum kind>
float numpy_sum(const float* x, int64_t n, float mean, float* to) {
    const int64_t piece = numpy_piece.load(std::memory_order_relaxed);
    if (piece <= 0 || n <= piece) return numpy_sum_whole<kind>(x, n, mean, to);
    float sum = numpy_sum_whole<kind>(x, piece, mean, to);
    for (int64_t i = piece; i < n; i += piece) sum += numpy_sum_whole<kind>(x + i, std::min(piece, n - i), mean, to ? to + i : nullptr);
    return sum;
}

inline float numpy_mean(const float* x, int64_t n) { return (float)((double)numpy_sum<kPlain>(x, n, 0.0f, nullptr) / (double)n); }

// The divisor sqrt(variance + 1e-7), with x - mean in `to` unless that is null.
float numpy_scale(const float* x, int64_t n, float mean, float* to) {
    const float squares = to ? numpy_sum<kSquares>(x, n, mean, to) : numpy_sum<kSquaresOnly>(x, n, mean, to);
    return std::sqrt((float)((double)squares / (double)n) + 1e-7f);
}

struct W2VCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    LtAdapter lt;
    TFW2VConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;

    std::vector<ConvLayerOffs> convs;
    uint64_t fp_ln_w = 0, fp_ln_b = 0, fp_proj_w = 0, fp_proj_b = 0;
    std::vector<uint64_t> pos_conv_w; // [G] each [C_g, K * C_g] FP16
    uint64_t pos_conv_b = 0;
    uint64_t enc_ln_w = 0, enc_ln_b = 0;
    uint64_t rel_attn_embed = 0;
    std::vector<EncLayerOffs> layers;
    tfcuda::LeanGemm lean;  // see prepare_lean
    bool lean_asked = false, lean_ready = false;
    uint64_t lm_head_w = 0, lm_head_b = 0;

    void* d_pos_w_ptrs = nullptr;

    // Kernels
    CUfunction fn_conv0_gn_stats = nullptr, fn_conv0_gn_apply = nullptr;
    CUfunction fn_conv0_ln_gelu = nullptr;
    std::vector<std::pair<int, CUfunction>> conv0_ln_gelu_k10s5;  // rows of a block, kernel
    CUfunction fn_conv0 = nullptr, fn_gn_gelu = nullptr, fn_ln_f32 = nullptr, fn_ln_f16 = nullptr;
    CUfunction fn_bias_gelu_f32 = nullptr, fn_bias_f32_to_f16 = nullptr, fn_bias_gelu_f32_to_f16 = nullptr;
    CUfunction fn_im2col1d = nullptr, fn_proj_bias = nullptr;
    CUfunction fn_pos_conv_mma = nullptr, fn_pos_im2col = nullptr, fn_pos_merge = nullptr;
    CUfunction fn_pos_conv_slide[4] = {};  // with 2 to 5 pieces of 16 rows for a warp, see slide_plan
    CUfunction fn_rel_bias_1d = nullptr, fn_wavlm_gate = nullptr;
    CUfunction fn_flash_attn = nullptr, fn_flash_attn_relpos = nullptr, fn_flash_attn_halves = nullptr;
    CUfunction fn_flash_attn_relpos_halves = nullptr, fn_flash_attn_fp32_in_relpos_halves = nullptr;
    CUfunction fn_flash_attn_fp32_in = nullptr, fn_flash_attn_fp32_in_relpos = nullptr, fn_flash_attn_fp32_in_halves = nullptr;

    // Products with their bias (and GELU) in tiles of 128 rows, one kernel per width, see choose_tiles.
    struct TileKernel { CUfunction fn = nullptr; int width = 0; unsigned shared_bytes = 0; };
    struct TileChoice { TileKernel qkv, fc1; };
    std::vector<TileKernel> tiles_bias, tiles_bias_gelu;
    CUfunction fn_flash_attn_f32_dh64 = nullptr, fn_flash_attn_f32 = nullptr, fn_flash_attn_gen = nullptr;
    CUfunction fn_res_post_ln = nullptr, fn_res_post_ln_parts = nullptr, fn_res_pre_ln = nullptr;
    CUfunction fn_res_post_ln_d768 = nullptr, fn_res_post_ln_d1024 = nullptr;
    CUfunction fn_res_pre_ln_d768 = nullptr, fn_res_pre_ln_d1024 = nullptr;
    CUfunction fn_bias_gelu_f16 = nullptr, fn_bias_gelu_f16_v8 = nullptr, fn_gelu_inplace_f16 = nullptr;
    CUfunction fn_f32_to_f16 = nullptr, fn_f16_to_f32 = nullptr;
    CUfunction fn_input_compare = nullptr, fn_input_widen = nullptr;
    CUfunction fn_conv0_moments = nullptr, fn_conv0_gn_scale = nullptr, fn_conv0_apply_mma = nullptr;
    // Small tiles, see w2v_fine_impl. Empty on cards whose tensor cores run at full rate.
    CUfunction fn_fine_bias[2] = {}, fn_fine_gelu[2] = {};  // 64 and 80 columns
    CUfunction fn_fine_sums[2] = {}, fn_fine_add[2] = {};
    CUfunction fn_fine_gelu_half = nullptr, fn_fine_sums_half = nullptr;  // 32 rows and 64 columns
    CUfunction fn_part_gelu[3] = {}, fn_part_sums[3] = {};                // 64, 80 and 128 columns, see PartTile
    // Tiles for products of few rows, by what they write: one for a core or less, with eight stages of loads.
    struct DeepTile { CUfunction fn = nullptr; int width = 0, height = 0; unsigned bytes = 0; };
    enum DeepKind { kBias, kGelu, kSums };
    std::vector<DeepTile> deep[3];         // see deep_uses
    CUfunction fn_pos_conv_deep = nullptr;
    CUfunction fn_pair_sums = nullptr;     // 96 columns, two blocks on a core, see pair_conv
    CUfunction fn_flash_attn_pieces[2][2] = {};  // [relative positions][16 or 32 rows]
    CUfunction fn_conv_ln_gelu_512[9] = {};  // by the number of parts
    CUfunction fn_res_ln_parts[9] = {};    // by the number of parts
    void* d_other = nullptr;  // [rows], the last call in which a row differed, see w2v_input_compare
    int cap_other = 0, input_call = 0;

    // A pass that runs ahead of its model call, see start_pass().
    static constexpr int kStartRows = 64, kStartMisses = 2;
    static constexpr size_t kThreadSamples = (size_t)1 << 20;  // below, starting threads takes longer than they save
    bool started = false, may_start = false;
    int start_misses = 0, start_pause = 0, checks = 0;  // start_pause: model calls without a start
    int* h_differs = nullptr;            // [kStartRows], in host memory: the last check in which a row differed
    cudaStream_t check_stream = nullptr; // of high priority, so that a check does not wait for the pass under way
    cudaEvent_t ev_checked = nullptr, ev_sent = nullptr, ev_ready = nullptr;  // ev_ready: the values of the pass are in d_in
    int started_B = 0, started_L = 0;
    struct WaveScales { float mean[kStartRows], divisor[kStartRows]; } scales;
    CUfunction fn_scale_waves = nullptr;
    CUfunction fn_wave_sums = nullptr, fn_wave_squares = nullptr, fn_scale_summed_waves = nullptr;
    struct WaveSumParams { int B, L, parts, in_order; };
    static constexpr int kWaveParts = 512;  // of the sum of a wave: the kernels have a thread for each
    void *d_leaves = nullptr, *d_wave_sums = nullptr;  // see w2v_wave_sums
    int leaves_L = 0, leaves_parts = 0;  // the table is for waves of leaves_L samples. No parts: the host has to sum them
    int64_t leaves_piece = 0;
    size_t cap_leaves = 0;
    float* h_waves = nullptr;  // the samples of start_waves on their way to the card
    void* d_waves = nullptr;
    size_t cap_waves = 0;
    bool has_waves = false;  // d_waves and `scales` are the last that the extractor had, so every call may ask for them
    CUfunction fn_slice_bias = nullptr, fn_slice_bias_f16 = nullptr;

    // FP16 bias copies + epilogue support cache for fused cuBLASLt BIAS / GELU_BIAS epilogues
    bool f16_biases_ready = false;
    std::vector<void*> d_conv_b16;
    std::vector<void*> d_qkv_b16;
    std::unordered_map<uint64_t, bool> epi_ok_cache;

    // Buffers (all strictly checked on allocation; cap_* advances ONLY on success!)
    size_t cap_in_bytes = 0, cap_in_f16_bytes = 0, cap_out_bytes = 0, cap_extract_bytes = 0;
    size_t cap_mlp_f32 = 0, cap_conv_f32 = 0, cap_gn_stats = 0, cap_conv_a = 0, cap_conv_b = 0, cap_col = 0;
    size_t cap_valid_len_bytes = 0;
    void *d_in = nullptr, *d_in_f16 = nullptr, *d_out = nullptr, *d_extract = nullptr, *d_valid_len = nullptr;
    void *d_conv_f32 = nullptr, *d_gn_stats = nullptr, *d_conv_a = nullptr, *d_conv_b = nullptr, *d_col = nullptr;
    int cap_B = 0, cap_T = 0;
    void *d_res = nullptr, *d_xnorm = nullptr, *d_pos_in = nullptr, *d_pos_out = nullptr, *d_pos_col = nullptr;
    void *d_qkv = nullptr, *d_attn = nullptr, *d_mlp = nullptr, *d_mlp_f32 = nullptr, *d_gate = nullptr, *d_head_pad = nullptr;
    int cached_rel_T = -1;
    size_t cap_rel_bytes = 0;
    void* d_rel_bias_1d = nullptr;
    // For every layer: the bias of the norm before the attention [D], and that of queries, keys and values [3 * D], see centre().
    void* d_centres = nullptr;
    bool centring = false, centred = false;
    CUfunction fn_centre_mean = nullptr, fn_centre_bias = nullptr;
    void* d_gates = nullptr;  // [layers, gate_floats()], for the attention kernels that compute the gate of WavLM themselves

    cudaEvent_t ev_caller = nullptr, ev_done = nullptr;

    struct GraphSlot { int seen = 0; cudaGraphExec_t exec = nullptr; };
    std::unordered_map<GraphKey, GraphSlot, GraphKeyHash> graph_cache;
    bool has_hot_gk = false;
    GraphKey hot_gk{};
    cudaGraphExec_t hot_exec = nullptr;
    cudaStream_t hot_stream = nullptr;
    bool has_hot_stream = false;

    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }
    const void* wptr(uint64_t o) const { return weights.at(o); }

    int output_length(int L_in) const {
        int L = L_in;
        for (int i = 0; i < cfg.num_conv_layers; ++i) {
            if (L < cfg.conv_kernel[i]) return 0;
            L = (L - cfg.conv_kernel[i]) / cfg.conv_stride[i] + 1;
        }
        return L;
    }

    // Rows per batch item in the output of convolution 0, or 0 if convolutions 1.. need im2col.
    // Convolution i reads the rows t*S to t*S + K-1, which lie next to each other. So every g-th window, g = ceil(K/S),
    // is a row of one matrix with leading dimension g*S*C, and g GEMMs read the input without a copy. With a few unused
    // rows after each batch item, one matrix covers the whole batch.
    int conv_rows(int L_in) const {
        if (cfg.conv_kernel[0] > 16) return 0;
        const int T0 = (L_in - cfg.conv_kernel[0]) / cfg.conv_stride[0] + 1;
        for (int rows0 = T0; rows0 <= T0 + 1024; ++rows0) {
            int rows = rows0, T = T0;
            bool ok = true;
            for (int i = 1; ok && i < cfg.num_conv_layers; ++i) {
                const int K = cfg.conv_kernel[i], S = cfg.conv_stride[i];
                ok = rows % (conv_parts(i) * S) == 0;
                rows /= S;
                T = (T - K) / S + 1;
                ok = ok && rows >= T;
            }
            if (ok) return rows0;
        }
        return 0;
    }
    float memory_per_core = 1e9f;  // GB/s, a value that no card has until the engine knows its own

    // Parts of a batch that take the first two convolutions one after another. The output of the first one is the largest of the pass, 10 MB for
    // a wave of 3 s, and what L2 cannot hold is written to memory and read again. That shows where the memory is slow for the number of cores.
    // With 58 cores, 300 GB/s and 48 MB of L2 models with 768 values take 6% less for 32 waves of 3 s in parts of 4 and for 8 waves of 10 s one
    // by one, larger models 1 to 3%. Below 3 times L2 the gain is 2% at best and may be a loss. The later outputs are smaller, and their products
    // need the rows of the whole batch. Measured cards with more than 6 GB/s for a core were slower with parts, others with more do without.
    // The last convolution may leave its output in d_conv_f32, which has no place for parts, so it must not be one of the two.
    int conv_groups(int B, int L_in) const {
        const int64_t wave = (int64_t)conv_rows(L_in) * cfg.conv_dim[0] * 2;  // bytes
        const int64_t fit = wave > 0 ? (int64_t)(0.85 * ctx.l2_bytes) / wave : 0;
        if (fit == 0 || cfg.num_conv_layers < 3 || memory_per_core > 6.0f || B * wave < 3 * (int64_t)ctx.l2_bytes) return 1;
        return (int)((B + fit - 1) / fit);
    }
    int conv_parts(int i) const { return (cfg.conv_kernel[i] + cfg.conv_stride[i] - 1) / cfg.conv_stride[i]; }

    // Keep the final 3 group-norm conv layers (low-variance tail feeding feature_projection.layer_norm)
    // in FP32 through GELU, fusing the last conv's GELU directly into feature_projection.layer_norm (-1 launch).
    bool keep_conv_f32(int i) const {
        return (cfg.feat_extract_norm == 0) && (i >= cfg.num_conv_layers - 3);
    }

    int conv0_gn_splits(int B, int T0) const {
        // Choose splits so ((C0/32) * splits * B) saturates SMs while keeping splits <= 16.
        int target = (B <= 1) ? 16 : (B <= 4 ? 8 : (B <= 16 ? 4 : 2));
        return std::max(1, std::min(target, T0));
    }

    // Mean and variance of conv 0 come from sums over the input, see w2v_conv0_moments.
    bool conv0_by_moments() const {
        return cfg.feat_extract_norm == 0 && cfg.conv_kernel[0] == 10 && cfg.conv_stride[0] == 5 && fn_conv0_moments && fn_conv0_gn_scale;
    }
    static int moment_parts(int T0) { return (T0 + 127) / 128; }

    void clear_graphs() {
        for (auto& kv : graph_cache) if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        graph_cache.clear();
        has_hot_gk = false;
        hot_exec = nullptr;
        has_hot_stream = false;
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args) {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);
    }

    // d_in = the caller's FP16 input `x`, in the FP32 values `full` that it was rounded from where they belong to it.
    // Runs before the graph, which then starts from FP32 values as for a caller with an FP32 model. Without `full` the
    // values are those of start_waves, computed again because the pass in between may have had another input.
    bool widen_input(const void* x, const float* full, int B, int L, cudaStream_t stream) {
        if (B > cap_other) {
            free_dev(d_other);
            cap_other = 0;
            if (!alloc_dev(d_other, (size_t)B * sizeof(int), g_last_error)) return false;
            if (cudaMemsetAsync(d_other, 0, (size_t)B * sizeof(int), stream) != cudaSuccess) { g_last_error = "cudaMemsetAsync failed"; return false; }
            cap_other = B;
            input_call = 0;
        }
        ++input_call;
        if (!full) {
            if (cudaStreamWaitEvent(stream, ev_sent, 0) != cudaSuccess || !scale_waves(B, L, stream)) { g_last_error = "the launch of the input kernels failed"; return false; }
            full = static_cast<const float*>(d_in);
        }
        const unsigned grid = (unsigned)std::min<int64_t>(((int64_t)B * L + 2047) / 2048, 65535);
        void* cargs[] = { &x, &full, &d_other, &B, &L, &input_call };
        void* wargs[] = { &x, &full, &d_other, &B, &L, &input_call, &d_in };
        CUresult made = cuLaunchKernel(fn_input_compare, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream), cargs, nullptr);
        if (made == CUDA_SUCCESS)
            made = cuLaunchKernel(fn_input_widen, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream), wargs, nullptr);
        if (made != CUDA_SUCCESS) g_last_error = "the launch of the input kernels failed";
        return made == CUDA_SUCCESS;
    }

    static int sum_depth(int64_t n) {
        if (n <= 128) return 0;
        const int64_t half = n / 2 / 8 * 8;
        return 1 + std::max(sum_depth(half), sum_depth(n - half));
    }
    static void sum_leaves(int64_t at, int64_t n, int* table, int64_t places) {
        if (n <= 128) { table[0] = (int)at; table[1] = (int)n; return; }
        const int64_t half = n / 2 / 8 * 8;
        sum_leaves(at, half, table, places / 2);
        sum_leaves(at + half, n - half, table + places, places / 2);
    }
    // Puts the blocks of numpy_sum for L samples on the card. False if the kernels cannot add them in its order: the host does it then.
    bool wave_leaves(int L) {
        const int64_t piece = numpy_piece.load(std::memory_order_relaxed);
        if (leaves_L == L && leaves_piece == piece) return leaves_parts > 0;
        leaves_L = L;
        leaves_piece = piece;
        leaves_parts = 0;
        const bool pieces = piece > 0 && L > piece;
        const int64_t size = pieces ? piece : L, count = (L + size - 1) / size;
        int depth = 6;  // a part has 64 places
        for (int64_t i = 0; i < count; ++i) depth = std::max(depth, sum_depth(std::min(size, L - i * size)));
        if ((pieces && depth > 6) || (count << (depth - 6)) > kWaveParts) return false;
        const int64_t places = (int64_t)1 << depth;
        std::vector<int> table((size_t)(count * places * 2), 0);
        for (int64_t i = 0; i < count; ++i) sum_leaves(i * size, std::min(size, L - i * size), table.data() + i * places * 2, places);
        const size_t bytes = table.size() * sizeof(int);
        if (bytes > cap_leaves) {
            if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) return false;
            free_dev(d_leaves);
            cap_leaves = 0;
            if (!alloc_dev(d_leaves, bytes, g_last_error)) return false;
            cap_leaves = bytes;
        }
        if (!d_wave_sums && !alloc_dev(d_wave_sums, (size_t)2 * kStartRows * kWaveParts * sizeof(float), g_last_error)) return false;
        // The driver may read memory that is not pinned after the call as well, so the table has to stay until the copy is done.
        if (cudaMemcpyAsync(d_leaves, table.data(), bytes, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx.stream) != cudaSuccess)
            return false;
        leaves_parts = (int)(table.size() / 128);
        return true;
    }

    // d_in = the normalised values of the samples in d_waves, whose means and divisors the card computes.
    bool sum_and_scale_waves(int B, int L) {
        WaveSumParams p { B, L, leaves_parts, leaves_piece > 0 && L > leaves_piece ? 1 : 0 };
        const CUstream on = reinterpret_cast<CUstream>(ctx.stream);
        void* sargs[] = { &d_waves, &d_leaves, &d_wave_sums, &p };
        void* args[] = { &d_waves, &d_wave_sums, &d_in, &p };
        return cuLaunchKernel(fn_wave_sums, (unsigned)p.parts, (unsigned)B, 1, 512, 1, 1, 0, on, sargs, nullptr) == CUDA_SUCCESS &&
            cuLaunchKernel(fn_wave_squares, (unsigned)p.parts, (unsigned)B, 1, 512, 1, 1, 0, on, sargs, nullptr) == CUDA_SUCCESS &&
            cuLaunchKernel(fn_scale_summed_waves, (unsigned)((L + 4095) / 4096), (unsigned)B, 1, 512, 1, 1, 0, on, args, nullptr) == CUDA_SUCCESS;
    }

    // d_in = the normalised values of the samples in d_waves.
    bool scale_waves(int B, int L, cudaStream_t stream) {
        void* args[] = { &d_waves, &d_in, &B, &L, &scales };
        const unsigned grid = (unsigned)std::min<int64_t>(((int64_t)B * L + 2047) / 2048, 65535);
        return cuLaunchKernel(fn_scale_waves, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream), args, nullptr) == CUDA_SUCCESS;
    }

    // A pass may start as soon as the feature extractor has the samples, in the shape of the last call. The card is idle
    // until the model call otherwise, which for a short wave is a tenth of the whole time. Nothing depends on the guess:
    // the model call takes the result only if its own input is these values. Each model call allows one start. After two
    // starts in a row that were not used there are none for the next 16 model calls, after a third one for 32, up to 1024.
    bool can_start(int B, int L, cudaStream_t caller) {
        const GraphKey& k = hot_gk;
        if (!may_start || started || start_pause > 0 || B > kStartRows || !fn_input_compare || !fn_input_widen ||
            !has_hot_gk || !hot_exec || !has_hot_stream || hot_stream != caller ||
            k.B != B || k.L_in != L || k.has_mask || k.in_f16 || (cfg.has_rel_pos && cached_rel_T != output_length(L)))
            return false;
        if (h_differs) return true;
        cudaEvent_t checked = nullptr, sent = nullptr, ready = nullptr;
        cudaStream_t stream = nullptr;
        void* rows = nullptr;
        int least = 0, greatest = 0;
        const bool made = cudaHostAlloc(&rows, kStartRows * sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
            cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess &&
            cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest) == cudaSuccess &&
            cudaEventCreateWithFlags(&checked, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&sent, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess;
        if (!made) {
            if (rows) cudaFreeHost(rows);
            if (stream) cudaStreamDestroy(stream);
            if (checked) cudaEventDestroy(checked);
            if (sent) cudaEventDestroy(sent);
            start_pause = INT_MAX;
            return false;
        }
        h_differs = static_cast<int*>(rows);
        std::fill_n(h_differs, kStartRows, 0);
        check_stream = stream;
        ev_checked = checked;
        ev_sent = sent;
        ev_ready = ready;
        return true;
    }

    bool launch_start(int B, int L) {
        may_start = false;
        started_B = B;
        started_L = L;
        started = cudaEventRecord(ev_ready, ctx.stream) == cudaSuccess &&
            tfcuda::launch_graph(ctx, hot_exec) == cudaSuccess && cudaEventRecord(ev_done, ctx.stream) == cudaSuccess;
        return started;
    }

    // From the FP32 values that the extractor has put on the card. The copy is in order with the caller's stream, on
    // which their memory may be used again.
    bool start_pass(const float* full, int B, int L, cudaStream_t caller) {
        if (!can_start(B, L, caller)) return false;
        has_waves = false;
        return cudaMemcpyAsync(d_in, full, (size_t)B * L * sizeof(float), cudaMemcpyDeviceToDevice, caller) == cudaSuccess &&
            cudaEventRecord(ev_caller, caller) == cudaSuccess && cudaStreamWaitEvent(ctx.stream, ev_caller, 0) == cudaSuccess &&
            launch_start(B, L);
    }

    // From the samples. The card does the subtraction and the division itself: IEEE arithmetic rounds both the same way everywhere. The host sums
    // the waves while they are sent. With fn_wave_sums the card sums several waves itself: their pass starts when they are copied, and the host
    // does its sums while the card is at work. The mean and the divisor of every wave go to `means` and `divisors`, for the caller to do the same
    // to the values that it returns.
    // An extractor that does not `normalise` has the mean 0 and the divisor 1, which change no value.
    bool start_waves(const float* const* rows, int B, int L, bool normalise, float* means, float* divisors, cudaStream_t caller) {
        const size_t count = (size_t)B * L;
        if (!fn_scale_waves || !can_start(B, L, caller) ||
            (cudaEventQuery(ev_sent) != cudaSuccess && cudaEventSynchronize(ev_sent) != cudaSuccess))
            return false;
        has_waves = false;
        // The last pass, on the caller's stream, may still use the buffers of the engine, and read d_waves.
        if (cudaEventRecord(ev_caller, caller) != cudaSuccess || cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) return false;
        if (count > cap_waves) {
            if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) return false;
            if (h_waves) cudaFreeHost(h_waves);
            h_waves = nullptr;
            free_dev(d_waves);
            cap_waves = 0;
            void* made = nullptr;
            if (cudaHostAlloc(&made, count * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return false;
            h_waves = static_cast<float*>(made);
            if (!alloc_dev(d_waves, count * sizeof(float), g_last_error)) return false;
            cap_waves = count;
        }
        // For one wave the three launches take as long as the sums on the host.
        const bool on_card = B > 1 && normalise && fn_wave_sums && wave_leaves(L);
        const auto copy = [&](int b) {
            float* to = h_waves + (size_t)b * L;
            if (normalise && !on_card) scales.mean[b] = (float)((double)numpy_sum<kCopy>(rows[b], L, 0.0f, to) / (double)L);
            else std::memcpy(to, rows[b], L * sizeof(float));
        };
        const auto divide = [&](int b) {
            if (!normalise) scales.mean[b] = 0.0f;
            else if (on_card) scales.mean[b] = numpy_mean(rows[b], L);
            scales.divisor[b] = normalise ? numpy_scale(rows[b], L, scales.mean[b], nullptr) : 1.0f;
        };
        const auto send = [&](int b) {
            const size_t at = (size_t)b * L;
            return cudaMemcpyAsync(static_cast<float*>(d_waves) + at, h_waves + at, L * sizeof(float), cudaMemcpyHostToDevice, ctx.stream) == cudaSuccess;
        };
        const auto sent_all = [&] { return cudaEventRecord(ev_sent, ctx.stream) == cudaSuccess && (!on_card || (sum_and_scale_waves(B, L) && launch_start(B, L))); };
        bool sent = true;
        if (B > 1 && count >= kThreadSamples) {
            // Every thread takes the next wave to copy, and then the next one to sum. This one also sends the waves whose samples are copied.
            std::atomic<int> next { 0 }, next_sum { 0 };
            std::atomic<bool> copied[kStartRows] = {};
            const auto copy_one = [&] {
                const int b = next.fetch_add(1);
                if (b >= B) return false;
                copy(b);
                copied[b].store(true, std::memory_order_release);
                if (!on_card) divide(b);
                return true;
            };
            const auto divide_all = [&] { for (int b; on_card && (b = next_sum.fetch_add(1)) < B;) divide(b); };
            std::vector<std::thread> helpers;
            try {
                for (int i = 1; i < std::min(4, std::min(B, (int)std::thread::hardware_concurrency())); ++i)
                    helpers.emplace_back([&] { while (copy_one()) {} divide_all(); });
            } catch (const std::system_error&) {}  // no more threads: those that there are do the work
            for (int b = 0; b < B;) {
                if (copied[b].load(std::memory_order_acquire)) {
                    sent = send(b) && sent;
                    ++b;
                } else if (!copy_one()) {
                    std::this_thread::yield();
                }
            }
            while (copy_one()) {}
            sent = sent && sent_all();
            divide_all();
            for (std::thread& t : helpers) t.join();
        } else {
            for (int b = 0; sent && b < B; ++b) {
                copy(b);
                sent = send(b);
            }
            sent = sent && sent_all();
            for (int b = 0; sent && b < B; ++b) divide(b);
        }
        if (!sent || !std::all_of(scales.divisor, scales.divisor + B, [](float v) { return std::isfinite(v); })) return false;
        if (!on_card && (!scale_waves(B, L, ctx.stream) || !launch_start(B, L))) return false;
        has_waves = true;
        std::copy_n(scales.mean, B, means);
        std::copy_n(scales.divisor, B, divisors);
        return true;
    }

    // Whether every sample of the FP16 input `x` is the rounded value of the pass that was started. Waits for the check,
    // which is short unless the caller's stream still has other work: then the wait ends with the pass.
    bool started_on(const void* x, int B, int L, cudaStream_t caller) {
        const int check = ++checks;
        const unsigned grid = (unsigned)std::min<int64_t>(((int64_t)B * L + 2047) / 2048, 65535);
        void* args[] = { &x, &d_in, &h_differs, &B, &L, const_cast<int*>(&check) };
        if (cudaEventRecord(ev_caller, caller) != cudaSuccess || cudaStreamWaitEvent(check_stream, ev_caller, 0) != cudaSuccess ||
            cudaStreamWaitEvent(check_stream, ev_ready, 0) != cudaSuccess ||
            cuLaunchKernel(fn_input_compare, grid, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(check_stream), args, nullptr) != CUDA_SUCCESS ||
            cudaEventRecord(ev_checked, check_stream) != cudaSuccess)
            return false;
        const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
        cudaError_t state;
        while ((state = cudaEventQuery(ev_checked)) == cudaErrorNotReady &&
               (cudaEventQuery(ev_done) == cudaErrorNotReady || std::chrono::steady_clock::now() < limit)) {}
        if (state != cudaSuccess) {
            // The caller may free its input after this call, so its stream has to wait for the check.
            cudaStreamWaitEvent(caller, ev_checked, 0);
            return false;
        }
        return std::find(h_differs, h_differs + B, check) == h_differs + B;
    }

    void free_transformer_buffers() {
        free_dev(d_res); free_dev(d_xnorm); free_dev(d_pos_in); free_dev(d_pos_out); free_dev(d_pos_col);
        free_dev(d_qkv); free_dev(d_attn); free_dev(d_mlp); free_dev(d_mlp_f32); free_dev(d_gate); free_dev(d_head_pad);
        cap_B = 0; cap_T = 0;
    }

    static uint64_t epi_key(int M, int N, int K, cublasLtEpilogue_t epi) {
        uint64_t h = (uint64_t)epi * 14695981039346656037ULL;
        h = (h ^ (uint64_t)M) * 1099511628211ULL;
        h = (h ^ (uint64_t)N) * 1099511628211ULL;
        h = (h ^ (uint64_t)K) * 1099511628211ULL;
        return h;
    }

    // The two products of the feed-forward half of a layer on Turing, for passes that have the rows for them. It needs memory for a
    // second copy of their weights, so the first such pass asks for it, after its buffers and before its graph.
    bool lean_takes(int M) const { return lean_ready && lean.takes(M, wptr(layers[0].fc1_w)) && lean.takes(M, wptr(layers[0].fc2_w)); }
    void prepare_lean(int M) {
        if (lean_asked || ctx.sm_arch != 75 || M < 1024 || layers.empty()) return;
        lean_asked = true;
        lean_ready = true;
        for (const EncLayerOffs& lo : layers)
            lean_ready = lean_ready && lean.prepare(ctx, wptr(lo.fc1_w), cfg.mlp_dim, cfg.hidden_dim) &&
                         lean.prepare(ctx, wptr(lo.fc2_w), cfg.hidden_dim, cfg.mlp_dim);
        if (!lean_ready) lean.release();
    }

    void ensure_f16_biases() {
        if (f16_biases_ready) return;
        f16_biases_ready = true;
        int D = cfg.hidden_dim;
        if (cfg.conv_bias) {
            d_conv_b16.resize((size_t)cfg.num_conv_layers, nullptr);
            for (int i = 1; i < cfg.num_conv_layers; ++i) {
                if (convs[i].b) d_conv_b16[i] = tfcuda::half_copy(ctx, wptr(convs[i].b), (size_t)cfg.conv_dim[i]);
            }
        }
        d_qkv_b16.resize((size_t)cfg.num_layers, nullptr);
        for (int l = 0; l < cfg.num_layers; ++l) {
            d_qkv_b16[l] = tfcuda::half_copy(ctx, wptr(layers[l].qkv_b), (size_t)3 * D);
        }
    }

    bool supports_epi(int M, int N, int K, cublasLtEpilogue_t epi) {
        uint64_t k = epi_key(M, N, K, epi);
        auto it = epi_ok_cache.find(k);
        if (it != epi_ok_cache.end()) return it->second;
        bool ok = tfcuda::lt_gemm_nt_supports_epilogue(ctx, M, N, K, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, epi);
        epi_ok_cache[k] = ok;
        return ok;
    }

    static inline int gemm_pad_m(int B, int T) {
        int M = B * T;
        return (B == 1 && M <= 256) ? ((M + 7) & ~7) : M;
    }

    void prewarm_epi_queries(int B, int L_in, int T) {
        ensure_f16_biases();
        int D = cfg.hidden_dim;
        int M_gemm = gemm_pad_m(B, T);
        supports_epi(M_gemm, 3 * D, D, CUBLASLT_EPILOGUE_BIAS);
        if (cfg.conv_bias) {
            int T_cur = (L_in - cfg.conv_kernel[0]) / cfg.conv_stride[0] + 1;
            int C_cur = cfg.conv_dim[0];
            const int rows0 = conv_rows(L_in);
            if (rows0) T_cur = rows0;
            for (int i = 1; i < cfg.num_conv_layers; ++i) {
                int T_nxt = rows0 ? T_cur / cfg.conv_stride[i] : (T_cur - cfg.conv_kernel[i]) / cfg.conv_stride[i] + 1;
                int C_out = cfg.conv_dim[i], K = cfg.conv_kernel[i];
                supports_epi(B * T_nxt / (rows0 ? conv_parts(i) : 1), C_out, K * C_cur, CUBLASLT_EPILOGUE_BIAS);
                T_cur = T_nxt;
                C_cur = C_out;
            }
        }
    }

    bool launch_tile(const TileKernel& k, const void* x, const void* w, const void* bias, void* y, int M, int N, int K) {
        void* args[] = { &x, &w, &bias, &y, &M, &N, &K };
        return tfcuda::launch_kernel(ctx, k.fn, (unsigned)((M + 127) / 128), (unsigned)((N + k.width - 1) / k.width), 1u, 128u, 1u, 1u, k.shared_bytes, args);
    }

    // The library can add a bias, but only one in FP16 to a sum in FP16, which the GELU then reads. So the GELU adds the bias, in FP32.
    // Up to kExactRows rows the product is in FP32 as well, because for some sizes the library rounds partial sums of one in FP16.
    // Both together take 2 to 10% off the error of a pass. The time of a pass grows by up to 1% on sm_86 and 6% on sm_75. With more
    // rows the values no longer fit into the L2 and it would be 8%.
    static constexpr int kExactRows = 256;
    void bias_gelu(void* x, const void* bias, int M, int N) {
        BiasActParams bp { M, N };
        void* args[] = { &x, &bias, &bp };
        launch(fn_bias_gelu_f16_v8, (uint32_t)((N / 8 + 127) / 128), (uint32_t)std::min(M, 65535), 1, 128, 1, 1, args);
    }

    // Between one and two blocks of 128 rows, the blocks of a library product do not fill the cores evenly. Take the narrowest tile
    // whose blocks fit on the cores in one round. Below 192 rows the second row of tiles is mostly empty and the library wins.
    TileChoice choose_tiles(int B, int T) const {
        const auto pick = [&](const std::vector<TileKernel>& kernels, int N) {
            for (const TileKernel& k : kernels)
                if (2 * ((N + k.width - 1) / k.width) <= ctx.sm_count) return k;
            return TileKernel{};
        };
        if (B != 1 || T <= 192 || T > 256 || (cfg.hidden_dim & 63) || (cfg.mlp_dim & 7)) return {};
        return { pick(tiles_bias, 3 * cfg.hidden_dim), pick(tiles_bias_gelu, cfg.mlp_dim) };
    }

    static constexpr int kFineRows = 16384;  // 32 waves of 10 s, the largest pass that was measured
    static constexpr int kSumRows = 1024;    // rows of FP32 partial sums; with 768 columns they take half of the L2 cache
    static constexpr int kSumParts = 8;

    // Whether the products of a post-norm layer write FP16 values for the norm to add, and do not add to the FP32 state
    // themselves. That took 1 to 10 percent off passes with 392 to 1992, 3984 and 4768 rows on an RTX 3090, and added 4 to one
    // with 2384.
    bool adds_in_norm(int M) const { return fn_part_sums[0] && ((M >= 320 && M <= 2048) || M >= 3584); }

    // A short product has fewer library tiles than the card has cores, and the rest of the cores wait. Small tiles with K in
    // parts keep them busy, and the norm behind the product adds the parts. The numbers are the fastest ones on the 82 cores
    // of an RTX 3090, by rows of tiles. Where there are none, the pass was no faster with them.
    struct PartTile { int width = 0, parts = 1; };
    enum Product { kOut, kFc1, kFc2 };
    PartTile part_tile(Product product, int M) const {
        struct Row { int D, tiles; PartTile of[3]; };
        static const Row kRows[] = {
            { 768, 2, { { 80, 4 }, {}, { 80, 4 } } },          { 768, 3, { { 64, 4 }, { 64, 1 }, { 64, 4 } } },
            { 768, 4, { { 80, 4 }, {}, { 80, 4 } } },          { 768, 5, { { 80, 3 }, {}, { 80, 3 } } },
            { 768, 10, { { 64, 2 }, {}, { 128, 2 } } },
            { 1024, 3, { { 80, 4 }, { 80, 1 }, { 80, 4 } } },  { 1024, 5, { { 64, 2 }, { 128, 1 }, { 128, 4 } } },
        };
        if (fn_part_sums[0] && cfg.mlp_dim == 4 * cfg.hidden_dim)
            for (const Row& r : kRows)
                if (r.D == cfg.hidden_dim && r.tiles == (M + 63) / 64) return r.of[product];
        return {};
    }

    void launch_part(const CUfunction (&fn)[3], PartTile t, const void* A, const void* W, const void* bias, void* C, int M, int N, int K) {
        launch_fine(fn[t.width == 64 ? 0 : t.width == 80 ? 1 : 2], A, W, bias, C, M, N, K, t.width, t.parts);
    }

    // Whether the small tiles take the products of a pass with M rows.
    bool fine_tiles(int M) const {
        return fn_fine_add[0] != nullptr && M <= kFineRows && !cfg.do_stable_layer_norm &&
               (cfg.hidden_dim & 63) == 0 && (cfg.mlp_dim & 63) == 0;
    }

    void launch_fine(CUfunction fn, const void* A, const void* W, const void* bias, void* C, int M, int N, int K, int width, int parts, int pitch = 0, int height = 64) {
        if (!pitch) pitch = K;
        // Blocks start with x running fastest, so a group of columns takes all rows before the next group starts. Bands
        // of rows that fit in L2 keep every group from reading the activations from DRAM again.
        const int tiles = (M + height - 1) / height, fit = std::max(1, ctx.l2_bytes / 2 / (height * pitch * 2));
        const int bands = ctx.l2_bytes > 0 ? (tiles + fit - 1) / fit : 1, band = (tiles + bands - 1) / bands;
        void* args[] = { &A, &W, &bias, &C, &M, &N, &K, &pitch, &parts };
        launch(fn, (unsigned)band, (unsigned)((N + width - 1) / width), (unsigned)(bands * parts), 128u, 1u, 1u, args);
    }

    // Where the deep tiles beat the other tiles and the library products, measured at 49, 98, 149, 249 and 298 rows of 768 values and
    // the first four of 1024. With more rows they reach half the rate of the tensor cores, and the library more.
    enum DeepUse { kUseQkv = 1, kUseFc1 = 2, kUseOut = 4, kUseFc2 = 8, kUseConv = 16 };
    int deep_uses(int M) const {
        const int D = cfg.hidden_dim;
        // In front of a layer only the norms of 768 and of 1024 values add parts.
        const int out = !cfg.do_stable_layer_norm || D == 768 || D == 1024 ? kUseOut : 0, fc2 = out ? kUseFc2 : 0;
        // On 108 cores a third row of tiles still finds a core for every tile, with K cut in two or more for most products.
        if (M <= 64 || (M <= 192 && D <= 768 && ctx.sm_count >= 100)) return kUseQkv | kUseFc1 | out | fc2 | kUseConv;
        if (M <= 128) return out | fc2 | kUseConv | (D <= 768 ? kUseFc1 : D == 1024 ? kUseQkv : 0);
        return M <= 256 && D <= 768 ? out : 0;
    }

    // The tile and the parts of K with the least work for the busiest core, if no core has more than one tile.
    struct DeepPlan { DeepTile tile; int parts = 0; };
    // `room`: rows of sums that fit where they go, or 0 for d_mlp_f32. `narrow`: also the widths that are no multiple of 16.
    DeepPlan deep_plan(DeepKind kind, int M, int N, int K, int most = 1, long room = 0, bool narrow = false) const {
        DeepPlan best;
        if (K % 32 || N % 16) return best;
        long least = LONG_MAX;
        for (const DeepTile& t : deep[kind])
            for (int parts = 1; parts <= (t.width % 16 && !narrow ? 0 : most); ++parts) {
                if (((M + t.height - 1) / t.height) * ((N + t.width - 1) / t.width) * parts > ctx.sm_count || (room ? (long)parts * M > room : parts > 3 && parts * M > 512)) break;  // see d_mlp_f32
                const long work = (long)t.height * t.width * ((K / 32 + parts - 1) / parts);
                if (work < least) { least = work; best = { t, parts }; }
            }
        return best;
    }
    // The plan of a product of a layer. At up to 64 rows, one row of tiles, the narrow widths keep 74 to 80 cores at work instead of 64. The
    // second feed-forward product has parts enough for that without them.
    DeepPlan layer_plan(DeepUse use, DeepKind kind, int M) const {
        const int D = cfg.hidden_dim, F = cfg.mlp_dim;
        const bool one = M <= 64;
        if (!(deep_uses(M) & use)) return {};
        if (use == kUseQkv) return deep_plan(kind, M, 3 * D, D, 1, 0, one);
        if (use == kUseFc1) return deep_plan(kind, M, F, D, 1, 0, one);
        if (use == kUseOut) return deep_plan(kind, M, D, D, 8, 0, one);
        return deep_plan(kind, M, D, F, 8);
    }
    void launch_deep(const DeepPlan& d, const void* A, const void* W, const void* bias, void* C, int M, int N, int K, int pitch = 0) {
        const size_t bytes = (size_t)d.parts * M * N * 4;
        if ((C == d_mlp_f32 && bytes > cap_mlp_f32) || (C == d_conv_f32 && bytes > cap_conv_f32)) {
            ctx.last_error = "wav2vec2: the partial sums do not fit into their buffer";
            ctx.call_error = cudaErrorInvalidValue;
            return;
        }
        if (!pitch) pitch = K;
        void* args[] = { &A, &W, &bias, &C, &M, &N, &K, &pitch, const_cast<int*>(&d.parts) };
        tfcuda::launch_kernel(ctx, d.tile.fn, (unsigned)((M + d.tile.height - 1) / d.tile.height), (unsigned)((N + d.tile.width - 1) / d.tile.width), (unsigned)d.parts,
                              128u, 1u, 1u, d.tile.bytes, args);
    }

    // Pieces of 16 rows for a warp of the positional convolution, and parts of its 128 taps. The time is that of the busiest core, where a tap
    // takes as long as its pieces and one more, for the weights and the barrier. Every part is one more sum for the next kernel to add, which
    // costs most where the sums do not stay in L2. Measured for 149 frames on cards of 40, 58, 80 and 108 cores.
    struct SlidePlan { int pieces = 2, parts = 1; };
    static constexpr int kPosRows = 4096;  // of sums, if there are parts
    SlidePlan slide_plan(int B, int T) const {
        SlidePlan best;
        float least = 1e30f;
        const int64_t M = (int64_t)B * T;
        for (int pieces = 2; pieces <= 5; ++pieces)
            for (int parts = 1; parts <= 8 && (parts == 1 || parts * M <= kPosRows); ++parts) {
                const int64_t blocks = (int64_t)((T + 32 * pieces - 1) / (32 * pieces)) * B * cfg.pos_conv_groups * parts;
                const float sums = (float)(parts * M) / (parts * M * cfg.hidden_dim * 8 <= ctx.l2_bytes ? 200.0f : 60.0f);
                const float work = (float)((blocks + ctx.sm_count - 1) / ctx.sm_count * ((16 + parts - 1) / parts) * (pieces + 1)) + sums;
                if (work < least) { least = work; best = { pieces, parts }; }
            }
        return best;
    }
    unsigned slide_bytes(int pieces) const {
        const int CG = cfg.hidden_dim / cfg.pos_conv_groups;
        return (unsigned)(2 * (CG + 8) * (32 * pieces + cfg.pos_conv_kernel - 1 + 2 * CG));
    }

    // Only the norm behind a convolution of 512 channels adds parts.
    int conv_ln_parts(int C) const { return cfg.feat_extract_norm == 1 && C == 512 && fn_conv_ln_gelu_512[8] ? 8 : 1; }
    // For 1600 rows of sums in FP32 the library cuts K and adds the parts in a second kernel. A convolution in front of a norm that is two
    // such products takes 126 us that way, and 74 with these tiles. With 800 and with 2400 rows it does not cut K and is as fast as they are.
    bool pair_conv(int M, int N, int K) const { return fn_pair_sums && M > 1600 && M <= 3200 && N % 32 == 0 && K % 32 == 0; }

    struct FinePlan { bool wide; int parts; };  // 80 columns instead of 64, parts of K

    // The time of a product is that of its busiest core. The times of one stage of 32 steps come from the kernel times of
    // passes with 249 to 3984 rows on an A10G: up to two blocks on a core wait for memory together, from three blocks on
    // the tensor cores are the limit. The norm adds the parts, which takes it a microsecond for a part of 150 rows. The
    // sum without parts goes to memory as FP32 values that are read, changed and written.
    FinePlan plan_fine(int M, int N, int K, bool sum) const {
        static constexpr float kStage[2][3] = { { 0.50f, 0.72f, 0.36f }, { 0.75f, 1.07f, 0.46f } };  // us: one block, two, each of more
        FinePlan best{ false, 1 };
        float least = 1e30f;
        for (int parts = 1; parts <= (sum ? kSumParts : 1) && (parts == 1 || parts * M <= kSumRows); ++parts)
            for (int wide = 0; wide < 2; ++wide) {
                const int width = wide ? 80 : 64, blocks = ((M + 63) / 64) * ((N + width - 1) / width) * parts;
                const int stages = (K / 32 + parts - 1) / parts, most = (blocks + ctx.sm_count - 1) / ctx.sm_count;
                const float stage = most <= 2 ? kStage[wide][most - 1] : kStage[wide][2] * most;
                const float after = parts > 1 ? parts * M / 150.0f : (sum ? M / 128.0f : 0.0f);
                if (stages * stage + after < least) { least = stages * stage + after; best = { wide != 0, parts }; }
            }
        return best;
    }

    void launch_fine_bias(const CUfunction (&fn)[2], const void* A, const void* W, const void* bias, void* C, int M, int N, int K, int pitch = 0) {
        const bool wide = plan_fine(M, N, K, false).wide;
        launch_fine(fn[wide], A, W, bias, C, M, N, K, wide ? 80 : 64, 1, pitch);
    }

    // A * W for the norm behind it: into d_mlp_f32 in parts, whose number is returned, or added to d_res (0).
    int launch_fine_sum(const void* A, const void* W, int M, int N, int K) {
        const FinePlan plan = plan_fine(M, N, K, true);
        const bool split = plan.parts > 1;
        launch_fine((split ? fn_fine_sums : fn_fine_add)[plan.wide], A, W, nullptr, split ? d_mlp_f32 : d_res, M, N, K, plan.wide ? 80 : 64, plan.parts);
        return split ? plan.parts : 0;
    }

    bool ensure_buffers(int B, int L_in, int T, bool want_extract, bool has_mask, bool in_f16, std::string& err) {
        size_t need_in = std::max<size_t>((size_t)B * L_in * sizeof(float), 4096);
        if (need_in > cap_in_bytes) {
            clear_graphs();
            free_dev(d_in);
            cap_in_bytes = 0;
            if (!alloc_dev(d_in, need_in, err)) return false;
            cap_in_bytes = need_in;
        }
        if (in_f16) {
            size_t need_in16 = std::max<size_t>((size_t)B * L_in * sizeof(__half), 4096);
            if (need_in16 > cap_in_f16_bytes) {
                clear_graphs();
                free_dev(d_in_f16);
                cap_in_f16_bytes = 0;
                if (!alloc_dev(d_in_f16, need_in16, err)) return false;
                cap_in_f16_bytes = need_in16;
            }
        }

        if (has_mask) {
            size_t need_vl = std::max<size_t>((size_t)B * sizeof(int32_t), 256);
            if (need_vl > cap_valid_len_bytes) {
                clear_graphs();
                free_dev(d_valid_len);
                cap_valid_len_bytes = 0;
                if (!alloc_dev(d_valid_len, need_vl, err)) return false;
                cap_valid_len_bytes = need_vl;
            }
        }

        int T0 = (L_in - cfg.conv_kernel[0]) / cfg.conv_stride[0] + 1;
        int C0 = cfg.conv_dim[0];
        bool fused_conv0 = (cfg.conv_kernel[0] <= 16);

        size_t need_f32 = fused_conv0 ? 0 : ((size_t)B * T0 * C0 * sizeof(float));
        size_t need_gn_stats = (fused_conv0 && cfg.feat_extract_norm == 0)
            ? (conv0_by_moments() ? (size_t)B * (C0 + 1 + (size_t)moment_parts(T0) * 65) : (size_t)B * (size_t)conv0_gn_splits(B, T0) * C0) * sizeof(float) * 2
            : 0;
        const int rows0 = conv_rows(L_in);
        int cur_T = rows0 ? rows0 : T0;
        // The last unused window may read K - S rows past the end, so leave 16 rows.
        size_t need_ab = ((size_t)B * cur_T + 16) * C0 * sizeof(__half);
        size_t need_col = 4096;
        for (int i = 1; i < cfg.num_conv_layers; ++i) {
            int nxt_T = rows0 ? cur_T / cfg.conv_stride[i] : (cur_T - cfg.conv_kernel[i]) / cfg.conv_stride[i] + 1;
            int Cin = cfg.conv_dim[i - 1], Cout = cfg.conv_dim[i], K = cfg.conv_kernel[i], S = cfg.conv_stride[i];
            bool use_conv_f16 = (cfg.feat_extract_norm == 0) && !keep_conv_f32(i) && ((Cout & 7) == 0) && fn_gelu_inplace_f16 &&
                (!cfg.conv_bias || (i < (int)d_conv_b16.size() && d_conv_b16[i] != nullptr &&
                                    supports_epi(B * nxt_T / (rows0 ? conv_parts(i) : 1), Cout, K * Cin, CUBLASLT_EPILOGUE_BIAS)));
            if (!use_conv_f16) {
                need_f32 = std::max(need_f32, (size_t)B * nxt_T * Cout * sizeof(float));
            }
            need_ab = std::max(need_ab, ((size_t)B * nxt_T + 16) * Cout * sizeof(__half));
            bool skip_im2col = rows0 > 0 || ((K == S) && (B == 1 || cur_T == nxt_T * S));
            if (!skip_im2col) {
                need_col = std::max(need_col, (size_t)B * nxt_T * K * Cin * sizeof(__half));
            }
            cur_T = nxt_T;
        }

        if (need_f32 > cap_conv_f32) {
            clear_graphs();
            free_dev(d_conv_f32);
            cap_conv_f32 = 0;
            if (!alloc_dev(d_conv_f32, need_f32, err)) return false;
            cap_conv_f32 = need_f32;
        }
        if (need_gn_stats > cap_gn_stats) {
            clear_graphs();
            free_dev(d_gn_stats);
            cap_gn_stats = 0;
            if (!alloc_dev(d_gn_stats, need_gn_stats, err)) return false;
            cap_gn_stats = need_gn_stats;
        }
        if (need_ab > cap_conv_a) {
            clear_graphs();
            free_dev(d_conv_a); free_dev(d_conv_b);
            cap_conv_a = cap_conv_b = 0;
            if (!alloc_dev(d_conv_a, need_ab, err) || !alloc_dev(d_conv_b, need_ab, err)) {
                free_dev(d_conv_a); free_dev(d_conv_b);
                return false;
            }
            cap_conv_a = cap_conv_b = need_ab;
        }
        if (need_col > cap_col) {
            clear_graphs();
            free_dev(d_col);
            cap_col = 0;
            if (!alloc_dev(d_col, need_col, err)) return false;
            cap_col = need_col;
        }

        if (B > cap_B || T > cap_T) {
            clear_graphs();
            int nB = std::max(B, cap_B), nT = std::max(T, cap_T);
            size_t nM = ((size_t)nB * nT + 255ULL) & ~255ULL;  // whole tiles of LeanGemm::kRows rows
            int D = cfg.hidden_dim;
            int C_g = D / cfg.pos_conv_groups;
            free_transformer_buffers();
            bool ok = true;
            size_t pos_out_rows = std::max<size_t>(nM, (size_t)(fn_pos_conv_deep ? 5 : 4) * std::min<size_t>(nM, 512));
            if (fn_pos_conv_slide[0]) pos_out_rows = std::max(pos_out_rows, std::min<size_t>(8 * nM, kPosRows));
            ok = ok && alloc_dev(d_res,     nM * D * 4, err);
            ok = ok && alloc_dev(d_xnorm,   nM * D * 2, err);
            ok = ok && alloc_dev(d_pos_in,  nM * D * 2, err);
            ok = ok && alloc_dev(d_pos_out, pos_out_rows * D * 4, err);
            if (!fn_pos_conv_mma) {
                ok = ok && alloc_dev(d_pos_col, nM * (size_t)cfg.pos_conv_kernel * C_g * 2, err);
            }
            ok = ok && alloc_dev(d_qkv,     nM * 3 * D * 2, err);
            ok = ok && alloc_dev(d_attn,    nM * D * 2, err);
            ok = ok && alloc_dev(d_mlp,     nM * cfg.mlp_dim * 2, err);
            // The products with 3 * D and mlp_dim columns in FP32, or the partial sums of launch_fine_sum.
            const size_t sums = fn_fine_sums[0] ? std::min<size_t>(kSumParts * nM, (size_t)kSumRows) * D : 0;
            cap_mlp_f32 = std::max({ nM * std::max(cfg.mlp_dim, 3 * D), sums, deep[kSums].empty() ? 0 : (size_t)512 * D }) * 4;
            ok = ok && alloc_dev(d_mlp_f32, cap_mlp_f32, err);
            if (cfg.has_rel_pos && !d_gates) ok = ok && alloc_dev(d_gate, (size_t)nB * cfg.num_heads * nT * 4, err);
            if (cfg.has_lm_head) ok = ok && alloc_dev(d_head_pad, nM * std::max(cfg.vocab_size_pad, 8) * 4, err);
            if (!ok) {
                free_transformer_buffers();
                return false;
            }
            // Zero-initialize padded tail rows once so M_pad GEMMs never read NaN/Inf in unused rows
            cudaMemsetAsync(d_res, 0, nM * D * 4, ctx.stream);
            cudaMemsetAsync(d_xnorm, 0, nM * D * 2, ctx.stream);
            cudaMemsetAsync(d_attn, 0, nM * D * 2, ctx.stream);
            cudaMemsetAsync(d_mlp, 0, nM * cfg.mlp_dim * 2, ctx.stream);
            cap_B = nB;
            cap_T = nT;
        }

        int out_dim = std::max(cfg.vocab_size, cfg.hidden_dim);
        size_t need_out = std::max<size_t>((size_t)B * T * out_dim * sizeof(float), 4096);
        if (need_out > cap_out_bytes) {
            clear_graphs();
            free_dev(d_out);
            cap_out_bytes = 0;
            if (!alloc_dev(d_out, need_out, err)) return false;
            cap_out_bytes = need_out;
        }

        if (want_extract) {
            int C_last = cfg.conv_dim[cfg.num_conv_layers - 1];
            size_t need_ext = std::max<size_t>((size_t)B * T * C_last * sizeof(float), 4096);
            if (need_ext > cap_extract_bytes) {
                clear_graphs();
                free_dev(d_extract);
                cap_extract_bytes = 0;
                if (!alloc_dev(d_extract, need_ext, err)) return false;
                cap_extract_bytes = need_ext;
            }
        }
        return true;
    }

    bool ensure_rel_bias_1d(int T, std::string& err) {
        if (!cfg.has_rel_pos || cached_rel_T == T) return true;
        size_t need = (size_t)cfg.num_heads * (2 * T - 1) * sizeof(float);
        if (need > cap_rel_bytes) {
            clear_graphs();
            free_dev(d_rel_bias_1d);
            cap_rel_bytes = 0;
            cached_rel_T = -1;
            if (!alloc_dev(d_rel_bias_1d, need, err)) return false;
            cap_rel_bytes = need;
        }
        const void* re = wptr(rel_attn_embed);
        RelBias1DParams rp { T, cfg.num_heads, cfg.num_buckets, cfg.max_bucket_distance };
        void* args[] = { &re, &d_rel_bias_1d, &rp };
        launch(fn_rel_bias_1d, (uint32_t)((2 * T - 1 + 255) / 256), (uint32_t)cfg.num_heads, 1, 256, 1, 1, args);
        if (ctx.call_error != cudaSuccess) {
            err = cudaGetErrorString(ctx.call_error);
            return false;
        }
        cached_rel_T = T;
        return true;
    }

    // FP16 rounds a column coarsely that has nearly the same large value in every frame. The norms in front of the last layers of
    // wav2vec2-large-xlsr-53 give such columns, and their rounding makes nearly the whole error of that model in FP16. So a constant
    // is taken from every column before it is rounded, and the bias of the product gives it back: W x + b = W (x - c) + (b + W c).
    // The keys do without it, in all models: one vector added to all keys adds one number to all scores of a query, and the softmax
    // does not see it. Any c is right, and one near the values leaves little to round: c is the mean over the frames of a fixed wave.
    bool moves_norm() const { return cfg.do_stable_layer_norm && !cfg.has_rel_pos; }  // otherwise the norm has other readers
    float* centre_of(int l) const { return static_cast<float*>(d_centres) + (size_t)l * 4 * cfg.hidden_dim; }
    const void* norm1_bias(int l) const { return centred && moves_norm() ? centre_of(l) : wptr(layers[l].ln1_b); }
    const void* qkv_bias(int l) const { return centred ? centre_of(l) + cfg.hidden_dim : wptr(layers[l].qkv_b); }

    void centre() {
        constexpr int L = 16000;
        const int D = cfg.hidden_dim, T = output_length(L);
        const size_t values = (size_t)cfg.num_layers * 4 * D;
        if (!fn_centre_mean || !fn_centre_bias || T <= 0) return;
        // Tones and noise under an envelope.
        std::vector<float> wave(L), found(values);
        double sum = 0.0, squares = 0.0;
        uint64_t noise = 1;
        for (int i = 0; i < L; ++i) {
            noise = noise * 48271 % 2147483647;
            const double t = i / 16000.0;
            const double v = (0.6 + 0.4 * std::sin(20 * t)) * (0.4 * std::sin(900 * t) + 0.3 * std::sin(2700 * t) + 0.2 * std::sin(6500 * t)) +
                             0.3 * ((double)noise / 2147483647.0 * 2.0 - 1.0);
            wave[(size_t)i] = (float)v;
            sum += v;
            squares += v * v;
        }
        const double mean = sum / L, scale = 1.0 / std::sqrt(squares / L - mean * mean);
        for (float& v : wave) v = (float)((v - mean) * scale);
        std::string none;
        prewarm_epi_queries(1, L, T);
        if (!ensure_buffers(1, L, T, false, false, false, none) || (cfg.has_rel_pos && !ensure_rel_bias_1d(T, none)) ||
            !alloc_dev(d_centres, values * sizeof(float), none) || tfcuda::upload(ctx, d_in, wave.data(), L * sizeof(float)) != cudaSuccess)
            return;
        const cudaError_t before = ctx.call_error;
        centring = true;
        encode_compute(1, L, T, true, false, false);
        centring = false;
        const bool ran = tfcuda::synchronize(ctx) == cudaSuccess && !lt.failed &&
            cudaMemcpy(found.data(), d_centres, values * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        ctx.call_error = before;
        lt.failed = false;
        if (!ran || !std::all_of(found.begin(), found.end(), [](float v) { return std::isfinite(v); })) return;
        centred = true;
        for (int l = 0; l < cfg.num_layers; ++l) {
            free_dev(d_qkv_b16[(size_t)l]);
            d_qkv_b16[(size_t)l] = tfcuda::half_copy(ctx, qkv_bias(l), (size_t)3 * D);
        }
    }

    // One layer: the weights of both halves of the gate [2, Dh], their biases [2] and the constants [H], in steps of 16 bytes.
    size_t gate_floats() const { return ((size_t)2 * cfg.head_dim + 2 + cfg.num_heads + 3) & ~(size_t)3; }

    // The model sums four of the eight outputs of a small product for each half of the gate. The sum of the weights does the same.
    bool load_gates(std::string& err) {
        if (!cfg.has_rel_pos || !fn_flash_attn_relpos || !fn_flash_attn_fp32_in_relpos) return true;
        const size_t Dh = (size_t)cfg.head_dim, H = (size_t)cfg.num_heads, each = gate_floats();
        std::vector<float> all(each * (size_t)cfg.num_layers, 0.0f), w(8 * Dh);
        float b[8];
        for (int l = 0; l < cfg.num_layers; ++l) {
            float* to = all.data() + each * (size_t)l;
            if (cudaMemcpy(w.data(), wptr(layers[l].gru_w), w.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(b, wptr(layers[l].gru_b), sizeof(b), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(to + 2 * Dh + 2, wptr(layers[l].gru_const), H * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "reading the gates failed";
                return false;
            }
            for (size_t i = 0; i < 8; ++i) {
                for (size_t d = 0; d < Dh; ++d) to[(i / 4) * Dh + d] += w[i * Dh + d];
                to[2 * Dh + i / 4] += b[i];
            }
        }
        if (!alloc_dev(d_gates, all.size() * sizeof(float), err)) return false;
        if (tfcuda::upload(ctx, d_gates, all.data(), all.size() * sizeof(float)) == cudaSuccess) return true;
        err = "writing the gates failed";
        return false;
    }

    void encode_compute(int B, int L_in, int T, bool want_hidden, bool want_extract, bool has_mask,
                        bool in_f16 = false, bool out_f16 = false) {
        int D = cfg.hidden_dim;
        int M = B * T;
        uint32_t ln_tpg = (D >= 768) ? 256 : 128;
        const void* vl_ptr = has_mask ? d_valid_len : nullptr;
        const int deep_for = deep_uses(M);

        if (in_f16) {
            BiasActParams ip { B, L_in };
            void* args[] = { &d_in_f16, &d_in, &ip };
            uint64_t total = (uint64_t)B * (uint64_t)L_in;
            uint32_t gx = (uint32_t)std::min<uint64_t>((total + 255) / 256, 65535ULL);
            launch(fn_f16_to_f32, gx, 1, 1, 256, 1, 1, args);
        }

        // Stage 1: 7-layer Conv Feature Extractor
        int T_cur = (L_in - cfg.conv_kernel[0]) / cfg.conv_stride[0] + 1;
        int C_cur = cfg.conv_dim[0];
        void* feat_cur = d_conv_a;
        void* feat_nxt = d_conv_b;
        const int rows0 = conv_rows(L_in);
        int rows = rows0 ? rows0 : T_cur;  // per batch item in feat_cur, the first T_cur are used

        // B waves from the one at `first`. The output starts at the beginning of its buffer, also for a group of them.
        const auto convolve_first = [&](const int first, const int B) {
            const float* wav = static_cast<const float*>(d_in) + (size_t)first * L_in;
            if (cfg.conv_kernel[0] <= 16) {
                if (cfg.feat_extract_norm == 0) {
                    // Fused Zero-DRAM Conv0 + GroupNorm + GELU (2-pass L2-hot wav)
                    int splits = conv0_gn_splits(B, T_cur);
                    const void* w0 = wptr(convs[0].w);
                    const void* lw = wptr(convs[0].ln_w);
                    const void* lb = wptr(convs[0].ln_b);
                    if (conv0_by_moments()) {
                        Conv0MomentsParams mp { B, L_in, T_cur, C_cur, moment_parts(T_cur), cfg.ln_eps };
                        void* moments = static_cast<float*>(d_gn_stats) + (size_t)B * (C_cur + 1) * 2;
                        void* margs[] = { &wav, &moments, &mp };
                        launch(fn_conv0_moments, (uint32_t)mp.parts, (uint32_t)B, 1, 96, 1, 1, margs);
                        void* cargs[] = { &moments, &w0, &lw, &lb, &d_gn_stats, &mp };
                        launch(fn_conv0_gn_scale, (uint32_t)((C_cur + 63) / 64), (uint32_t)B, 1, 224, 1, 1, cargs);
                    } else {
                        Conv0GNStatsParams sp { B, L_in, T_cur, C_cur, cfg.conv_kernel[0], cfg.conv_stride[0], splits };
                        void* sargs[] = { &wav, &w0, &d_gn_stats, &sp };
                        launch(fn_conv0_gn_stats, (uint32_t)((C_cur + 31) / 32), (uint32_t)splits, (uint32_t)B, 32, 8, 1, sargs);
                    }

                    Conv0GNApplyParams ap { B, L_in, T_cur, C_cur, cfg.conv_kernel[0], cfg.conv_stride[0], splits, cfg.ln_eps, rows };
                    if (conv0_by_moments() && fn_conv0_apply_mma && (C_cur & 7) == 0) {
                        void* aargs[] = { &wav, &w0, &d_gn_stats, &feat_cur, &ap };
                        launch(fn_conv0_apply_mma, (uint32_t)((C_cur + 127) / 128), (uint32_t)((T_cur + 319) / 320), (uint32_t)B, 128, 1, 1, aargs);
                    } else {
                        void* aargs[] = { &wav, &w0, &d_gn_stats, &lw, &lb, &feat_cur, &ap };
                        launch(fn_conv0_gn_apply, (uint32_t)((C_cur + 31) / 32), (uint32_t)splits, (uint32_t)B, 32, 8, 1, aargs);
                    }
                } else {
                    // Fused Zero-DRAM Conv0 + LayerNorm + GELU (single launch!)
                    const void* w0 = wptr(convs[0].w);
                    const void* b0 = cfg.conv_bias ? wptr(convs[0].b) : nullptr;
                    const void* lw = wptr(convs[0].ln_w);
                    const void* lb = wptr(convs[0].ln_b);
                    Conv0LNParams lp { B, L_in, T_cur, C_cur, cfg.conv_kernel[0], cfg.conv_stride[0], cfg.conv_bias, cfg.ln_eps, rows };
                    void* args[] = { &wav, &w0, &b0, &lw, &lb, &feat_cur, &lp };
                    if (cfg.conv_kernel[0] == 10 && cfg.conv_stride[0] == 5 && C_cur == 512 && !conv0_ln_gelu_k10s5.empty()) {
                        // The blocks with the fewest rows on the busiest core.
                        const auto most_rows = [&](int high) { return ((T_cur + high - 1) / high * B + ctx.sm_count - 1) / ctx.sm_count * high; };
                        auto best = conv0_ln_gelu_k10s5[0];
                        for (const auto& f : conv0_ln_gelu_k10s5) if (most_rows(f.first) < most_rows(best.first)) best = f;
                        launch(best.second, (uint32_t)((T_cur + best.first - 1) / best.first), (uint32_t)B, 1, 256, 1, 1, args);
                    } else {
                        launch(fn_conv0_ln_gelu, (uint32_t)(B * T_cur), 1, 1, 128, 1, 1, args);
                    }
                }
            } else {
                const void* w0 = wptr(convs[0].w);
                const void* b0 = cfg.conv_bias ? wptr(convs[0].b) : nullptr;
                Conv0Params cp { B, L_in, T_cur, C_cur, cfg.conv_kernel[0], cfg.conv_stride[0], cfg.conv_bias };
                void* args[] = { &wav, &w0, &b0, &d_conv_f32, &cp };
                launch(fn_conv0, (uint32_t)((C_cur + 31) / 32), clamp_gy(((int64_t)B * T_cur + 7) / 8), 1, 32, 8, 1, args);
                if (cfg.feat_extract_norm == 0) {
                    const void* lw = wptr(convs[0].ln_w);
                    const void* lb = wptr(convs[0].ln_b);
                    GroupNormParams gp { B, T_cur, C_cur, cfg.ln_eps };
                    void* gargs[] = { &d_conv_f32, &lw, &lb, &feat_cur, &gp };
                    launch(fn_gn_gelu, (uint32_t)((C_cur + 31) / 32), (uint32_t)B, 1, 32, 8, 1, gargs);
                } else {
                    const void* zb = nullptr;
                    const void* lw = wptr(convs[0].ln_w);
                    const void* lb = wptr(convs[0].ln_b);
                    void* no_ext = nullptr;
                    LayerNormParams lp { B * T_cur, C_cur, cfg.ln_eps, 0, 1, 0, 0 };
                    void* largs[] = { &d_conv_f32, &zb, &lw, &lb, &feat_cur, &no_ext, &lp };
                    launch(fn_ln_f32, (uint32_t)(B * T_cur), 1, 1, 128, 1, 1, largs);
                }
            }
        };

        // The windows of a convolution are rows of its input that lie S * C_in apart, so the tiles need no copies of
        // them and no second product for every other window, and apply the GELU themselves. This wins at any size.
        const auto fine_conv = [&](int i) {
            return rows0 > 0 && fn_fine_sums[0] && cfg.feat_extract_norm == 0 &&
                (cfg.conv_kernel[i] * cfg.conv_dim[i - 1]) % 32 == 0 && (cfg.conv_dim[i] & 63) == 0;
        };
        bool last_conv_in_f32 = false;
        const auto launch_conv_ln = [&](const void** pre_bias, const void** w, const void** b, void* out, LayerNormParams lp, int of_parts = 1) {
            if (fn_conv_ln_gelu_512[of_parts] && lp.C == 512) {
                void* args[] = { &d_conv_f32, pre_bias, w, b, out, &lp };
                launch(fn_conv_ln_gelu_512[of_parts], (uint32_t)((lp.M + 3) / 4), 1, 1, 128, 1, 1, args);
            } else {
                void* no_ext = nullptr;
                void* args[] = { &d_conv_f32, pre_bias, w, b, out, &no_ext, &lp };
                launch(fn_ln_f32, (uint32_t)lp.M, 1, 1, 128, 1, 1, args);
            }
        };
        // Convolution i from the beginning of feat_cur to the place of B waves from the one at `first`.
        void* const conv_buffers[2] = { feat_cur, feat_nxt };
        const auto convolve = [&](const int i, const int first, const int B) {
            int T_nxt = (T_cur - cfg.conv_kernel[i]) / cfg.conv_stride[i] + 1;
            int C_in = C_cur, C_out = cfg.conv_dim[i], K = cfg.conv_kernel[i], S = cfg.conv_stride[i];
            const int rows_nxt = rows0 ? rows / S : T_nxt;
            void* feat_nxt = static_cast<__half*>(conv_buffers[i & 1]) + (size_t)first * rows_nxt * C_out;
            const int M_nxt = B * rows_nxt;
            const int parts = rows0 ? conv_parts(i) : 1;
            bool skip_im2col = rows0 > 0 || ((K == S) && (B == 1 || T_cur == T_nxt * S));
            const void* gemm_in = feat_cur;
            if (!skip_im2col) {
                Im2Col1DParams ip { B, T_cur, T_nxt, C_in, K, S };
                void* args[] = { &feat_cur, &d_col, &ip };
                launch(fn_im2col1d, (uint32_t)(((K * C_in) / 4 + 63) / 64), clamp_gy(((int64_t)M_nxt + 3) / 4), 1, 64, 4, 1, args);
                gemm_in = d_col;
            }
            auto conv_gemm = [&](void* out, bool out_f32, cublasLtEpilogue_t epi, const void* bias) {
                for (int g = 0; g < parts; ++g) {
                    lt.failed |= !tfcuda::lt_gemm(
                        ctx, M_nxt / parts, C_out, K * C_in, false, true,
                        CUDA_R_16F, static_cast<const __half*>(gemm_in) + (size_t)g * S * C_in, rows0 ? parts * S * C_in : K * C_in,
                        CUDA_R_16F, wptr(convs[i].w), K * C_in,
                        out_f32 ? CUDA_R_32F : CUDA_R_16F, static_cast<char*>(out) + (size_t)g * C_out * (out_f32 ? 4 : 2), parts * C_out,
                        1.0f, 0.0f, epi, bias, CUDA_R_16F);
                }
            };
            bool fuse_last_ln = (i + 1 == cfg.num_conv_layers) && (cfg.feat_extract_norm == 0);
            bool use_conv_f16 = (cfg.feat_extract_norm == 0) && !keep_conv_f32(i) && ((C_out & 7) == 0) && fn_gelu_inplace_f16 &&
                (!cfg.conv_bias || (i < (int)d_conv_b16.size() && d_conv_b16[i] != nullptr &&
                                    supports_epi(M_nxt / parts, C_out, K * C_in, CUBLASLT_EPILOGUE_BIAS)));
            if (fine_conv(i)) {
                const void* cb = cfg.conv_bias ? wptr(convs[i].b) : nullptr;
                const int pitch = S * C_in;
                // The last convolutions have fewer tiles than the card has cores, so theirs are half as high.
                const bool low = fn_fine_gelu_half && ((M_nxt + 63) / 64) * (C_out / 64) <= ctx.sm_count;
                if (fuse_last_ln) {
                    last_conv_in_f32 = true;
                    launch_fine(low ? fn_fine_sums_half : fn_fine_sums[0], gemm_in, wptr(convs[i].w), nullptr, d_conv_f32, M_nxt, C_out, K * C_in, 64, 1, pitch, low ? 32 : 64);
                } else if (low) {
                    launch_fine(fn_fine_gelu_half, gemm_in, wptr(convs[i].w), cb, feat_nxt, M_nxt, C_out, K * C_in, 64, 1, pitch, 32);
                } else {
                    launch_fine_bias(fn_fine_gelu, gemm_in, wptr(convs[i].w), cb, feat_nxt, M_nxt, C_out, K * C_in, pitch);
                }
            } else if (const DeepPlan d = rows0 > 0 && C_in % 8 == 0 && (deep_for & kUseConv) ? deep_plan(cfg.feat_extract_norm == 0 && !fuse_last_ln ? kGelu : kSums, M_nxt, C_out, K * C_in, conv_ln_parts(C_out), std::max(1L, (long)B * (rows0 / cfg.conv_stride[1]) * cfg.conv_dim[1] / C_out)) : DeepPlan{}; d.parts) {  // d_conv_f32 holds convolution 1
                const void* cb = cfg.conv_bias ? wptr(convs[i].b) : nullptr;
                if (cfg.feat_extract_norm == 0 && !fuse_last_ln) {
                    launch_deep(d, gemm_in, wptr(convs[i].w), cb, feat_nxt, M_nxt, C_out, K * C_in, S * C_in);
                } else {
                    launch_deep(d, gemm_in, wptr(convs[i].w), nullptr, d_conv_f32, M_nxt, C_out, K * C_in, S * C_in);
                    if (cfg.feat_extract_norm == 1) {
                        const void* lw = wptr(convs[i].ln_w);
                        const void* lb = wptr(convs[i].ln_b);
                        LayerNormParams lp { M_nxt, C_out, cfg.ln_eps, cfg.conv_bias, 1, 0, 0 };
                        launch_conv_ln(&cb, &lw, &lb, &feat_nxt, lp, d.parts);
                    } else {
                        last_conv_in_f32 = true;
                    }
                }
            } else if (use_conv_f16) {
                if (cfg.conv_bias) {
                    conv_gemm(feat_nxt, false, CUBLASLT_EPILOGUE_BIAS, d_conv_b16[i]);
                } else {
                    conv_gemm(feat_nxt, false, CUBLASLT_EPILOGUE_DEFAULT, nullptr);
                }
                BiasActParams bp { M_nxt, C_out };
                void* args[] = { &feat_nxt, &bp };
                uint64_t total8 = ((uint64_t)M_nxt * (uint64_t)C_out) >> 3;
                uint32_t gx = (uint32_t)std::min<uint64_t>((total8 + 255) / 256, 65535ULL);
                launch(fn_gelu_inplace_f16, gx, 1, 1, 256, 1, 1, args);
            } else {
                if (rows0 > 0 && C_in % 8 == 0 && cfg.feat_extract_norm == 1 && pair_conv(M_nxt, C_out, K * C_in)) {
                    launch_fine(fn_pair_sums, gemm_in, wptr(convs[i].w), nullptr, d_conv_f32, M_nxt, C_out, K * C_in, 96, 1, S * C_in);
                } else {
                    conv_gemm(d_conv_f32, true, CUBLASLT_EPILOGUE_DEFAULT, nullptr);
                }
                if (cfg.feat_extract_norm == 1) {
                    const void* cb = cfg.conv_bias ? wptr(convs[i].b) : nullptr;
                    const void* lw = wptr(convs[i].ln_w);
                    const void* lb = wptr(convs[i].ln_b);
                    LayerNormParams lp { M_nxt, C_out, cfg.ln_eps, cfg.conv_bias, 1, 0, 0 };
                    launch_conv_ln(&cb, &lw, &lb, &feat_nxt, lp);
                } else if (fuse_last_ln) {
                    last_conv_in_f32 = true;
                } else {
                    const void* cb = cfg.conv_bias ? wptr(convs[i].b) : nullptr;
                    BiasActParams bp { M_nxt, C_out };
                    void* args[] = { &d_conv_f32, &cb, &feat_nxt, &bp };
                    launch(fn_bias_gelu_f32_to_f16, (uint32_t)((C_out / 4 + 63) / 64), clamp_gy(((int64_t)M_nxt + 3) / 4), 1, 64, 4, 1, args);
                }
            }
        };
        const int groups = conv_groups(B, L_in);
        for (int g = 0; g < groups; ++g) {
            const int first = (int)((int64_t)B * g / groups), waves = (int)((int64_t)B * (g + 1) / groups) - first;
            convolve_first(first, waves);
            if (groups > 1) convolve(1, first, waves);
        }
        for (int i = 1; i < cfg.num_conv_layers; ++i) {
            if (i > 1 || groups == 1) convolve(i, 0, B);
            std::swap(feat_cur, feat_nxt);
            T_cur = (T_cur - cfg.conv_kernel[i]) / cfg.conv_stride[i] + 1;
            rows = rows0 ? rows / cfg.conv_stride[i] : T_cur;
            C_cur = cfg.conv_dim[i];
        }

        // Feature Projection: LayerNorm(512) -> Linear(512 -> D) + bias + mask zeroing
        {
            const void* lw = wptr(fp_ln_w);
            const void* lb = wptr(fp_ln_b);
            void* ext_ptr = want_extract ? d_extract : nullptr;
            if (last_conv_in_f32) {
                const void* cb = cfg.conv_bias ? wptr(convs[cfg.num_conv_layers - 1].b) : nullptr;
                LayerNormParams lp { M, C_cur, cfg.ln_eps, cfg.conv_bias, 2, T, rows };
                void* args[] = { &d_conv_f32, &cb, &lw, &lb, &feat_nxt, &ext_ptr, &lp };
                launch(fn_ln_f32, (uint32_t)M, 1, 1, 128, 1, 1, args);
            } else {
                const void* zb = nullptr;
                LayerNormParams lp { M, C_cur, cfg.ln_eps, 0, 0, T, rows };
                void* args[] = { &feat_cur, &zb, &lw, &lb, &feat_nxt, &ext_ptr, &lp };
                launch(fn_ln_f16, (uint32_t)M, 1, 1, 128, 1, 1, args);
            }
        }
        const DeepPlan proj = M <= 128 && !deep[kSums].empty() ? deep_plan(kSums, M, D, C_cur, 8) : DeepPlan{};
        if (proj.parts) launch_deep(proj, feat_nxt, wptr(fp_proj_w), nullptr, d_mlp_f32, M, D, C_cur);
        else lt.gemm_nt(feat_nxt, wptr(fp_proj_w), d_res, M, D, C_cur, true, 1.0f, 0.0f);
        {
            const void* pb = wptr(fp_proj_b);
            ProjBiasParams bp { B, T, D, proj.parts };
            void* args[] = { &d_res, &pb, &vl_ptr, &d_pos_in, &d_mlp_f32, &bp };
            launch(fn_proj_bias, (uint32_t)((D / 4 + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, args);
        }

        // Stage 2: Grouped Positional Conv1d (1-launch implicit-GEMM Tensor Core with Split-K or fallback im2col+GEMM)
        {
            int G = cfg.pos_conv_groups;
            int pos_sk = 1;
            if (fn_pos_conv_deep && d_pos_w_ptrs && T <= 192 && M <= 512) {
                const int CG = D / G;
                pos_sk = 5;  // the best of 2 to 8 for 49, 98 and 149 frames
                PosConvMmaParams pcp { B, T, D, G, pos_sk };
                void* args[] = { &d_pos_in, &d_pos_w_ptrs, &d_pos_out, &pcp };
                const unsigned bytes = (unsigned)(2 * (CG + 8) * (4 * CG + 63 + (cfg.pos_conv_kernel + pos_sk - 1) / pos_sk));
                tfcuda::launch_kernel(ctx, fn_pos_conv_deep, (uint32_t)((T + 63) / 64), (uint32_t)G, (uint32_t)(B * pos_sk), 128, 1, 1, bytes, args);
            } else if (fn_pos_conv_slide[0] && d_pos_w_ptrs) {
                const SlidePlan plan = slide_plan(B, T);
                pos_sk = plan.parts;
                PosConvMmaParams pcp { B, T, D, G, pos_sk };
                void* args[] = { &d_pos_in, &d_pos_w_ptrs, &d_pos_out, &pcp };
                const int rows = 32 * plan.pieces;
                tfcuda::launch_kernel(ctx, fn_pos_conv_slide[plan.pieces - 2], (uint32_t)((T + rows - 1) / rows), (uint32_t)G, (uint32_t)(B * pos_sk), 128, 1, 1, slide_bytes(plan.pieces), args);
            } else if (fn_pos_conv_mma && d_pos_w_ptrs) {
                int pos_blocks = ((T + 63) / 64) * G * B;
                if (B == 1 && M <= 512 && (cfg.pos_conv_kernel % 4) == 0 && pos_blocks <= 32) pos_sk = 4;
                else if (B == 1 && M <= 512 && (cfg.pos_conv_kernel % 2) == 0 && pos_blocks <= 64) pos_sk = 2;
                PosConvMmaParams pcp { B, T, D, G, pos_sk };
                void* args[] = { &d_pos_in, &d_pos_w_ptrs, &d_pos_out, &pcp };
                launch(fn_pos_conv_mma, (uint32_t)((T + 63) / 64), (uint32_t)G, (uint32_t)(B * pos_sk), 128, 1, 1, args);
            } else {
                int C_g = D / G;
                int K = cfg.pos_conv_kernel;
                int pad = K / 2;
                for (int g = 0; g < G; ++g) {
                    PosIm2ColParams pip { B, T, D, C_g, K, pad, g };
                    void* args[] = { &d_pos_in, &d_pos_col, &pip };
                    launch(fn_pos_im2col, (uint32_t)(((K * C_g) / 4 + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, args);
                    float* dst_g = static_cast<float*>(d_pos_out) + g * C_g;
                    lt.failed |= !tfcuda::lt_gemm(
                        ctx, M, C_g, K * C_g, false, true,
                        CUDA_R_16F, d_pos_col, K * C_g,
                        CUDA_R_16F, wptr(pos_conv_w[g]), K * C_g,
                        CUDA_R_32F, dst_g, D, 1.0f, 0.0f);
                }
            }
            const void* pb = wptr(pos_conv_b);
            const void* lw = wptr(cfg.do_stable_layer_norm ? layers[0].ln1_w : enc_ln_w);
            const void* lb = cfg.do_stable_layer_norm ? norm1_bias(0) : wptr(enc_ln_b);
            PosMergeParams pmp { M, D, cfg.ln_eps, cfg.do_stable_layer_norm, pos_sk };
            void* args[] = { &d_res, &d_pos_out, &pb, &lw, &lb, &d_xnorm, &pmp };
            launch(fn_pos_merge, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
        }

        // Stage 3: L Transformer Encoder Layers (Post-LN or Pre-LN, optional WavLM relative bias & mask)
        const int M_gemm = gemm_pad_m(B, T);
        const bool fine = fine_tiles(M), lean_ffn = lean_takes(M);
        const TileChoice tile = fine ? TileChoice{} : choose_tiles(B, T);
        const bool f16_delta = !cfg.do_stable_layer_norm && !fine && adds_in_norm(M);
        auto launch_res_ln = [&](bool is_pre, void** args, int of_parts = 0) {
            const bool fast = B == 1 || D <= 768 || (of_parts && !fine) || !deep[kSums].empty();
            // Those kernels keep the form of the layers; the norm after the last layer of a pre-norm model has the other one.
            if (of_parts > 0 && of_parts <= 8 && fast && is_pre == (cfg.do_stable_layer_norm != 0) && fn_res_ln_parts[of_parts]) {
                launch(fn_res_ln_parts[of_parts], (uint32_t)M, 1, 1, (uint32_t)(D / 8), 1, 1, args);
                return;
            }
            if (fast && D == 768 && (is_pre ? fn_res_pre_ln_d768 : fn_res_post_ln_d768)) {
                launch(is_pre ? fn_res_pre_ln_d768 : fn_res_post_ln_d768, (uint32_t)M, 1, 1, 96, 1, 1, args);
            } else if (fast && D == 1024 && (is_pre ? fn_res_pre_ln_d1024 : fn_res_post_ln_d1024)) {
                launch(is_pre ? fn_res_pre_ln_d1024 : fn_res_post_ln_d1024, (uint32_t)M, 1, 1, 128, 1, 1, args);
            } else {
                launch(is_pre ? fn_res_pre_ln : (of_parts ? fn_res_post_ln_parts : fn_res_post_ln), (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
        };
        for (int l = 0; l < cfg.num_layers; ++l) {
            const EncLayerOffs& lo = layers[l];
            const void* gate = d_gates ? static_cast<const float*>(d_gates) + gate_floats() * (size_t)l : nullptr;
            if (cfg.has_rel_pos && !gate) {
                const void* gw = wptr(lo.gru_w);
                const void* gb = wptr(lo.gru_b);
                const void* gc = wptr(lo.gru_const);
                WavLMGateParams gp { B, T, cfg.num_heads, cfg.head_dim };
                void* gargs[] = { &d_xnorm, &gw, &gb, &gc, &d_gate, &gp };
                launch(fn_wavlm_gate, (uint32_t)((T + 3) / 4), (uint32_t)(B * cfg.num_heads), 1, 128, 1, 1, gargs);
            }
            // QKV GEMM + FlashAttention-2
            // Final layer uses SMEM-tiled FP32-QKV attention to prevent Q/K outlier (>150) softmax drift.
            // Earlier layers fuse QKV bias directly inside cuBLASLt FP16 epilogue (0 extra DRAM / 0 extra launches).
            {
                W2VAttnParams ap { B, T, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim) };
                const CUfunction half_f16 = cfg.has_rel_pos ? fn_flash_attn_relpos_halves : fn_flash_attn_halves;
                const CUfunction half_f32 = cfg.has_rel_pos ? fn_flash_attn_fp32_in_relpos_halves : fn_flash_attn_fp32_in_halves;
                CUfunction fa = cfg.has_rel_pos ? fn_flash_attn_relpos : fn_flash_attn;
                // With a core for each block there are twice the warps to spare.
                const bool halves = half_f16 && half_f32 &&
                    (int64_t)B * cfg.num_heads * ((T + 63) / 64) <= ctx.sm_count;
                if (halves) fa = half_f16;
                bool use_f32_attn = (l + 1 == cfg.num_layers) && (cfg.head_dim <= 256) && (fn_flash_attn_f32 != nullptr);
                if (centring) {
                    float* to = centre_of(l);
                    float* bias = to + D;
                    const void *lb = wptr(lo.ln1_b), *w = wptr(lo.qkv_w), *b = wptr(lo.qkv_b);
                    const int whole = moves_norm();
                    void* margs[] = { &d_xnorm, &lb, &d_mlp_f32, &to, &M, &D };
                    launch(fn_centre_mean, (uint32_t)((D + 255) / 256), 1, 1, 256, 1, 1, margs);
                    void* bargs[] = { &w, &d_mlp_f32, &b, &bias, &D, const_cast<int*>(&whole) };
                    launch(fn_centre_bias, (uint32_t)((3 * D + 255) / 256), 1, 1, 256, 1, 1, bargs);
                }
                if (use_f32_attn) {
                    if (const DeepPlan d = layer_plan(kUseQkv, kSums, M); d.parts)
                        launch_deep(d, d_xnorm, wptr(lo.qkv_w), nullptr, d_mlp_f32, M, 3 * D, D);
                    else
                        lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_mlp_f32, M_gemm, 3 * D, D, true, 1.0f, 0.0f);
                    const void* qb = qkv_bias(l);
                    void* rb = cfg.has_rel_pos ? d_rel_bias_1d : nullptr;
                    void* gt = cfg.has_rel_pos ? d_gate : nullptr;
                    void* args[] = { &d_mlp_f32, &qb, &rb, &gt, &vl_ptr, &d_attn, &ap };
                    CUfunction split = halves ? half_f32 : (cfg.has_rel_pos ? fn_flash_attn_fp32_in_relpos : fn_flash_attn_fp32_in);
                    if (split && cfg.has_rel_pos) {
                        void* rargs[] = { &d_mlp_f32, &qb, &rb, &d_xnorm, &gate, &vl_ptr, &d_attn, &ap };
                        launch(split, (uint32_t)((T + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, halves ? 256 : 128, 1, 1, rargs);
                    } else if (split) {
                        launch(split, (uint32_t)((T + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, halves ? 256 : 128, 1, 1, args);
                    } else if (cfg.head_dim == 64 && fn_flash_attn_f32_dh64) {
                        launch(fn_flash_attn_f32_dh64, (uint32_t)((T + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 256, 1, 1, args);
                    } else {
                        launch(fn_flash_attn_f32, (uint32_t)((T + 3) / 4), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                    }
                } else if (fa) {
                    if (fine) {
                        launch_fine_bias(fn_fine_bias, d_xnorm, wptr(lo.qkv_w), qkv_bias(l), d_qkv, M, 3 * D, D);
                    } else if (const DeepPlan d = layer_plan(kUseQkv, kBias, M); d.parts) {
                        launch_deep(d, d_xnorm, wptr(lo.qkv_w), qkv_bias(l), d_qkv, M, 3 * D, D);
                    } else if (tile.qkv.fn) {
                        launch_tile(tile.qkv, d_xnorm, wptr(lo.qkv_w), qkv_bias(l), d_qkv, T, 3 * D, D);
                    } else if (l < (int)d_qkv_b16.size() && d_qkv_b16[l] && supports_epi(M_gemm, 3 * D, D, CUBLASLT_EPILOGUE_BIAS)) {
                        lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M_gemm, 3 * D, D, false, 1.0f, 0.0f,
                                   CUBLASLT_EPILOGUE_BIAS, d_qkv_b16[l]);
                    } else {
                        lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_mlp_f32, M_gemm, 3 * D, D, true, 1.0f, 0.0f);
                        const void* qb = qkv_bias(l);
                        BiasActParams qbp { M, 3 * D };
                        void* bargs[] = { &d_mlp_f32, &qb, &d_qkv, &qbp };
                        launch(fn_bias_f32_to_f16, (uint32_t)(((3 * D) / 4 + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, bargs);
                    }
                    void* args[] = { &d_qkv, &d_rel_bias_1d, &d_gate, &vl_ptr, &d_attn, &ap };
                    void* rargs[] = { &d_qkv, &d_rel_bias_1d, &d_xnorm, &gate, &vl_ptr, &d_attn, &ap };
                    int rows = 64, threads = halves ? 256 : 128;
                    // Where there are deep tiles: the fewest rows for a block with which every block still has a core for itself.
                    for (int i = 0; i < 2; ++i) {
                        const int fewer = 16 << i;
                        const CUfunction pieces = fn_flash_attn_pieces[cfg.has_rel_pos][i];
                        if (!pieces || (int64_t)B * cfg.num_heads * ((T + fewer - 1) / fewer) > ctx.sm_count) continue;
                        fa = pieces; rows = fewer; threads = fewer * 8;
                        break;
                    }
                    launch(fa, (uint32_t)((T + rows - 1) / rows), (uint32_t)cfg.num_heads, (uint32_t)B, (uint32_t)threads, 1, 1, cfg.has_rel_pos ? rargs : args);
                } else {
                    lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M_gemm, 3 * D, D, false, 1.0f, 0.0f);
                    const void* qb = qkv_bias(l);
                    void* rb = cfg.has_rel_pos ? d_rel_bias_1d : nullptr;
                    void* gt = cfg.has_rel_pos ? d_gate : nullptr;
                    void* args[] = { &d_qkv, &qb, &rb, &gt, &vl_ptr, &d_attn, &ap };
                    launch(fn_flash_attn_gen, (uint32_t)T, (uint32_t)cfg.num_heads, (uint32_t)B, 32, 1, 1, args);
                }
            }
            // Out Proj: accumulates directly into FP32 d_res, or the norm adds its parts, or its FP16 values if adds_in_norm.
            // Pre-LN keeps to FP32: rounding these sums and those of the convolutions made half of the error of wav2vec2-xls-r-300m.
            void* delta_ptr = f16_delta ? d_pos_in : nullptr;
            int parts = 0;
            if (fine) {
                parts = launch_fine_sum(d_attn, wptr(lo.out_w), M, D, D);
                delta_ptr = parts ? d_mlp_f32 : nullptr;
            } else if (const DeepPlan d = layer_plan(kUseOut, kSums, M); d.parts) {
                launch_deep(d, d_attn, wptr(lo.out_w), nullptr, d_mlp_f32, M, D, D);
                parts = d.parts;
                delta_ptr = d_mlp_f32;
            } else if (const PartTile t = part_tile(kOut, M); t.width) {
                launch_part(fn_part_sums, t, d_attn, wptr(lo.out_w), nullptr, d_mlp_f32, M, D, D);
                parts = t.parts;
                delta_ptr = d_mlp_f32;
            } else if (f16_delta) {
                lt.gemm_nt(d_attn, wptr(lo.out_w), d_pos_in, M_gemm, D, D, false, 1.0f, 0.0f);
            } else {
                lt.gemm_nt(d_attn, wptr(lo.out_w), d_res, M_gemm, D, D, true, 1.0f, 1.0f);
            }
            {
                const void* ob = wptr(lo.out_b);
                const void* lw = wptr(cfg.do_stable_layer_norm ? lo.ln2_w : lo.ln1_w);
                const void* lb = wptr(cfg.do_stable_layer_norm ? lo.ln2_b : lo.ln1_b);
                W2VResLnParams rlp { M, D, cfg.ln_eps, 1, parts };
                void* args[] = { &d_res, &delta_ptr, &ob, &lw, &lb, &d_xnorm, &rlp };
                launch_res_ln(cfg.do_stable_layer_norm != 0, args, parts);
            }
            // FFN: FC1 fused cuBLASLt BIAS epilogue (FP32-accumulated bias -> FP16) + vectorized exact erf-GELU -> FC2
            using Lean = tfcuda::LeanGemm;
            if (lean_ffn) {
                lt.failed |= !lean.run(ctx, Lean::TO_F16_GELU, M, { d_xnorm }, wptr(lo.fc1_w), { d_mlp, true }, wptr(lo.fc1_b));
            } else if (fine) {
                launch_fine_bias(fn_fine_gelu, d_xnorm, wptr(lo.fc1_w), wptr(lo.fc1_b), d_mlp, M, cfg.mlp_dim, D);
            } else if (const DeepPlan d = layer_plan(kUseFc1, kGelu, M); d.parts) {
                launch_deep(d, d_xnorm, wptr(lo.fc1_w), wptr(lo.fc1_b), d_mlp, M, cfg.mlp_dim, D);
            } else if (tile.fc1.fn) {
                launch_tile(tile.fc1, d_xnorm, wptr(lo.fc1_w), wptr(lo.fc1_b), d_mlp, T, cfg.mlp_dim, D);
            } else if (const PartTile t = part_tile(kFc1, M); t.width) {
                launch_part(fn_part_gelu, t, d_xnorm, wptr(lo.fc1_w), wptr(lo.fc1_b), d_mlp, M, cfg.mlp_dim, D);
            } else if ((cfg.mlp_dim & 7) == 0 && fn_bias_gelu_f16_v8 && M > kExactRows) {
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp, M_gemm, cfg.mlp_dim, D, false, 1.0f, 0.0f);
                bias_gelu(d_mlp, wptr(lo.fc1_b), M, cfg.mlp_dim);
            } else {
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp_f32, M_gemm, cfg.mlp_dim, D, true, 1.0f, 0.0f);
                const void* fb1 = wptr(lo.fc1_b);
                BiasActParams bp { M, cfg.mlp_dim };
                void* args[] = { &d_mlp_f32, &fb1, &d_mlp, &bp };
                launch(fn_bias_gelu_f32_to_f16, (uint32_t)((cfg.mlp_dim / 4 + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, args);
            }
            if (lean_ffn) {
                parts = 0;
                delta_ptr = nullptr;
                lt.failed |= !lean.run(ctx, Lean::ADD_F32, M, { d_mlp, true }, wptr(lo.fc2_w), { d_res });
            } else if (fine) {
                parts = launch_fine_sum(d_mlp, wptr(lo.fc2_w), M, D, cfg.mlp_dim);
                delta_ptr = parts ? d_mlp_f32 : nullptr;
            } else if (const DeepPlan d = layer_plan(kUseFc2, kSums, M); d.parts) {
                launch_deep(d, d_mlp, wptr(lo.fc2_w), nullptr, d_mlp_f32, M, D, cfg.mlp_dim);
                parts = d.parts;
                delta_ptr = d_mlp_f32;
            } else if (const PartTile t = part_tile(kFc2, M); t.width) {
                launch_part(fn_part_sums, t, d_mlp, wptr(lo.fc2_w), nullptr, d_mlp_f32, M, D, cfg.mlp_dim);
                parts = t.parts;
                delta_ptr = d_mlp_f32;
            } else if (f16_delta) {
                parts = 0;
                delta_ptr = d_pos_in;
                lt.gemm_nt(d_mlp, wptr(lo.fc2_w), d_pos_in, M_gemm, D, cfg.mlp_dim, false, 1.0f, 0.0f);
            } else {
                parts = 0;
                delta_ptr = nullptr;
                lt.gemm_nt(d_mlp, wptr(lo.fc2_w), d_res, M_gemm, D, cfg.mlp_dim, true, 1.0f, 1.0f);
            }
            bool has_next = (l + 1 < cfg.num_layers);
            {
                const void* fb2 = wptr(lo.fc2_b);
                const void* lw = wptr(cfg.do_stable_layer_norm ? (has_next ? layers[l + 1].ln1_w : enc_ln_w) : lo.ln2_w);
                const void* lb = cfg.do_stable_layer_norm && has_next ? norm1_bias(l + 1) : wptr(cfg.do_stable_layer_norm ? enc_ln_b : lo.ln2_b);
                int do_ln = cfg.do_stable_layer_norm ? (has_next ? 1 : 0) : 1;
                if (cfg.do_stable_layer_norm && !has_next) {
                    W2VResLnParams rlp { M, D, cfg.ln_eps, cfg.has_lm_head, parts };
                    void* args[] = { &d_res, &delta_ptr, &fb2, &lw, &lb, &d_xnorm, &rlp };
                    launch_res_ln(false, args, parts);
                } else {
                    W2VResLnParams rlp { M, D, cfg.ln_eps, do_ln, parts };
                    void* args[] = { &d_res, &delta_ptr, &fb2, &lw, &lb, &d_xnorm, &rlp };
                    launch_res_ln(cfg.do_stable_layer_norm != 0, args, parts);
                }
            }
        }

        // Stage 4: Optional CTC lm_head or raw hidden_states
        if (cfg.has_lm_head && !want_hidden) {
            // The parts of a large vocabulary must fit into d_mlp_f32 as well.
            const long room = std::min((long)(cap_mlp_f32 / 4 / cfg.vocab_size_pad), (long)std::max(512, 3 * M));
            const DeepPlan head = M <= 128 && !deep[kSums].empty() ? deep_plan(kSums, M, cfg.vocab_size_pad, D, 8, std::max(1L, room)) : DeepPlan{};
            if (head.parts) launch_deep(head, d_xnorm, wptr(lm_head_w), nullptr, d_mlp_f32, M, cfg.vocab_size_pad, D);
            else lt.gemm_nt(d_xnorm, wptr(lm_head_w), d_head_pad, M, cfg.vocab_size_pad, D, true, 1.0f, 0.0f);
            const void* hb = wptr(lm_head_b);
            SliceBiasParams sbp { M, cfg.vocab_size, cfg.vocab_size_pad, 1, head.parts };
            void* args[] = { head.parts ? &d_mlp_f32 : &d_head_pad, &hb, &d_out, &sbp };
            launch(out_f16 ? fn_slice_bias_f16 : fn_slice_bias,
                   (uint32_t)((cfg.vocab_size + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, args);
        }
    }

    // The results of a pass in the caller's memory. Hidden states are still in d_res.
    cudaError_t deliver(const GraphKey& k, void* out, void* extract, bool extract_f16, cudaStream_t stream) {
        const int T = output_length(k.L_in), M = k.B * T;
        const auto send = [&](void* from, void* to, int columns, bool as_f16) -> cudaError_t {
            if (!as_f16) return cudaMemcpyAsync(to, from, (size_t)M * columns * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            BiasActParams p { M, columns };
            void* args[] = { &from, &to, &p };
            const CUresult made = cuLaunchKernel(fn_f32_to_f16, (unsigned)((columns / 4 + 63) / 64), clamp_gy(((int64_t)M + 3) / 4), 1, 64, 4, 1, 0,
                                                 reinterpret_cast<CUstream>(stream), args, nullptr);
            return made == CUDA_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
        };
        cudaError_t err;
        if (cfg.has_lm_head && !k.want_hidden) {
            err = cudaMemcpyAsync(out, d_out, (size_t)M * cfg.vocab_size * (k.out_f16 ? sizeof(__half) : sizeof(float)), cudaMemcpyDeviceToDevice, stream);
        } else {
            err = send(d_res, out, cfg.hidden_dim, k.out_f16 != 0);
        }
        const int last = cfg.conv_dim[cfg.num_conv_layers - 1];
        if (err == cudaSuccess && extract) err = send(d_extract, extract, last, extract_f16);
        return err;
    }

    int forward(const void* wav, const int32_t* valid_lengths, int B, int L_in,
                int want_hidden, int use_cuda_graph,
                void* out_ptr, void* out_extract_ptr, int* out_T, double* out_ms,
                bool device_io = false, cudaStream_t caller = nullptr,
                bool in_f16 = false, bool out_f16 = false, const float* full = nullptr, bool extract_f16 = false) {
        auto t0 = std::chrono::steady_clock::now();
        if (full) has_waves = false;  // the extractor has gone on to other waves
        const bool waves = has_waves && B == started_B && L_in == started_L;
        const bool widen = (full || waves) && in_f16 && device_io && fn_input_compare && fn_input_widen;
        if (widen) in_f16 = false;  // for the buffers and the graph
        int T = output_length(L_in);
        if (B <= 0 || L_in <= 0 || T <= 0) {
            g_last_error = "Invalid audio length for Wav2Vec2 conv feature extractor";
            return -1;
        }
        bool has_mask = false;
        if (valid_lengths) {
            for (int b = 0; b < B; ++b) {
                if (valid_lengths[b] <= 0 || valid_lengths[b] > T) {
                    g_last_error = "valid_lengths entry out of range [1, T]";
                    return -1;
                }
                if (valid_lengths[b] < T) has_mask = true;
            }
        }
        bool want_extract = (out_extract_ptr != nullptr);
        if (out_T) *out_T = T;

        size_t in_bytes = (size_t)B * L_in * (in_f16 ? sizeof(__half) : sizeof(float));
        int out_dim = (cfg.has_lm_head && !want_hidden) ? cfg.vocab_size : cfg.hidden_dim;
        size_t out_bytes = (size_t)B * T * out_dim * (out_f16 ? sizeof(__half) : sizeof(float));
        int C_last = cfg.conv_dim[cfg.num_conv_layers - 1];
        size_t ext_bytes = (size_t)B * T * C_last * sizeof(float);

        const GraphKey gk { B, L_in, want_hidden ? 1 : 0, want_extract ? 1 : 0, has_mask ? 1 : 0, in_f16 ? 1 : 0, out_f16 ? 1 : 0 };
        if (start_pause > 0) --start_pause;
        if (started) {
            started = false;
            const bool use = widen && use_cuda_graph && has_hot_gk && gk == hot_gk && caller == hot_stream &&
                started_on(wav, B, L_in, caller);
            // Used or not, the pass has the buffers of the engine until it is done.
            cudaError_t err = device_io ? cudaStreamWaitEvent(caller, ev_done, 0) : cudaSuccess;
            start_misses = use ? 0 : start_misses + 1;
            if (start_misses >= kStartMisses) start_pause = 16 << std::min(start_misses - kStartMisses, 6);
            if (use) {
                if (err == cudaSuccess) err = deliver(gk, out_ptr, out_extract_ptr, extract_f16, caller);
                may_start = true;
                if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            if (err != cudaSuccess) { g_last_error = cudaGetErrorString(err); return -1; }
            if (use) return 0;
        }
        may_start = widen;

        // Hot-path direct caller-stream CUDA Graph replay: eliminates cross-stream event syncs & map lookups
        if (device_io && use_cuda_graph && has_hot_gk && hot_exec && gk == hot_gk &&
            (!has_hot_stream || hot_stream == caller) && (!cfg.has_rel_pos || cached_rel_T == T)) {
            hot_stream = caller;
            has_hot_stream = true;
            void* d_in_dst = in_f16 ? d_in_f16 : d_in;
            if (widen && !widen_input(wav, full, B, L_in, caller)) return -1;
            cudaError_t err = widen ? cudaSuccess : cudaMemcpyAsync(d_in_dst, wav, in_bytes, cudaMemcpyDeviceToDevice, caller);
            if (err == cudaSuccess && has_mask) {
                err = cudaMemcpyAsync(d_valid_len, valid_lengths, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, caller);
            }
            if (err == cudaSuccess) err = cudaGraphLaunch(hot_exec, caller);
            if (err == cudaSuccess) err = deliver(gk, out_ptr, out_extract_ptr, extract_f16, caller);
            if (err != cudaSuccess) { g_last_error = cudaGetErrorString(err); return -1; }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        if (has_hot_stream && (!device_io || caller != hot_stream)) {
            if (cudaEventRecord(ev_caller, hot_stream) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                g_last_error = "stream handoff failed";
                return -1;
            }
            has_hot_stream = false;
        }

        prewarm_epi_queries(B, L_in, T);
        std::string alloc_err;
        if (!ensure_buffers(B, L_in, T, want_extract, has_mask, in_f16, alloc_err)) {
            g_last_error = alloc_err;
            return -1;
        }
        if (cfg.has_rel_pos && !ensure_rel_bias_1d(T, alloc_err)) {
            g_last_error = alloc_err;
            return -1;
        }
        prepare_lean(B * T);
        void* d_in_dst = in_f16 ? d_in_f16 : d_in;

        if (device_io) {
            if (cudaEventRecord(ev_caller, caller) != cudaSuccess ||
                cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                g_last_error = "stream ordering failed";
                return -1;
            }
            if (widen) {
                if (!widen_input(wav, full, B, L_in, ctx.stream)) return -1;
            } else if (cudaMemcpyAsync(d_in_dst, wav, in_bytes, cudaMemcpyDeviceToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "cudaMemcpyAsync(d_in) failed";
                return -1;
            }
        } else {
            if (cudaMemcpyAsync(d_in_dst, wav, in_bytes, cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "cudaMemcpyAsync(d_in H2D) failed";
                return -1;
            }
        }

        if (has_mask) {
            if (cudaMemcpyAsync(d_valid_len, valid_lengths, (size_t)B * sizeof(int32_t),
                                cudaMemcpyHostToDevice, ctx.stream) != cudaSuccess) {
                g_last_error = "cudaMemcpyAsync(d_valid_len) failed";
                return -1;
            }
        }

        if (use_cuda_graph) {
            if (graph_cache.size() >= 8 && graph_cache.find(gk) == graph_cache.end()) {
                clear_graphs();
            }
            GraphSlot& slot = graph_cache[gk];
            if (slot.exec) {
                has_hot_gk = true; hot_gk = gk; hot_exec = slot.exec;
                tfcuda::launch_graph(ctx, slot.exec);
            } else if (slot.seen == 0) {
                encode_compute(B, L_in, T, want_hidden != 0, want_extract, has_mask, in_f16, out_f16);
                slot.seen = 1;
            } else {
                cudaGraph_t graph = nullptr;
                const cudaError_t before = ctx.call_error;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);
                cudaError_t ce = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (ce == cudaSuccess) {
                    encode_compute(B, L_in, T, want_hidden != 0, want_extract, has_mask, in_f16, out_f16);
                    ce = tfcuda::end_capture(ctx, &graph);
                }
                if (ce == cudaSuccess && graph) {
                    if (cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0) == cudaSuccess && slot.exec) {
                        cudaGraphDestroy(graph);
                        has_hot_gk = true; hot_gk = gk; hot_exec = slot.exec;
                        tfcuda::launch_graph(ctx, slot.exec);
                    } else {
                        cudaGraphDestroy(graph);
                        slot.exec = nullptr;
                        encode_compute(B, L_in, T, want_hidden != 0, want_extract, has_mask, in_f16, out_f16);
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    lt.failed = false;
                    ctx.call_error = before;
                    encode_compute(B, L_in, T, want_hidden != 0, want_extract, has_mask, in_f16, out_f16);
                }
            }
        } else {
            encode_compute(B, L_in, T, want_hidden != 0, want_extract, has_mask, in_f16, out_f16);
        }

        if (lt.failed) {
            lt.failed = false;
            cudaStreamSynchronize(ctx.stream);
            clear_graphs();
            g_last_error = ctx.last_error;
            return -1;
        }

        if (device_io) {
            cudaError_t err = deliver(gk, out_ptr, out_extract_ptr, extract_f16, ctx.stream);
            if (err == cudaSuccess) err = cudaEventRecord(ev_done, ctx.stream);
            if (err == cudaSuccess) err = cudaStreamWaitEvent(caller, ev_done, 0);
            if (err == cudaSuccess) err = cudaGetLastError();
            if (err == cudaSuccess) err = ctx.call_error;
            if (err != cudaSuccess) { g_last_error = cudaGetErrorString(err); return -1; }
        } else {
            const void* from = cfg.has_lm_head && !want_hidden ? d_out : d_res;
            cudaError_t err = cudaMemcpyAsync(out_ptr, from, out_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            if (err == cudaSuccess && want_extract) {
                err = cudaMemcpyAsync(out_extract_ptr, d_extract, ext_bytes, cudaMemcpyDeviceToHost, ctx.stream);
            }
            if (err == cudaSuccess) err = tfcuda::synchronize(ctx);
            if (err != cudaSuccess) { g_last_error = cudaGetErrorString(err); return -1; }
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    ~W2VCudaEngine() {
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        if (check_stream) {
            cudaStreamSynchronize(check_stream);
            cudaStreamDestroy(check_stream);
            cudaEventDestroy(ev_checked);
            cudaEventDestroy(ev_sent);
            cudaEventDestroy(ev_ready);
            cudaFreeHost(h_differs);
        }
        for (void*& p : d_conv_b16) free_dev(p);
        for (void*& p : d_qkv_b16) free_dev(p);
        free_dev(d_pos_w_ptrs);
        free_dev(d_other);
        clear_graphs();
        free_dev(d_waves);
        free_dev(d_leaves);
        free_dev(d_wave_sums);
        if (h_waves) cudaFreeHost(h_waves);
        free_dev(d_in); free_dev(d_in_f16); free_dev(d_out); free_dev(d_extract); free_dev(d_valid_len);
        free_dev(d_conv_f32); free_dev(d_gn_stats); free_dev(d_conv_a); free_dev(d_conv_b); free_dev(d_col);
        free_transformer_buffers();
        lean.release();
        free_dev(d_rel_bias_1d);
        free_dev(d_gates);
        free_dev(d_centres);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

// (x - mean) / sqrt(variance + 1e-7) of n values in the FP32 steps of NumPy, written to `to` and, if not null, `copy`.
// Runs on the host. Returns 0 if a value is not finite: NumPy then decides which NaN comes out.
int tf_wav2vec2_normalise(const float* x, int64_t n, float* to, float* copy) {
    if (!x || !to || n <= 0) return 0;
    const float scale = numpy_scale(x, n, numpy_mean(x, n), to);
    if (!std::isfinite(scale)) return 0;
    if (copy) {
        for (int64_t i = 0; i < n; ++i) copy[i] = to[i] = to[i] / scale;
    } else {
        for (int64_t i = 0; i < n; ++i) to[i] /= scale;
    }
    return 1;
}

// The size of the pieces in which NumPy sums, for all engines of the process, or 0.
void tf_wav2vec2_sum_pieces(int64_t size) { numpy_piece.store(size, std::memory_order_relaxed); }

// The last two steps of tf_wav2vec2_normalise, for a wave whose mean and divisor are known.
void tf_wav2vec2_scale(const float* x, int64_t n, float mean, float divisor, float* to) {
    for (int64_t i = 0; i < n; ++i) to[i] = (x[i] - mean) / divisor;
}

const char* tf_wav2vec2_last_error() { return g_last_error.c_str(); }
void tf_wav2vec2_destroy(void* handle) { if (handle) delete static_cast<W2VCudaEngine*>(handle); }

void* tf_wav2vec2_create(const char* cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) { g_last_error = "Empty tfw_path"; return nullptr; }
    std::string resolved = (cuh_path && cuh_path[0])
        ? std::string(cuh_path)
        : tfcuda::resolve_shader_path("tf_wav2vec2_cuda.cuh", "wav2vec2");
    if (resolved.empty()) { g_last_error = "Failed to locate tf_wav2vec2_cuda.cuh"; return nullptr; }

    auto* eng = new W2VCudaEngine();
    if (!tfcuda::init_context(eng->ctx, 0, 32)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    eng->lt.ctx = &eng->ctx;

    std::string tfw_s(tfw_path);
    if (!parse_w2v_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) { delete eng; return nullptr; }

    std::string src = tfcuda::read_text_file_str(resolved);
    if (src.empty()) { g_last_error = "Failed to read " + resolved; delete eng; return nullptr; }
    const int dh = eng->cfg.head_dim;
    const bool mma_attn = eng->ctx.sm_arch >= 75 && dh >= 8 && dh <= 128 && dh % 8 == 0;
    const int pos_cg = eng->cfg.hidden_dim / eng->cfg.pos_conv_groups;
    const int pos_k  = eng->cfg.pos_conv_kernel;
    const bool mma_pos = eng->ctx.sm_arch >= 75 && pos_cg >= 16 && pos_cg <= 64 &&
                         (pos_cg % 16) == 0 && pos_k >= 2 && pos_k <= 128 && (pos_k % 2) == 0;
    // Models of 1024 values keep the older kernels here, in the norms and in the products: the newer ones are as accurate, but not with the same bits.
    const bool newer = eng->cfg.hidden_dim <= 768;
    std::vector<std::string> opts;
    // They give few rows a core for every tile. 58 cores gain nothing by that, 80 a little and 108 a sixth of the pass of a short wave.
    const bool deep_tiles = (eng->ctx.sm_arch == 86 && eng->ctx.sm_count == 82) || (newer && eng->ctx.sm_arch >= 75 && eng->ctx.sm_count >= 80);
    if (deep_tiles) opts.push_back("-DW2V_DEEP_TILES");
    if (mma_attn) opts.push_back("-DW2V_HEAD_DIM=" + std::to_string(dh));
    const bool parts_ln = eng->cfg.hidden_dim == 768 || eng->cfg.hidden_dim == 1024;
    if (parts_ln) {
        opts.push_back("-DW2V_PARTS_DIM=" + std::to_string(eng->cfg.hidden_dim));
        opts.push_back(std::string("-DW2V_PARTS_PRE_LN=") + (eng->cfg.do_stable_layer_norm ? "true" : "false"));
    }
    if (mma_pos) {
        opts.push_back("-DW2V_POS_CG=" + std::to_string(pos_cg));
        opts.push_back("-DW2V_POS_K=" + std::to_string(pos_k));
    }
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_wav2vec2_cuda", src, opts, false, nullptr, tfcuda::kProgramParts);
    if (!eng->mod) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) { g_last_error = eng->ctx.last_error; delete eng; return nullptr; }

    auto gf = [&](const char* n) { return tfcuda::get_kernel(eng->ctx, eng->mod, n); };
    eng->fn_conv0_gn_stats = gf("w2v_conv0_gn_stats_f32");
    eng->fn_conv0_gn_apply = gf("w2v_conv0_gn_apply_f32_to_f16");
    eng->fn_conv0_ln_gelu  = gf("w2v_conv0_ln_gelu_f32_to_f16");
    for (int high : { 32, 16, 8 })
        if (const CUfunction f = gf(("w2v_conv0_ln_gelu_k10s5_" + std::to_string(high)).c_str())) eng->conv0_ln_gelu_k10s5.push_back({ high, f });
    eng->fn_conv0          = gf("w2v_conv1d_in1_f32");
    eng->fn_gn_gelu        = gf("w2v_groupnorm_gelu_f32_to_f16");
    eng->fn_ln_f32         = gf("w2v_layernorm_f32_to_f16");
    eng->fn_ln_f16         = gf("w2v_layernorm_f16_to_f16");
    for (int parts = 1; parts <= 8; ++parts) eng->fn_conv_ln_gelu_512[parts] = gf(("w2v_conv_ln_gelu_512_" + std::to_string(parts)).c_str());
    eng->fn_bias_gelu_f32        = gf("w2v_bias_gelu_f16_inplace");
    eng->fn_bias_f32_to_f16      = gf("w2v_bias_f32_to_f16");
    eng->fn_bias_gelu_f32_to_f16 = gf("w2v_bias_gelu_f32_to_f16");
    eng->fn_im2col1d       = gf("w2v_im2col1d_f16");
    eng->fn_proj_bias      = gf("w2v_proj_bias_copy_f16");
    if (mma_pos) eng->fn_pos_conv_mma = gf("w2v_pos_conv_mma_f16_to_f32");
    for (int i = 0; mma_pos && newer && pos_k % 32 == 0 && i < 4; ++i) {
        eng->fn_pos_conv_slide[i] = gf(("w2v_pos_conv_slide_" + std::to_string(i + 2)).c_str());
        if (cuFuncSetAttribute(eng->fn_pos_conv_slide[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)eng->slide_bytes(i + 2)) != CUDA_SUCCESS) { g_last_error = "wav2vec2: no room for the positional convolution"; delete eng; return nullptr; }
    }
    if (mma_pos && deep_tiles) eng->fn_pos_conv_deep = gf("w2v_pos_conv_deep");
    if (eng->fn_pos_conv_deep && cuFuncSetAttribute(eng->fn_pos_conv_deep, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304) != CUDA_SUCCESS) eng->fn_pos_conv_deep = nullptr;
    if (deep_tiles) {
        const std::vector<int> widths[3] = { { 32, 40, 48, 64, 80, 96, 128 }, { 32, 40, 48, 56, 64, 80, 96, 112, 128 }, { 32, 40, 48, 56, 64, 80, 96, 128 } };
        const char* kinds[3] = { "bias", "gelu", "sums" };
        const auto add = [&](int k, int width, int height) {
            const std::string name = std::string("w2v_deep_") + kinds[k] + "_" + std::to_string(width) + (height == 32 ? "_low" : "");
            const unsigned bytes = (unsigned)(8 * (height + width) * 32 * 2);
            CUfunction fn = gf(name.c_str());
            if (fn && cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)bytes) == CUDA_SUCCESS)
                eng->deep[k].push_back({ fn, width, height, bytes });
        };
        for (int k = 0; k < 3; ++k) for (int width : widths[k]) add(k, width, 64);
        for (int k = 1; k < 3; ++k) for (int width : { 32, 64 }) add(k, width, 32);
        eng->fn_pair_sums = gf("w2v_pair_sums_96");
    }
    if (parts_ln) for (int parts = 1; parts <= 8; ++parts) eng->fn_res_ln_parts[parts] = gf(("w2v_res_bias_ln_parts_" + std::to_string(parts)).c_str());
    eng->fn_centre_mean    = gf("w2v_centre_mean");
    eng->fn_centre_bias    = gf("w2v_centre_bias");
    eng->fn_pos_im2col     = gf("w2v_pos_im2col_group_f16");
    eng->fn_pos_merge      = gf("w2v_pos_gelu_res_ln");
    eng->fn_rel_bias_1d    = gf("w2v_wavlm_rel_bias_1d");
    eng->fn_wavlm_gate     = gf("w2v_wavlm_gate_f32");
    if (mma_attn) {
        eng->fn_flash_attn        = gf("w2v_flash_attn");
        if (dh <= 64) {
            eng->fn_flash_attn_halves = gf("w2v_flash_attn_halves");
            eng->fn_flash_attn_fp32_in_halves = gf("w2v_flash_attn_fp32_in_halves");
            eng->fn_flash_attn_relpos_halves = gf("w2v_flash_attn_relpos_halves");
            eng->fn_flash_attn_fp32_in_relpos_halves = gf("w2v_flash_attn_fp32_in_relpos_halves");
        }
        for (int i = 0; deep_tiles && i < 2; ++i) {
            eng->fn_flash_attn_pieces[0][i] = gf(i ? "w2v_flash_attn_pieces_32" : "w2v_flash_attn_pieces_16");
            eng->fn_flash_attn_pieces[1][i] = gf(i ? "w2v_flash_attn_relpos_pieces_32" : "w2v_flash_attn_relpos_pieces_16");
        }
        eng->fn_flash_attn_relpos = gf("w2v_flash_attn_relpos");
        eng->fn_flash_attn_fp32_in = gf("w2v_flash_attn_fp32_in");
        eng->fn_flash_attn_fp32_in_relpos = gf("w2v_flash_attn_fp32_in_relpos");
    }
    if (eng->ctx.sm_arch >= 80) {
        const char* tile_names[] = {
            "w2v_tile_bias_64", "w2v_tile_bias_80", "w2v_tile_bias_112", "w2v_tile_bias_144",
            "w2v_tile_bias_gelu_64", "w2v_tile_bias_gelu_80", "w2v_tile_bias_gelu_112", "w2v_tile_bias_gelu_144",
        };
        const int tile_widths[] = { 64, 80, 112, 144 };
        for (int i = 0; i < 8; ++i) {
            const int width = tile_widths[i % 4];
            // Three stages of 64 steps up to 80 columns and two above, as w2v_tile_impl has them, or the FP32 sums of one tile.
            const unsigned bytes = (unsigned)std::max((128 + width) * 64 * (width <= 80 ? 3 : 2) * 2, 128 * width * 4);
            CUfunction fn = gf(tile_names[i]);
            if (fn && cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)bytes) == CUDA_SUCCESS)
                (i >= 4 ? eng->tiles_bias_gelu : eng->tiles_bias).push_back({ fn, width, bytes });
        }
    }
    int clock = 0, width = 0;  // of the memory: in kHz, with two transfers in a clock, and in bits
    if (cudaDeviceGetAttribute(&clock, cudaDevAttrMemoryClockRate, eng->ctx.device_id) == cudaSuccess &&
        cudaDeviceGetAttribute(&width, cudaDevAttrGlobalMemoryBusWidth, eng->ctx.device_id) == cudaSuccess && clock > 0 && width > 0 && eng->ctx.sm_count > 0)
        eng->memory_per_core = 2.0f * (float)clock * ((float)width / 8.0f) * 1e-6f / (float)eng->ctx.sm_count;
    cudaDeviceProp card{};
    // The A10G takes 32 clocks for a product of tensor cores where other cards of its generation take 16.
    if (eng->ctx.sm_arch >= 80 && cudaGetDeviceProperties(&card, eng->ctx.device_id) == cudaSuccess && std::strstr(card.name, "A10G")) {
        eng->fn_fine_bias[0] = gf("w2v_fine_bias_64");
        eng->fn_fine_bias[1] = gf("w2v_fine_bias_80");
        eng->fn_fine_gelu[0] = gf("w2v_fine_gelu_64");
        eng->fn_fine_gelu[1] = gf("w2v_fine_gelu_80");
        eng->fn_fine_sums[0] = gf("w2v_fine_sums_64");
        eng->fn_fine_sums[1] = gf("w2v_fine_sums_80");
        eng->fn_fine_add[0] = gf("w2v_fine_add_64");
        eng->fn_fine_add[1] = gf("w2v_fine_add_80");
        eng->fn_fine_gelu_half = gf("w2v_fine_gelu_64_half");
        eng->fn_fine_sums_half = gf("w2v_fine_sums_64_half");
    } else if (eng->ctx.sm_arch == 86 && eng->ctx.sm_count == 82) {
        const char* names[2][3] = { { "w2v_fine_gelu_64", "w2v_fine_gelu_80", "w2v_fine_gelu_128" }, { "w2v_fine_sums_64", "w2v_fine_sums_80", "w2v_fine_sums_128" } };
        bool all = true;
        for (int i = 0; i < 3; ++i) all = (eng->fn_part_gelu[i] = gf(names[0][i])) && (eng->fn_part_sums[i] = gf(names[1][i])) && all;
        if (!all) eng->fn_part_sums[0] = nullptr;  // part_tile looks at this one
    }
    eng->fn_flash_attn_f32_dh64 = gf("w2v_flash_attn_f32_dh64");
    eng->fn_flash_attn_f32 = gf("w2v_flash_attn_f32");
    eng->fn_flash_attn_gen = gf("w2v_flash_attn_generic");
    eng->fn_res_post_ln    = gf("w2v_res_bias_post_ln");
    eng->fn_res_post_ln_parts = gf("w2v_res_bias_post_ln_parts");
    eng->fn_res_pre_ln     = gf("w2v_res_bias_pre_ln");
    eng->fn_res_post_ln_d768  = gf("w2v_res_bias_post_ln_d768");
    eng->fn_res_post_ln_d1024 = gf("w2v_res_bias_post_ln_d1024");
    eng->fn_res_pre_ln_d768   = gf("w2v_res_bias_pre_ln_d768");
    eng->fn_res_pre_ln_d1024  = gf("w2v_res_bias_pre_ln_d1024");
    eng->fn_bias_gelu_f16  = gf("w2v_bias_gelu_f16");
    eng->fn_bias_gelu_f16_v8 = gf("w2v_bias_gelu_f16_v8");
    eng->fn_gelu_inplace_f16 = gf("w2v_gelu_inplace_f16");
    eng->fn_f32_to_f16     = gf("w2v_f32_to_f16");
    eng->fn_f16_to_f32     = gf("w2v_f16_to_f32");
    eng->fn_conv0_moments  = gf("w2v_conv0_moments");
    eng->fn_conv0_gn_scale = gf("w2v_conv0_gn_scale");
    if (eng->ctx.sm_arch >= 80) eng->fn_conv0_apply_mma = gf("w2v_conv0_apply_mma");
    eng->fn_input_compare  = gf("w2v_input_compare");
    eng->fn_input_widen    = gf("w2v_input_widen");
    eng->fn_scale_waves    = gf("w2v_scale_waves");
    // The sums of the host come before the pass, and with many cores that is short: 16 waves of 3 s take 9% less with 108 cores if the card does
    // the sums. With 58 cores or fewer the three launches cost as much as they save.
    if (eng->ctx.sm_count >= 100) {
        eng->fn_wave_sums    = gf("w2v_wave_sums");
        eng->fn_wave_squares = gf("w2v_wave_squares");
        eng->fn_scale_summed_waves = gf("w2v_scale_summed_waves");
    }
    eng->fn_slice_bias     = gf("w2v_slice_bias_f32");
    eng->fn_slice_bias_f16 = gf("w2v_slice_bias_f32_to_f16");

    const TFW2VConfig& c = eng->cfg;
    eng->convs.resize((size_t)c.num_conv_layers);
    for (int i = 0; i < c.num_conv_layers; ++i) {
        std::string p = "conv" + std::to_string(i) + ".";
        eng->convs[i].w = eng->off(p + "w");
        if (c.conv_bias) eng->convs[i].b = eng->off(p + "b");
        if (i == 0 || c.feat_extract_norm == 1) {
            eng->convs[i].ln_w = eng->off(p + "ln.w");
            eng->convs[i].ln_b = eng->off(p + "ln.b");
        }
    }
    eng->fp_ln_w   = eng->off("fp.ln.w");
    eng->fp_ln_b   = eng->off("fp.ln.b");
    eng->fp_proj_w = eng->off("fp.proj.w");
    eng->fp_proj_b = eng->off("fp.proj.b");
    eng->pos_conv_w.resize((size_t)c.pos_conv_groups);
    for (int g = 0; g < c.pos_conv_groups; ++g)
        eng->pos_conv_w[g] = eng->off("pos_conv.w.g" + std::to_string(g));
    eng->pos_conv_b = eng->off("pos_conv.b");
    eng->enc_ln_w   = eng->off("enc.ln.w");
    eng->enc_ln_b   = eng->off("enc.ln.b");
    if (c.has_rel_pos) eng->rel_attn_embed = eng->off("rel_attn_embed");

    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        EncLayerOffs& lo = eng->layers[i];
        lo.ln1_w = eng->off(p + "ln1.w"); lo.ln1_b = eng->off(p + "ln1.b");
        lo.qkv_w = eng->off(p + "qkv.w"); lo.qkv_b = eng->off(p + "qkv.b");
        lo.out_w = eng->off(p + "out.w"); lo.out_b = eng->off(p + "out.b");
        lo.ln2_w = eng->off(p + "ln2.w"); lo.ln2_b = eng->off(p + "ln2.b");
        lo.fc1_w = eng->off(p + "fc1.w"); lo.fc1_b = eng->off(p + "fc1.b");
        lo.fc2_w = eng->off(p + "fc2.w"); lo.fc2_b = eng->off(p + "fc2.b");
        if (c.has_rel_pos) {
            lo.gru_w = eng->off(p + "gru.w");
            lo.gru_b = eng->off(p + "gru.b");
            lo.gru_const = eng->off(p + "gru.const");
        }
    }
    if (c.has_lm_head) {
        eng->lm_head_w = eng->off("lm_head.w");
        eng->lm_head_b = eng->off("lm_head.b");
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor: " + eng->missing_key;
        tf_wav2vec2_destroy(eng);
        return nullptr;
    }
    std::string gate_error;
    if (!eng->load_gates(gate_error)) {
        g_last_error = gate_error;
        tf_wav2vec2_destroy(eng);
        return nullptr;
    }
    if (eng->fn_pos_conv_mma) {
        std::vector<uint64_t> ptrs((size_t)c.pos_conv_groups);
        for (int g = 0; g < c.pos_conv_groups; ++g) {
            ptrs[(size_t)g] = reinterpret_cast<uint64_t>(eng->wptr(eng->pos_conv_w[(size_t)g]));
        }
        std::string perr;
        if (!alloc_dev(eng->d_pos_w_ptrs, ptrs.size() * sizeof(uint64_t), perr) ||
            tfcuda::upload(eng->ctx, eng->d_pos_w_ptrs, ptrs.data(), ptrs.size() * sizeof(uint64_t)) != cudaSuccess) {
            g_last_error = perr.empty() ? "Failed to upload pos_conv weight pointers" : perr;
            tf_wav2vec2_destroy(eng);
            return nullptr;
        }
    }
    eng->centre();
    return (void*)eng;
}

int tf_wav2vec2_output_length(void* handle, int L_in) {
    if (!handle) return -1;
    return static_cast<W2VCudaEngine*>(handle)->output_length(L_in);
}

int tf_wav2vec2_forward_f32_ex(
    void* handle, const float* wav, const int32_t* valid_lengths,
    int B, int L_in, int want_hidden, int use_cuda_graph,
    float* out_ptr, float* out_extract_ptr, int* out_T, double* out_ms) {
    if (!handle || !wav || !out_ptr) return -1;
    TFCUDA_GUARD_CALL(static_cast<W2VCudaEngine*>(handle), g_last_error, -1)
    return static_cast<W2VCudaEngine*>(handle)->forward(
        wav, valid_lengths, B, L_in, want_hidden, use_cuda_graph, out_ptr, out_extract_ptr, out_T, out_ms);
}

int tf_wav2vec2_forward_f32(
    void* handle, const float* wav, int B, int L_in, int want_hidden, int use_cuda_graph,
    float* out_ptr, int* out_T, double* out_ms) {
    return tf_wav2vec2_forward_f32_ex(
        handle, wav, nullptr, B, L_in, want_hidden, use_cuda_graph, out_ptr, nullptr, out_T, out_ms);
}

// `full`: 0, or FP32 values [B, L_in] from which an FP16 input may have been rounded, see w2v_input_compare. The
// extracted features have the type that extract_is_f16 names.
int tf_wav2vec2_forward_device_full(
    void* handle, uintptr_t wav, uintptr_t full, const int32_t* valid_lengths,
    int B, int L_in, int want_hidden, int use_cuda_graph,
    int in_is_f16, int out_is_f16, int extract_is_f16,
    uintptr_t out_ptr, uintptr_t out_extract_ptr, uintptr_t stream, int* out_T, double* out_ms) {
    if (!handle || !wav || !out_ptr) return -1;
    auto* eng = static_cast<W2VCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    int T = eng->output_length(L_in);
    if (T <= 0) { g_last_error = "Audio too short"; return -1; }
    int out_dim = (eng->cfg.has_lm_head && !want_hidden) ? eng->cfg.vocab_size : eng->cfg.hidden_dim;
    int C_last = eng->cfg.conv_dim[eng->cfg.num_conv_layers - 1];
    size_t in_bytes = (size_t)B * L_in * (in_is_f16 ? sizeof(__half) : sizeof(float));
    size_t out_bytes = (size_t)B * T * out_dim * (out_is_f16 ? sizeof(__half) : sizeof(float));
    const size_t ext_bytes = (size_t)B * T * C_last * (extract_is_f16 ? sizeof(__half) : sizeof(float));
    if (extract_is_f16 && C_last % 4) { g_last_error = "FP16 features need a multiple of 4 channels"; return -1; }
    tfcuda::DeviceSpanT<uint8_t> in_s, out_s, ext_s;
    tfcuda::DeviceSpanT<float> full_s;
    if (!tfcuda::make_device_span_t(wav, in_bytes, stream, eng->ctx.device_id, in_s, g_last_error) ||
        !tfcuda::make_device_span_t(out_ptr, out_bytes, stream, eng->ctx.device_id, out_s, g_last_error))
        return -1;
    if (full && !tfcuda::make_device_span_t(full, (size_t)B * L_in, stream, eng->ctx.device_id, full_s, g_last_error)) return -1;
    void* ext_data = nullptr;
    if (out_extract_ptr) {
        if (!tfcuda::make_device_span_t(out_extract_ptr, ext_bytes, stream, eng->ctx.device_id, ext_s, g_last_error))
            return -1;
        ext_data = ext_s.data;
    }
    for (cudaEvent_t* ev : {&eng->ev_caller, &eng->ev_done}) {
        if (!*ev && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
            g_last_error = "cudaEventCreateWithFlags failed";
            return -1;
        }
    }
    return eng->forward(in_s.data, valid_lengths, B, L_in, want_hidden, use_cuda_graph,
                        out_s.data, ext_data, out_T, out_ms, true,
                        reinterpret_cast<cudaStream_t>(stream),
                        in_is_f16 != 0, out_is_f16 != 0, full ? full_s.data : nullptr, extract_is_f16 != 0);
}

// Starts the next pass on `full` ahead of the call that will ask for it, see start_pass. Returns 1 if it did.
int tf_wav2vec2_start(void* handle, uintptr_t full, int B, int L_in, uintptr_t stream) {
    if (!handle || !full) return 0;
    auto* eng = static_cast<W2VCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, 0)
    tfcuda::DeviceSpanT<float> values;
    if (B <= 0 || L_in <= 0 || !eng->ev_caller || !eng->ev_done ||
        !tfcuda::make_device_span_t(full, (size_t)B * L_in, stream, eng->ctx.device_id, values, g_last_error))
        return 0;
    return eng->start_pass(values.data, B, L_in, reinterpret_cast<cudaStream_t>(stream)) ? 1 : 0;
}

// The same from B waves of L_in samples in host memory. Returns 1 if it started the pass, with the mean and the divisor
// of every wave for tf_wav2vec2_scale. Without `normalise` the pass has the samples as they are.
int tf_wav2vec2_start_waves_ex(void* handle, const float* const* rows, int B, int L_in, int normalise, float* means, float* divisors, uintptr_t stream) {
    if (!handle || !rows || !means || !divisors || B <= 0 || L_in <= 0) return 0;
    auto* eng = static_cast<W2VCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, 0)
    if (!eng->ev_caller || !eng->ev_done) return 0;
    return eng->start_waves(rows, B, L_in, normalise != 0, means, divisors, reinterpret_cast<cudaStream_t>(stream)) ? 1 : 0;
}

// Legacy 7-argument ABI entry point (always normalises). Kept for mixed-version ABI safety.
int tf_wav2vec2_start_waves(void* handle, const float* const* rows, int B, int L_in, float* means, float* divisors, uintptr_t stream) {
    return tf_wav2vec2_start_waves_ex(handle, rows, B, L_in, 1, means, divisors, stream);
}

int tf_wav2vec2_forward_device_io(
    void* handle, uintptr_t wav, const int32_t* valid_lengths,
    int B, int L_in, int want_hidden, int use_cuda_graph,
    int in_is_f16, int out_is_f16,
    uintptr_t out_ptr, uintptr_t out_extract_ptr, uintptr_t stream, int* out_T, double* out_ms) {
    return tf_wav2vec2_forward_device_full(
        handle, wav, 0, valid_lengths, B, L_in, want_hidden, use_cuda_graph,
        in_is_f16, out_is_f16, 0, out_ptr, out_extract_ptr, stream, out_T, out_ms);
}

int tf_wav2vec2_forward_device_ex(
    void* handle, uintptr_t wav, const int32_t* valid_lengths,
    int B, int L_in, int want_hidden, int use_cuda_graph,
    uintptr_t out_ptr, uintptr_t out_extract_ptr, uintptr_t stream, int* out_T, double* out_ms) {
    return tf_wav2vec2_forward_device_io(
        handle, wav, valid_lengths, B, L_in, want_hidden, use_cuda_graph,
        0, 0, out_ptr, out_extract_ptr, stream, out_T, out_ms);
}

int tf_wav2vec2_forward_device(
    void* handle, uintptr_t wav, int B, int L_in, int want_hidden, int use_cuda_graph,
    uintptr_t out_ptr, uintptr_t stream, int* out_T, double* out_ms) {
    return tf_wav2vec2_forward_device_ex(
        handle, wav, nullptr, B, L_in, want_hidden, use_cuda_graph, out_ptr, 0, stream, out_T, out_ms);
}

} // extern "C"
