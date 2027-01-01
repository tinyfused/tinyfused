// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon LoudKit & Chatterbox C-ABI Engine (ObjC++)
// Zero PyTorch / MLX / ONNX Runtime / CoreML dependencies at inference time —
// macOS Metal.framework + Foundation.framework + MetalPerformanceShaders.framework ONLY.
//
// Unified engine supporting all 4 checkpoint variants:
//   - loudreader/loudr-1 (16L GQA4, I=2100->2112, single, K=2 flow)
//   - loudreader/loudr-1-turbo (16L + head2 + fuse MLP, fusion_mtp2, K=1 flow)
//   - ResembleAI/chatterbox English & Multilingual (30L MHA16, I=4096, B=2 CFG, K=10 flow)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#import "tf_metal_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// C-ABI config struct shared with Python ctypes bindings
struct LkModelConfig {
    int32_t t3_n_layers;
    int32_t t3_hidden;
    int32_t t3_n_heads;
    int32_t t3_n_kv_heads;
    int32_t t3_head_dim;
    int32_t t3_inter_orig;
    int32_t t3_inter_pad;
    int32_t t3_text_vocab;
    int32_t t3_speech_vocab;
    int32_t t3_start_speech;
    int32_t t3_stop_speech;
    int32_t t3_cfg_batch;
    int32_t decode_mode;      // 0 = single, 1 = fusion_mtp2
    int32_t flow_guidance;    // 0 = single_path, 1 = cfg_dual_path
    float flow_guidance_rate;
    int32_t euler_steps;
    int32_t flow_est_n_mid;
    int32_t static_length;
    int32_t static_prompt_tokens;
    int32_t pad_token_id;
    int32_t sample_rate;
    int32_t t3_has_q8;
};

namespace {

static thread_local std::string g_last_error;

static uint64_t fnv1a_64_bytes(const void* data, size_t len, uint64_t h = 14695981039346656037ULL) {
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_64_str(const std::string& s) {
    return fnv1a_64_bytes(s.data(), s.size());
}

// Mirror structs matching tf_metal_common.metal, tf_metal_conv1d.metal, tf_loudkit.metal
struct GemmParams { int M, N, K; float scale; };
struct NormParams { int M, D; float eps; };
struct StridedConvParams { int T_in, T_out, C_in, C_out, K_sz, stride, pad, dilation; };
struct Col2ImParams { int T_in, T_out_raw, T_out_final, C_out, K_sz, stride, pad, reflect_left_1, add_src; };

struct LkPhiloxParams { uint32_t seed_lo, seed_hi, stream; int rows, cols, transposed; };
struct LkRmsNormParams { int M, D; float eps; int out_f32; };
struct LkT3PrefillRopeParams { int B, S, pos0, n_heads, n_kv_heads, head_dim, max_len; };
struct LkT3DecEmbParams { int D, B, tok0, tok1, speech_pos; };
struct LkMtp2PrepParams { int D, tok_a, tok_b, pair_pos, mode; };
struct LkT3GemvParams { int N, K, B, flags, quant_mode, n_esc; float eps; int pad0; };
struct LkT3DecAttnParams { int B, pos, n_heads, n_kv_heads, head_dim, max_len; };
struct LkFlowEmbParams { int T, D; };
struct LkLnScaleParams { int M, D; float eps, scale; };
struct LkEstConcatInParams { int T, is_uncond; };
struct LkEstLnMishParams { int T, D, add_t, write_f16; float eps; };
struct LkEulerParams { int N; float dt, w_cond, w_uncond; };
struct LkNsfParams { int T_frames, upsample; float inv_sr; uint32_t seed_lo, seed_hi, noise_stream; };
struct LkStft16Params { int N_wav, n_frames; };
struct LkSnakeParams { int T, C; };
struct LkConvParams { int T, C_in, C_out, K, dilation, stride, pad, skip, add, end; float slope; int groups = 0, plane = 0, zeros = 0; };
enum { LK_END_STORE = 0, LK_END_SNAKE = 1, LK_END_MEAN = 2, LK_END_ACT = 3 };
struct HiftUpParams { int T_out, C_in, C_out, taps, stride, pad, reflect; };

// Exact FP64 Philox-4x32-10 & LR-SAMPLER-v1 (matches loudkit/rng.py & sampler.py bit-for-bit!)
static inline void philox_4x32_10_cpu(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1, uint32_t out[4])
{
    constexpr uint64_t M0 = 0xD2511F53ULL;
    constexpr uint64_t M1 = 0xCD9E8D57ULL;
    constexpr uint32_t W0 = 0x9E3779B9U;
    constexpr uint32_t W1 = 0xBB67AE85U;
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = (uint64_t)c0 * M0;
        uint64_t p1 = (uint64_t)c2 * M1;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static int lr_sampler_step_fp64(
    const float* logits,
    int vocab_size,
    uint64_t seed,
    int step,
    const uint8_t* seen,
    const int32_t* silence_ids,
    int n_silence,
    double temperature,
    double rep_penalty,
    double min_p,
    int stop_token,
    int eos_floor,
    int observe_eos,
    int* inout_peak_at,
    double* inout_peak_prob,
    std::vector<double>& s_buf,
    std::vector<uint8_t>& keep_buf)
{
    s_buf.resize((size_t)vocab_size);
    keep_buf.resize((size_t)vocab_size);

    const double inv_t = 1.0 / temperature;
    double s_max = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab_size; ++i) {
        double z = (double)logits[i];
        if (rep_penalty != 1.0 && seen && seen[i]) {
            z = (z > 0.0) ? (z / rep_penalty) : (z * rep_penalty);
        }
        double s = z * inv_t;
        s_buf[(size_t)i] = s;
        if (s > s_max) s_max = s;
    }

    if (min_p > 0.0) {
        const double thresh = s_max + std::log(min_p);
        for (int i = 0; i < vocab_size; ++i) {
            keep_buf[(size_t)i] = (s_buf[(size_t)i] >= thresh) ? 1 : 0;
        }
    } else {
        std::memset(keep_buf.data(), 1, (size_t)vocab_size);
    }

    if (silence_ids && n_silence > 0) {
        for (int k = 0; k < n_silence; ++k) {
            int sid = silence_ids[k];
            if (sid >= 0 && sid < vocab_size) {
                keep_buf[(size_t)sid] = 1;
            }
        }
    }

    if (observe_eos && stop_token >= 0 && stop_token < vocab_size && step > eos_floor) {
        // Exact ascending index accumulation matching loudkit/sampler.py!
        double total = 0.0;
        for (int i = 0; i < vocab_size; ++i) {
            if (keep_buf[(size_t)i]) {
                total += std::exp(s_buf[(size_t)i] - s_max);
            }
        }
        if (total > 0.0) {
            double w_stop = std::exp(s_buf[(size_t)stop_token] - s_max);
            double prob = w_stop / total;
            if (inout_peak_prob && inout_peak_at && prob > *inout_peak_prob) {
                *inout_peak_prob = prob;
                *inout_peak_at = step;
            }
        }
    }

    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
    const uint32_t k1 = (uint32_t)(seed >> 32);
    const uint32_t step_u = (uint32_t)step;
    const int n_quads = (vocab_size + 3) >> 2;

    double best_g = -std::numeric_limits<double>::infinity();
    int best_idx = 0;
    uint32_t bits[4];

    for (int q = 0; q < n_quads; ++q) {
        int i0 = q << 2;
        bool any_keep = (keep_buf[(size_t)i0] != 0)
            || (i0 + 1 < vocab_size && keep_buf[(size_t)(i0 + 1)] != 0)
            || (i0 + 2 < vocab_size && keep_buf[(size_t)(i0 + 2)] != 0)
            || (i0 + 3 < vocab_size && keep_buf[(size_t)(i0 + 3)] != 0);
        if (!any_keep) continue;

        philox_4x32_10_cpu((uint32_t)q, step_u, 0u, 0u, k0, k1, bits);
        for (int lane = 0; lane < 4; ++lane) {
            int idx = i0 + lane;
            if (idx >= vocab_size || !keep_buf[(size_t)idx]) continue;
            double u = ((double)bits[lane] + 0.5) / 4294967296.0;
            double g = s_buf[(size_t)idx] + (-std::log(-std::log(u)));
            if (g > best_g) { // Strict > breaks ties to lowest index!
                best_g = g;
                best_idx = idx;
            }
        }
    }
    return best_idx;
}

static inline float fp16_to_f32_cpu(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static inline float cpu_mish(float x) {
    float sp = (x > 20.0f) ? x : ((x < -20.0f) ? std::exp(x) : std::log(1.0f + std::exp(x)));
    return x * std::tanh(sp);
}

static inline float cpu_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// Weight offset structs
struct T3MatOff {
    NSUInteger f16 = 0, q8 = 0, q8_s = 0;
    int N = 0, K = 0;
    int bf12_idx = -1;
};

struct T3LayerOff {
    NSUInteger ln1_w = 0, ln2_w = 0;
    T3MatOff qkv, o, gate_up, down;
};

struct ConformerBlockOff {
    NSUInteger ln_mha_w, ln_mha_b, qkv_w, qkv_b, pos_w, out_w, out_b;
    NSUInteger ln_ff_w, ln_ff_b, ff1_w, ff1_b, ff2_w, ff2_b;
};

struct EstTfBlockOff {
    NSUInteger ln1_w, ln1_b, qkv_w, out_w, out_b;
    NSUInteger ln3_w, ln3_b, ff0_w, ff0_b, ff2_w, ff2_b;
};

struct EstStageOff {
    int c_in = 256;
    bool has_tail = false;
    NSUInteger r_mlp_w, r_mlp_b;
    NSUInteger r_b1_w, r_b1_b, r_b1_ln_w, r_b1_ln_b;
    NSUInteger r_b2_w, r_b2_b, r_b2_ln_w, r_b2_ln_b;
    NSUInteger r_res_w, r_res_b;
    EstTfBlockOff tf[4];
    NSUInteger tail_w, tail_b;
};

struct HiftUp {
    int C_in, C_out, K, stride, pad;
    int taps() const { return (K + stride - 1) / stride; } // input rows per output row
};
static constexpr HiftUp kHiftUps[3] = { { 512, 256, 16, 8, 4 }, { 256, 128, 11, 5, 3 }, { 128, 64, 7, 3, 2 } };

struct HiftDown { int K, stride, pad; };
static constexpr HiftDown kHiftDowns[3] = { { 30, 15, 7 }, { 6, 3, 1 }, { 1, 1, 0 } };

struct HiftResBlockOff {
    int C = 0, K = 0;
    NSUInteger a1[3], c1_w[3], c1_b[3];
    NSUInteger a2[3], c2_w[3], c2_b[3];
};

// The ResBlocks with K = 7 and 11 use lk_hift_toom.
static bool uses_toom(int K) { return K >= 7; }

struct CondCacheEntry {
    uint64_t key;
    std::vector<float> cond; // [34 * 1024]
};

struct LoudkitEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;

    ~LoudkitEngine() { m4.destroy(); }
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    mutable std::string missing_key;

    // Separate serial mutexes for Stage 1 (T3) vs Stage 2+3 (Render) so Engine.stream()
    // can safely pipeline T3 + Render concurrently across threads!
    std::mutex t3_mutex;
    std::mutex render_mutex;
    id<MTLCommandQueue> t3_queue = nil;
    id<MTLCommandQueue> render_queue = nil;

    LkModelConfig cfg {};
    float t3_rms_eps = 1e-5f;

    // Stage 1 offsets
    NSUInteger t3_rope_inv_freq = 0;
    NSUInteger t3_cond_spkr_w = 0, t3_cond_spkr_b = 0, t3_cond_emo_w = 0;
    NSUInteger t3_cond_perc_q = 0, t3_cond_ln_w = 0, t3_cond_ln_b = 0;
    NSUInteger t3_cond_q_w = 0, t3_cond_q_b = 0, t3_cond_k_w = 0, t3_cond_k_b = 0;
    NSUInteger t3_cond_v_w = 0, t3_cond_v_b = 0, t3_cond_o_w = 0, t3_cond_o_b = 0;
    NSUInteger t3_text_emb = 0, t3_text_pos_emb = 0, t3_speech_emb = 0, t3_speech_pos_emb = 0;
    std::vector<T3LayerOff> t3_layers;
    NSUInteger t3_norm_w = 0;
    T3MatOff t3_speech_head;
    T3MatOff t3_head2;
    NSUInteger t3_fuse0_w = 0, t3_fuse0_b = 0, t3_fuse2_w = 0, t3_fuse2_b = 0;

    // Rounded BF12 weights of the T3 decoder: packed by the first call that asks for bf12, held until destroy.
    // TF_METAL_DISABLE_BF12=1, read at create, runs such a call in FP16.
    tfmetal::Bf12Pool bf12_pool;
    std::vector<tfmetal::Bf12Spec> bf12_specs;
    bool bf12_disabled = false;

    // Stage 1 LRU-8 voice conditioning cache
    std::list<CondCacheEntry> cond_lru;

    // Stage 2a offsets
    NSUInteger flow_input_emb = 0, flow_spk_w = 0, flow_spk_b = 0;
    NSUInteger flow_enc_embed_w = 0, flow_enc_embed_b = 0, flow_enc_embed_ln_w = 0, flow_enc_embed_ln_b = 0;
    NSUInteger flow_enc_pre_c1_w = 0, flow_enc_pre_c1_b = 0, flow_enc_pre_c2_w = 0, flow_enc_pre_c2_b = 0;
    ConformerBlockOff flow_enc_blocks[6];
    NSUInteger flow_enc_up_conv_w = 0, flow_enc_up_conv_b = 0;
    NSUInteger flow_enc_up_embed_w = 0, flow_enc_up_embed_b = 0, flow_enc_up_embed_ln_w = 0, flow_enc_up_embed_ln_b = 0;
    ConformerBlockOff flow_enc_up_blocks[4];
    NSUInteger flow_enc_after_ln_w = 0, flow_enc_after_ln_b = 0;
    NSUInteger flow_enc_proj_w = 0, flow_enc_proj_b = 0;

    // Stage 2b offsets
    NSUInteger est_t_l1_w = 0, est_t_l1_b = 0, est_t_l2_w = 0, est_t_l2_b = 0;
    EstStageOff est_down0;
    std::vector<EstStageOff> est_mids;
    EstStageOff est_up0;
    NSUInteger est_fin_conv_w = 0, est_fin_conv_b = 0, est_fin_ln_w = 0, est_fin_ln_b = 0;
    NSUInteger est_fin_proj_w = 0, est_fin_proj_b = 0;

    // Stage 3 offsets
    NSUInteger voc_f0_w[5] = {0}, voc_f0_b[5] = {0};
    NSUInteger voc_f0_cls_w = 0, voc_f0_cls_b = 0;
    NSUInteger voc_ms_w = 0, voc_ms_b = 0;
    NSUInteger voc_conv_pre_w = 0, voc_conv_pre_b = 0;
    NSUInteger voc_up_w[3] = {0}, voc_up_b[3] = {0};
    NSUInteger voc_sd_w[3] = {0}, voc_sd_b[3] = {0};
    HiftResBlockOff voc_srb[3];
    HiftResBlockOff voc_rb[9];
    NSUInteger voc_conv_post_w = 0, voc_conv_post_b = 0;

    // Pipelines
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    id<MTLComputePipelineState> pso_philox_gauss = nil;

    // Shared FP16 GEMM pipelines (from tf_metal_common.metal)
    id<MTLComputePipelineState> pso_gemm_f16_32x64_store_nb = nil;
    id<MTLComputePipelineState> pso_gemm_f16_32x64_res_nb = nil;
    id<MTLComputePipelineState> pso_gemm_f16_32x64_f32_nb = nil;
    id<MTLComputePipelineState> pso_gemm_glu_f16_32x64 = nil;   // EPI_SWIGLU, no bias
    id<MTLComputePipelineState> pso_ln_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_cast_f32_to_f16 = nil;

    // Shared FP16 Conv1d (from tf_metal_conv1d.metal)

    // T3 pipelines (0-SRAM direct L1-cached decode GEMVs!)
    id<MTLComputePipelineState> pso_t3_rmsnorm = nil;
    id<MTLComputePipelineState> pso_t3_prefill_rope = nil;
    id<MTLComputePipelineState> pso_t3_prefill_attn = nil;
    id<MTLComputePipelineState> pso_t3_dec_embed = nil;
    id<MTLComputePipelineState> pso_t3_mtp2_prep = nil;
    id<MTLComputePipelineState> pso_t3_gemv_2r = nil;
    id<MTLComputePipelineState> pso_t3_gemv_4r = nil;
    id<MTLComputePipelineState> pso_t3_gemv_bf12_2r = nil;
    id<MTLComputePipelineState> pso_t3_gemv_bf12_4r = nil;
    id<MTLComputePipelineState> pso_t3_swiglu = nil;
    id<MTLComputePipelineState> pso_t3_swiglu_bf12 = nil;
    id<MTLComputePipelineState> pso_t3_dec_rope = nil;
    id<MTLComputePipelineState> pso_t3_dec_attn = nil;

    // Pure FP32 GEMM & Conv1d pipelines (Stage 2a & Stage 3)

    // Stage 2a / 2b pipelines
    id<MTLComputePipelineState> pso_flow_tok_emb = nil;
    id<MTLComputePipelineState> pso_ln_scale_f32 = nil;
    id<MTLComputePipelineState> pso_rel_pos_emb = nil;
    id<MTLComputePipelineState> pso_relpos_attention = nil;
    id<MTLComputePipelineState> pso_up2_f32 = nil;
    id<MTLComputePipelineState> pso_est_concat_in = nil;
    id<MTLComputePipelineState> pso_est_ln_mish = nil;
    id<MTLComputePipelineState> pso_est_concat_skip = nil;
    id<MTLComputePipelineState> pso_est_attention = nil;
    id<MTLComputePipelineState> pso_est_euler = nil;

    // Stage 3 pipelines
    id<MTLComputePipelineState> pso_f0_head = nil;
    id<MTLComputePipelineState> pso_nsf_bases = nil;
    id<MTLComputePipelineState> pso_nsf_source = nil;
    id<MTLComputePipelineState> pso_stft16 = nil;
    id<MTLComputePipelineState> pso_istft16_frames = nil;
    id<MTLComputePipelineState> pso_istft16_ola = nil;
    id<MTLComputePipelineState> pso_snake_f32 = nil;
    id<MTLComputePipelineState> pso_copy_f32 = nil;
    id<MTLComputePipelineState> pso_conv_elu = nil;
    id<MTLComputePipelineState> pso_conv_lrelu = nil;
    id<MTLComputePipelineState> pso_conv_linear = nil;
    id<MTLComputePipelineState> pso_conv_silu = nil;
    id<MTLComputePipelineState> pso_conv_f16_gelu = nil;
    id<MTLComputePipelineState> pso_conv_f16_to_f32 = nil;
    id<MTLComputePipelineState> pso_qkv_f16 = nil;
    id<MTLComputePipelineState> pso_qkv_f32 = nil;
    id<MTLComputePipelineState> pso_pos_f32 = nil;
    id<MTLComputePipelineState> pso_hift_residual = nil;
    id<MTLComputePipelineState> pso_hift_toom_input = nil;
    id<MTLComputePipelineState> pso_hift_toom[2] = {nil}; // 2 and 3 blocks of rows
    id<MTLComputePipelineState> pso_hift_up = nil;

    // Stage 1 (T3) GPU workspace
    static constexpr int kT3MaxSeq = 1024;
    int t3_cap_s = 0;
    int t3_cur_b = 1;
    int t3_cur_pos = 0;
    int t3_cur_prefix = 0;
    id<MTLBuffer> b_t3_x = nil;          // Shared [2 * kT3MaxSeq, D] f32
    id<MTLBuffer> b_t3_h16 = nil;        // Private [2 * kT3MaxSeq, D] f16
    id<MTLBuffer> b_t3_qkv16 = nil;      // Private [2 * kT3MaxSeq, 3*D] f16
    id<MTLBuffer> b_t3_Q16 = nil;        // Private [2, 16, kT3MaxSeq, 64] f16
    id<MTLBuffer> b_t3_ctx16 = nil;      // Private [2 * kT3MaxSeq, D] f16
    id<MTLBuffer> b_t3_mlp16 = nil;      // Private [2 * kT3MaxSeq, inter_pad] f16
    id<MTLBuffer> b_t3_dec_x = nil;      // Private [2, D] f32
    id<MTLBuffer> b_t3_dec_hnorm = nil;  // Private [2, D] f32
    id<MTLBuffer> b_t3_dec_qkv = nil;    // Private [2, 3*D] f32
    id<MTLBuffer> b_t3_dec_ctx = nil;    // Private [2, D] f32
    id<MTLBuffer> b_t3_dec_mlp = nil;    // Private [2, inter_pad] f32
    id<MTLBuffer> b_t3_mtp2_cat = nil;   // Private [2*D] f32
    id<MTLBuffer> b_t3_mtp2_mid = nil;   // Private [D] f32
    id<MTLBuffer> b_t3_logits = nil;     // Shared [2, speech_vocab] f32
    id<MTLBuffer> b_t3_dummy = nil;      // Private [256]
    id<MTLBuffer> b_zeros = nil;         // Private [1536] f32, for products without a bias (Metal clears new buffers)
    std::vector<id<MTLBuffer>> b_t3_K;   // [n_layers] Private [2, n_kv, kT3MaxSeq, 64] f16
    std::vector<id<MTLBuffer>> b_t3_V;

    // Perceiver scratch buffers (used on cold voice cache miss)
    id<MTLBuffer> b_perc_a = nil;        // Shared [256, 1024] f32
    id<MTLBuffer> b_perc_q = nil;        // Shared [32, 1024] f32
    id<MTLBuffer> b_perc_k = nil;        // Shared [256, 1024] f32
    id<MTLBuffer> b_perc_v = nil;        // Shared [256, 1024] f32
    id<MTLBuffer> b_perc_ctx = nil;      // Shared [32, 1024] f32
    id<MTLBuffer> b_perc_out = nil;      // Shared [32, 1024] f32

    // Stage 2 (Flow) GPU workspace (dynamically sized to cap_t_mel)
    int cap_t_mel = 0;
    static constexpr NSUInteger kCausalStart = 8 * 512 * 4; // zeros before row 0 of b_flow_enc_b, b_est_in16 and b_est_h16
    id<MTLBuffer> b_flow_toks = nil;     // Shared [cap_t_mel/2] int32
    id<MTLBuffer> b_flow_enc_a = nil;    // Private [cap_t_mel, 512] f32
    id<MTLBuffer> b_flow_enc_b = nil;    // Private [cap_t_mel, 512] f32
    id<MTLBuffer> b_flow_enc_c = nil;    // Private [cap_t_mel, 512] f32
    id<MTLBuffer> b_flow_pos = nil;      // Private [2*cap_t_mel, 512] f32
    id<MTLBuffer> b_flow_P = nil;        // Private [2*cap_t_mel, 512] f32
    id<MTLBuffer> b_flow_qkv = nil;      // Private [cap_t_mel, 1536] f32
    id<MTLBuffer> b_flow_ff = nil;       // Private [cap_t_mel, 2048] f32
    id<MTLBuffer> b_flow_mu = nil;       // Shared [cap_t_mel, 80] f32
    id<MTLBuffer> b_flow_cond = nil;     // Shared [cap_t_mel, 80] f32
    id<MTLBuffer> b_flow_spk = nil;      // Shared [80] f32
    id<MTLBuffer> b_flow_x = nil;        // Shared [cap_t_mel, 80] f32
    id<MTLBuffer> b_flow_v_cond = nil;   // Private [cap_t_mel, 80] f32
    id<MTLBuffer> b_flow_v_uncond = nil; // Private [cap_t_mel, 80] f32
    id<MTLBuffer> b_est_tproj = nil;     // Shared [16, 256] f32 (precomputed per-stage time projections!)
    id<MTLBuffer> b_est_in16 = nil;      // Private [cap_t_mel, 512] f16
    id<MTLBuffer> b_est_x = nil;         // Private [cap_t_mel, 256] f32
    id<MTLBuffer> b_est_skip = nil;      // Private [cap_t_mel, 256] f32
    id<MTLBuffer> b_est_h16 = nil;       // Private [cap_t_mel, 256] f16
    id<MTLBuffer> b_est_qkv16 = nil;     // Private [cap_t_mel, 1536] f16
    id<MTLBuffer> b_est_ctx16 = nil;     // Private [cap_t_mel, 512] f16
    id<MTLBuffer> b_est_ff16 = nil;      // Private [cap_t_mel, 1024] f16

    // Stage 3 (HiFT Vocoder) GPU workspace (dynamically sized to cap_voc_frames)
    int cap_voc_frames = 0;
    static constexpr int kVocZeroRows = 64;                           // LK_ZERO_ROWS
    static constexpr NSUInteger kVocActStart = kVocZeroRows * 256 * 4; // zeros before row 0 of an activation
    static constexpr NSUInteger kVocMelStart = kVocZeroRows * 80 * 4;  // the same for the mel
    static constexpr NSUInteger kVocStftStart = kVocZeroRows * 18 * 4; // the same for the STFT
    id<MTLBuffer> b_voc_mel = nil;       // Shared [T, 80] f32, from kVocMelStart
    id<MTLBuffer> b_voc_f0 = nil;        // Private [T] f32
    id<MTLBuffer> b_voc_fbase = nil;     // Private [9, T] f32
    id<MTLBuffer> b_voc_phase = nil;     // Shared [9] f32
    id<MTLBuffer> b_voc_source = nil;    // Private [T * 480] f32
    id<MTLBuffer> b_voc_stft = nil;      // Private [T * 120 + 1, 18] f32, from kVocStftStart
    id<MTLBuffer> b_voc_x = nil;         // Private [T*120 + 1, 64] / [T*40, 128] / [T*8, 256] / [T, 512]
    id<MTLBuffer> b_voc_tap = nil;       // Private same max size
    id<MTLBuffer> b_voc_act[2] = {nil};  // Private same max size (activations, from kVocActStart)
    id<MTLBuffer> b_voc_points = nil;    // Private [7, plane, C] (lk_hift_toom_input)
    id<MTLBuffer> b_voc_rb_cur = nil;    // Private same max size
    id<MTLBuffer> b_voc_rb_acc = nil;    // Private same max size (MRF accumulator)
    id<MTLBuffer> b_voc_post = nil;      // Private [T*120 + 1, 20] f32
    id<MTLBuffer> b_voc_iframes = nil;   // Private [T*120 + 1, 16] f32
    id<MTLBuffer> b_voc_wav = nil;       // Shared [T * 480] f32

    // Reusable CPU buffers for LR-SAMPLER-v1
    std::vector<double> sampler_s_buf;
    std::vector<uint8_t> sampler_keep_buf;

    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    T3MatOff load_t3_mat(const std::string& pfx, int N, int K) {
        T3MatOff m;
        m.f16 = off(pfx + ".f16");
        m.q8 = off_opt(pfx + ".q8");
        m.q8_s = off_opt(pfx + ".q8_s");
        m.N = N;
        m.K = K;
        m.bf12_idx = (int)bf12_specs.size();
        bf12_specs.push_back({ m.f16, N, K });
        return m;
    }

    // The caller holds t3_mutex. Never decodes a part of the matrices in FP16 under the name bf12.
    bool ensure_bf12(int quant_mode) {
        if (quant_mode != 1 || bf12_disabled || bf12_pool.ready) return true;
        bool ok = tfmetal::pack_bf12_pool(
            ctx, pso_pack_bf12, weights.buf, bf12_specs, tfmetal::Bf12Policy::Rounded, bf12_pool);
        if (!ok) g_last_error = "No memory for the BF12 weights";
        for (size_t i = 0; ok && i < bf12_specs.size(); ++i) {
            ok = bf12_pool.mats[i].valid;
            if (ok) continue;
            g_last_error = "BF12 cannot hold decoder matrix " + std::to_string(i) + " ("
                + std::to_string(bf12_specs[i].N) + "x" + std::to_string(bf12_specs[i].K)
                + "): more than 4096 weights of 2.0 or above, a width that is no multiple of 8, or "
                "TF_METAL_DISABLE_BF12=1 set after the engine was created. Use fp16.";
        }
        if (ok) return true;
        tfmetal::destroy_bf12_pool(bf12_pool);
        return false;
    }

    // These three are false, with the reason in err, when one of the buffers could not be made.
    bool ensure_t3_buffers(std::string& err) {
        if (b_t3_x) return true;
        id<MTLDevice> dev = ctx.device;
        tfmetal::Room room;
        auto mkP = [&](size_t bytes) {
            return room.kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModePrivate]);
        };
        auto mkS = [&](size_t bytes) {
            return room.kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared]);
        };
        const int D = cfg.t3_hidden;
        const int I = cfg.t3_inter_pad;
        const int max_b = std::max(cfg.t3_cfg_batch, 2);
        const int qkv_d = (cfg.t3_n_heads + 2 * cfg.t3_n_kv_heads) * cfg.t3_head_dim;

        b_t3_x         = mkS((size_t)max_b * kT3MaxSeq * D * 4);
        b_t3_h16       = mkP((size_t)max_b * kT3MaxSeq * D * 2);
        b_t3_qkv16     = mkP((size_t)max_b * kT3MaxSeq * qkv_d * 2);
        b_t3_Q16       = mkP((size_t)max_b * cfg.t3_n_heads * kT3MaxSeq * 64 * 2);
        b_t3_ctx16     = mkP((size_t)max_b * kT3MaxSeq * D * 2);
        b_t3_mlp16     = mkP((size_t)max_b * kT3MaxSeq * I * 2);
        b_t3_dec_x     = mkP((size_t)max_b * D * 4);
        b_t3_dec_hnorm = mkP((size_t)max_b * D * 4);
        b_t3_dec_qkv   = mkP((size_t)max_b * qkv_d * 4);
        b_t3_dec_ctx   = mkP((size_t)max_b * D * 4);
        b_t3_dec_mlp   = mkP((size_t)max_b * I * 4);
        b_t3_mtp2_cat  = mkP((size_t)2 * D * 4);
        b_t3_mtp2_mid  = mkP((size_t)D * 4);
        b_t3_logits    = mkS((size_t)max_b * cfg.t3_speech_vocab * 4);
        b_t3_dummy     = mkP(256);
        b_zeros        = mkP(1536 * 4);

        b_t3_K.resize((size_t)cfg.t3_n_layers);
        b_t3_V.resize((size_t)cfg.t3_n_layers);
        size_t kv_bytes = (size_t)max_b * cfg.t3_n_kv_heads * kT3MaxSeq * 64 * 2;
        for (int l = 0; l < cfg.t3_n_layers; ++l) {
            b_t3_K[(size_t)l] = mkP(kv_bytes);
            b_t3_V[(size_t)l] = mkP(kv_bytes);
        }

        b_perc_a   = mkS((size_t)256 * D * 4);
        b_perc_q   = mkS((size_t)32 * D * 4);
        b_perc_k   = mkS((size_t)256 * D * 4);
        b_perc_v   = mkS((size_t)256 * D * 4);
        b_perc_ctx = mkS((size_t)48 * D * 4); // a tile of lk_conv reads whole tiles of rows
        b_perc_out = mkS((size_t)32 * D * 4);
        return room.has_room(err);
    }

    bool ensure_flow_buffers(int t_mel, std::string& err) {
        if (t_mel <= cap_t_mel) return true;
        cap_t_mel = std::max(1024, ((t_mel + 127) / 128) * 128);
        id<MTLDevice> dev = ctx.device;
        tfmetal::Room room;
        auto mkP = [&](size_t bytes) {
            return room.kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModePrivate]);
        };
        auto mkS = [&](size_t bytes) {
            return room.kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared]);
        };
        const size_t T = (size_t)cap_t_mel + 32; // tiles read whole blocks of rows
        b_flow_toks     = mkS((T / 2 + 16) * sizeof(int32_t));
        b_flow_enc_a    = mkP(T * 512 * 4);
        b_flow_enc_b    = mkP(kCausalStart + T * 512 * 4);
        b_flow_enc_c    = mkP(T * 512 * 4);
        b_flow_pos      = mkP(2 * T * 512 * 4); // position_rows(cap_t_mel) + a tile
        b_flow_P        = mkP(2 * T * 512 * 4);
        b_flow_qkv      = mkP(T * 2048 * 4);
        b_flow_ff       = mkP(T * 2048 * 4);
        b_flow_mu       = mkS(T * 80 * 4);
        b_flow_cond     = mkS(T * 80 * 4);
        b_flow_spk      = mkS(80 * 4);
        b_flow_x        = mkS(T * 80 * 4);
        b_flow_v_cond   = mkP(T * 80 * 4);
        b_flow_v_uncond = mkP(T * 80 * 4);
        b_est_tproj     = mkS(64 * 16 * 256 * 4); // up to 64 Euler steps precomputed zero-sync!
        b_est_in16      = mkP(kCausalStart + T * 512 * 2);
        b_est_x         = mkP(T * 256 * 4);
        b_est_skip      = mkP(T * 256 * 4);
        b_est_h16       = mkP(kCausalStart + T * 256 * 2);
        b_est_qkv16     = mkP(T * 1536 * 2);
        b_est_ctx16     = mkP(T * 512 * 2);
        b_est_ff16      = mkP(T * 1024 * 2);
        if (room.has_room(err)) return true;
        drop_flow_buffers();
        return false;
    }

    // The next call makes them again.
    void drop_flow_buffers() {
        cap_t_mel = 0;
        tfmetal::Room::drop({&b_flow_toks, &b_flow_enc_a, &b_flow_enc_b, &b_flow_enc_c, &b_flow_pos, &b_flow_P, &b_flow_qkv,
                             &b_flow_ff, &b_flow_mu, &b_flow_cond, &b_flow_spk, &b_flow_x, &b_flow_v_cond, &b_flow_v_uncond,
                             &b_est_tproj, &b_est_in16, &b_est_x, &b_est_skip, &b_est_h16, &b_est_qkv16, &b_est_ctx16,
                             &b_est_ff16});
    }

    bool ensure_voc_buffers(int frames, std::string& err) {
        if (frames <= cap_voc_frames) return true;
        cap_voc_frames = std::max(512, ((frames + 63) / 64) * 64);
        id<MTLDevice> dev = ctx.device;
        tfmetal::Room room;
        auto mkP = [&](size_t bytes) {
            return room.kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModePrivate]);
        };
        auto mkS = [&](size_t bytes) {
            return room.kept([dev newBufferWithLength:std::max<size_t>(bytes, 256) options:MTLResourceStorageModeShared]);
        };
        const size_t T = (size_t)cap_voc_frames;
        const size_t N_wav = T * 480;
        const size_t N_stft = N_wav / 4 + 1;
        // Max intermediate activation size across stages:
        //   stage 0: T*8 * 256  = 2048*T floats
        //   stage 1: T*40 * 128 = 5120*T floats
        //   stage 2: (T*120+1) * 64 = 7680*T + 64 floats
        const size_t max_act = (N_stft + 16) * 64 * 4;

        b_voc_mel     = mkS(kVocMelStart + (T + kVocZeroRows) * 80 * 4);
        b_voc_f0      = mkP(T * 4);
        b_voc_fbase   = mkP(9 * 4 * T * 4);
        b_voc_phase   = mkS(16 * 4);
        b_voc_source  = mkP(N_wav * 4);
        b_voc_stft    = mkP(kVocStftStart + (N_stft + kVocZeroRows + 24 * 15) * 18 * 4); // a tile reads up to 24 rows, 15 frames apart
        b_voc_x       = mkP(max_act);
        b_voc_tap     = mkP(max_act);
        for (auto& b : b_voc_act) b = mkP(kVocActStart + max_act + (kVocZeroRows + 24) * 256 * 4); // Metal clears new buffers
        b_voc_points  = mkP(7 * (max_act / 4 + (kVocZeroRows + 24) * 256 * 4)); // plane <= T / 4 + 64
        b_voc_rb_cur  = mkP(max_act);
        b_voc_rb_acc  = mkP(max_act);
        b_voc_post    = mkP((N_stft + kVocZeroRows) * 20 * 4);
        b_voc_iframes = mkP(N_stft * 16 * 4);
        b_voc_wav     = mkS(N_wav * 4);
        if (room.has_room(err)) return true;
        drop_voc_buffers();
        return false;
    }

    // The next call makes them again.
    void drop_voc_buffers() {
        cap_voc_frames = 0;
        tfmetal::Room::drop({&b_voc_mel, &b_voc_f0, &b_voc_fbase, &b_voc_phase, &b_voc_source, &b_voc_stft, &b_voc_x,
                             &b_voc_tap, &b_voc_points, &b_voc_rb_cur, &b_voc_rb_acc, &b_voc_post, &b_voc_iframes, &b_voc_wav,
                             &b_voc_act[0], &b_voc_act[1]});
    }

    // ------------------------------------------------------------------
    // Encoding helpers
    // ------------------------------------------------------------------
    void encode_gemm_f16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLComputePipelineState> pso, tfmetal::M4Epi epi,
        id<MTLBuffer> X, NSUInteger x_off,
        id<MTLBuffer> W, NSUInteger w_off,
        id<MTLBuffer> bias, NSUInteger b_off,
        id<MTLBuffer> out, NSUInteger out_off,
        int M, int N, int K, int tile_m, int tile_n, int threads = 128)
    {
        if (m4.ready && M >= 4 &&
            m4.encode(enc, X, x_off, W, w_off, bias, b_off, bias != b_t3_dummy,
                      out, out_off, M, N, K, epi)) return;
        GemmParams gp { M, N, K, 1.0f };
        [enc setComputePipelineState:pso];
        [enc setBuffer:X offset:x_off atIndex:0];
        [enc setBuffer:W offset:w_off atIndex:1];
        [enc setBuffer:bias offset:b_off atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + tile_n - 1) / tile_n),
                                              (NSUInteger)((M + tile_m - 1) / tile_m), 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    // [columns, rows] in tiles of 32 columns, one simdgroup each
    void dispatch_tiles(id<MTLComputeCommandEncoder> enc, int C_out, int rows, int depth = 1) {
        const int tile = tfmetal::float_tile_rows(ctx);
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(C_out + 31) / 32, (NSUInteger)(rows + tile - 1) / tile, (NSUInteger)depth)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // lk_conv with one of the pso_conv_*
    static constexpr NSUInteger kNoBias = NSUIntegerMax;
    void encode_conv(
        id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
        id<MTLBuffer> x, NSUInteger x_off, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out, NSUInteger out_off, const LkConvParams& p)
    {
        [enc setComputePipelineState:pso];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:b_off == kNoBias ? b_zeros : weights.buf offset:b_off == kNoBias ? 0 : b_off atIndex:2];
        [enc setBuffer:out offset:out_off atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        dispatch_tiles(enc, p.C_out, p.T + p.zeros);
    }

    // out[T, C_out] = activation(x[T, C_in] @ w + b), or added to out
    void encode_product(
        id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
        id<MTLBuffer> x, NSUInteger x_off, NSUInteger w_off, NSUInteger b_off, id<MTLBuffer> out, NSUInteger out_off,
        int T, int C_in, int C_out, bool add = false, int zeros = 0)
    {
        LkConvParams p { T, C_in, C_out, 1, 1, 1, 0, 0, add, LK_END_STORE, 0.0f };
        p.zeros = zeros;
        encode_conv(enc, pso, x, x_off, w_off, b_off, out, out_off, p);
    }

    // x is read from kCausalStart, behind rows of zeros
    void encode_causal_conv(
        id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
        id<MTLBuffer> x, NSUInteger w_off, NSUInteger b_off, id<MTLBuffer> out, int T, int C_in, int C_out, int K, bool add = false)
    {
        encode_conv(enc, pso, x, kCausalStart, w_off, b_off, out, 0, { T, C_in, C_out, K, 1, 1, K - 1, 0, add, LK_END_STORE, 0.0f });
    }

    void encode_t3_gemv(
        id<MTLComputeCommandEncoder> enc,
        const T3MatOff& mat,
        id<MTLBuffer> x_in,
        NSUInteger ln_w_off,
        NSUInteger bias_off,
        id<MTLBuffer> out,
        int B, int flags, int quant_mode)
    {
        (void)ln_w_off;
        const bool use_bf12 = (quant_mode == 1) && bf12_pool.ready;
        const bool use_q8 = (quant_mode == 2) && (mat.q8 != 0 && mat.q8_s != 0);
        const bool use_2r = (mat.N <= 2112);
        const int rows_per_tg = use_2r ? 8 : 16;

        if (use_bf12) {
            const auto& bm = bf12_pool.mats[(size_t)mat.bf12_idx];
            LkT3GemvParams gp { mat.N, mat.K, B, flags, 0, bm.n_esc, t3_rms_eps, 0 };
            [enc setComputePipelineState:(use_2r ? pso_t3_gemv_bf12_2r : pso_t3_gemv_bf12_4r)];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm.hi8_off atIndex:1];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm.lo4_off atIndex:2];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm.esc_ptr_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm.esc_col_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm.esc_val_off atIndex:5];
            [enc setBuffer:(bias_off ? weights.buf : b_t3_dummy) offset:bias_off atIndex:6];
            [enc setBuffer:b_t3_dummy offset:0 atIndex:7];
            [enc setBuffer:out offset:0 atIndex:8];
            [enc setBytes:&gp length:sizeof(gp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((mat.N + rows_per_tg - 1) / rows_per_tg), (NSUInteger)B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            LkT3GemvParams gp { mat.N, mat.K, B, flags, use_q8 ? 1 : 0, 0, t3_rms_eps, 0 };
            [enc setComputePipelineState:(use_2r ? pso_t3_gemv_2r : pso_t3_gemv_4r)];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:(use_q8 ? mat.q8 : mat.f16) atIndex:1];
            [enc setBuffer:(use_q8 ? weights.buf : b_t3_dummy) offset:(use_q8 ? mat.q8_s : 0) atIndex:2];
            [enc setBuffer:(bias_off ? weights.buf : b_t3_dummy) offset:bias_off atIndex:3];
            [enc setBuffer:b_t3_dummy offset:0 atIndex:4];
            [enc setBuffer:out offset:0 atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((mat.N + rows_per_tg - 1) / rows_per_tg), (NSUInteger)B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_t3_swiglu(
        id<MTLComputeCommandEncoder> enc,
        const T3MatOff& mat,
        NSUInteger ln_w_off,
        id<MTLBuffer> x_in,
        id<MTLBuffer> out,
        int B, int quant_mode)
    {
        (void)ln_w_off;
        const int I = cfg.t3_inter_pad;
        const int D = cfg.t3_hidden;
        const bool use_bf12 = (quant_mode == 1) && bf12_pool.ready;
        const bool use_q8 = (quant_mode == 2) && (mat.q8 != 0 && mat.q8_s != 0);

        if (use_bf12) {
            const auto& bm = bf12_pool.mats[(size_t)mat.bf12_idx];
            LkT3GemvParams gp { I, D, B, 0, 0, bm.n_esc, t3_rms_eps, 0 };
            [enc setComputePipelineState:pso_t3_swiglu_bf12];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:b_t3_dummy offset:0 atIndex:1];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm.hi8_off atIndex:2];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm.lo4_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm.esc_ptr_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm.esc_col_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm.esc_val_off atIndex:6];
            [enc setBuffer:out offset:0 atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 7) / 8), (NSUInteger)B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            LkT3GemvParams gp { I, D, B, 0, use_q8 ? 1 : 0, 0, t3_rms_eps, 0 };
            [enc setComputePipelineState:pso_t3_swiglu];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:b_t3_dummy offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:(use_q8 ? mat.q8 : mat.f16) atIndex:2];
            [enc setBuffer:(use_q8 ? weights.buf : b_t3_dummy) offset:(use_q8 ? mat.q8_s : 0) atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 7) / 8), (NSUInteger)B, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // ------------------------------------------------------------------
    // Stage 1: Perceiver CondEncoder (LRU-8 cached per voice!)
    // ------------------------------------------------------------------
    bool compute_or_get_cond(
        const float* speaker_emb,
        const int32_t* cond_prompt_tokens,
        int n_cond,
        std::vector<float>& out_cond,
        std::string& err)
    {
        if (n_cond <= 0 || n_cond > 256) {
            err = "cond_prompt_tokens length must be in [1, 256]";
            return false;
        }
        uint64_t key = fnv1a_64_bytes(speaker_emb, 256 * sizeof(float));
        key = fnv1a_64_bytes(cond_prompt_tokens, (size_t)n_cond * sizeof(int32_t), key);

        for (auto it = cond_lru.begin(); it != cond_lru.end(); ++it) {
            if (it->key == key) {
                cond_lru.splice(cond_lru.begin(), cond_lru, it);
                out_cond = it->cond;
                return true;
            }
        }

        const int D = cfg.t3_hidden; // 1024
        const uint8_t* wbytes = (const uint8_t*)weights.ptr;
        const float* spkr_w = (const float*)(wbytes + t3_cond_spkr_w);
        const float* spkr_b = (const float*)(wbytes + t3_cond_spkr_b);
        const float* emo_w  = (const float*)(wbytes + t3_cond_emo_w);
        const float* perc_q0 = (const float*)(wbytes + t3_cond_perc_q);
        const uint16_t* speech_emb = (const uint16_t*)(wbytes + t3_speech_emb);
        const uint16_t* speech_pos = (const uint16_t*)(wbytes + t3_speech_pos_emb);

        out_cond.assign((size_t)34 * D, 0.0f);

        // 1. Speaker slot (slot 0): Linear(256 -> 1024)
        for (int o = 0; o < D; ++o) {
            double acc = (double)spkr_b[o];
            const float* wr = spkr_w + (size_t)o * 256;
            for (int i = 0; i < 256; ++i) acc += (double)wr[i] * (double)speaker_emb[i];
            out_cond[(size_t)o] = (float)acc;
        }

        // 2. Prompt embedding [n_cond, 1024] -> b_perc_a
        float* prompt_ptr = (float*)b_perc_a.contents;
        for (int t = 0; t < n_cond; ++t) {
            int tok = cond_prompt_tokens[t];
            if (tok < 0 || tok >= cfg.t3_speech_vocab) {
                err = "cond_prompt_tokens contains out-of-range speech token";
                return false;
            }
            const uint16_t* se = speech_emb + (size_t)tok * D;
            const uint16_t* sp = speech_pos + (size_t)t * D;
            float* dst = prompt_ptr + (size_t)t * D;
            for (int d = 0; d < D; ++d) {
                dst[d] = fp16_to_f32_cpu(se[d]) + fp16_to_f32_cpu(sp[d]);
            }
        }

        // Helper for 1 Perceiver attention pass (x1[32, D], x2[T2, D] -> out[32, D] = x1 + proj_out(attn))
        auto run_perc_pass = [&](const float* x1_host, int T2, bool x2_is_x1, float* dst_host) -> bool {
            std::memcpy(b_perc_out.contents, x1_host, (size_t)32 * D * sizeof(float));
            if (x2_is_x1) {
                std::memcpy(b_perc_a.contents, x1_host, (size_t)32 * D * sizeof(float));
            }
            // GPU: LN(x1)->b_perc_ctx, LN(x2)->b_perc_a, Q=to_q(x1n), K=to_k(x2n), V=to_v(x2n)
            id<MTLCommandBuffer> cb = [t3_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            LkLnScaleParams lp1 { 32, D, 1e-5f, 1.0f };
            [enc setComputePipelineState:pso_ln_scale_f32];
            [enc setBuffer:b_perc_out offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:t3_cond_ln_w atIndex:1];
            [enc setBuffer:weights.buf offset:t3_cond_ln_b atIndex:2];
            [enc setBuffer:b_perc_ctx offset:0 atIndex:3];
            [enc setBytes:&lp1 length:sizeof(lp1) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            LkLnScaleParams lp2 { T2, D, 1e-5f, 1.0f };
            [enc setBuffer:b_perc_a offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:t3_cond_ln_w atIndex:1];
            [enc setBuffer:weights.buf offset:t3_cond_ln_b atIndex:2];
            [enc setBuffer:b_perc_a offset:0 atIndex:3];
            [enc setBytes:&lp2 length:sizeof(lp2) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_product(enc, pso_conv_linear, b_perc_ctx, 0, t3_cond_q_w, t3_cond_q_b, b_perc_q, 0, 32, D, D);
            encode_product(enc, pso_conv_linear, b_perc_a,   0, t3_cond_k_w, t3_cond_k_b, b_perc_k, 0, T2, D, D);
            encode_product(enc, pso_conv_linear, b_perc_a,   0, t3_cond_v_w, t3_cond_v_b, b_perc_v, 0, T2, D, D);
            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, err)) return false;

            // Exact FP32 4-head x 256 non-causal attention (32 x T2: ~0.05 ms!)
            const float* Q = (const float*)b_perc_q.contents;
            const float* K = (const float*)b_perc_k.contents;
            const float* V = (const float*)b_perc_v.contents;
            float* ctx_p   = (float*)b_perc_ctx.contents;
            std::vector<float> scores((size_t)T2);
            constexpr float scale = 1.0f / 16.0f; // 1 / sqrt(256)
            for (int h = 0; h < 4; ++h) {
                int hoff = h * 256;
                for (int i = 0; i < 32; ++i) {
                    const float* qi = Q + (size_t)i * D + hoff;
                    float smax = -1e30f;
                    for (int j = 0; j < T2; ++j) {
                        const float* kj = K + (size_t)j * D + hoff;
                        float dot = 0.0f;
                        for (int d = 0; d < 256; ++d) dot += qi[d] * kj[d];
                        float sc = dot * scale;
                        scores[(size_t)j] = sc;
                        if (sc > smax) smax = sc;
                    }
                    float ssum = 0.0f;
                    for (int j = 0; j < T2; ++j) {
                        scores[(size_t)j] = std::exp(scores[(size_t)j] - smax);
                        ssum += scores[(size_t)j];
                    }
                    float inv_s = 1.0f / ssum;
                    float* oi = ctx_p + (size_t)i * D + hoff;
                    std::memset(oi, 0, 256 * sizeof(float));
                    for (int j = 0; j < T2; ++j) {
                        float wj = scores[(size_t)j] * inv_s;
                        const float* vj = V + (size_t)j * D + hoff;
                        for (int d = 0; d < 256; ++d) oi[d] += wj * vj[d];
                    }
                }
            }

            // GPU: b_perc_out += proj_out(b_perc_ctx)
            id<MTLCommandBuffer> cb2 = [t3_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            encode_product(enc2, pso_conv_linear, b_perc_ctx, 0, t3_cond_o_w, t3_cond_o_b, b_perc_out, 0, 32, D, D, true);
            [enc2 endEncoding];
            [cb2 commit];
            tfmetal::wait_until_done(cb2);
            if (tfmetal::cb_failed(cb2, err)) return false;

            std::memcpy(dst_host, b_perc_out.contents, (size_t)32 * D * sizeof(float));
            return true;
        };

        std::vector<float> r1((size_t)32 * D);
        if (!run_perc_pass(perc_q0, n_cond, false, r1.data())) return false;
        if (!run_perc_pass(r1.data(), 32, true, out_cond.data() + D)) return false;

        // 3. Emotion slot (slot 33): 0.5 * emotion_adv_fc.weight
        float* emo_dst = out_cond.data() + (size_t)33 * D;
        for (int d = 0; d < D; ++d) emo_dst[d] = 0.5f * emo_w[d];

        if (cond_lru.size() >= 8) cond_lru.pop_back();
        cond_lru.push_front({ key, out_cond });
        return true;
    }

    // Helper: compute fusion_mtp2 pair slot on GPU (single pair [tok_a, tok_b] at pair_pos -> dst[D])
    bool compute_mtp2_pair_cpu(int tok_a, int tok_b, int pair_pos, float* dst_d) {
        const int D = cfg.t3_hidden;
        const uint8_t* wbytes = (const uint8_t*)weights.ptr;
        const uint16_t* speech_emb = (const uint16_t*)(wbytes + t3_speech_emb);
        const uint16_t* speech_pos = (const uint16_t*)(wbytes + t3_speech_pos_emb);
        const uint16_t* f0_w = (const uint16_t*)(wbytes + t3_fuse0_w);
        const float* f0_b = (const float*)(wbytes + t3_fuse0_b);
        const uint16_t* f2_w = (const uint16_t*)(wbytes + t3_fuse2_w);
        const float* f2_b = (const float*)(wbytes + t3_fuse2_b);

        std::vector<float> cat((size_t)2 * D);
        std::vector<float> h1((size_t)D);
        const uint16_t* ea = speech_emb + (size_t)tok_a * D;
        const uint16_t* eb = speech_emb + (size_t)tok_b * D;
        const uint16_t* pe = speech_pos + (size_t)pair_pos * D;
        for (int d = 0; d < D; ++d) {
            cat[(size_t)d]     = fp16_to_f32_cpu(ea[d]);
            cat[(size_t)D + d] = fp16_to_f32_cpu(eb[d]);
        }
        for (int o = 0; o < D; ++o) {
            float acc = f0_b[o];
            const uint16_t* wr = f0_w + (size_t)o * (2 * D);
            for (int k = 0; k < 2 * D; ++k) acc += fp16_to_f32_cpu(wr[k]) * cat[(size_t)k];
            h1[(size_t)o] = 0.5f * acc * (1.0f + std::erff(acc * 0.7071067811865475f));
        }
        for (int o = 0; o < D; ++o) {
            float acc = f2_b[o];
            const uint16_t* wr = f2_w + (size_t)o * D;
            for (int k = 0; k < D; ++k) acc += fp16_to_f32_cpu(wr[k]) * h1[(size_t)k];
            dst_d[o] = 0.5f * (cat[(size_t)o] + cat[(size_t)D + o]) + acc + fp16_to_f32_cpu(pe[o]);
        }
        return true;
    }

    // ------------------------------------------------------------------
    // Stage 1: Prefill (populates KV cache 0..S-1, outputs last-slot h_norm & logits!)
    // ------------------------------------------------------------------
    bool run_t3_prefill_internal(
        const int32_t* text_tokens, int n_text,
        const float* speaker_emb,
        const int32_t* cond_prompt_tokens, int n_cond,
        const int32_t* prefix_tokens, int n_prefix,
        int B, int lpc,
        int* out_prefill_len,
        std::string& err,
        bool return_all_speech_logits = false,
        float* all_logits_out = nullptr,
        int speech_start_out_offset = 0)
    {
        if (!ensure_t3_buffers(err)) return false;
        const int D = cfg.t3_hidden;
        const int I = cfg.t3_inter_pad;
        const int qkv_d = (cfg.t3_n_heads + 2 * cfg.t3_n_kv_heads) * cfg.t3_head_dim;

        std::vector<float> cond;
        if (!compute_or_get_cond(speaker_emb, cond_prompt_tokens, n_cond, cond, err)) {
            return false;
        }

        const bool fused = (cfg.decode_mode == 1);
        int eff_prefix = n_prefix;
        if (fused && (eff_prefix & 1)) eff_prefix -= 1;
        const int prefix_slots = fused ? (eff_prefix / 2) : eff_prefix;
        const int n_framed_text = n_text + 2; // START_TEXT(255) + text + STOP_TEXT(0)
        const int S = 34 + n_framed_text + 1 + prefix_slots;
        if (S >= kT3MaxSeq) {
            err = "T3 prefill sequence length exceeds kT3MaxSeq (1024)";
            return false;
        }
        // A shared temp buffer for [n_rows, speech_vocab] f32 logits
        id<MTLBuffer> b_tf_logits = nil;
        if (return_all_speech_logits && all_logits_out) {
            b_tf_logits = [ctx.device newBufferWithLength:(size_t)(S - speech_start_out_offset) * cfg.t3_speech_vocab * 4
                                                  options:MTLResourceStorageModeShared];
            if (!b_tf_logits) {
                err = "No memory for the logits of every speech token";
                return false;
            }
        }

        const uint8_t* wbytes = (const uint8_t*)weights.ptr;
        const uint16_t* text_emb = (const uint16_t*)(wbytes + t3_text_emb);
        const uint16_t* text_pos = (const uint16_t*)(wbytes + t3_text_pos_emb);
        const uint16_t* speech_emb = (const uint16_t*)(wbytes + t3_speech_emb);
        const uint16_t* speech_pos = (const uint16_t*)(wbytes + t3_speech_pos_emb);

        float* x_host = (float*)b_t3_x.contents;
        for (int b = 0; b < B; ++b) {
            float* xb = x_host + (size_t)b * S * D;
            // Slots 0..33: cond
            std::memcpy(xb, cond.data(), (size_t)34 * D * sizeof(float));
            // Slots 34..34+n_framed_text-1: framed text (row 1 zeroed in CFG B=2!)
            for (int t = 0; t < n_framed_text; ++t) {
                float* dst = xb + (size_t)(34 + t) * D;
                if (b == 1) {
                    std::memset(dst, 0, (size_t)D * sizeof(float));
                } else {
                    int tid = (t == 0) ? 255 : ((t == n_framed_text - 1) ? 0 : text_tokens[t - 1]);
                    if (tid < 0 || tid >= cfg.t3_text_vocab) {
                        err = "text_tokens contains out-of-range id";
                        return false;
                    }
                    const uint16_t* te = text_emb + (size_t)tid * D;
                    const uint16_t* tp = text_pos + (size_t)t * D;
                    for (int d = 0; d < D; ++d) dst[d] = fp16_to_f32_cpu(te[d]) + fp16_to_f32_cpu(tp[d]);
                }
            }
            // Slot 34 + n_framed_text: speech BOS (start_speech at pos 0)
            {
                float* dst = xb + (size_t)(34 + n_framed_text) * D;
                const uint16_t* se = speech_emb + (size_t)cfg.t3_start_speech * D;
                const uint16_t* sp = speech_pos;
                for (int d = 0; d < D; ++d) dst[d] = fp16_to_f32_cpu(se[d]) + fp16_to_f32_cpu(sp[d]);
            }
            // Prefix slots
            for (int j = 0; j < prefix_slots; ++j) {
                float* dst = xb + (size_t)(34 + n_framed_text + 1 + j) * D;
                if (fused) {
                    compute_mtp2_pair_cpu(prefix_tokens[2 * j], prefix_tokens[2 * j + 1], 1 + j, dst);
                } else {
                    int tok = prefix_tokens[j];
                    if (tok < 0 || tok >= cfg.t3_speech_vocab) {
                        err = "prefix_tokens contains out-of-range speech token";
                        return false;
                    }
                    const uint16_t* se = speech_emb + (size_t)tok * D;
                    const uint16_t* sp = speech_pos + (size_t)(1 + j) * D;
                    for (int d = 0; d < D; ++d) dst[d] = fp16_to_f32_cpu(se[d]) + fp16_to_f32_cpu(sp[d]);
                }
            }
        }

        const int M_tot = B * S;
        const int step_lpc = (lpc > 0) ? std::max(1, lpc) : cfg.t3_n_layers;
        std::vector<id<MTLCommandBuffer>> sent_cbs;

        for (int l0 = 0; l0 < cfg.t3_n_layers; l0 += step_lpc) {
            int l1 = std::min(cfg.t3_n_layers, l0 + step_lpc);
            id<MTLCommandBuffer> cb = [t3_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            for (int l = l0; l < l1; ++l) {
                const auto& ly = t3_layers[(size_t)l];
                // 1. RMSNorm -> b_t3_h16
                LkRmsNormParams np { M_tot, D, t3_rms_eps, 0 };
                [enc setComputePipelineState:pso_t3_rmsnorm];
                [enc setBuffer:b_t3_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ly.ln1_w atIndex:1];
                [enc setBuffer:b_t3_h16 offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_tot, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 2. QKV GEMM -> b_t3_qkv16
                encode_gemm_f16(enc, pso_gemm_f16_32x64_store_nb, tfmetal::M4_EPI_STORE,
                                b_t3_h16, 0, weights.buf, ly.qkv.f16, b_t3_dummy, 0,
                                b_t3_qkv16, 0, M_tot, qkv_d, D, 32, 64);

                // 3. RoPE + KV Scatter
                LkT3PrefillRopeParams rp { B, S, 0, cfg.t3_n_heads, cfg.t3_n_kv_heads, 64, kT3MaxSeq };
                [enc setComputePipelineState:pso_t3_prefill_rope];
                [enc setBuffer:b_t3_qkv16 offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:t3_rope_inv_freq atIndex:1];
                [enc setBuffer:b_t3_Q16 offset:0 atIndex:2];
                [enc setBuffer:b_t3_K[(size_t)l] offset:0 atIndex:3];
                [enc setBuffer:b_t3_V[(size_t)l] offset:0 atIndex:4];
                [enc setBytes:&rp length:sizeof(rp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(cfg.t3_n_heads, cfg.t3_n_kv_heads),
                                                      (NSUInteger)S, (NSUInteger)B)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 4. Causal GQA Attention -> b_t3_ctx16
                [enc setComputePipelineState:pso_t3_prefill_attn];
                [enc setBuffer:b_t3_Q16 offset:0 atIndex:0];
                [enc setBuffer:b_t3_K[(size_t)l] offset:0 atIndex:1];
                [enc setBuffer:b_t3_V[(size_t)l] offset:0 atIndex:2];
                [enc setBuffer:b_t3_ctx16 offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)S, (NSUInteger)cfg.t3_n_heads, (NSUInteger)B)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 5. O proj + residual into b_t3_x
                encode_gemm_f16(enc, pso_gemm_f16_32x64_res_nb, tfmetal::M4_EPI_RESIDUAL,
                                b_t3_ctx16, 0, weights.buf, ly.o.f16, b_t3_dummy, 0,
                                b_t3_x, 0, M_tot, D, D, 32, 64);

                // 6. Post-attn RMSNorm -> b_t3_h16
                [enc setComputePipelineState:pso_t3_rmsnorm];
                [enc setBuffer:b_t3_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ly.ln2_w atIndex:1];
                [enc setBuffer:b_t3_h16 offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_tot, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 7. Fused Gate+Up SwiGLU GEMM -> b_t3_mlp16
                encode_gemm_f16(enc, pso_gemm_glu_f16_32x64, tfmetal::M4_EPI_SWIGLU,
                                b_t3_h16, 0, weights.buf, ly.gate_up.f16, b_t3_dummy, 0,
                                b_t3_mlp16, 0, M_tot, I, D, 32, 64);

                // 8. Down proj + residual into b_t3_x
                encode_gemm_f16(enc, pso_gemm_f16_32x64_res_nb, tfmetal::M4_EPI_RESIDUAL,
                                b_t3_mlp16, 0, weights.buf, ly.down.f16, b_t3_dummy, 0,
                                b_t3_x, 0, M_tot, D, I, 32, 64);
            }
            [enc endEncoding];
            [cb commit];
            sent_cbs.push_back(cb);
        }

        // Final RMSNorm + speech_head on last slot (or all speech slots for teacher-forced!)
        id<MTLCommandBuffer> last_cb = [t3_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [last_cb computeCommandEncoder];

        if (return_all_speech_logits && all_logits_out) {
            const int n_rows = S - speech_start_out_offset;
            LkRmsNormParams np_f32 { n_rows, D, t3_rms_eps, 0 };
            [enc setComputePipelineState:pso_t3_rmsnorm];
            [enc setBuffer:b_t3_x offset:(NSUInteger)speech_start_out_offset * D * 4 atIndex:0];
            [enc setBuffer:weights.buf offset:t3_norm_w atIndex:1];
            [enc setBuffer:b_t3_h16 offset:0 atIndex:2];
            [enc setBytes:&np_f32 length:sizeof(np_f32) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemm_f16(enc, pso_gemm_f16_32x64_f32_nb, tfmetal::M4_EPI_FLOAT,
                            b_t3_h16, 0, weights.buf, t3_speech_head.f16, b_t3_dummy, 0,
                            b_tf_logits, 0, n_rows, cfg.t3_speech_vocab, D, 32, 64);
            [enc endEncoding];
            [last_cb commit];
            tfmetal::wait_until_done(last_cb);
            if (tfmetal::cb_chain_failed(last_cb, sent_cbs, err)) return false;

            std::memcpy(all_logits_out, b_tf_logits.contents, (size_t)n_rows * cfg.t3_speech_vocab * 4);
            if (out_prefill_len) *out_prefill_len = S;
            return true;
        }

        // Normal prefill: RMSNorm last slot of each batch -> b_t3_dec_hnorm (f32), then speech_head -> b_t3_logits
        for (int b = 0; b < B; ++b) {
            LkRmsNormParams np_last { 1, D, t3_rms_eps, 1 };
            [enc setComputePipelineState:pso_t3_rmsnorm];
            [enc setBuffer:b_t3_x offset:(NSUInteger)((b * S + (S - 1)) * D * 4) atIndex:0];
            [enc setBuffer:weights.buf offset:t3_norm_w atIndex:1];
            [enc setBuffer:b_t3_dec_hnorm offset:(NSUInteger)(b * D * 4) atIndex:2];
            [enc setBytes:&np_last length:sizeof(np_last) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // Always the FP16 head, also under bf12: the prefill takes no weight mode, so bf12 starts at the second token.
        encode_t3_gemv(enc, t3_speech_head, b_t3_dec_hnorm, 0, 0, b_t3_logits, B, 0, 0);
        [enc endEncoding];
        [last_cb commit];
        tfmetal::wait_until_done(last_cb);
        if (tfmetal::cb_chain_failed(last_cb, sent_cbs, err)) return false;

        t3_cur_b = B;
        t3_cur_pos = S;
        t3_cur_prefix = eff_prefix;
        if (out_prefill_len) *out_prefill_len = S;
        return true;
    }

    // ------------------------------------------------------------------
    // Stage 1: Single-slot decode step (single or fusion_mtp2 pair!)
    // ------------------------------------------------------------------
    bool run_t3_decode_slot(
        int tok_a, int tok_b, bool is_pair_fuse, int speech_pos,
        int B, int quant_mode, int lpc, std::string& err)
    {
        const int D = cfg.t3_hidden;
        const int pos = t3_cur_pos;
        if (pos >= kT3MaxSeq) {
            err = "T3 decode KV cache exceeded kT3MaxSeq (1024)";
            return false;
        }

        // For large models (30L Chatterbox), chunk CBs under interactive lpc; for 16L loudr-1,
        // 1 CB per token is ~1.8-2.5 ms (< 4 ms 60 Hz UI budget!).
        const int step_lpc = (lpc > 0 && cfg.t3_n_layers > 16) ? std::max(4, lpc) : cfg.t3_n_layers;
        std::vector<id<MTLCommandBuffer>> sent_cbs;

        for (int l0 = 0; l0 < cfg.t3_n_layers; l0 += step_lpc) {
            int l1 = std::min(cfg.t3_n_layers, l0 + step_lpc);
            id<MTLCommandBuffer> cb = [t3_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            if (l0 == 0) {
                if (is_pair_fuse) {
                    // fusion_mtp2: cat = [e_a; e_b], base = 0.5*(e_a+e_b) + speech_pos_emb[speech_pos]
                    LkMtp2PrepParams mp { D, tok_a, tok_b, speech_pos, 1 };
                    [enc setComputePipelineState:pso_t3_mtp2_prep];
                    [enc setBuffer:b_t3_dec_hnorm offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:t3_speech_emb atIndex:1];
                    [enc setBuffer:weights.buf offset:t3_speech_pos_emb atIndex:2];
                    [enc setBuffer:b_t3_mtp2_cat offset:0 atIndex:3];
                    [enc setBuffer:b_t3_dec_x offset:0 atIndex:4];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // fuse0: [1024, 2048] + bias + exact GELU -> b_t3_mtp2_mid
                    T3MatOff m_f0; m_f0.f16 = t3_fuse0_w; m_f0.N = D; m_f0.K = 2 * D;
                    encode_t3_gemv(enc, m_f0, b_t3_mtp2_cat, 0, t3_fuse0_b, b_t3_mtp2_mid, 1, 1 | 8, 0);
                    // fuse2: [1024, 1024] + bias + residual into b_t3_dec_x
                    T3MatOff m_f2; m_f2.f16 = t3_fuse2_w; m_f2.N = D; m_f2.K = D;
                    encode_t3_gemv(enc, m_f2, b_t3_mtp2_mid, 0, t3_fuse2_b, b_t3_dec_x, 1, 1 | 2, 0);
                } else {
                    LkT3DecEmbParams ep { D, B, tok_a, tok_a, speech_pos };
                    [enc setComputePipelineState:pso_t3_dec_embed];
                    [enc setBuffer:weights.buf offset:t3_speech_emb atIndex:0];
                    [enc setBuffer:weights.buf offset:t3_speech_pos_emb atIndex:1];
                    [enc setBuffer:b_t3_dec_x offset:0 atIndex:2];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)B, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            for (int l = l0; l < l1; ++l) {
                const auto& ly = t3_layers[(size_t)l];
                // 1. 1-TG RMSNorm -> b_t3_dec_hnorm (f32, L1-hot!), then 0-SRAM QKV GEMV
                LkRmsNormParams np_l { B, D, t3_rms_eps, 1 };
                [enc setComputePipelineState:pso_t3_rmsnorm];
                [enc setBuffer:b_t3_dec_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ly.ln1_w atIndex:1];
                [enc setBuffer:b_t3_dec_hnorm offset:0 atIndex:2];
                [enc setBytes:&np_l length:sizeof(np_l) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_t3_gemv(enc, ly.qkv, b_t3_dec_hnorm, 0, 0, b_t3_dec_qkv, B, 0, quant_mode);

                // 2. RoPE + KV Cache write
                LkT3DecAttnParams ap { B, pos, cfg.t3_n_heads, cfg.t3_n_kv_heads, 64, kT3MaxSeq };
                [enc setComputePipelineState:pso_t3_dec_rope];
                [enc setBuffer:b_t3_dec_qkv offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:t3_rope_inv_freq atIndex:1];
                [enc setBuffer:b_t3_K[(size_t)l] offset:0 atIndex:2];
                [enc setBuffer:b_t3_V[(size_t)l] offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)std::max(cfg.t3_n_heads, cfg.t3_n_kv_heads),
                                                      (NSUInteger)B, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 3. Multi-SG Decode GQA Attention -> b_t3_dec_ctx
                [enc setComputePipelineState:pso_t3_dec_attn];
                [enc setBuffer:b_t3_dec_qkv offset:0 atIndex:0];
                [enc setBuffer:b_t3_K[(size_t)l] offset:0 atIndex:1];
                [enc setBuffer:b_t3_V[(size_t)l] offset:0 atIndex:2];
                [enc setBuffer:b_t3_dec_ctx offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg.t3_n_heads, (NSUInteger)B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // 4. O proj + residual into b_t3_dec_x (0-SRAM!)
                encode_t3_gemv(enc, ly.o, b_t3_dec_ctx, 0, 0, b_t3_dec_x, B, 2, quant_mode);

                // 5. 1-TG RMSNorm -> b_t3_dec_hnorm, then 0-SRAM SwiGLU Gate+Up -> b_t3_dec_mlp
                [enc setComputePipelineState:pso_t3_rmsnorm];
                [enc setBuffer:b_t3_dec_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ly.ln2_w atIndex:1];
                [enc setBuffer:b_t3_dec_hnorm offset:0 atIndex:2];
                [enc setBytes:&np_l length:sizeof(np_l) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_t3_swiglu(enc, ly.gate_up, 0, b_t3_dec_hnorm, b_t3_dec_mlp, B, quant_mode);

                // 6. Down proj + residual into b_t3_dec_x (0-SRAM!)
                encode_t3_gemv(enc, ly.down, b_t3_dec_mlp, 0, 0, b_t3_dec_x, B, 2, quant_mode);
            }

            if (l1 == cfg.t3_n_layers) {
                // Save normalized hidden state (needed for head2 in fusion_mtp2!) + speech_head -> b_t3_logits
                LkRmsNormParams np_f32 { B, D, t3_rms_eps, 1 };
                [enc setComputePipelineState:pso_t3_rmsnorm];
                [enc setBuffer:b_t3_dec_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:t3_norm_w atIndex:1];
                [enc setBuffer:b_t3_dec_hnorm offset:0 atIndex:2];
                [enc setBytes:&np_f32 length:sizeof(np_f32) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_t3_gemv(enc, t3_speech_head, b_t3_dec_hnorm, 0, 0, b_t3_logits, B, 0, quant_mode);
                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (tfmetal::cb_chain_failed(cb, sent_cbs, err)) return false;
            } else {
                [enc endEncoding];
                [cb commit];
                sent_cbs.push_back(cb);
            }
        }
        t3_cur_pos += 1;
        return true;
    }

    bool run_t3_head2_step(int first_tok, int quant_mode, std::string& err) {
        const int D = cfg.t3_hidden;
        id<MTLCommandBuffer> cb = [t3_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        LkMtp2PrepParams mp { D, first_tok, 0, 0, 0 };
        [enc setComputePipelineState:pso_t3_mtp2_prep];
        [enc setBuffer:b_t3_dec_hnorm offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:t3_speech_emb atIndex:1];
        [enc setBuffer:weights.buf offset:t3_speech_pos_emb atIndex:2];
        [enc setBuffer:b_t3_mtp2_cat offset:0 atIndex:3];
        [enc setBuffer:b_t3_dummy offset:0 atIndex:4];
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_t3_gemv(enc, t3_head2, b_t3_mtp2_cat, 0, 0, b_t3_logits, 1, 0, quant_mode);
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        return !tfmetal::cb_failed(cb, err);
    }

    // ------------------------------------------------------------------
    // Stage 2: Flow Conformer Encoder (FP32) + 1D U-Net Estimator (FP16)
    // ------------------------------------------------------------------
    // The outputs of lk_qkv_*, one behind the other: queries, keys, values and, in FP32, the second queries
    static void bind_qkv(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> qkv, int T, size_t value_size) {
        const NSUInteger part = (NSUInteger)(T + 31) / 32 * 32 * 512 * value_size;
        for (NSUInteger i = 0; i < (value_size == sizeof(float) ? 4 : 3); ++i) [enc setBuffer:qkv offset:i * part atIndex:i];
    }

    // Rows of lk_rel_pos_emb_f32 that lk_relpos_attention_f32 reads
    static int position_rows(int T) { return ((T + 15) / 16 * 16 + (T + 31) / 32 * 32 + 31) / 32 * 32; }

    void encode_conformer_block(
        id<MTLComputeCommandEncoder> enc,
        const ConformerBlockOff& blk,
        id<MTLBuffer> b_x,
        int T)
    {
        // 1. norm_mha (eps=1e-12) -> b_flow_enc_b
        LkLnScaleParams lp { T, 512, 1e-12f, 1.0f };
        [enc setComputePipelineState:pso_ln_scale_f32];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:blk.ln_mha_w atIndex:1];
        [enc setBuffer:weights.buf offset:blk.ln_mha_b atIndex:2];
        [enc setBuffer:b_flow_enc_b offset:kCausalStart atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 2. queries, keys, values and positions for the attention
        const int positions = position_rows(T);
        encode_product(enc, pso_qkv_f32, b_flow_enc_b, kCausalStart, blk.qkv_w, blk.qkv_b, b_flow_qkv, 0, T, 512, 1536);
        encode_product(enc, pso_pos_f32, b_flow_pos, 0, blk.pos_w, kNoBias, b_flow_P, 0, positions, 512, 512);

        // 3. attention -> b_flow_enc_c
        [enc setComputePipelineState:pso_relpos_attention];
        bind_qkv(enc, b_flow_qkv, T, sizeof(float));
        [enc setBuffer:b_flow_P offset:0 atIndex:4];
        [enc setBuffer:b_flow_enc_c offset:0 atIndex:5];
        [enc setBytes:&T length:sizeof(T) atIndex:6];
        [enc setBytes:&positions length:sizeof(positions) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 15) / 16), 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 4. linear_out + residual into b_x
        encode_product(enc, pso_conv_linear, b_flow_enc_c, 0, blk.out_w, blk.out_b, b_x, 0, T, 512, 512, true);

        // 5. norm_ff (eps=1e-12) -> b_flow_enc_b
        [enc setComputePipelineState:pso_ln_scale_f32];
        [enc setBuffer:b_x offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:blk.ln_ff_w atIndex:1];
        [enc setBuffer:weights.buf offset:blk.ln_ff_b atIndex:2];
        [enc setBuffer:b_flow_enc_b offset:kCausalStart atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 6. FF w_1 + SiLU -> b_flow_ff [T, 2048], then w_2 + residual into b_x
        encode_product(enc, pso_conv_silu, b_flow_enc_b, kCausalStart, blk.ff1_w, blk.ff1_b, b_flow_ff, 0, T, 512, 2048);
        encode_product(enc, pso_conv_linear, b_flow_ff, 0, blk.ff2_w, blk.ff2_b, b_x, 0, T, 2048, 512, true);
    }

    void encode_est_resnet(
        id<MTLComputeCommandEncoder> enc,
        const EstStageOff& st,
        id<MTLBuffer> b_in_f16,
        NSUInteger tproj_off,
        id<MTLBuffer> b_out_f32,
        int T)
    {
        // block1: CausalConv(C_in -> 256, k=3) -> LN(256) -> Mish -> + t_proj -> b_est_h16
        encode_causal_conv(enc, pso_conv_f16_to_f32, b_in_f16, st.r_b1_w, st.r_b1_b, b_out_f32, T, st.c_in, 256, 3);
        LkEstLnMishParams lp1 { T, 256, 1, 1, 1e-5f };
        [enc setComputePipelineState:pso_est_ln_mish];
        [enc setBuffer:b_out_f32 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:st.r_b1_ln_w atIndex:1];
        [enc setBuffer:weights.buf offset:st.r_b1_ln_b atIndex:2];
        [enc setBuffer:b_est_tproj offset:tproj_off atIndex:3];
        [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:4];
        [enc setBytes:&lp1 length:sizeof(lp1) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // block2: CausalConv(256 -> 256, k=3) -> LN(256) -> Mish -> b_out_f32
        encode_causal_conv(enc, pso_conv_f16_to_f32, b_est_h16, st.r_b2_w, st.r_b2_b, b_out_f32, T, 256, 256, 3);
        LkEstLnMishParams lp2 { T, 256, 0, 0, 1e-5f };
        [enc setComputePipelineState:pso_est_ln_mish];
        [enc setBuffer:b_out_f32 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:st.r_b2_ln_w atIndex:1];
        [enc setBuffer:weights.buf offset:st.r_b2_ln_b atIndex:2];
        [enc setBuffer:b_t3_dummy offset:0 atIndex:3];
        [enc setBuffer:b_t3_dummy offset:0 atIndex:4];
        [enc setBytes:&lp2 length:sizeof(lp2) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Residual: b_out_f32 += res_conv(b_in_f16) (32x64 for 2x occupancy at N=256!)
        encode_product(enc, pso_conv_f16_to_f32, b_in_f16, kCausalStart, st.r_res_w, st.r_res_b, b_out_f32, 0, T, st.c_in, 256, true);
    }

    void encode_est_tf_block(
        id<MTLComputeCommandEncoder> enc,
        const EstTfBlockOff& tf,
        id<MTLBuffer> b_x_f32,
        int T)
    {
        NormParams np { T, 256, 1e-5f };
        // 1. norm1 -> b_est_h16
        [enc setComputePipelineState:pso_ln_f32_to_f16];
        [enc setBuffer:b_x_f32 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:tf.ln1_w atIndex:1];
        [enc setBuffer:weights.buf offset:tf.ln1_b atIndex:2];
        [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 2. queries, keys and values for the attention
        encode_product(enc, pso_qkv_f16, b_est_h16, kCausalStart, tf.qkv_w, kNoBias, b_est_qkv16, 0, T, 256, 1536);

        // 3. attention -> b_est_ctx16 [T, 512]
        [enc setComputePipelineState:pso_est_attention];
        bind_qkv(enc, b_est_qkv16, T, sizeof(uint16_t));
        [enc setBuffer:b_est_ctx16 offset:0 atIndex:3];
        [enc setBytes:&T length:sizeof(T) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 15) / 16), 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 4. to_out + residual into b_x_f32 (32x64 for 2x occupancy at N=256!)
        encode_product(enc, pso_conv_f16_to_f32, b_est_ctx16, 0, tf.out_w, tf.out_b, b_x_f32, 0, T, 512, 256, true);

        // 5. norm3 -> b_est_h16
        [enc setComputePipelineState:pso_ln_f32_to_f16];
        [enc setBuffer:b_x_f32 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:tf.ln3_w atIndex:1];
        [enc setBuffer:weights.buf offset:tf.ln3_b atIndex:2];
        [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 6. Fused FF0 + bias + exact GELU -> b_est_ff16 [T, 1024] (64x64 8-SG zero-spill!)
        encode_product(enc, pso_conv_f16_gelu, b_est_h16, kCausalStart, tf.ff0_w, tf.ff0_b, b_est_ff16, 0, T, 256, 1024);

        // 7. FF2 + bias + residual into b_x_f32 (32x64 for 2x occupancy at N=256!)
        encode_product(enc, pso_conv_f16_to_f32, b_est_ff16, 0, tf.ff2_w, tf.ff2_b, b_x_f32, 0, T, 1024, 256, true);
    }

    void precompute_est_time_projections(float t_val, int step_slot) {
        const uint8_t* wb = (const uint8_t*)weights.ptr;
        // SinusoidalTime(320, scale=1000)
        float sin_emb[320];
        const double decay = -std::log(10000.0) / 159.0;
        for (int j = 0; j < 160; ++j) {
            float freq = (float)std::exp((double)j * decay);
            float arg = 1000.0f * t_val * freq;
            sin_emb[j]       = std::sin(arg);
            sin_emb[160 + j] = std::cos(arg);
        }
        // time_mlp: Linear(320->1024) -> SiLU -> Linear(1024->1024)
        float h1[1024], t_emb[1024], t_mish[1024];
        const float* l1_w = (const float*)(wb + est_t_l1_w);
        const float* l1_b = (const float*)(wb + est_t_l1_b);
        const float* l2_w = (const float*)(wb + est_t_l2_w);
        const float* l2_b = (const float*)(wb + est_t_l2_b);
        for (int o = 0; o < 1024; ++o) {
            float acc = l1_b[o];
            const float* wr = l1_w + (size_t)o * 320;
            for (int i = 0; i < 320; ++i) acc += wr[i] * sin_emb[i];
            h1[o] = cpu_silu(acc);
        }
        for (int o = 0; o < 1024; ++o) {
            float acc = l2_b[o];
            const float* wr = l2_w + (size_t)o * 1024;
            for (int i = 0; i < 1024; ++i) acc += wr[i] * h1[i];
            t_emb[o] = acc;
            t_mish[o] = cpu_mish(acc);
        }

        // Precompute per-stage mlp(t_emb) [256] into slot [step_slot, 0..n_mid+1]
        float* dst_all = (float*)b_est_tproj.contents + (size_t)step_slot * 16 * 256;
        auto fill_stage = [&](int slot, const EstStageOff& st) {
            const float* mw = (const float*)(wb + st.r_mlp_w);
            const float* mb = (const float*)(wb + st.r_mlp_b);
            float* dst = dst_all + (size_t)slot * 256;
            for (int o = 0; o < 256; ++o) {
                float acc = mb[o];
                const float* wr = mw + (size_t)o * 1024;
                for (int i = 0; i < 1024; ++i) acc += wr[i] * t_mish[i];
                dst[o] = acc;
            }
        };
        fill_stage(0, est_down0);
        for (size_t m = 0; m < est_mids.size(); ++m) fill_stage(1 + (int)m, est_mids[m]);
        fill_stage(1 + (int)est_mids.size(), est_up0);
    }

    void encode_estimator_pass(
        int T, int is_uncond, int step_slot, id<MTLBuffer> b_v_out, int lpc,
        std::vector<id<MTLCommandBuffer>>& sent_cbs)
    {
        const NSUInteger step_base_off = (NSUInteger)step_slot * 16 * 256 * 4;
        const bool pace = (lpc > 0);
        id<MTLCommandBuffer> cb = [render_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto maybe_flush = [&]() {
            if (!pace) return;
            [enc endEncoding];
            [cb commit];
            sent_cbs.push_back(cb);
            cb = [render_queue commandBuffer];
            enc = [cb computeCommandEncoder];
        };

        // 1. Concat [x, mu, spks, cond] -> b_est_in16 [T, 320]
        LkEstConcatInParams cip { T, is_uncond };
        [enc setComputePipelineState:pso_est_concat_in];
        [enc setBuffer:b_flow_x offset:0 atIndex:0];
        [enc setBuffer:b_flow_mu offset:0 atIndex:1];
        [enc setBuffer:b_flow_spk offset:0 atIndex:2];
        [enc setBuffer:b_flow_cond offset:0 atIndex:3];
        [enc setBuffer:b_est_in16 offset:kCausalStart atIndex:4];
        [enc setBytes:&cip length:sizeof(cip) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(320, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        // 2. down_blocks.0: Resnet(320->256) + 4x TF + save skip + tail CausalConv(256->256)
        encode_est_resnet(enc, est_down0, b_est_in16, step_base_off, b_est_x, T);
        for (int j = 0; j < 4; ++j) {
            encode_est_tf_block(enc, est_down0.tf[j], b_est_x, T);
            if (j == 1) maybe_flush();
        }
        {
            [enc setComputePipelineState:pso_copy_f32];
            [enc setBuffer:b_est_x offset:0 atIndex:0];
            [enc setBuffer:b_est_skip offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)T * 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            int n_el = T * 256;
            [enc setComputePipelineState:pso_cast_f32_to_f16];
            [enc setBuffer:b_est_x offset:0 atIndex:0];
            [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_causal_conv(enc, pso_conv_f16_to_f32, b_est_h16, est_down0.tail_w, est_down0.tail_b, b_est_x, T, 256, 256, 3);
        maybe_flush();

        // 3. mid_blocks.0..11
        for (size_t m = 0; m < est_mids.size(); ++m) {
            int n_el = T * 256;
            [enc setComputePipelineState:pso_cast_f32_to_f16];
            [enc setBuffer:b_est_x offset:0 atIndex:0];
            [enc setBuffer:b_est_in16 offset:kCausalStart atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_est_resnet(enc, est_mids[m], b_est_in16, step_base_off + (NSUInteger)(1 + m) * 256 * 4, b_est_x, T);
            for (int j = 0; j < 4; ++j) {
                encode_est_tf_block(enc, est_mids[m].tf[j], b_est_x, T);
                if (j == 1 || j == 3) maybe_flush();
            }
        }

        // 4. up_blocks.0: concat([h, skip]) -> b_est_in16 [T, 512] -> Resnet(512->256) -> 4x TF -> tail conv
        [enc setComputePipelineState:pso_est_concat_skip];
        [enc setBuffer:b_est_x offset:0 atIndex:0];
        [enc setBuffer:b_est_skip offset:0 atIndex:1];
        [enc setBuffer:b_est_in16 offset:kCausalStart atIndex:2];
        [enc setBytes:&T length:sizeof(T) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(128, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

        encode_est_resnet(enc, est_up0, b_est_in16, step_base_off + (NSUInteger)(1 + est_mids.size()) * 256 * 4, b_est_x, T);
        for (int j = 0; j < 4; ++j) {
            encode_est_tf_block(enc, est_up0.tf[j], b_est_x, T);
            if (j == 1) maybe_flush();
        }
        {
            int n_el = T * 256;
            [enc setComputePipelineState:pso_cast_f32_to_f16];
            [enc setBuffer:b_est_x offset:0 atIndex:0];
            [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_causal_conv(enc, pso_conv_f16_to_f32, b_est_h16, est_up0.tail_w, est_up0.tail_b, b_est_x, T, 256, 256, 3);

        // 5. final_block (CausalConv -> LN -> Mish -> f16) + final_proj (256 -> 80 -> f32)
        {
            int n_el = T * 256;
            [enc setComputePipelineState:pso_cast_f32_to_f16];
            [enc setBuffer:b_est_x offset:0 atIndex:0];
            [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        encode_causal_conv(enc, pso_conv_f16_to_f32, b_est_h16, est_fin_conv_w, est_fin_conv_b, b_est_x, T, 256, 256, 3);
        LkEstLnMishParams lpf { T, 256, 0, 1, 1e-5f };
        [enc setComputePipelineState:pso_est_ln_mish];
        [enc setBuffer:b_est_x offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:est_fin_ln_w atIndex:1];
        [enc setBuffer:weights.buf offset:est_fin_ln_b atIndex:2];
        [enc setBuffer:b_t3_dummy offset:0 atIndex:3];
        [enc setBuffer:b_est_h16 offset:kCausalStart atIndex:4];
        [enc setBytes:&lpf length:sizeof(lpf) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_product(enc, pso_conv_f16_to_f32, b_est_h16, kCausalStart, est_fin_proj_w, est_fin_proj_b, b_v_out, 0, T, 256, 80);

        [enc endEncoding];
        [cb commit];
        sent_cbs.push_back(cb);
    }

    // ------------------------------------------------------------------
    // Stage 3: HiFT vocoder (strict FP32)
    // ------------------------------------------------------------------

    static LkConvParams vocoder_conv(int T, int C_in, int C_out, int K, float slope = 0.0f) {
        LkConvParams p { T, C_in, C_out, K, 1, 1, K / 2, 0, 0, LK_END_STORE, slope };
        p.zeros = kVocZeroRows;
        return p;
    }

    // lk_hift_residual or, with p.groups, lk_hift_toom. Its activation goes to b_voc_act[act].
    void encode_hift_residual(
        id<MTLComputeCommandEncoder> enc, LkConvParams p,
        id<MTLBuffer> b, NSUInteger b_off, NSUInteger w_off, NSUInteger bias_off, NSUInteger alpha_off,
        id<MTLBuffer> x, id<MTLBuffer> out, int act = 0)
    {
        const int span = 4 * p.dilation; // output rows of p.dilation transformed rows
        const int toom_rows = (p.T + kVocZeroRows + span - 1) / span * p.dilation;
        if (p.groups) {
            const int rows = toom_rows + (p.groups - 1) * p.dilation;
            const NSUInteger columns = (NSUInteger)p.C_in / 4;
            p.plane = rows + 24; // the last tile reads behind them
            [enc setComputePipelineState:pso_hift_toom_input];
            [enc setBuffer:b offset:b_off atIndex:0];
            [enc setBuffer:b_voc_points offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(columns, (NSUInteger)rows, 1) threadsPerThreadgroup:MTLSizeMake(columns, 256 / columns, 1)];
        }
        const int blocks = p.C_out > 128 ? 3 : 2;
        [enc setComputePipelineState:p.groups ? pso_hift_toom[blocks - 2] : pso_hift_residual];
        [enc setBuffer:p.groups ? b_voc_points : b offset:p.groups ? 0 : b_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:bias_off atIndex:2];
        [enc setBuffer:weights.buf offset:alpha_off atIndex:3];
        [enc setBuffer:b_voc_act[act] offset:kVocActStart atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc setBuffer:x offset:0 atIndex:6];
        [enc setBuffer:out offset:0 atIndex:7];
        if (p.groups)
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)p.C_out / 32, (NSUInteger)(toom_rows + blocks * 8 - 1) / (blocks * 8), 1)
                threadsPerThreadgroup:MTLSizeMake(7 * 32, 1, 1)];
        else
            dispatch_tiles(enc, p.C_out, p.T + kVocZeroRows);
    }

    // b_voc_act[0] = snake(x)
    void encode_hift_snake(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, NSUInteger alpha_off, int T, int C) {
        const NSUInteger columns = (NSUInteger)C / 4;
        LkSnakeParams p { T, C };
        [enc setComputePipelineState:pso_snake_f32];
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:alpha_off atIndex:1];
        [enc setBuffer:b_voc_act[0] offset:kVocActStart atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(columns, (NSUInteger)(T + kVocZeroRows), 1)
            threadsPerThreadgroup:MTLSizeMake(columns, 512 / columns, 1)];
    }

    // y = block(x) + (add ? out : 0), then one of LK_END_*. b_voc_act[0] holds snake(x) with rb.a1[0].
    void encode_hift_resblock(
        id<MTLComputeCommandEncoder> enc, const HiftResBlockOff& rb,
        id<MTLBuffer> x, id<MTLBuffer> out, int T, bool add, int end, NSUInteger next_alpha = 0, float slope = 0.0f)
    {
        static constexpr int kDilations[3] = { 1, 3, 5 };
        const int groups = uses_toom(rb.K) ? (rb.K + 3) / 4 : 0;
        for (int m = 0; m < 3; ++m) {
            const bool last = m == 2;
            id<MTLBuffer> skip = m == 0 ? x : b_voc_rb_cur, y = last ? out : b_voc_rb_cur;
            const LkConvParams p1 { T, rb.C, rb.C, rb.K, kDilations[m], 1, rb.K / 2 * kDilations[m], 0, 0, LK_END_ACT, 0.0f, groups };
            encode_hift_residual(enc, p1, b_voc_act[0], kVocActStart, rb.c1_w[m], rb.c1_b[m], rb.a2[m], skip, y, 1);
            const LkConvParams p2 { T, rb.C, rb.C, rb.K, 1, 1, rb.K / 2, 1, last && add, last ? end : LK_END_SNAKE, slope, groups };
            encode_hift_residual(enc, p2, b_voc_act[1], kVocActStart, rb.c2_w[m], rb.c2_b[m], last ? next_alpha : rb.a1[m + 1], skip, y);
        }
    }
};

static bool parse_tfw_json_meta(
    const std::string& json_path,
    std::unordered_map<std::string, NSUInteger>& offsets,
    LkModelConfig& cfg,
    float& rms_eps,
    std::string& err)
{
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
    if (!data) {
        err = "Failed to read .tfw.json: " + json_path;
        return false;
    }
    NSError* ns_err = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&ns_err];
    if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
        err = ns_err ? std::string([[ns_err localizedDescription] UTF8String]) : "Malformed .tfw.json";
        return false;
    }
    NSDictionary* root = (NSDictionary*)obj;
    NSDictionary* offs = root[@"offsets"];
    if (!offs || ![offs isKindOfClass:[NSDictionary class]]) {
        err = ".tfw.json missing 'offsets' object";
        return false;
    }
    for (NSString* k in offs) {
        id v = offs[k];
        if ([v isKindOfClass:[NSNumber class]]) {
            offsets[std::string([k UTF8String])] = (NSUInteger)[(NSNumber*)v unsignedLongLongValue];
        }
    }

    auto get_i = [&](NSString* key, int32_t def) -> int32_t {
        id v = root[key];
        return ([v isKindOfClass:[NSNumber class]]) ? [(NSNumber*)v intValue] : def;
    };
    auto get_f = [&](NSString* key, float def) -> float {
        id v = root[key];
        return ([v isKindOfClass:[NSNumber class]]) ? [(NSNumber*)v floatValue] : def;
    };
    auto get_s = [&](NSString* key, const char* def) -> std::string {
        id v = root[key];
        return ([v isKindOfClass:[NSString class]]) ? std::string([(NSString*)v UTF8String]) : std::string(def);
    };

    cfg.t3_n_layers          = get_i(@"t3_n_layers", 16);
    cfg.t3_hidden            = get_i(@"t3_hidden", 1024);
    cfg.t3_n_heads           = get_i(@"t3_n_heads", 16);
    cfg.t3_n_kv_heads        = get_i(@"t3_n_kv_heads", 4);
    cfg.t3_head_dim          = get_i(@"t3_head_dim", 64);
    cfg.t3_inter_orig        = get_i(@"t3_inter_orig", 2100);
    cfg.t3_inter_pad         = get_i(@"t3_inter_pad", 2112);
    cfg.t3_text_vocab        = get_i(@"t3_text_vocab", 2454);
    cfg.t3_speech_vocab      = get_i(@"t3_speech_vocab", 8194);
    cfg.t3_start_speech      = get_i(@"t3_start_speech", 6561);
    cfg.t3_stop_speech       = get_i(@"t3_stop_speech", 6562);
    cfg.t3_cfg_batch         = get_i(@"t3_cfg_batch", 1);
    cfg.decode_mode          = (get_s(@"decode_mode", "single") == "fusion_mtp2") ? 1 : 0;
    cfg.flow_guidance        = (get_s(@"flow_guidance", "single_path") == "cfg_dual_path") ? 1 : 0;
    cfg.flow_guidance_rate   = get_f(@"flow_guidance_rate", 0.0f);
    cfg.euler_steps          = get_i(@"euler_steps", 2);
    cfg.flow_est_n_mid       = get_i(@"flow_est_n_mid", 12);
    cfg.static_length        = get_i(@"static_length", 255);
    cfg.static_prompt_tokens = get_i(@"static_prompt_tokens", 238);
    cfg.pad_token_id         = get_i(@"pad_token_id", 4254);
    cfg.sample_rate          = get_i(@"sample_rate", 24000);
    cfg.t3_has_q8            = get_i(@"t3_has_q8", 0);
    rms_eps                  = get_f(@"t3_rms_eps", 1e-5f);
    return true;
}

} // namespace

// =========================================================================
// PUBLIC C-ABI
// =========================================================================

extern "C" {

const char* tf_lk_last_error() {
    return g_last_error.c_str();
}

const char* tf_lk_device_name(void* handle) {
    if (!handle) return "";
    return ((LoudkitEngine*)handle)->ctx.device_name.c_str();
}

int tf_lk_get_config(void* handle, LkModelConfig* out_cfg) {
    if (!handle || !out_cfg) {
        g_last_error = "Null handle or out_cfg";
        return 0;
    }
    *out_cfg = ((LoudkitEngine*)handle)->cfg;
    return 1;
}

void tf_lk_philox_4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1, uint32_t out4[4])
{
    if (!out4) return;
    philox_4x32_10_cpu(c0, c1, c2, c3, k0, k1, out4);
}

int tf_lk_sample_step(
    const float* logits,
    int vocab_size,
    uint64_t seed,
    int step,
    const uint8_t* seen,
    const int32_t* silence_ids,
    int n_silence,
    double temperature,
    double rep_penalty,
    double min_p,
    int stop_token,
    int eos_floor,
    int observe_eos,
    int* inout_peak_at,
    double* inout_peak_prob)
{
    if (!logits || vocab_size <= 0 || temperature <= 0.0) {
        g_last_error = "Invalid arguments to tf_lk_sample_step";
        return -1;
    }
    std::vector<double> s_buf;
    std::vector<uint8_t> keep_buf;
    return lr_sampler_step_fp64(
        logits, vocab_size, seed, step, seen, silence_ids, n_silence,
        temperature, rep_penalty, min_p, stop_token, eos_floor, observe_eos,
        inout_peak_at, inout_peak_prob, s_buf, keep_buf);
}

void* tf_lk_create(
    const char* common_msl_path,
    const char* conv1d_msl_path,
    const char* lk_msl_path,
    const char* tfw_path)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Null or empty tfw_path";
            return nullptr;
        }

        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "loudkit");
        std::string p_conv1d = tfmetal::resolve_shader_path(conv1d_msl_path, "tf_metal_conv1d.metal", "loudkit");
        std::string p_lk     = tfmetal::resolve_shader_path(lk_msl_path, "tf_loudkit.metal", "loudkit");
        std::string s_common, s_conv1d, s_lk, err;
        if (!tfmetal::read_text_file(p_common, s_common, err)
            || !tfmetal::read_text_file(p_conv1d, s_conv1d, err)
            || !tfmetal::read_text_file(p_lk, s_lk, err)) {
            g_last_error = err;
            return nullptr;
        }
        std::string combined = s_common + "\n" + s_conv1d + "\n" + s_lk;

        auto* eng = new LoudkitEngine();
        char arch_name[96];
        snprintf(arch_name, sizeof(arch_name), "tf_loudkit_%016llx.metallib",
                 (unsigned long long)fnv1a_64_str(combined));
        std::string archive = tfmetal::archive_cache_path(arch_name);
        if (!tfmetal::init_context(eng->ctx, combined, archive)) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }

        // Dedicated queues for T3 vs Render (enables concurrent Engine.stream() threads!)
        eng->t3_queue = [eng->ctx.device newCommandQueue];
        eng->render_queue = [eng->ctx.device newCommandQueue];
        if (!eng->t3_queue || !eng->render_queue) {
            g_last_error = "Failed to create Metal command queues";
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights, false)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!parse_tfw_json_meta(std::string(tfw_path) + ".json", eng->offsets, eng->cfg, eng->t3_rms_eps, err)) {
            g_last_error = err;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        // Resolve ALL required tensor offsets strictly via tfw_require!
        const int D = eng->cfg.t3_hidden;
        const int I = eng->cfg.t3_inter_pad;
        const int qkv_d = (eng->cfg.t3_n_heads + 2 * eng->cfg.t3_n_kv_heads) * eng->cfg.t3_head_dim;

        eng->t3_rope_inv_freq = eng->off("t3.rope_inv_freq");
        eng->t3_cond_spkr_w   = eng->off("t3.cond.spkr_w");
        eng->t3_cond_spkr_b   = eng->off("t3.cond.spkr_b");
        eng->t3_cond_emo_w    = eng->off("t3.cond.emo_w");
        eng->t3_cond_perc_q   = eng->off("t3.cond.perc_query");
        eng->t3_cond_ln_w     = eng->off("t3.cond.perc_ln_w");
        eng->t3_cond_ln_b     = eng->off("t3.cond.perc_ln_b");
        eng->t3_cond_q_w      = eng->off("t3.cond.perc_q_w");
        eng->t3_cond_q_b      = eng->off("t3.cond.perc_q_b");
        eng->t3_cond_k_w      = eng->off("t3.cond.perc_k_w");
        eng->t3_cond_k_b      = eng->off("t3.cond.perc_k_b");
        eng->t3_cond_v_w      = eng->off("t3.cond.perc_v_w");
        eng->t3_cond_v_b      = eng->off("t3.cond.perc_v_b");
        eng->t3_cond_o_w      = eng->off("t3.cond.perc_o_w");
        eng->t3_cond_o_b      = eng->off("t3.cond.perc_o_b");
        eng->t3_text_emb      = eng->off("t3.text_emb");
        eng->t3_text_pos_emb  = eng->off("t3.text_pos_emb");
        eng->t3_speech_emb    = eng->off("t3.speech_emb");
        eng->t3_speech_pos_emb = eng->off("t3.speech_pos_emb");

        eng->t3_layers.resize((size_t)eng->cfg.t3_n_layers);
        for (int i = 0; i < eng->cfg.t3_n_layers; ++i) {
            std::string lp = "t3.l" + std::to_string(i);
            auto& ly = eng->t3_layers[(size_t)i];
            ly.ln1_w   = eng->off(lp + ".ln1_w");
            ly.qkv     = eng->load_t3_mat(lp + ".qkv", qkv_d, D);
            ly.o       = eng->load_t3_mat(lp + ".o", D, D);
            ly.ln2_w   = eng->off(lp + ".ln2_w");
            ly.gate_up = eng->load_t3_mat(lp + ".gate_up", 2 * I, D);
            ly.down    = eng->load_t3_mat(lp + ".down", D, I);
        }
        eng->t3_norm_w = eng->off("t3.norm_w");
        eng->t3_speech_head = eng->load_t3_mat("t3.speech_head", eng->cfg.t3_speech_vocab, D);
        if (eng->cfg.decode_mode == 1) {
            eng->t3_head2  = eng->load_t3_mat("t3.head2", eng->cfg.t3_speech_vocab, 2 * D);
            eng->t3_fuse0_w = eng->off("t3.fuse0.f16");
            eng->t3_fuse0_b = eng->off("t3.fuse0_b");
            eng->t3_fuse2_w = eng->off("t3.fuse2.f16");
            eng->t3_fuse2_b = eng->off("t3.fuse2_b");
        }

        // Stage 2a offsets
        eng->flow_input_emb      = eng->off("flow.input_emb");
        eng->flow_spk_w          = eng->off("flow.spk_w");
        eng->flow_spk_b          = eng->off("flow.spk_b");
        eng->flow_enc_embed_w    = eng->off("flow.enc.embed_w");
        eng->flow_enc_embed_b    = eng->off("flow.enc.embed_b");
        eng->flow_enc_embed_ln_w = eng->off("flow.enc.embed_ln_w");
        eng->flow_enc_embed_ln_b = eng->off("flow.enc.embed_ln_b");
        eng->flow_enc_pre_c1_w   = eng->off("flow.enc.pre_c1_w");
        eng->flow_enc_pre_c1_b   = eng->off("flow.enc.pre_c1_b");
        eng->flow_enc_pre_c2_w   = eng->off("flow.enc.pre_c2_w");
        eng->flow_enc_pre_c2_b   = eng->off("flow.enc.pre_c2_b");
        auto load_conf = [&](const std::string& pfx, ConformerBlockOff& b) {
            b.ln_mha_w = eng->off(pfx + ".ln_mha_w"); b.ln_mha_b = eng->off(pfx + ".ln_mha_b");
            b.qkv_w    = eng->off(pfx + ".qkv_w");    b.qkv_b    = eng->off(pfx + ".qkv_b");
            b.pos_w    = eng->off(pfx + ".pos_w");
            b.out_w    = eng->off(pfx + ".out_w");    b.out_b    = eng->off(pfx + ".out_b");
            b.ln_ff_w  = eng->off(pfx + ".ln_ff_w");  b.ln_ff_b  = eng->off(pfx + ".ln_ff_b");
            b.ff1_w    = eng->off(pfx + ".ff1_w");    b.ff1_b    = eng->off(pfx + ".ff1_b");
            b.ff2_w    = eng->off(pfx + ".ff2_w");    b.ff2_b    = eng->off(pfx + ".ff2_b");
        };
        for (int i = 0; i < 6; ++i) load_conf("flow.enc.b" + std::to_string(i), eng->flow_enc_blocks[i]);
        eng->flow_enc_up_conv_w     = eng->off("flow.enc.up_conv_w");
        eng->flow_enc_up_conv_b     = eng->off("flow.enc.up_conv_b");
        eng->flow_enc_up_embed_w    = eng->off("flow.enc.up_embed_w");
        eng->flow_enc_up_embed_b    = eng->off("flow.enc.up_embed_b");
        eng->flow_enc_up_embed_ln_w = eng->off("flow.enc.up_embed_ln_w");
        eng->flow_enc_up_embed_ln_b = eng->off("flow.enc.up_embed_ln_b");
        for (int i = 0; i < 4; ++i) load_conf("flow.enc.u" + std::to_string(i), eng->flow_enc_up_blocks[i]);
        eng->flow_enc_after_ln_w = eng->off("flow.enc.after_ln_w");
        eng->flow_enc_after_ln_b = eng->off("flow.enc.after_ln_b");
        eng->flow_enc_proj_w     = eng->off("flow.enc.proj_w");
        eng->flow_enc_proj_b     = eng->off("flow.enc.proj_b");

        // Stage 2b offsets
        eng->est_t_l1_w = eng->off("flow.est.t_l1_w"); eng->est_t_l1_b = eng->off("flow.est.t_l1_b");
        eng->est_t_l2_w = eng->off("flow.est.t_l2_w"); eng->est_t_l2_b = eng->off("flow.est.t_l2_b");
        auto load_est_stage = [&](const std::string& pfx, int c_in, bool has_tail, EstStageOff& s) {
            s.c_in = c_in;
            s.has_tail = has_tail;
            s.r_mlp_w   = eng->off(pfx + ".r.mlp_w");     s.r_mlp_b   = eng->off(pfx + ".r.mlp_b");
            s.r_b1_w    = eng->off(pfx + ".r.b1_conv_w"); s.r_b1_b    = eng->off(pfx + ".r.b1_conv_b");
            s.r_b1_ln_w = eng->off(pfx + ".r.b1_ln_w");   s.r_b1_ln_b = eng->off(pfx + ".r.b1_ln_b");
            s.r_b2_w    = eng->off(pfx + ".r.b2_conv_w"); s.r_b2_b    = eng->off(pfx + ".r.b2_conv_b");
            s.r_b2_ln_w = eng->off(pfx + ".r.b2_ln_w");   s.r_b2_ln_b = eng->off(pfx + ".r.b2_ln_b");
            s.r_res_w   = eng->off(pfx + ".r.res_w");     s.r_res_b   = eng->off(pfx + ".r.res_b");
            for (int j = 0; j < 4; ++j) {
                std::string tp = pfx + ".tf" + std::to_string(j);
                auto& tf = s.tf[j];
                tf.ln1_w = eng->off(tp + ".ln1_w"); tf.ln1_b = eng->off(tp + ".ln1_b");
                tf.qkv_w = eng->off(tp + ".qkv_w");
                tf.out_w = eng->off(tp + ".out_w"); tf.out_b = eng->off(tp + ".out_b");
                tf.ln3_w = eng->off(tp + ".ln3_w"); tf.ln3_b = eng->off(tp + ".ln3_b");
                tf.ff0_w = eng->off(tp + ".ff0_w"); tf.ff0_b = eng->off(tp + ".ff0_b");
                tf.ff2_w = eng->off(tp + ".ff2_w"); tf.ff2_b = eng->off(tp + ".ff2_b");
            }
            if (has_tail) {
                s.tail_w = eng->off(pfx + ".tail_w");
                s.tail_b = eng->off(pfx + ".tail_b");
            }
        };
        load_est_stage("flow.est.down0", 320, true, eng->est_down0);
        eng->est_mids.resize((size_t)eng->cfg.flow_est_n_mid);
        for (int m = 0; m < eng->cfg.flow_est_n_mid; ++m) {
            load_est_stage("flow.est.mid" + std::to_string(m), 256, false, eng->est_mids[(size_t)m]);
        }
        load_est_stage("flow.est.up0", 512, true, eng->est_up0);
        eng->est_fin_conv_w = eng->off("flow.est.fin_conv_w");
        eng->est_fin_conv_b = eng->off("flow.est.fin_conv_b");
        eng->est_fin_ln_w   = eng->off("flow.est.fin_ln_w");
        eng->est_fin_ln_b   = eng->off("flow.est.fin_ln_b");
        eng->est_fin_proj_w = eng->off("flow.est.fin_proj_w");
        eng->est_fin_proj_b = eng->off("flow.est.fin_proj_b");

        // Stage 3 offsets
        for (int k = 0; k < 5; ++k) {
            eng->voc_f0_w[k] = eng->off("voc.f0.c" + std::to_string(k) + "_w");
            eng->voc_f0_b[k] = eng->off("voc.f0.c" + std::to_string(k) + "_b");
        }
        eng->voc_f0_cls_w   = eng->off("voc.f0.cls_w");
        eng->voc_f0_cls_b   = eng->off("voc.f0.cls_b");
        eng->voc_ms_w       = eng->off("voc.ms_w");
        eng->voc_ms_b       = eng->off("voc.ms_b");
        eng->voc_conv_pre_w = eng->off("voc.conv_pre_w");
        eng->voc_conv_pre_b = eng->off("voc.conv_pre_b");
        auto load_rb = [&](const std::string& pfx, int C, int K, HiftResBlockOff& rb) {
            rb.C = C; rb.K = K;
            for (int m = 0; m < 3; ++m) {
                std::string ms = std::to_string(m);
                rb.a1[m]   = eng->off(pfx + ".a1_" + ms);
                rb.c1_w[m] = eng->off(pfx + ".c1_" + ms + "_w");
                rb.c1_b[m] = eng->off(pfx + ".c1_" + ms + "_b");
                rb.a2[m]   = eng->off(pfx + ".a2_" + ms);
                rb.c2_w[m] = eng->off(pfx + ".c2_" + ms + "_w");
                rb.c2_b[m] = eng->off(pfx + ".c2_" + ms + "_b");
            }
        };
        static constexpr int kStageC[3] = { 256, 128, 64 };
        static constexpr int kSrcK[3]   = { 7, 7, 11 };
        static constexpr int kRbK[3]    = { 3, 7, 11 };
        for (int i = 0; i < 3; ++i) {
            std::string is = std::to_string(i);
            eng->voc_up_w[i] = eng->off("voc.up" + is + "_w");
            eng->voc_up_b[i] = eng->off("voc.up" + is + "_b");
            eng->voc_sd_w[i] = eng->off("voc.sd" + is + "_w");
            eng->voc_sd_b[i] = eng->off("voc.sd" + is + "_b");
            load_rb("voc.srb" + is, kStageC[i], kSrcK[i], eng->voc_srb[i]);
            for (int j = 0; j < 3; ++j) {
                int r = i * 3 + j;
                load_rb("voc.rb" + std::to_string(r), kStageC[i], kRbK[j], eng->voc_rb[r]);
            }
        }
        eng->voc_conv_post_w = eng->off("voc.conv_post_w");
        eng->voc_conv_post_b = eng->off("voc.conv_post_b");

        if (!eng->missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw manifest: " + eng->missing_key;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        // Build Metal compute pipelines
        auto mk = [&](NSString* fn) { return tfmetal::make_pipeline(eng->ctx, fn); };
        auto mk_gemm = [&](NSString* fn, int epi, bool has_bias) {
            return tfmetal::make_pipeline(eng->ctx, fn, &epi, 1, &has_bias, 1, 1, 0);
        };

        eng->pso_pack_bf12          = mk(@"lk_pack_bf12");
        eng->pso_philox_gauss       = mk(@"lk_philox_gaussian_field_f32");

        eng->pso_gemm_f16_32x64_store_nb = mk_gemm(@"gemm_sg_f16_32x64", 0, false);
        eng->pso_gemm_f16_32x64_res_nb   = mk_gemm(@"gemm_sg_f16_32x64", 4, false);
        eng->pso_gemm_f16_32x64_f32_nb   = mk_gemm(@"gemm_sg_f16_32x64", 5, false);
        eng->pso_gemm_glu_f16_32x64      = mk_gemm(@"gemm_sg_glu_f16_32x64", 3, false);
        eng->pso_ln_f32_to_f16           = mk(@"layernorm_f32_to_f16");
        eng->pso_cast_f32_to_f16         = mk(@"cast_f32_to_f16");

        eng->pso_t3_rmsnorm         = mk(@"lk_t3_rmsnorm");
        eng->pso_t3_prefill_rope    = mk(@"lk_t3_prefill_rope_kv_scatter");
        eng->pso_t3_prefill_attn    = mk(@"lk_t3_prefill_gqa_attn");
        eng->pso_t3_dec_embed       = mk(@"lk_t3_dec_embed");
        eng->pso_t3_mtp2_prep       = mk(@"lk_t3_mtp2_prep");
        eng->pso_t3_gemv_2r         = mk(@"lk_t3_gemv_2r");
        eng->pso_t3_gemv_4r         = mk(@"lk_t3_gemv_4r");
        eng->pso_t3_gemv_bf12_2r    = mk(@"lk_t3_gemv_2r_bf12");
        eng->pso_t3_gemv_bf12_4r    = mk(@"lk_t3_gemv_4r_bf12");
        eng->pso_t3_swiglu          = mk(@"lk_t3_rmsnorm_swiglu");
        eng->pso_t3_swiglu_bf12     = mk(@"lk_t3_rmsnorm_swiglu_bf12");
        eng->pso_t3_dec_rope        = mk(@"lk_t3_dec_rope_kv_write");
        eng->pso_t3_dec_attn        = mk(@"lk_t3_dec_gqa_attn");

        eng->pso_flow_tok_emb       = mk(@"lk_flow_tok_embed_f32");
        eng->pso_ln_scale_f32       = mk(@"lk_ln_scale_f32");
        eng->pso_rel_pos_emb        = mk(@"lk_rel_pos_emb_f32");
        eng->pso_relpos_attention   = mk(@"lk_relpos_attention_f32");
        eng->pso_up2_f32            = mk(@"lk_upsample2_f32");
        eng->pso_est_concat_in      = mk(@"lk_est_concat_in_f16");
        eng->pso_est_ln_mish        = mk(@"lk_est_ln_mish");
        eng->pso_est_concat_skip    = mk(@"lk_est_concat_skip_f16");
        eng->pso_est_attention      = mk(@"lk_est_attention_f16");
        eng->pso_est_euler          = mk(@"lk_est_euler_step_f32");

        eng->pso_f0_head            = mk(@"lk_hift_f0_head_f32");
        eng->pso_nsf_bases          = mk(@"lk_hift_nsf_frame_bases_f32");
        eng->pso_nsf_source         = mk(@"lk_hift_nsf_source_f32");
        eng->pso_stft16             = mk(@"lk_stft16_forward_f32");
        eng->pso_istft16_frames     = mk(@"lk_istft16_frames_f32");
        eng->pso_istft16_ola        = mk(@"lk_istft16_ola_clamp_f32");
        eng->pso_snake_f32          = mk(@"lk_snake_f32");
        eng->pso_conv_elu       = mk(@"lk_conv_elu");
        eng->pso_conv_lrelu     = mk(@"lk_conv_lrelu");
        eng->pso_conv_linear    = mk(@"lk_conv_linear");
        eng->pso_conv_silu           = mk(@"lk_conv_silu");
        eng->pso_conv_f16_gelu       = mk(@"lk_conv_f16_gelu");
        eng->pso_conv_f16_to_f32     = mk(@"lk_conv_f16_to_f32");
        eng->pso_qkv_f16             = mk(@"lk_qkv_f16");
        eng->pso_qkv_f32             = mk(@"lk_qkv_f32");
        eng->pso_pos_f32             = mk(@"lk_pos_f32");
        eng->pso_hift_residual       = mk(@"lk_hift_residual");
        eng->pso_hift_toom_input     = mk(@"lk_hift_toom_input");
        eng->pso_hift_toom[0]        = mk(@"lk_hift_toom_2");
        eng->pso_hift_toom[1]        = mk(@"lk_hift_toom_3");
        eng->pso_hift_up             = mk(@"lk_hift_up");
        eng->pso_copy_f32           = mk(@"lk_copy_f32");

        if (!eng->ctx.last_error.empty()) {
            g_last_error = eng->ctx.last_error;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        eng->m4.init(eng->ctx);
        tfmetal::save_archive(eng->ctx);

        const char* disable_bf12 = std::getenv("TF_METAL_DISABLE_BF12");
        eng->bf12_disabled = disable_bf12 && disable_bf12[0] == '1';
        if (!eng->ensure_t3_buffers(g_last_error)) {
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        return (void*)eng;
    }
}

void tf_lk_destroy(void* handle) {
    @autoreleasepool {
        if (!handle) return;
        auto* eng = (LoudkitEngine*)handle;
        tfmetal::destroy_bf12_pool(eng->bf12_pool);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_lk_gpu_gaussian_field(
    void* handle, uint64_t seed, uint32_t stream, int rows, int cols, float* out)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !out || rows <= 0 || cols <= 0) {
            g_last_error = "Invalid arguments to tf_lk_gpu_gaussian_field";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->render_mutex);
        size_t n = (size_t)rows * (size_t)cols;
        id<MTLBuffer> buf = [eng->ctx.device newBufferWithLength:n * sizeof(float)
                                                         options:MTLResourceStorageModeShared];
        if (!buf) {
            g_last_error = "Failed to allocate GPU buffer for gaussian field";
            return 0;
        }
        LkPhiloxParams pp { (uint32_t)(seed & 0xFFFFFFFFULL), (uint32_t)(seed >> 32), stream, rows, cols, 0 };
        id<MTLCommandBuffer> cb = [eng->render_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng->pso_philox_gauss];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc setBytes:&pp length:sizeof(pp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)((cols + 3) / 4), (NSUInteger)rows, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        std::string err;
        if (tfmetal::cb_failed(cb, err)) {
            g_last_error = err;
            return 0;
        }
        std::memcpy(out, buf.contents, n * sizeof(float));
        return 1;
    }
}

// Prepares what quant_mode decodes from and reports the BF12 pool: out[0] matrices, out[1] offered, out[2] escapes.
int tf_lk_bf12_stats(void* handle, int quant_mode, int* out) {
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !out) {
            g_last_error = "Invalid arguments to tf_lk_bf12_stats";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->t3_mutex);
        if (!eng->ensure_bf12(quant_mode)) return 0;
        tfmetal::bf12_pool_stats(eng->bf12_pool, out);
        return 1;
    }
}

// Stage 1: Full native T3 generation with bit-exact FP64 LR-SAMPLER-v1!
// Returns token count (>=0), -1 on error, -2 if cancelled by cancel_cb.
int tf_lk_t3_generate(
    void* handle,
    const int32_t* text_tokens, int n_text,
    const float* speaker_emb,
    const int32_t* cond_prompt_tokens, int n_cond,
    const int32_t* prefix_tokens, int n_prefix,
    uint64_t seed,
    int max_new_tokens,
    int eos_floor,
    double temperature,
    double rep_penalty,
    double min_p,
    const int32_t* silence_ids, int n_silence,
    int observe_eos,
    int quant_mode,     // 0=fp16, 1=bf12 (rounded), 2=q8
    float cfg_weight,   // >0 enables B=2 CFG (Chatterbox)
    int lpc,
    int (*cancel_cb)(void*), void* cancel_ctx,
    int32_t* out_tokens, int out_cap,
    int32_t* out_peak_at,
    double* out_peak_prob,
    double* out_ms)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !speaker_emb || !cond_prompt_tokens || !out_tokens || out_cap <= 0) {
            g_last_error = "Invalid arguments to tf_lk_t3_generate";
            return -1;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->t3_mutex);
        if (!eng->ensure_bf12(quant_mode)) return -1;
        auto t0 = std::chrono::steady_clock::now();

        const int B = (cfg_weight > 0.0f && eng->cfg.t3_cfg_batch >= 2) ? 2 : 1;
        const int V = eng->cfg.t3_speech_vocab;
        const int stop = eng->cfg.t3_stop_speech;
        const bool fused = (eng->cfg.decode_mode == 1);
        const int cap = std::min(max_new_tokens, out_cap);

        std::string err;
        int prefill_len = 0;
        if (!eng->run_t3_prefill_internal(
                text_tokens, n_text, speaker_emb, cond_prompt_tokens, n_cond,
                prefix_tokens, n_prefix, B, lpc, &prefill_len, err)) {
            g_last_error = err;
            return -1;
        }

        std::vector<uint8_t> seen((size_t)V, 0);
        int eff_prefix = n_prefix;
        if (fused && (eff_prefix & 1)) eff_prefix -= 1;
        for (int i = 0; i < eff_prefix; ++i) {
            int pt = prefix_tokens[i];
            if (pt >= 0 && pt < V) seen[(size_t)pt] = 1;
        }

        int peak_at = -1;
        double peak_prob = 0.0;
        std::vector<float> cur_logits((size_t)V);

        auto pull_logits = [&](int cur_step) {
            const float* raw = (const float*)eng->b_t3_logits.contents;
            if (B == 2) {
                const float* lc = raw;
                const float* lu = raw + V;
                const float w1 = 1.0f + cfg_weight;
                for (int i = 0; i < V; ++i) cur_logits[(size_t)i] = w1 * lc[i] - cfg_weight * lu[i];
            } else {
                std::memcpy(cur_logits.data(), raw, (size_t)V * sizeof(float));
            }
            if (cur_step < eos_floor && stop >= 0 && stop < V) {
                cur_logits[(size_t)stop] = -std::numeric_limits<float>::infinity();
            }
        };

        int n_out = 0;
        if (!fused) {
            for (int step = 0; step < cap; ++step) {
                if (cancel_cb && cancel_cb(cancel_ctx)) return -2;
                pull_logits(n_out);
                int tok = lr_sampler_step_fp64(
                    cur_logits.data(), V, seed, n_out, seen.data(), silence_ids, n_silence,
                    temperature, rep_penalty, min_p, stop, eos_floor, observe_eos,
                    &peak_at, &peak_prob, eng->sampler_s_buf, eng->sampler_keep_buf);
                out_tokens[n_out++] = tok;
                if (tok == stop) break;
                if (tok >= 0 && tok < V) seen[(size_t)tok] = 1;
                if (n_out >= cap) break;

                if (!eng->run_t3_decode_slot(tok, 0, false, eff_prefix + step + 1, B, quant_mode, lpc, err)) {
                    g_last_error = err;
                    return -1;
                }
            }
        } else {
            int pair = 0;
            while (n_out < cap) {
                if (cancel_cb && cancel_cb(cancel_ctx)) return -2;
                pull_logits(n_out);
                int tok_a = lr_sampler_step_fp64(
                    cur_logits.data(), V, seed, n_out, seen.data(), silence_ids, n_silence,
                    temperature, rep_penalty, min_p, stop, eos_floor, observe_eos,
                    &peak_at, &peak_prob, eng->sampler_s_buf, eng->sampler_keep_buf);
                out_tokens[n_out++] = tok_a;
                if (tok_a == stop) break;
                if (tok_a >= 0 && tok_a < V) seen[(size_t)tok_a] = 1;
                if (n_out >= cap) break;

                if (!eng->run_t3_head2_step(tok_a, quant_mode, err)) {
                    g_last_error = err;
                    return -1;
                }
                pull_logits(n_out);
                int tok_b = lr_sampler_step_fp64(
                    cur_logits.data(), V, seed, n_out, seen.data(), silence_ids, n_silence,
                    temperature, rep_penalty, min_p, stop, eos_floor, observe_eos,
                    &peak_at, &peak_prob, eng->sampler_s_buf, eng->sampler_keep_buf);
                out_tokens[n_out++] = tok_b;
                if (tok_b == stop) break;
                if (tok_b >= 0 && tok_b < V) seen[(size_t)tok_b] = 1;
                if (n_out >= cap) break;

                if (!eng->run_t3_decode_slot(tok_a, tok_b, true, eff_prefix / 2 + pair + 1, 1, quant_mode, lpc, err)) {
                    g_last_error = err;
                    return -1;
                }
                ++pair;
            }
        }

        if (out_peak_at) *out_peak_at = peak_at;
        if (out_peak_prob) *out_peak_prob = peak_prob;
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return n_out;
    }
}

// Step-by-step T3 API for arbitrary custom Python Samplers:
int tf_lk_t3_prefill(
    void* handle,
    const int32_t* text_tokens, int n_text,
    const float* speaker_emb,
    const int32_t* cond_prompt_tokens, int n_cond,
    const int32_t* prefix_tokens, int n_prefix,
    float cfg_weight,
    int lpc,
    float* out_logits)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !speaker_emb || !cond_prompt_tokens || !out_logits) {
            g_last_error = "Invalid arguments to tf_lk_t3_prefill";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->t3_mutex);
        const int B = (cfg_weight > 0.0f && eng->cfg.t3_cfg_batch >= 2) ? 2 : 1;
        std::string err;
        int prefill_len = 0;
        if (!eng->run_t3_prefill_internal(
                text_tokens, n_text, speaker_emb, cond_prompt_tokens, n_cond,
                prefix_tokens, n_prefix, B, lpc, &prefill_len, err)) {
            g_last_error = err;
            return 0;
        }
        const int V = eng->cfg.t3_speech_vocab;
        const float* raw = (const float*)eng->b_t3_logits.contents;
        if (B == 2) {
            const float w1 = 1.0f + cfg_weight;
            for (int i = 0; i < V; ++i) out_logits[i] = w1 * raw[i] - cfg_weight * raw[V + i];
        } else {
            std::memcpy(out_logits, raw, (size_t)V * sizeof(float));
        }
        return 1;
    }
}

int tf_lk_t3_step(
    void* handle,
    int tok_a, int tok_b, int mode, // mode: 0=single step, 1=head2(tok_a), 2=pair_fuse(tok_a,tok_b)
    int speech_pos,
    int quant_mode,
    float cfg_weight,
    int lpc,
    float* out_logits)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !out_logits) {
            g_last_error = "Invalid arguments to tf_lk_t3_step";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->t3_mutex);
        if (!eng->ensure_bf12(quant_mode)) return 0;
        std::string err;
        bool ok = false;
        if (mode == 1) {
            ok = eng->run_t3_head2_step(tok_a, quant_mode, err);
        } else {
            ok = eng->run_t3_decode_slot(tok_a, tok_b, mode == 2, speech_pos, eng->t3_cur_b, quant_mode, lpc, err);
        }
        if (!ok) {
            g_last_error = err;
            return 0;
        }
        const int V = eng->cfg.t3_speech_vocab;
        const float* raw = (const float*)eng->b_t3_logits.contents;
        if (eng->t3_cur_b == 2 && mode != 1) {
            const float w1 = 1.0f + cfg_weight;
            for (int i = 0; i < V; ++i) out_logits[i] = w1 * raw[i] - cfg_weight * raw[V + i];
        } else {
            std::memcpy(out_logits, raw, (size_t)V * sizeof(float));
        }
        return 1;
    }
}

// Teacher-forced logits: [n_forced + 1, speech_vocab] float32 (exact single & fusion_mtp2!)
int tf_lk_t3_teacher_forced(
    void* handle,
    const int32_t* text_tokens, int n_text,
    const float* speaker_emb,
    const int32_t* cond_prompt_tokens, int n_cond,
    const int32_t* forced_tokens, int n_forced,
    int lpc,
    float* out_logits)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !speaker_emb || !cond_prompt_tokens || !out_logits || n_forced < 0) {
            g_last_error = "Invalid arguments to tf_lk_t3_teacher_forced";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->t3_mutex);
        std::string err;
        const int V = eng->cfg.t3_speech_vocab;
        const int speech_start = 34 + n_text + 2; // index of speech BOS

        if (eng->cfg.decode_mode == 0) {
            int prefill_len = 0;
            if (!eng->run_t3_prefill_internal(
                    text_tokens, n_text, speaker_emb, cond_prompt_tokens, n_cond,
                    forced_tokens, n_forced, 1, lpc, &prefill_len, err,
                    true, out_logits, speech_start)) {
                g_last_error = err;
                return 0;
            }
            return 1;
        }

        // fusion_mtp2 teacher-forced: even rows from speech_head on paired states, odd rows from head2!
        const int n_pairs = n_forced / 2;
        const int n_states = 1 + n_pairs;
        std::vector<float> even_logits((size_t)n_states * V);
        int prefill_len = 0;
        if (!eng->run_t3_prefill_internal(
                text_tokens, n_text, speaker_emb, cond_prompt_tokens, n_cond,
                forced_tokens, n_pairs * 2, 1, lpc, &prefill_len, err,
                true, even_logits.data(), speech_start)) {
            g_last_error = err;
            return 0;
        }
        for (int i = 0; i < n_states; ++i) {
            if (2 * i <= n_forced) {
                std::memcpy(out_logits + (size_t)(2 * i) * V, even_logits.data() + (size_t)i * V, (size_t)V * 4);
            }
        }
        // Odd rows: head2([norm(x[speech_start + j]); speech_emb[forced[2*j]]])
        const int n_first = (n_forced + 1) / 2;
        if (n_first > 0) {
            const int D = eng->cfg.t3_hidden;
            // b_t3_h16 already contains RMSNorm'd states[0..n_states-1] in f16 from run_t3_prefill_internal!
            // Compute RMSNorm to f32 into a shared buffer + concat speech_emb[forced[2*j]] -> head2 GEMM!
            id<MTLBuffer> b_states = [eng->ctx.device newBufferWithLength:(size_t)n_states * D * 4
                                                                  options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cat16 = [eng->ctx.device newBufferWithLength:(size_t)n_first * (2 * D) * 2
                                                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_odd_out = [eng->ctx.device newBufferWithLength:(size_t)n_first * V * 4
                                                                   options:MTLResourceStorageModeShared];
            if (!b_states || !b_cat16 || !b_odd_out) {
                g_last_error = "No memory for the logits of the second head";
                return 0;
            }
            id<MTLCommandBuffer> cb = [eng->t3_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            LkRmsNormParams np { n_states, D, eng->t3_rms_eps, 1 };
            [enc setComputePipelineState:eng->pso_t3_rmsnorm];
            [enc setBuffer:eng->b_t3_x offset:(NSUInteger)speech_start * D * 4 atIndex:0];
            [enc setBuffer:eng->weights.buf offset:eng->t3_norm_w atIndex:1];
            [enc setBuffer:b_states offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_states, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, err)) { g_last_error = err; return 0; }

            const float* st_p = (const float*)b_states.contents;
            const uint16_t* se_p = (const uint16_t*)((const uint8_t*)eng->weights.ptr + eng->t3_speech_emb);
            uint16_t* cat_p = (uint16_t*)b_cat16.contents;
            for (int j = 0; j < n_first; ++j) {
                // Convert f32 state to f16 via __fp16
                __fp16* dst_row = (__fp16*)(cat_p + (size_t)j * (2 * D));
                for (int d = 0; d < D; ++d) dst_row[d] = (__fp16)st_p[(size_t)j * D + d];
                std::memcpy(cat_p + (size_t)j * (2 * D) + D,
                            se_p + (size_t)forced_tokens[2 * j] * D,
                            (size_t)D * 2);
            }
            id<MTLCommandBuffer> cb2 = [eng->t3_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            eng->encode_gemm_f16(enc2, eng->pso_gemm_f16_32x64_f32_nb, tfmetal::M4_EPI_FLOAT,
                                 b_cat16, 0, eng->weights.buf, eng->t3_head2.f16, eng->b_t3_dummy, 0,
                                 b_odd_out, 0, n_first, V, 2 * D, 32, 64);
            [enc2 endEncoding];
            [cb2 commit];
            tfmetal::wait_until_done(cb2);
            if (tfmetal::cb_failed(cb2, err)) { g_last_error = err; return 0; }
            const float* odd_p = (const float*)b_odd_out.contents;
            for (int j = 0; j < n_first; ++j) {
                std::memcpy(out_logits + (size_t)(2 * j + 1) * V, odd_p + (size_t)j * V, (size_t)V * 4);
            }
        }
        return 1;
    }
}

// Stage 2: Conditional Flow Matching Mel Decoder (Conformer FP32 + 1D U-Net FP16)
// Inputs:
//   row_tokens [T_tok] int32 (prompt + query, framed by caller)
//   cond_mel [80, 2*T_tok] float32 (channel-major!)
//   flow_emb [192] float32 (raw unnormalized CAM++ embedding)
// Outputs:
//   out_mel [80, 2*n_query] float32 (channel-major, sliced from prompt_frames)
//   out_mu_opt (optional): [80, 2*T_tok] float32 (channel-major encoder output for Stage 2a verification!)
int tf_lk_flow_decode(
    void* handle,
    const int32_t* row_tokens, int T_tok,
    const float* cond_mel,
    const float* flow_emb,
    uint64_t seed,
    int euler_steps,
    int guidance_mode,     // 0=single_path, 1=cfg_dual_path
    float guidance_rate,
    int prompt_frames,
    int n_query,
    int lpc,
    float* out_mel,
    float* out_mu_opt,
    double* out_enc_ms,
    double* out_est_ms)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !row_tokens || !cond_mel || !flow_emb || !out_mel || T_tok <= 0 || euler_steps <= 0) {
            g_last_error = "Invalid arguments to tf_lk_flow_decode";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->render_mutex);

        const int T_mel = 2 * T_tok;
        if (prompt_frames < 0 || n_query < 0 || prompt_frames + 2 * n_query > T_mel) {
            g_last_error = "Invalid prompt_frames / n_query bounds for T_mel";
            return 0;
        }
        if (!eng->ensure_flow_buffers(T_mel, g_last_error)) return 0;
        auto t0 = std::chrono::steady_clock::now();

        // 1. Copy row_tokens, transpose cond_mel [80, T_mel] -> [T_mel, 80], compute L2-normed spks [80]
        std::memcpy(eng->b_flow_toks.contents, row_tokens, (size_t)T_tok * sizeof(int32_t));
        float* cond_tm = (float*)eng->b_flow_cond.contents;
        for (int t = 0; t < T_mel; ++t) {
            float* dst = cond_tm + (size_t)t * 80;
            for (int c = 0; c < 80; ++c) dst[c] = cond_mel[(size_t)c * T_mel + t];
        }
        {
            double n2 = 0.0;
            for (int i = 0; i < 192; ++i) n2 += (double)flow_emb[i] * (double)flow_emb[i];
            double inv_n = 1.0 / std::max(std::sqrt(n2), 1e-12);
            float emb_n[192];
            for (int i = 0; i < 192; ++i) emb_n[i] = (float)((double)flow_emb[i] * inv_n);
            const uint8_t* wb = (const uint8_t*)eng->weights.ptr;
            const float* sw = (const float*)(wb + eng->flow_spk_w);
            const float* sb = (const float*)(wb + eng->flow_spk_b);
            float* spk_dst = (float*)eng->b_flow_spk.contents;
            for (int o = 0; o < 80; ++o) {
                double acc = (double)sb[o];
                const float* wr = sw + (size_t)o * 192;
                for (int i = 0; i < 192; ++i) acc += (double)wr[i] * (double)emb_n[i];
                spk_dst[o] = (float)acc;
            }
        }

        // 2. Stage 2a: STRICT FP32 Upsampling Conformer Encoder + Philox Prior
        std::vector<id<MTLCommandBuffer>> sent_cbs;
        const bool pace = (lpc > 0);
        id<MTLCommandBuffer> cb = [eng->render_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto flush_enc = [&]() {
            if (!pace) return;
            [enc endEncoding];
            [cb commit];
            sent_cbs.push_back(cb);
            cb = [eng->render_queue commandBuffer];
            enc = [cb computeCommandEncoder];
        };

        // Generate Philox prior x0 [80, T_mel] transposed directly into [T_mel, 80] in b_flow_x!
        {
            LkPhiloxParams pp { (uint32_t)(seed & 0xFFFFFFFFULL), (uint32_t)(seed >> 32), 0u, 80, T_mel, 1 };
            [enc setComputePipelineState:eng->pso_philox_gauss];
            [enc setBuffer:eng->b_flow_x offset:0 atIndex:0];
            [enc setBytes:&pp length:sizeof(pp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)((T_mel + 3) / 4), 80, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }

        // input_embedding -> b_flow_enc_b [T_tok, 512]
        {
            LkFlowEmbParams ep { T_tok, 512 };
            [enc setComputePipelineState:eng->pso_flow_tok_emb];
            [enc setBuffer:eng->b_flow_toks offset:0 atIndex:0];
            [enc setBuffer:eng->weights.buf offset:eng->flow_input_emb atIndex:1];
            [enc setBuffer:eng->b_flow_enc_b offset:LoudkitEngine::kCausalStart atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(128, (NSUInteger)T_tok, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }

        // embed: Linear(512->512) -> LN(1e-5) * sqrt(512) -> b_flow_enc_a, and three rows of zeros for the lookahead
        eng->encode_product(enc, eng->pso_conv_linear, eng->b_flow_enc_b, LoudkitEngine::kCausalStart, eng->flow_enc_embed_w, eng->flow_enc_embed_b,
                            eng->b_flow_enc_a, 0, T_tok, 512, 512, false, 3);
        {
            LkLnScaleParams lp { T_tok, 512, 1e-5f, 22.627416997969522f };
            [enc setComputePipelineState:eng->pso_ln_scale_f32];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:0];
            [enc setBuffer:eng->weights.buf offset:eng->flow_enc_embed_ln_w atIndex:1];
            [enc setBuffer:eng->weights.buf offset:eng->flow_enc_embed_ln_b atIndex:2];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // pos_emb [2*T_tok - 1, 512]
        {
            LkFlowEmbParams rp { T_tok, 512 };
            [enc setComputePipelineState:eng->pso_rel_pos_emb];
            [enc setBuffer:eng->b_flow_pos offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(256, (NSUInteger)LoudkitEngine::position_rows(T_tok), 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }

        // pre_lookahead: LeakyReLU of a convolution over 3 later rows (zeros behind the last one), then x += a causal one
        eng->encode_conv(enc, eng->pso_conv_lrelu, eng->b_flow_enc_a, 0, eng->flow_enc_pre_c1_w, eng->flow_enc_pre_c1_b,
                         eng->b_flow_enc_b, LoudkitEngine::kCausalStart, { T_tok, 512, 512, 4, 1, 1, 0, 0, 0, LK_END_STORE, 0.01f });
        eng->encode_causal_conv(enc, eng->pso_conv_linear, eng->b_flow_enc_b, eng->flow_enc_pre_c2_w, eng->flow_enc_pre_c2_b,
                                eng->b_flow_enc_a, T_tok, 512, 512, 3, true);

        // 6 Conformer blocks @ 25 Hz
        for (int i = 0; i < 6; ++i) {
            eng->encode_conformer_block(enc, eng->flow_enc_blocks[i], eng->b_flow_enc_a, T_tok);
            if ((i & 1) == 1) flush_enc();
        }

        // 2x nearest upsample -> left-pad 4 conv(k=5) -> up_embed (Linear + LN * sqrt(512))
        {
            LkFlowEmbParams up { T_tok, 512 };
            [enc setComputePipelineState:eng->pso_up2_f32];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:0];
            [enc setBuffer:eng->b_flow_enc_b offset:LoudkitEngine::kCausalStart atIndex:1];
            [enc setBytes:&up length:sizeof(up) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(128, (NSUInteger)T_mel, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        eng->encode_causal_conv(enc, eng->pso_conv_linear, eng->b_flow_enc_b, eng->flow_enc_up_conv_w, eng->flow_enc_up_conv_b,
                                eng->b_flow_enc_c, T_mel, 512, 512, 5);
        eng->encode_product(enc, eng->pso_conv_linear, eng->b_flow_enc_c, 0, eng->flow_enc_up_embed_w, eng->flow_enc_up_embed_b,
                            eng->b_flow_enc_a, 0, T_mel, 512, 512);
        {
            LkLnScaleParams lp { T_mel, 512, 1e-5f, 22.627416997969522f };
            [enc setComputePipelineState:eng->pso_ln_scale_f32];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:0];
            [enc setBuffer:eng->weights.buf offset:eng->flow_enc_up_embed_ln_w atIndex:1];
            [enc setBuffer:eng->weights.buf offset:eng->flow_enc_up_embed_ln_b atIndex:2];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T_mel, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        {
            LkFlowEmbParams rp { T_mel, 512 };
            [enc setComputePipelineState:eng->pso_rel_pos_emb];
            [enc setBuffer:eng->b_flow_pos offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(256, (NSUInteger)LoudkitEngine::position_rows(T_mel), 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        flush_enc();

        // 4 Conformer up-blocks @ 50 Hz
        for (int i = 0; i < 4; ++i) {
            eng->encode_conformer_block(enc, eng->flow_enc_up_blocks[i], eng->b_flow_enc_a, T_mel);
            flush_enc();
        }

        // after_norm (eps=1e-5) -> encoder_proj (512 -> 80) -> b_flow_mu [T_mel, 80]
        {
            LkLnScaleParams lp { T_mel, 512, 1e-5f, 1.0f };
            [enc setComputePipelineState:eng->pso_ln_scale_f32];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:0];
            [enc setBuffer:eng->weights.buf offset:eng->flow_enc_after_ln_w atIndex:1];
            [enc setBuffer:eng->weights.buf offset:eng->flow_enc_after_ln_b atIndex:2];
            [enc setBuffer:eng->b_flow_enc_a offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T_mel, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        eng->encode_product(enc, eng->pso_conv_linear, eng->b_flow_enc_a, 0, eng->flow_enc_proj_w, eng->flow_enc_proj_b,
                            eng->b_flow_mu, 0, T_mel, 512, 80);
        [enc endEncoding];
        [cb commit];
        sent_cbs.push_back(cb);
        id<MTLCommandBuffer> cb_enc_first = sent_cbs.front();
        id<MTLCommandBuffer> cb_enc_last  = cb;

        // 3. Stage 2b: Cosine Euler Integration Loop (ALL time projections precomputed zero-sync!)
        std::vector<float> grid((size_t)euler_steps + 1);
        for (int i = 0; i <= euler_steps; ++i) {
            grid[(size_t)i] = (float)(1.0 - std::cos(((double)i / (double)euler_steps) * (M_PI * 0.5)));
        }
        const int max_slots = 64;
        for (int s = 0; s < std::min(euler_steps, max_slots); ++s) {
            eng->precompute_est_time_projections(grid[(size_t)s], s);
        }

        const size_t est_cb_start = sent_cbs.size();
        for (int s = 0; s < euler_steps; ++s) {
            float t_cur = grid[(size_t)s];
            float dt = grid[(size_t)(s + 1)] - t_cur;
            int slot = s % max_slots;
            if (s >= max_slots) {
                id<MTLCommandBuffer> prev = sent_cbs.back();
                sent_cbs.pop_back();
                tfmetal::wait_until_done(prev);
                std::string err;
                if (tfmetal::cb_chain_failed(prev, sent_cbs, err)) { eng->drop_flow_buffers(); g_last_error = err; return 0; }
                eng->precompute_est_time_projections(t_cur, slot);
            }

            eng->encode_estimator_pass(T_mel, 0, slot, eng->b_flow_v_cond, lpc, sent_cbs);
            if (guidance_mode == 1) {
                eng->encode_estimator_pass(T_mel, 1, slot, eng->b_flow_v_uncond, lpc, sent_cbs);
            }

            id<MTLCommandBuffer> cb_eu = [eng->render_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc_eu = [cb_eu computeCommandEncoder];
            LkEulerParams ep {
                T_mel * 80,
                dt,
                (guidance_mode == 1) ? (1.0f + guidance_rate) : 1.0f,
                (guidance_mode == 1) ? (-guidance_rate) : 0.0f
            };
            [enc_eu setComputePipelineState:eng->pso_est_euler];
            [enc_eu setBuffer:eng->b_flow_x offset:0 atIndex:0];
            [enc_eu setBuffer:eng->b_flow_v_cond offset:0 atIndex:1];
            [enc_eu setBuffer:(guidance_mode == 1 ? eng->b_flow_v_uncond : eng->b_flow_v_cond) offset:0 atIndex:2];
            [enc_eu setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc_eu dispatchThreads:MTLSizeMake((NSUInteger)(T_mel * 80), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc_eu endEncoding];
            [cb_eu commit];
            sent_cbs.push_back(cb_eu);
        }

        id<MTLCommandBuffer> cb_est_first = (est_cb_start < sent_cbs.size()) ? sent_cbs[est_cb_start] : nil;
        id<MTLCommandBuffer> final_cb = sent_cbs.back();
        sent_cbs.pop_back();
        tfmetal::wait_until_done(final_cb);
        std::string err;
        if (tfmetal::cb_chain_failed(final_cb, sent_cbs, err)) {
            eng->drop_flow_buffers();
            g_last_error = err;
            return 0;
        }
        const double total_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double enc_gpu_ms = (cb_enc_last.GPUEndTime > cb_enc_first.GPUStartTime)
            ? (cb_enc_last.GPUEndTime - cb_enc_first.GPUStartTime) * 1000.0 : 0.0;
        const double est_gpu_ms = (cb_est_first && final_cb.GPUEndTime > cb_est_first.GPUStartTime)
            ? (final_cb.GPUEndTime - cb_est_first.GPUStartTime) * 1000.0 : std::max(0.0, total_wall_ms - enc_gpu_ms);
        if (out_enc_ms) *out_enc_ms = enc_gpu_ms;
        if (out_est_ms) *out_est_ms = est_gpu_ms;

        if (out_mu_opt) {
            const float* mu_tm = (const float*)eng->b_flow_mu.contents;
            for (int t = 0; t < T_mel; ++t) {
                for (int c = 0; c < 80; ++c) out_mu_opt[(size_t)c * T_mel + t] = mu_tm[(size_t)t * 80 + c];
            }
        }

        // Transpose sliced mel [prompt_frames .. prompt_frames + 2*n_query, 80] -> [80, 2*n_query]
        const int n_out_f = 2 * n_query;
        const float* x_tm = (const float*)eng->b_flow_x.contents;
        for (int t = 0; t < n_out_f; ++t) {
            const float* src = x_tm + (size_t)(prompt_frames + t) * 80;
            for (int c = 0; c < 80; ++c) {
                out_mel[(size_t)c * n_out_f + t] = src[c];
            }
        }
        return 1;
    }
}

// Stage 3: HiFT Vocoder (STRICT FP32!)
// Inputs:
//   mel [80, n_frames] float32 (channel-major)
//   padded_frames: frame width to pad/truncate mel to before vocoding (>= 1)
//   seed: vocoder stage seed
// Outputs:
//   out_wav [min(n_frames, padded_frames) * 480] float32
int tf_lk_vocode(
    void* handle,
    const float* mel, int n_frames,
    int padded_frames,
    uint64_t seed,
    int lpc,
    float* out_wav,
    double* out_ms)
{
    @autoreleasepool {
        g_last_error.clear();
        if (!handle || !mel || !out_wav || n_frames <= 0 || padded_frames <= 0) {
            g_last_error = "Invalid arguments to tf_lk_vocode";
            return 0;
        }
        auto* eng = (LoudkitEngine*)handle;
        std::lock_guard<std::mutex> lock(eng->render_mutex);
        auto t0 = std::chrono::steady_clock::now();

        const int T = padded_frames;
        const int kept = std::min(n_frames, T);
        const int N_wav = T * 480;
        const int N_stft = N_wav / 4 + 1;
        if (!eng->ensure_voc_buffers(T, g_last_error)) return 0;

        // 1. Transpose & zero-pad mel [80, n_frames] -> b_voc_mel [T + kVocZeroRows, 80]
        float* mel_tm = (float*)((char*)eng->b_voc_mel.contents + LoudkitEngine::kVocMelStart);
        for (int t = 0; t < kept; ++t) {
            float* dst = mel_tm + (size_t)t * 80;
            for (int c = 0; c < 80; ++c) dst[c] = mel[(size_t)c * n_frames + t];
        }
        std::memset(mel_tm + (size_t)kept * 80, 0, (size_t)(T - kept + LoudkitEngine::kVocZeroRows) * 80 * sizeof(float));

        // 2. Compute exact FP64 harmonic phase offsets [9] (phase[0]=0, phase[1..8] from Philox stream 0!)
        {
            float* ph = (float*)eng->b_voc_phase.contents;
            ph[0] = 0.0f;
            uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFULL);
            uint32_t k1 = (uint32_t)(seed >> 32);
            uint32_t b0[4], b1[4];
            philox_4x32_10_cpu(0u, 0u, 0u, 0u, k0, k1, b0);
            philox_4x32_10_cpu(1u, 0u, 0u, 0u, k0, k1, b1);
            for (int i = 0; i < 4; ++i) {
                double u0 = ((double)b0[i] + 0.5) / 4294967296.0;
                double u1 = ((double)b1[i] + 0.5) / 4294967296.0;
                ph[1 + i] = (float)((u0 * 2.0 - 1.0) * M_PI);
                ph[5 + i] = (float)((u1 * 2.0 - 1.0) * M_PI);
            }
        }

        std::vector<id<MTLCommandBuffer>> sent_cbs;
        const bool pace = (lpc > 0);
        id<MTLCommandBuffer> cb = [eng->render_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        auto flush_voc = [&]() {
            if (!pace) return;
            [enc endEncoding];
            [cb commit];
            sent_cbs.push_back(cb);
            cb = [eng->render_queue commandBuffer];
            enc = [cb computeCommandEncoder];
        };

        // 3. F0 predictor: 5x Conv1d(k=3, pad=1) + ELU -> classifier Linear(512->1) + abs()
        for (int k = 0; k < 5; ++k)
            eng->encode_conv(enc, eng->pso_conv_elu, k ? eng->b_voc_act[1 - k % 2] : eng->b_voc_mel, k ? LoudkitEngine::kVocActStart : LoudkitEngine::kVocMelStart,
                             eng->voc_f0_w[k], eng->voc_f0_b[k], eng->b_voc_act[k % 2], LoudkitEngine::kVocActStart, eng->vocoder_conv(T, k ? 512 : 80, 512, 3));
        [enc setComputePipelineState:eng->pso_f0_head];
        [enc setBuffer:eng->b_voc_act[0] offset:LoudkitEngine::kVocActStart atIndex:0];
        [enc setBuffer:eng->weights.buf offset:eng->voc_f0_cls_w atIndex:1];
        [enc setBuffer:eng->weights.buf offset:eng->voc_f0_cls_b atIndex:2];
        [enc setBuffer:eng->b_voc_f0 offset:0 atIndex:3];
        [enc setBytes:&T length:sizeof(T) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // 4. Bit-exact FP32 9-harmonic NSF source + Philox noise (streams 1 & 2) + 16-pt Forward STFT
        LkNsfParams np { T, 480, 1.0f / (float)eng->cfg.sample_rate, (uint32_t)(seed & 0xFFFFFFFFULL), (uint32_t)(seed >> 32), 1u };
        [enc setComputePipelineState:eng->pso_nsf_bases];
        [enc setBuffer:eng->b_voc_f0 offset:0 atIndex:0];
        [enc setBuffer:eng->b_voc_fbase offset:0 atIndex:1];
        [enc setBytes:&np length:sizeof(np) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:eng->pso_nsf_source];
        [enc setBuffer:eng->b_voc_f0 offset:0 atIndex:0];
        [enc setBuffer:eng->b_voc_fbase offset:0 atIndex:1];
        [enc setBuffer:eng->b_voc_phase offset:0 atIndex:2];
        [enc setBuffer:eng->weights.buf offset:eng->voc_ms_w atIndex:3];
        [enc setBuffer:eng->weights.buf offset:eng->voc_ms_b atIndex:4];
        [enc setBuffer:eng->b_voc_source offset:0 atIndex:5];
        [enc setBytes:&np length:sizeof(np) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(4 * T), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        LkStft16Params sp16 { N_wav, N_stft };
        [enc setComputePipelineState:eng->pso_stft16];
        [enc setBuffer:eng->b_voc_source offset:0 atIndex:0];
        [enc setBuffer:eng->b_voc_stft offset:LoudkitEngine::kVocStftStart atIndex:1];
        [enc setBytes:&sp16 length:sizeof(sp16) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(N_stft + LoudkitEngine::kVocZeroRows), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 5. LeakyReLU(0.1) of conv_pre (k=7) -> b_voc_act[0] [T, 512]
        eng->encode_conv(enc, eng->pso_conv_lrelu, eng->b_voc_mel, LoudkitEngine::kVocMelStart, eng->voc_conv_pre_w, eng->voc_conv_pre_b,
                         eng->b_voc_act[0], LoudkitEngine::kVocActStart, eng->vocoder_conv(T, 80, 512, 7, 0.1f));
        flush_voc();

        // 6. Three upsampling + source tap + MRF ResBlock stages!
        int T_cur = T;
        for (int i = 0; i < 3; ++i) {
            const HiftUp& up = kHiftUps[i];
            const int c_out = up.C_out;
            const int reflect_left = (i == 2) ? 1 : 0;
            const int T_raw = (T_cur - 1) * up.stride - 2 * up.pad + up.K;
            const int T_out = T_raw + reflect_left;

            // a) ConvTranspose1d of b_voc_act[0] -> b_voc_x [T_out, c_out]
            {
                HiftUpParams p { T_out, up.C_in, c_out, up.taps(), up.stride, up.pad, reflect_left };
                [enc setComputePipelineState:eng->pso_hift_up];
                [enc setBuffer:eng->b_voc_act[0] offset:LoudkitEngine::kVocActStart atIndex:0];
                [enc setBuffer:eng->weights.buf offset:eng->voc_up_w[i] atIndex:1];
                [enc setBuffer:eng->weights.buf offset:eng->voc_up_b[i] atIndex:2];
                [enc setBuffer:eng->b_voc_x offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                eng->dispatch_tiles(enc, c_out, (T_raw - 1 + up.pad) / up.stride + 1, up.stride);
            }

            // b) b_voc_tap = source_downs[i](s_stft), and its Snake for c)
            const HiftDown& down = kHiftDowns[i];
            const LkConvParams dp { T_out, 18, c_out, down.K, 1, down.stride, down.pad, 0, 0, LK_END_SNAKE, 0.0f };
            eng->encode_hift_residual(enc, dp, eng->b_voc_stft, LoudkitEngine::kVocStftStart, eng->voc_sd_w[i], eng->voc_sd_b[i],
                                      eng->voc_srb[i].a1[0], eng->b_voc_tap, eng->b_voc_tap);

            // c) b_voc_x += source_resblocks[i](b_voc_tap), and its Snake for d)
            const HiftResBlockOff* rb = &eng->voc_rb[i * 3];
            eng->encode_hift_resblock(enc, eng->voc_srb[i], eng->b_voc_tap, eng->b_voc_x, T_out, true, LK_END_SNAKE, rb[0].a1[0]);
            flush_voc();

            // d) MRF: b_voc_act[0] = LeakyReLU((rb0(x) + rb1(x) + rb2(x)) / 3)
            for (int j = 0; j < 3; ++j) {
                if (j > 0) eng->encode_hift_snake(enc, eng->b_voc_x, rb[j].a1[0], T_out, c_out);
                eng->encode_hift_resblock(enc, rb[j], eng->b_voc_x, eng->b_voc_rb_acc, T_out, j > 0,
                                          j < 2 ? LK_END_STORE : LK_END_MEAN, 0, i < 2 ? 0.1f : 0.01f);
                flush_voc();
            }
            T_cur = T_out;
        }

        // 7. conv_post(64->18, k=7, pad=3) -> 16-pt iSTFT + clamp(-0.99, 0.99)
        eng->encode_conv(enc, eng->pso_conv_linear, eng->b_voc_act[0], LoudkitEngine::kVocActStart, eng->voc_conv_post_w, eng->voc_conv_post_b,
                         eng->b_voc_post, 0, eng->vocoder_conv(T_cur, 64, 20, 7));

        [enc setComputePipelineState:eng->pso_istft16_frames];
        [enc setBuffer:eng->b_voc_post offset:0 atIndex:0];
        [enc setBuffer:eng->b_voc_iframes offset:0 atIndex:1];
        [enc setBytes:&sp16 length:sizeof(sp16) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N_stft, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:eng->pso_istft16_ola];
        [enc setBuffer:eng->b_voc_iframes offset:0 atIndex:0];
        [enc setBuffer:eng->b_voc_wav offset:0 atIndex:1];
        [enc setBytes:&sp16 length:sizeof(sp16) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N_wav, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        std::string err;
        if (tfmetal::cb_chain_failed(cb, sent_cbs, err)) {
            eng->drop_voc_buffers();
            g_last_error = err;
            return 0;
        }

        const int out_samples = kept * 480;
        std::memcpy(out_wav, eng->b_voc_wav.contents, (size_t)out_samples * sizeof(float));
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return 1;
    }
}

} // extern "C"
