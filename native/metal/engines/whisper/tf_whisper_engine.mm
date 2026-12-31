// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Whisper + Reusable Transformer Decoder Engine (ObjC++)
// Zero PyTorch / MLX / CTranslate2 / CoreML — macOS Metal + MetalPerformanceShaders + Foundation only.
//
// Features:
//   - Config-driven for ALL Whisper models: tiny, base, small, medium, large-v3-turbo, distil-large-v3, large-v3
//     (and reusable Transformer decoder kernels parameterized for Moonshine / Florence-2)
//   - GPU Exact Whisper Log-Mel Spectrogram (400-pt 20x20 Cooley-Tukey DFT, 80 or 128 Slaney bins)
//   - Apple MPSMatrixMultiplication FP16 encoder GEMMs (direct fp16*fp16->fp32 beta=1.0 residual!)
//   - SRAM-tiled simdgroup_matrix FlashAttention-2 (Dh<=64, ZERO O(T^2) DRAM!)
//   - Precomputed per-window cross-attention xK/xV (FP16 or Q8_g32 for 2x decode BW cut)
//   - Zero-sync K-steps-per-encoder GPU autoregressive decoder (Greedy B=1 AND GPU Beam-5 B=5!)
//   - Interactive 60 Hz UI guardrail via layers_per_commit=1..2 pipelining

#import "tf_metal_core.h"
#include "tf_transformer_dec_state.h"
#include "tf_whisper_rank.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

constexpr int kMaxBeams  = tfmetal::kDecMaxBeams;
constexpr int kMaxDecCtx = tfmetal::kDecMaxCtx;
constexpr int kMaxFinHyp = tfmetal::kDecMaxFinHyp;
constexpr int kXAttnSplit = tfmetal::kDecXAttnSplit;

struct NormParams       { int M, D; float eps; };
struct WhMelParams      { int n_samples, right_pad, n_frames, n_mels; };
struct Im2ColMelParams  { int n_mels, n_frames, seek, valid_len; };
struct BiasActParams    { int M, N, act_type; };
struct Im2ColConv2Params{ int T_in, T_out, D; };
struct Conv2EpiParams   { int T, D, act_type; };
struct AddBiasParams    { int M, D; };
struct PrefillQkvParams { int L, D, H, Dh, max_ctx; };
struct EncQkvParams     { int T, D, H, Dh, add_bias; };
struct FlashAttnParams  { int T, D, H, Dh; float scale; };

struct DecEmbedParams   { int D, M, pos_offset, pos_type, is_prefill; };
struct DecNormParams    { int D, M, norm_type, is_prefill; float eps; };
struct DecGemvParams    { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off; };
struct DecBf12Params    { DecGemvParams base; int n_esc; int pad0; };
struct DecLnGemvParams  { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off, norm_type; float eps; };
struct SelfAttnParams   { int D, H, Dh, max_ctx, is_prefill, M; float scale; };
struct CrossAttnParams  { int D, H, Dh, enc_len, is_prefill, M, xkv_q8; float scale; };
struct SotProbParams    { int vocab, no_speech_id; };
struct FilterParams     { int vocab; };

using DecState = tfmetal::DecState;

struct EncLayerOff {
    NSUInteger attn_ln_w, attn_ln_b;
    NSUInteger qkv_w, qkv_b;
    NSUInteger out_w, out_b;
    NSUInteger mlp_ln_w, mlp_ln_b;
    NSUInteger fc1_w, fc1_b;
    NSUInteger fc2_w, fc2_b;
};

struct DecLayerOff {
    NSUInteger sa_ln_w, sa_ln_b;
    NSUInteger sa_qkv_f16, sa_qkv_q8, sa_qkv_s8, sa_qkv_q4, sa_qkv_s4, sa_qkv_b;
    NSUInteger sa_out_f16, sa_out_q8, sa_out_s8, sa_out_q4, sa_out_s4, sa_out_b;
    NSUInteger xa_ln_w, xa_ln_b;
    NSUInteger xa_q_f16, xa_q_q8, xa_q_s8, xa_q_b;
    NSUInteger xa_kv_f16, xa_kv_b;
    NSUInteger xa_out_f16, xa_out_q8, xa_out_s8, xa_out_b;
    NSUInteger mlp_ln_w, mlp_ln_b;
    NSUInteger fc1_f16, fc1_q8, fc1_s8, fc1_q4, fc1_s4, fc1_b;
    NSUInteger fc2_f16, fc2_q8, fc2_s8, fc2_q4, fc2_s4, fc2_b;
};

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::stringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

// Lightweight JSON key extractor for our well-structured .tfw.json
static bool parse_tfw_json(
    const std::string& json_path,
    std::unordered_map<std::string, int>& cfg_ints,
    double& cfg_eps,
    bool& has_q4,
    std::unordered_map<std::string, NSUInteger>& offsets)
{
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) { g_last_error = "Failed to read metadata json: " + json_path; return false; }
        NSError* err = nil;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (!root || ![root isKindOfClass:[NSDictionary class]]) {
            g_last_error = "Invalid JSON in " + json_path;
            return false;
        }
        has_q4 = [root[@"has_q4"] boolValue];
        NSDictionary* cfg = root[@"config"];
        for (NSString* k in cfg) {
            std::string ks([k UTF8String]);
            if (ks == "eps") cfg_eps = [cfg[k] doubleValue];
            else cfg_ints[ks] = [cfg[k] intValue];
        }
        NSDictionary* offs = root[@"offsets"];
        for (NSString* k in offs) {
            offsets[std::string([k UTF8String])] = (NSUInteger)[offs[k] unsignedLongLongValue];
        }
        return true;
    }
}

struct WhisperEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;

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
    NSUInteger o_hann, o_mel_fb, o_dft20_cos, o_dft20_sin, o_tw400_cos, o_tw400_sin;
    NSUInteger o_conv1_w, o_conv1_b, o_conv2_w, o_conv2_b, o_enc_pos, o_enc_ln_w, o_enc_ln_b;
    std::vector<EncLayerOff> enc_L;
    NSUInteger o_tok_f16, o_tok_q8, o_tok_s8, o_dec_pos, o_dec_ln_w, o_dec_ln_b;
    std::vector<DecLayerOff> dec_L;

    // Pre-built MPSMatrix wrappers for FP16 encoder + cross-KV weights
    MPSMatrix* m_conv1_w = nil;
    MPSMatrix* m_conv2_w = nil;
    std::vector<MPSMatrix*> m_enc_qkv, m_enc_out, m_enc_fc1, m_enc_fc2;
    std::vector<MPSMatrix*> m_dec_xkv;
    std::vector<MPSMatrix*> m_dec_sa_qkv, m_dec_sa_out, m_dec_xa_q, m_dec_xa_out, m_dec_fc1, m_dec_fc2;

    // Pre-built MPSMatrixMultiplication ops (reused across calls -> zero alloc!)
    MPSMatrixMultiplication* mm_conv1 = nil;
    MPSMatrixMultiplication* mm_conv2 = nil;
    MPSMatrixMultiplication* mm_enc_qkv = nil;
    MPSMatrixMultiplication* mm_enc_out_res = nil; // fp16*fp16 -> fp32 with beta=1.0!
    MPSMatrixMultiplication* mm_enc_fc1 = nil;
    MPSMatrixMultiplication* mm_enc_fc2_res = nil; // fp16*fp16 -> fp32 with beta=1.0!
    MPSMatrixMultiplication* mm_dec_xkv = nil;

    // Pipelines: common + encoder
    id<MTLComputePipelineState> pso_ln_f16 = nil;
    id<MTLComputePipelineState> pso_mel_stft = nil;
    id<MTLComputePipelineState> pso_mel_max1 = nil;
    id<MTLComputePipelineState> pso_mel_max2 = nil;
    id<MTLComputePipelineState> pso_mel_norm = nil;
    id<MTLComputePipelineState> pso_im2col_mel = nil;
    id<MTLComputePipelineState> pso_bias_gelu = nil;
    id<MTLComputePipelineState> pso_im2col_conv2 = nil;
    id<MTLComputePipelineState> pso_conv2_epi = nil;
    id<MTLComputePipelineState> pso_add_bias_f32 = nil;
    id<MTLComputePipelineState> pso_enc_qkv_split = nil;
    id<MTLComputePipelineState> pso_enc_flash_attn = nil;
    id<MTLComputePipelineState> pso_xkv_split_f16 = nil;
    id<MTLComputePipelineState> pso_xkv_split_q8 = nil;
    id<MTLComputePipelineState> pso_cast_f16 = nil;
    id<MTLComputePipelineState> pso_prefill_qkv_split = nil;
    id<MTLComputePipelineState> pso_f16_bias_to_f32 = nil;

    // Pipelines: reusable Transformer decoder
    id<MTLComputePipelineState> pso_dec_embed = nil;
    id<MTLComputePipelineState> pso_dec_norm = nil;
    id<MTLComputePipelineState> pso_dec_self_attn = nil;
    id<MTLComputePipelineState> pso_dec_xattn_reduce = nil;
    id<MTLComputePipelineState> pso_sot_prob = nil;
    id<MTLComputePipelineState> pso_filter_topk = nil;
    id<MTLComputePipelineState> pso_beam_commit = nil;

    // Specialized by beam_cap_idx (0 => CAP=1, 1 => CAP=5, 2 => CAP=8) and has_bias (0/1)
    id<MTLComputePipelineState> pso_gemv_q8[3][2];
    id<MTLComputePipelineState> pso_gemv_f16[3][2];
    id<MTLComputePipelineState> pso_gemv_bf12[3][2];
    id<MTLComputePipelineState> pso_gemv_q4[3][2];
    id<MTLComputePipelineState> pso_ln_gemv_q8[3][2];
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    id<MTLComputePipelineState> pso_xattn_split[3];

    // Lazy BF12 decoder weight pool. It holds only matrices that lose no FP16 bit, the others run in FP16.
    tfmetal::Bf12Pool bf12_pool;
    std::unordered_map<NSUInteger, size_t> bf12_index;

    // Audio & Mel GPU buffers (dynamic growth for arbitrary long audio!)
    int cap_audio = 0;
    int cap_mel_frames = 0;
    int last_mel_frames = 0;
    id<MTLBuffer> b_audio = nil;        // Shared
    id<MTLBuffer> b_mel_full = nil;     // Private [n_mels, cap_mel_frames] fp32
    id<MTLBuffer> b_mel_pmax = nil;     // Private [256] fp32
    id<MTLBuffer> b_mel_gmax = nil;     // Private [1] fp32
    id<MTLBuffer> b_mel_ext = nil;      // Shared  [n_mels, 3000] fp32 (for external mel upload)

    // Encoder Private GPU buffers (fixed size for 30s = 3000 -> 1500 frames)
    id<MTLBuffer> b_col1 = nil;         // [3000, 3*n_mels] fp16
    id<MTLBuffer> b_conv1_out = nil;    // [3000, D] fp16
    id<MTLBuffer> b_col2 = nil;         // [1500, 3*D] fp16
    id<MTLBuffer> b_conv2_out = nil;    // [1500, D] fp16
    id<MTLBuffer> b_res = nil;          // [1500, D] fp32
    id<MTLBuffer> b_xnorm = nil;        // [1500, D] fp16
    id<MTLBuffer> b_ff = nil;           // [1500, max(3*D, d_ff)] fp16
    id<MTLBuffer> b_enc_Q = nil;        // [H, 1500, Dh] fp16
    id<MTLBuffer> b_enc_K = nil;        // [H, 1500, Dh] fp16
    id<MTLBuffer> b_enc_V = nil;        // [H, 1500, Dh] fp16
    id<MTLBuffer> b_attn_out = nil;     // [1500, D] fp16
    id<MTLBuffer> b_enc_out = nil;      // [1500, D] fp16 (post ln_post)

    // Precomputed cross-attention xK, xV for ALL decoder layers
    // FP16: [n_dec, H, 1500, Dh] fp16; Q8: [n_dec, H, 1500, Dh] int8 + [n_dec, H, 1500, 2] fp16 scales
    id<MTLBuffer> b_xK_f16 = nil, b_xV_f16 = nil;
    id<MTLBuffer> b_xK_q8  = nil, b_xK_s8  = nil;
    id<MTLBuffer> b_xV_q8  = nil, b_xV_s8  = nil;
    size_t xkv_f16_layer_bytes = 0;
    size_t xkv_q8_layer_bytes  = 0;
    size_t xkv_s8_layer_bytes  = 0;

    // Decoder Private GPU buffers
    // Self-attn KV cache: [n_dec, kMaxBeams, H, kMaxDecCtx, Dh] fp16
    id<MTLBuffer> b_self_K = nil, b_self_V = nil;
    size_t self_kv_layer_bytes = 0;

    // Decoder activations (sized for max(kMaxBeams, kMaxDecCtx) rows for batched prefill!)
    id<MTLBuffer> b_dec_res = nil;      // [kMaxDecCtx, D] fp32
    id<MTLBuffer> b_dec_norm = nil;     // [kMaxDecCtx, D] fp32
    id<MTLBuffer> b_dec_q = nil;        // [kMaxDecCtx, D] fp32
    id<MTLBuffer> b_dec_attn = nil;     // [kMaxDecCtx, D] fp32
    id<MTLBuffer> b_dec_ff = nil;       // [kMaxDecCtx, d_ff] fp32
    id<MTLBuffer> b_xattn_part = nil;   // [kMaxDecCtx, H, XATTN_SPLIT, 66] fp32
    id<MTLBuffer> b_logits = nil;       // [kMaxBeams, vocab] fp32 (Private)
    id<MTLBuffer> b_sot_logits = nil;   // [vocab] fp32 (Private)
    id<MTLBuffer> b_cand_lp = nil;      // [kMaxBeams * 16] fp32 (Private)
    id<MTLBuffer> b_cand_tok = nil;     // [kMaxBeams * 16] int (Private)

    // Small Shared control buffers
    id<MTLBuffer> b_state = nil;        // sizeof(DecState)
    id<MTLBuffer> b_prompt = nil;       // [kMaxDecCtx] int
    id<MTLBuffer> b_sup_mask = nil;     // [vocab] uint8_t
    id<MTLBuffer> b_no_speech = nil;    // [1] float

    // Scratch MPSMatrix wrappers for encoder buffers
    MPSMatrix *m_col1 = nil, *m_conv1_out = nil, *m_col2 = nil, *m_conv2_out = nil;
    MPSMatrix *m_xnorm = nil, *m_qkv_out = nil, *m_attn_out = nil, *m_res_f32 = nil;
    MPSMatrix *m_ff_fc1 = nil, *m_enc_out_buf = nil, *m_xkv_tmp = nil;

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    MPSMatrix* wrap_buf(id<MTLBuffer> buf, NSUInteger offset, int rows, int cols, MPSDataType dt) {
        NSUInteger elem = (dt == MPSDataTypeFloat16) ? 2 : 4;
        NSUInteger rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)cols dataType:dt];
        // Note: if rows*cols is contiguous & cols*elem == rb (always true for D%16==0), exact stride!
        if (rb < (NSUInteger)cols * elem) rb = (NSUInteger)cols * elem;
        MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                       columns:(NSUInteger)cols
                                                                      rowBytes:rb
                                                                      dataType:dt];
        return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:d];
    }

    bool init(const std::string& common_msl, const std::string& whisper_msl, const std::string& dec_msl, const std::string& tfw_path) {
        std::unordered_map<std::string, int> ci;
        double ceps = 1e-5;
        if (!parse_tfw_json(tfw_path + ".json", ci, ceps, has_q4, offsets)) return false;

        n_mels      = ci["n_mels"];
        n_audio_ctx = ci["n_audio_ctx"];
        D           = ci["n_audio_state"];
        H           = ci["n_audio_head"];
        Dh          = ci["d_head"];
        d_ff        = ci["d_ff"];
        n_enc       = ci["n_audio_layer"];
        n_dec       = ci["n_text_layer"];
        vocab       = ci["n_vocab"];
        n_text_ctx  = ci["n_text_ctx"];
        act_type    = ci["act_type"];
        pos_type    = ci["pos_type"];
        norm_type   = ci["norm_type"];
        eps         = (float)ceps;

        // Read & combine MSL sources (common + whisper + decoder, stripping duplicate #include)
        std::string s_common  = read_text_file(common_msl);
        std::string s_whisper = read_text_file(whisper_msl);
        std::string s_dec     = read_text_file(dec_msl);
        if (s_common.empty() || s_whisper.empty() || s_dec.empty()) {
            g_last_error = "Failed to read one of the .metal source files";
            return false;
        }
        // Strip leading #include / using namespace lines from s_whisper and s_dec when concatenating?
        // Actually MSL allows repeated #include <metal_stdlib> and using namespace metal; cleanly,
        // EXCEPT function_constant indices 0 and 1 collide between tf_metal_common.metal (EPI, HAS_BIAS)
        // and tf_transformer_dec.metal (DEC_BEAM_CAP, DEC_HAS_BIAS)!
        // Solution: compile TWO libraries (lib_enc = common + whisper, lib_dec = dec) OR rename constants!
        //Wait: tfmetal::Context holds 1 lib — even cleaner: compile lib_dec separately into a second Context OR
        // better yet, since tf_whisper_engine only needs layernorm_f32_to_f16 from common (which doesn't use EPI),
        // let's check: in MSL, two function_constants with the SAME index (0, 1) in one translation unit is a compile error!
        // So let's compile lib_enc (common + whisper) in ctx and lib_dec (dec) in ctx_dec, sharing the SAME device, queue, and binary archive!
        return init_metal_and_buffers(s_common, s_whisper, s_dec, tfw_path);
    }

    tfmetal::Context ctx_dec; // shares device, queue, archive with ctx!

    bool init_metal_and_buffers(
        const std::string& s_common,
        const std::string& s_whisper,
        const std::string& s_dec,
        const std::string& tfw_path)
    {
        std::string src_enc = s_common + "\n" + s_whisper;
        uint64_t h_enc = fnv1a64(src_enc);
        uint64_t h_dec = fnv1a64(s_dec);

        char enc_name[64], dec_name[64];
        snprintf(enc_name, sizeof(enc_name), "wh_enc_%016llx.metallib", (unsigned long long)h_enc);
        snprintf(dec_name, sizeof(dec_name), "wh_dec_%016llx.metallib", (unsigned long long)h_dec);
        const std::string arch_enc = tfmetal::archive_cache_path(enc_name);
        const std::string arch_dec = tfmetal::archive_cache_path(dec_name);

        if (!tfmetal::init_context(ctx, src_enc, arch_enc)) {
            g_last_error = "Encoder MSL compile failed: " + ctx.last_error;
            return false;
        }
        m4.init(ctx);
        if (!tfmetal::init_context(ctx_dec, s_dec, arch_dec)) {
            g_last_error = "Decoder MSL compile failed: " + ctx_dec.last_error;
            return false;
        }
        // Share command queue so encoder & decoder synchronize seamlessly on the same GPU queue!
        ctx_dec.queue = ctx.queue;

        if (!tfmetal::mmap_weights(ctx, tfw_path, weights)) {
            g_last_error = "mmap weights failed: " + ctx.last_error;
            return false;
        }

        // Build pipelines
        pso_ln_f16         = tfmetal::make_pipeline(ctx, @"layernorm_f32_to_f16");
        pso_mel_stft       = tfmetal::make_pipeline(ctx, @"wh_mel_stft");
        pso_mel_max1       = tfmetal::make_pipeline(ctx, @"wh_mel_max_stage1");
        pso_mel_max2       = tfmetal::make_pipeline(ctx, @"wh_mel_max_stage2");
        pso_mel_norm       = tfmetal::make_pipeline(ctx, @"wh_mel_norm_inplace");
        pso_im2col_mel     = tfmetal::make_pipeline(ctx, @"wh_im2col_mel");
        pso_bias_gelu      = tfmetal::make_pipeline(ctx, @"wh_bias_gelu_f16_inplace");
        pso_im2col_conv2   = tfmetal::make_pipeline(ctx, @"wh_im2col_conv2");
        pso_conv2_epi      = tfmetal::make_pipeline(ctx, @"wh_conv2_epilogue_pos");
        pso_add_bias_f32   = tfmetal::make_pipeline(ctx, @"wh_add_bias_f32_inplace");
        pso_enc_qkv_split  = tfmetal::make_pipeline(ctx, @"wh_enc_qkv_split");
        pso_enc_flash_attn = tfmetal::make_pipeline(ctx, @"wh_enc_flash_attn_d64");
        pso_xkv_split_f16     = tfmetal::make_pipeline(ctx, @"wh_xkv_split_f16");
        pso_xkv_split_q8      = tfmetal::make_pipeline(ctx, @"wh_xkv_split_q8");
        pso_cast_f16          = tfmetal::make_pipeline(ctx, @"cast_f32_to_f16_v4");   // 4 elements / thread, tail scalar
        pso_prefill_qkv_split = tfmetal::make_pipeline(ctx, @"wh_dec_prefill_qkv_split");
        pso_f16_bias_to_f32   = tfmetal::make_pipeline(ctx, @"wh_f16_bias_to_f32");

        pso_dec_embed        = tfmetal::make_pipeline(ctx_dec, @"tf_dec_embed");
        pso_dec_norm         = tfmetal::make_pipeline(ctx_dec, @"tf_dec_norm");
        pso_dec_self_attn    = tfmetal::make_pipeline(ctx_dec, @"tf_dec_self_attn");
        pso_dec_xattn_reduce = tfmetal::make_pipeline(ctx_dec, @"tf_dec_cross_attn_reduce");
        pso_sot_prob         = tfmetal::make_pipeline(ctx_dec, @"tf_wh_sot_no_speech_prob");
        pso_filter_topk      = tfmetal::make_pipeline(ctx_dec, @"tf_wh_logits_filter_topk");
        pso_beam_commit      = tfmetal::make_pipeline(ctx_dec, @"tf_wh_beam_commit");
        pso_pack_bf12        = tfmetal::make_pipeline(ctx_dec, @"tf_dec_pack_bf12");

        const int caps[3] = { 1, 5, 8 };
        for (int c = 0; c < 3; ++c) {
            int cap = caps[c];
            NSString* xname = [NSString stringWithFormat:@"tf_dec_cross_attn_split_b%d", cap];
            pso_xattn_split[c] = tfmetal::make_pipeline(ctx_dec, xname);
            for (int hb = 0; hb < 2; ++hb) {
                bool bflag = (hb == 1);
                NSString* nq8   = [NSString stringWithFormat:@"tf_dec_gemv_q8_b%d", cap];
                NSString* nf16  = [NSString stringWithFormat:@"tf_dec_gemv_f16_b%d", cap];
                NSString* nbf12 = [NSString stringWithFormat:@"tf_dec_gemv_bf12_b%d", cap];
                NSString* nq4   = [NSString stringWithFormat:@"tf_dec_gemv_q4_b%d", cap];
                NSString* nln8  = [NSString stringWithFormat:@"tf_dec_ln_gemv_q8_b%d", cap];
                pso_gemv_q8[c][hb]    = tfmetal::make_pipeline(ctx_dec, nq8,   nullptr, 0, &bflag, 1, 0);
                pso_gemv_f16[c][hb]   = tfmetal::make_pipeline(ctx_dec, nf16,  nullptr, 0, &bflag, 1, 0);
                pso_gemv_bf12[c][hb]  = tfmetal::make_pipeline(ctx_dec, nbf12, nullptr, 0, &bflag, 1, 0);
                pso_gemv_q4[c][hb]    = tfmetal::make_pipeline(ctx_dec, nq4,   nullptr, 0, &bflag, 1, 0);
                pso_ln_gemv_q8[c][hb] = tfmetal::make_pipeline(ctx_dec, nln8,  nullptr, 0, &bflag, 1, 0);
            }
        }
        if (!pso_enc_flash_attn || !pso_gemv_q8[0][1] || !pso_gemv_bf12[0][1] || !pso_pack_bf12 || !pso_filter_topk || !pso_beam_commit) {
            g_last_error = "Pipeline build failed: " + ctx.last_error + " / " + ctx_dec.last_error;
            return false;
        }
        tfmetal::save_archive(ctx);
        tfmetal::save_archive(ctx_dec);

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
        m_enc_qkv.resize(n_enc); m_enc_out.resize(n_enc);
        m_enc_fc1.resize(n_enc); m_enc_fc2.resize(n_enc);

        m_conv1_w = wrap_buf(weights.buf, o_conv1_w, D, 3 * n_mels, MPSDataTypeFloat16);
        m_conv2_w = wrap_buf(weights.buf, o_conv2_w, D, 3 * D, MPSDataTypeFloat16);

        for (int i = 0; i < n_enc; ++i) {
            std::string p = "enc.L" + std::to_string(i) + ".";
            auto& L = enc_L[i];
            L.attn_ln_w = off(p + "attn_ln.w"); L.attn_ln_b = off(p + "attn_ln.b");
            L.qkv_w     = off(p + "qkv.w");     L.qkv_b     = off(p + "qkv.b");
            L.out_w     = off(p + "out.w");     L.out_b     = off(p + "out.b");
            L.mlp_ln_w  = off(p + "mlp_ln.w");  L.mlp_ln_b  = off(p + "mlp_ln.b");
            L.fc1_w     = off(p + "fc1.w");     L.fc1_b     = off(p + "fc1.b");
            L.fc2_w     = off(p + "fc2.w");     L.fc2_b     = off(p + "fc2.b");

            m_enc_qkv[i] = wrap_buf(weights.buf, L.qkv_w, 3 * D, D, MPSDataTypeFloat16);
            m_enc_out[i] = wrap_buf(weights.buf, L.out_w, D, D, MPSDataTypeFloat16);
            m_enc_fc1[i] = wrap_buf(weights.buf, L.fc1_w, d_ff, D, MPSDataTypeFloat16);
            m_enc_fc2[i] = wrap_buf(weights.buf, L.fc2_w, D, d_ff, MPSDataTypeFloat16);
        }

        o_tok_f16  = off_opt("dec.tok_emb.f16");
        o_tok_q8   = off_opt("dec.tok_emb.q8");
        o_tok_s8   = off_opt("dec.tok_emb.s8");
        o_dec_pos  = off("dec.pos_emb");
        o_dec_ln_w = off("dec.ln.w");
        o_dec_ln_b = off("dec.ln.b");

        dec_L.resize(n_dec);
        m_dec_xkv.resize(n_dec);
        m_dec_sa_qkv.resize(n_dec); m_dec_sa_out.resize(n_dec);
        m_dec_xa_q.resize(n_dec);   m_dec_xa_out.resize(n_dec);
        m_dec_fc1.resize(n_dec);    m_dec_fc2.resize(n_dec);
        for (int l = 0; l < n_dec; ++l) {
            std::string p = "dec.L" + std::to_string(l) + ".";
            auto& L = dec_L[l];
            L.sa_ln_w    = off(p + "sa_ln.w");    L.sa_ln_b    = off(p + "sa_ln.b");
            L.sa_qkv_f16 = off_opt(p + "sa_qkv.f16"); L.sa_qkv_q8  = off_opt(p + "sa_qkv.q8"); L.sa_qkv_s8 = off_opt(p + "sa_qkv.s8");
            L.sa_qkv_q4  = off_opt(p + "sa_qkv.q4");  L.sa_qkv_s4  = off_opt(p + "sa_qkv.s4"); L.sa_qkv_b  = off(p + "sa_qkv.b");
            L.sa_out_f16 = off_opt(p + "sa_out.f16"); L.sa_out_q8  = off_opt(p + "sa_out.q8"); L.sa_out_s8 = off_opt(p + "sa_out.s8");
            L.sa_out_q4  = off_opt(p + "sa_out.q4");  L.sa_out_s4  = off_opt(p + "sa_out.s4"); L.sa_out_b  = off(p + "sa_out.b");

            L.xa_ln_w    = off(p + "xa_ln.w");    L.xa_ln_b    = off(p + "xa_ln.b");
            L.xa_q_f16   = off_opt(p + "xa_q.f16");   L.xa_q_q8    = off_opt(p + "xa_q.q8");   L.xa_q_s8   = off_opt(p + "xa_q.s8");  L.xa_q_b  = off(p + "xa_q.b");
            L.xa_kv_f16  = off_opt(p + "xa_kv.f16");  L.xa_kv_b    = off(p + "xa_kv.b");
            L.xa_out_f16 = off_opt(p + "xa_out.f16"); L.xa_out_q8  = off_opt(p + "xa_out.q8"); L.xa_out_s8 = off_opt(p + "xa_out.s8"); L.xa_out_b = off(p + "xa_out.b");

            L.mlp_ln_w   = off(p + "mlp_ln.w");   L.mlp_ln_b   = off(p + "mlp_ln.b");
            L.fc1_f16    = off_opt(p + "fc1.f16");    L.fc1_q8     = off_opt(p + "fc1.q8");    L.fc1_s8    = off_opt(p + "fc1.s8");
            L.fc1_q4     = off_opt(p + "fc1.q4");     L.fc1_s4     = off_opt(p + "fc1.s4");    L.fc1_b     = off(p + "fc1.b");
            L.fc2_f16    = off_opt(p + "fc2.f16");    L.fc2_q8     = off_opt(p + "fc2.q8");    L.fc2_s8    = off_opt(p + "fc2.s8");
            L.fc2_q4     = off_opt(p + "fc2.q4");     L.fc2_s4     = off_opt(p + "fc2.s4");    L.fc2_b     = off(p + "fc2.b");

            m_dec_xkv[l]    = wrap_buf(weights.buf, L.xa_kv_f16,  2 * D, D,    MPSDataTypeFloat16);
            m_dec_sa_qkv[l] = wrap_buf(weights.buf, L.sa_qkv_f16, 3 * D, D,    MPSDataTypeFloat16);
            m_dec_sa_out[l] = wrap_buf(weights.buf, L.sa_out_f16, D,     D,    MPSDataTypeFloat16);
            m_dec_xa_q[l]   = wrap_buf(weights.buf, L.xa_q_f16,   D,     D,    MPSDataTypeFloat16);
            m_dec_xa_out[l] = wrap_buf(weights.buf, L.xa_out_f16, D,     D,    MPSDataTypeFloat16);
            m_dec_fc1[l]    = wrap_buf(weights.buf, L.fc1_f16,    d_ff,  D,    MPSDataTypeFloat16);
            m_dec_fc2[l]    = wrap_buf(weights.buf, L.fc2_f16,    D,     d_ff, MPSDataTypeFloat16);
        }

        // Pre-build MPSMatrixMultiplication ops
        int T2 = n_audio_ctx * 2; // 3000
        int T  = n_audio_ctx;     // 1500
        mm_conv1       = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T2 resultColumns:D     interiorColumns:3*n_mels alpha:1.0 beta:0.0];
        mm_conv2       = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T  resultColumns:D     interiorColumns:3*D      alpha:1.0 beta:0.0];
        mm_enc_qkv     = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T  resultColumns:3*D   interiorColumns:D        alpha:1.0 beta:0.0];
        mm_enc_out_res = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T  resultColumns:D     interiorColumns:D        alpha:1.0 beta:1.0];
        mm_enc_fc1     = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T  resultColumns:d_ff  interiorColumns:D        alpha:1.0 beta:0.0];
        mm_enc_fc2_res = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T  resultColumns:D     interiorColumns:d_ff     alpha:1.0 beta:1.0];
        mm_dec_xkv     = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:T  resultColumns:2*D   interiorColumns:D        alpha:1.0 beta:0.0];

        // Allocate Private GPU buffers (zero per-call alloc!)
        MTLResourceOptions priv = MTLResourceStorageModePrivate;
        MTLResourceOptions shrd = MTLResourceStorageModeShared;

        b_mel_pmax = [ctx.device newBufferWithLength:256 * 4 options:priv];
        b_mel_gmax = [ctx.device newBufferWithLength:16 options:priv];
        b_mel_ext  = [ctx.device newBufferWithLength:(size_t)n_mels * T2 * 4 options:shrd];

        b_col1      = [ctx.device newBufferWithLength:(size_t)T2 * (3 * n_mels) * 2 options:priv];
        b_conv1_out = [ctx.device newBufferWithLength:(size_t)T2 * D * 2 options:priv];
        b_col2      = [ctx.device newBufferWithLength:(size_t)T  * (3 * D) * 2 options:priv];
        b_conv2_out = [ctx.device newBufferWithLength:(size_t)T  * D * 2 options:priv];
        b_res       = [ctx.device newBufferWithLength:(size_t)T  * D * 4 options:priv];
        b_xnorm     = [ctx.device newBufferWithLength:(size_t)T  * D * 2 options:priv];
        b_ff        = [ctx.device newBufferWithLength:(size_t)T  * std::max(3 * D, d_ff) * 2 options:priv];
        b_enc_Q     = [ctx.device newBufferWithLength:(size_t)H * T * Dh * 2 options:priv];
        b_enc_K     = [ctx.device newBufferWithLength:(size_t)H * T * Dh * 2 options:priv];
        b_enc_V     = [ctx.device newBufferWithLength:(size_t)H * T * Dh * 2 options:priv];
        b_attn_out  = [ctx.device newBufferWithLength:(size_t)T * D * 2 options:priv];
        b_enc_out   = [ctx.device newBufferWithLength:(size_t)T * D * 2 options:priv];

        // Wrap scratch MPSMatrices
        m_col1      = wrap_buf(b_col1,      0, T2, 3 * n_mels, MPSDataTypeFloat16);
        m_conv1_out = wrap_buf(b_conv1_out, 0, T2, D,          MPSDataTypeFloat16);
        m_col2      = wrap_buf(b_col2,      0, T,  3 * D,      MPSDataTypeFloat16);
        m_conv2_out = wrap_buf(b_conv2_out, 0, T,  D,          MPSDataTypeFloat16);
        m_xnorm     = wrap_buf(b_xnorm,     0, T,  D,          MPSDataTypeFloat16);
        m_qkv_out   = wrap_buf(b_ff,        0, T,  3 * D,      MPSDataTypeFloat16);
        m_attn_out  = wrap_buf(b_attn_out,  0, T,  D,          MPSDataTypeFloat16);
        m_res_f32   = wrap_buf(b_res,       0, T,  D,          MPSDataTypeFloat32);
        m_ff_fc1    = wrap_buf(b_ff,        0, T,  d_ff,       MPSDataTypeFloat16);
        m_enc_out_buf = wrap_buf(b_enc_out,   0, T,  D,          MPSDataTypeFloat16);
        m_xkv_tmp   = wrap_buf(b_ff,        0, T,  2 * D,      MPSDataTypeFloat16);

        // Precomputed cross-attention xK/xV buffers
        xkv_f16_layer_bytes = (size_t)H * T * Dh * 2;
        xkv_q8_layer_bytes  = (size_t)H * T * Dh;
        xkv_s8_layer_bytes  = (size_t)H * T * 2 * 2;
        b_xK_f16 = [ctx.device newBufferWithLength:(size_t)n_dec * xkv_f16_layer_bytes options:priv];
        b_xV_f16 = [ctx.device newBufferWithLength:(size_t)n_dec * xkv_f16_layer_bytes options:priv];
        b_xK_q8  = [ctx.device newBufferWithLength:(size_t)n_dec * xkv_q8_layer_bytes  options:priv];
        b_xK_s8  = [ctx.device newBufferWithLength:(size_t)n_dec * xkv_s8_layer_bytes  options:priv];
        b_xV_q8  = [ctx.device newBufferWithLength:(size_t)n_dec * xkv_q8_layer_bytes  options:priv];
        b_xV_s8  = [ctx.device newBufferWithLength:(size_t)n_dec * xkv_s8_layer_bytes  options:priv];

        // Decoder self-attn KV cache & activations
        self_kv_layer_bytes = (size_t)kMaxBeams * H * kMaxDecCtx * Dh * 2;
        b_self_K = [ctx.device newBufferWithLength:(size_t)n_dec * self_kv_layer_bytes options:priv];
        b_self_V = [ctx.device newBufferWithLength:(size_t)n_dec * self_kv_layer_bytes options:priv];

        b_dec_res    = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * D * 4 options:priv];
        b_dec_norm   = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * D * 4 options:priv];
        b_dec_q      = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * D * 4 options:priv];
        b_dec_attn   = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * D * 4 options:priv];
        b_dec_ff     = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * d_ff * 4 options:priv];
        b_xattn_part = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * H * kXAttnSplit * 66 * 4 options:priv];
        b_logits     = [ctx.device newBufferWithLength:(size_t)kMaxBeams * vocab * 4 options:priv];
        b_sot_logits = [ctx.device newBufferWithLength:(size_t)vocab * 4 options:priv];
        b_cand_lp    = [ctx.device newBufferWithLength:(size_t)kMaxBeams * 16 * 4 options:priv];
        b_cand_tok   = [ctx.device newBufferWithLength:(size_t)kMaxBeams * 16 * 4 options:priv];

        b_state     = [ctx.device newBufferWithLength:sizeof(DecState) options:shrd];
        b_prompt    = [ctx.device newBufferWithLength:(size_t)kMaxDecCtx * 4 options:shrd];
        b_sup_mask  = [ctx.device newBufferWithLength:(size_t)vocab options:shrd];
        b_no_speech = [ctx.device newBufferWithLength:16 options:shrd];

        return true;
    }

    void ensure_mel_capacity(int n_samples, int n_frames) {
        if (n_samples > cap_audio) {
            cap_audio = std::max(n_samples, std::max(480000, cap_audio * 2));
            b_audio = [ctx.device newBufferWithLength:(size_t)cap_audio * 4 options:MTLResourceStorageModeShared];
        }
        if (n_frames > cap_mel_frames) {
            cap_mel_frames = std::max(n_frames, std::max(6000, cap_mel_frames * 2));
            b_mel_full = [ctx.device newBufferWithLength:(size_t)n_mels * cap_mel_frames * 4 options:MTLResourceStorageModePrivate];
        }
    }

    int compute_mel(const float* audio, int n_samples, int pad_mode, float* out_mel_host, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int right_pad = (pad_mode == 0) ? 480000 : 160;
            int n_frames  = (n_samples + right_pad) / 160;
            ensure_mel_capacity(std::max(1, n_samples), std::max(1, n_frames));
            if (n_samples > 0) memcpy(b_audio.contents, audio, (size_t)n_samples * 4);
            last_mel_frames = n_frames;

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            WhMelParams mp { n_samples, right_pad, n_frames, n_mels };
            [enc setComputePipelineState:pso_mel_stft];
            [enc setBuffer:b_audio offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:o_hann atIndex:1];
            [enc setBuffer:weights.buf offset:o_mel_fb atIndex:2];
            [enc setBuffer:weights.buf offset:o_dft20_cos atIndex:3];
            [enc setBuffer:weights.buf offset:o_dft20_sin atIndex:4];
            [enc setBuffer:weights.buf offset:o_tw400_cos atIndex:5];
            [enc setBuffer:weights.buf offset:o_tw400_sin atIndex:6];
            [enc setBuffer:b_mel_full offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_frames, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            int total_elems = n_mels * n_frames;
            int n_partials = 128;
            [enc setComputePipelineState:pso_mel_max1];
            [enc setBuffer:b_mel_full offset:0 atIndex:0];
            [enc setBuffer:b_mel_pmax offset:0 atIndex:1];
            [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_partials, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_mel_max2];
            [enc setBuffer:b_mel_pmax offset:0 atIndex:0];
            [enc setBuffer:b_mel_gmax offset:0 atIndex:1];
            [enc setBytes:&n_partials length:sizeof(n_partials) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_mel_norm];
            [enc setBuffer:b_mel_full offset:0 atIndex:0];
            [enc setBuffer:b_mel_gmax offset:0 atIndex:1];
            [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)total_elems, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];

            id<MTLBuffer> staging = nil;
            if (out_mel_host) {
                staging = [ctx.device newBufferWithLength:(size_t)total_elems * 4 options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_mel_full sourceOffset:0 toBuffer:staging destinationOffset:0 size:(size_t)total_elems * 4];
                [blit endEncoding];
            }
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, g_last_error)) return -1;
            if (out_mel_host && staging) {
                memcpy(out_mel_host, staging.contents, (size_t)total_elems * 4);
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return n_frames;
        }
    }

    tfmetal::M4Epi gelu_epilogue() const {
        return act_type == 0 ? tfmetal::M4_EPI_GELU_EXACT : tfmetal::M4_EPI_GELU_TANH;
    }

    // M4Gemm accepts tightly packed matrices. Keep the MPS operation for other strides
    // and for systems where the Metal 4 pipeline is unavailable.
    bool encode_projection(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> __strong& enc,
                           MPSMatrixMultiplication* fallback, MPSMatrix* x, MPSMatrix* w,
                           MPSMatrix* y, tfmetal::M4Epi epi, NSUInteger bias_off = 0) {
        const NSUInteger out_elem = epi == tfmetal::M4_EPI_RESIDUAL ? 4 : 2;
        if (m4.ready && x.rowBytes == 2 * x.columns && w.rowBytes == 2 * w.columns &&
            y.rowBytes == out_elem * y.columns &&
            m4.encode(enc, x.data, x.offset, w.data, w.offset, weights.buf, bias_off, bias_off != 0,
                      y.data, y.offset, (int)y.rows, (int)y.columns, (int)x.columns, epi)) {
            return true;
        }
        [enc endEncoding];
        [fallback encodeToCommandBuffer:cb leftMatrix:x rightMatrix:w resultMatrix:y];
        enc = [cb computeCommandEncoder];
        return false;
    }

    int encode_window(
        const float* mel_3000, int seek, int valid_len,
        int layers_per_commit, int xkv_q8,
        float* out_enc_host, double* out_ms)
    {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            int T2 = n_audio_ctx * 2; // 3000
            int T  = n_audio_ctx;     // 1500

            id<MTLBuffer> mel_src = b_mel_full;
            Im2ColMelParams im1 {};
            if (mel_3000) {
                memcpy(b_mel_ext.contents, mel_3000, (size_t)n_mels * T2 * 4);
                mel_src = b_mel_ext;
                im1 = { n_mels, T2, 0, T2 };
            } else {
                int vlen = (valid_len > 0) ? std::min(valid_len, T2) : std::min(T2, std::max(0, last_mel_frames - seek));
                im1 = { n_mels, last_mel_frames, seek, vlen };
            }

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLCommandBuffer> prev_cb = nil;
            std::vector<id<MTLCommandBuffer>> sent_cbs;  // checked after the final wait (serial queue)
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            auto flush_cb = [&]() {
                [enc endEncoding];
                sent_cbs.push_back(cb);
                [cb commit];
                if (layers_per_commit <= -2 && prev_cb) {
                    // Keep at most 1 CB in flight ahead of UI queue -> strict < 4 ms UI p99 rise
                    // while keeping CPU encoding pipelined with GPU execution!
                    tfmetal::wait_until_done(prev_cb);
                }
                prev_cb = cb;
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            };

            // 1. Conv1 im2col -> projection with bias and GELU
            [enc setComputePipelineState:pso_im2col_mel];
            [enc setBuffer:mel_src offset:0 atIndex:0];
            [enc setBuffer:b_col1 offset:0 atIndex:1];
            [enc setBytes:&im1 length:sizeof(im1) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_mels, (NSUInteger)T2, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            if (!encode_projection(cb, enc, mm_conv1, m_col1, m_conv1_w, m_conv1_out,
                              gelu_epilogue(), o_conv1_b)) {
                BiasActParams bap1 { T2, D, act_type };
                [enc setComputePipelineState:pso_bias_gelu];
                [enc setBuffer:b_conv1_out offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:o_conv1_b atIndex:1];
                [enc setBytes:&bap1 length:sizeof(bap1) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)T2, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            if (layers_per_commit <= -2) {
                flush_cb();
            }

            // 2. Conv2 im2col (stride 2) -> MPSMatrix -> bias + GELU + pos_emb -> b_res (fp32)
            Im2ColConv2Params im2 { T2, T, D };
            [enc setComputePipelineState:pso_im2col_conv2];
            [enc setBuffer:b_conv1_out offset:0 atIndex:0];
            [enc setBuffer:b_col2 offset:0 atIndex:1];
            [enc setBytes:&im2 length:sizeof(im2) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            encode_projection(cb, enc, mm_conv2, m_col2, m_conv2_w, m_conv2_out,
                              tfmetal::M4_EPI_STORE);

            Conv2EpiParams cep { T, D, act_type };
            [enc setComputePipelineState:pso_conv2_epi];
            [enc setBuffer:b_conv2_out offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:o_conv2_b atIndex:1];
            [enc setBuffer:weights.buf offset:o_enc_pos atIndex:2];
            [enc setBuffer:b_res offset:0 atIndex:3];
            [enc setBytes:&cep length:sizeof(cep) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            if (layers_per_commit != 0) {
                flush_cb();
            }

            // 3. Encoder Transformer layers (with interactive lpc pipelining!)
            NormParams np { T, D, eps };
            EncQkvParams qp { T, D, H, Dh, 1 };
            FlashAttnParams fap { T, D, H, Dh, 1.0f / sqrtf((float)Dh) };
            AddBiasParams abp { T, D };
            BiasActParams bap_ff { T, d_ff, act_type };

            for (int i = 0; i < n_enc; ++i) {
                const auto& L = enc_L[i];

                // Pre-LN -> QKV projection -> split -> FlashAttention-2
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.attn_ln_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.attn_ln_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                qp.add_bias = !encode_projection(cb, enc, mm_enc_qkv, m_xnorm, m_enc_qkv[i], m_qkv_out,
                                                 tfmetal::M4_EPI_STORE, L.qkv_b);

                if (layers_per_commit <= -2) {
                    flush_cb();
                }

                [enc setComputePipelineState:pso_enc_qkv_split];
                [enc setBuffer:b_ff offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.qkv_b atIndex:1];
                [enc setBuffer:b_enc_Q offset:0 atIndex:2];
                [enc setBuffer:b_enc_K offset:0 atIndex:3];
                [enc setBuffer:b_enc_V offset:0 atIndex:4];
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(Dh / 4), (NSUInteger)T, (NSUInteger)H)
               threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];

                [enc setComputePipelineState:pso_enc_flash_attn];
                [enc setBuffer:b_enc_Q offset:0 atIndex:0];
                [enc setBuffer:b_enc_K offset:0 atIndex:1];
                [enc setBuffer:b_enc_V offset:0 atIndex:2];
                [enc setBuffer:b_attn_out offset:0 atIndex:3];
                [enc setBytes:&fap length:sizeof(fap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 31) / 32), (NSUInteger)H, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (layers_per_commit <= -2) {
                    flush_cb();
                }

                // Out proj direct fp16*fp16 -> fp32 residual (beta=1.0) + out_bias
                if (!encode_projection(cb, enc, mm_enc_out_res, m_attn_out, m_enc_out[i], m_res_f32,
                                  tfmetal::M4_EPI_RESIDUAL, L.out_b)) {
                    [enc setComputePipelineState:pso_add_bias_f32];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.out_b atIndex:1];
                    [enc setBytes:&abp length:sizeof(abp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }

                if (layers_per_commit < 0) {
                    flush_cb();
                }

                // MLP LN -> FC1 with GELU -> FC2 residual
                [enc setComputePipelineState:pso_ln_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:L.mlp_ln_w atIndex:1];
                [enc setBuffer:weights.buf offset:L.mlp_ln_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!encode_projection(cb, enc, mm_enc_fc1, m_xnorm, m_enc_fc1[i], m_ff_fc1,
                                  gelu_epilogue(), L.fc1_b)) {
                    [enc setComputePipelineState:pso_bias_gelu];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.fc1_b atIndex:1];
                    [enc setBytes:&bap_ff length:sizeof(bap_ff) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)d_ff, (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }

                if (layers_per_commit <= -2) {
                    flush_cb();
                }

                if (!encode_projection(cb, enc, mm_enc_fc2_res, m_ff_fc1, m_enc_fc2[i], m_res_f32,
                                  tfmetal::M4_EPI_RESIDUAL, L.fc2_b)) {
                    [enc setComputePipelineState:pso_add_bias_f32];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.fc2_b atIndex:1];
                    [enc setBytes:&abp length:sizeof(abp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)T, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                }

                if ((layers_per_commit < 0 || (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0))) && (i + 1 < n_enc)) {
                    flush_cb();
                }
            }

            // 4. Final Encoder LayerNorm -> b_enc_out [1500, D] fp16
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:o_enc_ln_w atIndex:1];
            [enc setBuffer:weights.buf offset:o_enc_ln_b atIndex:2];
            [enc setBuffer:b_enc_out offset:0 atIndex:3];
            [enc setBytes:&np length:sizeof(np) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 5. Precompute cross-attention xK, xV for ALL decoder layers ONCE per 30s window!
            for (int l = 0; l < n_dec; ++l) {
                // Keep the FP32 post-GEMM bias for group-32 quantization.
                NSUInteger bias_off = xkv_q8 == 0 ? dec_L[l].xa_kv_b : 0;
                bool projected = encode_projection(cb, enc, mm_dec_xkv, m_enc_out_buf, m_dec_xkv[l],
                                                   m_xkv_tmp, tfmetal::M4_EPI_STORE, bias_off);
                qp.add_bias = !projected || xkv_q8 != 0;
                if (xkv_q8 == 0) {
                    [enc setComputePipelineState:pso_xkv_split_f16];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_L[l].xa_kv_b atIndex:1];
                    [enc setBuffer:b_xK_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:2];
                    [enc setBuffer:b_xV_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:3];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(Dh / 4), (NSUInteger)T, (NSUInteger)H)
                   threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
                } else {
                    [enc setComputePipelineState:pso_xkv_split_q8];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_L[l].xa_kv_b atIndex:1];
                    [enc setBuffer:b_xK_q8 offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:2];
                    [enc setBuffer:b_xK_s8 offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:3];
                    [enc setBuffer:b_xV_q8 offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:4];
                    [enc setBuffer:b_xV_s8 offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:5];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, (NSUInteger)H, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                if (layers_per_commit <= -2 && l + 1 < n_dec) {
                    flush_cb();
                }
            }

            [enc endEncoding];

            // Optional parity copy of encoder output [1500, D] fp16 -> host fp32
            id<MTLBuffer> enc_staging = nil;
            if (out_enc_host) {
                enc_staging = [ctx.device newBufferWithLength:(size_t)T * D * 2 options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_enc_out sourceOffset:0 toBuffer:enc_staging destinationOffset:0 size:(size_t)T * D * 2];
                [blit endEncoding];
            }

            [cb commit];
            tfmetal::wait_until_done(cb);
            if (cb.error) {
                g_last_error = "Encoder CB error: " + std::string([[cb.error localizedDescription] UTF8String]);
                return -1;
            }
            for (id<MTLCommandBuffer> s : sent_cbs)
                if (tfmetal::cb_failed(s, g_last_error)) return -1;
            if (out_enc_host && enc_staging) {
                const __fp16* src = (const __fp16*)enc_staging.contents;
                for (size_t i = 0; i < (size_t)T * D; ++i) out_enc_host[i] = (float)src[i];
            }
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return T;
        }
    }

    // Helper: pick beam specialization index (0=>CAP=1, 1=>CAP=5, 2=>CAP=8)
    static int cap_idx_for(int B) {
        if (B <= 1) return 0;
        if (B <= 5) return 1;
        return 2;
    }
    static int cap_val_for(int idx) { return (idx == 0) ? 1 : (idx == 1 ? 5 : 8); }

    void ensure_bf12_packed() {
        if (bf12_pool.ready) return;
        std::vector<tfmetal::Bf12Spec> specs;
        specs.reserve((size_t)n_dec * 6 + 1);
        auto add = [&](NSUInteger src_off, int N, int K) {
            if (bf12_index.count(src_off)) return;
            bf12_index[src_off] = specs.size();
            specs.push_back({ src_off, N, K });
        };
        add(o_tok_f16, vocab, D);
        for (int l = 0; l < n_dec; ++l) {
            const auto& L = dec_L[l];
            add(L.sa_qkv_f16, 3 * D, D);
            add(L.sa_out_f16, D,     D);
            add(L.xa_q_f16,   D,     D);
            add(L.xa_out_f16, D,     D);
            add(L.fc1_f16,    d_ff,  D);
            add(L.fc2_f16,    D,     d_ff);
        }
        if (!tfmetal::pack_bf12_pool(ctx_dec, pso_pack_bf12, weights.buf, specs, tfmetal::Bf12Policy::Exact, bf12_pool)) {
            bf12_index.clear();
            bf12_pool.ready = true;
        }
    }

    void encode_dec_gemv(
        id<MTLComputeCommandEncoder> enc,
        int cap_idx, int qmode, bool has_bias,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_f16, NSUInteger w_q8, NSUInteger s_q8, NSUInteger w_q4, NSUInteger s_q4,
        NSUInteger bias_off,
        id<MTLBuffer> bY, NSUInteger y_off,
        id<MTLBuffer> bK, NSUInteger k_off,
        id<MTLBuffer> bV, NSUInteger v_off,
        int N, int K, int M, int is_prefill, int epi, int b_off = 0)
    {
        DecGemvParams gp { N, K, M, is_prefill, epi, D, H, Dh, kMaxDecCtx, b_off };
        int hb = has_bias ? 1 : 0;
        int cap = cap_val_for(cap_idx);
        if (qmode == 0) {
            auto it = bf12_index.find(w_f16);
            if (it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid) {
                const auto& bm = bf12_pool.mats[it->second];
                DecBf12Params bp { gp, bm.n_esc, 0 };
                NSUInteger rows_per_tg = (cap == 8) ? 4 : 8;
                NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
                [enc setComputePipelineState:pso_gemv_bf12[cap_idx][hb]];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:bX offset:x_off atIndex:1];
                [enc setBuffer:bf12_pool.b_hi8 offset:bm.hi8_off atIndex:2];
                [enc setBuffer:bf12_pool.b_lo4 offset:bm.lo4_off atIndex:3];
                [enc setBuffer:bf12_pool.b_esc_ptr offset:bm.esc_ptr_off atIndex:4];
                [enc setBuffer:bf12_pool.b_esc_col offset:bm.esc_col_off atIndex:5];
                [enc setBuffer:bf12_pool.b_esc_val offset:bm.esc_val_off atIndex:6];
                [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:7];
                [enc setBuffer:bY offset:y_off atIndex:8];
                [enc setBuffer:bK offset:k_off atIndex:9];
                [enc setBuffer:bV offset:v_off atIndex:10];
                [enc setBytes:&bp length:sizeof(bp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            NSUInteger rows_per_tg = (cap == 1) ? 16 : ((cap == 5) ? 8 : 4);
            NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
            [enc setComputePipelineState:pso_gemv_f16[cap_idx][hb]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:bX offset:x_off atIndex:1];
            [enc setBuffer:weights.buf offset:w_f16 atIndex:2];
            [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:3];
            [enc setBuffer:bY offset:y_off atIndex:4];
            [enc setBuffer:bK offset:k_off atIndex:5];
            [enc setBuffer:bV offset:v_off atIndex:6];
            [enc setBytes:&gp length:sizeof(gp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (qmode == 2 && has_q4 && w_q4 != 0) {
            NSUInteger rows_per_tg = (cap == 1) ? 8 : 4;
            NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
            [enc setComputePipelineState:pso_gemv_q4[cap_idx][hb]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:bX offset:x_off atIndex:1];
            [enc setBuffer:weights.buf offset:w_q4 atIndex:2];
            [enc setBuffer:weights.buf offset:s_q4 atIndex:3];
            [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:4];
            [enc setBuffer:bY offset:y_off atIndex:5];
            [enc setBuffer:bK offset:k_off atIndex:6];
            [enc setBuffer:bV offset:v_off atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        NSUInteger rows_per_tg = (cap == 1) ? 16 : ((cap == 5) ? 8 : 4);
        NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
        [enc setComputePipelineState:pso_gemv_q8[cap_idx][hb]];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:bX offset:x_off atIndex:1];
        [enc setBuffer:weights.buf offset:w_q8 atIndex:2];
        [enc setBuffer:weights.buf offset:s_q8 atIndex:3];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:4];
        [enc setBuffer:bY offset:y_off atIndex:5];
        [enc setBuffer:bK offset:k_off atIndex:6];
        [enc setBuffer:bV offset:v_off atIndex:7];
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_dec_ln_gemv_q8(
        id<MTLComputeCommandEncoder> enc,
        int cap_idx, bool has_bias,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger ln_w, NSUInteger ln_b,
        NSUInteger w_q8, NSUInteger s_q8, NSUInteger bias_off,
        id<MTLBuffer> bY, NSUInteger y_off,
        id<MTLBuffer> bK, NSUInteger k_off,
        id<MTLBuffer> bV, NSUInteger v_off,
        int N, int K, int M, int is_prefill, int epi, int b_off = 0)
    {
        DecLnGemvParams gp { N, K, M, is_prefill, epi, D, H, Dh, kMaxDecCtx, b_off, norm_type, eps };
        int hb = has_bias ? 1 : 0;
        NSUInteger rows_per_tg = (cap_idx == 0) ? 8 : 4;
        NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
        [enc setComputePipelineState:pso_ln_gemv_q8[cap_idx][hb]];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:bX offset:x_off atIndex:1];
        [enc setBuffer:weights.buf offset:ln_w atIndex:2];
        [enc setBuffer:weights.buf offset:ln_b atIndex:3];
        [enc setBuffer:weights.buf offset:w_q8 atIndex:4];
        [enc setBuffer:weights.buf offset:s_q8 atIndex:5];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:6];
        [enc setBuffer:bY offset:y_off atIndex:7];
        [enc setBuffer:bK offset:k_off atIndex:8];
        [enc setBuffer:bV offset:v_off atIndex:9];
        [enc setBytes:&gp length:sizeof(gp) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Encode all n_dec Transformer decoder blocks for either prefill (M = prompt_len) or 1 decode step (M = beam_size)
    void encode_decoder_forward(
        id<MTLComputeCommandEncoder> enc,
        int M, int is_prefill,
        int dec_qmode, int xkv_q8)
    {
        int cap_idx = cap_idx_for(is_prefill ? std::min(M, 8) : M);
        int cap_b   = cap_val_for(cap_idx);
        int n_chunks = is_prefill ? ((M + cap_b - 1) / cap_b) : 1;
        int mlp_q = (dec_qmode == 2 && has_q4) ? 2 : dec_qmode;
        int sa_q  = (dec_qmode == 2 && has_q4) ? 1 : dec_qmode;
        int xa_q  = (dec_qmode == 2) ? 1 : dec_qmode;
        int act_epi = (act_type == 0) ? 2 : (act_type == 1 ? 3 : 4);
        float attn_scale = 1.0f / sqrtf((float)Dh);

        // 1. Token + pos embedding
        DecEmbedParams ep { D, M, 0, pos_type, is_prefill };
        [enc setComputePipelineState:pso_dec_embed];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_prompt offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_tok_f16 atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_pos atIndex:3];
        [enc setBuffer:b_dec_res offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        DecNormParams np { D, M, norm_type, is_prefill, eps };
        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, is_prefill, M, attn_scale };
        CrossAttnParams xap { D, H, Dh, n_audio_ctx, is_prefill, M, xkv_q8, attn_scale };

        for (int l = 0; l < n_dec; ++l) {
            const auto& L = dec_L[l];
            NSUInteger skv_off = (NSUInteger)l * self_kv_layer_bytes;

            // --- Self-Attention ---
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:L.sa_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:L.sa_ln_b atIndex:3];
            [enc setBuffer:b_dec_norm offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int c = 0; c < n_chunks; ++c) {
                encode_dec_gemv(enc, cap_idx, sa_q, true,
                    b_dec_norm, 0, L.sa_qkv_f16, L.sa_qkv_q8, L.sa_qkv_s8, L.sa_qkv_q4, L.sa_qkv_s4, L.sa_qkv_b,
                    b_dec_q, 0, b_self_K, skv_off, b_self_V, skv_off,
                    3 * D, D, M, is_prefill, 5, c * cap_b);
            }

            [enc setComputePipelineState:pso_dec_self_attn];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            [enc setBuffer:b_self_K offset:skv_off atIndex:2];
            [enc setBuffer:b_self_V offset:skv_off atIndex:3];
            [enc setBuffer:b_dec_attn offset:0 atIndex:4];
            [enc setBytes:&sap length:sizeof(sap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            for (int c = 0; c < n_chunks; ++c) {
                encode_dec_gemv(enc, cap_idx, sa_q, true,
                    b_dec_attn, 0, L.sa_out_f16, L.sa_out_q8, L.sa_out_s8, L.sa_out_q4, L.sa_out_s4, L.sa_out_b,
                    b_dec_res, 0, b_self_K, 0, b_self_V, 0,
                    D, D, M, is_prefill, 1, c * cap_b);
            }

            // --- Cross-Attention ---
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:L.xa_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:L.xa_ln_b atIndex:3];
            [enc setBuffer:b_dec_norm offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int c = 0; c < n_chunks; ++c) {
                encode_dec_gemv(enc, cap_idx, xa_q, true,
                    b_dec_norm, 0, L.xa_q_f16, L.xa_q_q8, L.xa_q_s8, 0, 0, L.xa_q_b,
                    b_dec_q, 0, b_self_K, 0, b_self_V, 0,
                    D, D, M, is_prefill, 0, c * cap_b);
            }

            [enc setComputePipelineState:pso_xattn_split[cap_idx]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            if (xkv_q8 == 0) {
                [enc setBuffer:b_xK_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:2];
                [enc setBuffer:b_xK_s8  offset:0 atIndex:3];
                [enc setBuffer:b_xV_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:4];
                [enc setBuffer:b_xV_s8  offset:0 atIndex:5];
            } else {
                [enc setBuffer:b_xK_q8  offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:2];
                [enc setBuffer:b_xK_s8  offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:3];
                [enc setBuffer:b_xV_q8  offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:4];
                [enc setBuffer:b_xV_s8  offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:5];
            }
            [enc setBuffer:b_xattn_part offset:0 atIndex:6];
            [enc setBytes:&xap length:sizeof(xap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(kXAttnSplit, (NSUInteger)H, (NSUInteger)n_chunks)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dec_xattn_reduce];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_xattn_part offset:0 atIndex:1];
            [enc setBuffer:b_dec_attn offset:0 atIndex:2];
            [enc setBytes:&xap length:sizeof(xap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            for (int c = 0; c < n_chunks; ++c) {
                encode_dec_gemv(enc, cap_idx, xa_q, true,
                    b_dec_attn, 0, L.xa_out_f16, L.xa_out_q8, L.xa_out_s8, 0, 0, L.xa_out_b,
                    b_dec_res, 0, b_self_K, 0, b_self_V, 0,
                    D, D, M, is_prefill, 1, c * cap_b);
            }

            // --- MLP ---
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:L.mlp_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:L.mlp_ln_b atIndex:3];
            [enc setBuffer:b_dec_norm offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (int c = 0; c < n_chunks; ++c) {
                encode_dec_gemv(enc, cap_idx, mlp_q, true,
                    b_dec_norm, 0, L.fc1_f16, L.fc1_q8, L.fc1_s8, L.fc1_q4, L.fc1_s4, L.fc1_b,
                    b_dec_ff, 0, b_self_K, 0, b_self_V, 0,
                    d_ff, D, M, is_prefill, act_epi, c * cap_b);
            }
            for (int c = 0; c < n_chunks; ++c) {
                encode_dec_gemv(enc, cap_idx, mlp_q, true,
                    b_dec_ff, 0, L.fc2_f16, L.fc2_q8, L.fc2_s8, L.fc2_q4, L.fc2_s4, L.fc2_b,
                    b_dec_res, 0, b_self_K, 0, b_self_V, 0,
                    D, d_ff, M, is_prefill, 1, c * cap_b);
            }
        }

        // Final Decoder LayerNorm
        [enc setComputePipelineState:pso_dec_norm];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_res offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_dec_ln_w atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_ln_b atIndex:3];
        [enc setBuffer:b_dec_norm offset:0 atIndex:4];
        [enc setBytes:&np length:sizeof(np) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Batched FP16 prefill for prompt_len >= 16 (27x faster than chunked GEMV!)
    // Reuses idle encoder Private buffers (b_xnorm, b_ff, b_attn_out) -> ZERO extra GPU memory!
    void encode_decoder_prefill(id<MTLCommandBuffer> cb, int L, int xkv_q8) {
        int cap_idx = cap_idx_for(std::min(L, 8));
        int cap_b   = cap_val_for(cap_idx);
        int n_chunks = (L + cap_b - 1) / cap_b;
        float attn_scale = 1.0f / sqrtf((float)Dh);

        MPSMatrix* m_in_f16  = wrap_buf(b_xnorm,    0, L, D,     MPSDataTypeFloat16);
        MPSMatrix* m_qkv_f16 = wrap_buf(b_ff,       0, L, 3 * D, MPSDataTypeFloat16);
        MPSMatrix* m_ao_f16  = wrap_buf(b_attn_out, 0, L, D,     MPSDataTypeFloat16);
        MPSMatrix* m_fc1_f16 = wrap_buf(b_ff,       0, L, d_ff,  MPSDataTypeFloat16);
        MPSMatrix* m_res_d   = wrap_buf(b_dec_res,  0, L, D,     MPSDataTypeFloat32);

        MPSMatrixMultiplication* mm_qkv = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:L resultColumns:3*D  interiorColumns:D    alpha:1.0 beta:0.0];
        MPSMatrixMultiplication* mm_sq  = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:L resultColumns:D    interiorColumns:D    alpha:1.0 beta:0.0];
        MPSMatrixMultiplication* mm_res = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:L resultColumns:D    interiorColumns:D    alpha:1.0 beta:1.0];
        MPSMatrixMultiplication* mm_f1  = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:L resultColumns:d_ff interiorColumns:D    alpha:1.0 beta:0.0];
        MPSMatrixMultiplication* mm_f2  = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device transposeLeft:NO transposeRight:YES resultRows:L resultColumns:D    interiorColumns:d_ff alpha:1.0 beta:1.0];

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        DecEmbedParams ep { D, L, 0, pos_type, 1 };
        [enc setComputePipelineState:pso_dec_embed];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_prompt offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_tok_f16 atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_pos atIndex:3];
        [enc setBuffer:b_dec_res offset:0 atIndex:4];
        [enc setBytes:&ep length:sizeof(ep) atIndex:5];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        NormParams lnp { L, D, eps };
        PrefillQkvParams pqp { L, D, H, Dh, kMaxDecCtx };
        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, 1, L, attn_scale };
        CrossAttnParams xap { D, H, Dh, n_audio_ctx, 1, L, xkv_q8, attn_scale };
        AddBiasParams abp { L, D };
        BiasActParams bap_ff { L, d_ff, act_type };
        int ld_elems = L * D;

        for (int l = 0; l < n_dec; ++l) {
            const auto& lay = dec_L[l];
            NSUInteger skv_off = (NSUInteger)l * self_kv_layer_bytes;

            // --- Self-Attention ---
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_dec_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:lay.sa_ln_w atIndex:1];
            [enc setBuffer:weights.buf offset:lay.sa_ln_b atIndex:2];
            [enc setBuffer:b_xnorm offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_projection(cb, enc, mm_qkv, m_in_f16, m_dec_sa_qkv[l], m_qkv_f16,
                              tfmetal::M4_EPI_STORE);

            [enc setComputePipelineState:pso_prefill_qkv_split];
            [enc setBuffer:b_ff offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:lay.sa_qkv_b atIndex:1];
            [enc setBuffer:b_dec_q offset:0 atIndex:2];
            [enc setBuffer:b_self_K offset:skv_off atIndex:3];
            [enc setBuffer:b_self_V offset:skv_off atIndex:4];
            [enc setBytes:&pqp length:sizeof(pqp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:pso_dec_self_attn];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            [enc setBuffer:b_self_K offset:skv_off atIndex:2];
            [enc setBuffer:b_self_V offset:skv_off atIndex:3];
            [enc setBuffer:b_dec_attn offset:0 atIndex:4];
            [enc setBytes:&sap length:sizeof(sap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_cast_f16];
            [enc setBuffer:b_dec_attn offset:0 atIndex:0];
            [enc setBuffer:b_attn_out offset:0 atIndex:1];
            [enc setBytes:&ld_elems length:sizeof(ld_elems) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)((ld_elems + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (!encode_projection(cb, enc, mm_res, m_ao_f16, m_dec_sa_out[l], m_res_d,
                              tfmetal::M4_EPI_RESIDUAL, lay.sa_out_b)) {
                [enc setComputePipelineState:pso_add_bias_f32];
                [enc setBuffer:b_dec_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.sa_out_b atIndex:1];
                [enc setBytes:&abp length:sizeof(abp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            // --- Cross-Attention ---
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_dec_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:lay.xa_ln_w atIndex:1];
            [enc setBuffer:weights.buf offset:lay.xa_ln_b atIndex:2];
            [enc setBuffer:b_xnorm offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_projection(cb, enc, mm_sq, m_in_f16, m_dec_xa_q[l], m_ao_f16,
                              tfmetal::M4_EPI_STORE);

            [enc setComputePipelineState:pso_f16_bias_to_f32];
            [enc setBuffer:b_attn_out offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:lay.xa_q_b atIndex:1];
            [enc setBuffer:b_dec_q offset:0 atIndex:2];
            [enc setBytes:&abp length:sizeof(abp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            [enc setComputePipelineState:pso_xattn_split[cap_idx]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            if (xkv_q8 == 0) {
                [enc setBuffer:b_xK_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:2];
                [enc setBuffer:b_xK_s8  offset:0 atIndex:3];
                [enc setBuffer:b_xV_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:4];
                [enc setBuffer:b_xV_s8  offset:0 atIndex:5];
            } else {
                [enc setBuffer:b_xK_q8  offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:2];
                [enc setBuffer:b_xK_s8  offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:3];
                [enc setBuffer:b_xV_q8  offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:4];
                [enc setBuffer:b_xV_s8  offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:5];
            }
            [enc setBuffer:b_xattn_part offset:0 atIndex:6];
            [enc setBytes:&xap length:sizeof(xap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(kXAttnSplit, (NSUInteger)H, (NSUInteger)n_chunks)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dec_xattn_reduce];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_xattn_part offset:0 atIndex:1];
            [enc setBuffer:b_dec_attn offset:0 atIndex:2];
            [enc setBytes:&xap length:sizeof(xap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:pso_cast_f16];
            [enc setBuffer:b_dec_attn offset:0 atIndex:0];
            [enc setBuffer:b_attn_out offset:0 atIndex:1];
            [enc setBytes:&ld_elems length:sizeof(ld_elems) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)((ld_elems + 3) / 4), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (!encode_projection(cb, enc, mm_res, m_ao_f16, m_dec_xa_out[l], m_res_d,
                              tfmetal::M4_EPI_RESIDUAL, lay.xa_out_b)) {
                [enc setComputePipelineState:pso_add_bias_f32];
                [enc setBuffer:b_dec_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.xa_out_b atIndex:1];
                [enc setBytes:&abp length:sizeof(abp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            // --- MLP ---
            [enc setComputePipelineState:pso_ln_f16];
            [enc setBuffer:b_dec_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:lay.mlp_ln_w atIndex:1];
            [enc setBuffer:weights.buf offset:lay.mlp_ln_b atIndex:2];
            [enc setBuffer:b_xnorm offset:0 atIndex:3];
            [enc setBytes:&lnp length:sizeof(lnp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (!encode_projection(cb, enc, mm_f1, m_in_f16, m_dec_fc1[l], m_fc1_f16,
                              gelu_epilogue(), lay.fc1_b)) {
                [enc setComputePipelineState:pso_bias_gelu];
                [enc setBuffer:b_ff offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.fc1_b atIndex:1];
                [enc setBytes:&bap_ff length:sizeof(bap_ff) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)d_ff, (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }

            if (!encode_projection(cb, enc, mm_f2, m_fc1_f16, m_dec_fc2[l], m_res_d,
                              tfmetal::M4_EPI_RESIDUAL, lay.fc2_b)) {
                [enc setComputePipelineState:pso_add_bias_f32];
                [enc setBuffer:b_dec_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.fc2_b atIndex:1];
                [enc setBytes:&abp length:sizeof(abp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(D / 4), (NSUInteger)L, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            }
        }

        // Final Decoder LayerNorm -> b_dec_norm [L, D] (fp32)
        DecNormParams dnp { D, L, norm_type, 1, eps };
        [enc setComputePipelineState:pso_dec_norm];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_res offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_dec_ln_w atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_ln_b atIndex:3];
        [enc setBuffer:b_dec_norm offset:0 atIndex:4];
        [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)L, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }

    int detect_language(
        int sot_id, const int* lang_ids, int n_langs,
        int dec_qmode, int logits_qmode, int xkv_q8,
        float* out_lang_probs, float* out_sot_logits_host)
    {
        @autoreleasepool {
            if (dec_qmode == 0 || logits_qmode == 0) ensure_bf12_packed();
            ((int*)b_prompt.contents)[0] = sot_id;
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            encode_decoder_forward(enc, 1, 1, dec_qmode, xkv_q8);
            encode_dec_gemv(enc, 0, logits_qmode, false,
                b_dec_norm, 0, o_tok_f16, o_tok_q8, o_tok_s8, 0, 0, 0,
                b_sot_logits, 0, b_self_K, 0, b_self_V, 0,
                vocab, D, 1, 1, 0, 0);
            [enc endEncoding];

            id<MTLBuffer> staging = [ctx.device newBufferWithLength:(size_t)vocab * 4 options:MTLResourceStorageModeShared];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:b_sot_logits sourceOffset:0 toBuffer:staging destinationOffset:0 size:(size_t)vocab * 4];
            [blit endEncoding];
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, g_last_error)) return -1;

            const float* logits = (const float*)staging.contents;
            if (out_sot_logits_host) memcpy(out_sot_logits_host, logits, (size_t)vocab * 4);
            if (lang_ids && n_langs > 0 && out_lang_probs) {
                float mx = -INFINITY;
                for (int i = 0; i < n_langs; ++i) mx = std::max(mx, logits[lang_ids[i]]);
                double sum = 0.0;
                for (int i = 0; i < n_langs; ++i) {
                    out_lang_probs[i] = expf(logits[lang_ids[i]] - mx);
                    sum += out_lang_probs[i];
                }
                for (int i = 0; i < n_langs; ++i) out_lang_probs[i] = (float)(out_lang_probs[i] / sum);
            }
            return n_langs;
        }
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
        @autoreleasepool {
            if (dec_qmode == 0 || logits_qmode == 0) ensure_bf12_packed();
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
            int K_batch = (steps_per_batch > 0) ? steps_per_batch : 16;

            memcpy(b_prompt.contents, prompt_tokens, (size_t)prompt_len * 4);
            if (suppress_mask) memcpy(b_sup_mask.contents, suppress_mask, (size_t)vocab);
            else memset(b_sup_mask.contents, 0, (size_t)vocab);
            *(float*)b_no_speech.contents = 0.0f;

            DecState* st = (DecState*)b_state.contents;
            memset(st, 0, sizeof(DecState));
            st->pos             = prompt_len - 1;
            st->step            = 0;
            st->max_steps       = cap_steps;
            st->prompt_len      = prompt_len;
            st->beam_size       = beam_size;
            st->active_beams    = 1;
            st->done            = 0;
            st->n_finished      = 0;
            st->eot_ranks       = openai_candidates > 0 ? kMaxBeams * 16 : beam_size;
            st->target_finished = target;
            st->length_penalty  = length_penalty;
            st->eot_id          = eot_id;
            st->no_ts_id        = no_ts_id;
            st->ts_begin_id     = ts_begin_id;
            st->blank_tok_id    = blank_tok_id;
            st->use_ts_rules    = use_ts_rules;
            st->suppress_blank  = suppress_blank;
            st->max_init_ts     = max_init_ts;
            st->ping            = 0;
            st->best_fin_idx    = 0;
            st->beam_score[0]   = 0.0f;
            for (int b = 1; b < kMaxBeams; ++b) st->beam_score[b] = -1e30f;

            int cap_idx = cap_idx_for(beam_size);
            FilterParams fp { vocab };

            id<MTLBuffer> first_logits_staging = nil;
            if (out_first_logits_host) {
                first_logits_staging = [ctx.device newBufferWithLength:(size_t)vocab * 4 options:MTLResourceStorageModeShared];
            }

            {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = nil;
                if (prompt_len >= 12 && norm_type == 0) {
                    encode_decoder_prefill(cb, prompt_len, xkv_q8);
                    enc = [cb computeCommandEncoder];
                } else {
                    enc = [cb computeCommandEncoder];
                    encode_decoder_forward(enc, prompt_len, 1, dec_qmode, xkv_q8);
                }

                // Logits at last prompt token -> b_logits[0]
                encode_dec_gemv(enc, 0, logits_qmode, false,
                    b_dec_norm, (NSUInteger)(prompt_len - 1) * D * 4,
                    o_tok_f16, o_tok_q8, o_tok_s8, 0, 0, 0,
                    b_logits, 0, b_self_K, 0, b_self_V, 0,
                    vocab, D, 1, 1, 0, 0);

                // Compute exact no_speech_prob from sot_index logits
                if (no_speech_id >= 0 && no_speech_id < vocab) {
                    int sidx = std::clamp(sot_index, 0, prompt_len - 1);
                    id<MTLBuffer> sot_src = b_logits;
                    if (sidx != prompt_len - 1) {
                        encode_dec_gemv(enc, 0, logits_qmode, false,
                            b_dec_norm, (NSUInteger)sidx * D * 4,
                            o_tok_f16, o_tok_q8, o_tok_s8, 0, 0, 0,
                            b_sot_logits, 0, b_self_K, 0, b_self_V, 0,
                            vocab, D, 1, 1, 0, 0);
                        sot_src = b_sot_logits;
                    }
                    SotProbParams spp { vocab, no_speech_id };
                    [enc setComputePipelineState:pso_sot_prob];
                    [enc setBuffer:sot_src offset:0 atIndex:0];
                    [enc setBuffer:b_no_speech offset:0 atIndex:1];
                    [enc setBytes:&spp length:sizeof(spp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                if (first_logits_staging) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_logits sourceOffset:0 toBuffer:first_logits_staging destinationOffset:0 size:(size_t)vocab * 4];
                    [blit endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                // Step 0 filter + commit
                [enc setComputePipelineState:pso_filter_topk];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:b_logits offset:0 atIndex:1];
                [enc setBuffer:b_sup_mask offset:0 atIndex:2];
                [enc setBuffer:b_cand_lp offset:0 atIndex:3];
                [enc setBuffer:b_cand_tok offset:0 atIndex:4];
                [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                [enc setComputePipelineState:pso_beam_commit];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                int first_chain = std::min(K_batch - 1, cap_steps - 1);
                for (int k = 0; k < first_chain; ++k) {
                    encode_decoder_forward(enc, beam_size, 0, dec_qmode, xkv_q8);
                    encode_dec_gemv(enc, cap_idx, logits_qmode, false,
                        b_dec_norm, 0, o_tok_f16, o_tok_q8, o_tok_s8, 0, 0, 0,
                        b_logits, 0, b_self_K, 0, b_self_V, 0,
                        vocab, D, beam_size, 0, 0, 0);

                    [enc setComputePipelineState:pso_filter_topk];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_logits offset:0 atIndex:1];
                    [enc setBuffer:b_sup_mask offset:0 atIndex:2];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:3];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:4];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)beam_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_beam_commit];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (cb.error) {
                    g_last_error = "Decoder CB0 error: " + std::string([[cb.error localizedDescription] UTF8String]);
                    return -1;
                }
            }

            while (!st->done) {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                int rem = std::min(K_batch, cap_steps - st->step + 1);
                if (rem <= 0) break;  // inconsistent GPU state: never spin on empty command buffers
                for (int k = 0; k < rem; ++k) {
                    encode_decoder_forward(enc, beam_size, 0, dec_qmode, xkv_q8);
                    encode_dec_gemv(enc, cap_idx, logits_qmode, false,
                        b_dec_norm, 0, o_tok_f16, o_tok_q8, o_tok_s8, 0, 0, 0,
                        b_logits, 0, b_self_K, 0, b_self_V, 0,
                        vocab, D, beam_size, 0, 0, 0);

                    [enc setComputePipelineState:pso_filter_topk];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_logits offset:0 atIndex:1];
                    [enc setBuffer:b_sup_mask offset:0 atIndex:2];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:3];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:4];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)beam_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_beam_commit];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (cb.error) {
                    g_last_error = "Decoder CB error: " + std::string([[cb.error localizedDescription] UTF8String]);
                    return -1;
                }
            }

            if (out_first_logits_host && first_logits_staging) {
                memcpy(out_first_logits_host, first_logits_staging.contents, (size_t)vocab * 4);
            }

            if (beam_size > 1) st->best_fin_idx = tfwhisper::rank_beams(*st, openai_candidates > 0);
            int best_f = std::clamp(st->best_fin_idx, 0, std::max(0, st->n_finished - 1));
            int out_len = std::min(st->fin_len[best_f], max_out_tokens);
            for (int i = 0; i < out_len; ++i) out_tokens[i] = st->fin_tokens[best_f][i];
            if (out_cum_logprob)    *out_cum_logprob    = st->fin_cum_lp[best_f];
            if (out_norm_score)     *out_norm_score     = st->fin_score[best_f];
            if (out_no_speech_prob) *out_no_speech_prob = *(const float*)b_no_speech.contents;
            if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return out_len;
        }
    }

    ~WhisperEngine() {
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12_pool);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx_dec);
        tfmetal::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

void tf_wh_destroy(void* handle);
void* tf_wh_create(const char* common_msl_path, const char* whisper_msl_path, const char* dec_msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "whisper");
        std::string p_wh     = tfmetal::resolve_shader_path(whisper_msl_path, "tf_whisper.metal", "whisper");
        std::string p_dec    = tfmetal::resolve_shader_path(dec_msl_path, "tf_transformer_dec.metal", "whisper");
        auto* eng = new WhisperEngine();
        if (!eng->init(p_common, p_wh, p_dec, tfw_path)) {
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
}

void tf_wh_destroy(void* handle) {
    @autoreleasepool {
        delete (WhisperEngine*)handle;
    }
}

const char* tf_wh_last_error() {
    return g_last_error.c_str();
}

int tf_wh_get_config(void* handle, int* out_cfg, int max_ints) {
    if (!handle || !out_cfg || max_ints < 10) return -1;
    auto* e = (WhisperEngine*)handle;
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
    return handle ? tfwhisper::steps_taken(*(const DecState*)((WhisperEngine*)handle)->b_state.contents) : -1;
}

int tf_wh_bf12_stats(void* handle, int* out) {
    if (!handle || !out) return -1;
    auto* e = (WhisperEngine*)handle;
    e->ensure_bf12_packed();
    tfmetal::bf12_pool_stats(e->bf12_pool, out);
    return 0;
}

int tf_wh_compute_mel(
    void* handle, const float* audio, int n_samples, int pad_mode,
    float* out_mel_host, double* out_ms_mel)
{
    if (!handle) return -1;
    return ((WhisperEngine*)handle)->compute_mel(audio, n_samples, pad_mode, out_mel_host, out_ms_mel);
}

int tf_wh_encode(
    void* handle, const float* mel_3000, int seek, int valid_len,
    int layers_per_commit, int xkv_q8,
    float* out_enc_host, double* out_ms_enc)
{
    if (!handle) return -1;
    return ((WhisperEngine*)handle)->encode_window(mel_3000, seek, valid_len, layers_per_commit, xkv_q8, out_enc_host, out_ms_enc);
}

int tf_wh_detect_language(
    void* handle, int sot_id, const int* lang_ids, int n_langs,
    int dec_quant_mode, int logits_qmode, int xkv_q8,
    float* out_lang_probs, float* out_sot_logits_host)
{
    if (!handle) return -1;
    return ((WhisperEngine*)handle)->detect_language(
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
    return ((WhisperEngine*)handle)->decode_ex(
        prompt_tokens, prompt_len, sot_index, no_speech_id,
        suppress_mask, beam_size, patience, openai_candidates, length_penalty, max_new_tokens,
        eot_id, no_ts_id, ts_begin_id, blank_tok_id,
        use_ts_rules, suppress_blank, max_init_ts,
        dec_quant_mode, logits_qmode, xkv_q8, steps_per_batch,
        out_tokens, max_out_tokens,
        out_cum_logprob, out_norm_score, out_no_speech_prob,
        out_first_logits_host, out_ms_dec);
}

} // extern "C"
