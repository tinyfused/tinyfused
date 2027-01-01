// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Florence-2 (DaViT + Multimodal BART Encoder + Zero-Sync BART Decoder) Engine
// Zero PyTorch / MLX / ONNX / CoreML — macOS Metal + MetalPerformanceShaders + Foundation only.
//
// Features:
//   - GPU PIL-matching 2-pass bicubic resize (768x768) + ImageNet normalization
//   - Full 4-stage DaViT vision encoder (ConvEmbed + fused DWConv3x3-Res-LN + WindowAttn-d32 + ChannelGroupAttn-c32)
//   - Cached 577-token image embeddings on GPU (multi-task <CAPTION>/<DETAILED_CAPTION>/<OD>/<OCR> skips DaViT!)
//   - 6L Post-LN Multimodal BART Encoder (MPSMatrixMultiplication + SRAM FlashAttention-2 + Cross-KV precompute)
//   - 6L Post-LN Zero-Sync GPU BART Decoder (FP16 & Q8_g32, Greedy & Beam-3..8, GPU no_repeat_ngram_size=3!)
//   - Interactive 60 Hz UI guardrail via configurable layers_per_commit (lpc) & steps_per_batch (spb)

#import "tf_metal_core.h"
#include "tf_transformer_dec_state.h"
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

constexpr int kMaxBeams   = tfmetal::kDecMaxBeams;
constexpr int kMaxDecCtx  = tfmetal::kDecMaxCtx;
constexpr int kMaxEncLen  = 1024;
[[maybe_unused]] constexpr int kMaxFinHyp  = tfmetal::kDecMaxFinHyp;
constexpr int kXAttnSplit = tfmetal::kDecXAttnSplit;

struct NormParams       { int M, D; float eps; };
struct ResizeParams     { int src_h, src_w, dst_h, dst_w; };
struct StemIm2ColParams { int H_in, W_in, H_out, W_out, K_pad; };
struct DownIm2ColParams { int H_in, W_in, H_out, W_out, C_in; };
struct ConvPostParams   { int M, D; float eps; int skip_bias = 0; };
struct AddBias2DParams  { int M, D; };
struct DwConvLnParams   { int H, W, C; float eps; };
struct FlGemmParams     { int M, N, K, epi; };
struct WinAttnParams    { int H, W, C, num_heads, ws, n_win_w, n_win; float scale; };
struct ChanAttnParams   { int N, C, G, splits; float scale; };
struct ImgPosParams     { int H, W, C; };
struct MergeEmbedParams { int n_img, n_txt, D; float eps; };
struct EncQkvParams     { int T, D, H, Dh; };
struct FlashAttnParams  { int T, D, H, Dh; float scale; };

struct DecEmbedLnParams { int D, M, pos_offset, is_prefill, do_ln; float eps; };
struct DecNormParams    { int D, M, norm_type, is_prefill; float eps; };
struct DecGemvParams    { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off; };
struct DecBf12Params    { DecGemvParams base; int n_esc; int pad0; };
struct SelfAttnParams   { int D, H, Dh, max_ctx, is_prefill, M; float scale; };
struct CrossAttnParams  { int D, H, Dh, enc_len, is_prefill, M, xkv_q8; float scale; };
struct FilterParams     { int vocab; };

using DecState = tfmetal::DecState;

struct DaViTSubBlockOff {
    NSUInteger dw1_w, dw1_b;
    NSUInteger attn_ln_w, attn_ln_b;
    NSUInteger attn_qkv_w, attn_qkv_b;
    NSUInteger attn_proj_w, attn_proj_b;
    NSUInteger dw2_w, dw2_b;
    NSUInteger ffn_ln_w, ffn_ln_b;
    NSUInteger ffn_fc1_w, ffn_fc1_b;
    NSUInteger ffn_fc2_w, ffn_fc2_b;
    MPSMatrix* m_qkv = nil;
    MPSMatrix* m_proj = nil;
    MPSMatrix* m_fc1 = nil;
    MPSMatrix* m_fc2 = nil;
};

struct DaViTBlockPair {
    DaViTSubBlockOff sp;
    DaViTSubBlockOff ch;
};

struct DaViTStage {
    int dim = 0, depth = 0, heads = 0, groups = 0;
    int H = 0, W = 0, N = 0;
    int prenorm = 0;
    NSUInteger conv_proj_w = 0, conv_proj_b = 0;
    NSUInteger conv_norm_w = 0, conv_norm_b = 0;
    MPSMatrix* m_conv_w = nil;
    MPSMatrix* m_col = nil;
    MPSMatrix* m_conv_out = nil;
    MPSMatrix* m_xnorm = nil;
    MPSMatrix* m_qkv = nil;
    MPSMatrix* m_aout = nil;
    MPSMatrix* m_fc1 = nil;
    MPSMatrix* m_res_a = nil;
    MPSMatrix* m_res_b = nil;
    MPSMatrixMultiplication* mm_conv = nil;
    MPSMatrixMultiplication* mm_qkv = nil;
    MPSMatrixMultiplication* mm_proj_res = nil; // fp16*fp16 -> fp32 beta=1.0
    MPSMatrixMultiplication* mm_fc1 = nil;
    MPSMatrixMultiplication* mm_fc2_res = nil;  // fp16*fp16 -> fp32 beta=1.0
    std::vector<DaViTBlockPair> blocks;
};

struct CachedEncOps {
    MPSMatrix *m_f16 = nil, *m_res = nil, *m_qkv = nil, *m_aout = nil, *m_fc1 = nil, *m_xkv = nil;
    MPSMatrixMultiplication *mm_qkv = nil, *mm_out = nil, *mm_fc1 = nil, *mm_fc2 = nil, *mm_xkv = nil;
};

struct EncLayerOff {
    NSUInteger qkv_w, qkv_b;
    NSUInteger out_w, out_b;
    NSUInteger attn_ln_w, attn_ln_b;
    NSUInteger fc1_w, fc1_b;
    NSUInteger fc2_w, fc2_b;
    NSUInteger final_ln_w, final_ln_b;
    MPSMatrix* m_qkv = nil;
    MPSMatrix* m_out = nil;
    MPSMatrix* m_fc1 = nil;
    MPSMatrix* m_fc2 = nil;
};

struct DecLayerOff {
    NSUInteger sa_qkv_f16, sa_qkv_q8, sa_qkv_s8, sa_qkv_b;
    NSUInteger sa_out_f16, sa_out_q8, sa_out_s8, sa_out_b;
    NSUInteger sa_ln_w, sa_ln_b;
    NSUInteger xa_q_f16, xa_q_q8, xa_q_s8, xa_q_b;
    NSUInteger xa_kv_f16, xa_kv_b;
    NSUInteger xa_out_f16, xa_out_q8, xa_out_s8, xa_out_b;
    NSUInteger xa_ln_w, xa_ln_b;
    NSUInteger fc1_f16, fc1_q8, fc1_s8, fc1_b;
    NSUInteger fc2_f16, fc2_q8, fc2_s8, fc2_b;
    NSUInteger final_ln_w, final_ln_b;
    MPSMatrix* m_xa_kv = nil;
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

static bool parse_tfw_json(
    const std::string& json_path,
    std::unordered_map<std::string, int>& cfg_ints,
    double& cfg_eps,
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

struct Florence2Engine : tfmetal::Room {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    std::vector<id<MTLCommandBuffer>> sent_cbs;  // committed earlier in the current call (same queue)
    tfmetal::Context ctx_dec;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;

    // Model dimensions
    int image_size = 768;
    int window_size = 12;
    int proj_dim = 768;
    int D = 768;
    int H = 12;
    int Dh = 64;
    int d_ff = 3072;
    int n_enc = 6;
    int n_dec = 6;
    int vocab = 51289;
    int max_pos = 1024;
    float eps = 1e-5f;

    DaViTStage stages[4];
    NSUInteger o_pos_col = 0, o_pos_row = 0, o_temp_emb = 0;
    NSUInteger o_img_proj_w = 0, o_img_proj_norm_w = 0, o_img_proj_norm_b = 0;
    MPSMatrix* m_img_proj_w = nil;
    MPSMatrixMultiplication* mm_img_proj = nil;

    NSUInteger o_shared_f16 = 0, o_shared_q8 = 0, o_shared_s8 = 0;
    NSUInteger o_enc_pos = 0, o_enc_ln_emb_w = 0, o_enc_ln_emb_b = 0;
    std::vector<EncLayerOff> enc_L;

    NSUInteger o_dec_pos = 0, o_dec_ln_emb_w = 0, o_dec_ln_emb_b = 0;
    std::vector<DecLayerOff> dec_L;

    // Last encoded multimodal sequence length (577 + prompt_len)
    int last_enc_len = 0;
    bool has_cached_img = false;

    // Pipelines (ctx: common + florence2)
    id<MTLComputePipelineState> pso_ln_f16 = nil;
    id<MTLComputePipelineState> pso_ln_f32_inplace = nil;
    id<MTLComputePipelineState> pso_resize_h = nil;
    id<MTLComputePipelineState> pso_resize_v_norm = nil;
    id<MTLComputePipelineState> pso_nchw_to_nhwc = nil;
    id<MTLComputePipelineState> pso_im2col_stem = nil;
    id<MTLComputePipelineState> pso_im2col_3x3_s2 = nil;
    id<MTLComputePipelineState> pso_conv_bias_ln = nil;
    id<MTLComputePipelineState> pso_f16_bias_to_f32 = nil;
    id<MTLComputePipelineState> pso_add_bias_f32 = nil;
    id<MTLComputePipelineState> pso_bias_gelu_f16 = nil;
    id<MTLComputePipelineState> pso_dwconv_res_ln = nil;
    id<MTLComputePipelineState> pso_gemm_sg64 = nil;
    id<MTLComputePipelineState> pso_win_attn = nil;
    id<MTLComputePipelineState> pso_chan_qk_split = nil;
    id<MTLComputePipelineState> pso_chan_softmax = nil;
    id<MTLComputePipelineState> pso_chan_apply = nil;
    id<MTLComputePipelineState> pso_img_add_pos = nil;
    id<MTLComputePipelineState> pso_img_mean = nil;
    id<MTLComputePipelineState> pso_enc_merge_embed = nil;
    id<MTLComputePipelineState> pso_enc_add_bias_ln = nil;
    id<MTLComputePipelineState> pso_enc_qkv_split = nil;
    id<MTLComputePipelineState> pso_enc_flash_attn = nil;
    id<MTLComputePipelineState> pso_xkv_split_f16 = nil;
    id<MTLComputePipelineState> pso_xkv_split_q8 = nil;

    // Pipelines (ctx_dec: transformer decoder)
    id<MTLComputePipelineState> pso_dec_embed_ln = nil;
    id<MTLComputePipelineState> pso_dec_norm = nil;
    id<MTLComputePipelineState> pso_dec_self_attn = nil;
    id<MTLComputePipelineState> pso_dec_xattn_reduce = nil;
    id<MTLComputePipelineState> pso_fl_filter_topk = nil;
    id<MTLComputePipelineState> pso_fl_beam_commit = nil;

    // Beam cap index: 0=>CAP=1, 1=>CAP=3, 2=>CAP=5, 3=>CAP=8
    id<MTLComputePipelineState> pso_gemv_q8[4][2];
    id<MTLComputePipelineState> pso_gemv_f16[4][2];
    id<MTLComputePipelineState> pso_gemv_bf12[4][2];
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    id<MTLComputePipelineState> pso_xattn_split[4];

    // Lazy BF12 decoder weight pool. It holds only matrices that lose no FP16 bit, the others run in FP16.
    tfmetal::Bf12Pool bf12_pool;
    std::unordered_map<NSUInteger, size_t> bf12_index;

    // Dynamic RGB upload & bicubic temp buffers
    size_t cap_rgb_bytes = 0;
    size_t cap_tmp_resize_bytes = 0;
    id<MTLBuffer> b_rgb_in = nil;          // Shared
    id<MTLBuffer> b_resize_tmp = nil;      // Private
    id<MTLBuffer> b_nchw_in = nil;         // Shared [3, 768, 768] fp32
    id<MTLBuffer> b_img_nhwc = nil;        // Private [768, 768, 3] fp32

    // DaViT Private GPU scratch buffers
    id<MTLBuffer> b_res_a = nil;           // [36864 * 128] fp32 (18.9 MB)
    id<MTLBuffer> b_res_b = nil;           // [36864 * 128] fp32 (18.9 MB)
    id<MTLBuffer> b_xnorm = nil;           // [36864 * 128] fp16 (9.4 MB)
    id<MTLBuffer> b_attn_out = nil;        // [36864 * 128] fp16 (9.4 MB)
    id<MTLBuffer> b_ff = nil;              // [36864 * 512] fp16 (37.7 MB) — reused for im2col, qkv, fc1!
    id<MTLBuffer> b_chan_part = nil;       // [256 * 1024] fp32 (1.05 MB)
    id<MTLBuffer> b_chan_attn = nil;       // [32 * 1024] fp16 (64 KB)
    id<MTLBuffer> b_img_577 = nil;         // [577 * 1024] fp16 (1.18 MB)
    id<MTLBuffer> b_img_features = nil;    // [577 * 768] fp32 (1.77 MB) — CACHED across tasks!

    // BART Encoder Private GPU buffers
    id<MTLBuffer> b_enc_prompt = nil;      // Shared [512] int
    id<MTLBuffer> b_enc_res = nil;         // [1024 * 768] fp32
    id<MTLBuffer> b_enc_f16 = nil;         // [1024 * 768] fp16
    id<MTLBuffer> b_enc_ff = nil;          // [1024 * 3072] fp16 (also QKV & xKV!)
    id<MTLBuffer> b_enc_Q = nil;           // [12 * 1024 * 64] fp16
    id<MTLBuffer> b_enc_K = nil;
    id<MTLBuffer> b_enc_V = nil;
    id<MTLBuffer> b_enc_attn = nil;        // [1024 * 768] fp16

    // Precomputed Cross-KV (6 decoder layers)
    id<MTLBuffer> b_xK_f16 = nil, b_xV_f16 = nil;
    id<MTLBuffer> b_xK_q8  = nil, b_xK_s8  = nil;
    id<MTLBuffer> b_xV_q8  = nil, b_xV_s8  = nil;
    size_t xkv_f16_layer_bytes = 0;
    size_t xkv_q8_layer_bytes  = 0;
    size_t xkv_s8_layer_bytes  = 0;

    // Decoder Private GPU buffers
    id<MTLBuffer> b_self_K = nil, b_self_V = nil;
    size_t self_kv_layer_bytes = 0;

    id<MTLBuffer> b_dec_res = nil;         // [kMaxBeams, D] fp32 (sized for 64 rows for prefill)
    id<MTLBuffer> b_dec_q = nil;
    id<MTLBuffer> b_dec_attn = nil;
    id<MTLBuffer> b_dec_ff = nil;          // [64, d_ff] fp32
    id<MTLBuffer> b_xattn_part = nil;      // [64, H, XATTN_SPLIT, 66] fp32
    id<MTLBuffer> b_logits = nil;          // [kMaxBeams, vocab] fp32
    id<MTLBuffer> b_cand_lp = nil;         // [kMaxBeams * 16] fp32
    id<MTLBuffer> b_cand_tok = nil;        // [kMaxBeams * 16] int

    // Small Shared control buffers
    id<MTLBuffer> b_state = nil;           // sizeof(DecState)
    id<MTLBuffer> b_dec_prompt = nil;      // [64] int

    // Reusable MPSMatrix wrappers for DaViT scratch & cached BART encoder ops by T
    MPSMatrix* m_img_577 = nil;
    MPSMatrix* m_img_features = nil;
    std::unordered_map<int, CachedEncOps> enc_ops_cache;

    const CachedEncOps& get_enc_ops(int T) {
        auto it = enc_ops_cache.find(T);
        if (it != enc_ops_cache.end()) return it->second;
        CachedEncOps ops;
        ops.m_f16   = wrap_buf(b_enc_f16,  0, T, D,     MPSDataTypeFloat16);
        ops.m_res   = wrap_buf(b_enc_res,  0, T, D,     MPSDataTypeFloat32);
        ops.m_qkv   = wrap_buf(b_enc_ff,   0, T, 3 * D, MPSDataTypeFloat16);
        ops.m_aout  = wrap_buf(b_enc_attn, 0, T, D,     MPSDataTypeFloat16);
        ops.m_fc1   = wrap_buf(b_enc_ff,   0, T, d_ff,  MPSDataTypeFloat16);
        ops.m_xkv   = wrap_buf(b_enc_ff,   0, T, 2 * D, MPSDataTypeFloat16);
        ops.mm_qkv = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)T resultColumns:(NSUInteger)(3 * D)
            interiorColumns:(NSUInteger)D alpha:1.0 beta:0.0];
        ops.mm_out = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)T resultColumns:(NSUInteger)D
            interiorColumns:(NSUInteger)D alpha:1.0 beta:1.0];
        ops.mm_fc1 = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)T resultColumns:(NSUInteger)d_ff
            interiorColumns:(NSUInteger)D alpha:1.0 beta:0.0];
        ops.mm_fc2 = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)T resultColumns:(NSUInteger)D
            interiorColumns:(NSUInteger)d_ff alpha:1.0 beta:1.0];
        ops.mm_xkv = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)T resultColumns:(NSUInteger)(2 * D)
            interiorColumns:(NSUInteger)D alpha:1.0 beta:0.0];
        auto res = enc_ops_cache.emplace(T, std::move(ops));
        return res.first->second;
    }

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    MPSMatrix* wrap_buf(id<MTLBuffer> buf, NSUInteger offset, int rows, int cols, MPSDataType dt) {
        NSUInteger elem = (dt == MPSDataTypeFloat16) ? 2 : 4;
        NSUInteger rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)cols dataType:dt];
        if (rb < (NSUInteger)cols * elem) rb = (NSUInteger)cols * elem;
        MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                       columns:(NSUInteger)cols
                                                                      rowBytes:rb
                                                                      dataType:dt];
        return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:d];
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

    bool init(const std::string& common_msl, const std::string& fl_msl, const std::string& dec_msl, const std::string& tfw_path) {
        std::unordered_map<std::string, int> ci;
        double ceps = 1e-5;
        if (!parse_tfw_json(tfw_path + ".json", ci, ceps, offsets)) return false;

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
        }

        std::string s_common = read_text_file(common_msl);
        std::string s_fl     = read_text_file(fl_msl);
        std::string s_dec    = read_text_file(dec_msl);
        if (s_common.empty() || s_fl.empty() || s_dec.empty()) {
            g_last_error = "Failed to read one of the .metal source files";
            return false;
        }

        std::string src_enc = s_common + "\n" + s_fl;
        uint64_t h_enc = fnv1a64(src_enc);
        uint64_t h_dec = fnv1a64(s_dec);

        char enc_name[64], dec_name[64];
        snprintf(enc_name, sizeof(enc_name), "fl2_enc_%016llx.metallib", (unsigned long long)h_enc);
        snprintf(dec_name, sizeof(dec_name), "fl2_dec_%016llx.metallib", (unsigned long long)h_dec);
        const std::string arch_enc = tfmetal::archive_cache_path(enc_name);
        const std::string arch_dec = tfmetal::archive_cache_path(dec_name);

        if (!tfmetal::init_context(ctx, src_enc, arch_enc)) {
            g_last_error = "Encoder MSL compile failed: " + ctx.last_error;
            return false;
        }
        if (!tfmetal::init_context(ctx_dec, s_dec, arch_dec)) {
            g_last_error = "Decoder MSL compile failed: " + ctx_dec.last_error;
            return false;
        }
        ctx_dec.queue = ctx.queue;

        if (!tfmetal::mmap_weights(ctx, tfw_path, weights)) {
            g_last_error = "mmap weights failed: " + ctx.last_error;
            return false;
        }

        // Build pipelines
        pso_ln_f16          = tfmetal::make_pipeline(ctx, @"layernorm_f32_to_f16");
        pso_ln_f32_inplace  = tfmetal::make_pipeline(ctx, @"layernorm_f32_inplace");
        pso_resize_h        = tfmetal::make_pipeline(ctx, @"fl_resize_bicubic_h");
        pso_resize_v_norm   = tfmetal::make_pipeline(ctx, @"fl_resize_bicubic_v_norm");
        pso_nchw_to_nhwc    = tfmetal::make_pipeline(ctx, @"fl_nchw_to_nhwc_f32");
        pso_im2col_stem     = tfmetal::make_pipeline(ctx, @"fl_im2col_stem_7x7_s4");
        pso_im2col_3x3_s2   = tfmetal::make_pipeline(ctx, @"fl_im2col_3x3_s2_f16");
        pso_conv_bias_ln    = tfmetal::make_pipeline(ctx, @"fl_conv_bias_ln_f16_to_f32");
        pso_f16_bias_to_f32 = tfmetal::make_pipeline(ctx, @"fl_f16_bias_to_f32");
        pso_add_bias_f32    = tfmetal::make_pipeline(ctx, @"fl_add_bias_f32_inplace");
        pso_bias_gelu_f16   = tfmetal::make_pipeline(ctx, @"fl_bias_gelu_f16_inplace");
        pso_dwconv_res_ln   = tfmetal::make_pipeline(ctx, @"fl_dwconv3x3_res_ln_f16");
        pso_gemm_sg64       = tfmetal::make_pipeline(ctx, @"fl_gemm_sg_f16_64x64");
        pso_win_attn        = tfmetal::make_pipeline(ctx, @"fl_davit_window_attn_d32");
        pso_chan_qk_split   = tfmetal::make_pipeline(ctx, @"fl_davit_chan_qk_split");
        pso_chan_softmax    = tfmetal::make_pipeline(ctx, @"fl_davit_chan_softmax");
        pso_chan_apply      = tfmetal::make_pipeline(ctx, @"fl_davit_chan_apply");
        pso_img_add_pos     = tfmetal::make_pipeline(ctx, @"fl_img_add_pos_temp");
        pso_img_mean        = tfmetal::make_pipeline(ctx, @"fl_img_spatial_mean");
        pso_enc_merge_embed = tfmetal::make_pipeline(ctx, @"fl_enc_merge_embed_ln");
        pso_enc_add_bias_ln = tfmetal::make_pipeline(ctx, @"fl_enc_add_bias_ln_f32_f16");
        pso_enc_qkv_split   = tfmetal::make_pipeline(ctx, @"fl_enc_qkv_split");
        pso_enc_flash_attn  = tfmetal::make_pipeline(ctx, @"fl_enc_flash_attn_d64");
        pso_xkv_split_f16   = tfmetal::make_pipeline(ctx, @"fl_xkv_split_f16");
        pso_xkv_split_q8    = tfmetal::make_pipeline(ctx, @"fl_xkv_split_q8");

        pso_dec_embed_ln     = tfmetal::make_pipeline(ctx_dec, @"tf_dec_embed_ln");
        pso_dec_norm         = tfmetal::make_pipeline(ctx_dec, @"tf_dec_norm");
        pso_dec_self_attn    = tfmetal::make_pipeline(ctx_dec, @"tf_dec_self_attn");
        pso_dec_xattn_reduce = tfmetal::make_pipeline(ctx_dec, @"tf_dec_cross_attn_reduce");
        pso_fl_filter_topk   = tfmetal::make_pipeline(ctx_dec, @"tf_fl_logits_filter_topk");
        pso_fl_beam_commit   = tfmetal::make_pipeline(ctx_dec, @"tf_fl_beam_commit");
        pso_pack_bf12        = tfmetal::make_pipeline(ctx_dec, @"tf_dec_pack_bf12");

        const int caps[4] = { 1, 3, 5, 8 };
        for (int c = 0; c < 4; ++c) {
            int cap = caps[c];
            NSString* xname = [NSString stringWithFormat:@"tf_dec_cross_attn_split_b%d", cap];
            pso_xattn_split[c] = tfmetal::make_pipeline(ctx_dec, xname);
            for (int hb = 0; hb < 2; ++hb) {
                bool bflag = (hb == 1);
                NSString* nq8   = [NSString stringWithFormat:@"tf_dec_gemv_q8_b%d", cap];
                NSString* nf16  = [NSString stringWithFormat:@"tf_dec_gemv_f16_b%d", cap];
                NSString* nbf12 = [NSString stringWithFormat:@"tf_dec_gemv_bf12_b%d", cap];
                pso_gemv_q8[c][hb]   = tfmetal::make_pipeline(ctx_dec, nq8,   nullptr, 0, &bflag, 1, 0);
                pso_gemv_f16[c][hb]  = tfmetal::make_pipeline(ctx_dec, nf16,  nullptr, 0, &bflag, 1, 0);
                pso_gemv_bf12[c][hb] = tfmetal::make_pipeline(ctx_dec, nbf12, nullptr, 0, &bflag, 1, 0);
            }
        }
        if (!pso_win_attn || !pso_chan_qk_split || !pso_enc_flash_attn || !pso_gemv_q8[1][1] || !pso_gemv_bf12[1][1] || !pso_pack_bf12 || !pso_fl_beam_commit) {
            g_last_error = "Pipeline build failed: " + ctx.last_error + " / " + ctx_dec.last_error;
            return false;
        }
        tfmetal::save_archive(ctx);
        tfmetal::save_archive(ctx_dec);

        // Resolve weight offsets & wrap MPSMatrix weight descriptors
        auto load_sub = [&](const std::string& pfx, int C, DaViTSubBlockOff& sb) {
            sb.dw1_w       = off(pfx + ".dw1.w");
            sb.dw1_b       = off(pfx + ".dw1.b");
            sb.attn_ln_w   = off(pfx + ".attn.ln.w");
            sb.attn_ln_b   = off(pfx + ".attn.ln.b");
            sb.attn_qkv_w  = off(pfx + ".attn.qkv.w");
            sb.attn_qkv_b  = off(pfx + ".attn.qkv.b");
            sb.attn_proj_w = off(pfx + ".attn.proj.w");
            sb.attn_proj_b = off(pfx + ".attn.proj.b");
            sb.dw2_w       = off(pfx + ".dw2.w");
            sb.dw2_b       = off(pfx + ".dw2.b");
            sb.ffn_ln_w    = off(pfx + ".ffn.ln.w");
            sb.ffn_ln_b    = off(pfx + ".ffn.ln.b");
            sb.ffn_fc1_w   = off(pfx + ".ffn.fc1.w");
            sb.ffn_fc1_b   = off(pfx + ".ffn.fc1.b");
            sb.ffn_fc2_w   = off(pfx + ".ffn.fc2.w");
            sb.ffn_fc2_b   = off(pfx + ".ffn.fc2.b");

            sb.m_qkv  = wrap_buf(weights.buf, sb.attn_qkv_w,  3 * C, C,     MPSDataTypeFloat16);
            sb.m_proj = wrap_buf(weights.buf, sb.attn_proj_w, C,     C,     MPSDataTypeFloat16);
            sb.m_fc1  = wrap_buf(weights.buf, sb.ffn_fc1_w,   4 * C, C,     MPSDataTypeFloat16);
            sb.m_fc2  = wrap_buf(weights.buf, sb.ffn_fc2_w,   C,     4 * C, MPSDataTypeFloat16);
        };

        for (int s = 0; s < 4; ++s) {
            DaViTStage& st = stages[s];
            int C = st.dim;
            int K_conv = (s == 0) ? 160 : (9 * stages[s - 1].dim);
            std::string cpfx = "vis.conv." + std::to_string(s);
            st.conv_proj_w = off(cpfx + ".proj.w");
            st.conv_proj_b = off(cpfx + ".proj.b");
            st.conv_norm_w = off(cpfx + ".norm.w");
            st.conv_norm_b = off(cpfx + ".norm.b");

            st.m_conv_w = wrap_buf(weights.buf, st.conv_proj_w, C, K_conv, MPSDataTypeFloat16);
            st.mm_conv = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)st.N resultColumns:(NSUInteger)C
                interiorColumns:(NSUInteger)K_conv alpha:1.0 beta:0.0];
            st.mm_qkv = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)st.N resultColumns:(NSUInteger)(3 * C)
                interiorColumns:(NSUInteger)C alpha:1.0 beta:0.0];
            st.mm_proj_res = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)st.N resultColumns:(NSUInteger)C
                interiorColumns:(NSUInteger)C alpha:1.0 beta:1.0];
            st.mm_fc1 = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)st.N resultColumns:(NSUInteger)(4 * C)
                interiorColumns:(NSUInteger)C alpha:1.0 beta:0.0];
            st.mm_fc2_res = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)st.N resultColumns:(NSUInteger)C
                interiorColumns:(NSUInteger)(4 * C) alpha:1.0 beta:1.0];

            st.blocks.resize((size_t)st.depth);
            for (int b = 0; b < st.depth; ++b) {
                std::string bpfx = "vis.s" + std::to_string(s) + ".b" + std::to_string(b);
                load_sub(bpfx + ".sp", C, st.blocks[b].sp);
                load_sub(bpfx + ".ch", C, st.blocks[b].ch);
            }
        }

        o_pos_col         = off("vis.pos_col");
        o_pos_row         = off("vis.pos_row");
        o_temp_emb        = off("vis.temp_emb");
        o_img_proj_w      = off("vis.proj.w");
        o_img_proj_norm_w = off("vis.proj_norm.w");
        o_img_proj_norm_b = off("vis.proj_norm.b");
        m_img_proj_w = wrap_buf(weights.buf, o_img_proj_w, proj_dim, stages[3].dim, MPSDataTypeFloat16);
        mm_img_proj = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
            transposeLeft:NO transposeRight:YES resultRows:577 resultColumns:(NSUInteger)proj_dim
            interiorColumns:(NSUInteger)stages[3].dim alpha:1.0 beta:0.0];

        o_shared_f16   = off_opt("lm.shared.f16");
        o_shared_q8    = off_opt("lm.shared.q8");
        o_shared_s8    = off_opt("lm.shared.s8");
        o_enc_pos      = off("enc.pos_emb");
        o_enc_ln_emb_w = off("enc.ln_emb.w");
        o_enc_ln_emb_b = off("enc.ln_emb.b");

        enc_L.resize((size_t)n_enc);
        for (int l = 0; l < n_enc; ++l) {
            std::string p = "enc.L" + std::to_string(l);
            enc_L[l].qkv_w      = off(p + ".qkv.w");
            enc_L[l].qkv_b      = off(p + ".qkv.b");
            enc_L[l].out_w      = off(p + ".out.w");
            enc_L[l].out_b      = off(p + ".out.b");
            enc_L[l].attn_ln_w  = off(p + ".attn_ln.w");
            enc_L[l].attn_ln_b  = off(p + ".attn_ln.b");
            enc_L[l].fc1_w      = off(p + ".fc1.w");
            enc_L[l].fc1_b      = off(p + ".fc1.b");
            enc_L[l].fc2_w      = off(p + ".fc2.w");
            enc_L[l].fc2_b      = off(p + ".fc2.b");
            enc_L[l].final_ln_w = off(p + ".final_ln.w");
            enc_L[l].final_ln_b = off(p + ".final_ln.b");

            enc_L[l].m_qkv = wrap_buf(weights.buf, enc_L[l].qkv_w, 3 * D, D,    MPSDataTypeFloat16);
            enc_L[l].m_out = wrap_buf(weights.buf, enc_L[l].out_w, D,     D,    MPSDataTypeFloat16);
            enc_L[l].m_fc1 = wrap_buf(weights.buf, enc_L[l].fc1_w, d_ff,  D,    MPSDataTypeFloat16);
            enc_L[l].m_fc2 = wrap_buf(weights.buf, enc_L[l].fc2_w, D,     d_ff, MPSDataTypeFloat16);
        }

        o_dec_pos      = off("dec.pos_emb");
        o_dec_ln_emb_w = off("dec.ln_emb.w");
        o_dec_ln_emb_b = off("dec.ln_emb.b");

        dec_L.resize((size_t)n_dec);
        for (int l = 0; l < n_dec; ++l) {
            std::string p = "dec.L" + std::to_string(l);
            dec_L[l].sa_qkv_f16 = off_opt(p + ".sa_qkv.f16");
            dec_L[l].sa_qkv_q8  = off_opt(p + ".sa_qkv.q8");
            dec_L[l].sa_qkv_s8  = off_opt(p + ".sa_qkv.s8");
            dec_L[l].sa_qkv_b   = off(p + ".sa_qkv.b");
            dec_L[l].sa_out_f16 = off_opt(p + ".sa_out.f16");
            dec_L[l].sa_out_q8  = off_opt(p + ".sa_out.q8");
            dec_L[l].sa_out_s8  = off_opt(p + ".sa_out.s8");
            dec_L[l].sa_out_b   = off(p + ".sa_out.b");
            dec_L[l].sa_ln_w    = off(p + ".sa_ln.w");
            dec_L[l].sa_ln_b    = off(p + ".sa_ln.b");
            dec_L[l].xa_q_f16   = off_opt(p + ".xa_q.f16");
            dec_L[l].xa_q_q8    = off_opt(p + ".xa_q.q8");
            dec_L[l].xa_q_s8    = off_opt(p + ".xa_q.s8");
            dec_L[l].xa_q_b     = off(p + ".xa_q.b");
            dec_L[l].xa_kv_f16  = off_opt(p + ".xa_kv.f16");
            dec_L[l].xa_kv_b    = off(p + ".xa_kv.b");
            dec_L[l].xa_out_f16 = off_opt(p + ".xa_out.f16");
            dec_L[l].xa_out_q8  = off_opt(p + ".xa_out.q8");
            dec_L[l].xa_out_s8  = off_opt(p + ".xa_out.s8");
            dec_L[l].xa_out_b   = off(p + ".xa_out.b");
            dec_L[l].xa_ln_w    = off(p + ".xa_ln.w");
            dec_L[l].xa_ln_b    = off(p + ".xa_ln.b");
            dec_L[l].fc1_f16    = off_opt(p + ".fc1.f16");
            dec_L[l].fc1_q8     = off_opt(p + ".fc1.q8");
            dec_L[l].fc1_s8     = off_opt(p + ".fc1.s8");
            dec_L[l].fc1_b      = off(p + ".fc1.b");
            dec_L[l].fc2_f16    = off_opt(p + ".fc2.f16");
            dec_L[l].fc2_q8     = off_opt(p + ".fc2.q8");
            dec_L[l].fc2_s8     = off_opt(p + ".fc2.s8");
            dec_L[l].fc2_b      = off(p + ".fc2.b");
            dec_L[l].final_ln_w = off(p + ".final_ln.w");
            dec_L[l].final_ln_b = off(p + ".final_ln.b");
            dec_L[l].m_xa_kv    = wrap_buf(weights.buf, dec_L[l].xa_kv_f16, 2 * D, D, MPSDataTypeFloat16);
        }

        // Allocate Private & Shared GPU buffers
        auto mk_priv = [&](size_t bytes) -> id<MTLBuffer> {
            return kept([ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate]);
        };
        auto mk_shared = [&](size_t bytes) -> id<MTLBuffer> {
            return kept([ctx.device newBufferWithLength:bytes options:MTLResourceStorageModeShared]);
        };

        size_t img_pix = (size_t)image_size * image_size;
        b_nchw_in  = mk_shared(img_pix * 3 * 4);
        b_img_nhwc = mk_priv(img_pix * 3 * 4);

        size_t max_vis_elems = (size_t)stages[0].N * stages[0].dim; // 36864 * 128 = 4,718,592
        b_res_a    = mk_priv(max_vis_elems * 4);
        b_res_b    = mk_priv(max_vis_elems * 4);
        b_xnorm    = mk_priv(max_vis_elems * 2);
        b_attn_out = mk_priv(max_vis_elems * 2);
        b_ff       = mk_priv(max_vis_elems * 4 * 2); // 37.75 MB (covers 36864*512, 9216*1152, 2304*2304, 576*4608)
        b_chan_part = mk_priv(256 * 1024 * 4);
        b_chan_attn = mk_priv(32 * 1024 * 2);
        b_img_577   = mk_priv(577 * stages[3].dim * 2);
        b_img_features = mk_priv(577 * proj_dim * 4);

        if (!has_room(g_last_error)) return false;  // MPSMatrix ends the program on nil
        m_img_577      = wrap_buf(b_img_577, 0, 577, stages[3].dim, MPSDataTypeFloat16);
        m_img_features = wrap_buf(b_img_features, 0, 577, proj_dim, MPSDataTypeFloat32);

        // Pre-wrap all DaViT stage scratch MPSMatrices once (zero per-call ObjC allocs!)
        for (int s = 0; s < 4; ++s) {
            DaViTStage& st = stages[s];
            int C = st.dim, N = st.N;
            int K_conv = (s == 0) ? 160 : (9 * stages[s - 1].dim);
            st.m_col      = wrap_buf(b_ff, 0, N, K_conv, MPSDataTypeFloat16);
            st.m_conv_out = wrap_buf((s == 0) ? b_xnorm : b_attn_out, 0, N, C, MPSDataTypeFloat16);
            st.m_xnorm    = wrap_buf(b_xnorm, 0, N, C, MPSDataTypeFloat16);
            st.m_qkv      = wrap_buf(b_ff, 0, N, 3 * C, MPSDataTypeFloat16);
            st.m_aout     = wrap_buf(b_attn_out, 0, N, C, MPSDataTypeFloat16);
            st.m_fc1      = wrap_buf(b_ff, 0, N, 4 * C, MPSDataTypeFloat16);
            st.m_res_a    = wrap_buf(b_res_a, 0, N, C, MPSDataTypeFloat32);
            st.m_res_b    = wrap_buf(b_res_b, 0, N, C, MPSDataTypeFloat32);
        }

        b_enc_prompt = mk_shared(512 * 4);
        b_enc_res    = mk_priv((size_t)kMaxEncLen * D * 4);
        b_enc_f16    = mk_priv((size_t)kMaxEncLen * D * 2);
        b_enc_ff     = mk_priv((size_t)kMaxEncLen * d_ff * 2);
        b_enc_Q      = mk_priv((size_t)H * kMaxEncLen * Dh * 2);
        b_enc_K      = mk_priv((size_t)H * kMaxEncLen * Dh * 2);
        b_enc_V      = mk_priv((size_t)H * kMaxEncLen * Dh * 2);
        b_enc_attn   = mk_priv((size_t)kMaxEncLen * D * 2);

        xkv_f16_layer_bytes = (size_t)H * kMaxEncLen * Dh * 2;
        xkv_q8_layer_bytes  = (size_t)H * kMaxEncLen * Dh;
        xkv_s8_layer_bytes  = (size_t)H * kMaxEncLen * 2 * 2;
        b_xK_f16 = mk_priv((size_t)n_dec * xkv_f16_layer_bytes);
        b_xV_f16 = mk_priv((size_t)n_dec * xkv_f16_layer_bytes);
        b_xK_q8  = mk_priv((size_t)n_dec * xkv_q8_layer_bytes);
        b_xK_s8  = mk_priv((size_t)n_dec * xkv_s8_layer_bytes);
        b_xV_q8  = mk_priv((size_t)n_dec * xkv_q8_layer_bytes);
        b_xV_s8  = mk_priv((size_t)n_dec * xkv_s8_layer_bytes);

        self_kv_layer_bytes = (size_t)kMaxBeams * H * kMaxDecCtx * Dh * 2;
        b_self_K = mk_priv((size_t)n_dec * self_kv_layer_bytes);
        b_self_V = mk_priv((size_t)n_dec * self_kv_layer_bytes);

        int max_dec_rows = 64;
        b_dec_res    = mk_priv((size_t)max_dec_rows * D * 4);
        b_dec_q      = mk_priv((size_t)max_dec_rows * D * 4);
        b_dec_attn   = mk_priv((size_t)max_dec_rows * D * 4);
        b_dec_ff     = mk_priv((size_t)max_dec_rows * d_ff * 4);
        b_xattn_part = mk_priv((size_t)max_dec_rows * H * kXAttnSplit * 66 * 4);
        b_logits     = mk_priv((size_t)kMaxBeams * vocab * 4);
        b_cand_lp    = mk_priv((size_t)kMaxBeams * 16 * 4);
        b_cand_tok   = mk_priv((size_t)kMaxBeams * 16 * 4);

        b_state      = mk_shared(sizeof(DecState));
        b_dec_prompt = mk_shared(64 * 4);
        if (!has_room(g_last_error)) return false;

        m4.init(ctx);
        return true;
    }

    void ensure_resize_bufs(int src_h, int src_w) {
        size_t need_rgb = (size_t)src_h * src_w * 3;
        if (need_rgb > cap_rgb_bytes) {
            cap_rgb_bytes = std::max(need_rgb, (size_t)2048 * 2048 * 3);
            b_rgb_in = kept([ctx.device newBufferWithLength:cap_rgb_bytes options:MTLResourceStorageModeShared]);
        }
        size_t need_tmp = (size_t)src_h * image_size * 3 * 4;
        if (need_tmp > cap_tmp_resize_bytes) {
            cap_tmp_resize_bytes = std::max(need_tmp, (size_t)2048 * image_size * 3 * 4);
            b_resize_tmp = kept([ctx.device newBufferWithLength:cap_tmp_resize_bytes options:MTLResourceStorageModePrivate]);
        }
    }

    // After an image call that failed, the next one makes its buffers again.
    int no_image() {
        cap_rgb_bytes = cap_tmp_resize_bytes = 0;
        drop({ &b_rgb_in, &b_resize_tmp });
        return -1;
    }

    // Encode GPU bicubic resize + ImageNet norm. The caller has made the buffers.
    void encode_preprocess_rgb(id<MTLComputeCommandEncoder> enc, const uint8_t* rgb, int src_h, int src_w) {
        memcpy(b_rgb_in.contents, rgb, (size_t)src_h * src_w * 3);

        ResizeParams rp { src_h, src_w, image_size, image_size };
        [enc setComputePipelineState:pso_resize_h];
        [enc setBuffer:b_rgb_in offset:0 atIndex:0];
        [enc setBuffer:b_resize_tmp offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)image_size, (NSUInteger)src_h, 1)
       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        [enc setComputePipelineState:pso_resize_v_norm];
        [enc setBuffer:b_resize_tmp offset:0 atIndex:0];
        [enc setBuffer:b_img_nhwc offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)image_size, (NSUInteger)image_size, 1)
       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }

    int preprocess_rgb(const uint8_t* rgb, int src_h, int src_w, float* out_nhwc, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            size_t nbytes = (size_t)image_size * image_size * 3 * 4;
            id<MTLBuffer> staging = nil;
            ensure_resize_bufs(src_h, src_w);
            if (out_nhwc) staging = kept([ctx.device newBufferWithLength:nbytes options:MTLResourceStorageModeShared]);
            if (!has_room(g_last_error)) return no_image();
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_preprocess_rgb(enc, rgb, src_h, src_w);
            [enc endEncoding];
            if (out_nhwc) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_img_nhwc sourceOffset:0 toBuffer:staging destinationOffset:0 size:nbytes];
                [blit endEncoding];
            }
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_failed(cb, g_last_error)) return no_image();
            if (out_nhwc) memcpy(out_nhwc, staging.contents, nbytes);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
    }

    // Run full 4-stage DaViT + 2D Pos + Temporal + SpatialMean + Projection -> cached b_img_features[577, 768]
    int encode_image(
        const uint8_t* rgb, int src_h, int src_w,
        const float* nchw_f32,
        int lpc,
        float* out_img_feats,
        double* out_ms)
    {
        sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLBuffer> staging = nil;
            size_t out_bytes = (size_t)577 * proj_dim * 4;
            if (rgb) ensure_resize_bufs(src_h, src_w);
            if (out_img_feats) staging = kept([ctx.device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared]);
            if (!has_room(g_last_error)) return no_image();
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> compute = nil;
            auto begin_compute = [&]() {
                if (!m4.ready) return [cb computeCommandEncoder];
                if (!compute) compute = [cb computeCommandEncoder];
                return compute;
            };
            auto finish_compute = [&](id<MTLComputeCommandEncoder> enc) {
                if (!m4.ready) [enc endEncoding];
            };
            auto close_compute = [&]() {
                if (compute) {
                    [compute endEncoding];
                    compute = nil;
                }
            };
            auto try_gemm = [&](id<MTLBuffer> x, NSUInteger w_off, id<MTLBuffer> out,
                                int m, int n, int k, tfmetal::M4Epi epi,
                                bool has_bias = false, NSUInteger b_off = 0) {
                return m4.ready && m4.encode(begin_compute(), x, 0, weights.buf, w_off,
                                              weights.buf, b_off, has_bias, out, 0,
                                              m, n, k, epi, 1.0f, false, false);
            };
            auto mps_gemm = [&](MPSMatrixMultiplication* mm, MPSMatrix* x, MPSMatrix* w, MPSMatrix* out) {
                close_compute();
                [mm encodeToCommandBuffer:cb leftMatrix:x rightMatrix:w resultMatrix:out];
            };

            auto maybe_commit = [&]() {
                close_compute();
                sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
            };

            if (rgb) {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                encode_preprocess_rgb(enc, rgb, src_h, src_w);
                finish_compute(enc);
            } else if (nchw_f32) {
                int hw = image_size * image_size;
                memcpy(b_nchw_in.contents, nchw_f32, (size_t)hw * 3 * 4);
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_nchw_to_nhwc];
                [enc setBuffer:b_nchw_in offset:0 atIndex:0];
                [enc setBuffer:b_img_nhwc offset:0 atIndex:1];
                [enc setBytes:&hw length:sizeof(hw) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)hw, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                finish_compute(enc);
            }
            if (lpc != 0) maybe_commit();

            id<MTLBuffer> cur_res = b_res_a;
            id<MTLBuffer> nxt_res = b_res_b;
            auto swap_res = [&]() { std::swap(cur_res, nxt_res); };

            const int chan_splits[4] = { 64, 32, 16, 6 };

            for (int s = 0; s < 4; ++s) {
                const DaViTStage& st = stages[s];
                int C = st.dim;
                int N = st.N;
                int H_s = st.H, W_s = st.W;

                // 1. ConvEmbed
                if (s == 0) {
                    // Stage 0: prenorm=False -> im2col(7x7, s=4, p=3) -> SG64 GEMM (3.4x faster than MPS!) -> bias + LN -> cur_res
                    StemIm2ColParams sp { image_size, image_size, H_s, W_s, 160 };
                    FlGemmParams gp_conv { N, C, 160, 0 };
                    ConvPostParams cpp { N, C, eps };
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_im2col_stem];
                    [enc setBuffer:b_img_nhwc offset:0 atIndex:0];
                    [enc setBuffer:b_ff offset:0 atIndex:1];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)W_s, (NSUInteger)H_s, 1)
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                    if (!try_gemm(b_ff, st.conv_proj_w, b_xnorm, N, C, 160, tfmetal::M4_EPI_STORE)) {
                        [enc setComputePipelineState:pso_gemm_sg64];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:st.conv_proj_w atIndex:1];
                        [enc setBuffer:weights.buf offset:st.conv_proj_b atIndex:2];
                        [enc setBuffer:b_xnorm offset:0 atIndex:3];
                        [enc setBytes:&gp_conv length:sizeof(gp_conv) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    [enc setComputePipelineState:pso_conv_bias_ln];
                    [enc setBuffer:b_xnorm offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:st.conv_proj_b atIndex:1];
                    [enc setBuffer:weights.buf offset:st.conv_norm_w atIndex:2];
                    [enc setBuffer:weights.buf offset:st.conv_norm_b atIndex:3];
                    [enc setBuffer:cur_res offset:0 atIndex:4];
                    [enc setBytes:&cpp length:sizeof(cpp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    finish_compute(enc);
                } else {
                    // Stages 1..3: prenorm=True -> LN(prev_C) -> im2col(3x3, s=2, p=1) -> MPS -> +bias -> cur_res
                    const DaViTStage& prev = stages[s - 1];
                    NormParams np { prev.N, prev.dim, eps };
                    DownIm2ColParams dp { prev.H, prev.W, H_s, W_s, prev.dim };
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_ln_f16];
                    [enc setBuffer:cur_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:st.conv_norm_w atIndex:1];
                    [enc setBuffer:weights.buf offset:st.conv_norm_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)prev.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:pso_im2col_3x3_s2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:0];
                    [enc setBuffer:b_ff offset:0 atIndex:1];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(prev.dim / 4), (NSUInteger)W_s, (NSUInteger)H_s)
                   threadsPerThreadgroup:MTLSizeMake(32, 4, 2)];
                    finish_compute(enc);

                    if (!try_gemm(b_ff, st.conv_proj_w, b_attn_out, N, C, 9 * prev.dim, tfmetal::M4_EPI_STORE)) {
                        mps_gemm(st.mm_conv, st.m_col, st.m_conv_w, st.m_conv_out);
                    }

                    AddBias2DParams abp { N, C };
                    enc = begin_compute();
                    [enc setComputePipelineState:pso_f16_bias_to_f32];
                    [enc setBuffer:b_attn_out offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:st.conv_proj_b atIndex:1];
                    [enc setBuffer:cur_res offset:0 atIndex:2];
                    [enc setBytes:&abp length:sizeof(abp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(C / 4), (NSUInteger)N, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    finish_compute(enc);
                }
                if (lpc < 0) maybe_commit();

                MPSMatrix* m_xnorm = st.m_xnorm;
                MPSMatrix* m_qkv   = st.m_qkv;
                MPSMatrix* m_aout  = st.m_aout;
                MPSMatrix* m_fc1   = st.m_fc1;
                MPSMatrix* m_res_a = st.m_res_a;
                MPSMatrix* m_res_b = st.m_res_b;
                auto cur_m_res = [&]() -> MPSMatrix* { return (cur_res == b_res_a) ? m_res_a : m_res_b; };

                DwConvLnParams dwlp { H_s, W_s, C, eps };
                NSUInteger dw_tpg = (NSUInteger)std::min(128, C / 4); // 32 for C=128, 64 for C=256, 128 for C>=512
                bool use_sg64 = (s == 0); // Stage 0 (M=36864): SG64 hits 5.91 TFLOP/s = 3.45x vs MPS!
                AddBias2DParams ab_c { N, C };
                AddBias2DParams ab_4c { N, 4 * C };
                int n_win_w = W_s / window_size;
                int n_win   = (H_s / window_size) * n_win_w;
                WinAttnParams wap { H_s, W_s, C, st.heads, window_size, n_win_w, n_win, 1.0f / sqrtf(32.0f) };
                ChanAttnParams cap { N, C, st.groups, chan_splits[s], 1.0f / sqrtf((float)N) };

                auto run_ffn = [&](const DaViTSubBlockOff& sb) {
                    // conv2 (dwconv + res) + ffn.ln -> nxt_res (fp32) & b_xnorm (fp16)
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_dwconv_res_ln];
                    [enc setBuffer:cur_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:sb.dw2_w atIndex:1];
                    [enc setBuffer:weights.buf offset:sb.dw2_b atIndex:2];
                    [enc setBuffer:weights.buf offset:sb.ffn_ln_w atIndex:3];
                    [enc setBuffer:weights.buf offset:sb.ffn_ln_b atIndex:4];
                    [enc setBuffer:nxt_res offset:0 atIndex:5];
                    [enc setBuffer:b_xnorm offset:0 atIndex:6];
                    [enc setBytes:&dwlp length:sizeof(dwlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)W_s, (NSUInteger)H_s, 1)
                        threadsPerThreadgroup:MTLSizeMake(dw_tpg, 1, 1)];
                    swap_res();

                    if (!try_gemm(b_xnorm, sb.ffn_fc1_w, b_ff, N, 4 * C, C,
                                  tfmetal::M4_EPI_GELU_EXACT, true, sb.ffn_fc1_b)) {
                        if (use_sg64) {
                            FlGemmParams gp1 { N, 4 * C, C, 1 };
                            [enc setComputePipelineState:pso_gemm_sg64];
                            [enc setBuffer:b_xnorm offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:sb.ffn_fc1_w atIndex:1];
                            [enc setBuffer:weights.buf offset:sb.ffn_fc1_b atIndex:2];
                            [enc setBuffer:b_ff offset:0 atIndex:3];
                            [enc setBytes:&gp1 length:sizeof(gp1) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((4 * C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            finish_compute(enc);
                            mps_gemm(st.mm_fc1, m_xnorm, sb.m_fc1, m_fc1);
                            enc = begin_compute();
                            [enc setComputePipelineState:pso_bias_gelu_f16];
                            [enc setBuffer:b_ff offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:sb.ffn_fc1_b atIndex:1];
                            [enc setBytes:&ab_4c length:sizeof(ab_4c) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake((NSUInteger)(4 * C), (NSUInteger)N, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                    }
                    if (!try_gemm(b_ff, sb.ffn_fc2_w, cur_res, N, C, 4 * C,
                                  tfmetal::M4_EPI_RESIDUAL, true, sb.ffn_fc2_b)) {
                        if (use_sg64) {
                            FlGemmParams gp2 { N, C, 4 * C, 2 };
                            [enc setComputePipelineState:pso_gemm_sg64];
                            [enc setBuffer:b_ff offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:sb.ffn_fc2_w atIndex:1];
                            [enc setBuffer:weights.buf offset:sb.ffn_fc2_b atIndex:2];
                            [enc setBuffer:cur_res offset:0 atIndex:3];
                            [enc setBytes:&gp2 length:sizeof(gp2) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            finish_compute(enc);
                            mps_gemm(st.mm_fc2_res, m_fc1, sb.m_fc2, cur_m_res());
                            enc = begin_compute();
                            [enc setComputePipelineState:pso_add_bias_f32];
                            [enc setBuffer:cur_res offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:sb.ffn_fc2_b atIndex:1];
                            [enc setBytes:&ab_c length:sizeof(ab_c) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake((NSUInteger)(C / 4), (NSUInteger)N, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                        }
                    }
                    finish_compute(enc);
                };

                for (int b = 0; b < st.depth; ++b) {
                    const DaViTSubBlockOff& sp = st.blocks[b].sp;
                    const DaViTSubBlockOff& ch = st.blocks[b].ch;

                    // --- (a) Spatial Block ---
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        [enc setComputePipelineState:pso_dwconv_res_ln];
                        [enc setBuffer:cur_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:sp.dw1_w atIndex:1];
                        [enc setBuffer:weights.buf offset:sp.dw1_b atIndex:2];
                        [enc setBuffer:weights.buf offset:sp.attn_ln_w atIndex:3];
                        [enc setBuffer:weights.buf offset:sp.attn_ln_b atIndex:4];
                        [enc setBuffer:nxt_res offset:0 atIndex:5];
                        [enc setBuffer:b_xnorm offset:0 atIndex:6];
                        [enc setBytes:&dwlp length:sizeof(dwlp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)W_s, (NSUInteger)H_s, 1)
                            threadsPerThreadgroup:MTLSizeMake(dw_tpg, 1, 1)];
                        swap_res();

                        if (!try_gemm(b_xnorm, sp.attn_qkv_w, b_ff, N, 3 * C, C, tfmetal::M4_EPI_STORE)) {
                            if (use_sg64) {
                                FlGemmParams gpq { N, 3 * C, C, 0 };
                                [enc setComputePipelineState:pso_gemm_sg64];
                                [enc setBuffer:b_xnorm offset:0 atIndex:0];
                                [enc setBuffer:weights.buf offset:sp.attn_qkv_w atIndex:1];
                                [enc setBuffer:weights.buf offset:sp.attn_qkv_b atIndex:2];
                                [enc setBuffer:b_ff offset:0 atIndex:3];
                                [enc setBytes:&gpq length:sizeof(gpq) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((3 * C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                finish_compute(enc);
                                mps_gemm(st.mm_qkv, m_xnorm, sp.m_qkv, m_qkv);
                                enc = begin_compute();
                            }
                        }

                        [enc setComputePipelineState:pso_win_attn];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:sp.attn_qkv_b atIndex:1];
                        [enc setBuffer:b_attn_out offset:0 atIndex:2];
                        [enc setBytes:&wap length:sizeof(wap) atIndex:3];
                        int n_qtiles = (window_size * window_size + 31) / 32; // 5
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_qtiles, (NSUInteger)st.heads, (NSUInteger)n_win)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (!try_gemm(b_attn_out, sp.attn_proj_w, cur_res, N, C, C,
                                          tfmetal::M4_EPI_RESIDUAL, true, sp.attn_proj_b)) {
                            if (use_sg64) {
                                FlGemmParams gpp { N, C, C, 2 };
                                [enc setComputePipelineState:pso_gemm_sg64];
                                [enc setBuffer:b_attn_out offset:0 atIndex:0];
                                [enc setBuffer:weights.buf offset:sp.attn_proj_w atIndex:1];
                                [enc setBuffer:weights.buf offset:sp.attn_proj_b atIndex:2];
                                [enc setBuffer:cur_res offset:0 atIndex:3];
                                [enc setBytes:&gpp length:sizeof(gpp) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                finish_compute(enc);
                                mps_gemm(st.mm_proj_res, m_aout, sp.m_proj, cur_m_res());
                                enc = begin_compute();
                                [enc setComputePipelineState:pso_add_bias_f32];
                                [enc setBuffer:cur_res offset:0 atIndex:0];
                                [enc setBuffer:weights.buf offset:sp.attn_proj_b atIndex:1];
                                [enc setBytes:&ab_c length:sizeof(ab_c) atIndex:2];
                                [enc dispatchThreads:MTLSizeMake((NSUInteger)(C / 4), (NSUInteger)N, 1)
                               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                            }
                        }
                        finish_compute(enc);
                    }
                    if (lpc == -2) maybe_commit();
                    run_ffn(sp);
                    if (lpc <= -1) maybe_commit();

                    // --- (b) Channel Block ---
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        [enc setComputePipelineState:pso_dwconv_res_ln];
                        [enc setBuffer:cur_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:ch.dw1_w atIndex:1];
                        [enc setBuffer:weights.buf offset:ch.dw1_b atIndex:2];
                        [enc setBuffer:weights.buf offset:ch.attn_ln_w atIndex:3];
                        [enc setBuffer:weights.buf offset:ch.attn_ln_b atIndex:4];
                        [enc setBuffer:nxt_res offset:0 atIndex:5];
                        [enc setBuffer:b_xnorm offset:0 atIndex:6];
                        [enc setBytes:&dwlp length:sizeof(dwlp) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)W_s, (NSUInteger)H_s, 1)
                            threadsPerThreadgroup:MTLSizeMake(dw_tpg, 1, 1)];
                        swap_res();

                        if (!try_gemm(b_xnorm, ch.attn_qkv_w, b_ff, N, 3 * C, C, tfmetal::M4_EPI_STORE)) {
                            if (use_sg64) {
                                FlGemmParams gpq { N, 3 * C, C, 0 };
                                [enc setComputePipelineState:pso_gemm_sg64];
                                [enc setBuffer:b_xnorm offset:0 atIndex:0];
                                [enc setBuffer:weights.buf offset:ch.attn_qkv_w atIndex:1];
                                [enc setBuffer:weights.buf offset:ch.attn_qkv_b atIndex:2];
                                [enc setBuffer:b_ff offset:0 atIndex:3];
                                [enc setBytes:&gpq length:sizeof(gpq) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((3 * C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                finish_compute(enc);
                                mps_gemm(st.mm_qkv, m_xnorm, ch.m_qkv, m_qkv);
                                enc = begin_compute();
                            }
                        }

                        [enc setComputePipelineState:pso_chan_qk_split];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:ch.attn_qkv_b atIndex:1];
                        [enc setBuffer:b_chan_part offset:0 atIndex:2];
                        [enc setBytes:&cap length:sizeof(cap) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cap.splits, (NSUInteger)st.groups, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_chan_softmax];
                        [enc setBuffer:b_chan_part offset:0 atIndex:0];
                        [enc setBuffer:b_chan_attn offset:0 atIndex:1];
                        [enc setBytes:&cap length:sizeof(cap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)st.groups, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_chan_apply];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:ch.attn_qkv_b atIndex:1];
                        [enc setBuffer:b_chan_attn offset:0 atIndex:2];
                        [enc setBuffer:b_attn_out offset:0 atIndex:3];
                        [enc setBytes:&cap length:sizeof(cap) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 31) / 32), (NSUInteger)st.groups, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (!try_gemm(b_attn_out, ch.attn_proj_w, cur_res, N, C, C,
                                          tfmetal::M4_EPI_RESIDUAL, true, ch.attn_proj_b)) {
                            if (use_sg64) {
                                FlGemmParams gpp { N, C, C, 2 };
                                [enc setComputePipelineState:pso_gemm_sg64];
                                [enc setBuffer:b_attn_out offset:0 atIndex:0];
                                [enc setBuffer:weights.buf offset:ch.attn_proj_w atIndex:1];
                                [enc setBuffer:weights.buf offset:ch.attn_proj_b atIndex:2];
                                [enc setBuffer:cur_res offset:0 atIndex:3];
                                [enc setBytes:&gpp length:sizeof(gpp) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((C + 63) / 64), (NSUInteger)((N + 63) / 64), 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                finish_compute(enc);
                                mps_gemm(st.mm_proj_res, m_aout, ch.m_proj, cur_m_res());
                                enc = begin_compute();
                                [enc setComputePipelineState:pso_add_bias_f32];
                                [enc setBuffer:cur_res offset:0 atIndex:0];
                                [enc setBuffer:weights.buf offset:ch.attn_proj_b atIndex:1];
                                [enc setBytes:&ab_c length:sizeof(ab_c) atIndex:2];
                                [enc dispatchThreads:MTLSizeMake((NSUInteger)(C / 4), (NSUInteger)N, 1)
                               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                            }
                        }
                        finish_compute(enc);
                    }
                    if (lpc == -2) maybe_commit();
                    run_ffn(ch);
                    if (lpc != 0) maybe_commit();
                }
            }

            // Image-Feature Fusion & Projection: 2D Pos + Temporal + Spatial Mean + Project (1024 -> 768) + LN
            {
                ImgPosParams ipp { stages[3].H, stages[3].W, stages[3].dim };
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_img_add_pos];
                [enc setBuffer:cur_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:o_pos_col atIndex:1];
                [enc setBuffer:weights.buf offset:o_pos_row atIndex:2];
                [enc setBuffer:weights.buf offset:o_temp_emb atIndex:3];
                [enc setBuffer:b_img_577 offset:0 atIndex:4];
                [enc setBytes:&ipp length:sizeof(ipp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)stages[3].dim, (NSUInteger)stages[3].N, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                [enc setComputePipelineState:pso_img_mean];
                [enc setBuffer:cur_res offset:0 atIndex:0];
                [enc setBuffer:b_img_577 offset:0 atIndex:1];
                [enc setBytes:&ipp length:sizeof(ipp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)stages[3].dim, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                finish_compute(enc);

                if (!try_gemm(b_img_577, o_img_proj_w, b_img_features, 577, proj_dim, stages[3].dim, tfmetal::M4_EPI_FLOAT)) {
                    mps_gemm(mm_img_proj, m_img_577, m_img_proj_w, m_img_features);
                }

                NormParams np { 577, proj_dim, eps };
                enc = begin_compute();
                [enc setComputePipelineState:pso_ln_f32_inplace];
                [enc setBuffer:b_img_features offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:o_img_proj_norm_w atIndex:1];
                [enc setBuffer:weights.buf offset:o_img_proj_norm_b atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(577, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                finish_compute(enc);
            }

            if (out_img_feats) {
                close_compute();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_img_features sourceOffset:0 toBuffer:staging destinationOffset:0 size:out_bytes];
                [blit endEncoding];
            }

            close_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);
            has_cached_img = !tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error);
            if (!has_cached_img) return no_image();
            if (out_img_feats) memcpy(out_img_feats, staging.contents, out_bytes);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 577;
        }
    }

    // Run 6L Post-LN Multimodal BART Encoder + precompute Cross-KV (uses cached b_img_features!)
    int encode_prompt(
        const int* prompt_ids, int prompt_len,
        int lpc, int xkv_q8,
        float* out_enc,
        double* out_ms)
    {
        sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        @autoreleasepool {
            if (!has_cached_img) {
                g_last_error = "encode_prompt called before encode_image";
                return -1;
            }
            int T = 577 + prompt_len;
            if (prompt_len < 0 || T > kMaxEncLen) {
                g_last_error = "Invalid prompt_len for BART encoder";
                return -1;
            }
            auto t0 = std::chrono::steady_clock::now();
            last_enc_len = 0;  // no decode from a prompt that failed
            id<MTLBuffer> staging = nil;
            size_t out_bytes = (size_t)T * D * 4;
            if (out_enc) staging = kept([ctx.device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared]);
            if (!has_room(g_last_error)) return -1;
            if (prompt_len > 0) memcpy(b_enc_prompt.contents, prompt_ids, (size_t)prompt_len * 4);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> compute = nil;
            auto begin_compute = [&]() {
                if (!m4.ready) return [cb computeCommandEncoder];
                if (!compute) compute = [cb computeCommandEncoder];
                return compute;
            };
            auto finish_compute = [&](id<MTLComputeCommandEncoder> enc) {
                if (!m4.ready) [enc endEncoding];
            };
            auto close_compute = [&]() {
                if (compute) {
                    [compute endEncoding];
                    compute = nil;
                }
            };
            auto try_gemm = [&](id<MTLBuffer> x, NSUInteger w_off, id<MTLBuffer> out,
                                int m, int n, int k, tfmetal::M4Epi epi,
                                bool has_bias = false, NSUInteger b_off = 0) {
                return m4.ready && m4.encode(begin_compute(), x, 0, weights.buf, w_off,
                                              weights.buf, b_off, has_bias, out, 0,
                                              m, n, k, epi, 1.0f, false, false);
            };
            auto mps_gemm = [&](MPSMatrixMultiplication* mm, MPSMatrix* x, MPSMatrix* w, MPSMatrix* out) {
                close_compute();
                [mm encodeToCommandBuffer:cb leftMatrix:x rightMatrix:w resultMatrix:out];
            };
            auto maybe_commit = [&]() {
                close_compute();
                sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
            };

            // Merge cached image features (577) + prompt token embeddings + pos_emb + layernorm_embedding
            {
                MergeEmbedParams mep { 577, prompt_len, D, eps };
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_enc_merge_embed];
                [enc setBuffer:b_img_features offset:0 atIndex:0];
                [enc setBuffer:b_enc_prompt offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:o_shared_f16 atIndex:2];
                [enc setBuffer:weights.buf offset:o_enc_pos atIndex:3];
                [enc setBuffer:weights.buf offset:o_enc_ln_emb_w atIndex:4];
                [enc setBuffer:weights.buf offset:o_enc_ln_emb_b atIndex:5];
                [enc setBuffer:b_enc_res offset:0 atIndex:6];
                [enc setBuffer:b_enc_f16 offset:0 atIndex:7];
                [enc setBytes:&mep length:sizeof(mep) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                finish_compute(enc);
            }

            // Reuse cached MPSMatrix wrappers & ops for this sequence length T
            const CachedEncOps& eops = get_enc_ops(T);
            MPSMatrix* m_f16   = eops.m_f16;
            MPSMatrix* m_res   = eops.m_res;
            MPSMatrix* m_qkv   = eops.m_qkv;
            MPSMatrix* m_aout  = eops.m_aout;
            MPSMatrix* m_fc1   = eops.m_fc1;
            MPSMatrix* m_xkv   = eops.m_xkv;
            MPSMatrixMultiplication* mm_qkv = eops.mm_qkv;
            MPSMatrixMultiplication* mm_out = eops.mm_out;
            MPSMatrixMultiplication* mm_fc1 = eops.mm_fc1;
            MPSMatrixMultiplication* mm_fc2 = eops.mm_fc2;
            MPSMatrixMultiplication* mm_xkv = eops.mm_xkv;

            EncQkvParams eqp { T, D, H, Dh };
            FlashAttnParams fap { T, D, H, Dh, 1.0f / sqrtf((float)Dh) };
            ConvPostParams cpp { T, D, eps };
            AddBias2DParams ab_ff { T, d_ff };

            for (int l = 0; l < n_enc; ++l) {
                const EncLayerOff& lay = enc_L[l];
                // Self-Attn (Post-LN: b_enc_f16 is already normalized from previous layer/embedding!)
                if (!try_gemm(b_enc_f16, lay.qkv_w, b_enc_ff, T, 3 * D, D, tfmetal::M4_EPI_STORE)) {
                    mps_gemm(mm_qkv, m_f16, lay.m_qkv, m_qkv);
                }

                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_enc_qkv_split];
                [enc setBuffer:b_enc_ff offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.qkv_b atIndex:1];
                [enc setBuffer:b_enc_Q offset:0 atIndex:2];
                [enc setBuffer:b_enc_K offset:0 atIndex:3];
                [enc setBuffer:b_enc_V offset:0 atIndex:4];
                [enc setBytes:&eqp length:sizeof(eqp) atIndex:5];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(Dh / 4), (NSUInteger)T, (NSUInteger)H)
               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc setComputePipelineState:pso_enc_flash_attn];
                [enc setBuffer:b_enc_Q offset:0 atIndex:0];
                [enc setBuffer:b_enc_K offset:0 atIndex:1];
                [enc setBuffer:b_enc_V offset:0 atIndex:2];
                [enc setBuffer:b_enc_attn offset:0 atIndex:3];
                [enc setBytes:&fap length:sizeof(fap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T + 31) / 32), (NSUInteger)H, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                finish_compute(enc);

                const bool attn_fused = try_gemm(b_enc_attn, lay.out_w, b_enc_res, T, D, D,
                                                tfmetal::M4_EPI_RESIDUAL, true, lay.out_b);
                if (!attn_fused) mps_gemm(mm_out, m_aout, lay.m_out, m_res);
                cpp.skip_bias = attn_fused;

                // Post-LN 1: b_enc_res += out_b -> LN(self_attn_layer_norm) -> b_enc_res & b_enc_f16
                enc = begin_compute();
                [enc setComputePipelineState:pso_enc_add_bias_ln];
                [enc setBuffer:b_enc_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.out_b atIndex:1];
                [enc setBuffer:weights.buf offset:lay.attn_ln_w atIndex:2];
                [enc setBuffer:weights.buf offset:lay.attn_ln_b atIndex:3];
                [enc setBuffer:b_enc_f16 offset:0 atIndex:4];
                [enc setBytes:&cpp length:sizeof(cpp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                finish_compute(enc);

                if (lpc <= -1) maybe_commit();

                // FFN
                if (!try_gemm(b_enc_f16, lay.fc1_w, b_enc_ff, T, d_ff, D,
                              tfmetal::M4_EPI_GELU_EXACT, true, lay.fc1_b)) {
                    mps_gemm(mm_fc1, m_f16, lay.m_fc1, m_fc1);
                    enc = begin_compute();
                    [enc setComputePipelineState:pso_bias_gelu_f16];
                    [enc setBuffer:b_enc_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:lay.fc1_b atIndex:1];
                    [enc setBytes:&ab_ff length:sizeof(ab_ff) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)d_ff, (NSUInteger)T, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                    finish_compute(enc);
                }

                const bool ffn_fused = try_gemm(b_enc_ff, lay.fc2_w, b_enc_res, T, D, d_ff,
                                                tfmetal::M4_EPI_RESIDUAL, true, lay.fc2_b);
                if (!ffn_fused) mps_gemm(mm_fc2, m_fc1, lay.m_fc2, m_res);
                cpp.skip_bias = ffn_fused;

                // Post-LN 2: b_enc_res += fc2_b -> LN(final_layer_norm) -> b_enc_res & b_enc_f16
                enc = begin_compute();
                [enc setComputePipelineState:pso_enc_add_bias_ln];
                [enc setBuffer:b_enc_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:lay.fc2_b atIndex:1];
                [enc setBuffer:weights.buf offset:lay.final_ln_w atIndex:2];
                [enc setBuffer:weights.buf offset:lay.final_ln_b atIndex:3];
                [enc setBuffer:b_enc_f16 offset:0 atIndex:4];
                [enc setBytes:&cpp length:sizeof(cpp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                finish_compute(enc);

                if (lpc > 0 && ((l + 1) % lpc == 0)) maybe_commit();
                else if (lpc < 0) maybe_commit();
            }

            // Precompute Cross-Attention xK, xV for all 6 decoder layers
            for (int l = 0; l < n_dec; ++l) {
                const DecLayerOff& dlay = dec_L[l];
                if (!try_gemm(b_enc_f16, dlay.xa_kv_f16, b_enc_ff, T, 2 * D, D, tfmetal::M4_EPI_STORE)) {
                    mps_gemm(mm_xkv, m_f16, dlay.m_xa_kv, m_xkv);
                }

                id<MTLComputeCommandEncoder> enc = begin_compute();
                if (xkv_q8) {
                    [enc setComputePipelineState:pso_xkv_split_q8];
                    [enc setBuffer:b_enc_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dlay.xa_kv_b atIndex:1];
                    [enc setBuffer:b_xK_q8 offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:2];
                    [enc setBuffer:b_xK_s8 offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:3];
                    [enc setBuffer:b_xV_q8 offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:4];
                    [enc setBuffer:b_xV_s8 offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:5];
                    [enc setBytes:&eqp length:sizeof(eqp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T, (NSUInteger)H, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_xkv_split_f16];
                    [enc setBuffer:b_enc_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dlay.xa_kv_b atIndex:1];
                    [enc setBuffer:b_xK_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:2];
                    [enc setBuffer:b_xV_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:3];
                    [enc setBytes:&eqp length:sizeof(eqp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(Dh / 4), (NSUInteger)T, (NSUInteger)H)
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                }
                finish_compute(enc);
            }

            if (out_enc) {
                close_compute();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_enc_res sourceOffset:0 toBuffer:staging destinationOffset:0 size:out_bytes];
                [blit endEncoding];
            }

            close_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) return -1;
            last_enc_len = T;
            if (out_enc) memcpy(out_enc, staging.contents, out_bytes);
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return T;
        }
    }

    void ensure_bf12_packed() {
        if (bf12_pool.ready) return;
        std::vector<tfmetal::Bf12Spec> specs;
        specs.reserve((size_t)n_dec * 6 + 1);
        auto add = [&](NSUInteger src_off, int N, int K) {
            if (bf12_index.count(src_off)) return;
            bf12_index[src_off] = specs.size();
            specs.push_back({ src_off, N, K });
        };
        add(o_shared_f16, vocab, D);
        for (int l = 0; l < n_dec; ++l) {
            const auto& lay = dec_L[l];
            add(lay.sa_qkv_f16, 3 * D, D);
            add(lay.sa_out_f16, D,     D);
            add(lay.xa_q_f16,   D,     D);
            add(lay.xa_out_f16, D,     D);
            add(lay.fc1_f16,    d_ff,  D);
            add(lay.fc2_f16,    D,     d_ff);
        }
        if (!tfmetal::pack_bf12_pool(ctx_dec, pso_pack_bf12, weights.buf, specs, tfmetal::Bf12Policy::Exact, bf12_pool)) {
            bf12_index.clear();
            bf12_pool.ready = true;
        }
    }

    // Helper: dispatch batched multi-beam GEMV (BF12 / FP16 or Q8_g32)
    void encode_dec_gemv(
        id<MTLComputeCommandEncoder> enc,
        int cap_idx, int qmode, bool has_bias,
        id<MTLBuffer> x_buf, NSUInteger x_off,
        NSUInteger w_f16, NSUInteger w_q8, NSUInteger w_s8, NSUInteger bias_off,
        id<MTLBuffer> y_buf, NSUInteger y_off,
        id<MTLBuffer> sk_buf, NSUInteger sk_off,
        id<MTLBuffer> sv_buf, NSUInteger sv_off,
        int N, int K, int M, int is_prefill, int epi, int b_off)
    {
        int cap = cap_val_for(cap_idx);
        int hb = has_bias ? 1 : 0;
        DecGemvParams gp { N, K, M, is_prefill, epi, D, H, Dh, kMaxDecCtx, b_off };

        if (qmode == 1) {
            int rows_per_tg = (cap == 1) ? 16 : ((cap == 3 || cap == 5) ? 8 : 4);
            NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
            [enc setComputePipelineState:pso_gemv_q8[cap_idx][hb]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:weights.buf offset:w_q8 atIndex:2];
            [enc setBuffer:weights.buf offset:w_s8 atIndex:3];
            [enc setBuffer:weights.buf offset:bias_off atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBuffer:sk_buf offset:sk_off atIndex:6];
            [enc setBuffer:sv_buf offset:sv_off atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        auto it = bf12_index.find(w_f16);
        if (it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid) {
            const auto& bm = bf12_pool.mats[it->second];
            DecBf12Params bp { gp, bm.n_esc, 0 };
            int rows_per_tg = (cap == 8) ? 4 : 8;
            NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
            [enc setComputePipelineState:pso_gemv_bf12[cap_idx][hb]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm.hi8_off atIndex:2];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm.lo4_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm.esc_ptr_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm.esc_col_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm.esc_val_off atIndex:6];
            [enc setBuffer:weights.buf offset:bias_off atIndex:7];
            [enc setBuffer:y_buf offset:y_off atIndex:8];
            [enc setBuffer:sk_buf offset:sk_off atIndex:9];
            [enc setBuffer:sv_buf offset:sv_off atIndex:10];
            [enc setBytes:&bp length:sizeof(bp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        int rows_per_tg = (cap == 1) ? 16 : ((cap == 3 || cap == 5) ? 8 : 4);
        NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
        [enc setComputePipelineState:pso_gemv_f16[cap_idx][hb]];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:weights.buf offset:w_f16 atIndex:2];
        [enc setBuffer:weights.buf offset:bias_off atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBuffer:sk_buf offset:sk_off atIndex:5];
        [enc setBuffer:sv_buf offset:sv_off atIndex:6];
        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Encode 1 full 6L Post-LN BART Decoder forward pass (prefill M rows OR decode B active beams)
    void encode_decoder_forward(
        id<MTLComputeCommandEncoder> enc,
        int M, int is_prefill, int dec_qmode, int xkv_q8)
    {
        int cap_idx = cap_idx_for(M);
        int cap = cap_val_for(cap_idx);

        // 1. Token + Positional Embedding + layernorm_embedding -> b_dec_res [M, D]
        DecEmbedLnParams ep { D, M, 0, is_prefill, 1, eps };
        [enc setComputePipelineState:pso_dec_embed_ln];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_prompt offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_shared_f16 atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_pos atIndex:3];
        [enc setBuffer:weights.buf offset:o_dec_ln_emb_w atIndex:4];
        [enc setBuffer:weights.buf offset:o_dec_ln_emb_b atIndex:5];
        [enc setBuffer:b_dec_res offset:0 atIndex:6];
        [enc setBytes:&ep length:sizeof(ep) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        SelfAttnParams sap { D, H, Dh, kMaxDecCtx, is_prefill, M, 1.0f / sqrtf((float)Dh) };
        CrossAttnParams xap { D, H, Dh, last_enc_len, is_prefill, M, xkv_q8, 1.0f / sqrtf((float)Dh) };
        DecNormParams dnp { D, M, 0, is_prefill, eps };
        int n_bblk = (M + cap - 1) / cap;

        // 2. 6 Post-LN BART Decoder Layers
        for (int l = 0; l < n_dec; ++l) {
            const DecLayerOff& lay = dec_L[l];
            NSUInteger sk_off = (NSUInteger)l * self_kv_layer_bytes;

            // (a) Self-Attention (NO pre-norm; Post-LN after residual!)
            for (int b_off = 0; b_off < M; b_off += cap) {
                encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                    b_dec_res, 0, lay.sa_qkv_f16, lay.sa_qkv_q8, lay.sa_qkv_s8, lay.sa_qkv_b,
                    b_dec_q, 0, b_self_K, sk_off, b_self_V, sk_off,
                    3 * D, D, M, is_prefill, 5, b_off);
            }

            [enc setComputePipelineState:pso_dec_self_attn];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            [enc setBuffer:b_self_K offset:sk_off atIndex:2];
            [enc setBuffer:b_self_V offset:sk_off atIndex:3];
            [enc setBuffer:b_dec_attn offset:0 atIndex:4];
            [enc setBytes:&sap length:sizeof(sap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            for (int b_off = 0; b_off < M; b_off += cap) {
                encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                    b_dec_attn, 0, lay.sa_out_f16, lay.sa_out_q8, lay.sa_out_s8, lay.sa_out_b,
                    b_dec_res, 0, b_self_K, sk_off, b_self_V, sk_off,
                    D, D, M, is_prefill, 1, b_off); // residual add into b_dec_res!
            }

            // Post-LN 1 (in-place on b_dec_res)
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:lay.sa_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:lay.sa_ln_b atIndex:3];
            [enc setBuffer:b_dec_res offset:0 atIndex:4];
            [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // (b) Cross-Attention (NO pre-norm; Post-LN after residual!)
            for (int b_off = 0; b_off < M; b_off += cap) {
                encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                    b_dec_res, 0, lay.xa_q_f16, lay.xa_q_q8, lay.xa_q_s8, lay.xa_q_b,
                    b_dec_q, 0, b_self_K, sk_off, b_self_V, sk_off,
                    D, D, M, is_prefill, 0, b_off);
            }

            [enc setComputePipelineState:pso_xattn_split[cap_idx]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            if (xkv_q8) {
                [enc setBuffer:b_xK_q8 offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:2];
                [enc setBuffer:b_xK_s8 offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:3];
                [enc setBuffer:b_xV_q8 offset:(NSUInteger)l * xkv_q8_layer_bytes atIndex:4];
                [enc setBuffer:b_xV_s8 offset:(NSUInteger)l * xkv_s8_layer_bytes atIndex:5];
            } else {
                [enc setBuffer:b_xK_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:2];
                [enc setBuffer:b_xK_s8  offset:0 atIndex:3];
                [enc setBuffer:b_xV_f16 offset:(NSUInteger)l * xkv_f16_layer_bytes atIndex:4];
                [enc setBuffer:b_xV_s8  offset:0 atIndex:5];
            }
            [enc setBuffer:b_xattn_part offset:0 atIndex:6];
            [enc setBytes:&xap length:sizeof(xap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(kXAttnSplit, (NSUInteger)H, (NSUInteger)n_bblk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dec_xattn_reduce];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_xattn_part offset:0 atIndex:1];
            [enc setBuffer:b_dec_attn offset:0 atIndex:2];
            [enc setBytes:&xap length:sizeof(xap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            for (int b_off = 0; b_off < M; b_off += cap) {
                encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                    b_dec_attn, 0, lay.xa_out_f16, lay.xa_out_q8, lay.xa_out_s8, lay.xa_out_b,
                    b_dec_res, 0, b_self_K, sk_off, b_self_V, sk_off,
                    D, D, M, is_prefill, 1, b_off);
            }

            // Post-LN 2 (in-place on b_dec_res)
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:lay.xa_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:lay.xa_ln_b atIndex:3];
            [enc setBuffer:b_dec_res offset:0 atIndex:4];
            [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // (c) FFN (fc1 + exact GELU -> fc2 + residual -> Post-LN 3!)
            for (int b_off = 0; b_off < M; b_off += cap) {
                encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                    b_dec_res, 0, lay.fc1_f16, lay.fc1_q8, lay.fc1_s8, lay.fc1_b,
                    b_dec_ff, 0, b_self_K, sk_off, b_self_V, sk_off,
                    d_ff, D, M, is_prefill, 2, b_off); // epi=2 => exact GELU!
            }
            for (int b_off = 0; b_off < M; b_off += cap) {
                encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                    b_dec_ff, 0, lay.fc2_f16, lay.fc2_q8, lay.fc2_s8, lay.fc2_b,
                    b_dec_res, 0, b_self_K, sk_off, b_self_V, sk_off,
                    D, d_ff, M, is_prefill, 1, b_off);
            }

            // Post-LN 3 (in-place on b_dec_res)
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:lay.final_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:lay.final_ln_b atIndex:3];
            [enc setBuffer:b_dec_res offset:0 atIndex:4];
            [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    bool reached_limit = false;  // the last decode() stopped at its token limit

    int decode(
        const int* dec_prompt_ids, int dec_prompt_len,
        int beam_size, float length_penalty, int max_new_tokens,
        int eos_id, int no_repeat_ngram, int forced_bos_id,
        int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
        int* out_tokens, int max_out_tokens,
        float* out_score, float* out_first_logits,
        double* out_ms, int forced_eos_at_max, int early_stopping)
    {
        @autoreleasepool {
            if (early_stopping < 0 || early_stopping > 2) { g_last_error = "early_stopping must be 0, 1 or 2"; return -1; }
            if (last_enc_len <= 0) {
                g_last_error = "decode called before encode_prompt";
                return -1;
            }
            if (dec_prompt_len <= 0 || dec_prompt_len > 64) {
                g_last_error = "Invalid dec_prompt_len";
                return -1;
            }
            if (dec_qmode == 0 || logits_qmode == 0) {
                ensure_bf12_packed();
            }
            auto t0 = std::chrono::steady_clock::now();
            beam_size = std::clamp(beam_size, 1, kMaxBeams);
            int cap_steps = std::min(max_new_tokens, kMaxDecCtx - dec_prompt_len - 1);
            if (cap_steps <= 0) cap_steps = 1;
            int K_batch = (steps_per_batch > 0) ? steps_per_batch : 16;

            memcpy(b_dec_prompt.contents, dec_prompt_ids, (size_t)dec_prompt_len * 4);

            DecState* st = (DecState*)b_state.contents;
            memset(st, 0, sizeof(DecState));
            st->pos             = dec_prompt_len - 1;
            st->step            = 0;
            st->max_steps       = cap_steps;
            st->prompt_len      = dec_prompt_len;
            st->beam_size       = beam_size;
            st->active_beams    = 1;
            st->done            = 0;
            st->n_finished      = 0;
            st->target_finished = early_stopping == 1 ? beam_size : (early_stopping == 2 ? -1 : 0);
            st->length_penalty  = length_penalty;
            st->eos_id          = eos_id;
            st->no_repeat_ngram = no_repeat_ngram;
            st->forced_bos_id   = forced_bos_id;
            st->forced_eos_at_max = forced_eos_at_max ? 1 : 0;
            st->ping            = 0;
            st->best_fin_idx    = 0;
            st->beam_score[0]   = 0.0f;
            for (int b = 1; b < kMaxBeams; ++b) st->beam_score[b] = -1e30f;
            for (int i = 0; i < dec_prompt_len; ++i) st->out_tokens[0][0][i] = dec_prompt_ids[i];

            int cap_idx = cap_idx_for(beam_size);
            FilterParams fp { vocab };

            id<MTLBuffer> first_logits_staging = nil;
            if (out_first_logits) {
                first_logits_staging = kept([ctx.device newBufferWithLength:(size_t)vocab * 4 options:MTLResourceStorageModeShared]);
                if (!has_room(g_last_error)) return -1;
            }

            // Batch 0: Prefill dec_prompt_ids + step 0 + up to K_batch-1 zero-sync decode steps!
            {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

                encode_decoder_forward(enc, dec_prompt_len, 1, dec_qmode, xkv_q8);

                // lm_head on last prompt token (row dec_prompt_len - 1) -> b_logits[0]
                encode_dec_gemv(enc, 0, logits_qmode, false,
                    b_dec_res, (NSUInteger)(dec_prompt_len - 1) * D * 4,
                    o_shared_f16, o_shared_q8, o_shared_s8, 0,
                    b_logits, 0, b_self_K, 0, b_self_V, 0,
                    vocab, D, 1, 1, 0, 0);

                if (first_logits_staging) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_logits sourceOffset:0 toBuffer:first_logits_staging destinationOffset:0 size:(size_t)vocab * 4];
                    [blit endEncoding];
                    enc = [cb computeCommandEncoder];
                }

                // Step 0 filter + commit
                [enc setComputePipelineState:pso_fl_filter_topk];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:b_logits offset:0 atIndex:1];
                [enc setBuffer:b_cand_lp offset:0 atIndex:2];
                [enc setBuffer:b_cand_tok offset:0 atIndex:3];
                [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                [enc setComputePipelineState:pso_fl_beam_commit];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                int first_chain = std::min(K_batch - 1, cap_steps - 1);
                for (int k = 0; k < first_chain; ++k) {
                    encode_decoder_forward(enc, beam_size, 0, dec_qmode, xkv_q8);
                    encode_dec_gemv(enc, cap_idx, logits_qmode, false,
                        b_dec_res, 0, o_shared_f16, o_shared_q8, o_shared_s8, 0,
                        b_logits, 0, b_self_K, 0, b_self_V, 0,
                        vocab, D, beam_size, 0, 0, 0);

                    [enc setComputePipelineState:pso_fl_filter_topk];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_logits offset:0 atIndex:1];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:2];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)beam_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_fl_beam_commit];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (tfmetal::cb_failed(cb, g_last_error)) return -1;
            }

            if (first_logits_staging) {
                memcpy(out_first_logits, first_logits_staging.contents, (size_t)vocab * 4);
            }

            // Subsequent zero-sync batches until GPU sets st->done == 1
            while (!st->done && st->step < cap_steps) {
                const int step_before = st->step;
                int rem = std::min(K_batch, cap_steps - st->step);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int k = 0; k < rem; ++k) {
                    encode_decoder_forward(enc, beam_size, 0, dec_qmode, xkv_q8);
                    encode_dec_gemv(enc, cap_idx, logits_qmode, false,
                        b_dec_res, 0, o_shared_f16, o_shared_q8, o_shared_s8, 0,
                        b_logits, 0, b_self_K, 0, b_self_V, 0,
                        vocab, D, beam_size, 0, 0, 0);

                    [enc setComputePipelineState:pso_fl_filter_topk];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_logits offset:0 atIndex:1];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:2];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)beam_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_fl_beam_commit];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (tfmetal::cb_failed(cb, g_last_error)) return -1;
                if (!st->done && st->step <= step_before) {
                    g_last_error = "Florence-2 decode made no progress (GPU state not advancing)";
                    return -1;
                }
            }

            reached_limit = st->step >= cap_steps;
            int bidx = std::clamp(st->best_fin_idx, 0, std::max(0, st->n_finished - 1));
            int n_out = std::min(st->fin_len[bidx], max_out_tokens);
            if (out_tokens && n_out > 0) {
                memcpy(out_tokens, st->fin_tokens[bidx], (size_t)n_out * 4);
            }
            if (out_score) *out_score = st->fin_score[bidx];
            if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return n_out;
        }
    }

    ~Florence2Engine() {
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12_pool);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx_dec);
        tfmetal::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

void tf_fl_destroy(void* handle);
void* tf_fl_create(const char* common_msl, const char* fl_msl, const char* dec_msl, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        std::string p_common = tfmetal::resolve_shader_path(common_msl, "tf_metal_common.metal", "florence2");
        std::string p_fl     = tfmetal::resolve_shader_path(fl_msl, "tf_florence2.metal", "florence2");
        std::string p_dec    = tfmetal::resolve_shader_path(dec_msl, "tf_transformer_dec.metal", "florence2");
        auto* e = new Florence2Engine();
        if (!e->init(p_common, p_fl, p_dec, tfw_path)) {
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
}

void tf_fl_destroy(void* handle) {
    @autoreleasepool {
        if (handle) delete (Florence2Engine*)handle;
    }
}

int tf_fl_reached_limit(void* handle) {
    return handle && ((Florence2Engine*)handle)->reached_limit ? 1 : 0;
}

const char* tf_fl_last_error() {
    return g_last_error.c_str();
}

int tf_fl_get_config(void* handle, int* out_cfg, int max_ints) {
    if (!handle || !out_cfg || max_ints < 8) return -1;
    auto* e = (Florence2Engine*)handle;
    out_cfg[0] = e->image_size;
    out_cfg[1] = e->D;
    out_cfg[2] = e->H;
    out_cfg[3] = e->Dh;
    out_cfg[4] = e->n_enc;
    out_cfg[5] = e->n_dec;
    out_cfg[6] = e->vocab;
    out_cfg[7] = e->max_pos;
    return 8;
}

int tf_fl_bf12_stats(void* handle, int* out) {
    if (!handle || !out) return -1;
    auto* e = (Florence2Engine*)handle;
    e->ensure_bf12_packed();
    tfmetal::bf12_pool_stats(e->bf12_pool, out);
    return 0;
}

int tf_fl_preprocess_rgb(void* handle, const uint8_t* rgb, int src_h, int src_w, float* out_nhwc, double* out_ms) {
    if (!handle || !rgb) return -1;
    return ((Florence2Engine*)handle)->preprocess_rgb(rgb, src_h, src_w, out_nhwc, out_ms);
}

int tf_fl_encode_image(
    void* handle,
    const uint8_t* rgb_or_null, int src_h, int src_w,
    const float* nchw_f32_or_null,
    int lpc,
    float* out_img_feats_opt,
    double* out_ms)
{
    if (!handle) return -1;
    return ((Florence2Engine*)handle)->encode_image(rgb_or_null, src_h, src_w, nchw_f32_or_null, lpc, out_img_feats_opt, out_ms);
}

int tf_fl_encode_prompt(
    void* handle,
    const int* prompt_ids, int prompt_len,
    int lpc, int xkv_q8,
    float* out_enc_opt,
    double* out_ms)
{
    if (!handle) return -1;
    return ((Florence2Engine*)handle)->encode_prompt(prompt_ids, prompt_len, lpc, xkv_q8, out_enc_opt, out_ms);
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
    return ((Florence2Engine*)handle)->decode(
        dec_prompt_ids, dec_prompt_len,
        beam_size, length_penalty, max_new_tokens,
        eos_id, no_repeat_ngram, forced_bos_id,
        dec_qmode, logits_qmode, xkv_q8, steps_per_batch,
        out_tokens, max_out_tokens,
        out_score, out_first_logits_opt, out_ms, forced_eos_at_max, early_stopping);
}

} // extern "C"
