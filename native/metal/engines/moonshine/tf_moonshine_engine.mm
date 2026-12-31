// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Apple Silicon Moonshine (base & tiny) C-ABI Engine.
// Zero PyTorch / MLX / ONNX Runtime / CoreML dependencies at inference time:
// macOS Metal.framework + MetalPerformanceShaders.framework + Foundation.framework ONLY.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#import "tf_metal_core.h"
#include "tf_metal_step.h"
#include "tf_beam_search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

static thread_local std::string g_last_error;

static uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

// Mirror structs from tf_metal_common.metal & tf_moonshine.metal
struct GemmParams { int M, N, K; float scale; };
struct MsGemmGeluParams { int M, N, K, out_f16; };
struct Conv1Params { int N_samples, L1, D; };
struct Gn1Params { int N, L1, D, n_blocks; float eps; int behind; };
struct Im2ColParams { int L_out, C, K, stride; };
struct LnNoBiasParams { int T, D, write_f32; float eps; };
struct EncAttnParams { int T, D, n_heads, head_dim, rotary_dim; float inv_sqrt_hd; };
struct DecGemvParams { int N, K, flags, n_esc; };

struct MsDecState {
    int pos;
    int cur_token;
    int max_tokens;
    int eos_id;
    int T_enc;
    int D, I, n_heads, head_dim, rotary_dim, vocab_size;
    int quant_mode; // shader weight path: 0=fp16, 1=q8_g32, 2=fp32 (BF12 runs its own pipelines)
    int done;
    int n_out;
    int max_cache_len;
    float inv_sqrt_hd;
    int write_logits;
    int pad0;
};

// Of tf_moonshine.metal, section 6
constexpr int kMaxClips = 32;
struct MsClips { int count, done, token[kMaxClips], length[kMaxClips], ended[kMaxClips]; };
struct MsClipsProduct { int N, K; };
struct MsClipsCache { int D, H, hd, rotary, cap, pos; };
struct MsClipsPick { int V, K, share; };
struct MsClipsStep { int shares, cap, max_tokens, eos; };
enum ClipsEnd { CLIPS_STORE, CLIPS_ADD, CLIPS_ADD_BIAS, CLIPS_SWIGLU };

struct EncLayerOff {
    NSUInteger ln1_w, qkv_w, o_w, ln2_w, fc1_w, fc1_b, fc2_w, fc2_b;
};

struct DecMatOff {
    NSUInteger f16 = 0, q8 = 0, q8_s = 0, f32 = 0;
};

struct DecLayerOff {
    NSUInteger ln1_w, ln2_w, ln3_w;
    NSUInteger cross_kv_w;
    DecMatOff self_qkv, self_o, cross_q, cross_o, fc1, fc2;
    NSUInteger fc1_b, fc2_b;
};

struct MoonshineEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    std::vector<id<MTLCommandBuffer>> sent_cbs;  // committed earlier in the current call (same queue)
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;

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
    NSUInteger rope_inv_freq = 0;
    NSUInteger enc_conv1_w = 0, enc_gn_w = 0, enc_gn_b = 0;
    NSUInteger enc_conv2_w = 0, enc_conv2_b = 0;
    NSUInteger enc_conv3_w = 0, enc_conv3_b = 0;
    NSUInteger enc_ln_f_w = 0;
    std::vector<EncLayerOff> enc_layers;

    DecMatOff dec_embed;
    NSUInteger dec_norm_w = 0;
    std::vector<DecLayerOff> dec_layers;

    // Encoder GEMM pipelines (1-encoder zero-MPS-transition!)
    // [tile: 0=32x32, 1=32x64, 2=64x64][mode: 0=store_f16_nobias, 1=res_nobias, 2=res_bias]
    id<MTLComputePipelineState> pso_gemm[3][3] = {{nil}};
    // Fused GEMM + bias + exact GELU [tile: 0=32x32, 1=32x64, 2=64x64]
    id<MTLComputePipelineState> pso_gemm_gelu[3] = {nil};

    // Encoder & Decoder pipelines
    id<MTLComputePipelineState> pso_conv1 = nil;
    id<MTLComputePipelineState> pso_gn1_part = nil;
    id<MTLComputePipelineState> pso_gn1_fin = nil;
    id<MTLComputePipelineState> pso_gn1_apply = nil;
    id<MTLComputePipelineState> pso_im2col = nil;
    id<MTLComputePipelineState> pso_ln_nobias = nil;
    id<MTLComputePipelineState> pso_qkv_rope = nil;
    id<MTLComputePipelineState> pso_enc_fa2 = nil;
    id<MTLComputePipelineState> pso_scatter_ckv = nil;

    id<MTLComputePipelineState> pso_dec_embed = nil;
    id<MTLComputePipelineState> pso_dec_gemv_d = nil;
    id<MTLComputePipelineState> pso_dec_gemv_i = nil;
    id<MTLComputePipelineState> pso_dec_gemv_bf12_d = nil;
    id<MTLComputePipelineState> pso_dec_gemv_bf12_i = nil;
    id<MTLComputePipelineState> pso_dec_ln_swiglu = nil;
    id<MTLComputePipelineState> pso_dec_ln_swiglu_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_lm_head_max = nil;
    id<MTLComputePipelineState> pso_dec_lm_head_max_bf12 = nil;
    id<MTLComputePipelineState> pso_dec_self_attn = nil;
    id<MTLComputePipelineState> pso_dec_cross_attn = nil;
    id<MTLComputePipelineState> pso_dec_cross_attn_part = nil;
    id<MTLComputePipelineState> pso_dec_cross_attn_merge = nil;
    id<MTLComputePipelineState> pso_dec_argmax = nil;
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    id<MTLComputePipelineState> pso_beam_embed = nil;
    id<MTLComputePipelineState> pso_beam_topk = nil;
    id<MTLComputePipelineState> pso_clips_norm = nil, pso_clips_cache = nil, pso_clips_step = nil;
    // For up to 16 clips and for more
    id<MTLComputePipelineState> pso_clips_product[2][4] = {{nil}}, pso_clips_pick[2] = {nil};
    tfmetal::StepAttention clips_self, clips_cross;

    // Decoder weight formats of the C ABI quant_mode. BF12 is opt-in only: it rounds
    // FP16 weights to 12 bits, so fp16 (0) never touches the BF12 pool.
    enum : int { kFp16 = 0, kQ8 = 1, kFp32 = 2, kBf12 = 3 };
    static int shader_mode(int format) { return format == kBf12 ? kFp16 : format; }
    // Bitmask (1 << format) of the weight formats the last call dispatched.
    int last_formats = 0;

    // Lazy BF16 12-bit decoder weight pool (-25% DRAM BW vs FP16, honors TF_METAL_DISABLE_BF12=1)
    tfmetal::Bf12Pool bf12_pool;
    std::unordered_map<NSUInteger, size_t> bf12_index;

    // Dynamic audio/encoder buffers
    int cap_samples = 0;
    int cap_L1 = 0;
    int cap_L2 = 0;
    int cap_T = 0;
    id<MTLBuffer> b_audio = nil;       // Shared [cap_samples] f32
    id<MTLBuffer> b_c1_out = nil;      // Private [cap_L1, D] f32
    id<MTLBuffer> b_gn_pd = nil;       // Private [256] f32
    id<MTLBuffer> b_gn_pd2 = nil;      // Private [256] f32
    id<MTLBuffer> b_gn_stats = nil;    // Private [2] f32
    id<MTLBuffer> b_gn_f16 = nil;      // Private [cap_L1, D] f16
    id<MTLBuffer> b_im2col = nil;      // Private max(cap_L2 * 7 * D, cap_T * 6 * D) f16
    id<MTLBuffer> b_c2_f16 = nil;      // Private [cap_L2, 2*D] f16
    id<MTLBuffer> b_enc_x = nil;       // Private [cap_T, D] f32
    id<MTLBuffer> b_enc_h16 = nil;     // Private [cap_T, D] f16
    id<MTLBuffer> b_enc_qkv16 = nil;   // Private [cap_T, 3*D] f16
    id<MTLBuffer> b_enc_Q = nil;       // Private [n_heads, cap_T, 64] f16
    id<MTLBuffer> b_enc_K = nil;       // Private [n_heads, cap_T, 64] f16
    id<MTLBuffer> b_enc_V = nil;       // Private [n_heads, cap_T, 64] f16
    id<MTLBuffer> b_enc_ctx16 = nil;   // Private [cap_T, D] f16
    id<MTLBuffer> b_enc_mlp16 = nil;   // Private [cap_T, I] f16
    id<MTLBuffer> b_enc_out_s = nil;   // Shared [cap_T, D] f32 (probe only)

    // Precomputed Cross-KV cache per decoder layer: [n_dec] x [clips][n_heads, T_enc, 64] f16 (cacheline-aligned!)
    int cap_cross = 0;  // encoder frames of all clips
    std::vector<id<MTLBuffer>> b_cross_K;
    std::vector<id<MTLBuffer>> b_cross_V;

    // Static decoder workspace
    static constexpr int kMaxCacheLen = 512;
    static constexpr int kMaxCrossSplits = 8;
    int lm_n_tgs = 1024;
    id<MTLBuffer> b_dec_state = nil;      // Shared MsDecState
    id<MTLBuffer> b_dec_out_tok = nil;    // Shared [kMaxCacheLen] int32
    id<MTLBuffer> b_dec_x = nil;          // Private [D] f32
    id<MTLBuffer> b_dec_qkv = nil;        // Private [3*D] f32
    id<MTLBuffer> b_dec_ctx = nil;        // Private [D] f32
    id<MTLBuffer> b_dec_mlp = nil;        // Private [I] f32
    id<MTLBuffer> b_cross_part_ml = nil;  // Private [n_heads, kMaxCrossSplits] float2
    id<MTLBuffer> b_cross_part_a = nil;   // Private [n_heads, kMaxCrossSplits, 32] float2
    id<MTLBuffer> b_tg_mval = nil;        // Private [lm_n_tgs] f32
    id<MTLBuffer> b_tg_midx = nil;        // Private [lm_n_tgs] i32
    id<MTLBuffer> b_dec_logits = nil;  // Shared [vocab_size] f32 (written only on probe)
    std::vector<id<MTLBuffer>> b_self_K; // Private [n_dec] x [n_heads, kMaxCacheLen, hd] f32
    std::vector<id<MTLBuffer>> b_self_V; // Private [n_dec] x [n_heads, kMaxCacheLen, hd] f32
    id<MTLBuffer> b_dummy = nil;
    id<MTLBuffer> b_dec_slots = nil;      // Shared [kMaxCacheLen] i32 zeros: greedy history is row 0

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    DecMatOff load_dec_mat(const std::string& pfx) const {
        DecMatOff m;
        m.f16  = off_opt(pfx + ".f16");
        m.q8   = off_opt(pfx + ".q8");
        m.q8_s = off_opt(pfx + ".q8_s");
        if (offsets.count(pfx + ".f32")) m.f32 = off(pfx + ".f32");
        return m;
    }

    // A buffer of at least 256 bytes. `all` tells whether each one of a group could be made.
    id<MTLBuffer> made(size_t bytes, MTLResourceOptions mode, bool& all) {
        id<MTLBuffer> buffer = [ctx.device newBufferWithLength:std::max<size_t>(bytes, 256) options:mode];
        if (!buffer) all = false;
        return buffer;
    }

    bool make_static_buffers() {
        bool all = true;
        auto mkP = [&](size_t b) { return made(b, MTLResourceStorageModePrivate, all); };
        auto mkS = [&](size_t b) { return made(b, MTLResourceStorageModeShared, all); };

        lm_n_tgs = (vocab_size + 31) / 32;
        b_gn_pd       = mkP(256 * 4);
        b_gn_pd2      = mkP(256 * 4);
        b_gn_stats    = mkP(16);
        b_dec_state   = mkS(sizeof(MsDecState));
        b_dec_out_tok = mkS((size_t)kMaxCacheLen * sizeof(int));
        b_dec_x       = mkP((size_t)D * 4);
        b_dec_qkv     = mkP((size_t)3 * D * 4);
        b_dec_ctx       = mkP((size_t)D * 4);
        b_dec_mlp       = mkP((size_t)I * 4);
        b_cross_part_ml = mkP((size_t)n_heads * kMaxCrossSplits * 8);
        b_cross_part_a  = mkP((size_t)n_heads * kMaxCrossSplits * 32 * 8);
        b_tg_mval       = mkP((size_t)lm_n_tgs * 4);
        b_tg_midx     = mkP((size_t)lm_n_tgs * 4);
        b_dec_logits  = mkS((size_t)vocab_size * 4);
        b_dummy       = mkP(256);
        b_dec_slots   = mkS((size_t)kMaxCacheLen * sizeof(int));
        if (b_dec_slots) memset([b_dec_slots contents], 0, (size_t)kMaxCacheLen * sizeof(int));

        b_self_K.resize(n_dec);
        b_self_V.resize(n_dec);
        size_t kv_bytes = (size_t)n_heads * kMaxCacheLen * head_dim * 4;
        for (int l = 0; l < n_dec; ++l) {
            b_self_K[l] = mkP(kv_bytes);
            b_self_V[l] = mkP(kv_bytes);
        }
        return all;
    }

    bool ensure_audio_buffers(int n_samples, int L1, int L2, int T_enc, int clips) {
        bool all = true;
        auto mkP = [&](size_t b) { return made(b, MTLResourceStorageModePrivate, all); };
        auto mkS = [&](size_t b) { return made(b, MTLResourceStorageModeShared, all); };

        if (n_samples * clips > cap_samples) {
            cap_samples = std::max(160000, ((n_samples * clips + 32767) / 32768) * 32768);
            b_audio = mkS((size_t)cap_samples * 4);
        }
        if (L1 > cap_L1 || L2 > cap_L2 || T_enc > cap_T) {
            cap_L1 = std::max(cap_L1, std::max(2560, ((L1 + 511) / 512) * 512));
            cap_L2 = std::max(cap_L2, std::max(896,  ((L2 + 255) / 256) * 256));
            cap_T  = std::max(cap_T,  std::max(512,  ((T_enc + 255) / 256) * 256));

            b_c1_out    = mkP((size_t)cap_L1 * D * 4);
            b_gn_f16    = mkP((size_t)cap_L1 * D * 2);
            size_t im_el = std::max((size_t)cap_L2 * 7 * D, (size_t)cap_T * 6 * D);
            b_im2col    = mkP(im_el * 2);
            b_c2_f16    = mkP((size_t)cap_L2 * 2 * D * 2);
            b_enc_x     = mkP((size_t)cap_T * D * 4);
            b_enc_h16   = mkP((size_t)cap_T * D * 2);
            b_enc_qkv16 = mkP((size_t)cap_T * 3 * D * 2);
            b_enc_Q     = mkP((size_t)n_heads * cap_T * 64 * 2);
            b_enc_K     = mkP((size_t)n_heads * cap_T * 64 * 2);
            b_enc_V     = mkP((size_t)n_heads * cap_T * 64 * 2);
            b_enc_ctx16 = mkP((size_t)cap_T * D * 2);
            b_enc_mlp16 = mkP((size_t)cap_T * I * 2);
            b_enc_out_s = mkS((size_t)cap_T * D * 4);
        }
        if (T_enc * clips > cap_cross) {
            cap_cross = std::max(cap_T, T_enc * clips);
            b_cross_K.resize(n_dec);
            b_cross_V.resize(n_dec);
            for (int l = 0; l < n_dec; ++l) {
                b_cross_K[l] = mkP((size_t)n_heads * cap_cross * 64 * 2);
                b_cross_V[l] = mkP((size_t)n_heads * cap_cross * 64 * 2);
            }
        }
        if (!all) cap_samples = cap_L1 = cap_L2 = cap_T = cap_cross = 0;  // the next call makes all of them again
        return all;
    }

    static void pick_tile(int M, int N, int& tile, int& bm, int& bn) {
        if (M <= 192 && N <= 512) { tile = 0; bm = 32; bn = 32; }
        else if (M <= 192)        { tile = 1; bm = 32; bn = 64; }
        else                      { tile = 2; bm = 64; bn = 64; }
    }

    // Encode FP16 GEMM inside the open compute encoder (mode: 0=store_f16, 1=res_nobias, 2=res_bias)
    void encode_enc_gemm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X_f16, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out_buf, int M, int N, int K, int mode)
    {
        if (m4.ready) {
            const int epi = (mode == 0) ? tfmetal::M4_EPI_STORE : tfmetal::M4_EPI_RESIDUAL;
            const bool has_bias = (mode == 2);
            if (m4.encode(enc, X_f16, 0, weights.buf, w_off, weights.buf, b_off, has_bias,
                          out_buf, 0, M, N, K, epi, 1.0f)) {
                return;
            }
        }
        int tile, bm, bn;
        pick_tile(M, N, tile, bm, bn);
        GemmParams gp{M, N, K, 1.0f};
        [enc setComputePipelineState:pso_gemm[tile][mode]];
        [enc setBuffer:X_f16 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Fused simdgroup_matrix FP16 GEMM + bias + exact GELU -> FP16 or FP32!
    void encode_enc_gemm_gelu(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> X_f16, NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> out_buf, int M, int N, int K, int out_f16)
    {
        if (out_f16 != 0 && m4.ready) {
            if (m4.encode(enc, X_f16, 0, weights.buf, w_off, weights.buf, b_off, true,
                          out_buf, 0, M, N, K, tfmetal::M4_EPI_GELU_EXACT, 1.0f)) {
                return;
            }
        }
        int tile, bm, bn;
        pick_tile(M, N, tile, bm, bn);
        MsGemmGeluParams gp{M, N, K, out_f16};
        [enc setComputePipelineState:pso_gemm_gelu[tile]];
        [enc setBuffer:X_f16 offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    bool load_metadata(const std::string& json_path) {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
        if (!data) { g_last_error = "Cannot read metadata JSON: " + json_path; return false; }
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (!root || ![root isKindOfClass:[NSDictionary class]]) { g_last_error = "Invalid JSON"; return false; }

        auto gi = [&](NSString* k, int def) { NSNumber* v = root[k]; return v ? [v intValue] : def; };
        D            = gi(@"hidden_size", 416);
        I            = gi(@"intermediate_size", 1664);
        n_enc        = gi(@"n_enc_layers", 8);
        n_dec        = gi(@"n_dec_layers", 8);
        n_heads      = gi(@"n_heads", 8);
        head_dim     = gi(@"head_dim", D / n_heads);
        rotary_dim   = gi(@"rotary_dim", 32);
        vocab_size   = gi(@"vocab_size", 32768);
        bos_id       = gi(@"bos_token_id", 1);
        eos_id       = gi(@"eos_token_id", 2);
        max_pos      = gi(@"max_position_embeddings", 194);
        has_fp32_dec = [root[@"has_fp32_dec"] boolValue];

        NSDictionary* offs = root[@"offsets"];
        for (NSString* k in offs) {
            offsets[std::string([k UTF8String])] = (NSUInteger)[offs[k] unsignedLongLongValue];
        }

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
        return true;
    }

    bool init_pipelines() {
        NSString* gnames[3]     = {@"gemm_sg_f16_32x32", @"gemm_sg_f16_32x64", @"gemm_sg_f16_64x64"};
        NSString* gelu_names[3] = {@"ms_gemm_sg_f16_gelu_32x32", @"ms_gemm_sg_f16_gelu_32x64", @"ms_gemm_sg_f16_gelu_64x64"};
        const int epis[3]       = {0, 4, 4}; // 0=EPI_STORE(f16), 4=EPI_RESIDUAL(f32)
        const bool hbs[3]       = {false, false, true};
        for (int t = 0; t < 3; ++t) {
            for (int m = 0; m < 3; ++m) {
                pso_gemm[t][m] = tfmetal::make_pipeline(ctx, gnames[t], &epis[m], 1, &hbs[m], 1, 1);
                if (!pso_gemm[t][m]) { g_last_error = ctx.last_error; return false; }
            }
            pso_gemm_gelu[t] = tfmetal::make_pipeline(ctx, gelu_names[t]);
            if (!pso_gemm_gelu[t]) { g_last_error = ctx.last_error; return false; }
        }

        auto mk = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLComputePipelineState> p = tfmetal::make_pipeline(ctx, name);
            if (!p) g_last_error = ctx.last_error;
            return p;
        };
        NSString* fa2_name = (head_dim <= 40) ? @"ms_enc_flash_attn_d40"
                           : ((head_dim <= 56) ? @"ms_enc_flash_attn_d56" : @"ms_enc_flash_attn_d64");
        pso_conv1                = mk(@"ms_conv1_tanh_f32");
        pso_gn1_part             = mk(@"ms_gn1_partial_f32");
        pso_gn1_fin              = mk(@"ms_gn1_finalize_f32");
        pso_gn1_apply            = mk(@"ms_gn1_apply_f32_to_f16");
        pso_im2col               = mk(@"ms_im2col_strided_f16");
        pso_ln_nobias            = mk(@"ms_layernorm_nobias");
        pso_qkv_rope             = mk(@"ms_enc_qkv_rope_split");
        pso_enc_fa2              = mk(fa2_name);
        pso_scatter_ckv          = mk(@"ms_scatter_cross_kv");
        pso_dec_embed            = mk(@"ms_dec_embed");
        pso_dec_gemv_d           = mk(@"ms_dec_gemv_4r_d");
        pso_dec_gemv_i           = mk(@"ms_dec_gemv_4r_i");
        pso_dec_gemv_bf12_d      = mk(@"ms_dec_gemv_2r_bf12_d");
        pso_dec_gemv_bf12_i      = mk(@"ms_dec_gemv_2r_bf12_i");
        pso_dec_ln_swiglu        = mk(@"ms_dec_ln_gemv_swiglu");
        pso_dec_ln_swiglu_bf12   = mk(@"ms_dec_ln_gemv_swiglu_bf12");
        pso_dec_lm_head_max      = mk(@"ms_dec_lm_head_max");
        pso_dec_lm_head_max_bf12 = mk(@"ms_dec_lm_head_max_bf12");
        pso_dec_self_attn        = mk(@"ms_dec_rope_self_attn");
        pso_dec_cross_attn       = mk(@"ms_dec_cross_attn");
        pso_dec_cross_attn_part  = mk(@"ms_dec_cross_attn_part");
        pso_dec_cross_attn_merge = mk(@"ms_dec_cross_attn_merge");
        pso_dec_argmax           = mk(@"ms_dec_argmax_embed_step");
        pso_pack_bf12            = mk(@"ms_pack_bf12");
        pso_beam_embed           = mk(@"ms_beam_embed");
        pso_beam_topk            = mk(@"ms_beam_logprob_topk");
        const bool clips_ready = init_clips(mk);
        tfmetal::save_archive(ctx);
        if (!make_static_buffers()) {
            g_last_error = "Not enough memory for the decoder";
            return false;
        }
        return pso_enc_fa2 != nil && pso_dec_argmax != nil && pso_pack_bf12 != nil &&
               pso_dec_gemv_bf12_d != nil && pso_dec_gemv_bf12_i != nil &&
               pso_dec_cross_attn_part != nil && pso_dec_cross_attn_merge != nil &&
               pso_dec_ln_swiglu_bf12 != nil && pso_dec_lm_head_max_bf12 != nil &&
               pso_beam_embed != nil && pso_beam_topk != nil && clips_ready;
    }

    bool init_clips(const std::function<id<MTLComputePipelineState>(NSString*)>& mk) {
        pso_clips_norm  = mk(@"ms_clips_norm");
        pso_clips_cache = mk(@"ms_clips_cache");
        pso_clips_step  = mk(@"ms_clips_step");
        clips_self.attn  = mk(@"step_attn_f32");
        clips_cross.attn = mk(@"step_attn_f32_f16");
        clips_self.merge = clips_cross.merge = mk(@"step_attn_merge_f32");
        bool ready = pso_clips_norm && pso_clips_cache && pso_clips_step && clips_self.attn && clips_cross.attn && clips_self.merge;
        for (int many = 0; many < 2; ++many) {
            for (int end = CLIPS_STORE; end <= CLIPS_SWIGLU; ++end) {
                pso_clips_product[many][end] = tfmetal::make_pipeline(ctx, many ? @"ms_clips_product_2" : @"ms_clips_product_1", &end, 1, nullptr, 0, 0, 20);
                ready = ready && pso_clips_product[many][end];
            }
            pso_clips_pick[many] = mk(many ? @"ms_clips_pick_4" : @"ms_clips_pick_1");
            ready = ready && pso_clips_pick[many];
        }
        if (!ready && g_last_error.empty()) g_last_error = ctx.last_error;
        return ready;
    }

    void ensure_bf12_packed() {
        if (bf12_pool.ready) return;
        std::vector<tfmetal::Bf12Spec> specs;
        specs.reserve((size_t)n_dec * 6 + 1);
        auto add = [&](NSUInteger src_off, int N, int K) {
            if (src_off == 0 || bf12_index.count(src_off)) return;
            bf12_index[src_off] = specs.size();
            specs.push_back({ src_off, N, K });
        };
        add(dec_embed.f16, vocab_size, D);
        for (int l = 0; l < n_dec; ++l) {
            const auto& ly = dec_layers[l];
            add(ly.self_qkv.f16, 3 * D, D);
            add(ly.self_o.f16,   D,     D);
            add(ly.cross_q.f16,  D,     D);
            add(ly.cross_o.f16,  D,     D);
            add(ly.fc1.f16,      2 * I, D);
            add(ly.fc2.f16,      D,     I);
        }
        if (!tfmetal::pack_bf12_pool(ctx, pso_pack_bf12, weights.buf, specs, tfmetal::Bf12Policy::Rounded, bf12_pool)) {
            bf12_index.clear();
            bf12_pool.ready = true;
        }
    }

    const tfmetal::Bf12Matrix* lookup_bf12(NSUInteger f16_off) const {
        auto it = bf12_index.find(f16_off);
        if (it != bf12_index.end() && it->second < bf12_pool.mats.size() && bf12_pool.mats[it->second].valid) {
            return &bf12_pool.mats[it->second];
        }
        return nullptr;
    }

    NSUInteger pick_w(const DecMatOff& m, int qm) const {
        if (qm == kQ8) return m.q8;
        if (qm == kFp32 && m.f32 != 0) return m.f32;
        return m.f16;
    }

    // Record the format pick_w() serves for a non-BF12 dispatch.
    void note_format(const DecMatOff& m, int qm) {
        last_formats |= 1 << (qm == kQ8 ? kQ8 : (qm == kFp32 && m.f32 != 0) ? kFp32 : kFp16);
    }

    // Decoder activations for `rows` rows decoded in lockstep (greedy: 1 row).
    struct DecRows {
        int rows = 1;
        id<MTLBuffer> x, qkv, ctx, mlp, part_ml, part_a, tg_mval, tg_midx, logits;
        id<MTLBuffer> kv = nil;   // beam: [L*2][rows][H][cap][hd] f32; nil = greedy b_self_K/V
        NSUInteger kv_plane = 0;  // bytes per (layer, K|V) plane of kv
        id<MTLBuffer> slots;      // [rows][cap] i32: physical cache row of each history position
    };

    DecRows greedy_rows() const {
        DecRows d;
        d.x = b_dec_x; d.qkv = b_dec_qkv; d.ctx = b_dec_ctx; d.mlp = b_dec_mlp;
        d.part_ml = b_cross_part_ml; d.part_a = b_cross_part_a;
        d.tg_mval = b_tg_mval; d.tg_midx = b_tg_midx; d.logits = b_dec_logits;
        d.slots = b_dec_slots;
        return d;
    }

    void encode_dec_gemv(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> x_in, const DecMatOff& mat, NSUInteger bias_off, NSUInteger ln_w_off,
        id<MTLBuffer> out, int N, int K, int flags, int qm, int rows)
    {
        if (const auto* bm = (qm == kBf12) ? lookup_bf12(mat.f16) : nullptr) {
            last_formats |= 1 << kBf12;
            DecGemvParams gp{N, K, flags, bm->n_esc};
            [enc setComputePipelineState:(K <= 512 ? pso_dec_gemv_bf12_d : pso_dec_gemv_bf12_i)];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:x_in offset:0 atIndex:1];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:2];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:3];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:6];
            [enc setBuffer:weights.buf offset:bias_off atIndex:7];
            [enc setBuffer:weights.buf offset:ln_w_off atIndex:8];
            [enc setBuffer:out offset:0 atIndex:9];
            [enc setBytes:&gp length:sizeof(gp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 7) / 8), (NSUInteger)rows, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        note_format(mat, qm);
        DecGemvParams gp{N, K, flags, 0};
        [enc setComputePipelineState:(K <= 512 ? pso_dec_gemv_d : pso_dec_gemv_i)];
        [enc setBuffer:b_dec_state offset:0 atIndex:0];
        [enc setBuffer:x_in offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:pick_w(mat, qm) atIndex:2];
        [enc setBuffer:weights.buf offset:mat.q8_s atIndex:3];
        [enc setBuffer:weights.buf offset:bias_off atIndex:4];
        [enc setBuffer:weights.buf offset:ln_w_off atIndex:5];
        [enc setBuffer:out offset:0 atIndex:6];
        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 15) / 16), (NSUInteger)rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Every decoder layer and the LM head for d.rows rows (each row's input
    // embedding already in d.x). Leaves per-TG maxima (and logits when
    // st->write_logits) for the greedy argmax or the beam top-K.
    void encode_dec_layers(id<MTLComputeCommandEncoder> enc, int qm, int T_enc, const DecRows& d) {
        const int rows = d.rows;
        const NSUInteger R = (NSUInteger)rows;
        const int cross_splits = (T_enc > 128) ? std::min(kMaxCrossSplits, std::max(2, (T_enc + 127) / 128)) : 1;
        // Decoder layers (fused LN in QKV, cross_q, SwiGLU)
        for (int l = 0; l < n_dec; ++l) {
            const auto& ly = dec_layers[l];
            // Self-Attention: Fused(LN1 + QKV) -> RoPE+KV-cache+CausalAttn -> O_proj + residual
            encode_dec_gemv(enc, d.x, ly.self_qkv, 0, ly.ln1_w, d.qkv, 3 * D, D, 4 /*ln*/, qm, rows);

            [enc setComputePipelineState:pso_dec_self_attn];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:d.qkv offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:rope_inv_freq atIndex:2];
            if (d.kv) {
                [enc setBuffer:d.kv offset:(NSUInteger)(2 * l) * d.kv_plane atIndex:3];
                [enc setBuffer:d.kv offset:(NSUInteger)(2 * l + 1) * d.kv_plane atIndex:4];
            } else {
                [enc setBuffer:b_self_K[l] offset:0 atIndex:3];
                [enc setBuffer:b_self_V[l] offset:0 atIndex:4];
            }
            [enc setBuffer:d.ctx offset:0 atIndex:5];
            [enc setBuffer:d.slots offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_dec_gemv(enc, d.ctx, ly.self_o, 0, 0, d.x, D, D, 2 /*res*/, qm, rows);

            // Cross-Attention: Fused(LN2 + Q_cross) -> Split-K CrossAttn across all cores -> O_cross + residual
            encode_dec_gemv(enc, d.x, ly.cross_q, 0, ly.ln2_w, d.qkv, D, D, 4 /*ln*/, qm, rows);

            if (cross_splits > 1) {
                [enc setComputePipelineState:pso_dec_cross_attn_part];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:d.qkv offset:0 atIndex:1];
                [enc setBuffer:b_cross_K[l] offset:0 atIndex:2];
                [enc setBuffer:b_cross_V[l] offset:0 atIndex:3];
                [enc setBuffer:d.part_ml offset:0 atIndex:4];
                [enc setBuffer:d.part_a offset:0 atIndex:5];
                [enc setBytes:&cross_splits length:sizeof(cross_splits) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, (NSUInteger)cross_splits, R)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_dec_cross_attn_merge];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:d.part_ml offset:0 atIndex:1];
                [enc setBuffer:d.part_a offset:0 atIndex:2];
                [enc setBuffer:d.ctx offset:0 atIndex:3];
                [enc setBytes:&cross_splits length:sizeof(cross_splits) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, R, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                [enc setComputePipelineState:pso_dec_cross_attn];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:d.qkv offset:0 atIndex:1];
                [enc setBuffer:b_cross_K[l] offset:0 atIndex:2];
                [enc setBuffer:b_cross_V[l] offset:0 atIndex:3];
                [enc setBuffer:d.ctx offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, R, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            }

            encode_dec_gemv(enc, d.ctx, ly.cross_o, 0, 0, d.x, D, D, 2 /*res*/, qm, rows);

            // SwiGLU MLP: Fused(LN3 + fc1 + SwiGLU) -> fc2 + bias + residual
            if (const auto* bm = (qm == kBf12) ? lookup_bf12(ly.fc1.f16) : nullptr) {
                last_formats |= 1 << kBf12;
                DecGemvParams gp{2 * I, D, 0, bm->n_esc};
                [enc setComputePipelineState:pso_dec_ln_swiglu_bf12];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:d.x offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:ly.ln3_w atIndex:2];
                [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:3];
                [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:4];
                [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:5];
                [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:6];
                [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:7];
                [enc setBuffer:weights.buf offset:ly.fc1_b atIndex:8];
                [enc setBuffer:d.mlp offset:0 atIndex:9];
                [enc setBytes:&gp length:sizeof(gp) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 15) / 16), R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                note_format(ly.fc1, qm);
                [enc setComputePipelineState:pso_dec_ln_swiglu];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:d.x offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:ly.ln3_w atIndex:2];
                [enc setBuffer:weights.buf offset:pick_w(ly.fc1, qm) atIndex:3];
                [enc setBuffer:weights.buf offset:ly.fc1.q8_s atIndex:4];
                [enc setBuffer:weights.buf offset:ly.fc1_b atIndex:5];
                [enc setBuffer:d.mlp offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((I + 15) / 16), R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            encode_dec_gemv(enc, d.mlp, ly.fc2, ly.fc2_b, 0, d.x, D, I, 3 /*bias+res*/, qm, rows);
        }

        // Fused(dec.norm + tied LM head [vocab_size, D] + per-TG max)
        if (const auto* bm = (qm == kBf12) ? lookup_bf12(dec_embed.f16) : nullptr) {
            last_formats |= 1 << kBf12;
            DecGemvParams gp{vocab_size, D, 4, bm->n_esc};
            [enc setComputePipelineState:pso_dec_lm_head_max_bf12];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:d.x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:dec_norm_w atIndex:2];
            [enc setBuffer:bf12_pool.b_hi8 offset:bm->hi8_off atIndex:3];
            [enc setBuffer:bf12_pool.b_lo4 offset:bm->lo4_off atIndex:4];
            [enc setBuffer:bf12_pool.b_esc_ptr offset:bm->esc_ptr_off atIndex:5];
            [enc setBuffer:bf12_pool.b_esc_col offset:bm->esc_col_off atIndex:6];
            [enc setBuffer:bf12_pool.b_esc_val offset:bm->esc_val_off atIndex:7];
            [enc setBuffer:d.tg_mval offset:0 atIndex:8];
            [enc setBuffer:d.tg_midx offset:0 atIndex:9];
            [enc setBuffer:d.logits offset:0 atIndex:10];
            [enc setBytes:&gp length:sizeof(gp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lm_n_tgs, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            note_format(dec_embed, qm);
            [enc setComputePipelineState:pso_dec_lm_head_max];
            [enc setBuffer:b_dec_state offset:0 atIndex:0];
            [enc setBuffer:d.x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:dec_norm_w atIndex:2];
            [enc setBuffer:weights.buf offset:pick_w(dec_embed, qm) atIndex:3];
            [enc setBuffer:weights.buf offset:dec_embed.q8_s atIndex:4];
            [enc setBuffer:d.tg_mval offset:0 atIndex:5];
            [enc setBuffer:d.tg_midx offset:0 atIndex:6];
            [enc setBuffer:d.logits offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)lm_n_tgs, R, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_dec_step(id<MTLComputeCommandEncoder> enc, int qm, int T_enc) {
        encode_dec_layers(enc, qm, T_enc, greedy_rows());
        // Argmax + next-token embed!
        [enc setComputePipelineState:pso_dec_argmax];
        [enc setBuffer:b_dec_state offset:0 atIndex:0];
        [enc setBuffer:b_tg_mval offset:0 atIndex:1];
        [enc setBuffer:b_tg_midx offset:0 atIndex:2];
        [enc setBuffer:weights.buf offset:dec_embed.f32 atIndex:3];
        [enc setBuffer:b_dec_x offset:0 atIndex:4];
        [enc setBuffer:b_dec_out_tok offset:0 atIndex:5];
        [enc setBytes:&lm_n_tgs length:sizeof(lm_n_tgs) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    // ---------------------------------------------------------------- beam search
    // Rows = beams decoded in lockstep; the shared host controller (tfbeam::Search)
    // picks each step's parents and tokens from every row's top 2*beams log-probs.
    static constexpr int kMaxBeams = 8;
    static constexpr int kMaxKeep = 2 * kMaxBeams;
    int beam_rows_cap = 0;
    int beam_cache_cap = 0;
    id<MTLBuffer> b_beam_x = nil, b_beam_qkv = nil, b_beam_ctx = nil, b_beam_mlp = nil;
    id<MTLBuffer> b_beam_part_ml = nil, b_beam_part_a = nil, b_beam_tg_mval = nil, b_beam_tg_midx = nil;
    id<MTLBuffer> b_beam_logits = nil;   // Private [rows, vocab] f32
    id<MTLBuffer> b_beam_lp = nil;       // Shared [rows, 2*beams] f32 (top-K log-probs)
    id<MTLBuffer> b_beam_topk = nil;     // Shared [rows, 2*beams] i32 (top-K tokens)
    id<MTLBuffer> b_beam_tokens = nil;   // Shared [rows] i32 (next input token per row)
    id<MTLBuffer> b_beam_slots = nil;    // Shared [rows, cap] i32 (physical row of each position)
    id<MTLBuffer> b_beam_kv = nil;       // Private [L*2][rows][H][cap][hd] f32 self-attention cache

    bool ensure_beam_buffers(int rows, int cap) {
        bool all = true;
        auto mkP = [&](size_t b) { return made(b, MTLResourceStorageModePrivate, all); };
        auto mkS = [&](size_t b) { return made(b, MTLResourceStorageModeShared, all); };
        if (rows > beam_rows_cap) {
            const size_t R = (size_t)rows;
            b_beam_x       = mkP(R * D * 4);
            b_beam_qkv     = mkP(R * 3 * D * 4);
            b_beam_ctx     = mkP(R * D * 4);
            b_beam_mlp     = mkP(R * I * 4);
            b_beam_part_ml = mkP(R * n_heads * kMaxCrossSplits * 8);
            b_beam_part_a  = mkP(R * n_heads * kMaxCrossSplits * 32 * 8);
            b_beam_tg_mval = mkP(R * lm_n_tgs * 4);
            b_beam_tg_midx = mkP(R * lm_n_tgs * 4);
            b_beam_logits  = mkP(R * vocab_size * 4);
            b_beam_lp      = mkS(R * kMaxKeep * 4);
            b_beam_topk    = mkS(R * kMaxKeep * 4);
            b_beam_tokens  = mkS(R * 4);
        }
        if (rows > beam_rows_cap || cap > beam_cache_cap) {
            beam_rows_cap = std::max(beam_rows_cap, rows);
            beam_cache_cap = std::max(beam_cache_cap, cap);
            b_beam_kv = mkP((size_t)n_dec * 2 * beam_rows_cap * n_heads * beam_cache_cap * head_dim * 4);
            b_beam_slots = mkS((size_t)beam_rows_cap * beam_cache_cap * 4);
        }
        if (!all) { beam_rows_cap = beam_cache_cap = 0; g_last_error = "no memory for the rows of the decoder"; }
        return all;
    }

    int transcribe_beam(
        const float* audio, int n_samples, int quant_mode,
        int beams, int max_new_tokens, double length_penalty, int early_stopping,
        int* out_tokens, int max_out, double* out_ms_enc, double* out_ms_dec)
    {
        @autoreleasepool {
            using clk = std::chrono::steady_clock;
            if (beams < 1 || beams > kMaxBeams) { g_last_error = "num_beams must be 1..8"; return -1; }
            if (max_new_tokens < 1 || max_new_tokens > kMaxCacheLen - 1) {
                g_last_error = "max_new_tokens must be 1..511";
                return -1;
            }
            if (early_stopping < 0 || early_stopping > 2) {
                g_last_error = "early_stopping must be 0, 1 or 2";
                return -1;
            }
            tfbeam::Config cfg;
            cfg.batch = 1;
            cfg.beams = beams;
            cfg.eos = eos_id;
            cfg.prompt_len = 1;
            cfg.max_length = max_new_tokens + 1;
            cfg.length_penalty = length_penalty;
            cfg.early = tfbeam::EarlyStop(early_stopping);
            tfbeam::Search search(cfg);

            if (quant_mode < kFp16 || quant_mode > kBf12) {
                g_last_error = "quant_mode must be 0 (fp16), 1 (q8), 2 (fp32) or 3 (bf12)";
                return -1;
            }
            if (quant_mode == kFp32 && !has_fp32_dec) quant_mode = kFp16;
            if (quant_mode == kBf12) ensure_bf12_packed();
            last_formats = 0;
            const int rows = beams, keep = search.keep(), cap = max_new_tokens;
            if (!ensure_beam_buffers(rows, cap)) return -1;
            const int T_enc = run_encoder(audio, n_samples, 0, false, out_ms_enc);
            if (T_enc < 0) return -1;

            DecRows d;
            d.rows = rows;
            d.x = b_beam_x; d.qkv = b_beam_qkv; d.ctx = b_beam_ctx; d.mlp = b_beam_mlp;
            d.part_ml = b_beam_part_ml; d.part_a = b_beam_part_a;
            d.tg_mval = b_beam_tg_mval; d.tg_midx = b_beam_tg_midx; d.logits = b_beam_logits;
            d.kv = b_beam_kv;
            d.kv_plane = (NSUInteger)rows * n_heads * cap * head_dim * 4;
            d.slots = b_beam_slots;

            MsDecState* st = (MsDecState*)[b_dec_state contents];
            *st = MsDecState{};
            st->cur_token = bos_id;
            st->max_tokens = max_new_tokens;
            st->eos_id = eos_id;
            st->T_enc = T_enc;
            st->D = D; st->I = I; st->n_heads = n_heads; st->head_dim = head_dim;
            st->rotary_dim = rotary_dim; st->vocab_size = vocab_size;
            st->quant_mode = shader_mode(quant_mode);
            st->max_cache_len = cap;
            st->inv_sqrt_hd = 1.0f / std::sqrt((float)head_dim);
            st->write_logits = 1;

            int* next = (int*)[b_beam_tokens contents];
            // Row r's history position t is in physical row slots[r][t]; a step
            // writes position `step` into each row's own physical row.
            int* slots = (int*)[b_beam_slots contents];
            std::vector<int> prior((size_t)rows * cap);
            for (int r = 0; r < rows; ++r) next[r] = bos_id;
            const float* lp = (const float*)[b_beam_lp contents];
            const int* top = (const int*)[b_beam_topk contents];
            const int vk[2] = {vocab_size, keep};

            // One command buffer per step. Kernels read the step's position, parents
            // and tokens from shared memory when they run, so step s+1 is encoded
            // while the GPU runs step s and committed once the controller has chosen.
            auto encode_step = [&](int step) -> id<MTLCommandBuffer> {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_beam_embed];
                [enc setBuffer:b_dec_state offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_embed.f32 atIndex:1];
                [enc setBuffer:b_beam_tokens offset:0 atIndex:2];
                [enc setBuffer:b_beam_x offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                encode_dec_layers(enc, quant_mode, T_enc, d);

                [enc setComputePipelineState:pso_beam_topk];
                [enc setBuffer:b_beam_logits offset:0 atIndex:0];
                [enc setBuffer:b_beam_lp offset:0 atIndex:1];
                [enc setBuffer:b_beam_topk offset:0 atIndex:2];
                [enc setBytes:vk length:sizeof(vk) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                [enc endEncoding];
                return cb;
            };

            auto td0 = clk::now();
            st->pos = 0;
            id<MTLCommandBuffer> cb = encode_step(0);
            [cb commit];
            for (int step = 0;; ++step) {
                id<MTLCommandBuffer> next_cb = encode_step(step + 1);
                tfmetal::wait_until_done(cb);
                if (last_enc_cb) {
                    id<MTLCommandBuffer> enc_tail = last_enc_cb;
                    last_enc_cb = nil;
                    if (tfmetal::cb_chain_failed(enc_tail, sent_cbs, g_last_error)) return -1;
                }
                if (tfmetal::cb_failed(cb, g_last_error)) return -1;

                if (!search.step(lp, top)) break;
                std::copy_n(slots, (size_t)rows * cap, prior.begin());
                for (int r = 0; r < rows; ++r) {
                    const int parent = search.parents()[r];
                    std::copy_n(prior.begin() + (size_t)parent * cap, step, slots + (size_t)r * cap);
                    slots[(size_t)r * cap + step] = parent;
                    next[r] = search.tokens()[r];
                }
                st->pos = step + 1;
                [next_cb commit];
                cb = next_cb;
            }
            if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(clk::now() - td0).count();

            const std::vector<int> best = search.best(0);
            if (out_tokens && max_out > 0) {
                std::copy_n(best.begin(), std::min((int)best.size(), max_out), out_tokens);
            }
            return (int)best.size();
        }
    }

    id<MTLCommandBuffer> last_enc_cb = nil;

    // What the three convolutions make of a clip: the samples they read and the frames that each of them writes.
    struct Frames { int samples, first, second, third; };
    static Frames frames(int n_samples) {
        const int samples = std::max(n_samples, 512), first = (samples - 127) / 64 + 1, second = (first - 7) / 3 + 1;
        return { samples, first, second, (second - 3) / 2 + 1 };
    }

    // The samples that the frames of a clip reach up to: nothing of what stands behind them moves a frame, but for the group norm.
    static int reach(int frames) { return 384 * (frames - 1) + 895; }

    // Runs the encoder on clip `clip` of `clips` clips and leaves the keys and values for the decoder in its place of b_cross_K and b_cross_V.
    // `whole` samples are a clip with the silence that fills it up to the longest one of the batch. The silence only counts in the group norm.
    int run_encoder(const float* audio, int n_samples, int lpc, bool save_enc_shared, double* out_ms_enc, int clip = 0, int clips = 1, int whole = 0) {
        if (clip == 0) sent_cbs.clear();  // intermediate commits of this call, checked by cb_chain_failed
        else if (last_enc_cb) sent_cbs.push_back(last_enc_cb);
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();

        const auto [n_eff, L1, L2, T_enc] = frames(n_samples);
        if (T_enc < 1) { g_last_error = "Audio too short for conv stem"; return -1; }

        const Frames all = frames(std::max(whole, n_samples));
        if (!ensure_audio_buffers(all.samples, all.first, all.second, all.third, clips)) { g_last_error = "no memory for the audio"; return -1; }
        const NSUInteger audio_at = (NSUInteger)clip * all.samples * 4, cross_at = (NSUInteger)clip * n_heads * all.third * 64 * 2;
        float* ap = (float*)[b_audio contents] + (size_t)clip * all.samples;
        memcpy(ap, audio, (size_t)n_samples * sizeof(float));
        if (n_eff > n_samples) memset(ap + n_samples, 0, (size_t)(n_eff - n_samples) * sizeof(float));

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Conv1 (1 -> D, k=127, s=64) + tanh
        {
            Conv1Params p{n_eff, L1, D};
            [enc setComputePipelineState:pso_conv1];
            [enc setBuffer:b_audio offset:audio_at atIndex:0];
            [enc setBuffer:weights.buf offset:enc_conv1_w atIndex:1];
            [enc setBuffer:b_c1_out offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((D + 127) / 128), (NSUInteger)L1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        // 2. GroupNorm(1, D, eps=1e-5) -> b_gn_f16 + im2col2 -> fused conv2+GELU(f16) -> im2col3 -> fused conv3+GELU(f32)
        {
            Gn1Params gp{L1 * D, L1, D, 256, 1e-5f, (all.first - L1) * D};
            [enc setComputePipelineState:pso_gn1_part];
            [enc setBuffer:b_c1_out offset:0 atIndex:0];
            [enc setBuffer:b_gn_pd offset:0 atIndex:1];
            [enc setBuffer:b_gn_pd2 offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_gn1_fin];
            [enc setBuffer:b_c1_out offset:0 atIndex:0];
            [enc setBuffer:b_gn_pd offset:0 atIndex:1];
            [enc setBuffer:b_gn_pd2 offset:0 atIndex:2];
            [enc setBuffer:b_gn_stats offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_gn1_apply];
            [enc setBuffer:b_c1_out offset:0 atIndex:0];
            [enc setBuffer:b_gn_stats offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:enc_gn_w atIndex:2];
            [enc setBuffer:weights.buf offset:enc_gn_b atIndex:3];
            [enc setBuffer:b_gn_f16 offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)L1, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

            Im2ColParams ip2{L2, D, 7, 3};
            [enc setComputePipelineState:pso_im2col];
            [enc setBuffer:b_gn_f16 offset:0 atIndex:0];
            [enc setBuffer:b_im2col offset:0 atIndex:1];
            [enc setBytes:&ip2 length:sizeof(ip2) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(7 * D), (NSUInteger)L2, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }

        encode_enc_gemm_gelu(enc, b_im2col, enc_conv2_w, enc_conv2_b, b_c2_f16, L2, 2 * D, 7 * D, 1);
        {
            Im2ColParams ip3{T_enc, 2 * D, 3, 2};
            [enc setComputePipelineState:pso_im2col];
            [enc setBuffer:b_c2_f16 offset:0 atIndex:0];
            [enc setBuffer:b_im2col offset:0 atIndex:1];
            [enc setBytes:&ip3 length:sizeof(ip3) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(6 * D), (NSUInteger)T_enc, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }
        encode_enc_gemm_gelu(enc, b_im2col, enc_conv3_w, enc_conv3_b, b_enc_x, T_enc, D, 6 * D, 0);

        if (lpc > 0) {
            [enc endEncoding]; sent_cbs.push_back(cb); [cb commit];
            cb = [ctx.queue commandBuffer];
            enc = [cb computeCommandEncoder];
        }

        // 3. Encoder Transformer Layers (ALL in 1 compute encoder when lpc==0, or lpc layers/commit!)
        EncAttnParams ap_enc{T_enc, D, n_heads, head_dim, rotary_dim, 1.0f / std::sqrt((float)head_dim)};
        for (int l = 0; l < n_enc; ++l) {
            const auto& ly = enc_layers[l];
            {
                LnNoBiasParams lp{T_enc, D, 0, 1e-5f};
                [enc setComputePipelineState:pso_ln_nobias];
                [enc setBuffer:b_enc_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ly.ln1_w atIndex:1];
                [enc setBuffer:b_enc_h16 offset:0 atIndex:2];
                [enc setBuffer:b_dummy offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T_enc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // QKV projection -> FP16 b_enc_qkv16 (mode 0 = EPI_STORE)
            encode_enc_gemm(enc, b_enc_h16, ly.qkv_w, 0, b_enc_qkv16, T_enc, 3 * D, D, 0);
            {
                [enc setComputePipelineState:pso_qkv_rope];
                [enc setBuffer:b_enc_qkv16 offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:rope_inv_freq atIndex:1];
                [enc setBuffer:b_enc_Q offset:0 atIndex:2];
                [enc setBuffer:b_enc_K offset:0 atIndex:3];
                [enc setBuffer:b_enc_V offset:0 atIndex:4];
                [enc setBytes:&ap_enc length:sizeof(ap_enc) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, (NSUInteger)T_enc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:pso_enc_fa2];
                [enc setBuffer:b_enc_Q offset:0 atIndex:0];
                [enc setBuffer:b_enc_K offset:0 atIndex:1];
                [enc setBuffer:b_enc_V offset:0 atIndex:2];
                [enc setBuffer:b_enc_ctx16 offset:0 atIndex:3];
                [enc setBytes:&ap_enc length:sizeof(ap_enc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((T_enc + 31) / 32), (NSUInteger)n_heads, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            encode_enc_gemm(enc, b_enc_ctx16, ly.o_w, 0, b_enc_x, T_enc, D, D, 1 /*res_nobias*/);

            {
                LnNoBiasParams lp{T_enc, D, 0, 1e-5f};
                [enc setComputePipelineState:pso_ln_nobias];
                [enc setBuffer:b_enc_x offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ly.ln2_w atIndex:1];
                [enc setBuffer:b_enc_h16 offset:0 atIndex:2];
                [enc setBuffer:b_dummy offset:0 atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T_enc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            // Fused fc1 + bias + exact GELU -> b_enc_mlp16 (FP16)
            encode_enc_gemm_gelu(enc, b_enc_h16, ly.fc1_w, ly.fc1_b, b_enc_mlp16, T_enc, I, D, 1);
            encode_enc_gemm(enc, b_enc_mlp16, ly.fc2_w, ly.fc2_b, b_enc_x, T_enc, D, I, 2 /*res_bias*/);

            if (lpc > 0 && ((l + 1) % lpc == 0) && (l + 1 < n_enc)) {
                [enc endEncoding]; sent_cbs.push_back(cb); [cb commit];
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            }
        }

        // 4. Final encoder LN + Precompute Cross-KV cache for ALL decoder layers in SAME encoder!
        {
            LnNoBiasParams lp{T_enc, D, save_enc_shared ? 1 : 0, 1e-5f};
            [enc setComputePipelineState:pso_ln_nobias];
            [enc setBuffer:b_enc_x offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:enc_ln_f_w atIndex:1];
            [enc setBuffer:b_enc_h16 offset:0 atIndex:2];
            [enc setBuffer:(save_enc_shared ? b_enc_out_s : b_dummy) offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)T_enc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ap_enc.T = all.third;  // from here on the frames between two heads
        for (int l = 0; l < n_dec; ++l) {
            encode_enc_gemm(enc, b_enc_h16, dec_layers[l].cross_kv_w, 0, b_enc_qkv16, T_enc, 2 * D, D, 0);
            [enc setComputePipelineState:pso_scatter_ckv];
            [enc setBuffer:b_enc_qkv16 offset:0 atIndex:0];
            [enc setBuffer:b_cross_K[l] offset:cross_at atIndex:1];
            [enc setBuffer:b_cross_V[l] offset:cross_at atIndex:2];
            [enc setBytes:&ap_enc length:sizeof(ap_enc) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_heads, (NSUInteger)T_enc, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        last_enc_cb = cb;  // checked after the first decode wait (same serial queue)
        if (save_enc_shared || out_ms_enc) {
            tfmetal::wait_until_done(cb);
            last_enc_cb = nil;
            if (tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) return -1;
        }
        if (out_ms_enc) *out_ms_enc = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        return T_enc;
    }

    // The new tokens that a clip may get when the caller does not say.
    int token_budget(int n_samples, int max_new_tokens) const {
        if (max_new_tokens <= 0) {
            const double sec = (double)n_samples / 16000.0;
            max_new_tokens = std::clamp((int)std::ceil(sec * 6.5) + 10, 16, std::min(max_pos, kMaxCacheLen - 1));
        }
        return std::min(max_new_tokens, kMaxCacheLen - 1);
    }

    // ---------------------------------------------------------------- clips together
    // Whether the kernels take the sizes of this decoder and clips of n_samples.
    bool takes_clips(int n_samples) const {
        return D % 16 == 0 && I % 16 == 0 && D <= 512 && head_dim % 4 == 0 && head_dim <= 64 && dec_embed.f32 != 0 &&
               clips_self.takes(kMaxCacheLen) && clips_cross.takes(frames(n_samples).third);
    }

    // One greedy step at position `step` for all clips. false: an attention could not be sent, which ensure_clips_buffers rules out.
    // `wanted`: some clips have fewer frames than T_enc, and b_clips_wanted says which frames are theirs.
    bool encode_clips_step(id<MTLComputeCommandEncoder> enc, int step, int clips, int cap, int T_enc, bool wanted) {
        const int many = clips > 16 ? 1 : 0;
        const NSUInteger R = (NSUInteger)clips;
        const auto groups = [&](id<MTLComputePipelineState> pso, NSUInteger x, NSUInteger y, NSUInteger threads) {
            [enc setComputePipelineState:pso];
            [enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        };
        const auto norm = [&](NSUInteger w) {
            [enc setBuffer:b_clips offset:0 atIndex:0];
            [enc setBuffer:b_beam_x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:w atIndex:2];
            [enc setBuffer:b_clips_h offset:0 atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            groups(pso_clips_norm, R, 1, 32);
        };
        const auto product = [&](id<MTLBuffer> x, NSUInteger w, NSUInteger bias, id<MTLBuffer> out, int N, int K, ClipsEnd end) {
            const MsClipsProduct p { N, K };
            const int rows = many ? 16 : 8, outputs = end == CLIPS_SWIGLU ? 8 : 16;  // of a tile
            [enc setBuffer:b_clips offset:0 atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:w atIndex:2];
            [enc setBuffer:weights.buf offset:bias atIndex:3];
            [enc setBuffer:out offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc setThreadgroupMemoryLength:(NSUInteger)rows * 16 * 16 atIndex:0];  // the sums of 4 SIMD groups
            groups(pso_clips_product[many][end], (NSUInteger)((clips + rows - 1) / rows), (NSUInteger)((N + outputs - 1) / outputs), 4 * 32);
        };
        const auto attention = [&](tfmetal::StepAttention& kernel, id<MTLBuffer> K, NSUInteger k_at, id<MTLBuffer> V, NSUInteger v_at, int keys, int kv_max, int q_row, int kv_row, id<MTLBuffer> mask) {
            const tfmetal::StepAttnParams p { clips, 1, keys, n_heads, 1, kv_max, q_row, 0, 0, 0, 0, 0, 0, 0, 1.0f / std::sqrt((float)head_dim), head_dim, kv_row };
            return kernel.encode(enc, p, b_dummy, {b_beam_qkv}, {K, k_at}, {V, v_at}, {b_beam_ctx}, {}, {mask, 0}, {b_clips, offsetof(MsClips, ended)});
        };
        const NSUInteger plane = (NSUInteger)clips * n_heads * cap * head_dim * 4;

        [enc setComputePipelineState:pso_beam_embed];
        [enc setBuffer:b_dec_state offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:dec_embed.f32 atIndex:1];
        [enc setBuffer:b_clips offset:offsetof(MsClips, token) atIndex:2];
        [enc setBuffer:b_beam_x offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)D, R, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        for (int l = 0; l < n_dec; ++l) {
            const auto& ly = dec_layers[l];
            const NSUInteger k_at = (NSUInteger)(2 * l) * plane;
            norm(ly.ln1_w);
            product(b_clips_h, ly.self_qkv.f16, 0, b_beam_qkv, 3 * D, D, CLIPS_STORE);
            const MsClipsCache cache { D, n_heads, head_dim, rotary_dim, cap, step };
            [enc setBuffer:b_clips offset:0 atIndex:0];
            [enc setBuffer:b_beam_qkv offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:rope_inv_freq atIndex:2];
            [enc setBuffer:b_beam_kv offset:k_at atIndex:3];
            [enc setBuffer:b_beam_kv offset:k_at + plane atIndex:4];
            [enc setBytes:&cache length:sizeof(cache) atIndex:5];
            groups(pso_clips_cache, (NSUInteger)n_heads, R, 32);
            if (!attention(clips_self, b_beam_kv, k_at, b_beam_kv, k_at + plane, step + 1, cap, 3 * D, head_dim, nil)) return false;
            product(b_beam_ctx, ly.self_o.f16, 0, b_beam_x, D, D, CLIPS_ADD);
            norm(ly.ln2_w);
            product(b_clips_h, ly.cross_q.f16, 0, b_beam_qkv, D, D, CLIPS_STORE);
            if (!attention(clips_cross, b_cross_K[l], 0, b_cross_V[l], 0, T_enc, T_enc, D, 64, wanted ? b_clips_wanted : nil)) return false;
            product(b_beam_ctx, ly.cross_o.f16, 0, b_beam_x, D, D, CLIPS_ADD);
            norm(ly.ln3_w);
            product(b_clips_h, ly.fc1.f16, ly.fc1_b, b_beam_mlp, I, D, CLIPS_SWIGLU);
            product(b_beam_mlp, ly.fc2.f16, ly.fc2_b, b_beam_x, D, I, CLIPS_ADD_BIAS);
        }
        norm(dec_norm_w);
        const MsClipsPick pick { vocab_size, D, kClipsShare };
        const int shares = (vocab_size + kClipsShare - 1) / kClipsShare;
        [enc setBuffer:b_clips offset:0 atIndex:0];
        [enc setBuffer:b_clips_h offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:dec_embed.f16 atIndex:2];
        [enc setBuffer:b_clips_best offset:0 atIndex:3];
        [enc setBytes:&pick length:sizeof(pick) atIndex:4];
        [enc setThreadgroupMemoryLength:2 * 8 * 16 * 16 atIndex:0];
        if (many) groups(pso_clips_pick[1], 1, (NSUInteger)shares, 32);
        else groups(pso_clips_pick[0], (NSUInteger)((clips + 7) / 8), (NSUInteger)shares, 4 * 32);
        return true;
    }

    // Gives every clip the token that the step has found for it.
    void encode_clips_tokens(id<MTLComputeCommandEncoder> enc, int cap, int max_tok) {
        const MsClipsStep p { (vocab_size + kClipsShare - 1) / kClipsShare, cap, max_tok, eos_id };
        [enc setComputePipelineState:pso_clips_step];
        [enc setBuffer:b_clips offset:0 atIndex:0];
        [enc setBuffer:b_clips_best offset:0 atIndex:1];
        [enc setBuffer:b_clips_tokens offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }

    static constexpr int kClipsShare = 256;  // tokens of the vocabulary for a threadgroup
    id<MTLBuffer> b_clips = nil, b_clips_h = nil, b_clips_best = nil, b_clips_tokens = nil;
    id<MTLBuffer> b_clips_wanted = nil;  // [clips][frames], 0 for a frame of the silence behind a clip

    bool ensure_clips_buffers(int clips, int cap, int T_enc, bool wanted) {
        if (!ensure_beam_buffers(clips, cap)) return false;
        const NSUInteger tokens = (NSUInteger)clips * cap * 4;
        if (!b_clips || !b_clips_h || !b_clips_best) {
            const size_t shares = ((size_t)vocab_size + kClipsShare - 1) / kClipsShare;
            b_clips      = [ctx.device newBufferWithLength:sizeof(MsClips) options:MTLResourceStorageModeShared];
            b_clips_h    = [ctx.device newBufferWithLength:(NSUInteger)kMaxClips * D * 4 options:MTLResourceStorageModePrivate];
            b_clips_best = [ctx.device newBufferWithLength:shares * kMaxClips * 8 options:MTLResourceStorageModePrivate];
        }
        if (b_clips_tokens.length < tokens) b_clips_tokens = [ctx.device newBufferWithLength:tokens options:MTLResourceStorageModeShared];
        const NSUInteger marks = wanted ? (NSUInteger)clips * T_enc * 4 : 0;
        if (b_clips_wanted.length < marks) b_clips_wanted = [ctx.device newBufferWithLength:marks options:MTLResourceStorageModeShared];
        const bool room = b_clips && b_clips_h && b_clips_best && b_clips_tokens && b_clips_wanted.length >= marks && clips_self.reserve(ctx.device, clips, 1, n_heads, cap) &&
                          clips_cross.reserve(ctx.device, clips, 1, n_heads, T_enc);
        if (!room) g_last_error = "no memory for the clips";
        return room;
    }

    // Greedy decoding of `clips` clips of n_samples each together, with FP16 weights. Clip c gets out_lengths[c] tokens at out_tokens + c * max_out.
    // `own`: the frames of each clip that its sound begins, or null where no clip is filled up with silence. The original leaves the others
    // out of every attention.
    int transcribe_batch(const float* audio, int clips, int n_samples, const int* own, int max_new_tokens,
                         int* out_tokens, int max_out, int* out_lengths, double* out_ms_enc, double* out_ms_dec) {
        @autoreleasepool {
            using clk = std::chrono::steady_clock;
            if (!audio || n_samples <= 0) { g_last_error = "empty audio"; return -1; }
            if (clips < 1 || clips > kMaxClips) { g_last_error = "a batch has 1..32 clips"; return -1; }
            const int max_tok = token_budget(n_samples, max_new_tokens);
            if (!out_tokens || !out_lengths || max_out < max_tok) { g_last_error = "no room for the tokens"; return -1; }
            if (!takes_clips(n_samples)) { g_last_error = "no kernels for a batch of these clips"; return -1; }
            const int cap = (max_tok + 63) / 64 * 64;
            const int T_enc = frames(n_samples).third;
            if (own && !std::all_of(own, own + clips, [&](int n) { return n >= 1 && n <= T_enc; })) { g_last_error = "a clip has 1 frame to all frames of the batch"; return -1; }
            if (!ensure_clips_buffers(clips, cap, T_enc, own)) return -1;
            last_formats = 1 << kFp16;
            for (int c = 0; own && c < clips; ++c)
                for (int t = 0; t < T_enc; ++t) ((int*)[b_clips_wanted contents])[(size_t)c * T_enc + t] = t < own[c];

            const auto t0 = clk::now();
            for (int c = 0; c < clips; ++c) {
                const int samples = own && own[c] < T_enc ? reach(own[c]) : n_samples;
                if (run_encoder(audio + (size_t)c * n_samples, samples, 0, false, nullptr, c, clips, n_samples) < 0) return -1;
            }
            if (out_ms_enc) {
                tfmetal::wait_until_done(last_enc_cb);
                *out_ms_enc = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            }

            const auto td0 = clk::now();
            ((MsDecState*)[b_dec_state contents])->D = D;  // for the embedding
            auto* state = (MsClips*)[b_clips contents];
            *state = MsClips{};
            state->count = clips;
            std::fill_n(state->token, clips, bos_id);
            // Each step is queued while the one before it runs. After the last one that counts, the next finds that all clips have ended.
            id<MTLCommandBuffer> before = nil;
            const auto finished = [&](id<MTLCommandBuffer> cb) {
                tfmetal::wait_until_done(cb);
                if (id<MTLCommandBuffer> tail = last_enc_cb) {
                    last_enc_cb = nil;
                    if (tfmetal::cb_chain_failed(tail, sent_cbs, g_last_error)) return false;
                }
                return !tfmetal::cb_failed(cb, g_last_error);
            };
            for (int step = 0; step < max_tok; ++step) {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                const bool sent = encode_clips_step(enc, step, clips, cap, T_enc, own);
                if (sent) encode_clips_tokens(enc, cap, max_tok);
                [enc endEncoding];
                if (!sent) {
                    if (before) tfmetal::wait_until_done(before);
                    g_last_error = "no attention for a step of the decoder";
                    return -1;
                }
                [cb commit];
                if (before) {
                    const bool good = finished(before);
                    if (!good || state->done) {
                        tfmetal::wait_until_done(cb);
                        if (!good || tfmetal::cb_failed(cb, g_last_error)) return -1;
                        before = nil;
                        break;
                    }
                }
                before = cb;
            }
            if (before && !finished(before)) return -1;
            if (!state->done) { g_last_error = "Moonshine batch decode made no progress (GPU state not advancing)"; return -1; }
            for (int c = 0; c < clips; ++c) {
                out_lengths[c] = state->length[c];
                std::copy_n((const int*)[b_clips_tokens contents] + (size_t)c * cap, state->length[c], out_tokens + (size_t)c * max_out);
            }
            if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(clk::now() - td0).count();
            return clips;
        }
    }

    int transcribe(
        const float* audio, int n_samples,
        int quant_mode, int max_new_tokens,
        int lpc, int steps_per_batch,
        int* out_tokens, int max_out,
        double* out_ms_enc, double* out_ms_dec,
        float* probe_enc_out = nullptr, int* probe_T_enc = nullptr,
        float* probe_step0_logits = nullptr)
    {
        @autoreleasepool {
            using clk = std::chrono::steady_clock;
            if (quant_mode < kFp16 || quant_mode > kBf12) {
                g_last_error = "quant_mode must be 0 (fp16), 1 (q8), 2 (fp32) or 3 (bf12)";
                return -1;
            }
            if (quant_mode == kFp32 && !has_fp32_dec) quant_mode = kFp16;
            if (quant_mode == kBf12) ensure_bf12_packed();
            last_formats = 0;

            bool want_enc_probe = (probe_enc_out != nullptr);
            int T_enc = run_encoder(audio, n_samples, lpc, want_enc_probe, out_ms_enc);
            if (T_enc < 0) return -1;

            if (probe_T_enc) *probe_T_enc = T_enc;
            if (want_enc_probe) {
                memcpy(probe_enc_out, [b_enc_out_s contents], (size_t)T_enc * D * sizeof(float));
            }

            const int max_tok = token_budget(n_samples, max_new_tokens);
            MsDecState* st = (MsDecState*)[b_dec_state contents];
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
            st->quant_mode    = shader_mode(quant_mode);
            st->done          = 0;
            st->n_out         = 0;
            st->max_cache_len = kMaxCacheLen;
            st->inv_sqrt_hd   = 1.0f / std::sqrt((float)head_dim);
            st->write_logits  = (probe_step0_logits != nullptr) ? 1 : 0;
            st->pad0          = 0;

            int K = steps_per_batch;
            if (K <= 0) K = (lpc > 0) ? 4 : 16;
            if (probe_step0_logits) K = 1;

            auto td0 = clk::now();
            bool captured_step0 = false;
            bool need_init_embed = true;
            while (!st->done && st->n_out < max_tok) {
                const int n_out_before = st->n_out;
                int batch_steps = std::min(K, max_tok - st->n_out);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (need_init_embed) {
                    [enc setComputePipelineState:pso_dec_embed];
                    [enc setBuffer:b_dec_state offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dec_embed.f32 atIndex:1];
                    [enc setBuffer:b_dec_x offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    need_init_embed = false;
                }
                for (int s = 0; s < batch_steps; ++s) {
                    encode_dec_step(enc, quant_mode, T_enc);
                }
                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (last_enc_cb) {
                    id<MTLCommandBuffer> enc_tail = last_enc_cb;
                    last_enc_cb = nil;
                    if (tfmetal::cb_chain_failed(enc_tail, sent_cbs, g_last_error)) return -1;
                }
                if (tfmetal::cb_failed(cb, g_last_error)) return -1;
                if (!st->done && st->n_out <= n_out_before) {
                    g_last_error = "Moonshine decode made no progress (GPU state not advancing)";
                    return -1;
                }

                if (probe_step0_logits && !captured_step0) {
                    memcpy(probe_step0_logits, [b_dec_logits contents], (size_t)vocab_size * sizeof(float));
                    captured_step0 = true;
                    st->write_logits = 0;
                    K = (steps_per_batch > 0) ? steps_per_batch : ((lpc > 0) ? 4 : 16);
                }
            }
            if (out_ms_dec) *out_ms_dec = std::chrono::duration<double, std::milli>(clk::now() - td0).count();

            int n_gen = st->n_out;
            const int* gen_ptr = (const int*)[b_dec_out_tok contents];
            if (out_tokens && max_out > 0) {
                int n_copy = std::min(n_gen, max_out);
                memcpy(out_tokens, gen_ptr, (size_t)n_copy * sizeof(int));
            }
            return n_gen;
        }
    }
};

} // namespace

extern "C" {

const char* tf_ms_last_error() { return g_last_error.c_str(); }

void tf_ms_destroy(void* handle);
void* tf_ms_create(const char* common_msl, const char* moonshine_msl, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        auto* eng = new MoonshineEngine();
        std::string p_common = tfmetal::resolve_shader_path(common_msl, "tf_metal_common.metal", "moonshine");
        std::string p_ms     = tfmetal::resolve_shader_path(moonshine_msl, "tf_moonshine.metal", "moonshine");
        std::string full_msl;
        if (!tfmetal::read_text_file(p_ms, full_msl, g_last_error) ||
            !tfmetal::add_shaders(full_msl, {"tf_metal_blocks.metal", "tf_metal_step.metal"}, g_last_error, p_common)) {
            delete eng;
            return nullptr;
        }
        uint64_t h = fnv1a_64(full_msl);
        char hex[32];
        snprintf(hex, sizeof(hex), "%016llx", (unsigned long long)h);
        std::string archive_path = tfmetal::archive_cache_path(std::string("moonshine_") + hex + ".metallib");

        if (!tfmetal::init_context(eng->ctx, full_msl, archive_path)) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!eng->load_metadata(std::string(tfw_path) + ".json")) {
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        if (!eng->init_pipelines()) {
            eng->m4.destroy();
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        eng->m4.init(eng->ctx);
        if (!eng->missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_ms_destroy(eng);
            return nullptr;
        }
        return eng;
    }
}

void tf_ms_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = (MoonshineEngine*)handle;
        eng->m4.destroy();
        tfmetal::destroy_bf12_pool(eng->bf12_pool);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_ms_hidden_size(void* h)  { return h ? ((MoonshineEngine*)h)->D : 0; }
int tf_ms_vocab_size(void* h)   { return h ? ((MoonshineEngine*)h)->vocab_size : 0; }
int tf_ms_bos_id(void* h)       { return h ? ((MoonshineEngine*)h)->bos_id : 1; }
int tf_ms_eos_id(void* h)       { return h ? ((MoonshineEngine*)h)->eos_id : 2; }
int tf_ms_has_fp32_dec(void* h) { return h ? (((MoonshineEngine*)h)->has_fp32_dec ? 1 : 0) : 0; }
// Bitmask (1 << format: 0 fp16, 1 q8, 2 fp32, 3 bf12) of the decoder weight formats the
// last transcribe / beam / probe call dispatched.
int tf_ms_last_formats(void* h) { return h ? ((MoonshineEngine*)h)->last_formats : 0; }

int tf_ms_transcribe(
    void* handle,
    const float* audio, int n_samples,
    int quant_mode, int max_new_tokens,
    int lpc, int steps_per_batch,
    int* out_tokens, int max_out,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((MoonshineEngine*)handle)->transcribe(
        audio, n_samples, quant_mode, max_new_tokens, lpc, steps_per_batch,
        out_tokens, max_out, out_ms_enc, out_ms_dec);
}

// Whether tf_ms_transcribe_clips has kernels for this model and clips of n_samples
int tf_ms_takes_clips(void* h, int n_samples) { return h && ((MoonshineEngine*)h)->takes_clips(n_samples); }

int tf_ms_transcribe_clips(
    void* handle,
    const float* audio, int clips, int n_samples, const int* own, int max_new_tokens,
    int* out_tokens, int max_out, int* out_lengths,
    double* out_ms_enc, double* out_ms_dec)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((MoonshineEngine*)handle)->transcribe_batch(
        audio, clips, n_samples, own, max_new_tokens, out_tokens, max_out, out_lengths, out_ms_enc, out_ms_dec);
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
    try {
        return ((MoonshineEngine*)handle)->transcribe_beam(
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
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((MoonshineEngine*)handle)->transcribe(
        audio, n_samples, quant_mode, max_new_tokens, 0, 0,
        out_tokens, max_out, nullptr, nullptr,
        out_enc_f32, out_T_enc, out_step0_logits);
}

} // extern "C"
