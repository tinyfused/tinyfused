// SPDX-License-Identifier: MIT
// tinyfused bare-Metal Canary (32L RelPos FastConformer + 8L Pre-LN ReLU Decoder) C-ABI Engine (ObjC++)
// Zero PyTorch / MLX / CoreML / ONNX Runtime — macOS Metal + MetalPerformanceShaders + Foundation only.
//
// Features:
//   - Config-driven FastConformer Encoder (32L x 1024, H=8, Dh=128, d_ff=4096, conv_k=9, with biases)
//     supporting FP16 (MPSMatrixMultiplication + fused add_bias_ln), Q8_g32, and W4FFN single-encoder paths
//   - Exact HuggingFace/NeMo ParakeetFeatureExtractor GPU 128-mel frontend (L2 power, symmetric Hann,
//     constant zero-pad, 2^-24 log guard, unbiased per-feature normalization)
//   - Optional encoder_decoder_proj (when encoder and decoder hidden dims differ or explicit proj exists)
//   - 8L x 1024 Pre-LN ReLU Transformer Decoder (H=8, Dh=128, d_ff=4096, sinusoidal pos emb, vocab=16384)
//     supporting BF12 2-plane + CSR escape list (honoring TF_METAL_DISABLE_BF12=1), Q8_g32, and FP16
//   - Zero-sync batched GPU greedy & beam search (B=1..8) + interactive 60 Hz UI guardrail (lpc/spb)

#import "tf_metal_core.h"
#include "tf_transformer_dec_state.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <climits>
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

constexpr int kMaxBeams    = tfmetal::kDecMaxBeams;
constexpr int kMaxDecCtx   = tfmetal::kDecMaxCtx;
constexpr int kXAttnSplit  = tfmetal::kDecXAttnSplit;
constexpr int kMaxPrompt   = 64;
constexpr int kPrefillLayersPerCb = 2;  // prompt prefill: decoder layers per command buffer (60 Hz UI guard)
constexpr int kPrePosMaxT  = 512;
constexpr int kPrePosLen   = 2 * kPrePosMaxT - 1; // 1023
constexpr int kMpsAttnMaxT = 1600;                // <= 128 s batched; > 128 s O(T) FlashAttn

struct GemmParams           { int M, N, K; float scale; };
struct NormParams           { int M, D; float eps; };
struct CnMelParams          { int n_samples, n_frames, win_len, hop_len, n_mels; float preemph; };
struct CnSubConvParams      { int T_in, F_in, T_out, F_out, C; };
struct CnScaleParams        { int n_el; float scale; };
struct CnBiasActParams      { int M, N; };
struct CnDwConvParams       { int T, D; };
struct CnAddBiasLnParams    { int M, D; float eps, bias_scale; };
struct CnRelPosParams       { int T, D; };
struct CnPosHeadsParams     { int Lpos, H, Dh; };
struct CnAttnParams         { int T, H, Dh; float scale; int ac_stride, bd_stride, add_qkv_bias, pad0; };
struct CnBatchedGemmParams  { int M, N, K, H, a_stride, b_stride, b_mat_rows, b_row_off, c_stride; float alpha; };
struct CnXkvSplitParams     { int T, D, H, Dh, add_bias; };

struct DecEmbedLnParams     { int D, M, pos_offset, is_prefill, do_ln; float eps; };
struct DecNormParams        { int D, M, norm_type, is_prefill; float eps; };
struct DecGemvParams        { int N, K, M, is_prefill, epi, D, H, Dh, max_ctx, b_off; };
struct DecBf12Params        { DecGemvParams base; int n_esc; int pad0; };
struct CnDecSelfAttnParams  { int D, H, Dh, max_ctx, is_prefill, M; float scale; };
struct CnDecCrossAttnParams { int D, H, Dh, enc_len, is_prefill, M, xkv_q8; float scale; };
struct CnDecActParams       { int N, M, is_prefill, pad0; };
struct FilterParams         { int vocab; };

using DecState = tfmetal::DecState;

struct EncLayerOff {
    NSUInteger norm_ff1_w = 0, norm_ff1_b = 0;
    NSUInteger ff1_w1 = 0, ff1_w1_s = 0, ff1_b1 = 0;
    NSUInteger ff1_w2 = 0, ff1_w2_s = 0, ff1_b2 = 0;
    NSUInteger norm_att_w = 0, norm_att_b = 0;
    NSUInteger attn_qkv = 0, attn_qkv_s = 0, attn_qkv_b = 0;
    NSUInteger attn_pos = 0;
    NSUInteger attn_out = 0, attn_out_s = 0, attn_out_b = 0;
    NSUInteger attn_u = 0, attn_v = 0;
    NSUInteger norm_conv_w = 0, norm_conv_b = 0;
    NSUInteger conv_pw1 = 0, conv_pw1_s = 0, conv_pw1_b = 0;
    NSUInteger conv_dw_w = 0, conv_dw_b = 0;
    NSUInteger conv_pw2 = 0, conv_pw2_s = 0, conv_pw2_b = 0;
    NSUInteger norm_ff2_w = 0, norm_ff2_b = 0;
    NSUInteger ff2_w1 = 0, ff2_w1_s = 0, ff2_b1 = 0;
    NSUInteger ff2_w2 = 0, ff2_w2_s = 0, ff2_b2 = 0;
    NSUInteger norm_out_w = 0, norm_out_b = 0;

    MPSMatrix* m_ff1_w1 = nil;
    MPSMatrix* m_ff1_w2 = nil;
    MPSMatrix* m_attn_qkv = nil;
    MPSMatrix* m_attn_pos = nil;
    MPSMatrix* m_attn_out = nil;
    MPSMatrix* m_conv_pw1 = nil;
    MPSMatrix* m_conv_pw2 = nil;
    MPSMatrix* m_ff2_w1 = nil;
    MPSMatrix* m_ff2_w2 = nil;
};

struct DecLayerOff {
    NSUInteger sa_ln_w = 0, sa_ln_b = 0;
    NSUInteger sa_qkv_f16 = 0, sa_qkv_q8 = 0, sa_qkv_s8 = 0, sa_qkv_b = 0;
    NSUInteger sa_out_f16 = 0, sa_out_q8 = 0, sa_out_s8 = 0, sa_out_b = 0;
    NSUInteger xa_ln_w = 0, xa_ln_b = 0;
    NSUInteger xa_q_f16 = 0, xa_q_q8 = 0, xa_q_s8 = 0, xa_q_b = 0;
    NSUInteger xa_kv_f16 = 0, xa_kv_b = 0;
    NSUInteger xa_out_f16 = 0, xa_out_q8 = 0, xa_out_s8 = 0, xa_out_b = 0;
    NSUInteger mlp_ln_w = 0, mlp_ln_b = 0;
    NSUInteger fc1_f16 = 0, fc1_q8 = 0, fc1_s8 = 0, fc1_b = 0;
    NSUInteger fc2_f16 = 0, fc2_q8 = 0, fc2_s8 = 0, fc2_b = 0;
    MPSMatrix* m_xa_kv = nil;
};

struct GemmTileKey {
    int bm, bn, epi, qkind;
    bool bias;
    bool operator==(const GemmTileKey& o) const {
        return bm == o.bm && bn == o.bn && epi == o.epi && qkind == o.qkind && bias == o.bias;
    }
};

struct GemmTileHash {
    size_t operator()(const GemmTileKey& k) const {
        return (((((size_t)k.bm * 31 + (size_t)k.bn) * 17 + (size_t)k.epi) * 4 + (size_t)k.qkind) * 2)
               + (k.bias ? 1u : 0u);
    }
};

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static bool parse_tfw_json(
    const std::string& json_path,
    std::unordered_map<std::string, int>& cfg_ints,
    double& cfg_eps,
    double& cfg_preemph,
    std::string& enc_quant,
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
        NSString* eq = root[@"enc_quant"];
        enc_quant = (eq && [eq isKindOfClass:[NSString class]]) ? std::string([eq UTF8String]) : "fp16";
        NSDictionary* cfg = root[@"config"];
        if (!cfg || ![cfg isKindOfClass:[NSDictionary class]]) {
            g_last_error = "Missing 'config' object in " + json_path;
            return false;
        }
        for (NSString* k in cfg) {
            std::string ks([k UTF8String]);
            id val = cfg[k];
            if (ks == "eps") cfg_eps = [val doubleValue];
            else if (ks == "preemph") cfg_preemph = [val doubleValue];
            else if ([val isKindOfClass:[NSNumber class]]) cfg_ints[ks] = [val intValue];
        }
        NSDictionary* offs = root[@"offsets"];
        if (offs && [offs isKindOfClass:[NSDictionary class]]) {
            for (NSString* k in offs) {
                id val = offs[k];
                if ([val isKindOfClass:[NSDictionary class]]) {
                    offsets[std::string([k UTF8String])] = (NSUInteger)[val[@"offset"] unsignedLongLongValue];
                } else {
                    offsets[std::string([k UTF8String])] = (NSUInteger)[val unsignedLongLongValue];
                }
            }
        }
        NSDictionary* tensors = root[@"tensors"];
        if (offsets.empty() && tensors && [tensors isKindOfClass:[NSDictionary class]]) {
            for (NSString* k in tensors) {
                offsets[std::string([k UTF8String])] = (NSUInteger)[tensors[k][@"offset"] unsignedLongLongValue];
            }
        }
        if (offsets.empty()) {
            g_last_error = "No tensor offsets in " + json_path;
            return false;
        }
        return true;
    }
}

struct CanaryEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::Context ctx_dec;
    std::vector<id<MTLCommandBuffer>> sent_cbs;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;
    std::string gpu_error;

    // Model configuration (loaded from .tfw.json)
    int sample_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    int n_mels = 128;
    float preemph = 0.97f;
    int sub_c = 256;
    int n_enc = 32;
    int D_enc = 1024;
    int H_enc = 8;
    int Dh_enc = 128;
    int d_ff_enc = 4096;
    int conv_k = 9;
    int scale_input = 0;
    int has_enc_proj = 0;
    int n_dec = 8;
    int D_dec = 1024;
    int H_dec = 8;
    int Dh_dec = 128;
    int d_ff_dec = 4096;
    int vocab = 16384;
    int max_pos = 1024;
    int pad_id = 2;
    int eos_id = 3;
    int bos_id = 4;
    int dec_start_id = 7;
    float eps = 1e-5f;
    int enc_qkind = 0;   // 0=fp16 (MPS fast path), 1=q8, 2=w4ffn
    bool has_dec_q8 = false;
    bool bf12_ready = false;

    // Weight offsets
    NSUInteger o_mel_fb = 0, o_hann = 0;
    NSUInteger o_pre_c0_w = 0, o_pre_c0_b = 0;
    NSUInteger o_pre_c2_w = 0, o_pre_c2_b = 0;
    NSUInteger o_pre_c3_w = 0, o_pre_c3_b = 0;
    NSUInteger o_pre_c5_w = 0, o_pre_c5_b = 0;
    NSUInteger o_pre_c6_w = 0, o_pre_c6_b = 0;
    NSUInteger o_pre_out_w = 0, o_pre_out_b = 0;
    std::vector<EncLayerOff> enc_L;
    NSUInteger o_enc_proj_w = 0, o_enc_proj_b = 0;

    NSUInteger o_dec_embed_f16 = 0;
    NSUInteger o_dec_pos = 0;
    NSUInteger o_dec_emb_ln_w = 0, o_dec_emb_ln_b = 0;
    NSUInteger o_dec_norm_w = 0, o_dec_norm_b = 0;
    NSUInteger o_proj_out_f16 = 0, o_proj_out_q8 = 0, o_proj_out_s8 = 0, o_proj_out_b = 0;
    std::vector<DecLayerOff> dec_L;

    // Pipelines (ctx: common + canary)
    std::unordered_map<GemmTileKey, id<MTLComputePipelineState>, GemmTileHash> gemm_psos;
    id<MTLComputePipelineState> pso_ln_f16 = nil;
    id<MTLComputePipelineState> pso_ln_inp = nil;
    id<MTLComputePipelineState> pso_cast_f16 = nil;
    id<MTLComputePipelineState> pso_mel_stft = nil;
    id<MTLComputePipelineState> pso_mel_norm = nil;
    id<MTLComputePipelineState> pso_sub_c0 = nil;
    id<MTLComputePipelineState> pso_sub_dw = nil;
    id<MTLComputePipelineState> pso_sub_tr = nil;
    id<MTLComputePipelineState> pso_scale_f32 = nil;
    id<MTLComputePipelineState> pso_bias_silu = nil;
    id<MTLComputePipelineState> pso_add_bias_f16 = nil;
    id<MTLComputePipelineState> pso_bias_glu = nil;
    id<MTLComputePipelineState> pso_add_bias_ln_f16 = nil;
    id<MTLComputePipelineState> pso_add_bias_ln_inp = nil;
    id<MTLComputePipelineState> pso_rel_pos = nil;
    id<MTLComputePipelineState> pso_pos_heads = nil;
    id<MTLComputePipelineState> pso_qkv_prep = nil;
    id<MTLComputePipelineState> pso_bgemm_nt = nil;
    id<MTLComputePipelineState> pso_bgemm_nn = nil;
    id<MTLComputePipelineState> pso_rel_soft = nil;
    id<MTLComputePipelineState> pso_heads_flat = nil;
    id<MTLComputePipelineState> pso_flash_attn = nil;
    id<MTLComputePipelineState> pso_dwconv = nil;
    id<MTLComputePipelineState> pso_xkv_split_f16 = nil;
    id<MTLComputePipelineState> pso_xkv_split_q8 = nil;
    id<MTLComputePipelineState> pso_dec_self_attn = nil;
    id<MTLComputePipelineState> pso_dec_xattn_split[4];
    id<MTLComputePipelineState> pso_dec_xattn_reduce = nil;
    id<MTLComputePipelineState> pso_dec_relu = nil;
    id<MTLComputePipelineState> pso_prefill_qkv_split = nil;

    // Pipelines (ctx_dec: tf_transformer_dec.metal)
    id<MTLComputePipelineState> pso_dec_embed_ln = nil;
    id<MTLComputePipelineState> pso_dec_norm = nil;
    id<MTLComputePipelineState> pso_fl_filter_topk = nil;
    id<MTLComputePipelineState> pso_fl_beam_commit = nil;
    id<MTLComputePipelineState> pso_pack_bf12 = nil;
    // Beam cap idx: 0=>CAP=1, 1=>CAP=3, 2=>CAP=5, 3=>CAP=8; second idx: has_bias (0/1)
    id<MTLComputePipelineState> pso_gemv_q8[4][2];
    id<MTLComputePipelineState> pso_gemv_f16[4][2];
    id<MTLComputePipelineState> pso_gemv_bf12[4][2];

    // BF12 2-plane + CSR escape list pool for decoder linear weights
    tfmetal::Bf12Pool bf12_pool;
    std::unordered_map<NSUInteger, size_t> bf12_index;

    // Precomputed head-major P_cache: [n_enc][H_enc, kPrePosLen, Dh_enc] FP16
    id<MTLBuffer> b_pos_cache_h = nil;

    // Dynamic encoder & cross-KV buffers
    int cap_samples = 0, cap_t_mel = 0, cap_t_enc = 0, cap_mps_t = 0;
    int last_enc_len = 0;
    int last_xkv_q8 = 0;
    id<MTLBuffer> b_audio = nil, b_mel_raw = nil, b_mel_norm = nil;
    id<MTLBuffer> b_sub_a = nil, b_sub_b = nil;
    id<MTLBuffer> b_res = nil, b_xnorm = nil, b_ff = nil;
    id<MTLBuffer> b_pos_emb = nil, b_pos_p = nil, b_pos_ph = nil;
    id<MTLBuffer> b_attn_out = nil, b_conv_dw = nil;
    id<MTLBuffer> b_enc_f16 = nil, b_enc_proj = nil;
    id<MTLBuffer> b_qu = nil, b_qv = nil, b_kh = nil, b_vh = nil, b_oh = nil;
    id<MTLBuffer> b_ac = nil, b_bd = nil;

    // Dynamic precomputed cross-attention xK/xV buffers
    id<MTLBuffer> b_xK_f16 = nil, b_xV_f16 = nil;
    id<MTLBuffer> b_xK_q8  = nil, b_xK_s8  = nil;
    id<MTLBuffer> b_xV_q8  = nil, b_xV_s8  = nil;
    size_t xkv_f16_layer_bytes = 0;
    size_t xkv_q8_layer_bytes  = 0;
    size_t xkv_s8_layer_bytes  = 0;

    // Decoder buffers
    id<MTLBuffer> b_self_K = nil, b_self_V = nil;
    size_t self_kv_layer_bytes = 0;
    id<MTLBuffer> b_prefill_in = nil, b_prefill_qkv = nil, b_prefill_ff = nil;
    id<MTLBuffer> b_dec_res = nil, b_dec_norm = nil, b_dec_q = nil, b_dec_attn = nil, b_dec_ff = nil;
    id<MTLBuffer> b_xattn_part = nil;
    id<MTLBuffer> b_logits = nil, b_cand_lp = nil, b_cand_tok = nil;
    id<MTLBuffer> b_state = nil, b_dec_prompt = nil;

    // Required manifest lookup + byte-span check (fails init if any key is absent or OOB)
    mutable std::string missing_key;
    mutable std::string span_error;
    NSUInteger off(const std::string& k, size_t nbytes = 0) const {
        uint64_t o = tfmetal::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        if (o > weights.size || nbytes > weights.size - o) {
            if (span_error.empty()) {
                span_error = "Tensor '" + k + "' span [" + std::to_string(o) + ", +" +
                             std::to_string(nbytes) + ") exceeds .tfw size (" +
                             std::to_string(weights.size) + " B)";
            }
            return 0;
        }
        return (NSUInteger)o;
    }
    NSUInteger off_opt(const std::string& k, size_t nbytes = 0) const {
        auto it = offsets.find(k);
        if (it == offsets.end()) return 0;
        uint64_t o = it->second;
        if (o > weights.size || nbytes > weights.size - o) {
            if (span_error.empty()) {
                span_error = "Tensor '" + k + "' span [" + std::to_string(o) + ", +" +
                             std::to_string(nbytes) + ") exceeds .tfw size (" +
                             std::to_string(weights.size) + " B)";
            }
            return 0;
        }
        return (NSUInteger)o;
    }
    NSUInteger off_q(const std::string& k, size_t nbytes = 0) const {
        return enc_qkind ? off(k, nbytes) : off_opt(k, nbytes);
    }

    MPSMatrix* wrap_w_f16(NSUInteger offset, int rows, int cols) {
        if (rows <= 0 || cols <= 0) {
            if (span_error.empty()) span_error = "Invalid MPSMatrix weight dimensions";
            return nil;
        }
        size_t bytes = (size_t)rows * (size_t)cols * 2u;
        if ((size_t)offset > weights.size || bytes > weights.size - (size_t)offset) {
            if (span_error.empty()) {
                span_error = "MPSMatrix weight span exceeds .tfw size";
            }
            return nil;
        }
        MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                       columns:(NSUInteger)cols
                                                                      rowBytes:(NSUInteger)cols * 2
                                                                      dataType:MPSDataTypeFloat16];
        return [[MPSMatrix alloc] initWithBuffer:weights.buf offset:offset descriptor:d];
    }

    static int cap_idx_for(int beam_size) {
        if (beam_size <= 1) return 0;
        if (beam_size <= 3) return 1;
        if (beam_size <= 5) return 2;
        return 3;
    }

    static int cap_val_for(int cap_idx) {
        static const int caps[4] = { 1, 3, 5, 8 };
        return caps[cap_idx];
    }

    static void pick_sg_tile(int M, int N, int& bm, int& bn, int& tpg) {
        if (M <= 48 && N <= 1024) { bm = 16; bn = 32; tpg = 64; }
        else if (M <= 160 && N <= 1024) { bm = 32; bn = 32; tpg = 128; }
        else if (M <= 192) { bm = 32; bn = 64; tpg = 128; }
        else { bm = 64; bn = 64; tpg = 128; }
    }

    id<MTLComputePipelineState> get_gemm_pso(int bm, int bn, int epi, bool bias, int qkind) {
        GemmTileKey key { bm, bn, epi, qkind, bias };
        auto it = gemm_psos.find(key);
        if (it != gemm_psos.end()) return it->second;
        bool paired = (epi == 2 || epi == 3);
        const char* qstr = (qkind == 0) ? "f16" : (qkind == 1 ? "q8" : "q4");
        NSString* fn = paired
            ? [NSString stringWithFormat:@"gemm_sg_glu_%s_%dx%d", qstr, bm, bn]
            : [NSString stringWithFormat:@"gemm_sg_%s_%dx%d", qstr, bm, bn];
        auto pso = tfmetal::make_pipeline(ctx, fn, &epi, 1, &bias, 1, 1);
        if (pso) gemm_psos[key] = pso;
        return pso;
    }

    void encode_gemm_f16(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_off, NSUInteger bias_off, bool has_bias,
        id<MTLBuffer> bOut, NSUInteger out_off,
        int M, int N, int K, int epi, float scale = 1.0f)
    {
        // The simdgroup kernels and M4Gemm share these epilogue values and FP32 biases.
        if (m4.encode(enc, bX, x_off, weights.buf, w_off, weights.buf, bias_off, has_bias,
                      bOut, out_off, M, N, K, epi, scale)) return;
        int bm, bn, tpg;
        pick_sg_tile(M, N, bm, bn, tpg);
        auto pso = get_gemm_pso(bm, bn, epi, has_bias, 0);
        GemmParams gp { M, N, K, scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:2];
        [enc setBuffer:bOut offset:out_off atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tpg, 1, 1)];
    }

    void encode_gemm_enc(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_off, NSUInteger s_off, NSUInteger bias_off, bool has_bias,
        id<MTLBuffer> bOut, NSUInteger out_off,
        int M, int N, int K, int epi, int qkind, float scale = 1.0f)
    {
        if (qkind == 0) {
            encode_gemm_f16(enc, bX, x_off, w_off, bias_off, has_bias, bOut, out_off, M, N, K, epi, scale);
            return;
        }
        int bm, bn, tpg;
        pick_sg_tile(M, N, bm, bn, tpg);
        auto pso = get_gemm_pso(bm, bn, epi, has_bias, qkind);
        GemmParams gp { M, N, K, scale };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:s_off atIndex:2];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:3];
        [enc setBuffer:bOut offset:out_off atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn), (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tpg, 1, 1)];
    }

    bool precompute_pos_cache() {
        size_t layer_bytes = (size_t)kPrePosLen * (size_t)D_enc * 2;
        b_pos_cache_h = [ctx.device newBufferWithLength:(NSUInteger)(n_enc + 1) * layer_bytes
                                                options:MTLResourceStorageModePrivate];
        id<MTLBuffer> tmp_pe = [ctx.device newBufferWithLength:layer_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> tmp_p  = [ctx.device newBufferWithLength:layer_bytes options:MTLResourceStorageModePrivate];
        if (!b_pos_cache_h || !tmp_pe || !tmp_p) {
            gpu_error = "Failed to allocate encoder position cache buffers";
            return false;
        }

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        CnRelPosParams rpp { kPrePosMaxT, D_enc };
        [enc setComputePipelineState:pso_rel_pos];
        [enc setBuffer:tmp_pe offset:0 atIndex:0];
        [enc setBytes:&rpp length:sizeof(rpp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(D_enc / 2), (NSUInteger)kPrePosLen, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, (NSUInteger)(D_enc / 2)), 2, 1)];
        MPSMatrix *mPE = nil, *mP = nil;
        MPSMatrixMultiplication* mmPos = nil;
        if (!m4.ready) {
            [enc endEncoding];
            mPE = [[MPSMatrix alloc] initWithBuffer:tmp_pe
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)kPrePosLen
                                                                 columns:(NSUInteger)D_enc
                                                                rowBytes:(NSUInteger)D_enc * 2
                                                                dataType:MPSDataTypeFloat16]];
            mP = [[MPSMatrix alloc] initWithBuffer:tmp_p
                descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)kPrePosLen
                                                                 columns:(NSUInteger)D_enc
                                                                rowBytes:(NSUInteger)D_enc * 2
                                                                dataType:MPSDataTypeFloat16]];
            mmPos = [[MPSMatrixMultiplication alloc]
                initWithDevice:ctx.device transposeLeft:NO transposeRight:YES
                    resultRows:(NSUInteger)kPrePosLen resultColumns:(NSUInteger)D_enc
               interiorColumns:(NSUInteger)D_enc alpha:1.0 beta:0.0];
        }

        CnPosHeadsParams ph_p { kPrePosLen, H_enc, Dh_enc };
        NSUInteger d4 = (NSUInteger)(Dh_enc / 4);
        NSUInteger tg_x = std::min<NSUInteger>(32, d4);
        for (int i = 0; i < n_enc; ++i) {
            if (m4.ready) {
                encode_gemm_f16(enc, tmp_pe, 0, enc_L[i].attn_pos, 0, false,
                                tmp_p, 0, kPrePosLen, D_enc, D_enc, tfmetal::M4_EPI_STORE);
            } else {
                [mmPos encodeToCommandBuffer:cb leftMatrix:mPE rightMatrix:enc_L[i].m_attn_pos resultMatrix:mP];
                enc = [cb computeCommandEncoder];
            }
            [enc setComputePipelineState:pso_pos_heads];
            [enc setBuffer:tmp_p offset:0 atIndex:0];
            [enc setBuffer:b_pos_cache_h offset:(NSUInteger)((size_t)i * layer_bytes) atIndex:1];
            [enc setBytes:&ph_p length:sizeof(ph_p) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(d4, (NSUInteger)kPrePosLen, (NSUInteger)H_enc)
           threadsPerThreadgroup:MTLSizeMake(tg_x, 4, 1)];
            if (!m4.ready) [enc endEncoding];
        }
        if (m4.ready) [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        return !tfmetal::cb_failed(cb, gpu_error);
    }

    void pack_bf12_decoder() {
        std::vector<tfmetal::Bf12Spec> specs;
        specs.reserve((size_t)n_dec * 6 + 1);
        auto add = [&](NSUInteger src_off, int N, int K) {
            if (src_off == 0 || bf12_index.count(src_off)) return;
            bf12_index[src_off] = specs.size();
            specs.push_back({ src_off, N, K });
        };
        add(o_proj_out_f16, vocab, D_dec);
        for (int l = 0; l < n_dec; ++l) {
            const auto& lay = dec_L[l];
            add(lay.sa_qkv_f16, 3 * D_dec, D_dec);
            add(lay.sa_out_f16, D_dec,     D_dec);
            add(lay.xa_q_f16,   D_dec,     D_dec);
            add(lay.xa_out_f16, D_dec,     D_dec);
            add(lay.fc1_f16,    d_ff_dec,  D_dec);
            add(lay.fc2_f16,    D_dec,     d_ff_dec);
        }
        bf12_ready = false;
        if (!tfmetal::pack_bf12_pool(ctx_dec, pso_pack_bf12, weights.buf, specs, tfmetal::Bf12Policy::Rounded, bf12_pool)) {
            bf12_index.clear();
            return;
        }
        for (const auto& m : bf12_pool.mats) {
            if (m.valid) { bf12_ready = true; break; }
        }
    }

    bool ensure_capacity(int n_samples, int t_mel, int t_enc) {
        auto grow_cap = [](int req, int floor_cap, int cur_cap) -> int {
            int64_t doubled = (int64_t)cur_cap * 2;
            int64_t target = std::max<int64_t>({ (int64_t)req, (int64_t)floor_cap, doubled });
            if (target <= 0 || target > (int64_t)INT_MAX) return -1;
            return (int)target;
        };
        if (n_samples > cap_samples) {
            int new_cap = grow_cap(n_samples, 16000, cap_samples);
            if (new_cap <= 0) {
                gpu_error = "Canary audio capacity overflow";
                return false;
            }
            id<MTLBuffer> nb_audio = [ctx.device newBufferWithLength:(NSUInteger)new_cap * 4
                                                             options:MTLResourceStorageModeShared];
            if (!nb_audio) {
                gpu_error = "Failed to allocate Canary audio buffer";
                return false;
            }
            b_audio = nb_audio;
            cap_samples = new_cap;
        }
        if (t_mel > cap_t_mel) {
            int new_cap = grow_cap(t_mel, 256, cap_t_mel);
            if (new_cap <= 0) {
                gpu_error = "Canary mel capacity overflow";
                return false;
            }
            size_t t1 = (size_t)((new_cap - 1) / 2 + 1);
            size_t f1 = (size_t)(n_mels / 2);
            size_t f2 = (size_t)(n_mels / 4);
            id<MTLBuffer> nb_mel_raw  = [ctx.device newBufferWithLength:(size_t)new_cap * (size_t)n_mels * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_mel_norm = [ctx.device newBufferWithLength:(size_t)new_cap * (size_t)n_mels * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_sub_a    = [ctx.device newBufferWithLength:t1 * f1 * (size_t)sub_c * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_sub_b    = [ctx.device newBufferWithLength:t1 * f2 * (size_t)sub_c * 2 options:MTLResourceStorageModePrivate];
            if (!nb_mel_raw || !nb_mel_norm || !nb_sub_a || !nb_sub_b) {
                gpu_error = "Failed to allocate Canary mel/subsampling buffers";
                return false;
            }
            b_mel_raw = nb_mel_raw; b_mel_norm = nb_mel_norm;
            b_sub_a = nb_sub_a;     b_sub_b = nb_sub_b;
            cap_t_mel = new_cap;
        }
        if (t_enc > cap_t_enc) {
            int new_cap = grow_cap(t_enc, 256, cap_t_enc);
            if (new_cap <= 0) {
                gpu_error = "Canary encoder capacity overflow";
                return false;
            }
            size_t T = (size_t)new_cap;
            size_t Lpos = 2 * T - 1;
            size_t sub_flat = (size_t)sub_c * (size_t)(n_mels / 8);
            size_t ff_cols = std::max({ sub_flat, (size_t)3 * (size_t)D_enc, (size_t)d_ff_enc, (size_t)2 * (size_t)D_dec });
            id<MTLBuffer> nb_res      = [ctx.device newBufferWithLength:T * (size_t)D_enc * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_xnorm    = [ctx.device newBufferWithLength:T * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_ff       = [ctx.device newBufferWithLength:T * ff_cols * 2       options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_pos_emb  = [ctx.device newBufferWithLength:Lpos * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_pos_p    = [ctx.device newBufferWithLength:Lpos * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_pos_ph   = [ctx.device newBufferWithLength:Lpos * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_attn_out = [ctx.device newBufferWithLength:T * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_conv_dw  = [ctx.device newBufferWithLength:T * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_enc_f16  = [ctx.device newBufferWithLength:T * (size_t)D_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_enc_proj = has_enc_proj
                ? [ctx.device newBufferWithLength:T * (size_t)D_dec * 2 options:MTLResourceStorageModePrivate]
                : nil;
            size_t nxkv_f16 = T * (size_t)D_dec * 2;
            size_t nxkv_q8  = T * (size_t)D_dec;
            size_t nxkv_s8  = T * (size_t)(H_dec * (Dh_dec / 32)) * 2;
            size_t nd = (size_t)n_dec;
            if ((nxkv_f16 > 0 && nd > SIZE_MAX / nxkv_f16) ||
                (nxkv_q8 > 0 && nd > SIZE_MAX / nxkv_q8) ||
                (nxkv_s8 > 0 && nd > SIZE_MAX / nxkv_s8)) {
                gpu_error = "Canary cross-KV workspace byte-size overflow";
                return false;
            }
            id<MTLBuffer> nb_xK_f16 = [ctx.device newBufferWithLength:nd * nxkv_f16 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_xV_f16 = [ctx.device newBufferWithLength:nd * nxkv_f16 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_xK_q8  = [ctx.device newBufferWithLength:nd * nxkv_q8  options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_xK_s8  = [ctx.device newBufferWithLength:nd * nxkv_s8  options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_xV_q8  = [ctx.device newBufferWithLength:nd * nxkv_q8  options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_xV_s8  = [ctx.device newBufferWithLength:nd * nxkv_s8  options:MTLResourceStorageModePrivate];
            if (!nb_res || !nb_xnorm || !nb_ff || !nb_pos_emb || !nb_pos_p || !nb_pos_ph ||
                !nb_attn_out || !nb_conv_dw || !nb_enc_f16 || (has_enc_proj && !nb_enc_proj) ||
                !nb_xK_f16 || !nb_xV_f16 || !nb_xK_q8 || !nb_xK_s8 || !nb_xV_q8 || !nb_xV_s8) {
                gpu_error = "Failed to allocate Canary encoder/cross-KV workspace buffers";
                return false;
            }
            b_res = nb_res; b_xnorm = nb_xnorm; b_ff = nb_ff;
            b_pos_emb = nb_pos_emb; b_pos_p = nb_pos_p; b_pos_ph = nb_pos_ph;
            b_attn_out = nb_attn_out; b_conv_dw = nb_conv_dw; b_enc_f16 = nb_enc_f16;
            b_enc_proj = nb_enc_proj;
            xkv_f16_layer_bytes = nxkv_f16; xkv_q8_layer_bytes = nxkv_q8; xkv_s8_layer_bytes = nxkv_s8;
            b_xK_f16 = nb_xK_f16; b_xV_f16 = nb_xV_f16;
            b_xK_q8 = nb_xK_q8; b_xK_s8 = nb_xK_s8; b_xV_q8 = nb_xV_q8; b_xV_s8 = nb_xV_s8;
            cap_t_enc = new_cap;
        }
        int need_mps_t = (t_enc <= kMpsAttnMaxT) ? t_enc : 0;
        if (need_mps_t > cap_mps_t) {
            int grown = grow_cap(need_mps_t, 256, cap_mps_t);
            int new_cap = (grown > 0) ? std::min(kMpsAttnMaxT, grown) : kMpsAttnMaxT;
            size_t Tm = (size_t)new_cap;
            NSUInteger ac_rb_max = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)Tm dataType:MPSDataTypeFloat16];
            NSUInteger bd_rb_max = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)(2 * Tm - 1) dataType:MPSDataTypeFloat16];
            id<MTLBuffer> nb_qu = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * (size_t)Dh_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_qv = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * (size_t)Dh_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_kh = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * (size_t)Dh_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_vh = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * (size_t)Dh_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_oh = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * (size_t)Dh_enc * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_ac = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * ac_rb_max options:MTLResourceStorageModePrivate];
            id<MTLBuffer> nb_bd = [ctx.device newBufferWithLength:(size_t)H_enc * Tm * bd_rb_max options:MTLResourceStorageModePrivate];
            if (!nb_qu || !nb_qv || !nb_kh || !nb_vh || !nb_oh || !nb_ac || !nb_bd) {
                gpu_error = "Failed to allocate Canary MPS attention buffers";
                return false;
            }
            b_qu = nb_qu; b_qv = nb_qv; b_kh = nb_kh; b_vh = nb_vh; b_oh = nb_oh;
            b_ac = nb_ac; b_bd = nb_bd;
            cap_mps_t = new_cap;
        }
        return true;
    }

    bool init(const std::string& common_msl, const std::string& canary_msl, const std::string& dec_msl, const std::string& tfw_path) {
        std::unordered_map<std::string, int> ci;
        double ceps = 1e-5, cpre = 0.97;
        std::string eq_str;
        if (!parse_tfw_json(tfw_path + ".json", ci, ceps, cpre, eq_str, offsets)) return false;

        auto get_int = [&](const char* k, int def) {
            auto it = ci.find(k);
            return it != ci.end() ? it->second : def;
        };
        sample_rate  = get_int("sample_rate", 16000);
        n_fft        = get_int("n_fft", 512);
        win_length   = get_int("win_length", 400);
        hop_length   = get_int("hop_length", 160);
        n_mels       = get_int("n_mels", 128);
        preemph      = (float)cpre;
        sub_c        = get_int("subsampling_channels", 256);
        n_enc        = get_int("enc_layers", 32);
        D_enc        = get_int("enc_d_model", 1024);
        H_enc        = get_int("enc_heads", 8);
        if (D_enc <= 0 || D_enc > 65536 || H_enc <= 0 || D_enc % H_enc != 0) {
            g_last_error = "Invalid Canary encoder geometry in .tfw.json";
            return false;
        }
        Dh_enc       = get_int("enc_head_dim", D_enc / H_enc);
        d_ff_enc     = get_int("enc_ffn", 4 * D_enc);
        conv_k       = get_int("conv_kernel_size", 9);
        scale_input  = get_int("scale_input", 0);
        has_enc_proj = get_int("has_enc_proj", 0);
        n_dec        = get_int("dec_layers", 8);
        D_dec        = get_int("dec_d_model", 1024);
        H_dec        = get_int("dec_heads", 8);
        if (D_dec <= 0 || D_dec > 65536 || H_dec <= 0 || D_dec % H_dec != 0) {
            g_last_error = "Invalid Canary decoder geometry in .tfw.json";
            return false;
        }
        Dh_dec       = get_int("dec_head_dim", D_dec / H_dec);
        d_ff_dec     = get_int("dec_ffn", 4 * D_dec);
        vocab        = get_int("vocab_size", 16384);
        max_pos      = get_int("max_pos", 1024);
        pad_id       = get_int("pad_token_id", 2);
        eos_id       = get_int("eos_token_id", 3);
        bos_id       = get_int("bos_token_id", 4);
        dec_start_id = get_int("decoder_start_token_id", 7);
        eps          = (float)ceps;
        has_dec_q8   = get_int("has_dec_q8", 0) != 0;
        enc_qkind    = (eq_str == "w4ffn") ? 2 : ((eq_str == "q8") ? 1 : 0);

        if (sample_rate <= 0 || n_fft != 512 || win_length <= 0 || win_length > n_fft ||
            hop_length <= 0 || conv_k != 9 || sub_c <= 0 || (sub_c % 4) != 0 ||
            n_enc <= 0 || n_dec <= 0 || H_enc <= 0 || H_dec <= 0 ||
            D_enc <= 0 || (D_enc % 32) != 0 || D_dec <= 0 || (D_dec % 32) != 0 ||
            Dh_enc <= 0 || (Dh_enc % 32) != 0 || Dh_enc > 128 ||
            Dh_dec <= 0 || (Dh_dec % 32) != 0 || Dh_dec > 128 ||
            (size_t)H_enc * (size_t)Dh_enc != (size_t)D_enc ||
            (size_t)H_dec * (size_t)Dh_dec != (size_t)D_dec ||
            d_ff_enc <= 0 || (d_ff_enc % 32) != 0 || d_ff_dec <= 0 || (d_ff_dec % 32) != 0 ||
            vocab <= 0 || max_pos <= 1 || max_pos > kMaxDecCtx ||
            n_mels <= 0 || (n_mels % 8) != 0 || n_mels > 256) {
            g_last_error = "Unsupported Canary model dimensions in .tfw.json";
            return false;
        }
        if (!has_enc_proj && D_enc != D_dec) {
            g_last_error = "enc_d_model != dec_d_model without encoder_decoder_proj";
            return false;
        }

        std::string s_common, s_canary, s_dec, read_err;
        if (!tfmetal::read_text_file(common_msl, s_common, read_err) ||
            !tfmetal::read_text_file(canary_msl, s_canary, read_err) ||
            !tfmetal::read_text_file(dec_msl,    s_dec,    read_err)) {
            g_last_error = "Failed to read Metal shader: " + read_err;
            return false;
        }

        std::string src_enc = s_common + "\n" + s_canary;
        char enc_name[64], dec_name[64];
        snprintf(enc_name, sizeof(enc_name), "canary_enc_%016llx.metallib", (unsigned long long)fnv1a64(src_enc));
        snprintf(dec_name, sizeof(dec_name), "canary_dec_%016llx.metallib", (unsigned long long)fnv1a64(s_dec));

        if (!tfmetal::init_context(ctx, src_enc, tfmetal::archive_cache_path(enc_name))) {
            g_last_error = "Canary encoder MSL compile failed: " + ctx.last_error;
            return false;
        }
        if (!tfmetal::init_context(ctx_dec, s_dec, tfmetal::archive_cache_path(dec_name))) {
            g_last_error = "Canary decoder MSL compile failed: " + ctx_dec.last_error;
            return false;
        }
        ctx_dec.queue = ctx.queue;
        m4.init(ctx);

        if (!tfmetal::mmap_weights(ctx, tfw_path, weights)) {
            g_last_error = "mmap weights failed: " + ctx.last_error;
            return false;
        }

        // Resolve manifest offsets and validate byte spans before creating GPU views
        const size_t n_freq = (size_t)(n_fft / 2 + 1);
        const size_t sub_flat_dim = (size_t)sub_c * (size_t)(n_mels / 8);
        const size_t De = (size_t)D_enc, Fe = (size_t)d_ff_enc;
        const size_t Dd = (size_t)D_dec, Fd = (size_t)d_ff_dec, V = (size_t)vocab;
        o_mel_fb    = off("mel_fb", (size_t)n_mels * n_freq * 4u);
        o_hann      = off("hann_win", (size_t)win_length * 4u);
        o_pre_c0_w  = off("pre.conv0.w", (size_t)sub_c * 9u * 4u); o_pre_c0_b  = off("pre.conv0.b", (size_t)sub_c * 4u);
        o_pre_c2_w  = off("pre.conv2.w", (size_t)sub_c * 9u * 4u); o_pre_c2_b  = off("pre.conv2.b", (size_t)sub_c * 4u);
        o_pre_c3_w  = off("pre.conv3.w", (size_t)sub_c * (size_t)sub_c * 2u); o_pre_c3_b  = off("pre.conv3.b", (size_t)sub_c * 4u);
        o_pre_c5_w  = off("pre.conv5.w", (size_t)sub_c * 9u * 4u); o_pre_c5_b  = off("pre.conv5.b", (size_t)sub_c * 4u);
        o_pre_c6_w  = off("pre.conv6.w", (size_t)sub_c * (size_t)sub_c * 2u); o_pre_c6_b  = off("pre.conv6.b", (size_t)sub_c * 4u);
        o_pre_out_w = off("pre.out.w", De * sub_flat_dim * 2u);    o_pre_out_b = off("pre.out.b", De * 4u);

        auto enc_mat_bytes = [&](size_t rows, size_t cols, bool is_ffn) -> size_t {
            if (enc_qkind == 0) return rows * cols * 2u;
            if (enc_qkind == 2 && is_ffn) return rows * (cols / 2u);
            return rows * cols;
        };
        auto enc_scale_bytes = [&](size_t rows, size_t cols) -> size_t {
            return enc_qkind ? rows * (cols / 32u) * 2u : 0u;
        };

        enc_L.resize((size_t)n_enc);
        for (int i = 0; i < n_enc; ++i) {
            std::string p = "enc.L" + std::to_string(i) + ".";
            auto& L = enc_L[i];
            L.norm_ff1_w  = off(p + "norm_ff1.w", De * 4u);  L.norm_ff1_b  = off(p + "norm_ff1.b", De * 4u);
            L.ff1_w1      = off(p + "ff1.w1", enc_mat_bytes(Fe, De, true));     L.ff1_w1_s    = off_q(p + "ff1.w1.s", enc_scale_bytes(Fe, De)); L.ff1_b1 = off(p + "ff1.b1", Fe * 4u);
            L.ff1_w2      = off(p + "ff1.w2", enc_mat_bytes(De, Fe, true));     L.ff1_w2_s    = off_q(p + "ff1.w2.s", enc_scale_bytes(De, Fe)); L.ff1_b2 = off(p + "ff1.b2", De * 4u);
            L.norm_att_w  = off(p + "norm_att.w", De * 4u);  L.norm_att_b  = off(p + "norm_att.b", De * 4u);
            L.attn_qkv    = off(p + "attn.qkv", enc_mat_bytes(3u * De, De, false)); L.attn_qkv_s = off_q(p + "attn.qkv.s", enc_scale_bytes(3u * De, De)); L.attn_qkv_b = off(p + "attn.qkv.b", 3u * De * 4u);
            L.attn_pos    = off(p + "attn.pos", De * De * 2u);
            L.attn_out    = off(p + "attn.out", enc_mat_bytes(De, De, false));  L.attn_out_s  = off_q(p + "attn.out.s", enc_scale_bytes(De, De)); L.attn_out_b = off(p + "attn.out.b", De * 4u);
            L.attn_u      = off(p + "attn.u", De * 4u);      L.attn_v      = off(p + "attn.v", De * 4u);
            L.norm_conv_w = off(p + "norm_conv.w", De * 4u); L.norm_conv_b = off(p + "norm_conv.b", De * 4u);
            L.conv_pw1    = off(p + "conv.pw1", enc_mat_bytes(2u * De, De, false)); L.conv_pw1_s = off_q(p + "conv.pw1.s", enc_scale_bytes(2u * De, De)); L.conv_pw1_b = off(p + "conv.pw1.b", 2u * De * 4u);
            L.conv_dw_w   = off(p + "conv.dw_w", De * (size_t)conv_k * 4u);     L.conv_dw_b   = off(p + "conv.dw_b", De * 4u);
            L.conv_pw2    = off(p + "conv.pw2", enc_mat_bytes(De, De, false));  L.conv_pw2_s  = off_q(p + "conv.pw2.s", enc_scale_bytes(De, De)); L.conv_pw2_b = off(p + "conv.pw2.b", De * 4u);
            L.norm_ff2_w  = off(p + "norm_ff2.w", De * 4u);  L.norm_ff2_b  = off(p + "norm_ff2.b", De * 4u);
            L.ff2_w1      = off(p + "ff2.w1", enc_mat_bytes(Fe, De, true));     L.ff2_w1_s    = off_q(p + "ff2.w1.s", enc_scale_bytes(Fe, De)); L.ff2_b1 = off(p + "ff2.b1", Fe * 4u);
            L.ff2_w2      = off(p + "ff2.w2", enc_mat_bytes(De, Fe, true));     L.ff2_w2_s    = off_q(p + "ff2.w2.s", enc_scale_bytes(De, Fe)); L.ff2_b2 = off(p + "ff2.b2", De * 4u);
            L.norm_out_w  = off(p + "norm_out.w", De * 4u);  L.norm_out_b  = off(p + "norm_out.b", De * 4u);
        }
        if (has_enc_proj) {
            o_enc_proj_w = off("enc.proj.w", Dd * De * 2u);
            o_enc_proj_b = off("enc.proj.b", Dd * 4u);
        }

        o_dec_embed_f16 = off("dec.embed.f16", V * Dd * 2u);
        o_dec_pos       = off("dec.pos_emb", (size_t)max_pos * Dd * 4u);
        o_dec_emb_ln_w  = off("dec.emb_ln.w", Dd * 4u);
        o_dec_emb_ln_b  = off("dec.emb_ln.b", Dd * 4u);
        o_dec_norm_w    = off("dec.norm.w", Dd * 4u);
        o_dec_norm_b    = off("dec.norm.b", Dd * 4u);
        o_proj_out_f16  = off_opt("dec.proj_out.f16", V * Dd * 2u);
        if (o_proj_out_f16 == 0) o_proj_out_f16 = o_dec_embed_f16;
        o_proj_out_b    = off("dec.proj_out.b", V * 4u);
        if (has_dec_q8) {
            o_proj_out_q8 = off("dec.proj_out.q8", V * Dd);
            o_proj_out_s8 = off("dec.proj_out.s8", V * (Dd / 32u) * 2u);
        }

        dec_L.resize((size_t)n_dec);
        for (int l = 0; l < n_dec; ++l) {
            std::string p = "dec.L" + std::to_string(l) + ".";
            auto& d = dec_L[l];
            d.sa_ln_w    = off(p + "sa_ln.w", Dd * 4u);         d.sa_ln_b    = off(p + "sa_ln.b", Dd * 4u);
            d.sa_qkv_f16 = off(p + "sa_qkv.f16", 3u * Dd * Dd * 2u); d.sa_qkv_b = off(p + "sa_qkv.b", 3u * Dd * 4u);
            d.sa_out_f16 = off(p + "sa_out.f16", Dd * Dd * 2u); d.sa_out_b = off(p + "sa_out.b", Dd * 4u);
            d.xa_ln_w    = off(p + "xa_ln.w", Dd * 4u);         d.xa_ln_b    = off(p + "xa_ln.b", Dd * 4u);
            d.xa_q_f16   = off(p + "xa_q.f16", Dd * Dd * 2u);   d.xa_q_b     = off(p + "xa_q.b", Dd * 4u);
            d.xa_kv_f16  = off(p + "xa_kv.f16", 2u * Dd * Dd * 2u); d.xa_kv_b = off(p + "xa_kv.b", 2u * Dd * 4u);
            d.xa_out_f16 = off(p + "xa_out.f16", Dd * Dd * 2u); d.xa_out_b = off(p + "xa_out.b", Dd * 4u);
            d.mlp_ln_w   = off(p + "mlp_ln.w", Dd * 4u);        d.mlp_ln_b   = off(p + "mlp_ln.b", Dd * 4u);
            d.fc1_f16    = off(p + "fc1.f16", Fd * Dd * 2u);    d.fc1_b      = off(p + "fc1.b", Fd * 4u);
            d.fc2_f16    = off(p + "fc2.f16", Dd * Fd * 2u);    d.fc2_b      = off(p + "fc2.b", Dd * 4u);
            if (has_dec_q8) {
                d.sa_qkv_q8 = off(p + "sa_qkv.q8", 3u * Dd * Dd); d.sa_qkv_s8 = off(p + "sa_qkv.s8", 3u * Dd * (Dd / 32u) * 2u);
                d.sa_out_q8 = off(p + "sa_out.q8", Dd * Dd);      d.sa_out_s8 = off(p + "sa_out.s8", Dd * (Dd / 32u) * 2u);
                d.xa_q_q8   = off(p + "xa_q.q8", Dd * Dd);        d.xa_q_s8   = off(p + "xa_q.s8", Dd * (Dd / 32u) * 2u);
                d.xa_out_q8 = off(p + "xa_out.q8", Dd * Dd);      d.xa_out_s8 = off(p + "xa_out.s8", Dd * (Dd / 32u) * 2u);
                d.fc1_q8    = off(p + "fc1.q8", Fd * Dd);         d.fc1_s8    = off(p + "fc1.s8", Fd * (Dd / 32u) * 2u);
                d.fc2_q8    = off(p + "fc2.q8", Dd * Fd);         d.fc2_s8    = off(p + "fc2.s8", Dd * (Fd / 32u) * 2u);
            }
        }

        if (!missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + missing_key;
            return false;
        }
        if (!span_error.empty()) {
            g_last_error = span_error;
            return false;
        }

        for (int i = 0; i < n_enc; ++i) {
            auto& L = enc_L[i];
            L.m_attn_pos = wrap_w_f16(L.attn_pos, D_enc, D_enc);
            if (enc_qkind == 0) {
                L.m_ff1_w1   = wrap_w_f16(L.ff1_w1,   d_ff_enc,  D_enc);
                L.m_ff1_w2   = wrap_w_f16(L.ff1_w2,   D_enc,     d_ff_enc);
                L.m_attn_qkv = wrap_w_f16(L.attn_qkv, 3 * D_enc, D_enc);
                L.m_attn_out = wrap_w_f16(L.attn_out, D_enc,     D_enc);
                L.m_conv_pw1 = wrap_w_f16(L.conv_pw1, 2 * D_enc, D_enc);
                L.m_conv_pw2 = wrap_w_f16(L.conv_pw2, D_enc,     D_enc);
                L.m_ff2_w1   = wrap_w_f16(L.ff2_w1,   d_ff_enc,  D_enc);
                L.m_ff2_w2   = wrap_w_f16(L.ff2_w2,   D_enc,     d_ff_enc);
            }
        }
        for (int l = 0; l < n_dec; ++l) {
            dec_L[l].m_xa_kv = wrap_w_f16(dec_L[l].xa_kv_f16, 2 * D_dec, D_dec);
        }
        if (!span_error.empty()) {
            g_last_error = span_error;
            return false;
        }

        // Build compute pipelines
        pso_ln_f16          = tfmetal::make_pipeline(ctx, @"layernorm_f32_to_f16");
        pso_ln_inp          = tfmetal::make_pipeline(ctx, @"layernorm_f32_inplace");
        pso_cast_f16        = tfmetal::make_pipeline(ctx, @"cast_f32_to_f16");
        pso_mel_stft        = tfmetal::make_pipeline(ctx, @"cn_mel_stft");
        pso_mel_norm        = tfmetal::make_pipeline(ctx, @"cn_mel_norm");
        pso_sub_c0          = tfmetal::make_pipeline(ctx, @"cn_sub_conv0");
        pso_sub_dw          = tfmetal::make_pipeline(ctx, @"cn_sub_dw");
        pso_sub_tr          = tfmetal::make_pipeline(ctx, @"cn_sub_transpose");
        pso_scale_f32       = tfmetal::make_pipeline(ctx, @"cn_scale_f32_inplace");
        pso_bias_silu       = tfmetal::make_pipeline(ctx, @"cn_bias_silu_inplace_f16");
        pso_add_bias_f16    = tfmetal::make_pipeline(ctx, @"cn_add_bias_f16_inplace");
        pso_bias_glu        = tfmetal::make_pipeline(ctx, @"cn_bias_glu_f16");
        pso_add_bias_ln_f16 = tfmetal::make_pipeline(ctx, @"cn_add_bias_ln_f32_to_f16");
        pso_add_bias_ln_inp = tfmetal::make_pipeline(ctx, @"cn_add_bias_ln_f32_inplace");
        pso_rel_pos         = tfmetal::make_pipeline(ctx, @"cn_rel_pos_emb");
        pso_pos_heads       = tfmetal::make_pipeline(ctx, @"cn_pos_to_heads");
        pso_qkv_prep        = tfmetal::make_pipeline(ctx, @"cn_qkv_prep_heads");
        pso_bgemm_nt        = tfmetal::make_pipeline(ctx, @"cn_batched_gemm_nt");
        pso_bgemm_nn        = tfmetal::make_pipeline(ctx, @"cn_batched_gemm_nn_flat");
        pso_rel_soft        = tfmetal::make_pipeline(ctx, @"cn_relpos_softmax_inplace");
        pso_heads_flat      = tfmetal::make_pipeline(ctx, @"cn_heads_to_flat");
        pso_flash_attn      = tfmetal::make_pipeline(ctx, @"cn_relpos_flash_attn");
        pso_dwconv          = tfmetal::make_pipeline(ctx, @"cn_dwconv1d_k9_silu");
        pso_xkv_split_f16   = tfmetal::make_pipeline(ctx, @"cn_xkv_split_f16");
        pso_xkv_split_q8    = tfmetal::make_pipeline(ctx, @"cn_xkv_split_q8");
        pso_dec_self_attn   = tfmetal::make_pipeline(ctx, @"cn_dec_self_attn_d128");
        pso_dec_xattn_reduce= tfmetal::make_pipeline(ctx, @"cn_dec_cross_attn_reduce_d128");
        pso_dec_relu        = tfmetal::make_pipeline(ctx, @"cn_dec_relu_inplace_f32");

        pso_dec_embed_ln    = tfmetal::make_pipeline(ctx_dec, @"tf_dec_embed_ln");
        pso_dec_norm        = tfmetal::make_pipeline(ctx_dec, @"tf_dec_norm");
        pso_fl_filter_topk  = tfmetal::make_pipeline(ctx_dec, @"tf_fl_logits_filter_topk");
        pso_fl_beam_commit  = tfmetal::make_pipeline(ctx_dec, @"tf_fl_beam_commit");
        pso_pack_bf12       = tfmetal::make_pipeline(ctx_dec, @"tf_dec_pack_bf12");

        const int caps[4] = { 1, 3, 5, 8 };
        for (int c = 0; c < 4; ++c) {
            int cap = caps[c];
            NSString* xname = [NSString stringWithFormat:@"cn_dec_cross_attn_split_d128_b%d", cap];
            pso_dec_xattn_split[c] = tfmetal::make_pipeline(ctx, xname);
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
        if (!pso_mel_stft || !pso_flash_attn || !pso_dec_self_attn || !pso_dec_xattn_split[0] ||
            !pso_dec_xattn_reduce || !pso_dec_relu || !pso_dec_embed_ln || !pso_gemv_bf12[0][1] ||
            !pso_gemv_q8[0][1] || !pso_gemv_f16[0][1] || !pso_fl_beam_commit || !pso_pack_bf12) {
            g_last_error = "Canary pipeline build failed: " + ctx.last_error + " / " + ctx_dec.last_error;
            return false;
        }

        // Pre-warm encoder GEMM PSOs used for this enc_quant
        struct TileSz { int bm, bn; };
        TileSz tsz[] = {{16, 32}, {32, 32}, {32, 64}, {64, 64}};
        int q_ffn  = (enc_qkind == 2) ? 2 : enc_qkind;
        int q_attn = (enc_qkind == 0) ? 0 : 1;
        for (auto ts : tsz) {
            get_gemm_pso(ts.bm, ts.bn, 6, true, 0);
            get_gemm_pso(ts.bm, ts.bn, 5, true, 0);
            get_gemm_pso(ts.bm, ts.bn, 0, false, 0);
            if (has_enc_proj) get_gemm_pso(ts.bm, ts.bn, 0, true, 0);
            if (enc_qkind != 0) {
                get_gemm_pso(ts.bm, ts.bn, 0, true, q_attn);
                get_gemm_pso(ts.bm, ts.bn, 2, true, q_attn);
                get_gemm_pso(ts.bm, ts.bn, 4, true, q_attn);
                get_gemm_pso(ts.bm, ts.bn, 1, true, q_ffn);
                get_gemm_pso(ts.bm, ts.bn, 4, true, q_ffn);
            }
        }
        tfmetal::save_archive(ctx);
        tfmetal::save_archive(ctx_dec);

        // Allocate fixed decoder buffers
        auto dev = ctx.device;
        self_kv_layer_bytes = (size_t)kMaxBeams * (size_t)H_dec * (size_t)kMaxDecCtx * (size_t)Dh_dec * 2;
        b_self_K     = [dev newBufferWithLength:(size_t)n_dec * self_kv_layer_bytes options:MTLResourceStorageModePrivate];
        b_self_V     = [dev newBufferWithLength:(size_t)n_dec * self_kv_layer_bytes options:MTLResourceStorageModePrivate];
        b_dec_res    = [dev newBufferWithLength:(size_t)kMaxPrompt * (size_t)D_dec * 4 options:MTLResourceStorageModePrivate];
        b_dec_norm   = [dev newBufferWithLength:(size_t)kMaxPrompt * (size_t)D_dec * 4 options:MTLResourceStorageModePrivate];
        b_dec_q      = [dev newBufferWithLength:(size_t)kMaxPrompt * (size_t)D_dec * 4 options:MTLResourceStorageModePrivate];
        b_dec_attn   = [dev newBufferWithLength:(size_t)kMaxPrompt * (size_t)D_dec * 4 options:MTLResourceStorageModePrivate];
        b_dec_ff     = [dev newBufferWithLength:(size_t)kMaxPrompt * (size_t)d_ff_dec * 4 options:MTLResourceStorageModePrivate];
        if (m4.ready) {
            pso_prefill_qkv_split = tfmetal::make_pipeline(ctx, @"cn_prefill_qkv_split");
            b_prefill_in = [dev newBufferWithLength:(size_t)kMaxPrompt * D_dec * 2 options:MTLResourceStorageModePrivate];
            b_prefill_qkv = [dev newBufferWithLength:(size_t)kMaxPrompt * 3 * D_dec * 4 options:MTLResourceStorageModePrivate];
            b_prefill_ff = [dev newBufferWithLength:(size_t)kMaxPrompt * d_ff_dec * 2 options:MTLResourceStorageModePrivate];
        }
        b_xattn_part = [dev newBufferWithLength:(size_t)kMaxPrompt * (size_t)H_dec * kXAttnSplit * 130 * 4 options:MTLResourceStorageModePrivate];
        b_logits     = [dev newBufferWithLength:(size_t)kMaxBeams * (size_t)vocab * 4 options:MTLResourceStorageModePrivate];
        b_cand_lp    = [dev newBufferWithLength:(size_t)kMaxBeams * 16 * 4 options:MTLResourceStorageModePrivate];
        b_cand_tok   = [dev newBufferWithLength:(size_t)kMaxBeams * 16 * 4 options:MTLResourceStorageModePrivate];
        b_state      = [dev newBufferWithLength:sizeof(DecState) options:MTLResourceStorageModeShared];
        b_dec_prompt = [dev newBufferWithLength:(size_t)kMaxPrompt * 4 options:MTLResourceStorageModeShared];
        if (!b_self_K || !b_self_V || !b_dec_res || !b_dec_norm || !b_dec_q || !b_dec_attn ||
            !b_dec_ff || !b_xattn_part || !b_logits || !b_cand_lp || !b_cand_tok ||
            !b_state || !b_dec_prompt) {
            g_last_error = "Failed to allocate Canary decoder GPU buffers";
            return false;
        }

        if (!precompute_pos_cache()) {
            g_last_error = "Canary position-cache precompute failed: " + gpu_error;
            return false;
        }
        pack_bf12_decoder();
        if (!ensure_capacity(16000 * 10, 1000, 128)) {
            g_last_error = gpu_error;
            return false;
        }
        return true;
    }

    int encode_audio(
        const float* audio, int n_samples,
        int layers_per_commit, int xkv_q8,
        float* out_mel, int* out_t_mel,
        float* out_enc,
        double* out_ms)
    {
        last_enc_len = 0;
        if (!audio || n_samples < hop_length) {
            g_last_error = "Audio must contain at least hop_length samples";
            return -1;
        }
        // ParakeetFeatureExtractor drops the last STFT frame.
        return encode_input(audio, n_samples, nullptr, n_samples / hop_length,
                            layers_per_commit, xkv_q8, out_mel, out_t_mel, out_enc, out_ms);
    }

    int encode_features(const float* features, int t_mel, int bins, int layers_per_commit, double* out_ms) {
        last_enc_len = 0;
        if (!features || bins != 128 || bins != n_mels || t_mel < 1 || t_mel > 8 * kPrePosMaxT) {
            g_last_error = "Expected normalized Canary features [1..4096, 128]";
            return -1;
        }
        const size_t count = (size_t)t_mel * (size_t)bins;
        if (!std::all_of(features, features + count, [](float x) { return std::isfinite(x); })) {
            g_last_error = "Canary features must be finite";
            return -1;
        }
        return encode_input(nullptr, 0, features, t_mel, layers_per_commit, 0,
                            nullptr, nullptr, nullptr, out_ms);
    }

    int encode_input(const float* audio, int n_samples, const float* features, int t_mel,
                     int layers_per_commit, int xkv_q8,
                     float* out_mel, int* out_t_mel, float* out_enc, double* out_ms)
    {
        @autoreleasepool {
            gpu_error.clear();
            sent_cbs.clear();
            const bool fine_commit = layers_per_commit < 0;
            if (fine_commit) layers_per_commit = 1;
            auto t0 = std::chrono::steady_clock::now();

            int t1 = (t_mel - 1) / 2 + 1;
            int t2 = (t1 - 1) / 2 + 1;
            int t3 = (t2 - 1) / 2 + 1;
            if (out_t_mel) *out_t_mel = t_mel;

            if (!ensure_capacity(n_samples, t_mel, t3)) {
                g_last_error = gpu_error;
                return -1;
            }
            // cn_sub_conv0 reads [time, mel] float32 directly. Copy the SDK
            // array into its own Metal-managed buffer, never into private storage.
            id<MTLBuffer> normalized = b_mel_norm;
            if (features) {
                normalized = [ctx.device newBufferWithBytes:features
                    length:(size_t)t_mel * (size_t)n_mels * sizeof(float)
                    options:MTLResourceStorageModeShared];
                if (!normalized) {
                    g_last_error = "Failed to upload Canary features";
                    return -1;
                }
            } else {
                memcpy(b_audio.contents, audio, (size_t)n_samples * sizeof(float));
            }
            // Optional debug readbacks (mel and/or encoder output)
            id<MTLBuffer> tmp_mel = nil, tmp_enc = nil;
            size_t mel_bytes = (size_t)t_mel * (size_t)n_mels * sizeof(float);
            size_t enc_bytes = (size_t)t3 * (size_t)D_enc * sizeof(float);
            if (out_mel) tmp_mel = [ctx.device newBufferWithLength:mel_bytes options:MTLResourceStorageModeShared];
            if (out_enc) tmp_enc = [ctx.device newBufferWithLength:enc_bytes options:MTLResourceStorageModeShared];
            if ((out_mel && !tmp_mel) || (out_enc && !tmp_enc)) {
                g_last_error = "No memory for the mel and encoder output of Canary";
                return -1;
            }

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) {
                g_last_error = "Failed to create Canary encoder command buffer";
                return -1;
            }
            // 60 Hz UI guard: the front end scales with audio length, so fine-commit mode also
            // cuts it into stages (mel | conv0 + dw1 + pw1 | dw2 + pw2 | transpose + out proj).
            auto fine_split = [&]() {
                if (!fine_commit) return;
                [enc endEncoding];
                sent_cbs.push_back(cb);
                [cb commit];
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            };

            if (!features) {
                // 1. Mel spectrogram (exact ParakeetFeatureExtractor)
                CnMelParams mp { n_samples, t_mel, win_length, hop_length, n_mels, preemph };
                [enc setComputePipelineState:pso_mel_stft];
                [enc setBuffer:b_audio offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:o_hann atIndex:1];
                [enc setBuffer:weights.buf offset:o_mel_fb atIndex:2];
                [enc setBuffer:b_mel_raw offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t_mel, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:pso_mel_norm];
                [enc setBuffer:b_mel_raw offset:0 atIndex:0];
                [enc setBuffer:b_mel_norm offset:0 atIndex:1];
                [enc setBytes:&mp length:sizeof(mp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_mels, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                fine_split();
            }

            // 2. 8x DwStridingSubsampling
            int f1 = n_mels / 2, f2 = n_mels / 4, f3 = n_mels / 8;
            CnSubConvParams sp0 { t_mel, n_mels, t1, f1, sub_c };
            [enc setComputePipelineState:pso_sub_c0];
            [enc setBuffer:normalized offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:o_pre_c0_w atIndex:1];
            [enc setBuffer:weights.buf offset:o_pre_c0_b atIndex:2];
            [enc setBuffer:b_sub_a offset:0 atIndex:3];
            [enc setBytes:&sp0 length:sizeof(sp0) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)sub_c, (NSUInteger)f1, (NSUInteger)t1)
           threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            CnSubConvParams sp1 { t1, f1, t2, f2, sub_c };
            [enc setComputePipelineState:pso_sub_dw];
            [enc setBuffer:b_sub_a offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:o_pre_c2_w atIndex:1];
            [enc setBuffer:weights.buf offset:o_pre_c2_b atIndex:2];
            [enc setBuffer:b_sub_b offset:0 atIndex:3];
            [enc setBytes:&sp1 length:sizeof(sp1) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)sub_c, (NSUInteger)f2, (NSUInteger)t2)
           threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            encode_gemm_f16(enc, b_sub_b, 0, o_pre_c3_w, o_pre_c3_b, true, b_sub_a, 0, t2 * f2, sub_c, sub_c, 6);

            fine_split();
            CnSubConvParams sp2 { t2, f2, t3, f3, sub_c };
            [enc setComputePipelineState:pso_sub_dw];
            [enc setBuffer:b_sub_a offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:o_pre_c5_w atIndex:1];
            [enc setBuffer:weights.buf offset:o_pre_c5_b atIndex:2];
            [enc setBuffer:b_sub_b offset:0 atIndex:3];
            [enc setBytes:&sp2 length:sizeof(sp2) atIndex:4];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)sub_c, (NSUInteger)f3, (NSUInteger)t3)
           threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            encode_gemm_f16(enc, b_sub_b, 0, o_pre_c6_w, o_pre_c6_b, true, b_sub_a, 0, t3 * f3, sub_c, sub_c, 6);

            fine_split();
            [enc setComputePipelineState:pso_sub_tr];
            [enc setBuffer:b_sub_a offset:0 atIndex:0];
            [enc setBuffer:b_ff offset:0 atIndex:1];
            [enc setBytes:&sp2 length:sizeof(sp2) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)sub_c, (NSUInteger)f3, (NSUInteger)t3)
           threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            encode_gemm_f16(enc, b_ff, 0, o_pre_out_w, o_pre_out_b, true, b_res, 0, t3, D_enc, sub_c * f3, 5);
            if (scale_input != 0) {
                CnScaleParams scp { t3 * D_enc, sqrtf((float)D_enc) };
                [enc setComputePipelineState:pso_scale_f32];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBytes:&scp length:sizeof(scp) atIndex:1];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)scp.n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            bool use_pos_cache = (t3 <= kPrePosMaxT);
            bool use_batched_attn = (t3 <= kMpsAttnMaxT) || (Dh_enc != 128);
            int Lpos = 2 * t3 - 1;
            if (!use_pos_cache) {
                CnRelPosParams rpp { t3, D_enc };
                [enc setComputePipelineState:pso_rel_pos];
                [enc setBuffer:b_pos_emb offset:0 atIndex:0];
                [enc setBytes:&rpp length:sizeof(rpp) atIndex:1];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(D_enc / 2), (NSUInteger)Lpos, 1)
               threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, (NSUInteger)(D_enc / 2)), 2, 1)];
            }

            NormParams np { t3, D_enc, eps };
            CnDwConvParams dcp { t3, D_enc };
            size_t pos_layer_bytes = (size_t)kPrePosLen * (size_t)D_enc * 2;
            NSUInteger dh4 = (NSUInteger)(Dh_enc / 4);
            NSUInteger dh4_tg = std::min<NSUInteger>(32, dh4);
            float attn_scale = 1.0f / sqrtf((float)Dh_enc);

            if (m4.ready || enc_qkind != 0) {
                // Single-encoder FastConformer with fused GEMM biases.
                if (m4.ready && enc_qkind == 0) fine_split();
                int q_ffn  = (enc_qkind == 2) ? 2 : enc_qkind;
                int q_attn = (enc_qkind == 0) ? 0 : 1;
                int ac_stride = (t3 + 3) & ~3;
                int bd_stride = Lpos;
                CnAttnParams ap { t3, H_enc, Dh_enc, attn_scale, ac_stride, bd_stride, 0, 0 };

                for (int i = 0; i < n_enc; ++i) {
                    const auto& L = enc_L[i];

                    // FFN 1
                    [enc setComputePipelineState:pso_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.norm_ff1_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_ff1_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemm_enc(enc, b_xnorm, 0, L.ff1_w1, L.ff1_w1_s, L.ff1_b1, true, b_ff, 0, t3, d_ff_enc, D_enc, 1, q_ffn);
                    encode_gemm_enc(enc, b_ff, 0, L.ff1_w2, L.ff1_w2_s, L.ff1_b2, true, b_res, 0, t3, D_enc, d_ff_enc, 4, q_ffn, 0.5f);

                    if (fine_commit) {
                        [enc endEncoding];
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    }
                    // Self-Attention
                    [enc setComputePipelineState:pso_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.norm_att_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_att_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemm_enc(enc, b_xnorm, 0, L.attn_qkv, L.attn_qkv_s, L.attn_qkv_b, true, b_ff, 0, t3, 3 * D_enc, D_enc, 0, q_attn);

                    if (use_batched_attn) {
                        if (!use_pos_cache) {
                            encode_gemm_f16(enc, b_pos_emb, 0, L.attn_pos, 0, false, b_pos_p, 0, Lpos, D_enc, D_enc, 0);
                            CnPosHeadsParams ph_p { Lpos, H_enc, Dh_enc };
                            [enc setComputePipelineState:pso_pos_heads];
                            [enc setBuffer:b_pos_p offset:0 atIndex:0];
                            [enc setBuffer:b_pos_ph offset:0 atIndex:1];
                            [enc setBytes:&ph_p length:sizeof(ph_p) atIndex:2];
                            [enc dispatchThreads:MTLSizeMake(dh4, (NSUInteger)Lpos, (NSUInteger)H_enc)
                           threadsPerThreadgroup:MTLSizeMake(dh4_tg, 4, 1)];
                        }
                        [enc setComputePipelineState:pso_qkv_prep];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:L.attn_qkv_b atIndex:1];
                        [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                        [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                        [enc setBuffer:b_qu offset:0 atIndex:4];
                        [enc setBuffer:b_qv offset:0 atIndex:5];
                        [enc setBuffer:b_kh offset:0 atIndex:6];
                        [enc setBuffer:b_vh offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc dispatchThreads:MTLSizeMake(dh4, (NSUInteger)t3, (NSUInteger)H_enc)
                       threadsPerThreadgroup:MTLSizeMake(dh4_tg, 4, 1)];

                        CnBatchedGemmParams gp_ac { t3, t3, Dh_enc, H_enc, Dh_enc, Dh_enc, t3, 0, ac_stride, attn_scale };
                        [enc setComputePipelineState:pso_bgemm_nt];
                        [enc setBuffer:b_qu offset:0 atIndex:0];
                        [enc setBuffer:b_kh offset:0 atIndex:1];
                        [enc setBuffer:b_ac offset:0 atIndex:2];
                        [enc setBytes:&gp_ac length:sizeof(gp_ac) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        CnBatchedGemmParams gp_bd {
                            t3, Lpos, Dh_enc, H_enc, Dh_enc, Dh_enc,
                            use_pos_cache ? kPrePosLen : Lpos,
                            use_pos_cache ? (kPrePosMaxT - t3) : 0,
                            bd_stride, attn_scale
                        };
                        [enc setBuffer:b_qv offset:0 atIndex:0];
                        if (use_pos_cache) [enc setBuffer:b_pos_cache_h offset:(NSUInteger)((size_t)i * pos_layer_bytes) atIndex:1];
                        else               [enc setBuffer:b_pos_ph offset:0 atIndex:1];
                        [enc setBuffer:b_bd offset:0 atIndex:2];
                        [enc setBytes:&gp_bd length:sizeof(gp_bd) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Lpos + 31) / 32), (NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_rel_soft];
                        [enc setBuffer:b_ac offset:0 atIndex:0];
                        [enc setBuffer:b_bd offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, (NSUInteger)H_enc, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        CnBatchedGemmParams gp_av { t3, Dh_enc, t3, H_enc, ac_stride, Dh_enc, t3, 0, D_enc, 1.0f };
                        [enc setComputePipelineState:pso_bgemm_nn];
                        [enc setBuffer:b_ac offset:0 atIndex:0];
                        [enc setBuffer:b_vh offset:0 atIndex:1];
                        [enc setBuffer:b_attn_out offset:0 atIndex:2];
                        [enc setBytes:&gp_av length:sizeof(gp_av) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Dh_enc + 31) / 32), (NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        encode_gemm_f16(enc, b_pos_emb, 0, L.attn_pos, 0, false, b_pos_p, 0, Lpos, D_enc, D_enc, 0);
                        [enc setComputePipelineState:pso_flash_attn];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:b_pos_p offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                        [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                        [enc setBuffer:b_attn_out offset:0 atIndex:4];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    encode_gemm_enc(enc, b_attn_out, 0, L.attn_out, L.attn_out_s, L.attn_out_b, true, b_res, 0, t3, D_enc, D_enc, 4, q_attn, 1.0f);

                    if (fine_commit) {
                        [enc endEncoding];
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    }
                    // Conv Module
                    [enc setComputePipelineState:pso_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.norm_conv_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_conv_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemm_enc(enc, b_xnorm, 0, L.conv_pw1, L.conv_pw1_s, L.conv_pw1_b, true, b_attn_out, 0, t3, D_enc, D_enc, 2, q_attn);

                    [enc setComputePipelineState:pso_dwconv];
                    [enc setBuffer:b_attn_out offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.conv_dw_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.conv_dw_b atIndex:2];
                    [enc setBuffer:b_conv_dw offset:0 atIndex:3];
                    [enc setBytes:&dcp length:sizeof(dcp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D_enc, (NSUInteger)t3, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];

                    encode_gemm_enc(enc, b_conv_dw, 0, L.conv_pw2, L.conv_pw2_s, L.conv_pw2_b, true, b_res, 0, t3, D_enc, D_enc, 4, q_attn, 1.0f);

                    if (fine_commit) {
                        [enc endEncoding];
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    }
                    // FFN 2 + norm_out
                    [enc setComputePipelineState:pso_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.norm_ff2_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_ff2_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    encode_gemm_enc(enc, b_xnorm, 0, L.ff2_w1, L.ff2_w1_s, L.ff2_b1, true, b_ff, 0, t3, d_ff_enc, D_enc, 1, q_ffn);
                    encode_gemm_enc(enc, b_ff, 0, L.ff2_w2, L.ff2_w2_s, L.ff2_b2, true, b_res, 0, t3, D_enc, d_ff_enc, 4, q_ffn, 0.5f);

                    [enc setComputePipelineState:pso_ln_inp];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.norm_out_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_out_b atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0) && (i + 1 < n_enc)) {
                        [enc endEncoding];
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    }
                }
                if (!m4.ready) {
                    [enc endEncoding];
                    enc = nil;
                }
            } else {
                // === FP16 MPSMatrixMultiplication + Fused AddBias+LN Path ===
                [enc endEncoding];
                auto dev = ctx.device;
                MPSMatrix* mXnorm  = [[MPSMatrix alloc] initWithBuffer:b_xnorm descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)D_enc rowBytes:(NSUInteger)D_enc * 2 dataType:MPSDataTypeFloat16]];
                MPSMatrix* mFF     = [[MPSMatrix alloc] initWithBuffer:b_ff    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)d_ff_enc rowBytes:(NSUInteger)d_ff_enc * 2 dataType:MPSDataTypeFloat16]];
                MPSMatrix* mQKV    = [[MPSMatrix alloc] initWithBuffer:b_ff    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)(3 * D_enc) rowBytes:(NSUInteger)(3 * D_enc) * 2 dataType:MPSDataTypeFloat16]];
                MPSMatrix* mPW1    = [[MPSMatrix alloc] initWithBuffer:b_ff    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)(2 * D_enc) rowBytes:(NSUInteger)(2 * D_enc) * 2 dataType:MPSDataTypeFloat16]];
                MPSMatrix* mAttnO  = [[MPSMatrix alloc] initWithBuffer:b_attn_out descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)D_enc rowBytes:(NSUInteger)D_enc * 2 dataType:MPSDataTypeFloat16]];
                MPSMatrix* mConvDW = [[MPSMatrix alloc] initWithBuffer:b_conv_dw  descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)D_enc rowBytes:(NSUInteger)D_enc * 2 dataType:MPSDataTypeFloat16]];
                MPSMatrix* mRes    = [[MPSMatrix alloc] initWithBuffer:b_res   descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)D_enc rowBytes:(NSUInteger)D_enc * 4 dataType:MPSDataTypeFloat32]];

                MPSMatrixMultiplication* mmFF1  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)d_ff_enc interiorColumns:(NSUInteger)D_enc alpha:1.0 beta:0.0];
                MPSMatrixMultiplication* mmFF2  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)D_enc interiorColumns:(NSUInteger)d_ff_enc alpha:0.5 beta:1.0];
                MPSMatrixMultiplication* mmQKV  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)(3 * D_enc) interiorColumns:(NSUInteger)D_enc alpha:1.0 beta:0.0];
                MPSMatrixMultiplication* mmPW1  = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)(2 * D_enc) interiorColumns:(NSUInteger)D_enc alpha:1.0 beta:0.0];
                MPSMatrixMultiplication* mmRes1 = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)D_enc interiorColumns:(NSUInteger)D_enc alpha:1.0 beta:1.0];

                MPSMatrix *mPosEmb = nil, *mPosP = nil;
                MPSMatrixMultiplication* mmPosDyn = nil;
                if (!use_pos_cache) {
                    mPosEmb  = [[MPSMatrix alloc] initWithBuffer:b_pos_emb descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Lpos columns:(NSUInteger)D_enc rowBytes:(NSUInteger)D_enc * 2 dataType:MPSDataTypeFloat16]];
                    mPosP    = [[MPSMatrix alloc] initWithBuffer:b_pos_p   descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Lpos columns:(NSUInteger)D_enc rowBytes:(NSUInteger)D_enc * 2 dataType:MPSDataTypeFloat16]];
                    mmPosDyn = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)Lpos resultColumns:(NSUInteger)D_enc interiorColumns:(NSUInteger)D_enc alpha:1.0 beta:0.0];
                }

                bool use_sg_batched_attn  = use_batched_attn && (t3 <= kPrePosMaxT);
                bool use_mps_batched_attn = use_batched_attn && (t3 > kPrePosMaxT);
                int ac_stride = (t3 + 3) & ~3;
                int bd_stride = Lpos;

                MPSMatrix *mQu = nil, *mQv = nil, *mKh = nil, *mVh = nil, *mOh = nil, *mAC = nil, *mBD = nil, *mPhDyn = nil;
                MPSMatrixMultiplication *mmAC = nil, *mmBD = nil, *mmAV = nil;
                if (use_mps_batched_attn) {
                    size_t head_tb = (size_t)t3 * (size_t)Dh_enc * 2;
                    NSUInteger ac_rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)t3 dataType:MPSDataTypeFloat16];
                    NSUInteger bd_rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)Lpos dataType:MPSDataTypeFloat16];
                    ac_stride = (int)(ac_rb / 2);
                    bd_stride = (int)(bd_rb / 2);
                    MPSMatrixDescriptor* dHead = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)Dh_enc matrices:(NSUInteger)H_enc rowBytes:(NSUInteger)Dh_enc * 2 matrixBytes:head_tb dataType:MPSDataTypeFloat16];
                    mQu = [[MPSMatrix alloc] initWithBuffer:b_qu descriptor:dHead];
                    mQv = [[MPSMatrix alloc] initWithBuffer:b_qv descriptor:dHead];
                    mKh = [[MPSMatrix alloc] initWithBuffer:b_kh descriptor:dHead];
                    mVh = [[MPSMatrix alloc] initWithBuffer:b_vh descriptor:dHead];
                    mOh = [[MPSMatrix alloc] initWithBuffer:b_oh descriptor:dHead];
                    mAC = [[MPSMatrix alloc] initWithBuffer:b_ac descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)t3 matrices:(NSUInteger)H_enc rowBytes:ac_rb matrixBytes:(NSUInteger)t3 * ac_rb dataType:MPSDataTypeFloat16]];
                    mBD = [[MPSMatrix alloc] initWithBuffer:b_bd descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)Lpos matrices:(NSUInteger)H_enc rowBytes:bd_rb matrixBytes:(NSUInteger)t3 * bd_rb dataType:MPSDataTypeFloat16]];
                    mPhDyn = [[MPSMatrix alloc] initWithBuffer:b_pos_ph descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)Lpos columns:(NSUInteger)Dh_enc matrices:(NSUInteger)H_enc rowBytes:(NSUInteger)Dh_enc * 2 matrixBytes:(NSUInteger)Lpos * (NSUInteger)Dh_enc * 2 dataType:MPSDataTypeFloat16]];
                    double asc = 1.0 / sqrt((double)Dh_enc);
                    mmAC = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)t3   interiorColumns:(NSUInteger)Dh_enc alpha:asc beta:0.0];
                    mmBD = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)Lpos interiorColumns:(NSUInteger)Dh_enc alpha:asc beta:0.0];
                    mmAV = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO  resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)Dh_enc interiorColumns:(NSUInteger)t3 alpha:1.0 beta:0.0];
                    mmAC.batchSize = (NSUInteger)H_enc;
                    mmBD.batchSize = (NSUInteger)H_enc;
                    mmAV.batchSize = (NSUInteger)H_enc;
                }

                CnAttnParams ap { t3, H_enc, Dh_enc, attn_scale, ac_stride, bd_stride, 1, 0 };
                CnBiasActParams bp_ff  { t3, d_ff_enc };
                CnBiasActParams bp_qkv { t3, 3 * D_enc };
                CnAddBiasLnParams abln_half { t3, D_enc, eps, 0.5f };
                CnAddBiasLnParams abln_one  { t3, D_enc, eps, 1.0f };

                if (fine_commit) {  // 60 Hz UI guard: front end (mel + subsampling) in its own buffer
                    sent_cbs.push_back(cb);
                    [cb commit];
                    cb = [ctx.queue commandBuffer];
                }
                for (int i = 0; i < n_enc; ++i) {
                    const auto& L = enc_L[i];

                    // FFN 1: norm_ff1 (if not fused at end of previous layer)
                    if (i == 0 || (layers_per_commit > 0 && (i % layers_per_commit == 0))) {
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_ln_f16];
                        [enc setBuffer:b_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:L.norm_ff1_w atIndex:1];
                        [enc setBuffer:weights.buf offset:L.norm_ff1_b atIndex:2];
                        [enc setBuffer:b_xnorm offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];
                    }

                    [mmFF1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:L.m_ff1_w1 resultMatrix:mFF];

                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_bias_silu];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff1_b1 atIndex:1];
                    [enc setBytes:&bp_ff length:sizeof(bp_ff) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(d_ff_enc / 4), (NSUInteger)t3, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                    [enc endEncoding];

                    [mmFF2 encodeToCommandBuffer:cb leftMatrix:mFF rightMatrix:L.m_ff1_w2 resultMatrix:mRes];

                    // Fused: b_res += 0.5 * ff1.b2 -> norm_att -> b_xnorm
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_bias_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff1_b2 atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_att_w atIndex:2];
                    [enc setBuffer:weights.buf offset:L.norm_att_b atIndex:3];
                    [enc setBuffer:b_xnorm offset:0 atIndex:4];
                    [enc setBytes:&abln_half length:sizeof(abln_half) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];

                    if (fine_commit) {
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                    }
                    // Self-Attention QKV
                    [mmQKV encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:L.m_attn_qkv resultMatrix:mQKV];

                    if (use_sg_batched_attn) {
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_qkv_prep];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:L.attn_qkv_b atIndex:1];
                        [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                        [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                        [enc setBuffer:b_qu offset:0 atIndex:4];
                        [enc setBuffer:b_qv offset:0 atIndex:5];
                        [enc setBuffer:b_kh offset:0 atIndex:6];
                        [enc setBuffer:b_vh offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc dispatchThreads:MTLSizeMake(dh4, (NSUInteger)t3, (NSUInteger)H_enc)
                       threadsPerThreadgroup:MTLSizeMake(dh4_tg, 4, 1)];

                        CnBatchedGemmParams gp_ac { t3, t3, Dh_enc, H_enc, Dh_enc, Dh_enc, t3, 0, ac_stride, attn_scale };
                        [enc setComputePipelineState:pso_bgemm_nt];
                        [enc setBuffer:b_qu offset:0 atIndex:0];
                        [enc setBuffer:b_kh offset:0 atIndex:1];
                        [enc setBuffer:b_ac offset:0 atIndex:2];
                        [enc setBytes:&gp_ac length:sizeof(gp_ac) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        CnBatchedGemmParams gp_bd { t3, Lpos, Dh_enc, H_enc, Dh_enc, Dh_enc, kPrePosLen, kPrePosMaxT - t3, bd_stride, attn_scale };
                        [enc setBuffer:b_qv offset:0 atIndex:0];
                        [enc setBuffer:b_pos_cache_h offset:(NSUInteger)((size_t)i * pos_layer_bytes) atIndex:1];
                        [enc setBuffer:b_bd offset:0 atIndex:2];
                        [enc setBytes:&gp_bd length:sizeof(gp_bd) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Lpos + 31) / 32), (NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_rel_soft];
                        [enc setBuffer:b_ac offset:0 atIndex:0];
                        [enc setBuffer:b_bd offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, (NSUInteger)H_enc, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        CnBatchedGemmParams gp_av { t3, Dh_enc, t3, H_enc, ac_stride, Dh_enc, t3, 0, D_enc, 1.0f };
                        [enc setComputePipelineState:pso_bgemm_nn];
                        [enc setBuffer:b_ac offset:0 atIndex:0];
                        [enc setBuffer:b_vh offset:0 atIndex:1];
                        [enc setBuffer:b_attn_out offset:0 atIndex:2];
                        [enc setBytes:&gp_av length:sizeof(gp_av) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((Dh_enc + 31) / 32), (NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                    } else if (use_mps_batched_attn) {
                        [mmPosDyn encodeToCommandBuffer:cb leftMatrix:mPosEmb rightMatrix:L.m_attn_pos resultMatrix:mPosP];
                        enc = [cb computeCommandEncoder];
                        CnPosHeadsParams ph_p { Lpos, H_enc, Dh_enc };
                        [enc setComputePipelineState:pso_pos_heads];
                        [enc setBuffer:b_pos_p offset:0 atIndex:0];
                        [enc setBuffer:b_pos_ph offset:0 atIndex:1];
                        [enc setBytes:&ph_p length:sizeof(ph_p) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(dh4, (NSUInteger)Lpos, (NSUInteger)H_enc)
                       threadsPerThreadgroup:MTLSizeMake(dh4_tg, 4, 1)];

                        [enc setComputePipelineState:pso_qkv_prep];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:L.attn_qkv_b atIndex:1];
                        [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                        [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                        [enc setBuffer:b_qu offset:0 atIndex:4];
                        [enc setBuffer:b_qv offset:0 atIndex:5];
                        [enc setBuffer:b_kh offset:0 atIndex:6];
                        [enc setBuffer:b_vh offset:0 atIndex:7];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
                        [enc dispatchThreads:MTLSizeMake(dh4, (NSUInteger)t3, (NSUInteger)H_enc)
                       threadsPerThreadgroup:MTLSizeMake(dh4_tg, 4, 1)];
                        [enc endEncoding];

                        [mmAC encodeToCommandBuffer:cb leftMatrix:mQu rightMatrix:mKh resultMatrix:mAC];
                        [mmBD encodeToCommandBuffer:cb leftMatrix:mQv rightMatrix:mPhDyn resultMatrix:mBD];

                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_rel_soft];
                        [enc setBuffer:b_ac offset:0 atIndex:0];
                        [enc setBuffer:b_bd offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, (NSUInteger)H_enc, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding];

                        [mmAV encodeToCommandBuffer:cb leftMatrix:mAC rightMatrix:mVh resultMatrix:mOh];

                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_heads_flat];
                        [enc setBuffer:b_oh offset:0 atIndex:0];
                        [enc setBuffer:b_attn_out offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(dh4, (NSUInteger)t3, (NSUInteger)H_enc)
                       threadsPerThreadgroup:MTLSizeMake(dh4_tg, 4, 1)];
                        [enc endEncoding];
                    } else {
                        // O(T)-memory FlashAttention-2 (>128 s unchunked)
                        [mmPosDyn encodeToCommandBuffer:cb leftMatrix:mPosEmb rightMatrix:L.m_attn_pos resultMatrix:mPosP];
                        enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_add_bias_f16];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:L.attn_qkv_b atIndex:1];
                        [enc setBytes:&bp_qkv length:sizeof(bp_qkv) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(3 * D_enc / 4), (NSUInteger)t3, 1)
                       threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];

                        [enc setComputePipelineState:pso_flash_attn];
                        [enc setBuffer:b_ff offset:0 atIndex:0];
                        [enc setBuffer:b_pos_p offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:L.attn_u atIndex:2];
                        [enc setBuffer:weights.buf offset:L.attn_v atIndex:3];
                        [enc setBuffer:b_attn_out offset:0 atIndex:4];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((t3 + 31) / 32), (NSUInteger)H_enc, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                    }

                    [mmRes1 encodeToCommandBuffer:cb leftMatrix:mAttnO rightMatrix:L.m_attn_out resultMatrix:mRes];

                    // Fused: b_res += attn.out_b -> norm_conv -> b_xnorm
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_bias_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.attn_out_b atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_conv_w atIndex:2];
                    [enc setBuffer:weights.buf offset:L.norm_conv_b atIndex:3];
                    [enc setBuffer:b_xnorm offset:0 atIndex:4];
                    [enc setBytes:&abln_one length:sizeof(abln_one) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];

                    if (fine_commit) {
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                    }
                    // Convolution Module
                    [mmPW1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:L.m_conv_pw1 resultMatrix:mPW1];

                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_bias_glu];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.conv_pw1_b atIndex:1];
                    [enc setBuffer:b_attn_out offset:0 atIndex:2];
                    [enc setBytes:&dcp length:sizeof(dcp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(D_enc / 4), (NSUInteger)t3, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];

                    [enc setComputePipelineState:pso_dwconv];
                    [enc setBuffer:b_attn_out offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.conv_dw_w atIndex:1];
                    [enc setBuffer:weights.buf offset:L.conv_dw_b atIndex:2];
                    [enc setBuffer:b_conv_dw offset:0 atIndex:3];
                    [enc setBytes:&dcp length:sizeof(dcp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D_enc, (NSUInteger)t3, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                    [enc endEncoding];

                    [mmRes1 encodeToCommandBuffer:cb leftMatrix:mConvDW rightMatrix:L.m_conv_pw2 resultMatrix:mRes];

                    // Fused: b_res += conv.pw2_b -> norm_ff2 -> b_xnorm
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_bias_ln_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.conv_pw2_b atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_ff2_w atIndex:2];
                    [enc setBuffer:weights.buf offset:L.norm_ff2_b atIndex:3];
                    [enc setBuffer:b_xnorm offset:0 atIndex:4];
                    [enc setBytes:&abln_one length:sizeof(abln_one) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];

                    if (fine_commit) {
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                    }
                    // FFN 2
                    [mmFF1 encodeToCommandBuffer:cb leftMatrix:mXnorm rightMatrix:L.m_ff2_w1 resultMatrix:mFF];

                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_bias_silu];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff2_b1 atIndex:1];
                    [enc setBytes:&bp_ff length:sizeof(bp_ff) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(d_ff_enc / 4), (NSUInteger)t3, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
                    [enc endEncoding];

                    [mmFF2 encodeToCommandBuffer:cb leftMatrix:mFF rightMatrix:L.m_ff2_w2 resultMatrix:mRes];

                    // Fused: b_res += 0.5 * ff2.b2 -> norm_out (in-place) + next layer norm_ff1
                    enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_add_bias_ln_inp];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:L.ff2_b2 atIndex:1];
                    [enc setBuffer:weights.buf offset:L.norm_out_w atIndex:2];
                    [enc setBuffer:weights.buf offset:L.norm_out_b atIndex:3];
                    [enc setBytes:&abln_half length:sizeof(abln_half) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    bool split_commit = (layers_per_commit > 0 && ((i + 1) % layers_per_commit == 0) && (i + 1 < n_enc));
                    if (!split_commit && (i + 1 < n_enc)) {
                        const auto& Lnext = enc_L[i + 1];
                        [enc setComputePipelineState:pso_ln_f16];
                        [enc setBuffer:b_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:Lnext.norm_ff1_w atIndex:1];
                        [enc setBuffer:weights.buf offset:Lnext.norm_ff1_b atIndex:2];
                        [enc setBuffer:b_xnorm offset:0 atIndex:3];
                        [enc setBytes:&np length:sizeof(np) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc endEncoding];

                    if (split_commit) {
                        sent_cbs.push_back(cb);
                        [cb commit];
                        cb = [ctx.queue commandBuffer];
                    }
                }
            }

            if (fine_commit) {  // 60 Hz UI guard: last layer apart from the cross-K/V tail
                if (enc && m4.ready) [enc endEncoding];
                enc = nil;
                sent_cbs.push_back(cb);
                [cb commit];
                cb = [ctx.queue commandBuffer];
            }

            // 3. Cast encoder output FP32 -> FP16 (+ optional encoder_decoder_proj)
            if (!m4.ready || !enc) enc = [cb computeCommandEncoder];
            int n_el = t3 * D_enc;
            [enc setComputePipelineState:pso_cast_f16];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:b_enc_f16 offset:0 atIndex:1];
            [enc setBytes:&n_el length:sizeof(n_el) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            id<MTLBuffer> b_enc_for_xkv = b_enc_f16;
            if (has_enc_proj) {
                encode_gemm_f16(enc, b_enc_f16, 0, o_enc_proj_w, o_enc_proj_b, true, b_enc_proj, 0, t3, D_dec, D_enc, 0);
                b_enc_for_xkv = b_enc_proj;
            }
            // 4. Precompute Cross-Attention xK, xV for all decoder layers
            MPSMatrix *mEncForXkv = nil, *mXkvTmp = nil;
            MPSMatrixMultiplication* mmXkv = nil;
            if (!m4.ready) {
                [enc endEncoding];
                mEncForXkv = [[MPSMatrix alloc] initWithBuffer:b_enc_for_xkv
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)D_dec
                                                                    rowBytes:(NSUInteger)D_dec * 2 dataType:MPSDataTypeFloat16]];
                mXkvTmp = [[MPSMatrix alloc] initWithBuffer:b_ff
                    descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)t3 columns:(NSUInteger)(2 * D_dec)
                                                                    rowBytes:(NSUInteger)(2 * D_dec) * 2 dataType:MPSDataTypeFloat16]];
                mmXkv = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                    transposeLeft:NO transposeRight:YES resultRows:(NSUInteger)t3 resultColumns:(NSUInteger)(2 * D_dec)
                    interiorColumns:(NSUInteger)D_dec alpha:1.0 beta:0.0];
            }

            const bool fuse_xkv_bias = m4.ready && !xkv_q8;
            CnXkvSplitParams xsp { t3, D_dec, H_dec, Dh_dec, !fuse_xkv_bias };
            NSUInteger dec_dh4 = (NSUInteger)(Dh_dec / 4);
            NSUInteger dec_dh4_tg = std::min<NSUInteger>(32, dec_dh4);
            for (int l = 0; l < n_dec; ++l) {
                const auto& dlay = dec_L[l];
                if (m4.ready) {
                    if (!enc) enc = [cb computeCommandEncoder];
                    encode_gemm_f16(enc, b_enc_for_xkv, 0, dlay.xa_kv_f16, dlay.xa_kv_b, fuse_xkv_bias,
                                    b_ff, 0, t3, 2 * D_dec, D_dec, tfmetal::M4_EPI_STORE);
                } else {
                    [mmXkv encodeToCommandBuffer:cb leftMatrix:mEncForXkv rightMatrix:dlay.m_xa_kv resultMatrix:mXkvTmp];
                    enc = [cb computeCommandEncoder];
                }
                if (xkv_q8) {
                    [enc setComputePipelineState:pso_xkv_split_q8];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dlay.xa_kv_b atIndex:1];
                    [enc setBuffer:b_xK_q8 offset:(NSUInteger)((size_t)l * xkv_q8_layer_bytes) atIndex:2];
                    [enc setBuffer:b_xK_s8 offset:(NSUInteger)((size_t)l * xkv_s8_layer_bytes) atIndex:3];
                    [enc setBuffer:b_xV_q8 offset:(NSUInteger)((size_t)l * xkv_q8_layer_bytes) atIndex:4];
                    [enc setBuffer:b_xV_s8 offset:(NSUInteger)((size_t)l * xkv_s8_layer_bytes) atIndex:5];
                    [enc setBytes:&xsp length:sizeof(xsp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)t3, (NSUInteger)H_dec, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)Dh_dec, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_xkv_split_f16];
                    [enc setBuffer:b_ff offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:dlay.xa_kv_b atIndex:1];
                    [enc setBuffer:b_xK_f16 offset:(NSUInteger)((size_t)l * xkv_f16_layer_bytes) atIndex:2];
                    [enc setBuffer:b_xV_f16 offset:(NSUInteger)((size_t)l * xkv_f16_layer_bytes) atIndex:3];
                    [enc setBytes:&xsp length:sizeof(xsp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(dec_dh4, (NSUInteger)t3, (NSUInteger)H_dec)
                   threadsPerThreadgroup:MTLSizeMake(dec_dh4_tg, 4, 1)];
                }
                if (!m4.ready) [enc endEncoding];
                if (fine_commit && l + 1 == n_dec / 2) {  // 60 Hz UI guard: cross-K/V in two halves
                    if (m4.ready) [enc endEncoding];
                    enc = nil;
                    sent_cbs.push_back(cb);
                    [cb commit];
                    cb = [ctx.queue commandBuffer];
                }
            }
            if (m4.ready && enc) [enc endEncoding];

            if (out_mel || out_enc) {
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                if (out_mel) {
                    [bl copyFromBuffer:b_mel_norm sourceOffset:0 toBuffer:tmp_mel destinationOffset:0 size:mel_bytes];
                }
                if (out_enc) {
                    [bl copyFromBuffer:b_res sourceOffset:0 toBuffer:tmp_enc destinationOffset:0 size:enc_bytes];
                }
                [bl endEncoding];
            }

            [cb commit];
            tfmetal::wait_until_done(cb);
            if (tfmetal::cb_chain_failed(cb, sent_cbs, gpu_error)) {
                g_last_error = gpu_error;
                return -1;
            }
            if (out_mel) memcpy(out_mel, tmp_mel.contents, mel_bytes);
            if (out_enc) memcpy(out_enc, tmp_enc.contents, enc_bytes);

            last_enc_len = t3;
            last_xkv_q8  = xkv_q8 ? 1 : 0;
            if (out_ms) {
                *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return t3;
        }
    }

    // Dispatch decoder GEMV: qmode 0=FP16, 1=Q8_g32, 2=BF12 (with graceful FP16 fallback)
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
        DecGemvParams gp { N, K, M, is_prefill, epi, D_dec, H_dec, Dh_dec, kMaxDecCtx, b_off };

        if (qmode == 1 && has_dec_q8 && w_q8 != 0) {
            int rows_per_tg = (cap == 1) ? 16 : ((cap == 3 || cap == 5) ? 8 : 4);
            NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
            [enc setComputePipelineState:pso_gemv_q8[cap_idx][hb]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:weights.buf offset:w_q8 atIndex:2];
            [enc setBuffer:weights.buf offset:w_s8 atIndex:3];
            [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:4];
            [enc setBuffer:y_buf offset:y_off atIndex:5];
            [enc setBuffer:sk_buf offset:sk_off atIndex:6];
            [enc setBuffer:sv_buf offset:sv_off atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        if (qmode == 2) {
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
                [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:7];
                [enc setBuffer:y_buf offset:y_off atIndex:8];
                [enc setBuffer:sk_buf offset:sk_off atIndex:9];
                [enc setBuffer:sv_buf offset:sv_off atIndex:10];
                [enc setBytes:&bp length:sizeof(bp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }

        int rows_per_tg = (cap == 1) ? 16 : ((cap == 3 || cap == 5) ? 8 : 4);
        NSUInteger n_tg = (NSUInteger)((N + rows_per_tg - 1) / rows_per_tg);
        [enc setComputePipelineState:pso_gemv_f16[cap_idx][hb]];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:weights.buf offset:w_f16 atIndex:2];
        [enc setBuffer:weights.buf offset:(has_bias ? bias_off : 0) atIndex:3];
        [enc setBuffer:y_buf offset:y_off atIndex:4];
        [enc setBuffer:sk_buf offset:sk_off atIndex:5];
        [enc setBuffer:sv_buf offset:sv_off atIndex:6];
        [enc setBytes:&gp length:sizeof(gp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // 1 full n_dec-layer Pre-LN ReLU Canary Decoder forward pass (prefill M rows OR decode B beams)
    void encode_decoder_forward(
        id<MTLComputeCommandEncoder> enc,
        int M, int is_prefill, int dec_qmode, int xkv_q8, int l_begin = 0, int l_end = -1)
    {
        if (l_end < 0) l_end = n_dec;
        int cap_idx = cap_idx_for(M);
        int cap = cap_val_for(cap_idx);

        // 1. Token + CanaryPositionalEmbedding + embedding_layernorm -> b_dec_res [M, D_dec]
        DecEmbedLnParams ep { D_dec, M, 0, is_prefill, 1, eps };
        if (l_begin == 0) {
        [enc setComputePipelineState:pso_dec_embed_ln];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_prompt offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_dec_embed_f16 atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_pos atIndex:3];
        [enc setBuffer:weights.buf offset:o_dec_emb_ln_w atIndex:4];
        [enc setBuffer:weights.buf offset:o_dec_emb_ln_b atIndex:5];
        [enc setBuffer:b_dec_res offset:0 atIndex:6];
        [enc setBytes:&ep length:sizeof(ep) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        CnDecSelfAttnParams  sap { D_dec, H_dec, Dh_dec, kMaxDecCtx, is_prefill, M, 1.0f / sqrtf((float)Dh_dec) };
        CnDecCrossAttnParams xap { D_dec, H_dec, Dh_dec, last_enc_len, is_prefill, M, xkv_q8, 1.0f / sqrtf((float)Dh_dec) };
        DecNormParams        dnp { D_dec, M, 0, is_prefill, eps };
        CnDecActParams       rap { d_ff_dec, M, is_prefill, 0 };
        int n_bblk = (M + cap - 1) / cap;

        const bool m4_prefill = is_prefill && M > 1 && dec_qmode == 0 &&
            pso_prefill_qkv_split && b_prefill_in && b_prefill_qkv && b_prefill_ff;
        auto prefill_gemm = [&](id<MTLBuffer> input, NSUInteger w, NSUInteger bias,
                                id<MTLBuffer> output, int N, tfmetal::M4Epi epi) {
            if (!m4_prefill) return false;
            int elems = M * D_dec;
            [enc setComputePipelineState:pso_cast_f16];
            [enc setBuffer:input offset:0 atIndex:0];
            [enc setBuffer:b_prefill_in offset:0 atIndex:1];
            [enc setBytes:&elems length:sizeof(elems) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)elems, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return m4.encode(enc, b_prefill_in, 0, weights.buf, w, weights.buf, bias, true,
                             output, 0, M, N, D_dec, epi);
        };

        // 2. Pre-LN ReLU Transformer Decoder Layers [l_begin, l_end)
        for (int l = l_begin; l < l_end; ++l) {
            const auto& lay = dec_L[l];
            NSUInteger sk_off = (NSUInteger)((size_t)l * self_kv_layer_bytes);

            // (a) Pre-LN Self-Attention
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:lay.sa_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:lay.sa_ln_b atIndex:3];
            [enc setBuffer:b_dec_norm offset:0 atIndex:4];
            [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (prefill_gemm(b_dec_norm, lay.sa_qkv_f16, lay.sa_qkv_b,
                             b_prefill_qkv, 3 * D_dec, tfmetal::M4_EPI_FLOAT)) {
                [enc setComputePipelineState:pso_prefill_qkv_split];
                [enc setBuffer:b_prefill_qkv offset:0 atIndex:0];
                [enc setBuffer:b_dec_q offset:0 atIndex:1];
                [enc setBuffer:b_self_K offset:sk_off atIndex:2];
                [enc setBuffer:b_self_V offset:sk_off atIndex:3];
                [enc setBytes:&sap length:sizeof(sap) atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(D_dec / 4), (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                for (int b_off = 0; b_off < M; b_off += cap) {
                    encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                        b_dec_norm, 0, lay.sa_qkv_f16, lay.sa_qkv_q8, lay.sa_qkv_s8, lay.sa_qkv_b,
                        b_dec_q, 0, b_self_K, sk_off, b_self_V, sk_off,
                        3 * D_dec, D_dec, M, is_prefill, 5, b_off);
                }
            }

            [enc setComputePipelineState:pso_dec_self_attn];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            [enc setBuffer:b_self_K offset:sk_off atIndex:2];
            [enc setBuffer:b_self_V offset:sk_off atIndex:3];
            [enc setBuffer:b_dec_attn offset:0 atIndex:4];
            [enc setBytes:&sap length:sizeof(sap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H_dec, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (!prefill_gemm(b_dec_attn, lay.sa_out_f16, lay.sa_out_b,
                              b_dec_res, D_dec, tfmetal::M4_EPI_RESIDUAL)) {
                for (int b_off = 0; b_off < M; b_off += cap) {
                    encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                        b_dec_attn, 0, lay.sa_out_f16, lay.sa_out_q8, lay.sa_out_s8, lay.sa_out_b,
                        b_dec_res, 0, b_self_K, sk_off, b_self_V, sk_off,
                        D_dec, D_dec, M, is_prefill, 1, b_off);
                }
            }

            // (b) Pre-LN Cross-Attention
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:lay.xa_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:lay.xa_ln_b atIndex:3];
            [enc setBuffer:b_dec_norm offset:0 atIndex:4];
            [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (!prefill_gemm(b_dec_norm, lay.xa_q_f16, lay.xa_q_b,
                              b_dec_q, D_dec, tfmetal::M4_EPI_FLOAT)) {
                for (int b_off = 0; b_off < M; b_off += cap) {
                    encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                        b_dec_norm, 0, lay.xa_q_f16, lay.xa_q_q8, lay.xa_q_s8, lay.xa_q_b,
                        b_dec_q, 0, b_self_K, sk_off, b_self_V, sk_off,
                        D_dec, D_dec, M, is_prefill, 0, b_off);
                }
            }

            [enc setComputePipelineState:pso_dec_xattn_split[cap_idx]];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_q offset:0 atIndex:1];
            if (xkv_q8) {
                [enc setBuffer:b_xK_q8 offset:(NSUInteger)((size_t)l * xkv_q8_layer_bytes) atIndex:2];
                [enc setBuffer:b_xK_s8 offset:(NSUInteger)((size_t)l * xkv_s8_layer_bytes) atIndex:3];
                [enc setBuffer:b_xV_q8 offset:(NSUInteger)((size_t)l * xkv_q8_layer_bytes) atIndex:4];
                [enc setBuffer:b_xV_s8 offset:(NSUInteger)((size_t)l * xkv_s8_layer_bytes) atIndex:5];
            } else {
                [enc setBuffer:b_xK_f16 offset:(NSUInteger)((size_t)l * xkv_f16_layer_bytes) atIndex:2];
                [enc setBuffer:b_xK_s8  offset:0 atIndex:3];
                [enc setBuffer:b_xV_f16 offset:(NSUInteger)((size_t)l * xkv_f16_layer_bytes) atIndex:4];
                [enc setBuffer:b_xV_s8  offset:0 atIndex:5];
            }
            [enc setBuffer:b_xattn_part offset:0 atIndex:6];
            [enc setBytes:&xap length:sizeof(xap) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(kXAttnSplit, (NSUInteger)H_dec, (NSUInteger)n_bblk)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_dec_xattn_reduce];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_xattn_part offset:0 atIndex:1];
            [enc setBuffer:b_dec_attn offset:0 atIndex:2];
            [enc setBytes:&xap length:sizeof(xap) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H_dec, (NSUInteger)M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (!prefill_gemm(b_dec_attn, lay.xa_out_f16, lay.xa_out_b,
                              b_dec_res, D_dec, tfmetal::M4_EPI_RESIDUAL)) {
                for (int b_off = 0; b_off < M; b_off += cap) {
                    encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                        b_dec_attn, 0, lay.xa_out_f16, lay.xa_out_q8, lay.xa_out_s8, lay.xa_out_b,
                        b_dec_res, 0, b_self_K, sk_off, b_self_V, sk_off,
                        D_dec, D_dec, M, is_prefill, 1, b_off);
                }
            }

            // (c) Pre-LN ReLU FFN
            [enc setComputePipelineState:pso_dec_norm];
            [enc setBuffer:b_state offset:0 atIndex:0];
            [enc setBuffer:b_dec_res offset:0 atIndex:1];
            [enc setBuffer:weights.buf offset:lay.mlp_ln_w atIndex:2];
            [enc setBuffer:weights.buf offset:lay.mlp_ln_b atIndex:3];
            [enc setBuffer:b_dec_norm offset:0 atIndex:4];
            [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            bool fused_ffn = prefill_gemm(b_dec_norm, lay.fc1_f16, lay.fc1_b,
                                          b_prefill_ff, d_ff_dec, tfmetal::M4_EPI_RELU) &&
                m4.encode(enc, b_prefill_ff, 0, weights.buf, lay.fc2_f16, weights.buf, lay.fc2_b, true,
                          b_dec_res, 0, M, D_dec, d_ff_dec, tfmetal::M4_EPI_RESIDUAL);
            if (!fused_ffn) {
                for (int b_off = 0; b_off < M; b_off += cap) {
                    encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                        b_dec_norm, 0, lay.fc1_f16, lay.fc1_q8, lay.fc1_s8, lay.fc1_b,
                        b_dec_ff, 0, b_self_K, sk_off, b_self_V, sk_off,
                        d_ff_dec, D_dec, M, is_prefill, 0, b_off);
                }

                [enc setComputePipelineState:pso_dec_relu];
                [enc setBuffer:b_state offset:0 atIndex:0];
                [enc setBuffer:b_dec_ff offset:0 atIndex:1];
                [enc setBytes:&rap length:sizeof(rap) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)((M * d_ff_dec) / 4), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                for (int b_off = 0; b_off < M; b_off += cap) {
                    encode_dec_gemv(enc, cap_idx, dec_qmode, true,
                        b_dec_ff, 0, lay.fc2_f16, lay.fc2_q8, lay.fc2_s8, lay.fc2_b,
                        b_dec_res, 0, b_self_K, sk_off, b_self_V, sk_off,
                        D_dec, d_ff_dec, M, is_prefill, 1, b_off);
                }
            }
        }

        // 3. Final Decoder LayerNorm (in-place on b_dec_res)
        if (l_end < n_dec) return;
        [enc setComputePipelineState:pso_dec_norm];
        [enc setBuffer:b_state offset:0 atIndex:0];
        [enc setBuffer:b_dec_res offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:o_dec_norm_w atIndex:2];
        [enc setBuffer:weights.buf offset:o_dec_norm_b atIndex:3];
        [enc setBuffer:b_dec_res offset:0 atIndex:4];
        [enc setBytes:&dnp length:sizeof(dnp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    int decode(
        const int* dec_prompt_ids, int dec_prompt_len,
        int beam_size, float length_penalty, int max_new_tokens,
        int eos_override, int no_repeat_ngram,
        int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
        int* out_tokens, int max_out_tokens,
        float* out_score, float* out_first_logits,
        double* out_ms, int early_stopping)
    {
        @autoreleasepool {
            if (early_stopping < 0 || early_stopping > 2) { g_last_error = "early_stopping must be 0, 1 or 2"; return -1; }
            if (last_enc_len <= 0) {
                g_last_error = "decode called before encode_audio";
                return -1;
            }
            if (!dec_prompt_ids || dec_prompt_len <= 0 || dec_prompt_len > kMaxPrompt) {
                g_last_error = "Invalid dec_prompt_len (must be in [1, 64])";
                return -1;
            }
            if ((dec_qmode == 1 || logits_qmode == 1) && !has_dec_q8) {
                g_last_error = "Q8 decoder requested, but .tfw was packed without Q8 decoder weights";
                return -1;
            }
            int eff_xkv_q8 = xkv_q8 ? 1 : 0;
            if (eff_xkv_q8 != last_xkv_q8) {
                g_last_error = "xkv_q8 flag must match the xkv_q8 mode used during encode_audio";
                return -1;
            }
            for (int i = 0; i < dec_prompt_len; ++i) {
                if (dec_prompt_ids[i] < 0 || dec_prompt_ids[i] >= vocab) {
                    g_last_error = "Prompt token ID out of vocabulary range";
                    return -1;
                }
            }

            auto t0 = std::chrono::steady_clock::now();
            beam_size = std::clamp(beam_size, 1, kMaxBeams);
            int max_ctx_eff = std::min(max_pos, kMaxDecCtx);
            int cap_steps = std::min(std::max(1, max_new_tokens), max_ctx_eff - dec_prompt_len - 1);
            if (cap_steps <= 0) cap_steps = 1;
            int K_batch = (steps_per_batch > 0) ? steps_per_batch : 16;
            int eff_eos = (eos_override >= 0) ? eos_override : eos_id;

            memcpy(b_dec_prompt.contents, dec_prompt_ids, (size_t)dec_prompt_len * sizeof(int));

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
            st->eos_id          = eff_eos;
            st->no_repeat_ngram = no_repeat_ngram;
            st->forced_bos_id   = -1;
            st->ping            = 0;
            st->best_fin_idx    = 0;
            st->beam_score[0]   = 0.0f;
            for (int b = 1; b < kMaxBeams; ++b) st->beam_score[b] = -1e30f;
            for (int i = 0; i < dec_prompt_len; ++i) st->out_tokens[0][0][i] = dec_prompt_ids[i];

            int cap_idx = cap_idx_for(beam_size);
            FilterParams fp { vocab };

            id<MTLBuffer> first_logits_staging = nil;
            if (out_first_logits) {
                first_logits_staging = [ctx.device newBufferWithLength:(size_t)vocab * sizeof(float)
                                                               options:MTLResourceStorageModeShared];
                if (!first_logits_staging) {
                    g_last_error = "No memory for the first logits of Canary";
                    return -1;
                }
            }

            // Batch 0: Prefill prompt + step 0 + up to K_batch - 1 zero-sync decode steps.
            // The prompt prefill runs in command buffers of kPrefillLayersPerCb decoder layers: the
            // 9-row prompt takes two GEMV passes per matrix, and one buffer for all layers held the
            // GPU for ~5 ms on an M3 Pro (60 Hz UI guard budget: 4 ms).
            const int l_mid = n_dec / 2;
            std::vector<id<MTLCommandBuffer>> pre_cbs;
            {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l0 = 0; l0 < n_dec; l0 += kPrefillLayersPerCb) {
                    if (l0 > 0) {
                        [enc endEncoding];
                        [cb commit];
                        pre_cbs.push_back(cb);
                        cb = [ctx.queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                    }
                    encode_decoder_forward(enc, dec_prompt_len, 1, dec_qmode, eff_xkv_q8,
                                           l0, std::min(n_dec, l0 + kPrefillLayersPerCb));
                }

                // proj_out (with bias!) on last prompt token row -> b_logits[0]
                encode_dec_gemv(enc, 0, logits_qmode, true,
                    b_dec_res, (NSUInteger)(dec_prompt_len - 1) * (NSUInteger)D_dec * 4,
                    o_proj_out_f16, o_proj_out_q8, o_proj_out_s8, o_proj_out_b,
                    b_logits, 0, b_self_K, 0, b_self_V, 0,
                    vocab, D_dec, 1, 1, 0, 0);

                if (first_logits_staging) {
                    [enc endEncoding];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_logits sourceOffset:0 toBuffer:first_logits_staging
                       destinationOffset:0 size:(size_t)vocab * sizeof(float)];
                    [blit endEncoding];
                    enc = [cb computeCommandEncoder];
                }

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
                    encode_decoder_forward(enc, beam_size, 0, dec_qmode, eff_xkv_q8);
                    encode_dec_gemv(enc, cap_idx, logits_qmode, true,
                        b_dec_res, 0, o_proj_out_f16, o_proj_out_q8, o_proj_out_s8, o_proj_out_b,
                        b_logits, 0, b_self_K, 0, b_self_V, 0,
                        vocab, D_dec, beam_size, 0, 0, 0);

                    [enc setComputePipelineState:pso_fl_filter_topk];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_logits offset:0 atIndex:1];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:2];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)beam_size, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_fl_beam_commit];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                for (id<MTLCommandBuffer> pre : pre_cbs) {
                    if (tfmetal::cb_failed(pre, g_last_error)) return -1;
                }
                if (tfmetal::cb_failed(cb, g_last_error)) return -1;
            }

            if (first_logits_staging) {
                memcpy(out_first_logits, first_logits_staging.contents, (size_t)vocab * sizeof(float));
            }

            while (!st->done && st->step < cap_steps) {
                const int step_before = st->step;
                int rem = std::min(K_batch, cap_steps - st->step);
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLCommandBuffer> cb_half = nil;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int k = 0; k < rem; ++k) {
                    if (K_batch == 1) {
                        // One step per batch (interactive): split the step at the decoder midpoint
                        // so each command buffer holds the GPU for about half a step (60 Hz UI guard).
                        encode_decoder_forward(enc, beam_size, 0, dec_qmode, eff_xkv_q8, 0, l_mid);
                        [enc endEncoding];
                        [cb commit];
                        cb_half = cb;
                        cb = [ctx.queue commandBuffer];
                        enc = [cb computeCommandEncoder];
                        encode_decoder_forward(enc, beam_size, 0, dec_qmode, eff_xkv_q8, l_mid, n_dec);
                    } else {
                        encode_decoder_forward(enc, beam_size, 0, dec_qmode, eff_xkv_q8);
                    }
                    encode_dec_gemv(enc, cap_idx, logits_qmode, true,
                        b_dec_res, 0, o_proj_out_f16, o_proj_out_q8, o_proj_out_s8, o_proj_out_b,
                        b_logits, 0, b_self_K, 0, b_self_V, 0,
                        vocab, D_dec, beam_size, 0, 0, 0);

                    [enc setComputePipelineState:pso_fl_filter_topk];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_logits offset:0 atIndex:1];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:2];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:3];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)beam_size, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

                    [enc setComputePipelineState:pso_fl_beam_commit];
                    [enc setBuffer:b_state offset:0 atIndex:0];
                    [enc setBuffer:b_cand_lp offset:0 atIndex:1];
                    [enc setBuffer:b_cand_tok offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                tfmetal::wait_until_done(cb);
                if (cb_half && tfmetal::cb_failed(cb_half, g_last_error)) return -1;
                if (tfmetal::cb_failed(cb, g_last_error)) return -1;
                if (!st->done && st->step <= step_before) {
                    g_last_error = "Canary decode made no progress (GPU state not advancing)";
                    return -1;
                }
            }

            const int bidx = std::clamp(st->best_fin_idx, 0, tfmetal::kDecMaxFinHyp - 1);
            int n_out = std::min(st->fin_len[bidx], max_out_tokens);
            if (out_tokens && n_out > 0) {
                memcpy(out_tokens, st->fin_tokens[bidx], (size_t)n_out * sizeof(int));
            }
            if (out_score) *out_score = st->fin_score[bidx];
            if (out_ms) {
                *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return n_out;
        }
    }

    ~CanaryEngine() {
        m4.destroy();
        tfmetal::destroy_bf12_pool(bf12_pool);
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx_dec);
        tfmetal::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

const char* tf_cn_last_error() {
    return g_last_error.c_str();
}

void tf_cn_destroy(void* handle);

void* tf_cn_create(const char* common_msl, const char* canary_msl, const char* dec_msl, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        std::string p_common = tfmetal::resolve_shader_path(common_msl, "tf_metal_common.metal", "canary");
        std::string p_canary = tfmetal::resolve_shader_path(canary_msl, "tf_canary.metal", "canary");
        std::string p_dec    = tfmetal::resolve_shader_path(dec_msl,    "tf_transformer_dec.metal", "canary");
        auto* e = new CanaryEngine();
        if (!e->init(p_common, p_canary, p_dec, tfw_path)) {
            delete e;
            return nullptr;
        }
        return (void*)e;
    }
}

void tf_cn_destroy(void* handle) {
    @autoreleasepool {
        if (handle) delete (CanaryEngine*)handle;
    }
}

const char* tf_cn_device_name(void* handle) {
    return handle ? ((CanaryEngine*)handle)->ctx.device_name.c_str() : "";
}

int tf_cn_get_config(void* handle, int* out_cfg, int max_ints) {
    if (!handle || !out_cfg || max_ints < 16) return -1;
    auto* e = (CanaryEngine*)handle;
    out_cfg[0]  = e->n_mels;
    out_cfg[1]  = e->n_enc;
    out_cfg[2]  = e->D_enc;
    out_cfg[3]  = e->H_enc;
    out_cfg[4]  = e->Dh_enc;
    out_cfg[5]  = e->d_ff_enc;
    out_cfg[6]  = e->n_dec;
    out_cfg[7]  = e->D_dec;
    out_cfg[8]  = e->H_dec;
    out_cfg[9]  = e->Dh_dec;
    out_cfg[10] = e->d_ff_dec;
    out_cfg[11] = e->vocab;
    out_cfg[12] = e->max_pos;
    out_cfg[13] = e->has_enc_proj;
    out_cfg[14] = e->has_dec_q8 ? 1 : 0;
    out_cfg[15] = e->bf12_ready ? 1 : 0;
    return 16;
}

int tf_cn_encode_audio(
    void* handle,
    const float* audio, int n_samples,
    int layers_per_commit, int xkv_q8,
    float* out_mel_opt, int* out_t_mel_opt,
    float* out_enc_opt,
    double* out_ms_opt)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((CanaryEngine*)handle)->encode_audio(
        audio, n_samples, layers_per_commit, xkv_q8,
        out_mel_opt, out_t_mel_opt, out_enc_opt, out_ms_opt);
}

// One contiguous row-major float32 [t_mel, 128] sequence, already normalized.
// Serialise calls per handle, including the following decode with xkv_q8 = 0.
int tf_cn_encode_features(
    void* handle, const float* features, int t_mel, int n_mels,
    int layers_per_commit, double* out_ms_opt)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((CanaryEngine*)handle)->encode_features(
        features, t_mel, n_mels, layers_per_commit, out_ms_opt);
}

// early_stopping of a beam search as Transformers names it: 0 for False, 1 for True, 2 for "never".
int tf_cn_decode(
    void* handle,
    const int* prompt_ids, int prompt_len,
    int beam_size, float length_penalty, int max_new_tokens,
    int eos_override, int no_repeat_ngram,
    int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
    int* out_tokens, int max_out_tokens,
    float* out_score_opt, float* out_first_logits_opt,
    double* out_ms_opt, int early_stopping)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    return ((CanaryEngine*)handle)->decode(
        prompt_ids, prompt_len,
        beam_size, length_penalty, max_new_tokens,
        eos_override, no_repeat_ngram,
        dec_qmode, logits_qmode, xkv_q8, steps_per_batch,
        out_tokens, max_out_tokens,
        out_score_opt, out_first_logits_opt, out_ms_opt, early_stopping);
}

int tf_cn_transcribe(
    void* handle,
    const float* audio, int n_samples,
    const int* prompt_ids, int prompt_len,
    int beam_size, float length_penalty, int max_new_tokens,
    int eos_override, int no_repeat_ngram,
    int layers_per_commit, int dec_qmode, int logits_qmode, int xkv_q8, int steps_per_batch,
    int* out_tokens, int max_out_tokens,
    float* out_score_opt,
    double* out_ms_enc_opt, double* out_ms_dec_opt)
{
    if (!handle) { g_last_error = "null handle"; return -1; }
    auto* e = (CanaryEngine*)handle;
    int t_enc = e->encode_audio(audio, n_samples, layers_per_commit, xkv_q8, nullptr, nullptr, nullptr, out_ms_enc_opt);
    if (t_enc < 0) return -1;
    return e->decode(
        prompt_ids, prompt_len,
        beam_size, length_penalty, max_new_tokens,
        eos_override, no_repeat_ngram,
        dec_qmode, logits_qmode, xkv_q8, steps_per_batch,
        out_tokens, max_out_tokens,
        out_score_opt, nullptr, out_ms_dec_opt, 1);
}

} // extern "C"
