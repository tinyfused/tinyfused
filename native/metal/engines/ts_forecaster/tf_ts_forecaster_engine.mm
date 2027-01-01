// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Apple Silicon Time-Series Forecaster Engine (tf_ts_forecaster_engine.mm)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — Metal + MetalPerformanceShaders + Foundation only.
//
// Supports in one clean bare-Metal engine:
//   - Chronos-Bolt (amazon/chronos-bolt-small): T5 Encoder + 1-Step Non-AR Decoder
//   - PatchTST (ibm-granite/granite-timeseries-patchtst): Folded-BN/LN Channel-Independent Transformer

#import "tf_metal_core.h"
#import "tf_metal_query.h"
#import "tf_metal_relu.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
struct TsForecasterInfo {
    int32_t model_family;       // 0 = chronos_bolt, 1 = patchtst
    int32_t d_model;
    int32_t d_kv;
    int32_t d_ff;
    int32_t num_heads;
    int32_t num_layers;
    int32_t num_decoder_layers;
    int32_t context_length;
    int32_t prediction_length;
    int32_t num_quantiles;
    int32_t num_input_channels;
    int32_t patch_length;
    int32_t patch_stride;
    int32_t use_reg_or_cls;
};
}

namespace {

constexpr int FAMILY_CHRONOS_BOLT = 0;
constexpr int FAMILY_PATCHTST     = 1;

constexpr int EPI_STORE_F16 = 0;
constexpr int EPI_STORE_F32 = 1;
constexpr int EPI_RELU_F16  = 2;
constexpr int EPI_GELU_F16  = 3;
constexpr int EPI_ACCUM_F32 = 4;

struct GemmParams        { int M, N, K; };
struct ElemParams        { int M, N; };
struct RmsNormParams     { int M, D; float eps; };
struct CbPrepParams      { int B, L_ctx, N_patch, P, stride, S_enc, use_reg, has_mask; float norm_eps; };
struct CbSeqAsmParams    { int B, N_patch, S_enc, D, use_reg; float eps; };
struct CbUnscaleParams   { int B, Q, H_model, H_out; };
struct PtPrepParams {
    int B, L, C;
    int P, stride, seq_start, N_patch, S, D;
    int use_cls, pre_norm, norm_type, scaling_mode, has_mask, has_revin_aff;
    float min_scale;
};
struct PtAttnParams    { int BC, S, H, Dh; float scale; };
struct PtNormParams    { int M, D, mode; float eps; };
struct PtPoolParams    { int BC, S, D, pooling_type, use_cls; };
struct PtUnscaleParams { int B, C, H_pred, has_revin_aff; };

struct MpsMmKey {
    int M, N, K, beta_int;
    bool operator==(const MpsMmKey& o) const {
        return M == o.M && N == o.N && K == o.K && beta_int == o.beta_int;
    }
};

struct MpsMmHash {
    size_t operator()(const MpsMmKey& k) const {
        return (((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^
                ((size_t)k.K * 97531u) ^ (size_t)k.beta_int);
    }
};

struct TsForecasterConfig {
    int model_family = FAMILY_CHRONOS_BOLT;
    int d_model = 512;
    int d_kv = 64;
    int d_ff = 2048;
    int num_heads = 8;
    int num_layers = 6;
    int num_decoder_layers = 6;
    float ln_eps = 1e-6f;
    float norm_eps = 1e-5f;
    int context_length = 2048;
    int prediction_length = 64;
    int patch_length = 16;
    int patch_stride = 16;

    // Chronos-Bolt specific
    int use_reg_token = 1;
    int num_quantiles = 9;
    int rel_num_buckets = 32;
    int rel_max_distance = 128;

    // PatchTST specific
    bool patchtst_fp32 = false;
    size_t projection_bytes() const { return patchtst_fp32 ? sizeof(float) : sizeof(uint16_t); }
    int num_input_channels = 7;
    int num_patches = 42;
    int sequence_start = 8;
    int seq_len = 43;
    int use_cls_token = 1;
    int pre_norm = 1;
    int norm_type = 0;      // 0 = folded BatchNorm1d, 1 = LayerNorm
    int scaling_mode = 1;   // 0 = none, 1 = std, 2 = mean
    float minimum_scale = 1e-5f;
    int has_revin_affine = 0;
    int act_type = 0;       // 0 = exact GELU, 1 = ReLU
    int pooling_type = 0;   // 0 = cls, 1 = mean, 2 = max, 3 = flatten
    int has_bias = 1;
};

// Rows that the longest context of a Chronos-Bolt gives its encoder.
int most_patches(const TsForecasterConfig& c) {
    const int padded = (c.context_length + c.patch_length - 1) / c.patch_length * c.patch_length;
    return (padded - c.patch_length) / c.patch_stride + 1 + c.use_reg_token;
}

struct CbEncBlockOffs {
    NSUInteger sa_ln_w = 0, sa_qkv_w = 0, sa_o_w = 0;
    NSUInteger ff_ln_w = 0, ff_wi_w = 0, ff_wo_w = 0;
};

struct CbDecBlockOffs {
    NSUInteger sa_ln_w = 0, sa_v_w = 0, sa_o_w = 0;
    NSUInteger ca_ln_w = 0, ca_q_w = 0, ca_kv_w = 0, ca_o_w = 0;
    NSUInteger ff_ln_w = 0, ff_wi_w = 0, ff_wo_w = 0;
};

struct PtBlockOffs {
    NSUInteger norm1_s = 0, norm1_b = 0;
    NSUInteger qkv_w = 0, qkv_b = 0;
    NSUInteger o_w = 0, o_b = 0;
    NSUInteger norm3_s = 0, norm3_b = 0;
    NSUInteger ff0_w = 0, ff0_b = 0;
    NSUInteger ff3_w = 0, ff3_b = 0;
};

static thread_local std::string g_last_error;

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

static bool parse_tfw_json(
    const std::string& json_path,
    TsForecasterConfig& cfg,
    std::unordered_map<std::string, NSUInteger>& offsets,
    std::string& err_out)
{
    @autoreleasepool {
        NSString* p = [NSString stringWithUTF8String:json_path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:p];
        if (!data) {
            err_out = "Failed to read manifest: " + json_path;
            return false;
        }
        NSError* err = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (![root isKindOfClass:[NSDictionary class]]) {
            err_out = "Invalid JSON in manifest: " + json_path;
            return false;
        }
        NSDictionary* dict = (NSDictionary*)root;
        NSDictionary* c = dict[@"config"];
        NSDictionary* t = dict[@"offsets"];
        if (![t isKindOfClass:[NSDictionary class]]) {
            t = dict[@"tensors"];
        }
        if (![c isKindOfClass:[NSDictionary class]] || ![t isKindOfClass:[NSDictionary class]]) {
            err_out = "Manifest missing config or offsets/tensors table";
            return false;
        }

        auto gi = [&](NSString* k, int def) -> int {
            id v = c[k];
            return (v && [v isKindOfClass:[NSNumber class]]) ? [v intValue] : def;
        };
        auto gf = [&](NSString* k, float def) -> float {
            id v = c[k];
            return (v && [v isKindOfClass:[NSNumber class]]) ? [v floatValue] : def;
        };

        NSString* fam = c[@"model_family"];
        if (![fam isKindOfClass:[NSString class]]) {
            fam = dict[@"model_family"];
        }
        if (![fam isKindOfClass:[NSString class]]) {
            err_out = "Manifest missing model_family";
            return false;
        }
        std::string fam_str([fam UTF8String]);
        if (fam_str == "chronos_bolt") {
            cfg.model_family = FAMILY_CHRONOS_BOLT;
        } else if (fam_str == "patchtst") {
            cfg.model_family = FAMILY_PATCHTST;
            cfg.patchtst_fp32 = t[@"head_w_f32"] != nil;
        } else {
            err_out = "Unsupported ts_forecaster model_family: " + fam_str;
            return false;
        }

        cfg.d_model            = gi(@"d_model", 512);
        cfg.d_kv               = gi(@"d_kv", 64);
        cfg.d_ff               = gi(@"d_ff", 2048);
        cfg.num_heads          = gi(@"num_heads", 8);
        cfg.num_layers         = gi(@"num_layers", 6);
        cfg.num_decoder_layers = gi(@"num_decoder_layers", cfg.model_family == FAMILY_CHRONOS_BOLT ? 6 : 0);
        cfg.ln_eps             = gf(@"ln_eps", 1e-6f);
        cfg.norm_eps           = gf(@"norm_eps", 1e-5f);
        cfg.context_length     = gi(@"context_length", cfg.model_family == FAMILY_CHRONOS_BOLT ? 2048 : 512);
        cfg.prediction_length  = gi(@"prediction_length", cfg.model_family == FAMILY_CHRONOS_BOLT ? 64 : 96);

        if (cfg.model_family == FAMILY_CHRONOS_BOLT) {
            cfg.patch_length       = gi(@"patch_size", gi(@"patch_length", 16));
            cfg.patch_stride       = gi(@"patch_stride", cfg.patch_length);
            cfg.use_reg_token      = gi(@"use_reg_token", 1);
            cfg.num_quantiles      = gi(@"num_quantiles", 9);
            cfg.rel_num_buckets    = gi(@"rel_num_buckets", 32);
            cfg.rel_max_distance   = gi(@"rel_max_distance", 128);
            cfg.num_input_channels = 1;
        } else {
            cfg.patch_length       = gi(@"patch_length", 12);
            cfg.patch_stride       = gi(@"patch_stride", 12);
            cfg.num_input_channels = gi(@"num_input_channels", 7);
            cfg.num_patches        = gi(@"num_patches", 42);
            cfg.sequence_start     = gi(@"sequence_start", 8);
            cfg.seq_len            = gi(@"seq_len", 43);
            cfg.use_cls_token      = gi(@"use_cls_token", 1);
            cfg.pre_norm           = gi(@"pre_norm", 1);
            cfg.norm_type          = gi(@"norm_type", 0);
            cfg.scaling_mode       = gi(@"scaling_mode", 1);
            cfg.minimum_scale      = gf(@"minimum_scale", 1e-5f);
            cfg.has_revin_affine   = gi(@"has_revin_affine", 0);
            cfg.act_type           = gi(@"act_type", 0);
            cfg.pooling_type       = gi(@"pooling_type", 0);
            cfg.has_bias           = gi(@"has_bias", 1);
            cfg.num_quantiles      = 0;
        }

        for (NSString* key in t) {
            id entry = t[key];
            if ([entry isKindOfClass:[NSNumber class]]) {
                offsets[std::string([key UTF8String])] = (NSUInteger)[entry unsignedLongLongValue];
            } else if ([entry isKindOfClass:[NSDictionary class]]) {
                id off_val = ((NSDictionary*)entry)[@"offset"];
                if ([off_val isKindOfClass:[NSNumber class]]) {
                    offsets[std::string([key UTF8String])] = (NSUInteger)[off_val unsignedLongLongValue];
                }
            }
        }
        return true;
    }
}

static inline MPSMatrix* wrap_mps_buf(id<MTLBuffer> buf, NSUInteger offset, int rows, int cols, MPSDataType dt) {
    NSUInteger rb = [MPSMatrixDescriptor rowBytesForColumns:(NSUInteger)cols dataType:dt];
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                   columns:(NSUInteger)cols
                                                                  rowBytes:rb
                                                                  dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:d];
}

struct TsForecasterEngine : tfmetal::Room {
    std::atomic<uint64_t> patchtst_calls{0};
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::ReluLayers relu, relu_out; // Chronos-Bolt's feed-forward layers, those of the encoder first and the block that reads the patches last; the block at the end
    tfmetal::TiledAttention attn;
    tfmetal::FewQueries few;  // Chronos-Bolt's decoder has one query for each series

    ~TsForecasterEngine() { m4.destroy(); }
    tfmetal::MappedWeights weights;
    TsForecasterConfig cfg;
    std::unordered_map<std::string, NSUInteger> offsets;

    mutable std::string missing_key;
    mutable std::string bounds_err;

    // ------------------------------------------------------------------
    // Chronos-Bolt weights & MPSMatrix wrappers
    // ------------------------------------------------------------------
    NSUInteger cb_dec_start_emb = 0, cb_reg_token = 0;
    NSUInteger cb_in_hid_w = 0, cb_in_hid_b = 0, cb_in_out_w = 0, cb_in_res_w = 0, cb_in_comb_b = 0;
    NSUInteger cb_enc_rel_bias = 0, cb_enc_rel_lut = 0;
    NSUInteger cb_enc_final_ln_w = 0, cb_dec_final_ln_w = 0;
    NSUInteger cb_out_hid_w = 0, cb_out_hid_b = 0, cb_out_out_w = 0, cb_out_res_w = 0, cb_out_comb_b = 0;
    std::vector<CbEncBlockOffs> cb_enc;
    std::vector<CbDecBlockOffs> cb_dec;

    MPSMatrix* m_cb_in_hid_w = nil;
    MPSMatrix* m_cb_in_out_w = nil;
    MPSMatrix* m_cb_in_res_w = nil;
    MPSMatrix* m_cb_out_hid_w = nil;
    MPSMatrix* m_cb_out_out_w = nil;
    MPSMatrix* m_cb_out_res_w = nil;
    std::vector<MPSMatrix*> m_cb_enc_qkv, m_cb_enc_o, m_cb_enc_wi, m_cb_enc_wo;
    std::vector<MPSMatrix*> m_cb_dec_v, m_cb_dec_so, m_cb_dec_cq, m_cb_dec_co, m_cb_dec_wi, m_cb_dec_wo;
    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmHash> mps_mm_cache;

    // ------------------------------------------------------------------
    // PatchTST weights
    // ------------------------------------------------------------------
    NSUInteger pt_emb_w = 0, pt_emb_b = 0, pt_cls_tok = 0, pt_pos_enc = 0;
    NSUInteger pt_revin_w = 0, pt_revin_b = 0;
    NSUInteger pt_head_w = 0, pt_head_b = 0;
    std::vector<PtBlockOffs> pt_layers;

    // ------------------------------------------------------------------
    // Compute Pipelines
    // ------------------------------------------------------------------
    // Chronos-Bolt
    id<MTLComputePipelineState> pso_cb_prep = nil;
    id<MTLComputePipelineState> pso_cb_seq_asm = nil;
    id<MTLComputePipelineState> pso_cb_dec_init = nil;
    id<MTLComputePipelineState> pso_res_add_rmsnorm = nil;
    id<MTLComputePipelineState> pso_bias_relu = nil;
    id<MTLComputePipelineState> pso_relu = nil;
    id<MTLComputePipelineState> pso_cb_unscale = nil;
    id<MTLComputePipelineState> pso_gemv_f16 = nil;
    id<MTLComputePipelineState> pso_gemv_relu_f16 = nil;
    id<MTLComputePipelineState> pso_gemv_bias_relu_f16 = nil;
    id<MTLComputePipelineState> pso_gemv_f32 = nil;
    id<MTLComputePipelineState> pso_gemv_accum_f32 = nil;
    id<MTLComputePipelineState> pso_cb_g32x64_f16 = nil;
    id<MTLComputePipelineState> pso_cb_g32x64_relu = nil;
    id<MTLComputePipelineState> pso_cb_g32x64_brelu = nil;
    id<MTLComputePipelineState> pso_cb_g32x64_f32 = nil;
    id<MTLComputePipelineState> pso_cb_g32x64_acc32 = nil;
    id<MTLComputePipelineState> pso_cb_g64x64_f16 = nil;
    id<MTLComputePipelineState> pso_cb_g64x64_relu = nil;
    id<MTLComputePipelineState> pso_cb_g64x64_brelu = nil;
    id<MTLComputePipelineState> pso_cb_g64x64_f32 = nil;
    id<MTLComputePipelineState> pso_cb_g64x64_acc32 = nil;

    // PatchTST
    id<MTLComputePipelineState> pso_pt_prep = nil;
    id<MTLComputePipelineState> pso_pt_attn_hd8_s64 = nil;
    id<MTLComputePipelineState> pso_pt_attn_hd8 = nil;
    id<MTLComputePipelineState> pso_pt_attn_cls_q0 = nil;
    id<MTLComputePipelineState> pso_pt_gather_cls = nil;
    id<MTLComputePipelineState> pso_pt_attn_generic = nil;
    id<MTLComputePipelineState> pso_pt_res_bn = nil;
    id<MTLComputePipelineState> pso_pt_res_ln = nil;
    id<MTLComputePipelineState> pso_pt_pool = nil;
    id<MTLComputePipelineState> pso_pt_unscale = nil;
    id<MTLComputePipelineState> pso_gemm32_f16 = nil;
    id<MTLComputePipelineState> pso_gemm32_act_f16 = nil;
    id<MTLComputePipelineState> pso_gemm32_f32 = nil;
    id<MTLComputePipelineState> pso_gemm64_f16 = nil;
    id<MTLComputePipelineState> pso_gemm64_act_f16 = nil;
    id<MTLComputePipelineState> pso_gemm64x64_f16 = nil;
    id<MTLComputePipelineState> pso_gemm64x64_act_f16 = nil;
    id<MTLComputePipelineState> pso_pt_gemv_f16 = nil;
    id<MTLComputePipelineState> pso_pt_gemv_act_f16 = nil;
    id<MTLComputePipelineState> pso_gemv_bias_f32 = nil;

    // ------------------------------------------------------------------
    // Reusable Shared I/O & Private Scratch Buffers
    // ------------------------------------------------------------------
    size_t cap_in_bytes = 0, cap_mask_bytes = 0, cap_out_bytes = 0;
    id<MTLBuffer> b_in_shared = nil;
    id<MTLBuffer> b_mask_shared = nil;
    id<MTLBuffer> b_out_shared = nil;
    id<MTLBuffer> b_dummy = nil; // small valid private buffer for unused optional bindings

    // Chronos-Bolt scratch
    int cb_cap_B = 0, cb_cap_S = 0, cb_B = 0, cb_S = 0;
    id<MTLBuffer> b_cb_rel = nil;  // [H, 2 * cb_S - 1] what the distance of a key from its query adds to the score
    id<MTLBuffer> b_cb_keys = nil; // for each of cb_B series its first row and how many there are, cb_S
    id<MTLBuffer> b_cb_patches = nil;
    id<MTLBuffer> b_cb_patch_emb = nil;
    id<MTLBuffer> b_cb_attn_mask = nil;
    id<MTLBuffer> b_cb_loc_scale = nil;
    id<MTLBuffer> b_cb_enc_res = nil;
    id<MTLBuffer> b_cb_enc_xnorm = nil;
    id<MTLBuffer> b_cb_enc_qkv = nil;
    id<MTLBuffer> b_cb_enc_attn = nil;
    id<MTLBuffer> b_cb_enc_delta = nil;
    id<MTLBuffer> b_cb_enc_mlp = nil;
    id<MTLBuffer> b_cb_enc_out = nil;
    id<MTLBuffer> b_cb_dec_res = nil;
    id<MTLBuffer> b_cb_dec_xnorm = nil;
    id<MTLBuffer> b_cb_dec_tmp = nil;
    id<MTLBuffer> b_cb_dec_attn = nil;
    id<MTLBuffer> b_cb_dec_delta = nil;
    id<MTLBuffer> b_cb_dec_mlp = nil;
    id<MTLBuffer> b_cb_qraw = nil;

    // PatchTST scratch
    int pt_cap_B = 0;
    id<MTLBuffer> b_pt_loc_scale = nil;
    id<MTLBuffer> b_pt_res = nil;
    id<MTLBuffer> b_pt_cls_res = nil;
    id<MTLBuffer> b_pt_xnorm = nil;
    id<MTLBuffer> b_pt_qkv = nil;
    id<MTLBuffer> b_pt_attn = nil;
    id<MTLBuffer> b_pt_delta = nil;
    id<MTLBuffer> b_pt_mlp = nil;
    id<MTLBuffer> b_pt_pooled = nil;
    id<MTLBuffer> b_pt_head_raw = nil;

    NSUInteger req(const std::string& k, size_t nbytes) const {
        size_t off = tfmetal::tfw_require(offsets, k, missing_key);
        if (!missing_key.empty()) return 0;
        if (!tfmetal::tfw_range_ok(weights, off, nbytes)) {
            if (bounds_err.empty()) {
                bounds_err = "Tensor '" + k + "' exceeds mapped .tfw file size";
            }
            return 0;
        }
        return (NSUInteger)off;
    }

    NSUInteger opt(const std::string& k, size_t nbytes) const {
        auto it = offsets.find(k);
        if (it == offsets.end()) return 0;
        size_t off = (size_t)it->second;
        if (!tfmetal::tfw_range_ok(weights, off, nbytes)) {
            if (bounds_err.empty()) {
                bounds_err = "Optional tensor '" + k + "' exceeds mapped .tfw file size";
            }
            return 0;
        }
        return (NSUInteger)off;
    }

    MPSMatrix* wrap_w(NSUInteger offset, int rows, int cols) {
        return wrap_mps_buf(weights.buf, offset, rows, cols, MPSDataTypeFloat16);
    }

    // After a call that failed, the next one makes its buffers and tables again.
    int failed(int code) {
        cap_in_bytes = cap_mask_bytes = cap_out_bytes = 0;
        cb_cap_B = cb_cap_S = cb_B = cb_S = pt_cap_B = 0;
        drop({ &b_in_shared, &b_mask_shared, &b_out_shared, &b_cb_rel, &b_cb_keys, &b_cb_patches, &b_cb_patch_emb, &b_cb_attn_mask,
               &b_cb_loc_scale, &b_cb_enc_res, &b_cb_enc_xnorm, &b_cb_enc_qkv, &b_cb_enc_attn, &b_cb_enc_delta, &b_cb_enc_mlp,
               &b_cb_enc_out, &b_cb_dec_res, &b_cb_dec_xnorm, &b_cb_dec_tmp, &b_cb_dec_attn, &b_cb_dec_delta, &b_cb_dec_mlp, &b_cb_qraw,
               &b_pt_loc_scale, &b_pt_res, &b_pt_cls_res, &b_pt_xnorm, &b_pt_qkv, &b_pt_attn, &b_pt_delta, &b_pt_mlp, &b_pt_pooled,
               &b_pt_head_raw });
        return code;
    }

    void ensure_shared(id<MTLBuffer> __strong & buf, size_t& cap, size_t bytes) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need > cap) {
            buf = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            cap = need;
        }
    }

    void ensure_cb_workspace(int B, int S_enc) {
        if (B <= cb_cap_B && S_enc <= cb_cap_S) return;
        int nB = std::max(B, cb_cap_B);
        int nS = std::max(S_enc, cb_cap_S);
        size_t nM = (size_t)nB * (size_t)nS;
        int D = cfg.d_model;
        int inner_dim = cfg.num_heads * cfg.d_kv;
        int P = cfg.patch_length;
        int out_dim = cfg.num_quantiles * cfg.prediction_length;

        b_cb_patches   = kept([ctx.device newBufferWithLength:std::max<size_t>(nM * (2 * P) * 2, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_patch_emb = kept([ctx.device newBufferWithLength:std::max<size_t>(nM * D * 4, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_attn_mask = kept([ctx.device newBufferWithLength:std::max<size_t>(nM * 4, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_loc_scale = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * 8, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_enc_res   = kept([ctx.device newBufferWithLength:nM * D * 4 options:MTLResourceStorageModePrivate]);
        b_cb_enc_xnorm = kept([ctx.device newBufferWithLength:nM * D * 2 options:MTLResourceStorageModePrivate]);
        b_cb_enc_qkv   = kept([ctx.device newBufferWithLength:nM * (3 * inner_dim) * 2 options:MTLResourceStorageModePrivate]);
        b_cb_enc_attn  = kept([ctx.device newBufferWithLength:nM * inner_dim * 2 options:MTLResourceStorageModePrivate]);
        b_cb_enc_delta = kept([ctx.device newBufferWithLength:nM * D * 2 options:MTLResourceStorageModePrivate]);
        b_cb_enc_mlp   = kept([ctx.device newBufferWithLength:nM * cfg.d_ff * 2 options:MTLResourceStorageModePrivate]);
        b_cb_enc_out   = kept([ctx.device newBufferWithLength:nM * D * 2 options:MTLResourceStorageModePrivate]);

        b_cb_dec_res   = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * D * 4, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_dec_xnorm = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * D * 2, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_dec_tmp   = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * inner_dim * 2, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_dec_attn  = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * inner_dim * 2, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_dec_delta = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * D * 2, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_dec_mlp   = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * cfg.d_ff * 2, 4096) options:MTLResourceStorageModePrivate]);
        b_cb_qraw      = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * out_dim * 4, 4096) options:MTLResourceStorageModePrivate]);

        cb_cap_B = nB;
        cb_cap_S = nS;
    }

    void ensure_pt_workspace(int B) {
        if (B <= pt_cap_B) return;
        int nB = std::max(B, pt_cap_B);
        size_t nBC = (size_t)nB * (size_t)cfg.num_input_channels;
        size_t nM = nBC * (size_t)cfg.seq_len;
        int D = cfg.d_model;
        int head_in = (cfg.pooling_type == 3) ? (cfg.num_patches * D) : D;

        b_pt_loc_scale = kept([ctx.device newBufferWithLength:std::max<size_t>(nBC * 8, 4096) options:MTLResourceStorageModeShared]);
        b_pt_res       = kept([ctx.device newBufferWithLength:nM * D * 4 options:MTLResourceStorageModePrivate]);
        b_pt_cls_res   = kept([ctx.device newBufferWithLength:std::max<size_t>(nBC * D * 4, 4096) options:MTLResourceStorageModePrivate]);
        b_pt_xnorm     = kept([ctx.device newBufferWithLength:nM * D * cfg.projection_bytes() options:MTLResourceStorageModePrivate]);
        b_pt_qkv       = kept([ctx.device newBufferWithLength:nM * (3 * D) * cfg.projection_bytes() options:MTLResourceStorageModePrivate]);
        b_pt_attn      = kept([ctx.device newBufferWithLength:nM * D * cfg.projection_bytes() options:MTLResourceStorageModePrivate]);
        b_pt_delta     = kept([ctx.device newBufferWithLength:nM * D * cfg.projection_bytes() options:MTLResourceStorageModePrivate]);
        b_pt_mlp       = kept([ctx.device newBufferWithLength:nM * cfg.d_ff * cfg.projection_bytes() options:MTLResourceStorageModePrivate]);
        b_pt_pooled    = kept([ctx.device newBufferWithLength:std::max<size_t>(nBC * head_in * cfg.projection_bytes(), 4096) options:MTLResourceStorageModePrivate]);
        b_pt_head_raw  = kept([ctx.device newBufferWithLength:std::max<size_t>(nBC * cfg.prediction_length * 4, 4096) options:MTLResourceStorageModePrivate]);

        pt_cap_B = nB;
    }

    bool encode_matmul(
        id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> __strong& active,
        id<MTLBuffer> bA, NSUInteger a_off, int M, int K, MPSDataType dtA,
        MPSMatrix* mW, int N,
        id<MTLBuffer> bC, NSUInteger c_off, MPSDataType dtC,
        double alpha = 1.0, double beta = 0.0, bool relu = false)
    {
        if (m4.ready && M >= 4 && dtA == MPSDataTypeFloat16 &&
            mW.rowBytes == (NSUInteger)K * sizeof(uint16_t) &&
            [MPSMatrixDescriptor rowBytesForColumns:K dataType:dtA] == (NSUInteger)K * sizeof(uint16_t) &&
            [MPSMatrixDescriptor rowBytesForColumns:N dataType:dtC] ==
                (NSUInteger)N * (dtC == MPSDataTypeFloat32 ? 4 : 2)) {
            const auto epi = beta == 1.0 ? tfmetal::M4_EPI_RESIDUAL
                           : relu ? tfmetal::M4_EPI_RELU
                           : dtC == MPSDataTypeFloat32 ? tfmetal::M4_EPI_FLOAT : tfmetal::M4_EPI_STORE;
            if (!active) active = [cb computeCommandEncoder];
            if (m4.encode(active, bA, a_off, mW.data, mW.offset, nil, 0, false, bC, c_off,
                          M, N, K, epi, (float)alpha)) return relu;
        }
        [active endEncoding];
        active = nil;
        MPSMatrix* mA = wrap_mps_buf(bA, a_off, M, K, dtA);
        MPSMatrix* mC = wrap_mps_buf(bC, c_off, M, N, dtC);
        MpsMmKey key { M, N, K, (beta > 0.5) ? 1 : 0 };
        MPSMatrixMultiplication* mm = nil;
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) {
            mm = it->second;
        } else {
            mm = [[MPSMatrixMultiplication alloc]
                initWithDevice:ctx.device
                 transposeLeft:NO
                transposeRight:YES
                    resultRows:(NSUInteger)M
                 resultColumns:(NSUInteger)N
               interiorColumns:(NSUInteger)K
                         alpha:alpha
                          beta:beta];
            mps_mm_cache[key] = mm;
        }
        [mm encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mW resultMatrix:mC];
        return false;
    }

    void encode_gemv(
        id<MTLComputeCommandEncoder> enc,
        id<MTLComputePipelineState> pso, tfmetal::M4Epi epi,
        id<MTLBuffer> bX,
        NSUInteger w_off,
        bool has_bias,
        NSUInteger bias_off,
        id<MTLBuffer> bOut,
        int M, int N, int K)
    {
        if (m4.ready && (M >= 4 || K % 128 == 0) && // Metal 4's kernel for a few rows needs whole blocks of channels
            m4.encode(enc, bX, 0, weights.buf, w_off, weights.buf, bias_off, has_bias,
                      bOut, 0, M, N, K, epi)) return;
        GemmParams gp { M, N, K };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:(has_bias ? weights.buf : b_dummy) offset:(has_bias ? bias_off : 0) atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + 3) / 4), (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_gemm_sg(
        id<MTLComputeCommandEncoder> enc,
        id<MTLComputePipelineState> pso, tfmetal::M4Epi epi,
        int bm, int bn,
        id<MTLBuffer> bX,
        NSUInteger w_off,
        bool has_bias,
        NSUInteger bias_off,
        id<MTLBuffer> bOut,
        int M, int N, int K)
    {
        if (m4.ready && M >= 4 &&
            m4.encode(enc, bX, 0, weights.buf, w_off, weights.buf, bias_off, has_bias,
                      bOut, 0, M, N, K, epi)) return;
        GemmParams gp { M, N, K };
        [enc setComputePipelineState:pso];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:(has_bias ? weights.buf : b_dummy) offset:(has_bias ? bias_off : 0) atIndex:2];
        [enc setBuffer:bOut offset:0 atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((N + bn - 1) / bn),
                                              (NSUInteger)((M + bm - 1) / bm), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_res_add_rmsnorm(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bRes,
        id<MTLBuffer> bDelta,
        NSUInteger w_off,
        id<MTLBuffer> bXnorm,
        int M, int D)
    {
        RmsNormParams rp { M, D, cfg.ln_eps };
        [enc setComputePipelineState:pso_res_add_rmsnorm];
        [enc setBuffer:bRes offset:0 atIndex:0];
        [enc setBuffer:bDelta offset:0 atIndex:1];
        [enc setBuffer:weights.buf offset:w_off atIndex:2];
        [enc setBuffer:bXnorm offset:0 atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];
    }

    // What the attentions of B series with S patches need: the table of the relative positions and the rows of each series.
    bool prepare_cb_attention(int B, int S) {
        const int H = cfg.num_heads, wide = 2 * S - 1, far = cfg.rel_max_distance;
        if (!few.reserve(B, H, cfg.d_model)) return false;
        if (S != cb_S) {
            b_cb_rel = [ctx.device newBufferWithLength:(NSUInteger)H * wide * 4 options:MTLResourceStorageModeShared];
            if (!b_cb_rel) { cb_S = 0; return false; }
            const char* file = static_cast<const char*>([weights.buf contents]);
            const uint8_t* bucket = reinterpret_cast<const uint8_t*>(file + cb_enc_rel_lut) + far;
            const float* bias = reinterpret_cast<const float*>(file + cb_enc_rel_bias);
            float* rel = static_cast<float*>([b_cb_rel contents]);
            for (int h = 0; h < H; ++h)
                for (int d = 1 - S; d < S; ++d) rel[h * wide + S - 1 + d] = bias[h * cfg.rel_num_buckets + bucket[std::clamp(d, -far, far)]];
        }
        if (S != cb_S || B > cb_B) {
            b_cb_keys = [ctx.device newBufferWithLength:(NSUInteger)B * 8 options:MTLResourceStorageModeShared];
            if (!b_cb_keys) { cb_S = 0; return false; }
            int* keys = static_cast<int*>([b_cb_keys contents]);
            for (int b = 0; b < B; ++b) { *keys++ = b * S; *keys++ = S; }
            cb_B = B;
        }
        cb_S = S;
        return true;
    }

    // Q, K and V of the encoder's rows lie side by side in b_cb_enc_qkv, b_cb_attn_mask hides rows. T5 does not scale the scores.
    tfmetal::TiledAttnParams cb_self_attention(int B, int S) const {
        auto p = tfmetal::TiledAttnParams::packed(B, S, cfg.num_heads, cfg.d_kv, 1.0f, false);
        p.rel_row = 2 * S - 1; p.rel_zero = S - 1; p.hide_row = S;
        return p;
    }
    void encode_cb_self_attention(id<MTLComputeCommandEncoder> enc, int B, int S) {
        const auto p = cb_self_attention(B, S);
        const NSUInteger part = (NSUInteger)cfg.num_heads * cfg.d_kv * 2;
        tfmetal::TiledAttention::encode(enc, attn.pipeline(ctx, cfg.d_kv, p), cfg.d_kv, p, {b_cb_enc_qkv}, {b_cb_enc_qkv, part}, {b_cb_enc_qkv, 2 * part},
                                        {b_cb_enc_attn}, b_dummy, {b_cb_rel}, {}, {}, {b_cb_attn_mask});
    }

    // From the queries in b_cb_dec_tmp and the encoder's rows to b_cb_dec_attn.
    bool encode_cb_cross_attention(id<MTLComputeCommandEncoder> enc, const CbDecBlockOffs& layer, int B, int S) {
        const tfmetal::QueryParams p { B, cfg.num_heads, cfg.d_kv, cfg.d_model, 1.0f };
        const NSUInteger values = layer.ca_kv_w + (NSUInteger)cfg.num_heads * cfg.d_kv * cfg.d_model * 2;
        return few.encode(enc, p, {b_cb_dec_tmp}, {weights.buf, layer.ca_kv_w}, {weights.buf, values}, {}, {b_cb_enc_out}, {b_cb_keys}, S, {b_cb_attn_mask}, {b_cb_dec_attn});
    }

    // ------------------------------------------------------------------
    // Chronos-Bolt Forward Implementation
    // ------------------------------------------------------------------
    int run_chronos_bolt(
        const float* ctx_ptr,
        const float* mask_ptr,
        int B, int L_ctx_raw, int H_out,
        int layers_per_commit,
        float* out_quantiles,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (cfg.model_family != FAMILY_CHRONOS_BOLT) {
            g_last_error = "Engine was loaded with PatchTST weights, not Chronos-Bolt";
            return -1;
        }
        if (!ctx_ptr || !out_quantiles || B <= 0 || L_ctx_raw <= 0 ||
            H_out <= 0 || H_out > cfg.prediction_length) {
            g_last_error = "Invalid Chronos-Bolt arguments (check B, L_ctx, H_out, pointers)";
            return -1;
        }

        int L_ctx = std::min(L_ctx_raw, cfg.context_length);
        int P = cfg.patch_length;
        int rem = L_ctx % P;
        int pad_left = (rem == 0) ? 0 : (P - rem);
        int N_patch = (L_ctx + pad_left - P) / cfg.patch_stride + 1;
        int S_enc = N_patch + cfg.use_reg_token;

        // Interactive 60 Hz UI guard (lpc == -2): micro-batch large B so each GPU slice stays < 2 ms!
        if (layers_per_commit == -2 && B > 1) {
            int sub_B = std::max(1, 512 / std::max(S_enc, 1));
            if (sub_B < B) {
                int Q = cfg.num_quantiles;
                for (int b0 = 0; b0 < B; b0 += sub_B) {
                    int cb_n = std::min(sub_B, B - b0);
                    const float* c_sub = ctx_ptr + (size_t)b0 * L_ctx_raw;
                    const float* m_sub = mask_ptr ? (mask_ptr + (size_t)b0 * L_ctx_raw) : nullptr;
                    float* o_sub = out_quantiles + (size_t)b0 * Q * H_out;
                    int rc = run_chronos_bolt_chunk(c_sub, m_sub, cb_n, L_ctx_raw, H_out, layers_per_commit, o_sub);
                    if (rc != 0) return rc;
                }
                if (out_ms_total) {
                    *out_ms_total = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_outer).count();
                }
                return 0;
            }
        }

        int rc = run_chronos_bolt_chunk(ctx_ptr, mask_ptr, B, L_ctx_raw, H_out, layers_per_commit, out_quantiles);
        if (rc == 0 && out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_outer).count();
        }
        return rc;
    }

    int run_chronos_bolt_chunk(
        const float* ctx_ptr,
        const float* mask_ptr,
        int B, int L_ctx_raw, int H_out,
        int layers_per_commit,
        float* out_quantiles)
    {
        @autoreleasepool {
            int D = cfg.d_model;
            int inner_dim = cfg.num_heads * cfg.d_kv;
            int P = cfg.patch_length;
            int Q = cfg.num_quantiles;
            int H_model = cfg.prediction_length;
            int out_dim = Q * H_model;
            int in_dim = 2 * P;

            int L_ctx = std::min(L_ctx_raw, cfg.context_length);
            int ctx_tail_off = L_ctx_raw - L_ctx;
            int rem = L_ctx % P;
            int pad_left = (rem == 0) ? 0 : (P - rem);
            int N_patch = (L_ctx + pad_left - P) / cfg.patch_stride + 1;
            int S_enc = N_patch + cfg.use_reg_token;
            int M_p = B * N_patch;
            int M_enc = B * S_enc;

            size_t ctx_bytes = (size_t)B * (size_t)L_ctx * sizeof(float);
            size_t out_bytes = (size_t)B * (size_t)Q * (size_t)H_out * sizeof(float);
            bool has_mask = (mask_ptr != nullptr);
            ensure_shared(b_in_shared, cap_in_bytes, ctx_bytes);
            ensure_shared(b_mask_shared, cap_mask_bytes, has_mask ? ctx_bytes : 4096);
            ensure_cb_workspace(B, S_enc);
            ensure_shared(b_out_shared, cap_out_bytes, out_bytes);
            if (!has_room(g_last_error)) return failed(-1);

            // Copy truncated context (and optional mask) into shared buffers
            float* ctx_dst = (float*)[b_in_shared contents];
            if (ctx_tail_off == 0) {
                std::memcpy(ctx_dst, ctx_ptr, ctx_bytes);
            } else {
                for (int b = 0; b < B; ++b) {
                    std::memcpy(ctx_dst + (size_t)b * L_ctx,
                                ctx_ptr + (size_t)b * L_ctx_raw + ctx_tail_off,
                                (size_t)L_ctx * sizeof(float));
                }
            }

            if (has_mask) {
                float* mdst = (float*)[b_mask_shared contents];
                if (ctx_tail_off == 0) {
                    std::memcpy(mdst, mask_ptr, ctx_bytes);
                } else {
                    for (int b = 0; b < B; ++b) {
                        std::memcpy(mdst + (size_t)b * L_ctx,
                                    mask_ptr + (size_t)b * L_ctx_raw + ctx_tail_off,
                                    (size_t)L_ctx * sizeof(float));
                    }
                }
            }

            bool split_60hz = (layers_per_commit == -2);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLCommandBuffer> prev_cb = nil;
            std::vector<id<MTLCommandBuffer>> sent_cbs;
            id<MTLComputeCommandEncoder> active = nil;
            auto compute = [&]() {
                if (!active) active = [cb computeCommandEncoder];
                return active;
            };
            auto end_compute = [&]() {
                [active endEncoding];
                active = nil;
            };
            auto flush_cb = [&]() {
                end_compute();
                if (split_60hz && prev_cb) {
                    tfmetal::wait_until_done(prev_cb);
                    prev_cb = nil;
                }
                sent_cbs.push_back(cb);
                [cb commit];
                if (split_60hz) prev_cb = cb;
                cb = [ctx.queue commandBuffer];
            };

            const NSUInteger rms_tpg = (NSUInteger)tfmetal::norm_threads(M_enc, D);
            if (!prepare_cb_attention(B, S_enc)) {
                g_last_error = "No memory for the tables of the attention";
                return failed(-1);
            }
            // Everything in one encoder. Where the products need MPS (before Metal 4), only for calls so small that its encoders cost more.
            const bool use_fused_enc = m4.ready || M_enc <= 512;
            bool use_64_enc = (M_enc >= 128);
            int enc_bm = use_64_enc ? 64 : 32;
            id<MTLComputePipelineState> pso_eg_f16   = use_64_enc ? pso_cb_g64x64_f16   : pso_cb_g32x64_f16;
            id<MTLComputePipelineState> pso_eg_relu  = use_64_enc ? pso_cb_g64x64_relu  : pso_cb_g32x64_relu;
            id<MTLComputePipelineState> pso_eg_brelu = use_64_enc ? pso_cb_g64x64_brelu : pso_cb_g32x64_brelu;
            id<MTLComputePipelineState> pso_eg_f32   = use_64_enc ? pso_cb_g64x64_f32   : pso_cb_g32x64_f32;
            id<MTLComputePipelineState> pso_eg_acc32 = use_64_enc ? pso_cb_g64x64_acc32 : pso_cb_g32x64_acc32;

            if (use_fused_enc) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                auto flush_fused = [&]() {
                    [enc endEncoding];
                    flush_cb();
                    enc = [cb computeCommandEncoder];
                };

                // Stage 1: InstanceNorm + Patchify + Input ResidualBlock + SeqAsm
                {
                    CbPrepParams pp { B, L_ctx, N_patch, P, cfg.patch_stride, S_enc,
                                      cfg.use_reg_token, has_mask ? 1 : 0, cfg.norm_eps };
                    [enc setComputePipelineState:pso_cb_prep];
                    [enc setBuffer:b_in_shared offset:0 atIndex:0];
                    [enc setBuffer:b_mask_shared offset:0 atIndex:1];
                    [enc setBuffer:b_cb_patches offset:0 atIndex:2];
                    [enc setBuffer:b_cb_attn_mask offset:0 atIndex:3];
                    [enc setBuffer:b_cb_loc_scale offset:0 atIndex:4];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                encode_gemm_sg(enc, pso_eg_brelu, tfmetal::M4_EPI_RELU, enc_bm, 64, b_cb_patches, cb_in_hid_w, true, cb_in_hid_b,
                               b_cb_enc_mlp, M_p, cfg.d_ff, in_dim);
                encode_gemm_sg(enc, pso_eg_f32, tfmetal::M4_EPI_FLOAT, enc_bm, 64, b_cb_patches, cb_in_res_w, false, 0,
                               b_cb_patch_emb, M_p, D, in_dim);
                if (!relu.encode_second(enc, cfg.num_layers + cfg.num_decoder_layers, b_cb_enc_mlp, M_p, b_cb_patch_emb, true)) {
                    encode_gemm_sg(enc, pso_eg_acc32, tfmetal::M4_EPI_RESIDUAL, enc_bm, 64, b_cb_enc_mlp, cb_in_out_w, false, 0,
                                   b_cb_patch_emb, M_p, D, cfg.d_ff);
                }
                {
                    CbSeqAsmParams sap { B, N_patch, S_enc, D, cfg.use_reg_token, cfg.ln_eps };
                    [enc setComputePipelineState:pso_cb_seq_asm];
                    [enc setBuffer:b_cb_patch_emb offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:cb_in_comb_b atIndex:1];
                    [enc setBuffer:weights.buf offset:cb_reg_token atIndex:2];
                    [enc setBuffer:weights.buf offset:cb_enc[0].sa_ln_w atIndex:3];
                    [enc setBuffer:b_cb_enc_res offset:0 atIndex:4];
                    [enc setBuffer:b_cb_enc_xnorm offset:0 atIndex:5];
                    [enc setBytes:&sap length:sizeof(sap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_enc, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(rms_tpg, 1, 1)];
                }

                // Stage 2: 6L T5 Encoder (ALL in the SAME compute encoder, fused ReLU!)
                for (int l = 0; l < cfg.num_layers; ++l) {
                    const CbEncBlockOffs& bo = cb_enc[l];
                    encode_gemm_sg(enc, pso_eg_f16, tfmetal::M4_EPI_STORE, enc_bm, 64, b_cb_enc_xnorm, bo.sa_qkv_w, false, 0,
                                   b_cb_enc_qkv, M_enc, 3 * inner_dim, D);
                    encode_cb_self_attention(enc, B, S_enc);
                    encode_gemm_sg(enc, pso_eg_f16, tfmetal::M4_EPI_STORE, enc_bm, 64, b_cb_enc_attn, bo.sa_o_w, false, 0,
                                   b_cb_enc_delta, M_enc, D, inner_dim);
                    encode_res_add_rmsnorm(enc, b_cb_enc_res, b_cb_enc_delta, bo.ff_ln_w, b_cb_enc_xnorm, M_enc, D);
                    if (!relu.encode(enc, m4, l, b_cb_enc_xnorm, M_enc, b_cb_enc_mlp, b_cb_enc_delta, false)) {
                        encode_gemm_sg(enc, pso_eg_relu, tfmetal::M4_EPI_RELU, enc_bm, 64, b_cb_enc_xnorm, bo.ff_wi_w, false, 0,
                                       b_cb_enc_mlp, M_enc, cfg.d_ff, D);
                        encode_gemm_sg(enc, pso_eg_f16, tfmetal::M4_EPI_STORE, enc_bm, 64, b_cb_enc_mlp, bo.ff_wo_w, false, 0,
                                       b_cb_enc_delta, M_enc, D, cfg.d_ff);
                    }
                    NSUInteger next_w = (l + 1 < cfg.num_layers) ? cb_enc[l + 1].sa_ln_w : cb_enc_final_ln_w;
                    id<MTLBuffer> next_out = (l + 1 < cfg.num_layers) ? b_cb_enc_xnorm : b_cb_enc_out;
                    encode_res_add_rmsnorm(enc, b_cb_enc_res, b_cb_enc_delta, next_w, next_out, M_enc, D);

                    if ((split_60hz && ((l + 1) % 3 == 0)) ||
                        (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0)) {
                        flush_fused();
                    }
                }

                // Stage 3: 6L 1-Step T5 Decoder (STILL in the SAME compute encoder!)
                {
                    RmsNormParams rp { B, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_cb_dec_init];
                    [enc setBuffer:weights.buf offset:cb_dec_start_emb atIndex:0];
                    [enc setBuffer:weights.buf offset:cb_dec[0].sa_ln_w atIndex:1];
                    [enc setBuffer:b_cb_dec_res offset:0 atIndex:2];
                    [enc setBuffer:b_cb_dec_xnorm offset:0 atIndex:3];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(rms_tpg, 1, 1)];
                }

                bool dec_gemv = (B <= 8);
                for (int l = 0; l < cfg.num_decoder_layers; ++l) {
                    const CbDecBlockOffs& bo = cb_dec[l];

                    if (dec_gemv) {
                        encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_xnorm, bo.sa_v_w, false, 0, b_cb_dec_tmp, B, inner_dim, D);
                        encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_tmp, bo.sa_o_w, false, 0, b_cb_dec_delta, B, D, inner_dim);
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ca_ln_w, b_cb_dec_xnorm, B, D);
                        encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_xnorm, bo.ca_q_w, false, 0, b_cb_dec_tmp, B, inner_dim, D);
                    } else {
                        encode_gemm_sg(enc, pso_cb_g32x64_f16, tfmetal::M4_EPI_STORE, 32, 64, b_cb_dec_xnorm, bo.sa_v_w, false, 0, b_cb_dec_tmp, B, inner_dim, D);
                        encode_gemm_sg(enc, pso_cb_g32x64_f16, tfmetal::M4_EPI_STORE, 32, 64, b_cb_dec_tmp, bo.sa_o_w, false, 0, b_cb_dec_delta, B, D, inner_dim);
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ca_ln_w, b_cb_dec_xnorm, B, D);
                        encode_gemm_sg(enc, pso_cb_g32x64_f16, tfmetal::M4_EPI_STORE, 32, 64, b_cb_dec_xnorm, bo.ca_q_w, false, 0, b_cb_dec_tmp, B, inner_dim, D);
                    }
                    if (!encode_cb_cross_attention(enc, bo, B, S_enc)) return -1;
                    if (dec_gemv) {
                        encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_attn, bo.ca_o_w, false, 0, b_cb_dec_delta, B, D, inner_dim);
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ff_ln_w, b_cb_dec_xnorm, B, D);
                        if (!relu.encode(enc, m4, cfg.num_layers + l, b_cb_dec_xnorm, B, b_cb_dec_mlp, b_cb_dec_delta, false)) {
                            encode_gemv(enc, pso_gemv_relu_f16, tfmetal::M4_EPI_RELU, b_cb_dec_xnorm, bo.ff_wi_w, false, 0, b_cb_dec_mlp, B, cfg.d_ff, D);
                            encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_mlp, bo.ff_wo_w, false, 0, b_cb_dec_delta, B, D, cfg.d_ff);
                        }
                    } else {
                        encode_gemm_sg(enc, pso_cb_g32x64_f16, tfmetal::M4_EPI_STORE, 32, 64, b_cb_dec_attn, bo.ca_o_w, false, 0, b_cb_dec_delta, B, D, inner_dim);
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ff_ln_w, b_cb_dec_xnorm, B, D);
                        if (!relu.encode(enc, m4, cfg.num_layers + l, b_cb_dec_xnorm, B, b_cb_dec_mlp, b_cb_dec_delta, false)) {
                            encode_gemm_sg(enc, pso_cb_g32x64_relu, tfmetal::M4_EPI_RELU, 32, 64, b_cb_dec_xnorm, bo.ff_wi_w, false, 0, b_cb_dec_mlp, B, cfg.d_ff, D);
                            encode_gemm_sg(enc, pso_cb_g32x64_f16, tfmetal::M4_EPI_STORE, 32, 64, b_cb_dec_mlp, bo.ff_wo_w, false, 0, b_cb_dec_delta, B, D, cfg.d_ff);
                        }
                    }
                    NSUInteger next_w = (l + 1 < cfg.num_decoder_layers) ? cb_dec[l + 1].sa_ln_w : cb_dec_final_ln_w;
                    encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, next_w, b_cb_dec_xnorm, B, D);

                    if ((split_60hz && ((l + 1) % 3 == 0) && (l + 1) < cfg.num_decoder_layers) ||
                        (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0 && (l + 1) < cfg.num_decoder_layers)) {
                        flush_fused();
                    }
                }

                // Stage 4: Output ResidualBlock + Unscale (STILL in the SAME compute encoder!)
                if (dec_gemv) {
                    encode_gemv(enc, pso_gemv_bias_relu_f16, tfmetal::M4_EPI_RELU, b_cb_dec_xnorm, cb_out_hid_w, true, cb_out_hid_b,
                                b_cb_dec_mlp, B, cfg.d_ff, D);
                    encode_gemv(enc, pso_gemv_f32, tfmetal::M4_EPI_FLOAT, b_cb_dec_xnorm, cb_out_res_w, false, 0,
                                b_cb_qraw, B, out_dim, D);
                    if (!relu_out.encode_second(enc, 0, b_cb_dec_mlp, B, b_cb_qraw, true)) {
                        encode_gemv(enc, pso_gemv_accum_f32, tfmetal::M4_EPI_RESIDUAL, b_cb_dec_mlp, cb_out_out_w, false, 0,
                                    b_cb_qraw, B, out_dim, cfg.d_ff);
                    }
                } else {
                    encode_gemm_sg(enc, pso_cb_g32x64_brelu, tfmetal::M4_EPI_RELU, 32, 64, b_cb_dec_xnorm, cb_out_hid_w, true, cb_out_hid_b,
                                   b_cb_dec_mlp, B, cfg.d_ff, D);
                    encode_gemm_sg(enc, pso_cb_g32x64_f32, tfmetal::M4_EPI_FLOAT, 32, 64, b_cb_dec_xnorm, cb_out_res_w, false, 0,
                                   b_cb_qraw, B, out_dim, D);
                    if (!relu_out.encode_second(enc, 0, b_cb_dec_mlp, B, b_cb_qraw, true)) {
                        encode_gemm_sg(enc, pso_cb_g32x64_acc32, tfmetal::M4_EPI_RESIDUAL, 32, 64, b_cb_dec_mlp, cb_out_out_w, false, 0,
                                       b_cb_qraw, B, out_dim, cfg.d_ff);
                    }
                }
                {
                    CbUnscaleParams up { B, Q, H_model, H_out };
                    [enc setComputePipelineState:pso_cb_unscale];
                    [enc setBuffer:b_cb_qraw offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:cb_out_comb_b atIndex:1];
                    [enc setBuffer:b_cb_loc_scale offset:0 atIndex:2];
                    [enc setBuffer:b_out_shared offset:0 atIndex:3];
                    [enc setBytes:&up length:sizeof(up) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)H_out, (NSUInteger)Q, (NSUInteger)B)
                   threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(32, H_out),
                                                     (NSUInteger)std::min(8, Q), 1)];
                }
                [enc endEncoding];

                if (split_60hz && prev_cb) {
                    tfmetal::wait_until_done(prev_cb);
                    prev_cb = nil;
                }
                [cb commit];
                tfmetal::wait_until_done(cb);

                if (tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) {
                    return failed(-2);
                }
                std::memcpy(out_quantiles, [b_out_shared contents], out_bytes);
                return 0;
            }

            // -------------------------------------------------------------
            // Large-Batch MPS Path (M_enc > 512)
            // Stage 1: InstanceNorm + Left-Pad Patchify + Input ResidualBlock + SeqAsm
            // -------------------------------------------------------------
            {
                id<MTLComputeCommandEncoder> enc = compute();
                CbPrepParams pp { B, L_ctx, N_patch, P, cfg.patch_stride, S_enc,
                                  cfg.use_reg_token, has_mask ? 1 : 0, cfg.norm_eps };
                [enc setComputePipelineState:pso_cb_prep];
                [enc setBuffer:b_in_shared offset:0 atIndex:0];
                [enc setBuffer:b_mask_shared offset:0 atIndex:1];
                [enc setBuffer:b_cb_patches offset:0 atIndex:2];
                [enc setBuffer:b_cb_attn_mask offset:0 atIndex:3];
                [enc setBuffer:b_cb_loc_scale offset:0 atIndex:4];
                [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (!m4.ready) end_compute();
            }

            // Input ResidualBlock: hid = ReLU(patches @ in_hid_w^T + in_hid_b),
            // patch_emb = patches @ in_res_w^T + hid @ in_out_w^T
            encode_matmul(cb, active, b_cb_patches, 0, M_p, in_dim, MPSDataTypeFloat16,
                          m_cb_in_hid_w, cfg.d_ff, b_cb_enc_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
            {
                id<MTLComputeCommandEncoder> enc = compute();
                ElemParams ep { M_p, cfg.d_ff };
                [enc setComputePipelineState:pso_bias_relu];
                [enc setBuffer:b_cb_enc_mlp offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:cb_in_hid_b atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)M_p, 1)
               threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(64, cfg.d_ff / 4),
                                                 (NSUInteger)std::min(4, M_p), 1)];
                if (!m4.ready) end_compute();
            }
            encode_matmul(cb, active, b_cb_patches, 0, M_p, in_dim, MPSDataTypeFloat16,
                          m_cb_in_res_w, D, b_cb_patch_emb, 0, MPSDataTypeFloat32, 1.0, 0.0);
            encode_matmul(cb, active, b_cb_enc_mlp, 0, M_p, cfg.d_ff, MPSDataTypeFloat16,
                          m_cb_in_out_w, D, b_cb_patch_emb, 0, MPSDataTypeFloat32, 1.0, 1.0);

            // Assemble [patch_emb + in_comb_b, reg_token] -> b_cb_enc_res & L0 SA RMSNorm -> b_cb_enc_xnorm
            {
                id<MTLComputeCommandEncoder> enc = compute();
                CbSeqAsmParams sap { B, N_patch, S_enc, D, cfg.use_reg_token, cfg.ln_eps };
                [enc setComputePipelineState:pso_cb_seq_asm];
                [enc setBuffer:b_cb_patch_emb offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:cb_in_comb_b atIndex:1];
                [enc setBuffer:weights.buf offset:cb_reg_token atIndex:2];
                [enc setBuffer:weights.buf offset:cb_enc[0].sa_ln_w atIndex:3];
                [enc setBuffer:b_cb_enc_res offset:0 atIndex:4];
                [enc setBuffer:b_cb_enc_xnorm offset:0 atIndex:5];
                [enc setBytes:&sap length:sizeof(sap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_enc, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(rms_tpg, 1, 1)];
                if (!m4.ready) end_compute();
            }

            // -------------------------------------------------------------
            // Stage 2: T5 Encoder Blocks (6L, D=512, H=8, Dh=64, scale=1.0, RelPos)
            // -------------------------------------------------------------
            for (int l = 0; l < cfg.num_layers; ++l) {
                const CbEncBlockOffs& bo = cb_enc[l];

                encode_matmul(cb, active, b_cb_enc_xnorm, 0, M_enc, D, MPSDataTypeFloat16,
                              m_cb_enc_qkv[l], 3 * inner_dim, b_cb_enc_qkv, 0, MPSDataTypeFloat16, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    encode_cb_self_attention(enc, B, S_enc);
                    if (!m4.ready) end_compute();
                }
                encode_matmul(cb, active, b_cb_enc_attn, 0, M_enc, inner_dim, MPSDataTypeFloat16,
                              m_cb_enc_o[l], D, b_cb_enc_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    encode_res_add_rmsnorm(enc, b_cb_enc_res, b_cb_enc_delta, bo.ff_ln_w, b_cb_enc_xnorm, M_enc, D);
                    if (!m4.ready) end_compute();
                }
                if (!encode_matmul(cb, active, b_cb_enc_xnorm, 0, M_enc, D, MPSDataTypeFloat16,
                              m_cb_enc_wi[l], cfg.d_ff, b_cb_enc_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0, true)) {
                    id<MTLComputeCommandEncoder> enc = compute();
                    ElemParams ep { M_enc, cfg.d_ff };
                    [enc setComputePipelineState:pso_relu];
                    [enc setBuffer:b_cb_enc_mlp offset:0 atIndex:0];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)M_enc, 1)
                   threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(64, cfg.d_ff / 4),
                                                     (NSUInteger)std::min(4, M_enc), 1)];
                    if (!m4.ready) end_compute();
                }
                encode_matmul(cb, active, b_cb_enc_mlp, 0, M_enc, cfg.d_ff, MPSDataTypeFloat16,
                              m_cb_enc_wo[l], D, b_cb_enc_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    NSUInteger next_w = (l + 1 < cfg.num_layers) ? cb_enc[l + 1].sa_ln_w : cb_enc_final_ln_w;
                    id<MTLBuffer> next_out = (l + 1 < cfg.num_layers) ? b_cb_enc_xnorm : b_cb_enc_out;
                    encode_res_add_rmsnorm(enc, b_cb_enc_res, b_cb_enc_delta, next_w, next_out, M_enc, D);
                    if (!m4.ready) end_compute();
                }

                if ((split_60hz && ((l + 1) % 3 == 0)) ||
                    (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0)) {
                    flush_cb();
                }
            }

            // -------------------------------------------------------------
            // Stage 3: T5 1-Step Non-AR Decoder (6L, T_dec=1!)
            //   For B <= 8, fuse ALL decoder projections via vectorized GEMV in 1 encoder/layer!
            //   For B > 8, use MPSMatrixMultiplication for AMX throughput!
            // -------------------------------------------------------------
            bool use_dec_gemv = (B <= 8);

            // Init decoder residual from shared.weight[decoder_start_token_id] + L0 SA RMSNorm
            {
                id<MTLComputeCommandEncoder> enc = compute();
                RmsNormParams rp { B, D, cfg.ln_eps };
                [enc setComputePipelineState:pso_cb_dec_init];
                [enc setBuffer:weights.buf offset:cb_dec_start_emb atIndex:0];
                [enc setBuffer:weights.buf offset:cb_dec[0].sa_ln_w atIndex:1];
                [enc setBuffer:b_cb_dec_res offset:0 atIndex:2];
                [enc setBuffer:b_cb_dec_xnorm offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(rms_tpg, 1, 1)];
                if (!m4.ready) end_compute();
            }

            for (int l = 0; l < cfg.num_decoder_layers; ++l) {
                const CbDecBlockOffs& bo = cb_dec[l];

                if (use_dec_gemv) {
                    // ONE single compute encoder for ALL of decoder layer l!
                    id<MTLComputeCommandEncoder> enc = compute();

                    // 1. Trivial 1-token Self-Attention = V_proj + O_proj
                    encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_xnorm, bo.sa_v_w, false, 0, b_cb_dec_tmp, B, inner_dim, D);
                    encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_tmp, bo.sa_o_w, false, 0, b_cb_dec_delta, B, D, inner_dim);
                    encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ca_ln_w, b_cb_dec_xnorm, B, D);

                    // 2. Single-token Cross-Attention (Q_proj + CrossAttn + O_proj)
                    encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_xnorm, bo.ca_q_w, false, 0, b_cb_dec_tmp, B, inner_dim, D);
                    if (!encode_cb_cross_attention(enc, bo, B, S_enc)) return -1;
                    encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_attn, bo.ca_o_w, false, 0, b_cb_dec_delta, B, D, inner_dim);
                    encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ff_ln_w, b_cb_dec_xnorm, B, D);

                    // 3. FFN (WI + fused ReLU + WO + fused res add & next RMSNorm)
                    encode_gemv(enc, pso_gemv_relu_f16, tfmetal::M4_EPI_RELU, b_cb_dec_xnorm, bo.ff_wi_w, false, 0, b_cb_dec_mlp, B, cfg.d_ff, D);
                    encode_gemv(enc, pso_gemv_f16, tfmetal::M4_EPI_STORE, b_cb_dec_mlp, bo.ff_wo_w, false, 0, b_cb_dec_delta, B, D, cfg.d_ff);

                    NSUInteger next_w = (l + 1 < cfg.num_decoder_layers) ? cb_dec[l + 1].sa_ln_w : cb_dec_final_ln_w;
                    encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, next_w, b_cb_dec_xnorm, B, D);

                    // If final decoder layer, fuse Output ResidualBlock + Unscale in the SAME encoder!
                    if (l + 1 == cfg.num_decoder_layers) {
                        encode_gemv(enc, pso_gemv_bias_relu_f16, tfmetal::M4_EPI_RELU, b_cb_dec_xnorm, cb_out_hid_w, true, cb_out_hid_b,
                                    b_cb_dec_mlp, B, cfg.d_ff, D);
                        encode_gemv(enc, pso_gemv_f32, tfmetal::M4_EPI_FLOAT, b_cb_dec_xnorm, cb_out_res_w, false, 0,
                                    b_cb_qraw, B, out_dim, D);
                        encode_gemv(enc, pso_gemv_accum_f32, tfmetal::M4_EPI_RESIDUAL, b_cb_dec_mlp, cb_out_out_w, false, 0,
                                    b_cb_qraw, B, out_dim, cfg.d_ff);

                        CbUnscaleParams up { B, Q, H_model, H_out };
                        [enc setComputePipelineState:pso_cb_unscale];
                        [enc setBuffer:b_cb_qraw offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:cb_out_comb_b atIndex:1];
                        [enc setBuffer:b_cb_loc_scale offset:0 atIndex:2];
                        [enc setBuffer:b_out_shared offset:0 atIndex:3];
                        [enc setBytes:&up length:sizeof(up) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)H_out, (NSUInteger)Q, (NSUInteger)B)
                       threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(32, H_out),
                                                         (NSUInteger)std::min(8, Q), 1)];
                    }
                    if (!m4.ready) end_compute();
                } else {
                    // Batched MPS path (B > 8)
                    encode_matmul(cb, active, b_cb_dec_xnorm, 0, B, D, MPSDataTypeFloat16,
                                  m_cb_dec_v[l], inner_dim, b_cb_dec_tmp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    encode_matmul(cb, active, b_cb_dec_tmp, 0, B, inner_dim, MPSDataTypeFloat16,
                                  m_cb_dec_so[l], D, b_cb_dec_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = compute();
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ca_ln_w, b_cb_dec_xnorm, B, D);
                        if (!m4.ready) end_compute();
                    }
                    encode_matmul(cb, active, b_cb_dec_xnorm, 0, B, D, MPSDataTypeFloat16,
                                  m_cb_dec_cq[l], inner_dim, b_cb_dec_tmp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    if (!encode_cb_cross_attention(compute(), bo, B, S_enc)) return -1;
                    if (!m4.ready) end_compute();
                    encode_matmul(cb, active, b_cb_dec_attn, 0, B, inner_dim, MPSDataTypeFloat16,
                                  m_cb_dec_co[l], D, b_cb_dec_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = compute();
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, bo.ff_ln_w, b_cb_dec_xnorm, B, D);
                        if (!m4.ready) end_compute();
                    }
                    if (!encode_matmul(cb, active, b_cb_dec_xnorm, 0, B, D, MPSDataTypeFloat16,
                                  m_cb_dec_wi[l], cfg.d_ff, b_cb_dec_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0, true)) {
                        id<MTLComputeCommandEncoder> enc = compute();
                        ElemParams ep { B, cfg.d_ff };
                        [enc setComputePipelineState:pso_relu];
                        [enc setBuffer:b_cb_dec_mlp offset:0 atIndex:0];
                        [enc setBytes:&ep length:sizeof(ep) atIndex:1];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)B, 1)
                       threadsPerThreadgroup:MTLSizeMake(64, (NSUInteger)std::min(4, B), 1)];
                        if (!m4.ready) end_compute();
                    }
                    encode_matmul(cb, active, b_cb_dec_mlp, 0, B, cfg.d_ff, MPSDataTypeFloat16,
                                  m_cb_dec_wo[l], D, b_cb_dec_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = compute();
                        NSUInteger next_w = (l + 1 < cfg.num_decoder_layers) ? cb_dec[l + 1].sa_ln_w : cb_dec_final_ln_w;
                        encode_res_add_rmsnorm(enc, b_cb_dec_res, b_cb_dec_delta, next_w, b_cb_dec_xnorm, B, D);
                        if (!m4.ready) end_compute();
                    }
                }

                if ((split_60hz && ((l + 1) % 3 == 0)) ||
                    (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0)) {
                    flush_cb();
                }
            }

            // Stage 4 (when !use_dec_gemv): Output ResidualBlock + Unscale
            if (!use_dec_gemv) {
                encode_matmul(cb, active, b_cb_dec_xnorm, 0, B, D, MPSDataTypeFloat16,
                              m_cb_out_hid_w, cfg.d_ff, b_cb_dec_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    ElemParams ep { B, cfg.d_ff };
                    [enc setComputePipelineState:pso_bias_relu];
                    [enc setBuffer:b_cb_dec_mlp offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:cb_out_hid_b atIndex:1];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.d_ff / 4), (NSUInteger)B, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, (NSUInteger)std::min(4, B), 1)];
                    if (!m4.ready) end_compute();
                }
                encode_matmul(cb, active, b_cb_dec_xnorm, 0, B, D, MPSDataTypeFloat16,
                              m_cb_out_res_w, out_dim, b_cb_qraw, 0, MPSDataTypeFloat32, 1.0, 0.0);
                encode_matmul(cb, active, b_cb_dec_mlp, 0, B, cfg.d_ff, MPSDataTypeFloat16,
                              m_cb_out_out_w, out_dim, b_cb_qraw, 0, MPSDataTypeFloat32, 1.0, 1.0);
                {
                    id<MTLComputeCommandEncoder> enc = compute();
                    CbUnscaleParams up { B, Q, H_model, H_out };
                    [enc setComputePipelineState:pso_cb_unscale];
                    [enc setBuffer:b_cb_qraw offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:cb_out_comb_b atIndex:1];
                    [enc setBuffer:b_cb_loc_scale offset:0 atIndex:2];
                    [enc setBuffer:b_out_shared offset:0 atIndex:3];
                    [enc setBytes:&up length:sizeof(up) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)H_out, (NSUInteger)Q, (NSUInteger)B)
                   threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(32, H_out),
                                                     (NSUInteger)std::min(8, Q), 1)];
                    if (!m4.ready) end_compute();
                }
            }

            if (split_60hz && prev_cb) {
                tfmetal::wait_until_done(prev_cb);
                prev_cb = nil;
            }
            end_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);

            if (tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) {
                return failed(-2);
            }
            std::memcpy(out_quantiles, [b_out_shared contents], out_bytes);
            return 0;
        }
    }

    // ------------------------------------------------------------------
    // PatchTST Forward Implementation (Single-Encoder Ultra-Low-Overhead!)
    // ------------------------------------------------------------------
    int run_patchtst(
        const float* past_ptr,
        const float* mask_ptr,
        int B, int L, int C,
        int layers_per_commit,
        float* out_pred,
        float* out_loc,
        float* out_scale,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (cfg.model_family != FAMILY_PATCHTST) {
            g_last_error = "Engine was loaded with Chronos-Bolt weights, not PatchTST";
            return -1;
        }
        if (!past_ptr || !out_pred || B <= 0 || L != cfg.context_length || C != cfg.num_input_channels) {
            g_last_error = "Invalid PatchTST arguments (expected B > 0, L == context_length, C == num_input_channels)";
            return -1;
        }

        // Interactive 60 Hz UI guard (lpc == -2): micro-batch large B so every GPU slice < 2 ms!
        if (layers_per_commit == -2 && B > 1) {
            int sub_B = std::max(1, 112 / std::max(C, 1)); // <= 112 channel-series per commit (~16 for C=7)
            if (sub_B < B) {
                int H_pred = cfg.prediction_length;
                for (int b0 = 0; b0 < B; b0 += sub_B) {
                    int cb_n = std::min(sub_B, B - b0);
                    const float* x_sub = past_ptr + (size_t)b0 * L * C;
                    const float* m_sub = mask_ptr ? (mask_ptr + (size_t)b0 * L * C) : nullptr;
                    float* o_sub = out_pred + (size_t)b0 * H_pred * C;
                    float* loc_sub = out_loc ? (out_loc + (size_t)b0 * C) : nullptr;
                    float* sc_sub = out_scale ? (out_scale + (size_t)b0 * C) : nullptr;
                    int rc = run_patchtst_chunk(x_sub, m_sub, cb_n, layers_per_commit, o_sub, loc_sub, sc_sub);
                    if (rc != 0) return rc;
                }
                if (out_ms_total) {
                    *out_ms_total = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_outer).count();
                }
                return 0;
            }
        }

        int rc = run_patchtst_chunk(past_ptr, mask_ptr, B, layers_per_commit, out_pred, out_loc, out_scale);
        if (rc == 0 && out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_outer).count();
        }
        return rc;
    }

    int run_patchtst_chunk(
        const float* past_ptr,
        const float* mask_ptr,
        int B,
        int layers_per_commit,
        float* out_pred,
        float* out_loc,
        float* out_scale)
    {
        @autoreleasepool {
            int L = cfg.context_length;
            int C = cfg.num_input_channels;
            int D = cfg.d_model;
            int S = cfg.seq_len;
            int H = cfg.num_heads;
            int Dh = cfg.d_kv;
            int H_pred = cfg.prediction_length;
            int BC = B * C;
            int M = BC * S;
            int head_in = (cfg.pooling_type == 3) ? (cfg.num_patches * D) : D;

            size_t in_bytes = (size_t)B * (size_t)L * (size_t)C * sizeof(float);
            ensure_shared(b_in_shared, cap_in_bytes, in_bytes);

            bool has_mask = (mask_ptr != nullptr);
            ensure_shared(b_mask_shared, cap_mask_bytes, has_mask ? in_bytes : 4096);

            ensure_pt_workspace(B);
            size_t out_bytes = (size_t)B * (size_t)H_pred * (size_t)C * sizeof(float);
            ensure_shared(b_out_shared, cap_out_bytes, out_bytes);
            if (!has_room(g_last_error)) return failed(-1);
            std::memcpy([b_in_shared contents], past_ptr, in_bytes);
            if (has_mask) {
                std::memcpy([b_mask_shared contents], mask_ptr, in_bytes);
            }

            bool split_60hz = (layers_per_commit == -2);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLCommandBuffer> prev_cb = nil;
            std::vector<id<MTLCommandBuffer>> sent_cbs;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            auto flush_cb = [&]() {
                if (enc) {
                    [enc endEncoding];
                    enc = nil;
                }
                if (split_60hz && prev_cb) {
                    tfmetal::wait_until_done(prev_cb);
                    prev_cb = nil;
                }
                sent_cbs.push_back(cb);
                [cb commit];
                if (split_60hz) prev_cb = cb;
                cb = [ctx.queue commandBuffer];
                enc = [cb computeCommandEncoder];
            };

            NSUInteger ln_tpg = (D >= 256) ? 128 : 64;
            id<MTLComputePipelineState> pso_g_f16 = pso_gemm32_f16;
            id<MTLComputePipelineState> pso_g_act = pso_gemm32_act_f16;
            const auto act_epi = cfg.act_type == 0 ? tfmetal::M4_EPI_GELU_EXACT : tfmetal::M4_EPI_RELU;
            int bm_sel = 32;
            int bn_sel = 32;
            if (M >= 512 && !cfg.patchtst_fp32) {
                pso_g_f16 = pso_gemm64x64_f16;
                pso_g_act = pso_gemm64x64_act_f16;
                bm_sel = 64;
                bn_sel = 64;
            } else if (M >= 128) {
                pso_g_f16 = pso_gemm64_f16;
                pso_g_act = pso_gemm64_act_f16;
                bm_sel = 32;
                bn_sel = 64;
            }

            // Stage 1: Fused RevIN/StdScaler + Patchify + Linear(P->D) + CLS + PosEnc + L0 Pre-BN
            {
                PtPrepParams pp {
                    B, L, C,
                    cfg.patch_length, cfg.patch_stride, cfg.sequence_start, cfg.num_patches, S, D,
                    cfg.use_cls_token, cfg.pre_norm, cfg.norm_type, cfg.scaling_mode,
                    has_mask ? 1 : 0, cfg.has_revin_affine, cfg.minimum_scale
                };
                [enc setComputePipelineState:pso_pt_prep];
                [enc setBuffer:b_in_shared offset:0 atIndex:0];
                [enc setBuffer:b_mask_shared offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:pt_emb_w atIndex:2];
                [enc setBuffer:weights.buf offset:pt_emb_b atIndex:3];
                [enc setBuffer:weights.buf offset:pt_cls_tok atIndex:4];
                [enc setBuffer:weights.buf offset:pt_pos_enc atIndex:5];
                [enc setBuffer:(cfg.has_revin_affine ? weights.buf : b_dummy) offset:(cfg.has_revin_affine ? pt_revin_w : 0) atIndex:6];
                [enc setBuffer:(cfg.has_revin_affine ? weights.buf : b_dummy) offset:(cfg.has_revin_affine ? pt_revin_b : 0) atIndex:7];
                [enc setBuffer:weights.buf offset:pt_layers[0].norm1_s atIndex:8];
                [enc setBuffer:weights.buf offset:pt_layers[0].norm1_b atIndex:9];
                [enc setBuffer:b_pt_loc_scale offset:0 atIndex:10];
                [enc setBuffer:b_pt_res offset:0 atIndex:11];
                [enc setBuffer:b_pt_xnorm offset:0 atIndex:12];
                [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)BC, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // If Pre-LayerNorm, compute standalone L0 LN -> b_pt_xnorm
            if (cfg.pre_norm != 0 && cfg.norm_type == 1) {
                PtNormParams np { M, D, 3, cfg.norm_eps };
                [enc setComputePipelineState:pso_pt_res_ln];
                [enc setBuffer:b_pt_res offset:0 atIndex:0];
                [enc setBuffer:b_dummy offset:0 atIndex:1];
                [enc setBuffer:weights.buf offset:pt_layers[0].norm1_s atIndex:2];
                [enc setBuffer:weights.buf offset:pt_layers[0].norm1_b atIndex:3];
                [enc setBuffer:b_pt_xnorm offset:0 atIndex:4];
                [enc setBytes:&np length:sizeof(np) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
            }

            // Stage 2: PatchTST Encoder Layers (ALL in the SAME compute encoder!)
            bool use_hd8_s64 = (Dh == 8 && S <= 64);
            bool use_hd8 = (Dh == 8 && S <= 128);
            float attn_scale = 1.0f / std::sqrt((float)Dh);
            NSUInteger d4 = (NSUInteger)(D / 4);
            NSUInteger bn_tpg_x = std::min<NSUInteger>(32, d4);
            NSUInteger bn_tpg_y = std::max<NSUInteger>(1, 128 / std::max<NSUInteger>(1, bn_tpg_x));

            bool hb = (cfg.has_bias != 0);
            bool cls_compacted = false;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const PtBlockOffs& bo = pt_layers[l];
                bool last_cls_opt = (l == cfg.num_layers - 1) && (cfg.pooling_type == 0) && (cfg.use_cls_token != 0) && (Dh <= 64);
                int M_out = last_cls_opt ? BC : M;
                id<MTLBuffer> res_buf = last_cls_opt ? b_pt_cls_res : b_pt_res;
                id<MTLComputePipelineState> pso_o_f16 = (M_out >= 128) ? pso_g_f16 : pso_gemm32_f16;
                id<MTLComputePipelineState> pso_o_act = (M_out >= 128) ? pso_g_act : pso_gemm32_act_f16;
                int bm_o = (M_out >= 128) ? bm_sel : 32;
                int bn_o = (M_out >= 128) ? bn_sel : 32;

                // QKV GEMM (+ bias) -> b_pt_qkv [M, 3*D]
                encode_gemm_sg(enc, pso_g_f16, tfmetal::M4_EPI_STORE, bm_sel, bn_sel, b_pt_xnorm, bo.qkv_w, hb, bo.qkv_b, b_pt_qkv, M, 3 * D, D);

                // Multi-Head Self-Attention
                {
                    PtAttnParams ap { BC, S, H, Dh, attn_scale };
                    if (last_cls_opt) {
                        [enc setComputePipelineState:pso_pt_attn_cls_q0];
                        [enc setBuffer:b_pt_qkv offset:0 atIndex:0];
                        [enc setBuffer:b_pt_attn offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)H, (NSUInteger)BC, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        struct { int BC, S, D; } gp { BC, S, D };
                        [enc setComputePipelineState:pso_pt_gather_cls];
                        [enc setBuffer:b_pt_res offset:0 atIndex:0];
                        [enc setBuffer:b_pt_cls_res offset:0 atIndex:1];
                        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake(d4, (NSUInteger)BC, 1)
                       threadsPerThreadgroup:MTLSizeMake(bn_tpg_x, std::min<NSUInteger>(bn_tpg_y, (NSUInteger)BC), 1)];
                        cls_compacted = true;
                    } else if (use_hd8) {
                        [enc setComputePipelineState:(use_hd8_s64 ? pso_pt_attn_hd8_s64 : pso_pt_attn_hd8)];
                        [enc setBuffer:b_pt_qkv offset:0 atIndex:0];
                        [enc setBuffer:b_pt_attn offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((H + 3) / 4), (NSUInteger)BC, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_pt_attn_generic];
                        [enc setBuffer:b_pt_qkv offset:0 atIndex:0];
                        [enc setBuffer:b_pt_attn offset:0 atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)S, (NSUInteger)H, (NSUInteger)BC)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }

                // O_proj GEMM (+ bias) -> b_pt_delta [M_out, D]
                if (M_out <= 8) {
                    encode_gemv(enc, pso_pt_gemv_f16, tfmetal::M4_EPI_STORE, b_pt_attn, bo.o_w, hb, bo.o_b, b_pt_delta, M_out, D, D);
                } else {
                    encode_gemm_sg(enc, pso_o_f16, tfmetal::M4_EPI_STORE, bm_o, bn_o, b_pt_attn, bo.o_w, hb, bo.o_b, b_pt_delta, M_out, D, D);
                }

                // Residual + Norm between SA and FFN
                //   Pre-Norm: res += delta; xnorm = Norm3(res)
                //   Post-Norm: res = Norm1(res + delta); xnorm = half(res)
                {
                    int nmode = (cfg.pre_norm != 0) ? 0 : 1;
                    NSUInteger ns = (cfg.pre_norm != 0) ? bo.norm3_s : bo.norm1_s;
                    NSUInteger nb = (cfg.pre_norm != 0) ? bo.norm3_b : bo.norm1_b;
                    PtNormParams np { M_out, D, nmode, cfg.norm_eps };
                    if (cfg.norm_type == 0) {
                        [enc setComputePipelineState:pso_pt_res_bn];
                        [enc setBuffer:res_buf offset:0 atIndex:0];
                        [enc setBuffer:b_pt_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:ns atIndex:2];
                        [enc setBuffer:weights.buf offset:nb atIndex:3];
                        [enc setBuffer:b_pt_xnorm offset:0 atIndex:4];
                        [enc setBytes:&np length:sizeof(np) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(d4, (NSUInteger)M_out, 1)
                       threadsPerThreadgroup:MTLSizeMake(bn_tpg_x, std::min<NSUInteger>(bn_tpg_y, (NSUInteger)M_out), 1)];
                    } else {
                        [enc setComputePipelineState:pso_pt_res_ln];
                        [enc setBuffer:res_buf offset:0 atIndex:0];
                        [enc setBuffer:b_pt_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:ns atIndex:2];
                        [enc setBuffer:weights.buf offset:nb atIndex:3];
                        [enc setBuffer:b_pt_xnorm offset:0 atIndex:4];
                        [enc setBytes:&np length:sizeof(np) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_out, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                }

                // FFN: ff.0 (+ bias + exact GELU/ReLU) -> b_pt_mlp [M_out, d_ff]
                if (M_out <= 8) {
                    encode_gemv(enc, pso_pt_gemv_act_f16, act_epi, b_pt_xnorm, bo.ff0_w, hb, bo.ff0_b, b_pt_mlp, M_out, cfg.d_ff, D);
                    encode_gemv(enc, pso_pt_gemv_f16, tfmetal::M4_EPI_STORE, b_pt_mlp, bo.ff3_w, hb, bo.ff3_b, b_pt_delta, M_out, D, cfg.d_ff);
                } else {
                    encode_gemm_sg(enc, pso_o_act, act_epi, bm_o, bn_o, b_pt_xnorm, bo.ff0_w, hb, bo.ff0_b, b_pt_mlp, M_out, cfg.d_ff, D);
                    encode_gemm_sg(enc, pso_o_f16, tfmetal::M4_EPI_STORE, bm_o, bn_o, b_pt_mlp, bo.ff3_w, hb, bo.ff3_b, b_pt_delta, M_out, D, cfg.d_ff);
                }

                // Residual + next Norm
                {
                    bool has_next = (l + 1 < cfg.num_layers);
                    if (cfg.pre_norm != 0 && !has_next) {
                        PtNormParams np { M_out, D, 2, cfg.norm_eps };
                        [enc setComputePipelineState:pso_pt_res_bn];
                        [enc setBuffer:res_buf offset:0 atIndex:0];
                        [enc setBuffer:b_pt_delta offset:0 atIndex:1];
                        [enc setBuffer:b_dummy offset:0 atIndex:2];
                        [enc setBuffer:b_dummy offset:0 atIndex:3];
                        [enc setBuffer:b_pt_xnorm offset:0 atIndex:4];
                        [enc setBytes:&np length:sizeof(np) atIndex:5];
                        [enc dispatchThreads:MTLSizeMake(d4, (NSUInteger)M_out, 1)
                       threadsPerThreadgroup:MTLSizeMake(bn_tpg_x, std::min<NSUInteger>(bn_tpg_y, (NSUInteger)M_out), 1)];
                    } else {
                        int nmode = (cfg.pre_norm != 0) ? 0 : 1;
                        NSUInteger ns = (cfg.pre_norm != 0) ? pt_layers[l + 1].norm1_s : bo.norm3_s;
                        NSUInteger nb = (cfg.pre_norm != 0) ? pt_layers[l + 1].norm1_b : bo.norm3_b;
                        PtNormParams np { M_out, D, nmode, cfg.norm_eps };
                        if (cfg.norm_type == 0) {
                            [enc setComputePipelineState:pso_pt_res_bn];
                            [enc setBuffer:res_buf offset:0 atIndex:0];
                            [enc setBuffer:b_pt_delta offset:0 atIndex:1];
                            [enc setBuffer:weights.buf offset:ns atIndex:2];
                            [enc setBuffer:weights.buf offset:nb atIndex:3];
                            [enc setBuffer:b_pt_xnorm offset:0 atIndex:4];
                            [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreads:MTLSizeMake(d4, (NSUInteger)M_out, 1)
                           threadsPerThreadgroup:MTLSizeMake(bn_tpg_x, std::min<NSUInteger>(bn_tpg_y, (NSUInteger)M_out), 1)];
                        } else {
                            [enc setComputePipelineState:pso_pt_res_ln];
                            [enc setBuffer:res_buf offset:0 atIndex:0];
                            [enc setBuffer:b_pt_delta offset:0 atIndex:1];
                            [enc setBuffer:weights.buf offset:ns atIndex:2];
                            [enc setBuffer:weights.buf offset:nb atIndex:3];
                            [enc setBuffer:b_pt_xnorm offset:0 atIndex:4];
                            [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_out, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                        }
                    }
                }

                if (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0 && (l + 1) < cfg.num_layers) {
                    flush_cb();
                }
            }

            // Stage 3: Pool + Linear Head + Unscale/Transpose (STILL inside the SAME compute encoder!)
            id<MTLBuffer> head_in_buf = b_pt_pooled;
            if (cls_compacted && cfg.patchtst_fp32) {
                head_in_buf = b_pt_cls_res;
            } else {
                PtPoolParams plp { BC, cls_compacted ? 1 : S, D, cfg.pooling_type, cfg.use_cls_token };
                [enc setComputePipelineState:pso_pt_pool];
                [enc setBuffer:(cls_compacted ? b_pt_cls_res : b_pt_res) offset:0 atIndex:0];
                [enc setBuffer:b_pt_pooled offset:0 atIndex:1];
                [enc setBytes:&plp length:sizeof(plp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)head_in, (NSUInteger)BC, 1)
               threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(64, head_in),
                                                 (NSUInteger)std::min(4, BC), 1)];
            }

            if (BC <= 16) {
                encode_gemv(enc, pso_gemv_bias_f32, tfmetal::M4_EPI_FLOAT, head_in_buf, pt_head_w, true, pt_head_b,
                            b_pt_head_raw, BC, H_pred, head_in);
            } else {
                encode_gemm_sg(enc, pso_gemm32_f32, tfmetal::M4_EPI_FLOAT, 32, 32, head_in_buf, pt_head_w, true, pt_head_b,
                               b_pt_head_raw, BC, H_pred, head_in);
            }

            {
                PtUnscaleParams up { B, C, H_pred, cfg.has_revin_affine };
                [enc setComputePipelineState:pso_pt_unscale];
                [enc setBuffer:b_pt_head_raw offset:0 atIndex:0];
                [enc setBuffer:b_pt_loc_scale offset:0 atIndex:1];
                [enc setBuffer:(cfg.has_revin_affine ? weights.buf : b_dummy) offset:(cfg.has_revin_affine ? pt_revin_w : 0) atIndex:2];
                [enc setBuffer:(cfg.has_revin_affine ? weights.buf : b_dummy) offset:(cfg.has_revin_affine ? pt_revin_b : 0) atIndex:3];
                [enc setBuffer:b_out_shared offset:0 atIndex:4];
                [enc setBytes:&up length:sizeof(up) atIndex:5];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)H_pred, (NSUInteger)C, (NSUInteger)B)
               threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(32, H_pred),
                                                 (NSUInteger)std::min(8, C), 1)];
            }

            [enc endEncoding];
            if (split_60hz && prev_cb) {
                tfmetal::wait_until_done(prev_cb);
                prev_cb = nil;
            }
            [cb commit];
            tfmetal::wait_until_done(cb);

            if (tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) {
                return failed(-2);
            }
            std::memcpy(out_pred, [b_out_shared contents], out_bytes);
            if (out_loc && out_scale) {
                const float* ls = static_cast<const float*>([b_pt_loc_scale contents]);
                for (int i = 0; i < BC; ++i) {
                    out_loc[i] = ls[2 * i + 0];
                    out_scale[i] = ls[2 * i + 1];
                }
            }
            return 0;
        }
    }
};

} // namespace

extern "C" {

const char* tf_tsf_last_error() {
    return g_last_error.c_str();
}

void tf_tsf_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = static_cast<TsForecasterEngine*>(handle);
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

void* tf_tsf_create(const char* msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path passed to tf_tsf_create";
            return nullptr;
        }
        std::string p_msl = tfmetal::resolve_shader_path(msl_path, "tf_ts_forecaster.metal", "ts_forecaster");
        std::string msl;
        if (!tfmetal::read_text_file(p_msl, msl, g_last_error)) {
            return nullptr;
        }

        auto* eng = new TsForecasterEngine();
        std::string json_path = std::string(tfw_path) + ".json";
        if (!parse_tfw_json(json_path, eng->cfg, eng->offsets, g_last_error)) {
            delete eng;
            return nullptr;
        }

        const auto& c = eng->cfg;
        if (c.d_model <= 0 || (c.d_model % 4) != 0 || c.d_ff <= 0 || (c.d_ff % 4) != 0 ||
            c.num_heads <= 0 || c.d_kv <= 0 || c.num_layers <= 0 ||
            c.context_length <= 0 || c.prediction_length <= 0) {
            g_last_error = "Invalid ts_forecaster model dimensions in manifest";
            delete eng;
            return nullptr;
        }
        if (c.model_family == FAMILY_CHRONOS_BOLT) {
            if (c.d_kv != 64 || c.d_model % 32 != 0 || c.num_decoder_layers <= 0 || c.num_quantiles <= 0 ||
                c.patch_length <= 0 || c.patch_stride <= 0 ||
                c.rel_num_buckets <= 0 || c.rel_num_buckets > 64 ||
                c.rel_max_distance <= 0 || c.rel_max_distance > 256 || most_patches(c) > tfmetal::FewQueries::kMostKeys) {
                g_last_error = "Unsupported Chronos-Bolt config (requires d_kv==64, d_model%32==0, rel_num_buckets<=64, rel_max_distance<=256, at most 1000 patches with the token of the model)";
                delete eng;
                return nullptr;
            }
        } else {
            if (c.num_input_channels <= 0 || c.patch_length <= 0 || c.patch_length > 128 ||
                c.patch_stride <= 0 || c.num_patches <= 0 || c.seq_len <= 0 ||
                c.d_kv > 128 || c.d_model != c.num_heads * c.d_kv) {
                g_last_error = "Unsupported PatchTST config in manifest";
                delete eng;
                return nullptr;
            }
        }

        if (c.patchtst_fp32) {
            if (msl.find("TF_TSF_PATCHTST_FP32") == std::string::npos) {
                g_last_error = "PatchTST FP32 requires the matching shader";
                delete eng;
                return nullptr;
            }
            msl.insert(0, "#define TF_TSF_PATCHTST_FP32 1\n");
        }
        if (c.model_family == FAMILY_CHRONOS_BOLT &&
            !tfmetal::add_shaders(msl, {"tf_metal_attn.metal", "tf_metal_blocks.metal", "tf_metal_query.metal", "tf_metal_step.metal", "tf_metal_relu.metal"}, g_last_error)) {
            delete eng;
            return nullptr;
        }
        char archive_buf[80];
        snprintf(archive_buf, sizeof(archive_buf), "ts_forecaster_%d_%016llx.metallib",
                 c.model_family, (unsigned long long)fnv1a64(msl));
        if (!tfmetal::init_context(eng->ctx, msl, tfmetal::archive_cache_path(archive_buf))) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
        // The Metal 4 fast path expects half inputs and weights.
        if (!c.patchtst_fp32) eng->m4.init(eng->ctx);
        if (!tfmetal::mmap_weights(eng->ctx, tfw_path, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        eng->b_dummy = eng->kept([eng->ctx.device newBufferWithLength:256 options:MTLResourceStorageModePrivate]);
        if (!eng->has_room(g_last_error)) {
            tf_tsf_destroy(eng);
            return nullptr;
        }

        auto make_gemm_pso = [&](NSString* fn, int epi, bool has_bias) -> id<MTLComputePipelineState> {
            return tfmetal::make_pipeline(eng->ctx, fn, &epi, 1, &has_bias, 1, 1, 0);
        };

        if (c.model_family == FAMILY_CHRONOS_BOLT) {
            eng->pso_cb_prep            = tfmetal::make_pipeline(eng->ctx, @"tsf_cb_instnorm_patch_f16");
            eng->pso_cb_seq_asm         = tfmetal::make_pipeline(eng->ctx, @"tsf_cb_seq_asm_rmsnorm_f16");
            eng->pso_cb_dec_init        = tfmetal::make_pipeline(eng->ctx, @"tsf_cb_dec_init_rmsnorm_f16");
            eng->pso_res_add_rmsnorm    = tfmetal::make_pipeline(eng->ctx, @"tsf_res_add_rmsnorm_f16");
            eng->pso_bias_relu          = tfmetal::make_pipeline(eng->ctx, @"tsf_bias_relu_f16");
            eng->pso_relu               = tfmetal::make_pipeline(eng->ctx, @"tsf_relu_f16");
            eng->pso_cb_unscale         = tfmetal::make_pipeline(eng->ctx, @"tsf_cb_unscale_f32");
            eng->pso_gemv_f16           = make_gemm_pso(@"tsf_gemv_f16", EPI_STORE_F16, false);
            eng->pso_gemv_relu_f16      = make_gemm_pso(@"tsf_gemv_f16", EPI_RELU_F16,  false);
            eng->pso_gemv_bias_relu_f16 = make_gemm_pso(@"tsf_gemv_f16", EPI_RELU_F16,  true);
            eng->pso_gemv_f32           = make_gemm_pso(@"tsf_gemv_f16", EPI_STORE_F32, false);
            eng->pso_gemv_accum_f32     = make_gemm_pso(@"tsf_gemv_f16", EPI_ACCUM_F32, false);
            eng->pso_cb_g32x64_f16      = make_gemm_pso(@"tsf_gemm_32x64_f16", EPI_STORE_F16, false);
            eng->pso_cb_g32x64_relu     = make_gemm_pso(@"tsf_gemm_32x64_f16", EPI_RELU_F16,  false);
            eng->pso_cb_g32x64_brelu    = make_gemm_pso(@"tsf_gemm_32x64_f16", EPI_RELU_F16,  true);
            eng->pso_cb_g32x64_f32      = make_gemm_pso(@"tsf_gemm_32x64_f16", EPI_STORE_F32, false);
            eng->pso_cb_g32x64_acc32    = make_gemm_pso(@"tsf_gemm_32x64_f16", EPI_ACCUM_F32, false);
            eng->pso_cb_g64x64_f16      = make_gemm_pso(@"tsf_gemm_64x64_f16", EPI_STORE_F16, false);
            eng->pso_cb_g64x64_relu     = make_gemm_pso(@"tsf_gemm_64x64_f16", EPI_RELU_F16,  false);
            eng->pso_cb_g64x64_brelu    = make_gemm_pso(@"tsf_gemm_64x64_f16", EPI_RELU_F16,  true);
            eng->pso_cb_g64x64_f32      = make_gemm_pso(@"tsf_gemm_64x64_f16", EPI_STORE_F32, false);
            eng->pso_cb_g64x64_acc32    = make_gemm_pso(@"tsf_gemm_64x64_f16", EPI_ACCUM_F32, false);

            if (!eng->pso_cb_prep || !eng->pso_cb_seq_asm || !eng->pso_cb_dec_init ||
                !eng->pso_res_add_rmsnorm || !eng->attn.pipeline(eng->ctx, c.d_kv, eng->cb_self_attention(1, 2)) ||
                !eng->few.init(eng->ctx, c.d_kv, c.d_model, true, false) || !eng->pso_bias_relu || !eng->pso_relu || !eng->pso_cb_unscale ||
                !eng->pso_gemv_f16 || !eng->pso_gemv_relu_f16 || !eng->pso_gemv_bias_relu_f16 ||
                !eng->pso_gemv_f32 || !eng->pso_gemv_accum_f32 ||
                !eng->pso_cb_g32x64_f16 || !eng->pso_cb_g32x64_relu || !eng->pso_cb_g32x64_brelu ||
                !eng->pso_cb_g32x64_f32 || !eng->pso_cb_g32x64_acc32 ||
                !eng->pso_cb_g64x64_f16 || !eng->pso_cb_g64x64_relu || !eng->pso_cb_g64x64_brelu ||
                !eng->pso_cb_g64x64_f32 || !eng->pso_cb_g64x64_acc32) {
                g_last_error = eng->ctx.last_error;
                tf_tsf_destroy(eng);
                return nullptr;
            }
            tfmetal::save_archive(eng->ctx);

            int D = c.d_model;
            int inner_dim = c.num_heads * c.d_kv;
            int in_dim = 2 * c.patch_length;
            int out_dim = c.num_quantiles * c.prediction_length;

            eng->cb_dec_start_emb  = eng->req("dec_start_emb", (size_t)D * 4);
            eng->cb_reg_token      = eng->req("reg_token", (size_t)D * 4);
            eng->cb_in_hid_w       = eng->req("in_hid_w", (size_t)c.d_ff * in_dim * 2);
            eng->cb_in_hid_b       = eng->req("in_hid_b", (size_t)c.d_ff * 4);
            eng->cb_in_out_w       = eng->req("in_out_w", (size_t)D * c.d_ff * 2);
            eng->cb_in_res_w       = eng->req("in_res_w", (size_t)D * in_dim * 2);
            eng->cb_in_comb_b      = eng->req("in_comb_b", (size_t)D * 4);
            eng->cb_enc_rel_bias   = eng->req("enc_rel_bias", (size_t)c.num_heads * c.rel_num_buckets * 4);
            eng->cb_enc_rel_lut    = eng->req("enc_rel_lut", (size_t)(2 * c.rel_max_distance + 1));
            eng->cb_enc_final_ln_w = eng->req("enc_final_ln_w", (size_t)D * 4);
            eng->cb_dec_final_ln_w = eng->req("dec_final_ln_w", (size_t)D * 4);
            eng->cb_out_hid_w      = eng->req("out_hid_w", (size_t)c.d_ff * D * 2);
            eng->cb_out_hid_b      = eng->req("out_hid_b", (size_t)c.d_ff * 4);
            eng->cb_out_out_w      = eng->req("out_out_w", (size_t)out_dim * c.d_ff * 2);
            eng->cb_out_res_w      = eng->req("out_res_w", (size_t)out_dim * D * 2);
            eng->cb_out_comb_b     = eng->req("out_comb_b", (size_t)out_dim * 4);

            eng->cb_enc.resize((size_t)c.num_layers);
            for (int i = 0; i < c.num_layers; ++i) {
                std::string p = "enc.l" + std::to_string(i) + ".";
                auto& bo = eng->cb_enc[i];
                bo.sa_ln_w  = eng->req(p + "sa_ln_w", (size_t)D * 4);
                bo.sa_qkv_w = eng->req(p + "sa_qkv_w", (size_t)(3 * inner_dim) * D * 2);
                bo.sa_o_w   = eng->req(p + "sa_o_w", (size_t)D * inner_dim * 2);
                bo.ff_ln_w  = eng->req(p + "ff_ln_w", (size_t)D * 4);
                bo.ff_wi_w  = eng->req(p + "ff_wi_w", (size_t)c.d_ff * D * 2);
                bo.ff_wo_w  = eng->req(p + "ff_wo_w", (size_t)D * c.d_ff * 2);
            }

            eng->cb_dec.resize((size_t)c.num_decoder_layers);
            for (int i = 0; i < c.num_decoder_layers; ++i) {
                std::string p = "dec.l" + std::to_string(i) + ".";
                auto& bo = eng->cb_dec[i];
                bo.sa_ln_w = eng->req(p + "sa_ln_w", (size_t)D * 4);
                bo.sa_v_w  = eng->req(p + "sa_v_w", (size_t)inner_dim * D * 2);
                bo.sa_o_w  = eng->req(p + "sa_o_w", (size_t)D * inner_dim * 2);
                bo.ca_ln_w = eng->req(p + "ca_ln_w", (size_t)D * 4);
                bo.ca_q_w  = eng->req(p + "ca_q_w", (size_t)inner_dim * D * 2);
                bo.ca_kv_w = eng->req(p + "ca_kv_w", (size_t)(2 * inner_dim) * D * 2);
                bo.ca_o_w  = eng->req(p + "ca_o_w", (size_t)D * inner_dim * 2);
                bo.ff_ln_w = eng->req(p + "ff_ln_w", (size_t)D * 4);
                bo.ff_wi_w = eng->req(p + "ff_wi_w", (size_t)c.d_ff * D * 2);
                bo.ff_wo_w = eng->req(p + "ff_wo_w", (size_t)D * c.d_ff * 2);
            }

            if (!eng->missing_key.empty() || !eng->bounds_err.empty()) {
                g_last_error = !eng->missing_key.empty()
                    ? ("Missing required .tfw tensor: " + eng->missing_key)
                    : eng->bounds_err;
                tf_tsf_destroy(eng);
                return nullptr;
            }

            eng->m_cb_in_hid_w  = eng->wrap_w(eng->cb_in_hid_w, c.d_ff, in_dim);
            eng->m_cb_in_out_w  = eng->wrap_w(eng->cb_in_out_w, D, c.d_ff);
            eng->m_cb_in_res_w  = eng->wrap_w(eng->cb_in_res_w, D, in_dim);
            eng->m_cb_out_hid_w = eng->wrap_w(eng->cb_out_hid_w, c.d_ff, D);
            eng->m_cb_out_out_w = eng->wrap_w(eng->cb_out_out_w, out_dim, c.d_ff);
            eng->m_cb_out_res_w = eng->wrap_w(eng->cb_out_res_w, out_dim, D);

            eng->m_cb_enc_qkv.resize((size_t)c.num_layers);
            eng->m_cb_enc_o.resize((size_t)c.num_layers);
            eng->m_cb_enc_wi.resize((size_t)c.num_layers);
            eng->m_cb_enc_wo.resize((size_t)c.num_layers);
            for (int i = 0; i < c.num_layers; ++i) {
                const auto& bo = eng->cb_enc[i];
                eng->m_cb_enc_qkv[i] = eng->wrap_w(bo.sa_qkv_w, 3 * inner_dim, D);
                eng->m_cb_enc_o[i]   = eng->wrap_w(bo.sa_o_w, D, inner_dim);
                eng->m_cb_enc_wi[i]  = eng->wrap_w(bo.ff_wi_w, c.d_ff, D);
                eng->m_cb_enc_wo[i]  = eng->wrap_w(bo.ff_wo_w, D, c.d_ff);
            }

            eng->m_cb_dec_v.resize((size_t)c.num_decoder_layers);
            eng->m_cb_dec_so.resize((size_t)c.num_decoder_layers);
            eng->m_cb_dec_cq.resize((size_t)c.num_decoder_layers);
            eng->m_cb_dec_co.resize((size_t)c.num_decoder_layers);
            eng->m_cb_dec_wi.resize((size_t)c.num_decoder_layers);
            eng->m_cb_dec_wo.resize((size_t)c.num_decoder_layers);
            for (int i = 0; i < c.num_decoder_layers; ++i) {
                const auto& bo = eng->cb_dec[i];
                eng->m_cb_dec_v[i]   = eng->wrap_w(bo.sa_v_w, inner_dim, D);
                eng->m_cb_dec_so[i]  = eng->wrap_w(bo.sa_o_w, D, inner_dim);
                eng->m_cb_dec_cq[i]  = eng->wrap_w(bo.ca_q_w, inner_dim, D);
                eng->m_cb_dec_co[i]  = eng->wrap_w(bo.ca_o_w, D, inner_dim);
                eng->m_cb_dec_wi[i]  = eng->wrap_w(bo.ff_wi_w, c.d_ff, D);
                eng->m_cb_dec_wo[i]  = eng->wrap_w(bo.ff_wo_w, D, c.d_ff);
            }
            std::vector<tfmetal::ReluLayers::Layer> ffn; // the decoder has one row for each series
            for (const auto& bo : eng->cb_enc) ffn.push_back({ bo.ff_wi_w, bo.ff_wo_w, false });
            for (const auto& bo : eng->cb_dec) ffn.push_back({ bo.ff_wi_w, bo.ff_wo_w, true });
            ffn.push_back({ 0, eng->cb_in_out_w, false });
            if (eng->missing_key.empty()) {
                eng->relu.init(eng->ctx, eng->weights.buf, ffn, c.d_ff, D);
                eng->relu_out.init(eng->ctx, eng->weights.buf, {{ 0, eng->cb_out_out_w, false }}, c.d_ff, out_dim);
            }
        } else {
            bool hb = (c.has_bias != 0);
            int act_epi = (c.act_type == 0) ? EPI_GELU_F16 : EPI_RELU_F16;
            eng->pso_pt_prep         = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_scale_embed_f16");
            eng->pso_pt_attn_hd8_s64 = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_attn_hd8_s64");
            eng->pso_pt_attn_hd8     = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_attn_hd8");
            eng->pso_pt_attn_cls_q0  = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_attn_cls_q0");
            eng->pso_pt_gather_cls   = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_gather_cls_f32");
            eng->pso_pt_attn_generic = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_attn_generic");
            eng->pso_pt_res_bn       = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_res_bn_f16");
            eng->pso_pt_res_ln       = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_res_ln_f16");
            eng->pso_pt_pool         = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_pool_f16");
            eng->pso_pt_unscale      = tfmetal::make_pipeline(eng->ctx, @"tsf_pt_unscale_transpose_f32");
            eng->pso_gemm32_f16      = make_gemm_pso(@"tsf_gemm_32x32_f16", EPI_STORE_F16, hb);
            eng->pso_gemm32_act_f16  = make_gemm_pso(@"tsf_gemm_32x32_f16", act_epi,       hb);
            eng->pso_gemm32_f32      = make_gemm_pso(@"tsf_gemm_32x32_f16", EPI_STORE_F32, true);
            eng->pso_gemm64_f16      = make_gemm_pso(@"tsf_gemm_32x64_f16", EPI_STORE_F16, hb);
            eng->pso_gemm64_act_f16  = make_gemm_pso(@"tsf_gemm_32x64_f16", act_epi,       hb);
            eng->pso_gemm64x64_f16     = make_gemm_pso(@"tsf_gemm_64x64_f16", EPI_STORE_F16, hb);
            eng->pso_gemm64x64_act_f16 = make_gemm_pso(@"tsf_gemm_64x64_f16", act_epi,       hb);
            eng->pso_pt_gemv_f16       = make_gemm_pso(@"tsf_gemv_f16",       EPI_STORE_F16, hb);
            eng->pso_pt_gemv_act_f16   = make_gemm_pso(@"tsf_gemv_f16",       act_epi,       hb);
            eng->pso_gemv_bias_f32   = make_gemm_pso(@"tsf_gemv_f16",       EPI_STORE_F32, true);

            if (!eng->pso_pt_prep || !eng->pso_pt_attn_hd8_s64 || !eng->pso_pt_attn_hd8 ||
                !eng->pso_pt_attn_cls_q0 || !eng->pso_pt_gather_cls || !eng->pso_pt_attn_generic ||
                !eng->pso_pt_res_bn || !eng->pso_pt_res_ln || !eng->pso_pt_pool || !eng->pso_pt_unscale ||
                !eng->pso_gemm32_f16 || !eng->pso_gemm32_act_f16 || !eng->pso_gemm32_f32 ||
                !eng->pso_gemm64_f16 || !eng->pso_gemm64_act_f16 ||
                !eng->pso_gemm64x64_f16 || !eng->pso_gemm64x64_act_f16 ||
                !eng->pso_pt_gemv_f16 || !eng->pso_pt_gemv_act_f16 || !eng->pso_gemv_bias_f32) {
                g_last_error = eng->ctx.last_error;
                tf_tsf_destroy(eng);
                return nullptr;
            }
            tfmetal::save_archive(eng->ctx);

            int D = c.d_model;
            int head_in = (c.pooling_type == 3) ? (c.num_patches * D) : D;

            eng->pt_emb_w   = eng->req("emb_w", (size_t)D * c.patch_length * 4);
            eng->pt_emb_b   = eng->req("emb_b", (size_t)D * 4);
            eng->pt_cls_tok = eng->req("cls_token", (size_t)D * 4);
            eng->pt_pos_enc = eng->req("pos_enc", (size_t)c.seq_len * D * 4);
            if (c.has_revin_affine) {
                eng->pt_revin_w = eng->req("revin_w", (size_t)c.num_input_channels * 4);
                eng->pt_revin_b = eng->req("revin_b", (size_t)c.num_input_channels * 4);
            }
            auto projection = [&](const std::string& name, size_t count) {
                return eng->req(c.patchtst_fp32 ? name + "_f32" : name, count * c.projection_bytes());
            };
            eng->pt_head_w = projection("head_w", (size_t)c.prediction_length * head_in);
            eng->pt_head_b = eng->req("head_b", (size_t)c.prediction_length * 4);

            eng->pt_layers.resize((size_t)c.num_layers);
            for (int i = 0; i < c.num_layers; ++i) {
                std::string p = "l" + std::to_string(i) + ".";
                auto& bo = eng->pt_layers[i];
                bo.norm1_s = eng->req(p + "norm1_scale", (size_t)D * 4);
                bo.norm1_b = eng->req(p + "norm1_shift", (size_t)D * 4);
                bo.qkv_w   = projection(p + "qkv_w", (size_t)(3 * D) * D);
                bo.qkv_b   = hb ? eng->req(p + "qkv_b", (size_t)(3 * D) * 4) : eng->opt(p + "qkv_b", (size_t)(3 * D) * 4);
                bo.o_w     = projection(p + "o_w", (size_t)D * D);
                bo.o_b     = hb ? eng->req(p + "o_b", (size_t)D * 4) : eng->opt(p + "o_b", (size_t)D * 4);
                bo.norm3_s = eng->req(p + "norm3_scale", (size_t)D * 4);
                bo.norm3_b = eng->req(p + "norm3_shift", (size_t)D * 4);
                bo.ff0_w   = projection(p + "ff0_w", (size_t)c.d_ff * D);
                bo.ff0_b   = hb ? eng->req(p + "ff0_b", (size_t)c.d_ff * 4) : eng->opt(p + "ff0_b", (size_t)c.d_ff * 4);
                bo.ff3_w   = projection(p + "ff3_w", (size_t)D * c.d_ff);
                bo.ff3_b   = hb ? eng->req(p + "ff3_b", (size_t)D * 4) : eng->opt(p + "ff3_b", (size_t)D * 4);
            }

            if (!eng->missing_key.empty() || !eng->bounds_err.empty()) {
                g_last_error = !eng->missing_key.empty()
                    ? ("Missing required .tfw tensor: " + eng->missing_key)
                    : eng->bounds_err;
                tf_tsf_destroy(eng);
                return nullptr;
            }
        }

        return eng;
    }
}

int tf_tsf_get_info(void* handle, TsForecasterInfo* out_info) {
    if (!handle || !out_info) return -1;
    const auto& c = static_cast<TsForecasterEngine*>(handle)->cfg;
    out_info->model_family       = c.model_family;
    out_info->d_model            = c.d_model;
    out_info->d_kv               = c.d_kv;
    out_info->d_ff               = c.d_ff;
    out_info->num_heads          = c.num_heads;
    out_info->num_layers         = c.num_layers;
    out_info->num_decoder_layers = c.num_decoder_layers;
    out_info->context_length     = c.context_length;
    out_info->prediction_length  = c.prediction_length;
    out_info->num_quantiles      = c.num_quantiles;
    out_info->num_input_channels = c.num_input_channels;
    out_info->patch_length       = c.patch_length;
    out_info->patch_stride       = c.patch_stride;
    out_info->use_reg_or_cls     = (c.model_family == FAMILY_CHRONOS_BOLT) ? c.use_reg_token : c.use_cls_token;
    return 0;
}

int tf_tsf_chronos_bolt_forward_f32(
    void* handle,
    const float* ctx_ptr,
    const float* mask_ptr,
    int B, int L_ctx_raw, int H_out,
    int layers_per_commit,
    float* out_quantiles,
    double* out_ms_total)
{
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    return static_cast<TsForecasterEngine*>(handle)->run_chronos_bolt(
        ctx_ptr, mask_ptr, B, L_ctx_raw, H_out, layers_per_commit, out_quantiles, out_ms_total);
}

int tf_tsf_patchtst_forward_f32(
    void* handle,
    const float* past_ptr,
    const float* mask_ptr,
    int B, int L, int C,
    int layers_per_commit,
    float* out_pred,
    double* out_ms_total)
{
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    auto* eng = static_cast<TsForecasterEngine*>(handle);
    int status = eng->run_patchtst(
        past_ptr, mask_ptr, B, L, C, layers_per_commit, out_pred, nullptr, nullptr, out_ms_total);
    if (status == 0) ++eng->patchtst_calls;
    return status;
}

int tf_tsf_patchtst_forward_f32_stats(
    void* handle,
    const float* past_ptr,
    const float* mask_ptr,
    int B, int L, int C,
    int layers_per_commit,
    float* out_pred,
    float* out_loc,
    float* out_scale,
    double* out_ms_total)
{
    if (!handle) {
        g_last_error = "Null engine handle";
        return -1;
    }
    auto* eng = static_cast<TsForecasterEngine*>(handle);
    int status = eng->run_patchtst(
        past_ptr, mask_ptr, B, L, C, layers_per_commit, out_pred, out_loc, out_scale, out_ms_total);
    if (status == 0) ++eng->patchtst_calls;
    return status;
}

uint64_t tf_tsf_patchtst_calls(void* handle) {
    auto* eng = static_cast<TsForecasterEngine*>(handle);
    return eng ? eng->patchtst_calls.load() : 0;
}

int tf_tsf_patchtst_fp32(void* handle) {
    auto* eng = static_cast<TsForecasterEngine*>(handle);
    return eng && eng->cfg.patchtst_fp32;
}

} // extern "C"
