// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Apple Silicon Vision Transformer Engine (tf_vit_engine.mm)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — macOS Metal + MetalPerformanceShaders + Foundation only.
//
// Supports in ONE unified config-driven `.dylib` (`libtf_vit_metal.dylib`):
//   1. CLIP (`openai/clip-vit-base-patch32`, `openai/clip-vit-large-patch14`, ...)
//   2. SigLIP (`google/siglip-base-patch16-224`, MAP head & GAP)
//   3. DINOv2 (`facebook/dinov2-base`, LayerScale + bicubic pos_embed + CLS & patch tokens)
//   4. Depth-Anything-V2 (`depth-anything/Depth-Anything-V2-Small-hf`, full bare-Metal DPT neck + head!)

#import "tf_metal_core.h"
#include "tf_metal_query.h"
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

// =========================================================================
// Structs matching tf_vit.metal / tf_metal_common.metal
// =========================================================================
struct NormParams         { int M, D; float eps; };
struct PatchExtractParams {
    int B, H, W, P;
    int H_p, W_p, K_raw, K_pad;
    int H_in, W_in;
    float mean0, mean1, mean2;
    float inv_std0, inv_std1, inv_std2;
    int pad;  // zero padding on every image side before patching (ViTPose: 2)
};
struct PosInterpParams    { int base_h, base_w, dst_h, dst_w, D, has_cls; };
struct EmbedAssembleParams{ int B, S, N_p, D, has_cls, has_patch_bias, num_regs, has_pos_embed; };
struct ViTAttnParams      { int B, S, H, Dh; float scale; int is_causal; };
struct TextEmbedParams    { int B, S, D, vocab_size, max_pos; float eps; };
struct Rope2DParams       { int B, S, N_p, num_prefix, H, Dh; };
struct SwiGLUParams       { int M, N; };
struct SliceBiasParams    { int B, N, N_pad, has_bias; };
struct PoolLnParams       { int B, S, D, pool_mode, eos_token_id; float eps; };
struct ResLnParams        { int M, D; float eps; int bias_fused = 0; };
struct BiasActParams      { int M, N; };
struct ClsLnParams        { int B, S, D; float eps; };
struct UnshuffleParams    { int B, H, W, C, S; };
struct Im2ColS2Params     { int B, H, W, H_out, W_out, C; };
struct Conv3x3Params      { int B, H, W, C_in, C_out; };
struct DepthEndParams     { int is_metric; float max_depth; };
struct UpsampleParams     { int B, H_in, W_in, H_out, W_out, C; };
struct DepthHead3Params   { int B, H, W, C; };
struct PoseHeadParams     { int B, H_p, W_p, K, rows, scale; };

struct MpsMmKey {
    int M, N, K, beta_int;
    bool operator==(const MpsMmKey& o) const {
        return M == o.M && N == o.N && K == o.K && beta_int == o.beta_int;
    }
};
struct MpsMmHash {
    size_t operator()(const MpsMmKey& k) const {
        return (((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^ ((size_t)k.K * 97531u) ^ (size_t)k.beta_int);
    }
};

constexpr int ACT_GELU_EXACT  = 0;
constexpr int ACT_GELU_QUICK  = 1;
constexpr int ACT_GELU_TANH   = 2;

constexpr int HEAD_CLIP_PROJ  = 0;
constexpr int HEAD_SIGLIP_MAP = 1;
constexpr int HEAD_DINOV2     = 2;
constexpr int HEAD_DPT_DEPTH  = 3;
constexpr int HEAD_VITPOSE    = 4;  // commuted simple decoder -> [B, K, H_p*s, W_p*s]
constexpr int HEAD_VIT_CLS    = 5;  // ViTForImageClassification logits [B, num_labels]
constexpr int HEAD_TEXT_POOL  = 6;  // CLIP / SigLIP text tower pooled embeddings [B, proj_dim]

struct TFViTConfig {
    bool dino_fp32 = false;
    MPSDataType storage() const { return dino_fp32 ? MPSDataTypeFloat32 : MPSDataTypeFloat16; }

    int patch_size = 14;
    int patch_pad = 0;
    int patch_k_raw = 588;
    int patch_k_pad = 592;
    int base_img_h = 224;
    int base_img_w = 224;
    int default_img_h = 224;
    int default_img_w = 224;
    int hidden_dim = 768;
    int num_layers = 12;
    int num_heads = 12;
    int head_dim = 64;
    int mlp_dim = 3072;
    float ln_eps = 1e-6f;
    int has_cls_token = 1;
    int num_register_tokens = 0;
    int has_pos_embed = 1;
    int has_rope_2d = 0;
    float rope_theta = 100.0f;
    int use_gated_mlp = 0;
    int is_text = 0;
    int is_causal = 0;
    int vocab_size = 0;
    int max_pos = 77;
    int text_pool_mode = 0;  // 0 = CLIP EOS/argmax, 1 = SigLIP last token (S-1)
    int eos_token_id = 2;
    int has_patch_bias = 1;
    int has_pre_ln = 0;
    int has_post_ln = 1;
    int has_layerscale = 0;
    int act_type = ACT_GELU_EXACT;
    int head_type = HEAD_CLIP_PROJ;
    int has_visual_proj = 1;
    int has_head_bias = 0;
    int has_map_head = 0;
    int proj_dim = 512;
    int proj_dim_pad = 512;
    int dpt_tap_layers[4] = {-1, -1, -1, -1};
    int dpt_neck_dims[4]  = {0, 0, 0, 0};
    int dpt_fusion_dim = 0;
    int dpt_head_dim = 0;
    int dpt_is_metric = 0;
    float dpt_max_depth = 1.0f;
    int pose_rows = 0;       // head GEMM width: 9 taps x K joints, padded
    int pose_joints = 0;     // K
    int pose_scale = 4;      // bilinear upsampling factor
    float norm_mean[3] = {0.5f, 0.5f, 0.5f};
    float norm_std[3]  = {0.5f, 0.5f, 0.5f};
};

struct LayerOffs {
    NSUInteger ln1_w = 0, ln1_b = 0;
    NSUInteger qkv_w = 0, qkv_b = 0;
    NSUInteger out_w = 0, out_b = 0;
    NSUInteger ls1 = 0;
    NSUInteger ln2_w = 0, ln2_b = 0;
    NSUInteger fc1_w = 0, fc1_b = 0;
    NSUInteger fc2_w = 0, fc2_b = 0;
    NSUInteger ls2 = 0;
};

struct FuseOffs {
    NSUInteger r1_c1_w = 0, r1_c1_b = 0, r1_c2_w = 0, r1_c2_b = 0;
    NSUInteger r2_c1_w = 0, r2_c1_b = 0, r2_c2_w = 0, r2_c2_b = 0;
    NSUInteger proj_w = 0, proj_b = 0;
};

static thread_local std::string g_last_error;

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static std::string read_text_file(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return "";
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Parse .tfw.json via macOS NSJSONSerialization (zero third-party deps, 100% standards-compliant!)
static bool parse_tfw_json(
    const std::string& json_path,
    TFViTConfig& cfg,
    std::unordered_map<std::string, NSUInteger>& offsets,
    std::string& err_out)
{
    @autoreleasepool {
        NSString* p = [NSString stringWithUTF8String:json_path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:p];
        if (!data) { err_out = "Failed to read manifest: " + json_path; return false; }
        NSError* err = nil;
        id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
        if (![root isKindOfClass:[NSDictionary class]]) {
            err_out = "Invalid JSON in manifest: " + json_path;
            return false;
        }
        NSDictionary* dict = (NSDictionary*)root;
        NSDictionary* c = dict[@"config"];
        NSDictionary* t = dict[@"tensors"];
        if (![c isKindOfClass:[NSDictionary class]] || ![t isKindOfClass:[NSDictionary class]]) {
            err_out = "Manifest missing config/tensors";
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

        cfg.patch_size     = gi(@"patch_size", 14);
        cfg.patch_pad      = gi(@"patch_pad", 0);
        cfg.patch_k_raw    = gi(@"patch_k_raw", 3 * cfg.patch_size * cfg.patch_size);
        cfg.patch_k_pad    = gi(@"patch_k_pad", ((cfg.patch_k_raw + 15) / 16) * 16);
        cfg.base_img_h     = gi(@"base_img_h", 224);
        cfg.base_img_w     = gi(@"base_img_w", 224);
        cfg.default_img_h  = gi(@"default_img_h", cfg.base_img_h);
        cfg.default_img_w  = gi(@"default_img_w", cfg.base_img_w);
        cfg.hidden_dim     = gi(@"hidden_dim", 768);
        cfg.num_layers     = gi(@"num_layers", 12);
        cfg.num_heads      = gi(@"num_heads", 12);
        if (cfg.num_heads <= 0 || cfg.num_layers <= 0 || cfg.patch_size <= 0) {
            err_out = "Invalid ViT patch size or layer/head count";
            return false;
        }
        cfg.head_dim       = gi(@"head_dim", cfg.hidden_dim / cfg.num_heads);
        cfg.mlp_dim        = gi(@"mlp_dim", cfg.hidden_dim * 4);
        cfg.ln_eps         = gf(@"ln_eps", 1e-6f);
        cfg.has_cls_token  = gi(@"has_cls_token", 1);
        cfg.num_register_tokens = gi(@"num_register_tokens", 0);
        cfg.has_pos_embed  = gi(@"has_pos_embed", 1);
        cfg.has_rope_2d    = gi(@"has_rope_2d", 0);
        cfg.rope_theta     = gf(@"rope_theta", 100.0f);
        cfg.use_gated_mlp  = gi(@"use_gated_mlp", 0);
        cfg.is_text        = gi(@"is_text", 0);
        cfg.is_causal      = gi(@"is_causal", 0);
        cfg.vocab_size     = gi(@"vocab_size", 0);
        cfg.max_pos        = gi(@"max_pos", 77);
        cfg.text_pool_mode = gi(@"text_pool_mode", 0);
        cfg.eos_token_id   = gi(@"eos_token_id", 2);
        cfg.has_patch_bias = gi(@"has_patch_bias", 1);
        cfg.has_pre_ln     = gi(@"has_pre_ln", 0);
        cfg.has_post_ln    = gi(@"has_post_ln", 1);
        cfg.has_layerscale = gi(@"has_layerscale", 0);
        cfg.act_type       = gi(@"act_type", 0);
        cfg.head_type      = gi(@"head_type", 0);
        cfg.dino_fp32 = gi(@"dino_fp32", 0) != 0;
        if (cfg.dino_fp32 && (cfg.head_type != HEAD_DINOV2 || !cfg.has_layerscale ||
            cfg.head_dim <= 0 || cfg.head_dim > 256 || cfg.hidden_dim <= 0 ||
            cfg.hidden_dim != int64_t(cfg.head_dim) * cfg.num_heads ||
            cfg.hidden_dim % 4 || cfg.mlp_dim <= 0 || cfg.mlp_dim % 4 ||
            cfg.patch_k_pad < cfg.patch_k_raw || cfg.patch_k_pad % 16 ||
            cfg.patch_k_raw != 3LL * cfg.patch_size * cfg.patch_size)) {
            err_out = "Unsupported FP32 DINOv2 geometry";
            return false;
        }
        cfg.has_visual_proj= gi(@"has_visual_proj", 0);
        cfg.has_head_bias  = gi(@"has_head_bias", 0);
        cfg.has_map_head   = gi(@"has_map_head", 0);
        cfg.proj_dim       = gi(@"proj_dim", cfg.hidden_dim);
        cfg.proj_dim_pad   = gi(@"proj_dim_pad", cfg.proj_dim);
        cfg.dpt_fusion_dim = gi(@"dpt_fusion_dim", 0);
        cfg.dpt_head_dim   = gi(@"dpt_head_dim", 0);
        cfg.dpt_is_metric  = gi(@"dpt_is_metric", 0);
        cfg.dpt_max_depth  = gf(@"dpt_max_depth", 1.0f);
        cfg.pose_rows      = gi(@"head_rows", 0);
        cfg.pose_joints    = gi(@"heatmap_channels", 0);
        cfg.pose_scale     = gi(@"scale_factor", 4);

        NSArray* taps = c[@"dpt_tap_layers"];
        if ([taps isKindOfClass:[NSArray class]] && taps.count == 4) {
            for (int i = 0; i < 4; ++i) cfg.dpt_tap_layers[i] = [taps[i] intValue];
        }
        NSArray* ndims = c[@"dpt_neck_dims"];
        if ([ndims isKindOfClass:[NSArray class]] && ndims.count == 4) {
            for (int i = 0; i < 4; ++i) cfg.dpt_neck_dims[i] = [ndims[i] intValue];
        }
        NSArray* mn = c[@"norm_mean"];
        if ([mn isKindOfClass:[NSArray class]] && mn.count == 3) {
            for (int i = 0; i < 3; ++i) cfg.norm_mean[i] = [mn[i] floatValue];
        }
        NSArray* sd = c[@"norm_std"];
        if ([sd isKindOfClass:[NSArray class]] && sd.count == 3) {
            for (int i = 0; i < 3; ++i) cfg.norm_std[i] = [sd[i] floatValue];
        }

        for (NSString* key in t) {
            offsets[std::string([key UTF8String])] = (NSUInteger)[t[key] unsignedLongLongValue];
        }
        return true;
    }
}

struct ConstBinding {
    NSUInteger idx;
    bool is_bool;
    int iv;
    bool bv;
};

static id<MTLComputePipelineState> make_vit_pso(
    tfmetal::Context& ctx,
    NSString* fn_name,
    const std::vector<ConstBinding>& consts = {})
{
    @autoreleasepool {
        NSError* err = nil;
        id<MTLFunction> fn = nil;
        if (!consts.empty()) {
            MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
            for (const auto& cb : consts) {
                if (cb.is_bool) {
                    bool b = cb.bv;
                    [cv setConstantValue:&b type:MTLDataTypeBool atIndex:cb.idx];
                } else {
                    int v = cb.iv;
                    [cv setConstantValue:&v type:MTLDataTypeInt atIndex:cb.idx];
                }
            }
            fn = [ctx.lib newFunctionWithName:fn_name constantValues:cv error:&err];
        } else {
            fn = [ctx.lib newFunctionWithName:fn_name];
        }
        if (!fn) {
            ctx.last_error = "MTLFunction not found: " + std::string([fn_name UTF8String]);
            return nil;
        }
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (ctx.archive) desc.binaryArchives = @[ctx.archive];
        id<MTLComputePipelineState> pso = [ctx.device newComputePipelineStateWithDescriptor:desc
                                                                                    options:MTLPipelineOptionNone
                                                                                 reflection:nil
                                                                                      error:&err];
        if (!pso) {
            ctx.last_error = "PSO failed for " + std::string([fn_name UTF8String]) + ": " +
                             (err ? std::string([[err localizedDescription] UTF8String]) : "unknown");
            return nil;
        }
        if (ctx.archive) {
            if ([ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
                ctx.archive_dirty = true;
            }
        }
        return pso;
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

struct ViTEngine : tfmetal::Room {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;

    ~ViTEngine() { m4.destroy(); }
    tfmetal::MappedWeights weights;
    TFViTConfig cfg;
    std::unordered_map<std::string, NSUInteger> offsets;

    // Static weight offsets
    NSUInteger patch_w = 0, patch_b = 0, cls_token = 0, reg_tokens = 0, pos_embed = 0, tok_embed = 0;
    NSUInteger pre_ln_w = 0, pre_ln_b = 0, post_ln_w = 0, post_ln_b = 0;
    std::vector<LayerOffs> layers;

    // CLIP / ViT-Cls / Text head
    NSUInteger head_proj_w = 0, head_proj_b = 0;

    // SigLIP MAP head
    NSUInteger head_q_probe = 0, head_kv_w = 0, head_kv_b = 0;
    NSUInteger head_out_w = 0, head_out_b = 0, head_ln_w = 0, head_ln_b = 0;
    NSUInteger head_fc1_w = 0, head_fc1_b = 0, head_fc2_w = 0, head_fc2_b = 0;

    // DPT neck & head
    NSUInteger dpt_reasm_proj_w[4] = {}, dpt_reasm_proj_b[4] = {};
    NSUInteger dpt_reasm0_res_w = 0, dpt_reasm0_res_b = 0;
    NSUInteger dpt_reasm1_res_w = 0, dpt_reasm1_res_b = 0;
    NSUInteger dpt_reasm3_res_w = 0, dpt_reasm3_res_b = 0;
    NSUInteger dpt_neck_conv_w[4] = {};
    FuseOffs dpt_fuse[4];
    NSUInteger dpt_head_c1_w = 0, dpt_head_c1_b = 0;
    NSUInteger dpt_head_c2_w = 0, dpt_head_c2_b = 0;
    NSUInteger dpt_head_c3_w = 0, dpt_head_c3_b = 0;

    // ViTPose commuted head: ReLU(LN(x)) @ tap_w^T, then upsample + shifted tap sum
    NSUInteger pose_tap_w = 0, pose_tap_b = 0;
    MPSMatrix* m_pose_tap_w = nil;
    id<MTLComputePipelineState> pso_pose_ln_relu = nil;
    id<MTLComputePipelineState> pso_pose_taps = nil;
    id<MTLBuffer> b_pose_proj = nil;   // Private fp32 [B*S, pose_rows]

    // Pre-wrapped static FP16 MPSMatrix objects (zero per-call alloc!)
    MPSMatrix* m_patch_w = nil;
    std::vector<MPSMatrix*> m_qkv_w, m_out_w, m_fc1_w, m_fc2_w;
    MPSMatrix* m_head_proj_w = nil;
    MPSMatrix* m_head_kv_w = nil;
    MPSMatrix* m_head_out_w = nil;
    MPSMatrix* m_head_fc1_w = nil;
    MPSMatrix* m_head_fc2_w = nil;
    MPSMatrix* m_dpt_reasm_proj_w[4] = {};
    MPSMatrix* m_dpt_reasm0_res_w = nil;
    MPSMatrix* m_dpt_reasm1_res_w = nil;
    MPSMatrix* m_dpt_reasm3_res_w = nil;
    MPSMatrix* m_dpt_fuse_proj_w[4] = {};

    // Cached MPSMatrixMultiplication kernels (zero per-call alloc/PSO lookup!)
    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmHash> mps_mm_cache;

    // Pipelines
    id<MTLComputePipelineState> pso_nchw_patches = nil;
    id<MTLComputePipelineState> pso_u8_patches = nil;
    id<MTLComputePipelineState> pso_pos_interp = nil;
    id<MTLComputePipelineState> pso_embed_asm = nil;
    id<MTLComputePipelineState> pso_ln_encoder = nil;
    id<MTLComputePipelineState> pso_ln_inp = nil;
    tfmetal::TiledAttention attn;
    // Where only the class token of a photo is read, the last layer computes nothing for the others.
    tfmetal::FewQueries few;
    bool has_few = false;
    id<MTLComputePipelineState> pso_take_rows = nil;
    id<MTLComputePipelineState> pso_flash_attn_gen = nil;
    id<MTLComputePipelineState> pso_res_ln_nols_doln = nil;
    id<MTLComputePipelineState> pso_res_ln_nols_noln = nil;
    id<MTLComputePipelineState> pso_res_ln_ls_doln = nil;
    id<MTLComputePipelineState> pso_res_ln_ls_noln = nil;
    id<MTLComputePipelineState> pso_bias_act = nil;
    id<MTLComputePipelineState> pso_add_bias_f16 = nil;
    id<MTLComputePipelineState> pso_cls_ln = nil;
    id<MTLComputePipelineState> pso_l2_norm = nil;
    id<MTLComputePipelineState> pso_gather_cls = nil;
    id<MTLComputePipelineState> pso_siglip_map_attn = nil;
    // Package 1 extension pipelines (Text tower, DINOv3 2D RoPE + SwiGLU, ViT classifier)
    id<MTLComputePipelineState> pso_text_embed_ln = nil;
    id<MTLComputePipelineState> pso_rope2d_qkv = nil;
    id<MTLComputePipelineState> pso_bias_swiglu = nil;
    id<MTLComputePipelineState> pso_pool_ln = nil;
    id<MTLComputePipelineState> pso_slice_bias = nil;
    // DPT pipelines
    id<MTLComputePipelineState> pso_dpt_tap_ln = nil;
    id<MTLComputePipelineState> pso_dpt_unshuffle = nil;
    id<MTLComputePipelineState> pso_dpt_im2col_s2 = nil;
    id<MTLComputePipelineState> pso_dpt_neck[4] = {};          // pre=0, bias=0, post=0, res=0 (neck.convs)
    id<MTLComputePipelineState> pso_dpt_conv_bias = nil;       // pre=0, bias=1, post=0, res=0 (head.conv1)
    id<MTLComputePipelineState> pso_dpt_conv_bias_relu = nil;  // pre=0, bias=1, post=1, res=0 (head.conv2)
    id<MTLComputePipelineState> pso_dpt_conv_pre = nil;        // pre=1, bias=1, post=0, res=0 (res.conv1)
    id<MTLComputePipelineState> pso_dpt_conv_pre_r1 = nil;     // pre=1, bias=1, post=0, res=1 (res.conv2 + x)
    id<MTLComputePipelineState> pso_dpt_conv_pre_r2 = nil;     // pre=1, bias=1, post=0, res=2 (res1.conv2 + x + fused)
    id<MTLComputePipelineState> pso_dpt_bilinear = nil;
    id<MTLComputePipelineState> pso_dpt_head23 = nil;
    id<MTLComputePipelineState> pso_dpt_head3 = nil;

    // Reusable Private GPU scratch buffers + Shared I/O buffers
    size_t cap_in_bytes = 0;
    id<MTLBuffer> b_in_shared = nil;

    int cap_B = 0, cap_S = 0, cap_Np = 0;
    id<MTLBuffer> b_patches = nil;     // Private fp16 [B*N_p, K_pad]
    id<MTLBuffer> b_patch_out = nil;   // Private fp32 [B*N_p, D]
    id<MTLBuffer> b_res = nil;         // Private fp32 [B*S, D]
    id<MTLBuffer> b_xnorm = nil;       // Private fp16 [B*S, D]
    id<MTLBuffer> b_qkv = nil;         // Private fp16 [B*S, 3*D]
    id<MTLBuffer> b_attn = nil;        // Private fp16 [B*S, D]
    id<MTLBuffer> b_tmp_d = nil;       // Private fp16 [B*S, D] (for LayerScale delta)
    id<MTLBuffer> b_mlp = nil;         // Private fp16 [B*S, mlp_dim]
    id<MTLBuffer> b_mlp_gate = nil;    // Private fp16 [B*S, 2*mlp_dim] (DINOv3 SwiGLU)
    id<MTLBuffer> b_proj_pad = nil;    // Private fp32 [B, proj_dim_pad]
    id<MTLBuffer> b_zero_qkv_bias = nil; // Private fp32 [3*D] zeroed for 2D RoPE path
    id<MTLBuffer> b_pool_idx_shared = nil; // Shared int32 [B]
    id<MTLBuffer> b_text_mask = nil;       // Shared int32 [B][S], 0 for padding
    size_t cap_pool_idx_bytes = 0;

    // Cached interpolated position embeddings & DINOv3 2D RoPE cos/sin
    int cached_pos_h = -1, cached_pos_w = -1;
    id<MTLBuffer> b_pos_interp = nil;  // Private fp32 [S, D]
    int cached_rope_h = -1, cached_rope_w = -1;
    id<MTLBuffer> b_rope_cos = nil;    // Shared fp32 [N_p, Dh/2]
    id<MTLBuffer> b_rope_sin = nil;    // Shared fp32 [N_p, Dh/2]

    // Head scratch & Shared outputs
    id<MTLBuffer> b_cls_f16 = nil;     // Private fp16 [B, D]
    id<MTLBuffer> b_cls_f32 = nil;     // Private fp32 [B, D]
    id<MTLBuffer> b_cls_res = nil;     // Private fp32 [B, D], the class tokens after the last layer
    id<MTLBuffer> b_cls_rows = nil;    // Shared int32 [B] their rows, then [B][2] first row and length of each photo
    id<MTLBuffer> b_map_a = nil;       // Private fp16 [B, D]
    id<MTLBuffer> b_map_norm = nil;    // Private fp16 [B, D]
    id<MTLBuffer> b_map_mlp = nil;     // Private fp16 [B, mlp_dim]

    size_t cap_out_primary_bytes = 0;
    id<MTLBuffer> b_out_primary = nil; // Shared fp32
    size_t cap_out_tokens_bytes = 0;
    id<MTLBuffer> b_out_tokens = nil;  // Shared fp32

    // DPT Private buffers
    int cap_dpt_B = 0, cap_dpt_H = 0, cap_dpt_W = 0;
    id<MTLBuffer> b_dpt_tap[4] = {};
    id<MTLBuffer> b_dpt_feat[4] = {};
    id<MTLBuffer> b_dpt_a = nil, b_dpt_b = nil, b_dpt_fused = nil, b_dpt_col = nil;
    id<MTLBuffer> b_dpt_zeros = nil; // the channels of a pixel outside of the map

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    // Tokens along one image side; the patch embedding pads every side by patch_pad.
    int grid(int n) const { return (n + 2 * cfg.patch_pad - cfg.patch_size) / cfg.patch_size + 1; }
    bool has_tokens() const { return cfg.head_type != HEAD_DPT_DEPTH && cfg.head_type != HEAD_VITPOSE; }
    size_t primary_per_image(int H_p, int W_p, int H, int W) const {
        if (cfg.head_type == HEAD_DPT_DEPTH) return (size_t)H * W;
        if (cfg.head_type == HEAD_VITPOSE)
            return (size_t)cfg.pose_joints * H_p * W_p * cfg.pose_scale * cfg.pose_scale;
        bool use_proj = (cfg.head_type == HEAD_CLIP_PROJ || cfg.head_type == HEAD_VIT_CLS || cfg.head_type == HEAD_TEXT_POOL)
                        && cfg.has_visual_proj;
        return (size_t)(use_proj ? cfg.proj_dim : cfg.hidden_dim);
    }

    bool valid_fp32_projections() const {
        const size_t width = cfg.hidden_dim;
        const size_t inner = cfg.mlp_dim;
        auto fits = [&](const std::string& key, size_t count) {
            auto pos = offsets.find(key + "_f32");
            return pos != offsets.end() && pos->second % 16 == 0 &&
                count <= weights.raw_size / sizeof(float) &&
                tfmetal::tfw_range_ok(weights, pos->second, count * sizeof(float));
        };
        if (!fits("patch.w", width * cfg.patch_k_pad)) return false;
        for (int i = 0; i < cfg.num_layers; ++i) {
            auto prefix = "L" + std::to_string(i) + ".";
            if (!fits(prefix + "qkv.w", 3 * width * width) ||
                !fits(prefix + "out.w", width * width) ||
                !fits(prefix + "fc1.w", inner * width) ||
                !fits(prefix + "fc2.w", width * inner)) return false;
        }
        return true;
    }

    MPSMatrix* wrap_w(NSUInteger offset, int rows, int cols) {
        return wrap_mps_buf(weights.buf, offset, rows, cols, cfg.storage());
    }

    // After a call that failed, the next one makes its buffers and tables again.
    int failed() {
        cap_in_bytes = cap_pool_idx_bytes = cap_out_primary_bytes = cap_out_tokens_bytes = 0;
        cap_B = cap_S = cap_Np = cap_dpt_B = cap_dpt_H = cap_dpt_W = 0;
        cached_pos_h = cached_pos_w = cached_rope_h = cached_rope_w = -1;
        drop({ &b_in_shared, &b_patches, &b_patch_out, &b_res, &b_xnorm, &b_qkv, &b_attn, &b_tmp_d, &b_mlp, &b_mlp_gate, &b_proj_pad,
               &b_pose_proj, &b_pool_idx_shared, &b_text_mask, &b_pos_interp, &b_rope_cos, &b_rope_sin, &b_cls_f16, &b_cls_f32, &b_cls_res,
               &b_cls_rows, &b_map_a, &b_map_norm, &b_map_mlp, &b_out_primary, &b_out_tokens, &b_dpt_a, &b_dpt_b, &b_dpt_fused, &b_dpt_col });
        for (int s = 0; s < 4; ++s) drop({ &b_dpt_tap[s], &b_dpt_feat[s] });
        return -1;
    }

    void ensure_input_buf(size_t bytes) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need > cap_in_bytes) {
            b_in_shared = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            cap_in_bytes = need;
        }
    }

    void ensure_output_primary(size_t bytes) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need > cap_out_primary_bytes) {
            b_out_primary = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            cap_out_primary_bytes = need;
        }
    }

    void ensure_output_tokens(size_t bytes) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need > cap_out_tokens_bytes) {
            b_out_tokens = kept([ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared]);
            cap_out_tokens_bytes = need;
        }
    }

    static NSUInteger cls_keys(int B) { return ((NSUInteger)B * 4 + 15) & ~(NSUInteger)15; } // where the second part of b_cls_rows starts

    void ensure_vit_workspace(int B, int H_p, int W_p, int S_override = 0) {
        int N_p = H_p * W_p;
        int S = (S_override > 0) ? S_override : (cfg.has_cls_token + cfg.num_register_tokens + N_p);
        int D = cfg.hidden_dim;
        int M = B * S;
        int M_p = B * N_p;

        if (B > cap_B || S > cap_S || N_p > cap_Np) {
            int nB = std::max(B, cap_B);
            int nS = std::max(S, cap_S);
            int nNp = std::max(N_p, cap_Np);
            size_t nM = (size_t)nB * nS;
            size_t nMp = std::max<size_t>((size_t)nB * nNp, 1);

            const size_t storage = cfg.dino_fp32 ? sizeof(float) : sizeof(uint16_t);
            if (!cfg.is_text) {
                b_patches   = kept([ctx.device newBufferWithLength:std::max<size_t>(nMp * cfg.patch_k_pad * storage, 4096) options:MTLResourceStorageModePrivate]);
                b_patch_out = kept([ctx.device newBufferWithLength:std::max<size_t>(nMp * D * 4, 4096) options:MTLResourceStorageModePrivate]);
            }
            b_res       = kept([ctx.device newBufferWithLength:nM * D * 4 options:MTLResourceStorageModePrivate]);
            b_xnorm     = kept([ctx.device newBufferWithLength:nM * D * storage options:MTLResourceStorageModePrivate]);
            b_qkv       = kept([ctx.device newBufferWithLength:nM * 3 * D * storage options:MTLResourceStorageModePrivate]);
            b_attn      = kept([ctx.device newBufferWithLength:nM * D * storage options:MTLResourceStorageModePrivate]);
            b_tmp_d     = kept([ctx.device newBufferWithLength:nM * D * storage options:MTLResourceStorageModePrivate]);
            b_mlp       = kept([ctx.device newBufferWithLength:nM * cfg.mlp_dim * storage options:MTLResourceStorageModePrivate]);
            if (cfg.use_gated_mlp) {
                b_mlp_gate = kept([ctx.device newBufferWithLength:nM * 2 * cfg.mlp_dim * storage options:MTLResourceStorageModePrivate]);
            }

            b_cls_f16   = kept([ctx.device newBufferWithLength:(size_t)nB * D * 2 options:MTLResourceStorageModePrivate]);
            b_cls_f32   = kept([ctx.device newBufferWithLength:(size_t)nB * D * 4 options:MTLResourceStorageModePrivate]);
            b_cls_res   = kept([ctx.device newBufferWithLength:(size_t)nB * D * 4 options:MTLResourceStorageModePrivate]);
            b_cls_rows  = kept([ctx.device newBufferWithLength:cls_keys(nB) + (size_t)nB * 8 options:MTLResourceStorageModeShared]);
            if (cfg.head_type == HEAD_VIT_CLS || cfg.head_type == HEAD_TEXT_POOL) {
                b_proj_pad = kept([ctx.device newBufferWithLength:std::max<size_t>((size_t)nB * cfg.proj_dim_pad * 4, 4096) options:MTLResourceStorageModePrivate]);
            }
            if (cfg.head_type == HEAD_VITPOSE) {
                b_pose_proj = kept([ctx.device newBufferWithLength:nM * cfg.pose_rows * 4 options:MTLResourceStorageModePrivate]);
            }
            if (cfg.head_type == HEAD_SIGLIP_MAP) {
                b_map_a    = kept([ctx.device newBufferWithLength:(size_t)nB * D * 2 options:MTLResourceStorageModePrivate]);
                b_map_norm = kept([ctx.device newBufferWithLength:(size_t)nB * D * 2 options:MTLResourceStorageModePrivate]);
                b_map_mlp  = kept([ctx.device newBufferWithLength:(size_t)nB * cfg.mlp_dim * 2 options:MTLResourceStorageModePrivate]);
            }

            cap_B = nB; cap_S = nS; cap_Np = nNp;
        }
        (void)M; (void)M_p;
    }

    void ensure_rope2d_table(int H_p, int W_p) {
        if (cached_rope_h == H_p && cached_rope_w == W_p && b_rope_cos && b_rope_sin) return;
        int N_p = H_p * W_p;
        int half_dh = cfg.head_dim / 2;
        int quarter_dh = cfg.head_dim / 4;
        std::vector<float> inv_freq(quarter_dh);
        for (int i = 0; i < quarter_dh; ++i) {
            inv_freq[i] = 1.0f / std::pow(cfg.rope_theta, (4.0f * (float)i) / (float)cfg.head_dim);
        }
        constexpr float TWO_PI = 6.28318530717958647692f;
        b_rope_cos = kept([ctx.device newBufferWithLength:(size_t)N_p * half_dh * 4 options:MTLResourceStorageModeShared]);
        b_rope_sin = kept([ctx.device newBufferWithLength:(size_t)N_p * half_dh * 4 options:MTLResourceStorageModeShared]);
        if (refused) return;
        float* cptr = (float*)[b_rope_cos contents];
        float* sptr = (float*)[b_rope_sin contents];
        for (int py = 0; py < H_p; ++py) {
            float cy = 2.0f * ((float)py + 0.5f) / (float)H_p - 1.0f;
            for (int px = 0; px < W_p; ++px) {
                float cx = 2.0f * ((float)px + 0.5f) / (float)W_p - 1.0f;
                int p = py * W_p + px;
                for (int i = 0; i < quarter_dh; ++i) {
                    float ay = TWO_PI * cy * inv_freq[i];
                    float ax = TWO_PI * cx * inv_freq[i];
                    cptr[(size_t)p * half_dh + i] = std::cos(ay);
                    sptr[(size_t)p * half_dh + i] = std::sin(ay);
                    cptr[(size_t)p * half_dh + quarter_dh + i] = std::cos(ax);
                    sptr[(size_t)p * half_dh + quarter_dh + i] = std::sin(ax);
                }
            }
        }
        cached_rope_h = H_p;
        cached_rope_w = W_p;
    }

    void ensure_dpt_workspace(int B, int H, int W) {
        if (B <= cap_dpt_B && H <= cap_dpt_H && W <= cap_dpt_W) return;
        int nB = std::max(B, cap_dpt_B);
        int nH = std::max(H, cap_dpt_H);
        int nW = std::max(W, cap_dpt_W);
        int H_p = nH / cfg.patch_size;
        int W_p = nW / cfg.patch_size;
        size_t N_p = (size_t)H_p * W_p;
        int D = cfg.hidden_dim;
        int F = cfg.dpt_fusion_dim;

        for (int s = 0; s < 4; ++s) {
            b_dpt_tap[s] = kept([ctx.device newBufferWithLength:(size_t)nB * N_p * D * 2 options:MTLResourceStorageModePrivate]);
        }
        size_t sz0 = (size_t)nB * (4 * H_p) * (4 * W_p) * F * 2;
        size_t sz1 = (size_t)nB * (2 * H_p) * (2 * W_p) * F * 2;
        size_t sz2 = (size_t)nB * H_p * W_p * F * 2;
        size_t sz3 = (size_t)nB * ((H_p + 1) / 2) * ((W_p + 1) / 2) * F * 2;
        b_dpt_feat[0] = kept([ctx.device newBufferWithLength:sz0 options:MTLResourceStorageModePrivate]);
        b_dpt_feat[1] = kept([ctx.device newBufferWithLength:sz1 options:MTLResourceStorageModePrivate]);
        b_dpt_feat[2] = kept([ctx.device newBufferWithLength:sz2 options:MTLResourceStorageModePrivate]);
        b_dpt_feat[3] = kept([ctx.device newBufferWithLength:sz3 options:MTLResourceStorageModePrivate]);

        // Max scratch buffer needed across reassemble, fusion (296x296x64), and head (518x518x32)
        size_t sz_296_f = (size_t)nB * (8 * H_p) * (8 * W_p) * F * 2;
        size_t sz_full_h = (size_t)nB * nH * nW * std::max(F / 2, cfg.dpt_head_dim) * 2;
        size_t sz_r0 = (size_t)nB * N_p * (16 * cfg.dpt_neck_dims[0]) * 2;
        size_t sz_r3 = (size_t)nB * N_p * cfg.dpt_neck_dims[3] * 2;
        size_t max_ab = std::max({sz_296_f, sz_full_h, sz_r0, sz_r3, (size_t)4096});

        b_dpt_a     = kept([ctx.device newBufferWithLength:max_ab options:MTLResourceStorageModePrivate]);
        b_dpt_b     = kept([ctx.device newBufferWithLength:max_ab options:MTLResourceStorageModePrivate]);
        b_dpt_fused = kept([ctx.device newBufferWithLength:max_ab options:MTLResourceStorageModePrivate]);

        size_t sz_col = (size_t)nB * ((H_p + 1) / 2) * ((W_p + 1) / 2) * 9 * cfg.dpt_neck_dims[3] * 2;
        b_dpt_col   = kept([ctx.device newBufferWithLength:std::max(sz_col, (size_t)4096) options:MTLResourceStorageModePrivate]);

        cap_dpt_B = nB; cap_dpt_H = nH; cap_dpt_W = nW;
    }

    // Encode C = alpha * A * B^T + beta * C using cached Apple MPSMatrixMultiplication
    // The options of the attention of a layer, `hides` with b_text_mask.
    tfmetal::TiledAttnParams attention_params(int B, int S, bool hides) const {
        auto p = tfmetal::TiledAttnParams::packed(B, S, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim), true);
        p.is_causal = cfg.is_causal;
        p.hide_row = hides ? S : 0;
        return p;
    }
    // The shared kernel for it, nil where it has none for this head size. The other one cannot leave out tokens.
    id<MTLComputePipelineState> attention_pipeline(int B, int S, bool hides = false) {
        const bool wide = cfg.dino_fp32;
        return tfmetal::TiledAttention::takes(ctx, cfg.head_dim, S, wide) ? attn.pipeline(ctx, cfg.head_dim, attention_params(B, S, hides), wide) : nil;
    }
    // Attention of a layer: packed QKV rows in b_qkv, answers in b_attn.
    void encode_attention(id<MTLComputeCommandEncoder> enc, int B, int S, id<MTLBuffer> bias, NSUInteger bias_off, bool hides = false) {
        const size_t D = (size_t)cfg.hidden_dim, bytes = cfg.dino_fp32 ? sizeof(float) : sizeof(uint16_t);
        if (id<MTLComputePipelineState> pso = attention_pipeline(B, S, hides)) {
            attn.encode(enc, pso, cfg.head_dim, attention_params(B, S, hides), {b_qkv}, {b_qkv, D * bytes}, {b_qkv, 2 * D * bytes}, {b_attn}, bias,
                        {}, {}, {bias, bias_off}, {hides ? b_text_mask : nil});
            return;
        }
        ViTAttnParams ap { B, S, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim), cfg.is_causal };
        [enc setComputePipelineState:pso_flash_attn_gen];
        [enc setBuffer:b_qkv offset:0 atIndex:0];
        [enc setBuffer:bias offset:bias_off atIndex:1];
        [enc setBuffer:b_attn offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)S, (NSUInteger)cfg.num_heads, (NSUInteger)B)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void encode_mps_nt(
        id<MTLCommandBuffer> cb,
        id<MTLBuffer> bA, NSUInteger a_off, int M, int K, MPSDataType dtA,
        MPSMatrix* mW, int N,
        id<MTLBuffer> bC, NSUInteger c_off, MPSDataType dtC,
        double alpha = 1.0, double beta = 0.0)
    {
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
    }

    // The tile of dpt_conv3x3 for maps of C channels, a multiple of 16.
    static tfmetal::BlockTile dpt_tile(int C) { return C % 32 ? tfmetal::BlockTile{4, 2, 2, 1, false} : tfmetal::BlockTile{3, 2, 4, 1, false}; }

    void encode_dpt_conv3x3(
        id<MTLComputeCommandEncoder> enc,
        id<MTLComputePipelineState> pso,
        id<MTLBuffer> bX, NSUInteger w_off, NSUInteger bias_off,
        id<MTLBuffer> bRes1, id<MTLBuffer> bRes2,
        id<MTLBuffer> bOut,
        int B, int H, int W, int C_in, int C_out)
    {
        Conv3x3Params cp { B, H, W, C_in, C_out };
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:bias_off atIndex:2];
        [enc setBuffer:(bRes1 ? bRes1 : bX) offset:0 atIndex:3];
        [enc setBuffer:(bRes2 ? bRes2 : bX) offset:0 atIndex:4];
        [enc setBuffer:bOut offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        [enc setBuffer:b_dpt_zeros offset:0 atIndex:7];
        tfmetal::dispatch_blocks(enc, pso, dpt_tile(C_in), B * H * W, C_out);
    }

    void encode_add_bias_f16(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bX, NSUInteger b_off, int M, int N) {
        BiasActParams bp { M, N };
        [enc setComputePipelineState:pso_add_bias_f16];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBuffer:weights.buf offset:b_off atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(N / 4), (NSUInteger)M, 1)
       threadsPerThreadgroup:MTLSizeMake(std::min(64, N / 4), 4, 1)];
    }

    void encode_bilinear_ac(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> bSrc, id<MTLBuffer> bDst,
                            int B, int H_in, int W_in, int H_out, int W_out, int C)
    {
        UpsampleParams up { B, H_in, W_in, H_out, W_out, C };
        [enc setComputePipelineState:pso_dpt_bilinear];
        [enc setBuffer:bSrc offset:0 atIndex:0];
        [enc setBuffer:bDst offset:0 atIndex:1];
        [enc setBytes:&up length:sizeof(up) atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)(C / 4), (NSUInteger)W_out, (NSUInteger)(B * H_out))
       threadsPerThreadgroup:MTLSizeMake(std::min(16, C / 4), 16, 1)];
    }

    int run_forward(
        bool is_u8,
        const void* input_ptr,
        int B, int H_in, int W_in,
        int H, int W,
        int l2_normalize,
        int layers_per_commit,
        float* out_primary,
        float* out_tokens,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (B <= 0 || H <= 0 || W <= 0 || (H % cfg.patch_size) != 0 || (W % cfg.patch_size) != 0) {
            g_last_error = "Invalid input dimensions (H and W must be multiples of patch_size)";
            return -1;
        }
        int H_p = grid(H);
        int W_p = grid(W);
        int S = cfg.has_cls_token + cfg.num_register_tokens + H_p * W_p;
        int D = cfg.hidden_dim;

        // Interactive 60 Hz UI guardrail (lpc == -2):
        // Automatically micro-batch large batches + pace with 1-in-flight double-buffered wait
        // so EVERY GPU slice is <= 2.2 ms and uiQueue never waits behind a queued wall!
        if (layers_per_commit == -2 && B > 1) {
            double per_img_work = (double)S * (double)D;
            int sub_B = std::max(1, (int)(1100000.0 / std::max(per_img_work, 1.0))); // CLIP-L/14: sub_B=4!
            if (sub_B < B) {
                size_t in_per_img = is_u8 ? (size_t)H_in * W_in * 3 : (size_t)3 * H * W * sizeof(float);
                size_t prim_per_img = primary_per_image(H_p, W_p, H, W);
                size_t tok_per_img = (size_t)S * D;
                for (int b0 = 0; b0 < B; b0 += sub_B) {
                    int cb_n = std::min(sub_B, B - b0);
                    const uint8_t* in_sub = (const uint8_t*)input_ptr + (size_t)b0 * in_per_img;
                    float* prim_sub = out_primary ? (out_primary + (size_t)b0 * prim_per_img) : nullptr;
                    float* tok_sub  = out_tokens  ? (out_tokens  + (size_t)b0 * tok_per_img)  : nullptr;
                    int rc = run_forward_chunk(is_u8, in_sub, cb_n, H_in, W_in, H, W,
                                               l2_normalize, layers_per_commit, prim_sub, tok_sub);
                    if (rc != 0) return rc;
                }
                if (out_ms_total) {
                    *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
                }
                return 0;
            }
        }
        int rc = run_forward_chunk(is_u8, input_ptr, B, H_in, W_in, H, W,
                                   l2_normalize, layers_per_commit, out_primary, out_tokens);
        if (rc == 0 && out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
        }
        return rc;
    }

    int run_forward_chunk(
        bool is_u8,
        const void* input_ptr,
        int B, int H_in, int W_in,
        int H, int W,
        int l2_normalize,
        int layers_per_commit,
        float* out_primary,
        float* out_tokens)
    {
        @autoreleasepool {
            int H_p = grid(H);
            int W_p = grid(W);
            int N_p = H_p * W_p;
            int S = cfg.has_cls_token + cfg.num_register_tokens + N_p;
            int D = cfg.hidden_dim;
            int M = B * S;
            int M_p = B * N_p;

            // 1. Copy input into Shared buffer
            size_t in_bytes = is_u8
                ? (size_t)B * H_in * W_in * 3
                : (size_t)B * 3 * H * W * sizeof(float);
            ensure_input_buf(in_bytes);

            ensure_vit_workspace(B, H_p, W_p);
            if (cfg.has_rope_2d) {
                ensure_rope2d_table(H_p, W_p);
            }
            if (cfg.head_type == HEAD_DPT_DEPTH) {
                ensure_dpt_workspace(B, H, W);
            }

            size_t primary_elems = (size_t)B * primary_per_image(H_p, W_p, H, W);
            ensure_output_primary(primary_elems * sizeof(float));
            if (out_tokens && has_tokens()) {
                ensure_output_tokens((size_t)B * S * D * sizeof(float));
            }

            // Determine position embedding source (native vs runtime bicubic interpolated!)
            int base_hp = grid(cfg.base_img_h);
            int base_wp = grid(cfg.base_img_w);
            bool need_pos_interp = cfg.has_pos_embed && (H_p != base_hp || W_p != base_wp);
            bool run_pos_interp_now = false;
            if (need_pos_interp && (cached_pos_h != H_p || cached_pos_w != W_p)) {
                b_pos_interp = kept([ctx.device newBufferWithLength:(size_t)S * D * 4 options:MTLResourceStorageModePrivate]);
                cached_pos_h = H_p;
                cached_pos_w = W_p;
                run_pos_interp_now = true;
            }
            if (!has_room(g_last_error)) return failed();
            std::memcpy([b_in_shared contents], input_ptr, in_bytes);

            // Command buffer management for 60 Hz UI guardrail (`layers_per_commit`)
            //   lpc == -1: the engine decides
            //   lpc == 0:  1 monolithic command buffer
            //   lpc > 0:   commit every lpc layers
            //   lpc == -2: interactive 60 Hz guardrail! Quarter-layer / per-DPT-stage slices
            //              with double-buffered 1-in-flight pacing (prev_cb wait before next commit)
            //              so uiQueue is NEVER blocked behind > 1 tiny (<= 2.2 ms) GPU slice!
            if (layers_per_commit == -1) layers_per_commit = tfmetal::layers_per_commit((double)M * D * (4.0 * D + 2.0 * cfg.mlp_dim + 2.0 * S), cfg.num_layers);
            bool split_half = (layers_per_commit == -2);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            // Keep serial compute dispatches in one encoder until a blit, fallback, or commit.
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
            auto try_gemm = [&](id<MTLBuffer> x, NSUInteger x_off, MPSMatrix* w,
                                id<MTLBuffer> out, NSUInteger out_off, int m, int n, int k,
                                tfmetal::M4Epi epi, bool has_bias = false, NSUInteger b_off = 0) {
                if (!m4.ready) return false;
                return m4.encode(begin_compute(), x, x_off, w.data, w.offset,
                                 weights.buf, b_off, has_bias, out, out_off,
                                 m, n, k, epi, 1.0f, false, false);
            };
            auto gemm = [&](id<MTLBuffer> x, NSUInteger x_off, int m, int k, MPSDataType dt_x,
                            MPSMatrix* w, int n, id<MTLBuffer> out, NSUInteger out_off,
                            MPSDataType dt_out, double alpha, double beta) {
                const auto epi = dt_out == MPSDataTypeFloat32
                    ? (beta == 1.0 ? tfmetal::M4_EPI_RESIDUAL : tfmetal::M4_EPI_FLOAT)
                    : tfmetal::M4_EPI_STORE;
                if (dt_x == cfg.storage() && try_gemm(x, x_off, w, out, out_off, m, n, k, epi)) return;
                close_compute();
                encode_mps_nt(cb, x, x_off, m, k, dt_x, w, n, out, out_off, dt_out, alpha, beta);
            };
            // Y = X * W^T + bias in FP16.
            auto project = [&](id<MTLBuffer> x, int m, int k, MPSMatrix* w, NSUInteger bias, int n, id<MTLBuffer> out) {
                if (try_gemm(x, 0, w, out, 0, m, n, k, tfmetal::M4_EPI_STORE, true, bias)) return;
                gemm(x, 0, m, k, MPSDataTypeFloat16, w, n, out, 0, MPSDataTypeFloat16, 1.0, 0.0);
                id<MTLComputeCommandEncoder> enc = begin_compute();
                encode_add_bias_f16(enc, out, bias, m, n);
                finish_compute(enc);
            };
            id<MTLCommandBuffer> prev_cb = nil;
            std::vector<id<MTLCommandBuffer>> sent_cbs;  // checked after the final wait (serial queue)
            auto flush_cb = [&]() {
                if (split_half && prev_cb) {
                    tfmetal::wait_until_done(prev_cb, false);
                    prev_cb = nil;
                }
                sent_cbs.push_back(cb);
                close_compute();
                [cb commit];
                if (split_half) prev_cb = cb;
                cb = [ctx.queue commandBuffer];
            };

            // -----------------------------------------------------------------
            // Stage 1: Patch Extraction + PatchEmbed GEMM + PosEmbed + PreLN/LN0
            // -----------------------------------------------------------------
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                if (run_pos_interp_now) {
                    PosInterpParams pip { base_hp, base_wp, H_p, W_p, D, cfg.has_cls_token };
                    [enc setComputePipelineState:pso_pos_interp];
                    [enc setBuffer:weights.buf offset:pos_embed atIndex:0];
                    [enc setBuffer:b_pos_interp offset:0 atIndex:1];
                    [enc setBytes:&pip length:sizeof(pip) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)S, 1)
                   threadsPerThreadgroup:MTLSizeMake(std::min(64, D), 4, 1)];
                }

                PatchExtractParams pep {
                    B, H, W, cfg.patch_size, H_p, W_p, cfg.patch_k_raw, cfg.patch_k_pad,
                    H_in, W_in,
                    cfg.norm_mean[0], cfg.norm_mean[1], cfg.norm_mean[2],
                    1.0f / cfg.norm_std[0], 1.0f / cfg.norm_std[1], 1.0f / cfg.norm_std[2],
                    cfg.patch_pad
                };
                [enc setComputePipelineState:(is_u8 ? pso_u8_patches : pso_nchw_patches)];
                [enc setBuffer:b_in_shared offset:0 atIndex:0];
                [enc setBuffer:b_patches offset:0 atIndex:1];
                [enc setBytes:&pep length:sizeof(pep) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)cfg.patch_k_pad, (NSUInteger)M_p, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                finish_compute(enc);
            }

            // PatchEmbed GEMM: [B*N_p, K_pad] storage * [D, K_pad]^T -> [B*N_p, D] fp32
            gemm(b_patches, 0, M_p, cfg.patch_k_pad, cfg.storage(),
                          m_patch_w, D, b_patch_out, 0, MPSDataTypeFloat32, 1.0, 0.0);

            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                EmbedAssembleParams eap { B, S, N_p, D, cfg.has_cls_token, cfg.has_patch_bias, cfg.num_register_tokens, cfg.has_pos_embed };
                [enc setComputePipelineState:pso_embed_asm];
                [enc setBuffer:b_patch_out offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:(cfg.has_patch_bias ? patch_b : 0) atIndex:1];
                [enc setBuffer:weights.buf offset:(cfg.has_cls_token ? cls_token : 0) atIndex:2];
                [enc setBuffer:weights.buf offset:(cfg.num_register_tokens > 0 ? reg_tokens : 0) atIndex:3];
                [enc setBuffer:(need_pos_interp ? b_pos_interp : weights.buf)
                        offset:(need_pos_interp ? 0 : (cfg.has_pos_embed ? pos_embed : 0)) atIndex:4];
                [enc setBuffer:b_res offset:0 atIndex:5];
                [enc setBytes:&eap length:sizeof(eap) atIndex:6];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)M, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                NSUInteger ln_tpg = (D >= 768) ? 256 : 128;
                NormParams np { M, D, cfg.ln_eps };
                if (cfg.has_pre_ln) {
                    [enc setComputePipelineState:pso_ln_inp];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pre_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:pre_ln_b atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }
                // Layer 0 LN1 -> b_xnorm (storage)
                [enc setComputePipelineState:pso_ln_encoder];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:layers[0].ln1_w atIndex:1];
                [enc setBuffer:weights.buf offset:layers[0].ln1_b atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&np length:sizeof(np) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                finish_compute(enc);
            }
            if (split_half) flush_cb();

            // -----------------------------------------------------------------
            // Stage 2: L Vision Transformer Encoder Blocks
            // -----------------------------------------------------------------
            NSUInteger ln_tpg = (D >= 768) ? 256 : 128;
            bool use_ls = (cfg.has_layerscale != 0);
            id<MTLComputePipelineState> pso_res_doln = use_ls ? pso_res_ln_ls_doln : pso_res_ln_nols_doln;
            id<MTLComputePipelineState> pso_res_noln = use_ls ? pso_res_ln_ls_noln : pso_res_ln_nols_noln;

            const auto fc1_act = cfg.act_type == ACT_GELU_QUICK ? tfmetal::M4_EPI_QUICK_GELU
                : (cfg.act_type == ACT_GELU_TANH ? tfmetal::M4_EPI_GELU_TANH : tfmetal::M4_EPI_GELU_EXACT);

            const bool class_only = !out_tokens && cfg.has_cls_token && S > 1 && D % 16 == 0 &&
                (cfg.head_type == HEAD_CLIP_PROJ || cfg.head_type == HEAD_VIT_CLS || cfg.head_type == HEAD_DINOV2);
            id<MTLBuffer> res = b_res, attended = b_attn;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerOffs& lo = layers[l];
                const bool last = class_only && l + 1 == cfg.num_layers;

                bool asked = false;
                if (last) {
                    int32_t *row = static_cast<int32_t*>([b_cls_rows contents]), *keys = row + cls_keys(B) / 4;
                    for (int b = 0; b < B; ++b) { row[b] = keys[2 * b] = b * S; keys[2 * b + 1] = S; }
                }
                if (last && has_few && S <= tfmetal::FewQueries::kMostKeys) {
                    // 2.1 + 2.2 for the class tokens: their queries, then the attention without the products of the keys and values
                    const NSUInteger part = (NSUInteger)D * D * 2, w = m_qkv_w[l].offset;
                    tfmetal::take_rows(begin_compute(), pso_take_rows, {b_xnorm}, {b_cls_rows}, B, D * 2, {b_tmp_d});
                    asked = try_gemm(b_tmp_d, 0, m_qkv_w[l], b_qkv, 0, B, D, D, tfmetal::M4_EPI_STORE, true, lo.qkv_b) &&
                        few.encode(begin_compute(), {B, cfg.num_heads, cfg.head_dim, D, 1.0f / std::sqrt((float)cfg.head_dim)}, {b_qkv}, {weights.buf, w + part},
                                   {weights.buf, w + 2 * part}, {weights.buf, lo.qkv_b + (NSUInteger)D * 8}, {b_xnorm}, {b_cls_rows, cls_keys(B)}, S, {}, {b_attn});
                }
                // 2.1 Fused QKV GEMM: [M, D] storage * [3*D, D]^T -> b_qkv [M, 3*D] storage (no bias; added in FlashAttn2!)
                if (!asked) gemm(b_xnorm, 0, M, D, cfg.storage(),
                                 m_qkv_w[l], 3 * D, b_qkv, 0, cfg.storage(), 1.0, 0.0);
                if (split_half && (size_t)M * D >= 400000) flush_cb();

                // 2.2 Optional DINOv3 fused QKV bias + 2D RoPE on patch tokens + FlashAttention-2
                if (!asked) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    id<MTLBuffer> attn_bias_buf = weights.buf;
                    NSUInteger attn_bias_off = lo.qkv_b;
                    if (cfg.has_rope_2d) {
                        int num_prefix = cfg.has_cls_token + cfg.num_register_tokens;
                        Rope2DParams rp { B, S, N_p, num_prefix, cfg.num_heads, cfg.head_dim };
                        int total_hd = cfg.num_heads * (cfg.head_dim / 2);
                        [enc setComputePipelineState:pso_rope2d_qkv];
                        [enc setBuffer:b_qkv offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:lo.qkv_b atIndex:1];
                        [enc setBuffer:b_rope_cos offset:0 atIndex:2];
                        [enc setBuffer:b_rope_sin offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)total_hd, (NSUInteger)M, 1)
                       threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(total_hd, 64), (NSUInteger)std::min(M, 4), 1)];
                        attn_bias_buf = b_zero_qkv_bias;
                        attn_bias_off = 0;
                    }
                    encode_attention(enc, B, S, attn_bias_buf, attn_bias_off);
                    finish_compute(enc);
                }
                if (last) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    if (!asked) tfmetal::take_rows(enc, pso_take_rows, {b_attn}, {b_cls_rows}, B, D * (cfg.dino_fp32 ? 4 : 2), {b_xnorm});
                    tfmetal::take_rows(enc, pso_take_rows, {b_res}, {b_cls_rows}, B, D * 4, {b_cls_res});
                    finish_compute(enc);
                    if (!asked) attended = b_xnorm;
                    res = b_cls_res;
                    M = B;
                }

                // 2.3 Output Projection GEMM
                bool attn_bias_fused = !use_ls && try_gemm(attended, 0, m_out_w[l], res, 0, M, D, D,
                                                            tfmetal::M4_EPI_RESIDUAL, true, lo.out_b);
                if (use_ls) {
                    gemm(attended, 0, M, D, cfg.storage(),
                                  m_out_w[l], D, b_tmp_d, 0, cfg.storage(), 1.0, 0.0);
                } else if (!attn_bias_fused) {
                    // Accumulate directly into fp32 res (beta = 1.0!)
                    gemm(attended, 0, M, D, cfg.storage(),
                                  m_out_w[l], D, res, 0, MPSDataTypeFloat32, 1.0, 1.0);
                }

                // 2.4 Fused Residual (+ LayerScale1) + Bias + LN2 -> b_xnorm (storage)
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ResLnParams rlp { M, D, cfg.ln_eps, attn_bias_fused };
                    [enc setComputePipelineState:pso_res_doln];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:b_tmp_d offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:lo.out_b atIndex:2];
                    [enc setBuffer:weights.buf offset:(use_ls ? lo.ls1 : 0) atIndex:3];
                    [enc setBuffer:weights.buf offset:lo.ln2_w atIndex:4];
                    [enc setBuffer:weights.buf offset:lo.ln2_b atIndex:5];
                    [enc setBuffer:b_xnorm offset:0 atIndex:6];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];
                    finish_compute(enc);
                }
                if (split_half) flush_cb();

                // 2.5 MLP FC1 GEMM (standard or DINOv3 SwiGLU gated MLP)
                if (cfg.use_gated_mlp) {
                    gemm(b_xnorm, 0, M, D, cfg.storage(),
                         m_fc1_w[l], 2 * cfg.mlp_dim, b_mlp_gate, 0, cfg.storage(), 1.0, 0.0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    SwiGLUParams sp { M, cfg.mlp_dim };
                    [enc setComputePipelineState:pso_bias_swiglu];
                    [enc setBuffer:b_mlp_gate offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:lo.fc1_b atIndex:1];
                    [enc setBuffer:b_mlp offset:0 atIndex:2];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.mlp_dim / 4), (NSUInteger)M, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    finish_compute(enc);
                } else if (!try_gemm(b_xnorm, 0, m_fc1_w[l], b_mlp, 0, M, cfg.mlp_dim, D,
                                     fc1_act, true, lo.fc1_b)) {
                    gemm(b_xnorm, 0, M, D, cfg.storage(),
                         m_fc1_w[l], cfg.mlp_dim, b_mlp, 0, cfg.storage(), 1.0, 0.0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    BiasActParams bp { M, cfg.mlp_dim };
                    [enc setComputePipelineState:pso_bias_act];
                    [enc setBuffer:b_mlp offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:lo.fc1_b atIndex:1];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.mlp_dim / 4), (NSUInteger)M, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    finish_compute(enc);
                }
                if (split_half && (size_t)M * cfg.mlp_dim >= 1500000) flush_cb();

                // LayerScale is per channel and is applied by the residual kernel.
                bool ffn_bias_fused = !use_ls && try_gemm(b_mlp, 0, m_fc2_w[l], res, 0, M, D, cfg.mlp_dim,
                                                           tfmetal::M4_EPI_RESIDUAL, true, lo.fc2_b);
                if (use_ls) {
                    gemm(b_mlp, 0, M, cfg.mlp_dim, cfg.storage(),
                                  m_fc2_w[l], D, b_tmp_d, 0, cfg.storage(), 1.0, 0.0);
                } else if (!ffn_bias_fused) {
                    gemm(b_mlp, 0, M, cfg.mlp_dim, cfg.storage(),
                                  m_fc2_w[l], D, res, 0, MPSDataTypeFloat32, 1.0, 1.0);
                }

                // 2.8 Fused Residual (+ LayerScale2) + Bias (+ Next Layer's LN1 if l+1 < L!)
                bool has_next = (l + 1 < cfg.num_layers);
                int tap_stage = -1;
                if (cfg.head_type == HEAD_DPT_DEPTH) {
                    for (int s = 0; s < 4; ++s) {
                        if (cfg.dpt_tap_layers[s] == l) { tap_stage = s; break; }
                    }
                }
                if (!ffn_bias_fused || has_next || tap_stage >= 0) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ResLnParams rlp { M, D, cfg.ln_eps, ffn_bias_fused };
                    [enc setComputePipelineState:(has_next ? pso_res_doln : pso_res_noln)];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:b_tmp_d offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:lo.fc2_b atIndex:2];
                    [enc setBuffer:weights.buf offset:(use_ls ? lo.ls2 : 0) atIndex:3];
                    [enc setBuffer:weights.buf offset:(has_next ? layers[l + 1].ln1_w : 0) atIndex:4];
                    [enc setBuffer:weights.buf offset:(has_next ? layers[l + 1].ln1_b : 0) atIndex:5];
                    [enc setBuffer:b_xnorm offset:0 atIndex:6];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];

                    // Tap intermediate layer for Depth-Anything-V2 DPT neck (apply backbone.layernorm + drop CLS!)
                    if (tap_stage >= 0) {
                        ClsLnParams clp { B, S, D, cfg.ln_eps };
                        [enc setComputePipelineState:pso_dpt_tap_ln];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                        [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                        [enc setBuffer:b_dpt_tap[tap_stage] offset:0 atIndex:3];
                        [enc setBytes:&clp length:sizeof(clp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M_p, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                    finish_compute(enc);
                }

                // 60 Hz UI Guardrail commit slicing
                if (split_half) {
                    flush_cb();
                } else if (layers_per_commit > 0 && ((l + 1) % layers_per_commit == 0)) {
                    flush_cb();
                }
            }

            // -----------------------------------------------------------------
            // Stage 3: Task-Specific Head (CLIP / SigLIP MAP / DINOv2 / DPT!)
            // -----------------------------------------------------------------
            if (cfg.head_type == HEAD_CLIP_PROJ) {
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ClsLnParams clp { B, class_only ? 1 : S, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_cls_ln];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                    [enc setBuffer:b_cls_f16 offset:0 atIndex:3];
                    [enc setBuffer:(cfg.has_visual_proj ? b_cls_f32 : b_out_primary) offset:0 atIndex:4];
                    [enc setBytes:&clp length:sizeof(clp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    finish_compute(enc);
                }
                if (cfg.has_visual_proj) {
                    gemm(b_cls_f16, 0, B, D, MPSDataTypeFloat16,
                                  m_head_proj_w, cfg.proj_dim, b_out_primary, 0, MPSDataTypeFloat32, 1.0, 0.0);
                }
                if (l2_normalize) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    int out_d = cfg.has_visual_proj ? cfg.proj_dim : D;
                    ClsLnParams clp { B, 1, out_d, cfg.ln_eps };
                    [enc setComputePipelineState:pso_l2_norm];
                    [enc setBuffer:b_out_primary offset:0 atIndex:0];
                    [enc setBytes:&clp length:sizeof(clp) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    finish_compute(enc);
                }
                if (out_tokens) {
                    close_compute();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_res sourceOffset:0 toBuffer:b_out_tokens destinationOffset:0 size:(size_t)M * D * 4];
                    [blit endEncoding];
                }

            } else if (cfg.head_type == HEAD_VIT_CLS) {
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ClsLnParams clp { B, class_only ? 1 : S, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_cls_ln];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                    [enc setBuffer:b_cls_f16 offset:0 atIndex:3];
                    [enc setBuffer:b_cls_f32 offset:0 atIndex:4];
                    [enc setBytes:&clp length:sizeof(clp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    finish_compute(enc);
                }
                gemm(b_cls_f16, 0, B, D, MPSDataTypeFloat16,
                     m_head_proj_w, cfg.proj_dim_pad, b_proj_pad, 0, MPSDataTypeFloat32, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    SliceBiasParams sbp { B, cfg.proj_dim, cfg.proj_dim_pad, cfg.has_head_bias };
                    [enc setComputePipelineState:pso_slice_bias];
                    [enc setBuffer:b_proj_pad offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:(cfg.has_head_bias ? head_proj_b : 0) atIndex:1];
                    [enc setBuffer:b_out_primary offset:0 atIndex:2];
                    [enc setBytes:&sbp length:sizeof(sbp) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)cfg.proj_dim, (NSUInteger)B, 1)
                   threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(cfg.proj_dim, 64), (NSUInteger)std::min(B, 4), 1)];
                    finish_compute(enc);
                }
                if (out_tokens) {
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        NormParams np { M, D, cfg.ln_eps };
                        [enc setComputePipelineState:pso_ln_inp];
                        [enc setBuffer:b_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                        [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                        [enc setBytes:&np length:sizeof(np) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                        finish_compute(enc);
                    }
                    close_compute();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_res sourceOffset:0 toBuffer:b_out_tokens destinationOffset:0 size:(size_t)M * D * 4];
                    [blit endEncoding];
                }

            } else if (cfg.head_type == HEAD_SIGLIP_MAP) {
                // Apply post_layernorm to all tokens -> b_xnorm (fp16) (+ b_res in-place if out_tokens requested)
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    NormParams np { M, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_ln_encoder];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    if (out_tokens) {
                        [enc setComputePipelineState:pso_ln_inp];
                        [enc setBuffer:b_res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                        [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                        [enc setBytes:&np length:sizeof(np) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                    finish_compute(enc);
                }
                // KV projection: b_xnorm [M, D] * head.kv.w [2*D, D]^T -> b_qkv [M, 2*D] fp16
                gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                              m_head_kv_w, 2 * D, b_qkv, 0, MPSDataTypeFloat16, 1.0, 0.0);
                // MAP cross-attention: Q_probe [D] -> b_map_a [B, D] fp16
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ViTAttnParams ap { B, S, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim), 0 };
                    [enc setComputePipelineState:pso_siglip_map_attn];
                    [enc setBuffer:weights.buf offset:head_q_probe atIndex:0];
                    [enc setBuffer:b_qkv offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:head_kv_b atIndex:2];
                    [enc setBuffer:b_map_a offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg.num_heads, (NSUInteger)B, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    finish_compute(enc);
                }
                // head.out_proj: b_map_a [B, D] * head.out.w -> b_out_primary [B, D] fp32
                const bool out_bias_fused = try_gemm(b_map_a, 0, m_head_out_w, b_out_primary, 0,
                                                     B, D, D, tfmetal::M4_EPI_FLOAT, true, head_out_b);
                if (!out_bias_fused) {
                    gemm(b_map_a, 0, B, D, MPSDataTypeFloat16,
                         m_head_out_w, D, b_out_primary, 0, MPSDataTypeFloat32, 1.0, 0.0);
                }
                // LayerNorm produces the FP16 input to the MAP head's MLP.
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ResLnParams rlp { B, D, cfg.ln_eps, out_bias_fused };
                    [enc setComputePipelineState:pso_res_ln_nols_doln];
                    [enc setBuffer:b_out_primary offset:0 atIndex:0];
                    [enc setBuffer:b_map_a offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:head_out_b atIndex:2];
                    [enc setBuffer:weights.buf offset:0 atIndex:3];
                    [enc setBuffer:weights.buf offset:head_ln_w atIndex:4];
                    [enc setBuffer:weights.buf offset:head_ln_b atIndex:5];
                    [enc setBuffer:b_map_norm offset:0 atIndex:6];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(B, D), 1, 1)];
                    finish_compute(enc);
                }
                if (!try_gemm(b_map_norm, 0, m_head_fc1_w, b_map_mlp, 0, B, cfg.mlp_dim, D,
                              fc1_act, true, head_fc1_b)) {
                    gemm(b_map_norm, 0, B, D, MPSDataTypeFloat16,
                         m_head_fc1_w, cfg.mlp_dim, b_map_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    BiasActParams bp { B, cfg.mlp_dim };
                    [enc setComputePipelineState:pso_bias_act];
                    [enc setBuffer:b_map_mlp offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:head_fc1_b atIndex:1];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.mlp_dim / 4), (NSUInteger)B, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, std::min(4, B), 1)];
                    finish_compute(enc);
                }
                if (!try_gemm(b_map_mlp, 0, m_head_fc2_w, b_out_primary, 0, B, D, cfg.mlp_dim,
                              tfmetal::M4_EPI_RESIDUAL, true, head_fc2_b)) {
                    gemm(b_map_mlp, 0, B, cfg.mlp_dim, MPSDataTypeFloat16,
                         m_head_fc2_w, D, b_out_primary, 0, MPSDataTypeFloat32, 1.0, 1.0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ResLnParams rlp { B, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_res_ln_nols_noln];
                    [enc setBuffer:b_out_primary offset:0 atIndex:0];
                    [enc setBuffer:b_map_a offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:head_fc2_b atIndex:2];
                    [enc setBuffer:weights.buf offset:0 atIndex:3];
                    [enc setBuffer:weights.buf offset:0 atIndex:4];
                    [enc setBuffer:weights.buf offset:0 atIndex:5];
                    [enc setBuffer:b_map_norm offset:0 atIndex:6];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(B, D), 1, 1)];
                    finish_compute(enc);
                }
                if (l2_normalize) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ClsLnParams clp { B, 1, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_l2_norm];
                    [enc setBuffer:b_out_primary offset:0 atIndex:0];
                    [enc setBytes:&clp length:sizeof(clp) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    finish_compute(enc);
                }
                if (out_tokens) {
                    close_compute();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_res sourceOffset:0 toBuffer:b_out_tokens destinationOffset:0 size:(size_t)M * D * 4];
                    [blit endEncoding];
                }

            } else if (cfg.head_type == HEAD_DINOV2) {
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    NormParams np { M, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_ln_inp];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];

                    ClsLnParams clp { B, class_only ? 1 : S, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_gather_cls];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:b_out_primary offset:0 atIndex:1];
                    [enc setBytes:&clp length:sizeof(clp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)B, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, std::min(4, B), 1)];

                    if (l2_normalize) {
                        [enc setComputePipelineState:pso_l2_norm];
                        [enc setBuffer:b_out_primary offset:0 atIndex:0];
                        [enc setBytes:&clp length:sizeof(clp) atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    finish_compute(enc);
                }
                if (out_tokens) {
                    close_compute();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:b_res sourceOffset:0 toBuffer:b_out_tokens destinationOffset:0 size:(size_t)M * D * 4];
                    [blit endEncoding];
                }

            } else if (cfg.head_type == HEAD_VITPOSE) {
                // Simple decoder ReLU -> 4x bilinear -> 3x3 conv, commuted: project the
                // 9 conv taps at token resolution, then upsample and sum shifted taps.
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    NormParams np { M, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_pose_ln_relu];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&np length:sizeof(np) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    finish_compute(enc);
                }
                gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                     m_pose_tap_w, cfg.pose_rows, b_pose_proj, 0, MPSDataTypeFloat32, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PoseHeadParams php { B, H_p, W_p, cfg.pose_joints, cfg.pose_rows, cfg.pose_scale };
                    [enc setComputePipelineState:pso_pose_taps];
                    [enc setBuffer:b_pose_proj offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pose_tap_b atIndex:1];
                    [enc setBuffer:b_out_primary offset:0 atIndex:2];
                    [enc setBytes:&php length:sizeof(php) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(W_p * cfg.pose_scale), (NSUInteger)(H_p * cfg.pose_scale),
                                                     (NSUInteger)(B * cfg.pose_joints))
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    finish_compute(enc);
                }

            } else if (cfg.head_type == HEAD_DPT_DEPTH) {
                // -------------------------------------------------------------
                // Full 100% Bare-Metal Depth-Anything-V2 DPT Neck + Depth Head!
                // -------------------------------------------------------------
                int F = cfg.dpt_fusion_dim;     // 64
                int HD = cfg.dpt_head_dim;      // 32
                int H_st[4] = { 4 * H_p, 2 * H_p, H_p, (H_p + 1) / 2 };
                int W_st[4] = { 4 * W_p, 2 * W_p, W_p, (W_p + 1) / 2 };

                // --- Reassemble Stage 0 (factor=4, C=48) -> b_dpt_feat[0] (148x148x64) ---
                {
                    int C0 = cfg.dpt_neck_dims[0];
                    project(b_dpt_tap[0], M_p, D, m_dpt_reasm_proj_w[0], dpt_reasm_proj_b[0], C0, b_dpt_a);
                    gemm(b_dpt_a, 0, M_p, C0, MPSDataTypeFloat16,
                                  m_dpt_reasm0_res_w, 16 * C0, b_dpt_b, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        UnshuffleParams up { B, H_p, W_p, C0, 4 };
                        [enc setComputePipelineState:pso_dpt_unshuffle];
                        [enc setBuffer:b_dpt_b offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:dpt_reasm0_res_b atIndex:1];
                        [enc setBuffer:b_dpt_a offset:0 atIndex:2];
                        [enc setBytes:&up length:sizeof(up) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(C0 / 4), (NSUInteger)W_st[0], (NSUInteger)(B * H_st[0]))
                       threadsPerThreadgroup:MTLSizeMake(std::min(16, C0 / 4), 16, 1)];
                        encode_dpt_conv3x3(enc, pso_dpt_neck[0], b_dpt_a, dpt_neck_conv_w[0], 0,
                                           nil, nil, b_dpt_feat[0], B, H_st[0], W_st[0], C0, F);
                        finish_compute(enc);
                    }
                    if (layers_per_commit != 0) flush_cb();
                }

                // --- Reassemble Stage 1 (factor=2, C=96) -> b_dpt_feat[1] (74x74x64) ---
                {
                    int C1 = cfg.dpt_neck_dims[1];
                    project(b_dpt_tap[1], M_p, D, m_dpt_reasm_proj_w[1], dpt_reasm_proj_b[1], C1, b_dpt_a);
                    gemm(b_dpt_a, 0, M_p, C1, MPSDataTypeFloat16,
                                  m_dpt_reasm1_res_w, 4 * C1, b_dpt_b, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        UnshuffleParams up { B, H_p, W_p, C1, 2 };
                        [enc setComputePipelineState:pso_dpt_unshuffle];
                        [enc setBuffer:b_dpt_b offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:dpt_reasm1_res_b atIndex:1];
                        [enc setBuffer:b_dpt_a offset:0 atIndex:2];
                        [enc setBytes:&up length:sizeof(up) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(C1 / 4), (NSUInteger)W_st[1], (NSUInteger)(B * H_st[1]))
                       threadsPerThreadgroup:MTLSizeMake(std::min(16, C1 / 4), 16, 1)];
                        encode_dpt_conv3x3(enc, pso_dpt_neck[1], b_dpt_a, dpt_neck_conv_w[1], 0,
                                           nil, nil, b_dpt_feat[1], B, H_st[1], W_st[1], C1, F);
                        finish_compute(enc);
                    }
                    if (layers_per_commit != 0) flush_cb();
                }

                // --- Reassemble Stage 2 (factor=1, C=192) -> b_dpt_feat[2] (37x37x64) ---
                {
                    int C2 = cfg.dpt_neck_dims[2];
                    project(b_dpt_tap[2], M_p, D, m_dpt_reasm_proj_w[2], dpt_reasm_proj_b[2], C2, b_dpt_a);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        encode_dpt_conv3x3(enc, pso_dpt_neck[2], b_dpt_a, dpt_neck_conv_w[2], 0,
                                           nil, nil, b_dpt_feat[2], B, H_st[2], W_st[2], C2, F);
                        finish_compute(enc);
                    }
                }

                // --- Reassemble Stage 3 (factor=0.5, s=2, C=384) -> b_dpt_feat[3] (19x19x64) ---
                {
                    int C3 = cfg.dpt_neck_dims[3];
                    int M3 = B * H_st[3] * W_st[3];
                    project(b_dpt_tap[3], M_p, D, m_dpt_reasm_proj_w[3], dpt_reasm_proj_b[3], C3, b_dpt_a);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        Im2ColS2Params ip { B, H_p, W_p, H_st[3], W_st[3], C3 };
                        [enc setComputePipelineState:pso_dpt_im2col_s2];
                        [enc setBuffer:b_dpt_a offset:0 atIndex:0];
                        [enc setBuffer:b_dpt_col offset:0 atIndex:1];
                        [enc setBytes:&ip length:sizeof(ip) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(9 * C3 / 4), (NSUInteger)W_st[3], (NSUInteger)(B * H_st[3]))
                       threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        finish_compute(enc);
                    }
                    project(b_dpt_col, M3, 9 * C3, m_dpt_reasm3_res_w, dpt_reasm3_res_b, C3, b_dpt_b);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        encode_dpt_conv3x3(enc, pso_dpt_neck[3], b_dpt_b, dpt_neck_conv_w[3], 0,
                                           nil, nil, b_dpt_feat[3], B, H_st[3], W_st[3], C3, F);
                        finish_compute(enc);
                    }
                    if (layers_per_commit != 0) flush_cb();
                }

                // --- Feature Fusion Stage (f = 0..3, deepest stage 3 -> stage 0) ---
                for (int f = 0; f < 4; ++f) {
                    int s_cur = 3 - f;
                    int H_c = H_st[s_cur], W_c = W_st[s_cur];
                    int H_nxt = (f < 3) ? H_st[s_cur - 1] : (2 * H_st[0]);
                    int W_nxt = (f < 3) ? W_st[s_cur - 1] : (2 * W_st[0]);
                    const FuseOffs& fo = dpt_fuse[f];

                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        if (f == 0) {
                            // First fusion layer: no residual_layer1, only residual_layer2(feat[3])
                            encode_dpt_conv3x3(enc, pso_dpt_conv_pre, b_dpt_feat[3], fo.r2_c1_w, fo.r2_c1_b,
                                               nil, nil, b_dpt_a, B, H_c, W_c, F, F);
                            encode_dpt_conv3x3(enc, pso_dpt_conv_pre_r1, b_dpt_a, fo.r2_c2_w, fo.r2_c2_b,
                                               b_dpt_feat[3], nil, b_dpt_b, B, H_c, W_c, F, F);
                        } else {
                            // residual_layer1(feat[s_cur]) + fused -> b_dpt_b
                            encode_dpt_conv3x3(enc, pso_dpt_conv_pre, b_dpt_feat[s_cur], fo.r1_c1_w, fo.r1_c1_b,
                                               nil, nil, b_dpt_a, B, H_c, W_c, F, F);
                            encode_dpt_conv3x3(enc, pso_dpt_conv_pre_r2, b_dpt_a, fo.r1_c2_w, fo.r1_c2_b,
                                               b_dpt_feat[s_cur], b_dpt_fused, b_dpt_b, B, H_c, W_c, F, F);
                            if (split_half && f >= 2) {
                                finish_compute(enc);
                                flush_cb();
                                enc = begin_compute();
                            }
                            // residual_layer2(b_dpt_b) -> b_dpt_fused
                            encode_dpt_conv3x3(enc, pso_dpt_conv_pre, b_dpt_b, fo.r2_c1_w, fo.r2_c1_b,
                                               nil, nil, b_dpt_a, B, H_c, W_c, F, F);
                            encode_dpt_conv3x3(enc, pso_dpt_conv_pre_r1, b_dpt_a, fo.r2_c2_w, fo.r2_c2_b,
                                               b_dpt_b, nil, b_dpt_fused, B, H_c, W_c, F, F);
                            if (split_half && f >= 2) {
                                finish_compute(enc);
                                flush_cb();
                                enc = begin_compute();
                            }
                        }
                        finish_compute(enc);
                    }
                    // The projection of a pixel and the mean of four pixels change places, so that the smaller map is projected.
                    project(f == 0 ? b_dpt_b : b_dpt_fused, B * H_c * W_c, F, m_dpt_fuse_proj_w[f], fo.proj_b, F, b_dpt_a);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        encode_bilinear_ac(enc, b_dpt_a, b_dpt_fused, B, H_c, W_c, H_nxt, W_nxt, F);
                        finish_compute(enc);
                    }
                    if (layers_per_commit != 0) flush_cb();
                }

                // --- Depth Estimation Head ---
                {
                    int H_f = 2 * H_st[0], W_f = 2 * W_st[0]; // 296 x 296
                    int C_mid = F / 2;                        // 32
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        encode_dpt_conv3x3(enc, pso_dpt_conv_bias, b_dpt_fused, dpt_head_c1_w, dpt_head_c1_b,
                                           nil, nil, b_dpt_a, B, H_f, W_f, F, C_mid);
                        encode_bilinear_ac(enc, b_dpt_a, b_dpt_b, B, H_f, W_f, H, W, C_mid);
                        finish_compute(enc);
                    }
                    if (layers_per_commit != 0) flush_cb();
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        const DepthEndParams end { cfg.dpt_is_metric, cfg.dpt_max_depth };
                        if (HD == 32) {
                            const Conv3x3Params h23 { B, H, W, C_mid, HD };
                            [enc setBuffer:b_dpt_b offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:dpt_head_c2_w atIndex:1];
                            [enc setBuffer:weights.buf offset:dpt_head_c2_b atIndex:2];
                            [enc setBuffer:weights.buf offset:dpt_head_c3_w atIndex:3];
                            [enc setBuffer:weights.buf offset:dpt_head_c3_b atIndex:4];
                            [enc setBuffer:b_out_primary offset:0 atIndex:5];
                            [enc setBytes:&h23 length:sizeof(h23) atIndex:6];
                            [enc setBuffer:b_dpt_zeros offset:0 atIndex:7];
                            [enc setBytes:&end length:sizeof(end) atIndex:8];
                            tfmetal::dispatch_blocks(enc, pso_dpt_head23, {2, 4, 0, 1, false}, B * H * W, HD);
                        } else {
                            encode_dpt_conv3x3(enc, pso_dpt_conv_bias_relu, b_dpt_b, dpt_head_c2_w, dpt_head_c2_b,
                                               nil, nil, b_dpt_a, B, H, W, C_mid, HD);
                            DepthHead3Params hp { B, H, W, HD };
                            [enc setComputePipelineState:pso_dpt_head3];
                            [enc setBuffer:b_dpt_a offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:dpt_head_c3_w atIndex:1];
                            [enc setBuffer:weights.buf offset:dpt_head_c3_b atIndex:2];
                            [enc setBuffer:b_out_primary offset:0 atIndex:3];
                            [enc setBytes:&hp length:sizeof(hp) atIndex:4];
                            [enc setBytes:&end length:sizeof(end) atIndex:5];
                            [enc dispatchThreads:MTLSizeMake((NSUInteger)W, (NSUInteger)(B * H), 1)
                           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        }
                        finish_compute(enc);
                    }
                }
            }

            // Final commit & wait
            if (split_half && prev_cb) {
                tfmetal::wait_until_done(prev_cb, false);
                prev_cb = nil;
            }
            close_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);
            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* cerr = [cb error];
                g_last_error = cerr ? std::string([[cerr localizedDescription] UTF8String]) : "Metal command buffer failed";
                return failed();
            }
            for (id<MTLCommandBuffer> s : sent_cbs)
                if (tfmetal::cb_failed(s, g_last_error)) return failed();

            if (out_primary) {
                std::memcpy(out_primary, [b_out_primary contents], primary_elems * sizeof(float));
            }
            if (out_tokens && has_tokens()) {
                std::memcpy(out_tokens, [b_out_tokens contents], (size_t)B * S * D * sizeof(float));
            }
            return 0;
        }
    }

    // `lengths`, if not null: how many tokens each text has. No token looks at those behind them.
    int run_forward_tokens(
        const int32_t* input_ids,
        const int32_t* pool_indices,
        const int32_t* lengths,
        int B, int S,
        int l2_normalize,
        int layers_per_commit,
        float* out_primary,
        float* out_tokens,
        double* out_ms_total)
    {
        auto t_outer = std::chrono::steady_clock::now();
        if (!cfg.is_text || B <= 0 || S <= 0) {
            g_last_error = "Invalid text tower input dimensions or engine is not a text tower";
            return -1;
        }
        const bool hides = lengths && std::any_of(lengths, lengths + B, [&](int32_t n) { return n < S; });
        if (hides && (std::any_of(lengths, lengths + B, [](int32_t n) { return n < 1; }) || !attention_pipeline(B, S, true))) {
            g_last_error = "A text without tokens or a head size without a kernel for texts of different lengths";
            return -1;
        }
        @autoreleasepool {
            int D = cfg.hidden_dim;
            int M = B * S;
            size_t in_bytes = (size_t)M * sizeof(int32_t);
            ensure_input_buf(in_bytes);
            if (hides && (!b_text_mask || b_text_mask.length < in_bytes)) {
                b_text_mask = kept([ctx.device newBufferWithLength:in_bytes options:MTLResourceStorageModeShared]);
            }

            int has_pool_idx = (pool_indices != nullptr) ? 1 : 0;
            if (has_pool_idx) {
                size_t pb = std::max<size_t>((size_t)B * sizeof(int32_t), 4096);
                if (pb > cap_pool_idx_bytes) {
                    b_pool_idx_shared = kept([ctx.device newBufferWithLength:pb options:MTLResourceStorageModeShared]);
                    cap_pool_idx_bytes = pb;
                }
            } else if (!b_pool_idx_shared) {
                b_pool_idx_shared = kept([ctx.device newBufferWithLength:4096 options:MTLResourceStorageModeShared]);
                cap_pool_idx_bytes = 4096;
            }

            ensure_vit_workspace(B, 1, 1, S);
            int out_d = cfg.has_visual_proj ? cfg.proj_dim : D;
            size_t primary_elems = (size_t)B * out_d;
            ensure_output_primary(primary_elems * sizeof(float));
            if (out_tokens) ensure_output_tokens((size_t)M * D * sizeof(float));
            if (!has_room(g_last_error)) return failed();
            std::memcpy([b_in_shared contents], input_ids, in_bytes);
            if (hides) {
                int32_t* wanted = (int32_t*)[b_text_mask contents];
                for (int b = 0; b < B; ++b) for (int s = 0; s < S; ++s) *wanted++ = s < lengths[b];
            }
            if (has_pool_idx) std::memcpy([b_pool_idx_shared contents], pool_indices, (size_t)B * sizeof(int32_t));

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
                if (compute) { [compute endEncoding]; compute = nil; }
            };
            auto try_gemm = [&](id<MTLBuffer> x, NSUInteger x_off, MPSMatrix* w,
                                id<MTLBuffer> out, NSUInteger out_off, int m, int n, int k,
                                tfmetal::M4Epi epi, bool has_bias = false, NSUInteger b_off = 0) {
                if (!m4.ready) return false;
                return m4.encode(begin_compute(), x, x_off, w.data, w.offset,
                                 weights.buf, b_off, has_bias, out, out_off,
                                 m, n, k, epi, 1.0f, false, false);
            };
            auto gemm = [&](id<MTLBuffer> x, NSUInteger x_off, int m, int k, MPSDataType dt_x,
                            MPSMatrix* w, int n, id<MTLBuffer> out, NSUInteger out_off,
                            MPSDataType dt_out, double alpha, double beta) {
                const auto epi = dt_out == MPSDataTypeFloat32
                    ? (beta == 1.0 ? tfmetal::M4_EPI_RESIDUAL : tfmetal::M4_EPI_FLOAT)
                    : tfmetal::M4_EPI_STORE;
                if (dt_x == MPSDataTypeFloat16 && try_gemm(x, x_off, w, out, out_off, m, n, k, epi)) return;
                close_compute();
                encode_mps_nt(cb, x, x_off, m, k, dt_x, w, n, out, out_off, dt_out, alpha, beta);
            };

            NSUInteger ln_tpg = (D >= 768) ? 256 : 128;
            const auto fc1_act = cfg.act_type == ACT_GELU_QUICK ? tfmetal::M4_EPI_QUICK_GELU
                : (cfg.act_type == ACT_GELU_TANH ? tfmetal::M4_EPI_GELU_TANH : tfmetal::M4_EPI_GELU_EXACT);

            // Stage 1: Fused Token + Pos Embed + Layer 0 LN1
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                TextEmbedParams tep { B, S, D, cfg.vocab_size, cfg.max_pos, cfg.ln_eps };
                [enc setComputePipelineState:pso_text_embed_ln];
                [enc setBuffer:b_in_shared offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:tok_embed atIndex:1];
                [enc setBuffer:weights.buf offset:pos_embed atIndex:2];
                [enc setBuffer:weights.buf offset:layers[0].ln1_w atIndex:3];
                [enc setBuffer:weights.buf offset:layers[0].ln1_b atIndex:4];
                [enc setBuffer:b_res offset:0 atIndex:5];
                [enc setBuffer:b_xnorm offset:0 atIndex:6];
                [enc setBytes:&tep length:sizeof(tep) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                finish_compute(enc);
            }

            // Stage 2: Transformer Layers (Causal CLIP or Bidirectional SigLIP)
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerOffs& lo = layers[l];
                gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16, m_qkv_w[l], 3 * D, b_qkv, 0, MPSDataTypeFloat16, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    encode_attention(enc, B, S, weights.buf, lo.qkv_b, hides);
                    finish_compute(enc);
                }
                bool attn_bias_fused = try_gemm(b_attn, 0, m_out_w[l], b_res, 0, M, D, D,
                                                tfmetal::M4_EPI_RESIDUAL, true, lo.out_b);
                if (!attn_bias_fused) {
                    gemm(b_attn, 0, M, D, MPSDataTypeFloat16, m_out_w[l], D, b_res, 0, MPSDataTypeFloat32, 1.0, 1.0);
                }
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ResLnParams rlp { M, D, cfg.ln_eps, attn_bias_fused };
                    [enc setComputePipelineState:pso_res_ln_nols_doln];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:b_tmp_d offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:lo.out_b atIndex:2];
                    [enc setBuffer:weights.buf offset:0 atIndex:3];
                    [enc setBuffer:weights.buf offset:lo.ln2_w atIndex:4];
                    [enc setBuffer:weights.buf offset:lo.ln2_b atIndex:5];
                    [enc setBuffer:b_xnorm offset:0 atIndex:6];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];
                    finish_compute(enc);
                }
                if (!try_gemm(b_xnorm, 0, m_fc1_w[l], b_mlp, 0, M, cfg.mlp_dim, D, fc1_act, true, lo.fc1_b)) {
                    gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16, m_fc1_w[l], cfg.mlp_dim, b_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    BiasActParams bp { M, cfg.mlp_dim };
                    [enc setComputePipelineState:pso_bias_act];
                    [enc setBuffer:b_mlp offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:lo.fc1_b atIndex:1];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.mlp_dim / 4), (NSUInteger)M, 1)
                   threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    finish_compute(enc);
                }
                bool ffn_bias_fused = try_gemm(b_mlp, 0, m_fc2_w[l], b_res, 0, M, D, cfg.mlp_dim,
                                               tfmetal::M4_EPI_RESIDUAL, true, lo.fc2_b);
                if (!ffn_bias_fused) {
                    gemm(b_mlp, 0, M, cfg.mlp_dim, MPSDataTypeFloat16, m_fc2_w[l], D, b_res, 0, MPSDataTypeFloat32, 1.0, 1.0);
                }
                bool has_next = (l + 1 < cfg.num_layers);
                if (!ffn_bias_fused || has_next) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ResLnParams rlp { M, D, cfg.ln_eps, ffn_bias_fused };
                    [enc setComputePipelineState:(has_next ? pso_res_ln_nols_doln : pso_res_ln_nols_noln)];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:b_tmp_d offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:lo.fc2_b atIndex:2];
                    [enc setBuffer:weights.buf offset:0 atIndex:3];
                    [enc setBuffer:weights.buf offset:(has_next ? layers[l + 1].ln1_w : 0) atIndex:4];
                    [enc setBuffer:weights.buf offset:(has_next ? layers[l + 1].ln1_b : 0) atIndex:5];
                    [enc setBuffer:b_xnorm offset:0 atIndex:6];
                    [enc setBytes:&rlp length:sizeof(rlp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];
                    finish_compute(enc);
                }
                (void)layers_per_commit;
            }

            // Stage 3: Text Pool + Post-LN + Optional Projection + Optional Bias + Optional L2 Norm
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                PoolLnParams plp { B, S, D, cfg.text_pool_mode, cfg.eos_token_id, cfg.ln_eps };
                [enc setComputePipelineState:pso_pool_ln];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:b_in_shared offset:0 atIndex:1];
                [enc setBuffer:b_pool_idx_shared offset:0 atIndex:2];
                [enc setBuffer:weights.buf offset:post_ln_w atIndex:3];
                [enc setBuffer:weights.buf offset:post_ln_b atIndex:4];
                [enc setBuffer:b_cls_f16 offset:0 atIndex:5];
                [enc setBuffer:(cfg.has_visual_proj ? b_cls_f32 : b_out_primary) offset:0 atIndex:6];
                [enc setBytes:&plp length:sizeof(plp) atIndex:7];
                [enc setBytes:&has_pool_idx length:sizeof(has_pool_idx) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                finish_compute(enc);
            }
            if (cfg.has_visual_proj) {
                gemm(b_cls_f16, 0, B, D, MPSDataTypeFloat16,
                     m_head_proj_w, cfg.proj_dim_pad, b_proj_pad, 0, MPSDataTypeFloat32, 1.0, 0.0);
                id<MTLComputeCommandEncoder> enc = begin_compute();
                SliceBiasParams sbp { B, cfg.proj_dim, cfg.proj_dim_pad, cfg.has_head_bias };
                [enc setComputePipelineState:pso_slice_bias];
                [enc setBuffer:b_proj_pad offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:(cfg.has_head_bias ? head_proj_b : 0) atIndex:1];
                [enc setBuffer:b_out_primary offset:0 atIndex:2];
                [enc setBytes:&sbp length:sizeof(sbp) atIndex:3];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)cfg.proj_dim, (NSUInteger)B, 1)
               threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(cfg.proj_dim, 64), (NSUInteger)std::min(B, 4), 1)];
                finish_compute(enc);
            }
            if (l2_normalize) {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                ClsLnParams clp { B, 1, out_d, cfg.ln_eps };
                [enc setComputePipelineState:pso_l2_norm];
                [enc setBuffer:b_out_primary offset:0 atIndex:0];
                [enc setBytes:&clp length:sizeof(clp) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                finish_compute(enc);
            }
            if (out_tokens) {
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    NormParams np { M, D, cfg.ln_eps };
                    [enc setComputePipelineState:pso_ln_inp];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:post_ln_w atIndex:1];
                    [enc setBuffer:weights.buf offset:post_ln_b atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    finish_compute(enc);
                }
                close_compute();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_res sourceOffset:0 toBuffer:b_out_tokens destinationOffset:0 size:(size_t)M * D * 4];
                [blit endEncoding];
            }

            close_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);
            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* cerr = [cb error];
                g_last_error = cerr ? std::string([[cerr localizedDescription] UTF8String]) : "Metal command buffer failed";
                return failed();
            }
            if (out_primary) std::memcpy(out_primary, [b_out_primary contents], primary_elems * sizeof(float));
            if (out_tokens) std::memcpy(out_tokens, [b_out_tokens contents], (size_t)M * D * sizeof(float));
            if (out_ms_total) {
                *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
            }
            return 0;
        }
    }
};

} // namespace

// =========================================================================
// C-ABI Exports
// =========================================================================
extern "C" {

const char* tf_vit_last_error() {
    return g_last_error.c_str();
}

void tf_vit_destroy(void* handle);
void* tf_vit_create(const char* common_msl_path, const char* vit_msl_path, const char* tfw_path) {
    @autoreleasepool {
        g_last_error.clear();
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path";
            return nullptr;
        }
        auto* eng = new ViTEngine();

        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "vit");
        std::string p_vit    = tfmetal::resolve_shader_path(vit_msl_path, "tf_vit.metal", "vit");
        std::string combined = read_text_file(p_vit.c_str());
        if (combined.empty()) {
            g_last_error = "Failed to read MSL source files";
            delete eng;
            return nullptr;
        }
        std::string tfw_s(tfw_path);
        if (!parse_tfw_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) {
            delete eng;
            return nullptr;
        }
        if (eng->cfg.dino_fp32) combined = "#define TF_VIT_FP32 1\n" + combined;
        if (!tfmetal::add_shaders(combined, {"tf_metal_attn.metal", "tf_metal_blocks.metal", "tf_metal_query.metal"}, g_last_error, p_common)) {
            delete eng;
            return nullptr;
        }
        uint64_t h = fnv1a64(combined);
        char arch_buf[64];
        snprintf(arch_buf, sizeof(arch_buf), "vit_%016llx.metallib", (unsigned long long)h);

        if (!tfmetal::init_context(eng->ctx, combined, tfmetal::archive_cache_path(arch_buf))) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }

        if (!tfmetal::mmap_weights(eng->ctx, tfw_s, eng->weights)) {
            g_last_error = eng->ctx.last_error;
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        const TFViTConfig& c = eng->cfg;
        int D = c.hidden_dim;

        if (c.dino_fp32 && !eng->valid_fp32_projections()) {
            g_last_error = "Missing or out-of-range DINOv2 FP32 projection";
            tf_vit_destroy(eng);
            return nullptr;
        }
        auto projection = [eng](const std::string& name) {
            return eng->off(eng->cfg.dino_fp32 ? name + "_f32" : name);
        };
        auto off_if = [eng](int enabled, const char* k) { return enabled ? eng->off(k) : eng->off_opt(k); };
        if (c.is_text) {
            eng->tok_embed = eng->off("tok_embed");
            eng->pos_embed = eng->off("pos_embed");
        } else {
            eng->patch_w    = projection("patch.w");
            eng->patch_b    = off_if(c.has_patch_bias, "patch.b");
            eng->cls_token  = off_if(c.has_cls_token, "cls_token");
            eng->reg_tokens = off_if(c.num_register_tokens > 0, "reg_tokens");
            eng->pos_embed  = off_if(c.has_pos_embed, "pos_embed");
            eng->m_patch_w  = eng->wrap_w(eng->patch_w, D, c.patch_k_pad);
        }
        eng->pre_ln_w  = off_if(c.has_pre_ln, "pre_ln.w");
        eng->pre_ln_b  = off_if(c.has_pre_ln, "pre_ln.b");
        eng->post_ln_w = off_if(c.has_post_ln, "post_ln.w");
        eng->post_ln_b = off_if(c.has_post_ln, "post_ln.b");

        eng->layers.resize(c.num_layers);
        eng->m_qkv_w.resize(c.num_layers);
        eng->m_out_w.resize(c.num_layers);
        eng->m_fc1_w.resize(c.num_layers);
        eng->m_fc2_w.resize(c.num_layers);

        int fc1_rows = c.use_gated_mlp ? (2 * c.mlp_dim) : c.mlp_dim;
        for (int i = 0; i < c.num_layers; ++i) {
            std::string lp = "L" + std::to_string(i) + ".";
            LayerOffs& lo = eng->layers[i];
            lo.ln1_w = eng->off(lp + "ln1.w"); lo.ln1_b = eng->off(lp + "ln1.b");
            lo.qkv_w = projection(lp + "qkv.w"); lo.qkv_b = eng->off(lp + "qkv.b");
            lo.out_w = projection(lp + "out.w"); lo.out_b = eng->off(lp + "out.b");
            lo.ls1   = c.has_layerscale ? eng->off(lp + "ls1") : eng->off_opt(lp + "ls1");
            lo.ln2_w = eng->off(lp + "ln2.w"); lo.ln2_b = eng->off(lp + "ln2.b");
            lo.fc1_w = projection(lp + "fc1.w"); lo.fc1_b = eng->off(lp + "fc1.b");
            lo.fc2_w = projection(lp + "fc2.w"); lo.fc2_b = eng->off(lp + "fc2.b");
            lo.ls2   = c.has_layerscale ? eng->off(lp + "ls2") : eng->off_opt(lp + "ls2");

            eng->m_qkv_w[i] = eng->wrap_w(lo.qkv_w, 3 * D, D);
            eng->m_out_w[i] = eng->wrap_w(lo.out_w, D, D);
            eng->m_fc1_w[i] = eng->wrap_w(lo.fc1_w, fc1_rows, D);
            eng->m_fc2_w[i] = eng->wrap_w(lo.fc2_w, D, c.mlp_dim);
        }

        if ((c.head_type == HEAD_CLIP_PROJ || c.head_type == HEAD_VIT_CLS || c.head_type == HEAD_TEXT_POOL) && c.has_visual_proj) {
            eng->head_proj_w   = eng->off("head.proj.w");
            int rows_p = (c.head_type == HEAD_VIT_CLS || c.head_type == HEAD_TEXT_POOL) ? c.proj_dim_pad : c.proj_dim;
            eng->m_head_proj_w = eng->wrap_w(eng->head_proj_w, rows_p, D);
            eng->head_proj_b   = off_if(c.has_head_bias, "head.proj.b");
        } else if (c.head_type == HEAD_SIGLIP_MAP) {
            eng->head_q_probe = eng->off("head.q_probe");
            eng->head_kv_w    = eng->off("head.kv.w");  eng->head_kv_b  = eng->off("head.kv.b");
            eng->head_out_w   = eng->off("head.out.w"); eng->head_out_b = eng->off("head.out.b");
            eng->head_ln_w    = eng->off("head.ln.w");  eng->head_ln_b  = eng->off("head.ln.b");
            eng->head_fc1_w   = eng->off("head.fc1.w"); eng->head_fc1_b = eng->off("head.fc1.b");
            eng->head_fc2_w   = eng->off("head.fc2.w"); eng->head_fc2_b = eng->off("head.fc2.b");
            eng->m_head_kv_w  = eng->wrap_w(eng->head_kv_w, 2 * D, D);
            eng->m_head_out_w = eng->wrap_w(eng->head_out_w, D, D);
            eng->m_head_fc1_w = eng->wrap_w(eng->head_fc1_w, c.mlp_dim, D);
            eng->m_head_fc2_w = eng->wrap_w(eng->head_fc2_w, D, c.mlp_dim);
        } else if (c.head_type == HEAD_VITPOSE) {
            eng->pose_tap_w   = eng->off("head.tap.w");
            eng->pose_tap_b   = eng->off("head.tap.b");
            eng->m_pose_tap_w = eng->wrap_w(eng->pose_tap_w, c.pose_rows, D);
        } else if (c.head_type == HEAD_DPT_DEPTH) {
            for (int s = 0; s < 4; ++s) {
                std::string rp = "dpt.reasm" + std::to_string(s) + ".";
                eng->dpt_reasm_proj_w[s] = eng->off(rp + "proj.w");
                eng->dpt_reasm_proj_b[s] = eng->off(rp + "proj.b");
                eng->m_dpt_reasm_proj_w[s] = eng->wrap_w(eng->dpt_reasm_proj_w[s], c.dpt_neck_dims[s], D);
                eng->dpt_neck_conv_w[s] = eng->off("dpt.neck_conv" + std::to_string(s) + ".w");
            }
            eng->dpt_reasm0_res_w = eng->off("dpt.reasm0.resize.w");
            eng->dpt_reasm0_res_b = eng->off("dpt.reasm0.resize.b");
            eng->m_dpt_reasm0_res_w = eng->wrap_w(eng->dpt_reasm0_res_w, 16 * c.dpt_neck_dims[0], c.dpt_neck_dims[0]);

            eng->dpt_reasm1_res_w = eng->off("dpt.reasm1.resize.w");
            eng->dpt_reasm1_res_b = eng->off("dpt.reasm1.resize.b");
            eng->m_dpt_reasm1_res_w = eng->wrap_w(eng->dpt_reasm1_res_w, 4 * c.dpt_neck_dims[1], c.dpt_neck_dims[1]);

            eng->dpt_reasm3_res_w = eng->off("dpt.reasm3.resize.w");
            eng->dpt_reasm3_res_b = eng->off("dpt.reasm3.resize.b");
            eng->m_dpt_reasm3_res_w = eng->wrap_w(eng->dpt_reasm3_res_w, c.dpt_neck_dims[3], 9 * c.dpt_neck_dims[3]);

            for (int f = 0; f < 4; ++f) {
                std::string fp = "dpt.fuse" + std::to_string(f) + ".";
                FuseOffs& fo = eng->dpt_fuse[f];
                fo.r1_c1_w = eng->off(fp + "r1.c1.w"); fo.r1_c1_b = eng->off(fp + "r1.c1.b");
                fo.r1_c2_w = eng->off(fp + "r1.c2.w"); fo.r1_c2_b = eng->off(fp + "r1.c2.b");
                fo.r2_c1_w = eng->off(fp + "r2.c1.w"); fo.r2_c1_b = eng->off(fp + "r2.c1.b");
                fo.r2_c2_w = eng->off(fp + "r2.c2.w"); fo.r2_c2_b = eng->off(fp + "r2.c2.b");
                fo.proj_w  = eng->off(fp + "proj.w");  fo.proj_b  = eng->off(fp + "proj.b");
                eng->m_dpt_fuse_proj_w[f] = eng->wrap_w(fo.proj_w, c.dpt_fusion_dim, c.dpt_fusion_dim);
            }
            eng->dpt_head_c1_w = eng->off("dpt.head.conv1.w"); eng->dpt_head_c1_b = eng->off("dpt.head.conv1.b");
            eng->dpt_head_c2_w = eng->off("dpt.head.conv2.w"); eng->dpt_head_c2_b = eng->off("dpt.head.conv2.b");
            eng->dpt_head_c3_w = eng->off("dpt.head.conv3.w"); eng->dpt_head_c3_b = eng->off("dpt.head.conv3.b");
        }

        // Build compute pipelines (cached via MTLBinaryArchive!)
        eng->pso_nchw_patches = make_vit_pso(eng->ctx, @"vit_nchw_to_patches_f16");
        eng->pso_u8_patches   = make_vit_pso(eng->ctx, @"vit_rgb_u8_to_patches_f16");
        eng->pso_pos_interp   = make_vit_pso(eng->ctx, @"vit_interp_pos_embed_f32");
        eng->pso_embed_asm    = make_vit_pso(eng->ctx, @"vit_embed_assemble_f32");
        eng->pso_ln_encoder       = make_vit_pso(eng->ctx, c.dino_fp32 ? @"vit_layernorm_fp32" : @"layernorm_f32_to_f16");
        eng->pso_ln_inp       = make_vit_pso(eng->ctx, @"layernorm_f32_inplace");
        eng->pso_flash_attn_gen  = make_vit_pso(eng->ctx, @"vit_flash_attn2_generic");

        eng->pso_res_ln_nols_doln = make_vit_pso(eng->ctx, @"vit_res_bias_ln", {{11, true, 0, false}, {12, true, 0, true}});
        eng->pso_res_ln_nols_noln = make_vit_pso(eng->ctx, @"vit_res_bias_ln", {{11, true, 0, false}, {12, true, 0, false}});
        eng->pso_res_ln_ls_doln   = make_vit_pso(eng->ctx, @"vit_res_bias_ln", {{11, true, 0, true},  {12, true, 0, true}});
        eng->pso_res_ln_ls_noln   = make_vit_pso(eng->ctx, @"vit_res_bias_ln", {{11, true, 0, true},  {12, true, 0, false}});

        eng->pso_bias_act     = make_vit_pso(eng->ctx, @"vit_bias_act_f16", {{10, false, c.act_type, false}});
        eng->pso_add_bias_f16 = make_vit_pso(eng->ctx, @"vit_add_bias_f16");
        eng->pso_cls_ln       = make_vit_pso(eng->ctx, @"vit_cls_ln_f32_to_f16");
        eng->pso_l2_norm      = make_vit_pso(eng->ctx, @"vit_l2_norm_f32");
        eng->pso_gather_cls   = make_vit_pso(eng->ctx, @"vit_gather_cls_f32");
        eng->pso_take_rows    = make_vit_pso(eng->ctx, @"query_rows");
        eng->pso_siglip_map_attn = make_vit_pso(eng->ctx, @"vit_siglip_map_attn_f16");
        eng->pso_text_embed_ln = make_vit_pso(eng->ctx, @"vit_text_embed_ln_f32_to_f16");
        eng->pso_rope2d_qkv    = make_vit_pso(eng->ctx, @"vit_apply_rope2d_qkv_f16");
        eng->pso_bias_swiglu   = make_vit_pso(eng->ctx, @"vit_bias_swiglu_f16");
        eng->pso_pool_ln       = make_vit_pso(eng->ctx, @"vit_pool_ln_f32_to_f16");
        eng->pso_slice_bias    = make_vit_pso(eng->ctx, @"vit_slice_bias_f32");
        if (c.has_rope_2d) {
            std::vector<float> zeros(3 * D, 0.0f);
            eng->b_zero_qkv_bias = eng->kept([eng->ctx.device newBufferWithBytes:zeros.data()
                                                                          length:zeros.size() * sizeof(float)
                                                                         options:MTLResourceStorageModeShared]);
        }

        if (c.head_type == HEAD_DPT_DEPTH) {
            eng->pso_dpt_tap_ln    = make_vit_pso(eng->ctx, @"dpt_tap_ln_nocls_f32_to_f16");
            eng->pso_dpt_unshuffle = make_vit_pso(eng->ctx, @"dpt_pixel_unshuffle_bias_f16");
            eng->pso_dpt_im2col_s2 = make_vit_pso(eng->ctx, @"dpt_im2col_s2_f16");
            auto conv = [eng](int C, bool pre, bool bias, bool post, int res) {
                return make_vit_pso(eng->ctx, C % 32 ? @"dpt_conv3x3_4x2x2" : @"dpt_conv3x3_3x2x4",
                                    {{13, true, 0, pre}, {14, true, 0, bias}, {15, true, 0, post}, {16, false, res, false}});
            };
            const int F = c.dpt_fusion_dim;
            for (int s = 0; s < 4; ++s) eng->pso_dpt_neck[s] = conv(c.dpt_neck_dims[s], false, false, false, 0);
            eng->pso_dpt_conv_bias      = conv(F, false, true, false, 0);
            eng->pso_dpt_conv_bias_relu = conv(F / 2, false, true, true, 0);
            eng->pso_dpt_conv_pre       = conv(F, true, true, false, 0);
            eng->pso_dpt_conv_pre_r1    = conv(F, true, true, false, 1);
            eng->pso_dpt_conv_pre_r2    = conv(F, true, true, false, 2);
            eng->pso_dpt_bilinear       = make_vit_pso(eng->ctx, @"dpt_bilinear_ac_f16");
            eng->pso_dpt_head23         = make_vit_pso(eng->ctx, F / 2 % 32 ? @"dpt_head_conv23_2" : @"dpt_head_conv23_4", {{13, true, 0, false}});
            eng->pso_dpt_head3          = make_vit_pso(eng->ctx, @"dpt_head_conv3_f32");
        }

        bool depth_head_ok = true;
        if (c.head_type == HEAD_DPT_DEPTH) {
            const int F = c.dpt_fusion_dim;
            int widest = F;
            depth_head_ok = F > 0 && F % 32 == 0;
            for (int C : c.dpt_neck_dims) {
                depth_head_ok = depth_head_ok && C > 0 && C % 16 == 0;
                widest = std::max(widest, C);
            }
            eng->b_dpt_zeros = eng->kept([eng->ctx.device newBufferWithLength:(size_t)widest * 2 options:MTLResourceStorageModeShared]);
            for (id<MTLComputePipelineState> pso : {eng->pso_dpt_neck[0], eng->pso_dpt_neck[1], eng->pso_dpt_neck[2], eng->pso_dpt_neck[3], eng->pso_dpt_conv_bias, eng->pso_dpt_conv_bias_relu,
                                                    eng->pso_dpt_conv_pre, eng->pso_dpt_conv_pre_r1, eng->pso_dpt_conv_pre_r2, eng->pso_dpt_bilinear, eng->pso_dpt_head23, eng->pso_dpt_head3})
                depth_head_ok = depth_head_ok && pso;
            if (!depth_head_ok && eng->ctx.last_error.empty()) eng->ctx.last_error = "Unsupported numbers of channels in the depth head";
        }

        bool pose_head_ok = true;
        if (c.head_type == HEAD_VITPOSE) {
            eng->pso_pose_ln_relu = make_vit_pso(eng->ctx, @"vitpose_ln_relu_f32_to_f16");
            eng->pso_pose_taps    = make_vit_pso(eng->ctx, @"vitpose_tap_upsample_f32");
            pose_head_ok = eng->pso_pose_ln_relu && eng->pso_pose_taps &&
                           c.pose_joints > 0 && c.pose_rows >= 9 * c.pose_joints && c.pose_scale > 0;
            if (!pose_head_ok && eng->ctx.last_error.empty())
                eng->ctx.last_error = "Invalid ViTPose head geometry in .tfw.json";
        }

        if (!eng->pso_ln_encoder || !eng->pso_flash_attn_gen || !eng->pso_embed_asm ||
            !eng->pso_pos_interp || !eng->pso_ln_inp || !eng->pso_res_ln_ls_doln ||
            !eng->pso_res_ln_ls_noln || !eng->pso_gather_cls ||
            !eng->pso_nchw_patches || !eng->pso_bias_act || !eng->pso_take_rows || !pose_head_ok || !depth_head_ok) {
            g_last_error = eng->ctx.last_error;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }

        eng->m4.fp32 = c.dino_fp32;
        eng->m4.init(eng->ctx);
        eng->has_few = eng->m4.ready && !c.dino_fp32 && !c.has_rope_2d && !c.is_causal && eng->few.init(eng->ctx, c.head_dim, c.hidden_dim, false, true);
        tfmetal::save_archive(eng->ctx);
        if (!eng->has_room(g_last_error)) {
            tf_vit_destroy(eng);
            return nullptr;
        }
        if (!eng->missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_vit_destroy(eng);
            return nullptr;
        }
        return (void*)eng;
    }
}

void tf_vit_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = (ViTEngine*)handle;
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_vit_get_info(
    void* handle,
    int* out_head_type, int* out_patch_size,
    int* out_default_h, int* out_default_w,
    int* out_hidden_dim, int* out_proj_dim,
    int* out_num_layers, int* out_num_heads)
{
    if (!handle) return -1;
    auto* eng = (ViTEngine*)handle;
    if (out_head_type)  *out_head_type  = eng->cfg.head_type;
    if (out_patch_size) *out_patch_size = eng->cfg.patch_size;
    if (out_default_h)  *out_default_h  = eng->cfg.default_img_h;
    if (out_default_w)  *out_default_w  = eng->cfg.default_img_w;
    if (out_hidden_dim) *out_hidden_dim = eng->cfg.hidden_dim;
    bool use_proj = (eng->cfg.head_type == HEAD_CLIP_PROJ || eng->cfg.head_type == HEAD_VIT_CLS || eng->cfg.head_type == HEAD_TEXT_POOL)
                    && eng->cfg.has_visual_proj;
    if (out_proj_dim)   *out_proj_dim   = use_proj ? eng->cfg.proj_dim : eng->cfg.hidden_dim;
    if (out_num_layers) *out_num_layers = eng->cfg.num_layers;
    if (out_num_heads)  *out_num_heads  = eng->cfg.num_heads;
    return 0;
}

int tf_vit_forward_f32(
    void* handle,
    const float* pixel_values_nchw,
    int B, int H, int W,
    int l2_normalize,
    int layers_per_commit,
    float* out_primary,
    float* out_tokens,
    double* out_ms_total)
{
    if (!handle || !pixel_values_nchw) { g_last_error = "Null handle or input"; return -1; }
    return ((ViTEngine*)handle)->run_forward(false, pixel_values_nchw, B, H, W, H, W,
                                             l2_normalize, layers_per_commit, out_primary, out_tokens, out_ms_total);
}

int tf_vit_forward_rgb_u8(
    void* handle,
    const uint8_t* rgb_u8,
    int B, int H_in, int W_in,
    int target_H, int target_W,
    int l2_normalize,
    int layers_per_commit,
    float* out_primary,
    float* out_tokens,
    double* out_ms_total)
{
    if (!handle || !rgb_u8) { g_last_error = "Null handle or input"; return -1; }
    auto* eng = (ViTEngine*)handle;
    int tH = (target_H > 0) ? target_H : eng->cfg.default_img_h;
    int tW = (target_W > 0) ? target_W : eng->cfg.default_img_w;
    return eng->run_forward(true, rgb_u8, B, H_in, W_in, tH, tW,
                            l2_normalize, layers_per_commit, out_primary, out_tokens, out_ms_total);
}

// Whether the text tower can leave out the padding of shorter texts.
int tf_vit_takes_lengths(void* handle) {
    return handle && ((ViTEngine*)handle)->attention_pipeline(2, 2, true) != nil;
}

// `lengths`, if not null: the tokens of each text before its padding, at least 1 (see tf_vit_takes_lengths).
int tf_vit_forward_tokens_i32(
    void* handle,
    const int32_t* input_ids,
    const int32_t* pool_indices,
    const int32_t* lengths,
    int B, int S,
    int l2_normalize,
    int layers_per_commit,
    float* out_primary,
    float* out_tokens,
    double* out_ms_total)
{
    if (!handle || !input_ids) { g_last_error = "Null handle or input_ids"; return -1; }
    return ((ViTEngine*)handle)->run_forward_tokens(
        input_ids, pool_indices, lengths, B, S, l2_normalize, layers_per_commit, out_primary, out_tokens, out_ms_total);
}

} // extern "C"
