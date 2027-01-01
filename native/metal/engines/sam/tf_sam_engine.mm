// SPDX-License-Identifier: MIT
// tinyfused bare-Metal SAM (Segment Anything ViT-B) C-ABI Engine (ObjC++)
// Zero PyTorch / MLX / CoreML dependencies — macOS Metal + MetalPerformanceShaders + Foundation only.
//
// Features:
//   - Zero-copy page-aligned mmap `.tfw` weights -> MTLBuffer (cold load < 100 ms!)
//   - Persistent auto-hashed MTLBinaryArchive PSO cache
//   - Full GPU pipeline: PIL-matched antialiased resize + normalize + patch-pack ->
//     MPSMatrixMultiplication (FP16xFP16->FP32 residual) + Steel simdgroup_half8x8 RelPos
//     FlashAttention-2 (both Windowed 14x14 & Global 64x64, ZERO 4096x4096 DRAM matrix!) ->
//     Neck -> cached GPU image embedding -> FP32 PromptEncoder + TwoWayTransformer MaskDecoder
//     + two-step exact bilinear PostprocessMasks.
//   - Configurable layers_per_commit (lpc=0, 1, -2, -3) for 60 Hz UI guardrail (< 4 ms p99 rise).

#import "tf_metal_core.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct SamResizeParams {
    int in_h, in_w;
    int out_h, out_w;
    int is_bgr;
    int pad0;
};

struct SamNormParams {
    int M, D;
    float eps;
    int flag;
};

struct SamLinearParams {
    int M, N, K;
    int flags;
};

struct SamBilinearParams {
    int in_h, in_w;
    int out_h, out_w;
    int grid_h, grid_w;
    int c_off, n_ch;
    int return_logits;
    int pad0;
};

struct ViTBlockWeights {
    bool is_global = false;
    NSUInteger norm1_w = 0, norm1_b = 0;
    NSUInteger qkv_w = 0, qkv_b = 0;
    NSUInteger rel_h = 0, rel_w = 0, rel_hw = 0;
    NSUInteger proj_w = 0, proj_b = 0;
    NSUInteger norm2_w = 0, norm2_b = 0;
    NSUInteger mlp1_w = 0, mlp1_b = 0;
    NSUInteger mlp2_w = 0, mlp2_b = 0;
    MPSMatrix* m_qkv   = nil;
    MPSMatrix* m_rel_hw= nil;
    MPSMatrix* m_proj  = nil;
    MPSMatrix* m_mlp1  = nil;
    MPSMatrix* m_mlp2  = nil;
};

struct DecAttnWeights {
    NSUInteger qw = 0, qb = 0;
    NSUInteger kw = 0, kb = 0;
    NSUInteger vw = 0, vb = 0;
    NSUInteger ow = 0, ob = 0;
    MPSMatrix* m_q = nil;
    MPSMatrix* m_k = nil;
    MPSMatrix* m_v = nil;
    MPSMatrix* m_o = nil;
};

struct DecLayerWeights {
    DecAttnWeights sa;
    NSUInteger norm1_w = 0, norm1_b = 0;
    DecAttnWeights t2i;
    NSUInteger norm2_w = 0, norm2_b = 0;
    NSUInteger mlp_w1 = 0, mlp_b1 = 0, mlp_w2 = 0, mlp_b2 = 0;
    NSUInteger norm3_w = 0, norm3_b = 0;
    DecAttnWeights i2t;
    NSUInteger norm4_w = 0, norm4_b = 0;
};

static uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

static thread_local std::string g_last_error;

static void get_preprocess_shape(int orig_h, int orig_w, int& out_h, int& out_w) {
    double scale = 1024.0 / (double)std::max(orig_h, orig_w);
    out_h = (int)((double)orig_h * scale + 0.5);
    out_w = (int)((double)orig_w * scale + 0.5);
}

struct SamEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;
    tfmetal::MappedWeights weights;
    std::unordered_map<std::string, NSUInteger> offsets;

    // Encoder weights
    NSUInteger enc_patch_w = 0, enc_patch_pos_bias = 0;
    MPSMatrix* m_patch_w = nil;
    int enc_dim = 768, enc_heads = 12, enc_head_dim = 64, enc_mlp_dim = 3072;
    std::vector<ViTBlockWeights> blocks;
    NSUInteger neck_c0_w = 0, neck_ln1_w = 0, neck_ln1_b = 0;
    NSUInteger neck_c2_w = 0, neck_ln3_w = 0, neck_ln3_b = 0;
    MPSMatrix* m_neck_c0 = nil;
    MPSMatrix* m_neck_c2 = nil;

    id<MTLComputePipelineState> pso_pack_decoder = nil;
    id<MTLBuffer> m4_dec_weights = nil, m4_dec_input = nil;
    std::unordered_map<NSUInteger, NSUInteger> m4_dec_offsets;

    // PromptEncoder weights
    NSUInteger pe_gaussian = 0, pe_dense = 0, pe_points = 0, pe_no_mask = 0;
    NSUInteger pe_mc0_w = 0, pe_mc0_b = 0, pe_mln1_w = 0, pe_mln1_b = 0;
    NSUInteger pe_mc3_w = 0, pe_mc3_b = 0, pe_mln4_w = 0, pe_mln4_b = 0;
    NSUInteger pe_mc6_w = 0, pe_mc6_b = 0;

    // MaskDecoder weights (all fp32)
    NSUInteger dec_iou_mask_tok = 0;
    DecLayerWeights dec_layers[2];
    DecAttnWeights dec_final_t2i;
    NSUInteger dec_norm_final_w = 0, dec_norm_final_b = 0;
    NSUInteger dec_up0_w = 0, dec_up0_b = 0, dec_up1_w = 0, dec_up1_b = 0;
    NSUInteger dec_up3_w = 0, dec_up3_b = 0;
    MPSMatrix* m_dec_up0 = nil;
    MPSMatrix* m_dec_up3 = nil;
    NSUInteger dec_hyper_w[4][3], dec_hyper_b[4][3];
    NSUInteger dec_iou_w[3], dec_iou_b[3];

    // Pipelines
    id<MTLComputePipelineState> pso_resize_h = nil;
    id<MTLComputePipelineState> pso_resize_v_norm_patch = nil;
    id<MTLComputePipelineState> pso_norm_patch_chw = nil;
    id<MTLComputePipelineState> pso_add_pos_ln = nil;
    id<MTLComputePipelineState> pso_add_bias_ln = nil;
    id<MTLComputePipelineState> pso_add_bias_f16 = nil;
    id<MTLComputePipelineState> pso_ln_f32 = nil;
    id<MTLComputePipelineState> pso_gelu_bias = nil;
    id<MTLComputePipelineState> pso_qkv_global = nil;
    id<MTLComputePipelineState> pso_qkv_window = nil;
    id<MTLComputePipelineState> pso_flash_global = nil;
    id<MTLComputePipelineState> pso_flash_window = nil;
    id<MTLComputePipelineState> pso_im2col_3x3 = nil;
    id<MTLComputePipelineState> pso_linear_f32 = nil;
    id<MTLComputePipelineState> pso_add_bias_res_f32 = nil;
    id<MTLComputePipelineState> pso_vec_add_f32 = nil;
    id<MTLComputePipelineState> pso_add_no_mask = nil;
    id<MTLComputePipelineState> pso_mask_c0 = nil;
    id<MTLComputePipelineState> pso_mask_c3 = nil;
    id<MTLComputePipelineState> pso_mask_c6 = nil;
    id<MTLComputePipelineState> pso_dec_sa = nil;
    id<MTLComputePipelineState> pso_dec_t2i = nil;
    id<MTLComputePipelineState> pso_dec_i2t = nil;
    id<MTLComputePipelineState> pso_up0 = nil;
    id<MTLComputePipelineState> pso_up1 = nil;
    id<MTLComputePipelineState> pso_hyper_dot = nil;
    id<MTLComputePipelineState> pso_bilin1 = nil;
    id<MTLComputePipelineState> pso_bilin2_f32 = nil;
    id<MTLComputePipelineState> pso_bilin2_bool = nil;

    // Static MPS ops for Encoder
    MPSMatrixMultiplication* mm_patch = nil;      // [4096, 768] x [768, 768]^T -> f32 (beta=0)
    MPSMatrixMultiplication* mm_qkv = nil;        // [4096, 768] x [2304, 768]^T -> f16 (beta=0)
    MPSMatrixMultiplication* mm_rel_hw = nil;     // [49152, 64] x [256, 64]^T -> f16 (beta=0)
    MPSMatrixMultiplication* mm_proj_res = nil;   // [4096, 768] x [768, 768]^T + res -> f32 (beta=1)
    MPSMatrixMultiplication* mm_mlp1 = nil;       // [4096, 768] x [3072, 768]^T -> f16 (beta=0)
    MPSMatrixMultiplication* mm_mlp2_res = nil;   // [4096, 3072] x [768, 3072]^T + res -> f32 (beta=1)
    MPSMatrixMultiplication* mm_neck0 = nil;      // [4096, 768] x [256, 768]^T -> f32 (beta=0)
    MPSMatrixMultiplication* mm_neck2 = nil;      // [4096, 2304] x [256, 2304]^T -> f32 (beta=0)

    // Static MPS ops for MaskDecoder (FP32)
    // Per-shape residual and projection kernels for ViT-H's interactive MPS slices.
    std::unordered_map<const void*, MPSMatrixMultiplication*> mps_image_slices;

    MPSMatrixMultiplication* mm_dec_4096_256_128 = nil; // [4096, 256] x [128, 256]^T -> f32 (beta=0)
    MPSMatrixMultiplication* mm_dec_4096_128_256_res = nil; // [4096, 128] x [256, 128]^T + keys -> f32 (beta=1)
    MPSMatrixMultiplication* mm_dec_up0 = nil;    // [4096, 256] x [256, 256]^T -> f32 (beta=0)
    MPSMatrixMultiplication* mm_dec_up3 = nil;    // [16384, 64] x [128, 64]^T -> f32 (beta=0)

    // Private Encoder Scratch Buffers (static sizes!)
    id<MTLBuffer> b_patch_in = nil;   // [4096, 768] f16 (6.3 MB)
    id<MTLBuffer> b_res = nil;        // [4096, 768] f32 (12.6 MB)
    id<MTLBuffer> b_xnorm = nil;      // [4096, 768] f16 (6.3 MB)
    id<MTLBuffer> b_mlp = nil;        // [4096, 3072] f16 (25.2 MB) — also holds QKV [4096, 2304] & im2col [4096, 2304]!
    id<MTLBuffer> b_q = nil;          // max(12*4096, 300*196)*64 f16 = 7.53 MB
    id<MTLBuffer> b_k = nil;          // 7.53 MB
    id<MTLBuffer> b_v = nil;          // 7.53 MB
    id<MTLBuffer> b_attn_out = nil;   // [4096, 768] f16 (6.3 MB)
    id<MTLBuffer> b_neck_a = nil;     // [4096, 256] f32 (4.2 MB)
    id<MTLBuffer> b_neck_b = nil;     // [4096, 256] f16 (2.1 MB)
    id<MTLBuffer> b_img_emb = nil;    // [4096, 256] f32 (4.2 MB, Shared for fast get_image_embedding & Private-like GPU read)

    // Pre-built MPSMatrix wrappers for Encoder scratch buffers
    MPSMatrix *m_patch_in = nil, *m_res = nil, *m_xnorm = nil;
    MPSMatrix *m_qkv_out = nil, *m_q_flat = nil, *m_rel_hw_out = nil;
    MPSMatrix *m_attn_out = nil, *m_mlp_buf = nil;
    MPSMatrix *m_neck_a = nil, *m_im2col = nil, *m_img_emb = nil;

    // Dynamic input/output staging buffers
    id<MTLBuffer> b_in_img = nil;     // Shared: raw uint8 HWC or float CHW
    id<MTLBuffer> b_tmp_img = nil;    // Private: float [in_h, out_w, 3]
    id<MTLBuffer> b_out_masks = nil;  // Shared: final postprocessed masks

    // Decoder scratch buffers (all FP32, static up to max_tok = 256)
    static constexpr int kMaxTok = 256;
    id<MTLBuffer> b_tok_pe = nil;     // Shared [kMaxTok, 256]
    id<MTLBuffer> b_q_tok = nil;      // Private [kMaxTok, 256]
    id<MTLBuffer> b_tok_a = nil;      // Private [kMaxTok, 256]
    id<MTLBuffer> b_tok_b = nil;      // Private [kMaxTok, 256]
    id<MTLBuffer> b_tok_c = nil;      // Private [kMaxTok, 256]
    id<MTLBuffer> b_tok_d = nil;      // Private [kMaxTok, 256]
    id<MTLBuffer> b_tok_mlp = nil;    // Private [kMaxTok, 2048]
    id<MTLBuffer> b_keys = nil;       // Private [4096, 256]
    id<MTLBuffer> b_keys_pe = nil;    // Private [4096, 256]
    id<MTLBuffer> b_img_128_a = nil;  // Private [4096, 128]
    id<MTLBuffer> b_img_128_b = nil;  // Private [4096, 128]
    id<MTLBuffer> b_img_128_c = nil;  // Private [4096, 128]
    id<MTLBuffer> b_up0_raw = nil;    // Private [4096, 256]
    id<MTLBuffer> b_up0 = nil;        // Private [16384, 64]
    id<MTLBuffer> b_up1_raw = nil;    // Private [16384, 128]
    id<MTLBuffer> b_up1 = nil;        // Private [65536, 32]
    id<MTLBuffer> b_hyper_h0 = nil;   // Private [256]
    id<MTLBuffer> b_hyper_h1 = nil;   // Private [256]
    id<MTLBuffer> b_hyper_in = nil;   // Private [4, 32]
    id<MTLBuffer> b_low_res = nil;    // Shared [4, 256, 256]
    id<MTLBuffer> b_iou_out = nil;    // Shared [4]
    id<MTLBuffer> b_mid_masks = nil;  // Private [3, 1024, 1024] (12.6 MB max)
    // Optional mask_input scratch
    id<MTLBuffer> b_mask_in = nil;    // Shared [256, 256]
    id<MTLBuffer> b_mask_c0 = nil;    // Private [128, 128, 4]
    id<MTLBuffer> b_mask_c3 = nil;    // Private [64, 64, 16]

    // Pre-built MPSMatrix wrappers for Decoder (FP32)
    MPSMatrix *m_keys = nil, *m_keys_pe = nil;
    MPSMatrix *m_img_128_a = nil, *m_img_128_b = nil, *m_img_128_c = nil;
    MPSMatrix *m_up0_raw = nil, *m_up0 = nil, *m_up1_raw = nil;

    // Cached image state
    bool has_image = false;
    int orig_h = 0, orig_w = 0;
    int in_h = 0, in_w = 0;

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    MPSMatrix* wrap_buf(id<MTLBuffer> buf, NSUInteger offset, int rows, int cols, MPSDataType dt) {
        NSUInteger rb = (NSUInteger)cols * (dt == MPSDataTypeFloat16 ? sizeof(uint16_t) : sizeof(float));
        MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                       columns:(NSUInteger)cols
                                                                      rowBytes:rb
                                                                      dataType:dt];
        return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:d];
    }

    MPSMatrix* wrap_w_f16(NSUInteger offset, int rows, int cols) {
        return wrap_buf(weights.buf, offset, rows, cols, MPSDataTypeFloat16);
    }

    MPSMatrix* wrap_w_f32(NSUInteger offset, int rows, int cols) {
        return wrap_buf(weights.buf, offset, rows, cols, MPSDataTypeFloat32);
    }

    bool parse_json_offsets(const std::string& json_path) {
        @autoreleasepool {
            NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:json_path.c_str()]];
            if (!data) { g_last_error = "Cannot read tfw json: " + json_path; return false; }
            NSError* err = nil;
            NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
            if (!root || ![root isKindOfClass:[NSDictionary class]]) {
                g_last_error = "Invalid tfw json";
                return false;
            }
            NSDictionary* tensors = root[@"tensors"];
            if (!tensors) { g_last_error = "Missing tensors in tfw json"; return false; }
            for (NSString* key in tensors) {
                NSDictionary* info = tensors[key];
                offsets[std::string([key UTF8String])] = (NSUInteger)[info[@"offset"] unsignedLongLongValue];
            }
            NSDictionary* config = root[@"config"];
            auto get_dim = [&](NSString* key, int fallback) {
                NSNumber* value = config[key];
                return value ? value.intValue : fallback;
            };
            enc_dim = get_dim(@"embed_dim", 768);
            enc_heads = get_dim(@"num_heads", 12);
            enc_head_dim = get_dim(@"head_dim", 64);
            enc_mlp_dim = get_dim(@"mlp_dim", 3072);
            int depth = get_dim(@"depth", 12);
            if (enc_heads < 1 || enc_heads > 20 || (enc_head_dim != 64 && enc_head_dim != 80) ||
                enc_dim != enc_heads * enc_head_dim ||
                enc_mlp_dim != 4 * enc_dim || depth < 1 || depth > 32 ||
                get_dim(@"patch_size", 16) != 16 ||
                get_dim(@"grid_h", 64) != 64 || get_dim(@"grid_w", 64) != 64 ||
                (get_dim(@"window_size", 14) != 14 && get_dim(@"window_size", 14) != 0)) {
                g_last_error = "Unsupported SAM image encoder geometry";
                return false;
            }
            blocks.resize(depth);
            NSArray* gidxs = config[@"global_attn_indexes"];
            if (gidxs) {
                for (NSNumber* num in gidxs) {
                    int idx = [num intValue];
                    if (idx >= 0 && idx < depth) blocks[idx].is_global = true;
                }
            } else {
                for (int i = 2; i < depth; i += 3) blocks[i].is_global = true;
            }
            return true;
        }
    }

    bool init(const char* sam_msl_path, const char* tfw_path) {
        @autoreleasepool {
            if (!tfw_path || tfw_path[0] == '\0') { g_last_error = "Invalid .tfw path"; return false; }
            std::string p_sam = tfmetal::resolve_shader_path(sam_msl_path, "tf_sam.metal", "sam");
            std::ifstream f_sam(p_sam);
            if (!f_sam) { g_last_error = std::string("Cannot open MSL: ") + p_sam; return false; }
            std::stringstream ss;
            ss << f_sam.rdbuf();
            std::string msl_src = ss.str();

            std::string tfw_s(tfw_path);
            uint64_t h = fnv1a64(msl_src);
            char hbuf[32];
            snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)h);
            std::string archive_path = tfmetal::archive_cache_path(std::string("sam_") + hbuf + ".metallib");

            if (!tfmetal::init_context(ctx, msl_src, archive_path)) {
                g_last_error = ctx.last_error;
                return false;
            }
            if (!tfmetal::mmap_weights(ctx, tfw_s, weights)) {
                g_last_error = ctx.last_error;
                return false;
            }
            if (!parse_json_offsets(tfw_s + ".json")) return false;

            // Compile/load all PSOs
            auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
                auto p = tfmetal::make_pipeline(ctx, [NSString stringWithUTF8String:name]);
                if (!p) g_last_error = ctx.last_error;
                return p;
            };
            if (!(pso_resize_h           = mk("sam_resize_h"))) return false;
            if (!(pso_resize_v_norm_patch= mk("sam_resize_v_norm_patch"))) return false;
            if (!(pso_norm_patch_chw     = mk("sam_norm_patch_chw_f32"))) return false;
            if (!(pso_add_pos_ln         = mk("sam_add_pos_ln_f32_to_f16"))) return false;
            if (!(pso_add_bias_ln        = mk("sam_add_bias_ln_f32_to_f16"))) return false;
            if (!(pso_add_bias_f16       = mk("sam_add_bias_f32_to_f16"))) return false;
            if (!(pso_ln_f32             = mk("sam_ln_f32_inplace"))) return false;
            if (!(pso_gelu_bias          = mk("sam_gelu_bias_f16"))) return false;
            if (!(pso_qkv_global         = mk("sam_qkv_prep_global"))) return false;
            if (!(pso_qkv_window         = mk("sam_qkv_prep_window"))) return false;
            if (!(pso_flash_global       = mk(enc_head_dim == 80 ? "sam_flash_attn_global_relpos_80" : "sam_flash_attn_global_relpos_64"))) return false;
            if (!(pso_flash_window       = mk(enc_head_dim == 80 ? "sam_flash_attn_window_relpos_80" : "sam_flash_attn_window_relpos_64"))) return false;
            if (!(pso_im2col_3x3         = mk("sam_im2col_3x3_f16"))) return false;
            if (!(pso_linear_f32         = mk("sam_linear_f32"))) return false;
            if (!(pso_add_bias_res_f32   = mk("sam_add_bias_res_f32"))) return false;
            if (!(pso_vec_add_f32        = mk("sam_vec_add_f32"))) return false;
            if (!(pso_add_no_mask        = mk("sam_add_no_mask_f32"))) return false;
            if (!(pso_mask_c0            = mk("sam_mask_down_c0"))) return false;
            if (!(pso_mask_c3            = mk("sam_mask_down_c3"))) return false;
            if (!(pso_mask_c6            = mk("sam_mask_down_c6_add"))) return false;
            if (!(pso_dec_sa             = mk("sam_dec_self_attn_f32"))) return false;
            if (!(pso_dec_t2i            = mk("sam_dec_t2i_attn_f32"))) return false;
            if (!(pso_dec_i2t            = mk("sam_dec_i2t_attn_f32"))) return false;
            if (!(pso_up0                = mk("sam_up0_shuffle_ln_gelu"))) return false;
            if (!(pso_up1                = mk("sam_up1_shuffle_gelu"))) return false;
            if (!(pso_hyper_dot          = mk("sam_hyper_mask_dot"))) return false;
            if (!(pso_bilin1             = mk("sam_bilinear_step1"))) return false;
            if (!(pso_bilin2_f32         = mk("sam_bilinear_step2_f32"))) return false;
            if (!(pso_bilin2_bool        = mk("sam_bilinear_step2_bool"))) return false;

            tfmetal::save_archive(ctx);

            // Bind weight offsets & pre-wrap static MPSMatrix weights
            enc_patch_w        = off("enc.patch.w");
            enc_patch_pos_bias = off("enc.patch_pos_bias");
            m_patch_w          = wrap_w_f16(enc_patch_w, enc_dim, 768);

            for (size_t i = 0; i < blocks.size(); ++i) {
                std::string p = "L" + std::to_string(i);
                auto& b = blocks[i];
                b.norm1_w = off(p + ".norm1.w"); b.norm1_b = off(p + ".norm1.b");
                b.qkv_w   = off(p + ".qkv.w");   b.qkv_b   = off(p + ".qkv.b");
                if (b.is_global) {
                    b.rel_hw   = off(p + ".rel_hw");
                    b.m_rel_hw = wrap_w_f16(b.rel_hw, 256, enc_head_dim);
                } else {
                    b.rel_h = off(p + ".rel_h"); b.rel_w = off(p + ".rel_w");
                }
                b.proj_w  = off(p + ".proj.w");  b.proj_b  = off(p + ".proj.b");
                b.norm2_w = off(p + ".norm2.w"); b.norm2_b = off(p + ".norm2.b");
                b.mlp1_w  = off(p + ".mlp1.w");  b.mlp1_b  = off(p + ".mlp1.b");
                b.mlp2_w  = off(p + ".mlp2.w");  b.mlp2_b  = off(p + ".mlp2.b");
                b.m_qkv   = wrap_w_f16(b.qkv_w, 3 * enc_dim, enc_dim);
                b.m_proj  = wrap_w_f16(b.proj_w, enc_dim, enc_dim);
                b.m_mlp1  = wrap_w_f16(b.mlp1_w, enc_mlp_dim, enc_dim);
                b.m_mlp2  = wrap_w_f16(b.mlp2_w, enc_dim, enc_mlp_dim);
            }

            neck_c0_w  = off("neck.c0.w");
            neck_ln1_w = off("neck.ln1.w"); neck_ln1_b = off("neck.ln1.b");
            neck_c2_w  = off("neck.c2.w");
            neck_ln3_w = off("neck.ln3.w"); neck_ln3_b = off("neck.ln3.b");
            m_neck_c0  = wrap_w_f16(neck_c0_w, 256, enc_dim);
            m_neck_c2  = wrap_w_f16(neck_c2_w, 256, 2304);

            pe_gaussian = off("pe.gaussian");
            pe_dense    = off("pe.dense");
            pe_points   = off("pe.points");
            pe_no_mask  = off("pe.no_mask");
            pe_mc0_w    = off("pe.mc0.w");  pe_mc0_b  = off("pe.mc0.b");
            pe_mln1_w   = off("pe.mln1.w"); pe_mln1_b = off("pe.mln1.b");
            pe_mc3_w    = off("pe.mc3.w");  pe_mc3_b  = off("pe.mc3.b");
            pe_mln4_w   = off("pe.mln4.w"); pe_mln4_b = off("pe.mln4.b");
            pe_mc6_w    = off("pe.mc6.w");  pe_mc6_b  = off("pe.mc6.b");

            dec_iou_mask_tok = off("dec.iou_mask_tok");
            auto load_dec_attn = [&](DecAttnWeights& a, const std::string& pfx, int idim) {
                a.qw = off(pfx + ".q.w"); a.qb = off(pfx + ".q.b");
                a.kw = off(pfx + ".k.w"); a.kb = off(pfx + ".k.b");
                a.vw = off(pfx + ".v.w"); a.vb = off(pfx + ".v.b");
                a.ow = off(pfx + ".o.w"); a.ob = off(pfx + ".o.b");
                a.m_q = wrap_w_f32(a.qw, idim, 256);
                a.m_k = wrap_w_f32(a.kw, idim, 256);
                a.m_v = wrap_w_f32(a.vw, idim, 256);
                a.m_o = wrap_w_f32(a.ow, 256, idim);
            };
            for (int li = 0; li < 2; ++li) {
                std::string p = "dec.L" + std::to_string(li);
                auto& dl = dec_layers[li];
                load_dec_attn(dl.sa,  p + ".sa",  256);
                dl.norm1_w = off(p + ".norm1.w"); dl.norm1_b = off(p + ".norm1.b");
                load_dec_attn(dl.t2i, p + ".t2i", 128);
                dl.norm2_w = off(p + ".norm2.w"); dl.norm2_b = off(p + ".norm2.b");
                dl.mlp_w1  = off(p + ".mlp.w1");  dl.mlp_b1  = off(p + ".mlp.b1");
                dl.mlp_w2  = off(p + ".mlp.w2");  dl.mlp_b2  = off(p + ".mlp.b2");
                dl.norm3_w = off(p + ".norm3.w"); dl.norm3_b = off(p + ".norm3.b");
                load_dec_attn(dl.i2t, p + ".i2t", 128);
                dl.norm4_w = off(p + ".norm4.w"); dl.norm4_b = off(p + ".norm4.b");
            }
            load_dec_attn(dec_final_t2i, "dec.final_t2i", 128);
            dec_norm_final_w = off("dec.norm_final.w"); dec_norm_final_b = off("dec.norm_final.b");
            dec_up0_w = off("dec.up0.w"); dec_up0_b = off("dec.up0.b");
            dec_up1_w = off("dec.up1.w"); dec_up1_b = off("dec.up1.b");
            dec_up3_w = off("dec.up3.w"); dec_up3_b = off("dec.up3.b");
            m_dec_up0 = wrap_w_f32(dec_up0_w, 256, 256);
            m_dec_up3 = wrap_w_f32(dec_up3_w, 128, 64);

            for (int hi = 0; hi < 4; ++hi) {
                for (int li = 0; li < 3; ++li) {
                    std::string p = "dec.hyper" + std::to_string(hi);
                    dec_hyper_w[hi][li] = off(p + ".w" + std::to_string(li));
                    dec_hyper_b[hi][li] = off(p + ".b" + std::to_string(li));
                }
            }
            for (int li = 0; li < 3; ++li) {
                dec_iou_w[li] = off("dec.iou.w" + std::to_string(li));
                dec_iou_b[li] = off("dec.iou.b" + std::to_string(li));
            }

            // Pre-allocate static GPU buffers
            auto dev = ctx.device;
            tfmetal::Room room;
            auto priv = [&](size_t nb) { return room.kept([dev newBufferWithLength:nb options:MTLResourceStorageModePrivate]); };
            auto shrd = [&](size_t nb) { return room.kept([dev newBufferWithLength:nb options:MTLResourceStorageModeShared]); };

            b_patch_in = priv(4096ULL * 768 * 2);
            b_res      = priv(4096ULL * enc_dim * 4);
            b_xnorm    = priv(4096ULL * enc_dim * 2);
            b_mlp      = priv(4096ULL * std::max(enc_mlp_dim, 2304) * 2);
            size_t qkv_head_bytes = 25ULL * enc_heads * 196 * enc_head_dim * 2;
            b_q        = priv(qkv_head_bytes);
            b_k        = priv(qkv_head_bytes);
            b_v        = priv(qkv_head_bytes);
            b_attn_out = priv(4096ULL * enc_dim * 2);
            b_neck_a   = priv(4096ULL * 256 * 4);
            b_neck_b   = priv(4096ULL * 256 * 2);
            b_img_emb  = shrd(4096ULL * 256 * 4);

            if (!room.has_room(g_last_error)) return false; // MPSMatrix ends the program on nil
            m_patch_in   = wrap_buf(b_patch_in, 0, 4096,  768,  MPSDataTypeFloat16);
            m_res        = wrap_buf(b_res,      0, 4096, enc_dim, MPSDataTypeFloat32);
            m_xnorm      = wrap_buf(b_xnorm,    0, 4096, enc_dim, MPSDataTypeFloat16);
            m_qkv_out    = wrap_buf(b_mlp,      0, 4096, 3 * enc_dim, MPSDataTypeFloat16);
            m_q_flat     = wrap_buf(b_q,        0, 4096 * enc_heads, enc_head_dim, MPSDataTypeFloat16);
            m_rel_hw_out = wrap_buf(b_mlp,      0, 4096 * enc_heads, 256, MPSDataTypeFloat16);
            m_attn_out   = wrap_buf(b_attn_out, 0, 4096, enc_dim, MPSDataTypeFloat16);
            m_mlp_buf    = wrap_buf(b_mlp,      0, 4096, enc_mlp_dim, MPSDataTypeFloat16);
            m_neck_a     = wrap_buf(b_neck_a,   0, 4096,  256,  MPSDataTypeFloat32);
            m_im2col     = wrap_buf(b_mlp,      0, 4096,  2304, MPSDataTypeFloat16);
            m_img_emb    = wrap_buf(b_img_emb,  0, 4096,  256,  MPSDataTypeFloat32);

            mm_patch    = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096) resultColumns:(enc_dim) interiorColumns:(768)  alpha:1.0 beta:0.0];
            mm_qkv      = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096) resultColumns:(3 * enc_dim) interiorColumns:(enc_dim)  alpha:1.0 beta:0.0];
            mm_rel_hw   = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096 * enc_heads) resultColumns:256 interiorColumns:enc_head_dim   alpha:1.0 beta:0.0];
            mm_proj_res = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096) resultColumns:(enc_dim) interiorColumns:(enc_dim)  alpha:1.0 beta:1.0];
            mm_mlp1     = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096) resultColumns:(enc_mlp_dim) interiorColumns:(enc_dim)  alpha:1.0 beta:0.0];
            mm_mlp2_res = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096) resultColumns:(enc_dim) interiorColumns:(enc_mlp_dim) alpha:1.0 beta:1.0];
            mm_neck0    = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:(4096) resultColumns:(256) interiorColumns:(enc_dim)  alpha:1.0 beta:0.0];
            mm_neck2    = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:4096 resultColumns:256  interiorColumns:2304 alpha:1.0 beta:0.0];

            // Decoder buffers
            b_tok_pe    = shrd((size_t)kMaxTok * 256 * 4);
            b_q_tok     = priv((size_t)kMaxTok * 256 * 4);
            b_tok_a     = priv((size_t)kMaxTok * 256 * 4);
            b_tok_b     = priv((size_t)kMaxTok * 256 * 4);
            b_tok_c     = priv((size_t)kMaxTok * 256 * 4);
            b_tok_d     = priv((size_t)kMaxTok * 256 * 4);
            b_tok_mlp   = priv((size_t)kMaxTok * 2048 * 4);
            b_keys      = priv(4096ULL * 256 * 4);
            b_keys_pe   = priv(4096ULL * 256 * 4);
            b_img_128_a = priv(4096ULL * 128 * 4);
            b_img_128_b = priv(4096ULL * 128 * 4);
            b_img_128_c = priv(4096ULL * 128 * 4);
            b_up0_raw   = priv(4096ULL * 256 * 4);
            b_up0       = priv(16384ULL * 64 * 4);
            b_up1_raw   = priv(16384ULL * 128 * 4);
            b_up1       = priv(65536ULL * 32 * 4);
            b_hyper_h0  = priv(256 * 4);
            b_hyper_h1  = priv(256 * 4);
            b_hyper_in  = priv(4 * 32 * 4);
            b_low_res   = shrd(4ULL * 65536 * 4);
            b_iou_out   = shrd(4 * 4);
            b_mid_masks = priv(3ULL * 1024 * 1024 * 4);
            b_mask_in   = shrd(65536 * 4);
            b_mask_c0   = priv(128ULL * 128 * 4 * 4);
            b_mask_c3   = priv(64ULL * 64 * 16 * 4);

            if (!room.has_room(g_last_error)) return false;
            m_keys      = wrap_buf(b_keys,      0, 4096,  256, MPSDataTypeFloat32);
            m_keys_pe   = wrap_buf(b_keys_pe,   0, 4096,  256, MPSDataTypeFloat32);
            m_img_128_a = wrap_buf(b_img_128_a, 0, 4096,  128, MPSDataTypeFloat32);
            m_img_128_b = wrap_buf(b_img_128_b, 0, 4096,  128, MPSDataTypeFloat32);
            m_img_128_c = wrap_buf(b_img_128_c, 0, 4096,  128, MPSDataTypeFloat32);
            m_up0_raw   = wrap_buf(b_up0_raw,   0, 4096,  256, MPSDataTypeFloat32);
            m_up0       = wrap_buf(b_up0,       0, 16384,  64, MPSDataTypeFloat32);
            m_up1_raw   = wrap_buf(b_up1_raw,   0, 16384, 128, MPSDataTypeFloat32);

            mm_dec_4096_256_128     = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:4096  resultColumns:128 interiorColumns:256 alpha:1.0 beta:0.0];
            mm_dec_4096_128_256_res = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:4096  resultColumns:256 interiorColumns:128 alpha:1.0 beta:1.0];
            mm_dec_up0              = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:4096  resultColumns:256 interiorColumns:256 alpha:1.0 beta:0.0];
            mm_dec_up3              = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:YES resultRows:16384 resultColumns:128 interiorColumns:64  alpha:1.0 beta:0.0];

            if (missing_key.empty()) m4.init(ctx);
            return true;
        }
    }

    void pack_decoder_operand(id<MTLComputeCommandEncoder> enc, MPSMatrix* src,
                              id<MTLBuffer> dst, NSUInteger dst_off, bool weight) {
        struct PackParams { int rows, cols, weight; };
        PackParams params{(int)src.rows, (int)src.columns, weight};
        [enc setComputePipelineState:pso_pack_decoder];
        [enc setBuffer:src.data offset:src.offset atIndex:0];
        [enc setBuffer:dst offset:dst_off atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(src.columns, src.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }

    void prepare_m4_decoder() {
        pso_pack_decoder = tfmetal::make_pipeline(ctx, @"sam_pack_decoder_f32");
        if (!pso_pack_decoder) return;
        MPSMatrix* projections[] = {
            dec_layers[0].t2i.m_k, dec_layers[0].t2i.m_v, dec_layers[0].i2t.m_q, dec_layers[0].i2t.m_o,
            dec_layers[1].t2i.m_k, dec_layers[1].t2i.m_v, dec_layers[1].i2t.m_q, dec_layers[1].i2t.m_o,
            dec_final_t2i.m_k, dec_final_t2i.m_v, m_dec_up0, m_dec_up3
        };
        NSUInteger bytes = 0;
        for (MPSMatrix* w : projections) bytes += w.rows * w.columns * 3 * sizeof(uint16_t);
        id<MTLBuffer> packed = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        m4_dec_input = [ctx.device newBufferWithLength:4096ULL * 256 * 3 * sizeof(uint16_t)
                                              options:MTLResourceStorageModePrivate];
        if (!packed || !m4_dec_input) return;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        NSUInteger dst = 0;
        for (MPSMatrix* w : projections) {
            pack_decoder_operand(enc, w, packed, dst, true);
            m4_dec_offsets.emplace(w.offset, dst);
            dst += w.rows * w.columns * 3 * sizeof(uint16_t);
        }
        [enc endEncoding];
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (cb.status == MTLCommandBufferStatusCompleted) m4_dec_weights = packed;
    }

    // Publish only a valid replacement. A failed growth leaves the old
    // buffer usable and the next call free to retry the same allocation.
    bool ensure_buffer(id<MTLBuffer> __strong& buffer, size_t bytes,
                       MTLResourceOptions options, const char* name) {
        if (buffer && buffer.length >= bytes) return true;
        if (!bytes) {
            g_last_error = std::string("Invalid SAM buffer length: ") + name;
            return false;
        }
        id<MTLBuffer> next = bytes > ctx.device.maxBufferLength ? nil : [ctx.device newBufferWithLength:bytes options:options];
        if (!next) {
            g_last_error = std::string("No memory for a buffer of SAM: ") + name;
            return false;
        }
        buffer = next;
        return true;
    }

    // The preprocessing dispatches already populate b_patch_in in this command buffer.
    bool run_encoder_from_patch(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> compute,
                                int lpc, std::chrono::steady_clock::time_point t0, double* out_ms) {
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
        auto try_gemm = [&](MPSMatrix* x, MPSMatrix* w, MPSMatrix* out, tfmetal::M4Epi epi,
                            bool has_bias = false, NSUInteger b_off = 0) {
            return m4.ready && m4.encode(begin_compute(), x.data, x.offset, w.data, w.offset,
                                          weights.buf, b_off, has_bias, out.data, out.offset,
                                          (int)x.rows, (int)w.rows, (int)x.columns, epi,
                                          1.0f, false, false);
        };
        // Bounded-in-flight commit helper:
        //   lpc == 0 : monolithic single CB (max batch throughput)
        //   lpc == 1 : 1 ViT block per CB (pipelined commit without wait)
        //   lpc == -2: interactive sub-layer pacing with strict <=1 in-flight CB AND 3-head global
        //              FlashAttn chunking (every single GPU slice <= 4.5 ms -> <4 ms 60 Hz UI p99 rise!)
        //   lpc <= -3: ultra-fine interactive pacing (2-head global FlashAttn chunking <= 3.0 ms/slice!)
        bool pace_wait = (lpc <= -2);
        std::vector<id<MTLCommandBuffer>> sent_cbs;  // checked after the final wait (serial queue)
        auto commit_and_new = [&]() {
            sent_cbs.push_back(cb);
            close_compute();
            [cb commit];
            if (pace_wait) tfmetal::wait_until_done(cb);
            cb = [ctx.queue commandBuffer];
        };

        auto mps_gemm = [&](MPSMatrixMultiplication* mm, MPSMatrix* x, MPSMatrix* w, MPSMatrix* out) {
            close_compute();
            const bool slice = pace_wait && enc_head_dim == 80 && x.rows == 4096 &&
                               x.columns * w.rows >= (NSUInteger)enc_dim * enc_dim * 3;
            if (!slice) {
                [mm encodeToCommandBuffer:cb leftMatrix:x rightMatrix:w resultMatrix:out];
                return;
            }

            // ViT-H's full QKV and FFN dispatches can exceed the interactive slice budget.
            constexpr NSUInteger rows = 1024;
            const bool residual = mm == mm_mlp2_res;
            auto& op = mps_image_slices[(__bridge const void*)mm];
            if (!op) {
                op = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device
                    transposeLeft:NO transposeRight:YES resultRows:rows resultColumns:w.rows
                    interiorColumns:x.columns alpha:1.0 beta:(residual ? 1.0 : 0.0)];
            }
            for (NSUInteger row = 0; row < x.rows; row += rows) {
                MPSMatrix* xs = wrap_buf(x.data, x.offset + row * x.rowBytes, rows, x.columns, x.dataType);
                MPSMatrix* ys = wrap_buf(out.data, out.offset + row * out.rowBytes, rows, out.columns, out.dataType);
                [op encodeToCommandBuffer:cb leftMatrix:xs rightMatrix:w resultMatrix:ys];
                if (row + rows < x.rows) commit_and_new();
            }
        };

        // PatchEmbed: [4096, 768] f16 @ [768, 768]^T f16 -> b_res [4096, 768] f32
        if (!try_gemm(m_patch_in, m_patch_w, m_res, tfmetal::M4_EPI_FLOAT)) {
            mps_gemm(mm_patch, m_patch_in, m_patch_w, m_res);
        }

        // Add patch_pos_bias + Block 0 norm1 -> b_xnorm [4096, 768] f16
        {
            id<MTLComputeCommandEncoder> enc = begin_compute();
            SamNormParams np { 4096, enc_dim, 1e-6f, 1 };
            [enc setComputePipelineState:pso_add_pos_ln];
            [enc setBuffer:b_res offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:enc_patch_pos_bias atIndex:1];
            [enc setBuffer:weights.buf offset:blocks[0].norm1_w atIndex:2];
            [enc setBuffer:weights.buf offset:blocks[0].norm1_b atIndex:3];
            [enc setBuffer:b_xnorm offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            finish_compute(enc);
        }
        if (lpc <= -2) commit_and_new();

        SamNormParams np_mlp { 4096, enc_mlp_dim, 0.0f, 0 };
        SamNormParams np_ln_bias { 4096, enc_dim, 1e-6f, 1 };

        const int head_geometry[] = {enc_heads, enc_head_dim};
        // ViT blocks
        for (size_t i = 0; i < blocks.size(); ++i) {
            const auto& B = blocks[i];

            // 1. QKV GEMM: [4096, 768] -> [4096, 2304] f16
            if (!try_gemm(m_xnorm, B.m_qkv, m_qkv_out, tfmetal::M4_EPI_STORE)) {
                mps_gemm(mm_qkv, m_xnorm, B.m_qkv, m_qkv_out);
            }
            if (lpc <= -2) commit_and_new();

            // 2. QKV prep + RelPos FlashAttention-2 -> b_attn_out [4096, 768] f16
            if (B.is_global) {
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_qkv_global];
                    [enc setBuffer:b_mlp offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:B.qkv_b atIndex:1];
                    [enc setBuffer:b_q offset:0 atIndex:2];
                    [enc setBuffer:b_k offset:0 atIndex:3];
                    [enc setBuffer:b_v offset:0 atIndex:4];
                    [enc setBytes:head_geometry length:sizeof(head_geometry) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(enc_head_dim / 4, 4096, enc_heads) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    finish_compute(enc);
                }
                // Precompute R_hw = Q @ rel_hw^T [49152, 256] into b_mlp (exact same size = 25.17 MB, 0 extra RAM!)
                if (!try_gemm(m_q_flat, B.m_rel_hw, m_rel_hw_out, tfmetal::M4_EPI_STORE)) {
                    mps_gemm(mm_rel_hw, m_q_flat, B.m_rel_hw, m_rel_hw_out);
                }
                if (lpc <= -2) commit_and_new();

                int h_step = enc_heads;
                if (lpc <= -2) h_step = (enc_head_dim == 80 || lpc <= -3) ? 2 : 3;
                for (int h0 = 0; h0 < enc_heads; h0 += h_step) {
                    int nh = std::min(h_step, enc_heads - h0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_flash_global];
                    [enc setBuffer:b_q offset:0 atIndex:0];
                    [enc setBuffer:b_k offset:0 atIndex:1];
                    [enc setBuffer:b_v offset:0 atIndex:2];
                    [enc setBuffer:b_mlp offset:0 atIndex:3]; // R_hw [12, 4096, 256]
                    [enc setBuffer:b_attn_out offset:0 atIndex:4];
                    [enc setBytes:&h0 length:sizeof(int) atIndex:5];
                    [enc setBytes:&enc_dim length:sizeof(enc_dim) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(64, (NSUInteger)nh, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    finish_compute(enc);
                    if (lpc <= -2) commit_and_new();
                }
            } else {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_qkv_window];
                [enc setBuffer:b_mlp offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:B.qkv_b atIndex:1];
                [enc setBuffer:b_q offset:0 atIndex:2];
                [enc setBuffer:b_k offset:0 atIndex:3];
                [enc setBuffer:b_v offset:0 atIndex:4];
                [enc setBytes:head_geometry length:sizeof(head_geometry) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(enc_head_dim / 4, 196, 25 * enc_heads) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc setComputePipelineState:pso_flash_window];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_k offset:0 atIndex:1];
                [enc setBuffer:b_v offset:0 atIndex:2];
                [enc setBuffer:weights.buf offset:B.rel_h atIndex:3];
                [enc setBuffer:weights.buf offset:B.rel_w atIndex:4];
                [enc setBuffer:b_attn_out offset:0 atIndex:5];
                [enc setBytes:&enc_heads length:sizeof(enc_heads) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(7, 25 * enc_heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                finish_compute(enc);
            }

            // 3. Proj GEMM with fused FP32 residual add: b_res += b_attn_out @ W_proj^T
            if (!try_gemm(m_attn_out, B.m_proj, m_res, tfmetal::M4_EPI_RESIDUAL)) {
                mps_gemm(mm_proj_res, m_attn_out, B.m_proj, m_res);
            }

            // 4. Fused proj_bias add + norm2 -> b_xnorm [4096, 768] f16
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_add_bias_ln];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:B.proj_b atIndex:1];
                [enc setBuffer:weights.buf offset:B.norm2_w atIndex:2];
                [enc setBuffer:weights.buf offset:B.norm2_b atIndex:3];
                [enc setBuffer:b_xnorm offset:0 atIndex:4];
                [enc setBytes:&np_ln_bias length:sizeof(np_ln_bias) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                finish_compute(enc);
            }
            if (lpc <= -2) commit_and_new();

            // MLP lin1 + bias + GELU.
            if (!try_gemm(m_xnorm, B.m_mlp1, m_mlp_buf, tfmetal::M4_EPI_GELU_EXACT, true, B.mlp1_b)) {
                mps_gemm(mm_mlp1, m_xnorm, B.m_mlp1, m_mlp_buf);
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_gelu_bias];
                [enc setBuffer:b_mlp offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:B.mlp1_b atIndex:1];
                [enc setBytes:&np_mlp length:sizeof(np_mlp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(enc_mlp_dim / 4, 4096, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                finish_compute(enc);
            }
            if (lpc <= -2) commit_and_new();

            // 7. MLP lin2 with fused FP32 residual add: b_res += b_mlp @ W_mlp2^T
            if (!try_gemm(m_mlp_buf, B.m_mlp2, m_res, tfmetal::M4_EPI_RESIDUAL)) {
                mps_gemm(mm_mlp2_res, m_mlp_buf, B.m_mlp2, m_res);
            }

            // 8. Fused mlp2.bias + next block's norm1 (or cast to f16 for Neck after block 11)
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                if (i + 1 < blocks.size()) {
                    [enc setComputePipelineState:pso_add_bias_ln];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:B.mlp2_b atIndex:1];
                    [enc setBuffer:weights.buf offset:blocks[i + 1].norm1_w atIndex:2];
                    [enc setBuffer:weights.buf offset:blocks[i + 1].norm1_b atIndex:3];
                    [enc setBuffer:b_xnorm offset:0 atIndex:4];
                    [enc setBytes:&np_ln_bias length:sizeof(np_ln_bias) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    SamNormParams np_cast { 4096, enc_dim, 0.0f, 0 };
                    [enc setComputePipelineState:pso_add_bias_f16];
                    [enc setBuffer:b_res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:B.mlp2_b atIndex:1];
                    [enc setBuffer:b_xnorm offset:0 atIndex:2];
                    [enc setBytes:&np_cast length:sizeof(np_cast) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(enc_dim / 4, 4096, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
                finish_compute(enc);
            }

            if (lpc <= -2) {
                commit_and_new();
            } else if (lpc > 0 && ((i + 1) % lpc == 0)) {
                commit_and_new();
            }
        }

        // Neck: Conv1x1(768->256) + LN2d(256, 1e-6) + Conv3x3(256->256) + LN2d(256, 1e-6)
        if (!try_gemm(m_xnorm, m_neck_c0, m_neck_a, tfmetal::M4_EPI_FLOAT)) {
            mps_gemm(mm_neck0, m_xnorm, m_neck_c0, m_neck_a);
        }
        {
            id<MTLComputeCommandEncoder> enc = begin_compute();
            SamNormParams np_n1 { 4096, 256, 1e-6f, 0 };
            [enc setComputePipelineState:pso_add_bias_ln];
            [enc setBuffer:b_neck_a offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:0 atIndex:1]; // unused (flag=0)
            [enc setBuffer:weights.buf offset:neck_ln1_w atIndex:2];
            [enc setBuffer:weights.buf offset:neck_ln1_b atIndex:3];
            [enc setBuffer:b_neck_b offset:0 atIndex:4];
            [enc setBytes:&np_n1 length:sizeof(np_n1) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_im2col_3x3];
            [enc setBuffer:b_neck_b offset:0 atIndex:0];
            [enc setBuffer:b_mlp offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(64, 9, 4096) threadsPerThreadgroup:MTLSizeMake(64, 3, 1)];
            finish_compute(enc);
        }
        if (!try_gemm(m_im2col, m_neck_c2, m_img_emb, tfmetal::M4_EPI_FLOAT)) {
            mps_gemm(mm_neck2, m_im2col, m_neck_c2, m_img_emb);
        }
        {
            id<MTLComputeCommandEncoder> enc = begin_compute();
            SamNormParams np_n3 { 4096, 256, 1e-6f, 0 };
            [enc setComputePipelineState:pso_ln_f32];
            [enc setBuffer:b_img_emb offset:0 atIndex:0];
            [enc setBuffer:weights.buf offset:neck_ln3_w atIndex:1];
            [enc setBuffer:weights.buf offset:neck_ln3_b atIndex:2];
            [enc setBytes:&np_n3 length:sizeof(np_n3) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            finish_compute(enc);
        }

        close_compute();
        [cb commit];
        tfmetal::wait_until_done(cb);
        if (cb.error) {
            g_last_error = std::string("Encoder CB error: ") + [[cb.error localizedDescription] UTF8String];
            return false;
        }
        for (id<MTLCommandBuffer> s : sent_cbs)
            if (tfmetal::cb_failed(s, g_last_error)) return false;
        has_image = true;
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    bool set_image_u8(const uint8_t* rgb_hwc, int oh, int ow, int is_bgr, int lpc, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            orig_h = oh; orig_w = ow;
            get_preprocess_shape(oh, ow, in_h, in_w);

            size_t in_bytes  = (size_t)oh * ow * 3;
            size_t tmp_bytes = (size_t)oh * in_w * 3 * sizeof(float);
            has_image = false;
            if (!ensure_buffer(b_in_img, in_bytes, MTLResourceStorageModeShared, "input")) return false;
            if (!ensure_buffer(b_tmp_img, tmp_bytes, MTLResourceStorageModePrivate, "resize")) return false;
            memcpy([b_in_img contents], rgb_hwc, in_bytes);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            {
                SamResizeParams rp { oh, ow, in_h, in_w, is_bgr, 0 };
                [enc setComputePipelineState:pso_resize_h];
                [enc setBuffer:b_in_img offset:0 atIndex:0];
                [enc setBuffer:b_tmp_img offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)in_w, (NSUInteger)oh, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                [enc setComputePipelineState:pso_resize_v_norm_patch];
                [enc setBuffer:b_tmp_img offset:0 atIndex:0];
                [enc setBuffer:b_patch_in offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(1024, 1024, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
            if (!m4.ready) {
                [enc endEncoding];
                enc = nil;
            }
            return run_encoder_from_patch(cb, enc, lpc, t0, out_ms);
        }
    }

    bool set_image_chw_f32(const float* chw, int ih, int iw, int oh, int ow, int lpc, double* out_ms) {
        @autoreleasepool {
            auto t0 = std::chrono::steady_clock::now();
            orig_h = oh; orig_w = ow; in_h = ih; in_w = iw;

            size_t in_bytes = (size_t)3 * ih * iw * sizeof(float);
            has_image = false;
            if (!ensure_buffer(b_in_img, in_bytes, MTLResourceStorageModeShared, "input")) return false;
            memcpy([b_in_img contents], chw, in_bytes);

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            {
                SamResizeParams rp { ih, iw, ih, iw, 0, 0 };
                [enc setComputePipelineState:pso_norm_patch_chw];
                [enc setBuffer:b_in_img offset:0 atIndex:0];
                [enc setBuffer:b_patch_in offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(1024, 1024, 1)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
            if (!m4.ready) {
                [enc endEncoding];
                enc = nil;
            }
            return run_encoder_from_patch(cb, enc, lpc, t0, out_ms);
        }
    }

    bool get_image_embedding(float* out_chw) {
        if (!has_image) { g_last_error = "No image set"; return false; }
        const float* hwc = (const float*)[b_img_emb contents]; // [4096, 256]
        for (int pix = 0; pix < 4096; ++pix) {
            const float* src = hwc + pix * 256;
            for (int c = 0; c < 256; ++c) {
                out_chw[c * 4096 + pix] = src[c];
            }
        }
        return true;
    }

    void encode_linear_f32(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> bX, NSUInteger x_off,
        NSUInteger w_off, NSUInteger b_off,
        id<MTLBuffer> bY, NSUInteger y_off,
        int M, int N, int K, int flags = 0)
    {
        SamLinearParams lp { M, N, K, flags };
        [enc setComputePipelineState:pso_linear_f32];
        [enc setBuffer:bX offset:x_off atIndex:0];
        [enc setBuffer:weights.buf offset:w_off atIndex:1];
        [enc setBuffer:weights.buf offset:b_off atIndex:2];
        [enc setBuffer:bY offset:y_off atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)N, (NSUInteger)M, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min((NSUInteger)N, (NSUInteger)64), 1, 1)];
    }

    bool predict(
        const float* point_coords, const int* point_labels, int n_points,
        const float* box_xyxy, int has_box,
        const float* mask_input, int has_mask_input,
        int multimask_output, int return_logits,
        void* out_masks_buf, float* out_iou, float* out_low_res,
        double* out_ms)
    {
        @autoreleasepool {
            if (!has_image) { g_last_error = "Must call set_image before predict"; return false; }
            auto t0 = std::chrono::steady_clock::now();

            // 1. PromptEncoder sparse token construction directly into b_tok_pe (Shared, ~2 us!)
            const float* w_base = (const float*)weights.ptr;
            const float* iou_mask_tok = (const float*)((const uint8_t*)weights.ptr + dec_iou_mask_tok);
            const float* gauss = (const float*)((const uint8_t*)weights.ptr + pe_gaussian); // [2, 128]
            const float* pt_emb = (const float*)((const uint8_t*)weights.ptr + pe_points);  // [5, 256]
            (void)w_base;

            float* tok_dst = (float*)[b_tok_pe contents];
            // First 5 tokens: [iou_token, mask_token_0..3]
            memcpy(tok_dst, iou_mask_tok, 5 * 256 * sizeof(float));
            int n_tok = 5;

            auto encode_coord = [&](double ox, double oy, float* dst, const float* add_emb) {
                double tx = ox * ((double)in_w / (double)orig_w) + 0.5;
                double ty = oy * ((double)in_h / (double)orig_h) + 0.5;
                float cx = 2.0f * ((float)tx / 1024.0f) - 1.0f;
                float cy = 2.0f * ((float)ty / 1024.0f) - 1.0f;
                constexpr float kTwoPi = 6.28318530717958647692f;
                for (int j = 0; j < 128; ++j) {
                    float a = kTwoPi * (cx * gauss[j] + cy * gauss[128 + j]);
                    dst[j]       = sinf(a) + add_emb[j];
                    dst[128 + j] = cosf(a) + add_emb[128 + j];
                }
            };

            if (n_points > 0 && point_coords && point_labels) {
                for (int i = 0; i < n_points; ++i) {
                    if (n_tok >= kMaxTok) break;
                    int lbl = point_labels[i];
                    float* dst = tok_dst + n_tok * 256;
                    if (lbl == -1) {
                        memcpy(dst, pt_emb + 4 * 256, 256 * sizeof(float));
                    } else if (lbl == 0) {
                        encode_coord(point_coords[2*i], point_coords[2*i + 1], dst, pt_emb + 0 * 256);
                    } else {
                        encode_coord(point_coords[2*i], point_coords[2*i + 1], dst, pt_emb + 1 * 256);
                    }
                    n_tok++;
                }
                if (!has_box && n_tok < kMaxTok) {
                    // Padding point (label = -1 -> not_a_point_embed)
                    memcpy(tok_dst + n_tok * 256, pt_emb + 4 * 256, 256 * sizeof(float));
                    n_tok++;
                }
            }
            if (has_box && box_xyxy && n_tok + 2 <= kMaxTok) {
                encode_coord(box_xyxy[0], box_xyxy[1], tok_dst + (n_tok + 0) * 256, pt_emb + 2 * 256);
                encode_coord(box_xyxy[2], box_xyxy[3], tok_dst + (n_tok + 1) * 256, pt_emb + 3 * 256);
                n_tok += 2;
            }

            if (has_mask_input && mask_input) {
                memcpy([b_mask_in contents], mask_input, 65536 * sizeof(float));
            }

            int c_out = multimask_output ? 3 : 1;
            int c_off = multimask_output ? 1 : 0;
            size_t out_elem_sz = return_logits ? sizeof(float) : sizeof(uint8_t);
            size_t out_bytes = (size_t)c_out * orig_h * orig_w * out_elem_sz;
            if (!ensure_buffer(b_out_masks, out_bytes, MTLResourceStorageModeShared, "masks")) return false;

            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> compute = nil;
            auto begin_compute = [&]() {
                if (!m4_dec_weights) return [cb computeCommandEncoder];
                if (!compute) compute = [cb computeCommandEncoder];
                return compute;
            };
            auto finish_compute = [&](id<MTLComputeCommandEncoder> enc) {
                if (!m4_dec_weights) [enc endEncoding];
            };
            auto close_compute = [&]() {
                if (compute) {
                    [compute endEncoding];
                    compute = nil;
                }
            };
            auto decoder_gemm = [&](MPSMatrixMultiplication* mm, MPSMatrix* x, MPSMatrix* w,
                                    MPSMatrix* out, bool residual = false) {
                if (m4_dec_weights) {
                    auto enc = begin_compute();
                    pack_decoder_operand(enc, x, m4_dec_input, 0, false);
                    auto epi = residual ? tfmetal::M4_EPI_RESIDUAL : tfmetal::M4_EPI_FLOAT;
                    if (m4.encode(enc, m4_dec_input, 0, m4_dec_weights, m4_dec_offsets.at(w.offset),
                                  nil, 0, false, out.data, out.offset, (int)x.rows, (int)w.rows,
                                  3 * (int)x.columns, epi, 1.0f, false, false)) return;
                }
                close_compute();
                [mm encodeToCommandBuffer:cb leftMatrix:x rightMatrix:w resultMatrix:out];
            };

            // Copy initial tokens to b_q_tok (b_tok_pe stays immutable as query_pe!)
            {
                close_compute();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:b_tok_pe sourceOffset:0 toBuffer:b_q_tok destinationOffset:0 size:(NSUInteger)n_tok * 256 * sizeof(float)];
                [blit endEncoding];
            }

            // Prepare b_keys = b_img_emb + dense_prompt_embeddings
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                if (has_mask_input && mask_input) {
                    [enc setComputePipelineState:pso_mask_c0];
                    [enc setBuffer:b_mask_in offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pe_mc0_w atIndex:1];
                    [enc setBuffer:weights.buf offset:pe_mc0_b atIndex:2];
                    [enc setBuffer:weights.buf offset:pe_mln1_w atIndex:3];
                    [enc setBuffer:weights.buf offset:pe_mln1_b atIndex:4];
                    [enc setBuffer:b_mask_c0 offset:0 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                    [enc setComputePipelineState:pso_mask_c3];
                    [enc setBuffer:b_mask_c0 offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pe_mc3_w atIndex:1];
                    [enc setBuffer:weights.buf offset:pe_mc3_b atIndex:2];
                    [enc setBuffer:weights.buf offset:pe_mln4_w atIndex:3];
                    [enc setBuffer:weights.buf offset:pe_mln4_b atIndex:4];
                    [enc setBuffer:b_mask_c3 offset:0 atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                    [enc setComputePipelineState:pso_mask_c6];
                    [enc setBuffer:b_mask_c3 offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pe_mc6_w atIndex:1];
                    [enc setBuffer:weights.buf offset:pe_mc6_b atIndex:2];
                    [enc setBuffer:b_img_emb offset:0 atIndex:3];
                    [enc setBuffer:b_keys offset:0 atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(256, 4096, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                } else {
                    [enc setComputePipelineState:pso_add_no_mask];
                    [enc setBuffer:b_img_emb offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pe_no_mask atIndex:1];
                    [enc setBuffer:b_keys offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(64, 4096, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
                finish_compute(enc);
            }

            int tok_n4 = (n_tok * 256) / 4;
            int img_n4 = (4096 * 256) / 4;
            SamNormParams np_tok_ln  { n_tok, 256, 1e-5f, 0 };
            SamNormParams np_img_ln  { 4096,  256, 1e-5f, 0 };
            SamNormParams np_128_b   { 4096,  128, 0.0f,  0 };
            SamNormParams np_256_b   { 4096,  256, 0.0f,  0 };

            // 2. TwoWayTransformer: 2 layers
            for (int li = 0; li < 2; ++li) {
                const auto& DL = dec_layers[li];

                // (a) Self-attention on queries + norm1
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    id<MTLBuffer> q_in = b_q_tok;
                    if (li > 0) {
                        [enc setComputePipelineState:pso_vec_add_f32];
                        [enc setBuffer:b_q_tok offset:0 atIndex:0];
                        [enc setBuffer:b_tok_pe offset:0 atIndex:1];
                        [enc setBuffer:b_tok_a offset:0 atIndex:2];
                        [enc setBytes:&tok_n4 length:sizeof(int) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)tok_n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        q_in = b_tok_a;
                    }
                    encode_linear_f32(enc, q_in,    0, DL.sa.qw, DL.sa.qb, b_tok_b, 0, n_tok, 256, 256, 0);
                    encode_linear_f32(enc, q_in,    0, DL.sa.kw, DL.sa.kb, b_tok_c, 0, n_tok, 256, 256, 0);
                    encode_linear_f32(enc, b_q_tok, 0, DL.sa.vw, DL.sa.vb, b_tok_d, 0, n_tok, 256, 256, 0);

                    [enc setComputePipelineState:pso_dec_sa];
                    [enc setBuffer:b_tok_b offset:0 atIndex:0];
                    [enc setBuffer:b_tok_c offset:0 atIndex:1];
                    [enc setBuffer:b_tok_d offset:0 atIndex:2];
                    [enc setBuffer:b_tok_a offset:0 atIndex:3];
                    [enc setBytes:&n_tok length:sizeof(int) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    // Layer 0 (skip_first_layer_pe): overwrite b_q_tok; Layer 1: residual add into b_q_tok!
                    encode_linear_f32(enc, b_tok_a, 0, DL.sa.ow, DL.sa.ob, b_q_tok, 0, n_tok, 256, 256, (li == 0) ? 0 : 2);

                    [enc setComputePipelineState:pso_ln_f32];
                    [enc setBuffer:b_q_tok offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.norm1_w atIndex:1];
                    [enc setBuffer:weights.buf offset:DL.norm1_b atIndex:2];
                    [enc setBytes:&np_tok_ln length:sizeof(np_tok_ln) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // Prep q_tmp = queries + query_pe (b_tok_a) & k_tmp = keys + key_pe (b_keys_pe)
                    [enc setComputePipelineState:pso_vec_add_f32];
                    [enc setBuffer:b_q_tok offset:0 atIndex:0];
                    [enc setBuffer:b_tok_pe offset:0 atIndex:1];
                    [enc setBuffer:b_tok_a offset:0 atIndex:2];
                    [enc setBytes:&tok_n4 length:sizeof(int) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)tok_n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setBuffer:b_keys offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:pe_dense atIndex:1];
                    [enc setBuffer:b_keys_pe offset:0 atIndex:2];
                    [enc setBytes:&img_n4 length:sizeof(int) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)img_n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // t2i Q [N_tok, 128]
                    encode_linear_f32(enc, b_tok_a, 0, DL.t2i.qw, DL.t2i.qb, b_tok_b, 0, n_tok, 128, 256, 0);
                    finish_compute(enc);
                }

                // (b) Cross-attn token-to-image: K = k_tmp @ t2i.k, V = keys @ t2i.v
                decoder_gemm(mm_dec_4096_256_128, m_keys_pe, DL.t2i.m_k, m_img_128_a);
                decoder_gemm(mm_dec_4096_256_128, m_keys, DL.t2i.m_v, m_img_128_b);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_add_bias_res_f32];
                    [enc setBuffer:b_img_128_a offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.t2i.kb atIndex:1];
                    [enc setBuffer:b_img_128_a offset:0 atIndex:2];
                    [enc setBytes:&np_128_b length:sizeof(np_128_b) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(32, 4096, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                    [enc setBuffer:b_img_128_b offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.t2i.vb atIndex:1];
                    [enc setBuffer:b_img_128_b offset:0 atIndex:2];
                    [enc setBytes:&np_128_b length:sizeof(np_128_b) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(32, 4096, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                    [enc setComputePipelineState:pso_dec_t2i];
                    [enc setBuffer:b_tok_b offset:0 atIndex:0];
                    [enc setBuffer:b_img_128_a offset:0 atIndex:1];
                    [enc setBuffer:b_img_128_b offset:0 atIndex:2];
                    [enc setBuffer:b_tok_c offset:0 atIndex:3];
                    [enc setBytes:&n_tok length:sizeof(int) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // queries += out_proj(attn); norm2
                    encode_linear_f32(enc, b_tok_c, 0, DL.t2i.ow, DL.t2i.ob, b_q_tok, 0, n_tok, 256, 128, 2);

                    [enc setComputePipelineState:pso_ln_f32];
                    [enc setBuffer:b_q_tok offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.norm2_w atIndex:1];
                    [enc setBuffer:weights.buf offset:DL.norm2_b atIndex:2];
                    [enc setBytes:&np_tok_ln length:sizeof(np_tok_ln) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // (c) MLP on queries (ReLU) + residual + norm3
                    encode_linear_f32(enc, b_q_tok, 0, DL.mlp_w1, DL.mlp_b1, b_tok_mlp, 0, n_tok, 2048, 256, 1);
                    encode_linear_f32(enc, b_tok_mlp, 0, DL.mlp_w2, DL.mlp_b2, b_q_tok, 0, n_tok, 256, 2048, 2);

                    [enc setComputePipelineState:pso_ln_f32];
                    [enc setBuffer:b_q_tok offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.norm3_w atIndex:1];
                    [enc setBuffer:weights.buf offset:DL.norm3_b atIndex:2];
                    [enc setBytes:&np_tok_ln length:sizeof(np_tok_ln) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    // (d) Cross-attn image-to-token: q_tmp = queries + query_pe (b_tok_a), k_tmp already in b_keys_pe!
                    [enc setComputePipelineState:pso_vec_add_f32];
                    [enc setBuffer:b_q_tok offset:0 atIndex:0];
                    [enc setBuffer:b_tok_pe offset:0 atIndex:1];
                    [enc setBuffer:b_tok_a offset:0 atIndex:2];
                    [enc setBytes:&tok_n4 length:sizeof(int) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)tok_n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    encode_linear_f32(enc, b_tok_a, 0, DL.i2t.kw, DL.i2t.kb, b_tok_b, 0, n_tok, 128, 256, 0);
                    encode_linear_f32(enc, b_q_tok, 0, DL.i2t.vw, DL.i2t.vb, b_tok_c, 0, n_tok, 128, 256, 0);
                    finish_compute(enc);
                }

                // Q_img = k_tmp @ i2t.q -> b_img_128_a
                decoder_gemm(mm_dec_4096_256_128, m_keys_pe, DL.i2t.m_q, m_img_128_a);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_add_bias_res_f32];
                    [enc setBuffer:b_img_128_a offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.i2t.qb atIndex:1];
                    [enc setBuffer:b_img_128_a offset:0 atIndex:2];
                    [enc setBytes:&np_128_b length:sizeof(np_128_b) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(32, 4096, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                    [enc setComputePipelineState:pso_dec_i2t];
                    [enc setBuffer:b_img_128_a offset:0 atIndex:0];
                    [enc setBuffer:b_tok_b offset:0 atIndex:1];
                    [enc setBuffer:b_tok_c offset:0 atIndex:2];
                    [enc setBuffer:b_img_128_c offset:0 atIndex:3];
                    [enc setBytes:&n_tok length:sizeof(int) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(4096, 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    finish_compute(enc);
                }

                // keys += attn @ i2t.o^T + i2t.ob; norm4
                decoder_gemm(mm_dec_4096_128_256_res, m_img_128_c, DL.i2t.m_o, m_keys, true);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    [enc setComputePipelineState:pso_add_bias_res_f32];
                    [enc setBuffer:b_keys offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.i2t.ob atIndex:1];
                    [enc setBuffer:b_keys offset:0 atIndex:2];
                    [enc setBytes:&np_256_b length:sizeof(np_256_b) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(64, 4096, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];

                    [enc setComputePipelineState:pso_ln_f32];
                    [enc setBuffer:b_keys offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:DL.norm4_w atIndex:1];
                    [enc setBuffer:weights.buf offset:DL.norm4_b atIndex:2];
                    [enc setBytes:&np_img_ln length:sizeof(np_img_ln) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    finish_compute(enc);
                }
            }

            // 3. Final Token-to-Image Attention + norm_final_attn
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_vec_add_f32];
                [enc setBuffer:b_q_tok offset:0 atIndex:0];
                [enc setBuffer:b_tok_pe offset:0 atIndex:1];
                [enc setBuffer:b_tok_a offset:0 atIndex:2];
                [enc setBytes:&tok_n4 length:sizeof(int) atIndex:3];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)tok_n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setBuffer:b_keys offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:pe_dense atIndex:1];
                [enc setBuffer:b_keys_pe offset:0 atIndex:2];
                [enc setBytes:&img_n4 length:sizeof(int) atIndex:3];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)img_n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_linear_f32(enc, b_tok_a, 0, dec_final_t2i.qw, dec_final_t2i.qb, b_tok_b, 0, n_tok, 128, 256, 0);
                finish_compute(enc);
            }
            decoder_gemm(mm_dec_4096_256_128, m_keys_pe, dec_final_t2i.m_k, m_img_128_a);
            decoder_gemm(mm_dec_4096_256_128, m_keys, dec_final_t2i.m_v, m_img_128_b);
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_add_bias_res_f32];
                [enc setBuffer:b_img_128_a offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_final_t2i.kb atIndex:1];
                [enc setBuffer:b_img_128_a offset:0 atIndex:2];
                [enc setBytes:&np_128_b length:sizeof(np_128_b) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(32, 4096, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                [enc setBuffer:b_img_128_b offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_final_t2i.vb atIndex:1];
                [enc setBuffer:b_img_128_b offset:0 atIndex:2];
                [enc setBytes:&np_128_b length:sizeof(np_128_b) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(32, 4096, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                [enc setComputePipelineState:pso_dec_t2i];
                [enc setBuffer:b_tok_b offset:0 atIndex:0];
                [enc setBuffer:b_img_128_a offset:0 atIndex:1];
                [enc setBuffer:b_img_128_b offset:0 atIndex:2];
                [enc setBuffer:b_tok_c offset:0 atIndex:3];
                [enc setBytes:&n_tok length:sizeof(int) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_linear_f32(enc, b_tok_c, 0, dec_final_t2i.ow, dec_final_t2i.ob, b_q_tok, 0, n_tok, 256, 128, 2);

                [enc setComputePipelineState:pso_ln_f32];
                [enc setBuffer:b_q_tok offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_norm_final_w atIndex:1];
                [enc setBuffer:weights.buf offset:dec_norm_final_b atIndex:2];
                [enc setBytes:&np_tok_ln length:sizeof(np_tok_ln) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                finish_compute(enc);
            }

            // 4. Output Upscaling: ConvTranspose2d(256->64, k2, s2) + LN2d + GELU -> ConvTranspose2d(64->32, k2, s2) + GELU
            decoder_gemm(mm_dec_up0, m_keys, m_dec_up0, m_up0_raw);
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_up0];
                [enc setBuffer:b_up0_raw offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_up0_b atIndex:1];
                [enc setBuffer:weights.buf offset:dec_up1_w atIndex:2];
                [enc setBuffer:weights.buf offset:dec_up1_b atIndex:3];
                [enc setBuffer:b_up0 offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                finish_compute(enc);
            }
            decoder_gemm(mm_dec_up3, m_up0, m_dec_up3, m_up1_raw);
            {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                [enc setComputePipelineState:pso_up1];
                [enc setBuffer:b_up1_raw offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:dec_up3_b atIndex:1];
                [enc setBuffer:b_up1 offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(32, 256, 256) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

                // 5. 4 Hypernetwork MLPs (queries[1..4] -> b_hyper_in[0..3, 32])
                for (int hi = 0; hi < 4; ++hi) {
                    NSUInteger tok_off = (NSUInteger)(1 + hi) * 256 * sizeof(float);
                    encode_linear_f32(enc, b_q_tok,    tok_off, dec_hyper_w[hi][0], dec_hyper_b[hi][0], b_hyper_h0, 0, 1, 256, 256, 1);
                    encode_linear_f32(enc, b_hyper_h0, 0,       dec_hyper_w[hi][1], dec_hyper_b[hi][1], b_hyper_h1, 0, 1, 256, 256, 1);
                    encode_linear_f32(enc, b_hyper_h1, 0,       dec_hyper_w[hi][2], dec_hyper_b[hi][2], b_hyper_in, (NSUInteger)hi * 32 * sizeof(float), 1, 32, 256, 0);
                }

                // 6. IoU Prediction Head (queries[0] -> b_iou_out[4])
                encode_linear_f32(enc, b_q_tok,    0, dec_iou_w[0], dec_iou_b[0], b_hyper_h0, 0, 1, 256, 256, 1);
                encode_linear_f32(enc, b_hyper_h0, 0, dec_iou_w[1], dec_iou_b[1], b_hyper_h1, 0, 1, 256, 256, 1);
                encode_linear_f32(enc, b_hyper_h1, 0, dec_iou_w[2], dec_iou_b[2], b_iou_out,  0, 1, 4,   256, 0);

                // 7. Mask dot product -> b_low_res [4, 256, 256]
                [enc setComputePipelineState:pso_hyper_dot];
                [enc setBuffer:b_hyper_in offset:0 atIndex:0];
                [enc setBuffer:b_up1 offset:0 atIndex:1];
                [enc setBuffer:b_low_res offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // 8. Two-step exact bilinear PostprocessMasks on GPU
                SamBilinearParams bp1 { 256, 256, in_h, in_w, 1024, 1024, c_off, c_out, return_logits, 0 };
                [enc setComputePipelineState:pso_bilin1];
                [enc setBuffer:b_low_res offset:0 atIndex:0];
                [enc setBuffer:b_mid_masks offset:0 atIndex:1];
                [enc setBytes:&bp1 length:sizeof(bp1) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)in_w, (NSUInteger)in_h, (NSUInteger)c_out)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                SamBilinearParams bp2 { in_h, in_w, orig_h, orig_w, orig_h, orig_w, 0, c_out, return_logits, 0 };
                [enc setComputePipelineState:(return_logits ? pso_bilin2_f32 : pso_bilin2_bool)];
                [enc setBuffer:b_mid_masks offset:0 atIndex:0];
                [enc setBuffer:b_out_masks offset:0 atIndex:1];
                [enc setBytes:&bp2 length:sizeof(bp2) atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)orig_w, (NSUInteger)orig_h, (NSUInteger)c_out)
                    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                finish_compute(enc);
            }

            close_compute();
            [cb commit];
            tfmetal::wait_until_done(cb);
            if (cb.error) {
                g_last_error = std::string("Decoder CB error: ") + [[cb.error localizedDescription] UTF8String];
                return false;
            }

            // Copy compact results to caller numpy buffers
            if (out_masks_buf) {
                memcpy(out_masks_buf, [b_out_masks contents], out_bytes);
            }
            if (out_iou) {
                const float* iou_all = (const float*)[b_iou_out contents];
                for (int c = 0; c < c_out; ++c) out_iou[c] = iou_all[c_off + c];
            }
            if (out_low_res) {
                const float* lr_all = (const float*)[b_low_res contents];
                memcpy(out_low_res, lr_all + c_off * 65536, (size_t)c_out * 65536 * sizeof(float));
            }
            if (out_ms) {
                *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            return true;
        }
    }

    ~SamEngine() {
        m4.destroy();
        tfmetal::unmap_weights(weights);
        tfmetal::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

void tf_sam_destroy(void* handle);
void* tf_sam_create(const char* sam_msl_path, const char* tfw_path) {
    auto* eng = new SamEngine();
    if (!eng->init(sam_msl_path, tfw_path)) {
        delete eng;
        return nullptr;
    }
    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_sam_destroy(eng);
        return nullptr;
    }
    return eng;
}

void tf_sam_destroy(void* handle) {
    delete static_cast<SamEngine*>(handle);
}

const char* tf_sam_last_error() {
    return g_last_error.c_str();
}

int tf_sam_set_image_u8(
    void* handle,
    const uint8_t* rgb_hwc,
    int orig_h, int orig_w,
    int is_bgr,
    int layers_per_commit,
    double* out_ms)
{
    auto* eng = static_cast<SamEngine*>(handle);
    if (!eng || !rgb_hwc) { g_last_error = "Null arg"; return -1; }
    return eng->set_image_u8(rgb_hwc, orig_h, orig_w, is_bgr, layers_per_commit, out_ms) ? 0 : -1;
}

int tf_sam_set_image_chw_f32(
    void* handle,
    const float* chw,
    int in_h, int in_w,
    int orig_h, int orig_w,
    int layers_per_commit,
    double* out_ms)
{
    auto* eng = static_cast<SamEngine*>(handle);
    if (!eng || !chw) { g_last_error = "Null arg"; return -1; }
    return eng->set_image_chw_f32(chw, in_h, in_w, orig_h, orig_w, layers_per_commit, out_ms) ? 0 : -1;
}

int tf_sam_get_image_embedding(void* handle, float* out_chw_256x64x64) {
    auto* eng = static_cast<SamEngine*>(handle);
    if (!eng || !out_chw_256x64x64) { g_last_error = "Null arg"; return -1; }
    return eng->get_image_embedding(out_chw_256x64x64) ? 0 : -1;
}

int tf_sam_predict(
    void* handle,
    const float* point_coords,
    const int*   point_labels,
    int n_points,
    const float* box_xyxy,
    int has_box,
    const float* mask_input_256x256,
    int has_mask_input,
    int multimask_output,
    int return_logits,
    void*  out_masks_buf,
    float* out_iou,
    float* out_low_res,
    double* out_ms)
{
    auto* eng = static_cast<SamEngine*>(handle);
    if (!eng) { g_last_error = "Null handle"; return -1; }
    return eng->predict(
        point_coords, point_labels, n_points,
        box_xyxy, has_box,
        mask_input_256x256, has_mask_input,
        multimask_output, return_logits,
        out_masks_buf, out_iou, out_low_res, out_ms) ? 0 : -1;
}

} // extern "C"
