// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-CUDA Vision Transformer Engine (tf_vit_cuda_engine.cpp)
// Zero PyTorch / ONNX / TensorRT / cuDNN — libcuda + libcudart + libnvrtc + libcublasLt only!
//
// Supports ALL 5 HuggingFace Vision models in ONE config-driven `.so` (`libtf_vit_cuda.so`):
//   1. CLIP (`openai/clip-vit-base-patch32`, `openai/clip-vit-large-patch14`)
//   2. SigLIP (`google/siglip-base-patch16-224`, full MAP head)
//   3. DINOv2 (`facebook/dinov2-base`, LayerScale + runtime 2D Keys bicubic pos_embed)
//   4. Depth-Anything-V2 (`depth-anything/Depth-Anything-V2-Small-hf`, 100% Bare-CUDA NHWC DPT Neck + Head!)
//
// Consumes the EXACT SAME `.tfw` + `.tfw.json` files produced by `pack_vit_weights.py`!
// Captures per-shape CUDA Graphs automatically for zero CPU launch overhead.

#include "tf_cuda_core.h"
#include "tf_cuda_lean_gemm.h"
#include "tf_even_plan.h"
#include "tf_lists.h"
#include "tf_photo.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

// Must match tf_vit_cuda.cuh byte-for-byte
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
struct TextEmbedParams    { int B, S, D, vocab_size, max_pos; float eps; int stride; };
struct Rope2DParams       { int B, S, N_p, num_prefix, H, Dh; };
struct SwiGLUParams       { int M, N; };
struct SliceBiasParams    { int B, N, N_pad, has_bias; };
struct PoolLnParams       { int B, S, D, pool_mode, eos_token_id; float eps; };
struct ResLnParams        { int M, D; float eps; };
struct ResPartsParams     { int M, D, parts; float eps; int dead_a_row, dead_b_row; };
using tfeven::EvenParams;
using tfeven::EVEN_PARTS; using tfeven::EVEN_BIAS; using tfeven::EVEN_ACT;
struct BiasActParams      { int M, N; };
struct ClsLnParams        { int B, S, D; float eps; };
struct UnshuffleParams    { int B, H, W, C, S; };
struct Im2ColS2Params     { int B, H, W, H_out, W_out, C; };
struct Conv3x3Params      { int B, H, W, C_in, C_out; };
struct BilinearProjParams { int B, H_in, W_in, H_out, W_out, C; };
struct HeadConv23Params   { int B, H, W, is_metric; float max_depth; };
struct UpsampleParams     { int B, H_in, W_in, H_out, W_out, C; };
struct DepthHead3Params   { int B, H, W, C, is_metric; float max_depth; };
struct PoseHeadParams     { int B, H_p, W_p, K, rows, scale; };

constexpr int ACT_GELU_EXACT  = 0;
constexpr int ACT_GELU_QUICK  = 1;
constexpr int ACT_GELU_TANH   = 2;

constexpr int HEAD_CLIP_PROJ  = 0;
constexpr int HEAD_SIGLIP_MAP = 1;
constexpr int HEAD_DINOV2     = 2;
constexpr int HEAD_DPT_DEPTH  = 3;
constexpr int HEAD_VITPOSE    = 4;  // commuted simple decoder -> [B, K, H_p*s, W_p*s]
constexpr int HEAD_VIT_CLS    = 5;  // ViTForImageClassification: post_ln(cls) @ W^T + b
constexpr int HEAD_TEXT_POOL  = 6;  // CLIP / SigLIP text tower: post_ln(x[pool]) @ W^T [+ b]

struct TFViTConfig {
    int patch_size = 14;
    int patch_pad = 0;
    int patch_k_raw = 588;
    int patch_w_f32 = 0;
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
    uint64_t ln1_w = 0, ln1_b = 0;
    uint64_t qkv_w = 0, qkv_b = 0;
    uint64_t out_w = 0, out_b = 0;
    uint64_t ls1 = 0;
    uint64_t ln2_w = 0, ln2_b = 0;
    uint64_t fc1_w = 0, fc1_b = 0;
    uint64_t fc1_lost = 0;  // what FP16 took from fc1_w, in the first blocks of DINOv2
    uint64_t fc2_w = 0, fc2_b = 0;
    uint64_t ls2 = 0;
};

struct FuseOffs {
    uint64_t r1_c1_w = 0, r1_c1_b = 0, r1_c2_w = 0, r1_c2_b = 0;
    uint64_t r2_c1_w = 0, r2_c1_b = 0, r2_c2_w = 0, r2_c2_b = 0;
    uint64_t proj_w = 0, proj_b = 0;
};

// The token ids and the attention mask of a caller. Mirrored in tf_vit_cuda.cuh.
struct TextRowsParams {
    const void* ids;
    const void* mask;
    long long* facts;
    unsigned long long mask_one;
    int B, S, eos, ids_i64, mask_bytes, ticket, vocab_size;
};

// One call with images, texts or both, all in memory of the card. Mirrored by _RUN in engines/vit.py.
struct TfViTRun {
    uint64_t pixels, ids, mask, stream;
    uint64_t image_features, image_pooled, image_tokens;  // only the features must be there
    uint64_t text_features, text_pooled, text_tokens;
    uint64_t logits, scale;                               // [texts, images] and the logarithm of their factor
    uint64_t mask_one;
    int32_t images, height, width, texts, length, mask_bytes, flags, reserved;
};
enum { RUN_PIXELS_F16 = 1, RUN_OUT_F16 = 2, RUN_IDS_I64 = 4, RUN_SCALE_F16 = 8, RUN_NORMALIZE = 16, RUN_GRAPH = 32 };

struct GraphKey {
    int is_u8, B, H_in, W_in, H, W, l2_norm, want_tokens, has_pool_idx, in_f16;
    bool operator==(const GraphKey& o) const {
        return is_u8 == o.is_u8 && B == o.B && H_in == o.H_in && W_in == o.W_in &&
               H == o.H && W == o.W && l2_norm == o.l2_norm && want_tokens == o.want_tokens &&
               has_pool_idx == o.has_pool_idx && in_f16 == o.in_f16;
    }
};
struct GraphKeyHash {
    size_t operator()(const GraphKey& k) const {
        size_t h = (size_t)k.is_u8 + 1;
        auto mix = [&](int v) { h ^= (size_t)v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.B); mix(k.H_in); mix(k.W_in); mix(k.H); mix(k.W); mix(k.l2_norm); mix(k.want_tokens); mix(k.has_pool_idx); mix(k.in_f16);
        return h;
    }
};

static thread_local std::string g_last_error;

static bool parse_vit_json(
    const std::string& json_path,
    TFViTConfig& cfg,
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

    cfg.patch_size      = c->get_int("patch_size", 14);
    cfg.patch_pad       = c->get_int("patch_pad", 0);
    cfg.patch_k_raw     = c->get_int("patch_k_raw", 3 * cfg.patch_size * cfg.patch_size);
    cfg.patch_k_pad     = c->get_int("patch_k_pad", ((cfg.patch_k_raw + 15) / 16) * 16);
    cfg.patch_w_f32     = c->get_int("patch_w_f32", 0);
    cfg.base_img_h      = c->get_int("base_img_h", 224);
    cfg.base_img_w      = c->get_int("base_img_w", 224);
    cfg.default_img_h   = c->get_int("default_img_h", cfg.base_img_h);
    cfg.default_img_w   = c->get_int("default_img_w", cfg.base_img_w);
    cfg.hidden_dim      = c->get_int("hidden_dim", 768);
    cfg.num_layers      = c->get_int("num_layers", 12);
    cfg.num_heads       = c->get_int("num_heads", 12);
    cfg.head_dim        = c->get_int("head_dim", cfg.hidden_dim / cfg.num_heads);
    cfg.mlp_dim         = c->get_int("mlp_dim", cfg.hidden_dim * 4);
    cfg.ln_eps          = c->get_float("ln_eps", 1e-6f);
    cfg.has_cls_token   = c->get_int("has_cls_token", 1);
    cfg.num_register_tokens = c->get_int("num_register_tokens", 0);
    cfg.has_pos_embed   = c->get_int("has_pos_embed", 1);
    cfg.has_rope_2d     = c->get_int("has_rope_2d", 0);
    cfg.rope_theta      = c->get_float("rope_theta", 100.0f);
    cfg.use_gated_mlp   = c->get_int("use_gated_mlp", 0);
    cfg.is_text         = c->get_int("is_text", 0);
    cfg.is_causal       = c->get_int("is_causal", 0);
    cfg.vocab_size      = c->get_int("vocab_size", 0);
    cfg.max_pos         = c->get_int("max_pos", 77);
    cfg.text_pool_mode  = c->get_int("text_pool_mode", 0);
    cfg.eos_token_id    = c->get_int("eos_token_id", 2);
    cfg.has_patch_bias  = c->get_int("has_patch_bias", 1);
    cfg.has_pre_ln      = c->get_int("has_pre_ln", 0);
    cfg.has_post_ln     = c->get_int("has_post_ln", 1);
    cfg.has_layerscale  = c->get_int("has_layerscale", 0);
    cfg.act_type        = c->get_int("act_type", 0);
    cfg.head_type       = c->get_int("head_type", 0);
    cfg.has_visual_proj = c->get_int("has_visual_proj", 0);
    cfg.has_head_bias   = c->get_int("has_head_bias", 0);
    cfg.has_map_head    = c->get_int("has_map_head", 0);
    cfg.proj_dim        = c->get_int("proj_dim", cfg.hidden_dim);
    cfg.proj_dim_pad    = c->get_int("proj_dim_pad", cfg.proj_dim);
    cfg.dpt_fusion_dim  = c->get_int("dpt_fusion_dim", 0);
    cfg.dpt_head_dim    = c->get_int("dpt_head_dim", 0);
    cfg.dpt_is_metric   = c->get_int("dpt_is_metric", 0);
    cfg.dpt_max_depth   = c->get_float("dpt_max_depth", 1.0f);
    cfg.pose_rows       = c->get_int("head_rows", 0);
    cfg.pose_joints     = c->get_int("heatmap_channels", 0);
    cfg.pose_scale      = c->get_int("scale_factor", 4);

    if (const auto* taps = c->get("dpt_tap_layers"); taps && taps->aval.size() == 4) {
        for (int i = 0; i < 4; ++i) cfg.dpt_tap_layers[i] = taps->aval[i].as_int(-1);
    }
    if (const auto* nd = c->get("dpt_neck_dims"); nd && nd->aval.size() == 4) {
        for (int i = 0; i < 4; ++i) cfg.dpt_neck_dims[i] = nd->aval[i].as_int(0);
    }
    if (const auto* mn = c->get("norm_mean"); mn && mn->aval.size() == 3) {
        for (int i = 0; i < 3; ++i) cfg.norm_mean[i] = mn->aval[i].as_float(0.5f);
    }
    if (const auto* sd = c->get("norm_std"); sd && sd->aval.size() == 3) {
        for (int i = 0; i < 3; ++i) cfg.norm_std[i] = sd->aval[i].as_float(0.5f);
    }
    for (const auto& kv : t->oval) {
        offsets[kv.first] = kv.second->as_u64(0);
    }
    return true;
}

static inline void free_dev(void*& p) { if (p) { cudaFree(p); p = nullptr; } }
static inline void free_pin(void*& p) { if (p) { cudaFreeHost(p); p = nullptr; } }

struct LtAdapter {
    tfcuda::Context* ctx = nullptr;
    bool failed = false;  // a product of the current forward did not start
    void gemm_nt(const void* dX, const void* dW, void* dY,
                 int M, int N, int K, bool out_f32, float alpha = 1.0f, float beta = 0.0f,
                 cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT, const void* bias = nullptr) {
        failed |= !tfcuda::lt_gemm_nt(*ctx, M, N, K,
                                      CUDA_R_16F, dX, CUDA_R_16F, dW,
                                      out_f32 ? CUDA_R_32F : CUDA_R_16F, dY,
                                      alpha, beta, epilogue, bias, CUDA_R_16F);
    }
    void destroy() {}
};

struct ViTCudaEngine {
    tfcuda::Context ctx;
    tfcuda::DeviceWeights weights;
    LtAdapter lt;
    TFViTConfig cfg;
    std::unordered_map<std::string, uint64_t> offsets;
    CUmodule mod = nullptr;

    // Weight offsets
    uint64_t patch_w = 0, patch_b = 0, cls_token = 0, reg_tokens = 0, pos_embed = 0, tok_embed = 0;
    uint64_t pre_ln_w = 0, pre_ln_b = 0, post_ln_w = 0, post_ln_b = 0;
    std::vector<LayerOffs> layers;

    uint64_t head_proj_w = 0, head_proj_b = 0;
    uint64_t head_q_probe = 0, head_kv_w = 0, head_kv_b = 0;
    uint64_t head_out_w = 0, head_out_b = 0, head_ln_w = 0, head_ln_b = 0;
    uint64_t head_fc1_w = 0, head_fc1_b = 0, head_fc2_w = 0, head_fc2_b = 0;

    uint64_t dpt_reasm_proj_w[4] = {}, dpt_reasm_proj_b[4] = {};
    uint64_t dpt_reasm0_res_w = 0, dpt_reasm0_res_b = 0;
    uint64_t dpt_reasm1_res_w = 0, dpt_reasm1_res_b = 0;
    uint64_t dpt_reasm3_res_w = 0, dpt_reasm3_res_b = 0;
    uint64_t dpt_neck_conv_w[4] = {};
    FuseOffs dpt_fuse[4];
    uint64_t dpt_head_c1_w = 0, dpt_head_c1_b = 0;
    uint64_t dpt_head_c2_w = 0, dpt_head_c2_b = 0;
    uint64_t dpt_head_c3_w = 0, dpt_head_c3_b = 0;

    // ViTPose commuted head: ReLU(LN(x)) @ tap_w^T, then upsample + shifted tap sum
    uint64_t pose_tap_w = 0, pose_tap_b = 0;
    CUfunction fn_pose_ln_relu = nullptr, fn_pose_taps = nullptr;
    void* d_pose_proj = nullptr;  // fp32 [B*S, pose_rows]

    // Kernel functions
    CUfunction fn_ln_f16 = nullptr, fn_ln_inp = nullptr, fn_ln_inp_and_f16 = nullptr;
    CUfunction fn_nchw_patches = nullptr, fn_nchw_f16_patches_f32 = nullptr, fn_nchw_patches_f16 = nullptr, fn_nchw_f16_patches_f16 = nullptr, fn_u8_patches = nullptr;
    CUfunction fn_pos_interp = nullptr, fn_embed_asm = nullptr;
    CUfunction fn_flash_attn = nullptr, fn_flash_attn_causal = nullptr, fn_flash_attn_gen = nullptr;
    CUfunction fn_text_embed_ln = nullptr, fn_rope2d_qkv = nullptr;
    CUfunction fn_bias_swiglu = nullptr, fn_pool_ln = nullptr, fn_slice_bias_f32 = nullptr;
    CUfunction fn_res_nols_doln = nullptr, fn_res_nols_doln_split = nullptr, fn_res_nols_noln = nullptr;
    CUfunction fn_res_add_f16_doln = nullptr, fn_res_add_f16_doln_split = nullptr, fn_res_add_f16_noln = nullptr;
    CUfunction fn_res_ls_doln = nullptr, fn_res_ls_noln = nullptr, fn_res_ls_doln_split = nullptr;
    CUfunction fn_res_ls_w1_doln = nullptr, fn_res_ls_w1_noln = nullptr;
    CUfunction fn_res_ls_f32_to_h16_doln = nullptr, fn_res_ls_h16_doln = nullptr, fn_res_ls_h16_noln = nullptr;
    CUfunction fn_res_ls_w1_f32_to_h16_doln = nullptr, fn_res_ls_h16_w1_doln = nullptr, fn_res_ls_h16_w1_noln = nullptr;
    CUfunction fn_res_ls_w1_768_f32_to_h16_doln = nullptr, fn_res_ls_h16_w1_768_doln = nullptr, fn_res_ls_h16_w1_768_noln = nullptr;
    CUfunction fn_dpt_tap_ln_h16 = nullptr;
    CUfunction fn_res_ls_f32_doln = nullptr, fn_res_ls_f32_noln = nullptr;
    CUfunction fn_parts_doln = nullptr, fn_parts_noln = nullptr, fn_parts_ls_doln = nullptr, fn_parts_ls_noln = nullptr;
    // Residual steps of large CLIP batches: [product in FP32 parts, or whole in FP16][ff, fh, hh, hf, hf without a norm]
    CUfunction fn_res_f16[2][5] = {};
    CUfunction fn_parts_ls_f32_to_h16_doln = nullptr, fn_parts_ls_h16_doln = nullptr, fn_parts_ls_h16_noln = nullptr;
    CUfunction fn_bias_act = nullptr, fn_bias_act_f32 = nullptr, fn_bias_act_f32_split = nullptr;
    CUfunction fn_add_bias_f16 = nullptr, fn_add_bias_f32_to_f16 = nullptr;
    CUfunction fn_cls_ln = nullptr, fn_l2_norm = nullptr, fn_gather_cls = nullptr;
    CUfunction fn_gather_cls_pair = nullptr, fn_cls_attn = nullptr, fn_f32_to_f16 = nullptr, fn_i64_to_i32 = nullptr;
    CUfunction fn_flash_attn_causal_lens = nullptr, fn_text_rows = nullptr, fn_pair_logits = nullptr;
    CUfunction fn_siglip_map_attn = nullptr;
    CUfunction fn_dpt_tap_ln = nullptr, fn_dpt_unshuffle = nullptr, fn_dpt_im2col_s2 = nullptr;
    CUfunction fn_dpt_conv_plain = nullptr, fn_dpt_conv_bias = nullptr, fn_dpt_conv_bias_relu = nullptr;
    CUfunction fn_dpt_conv_pre = nullptr, fn_dpt_conv_pre_r1 = nullptr, fn_dpt_conv_pre_r2 = nullptr;
    CUfunction fn_dpt_bilinear = nullptr, fn_dpt_bilinear_proj = nullptr;
    CUfunction fn_dpt_head23 = nullptr, fn_dpt_head3 = nullptr;

    std::vector<void*> d_qkv_b_f16;  // for the cuBLASLt bias epilogue

    // Reusable Device & Pinned Host I/O Buffers
    size_t cap_in_bytes = 0;
    void* d_in = nullptr;
    void* h_in_pin = nullptr;

    size_t cap_out_primary_bytes = 0;
    void* d_out_primary = nullptr;
    void* h_out_primary_pin = nullptr;

    size_t cap_out_tokens_bytes = 0;
    void* d_out_tokens = nullptr;
    void* h_out_tokens_pin = nullptr;

    // Caller-stream ordering for tf_vit_forward_device (created on first device call, timing disabled).
    cudaEvent_t ev_caller = nullptr, ev_done = nullptr;
    cudaStream_t last_exec_stream = nullptr;  // null: no pass is under way

    // ViT Workspace
    int cap_B = 0, cap_S = 0, cap_Np = 0;
    void *d_patches = nullptr, *d_patch_out = nullptr;
    void* d_patch_w = nullptr;      // FP32 copy of the patch weights of an older FP16 pack
    void* d_patch_w_f16 = nullptr;  // FP16 copy of patch weights for Tensor Core patch_embed (SigLIP / ViT-cls)
    void *d_res = nullptr, *d_res_h16 = nullptr, *d_xnorm = nullptr, *d_qkv = nullptr;
    void *d_attn = nullptr, *d_mlp = nullptr, *d_mlp_gate = nullptr, *d_fc1_f32 = nullptr;
    std::vector<void*> d_split_fc1_w; // FC1 weights of the first blocks in two parts, see split_norm
    std::vector<void*> d_split_fc2_w; // FC2 weights of the first blocks in two parts, see split_mlp
    void *d_cls_f16 = nullptr, *d_cls_f32 = nullptr, *d_head_pad = nullptr;
    void *d_pool_idx = nullptr;
    size_t cap_pool_idx_bytes = 0;
    void* h_facts = nullptr;   // what vit_text_rows found, one entry per row
    size_t cap_facts = 0;
    int ticket = 0;
    void *d_map_a = nullptr, *d_map_norm = nullptr, *d_map_mlp = nullptr;

    // Cached interpolated pos_embed
    int cached_pos_h = -1, cached_pos_w = -1;
    size_t cap_pos_bytes = 0;
    void* d_pos_interp = nullptr;

    // Cached DINOv3 2D RoPE cos/sin tables [N_p, Dh/2]
    int cached_rope_h = -1, cached_rope_w = -1;
    size_t cap_rope_bytes = 0;
    void *d_rope_cos = nullptr, *d_rope_sin = nullptr;

    // DPT Workspace
    int cap_dpt_B = 0, cap_dpt_H = 0, cap_dpt_W = 0;
    void* d_dpt_tap[4] = {};
    void* d_dpt_feat[4] = {};
    void *d_dpt_a = nullptr, *d_dpt_b = nullptr, *d_dpt_fused = nullptr, *d_dpt_col = nullptr;

    // Lazy FP16 FC1 bias cache for fused CUBLASLT_EPILOGUE_GELU_BIAS (eliminates unfused vit_bias_act DRAM pass!)
    bool fc1_b_f16_ready = false;
    std::vector<void*> d_fc1_b_f16;
    std::unordered_map<int, bool> gelu_bias_epi_ok;
    tfeven::Kernels even;
    // The products of the layers in kernels for a card at its power limit (tf_cuda_lean_gemm.h), with a packed copy of the weights.
    using Lean = tfcuda::LeanGemm;
    Lean lean;
    bool lean_asked = false, lean_ready = false, lean_large = false;  // ready: tiles of 64 rows, large: also the ones of 256
    bool lean_even = false;  // a newer card than Turing: every core gets the same share

    // Per-shape CUDA Graph cache (0 = unseen -> eager warm; 1 = capture & launch; exec != null -> replay!)
    struct GraphSlot {
        int seen = 0;
        cudaGraphExec_t exec = nullptr;
    };
    std::unordered_map<GraphKey, GraphSlot, GraphKeyHash> graph_cache;

    // Required tensor: a missing key is recorded and fails create (never silent offset 0).
    mutable std::string missing_key;
    uint64_t off(const std::string& k) const { return tfcuda::tfw_require(offsets, k, missing_key); }
    uint64_t off_opt(const std::string& k) const { return tfcuda::tfw_optional(offsets, k); }

    const void* wptr(uint64_t o) const { return weights.at(o); }

    void clear_graphs() {
        if (last_exec_stream) {
            cudaStreamSynchronize(last_exec_stream);
            last_exec_stream = nullptr;
        }
        for (auto& kv : graph_cache) {
            if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
        }
        graph_cache.clear();
    }

    bool ensure_io_pair(void*& d_buf, void*& h_buf, size_t& cap_bytes, size_t bytes, const char* label) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need <= cap_bytes) return true;
        void* nd = nullptr;
        void* nh = nullptr;
        if (cudaMalloc(&nd, need) != cudaSuccess || cudaMallocHost(&nh, need) != cudaSuccess) {
            free_dev(nd);
            free_pin(nh);
            g_last_error = std::string("cudaMalloc failed for ") + label;
            return false;
        }
        clear_graphs();
        free_dev(d_buf);
        free_pin(h_buf);
        d_buf = nd;
        h_buf = nh;
        cap_bytes = need;
        return true;
    }

    bool ensure_input_buf(size_t bytes) {
        return ensure_io_pair(d_in, h_in_pin, cap_in_bytes, bytes, "vit input buffer");
    }

    bool ensure_output_primary(size_t bytes) {
        return ensure_io_pair(d_out_primary, h_out_primary_pin, cap_out_primary_bytes, bytes, "vit primary output");
    }

    bool ensure_output_tokens(size_t bytes) {
        return ensure_io_pair(d_out_tokens, h_out_tokens_pin, cap_out_tokens_bytes, bytes, "vit token output");
    }

    void free_vit_workspace() {
        free_dev(d_patches); free_dev(d_patch_out);
        free_dev(d_res); free_dev(d_res_h16); free_dev(d_xnorm); free_dev(d_qkv);
        free_dev(d_attn); free_dev(d_mlp); free_dev(d_mlp_gate); free_dev(d_fc1_f32);
        free_dev(d_cls_f16); free_dev(d_cls_f32); free_dev(d_head_pad);
        free_dev(d_map_a); free_dev(d_map_norm); free_dev(d_map_mlp);
        free_dev(d_pose_proj);
        cap_B = cap_S = cap_Np = 0;
    }

    bool ensure_vit_workspace(int B, int H_p, int W_p, int S_override = 0) {
        int N_p = H_p * W_p;
        int S = S_override > 0 ? S_override : (cfg.has_cls_token + cfg.num_register_tokens + N_p);
        int D = cfg.hidden_dim;
        if (B <= cap_B && S <= cap_S && N_p <= cap_Np) return true;

        clear_graphs();
        int nB = std::max(B, cap_B);
        int nS = std::max(S, cap_S);
        int nNp = std::max(N_p, cap_Np);
        size_t nM = (size_t)nB * nS;
        size_t nMp = (size_t)std::max(nNp, 1) * nB;

        free_vit_workspace();

        auto alloc = [](void*& p, size_t bytes) -> bool {
            return cudaMalloc(&p, std::max<size_t>(bytes, 256)) == cudaSuccess;
        };
        bool ok = true;
        if (!cfg.is_text) {
            ok = ok && alloc(d_patches, nMp * cfg.patch_k_pad * 4);
            ok = ok && alloc(d_patch_out, nMp * D * 4);
        }
        ok = ok && alloc(d_res, nM * D * 4);
        if (use_f16_res_after_l1() || f16_res_rows((int)nM)) ok = ok && alloc(d_res_h16, nM * D * 2);
        // A matrix in the tiles of tf_cuda_lean_gemm.h, and the one that such a product reads, have room for whole tiles.
        const size_t nT = (nM + Lean::kRows - 1) / Lean::kRows * Lean::kRows;
        ok = ok && alloc(d_xnorm, nT * D * 2 * (split_norm(0) ? 2 : 1));
        ok = ok && alloc(d_qkv, nM * 3 * D * 2);
        ok = ok && alloc(d_attn, nT * D * 2);
        ok = ok && alloc(d_mlp, nT * cfg.mlp_dim * 2 * (split_mlp(0) ? 2 : 1));
        if (cfg.use_gated_mlp) ok = ok && alloc(d_mlp_gate, nM * (2 * cfg.mlp_dim) * 2);
        if (wide_fc1(0)) ok = ok && alloc(d_fc1_f32, nM * cfg.mlp_dim * 4);
        ok = ok && alloc(d_cls_f16, (size_t)nB * D * 2);
        ok = ok && alloc(d_cls_f32, (size_t)nB * D * 4);
        if (cfg.head_type == HEAD_VIT_CLS || cfg.head_type == HEAD_TEXT_POOL) {
            ok = ok && alloc(d_head_pad, (size_t)nB * std::max(cfg.proj_dim_pad, cfg.proj_dim) * 4);
        }
        if (cfg.head_type == HEAD_SIGLIP_MAP) {
            ok = ok && alloc(d_map_a, (size_t)nB * D * 2);
            ok = ok && alloc(d_map_norm, (size_t)nB * D * 2);
            ok = ok && alloc(d_map_mlp, (size_t)nB * cfg.mlp_dim * 2);
        }
        if (cfg.head_type == HEAD_VITPOSE) ok = ok && alloc(d_pose_proj, nM * cfg.pose_rows * 4);
        if (!ok) {
            free_vit_workspace();
            g_last_error = "cudaMalloc failed for vit workspace";
            return false;
        }
        cap_B = nB; cap_S = nS; cap_Np = nNp;
        return true;
    }

    bool ensure_pool_idx_buf(int B) {
        size_t need = std::max<size_t>((size_t)B * 2 * sizeof(int), 512);  // the positions, then the lengths of the rows
        if (need <= cap_pool_idx_bytes) return true;
        void* nd = nullptr;
        if (cudaMalloc(&nd, need) != cudaSuccess) {
            g_last_error = "cudaMalloc failed for vit pool_idx buffer";
            return false;
        }
        clear_graphs();
        free_dev(d_pool_idx);
        d_pool_idx = nd;
        cap_pool_idx_bytes = need;
        return true;
    }

    int* row_lens() const { return static_cast<int*>(d_pool_idx) + cap_pool_idx_bytes / (2 * sizeof(int)); }

    bool ensure_rope2d(int H_p, int W_p) {
        if (!cfg.has_rope_2d || (cached_rope_h == H_p && cached_rope_w == W_p)) return true;
        int N_p = H_p * W_p;
        int half_dh = cfg.head_dim / 2;
        int q_dh = cfg.head_dim / 4;
        size_t need = (size_t)N_p * half_dh * sizeof(float);
        if (need > cap_rope_bytes) {
            void *nc = nullptr, *ns = nullptr;
            if (cudaMalloc(&nc, need) != cudaSuccess || cudaMalloc(&ns, need) != cudaSuccess) {
                free_dev(nc); free_dev(ns);
                g_last_error = "cudaMalloc failed for vit 2D RoPE tables";
                return false;
            }
            clear_graphs();
            free_dev(d_rope_cos);
            free_dev(d_rope_sin);
            d_rope_cos = nc;
            d_rope_sin = ns;
            cap_rope_bytes = need;
        }
        std::vector<float> inv_freq((size_t)q_dh);
        for (int k = 0; k < q_dh; ++k) {
            double exp_v = (4.0 * (double)k) / (double)cfg.head_dim;
            inv_freq[(size_t)k] = (float)(1.0 / std::pow((double)cfg.rope_theta, exp_v));
        }
        std::vector<float> h_cos((size_t)N_p * half_dh);
        std::vector<float> h_sin((size_t)N_p * half_dh);
        constexpr double kTwoPi = 6.283185307179586476925286766559;
        for (int py = 0; py < H_p; ++py) {
            double cy = 2.0 * (((double)py + 0.5) / (double)H_p) - 1.0;
            for (int px = 0; px < W_p; ++px) {
                double cx = 2.0 * (((double)px + 0.5) / (double)W_p) - 1.0;
                size_t row = (size_t)(py * W_p + px) * half_dh;
                for (int k = 0; k < q_dh; ++k) {
                    double ay = kTwoPi * cy * (double)inv_freq[(size_t)k];
                    double ax = kTwoPi * cx * (double)inv_freq[(size_t)k];
                    h_cos[row + k]        = (float)std::cos(ay);
                    h_sin[row + k]        = (float)std::sin(ay);
                    h_cos[row + q_dh + k] = (float)std::cos(ax);
                    h_sin[row + q_dh + k] = (float)std::sin(ax);
                }
            }
        }
        if (tfcuda::upload(ctx, d_rope_cos, h_cos.data(), need) != cudaSuccess ||
            tfcuda::upload(ctx, d_rope_sin, h_sin.data(), need) != cudaSuccess) {
            cached_rope_h = cached_rope_w = -1;
            g_last_error = "Failed to upload vit 2D RoPE tables";
            return false;
        }
        cached_rope_h = H_p;
        cached_rope_w = W_p;
        return true;
    }

    void free_dpt_workspace() {
        for (int s = 0; s < 4; ++s) { free_dev(d_dpt_tap[s]); free_dev(d_dpt_feat[s]); }
        free_dev(d_dpt_a); free_dev(d_dpt_b); free_dev(d_dpt_fused); free_dev(d_dpt_col);
        cap_dpt_B = cap_dpt_H = cap_dpt_W = 0;
    }

    bool ensure_dpt_workspace(int B, int H, int W) {
        if (B <= cap_dpt_B && H <= cap_dpt_H && W <= cap_dpt_W) return true;
        clear_graphs();
        int nB = std::max(B, cap_dpt_B);
        int nH = std::max(H, cap_dpt_H);
        int nW = std::max(W, cap_dpt_W);
        int H_p = nH / cfg.patch_size;
        int W_p = nW / cfg.patch_size;
        size_t N_p = (size_t)H_p * W_p;
        int D = cfg.hidden_dim;
        int F = cfg.dpt_fusion_dim;

        free_dpt_workspace();

        auto alloc = [](void*& p, size_t bytes) -> bool {
            return cudaMalloc(&p, std::max<size_t>(bytes, 4096)) == cudaSuccess;
        };
        bool ok = true;
        for (int s = 0; s < 4; ++s) ok = ok && alloc(d_dpt_tap[s], (size_t)nB * N_p * D * 2);
        ok = ok && alloc(d_dpt_feat[0], (size_t)nB * (4 * H_p) * (4 * W_p) * F * 2);
        ok = ok && alloc(d_dpt_feat[1], (size_t)nB * (2 * H_p) * (2 * W_p) * F * 2);
        ok = ok && alloc(d_dpt_feat[2], (size_t)nB * H_p * W_p * F * 2);
        ok = ok && alloc(d_dpt_feat[3], (size_t)nB * ((H_p + 1) / 2) * ((W_p + 1) / 2) * F * 2);

        size_t sz_296_f  = (size_t)nB * (8 * H_p) * (8 * W_p) * F * 2;
        size_t sz_full_h = (size_t)nB * nH * nW * std::max(F / 2, cfg.dpt_head_dim) * 2;
        size_t sz_r0     = (size_t)nB * N_p * (16 * cfg.dpt_neck_dims[0]) * 2;
        size_t sz_r3     = (size_t)nB * N_p * cfg.dpt_neck_dims[3] * 2;
        size_t max_ab    = std::max({sz_296_f, sz_full_h, sz_r0, sz_r3, (size_t)4096});
        ok = ok && alloc(d_dpt_a, max_ab);
        ok = ok && alloc(d_dpt_b, max_ab);
        ok = ok && alloc(d_dpt_fused, max_ab);

        size_t sz_col = (size_t)nB * ((H_p + 1) / 2) * ((W_p + 1) / 2) * 9 * cfg.dpt_neck_dims[3] * 2;
        ok = ok && alloc(d_dpt_col, std::max(sz_col, (size_t)4096));

        if (!ok) {
            free_dpt_workspace();
            g_last_error = "cudaMalloc failed for vit DPT workspace";
            return false;
        }
        cap_dpt_B = nB; cap_dpt_H = nH; cap_dpt_W = nW;
        return true;
    }

    // Tokens along one image side; the patch embedding pads every side by patch_pad.
    int grid(int n) const { return (n + 2 * cfg.patch_pad - cfg.patch_size) / cfg.patch_size + 1; }
    // DINOv2 and SigLIP early blocks can amplify MLP rounding on patch tokens. Keep the FC1 product in FP32
    // through bias+activation for the sensitive prefix blocks (L0..1), which also splits the LN2 output
    // (and SigLIP L0..1 MLP activation) into two FP16 parts, see vit_second_part.
    // For SigLIP MAP pooled-only calls (!want_tokens), standard FP16 + GELU epilogue stays well below stock FP16 drift.
    bool wide_fc1(int l, bool want_tokens = true) const {
        return !cfg.has_rope_2d && !cfg.use_gated_mlp &&
               ((cfg.head_type == HEAD_DINOV2 && cfg.act_type == ACT_GELU_EXACT && l < 2) ||
                (want_tokens && cfg.head_type == HEAD_SIGLIP_MAP && cfg.act_type == ACT_GELU_TANH &&
                 l < (cfg.base_img_h >= 384 ? 5 : 3)));
    }
    // What the first blocks of DINOv2 add to the residual stays in FP32: the later blocks amplify its rounding the most.
    bool wide_delta(int l) const { return cfg.has_layerscale && cfg.head_type == HEAD_DINOV2 && wide_fc1(l); }
    bool split_norm(int l, bool want_tokens = true) const {
        return wide_fc1(l, want_tokens) && (cfg.has_layerscale || cfg.head_type == HEAD_SIGLIP_MAP);
    }
    bool split_mlp(int l, bool want_tokens = true) const {
        return want_tokens && cfg.head_type == HEAD_SIGLIP_MAP && !cfg.has_rope_2d && !cfg.use_gated_mlp &&
               cfg.act_type == ACT_GELU_TANH && l < (cfg.base_img_h >= 384 ? 4 : 3);
    }
    bool wide_qkv(int l, bool want_tokens = true) const {
        (void)l; (void)want_tokens;
        return false;
    }
    // CLIP keeps the FP32 product for FP32 pixels: rounding them alone moves some images by 5e-3. FP16 pixels lose nothing more.
    bool f16_patch(bool want_tokens = true, bool in_f16 = false) const {
        return !cfg.is_text && (cfg.head_type == HEAD_VIT_CLS || (cfg.head_type == HEAD_CLIP_PROJ && in_f16) ||
                                (cfg.head_type == HEAD_SIGLIP_MAP && !want_tokens));
    }
    // Depth-Anything only. The tokens of DINOv2 would lose more than its first blocks may. Not with the products of lean_product on Turing:
    // their error and that of an FP16 residual together are more than that of the original model in FP16.
    bool use_f16_res_after_l1() const {
        return cfg.has_layerscale != 0 && !cfg.has_rope_2d && !cfg.use_gated_mlp && cfg.num_layers > 2 && cfg.head_type == HEAD_DPT_DEPTH &&
               (!lean_ready || lean_even);
    }
    // CLIP: a step of the residual moves 12 to 14 bytes per value with an FP32 residual, 8 with FP16. Once that no longer fits in L2,
    // DRAM limits the step, and FP16 is what the released FP16 model has there too.
    bool f16_res_rows(int M) const {
        const bool clip = cfg.head_type == HEAD_CLIP_PROJ || (cfg.head_type == HEAD_TEXT_POOL && cfg.is_causal);
        // "Fits": the values of one step take at most half of L2, as the bands of the products do.
        return clip && res_f16 && !cfg.has_layerscale && cfg.num_layers > 3 && cfg.hidden_dim % 128 == 0 && cfg.hidden_dim <= 1024 &&
               fn_res_f16[1][4] && ctx.l2_bytes > 0 && (int64_t)M * cfg.hidden_dim * 28 > ctx.l2_bytes;
    }
    bool res_f16 = true;

    // One of those steps: residual += product + bias, and the norm of the next products. `x` is the product, or null for FP32 parts of `e`.
    void launch_res_f16(int kind, const void* x, const EvenParams& e, int M, int D, const void* bias, const void* ln_w, const void* ln_b,
                        const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row)
    {
        const void* from = kind >= 2 ? d_res_h16 : d_res;
        void* to = kind == 1 || kind == 2 ? d_res_h16 : d_res;
        const void* parts = x ? x : even.parts;
        const void* no_scale = wptr(0);
        ResPartsParams p { M, D, x ? 1 : e.parts, cfg.ln_eps, dead_a_row % 128 ? 0 : dead_a_row, dead_b_row % 128 ? 0 : dead_b_row };
        void* args[] = { &from, &to, &parts, &bias, &no_scale, &ln_w, &ln_b, &d_xnorm, &p, &dead_a, &dead_b };
        launch(fn_res_f16[x ? 1 : 0][kind], (uint32_t)M, 1, 1, (uint32_t)(D / 4), 1, 1, args);
    }

    bool has_tokens() const { return cfg.head_type != HEAD_DPT_DEPTH && cfg.head_type != HEAD_VITPOSE; }
    size_t primary_per_image(int H, int W) const {
        if (cfg.head_type == HEAD_DPT_DEPTH) return (size_t)H * W;
        if (cfg.head_type == HEAD_VITPOSE)
            return (size_t)cfg.pose_joints * grid(H) * grid(W) * cfg.pose_scale * cfg.pose_scale;
        if (cfg.head_type == HEAD_VIT_CLS) return (size_t)cfg.proj_dim;
        if (cfg.head_type == HEAD_TEXT_POOL) return (size_t)(cfg.has_visual_proj ? cfg.proj_dim : cfg.hidden_dim);
        return (size_t)((cfg.head_type == HEAD_CLIP_PROJ && cfg.has_visual_proj) ? cfg.proj_dim : cfg.hidden_dim);
    }

    // Exact batch sizing for B <= 8 eliminates +33% (B=3->4) and +14% (B=7->8) padding waste
    // on memory/compute-bound cards (T4/L4); step-4 ladder for 9..32 caps graph cache growth.
    static int launched_images(int B, int use_cuda_graph) {
        if (!use_cuda_graph || B <= 8 || B > 32) return B;
        return (B + 3) & ~3;
    }

    // The most images that one pass can launch: the grids count tokens, depth rows and joints of all its images along y or z.
    int max_images(int H, int W) const {
        const uint64_t blocks = tfcuda::kMaxGridYZ, patches = (uint64_t)grid(H) * grid(W);
        uint64_t most = std::min(blocks, 4 * blocks / (cfg.has_cls_token + cfg.num_register_tokens + patches));  // 4 tokens in each block
        if (cfg.head_type == HEAD_VITPOSE) most = std::min(most, blocks / cfg.pose_joints);
        if (cfg.head_type == HEAD_DPT_DEPTH) {
            most = std::min(most, blocks / std::max(H, 32));  // output rows, or up to 32 tiles of channels
            if (cfg.dpt_fusion_dim != 64) most = std::min(most, 16 * blocks / (64 * patches));  // launch_add_bias_f16
        }
        return (int)std::max<uint64_t>(most, 1);
    }

    // The most images whose widest step of the depth head stays in the L2, on cards where that is more than one. There
    // the last layers read what the one before has just written, and a larger pass reads it back from the memory.
    int cached_images(int H, int W) const {
        if (cfg.head_type != HEAD_DPT_DEPTH) return INT_MAX;
        const double fit = (double)ctx.l2_bytes / ((double)H * W * cfg.dpt_fusion_dim);  // half the channels in FP16
        return fit < 1.5 ? INT_MAX : (int)std::lround(fit);
    }

    // Which products may use the tiles, see tfeven::load. A switch overrules it, to compare on a new card.
    bool tiles_qkv = false, tiles_out = false, tiles_fc1 = false, tiles_fc2 = false;
    static bool tiles_on(const char* name, bool card) { const char* v = getenv(name); return v && v[0] ? v[0] != '0' : card; }
    int even_plan(int M, int N, int K, bool may_split, EvenParams& best) const {
        // Up to 64 rows are one row of library tiles, and the time goes into reading the weights: there the library is as fast.
        if (!even.parts || M <= 64) return 0;
        const int blocks = tfeven::plan(ctx.sm_count, M, N, K, may_split, best);
        return blocks || !even.slow_mma || !even.fn_fine ? blocks : (int)tfeven::fine_plan(ctx.sm_count, ctx.l2_bytes, M, N, K, best);
    }

    // Packs the weights of the layers for lean_product. Before any graph capture: it allocates and waits.
    void prepare_lean() {
        if (lean_asked) return;
        lean_asked = true;
        lean_even = Lean::even_pays(ctx);
        if ((ctx.sm_arch != 75 && !lean_even) || cfg.is_text || cfg.use_gated_mlp || !fn_flash_attn || cfg.act_type == ACT_GELU_TANH) return;
        lean.act = cfg.act_type == ACT_GELU_QUICK ? Lean::QUICK_GELU : Lean::GELU;
        const int D = cfg.hidden_dim, F = cfg.mlp_dim;
        lean_ready = lean_large = true;
        for (const LayerOffs& lo : layers)
            for (const auto& [w, N, K] : {std::make_tuple(lo.fc1_w, F, D), std::make_tuple(lo.fc2_w, D, F), std::make_tuple(lo.qkv_w, 3 * D, D), std::make_tuple(lo.out_w, D, D)}) {
                if (lean_even) { lean_ready = lean_ready && lean.prepare_even(ctx, wptr(w), N, K); continue; }
                lean_large = lean.prepare(ctx, wptr(w), N, K) && lean_large;
                lean_ready = lean_ready && lean.prepare_cut(ctx, wptr(w), N, K);
            }
        if (!lean_ready) lean.release();
    }

    // c = a w^T + bias, or its activation, or added to c, with those kernels.
    void lean_product(Lean::Out what, int M, Lean::Matrix a, const void* w, Lean::Matrix c, const void* bias = nullptr) {
        if (lean_even) { lt.failed |= !lean.run_even(ctx, what, M, a, w, c, bias); return; }
        // The tiles of 256 rows need less energy, but in a product of a few rounds the last tiles are half empty and cores wait.
        const bool large = lean_large && M >= 100 * ctx.sm_count;
        lt.failed |= !(large ? lean.run(ctx, what, M, a, w, c, bias) : lean.run_cut(ctx, what, M, nullptr, a, w, c, bias));
    }

    void launch_even(int what, int blocks, const void* a, const void* w, const void* bias, void* out, EvenParams p) {
        p.out = what;
        void* args[] = { &a, &w, &bias, &out, &p };
        if (tfeven::is_fine(p)) {
            tfcuda::launch_kernel(ctx, even.fn_fine, (uint32_t)p.rows1, (uint32_t)(p.N + 63) / 64, (uint32_t)p.rows2, 128, 1, 1, 0, args);
            return;
        }
        tfcuda::launch_kernel(ctx, tfeven::is_tall(p) ? even.fn_tall : even.fn, (uint32_t)blocks, 1, 1, 128, 1, 1, tfeven::kSmem, args);
    }

    // Adds the parts of the product to the residual: `in16` and `out16` say which residual is FP16.
    void launch_res_parts(bool ls, bool in16, bool out16, bool norm, const EvenParams& e, const void* bias, const void* scale,
                          const void* ln_w, const void* ln_b, const void* dead_a, int dead_a_row, const void* dead_b, int dead_b_row)
    {
        const void* from = in16 ? d_res_h16 : d_res;
        void* to = out16 ? d_res_h16 : d_res;
        // Rows that do not end on a cache line stay: dropping the shared line would lose the next row.
        ResPartsParams p { e.M, e.N, e.parts, cfg.ln_eps, dead_a_row % 128 ? 0 : dead_a_row, dead_b_row % 128 ? 0 : dead_b_row };
        CUfunction fn = in16 ? (norm ? fn_parts_ls_h16_doln : fn_parts_ls_h16_noln)
                      : out16 ? fn_parts_ls_f32_to_h16_doln
                      : ls ? (norm ? fn_parts_ls_doln : fn_parts_ls_noln) : (norm ? fn_parts_doln : fn_parts_noln);
        void* args[] = { &from, &to, &even.parts, &bias, &scale, &ln_w, &ln_b, &d_xnorm, &p, &dead_a, &dead_b };
        launch(fn, (uint32_t)e.M, 1, 1, (uint32_t)(e.N / 4), 1, 1, args);
    }

    void launch(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz, void** args)
    {
        tfcuda::launch_kernel(ctx, fn, gx, gy, gz, bx, by, bz, 0, args);  // synchronize() reports a failure
    }

    bool launch_on(CUfunction fn, uint32_t gx, uint32_t gy, uint32_t gz,
                   uint32_t bx, uint32_t by, uint32_t bz, void** args, cudaStream_t st)
    {
        CUresult r = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, (CUstream)st, args, nullptr);
        if (r != CUDA_SUCCESS) {
            const char* s = nullptr;
            cuGetErrorString(r, &s);
            g_last_error = std::string("cuLaunchKernel failed: ") + (s ? s : "unknown");
            return false;
        }
        return true;
    }

    void launch_add_bias_f16(void* dX, uint64_t b_off, int M, int N) {
        const void* bptr = wptr(b_off);
        BiasActParams bp { M, N };
        void* args[] = { &dX, &bptr, &bp };
        uint32_t bx = (uint32_t)std::min(64, N / 4);
        uint32_t by = 4;
        while (by < 16 && (uint32_t)M > by * tfcuda::kMaxGridYZ) by *= 2;  // pixels of one large depth map
        launch(fn_add_bias_f16, ((uint32_t)(N / 4) + bx - 1) / bx, ((uint32_t)M + by - 1) / by, 1, bx, by, 1, args);
    }

    void launch_dpt_conv3x3(
        CUfunction fn,
        void* dX, uint64_t w_off, uint64_t bias_off,
        void* dRes1, void* dRes2, void* dOut,
        int B, int H, int W, int C_in, int C_out)
    {
        const void* wp = wptr(w_off);
        const void* bp = wptr(bias_off);
        void* r1 = dRes1 ? dRes1 : dX;
        void* r2 = dRes2 ? dRes2 : dX;
        Conv3x3Params cp { B, H, W, C_in, C_out };
        void* args[] = { &dX, &wp, &bp, &r1, &r2, &dOut, &cp };
        int n_ctiles = (C_out + 31) / 32;
        launch(fn, (uint32_t)((W + 7) / 8), (uint32_t)((H + 7) / 8), (uint32_t)(B * n_ctiles), 128, 1, 1, args);
    }

    void launch_bilinear_ac(void* dSrc, void* dDst, int B, int H_in, int W_in, int H_out, int W_out, int C) {
        UpsampleParams up { B, H_in, W_in, H_out, W_out, C };
        void* args[] = { &dSrc, &dDst, &up };
        uint32_t bx = (uint32_t)std::min(16, C / 4);
        uint32_t by = 16;
        launch(fn_dpt_bilinear, ((uint32_t)(C / 4) + bx - 1) / bx, ((uint32_t)W_out + by - 1) / by,
               (uint32_t)(B * H_out), bx, by, 1, args);
    }

    // Pure GPU compute body (100% CUDA Graph capturable, never mutates member pointers!)
    void encode_compute(
        bool is_u8, int B, int H_in, int W_in, int H, int W,
        int l2_normalize, bool want_tokens, bool need_pos_interp,
        int S_text = 0, bool has_pool_idx = false, bool in_f16 = false, int ids_stride = 0, bool short_rows = false)
    {
        const bool text_mode = (cfg.is_text != 0);
        int H_p = text_mode ? 0 : grid(H);
        int W_p = text_mode ? 0 : grid(W);
        int N_p = H_p * W_p;
        int num_prefix = cfg.has_cls_token + cfg.num_register_tokens;
        int S = text_mode ? S_text : (num_prefix + N_p);
        int D = cfg.hidden_dim;
        int M = B * S;
        int M_p = B * N_p;

        uint32_t ln_tpg = (D == 768) ? 192u : ((D >= 768) ? 256u : 128u);
        uint32_t res_tpg = (D == 768) ? 192u : ((D >= 1024) ? 256u : ((D >= 512) ? 128u : 64u));
        NormParams np { M, D, cfg.ln_eps };

        // CLIP: the end token fills the rest of a text. Where a mask hides that rest, its tokens still look at the text, and the first
        // keys nearly cancel for them: rounding what goes into the first QKV to FP16 makes 90% of the error of their hidden states.
        // So that product also takes what the rounding left out. The buffer of the attention is free until then.
        const bool low_text = text_mode && short_rows && want_tokens && cfg.is_causal && fn_flash_attn_causal_lens;

        // Stage 1: Input Embedding + LN0
        if (text_mode) {
            const void* te = wptr(tok_embed);
            const void* pe = wptr(pos_embed);
            const void* lw = wptr(layers[0].ln1_w);
            const void* lb = wptr(layers[0].ln1_b);
            TextEmbedParams tep { B, S, D, cfg.vocab_size, cfg.max_pos, cfg.ln_eps, ids_stride ? ids_stride : S };
            void* low = low_text ? d_attn : nullptr;
            void* args[] = { &d_in, &te, &pe, &lw, &lb, &d_res, &d_xnorm, &low, &tep };
            launch(fn_text_embed_ln, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
        } else {
            const bool use_f16_patch = !is_u8 && f16_patch(want_tokens, in_f16);
            {
                PatchExtractParams pep {
                    B, H, W, cfg.patch_size, H_p, W_p, cfg.patch_k_raw, cfg.patch_k_pad,
                    H_in, W_in,
                    cfg.norm_mean[0], cfg.norm_mean[1], cfg.norm_mean[2],
                    1.0f / cfg.norm_std[0], 1.0f / cfg.norm_std[1], 1.0f / cfg.norm_std[2],
                    cfg.patch_pad
                };
                void* args[] = { &d_in, &d_patches, &pep };
                CUfunction pfn = use_f16_patch
                    ? (in_f16 ? fn_nchw_f16_patches_f16 : fn_nchw_patches_f16)
                    : (is_u8 ? fn_u8_patches : (in_f16 ? fn_nchw_f16_patches_f32 : fn_nchw_patches));
                launch(pfn, ((uint32_t)cfg.patch_k_pad + 31) / 32, ((uint32_t)M_p + 7) / 8, 1, 32, 8, 1, args);
            }

            // The product with the longest K gains most from being cut in K as well.
            EvenParams e_patch {};
            const int n_patch = use_f16_patch && tiles_fc2 ? even_plan(M_p, D, cfg.patch_k_pad, true, e_patch) : 0;
            const void* patch_out = n_patch ? even.parts : d_patch_out;
            if (use_f16_patch) {
                const void* pw16 = d_patch_w_f16 ? d_patch_w_f16 : wptr(patch_w);
                if (n_patch) launch_even(EVEN_PARTS, n_patch, d_patches, pw16, wptr(0), even.parts, e_patch);
                else lt.gemm_nt(d_patches, pw16, d_patch_out, M_p, D, cfg.patch_k_pad, true, 1.0f, 0.0f);
            } else {
                // Strict FP32: with TF_CUDA_TF32 the product would round the pixels to ten bits again.
                lt.failed |= !tfcuda::lt_gemm(
                    ctx, M_p, D, cfg.patch_k_pad, false, true, CUDA_R_32F, d_patches, 0,
                    CUDA_R_32F, d_patch_w ? d_patch_w : wptr(patch_w), 0, CUDA_R_32F, d_patch_out, 0,
                    1.0f, 0.0f, CUBLASLT_EPILOGUE_DEFAULT, nullptr, CUDA_R_32F, 1, 0, 0, 0, true);
            }

            {
                const void* pb_ptr = wptr(cfg.has_patch_bias ? patch_b : 0);
                const void* cls_ptr = wptr(cfg.has_cls_token ? cls_token : 0);
                const void* reg_ptr = wptr(cfg.num_register_tokens > 0 ? reg_tokens : 0);
                const void* pos_ptr = cfg.has_pos_embed
                    ? (need_pos_interp ? (const void*)d_pos_interp : wptr(pos_embed))
                    : wptr(0);
                EmbedAssembleParams eap {
                    B, S, N_p, D, cfg.has_cls_token, cfg.has_patch_bias,
                    cfg.num_register_tokens, cfg.has_pos_embed
                };
                int parts = n_patch ? e_patch.parts : 1;
                void* args[] = { &patch_out, &pb_ptr, &cls_ptr, &reg_ptr, &pos_ptr, &d_res, &eap, &parts };
                launch(fn_embed_asm, ((uint32_t)D + 63) / 64, ((uint32_t)M + 3) / 4, 1, 64, 4, 1, args);
            }

            if (cfg.has_pre_ln) {
                const void* pw = wptr(pre_ln_w);
                const void* pb = wptr(pre_ln_b);
                void* args[] = { &d_res, &pw, &pb, &np };
                launch(fn_ln_inp, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            {
                const void* lw = wptr(layers[0].ln1_w);
                const void* lb = wptr(layers[0].ln1_b);
                void* args[] = { &d_res, &lw, &lb, &d_xnorm, &np };
                launch(fn_ln_f16, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
        }

        // Stage 2: L Vision Transformer Encoder Layers
        bool use_ls = (cfg.has_layerscale != 0);
        // Whole batches of a few hundred tokens: tiles that fill the cores in one round, see even_plan.
        EvenParams e_out {}, e_fc1 {}, e_fc2 {}, e_qkv {};
        const bool parts_ok = D % 128 == 0 && D <= 1024;  // vit_res_parts_*: D / 4 threads in whole warps
        const int n_out = parts_ok && tiles_out ? even_plan(M, D, D, true, e_out) : 0;
        const int n_fc2 = parts_ok && tiles_fc2 ? even_plan(M, D, cfg.mlp_dim, true, e_fc2) : 0;
        const int n_fc1 = cfg.use_gated_mlp || !tiles_fc1 ? 0 : even_plan(M, cfg.mlp_dim, D, false, e_fc1);
        EvenParams e_fc1_split {};  // split_norm: values and rounding residuals side by side, so K is twice as long
        const int n_fc1_split = split_norm(0, want_tokens) && tiles_fc1 ? even_plan(M, cfg.mlp_dim, 2 * D, false, e_fc1_split) : 0;
        const int n_qkv = tiles_qkv ? even_plan(M, 3 * D, D, false, e_qkv) : 0;
        const bool cls_only_last =
            !want_tokens && !text_mode && cfg.has_cls_token && !cfg.has_rope_2d &&
            !cfg.use_gated_mlp && !use_ls && (fn_flash_attn != nullptr) &&
            (cfg.head_type == HEAD_VIT_CLS || cfg.head_type == HEAD_CLIP_PROJ) &&
            cfg.num_layers > 0 && !wide_qkv(cfg.num_layers - 1, want_tokens) && !wide_fc1(cfg.num_layers - 1, want_tokens);

        // The steps after FC2 of layer 1 and up to the last one that runs for all tokens.
        // Who hands over FP32 pixels of a picture wants more than the released FP16 model has, so its residual stays in FP32.
        const bool res16 = f16_res_rows(M) && !split_norm(0, want_tokens) && (text_mode || in_f16);
        const int last_all = cfg.num_layers - 1 - (cls_only_last ? 1 : 0);
        const auto lean_takes = [&](int N, int K) { return lean_ready && !text_mode && (!lean_even || Lean::even_fills(ctx, M, N, K)); };

        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerOffs& lo = layers[l];
            if (cls_only_last && l == cfg.num_layers - 1) {
                // Only token 0 (CLS) feeds the head: compute Q, attention, out_proj, LN2, and MLP for CLS alone!
                {
                    ClsLnParams clp { B, S, D, cfg.ln_eps };
                    void* gargs[] = { &d_xnorm, &d_res, &d_cls_f16, &d_cls_f32, &clp };
                    launch(fn_gather_cls_pair, (uint32_t)B, 1, 1, ln_tpg, 1, 1, gargs);
                }
                const void* q_w = wptr(lo.qkv_w);
                const void* kv_w = static_cast<const char*>(q_w) + (size_t)D * D * 2;
                const void* q_b = d_qkv_b_f16[l];
                const void* kv_b = static_cast<const char*>(q_b) + (size_t)D * 2;
                lt.gemm_nt(d_cls_f16, q_w, d_attn, B, D, D, false, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, q_b);
                lt.gemm_nt(d_xnorm, kv_w, d_qkv, M, 2 * D, D, false, 1.0f, 0.0f, CUBLASLT_EPILOGUE_BIAS, kv_b);
                {
                    ViTAttnParams ap { B, S, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim), 0 };
                    void* aargs[] = { &d_attn, &d_qkv, &d_cls_f16, &ap };
                    launch(fn_cls_attn, (uint32_t)cfg.num_heads, (uint32_t)B, 1, 128, 1, 1, aargs);
                }
                lt.gemm_nt(d_cls_f16, wptr(lo.out_w), d_cls_f32, B, D, D, true, 1.0f, 1.0f);
                {
                    const void* ob = wptr(lo.out_b);
                    const void* z0 = wptr(0);
                    const void* l2w = wptr(lo.ln2_w);
                    const void* l2b = wptr(lo.ln2_b);
                    ResLnParams rlp { B, D, cfg.ln_eps };
                    void* rargs[] = { &d_cls_f32, &d_qkv, &ob, &z0, &l2w, &l2b, &d_cls_f16, &rlp };
                    launch(fn_res_nols_doln, (uint32_t)B, 1, 1, res_tpg, 1, 1, rargs);
                }
                lt.gemm_nt(d_cls_f16, wptr(lo.fc1_w), d_mlp, B, cfg.mlp_dim, D, false, 1.0f, 0.0f);
                {
                    const void* fb = wptr(lo.fc1_b);
                    BiasActParams bp { B, cfg.mlp_dim };
                    void* bargs[] = { &d_mlp, &fb, &bp };
                    uint32_t bx = 64, by = (uint32_t)std::min(4, B);
                    uint32_t nw = (uint32_t)(((cfg.mlp_dim & 7) == 0) ? (cfg.mlp_dim >> 3) : (cfg.mlp_dim >> 2));
                    launch(fn_bias_act, (nw + bx - 1) / bx,
                           ((uint32_t)B + by - 1) / by, 1, bx, by, 1, bargs);
                }
                lt.gemm_nt(d_mlp, wptr(lo.fc2_w), d_cls_f32, B, D, cfg.mlp_dim, true, 1.0f, 1.0f);
                {
                    const void* fb2 = wptr(lo.fc2_b);
                    const void* z0 = wptr(0);
                    ResLnParams rlp { B, D, cfg.ln_eps };
                    void* rargs[] = { &d_cls_f32, &d_qkv, &fb2, &z0, &z0, &z0, &d_cls_f16, &rlp };
                    launch(fn_res_nols_noln, (uint32_t)B, 1, 1, res_tpg, 1, 1, rargs);
                }
                continue;
            }
            const bool layer_wide_delta = wide_delta(l);
            const bool ls_w1 = use_ls && !layer_wide_delta && D <= 512 && (D & 3) == 0;
            CUfunction fn_res_doln = use_ls ? (layer_wide_delta ? fn_res_ls_f32_doln : (ls_w1 ? fn_res_ls_w1_doln : fn_res_ls_doln)) : fn_res_nols_doln;
            CUfunction fn_res_noln = use_ls ? (layer_wide_delta ? fn_res_ls_f32_noln : (ls_w1 ? fn_res_ls_w1_noln : fn_res_ls_noln)) : fn_res_nols_noln;

            // 2.1 QKV GEMM + optional 2D RoPE + 2.2 FlashAttention-2 (no S*S tensor in DRAM)
            {
                ViTAttnParams ap { B, S, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim), cfg.is_causal };
                CUfunction fa_fn = cfg.is_causal ? fn_flash_attn_causal : fn_flash_attn;
                if (fa_fn) {
                    if (wide_qkv(l, want_tokens)) {
                        // Keep SigLIP QKV GEMM + bias addition in FP32 before rounding to FP16 for FA2 (reuses d_fc1_f32).
                        lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_fc1_f32, M, 3 * D, D, true, 1.0f, 0.0f);
                        const void* qb = wptr(lo.qkv_b);
                        BiasActParams bp { M, 3 * D };
                        void* bargs[] = { &d_fc1_f32, &qb, &d_qkv, &bp };
                        uint32_t bx = 64, by = 4;
                        launch(fn_add_bias_f32_to_f16, ((uint32_t)((3 * D) / 4) + bx - 1) / bx,
                               ((uint32_t)M + by - 1) / by, 1, bx, by, 1, bargs);
                    } else if (low_text && l == 0) {
                        lt.gemm_nt(d_attn, wptr(lo.qkv_w), d_qkv, M, 3 * D, D, false, 1.0f, 0.0f);
                        lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M, 3 * D, D, false, 1.0f, 1.0f,
                                   CUBLASLT_EPILOGUE_BIAS, d_qkv_b_f16[l]);
                    } else if (lean_takes(3 * D, D)) {
                        lean_product(Lean::TO_F16, M, {d_xnorm}, wptr(lo.qkv_w), {d_qkv}, wptr(lo.qkv_b));
                    } else if (n_qkv) {
                        launch_even(EVEN_BIAS, n_qkv, d_xnorm, wptr(lo.qkv_w), wptr(lo.qkv_b), d_qkv, e_qkv);
                    } else {
                        // cuBLASLt adds the bias, so the attention can copy K and V straight into shared memory.
                        lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M, 3 * D, D, false, 1.0f, 0.0f,
                                   CUBLASLT_EPILOGUE_BIAS, d_qkv_b_f16[l]);
                    }
                    if (cfg.has_rope_2d) {
                        Rope2DParams rp { B, S, N_p, num_prefix, cfg.num_heads, cfg.head_dim };
                        void* rargs[] = { &d_qkv, &d_rope_cos, &d_rope_sin, &rp };
                        int total_hd = cfg.num_heads * (cfg.head_dim / 2);
                        launch(fn_rope2d_qkv, ((uint32_t)total_hd + 63) / 64, ((uint32_t)M_p + 3) / 4, 1, 64, 4, 1, rargs);
                    }
                    const int* lens = short_rows ? row_lens() : nullptr;
                    if (short_rows) fa_fn = fn_flash_attn_causal_lens;
                    void* args[] = { &d_qkv, &d_attn, &ap, &lens };
                    launch(fa_fn, (uint32_t)((S + 63) / 64), (uint32_t)cfg.num_heads, (uint32_t)B, 128, 1, 1, args);
                } else {
                    lt.gemm_nt(d_xnorm, wptr(lo.qkv_w), d_qkv, M, 3 * D, D, false, 1.0f, 0.0f);
                    if (cfg.has_rope_2d) {
                        launch_add_bias_f16(d_qkv, lo.qkv_b, M, 3 * D);
                        Rope2DParams rp { B, S, N_p, num_prefix, cfg.num_heads, cfg.head_dim };
                        void* rargs[] = { &d_qkv, &d_rope_cos, &d_rope_sin, &rp };
                        int total_hd = cfg.num_heads * (cfg.head_dim / 2);
                        launch(fn_rope2d_qkv, ((uint32_t)total_hd + 63) / 64, ((uint32_t)M_p + 3) / 4, 1, 64, 4, 1, rargs);
                        const void* qb_zero = wptr(0);
                        void* args[] = { &d_qkv, &qb_zero, &d_attn, &ap };
                        launch(fn_flash_attn_gen, (uint32_t)S, (uint32_t)cfg.num_heads, (uint32_t)B, 32, 1, 1, args);
                    } else {
                        const void* qb = wptr(lo.qkv_b);
                        void* args[] = { &d_qkv, &qb, &d_attn, &ap };
                        launch(fn_flash_attn_gen, (uint32_t)S, (uint32_t)cfg.num_heads, (uint32_t)B, 32, 1, 1, args);
                    }
                }
            }

            // QKV is dead after attention until the next block. Its three half
            // vectors also fit one float delta on the same ordered stream.
            void* delta = d_qkv;
            const bool f16_res_now = use_f16_res_after_l1() && l >= 2;
            const bool nols_f16_out = !use_ls && !wide_qkv(l, want_tokens) &&
                                      !(want_tokens && cfg.head_type == HEAD_SIGLIP_MAP && l < 4);
            const bool split_l = split_norm(l, want_tokens);
            const bool wide_l = wide_fc1(l, want_tokens);
            const bool s_mlp_l = split_mlp(l, want_tokens);
            // 2.3 Attention Output Projection GEMM
            const bool even_out = n_out && !split_l && !layer_wide_delta && (use_ls || nols_f16_out);
            if (even_out) {
                launch_even(EVEN_PARTS, n_out, d_attn, wptr(lo.out_w), wptr(0), even.parts, e_out);
            } else if (lean_takes(D, D) && !layer_wide_delta && (use_ls || nols_f16_out)) {
                lean_product(Lean::TO_F16, M, {d_attn}, wptr(lo.out_w), {delta});
            } else if (use_ls) {
                lt.gemm_nt(d_attn, wptr(lo.out_w), delta, M, D, D, layer_wide_delta, 1.0f, 0.0f);
            } else if (nols_f16_out) {
                lt.gemm_nt(d_attn, wptr(lo.out_w), delta, M, D, D, false, 1.0f, 0.0f);
            } else {
                lt.gemm_nt(d_attn, wptr(lo.out_w), d_res, M, D, D, true, 1.0f, 1.0f);
            }

            // 2.4 Fused Residual (+ LS1) + Bias + LN2
            if (res16 && nols_f16_out) {
                // The product lies in the first of the three parts of QKV, the other two are not read again.
                launch_res_f16(l >= 2 ? 2 : 0, even_out ? nullptr : delta, e_out, M, D, wptr(lo.out_b), wptr(lo.ln2_w), wptr(lo.ln2_b),
                               static_cast<const char*>(d_qkv) + (even_out ? 0 : (size_t)M * D * 2), even_out ? 3 * D * 2 : 2 * D * 2, d_attn, D * 2);
            } else if (even_out) {
                launch_res_parts(use_ls, f16_res_now, f16_res_now, true, e_out, wptr(lo.out_b), wptr(use_ls ? lo.ls1 : 0),
                                 wptr(lo.ln2_w), wptr(lo.ln2_b), d_qkv, 3 * D * 2, d_attn, D * 2);
            } else {
                const void* ob = wptr(lo.out_b);
                const void* ls1 = wptr(use_ls ? lo.ls1 : 0);
                const void* l2w = wptr(lo.ln2_w);
                const void* l2b = wptr(lo.ln2_b);
                ResLnParams rlp { M, D, cfg.ln_eps };
                if (f16_res_now) {
                    const bool ls_h16_w1_768 = !ls_w1 && ctx.sm_arch < 100 && D <= 768 && (D & 3) == 0;
                    void* args[] = { &d_res_h16, &d_res_h16, &delta, &ob, &ls1, &l2w, &l2b, &d_xnorm, &rlp };
                    if (ls_w1 || ls_h16_w1_768) {
                        launch(ls_w1 ? fn_res_ls_h16_w1_doln : fn_res_ls_h16_w1_768_doln,
                               ((uint32_t)M + 3u) / 4u, 1, 1, 128, 1, 1, args);
                    } else {
                        launch(fn_res_ls_h16_doln, (uint32_t)M, 1, 1, res_tpg, 1, 1, args);
                    }
                } else {
                    void* args[] = { &d_res, &delta, &ob, &ls1, &l2w, &l2b, &d_xnorm, &rlp };
                    CUfunction fn_ln2 = nols_f16_out
                        ? (split_l ? fn_res_add_f16_doln_split : fn_res_add_f16_doln)
                        : (split_l
                            ? (use_ls ? fn_res_ls_doln_split : fn_res_nols_doln_split)
                            : fn_res_doln);
                    if (ls_w1) {
                        launch(fn_ln2, ((uint32_t)M + 3u) / 4u, 1, 1, 128, 1, 1, args);
                    } else {
                        launch(fn_ln2, (uint32_t)M, 1, 1, res_tpg, 1, 1, args);
                    }
                }
            }

            // 2.5 MLP FC1 + Fused Bias & Activation (or SwiGLU gated MLP for DINOv3 large/giant)
            const bool lean_mlp = lean_takes(cfg.mlp_dim, D) && !wide_l && !split_l && !s_mlp_l && !layer_wide_delta;
            const bool nols_f16_fc2 = !use_ls && !s_mlp_l &&
                                      !(want_tokens && cfg.head_type == HEAD_SIGLIP_MAP && cfg.base_img_h >= 384 && l < 4);
            const bool lean_fc2 = lean_mlp && lean_takes(D, cfg.mlp_dim);
            if (lean_fc2) {  // both products
                const Lean::Out what = use_ls || nols_f16_fc2 ? Lean::TO_F16 : Lean::ADD_F32;
                void* out = what == Lean::TO_F16 ? delta : d_res;
                if (lean_even) {
                    lt.failed |= !lean.run_even_pair(ctx, what, M, d_xnorm, wptr(lo.fc1_w), wptr(lo.fc1_b), d_mlp, wptr(lo.fc2_w), out);
                } else {
                    lean_product(Lean::TO_F16_GELU, M, {d_xnorm}, wptr(lo.fc1_w), {d_mlp, true}, wptr(lo.fc1_b));
                    lean_product(what, M, {d_mlp, true}, wptr(lo.fc2_w), {out});
                }
            } else if (lean_mlp) {
                lean_product(Lean::TO_F16_GELU, M, {d_xnorm}, wptr(lo.fc1_w), {d_mlp}, wptr(lo.fc1_b));
            } else if (cfg.use_gated_mlp) {
                lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp_gate, M, 2 * cfg.mlp_dim, D, false, 1.0f, 0.0f);
                const void* fb = wptr(lo.fc1_b);
                SwiGLUParams sp { M, cfg.mlp_dim };
                void* sargs[] = { &d_mlp_gate, &fb, &d_mlp, &sp };
                uint32_t bx = 64, by = 4;
                launch(fn_bias_swiglu, ((uint32_t)(cfg.mlp_dim / 4) + bx - 1) / bx,
                       ((uint32_t)M + by - 1) / by, 1, bx, by, 1, sargs);
            } else if (split_l ? n_fc1_split && !s_mlp_l : n_fc1 && !s_mlp_l) {
                // The sums stay in FP32 through the bias and the activation, which is all that wide_fc1 asks for.
                launch_even(EVEN_ACT, split_l ? n_fc1_split : n_fc1, d_xnorm, split_l ? d_split_fc1_w[l] : wptr(lo.fc1_w), wptr(lo.fc1_b),
                            d_mlp, split_l ? e_fc1_split : e_fc1);
            } else {
                bool use_gelu_epi = false;
                const bool wide = wide_l, split = split_l, s_mlp = s_mlp_l;
                if (!wide && (size_t)l < d_fc1_b_f16.size() && d_fc1_b_f16[l] != nullptr) {
                    auto eit = gelu_bias_epi_ok.find(M);
                    if (eit == gelu_bias_epi_ok.end()) {
                        bool sup = tfcuda::lt_gemm_nt_supports_epilogue(
                            ctx, M, cfg.mlp_dim, D, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F,
                            CUBLASLT_EPILOGUE_GELU_BIAS);
                        gelu_bias_epi_ok[M] = sup;
                        use_gelu_epi = sup;
                    } else {
                        use_gelu_epi = eit->second;
                    }
                }
                if (use_gelu_epi) {
                    lt.gemm_nt(d_xnorm, wptr(lo.fc1_w), d_mlp, M, cfg.mlp_dim, D, false, 1.0f, 0.0f,
                               CUBLASLT_EPILOGUE_GELU_BIAS, d_fc1_b_f16[l]);
                } else {
                    lt.gemm_nt(d_xnorm, split ? d_split_fc1_w[l] : wptr(lo.fc1_w), wide ? d_fc1_f32 : d_mlp,
                               M, cfg.mlp_dim, split ? 2 * D : D, wide, 1.0f, 0.0f);
                    {
                        const void* fb = wptr(lo.fc1_b);
                        BiasActParams bp { M, cfg.mlp_dim };
                        void* args[] = { &d_mlp, &fb, &bp };
                        void* wide_args[] = { &d_fc1_f32, &fb, &d_mlp, &bp };
                        uint32_t bx = 64, by = 4;
                        CUfunction act_fn = s_mlp ? fn_bias_act_f32_split : (wide ? fn_bias_act_f32 : fn_bias_act);
                        uint32_t nw = (!wide && (cfg.mlp_dim & 7) == 0) ? (uint32_t)(cfg.mlp_dim >> 3) : (uint32_t)(cfg.mlp_dim >> 2);
                        launch(act_fn, (nw + bx - 1) / bx,
                               ((uint32_t)M + by - 1) / by, 1, bx, by, 1, wide ? wide_args : args);
                    }
                }
            }

            // 2.6 MLP FC2
            const bool even_fc2 = n_fc2 && !lean_fc2 && !s_mlp_l && !layer_wide_delta && (use_ls || nols_f16_fc2);
            if (lean_fc2) {
                // done with FC1
            } else if (even_fc2) {
                launch_even(EVEN_PARTS, n_fc2, d_mlp, wptr(lo.fc2_w), wptr(0), even.parts, e_fc2);
            } else if (use_ls) {
                lt.gemm_nt(d_mlp, wptr(lo.fc2_w), delta, M, D, cfg.mlp_dim, layer_wide_delta, 1.0f, 0.0f);
            } else if (nols_f16_fc2) {
                lt.gemm_nt(d_mlp, wptr(lo.fc2_w), delta, M, D, cfg.mlp_dim, false, 1.0f, 0.0f);
            } else {
                const bool s_mlp = s_mlp_l;
                lt.gemm_nt(d_mlp, s_mlp ? d_split_fc2_w[l] : wptr(lo.fc2_w), d_res,
                           M, D, s_mlp ? 2 * cfg.mlp_dim : cfg.mlp_dim, true, 1.0f, 1.0f);
            }

            // 2.7 Fused Residual (+ LS2) + Bias (+ Next Layer LN1)
            bool has_next = (l + 1 < cfg.num_layers);
            {
                const void* fb2 = wptr(lo.fc2_b);
                const void* ls2 = wptr(use_ls ? lo.ls2 : 0);
                const void* nw = wptr(has_next ? layers[l + 1].ln1_w : 0);
                const void* nb = wptr(has_next ? layers[l + 1].ln1_b : 0);
                ResLnParams rlp { M, D, cfg.ln_eps };
                if (res16 && nols_f16_fc2) {
                    const int kind = l == 0 ? 0 : l < last_all ? (l == 1 ? 1 : 2) : has_next ? 3 : 4;
                    launch_res_f16(kind, even_fc2 ? nullptr : delta, e_fc2, M, D, fb2, nw, nb, d_mlp, cfg.mlp_dim * 2, d_mlp, 0);
                } else if (even_fc2) {
                    launch_res_parts(use_ls, f16_res_now, f16_res_now || (use_f16_res_after_l1() && l == 1 && has_next), has_next, e_fc2, fb2, ls2, nw, nb,
                                     d_mlp, cfg.mlp_dim * 2, d_mlp, 0);
                } else if (use_f16_res_after_l1() && l == 1 && has_next) {
                    const bool ls_h16_w1_768 = !ls_w1 && D <= 768 && (D & 3) == 0;
                    void* args[] = { &d_res, &d_res_h16, &delta, &fb2, &ls2, &nw, &nb, &d_xnorm, &rlp };
                    if (ls_w1 || ls_h16_w1_768) {
                        launch(ls_w1 ? fn_res_ls_w1_f32_to_h16_doln : fn_res_ls_w1_768_f32_to_h16_doln,
                               ((uint32_t)M + 3u) / 4u, 1, 1, 128, 1, 1, args);
                    } else {
                        launch(fn_res_ls_f32_to_h16_doln, (uint32_t)M, 1, 1, res_tpg, 1, 1, args);
                    }
                } else if (f16_res_now) {
                    const bool ls_h16_w1_768 = !ls_w1 && ctx.sm_arch < 100 && D <= 768 && (D & 3) == 0;
                    void* args[] = { &d_res_h16, &d_res_h16, &delta, &fb2, &ls2, &nw, &nb, &d_xnorm, &rlp };
                    if (ls_w1 || ls_h16_w1_768) {
                        CUfunction fn = ls_w1
                            ? (has_next ? fn_res_ls_h16_w1_doln : fn_res_ls_h16_w1_noln)
                            : (has_next ? fn_res_ls_h16_w1_768_doln : fn_res_ls_h16_w1_768_noln);
                        launch(fn, ((uint32_t)M + 3u) / 4u, 1, 1, 128, 1, 1, args);
                    } else {
                        launch(has_next ? fn_res_ls_h16_doln : fn_res_ls_h16_noln,
                               (uint32_t)M, 1, 1, res_tpg, 1, 1, args);
                    }
                } else {
                    void* args[] = { &d_res, &delta, &fb2, &ls2, &nw, &nb, &d_xnorm, &rlp };
                    CUfunction fn_post = nols_f16_fc2
                        ? (has_next ? fn_res_add_f16_doln : fn_res_add_f16_noln)
                        : (has_next ? fn_res_doln : fn_res_noln);
                    if (ls_w1) {
                        launch(fn_post, ((uint32_t)M + 3u) / 4u, 1, 1, 128, 1, 1, args);
                    } else {
                        launch(fn_post, (uint32_t)M, 1, 1, res_tpg, 1, 1, args);
                    }
                }
            }

            // 2.8 DPT Tap LayerNorm (drops CLS token!)
            if (cfg.head_type == HEAD_DPT_DEPTH) {
                for (int s = 0; s < 4; ++s) {
                    if (cfg.dpt_tap_layers[s] == l) {
                        const void* pw = wptr(post_ln_w);
                        const void* pb = wptr(post_ln_b);
                        ClsLnParams clp { B, S, D, cfg.ln_eps };
                        // The second block already writes its result in FP16 only, when another block follows.
                        if (f16_res_now || (use_f16_res_after_l1() && l == 1 && has_next)) {
                            void* args[] = { &d_res_h16, &pw, &pb, &d_dpt_tap[s], &clp };
                            launch(fn_dpt_tap_ln_h16, (uint32_t)M_p, 1, 1, ln_tpg, 1, 1, args);
                        } else {
                            void* args[] = { &d_res, &pw, &pb, &d_dpt_tap[s], &clp };
                            launch(fn_dpt_tap_ln, (uint32_t)M_p, 1, 1, ln_tpg, 1, 1, args);
                        }
                        break;
                    }
                }
            }
        }

        // Stage 3: Task-Specific Head
        if (cfg.head_type == HEAD_CLIP_PROJ) {
            {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* src_cls = cls_only_last ? d_cls_f32 : d_res;
                void* out32 = cfg.has_visual_proj ? (cls_only_last ? d_res : d_cls_f32) : d_out_primary;
                ClsLnParams clp { B, cls_only_last ? 1 : S, D, cfg.ln_eps };
                void* args[] = { &src_cls, &pw, &pb, &d_cls_f16, &out32, &clp };
                launch(fn_cls_ln, (uint32_t)B, 1, 1, ln_tpg, 1, 1, args);
            }
            if (cfg.has_visual_proj) {
                lt.gemm_nt(d_cls_f16, wptr(head_proj_w), d_out_primary, B, cfg.proj_dim, D, true, 1.0f, 0.0f);
            }
            if (l2_normalize) {
                int out_d = cfg.has_visual_proj ? cfg.proj_dim : D;
                ClsLnParams clp { B, 1, out_d, cfg.ln_eps };
                void* args[] = { &d_out_primary, &clp };
                launch(fn_l2_norm, (uint32_t)B, 1, 1, 256, 1, 1, args);
            }

        } else if (cfg.head_type == HEAD_SIGLIP_MAP) {
            {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* args[] = { &d_res, &pw, &pb, &d_xnorm, &np };
                launch(want_tokens ? fn_ln_inp_and_f16 : fn_ln_f16, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            lt.gemm_nt(d_xnorm, wptr(head_kv_w), d_qkv, M, 2 * D, D, false, 1.0f, 0.0f);
            {
                const void* qp = wptr(head_q_probe);
                const void* kvb = wptr(head_kv_b);
                ViTAttnParams ap { B, S, cfg.num_heads, cfg.head_dim, 1.0f / std::sqrt((float)cfg.head_dim), 0 };
                void* args[] = { &qp, &d_qkv, &kvb, &d_map_a, &ap };
                uint32_t map_tpg = (cfg.head_dim == 64) ? 256u : 128u;
                launch(fn_siglip_map_attn, (uint32_t)cfg.num_heads, (uint32_t)B, 1, map_tpg, 1, 1, args);
            }
            lt.gemm_nt(d_map_a, wptr(head_out_w), d_out_primary, B, D, D, true, 1.0f, 0.0f);
            {
                const void* ob = wptr(head_out_b);
                const void* z0 = wptr(0);
                const void* lw = wptr(head_ln_w);
                const void* lb = wptr(head_ln_b);
                ResLnParams rlp { B, D, cfg.ln_eps };
                void* args[] = { &d_out_primary, &d_map_a, &ob, &z0, &lw, &lb, &d_map_norm, &rlp };
                launch(fn_res_nols_doln, (uint32_t)B, 1, 1, ln_tpg, 1, 1, args);
            }
            lt.gemm_nt(d_map_norm, wptr(head_fc1_w), d_map_mlp, B, cfg.mlp_dim, D, false, 1.0f, 0.0f);
            {
                const void* fb = wptr(head_fc1_b);
                BiasActParams bp { B, cfg.mlp_dim };
                void* args[] = { &d_map_mlp, &fb, &bp };
                uint32_t bx = 64, by = (uint32_t)std::min(4, B);
                uint32_t nw = (uint32_t)(((cfg.mlp_dim & 7) == 0) ? (cfg.mlp_dim >> 3) : (cfg.mlp_dim >> 2));
                launch(fn_bias_act, (nw + bx - 1) / bx,
                       ((uint32_t)B + by - 1) / by, 1, bx, by, 1, args);
            }
            lt.gemm_nt(d_map_mlp, wptr(head_fc2_w), d_out_primary, B, D, cfg.mlp_dim, true, 1.0f, 1.0f);
            {
                const void* fb2 = wptr(head_fc2_b);
                const void* z0 = wptr(0);
                ResLnParams rlp { B, D, cfg.ln_eps };
                void* args[] = { &d_out_primary, &d_map_a, &fb2, &z0, &z0, &z0, &d_map_norm, &rlp };
                launch(fn_res_nols_noln, (uint32_t)B, 1, 1, ln_tpg, 1, 1, args);
            }
            if (l2_normalize) {
                ClsLnParams clp { B, 1, D, cfg.ln_eps };
                void* args[] = { &d_out_primary, &clp };
                launch(fn_l2_norm, (uint32_t)B, 1, 1, 256, 1, 1, args);
            }

        } else if (cfg.head_type == HEAD_DINOV2) {
            {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* args[] = { &d_res, &pw, &pb, &np };
                launch(fn_ln_inp, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            {
                ClsLnParams clp { B, S, D, cfg.ln_eps };
                void* args[] = { &d_res, &d_out_primary, &clp };
                uint32_t bx = 64, by = (uint32_t)std::min(4, B);
                launch(fn_gather_cls, ((uint32_t)D + bx - 1) / bx, ((uint32_t)B + by - 1) / by, 1, bx, by, 1, args);
            }
            if (l2_normalize) {
                ClsLnParams clp { B, 1, D, cfg.ln_eps };
                void* args[] = { &d_out_primary, &clp };
                launch(fn_l2_norm, (uint32_t)B, 1, 1, 256, 1, 1, args);
            }

        } else if (cfg.head_type == HEAD_VITPOSE) {
            // Simple decoder ReLU -> 4x bilinear -> 3x3 conv, commuted: project the
            // 9 conv taps at token resolution, then upsample and sum shifted taps.
            {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* args[] = { &d_res, &pw, &pb, &d_xnorm, &np };
                launch(fn_pose_ln_relu, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }
            lt.gemm_nt(d_xnorm, wptr(pose_tap_w), d_pose_proj, M, cfg.pose_rows, D, true, 1.0f, 0.0f);
            {
                const void* tb = wptr(pose_tap_b);
                PoseHeadParams php { B, H_p, W_p, cfg.pose_joints, cfg.pose_rows, cfg.pose_scale };
                void* args[] = { &d_pose_proj, &tb, &d_out_primary, &php };
                uint32_t Wo = (uint32_t)(W_p * cfg.pose_scale), Ho = (uint32_t)(H_p * cfg.pose_scale);
                launch(fn_pose_taps, (Wo + 15) / 16, (Ho + 15) / 16, (uint32_t)(B * cfg.pose_joints), 16, 16, 1, args);
            }

        } else if (cfg.head_type == HEAD_VIT_CLS) {
            {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* src_cls = cls_only_last ? d_cls_f32 : d_res;
                void* out32 = cls_only_last ? d_res : d_cls_f32;
                ClsLnParams clp { B, cls_only_last ? 1 : S, D, cfg.ln_eps };
                void* args[] = { &src_cls, &pw, &pb, &d_cls_f16, &out32, &clp };
                launch(fn_cls_ln, (uint32_t)B, 1, 1, ln_tpg, 1, 1, args);
            }
            lt.gemm_nt(d_cls_f16, wptr(head_proj_w), d_head_pad, B, cfg.proj_dim_pad, D, true, 1.0f, 0.0f);
            {
                const void* hb = wptr(cfg.has_head_bias ? head_proj_b : 0);
                SliceBiasParams sbp { B, cfg.proj_dim, cfg.proj_dim_pad, cfg.has_head_bias };
                void* args[] = { &d_head_pad, &hb, &d_out_primary, &sbp };
                uint32_t bx = 64, by = (uint32_t)std::min(4, B);
                launch(fn_slice_bias_f32, ((uint32_t)cfg.proj_dim + bx - 1) / bx,
                       ((uint32_t)B + by - 1) / by, 1, bx, by, 1, args);
            }
            if (want_tokens) {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* args[] = { &d_res, &pw, &pb, &np };
                launch(fn_ln_inp, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }

        } else if (cfg.head_type == HEAD_TEXT_POOL) {
            {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                const void* pidx = has_pool_idx ? (const void*)d_pool_idx : nullptr;
                void* out32 = cfg.has_visual_proj ? d_cls_f32 : d_out_primary;
                PoolLnParams plp { B, S, D, cfg.text_pool_mode, cfg.eos_token_id, cfg.ln_eps };
                void* args[] = { &d_res, &d_in, &pidx, &pw, &pb, &d_cls_f16, &out32, &plp };
                launch(fn_pool_ln, (uint32_t)B, 1, 1, ln_tpg, 1, 1, args);
            }
            if (cfg.has_visual_proj) {
                void* dst_gemm = (cfg.has_head_bias || cfg.proj_dim_pad != cfg.proj_dim) ? d_head_pad : d_out_primary;
                lt.gemm_nt(d_cls_f16, wptr(head_proj_w), dst_gemm, B, cfg.proj_dim_pad, D, true, 1.0f, 0.0f);
                if (dst_gemm != d_out_primary) {
                    const void* hb = wptr(cfg.has_head_bias ? head_proj_b : 0);
                    SliceBiasParams sbp { B, cfg.proj_dim, cfg.proj_dim_pad, cfg.has_head_bias };
                    void* args[] = { &d_head_pad, &hb, &d_out_primary, &sbp };
                    uint32_t bx = 64, by = (uint32_t)std::min(4, B);
                    launch(fn_slice_bias_f32, ((uint32_t)cfg.proj_dim + bx - 1) / bx,
                           ((uint32_t)B + by - 1) / by, 1, bx, by, 1, args);
                }
            }
            if (l2_normalize) {
                int out_d = cfg.has_visual_proj ? cfg.proj_dim : D;
                ClsLnParams clp { B, 1, out_d, cfg.ln_eps };
                void* args[] = { &d_out_primary, &clp };
                launch(fn_l2_norm, (uint32_t)B, 1, 1, 256, 1, 1, args);
            }
            if (want_tokens) {
                const void* pw = wptr(post_ln_w);
                const void* pb = wptr(post_ln_b);
                void* args[] = { &d_res, &pw, &pb, &np };
                launch(fn_ln_inp, (uint32_t)M, 1, 1, ln_tpg, 1, 1, args);
            }

        } else if (cfg.head_type == HEAD_DPT_DEPTH) {
            // 100% Bare-CUDA NHWC DPT Neck + Depth Head (LOCAL pointers so Graph capture is idempotent!)
            int F = cfg.dpt_fusion_dim;
            int HD = cfg.dpt_head_dim;
            int H_st[4] = { 4 * H_p, 2 * H_p, H_p, (H_p + 1) / 2 };
            int W_st[4] = { 4 * W_p, 2 * W_p, W_p, (W_p + 1) / 2 };

            void* cur_a     = d_dpt_a;
            void* cur_b     = d_dpt_b;
            void* cur_fused = d_dpt_fused;

            // Reassemble Stage 0 (factor=4, C=48)
            {
                int C0 = cfg.dpt_neck_dims[0];
                lt.gemm_nt(d_dpt_tap[0], wptr(dpt_reasm_proj_w[0]), cur_a, M_p, C0, D, false, 1.0f, 0.0f);
                launch_add_bias_f16(cur_a, dpt_reasm_proj_b[0], M_p, C0);
                lt.gemm_nt(cur_a, wptr(dpt_reasm0_res_w), cur_b, M_p, 16 * C0, C0, false, 1.0f, 0.0f);
                {
                    const void* rb = wptr(dpt_reasm0_res_b);
                    UnshuffleParams up { B, H_p, W_p, C0, 4 };
                    void* args[] = { &cur_b, &rb, &cur_a, &up };
                    uint32_t bx = (uint32_t)std::min(16, C0 / 4), by = 16;
                    launch(fn_dpt_unshuffle, ((uint32_t)(C0 / 4) + bx - 1) / bx,
                           ((uint32_t)W_st[0] + by - 1) / by, (uint32_t)(B * H_st[0]), bx, by, 1, args);
                }
                launch_dpt_conv3x3(fn_dpt_conv_plain, cur_a, dpt_neck_conv_w[0], 0,
                                   nullptr, nullptr, d_dpt_feat[0], B, H_st[0], W_st[0], C0, F);
            }

            // Reassemble Stage 1 (factor=2, C=96)
            {
                int C1 = cfg.dpt_neck_dims[1];
                lt.gemm_nt(d_dpt_tap[1], wptr(dpt_reasm_proj_w[1]), cur_a, M_p, C1, D, false, 1.0f, 0.0f);
                launch_add_bias_f16(cur_a, dpt_reasm_proj_b[1], M_p, C1);
                lt.gemm_nt(cur_a, wptr(dpt_reasm1_res_w), cur_b, M_p, 4 * C1, C1, false, 1.0f, 0.0f);
                {
                    const void* rb = wptr(dpt_reasm1_res_b);
                    UnshuffleParams up { B, H_p, W_p, C1, 2 };
                    void* args[] = { &cur_b, &rb, &cur_a, &up };
                    uint32_t bx = (uint32_t)std::min(16, C1 / 4), by = 16;
                    launch(fn_dpt_unshuffle, ((uint32_t)(C1 / 4) + bx - 1) / bx,
                           ((uint32_t)W_st[1] + by - 1) / by, (uint32_t)(B * H_st[1]), bx, by, 1, args);
                }
                launch_dpt_conv3x3(fn_dpt_conv_plain, cur_a, dpt_neck_conv_w[1], 0,
                                   nullptr, nullptr, d_dpt_feat[1], B, H_st[1], W_st[1], C1, F);
            }

            // Reassemble Stage 2 (factor=1, C=192)
            {
                int C2 = cfg.dpt_neck_dims[2];
                lt.gemm_nt(d_dpt_tap[2], wptr(dpt_reasm_proj_w[2]), cur_a, M_p, C2, D, false, 1.0f, 0.0f);
                launch_add_bias_f16(cur_a, dpt_reasm_proj_b[2], M_p, C2);
                launch_dpt_conv3x3(fn_dpt_conv_plain, cur_a, dpt_neck_conv_w[2], 0,
                                   nullptr, nullptr, d_dpt_feat[2], B, H_st[2], W_st[2], C2, F);
            }

            // Reassemble Stage 3 (factor=0.5, s=2, C=384)
            {
                int C3 = cfg.dpt_neck_dims[3];
                int M3 = B * H_st[3] * W_st[3];
                lt.gemm_nt(d_dpt_tap[3], wptr(dpt_reasm_proj_w[3]), cur_a, M_p, C3, D, false, 1.0f, 0.0f);
                launch_add_bias_f16(cur_a, dpt_reasm_proj_b[3], M_p, C3);
                {
                    Im2ColS2Params ip { B, H_p, W_p, H_st[3], W_st[3], C3 };
                    void* args[] = { &cur_a, &d_dpt_col, &ip };
                    uint32_t bx = 64, by = 4;
                    launch(fn_dpt_im2col_s2, ((uint32_t)(9 * C3 / 4) + bx - 1) / bx,
                           ((uint32_t)W_st[3] + by - 1) / by, (uint32_t)(B * H_st[3]), bx, by, 1, args);
                }
                lt.gemm_nt(d_dpt_col, wptr(dpt_reasm3_res_w), cur_b, M3, C3, 9 * C3, false, 1.0f, 0.0f);
                launch_add_bias_f16(cur_b, dpt_reasm3_res_b, M3, C3);
                launch_dpt_conv3x3(fn_dpt_conv_plain, cur_b, dpt_neck_conv_w[3], 0,
                                   nullptr, nullptr, d_dpt_feat[3], B, H_st[3], W_st[3], C3, F);
            }

            // Feature Fusion Stage (f = 0..3, deepest stage 3 -> stage 0)
            for (int f = 0; f < 4; ++f) {
                int s_cur = 3 - f;
                int H_c = H_st[s_cur], W_c = W_st[s_cur];
                int H_nxt = (f < 3) ? H_st[s_cur - 1] : (2 * H_st[0]);
                int W_nxt = (f < 3) ? W_st[s_cur - 1] : (2 * W_st[0]);
                const FuseOffs& fo = dpt_fuse[f];

                if (f == 0) {
                    launch_dpt_conv3x3(fn_dpt_conv_pre, d_dpt_feat[3], fo.r2_c1_w, fo.r2_c1_b,
                                       nullptr, nullptr, cur_a, B, H_c, W_c, F, F);
                    launch_dpt_conv3x3(fn_dpt_conv_pre_r1, cur_a, fo.r2_c2_w, fo.r2_c2_b,
                                       d_dpt_feat[3], nullptr, cur_b, B, H_c, W_c, F, F);
                } else {
                    launch_dpt_conv3x3(fn_dpt_conv_pre, d_dpt_feat[s_cur], fo.r1_c1_w, fo.r1_c1_b,
                                       nullptr, nullptr, cur_a, B, H_c, W_c, F, F);
                    launch_dpt_conv3x3(fn_dpt_conv_pre_r2, cur_a, fo.r1_c2_w, fo.r1_c2_b,
                                       d_dpt_feat[s_cur], cur_fused, cur_b, B, H_c, W_c, F, F);
                    launch_dpt_conv3x3(fn_dpt_conv_pre, cur_b, fo.r2_c1_w, fo.r2_c1_b,
                                       nullptr, nullptr, cur_a, B, H_c, W_c, F, F);
                    launch_dpt_conv3x3(fn_dpt_conv_pre_r1, cur_a, fo.r2_c2_w, fo.r2_c2_b,
                                       cur_b, nullptr, cur_fused, B, H_c, W_c, F, F);
                }

                if (F == 64 && ctx.sm_arch >= 75) {
                    void* src_up = (f == 0) ? cur_b : cur_fused;
                    void* dst_up = (f == 0) ? cur_fused : cur_a;
                    const void* pw = wptr(fo.proj_w);
                    const void* pb = wptr(fo.proj_b);
                    BilinearProjParams bp { B, H_c, W_c, H_nxt, W_nxt, F };
                    void* args[] = { &src_up, &pw, &pb, &dst_up, &bp };
                    launch(fn_dpt_bilinear_proj, (uint32_t)((W_nxt + 7) / 8), (uint32_t)((H_nxt + 7) / 8),
                           (uint32_t)B, 128, 1, 1, args);
                    if (f != 0) std::swap(cur_fused, cur_a);
                } else {
                    launch_bilinear_ac((f == 0) ? cur_b : cur_fused, cur_a, B, H_c, W_c, H_nxt, W_nxt, F);
                    int M_nxt = B * H_nxt * W_nxt;
                    lt.gemm_nt(cur_a, wptr(fo.proj_w), cur_fused, M_nxt, F, F, false, 1.0f, 0.0f);
                    launch_add_bias_f16(cur_fused, fo.proj_b, M_nxt, F);
                }
            }

            // Depth Estimation Head
            {
                int H_f = 2 * H_st[0], W_f = 2 * W_st[0];
                int C_mid = F / 2;
                launch_dpt_conv3x3(fn_dpt_conv_bias, cur_fused, dpt_head_c1_w, dpt_head_c1_b,
                                   nullptr, nullptr, cur_a, B, H_f, W_f, F, C_mid);
                launch_bilinear_ac(cur_a, cur_b, B, H_f, W_f, H, W, C_mid);
                if (C_mid == 32 && HD == 32 && ctx.sm_arch >= 75) {
                    const void* w2 = wptr(dpt_head_c2_w);
                    const void* b2 = wptr(dpt_head_c2_b);
                    const void* w3 = wptr(dpt_head_c3_w);
                    const void* b3 = wptr(dpt_head_c3_b);
                    HeadConv23Params h23 { B, H, W, cfg.dpt_is_metric, cfg.dpt_max_depth };
                    void* args[] = { &cur_b, &w2, &b2, &w3, &b3, &d_out_primary, &h23 };
                    launch(fn_dpt_head23, (uint32_t)((W + 7) / 8), (uint32_t)((H + 7) / 8), (uint32_t)B,
                           128, 1, 1, args);
                } else {
                    launch_dpt_conv3x3(fn_dpt_conv_bias_relu, cur_b, dpt_head_c2_w, dpt_head_c2_b,
                                       nullptr, nullptr, cur_a, B, H, W, C_mid, HD);
                    const void* w3 = wptr(dpt_head_c3_w);
                    const void* b3 = wptr(dpt_head_c3_b);
                    DepthHead3Params hp { B, H, W, HD, cfg.dpt_is_metric, cfg.dpt_max_depth };
                    void* args[] = { &cur_a, &w3, &b3, &d_out_primary, &hp };
                    launch(fn_dpt_head3, ((uint32_t)W + 15) / 16, ((uint32_t)(B * H) + 15) / 16, 1, 16, 16, 1, args);
                }
            }
        }
    }

    int run_forward(
        bool is_u8,
        const void* input_ptr,
        int B, int H_in, int W_in,
        int H, int W,
        int l2_normalize,
        int use_cuda_graph,
        void* out_primary,
        void* out_tokens,
        double* out_ms_total,
        bool device_io = false,          // input / outputs are device memory ordered on `caller`
        cudaStream_t caller = nullptr,   // (nullptr = the legacy default stream)
        bool in_f16 = false,
        bool out_f16 = false,
        void* out_pooled = nullptr)      // the pooled row before the projection, needs out_tokens and device_io
    {
        auto t0 = std::chrono::steady_clock::now();
        if (B <= 0 || H <= 0 || W <= 0 || (H % cfg.patch_size) != 0 || (W % cfg.patch_size) != 0) {
            g_last_error = "Invalid input dimensions (H and W must be multiples of patch_size)";
            return -1;
        }
        int H_p = grid(H);
        int W_p = grid(W);
        int N_p = H_p * W_p;
        int S = cfg.has_cls_token + cfg.num_register_tokens + N_p;
        int D = cfg.hidden_dim;

        const int B_run = launched_images(B, use_cuda_graph);

        size_t elem_in = in_f16 ? 2 : sizeof(float);
        size_t in_bytes_user = is_u8 ? (size_t)B * H_in * W_in * 3 : (size_t)B * 3 * H * W * elem_in;
        size_t in_bytes_alloc = is_u8 ? (size_t)B_run * H_in * W_in * 3 : (size_t)B_run * 3 * H * W * elem_in;
        if (!ensure_input_buf(in_bytes_alloc)) return -1;
        prepare_lean();  // the workspace depends on it
        if (!ensure_vit_workspace(B_run, H_p, W_p)) return -1;
        if (cfg.head_type == HEAD_DPT_DEPTH && !ensure_dpt_workspace(B_run, H, W)) return -1;
        if (cfg.has_rope_2d && !ensure_rope2d(H_p, W_p)) return -1;

        size_t prim_per_img = primary_per_image(H, W);
        size_t primary_elems_user = (size_t)B * prim_per_img;
        if (!ensure_output_primary((size_t)B_run * prim_per_img * sizeof(float))) return -1;

        bool want_tokens = (out_tokens != nullptr && has_tokens());
        size_t tok_elems_user = (size_t)B * S * D;
        if (want_tokens && !ensure_output_tokens((size_t)B_run * S * D * sizeof(float))) return -1;

        if (!fc1_b_f16_ready) {
            fc1_b_f16_ready = true;
            // cuBLASLt computes the tanh approximation, which is another function than the exact GELU.
            if (cfg.act_type == ACT_GELU_TANH) {
                d_fc1_b_f16.assign((size_t)cfg.num_layers, nullptr);
                for (int l = 0; l < cfg.num_layers; ++l)  // a layer without a copy takes the separate GELU kernel
                    if (layers[l].fc1_b) d_fc1_b_f16[l] = tfcuda::half_copy(ctx, wptr(layers[l].fc1_b), cfg.mlp_dim);
            }
        }

        // Precompute bicubic pos_embed ONCE outside CUDA Graph when resolution changes
        int base_hp = grid(cfg.base_img_h);
        int base_wp = grid(cfg.base_img_w);
        bool need_pos_interp = (cfg.has_pos_embed != 0) && (H_p != base_hp || W_p != base_wp);
        bool pos_updated = false;
        if (need_pos_interp && (cached_pos_h != H_p || cached_pos_w != W_p)) {
            pos_updated = true;
            size_t need_pos = (size_t)S * D * 4;
            if (need_pos > cap_pos_bytes) {
                void* np_buf = nullptr;
                if (cudaMalloc(&np_buf, need_pos) != cudaSuccess) {
                    g_last_error = "cudaMalloc failed for vit interpolated pos_embed";
                    return -1;
                }
                clear_graphs();
                free_dev(d_pos_interp);
                d_pos_interp = np_buf;
                cap_pos_bytes = need_pos;
            }
            const void* src_p = wptr(pos_embed);
            PosInterpParams pip { base_hp, base_wp, H_p, W_p, D, cfg.has_cls_token };
            void* args[] = { &src_p, &d_pos_interp, &pip };
            uint32_t bx = (uint32_t)std::min(64, D), by = 4;
            launch(fn_pos_interp, ((uint32_t)D + bx - 1) / bx, ((uint32_t)S + by - 1) / by, 1, bx, by, 1, args);
            cached_pos_h = ctx.call_error == cudaSuccess ? H_p : 0;
            cached_pos_w = W_p;
        }

        GraphKey gk { is_u8 ? 1 : 0, B_run, H_in, W_in, H, W, l2_normalize ? 1 : 0, want_tokens ? 1 : 0, 0, in_f16 ? 1 : 0 };
        auto direct_git = (device_io && use_cuda_graph && !pos_updated) ? graph_cache.find(gk) : graph_cache.end();
        const bool direct_graph = (direct_git != graph_cache.end() && direct_git->second.exec != nullptr);
        cudaStream_t run_stream = direct_graph ? caller : ctx.stream;

        // H2D: use pre-pinned staging for small payloads (<=512KB), direct pipelined DMA for large batches!
        // device_io: direct caller-stream graph replay avoids cross-stream event sync once active on caller.
        constexpr size_t kPinThresh = 512 * 1024;
        if (device_io) {
            if (direct_graph) {
                if (last_exec_stream != nullptr && last_exec_stream != named(run_stream)) {
                    if (cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
                        cudaStreamWaitEvent(run_stream, ev_caller, 0) != cudaSuccess) {
                        g_last_error = "cannot order caller stream after previous engine stream";
                        return -1;
                    }
                }
            } else {
                if (cudaEventRecord(ev_caller, caller) != cudaSuccess || cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                    g_last_error = "cannot order the engine stream after the caller stream";
                    return -1;
                }
                if (last_exec_stream != nullptr && last_exec_stream != ctx.stream && last_exec_stream != named(caller)) {
                    if (cudaEventRecord(ev_done, last_exec_stream) != cudaSuccess ||
                        cudaStreamWaitEvent(ctx.stream, ev_done, 0) != cudaSuccess) {
                        g_last_error = "cannot order engine stream after previous stream";
                        return -1;
                    }
                }
            }
            cudaMemcpyAsync(d_in, input_ptr, in_bytes_user, cudaMemcpyDeviceToDevice, run_stream);
        } else {
            if (last_exec_stream != nullptr && last_exec_stream != ctx.stream) {
                if (!ev_caller && cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming) != cudaSuccess) {
                    g_last_error = "cudaEventCreate failed";
                    return -1;
                }
                if (cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                    g_last_error = "cannot order engine stream after previous stream";
                    return -1;
                }
            }
            if (in_bytes_user <= kPinThresh) {
                std::memcpy(h_in_pin, input_ptr, in_bytes_user);
                cudaMemcpyAsync(d_in, h_in_pin, in_bytes_user, cudaMemcpyHostToDevice, ctx.stream);
            } else {
                cudaMemcpyAsync(d_in, input_ptr, in_bytes_user, cudaMemcpyHostToDevice, ctx.stream);
            }
        }

        if (direct_graph) {
            cudaError_t gerr = cudaGraphLaunch(direct_git->second.exec, run_stream);
            if (gerr != cudaSuccess) {
                g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(gerr);
                return -1;
            }
        } else if (use_cuda_graph) {
            if (graph_cache.find(gk) == graph_cache.end() && graph_cache.size() >= 16) {
                clear_graphs();
            }
            GraphSlot& slot = graph_cache[gk];
            if (slot.exec) {
                tfcuda::launch_graph(ctx, slot.exec);
            } else if (slot.seen == 0) {
                encode_compute(is_u8, B_run, H_in, W_in, H, W, l2_normalize, want_tokens, need_pos_interp, 0, false, in_f16);
                slot.seen = 1;
            } else {
                cudaGraph_t graph = nullptr;
                const cudaError_t before = ctx.call_error;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);  // never leave ctx.stream in capture
                cudaError_t cap_err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (cap_err == cudaSuccess) {
                    encode_compute(is_u8, B_run, H_in, W_in, H, W, l2_normalize, want_tokens, need_pos_interp, 0, false, in_f16);
                    cap_err = tfcuda::end_capture(ctx, &graph);
                }
                if (cap_err == cudaSuccess && graph) {
                    cudaError_t inst_err = cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess && slot.exec) {
                        tfcuda::launch_graph(ctx, slot.exec);
                    } else {
                        slot.exec = nullptr;
                        encode_compute(is_u8, B_run, H_in, W_in, H, W, l2_normalize, want_tokens, need_pos_interp, 0, false, in_f16);
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    lt.failed = false;  // a lost capture fails its products, and all of them run again here
                    ctx.call_error = before;  // what failed in the lost recording does not count for its repeat
                    encode_compute(is_u8, B_run, H_in, W_in, H, W, l2_normalize, want_tokens, need_pos_interp, 0, false, in_f16);
                }
            }
        } else {
            encode_compute(is_u8, B_run, H_in, W_in, H, W, l2_normalize, want_tokens, need_pos_interp, 0, false, in_f16);
        }

        if (lt.failed) {
            lt.failed = false;
            cudaStreamSynchronize(ctx.stream);  // the caller may free its input after this call
            last_exec_stream = nullptr;
            clear_graphs();                     // a graph recorded now would lack the product
            g_last_error = ctx.last_error;
            return -1;
        }
        tfcuda::flush_autotune_cache(ctx);  // now, for an engine that is made while this one lives: it takes the same products

        // D2H: pinned staging for small outputs, direct pipelined DMA for large outputs (e.g. DA2 depth maps)
        size_t out_p_bytes = primary_elems_user * sizeof(float);
        size_t out_t_bytes = tok_elems_user * sizeof(float);
        if (device_io) {
            auto emit_out = [&](void* dst, const void* src, size_t elems) -> bool {
                if (!out_f16) {
                    return cudaMemcpyAsync(dst, src, elems * sizeof(float), cudaMemcpyDeviceToDevice, run_stream) == cudaSuccess;
                }
                int n = (int)elems;
                int threads = (n >> 2) + (n & 3);
                void* args[] = { &src, &dst, &n };
                return launch_on(fn_f32_to_f16, ((uint32_t)threads + 255) / 256, 1, 1, 256, 1, 1, args, run_stream);
            };
            if (out_primary && !emit_out(out_primary, d_out_primary, primary_elems_user)) return -1;
            if (out_pooled && !emit_out(out_pooled, d_cls_f32, (size_t)B * D)) return -1;
            if (want_tokens && !emit_out(out_tokens, d_res, tok_elems_user)) return -1;
            cudaError_t err = cudaSuccess;
            if (!direct_graph) {
                err = cudaEventRecord(ev_done, ctx.stream);
                if (err == cudaSuccess) err = cudaStreamWaitEvent(caller, ev_done, 0);
            }
            if (err == cudaSuccess) err = cudaGetLastError();
            if (err == cudaSuccess) err = ctx.call_error;
            if (err != cudaSuccess) {
                g_last_error = std::string("device forward enqueue failed: ") + cudaGetErrorString(err);
                return -1;
            }
            last_exec_stream = named(run_stream);
            if (out_ms_total)
                *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        bool use_pin_p = (out_p_bytes <= kPinThresh);
        bool use_pin_t = (out_t_bytes <= kPinThresh);
        if (out_primary) {
            cudaMemcpyAsync(use_pin_p ? h_out_primary_pin : out_primary,
                            d_out_primary, out_p_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (want_tokens) {
            cudaMemcpyAsync(use_pin_t ? h_out_tokens_pin : out_tokens,
                            d_res, out_t_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        }
        cudaError_t serr = tfcuda::synchronize(ctx);
        last_exec_stream = nullptr;
        if (serr != cudaSuccess) {
            g_last_error = std::string("CUDA stream sync failed: ") + cudaGetErrorString(serr);
            return -1;
        }
        if (out_primary && use_pin_p) std::memcpy(out_primary, h_out_primary_pin, out_p_bytes);
        if (want_tokens && use_pin_t) std::memcpy(out_tokens, h_out_tokens_pin, out_t_bytes);

        if (out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return 0;
    }

    // Images do not depend on each other, so a batch that is too large for one pass runs in parts.
    int forward(bool is_u8, const void* input, int B, int H_in, int W_in, int H, int W, int l2_normalize, int use_cuda_graph,
                void* primary, void* tokens, double* out_ms, bool device_io = false, cudaStream_t caller = nullptr,
                bool in_f16 = false, bool out_f16 = false) {
        if (cfg.is_text) {
            g_last_error = "Text tower engine expects tf_vit_forward_tokens_i32 / tf_vit_forward_tokens_device";
            return -1;
        }
        const bool valid = H >= cfg.patch_size && W >= cfg.patch_size;  // run_forward names what is wrong with the rest
        const int most = !valid ? B : std::min(cached_images(H, W), tfcuda::largest_part(
            max_images(H, W), [&](int n) { return launched_images(n, use_cuda_graph); }));
        const size_t elem_in = in_f16 ? 2 : sizeof(float);
        const size_t elem_out = out_f16 ? 2 : sizeof(float);
        const size_t in_bytes = is_u8 ? (size_t)H_in * W_in * 3 : (size_t)H * W * 3 * elem_in;
        const size_t token_values = valid ? (size_t)(cfg.has_cls_token + cfg.num_register_tokens + grid(H) * grid(W)) * cfg.hidden_dim : 0;
        double total = 0.0;
        for (int first = 0; first == 0 || first < B; first += most) {
            double ms = 0.0;
            const int rc = run_forward(is_u8, static_cast<const char*>(input) + first * in_bytes, std::min(most, B - first),
                                       H_in, W_in, H, W, l2_normalize, use_cuda_graph,
                                       primary ? static_cast<char*>(primary) + first * primary_per_image(H, W) * elem_out : nullptr,
                                       tokens ? static_cast<char*>(tokens) + first * token_values * elem_out : nullptr,
                                       &ms, device_io, caller, in_f16, out_f16);
            if (rc != 0) return rc;
            total += ms;
        }
        if (out_ms) *out_ms = total;
        return 0;
    }

    int forward_tokens(
        const void* input_ids, const void* pool_indices,
        int B, int S, int l2_normalize, int use_cuda_graph,
        void* out_primary, void* out_tokens, double* out_ms,
        bool device_io = false, cudaStream_t caller = nullptr,
        bool out_f16 = false, bool ids_i64 = false, bool pool_i64 = false)
    {
        auto t0 = std::chrono::steady_clock::now();
        if (!cfg.is_text) {
            g_last_error = "Vision engine does not accept token IDs";
            return -1;
        }
        if (B <= 0 || S <= 0 || S > cfg.max_pos) {
            g_last_error = "Invalid token dimensions (B <= 0 or S <= 0 or S > max_pos)";
            return -1;
        }
        const int D = cfg.hidden_dim;
        const int B_run = launched_images(B, use_cuda_graph);
        const bool has_pool = (pool_indices != nullptr);
        const size_t in_bytes_user = (size_t)B * S * sizeof(int);
        const size_t in_bytes_alloc = (size_t)B_run * S * sizeof(int);
        if (!ensure_input_buf(in_bytes_alloc)) return -1;
        if (!ensure_vit_workspace(B_run, 0, 0, S)) return -1;
        if (has_pool && !ensure_pool_idx_buf(B_run)) return -1;

        size_t prim_per_seq = primary_per_image(0, 0);
        size_t primary_elems_user = (size_t)B * prim_per_seq;
        if (!ensure_output_primary((size_t)B_run * prim_per_seq * sizeof(float))) return -1;

        bool want_tokens = (out_tokens != nullptr);
        size_t tok_elems_user = (size_t)B * S * D;
        if (want_tokens && !ensure_output_tokens((size_t)B_run * S * D * sizeof(float))) return -1;

        if (!fc1_b_f16_ready) {
            fc1_b_f16_ready = true;
            if (cfg.act_type == ACT_GELU_TANH) {
                d_fc1_b_f16.assign((size_t)cfg.num_layers, nullptr);
                for (int l = 0; l < cfg.num_layers; ++l)
                    if (layers[l].fc1_b) d_fc1_b_f16[l] = tfcuda::half_copy(ctx, wptr(layers[l].fc1_b), cfg.mlp_dim);
            }
        }

        GraphKey gk { 2, B_run, S, 0, 0, 0, l2_normalize ? 1 : 0, want_tokens ? 1 : 0, has_pool ? 1 : 0, 0 };
        auto direct_git = (device_io && use_cuda_graph) ? graph_cache.find(gk) : graph_cache.end();
        const bool direct_graph = (direct_git != graph_cache.end() && direct_git->second.exec != nullptr);
        cudaStream_t run_stream = direct_graph ? caller : ctx.stream;

        constexpr size_t kPinThresh = 512 * 1024;
        if (device_io) {
            if (direct_graph) {
                if (last_exec_stream != nullptr && last_exec_stream != named(run_stream)) {
                    if (cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
                        cudaStreamWaitEvent(run_stream, ev_caller, 0) != cudaSuccess) {
                        g_last_error = "cannot order caller stream after previous engine stream";
                        return -1;
                    }
                }
            } else {
                if (cudaEventRecord(ev_caller, caller) != cudaSuccess || cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                    g_last_error = "cannot order the engine stream after the caller stream";
                    return -1;
                }
                if (last_exec_stream != nullptr && last_exec_stream != ctx.stream && last_exec_stream != named(caller)) {
                    if (cudaEventRecord(ev_done, last_exec_stream) != cudaSuccess ||
                        cudaStreamWaitEvent(ctx.stream, ev_done, 0) != cudaSuccess) {
                        g_last_error = "cannot order engine stream after previous stream";
                        return -1;
                    }
                }
            }
            if (ids_i64) {
                int n = B * S;
                void* cargs[] = { &input_ids, &d_in, &n };
                if (!launch_on(fn_i64_to_i32, ((uint32_t)n + 255) / 256, 1, 1, 256, 1, 1, cargs, run_stream)) return -1;
            } else {
                cudaMemcpyAsync(d_in, input_ids, in_bytes_user, cudaMemcpyDeviceToDevice, run_stream);
            }
            if (has_pool) {
                if (pool_i64) {
                    int n = B;
                    void* cargs[] = { &pool_indices, &d_pool_idx, &n };
                    if (!launch_on(fn_i64_to_i32, ((uint32_t)n + 255) / 256, 1, 1, 256, 1, 1, cargs, run_stream)) return -1;
                } else {
                    cudaMemcpyAsync(d_pool_idx, pool_indices, (size_t)B * sizeof(int), cudaMemcpyDeviceToDevice, run_stream);
                }
            }
        } else {
            if (last_exec_stream != nullptr && last_exec_stream != ctx.stream) {
                if (!ev_caller && cudaEventCreateWithFlags(&ev_caller, cudaEventDisableTiming) != cudaSuccess) {
                    g_last_error = "cudaEventCreate failed";
                    return -1;
                }
                if (cudaEventRecord(ev_caller, last_exec_stream) != cudaSuccess ||
                    cudaStreamWaitEvent(ctx.stream, ev_caller, 0) != cudaSuccess) {
                    g_last_error = "cannot order engine stream after previous stream";
                    return -1;
                }
            }
            if (in_bytes_user <= kPinThresh) {
                std::memcpy(h_in_pin, input_ids, in_bytes_user);
                cudaMemcpyAsync(d_in, h_in_pin, in_bytes_user, cudaMemcpyHostToDevice, ctx.stream);
                if (has_pool) cudaMemcpyAsync(d_pool_idx, pool_indices, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
            } else {
                cudaMemcpyAsync(d_in, input_ids, in_bytes_user, cudaMemcpyHostToDevice, ctx.stream);
                if (has_pool) cudaMemcpyAsync(d_pool_idx, pool_indices, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, ctx.stream);
            }
        }
        if (B_run > B) {
            cudaMemsetAsync((char*)d_in + in_bytes_user, 0, in_bytes_alloc - in_bytes_user, run_stream);
            if (has_pool) cudaMemsetAsync((char*)d_pool_idx + (size_t)B * sizeof(int), 0, (size_t)(B_run - B) * sizeof(int), run_stream);
        }

        if (direct_graph) {
            cudaError_t gerr = cudaGraphLaunch(direct_git->second.exec, run_stream);
            if (gerr != cudaSuccess) {
                g_last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(gerr);
                return -1;
            }
        } else if (use_cuda_graph) {
            if (graph_cache.find(gk) == graph_cache.end() && graph_cache.size() >= 16) {
                clear_graphs();
            }
            GraphSlot& slot = graph_cache[gk];
            if (slot.exec) {
                tfcuda::launch_graph(ctx, slot.exec);
            } else if (slot.seen == 0) {
                encode_compute(false, B_run, 0, 0, 0, 0, l2_normalize, want_tokens, false, S, has_pool);
                slot.seen = 1;
            } else {
                cudaGraph_t graph = nullptr;
                const cudaError_t before = ctx.call_error;
                tfcuda::CaptureAbortOnExit cap_abort(ctx);
                cudaError_t cap_err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
                if (cap_err == cudaSuccess) {
                    encode_compute(false, B_run, 0, 0, 0, 0, l2_normalize, want_tokens, false, S, has_pool);
                    cap_err = tfcuda::end_capture(ctx, &graph);
                }
                if (cap_err == cudaSuccess && graph) {
                    cudaError_t inst_err = cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess && slot.exec) {
                        tfcuda::launch_graph(ctx, slot.exec);
                    } else {
                        slot.exec = nullptr;
                        encode_compute(false, B_run, 0, 0, 0, 0, l2_normalize, want_tokens, false, S, has_pool);
                    }
                } else {
                    if (graph) cudaGraphDestroy(graph);
                    lt.failed = false;
                    ctx.call_error = before;
                    encode_compute(false, B_run, 0, 0, 0, 0, l2_normalize, want_tokens, false, S, has_pool);
                }
            }
        } else {
            encode_compute(false, B_run, 0, 0, 0, 0, l2_normalize, want_tokens, false, S, has_pool);
        }

        if (lt.failed) {
            lt.failed = false;
            cudaStreamSynchronize(ctx.stream);
            last_exec_stream = nullptr;
            clear_graphs();
            g_last_error = ctx.last_error;
            return -1;
        }
        tfcuda::flush_autotune_cache(ctx);

        size_t out_p_bytes = primary_elems_user * sizeof(float);
        size_t out_t_bytes = tok_elems_user * sizeof(float);
        if (device_io) {
            auto emit_out = [&](void* dst, const void* src, size_t elems) -> bool {
                if (!out_f16) {
                    return cudaMemcpyAsync(dst, src, elems * sizeof(float), cudaMemcpyDeviceToDevice, run_stream) == cudaSuccess;
                }
                int n = (int)elems;
                int threads = (n >> 2) + (n & 3);
                void* args[] = { &src, &dst, &n };
                return launch_on(fn_f32_to_f16, ((uint32_t)threads + 255) / 256, 1, 1, 256, 1, 1, args, run_stream);
            };
            if (out_primary && !emit_out(out_primary, d_out_primary, primary_elems_user)) return -1;
            if (want_tokens && !emit_out(out_tokens, d_res, tok_elems_user)) return -1;
            cudaError_t err = cudaSuccess;
            if (!direct_graph) {
                err = cudaEventRecord(ev_done, ctx.stream);
                if (err == cudaSuccess) err = cudaStreamWaitEvent(caller, ev_done, 0);
            }
            if (err == cudaSuccess) err = cudaGetLastError();
            if (err == cudaSuccess) err = ctx.call_error;
            if (err != cudaSuccess) {
                g_last_error = std::string("device token forward enqueue failed: ") + cudaGetErrorString(err);
                return -1;
            }
            last_exec_stream = named(run_stream);
            if (out_ms)
                *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return 0;
        }
        bool use_pin_p = (out_p_bytes <= kPinThresh);
        bool use_pin_t = (out_t_bytes <= kPinThresh);
        if (out_primary) {
            cudaMemcpyAsync(use_pin_p ? h_out_primary_pin : out_primary,
                            d_out_primary, out_p_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        }
        if (want_tokens) {
            cudaMemcpyAsync(use_pin_t ? h_out_tokens_pin : out_tokens,
                            d_res, out_t_bytes, cudaMemcpyDeviceToHost, ctx.stream);
        }
        cudaError_t serr = tfcuda::synchronize(ctx);
        last_exec_stream = nullptr;
        if (serr != cudaSuccess) {
            g_last_error = std::string("CUDA stream sync failed: ") + cudaGetErrorString(serr);
            return -1;
        }
        if (out_primary && use_pin_p) std::memcpy(out_primary, h_out_primary_pin, out_p_bytes);
        if (want_tokens && use_pin_t) std::memcpy(out_tokens, h_out_tokens_pin, out_t_bytes);
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // The default stream has the handle null, which would read as "no pass".
    static cudaStream_t named(cudaStream_t stream) { return stream ? stream : cudaStreamLegacy; }

    // Lets the kernels launch on the stream of a caller for a while.
    struct OnStream {
        tfcuda::Context& ctx;
        cudaStream_t own;
        OnStream(tfcuda::Context& c, cudaStream_t stream) : ctx(c), own(c.stream) { ctx.stream = stream; }
        ~OnStream() { ctx.stream = own; }
    };

    bool ensure_events() {
        for (cudaEvent_t* ev : {&ev_caller, &ev_done}) {
            if (!*ev && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
                g_last_error = "cudaEventCreate failed";
                return false;
            }
        }
        return true;
    }

    // Later work of `stream` starts after the work that `first` has now.
    bool order_after(cudaStream_t stream, cudaStream_t first) {
        if (named(stream) == named(first)) return true;
        if (cudaEventRecord(ev_caller, first) == cudaSuccess && cudaStreamWaitEvent(stream, ev_caller, 0) == cudaSuccess) return true;
        g_last_error = "cannot order the streams of the caller and of the engine";
        return false;
    }

    bool emit(void* dst, const void* src, size_t elems, bool f16, cudaStream_t stream) {
        if (!f16) return cudaMemcpyAsync(dst, src, elems * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
        int n = (int)elems, threads = (n >> 2) + (n & 3);
        void* args[] = { &src, &dst, &n };
        return launch_on(fn_f32_to_f16, ((uint32_t)threads + 255) / 256, 1, 1, 256, 1, 1, args, stream);
    }

    // Texts of a caller: the card reads the ids and the mask on `stream`, and text_run starts the pass after that.
    bool text_begin(const TfViTRun& c, cudaStream_t stream) {
        const int B = c.texts, S = c.length, B_run = launched_images(B, c.flags & RUN_GRAPH);
        if (!cfg.is_text || !cfg.is_causal || S > cfg.max_pos) {
            g_last_error = "Texts need a causal text tower and at most max_pos tokens";
            return false;
        }
        if (!ensure_events() || !ensure_input_buf((size_t)B_run * S * sizeof(int)) || !ensure_vit_workspace(B_run, 0, 0, S) ||
            !ensure_pool_idx_buf(B_run) || !ensure_output_primary((size_t)B_run * primary_per_image(0, 0) * sizeof(float)) ||
            (c.text_tokens && !ensure_output_tokens((size_t)B_run * S * cfg.hidden_dim * sizeof(float))))
            return false;
        const size_t need = (size_t)B * sizeof(long long);
        if (need > cap_facts) {
            if (h_facts && last_exec_stream) cudaStreamSynchronize(last_exec_stream);  // a failed call may have left a kernel behind
            void* mem = nullptr;
            const size_t size = std::max<size_t>(need, 4096);
            if (cudaMallocHost(&mem, size) != cudaSuccess) {
                g_last_error = "cudaMallocHost failed for the facts about the texts";
                return false;
            }
            std::memset(mem, 0, size);
            free_pin(h_facts);
            h_facts = mem;
            cap_facts = size;
        }
        ticket = ticket == INT32_MAX ? 1 : ticket + 1;
        if (last_exec_stream && !order_after(stream, last_exec_stream)) return false;
        const int eos = cfg.eos_token_id == 2 ? -1 : cfg.eos_token_id;
        TextRowsParams p { reinterpret_cast<const void*>(c.ids), reinterpret_cast<const void*>(c.mask), static_cast<long long*>(h_facts),
                           c.mask_one, B, S, eos, (c.flags & RUN_IDS_I64) ? 1 : 0, c.mask_bytes, ticket, cfg.vocab_size };
        int* lens = row_lens();
        void* args[] = { &p, &d_in, &d_pool_idx, &lens };
        if (!launch_on(fn_text_rows, (uint32_t)B_run, 1, 1, 128, 1, 1, args, stream)) return false;
        last_exec_stream = named(stream);
        return true;
    }

    bool wait_facts(int B, cudaStream_t stream) {
        const volatile long long* seen = static_cast<const long long*>(h_facts);
        uint32_t spins = 0;
        for (int b = 0; b < B; ) {
            if ((seen[b] >> 32) == ticket) { ++b; continue; }
            if (++spins % 65536u != 0) continue;
            const cudaError_t state = cudaStreamQuery(stream);
            if (state == cudaErrorNotReady) { cudaGetLastError(); continue; }
            if (state == cudaSuccess && (seen[b] >> 32) == ticket) continue;
            g_last_error = std::string("the texts were not reported: ") + cudaGetErrorString(state);
            return false;
        }
        return true;
    }

    // 0: valid prefix mask, 1: unsupported mask layout (before vision or text compute), -1: error.
    int text_check_facts(const TfViTRun& c, cudaStream_t stream, int& last_out, bool& padded_out) {
        const int B = c.texts;
        if (!wait_facts(B, stream)) return -1;
        int last = 0;
        bool padded = false;
        for (int b = 0; b < B; ++b) {
            const int fact = (int)(uint32_t)(static_cast<const long long*>(h_facts)[b] & 0xffffffffLL);
            if (fact < 0) return 1;
            last = std::max(last, fact & ~(1 << 30));
            padded = padded || (fact >> 30);
        }
        if (padded && !fn_flash_attn_causal_lens) return 1;
        last_out = last;
        padded_out = padded;
        return 0;
    }

    // 0: done, 1: the kernels do not cover this mask, -1: error. No token looks at a later one, so without the hidden
    // states of all tokens the pass ends at the last token that stands for a text, rounded up to a multiple of eight.
    int text_run(const TfViTRun& c, cudaStream_t stream, int last, bool padded) {
        const int B = c.texts, stride = c.length, D = cfg.hidden_dim;
        const bool graph = c.flags & RUN_GRAPH, f16 = c.flags & RUN_OUT_F16, want_tokens = c.text_tokens != 0;
        const int B_run = launched_images(B, graph), l2 = (c.flags & RUN_NORMALIZE) ? 1 : 0;
        const int S = want_tokens ? stride : std::min(stride, (last + 8) & ~7);
        const GraphKey key { 3, B_run, S, stride, padded ? 1 : 0, 0, l2, want_tokens ? 1 : 0, 1, 0 };
        const auto encode = [&] { encode_compute(false, B_run, 0, 0, 0, 0, l2, want_tokens, false, S, true, false, stride, padded); };
        auto slot = graph ? graph_cache.find(key) : graph_cache.end();
        if (graph && slot == graph_cache.end()) {
            if (graph_cache.size() >= 64) { clear_graphs(); last_exec_stream = named(stream); }  // texts come in many lengths
            slot = graph_cache.emplace(key, GraphSlot{}).first;
        }
        if (slot != graph_cache.end() && !slot->second.exec && slot->second.seen < 9 && slot->second.seen++) {  // the second pass of a shape records it
            cudaGraph_t recorded = nullptr;
            const cudaError_t before = ctx.call_error;
            tfcuda::CaptureAbortOnExit cap_abort(ctx);
            cudaError_t err = cudaStreamBeginCapture(ctx.stream, cudaStreamCaptureModeThreadLocal);
            if (err == cudaSuccess) { encode(); err = tfcuda::end_capture(ctx, &recorded); }
            if (err != cudaSuccess || !recorded || cudaGraphInstantiate(&slot->second.exec, recorded, nullptr, nullptr, 0) != cudaSuccess) {
                slot->second.exec = nullptr;
                lt.failed = false;
                ctx.call_error = before;
            }
            if (recorded) cudaGraphDestroy(recorded);
        }
        const OnStream on(ctx, stream);
        if (slot != graph_cache.end() && slot->second.exec) tfcuda::launch_graph(ctx, slot->second.exec);
        else encode();
        if (lt.failed) {
            lt.failed = false;
            clear_graphs();
            g_last_error = ctx.last_error;
            return -1;
        }
        tfcuda::flush_autotune_cache(ctx);
        const size_t prim = primary_per_image(0, 0);
        bool ok = emit(reinterpret_cast<void*>(c.text_features), d_out_primary, B * prim, f16, stream);
        if (c.text_pooled) ok = ok && emit(reinterpret_cast<void*>(c.text_pooled), cfg.has_visual_proj ? d_cls_f32 : d_out_primary, (size_t)B * D, f16, stream);
        if (want_tokens) ok = ok && emit(reinterpret_cast<void*>(c.text_tokens), d_res, (size_t)B * stride * D, f16, stream);
        if (!ok || ctx.call_error != cudaSuccess) {
            g_last_error = std::string("the pass over texts failed: ") + cudaGetErrorString(ctx.call_error) + " " + ctx.last_error;
            return -1;
        }
        return 0;
    }

    tfphoto::Photos photos;

    ~ViTCudaEngine() {
        photos.destroy();
        if (ev_caller) cudaEventDestroy(ev_caller);
        if (ev_done) cudaEventDestroy(ev_done);
        for (void* dp : d_fc1_b_f16) free_dev(dp);
        d_fc1_b_f16.clear();
        for (void* dp : d_qkv_b_f16) free_dev(dp);
        clear_graphs();
        lt.destroy();
        free_dev(d_in); free_pin(h_in_pin);
        free_dev(d_out_primary); free_pin(h_out_primary_pin);
        free_dev(d_out_tokens); free_pin(h_out_tokens_pin);
        free_dev(d_patches); free_dev(d_patch_out); free_dev(d_patch_w); free_dev(d_patch_w_f16);
        free_dev(d_res); free_dev(d_res_h16); free_dev(d_xnorm); free_dev(d_qkv);
        free_dev(d_attn); free_dev(d_mlp); free_dev(d_mlp_gate); free_dev(d_fc1_f32);
        for (void*& w : d_split_fc1_w) free_dev(w);
        for (void*& w : d_split_fc2_w) free_dev(w);
        free_dev(d_cls_f16); free_dev(d_cls_f32); free_dev(d_head_pad); free_dev(d_pool_idx); free_pin(h_facts);
        free_dev(d_map_a); free_dev(d_map_norm); free_dev(d_map_mlp);
        free_dev(d_pose_proj);
        free_dev(d_pos_interp); free_dev(even.parts);
        lean.release();
        free_dev(d_rope_cos); free_dev(d_rope_sin);
        for (int s = 0; s < 4; ++s) { free_dev(d_dpt_tap[s]); free_dev(d_dpt_feat[s]); }
        free_dev(d_dpt_a); free_dev(d_dpt_b); free_dev(d_dpt_fused); free_dev(d_dpt_col);
        tfcuda::free_tfw_raw(weights);
        tfcuda::destroy_context(ctx);
    }
};

} // namespace

extern "C" {

const char* tf_vit_last_error() { return g_last_error.c_str(); }

void tf_vit_destroy(void* handle);
void* tf_vit_create(const char* vit_cuh_path, const char* tfw_path) {
    g_last_error.clear();
    if (!tfw_path || !tfw_path[0]) {
        g_last_error = "Null or empty tfw_path";
        return nullptr;
    }
    std::string resolved_cuh = (vit_cuh_path && vit_cuh_path[0])
        ? std::string(vit_cuh_path)
        : tfcuda::resolve_shader_path("tf_vit_cuda.cuh", "vit");
    if (resolved_cuh.empty()) {
        g_last_error = "Failed to locate tf_vit_cuda.cuh";
        return nullptr;
    }

    auto* eng = new ViTCudaEngine();

    // The tuner is on by default for Ampere/Turing (A10G/3090) and Blackwell (sm>=100),
    // while Ada (sm_89) omits s16816 (id=21) from heuristics so keep autotune_default=false
    // on sm_89..99 to take tf_cuda_core's deterministic zero-cache sm_89 s16816 upgrade path.
    int cc_maj = 0, cc_min = 0;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, 0);
    const int cc_arch = cc_maj * 10 + cc_min;
    eng->ctx.autotune_default = (cc_arch < 89 || cc_arch >= 100);
    if (!tfcuda::init_context(eng->ctx, 0, 32)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    eng->lt.ctx = &eng->ctx;

    std::string tfw_s(tfw_path);
    if (!parse_vit_json(tfw_s + ".json", eng->cfg, eng->offsets, g_last_error)) {
        delete eng;
        return nullptr;
    }
    // The 3x3 convolutions of the depth head compile to empty bodies below sm_75: refuse, never return garbage.
    if (eng->cfg.head_type == HEAD_DPT_DEPTH && eng->ctx.sm_arch < 75) {
        g_last_error = "The Depth-Anything CUDA head requires compute capability >= 7.5 (Turing+); found sm_" +
                       std::to_string(eng->ctx.sm_arch) + " (" + eng->ctx.device_name + ")";
        delete eng;
        return nullptr;
    }

    std::string src = tfcuda::read_text_file_str(resolved_cuh);
    if (src.empty()) {
        g_last_error = "Failed to read CUDA kernel source: " + resolved_cuh;
        delete eng;
        return nullptr;
    }
    // Tensor-core attention needs its head width at compile time.
    const int head_dim = eng->cfg.head_dim;
    const bool mma_attn = eng->ctx.sm_arch >= 75 && head_dim >= 8 && head_dim <= 128 && head_dim % 8 == 0;
    std::vector<std::string> options;
    if (mma_attn) options.push_back("-DVIT_HEAD_DIM=" + std::to_string(head_dim));
    eng->mod = tfcuda::compile_or_load_module(eng->ctx, "tf_vit_cuda", src, options, false, nullptr, tfcuda::kProgramParts);
    if (!eng->mod) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }
    if (!tfcuda::load_tfw_raw(eng->ctx, tfw_s, eng->weights)) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    // Bind kernels
    auto gf = [&](const char* name) { return tfcuda::get_kernel(eng->ctx, eng->mod, name); };
    if (eng->ctx.sm_arch >= 80) {
        const int act = eng->cfg.act_type == ACT_GELU_QUICK ? 1 : eng->cfg.act_type == ACT_GELU_TANH ? 2 : 0;
        tfeven::load(eng->ctx, src, act, eng->even);
        eng->fn_parts_doln    = gf("vit_res_parts_doln");
        eng->fn_parts_noln    = gf("vit_res_parts_noln");
        eng->fn_parts_ls_doln = gf("vit_res_parts_ls_doln");
        eng->fn_parts_ls_noln = gf("vit_res_parts_ls_noln");
        eng->fn_parts_ls_f32_to_h16_doln = gf("vit_res_parts_ls_f32_to_h16_doln");
        eng->fn_parts_ls_h16_doln        = gf("vit_res_parts_ls_h16_doln");
        eng->fn_parts_ls_h16_noln        = gf("vit_res_parts_ls_h16_noln");
        static const char* const steps[2][5] = {
            {"vit_res_parts_doln", "vit_res_parts_fh", "vit_res_parts_hh", "vit_res_parts_hf", "vit_res_parts_hf_noln"},
            {"vit_res_whole_ff", "vit_res_whole_fh", "vit_res_whole_hh", "vit_res_whole_hf", "vit_res_whole_hf_noln"}};
        for (int i = 0; i < 2; ++i) for (int k = 0; k < 5; ++k) eng->fn_res_f16[i][k] = gf(steps[i][k]);
        eng->res_f16 = ViTCudaEngine::tiles_on("TF_VIT_RES_F16", true);
        const bool all = eng->fn_parts_doln && eng->fn_parts_noln &&
                         eng->fn_parts_ls_doln && eng->fn_parts_ls_noln && eng->fn_parts_ls_f32_to_h16_doln &&
                         eng->fn_parts_ls_h16_doln && eng->fn_parts_ls_h16_noln;
        if (!all && eng->even.parts) free_dev(eng->even.parts);
        const bool slow = eng->even.slow_mma;
        eng->tiles_qkv = ViTCudaEngine::tiles_on("TF_VIT_TILES_QKV", slow);
        eng->tiles_out = ViTCudaEngine::tiles_on("TF_VIT_TILES_OUT", slow);
        eng->tiles_fc1 = ViTCudaEngine::tiles_on("TF_VIT_TILES_FC1", true);
        eng->tiles_fc2 = ViTCudaEngine::tiles_on("TF_VIT_TILES_FC2", slow);
    }
    eng->fn_ln_f16           = gf("layernorm_f32_to_f16");
    eng->fn_ln_inp           = gf("layernorm_f32_inplace");
    eng->fn_ln_inp_and_f16   = gf("layernorm_f32_inp_and_f16");
    eng->fn_nchw_patches         = gf("vit_nchw_to_patches_f32");
    eng->fn_nchw_f16_patches_f32 = gf("vit_nchw_f16_to_patches_f32");
    eng->fn_nchw_patches_f16     = gf("vit_nchw_to_patches_f16");
    eng->fn_nchw_f16_patches_f16 = gf("vit_nchw_f16_to_patches_f16");
    eng->fn_u8_patches       = gf("vit_rgb_u8_to_patches_f32");
    eng->fn_pos_interp       = gf("vit_interp_pos_embed_f32");
    eng->fn_embed_asm        = gf("vit_embed_assemble_parts");
    if (mma_attn) {
        eng->fn_flash_attn        = gf("vit_flash_attn");
        eng->fn_flash_attn_causal = gf("vit_flash_attn_causal");
        eng->fn_flash_attn_causal_lens = gf("vit_flash_attn_causal_lens");
        if (eng->fn_flash_attn) {
            cuFuncSetAttribute(eng->fn_flash_attn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                               CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
        }
        for (CUfunction fn : {eng->fn_flash_attn_causal, eng->fn_flash_attn_causal_lens}) {
            if (fn) cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                               CU_SHAREDMEM_CARVEOUT_MAX_SHARED);
        }
    }
    eng->fn_flash_attn_gen   = gf("vit_flash_attn2_generic");
    eng->fn_text_embed_ln    = gf("vit_text_embed_ln_f32_to_f16");
    eng->fn_rope2d_qkv       = gf("vit_apply_rope2d_qkv_f16");
    eng->fn_bias_swiglu      = gf("vit_bias_swiglu_f16");
    eng->fn_pool_ln          = gf("vit_pool_ln_f32_to_f16");
    eng->fn_slice_bias_f32   = gf("vit_slice_bias_f32");
    eng->fn_res_nols_doln    = gf("vit_res_bias_ln_nols_doln");
    eng->fn_res_nols_noln    = gf("vit_res_bias_ln_nols_noln");
    eng->fn_res_add_f16_doln       = gf("vit_res_add_f16_doln");
    eng->fn_res_add_f16_doln_split = gf("vit_res_add_f16_doln_split");
    eng->fn_res_add_f16_noln       = gf("vit_res_add_f16_noln");
    eng->fn_res_ls_doln      = gf("vit_res_bias_ln_ls_doln");
    eng->fn_res_ls_noln      = gf("vit_res_bias_ln_ls_noln");
    eng->fn_res_ls_w1_doln   = gf("vit_res_ls_w1_doln");
    eng->fn_res_ls_w1_noln   = gf("vit_res_ls_w1_noln");
    eng->fn_res_ls_f32_to_h16_doln    = gf("vit_res_ls_f32_to_h16_doln");
    eng->fn_res_ls_h16_doln           = gf("vit_res_ls_h16_doln");
    eng->fn_res_ls_h16_noln           = gf("vit_res_ls_h16_noln");
    eng->fn_res_ls_w1_f32_to_h16_doln = gf("vit_res_ls_w1_f32_to_h16_doln");
    eng->fn_res_ls_h16_w1_doln        = gf("vit_res_ls_h16_w1_doln");
    eng->fn_res_ls_h16_w1_noln        = gf("vit_res_ls_h16_w1_noln");
    eng->fn_res_ls_w1_768_f32_to_h16_doln = gf("vit_res_ls_w1_768_f32_to_h16_doln");
    eng->fn_res_ls_h16_w1_768_doln        = gf("vit_res_ls_h16_w1_768_doln");
    eng->fn_res_ls_h16_w1_768_noln        = gf("vit_res_ls_h16_w1_768_noln");
    eng->fn_dpt_tap_ln_h16            = gf("dpt_tap_ln_nocls_h16_to_f16");
    if (eng->wide_delta(0)) {
        eng->fn_res_ls_f32_doln = gf("vit_res_ls_f32_doln");
        eng->fn_res_ls_f32_noln = gf("vit_res_ls_f32_noln");
    }
    eng->fn_bias_act         = (eng->cfg.act_type == ACT_GELU_QUICK) ? gf("vit_bias_act_quick")
                             : (eng->cfg.act_type == ACT_GELU_TANH)  ? gf("vit_bias_act_tanh")
                                                                     : gf("vit_bias_act_exact");
    eng->fn_add_bias_f16     = gf("vit_add_bias_f16");
    eng->fn_cls_ln           = gf("vit_cls_ln_f32_to_f16");
    eng->fn_l2_norm          = gf("vit_l2_norm_f32");
    eng->fn_gather_cls       = gf("vit_gather_cls_f32");
    eng->fn_gather_cls_pair  = gf("vit_gather_cls_pair");
    eng->fn_cls_attn         = gf("vit_cls_attn_f16");
    eng->fn_f32_to_f16       = gf("vit_f32_to_f16");
    eng->fn_i64_to_i32       = gf("vit_i64_to_i32");
    eng->fn_text_rows        = gf("vit_text_rows");
    eng->fn_pair_logits      = gf("vit_pair_logits");
    eng->fn_siglip_map_attn  = gf("vit_siglip_map_attn_f16");
    eng->fn_dpt_tap_ln       = gf("dpt_tap_ln_nocls_f32_to_f16");
    eng->fn_dpt_unshuffle    = gf("dpt_pixel_unshuffle_bias_f16");
    eng->fn_dpt_im2col_s2    = gf("dpt_im2col_s2_f16");
    eng->fn_dpt_conv_plain   = gf("dpt_conv3x3_plain");
    eng->fn_dpt_conv_bias    = gf("dpt_conv3x3_bias");
    eng->fn_dpt_conv_bias_relu = gf("dpt_conv3x3_bias_relu");
    eng->fn_dpt_conv_pre     = gf("dpt_conv3x3_pre");
    eng->fn_dpt_conv_pre_r1  = gf("dpt_conv3x3_pre_r1");
    eng->fn_dpt_conv_pre_r2  = gf("dpt_conv3x3_pre_r2");
    eng->fn_dpt_bilinear     = gf("dpt_bilinear_ac_f16");
    eng->fn_dpt_bilinear_proj = gf("dpt_bilinear_proj1x1_mma_f16");
    eng->fn_dpt_head23       = gf("dpt_head_conv23_mma_f32");
    eng->fn_dpt_head3        = gf("dpt_head_conv3_f32");
    if (eng->wide_fc1(0)) {
        eng->fn_bias_act_f32 = gf(
            eng->cfg.act_type == ACT_GELU_TANH ? "vit_bias_act_tanh_f32" : "vit_bias_act_exact_f32");
        if (eng->split_mlp(0)) eng->fn_bias_act_f32_split = gf("vit_bias_act_tanh_f32_split");
        if (eng->wide_qkv(0)) eng->fn_add_bias_f32_to_f16 = gf("vit_add_bias_f32_to_f16");
        if (eng->split_norm(0)) {
            if (eng->cfg.has_layerscale) eng->fn_res_ls_doln_split = gf("vit_res_ls_f32_doln_split");
            else eng->fn_res_nols_doln_split = gf("vit_res_bias_ln_nols_doln_split");
        }
        bool split_ok = !eng->split_norm(0) || (eng->cfg.has_layerscale ? eng->fn_res_ls_doln_split : eng->fn_res_nols_doln_split) != nullptr;
        if (!eng->fn_bias_act_f32 || (eng->split_mlp(0) && !eng->fn_bias_act_f32_split) ||
            (eng->wide_qkv(0) && !eng->fn_add_bias_f32_to_f16) || !split_ok) {
            g_last_error = eng->ctx.last_error;
            delete eng;
            return nullptr;
        }
    }
    bool pose_head_ok = true;
    if (eng->cfg.head_type == HEAD_VITPOSE) {
        const TFViTConfig& pc = eng->cfg;
        eng->fn_pose_ln_relu = gf("vitpose_ln_relu_f32_to_f16");
        eng->fn_pose_taps    = gf("vitpose_tap_upsample_f32");
        pose_head_ok = eng->fn_pose_ln_relu && eng->fn_pose_taps &&
                       pc.pose_joints > 0 && pc.pose_rows >= 9 * pc.pose_joints && pc.pose_scale > 0;
        if (!pose_head_ok && eng->ctx.last_error.empty())
            eng->ctx.last_error = "Invalid ViTPose head geometry in .tfw.json";
    }

    if (!eng->fn_ln_inp_and_f16 || !eng->fn_res_ls_doln || !eng->fn_res_ls_noln || !eng->fn_res_ls_w1_doln || !eng->fn_res_ls_w1_noln ||
        !eng->fn_nchw_f16_patches_f32 || !eng->fn_nchw_patches_f16 || !eng->fn_nchw_f16_patches_f16 ||
        !eng->fn_gather_cls_pair || !eng->fn_cls_attn || !eng->fn_f32_to_f16 || !eng->fn_i64_to_i32 ||
        !eng->fn_text_rows || !eng->fn_pair_logits ||
        (eng->wide_delta(0) && (!eng->fn_res_ls_f32_doln || !eng->fn_res_ls_f32_noln)) ||
        (mma_attn && !eng->fn_flash_attn) || !eng->fn_dpt_head23 || !eng->fn_bias_act || !pose_head_ok) {
        g_last_error = eng->ctx.last_error;
        delete eng;
        return nullptr;
    }

    // Resolve weight offsets
    const TFViTConfig& c = eng->cfg;
    // Architecture-optional tensors are required exactly when the config enables them.
    auto off_if = [eng](int enabled, const char* k) { return enabled ? eng->off(k) : eng->off_opt(k); };
    eng->patch_w    = off_if(!c.is_text, "patch.w");
    eng->patch_b    = off_if(!c.is_text && c.has_patch_bias, "patch.b");
    eng->cls_token  = off_if(!c.is_text && c.has_cls_token, "cls_token");
    eng->reg_tokens = off_if(!c.is_text && c.num_register_tokens > 0, "reg_tokens");
    eng->tok_embed  = off_if(c.is_text, "tok_embed");
    eng->pos_embed  = off_if(c.is_text || c.has_pos_embed, "pos_embed");
    eng->pre_ln_w   = off_if(c.has_pre_ln, "pre_ln.w");
    eng->pre_ln_b   = off_if(c.has_pre_ln, "pre_ln.b");
    eng->post_ln_w  = off_if(c.has_post_ln, "post_ln.w");
    eng->post_ln_b  = off_if(c.has_post_ln, "post_ln.b");

    eng->layers.resize((size_t)c.num_layers);
    for (int i = 0; i < c.num_layers; ++i) {
        std::string lp = "L" + std::to_string(i) + ".";
        LayerOffs& lo = eng->layers[i];
        lo.ln1_w = eng->off(lp + "ln1.w"); lo.ln1_b = eng->off(lp + "ln1.b");
        lo.qkv_w = eng->off(lp + "qkv.w"); lo.qkv_b = eng->off(lp + "qkv.b");
        lo.out_w = eng->off(lp + "out.w"); lo.out_b = eng->off(lp + "out.b");
        lo.ls1   = c.has_layerscale ? eng->off(lp + "ls1") : eng->off_opt(lp + "ls1");
        lo.ln2_w = eng->off(lp + "ln2.w"); lo.ln2_b = eng->off(lp + "ln2.b");
        lo.fc1_w = eng->off(lp + "fc1.w"); lo.fc1_b = eng->off(lp + "fc1.b");
        lo.fc1_lost = eng->off_opt(lp + "fc1.lost");
        lo.fc2_w = eng->off(lp + "fc2.w"); lo.fc2_b = eng->off(lp + "fc2.b");
        lo.ls2   = c.has_layerscale ? eng->off(lp + "ls2") : eng->off_opt(lp + "ls2");
    }

    // The weights of the products that read their input in two parts.
    const CUfunction fn_parts = eng->split_norm(0) || eng->split_mlp(0) ? gf("vit_weights_in_parts") : nullptr;
    auto in_parts = [&](std::vector<void*>& to, uint64_t w, uint64_t lost, int rows, int cols) {
        const size_t bytes = (size_t)rows * cols * 2;
        to.push_back(nullptr);
        if (!fn_parts || !eng->weights.range_ok(w, bytes) || (lost && !eng->weights.range_ok(lost, bytes)) ||
            cudaMalloc(&to.back(), 2 * bytes) != cudaSuccess) return false;
        const void *from = eng->wptr(w), *rest = lost ? eng->wptr(lost) : nullptr;
        void* args[] = { &from, &rest, &to.back(), &rows, &cols };
        return tfcuda::launch_kernel(eng->ctx, fn_parts, 1024, 1, 1, 128, 1, 1, 0, args);
    };
    bool parts_made = true;
    for (int l = 0; l < c.num_layers && parts_made && eng->split_norm(l); ++l)
        parts_made = in_parts(eng->d_split_fc1_w, eng->layers[l].fc1_w, eng->layers[l].fc1_lost, c.mlp_dim, c.hidden_dim);
    for (int l = 0; l < c.num_layers && parts_made && eng->split_mlp(l); ++l)
        parts_made = in_parts(eng->d_split_fc2_w, eng->layers[l].fc2_w, 0, c.hidden_dim, c.mlp_dim);
    if (!parts_made) {
        g_last_error = "Failed to make the weights in two parts for the first blocks";
        tf_vit_destroy(eng);
        return nullptr;
    }

    if (!c.is_text && !c.patch_w_f32) {
        const size_t n = (size_t)c.hidden_dim * c.patch_k_pad;
        std::vector<__half> half(eng->weights.range_ok(eng->patch_w, n * 2) ? n : 0);
        std::vector<float> full(half.size());
        bool ok = n > 0 && half.size() == n &&
                  cudaMemcpy(half.data(), eng->wptr(eng->patch_w), n * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        for (size_t i = 0; ok && i < n; ++i) full[i] = __half2float(half[i]);
        ok = ok && cudaMalloc(&eng->d_patch_w, n * 4) == cudaSuccess &&
             tfcuda::upload(eng->ctx, eng->d_patch_w, full.data(), n * 4) == cudaSuccess;
        if (!ok) {
            g_last_error = "Failed to copy the patch weights to FP32";
            tf_vit_destroy(eng);
            return nullptr;
        }
    } else if (eng->f16_patch(false, true) && c.patch_w_f32) {
        const size_t n = (size_t)c.hidden_dim * c.patch_k_pad;
        eng->d_patch_w_f16 = eng->weights.range_ok(eng->patch_w, n * 4)
            ? tfcuda::half_copy(eng->ctx, eng->wptr(eng->patch_w), n)
            : nullptr;
        if (!eng->d_patch_w_f16) {
            g_last_error = "Failed to copy the patch weights to FP16";
            tf_vit_destroy(eng);
            return nullptr;
        }
    }

    if (c.head_type == HEAD_CLIP_PROJ && c.has_visual_proj) {
        eng->head_proj_w = eng->off("head.proj.w");
    } else if (c.head_type == HEAD_VIT_CLS) {
        eng->head_proj_w = eng->off("head.proj.w");
        eng->head_proj_b = off_if(c.has_head_bias, "head.proj.b");
    } else if (c.head_type == HEAD_TEXT_POOL) {
        eng->head_proj_w = off_if(c.has_visual_proj, "head.proj.w");
        eng->head_proj_b = off_if(c.has_visual_proj && c.has_head_bias, "head.proj.b");
    } else if (c.head_type == HEAD_VITPOSE) {
        eng->pose_tap_w = eng->off("head.tap.w");
        eng->pose_tap_b = eng->off("head.tap.b");
    } else if (c.head_type == HEAD_SIGLIP_MAP) {
        eng->head_q_probe = eng->off("head.q_probe");
        eng->head_kv_w    = eng->off("head.kv.w");  eng->head_kv_b  = eng->off("head.kv.b");
        eng->head_out_w   = eng->off("head.out.w"); eng->head_out_b = eng->off("head.out.b");
        eng->head_ln_w    = eng->off("head.ln.w");  eng->head_ln_b  = eng->off("head.ln.b");
        eng->head_fc1_w   = eng->off("head.fc1.w"); eng->head_fc1_b = eng->off("head.fc1.b");
        eng->head_fc2_w   = eng->off("head.fc2.w"); eng->head_fc2_b = eng->off("head.fc2.b");
    } else if (c.head_type == HEAD_DPT_DEPTH) {
        for (int s = 0; s < 4; ++s) {
            std::string rp = "dpt.reasm" + std::to_string(s) + ".";
            eng->dpt_reasm_proj_w[s] = eng->off(rp + "proj.w");
            eng->dpt_reasm_proj_b[s] = eng->off(rp + "proj.b");
            eng->dpt_neck_conv_w[s]  = eng->off("dpt.neck_conv" + std::to_string(s) + ".w");
        }
        eng->dpt_reasm0_res_w = eng->off("dpt.reasm0.resize.w");
        eng->dpt_reasm0_res_b = eng->off("dpt.reasm0.resize.b");
        eng->dpt_reasm1_res_w = eng->off("dpt.reasm1.resize.w");
        eng->dpt_reasm1_res_b = eng->off("dpt.reasm1.resize.b");
        eng->dpt_reasm3_res_w = eng->off("dpt.reasm3.resize.w");
        eng->dpt_reasm3_res_b = eng->off("dpt.reasm3.resize.b");
        for (int f = 0; f < 4; ++f) {
            std::string fp = "dpt.fuse" + std::to_string(f) + ".";
            FuseOffs& fo = eng->dpt_fuse[f];
            fo.r1_c1_w = eng->off(fp + "r1.c1.w"); fo.r1_c1_b = eng->off(fp + "r1.c1.b");
            fo.r1_c2_w = eng->off(fp + "r1.c2.w"); fo.r1_c2_b = eng->off(fp + "r1.c2.b");
            fo.r2_c1_w = eng->off(fp + "r2.c1.w"); fo.r2_c1_b = eng->off(fp + "r2.c1.b");
            fo.r2_c2_w = eng->off(fp + "r2.c2.w"); fo.r2_c2_b = eng->off(fp + "r2.c2.b");
            fo.proj_w  = eng->off(fp + "proj.w");  fo.proj_b  = eng->off(fp + "proj.b");
        }
        eng->dpt_head_c1_w = eng->off("dpt.head.conv1.w"); eng->dpt_head_c1_b = eng->off("dpt.head.conv1.b");
        eng->dpt_head_c2_w = eng->off("dpt.head.conv2.w"); eng->dpt_head_c2_b = eng->off("dpt.head.conv2.b");
        eng->dpt_head_c3_w = eng->off("dpt.head.conv3.w"); eng->dpt_head_c3_b = eng->off("dpt.head.conv3.b");
    }

    if (!eng->missing_key.empty()) {
        g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
        tf_vit_destroy(eng);
        return nullptr;
    }

    for (int l = 0; mma_attn && l < c.num_layers; ++l) {
        eng->d_qkv_b_f16.push_back(tfcuda::half_copy(eng->ctx, eng->wptr(eng->layers[l].qkv_b), 3 * c.hidden_dim));
        if (!eng->d_qkv_b_f16.back()) {
            g_last_error = "Failed to copy the QKV biases to FP16";
            tf_vit_destroy(eng);
            return nullptr;
        }
    }

    return (void*)eng;
}

void tf_vit_destroy(void* handle) {
    if (handle) delete static_cast<ViTCudaEngine*>(handle);
}

int tf_vit_get_info(
    void* handle,
    int* head_type, int* patch_size, int* default_h, int* default_w,
    int* hidden_dim, int* proj_dim, int* num_layers, int* num_heads)
{
    if (!handle) return -1;
    auto* e = static_cast<ViTCudaEngine*>(handle);
    if (head_type)  *head_type  = e->cfg.head_type;
    if (patch_size) *patch_size = e->cfg.patch_size;
    if (default_h)  *default_h  = e->cfg.default_img_h;
    if (default_w)  *default_w  = e->cfg.default_img_w;
    if (hidden_dim) *hidden_dim = e->cfg.hidden_dim;
    if (proj_dim)   *proj_dim   = ((e->cfg.head_type == HEAD_CLIP_PROJ && e->cfg.has_visual_proj) ||
                                   e->cfg.head_type == HEAD_VIT_CLS ||
                                   (e->cfg.head_type == HEAD_TEXT_POOL && e->cfg.has_visual_proj))
                                  ? e->cfg.proj_dim : e->cfg.hidden_dim;
    if (num_layers) *num_layers = e->cfg.num_layers;
    if (num_heads)  *num_heads  = e->cfg.num_heads;
    return 0;
}

int tf_vit_get_vram_mb(void* handle, double* out_used_mb) {
    if (!handle || !out_used_mb) return -1;
    TFCUDA_GUARD_CALL(static_cast<ViTCudaEngine*>(handle), g_last_error, -1)
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return -1;
    *out_used_mb = (double)(total_b - free_b) / (1024.0 * 1024.0);
    return 0;
}

int tf_vit_forward_f32(
    void* handle,
    const float* nchw_pixels,
    int B, int H, int W,
    int l2_normalize,
    int use_cuda_graph,
    float* out_primary,
    float* out_tokens,
    double* out_ms)
{
    if (!handle || !nchw_pixels) return -1;
    TFCUDA_GUARD_CALL(static_cast<ViTCudaEngine*>(handle), g_last_error, -1)
    return static_cast<ViTCudaEngine*>(handle)->forward(
        false, nchw_pixels, B, H, W, H, W, l2_normalize, use_cuda_graph, out_primary, out_tokens, out_ms);
}

int tf_vit_forward_rgb_u8(
    void* handle,
    const uint8_t* rgb_u8,
    int B, int H_in, int W_in, int H, int W,
    int l2_normalize,
    int use_cuda_graph,
    float* out_primary,
    float* out_tokens,
    double* out_ms)
{
    if (!handle || !rgb_u8) return -1;
    TFCUDA_GUARD_CALL(static_cast<ViTCudaEngine*>(handle), g_last_error, -1)
    return static_cast<ViTCudaEngine*>(handle)->forward(
        true, rgb_u8, B, H_in, W_in, H, W, l2_normalize, use_cuda_graph, out_primary, out_tokens, out_ms);
}

// Caller-provided CUDA tensors, ordered on the caller's stream: NCHW float32 pixels [B, 3, H, W] in, float32
// primary output [B, P] (and optionally tokens [B, S, D]) out. Device -> device copies around the same compute
// and CUDA graphs as tf_vit_forward_f32; returns once the work is enqueued (the caller's stream waits for it).
int tf_vit_forward_device_ex(
    void* handle, uintptr_t pixels, int B, int H, int W, int l2_normalize, int use_cuda_graph,
    int in_f16, int out_f16, uintptr_t out_primary, uintptr_t out_tokens, uintptr_t stream, double* out_ms)
{
    if (!handle || !pixels || !out_primary || B <= 0 || H <= 0 || W <= 0) {
        g_last_error = "Invalid vit device forward arguments";
        return -1;
    }
    auto* eng = static_cast<ViTCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    if (in_f16 && (eng->cfg.is_text || (!eng->f16_patch(false) && !eng->fn_nchw_f16_patches_f32))) {
        g_last_error = "FP16 pixel input is not supported for this vit model";
        return -1;
    }
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t cs = cudaStreamIsCapturing(caller, &capture);
    if (cs != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = cs == cudaSuccess ? "vit device forward cannot run during CUDA graph capture"
                                         : std::string("Cannot query CUDA stream capture state: ") + cudaGetErrorString(cs);
        return -1;
    }
    if (H % eng->cfg.patch_size || W % eng->cfg.patch_size) {
        g_last_error = "Invalid input dimensions (H and W must be multiples of patch_size)";
        return -1;
    }
    const int S = eng->cfg.has_cls_token + eng->cfg.num_register_tokens + eng->grid(H) * eng->grid(W);
    const size_t prim = eng->primary_per_image(H, W);
    const int device = eng->ctx.device_id;
    const void* in_ptr = nullptr;
    void* outp_ptr = nullptr;
    void* outt_ptr = nullptr;
    if (in_f16) {
        tfcuda::DeviceSpanT<uint16_t> s;
        if (!tfcuda::make_device_span_t(pixels, (size_t)B * 3 * H * W, stream, device, s, g_last_error)) return -1;
        in_ptr = s.data;
    } else {
        tfcuda::DeviceSpanT<float> s;
        if (!tfcuda::make_device_span_t(pixels, (size_t)B * 3 * H * W, stream, device, s, g_last_error)) return -1;
        in_ptr = s.data;
    }
    if (out_f16) {
        tfcuda::DeviceSpanT<uint16_t> sp, st;
        if (!tfcuda::make_device_span_t(out_primary, (size_t)B * prim, stream, device, sp, g_last_error) ||
            (out_tokens && eng->has_tokens() &&
             !tfcuda::make_device_span_t(out_tokens, (size_t)B * S * eng->cfg.hidden_dim, stream, device, st, g_last_error)))
            return -1;
        outp_ptr = sp.data;
        outt_ptr = out_tokens ? st.data : nullptr;
    } else {
        tfcuda::DeviceSpanT<float> sp, st;
        if (!tfcuda::make_device_span_t(out_primary, (size_t)B * prim, stream, device, sp, g_last_error) ||
            (out_tokens && eng->has_tokens() &&
             !tfcuda::make_device_span_t(out_tokens, (size_t)B * S * eng->cfg.hidden_dim, stream, device, st, g_last_error)))
            return -1;
        outp_ptr = sp.data;
        outt_ptr = out_tokens ? st.data : nullptr;
    }
    for (cudaEvent_t* ev : {&eng->ev_caller, &eng->ev_done}) {
        if (!*ev && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
            g_last_error = "cudaEventCreate failed";
            return -1;
        }
    }
    return eng->forward(false, in_ptr, B, H, W, H, W, l2_normalize, use_cuda_graph, outp_ptr,
                        outt_ptr, out_ms, true, caller, in_f16 != 0, out_f16 != 0);
}

int tf_vit_forward_device(
    void* handle, uintptr_t pixels, int B, int H, int W, int l2_normalize, int use_cuda_graph,
    uintptr_t out_primary, uintptr_t out_tokens, uintptr_t stream, double* out_ms)
{
    return tf_vit_forward_device_ex(
        handle, pixels, B, H, W, l2_normalize, use_cuda_graph, 0, 0, out_primary, out_tokens, stream, out_ms);
}

int tf_vit_forward_tokens_i32(
    void* handle,
    const int* input_ids,
    const int* pool_indices,
    int B, int S,
    int l2_normalize,
    int use_cuda_graph,
    float* out_primary,
    float* out_tokens,
    double* out_ms)
{
    if (!handle || !input_ids) return -1;
    TFCUDA_GUARD_CALL(static_cast<ViTCudaEngine*>(handle), g_last_error, -1)
    return static_cast<ViTCudaEngine*>(handle)->forward_tokens(
        input_ids, pool_indices, B, S, l2_normalize, use_cuda_graph, out_primary, out_tokens, out_ms);
}

int tf_vit_forward_tokens_device_ex(
    void* handle, uintptr_t input_ids, uintptr_t pool_indices, int B, int S, int l2_normalize, int use_cuda_graph,
    int flags, uintptr_t out_primary, uintptr_t out_tokens, uintptr_t stream, double* out_ms)
{
    if (!handle || !input_ids || !out_primary || B <= 0 || S <= 0) {
        g_last_error = "Invalid vit token device forward arguments";
        return -1;
    }
    auto* eng = static_cast<ViTCudaEngine*>(handle);
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const cudaError_t cs = cudaStreamIsCapturing(caller, &capture);
    if (cs != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = cs == cudaSuccess ? "vit token device forward cannot run during CUDA graph capture"
                                         : std::string("Cannot query CUDA stream capture state: ") + cudaGetErrorString(cs);
        return -1;
    }
    const bool out_f16 = (flags & 1) != 0;
    const bool ids_i64 = (flags & 2) != 0;
    const bool pool_i64 = (flags & 4) != 0;
    const size_t prim = eng->primary_per_image(0, 0);
    const int device = eng->ctx.device_id;
    const void* in_ids = nullptr;
    const void* in_pool = nullptr;
    void* outp = nullptr;
    void* outt = nullptr;
    if (ids_i64) {
        tfcuda::DeviceSpanT<int64_t> s;
        if (!tfcuda::make_device_span_t(input_ids, (size_t)B * S, stream, device, s, g_last_error)) return -1;
        in_ids = s.data;
    } else {
        tfcuda::DeviceSpanT<int> s;
        if (!tfcuda::make_device_span_t(input_ids, (size_t)B * S, stream, device, s, g_last_error)) return -1;
        in_ids = s.data;
    }
    if (pool_indices) {
        if (pool_i64) {
            tfcuda::DeviceSpanT<int64_t> s;
            if (!tfcuda::make_device_span_t(pool_indices, (size_t)B, stream, device, s, g_last_error)) return -1;
            in_pool = s.data;
        } else {
            tfcuda::DeviceSpanT<int> s;
            if (!tfcuda::make_device_span_t(pool_indices, (size_t)B, stream, device, s, g_last_error)) return -1;
            in_pool = s.data;
        }
    }
    if (out_f16) {
        tfcuda::DeviceSpanT<uint16_t> sp, st;
        if (!tfcuda::make_device_span_t(out_primary, (size_t)B * prim, stream, device, sp, g_last_error) ||
            (out_tokens && !tfcuda::make_device_span_t(out_tokens, (size_t)B * S * eng->cfg.hidden_dim, stream, device, st, g_last_error)))
            return -1;
        outp = sp.data;
        outt = out_tokens ? st.data : nullptr;
    } else {
        tfcuda::DeviceSpanT<float> sp, st;
        if (!tfcuda::make_device_span_t(out_primary, (size_t)B * prim, stream, device, sp, g_last_error) ||
            (out_tokens && !tfcuda::make_device_span_t(out_tokens, (size_t)B * S * eng->cfg.hidden_dim, stream, device, st, g_last_error)))
            return -1;
        outp = sp.data;
        outt = out_tokens ? st.data : nullptr;
    }
    for (cudaEvent_t* ev : {&eng->ev_caller, &eng->ev_done}) {
        if (!*ev && cudaEventCreateWithFlags(ev, cudaEventDisableTiming) != cudaSuccess) {
            g_last_error = "cudaEventCreate failed";
            return -1;
        }
    }
    return eng->forward_tokens(in_ids, in_pool, B, S, l2_normalize, use_cuda_graph,
                               outp, outt, out_ms, true, caller, out_f16, ids_i64, pool_i64);
}

int tf_vit_forward_tokens_device(
    void* handle, uintptr_t input_ids, uintptr_t pool_indices, int B, int S, int l2_normalize, int use_cuda_graph,
    uintptr_t out_primary, uintptr_t out_tokens, uintptr_t stream, double* out_ms)
{
    return tf_vit_forward_tokens_device_ex(
        handle, input_ids, pool_indices, B, S, l2_normalize, use_cuda_graph, 0,
        out_primary, out_tokens, stream, out_ms);
}

// Photos in host memory, resized, cropped and normalized into tensors of the caller, on the stream of the caller.
// Returns 0, 1 where the result might not have the bits of the host library, or -1.
int tf_vit_photos(void* handle, const tfphoto::Call* calls, int count) {
    auto* eng = static_cast<ViTCudaEngine*>(handle);
    if (!eng || !calls || count < 0) { g_last_error = "Invalid photo call"; return -1; }
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->photos.run(eng->ctx, calls, count, g_last_error);
}

// The people of some photos, and the peaks of heatmaps. Returns as tf_vit_photo does.
int tf_vit_people(void* handle, const tfphoto::People* calls, int count) {
    auto* eng = static_cast<ViTCudaEngine*>(handle);
    if (!eng || !calls) { g_last_error = "Invalid photo call"; return -1; }
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->photos.people(eng->ctx, calls, count, g_last_error);
}

int tf_vit_peaks(void* handle, const tfphoto::Peaks* call) {
    auto* eng = static_cast<ViTCudaEngine*>(handle);
    if (!eng || !call) { g_last_error = "Invalid heatmap call"; return -1; }
    TFCUDA_GUARD_CALL(eng, g_last_error, -1)
    return eng->photos.peaks(eng->ctx, *call, g_last_error);
}

// The same for a model of another engine: a context of its own and no network.
namespace {
struct PhotoCard {
    tfcuda::Context ctx;
    tfphoto::Photos photos;
    ~PhotoCard() { photos.destroy(); tfcuda::destroy_context(ctx); }
};
}  // namespace

void* tf_photo_create() {
    auto card = std::make_unique<PhotoCard>();
    if (!tfcuda::init_context(card->ctx, 0, 0)) { g_last_error = card->ctx.last_error; return nullptr; }
    return card.release();
}

int tf_photos_run(void* handle, const tfphoto::Call* calls, int count) {
    auto* card = static_cast<PhotoCard*>(handle);
    if (!card || !calls || count < 0) { g_last_error = "Invalid photo call"; return -1; }
    TFCUDA_GUARD_CALL(card, g_last_error, -1)
    return card->photos.run(card->ctx, calls, count, g_last_error);
}

// The class of every pixel from the scores of a segmentation model, on the stream of the caller. 0, or -1 on an error.
int tf_photo_classes(void* handle, const tfphoto::Scores* call) {
    auto* card = static_cast<PhotoCard*>(handle);
    if (!card || !call) { g_last_error = "Invalid photo call"; return -1; }
    TFCUDA_GUARD_CALL(card, g_last_error, -1)
    return card->photos.classes(card->ctx, *call, g_last_error);
}

// The masks of the classes that were found, in host memory. 0, or -1 on an error.
int tf_photo_masks(void* handle, const tfphoto::Masks* calls, int count) {
    auto* card = static_cast<PhotoCard*>(handle);
    if (!card || !calls || count < 0) { g_last_error = "Invalid photo call"; return -1; }
    TFCUDA_GUARD_CALL(card, g_last_error, -1)
    return card->photos.masks(calls, count, g_last_error);
}

// ``tolist()`` of an FP16 array. The caller holds the lock of the interpreter. nullptr with an exception of Python set.
void* tf_photo_list(const tfphoto::Interpreter* python, void* const* floats, const uint16_t* values, const int64_t* shape, int dims) {
    return tfphoto::list_of(*python, floats, values, shape, dims);
}

// The same numbers written into lists of that shape that exist already. 0: nothing was written, since the lists are others.
int tf_photo_write_lists(const tfphoto::Interpreter* python, void* const* floats, const uint16_t* values, const int64_t* shape, int dims, void* list) {
    return tfphoto::write_lists(*python, floats, values, shape, dims, list);
}

void tf_photo_destroy(void* handle) { delete static_cast<PhotoCard*>(handle); }

// Images, texts or both in one call. Two towers run at the same time on two streams, since neither fills the card with a
// small batch. Returns 0, 1 where the attention mask is not ones followed by zeros, or -1.
int tf_vit_run(void* vision, void* text, const TfViTRun* call) {
    if (!call || (!vision && !text)) { g_last_error = "Invalid vit call"; return -1; }
    const TfViTRun& c = *call;
    auto* v = static_cast<ViTCudaEngine*>(vision);
    auto* t = static_cast<ViTCudaEngine*>(text);
    std::unique_ptr<tfcuda::CallGuard> guards[2];
    for (int i = 0; i < 2; ++i) {
        ViTCudaEngine* eng = i ? t : v;
        if (!eng) continue;
        guards[i] = std::make_unique<tfcuda::CallGuard>(eng->ctx);
        if (!guards[i]->ok) { g_last_error = eng->ctx.last_error; return -1; }
    }
    ViTCudaEngine* first = v ? v : t;
    const cudaStream_t caller = reinterpret_cast<cudaStream_t>(c.stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(caller, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
        g_last_error = "a vit call cannot run during CUDA graph capture";
        return -1;
    }
    const bool f16 = c.flags & RUN_OUT_F16;
    const auto on_card = [&](uint64_t ptr, size_t count, size_t width, bool needed) {
        if (!ptr) { if (needed) g_last_error = "a tensor of a vit call is missing"; return !needed; }
        tfcuda::DeviceSpan s;
        return tfcuda::make_device_span(ptr, count * width, width, c.stream, first->ctx.device_id, s, g_last_error);
    };
    const size_t out = f16 ? 2 : 4;
    if (v) {
        const TFViTConfig& cfg = v->cfg;
        if (cfg.is_text || c.images <= 0 || c.height <= 0 || c.width <= 0 || c.height % cfg.patch_size || c.width % cfg.patch_size ||
            ((c.image_pooled || c.logits) && (cfg.head_type != HEAD_CLIP_PROJ || !cfg.has_visual_proj)) || (c.image_pooled && !c.image_tokens)) {
            g_last_error = "Invalid images of a vit call";
            return -1;
        }
        const size_t B = c.images, S = cfg.has_cls_token + cfg.num_register_tokens + (size_t)v->grid(c.height) * v->grid(c.width);
        const size_t in = (c.flags & RUN_PIXELS_F16) ? 2 : 4;
        if (!on_card(c.pixels, B * 3 * c.height * c.width, in, true) || !v->ensure_events() ||
            !on_card(c.image_features, B * v->primary_per_image(c.height, c.width), out, true) ||
            !on_card(c.image_pooled, B * cfg.hidden_dim, out, false) || !on_card(c.image_tokens, B * S * cfg.hidden_dim, out, false))
            return -1;
    }
    if (t) {
        const size_t B = c.texts, S = c.length, D = t->cfg.hidden_dim;
        if (c.texts <= 0 || c.length <= 0) { g_last_error = "Invalid texts of a vit call"; return -1; }
        if (!on_card(c.ids, B * S, (c.flags & RUN_IDS_I64) ? 8 : 4, true) || !on_card(c.mask, B * S, std::max(c.mask_bytes, 1), false) ||
            !on_card(c.text_features, B * t->primary_per_image(0, 0), out, true) || !on_card(c.text_pooled, B * D, out, false) ||
            !on_card(c.text_tokens, B * S * D, out, false) || !t->ensure_events())
            return -1;
    }
    const cudaStream_t side = v && t ? t->ctx.stream : caller;
    int text_last = 0;
    bool text_padded = false;
    if (t) {
        if (!t->order_after(side, caller) || !t->text_begin(c, side)) return -1;
        const int chk = t->text_check_facts(c, side, text_last, text_padded);
        if (chk != 0) return chk;
    }
    if (v) {
        double ms = 0.0;
        const int rc = v->run_forward(false, reinterpret_cast<const void*>(c.pixels), c.images, c.height, c.width, c.height, c.width,
                                      (c.flags & RUN_NORMALIZE) ? 1 : 0, (c.flags & RUN_GRAPH) ? 1 : 0,
                                      reinterpret_cast<void*>(c.image_features), reinterpret_cast<void*>(c.image_tokens), &ms, true, caller,
                                      c.flags & RUN_PIXELS_F16, f16, reinterpret_cast<void*>(c.image_pooled));
        if (rc != 0) return -1;
    }
    if (!t) return 0;
    const int rc = t->text_run(c, side, text_last, text_padded);
    if (!t->order_after(caller, side) || rc < 0) return -1;
    if (rc != 0) return rc;
    if (c.logits) {
        if (!v || !(c.flags & RUN_NORMALIZE) || v->cfg.proj_dim != t->cfg.proj_dim ||
            !on_card(c.logits, (size_t)c.texts * c.images, out, true) || !on_card(c.scale, 1, (c.flags & RUN_SCALE_F16) ? 2 : 4, true)) {
            if (g_last_error.empty()) g_last_error = "Logits need normalized images and texts of one width";
            return -1;
        }
        const void* scale = reinterpret_cast<const void*>(c.scale);
        void* logits = reinterpret_cast<void*>(c.logits);
        int texts = c.texts, images = c.images, D = v->cfg.proj_dim, scale_f16 = (c.flags & RUN_SCALE_F16) ? 1 : 0, out_f16 = f16 ? 1 : 0;
        void* args[] = { &t->d_out_primary, &v->d_out_primary, &scale, &logits, &texts, &images, &D, &scale_f16, &out_f16 };
        if (!v->launch_on(v->fn_pair_logits, (uint32_t)texts, 1, 1, 256, 1, 1, args, caller)) return -1;
        t->last_exec_stream = ViTCudaEngine::named(caller);  // the logits read the features of the text tower
    }
    return 0;
}

} // extern "C"
