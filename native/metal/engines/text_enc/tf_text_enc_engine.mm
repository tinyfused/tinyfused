// SPDX-License-Identifier: MIT
// tinyfused Unified Bare-Metal Apple Silicon Text Encoder & Reranker Engine (tf_text_enc_engine.mm)
// Zero PyTorch / MLX / CoreML / ONNX dependencies — Metal + MetalPerformanceShaders + Foundation only.

#import "tf_metal_core.h"
#include "tf_metal_query.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <limits>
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

#include "tf_packed_seq.h"
#define TF_WORDPIECE_API __attribute__((visibility("default")))
#include "tf_wordpiece.h"

namespace {

constexpr int POS_ABS   = 0;
constexpr int POS_MPNET = 1;
constexpr int POS_ROPE  = 2;

constexpr int POOL_CLS    = 0;
constexpr int POOL_MEAN   = 1;
constexpr int HEAD_RERANK = 2;
constexpr int HEAD_TOKEN = 3;
constexpr int POS_DISENTANGLED = 3;

constexpr int HEAD_STANDARD       = 0;
constexpr int HEAD_MODERNBERT_CLS = 1;
constexpr int HEAD_DENSE_PROJ     = 2;
constexpr int HEAD_LINEAR         = 3;
constexpr int HEAD_DEBERTA_CLS    = 4;

static bool online_attention(int dh, int pos_mode) {
    return pos_mode == POS_DISENTANGLED || dh < 32 || dh % 32 != 0;
}

struct EmbedParams   { int M, D, vocab_size, max_pos, type_vocab_size, pos_offset; float eps, emb_scale; int token_dropout; };
struct RopeParams    { int M, H, H_kv, Dh; float eps; };
struct AttnParams    { int B, H, H_kv, Dh; float scale; int half_window; float softcap; };
struct TeGemmParams { int M, N, K; float scale; };

struct ForwardStats {
    int commits = 0, waits = 0, simdgroup_gemms = 0;
    double stage_ms = 0, encode_ms = 0, gpu_ms = 0, wait_ms = 0, readback_ms = 0;
};

using ForwardClock = std::chrono::steady_clock;
static double elapsed_ms(ForwardClock::time_point since) {
    return std::chrono::duration<double, std::milli>(ForwardClock::now() - since).count();
}

struct PostLnParams  { int M, D; float eps, scale; int residual_added = 0; };
struct ActParams     { int M, F; };
struct PleGateParams { int M, L, ple_dim, layer_idx; };
struct PoolParams    { int B, D, l2_norm, num_labels; };
struct MbHeadParams  { int B, D, num_labels; float eps; };

struct MpsMmKey {
    int M, N, K, beta_int, is_f32;
    bool operator==(const MpsMmKey& o) const {
        return M == o.M && N == o.N && K == o.K && beta_int == o.beta_int && is_f32 == o.is_f32;
    }
};
struct MpsMmHash {
    size_t operator()(const MpsMmKey& k) const {
        return (((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^
                ((size_t)k.K * 97531u) ^ ((size_t)k.beta_int << 1) ^ (size_t)k.is_f32);
    }
};

struct AttnPsoKey {
    int dh;
    int has_window;
    bool operator==(const AttnPsoKey& o) const {
        return dh == o.dh && has_window == o.has_window;
    }
};
struct AttnPsoHash {
    size_t operator()(const AttnPsoKey& k) const {
        return ((size_t)k.dh << 1) ^ (size_t)k.has_window;
    }
};

struct TFTextEncConfig {
    int hidden_dim = 768;
    int num_layers = 12;
    int num_heads = 12;
    int n_kv_heads = 12;
    int head_dim = 64;
    int mlp_dim = 3072;
    float ln_eps = 1e-5f;
    int vocab_size = 30522;
    int max_pos = 512;
    int relative_span = 0;
    std::unordered_map<std::string, size_t> relative_tensor_bytes;
    int type_vocab_size = 2;
    int pos_offset = 0;
    int pos_mode = POS_ABS;
    int mask_token_id = -1;
    int is_gated = 0;
    int act_type = 0;
    int has_qkv_bias = 1;
    int centred = 0;  // the biases hold the constant part of the inputs of the products
    int has_o_bias = 1;
    int has_fc1_bias = 1;
    int has_fc2_bias = 1;
    int has_pos_emb = 1;
    int has_tt_emb = 1;
    int pool_mode = POOL_CLS;
    int default_l2_norm = 1;
    int num_labels = 0;
    int max_seq_len = 512;

    // Optional fields (unified Metal/CUDA .tfw.json contract)
    int is_prenorm = 0;
    int norm_type = 0;            // 0 = LayerNorm, 1 = RMSNorm
    int has_norm_bias = 1;        // 1 = LN bias present, 0 = weight-only LN or RMSNorm
    int rmsnorm_add_one = 0;      // 1 = (1 + w) * x / rms
    int emb_norm = 1;             // 1 = apply emb norm, 0 = skip
    int emb_dim = 0;              // != hidden_dim for ELECTRA / ALBERT factored embeddings
    int has_emb_proj = 0;         // 1 = project emb_dim -> hidden_dim
    float emb_scale = 1.0f;       // e.g. sqrt(512) for EmbeddingGemma-2 safetensors
    int layer0_skip_attn_norm = 0;// 1 = ModernBERT layer 0 identity attn_norm
    int has_final_norm = 0;       // 1 = ModernBERT / PLaMoBi / EmbeddingGemma-2
    int local_attn_window = 0;    // full window size; half_window = local_attn_window / 2
    int global_attn_every_n_layers = 0;
    int global_attn_offset = 0;
    int global_head_dim = 64;
    int global_n_kv_heads = 12;
    int qk_norm = 0;              // 1 = per-head QK RMSNorm before RoPE
    int qk_norm_per_head = 1;     // 1 = [H, Dh]/[H_kv, Dh] (default unified); 0 = shared [Dh]
    int v_norm = 0;               // 1 = unit-RMS norm on V (EmbeddingGemma-2)
    float attn_scale_override = 0.0f; // > 0 overrides 1/sqrt(Dh)
    float attn_logit_softcap = 0.0f;  // > 0 applies cap*tanh(s/cap)
    int post_attn_norm = 0;       // 1 = post-attention RMSNorm before residual add
    int post_ffn_norm = 0;        // 1 = post-FFN RMSNorm before residual add
    int has_ple = 0;              // 1 = EmbeddingGemma-2 Per-Layer Embeddings
    int ple_dim = 0;              // hidden_size_per_layer_input
    float ple_norm_eps = 1e-6f;   // RMSNorm eps for pre-scaled PLE projection
    int has_layer_scalar = 0;     // 1 = per-layer scalar multiplier
    int embed_dim = 0;            // > 0 = output linear projection dim after pooling
    int head_mode = HEAD_STANDARD;// 0=standard, 1=ModernBERT rerank, 2=dense proj
    int cls_pool_mode = POOL_CLS; // 0=CLS, 1=MEAN for ModernBERT reranker
    int cls_act_type = 0;         // activation in ModernBERT head.act
    int has_cls_dense_bias = 0;   // optional bias on ModernBERT head.dense

    // Per-layer schedules (filled from config arrays or scalar defaults)
    std::vector<int> layer_is_global;
    std::vector<int> layer_head_dim;
    std::vector<int> layer_kv_heads;
    std::vector<float> layer_scalars;
};

struct LayerOffs {
    NSUInteger qkv_w = 0, qkv_b = 0, relative_qk = 0;
    NSUInteger q_norm_w = 0, k_norm_w = 0;
    NSUInteger o_w = 0, o_b = 0;
    NSUInteger post_attn_norm_w = 0;
    NSUInteger ln1_w = 0, ln1_b = 0;
    NSUInteger fc1_w = 0, fc1_b = 0;
    NSUInteger fc2_w = 0, fc2_b = 0;
    NSUInteger post_ffn_norm_w = 0;
    NSUInteger ln2_w = 0, ln2_b = 0;
    NSUInteger ple_gate_w = 0, ple_proj_w = 0, ple_norm_w = 0;
    NSUInteger layer_scalar = 0;
};

struct ConstBinding {
    NSUInteger idx;
    bool is_bool;
    int iv;
    bool bv;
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

// Legacy manifests store integer offsets. Every DeBERTa tensor starts at a
// 256-byte boundary, so the successor offset bounds the payload and its padding.
static bool validate_relative_tensors(
    const char* path, const TFTextEncConfig& c,
    const std::unordered_map<std::string, NSUInteger>& offsets)
{
    if (c.pos_mode != POS_DISENTANGLED || c.num_layers == 0) return true;
    if (c.relative_span <= 0 || c.relative_span > 2048 || c.max_pos <= 0 || c.max_pos > 262144) {
        g_last_error = "Invalid DeBERTa relative tensor geometry";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length <= 0) {
        g_last_error = "Cannot read DeBERTa relative tensors";
        return false;
    }
    const size_t file_size = static_cast<size_t>(length);
    auto check_extent = [&](const std::string& name, size_t bytes) {
        if (!c.relative_tensor_bytes.empty()) {
            const auto declared = c.relative_tensor_bytes.find(name);
            if (declared == c.relative_tensor_bytes.end() || declared->second != bytes) {
                g_last_error = "Invalid DeBERTa relative tensor byte size: " + name;
                return false;
            }
        }
        const auto it = offsets.find(name);
        if (it == offsets.end() || it->second % 256 || it->second >= file_size ||
            bytes > file_size - it->second) {
            g_last_error = "Invalid DeBERTa relative tensor extent: " + name;
            return false;
        }
        size_t next = file_size;
        for (const auto& entry : offsets) {
            if (entry.first == name) continue;
            if (entry.second == it->second) next = it->second;
            else if (entry.second > it->second) next = std::min(next, size_t(entry.second));
        }
        const size_t alignment = next == file_size ? 16384 : 256;
        const size_t end = it->second + bytes;
        if (next != (end + alignment - 1) / alignment * alignment) {
            g_last_error = "Invalid DeBERTa relative tensor extent: " + name;
            return false;
        }
        return true;
    };
    const size_t buckets = size_t(2) * c.relative_span;
    const size_t lut_size = size_t(2) * c.max_pos - 1;
    const std::string lut = "disentangled_lut";
    if (!check_extent(lut, lut_size * sizeof(int32_t))) return false;
    for (int i = 0; i < c.num_layers; ++i) {
        const size_t head_dim = c.layer_head_dim[i];
        const size_t bytes = buckets * 2 * c.num_heads * head_dim * sizeof(uint16_t);
        if (!check_extent("l" + std::to_string(i) + ".relative_qk", bytes)) return false;
    }
    file.seekg(static_cast<std::streamoff>(offsets.at(lut)));
    std::vector<int32_t> entries(lut_size);
    if (!file.read(reinterpret_cast<char*>(entries.data()), lut_size * sizeof(int32_t))) {
        g_last_error = "Cannot read DeBERTa relative tensor: " + lut;
        return false;
    }
    for (int32_t bucket : entries) {
        if (bucket < 0 || size_t(bucket) >= buckets) {
            g_last_error = "Invalid DeBERTa relative bucket in " + lut;
            return false;
        }
    }
    return true;
}

static bool parse_tfw_json(
    const std::string& json_path,
    TFTextEncConfig& cfg,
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
        auto gi_arr = [&](NSString* k, int count, int def) -> std::vector<int> {
            std::vector<int> out((size_t)count, def);
            id v = c[k];
            if ([v isKindOfClass:[NSArray class]] && (int)[(NSArray*)v count] == count) {
                NSArray* arr = (NSArray*)v;
                for (int i = 0; i < count; ++i) {
                    if ([arr[(NSUInteger)i] isKindOfClass:[NSNumber class]]) {
                        out[(size_t)i] = [arr[(NSUInteger)i] intValue];
                    }
                }
            }
            return out;
        };

        auto gf_arr = [&](NSString* k, int count, float def) -> std::vector<float> {
            std::vector<float> out((size_t)count, def);
            id v = c[k];
            if ([v isKindOfClass:[NSArray class]] && (int)[(NSArray*)v count] == count) {
                NSArray* arr = (NSArray*)v;
                for (int i = 0; i < count; ++i) {
                    if ([arr[(NSUInteger)i] isKindOfClass:[NSNumber class]]) {
                        out[(size_t)i] = [arr[(NSUInteger)i] floatValue];
                    }
                }
            }
            return out;
        };

        cfg.hidden_dim      = gi(@"hidden_dim", 768);
        cfg.num_layers      = gi(@"num_layers", 12);
        cfg.num_heads       = gi(@"num_heads", 12);
        cfg.n_kv_heads      = gi(@"n_kv_heads", cfg.num_heads);
        cfg.head_dim        = gi(@"head_dim", cfg.hidden_dim / std::max(cfg.num_heads, 1));
        cfg.global_head_dim = gi(@"global_head_dim", cfg.head_dim);
        cfg.global_n_kv_heads = gi(@"global_n_kv_heads", cfg.n_kv_heads);
        cfg.mlp_dim         = gi(@"mlp_dim", cfg.hidden_dim * 4);
        cfg.ln_eps          = gf(@"ln_eps", 1e-5f);
        cfg.vocab_size      = gi(@"vocab_size", 30522);
        cfg.max_pos         = gi(@"max_pos", 512);
        cfg.relative_span  = gi(@"relative_span", 0);
        cfg.type_vocab_size = gi(@"type_vocab_size", 2);
        cfg.pos_offset      = gi(@"pos_offset", 0);
        cfg.pos_mode        = gi(@"pos_mode", POS_ABS);
        cfg.mask_token_id   = gi(@"mask_token_id", -1);
        cfg.is_gated        = gi(@"is_gated", 0);
        cfg.act_type        = gi(@"act_type", 0);
        cfg.has_qkv_bias    = gi(@"has_qkv_bias", 1);
        cfg.centred         = gi(@"centred", 0);
        cfg.has_o_bias      = gi(@"has_o_bias", 1);
        cfg.has_fc1_bias    = gi(@"has_fc1_bias", 1);
        cfg.has_fc2_bias    = gi(@"has_fc2_bias", 1);
        cfg.has_pos_emb     = gi(@"has_pos_emb", 1);
        cfg.has_tt_emb      = gi(@"has_tt_emb", 1);
        cfg.pool_mode       = gi(@"pool_mode", POOL_CLS);
        cfg.default_l2_norm = gi(@"default_l2_norm", 1);
        cfg.num_labels      = gi(@"num_labels", 0);
        cfg.max_seq_len     = gi(@"max_seq_len", 512);

        cfg.norm_type                  = gi(@"norm_type", 0);
        cfg.has_norm_bias              = gi(@"has_norm_bias", cfg.norm_type == 0 ? 1 : 0);
        cfg.rmsnorm_add_one            = gi(@"rmsnorm_add_one", 0);
        cfg.emb_norm                   = gi(@"emb_norm", 1);
        cfg.emb_dim                    = gi(@"emb_dim", cfg.hidden_dim);
        cfg.has_emb_proj               = gi(@"has_emb_proj", 0);
        cfg.emb_scale                  = gf(@"emb_scale", 1.0f);
        cfg.layer0_skip_attn_norm      = gi(@"layer0_skip_attn_norm", 0);
        cfg.has_final_norm             = gi(@"has_final_norm", 0);
        if (c[@"pre_norm"] != nil) {
            cfg.is_prenorm = gi(@"pre_norm", 0);
        } else if (c[@"is_prenorm"] != nil) {
            cfg.is_prenorm = gi(@"is_prenorm", 0);
        } else if (cfg.has_final_norm || cfg.layer0_skip_attn_norm || cfg.norm_type == 1) {
            cfg.is_prenorm = 1;
        }
        cfg.local_attn_window          = gi(@"local_attn_window", 0);
        cfg.global_attn_every_n_layers = gi(@"global_attn_every_n_layers", 0);
        cfg.global_attn_offset         = gi(@"global_attn_offset", 0);
        cfg.qk_norm                    = gi(@"qk_norm", 0);
        cfg.qk_norm_per_head           = gi(@"qk_norm_per_head", 1);
        cfg.v_norm                     = gi(@"v_norm", 0);
        cfg.attn_scale_override        = gf(@"attn_scale", gf(@"attn_scale_override", 0.0f));
        cfg.attn_logit_softcap         = gf(@"attn_logit_softcap", 0.0f);
        cfg.post_attn_norm             = gi(@"post_attn_norm", 0);
        cfg.post_ffn_norm              = gi(@"post_ffn_norm", 0);
        cfg.has_ple                    = gi(@"has_ple", 0);
        cfg.ple_dim                    = gi(@"ple_dim", cfg.hidden_dim);
        cfg.ple_norm_eps               = gf(@"ple_norm_eps", cfg.ln_eps);
        cfg.has_layer_scalar           = gi(@"has_layer_scalar", 0);
        cfg.head_mode                  = gi(@"head_mode", HEAD_STANDARD);
        cfg.cls_pool_mode              = gi(@"head_pool", gi(@"cls_pool_mode", POOL_CLS));
        cfg.cls_act_type               = gi(@"head_act_type", gi(@"cls_act_type", cfg.act_type));
        cfg.has_cls_dense_bias         = gi(@"has_cls_dense_bias", 0);
        int dense1_dim = gi(@"dense1_dim", 0);
        int out_dim_cfg = gi(@"output_dim", 0);
        int emb_dim_cfg = gi(@"embed_dim", 0);
        if (dense1_dim > 0) {
            cfg.embed_dim = dense1_dim;
        } else if (emb_dim_cfg > 0) {
            cfg.embed_dim = emb_dim_cfg;
        } else if (cfg.head_mode == HEAD_DENSE_PROJ && out_dim_cfg > 0) {
            cfg.embed_dim = out_dim_cfg;
        }

        if (cfg.num_layers <= 0) {
            err_out = "Invalid num_layers in manifest";
            return false;
        }
        if (c[@"layer_is_global"] && [c[@"layer_is_global"] isKindOfClass:[NSArray class]]) {
            cfg.layer_is_global = gi_arr(@"layer_is_global", cfg.num_layers, 1);
        } else {
            cfg.layer_is_global.resize((size_t)cfg.num_layers, 1);
            if (cfg.local_attn_window > 0 && cfg.global_attn_every_n_layers > 0) {
                for (int i = 0; i < cfg.num_layers; ++i) {
                    cfg.layer_is_global[(size_t)i] = (((i + cfg.global_attn_offset) % cfg.global_attn_every_n_layers) == 0) ? 1 : 0;
                }
            }
        }
        if (c[@"layer_head_dim"] && [c[@"layer_head_dim"] isKindOfClass:[NSArray class]]) {
            cfg.layer_head_dim = gi_arr(@"layer_head_dim", cfg.num_layers, cfg.head_dim);
        } else {
            cfg.layer_head_dim.resize((size_t)cfg.num_layers, cfg.head_dim);
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_head_dim[(size_t)i] = cfg.layer_is_global[(size_t)i] ? cfg.global_head_dim : cfg.head_dim;
            }
        }
        if (c[@"layer_kv_heads"] && [c[@"layer_kv_heads"] isKindOfClass:[NSArray class]]) {
            cfg.layer_kv_heads = gi_arr(@"layer_kv_heads", cfg.num_layers, cfg.n_kv_heads);
        } else {
            cfg.layer_kv_heads.resize((size_t)cfg.num_layers, cfg.n_kv_heads);
            for (int i = 0; i < cfg.num_layers; ++i) {
                cfg.layer_kv_heads[(size_t)i] = cfg.layer_is_global[(size_t)i] ? cfg.global_n_kv_heads : cfg.n_kv_heads;
            }
        }
        cfg.layer_scalars = gf_arr(@"layer_scalars", cfg.num_layers, 1.0f);

        NSDictionary* sizes = dict[@"relative_tensor_bytes"];
        if ([sizes isKindOfClass:[NSDictionary class]]) {
            for (NSString* key in sizes) {
                id value = sizes[key];
                if ([value isKindOfClass:[NSNumber class]])
                    cfg.relative_tensor_bytes.emplace([key UTF8String], [value unsignedLongLongValue]);
            }
        }
        for (NSString* key in t) {
            offsets[std::string([key UTF8String])] = (NSUInteger)[t[key] unsignedLongLongValue];
        }
        return true;
    }
}

static id<MTLComputePipelineState> make_te_pso(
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
    NSUInteger rb = (NSUInteger)cols * (dt == MPSDataTypeFloat32 ? sizeof(float) : sizeof(uint16_t));
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:(NSUInteger)rows
                                                                   columns:(NSUInteger)cols
                                                                  rowBytes:rb
                                                                  dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:d];
}

struct TextEncEngine {
    tfmetal::Context ctx;
    tfmetal::M4Gemm m4;

    ~TextEncEngine() { m4.destroy(); }
    tfmetal::MappedWeights weights;
    TFTextEncConfig cfg;
    std::unordered_map<std::string, NSUInteger> offsets;

    int max_q_dim = 0;
    int max_qkv_dim = 0;
    bool has_rope_local = false;

    // Static weight offsets
    NSUInteger word_emb = 0, pos_emb = 0, tt_emb = 0, emb_ln_w = 0, emb_ln_b = 0;
    NSUInteger emb_proj_w = 0, emb_proj_b = 0;
    MPSMatrix* m_emb_proj_w = nil;
    id<MTLComputePipelineState> pso_emb_proj_bias = nil;
    NSUInteger rel_pos_bias = 0, rel_bucket_lut = 0, disentangled_lut = 0;
    std::unordered_map<int, id<MTLComputePipelineState>> sg_gemm_pipelines;
    bool has_online_attn = false;
    // The product adds the bias of Q, K and V instead of the attention. Without the constant part of the inputs the bias holds most
    // of Q and V, and for a token that lacks this part the two cancel, so the sum has to come before FP16.
    bool qkv_bias_in_product = false;
    ForwardStats last_forward;
    id<MTLComputePipelineState> pso_online_attn = nil;
    NSUInteger rope_inv_freq = 0, rope_inv_freq_local = 0;
    NSUInteger final_norm_w = 0, final_norm_b = 0;
    NSUInteger ple_proj_w = 0, ple_proj_norm_w = 0;
    NSUInteger embed_proj_w = 0;
    NSUInteger cls_dense_w = 0, cls_dense_b = 0, cls_norm_w = 0, cls_norm_b = 0;
    NSUInteger cls_out_w = 0, cls_out_b = 0;
    std::vector<LayerOffs> layers;

    // The last layer computes only the rows that somebody reads, see run_forward_chunk.
    tfmetal::FewQueries few; // without the keys' and values' products, where the attention needs nothing but the texts' lengths
    bool has_few = false;
    id<MTLComputePipelineState> pso_take_rows = nil;

    // Pre-wrapped static weight MPSMatrix objects
    std::vector<MPSMatrix*> m_qkv_w, m_o_w, m_fc1_w, m_fc2_w;
    std::vector<MPSMatrix*> m_ple_gate_w, m_ple_proj_l_w;
    MPSMatrix* m_ple_proj_w = nil;
    MPSMatrix* m_embed_proj_w = nil;
    MPSMatrix* m_cls_dense_w = nil;

    std::unordered_map<MpsMmKey, MPSMatrixMultiplication*, MpsMmHash> mps_mm_cache;

    // Specialized PSOs (created once per loaded model!)
    id<MTLComputePipelineState> pso_embed_ln = nil;
    id<MTLComputePipelineState> pso_norm_to_f16 = nil;
    id<MTLComputePipelineState> pso_ple_norm = nil;
    id<MTLComputePipelineState> pso_qkv_rope = nil;
    id<MTLComputePipelineState> pso_qkv_qknorm_rope = nil;
    std::unordered_map<AttnPsoKey, id<MTLComputePipelineState>, AttnPsoHash> pso_attn_map;
    // Post-LN (legacy)
    id<MTLComputePipelineState> pso_post_ln_attn = nil;
    id<MTLComputePipelineState> pso_post_ln_ffn_mid = nil;
    id<MTLComputePipelineState> pso_post_ln_ffn_last = nil;
    // Pre-Norm (ModernBERT / PLaMoBi)
    id<MTLComputePipelineState> pso_norm_to_res = nil;        // final_norm in-place on b_res
    id<MTLComputePipelineState> pso_pre_res_attn = nil;       // res += delta (+o_b); xnorm = norm(res)
    id<MTLComputePipelineState> pso_pre_res_ffn_mid = nil;    // res += delta (+fc2_b); xnorm = norm(res)
    id<MTLComputePipelineState> pso_pre_res_ffn_last = nil;   // res += delta (+fc2_b); [final_norm -> res]
    // Post-sublayer RMSNorm + Residual + Next RMSNorm (EmbeddingGemma-2)
    id<MTLComputePipelineState> pso_post_sub_next = nil;      // res += norm(delta); xnorm = norm(res)
    id<MTLComputePipelineState> pso_post_sub_f16 = nil;       // res += norm(delta); xnorm = f16(res)
    id<MTLComputePipelineState> pso_post_ple_mid = nil;       // res = (res + norm(delta))*sc; xnorm = norm(res)
    id<MTLComputePipelineState> pso_post_ple_last = nil;      // res = (res + norm(delta))*sc; res = final_norm(res)
    // Activations & PLE
    id<MTLComputePipelineState> pso_bias_act = nil;
    id<MTLComputePipelineState> pso_gated_act = nil;
    id<MTLComputePipelineState> pso_ple_act_mul = nil;
    // Pooling / Heads
    id<MTLComputePipelineState> pso_pool_cls = nil;
    id<MTLComputePipelineState> pso_pool_mean = nil;
    id<MTLComputePipelineState> pso_l2_norm = nil;
    id<MTLComputePipelineState> pso_rerank_proj = nil;
    id<MTLComputePipelineState> pso_mb_rerank_proj = nil;

    // Reusable Shared I/O buffers
    size_t cap_tok_bytes = 0, cap_cu_bytes = 0, cap_kl_bytes = 0, cap_out_bytes = 0;
    id<MTLBuffer> b_input_ids = nil;
    id<MTLBuffer> b_tok_pos = nil;
    id<MTLBuffer> b_tok_tt = nil;
    id<MTLBuffer> b_online_tiles = nil;
    id<MTLBuffer> b_cu_seqlens = nil;
    id<MTLBuffer> b_k_lens = nil;
    id<MTLBuffer> b_out_shared = nil;
    size_t cap_read_bytes = 0;
    id<MTLBuffer> b_read = nil;      // for each row that is read: its number; its place among them; first row and length of its text

    // Reusable Private GPU scratch buffers
    int cap_M = 0, cap_B = 0;
    id<MTLBuffer> b_res = nil;       // Private fp32 [M, D]
    id<MTLBuffer> b_read_res = nil;  // Private fp32 [rows that are read, D]
    id<MTLBuffer> b_xnorm = nil;     // Private fp16 [M, D]
    id<MTLBuffer> b_qkv = nil;       // Private fp16 [M, max_qkv_dim]
    id<MTLBuffer> b_attn = nil;      // Private fp16 [M, max_q_dim]
    id<MTLBuffer> b_delta = nil;     // Private fp16 [M, D]
    id<MTLBuffer> b_mlp = nil;       // Private fp16 [M, mlp_dim]
    id<MTLBuffer> b_mlp2 = nil;      // Private fp16 [M, 2*mlp_dim] (if is_gated)
    id<MTLBuffer> b_ple_all = nil;   // Private fp16 [M * L, ple_dim] (if has_ple)
    id<MTLBuffer> b_ple_tmp = nil;   // Private fp16 [M, ple_dim] (if has_ple)
    id<MTLBuffer> b_pool_f32 = nil;  // Private fp32 [B, D] (if embed_dim > 0)
    id<MTLBuffer> b_cls_f32 = nil;   // Private fp32 [B, D] (if HEAD_RERANK)
    id<MTLBuffer> b_dense_f32 = nil; // Private fp32 [B, D] (if HEAD_RERANK)

    // Required tensor: a missing key is recorded and fails init (never silent offset 0).
    mutable std::string missing_key;
    NSUInteger off(const std::string& k) const { return (NSUInteger)tfmetal::tfw_require(offsets, k, missing_key); }
    NSUInteger off_opt(const std::string& k) const { return (NSUInteger)tfmetal::tfw_optional(offsets, k); }

    MPSMatrix* wrap_w(NSUInteger offset, int rows, int cols, MPSDataType dt = MPSDataTypeFloat16) {
        return wrap_mps_buf(weights.buf, offset, rows, cols, dt);
    }

    int output_dim() const {
        if (cfg.pool_mode >= HEAD_RERANK) return cfg.num_labels;
        return (cfg.embed_dim > 0) ? cfg.embed_dim : cfg.hidden_dim;
    }

    bool ensure_shared(id<MTLBuffer> __strong & buf, size_t& cap, size_t bytes) {
        size_t need = std::max<size_t>(bytes, 4096);
        if (need > cap) {
            id<MTLBuffer> next = [ctx.device newBufferWithLength:need options:MTLResourceStorageModeShared];
            if (!next) return false;
            buf = next;
            cap = need;
        }
        return true;
    }

    bool ensure_tok_bufs(int M, int B) {
        size_t tbytes = std::max<size_t>((size_t)M * sizeof(int32_t), 4096);
        if (tbytes > cap_tok_bytes) {
            b_input_ids = [ctx.device newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
            b_tok_pos   = [ctx.device newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
            b_tok_tt    = [ctx.device newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
            if (has_online_attn)
                b_online_tiles = [ctx.device newBufferWithLength:tbytes options:MTLResourceStorageModeShared];
            cap_tok_bytes = 0;
            if (!b_input_ids || !b_tok_pos || !b_tok_tt || (has_online_attn && !b_online_tiles)) return false;
            cap_tok_bytes = tbytes;
        }
        return ensure_shared(b_cu_seqlens, cap_cu_bytes, (size_t(B) + 1) * sizeof(int32_t)) &&
               ensure_shared(b_k_lens, cap_kl_bytes, size_t(B) * sizeof(int32_t));
    }

    bool ensure_workspace(int M, int B) {
        if (M <= cap_M && B <= cap_B) return true;
        int nM = std::max(M, cap_M);
        int nB = std::max(B, cap_B);
        int D = cfg.hidden_dim;
        int F = cfg.mlp_dim;

        b_res   = [ctx.device newBufferWithLength:(size_t)nM * (size_t)D * 4 options:MTLResourceStorageModePrivate];
        b_xnorm = [ctx.device newBufferWithLength:(size_t)nM * (size_t)D * 2 options:MTLResourceStorageModePrivate];
        b_qkv   = [ctx.device newBufferWithLength:(size_t)nM * (size_t)max_qkv_dim * 2 options:MTLResourceStorageModePrivate];
        b_attn  = [ctx.device newBufferWithLength:(size_t)nM * (size_t)max_q_dim * 2 options:MTLResourceStorageModePrivate];
        b_delta = [ctx.device newBufferWithLength:(size_t)nM * (size_t)D * 2 options:MTLResourceStorageModePrivate];
        b_mlp   = [ctx.device newBufferWithLength:(size_t)nM * (size_t)F * 2 options:MTLResourceStorageModePrivate];
        if (cfg.is_gated) {
            b_mlp2 = [ctx.device newBufferWithLength:(size_t)nM * (size_t)(2 * F) * 2 options:MTLResourceStorageModePrivate];
        }
        if (cfg.has_ple) {
            b_ple_all = [ctx.device newBufferWithLength:(size_t)nM * (size_t)cfg.num_layers * (size_t)cfg.ple_dim * 2 options:MTLResourceStorageModePrivate];
            b_ple_tmp = [ctx.device newBufferWithLength:(size_t)nM * (size_t)cfg.ple_dim * 2 options:MTLResourceStorageModePrivate];
        }
        if (cfg.embed_dim > 0) {
            b_pool_f32 = [ctx.device newBufferWithLength:(size_t)nB * (size_t)D * 4 options:MTLResourceStorageModePrivate];
        }
        if (cfg.pool_mode == HEAD_RERANK)
            b_cls_f32 = [ctx.device newBufferWithLength:size_t(nB) * D * 4 options:MTLResourceStorageModePrivate];
        if (cfg.pool_mode >= HEAD_RERANK && cfg.head_mode != HEAD_LINEAR) {
            const int rows = cfg.pool_mode == HEAD_TOKEN ? nM : nB;
            b_dense_f32 = [ctx.device newBufferWithLength:size_t(rows) * D * 4 options:MTLResourceStorageModePrivate];
        }
        cap_M = cap_B = 0;
        if (!b_res || !b_xnorm || !b_qkv || !b_attn || !b_delta || !b_mlp ||
            (cfg.is_gated && !b_mlp2) || (cfg.has_ple && (!b_ple_all || !b_ple_tmp)) ||
            (cfg.embed_dim > 0 && !b_pool_f32) || (cfg.pool_mode == HEAD_RERANK && !b_cls_f32) ||
            (cfg.pool_mode >= HEAD_RERANK && cfg.head_mode != HEAD_LINEAR && !b_dense_f32)) return false;
        cap_M = nM; cap_B = nB;
        return true;
    }

    size_t output_bytes(int M, int B, bool return_hidden = false) const {
        if (return_hidden) return size_t(M) * cfg.hidden_dim * sizeof(float);
        return size_t(cfg.pool_mode == HEAD_TOKEN ? M : B) * output_dim() * sizeof(float);
    }

    bool reserve(int M, int B, bool return_hidden = false) {
        if (ensure_tok_bufs(M, B) && ensure_workspace(M, B) &&
            ensure_shared(b_out_shared, cap_out_bytes, output_bytes(M, B, return_hidden))) return true;
        g_last_error = "Failed to reserve Metal text encoder buffers";
        return false;
    }

    // Whether the pooling or the head takes the first token of each text and no other.
    bool reads_first() const {
        if (cfg.pool_mode == POOL_CLS || cfg.pool_mode == POOL_MEAN) return cfg.pool_mode == POOL_CLS;
        if (cfg.head_mode == HEAD_MODERNBERT_CLS) return cfg.pool_mode == HEAD_RERANK && cfg.cls_pool_mode != POOL_MEAN;
        return cfg.head_mode != HEAD_LINEAR;
    }

    // Room in b_read for R rows, whose three parts lie this far apart.
    static NSUInteger read_part(int R) { return ((NSUInteger)R * 4 + 15) & ~(NSUInteger)15; }
    bool reserve_read(int R) {
        const NSUInteger bytes = (NSUInteger)R * cfg.hidden_dim * 4;
        if (b_read_res.length < bytes) b_read_res = [ctx.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        return b_read_res && ensure_shared(b_read, cap_read_bytes, 4 * read_part(R));
    }

    struct SgTile { int rows, cols, threads; NSString* name; };
    const SgTile sg_tiles[3] = {
        {16, 32, 64, @"gemm_sg_f16_16x32"}, {32, 32, 128, @"gemm_sg_f16_32x32"}, {32, 64, 128, @"gemm_sg_f16_32x64"},
    };

    id<MTLComputePipelineState> sg_gemm_pipeline(int tile, tfmetal::M4Epi epi, bool bias) {
        auto& pipeline = sg_gemm_pipelines[16 * epi + 2 * tile + bias];
        if (!pipeline) pipeline = make_te_pso(ctx, sg_tiles[tile].name, {{0, false, epi, false}, {1, true, 0, bias}});
        return pipeline;
    }

    bool encode_sg_gemm(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x, NSUInteger x_offset, MPSMatrix* w,
                        id<MTLBuffer> out, NSUInteger out_offset, int M, int N, int K,
                        tfmetal::M4Epi epi, bool bias, NSUInteger bias_offset) {
        const int tile_index = M <= 16 ? 0 : N <= 32 ? 1 : 2;
        const auto& tile = sg_tiles[tile_index];
        id<MTLComputePipelineState> pipeline = sg_gemm_pipeline(tile_index, epi, bias);
        if (!pipeline) return false;
        ++last_forward.simdgroup_gemms;

        const TeGemmParams params{M, N, K, 1.0f};
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:x offset:x_offset atIndex:0];
        [enc setBuffer:w.data offset:w.offset atIndex:1];
        [enc setBuffer:weights.buf offset:bias_offset atIndex:2];
        [enc setBuffer:out offset:out_offset atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + tile.cols - 1) / tile.cols,
                                             (M + tile.rows - 1) / tile.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(tile.threads, 1, 1)];
        return true;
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
        int dt_bits = ((dtA == MPSDataTypeFloat32) ? 1 : 0) | ((dtC == MPSDataTypeFloat32) ? 2 : 0);
        MpsMmKey key { M, N, K, (beta > 0.5) ? 1 : 0, dt_bits };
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

    int run_forward(
        const int32_t* input_ids,
        const int32_t* token_type_ids,
        const int32_t* cu_seqlens,
        int B,
        int l2_normalize,
        int layers_per_commit,
        float* out_f32,
        double* out_ms_total,
        const int32_t* positions = nullptr,
        bool return_hidden = false,
        const int32_t* k_lens = nullptr,
        const int32_t* rows = nullptr, int R = 0)
    {
        const auto t_outer = ForwardClock::now();
        last_forward = {};
        if (B <= 0 || !input_ids || !cu_seqlens || !out_f32) {
            g_last_error = "Invalid arguments to tf_te_forward_packed";
            return -1;
        }
        if (!tfcommon::check_cu_seqlens(cu_seqlens, B, cfg.max_seq_len, g_last_error)) {
            return -1;
        }
        if (k_lens) {
            for (int b = 0; b < B; ++b) {
                int slen = cu_seqlens[b + 1] - cu_seqlens[b];
                if (k_lens[b] < 1 || k_lens[b] > slen) {
                    g_last_error = "Invalid k_lens entry";
                    return -1;
                }
            }
        }
        if (positions) {
            const int limit = cfg.pos_mode == POS_DISENTANGLED
                ? std::min(cfg.max_seq_len, cfg.max_pos) : cfg.max_seq_len;
            for (int b = 0; b < B; ++b) {
                int prev = -1;
                for (int t = cu_seqlens[b]; t < cu_seqlens[b + 1]; ++t) {
                    if (positions[t] <= prev || positions[t] >= limit) {
                        g_last_error = "Expected increasing packed positions within the sequence limit";
                        return -1;
                    }
                    prev = positions[t];
                }
            }
        }
        for (int r = 0; r < R; ++r) {
            if (rows[r] < (r ? rows[r - 1] : -1) + 1 || rows[r] >= cu_seqlens[B]) {
                g_last_error = "Expected increasing row numbers within the packed tokens";
                return -1;
            }
        }
        if (!return_hidden && reads_first()) {
            for (int b = 0; b < B; ++b) {
                if (cu_seqlens[b] == cu_seqlens[b + 1]) {
                    g_last_error = "Packed input contains an empty CLS segment";
                    return -1;
                }
            }
        }
        if (has_online_attn && (B > 65536 || cfg.max_seq_len > 262144)) {
            g_last_error = "Packed attention worklist exceeds its index range";
            return -1;
        }
        int total_M = cu_seqlens[B];

        // Interactive 60 Hz UI guardrail (lpc == -2):
        // Automatically micro-batch large batches so every GPU slice stays <= ~2 ms!
        if (layers_per_commit == -2 && B > 1) {
            int max_tokens_per_chunk = std::max(64, (int)(260000 / std::max(cfg.hidden_dim, 1)));
            int out_stride = return_hidden ? cfg.hidden_dim : output_dim();
            if (total_M > max_tokens_per_chunk) {
                int b0 = 0;
                std::vector<int32_t> sub_cu, sub_rows;
                while (b0 < B) {
                    int b1 = b0 + 1;
                    int tok_start = cu_seqlens[b0];
                    while (b1 < B && (cu_seqlens[b1 + 1] - tok_start) <= max_tokens_per_chunk) {
                        b1++;
                    }
                    int sub_B = b1 - b0;
                    sub_cu.resize((size_t)sub_B + 1);
                    for (int i = 0; i <= sub_B; ++i) {
                        sub_cu[(size_t)i] = cu_seqlens[b0 + i] - tok_start;
                    }
                    const int32_t* sub_ids = input_ids + tok_start;
                    const int32_t* sub_tt  = token_type_ids ? (token_type_ids + tok_start) : nullptr;
                    size_t before = size_t((return_hidden || cfg.pool_mode == HEAD_TOKEN) ? tok_start : b0);
                    sub_rows.clear();
                    if (rows) {
                        before = size_t(std::lower_bound(rows, rows + R, tok_start) - rows);
                        for (size_t r = before; r < size_t(R) && rows[r] < cu_seqlens[b1]; ++r) sub_rows.push_back(rows[r] - tok_start);
                        if (sub_rows.empty()) { b0 = b1; continue; }
                    }
                    float* sub_out = out_f32 + before * out_stride;
                    int rc = run_forward_chunk(sub_ids, sub_tt, sub_cu.data(), sub_B,
                                               l2_normalize, layers_per_commit, sub_out,
                                               positions ? positions + tok_start : nullptr,
                                               return_hidden,
                                               k_lens ? k_lens + b0 : nullptr,
                                               rows ? sub_rows.data() : nullptr, (int)sub_rows.size());
                    if (rc != 0) return rc;
                    b0 = b1;
                }
                if (out_ms_total) {
                    *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
                }
                return 0;
            }
        }

        int rc = run_forward_chunk(input_ids, token_type_ids, cu_seqlens, B,
                                   l2_normalize, layers_per_commit, out_f32, positions,
                                   return_hidden, k_lens, rows, R);
        if (rc == 0 && out_ms_total) {
            *out_ms_total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_outer).count();
        }
        return rc;
    }

    int run_forward_chunk(
        const int32_t* input_ids,
        const int32_t* token_type_ids,
        const int32_t* cu_seqlens,
        int B,
        int l2_normalize,
        int layers_per_commit,
        float* out_f32,
        const int32_t* positions,
        bool return_hidden = false,
        const int32_t* k_lens = nullptr,
        const int32_t* rows = nullptr, int R = 0) // the hidden states of these tokens only
    {
        @autoreleasepool {
            const auto stage_start = ForwardClock::now();
            int M = cu_seqlens[B];
            int D = cfg.hidden_dim;
            int F = cfg.mlp_dim;
            int H = cfg.num_heads;

            if (!reserve(M, B, return_hidden)) return -1;

            // Most heads read the first token of each text, a search for a masked word the tokens of the masks. The last layer then
            // needs the queries, the feed-forward part and the norms of these rows alone.
            const bool firsts = !return_hidden && reads_first();
            const int read = rows ? R : firsts ? B : M;
            const bool shorten = read < M && !cfg.has_ple && D % 8 == 0 && reserve_read(read);
            const size_t out_bytes = output_bytes(rows && shorten ? R : M, B, return_hidden);

            std::memcpy([b_input_ids contents], input_ids, (size_t)M * sizeof(int32_t));
            std::memcpy([b_cu_seqlens contents], cu_seqlens, (size_t)(B + 1) * sizeof(int32_t));
            if (token_type_ids) {
                std::memcpy([b_tok_tt contents], token_type_ids, (size_t)M * sizeof(int32_t));
            } else {
                std::memset([b_tok_tt contents], 0, (size_t)M * sizeof(int32_t));
            }

            int32_t* pos_dst = (int32_t*)[b_tok_pos contents];
            int32_t* kl_dst  = (int32_t*)[b_k_lens contents];
            float* scales = static_cast<float*>([b_tok_tt contents]);
            auto* online_tiles = static_cast<uint32_t*>([b_online_tiles contents]);
            int tile_count = 0;
            int max_seq = 0, max_keys = 0;
            for (int b = 0; b < B; ++b) {
                int s0 = cu_seqlens[b];
                int s1 = cu_seqlens[b + 1];
                int slen = s1 - s0;
                kl_dst[b] = k_lens ? k_lens[b] : slen;
                if (slen > max_seq) max_seq = slen;
                max_keys = std::max(max_keys, int(kl_dst[b]));
                for (int p = 0; p < slen; ++p) {
                    pos_dst[s0 + p] = positions ? positions[s0 + p]
                                                : ((k_lens && cfg.pos_offset > 0 && p >= k_lens[b]) ? -1 : p);
                }
                if (cfg.mask_token_id >= 0) {
                    const auto unmasked = std::count_if(input_ids + s0, input_ids + s1,
                        [&](int id) { return id != cfg.mask_token_id; });
                    const float scale = unmasked > 0 ? 0.88f * slen / unmasked
                                                     : std::numeric_limits<float>::quiet_NaN();
                    for (int t = s0; t < s1; ++t)
                        scales[t] = unmasked && input_ids[t] == cfg.mask_token_id ? 0.0f : scale;
                }
                if (online_tiles && slen > 0) online_tiles[tile_count++] = uint32_t(b) << 16; // the first ones first
            }
            if (online_tiles)
                for (int b = 0; b < B; ++b)
                    for (int tile = 1; tile < (cu_seqlens[b + 1] - cu_seqlens[b] + 3) / 4; ++tile)
                        online_tiles[tile_count++] = (uint32_t(b) << 16) | uint32_t(tile);
            const NSUInteger own = read_part(read), keys = 2 * own; // in b_read
            if (shorten) {
                char* to = static_cast<char*>([b_read contents]);
                int32_t *row = reinterpret_cast<int32_t*>(to), *place = reinterpret_cast<int32_t*>(to + own), *seen = reinterpret_cast<int32_t*>(to + keys);
                for (int r = 0, b = 0; r < read; ++r) {
                    row[r] = rows ? rows[r] : cu_seqlens[r];
                    place[r] = r;
                    while (row[r] >= cu_seqlens[b + 1]) ++b;
                    seen[2 * r] = cu_seqlens[b];
                    seen[2 * r + 1] = kl_dst[b];
                }
            }

            last_forward.stage_ms += elapsed_ms(stage_start);
            const auto encode_start = ForwardClock::now();
            const auto previous_wait = last_forward.wait_ms;
            bool split_half = (layers_per_commit == -2);
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            // Keep serial compute dispatches in one encoder until a blit, fallback, or commit.
            id<MTLComputeCommandEncoder> compute = nil;
            auto begin_compute = [&]() {
                if (!compute) compute = [cb computeCommandEncoder];
                return compute;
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
                if (m4.ready && m4.encode(begin_compute(), x, x_off, w.data, w.offset,
                                         weights.buf, b_off, has_bias, out, out_off,
                                         m, n, k, epi, 1.0f, false, false)) return true;
                return encode_sg_gemm(begin_compute(), x, x_off, w, out, out_off,
                                      m, n, k, epi, has_bias, b_off);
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
            id<MTLCommandBuffer> prev_cb = nil;
            std::vector<id<MTLCommandBuffer>> sent_cbs;
            auto wait_for = [&](id<MTLCommandBuffer> buffer) {
                const auto start = ForwardClock::now();
                tfmetal::wait_until_done(buffer);
                ++last_forward.waits;
                last_forward.wait_ms += elapsed_ms(start);
            };
            auto commit = [&]() {
                close_compute();
                [cb commit];
                ++last_forward.commits;
            };
            auto flush_cb = [&]() {
                if (split_half && prev_cb) {
                    wait_for(prev_cb);
                    prev_cb = nil;
                }
                sent_cbs.push_back(cb);
                commit();
                if (split_half) prev_cb = cb;
                cb = [ctx.queue commandBuffer];
            };

            NSUInteger ln_tpg = (D >= 1024) ? 256 : ((D >= 512) ? 128 : 64);

            // -----------------------------------------------------------------
            // Stage 1: Unpadded Embedding Lookup (+ Optional Scale + Optional Norm + Optional emb_proj)
            // -----------------------------------------------------------------
            {
                int E = cfg.has_emb_proj ? cfg.emb_dim : D;
                NSUInteger emb_tpg = (E >= 1024) ? 256 : ((E >= 512) ? 128 : 64);
                id<MTLComputeCommandEncoder> enc = begin_compute();
                EmbedParams ep { M, E, cfg.vocab_size, cfg.max_pos, cfg.type_vocab_size, cfg.pos_offset, cfg.ln_eps, cfg.emb_scale, cfg.mask_token_id >= 0 };
                [enc setComputePipelineState:pso_embed_ln];
                [enc setBuffer:b_input_ids offset:0 atIndex:0];
                [enc setBuffer:b_tok_pos offset:0 atIndex:1];
                [enc setBuffer:b_tok_tt offset:0 atIndex:2];
                [enc setBuffer:weights.buf offset:word_emb atIndex:3];
                [enc setBuffer:weights.buf offset:(cfg.has_pos_emb ? pos_emb : 0) atIndex:4];
                [enc setBuffer:weights.buf offset:(cfg.has_tt_emb ? tt_emb : 0) atIndex:5];
                [enc setBuffer:weights.buf offset:(cfg.emb_norm ? emb_ln_w : 0) atIndex:6];
                [enc setBuffer:weights.buf offset:((cfg.emb_norm && cfg.has_norm_bias) ? emb_ln_b : 0) atIndex:7];
                [enc setBuffer:b_res offset:0 atIndex:8];
                [enc setBuffer:b_xnorm offset:0 atIndex:9];
                [enc setBytes:&ep length:sizeof(ep) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(emb_tpg, 1, 1)];
                if (cfg.has_emb_proj) {
                    gemm(b_xnorm, 0, M, E, MPSDataTypeFloat16,
                         m_emb_proj_w, D,
                         b_res, 0, MPSDataTypeFloat32, 1.0, 0.0);
                    id<MTLComputeCommandEncoder> enc2 = begin_compute();
                    int md[2] = { M, D };
                    [enc2 setComputePipelineState:pso_emb_proj_bias];
                    [enc2 setBuffer:b_res offset:0 atIndex:0];
                    [enc2 setBuffer:weights.buf offset:emb_proj_b atIndex:1];
                    [enc2 setBuffer:b_xnorm offset:0 atIndex:2];
                    [enc2 setBytes:md length:sizeof(md) atIndex:3];
                    [enc2 dispatchThreads:MTLSizeMake((NSUInteger)D, (NSUInteger)M, 1)
                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)std::min(D, 32), (NSUInteger)std::min(M, 8), 1)];
                }
            }

            // Stage 1b: Optional EmbeddingGemma-2 PLE projection (computed once from inputs_embeds!)
            if (cfg.has_ple) {
                gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                              m_ple_proj_w, cfg.num_layers * cfg.ple_dim,
                              b_ple_all, 0, MPSDataTypeFloat16, 1.0, 0.0);
                id<MTLComputeCommandEncoder> enc = begin_compute();
                PostLnParams plp { M * cfg.num_layers, cfg.ple_dim, cfg.ple_norm_eps, 1.0f };
                NSUInteger ple_tpg = (cfg.ple_dim >= 1024) ? 256 : ((cfg.ple_dim >= 512) ? 128 : 64);
                [enc setComputePipelineState:pso_ple_norm];
                [enc setBuffer:b_ple_all offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:ple_proj_norm_w atIndex:1];
                [enc setBytes:&plp length:sizeof(plp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(M * cfg.num_layers), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ple_tpg, 1, 1)];
            }

            // Stage 1c: For Pre-Norm models that do NOT skip layer 0 attn norm (PLaMoBi, EmbeddingGemma-2),
            // apply layer 0's input norm -> b_xnorm! (ModernBERT skips layer 0 attn_norm because emb_ln already ran.)
            if (cfg.is_prenorm && !cfg.layer0_skip_attn_norm) {
                id<MTLComputeCommandEncoder> enc = begin_compute();
                PostLnParams plp { M, D, cfg.ln_eps, 1.0f };
                [enc setComputePipelineState:pso_norm_to_f16];
                [enc setBuffer:b_res offset:0 atIndex:0];
                [enc setBuffer:weights.buf offset:layers[0].ln1_w atIndex:1];
                [enc setBuffer:weights.buf offset:(cfg.has_norm_bias ? layers[0].ln1_b : 0) atIndex:2];
                [enc setBuffer:b_xnorm offset:0 atIndex:3];
                [enc setBytes:&plp length:sizeof(plp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
            }
            if (split_half) flush_cb();

            // -----------------------------------------------------------------
            // Stage 2: L Transformer Encoder Layers (Post-LN OR Pre-Norm!)
            // -----------------------------------------------------------------
            id<MTLBuffer> res = b_res, attn = b_attn, starts = b_cu_seqlens; // starts + starts_off: the first row of each text in res
            NSUInteger starts_off = 0;
            for (int l = 0; l < cfg.num_layers; ++l) {
                const LayerOffs& lo = layers[(size_t)l];
                const bool last = shorten && l + 1 == cfg.num_layers;
                int Dh_l = cfg.layer_head_dim[(size_t)l];
                int H_kv_l = cfg.layer_kv_heads[(size_t)l];
                bool is_global_l = (cfg.layer_is_global[(size_t)l] != 0);
                int half_win_l = (!is_global_l && cfg.local_attn_window > 0) ? (cfg.local_attn_window / 2) : 0;
                int q_dim_l = H * Dh_l;
                int qkv_dim_l = (H + 2 * H_kv_l) * Dh_l;
                float attn_scale_l = (cfg.attn_scale_override > 0.0f)
                    ? cfg.attn_scale_override
                    : (1.0f / std::sqrt((float)Dh_l));

                bool asked = false;
                if (last && has_few && max_keys <= tfmetal::FewQueries::kMostKeys) {
                    // 2.1 + 2.2 for a few queries: their product, then the attention without those of the keys and values
                    const NSUInteger part = (NSUInteger)q_dim_l * D * 2, values_b = lo.qkv_b + (NSUInteger)q_dim_l * 8;
                    tfmetal::take_rows(begin_compute(), pso_take_rows, {b_xnorm}, {b_read}, read, D * 2, {b_delta});
                    asked = try_gemm(b_delta, 0, m_qkv_w[(size_t)l], b_qkv, 0, read, q_dim_l, D, tfmetal::M4_EPI_STORE, cfg.has_qkv_bias, lo.qkv_b) &&
                        few.encode(begin_compute(), {read, H, Dh_l, D, attn_scale_l}, {b_qkv}, {weights.buf, lo.qkv_w + part}, {weights.buf, lo.qkv_w + 2 * part},
                                   cfg.has_qkv_bias ? tfmetal::Bound{weights.buf, values_b} : tfmetal::Bound{}, {b_xnorm}, {b_read, keys}, max_keys, {}, {b_attn});
                }
                if (!asked) {
                    // 2.1 QKV GEMM: [M, D] * [qkv_dim_l, D]^T -> [M, qkv_dim_l] fp16
                    if (qkv_bias_in_product) {
                        try_gemm(b_xnorm, 0, m_qkv_w[(size_t)l], b_qkv, 0, M, qkv_dim_l, D, tfmetal::M4_EPI_STORE, true, lo.qkv_b);
                    } else {
                        gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                                      m_qkv_w[(size_t)l], qkv_dim_l, b_qkv, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    }

                    // 2.2 Optional QK-Norm / RoPE (+ QKV bias) + Unpadded 1-Encoder FlashAttention-2
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        NSUInteger rope_off = (!is_global_l && has_rope_local) ? rope_inv_freq_local : rope_inv_freq;
                        if (cfg.qk_norm) {
                            RopeParams rp { M, H, H_kv_l, Dh_l, cfg.ln_eps };
                            int total_slots = H + H_kv_l + (cfg.v_norm ? H_kv_l : 0);
                            NSUInteger qk_tpg = (Dh_l >= 256) ? 128 : ((Dh_l >= 128) ? 64 : 32);
                            [enc setComputePipelineState:pso_qkv_qknorm_rope];
                            [enc setBuffer:b_qkv offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:(cfg.has_qkv_bias ? lo.qkv_b : 0) atIndex:1];
                            [enc setBuffer:weights.buf offset:lo.q_norm_w atIndex:2];
                            [enc setBuffer:weights.buf offset:lo.k_norm_w atIndex:3];
                            [enc setBuffer:b_tok_pos offset:0 atIndex:4];
                            [enc setBuffer:weights.buf offset:rope_off atIndex:5];
                            [enc setBytes:&rp length:sizeof(rp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)total_slots, (NSUInteger)M, 1)
                                threadsPerThreadgroup:MTLSizeMake(qk_tpg, 1, 1)];
                        } else if (cfg.pos_mode == POS_ROPE) {
                            RopeParams rp { M, H, H_kv_l, Dh_l, cfg.ln_eps };
                            NSUInteger half_dh = (NSUInteger)((Dh_l + 1) / 2);
                            [enc setComputePipelineState:pso_qkv_rope];
                            [enc setBuffer:b_qkv offset:0 atIndex:0];
                            [enc setBuffer:weights.buf offset:(cfg.has_qkv_bias ? lo.qkv_b : 0) atIndex:1];
                            [enc setBuffer:b_tok_pos offset:0 atIndex:2];
                            [enc setBuffer:weights.buf offset:rope_off atIndex:3];
                            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                            [enc dispatchThreads:MTLSizeMake(half_dh, (NSUInteger)H, (NSUInteger)M)
                           threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64, half_dh), (NSUInteger)std::min(4, H), 1)];
                        }

                        AttnPsoKey akey { Dh_l, half_win_l > 0 ? 1 : 0 };
                        const bool online = online_attention(Dh_l, cfg.pos_mode) ||
                            (positions && half_win_l > 0);
                        id<MTLComputePipelineState> attn_pso = online ? pso_online_attn : pso_attn_map.at(akey);
                        AttnParams ap { B, H, H_kv_l, Dh_l, attn_scale_l, half_win_l, cfg.attn_logit_softcap };
                        [enc setComputePipelineState:attn_pso];
                        [enc setBuffer:b_qkv offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:(cfg.has_qkv_bias ? lo.qkv_b : 0) atIndex:1];
                        [enc setBuffer:b_cu_seqlens offset:0 atIndex:2];
                        [enc setBuffer:weights.buf offset:(online ? lo.relative_qk :
                            (cfg.pos_mode == POS_MPNET ? rel_pos_bias : 0)) atIndex:3];
                        [enc setBuffer:weights.buf offset:(online ? disentangled_lut :
                            (cfg.pos_mode == POS_MPNET ? rel_bucket_lut : 0)) atIndex:4];
                        [enc setBuffer:b_attn offset:0 atIndex:5];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                        // How many queries a threadgroup takes, and its threads (te_attn, te_flash_attn2_large_dh)
                        const bool pairs = Dh_l == 32 || Dh_l == 64 || Dh_l == 96 || Dh_l == 128;
                        const int queries = !pairs ? 4 : Dh_l > 64 ? 8 : 16;
                        if (online) {
                            const int center = cfg.pos_mode == POS_DISENTANGLED ? cfg.max_pos - 1 : -1;
                            [enc setBytes:&center length:sizeof(center) atIndex:7];
                            [enc setBuffer:b_online_tiles offset:0 atIndex:8];
                            [enc setBuffer:b_tok_pos offset:0 atIndex:9];
                            [enc setBuffer:b_k_lens offset:0 atIndex:10];
                            [enc setThreadgroupMemoryLength:((32 * Dh_l + 15) & ~15) atIndex:0];
                            [enc dispatchThreadgroups:MTLSizeMake(last && firsts ? B : tile_count, H, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            if (pairs) [enc setBuffer:b_tok_pos offset:0 atIndex:7];
                            [enc setBuffer:b_k_lens offset:0 atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(last && firsts ? 1 : (max_seq + queries - 1) / queries, H, B)
                                threadsPerThreadgroup:MTLSizeMake(pairs ? 32 : 128, 1, 1)];
                        }
                    }
                }
                if (last) {
                    if (!asked) {
                        tfmetal::take_rows(begin_compute(), pso_take_rows, {b_attn}, {b_read}, read, q_dim_l * 2, {b_qkv});
                        attn = b_qkv;
                    }
                    tfmetal::take_rows(begin_compute(), pso_take_rows, {b_res}, {b_read}, read, D * 4, {b_read_res});
                    res = b_read_res;
                    starts = b_read;
                    starts_off = own;
                    M = read;
                }

                // 2.3 Output Projection GEMM + 2.4 Residual + Norm between Attention and FFN
                bool attn_fused = !cfg.post_attn_norm &&
                    try_gemm(attn, 0, m_o_w[(size_t)l], res, 0, M, D, q_dim_l,
                             tfmetal::M4_EPI_RESIDUAL, cfg.has_o_bias, lo.o_b);
                bool direct_attn_res = cfg.is_prenorm && !cfg.post_attn_norm && (attn_fused || !cfg.has_o_bias);
                if (direct_attn_res) {
                    // Direct FP16*FP16 -> FP32 accumulate into res (zero b_delta traffic + zero FP16 overflow!)
                    if (!attn_fused) {
                        gemm(attn, 0, M, q_dim_l, MPSDataTypeFloat16,
                             m_o_w[(size_t)l], D, res, 0, MPSDataTypeFloat32, 1.0, 1.0);
                    }
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PostLnParams plp { M, D, cfg.ln_eps, 1.0f };
                    [enc setComputePipelineState:pso_norm_to_f16];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:lo.ln2_w atIndex:1];
                    [enc setBuffer:weights.buf offset:(cfg.has_norm_bias ? lo.ln2_b : 0) atIndex:2];
                    [enc setBuffer:b_xnorm offset:0 atIndex:3];
                    [enc setBytes:&plp length:sizeof(plp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                } else {
                    if (!attn_fused) {
                        gemm(attn, 0, M, q_dim_l, MPSDataTypeFloat16,
                             m_o_w[(size_t)l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    }

                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PostLnParams plp { M, D, cfg.ln_eps, 1.0f, attn_fused };
                    if (cfg.post_attn_norm) {
                        [enc setComputePipelineState:pso_post_sub_next];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:b_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:lo.post_attn_norm_w atIndex:2];
                        [enc setBuffer:weights.buf offset:lo.ln2_w atIndex:3];
                        [enc setBuffer:b_xnorm offset:0 atIndex:4];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:5];
                    } else if (cfg.is_prenorm) {
                        [enc setComputePipelineState:pso_pre_res_attn];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:b_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:(cfg.has_o_bias ? lo.o_b : 0) atIndex:2];
                        [enc setBuffer:weights.buf offset:lo.ln2_w atIndex:3];
                        [enc setBuffer:weights.buf offset:(cfg.has_norm_bias ? lo.ln2_b : 0) atIndex:4];
                        [enc setBuffer:b_xnorm offset:0 atIndex:5];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:6];
                    } else {
                        [enc setComputePipelineState:pso_post_ln_attn];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:b_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:(cfg.has_o_bias ? lo.o_b : 0) atIndex:2];
                        [enc setBuffer:weights.buf offset:lo.ln1_w atIndex:3];
                        [enc setBuffer:weights.buf offset:lo.ln1_b atIndex:4];
                        [enc setBuffer:b_xnorm offset:0 atIndex:5];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:6];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];
                }
                if (split_half) flush_cb();

                // 2.5 FFN Sublayer (Standard vs Gated SwiGLU / GEGLU)
                const auto act = cfg.act_type == 2 ? tfmetal::M4_EPI_SILU
                    : (cfg.act_type == 1 ? tfmetal::M4_EPI_GELU_TANH : tfmetal::M4_EPI_GELU_EXACT);
                if (cfg.is_gated) {
                    gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                         m_fc1_w[(size_t)l], 2 * F, b_mlp2, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    ActParams ap { M, F };
                    [enc setComputePipelineState:pso_gated_act];
                    [enc setBuffer:b_mlp2 offset:0 atIndex:0];
                    [enc setBuffer:b_mlp offset:0 atIndex:1];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                    [enc setBuffer:weights.buf offset:(cfg.has_fc1_bias ? lo.fc1_b : 0) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake((F + 3) / 4, M, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                } else if (!try_gemm(b_xnorm, 0, m_fc1_w[(size_t)l], b_mlp, 0,
                                     M, F, D, act, cfg.has_fc1_bias, lo.fc1_b)) {
                    gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                                  m_fc1_w[(size_t)l], F, b_mlp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        ActParams ap { M, F };
                        [enc setComputePipelineState:pso_bias_act];
                        [enc setBuffer:b_mlp offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:(cfg.has_fc1_bias ? lo.fc1_b : 0) atIndex:1];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((F + 3) / 4, M, 1)
                       threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    }
                }
                bool ffn_fused = !cfg.has_ple && !cfg.post_ffn_norm &&
                    try_gemm(b_mlp, 0, m_fc2_w[(size_t)l], res, 0, M, D, F,
                             tfmetal::M4_EPI_RESIDUAL, cfg.has_fc2_bias, lo.fc2_b);
                bool direct_ffn_res = cfg.is_prenorm && !cfg.has_ple && !cfg.post_ffn_norm &&
                                      (ffn_fused || !cfg.has_fc2_bias);
                bool has_next = (l + 1 < cfg.num_layers);
                if (direct_ffn_res) {
                    // Direct FP16*FP16 -> FP32 accumulate into res (handles >65504 BF16-trained spikes like PLaMoBi L15!)
                    if (!ffn_fused) {
                        gemm(b_mlp, 0, M, F, MPSDataTypeFloat16,
                             m_fc2_w[(size_t)l], D, res, 0, MPSDataTypeFloat32, 1.0, 1.0);
                    }
                    if (has_next || cfg.has_final_norm) {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        PostLnParams plp { M, D, cfg.ln_eps, 1.0f };
                        NSUInteger nw = has_next ? layers[(size_t)(l + 1)].ln1_w : final_norm_w;
                        NSUInteger nb = 0;
                        if (cfg.has_norm_bias) {
                            nb = has_next ? layers[(size_t)(l + 1)].ln1_b : final_norm_b;
                        }
                        [enc setComputePipelineState:(has_next ? pso_norm_to_f16 : pso_norm_to_res)];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:weights.buf offset:nw atIndex:1];
                        [enc setBuffer:weights.buf offset:nb atIndex:2];
                        [enc setBuffer:b_xnorm offset:0 atIndex:3];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                } else {
                if (!ffn_fused) {
                    gemm(b_mlp, 0, M, F, MPSDataTypeFloat16,
                         m_fc2_w[(size_t)l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                }

                // 2.6 FFN Residual (+ Optional PLE sub-block + Next Layer's Pre-Norm or Final Norm!)
                if (cfg.has_ple) {
                    // 2.6a Post-FFN RMSNorm + residual -> res & fp16(res) -> b_xnorm
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        PostLnParams plp { M, D, cfg.ln_eps, 1.0f };
                        [enc setComputePipelineState:pso_post_sub_f16];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:b_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:lo.post_ffn_norm_w atIndex:2];
                        [enc setBuffer:weights.buf offset:0 atIndex:3];
                        [enc setBuffer:b_xnorm offset:0 atIndex:4];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                    // 2.6b PLE gate GEMM + act * per_layer_input[l] + PLE proj GEMM
                    gemm(b_xnorm, 0, M, D, MPSDataTypeFloat16,
                                  m_ple_gate_w[(size_t)l], cfg.ple_dim, b_ple_tmp, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        PleGateParams pgp { M, cfg.num_layers, cfg.ple_dim, l };
                        [enc setComputePipelineState:pso_ple_act_mul];
                        [enc setBuffer:b_ple_tmp offset:0 atIndex:0];
                        [enc setBuffer:b_ple_all offset:0 atIndex:1];
                        [enc setBytes:&pgp length:sizeof(pgp) atIndex:2];
                        [enc dispatchThreads:MTLSizeMake((NSUInteger)(cfg.ple_dim / 4), (NSUInteger)M, 1)
                       threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    }
                    gemm(b_ple_tmp, 0, M, cfg.ple_dim, MPSDataTypeFloat16,
                                  m_ple_proj_l_w[(size_t)l], D, b_delta, 0, MPSDataTypeFloat16, 1.0, 0.0);
                    // 2.6c Post-PLE RMSNorm + residual + layer_scalar + next layer ln1 / final_norm!
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        float lsc = cfg.has_layer_scalar ? cfg.layer_scalars[(size_t)l] : 1.0f;
                        PostLnParams plp { M, D, cfg.ln_eps, lsc };
                        NSUInteger next_nw = has_next ? layers[(size_t)(l + 1)].ln1_w : (cfg.has_final_norm ? final_norm_w : 0);
                        [enc setComputePipelineState:(has_next ? pso_post_ple_mid : pso_post_ple_last)];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:b_delta offset:0 atIndex:1];
                        [enc setBuffer:weights.buf offset:lo.ple_norm_w atIndex:2];
                        [enc setBuffer:weights.buf offset:next_nw atIndex:3];
                        [enc setBuffer:b_xnorm offset:0 atIndex:4];
                        [enc setBytes:&plp length:sizeof(plp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                } else if (cfg.post_ffn_norm) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    float lsc = cfg.has_layer_scalar ? cfg.layer_scalars[(size_t)l] : 1.0f;
                    PostLnParams plp { M, D, cfg.ln_eps, lsc };
                    NSUInteger next_nw = has_next ? layers[(size_t)(l + 1)].ln1_w : (cfg.has_final_norm ? final_norm_w : 0);
                    [enc setComputePipelineState:(has_next ? pso_post_ple_mid : pso_post_ple_last)];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:b_delta offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:lo.post_ffn_norm_w atIndex:2];
                    [enc setBuffer:weights.buf offset:next_nw atIndex:3];
                    [enc setBuffer:b_xnorm offset:0 atIndex:4];
                    [enc setBytes:&plp length:sizeof(plp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                } else if (cfg.is_prenorm) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PostLnParams plp { M, D, cfg.ln_eps, 1.0f };
                    NSUInteger nw = has_next ? layers[(size_t)(l + 1)].ln1_w : (cfg.has_final_norm ? final_norm_w : 0);
                    NSUInteger nb = 0;
                    if (cfg.has_norm_bias) {
                        nb = has_next ? layers[(size_t)(l + 1)].ln1_b : (cfg.has_final_norm ? final_norm_b : 0);
                    }
                    [enc setComputePipelineState:(has_next ? pso_pre_res_ffn_mid : pso_pre_res_ffn_last)];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:b_delta offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:(cfg.has_fc2_bias ? lo.fc2_b : 0) atIndex:2];
                    [enc setBuffer:weights.buf offset:nw atIndex:3];
                    [enc setBuffer:weights.buf offset:nb atIndex:4];
                    [enc setBuffer:b_xnorm offset:0 atIndex:5];
                    [enc setBytes:&plp length:sizeof(plp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                } else {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PostLnParams plp { M, D, cfg.ln_eps, 1.0f, ffn_fused };
                    [enc setComputePipelineState:(has_next ? pso_post_ln_ffn_mid : pso_post_ln_ffn_last)];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:b_delta offset:0 atIndex:1];
                    [enc setBuffer:weights.buf offset:(cfg.has_fc2_bias ? lo.fc2_b : 0) atIndex:2];
                    [enc setBuffer:weights.buf offset:lo.ln2_w atIndex:3];
                    [enc setBuffer:weights.buf offset:lo.ln2_b atIndex:4];
                    [enc setBuffer:b_xnorm offset:0 atIndex:5];
                    [enc setBytes:&plp length:sizeof(plp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)M, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake((NSUInteger)tfmetal::norm_threads(M, D), 1, 1)];
                }
                } // end else (!direct_ffn_res)

                if (split_half || (layers_per_commit > 0 && ((l + 1) % layers_per_commit) == 0)) {
                    flush_cb();
                }
            }

            // -----------------------------------------------------------------
            // Stage 3: Hidden Blit OR Pooling / Output Projection / Reranker Head
            // -----------------------------------------------------------------
            int do_l2 = (l2_normalize < 0) ? cfg.default_l2_norm : (l2_normalize ? 1 : 0);
            if (return_hidden) {
                close_compute();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:res sourceOffset:0 toBuffer:b_out_shared destinationOffset:0 size:out_bytes];
                [blit endEncoding];
            } else if (cfg.pool_mode == POOL_CLS || cfg.pool_mode == POOL_MEAN) {
                if (cfg.embed_dim > 0) {
                    // Pool [M, D] -> b_pool_f32 [B, D] (no L2) -> FP32 linear [B, embed_dim] -> optional L2!
                    {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        PoolParams pp { B, D, 0, 0 };
                        [enc setComputePipelineState:(cfg.pool_mode == POOL_CLS ? pso_pool_cls : pso_pool_mean)];
                        [enc setBuffer:res offset:0 atIndex:0];
                        [enc setBuffer:starts offset:starts_off atIndex:1];
                        [enc setBuffer:b_pool_f32 offset:0 atIndex:2];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                    }
                    gemm(b_pool_f32, 0, B, D, MPSDataTypeFloat32,
                                  m_embed_proj_w, cfg.embed_dim, b_out_shared, 0, MPSDataTypeFloat32, 1.0, 0.0);
                    if (do_l2) {
                        id<MTLComputeCommandEncoder> enc = begin_compute();
                        PoolParams pp { B, cfg.embed_dim, 1, 0 };
                        NSUInteger out_tpg = (cfg.embed_dim >= 1024) ? 256 : ((cfg.embed_dim >= 512) ? 128 : 64);
                        [enc setComputePipelineState:pso_l2_norm];
                        [enc setBuffer:b_out_shared offset:0 atIndex:0];
                        [enc setBytes:&pp length:sizeof(pp) atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(out_tpg, 1, 1)];
                    }
                } else {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PoolParams pp { B, D, do_l2, 0 };
                    [enc setComputePipelineState:(cfg.pool_mode == POOL_CLS ? pso_pool_cls : pso_pool_mean)];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:starts offset:starts_off atIndex:1];
                    [enc setBuffer:b_out_shared offset:0 atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }
            } else if (cfg.head_mode == HEAD_MODERNBERT_CLS) {
                const bool token = cfg.pool_mode == HEAD_TOKEN;
                const int rows = token ? M : B;
                if (!token) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PoolParams pp { B, D, 0, cfg.num_labels };
                    [enc setComputePipelineState:(cfg.cls_pool_mode == POOL_MEAN ? pso_pool_mean : pso_pool_cls)];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:starts offset:starts_off atIndex:1];
                    [enc setBuffer:b_cls_f32 offset:0 atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }
                gemm(token ? res : b_cls_f32, 0, rows, D, MPSDataTypeFloat32,
                     m_cls_dense_w, D, b_dense_f32, 0, MPSDataTypeFloat32, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    MbHeadParams hp { rows, D, cfg.num_labels, cfg.ln_eps };
                    [enc setComputePipelineState:pso_mb_rerank_proj];
                    [enc setBuffer:b_dense_f32 offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:(cfg.has_cls_dense_bias ? cls_dense_b : 0) atIndex:1];
                    [enc setBuffer:weights.buf offset:cls_norm_w atIndex:2];
                    [enc setBuffer:weights.buf offset:(cfg.has_norm_bias ? cls_norm_b : 0) atIndex:3];
                    [enc setBuffer:weights.buf offset:cls_out_w atIndex:4];
                    [enc setBuffer:weights.buf offset:cls_out_b atIndex:5];
                    [enc setBuffer:b_out_shared offset:0 atIndex:6];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }
            } else {
                const bool linear = cfg.head_mode == HEAD_LINEAR;
                const bool custom = linear || cfg.head_mode == HEAD_DEBERTA_CLS;
                const int rows = linear ? M : B;
                if (!linear) {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PoolParams pp { B, D, 0, cfg.num_labels };
                    [enc setComputePipelineState:pso_pool_cls];
                    [enc setBuffer:res offset:0 atIndex:0];
                    [enc setBuffer:starts offset:starts_off atIndex:1];
                    [enc setBuffer:b_cls_f32 offset:0 atIndex:2];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)B, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(ln_tpg, 1, 1)];
                }
                if (!linear) gemm(b_cls_f32, 0, B, D, MPSDataTypeFloat32,
                              m_cls_dense_w, D, b_dense_f32, 0, MPSDataTypeFloat32, 1.0, 0.0);
                {
                    id<MTLComputeCommandEncoder> enc = begin_compute();
                    PoolParams pp { rows, D, 0, cfg.num_labels };
                    [enc setComputePipelineState:pso_rerank_proj];
                    [enc setBuffer:(linear ? res : b_dense_f32) offset:0 atIndex:0];
                    [enc setBuffer:weights.buf offset:cls_dense_b atIndex:1];
                    [enc setBuffer:weights.buf offset:cls_out_w atIndex:2];
                    [enc setBuffer:weights.buf offset:cls_out_b atIndex:3];
                    [enc setBuffer:b_out_shared offset:0 atIndex:4];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cfg.num_labels, (NSUInteger)rows, 1)
                        threadsPerThreadgroup:MTLSizeMake(custom ? 32 : ln_tpg, 1, 1)];
                }
            }

            if (split_half && prev_cb) {
                wait_for(prev_cb);
                prev_cb = nil;
            }
            commit();
            last_forward.encode_ms += elapsed_ms(encode_start) - (last_forward.wait_ms - previous_wait);
            wait_for(cb);
            last_forward.gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000;
            for (id<MTLCommandBuffer> submitted : sent_cbs)
                last_forward.gpu_ms += (submitted.GPUEndTime - submitted.GPUStartTime) * 1000;
            if (tfmetal::cb_chain_failed(cb, sent_cbs, g_last_error)) return -2;

            const auto readback_start = ForwardClock::now();
            const float* from = static_cast<const float*>([b_out_shared contents]);
            if (rows && !shorten) for (int r = 0; r < R; ++r) std::memcpy(out_f32 + (size_t)r * D, from + (size_t)rows[r] * D, (size_t)D * 4);
            else std::memcpy(out_f32, from, out_bytes);
            last_forward.readback_ms += elapsed_ms(readback_start);

            return 0;
        }
    }
};

} // namespace

extern "C" {

const char* tf_te_last_error() {
    return g_last_error.c_str();
}

void tf_te_destroy(void* handle);
void* tf_te_create(const char* common_msl_path, const char* te_msl_path, const char* tfw_path) {
    @autoreleasepool {
        if (!tfw_path || tfw_path[0] == '\0') {
            g_last_error = "Invalid .tfw path passed to tf_te_create";
            return nullptr;
        }
        std::string p_common = tfmetal::resolve_shader_path(common_msl_path, "tf_metal_common.metal", "text_enc");
        std::string p_msl = tfmetal::resolve_shader_path(te_msl_path, "tf_text_enc.metal", "text_enc");
        std::string msl = read_text_file(p_msl.c_str());
        if (msl.empty()) {
            g_last_error = "Failed to read MSL file: " + p_msl;
            return nullptr;
        }

        msl = "#line 1 \"tf_text_enc.metal\"\n" + msl;
        if (!tfmetal::add_shaders(msl, {"tf_metal_attn.metal", "tf_metal_blocks.metal", "tf_metal_query.metal"}, g_last_error, p_common)) return nullptr;
        auto* eng = new TextEncEngine();
        std::string json_path = std::string(tfw_path) + ".json";
        if (!parse_tfw_json(json_path, eng->cfg, eng->offsets, g_last_error)) {
            delete eng;
            return nullptr;
        }
        const auto& c = eng->cfg;
        if (c.hidden_dim <= 0 || c.hidden_dim % 4 || c.num_heads <= 0 ||
            (c.pool_mode >= HEAD_RERANK && c.num_labels <= 0) ||
            (c.pos_mode == POS_DISENTANGLED && c.max_seq_len > c.max_pos)) {
            g_last_error = "Unsupported text encoder geometry";
            delete eng;
            return nullptr;
        }
        for (int i = 0; i < c.num_layers; ++i) {
            int dh = c.layer_head_dim[(size_t)i];
            int hkv = c.layer_kv_heads[(size_t)i];
            if (dh < 2 || dh > 512 || (dh % 2 && (c.qk_norm || c.v_norm))) {
                g_last_error = "Unsupported head dimension for this attention configuration";
                delete eng;
                return nullptr;
            }
            if (hkv <= 0 || (c.num_heads % hkv) != 0) {
                g_last_error = "Invalid n_kv_heads=" + std::to_string(hkv) + " for num_heads=" + std::to_string(c.num_heads);
                delete eng;
                return nullptr;
            }
            eng->has_online_attn |= online_attention(dh, c.pos_mode) ||
                (!c.layer_is_global[(size_t)i] && c.local_attn_window / 2 > 0);
            eng->max_q_dim = std::max(eng->max_q_dim, c.num_heads * dh);
            eng->max_qkv_dim = std::max(eng->max_qkv_dim, (c.num_heads + 2 * hkv) * dh);
        }

        if (!validate_relative_tensors(tfw_path, c, eng->offsets)) {
            delete eng;
            return nullptr;
        }
        char archive_buf[64];
        snprintf(archive_buf, sizeof(archive_buf), "text_enc_%016llx.metallib",
                 (unsigned long long)fnv1a64(msl));
        if (!tfmetal::init_context(eng->ctx, msl, tfmetal::archive_cache_path(archive_buf))) {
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

        // Compile specialized PSOs for this model's exact config
        eng->pso_embed_ln = make_te_pso(eng->ctx, @"te_embed_ln_f16", {
            {25, true,  0, c.has_pos_emb != 0},
            {26, true,  0, c.has_tt_emb != 0},
            {27, false, c.norm_type, false},
            {28, true,  0, c.has_norm_bias != 0},
            {29, true,  0, c.rmsnorm_add_one != 0},
            {30, true,  0, c.emb_norm != 0},
        });

        if (c.is_prenorm) {
            eng->pso_norm_to_f16 = make_te_pso(eng->ctx, @"te_norm_f32_f16", {
                {24, true,  0, true},
                {27, false, c.norm_type, false},
                {28, true,  0, c.has_norm_bias != 0},
                {29, true,  0, c.rmsnorm_add_one != 0},
                {34, true,  0, false},
            });
            if (c.has_final_norm) {
                eng->pso_norm_to_res = make_te_pso(eng->ctx, @"te_norm_f32_f16", {
                    {24, true,  0, false},
                    {27, false, c.norm_type, false},
                    {28, true,  0, c.has_norm_bias != 0},
                    {29, true,  0, c.rmsnorm_add_one != 0},
                    {34, true,  0, true},
                });
            }
        }
        if (c.has_ple) {
            eng->pso_ple_norm = make_te_pso(eng->ctx, @"te_ple_scale_rmsnorm_f16");
            eng->pso_ple_act_mul = make_te_pso(eng->ctx, @"te_ple_act_mul_f16", {
                {22, false, c.act_type, false},
            });
        }

        if (c.qk_norm) {
            eng->pso_qkv_qknorm_rope = make_te_pso(eng->ctx, @"te_qkv_qknorm_rope_f16", {
                {21, true, 0, c.has_qkv_bias != 0},
                {29, true, 0, c.rmsnorm_add_one != 0},
                {32, true, 0, c.qk_norm_per_head != 0},
                {33, true, 0, c.v_norm != 0},
            });
        } else if (c.pos_mode == POS_ROPE) {
            eng->pso_qkv_rope = make_te_pso(eng->ctx, @"te_qkv_bias_rope_f16", {
                {21, true, 0, c.has_qkv_bias != 0},
            });
        }

        // Compile FlashAttention-2 PSOs for every distinct (Dh, has_window) combination used!
        bool attn_fuses_qkv_bias = (!c.qk_norm) && (c.pos_mode != POS_ROPE) && (c.has_qkv_bias != 0);
        bool has_softcap = (c.attn_logit_softcap > 0.0f);
        if (attn_fuses_qkv_bias && c.centred) {
            // The kernels that take every size have to be there, since the attention relies on the sum.
            eng->qkv_bias_in_product = eng->sg_gemm_pipeline(0, tfmetal::M4_EPI_STORE, true) &&
                eng->sg_gemm_pipeline(1, tfmetal::M4_EPI_STORE, true) && eng->sg_gemm_pipeline(2, tfmetal::M4_EPI_STORE, true);
            attn_fuses_qkv_bias = !eng->qkv_bias_in_product;
        }
        if (eng->has_online_attn)
            eng->pso_online_attn = make_te_pso(eng->ctx, @"te_attention_online",
                {{21, true, 0, attn_fuses_qkv_bias}});
        bool attn_ok = !eng->has_online_attn || eng->pso_online_attn;
        for (int i = 0; i < c.num_layers; ++i) {
            int dh = c.layer_head_dim[(size_t)i];
            int hw = (c.layer_is_global[(size_t)i] == 0 && c.local_attn_window / 2 > 0) ? 1 : 0;
            AttnPsoKey akey { dh, hw };
            if (eng->pso_attn_map.find(akey) != eng->pso_attn_map.end()) continue;

            NSString* attn_fn = nil;
            std::vector<ConstBinding> bindings = {
                {21, true, 0, attn_fuses_qkv_bias},
                {31, true, 0, hw != 0},
                {35, true, 0, has_softcap},
            };
            if (online_attention(dh, c.pos_mode)) continue;
            if (dh == 32) {
                attn_fn = @"te_attn_hd32";
                bindings.push_back({20, false, c.pos_mode, false});
            } else if (dh == 64) {
                attn_fn = @"te_attn_hd64";
                bindings.push_back({20, false, c.pos_mode, false});
            } else if (dh == 96 || dh == 128) {
                attn_fn = dh == 96 ? @"te_attn_hd96" : @"te_attn_hd128";
                bindings.push_back({20, false, c.pos_mode, false});
            } else {
                attn_fn = @"te_flash_attn2_large_dh";
            }
            id<MTLComputePipelineState> pso = make_te_pso(eng->ctx, attn_fn, bindings);
            if (!pso) { attn_ok = false; break; }
            eng->pso_attn_map[akey] = pso;
        }

        // Sublayer residual + norm PSOs
        if (c.post_attn_norm || c.post_ffn_norm || c.has_ple) {
            if (c.post_attn_norm) {
                eng->pso_post_sub_next = make_te_pso(eng->ctx, @"te_norm_delta_add_res_norm_f16", {
                    {24, true, 0, true},
                    {29, true, 0, c.rmsnorm_add_one != 0},
                    {34, true, 0, false},
                    {36, true, 0, true},
                    {37, true, 0, false},
                });
            }
            if (c.has_ple) {
                eng->pso_post_sub_f16 = make_te_pso(eng->ctx, @"te_norm_delta_add_res_norm_f16", {
                    {24, true, 0, true},
                    {29, true, 0, c.rmsnorm_add_one != 0},
                    {34, true, 0, false},
                    {36, true, 0, false},
                    {37, true, 0, false},
                });
            }
            eng->pso_post_ple_mid = make_te_pso(eng->ctx, @"te_norm_delta_add_res_norm_f16", {
                {24, true, 0, true},
                {29, true, 0, c.rmsnorm_add_one != 0},
                {34, true, 0, false},
                {36, true, 0, true},
                {37, true, 0, c.has_layer_scalar != 0},
            });
            eng->pso_post_ple_last = make_te_pso(eng->ctx, @"te_norm_delta_add_res_norm_f16", {
                {24, true, 0, false},
                {29, true, 0, c.rmsnorm_add_one != 0},
                {34, true, 0, c.has_final_norm != 0},
                {36, true, 0, c.has_final_norm != 0},
                {37, true, 0, c.has_layer_scalar != 0},
            });
        }
        if (c.is_prenorm && !(c.post_attn_norm && (c.post_ffn_norm || c.has_ple))) {
            eng->pso_pre_res_attn = make_te_pso(eng->ctx, @"te_res_norm_f16", {
                {23, true,  0, c.has_o_bias != 0},
                {24, true,  0, true},
                {27, false, c.norm_type, false},
                {28, true,  0, c.has_norm_bias != 0},
                {29, true,  0, c.rmsnorm_add_one != 0},
                {34, true,  0, false},
            });
            eng->pso_pre_res_ffn_mid = make_te_pso(eng->ctx, @"te_res_norm_f16", {
                {23, true,  0, c.has_fc2_bias != 0},
                {24, true,  0, true},
                {27, false, c.norm_type, false},
                {28, true,  0, c.has_norm_bias != 0},
                {29, true,  0, c.rmsnorm_add_one != 0},
                {34, true,  0, false},
            });
            eng->pso_pre_res_ffn_last = make_te_pso(eng->ctx, @"te_res_norm_f16", {
                {23, true,  0, c.has_fc2_bias != 0},
                {24, true,  0, false},
                {27, false, c.norm_type, false},
                {28, true,  0, c.has_norm_bias != 0},
                {29, true,  0, c.rmsnorm_add_one != 0},
                {34, true,  0, c.has_final_norm != 0},
            });
        }
        if (!c.is_prenorm) {
            auto post_norm = [&](bool bias, bool next) {
                return make_te_pso(eng->ctx, @"te_res_norm_f16", {
                    {23, true, 0, bias}, {24, true, 0, next}, {27, false, 0, false}, {28, true, 0, true}, {29, true, 0, false}, {34, true, 0, true},
                });
            };
            eng->pso_post_ln_attn = post_norm(c.has_o_bias != 0, true);
            eng->pso_post_ln_ffn_mid = post_norm(c.has_fc2_bias != 0, true);
            eng->pso_post_ln_ffn_last = post_norm(c.has_fc2_bias != 0, false);
        }

        if (c.is_gated) {
            eng->pso_gated_act = make_te_pso(eng->ctx, @"te_gated_act_f16", {
                {22, false, c.act_type, false},
                {23, true, 0, c.has_fc1_bias != 0},
            });
        } else {
            eng->pso_bias_act = make_te_pso(eng->ctx, @"te_bias_act_f16", {
                {22, false, c.act_type, false},
                {23, true,  0, c.has_fc1_bias != 0},
            });
        }

        eng->pso_take_rows = make_te_pso(eng->ctx, @"query_rows");
        const size_t last = (size_t)c.num_layers - 1;
        eng->has_few = c.pos_mode == POS_ABS && !c.qk_norm && !has_softcap && c.layer_kv_heads[last] == c.num_heads &&
            (c.layer_is_global[last] || c.local_attn_window < 2) && eng->sg_gemm_pipeline(0, tfmetal::M4_EPI_STORE, c.has_qkv_bias) &&
            eng->sg_gemm_pipeline(2, tfmetal::M4_EPI_STORE, c.has_qkv_bias) &&
            eng->few.init(eng->ctx, c.layer_head_dim[last], c.hidden_dim, false, c.has_qkv_bias);
        eng->pso_pool_cls  = make_te_pso(eng->ctx, @"te_pool_cls_f32");
        eng->pso_pool_mean = make_te_pso(eng->ctx, @"te_pool_mean_f32");
        if (c.embed_dim > 0) {
            eng->pso_l2_norm = make_te_pso(eng->ctx, @"te_l2_norm_f32");
        }
        if (c.pool_mode >= HEAD_RERANK) {
            if (c.head_mode == HEAD_MODERNBERT_CLS) {
                eng->pso_mb_rerank_proj = make_te_pso(eng->ctx, @"te_modernbert_head_proj_f32", {
                    {22, false, c.cls_act_type, false},
                    {23, true,  0, c.has_cls_dense_bias != 0},
                    {28, true,  0, c.has_norm_bias != 0},
                });
            } else if (c.head_mode == HEAD_LINEAR || c.head_mode == HEAD_DEBERTA_CLS) {
                eng->pso_rerank_proj = make_te_pso(eng->ctx, @"te_classification_projection", {
                    {22, false, c.cls_act_type, false},
                    {38, false, c.head_mode == HEAD_DEBERTA_CLS ? 1 : 0, false},
                });
            } else {
                eng->pso_rerank_proj = make_te_pso(eng->ctx, @"te_rerank_tanh_proj_f32");
            }
        }

        bool ok = eng->pso_embed_ln && attn_ok && eng->pso_take_rows &&
                  eng->pso_pool_cls && eng->pso_pool_mean &&
                  (!c.qk_norm || eng->pso_qkv_qknorm_rope) &&
                  (c.qk_norm || c.pos_mode != POS_ROPE || eng->pso_qkv_rope) &&
                  (!c.is_prenorm || (eng->pso_norm_to_f16 && (!c.has_final_norm || eng->pso_norm_to_res))) &&
                  (!c.has_ple || (eng->pso_ple_norm && eng->pso_ple_act_mul && eng->pso_post_sub_f16)) &&
                  (!(c.post_attn_norm || c.post_ffn_norm || c.has_ple) || (eng->pso_post_ple_mid && eng->pso_post_ple_last)) &&
                  (!c.post_attn_norm || eng->pso_post_sub_next) &&
                  (c.is_prenorm || (eng->pso_post_ln_attn && eng->pso_post_ln_ffn_mid && eng->pso_post_ln_ffn_last)) &&
                  (c.is_gated ? (eng->pso_gated_act != nil) : (eng->pso_bias_act != nil)) &&
                  (c.embed_dim <= 0 || eng->pso_l2_norm) &&
                  (c.pool_mode < HEAD_RERANK ||
                   (c.head_mode == HEAD_MODERNBERT_CLS ? (eng->pso_mb_rerank_proj != nil) : (eng->pso_rerank_proj != nil)));
        if (!ok) {
            g_last_error = eng->ctx.last_error;
            tfmetal::unmap_weights(eng->weights);
            tfmetal::destroy_context(eng->ctx);
            delete eng;
            return nullptr;
        }
        tfmetal::save_archive(eng->ctx);

        // Bind weight offsets & pre-wrap static MPSMatrix objects
        int D = c.hidden_dim;
        int F = c.mlp_dim;
        eng->word_emb       = eng->off("word_emb");
        eng->pos_emb        = c.has_pos_emb ? eng->off("pos_emb") : eng->off_opt("pos_emb");
        eng->tt_emb         = c.has_tt_emb ? eng->off("tt_emb") : eng->off_opt("tt_emb");
        eng->emb_ln_w       = c.emb_norm ? eng->off("emb_ln_w") : eng->off_opt("emb_ln_w");
        eng->emb_ln_b       = (c.emb_norm && c.has_norm_bias) ? eng->off("emb_ln_b") : eng->off_opt("emb_ln_b");
        if (c.has_emb_proj) {
            eng->emb_proj_w   = eng->off("emb_proj_w");
            eng->emb_proj_b   = eng->off("emb_proj_b");
            eng->m_emb_proj_w = eng->wrap_w(eng->emb_proj_w, D, c.emb_dim);
            eng->pso_emb_proj_bias = make_te_pso(eng->ctx, @"te_emb_proj_bias_f32_to_f16");
        }
        eng->rel_pos_bias   = c.pos_mode == POS_MPNET ? eng->off("rel_pos_bias") : eng->off_opt("rel_pos_bias");
        if (c.pos_mode == POS_DISENTANGLED) eng->disentangled_lut = eng->off("disentangled_lut");
        eng->rel_bucket_lut = c.pos_mode == POS_MPNET ? eng->off("rel_bucket_lut") : eng->off_opt("rel_bucket_lut");
        eng->rope_inv_freq  = c.pos_mode == POS_ROPE ? eng->off("rope_inv_freq") : eng->off_opt("rope_inv_freq");
        if (eng->offsets.find("rope_inv_freq_local") != eng->offsets.end()) {
            eng->rope_inv_freq_local = eng->off("rope_inv_freq_local");
            eng->has_rope_local = true;
        }
        if (c.has_final_norm) {
            eng->final_norm_w = eng->off("final_norm.w");
            eng->final_norm_b = c.has_norm_bias ? eng->off("final_norm.b") : eng->off_opt("final_norm.b");
        }
        if (c.has_ple) {
            eng->ple_proj_w      = eng->off("ple_proj_w");
            eng->ple_proj_norm_w = eng->off("ple_proj_norm_w");
            eng->m_ple_proj_w    = eng->wrap_w(eng->ple_proj_w, c.num_layers * c.ple_dim, D);
            eng->m_ple_gate_w.resize((size_t)c.num_layers);
            eng->m_ple_proj_l_w.resize((size_t)c.num_layers);
        }
        if (c.embed_dim > 0) {
            std::string ep_key = (eng->offsets.find("dense1_w") != eng->offsets.end()) ? "dense1_w" : "embed_proj_w";
            eng->embed_proj_w   = eng->off(ep_key);
            eng->m_embed_proj_w = eng->wrap_w(eng->embed_proj_w, c.embed_dim, D, MPSDataTypeFloat32);
        }

        eng->layers.resize((size_t)c.num_layers);
        eng->m_qkv_w.resize((size_t)c.num_layers);
        eng->m_o_w.resize((size_t)c.num_layers);
        eng->m_fc1_w.resize((size_t)c.num_layers);
        eng->m_fc2_w.resize((size_t)c.num_layers);

        for (int i = 0; i < c.num_layers; ++i) {
            std::string p = "l" + std::to_string(i) + ".";
            LayerOffs& lo = eng->layers[(size_t)i];
            int dh = c.layer_head_dim[(size_t)i];
            int hkv = c.layer_kv_heads[(size_t)i];
            int q_dim_l = c.num_heads * dh;
            int qkv_dim_l = (c.num_heads + 2 * hkv) * dh;

            lo.qkv_w = eng->off(p + "qkv_w");
            if (c.pos_mode == POS_DISENTANGLED) lo.relative_qk = eng->off(p + "relative_qk");
            lo.qkv_b = c.has_qkv_bias ? eng->off(p + "qkv_b") : eng->off_opt(p + "qkv_b");
            if (c.qk_norm) {
                lo.q_norm_w = eng->off(p + "q_norm_w");
                lo.k_norm_w = eng->off(p + "k_norm_w");
            }
            lo.o_w = eng->off(p + "o_w");
            lo.o_b = c.has_o_bias ? eng->off(p + "o_b") : eng->off_opt(p + "o_b");
            if (c.post_attn_norm) {
                lo.post_attn_norm_w = eng->off(p + "post_attn_norm_w");
            }
            bool need_ln1 = !(i == 0 && c.layer0_skip_attn_norm);
            lo.ln1_w = need_ln1 ? eng->off(p + "ln1_w") : eng->off_opt(p + "ln1_w");
            lo.ln1_b = (need_ln1 && c.has_norm_bias) ? eng->off(p + "ln1_b") : eng->off_opt(p + "ln1_b");
            lo.fc1_w = eng->off(p + "fc1_w");
            lo.fc1_b = c.has_fc1_bias ? eng->off(p + "fc1_b") : eng->off_opt(p + "fc1_b");
            lo.fc2_w = eng->off(p + "fc2_w");
            lo.fc2_b = c.has_fc2_bias ? eng->off(p + "fc2_b") : eng->off_opt(p + "fc2_b");
            if (c.post_ffn_norm) {
                lo.post_ffn_norm_w = eng->off(p + "post_ffn_norm_w");
            }
            lo.ln2_w = eng->off(p + "ln2_w");
            lo.ln2_b = c.has_norm_bias ? eng->off(p + "ln2_b") : eng->off_opt(p + "ln2_b");

            if (c.has_ple) {
                lo.ple_gate_w = eng->off(p + "ple_gate_w");
                std::string ple_out_k = (eng->offsets.find(p + "ple_out_w") != eng->offsets.end())
                    ? (p + "ple_out_w")
                    : (p + "ple_proj_w");
                lo.ple_proj_w = eng->off(ple_out_k);
                lo.ple_norm_w = eng->off(p + "ple_norm_w");
                eng->m_ple_gate_w[(size_t)i]   = eng->wrap_w(lo.ple_gate_w, c.ple_dim, D);
                eng->m_ple_proj_l_w[(size_t)i] = eng->wrap_w(lo.ple_proj_w, D, c.ple_dim);
            }
            if (c.has_layer_scalar && eng->offsets.find(p + "layer_scalar") != eng->offsets.end()) {
                lo.layer_scalar = eng->off(p + "layer_scalar");
                if (eng->weights.buf) {
                    const uint8_t* base_ptr = (const uint8_t*)[eng->weights.buf contents];
                    if (base_ptr) {
                        float sv = 1.0f;
                        std::memcpy(&sv, base_ptr + lo.layer_scalar, sizeof(float));
                        eng->cfg.layer_scalars[(size_t)i] = sv;
                    }
                }
            }

            eng->m_qkv_w[(size_t)i] = eng->wrap_w(lo.qkv_w, qkv_dim_l, D);
            eng->m_o_w[(size_t)i]   = eng->wrap_w(lo.o_w, D, q_dim_l);
            eng->m_fc1_w[(size_t)i] = eng->wrap_w(lo.fc1_w, c.is_gated ? (2 * F) : F, D);
            eng->m_fc2_w[(size_t)i] = eng->wrap_w(lo.fc2_w, D, F);
        }

        if (c.pool_mode >= HEAD_RERANK) {
            if (c.head_mode == HEAD_MODERNBERT_CLS) {
                eng->cls_dense_w   = eng->off("cls_head.dense_w");
                eng->cls_dense_b   = c.has_cls_dense_bias ? eng->off("cls_head.dense_b") : eng->off_opt("cls_head.dense_b");
                eng->cls_norm_w    = eng->off("cls_head.norm_w");
                eng->cls_norm_b    = c.has_norm_bias ? eng->off("cls_head.norm_b") : eng->off_opt("cls_head.norm_b");
                eng->cls_out_w     = eng->off("cls_head.out_w");
                eng->cls_out_b     = eng->off("cls_head.out_b");
                eng->m_cls_dense_w = eng->wrap_w(eng->cls_dense_w, D, D, MPSDataTypeFloat32);
            } else {
                if (c.head_mode != HEAD_LINEAR) {
                    eng->cls_dense_w = eng->off("cls_dense_w");
                    eng->cls_dense_b = eng->off("cls_dense_b");
                    eng->m_cls_dense_w = eng->wrap_w(eng->cls_dense_w, D, D, MPSDataTypeFloat32);
                }
                eng->cls_out_w     = eng->off("cls_out_w");
                eng->cls_out_b     = eng->off("cls_out_b");
            }
        }

        if (!eng->missing_key.empty()) {
            g_last_error = "Missing required tensor in .tfw.json: " + eng->missing_key;
            tf_te_destroy(eng);
            return nullptr;
        }

        eng->m4.init(eng->ctx);
        return eng;
    }
}

void tf_te_destroy(void* handle) {
    if (!handle) return;
    @autoreleasepool {
        auto* eng = static_cast<TextEncEngine*>(handle);
        eng->mps_mm_cache.clear();
        tfmetal::unmap_weights(eng->weights);
        tfmetal::destroy_context(eng->ctx);
        delete eng;
    }
}

int tf_te_get_info(
    void* handle,
    int* hidden_dim, int* num_layers, int* num_heads, int* head_dim,
    int* pool_mode, int* num_labels, int* default_l2_norm, int* max_seq_len)
{
    if (!handle) return -1;
    auto* eng = static_cast<TextEncEngine*>(handle);
    if (hidden_dim)      *hidden_dim      = eng->cfg.hidden_dim;
    if (num_layers)      *num_layers      = eng->cfg.num_layers;
    if (num_heads)       *num_heads       = eng->cfg.num_heads;
    if (head_dim)        *head_dim        = eng->cfg.head_dim;
    if (pool_mode)       *pool_mode       = eng->cfg.pool_mode;
    if (num_labels)      *num_labels      = eng->cfg.num_labels;
    if (default_l2_norm) *default_l2_norm = eng->cfg.default_l2_norm;
    if (max_seq_len)     *max_seq_len     = eng->cfg.max_seq_len;
    return 0;
}

int tf_te_get_out_dim(void* handle) {
    if (!handle) return -1;
    return static_cast<TextEncEngine*>(handle)->output_dim();
}

int tf_te_reserve(void* handle, int tokens, int batch) {
    if (!handle || tokens <= 0 || batch <= 0) {
        g_last_error = "Expected positive token and batch capacities";
        return -1;
    }
    return static_cast<TextEncEngine*>(handle)->reserve(tokens, batch) ? 0 : -1;
}

int tf_te_get_forward_stats(void* handle, ForwardStats* result) {
    if (!handle || !result) return -1;
    *result = static_cast<TextEncEngine*>(handle)->last_forward;
    return 0;
}

static int forward_with_layout(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    int l2_normalize,
    int layers_per_commit,
    float* out_f32,
    double* out_ms_total, bool token_output, const int32_t* positions = nullptr)
{
    if (!handle) {
        g_last_error = "Null handle passed to tf_te_forward_packed";
        return -1;
    }
    auto* eng = static_cast<TextEncEngine*>(handle);
    if ((eng->cfg.pool_mode == HEAD_TOKEN) != token_output) {
        g_last_error = "Use the forward entry point matching the model output layout";
        return -1;
    }
    return eng->run_forward(input_ids, token_type_ids, cu_seqlens, B,
                            l2_normalize, layers_per_commit, out_f32, out_ms_total, positions);
}

// Additive ABI for compact tokens with original, strictly increasing positions.
int tf_te_forward_positioned(
    void* handle, const int32_t* ids, const int32_t* types, const int32_t* cu,
    int B, int l2, int execution_mode, float* out, double* ms, const int32_t* positions)
{
    const bool token_output = handle && static_cast<TextEncEngine*>(handle)->cfg.pool_mode == HEAD_TOKEN;
    return forward_with_layout(handle, ids, types, cu, B, l2, execution_mode, out, ms,
                               token_output, positions);
}

int tf_te_forward_packed(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    int l2_normalize,
    int layers_per_commit,
    float* out_f32,
    double* out_ms_total)
{
    return forward_with_layout(handle, input_ids, token_type_ids, cu_seqlens, B,
                              l2_normalize, layers_per_commit, out_f32, out_ms_total, false);
}

int tf_te_forward_tokens(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    int l2_normalize,
    int layers_per_commit,
    float* out_f32,
    double* out_ms_total)
{
    return forward_with_layout(handle, input_ids, token_type_ids, cu_seqlens, B,
                              l2_normalize, layers_per_commit, out_f32, out_ms_total, true);
}

int tf_te_forward_hidden(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    const int32_t* k_lens,
    int B,
    int layers_per_commit,
    float* out_f32,
    double* out_ms_total)
{
    if (!handle) {
        g_last_error = "Null handle passed to tf_te_forward_hidden";
        return -1;
    }
    return static_cast<TextEncEngine*>(handle)->run_forward(
        input_ids, token_type_ids, cu_seqlens, B,
        0, layers_per_commit, out_f32, out_ms_total,
        nullptr, true, k_lens);
}

// As tf_te_forward_hidden, for the R tokens with these increasing numbers only: out_f32[R, hidden_dim].
int tf_te_forward_hidden_rows(
    void* handle,
    const int32_t* input_ids,
    const int32_t* token_type_ids,
    const int32_t* cu_seqlens,
    int B,
    const int32_t* rows, int R,
    int layers_per_commit,
    float* out_f32,
    double* out_ms_total)
{
    if (!handle || !rows || R < 1) {
        g_last_error = "Expected a handle and at least one row for tf_te_forward_hidden_rows";
        return -1;
    }
    return static_cast<TextEncEngine*>(handle)->run_forward(
        input_ids, token_type_ids, cu_seqlens, B,
        0, layers_per_commit, out_f32, out_ms_total,
        nullptr, true, nullptr, rows, R);
}

} // extern "C"
